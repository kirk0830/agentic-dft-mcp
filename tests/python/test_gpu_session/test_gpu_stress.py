"""T3c-4b：解析应力的 **GPU 轨** 自测（``_gpu/stress.py`` 七原语 → device 应力核，25e-2c）。

被测（装配语义）：``GpuSession`` 的逐物种 **device** staging 表 + 七个 ``stress_*`` 原语，以及
:mod:`adm.session._stress` 在这条轨上的同一套装配（``allocate_stress`` → ``init_stress_staging``
→ ``stress_terms``）。25e-2c 起原语在 device 上就地算（:mod:`adm.scf.stress_gpu` 设备核），
**:mod:`adm.scf.stress_analytic` 的冻结解析核保留作对照参考**（下方"同批次 numpy 参考"腿），
故本模块测的是**包装语义 + 设备链 vs 冻结核容差对照**：

- **能量标量口径**：C++ 核只把 ``E_H``/``E_xc``/``E_loc``/``E_rec``/``E_cc`` 放在对角
  （``σ += I·(E_given − E_internal)·s/Ω``，``s`` = ＋1 仅 XC）。GPU 轨由 Python 做同一替换
  （:func:`_gpu.stress._diagonal_swap`），本模块用「只改调用方能量标量、看差量是否纯对角」钉住。
- **becp 自检**：参考核没有 becp 注入口，GPU 轨把调用方 ``kb_overlap`` 与 ``c†P`` 重算值对照，
  不一致即 ``ValueError``（不静默忽略一个会改变结果的入参）。
- **可增长表**：``stress_ewald_*_capacity`` 给 ``None``（host staging 无预分配上界），越界由
  ``g_count``/``pair_count`` 与表长比较拒绝。

**G 集合口径**（与 threads 轨同一陷阱）：两轨的密度布局都是 fullmesh（``ng_local_density == npt``
= 9261 行），而参考核缺省按 cutoff 重枚举球；故对照侧必须**显式喂同一批驻留行**的 G/ρ/wfc，否则
量到的是截断差而不是实现差。

**期望值三条腿**（互不引用被测装配的数值）
1. **同批次 numpy 参考**（``calc_stress_analytic`` 独立装配）：逐项 ``1e-10`` / 总装 ``1e-9``。
   参考侧自身已被 golden 钉住（``tests/python/test_stress_analytic.py``：参考 ↔ golden
   ``analytic_*`` 为 ``1e-12``，golden ``analytic_*`` ↔ golden ``fd_*`` 为 ``1e-6``）。
   GPU 轨本就是在调这些核，故这一腿钉的是**快照搬运 + 对角替换 + 七项求和**没有走样。
2. **跨轨一致**：同一 Si 构型上 GPU 轨 vs threads 轨（C++ 核，``context_stress_*``）总装/逐项
   对照 ``1e-10``；两端 SCF 收敛路径不同（GPU 76 轮 / threads 67 轮，``E_total`` 差 1.9e-11），
   故这是"两条独立数值实现 + 两个几乎相同的电子态"之间的交叉验证。
3. **k 权重只乘一次 / 全局项只加一次**：kweights 翻倍重跑，逐 k 两项恰好 ×2、五项全局项逐位不变。

范围：``nspin=1`` / LDA(``lda_pz``) / NCPP **单物种**（多物种的逐物种面见
``test_gpu_stress_species.py``，wave-7/18c）；NLCC 项在 GPU 轨按 ``ρ_val`` 口径算
（无芯密度驻留槽位），``use_nlcc=False`` 时恒为零矩阵。

运行（abk-gpu 环境；见 ``docs/env`` 的 NV / CUDA_PATH 段）：
    python -m pytest tests/python/test_gpu_session/test_gpu_stress.py
"""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import (
    SI_EXPANSION,
    SI_NBAND,
    Session,
    gpu_only,
    si_setup_args,
)
from si_fixtures import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    read_upf,
    si_input,
)

from adm.scf import prepare_input
from adm.scf.stress_analytic import STRAIN_COMPONENTS, calc_stress_analytic, ewald_reference
from adm.session import reference_scf
from adm.session._atomic_radial_mapping import AtomicRadialFlattenedMapping
from adm.session._layout import density_rows, mesh_point_count, scatter_rows
from adm.session._pwproj import remember_mapping
from adm.session._stress import (
    _ewald_reciprocal_energy,
    allocate_stress,
    init_stress_staging,
    stress_terms,
    voigt_to_matrix,
)

pytestmark = gpu_only

#: 参考 SCF 的收敛门（与 threads 轨应力测试同一档：应力是能量二阶量）。
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: GPU 原语 vs 同批次 numpy 参考（同一批冻结核，实测 ≤4.1e-14）。
TERM_TOL = 1e-10
#: 总装 vs 同批次参考（多一次七项加法顺序差）。
TOTAL_TOL = 1e-9
#: 跨轨（GPU 包装 vs threads C++ 核）实测 ≤2.5e-14；两个 SCF 状态只差 1.9e-11 Hartree。
CROSS_TOL = 1e-10
#: 六项（NLCC 另测；``use_nlcc=False`` 时该项恒为零矩阵）。
TERM_NAMES = ("kinetic", "hartree", "xc", "local", "nonlocal_kb", "ewald")


def _impl(session: Session):
    """``stress`` 面（``allocate_stress`` / ``stress_*``）在本卡只到实现层；facade 公开追加归 16c-4c。"""
    return session._impl


def _resident_g_cart(session: Session) -> np.ndarray:
    """驻留密度行序的 G（Bohr⁻¹）：核实际求和的那一批行（本测试独立重算，不用 staging 的表）。"""
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    return triples @ np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)


def _occupations(reference: dict) -> list[np.ndarray]:
    """``reference["occupation"]``：单 k 是一维数组（``run_scf`` 契约），统一成 per-k list。"""
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def _reference_state(session: Session, upf: dict, ewald: dict, occupations, kweights) -> dict:
    """同批次输入的 ``calc_stress_analytic`` state（取本 session 的驻留快照，独立装配）。"""
    npt = mesh_point_count(session)
    return {
        "volume": float(session.volume),
        "cutoff": SI_CUTOFF_HARTREE,
        "g_cart": _resident_g_cart(session),
        "rho_g": np.asarray(session.rho_g()).copy(),
        "rho_grid": scatter_rows(np.asarray(session.rho_grid()), density_rows(session), npt),
        "positions": np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),
        "charges": np.asarray(session.charges(), dtype=np.float64).ravel(),
        "grid_radius": np.asarray(upf["mesh"]["r"], dtype=np.float64),
        "grid_weights": np.asarray(upf["mesh"]["rab"], dtype=np.float64),
        "local_radial": np.asarray(upf["local"], dtype=np.float64),
        "valence_charge": float(upf["header"]["z_valence"]),
        "beta_radial": np.stack(
            [np.asarray(beta["radial"], dtype=np.float64) for beta in upf["nonlocal"]["beta"]]
        ),
        "angular_momenta": np.array(
            [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]]
        ),
        "projector_coupling": np.asarray(upf["nonlocal"]["dij"], dtype=np.float64),
        "k_states": [
            {
                "coefficients": np.asarray(session.wfc(ik), dtype=np.complex128).copy(),
                "occupation": occupations[ik],
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64).copy(),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(len(occupations))
        ],
        "ewald": ewald,
    }


def _solve(session: Session, upf: dict) -> dict:
    """紧收敛参考 SCF → Ewald 参考 → 应力备料 → 七项装配 + 同批次参考（两轨共用的一段）。"""
    reference = reference_scf(session, prepare_input(si_input()), use_nlcc=False, **TIGHT_SCF)
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald = ewald_reference(cell, positions, charges, SI_CUTOFF_HARTREE, float(session.volume))
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, upf, positions, charges, ewald)
    occupations = _occupations(reference)
    kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
    terms = stress_terms(
        session, occupations, kweights, reference["energy_terms"], [SI_ANGULAR], ewald=ewald
    )
    expected = calc_stress_analytic(
        _reference_state(session, upf, ewald, occupations, kweights)
    )
    return {
        "reference": reference,
        "ewald": ewald,
        "positions": positions,
        "charges": charges,
        "occupations": occupations,
        "kweights": kweights,
        "terms": terms,
        "expected": expected,
    }


@pytest.fixture(scope="module")
def resident():
    """Si 金刚石 Γ-only：GPU 轨一套、threads 轨一套（同一紧收敛门），两套都在出块释放 device。"""
    upf = read_upf(PP_PATH)
    gpu_session_instance = Session(backend="gpu")
    threads_session_instance = Session(backend="threads")
    try:
        gpu = _solve(gpu_session_instance, upf)
        threads = _solve(threads_session_instance, upf)
        yield {
            "upf": upf,
            "session": gpu_session_instance,
            "gpu": gpu,
            "threads": threads,
        }
    finally:
        gpu_session_instance.clean()
        threads_session_instance.clean()


# ----------------------------------------------------------------- 腿 1：逐项 / 总装 vs 参考
@pytest.mark.parametrize("name", TERM_NAMES)
def test_term_matches_reference_on_identical_rows(resident, name) -> None:
    """七项逐分量：同一批驻留行的 G/ρ/wfc 下，GPU 原语必须复现 numpy 参考（``1e-10`` 相对）。"""
    mine = np.asarray(resident["gpu"]["terms"].terms()[name], dtype=np.float64)
    expected = np.asarray(resident["gpu"]["expected"].terms()[name], dtype=np.float64)
    scale = max(float(np.max(np.abs(expected))), 1.0)
    deviation = float(np.max(np.abs(mine - expected)))
    assert float(np.max(np.abs(expected))) > 1e-6, f"{name}: 参考项恒为零 ⇒ 本对照没有区分度"
    assert deviation < TERM_TOL * scale, f"{name}: |gpu - reference| = {deviation:.3e}"


def test_nlcc_term_stays_zero_without_core_density(resident) -> None:
    """``use_nlcc=False``（GPU 轨无芯密度驻留槽位）⇒ ⑦ 恒为零矩阵，两侧都不许有残值。"""
    assert not np.any(resident["gpu"]["terms"].nlcc)
    assert not np.any(resident["gpu"]["expected"].nlcc)


def test_total_matches_reference_total(resident) -> None:
    """总装：七项之和与参考总装逐分量一致（k 权重已在两侧各乘一次）。"""
    mine = np.asarray(resident["gpu"]["terms"].total, dtype=np.float64)
    expected = np.asarray(resident["gpu"]["expected"].total, dtype=np.float64)
    scale = max(float(np.max(np.abs(expected))), 1.0)
    deviation = float(np.max(np.abs(mine - expected)))
    assert deviation < TOTAL_TOL * scale, f"total: |gpu - reference| = {deviation:.3e}"
    assert float(np.max(np.abs(expected))) > 1e-3


# ---------------------------------------------------------------- 腿 2：跨轨（GPU vs threads）
@pytest.mark.parametrize("name", TERM_NAMES)
def test_term_matches_threads_binding_path(resident, name) -> None:
    """同一构型两条独立数值实现（GPU 包装 numpy 冻结核 vs threads C++ ``context_stress_*``）。"""
    gpu = np.asarray(resident["gpu"]["terms"].terms()[name], dtype=np.float64)
    threads = np.asarray(resident["threads"]["terms"].terms()[name], dtype=np.float64)
    scale = max(float(np.max(np.abs(threads))), 1.0)
    deviation = float(np.max(np.abs(gpu - threads)))
    assert float(np.max(np.abs(threads))) > 1e-6, f"{name}: threads 项恒为零 ⇒ 无区分度"
    assert deviation < CROSS_TOL * scale, f"{name}: |gpu - threads| = {deviation:.3e}"


def test_total_matches_threads_binding_path(resident) -> None:
    """总装跨轨对照（含 1/Ω 幂与七项求和约定；两端 SCF 状态差 1.9e-11 Hartree）。"""
    gpu = np.asarray(resident["gpu"]["terms"].total, dtype=np.float64)
    threads = np.asarray(resident["threads"]["terms"].total, dtype=np.float64)
    deviation = float(np.max(np.abs(gpu - threads)))
    assert deviation < CROSS_TOL, f"total: |gpu - threads| = {deviation:.3e}"


# --------------------------------------------------- 腿 3：k 权重只乘一次 / 全局项只加一次
def test_kweight_multiplies_only_the_per_k_terms(resident) -> None:
    """kweights 翻倍重跑：逐 k 两项恰好 ×2，五项全局项逐位不变（Python k 循环的约定锚）。"""
    doubled = stress_terms(
        resident["session"],
        resident["gpu"]["occupations"],
        2.0 * resident["gpu"]["kweights"],
        resident["gpu"]["reference"]["energy_terms"],
        [SI_ANGULAR],
        ewald=resident["gpu"]["ewald"],
    )
    base = resident["gpu"]["terms"].terms()
    for name in ("kinetic", "nonlocal_kb"):
        assert np.array_equal(doubled.terms()[name], 2.0 * base[name]), name
    for name in ("hartree", "xc", "local", "ewald", "nlcc"):
        assert np.array_equal(doubled.terms()[name], base[name]), name


# ------------------------------------------------------------ 能量标量口径：只落在对角上
def test_energy_scalar_lands_only_on_the_diagonal(resident) -> None:
    """调用方能量标量只进对角：``E_H`` 差量给 ``−ΔE/Ω``、``E_xc`` 给 ``+ΔE/Ω``，Voigt 后三位不动。

    GPU 轨与 threads 轨唯一的语义差就在这里（C++ 核内生成对角标量，GPU 轨在 Python 侧替换）。
    原语返回 Voigt 六元组，故"对角"= 前三元（xx,yy,zz），后三元（yz,xz,xy）差量必须逐位为 0。
    """
    session = resident["session"]
    impl = _impl(session)
    volume = float(session.volume)
    energies = resident["gpu"]["reference"]["energy_terms"]
    delta = 1e-6
    for name, call, sign in (
        ("hartree", impl.stress_hartree, -1.0),
        ("xc", impl.stress_xc, 1.0),
    ):
        _status, base = call(float(energies[name]))
        _status, shifted = call(float(energies[name]) + delta)
        difference = np.asarray(shifted, dtype=np.float64) - np.asarray(base, dtype=np.float64)
        assert difference.shape == (6,), f"{name}: 原语须返回 Voigt 6，收到 {difference.shape}"
        diagonal, off_diagonal = difference[:3], difference[3:]
        assert np.allclose(diagonal, sign * delta / volume, rtol=0.0, atol=1e-18), (
            f"{name}: 对角差量 {diagonal} != {sign * delta / volume:.6e}"
        )
        assert not np.any(off_diagonal), f"{name}: 能量标量差量泄漏到非对角 {off_diagonal}"


def test_kb_overlap_mismatch_is_rejected(resident) -> None:
    """becp 无注入口：调用方给的 ``kb_overlap`` 与驻留重算不一致 ⇒ ``ValueError``（不静默忽略）。"""
    session = resident["session"]
    impl = _impl(session)
    occupations = resident["gpu"]["occupations"]
    overlap = np.zeros((occupations[0].size, int(impl.kb_rank)), dtype=np.complex128)
    overlap[0, 0] = 1.0
    with pytest.raises(ValueError, match="kb_overlap"):
        impl.stress_nonlocal(0, occupations[0], [SI_ANGULAR], overlap)


# ------------------------------------------------------ 25e-2d：GPU 驱动能力分支（热路径零 host）
def test_driver_gpu_branch_avoids_host_g_snapshots(resident) -> None:
    """GPU 驱动热路径不读 G 规模 host 快照（becp/局域/NLCC/Ewald 能量标量 device 自供）。"""
    session = resident["session"]
    impl = _impl(session)
    names = (
        "wfc",
        "kb_p",
        "rho_g",
        "rho_grid",
        "stress_g_cart",
        "stress_vxc_g",
        "stress_structure_factor",
        "stress_g_squared",
    )
    with ExitStack() as stack:
        spies = {
            name: stack.enter_context(patch.object(impl, name, wraps=getattr(impl, name)))
            for name in names
        }
        terms = stress_terms(
            session,
            resident["gpu"]["occupations"],
            resident["gpu"]["kweights"],
            resident["gpu"]["reference"]["energy_terms"],
            [SI_ANGULAR],
            ewald=resident["gpu"]["ewald"],
        )
    assert all(spy.call_count == 0 for spy in spies.values()), {
        name: spy.call_count for name, spy in spies.items() if spy.call_count
    }
    assert float(np.max(np.abs(np.asarray(terms.total)))) > 1e-6


def test_driver_device_branch_matches_explicit_host_scalar_feed(resident) -> None:
    """GPU 能力分支（传 ``None`` 设备自供）与旧 host 标量注入路径对照：``max|Δ| <= 1e-12``。"""
    session = resident["session"]
    impl = _impl(session)
    occupations = resident["gpu"]["occupations"]
    kweights = resident["gpu"]["kweights"]
    energies = resident["gpu"]["reference"]["energy_terms"]
    ewald = resident["gpu"]["ewald"]

    def term(status_6) -> np.ndarray:
        status, stress_6 = status_6
        assert int(status) == 0
        return voigt_to_matrix(stress_6)

    kinetic = np.zeros((3, 3))
    nonlocal_kb = np.zeros((3, 3))
    for ik, occupation in enumerate(occupations):
        weight = float(kweights[ik])
        kinetic += weight * term(impl.stress_kinetic(ik, occupation))
        overlap = np.asarray(session.wfc(ik), dtype=np.complex128)[: occupation.size] @ np.conj(
            np.asarray(session.kb_p(ik), dtype=np.complex128)
        )
        nonlocal_kb += weight * term(
            impl.stress_nonlocal(ik, occupation, [SI_ANGULAR], overlap)
        )
    g_count = int(np.asarray(ewald["g_cart"]).reshape(-1, 3).shape[0])
    pair_count = int(np.asarray(ewald["pair_distances"]).reshape(-1).size)
    old = {
        "kinetic": kinetic,
        "nonlocal_kb": nonlocal_kb,
        "hartree": term(impl.stress_hartree(float(energies["hartree"]))),
        "xc": term(impl.stress_xc(float(energies["xc"]))),
        "local": term(impl.stress_local(float(energies["vloc"]))),
        "ewald": term(
            impl.stress_ewald(
                _ewald_reciprocal_energy(ewald), float(ewald["total_charge"]), g_count, pair_count
            )
        ),
    }
    new = resident["gpu"]["terms"].terms()
    deviations = {
        name: float(np.max(np.abs(np.asarray(new[name]) - old[name]))) for name in TERM_NAMES
    }
    assert max(deviations.values()) <= 1e-12, deviations
    print(f"[25e-2d] GPU 驱动切换前后 max|Δ| = {max(deviations.values()):.3e} {deviations}")


# ----------------------------------------------------------------------- 就绪守卫 / 视图语义
def _forces_ready_session(species: int = 1, natom: int = 2) -> Session:
    """setup + 五组备料（含 forces）但**不** allocate_stress 的 GPU session（守卫测试专用）。"""
    session = Session(backend="gpu")
    session.setup(*si_setup_args())
    _allocate_groups(session, species, natom)
    return session


def _allocate_groups(session: Session, species: int = 1, natom: int = 2) -> None:
    """setup 之后的五组驻留 + pwproj F 组元数据（计数改 mapping 元数据，25e-2b）。"""
    index = np.arange(natom, dtype=np.int32) % species
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(np.tile(SI_ANGULAR, species), natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom,
        [SI_ANGULAR] * species,
        [4] * species,
        np.zeros(species, dtype=np.uint8),
        index,
        SI_CUTOFF_RHO,
    )
    session.allocate_pwproj(
        natom,
        [SI_ANGULAR] * species,
        [np.zeros(SI_ANGULAR.size, dtype=np.int32)] * species,
        [4] * species,
    )
    atoms = [int(np.count_nonzero(index == kappa)) for kappa in range(species)]
    remember_mapping(
        session,
        AtomicRadialFlattenedMapping(
            atoms,
            [[int(level) for level in SI_ANGULAR]] * species,
            [{int(level): 1 for level in SI_ANGULAR}] * species,
            species_index=index,
        ),
    )


def test_stress_primitives_require_allocate_stress() -> None:
    """未 ``allocate_stress`` 就调原语 ⇒ RuntimeError，消息点明须先 ``allocate_stress(alpha)``。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        assert impl.stress_ready is False
        assert impl.stress_alpha == 0.0
        with pytest.raises(RuntimeError, match="allocate_stress"):
            impl.stress_kinetic(0, np.full(SI_NBAND, 2.0))
        with pytest.raises(RuntimeError, match="allocate_stress"):
            impl.stress_hartree(0.0)
        with pytest.raises(RuntimeError, match="allocate_stress"):
            impl.stress_ewald(0.0, 8.0, 0, 0)
    finally:
        session.clean()


def test_resetup_invalidates_stress_staging() -> None:
    """``setup`` 可重入（跨运行复用同一 workspace）⇒ 已备料的 stress 组失效，守卫重新生效。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        impl.allocate_stress(0.2)
        assert impl.stress_ready is True
        assert impl.stress_alpha == pytest.approx(0.2)
        session.setup(*si_setup_args())
        assert _impl(session).stress_ready is False
        _allocate_groups(session)
        assert _impl(session).stress_ready is False
        with pytest.raises(RuntimeError, match="allocate_stress"):
            _impl(session).stress_kinetic(0, np.full(SI_NBAND, 2.0))
    finally:
        session.clean()


def test_allocate_stress_requires_positive_alpha() -> None:
    """``alpha`` 必须为正（Bohr⁻²，Ewald 分裂参数）。"""
    session = _forces_ready_session()
    try:
        with pytest.raises(ValueError, match="alpha"):
            _impl(session).allocate_stress(0.0)
    finally:
        session.clean()


def test_allocate_stress_accepts_multiple_species_slots() -> None:
    """18c：多物种不再被拒（``stress.h`` 单物种假设已由逐物种槽位解除）。

    旧断言「``alpha`` 必须为正 + 多物种被拒」后的后半条随 ``allocate_stress`` 的守卫解除而作废；
    新的可观测契约是 **槽数 = ``allocate_forces`` 的物种数**（逐物种表各一槽）。
    """
    multi = _forces_ready_session(species=2)
    try:
        impl = _impl(multi)
        impl.allocate_stress(0.25)
        assert impl.stress_nspecies == 2
        assert [impl.stress_species_radial_size(kappa) for kappa in (0, 1)] == [4, 4]
        width = sum(2 * int(momentum) + 1 for momentum in SI_ANGULAR)
        assert [impl.stress_species_projector_count(kappa) for kappa in (0, 1)] == [
            SI_ANGULAR.size,
            SI_ANGULAR.size,
        ]
        # 每物种 1 原子（``_allocate_groups`` 把 natom=2 均分给 2 个物种）⇒ rank = 1 × 该物种列宽。
        assert [impl.stress_species_kb_rank(kappa) for kappa in (0, 1)] == [width, width]
        with pytest.raises(IndexError, match="物种槽"):
            impl.stress_local_radial(2)
    finally:
        multi.clean()


def test_capacity_is_growable_and_bounds_are_guarded() -> None:
    """Ewald/pair 表可增长（capacity = ``None``）⇒ 越界只由 ``g_count``/``pair_count`` 与表长兜住。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        impl.allocate_stress(0.25)
        assert impl.stress_ewald_g_capacity is None
        assert impl.stress_ewald_pair_capacity is None
        assert impl.stress_ewald_g_cart().shape == (0, 3)
        impl.push_stress_ewald_g_cart(np.zeros((3, 3)))
        impl.push_stress_ewald_g_squared(np.zeros(3))
        impl.push_stress_ewald_structure_factor(np.zeros(3, dtype=np.complex128))
        assert impl.stress_ewald_g_cart().shape == (3, 3)
        with pytest.raises(ValueError, match="超出 staging 表长"):
            impl.stress_ewald(0.0, 8.0, 4, 0)
        with pytest.raises(ValueError, match="超出 staging 表长"):
            impl.stress_ewald(0.0, 8.0, 0, 1)
    finally:
        session.clean()


def test_voigt_order_is_the_strain_component_order(resident) -> None:
    """六分量序 = :data:`adm.scf.stress_analytic.STRAIN_COMPONENTS`（xx,yy,zz,yz,xz,xy）。"""
    terms = resident["gpu"]["terms"]
    total = np.asarray(terms.total, dtype=np.float64)
    stress_6 = np.asarray(terms.voigt(), dtype=np.float64)
    for value, (row, column) in zip(stress_6, STRAIN_COMPONENTS):
        assert total[row, column] == pytest.approx(value)
        assert total[column, row] == pytest.approx(value)
