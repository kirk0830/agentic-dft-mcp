"""T3c-4b：解析应力的 **threads 绑定路径** 自测（``allocate_stress`` → staging → 七项求和）。

被测（只测装配）：``python/adm/session/_stress.py`` 的 staging 装配 + 逐 k 核调用 + 七项求和，
以及它调的 ``context_stress_*`` 七个绑定原语（``src/binding/context_kernels.cpp``）。数值核
``src/scf/stress*.cpp`` 本卡**零改**，其 golden 钉死仍在 ctest。

**G 集合口径（为什么必须喂同一批行）**：绑定核对 ``rho_g()`` / ``stress_g_cart()`` 的**整批驻留行**
求和（threads 轨密度布局是 fullmesh ⇒ ``ng_local_density == npt``，本体系 9261 行），而
:func:`adm.scf.stress_analytic.calc_stress_analytic` 缺省按 cutoff **重枚举球**（本体系 515 行）。
两者不是同一集合，直接相减得到的是"截断差"而不是实现差。故参考侧显式传 ``g_cart`` = 驻留行序的
G、``rho_g`` = 驻留视图——同一批输入下逐项比对才是可判等的（这也是 ``_stress`` 模块 docstring
里"对照时须喂同一批 g_cart"的落地）。

**期望值三条腿**（互不引用被测装配的数值）
1. **同批次 numpy 参考**（``calc_stress_analytic``，独立转写）：逐项 + 总装容差 ``1e-10``。
   参考侧自身已被钉到 golden——``tests/python/test_stress_analytic.py`` 断言「numpy 参考 ↔
   golden ``analytic_*``」``1e-12`` 且「golden ``analytic_*`` ↔ golden ``fd_*``」``1e-6``；
   数值核 ↔ golden 由 ctest 的 ``stress_test`` / ``stress_local_test`` / ``stress_nlcc_test`` /
   ``stress_ewald_test`` / ``stress_nonlocal_test`` / ``stress_total_test`` 钉。故这里的 1e-10
   是**两个各自已被钉住的实现**之间的一致性余量，不是自证。
2. **k 权重只乘一次 / 全局项只加一次**：kweights 翻倍重跑装配，逐 k 两项必须恰好 ×2、五项全局项
   必须逐位不变（Python k 循环唯一可能犯的约定错误）。
3. **总闭合**：绑定路径**总**应力 vs 全 SCF 有限差分 :func:`adm.scf.stress.calc_stress`，容差
   ``1e-3`` Hartree/Bohr³（16c-4a 口径）。来源是两条腿枚举的 G 集合不同（绑定侧驻留全网格 vs
   FD 侧按应变重枚举硬截断球）⇒ 壳层跳变（BL-stress-analytic-06 :28-31 / ADR-0042 D7）；
   公式本身在同批次输入下只差 1e-12（腿 1）。这一腿钉住跨项约定（k 权重、全局项次数、1/Ω 幂）。

范围：``nspin=1`` / LDA(``lda_pz``) / NCPP **单物种**；NLCC 项单独一节（``stress.h`` 标实验性）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_session/test_stress_binding.py
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import (
    PP_PATH,
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_FRACTIONAL,
    SI_LATTICE_ANGSTROM,
    SI_NBAND,
    diamond_cell,
    enumerate_planewaves,
    make_session,
    read_upf,
    si_input,
)

from adm.scf import calc_rho_from_core, calc_structure_factor, fft_g_to_grid, fft_grid_to_g
from adm.scf import prepare_input
from adm.scf.potential import calc_exc_vxc_lda_pz
from adm.scf.stress import calc_stress
from adm.scf.stress_analytic import (
    STRAIN_COMPONENTS,
    calc_stress_analytic,
    ewald_reference,
)
from adm.session import Session, reference_scf
from adm.session._layout import density_g_rows, density_rows, mesh_point_count, scatter_rows
from adm.session._stress import allocate_stress, init_stress_staging, stress_terms

#: 参考 SCF 的收敛门（与 test_stress_analytic.py 的 closed-loop 同一档：应力是能量二阶量）。
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 绑定核 vs 同批次 numpy 参考（两端各自已被 golden 钉到 1e-12，实测 ~1e-13 相对）。
TERM_TOL = 1e-10
#: 总装 vs 同批次参考（比逐项略松：多一次七项加法顺序差）。
TOTAL_TOL = 1e-9
#: 总应力 vs 全 SCF FD（壳层跳变；16c-4a 口径）。
CLOSURE_TOL = 1e-3
STRAIN_STEP = 1e-3
#: 六项（NLCC 另测；``use_nlcc=False`` 时该项恒为零矩阵）。
TERM_NAMES = ("kinetic", "hartree", "xc", "local", "nonlocal_kb", "ewald")


def _resident_g_cart(session: Session) -> np.ndarray:
    """驻留密度行序的 G（Bohr⁻¹）：核实际求和的那一批行（本测试独立重算，不用 ``_stress`` 的）。"""
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    return triples @ np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)


def _occupations(reference: dict) -> list[np.ndarray]:
    """``reference["occupation"]``：单 k 是一维数组（``run_scf`` 契约），统一成 per-k list。"""
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def _core_grid(session: Session, upf: dict, basis: dict, positions: np.ndarray) -> np.ndarray:
    """NLCC 芯**体**密度 ρ_c(r)（Bohr⁻³，C-order）：UPF ``nlcc`` → ρ_c(G) → iFFT。"""
    g_cart = np.asarray(basis["g_cart"], dtype=np.float64)
    core_g = calc_rho_from_core(
        np.linalg.norm(g_cart, axis=1),
        calc_structure_factor(g_cart, positions),
        upf["mesh"]["r"],
        upf["mesh"]["rab"],
        np.asarray(upf["nlcc"], dtype=np.float64),
        float(session.volume),
    )
    return np.real(fft_g_to_grid(core_g, basis["grid_shape"]))


def _vxc_rows(session: Session, rho_core_grid: np.ndarray) -> np.ndarray:
    """纯 ``v_xc(G)``（驻留密度行序）：``ρ_total = ρ_val + ρ_core`` 的 PZ 势一次 FFT。"""
    valence = scatter_rows(
        np.asarray(session.rho_grid()), density_rows(session), mesh_point_count(session)
    )
    _, vxc_grid = calc_exc_vxc_lda_pz(valence + np.asarray(rho_core_grid, dtype=np.float64))
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    return np.asarray(fft_grid_to_g(vxc_grid, shape), dtype=np.complex128)[density_g_rows(session)]


def _impl(session: Session):
    """``stress`` 面（``allocate_stress`` / ``stress_*``）在本卡只到实现层；facade 公开追加归 16c-4c。"""
    return session._impl


def _reference_state(session: Session, upf: dict, ewald: dict, occupations, kweights) -> dict:
    """同批次输入的 ``calc_stress_analytic`` state。

    故意**不**给 ``structure_factor``（参考自己由 positions 算）与 ``vxc_g``（NLCC 一节才给），
    使装配侧与参考侧的表来源互不复制。
    """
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


@pytest.fixture(scope="module")
def resident():
    """Si 金刚石 Γ-only 紧收敛参考 SCF + 应力备料；产出绑定路径结果与同批次参考各一份。"""
    upf = read_upf(PP_PATH)
    session = Session()
    try:
        reference = reference_scf(
            session, prepare_input(si_input()), use_nlcc=False, **TIGHT_SCF
        )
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
        yield {
            "session": session,
            "upf": upf,
            "reference": reference,
            "ewald": ewald,
            "positions": positions,
            "occupations": occupations,
            "kweights": kweights,
            "terms": terms,
            "expected": expected,
        }
    finally:
        session.clean()


# ----------------------------------------------------------------- 腿 1：逐项 / 总装 vs 参考
@pytest.mark.parametrize("name", TERM_NAMES)
def test_term_matches_reference_on_identical_rows(resident, name) -> None:
    """七项逐分量：同一批驻留行的 G/ρ/wfc 下，绑定核必须复现 numpy 参考（``1e-10`` 相对）。"""
    mine = np.asarray(resident["terms"].terms()[name], dtype=np.float64)
    expected = np.asarray(resident["expected"].terms()[name], dtype=np.float64)
    scale = max(float(np.max(np.abs(expected))), 1.0)
    deviation = float(np.max(np.abs(mine - expected)))
    assert float(np.max(np.abs(expected))) > 1e-6, f"{name}: 参考项恒为零 ⇒ 本对照没有区分度"
    assert deviation < TERM_TOL * scale, f"{name}: |binding - reference| = {deviation:.3e}"


def test_nlcc_term_stays_zero_without_core_density(resident) -> None:
    """``use_nlcc=False``（与参考 SCF 的 XC 输入密度一致）⇒ ⑦ 恒为零矩阵，两侧都不许有残值。"""
    assert not np.any(resident["terms"].nlcc)
    assert not np.any(resident["expected"].nlcc)


def test_total_matches_reference_total(resident) -> None:
    """总装：七项之和与参考总装逐分量一致（k 权重已在两侧各乘一次）。"""
    mine = np.asarray(resident["terms"].total, dtype=np.float64)
    expected = np.asarray(resident["expected"].total, dtype=np.float64)
    scale = max(float(np.max(np.abs(expected))), 1.0)
    deviation = float(np.max(np.abs(mine - expected)))
    assert deviation < TOTAL_TOL * scale, f"total: |binding - reference| = {deviation:.3e}"
    assert float(np.max(np.abs(expected))) > 1e-3


# --------------------------------------------------- 腿 2：k 权重只乘一次 / 全局项只加一次
def test_kweight_multiplies_only_the_per_k_terms(resident) -> None:
    """kweights 翻倍重跑：逐 k 两项恰好 ×2，五项全局项逐位不变（Python k 循环的约定锚）。"""
    doubled = stress_terms(
        resident["session"],
        resident["occupations"],
        2.0 * resident["kweights"],
        resident["reference"]["energy_terms"],
        [SI_ANGULAR],
        ewald=resident["ewald"],
    )
    base = resident["terms"].terms()
    for name in ("kinetic", "nonlocal_kb"):
        assert np.array_equal(doubled.terms()[name], 2.0 * base[name]), name
    for name in ("hartree", "xc", "local", "ewald", "nlcc"):
        assert np.array_equal(doubled.terms()[name], base[name]), name


# ---------------------------------------------------------- 腿 3：总闭合 vs 全 SCF 有限差分
def test_total_closes_against_full_scf_finite_difference(resident) -> None:
    """总应力 vs ``calc_stress``（12 次紧 SCF、按应变重枚举球）：``1e-3``（壳层跳变，见模块文档）。"""
    finite_difference = np.asarray(
        calc_stress(
            diamond_cell(SI_LATTICE_ANGSTROM),
            SI_FRACTIONAL @ diamond_cell(SI_LATTICE_ANGSTROM),
            ["Si", "Si"],
            [1, 1, 1],
            SI_CUTOFF_HARTREE,
            "lda_pz",
            str(PP_PATH),
            strain_step=STRAIN_STEP,
            scf_options=dict(TIGHT_SCF, use_nlcc=False),
        ),
        dtype=np.float64,
    )
    deviation = float(np.max(np.abs(np.asarray(resident["terms"].total) - finite_difference)))
    assert deviation < CLOSURE_TOL, f"max|binding - fd| = {deviation:.3e} >= {CLOSURE_TOL:.1e}"


# ------------------------------------------------------------------- NLCC（实验性，单节）
def test_nlcc_term_matches_reference_with_core_density(resident) -> None:
    """⑦ 实验性项：喂测试自算的 ``ρ_c(r)``/``v_xc(G)`` 后，绑定核复现参考（含 staging 填充）。"""
    session, upf = resident["session"], resident["upf"]
    basis = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    core_grid = _core_grid(session, upf, basis, resident["positions"])
    energies = dict(resident["reference"]["energy_terms"])
    init_stress_staging(
        session,
        upf,
        resident["positions"],
        np.asarray(session.charges(), dtype=np.float64).ravel(),
        resident["ewald"],
        use_nlcc=True,
        rho_core_grid=core_grid,
    )
    mine = stress_terms(
        session,
        resident["occupations"],
        resident["kweights"],
        energies,
        [SI_ANGULAR],
        ewald=resident["ewald"],
        use_nlcc=True,
    )
    state = _reference_state(
        session, upf, resident["ewald"], resident["occupations"], resident["kweights"]
    )
    state["core_radial"] = np.asarray(upf["nlcc"], dtype=np.float64)
    state["vxc_g"] = _vxc_rows(session, core_grid)
    expected = calc_stress_analytic(state)
    deviation = float(np.max(np.abs(np.asarray(mine.nlcc) - np.asarray(expected.nlcc))))
    scale = max(float(np.max(np.abs(expected.nlcc))), 1.0)
    assert float(np.max(np.abs(expected.nlcc))) > 1e-6, "参考 ⑦ 恒为零 ⇒ 本对照没有区分度"
    assert deviation < TERM_TOL * scale, f"nlcc: |binding - reference| = {deviation:.3e}"


def test_threads_stress_nonlocal_consumes_resident_block_not_e_coupling(resident) -> None:
    """25f-4 / 25e-3b：threads 应力核消费驻留逐物种块 ``kb_c_block``（E 组耦合槽已删）。

    钉消费：把驻留块清零后 stress_nonlocal 结果必须改变（禁旁路读别处）；恢复后逐位回到基线。
    """
    session = resident["session"]
    impl = _impl(session)
    occupation = np.asarray(resident["occupations"][0], dtype=np.float64)
    coefficients = np.asarray(session.wfc(0), dtype=np.complex128)[: occupation.size]
    projectors = np.asarray(session.kb_p(0), dtype=np.complex128)
    overlap = coefficients @ np.conj(projectors)
    status, before = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap)
    assert int(status) == 0
    assert np.any(np.asarray(before)), "基线非局域应力须非零（否则消费对照没有区分度）"
    block = np.asarray(impl._context.kb_c_block(0), dtype=np.float64).copy()
    impl._context.push_kb_c_block(0, np.zeros(block.size, dtype=np.float64))
    try:
        status_zero, after = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap)
        assert int(status_zero) == 0
        assert not np.array_equal(np.asarray(after), np.asarray(before)), (
            "驻留耦合块清零后 stress_nonlocal 不变 ⇒ 未消费 kb_c_block"
        )
    finally:
        impl._context.push_kb_c_block(0, block.reshape(-1))
    status_back, restored = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap)
    assert int(status_back) == 0
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(before))


# ----------------------------------------------------------------------- 就绪守卫 / 视图语义
def _forces_ready_session(natom: int = 2, species: int = 1):
    """setup + 六组备料（含 forces + pwproj）但**不** allocate_stress 的 session（守卫测试专用）。

    25e-3b：D 径向四槽删除后 ``allocate_stress`` 的前置 = pwproj F 组就绪（``prepare_stress``
    由 F 组计数定尺），故 forces-ready 语义含 ``allocate_pwproj``。
    """
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(np.tile(SI_ANGULAR, species), natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom,
        [SI_ANGULAR] * species,
        [4] * species,
        np.zeros(species, dtype=np.uint8),
        np.arange(natom, dtype=np.int32) % species,
        SI_CUTOFF_RHO,
    )
    session.allocate_pwproj(
        natom,
        [SI_ANGULAR] * species,
        [np.zeros(SI_ANGULAR.size, dtype=np.int32)] * species,
        [4] * species,
    )
    return session


STRESS_PRIMITIVE_CALLS = {
    "stress_kinetic": lambda impl: impl.stress_kinetic(0, np.zeros(SI_NBAND)),
    "stress_nonlocal": lambda impl: impl.stress_nonlocal(
        0, np.zeros(SI_NBAND), [SI_ANGULAR], np.zeros((SI_NBAND, 1), dtype=np.complex128)
    ),
    "stress_hartree": lambda impl: impl.stress_hartree(0.0),
    "stress_xc": lambda impl: impl.stress_xc(0.0),
    "stress_local": lambda impl: impl.stress_local(0.0),
    "stress_nlcc": lambda impl: impl.stress_nlcc(0.0),
    "stress_ewald": lambda impl: impl.stress_ewald(0.0, 8.0, 0, 0),
}


def test_stress_primitives_require_allocate_stress() -> None:
    """未 ``allocate_stress`` 就调七项原语 ⇒ RuntimeError，且消息点明缺的前置（不静默用未分配 scratch）。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        assert impl.stress_ready is False
        assert impl.stress_alpha == 0.0
        with pytest.raises(RuntimeError, match="stress_kinetic.*allocate_stress"):
            impl.stress_kinetic(0, np.full(SI_NBAND, 2.0))
        with pytest.raises(RuntimeError, match="stress_ewald.*allocate_stress"):
            impl.stress_ewald(0.0, 8.0, 0, 0)
    finally:
        session.clean()


def test_stress_guard_wording_names_the_public_primitive() -> None:
    """七 op 未就绪消息钉死公开口径：含该原语名 + ``allocate_stress``，不露 C++ 内部名。

    threads 轨的 C++ 侧只有 pybind assert（文案 ``stress 原语须先 prepare_stress``），措辞统一
    在 Python 包装层做，故这里同时钉住「内部名不出现」——否则用户会看到两套名字。
    """
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        for name, call in STRESS_PRIMITIVE_CALLS.items():
            with pytest.raises(RuntimeError) as caught:
                call(impl)
            message = str(caught.value)
            assert name in message, message
            assert "allocate_stress" in message, message
            assert "prepare_stress" not in message, message
    finally:
        session.clean()


def test_allocate_stress_rejects_bad_alpha_and_species_mismatch() -> None:
    """``alpha`` 必须为正（Bohr⁻²）；逐物种槽数取 ``prepare_forces`` 的物种数，故：

    多物种 ``allocate_stress`` **被接受**（wave-7/18b：逐物种槽位 = 物种数，求和循环在 Python
    驱动层，见 ``_stress_species``），而物种数为 0 的体系被拒（无槽可建）。
    """
    session = _forces_ready_session()
    try:
        with pytest.raises(ValueError, match="alpha"):
            _impl(session).allocate_stress(0.0)
    finally:
        session.clean()
    multi = _forces_ready_session(species=2)
    try:
        _impl(multi).allocate_stress(0.25)
        assert int(_impl(multi).stress_nspecies) == 2
        assert int(_impl(multi).stress_species_kb_rank(1)) > 0
    finally:
        multi.clean()


def test_resetup_invalidates_stress_staging() -> None:
    """``setup`` 可重入（F7 重建链）⇒ 已备料的 stress 组失效，守卫重新生效。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        impl.allocate_stress(0.2)
        assert impl.stress_ready is True
        assert impl.stress_alpha == pytest.approx(0.2)
        session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.zeros((1, 3)))
        assert _impl(session).stress_ready is False
        with pytest.raises(RuntimeError, match="stress_kinetic"):
            _impl(session).stress_kinetic(0, np.full(SI_NBAND, 2.0))
    finally:
        session.clean()


def test_reallocate_stress_resets_staging_tables() -> None:
    """重跑 ``allocate_stress`` ⇒ 表被重建为零（借用契约：旧视图悬垂，须重新取视图）。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        impl.allocate_stress(0.2)
        impl.push_stress_g_cart(np.ones_like(np.asarray(impl.stress_g_cart())))
        assert np.all(np.asarray(impl.stress_g_cart()) == 1.0)
        impl.allocate_stress(0.2)
        assert not np.any(np.asarray(impl.stress_g_cart()))
        assert np.asarray(impl.stress_g_cart()).shape[1] == 3
    finally:
        session.clean()


def test_stress_ewald_count_beyond_capacity_is_rejected() -> None:
    """``g_count``/``pair_count`` 超出 ``allocate_stress`` 的容量 ⇒ ValueError（α 必须与能量侧同一值）。"""
    session = _forces_ready_session()
    impl = _impl(session)
    try:
        impl.allocate_stress(0.25)
        capacity = int(impl.stress_ewald_g_capacity)
        pairs = int(impl.stress_ewald_pair_capacity)
        assert capacity > 0 and pairs > 0
        with pytest.raises(ValueError, match="容量"):
            impl.stress_ewald(0.0, 8.0, capacity + 1, 0)
        with pytest.raises(ValueError, match="容量"):
            impl.stress_ewald(0.0, 8.0, 0, pairs + 1)
    finally:
        session.clean()


def test_voigt_order_is_the_strain_component_order() -> None:
    """``voigt_to_matrix`` 是参考 :func:`adm.scf.stress_analytic.voigt` 的逆，且序与 golden 一致。"""
    from adm.session._stress import voigt_to_matrix

    stress_6 = np.arange(1.0, 7.0)
    matrix = voigt_to_matrix(stress_6)
    assert np.array_equal(matrix, matrix.T)
    for value, (row, column) in zip(stress_6, STRAIN_COMPONENTS):
        assert matrix[row, column] == value and matrix[column, row] == value
