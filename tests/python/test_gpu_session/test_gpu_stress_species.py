"""wave-7/18c：解析应力**多物种**的 GPU 轨自测（逐物种 device staging + 逐物种调核累加）。

**被测**

1. ``python/adm/session/_gpu/stress.py`` 的逐物种原语面：``stress_nspecies`` /
   ``stress_species_{projector_count,radial_size,kb_rank}(κ)`` / 逐物种视图与写点（``kappa`` 参数）
   / ``stress_local(E_loc,κ)`` / ``stress_nlcc(E_cc,κ)`` / ``stress_nonlocal(...,κ)``。
2. ``python/adm/session/_gpu/workspace.py:allocate_stress``：逐物种 staging 槽位（device 驻留）与
   ``residency_bytes`` 诊断里的**逐物种增量**。
3. 共享驱动层 :mod:`adm.session._stress_species`（18b 交付）在 GPU 轨上走通：``stress_terms`` 按
   物种数分派 → 逐物种调核 → ``(3, 3)`` 累加（25e-2c 起逐物种原语在 device 上算
   :mod:`adm.scf.stress_gpu`，冻结 numpy 核作对照参考；无第二套公式）。

**期望值来源（三条腿，互不引用被测装配的数值）**

- **同批次 numpy 参考**：``calc_stress_analytic`` 的**多物种**分支（``state["species"]`` = 逐物种袋），
  喂**同一批驻留行**的 ``g_cart``/``rho_g``/``wfc``/``g_shifted``。容差 ``1e-12``（本卡验收线）。
- **``charges[0]`` 隐患回归（本卡硬项）**：物种 ``κ`` 的局域项必须用**该物种自己的** ``Z_κ``。
  ``h2si_triclinic``（H 在前 ⇒ 原子 0 电荷 = 1，Si = 4）用同一个冻结核按**错约定**（每物种都喂
  ``Z_0``）重建错值，断言错值与正确装配差 ≥ ``1e-3``（对角与上三角都有差：``Z`` 进 ``short_range``
  表），正确装配与参考差 ≤ ``1e-12``； ``Σ_κ E_loc,κ`` 必须回到 SCF 的 ``energies["vloc"]``。
- **G=0 对角陷阱**（BL-stress-multispecies 风险 2）：每物种都喂**总** ``E_loc`` 会让对角被放大
  ``nspecies`` 倍——同款错值重建后断言可区分。

**两个构型（与 18b 同构型，覆盖不同物种形貌）**

- ``c_si_zincblende``：Si + C 闪锌矿（两物种**都有** ``PP_NLCC``，每物种 1 原子，立方对称）。
- ``h2si_triclinic``：H + H + Si 三斜（物种 0 有 2 原子；H **无** ``PP_NLCC`` ⇒ 钉住 ⑦ 跳过无芯
  物种；全部原子在一般位置 ⇒ 钉住逐物种 KB 相位只用本物种原子子集；**混合 Z** ⇒ 钉 ``charges[0]``）。

**Voigt 口径**：两侧的 ``(3, 3)`` 都对称（19b 起参考层 ⑤ 也镜像填充下三角），Voigt 6 是唯一
真值 ⇒ 两侧统一取 6 分量对比（同 18b 文件的理由）。

**分工**：纯槽位/写点形状/``clean()`` 归零/``kb_p`` 物种列块这些"不跑 SCF"的备料测在
``test_gpu_stress_species_staging.py``（同一构型族），本文件只放需要紧收敛参考态的数值对照。

运行（abk-gpu 环境；见 ``docs/env`` 的 NV / CUDA_PATH 段）：
    python -m pytest tests/python/test_gpu_session/test_gpu_stress_species.py
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import Session, gpu_only
from si_fixtures import PP_PATH, read_upf
from test_scf.conftest import H_PP_PATH, diamond_cell

from adm.scf import (
    BOHR_PER_ANGSTROM,
    calc_exc_vxc_lda_pz,
    calc_rho_from_core,
    calc_structure_factor,
    fft_g_to_grid,
    fft_grid_to_g,
    prepare_input,
)
from adm.scf.potential import calc_vloc
from adm.scf.stress_analytic import (
    _local_radial,
    calc_stress_analytic,
    calc_stress_local_analytic,
    ewald_reference,
    voigt,
)
from adm.scf.stress_multispecies import species_tables_list
from adm.session import reference_scf
from adm.session._layout import density_g_rows, density_rows, mesh_point_count, scatter_rows
from adm.session._reference import _angular_by_species
from adm.session._stress import (
    allocate_stress,
    init_stress_staging,
    stress_g_cart_rows,
    stress_terms,
    voigt_to_matrix,
)
from adm.session._stress_species import _local_energies, _species_columns

pytestmark = gpu_only

#: 参考 SCF 的收敛门（与 18b threads 文件同一档：应力是能量二阶量）。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 绑定装配 vs 同批次 numpy 参考（本卡验收线）。
TERM_TOL = 1e-12
#: 总装 vs 同批次参考（多一次七项加法顺序差）。
TOTAL_TOL = 1e-12
#: 错值变体（G=0 对角放大 / ``charges[0]`` 当全体系 Z）的最小可区分差。
TRAP_TOL = 1e-3
#: 六项（⑦ 单独一节：``use_nlcc=False`` 时该项恒为零矩阵）。
TERM_NAMES = ("kinetic", "hartree", "xc", "local", "nonlocal_kb", "ewald")
C_PP_PATH = "tests/data/C.LDA.UPF"

#: 两个多物种构型：``cell``/``fractional`` 为 Bohr 与分数坐标（``pp_paths`` 序 = 物种号序）。
CASES = (
    {
        "name": "c_si_zincblende",
        "cell": diamond_cell(4.36) * BOHR_PER_ANGSTROM,
        "fractional": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
        "symbols": ["Si", "C"],
        "pp_paths": (PP_PATH, C_PP_PATH),
        "cutoff": 20.0,
        "species_index": [0, 1],
        "coreless": [],
        "mixed_z": False,
    },
    {
        "name": "h2si_triclinic",
        "cell": np.array([[6.0, 0.0, 0.0], [0.9, 6.8, 0.0], [0.3, 0.6, 7.5]]),
        "fractional": np.array(
            [[0.05, 0.08, 0.06], [0.62, 0.44, 0.30], [0.30, 0.72, 0.74]]
        ),
        "symbols": ["H", "H", "Si"],
        "pp_paths": (H_PP_PATH, PP_PATH),
        "cutoff": 20.0,
        "species_index": [0, 0, 1],
        "coreless": [0],
        "mixed_z": True,
    },
)


# --------------------------------------------------------------------------- 共享 helper
def _impl(session: Session):
    """应力面（逐物种原语 + ``kappa``）在实现层测（facade 公开追加归 16c-4c/3）。"""
    return session._impl


def _occupations(reference: dict) -> list[np.ndarray]:
    """``reference["occupation"]``：单 k 是一维数组（``run_scf`` 契约），统一成 per-k list。"""
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def _grid_shape(session: Session) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _scatter_vectors(values: np.ndarray, rows: np.ndarray, npt: int) -> np.ndarray:
    """密度行序的 ``(ng, 3)`` 张量 → C-order 全网格（``scatter_rows`` 只管一列，逐列铺）。"""
    return np.stack(
        [scatter_rows(values[:, axis], rows, npt) for axis in range(values.shape[1])], axis=1
    )


def _core_density_grid(session: Session, bags, index, positions, volume) -> np.ndarray:
    """``Σ_κ ρ_c,κ(r)``（C-order 全网格，Bohr⁻³）：逐物种 ``calc_rho_from_core`` + iFFT 相加。"""
    rows = density_g_rows(session)
    npt = mesh_point_count(session)
    if np.unique(rows).size != npt:
        raise AssertionError("density 倒空间布局不是 fullmesh：本 helper 的 C-order 桥不适用")
    g_cart = _scatter_vectors(stress_g_cart_rows(session), rows, npt)
    g_norm = np.linalg.norm(g_cart, axis=1)
    shape = _grid_shape(session)
    total = np.zeros(npt)
    for kappa, bag in enumerate(bags):
        if bag["nlcc"] is None:
            continue
        total += np.real(
            fft_g_to_grid(
                calc_rho_from_core(
                    g_norm,
                    calc_structure_factor(
                        g_cart, np.asarray(positions)[np.asarray(index) == kappa]
                    ),
                    np.asarray(bag["mesh"]["r"], dtype=np.float64),
                    np.asarray(bag["mesh"]["rab"], dtype=np.float64),
                    np.asarray(bag["nlcc"], dtype=np.float64),
                    float(volume),
                ),
                shape,
            )
        )
    return total


def _vxc_rows(session: Session, core_grid: np.ndarray) -> np.ndarray:
    """纯 ``v_xc(G)``（密度行序）：``ρ_total = ρ_val + ρ_core`` 的 PZ 势一次 FFT（独立重算）。"""
    valence = scatter_rows(
        np.asarray(session.rho_grid()), density_rows(session), mesh_point_count(session)
    )
    _, vxc_grid = calc_exc_vxc_lda_pz(valence + np.asarray(core_grid, dtype=np.float64))
    spectrum = np.asarray(fft_grid_to_g(vxc_grid, _grid_shape(session)), dtype=np.complex128)
    return spectrum[density_g_rows(session)]


def _reference_state(session, bags, ewald, occupations, kweights, case, vxc_g) -> dict:
    """同批次输入的 ``calc_stress_analytic`` 多物种 state（``species`` 袋 + ``species_index``）。"""
    return {
        "volume": float(session.volume),
        "cutoff": float(case["cutoff"]),
        "g_cart": stress_g_cart_rows(session),
        "rho_g": np.asarray(session.rho_g(), dtype=np.complex128).copy(),
        "rho_grid": scatter_rows(
            np.asarray(session.rho_grid()), density_rows(session), mesh_point_count(session)
        ),
        "positions": np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),
        "charges": np.asarray(session.charges(), dtype=np.float64).ravel(),
        "species_index": np.asarray(case["species_index"], dtype=np.int64),
        "species": species_tables_list(bags, use_nlcc=True),
        "vxc_g": vxc_g,
        "ewald": ewald,
        "k_states": [
            {
                "coefficients": np.asarray(session.wfc(ik), dtype=np.complex128).copy(),
                "occupation": occupations[ik],
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64).copy(),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(len(occupations))
        ],
    }


def _expected_staging_bytes(bags, counts, ranks, npt: int, ewald: dict) -> int:
    """逐物种 staging 的期望 device 字节数（从 UPF/ewald 事实独立推算，不读被测对象）。"""
    total = npt * (3 * 8 + 8 + 16)  # g_cart / g_squared / vxc_g
    total += npt * 16 * len(bags)  # 逐物种 S_κ
    for kappa, bag in enumerate(bags):
        mesh = int(np.asarray(bag["mesh"]["r"]).size)
        total += mesh * 8 * 2  # V_loc,κ + ρ_c,κ
        total += int(counts[kappa]) * 3 * 8  # positions_κ
        total += 8  # Z_κ（长 1 标量槽）
        total += int(ranks[kappa]) ** 2 * 8  # D_κ
    g_rows = int(np.asarray(ewald["g_cart"]).reshape(-1, 3).shape[0])
    pair = int(np.asarray(ewald["pair_distances"]).reshape(-1).size)
    return total + g_rows * (3 * 8 + 8 + 16) + pair * (3 * 8 + 8 + 8)


# ----------------------------------------------------------------------- 腿 1 夹具（真 SCF）
@pytest.fixture(scope="module", params=CASES, ids=[case["name"] for case in CASES])
def stage(request):
    """紧收敛参考 SCF → 多物种 staging（含 ⑦ 的芯表）→ GPU 七项 + 同批次参考各一份。"""
    case = request.param
    data = {
        "cell": np.asarray(case["cell"], dtype=np.float64) / BOHR_PER_ANGSTROM,
        "atoms": {
            "symbols": list(case["symbols"]),
            "positions": np.asarray(case["fractional"], dtype=np.float64).tolist(),
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": float(case["cutoff"]),
        "xc": "lda_pz",
        "pp_path": [str(path) for path in case["pp_paths"]],
    }
    config = prepare_input(data)
    assert list(np.asarray(config["species_index"], dtype=np.int64)) == case["species_index"]
    bags = [read_upf(str(path)) for path in case["pp_paths"]]
    session = Session(backend="gpu")
    try:
        reference = reference_scf(session, config, use_nlcc=False, **TIGHT_SCF)
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        index = np.asarray(config["species_index"], dtype=np.int32)
        ewald = ewald_reference(
            np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
            positions,
            charges,
            float(case["cutoff"]),
            float(session.volume),
        )
        core_grid = _core_density_grid(session, bags, index, positions, session.volume)
        vxc_g = _vxc_rows(session, core_grid)
        impl = _impl(session)
        before = impl.residency_bytes()
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session,
            bags,
            positions,
            charges,
            ewald,
            use_nlcc=True,
            rho_core_grid=core_grid,
            species_index=index,
        )
        after = impl.residency_bytes()
        occupations = _occupations(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        angular = _angular_by_species(bags)
        terms = stress_terms(
            session, occupations, kweights, reference["energy_terms"], angular, ewald=ewald
        )
        with_nlcc = stress_terms(
            session,
            occupations,
            kweights,
            reference["energy_terms"],
            angular,
            ewald=ewald,
            use_nlcc=True,
        )
        expected = calc_stress_analytic(
            _reference_state(session, bags, ewald, occupations, kweights, case, vxc_g)
        )
        counts = [int(np.count_nonzero(index == kappa)) for kappa in range(len(bags))]
        ranks = [int(impl.stress_species_kb_rank(kappa)) for kappa in range(len(bags))]
        yield {
            "case": case,
            "session": session,
            "bags": bags,
            "index": index,
            "positions": positions,
            "charges": charges,
            "counts": counts,
            "ranks": ranks,
            "npt": mesh_point_count(session),
            "reference": reference,
            "ewald": ewald,
            "occupations": occupations,
            "kweights": kweights,
            "angular": angular,
            "terms": terms,
            "with_nlcc": with_nlcc,
            "expected": expected,
            "residency_before": before,
            "residency_after": after,
            "vxc_g": vxc_g,
        }
    finally:
        session.clean()


# ------------------------------------------------------- 腿 1：逐项 / 总装 vs 同批次参考
@pytest.mark.parametrize("name", TERM_NAMES)
def test_term_matches_reference_on_identical_rows(stage, name) -> None:
    """七项逐项：同一批驻留行的 G/ρ/wfc 下，多物种装配必须复现 numpy 参考（``1e-12``）。"""
    mine = voigt(np.asarray(stage["terms"].terms()[name], dtype=np.float64))
    expected = voigt(np.asarray(stage["expected"].terms()[name], dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-6, f"{name}: 参考项恒为零 ⇒ 本对照没有区分度"
    deviation = float(np.max(np.abs(mine - expected)))
    assert deviation < TERM_TOL, f"{name}: |gpu - reference| = {deviation:.3e}"


def test_total_matches_reference_total(stage) -> None:
    """总装（含 ⑦，与参考的项集一致）：七项之和逐分量一致（k 权重在两侧各乘一次）。"""
    mine = voigt(np.asarray(stage["with_nlcc"].total, dtype=np.float64))
    expected = voigt(np.asarray(stage["expected"].total, dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-3
    deviation = float(np.max(np.abs(mine - expected)))
    assert deviation < TOTAL_TOL, f"total: |gpu - reference| = {deviation:.3e}"


@pytest.mark.parametrize("name", TERM_NAMES + ("nlcc",))
def test_term_matrices_are_symmetric(stage, name) -> None:
    """``voigt_to_matrix`` 逐项给出对称 ``(3, 3)``（Voigt 6 是唯一真值，镜像不是独立分量）。"""
    matrix = np.asarray(stage["with_nlcc"].terms()[name], dtype=np.float64)
    assert np.array_equal(matrix, matrix.T), name


# --------------------------------------------- 腿 2：TrapPinning（G=0 对角 / charges[0] 隐患）
def _local_terms(bags, factors, energies, charges, g_cart, rho_g, volume) -> list[np.ndarray]:
    """逐物种局域项 ``(3, 3)``（含对角标量替换）：与 GPU 原语同一公式口径。

    只在**错值**重建（``charges``/``energies`` 按错约定喂）与"独立装配"两处使用；被测装配的数值
    仍全部来自 ``GpuSession`` 原语。
    """
    terms = []
    for kappa, bag in enumerate(bags):
        mesh_r = np.asarray(bag["mesh"]["r"], dtype=np.float64)
        mesh_rab = np.asarray(bag["mesh"]["rab"], dtype=np.float64)
        radial = np.asarray(bag["local"], dtype=np.float64)
        charge = float(charges[kappa])
        table = _local_radial(
            {
                "grid_radius": mesh_r,
                "grid_weights": mesh_rab,
                "local_radial": radial,
                "valence_charge": charge,
            }
        )
        part = calc_stress_local_analytic(g_cart, rho_g, factors[kappa], table, volume)
        internal = float(
            volume
            * np.real(
                np.sum(
                    np.conj(rho_g)
                    * calc_vloc(g_cart, factors[kappa], mesh_r, mesh_rab, radial, volume, charge)
                )
            )
        )
        terms.append(part + np.eye(3) * (float(energies[kappa]) - internal) * (-1.0) / volume)
    return terms


def _species_factors(stage) -> list:
    """逐物种单位权重结构因子 ``S_κ(G)``（从该物种原子子集独立重算）。"""
    g_cart = stress_g_cart_rows(stage["session"])
    positions = np.asarray(stage["positions"], dtype=np.float64).reshape(-1, 3)
    index = np.asarray(stage["index"], dtype=np.int64)
    return [
        calc_structure_factor(g_cart, positions[index == kappa])
        for kappa in range(len(stage["bags"]))
    ]


def test_local_energy_decomposition_sums_to_scf_vloc(stage) -> None:
    """``Σ_κ E_loc,κ`` 必须回到 SCF 的 ``energies["vloc"]``（逐物种分解没错位的判据）。"""
    energies = _local_energies(
        _impl(stage["session"]),
        stress_g_cart_rows(stage["session"]),
        np.asarray(stage["session"].rho_g(), dtype=np.complex128),
    )
    assert len(energies) == int(_impl(stage["session"]).stress_nspecies) == len(stage["bags"])
    assert sum(energies) == pytest.approx(
        float(stage["reference"]["energy_terms"]["vloc"]), abs=1e-12
    )


def test_local_uses_each_species_own_valence_charge(stage) -> None:
    """``charges[0]`` 隐患回归：物种 ``κ`` 的局域项必须用**自己的** ``Z_κ``，禁取原子 0 的电荷。

    用同一个冻结核按两种 Z 约定重建：
    (a) 正确装配（``Z_κ``）与同批次参考差 ≤ ``1e-12``；
    (b) GPU 原语 ``stress_local(E_loc,κ, κ)`` 逐物种复现 (a)；
    (c) 错值装配（每物种都喂 ``Z_0``）与正确装配差 ≥ ``1e-3``（``Z`` 进 ``short_range`` 表 ⇒
    对角与上三角都有差）。
    """
    session = stage["session"]
    impl = _impl(session)
    volume = float(session.volume)
    g_cart = stress_g_cart_rows(session)
    rho_g = np.asarray(session.rho_g(), dtype=np.complex128)
    factors = _species_factors(stage)
    z_species = [float(bag["header"]["z_valence"]) for bag in stage["bags"]]
    z_atom0 = float(np.asarray(stage["charges"], dtype=np.float64).ravel()[0])
    correct_energies = _local_energies(impl, g_cart, rho_g)
    wrong_energies = [
        float(
            volume
            * np.real(
                np.sum(
                    np.conj(rho_g)
                    * calc_vloc(
                        g_cart,
                        factors[kappa],
                        np.asarray(bag["mesh"]["r"], dtype=np.float64),
                        np.asarray(bag["mesh"]["rab"], dtype=np.float64),
                        np.asarray(bag["local"], dtype=np.float64),
                        volume,
                        z_atom0,
                    )
                )
            )
        )
        for kappa, bag in enumerate(stage["bags"])
    ]
    correct_terms = _local_terms(
        stage["bags"], factors, correct_energies, z_species, g_cart, rho_g, volume
    )
    wrong_terms = _local_terms(
        stage["bags"], factors, wrong_energies, [z_atom0] * len(z_species), g_cart, rho_g, volume
    )
    correct = sum(correct_terms)
    wrong = sum(wrong_terms)
    expected = voigt(np.asarray(stage["expected"].local, dtype=np.float64))
    assert float(np.max(np.abs(voigt(correct) - expected))) < TERM_TOL, "独立装配须复现参考"
    for kappa, energy in enumerate(correct_energies):
        _status, stress_6 = impl.stress_local(energy, kappa)
        deviation = float(np.max(np.abs(np.asarray(stress_6) - voigt(correct_terms[kappa]))))
        assert deviation < TERM_TOL, f"物种 {kappa} 局域项 |gpu - 自建| = {deviation:.3e}"
    if not stage["case"]["mixed_z"]:
        # 两物种 Z 相同（Si 4 / C 4）：两种约定数值相同 ⇒ 该构型对这条隐患没有区分度。
        assert float(np.max(np.abs(wrong - correct))) < TERM_TOL
        return
    assert float(np.max(np.abs(wrong - correct))) > TRAP_TOL, "错约定（Z_0）须有区分度"
    # ``Z`` 进入 ``short_range = r·V_loc + Z·erf(r)`` 表 ⇒ 影响**所有** G 分量（不只 G = 0）：
    # 对角与上三角都必须看到差别，否则说明该构型对这条隐患只有一半区分度。
    off_diagonal = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(off_diagonal, False)
    assert float(np.max(np.abs((wrong - correct)[off_diagonal]))) > TRAP_TOL, "上三角也须有差"
    assert float(np.max(np.abs(np.diag(wrong - correct)))) > TRAP_TOL, "对角须有差"


def test_local_diagonal_uses_per_species_energy(stage) -> None:
    """G=0 对角陷阱：每物种都喂**总** ``E_loc`` 会让对角被放大 ``nspecies`` 倍。

    (a) 错值与正确装配差 ≥ ``1e-3``（有区分度）；(b) 正确装配与参考差 ≤ ``1e-12``；
    (c) 差异只在**对角**（通量部分与 ``E_loc`` 无关）。
    """
    impl = _impl(stage["session"])
    total_energy = float(stage["reference"]["energy_terms"]["vloc"])
    wrong = np.zeros((3, 3))
    for kappa in range(int(impl.stress_nspecies)):
        status, stress_6 = impl.stress_local(total_energy, kappa)
        assert int(status) == 0
        wrong += voigt_to_matrix(stress_6)
    correct = np.asarray(stage["terms"].local, dtype=np.float64)
    expected = voigt(np.asarray(stage["expected"].local, dtype=np.float64))
    assert float(np.max(np.abs(voigt(correct) - expected))) < TERM_TOL
    assert float(np.max(np.abs(wrong - correct))) > TRAP_TOL
    off_diagonal = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(off_diagonal, False)
    assert np.array_equal(wrong[off_diagonal], correct[off_diagonal])


# --------------------------------------------------------------------- NLCC（⑦ 跳无芯物种）
def test_nlcc_skips_coreless_species_and_matches_reference(stage) -> None:
    """⑦：无 ``PP_NLCC`` 的物种槽全 0 且被跳过；有芯物种的贡献复现参考（``1e-12``）。"""
    impl = _impl(stage["session"])
    assert [
        kappa for kappa, bag in enumerate(stage["bags"]) if bag["nlcc"] is None
    ] == stage["case"]["coreless"]
    for kappa in stage["case"]["coreless"]:
        assert not np.any(np.asarray(impl.stress_core_radial(kappa)))
    mine = voigt(np.asarray(stage["with_nlcc"].nlcc, dtype=np.float64))
    expected = voigt(np.asarray(stage["expected"].nlcc, dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-6, "参考 ⑦ 恒为零 ⇒ 本对照没有区分度"
    assert float(np.max(np.abs(mine - expected))) < TERM_TOL


def test_nlcc_off_leaves_the_term_at_zero(stage) -> None:
    """``use_nlcc=False`` ⇒ ⑦ 恒为零矩阵，且芯表**不**影响其余六项（staging 与项开关解耦）。"""
    assert not np.any(stage["terms"].nlcc)
    for name in TERM_NAMES:
        assert np.array_equal(
            np.asarray(stage["terms"].terms()[name]),
            np.asarray(stage["with_nlcc"].terms()[name]),
        ), name


# --------------------------------------------------------- 腿 3：staging 槽位 / 显存诊断
def test_residency_bytes_tracks_per_species_staging(stage) -> None:
    """``residency_bytes`` 必须反映逐物种 staging 增量（8 GB 预算诊断；禁藏 host 内存不记账）。"""
    expected = _expected_staging_bytes(
        stage["bags"], stage["counts"], stage["ranks"], stage["npt"], stage["ewald"]
    )
    delta = int(stage["residency_after"]) - int(stage["residency_before"])
    assert delta == expected, f"逐物种 staging 增量 {delta} != 期望 {expected}"


def test_staging_slots_pin_per_species_semantics(stage) -> None:
    """逐物种槽位：标量定尺 + ``S_κ``/``positions_κ``/``Z_κ``/``V_loc,κ``/``D_κ`` 一一对应。"""
    impl = _impl(stage["session"])
    session = stage["session"]
    assert int(impl.stress_nspecies) == len(stage["bags"])
    g_rows = stress_g_cart_rows(session)
    couplings = np.asarray(session.kb_c(), dtype=np.float64)
    positions = np.asarray(stage["positions"], dtype=np.float64).reshape(-1, 3)
    index = np.asarray(stage["index"], dtype=np.int64)
    offset = 0
    for kappa, bag in enumerate(stage["bags"]):
        subset = positions[index == kappa]
        width = sum(2 * int(beta["angular_momentum"]) + 1 for beta in bag["nonlocal"]["beta"])
        rank = int(impl.stress_species_kb_rank(kappa))
        assert int(impl.stress_species_projector_count(kappa)) == len(bag["nonlocal"]["beta"])
        assert int(impl.stress_species_radial_size(kappa)) == bag["mesh"]["r"].size
        assert rank == subset.shape[0] * width == stage["ranks"][kappa]
        structure = np.asarray(impl.stress_structure_factor(kappa))
        assert np.array_equal(structure, calc_structure_factor(g_rows, subset))
        assert structure[0].real == float(subset.shape[0])
        assert np.array_equal(np.asarray(impl.stress_positions(kappa)).reshape(-1, 3), subset)
        assert float(np.asarray(impl.stress_valence_charge(kappa)).ravel()[0]) == float(
            bag["header"]["z_valence"]
        )
        assert np.array_equal(
            np.asarray(impl.stress_local_radial(kappa)), np.asarray(bag["local"])
        )
        # 25e-2b：E 组 coupling 槽 GPU 零装填零读取（应力核消费 F 组耦合块 kb_c_block）；
        # kb_c() 观测重建 = 块存储的物种对角块（非零，形状 == rank_κ²）。
        assert not np.any(np.asarray(impl.stress_kb_coupling(kappa))), kappa
        block = couplings[offset: offset + rank, offset: offset + rank]
        assert block.shape == (rank, rank) and np.any(block)
        assert np.any(np.asarray(impl.stress_core_radial(kappa))) == (bag["nlcc"] is not None)
        offset += rank
    assert offset == couplings.shape[0] == np.asarray(session.kb_p(0)).shape[1]
    ranks = [int(impl.stress_species_kb_rank(kappa)) for kappa in range(len(stage["bags"]))]
    assert [(block.start, block.stop) for block in _species_columns(impl, len(ranks))] == [
        (0, ranks[0]),
        (ranks[0], sum(ranks)),
    ]

