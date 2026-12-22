"""T3c 多物种解析应力 **threads 绑定路径** 自测（wave-7/18b：逐物种槽位 staging + 逐物种调核累加）。

**被测**

1. ``python/adm/session/_stress_species.py``：逐物种槽位填充（``S_κ``/``V_loc,κ``/``ρ_c,κ``/
   ``positions_κ``/``Z_κ``/``D_κ``）+ 逐物种调 ④⑤⑦ 三个核再 ``(3, 3)`` 累加，以及守卫
   （物种数 vs 槽数、``species_index`` 形状/取值/空物种/物种分组、UPF 表 vs 槽定尺、
   无逐物种原语面的后端）。
2. ``python/adm/session/_stress.py:stress_terms`` 的**分派**：物种数 > 1 走多物种分支，
   物种数 == 1 走原单物种分支（单物种逐位零 churn 由 ``test_stress_binding.py`` 钉）。

**期望值来源（三条腿，互不引用被测装配的数值）**

- **同批次 numpy 参考**：``calc_stress_analytic`` 的**多物种**分支（``state["species"]`` = 逐物种袋），
  喂**同一批驻留行**的 ``g_cart``/``rho_g``/``wfc``/``g_shifted``。容差 ``1e-12``（本卡验收线；
  实测逐项 ≤ 4e-17）。
- **参考侧自身已被两条腿钉住**：``tests/python/test_stress_multispecies.py`` 断言「18a 实现 ↔
  golden ``analytic_*``」``1e-12`` 且「golden ``analytic_*`` ↔ golden ``fd_*``」``1e-6``；C++
  数值核 ↔ golden 由 ctest 的 ``stress_local_test``/``stress_nonlocal_test``/``stress_nlcc_test``
  钉。故这里的 ``1e-12`` 是**两个各自已被钉住的实现**之间的一致性余量，不是自证。
- **错值变体（TrapPinning）**：BL-stress-multispecies 调研风险 2「G=0 对角被物种数放大」——用
  **同一个** C++ 核按错约定（每物种都喂**总** ``E_loc``）重建错值，断言其与正确装配差
  ≥ ``1e-3``、正确装配与参考差 ≤ ``1e-12``；``Σ_κ E_loc,κ`` 必须回到 SCF 的 ``energies["vloc"]``
  （逐物种分解没错位的判据）。18a 的 golden 错值文件把同一条错约定钉在 Python 层，本节把它钉到
  **绑定装配**层（Python 循环里 ``E_loc`` 变量选错不会被别的测试发现）。

**Voigt 口径（为什么按 6 分量而不是整矩阵对比）**：参考层与绑定侧都给出对称 ``(3, 3)``
（19b 起参考层 ⑤ 也镜像填充下三角），Voigt 6 是唯一真值；6 分量对比因此是两侧共同口径
（整矩阵对比同样可行，但 6 分量更直接对应 :data:`STRAIN_COMPONENTS`）。

**两个构型（与 18a 同族，覆盖不同物种形貌）**

- ``c_si_zincblende``：Si + C 闪锌矿（两物种**都有** ``PP_NLCC``，每物种 1 原子，立方对称）。
- ``h2si_triclinic``：H + H + Si 三斜（``species_index = [0, 0, 1]`` ⇒ 物种 0 有 2 原子，钉住
  "物种内多原子 + 逐物种结构因子求和"；H **无** ``PP_NLCC`` ⇒ 钉住"⑦ 跳过无芯物种"；全部原子
  在一般位置 ⇒ 钉住逐物种 KB 相位真的只用**本物种**原子子集）。

范围：``nspin=1`` / LDA(``lda_pz``) / NCPP / threads 轨（逐物种原语面 ``stress_species_*`` +
``kappa`` 参数是 threads 的 C++ 驻留能力；GPU/MPI 轨归 18c/18d）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_session/test_stress_binding_species.py
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import PP_PATH, SI_EXPANSION, SI_NBAND, read_upf
from test_scf.conftest import H_PP_PATH, diamond_cell

from adm.scf import (
    BOHR_PER_ANGSTROM,
    calc_exc_vxc_lda_pz,
    calc_kb_factorization,
    calc_rho_from_core,
    calc_structure_factor,
    fft_g_to_grid,
    fft_grid_to_g,
    prepare_input,
)
from adm.scf.stress_analytic import (
    STRAIN_COMPONENTS,
    calc_stress_analytic,
    ewald_reference,
    voigt,
)
from adm.scf.stress_multispecies import species_tables_list
from adm.session import Session, init_pwproj_tables, reference_scf
from adm.session._layout import (
    density_g_rows,
    density_rows,
    gather_rows,
    mesh_point_count,
    scatter_rows,
)
from adm.session._reference import _angular_by_species, _flat_angular
from adm.session._staging import _species_mapping
from adm.session._stress import (
    allocate_stress,
    init_stress_staging,
    stress_g_cart_rows,
    stress_terms,
    voigt_to_matrix,
)
from adm.session._stress_species import (
    _local_energies,
    _species_columns,
    init_species_staging,
    species_stress_terms,
)

#: 参考 SCF 的收敛门（与 ``test_stress_binding.py`` 同一档：应力是能量二阶量）。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 绑定核 vs 同批次 numpy 参考（本卡验收线；实测逐项 ≤ 4e-17）。
TERM_TOL = 1e-12
#: 总装 vs 同批次参考（多一次七项加法顺序差）。
TOTAL_TOL = 1e-12
#: G=0 对角放大错值的最小可区分差（实测 ~1e-2，见模块文档）。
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
    },
)


# --------------------------------------------------------------------------- 共享 helper
def _impl(session: Session):
    """``stress`` 面（逐物种原语 + ``kappa``）在本卡只到实现层；facade 公开追加归 16c-4c。"""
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
    """``Σ_κ ρ_c,κ(r)``（C-order 全网格，Bohr⁻³）：逐物种 ``calc_rho_from_core`` + iFFT 相加。

    G 取**驻留 C-order 全网格**（``density_g_rows`` 把行序铺回），不依赖
    ``enumerate_planewaves`` 的网格规则与 session 一致——网格错位会静默算错芯密度。
    """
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
    valence = gather_rows(
        np.asarray(session.rho_grid()), density_rows(session)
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
        "rho_grid": np.asarray(
            gather_rows(np.asarray(session.rho_grid()), density_rows(session)),
            dtype=np.float64,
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


# ----------------------------------------------------------------------- 腿 1 夹具（真 SCF）
@pytest.fixture(scope="module", params=CASES, ids=[case["name"] for case in CASES])
def stage(request):
    """紧收敛参考 SCF → 多物种 staging（含 ⑦ 的芯表）→ 绑定侧七项 + 同批次参考各一份。"""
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
    session = Session()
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
        yield {
            "case": case,
            "session": session,
            "bags": bags,
            "index": index,
            "positions": positions,
            "reference": reference,
            "ewald": ewald,
            "occupations": occupations,
            "kweights": kweights,
            "angular": angular,
            "terms": terms,
            "with_nlcc": with_nlcc,
            "expected": expected,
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
    assert deviation < TERM_TOL, f"{name}: |binding - reference| = {deviation:.3e}"


def test_total_matches_reference_total(stage) -> None:
    """总装（含 ⑦，与参考的项集一致）：七项之和逐分量一致（k 权重在两侧各乘一次）。"""
    mine = voigt(np.asarray(stage["with_nlcc"].total, dtype=np.float64))
    expected = voigt(np.asarray(stage["expected"].total, dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-3
    deviation = float(np.max(np.abs(mine - expected)))
    assert deviation < TOTAL_TOL, f"total: |binding - reference| = {deviation:.3e}"


@pytest.mark.parametrize("name", TERM_NAMES + ("nlcc",))
def test_term_matrices_are_symmetric(stage, name) -> None:
    """``voigt_to_matrix`` 逐项给出对称 ``(3, 3)``（Voigt 6 是唯一真值，镜像不是独立分量）。"""
    matrix = np.asarray(stage["with_nlcc"].terms()[name], dtype=np.float64)
    assert np.array_equal(matrix, matrix.T), name


# --------------------------------------- 腿 2：TrapPinning（G=0 对角放大 / 分解没错位）
def test_local_energy_decomposition_sums_to_scf_vloc(stage) -> None:
    """``Σ_κ E_loc,κ`` 必须回到 SCF 的 ``energies["vloc"]``（逐物种分解没错位）。"""
    session = stage["session"]
    energies = _local_energies(
        _impl(session),
        stress_g_cart_rows(session),
        np.asarray(session.rho_g(), dtype=np.complex128),
    )
    assert len(energies) == int(_impl(session).stress_nspecies)
    assert sum(energies) == pytest.approx(
        float(stage["reference"]["energy_terms"]["vloc"]), abs=1e-12
    )


def test_local_diagonal_uses_per_species_energy(stage) -> None:
    """G=0 对角陷阱：每物种都喂**总** ``E_loc`` 会让对角被放大 ``nspecies`` 倍。

    用**同一个** C++ 核按错约定重建错值：(a) 错值与正确装配差 ≥ ``1e-3``（有区分度），
    (b) 正确装配与参考差 ≤ ``1e-12``，(c) 差异只在**对角**（通量部分与 ``E_loc`` 无关）。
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


# --------------------------------------------- 腿 3：逐物种槽位语义（接口先行，无 SCF）
SHAPE_CELL = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.3, 0.7, 10.0]])
SHAPE_CUTOFF = 20.0


def _shape_case():
    """3 原子 2 物种（H 2 原子 + Si 1 原子）：逐物种宽度不同且一个物种多原子。"""
    fractional = np.array([[0.05, 0.07, 0.09], [0.55, 0.42, 0.31], [0.28, 0.66, 0.75]])
    bags = [read_upf(str(H_PP_PATH)), read_upf(str(PP_PATH))]
    return fractional @ SHAPE_CELL, bags, np.array([0, 0, 1], dtype=np.int32)


def _shape_session(positions, bags, index):
    """setup + 五组备料（含 forces 的逐物种槽位 + pwproj F 组）但**不**跑 SCF 的 session（纯 staging 形状测）。"""
    session = Session()
    session.setup(SHAPE_CELL.ravel(), SHAPE_CUTOFF, np.zeros((1, 3)))
    angular = _angular_by_species(bags)
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(_flat_angular(_species_mapping(bags, index)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        angular,
        [bag["mesh"]["r"].size for bag in bags],
        np.array([bag["nlcc"] is not None for bag in bags], dtype=np.uint8),
        index,
        4.0 * SHAPE_CUTOFF,
    )
    # threads 轨应力径向表消费 pwproj F 组（25d-3b）：按守卫序 allocate_forces → allocate_pwproj。
    init_pwproj_tables(session, bags)
    return session


def _shape_charges(bags, index) -> np.ndarray:
    return np.array([float(bags[int(kappa)]["header"]["z_valence"]) for kappa in index])


def _shape_ewald(positions, bags, index) -> dict:
    volume = float(abs(np.linalg.det(SHAPE_CELL)))
    return ewald_reference(
        SHAPE_CELL, positions, _shape_charges(bags, index), SHAPE_CUTOFF, volume
    )


def _stage_shape(session, bags, positions, index, *, use_nlcc=False, rho_core_grid=None):
    """形状测统一从**公开分派**进（``species_index`` 关键字）：与生产调用同一条路。"""
    init_stress_staging(
        session,
        bags,
        positions,
        _shape_charges(bags, index),
        _shape_ewald(positions, bags, index),
        use_nlcc=use_nlcc,
        rho_core_grid=rho_core_grid,
        species_index=index,
    )


def test_staging_slots_pin_per_species_semantics() -> None:
    """逐物种槽位：标量定尺 + ``S_κ``/``positions_κ``/``Z_κ``/``V_loc,κ``/``D_κ`` 一一对应。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = _impl(session)
        # 25e-3b：全矩阵 push 面已删 ⇒ 逐物种块探针直推（块长 = 该物种 rank_κ）。
        ranks_k = [
            int(positions[index == kappa].shape[0])
            * sum(2 * int(beta["angular_momentum"]) + 1
                  for beta in bag["nonlocal"]["beta"])
            for kappa, bag in enumerate(bags)
        ]
        probes = [
            (np.arange(rank * rank, dtype=np.float64) + 0.5 + kappa).reshape(rank, rank)
            for kappa, rank in enumerate(ranks_k)
        ]
        for kappa, probe in enumerate(probes):
            impl._context.push_kb_c_block(kappa, probe.reshape(-1))
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        _stage_shape(
            session,
            bags,
            positions,
            index,
            use_nlcc=True,
            rho_core_grid=np.zeros(mesh_point_count(session)),
        )
        assert int(impl.stress_nspecies) == len(bags)
        g_rows = stress_g_cart_rows(session)
        for kappa, bag in enumerate(bags):
            subset = positions[index == kappa]
            width = sum(2 * int(beta["angular_momentum"]) + 1 for beta in bag["nonlocal"]["beta"])
            rank = int(impl.stress_species_kb_rank(kappa))
            assert int(impl.stress_species_projector_count(kappa)) == len(bag["nonlocal"]["beta"])
            assert int(impl.stress_species_radial_size(kappa)) == bag["mesh"]["r"].size
            assert rank == subset.shape[0] * width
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
            block = np.asarray(impl._context.kb_c_block(kappa)).reshape(rank, rank)
            assert np.array_equal(block, probes[kappa]), "探针落点须按物种槽位对齐"
            assert np.any(block)
            assert np.any(np.asarray(impl.stress_core_radial(kappa))) == (
                bag["nlcc"] is not None
            )
        assert np.asarray(session.kb_p(0)).shape[1] == sum(ranks_k)
        ranks = [int(impl.stress_species_kb_rank(kappa)) for kappa in range(len(bags))]
        assert [(block.start, block.stop) for block in _species_columns(impl, len(bags))] == [
            (0, ranks[0]),
            (ranks[0], sum(ranks)),
        ]
    finally:
        session.clean()


def test_kb_column_blocks_are_species_major() -> None:
    """``kb_p(ik)`` 的逐物种列块 == 该物种自己的 ``calc_kb_factorization``（列序/偏移锚）。

    这一段钉的是"物种内多原子 + 一般位置"下的列序：物种-major 块对角的 ``hstack`` 与
    ``_species_columns`` 的前缀和必须逐位对上（SiC 每物种 1 原子时两种列序会碰巧相同）。
    """
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = _impl(session)
        q_cart = np.asarray(session.g_shifted(0), dtype=np.float64)
        factors = [
            calc_kb_factorization(
                bag["nonlocal"]["beta"],
                bag["nonlocal"]["dij"],
                positions[index == kappa],
                q_cart,
                np.asarray(bag["mesh"]["r"]),
                np.asarray(bag["mesh"]["rab"]),
            )
            for kappa, bag in enumerate(bags)
        ]
        # 无公开 push_kb_p（kb_p 由驻留算 P 内核写）⇒ 夹具经 context 内部写句柄供数。
        session._impl._context.kb_p(0, writeable=True)[:] = np.hstack(
            [projectors for projectors, _ in factors]
        )
        for kappa, (_, coupling) in enumerate(factors):
            impl._context.push_kb_c_block(kappa, np.asarray(coupling).reshape(-1))
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        _stage_shape(session, bags, positions, index)
        resident = np.asarray(session.kb_p(0), dtype=np.complex128)
        columns = _species_columns(impl, len(bags))
        for kappa, (projectors, coupling) in enumerate(factors):
            assert np.array_equal(resident[:, columns[kappa]], projectors), kappa
            resident_coupling = np.asarray(session.kb_c_block(kappa), dtype=np.float64)
            assert np.array_equal(resident_coupling, coupling), kappa
    finally:
        session.clean()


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


# --------------------------------------------------------------------------- 守卫
def test_species_count_must_match_allocate_stress_slots() -> None:
    """物种数与 ``allocate_stress`` 的槽数不符 ⇒ ValueError（槽位会错位/越界）。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        with pytest.raises(ValueError, match="槽数"):
            _stage_shape(session, bags[:1], positions, np.zeros(positions.shape[0], np.int32))
        with pytest.raises(ValueError, match="槽数"):
            species_stress_terms(
                _impl(session), [np.zeros(2)], [1.0], {}, [np.zeros(2, np.int32)] * 3, ewald={}
            )
    finally:
        session.clean()


def test_species_index_guards() -> None:
    """``species_index`` 形状/取值/空物种/未分组（KB 列块前缀和的前提）都必须被拒。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        charges = _shape_charges(bags, index)
        ewald = _shape_ewald(positions, bags, index)
        for bad, message in (
            (index[:2], "species_index 形状"),
            (np.array([0, 0, 2]), r"\[0, 2\)"),
            (np.zeros(3, np.int32), "没有原子"),
            (np.array([0, 1, 0]), "物种分组"),
        ):
            with pytest.raises(ValueError, match=message):
                init_stress_staging(
                    session, bags, positions, charges, ewald, species_index=bad
                )
    finally:
        session.clean()


def test_upf_tables_must_match_staging_slots() -> None:
    """UPF 表与槽的定尺不符（物种序错位的第一症状）⇒ ValueError，消息点明物种序。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        with pytest.raises(ValueError, match="物种序"):
            _stage_shape(session, list(reversed(bags)), positions, index)
    finally:
        session.clean()


def test_backend_without_species_face_raises_not_implemented() -> None:
    """协议外对象缺逐物种原语面 ⇒ NotImplementedError（防御兜底，而不是莫名其妙的 TypeError）。
    〔superseded by 18d，2026-12-23：旧「GPU/MPI 轨没有逐物种原语面」已废（三轨均已有面）。〕"""
    positions, bags, index = _shape_case()
    with pytest.raises(NotImplementedError, match="stress_species_kb_rank"):
        init_species_staging(object(), bags, index, positions, {})
    with pytest.raises(NotImplementedError, match="stress_species_kb_rank"):
        species_stress_terms(object(), [np.zeros(1)], [1.0], {}, [np.zeros(2, np.int32)], ewald={})


def test_single_species_session_rejects_a_second_species() -> None:
    """单物种 session（槽数 1）收到 2 个物种的装配调用 ⇒ ValueError（分派错会静默越界）。"""
    positions, bags, _ = _shape_case()
    single = _shape_session(positions, bags[:1], np.zeros(positions.shape[0], np.int32))
    try:
        allocate_stress(single, 0.2)
        assert int(_impl(single).stress_nspecies) == 1
        with pytest.raises(ValueError, match="槽数"):
            species_stress_terms(
                _impl(single), [np.zeros(2)], [1.0], {}, [np.zeros(2, np.int32)] * 2, ewald={}
            )
    finally:
        single.clean()


def test_voigt_components_are_the_strain_component_order() -> None:
    """``voigt_to_matrix`` 是参考 :func:`voigt` 的逆（本文件全部对照的口径基础）。"""
    stress_6 = np.arange(1.0, 7.0)
    matrix = voigt_to_matrix(stress_6)
    for value, (row, column) in zip(stress_6, STRAIN_COMPONENTS):
        assert matrix[row, column] == value and matrix[column, row] == value
    assert np.array_equal(voigt(matrix), stress_6)
