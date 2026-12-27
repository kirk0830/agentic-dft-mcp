"""nspin=2 共线自旋的**磁群**对称约化（ADR-0018 增补 D1–D11，wave-26 S2）。

被测（**磁群完整**：非磁共线 ζ=0 退化全空间群＋Θ，磁序走 Shubnikov 磁群）：

- ``adm.scf.symmetry.calc_symmetry_ops``：``magnetization`` 非零 ⇒ 磁群（spglib
  ``get_magnetic_symmetry``，``is_axial=False``），返回**逐 op** ``time_reversal`` 数组 + BNS 身份。
- ``calc_ir_kpoints``：逐行映射 ``k → (−1)^θ R^{-T}k``（Θ 携 −k）；非磁全 True 退化既有折叠。
- ``calc_symmetrized_magnetization_g``：磁化密度的磁群投影（逐 op ``(−1)^θ`` 符号）。
- ``run(nspin=2, use_symmetry=True)``：ir-k + 每步 (ρ_total, m) 对称化 + 收敛后力投影（磁群 op 集）。

期望值来源（**不是实现自证**）：

1. **is_axial 校准（S2 卡 Step 0 硬前置门，探针 reports/S2-nspin2-symmetry/probe_axial.py）**：
   Si 金刚石 2 原子胞（(0,0,0)/(1/4,1/4,1/4)），spglib 2.8.0。判据 ``m_{g(a)} = (−1)^θ m_a`` 逐 op
   核验（本文件用笛卡尔最小像距离自己算原子置换，不调被测函数）：
   - FM ``[1,1]``：``is_axial=False`` → 48 op、θ=1 共 **0** 个、违例 **0** → BNS ``227.128`` (type-I)；
     ``is_axial=True`` → 48 op、θ=1 共 24（全在 improper 旋转上）、违例 **24** → BNS ``227.132``。
   - AFM ``[0.5, −0.5]``：``is_axial=False`` → 48 op、θ=1 共 **24**（det+1 12 / det−1 12）、违例 **0**
     → BNS ``227.130`` (type-III)；``is_axial=True`` → 违例 24 → BNS ``227.131``。
   - ζ=0 ``[0,0]``：两种 is_axial 都给 96 op（灰群 227.129 type-II，退化一致）。
   本仓共线约定「空间操作不动自旋、improper 也不翻号」⇒ **is_axial=False** 才是物理正确的 op 集。
2. **磁群折叠**（3×3×3）：ζ=0 / FM 与 nspin=1 同（4 ir，轨道 [1,6,8,12]）；AFM ``[0.5,−0.5]`` 的
   磁群每个空间 op 只带一个 θ ⇒ 轨道变大、ir-k 变多（实测 5 ir，轨道 [1,4,4,6,12]）。
3. **磁化密度投影**：符号 (−1)^θ 对群乘法可加（θ 是群同态）⇒ (★磁) 是正交投影：幂等 ``P² = P``、
   带符号群不变、保厄米；FM（θ≡0）不抹总磁矩 ``m(0)``，AFM（θ 全国一半）把 ``m(0)``（净磁矩）
   压到 0——两条都是群的物理后果，与公式写法无关。
4. **ir vs 全网格等价**（Si 金刚石 3×3×3，LDA-PZ，MATRIX_FREE，紧 SCF ``tol_drho=1e-11``）：nspin=1
   先例实测 ``2.1e-10 Ha``（test_symmetry.py:77-82）；nspin=2 实测——ζ=0 ``2.11e-10 Ha``、AFM
   ``2.14e-10 Ha``；密度 G 空间相对差 ~7e-7（aliasing 底噪，同 nspin=1）；电荷差 ≤ 1e-14；
   理想位力 ir 路径 < 1e-19 eV/Å（投影）。容差口径沿用 HOUSE（``rel=1e-10, abs=1e-9``）。
5. **ζ=0 退化**：``nspin=2`` 两通道逐位相等（``ρ_up ≡ ρ_down``）、``total_moment == 0``；ir 路径的
   能量与 ``nspin=1`` ir 差 ``5.3e-15 Ha``、逐 k 逐通道谱差 ``4.1e-12``（容差 1e-8）。

运行（abk-py 环境，需 spglib + libxc）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_spin_symmetry.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

pytest.importorskip("spglib", reason="磁群探测需要 spglib（可选依赖，缺包显式跳过）")

from adm.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    BOHR_PER_ANGSTROM,
    calc_ir_kpoints,
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
    calc_symmetry_ops,
    enumerate_planewaves,
    fft_grid_to_g,
    libxc,
    run,
)

from .conftest import SI_CUTOFF_HARTREE, SI_LATTICE_ANGSTROM, diamond_cell, si_input  # noqa: E402

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：端到端用例跳过，纯原语用例仍跑
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: 1 Ha/Bohr → eV/Å（与 test_symmetry 同一换算）。
EV_PER_HARTREE_BOHR = 27.211386245988 / 0.529177210903
#: ir vs 全网格能量容差（HOUSE 口径：test_symmetry.py:77-82 同值）。
HOUSE_RTOL = 1e-10
#: 密度带限：两个 ``|G+k| ≤ G_max`` 的波函数之积支撑在 ``|G| ≤ 2G_max``。
BAND_LIMIT = 2.0 * np.sqrt(2.0 * SI_CUTOFF_HARTREE)
#: 紧 SCF（与 test_symmetry 的 3×3×3 等价门同参）：变分平稳处两种求和口径一致。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-12}
#: 金刚石 Fd-3m 原胞阶（独立推导：一般位置重数 192 / 常规胞 4 格点）。
DIAMOND_OPERATIONS = 48
#: AFM 磁群（227.130 type-III）的 op 数 / θ=1 数（S2 Step 0 校准）。
AFM_THETA1 = 24
#: FM 磁群（227.128 type-I）无时间反演 op。
FM_THETA1 = 0
#: ζ=0 非磁（全空间群 + Θ 恒在）。
ZETA0_THETA1 = 0

SYMBOLS = ["Si", "Si"]


def si_geometry_bohr():
    """(cell, positions)：Si 金刚石，内部单位 Bohr（与 run 内部同一几何）。"""
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    fractional = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    return cell, fractional @ cell


def atom_image(cell, positions, rotation, translation):
    """操作 ``g`` 下的原子置换（独立实现：笛卡尔最小像最近原子，不调被测模块）。"""
    fractional = positions @ np.linalg.inv(cell)
    image = np.mod(fractional @ rotation.T + translation, 1.0)
    difference = image[:, None, :] - fractional[None, :, :]
    difference = np.mod(difference + 0.5, 1.0) - 0.5
    distance = np.linalg.norm(difference @ cell, axis=-1)
    return np.argmin(distance, axis=1), distance.min(axis=1).max()


def report_band_limited_density():
    """带限随机场（球掩模到 ``|G| ≤ 2G_max``）+ 平面波机器（密度对称化的输入）。"""
    cell, _ = si_geometry_bohr()
    pws = enumerate_planewaves(cell, SI_CUTOFF_HARTREE)
    grid_shape = tuple(int(size) for size in pws["grid_shape"])
    support = np.linalg.norm(pws["g_cart"], axis=1) <= BAND_LIMIT
    generator = np.random.default_rng(20240618)
    field = np.where(support, fft_grid_to_g(generator.standard_normal(pws["npt"]), grid_shape),
                     0.0)
    triples = np.asarray(pws["integer_triples"], dtype=np.int64)
    zero = int(np.flatnonzero(np.all(triples == 0, axis=1))[0])
    return {"pws": pws, "grid_shape": grid_shape, "field": field, "support": support,
            "triples": triples, "zero": zero}


@pytest.fixture(scope="module")
def si_ops():
    """非磁（nspin=1 / ζ=0）容器：48 个空间 op，逐 op time_reversal 全 True（Θ 恒在）。"""
    cell, positions = si_geometry_bohr()
    ops = calc_symmetry_ops(cell, positions, SYMBOLS)
    assert np.asarray(ops["rotations"]).shape == (DIAMOND_OPERATIONS, 3, 3)
    return ops


@pytest.fixture(scope="module")
def fm_ops():
    """FM 容器（种子 ``[1, 1]``）：48 op、θ 全 0（时间反演把 m 翻号 ⇒ 不在群内）。"""
    cell, positions = si_geometry_bohr()
    return calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[1.0, 1.0])


@pytest.fixture(scope="module")
def afm_ops():
    """AFM 容器（种子 ``[0.5, −0.5]``）：48 op、24 个带 Θ（type-III 磁群 227.130）。"""
    cell, positions = si_geometry_bohr()
    return calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[0.5, -0.5])


# --------------------------------------------------------------------- 磁群探测（Step 0 校准）


def test_symmetry_ops_time_reversal_is_per_operation_array(si_ops, fm_ops, afm_ops):
    """D2 契约：``time_reversal`` 是 ``(nops,)`` bool 数组（标量旧路已废）；非磁全 True。"""
    for ops in (si_ops, fm_ops, afm_ops):
        flags = ops["time_reversal"]
        assert isinstance(flags, np.ndarray) and flags.dtype == bool
        assert flags.shape == (DIAMOND_OPERATIONS,)
    assert bool(si_ops["time_reversal"].all()) and int(si_ops["time_reversal"].sum()) == (
        DIAMOND_OPERATIONS
    )
    assert int(fm_ops["time_reversal"].sum()) == FM_THETA1
    assert int(afm_ops["time_reversal"].sum()) == AFM_THETA1
    # ζ=0（全零种子）与非磁分支同一容器（不因 nspin=2 而改变 op 集）。
    cell, positions = si_geometry_bohr()
    zero = calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[0.0, 0.0])
    assert np.array_equal(zero["rotations"], si_ops["rotations"])
    assert np.array_equal(zero["time_reversal"], si_ops["time_reversal"])
    assert "uni_number" not in si_ops, "非磁分支不带磁群身份（核空间群记号照旧）"


def test_magnetic_ops_preserve_the_magnetic_pattern(fm_ops, afm_ops):
    """磁群判据 ``m_{g(a)} = (−1)^θ m_a`` 对返回的**每个** op 成立（S2 Step 0 校准的独立复核）。

    这是磁群探测的物理定义：判据不成立的操作集会把真实磁图案当合法对称抹掉（静默错误面）。
    原子置换用本文件的独立实现（笛卡尔最小像），不调被测模块。
    """
    cell, positions = si_geometry_bohr()
    for ops, moments in ((fm_ops, [1.0, 1.0]), (afm_ops, [0.5, -0.5])):
        moment = np.asarray(moments)
        for rotation, translation, reversed_sign in zip(
            ops["rotations"], ops["translations"], ops["time_reversal"]
        ):
            image, mismatch = atom_image(cell, positions, rotation, translation)
            assert mismatch < 1e-8, "操作须把原子集合映到自身"
            sign = -1.0 if reversed_sign else 1.0
            assert np.allclose(moment[image], sign * moment, atol=1e-12), (
                f"判据 m_{{g(a)}} = (−1)^θ m_a 被违反（θ={bool(reversed_sign)}）"
            )
    # 两个容器都保持 48 个空间 op（θ 不改 op 数，只改每行带不带 Θ）。
    assert len(fm_ops["rotations"]) == len(afm_ops["rotations"]) == DIAMOND_OPERATIONS
    assert np.array_equal(fm_ops["rotations"], afm_ops["rotations"])


def test_magnetic_space_group_calibration(fm_ops, afm_ops):
    """磁群身份对照 BNS 表（校准值来自 S2 Step 0 探针；is_axial=False 的判据）。"""
    # FM: 227.128（type-I，Fd-3m，无 Θ）；AFM: 227.130（type-III，半 Θ）。
    assert fm_ops["bns_number"] == "227.128" and fm_ops["uni_number"] == 1630
    assert afm_ops["bns_number"] == "227.130" and afm_ops["uni_number"] == 1632
    assert (fm_ops["number"], fm_ops["international"]) == (227, "Fd-3m")
    assert (afm_ops["number"], afm_ops["international"]) == (227, "Fd-3m")
    # θ 的 improper/proper 分布（S2 Step 0 证据）：FM 一个都没有；AFM 两半各 12。
    for ops, expected in ((fm_ops, (0, 0)), (afm_ops, (12, 12))):
        det = np.rint(np.linalg.det(np.asarray(ops["rotations"]))).astype(int)
        flags = np.asarray(ops["time_reversal"])
        assert (int(flags[det == 1].sum()), int(flags[det == -1].sum())) == expected


def test_calc_symmetry_ops_reports_spglib_failure_as_value_error():
    """探测失败（结构退化）走 ValueError（D10 新模式 try/except），两条分支都不穿透 SpglibError。"""
    cell = np.eye(3) * 10.0
    overlap = np.array([[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0]])
    for magnetization in (None, [1.0, -1.0]):
        with pytest.raises(ValueError):
            calc_symmetry_ops(cell, overlap, SYMBOLS, symprec=1e-5,
                              magnetization=magnetization)


def test_magnetic_group_tolerance_follows_mag_symprec():
    """种子磁矩的近简并容差行为（spglib ``mag_symprec`` 缺省＝``symprec``）：影像会随之差。

    AFM 种子 ``[0.5, −0.5 + ε]``：ε < 1e-5 ⇒ 仍判 AFM（48 op、24 θ、227.130）；ε ≥ 1e-5 ⇒
    幅度差超出容差，只留保持每个原子的子群（24 op、θ 全 0、核群降为 216）。同一道理，一个
    原子上的极小非零种子（ε < 1e-5）被判成**灰群**（96 op、48 θ，227.129 type-II）——灰群里
    Θ 与空间 op 成对，磁化密度投影恒 0。
    """
    cell, positions = si_geometry_bohr()
    within = calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[0.5, -0.5 + 1e-8])
    assert len(within["rotations"]) == DIAMOND_OPERATIONS
    assert int(within["time_reversal"].sum()) == AFM_THETA1
    assert within["bns_number"] == "227.130"

    broken = calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[0.5, -0.5 + 1e-4])
    assert len(broken["rotations"]) == 24
    assert int(broken["time_reversal"].sum()) == 0
    assert broken["number"] == 216

    grey = calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[0.0, 1e-8])
    assert len(grey["rotations"]) == 2 * DIAMOND_OPERATIONS
    assert int(grey["time_reversal"].sum()) == DIAMOND_OPERATIONS
    assert grey["bns_number"] == "227.129"
    # 灰群（θ 半 True 半 False）：磁化密度被投影到 0（纯 Θ 在群里）。
    state = report_band_limited_density()
    projected = calc_symmetrized_magnetization_g(
        state["field"], grey, state["triples"], state["grid_shape"]
    )
    assert np.abs(projected).max() <= 1e-12 * np.abs(state["field"]).max()


def test_calc_symmetry_ops_magnetization_validation():
    """种子磁矩的形状/有限性校验（不静默广播/截断）；None 与全零等价。"""
    cell, positions = si_geometry_bohr()
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[1.0])
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[1.0, np.nan])
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=[1.0, 2.0, 3.0])
    plain = calc_symmetry_ops(cell, positions, SYMBOLS, magnetization=None)
    assert "bns_number" not in plain and bool(plain["time_reversal"].all())


# --------------------------------------------------------------------- 折叠（D4）


def test_ir_kpoints_magnetic_group_folding(afm_ops, fm_ops, si_ops):
    """磁群折叠：逐行 ``k → (−1)^θ R^{-T}k``；FM 在中心对称胞上退化非磁折叠；AFM 轨道更大。"""
    cell, _ = si_geometry_bohr()
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    keys = {"kmesh", "nk", "nk_full", "k_fractional", "k_cart", "weights", "orbit_sizes",
            "mapping", "n_ops_used"}

    afm = calc_ir_kpoints([3, 3, 3], reciprocal, afm_ops)
    assert set(afm) == keys
    assert afm["nk"] == 5 and afm["nk_full"] == 27
    assert sorted(afm["orbit_sizes"].tolist()) == [1, 4, 4, 6, 12]
    assert afm["weights"].sum() == pytest.approx(1.0, abs=1e-14)
    assert np.array_equal(afm["weights"], afm["orbit_sizes"] / 27.0)
    assert afm["mapping"].shape == (27,)
    assert set(afm["mapping"].tolist()) == set(range(afm["nk"]))

    # 非磁（全 True）与 nspin=1 的既有折叠同一轨道划分（等价硬门）。
    nonmag = calc_ir_kpoints([3, 3, 3], reciprocal, si_ops)
    assert nonmag["nk"] == 4 and sorted(nonmag["orbit_sizes"].tolist()) == [1, 6, 8, 12]
    assert np.array_equal(nonmag["mapping"], calc_ir_kpoints(
        [3, 3, 3], reciprocal, calc_symmetry_ops(*si_geometry_bohr(), SYMBOLS)
    )["mapping"])
    # FM（θ 全 0）：金刚石点群含反演 ⇒ 空间 op 集自身已闭合出相同轨道（但**不含** Θ）。
    fm = calc_ir_kpoints([3, 3, 3], reciprocal, fm_ops)
    assert fm["nk"] == 4 and sorted(fm["orbit_sizes"].tolist()) == [1, 6, 8, 12]
    # 磁序破缺让轨道更小、ir-k 更多（5 > 4）：Θ 只能与合法空间 op 配对。
    assert afm["nk"] > nonmag["nk"]


def test_ir_kpoints_rejects_scalar_time_reversal(si_ops):
    """标量 bool / 缺键的旧 container 被显式拒绝（D2 禁双轨，不静默当全 True/False）。"""
    cell, _ = si_geometry_bohr()
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    rotations = np.asarray(si_ops["rotations"])
    translations = np.asarray(si_ops["translations"])
    with pytest.raises(ValueError):
        calc_ir_kpoints([2, 2, 2], reciprocal, {"rotations": rotations,
                                                "translations": translations})
    with pytest.raises(ValueError):
        calc_ir_kpoints([2, 2, 2], reciprocal, {"rotations": rotations,
                                                "translations": translations,
                                                "time_reversal": True})
    with pytest.raises(ValueError):
        calc_ir_kpoints([2, 2, 2], reciprocal, {"rotations": rotations,
                                                "translations": translations,
                                                "time_reversal": np.ones(47, dtype=bool)})


# --------------------------------------------------------------------- 磁化密度对称化（D3）


@pytest.mark.parametrize("container_name", ["fm_ops", "afm_ops"])
def test_symmetrized_magnetization_is_a_projection(container_name, fm_ops, afm_ops):
    """(★磁) 的投影性质：幂等、保厄米、带符号群不变（与公式写法无关的群论后果）。"""
    containers = {"fm_ops": fm_ops, "afm_ops": afm_ops}
    ops = containers[container_name]
    state = report_band_limited_density()
    field, triples = state["field"], state["triples"]
    grid_shape, support = state["grid_shape"], state["support"]

    once = calc_symmetrized_magnetization_g(field, ops, triples, grid_shape)
    twice = calc_symmetrized_magnetization_g(once, ops, triples, grid_shape)
    scale = np.abs(once).max()
    assert scale > 0.0
    assert np.abs(twice - once).max() <= 1e-12 * scale, "磁群平均必须幂等（P² = P）"

    # 保厄米：m(−G) = conj(m(G))（实空间 m 仍为实）。
    position_of = {tuple(row): i for i, row in enumerate(triples.tolist())}
    for index, row in enumerate(triples.tolist()):
        opposite = position_of.get(tuple(-np.asarray(row)))
        if opposite is not None:
            assert once[index] == pytest.approx(np.conj(once[opposite]), abs=1e-11 * scale)

    # 带符号群不变：(−1)^θ e^{−iG·τ} m_sym(R^T G) == m_sym(G)。
    shape = np.asarray(grid_shape)
    half = np.abs(triples).max(axis=0)
    for rotation, translation, reversed_sign in zip(
        ops["rotations"], ops["translations"], ops["time_reversal"]
    ):
        mapped = triples @ rotation
        representable = np.all(np.abs(mapped) <= half, axis=1)
        flat = np.ravel_multi_index(np.mod(mapped, shape).T, tuple(shape))
        sign = -1.0 if reversed_sign else 1.0
        phase = sign * np.exp(-2j * np.pi * (triples @ translation))
        moved = np.where(representable, once[flat] * phase, 0.0)
        inside = representable & support
        assert np.abs(moved[inside] - once[inside]).max() <= 1e-11 * scale


def test_symmetrized_magnetization_moment_rules(fm_ops, afm_ops):
    """G=0 分量的群论后果：FM（θ≡0）保净磁矩；AFM（θ 半对半）把净磁矩压到 0。"""
    state = report_band_limited_density()
    field, triples = state["field"], state["triples"]
    grid_shape, zero = state["grid_shape"], state["zero"]

    fm = calc_symmetrized_magnetization_g(field, fm_ops, triples, grid_shape)
    fm_scale = np.abs(fm).max()
    assert abs(fm[zero] - field[zero]) <= 1e-13 * fm_scale, "FM 不抹净磁矩 m(G=0)"

    afm = calc_symmetrized_magnetization_g(field, afm_ops, triples, grid_shape)
    scale = np.abs(afm).max()
    assert abs(afm[zero]) <= 1e-12 * scale, "AFM 磁群（24 θ=1 / 24 θ=0）强制净磁矩为 0"
    # 标量总密度对两种容器同结果（总密度是自旋标量，Θ 恒等；磁群的空间部分＝核空间群）。
    scalar_mag = calc_symmetrized_rho_g(field, afm_ops, triples, grid_shape)
    scalar_plain = calc_symmetrized_rho_g(field, fm_ops, triples, grid_shape)
    assert np.abs(scalar_mag - scalar_plain).max() <= 1e-14 * np.abs(scalar_plain).max()


def test_grey_group_container_projects_magnetization_to_zero(si_ops):
    """非磁容器（灰群紧凑编码：Θ 恒在）：灰群含纯 Θ ⇒ m 的不变子空间只有 0。

    故对**任意** m（含 ζ=0 的 m ≡ 0）都返回零；不是把 (−1)^θ 逐行套上（那会给出 −avg(m)，
    连幂等都不成立）。ζ=0 的 m ≡ 0 退化为 0 是硬门前置。
    """
    state = report_band_limited_density()
    field = state["field"]
    projected = calc_symmetrized_magnetization_g(
        field, si_ops, state["triples"], state["grid_shape"]
    )
    assert np.all(projected == 0.0)
    zeros = np.zeros_like(field)
    assert np.all(
        calc_symmetrized_magnetization_g(zeros, si_ops, state["triples"],
                                         state["grid_shape"]) == 0.0
    )
    # 总密度（自旋标量）在灰群容器下仍是同一个群平均（Θ 恒等）。
    total = calc_symmetrized_rho_g(field, si_ops, state["triples"], state["grid_shape"])
    assert np.abs(total).max() > 0.0


# --------------------------------------------------------------------- 端到端（run）


@pytest.fixture(scope="module")
def zeta0_full():
    """ζ=0 nspin=2 全网格（27 k；显式 ``use_symmetry=False`` 对照腿）。"""
    return run(si_input(kmesh=(3, 3, 3), nspin=2), use_symmetry=False, **TIGHT_SCF)


@pytest.fixture(scope="module")
def zeta0_ir():
    """ζ=0 nspin=2 ir-k（4 k）+ (ρ_total, m) 对称化 + 力投影（非磁容器：全 True）。"""
    return run(si_input(kmesh=(3, 3, 3), nspin=2), use_symmetry=True, **TIGHT_SCF)


@pytest.fixture(scope="module")
def nspin1_ir():
    """nspin=1 ir-k 参照（ζ=0 退化硬门的对照）。"""
    return run(si_input(kmesh=(3, 3, 3), nspin=1), use_symmetry=True, **TIGHT_SCF)


@pytest.fixture(scope="module")
def afm_full():
    """AFM 种子 ``[0.5, −0.5]`` nspin=2 全网格（27 k；显式 ``use_symmetry=False`` 对照腿）。"""
    return run(si_input(kmesh=(3, 3, 3), nspin=2, initial_magnetization=[0.5, -0.5]),
               use_symmetry=False, **TIGHT_SCF)


@pytest.fixture(scope="module")
def afm_ir():
    """AFM 种子 ir-k（5 k，磁群 227.130）+ 磁化对称化 + 磁群力投影。"""
    return run(si_input(kmesh=(3, 3, 3), nspin=2, initial_magnetization=[0.5, -0.5]),
               use_symmetry=True, **TIGHT_SCF)


@needs_libxc
def test_zeta0_ir_matches_full_grid(zeta0_full, zeta0_ir, si_ops):
    """**验收** ζ=0：nspin=2 ir（4 k）与全网格（27 k）同一个自洽解（能量/力/密度/磁矩）。"""
    full, folded = zeta0_full, zeta0_ir
    assert full["kpoints"]["nk"] == 27 and folded["kpoints"]["nk"] == 4
    assert folded["kpoints"]["nk_full"] == 27
    assert np.sum(folded["kpoints"]["weights"]) == pytest.approx(1.0, abs=1e-14)
    assert np.allclose(np.sort(folded["kpoints"]["orbit_sizes"]), [1, 6, 8, 12])

    assert folded["converged"] is True and full["converged"] is True
    assert folded["energy"] == pytest.approx(full["energy"], rel=HOUSE_RTOL, abs=1e-9)
    assert folded["free_energy"] == pytest.approx(full["free_energy"], rel=HOUSE_RTOL, abs=1e-9)
    assert folded["charge"] == pytest.approx(full["charge"], abs=1e-9)
    assert folded["charge"] == pytest.approx(8.0, abs=1e-9)

    # 力：理想位 ir 路径经投影严格为 0；全网格剩 aliasing 量级（6.8e-4 eV/Å）。
    assert np.abs(folded["forces"]).max() * EV_PER_HARTREE_BOHR < 1e-9
    assert np.abs(full["forces"]).max() * EV_PER_HARTREE_BOHR < 1e-3

    # 磁矩不变量：ζ=0 恒 0（两通道逐位相等），ir vs 全一致。
    assert np.array_equal(folded["rho_spin"][..., 0], folded["rho_spin"][..., 1])
    assert folded["total_moment"] == 0.0 and full["total_moment"] == 0.0

    # 密度：只在 aliasing 底噪上可比（同 nspin=1 的 1e-5 相对口径）。
    grid_shape = tuple(full["pws"]["grid_shape"])
    full_g = fft_grid_to_g(full["rho_grid"], grid_shape)
    ir_g = fft_grid_to_g(folded["rho_grid"], grid_shape)
    assert np.abs(ir_g - full_g).max() / np.abs(full_g).max() < 1e-5
    # 对称化后的总密度在 G 空间严格群不变；G = 0 电荷不变。
    symmetric = calc_symmetrized_rho_g(
        ir_g, si_ops, full["pws"]["integer_triples"], grid_shape
    )
    assert np.abs(symmetric - ir_g).max() < 1e-12 * np.abs(ir_g).max()


@needs_libxc
def test_zeta0_spin_degenerates_to_nspin1_under_symmetry(zeta0_ir, nspin1_ir):
    """**验收** ζ=0：ir 路径下两通道逐位相同、能量/谱退化到 ``nspin=1``（对称约化全链）。"""
    spin, reference = zeta0_ir, nspin1_ir
    assert spin["converged"] is True and reference["converged"] is True
    assert spin["kpoints"]["nk"] == reference["kpoints"]["nk"] == 4
    assert spin["energy"] == pytest.approx(reference["energy"], rel=0.0, abs=1e-8)
    assert spin["charge"] - reference["charge"] == pytest.approx(0.0, abs=1e-10)
    assert np.array_equal(spin["rho_spin"][..., 0], spin["rho_spin"][..., 1])
    assert np.array_equal(spin["rho_spin"].sum(axis=-1), spin["rho_grid"])
    # 谱：两通道逐位相同，且逐 k 逐通道退化到 nspin=1 的谱。
    for ispin in range(2):
        assert np.array_equal(spin["evals"][0], spin["evals"][1])
        for ik, energies in enumerate(spin["evals"][ispin]):
            assert np.max(np.abs(energies - np.asarray(reference["evals"][ik]))) < 1e-8
    assert np.max(np.abs(spin["forces"] - reference["forces"])) * EV_PER_HARTREE_BOHR < 1e-6


@needs_libxc
def test_afm_seed_ir_matches_full_grid(afm_full, afm_ir):
    """**验收** 磁序（AFM 种子）：ir（5 k，磁群）与全网格（27 k）同一个自洽解 + 不变量。"""
    full, folded = afm_full, afm_ir
    assert full["kpoints"]["nk"] == 27 and folded["kpoints"]["nk"] == 5
    assert folded["kpoints"]["nk_full"] == 27
    assert np.sum(folded["kpoints"]["weights"]) == pytest.approx(1.0, abs=1e-14)
    assert sorted(folded["kpoints"]["orbit_sizes"].tolist()) == [1, 4, 4, 6, 12]

    assert folded["converged"] is True and full["converged"] is True
    assert folded["energy"] == pytest.approx(full["energy"], rel=HOUSE_RTOL, abs=1e-9)
    assert folded["free_energy"] == pytest.approx(full["free_energy"], rel=HOUSE_RTOL, abs=1e-9)
    assert folded["charge"] == pytest.approx(8.0, abs=1e-9)

    assert np.abs(folded["forces"]).max() * EV_PER_HARTREE_BOHR < 1e-9
    assert np.abs(full["forces"]).max() * EV_PER_HARTREE_BOHR < 1e-3

    # Si 的 LDA 基态非磁：种子磁矩自洽弛豫回 0（播种不钉假磁矩），ir vs 全一致。
    assert abs(folded["total_moment"]) < 1e-6 and abs(full["total_moment"]) < 1e-6
    assert np.array_equal(folded["rho_spin"].sum(axis=-1), folded["rho_grid"])

    grid_shape = tuple(full["pws"]["grid_shape"])
    full_g = fft_grid_to_g(full["rho_grid"], grid_shape)
    ir_g = fft_grid_to_g(folded["rho_grid"], grid_shape)
    assert np.abs(ir_g - full_g).max() / np.abs(full_g).max() < 1e-5


@needs_libxc
def test_afm_even_mesh_residual_force_is_projected_out():
    """偶数 2×2×2：AFM 磁群路径的理想位力 6.2e-2 → 0（磁群密度对称化 + 磁群力投影）。

    全网格腿的残力来自「偶数网格不闭合于点群」（wave-2/15 记录 6.2e-2；nspin=2 实测 6.23e-2），
    是同一物理量；对称路径用**磁群**的 48 个操作（空间部分＝核空间群）把密度投回对称子空间、
    把力投影到不变子空间 ⇒ 严格 0。
    """
    data = si_input(kmesh=(2, 2, 2), nspin=2, initial_magnetization=[0.5, -0.5])
    folded = run(data, use_symmetry=True, **TIGHT_SCF)
    plain = run(data, use_symmetry=False, **TIGHT_SCF)
    assert folded["converged"] is True and plain["converged"] is True
    assert plain["kpoints"]["nk"] == 8 and folded["kpoints"]["nk"] == 4
    assert folded["kpoints"]["nk_full"] == 8
    assert np.sum(folded["kpoints"]["weights"]) == pytest.approx(1.0, abs=1e-14)
    assert np.abs(folded["forces"]).max() * EV_PER_HARTREE_BOHR < 1e-9
    assert np.abs(folded["forces"].sum(axis=0)).max() < 1e-12
    assert np.abs(plain["forces"]).max() * EV_PER_HARTREE_BOHR > 5e-2, "全网格偶数网格残力"
    assert folded["charge"] == pytest.approx(8.0, abs=1e-9)
