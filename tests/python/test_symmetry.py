"""对称性约化自测（任务卡 wave-2/18；决策依据 ADR-0018）。

被测（``python/adm/scf/symmetry.py`` + ``run`` 的 ``use_symmetry`` 开关）：

- :func:`calc_symmetry_ops` —— 空间群操作（spglib 探测的部分）；
- :func:`calc_ir_kpoints` —— 完整 MP 网格 → ir-k + 权重（**我们**的折叠）；
- :func:`calc_symmetrized_rho_g` —— 倒空间密度对称化（**我们**的显式公式，含非简并平移相位）；
- :func:`calc_symmetrized_forces` —— 力的空间群投影（ir-k 路径必需）；
- ``run(use_symmetry=True)``（默认，wave-26 S1 翻转）的整链路，以及 ``use_symmetry=False``
  全网格对照腿不变。

期望值来源（**不是实现自证**）：

- **金刚石的操作数 48**：Fd-3m（#227）的一般位置重数 192，常规立方胞含 4 个格点 ⇒ 原胞阶
  ``192/4 = 48``（八面体点群 ``O_h`` 的 48 个操作各配一个 fcc 平移）。测试不假定具体矩阵，
  另用两条**独立性质**钉住它——(a) 每个操作保分数坐标度规 ``Rᵀ(A Aᵀ)R = A Aᵀ``（等距性），
  (b) 每个操作把原子集合映到自身（最小像 + 笛卡尔距离重算）。
- **折叠**：与 spglib 官方 :func:`spglib.get_ir_reciprocal_mesh` 的**轨道划分**逐一比对
  （``n = 1…7``；奇偶网格用不同的 ``is_shift``，见 helper 注释），并核对 ``Σ w = 1``。
  spglib 只用于交叉核对，不是折叠实现的一部分（ADR-0018：ops 由它给，折叠由我们做）。
- **密度对称化**：群平均是不变子空间上的正交投影 ⇒ 幂等（``P² = P``）、群不变、保厄米；
  原子赝密度叠加（:func:`calc_rho_from_atomic`，几何对称时按构造群不变）是不动点。
  这三条只依赖"投影"的定义，与公式写法无关。**注意带限**：断言前先做 ``|G| ≤ 2G_max`` 球掩模
  （两个 ``|G+k| ≤ G_max`` 的波函数之积的支撑），球外的四角是零填充——不掩模测到的是
  "atomic 初猜不是带限的"（偏差 ~3e-7，见 docs/design/symmetry-reduction.md §4）。
- **力投影**：投影后的力必须满足"对每个操作 ``M_gᵀ F_{g(a)} = F_a``"（这就是不变子空间的定义）。
- **ir + 对称化 vs 全网格（3×3×3）**：两者是**同一个离散泛函**的两种求和口径，自洽点上总能
  因变分平稳而一致（容差按实测留余量），密度只在 aliasing 底噪（~1e-6 相对）上可比。
- **偶数网格残力**：wave-2/15 记录的全网格理想位残力 6.2e-2 eV/Å 来自"2×2×2 网格不被点群闭合"
  （``tests/python/test_forces.py`` 已单测这条事实）；ir+对称化路径应为 0（投影）。

运行（abk-py 环境，需 spglib；缺包时整文件 skip）：

    micromamba run -n abk-py python -m pytest tests/python/test_symmetry.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

spglib = pytest.importorskip("spglib")
# spglib ≥ 2.7 新错误模式（D10，同 calc_symmetry_ops）：本文件直接调官方
# ``get_ir_reciprocal_mesh`` 交叉核对，旧模式每次调用发一条 OLD_ERROR_HANDLING
# DeprecationWarning；探测失败在新模式下 raise SpglibError（非返回 None，无 None 判错）。
try:
    spglib.error.OLD_ERROR_HANDLING = False
except AttributeError:  # pragma: no cover - 仅 spglib < 2.7 无 error 子模块
    pass

from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    BOHR_PER_ANGSTROM,
    EigensolverStrategy,
    calc_ir_kpoints,
    calc_rho_from_atomic,
    calc_structure_factor,
    calc_symmetrized_forces,
    calc_symmetrized_rho_g,
    calc_symmetry_ops,
    enumerate_kpoints,
    enumerate_planewaves,
    fft_grid_to_g,
    run,
)

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"

#: 测试基准体系：Si 金刚石，实验晶格常数 5.43 Å（与 test_kpoints / test_forces 同一体系）。
SI_LATTICE_ANGSTROM = 5.43
#: 与既有 k 点/力测试同一截断（Hartree）。
SI_CUTOFF_HARTREE = 8.0
#: 1 Ha/Bohr → eV/Å（力的单位换算）。
HA_BOHR_TO_EV_ANGSTROM = 27.211386245988 / 0.529177210903
#: Γ-only 默认路径（wave-26 S1 起 ``use_symmetry=True``）的逐位基线（DENSE，200/tol 1e-8）。
#: 默认对称约化会对 Γ-only 也做每步密度对称化 + 收敛后力投影，轨迹改变量级 2.6e-8 Ha
#: （S0-report §① 实测；容差内物理等价），故 wave-26 S1 重钉为新默认值。
#: 基线变更记录：2026-12-15 单 OpenBLAS 0.3.26 环境统一后重录；
#: 2026-12-23 wave-26 S1 默认翻转重钉（旧全网格值 -9.05281892808701 保留在下一常量作显式
#: ``use_symmetry=False`` 对照腿）；跨构建 bitwise 不承诺。
SI_GAMMA_ENERGY_SIGMA0 = -9.052818953667687
#: 显式 ``use_symmetry=False`` 的全网格 Γ-only 基线（wave-2/12/15 记录，逐位不变）。
SI_GAMMA_ENERGY_SIGMA0_FULL_GRID = -9.05281892808701
#: 密度带限：两个 ``|G+k| ≤ G_max`` 的波函数之积支撑在 ``|G| ≤ 2G_max``。
BAND_LIMIT = 2.0 * np.sqrt(2.0 * SI_CUTOFF_HARTREE)
#: 度量保持 / 两种求和口径能量的相对项（house norm，卡 B ``assert_close`` 同形；
#: 复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py 实测度量保真 dev = 0.0 @ scale 5.26e1；ir-k vs 全网格
#: 能量实测 ``2.1e-10 Ha``（模块 docstring 记录）@ scale O(9) ⇒ 选定 1e-10，
#: 配合保留的绝对底（1e-10 Ha）裕度 ≥4.8×（≥3×）；电荷/权重等物理不变量保持纯绝对。
HOUSE_RTOL = 1e-10


# --------------------------------------------------------------------------- 几何与工具


def diamond_cell(length_angstrom):
    """金刚石结构的 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def diamond_positions(length_angstrom, displacement_angstrom=0.0):
    """金刚石原胞的两个 Si（笛卡尔，Å）；可选沿 z 的位移（做对称破缺用）。"""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [
                0.25 * length_angstrom,
                0.25 * length_angstrom,
                0.25 * length_angstrom + displacement_angstrom,
            ],
        ],
        dtype=np.float64,
    )


def si_input(kmesh=(1, 1, 1), displacement_angstrom=0.0):
    """Si 金刚石输入 dict（几何 Å，契约见 adm.scf.input）。"""
    return {
        "cell": diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": diamond_positions(SI_LATTICE_ANGSTROM, displacement_angstrom),
        },
        "kmesh": list(kmesh),
        "cutoff": SI_CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


def si_geometry_bohr(displacement_angstrom=0.0):
    """(cell, positions, fractional, numbers)：Bohr 内部单位的几何 + spglib cell 元组要的量。"""
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    positions = diamond_positions(SI_LATTICE_ANGSTROM, displacement_angstrom) * (
        BOHR_PER_ANGSTROM
    )
    fractional = positions @ np.linalg.inv(cell)
    return cell, positions, fractional, [1, 1]


def si_ops(displacement_angstrom=0.0):
    """:func:`calc_symmetry_ops` 的 Si 金刚石结果（几何在 Bohr，与 run 内部一致）。"""
    cell, positions, _, _ = si_geometry_bohr(displacement_angstrom)
    return calc_symmetry_ops(cell, positions, ["Si", "Si"])


def atom_permutation(cell, positions, rotation, translation):
    """独立重算操作 ``g`` 下的原子置换（最小像 + 笛卡尔距离，不用被测实现的 helper）。"""
    fractional = positions @ np.linalg.inv(cell)
    image = np.mod(fractional @ rotation.T + translation, 1.0)
    difference = np.mod(image[:, None, :] - fractional[None, :, :] + 0.5, 1.0) - 0.5
    distance = np.linalg.norm(difference @ cell, axis=-1)
    return np.argmin(distance, axis=1), distance.min(axis=1).max()


def cartesian_rotation(cell, rotation):
    """分数坐标旋转对应的笛卡尔旋转 ``M = Aᵀ R A⁻ᵀ``（``r' = M r``）。"""
    return cell.T @ rotation @ np.linalg.inv(cell.T)


def assert_group_invariant_forces(forces, cell, positions, ops, tol=1e-12):
    """断言 ``forces`` 落在空间群不变子空间：对每个操作 ``M_gᵀ F_{g(a)} = F_a``。"""
    for rotation, translation in zip(ops["rotations"], ops["translations"]):
        permutation, mismatch = atom_permutation(cell, positions, rotation, translation)
        assert mismatch < 1e-8
        moved = forces[permutation] @ cartesian_rotation(cell, rotation)
        assert np.abs(moved - forces).max() < tol


# --------------------------------------------------------------------------- 空间群操作


def test_calc_symmetry_ops_diamond_group():
    """金刚石：48 个操作、#227 / Fd-3m，每个操作都保度规、保原子集合，且存在非简并平移。"""
    cell, positions, fractional, _ = si_geometry_bohr()
    ops = si_ops()

    assert len(ops["rotations"]) == 48, "Fd-3m 原胞阶 = 192/4 = 48"
    assert ops["number"] == 227
    assert ops["international"].startswith("Fd-3m")
    # 时间反演契约是逐 op 数组 (nops,)（ADR-0018 增补 D2；标量 bool 旧路已废）：非磁全 True。
    assert np.asarray(ops["time_reversal"]).shape == (48,)
    assert np.asarray(ops["time_reversal"]).dtype == bool
    assert bool(np.all(ops["time_reversal"])), "非磁 nspin=1：Θ 恒在（全 True）"
    assert ops["symprec"] == pytest.approx(1e-5)

    rotations = np.asarray(ops["rotations"])
    translations = np.asarray(ops["translations"])
    assert rotations.shape == (48, 3, 3) and translations.shape == (48, 3)
    assert np.array_equal(rotations, np.rint(rotations).astype(int))
    assert set(np.linalg.det(rotations).round().astype(int).tolist()) <= {1, -1}
    assert np.all(translations >= -1e-12) and np.all(translations < 1.0 + 1e-12)

    identity = np.all(rotations == np.eye(3, dtype=int), axis=(1, 2))
    assert identity.sum() >= 1, "恒等操作必须在"
    assert np.allclose(translations[identity] % 1.0, 0.0, atol=1e-12)

    # 独立性质 (a)：保分数坐标度规（等价于"映射是等距"）
    metric = cell @ cell.T
    for rotation in rotations:
        assert np.allclose(rotation.T @ metric @ rotation, metric, rtol=HOUSE_RTOL, atol=1e-10)

    # 独立性质 (b)：把原子集合映到自身
    for rotation, translation in zip(rotations, translations):
        _, mismatch = atom_permutation(cell, positions, rotation, translation)
        assert mismatch < 1e-8

    # 非简并平移：41/48 个操作带非零 τ，其中必须有金刚石特征的 (1/4,1/4,1/4) glide。
    # 没有它，`calc_symmetrized_rho_g` 里的平移相位那一步就测不到（纯旋转平均修不好偶数网格）。
    nonzero = np.abs(translations % 1.0).max(axis=1) > 1e-8
    assert nonzero.sum() >= 24, "Fd-3m 有大量非简并平移"
    assert np.any(np.all(np.isclose(np.mod(translations, 1.0), 0.25, atol=1e-12), axis=1))


def test_calc_symmetry_ops_validation():
    """形状/长度/容差/退化几何的拒绝路径（不静默猜测）。"""
    cell, positions, _, _ = si_geometry_bohr()

    with pytest.raises(ValueError):
        calc_symmetry_ops(cell[0], positions, ["Si", "Si"])
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions, ["Si"])
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions[:0], [])
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions, ["Si", "Si"], symprec=0.0)
    with pytest.raises(ValueError):
        calc_symmetry_ops(cell, positions, ["Si", "Si"], symprec=-1.0)
    with pytest.raises(ValueError):
        calc_symmetry_ops(np.zeros((3, 3)), positions, ["Si", "Si"])


# --------------------------------------------------------------------------- ir-k 折叠


def spglib_orbit_partition(mesh_size, cell, fractional, numbers):
    """spglib 官方 ir 网格 API 给出的轨道划分（已重标到本仓库的网格下标）。

    两个约定细节（弄反会得到"看起来不同"的划分，其实是另一个网格）：

    - ``is_shift``：本仓库的 MP 网格是标准移位 ``(2m + 1 − n)/(2n)``——奇数 ``n`` 以 Γ 为中心
      ⇒ spglib 的 ``is_shift = 0``；偶数 ``n`` 是半格移位 ⇒ ``is_shift = 1``。
    - spglib 的 ``mapping`` 是它自己的网格序，**不能按位置逐个比**；要比的是划分（按标签分组
      得到的"同轨道 k 集合"），并用 ``k = (address + shift/2)/n`` 把网格点换到本仓库下标上。
    """
    shift = 0 if mesh_size % 2 == 1 else 1
    mapping, addresses = spglib.get_ir_reciprocal_mesh(
        [mesh_size] * 3, (cell, fractional, numbers), is_shift=[shift] * 3
    )
    spglib_k = (np.asarray(addresses, dtype=np.float64) + 0.5 * shift) / float(mesh_size)
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    ours = enumerate_kpoints([mesh_size] * 3, reciprocal)
    ours_k = np.asarray(ours["k_fractional"], dtype=np.float64)

    difference = ours_k[None, :, :] - spglib_k[:, None, :]
    distance = np.abs(np.mod(difference + 0.5, 1.0) - 0.5).max(axis=2)
    our_index = np.argmin(distance, axis=1)
    assert distance[np.arange(our_index.size), our_index].max() < 1e-8
    assert len(set(our_index.tolist())) == ours["nk"], "两套网格必须一一对应"

    partition = {}
    for grid_index, label in zip(our_index.tolist(), np.asarray(mapping).tolist()):
        partition.setdefault(label, set()).add(grid_index)
    return {frozenset(orbit) for orbit in partition.values()}


def our_orbit_partition(kmesh, reciprocal, symmetry_ops):
    """本仓库折叠给出的轨道划分（与 :func:`spglib_orbit_partition` 同一表述）+ 原始返回。"""
    folded = calc_ir_kpoints(kmesh, reciprocal, symmetry_ops)
    partition = {}
    for grid_index, label in enumerate(np.asarray(folded["mapping"]).tolist()):
        partition.setdefault(label, set()).add(grid_index)
    return {frozenset(orbit) for orbit in partition.values()}, folded


def test_ir_kpoints_match_spglib():
    """折叠的**轨道划分**与 spglib 官方 ir 网格逐点一致（n = 1…7，含偶数网格与时间反演）。"""
    cell, _, fractional, numbers = si_geometry_bohr()
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    ops = si_ops()
    assert np.asarray(ops["time_reversal"]).shape == (48,)
    assert bool(np.all(ops["time_reversal"]))

    for mesh_size in range(1, 8):
        expected = spglib_orbit_partition(mesh_size, cell, fractional, numbers)
        ours, folded = our_orbit_partition([mesh_size] * 3, reciprocal, ops)
        assert ours == expected, f"orbit partition mismatch at n={mesh_size}"
        assert folded["nk"] == len(expected)
        assert folded["nk_full"] == mesh_size**3
        assert np.sum(folded["weights"]) == pytest.approx(1.0, abs=1e-14)
        assert np.array_equal(
            folded["weights"], folded["orbit_sizes"] / float(mesh_size**3)
        )

    # 交叉核对里最值得记住的两档：3×3×3 的 27 → 4（1 + 6 + 8 + 12），2×2×2 的 8 → 2
    three, _ = our_orbit_partition([3, 3, 3], reciprocal, ops)
    two, _ = our_orbit_partition([2, 2, 2], reciprocal, ops)
    assert len(three) == 4 and len(two) == 2


def test_ir_kpoints_weights_and_reduction():
    """权重口径（Σw = 1、w = |orbit|/nk_full）、映射自洽、Γ-only 退化、降幅倍数。"""
    cell, _, _, _ = si_geometry_bohr()
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    ops = si_ops()

    gamma = calc_ir_kpoints([1, 1, 1], reciprocal, ops)
    assert gamma["nk"] == 1 and gamma["nk_full"] == 1
    assert np.array_equal(gamma["k_fractional"], np.zeros((1, 3)))
    assert gamma["weights"].tolist() == [1.0]
    assert gamma["orbit_sizes"].tolist() == [1]
    assert np.array_equal(gamma["mapping"], np.zeros(1, dtype=int))

    for kmesh, expected_nk in (([2, 2, 2], 2), ([3, 3, 3], 4), ([4, 4, 4], 10)):
        folded = calc_ir_kpoints(kmesh, reciprocal, ops)
        nk_full = int(np.prod(kmesh))
        assert folded["nk"] == expected_nk
        assert folded["nk_full"] == nk_full
        assert folded["weights"].sum() == pytest.approx(1.0, abs=1e-14)
        assert folded["orbit_sizes"].sum() == nk_full
        assert np.array_equal(
            folded["weights"], folded["orbit_sizes"] / float(nk_full)
        )
        assert np.all(folded["weights"] > 0.0)
        # 映射自洽：代表点在自己轨道里（`mapping[网格下标]` = 所属 ir-k 下标）
        grid = np.asarray(enumerate_kpoints(kmesh, reciprocal)["k_fractional"])
        for ir_index, k_fractional in enumerate(folded["k_fractional"]):
            grid_index = int(
                np.argmax(np.all(np.isclose(grid, k_fractional, atol=1e-12), axis=1))
            )
            assert folded["mapping"][grid_index] == ir_index
        assert folded["mapping"].min() == 0
        assert folded["mapping"].max() == folded["nk"] - 1

    # 降幅（本卡的正收益）：3×3×3 从 27 降到 4
    folded = calc_ir_kpoints([3, 3, 3], reciprocal, ops)
    assert folded["nk_full"] // folded["nk"] >= 6


def test_ir_kpoints_validation():
    """非法 kmesh / 缺键的 ops 报 ValueError（不静默按"无对称"处理）。"""
    cell, _, _, _ = si_geometry_bohr()
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    ops = si_ops()

    with pytest.raises(ValueError):
        calc_ir_kpoints([0, 2, 2], reciprocal, ops)
    with pytest.raises(ValueError):
        calc_ir_kpoints([2, 2], reciprocal, ops)
    with pytest.raises(ValueError):
        calc_ir_kpoints([2, 2, 2], reciprocal, {"rotations": ops["rotations"]})
    with pytest.raises(ValueError):
        calc_ir_kpoints(
            [2, 2, 2],
            reciprocal,
            {"rotations": ops["rotations"][0], "translations": ops["translations"]},
        )


# --------------------------------------------------------------------------- 密度对称化


@pytest.fixture(scope="module")
def band_limited_rho():
    """带限随机密度（球掩模到 ``|G| ≤ 2G_max``）+ 平面波机器。"""
    cell, _, _, _ = si_geometry_bohr()
    pws = enumerate_planewaves(cell, SI_CUTOFF_HARTREE)
    grid_shape = tuple(pws["grid_shape"])
    generator = np.random.default_rng(20240618)
    rho_g = fft_grid_to_g(generator.standard_normal(int(np.prod(grid_shape))), grid_shape)
    support = np.linalg.norm(pws["g_cart"], axis=1) <= BAND_LIMIT
    return {
        "pws": pws,
        "grid_shape": grid_shape,
        "rho_g": np.where(support, rho_g, 0.0),
        "support": support,
    }


def test_symmetrized_rho_g_is_projection(band_limited_rho):
    """幂等（P² = P）、保厄米、G = 0 不动、非法输入报错（与公式写法无关的投影性质）。"""
    pws = band_limited_rho["pws"]
    grid_shape = band_limited_rho["grid_shape"]
    rho_g = band_limited_rho["rho_g"]
    ops = si_ops()
    triples = pws["integer_triples"]

    once = calc_symmetrized_rho_g(rho_g, ops, triples, grid_shape)
    twice = calc_symmetrized_rho_g(once, ops, triples, grid_shape)
    scale = np.abs(once).max()
    assert np.abs(twice - once).max() <= 1e-12 * scale, "群平均必须幂等"

    # 保厄米性：ρ(−G) = conj(ρ(G)) ⇒ 实空间密度仍是实数
    integer_triples = np.asarray(triples).astype(int)
    position_of = {
        tuple(triple): position for position, triple in enumerate(integer_triples.tolist())
    }
    for position, triple in enumerate(integer_triples.tolist()):
        opposite = position_of.get(tuple((-integer_triples[position]).tolist()))
        if opposite is None:
            continue
        assert once[position] == pytest.approx(np.conj(once[opposite]), abs=1e-11 * scale)

    # G = 0 分量不变（相位恒 1、像仍是 0 ⇒ 电荷不变）；48 项平均只差 1 ulp
    zero = position_of[(0, 0, 0)]
    assert once[zero] == pytest.approx(rho_g[zero], rel=1e-15)

    # G = 0 分量不变（相位恒 1、像仍是 0 ⇒ 电荷不变）；48 项平均只差 1 ulp
    zero = position_of[(0, 0, 0)]
    assert once[zero] == pytest.approx(rho_g[zero], rel=1e-15)

    with pytest.raises(ValueError):
        calc_symmetrized_rho_g(
            rho_g,
            {"rotations": np.zeros((0, 3, 3), dtype=int), "translations": np.zeros((0, 3))},
            triples,
            grid_shape,
        )
    with pytest.raises(ValueError):
        calc_symmetrized_rho_g(rho_g[:-1], ops, triples, grid_shape)
    with pytest.raises(ValueError):
        calc_symmetrized_rho_g(rho_g, ops, triples[:-1], grid_shape)


def test_symmetrized_rho_g_is_group_invariant(band_limited_rho):
    """对称化结果对**每个**操作不变：``ρ_sym(G) = e^{−iG·τ}·ρ_sym(RᵀG)``（含平移相位）。"""
    pws = band_limited_rho["pws"]
    grid_shape = band_limited_rho["grid_shape"]
    rho_g = band_limited_rho["rho_g"]
    support = band_limited_rho["support"]
    ops = si_ops()
    triples = pws["integer_triples"]

    symmetric = calc_symmetrized_rho_g(rho_g, ops, triples, grid_shape)
    scale = np.abs(symmetric).max()
    shape = np.asarray(grid_shape)
    half = np.abs(triples).max(axis=0)

    for rotation, translation in zip(ops["rotations"], ops["translations"]):
        mapped = triples @ rotation  # h' = Rᵀ h
        representable = np.all(np.abs(mapped) <= half, axis=1)
        flat = np.ravel_multi_index(np.mod(mapped, shape).T, tuple(shape))
        phase = np.exp(-2j * np.pi * (triples @ translation))
        moved = np.where(representable, symmetric[flat] * phase, 0.0)
        inside = representable & support
        assert np.abs(moved[inside] - symmetric[inside]).max() <= 1e-11 * scale


def test_symmetrized_rho_g_keeps_atomic_density():
    """原子赝密度叠加（按构造群不变）是对称化的**不动点**，且电荷不变。"""
    cell, positions, _, _ = si_geometry_bohr()
    pws = enumerate_planewaves(cell, SI_CUTOFF_HARTREE)
    pseudopotential = read_upf(str(PP_PATH))
    grid_shape = tuple(pws["grid_shape"])
    g_cart = pws["g_cart"]
    rho_g = calc_rho_from_atomic(
        np.linalg.norm(g_cart, axis=1),
        calc_structure_factor(g_cart, positions),
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        pseudopotential["rhoatom"],
        pws["volume"],
    )
    # 只断言带限部分：原子初猜的径向变换在球外四角也不为零，而"像超出可表示范围 ⇒ 按 0 累加"
    # 这条精确性只对带限密度成立（模块 docstring）。
    support = np.linalg.norm(g_cart, axis=1) <= BAND_LIMIT
    band_limited = np.where(support, rho_g, 0.0)

    ops = si_ops()
    triples = pws["integer_triples"]
    symmetric = calc_symmetrized_rho_g(band_limited, ops, triples, grid_shape)
    scale = np.abs(band_limited).max()
    assert np.abs(symmetric - band_limited).max() <= 1e-12 * scale

    # 电荷：∫ρ dr = Ω·ρ(G=0) = N_e = 8（G = 0 分量逐位不变）
    position_of = {
        tuple(triple): position
        for position, triple in enumerate(np.asarray(triples).astype(int).tolist())
    }
    zero = position_of[(0, 0, 0)]
    assert pws["volume"] * symmetric[zero].real == pytest.approx(8.0, abs=1e-10)
    assert symmetric[zero] == pytest.approx(band_limited[zero], rel=1e-15)


# --------------------------------------------------------------------------- 力投影


def test_symmetrized_forces_projection():
    """力投影：落在不变子空间、幂等、总力守恒、理想位把协变假力清零。"""
    cell, positions, _, _ = si_geometry_bohr()
    ops = si_ops()
    generator = np.random.default_rng(7)
    random_forces = generator.standard_normal((2, 3))
    random_forces -= random_forces.mean(axis=0)  # 总力为 0

    projected = calc_symmetrized_forces(random_forces, cell, positions, ops)
    assert_group_invariant_forces(projected, cell, positions, ops)
    assert (
        np.abs(calc_symmetrized_forces(projected, cell, positions, ops) - projected).max()
        < 1e-14
    )
    assert np.abs(projected.sum(axis=0)).max() < 1e-14, "总力为 0 时投影后仍为 0"

    # ir-k 路径的病：逐 k 非局域力 4–5 eV/Å，加权和(3.5 eV/Å)全在非不变通道里 → 投影后为 0
    artifact = np.array(
        [[-1.62500119, -1.62500119, -3.5057844], [1.62493664, 1.62493664, 3.50571746]]
    ) / HA_BOHR_TO_EV_ANGSTROM
    residual = calc_symmetrized_forces(artifact, cell, positions, ops)
    assert np.abs(residual).max() * HA_BOHR_TO_EV_ANGSTROM < 1e-10

    # 破缺几何（C3v，操作数下降）：投影非零，但必须落在**新的**不变子空间里
    _, displaced, _, _ = si_geometry_bohr(0.02)
    displaced_ops = si_ops(0.02)
    assert len(displaced_ops["rotations"]) < 48
    physical = calc_symmetrized_forces(artifact, cell, displaced, displaced_ops)
    assert np.abs(physical).max() > 1e-3, "破缺几何上不该把力整体抹平"
    assert_group_invariant_forces(physical, cell, displaced, displaced_ops)

    with pytest.raises(ValueError):
        calc_symmetrized_forces(random_forces[:1], cell, positions, ops)
    with pytest.raises(ValueError):
        calc_symmetrized_forces(random_forces[0], cell, positions, ops)
    with pytest.raises(ValueError):
        calc_symmetrized_forces(
            random_forces,
            cell,
            positions,
            {"rotations": np.zeros((0, 3, 3), dtype=int), "translations": np.zeros((0, 3))},
        )


def test_symmetrized_forces_rejects_broken_geometry():
    """几何与操作不一致（原子跑了 > tol）时抛 ValueError，而不是挑最近原子继续算。"""
    cell, positions, _, _ = si_geometry_bohr()
    ops = si_ops()
    shifted = positions.copy()
    shifted[1] += np.array([0.0, 0.0, 0.3]) * BOHR_PER_ANGSTROM
    with pytest.raises(ValueError):
        calc_symmetrized_forces(np.zeros((2, 3)), cell, shifted, ops)


# --------------------------------------------------------------------------- 整链路


@pytest.fixture(scope="module")
def full_grid_3x3x3():
    """3×3×3 完整 MP 网格（27 k）的收敛结果（显式 ``use_symmetry=False`` 对照腿）。"""
    return run(
        si_input([3, 3, 3]),
        tol_drho=1e-11,
        tol_energy=1e-12,
        max_iter=300,
        use_symmetry=False,
    )


@pytest.fixture(scope="module")
def ir_grid_3x3x3():
    """3×3×3 折叠后的 ir-k（4 k）+ 密度对称化 + 力投影。"""
    return run(
        si_input([3, 3, 3]),
        tol_drho=1e-11,
        tol_energy=1e-12,
        max_iter=300,
        use_symmetry=True,
    )


def test_ir_matches_full_grid_3x3x3(full_grid_3x3x3, ir_grid_3x3x3):
    """**验收**：3×3×3 的 ir+对称化与全网格给出同一个自洽解（能量/密度/电荷/力）。"""
    full = full_grid_3x3x3
    folded = ir_grid_3x3x3
    assert full["kpoints"]["nk"] == 27 and folded["kpoints"]["nk"] == 4
    assert folded["kpoints"]["nk_full"] == 27
    assert np.sum(folded["kpoints"]["weights"]) == pytest.approx(1.0, abs=1e-14)
    assert np.allclose(
        np.sort(folded["kpoints"]["orbit_sizes"]), [1, 6, 8, 12]
    ), "金刚石 3×3×3 的轨道大小（1 = Γ；含时间反演成员）"

    # 总能：变分平稳 ⇒ 两种求和口径在自洽点一致（实测 2.1e-10 Ha）
    assert folded["energy"] == pytest.approx(full["energy"], rel=HOUSE_RTOL, abs=1e-9)
    assert folded["free_energy"] == pytest.approx(full["free_energy"], rel=HOUSE_RTOL, abs=1e-9)
    assert folded["converged"] is True and full["converged"] is True
    assert folded["charge"] == pytest.approx(full["charge"], abs=1e-9)
    assert folded["charge"] == pytest.approx(8.0, abs=1e-9)

    # 力：理想位两条路径都该给 0；ir 路径经投影严格为 0，全网格剩 aliasing 量级（6.8e-4）
    assert np.abs(folded["forces"]).max() * HA_BOHR_TO_EV_ANGSTROM < 1e-9
    assert np.abs(full["forces"]).max() * HA_BOHR_TO_EV_ANGSTROM < 1e-3

    # 密度：只在 aliasing 底噪上可比（XC 的点积在 padded 网格上留一层 ~1e-6 的相对不对称，
    # 对称化把它抹掉——物理上更正确的一侧，见 docs/design/symmetry-reduction.md §4）
    grid_shape = tuple(full["pws"]["grid_shape"])
    full_g = fft_grid_to_g(full["rho_grid"], grid_shape)
    ir_g = fft_grid_to_g(folded["rho_grid"], grid_shape)
    assert np.abs(ir_g - full_g).max() / np.abs(full_g).max() < 1e-5
    # 对称化后的密度在 G 空间严格群不变（全网格密度只是"接近"）
    symmetric = calc_symmetrized_rho_g(
        ir_g, si_ops(), full["pws"]["integer_triples"], grid_shape
    )
    assert np.abs(symmetric - ir_g).max() < 1e-12 * np.abs(ir_g).max()


def test_even_mesh_force_symmetry_recovered():
    """**验收**：2×2×2 偶数网格理想位残力 6e-2 eV/Å → ir+对称化路径归零。"""
    full = run(
        si_input([2, 2, 2]),
        tol_drho=1e-11,
        tol_energy=1e-12,
        max_iter=300,
        use_symmetry=False,
    )
    folded = run(
        si_input([2, 2, 2]),
        tol_drho=1e-11,
        tol_energy=1e-12,
        max_iter=300,
        use_symmetry=True,
    )
    assert full["kpoints"]["nk"] == 8 and folded["kpoints"]["nk"] == 2
    assert folded["converged"] is True

    full_force = np.abs(full["forces"]).max() * HA_BOHR_TO_EV_ANGSTROM
    folded_force = np.abs(folded["forces"]).max() * HA_BOHR_TO_EV_ANGSTROM
    assert full_force > 5e-2, "全网格偶数网格的对称破缺残力（wave-2/15 记录 6.2e-2）"
    assert folded_force < 1e-9, "ir+对称化路径的理想位力必须是 0（投影）"
    assert np.abs(folded["forces"].sum(axis=0)).max() < 1e-12

    # 两种网格的 ir 路径都是同一个自洽解量级（2×2×2 的 BZ 取样粗，能量差 ~1e-3 Ha 属预期）
    assert abs(folded["energy"] - full["energy"]) < 5e-3


@pytest.mark.bitwise
def test_full_grid_path_unchanged():
    """Γ-only 逐位基线：默认（``use_symmetry=True``）重钉 + 显式全网格对照腿。

    wave-26 S1 把 ``use_symmetry`` 默认翻转为 True：默认 Γ-only 也会做每步密度对称化与收敛后
    力投影，轨迹改变（S0 实测 ΔE≈2.6e-8 Ha、力被投影严格为 0），故默认路径的 ``repr`` 能量与
    ir-k 键集（9 键）在 S1 重钉；同时保留显式 ``use_symmetry=False`` 的全网格基线（旧 repr 值
    与 5 键集）作为对照腿，证明无对称化被偷偷施加在显式关的路径上。

    与 ``tests/python/test_kpoints.py`` / ``test_scf`` 用**同一组**收敛参数，故 ``repr`` 相等
    是真·逐位比对，不是容差内的近似。本条**显式钉 ``eigensolver=DENSE``**：``repr`` 相等是
    稠密（确定性 ``eigh``，全谱 ``ng``）路径的逐位回归（生产默认矩阵自由由
    ``test_run_matrixfree.py`` 的 matches_dense golden 负责）。
    """
    default = run(
        si_input([1, 1, 1]),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        eigensolver=EigensolverStrategy.DENSE,
    )
    assert repr(default["energy"]) == repr(SI_GAMMA_ENERGY_SIGMA0)
    assert set(default["kpoints"]) == {
        "kmesh", "nk", "nk_full", "k_fractional", "k_cart", "weights",
        "orbit_sizes", "mapping", "n_ops_used",
    }
    assert default["kpoints"]["nk"] == 1 and default["kpoints"]["nk_full"] == 1
    # Γ-only 默认对称路径收敛后力投影到不变子空间 ⇒ ideal 位严格 0。
    assert np.abs(default["forces"]).max() * HA_BOHR_TO_EV_ANGSTROM < 1e-9

    full_grid = run(
        si_input([1, 1, 1]),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        eigensolver=EigensolverStrategy.DENSE,
        use_symmetry=False,
    )
    assert repr(full_grid["energy"]) == repr(SI_GAMMA_ENERGY_SIGMA0_FULL_GRID)
    assert set(full_grid["kpoints"]) == {"kmesh", "nk", "k_fractional", "k_cart", "weights"}
    assert np.abs(full_grid["forces"]).max() * HA_BOHR_TO_EV_ANGSTROM < 1e-3
