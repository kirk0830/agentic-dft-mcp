"""cupy pwproj 纯核自测（任务卡 25e-2a）：j_l / 实球谐 / SBT / P 整体对 numpy 参考交叉验证。

被测：``python/adm/scf/pwproj_gpu.py``（device 侧算 KB 投影矩阵 P 的 cupy 纯核）。

无 cupy 或设备不可用时整个模块 skip（abk-py 无 cupy，常规套件里全部跳过）。GPU 可用性门
沿顶层 GPU 核文件既有口径（``tests/python/test_gpu_hpsi.py``：``importorskip('cupy')`` +
``planewave_gpu.gpu_available()``，后者已含设备探询与 cuFFT 实测）；纯核不依赖 ``adm._core``。

正确性判据（任务卡硬门，容差级）：逐点 ``max|Δ| ≤ 1e-12`` 对齐 numpy 参考
（``adm.scf.bessel`` / ``adm.scf.spherical_harmonic`` / ``adm.scf.pwproj``）；
**禁跨实现逐位断言**（ADR-0030 增补 A1 契约 7：归约序不同）。覆盖多物种 / 多原子 /
ζ>1 / l≥2 / ``G+k=0`` / 两分支域 / KB 列序 gather（消费 mapping indices）/ chunk 契约。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import bessel, pwproj, spherical_harmonic  # noqa: E402
from adm.scf import planewave_gpu as pwg  # noqa: E402
from adm.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.session._atomic_radial_mapping import AtomicRadialFlattenedMapping  # noqa: E402

cupy = pytest.importorskip("cupy")

from adm.scf import pwproj_gpu as pg  # noqa: E402

pytestmark = pytest.mark.skipif(
    not pwg.gpu_available(), reason="cupy 设备不可用（无 GPU、驱动或版本不匹配）"
)

DATA_DIR = REPO_ROOT / "tests" / "data"
SI_PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
H_PP_PATH = DATA_DIR / "H.LDA.UPF"
SI_LATTICE_ANGSTROM = 5.43
SI_CUTOFF_HARTREE = 8.0
H_CELL_ANGSTROM = 6.0
H_CUTOFF_HARTREE = 12.0
#: 硬门（任务卡）：对 numpy 参考逐点 max|Δ| ≤ 1e-12（实测 ~1e-14，容差级非逐位）。
TOL = 1e-12


def _diamond_cell(length_angstrom):
    """金刚石 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def _channels_from_pp(pseudopotential):
    """从 read_upf 输出构造通道（按 (l,ζ) 排序；ζ 为同 l 内从 0 起的编号）。"""
    zeta_counter = {}
    channels = []
    for beta in sorted(
        pseudopotential["nonlocal"]["beta"],
        key=lambda item: (int(item["angular_momentum"]), int(item["index"])),
    ):
        angular_momentum = int(beta["angular_momentum"])
        zeta_index = zeta_counter.get(angular_momentum, 0)
        zeta_counter[angular_momentum] = zeta_index + 1
        channels.append({
            "radial": np.asarray(beta["radial"], dtype=np.float64),
            "angular_momentum": angular_momentum,
            "zeta_index": zeta_index,
        })
    return channels


def _synthetic_channels(mesh_r):
    """合成通道族：l=0..4，其中 l=0,2 各带 ζ=0,1（覆盖 ζ>1 与 l≥2）。"""
    channels = []
    for angular_momentum in range(0, 5):
        for zeta_index in range(2 if angular_momentum in (0, 2) else 1):
            radial = mesh_r ** (angular_momentum + 1) * np.exp(
                -(1.0 + 0.3 * zeta_index) * mesh_r**2
            )
            channels.append({
                "radial": radial,
                "angular_momentum": angular_momentum,
                "zeta_index": zeta_index,
            })
    return channels


def _max_delta(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


# --------------------------------------------------------------------------- j_l


def _bessel_probe_x(angular_momentum):
    """j_l 探针：x=0/小量 + 两分支域（l≥2：x<l 与 x≥l）的密网格。

    ``l=1`` 的 numpy 显式式本身在 ``x≈1e-8..3e-2`` 有既已存在的相消窄带（逐位锁定不可改，
    见 ``tests/python/test_scf/test_bessel_general.py`` 模块注记），该窄带内两份 libm 的
    1–2 ulp 差异会被 ``1/x`` 中间项放大到 ~1e-12 绝对量级；故 l=0,1 的紧对拍网格避开窄带，
    仍覆盖近零分支（``|x|<1e-8``）与常规分支两侧。
    """
    if angular_momentum < 2:
        return np.unique(
            np.concatenate([
                np.array([0.0, 1e-12, 1e-9, 1e-8 * (1.0 - 1e-12)]),
                np.array([0.05, 0.1, 0.5, 1.0, 5.0, 20.0, 25.0]),
                np.linspace(0.05, 1.0, 401),
                np.linspace(1.0, 25.0, 801),
            ])
        )
    split = float(angular_momentum)
    return np.unique(
        np.concatenate([
            np.array([0.0, 1e-12, 1e-9, 1e-8, 1e-7, 1e-4, 1e-2]),
            np.linspace(0.0, split, 401),
            np.linspace(split, split * 4.0 + 8.0, 801),
            np.array([split * (1.0 - 1e-12), split, split * (1.0 + 1e-12), 10.0, 25.0]),
        ])
    )


@pytest.mark.parametrize("angular_momentum", [0, 1, 2, 3, 4])
def test_spherical_bessel_matches_numpy_reference(angular_momentum):
    """j_l（l∈{0..4}，两分支域 + x=0 解析极限）逐点 max|Δ| ≤ 1e-12。"""
    x = _bessel_probe_x(angular_momentum)
    expected = bessel.calc_spherical_bessel(angular_momentum, x)
    actual = pg.calc_spherical_bessel(angular_momentum, cupy.asarray(x))
    assert isinstance(actual, cupy.ndarray)
    assert actual.dtype == cupy.float64 and actual.shape == expected.shape
    values = cupy.asnumpy(actual)
    assert np.all(np.isfinite(values))
    assert _max_delta(values, expected) <= TOL
    assert values[0] == (1.0 if angular_momentum == 0 else 0.0)


@pytest.mark.parametrize("angular_momentum", [5, 8, 12])
def test_spherical_bessel_general_l_matches_numpy_reference(angular_momentum):
    """l>4 通用性：两分支域（x<l 级数 / x≥l 递推）逐点 max|Δ| ≤ 1e-12。"""
    x = np.concatenate([
        np.linspace(0.0, float(angular_momentum), 501),
        np.linspace(float(angular_momentum), float(angular_momentum) * 3.0 + 5.0, 501),
    ])
    expected = bessel.calc_spherical_bessel(angular_momentum, x)
    actual = cupy.asnumpy(pg.calc_spherical_bessel(angular_momentum, cupy.asarray(x)))
    assert _max_delta(actual, expected) <= TOL


def test_spherical_bessel_rejects_negative_order():
    with pytest.raises(ValueError):
        pg.calc_spherical_bessel(-1, cupy.asarray([1.0]))


# --------------------------------------------------------------------------- 实球谐


def _unit_directions():
    """单位方向探针：零向量 + 轴对齐/对角 + 随机方向（含极轴 z=±1 边界）。"""
    rng = np.random.default_rng(20261216)
    random = rng.normal(size=(64, 3))
    random /= np.linalg.norm(random, axis=1)[:, None]
    special = np.array(
        [[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [1, 0, 1], [1, 1, 1]], dtype=np.float64
    )
    special /= np.linalg.norm(special, axis=1)[:, None]
    return np.vstack([np.zeros((1, 3)), special, random])


@pytest.mark.parametrize("angular_momentum", [0, 1, 2, 3, 4])
def test_real_spherical_harmonic_matches_numpy_reference(angular_momentum):
    """一般 l 全 m：对 numpy 参考逐点 max|Δ| ≤ 1e-12；零向量 l≥1 置零、l=0 常数。"""
    directions = _unit_directions()
    device_directions = cupy.asarray(directions)
    for magnetic in range(-angular_momentum, angular_momentum + 1):
        expected = spherical_harmonic.calc_real_spherical_harmonic(
            angular_momentum, magnetic, directions
        )
        actual = pg.calc_real_spherical_harmonic(angular_momentum, magnetic, device_directions)
        assert isinstance(actual, cupy.ndarray) and actual.shape == expected.shape
        values = cupy.asnumpy(actual)
        assert _max_delta(values, expected) <= TOL
        if angular_momentum >= 1:
            assert values[0] == 0.0
        else:
            assert values[0] == pytest.approx(1.0 / np.sqrt(4.0 * np.pi))


# --------------------------------------------------------------------------- SBT


@pytest.mark.parametrize("angular_momentum", [0, 1, 2, 3, 4])
def test_radial_bessel_transform_matches_numpy_reference(angular_momentum):
    """离散 SBT（小 chunk 强制多块）对 numpy 参考 max|Δ| ≤ 1e-12，含 q=0。"""
    mesh_r = np.arange(0.05, 6.0, 0.02)
    integrand = np.exp(-mesh_r**2) * mesh_r**2
    g_norm = np.concatenate([[0.0], np.linspace(0.05, 18.0, 300)])
    expected = bessel.calc_radial_bessel_transform(
        integrand, mesh_r, angular_momentum, g_norm, chunk=64
    )
    actual = pg.calc_radial_bessel_transform(
        integrand, mesh_r, angular_momentum, g_norm, chunk=64
    )
    assert isinstance(actual, cupy.ndarray) and actual.shape == expected.shape
    assert _max_delta(cupy.asnumpy(actual), expected) <= TOL


def test_sbt_chunks_without_materializing_dense_table(monkeypatch):
    """chunk 契约：j_l 中间表行数 ≤ chunk（禁物化 (ng, nmesh) 稠密 j_l 表）。"""
    mesh_r = np.arange(0.05, 6.0, 0.05)
    integrand = np.exp(-mesh_r**2) * mesh_r
    g_norm = np.linspace(0.0, 12.0, 5000)  # > SBT_CHUNK = 2048
    shapes = []
    original = pg.calc_spherical_bessel

    def spy(angular_momentum, x):
        shapes.append(tuple(x.shape))
        return original(angular_momentum, x)

    monkeypatch.setattr(pg, "calc_spherical_bessel", spy)
    actual = cupy.asnumpy(pg.calc_radial_bessel_transform(integrand, mesh_r, 2, g_norm))
    assert pg.SBT_CHUNK == 2048
    assert len(shapes) == (g_norm.shape[0] + pg.SBT_CHUNK - 1) // pg.SBT_CHUNK == 3
    assert max(shape[0] for shape in shapes) == pg.SBT_CHUNK  # 中间表 chunk 量级，非 (ng,nmesh)
    assert all(shape[1] == mesh_r.shape[0] for shape in shapes)
    expected = bessel.calc_radial_bessel_transform(integrand, mesh_r, 2, g_norm)
    assert _max_delta(actual, expected) <= TOL


# --------------------------------------------------------------------------- P 整体


def _si_case():
    pseudopotential = read_upf(SI_PP_PATH)
    cell = _diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    planewaves = enumerate_planewaves(cell, SI_CUTOFF_HARTREE)
    gk_cart = planewaves["g_cart"][planewaves["sphere_index"]]
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    return pseudopotential, positions, gk_cart


def _h_case():
    pseudopotential = read_upf(H_PP_PATH)
    cell = np.eye(3) * H_CELL_ANGSTROM * BOHR_PER_ANGSTROM
    planewaves = enumerate_planewaves(cell, H_CUTOFF_HARTREE)
    gk_cart = planewaves["g_cart"][planewaves["sphere_index"]]
    positions = np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.5]]) @ cell
    return pseudopotential, positions, gk_cart


@pytest.mark.parametrize("case", ["si", "h"], ids=["si", "h"])
def test_projection_matches_numpy_reference(case):
    """Si（l≤1, 2 原子）与 H（ζ>1：两个 s 通道）：P 整体 max|Δ| ≤ 1e-12，返回设备数组。"""
    pseudopotential, positions, gk_cart = _si_case() if case == "si" else _h_case()
    mesh = pseudopotential["mesh"]
    channels = _channels_from_pp(pseudopotential)
    expected = pwproj.calc_pwproj(channels, positions, gk_cart, mesh["r"], mesh["rab"])
    device_gk = cupy.asarray(gk_cart)
    actual = pg.calc_pwproj(channels, positions, device_gk, mesh["r"], mesh["rab"])
    assert isinstance(actual, cupy.ndarray)
    assert actual.dtype == cupy.complex128
    assert actual.shape == expected.shape
    assert actual.device == device_gk.device  # 输出留在设备侧（零 G 规模回传）
    assert _max_delta(cupy.asnumpy(actual), expected) <= TOL


def test_projection_general_l_zeta_atom_cases():
    """合成通用 l（l=0..4）+ ζ>1 + 3 原子 + G+k=0：P 整体 max|Δ| ≤ 1e-12。"""
    mesh_r = np.arange(0.05, 6.0, 0.01)
    mesh_rab = np.full_like(mesh_r, 0.01)
    rng = np.random.default_rng(20261216)
    positions = rng.normal(scale=1.5, size=(3, 3))
    gk_cart = np.vstack([np.zeros((1, 3)), rng.normal(scale=1.5, size=(120, 3))])
    channels = _synthetic_channels(mesh_r)
    expected = pwproj.calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab)
    actual = pg.calc_pwproj(
        channels, positions, cupy.asarray(gk_cart), cupy.asarray(mesh_r), cupy.asarray(mesh_rab)
    )
    values = cupy.asnumpy(actual)
    assert actual.dtype == cupy.complex128
    assert values.shape == expected.shape
    assert _max_delta(values, expected) <= TOL
    # G+k=0 行：列序 (l,ζ)→m→atom，l=0 有 2 个 ζ × 1 个 m × 3 原子 = 6 列（前 6 列）；
    # l=0 有限非零，其余 l≥1 列精确 0。
    assert np.all(np.isfinite(values[0]))
    assert np.all(values[0, :6] != 0.0)
    assert np.all(values[0, 6:] == 0.0)
    # 原子位置以设备数组传入时同样零拷贝语义（同值）
    cached = pg.calc_pwproj(
        channels, cupy.asarray(positions), cupy.asarray(gk_cart), mesh_r, mesh_rab
    )
    assert _max_delta(cupy.asnumpy(cached), expected) <= TOL


def test_column_gather_consumes_mapping_indices():
    """KB 列序：输出列 j = pwproj 列 mapping.pwproj_column_indices()[j]（禁第二套排序）。"""
    mesh_r = np.arange(0.05, 6.0, 0.02)
    mesh_rab = np.full_like(mesh_r, 0.02)
    rng = np.random.default_rng(20261217)
    positions = rng.normal(size=(2, 3))
    gk_cart = rng.normal(size=(40, 3))
    channels = [
        {"radial": mesh_r * np.exp(-mesh_r**2), "angular_momentum": 0, "zeta_index": 0},
        {"radial": mesh_r * np.exp(-1.3 * mesh_r**2), "angular_momentum": 0, "zeta_index": 1},
        {"radial": mesh_r**2 * np.exp(-mesh_r**2), "angular_momentum": 1, "zeta_index": 0},
    ]
    mapping = AtomicRadialFlattenedMapping([2], [[0, 1]], [{0: 2, 1: 1}])
    indices = mapping.pwproj_column_indices()
    expected_pwproj = pwproj.calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab)
    expected_kb = expected_pwproj[:, indices]
    assert expected_kb.shape[1] == mapping.rank
    actual = pg.calc_pwproj(
        channels, positions, gk_cart, mesh_r, mesh_rab, column_indices=indices
    )
    assert actual.shape == (gk_cart.shape[0], mapping.rank)
    assert _max_delta(cupy.asnumpy(actual), expected_kb) <= TOL


def test_multispecies_blocks_gather_matches_oracle():
    """多物种：每物种块含全部原子（mapping 的 stride 语义），hstack 后列 gather 对齐 oracle。

    物种 0 = 1 原子（l=[0,1], nrdl {0:1,1:1}）、物种 1 = 2 原子（l=[0,1], nrdl {0:2,1:1}）。
    """
    mesh_r = np.arange(0.05, 6.0, 0.02)
    mesh_rab = np.full_like(mesh_r, 0.02)
    rng = np.random.default_rng(20261218)
    positions = rng.normal(size=(3, 3))
    gk_cart = rng.normal(size=(30, 3))
    mapping = AtomicRadialFlattenedMapping(
        [1, 2], [[0, 1], [0, 1]], [{0: 1, 1: 1}, {0: 2, 1: 1}]
    )
    indices = mapping.pwproj_column_indices()
    species_channels = [
        [
            {"radial": mesh_r * np.exp(-mesh_r**2), "angular_momentum": 0, "zeta_index": 0},
            {"radial": mesh_r**2 * np.exp(-mesh_r**2), "angular_momentum": 1, "zeta_index": 0},
        ],
        [
            {"radial": mesh_r * np.exp(-0.8 * mesh_r**2), "angular_momentum": 0, "zeta_index": 0},
            {"radial": mesh_r * np.exp(-1.6 * mesh_r**2), "angular_momentum": 0, "zeta_index": 1},
            {"radial": mesh_r**2 * np.exp(-0.8 * mesh_r**2), "angular_momentum": 1, "zeta_index": 0},
        ],
    ]
    blocks_expected = [
        pwproj.calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab)
        for channels in species_channels
    ]
    expected_kb = np.hstack(blocks_expected)[:, indices]
    assert np.hstack(blocks_expected).shape[1] == mapping.pwproj_column_total
    device_gk = cupy.asarray(gk_cart)
    device_blocks = [
        pg.calc_pwproj(channels, positions, device_gk, mesh_r, mesh_rab)
        for channels in species_channels
    ]
    actual_kb = cupy.hstack(device_blocks)[:, cupy.asarray(indices)]
    assert actual_kb.shape == (gk_cart.shape[0], mapping.rank)
    assert _max_delta(cupy.asnumpy(actual_kb), expected_kb) <= TOL


# --------------------------------------------------------------------------- 契约/校验


def test_column_indices_and_shape_validation():
    """非法列序（越界/非一维）与非法输入形状显式 ValueError（禁静默）。"""
    mesh_r = np.arange(0.05, 6.0, 0.5)
    mesh_rab = np.full_like(mesh_r, 0.5)
    channels = [{"radial": mesh_r * np.exp(-mesh_r**2), "angular_momentum": 0, "zeta_index": 0}]
    positions = np.zeros((1, 3))
    gk_cart = np.array([[0.5, 0.2, 0.3]])
    with pytest.raises(ValueError):
        pg.calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab,
                       column_indices=np.array([0, 99]))
    with pytest.raises(ValueError):
        pg.calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab,
                       column_indices=np.array([[0]]))
    with pytest.raises(ValueError):
        pg.calc_pwproj(channels, positions, np.zeros((2, 2)), mesh_r, mesh_rab)
    with pytest.raises(ValueError):
        pg.calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab[:-1])


def test_projection_matches_cpp_kernel_when_extension_built():
    """可选非硬门：C++ 驻留核（pybind）对 cupy 核容差对照（扩展未构建则 skip）。"""
    core = pytest.importorskip("adm._core")
    pseudopotential, positions, gk_cart = _si_case()
    mesh = pseudopotential["mesh"]
    channels = _channels_from_pp(pseudopotential)
    cpp_values = core.binding.calc_pwproj(
        np.stack([np.asarray(item["radial"], dtype=np.float64) for item in channels]),
        np.array([int(item["angular_momentum"]) for item in channels], dtype=np.int32),
        np.array([int(item["zeta_index"]) for item in channels], dtype=np.int32),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(gk_cart, dtype=np.float64),
        np.ascontiguousarray(mesh["r"], dtype=np.float64),
        np.ascontiguousarray(mesh["rab"], dtype=np.float64),
    )
    actual = cupy.asnumpy(
        pg.calc_pwproj(channels, positions, cupy.asarray(gk_cart), mesh["r"], mesh["rab"])
    )
    assert actual.shape == cpp_values.shape
    assert _max_delta(actual, cpp_values) <= TOL
