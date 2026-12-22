"""解析应力自旋（nspin=2 共线）/ GGA（PBE）参考层自测（wave-7/18e）。

**被测**

1. ``python/adm/scf/stress_xc_spin.py``：三个 numpy 参考核
   （``calc_stress_gga_flux`` / ``calc_stress_xc_spin`` / ``calc_stress_flux_spin``，镜像
   ``include/adm/scf/stress.h:152-262`` 的 C++ 契约）、通量场构造
   :func:`adm.scf.stress_xc_spin.gga_flux_field`（``A = 2·vsigma·∇ρ`` 的自旋交叉通道版）与
   组装入口 ``calc_stress_xc_terms``（对角 + 通量，GGA 时相加）。
2. ``python/adm/scf/stress_run_scf.py``：参考 SCF 侧取数（``run_scf`` + ``calc_rho`` 注入点捕获
   最后一轮球内波函数）与 ``stress_state_from_result`` 的 state 组装。
3. ``python/adm/validation/_stress_finite_difference.py`` 的自旋/GGA 闭环（范围守卫已按本卡拆除）。

**期望值来源（独立于被测实现，不是自证）**

- ``tests/data/stress_gga/``（nspin=1）与 ``tests/data/stress_gga_spin/``（nspin=2）：C++ 侧已验收的
  golden，每文件含 ``analytic_diagonal`` / ``analytic_flux`` / ``analytic_total``（与解析式**同源**的
  numpy 独立转写）与 ``fd_xc``（固定参考 G 集合的中心差分）。断言「本实现 ≈ analytic_*」到 ``1e-12``
  **且**「analytic_* ≈ fd_xc」到 ``1e-6``——前者说明复现了代数，后者说明该代数确实是能量导数。
  另含 ``rho/rho_up/down``、``vxc``、``vsigma_uu/ud/dd``、``gradient_*``、``flux_*`` 场，故
  **逐场**钉死 ``gga_flux_field``（实测与 golden 逐位相同）与组装路径（密度 → ③ 项 = golden 总装）。
- **错值变体（TrapPinning）**：同文件的 ``fd_xc`` 作仲裁——漏通量 / 翻符号 / 错因子 2 / 交叉通道
  漏项或错因子 / U8（对角用 ``vrho`` 而非完整 ``v_xc``）都必须与 FD 差出 ``1e-6`` 以上。
- **ζ=0 退化**：``spin_zeta0_*.txt`` 另存 nspin=1 侧数组（``rho_total`` / ``vxc_total`` /
  ``gradient_total_*`` / ``flux_total_*`` / ``exc_energy_total``），供未改动的 nspin=1 核交叉钉死。
- **全 SCF 闭环**：``validate_stress_fd`` 的四个构型（自旋 LDA / GGA nspin=1 / GGA nspin=2 /
  多物种 GGA），容差 **1e-3 Hartree/Bohr³**（硬截断 G 球重枚举的壳层跳变，ADR-0042 D7），不放宽。

**为什么 GGA 闭环用 20 Ha**：1e-3 是 8 Ha 下壳层跳变的量级；20 Ha 下实测偏差降到 ``1e-7`` 档，
于是闭环能分辨 PBE 通量项（对角 ~``1e-4``）——测试里显式断言「去掉通量后偏差放大两个量级以上」。

**范围**：``nspin ∈ {1, 2}`` / ``xc ∈ {lda_pz, pbe}`` / NCPP / 任意物种数。多物种 × GGA 用同一份
PBE 赝势（``tests/data`` 只有 ``Si_ONCV_PBE-1.0.upf`` 一份 PBE 文件）拆成两物种表示：逐物种循环与
GGA 项正交（直积），故拆开后 ④⑤⑦ 三相与总装必须逐位不变。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga.py
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga.py -m slow
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import libxc  # noqa: E402
from adm.scf.stress_analytic import (  # noqa: E402
    TERM_NAMES,
    calc_stress_analytic,
    calc_stress_xc_analytic,
    stress_state_from_reference,
    voigt,
)
from adm.scf.stress_multispecies import species_tables_list  # noqa: E402
from adm.scf.stress_run_scf import reference_scf_with_wfc  # noqa: E402
from adm.scf.stress_xc_spin import (  # noqa: E402
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_diagonal,
    calc_stress_xc_spin,
    calc_stress_xc_terms,
    gga_flux_field,
)
from adm.validation import validate_stress_fd  # noqa: E402

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：libxc 端到端用例跳过
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.9）")

DATA_DIR = REPO_ROOT / "tests" / "data"
GGA_DIR = DATA_DIR / "stress_gga"
SPIN_DIR = DATA_DIR / "stress_gga_spin"
LDA_H_PP = DATA_DIR / "H.LDA.UPF"
LDA_SI_PP = DATA_DIR / "Si.pz-n-nc.UPF"
PBE_SI_PP = DATA_DIR / "Si_ONCV_PBE-1.0.upf"

#: 本实现 vs golden ``analytic_*`` 的判据：``GOLDEN_TOL + GOLDEN_RTOL·max|golden|``（house norm，
#: ADR-0050 A1.1①/③；C++ 侧 ``stress_total_test.cpp:870-873`` 的 ``TOL·scale`` 同一形态）。
#:
#: 为什么不是纯绝对（libxc 轨必跑本文件，审计 §4 标「最高敏感」）：``analytic_*`` 是对**同一批场**
#: （``rho``/``vxc``/``vsigma``/``gradient``/``flux``）的代数转写，本实现与 golden 的差本应只有
#: 机器噪声——但**两边的场来自不同 libxc 构建**（ADR-0051 D5：C++ 侧 conda 源码 5.2.3、Python 侧
#: 另一份）时，``vsigma`` 的相对差会按 ``A = 2·vsigma·∇ρ`` 传进通量项，而通量项本身是 O(1e-4) 的
#: 小量（对消后），绝对 1e-12 界对小量等价于相对 1e-8 —— 与「同一 libxc.so」的旧前提绑定。
#:
#: 定档（本机 abk-py + adm-deps libxc 5.2.3 实测，见 CHANGELOG wave-12/23k-b）：71 个比对点的
#: 最坏偏差 ``1.4e-19``（绝对）/ ``1.8e-15``（相对 ``max|golden|``），45/71 点逐位相同；``max|golden|``
#: 到 ``9.8e-1``。取 ``GOLDEN_RTOL = 1e-10`` ⇒ 对角/总装量级（``O(1e-1)``）的界 ``2.6e-11``，对本机
#: 最坏相对偏差有 **1.8e4×** 裕度，也为跨 libxc 构建的 ``vsigma`` 差留出 4 个量级；``GOLDEN_TOL`` 保留
#: ``1e-12`` 作**小量/对称禁戒分量**（``analytic_flux`` 的 O(1e-5–1e-3)、off-diagonal 近零）的绝对底。
GOLDEN_TOL = 1e-12
GOLDEN_RTOL = 1e-10
GOLDEN_FD_TOL = 1e-6  # golden analytic_* vs golden fd_*（固定 G 集合、h = 1e-5）
TRAP_TOL = 1e-6  # 错约定与 FD 的最小可区分差（实测 1e-5~1e-3 量级）
LOOP_TOL = 1e-3  # 解析 vs 重枚举 G 球的 FD（硬截断壳层跳变；ADR-0042 D7 放宽裁决）

#: golden 的 FFT 网格：立方胞 ``a = 2π`` Bohr、``6×6×6``（README 口径，展平即 C++ 的 slab 序）。
GOLDEN_CELL = 2.0 * np.pi * np.eye(3)
GRID_SHAPE = (6, 6, 6)
CHANNELS = ("up", "down")
#: 扁平单物种表键（拆成 ``species`` 表示时必须移出，禁混写）。
FLAT_TABLES = (
    "grid_radius", "grid_weights", "local_radial", "valence_charge",
    "beta_radial", "angular_momenta", "projector_coupling", "core_radial",
)

SI_LATTICE_ANGSTROM = 5.43
GGA_CUTOFF_HARTREE = 20.0
GGA_SCF = {
    "max_iter": 400, "tol_drho": 1e-10, "tol_energy": 1e-10,
    "use_nlcc": False, "use_symmetry": False,
}
SPIN_LDA_SCF = {
    "max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11,
    "smearing_sigma": 0.02, "use_nlcc": False, "use_symmetry": False,
}
STRAIN_STEP = 1e-3
ALL_COMPONENTS = (0, 1, 2, 3, 4, 5)


# ------------------------------------------------------------------- golden 文件解析
def _read(path):
    """``key value...`` 行格式 → ``{key: [token, ...]}``（``%.17g`` 可精确回读）。"""
    raw = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            raw[parts[0]] = parts[1:]
    return raw


def _scalar(raw, key):
    return float(raw[key][0])


def _array(raw, key, expected):
    """按期望长度解码；自动吃掉可选的显式计数前缀（``key <count> v1 v2 ...``）。"""
    values = [float(token) for token in raw[key]]
    if len(values) == expected + 1 and int(values[0]) == expected:
        values = values[1:]
    assert len(values) == expected, f"{key}: {len(values)} != {expected}"
    return np.array(values, dtype=np.float64)


def _cartesian(raw, prefixes, npt):
    """``(npt, 3)`` 场（``prefixes`` 是三个笛卡尔分量的键名）。"""
    return np.stack([_array(raw, f"{prefix}_{axis}", npt) for prefix, axis in
                     zip(prefixes, "xyz")], axis=-1)


def _gga_case(path):
    """``tests/data/stress_gga/*.txt`` → nspin=1 场与标量。"""
    raw = _read(path)
    npt = int(_scalar(raw, "npt"))
    return {
        "raw": raw,
        "npt": npt,
        "volume": _scalar(raw, "volume"),
        "rho": _array(raw, "rho_slab", npt),
        "vxc": _array(raw, "vxc_slab", npt),
        "vrho": _array(raw, "vrho_slab", npt),
        "gradient": _cartesian(raw, ("gradient",) * 3, npt),
        "flux": _cartesian(raw, ("flux",) * 3, npt),
        "exc_energy": _scalar(raw, "exc_energy"),
    }


def _spin_case(path):
    """``tests/data/stress_gga_spin/*.txt`` → nspin=2 场（通道末/中轴）与标量。"""
    raw = _read(path)
    npt = int(_scalar(raw, "npt"))
    return {
        "raw": raw,
        "npt": npt,
        "volume": _scalar(raw, "volume"),
        "density": np.stack([_array(raw, f"rho_{s}", npt) for s in CHANNELS], axis=-1),
        "potential": np.stack([_array(raw, f"vxc_{s}", npt) for s in CHANNELS], axis=-1),
        "vrho": np.stack([_array(raw, f"vrho_{s}", npt) for s in CHANNELS], axis=-1),
        "vsigma": np.stack([_array(raw, f"vsigma_{sig}", npt) for sig in ("uu", "ud", "dd")],
                           axis=-1),
        "gradient": np.stack([_cartesian(raw, (f"gradient_{s}",) * 3, npt)
                              for s in CHANNELS], axis=1),
        "flux": np.stack([_cartesian(raw, (f"flux_{s}",) * 3, npt) for s in CHANNELS], axis=1),
        "exc_energy": _scalar(raw, "exc_energy"),
    }


def _golden_grid():
    """golden 的 ``6×6×6`` FFT 网格倒格矢（频率序，与 :func:`adm.scf.planewave.fft_grid_to_g` 自洽）。"""
    axes = [np.rint(np.fft.fftfreq(count) * count).astype(int) for count in GRID_SHAPE]
    triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return triples @ (2.0 * np.pi * np.linalg.inv(GOLDEN_CELL).T)


def _golden_bound(golden) -> float:
    """``GOLDEN_TOL + GOLDEN_RTOL·max|golden|``（house norm；定档见常量注释）。"""
    values = np.asarray(golden, dtype=np.float64)
    return GOLDEN_TOL + GOLDEN_RTOL * float(np.max(np.abs(values)))


def _penalty(label, mine, golden, fd=None):
    """``mine ≈ golden`` 断言 + golden 自身的 ``fd`` 交叉验证；返回实测偏差。"""
    difference = float(np.max(np.abs(np.asarray(mine) - np.asarray(golden))))
    bound = _golden_bound(golden)
    assert difference < bound, f"{label}: |mine-golden| = {difference:.3e} >= {bound:.3e}"
    if fd is not None:
        verify = float(np.max(np.abs(np.asarray(golden) - np.asarray(fd))))
        assert verify < GOLDEN_FD_TOL, (
            f"{label}: golden analytic vs fd = {verify:.3e} —— 数据坏了，先修数据再谈实现")
    return difference


def _gga_diagonal(case, potential=None):
    """对角项（``potential`` 可故意给成 ``vrho`` ⇒ U8 错值变体）。"""
    potential = case["vxc"] if potential is None else potential
    integral = case["volume"] / case["npt"] * float(np.sum(potential * case["rho"]))
    return calc_stress_xc_diagonal(case["exc_energy"], integral, case["volume"])


def _spin_diagonal(case, potential=None):
    potential = case["potential"] if potential is None else potential
    return calc_stress_xc_spin(
        case["exc_energy"], potential, case["density"], case["volume"], case["npt"])


def _flux_from_vsigma(vsigma, gradient, cross=1.0):
    """按 ``vsigma`` 重建通量场：``A_up = 2σ_uu∇ρ_up + cross·σ_ud∇ρ_down``（交叉通道无因子 2）。"""
    up_gradient, down_gradient = gradient[:, 0], gradient[:, 1]
    uu, ud, dd = vsigma[..., 0], vsigma[..., 1], vsigma[..., 2]
    up = 2.0 * uu[:, None] * up_gradient + cross * ud[:, None] * down_gradient
    down = cross * ud[:, None] * up_gradient + 2.0 * dd[:, None] * down_gradient
    return np.stack([up, down], axis=1)


GGA_CASES = sorted(GGA_DIR.glob("*.txt"))
SPIN_CASES = sorted(SPIN_DIR.glob("*.txt"))
ZETA0_CASES = sorted(SPIN_DIR.glob("spin_zeta0_*.txt"))


# ------------------------------------------------------- nspin=1 GGA 三核对 golden 与 FD
@pytest.mark.parametrize("path", GGA_CASES, ids=lambda path: path.stem)
def test_gga_kernels_match_golden_and_finite_difference(path):
    """``A = 2·vsigma·∇ρ`` 通量核与对角核：逐分量 ``1e-12`` 对 golden、``1e-6`` 对 FD。"""
    case = _gga_case(path)
    raw = case["raw"]
    diagonal = _gga_diagonal(case)
    flux = calc_stress_gga_flux(case["flux"], case["gradient"], case["npt"])
    _penalty("diagonal", voigt(diagonal), _array(raw, "analytic_diagonal", 6))
    _penalty("flux", voigt(flux), _array(raw, "analytic_flux", 6))
    total = voigt(diagonal + flux)
    _penalty("total", total, _array(raw, "analytic_total", 6), _array(raw, "fd_xc", 6))
    # 迹等式 Tr σ_xc = (3/Ω)∂E_xc/∂lnΩ（体变 FD 交叉，实测 ~7e-11）。
    assert abs(float(total[:3].sum()) - _scalar(raw, "trace_fd_xc")) < 1e-9


@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_kernels_match_golden_and_finite_difference(path):
    """自旋 per-channel 对角核与交叉通道通量核：逐分量 ``1e-12`` 对 golden、``1e-6`` 对 FD。"""
    case = _spin_case(path)
    raw = case["raw"]
    diagonal = _spin_diagonal(case)
    flux = calc_stress_flux_spin(case["flux"], case["gradient"], case["npt"])
    _penalty("diagonal", voigt(diagonal), _array(raw, "analytic_diagonal", 6))
    _penalty("flux", voigt(flux), _array(raw, "analytic_flux", 6))
    total = voigt(diagonal + flux)
    _penalty("total", total, _array(raw, "analytic_total", 6), _array(raw, "fd_xc", 6))
    assert abs(float(total[:3].sum()) - _scalar(raw, "trace_fd_xc")) < 1e-9


@pytest.mark.parametrize("path", ZETA0_CASES, ids=lambda path: path.stem)
def test_zeta0_spin_kernels_degenerate_to_the_scalar_kernels(path):
    """``ρ_up = ρ_down``：自旋两核与 nspin=1 两核在同一批数组上逐位退化（实测 ≤5e-20）。"""
    raw = _read(path)
    npt, volume = int(_scalar(raw, "npt")), _scalar(raw, "volume")
    total_density = _array(raw, "rho_total", npt)
    total_potential = _array(raw, "vxc_total", npt)
    energy = _scalar(raw, "exc_energy_total")
    integral = volume / npt * float(np.sum(total_potential * total_density))
    scalar_diagonal = calc_stress_xc_diagonal(energy, integral, volume)
    spin_diagonal = calc_stress_xc_spin(
        energy, total_potential[:, None], total_density[:, None], volume, npt)
    assert np.max(np.abs(spin_diagonal - scalar_diagonal)) < _golden_bound(scalar_diagonal)
    gradient = _cartesian(raw, ("gradient_total",) * 3, npt)
    flux = _cartesian(raw, ("flux_total",) * 3, npt)
    scalar_flux = calc_stress_gga_flux(flux, gradient, npt)
    spin_flux = calc_stress_flux_spin(flux[:, None], gradient[:, None], npt)
    assert np.max(np.abs(spin_flux - scalar_flux)) < _golden_bound(scalar_flux)
    _penalty("zeta0 flux", voigt(spin_flux), _array(raw, "analytic_flux", 6))


@pytest.mark.parametrize("path", [GGA_DIR / "pbe_uniform.txt", SPIN_DIR / "spin_uniform.txt"],
                         ids=("pbe_uniform", "spin_uniform"))
def test_uniform_density_has_zero_flux_so_gga_equals_lda(path):
    """``∇ρ = 0`` ⇒ 通量逐位 0 ⇒ GGA XC 应力逐位等于纯对角项（LDA 退化）。"""
    if path.parent == GGA_DIR:
        case, kernel = _gga_case(path), calc_stress_gga_flux
    else:
        case, kernel = _spin_case(path), calc_stress_flux_spin
    assert np.array_equal(case["flux"], np.zeros_like(case["flux"]))
    assert np.array_equal(kernel(case["flux"], case["gradient"], case["npt"]), np.zeros((3, 3)))


# ----------------------------------------------- 通量场构造（A = 2·vsigma·∇ρ）对 golden 逐场
@needs_libxc
@pytest.mark.parametrize("path", GGA_CASES + SPIN_CASES, ids=lambda path: path.stem)
def test_flux_field_reproduces_the_golden_gradient_and_flux(path):
    """``gga_flux_field`` 从密度独立重建 ``∇ρ`` 与 ``A``：与 golden 逐位相同（实测差 0.0）。

    这一条独立于三个核，钉死「对角系数 2·vsigma_aa / 交叉 vsigma_ud 无因子 2 / 总密度掩码」
    三件事——它们任一错都会让重建的 ``A`` 偏离 golden。
    """
    if path.parent == GGA_DIR:
        case = _gga_case(path)
        density = case["rho"][:, None]
        gradient, flux = case["gradient"][:, None], case["flux"][:, None]
    else:
        case = _spin_case(path)
        density, gradient, flux = case["density"], case["gradient"], case["flux"]
    computed_gradient, computed_flux = gga_flux_field(density, _golden_grid(), GRID_SHAPE)
    assert np.max(np.abs(computed_gradient - gradient)) < _golden_bound(gradient)
    assert np.max(np.abs(computed_flux - flux)) < _golden_bound(flux)


@needs_libxc
def test_vacuum_points_carry_no_flux_field():
    """总密度掩码：真空点（``ρ_up + ρ_down ≤ 1e-14``）的 ``A`` 逐位 0（vsigma ∝ ρ^{-4/3} 不得进通量）。"""
    case = _spin_case(SPIN_DIR / "spin_vacuum.txt")
    _gradient, flux = gga_flux_field(case["density"], _golden_grid(), GRID_SHAPE)
    vacuum = case["density"].sum(axis=-1) <= 1e-14
    assert int(vacuum.sum()) > 0
    assert np.all(flux[vacuum] == 0.0)


# ------------------------------------------------------------------- 错值变体（TrapPinning）
@pytest.mark.parametrize("name", ["pbe_isotropic", "pbe_anisotropic"])
def test_gga_flux_sign_factor_and_presence_are_pinned_by_fd(name):
    """漏通量 / 翻符号 / 错因子 2 都与 FD 差出 ``1e-6`` 以上（正确式 < ``1e-6``）。"""
    case = _gga_case(GGA_DIR / f"{name}.txt")
    finite_difference = _array(case["raw"], "fd_xc", 6)
    diagonal = voigt(_gga_diagonal(case))
    flux = voigt(calc_stress_gga_flux(case["flux"], case["gradient"], case["npt"]))
    assert np.max(np.abs(diagonal + flux - finite_difference)) < GOLDEN_FD_TOL
    variants = {
        "missing flux": diagonal,
        "flipped sign": diagonal - flux,
        "doubled flux": diagonal + 2.0 * flux,
    }
    for label, variant in variants.items():
        assert np.max(np.abs(variant - finite_difference)) > TRAP_TOL, label


@pytest.mark.parametrize("path", [p for p in SPIN_CASES if "uniform" not in p.stem],
                         ids=lambda path: path.stem)
def test_cross_channel_vsigma_is_pinned_by_fd(path):
    """交叉通道 ``vsigma_ud``：漏项 / 错因子 2 / 翻符号都与 FD 差出 ``1e-6`` 以上。"""
    case = _spin_case(path)
    finite_difference = _array(case["raw"], "fd_xc", 6)
    diagonal = _spin_diagonal(case)
    gradient = case["gradient"]
    correct = calc_stress_flux_spin(
        _flux_from_vsigma(case["vsigma"], gradient), gradient, case["npt"])
    assert np.max(np.abs(voigt(diagonal + correct) - finite_difference)) < GOLDEN_FD_TOL
    # 重建的通量场必须与 golden 的 A 逐位一致（系数口径的唯一性）。
    assert np.max(
        np.abs(_flux_from_vsigma(case["vsigma"], gradient) - case["flux"])
    ) < _golden_bound(case["flux"])
    for label, cross in (("missing cross", 0.0), ("double cross", 2.0), ("flipped cross", -1.0)):
        variant = calc_stress_flux_spin(
            _flux_from_vsigma(case["vsigma"], gradient, cross), gradient, case["npt"])
        assert np.max(np.abs(voigt(diagonal + variant) - finite_difference)) > TRAP_TOL, label


@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_diagonal_needs_the_full_vxc_not_vrho(path):
    """U8 自旋版：对角只喂 ``vrho``（漏 ``−∇·A``）与 FD 差出 ``1e-6`` 以上。

    ``spin_uniform`` 是**如实记录的退化**：``∇ρ = 0 ⇒ A = 0 ⇒ vrho == v_xc``，两种口径无法区分。
    """
    case = _spin_case(path)
    finite_difference = _array(case["raw"], "fd_xc", 6)
    flux = voigt(calc_stress_flux_spin(case["flux"], case["gradient"], case["npt"]))
    deviation = np.max(np.abs(voigt(_spin_diagonal(case, case["vrho"])) + flux
                              - finite_difference))
    if "uniform" in path.stem:
        assert deviation < TRAP_TOL
    else:
        assert deviation > TRAP_TOL


# ----------------------------------------------------------------------------- 核的守卫
def _small_fields(npt=4):
    gradient = np.zeros((npt, 3))
    flux = np.zeros((npt, 3))
    density = np.full((npt, 2), 0.5)
    potential = np.full((npt, 2), -0.25)
    return flux, gradient, density, potential


def test_kernels_reject_bad_shapes_and_non_finite_values():
    """形状/有限性/标量守卫在任何计算前拒绝（不静默给错值）。"""
    flux, gradient, density, potential = _small_fields()
    with pytest.raises(ValueError, match=r"flux_cart must be \(npt, 3\)"):
        calc_stress_gga_flux(flux[:, :2], gradient, 4)
    with pytest.raises(ValueError, match="non-finite"):
        calc_stress_gga_flux(np.full((4, 3), np.nan), gradient, 4)
    with pytest.raises(ValueError, match="npt must be positive"):
        calc_stress_gga_flux(flux, gradient, 0)
    with pytest.raises(ValueError, match="shapes differ"):
        calc_stress_gga_flux(flux[:3], gradient, 4)
    with pytest.raises(ValueError, match=r"flux_spin must be \(npt, nspin, 3\)"):
        calc_stress_flux_spin(flux, gradient, 4)
    with pytest.raises(ValueError, match="nspin in"):
        calc_stress_xc_spin(-1.0, np.zeros((4, 3)), density, 8.0, 4)
    with pytest.raises(ValueError, match="differ"):
        calc_stress_xc_spin(-1.0, potential, np.full((4, 1), 0.5), 8.0, 4)
    with pytest.raises(ValueError, match="volume must be positive"):
        calc_stress_xc_diagonal(-1.0, -2.0, -8.0)


# ------------------------------------------------------------------- 组装入口（state → ③）
def _density_grid():
    """golden 网格上的光滑正密度（``pbe_uniform`` 的常密度 + 两个谐波，与黄金文件同网格）。"""
    grid = np.arange(216)
    index = [grid // 36, (grid // 6) % 6, grid % 6]
    x = np.array([2.0 * np.pi * value / 6.0 for value in index])
    return 1.0 + 0.3 * np.cos(x[0]) + 0.2 * np.cos(x[1]) - 0.1 * np.cos(x[2])


def _cubic_pbe_state():
    return {
        "volume": float(np.linalg.det(GOLDEN_CELL)),
        "xc": "pbe",
        "rho_grid": _density_grid(),
        "grid_g_cart": _golden_grid(),
        "grid_shape": GRID_SHAPE,
    }


@needs_libxc
@pytest.mark.parametrize("path", GGA_CASES, ids=lambda path: path.stem)
def test_gga_assembly_reproduces_golden_total_from_the_density(path):
    """**只给密度**：③ 的组装（口径现算 ``E_xc``/``Σv·ρ`` + ``A`` 通量）等于 golden 总装。

    这一条把「state → :func:`gga_flux_field` → 三个核 → 对角+通量」整条链路对 golden 钉死；
    另给参考 SCF 的 ``xc_energy``/``rho_vxc_integral`` 时必须**直接用**（与 golden 标量同源）。
    """
    case = _gga_case(path)
    volume = case["volume"]
    state = {
        "volume": volume, "xc": "pbe", "rho_grid": case["rho"],
        "grid_g_cart": _golden_grid(), "grid_shape": GRID_SHAPE,
    }
    xc, flux = calc_stress_xc_terms(state, volume)
    _penalty("assembled total", voigt(xc), _array(case["raw"], "analytic_total", 6))
    _penalty("assembled flux", voigt(flux), _array(case["raw"], "analytic_flux", 6))
    weighted = {
        **state,
        "xc_energy": case["exc_energy"],
        "rho_vxc_integral": volume / case["npt"] * float(np.sum(case["vxc"] * case["rho"])),
    }
    xc_given, flux_given = calc_stress_xc_terms(weighted, volume)
    assert np.max(np.abs(xc_given - xc)) < _golden_bound(xc)
    assert np.array_equal(flux_given, flux)


@needs_libxc
@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_assembly_reproduces_golden_total_from_the_density(path):
    """自旋分支：``rho_spin_grid`` → per-channel 对角 + 交叉通道通量 = golden 总装。"""
    case = _spin_case(path)
    volume = case["volume"]
    state = {
        "volume": volume, "xc": "pbe", "rho_spin_grid": case["density"],
        "grid_g_cart": _golden_grid(), "grid_shape": GRID_SHAPE,
    }
    xc, flux = calc_stress_xc_terms(state, volume)
    _penalty("assembled total", voigt(xc), _array(case["raw"], "analytic_total", 6))
    _penalty("assembled flux", voigt(flux), _array(case["raw"], "analytic_flux", 6))


def _scalar_state(density, volume):
    """最小 state：只给 ③ 需要的密度；球内数组给空（① ② ④⑤⑥⑦ 键缺失即留零矩阵）。"""
    return {
        "volume": volume,
        "cutoff": 0.0,
        "k_states": [],
        "g_cart": np.zeros((0, 3)),
        "rho_g": np.zeros(0, dtype=np.complex128),
        "rho_grid": density,
    }


def test_lda_scalar_state_keeps_the_legacy_xc_path():
    """``nspin=1`` + ``lda_pz``：③ 仍走 ``calc_stress_xc_analytic``（逐位零 churn），``xc_flux`` 恒零。"""
    density = _density_grid()
    volume = float(np.linalg.det(GOLDEN_CELL))
    stress = calc_stress_analytic(_scalar_state(density, volume))
    assert np.array_equal(stress.xc, calc_stress_xc_analytic(density, volume))
    assert np.array_equal(stress.xc_flux, np.zeros((3, 3)))
    assert set(stress.terms()) == set(TERM_NAMES)  # 七项名不变（xc_flux 只是诊断场）


@needs_libxc
def test_spin_lda_assembly_degenerates_to_the_scalar_kernel():
    """ζ=0（``ρ_up = ρ_down = ρ/2``）的 per-channel 对角项 == nspin=1 LDA-PZ 标量式。"""
    density = _density_grid()
    volume = float(np.linalg.det(GOLDEN_CELL))
    state = {"volume": volume, "rho_spin_grid": np.stack([density / 2.0, density / 2.0], axis=-1)}
    xc, flux = calc_stress_xc_terms(state, volume)
    scalar = calc_stress_xc_analytic(density, volume)
    assert np.max(np.abs(xc - scalar)) < _golden_bound(scalar)
    assert np.array_equal(flux, np.zeros((3, 3)))


@needs_libxc
def test_reference_xc_scalars_are_used_verbatim():
    """给出参考 SCF 标量时直接用：``xc_energy`` 加 Δ ⇒ 对角整体平移 ``Δ/Ω``（不重算 XC）。"""
    state = _cubic_pbe_state()
    volume = state["volume"]
    base = calc_stress_xc_terms({**state, "xc_energy": 2.0, "rho_vxc_integral": 1.0}, volume)[0]
    shifted = calc_stress_xc_terms(
        {**state, "xc_energy": 5.0, "rho_vxc_integral": 1.0}, volume)[0]
    assert np.allclose(shifted - base, np.eye(3) * 3.0 / volume, rtol=0.0, atol=1e-15)


def test_assembly_guards_reject_missing_inputs_and_unknown_xc():
    """缺密度 / 缺全网格谱入参 / 未知 ``xc`` 都显式报错（不猜、不静默给零）。"""
    volume = float(np.linalg.det(GOLDEN_CELL))
    with pytest.raises(ValueError, match="needs 'rho_spin_grid'"):
        calc_stress_xc_terms({"volume": volume}, volume)
    with pytest.raises(ValueError, match="full-grid spectral inputs"):
        calc_stress_xc_terms({"volume": volume, "xc": "pbe", "rho_grid": _density_grid()},
                             volume)
    with pytest.raises(ValueError, match="unsupported"):
        calc_stress_xc_terms({"volume": volume, "xc": "lda", "rho_grid": _density_grid()},
                             volume)
    with pytest.raises(ValueError, match=r"grid_g_cart must be"):
        calc_stress_xc_terms(
            {"volume": volume, "xc": "pbe", "rho_grid": _density_grid(),
             "grid_g_cart": _golden_grid()[:10], "grid_shape": GRID_SHAPE}, volume)


# ------------------------------------------------------------------------ 全 SCF 闭环
def _diamond_cell(length_angstrom):
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def _si_pbe_config(nspin=1):
    config = {
        "cell": _diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {"symbols": ["Si", "Si"],
                  "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": GGA_CUTOFF_HARTREE,
        "xc": "pbe",
        "pp_path": str(PBE_SI_PP),
    }
    if nspin == 2:
        config["nspin"] = 2
        config["initial_magnetization"] = [0.0, 0.0]
    return config


def _spin_lda_config():
    """H+Si 金刚石位（5 个价电子 ⇒ 开壳层，需 Mermin 分数占据；与 18a 偶数电子构型互补）。"""
    return {
        "cell": _diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {"symbols": ["H", "Si"],
                  "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": GGA_CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": [str(LDA_H_PP), str(LDA_SI_PP)],
        "nspin": 2,
    }


LOOP_CASES = {
    "spin_lda_h_si": (_spin_lda_config(), SPIN_LDA_SCF),
    "gga_nspin1_si": (_si_pbe_config(1), GGA_SCF),
    "gga_nspin2_si": (_si_pbe_config(2), GGA_SCF),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(LOOP_CASES), ids=sorted(LOOP_CASES))
@needs_libxc
def test_validate_stress_fd_closed_loop_for_spin_and_gga(name):
    """解析 vs 全 SCF 中心差分 ≤ ``1e-3``（六分量全查），且闭环能分辨 GGA 通量量级。

    自旋 LDA 的 ``energy_key`` 是 Mermin 自由能（``smearing_sigma > 0``），GGA 是总能。
    """
    config, options = LOOP_CASES[name]
    result = validate_stress_fd(config, step_strain=STRAIN_STEP,
                                components=ALL_COMPONENTS, scf_kwargs=options)
    deviation = result.max_abs_deviation_hartree_per_bohr3
    print(f"[closed-loop] {name}: max|analytic-fd| = {deviation:.3e} Hartree/Bohr^3")
    assert result.passed, f"{name}: max|analytic-fd| = {deviation:.3e} >= {LOOP_TOL:.1e}"
    assert deviation <= LOOP_TOL
    assert deviation > 0.0  # 两条腿枚举的 G 球不同（截断工程偏差，非公式误差）
    expected_key = "free_energy" if options.get("smearing_sigma") else "energy"
    assert result.energy_quantity == expected_key
    metadata = result.to_metadata()
    assert metadata["system"]["spin_polarised"] is (config.get("nspin", 1) == 2)
    assert metadata["system"]["xc_functional"] == config["xc"]
    assert metadata["verification"]["scf_convergence"]["nspin"] == config.get("nspin", 1)
    assert metadata["handles"]["reference_scf"] == "adm.session.reference_scf"
    assert metadata["system"]["g_sphere_source"] == "resident_density_rows"


@pytest.mark.slow
@needs_libxc
@pytest.mark.parametrize("name", ["gga_nspin1_si", "gga_nspin2_si"],
                         ids=["gga_nspin1_si", "gga_nspin2_si"])
def test_closed_loop_resolves_the_gga_flux_term(name):
    """闭环偏差比通量项小两个量级以上：去掉通量后偏差放大到通量量级（通量被 FD 钉死）。"""
    config, options = LOOP_CASES[name]
    result, _ = reference_scf_with_wfc(config, **options)
    stress = calc_stress_analytic(stress_state_from_reference(None, result, use_nlcc=False))
    assert np.max(np.abs(stress.xc_flux)) > 1e-5  # 通量项确实非零（不是"两边都为零"的空断言）
    closed = validate_stress_fd(config, step_strain=STRAIN_STEP,
                                components=ALL_COMPONENTS, scf_kwargs=options)
    finite_difference = closed.finite_difference_stress
    with_flux = np.max(np.abs(stress.total - finite_difference))
    without_flux = np.max(np.abs(stress.total - stress.xc_flux - finite_difference))
    assert with_flux <= LOOP_TOL
    print(f"[flux pinned] {name}: with flux {with_flux:.3e} / without flux {without_flux:.3e}")
    assert without_flux > 100.0 * with_flux
    # 缺的正是通量项：去掉通量后的偏差回到 |xc_flux| 的量级（不是恰好抵掉）。
    assert without_flux >= 0.5 * float(np.max(np.abs(stress.xc_flux)))


def _split_species(state, count=2):
    """把单物种扁平 state 拆成 ``count`` 个物种的表示（同一份赝势，逐原子一物种）。"""
    tables = species_tables_list([read_upf(str(PBE_SI_PP))], use_nlcc=False)
    split = {key: value for key, value in state.items() if key not in FLAT_TABLES}
    split["species"] = [dict(bag) for bag in tables * count]
    split["species_index"] = np.arange(state["positions"].shape[0]) % count
    return split


@pytest.mark.slow
@needs_libxc
def test_multispecies_gga_closed_loop():
    """多物种 × GGA：逐物种循环与 GGA 项正交（直积）；本地同构建拆分不变性哨兵 + FD 闭环保真。

    ``tests/data`` 只有一份 PBE 赝势（``Si_ONCV_PBE-1.0.upf``），故"多物种"取同一赝势的两物种表示
    （每个原子一物种）：④⑤⑦ 走逐物种循环，③ 走 GGA 对角+通量，两者无共享状态。若逐物种循环
    误用总结构因子 / 总 ``E_loc`` / 全原子 KB，拆物种后的总装必然偏离单物种值。

    拆分不变性的诚实口径：这里是**本地同构建拆分不变性哨兵**——同核不同物种循环分组
    （单物种扁平 state vs ``_split_species`` 拆逐原子一物种）并非代数恒等，分组噪声在同机
    同 libxc 构建下确定性，但**非跨机逐位声明**（旧 docstring「逐位不变」无跨机证据，已勘误）。
    本机实测 ``max|single.total - multiple.total| = 7.264e-18``（见下方 print，@slow 不进三轨），
    纯绝对 ``GOLDEN_TOL = 1e-12`` 判据保留，裕度 ≫3×（ADR-0050 A1.1① 不适用：本地哨兵非对消量）。
    """
    config = _si_pbe_config(1)
    result, _ = reference_scf_with_wfc(config, **GGA_SCF)
    flat = stress_state_from_reference(None, result, use_nlcc=False)
    split = _split_species(flat)
    single = calc_stress_analytic(flat)
    multiple = calc_stress_analytic(split)
    assert np.max(np.abs(single.total - multiple.total)) < GOLDEN_TOL
    for name in ("xc", "local", "nonlocal_kb", "nlcc"):
        assert not np.any(np.abs(getattr(multiple, name) - getattr(single, name)) > GOLDEN_TOL), name
    assert np.max(np.abs(multiple.xc_flux)) > 1e-5
    closed = validate_stress_fd(config, step_strain=STRAIN_STEP,
                                components=ALL_COMPONENTS, scf_kwargs=GGA_SCF)
    assert closed.passed
    deviation = float(np.nanmax(np.abs(multiple.total - closed.finite_difference_stress)))
    print(f"[multispecies gga] max|single-split| = "
          f"{np.max(np.abs(single.total - multiple.total)):.3e}, "
          f"max|analytic-fd| = {deviation:.3e} Hartree/Bohr^3")
    assert deviation <= LOOP_TOL
