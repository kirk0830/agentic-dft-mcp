"""解析应力自旋（nspin=2 共线）/ GGA（PBE）参考层自测（wave-7/18e）。

**被测**

1. ``python/adm/scf/stress_xc_spin.py``：三个 numpy 参考核
   （``calc_stress_gga_flux`` / ``calc_stress_xc_spin`` / ``calc_stress_flux_spin``，镜像
   ``include/adm/scf/stress.h:152-262`` 的 C++ 契约）、通量场构造
   :func:`adm.scf.stress_xc_spin.gga_flux_field`（``A = 2·vsigma·∇ρ`` 的自旋交叉通道版）与
   组装入口 ``calc_stress_xc_terms``（对角 + 通量，GGA 时相加）。
2. ``python/adm/scf/stress_run.py``：参考 SCF 侧取数（``run`` + ``calc_rho`` 注入点捕获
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

包结构（ADR-0028 §3：``test_stress_spin_gga.py`` → ``test_stress_spin_gga/`` 包，pytest 发现不变）：
本文件 = 包级 conftest，只承载**共享常量与解析 helper**；测试本体见 :mod:`test_kernels`
（参考核 / 通量场 / 错值变体 / 守卫）、:mod:`test_assembly`（state → ③ 组装入口）、
:mod:`test_closed_loop`（全 SCF 闭环，slow）与 :mod:`test_near_degenerate_solver`
（N3a2 素材的 solver 层近简并回归门：DENSE 全谱对拍 + 残差门抓丢带，slow）。不在本文件承载任何测试断言。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga -m slow
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import libxc  # noqa: E402
from adm.scf.stress_xc_spin import (  # noqa: E402
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_diagonal,
    calc_stress_xc_spin,
)

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：libxc 端到端用例跳过
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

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
#: 〔N3a：libxc 5.2.3→7.2.1 升级已用同一 7.2.1 前缀重生成 ``stress_gga_spin`` golden（跨版本
#: 漂移以 golden 重生成吸收），本判据两常量不动、本机复测全过。〕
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
