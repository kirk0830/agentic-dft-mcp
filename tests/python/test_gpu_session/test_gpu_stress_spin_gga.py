"""18f：自旋 / GGA 的 XC 应力三项在 **GPU 轨** 的自测（``_gpu/stress.py`` 三原语）。

被测：``GpuSession.stress_xc_spin`` / ``stress_gga_flux`` / ``stress_flux_spin`` 与
``adm.session._stress.spin_xc_terms`` 的加法编排。这三项原语消费**调用方给的 per-channel 场**
（函数开发式字段输入，不是驻留 G 规模场），故仍委托 :mod:`adm.scf.stress_xc_spin` 的冻结
numpy 参考核（不在 25e-2c 的 G 规模驻留场消费面内）；测的是**包装语义**（形状校验、``npt`` 取
场点数、``volume`` 取驻留胞）以及**与 golden 的直接一致**。

**为什么这条轨能直连 golden**：``tests/data/stress_gga*/`` 的黄金网格是 ``6×6×6``
（``tools/gen_stress_gga*.py``），而本库 setup 出来的实空间网格只取 ``4k+1``；但 GPU 轨这三个
原语按**场自己的点数**取 ``npt``（不读驻留网格），故可以直接喂 216 点的 golden 场，只要
``volume`` 与 golden 同值（金胞 ``a = 2π`` Bohr ⇒ Ω = (2π)³）。线程轨做不到（C++ 绑定的 ``npt``
取驻留网格），其对照走同批次参考，见
``tests/python/test_session/test_stress_binding_spin_gga.py``。

**期望值三条腿**（互不引用被测包装的数值）：
1. golden ``analytic_diagonal`` / ``analytic_flux`` / ``analytic_total``（``1e-12``）；
2. golden ``analytic_total`` ↔ golden ``fd_xc``（``1e-6``；golden 自身的正确性门，不是本包装的）；
3. 同批次 18e 参考核（``calc_stress_*`` 直接调用）与包装逐位一致（``1e-12``）。

运行（abk-gpu 环境；NV / CUDA_PATH 见 README §3.4）：
    python -m pytest tests/python/test_gpu_session/test_gpu_stress_spin_gga.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only

from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_spin,
)
from adm.session._stress import spin_xc_terms, voigt_to_matrix

pytestmark = gpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
GGA_DIR = REPO_ROOT / "tests" / "data" / "stress_gga"
SPIN_DIR = REPO_ROOT / "tests" / "data" / "stress_gga_spin"
#: 金胞 ``a = 2π`` Bohr（与 golden 同体积 (2π)³）；setup 的网格与 golden 无关（见模块文档）。
CELL_LENGTH = 2.0 * np.pi
CUTOFF = 2.0
#: 包装 ↔ golden 解析值 / ↔ 18e 参考核（两端各自机器精度，实测 ≤5e-16）。
TOL = 1e-12
#: golden 解析值 ↔ golden FD（固定 G 集合、h = 1e-5；golden 自身的正确性门）。
FD_TOL = 1e-6
CHANNELS = ("up", "down")

GGA_CASES = sorted(GGA_DIR.glob("*.txt"))
SPIN_CASES = sorted(SPIN_DIR.glob("*.txt"))


def _read(path: Path) -> dict[str, list[str]]:
    """``key token...`` 行格式 → ``{key: [token, ...]}``（``%.17g`` 可精确回读）。"""
    raw: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts:
            raw[parts[0]] = parts[1:]
    return raw


def _scalar(raw: dict, key: str) -> float:
    return float(raw[key][0])


def _array(raw: dict, key: str, expected: int) -> np.ndarray:
    values = [float(token) for token in raw[key]]
    if len(values) == expected + 1 and int(values[0]) == expected:
        values = values[1:]
    assert len(values) == expected, f"{key}: {len(values)} != {expected}"
    return np.array(values, dtype=np.float64)


def _cartesian(raw: dict, prefix: str, npt: int) -> np.ndarray:
    return np.stack([_array(raw, f"{prefix}_{axis}", npt) for axis in "xyz"], axis=-1)


def _gga_case(path: Path) -> dict:
    raw = _read(path)
    npt = int(_scalar(raw, "npt"))
    return {
        "raw": raw,
        "npt": npt,
        "volume": _scalar(raw, "volume"),
        "density": _array(raw, "rho_slab", npt),
        "potential": _array(raw, "vxc_slab", npt),
        "gradient": _cartesian(raw, "gradient", npt),
        "flux": _cartesian(raw, "flux", npt),
        "xc_energy": _scalar(raw, "exc_energy"),
    }


def _spin_case(path: Path) -> dict:
    raw = _read(path)
    npt = int(_scalar(raw, "npt"))
    return {
        "raw": raw,
        "npt": npt,
        "volume": _scalar(raw, "volume"),
        "density": np.stack([_array(raw, f"rho_{s}", npt) for s in CHANNELS], axis=-1),
        "potential": np.stack([_array(raw, f"vxc_{s}", npt) for s in CHANNELS], axis=-1),
        "gradient": np.stack([_cartesian(raw, f"gradient_{s}", npt) for s in CHANNELS], axis=1),
        "flux": np.stack([_cartesian(raw, f"flux_{s}", npt) for s in CHANNELS], axis=1),
        "xc_energy": _scalar(raw, "exc_energy"),
    }


def _close(label: str, mine, expected, tol: float = TOL, nonzero: bool = True) -> float:
    """``mine ≈ expected``（``tol`` 相对；尺度取参考最大分量且不小于 1）并返回实测偏差。

    ``nonzero=False`` 用于**均匀气**用例（``∇ρ = 0`` 时通量恒为零，此时"逐位相等"才是判据）。
    """
    expected = np.asarray(expected, dtype=np.float64)
    deviation = float(np.max(np.abs(np.asarray(mine) - expected)))
    scale = max(float(np.max(np.abs(expected))), 1.0)
    if nonzero:
        assert float(np.max(np.abs(expected))) > 1e-6, f"{label}: 参考恒为零 ⇒ 无区分度"
    assert deviation < tol * scale, f"{label}: |wrapper - reference| = {deviation:.3e}"
    if nonzero:
        print(f"[measured] {label}: {deviation:.3e}")
    return deviation


def _golden(raw: dict, key: str) -> np.ndarray:
    """golden 的 Voigt 6 向量（``xx/yy/zz/yz/xz/xy``，与 ``stress.h`` 同序）。"""
    return _array(raw, key, 6)


def _golden_matrix(raw: dict, key: str) -> np.ndarray:
    return voigt_to_matrix(_golden(raw, key))


@pytest.fixture(scope="module")
def stress_session():
    """金胞上的 GPU session（只备料：三原语不读驻留场，``volume`` 须与 golden 同胞）。"""
    session = Session(backend="gpu")
    try:
        session.setup(
            (CELL_LENGTH * np.eye(3)).ravel(), CUTOFF, np.zeros((1, 3), dtype=np.float64)
        )
        assert abs(float(session.volume) - CELL_LENGTH**3) < 1e-10, "胞体积与 golden 不同"
        session.allocate_eigensolve(8, 2)
        session.allocate_kb(np.array([0, 1], dtype=np.int32), 1)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            1,
            [np.array([0, 1], dtype=np.int32)],
            [200],
            np.zeros(1, dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0 * CUTOFF,
        )
        session.allocate_stress(0.5)
        yield session
    finally:
        session.clean()


# --------------------------------------------------------- nspin=1 GGA：通量核 ↔ golden + 参考核
@pytest.mark.parametrize("path", GGA_CASES, ids=lambda path: path.stem)
def test_gga_flux_matches_golden_and_reference(stress_session, path) -> None:
    """``stress_gga_flux`` = golden ``analytic_flux``（``1e-12``）且 = 18e 参考核（逐位）。"""
    case = _gga_case(path)
    status, stress_6 = stress_session.stress_gga_flux(case["flux"], case["gradient"])
    assert int(status) == 0
    _close(
        "gga_flux(golden)",
        voigt_to_matrix(stress_6),
        _golden_matrix(case["raw"], "analytic_flux"),
        nonzero=path.stem != "pbe_uniform",
    )
    _close(
        "gga_flux(reference)",
        voigt_to_matrix(stress_6),
        calc_stress_gga_flux(case["flux"], case["gradient"], case["npt"]),
        nonzero=path.stem != "pbe_uniform",
    )


def test_gga_flux_field_only_matches_total_minus_diagonal() -> None:
    """nspin=1 总装 = 对角 + 通量（golden 三项互证；包装只提供通量一支）。"""
    case = _gga_case(GGA_DIR / "pbe_anisotropic.txt")
    raw = case["raw"]
    total = _golden(raw, "analytic_total")
    diagonal = _golden(raw, "analytic_diagonal")
    flux = _golden(raw, "analytic_flux")
    _close("golden total = diagonal + flux", total, diagonal + flux)
    _close("golden total vs fd", total, _golden(raw, "fd_xc"), FD_TOL)


# ------------------------------------------------------ nspin=2 自旋：对角 + 交叉通量 + 总装
@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_components_match_golden_and_reference(stress_session, path) -> None:
    """``stress_xc_spin`` / ``stress_flux_spin`` / ``spin_xc_terms`` ↔ golden 三项 + 18e 参考核。"""
    case = _spin_case(path)
    raw, npt = case["raw"], case["npt"]
    status, diagonal_6 = stress_session.stress_xc_spin(
        case["xc_energy"], case["potential"], case["density"]
    )
    assert int(status) == 0
    diagonal = voigt_to_matrix(diagonal_6)
    _close("xc_spin(golden)", diagonal, _golden_matrix(raw, "analytic_diagonal"))
    _close(
        "xc_spin(reference)",
        diagonal,
        calc_stress_xc_spin(
            case["xc_energy"], case["potential"], case["density"], case["volume"], npt
        ),
    )
    assert not np.any(diagonal - np.diag(np.diag(diagonal))), "对角核必须纯对角"
    status, flux_6 = stress_session.stress_flux_spin(case["flux"], case["gradient"])
    assert int(status) == 0
    nonzero = path.stem != "spin_uniform"  # 均匀气 ⇒ 通量逐位 0（退化用例见零通量测试）
    _close(
        "flux_spin(golden)",
        voigt_to_matrix(flux_6),
        _golden_matrix(raw, "analytic_flux"),
        nonzero=nonzero,
    )
    _close(
        "flux_spin(reference)",
        voigt_to_matrix(flux_6),
        calc_stress_flux_spin(case["flux"], case["gradient"], npt),
        nonzero=nonzero,
    )
    total = spin_xc_terms(
        stress_session,
        case["xc_energy"],
        case["potential"],
        case["density"],
        case["flux"],
        case["gradient"],
    )
    _close("spin_xc_terms total(golden)", total, _golden_matrix(raw, "analytic_total"))
    _close("spin_xc_terms total(fd)", total, _golden_matrix(raw, "fd_xc"), FD_TOL)


def test_single_channel_flux_uses_scalar_branch(stress_session) -> None:
    """nspin=1 GGA：``flux`` 给 ``(npt, 3)`` ⇒ ``spin_xc_terms`` 走 ``stress_gga_flux``（等价 golden 总装）。"""
    case = _gga_case(GGA_DIR / "pbe_anisotropic.txt")
    total_density, total_potential = case["density"], case["potential"]
    matrix = spin_xc_terms(
        stress_session,
        case["xc_energy"],
        np.stack([total_potential, total_potential], axis=-1),
        0.5 * np.stack([total_density, total_density], axis=-1),
        case["flux"],
        case["gradient"],
    )
    _close("spin_xc_terms(nspin=1)", matrix, _golden_matrix(case["raw"], "analytic_total"))


def test_uniform_case_has_zero_flux(stress_session) -> None:
    """``∇ρ = 0``（均匀气）⇒ 通量逐位 0 ⇒ GGA XC 应力逐位等于对角项（退化锚点）。"""
    case = _spin_case(SPIN_DIR / "spin_uniform.txt")
    status, flux_6 = stress_session.stress_flux_spin(case["flux"], case["gradient"])
    assert int(status) == 0
    assert np.array_equal(np.asarray(flux_6), np.zeros(6)), "均匀场的通量项必须逐位为 0"


def test_shape_errors_are_rejected(stress_session) -> None:
    """形状不符 ⇒ ``ValueError``（包装层先验，不静默截断）。"""
    case = _spin_case(SPIN_DIR / "spin_uniform.txt")
    with pytest.raises(ValueError):
        stress_session.stress_xc_spin(case["xc_energy"], case["potential"][:, 0], case["density"])
    with pytest.raises(ValueError):
        stress_session.stress_flux_spin(case["flux"][:, 0], case["gradient"])
