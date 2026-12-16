"""18f / 25e-2e：自旋 / GGA 的 XC 应力三项在 **GPU 轨** 的自测（``_gpu/stress.py`` 三原语）。

被测：``GpuSession.stress_xc_spin`` / ``stress_gga_flux`` / ``stress_flux_spin`` 与
``adm.session._stress.spin_xc_terms`` 的加法编排。**25e-2e 起三原语本体在 device 上算**
（:mod:`adm.scf.stress_spin_gpu` 的 ``calc_xc_spin`` / ``calc_gga_flux`` / ``calc_flux_spin``，
逐式同构冻结参考 :mod:`adm.scf.stress_xc_spin`）；场入参保留原签名——host numpy（216 点
golden 直连）显式上传，驻留 device 视图（session 层经 ``GpuStressDevice.fill_spin_xc`` 供
forces 组驻留槽）零拷贝消费。冻结参考核保留作交叉验证基准（禁删）。

**为什么这条轨能直连 golden**：``tests/data/stress_gga*/`` 的黄金网格是 ``6×6×6``
（``tools/gen_stress_gga*.py``），而本库 setup 出来的实空间网格只取 ``4k+1``；但 GPU 轨这三个
原语按**场自己的点数**取 ``npt``（不读驻留网格），故可以直接喂 216 点的 golden 场，只要
``volume`` 与 golden 同值（金胞 ``a = 2π`` Bohr ⇒ Ω = (2π)³）。线程轨做不到（C++ 绑定的 ``npt``
取驻留网格），其对照走同批次参考，见
``tests/python/test_session/test_stress_binding_spin_gga.py``。

**期望值三条腿**（互不引用被测包装的数值）：
1. golden ``analytic_diagonal`` / ``analytic_flux`` / ``analytic_total``（``1e-12``）；
2. golden ``analytic_total`` ↔ golden ``fd_xc``（``1e-6``；golden 自身的正确性门，不是本包装的）；
3. 同批次 18e 参考核（``calc_stress_*`` 直接调用）与包装一致（``1e-12``；device 核对照实测 ~1e-16）。

运行（abk-gpu 环境；NV / CUDA_PATH 见 README §3.4）：
    python -m pytest tests/python/test_gpu_session/test_gpu_stress_spin_gga.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only

from adm.scf.stress_analytic import voigt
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


# ------------------------------------------- 25e-2e：驻留槽（forces 组）+ device 核零拷贝消费
def test_resident_spin_gga_slots_are_filled_and_consumed(stress_session) -> None:
    """per-channel 场 → 驻留 device 槽 → 三原语零拷贝收缩；槽形/记账/守卫全钉住。

    1. 五个新槽在 forces 组、计入 ``residency_bytes``（``npt×(2+2+6+6+3)`` f64）；``grid_g_cart``
       与 setup 枚举元数据 ``layout.g_cart`` 逐位相等（一次性下推，D2）；
    2. ``GpuStressDevice.fill_spin_xc`` 写槽并返回**槽本体** device 数组（``is`` 同一对象）；
       喂三原语与直接喂 host 场逐位同值、与冻结参考核 ``≤1e-12``；
    3. nspin=1 的 GGA 通量槽按场形定尺为 ``(npt, 3)``（``reshape_field``），nspin=2 为 ``(npt, 2, 3)``；
       LDA（无通量）返回 ``None`` 对；
    4. 形状/配对守卫：npt 不符、flux 与 gradient 不配对 ⇒ ``ValueError``。
    """
    from adm.session._gpu.fields import FIELDS

    impl = stress_session._impl
    workspace = impl._open_workspace()
    npt = int(workspace.npt)
    face = impl._stress_device_face()
    for name in ("rho_spin_grid", "vxc_spin", "flux_spin", "gradient_spin", "grid_g_cart"):
        assert FIELDS[name].group == "forces", name
    assert tuple(workspace.array("grid_g_cart").shape) == (npt, 3)
    assert np.array_equal(
        workspace.cupy.asnumpy(workspace.array("grid_g_cart")),
        np.asarray(impl._layout.g_cart, dtype=np.float64),
    )
    assert tuple(workspace.array("rho_spin_grid").shape) == (npt, 2)
    assert tuple(workspace.array("vxc_spin").shape) == (npt, 2)
    assert int(impl.residency_bytes()) >= npt * (2 + 2 + 6 + 6 + 3) * 8

    rng = np.random.default_rng(20261216)
    density = 1.0 + rng.normal(size=(npt, 2))
    potential = rng.normal(size=(npt, 2))
    flux2 = rng.normal(size=(npt, 2, 3))
    gradient2 = rng.normal(size=(npt, 2, 3))
    xc_energy = 0.37

    vxc_dev, rho_dev, flux_dev, gradient_dev = face.fill_spin_xc(
        potential, density, flux2, gradient2
    )
    assert vxc_dev is workspace.array("vxc_spin"), "三原语须零拷贝消费驻留槽本体"
    assert rho_dev is workspace.array("rho_spin_grid")
    assert flux_dev is workspace.array("flux_spin")
    assert gradient_dev is workspace.array("gradient_spin")
    assert np.array_equal(workspace.cupy.asnumpy(vxc_dev), potential)
    assert np.array_equal(workspace.cupy.asnumpy(rho_dev), density)
    assert np.array_equal(workspace.cupy.asnumpy(flux_dev), flux2)
    assert np.array_equal(workspace.cupy.asnumpy(gradient_dev), gradient2)

    volume = float(stress_session.volume)
    status, device_6 = impl.stress_xc_spin(xc_energy, vxc_dev, rho_dev)
    assert int(status) == 0
    status, host_6 = impl.stress_xc_spin(xc_energy, potential, density)
    assert int(status) == 0
    assert np.array_equal(np.asarray(device_6), np.asarray(host_6)), "驻留消费与 host 上传路径同值"
    reference = calc_stress_xc_spin(xc_energy, potential, density, volume, npt)
    diagonal = voigt_to_matrix(device_6)
    deviation_xc = float(np.max(np.abs(diagonal - reference)))
    assert deviation_xc < TOL * max(float(np.max(np.abs(reference))), 1.0)
    assert not np.any(diagonal - np.diag(np.diag(diagonal))), "对角核必须纯对角"

    status, device_flux_6 = impl.stress_flux_spin(flux_dev, gradient_dev)
    assert int(status) == 0
    flux_reference = voigt(calc_stress_flux_spin(flux2, gradient2, npt))
    deviation_flux = float(np.max(np.abs(np.asarray(device_flux_6) - flux_reference)))
    assert deviation_flux < TOL * max(float(np.max(np.abs(flux_reference))), 1.0)

    # LDA：无通量 → 通量对为 None（只写 rho/vxc 槽）。
    lda_vxc, lda_rho, lda_flux, lda_gradient = face.fill_spin_xc(potential, density)
    assert lda_vxc is vxc_dev and lda_rho is rho_dev
    assert lda_flux is None and lda_gradient is None
    # nspin=1 GGA：通量槽按场形定尺为 (npt, 3)（nspin=2 为 (npt, 2, 3)）。
    flux3 = rng.normal(size=(npt, 3))
    gradient3 = rng.normal(size=(npt, 3))
    _, _, flux3_dev, gradient3_dev = face.fill_spin_xc(potential, density, flux3, gradient3)
    assert tuple(flux3_dev.shape) == (npt, 3)
    assert tuple(workspace.array("flux_spin").shape) == (npt, 3)
    status, scalar_6 = impl.stress_gga_flux(flux3_dev, gradient3_dev)
    assert int(status) == 0
    scalar_reference = voigt(calc_stress_gga_flux(flux3, gradient3, npt))
    deviation_scalar = float(np.max(np.abs(np.asarray(scalar_6) - scalar_reference)))
    assert deviation_scalar < TOL * max(float(np.max(np.abs(scalar_reference))), 1.0)
    print(
        f"[25e-2e] resident slots vs frozen: xc_spin={deviation_xc:.3e} "
        f"flux_spin={deviation_flux:.3e} gga_flux={deviation_scalar:.3e}"
    )

    with pytest.raises(ValueError, match="vxc_spin"):
        face.fill_spin_xc(potential[: npt - 1], density, None, None)
    with pytest.raises(ValueError, match="须成对"):
        face.fill_spin_xc(potential, density, flux2, None)
    with pytest.raises(ValueError, match="形状不符"):
        face.fill_spin_xc(potential, density, flux2, gradient3)
