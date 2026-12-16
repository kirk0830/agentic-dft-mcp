"""18f：自旋 / GGA 的 XC 应力三项在 **threads 轨**（C++ ``context_stress_*`` 绑定）的自测。

被测（只测接线，公式零改）：
``ThreadsSession.stress_xc_spin`` / ``stress_gga_flux`` / ``stress_flux_spin``
（``python/adm/session/_threads_stress.py`` → ``bindings/binding_kernels.cpp`` →
``src/binding/context_kernels.cpp`` → ``include/adm/scf/stress.h:152-262`` 的三个核），
以及 ``adm.session._stress.spin_xc_terms`` 的**加法编排**（对角 + 通量，不 fusion）。

**期望值口径**：同批次 numpy 参考 = ``adm.scf.stress_xc_spin`` 的三个参考核（wave-7/18e）。
该模块自身已被 golden 钉到 ``1e-12``（``tests/python/test_stress_spin_gga.py``：参考核 ↔
``tests/data/stress_gga*`` 的 ``analytic_*`` 逐分量 ``1e-12``、``analytic_*`` ↔ ``fd_xc``
``1e-6``），故这里测的是「C++ 绑定 + 打包序 + 全局 npt 测度」与参考逐位一致，容差 ``1e-12``。

**为什么不是直接对 golden 文件**：golden 的 FFT 网格是 ``6×6×6``（``tools/gen_stress_gga*.py``），
而本库的实空间网格只取 ``4k+1``（``src/geometry/real_space_partition_scheme.cpp`` 的
``calc_padded_grid_shape``），二者的 ``npt`` 不可能相等，而这三个核的测度是 ``1/npt``。
故 golden 直连落在 **GPU 轨**（该轨这三个原语按场的点数取 ``npt``，见
``tests/python/test_gpu_session/test_gpu_stress_spin_gga.py``）；本文件改用本 session 自己的
``npt``（``Σ_r`` 与点序无关）与同批次参考对照——参考核与 golden 的钉死关系在上游文件里。

构型：金胞 ``a = 2π`` Bohr（与 golden 同胞、同体积 ``(2π)³``）、``cutoff = 2`` Ha ⇒ 网格 ``9³``、
``npt = 729``。场是**非对称**的解析平滑场（两通道、三分量互不相同），故任何
通道/分量换序或漏项都会以 ``O(1e-2)`` 量级暴露（远超 ``1e-12`` 容差），不是自证。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest \
        tests/python/test_session/test_stress_binding_spin_gga.py
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import PP_PATH, SI_ANGULAR, read_upf

from adm.session import Session
from adm.session._stress import spin_xc_terms, voigt_to_matrix
from adm.scf.stress_analytic import voigt
from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_diagonal,
    calc_stress_xc_spin,
)

#: 金胞（Bohr）与 cutoff（Ha）：网格 ``9³``（``4·ceil(g_max·|a|/2π)+1``，g_max = √(2·cutoff)）。
CELL_LENGTH = 2.0 * np.pi
CUTOFF = 2.0
GRID = 9
NPT = GRID**3
VOLUME = CELL_LENGTH**3
#: 绑定 vs 同批次 18e 参考核（参考自身已对 golden 钉到 1e-12）。
TOL = 1e-12
#: 参考 XC 能量标量（Hartree；本测试只验代数，不与 SCF 能量项挂钩）。
XC_ENERGY = 0.37


def _coords() -> np.ndarray:
    """``(npt, 3)`` 实空间坐标（Bohr，C-order：(i, j, k) → 展平）。"""
    axes = [np.arange(GRID) * (CELL_LENGTH / GRID) for _ in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _wave(coords: np.ndarray, axis: int, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``cos(2π·x_axis/L + phase)`` 及其解析梯度（(npt,), (npt, 3)）。"""
    k = 2.0 * np.pi / CELL_LENGTH
    value = np.cos(k * coords[:, axis] + phase)
    gradient = np.zeros_like(coords)
    gradient[:, axis] = -k * np.sin(k * coords[:, axis] + phase)
    return value, gradient


def _fields() -> dict:
    """非对称平滑场：每通道密度/势/通量与前缀均不同（换序必被抓）。"""
    coords = _coords()
    c0, g0 = _wave(coords, 0)
    c1, g1 = _wave(coords, 1, 0.7)
    c2, g2 = _wave(coords, 2, 1.3)
    density = np.stack([1.0 + 0.40 * c0 + 0.15 * c1, 0.90 + 0.25 * c2 + 0.10 * c0], axis=-1)
    gradient = np.stack([0.40 * g0 + 0.15 * g1, 0.25 * g2 + 0.10 * g0], axis=1)
    potential = np.stack([-1.20 + 0.20 * c0 + 0.05 * c2, -0.90 + 0.10 * c1 + 0.08 * c2], axis=-1)
    vsigma = np.stack(
        [0.30 + 0.05 * c0, 0.02 + 0.01 * c1, 0.25 + 0.04 * c2], axis=-1
    )
    up, down = gradient[:, 0], gradient[:, 1]
    uu, ud, dd = vsigma[..., 0], vsigma[..., 1], vsigma[..., 2]
    flux = np.stack(
        [2.0 * uu[:, None] * up + ud[:, None] * down, ud[:, None] * up + 2.0 * dd[:, None] * down],
        axis=1,
    )
    return {
        "density": density,
        "potential": potential,
        "gradient": gradient,
        "flux": flux,
    }


@pytest.fixture(scope="module")
def resident():
    """金胞 + 全组备料（不跑 SCF：三原语只消费调用方给的 per-channel 场）。"""
    upf = read_upf(PP_PATH)
    session = Session()
    try:
        session.setup(
            (CELL_LENGTH * np.eye(3)).ravel(), CUTOFF, np.zeros((1, 3), dtype=np.float64)
        )
        mesh = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        assert mesh == NPT, f"网格漂移：{mesh} != {NPT}（本文件的 npt 口径失效）"
        assert abs(float(session.volume) - VOLUME) < 1e-10
        session.allocate_eigensolve(8, 2)
        session.allocate_kb(SI_ANGULAR, 1)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            1,
            [SI_ANGULAR],
            [int(np.asarray(upf["mesh"]["r"]).size)],
            np.zeros(1, dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0 * CUTOFF,
        )
        # 25e-3b：allocate_stress 的逐物种槽位定尺取自 pwproj F 组（D 径向四槽已删）。
        session.allocate_pwproj(
            1,
            [SI_ANGULAR],
            [np.zeros(SI_ANGULAR.size, dtype=np.int32)],
            [int(np.asarray(upf["mesh"]["r"]).size)],
        )
        session.allocate_stress(0.5)
        yield {"session": session, "fields": _fields()}
    finally:
        session.clean()


def _ok(status: object) -> None:
    assert int(status) == 0, f"核返回非 OK 状态：{status}"


def _close(label: str, mine, expected) -> float:
    """``mine ≈ expected``（``TOL`` 相对，尺度取参考最大分量且不小于 1）并返回实测偏差。"""
    expected = np.asarray(expected, dtype=np.float64)
    deviation = float(np.max(np.abs(np.asarray(mine) - expected)))
    scale = max(float(np.max(np.abs(expected))), 1.0)
    assert float(np.max(np.abs(expected))) > 1e-6, f"{label}: 参考恒为零 ⇒ 无区分度"
    assert deviation < TOL * scale, f"{label}: |binding - reference| = {deviation:.3e}"
    print(f"[measured] {label}: {deviation:.3e}")
    return deviation


def _reference_matches_golden_chain() -> None:
    """参考核 ↔ golden 的钉死在上游文件（本文件只做交叉引用，防止误以为这里放宽了门）。"""
    assert callable(calc_stress_xc_spin) and callable(calc_stress_flux_spin)


# --------------------------------------------------------------- 三条原语：逐项对 18e 参考
def test_stress_xc_spin_matches_reference(resident) -> None:
    """③′ 自旋 per-channel 对角项：绑定 ↔ 18e 参考核 ``1e-12``（对角、非对角精确 0）。"""
    fields = resident["fields"]
    status, stress_6 = resident["session"].stress_xc_spin(
        XC_ENERGY, fields["potential"], fields["density"]
    )
    _ok(status)
    expected = calc_stress_xc_spin(
        XC_ENERGY, fields["potential"], fields["density"], VOLUME, NPT
    )
    _close("stress_xc_spin", voigt_to_matrix(stress_6), expected)
    assert not np.any(np.asarray(stress_6)[3:]), "对角核的非对角分量必须精确为 0"


def test_stress_gga_flux_matches_reference(resident) -> None:
    """③″ GGA 通量项（nspin=1 切片）：绑定 ↔ 18e 参考核 ``1e-12``，非对角必须非零。"""
    fields = resident["fields"]
    flux = fields["flux"][:, 0]
    gradient = fields["gradient"][:, 0]
    status, stress_6 = resident["session"].stress_gga_flux(flux, gradient)
    _ok(status)
    _close("stress_gga_flux", voigt_to_matrix(stress_6), calc_stress_gga_flux(flux, gradient, NPT))
    assert np.any(stress_6[3:]), "平滑非对称场的通量项非对角应为非零"


def test_stress_flux_spin_matches_reference(resident) -> None:
    """③‴ 自旋交叉通道通量项：绑定 ↔ 18e 参考核 ``1e-12``。"""
    fields = resident["fields"]
    status, stress_6 = resident["session"].stress_flux_spin(
        fields["flux"], fields["gradient"]
    )
    _ok(status)
    _close(
        "stress_flux_spin",
        voigt_to_matrix(stress_6),
        calc_stress_flux_spin(fields["flux"], fields["gradient"], NPT),
    )


# ------------------------------------------------------------ 加法编排：spin_xc_terms 总装
def test_spin_xc_terms_adds_diagonal_and_spin_flux(resident) -> None:
    """nspin=2 GGA：``spin_xc_terms`` = 对角核 + 交叉通道通量核（参考总装一致、不加倍）。"""
    fields = resident["fields"]
    matrix = spin_xc_terms(
        resident["session"],
        XC_ENERGY,
        fields["potential"],
        fields["density"],
        fields["flux"],
        fields["gradient"],
    )
    integral = VOLUME / NPT * float(np.sum(fields["potential"] * fields["density"]))
    expected = calc_stress_xc_diagonal(XC_ENERGY, integral, VOLUME) + calc_stress_flux_spin(
        fields["flux"], fields["gradient"], NPT
    )
    _close("spin_xc_terms(spin)", matrix, expected)
    diagonal_only = spin_xc_terms(
        resident["session"], XC_ENERGY, fields["potential"], fields["density"]
    )
    _close(
        "spin_xc_terms(diagonal only, 无通量分支)",
        diagonal_only,
        calc_stress_xc_diagonal(XC_ENERGY, integral, VOLUME),
    )


def test_spin_xc_terms_uses_scalar_flux_for_single_channel(resident) -> None:
    """nspin=1 GGA：``flux`` 形如 ``(npt, 3)`` 时走 ``stress_gga_flux`` 支（ζ=0 两通道表示）。"""
    fields = resident["fields"]
    density, potential = fields["density"], fields["potential"]
    total_density = density.sum(axis=-1)
    total_potential = potential.sum(axis=-1)
    matrix = spin_xc_terms(
        resident["session"],
        XC_ENERGY,
        np.stack([total_potential, total_potential], axis=-1),
        0.5 * np.stack([total_density, total_density], axis=-1),
        fields["flux"][:, 0],
        fields["gradient"][:, 0],
    )
    integral = VOLUME / NPT * float(np.sum(total_potential * total_density))
    expected = calc_stress_xc_diagonal(XC_ENERGY, integral, VOLUME) + calc_stress_gga_flux(
        fields["flux"][:, 0], fields["gradient"][:, 0], NPT
    )
    _close("spin_xc_terms(nspin=1 GGA)", matrix, expected)


def test_spin_xc_terms_references_golden_chain() -> None:
    """参考核 ↔ golden 的钉死关系在本文件外（``test_stress_spin_gga.py``），此处只做存在性引用。"""
    _reference_matches_golden_chain()


# ---------------------------------------------------------------- 守卫：形状 / 就绪 / 状态码
def test_shape_errors_are_rejected_before_the_kernel(resident) -> None:
    """形状不符在进 C++ 前被拒（``channel_major`` 的维度契约；不得静默截断/重排）。"""
    fields = resident["fields"]
    with pytest.raises(ValueError):
        resident["session"].stress_xc_spin(XC_ENERGY, fields["potential"][:, 0], fields["density"])
    with pytest.raises(ValueError):
        resident["session"].stress_gga_flux(fields["flux"][:, 0, :2], fields["gradient"][:, 0])


def test_primitives_require_allocate_stress() -> None:
    """未 ``allocate_stress`` ⇒ RuntimeError 且点明 ``allocate_stress``（措辞统一不走 C++ 原文）。"""
    session = Session()
    try:
        session.setup((CELL_LENGTH * np.eye(3)).ravel(), CUTOFF, np.zeros((1, 3)))
        fields = _fields()
        with pytest.raises(RuntimeError, match="allocate_stress"):
            session.stress_xc_spin(XC_ENERGY, fields["potential"], fields["density"])
        with pytest.raises(RuntimeError, match="allocate_stress"):
            session.stress_gga_flux(fields["flux"][:, 0], fields["gradient"][:, 0])
        with pytest.raises(RuntimeError, match="allocate_stress"):
            session.stress_flux_spin(fields["flux"], fields["gradient"])
    finally:
        session.clean()
