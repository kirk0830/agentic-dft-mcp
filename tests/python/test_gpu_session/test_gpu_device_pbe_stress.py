"""wave-36/N3b（B4）：GGA（PBE）应力通量场 **device 化** 门。

被测：``GpuStressDevice.gga_flux_field``（device 谱梯度＋device libxc/掩码/ζ=0 对称化，
:mod:`adm.scf.potential_gga_gpu`，逐式同构 host ``adm.scf.stress_xc_spin.gga_flux_field``）
与共享驱动 ``adm.session._stress.spin_xc_term`` 的 GPU 分支（host 产场改 device 产、免 H2D）。

钉四件事：

1. **通量/梯度 field device vs host 同版本 7.2.1** ≤1e-12（nspin1/nspin2）；
2. **驻留槽填装**：``fill_spin_xc`` 收 device 场（``(npt, 3)`` / ``(npt, 2, 3)``）就地写
   ``flux_spin`` / ``gradient_spin`` 槽并交回**槽本体** device 数组（三原语零拷贝消费）；
3. **``spin_xc_term`` 全装**：GPU 分支 vs host 参考（对角核＋通量核，逐项）≤1e-12，且 host
   ``gga_flux_field`` **未被调用**（能力分支的唯一分轨开关）；
4. **ζ=0 对称化（D14）device 同源**：闭壳层两通道通量/势逐位相等（与 host 对称化同源）。
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import Session, gpu_only

from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_spin,
    gga_flux_field,
)

pytestmark = gpu_only

CELL_LENGTH = 2.0 * np.pi
CUTOFF = 2.0
TOL = 1e-12


@pytest.fixture(scope="module")
def stress_session():
    """金胞 GPU session（备料至 stress 组；通量场按场自己的点数算）。"""
    session = Session(backend="gpu")
    try:
        session.setup(
            (CELL_LENGTH * np.eye(3)).ravel(), CUTOFF, np.zeros((1, 3), dtype=np.float64)
        )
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


def _densities(points: int) -> tuple[np.ndarray, np.ndarray]:
    """平滑价密度：nspin1 ``(npt, 1)``（非均匀）与 nspin2 ``(npt, 2)``（ζ≠0）。"""
    base = np.ascontiguousarray(
        0.5 + 0.25 * np.sin(np.linspace(0, 6 * np.pi, points)) * np.cos(np.linspace(0, 3 * np.pi, points))
    )
    polarization = 0.4 * (base / float(np.max(base)))
    spin_up = 0.5 * base * (1.0 + polarization)
    spin = np.ascontiguousarray(np.stack([spin_up, base - spin_up], axis=-1))
    return np.ascontiguousarray(base[:, None]), spin


def test_device_gga_flux_field_matches_host_same_version(stress_session) -> None:
    """device 通量/梯度场 vs host ``gga_flux_field`` ≤1e-12（nspin1 与 nspin2）。"""
    import cupy  # noqa: PLC0415

    workspace = stress_session._impl._open_workspace()
    npt = int(workspace.npt)
    grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
    g_cart = np.asarray(workspace.cupy.asnumpy(workspace.array("grid_g_cart")), dtype=np.float64)
    face = stress_session._impl._stress_device_face()
    nspin1, spin2 = _densities(npt)

    for label, rho_spin in (("nspin1", nspin1), ("nspin2", spin2)):
        gradient_host, flux_host = gga_flux_field(rho_spin, g_cart, grid_shape)
        gradient, flux = face.gga_flux_field(rho_spin)
        expect_shape = (npt, int(rho_spin.shape[-1]), 3)
        assert tuple(flux.shape) == expect_shape and tuple(gradient.shape) == expect_shape
        gradient_gap = float(
            np.max(np.abs(cupy.asnumpy(gradient) - gradient_host))
            / max(float(np.max(np.abs(gradient_host))), 1.0)
        )
        flux_gap = float(
            np.max(np.abs(cupy.asnumpy(flux) - flux_host))
            / max(float(np.max(np.abs(flux_host))), 1.0)
        )
        print(f"DEVICE_GGA_FLUX {label} gradient={gradient_gap:.3e} flux={flux_gap:.3e}")
        assert gradient_gap <= TOL and flux_gap <= TOL
        assert float(np.max(np.abs(flux_host))) > 1e-6, "通量场恒零 ⇒ 无区分度"


def test_device_gga_flux_closed_shell_matches_host_symmetrization(stress_session) -> None:
    """ζ=0 闭壳层（D14 同源）：device 通量两通道逐位相等，与 host 对称化结果一致。"""
    import cupy  # noqa: PLC0415

    workspace = stress_session._impl._open_workspace()
    npt = int(workspace.npt)
    grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
    g_cart = np.asarray(workspace.cupy.asnumpy(workspace.array("grid_g_cart")), dtype=np.float64)
    face = stress_session._impl._stress_device_face()
    base = np.ascontiguousarray(
        0.5 + 0.25 * np.sin(np.linspace(0, 6 * np.pi, npt))
    )
    closed = np.ascontiguousarray(np.stack([0.5 * base, 0.5 * base], axis=-1))
    gradient_host, flux_host = gga_flux_field(closed, g_cart, grid_shape)
    gradient, flux = face.gga_flux_field(closed)
    got_flux = cupy.asnumpy(flux)
    assert np.array_equal(got_flux[:, 0], got_flux[:, 1]), "ζ=0 两通道通量须逐位对称"
    assert np.array_equal(np.asarray(flux_host)[:, 0], np.asarray(flux_host)[:, 1])
    gap = float(
        np.max(np.abs(got_flux - np.asarray(flux_host)))
        / max(float(np.max(np.abs(flux_host))), 1.0)
    )
    print(f"DEVICE_GGA_FLUX closed_shell gap={gap:.3e}")
    assert gap <= TOL


def test_spin_xc_term_device_branch_matches_host_reference(stress_session, monkeypatch) -> None:
    """``spin_xc_term`` GPU 分支（device 产场）vs host 参考总装 ≤1e-12，且 host 产场未被调用。"""
    from adm.scf import stress_xc_spin

    workspace = stress_session._impl._open_workspace()
    npt = int(workspace.npt)
    grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
    g_cart = np.asarray(workspace.cupy.asnumpy(workspace.array("grid_g_cart")), dtype=np.float64)
    volume = float(stress_session.volume)
    _, spin2 = _densities(npt)
    nspin1 = np.ascontiguousarray(_densities(npt)[0][:, 0])
    potential_spin = np.ascontiguousarray(0.2 + 0.05 * np.cos(np.linspace(0, 2 * np.pi, npt)))
    xc_energy = 0.31

    def host_reference(rho_spin: np.ndarray, vxc_spin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if rho_spin.shape[-1] == 1:
            gradient_field, flux_field = gga_flux_field(rho_spin, g_cart, grid_shape)
            flux = flux_field[:, 0]
            gradient = gradient_field[:, 0]
            diagonal = calc_stress_xc_spin(
                xc_energy, np.stack([vxc_spin[:, 0]] * 2, axis=-1),
                0.5 * np.stack([rho_spin[:, 0]] * 2, axis=-1), volume, npt,
            )
            flux_term = calc_stress_gga_flux(flux, gradient, npt)
        else:
            gradient_field, flux_field = gga_flux_field(rho_spin, g_cart, grid_shape)
            diagonal = calc_stress_xc_spin(xc_energy, vxc_spin, rho_spin, volume, npt)
            flux_term = calc_stress_flux_spin(flux_field, gradient_field, npt)
        return diagonal + flux_term, flux_term

    for label, rho_spin, vxc_spin in (
        ("nspin1", nspin1[:, None], potential_spin[:, None]),
        ("nspin2", spin2, np.ascontiguousarray(np.stack([potential_spin, 0.5 * potential_spin], -1))),
    ):
        state = {
            "nspin": int(rho_spin.shape[-1]),
            "xc": "pbe",
            "rho_spin_grid": rho_spin,
            "vxc_spin": vxc_spin,
            "grid_g_cart": g_cart,
            "grid_shape": np.asarray(grid_shape, dtype=np.int64),
        }
        expected, expected_flux = host_reference(rho_spin, vxc_spin)

        def _forbidden(*args, **kwargs):  # host 产场在 GPU 轨必须不被调用
            raise AssertionError("GPU 轨 GGA 通量场须由 device 能力面产出，不得走 host gga_flux_field")

        monkeypatch.setattr(stress_xc_spin, "gga_flux_field", _forbidden)
        matrix = np.asarray(
            stress_driver_term(stress_session, xc_energy, state), dtype=np.float64
        )
        monkeypatch.undo()
        deviation = float(np.max(np.abs(matrix - expected)))
        scale = max(float(np.max(np.abs(expected))), 1.0)
        print(
            f"DEVICE_GGA_STRESS {label} max|gpu-host|={deviation:.3e} "
            f"scale={scale:.3e} flux_max={float(np.max(np.abs(expected_flux))):.3e}"
        )
        assert deviation <= TOL * scale
        assert float(np.max(np.abs(expected_flux))) > 1e-6, "通量项恒零 ⇒ 无区分度"
        assert np.array_equal(matrix, matrix.T)
        # 驻留槽已填（三原语消费槽本体）
        workspace = stress_session._impl._open_workspace()
        assert tuple(workspace.array("flux_spin").shape) == (
            (npt, 3) if rho_spin.shape[-1] == 1 else (npt, 2, 3)
        )


def stress_driver_term(session, xc_energy: float, stress_state: dict) -> np.ndarray:
    """``adm.session._stress.spin_xc_term`` 的薄包装（模块级 import 避免函数内重复导入）。"""
    from adm.session._stress import spin_xc_term  # noqa: PLC0415

    return spin_xc_term(session, {"xc": xc_energy}, stress_state)
