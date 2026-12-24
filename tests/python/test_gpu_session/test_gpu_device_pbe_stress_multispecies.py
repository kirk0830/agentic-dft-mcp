"""wave-36/N3c（G4）：pbe×多物种(C+Si) 应力通量/梯度场与 ``spin_xc_term`` 总装 device 门。

镜像 N3b ``test_gpu_device_pbe_stress.py`` :74（通量/梯度场）＋:129（``spin_xc_term`` device
分支 vs host 参考总装），夹具改 C+Si 多物种（``C_ONCV_PBE-1.0.upf`` / ``Si_ONCV_PBE-1.0.upf``，
无 NLCC 段）、nspin∈{1,2}。通量/梯度场与总装核本身物种无关（XC 只依赖 ρ(r)），本门钉的是多
物种会话布局（npt/网格/应力 staging）下 device 能力面与 host 逐式同构＋ζ=0 对称化（D14）同源。

应力⑦ NLCC 守卫不动（``_nlcc_guard.py``：GGA/nspin2×NLCC 应力仍拒，FP-04）；本门 ``use_nlcc=False``。
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from box_multispecies_cases import (
    PP_C_PBE,
    PP_SI_PBE,
    TOL,
    make_config,
    species_facts,
    stage_session,
)
from gpu_cases import Session, gpu_only

from adm.scf import stress_xc_spin
from adm.scf.input import prepare_input
from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_spin,
    gga_flux_field,
)
from adm.session import allocate_stress
from adm.session._stress import spin_xc_term

pytestmark = gpu_only

LENGTH = 12.0
POSITIONS = np.array([[3.0, 6.0, 6.0], [9.0, 6.0, 6.0]])
PP_PATHS = [str(PP_C_PBE), str(PP_SI_PBE)]


@pytest.fixture(scope="module")
def multi_session() -> Iterator[Session]:
    """C+Si 多物种 GPU 会话（备料至 forces 组＋应力 E-staging 组）。"""
    config = make_config(["C", "Si"], POSITIONS, PP_PATHS, LENGTH, xc="pbe")
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    assert list(np.asarray(facts["species_index"]).tolist()) == [0, 1]
    session = Session(backend="gpu")
    try:
        stage_session(session, prepared, facts, use_nlcc=False)
        allocate_stress(session, 0.5)
        yield session
    finally:
        session.clean()


def _densities(points: int) -> tuple[np.ndarray, np.ndarray]:
    """平滑价密度：nspin1 ``(npt, 1)``（非均匀）与 nspin2 ``(npt, 2)``（ζ≠0）。"""
    base = np.ascontiguousarray(
        0.5
        + 0.25
        * np.sin(np.linspace(0, 6 * np.pi, points))
        * np.cos(np.linspace(0, 3 * np.pi, points))
    )
    polarization = 0.4 * (base / float(np.max(base)))
    spin_up = 0.5 * base * (1.0 + polarization)
    spin = np.ascontiguousarray(np.stack([spin_up, base - spin_up], axis=-1))
    return np.ascontiguousarray(base[:, None]), spin


def _grid_facts(session: Session) -> tuple[int, tuple[int, int, int], np.ndarray, object]:
    """多物种会话的 ``(npt, grid_shape, g_cart, face)``（网格 G 取驻留 ``grid_g_cart`` 槽）。"""
    workspace = session._impl._open_workspace()
    npt = int(workspace.npt)
    grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
    g_cart = np.asarray(workspace.cupy.asnumpy(workspace.array("grid_g_cart")), dtype=np.float64)
    return npt, grid_shape, g_cart, session._impl._stress_device_face()


def test_device_gga_flux_field_multispecies_matches_host(multi_session: Session) -> None:
    """G4a：多物种会话下 device 通量/梯度场 vs host ``gga_flux_field`` ≤1e-12（nspin1/2）。"""
    import cupy  # noqa: PLC0415

    npt, grid_shape, g_cart, face = _grid_facts(multi_session)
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
        print(f"DEVICE_GGA_FLUX_MULTI {label} gradient={gradient_gap:.3e} flux={flux_gap:.3e}")
        assert gradient_gap <= TOL and flux_gap <= TOL
        assert float(np.max(np.abs(flux_host))) > 1e-6, "通量场恒零 ⇒ 无区分度"
    # ζ=0 闭壳层（D14 同源）：device 通量两通道逐位相等，与 host 对称化结果一致
    base = np.ascontiguousarray(0.5 + 0.25 * np.sin(np.linspace(0, 6 * np.pi, npt)))
    closed = np.ascontiguousarray(np.stack([0.5 * base, 0.5 * base], axis=-1))
    gradient_host, flux_host = gga_flux_field(closed, g_cart, grid_shape)
    _gradient, flux = face.gga_flux_field(closed)
    got_flux = cupy.asnumpy(flux)
    assert np.array_equal(got_flux[:, 0], got_flux[:, 1]), "ζ=0 两通道通量须逐位对称"
    assert np.array_equal(np.asarray(flux_host)[:, 0], np.asarray(flux_host)[:, 1])
    closed_gap = float(
        np.max(np.abs(got_flux - np.asarray(flux_host)))
        / max(float(np.max(np.abs(flux_host))), 1.0)
    )
    print(f"DEVICE_GGA_FLUX_MULTI closed_shell gap={closed_gap:.3e}")
    assert closed_gap <= TOL


def test_spin_xc_term_device_branch_multispecies_matches_host(
    multi_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G4b：``spin_xc_term`` GPU 分支（多物种会话）vs host 参考总装 ≤1e-12，host 产场未调用。"""
    npt, grid_shape, g_cart, _face = _grid_facts(multi_session)
    volume = float(multi_session.volume)
    nspin1, spin2 = _densities(npt)
    potential_spin = np.ascontiguousarray(0.2 + 0.05 * np.cos(np.linspace(0, 2 * np.pi, npt)))
    xc_energy = 0.31

    def host_reference(rho_spin: np.ndarray, vxc_spin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gradient_field, flux_field = gga_flux_field(rho_spin, g_cart, grid_shape)
        if rho_spin.shape[-1] == 1:
            diagonal = calc_stress_xc_spin(
                xc_energy, np.stack([vxc_spin[:, 0]] * 2, axis=-1),
                0.5 * np.stack([rho_spin[:, 0]] * 2, axis=-1), volume, npt,
            )
            flux_term = calc_stress_gga_flux(flux_field[:, 0], gradient_field[:, 0], npt)
        else:
            diagonal = calc_stress_xc_spin(xc_energy, vxc_spin, rho_spin, volume, npt)
            flux_term = calc_stress_flux_spin(flux_field, gradient_field, npt)
        return diagonal + flux_term, flux_term

    for label, rho_spin, vxc_spin in (
        ("nspin1", nspin1, potential_spin[:, None]),
        (
            "nspin2",
            spin2,
            np.ascontiguousarray(np.stack([potential_spin, 0.5 * potential_spin], -1)),
        ),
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
        matrix = np.asarray(spin_xc_term(multi_session, {"xc": xc_energy}, state), dtype=np.float64)
        monkeypatch.undo()
        deviation = float(np.max(np.abs(matrix - expected)))
        scale = max(float(np.max(np.abs(expected))), 1.0)
        print(
            f"DEVICE_GGA_STRESS_MULTI {label} max|gpu-host|={deviation:.3e} "
            f"scale={scale:.3e} flux_max={float(np.max(np.abs(expected_flux))):.3e}"
        )
        assert deviation <= TOL * scale
        assert float(np.max(np.abs(expected_flux))) > 1e-6, "通量项恒零 ⇒ 无区分度"
        assert np.array_equal(matrix, matrix.T)
        workspace = multi_session._impl._open_workspace()
        assert tuple(workspace.array("flux_spin").shape) == (
            (npt, 3) if rho_spin.shape[-1] == 1 else (npt, 2, 3)
        )
