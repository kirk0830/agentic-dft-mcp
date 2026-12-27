"""25e-2e：``nspin=2`` GPU 应力**全链**（SCF → staging → ``stress_terms``，路线 (a)）。

构型：Si₂ 金刚石 Γ-only PBE ``nspin=2``（固定整数占据，ζ=0 闭壳层；与 MCP d 格同一物理通道）。
钉四件事（ADR-0052 A3.5 扩围③ / A3.7）：

1. **全链总装对 18e Python 参考**（同批次同收敛态取数面：同一全网格 G、同一 ``ewald``、同一
   per-channel 场，与 ``test_mcp_server_stress_spin_gga`` 参考态同口径）：判据取 MCP ``gpu``
   档 ``1e-12 + 1e-7·max|σ|``（同态对照实测 ~1e-13）；并钉 GGA 通量项非零（区分度）。
2. **驻留槽在应力装配点被填**：``rho_spin_grid`` / ``vxc_spin`` 与 ``stress_fields`` 逐位同值；
   ``flux_spin`` / ``gradient_spin`` 槽形 ``(npt, 2, 3)``；``grid_g_cart`` = setup 枚举元数据。
3. **三原语消费驻留槽本体（零拷贝）**：``stress_gpu.calc_xc_spin`` / ``calc_flux_spin`` 收到的
   场数组 ``is`` 对应驻留槽 device 数组。
4. **SCF 装填点真实触发**：``_solve_channels`` 后 ``push_spin_potential``、``accumulate_rho``
   后 ``push_spin_density`` 每代各一次；末代推送值逐位等于 ``stress_fields`` 的对应场。

另附 **nspin=2 run-to-run 逐位钉**（两次独立 GPU session 的全链应力张量逐位相同）。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import Session, gpu_only

from adm.io import read_upf
from adm.scf import enumerate_planewaves, fft_grid_to_g, stress_spin_gpu
from adm.scf.input import prepare_input
from adm.scf.stress_analytic import calc_stress_analytic, ewald_reference, voigt
from adm.scf.stress_multispecies import flat_species_tables
from adm.session import allocate_stress, init_stress_staging, reference_scf, stress_terms
from adm.session._gpu.stress_staging import GpuStressDevice
from adm.validation import NSPIN2_PBE_TOL_DRHO_FLOOR

pytestmark = gpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
PBE_UPF = REPO_ROOT / "tests" / "data" / "Si_ONCV_PBE-1.0.upf"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 20.0
#: 与 MCP ``SAME_STATE_*["gpu"]`` 同档（同态对照；跨实现容差级）。
SAME_STATE_FLOOR = 1e-12
SAME_STATE_RTOL = 1e-7
#: 参考环是 nspin2×pbe 的无对称（``reference_scf`` 无对称约化路径）SCF ⇒ 磁化通道在 ADR-0082
#: D13/D9 登记的噪声地板上（libxc 7.2.1 ``GGA_C_PBE`` ζ=0 上下通道 ≤1 ulp 不对称）：GPU 轨
#: 实测 ``tol_drho=1e-10`` 不收敛（400 代卡 drho~2e-7、最小 3.8e-10），``tol_drho=1e-8`` 38 代收敛
#: （drho 2.75e-9；threads 同口径 35 代）。取产品登记的默认地板（与
#: ``adm.validation.NSPIN2_PBE_TOL_DRHO_FLOOR`` 逐字同源，不新造数字）；``tol_energy`` 不变。
GGA_SCF = {
    "max_iter": 400, "tol_drho": NSPIN2_PBE_TOL_DRHO_FLOOR, "tol_energy": 1e-10
}


def _diamond_pbe_spin_input() -> dict:
    """Si₂ 金刚石 Γ-only PBE nspin=2 原始输入（Å 契约；ζ=0 非磁播种）。"""
    half = LATTICE_ANGSTROM / 2.0
    return {
        "cell": [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF_HARTREE,
        "xc": "pbe",
        "pp_path": str(PBE_UPF),
        "nspin": 2,
        "initial_magnetization": [0.0, 0.0],
    }


def _channel_occupations(reference: dict) -> list[list[np.ndarray]]:
    """``reference["occupation"]`` → ``[ispin][ik]`` 嵌套（单 k 的逐通道列表补 k 轴）。"""
    items = reference["occupation"]
    if isinstance(items[0], (list, tuple)):
        return [[np.asarray(value, dtype=np.float64) for value in channel] for channel in items]
    return [[np.asarray(value, dtype=np.float64)] for value in items]


def _reference_state(
    session, config, upf, charges, ewald, energy_terms, stress_fields, occupations, kweights
) -> dict:
    """同收敛态 18e 参考 state（与 MCP ``_reference_state`` 的自旋/GGA 支同口径）。"""
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    cutoff = float(config["cutoff_hartree"])
    volume = float(session.volume)
    pws = enumerate_planewaves(cell, cutoff)
    rho_spin = np.asarray(stress_fields["rho_spin_grid"], dtype=np.float64)
    potential = np.asarray(stress_fields["vxc_spin"], dtype=np.float64)
    total = rho_spin.sum(axis=-1)
    wfc = [
        [np.asarray(item, dtype=np.complex128) for item in channel]
        for channel in stress_fields["wfc"]
    ]
    state = {
        "cell": cell,
        "positions": positions,
        "charges": charges,
        "cutoff": cutoff,
        "volume": volume,
        "g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "grid_g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "grid_shape": tuple(int(value) for value in pws["grid_shape"]),
        "xc": str(config["xc"]),
        "xc_energy": float(energy_terms["xc"]),
        "rho_grid": total,
        "rho_g": fft_grid_to_g(total, pws["grid_shape"]),
        "rho_spin_grid": rho_spin,
        "rho_vxc_integral": float(volume / total.size * np.sum(potential * rho_spin)),
        "ewald": ewald,
        "k_states": [
            {
                "coefficients": np.concatenate([channel[ik] for channel in wfc]),
                "occupation": np.concatenate([channel[ik] for channel in occupations]),
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(len(kweights))
        ],
    }
    state.update(flat_species_tables(upf, use_nlcc=False))
    return state


def _run_chain():
    """跑一次 nspin=2 PBE GPU 全链并返回应力、参考态与驻留/装填证据。"""
    upf = read_upf(str(PBE_UPF))
    config = prepare_input(_diamond_pbe_spin_input())
    session = Session(backend="gpu")
    try:
        pushes: dict[str, list] = {"density": [], "potential": []}
        original_density = GpuStressDevice.push_spin_density
        original_potential = GpuStressDevice.push_spin_potential

        def spy_density(self, values):
            pushes["density"].append(np.array(values, dtype=np.float64, copy=True))
            return original_density(self, values)

        def spy_potential(self, values):
            pushes["potential"].append(np.array(values, dtype=np.float64, copy=True))
            return original_potential(self, values)

        with (
            patch.object(GpuStressDevice, "push_spin_density", spy_density),
            patch.object(GpuStressDevice, "push_spin_potential", spy_potential),
        ):
            reference = reference_scf(session, config, use_nlcc=False, **GGA_SCF)
        assert reference["converged"] is True
        stress_fields = reference["stress_fields"]
        assert stress_fields is not None and stress_fields["nspin"] == 2

        cell = np.asarray(config["cell"], dtype=np.float64)
        positions = np.asarray(config["atom_positions"], dtype=np.float64)
        cutoff = float(config["cutoff_hartree"])
        cutoff_rho = 4.0 * cutoff
        volume = float(session.volume)
        charges = np.array(
            [float(upf["header"]["z_valence"]) for _ in range(positions.shape[0])],
            dtype=np.float64,
        )
        alpha = float(ewald_reference(cell, positions, charges, cutoff_rho, volume)["alpha"])
        ewald = ewald_reference(cell, positions, charges, cutoff_rho, volume, alpha=alpha)
        allocate_stress(session, alpha)
        init_stress_staging(session, upf, positions, charges, ewald)
        occupations = _channel_occupations(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        angular = [
            np.array(
                [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]],
                dtype=np.int32,
            )
        ]

        workspace = session._impl._open_workspace()
        consumed: dict[str, tuple] = {}
        original_xc = stress_spin_gpu.calc_xc_spin
        original_flux = stress_spin_gpu.calc_flux_spin

        def spy_xc(xc_energy, vxc_spin, rho_spin, volume_arg, npt):
            consumed["xc"] = (
                vxc_spin is workspace.array("vxc_spin"),
                rho_spin is workspace.array("rho_spin_grid"),
            )
            return original_xc(xc_energy, vxc_spin, rho_spin, volume_arg, npt)

        def spy_flux(flux_spin, gradient_spin, npt):
            consumed["flux"] = (
                flux_spin is workspace.array("flux_spin"),
                gradient_spin is workspace.array("gradient_spin"),
            )
            return original_flux(flux_spin, gradient_spin, npt)

        with (
            patch.object(stress_spin_gpu, "calc_xc_spin", spy_xc),
            patch.object(stress_spin_gpu, "calc_flux_spin", spy_flux),
        ):
            terms = stress_terms(
                session,
                occupations,
                kweights,
                reference["energy_terms"],
                angular,
                ewald=ewald,
                use_nlcc=False,
                stress_state=stress_fields,
            )
        matrix = np.asarray(terms.total, dtype=np.float64)

        state = _reference_state(
            session, config, upf, charges, ewald, reference["energy_terms"], stress_fields,
            occupations, kweights,
        )
        expected = calc_stress_analytic(state)

        slots = {
            name: workspace.cupy.asnumpy(workspace.array(name)).copy()
            for name in ("rho_spin_grid", "vxc_spin", "flux_spin", "gradient_spin", "grid_g_cart")
        }
        return {
            "matrix": matrix,
            "expected_total": np.asarray(expected.total, dtype=np.float64),
            "expected_flux": np.asarray(expected.xc_flux, dtype=np.float64),
            "stress_fields": stress_fields,
            "pushes": pushes,
            "consumed": consumed,
            "slots": slots,
            "npt": int(workspace.npt),
            "grid_g_cart": np.asarray(session._impl._layout.g_cart, dtype=np.float64),
            "n_iterations": int(reference["n_iterations"]),
        }
    finally:
        session.clean()


@pytest.fixture(scope="module")
def chain():
    return _run_chain()


def test_spin_gga_gpu_stress_chain_matches_reference(chain):
    """全链总装 ⇄ 同批次 18e Python 参考（MCP gpu 同档判据）。"""
    mine = voigt(chain["matrix"])
    expected = voigt(chain["expected_total"])
    scale = float(np.max(np.abs(chain["matrix"])))
    tolerance = SAME_STATE_FLOOR + SAME_STATE_RTOL * scale
    deviation = float(np.max(np.abs(mine - expected)))
    print(
        f"[25e-2e] nspin=2 GPU stress chain max|gpu-reference| = {deviation:.3e} "
        f"(max|σ| = {scale:.3e}, tolerance = {tolerance:.3e})"
    )
    assert deviation <= tolerance, f"|gpu - reference| = {deviation:.3e} > {tolerance:.3e}"
    assert np.array_equal(chain["matrix"], chain["matrix"].T), "应力张量必须对称"
    assert scale > 1e-4, "恒为零矩阵 ⇒ 本对照没有区分度"
    assert float(np.max(np.abs(chain["expected_flux"]))) > 1e-5, "GGA 通量项须非零"


def test_spin_gga_gpu_chain_fills_and_consumes_resident_slots(chain):
    """驻留槽填装 + 三原语零拷贝消费 + SCF 装填点触发（25e-2e scope 2/3/4）。"""
    stress_fields = chain["stress_fields"]
    slots = chain["slots"]
    npt = int(chain["npt"])
    assert tuple(slots["rho_spin_grid"].shape) == (npt, 2)
    assert tuple(slots["vxc_spin"].shape) == (npt, 2)
    assert tuple(slots["flux_spin"].shape) == (npt, 2, 3)
    assert tuple(slots["gradient_spin"].shape) == (npt, 2, 3)
    assert np.array_equal(slots["grid_g_cart"], chain["grid_g_cart"])
    assert np.array_equal(
        slots["rho_spin_grid"], np.asarray(stress_fields["rho_spin_grid"], dtype=np.float64)
    )
    assert np.array_equal(
        slots["vxc_spin"], np.asarray(stress_fields["vxc_spin"], dtype=np.float64)
    )
    assert chain["consumed"]["xc"] == (True, True), "stress_xc_spin 须消费驻留槽本体（零拷贝）"
    assert chain["consumed"]["flux"] == (True, True), "stress_flux_spin 须消费驻留槽本体"

    pushes = chain["pushes"]
    assert len(pushes["density"]) == chain["n_iterations"]
    assert len(pushes["potential"]) == chain["n_iterations"]
    assert np.array_equal(
        pushes["density"][-1], np.asarray(stress_fields["rho_spin_grid"], dtype=np.float64)
    ), "accumulate_rho 后装填点末代须等于收敛态 rho_spin_grid"
    assert np.array_equal(
        pushes["potential"][-1], np.asarray(stress_fields["vxc_spin"], dtype=np.float64)
    ), "_solve_channels 后装填点末代须等于收敛态 vxc_spin"


def test_spin_gga_gpu_stress_chain_run_to_run_bitwise(chain):
    """nspin=2 GPU 全链 run-to-run 逐位钉（两次独立 session 的应力张量逐位相同）。"""
    second = _run_chain()
    assert np.array_equal(second["matrix"], chain["matrix"]), "nspin=2 GPU 应力 run-to-run 漂移"
