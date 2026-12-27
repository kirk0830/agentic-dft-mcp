"""ADR-0085 增补 A5/A5.1（W6-1/W6-2）：``nspin=2`` 盒策略 MCP 薄透传正例门。

只经 MCP ``@wired`` 工具函数（直调 ``_SPEC``，无 fastmcp 依赖）完成备料与 E/F/S 调用，
MCP-vs-session 对拍走公开 ``adm.mcp.get_session`` + 公开 ``adm.session`` 顶层函数；
零 ``adm.session._*`` 私有导入、零 ``session._impl`` 调用。
"""

from __future__ import annotations

import asyncio

import numpy as np  # noqa: I001  (必须先于 adm)
import pytest

from adm.mcp import default_registry, get_session
from adm.mcp.server import _SPEC
from adm.scf.potential import calc_exc_vxc_lda_spin
from adm.scf.stress_analytic import ewald_reference
from adm.session import calc_energy, calc_stress

from box_strategy_cases import PP_PATH, ok

CUTOFF = 1.0
RC = 2.5
ETA = 15.0
ORDERS = (10, 13)
NB_CH = 5
CELL = np.eye(3) * 8.0
POSITIONS = np.array([[3.2, 3.5, 3.7], [5.0, 4.8, 5.2]], dtype=np.float64)
CHARGES = np.array([4.0, 4.0], dtype=np.float64)
KWEIGHTS = np.array([1.0], dtype=np.float64)
OCC_NESTED = [
    [np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)],
    [np.full(5, 0.8, dtype=np.float64)],
]
OCC_FLAT = np.array([1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float64)


class DirectBridge:
    """不经 fastmcp Client 的 tool 调用适配：直调 ``_SPEC`` 的 ``@wired`` 函数。"""

    async def call(self, name: str, **arguments: object) -> dict:
        return _SPEC[name][0](**arguments)


def _complex_payload(array: np.ndarray) -> dict:
    """复数内联数组 → MCP JSON 友好 ``{real, imag}`` 载荷。"""
    values = np.asarray(array, dtype=np.complex128)
    return {"real": values.real.tolist(), "imag": values.imag.tolist()}


def _seed_wfc(session: object) -> np.ndarray:
    ng = int(session.wave_count(0))
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:NB_CH]
    front = np.zeros((NB_CH, ng), dtype=np.complex128)
    front[np.arange(NB_CH), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)
    return front


async def _setup_spin2(bridge: DirectBridge, kb_strategy: str) -> dict:
    upf = ok(await bridge.call("read_upf", path=str(PP_PATH)), "read_upf")
    upf_ref = str(upf["handles"]["artifact"])
    species = upf["diagnostics"]
    ang = np.array([int(v) for v in species["angular_momenta"]], dtype=np.int32)
    nmesh = int(species["mesh_size"])
    kmesh = ok(
        await bridge.call("make_mp_kmesh", cell=CELL.tolist(), divisions=[1, 1, 1]),
        "make_mp_kmesh",
    )
    k_cart = kmesh["data"]["k_cart"]
    vnn = ok(
        await bridge.call(
            "calc_vnn", cell=CELL.tolist(), atom_positions=POSITIONS.tolist(),
            charges=CHARGES.tolist(), cutoff_rho_hartree=4.0 * CUTOFF,
        ),
        "calc_vnn",
    )
    ewald = float(vnn["data"])
    alpha = float(vnn["diagnostics"]["alpha"])
    opened = ok(await bridge.call("init_session", backend="threads", n_threads=1), "init_session")
    sid = str(opened["context"]["session_id"])
    ok(
        await bridge.call("setup", session_id=sid, lattice=CELL.ravel().tolist(),
                          cutoff=CUTOFF, k_cart=k_cart),
        "setup",
    )
    ok(await bridge.call("allocate_eigensolve", session_id=sid, nband=NB_CH,
                         expansion_factor=2), "allocate_eigensolve")
    ok(await bridge.call("allocate_kb", session_id=sid, angular_momenta=ang.tolist(),
                         natom=2), "allocate_kb")
    ok(await bridge.call("allocate_potential", session_id=sid), "allocate_potential")
    ok(await bridge.call("allocate_rho", session_id=sid), "allocate_rho")
    ok(
        await bridge.call(
            "allocate_forces", session_id=sid, natom=2, angular_by_species=[ang.tolist()],
            radial_sizes=[nmesh], presence=[0], species_index=[0, 0],
            cutoff_rho_hartree=4.0 * CUTOFF,
        ),
        "allocate_forces",
    )
    ok(await bridge.call("set_positions_charges", session_id=sid,
                         positions=POSITIONS.tolist(), charges=CHARGES.tolist()),
       "set_positions_charges")
    ok(await bridge.call("init_pwproj_tables", session_id=sid, pseudopotential=upf_ref),
       "init_pwproj_tables")
    ok(await bridge.call("init_kbproj_vloc_core_tables", session_id=sid,
                         pseudopotential=upf_ref), "init_kbproj_vloc_core_tables")
    ok(await bridge.call("init_gplusk_ekin_kb", session_id=sid, pseudopotential=upf_ref,
                         species_index=[0, 0], positions=POSITIONS.tolist(), k_cart=k_cart),
       "init_gplusk_ekin_kb")
    ok(await bridge.call("init_rho_from_atomic", session_id=sid, pseudopotential=upf_ref,
                         species_index=[0, 0], positions=POSITIONS.tolist()), "init_rho_from_atomic")
    ok(await bridge.call("init_wfc", session_id=sid, ik=0, nband=NB_CH), "init_wfc")
    ok(await bridge.call("allocate_stress", session_id=sid, alpha=alpha), "allocate_stress")
    ok(
        await bridge.call(
            "allocate_boxes", session_id=sid, rc_by_species=[RC], eta=ETA,
            spherical_radial_order=ORDERS[0], spherical_angular_order=ORDERS[1],
            box_refine_by_species=[1], box_margin=2.0,
        ),
        "allocate_boxes",
    )
    ok(await bridge.call("init_box_cache", session_id=sid, pseudopotential=upf_ref),
       "init_box_cache")
    session = get_session(sid)
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    total = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
    moment = np.full(npt, 0.05 / float(session.volume), dtype=np.float64)
    rho_spin = np.stack([0.5 * (total + moment), 0.5 * (total - moment)], axis=-1)
    exc_total, vxc_spin = calc_exc_vxc_lda_spin(rho_spin)
    ok(
        await bridge.call("calc_vh_vloc_vxc", session_id=sid, rho_val_grid=rho_spin.tolist(),
                          pseudopotential=upf_ref, species_index=[0, 0],
                          positions=POSITIONS.tolist()),
        "calc_vh_vloc_vxc",
    )
    ok(await bridge.call("potential_grid", session_id=sid), "potential_grid")
    ok(await bridge.call("init_box_cache", session_id=sid, pseudopotential=upf_ref),
       "init_box_cache")
    ok(await bridge.call("init_vloc_lr_g", session_id=sid, method="mask"), "init_vloc_lr_g")
    wfc_all, evals_all = [], []
    for ispin in range(2):
        session.push_vxc_grid(vxc_spin[:, ispin])
        _seed_wfc(session)
        ok(await bridge.call("potential_grid", session_id=sid), "potential_grid")
        ok(await bridge.call("init_box_cache", session_id=sid, pseudopotential=upf_ref),
           "init_box_cache")
        ok(await bridge.call("init_vloc_lr_g", session_id=sid, method="mask"), "init_vloc_lr_g")
        status, converged, _, _ = session.eigensolve(
            0, NB_CH, 1e-10, 400, 2, 2 * NB_CH + 2,
            residual_tolerance=1e-11, strategy="box", kb_strategy=kb_strategy,
        )
        assert status.name == "OK" and bool(np.all(converged)), (status, converged)
        wfc_all.append([np.ascontiguousarray(np.array(session.wfc(0))[:NB_CH])])
        evals_all.append([np.array(session.evals(0))[:NB_CH]])
    ok(await bridge.call("allocate_eigensolve", session_id=sid, nband=2 * NB_CH,
                         expansion_factor=2), "allocate_eigensolve(capacity)")
    ok(
        await bridge.call(
            "allocate_forces", session_id=sid, natom=2, angular_by_species=[ang.tolist()],
            radial_sizes=[nmesh], presence=[0], species_index=[0, 0],
            cutoff_rho_hartree=4.0 * CUTOFF,
        ),
        "allocate_forces(capacity)",
    )
    ok(await bridge.call("set_positions_charges", session_id=sid,
                         positions=POSITIONS.tolist(), charges=CHARGES.tolist()),
       "set_positions_charges(final)")
    session.push_vxc_grid(vxc_spin[:, 0])
    ok(
        await bridge.call("calc_vh_vloc_vxc", session_id=sid, rho_val_grid=rho_spin.tolist(),
                          pseudopotential=upf_ref, species_index=[0, 0],
                          positions=POSITIONS.tolist()),
        "calc_vh_vloc_vxc(final)",
    )
    ok(await bridge.call("potential_grid", session_id=sid), "potential_grid")
    ok(await bridge.call("init_box_cache", session_id=sid, pseudopotential=upf_ref),
       "init_box_cache")
    ok(await bridge.call("init_vloc_lr_g", session_id=sid, method="mask"), "init_vloc_lr_g")
    return {
        "session_id": sid, "upf_ref": upf_ref, "ang": ang, "rho_spin": rho_spin,
        "exc_total": exc_total, "vxc_spin": vxc_spin, "wfc_all": wfc_all,
        "evals_all": evals_all, "ewald": ewald, "alpha": alpha,
    }


@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_mcp_nspin2_box_energy_forces_stress_parity(kb_strategy: str) -> None:
    """``nspin=2`` 基本门：MCP 透传 E/F/S 与公开 session 逐位对拍（≤1e-12）。"""
    bridge = DirectBridge()

    async def scenario() -> dict:
        ctx = await _setup_spin2(bridge, kb_strategy)
        sid = ctx["session_id"]
        wfc_nested = [[_complex_payload(row) for row in ch] for ch in ctx["wfc_all"]]
        eval_nested = [[np.asarray(row).tolist() for row in ch] for ch in ctx["evals_all"]]

        force_wfc = [
            _complex_payload(np.ascontiguousarray(ch[0][: int(np.count_nonzero(occ))]))
            for ch, occ in zip(ctx["wfc_all"], (OCC_NESTED[0][0], OCC_NESTED[1][0]))
        ]
        energy = ok(
            await bridge.call(
                "calc_energy", session_id=sid, occupations_by_k=OCC_NESTED,
                kweights=KWEIGHTS.tolist(), ewald_energy=ctx["ewald"], nspin=2,
                rho_val_grid=ctx["rho_spin"].tolist(), rho_total_grid=ctx["rho_spin"].tolist(),
                exc_grid=ctx["exc_total"].tolist(), vxc_grid=ctx["vxc_spin"].tolist(),
                wfc_by_channel=wfc_nested, evals_by_channel=eval_nested,
                strategy="box", kb_strategy=kb_strategy,
            ),
            "calc_energy(nspin=2, box)",
        )
        forces = ok(
            await bridge.call(
                "forces", session_id=sid, species_index=[0, 0],
                angular_by_species=[ctx["ang"].tolist()], presence=[0],
                occupations_by_k=OCC_FLAT.tolist(), kweights=KWEIGHTS.tolist(),
                alpha=ctx["alpha"], wfc_by_channel=force_wfc,
                strategy="box", kb_strategy=kb_strategy,
            ),
            "forces(nspin=2, box)",
        )
        stress_state = {
            "nspin": 2, "xc": "lda_pz",
            "rho_spin_grid": ctx["rho_spin"].tolist(),
            "vxc_spin": ctx["vxc_spin"].tolist(),
            "wfc": wfc_nested,
        }
        stress = ok(
            await bridge.call(
                "calc_stress", session_id=sid, occupations=OCC_NESTED,
                kweights=KWEIGHTS.tolist(), energies=energy["data"],
                angular_by_species=[ctx["ang"].tolist()],
                pseudopotential=ctx["upf_ref"], positions=POSITIONS.tolist(),
                charges=CHARGES.tolist(), cutoff_rho_hartree=4.0 * CUTOFF,
                use_nlcc=False, stress_state=stress_state,
                strategy="box", kb_strategy=kb_strategy,
            ),
            "calc_stress(nspin=2, box)",
        )
        session = get_session(sid)
        ewald_ref = ewald_reference(
            CELL, POSITIONS, CHARGES, 4.0 * CUTOFF, float(session.volume),
            alpha=float(session.stress_alpha),
        )
        ref_energy = calc_energy(
            session, OCC_NESTED, KWEIGHTS, ctx["ewald"], nspin=2,
            rho_val_grid=ctx["rho_spin"], rho_total_grid=ctx["rho_spin"],
            exc_grid=ctx["exc_total"], vxc_grid=ctx["vxc_spin"],
            wfc_by_channel=ctx["wfc_all"], evals_by_channel=ctx["evals_all"],
            strategy="box", kb_strategy=kb_strategy,
        )
        _status, ref_forces = session.forces(
            np.array([0, 0], dtype=np.int32), [ctx["ang"]], np.array([0, 0], dtype=np.uint8),
            [OCC_FLAT], KWEIGHTS, float(ctx["alpha"]),
            strategy="box", kb_strategy=kb_strategy,
            wfc_by_channel=[np.asarray(_complex_payload_inv(item), dtype=np.complex128)
                            for item in force_wfc],
        )
        ref_stress = calc_stress(
            session, OCC_NESTED, KWEIGHTS, energy["data"], [ctx["ang"]], ewald=ewald_ref,
            stress_state={
                "nspin": 2, "xc": "lda_pz",
                "rho_spin_grid": ctx["rho_spin"], "vxc_spin": ctx["vxc_spin"],
                "wfc": [[np.asarray(_complex_payload_inv(row), dtype=np.complex128) for row in ch]
                        for ch in wfc_nested],
            },
            strategy="box", kb_strategy=kb_strategy,
        )
        return {
            "energy_err": max(
                abs(float(energy["data"][key]) - float(value))
                for key, value in ref_energy.items() if key in energy["data"]
            ),
            "force_err": float(np.max(np.abs(
                np.asarray(forces["data"]["forces"], dtype=np.float64) - np.asarray(ref_forces)
            ))),
            "stress_err": float(np.max(np.abs(
                np.asarray(stress["data"]["stress"], dtype=np.float64) - np.asarray(ref_stress)
            ))),
            "force_max": float(np.max(np.abs(np.asarray(forces["data"]["forces"])))),
        }

    try:
        result = asyncio.run(scenario())
    finally:
        table = default_registry()
        for sid in table.session_ids():
            table.close(sid)
    assert result["energy_err"] <= 1e-12
    assert result["force_err"] <= 1e-12
    assert result["stress_err"] <= 1e-12
    assert result["force_max"] > 1e-4


def _complex_payload_inv(payload: dict) -> np.ndarray:
    return np.asarray(payload["real"], dtype=np.float64) + 1j * np.asarray(
        payload["imag"], dtype=np.float64
    )
