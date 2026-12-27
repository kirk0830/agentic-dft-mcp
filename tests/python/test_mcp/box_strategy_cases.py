"""ADR-0085 D10（W6-2）：纯 MCP 盒策略端到端测试的共享 helper（唯一命名）。

全链只经 MCP 工具编排，零 ``adm.session._*`` 私有导入、零 ``session._impl`` 调用。
MCP-vs-session 对拍用公开 ``adm.mcp.get_session`` 取同一会话，再调公开 ``adm.session`` 接口。
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np  # noqa: I001  (必须先于 adm)

from adm.mcp import get_session
from adm.mcp._values import resolve_array
from adm.scf.input import prepare_input
from adm.scf.stress_analytic import ewald_reference
from adm.session import calc_energy, calc_stress
from test_scf.conftest import si_input

__all__ = [
    "CUTOFF", "ETA", "FCC_CELL", "FCC_POSITIONS", "NBAND", "ORTHO_CELL",
    "ORTHO_POSITIONS", "PP_PATH", "RC", "SPHERICAL_ORDERS",
    "box_e2e", "field_arg", "mcp_box_evaluate", "mcp_setup", "ok", "resolve",
    "gpu_skip_reason", "mpi_skip_reason",
]

REPO_ROOT = Path(__file__).resolve().parents[3]
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
CUTOFF = 8.0
RC = 2.5
ETA = 15.0
NBAND = 8
_PREPARED = prepare_input(si_input())
FCC_CELL = np.asarray(_PREPARED["cell"], dtype=np.float64)
FCC_POSITIONS = np.asarray(_PREPARED["atom_positions"], dtype=np.float64)


def gpu_skip_reason() -> str | None:
    """GPU 轨不可用的原因（``None`` = 可用；与 ``gpu_cases.GPU_SKIP_REASON`` 同口径）。"""
    import adm

    from adm.scf.planewave_gpu import gpu_available

    if not gpu_available() or getattr(adm, "_core", None) is None:
        return "cupy / CUDA 设备 / cuFFT / adm._core 不可用"
    return None


def mpi_skip_reason() -> str | None:
    """MPI 轨冒烟的库条件（惰性导入，避免 GPU 环境前置依赖 fastmcp）。"""
    from mcp_server_cases import mpi_skip_reason as _mpi_skip_reason

    return _mpi_skip_reason()
ORTHO_CELL = np.eye(3, dtype=np.float64) * 10.0
ORTHO_POSITIONS = np.array([[5.0, 5.0, 5.0]], dtype=np.float64)
SPHERICAL_ORDERS = (6, 7)


class Bridge(Protocol):
    """MCP tool 调用面（fastmcp Client 与直调 ``@wired`` 均满足）。"""

    async def call(self, name: str, **arguments: object) -> dict: ...


def ok(record: dict, step: str) -> dict:
    assert "error" not in record, f"{step} 失败：{record.get('error')}"
    return record


def field_arg(record: dict, slot: str) -> object:
    """驻留场级 record：小数组内联在 ``data``，超限回 ``handles[slot]``。"""
    if record.get("data") is not None:
        return record["data"]
    return str(record["handles"][slot])


def resolve(value: object, session_id: str) -> np.ndarray:
    return np.asarray(resolve_array(value, session_id))


def _complex_payload(value: object) -> np.ndarray:
    if isinstance(value, dict) and "real" in value and "imag" in value:
        return np.asarray(value["real"], dtype=np.float64) + 1j * np.asarray(
            value["imag"], dtype=np.float64
        )
    return np.asarray(value, dtype=np.complex128)


async def mcp_setup(
    bridge: Bridge,
    *,
    backend: str = "threads",
    session_args: dict | None = None,
    cell: np.ndarray = FCC_CELL,
    positions: np.ndarray = FCC_POSITIONS,
    kb_strategy: str = "box_uniform",
    with_cache: bool = True,
    with_vloc_lr: bool = True,
) -> dict:
    """纯 MCP 前备链，返回后续原语所需句柄与标量（无 session 私有调用）。"""
    upf = ok(await bridge.call("read_upf", path=str(PP_PATH)), "read_upf")
    upf_ref = str(upf["handles"]["artifact"])
    species = upf["diagnostics"]
    natom = int(positions.shape[0])
    charges = [float(species["z_valence"])] * natom
    angular_species = [int(value) for value in species["angular_momenta"]]
    # 盒策略限 use_nlcc=False：presence 必须全 0（即使 UPF 带 NLCC 芯也不激活）。
    presence = [0]
    volume = float(abs(np.linalg.det(cell)))

    kmesh = ok(
        await bridge.call("make_mp_kmesh", cell=cell.tolist(), divisions=[1, 1, 1]),
        "make_mp_kmesh",
    )
    k_cart = kmesh["data"]["k_cart"]
    kweights = kmesh["data"]["weights"]
    vnn = ok(
        await bridge.call(
            "calc_vnn",
            cell=cell.tolist(),
            atom_positions=positions.tolist(),
            charges=charges,
            cutoff_rho_hartree=4.0 * CUTOFF,
        ),
        "calc_vnn",
    )
    ewald = float(vnn["data"])
    alpha = float(vnn["diagnostics"]["alpha"])

    opened = ok(
        await bridge.call("init_session", backend=backend, **(session_args or {"n_threads": 1})),
        "init_session",
    )
    session_id = str(opened["context"]["session_id"])
    ok(
        await bridge.call(
            "setup",
            session_id=session_id,
            lattice=cell.ravel().tolist(),
            cutoff=CUTOFF,
            k_cart=k_cart,
        ),
        "setup",
    )
    ok(
        await bridge.call(
            "allocate_eigensolve", session_id=session_id, nband=NBAND, expansion_factor=2
        ),
        "allocate_eigensolve",
    )
    ok(
        await bridge.call(
            "allocate_kb",
            session_id=session_id,
            angular_momenta=angular_species * natom,
            natom=1,
        ),
        "allocate_kb",
    )
    ok(await bridge.call("allocate_rho", session_id=session_id), "allocate_rho")
    ok(await bridge.call("allocate_potential", session_id=session_id), "allocate_potential")
    ok(
        await bridge.call(
            "allocate_forces",
            session_id=session_id,
            natom=natom,
            angular_by_species=[angular_species],
            radial_sizes=[int(species["mesh_size"])],
            presence=presence,
            species_index=[0] * natom,
            cutoff_rho_hartree=4.0 * CUTOFF,
        ),
        "allocate_forces",
    )
    ok(
        await bridge.call(
            "set_positions_charges",
            session_id=session_id,
            positions=positions.tolist(),
            charges=charges,
        ),
        "set_positions_charges",
    )
    ok(
        await bridge.call("init_pwproj_tables", session_id=session_id, pseudopotential=upf_ref),
        "init_pwproj_tables",
    )
    ok(
        await bridge.call("allocate_stress", session_id=session_id, alpha=alpha),
        "allocate_stress",
    )
    ok(
        await bridge.call(
            "init_kbproj_vloc_core_tables", session_id=session_id, pseudopotential=upf_ref
        ),
        "init_kbproj_vloc_core_tables",
    )
    ok(
        await bridge.call(
            "init_gplusk_ekin_kb",
            session_id=session_id,
            pseudopotential=upf_ref,
            species_index=[0] * natom,
            positions=positions.tolist(),
            k_cart=k_cart,
        ),
        "init_gplusk_ekin_kb",
    )
    atomic = ok(
        await bridge.call(
            "init_rho_from_atomic",
            session_id=session_id,
            pseudopotential=upf_ref,
            species_index=[0] * natom,
            positions=positions.tolist(),
        ),
        "init_rho_from_atomic",
    )
    rho_in = str(atomic["handles"]["rho_in"])
    ok(await bridge.call("init_wfc", session_id=session_id, ik=0, nband=NBAND), "init_wfc")

    spherical = kb_strategy == "box_spherical"
    ok(
        await bridge.call(
            "allocate_boxes",
            session_id=session_id,
            rc_by_species=[RC],
            eta=ETA,
            spherical_radial_order=SPHERICAL_ORDERS[0] if spherical else None,
            spherical_angular_order=SPHERICAL_ORDERS[1] if spherical else None,
        ),
        "allocate_boxes",
    )
    if with_cache:
        ok(
            await bridge.call("init_box_cache", session_id=session_id, pseudopotential=upf_ref),
            "init_box_cache",
        )
    ok(
        await bridge.call(
            "calc_vh_vloc_vxc",
            session_id=session_id,
            rho_val_grid=rho_in,
            pseudopotential=upf_ref,
            species_index=[0] * natom,
            positions=positions.tolist(),
        ),
        "calc_vh_vloc_vxc",
    )
    ok(await bridge.call("potential_grid", session_id=session_id), "potential_grid")
    if with_cache and with_vloc_lr:
        ok(await bridge.call("init_vloc_lr_g", session_id=session_id, method="mask"), "init_vloc_lr_g")

    return {
        "session_id": session_id,
        "upf_ref": upf_ref,
        "cell": cell,
        "positions": positions,
        "charges": charges,
        "kweights": kweights,
        "ewald": ewald,
        "alpha": alpha,
        "volume": volume,
        "natom": natom,
        "angular_species": angular_species,
        "presence": presence,
        "species_index": [0] * natom,
        "rho_in": rho_in,
    }


async def mcp_box_evaluate(bridge: Bridge, ctx: dict, *, kb_strategy: str) -> dict:
    """盒策略评估链：hpsi → eigensolve → 占据/密度 → 势 → E/F/S。"""
    sid = ctx["session_id"]
    positions = ctx["positions"].tolist()
    species_index = ctx["species_index"]

    hpsi = ok(
        await bridge.call("hpsi", session_id=sid, strategy="box", kb_strategy=kb_strategy),
        "hpsi(strategy=box)",
    )
    eig = ok(
        await bridge.call("eigensolve", session_id=sid, strategy="box", kb_strategy=kb_strategy),
        "eigensolve(strategy=box)",
    )
    occ = ok(
        await bridge.call(
            "calc_occupation",
            session_id=sid,
            kweights=ctx["kweights"],
            n_electrons=sum(ctx["charges"]),
            sigma=0.0,
            evals_by_k=[field_arg(eig, "evals")],
        ),
        "calc_occupation",
    )
    occ_ref = str(occ["handles"]["occupation"])
    accumulated = ok(
        await bridge.call(
            "accumulate_rho",
            session_id=sid,
            occupations_by_k=occ_ref,
            kweights=ctx["kweights"],
        ),
        "accumulate_rho",
    )
    rho_out = str(accumulated["handles"]["rho_out"])
    ok(
        await bridge.call("push_field", session_id=sid, field="rho_grid", data=rho_out),
        "push_field",
    )
    ok(
        await bridge.call(
            "calc_vh_vloc_vxc",
            session_id=sid,
            rho_val_grid=rho_out,
            pseudopotential=ctx["upf_ref"],
            species_index=species_index,
            positions=positions,
        ),
        "calc_vh_vloc_vxc",
    )
    ok(await bridge.call("potential_grid", session_id=sid), "potential_grid")
    lr = ok(await bridge.call("init_vloc_lr_g", session_id=sid, method="mask"), "init_vloc_lr_g")

    energy = ok(
        await bridge.call(
            "calc_energy",
            session_id=sid,
            occupations_by_k=occ_ref,
            kweights=ctx["kweights"],
            ewald_energy=ctx["ewald"],
            entropy=float(occ["data"]["entropy"]),
            smearing_sigma=0.0,
            number_of_bands=occ["data"]["number_of_bands"],
            strategy="box",
            kb_strategy=kb_strategy,
        ),
        "calc_energy(strategy=box)",
    )
    forces = ok(
        await bridge.call(
            "forces",
            session_id=sid,
            species_index=species_index,
            angular_by_species=[ctx["angular_species"]],
            presence=ctx["presence"],
            occupations_by_k=occ_ref,
            kweights=ctx["kweights"],
            alpha=ctx["alpha"],
            strategy="box",
            kb_strategy=kb_strategy,
        ),
        "forces(strategy=box)",
    )
    stress = ok(
        await bridge.call(
            "calc_stress",
            session_id=sid,
            occupations=occ_ref,
            kweights=ctx["kweights"],
            energies=energy["data"],
            angular_by_species=[ctx["angular_species"]],
            pseudopotential=ctx["upf_ref"],
            positions=positions,
            charges=ctx["charges"],
            cutoff_rho_hartree=4.0 * CUTOFF,
            use_nlcc=False,
            strategy="box",
            kb_strategy=kb_strategy,
        ),
        "calc_stress(strategy=box)",
    )
    return {
        "hpsi": hpsi,
        "eig": eig,
        "occupation": occ_ref,
        "rho_out": rho_out,
        "vloc_lr": lr,
        "energy": energy,
        "forces": forces,
        "stress": stress,
        "entropy": float(occ["data"]["entropy"]),
        "number_of_bands": occ["data"]["number_of_bands"],
    }


def _session_parity(ctx: dict, ev: dict, *, kb_strategy: str) -> dict:
    """同一会话、同一参数下直接调公开 ``adm.session`` 接口对拍。"""
    sid = ctx["session_id"]
    session = get_session(sid)
    # prep 句柄是逐 k ragged 列表，reshape(-1) 还原单 k 一维占据（与 MCP 侧 occupations_of 同口径）。
    occ = resolve(ev["occupation"], sid).reshape(-1)
    kw = np.asarray(ctx["kweights"], dtype=np.float64)
    energy = calc_energy(
        session,
        [occ],
        kw,
        ctx["ewald"],
        entropy=ev["entropy"],
        smearing_sigma=0.0,
        number_of_bands=ev["number_of_bands"],
        strategy="box",
        kb_strategy=kb_strategy,
    )
    _status, force = session.forces(
        np.asarray(ctx["species_index"], dtype=np.int32),
        [np.asarray(ctx["angular_species"], dtype=np.int32)],
        np.asarray(ctx["presence"], dtype=np.uint8),
        [occ],
        kw,
        float(ctx["alpha"]),
        strategy="box",
        kb_strategy=kb_strategy,
    )
    ewald = ewald_reference(
        ctx["cell"],
        ctx["positions"],
        np.asarray(ctx["charges"], dtype=np.float64),
        4.0 * CUTOFF,
        ctx["volume"],
        alpha=float(session.stress_alpha),
    )
    stress = calc_stress(
        session,
        [occ],
        kw,
        {str(key): float(value) for key, value in ev["energy"]["data"].items()},
        [np.asarray(ctx["angular_species"], dtype=np.int32)],
        ewald=ewald,
        use_nlcc=False,
        strategy="box",
        kb_strategy=kb_strategy,
    )
    return {"energy": energy, "forces": np.asarray(force), "stress": np.asarray(stress)}


async def box_e2e(
    bridge: Bridge,
    *,
    backend: str,
    session_args: dict,
    cell: np.ndarray,
    positions: np.ndarray,
    kb_strategy: str,
) -> dict:
    ctx = await mcp_setup(
        bridge,
        backend=backend,
        session_args=session_args,
        cell=cell,
        positions=positions,
        kb_strategy=kb_strategy,
    )
    sid = ctx["session_id"]
    ev = await mcp_box_evaluate(bridge, ctx, kb_strategy=kb_strategy)
    hpsi_payload = field_arg(ev["hpsi"], "hpsi_apply")
    hpsi_apply = (
        _complex_payload(hpsi_payload)
        if isinstance(hpsi_payload, dict)
        else np.asarray(get_session(sid).hpsi_apply(0), dtype=np.complex128)
    )
    assert np.all(np.isfinite(hpsi_apply)) and np.any(np.abs(hpsi_apply) > 0.0)
    force = np.asarray(ev["forces"]["data"]["forces"], dtype=np.float64)
    stress = np.asarray(ev["stress"]["data"]["stress"], dtype=np.float64)
    assert np.all(np.isfinite(force)) and np.any(np.abs(force) > 0.0)
    assert stress.shape == (3, 3) and np.all(np.isfinite(stress))
    assert np.allclose(stress, stress.T, atol=1e-12)

    ref = _session_parity(ctx, ev, kb_strategy=kb_strategy)
    energy_err = max(
        abs(float(ev["energy"]["data"][key]) - float(value))
        for key, value in ref["energy"].items()
        if key in ev["energy"]["data"]
    )
    assert energy_err <= 1e-12, energy_err
    force_err = float(np.max(np.abs(force - ref["forces"])))
    stress_err = float(np.max(np.abs(stress - ref["stress"])))
    assert force_err <= 1e-12, force_err
    assert stress_err <= 1e-12, stress_err

    common = dict(
        session_id=sid,
        occupations_by_k=ev["occupation"],
        kweights=ctx["kweights"],
        ewald_energy=ctx["ewald"],
        entropy=ev["entropy"],
        number_of_bands=ev["number_of_bands"],
    )
    default_energy = ok(await bridge.call("calc_energy", **common), "calc_energy(default)")
    explicit_energy = ok(
        await bridge.call("calc_energy", **common, strategy="canonical", kb_strategy="box_uniform"),
        "calc_energy(canonical)",
    )
    assert default_energy["data"] == explicit_energy["data"]
    return {
        "energy_err": energy_err,
        "force_err": force_err,
        "stress_err": stress_err,
        "force_max": float(np.max(np.abs(force))),
    }


