"""wave-22/B8 盒原语 MCP tool 测试共享 helper（唯一命名，避免 sibling 裸名碰撞）."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm)

from adm.io import read_upf
from adm.mcp._registry import default_registry
from adm.mcp.server import build_server
from adm.mcp._values import resolve_array
from adm.session import (
    init_box_cache,
    init_box_fft,
    init_box_spectral,
    init_pwproj_tables,
)
from fastmcp import Client
from mcp_server_cases import Bridge

REPO_ROOT = Path(__file__).resolve().parents[3]
SI_PP = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITION = np.array([[4.0, 4.0, 4.0]])
BOX_TOOLS = (
    "upload_wave_to_boxes",
    "accumulate_boxes_to_grid",
    "box_fft_to_g",
    "box_fft_g_to_boxes",
    "spread_g_to_boxes",
    "gather_boxes_to_g",
)


def run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def complex_payload(array: np.ndarray) -> dict:
    values = np.asarray(array, dtype=np.complex128)
    return {"real": values.real.tolist(), "imag": values.imag.tolist()}


def record_complex(record: dict, slot: str, session_id: str) -> np.ndarray:
    """从 tool 返回取复数数组：小输出内联还原，大输出经既有槽句柄 ``resolve_array`` 读回。"""
    assert "error" not in record, record.get("error")
    payload = (record.get("data") or {}).get(slot)
    if payload is not None:
        return np.asarray(payload["real"], dtype=np.float64) + 1j * np.asarray(
            payload["imag"], dtype=np.float64
        )
    handle = record["handles"][slot]
    return np.asarray(resolve_array(handle, session_id))


def angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


async def open_box_session(
    *,
    refine: int = 1,
    fft: bool = False,
    spectral_width: int | None = None,
    cache: bool = True,
    nband: int = 6,
) -> dict:
    """MCP ``init_session`` + setup/分配（MCP）→ session 原语备料（pwproj 表/盒缓存/FFT/NUFFT）。"""
    upf = read_upf(SI_PP)
    angular_mom = angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        await bridge.call(
            "setup",
            session_id=session_id,
            lattice=(np.eye(3) * LATTICE).ravel().tolist(),
            cutoff=CUTOFF,
            k_cart=[[0.0, 0.0, 0.0]],
        )
        await bridge.call(
            "allocate_eigensolve", session_id=session_id, nband=nband, expansion_factor=2
        )
        await bridge.call(
            "allocate_kb", session_id=session_id, angular_momenta=angular_mom.tolist(), natom=1
        )
        await bridge.call(
            "allocate_forces",
            session_id=session_id,
            natom=1,
            angular_by_species=[angular_mom.tolist()],
            radial_sizes=[nmesh],
            presence=[0],
            species_index=[0],
            cutoff_rho_hartree=4.0,
        )
        await bridge.call(
            "set_positions_charges",
            session_id=session_id,
            positions=POSITION.tolist(),
            charges=[4.0],
        )
        session = default_registry().get(session_id)
        init_pwproj_tables(session, [upf])
        await bridge.call(
            "allocate_boxes",
            session_id=session_id,
            rc_by_species=[RC],
            eta=ETA,
            box_refine_by_species=[refine] if refine != 1 else None,
        )
        if cache:
            init_box_cache(session, [upf])
        if fft:
            init_box_fft(session)
        if spectral_width is not None:
            init_box_spectral(session, int(spectral_width))
        reciprocal = 2.0 * np.pi * np.linalg.inv(np.eye(3) * LATTICE).T
        triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
        session.push_g_shifted(0, triples @ reciprocal)
        return {
            "session_id": session_id,
            "session": session,
            "upf": upf,
            "boxes": dict(session.boxes_descriptor()),
        }


def random_batch(session: object, nbands: int, seed: int) -> np.ndarray:
    ng = int(np.asarray(session.map_wave(0).g_miller_index).reshape(-1, 3).shape[0])
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng)), dtype=np.complex128
    )
