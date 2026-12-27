"""MCP 层性能时间维观测的**只读数据源**（ADR-0075 D7.3）：只读既有写点/版本/计数器/描述符。

数据源全部是既有设施（ADR-0072）：``wfc_version_of`` / ``potential_version_of`` /
``_vloc_g_fingerprint`` / 势组驻留槽 hits/misses / 公开描述符里的构建与 iFFT 计数 /
``boxes_descriptor()``。本模块**不建槽、不算新量、不改物理态**，供 :mod:`.observe` 的只读
observer 使用（包内分工：sources = 读源；observe = observer；render = SVG/HTML）。
"""

from __future__ import annotations

import json

from adm.session import _potential_group, _psinkr

__all__ = [
    "_boxes_snapshot",
    "_build_counter",
    "_build_kind",
    "_counts",
    "_ifft_count",
    "_impl_of",
    "_npt",
    "_potential_version",
    "_slot_counts",
    "_vloc_fingerprint",
    "_wfc_version",
]



def _impl_of(session: object) -> object:
    return getattr(session, "_impl", session)  # facade → backend 实现对象


def _ctx_of(session: object) -> object | None:
    return getattr(_impl_of(session), "_context", None)  # threads 轨 CpuCalculationContext


def _npt(session: object) -> int:
    try:
        return int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - 只读观测永不打断原语
        return 0


def _wfc_version(session: object, ik: int = 0) -> int:
    try:
        return int(_psinkr.wfc_version_of(_impl_of(session), int(ik)))
    except Exception:  # noqa: BLE001
        return 0


def _potential_version(session: object, field: str) -> int | None:
    try:
        return _potential_group.potential_version_of(_impl_of(session), field)
    except Exception:  # noqa: BLE001
        return None


def _vloc_fingerprint(session: object) -> object:
    return getattr(_impl_of(session), "_vloc_g_fingerprint", None)


def _context_count(session: object, name: str) -> int:
    context = _ctx_of(session)
    return int(getattr(context, name, 0)) if context is not None else 0


def _descriptor_count(session: object, method: str, key: str, fallback: str) -> int:
    """既有公开描述符里的构建/刷新计数（三轨同源、只读；缺描述符回落 context 计数）。"""
    try:
        return int(getattr(session, method)()[key])  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - 只读观测永不打断原语
        return _context_count(session, fallback)


def _ifft_count(session: object) -> int:
    """psinkr 既有 iFFT 计数（threads = context.psinkr_refresh_count / mpi = state.ifft_count /
    gpu = ``_gpu/psinkr.py`` ``psinkr_descriptor["ifft_count"]``；描述符路径三轨通用）。"""
    return _descriptor_count(session, "psinkr_descriptor", "ifft_count", "psinkr_refresh_count")


def _build_counter(session: object, counter: str) -> int:
    """context build_count 计数器读取（盒缓存两计数器走描述符，球表/rank/vloc_lr 走既有源）。"""
    if counter == "box_spline_build_count":
        return _descriptor_count(session, "box_cache_descriptor", "spline_build_count", counter)
    if counter == "box_table_build_count":
        return _descriptor_count(session, "box_cache_descriptor", "table_build_count", counter)
    if counter == "box_rank_build_count":
        return _descriptor_count(session, "box_rank_descriptor", "build_count", counter)
    if counter == "vloc_lr_build_count":
        return _descriptor_count(session, "vloc_lr_g_descriptor", "build_count", counter)
    return _context_count(session, counter)


def _slot_counts(session: object) -> tuple[int, int]:
    """势组驻留槽既有计数 ``(hits, misses)``（ADR-0074；未建槽即 ``(0, 0)``，不建槽）。"""
    state = getattr(_impl_of(session), _potential_group._SLOT_ATTR, None)
    if not isinstance(state, dict):
        return 0, 0
    return int(state.get("hits", 0)), int(state.get("misses", 0))


def _boxes_snapshot(session: object) -> str | None:
    """公开盒几何描述符快照（既有指纹/声明元数据；缺槽即 ``None``）。"""
    try:
        descriptor = session.boxes_descriptor()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    keys = ("nbox", "rc", "eta", "mesh_shape", "positions_fingerprint", "spherical_grid", "fields")
    try:
        return json.dumps({key: descriptor.get(key) for key in keys}, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001
        return str(descriptor)


def _build_kind(before: int, after: int) -> str:
    if before == 0 and after > 0:
        return "alloc"
    return "refresh" if after > before else "reuse-hit"


def _counts(events: list[dict], key: str = "buffer") -> dict[str, int]:
    out: dict[str, int] = {}
    for event in events:
        out[str(event[key])] = out.get(str(event[key]), 0) + 1
    return out
