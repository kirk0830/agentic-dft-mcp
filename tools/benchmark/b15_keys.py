"""wave-23/B15 原型势版本键与小型计数辅助（bench-only，无生产状态）。

键分量消费：C5/C6a 既有写点（``vloc_g`` 摘要、``positions_version``）、C6a vloc_lr 描述符判据、
bench-only vh/vxc 内容指纹（只存 sha256 摘要，不存数组）与 bench-only vloc_lr 写版本。
"""

from __future__ import annotations

import hashlib
import json
import resource
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "B15_ATTRS",
    "array_fingerprint",
    "empty_cost",
    "empty_mpi",
    "key_components",
    "key_digest",
    "memory_snapshot",
    "owner_of",
    "unique_output_path",
]

#: bench-only 原型键状态属性（挂 owner impl；退出即清除，不留生产状态槽）。
B15_ATTRS: tuple[str, ...] = (
    "_b15_vh_fp",
    "_b15_vxc_fp",
    "_b15_vloc_lr_wversion",
)


def owner_of(session: Any) -> Any:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def memory_snapshot() -> dict[str, int]:
    """RSS / HWM 分列读数（KiB；HWM 非 live 峰、RSS 差非 memcpy 实测）。"""
    hwm_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_kb = 0
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                break
    return {"rss_kb": rss_kb, "hwm_kb": hwm_kb}


def unique_output_path(path: Path) -> Path:
    """仓外 JSON 新名禁覆盖（撞名另起 ``-runN``）。"""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for index in range(2, 100):
        candidate = path.with_name(f"{stem}-run{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"无法为 {path} 找到未占用的新文件名")


def array_fingerprint(values: Any) -> str | None:
    """内容指纹 sha256(shape 串 + C 连续字节)（复用既有 C5/C6 口径，不复制数值公式）。"""
    if values is None:
        return None
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def key_digest(components: Mapping[str, Any]) -> str:
    text = json.dumps(components, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vloc_lr_criterion(owner: Any) -> dict[str, Any] | None:
    """vloc_lr 判据分量（消费 C6a 描述符标量/串 + bench-only 写版本；不触发 fetch/守卫）。"""
    descriptor = getattr(owner, "_vloc_lr_descriptor", None)
    write_version = int(getattr(owner, "_b15_vloc_lr_wversion", 0) or 0)
    if not isinstance(descriptor, dict) and write_version == 0:
        return None
    parts: dict[str, Any] = {"bench_write_version": write_version}
    if isinstance(descriptor, dict):
        for name in (
            "key",
            "s1_key",
            "positions_version",
            "positions_fingerprint",
            "vloc_g_fingerprint",
        ):
            parts[name] = descriptor.get(name)
    return parts


def positions_criterion(owner: Any) -> dict[str, Any]:
    """positions 版本（C6a）；槽缺失时回退 O(natom) 快照内容指纹（既有 D3 口径）。"""
    versions = getattr(owner, "_positions_version", None)
    value = versions.get("positions") if isinstance(versions, dict) else None
    if value is not None:
        return {"positions_version": int(value)}
    snapshot = getattr(owner, "_positions_snapshot", None)
    return {"positions_fingerprint_fallback": array_fingerprint(snapshot)}


def key_components(
    owner: Any,
    kinds: Sequence[str],
    strategies: Sequence[str],
    ik: int,
    *,
    include_ik: bool,
) -> dict[str, Any]:
    """原型势版本键分量（kinds, strategies, vh/vxc 指纹, vloc_g 摘要, positions, vloc_lr 判据）。"""
    components: dict[str, Any] = {
        "kinds": [str(kind) for kind in kinds],
        "strategies": [str(strategy) for strategy in strategies],
        "vh_fingerprint": getattr(owner, "_b15_vh_fp", None),
        "vxc_fingerprint": getattr(owner, "_b15_vxc_fp", None),
        "vloc_g_fingerprint": getattr(owner, "_vloc_g_fingerprint", None) or "unwritten",
        **positions_criterion(owner),
        "vloc_lr": vloc_lr_criterion(owner),
    }
    if include_ik:
        components["ik"] = int(ik)
    return components


def empty_cost() -> dict[str, int]:
    """构建成本/代价计数字典（全整数计数，禁计时口径）。"""
    return {
        "scatter_calls": 0,
        "scatter_bytes": 0,
        "forward_fft_calls": 0,
        "inverse_fft_calls": 0,
        "box_rpc_calls": 0,
        "box_rpc_bytes": 0,
        "band_roundtrip_calls": 0,
        "fetch_full_read_calls": 0,
        "fetch_full_read_bytes": 0,
        "fetch_read_calls": 0,
        "fetch_read_bytes": 0,
    }


def empty_mpi() -> dict[str, Any]:
    """MPI FETCH（``_read/_refresh``）计数槽。"""
    return {
        "hooks_installed": False,
        "read_calls": 0,
        "read_bytes": 0,
        "full_grid_read_calls": 0,
        "full_grid_read_bytes": 0,
        "refresh_calls": 0,
        "refresh_read_calls": 0,
        "by_field": {},
    }
