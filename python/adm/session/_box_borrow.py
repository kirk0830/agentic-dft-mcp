"""力/应力局域项对能量驻留场的**单一**会话槽借用（R2b，ADR-0077 D7.2 复用裁决）。

**一句话**：能量侧 ``calc_vh_vloc_vxc`` 已驻留 ``rho_g()``（倒空间密度）与 ``vxc_grid()``（实空间
XC 势）；力/应力的局域 HF / NLCC 项**直借能量驻留场**（``get_or_gather(session, kind)``，力/应力
共消费同一实现，禁 per-caller 专用版）：

- ``kind="rho"``：直返 ``session.rho_g()`` 只读 view（density G 行序、``/npt`` 归一，``_staging``
  全局 FFT 精确驻留）——**零 gather 零 FFT**。
- ``kind="vxc"``：miss 时 ``fft_grid_to_g(驻留 vxc_grid)`` 一次（取 ``density_g_rows`` 行，同
  已删的旧 v_xc(G) 重算口径）＋存槽；box 力 NLCC 首次 FFT、应力 NLCC 同代共借（slot 同键）。
  **前置核验**（token 含 rho_core 同代条件）：驻留 ``vxc_grid = v_xc(ρ_val + ρ_core/nspin)``
  （``_staging.py:586/:622``），只有 ``nspin=1``、能量侧同代喂同一 ``rho_core_grid`` 且
  ``xc=lda_pz`` 时才与应力所需 ``v_xc(ρ_val + ρ_core)`` 同值可借；前置不满足 ⇒ 单一 fallback
  重算 ``v_xc(ρ_val + ρ_core)`` + FFT（取代已删的旧重算路，非共存第二实现）。
  **约定（I55c）**：⑦ 的 ``v_xc(ρ_val + ρ_core) ≡ LDA-PZ`` 是 oracle
  ``adm.scf.stress_analytic._vxc_in_g`` 约定（非实现偏差）；pbe/nspin2 组合已在应力 staging
  入口显式拒，泛函跟随路线见 future-plans FP-04（未来 ADR）。本 fallback 仅 host 轨；GPU 非
  resident 不再 host 重算（``_vxc_compute`` 显式拒并指路 ``fill_vxc_g``）。

**按能力分轨（ADR-0078 D4，单一入口禁 per-caller）**：``_slot_enabled`` 服务 threads / mpi /
gpu 三轨；``_track(owner)`` 决定返回值驻留侧——threads/mpi 返 host numpy 驻留视图，gpu 返
**device cupy 数组**：``rho`` 直取 ``workspace.array("rho_g")`` 零拷贝 device view（零 gather
零 FFT 零 device→host 快照）；``vxc`` resident 时 device 驻留 ``vxc_grid`` 一次 cuFFT
（``adm.scf.planewave_gpu.fft_grid_to_g``，GPU 恒等行序免 scatter），hit 零 FFT；GPU 非
resident（rho_core 同代条件不满足）诚实拒并指路 GPU 应力 staging 统一实现
``_gpu/stress_staging.py fill_vxc_g``（I55c）。
GPU 写点版本与 CPU 同一事件化口径：``positions_version``（``push_positions``）、
``potential_version_of(..., "vxc")``（``push_vxc_grid`` 内容变化才 bump）、密度代际
（facade ``_bump_density_generation``）与 vxc meta（共享 ``_staging.calc_vh_vloc_vxc`` 的
``_record_vxc_meta``）均在 GPU 轨同样生效；``setup``/``clean``/``allocate_potential`` 同位
作废版本槽防 ABA。未知轨不建槽（每元年构建，数值不变）。

**owner 与槽形态（沿 C14 ``_potential_group`` 先例）**：槽 owner = Python impl dict（``_SLOT_ATTR``：
``{entry, hits, misses, refused, peak_retained_bytes}``）。token 全标量/串（密度代际
``_guard_state["generation"]``＋vxc 写点版本＋vxc meta＋``positions_version``＋``s2_key``＋G 批
rows id＋track＋rho_core 同代条件）；键 mismatch ⇒ **删旧 entry**（版本切换即删不保留历史）＋
重取/重算。预算 ``2×ng×16B``（rho_g + vxc_g 各 ``(ng,)`` complex128 的逻辑字节；GPU 轨即 device
字节），超预算拒绝缓存/降级，峰值计数法记账。descriptor 只报元数据/计数/字节，不触发构建/守卫。
``setup``/``clean``/``close``（``_reset_vxc_guard``）同位作废槽，防 ABA。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from adm.scf import planewave_gpu
from adm.scf.planewave import fft_grid_to_g
from adm.scf.potential import calc_exc_vxc_lda_pz

from ._box_cache import _DESCRIPTOR_ATTR
from ._boxes.geometry import positions_version_of
from ._layout import density_g_rows, density_rows, gather_rows, mesh_point_count
from ._potential_group import potential_version_of
from ._stress import _guard_state

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "borrow_budget_bytes",
    "box_borrow_descriptor",
    "core_digest",
    "get_or_gather",
    "reset_borrow_slot",
]

#: 会话级借用槽（owner = impl，dict；``None`` = 未接线/已作废；reset 置 ``None``）。
_SLOT_ATTR = "_box_borrow_slot"
#: 单字段每 G 点字节：``rho_g``/``vxc_g`` 各 complex128 = 16 B。
_FIELD_BYTES_PER_POINT = 16
#: 一个 entry 最多两字段（rho_g + vxc_g）⇒ 预算 ``2×ng×16B``。
_FIELDS_PER_ENTRY = 2
#: 支持的借用档（标量枚举）。
KINDS = ("rho", "vxc")


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _slot_enabled(owner: object) -> bool:
    """会话槽服务 threads / mpi / gpu 三轨（未知轨不建槽，回退每元年构建，数值不变）。"""
    return _track(owner) in ("threads", "mpi", "gpu")


def _device_track(owner: object) -> bool:
    """GPU 轨（cupy device 槽；ADR-0078 D4 device 分轨）。"""
    return _track(owner) == "gpu"


def _g_count(owner: object) -> int:
    """density G 行数 ``ng``（fullmesh ⇒ ``npt``；线程/MPI impl 均暴露网格维）。"""
    return (
        int(getattr(owner, "ngrid_x", 0) or 0)
        * int(getattr(owner, "ngrid_y", 0) or 0)
        * int(getattr(owner, "ngrid_z", 0) or 0)
    )


def core_digest(rho_core_grid: object) -> str | None:
    """芯密度内容摘要（``None`` = 未喂 core，语义与 ``core=0`` 不同；小串，不存数组）。"""
    if rho_core_grid is None:
        return None
    data = np.ascontiguousarray(np.asarray(rho_core_grid, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(data.shape).encode("ascii"))
    digest.update(memoryview(data).cast("B"))  # 零拷贝读字节（不产生 npt 临时副本）
    return digest.hexdigest()


# ---- token（全标量/串；零每元年全表哈希） --------------------------------------------------


def _rows_token(session: object, owner: object) -> tuple[object, ...]:
    """G 批 rows 身份（有布局缓存用缓存数组 id；MPI 布局对象 id + ng）。"""
    for host in (session, owner):
        cache = getattr(host, "_layout_cache", None)
        if not isinstance(cache, dict):
            cache = getattr(host, "_bridge_cache", None)
        if isinstance(cache, dict) and cache.get("density_g_rows") is not None:
            rows = cache["density_g_rows"]
            return ("rows", id(rows), int(np.asarray(rows).size))
    layout = getattr(owner, "_layout_cache", None)
    return ("layout", id(layout), _g_count(owner))


def _s2_key(owner: object) -> int | None:
    """盒缓存描述符 ``s2_key``（未 allocate_boxes/init_box_cache ⇒ ``None``，不触发守卫）。"""
    descriptor = getattr(owner, _DESCRIPTOR_ATTR, None)
    if isinstance(descriptor, dict) and "s2_key" in descriptor:
        return int(descriptor["s2_key"])
    return None


def _meta_token(meta: object) -> tuple[object, ...] | None:
    if not isinstance(meta, dict):
        return None
    return (
        int(meta.get("nspin", 1)),
        meta.get("spin_index"),
        int(meta.get("generation", -1)),
        bool(meta.get("averaged", False)),
        meta.get("core"),
        meta.get("xc"),
    )


def _base_token(session: object, owner: object) -> tuple[object, ...]:
    state = _guard_state(session)
    generation = None if state is None else int(state["generation"])
    meta = None if state is None else state.get("meta")
    return (
        _track(owner),
        generation,
        potential_version_of(owner, "vxc"),
        positions_version_of(owner),
        _s2_key(owner),
        _rows_token(session, owner),
        _meta_token(meta),
    )


def _core_key(session: object, rho_core_grid: object) -> object:
    """rho_core 同代条件：满足 ⇒ ``"resident"``（与力共享驻留 vxc_grid FFT 场）；否则重算键。

    驻留可借仅限 ``nspin=1`` + ``xc=lda_pz`` + 同代同芯：⑦ 的 ``v_xc(ρ_val+ρ_core)`` 恒
    LDA-PZ 是 oracle ``stress_analytic._vxc_in_g`` 约定（I55c）；pbe/nspin2 组合已在应力
    staging 入口拒（泛函跟随 = future-plans FP-04 未来 ADR）。
    """
    if rho_core_grid is None:
        return "resident"
    digest = core_digest(rho_core_grid)
    state = _guard_state(session)
    meta = None if state is None else state.get("meta")
    if (
        isinstance(meta, dict)
        and int(meta.get("nspin", 1)) == 1
        and meta.get("core") == digest
        and str(meta.get("xc")) == "lda_pz"
        and int(meta.get("generation", -1)) == int(state["generation"])
    ):
        return "resident"
    return ("recompute", digest)


def _token(session: object, owner: object, core_key: object) -> tuple[object, ...]:
    return (*_base_token(session, owner), core_key)


# ---- 会话槽：查找 / 存储 / 预算 / 计数 ----------------------------------------------------


def borrow_budget_bytes(session: object) -> int:
    """预算上限 = rho_g + vxc_g 两字段（``2×ng×16B``）。"""
    return _FIELDS_PER_ENTRY * _FIELD_BYTES_PER_POINT * _g_count(_owner(session))


def _state(owner: object) -> dict[str, object]:
    state = getattr(owner, _SLOT_ATTR, None)
    if not isinstance(state, dict):
        state = {
            "entry": None,
            "hits": 0,
            "misses": 0,
            "refused": 0,
            "peak_retained_bytes": 0,
        }
        setattr(owner, _SLOT_ATTR, state)
    return state


def reset_borrow_slot(session: object) -> None:
    """``setup``/``clean``/``close`` 同位作废槽（entry + 计数全清，防 ABA）。"""
    setattr(_owner(session), _SLOT_ATTR, None)


def _store_field(
    session: object,
    owner: object,
    state: dict[str, object],
    entry: dict[str, object] | None,
    key: tuple[object, ...],
    field: str,
    value: object,
) -> None:
    """存字段（单 entry）；超预算拒绝缓存/降级；峰值按计数法记账。"""
    if entry is None:
        entry = {"key": key, "rho_g": None, "vxc_g": None, "bytes": 0}
    retained = int(entry["bytes"]) + _FIELD_BYTES_PER_POINT * _g_count(owner)
    if retained > borrow_budget_bytes(session):
        state["refused"] = int(state["refused"]) + 1
        state["entry"] = None
        return
    entry[field] = value
    entry["bytes"] = retained
    state["entry"] = entry
    state["peak_retained_bytes"] = max(int(state["peak_retained_bytes"]), retained)


def _get_field(
    session: object,
    owner: object,
    key: tuple[object, ...],
    field: str,
    compute: object,
) -> object:
    """同键 hit 借；键 mismatch 删旧 entry 再算；预算拒存仍返回本次值。"""
    if not _slot_enabled(owner):
        return compute()  # type: ignore[operator]
    state = _state(owner)
    entry = state.get("entry")
    if isinstance(entry, dict) and int(entry["bytes"]) > borrow_budget_bytes(session):
        state["entry"] = None
        entry = None
    if isinstance(entry, dict) and entry["key"] == key and entry.get(field) is not None:
        state["hits"] = int(state["hits"]) + 1
        return entry[field]
    state["misses"] = int(state["misses"]) + 1
    if isinstance(entry, dict) and entry["key"] != key:
        state["entry"] = None
        entry = None
    value = compute()  # type: ignore[operator]
    _store_field(session, owner, state, entry, key, field, value)
    return value


# ---- 场构建：rho 直借 view；vxc 一次 FFT / 单一 fallback ------------------------------------


def _grid_shape(session: object) -> tuple[int, int, int]:
    return (
        int(getattr(session, "ngrid_x")),
        int(getattr(session, "ngrid_y")),
        int(getattr(session, "ngrid_z")),
    )


def _rho_view(session: object) -> NDArray[np.complex128]:
    """直返驻留 ``rho_g()`` 只读 view（density G 行序，零 gather 零 FFT）。"""
    view = np.asarray(session.rho_g(), dtype=np.complex128)  # type: ignore[attr-defined]
    view.setflags(write=False)
    return view


def _g_rows_field(session: object, grid_c: NDArray[np.float64]) -> NDArray[np.complex128]:
    spectrum = np.asarray(fft_grid_to_g(grid_c, _grid_shape(session)), dtype=np.complex128)
    rows = density_g_rows(session)
    return np.ascontiguousarray(spectrum[rows], dtype=np.complex128)


def _vxc_from_resident(session: object) -> NDArray[np.complex128]:
    slab = np.asarray(session.vxc_grid(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    grid_c = gather_rows(slab, density_rows(session))
    return _g_rows_field(session, grid_c)


def _vxc_fallback(session: object, rho_core_grid: object) -> NDArray[np.complex128]:
    """host 轨单一 fallback：``v_xc(ρ_val + ρ_core)`` + FFT（取代已删的旧重算路）。

    与 oracle ``stress_analytic._vxc_in_g`` 同式：⑦ 的 ``v_xc`` 恒 LDA-PZ 是约定（I55c）；
    pbe/nspin2 组合已在应力 staging 入口拒（泛函跟随 = FP-04 未来 ADR）。
    """
    real_rows = density_rows(session)
    valence = gather_rows(
        np.asarray(session.rho_grid(), dtype=np.float64), real_rows  # type: ignore[attr-defined]
    )
    total = valence + np.asarray(rho_core_grid, dtype=np.float64)
    _, vxc_grid = calc_exc_vxc_lda_pz(total)
    return _g_rows_field(session, np.asarray(vxc_grid, dtype=np.float64))


# ---- GPU device 支（ADR-0078 D4：device 槽 / device PZ＋cuFFT 一次 / 零快照） ------------------


def _rho_device_view(owner: object) -> object:
    """GPU 轨 rho 直取 ``workspace.array("rho_g")`` 零拷贝 device view（零 gather 零 FFT 零快照）。

    GPU 恒等行序（``_gpu/layout.py:16-20``）⇒ 驻留 ``rho_g`` 即 density G 行序，免
    ``scatter_rows``/``gather_rows``；cupy ndarray 无 writeable 标志（返回 view 不与槽同对象，
    共享同一 device 指针）——只读由契约约定。
    """
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    return workspace.array("rho_g").view()


def _vxc_device_fft_grid(owner: object, grid_c: object) -> object:
    """device 实空间场 → G 空间（cuFFT 一次；GPU 恒等行序，免取行/散射）。"""
    return planewave_gpu.fft_grid_to_g(grid_c, _grid_shape(owner))


def _vxc_device_from_resident(owner: object) -> object:
    """借驻留 ``vxc_grid`` device 槽一次 cuFFT（同一 FFT 源：``planewave_gpu``）。"""
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    return _vxc_device_fft_grid(owner, workspace.array("vxc_grid"))


def _rho_compute(session: object, owner: object) -> object:
    """rho 档构建（按轨分派：gpu device 直取 / 其余 host 驻留 view）。"""
    return _rho_device_view(owner) if _device_track(owner) else _rho_view(session)


def _vxc_compute(
    session: object, owner: object, core_key: object, rho_core_grid: object
) -> object:
    """vxc 档构建（按轨分派：gpu device resident FFT / 其余 host FFT 或 fallback）。"""
    if _device_track(owner):
        if core_key == "resident":
            return _vxc_device_from_resident(owner)
        raise NotImplementedError(
            "GPU 轨 vxc 借用在 rho_core 同代条件不满足时不再回退 host 重算（无 device→host "
            "gather）：应力 NLCC 的 v_xc(G) 请走 GPU 应力 staging 统一实现 fill_vxc_g"
            "（_gpu/stress_staging.py；I55c）"
        )
    if core_key == "resident":
        return _vxc_from_resident(session)
    return _vxc_fallback(session, rho_core_grid)


def get_or_gather(
    session: object,
    kind: str,
    *,
    rho_core_grid: object = None,
) -> NDArray[np.complex128]:
    """力/应力共消费的单一借用入口：``kind`` ∈ ``("rho", "vxc")``（threads/mpi host，gpu device）。

    - ``"rho"``：驻留 ``rho_g()`` 只读 view / GPU device 零拷贝 view（零搬）。
    - ``"vxc"``：驻留 ``vxc_grid`` 一次 FFT（GPU 为 device PZ＋cuFFT）；``rho_core_grid`` 给定且
      不满足 rho_core 同代条件时回退重算 ``v_xc(ρ_val + ρ_core) + FFT``（单一 fallback，记账）。
    """
    key_kind = str(kind)
    if key_kind not in KINDS:
        raise ValueError(f"未知借用档 {kind!r}：只支持 {', '.join(KINDS)}")
    owner = _owner(session)
    if key_kind == "rho":
        key = _token(session, owner, "resident")
        return _get_field(session, owner, key, "rho_g", lambda: _rho_compute(session, owner))  # type: ignore[return-value]
    core_key = _core_key(session, rho_core_grid)
    key = _token(session, owner, core_key)
    return _get_field(
        session,
        owner,
        key,
        "vxc_g",
        lambda: _vxc_compute(session, owner, core_key, rho_core_grid),
    )  # type: ignore[return-value]


def box_borrow_descriptor(session: object) -> dict[str, object]:
    """借用槽描述符（仅元数据/计数/字节；**不**触发构建或守卫；GPU 轨字节即 device 字节）。"""
    owner = _owner(session)
    raw = getattr(owner, _SLOT_ATTR, None)
    state = raw if isinstance(raw, dict) else {}
    entry = state.get("entry")
    ng = _g_count(owner)
    retained = int(entry["bytes"]) if isinstance(entry, dict) else 0
    fields = (
        [name for name in ("rho_g", "vxc_g") if isinstance(entry, dict) and entry.get(name) is not None]
        if isinstance(entry, dict)
        else []
    )
    return {
        "owner": "python_impl_session_slot",
        "enabled": bool(_slot_enabled(owner)),
        "device": bool(_device_track(owner)),
        "entries": 1 if isinstance(entry, dict) else 0,
        "fields": fields,
        "hits": int(state.get("hits", 0)),
        "misses": int(state.get("misses", 0)),
        "refused": int(state.get("refused", 0)),
        "field_bytes": int(_FIELD_BYTES_PER_POINT * ng),
        "retained_bytes": int(retained),
        "peak_retained_bytes": int(state.get("peak_retained_bytes", 0)),
        "budget_bytes": int(borrow_budget_bytes(session)),
        "ng": int(ng),
        "bytes_formula": "2 * 16 * ng（rho_g + vxc_g，均 (ng,) complex128）",
        "transient_note": "FFT 瞬时段构建后释放，不计入 retained/peak",
    }
