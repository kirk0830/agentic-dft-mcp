"""布局桥：驻留视图的逐行顺序 ↔ numpy C-order 展平网格（ADR-0039 T5a）。

C++ 侧三套线性化互不相同：density 实空间与倒空间是 FFTW 的 transpose 关系，wave 球则是
按 ``ik`` 各自的行序。故 numpy 侧须按行序下标置换/散射（或零拷等价视图
``reshape(nz,ny,nx).transpose(2,1,0)``），不能对视图直接 reshape。
本模块零物理量、零分配（除散射的出缓冲），是填充与归约原语的公共底座。

方向合同（ADR-0076 D1，全库 canonical）：``density_rows``（= ``g_index_grid``）是
**C-order 行 i → slab flat 偏移**——读 slab→C-order = ``gather_rows(slot, rows)``，
写 C-order→slab = ``scatter_rows(C_order, rows, npt)``；G 空间/wave 行表方向相反
（行 j → C-order 下标），读驻留行→C-order = ``scatter_rows``，写 C-order→驻留行 = ``gather_rows``。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._threads import Session


#: 布局桥缓存槽（owner = 各 backend impl；facade 只经属性转发读写，不另存副本）。
_BRIDGE_CACHE_ATTR = "_bridge_cache"
#: 盒点 density-slab 行序缓存槽（owner = impl；键控 s2_key/几何/布局行序身份，随 setup/clean 清）。
_BOX_SLAB_CACHE_ATTR = "_box_slab_rows_cache"
#: act 作用域临时缓存槽（生命周期严格 = 一次 act：进入设、退出删；不跨 act 留存）。
_ACT_CACHE_ATTR = "_act_scope_cache"


def _cache_of(session: object) -> dict[str, Any] | None:
    """session 的布局缓存（owner = backend impl 的 ``_bridge_cache``；非 dict 视作未命中）。

    兼容旧路径：若宿主仍是 facade（``_layout_cache`` 属性转发到同一 impl 缓存）或测试假宿主
    带 dict ``_layout_cache``，同样命中；MPI impl 的 ``Layout`` 对象不是 dict ⇒ miss。
    """
    cache = getattr(session, _BRIDGE_CACHE_ATTR, None)
    if isinstance(cache, dict):
        return cache
    cache = getattr(session, "_layout_cache", None)
    return cache if isinstance(cache, dict) else None


def clear_layout_caches(session: object) -> None:
    """setup / clean / close 指纹失效：清 impl 侧布局桥缓存与盒点 slab 行序缓存。"""
    setattr(session, _BRIDGE_CACHE_ATTR, None)
    setattr(session, _BOX_SLAB_CACHE_ATTR, None)


def install_layout_cache(session: object, cache: dict[str, Any]) -> dict[str, Any]:
    """把布局桥缓存装到 impl owner 槽（``_bridge_cache``）并原样返回（facade 只留别名）。"""
    setattr(session, _BRIDGE_CACHE_ATTR, cache)
    return cache


def _act_cache_of(session: object) -> dict[str, Any] | None:
    """当前 act 作用域临时缓存；不在 act 内（或已退出）返回 ``None``。"""
    cache = getattr(session, _ACT_CACHE_ATTR, None)
    return cache if isinstance(cache, dict) else None


@contextmanager
def _act_cache(session: object) -> Any:
    """进入一次 act 的临时缓存作用域（退出即删；嵌套时恢复外层槽）。

    该缓存只保存本次 act 可复用的中间量（ψ 网格场 / ψ 盒点值等 ψ 族，键含 trial 变化量），
    生命周期严格等于一次 ``compose_hpsi`` 调用：禁止提升到整轮 SCF 或跨 act。势组带不变量
    是势版本周期（跨 act）→ 由会话级槽 :mod:`adm.session._potential_group` 承接
    （wave-23/C7，ADR-0074；已从本 act 缓存迁出，禁回退）。
    """
    sentinel = object()
    previous = getattr(session, _ACT_CACHE_ATTR, sentinel)
    cache: dict[str, Any] = {}
    setattr(session, _ACT_CACHE_ATTR, cache)
    try:
        yield cache
    finally:
        if previous is sentinel:
            if hasattr(session, _ACT_CACHE_ATTR):
                delattr(session, _ACT_CACHE_ATTR)
        else:
            setattr(session, _ACT_CACHE_ATTR, previous)


def _readonly(array: NDArray[np.generic]) -> NDArray[np.generic]:
    """缓存数组共享只读：消费方不得就地修改（需修改须显式 ``copy()``）。"""
    array.flags.writeable = False
    return array


def mesh_point_count(session: Session) -> int:
    """全网格点数 ``npt``（threads 轨 serial = 整张 FFT 网格）。"""
    return int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)


def density_rows(session: Session) -> NDArray[np.int32]:
    """C-order ``(nx,ny,nz)`` 行 ``i`` → C++ density-slab flat 偏移 ``z*nx*ny + y*nx + x``。

    ``rows[i]`` 是第 ``i`` 个 C-order 网格点（``i=(x*ny+y)*nz+z``，z 最快）在 C++ density 实空间
    slab 槽里的 flat 偏移（x 最快）。读 slab→C-order = ``gather_rows(slot, rows)``（零拷等价
    ``slot.reshape(nz,ny,nx).transpose(2,1,0)``）；写 C-order→slab = ``scatter_rows(C_order, rows,
    npt)``。setup 缓存命中即返回。
    """
    cache = _cache_of(session)
    if cache is not None and "density_rows" in cache:
        return cache["density_rows"]
    # miss 回退同样只读：g_index_grid 是驻留布局表的零拷贝 alias（ADR-0072 D5），与命中分支同口径。
    return _readonly(np.asarray(session.map_density().g_index_grid))


def density_g_rows(session: Session) -> NDArray[np.int64]:
    """density **倒空间**布局逐行 → numpy C-order 展平网格下标（Miller 三元组重算）。

    倒空间行序与实空间行序用不同的 FFTW 线性化（transpose 关系），故**不能**复用
    :func:`density_rows`：行序到 C-order 的唯一正确桥是 ``(mx%nx·ny + my%ny)·nz + mz%nz``。
    setup 缓存命中即返回（未 setup 走本计算路径）；miss 分支是**新算的副本**（非驻留 alias），
    保持可写（其内容不指向驻留存储）。
    """
    cache = _cache_of(session)
    if cache is not None and "density_g_rows" in cache:
        return cache["density_g_rows"]
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.int64).reshape(-1, 3)
    miller_x = triples[:, 0] % int(session.ngrid_x)
    miller_y = triples[:, 1] % int(session.ngrid_y)
    miller_z = triples[:, 2] % int(session.ngrid_z)
    return (miller_x * int(session.ngrid_y) + miller_y) * int(session.ngrid_z) + miller_z


def wave_rows(session: Session, ik: int) -> NDArray[np.int32]:
    """第 ``ik`` 个 k 的球内逐行 → numpy C-order 展平网格下标（setup 缓存命中即返回）。"""
    cache = _cache_of(session)
    waves = {} if cache is None else cache.get("wave_rows", {})
    if int(ik) in waves:
        return waves[int(ik)]
    # miss 回退同样只读：g_index_glb 是驻留布局表的零拷贝 alias（ADR-0072 D5），与命中分支同口径。
    return _readonly(np.asarray(session.map_wave(ik).g_index_glb))


def scatter_rows(values: np.ndarray, rows: NDArray[np.integer], npt: int) -> np.ndarray:
    """按 ``rows`` scatter：``full[rows[i]] = values[i]``（未列点置 0）；``values`` 可带尾随维。

    索引方向由传入的行表决定（见模块文档）：``rows=density_rows`` ⇒ C-order→slab 写；
    ``rows=density_g_rows``/``wave_rows`` ⇒ 驻留行→C-order 读。
    """
    array = np.asarray(values)
    full = np.zeros((int(npt),) + array.shape[1:], dtype=array.dtype)
    full[rows] = array
    return full


def gather_rows(values: np.ndarray, rows: NDArray[np.integer]) -> np.ndarray:
    """按 ``rows`` gather：``values[rows]``（:func:`scatter_rows` 的逐元素逆）。

    索引方向由传入的行表决定：``rows=density_rows`` ⇒ slab→C-order 读；
    ``rows=density_g_rows``/``wave_rows`` ⇒ C-order→驻留行写。
    """
    return np.asarray(values)[rows]
