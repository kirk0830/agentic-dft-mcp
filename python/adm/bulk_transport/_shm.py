"""shm 通道：server 侧 export 段 + agent 侧零拷贝 view + agent 建段 import。

段名约定 ``adm-<pid>-<sid>-<field>-<seq>``（pid = 建段进程），权限 owner-only（0600），
清理归本包（会话释放 + 启动清扫），不交给 ``multiprocessing`` 的 resource tracker
（避免解释器退出时打扰 stdio 协议帧）。
"""

from __future__ import annotations

import itertools
import os
import sys
import threading
from multiprocessing import resource_tracker, shared_memory
from typing import TYPE_CHECKING

import numpy as np

from ._common import (
    BAD_NAME,
    KIND_SHM,
    MISMATCH,
    NAME_PREFIX,
    NOT_FOUND,
    SHM_ROOT,
    TransportError,
    describe,
    segment_name,
    valid_name,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: ``SharedMemory(track=...)`` 是 3.13 才有的关键字；更老的解释器建完段后手动从
#: ``multiprocessing`` 的 resource_tracker 摘掉（本包自管生命周期：会话释放 + 启动清扫）。
_TRACK_SUPPORTED = sys.version_info >= (3, 13)

LOCK = threading.RLock()
#: 活着的 export 段：name → {session, field, shm, view}（同 (session, field) 只一条）。
EXPORTS: dict[str, dict] = {}
#: client 侧 attach 的段：name → SharedMemory（保持映射，:func:`detach` 收）。
ATTACHED: dict[str, shared_memory.SharedMemory] = {}
#: client 侧 import 段的单调序号。
IMPORT_SERIAL = itertools.count(1)


def allocate(name: str | None, *, create: bool, size: int = 0) -> shared_memory.SharedMemory:
    """建/接一段共享内存，并把生命周期从 ``multiprocessing`` 的 resource tracker 摘出来。

    ``SharedMemory(track=...)`` 是 3.13+ 的关键字；3.12 建/接后按同一个登记名 ``unregister``
    （resource tracker 不该在本包自管生命周期时参与：3.12 连 **attach 也登记**，解释器退出时
    它会删掉别人的段并往 stderr 写警告）。摘掉之后段必须用 :func:`unlink_segment` 删，
    否则 ``SharedMemory.unlink()`` 会再发一次 unregister，让 tracker 报 KeyError。
    """
    if _TRACK_SUPPORTED:
        return shared_memory.SharedMemory(name=name, create=create, size=size, track=False)
    shm = shared_memory.SharedMemory(name=name, create=create, size=size)
    try:
        resource_tracker.unregister(shm._name, "shared_memory")
    except (AttributeError, KeyError, OSError):
        pass
    return shm


def unlink_segment(shm: shared_memory.SharedMemory) -> None:
    """删段文件（不走 ``SharedMemory.unlink``：3.12 上已被 :func:`allocate` 摘出 tracker）。

    ``shm._name`` 在 3.12 带前导 ``/``、3.13+ 不带：统一剥掉再拼 ``SHM_ROOT``。
    """
    name = getattr(shm, "_name", None)
    if not name:
        return
    try:
        os.unlink(os.path.join(SHM_ROOT, str(name).lstrip("/")))
    except FileNotFoundError:
        pass


def export(values: object, *, session_id: str, field: str, requested: str | None = None) -> dict:
    """把一份数组搬到 agent 可读的通道，回 transport 描述符（shm 优先，必要时 socket）。"""
    from ._common import choose_kind

    array = np.ascontiguousarray(values)
    kind = choose_kind(requested, int(array.nbytes))
    if kind == KIND_SHM:
        return export_shm(array, session_id=str(session_id), field=str(field), requested=requested)
    from ._socket import export_socket

    return export_socket(array, session_id=str(session_id), field=str(field), requested=requested)


def export_shm(
    array: NDArray[np.generic], *, session_id: str, field: str, requested: str | None
) -> dict:
    """建（或原地复用）export 段并写入；返回描述符。零拷贝 view 由 client attach。"""
    name = segment_name(session_id, field, 0)
    nbytes = int(array.nbytes)
    if nbytes == 0:
        raise TransportError(MISMATCH, f"{field!r} 当前为空数组（0 字节），没有可 export 的数据")
    with LOCK:
        entry = EXPORTS.get(name)
        if entry is not None and (
            entry["view"].shape != array.shape or entry["view"].dtype != array.dtype
        ):
            release_entry(name)
            entry = None
        if entry is None:
            shm = create_segment(name, nbytes)
            view = np.ndarray(array.shape, array.dtype, buffer=shm.buf)
            entry = {"session": session_id, "field": field, "shm": shm, "view": view}
            EXPORTS[name] = entry
        entry["view"][...] = array
        shape = tuple(int(value) for value in array.shape)
    return describe(
        KIND_SHM,
        requested,
        direction="export",
        shape=shape,
        dtype=array.dtype,
        nbytes=nbytes,
        name=name,
    )


def create_segment(name: str, nbytes: int) -> shared_memory.SharedMemory:
    """建段（0600 owner-only；同名残留先 unlink，不静默复用别人的段）。"""
    try:
        shm = allocate(name, create=True, size=nbytes)
    except FileExistsError:
        stale = allocate(name, create=False)
        try:
            unlink_segment(stale)
        finally:
            stale.close()
        shm = allocate(name, create=True, size=nbytes)
    try:
        os.chmod(os.path.join(SHM_ROOT, name), 0o600)
    except OSError:
        pass
    return shm


def attach_export(name: object, shape: Sequence[int], dtype: object) -> NDArray[np.generic]:
    """client 侧：把 server export 的段映射成**零拷贝** numpy view（用完 :func:`detach`）。"""
    text = str(name)
    if not valid_name(text):
        raise TransportError(BAD_NAME, f"{text!r} 不是 adm bulk 段名（须 adm- 前缀、不含 '/'）")
    dims = tuple(int(value) for value in shape)
    array_dtype = np.dtype(dtype)
    expected = int(np.prod(dims, dtype=np.int64)) * array_dtype.itemsize
    detach(text)
    try:
        shm = allocate(text, create=False)
    except FileNotFoundError as error:
        raise TransportError(
            NOT_FOUND,
            f"/dev/shm/{text} 不存在：可能是 session clean/close 已回收，或 server 端重新 export "
            "换了段——重调 inspect_field(transport=...) 取新描述符",
        ) from error
    if expected > int(shm.size):
        shm.close()
        raise TransportError(
            MISMATCH,
            f"段 {text} 容量 {int(shm.size)} 字节放不下 shape{list(dims)}×{array_dtype.name}"
            f"（需 {expected} 字节）：描述符与段不匹配",
        )
    view = np.ndarray(dims, dtype=array_dtype, buffer=shm.buf)
    ATTACHED[text] = shm
    return view


def detach(name: object) -> None:
    """释放 client 侧对 export 段的映射（段本身仍归 server 管，由会话释放时 unlink）。"""
    shm = ATTACHED.pop(str(name), None)
    if shm is not None:
        try:
            shm.close()
        except OSError:
            pass


def detach_all() -> None:
    """释放本进程 attach 的全部 export 段（agent 收尾用）。"""
    for name in list(ATTACHED):
        detach(name)


def make_import(array: object) -> str:
    """client 侧：把数组写进一条 import 段并回**段名**（server attach 拷出后立即 unlink）。"""
    values = np.ascontiguousarray(array)
    if int(values.nbytes) == 0:
        raise TransportError(MISMATCH, "空数组不进 shm（没有可传字节）")
    while True:
        name = f"{NAME_PREFIX}{os.getpid()}-client-import-{next(IMPORT_SERIAL)}"
        try:
            shm = allocate(name, create=True, size=int(values.nbytes))
            break
        except FileExistsError:
            continue
    try:
        os.chmod(os.path.join(SHM_ROOT, name), 0o600)
    except OSError:
        pass
    try:
        view = np.ndarray(values.shape, values.dtype, buffer=shm.buf)
        view[...] = values
    finally:
        shm.close()
    return name


def import_payload(array: object) -> dict:
    """client 侧：一条即用的 ``push_field`` 载荷（段名 + shape/dtype/nbytes；2-D 场免推断）。"""
    values = np.ascontiguousarray(array)
    return {
        "shm": make_import(values),
        "shape": [int(value) for value in values.shape],
        "dtype": np.dtype(values.dtype).name,
        "nbytes": int(values.nbytes),
    }


def consume_import(name: object, shape: Sequence[int], dtype: object) -> NDArray[np.generic]:
    """server 侧：attach client 段 → 拷成自持数组 → **立即 unlink**（段不留在 /dev/shm）。"""
    text = str(name)
    if not valid_name(text):
        raise TransportError(
            BAD_NAME,
            f"{text!r} 不是 adm bulk 段名：push_field 只接受 adm.transport.make_import / "
            "import_payload 产出的段名（禁任意 /dev/shm 段）",
        )
    dims = tuple(int(value) for value in shape)
    array_dtype = np.dtype(dtype)
    expected = int(np.prod(dims, dtype=np.int64)) * array_dtype.itemsize
    path = os.path.join(SHM_ROOT, text)
    try:
        info = os.stat(path)
    except OSError as error:
        raise TransportError(
            NOT_FOUND,
            f"/dev/shm/{text} 不存在（已被消费 / 名字拼错 / client 进程已退出）："
            "重新 make_import 后再 push_field",
        ) from error
    if info.st_uid != os.getuid():
        raise TransportError(BAD_NAME, f"段 {text} 不属于当前用户（拒绝跨用户 attach）")
    if int(info.st_size) < expected:
        raise TransportError(
            MISMATCH,
            f"段 {text} 只有 {int(info.st_size)} 字节，放不下 shape{list(dims)}×{array_dtype.name}"
            f"（需 {expected} 字节）：make_import 的数组与目标场的 shape/dtype 不符",
        )
    try:
        shm = allocate(text, create=False)
    except FileNotFoundError as error:
        raise TransportError(NOT_FOUND, f"/dev/shm/{text} 在 attach 前被 unlink") from error
    try:
        view = np.ndarray(dims, dtype=array_dtype, buffer=shm.buf)
        result = np.array(view)
    finally:
        try:
            unlink_segment(shm)
        finally:
            shm.close()
    return result


def release_entry(name: str) -> None:
    """unlink 一条 export 段并丢弃映射（幂等）。"""
    entry = EXPORTS.pop(name, None)
    if entry is None:
        return
    shm = entry["shm"]
    try:
        unlink_segment(shm)
    except OSError:
        pass
    finally:
        try:
            shm.close()
        except OSError:
            pass


def release_entries(session_id: str) -> list[str]:
    """unlink 该会话的全部 export 段，回段名清单（幂等；供 :mod:`._lifecycle` 组合）。"""
    removed: list[str] = []
    with LOCK:
        for name, entry in list(EXPORTS.items()):
            if entry["session"] == session_id:
                release_entry(name)
                removed.append(name)
    return removed


def exports_of(session_id: str) -> list[str]:
    """该会话当前活着的 export 段名（诊断/测试用）。"""
    with LOCK:
        return [name for name, entry in EXPORTS.items() if entry["session"] == session_id]
