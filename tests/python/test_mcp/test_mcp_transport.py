"""wave-9/20a：bulk transport 的 server/client 层实测（shm 为主，socket 退路，显式错误）。

**被测契约（ADR-0046 D3 / 任务卡 20a）**

1. ``bulk_transport.probe()`` 能力表进 ``session_status.diagnostics.transport``；
2. ``inspect_field(transport=...)`` 回 transport 描述符（``data=None``，五要素键不变）；
3. ``push_field`` 收 ``{"shm": 段名}`` / ``{"socket": true}``，缺省内联路径逐位不变；
4. 选路：``nbytes > 可用容量//2`` 或 shm 不可用 → socket；两者皆不可用 → 显式 ``error.code``；
5. 生命周期：export 段随 session 释放 unlink；import 段被 server 拷出后**立即** unlink；
   启动清扫只删 ``adm-<dead-pid>-*`` 且本 uid 的残留（命名空间隔离）；
6. 权限 owner-only（段/socket 文件 0600、监听目录 0700）；
7. client 助手独立可用：子进程里只 import ``adm.bulk_transport``（numpy + 标准库），
   不拉 ``adm.mcp`` / ``mcp``。

**为什么不假跳**：本机 ``/dev/shm`` 可用（~10 GB），shm 主路径真跑；socket 主路径由
"尺寸预算"与"shm 不可用"两条 monkeypatch 逼出来也真跑（真端点 + 真收发 + 真 unlink）。
需要 shm 的用例在 ``/dev/shm`` 不可用时显式 skip（不在本机伪通过）。
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm import bulk_transport  # noqa: E402
from adm.bulk_transport import _common, _socket  # noqa: E402
from adm.mcp._data import inspect_field, push_field, session_status  # noqa: E402

#: 错误/成功 metadata 的公共五要素键（成功/失败同构）。
METADATA_FIVE = ("physical_description", "format", "units", "context", "diagnostics")

#: 描述符必有的形状/类型/长度键（缺一即"字段不齐"）。
DESCRIPTOR_KEYS = ("kind", "requested", "direction", "shape", "dtype", "nbytes")

needs_shm = pytest.mark.skipif(
    not bulk_transport.shm_available(), reason="/dev/shm 不可用：shm 主路径无法真跑（不假通过）"
)


def _segment_path(name: str) -> str:
    return os.path.join(bulk_transport.SHM_ROOT, name)


def _pattern(shape: tuple[int, ...], dtype: object = np.float64) -> np.ndarray:
    """确定性非平凡载荷（避开全零：全零往返不能暴露搬运顺序错误）。"""
    values = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
    return (np.sin(values * 0.37) * 0.01 + 1e-3).astype(dtype)


# --------------------------------------------------------------------------------------
# 能力探测 / 选路
# --------------------------------------------------------------------------------------


def test_probe_reports_both_channels() -> None:
    """能力表两路齐全且字段契约稳定（不进任何会话状态）。"""
    table = bulk_transport.probe()
    assert set(table) == {"shm", "socket"}
    assert set(table["shm"]) == {"available", "root", "bytes", "name_format"}
    assert set(table["socket"]) == {"available", "dir", "header"}
    assert table["shm"]["root"] == bulk_transport.SHM_ROOT
    assert table["shm"]["name_format"].startswith(bulk_transport.NAME_PREFIX)
    assert isinstance(table["shm"]["available"], bool)
    assert isinstance(table["socket"]["available"], bool)
    if table["shm"]["available"]:
        assert table["shm"]["bytes"] >= 0
    assert bulk_transport.capability_note()


def test_session_status_exposes_transport_capabilities(registry, session_id) -> None:
    """``session_status.diagnostics.transport`` = 能力表（agent 据此选路）。"""
    record = session_status(session_id, registry=registry)
    assert "error" not in record, record.get("error")
    transport = record["diagnostics"]["transport"]
    assert set(transport) == {"shm", "socket"}
    assert transport["shm"]["root"] == bulk_transport.SHM_ROOT


@needs_shm
def test_size_budget_routes_oversized_field_to_socket(monkeypatch) -> None:
    """``nbytes > 可用容量//2`` → socket（shm 仍可用也退，避免把 /dev/shm 挤爆）。"""
    monkeypatch.setattr(_common, "capacity_bytes", lambda: 256)
    values = _pattern((64,))  # 512 字节 > 256//2
    descriptor = bulk_transport.export(
        values, session_id="budget", field="rho_grid", requested="shm"
    )
    try:
        assert descriptor["kind"] == bulk_transport.KIND_SOCKET
        assert descriptor["requested"] == "shm"
        received = bulk_transport.recv_export(descriptor["endpoint"], descriptor["token"])
        assert np.array_equal(received, values), "socket 退路的字节必须逐位一致"
        assert bulk_transport.wait_job(descriptor["token"], timeout=10.0)
        assert not os.path.exists(descriptor["endpoint"]), "one-shot 端点用完必须 unlink"
    finally:
        bulk_transport.release_session("budget")


@needs_shm
def test_forced_socket_request_stays_socket() -> None:
    """显式 ``transport="socket"`` 不被 shm 抢走（偏好是命令）。"""
    values = _pattern((8, 3))
    kind = bulk_transport.choose_kind(bulk_transport.KIND_SOCKET, int(values.nbytes))
    assert kind == bulk_transport.KIND_SOCKET


def test_both_channels_unavailable_raises_explicit_code(monkeypatch) -> None:
    """两者皆不可用 → 显式 ``transport_unavailable``（不静默降级）。"""
    monkeypatch.setattr(_common, "shm_available", lambda: False)
    monkeypatch.setattr(_common, "socket_available", lambda: False)
    with pytest.raises(bulk_transport.TransportError) as failure:
        bulk_transport.choose_kind(None, 8 * 8)
    assert failure.value.code == bulk_transport.UNAVAILABLE
    assert "inspect_field" in failure.value.message, "错误消息必须给出退路指路"


def test_unknown_transport_kind_is_rejected() -> None:
    """未知 kind → ``transport_bad_kind``（不猜、不降级）。"""
    with pytest.raises(bulk_transport.TransportError) as failure:
        bulk_transport.choose_kind("disk", 64)
    assert failure.value.code == bulk_transport.BAD_KIND


def test_inspect_field_transport_error_metadata_is_isomorphic(
    monkeypatch, registry, thread_session
) -> None:
    """tool 面错误 metadata 同构：``error.code`` 取显式分类，五要素键齐全。"""
    session_id = registry.adopt(thread_session)
    monkeypatch.setattr(_common, "shm_available", lambda: False)
    monkeypatch.setattr(_common, "socket_available", lambda: False)
    record = inspect_field(session_id, "rho_grid", transport="shm", registry=registry)
    assert record["error"]["code"] == bulk_transport.UNAVAILABLE
    for key in METADATA_FIVE:
        assert key in record, f"错误 metadata 缺 {key}"
    assert record["data"] is None


# --------------------------------------------------------------------------------------
# shm 主路径
# --------------------------------------------------------------------------------------


@needs_shm
def test_export_attach_is_zero_copy_and_owner_only() -> None:
    """描述符齐全 + attach 的是段内存（二次 attach 可见上次写入）+ 段 0600。"""
    values = _pattern((5, 7))
    descriptor = bulk_transport.export(values, session_id="view", field="rho_grid")
    name = descriptor["name"]
    try:
        for key in DESCRIPTOR_KEYS:
            assert key in descriptor
        assert descriptor["kind"] == bulk_transport.KIND_SHM
        assert descriptor["direction"] == "export"
        assert descriptor["shape"] == [5, 7]
        assert descriptor["dtype"] == "float64"
        assert descriptor["nbytes"] == int(values.nbytes)
        assert name.startswith(f"{bulk_transport.NAME_PREFIX}{os.getpid()}-view-rho_grid-")
        mode = stat.S_IMODE(os.stat(_segment_path(name)).st_mode)
        assert mode & 0o077 == 0, f"段权限不是 owner-only：{oct(mode)}"

        view = bulk_transport.attach_export(name, descriptor["shape"], descriptor["dtype"])
        assert np.array_equal(np.asarray(view), values)
        view[0, 0] = 42.5
        bulk_transport.detach(name)
        again = bulk_transport.attach_export(name, descriptor["shape"], descriptor["dtype"])
        assert again[0, 0] == 42.5, "重新 attach 看到的必须是段内存（不是拷出副本）"
        bulk_transport.detach_all()
    finally:
        bulk_transport.release_session("view")
    assert not os.path.exists(_segment_path(name)), "会话释放必须 unlink 段"


@needs_shm
def test_reexport_overwrites_in_place_and_release_unlinks() -> None:
    """同 ``(session, field)`` 重 export 原地覆盖（段名不变），释放后段消失。"""
    first = _pattern((32,))
    second = first + 1.0
    one = bulk_transport.export(first, session_id="reuse", field="rho_grid")
    two = bulk_transport.export(second, session_id="reuse", field="rho_grid")
    try:
        assert one["name"] == two["name"], "重复 export 不应无限堆段"
        view = bulk_transport.attach_export(two["name"], two["shape"], two["dtype"])
        assert np.array_equal(np.asarray(view), second)
        bulk_transport.detach_all()
        released = bulk_transport.release_session("reuse")
        assert released["shm"] == [two["name"]]
    finally:
        bulk_transport.release_session("reuse")
    assert not os.path.exists(_segment_path(two["name"]))


@needs_shm
def test_import_payload_round_trip_unlinks_segment() -> None:
    """``import_payload`` → ``consume_import`` 逐位一致且段立即 unlink（不留在 /dev/shm）。"""
    values = _pattern((3, 11), dtype=np.complex128) * (1.0 + 0.5j)
    payload = bulk_transport.import_payload(values)
    name = payload["shm"]
    try:
        assert os.path.exists(_segment_path(name))
        assert payload["shape"] == [3, 11]
        assert payload["dtype"] == "complex128"
        assert payload["nbytes"] == int(values.nbytes)
        mode = stat.S_IMODE(os.stat(_segment_path(name)).st_mode)
        assert mode & 0o077 == 0
        restored = bulk_transport.consume_import(name, payload["shape"], payload["dtype"])
        assert np.array_equal(restored, values)
        assert not os.path.exists(_segment_path(name)), "import 段必须被 server 消费后立即 unlink"
        with pytest.raises(bulk_transport.TransportError) as failure:
            bulk_transport.consume_import(name, payload["shape"], payload["dtype"])
        assert failure.value.code == bulk_transport.NOT_FOUND
    finally:
        if os.path.exists(_segment_path(name)):
            os.unlink(_segment_path(name))


@needs_shm
def test_import_rejects_foreign_name_and_wrong_shape() -> None:
    """只认 ``adm-`` 命名空间；形状/容量不符显式 ``transport_mismatch``。"""
    with pytest.raises(bulk_transport.TransportError) as bad_name:
        bulk_transport.consume_import("/dev/shm/foreign", (2,), np.float64)
    assert bad_name.value.code == bulk_transport.BAD_NAME

    payload = bulk_transport.import_payload(_pattern((4,)))
    try:
        with pytest.raises(bulk_transport.TransportError) as mismatch:
            bulk_transport.consume_import(payload["shm"], (16,), np.float64)
        assert mismatch.value.code == bulk_transport.MISMATCH
        # 失败路径不消费：段仍在，正确 shape 仍可读（不静默丢数据）
        assert os.path.exists(_segment_path(payload["shm"]))
        bulk_transport.consume_import(payload["shm"], (4,), np.float64)
    finally:
        if os.path.exists(_segment_path(payload["shm"])):
            os.unlink(_segment_path(payload["shm"]))


@needs_shm
def test_data_plane_shm_export_and_import(registry, thread_session) -> None:
    """``_data.inspect_field(transport="shm")`` 描述符 + shm 入参写回（threads 轨）。

    tool 面 ``{"shm": …}`` 载荷的解析在 ``test_mcp_transport_tracks`` 里经 MCP 帧真跑；
    本层只测 ``_data`` 的契约：``transport=`` 描述符/``inline=False``/写回回执。
    """
    session_id = registry.adopt(thread_session)
    exported = inspect_field(session_id, "rho_grid", transport="shm", registry=registry)
    assert "error" not in exported, exported.get("error")
    descriptor = exported["transport"]
    assert exported["data"] is None, "bulk 模式载荷不进 JSON"
    assert descriptor["kind"] == bulk_transport.KIND_SHM
    assert descriptor["direction"] == "export"
    assert exported["diagnostics"]["transport_kind"] == descriptor["kind"]
    try:
        view = bulk_transport.attach_export(
            descriptor["name"], descriptor["shape"], descriptor["dtype"]
        )
        target = np.asarray(view) + 0.25
        bulk_transport.detach_all()
        payload = bulk_transport.import_payload(target)
        values = bulk_transport.consume_import(
            payload["shm"], payload["shape"], payload["dtype"]
        )
        assert not os.path.exists(_segment_path(payload["shm"]))
        receipt = {
            "kind": bulk_transport.KIND_SHM,
            "requested": bulk_transport.KIND_SHM,
            "direction": "import",
            "name": payload["shm"],
            "shape": payload["shape"],
            "dtype": payload["dtype"],
            "nbytes": payload["nbytes"],
            "consumed": True,
        }
        written = push_field(
            session_id, "rho_grid", values, transport=receipt, registry=registry
        )
        assert "error" not in written, written.get("error")
        assert written["transport"]["direction"] == "import"
        assert written["diagnostics"]["transport_bytes"] == payload["nbytes"]
        check = inspect_field(session_id, "rho_grid", transport="shm", registry=registry)
        restored = bulk_transport.attach_export(
            check["transport"]["name"], check["transport"]["shape"], check["transport"]["dtype"]
        )
        assert np.array_equal(np.asarray(restored), target), "写回→再 export 必须逐位一致"
        bulk_transport.detach_all()
    finally:
        bulk_transport.release_session(session_id)


def test_default_inspect_field_keeps_inline_and_handle_behavior(registry, thread_session) -> None:
    """缺省路径逐位不变：小数组内联、超阈值 ``data=None`` + 句柄（无 ``transport`` 键）。"""
    session_id = registry.adopt(thread_session)
    small = inspect_field(session_id, "evals", kpoint=0, registry=registry)
    assert "transport" not in small
    assert small["data"] is not None, "小数组（≤4096）仍应内联"
    large = inspect_field(session_id, "rho_grid", registry=registry)
    assert "transport" not in large
    assert large["data"] is None
    elements = int(np.prod(large["format"]["shape"]))
    assert elements > 4096, "Si 15 Ha 的 npt=9261，正是超阈值样本"
    assert large["diagnostics"] == {"elements": elements, "bytes": elements * 8}
    assert large["handles"]["rho_grid"].startswith("buf://")
    # 传空串等于缺省（agent 别把 "" 当请求）
    blank = inspect_field(session_id, "evals", kpoint=0, transport="", registry=registry)
    assert "transport" not in blank


# --------------------------------------------------------------------------------------
# unix socket 退路
# --------------------------------------------------------------------------------------


@needs_shm
def test_socket_export_round_trip_and_endpoint_hygiene() -> None:
    """socket export：真端点收发逐位一致、端点 0600、用完 unlink、token 一次性。"""
    values = _pattern((9, 5), dtype=np.complex128) * (1 - 0.25j)
    descriptor = bulk_transport.export(
        values, session_id="sock", field="rho_g", requested="socket"
    )
    try:
        assert descriptor["kind"] == bulk_transport.KIND_SOCKET
        assert descriptor["endpoint"].endswith(".sock")
        assert os.path.dirname(descriptor["endpoint"]) == bulk_transport.socket_dir()
        directory_mode = stat.S_IMODE(os.stat(bulk_transport.socket_dir()).st_mode)
        assert directory_mode & 0o077 == 0, f"监听目录不是 owner-only：{oct(directory_mode)}"
        endpoint_mode = stat.S_IMODE(os.stat(descriptor["endpoint"]).st_mode)
        assert endpoint_mode & 0o077 == 0
        received = bulk_transport.recv_export(
            descriptor["endpoint"], descriptor["token"], timeout=10.0
        )
        assert np.array_equal(received, values)
        assert bulk_transport.wait_job(descriptor["token"], timeout=10.0)
        status = bulk_transport.job_status(descriptor["token"])
        assert status["done"] is True and status["error"] is None
        assert not os.path.exists(descriptor["endpoint"])
        # token 一次性：重放被拒（作业已关闭 ⇒ 连不上，错误显式）
        with pytest.raises(bulk_transport.TransportError):
            bulk_transport.recv_export(descriptor["endpoint"], descriptor["token"], timeout=2.0)
    finally:
        bulk_transport.release_session("sock")


def test_socket_import_direction_delivers_then_write() -> None:
    """socket import：tool 回端点，agent 发完由接收器拿到数组（延迟写入语义）。"""
    received: list[np.ndarray] = []
    descriptor = bulk_transport.import_socket(
        dtype=np.float64,
        receiver=received.append,
        session_id="sockin",
        field="rho_grid",
    )
    try:
        assert descriptor["direction"] == "import"
        assert descriptor["shape"] is None and descriptor["nbytes"] is None
        values = _pattern((7, 4))
        bulk_transport.send_import(
            descriptor["endpoint"], descriptor["token"], values, timeout=10.0
        )
        assert bulk_transport.wait_job(descriptor["token"], timeout=10.0)
        assert len(received) == 1 and np.array_equal(received[0], values)
        assert bulk_transport.job_status(descriptor["token"])["received_bytes"] == values.nbytes
    finally:
        bulk_transport.release_session("sockin")


@pytest.mark.parametrize("force_early_close", [False, True], ids=["normal", "early-close"])
def test_socket_import_rejects_bad_token_and_dtype(
    monkeypatch: pytest.MonkeyPatch, force_early_close: bool
) -> None:
    """token 不符 / dtype 与目标场不符：作业记显式错误码，不写入、不静默转换。"""
    received: list[np.ndarray] = []
    wrong_token = bulk_transport.import_socket(
        dtype=np.float64, receiver=received.append, session_id="sockbad", field="rho_grid"
    )
    try:
        try:
            bulk_transport.send_import(
                wrong_token["endpoint"], "deadbeef", _pattern((4,)), timeout=10.0
            )
        except (bulk_transport.TransportError, OSError):
            pass  # server 拒绝后即关连接：client 可能先收到 RST，作业状态才是权威判据
        assert bulk_transport.wait_job(wrong_token["token"], timeout=10.0)
    finally:
        bulk_transport.release_session("sockbad")
    status = bulk_transport.job_status(wrong_token["token"])
    assert status["error"]["code"] == bulk_transport.BAD_TOKEN
    assert status["received_bytes"] == 0
    assert status["received_shape"] is None
    assert received == []

    wrong_dtype = bulk_transport.import_socket(
        dtype=np.float64, receiver=received.append, session_id="sockdtype", field="rho_grid"
    )
    original_send_header = _socket.send_header
    send_error: Exception | None = None
    if force_early_close:

        def send_header_then_wait(connection: socket.socket, header: dict) -> None:
            original_send_header(connection, header)
            assert bulk_transport.wait_job(wrong_dtype["token"], timeout=10.0)

        monkeypatch.setattr(_socket, "send_header", send_header_then_wait)

    try:
        try:
            bulk_transport.send_import(
                wrong_dtype["endpoint"], wrong_dtype["token"], _pattern((4,), np.complex128),
                timeout=10.0,
            )
        except (bulk_transport.TransportError, OSError) as error:
            send_error = error
        assert bulk_transport.wait_job(wrong_dtype["token"], timeout=10.0)
    finally:
        monkeypatch.setattr(_socket, "send_header", original_send_header)
        bulk_transport.release_session("sockdtype")
    if force_early_close:
        assert send_error is not None, "强制提前关闭：client 必须在发送 payload 时得到连接错误"
    status = bulk_transport.job_status(wrong_dtype["token"])
    assert status["error"]["code"] == bulk_transport.MISMATCH
    assert status["received_bytes"] == 0
    assert status["received_shape"] is None
    assert received == []


# --------------------------------------------------------------------------------------
# 生命周期：启动清扫（命名空间隔离）
# --------------------------------------------------------------------------------------


@needs_shm
def test_orphan_sweep_removes_dead_pid_entries_only() -> None:
    """只删 ``adm-<dead-pid>-*`` + 本 uid；活进程（本进程）的段与异前缀条目一律不动。"""
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    dead_pid = int(dead.pid)
    shm_name = f"{bulk_transport.NAME_PREFIX}{dead_pid}-sweep-rho_grid-0"
    shm_path = os.path.join(bulk_transport.SHM_ROOT, shm_name)
    socket_path = os.path.join(bulk_transport.socket_dir(), f"adm-{dead_pid}-dead.sock")
    foreign_path = os.path.join(bulk_transport.SHM_ROOT, "not-adm-sweep")
    live = bulk_transport.export(_pattern((3,)), session_id="sweep-live", field="rho_grid")
    try:
        Path(shm_path).write_text("", encoding="utf-8")
        Path(socket_path).write_text("", encoding="utf-8")
        Path(foreign_path).write_text("", encoding="utf-8")
        removed = bulk_transport.sweep_orphans()
        assert shm_name in removed["shm"], "死 pid 的 shm 段应被清"
        assert os.path.basename(socket_path) in removed["socket"], "死 pid 的 socket 文件应被清"
        assert not os.path.exists(shm_path)
        assert not os.path.exists(socket_path)
        assert os.path.exists(_segment_path(live["name"])), "活进程的段禁动"
        assert os.path.exists(foreign_path), "非 adm- 前缀的条目禁动"
        assert live["name"] not in removed["shm"]
    finally:
        bulk_transport.release_session("sweep-live")
        for path in (shm_path, socket_path, foreign_path):
            if os.path.exists(path):
                os.unlink(path)


# --------------------------------------------------------------------------------------
# client 助手独立可用
# --------------------------------------------------------------------------------------


_CLIENT_SCRIPT = """
import json
import sys

import numpy as np

import adm.bulk_transport as bt

name, shape, dtype = json.loads(sys.argv[1])
assert "adm.mcp" not in sys.modules, "client 助手不该拉 server 模块"
assert "mcp" not in sys.modules, "client 助手不该拉 mcp SDK"
view = bt.attach_export(name, shape, dtype)
total = float(np.asarray(view).sum())
segment = bt.make_import(np.ascontiguousarray(np.asarray(view) * 2.0))
print(json.dumps({"total": total, "segment": segment}))
bt.detach_all()
"""


@needs_shm
def test_client_helpers_work_without_server_modules() -> None:
    """子进程只 import ``adm.bulk_transport``：attach 零拷贝 view + 建 import 段，回到父进程消费。"""
    values = _pattern((6, 5))
    exported = bulk_transport.export(values, session_id="client", field="rho_grid")
    try:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(REPO_ROOT / "python")
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _CLIENT_SCRIPT,
                json.dumps([exported["name"], exported["shape"], exported["dtype"]]),
            ],
            cwd=str(REPO_ROOT),
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        answer = json.loads(completed.stdout.strip().splitlines()[-1])
        assert answer["total"] == pytest.approx(float(values.sum()), rel=0, abs=1e-12)
        segment = answer["segment"]
        assert segment.startswith(bulk_transport.NAME_PREFIX), "client 段仍在 adm- 命名空间"
        assert "-client-import-" in segment
        restored = bulk_transport.consume_import(segment, values.shape, values.dtype)
        assert np.array_equal(restored, values * 2.0)
    finally:
        bulk_transport.release_session("client")
