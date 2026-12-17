"""inspect_field 免读扩围（26r 修复 1）：可估大场按 ``element_count`` 免读，不可估场仍读。

覆盖四件事：

1. threads 轨上非 ``DEFAULT_RESULT_FIELDS`` 的可估大场（``vh_g`` / ``vxc_grid`` 等）走
   shape-only：reader 零调用、``data=None``、形状/诊断精确；
2. 逐物种空槽 / 计数不可估场（``core_form_factor`` 空芯槽、``pwproj_grid_radius``）保留读；
3. ``pwproj_p`` 免读经共享 ``pwproj_p_readable`` 门：GPU/MPI 缺视图回退显式读（原拒绝），
   可读时零 reader 调用；
4. MPI 轨大场缺省 inspect 零 ``FETCH_FIELD``（对照显式读/小场仍取数）。

MPI 轨缺库/缺 server 二进制时显式 skip（不假装通过）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.mcp import inspect_field  # noqa: E402
from adm.mcp._fields import itemsize_of, spec_of_field  # noqa: E402
from adm.mcp._registry import SessionRegistry  # noqa: E402
from adm.session import Session  # noqa: E402
from mcp_cases import SI_ANGULAR, SI_EXPANSION, SI_NBAND, make_resident_session  # noqa: E402
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE, make_session  # noqa: E402


def _mpi_skip_reason() -> str | None:
    """MPI 轨不可用原因（客户端依赖 / server 二进制 / 动态库）。"""
    try:
        from adm.session._mpi import mpirun_path  # noqa: F401, PLC0415  (探 RPC 客户端依赖)
    except ImportError as error:
        return f"MPI 轨客户端不可导入（{error}）"
    binary = Path(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
    if not binary.is_absolute():
        binary = REPO_ROOT / binary
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 二进制动态库不全（需导出 adm-deps 前缀库路径）"
    return None


def test_threads_large_estimable_fields_skip_reader() -> None:
    """非默认大场（potential 组 NPT）也免读：reader 零调用、形状与字节账精确。"""
    session = make_resident_session()
    registry = SessionRegistry()
    sid = registry.adopt(session)
    try:
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        assert npt > 4096
        for name in ("rho_grid", "vh_g", "vloc_g", "vxc_grid", "vxc_g"):
            with patch.object(session, name, wraps=getattr(session, name)) as spy:
                record = inspect_field(sid, name, registry=registry)
            assert spy.call_count == 0, f"{name} 形状可估 ⇒ 默认 inspect 不得读整场"
            assert "error" not in record, record.get("error")
            assert record["data"] is None
            assert record["format"]["shape"] == [npt]
            assert record["diagnostics"] == {
                "elements": npt,
                "bytes": npt * itemsize_of(spec_of_field(name)),
            }
    finally:
        registry.close(sid)


def test_unestimable_and_species_empty_slots_still_read() -> None:
    """不可估场（计数 0 / 逐物种空槽/ragged）保留现读，不臆造 shape。"""
    session = make_session()
    try:
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        channel = np.array([0], dtype=np.int32)
        empty = np.array([], dtype=np.int32)
        session.allocate_kb(channel, 1)
        session.allocate_forces(
            1, [channel], [1], np.zeros(1, dtype=np.uint8), np.zeros(0, dtype=np.int32), 16.0
        )
        session.allocate_pwproj(1, [empty], [empty], [1])
        registry = SessionRegistry()
        sid = registry.adopt(session)
        try:
            with patch.object(
                session, "core_form_factor", wraps=session.core_form_factor
            ) as core_spy:
                core_record = inspect_field(sid, "core_form_factor", kappa=0, registry=registry)
            assert core_spy.call_count == 1
            assert "error" not in core_record, core_record.get("error")
            assert core_record["format"]["shape"] == [0]
            assert core_record["diagnostics"] == {"elements": 0, "bytes": 0}
            assert core_record["data"] == {"real": [], "imag": []}

            with patch.object(
                session, "pwproj_grid_radius", wraps=session.pwproj_grid_radius
            ) as radius_spy:
                radius_record = inspect_field(sid, "pwproj_grid_radius", kappa=0, registry=registry)
            assert radius_spy.call_count == 1
            assert "error" not in radius_record, radius_record.get("error")
            assert radius_record["data"] is not None
        finally:
            registry.close(sid)
    finally:
        if not session.closed:
            session.close()


class _Mapping:
    """``pwproj_p_readable`` 所需最小 mapping 桩（列置换表 + 列总数）。"""

    def __init__(self, total: int, columns: np.ndarray) -> None:
        self.pwproj_column_total = int(total)
        self._columns = columns

    def pwproj_column_indices(self) -> np.ndarray:
        return self._columns


class _PwprojSession:
    """GPU/MPI 轨 ``pwproj_p`` 免读门桩：形状 > 4096，reader 被调即记数并按原拒绝。"""

    backend = "mpi"
    pwproj_ready = True
    ngrid_x = 32
    ngrid_y = 32
    ngrid_z = 16
    nband = 1
    kb_rank = 16
    forces_natom = 1
    forces_nspecies = 1
    nk = 1
    pwproj_column_total = 16

    def __init__(self, mapping: object, backend: str = "mpi") -> None:
        self.backend = backend
        self._atomic_radial_mapping = mapping
        self.reader_calls: list[int] = []

    def wave_count(self, ik: int) -> int:
        return 300

    def pwproj_p(self, ik: int) -> np.ndarray:
        self.reader_calls.append(int(ik))
        raise RuntimeError("pwproj_p 视图未建立：显式读按原拒绝")


def test_pwproj_p_shape_only_requires_readable_gate() -> None:
    """GPU/MPI：置换表未覆盖 ⇒ 不免读（回退显式读按原拒绝）；覆盖 ⇒ 零 reader 调用。"""
    registry = SessionRegistry()
    readable = _PwprojSession(_Mapping(16, np.arange(16, dtype=np.int64)))
    readable_id = registry.adopt(readable)
    record = inspect_field(readable_id, "pwproj_p", kpoint=0, registry=registry)
    assert "error" not in record, record.get("error")
    assert readable.reader_calls == []
    assert record["data"] is None
    assert record["format"]["shape"] == [300, 16]
    assert record["diagnostics"] == {"elements": 4800, "bytes": 4800 * 16}

    blocked = _PwprojSession(None)
    blocked_id = registry.adopt(blocked)
    with pytest.raises(RuntimeError, match="未建立"):
        inspect_field(blocked_id, "pwproj_p", kpoint=0, registry=registry)
    assert blocked.reader_calls == [0]

    threads_stub = _PwprojSession(None, backend="threads")
    threads_id = registry.adopt(threads_stub)
    threads_record = inspect_field(threads_id, "pwproj_p", kpoint=0, registry=registry)
    assert "error" not in threads_record, threads_record.get("error")
    assert threads_stub.reader_calls == []
    assert threads_record["format"]["shape"] == [300, 16]


def test_inspect_mpi_large_estimable_fields_skip_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    """MPI 轨默认 inspect 大场零 FETCH_FIELD；显式读与小场仍取数（对照证明 spy 有效）。"""
    reason = _mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    from adm.rpc import ops  # noqa: PLC0415
    from adm.session._mpi.session import MpiSession  # noqa: PLC0415

    events: list[int] = []
    original_call = MpiSession._call

    def spy_call(self: MpiSession, op: int, payload: tuple[object, ...] = ()):
        events.append(int(op))
        return original_call(self, op, payload)

    def fetch_count() -> int:
        return sum(1 for event in events if event == ops.OP_FETCH_FIELD)

    monkeypatch.setattr(MpiSession, "_call", spy_call)
    registry = SessionRegistry()
    session = Session(backend="mpi", n_ranks=1, rpc_timeout=120.0)
    sid = registry.adopt(session)
    try:
        session.setup(
            np.asarray(SI_CELL_BOHR, dtype=np.float64).ravel(),
            SI_CUTOFF_HARTREE,
            np.zeros((1, 3), dtype=np.float64),
        )
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_eigensolve(4, 2)
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        assert npt > 4096
        for field in ("rho_grid", "vh_g", "vxc_grid"):
            events.clear()
            record = inspect_field(sid, field, registry=registry)
            assert "error" not in record, record.get("error")
            assert record["data"] is None
            assert record["format"]["shape"] == [npt]
            assert record["diagnostics"]["elements"] == npt
            assert fetch_count() == 0, f"{field} 默认 inspect 不得 FETCH_FIELD"

        events.clear()
        session.rho_grid()
        assert fetch_count() > 0, "显式读必须真的取数（spy 对照）"

        events.clear()
        evals = inspect_field(sid, "evals", kpoint=0, registry=registry)
        assert "error" not in evals, evals.get("error")
        assert evals["data"] is not None
        assert fetch_count() == 1
    finally:
        registry.close(sid)
