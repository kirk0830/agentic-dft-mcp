"""MCP 驻留大结果回包契约（精确 shape、免整场读取、假句柄不发布）。"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np  # noqa: I001  (必须先于 adm；与 mcp_cases 同一 BLAS 逐位口径)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.mcp import default_registry  # noqa: E402
from adm.mcp._data import (  # noqa: E402
    DEFAULT_RESULT_FIELDS,
    NO_PUBLIC_READER_FIELDS,
    exact_shape,
    read_field,
    resident_handles,
)
from adm.mcp._fields import spec_of_field  # noqa: E402
from adm.mcp._registry import NO_READER, RegistryError  # noqa: E402
from adm.mcp._tools_kernel import (  # noqa: E402
    _pwproj_kb_record,
    _pwproj_record,
    potential_grid,
)
from adm.mcp._wiring import field_meta  # noqa: E402
from adm.session import Session  # noqa: E402
from si_fixtures import (  # noqa: E402
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_EXPANSION,
    make_session,
)


@pytest.fixture()
def tool_sessions():
    """默认 registry 的会话 id 生成器（MCP tool/field_meta 固定读默认表）。"""
    table = default_registry()
    created: list[str] = []

    def adopt(session: object) -> str:
        session_id = table.adopt(session)
        created.append(session_id)
        return session_id

    yield adopt
    for session_id in created:
        if table.find(session_id) is not None:
            table.close(session_id)


def _allocate_threads(session: Session, nband: int) -> None:
    """threads 会话四组分配。"""
    session.allocate_eigensolve(int(nband), SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()


class _ThresholdStub:
    """``field_meta`` 阈值测试桩：只给精确 shape 分支所需标量/reader。"""

    backend = "threads"
    closed = False
    setup_done = True
    eigensolve_ready = True
    kb_ready = True
    rho_ready = True
    potential_ready = True
    forces_ready = False
    stress_ready = False
    pwproj_ready = False
    nband = 1
    kb_rank = 1

    def __init__(self, npt: int, *, fail_reader: bool = False) -> None:
        self.ngrid_x = int(npt)
        self.ngrid_y = 1
        self.ngrid_z = 1
        self.reader_calls: list[str] = []
        self._fail_reader = bool(fail_reader)

    def rho_g(self) -> np.ndarray:
        self.reader_calls.append("rho_g")
        if self._fail_reader:
            raise AssertionError("大结果说明不得读取整场")
        return np.arange(self.ngrid_x, dtype=np.complex128)


class _NoReaderProbe:
    """GPU 句柄发现桩：任何对 ``potential_g`` 的属性探测都直接失败。"""

    backend = "gpu"
    setup_done = True
    eigensolve_ready = False
    kb_ready = False
    rho_ready = False
    potential_ready = True
    forces_ready = False
    stress_ready = False
    pwproj_ready = False

    def __getattr__(self, name: str) -> object:
        if name == "potential_g":
            raise AssertionError("resident_handles 不得探测 potential_g reader")
        raise AttributeError(name)


class _ProjectionStub:
    """两条投影 record 的桩：``pwproj_p``/``map_wave`` 被调用即失败。"""

    backend = "gpu"
    pwproj_ready = True
    kb_ready = True

    def __init__(self, rows: int, columns: int) -> None:
        self._rows = int(rows)
        self._columns = int(columns)

    def wave_count(self, ik: int) -> int:
        assert int(ik) == 0
        return self._rows

    @property
    def pwproj_column_total(self) -> int:
        return self._columns

    @property
    def kb_rank(self) -> int:
        return self._columns

    @property
    def pwproj_nspecies(self) -> int:
        return 2

    @property
    def pwproj_natom(self) -> int:
        return 3

    def pwproj_columns(self, kappa: int) -> int:
        return self._columns // 2

    def pwproj_angular_momenta(self, kappa: int) -> np.ndarray:
        return np.array([0, 1], dtype=np.int32)

    def pwproj_radial_indices(self, kappa: int) -> np.ndarray:
        return np.array([0, 0], dtype=np.int32)

    def kb_c_block_offsets(self) -> list[int]:
        return [0, self._columns // 2, self._columns]

    def pwproj_p(self, ik: int) -> np.ndarray:
        raise AssertionError("投影 record 不得读取 pwproj_p 系数")

    def map_wave(self, ik: int) -> object:
        raise AssertionError("投影 record 不得构造 public map")


def test_exact_shape_and_wave_count_threads_multik() -> None:
    """多 k（含非零、不等球长）下 ``wave_count``/``exact_shape`` 逐 k 精确。"""
    k_cart = np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05], [0.23, 0.13, -0.09]])
    session = make_session(k_cart=k_cart)
    try:
        _allocate_threads(session, 16)
        counts = [int(session.wave_count(ik)) for ik in range(int(session.nk))]
        assert counts == [int(session.map_wave(ik).ngmax) for ik in range(int(session.nk))]
        assert len(set(counts)) > 1, "该夹具须有不等球长（否则分不清逐 k 与全局最大值）"
        for ik, count in enumerate(counts):
            assert exact_shape(session, "wfc", ik) == (16, count)
            assert exact_shape(session, "hpsi_apply", ik) == (16, count)
            assert exact_shape(session, "kb_p", ik) == (count, int(session.kb_rank))
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        for name in ("rho_grid", "potential_grid_field", "rho_g", "rho_complex"):
            assert exact_shape(session, name) == (npt,)
        with pytest.raises(LookupError):
            exact_shape(session, "evals", 0)
        with pytest.raises(ValueError):
            session.wave_count(-1)
        with pytest.raises(ValueError):
            session.wave_count(int(session.nk))
        with pytest.raises(ValueError):
            exact_shape(session, "wfc", None)
    finally:
        session.close()


def test_exact_shape_follows_resetup_and_clean() -> None:
    """重新 setup/allocate 后形状随新几何/带数更新；clean 后真实拒绝。"""
    session = make_session(k_cart=np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05]]))
    try:
        _allocate_threads(session, 4)
        first_npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        first_count = int(session.wave_count(0))
        assert exact_shape(session, "wfc", 0) == (4, first_count)
        cell = np.array([[8.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 10.0]])
        session.setup(cell.ravel(), 8.0, np.zeros((1, 3)))
        _allocate_threads(session, 8)
        second_npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        assert second_npt != first_npt
        assert int(session.nband) == 8 and int(session.nk) == 1
        assert exact_shape(session, "wfc", 0) == (8, int(session.wave_count(0)))
        assert exact_shape(session, "rho_grid") == (second_npt,)
        with pytest.raises(ValueError):
            exact_shape(session, "pwproj_p", 0)
        with pytest.raises(ValueError):
            exact_shape(session, "kb_p", 99)
        session.clean()
        with pytest.raises(RuntimeError):
            session.wave_count(0)
        with pytest.raises(ValueError):
            exact_shape(session, "wfc", 0)
        with pytest.raises(ValueError):
            exact_shape(session, "rho_grid")
        with pytest.raises(ValueError):
            exact_shape(session, "pwproj_p", 0)
        with pytest.raises(ValueError):
            exact_shape(session, "kb_p", 0)
    finally:
        session.close()


def test_field_meta_threshold_is_real_elements_and_keeps_schema(tool_sessions) -> None:
    """4096 元素内联（复数 real/imag）；4097 元素不读整场、只回 shape/句柄。"""
    spec = spec_of_field("rho_g")
    small = _ThresholdStub(4096)
    large = _ThresholdStub(4097, fail_reader=True)
    small_id = tool_sessions(small)
    large_id = tool_sessions(large)
    small_record = field_meta("probe", small_id, "rho_g", diagnostics={"probe": 1})
    large_record = field_meta("probe", large_id, "rho_g", diagnostics={"probe": 1})
    assert small.reader_calls == ["rho_g"]
    assert large.reader_calls == []
    assert small_record["data"]["real"][:2] == [0.0, 1.0]
    assert len(small_record["data"]["real"]) == 4096
    assert large_record["data"] is None
    for record, session_id, shape in (
        (small_record, small_id, [4096]),
        (large_record, large_id, [4097]),
    ):
        assert record["schema_version"] == "1"
        assert record["quantity"] == "rho_g"
        assert record["format"]["dtype"] == np.dtype(spec.dtype).name
        assert record["format"]["shape"] == shape
        assert record["handles"] == {"rho_g": f"buf://session/{session_id}/rho_g"}
        assert record["provenance"]["inputs"] == [f"buf://session/{session_id}/rho_g"]
        assert record["diagnostics"] == {"probe": 1}


def test_field_meta_six_large_results_skip_read_but_small_wfc_inlines(tool_sessions) -> None:
    """六个默认结果 >4096 不调 reader；小 ``wfc`` 仍读并内联（原路不变）。"""
    assert DEFAULT_RESULT_FIELDS == frozenset(
        {"hpsi_apply", "wfc", "rho_grid", "potential_grid_field", "rho_g", "rho_complex"}
    )
    large = make_session(k_cart=np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05]]))
    _allocate_threads(large, 16)
    large_id = tool_sessions(large)
    fields = (
        ("wfc", 0, "wfc"),
        ("hpsi_apply", 0, "hpsi_apply"),
        ("rho_grid", None, "rho_grid"),
        ("potential_grid_field", None, "potential_grid_field"),
        ("rho_g", None, "rho_g"),
        ("rho_complex", None, "rho_complex"),
    )
    for name, ik, accessor in fields:
        kwargs = {} if ik is None else {"kpoint": ik}
        with patch.object(large, accessor, wraps=getattr(large, accessor)) as spy:
            record = field_meta("probe", large_id, name, **kwargs)
        assert spy.call_count == 0, f"{name} 说明路径不得读整场"
        assert record["data"] is None
        assert record["format"]["shape"] == list(exact_shape(large, name, ik))
        assert record["handles"] == {name: f"buf://session/{large_id}/{name}"}

    small = make_session()
    _allocate_threads(small, 4)
    small_id = tool_sessions(small)
    with patch.object(small, "wfc", wraps=small.wfc) as spy:
        small_record = field_meta("probe", small_id, "wfc", kpoint=0)
    assert spy.call_count == 1
    assert small_record["format"]["shape"] == [4, int(small.wave_count(0))]
    assert np.asarray(small_record["data"]["real"]).shape == (4, int(small.wave_count(0)))
    assert "imag" in small_record["data"]
    with patch.object(small, "rho_grid", wraps=small.rho_grid) as spy:
        grid_record = field_meta("probe", small_id, "rho_grid")
    assert spy.call_count == 0 and grid_record["data"] is None


def test_field_meta_rejects_bad_index_not_ready_closed_and_failed_primitive(tool_sessions) -> None:
    """坏 k/未备料/clean/失败原语不因免取数被掩盖或假成功。"""
    ready = make_session()
    _allocate_threads(ready, 16)
    ready_id = tool_sessions(ready)
    with pytest.raises(ValueError):
        field_meta("probe", ready_id, "wfc", kpoint=99)
    with pytest.raises(ValueError):
        field_meta("probe", ready_id, "wfc", kpoint=-1)

    bare = Session()
    bare_id = tool_sessions(bare)
    with pytest.raises(ValueError):
        field_meta("probe", bare_id, "rho_grid")
    with pytest.raises((ValueError, RuntimeError)):
        field_meta("probe", bare_id, "wfc", kpoint=0)
    bare.setup(np.asarray(SI_CELL_BOHR).ravel(), 8.0, np.zeros((1, 3)))
    failed = potential_grid(bare_id)
    assert "error" in failed and failed["handles"] == {} and failed["data"] is None

    ready.clean()
    with pytest.raises((ValueError, RuntimeError)):
        field_meta("probe", ready_id, "rho_grid")


def test_resident_handles_hides_gpu_potential_g_without_reader_probe() -> None:
    """GPU ``potential_g`` 无公开 reader ⇒ 静态跳过（不探属性），显式读仍 no_reader。"""
    assert NO_PUBLIC_READER_FIELDS == frozenset({"potential_g"})
    probe = _NoReaderProbe()
    handles = resident_handles(probe, "s")
    assert "potential_g" not in handles
    assert {"rho_grid", "rho_g", "potential_grid_field", "vh_g", "vloc_g"} <= set(handles)
    with pytest.raises(RegistryError) as error:
        read_field(_ThresholdStub(1), spec_of_field("potential_g"), None)
    assert error.value.code == NO_READER


def test_threads_empty_pwproj_channels_zero_columns_match_readers(tool_sessions) -> None:
    """threads 空通道：零列 shape/两条 record 与显式 reader 同形状。"""
    session = make_session(k_cart=np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05]]))
    try:
        session.allocate_eigensolve(4, SI_EXPANSION)
        with pytest.raises(ValueError):
            exact_shape(session, "kb_p", 0)
        with pytest.raises(ValueError):
            exact_shape(session, "pwproj_p", 0)
        channel = np.array([0], dtype=np.int32)
        empty = np.array([], dtype=np.int32)
        session.allocate_kb(channel, 1)
        session.allocate_forces(
            1, [channel], [1], np.zeros(1, dtype=np.uint8), np.zeros(0, dtype=np.int32), 16.0
        )
        with pytest.raises(ValueError):
            exact_shape(session, "pwproj_p", 0)
        session.allocate_pwproj(1, [empty], [empty], [1])
        assert session.pwproj_ready and int(session.pwproj_column_total) == 0
        session_id = tool_sessions(session)
        pwproj_spec = spec_of_field("pwproj_p")
        kb_spec = spec_of_field("kb_p")
        for ik in range(int(session.nk)):
            ng = int(session.wave_count(ik))
            assert exact_shape(session, "pwproj_p", ik) == (ng, 0)
            record = _pwproj_record(session, session_id, ik)
            assert record["data"] is None
            assert record["format"]["shape"] == [ng, 0]
            assert record["diagnostics"]["shape"] == [ng, 0]
            assert record["diagnostics"]["ncol"] == 0
            assert record["diagnostics"]["columns_by_species"] == [0]
            assert session.pwproj_p(ik).shape == (ng, 0)
            assert read_field(session, pwproj_spec, ik).shape == (ng, 0)
        ng0 = int(session.wave_count(0))
        kb_shape = (ng0, int(session.kb_rank))
        assert exact_shape(session, "kb_p", 0) == kb_shape
        kb_record = _pwproj_kb_record(session, session_id, 0)
        assert kb_record["data"] is None
        assert kb_record["format"]["shape"] == list(kb_shape)
        assert kb_record["diagnostics"]["shape"] == list(kb_shape)
        assert kb_record["diagnostics"]["ncol"] == int(session.kb_rank)
        assert session.kb_p(0).shape == kb_shape
        assert read_field(session, kb_spec, 0).shape == kb_shape
    finally:
        session.close()


@pytest.mark.parametrize("rows,columns", [(2, 2), (100, 100), (2, 0)])
def test_projection_records_share_exact_shape_and_never_read_coefficients(
    rows: int, columns: int
) -> None:
    """两条投影 record 小/大都不内联、不读系数、不构造 public map。"""
    session = _ProjectionStub(rows, columns)
    p_record = _pwproj_record(session, "s", 0)
    assert p_record["data"] is None
    assert p_record["format"]["shape"] == [rows, columns]
    assert p_record["handles"] == {"pwproj_p": "buf://session/s/pwproj_p"}
    assert p_record["provenance"]["inputs"] == ["buf://session/s/pwproj_p"]
    assert p_record["diagnostics"]["shape"] == [rows, columns]
    assert p_record["diagnostics"]["ncol"] == columns
    assert p_record["diagnostics"]["column_order"] == "(l,ζ)→m→atom；物种升序相接"

    kb_record = _pwproj_kb_record(session, "s", 0)
    assert kb_record["data"] is None
    assert kb_record["format"]["shape"] == [rows, columns]
    assert kb_record["handles"] == {"kb_p": "buf://session/s/kb_p"}
    assert kb_record["provenance"]["inputs"] == []
    assert kb_record["diagnostics"]["shape"] == [rows, columns]
    assert kb_record["diagnostics"]["ncol"] == columns
    assert kb_record["diagnostics"]["kb_block_offsets"] == [0, columns // 2, columns]
    assert kb_record["diagnostics"]["kb_columns_by_species"] == [columns // 2, columns // 2]
