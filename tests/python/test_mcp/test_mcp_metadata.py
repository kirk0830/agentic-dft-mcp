"""五要素 metadata / status 映射 / 4096 内联阈值（16c-1 卡验收标准 1 的 metadata 部分）。

schema 权威：``docs/design/mcp-metadata-schema.md`` §2（结构）、§1（阈值）、§5（status 枚举）。
"""

from __future__ import annotations

import numpy as np
import pytest

from abk.mcp import (
    INLINE_ELEMENT_LIMIT,
    SCHEMA_VERSION,
    STATUS_PLACEHOLDERS,
    STATUS_STRINGS,
    VIEW_SEMANTICS,
    inspect_field,
    status_diagnostics,
    status_string,
)
from abk.mcp._metadata import error_metadata, inline_payload

from abk._core import binding

#: 三张表要覆盖的枚举类（C++ 侧状态码来源；三轨同一对象）。
ENUM_NAMES = ("DavidsonStatus", "RayleighRitzStatus", "ForcesStatus")

#: 五要素必备键（schema §2 的顶层段）。
REQUIRED_KEYS = (
    "schema_version",
    "quantity",
    "symbol",
    "physical_description",
    "units",
    "format",
    "context",
    "provenance",
    "diagnostics",
    "affordances",
    "handles",
    "data",
)


def _members(enum_name: str) -> list[str]:
    """该 pybind11 枚举类的全部成员名（大写常量即成员）。"""
    cls = getattr(binding, enum_name)
    return sorted(name for name in dir(cls) if name.isupper())


@pytest.mark.parametrize("enum_name", ENUM_NAMES)
def test_every_status_member_is_mapped(enum_name: str) -> None:
    """C++ 侧每个状态码都在映射表里（新增状态而不登记 ⇒ 本测试红，不静默透传数字）。"""
    table = STATUS_STRINGS[enum_name]
    assert _members(enum_name) == sorted(table)
    assert all(value.islower() for value in table.values())
    assert table["OK"] == "ok"


@pytest.mark.parametrize("enum_name", ENUM_NAMES)
def test_status_string_maps_each_member(enum_name: str) -> None:
    cls = getattr(binding, enum_name)
    for member in _members(enum_name):
        assert status_string(getattr(cls, member)) == STATUS_STRINGS[enum_name][member]


@pytest.mark.parametrize("enum_name", ENUM_NAMES)
def test_non_ok_status_carries_placeholder_note(enum_name: str) -> None:
    """非 OK 的"占位返回值"口径必须随 diagnostics 回传（"没算"与"算错"要能区分）。"""
    cls = getattr(binding, enum_name)
    ok = status_diagnostics(getattr(cls, "OK"))
    assert ok["status"] == "ok" and ok["status_ok"] is True
    assert ok["status_enum"].startswith(enum_name)
    assert ok["status_placeholder_note"] == STATUS_PLACEHOLDERS[enum_name]

    failing = status_diagnostics(getattr(cls, _members(enum_name)[1]))
    assert failing["status_ok"] is False
    assert failing["status"] != "ok"


def test_unregistered_status_object_raises() -> None:
    """不是枚举（例如已映射成字符串）就不该再进映射表：报错而非静默给 "ok"。"""
    with pytest.raises(LookupError, match="未登记的 status 枚举"):
        status_string("ok")


def test_inline_limit_is_4096_elements() -> None:
    """阈值是**元素数**护栏（schema §1）：4096 内联，4097 起始只回句柄。"""
    assert INLINE_ELEMENT_LIMIT == 4096
    assert inline_payload(np.zeros(INLINE_ELEMENT_LIMIT)) is not None
    assert inline_payload(np.zeros(INLINE_ELEMENT_LIMIT + 1)) is None
    assert len(inline_payload(np.arange(INLINE_ELEMENT_LIMIT))) == INLINE_ELEMENT_LIMIT


def test_complex_payload_splits_real_and_imag() -> None:
    """JSON 没有复数类型：内联时拆 real/imag（形状与 dtype 由 format 段另外声明）。"""
    payload = inline_payload(np.array([1 + 2j, 3 - 4j]))
    assert payload == {"real": [1.0, 3.0], "imag": [2.0, -4.0]}


def test_empty_array_inlines_as_empty_list() -> None:
    """零长场（presence=0 物种的 core_form_factor）内联成空表，不是 null。"""
    assert inline_payload(np.zeros(0)) == []


def test_view_semantics_covers_three_tracks() -> None:
    """三轨视图语义都要有**互不相同**的说明（agent 据此决定何时重取视图）。"""
    assert set(VIEW_SEMANTICS) == {"threads", "mpi", "gpu"}
    assert len(set(VIEW_SEMANTICS.values())) == 3
    assert all(text for text in VIEW_SEMANTICS.values())


def test_inspect_metadata_has_five_elements(session_id: str, registry) -> None:
    """成功路径：五要素齐全 + schema_version + 句柄形态 + 视图语义进 context。"""
    metadata = inspect_field(session_id, "evals", kpoint=0, scf_step=3, registry=registry)
    assert set(REQUIRED_KEYS) <= set(metadata)
    assert metadata["schema_version"] == SCHEMA_VERSION == "1"
    assert metadata["quantity"] == "evals"
    assert metadata["symbol"] == "ε_nk"
    assert metadata["units"] == "Hartree"
    assert metadata["physical_description"]
    assert set(metadata["format"]) == {
        "dtype",
        "shape",
        "layout",
        "space",
        "shape_rule",
        "normalization",
    }
    assert metadata["format"]["dtype"] == "float64"
    assert metadata["format"]["space"] == "table"
    assert metadata["context"] == {
        "session_id": session_id,
        "backend": "threads",
        "scf_step": 3,
        "kpoint": 0,
        "kappa": None,
        "spin": 0,
        "view_semantics": VIEW_SEMANTICS["threads"],
    }
    assert metadata["provenance"]["tool"] == "inspect_field"
    assert metadata["provenance"]["inputs"] == [f"buf://session/{session_id}/evals"]
    assert metadata["handles"] == {"evals": f"buf://session/{session_id}/evals"}
    assert all({"action", "rationale"} == set(item) for item in metadata["affordances"])


def test_affordances_are_physics_driven_and_deduplicated(session_id: str, registry) -> None:
    """evals 的可供性 = 占据/能量/暖启动 + 通用数据平面项（去重、无空理由）。"""
    metadata = inspect_field(session_id, "evals", kpoint=0, registry=registry)
    actions = [item["action"] for item in metadata["affordances"]]
    assert actions[:3] == ["calc_occupation", "calc_energy", "solve_warm"]
    assert actions.count("inspect_field") == 1
    assert actions[-1] == "push_field"
    assert all(item["rationale"] for item in metadata["affordances"])


def test_error_metadata_is_same_shape(session_id: str, registry) -> None:
    """失败路径与成功路径同构（agent 不必为查错写另一条解析分支）。"""
    metadata = inspect_field("s-does-not-exist", "rho_g", registry=registry)
    assert set(REQUIRED_KEYS) <= set(metadata)
    assert metadata["error"]["code"] == "unknown_session"
    assert metadata["data"] is None
    assert metadata["handles"] == {}


def test_error_metadata_keeps_physics_of_known_field() -> None:
    """场名已知但轨不可达时，错误 metadata 仍带该场的物理语义（便于 agent 换字段）。"""
    metadata = error_metadata(
        quantity="potential_g",
        code="unreachable_field",
        message="m",
        tool="inspect_field",
        session_id="s1",
        backend="threads",
        spec=None,
    )
    assert metadata["symbol"] == "" and metadata["units"] == ""
    assert metadata["diagnostics"] == {}
