"""wave-9/20c：自定义项（agent 自写算符）的契约声明 + pending 态语义（纯 Python，无数值）。

被测的是**声明与状态机**，不是数值：server 只持自定义项的**名字 + 契约**（``inputs`` 场名 +
``output`` 的 shape/dtype/units/layout），agent 的 apply 代码留在自己进程（代码永不进 server）。
本模块钉四件事：

1. **契约注册边界**：``kind="custom"`` 必须带 ``contract``；缺项 / 未知操作数 / 重复操作数 /
   output 与 ``Hψ`` 不兼容 / 空单位 / 空布局一律 :class:`ContractViolation`
   （``code="contract_violation"``，MCP 层同构回传）；内置 kind 带 ``contract`` 也报错。
2. **契约记录进项 metadata**：五要素 + ``operands`` + ``act``，与内置项同一形状
   （``describe()`` / ``session_status.expression`` / type-register 单一来源）。
3. **pending 态语义**：phase 1 记 pending（同一时刻至多一个，新 act **取代**并注明）；
   ``pending_view`` 给出提交指引；ik 不符 / 无 pending 显式报错；编辑/reset 使 pending 失效。
4. **act 边界四类同构违约**：未声明项名 / 缺项 / 错 dtype / 错 shape；合法贡献归一成
   ``complex128`` C 连续；累加按**表达式项序左结合**（浮点序真影响结果）。

数值面（三轨两轮 act 对独立参考 ≤1e-12）在
``tests/python/test_mcp/test_mcp_server_expression_custom.py``；本模块不碰 ``_core``、不跑 SCF。
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (与其它 session 测试同一导入顺序：numpy 先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.session import Session  # noqa: E402
from adm.session._expression import ExpressionOps, OperatorExpression  # noqa: E402
from adm.session._expression_custom import (  # noqa: E402
    AWAITING,
    CONTRACT_VIOLATION,
    CUSTOM_ACT,
    CUSTOM_OPERANDS,
    CUSTOM_OUTPUT_DTYPE,
    CUSTOM_OUTPUT_SHAPE,
    GROUP_OF_OPERAND,
    ContractViolation,
    accumulate,
    parse_custom_contract,
    pending_view,
    require_pending,
    signature_of,
    start_pending,
    validate_contributions,
)

#: 项级契约记录的物理五要素（与 metadata schema 同一组键）。
METADATA_FIVE = ("quantity", "symbol", "physical_description", "units", "format")

#: demo 自定义项：``α·动能`` 对角修正（测试里扮演 agent 的 numpy 自写代码）。
ALPHA_CONTRACT = {
    "inputs": ["psi", "kinetic"],
    "output": {
        "shape": ["nband", "ng_w(ik)"],
        "dtype": "complex128",
        "units": "Hartree·系数",
        "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
    },
    "physical_description": "α·动能对角修正（agent 客户端自写算符）",
}


class _ExpressionOnly(ExpressionOps):
    """只挂表达式状态/pending 的 mixin 宿主（视图/编辑/失效语义不需要驻留资源）。"""

    def __init__(self) -> None:
        self._expression = OperatorExpression()
        self.backend = "threads"
        self._expression_pending: dict[str, object] | None = None
        self.closed = False
        self.eigensolve_ready = False
        self.potential_ready = False
        self.kb_ready = False


def _items(contract: dict | None = None) -> list[dict[str, object]]:
    """一项自定义项的契约记录（``custom_items`` 的形状 + ``order``）。"""
    expression = OperatorExpression()
    expression.add("alpha_k", "custom", contract=contract or ALPHA_CONTRACT)
    return [dict(item) for item in expression.custom_items]


def test_custom_item_record_carries_five_elements_and_contract() -> None:
    """契约记录 = 五要素 + operands + act + 原样 contract（server 只持声明，不持代码）。"""
    record = parse_custom_contract("alpha_k", ALPHA_CONTRACT)
    for key in METADATA_FIVE:
        assert key in record, f"自定义项契约缺五要素键 {key!r}"
    assert record["operands"] == ["psi", "kinetic"]
    assert record["act"] == CUSTOM_ACT
    assert record["units"] == ALPHA_CONTRACT["output"]["units"]
    assert record["format"] == {
        "dtype": CUSTOM_OUTPUT_DTYPE,
        "shape": list(CUSTOM_OUTPUT_SHAPE),
        "layout": ALPHA_CONTRACT["output"]["layout"],
        "units": ALPHA_CONTRACT["output"]["units"],
    }
    assert record["contract"]["inputs"] == ["psi", "kinetic"]
    assert "code" not in record  # 契约里没有任何可执行内容
    assert record["physical_description"] == ALPHA_CONTRACT["physical_description"]


def test_custom_item_appears_in_expression_view_with_order() -> None:
    """表达式视图里自定义项与内置项同形（kind/order/五要素），且 ``is_default`` 为假。"""
    host = _ExpressionOnly()
    view = host.edit_operator_expression(
        "add", name="alpha_k", kind="custom", contract=ALPHA_CONTRACT
    )
    assert view["is_default"] is False
    item = view["items"][-1]
    assert (item["name"], item["kind"], item["order"]) == ("alpha_k", "custom", len(view["items"]) - 1)
    for key in METADATA_FIVE:
        assert key in item
    assert item["operands"] == ["psi", "kinetic"]
    # 内置项契约不受影响（自定义项不挤进闭集）。
    assert view["builtin_kinds"] == [
        "kinetic", "vloc", "vh", "vxc", "kb", "vloc_sr", "vloc_lr",
    ]


@pytest.mark.parametrize(
    "contract",
    [
        None,
        {"output": ALPHA_CONTRACT["output"]},
        {"inputs": [], "output": ALPHA_CONTRACT["output"]},
        {"inputs": ["psi", "made_up"], "output": ALPHA_CONTRACT["output"]},
        {"inputs": ["psi", "psi"], "output": ALPHA_CONTRACT["output"]},
        {"inputs": ["psi", "kinetic"]},
        {"inputs": ["psi"], "output": {"dtype": "complex128", "units": "x", "layout": "y"}},
        {
            "inputs": ["psi"],
            "output": {"shape": ["ng_w(ik)"], "dtype": "complex128", "units": "x", "layout": "y"},
        },
        {
            "inputs": ["psi"],
            "output": {
                "shape": ["nband", "ng_w(ik)"],
                "dtype": "float64",
                "units": "x",
                "layout": "y",
            },
        },
        {
            "inputs": ["psi"],
            "output": {
                "shape": ["nband", "ng_w(ik)"],
                "dtype": "complex128",
                "units": " ",
                "layout": "y",
            },
        },
        {
            "inputs": ["psi"],
            "output": {
                "shape": ["nband", "ng_w(ik)"],
                "dtype": "complex128",
                "units": "x",
                "layout": "",
            },
        },
    ],
)
def test_contract_violations_are_isomorphic(contract: object) -> None:
    """注册边界：任何契约残缺都是 ``contract_violation``（不是泛化 ValueError 文案）。"""
    error = pytest.raises(ContractViolation)
    with error as caught:
        parse_custom_contract("bad_leaf", contract)
    assert caught.value.code == CONTRACT_VIOLATION
    # 内置 kind 禁带 contract（契约固定，见 contract_of）。
    expression = OperatorExpression()
    with pytest.raises(ValueError, match="只有 kind='custom'"):
        expression.add("kinetic2", "kinetic", contract=ALPHA_CONTRACT)
    assert expression.names == ("kinetic", "vloc", "vh", "vxc", "kb")


def test_pending_start_replace_and_view() -> None:
    """phase 1 的 pending：记录 ik/签名/项，重复 phase 1 取代旧 pending 并注明。"""
    items = _items()
    first = start_pending(None, 0, items)
    assert first["superseded"] is False
    assert first["ik"] == 0
    assert [item["name"] for item in first["items"]] == ["alpha_k"]
    assert first["signature"] == signature_of(items)

    second = start_pending(first, 1, items)
    assert second["superseded"] is True and second["ik"] == 1

    view = pending_view(second)
    assert view is not None
    assert view["status"] == AWAITING
    assert view["ik"] == 1 and view["item_names"] == ["alpha_k"] and view["superseded"] is True
    assert view["submission"]["tool"] == "hpsi"
    assert view["submission"]["argument"] == "custom_contribution"
    assert view["submission"]["shape"] == list(CUSTOM_OUTPUT_SHAPE)
    assert view["submission"]["dtype"] == CUSTOM_OUTPUT_DTYPE
    assert pending_view(None) is None


def test_signature_changes_when_contract_changes() -> None:
    """签名是项名/操作数/output 的指纹：契约一改，旧 pending 就不再适用（须重做 phase 1）。"""
    other = dict(ALPHA_CONTRACT, inputs=["psi"])
    assert signature_of(_items()) != signature_of(_items(other))


def test_require_pending_names_the_fix() -> None:
    """无 pending / ik 不符都显式指路（先 phase 1，再按 pending 的 ik 提交）。"""
    with pytest.raises(ContractViolation, match="phase 1") as missing:
        require_pending(None, 0)
    assert missing.value.code == CONTRACT_VIOLATION
    pending = start_pending(None, 0, _items())
    with pytest.raises(ContractViolation, match="ik=0") as mismatch:
        require_pending(pending, 1)
    assert mismatch.value.code == CONTRACT_VIOLATION
    require_pending(pending, 0)  # 同 ik 不抛


@pytest.mark.parametrize(
    "contributions, match",
    [
        ([np.zeros((2, 3), np.complex128)], "非空"),
        ({}, "非空"),
        ({"ghost": np.zeros((2, 3), np.complex128)}, "未声明项名"),
        ({"alpha_k": np.zeros((2, 3), np.float64)}, "dtype"),
        ({"alpha_k": np.zeros((2, 4), np.complex128)}, "shape"),
    ],
)
def test_act_boundary_violations_are_isomorphic(contributions: object, match: str) -> None:
    """act 边界四类违约：非映射/未声明项名/错 dtype/错 shape → 同一 ``contract_violation``。"""
    items = _items()
    with pytest.raises(ContractViolation, match=match) as caught:
        validate_contributions(items, contributions, (2, 3))
    assert caught.value.code == CONTRACT_VIOLATION


def test_missing_item_and_valid_contribution_normalisation() -> None:
    """缺项显式报错；合法贡献归一成 complex128 且 C 连续（不静默转换错 dtype）。"""
    expression = OperatorExpression()
    expression.add("alpha_k", "custom", contract=ALPHA_CONTRACT)
    expression.add("beta_k", "custom", contract=ALPHA_CONTRACT)
    items = [dict(item) for item in expression.custom_items]
    with pytest.raises(ContractViolation, match="缺项"):
        validate_contributions(items, {"alpha_k": np.zeros((2, 3), np.complex128)}, (2, 3))
    valid = np.zeros((3, 2), np.complex128).T  # (2,3) 的 F 连续视图也算合法布局（归一成 C 连续）
    resolved = validate_contributions(items, {"alpha_k": valid, "beta_k": valid}, (2, 3))
    assert resolved["alpha_k"].dtype == np.dtype(CUSTOM_OUTPUT_DTYPE)
    assert resolved["alpha_k"].flags["C_CONTIGUOUS"]
    assert list(resolved) == ["alpha_k", "beta_k"]  # 校验按表达式项序产出


def test_accumulate_is_left_assoc_in_expression_order() -> None:
    """贡献按表达式项序左结合：浮点序真影响结果（metadata 的 float_order 口径）。"""
    unit = np.asarray([[1.0]], dtype=np.complex128)
    negative = np.asarray([[-1e16]], dtype=np.complex128)
    big = np.asarray([[1e16]], dtype=np.complex128)
    contributions = {"a": unit, "b": negative}

    keep = accumulate(big, [{"name": "a"}, {"name": "b"}], contributions)
    assert keep[0, 0] == np.complex128(0.0)  # (1e16 + 1) - 1e16 = 0
    swap = accumulate(big, [{"name": "b"}, {"name": "a"}], contributions)
    assert swap[0, 0] == np.complex128(1.0)  # (1e16 - 1e16) + 1 = 1
    single = accumulate(np.zeros((1, 1), np.complex128), [{"name": "a"}], contributions)
    assert single[0, 0] == np.complex128(1.0)


def test_edit_and_reset_invalidate_pending() -> None:
    """编辑（add/remove/reset）使已有 pending 失效，并在视图 metadata 注明。"""
    host = _ExpressionOnly()
    host.edit_operator_expression("add", name="alpha_k", kind="custom", contract=ALPHA_CONTRACT)
    host._expression_pending = start_pending(None, 0, host._expression.custom_items)
    assert host.expression_view()["pending"]["item_names"] == ["alpha_k"]

    edited = host.edit_operator_expression("add", name="alpha_k2", kind="custom", contract=ALPHA_CONTRACT)
    assert edited["pending_invalidated"] is True
    assert host.expression_view()["pending"] is None

    host._expression_pending = start_pending(None, 0, host._expression.custom_items)
    reset = host.edit_operator_expression("reset")
    assert reset["pending_invalidated"] is True and host.expression_view()["pending"] is None


def test_operand_registry_is_backed_by_facade_accessors() -> None:
    """``inputs`` 声明的每个操作数都能经 facade 读到（除 ``psi`` 走 wfc），组归属已登记。"""
    for operand in CUSTOM_OPERANDS:
        assert operand in GROUP_OF_OPERAND, f"操作数 {operand!r} 缺 allocate 组归属"
        if operand != "psi":
            assert hasattr(Session, operand), f"facade 缺操作数访问器 {operand!r}"


def test_hpsi_signature_is_frozen_across_three_tracks() -> None:
    """冻结面门：hpsi 的实参表三轨逐个相同（含 ``custom_contribution`` 缺省 None）。"""
    from adm.session._gpu.session import GpuSession
    from adm.session._mpi.session import MpiSession
    from adm.session._threads import ThreadsSession

    def table(cls: type) -> list[tuple[str, object, object]]:
        return [
            (item.name, item.kind, item.default)
            for item in inspect.signature(cls.hpsi).parameters.values()
        ]

    threads = table(ThreadsSession)
    assert threads == table(GpuSession) == table(MpiSession)
    extras = [row for row in threads if row[0] == "custom_contribution"]
    assert extras == [("custom_contribution", inspect.Parameter.POSITIONAL_OR_KEYWORD, None)]
