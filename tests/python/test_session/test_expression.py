"""wave-9/20b：``OperatorExpression`` 会话状态契约（纯 Python，无数值）。

被测的是**声明**，不是数值：算符表达式 ``H = K + Vloc + Vh + Vxc + KB`` 是会话状态数据
（只加号、项名唯一、内置 kind 封闭五项、构造/编辑惰性，求值发生在 ``hpsi``）。本模块钉三件事：

1. **默认表达式**：项序 ``[K, Vloc, Vh, Vxc, KB]``、``is_default`` 为真、``describe()`` 里的
   act 路径是 ``fast-path``（默认 ⇒ 整段委托现 ``hpsi``，逐位）。项序/项名任何偏离都不再是默认
   （逐位承诺只对默认表达式成立）。
2. **编辑语义**（声明式、惰性）：``add`` / ``remove`` / ``reset`` 的 round-trip 与非法输入
   ——重名 / 空名 / 未知 kind / ``custom``（属 wave-9/20c，显式报错指路）/ 未知项名 / 删到空，
   一律 ``ValueError``（空算符和的 ``Hψ`` 恒零，不静默给出）。
3. **项契约记录**：``contract_of`` 对每个内置 kind 给出五要素（quantity / symbol /
   physical_description / units / format）+ ``operands``（读哪些驻留操作数）+ ``act``
   （该项在 act 里怎么作用），这是 MCP / type-register 的单一来源。

数值面（默认 act 逐位 / 非默认 act 对 numpy 参考组合 ≤1e-12 × 三轨）在
``tests/python/test_mcp/test_mcp_server_expression.py``；本模块不碰 ``_core``、不跑 SCF。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  (与其它 session 测试同一导入顺序：numpy 先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.session._expression import (  # noqa: E402
    ACT_PATH_DEFAULT,
    ACT_PATH_REFERENCE,
    BUILTIN_KINDS,
    DEFAULT_ITEMS,
    POTENTIAL_KINDS,
    ExpressionOps,
    OperatorExpression,
    contract_of,
)

#: 项级契约记录的物理五要素（与 metadata schema 同一组键）。
METADATA_FIVE = ("quantity", "symbol", "physical_description", "units", "format")

#: 默认项序的物理视图（用户提议的五项分解，introspection 用）。
DEFAULT_ORDER = ("kinetic", "vloc", "vh", "vxc", "kb")


class _ExpressionOnly(ExpressionOps):
    """只挂表达式状态的 mixin 宿主（视图/编辑/守卫都不需要 backend 驻留资源）。"""

    def __init__(self) -> None:
        self._expression = OperatorExpression()
        self.backend = "threads"
        self.closed = False
        self.eigensolve_ready = False
        self.potential_ready = False
        self.kb_ready = False


def test_default_expression_is_default_and_ordered() -> None:
    """默认表达式 = ``[K, Vloc, Vh, Vxc, KB]``，``is_default`` 真，act 路径 fast-path。"""
    expression = OperatorExpression()
    assert expression.is_default is True
    assert expression.names == DEFAULT_ORDER
    assert expression.kinds == DEFAULT_ORDER
    assert tuple(name for name, _kind in DEFAULT_ITEMS) == DEFAULT_ORDER

    view = expression.describe()
    assert view["is_default"] is True
    assert view["act_path"] == ACT_PATH_DEFAULT
    assert view["names"] == list(DEFAULT_ORDER)
    assert view["kinds"] == list(DEFAULT_ORDER)
    assert view["default_names"] == list(DEFAULT_ORDER)
    assert view["builtin_kinds"] == list(BUILTIN_KINDS)
    assert "20c" in str(view["custom_kind_support"])
    assert "逐位" in str(view["act_description"])
    # reference-composition 的口径（非默认才用）必须也在说明里，agent 才知道两条路不同。
    assert "reference-composition" in str(view["act_description"])


def test_describe_items_carry_contract_and_order() -> None:
    """``describe()`` 的每项 = 项名 + kind + 序号 + 五要素契约（不是裸字符串）。"""
    view = OperatorExpression().describe()
    items = view["items"]
    assert [item["name"] for item in items] == list(DEFAULT_ORDER)
    assert [item["order"] for item in items] == list(range(len(DEFAULT_ORDER)))
    for item in items:
        assert item["kind"] == item["name"]
        assert item["units"] == "Hartree"
        assert isinstance(item["format"], dict) and item["format"]["dtype"]
        assert isinstance(item["operands"], list) and item["operands"]
        assert str(item["act"])
        for key in METADATA_FIVE:
            assert key in item, f"项 {item['name']!r} 的契约缺五要素键 {key!r}"


def test_add_then_remove_round_trip_returns_to_default() -> None:
    """add 追加到尾部、remove 摘掉 ⇒ 逐位回到默认（项名与项序同时相等）。"""
    expression = OperatorExpression()
    expression.add("kinetic2", "kinetic")
    assert expression.names == DEFAULT_ORDER + ("kinetic2",)
    assert expression.is_default is False
    assert expression.describe()["act_path"] == ACT_PATH_REFERENCE

    expression.remove("kinetic2")
    assert expression.names == DEFAULT_ORDER
    assert expression.is_default is True
    assert expression.describe()["act_path"] == ACT_PATH_DEFAULT


def test_remove_then_add_same_item_is_not_default() -> None:
    """项名与 kind 都对、但**项序**变了 ⇒ 不是默认表达式（逐位承诺只对默认项序成立）。"""
    expression = OperatorExpression()
    expression.remove("vloc")
    expression.add("vloc", "vloc")
    assert set(expression.names) == set(DEFAULT_ORDER)
    assert expression.names[-1] == "vloc"
    assert expression.is_default is False


def test_reset_restores_default_sequence() -> None:
    """reset 把任意编辑过的表达式整段恢复成默认项序（逐位回快路径的唯一入口）。"""
    expression = OperatorExpression()
    expression.remove("vh").add("vh", "vh").add("extra_vh", "vh").add("extra_t", "kinetic")
    assert expression.is_default is False
    expression.reset()
    assert expression.names == DEFAULT_ORDER
    assert expression.kinds == DEFAULT_ORDER
    assert expression.is_default is True


def test_duplicate_and_blank_names_raise() -> None:
    """项名唯一：重名与空名都显式报错（空 name 是 op='add' 的漏参）。"""
    expression = OperatorExpression()
    with pytest.raises(ValueError, match="已存在"):
        expression.add("kinetic", "kinetic")
    with pytest.raises(ValueError, match="不能为空"):
        expression.add("  ", "kinetic")
    # 报错不改变状态（编辑是原子的数据变换）。
    assert expression.names == DEFAULT_ORDER


def test_unknown_kind_and_custom_kind_raise() -> None:
    """kind 封闭五项：未知 kind 报错；``custom`` 单独指路 wave-9/20c（不是"没实现"）。"""
    expression = OperatorExpression()
    with pytest.raises(ValueError, match="未知算符 kind"):
        expression.add("hf", "hf")
    with pytest.raises(ValueError, match="20c"):
        expression.add("agent_leaf", "custom")
    assert expression.names == DEFAULT_ORDER
    assert "custom" not in BUILTIN_KINDS


def test_remove_unknown_name_and_empty_expression_raise() -> None:
    """未知项名报错；删到空也报错（空算符和的 Hψ 恒零，要回默认请 reset）。"""
    expression = OperatorExpression()
    with pytest.raises(ValueError, match="没有项"):
        expression.remove("nope")
    for name in DEFAULT_ORDER[:-1]:
        expression.remove(name)
    assert expression.names == ("kb",)
    with pytest.raises(ValueError, match="不能删到空"):
        expression.remove("kb")
    assert expression.names == ("kb",)


def test_contract_of_builtin_kinds_exposes_five_elements() -> None:
    """每个内置 kind 的契约记录：五要素齐全 + 操作数 + act 动作（单一来源，不是两处抄写）。"""
    for kind in BUILTIN_KINDS:
        record = contract_of(kind)
        for key in METADATA_FIVE:
            assert key in record, f"{kind} 缺五要素键 {key!r}"
        assert record["units"] == "Hartree"
        assert isinstance(record["operands"], list) and record["operands"]
        assert record["physical_description"]
        assert record["format"]["dtype"]
    # 势组同组：同一 act 动作（G 空间先求和再单次 FFT 往返），不是各做一次往返。
    # wave-21/E4：范围分离 vloc 的长程 kind `vloc_lr` 也进势组（与其倒空间单次往返同语义）。
    acts = {contract_of(kind)["act"] for kind in POTENTIAL_KINDS}
    assert acts == {"potential_g_sum_then_single_fft_roundtrip"}
    assert set(POTENTIAL_KINDS) == {"vloc", "vh", "vxc", "vloc_lr"}
    # 新 kind（E4+ADR-0062）：vloc_sr 独占 group local_box + canonical box_uniform；vloc_lr 势组。
    assert contract_of("vloc_sr")["canonical"] == "box_uniform"
    assert contract_of("vloc_sr")["group"] == "local_box"
    assert contract_of("vloc_lr")["canonical"] == "reciprocal"
    # KB 的约定钉在契约里：1/Ω（volume 是操作数之一）。
    assert contract_of("kb")["act"] == "matrix_free_gemv_sandwich"
    assert "volume" in contract_of("kb")["operands"]
    assert contract_of("kinetic")["act"] == "g_space_diagonal_multiply"


def test_expression_ops_edits_are_declarative_and_validated() -> None:
    """``ExpressionOps`` 的编辑原语：入参校验同构、返回值是编辑后的视图（不触驻留资源）。"""
    host = _ExpressionOnly()
    assert host.expression_view()["is_default"] is True

    view = host.edit_operator_expression("remove", name="kb")
    assert view["is_default"] is False
    assert "kb" not in view["names"]
    assert view["items"][0]["name"] == "kinetic"

    restored = host.edit_operator_expression("reset")
    assert restored["is_default"] is True

    with pytest.raises(ValueError, match="需要 name 与 kind"):
        host.edit_operator_expression("add", name="lonely")
    with pytest.raises(ValueError, match="需要 name"):
        host.edit_operator_expression("remove")
    with pytest.raises(ValueError, match="未知 op"):
        host.edit_operator_expression("multiply", name="kb", kind="kb")
    assert host.expression_view()["is_default"] is True


def test_non_default_act_requires_the_matching_group() -> None:
    """非默认 act 取的是**驻留操作数**：缺组时点名缺哪一组（不是静默给零）。"""
    host = _ExpressionOnly()
    with pytest.raises(RuntimeError, match="eigensolve"):
        host._require_expression_ready(("kinetic",))
    host.eigensolve_ready = True
    with pytest.raises(RuntimeError, match="potential"):
        host._require_expression_ready(("kinetic", "vh"))
    host.potential_ready = True
    with pytest.raises(RuntimeError, match="kb 组"):
        host._require_expression_ready(("kinetic", "kb"))
    host.kb_ready = True
    host._require_expression_ready(("kinetic", "vh", "kb"))  # 全就绪：不抛
    # 纯动能表达式不需要势组与 KB 组（取的操作数本来就不存在）。
    host.potential_ready = False
    host.kb_ready = False
    host._require_expression_ready(("kinetic",))


def test_kinetic_multiple_kinds_are_additive_multiples() -> None:
    """同一 kind 可重复出现（加法语义下即该项的倍数）——项名不同即可共存。"""
    expression = OperatorExpression()
    expression.add("kinetic_x2", "kinetic")
    assert expression.kinds.count("kinetic") == 2
    assert expression.is_default is False
    # 重复项与默认项共享同一份契约记录（只读），describe 再复制一层给调用方。
    items = expression.describe()["items"]
    assert [item["order"] for item in items] == list(range(len(items)))
    assert np.array_equal(
        np.asarray([item["kind"] for item in items]),
        np.asarray(list(DEFAULT_ORDER) + ["kinetic"]),
    )
