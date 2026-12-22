"""wave-21/E2：表达式 strategy 选路维（add 边界闭合 + 固定 canonical + pending 指纹）。

被测的是**声明维**（纯 Python，无数值）：注册表 record 的 ``strategies`` / ``canonical``、
``OperatorExpression.add`` / ``edit_operator_expression`` 的 strategy 入参、三轨支持集校验、
§7 分支闭合表的每个非法组合显式拒绝，以及 ``signature_of`` 把 strategy 纳入 pending 指纹。
数值面（默认表达式逐位）由既有 bitwise golden 与 MCP 三轨测试承担。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (与其它 session 测试同一导入顺序：numpy 先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.session._expression import ExpressionOps, OperatorExpression, contract_of  # noqa: E402
from adm.session._expression_compose import compose_hpsi  # noqa: E402
from adm.session._expression_custom import (  # noqa: E402
    signature_of,
    start_pending,
)
from adm.session._expression_kinds import (  # noqa: E402
    KIND_REGISTRY,
    kind_canonical,
    kind_strategies,
    register_kind,
)

ALPHA_CONTRACT = {
    "inputs": ["psi", "kinetic"],
    "output": {
        "shape": ["nband", "ng_w(ik)"],
        "dtype": "complex128",
        "units": "Hartree·系数",
        "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
    },
}


class _ExpressionOnly(ExpressionOps):
    """只挂表达式状态/pending 的 mixin 宿主（显式 backend 轨供 strategy 校验）。"""

    def __init__(self, backend: str = "threads") -> None:
        self._expression = OperatorExpression()
        self._expression_pending: dict[str, object] | None = None
        self.backend = backend
        self.closed = False
        self.eigensolve_ready = False
        self.potential_ready = False
        self.kb_ready = False


def test_registry_records_declare_strategy_contract_and_canonical() -> None:
    """每个内置 kind 都有 strategies 表 + canonical，公开契约无 callable（wave-21/E4 词汇扩展后）。"""
    single = ("kinetic", "vloc", "vh", "vxc", "vloc_sr", "vloc_lr")
    for kind in KIND_REGISTRY:
        strategies = kind_strategies(kind)
        assert strategies, kind
        assert kind_canonical(kind) in strategies, kind
        for name, entry in strategies.items():
            assert callable(entry["act"]), (kind, name)
            assert isinstance(entry["requires"], tuple), (kind, name)
            tracks = set(entry["tracks"])
            assert tracks and tracks <= {"threads", "mpi", "gpu"}, (kind, name)
            # wave-25/G6a：BOX_TRACKS 加 gpu（vloc_sr/vloc_lr device act 已实装）⇒ 全 kind 三轨。
            assert tracks == {"threads", "mpi", "gpu"}, (kind, name)
        public = contract_of(kind)
        assert public["canonical"] == kind_canonical(kind)
        assert public["strategies"] == list(strategies)
        assert "combine" not in public and "act" in public
        json.dumps(public)  # 公开契约必须 JSON 友好（无 callable 泄漏）
        if kind in single:
            assert list(strategies) == [kind_canonical(kind)], kind
    assert list(kind_strategies("kb")) == ["reciprocal", "box_uniform", "box_spherical"]
    assert kind_canonical("kb") == "reciprocal"
    assert list(kind_strategies("vloc_sr")) == ["box_uniform"]
    assert kind_canonical("vloc_sr") == "box_uniform"
    assert list(kind_strategies("vloc_lr")) == ["reciprocal"]


def test_default_expression_items_show_strategy_and_canonical() -> None:
    """默认表达式的每项视图带当前 strategy / canonical / strategies 词表。"""
    expression = OperatorExpression()
    view = expression.describe()
    assert view["is_default"] is True
    assert expression.builtin_strategies == ("reciprocal",) * len(view["items"])
    for item in view["items"]:
        assert item["strategy"] == "reciprocal"
        assert item["canonical"] == "reciprocal"
        # 默认五项都省略策略 ⇒ canonical reciprocal；策略词表随注册表（kb 多两条小盒策略）。
        assert item["strategies"] == list(kind_strategies(item["kind"]))


def test_add_without_strategy_uses_documented_canonical() -> None:
    """省略 strategy = 固定成文的 canonical（非启发式）；单策略 kind 显式/省略等价。"""
    omitted = OperatorExpression()
    omitted.add("kinetic_extra", "kinetic")
    explicit = OperatorExpression()
    explicit.add("kinetic_extra", "kinetic", strategy="reciprocal")
    assert omitted.describe()["items"][-1] == explicit.describe()["items"][-1]
    assert omitted.describe()["items"][-1]["strategy"] == "reciprocal"
    assert omitted.is_default is False


def test_unknown_strategy_rejected_at_add_boundary_state_unchanged() -> None:
    """未知策略 / 该 kind 无此策略在 add 边界显式 ValueError（禁止拖到 act 才炸/静默降级）。"""
    expression = OperatorExpression()
    with pytest.raises(ValueError, match="不支持 strategy"):
        expression.add("kinetic_extra", "kinetic", strategy="box_uniform")
    assert expression.names == ("kinetic", "vloc", "vh", "vxc", "kb")

    host = _ExpressionOnly()
    before = host.expression_view()
    with pytest.raises(ValueError, match="不支持 strategy"):
        host.edit_operator_expression(
            "add", name="kinetic_extra", kind="kinetic", strategy="box_uniform"
        )
    assert host.expression_view() == before


def test_unsupported_track_rejected_at_add_boundary_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """strategy.tracks 不支持当前会话轨 ⇒ add 边界显式拒绝（显式与省略均查，禁降级）。"""
    record = dict(KIND_REGISTRY["kinetic"])
    strategies = dict(record["strategies"])  # type: ignore[arg-type]
    strategies["reciprocal"] = {
        **strategies["reciprocal"],
        "tracks": ("threads",),
    }
    record["strategies"] = strategies
    monkeypatch.setitem(KIND_REGISTRY, "kinetic", record)

    mpi_host = _ExpressionOnly(backend="mpi")
    with pytest.raises(ValueError, match="不支持当前会话轨"):
        mpi_host.edit_operator_expression(
            "add", name="kinetic_extra", kind="kinetic", strategy="reciprocal"
        )
    with pytest.raises(ValueError, match="不支持当前会话轨"):
        mpi_host.edit_operator_expression("add", name="kinetic_extra", kind="kinetic")
    assert mpi_host.expression_view()["names"] == ["kinetic", "vloc", "vh", "vxc", "kb"]

    threads_host = _ExpressionOnly(backend="threads")
    view = threads_host.edit_operator_expression(
        "add", name="kinetic_extra", kind="kinetic", strategy="reciprocal"
    )
    assert view["items"][-1]["strategy"] == "reciprocal"


def test_box_strategy_gpu_track_add_boundary() -> None:
    """wave-25/G6a BOX_TRACKS 加 gpu：gpu 会话可 add vloc_sr/vloc_lr 小盒项；未知轨仍 ValueError。"""
    gpu_host = _ExpressionOnly(backend="gpu")
    sr = gpu_host.edit_operator_expression(
        "add", name="sr", kind="vloc_sr", strategy="box_uniform"
    )
    assert sr["items"][-1]["kind"] == "vloc_sr"
    assert sr["items"][-1]["strategy"] == "box_uniform"
    lr = gpu_host.edit_operator_expression(
        "add", name="lr", kind="vloc_lr", strategy="reciprocal"
    )
    assert lr["items"][-1]["kind"] == "vloc_lr"
    with pytest.raises(ValueError, match="不支持当前会话轨"):
        _ExpressionOnly(backend="cuda").edit_operator_expression(
            "add", name="sr", kind="vloc_sr", strategy="box_uniform"
        )


def test_custom_kind_rejects_strategy_at_add_boundary() -> None:
    """custom 无 strategy 维：带 strategy 即 add 边界显式拒绝（不静默忽略）。"""
    expression = OperatorExpression()
    with pytest.raises(ValueError, match="没有 strategy 维"):
        expression.add(
            "alpha_k", "custom", contract=ALPHA_CONTRACT, strategy="reciprocal"
        )
    assert expression.names == ("kinetic", "vloc", "vh", "vxc", "kb")
    expression.add("alpha_k", "custom", contract=ALPHA_CONTRACT)
    assert "strategy" not in expression.describe()["items"][-1]


def test_strategy_rejected_for_remove_and_reset() -> None:
    """strategy 只对 add 有意义；remove/reset 带 strategy 显式拒绝且状态不变。"""
    host = _ExpressionOnly()
    with pytest.raises(ValueError, match="只在 op='add'"):
        host.edit_operator_expression("remove", name="kb", strategy="reciprocal")
    with pytest.raises(ValueError, match="只在 op='add'"):
        host.edit_operator_expression("reset", strategy="reciprocal")
    assert host.expression_view()["is_default"] is True


def test_strategy_in_pending_signature_and_edit_invalidation() -> None:
    """pending 签名纳入 strategy 指纹；带 strategy 的编辑使旧 pending 失效。"""
    base_item = OperatorExpression().describe()["items"][0]
    switched = {**base_item, "strategy": "box_uniform"}
    assert signature_of([base_item]) != signature_of([switched])

    host = _ExpressionOnly()
    host.edit_operator_expression("add", name="alpha_k", kind="custom", contract=ALPHA_CONTRACT)
    host._expression_pending = start_pending(None, 0, host._expression.custom_items)
    edited = host.edit_operator_expression(
        "add", name="kinetic_extra", kind="kinetic", strategy="reciprocal"
    )
    assert edited["pending_invalidated"] is True
    assert host.expression_view()["pending"] is None


def test_register_kind_rejects_malformed_strategy_records() -> None:
    """注册记录违约（缺 strategies / canonical 越界 / act 非可调用 / 未知轨）显式拒绝。"""
    base = dict(KIND_REGISTRY["kinetic"])
    bad_records = []
    missing = dict(base)
    missing["strategies"] = {}
    bad_records.append(missing)
    canonical = dict(base)
    canonical["canonical"] = "box_uniform"
    bad_records.append(canonical)
    act = dict(base)
    act["strategies"] = {"reciprocal": {**base["strategies"]["reciprocal"], "act": None}}
    bad_records.append(act)
    track = dict(base)
    track["strategies"] = {
        "reciprocal": {**base["strategies"]["reciprocal"], "tracks": ("cuda",)}
    }
    bad_records.append(track)
    for record in bad_records:
        with pytest.raises(ValueError):
            register_kind("probe", record)
    assert "probe" not in KIND_REGISTRY


def test_compose_strategy_list_must_align_with_kinds() -> None:
    """compose_hpsi 的 strategies 与 kinds 必须逐位对应（长度不符显式拒绝）。"""
    with pytest.raises(ValueError, match="不逐位对应"):
        compose_hpsi(
            object(),
            0,
            np.zeros((1, 1), dtype=np.complex128),
            ["kinetic"],
            strategies=["reciprocal", "reciprocal"],
        )
