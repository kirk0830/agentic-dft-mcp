"""wave-11/22d：client 侧 mod 代码重挂的**纯 Python 门**（loader / 代码约定 / 契约校验 / 载荷）。

被测对象：:mod:`adm.session._mod_client`（``load_code_refs`` / ``compute_contributions`` /
``contribution_payload``）。本文件不 import ``adm._core``、不 import ``mcp``，故 CI python-pure
（不构建 C++ 扩展）照常跑——loader 与契约是纯声明层逻辑。涉 session/act 的三轨实证在
``tests/python/test_mcp/test_mcp_server_mod_client.py``（挂 MCP + ``_core`` skipif）。

钉五件事：

1. **约定提取**：code 文件 → ``{项名: 条目}``（``TERM`` + ``contribute`` + 契约归一）；
2. **违约同构**：文件/import 违约 ``mod_format_error``、约定/契约/输出违约
   ``contract_violation``（与 server 注册/act 边界同一组 code）；
3. **操作数取用**：phase 1 awaiting 块的 transport 描述符 → 自持 numpy 副本（shm 真实段）；
4. **贡献换算**：按契约校验 dtype/shape，``only=`` 留部分项手算的编排缝；
5. **载荷两形态**：``shm``（段名 + shape/dtype，server consume 即 unlink）/ ``inline``（real/imag）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adm import bulk_transport
from adm.session._expression_custom import ContractViolation
from adm.session._mod import ModFormatError
from adm.session._mod_client import (
    compute_contributions,
    contribution_payload,
    load_code_refs,
)

#: 自定义项 output 契约（与 Hψ 兼容：nband × ng_w(ik)、complex128）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}

#: 测试扮演 RSI 自写的 mod 代码：``H += α·T``（α = 0.25 的动能对角修正）。
ALPHA = 0.25
ALPHA_CODE = f'''\
"""demo mod 代码：α·动能对角修正（client 进程执行，server 永不持有）。"""

import numpy as np

TERM = "alpha_k"
ALPHA = {ALPHA}


def contribute(operands):
    return np.asarray(ALPHA * operands["kinetic"] * operands["psi"], dtype=np.complex128)
'''

#: 导出段所属的伪 session（纯测试：与真实 session 无关，用完 release）。
SESSION = "unit-22d"
#: ``_ref`` 的"用默认契约"哨兵（``None`` 表示**真的没有** contract，要测缺契约违约）。
_DEFAULT = object()


def _contract(inputs: object = ("psi", "kinetic"), **overrides: object) -> dict:
    """项契约（``inputs`` + ``OUTPUT`` 的浅覆盖）。"""
    declared = {"inputs": list(inputs), "output": dict(OUTPUT)}
    declared.update(overrides)
    return declared


def _write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _ref(path: Path, contract: object = _DEFAULT, provenance: str = "unit-22d") -> dict:
    """``load_mod`` 回传的 code 引用形（``path`` = 绝对路径，``executed`` 恒 False）。"""
    return {
        "file": f"code/{path.name}",
        "path": str(path),
        "contract": _contract() if contract is _DEFAULT else contract,
        "provenance": provenance,
        "executed": False,
    }


def _export(field: str, values: np.ndarray) -> dict:
    """本进程造一条真 export 段（等价 server phase 1 的导出），回 transport 描述符。"""
    descriptor = bulk_transport.export(values, session_id=SESSION, field=field)
    descriptor["operand"] = field.split("-", 1)[-1]
    return descriptor


def _block(name: str, operands: dict, contract: object = None) -> dict:
    """phase 1 awaiting 块（只保留 compute_contributions 读的字段）。"""
    return {
        "status": "awaiting_custom_contribution",
        "ik": 0,
        "items": [
            {
                "name": name,
                "order": 6,
                "kind": "custom",
                "contract": _contract() if contract is None else contract,
                "operands": operands,
            }
        ],
    }


def _wave() -> tuple[np.ndarray, np.ndarray]:
    """``psi`` (2, 5) complex128 与 ``kinetic`` (5,) float64（球内行序，形状自洽）。"""
    psi = (np.arange(10).reshape(2, 5) + 1j * np.arange(10, 20).reshape(2, 5)).astype(
        np.complex128
    )
    kinetic = np.linspace(0.5, 2.5, 5, dtype=np.float64)
    return psi, kinetic


@pytest.fixture(autouse=True)
def _release_exports():
    """收尾 unlink 本测试造的 export 段（段是进程级资源，跨用例不得残留）。"""
    yield
    bulk_transport.release_session(SESSION)


# --------------------------------------------------------------------------------------
# 1. 约定提取
# --------------------------------------------------------------------------------------


def test_load_code_refs_registers_term_callable_and_contract(tmp_path: Path) -> None:
    """``TERM`` + ``contribute`` 被提取；契约按 ``parse_custom_contract`` 归一；条目字段齐全。"""
    code = _write(tmp_path, "alpha_k.py", ALPHA_CODE)
    registry = load_code_refs([_ref(code)])

    assert set(registry) == {"alpha_k"}
    entry = registry["alpha_k"]
    assert entry["term"] == "alpha_k"
    assert entry["inputs"] == ("psi", "kinetic")
    assert entry["output"]["dtype"] == "complex128"
    assert entry["output"]["shape"] == ["nband", "ng_w(ik)"]
    assert entry["provenance"] == "unit-22d"
    assert entry["file"] == str(code.resolve())
    assert entry["module"].TERM == "alpha_k"

    psi, kinetic = _wave()
    expected = ALPHA * kinetic * psi
    np.testing.assert_array_equal(entry["contribute"]({"psi": psi, "kinetic": kinetic}), expected)


def test_load_code_refs_accepts_empty_and_none(tmp_path: Path) -> None:
    """无自定义代码的 mod（code_refs=[] / None）→ 空注册表（不报错）。"""
    assert load_code_refs([]) == {}
    assert load_code_refs(None) == {}  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# 2. 违约同构（client 侧就地报错，code 与 server 同组）
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "text", "error", "code", "needle"),
    [
        ("no_term", "def contribute(operands):\n    return operands['psi']\n",
         ContractViolation, "contract_violation", "TERM"),
        ("empty_term", 'TERM = "  "\ndef contribute(operands):\n    pass\n',
         ContractViolation, "contract_violation", "TERM"),
        ("no_contribute", 'TERM = "alpha_k"\n',
         ContractViolation, "contract_violation", "contribute"),
        ("not_callable", 'TERM = "alpha_k"\ncontribute = 3\n',
         ContractViolation, "contract_violation", "不可调用"),
        ("bad_signature", 'TERM = "alpha_k"\ndef contribute():\n    pass\n',
         ContractViolation, "contract_violation", "签名不匹配"),
        ("syntax_error", "def broken(:\n    pass\n",
         ModFormatError, "mod_format_error", "加载 mod 代码"),
        ("import_error", "import module_that_does_not_exist_22d\n",
         ModFormatError, "mod_format_error", "ModuleNotFoundError"),
        ("module_raises", 'TERM = "alpha_k"\nraise RuntimeError("boom-22d")\n',
         ModFormatError, "mod_format_error", "boom-22d"),
    ],
)
def test_loader_violations_are_isomorphic(
    tmp_path: Path, label: str, text: str, error: type[Exception], code: str, needle: str
) -> None:
    """约定/文件两类违约都带同构 ``code`` 与"下一步该怎么做"的消息。"""
    path = _write(tmp_path, f"{label}.py", text)
    with pytest.raises(error) as caught:
        load_code_refs([_ref(path)])
    assert caught.value.code == code
    assert needle in str(caught.value)


@pytest.mark.parametrize(
    ("label", "contract", "needle"),
    [
        ("no_contract", None, "缺 contract"),
        ("structure", {"inputs": ["psi"], "structure": "g_diagonal", "output": dict(OUTPUT)},
         "structure"),
        ("unknown_operand", {"inputs": ["psi", "ghost"], "output": dict(OUTPUT)}, "ghost"),
        ("bad_dtype", {"inputs": ["psi"], "output": dict(OUTPUT, dtype="float64")}, "dtype"),
        ("bad_shape", {"inputs": ["psi"], "output": dict(OUTPUT, shape=["nband"])}, "shape"),
    ],
)
def test_code_ref_contracts_are_validated_client_side(
    tmp_path: Path, label: str, contract: object, needle: str
) -> None:
    """code 引用里的契约走 server 注册边界同一份校验（不另造规则）。"""
    code = _write(tmp_path, f"alpha_{label}.py", ALPHA_CODE)
    with pytest.raises(ContractViolation) as caught:
        load_code_refs([_ref(code, contract)])
    assert caught.value.code == "contract_violation"
    assert needle in str(caught.value)


def test_missing_path_and_duplicate_term_are_explicit(tmp_path: Path) -> None:
    """文件不存在 → ``mod_format_error``；两项同名代码 → ``contract_violation``（不静默覆盖）。"""
    with pytest.raises(ModFormatError, match="不存在或不是文件"):
        load_code_refs([_ref(tmp_path / "ghost.py")])

    first = _write(tmp_path, "first.py", ALPHA_CODE)
    second = _write(tmp_path, "second.py", ALPHA_CODE.replace('ALPHA = 0.25', 'ALPHA = 0.5'))
    with pytest.raises(ContractViolation, match="重复"):
        load_code_refs([_ref(first), _ref(second)])


def test_refs_shape_is_checked_before_loading(tmp_path: Path) -> None:
    """引用列表形状：单个 dict / 非对象元素都要显式 ``mod_format_error``（不 AttributeError）。"""
    code = _write(tmp_path, "alpha_k.py", ALPHA_CODE)
    with pytest.raises(ModFormatError, match="必须是引用列表"):
        load_code_refs(_ref(code))  # type: ignore[arg-type]
    with pytest.raises(ModFormatError, match=r"code_refs\[0\] 必须是对象"):
        load_code_refs([42])  # type: ignore[list-item]


# --------------------------------------------------------------------------------------
# 3. 操作数取用 + 贡献换算
# --------------------------------------------------------------------------------------


def _registry(tmp_path: Path, text: str = ALPHA_CODE, name: str = "alpha_k.py") -> dict:
    return load_code_refs([_ref(_write(tmp_path, name, text))])


def test_compute_contributions_reads_exported_operands(tmp_path: Path) -> None:
    """awaiting 块的操作数经 transport 取回（自持副本）→ 调 callable → 贡献形状/dtype 正确。"""
    registry = _registry(tmp_path)
    psi, kinetic = _wave()
    block = _block(
        "alpha_k",
        {"psi": _export("custom6-psi", psi), "kinetic": _export("custom6-kinetic", kinetic)},
    )
    contributions = compute_contributions(registry, block)

    assert set(contributions) == {"alpha_k"}
    assert contributions["alpha_k"].dtype == np.complex128
    np.testing.assert_array_equal(contributions["alpha_k"], ALPHA * kinetic * psi)
    # 整条 hpsi metadata 也可直接传（内部取 diagnostics.custom_act）。
    again = compute_contributions(registry, {"diagnostics": {"custom_act": block}})
    np.testing.assert_array_equal(again["alpha_k"], contributions["alpha_k"])


def test_compute_contributions_guards(tmp_path: Path) -> None:
    """状态/缺代码/缺操作数/契约漂移四类守卫都显式违约（不静默算错）。"""
    registry = _registry(tmp_path)
    psi, kinetic = _wave()
    exported = {"psi": _export("custom6-psi", psi), "kinetic": _export("custom6-kinetic", kinetic)}

    with pytest.raises(ContractViolation, match="不是 'awaiting_custom_contribution'"):
        compute_contributions(registry, dict(_block("alpha_k", exported), status="custom_contribution_applied"))
    with pytest.raises(ContractViolation, match="没有加载到 client 代码"):
        compute_contributions({}, _block("alpha_k", exported))
    with pytest.raises(ContractViolation, match="没有导出项 'alpha_k' 的操作数 'kinetic'"):
        compute_contributions(registry, _block("alpha_k", {"psi": exported["psi"]}))
    drifted = _block("alpha_k", exported, contract=_contract(inputs=("psi",)))
    with pytest.raises(ContractViolation, match="不一致"):
        compute_contributions(registry, drifted)
    with pytest.raises(ContractViolation, match="没有任何自定义项"):
        compute_contributions(registry, {"status": "awaiting_custom_contribution", "items": []})


@pytest.mark.parametrize(
    ("label", "text", "contract", "needle"),
    [
        ("float_output", ALPHA_CODE.replace(
            'np.asarray(ALPHA * operands["kinetic"] * operands["psi"], dtype=np.complex128)',
            'np.asarray(np.abs(operands["psi"]), dtype=np.float64)',
         ), _contract(), "dtype"),
        ("bad_shape", ALPHA_CODE.replace('operands["kinetic"] * operands["psi"]',
                                         'operands["kinetic"]'),
         _contract(), "shape"),
    ],
)
def test_output_contract_is_enforced(tmp_path: Path, label: str, text: str,
                                     contract: object, needle: str) -> None:
    """callable 回的 dtype/shape 违约即 ``contract_violation``（不静默 astype/reshape 凑数）。"""
    registry = _registry(tmp_path, text, f"{label}.py")
    psi, kinetic = _wave()
    block = _block(
        "alpha_k",
        {"psi": _export("custom6-psi", psi), "kinetic": _export("custom6-kinetic", kinetic)},
        contract=contract,
    )
    with pytest.raises(ContractViolation) as caught:
        compute_contributions(registry, block)
    assert caught.value.code == "contract_violation"
    assert needle in str(caught.value)


def test_output_dimension_guard_without_psi_operand(tmp_path: Path) -> None:
    """代码没声明 ``psi`` 时只能查维度（2-D 门），权威 shape 仍由 server act 边界把关。"""
    text = 'TERM = "kinetic_only"\nimport numpy as np\n' \
           "def contribute(operands):\n    return np.ones(5, dtype=np.complex128)\n"
    registry = load_code_refs([_ref(_write(tmp_path, "flat.py", text), _contract(inputs=("kinetic",)))])
    _, kinetic = _wave()
    block = _block("kinetic_only", {"kinetic": _export("custom6-kinetic", kinetic)},
                   contract=_contract(inputs=("kinetic",)))
    with pytest.raises(ContractViolation, match="不是二维"):
        compute_contributions(registry, block)


def test_callable_exception_keeps_traceback_and_note(tmp_path: Path) -> None:
    """代码自身抛错：原异常穿透（类型/回溯不吞），附一条"来自哪份 client 代码"的 note。"""
    text = ("TERM = \"alpha_k\"\n"
            "def contribute(operands):\n    raise ZeroDivisionError('bad-math-22d')\n")
    registry = _registry(tmp_path, text)
    psi, kinetic = _wave()
    block = _block(
        "alpha_k",
        {"psi": _export("custom6-psi", psi), "kinetic": _export("custom6-kinetic", kinetic)},
    )
    with pytest.raises(ZeroDivisionError) as caught:
        compute_contributions(registry, block)
    notes = "\n".join(getattr(caught.value, "__notes__", ()))
    assert "client 进程执行" in notes and "alpha_k.py" in notes


def test_only_leaves_room_for_hand_computed_terms(tmp_path: Path) -> None:
    """``only=``：只算有代码的项（其余项 agent 手算），越界/空命中显式报错。"""
    registry = _registry(tmp_path)
    psi, kinetic = _wave()
    block = _block(
        "alpha_k",
        {"psi": _export("custom6-psi", psi), "kinetic": _export("custom6-kinetic", kinetic)},
    )
    block["items"].append(dict(block["items"][0], name="hand_rolled"))
    assert set(compute_contributions(registry, block, only=["alpha_k"])) == {"alpha_k"}
    with pytest.raises(ContractViolation, match="一个都没命中"):
        compute_contributions(registry, block, only=["ghost"])


# --------------------------------------------------------------------------------------
# 4. 载荷两形态（phase 2 入参）
# --------------------------------------------------------------------------------------


def test_contribution_payload_forms_round_trip(tmp_path: Path) -> None:
    """``shm`` 载荷可被 server 侧 ``consume_import`` 取回（逐位，且取后段即 unlink）；
    ``inline`` 是 ``{real, imag}``；未知 transport 显式 ``ValueError``。"""
    psi, _ = _wave()
    values = {"alpha_k": psi}

    payload = contribution_payload(values, transport="shm")
    record = payload["alpha_k"]
    assert record["dtype"] == "complex128" and record["shape"] == [2, 5]
    recovered = bulk_transport.consume_import(record["shm"], record["shape"], record["dtype"])
    np.testing.assert_array_equal(np.asarray(recovered), psi)

    inline = contribution_payload(values, transport="inline")["alpha_k"]
    assert inline["real"] == psi.real.tolist() and inline["imag"] == psi.imag.tolist()

    with pytest.raises(ValueError, match="transport"):
        contribution_payload(values, transport="carrier-pigeon")
