"""wave-11/22b：manifest schema + 表达式声明序列化（纯 Python，不依赖 ``adm._core``）。

钉四件事：

1. **声明 round-trip 逐字一致**：``measure`` 的 ``describe()`` 项记录 → manifest items →
   ``OperatorExpression.add`` 重建 → 再描述，五要素 metadata 与项序不变；再序列化得到的
   manifest（含 ``signature_of`` 指纹与表引用）与原 manifest 相等。
2. **schema_version 不符显式 error**：v1 不自动迁移（ADR-0048 D6）。
3. **契约校验复用**：manifest 里自定义项契约非法（output dtype 不符 / 未知操作数）时，
   重建走 ``parse_custom_contract`` 抛 ``ContractViolation``（不另造边界）。
4. **声明漂移拒绝**：manifest 被手改（项 metadata 与声明不符）时显式 ``ModFormatError``。

另有一个子进程用例：**模拟无 ``_core``** 时声明层（manifest + 表 npy 读写 + 重建）照常可跑
（ADR-0048 D7 / CI python-pure 兼容）。
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from adm.session._expression_custom import ContractViolation
from adm.session._mod import (
    ModFormatError,
    expression_to_manifest,
    rebuild_expression,
    validate_manifest,
)
from mod_cases import build_expression, code_refs, tables_of

REPO_ROOT = Path(__file__).resolve().parents[3]
MOD_NAME = "my-xc-corrections"


def _manifest() -> dict:
    return expression_to_manifest(
        build_expression(), name=MOD_NAME, provenance="unit-test", code_refs=code_refs()
    )


def test_manifest_round_trip_preserves_declarations() -> None:
    expression = build_expression()
    manifest = _manifest()
    rebuilt = rebuild_expression(manifest, tables_of(expression))

    # 声明逐字一致（项序、五要素 metadata、operands/act/format/structure 全部逐字段相等）。
    assert rebuilt.describe()["items"] == expression.describe()["items"]
    assert rebuilt.describe()["kinds"] == expression.describe()["kinds"]
    assert rebuilt.describe()["is_default"] == expression.describe()["is_default"]

    # 再序列化 == 原 manifest（含 expression_signature 指纹与表引用）。
    again = expression_to_manifest(
        rebuilt,
        name=MOD_NAME,
        created=manifest["mod"]["created"],
        provenance=manifest["mod"]["provenance"],
        code_refs=manifest["code"],
    )
    assert again == manifest


def test_schema_version_mismatch_is_explicit() -> None:
    manifest = copy.deepcopy(_manifest())
    manifest["schema_version"] = 2
    with pytest.raises(ModFormatError, match="自动迁移"):
        validate_manifest(manifest)


def test_invalid_custom_contract_is_rejected_by_reused_boundary() -> None:
    expression = build_expression()
    tables = tables_of(expression)

    manifest = copy.deepcopy(_manifest())
    entry = next(index for index, it in enumerate(manifest["items"]) if it["name"] == "xc_corr")
    manifest["items"][entry]["contract"]["output"]["dtype"] = "complex64"
    with pytest.raises(ContractViolation, match="complex64"):
        rebuild_expression(manifest, tables)

    manifest = copy.deepcopy(_manifest())
    manifest["items"][entry]["contract"]["inputs"] = ["psi", "not_a_registered_operand"]
    with pytest.raises(ContractViolation, match="not_a_registered_operand"):
        rebuild_expression(manifest, tables)


def test_declaration_drift_is_rejected() -> None:
    expression = build_expression()
    manifest = copy.deepcopy(_manifest())
    manifest["items"][0]["quantity"] = "hand_edited_quantity"
    with pytest.raises(ModFormatError, match="不一致"):
        rebuild_expression(manifest, tables_of(expression))


def test_declaration_layer_runs_without_core(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import sys
        sys.modules["adm._core"] = None  # 模拟扩展未构建：声明层不得依赖 _core
        import numpy as np
        from adm.session._expression import OperatorExpression
        from adm.session._mod import (
            expression_to_manifest,
            read_mod_package,
            rebuild_expression,
            write_mod_package,
        )

        output = {"shape": ["nband", "ng_w(ik)"], "dtype": "complex128",
                  "units": "hartree", "layout": "band-major"}
        expression = OperatorExpression()
        expression.add("diag", "custom",
                       contract={"inputs": ["psi"], "structure": "g_diagonal", "output": output},
                       table=np.arange(3, dtype=np.float64))
        root = sys.argv[1]
        manifest = write_mod_package(expression, name="pure", root=root)
        loaded, tables, _ = read_mod_package("pure", root=root)
        rebuilt = rebuild_expression(loaded, tables)
        assert manifest == loaded
        assert rebuilt.describe()["items"] == expression.describe()["items"]
        assert np.array_equal(tables["diag"], np.arange(3, dtype=np.float64))
        assert expression_to_manifest(rebuilt, name="pure", created=loaded["mod"]["created"]) == loaded
        print("pure-ok")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "python"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "pure-ok" in result.stdout
