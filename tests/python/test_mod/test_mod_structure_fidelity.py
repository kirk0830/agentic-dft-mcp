"""wave-11/22e：RSI 快路径 mod 的**声明保真**用例（纯 Python，不依赖 ``adm._core``；CI python-pure 真跑）。

被测对象是 :mod:`adm.session._mod` 的声明层——一个"数据即快路径"的 mod（``g_diagonal`` 结构项 +
对角表 ``α·kinetic``，**无 code_refs**）必须能跨进程逐字、逐位地写出/读回/重建：

1. **声明逐字**：``write_mod_package`` → ``manifest.json`` 的项声明（名字/kind/structure/契约）
   与源表达式一致，``code`` 为空（结构项是数据不是代码）。
2. **表逐位**：``tables/*.npy`` round-trip 数值 ``np.array_equal``，manifest ``sha256`` 与数组字节
   指纹一致（跨会话完整性门）。
3. **重建保真**：``rebuild_expression`` 用同一语义重建表达式，再序列化得到逐字相同的 manifest。
4. **list 摘要**：``list_mod_packages`` 回 ``tables: 1`` / ``code: 0``（跨会话存活辅助数字）。

另有一条子进程用例：**模拟无 ``_core``**（``sys.modules["adm._core"] = None``）时整个快路径
mod 的写/读/重建/枚举照常可跑（ADR-0048 D7：声明层纯 Python；CI 不构建 C++ 扩展）。
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

from adm.session._expression import OperatorExpression
from adm.session._mod import (
    expression_to_manifest,
    list_mod_packages,
    read_mod_package,
    rebuild_expression,
    table_fingerprint,
    write_mod_package,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MOD_NAME = "alpha-fast"
ALPHA = 0.25
#: 自定义项 output 契约（与 Hψ 兼容：nband × ng_w(ik)、complex128）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}


def kinetic_like(n: int) -> np.ndarray:
    """模拟 phase 1 导出的动能对角（float64，长度 = ng_w(ik)）；mod 表 = α·kinetic。"""
    return np.asarray(ALPHA * (np.arange(n, dtype=np.float64) * 0.5 + 0.125), dtype=np.float64)


def build_fast_path_expression(n: int = 7) -> OperatorExpression:
    """默认五项 + 一个声明 ``g_diagonal`` 的结构项 ``alpha_k``（表 = α·kinetic，数据不是代码）。"""
    expression = OperatorExpression()
    expression.add(
        "alpha_k",
        "custom",
        contract={
            "inputs": ["psi"],
            "output": dict(OUTPUT),
            "structure": "g_diagonal",
            "physical_description": "α·动能对角修正（结构快路径：server 侧单轮 table(G)·ψ）",
        },
        table=kinetic_like(n),
    )
    return expression


def test_structure_mod_round_trip_keeps_declarations_and_table(tmp_path: Path) -> None:
    expression = build_fast_path_expression()
    table = kinetic_like(7)
    manifest = write_mod_package(
        expression, name=MOD_NAME, root=tmp_path, provenance="unit-22e"
    )

    assert manifest["code"] == [], "快路径 mod 不应带 code 引用（结构项是数据不是代码）"
    item = next(entry for entry in manifest["items"] if entry["name"] == "alpha_k")
    assert item["kind"] == "custom"
    assert item["structure"] == "g_diagonal"
    assert item["contract"]["inputs"] == ["psi"]
    assert item["contract"]["output"]["shape"] == OUTPUT["shape"]
    assert item["contract"]["output"]["dtype"] == "complex128"
    assert [entry["name"] for entry in manifest["tables"]] == ["alpha_k"]
    assert manifest["tables"][0]["dtype"] == "float64"
    assert manifest["tables"][0]["sha256"] == table_fingerprint(table)

    loaded, tables, directory = read_mod_package(MOD_NAME, root=tmp_path)
    assert loaded == manifest
    assert directory == tmp_path / MOD_NAME
    assert np.array_equal(tables["alpha_k"], table), "表 npy round-trip 不逐位"
    assert tables["alpha_k"].dtype == np.float64

    rebuilt = rebuild_expression(loaded, tables)
    assert rebuilt.describe()["items"] == expression.describe()["items"], "重建后声明不逐字"
    again = expression_to_manifest(
        rebuilt, name=MOD_NAME, provenance="unit-22e", created=loaded["mod"]["created"]
    )
    assert again == loaded, "重建后再序列化与 manifest 不一致（声明漂移）"


def test_list_summary_reports_one_table_and_no_code(tmp_path: Path) -> None:
    write_mod_package(build_fast_path_expression(), name=MOD_NAME, root=tmp_path, provenance="unit-22e")
    entries = list_mod_packages(tmp_path)
    assert entries == [
        {
            "name": MOD_NAME,
            "version": "0.1.0",
            "provenance": "unit-22e",
            "items": 6,
            "tables": 1,
            "code": 0,
        }
    ], entries


def test_fast_path_mod_works_without_core(tmp_path: Path) -> None:
    """CI python-pure：模拟无 ``adm._core`` 时快路径 mod 的写/读/重建/枚举照常可跑。"""
    script = textwrap.dedent(
        """
        import sys
        sys.modules["adm._core"] = None  # 模拟扩展未构建：声明层不得依赖 _core
        import numpy as np
        from adm.session._expression import OperatorExpression
        from adm.session._mod import (
            list_mod_packages,
            read_mod_package,
            rebuild_expression,
            write_mod_package,
        )

        output = {"shape": ["nband", "ng_w(ik)"], "dtype": "complex128",
                  "units": "hartree", "layout": "band-major"}
        table = 0.25 * (np.arange(7, dtype=np.float64) * 0.5 + 0.125)
        expression = OperatorExpression()
        expression.add("alpha_k", "custom",
                       contract={"inputs": ["psi"], "structure": "g_diagonal", "output": output},
                       table=table)
        root = sys.argv[1]
        manifest = write_mod_package(expression, name="alpha-fast", root=root)
        assert manifest["code"] == [] and len(manifest["tables"]) == 1
        loaded, tables, _ = read_mod_package("alpha-fast", root=root)
        assert loaded == manifest
        assert np.array_equal(tables["alpha_k"], table)
        rebuilt = rebuild_expression(loaded, tables)
        assert rebuilt.describe()["items"] == expression.describe()["items"]
        assert list_mod_packages(root)[0]["tables"] == 1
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
