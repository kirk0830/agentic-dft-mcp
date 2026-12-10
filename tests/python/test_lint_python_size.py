"""tools/lint_python_size.py 的自测（BL-lint-python-size-gate）。

用 unittest.TestCase 写，pytest 与 `python3 -m unittest` 都能跑：
  ~/data/micromamba/envs/abk-py/bin/python -m pytest tests/python/test_lint_python_size.py

覆盖三块：
  1. 代码部分口径（ADR-0028 §1）：空行 / 纯注释行 / 模块-类-函数 docstring 排除，
     行内注释行、多行语句、多行字符串按实占物理行计；
  2. 500 代码行硬门 + 渐进整改 baseline（ADR-0028 §1/§4）：新文件超限抓、baseline 通过、
     债务增长抓、条目失效抓、baseline 不能放宽门；
  3. 包化重导出契约（ADR-0028 §2/§5）：纯重导出通过、业务逻辑 / 星号导入 / __all__ 悬空名抓。
"""

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINT = REPO_ROOT / "tools" / "lint_python_size.py"
BASELINE = REPO_ROOT / "tools" / "lint_size_baseline.json"


def _load_lint_module():
    """把 tools/lint_python_size.py 当模块载入，供度量口径单测直接调用。"""
    spec = importlib.util.spec_from_file_location("lint_python_size_under_test", LINT)
    module = importlib.util.module_from_spec(spec)
    # 必须先登记 sys.modules：被载入模块含 @dataclasses.dataclass，CPython 3.12/3.13 的
    # dataclasses._is_type 会按模块名反查 sys.modules（`sys.modules.get(...).__dict__`），
    # 未登记时取到 None 而抛 AttributeError。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


LINT_MODULE = _load_lint_module()


def code_lines_source(count: int, prefix: str = "value") -> str:
    """生成恰好 count 行代码（每行一条赋值语句）。"""
    return "".join(f"{prefix}{index} = {index}\n" for index in range(count))


def padded_source(code_count: int, docstring_lines: int, comment_lines: int) -> str:
    """生成 code_count 行代码 + 多行 docstring + 纯注释行，用于证明口径排除后者。"""
    docstring_body = "\n".join(f"契约文档第 {index} 行" for index in range(docstring_lines - 2))
    docstring = f'"""模块 docstring\n{docstring_body}\n"""\n'
    comments = "".join(f"# 纯注释行 {index}\n" for index in range(comment_lines))
    return docstring + comments + code_lines_source(code_count)


class SizeMeasureTest(unittest.TestCase):
    """代码部分口径单测（直接调 count_code_lines，不经命令行）。"""

    def measure(self, text: str) -> int:
        return LINT_MODULE.count_code_lines(text)

    def test_blank_and_pure_comment_lines_not_counted(self) -> None:
        self.assertEqual(self.measure("\n\n# 注释\n   \n# 又来一行\n"), 0)

    def test_module_docstring_not_counted(self) -> None:
        self.assertEqual(self.measure('"""模块文档\n第二行\n第三行\n"""\n'), 0)

    def test_function_and_class_docstring_not_counted(self) -> None:
        text = (
            "class Holder:\n"
            '    """类文档\n    跨两行\n    """\n'
            "    def method(self):\n"
            '        """方法文档"""\n'
            "        return 1\n"
        )
        self.assertEqual(self.measure(text), 3)  # class / def / return

    def test_nested_docstring_excluded(self) -> None:
        text = (
            "def outer():\n"
            '    """外层"""\n'
            "    def inner():\n"
            '        """内层\n        多行\n        """\n'
            "        return inner\n"
            "    return outer\n"
        )
        self.assertEqual(self.measure(text), 4)  # def outer / def inner / return inner / return outer

    def test_inline_comment_line_still_counts_as_code(self) -> None:
        self.assertEqual(self.measure("value = 1  # 行内注释\n"), 1)

    def test_multiline_statement_counts_physical_lines(self) -> None:
        text = "total = (\n    1 +\n    2\n)\n"
        self.assertEqual(self.measure(text), 4)

    def test_multiline_non_docstring_string_counts_physical_lines(self) -> None:
        text = 'text = """\n不是 docstring\n"""\n'
        self.assertEqual(self.measure(text), 3)

    def test_implicitly_concatenated_docstring_excluded(self) -> None:
        # 隐式拼接的多行 docstring（无括号）：两段 STRING 都落在 docstring 跨度内，整段排除。
        self.assertEqual(self.measure('"""第一段\n第二段""" """第三段\n第四段"""\n'), 0)

    def test_docstring_on_def_line_keeps_def_line_as_code(self) -> None:
        self.assertEqual(self.measure('def helper(): """一行 docstring"""\n'), 1)

    def test_600_total_lines_with_400_code_lines(self) -> None:
        source = padded_source(400, docstring_lines=100, comment_lines=100)
        self.assertEqual(len(source.splitlines()), 600)
        self.assertEqual(self.measure(source), 400)


class SizeGateTest(unittest.TestCase):
    """硬门 + baseline + 包化契约（子进程跑真实命令行，临时子仓库）。"""

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.tool_dir = self.root / "tools"
        self.source_dir = self.root / "python" / "adm"
        self.test_dir = self.root / "tests" / "python"
        for directory in (self.tool_dir, self.source_dir, self.test_dir):
            directory.mkdir(parents=True)
        self.baseline = self.tool_dir / "lint_size_baseline.json"
        self.write_baseline({}, [])

    def tearDown(self) -> None:
        self._temp.cleanup()

    # --- 夹具工具 -------------------------------------------------------------

    def write_baseline(self, files: dict, exemptions: list, max_code_lines: int = 500) -> None:
        entries = [
            {"path": path, "code_lines": count, "note": "临时整改追踪（测试夹具）"}
            for path, count in files.items()
        ]
        rows = [
            {"path": path, "reason": reason, "date": "2026-12-05"}
            for path, reason in exemptions
        ]
        self.baseline.write_text(
            json.dumps(
                {"generated": "2026-12-05", "max_code_lines": max_code_lines, "files": entries, "package_exemptions": rows},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def write_module(self, body: str, name: str = "module.py") -> Path:
        path = self.source_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        return path

    def write_package(self, name: str, init_body: str) -> Path:
        package = self.source_dir / name
        package.mkdir(parents=True, exist_ok=True)
        (package / "sub.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
        init = package / "__init__.py"
        init.write_text(init_body, encoding="utf-8")
        return init

    def run_lint(self, extra_paths: list = ()) -> subprocess.CompletedProcess:
        command = [
            sys.executable,
            str(LINT),
            "--root",
            str(self.root),
            "--baseline",
            str(self.baseline),
        ]
        command.extend(str(path) for path in extra_paths)
        return subprocess.run(command, capture_output=True, text=True, check=False)

    def assert_clean(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(
            result.returncode,
            0,
            msg=f"期望通过，实际退出码 {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def assert_detected(self, result: subprocess.CompletedProcess, check: str, subject: str | None = None) -> None:
        self.assertEqual(
            result.returncode,
            1,
            msg=f"期望检出问题，实际退出码 {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn(check, result.stdout, msg=f"未检出 {check}\nstdout:\n{result.stdout}")
        if subject is not None:
            self.assertRegex(result.stdout, re.compile(rf"{re.escape(check)}:.*\[{re.escape(subject)}\]"))

    def assert_config_error(self, result: subprocess.CompletedProcess, needle: str) -> None:
        self.assertEqual(
            result.returncode,
            2,
            msg=f"期望配置错误退出码 2，实际 {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn(needle, result.stderr)

    # --- 硬门 -----------------------------------------------------------------

    def test_small_module_passes(self) -> None:
        self.write_module(code_lines_source(120))
        self.assert_clean(self.run_lint())

    def test_exactly_500_code_lines_passes(self) -> None:
        self.write_module(code_lines_source(500))
        self.assert_clean(self.run_lint())

    def test_501_code_lines_is_reported(self) -> None:
        self.write_module(code_lines_source(501))
        self.assert_detected(self.run_lint(), "python-size-over-limit", "python/adm/module.py")

    def test_600_total_but_400_code_lines_passes(self) -> None:
        # 口径正确性的端到端证据：总行 600，代码部分 400，必须通过。
        self.write_module(padded_source(400, docstring_lines=100, comment_lines=100))
        self.assert_clean(self.run_lint())

    def test_501_code_lines_with_many_docstrings_is_reported(self) -> None:
        self.write_module(padded_source(501, docstring_lines=80, comment_lines=80))
        self.assert_detected(self.run_lint(), "python-size-over-limit", "python/adm/module.py")

    # --- baseline 渐进整改 -----------------------------------------------------

    def test_baseline_entry_grandfathers_current_amount(self) -> None:
        self.write_module(code_lines_source(700))
        self.write_baseline({"python/adm/module.py": 700}, [])
        self.assert_clean(self.run_lint())

    def test_baseline_entry_below_current_value_is_growth(self) -> None:
        self.write_module(code_lines_source(760))
        self.write_baseline({"python/adm/module.py": 700}, [])
        self.assert_detected(self.run_lint(), "python-size-baseline-growth", "python/adm/module.py")

    def test_baseline_entry_shrunk_below_gate_is_stale(self) -> None:
        self.write_module(code_lines_source(420))
        self.write_baseline({"python/adm/module.py": 700}, [])
        self.assert_detected(self.run_lint(), "python-size-baseline-stale", "python/adm/module.py")

    def test_baseline_entry_for_missing_file_is_stale(self) -> None:
        self.write_baseline({"python/adm/gone.py": 700}, [])
        self.assert_detected(self.run_lint(), "python-size-baseline-stale", "python/adm/gone.py")

    def test_baseline_cannot_raise_the_gate(self) -> None:
        self.write_module(code_lines_source(600))
        self.write_baseline({}, [], max_code_lines=5000)
        self.assert_config_error(self.run_lint(), "max_code_lines")

    def test_baseline_entry_below_gate_is_config_error(self) -> None:
        self.write_module(code_lines_source(400))
        self.write_baseline({"python/adm/module.py": 400}, [])
        self.assert_config_error(self.run_lint(), "baseline files 条目非法")

    def test_baseline_entry_without_note_is_config_error(self) -> None:
        body = {
            "generated": "2026-12-05",
            "max_code_lines": 500,
            "files": [{"path": "python/adm/module.py", "code_lines": 700, "note": "  "}],
        }
        self.baseline.write_text(json.dumps(body), encoding="utf-8")
        self.write_module(code_lines_source(700))
        self.assert_config_error(self.run_lint(), "缺 note")

    def test_emit_over_limit_lists_only_violations(self) -> None:
        self.write_module(code_lines_source(510), name="big.py")
        self.write_module(code_lines_source(90), name="small.py")
        result = subprocess.run(
            [sys.executable, str(LINT), "--root", str(self.root), "--baseline", str(self.baseline), "--emit-over-limit"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("python/adm/big.py\t510", result.stdout)
        self.assertNotIn("small.py", result.stdout)

    # --- 包化重导出契约 -------------------------------------------------------

    def test_pure_reexport_package_passes(self) -> None:
        self.write_package("feature", '"""包文档。"""\n\nfrom .sub import helper\n\n__all__ = ["helper"]\n')
        self.assert_clean(self.run_lint())

    def test_package_init_with_business_logic_is_reported(self) -> None:
        self.write_package("feature", '"""包文档。"""\n\ndef helper():\n    return 1\n')
        self.assert_detected(self.run_lint(), "python-size-package-init-logic", "python/adm/feature/__init__.py")

    def test_package_init_with_star_import_is_reported(self) -> None:
        self.write_package("feature", "from .sub import *\n")
        self.assert_detected(self.run_lint(), "python-size-package-star-import", "python/adm/feature/__init__.py")

    def test_package_all_name_without_binding_is_reported(self) -> None:
        self.write_package("feature", 'from .sub import helper\n\n__all__ = ["helper", "missing"]\n')
        self.assert_detected(self.run_lint(), "python-size-package-reexport-missing", "missing")

    def test_package_exemption_is_honoured_while_violation_exists(self) -> None:
        self.write_package("feature", "def helper():\n    return 1\n")
        self.write_baseline({}, [("python/adm/feature/__init__.py", "包级装配例外（测试夹具）")])
        self.assert_clean(self.run_lint())

    def test_stale_package_exemption_is_reported(self) -> None:
        self.write_package("feature", "from .sub import helper\n")
        self.write_baseline({}, [("python/adm/feature/__init__.py", "早已整改完的例外")])
        self.assert_detected(self.run_lint(), "python-size-package-exemption-stale", "python/adm/feature/__init__.py")

    # --- 真实仓库冒烟 ---------------------------------------------------------

    def test_runs_on_repository_tree(self) -> None:
        result = subprocess.run(
            [sys.executable, str(LINT), "--root", str(REPO_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"当前树必须 0 问题（baseline 豁免现存量）\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("lint_python_size: 扫描", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_repository_baseline_tracks_only_over_limit_files(self) -> None:
        # baseline 必须是实测快照：条目集合 == 当前树实测超限文件集合。这样"把新文件塞进 baseline"
        # 只能以可见 diff + 强制 note 的形式发生（评审可拒），且条目一旦整改到位就变 stale 报错。
        data = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(data["max_code_lines"], LINT_MODULE.MAX_CODE_LINES)
        targets = [REPO_ROOT / name for name in LINT_MODULE.DEFAULT_SCAN_DIRS]
        measured = {}
        for file in LINT_MODULE.collect_python_files(targets):
            text = file.read_text(encoding="utf-8")
            measured[LINT_MODULE.relative_path(file, REPO_ROOT)] = LINT_MODULE.count_code_lines(text)
        over_limit = {
            path: count for path, count in measured.items() if count > LINT_MODULE.MAX_CODE_LINES
        }
        self.assertEqual(
            sorted(over_limit),
            sorted(row["path"] for row in data["files"]),
            msg="baseline 条目集合必须等于实测超限文件集合（既不能漏，也不能多）",
        )
        for row in data["files"]:
            self.assertGreater(row["code_lines"], LINT_MODULE.MAX_CODE_LINES)
            self.assertTrue(row["note"].strip(), msg=f"{row['path']} 缺 note 整改说明")
            self.assertLessEqual(measured[row["path"]], row["code_lines"])


if __name__ == "__main__":
    unittest.main()
