"""tools/lint_naming.py 的自测（wave-1/04）。

用 unittest.TestCase 写，pytest 与 `python3 -m unittest` 都能跑：
  ~/data/micromamba/envs/abk-py/bin/python -m pytest tests/python/test_lint_naming.py
  python3 -m unittest discover -s tests/python -p 'test_lint_naming.py'

覆盖：合成违规用例（超长 / 段超长 / 下划线超 / 未登记缩写 / 单字母未豁免 / 缩大小写错）
必须检出；合规用例通过；NOLINT 豁免生效；豁免登记表的一致性强校验；注册表缺失时报错退出。
"""

import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINT = REPO_ROOT / "tools" / "lint_naming.py"


def _load_lint_module():
    """把 tools/lint_naming.py 当模块载入，供注册表 parser 单测直接调用。"""
    spec = importlib.util.spec_from_file_location("lint_naming_under_test", LINT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LINT_MODULE = _load_lint_module()

#: 夹具注册表：覆盖合规用例与短索引/短别名豁免所必需的已登记缩写。
FIXTURE_ABBREVIATIONS = {
    "pw": "planewave",
    "fft": "fast Fourier transform",
    "xc": "exchange-correlation",
    "rho": "density",
    "wfc": "wavefunction (coefficients)",
    "ik": "k index",
    "i": "loop index",
    "buf": "Buffer 实例短别名",
    "vw": "BufferView 实例短别名",
}

COMPLIANT_SOURCE = """
#pragma once

#include <cstddef>

namespace adm {

class CommunicationDomain {};

void calc_rho_from_wfc(const double* wfc, double* rho, int ik);

void mix_density(double* density, const double* wfc);

void mix_density(double* density, const double* wfc) {
    for (int i = 0; i < 2; ++i) {
        density[i] = wfc[i];
    }
    const std::size_t nbands = 2;
    (void)nbands;
}

} // namespace adm
"""


def _registry_markdown(abbreviations: dict) -> str:
    lines = [
        "# 缩写注册表（测试夹具）",
        "",
        "| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |",
        "|---|---|---|---|---|",
    ]
    for token, expansion in abbreviations.items():
        lines.append(f"| {token} | {expansion} | 夹具 | 已登记 | |")
    return "\n".join(lines) + "\n"


def _exemptions_markdown(rows: list) -> str:
    lines = [
        "# 命名豁免登记（测试夹具）",
        "",
        "| 标识符 | 违反条目 | 理由 | 批准人 | 日期 |",
        "|---|---|---|---|---|",
    ]
    for identifier, checks, reason, approver, date in rows:
        lines.append(f"| {identifier} | {checks} | {reason} | {approver} | {date} |")
    return "\n".join(lines) + "\n"


class LintNamingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.source_dir = self.root / "src"
        self.source_dir.mkdir()
        self.registry = self.root / "abbreviations.md"
        self.exemptions = self.root / "naming-exemptions.md"
        self.write_registry(FIXTURE_ABBREVIATIONS)
        self.write_exemptions([])

    def tearDown(self) -> None:
        self._temp.cleanup()

    # --- 夹具工具 -------------------------------------------------------------

    def write_registry(self, abbreviations: dict) -> None:
        self.registry.write_text(_registry_markdown(abbreviations), encoding="utf-8")

    def write_exemptions(self, rows: list) -> None:
        self.exemptions.write_text(_exemptions_markdown(rows), encoding="utf-8")

    def write_source(self, body: str, name: str = "sample.cpp") -> Path:
        path = self.source_dir / name
        path.write_text(body, encoding="utf-8")
        return path

    def run_lint(self, extra_paths: list = ()) -> subprocess.CompletedProcess:
        command = [
            sys.executable,
            str(LINT),
            "--root",
            str(self.root),
            "--registry",
            str(self.registry),
            "--exemptions",
            str(self.exemptions),
        ]
        command.extend(str(path) for path in extra_paths)
        if not extra_paths:
            command.append(str(self.source_dir))
        return subprocess.run(command, capture_output=True, text=True, check=False)

    def assert_clean(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(
            result.returncode,
            0,
            msg=f"期望通过，实际退出码 {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def assert_detected(
        self, result: subprocess.CompletedProcess, check: str, identifier: str | None = None
    ) -> None:
        self.assertEqual(
            result.returncode,
            1,
            msg=f"期望检出问题，实际退出码 {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn(check, result.stdout, msg=f"未检出 {check}\nstdout:\n{result.stdout}")
        if identifier is not None:
            pattern = re.compile(rf"{re.escape(check)}:.*\[{re.escape(identifier)}\]")
            self.assertRegex(result.stdout, pattern)

    # --- 合规用例 -------------------------------------------------------------

    def test_compliant_source_passes(self) -> None:
        self.write_source(COMPLIANT_SOURCE)
        self.assert_clean(self.run_lint())

    def test_registered_short_index_and_alias_are_exempt(self) -> None:
        self.write_source(
            "namespace adm {\n"
            "void use_short_names(Buffer& buf, BufferView& vw, int ik) {\n"
            "    (void)buf; (void)vw; (void)ik;\n"
            "    for (int i = 0; i < 2; ++i) {\n"
            "        (void)i;\n"
            "    }\n"
            "}\n"
            "} // namespace adm\n"
        )
        self.assert_clean(self.run_lint())

    def test_private_member_trailing_underscore_not_counted(self) -> None:
        # nrank_ 去掉尾 `_` 后是已登记缩写，且长度/下划线都不越界。
        self.write_registry(dict(FIXTURE_ABBREVIATIONS, nrank="number of ranks"))
        self.write_source(
            "namespace adm {\n"
            "class RankCounter {\n"
            "  public:\n"
            "    int nrank() const;\n"
            "  private:\n"
            "    int nrank_;\n"
            "};\n"
            "} // namespace adm\n"
        )
        self.assert_clean(self.run_lint())

    # --- 违规用例 -------------------------------------------------------------

    def test_detects_total_length(self) -> None:
        identifier = "a" * 16 + "_" + "b" * 16  # 33 字符，段长与下划线数都合规
        self.write_source(f"namespace adm {{\nint {identifier} = 0;\n}} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-total-length", identifier)

    def test_detects_segment_length(self) -> None:
        identifier = "b" * 17
        self.write_source(f"namespace adm {{\nint {identifier} = 0;\n}} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-segment-length", identifier)

    def test_detects_underscore_count(self) -> None:
        identifier = "a_b_c_d_e"  # 4 个下划线 > 3
        self.write_source(f"namespace adm {{\nint {identifier} = 0;\n}} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-underscore-count", identifier)

    def test_detects_underscore_form(self) -> None:
        self.write_source("namespace adm {\nint _hidden = 0;\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-underscore-form", "_hidden")

        self.write_source("namespace adm {\nint __double = 0;\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-underscore-form", "__double")

    def test_detects_pascal_type_with_underscore(self) -> None:
        self.write_source("namespace adm {\nclass Bad_Name {};\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-underscore-form", "Bad_Name")

    def test_detects_unregistered_abbreviation(self) -> None:
        self.write_source("namespace adm {\nint vec = 0;\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-abbr-unregistered", "vec")

    def test_detects_single_letter_variable(self) -> None:
        self.write_source("namespace adm {\nint x = 0;\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-min-length", "x")

    def test_detects_abbreviation_case_in_type(self) -> None:
        self.write_source("namespace adm {\nclass FFTPlan {};\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-abbr-case", "FFTPlan")

    def test_comment_and_string_content_ignored(self) -> None:
        self.write_source(
            "namespace adm {\n"
            '// int vec = 0; 超长注释 aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n'
            'const char* text = "int vec = 0; aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";\n'
            "} // namespace adm\n"
        )
        self.assert_clean(self.run_lint())

    # --- Python 多行 def 提取（AST） -------------------------------------------

    def test_detects_multiline_def_function_name(self) -> None:
        identifier = "calculate_something_extremely_long_name"
        path = self.write_source(
            "def " + identifier + "(\n"
            "    a,\n"
            "):\n"
            "    return a\n",
            name="sample.py",
        )
        self.assert_detected(self.run_lint([path]), "naming-total-length", identifier)

    def test_detects_multiline_def_parameter(self) -> None:
        path = self.write_source(
            "def calc_value(\n"
            "    vec,\n"
            "):\n"
            "    return vec\n",
            name="sample.py",
        )
        self.assert_detected(self.run_lint([path]), "naming-abbr-unregistered", "vec")

    def test_multiline_def_annotations_not_reported_as_params(self) -> None:
        # 注解类型名曾因正则取「逗号块最后一个标识符」被当成形参名；AST 只取形参名本身。
        path = self.write_source(
            "def calc_value(\n"
            "    description: OperatorDescription,\n"
            "    boundary: str = 'natural',\n"
            ") -> None:\n"
            "    return None\n",
            name="sample.py",
        )
        self.assert_clean(self.run_lint([path]))

    def test_multiline_def_compliant_passes(self) -> None:
        path = self.write_source(
            "def calc_density(\n"
            "    wfc,\n"
            "    rho,\n"
            ") -> None:\n"
            "    return None\n",
            name="sample.py",
        )
        self.assert_clean(self.run_lint([path]))

    # --- Python D5 豁免（ADR-0060 D5）：私有前导单下划线 / dunder / 测试函数名 ---

    def test_python_private_leading_underscore_allowed(self) -> None:
        path = self.write_source(
            "def _helper_value(rho):\n"
            "    return rho\n",
            name="sample.py",
        )
        self.assert_clean(self.run_lint([path]))

    def test_python_dunder_allowed(self) -> None:
        self.write_registry(dict(FIXTURE_ABBREVIATIONS, init="initial"))
        path = self.write_source(
            "class Holder:\n"
            "    def __init__(self, rho):\n"
            "        self.rho = rho\n",
            name="sample.py",
        )
        self.assert_clean(self.run_lint([path]))

    def test_python_test_function_name_exempts_length_and_underscores(self) -> None:
        # tests/ 下 test_* 豁免总长（>32）与下划线数（>3）硬上限；仍须语义自明。
        tests_dir = self.root / "tests"
        tests_dir.mkdir()
        path = tests_dir / "test_sample.py"
        path.write_text(
            "def test_this_is_a_very_long_descriptive_test_name(rho):\n"
            "    return rho\n",
            encoding="utf-8",
        )
        self.assert_clean(self.run_lint([path]))

    def test_python_non_test_long_name_still_reported(self) -> None:
        # 豁免只限 tests/ 下的 test_*：同名的非测试文件仍按总长违规报出。
        path = self.write_source(
            "def test_this_is_a_very_long_descriptive_test_name(rho):\n"
            "    return rho\n",
            name="sample.py",
        )
        self.assert_detected(
            self.run_lint([path]),
            "naming-total-length",
            "test_this_is_a_very_long_descriptive_test_name",
        )

    def test_python_double_leading_non_dunder_reported(self) -> None:
        path = self.write_source(
            "def __double(rho):\n"
            "    return rho\n",
            name="sample.py",
        )
        self.assert_detected(self.run_lint([path]), "naming-underscore-form", "__double")

    def test_python_continuous_underscore_reported(self) -> None:
        path = self.write_source(
            "def calc__rho(rho):\n"
            "    return rho\n",
            name="sample.py",
        )
        self.assert_detected(self.run_lint([path]), "naming-underscore-form", "calc__rho")

    def test_python_non_test_underscore_count_reported(self) -> None:
        path = self.write_source(
            "def calc_rho_from_wfc_spin(rho):\n"
            "    return rho\n",
            name="sample.py",
        )
        self.assert_detected(
            self.run_lint([path]), "naming-underscore-count", "calc_rho_from_wfc_spin"
        )

    # --- 豁免 -----------------------------------------------------------------

    def test_nolint_with_reason_and_registration_suppresses(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "评估脚本沿用既有短名", "reviewer", "2026-12-05")]
        )
        self.write_source(
            "namespace adm {\n"
            "int vec = 0;  // NOLINT(naming-abbr-unregistered): 评估脚本沿用既有短名\n"
            "} // namespace adm\n"
        )
        self.assert_clean(self.run_lint())

    def test_nolint_on_line_above_suppresses(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "外部接口拼写固定", "reviewer", "2026-12-05")]
        )
        self.write_source(
            "namespace adm {\n"
            "// NOLINT(naming-abbr-unregistered): 外部接口拼写固定\n"
            "int vec = 0;\n"
            "} // namespace adm\n"
        )
        self.assert_clean(self.run_lint())

    def test_nolint_without_reason_is_rejected(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "理由", "reviewer", "2026-12-05")]
        )
        self.write_source(
            "namespace adm {\nint vec = 0;  // NOLINT(naming-abbr-unregistered)\n} // namespace adm\n"
        )
        result = self.run_lint()
        self.assertIn("naming-exemption-invalid", result.stdout)
        self.assertIn("naming-abbr-unregistered", result.stdout)

    def test_nolint_without_registration_is_rejected(self) -> None:
        self.write_source(
            "namespace adm {\nint vec = 0;  // NOLINT(naming-abbr-unregistered): 没登记\n} // namespace adm\n"
        )
        self.assert_detected(self.run_lint(), "naming-exemption-unregistered", "vec")

    def test_stale_exemption_row_is_reported(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "早已删掉的豁免", "reviewer", "2026-12-05")]
        )
        self.write_source(COMPLIANT_SOURCE)
        result = self.run_lint()
        self.assert_detected(result, "naming-exemption-stale", "vec")

    def test_exemption_row_requires_approver(self) -> None:
        self.write_exemptions([("vec", "naming-abbr-unregistered", "理由", "", "")])
        result = self.run_lint()
        self.assertIn("缺理由/批准人/日期", result.stderr)

    # --- 配置错误 -------------------------------------------------------------

    def test_missing_registry_exits_with_usage_error(self) -> None:
        self.registry.unlink()
        self.write_source(COMPLIANT_SOURCE)
        result = self.run_lint()
        self.assertEqual(result.returncode, 2)
        self.assertIn("缩写注册表不存在", result.stderr)

    def test_missing_source_path_exits_with_usage_error(self) -> None:
        result = self.run_lint([self.root / "no-such-dir"])
        self.assertEqual(result.returncode, 2)

    # --- 注册表 parser：单元格内转义竖线（BL-lint-parser） ---------------------

    #: kb 行原形式：语义列含 bra-ket 转义竖线 `\|`，朴素 split("|") 会把它当分列符。
    KB_ESCAPED_ROW = (
        "| kb | Kleinman-Bylander | 非局域赝势可分离形式"
        "（V_NL=Σ_ij D_ij Σ_m \\|β_i Y_lm⟩⟨β_j Y_lm\\|） | 已登记 | 批8 |"
    )
    #: 同一行的 Unicode 竖线（∣ U+2223）形式：本就不是分列符，同样须正确解析。
    KB_UNICODE_ROW = (
        "| kb | Kleinman-Bylander | 非局域赝势可分离形式"
        "（V_NL=Σ_ij D_ij Σ_m ∣β_i Y_lm⟩⟨β_j Y_lm∣） | 已登记 | 批8 |"
    )

    def write_registry_text(self, body: str) -> None:
        self.registry.write_text(body, encoding="utf-8")

    def registry_markdown_with(self, row: str) -> str:
        return (
            "# 缩写注册表（转义竖线夹具）\n"
            "\n"
            "| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |\n"
            "|---|---|---|---|---|\n"
            f"{row}\n"
            "| pw | planewave | 平面波 | 已登记 | |\n"
        )

    def test_table_cells_does_not_split_on_escaped_pipe(self) -> None:
        cells = LINT_MODULE._table_cells(self.KB_ESCAPED_ROW)
        self.assertEqual(len(cells), 5, msg=f"分列数应为 5，实际 {len(cells)}：{cells}")
        self.assertEqual(cells[0], "kb")
        self.assertIn("\\|β_i Y_lm⟩⟨β_j Y_lm\\|", cells[2])
        self.assertEqual(cells[3], "已登记")

    def test_table_cells_handles_unicode_vertical_bar(self) -> None:
        cells = LINT_MODULE._table_cells(self.KB_UNICODE_ROW)
        self.assertEqual(len(cells), 5, msg=f"分列数应为 5，实际 {len(cells)}：{cells}")
        self.assertEqual(cells[3], "已登记")

    def test_load_abbreviations_accepts_escaped_pipe_semantic_column(self) -> None:
        for row in (self.KB_ESCAPED_ROW, self.KB_UNICODE_ROW):
            with self.subTest(row=row):
                self.write_registry_text(self.registry_markdown_with(row))
                registered, warnings = LINT_MODULE.load_abbreviations(self.registry)
                self.assertEqual(warnings, [])
                self.assertEqual(registered, frozenset({"kb", "pw"}))

    def test_escaped_pipe_row_registers_abbreviation_without_false_report(self) -> None:
        self.write_registry_text(self.registry_markdown_with(self.KB_ESCAPED_ROW))
        self.write_source("namespace adm {\nint kb = 0;\n} // namespace adm\n")
        self.assert_clean(self.run_lint())

    def test_registry_row_with_escaped_pipe_still_reports_unregistered(self) -> None:
        # 反向保护：parser 放宽后不得把未登记的疑似缩写放过去。
        self.write_registry_text(self.registry_markdown_with(self.KB_ESCAPED_ROW))
        self.write_source("namespace adm {\nint vec = 0;\n} // namespace adm\n")
        self.assert_detected(self.run_lint(), "naming-abbr-unregistered", "vec")

    # --- 真实仓库冒烟 ---------------------------------------------------------

    def test_runs_on_repository_tree(self) -> None:
        result = subprocess.run(
            [sys.executable, str(LINT), "--root", str(REPO_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertIn(result.returncode, (0, 1), msg=f"stderr:\n{result.stderr}")
        self.assertIn("lint_naming: 扫描", result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("已登记缩写", result.stdout)


if __name__ == "__main__":
    unittest.main()
