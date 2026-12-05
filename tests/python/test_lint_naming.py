"""tools/lint_naming.py 的自测（wave-1/04）。

用 unittest.TestCase 写，pytest 与 `python3 -m unittest` 都能跑：
  ~/data/micromamba/envs/abk-py/bin/python -m pytest tests/python/test_lint_naming.py
  python3 -m unittest discover -s tests/python -p 'test_lint_naming.py'

覆盖：合成违规用例（超长 / 段超长 / 下划线超 / 未登记缩写 / 单字母未豁免 / 缩大小写错）
必须检出；合规用例通过；NOLINT 豁免生效；豁免登记表的一致性强校验；注册表缺失时报错退出。
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINT = REPO_ROOT / "tools" / "lint_naming.py"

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

namespace abk {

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

} // namespace abk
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
            "namespace abk {\n"
            "void use_short_names(Buffer& buf, BufferView& vw, int ik) {\n"
            "    (void)buf; (void)vw; (void)ik;\n"
            "    for (int i = 0; i < 2; ++i) {\n"
            "        (void)i;\n"
            "    }\n"
            "}\n"
            "} // namespace abk\n"
        )
        self.assert_clean(self.run_lint())

    def test_private_member_trailing_underscore_not_counted(self) -> None:
        # nrank_ 去掉尾 `_` 后是已登记缩写，且长度/下划线都不越界。
        self.write_registry(dict(FIXTURE_ABBREVIATIONS, nrank="number of ranks"))
        self.write_source(
            "namespace abk {\n"
            "class RankCounter {\n"
            "  public:\n"
            "    int nrank() const;\n"
            "  private:\n"
            "    int nrank_;\n"
            "};\n"
            "} // namespace abk\n"
        )
        self.assert_clean(self.run_lint())

    # --- 违规用例 -------------------------------------------------------------

    def test_detects_total_length(self) -> None:
        identifier = "a" * 16 + "_" + "b" * 16  # 33 字符，段长与下划线数都合规
        self.write_source(f"namespace abk {{\nint {identifier} = 0;\n}} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-total-length", identifier)

    def test_detects_segment_length(self) -> None:
        identifier = "b" * 17
        self.write_source(f"namespace abk {{\nint {identifier} = 0;\n}} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-segment-length", identifier)

    def test_detects_underscore_count(self) -> None:
        identifier = "a_b_c_d_e"  # 4 个下划线 > 3
        self.write_source(f"namespace abk {{\nint {identifier} = 0;\n}} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-underscore-count", identifier)

    def test_detects_underscore_form(self) -> None:
        self.write_source("namespace abk {\nint _hidden = 0;\n} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-underscore-form", "_hidden")

        self.write_source("namespace abk {\nint __double = 0;\n} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-underscore-form", "__double")

    def test_detects_pascal_type_with_underscore(self) -> None:
        self.write_source("namespace abk {\nclass Bad_Name {};\n} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-underscore-form", "Bad_Name")

    def test_detects_unregistered_abbreviation(self) -> None:
        self.write_source("namespace abk {\nint vec = 0;\n} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-abbr-unregistered", "vec")

    def test_detects_single_letter_variable(self) -> None:
        self.write_source("namespace abk {\nint x = 0;\n} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-min-length", "x")

    def test_detects_abbreviation_case_in_type(self) -> None:
        self.write_source("namespace abk {\nclass FFTPlan {};\n} // namespace abk\n")
        self.assert_detected(self.run_lint(), "naming-abbr-case", "FFTPlan")

    def test_comment_and_string_content_ignored(self) -> None:
        self.write_source(
            "namespace abk {\n"
            '// int vec = 0; 超长注释 aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n'
            'const char* text = "int vec = 0; aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";\n'
            "} // namespace abk\n"
        )
        self.assert_clean(self.run_lint())

    # --- 豁免 -----------------------------------------------------------------

    def test_nolint_with_reason_and_registration_suppresses(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "评估脚本沿用既有短名", "reviewer", "2026-12-05")]
        )
        self.write_source(
            "namespace abk {\n"
            "int vec = 0;  // NOLINT(naming-abbr-unregistered): 评估脚本沿用既有短名\n"
            "} // namespace abk\n"
        )
        self.assert_clean(self.run_lint())

    def test_nolint_on_line_above_suppresses(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "外部接口拼写固定", "reviewer", "2026-12-05")]
        )
        self.write_source(
            "namespace abk {\n"
            "// NOLINT(naming-abbr-unregistered): 外部接口拼写固定\n"
            "int vec = 0;\n"
            "} // namespace abk\n"
        )
        self.assert_clean(self.run_lint())

    def test_nolint_without_reason_is_rejected(self) -> None:
        self.write_exemptions(
            [("vec", "naming-abbr-unregistered", "理由", "reviewer", "2026-12-05")]
        )
        self.write_source(
            "namespace abk {\nint vec = 0;  // NOLINT(naming-abbr-unregistered)\n} // namespace abk\n"
        )
        result = self.run_lint()
        self.assertIn("naming-exemption-invalid", result.stdout)
        self.assertIn("naming-abbr-unregistered", result.stdout)

    def test_nolint_without_registration_is_rejected(self) -> None:
        self.write_source(
            "namespace abk {\nint vec = 0;  // NOLINT(naming-abbr-unregistered): 没登记\n} // namespace abk\n"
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
