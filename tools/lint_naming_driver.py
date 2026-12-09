"""lint 驱动与命令行入口（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。

脚本入口 / 可按文件路径载入的薄入口外壳见 tools/lint_naming.py（只重导出，不承载业务逻辑）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lint_naming_checks import check_decl, parse_nolint_directives
from lint_naming_constants import (
    CHECK_ABBR_CASE,
    CHECK_ABBR_UNREGISTERED,
    CHECK_EXEMPT_INVALID,
    CHECK_EXEMPT_STALE,
    CHECK_EXEMPT_UNREGISTERED,
    CHECK_MIN_LEN,
    CHECK_SEGMENT_LEN,
    CHECK_TOTAL_LEN,
    CHECK_UNDERSCORE_COUNT,
    CHECK_UNDERSCORE_FORM,
    DEFAULT_SCAN_DIRS,
    PYTHON_SCAN_GLOBS,
    SOURCE_SUFFIXES,
)
from lint_naming_decls import extract_decls
from lint_naming_model import ExemptionRow, Finding
from lint_naming_registry import load_abbreviations, load_exemptions
from lint_naming_source import SourceFile


# ----------------------------------------------------------------------------------
# 驱动
# ----------------------------------------------------------------------------------


def iter_sources(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(child for child in path.rglob("*") if child.suffix in SOURCE_SUFFIXES and child.is_file())
            )
        elif path.is_file():
            files.append(path)
    seen: set[Path] = set()
    unique: list[Path] = []
    for file in files:
        resolved = file.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(file)
    return unique


def default_targets(root: Path) -> list[Path]:
    """默认扫描目标：命名规范目录（C++ 后缀）+ 显式纳入的 Python 文件（PYTHON_SCAN_GLOBS）。

    目录扫描只收 SOURCE_SUFFIXES（C++）；Python 文件靠通配显式列出——全量 .py 覆盖仍有
    存量违规，归 BL-lint-python 卡，不在本门的默认范围。
    """
    targets = [root / name for name in DEFAULT_SCAN_DIRS]
    python_files = [path for pattern in PYTHON_SCAN_GLOBS for path in sorted(root.glob(pattern))]
    if not python_files:
        print(f"warning: 默认 Python 扫描通配无匹配：{PYTHON_SCAN_GLOBS}", file=sys.stderr)
    return targets + python_files


def lint(files: list[Path], registered: frozenset, exemptions: list[ExemptionRow]) -> list[Finding]:
    all_checks = frozenset(
        {
            CHECK_TOTAL_LEN,
            CHECK_SEGMENT_LEN,
            CHECK_UNDERSCORE_COUNT,
            CHECK_UNDERSCORE_FORM,
            CHECK_MIN_LEN,
            CHECK_ABBR_UNREGISTERED,
            CHECK_ABBR_CASE,
        }
    )
    findings: list[Finding] = []
    suppressed: list[tuple[str, str, str, int]] = []  # (identifier, check, path, line)

    for file in files:
        try:
            text = file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as error:
            findings.append(Finding(str(file), 0, 0, CHECK_EXEMPT_INVALID, "-", f"无法读取：{error}"))
            continue
        source = SourceFile(file, text)
        directives = parse_nolint_directives(source, all_checks)
        by_line: dict[int, list[Directive]] = {}
        for directive in directives:
            by_line.setdefault(directive.line, []).append(directive)
            if not directive.valid:
                _, line, column = source.locate(directive.offset)
                findings.append(
                    Finding(
                        str(file),
                        line,
                        column,
                        CHECK_EXEMPT_INVALID,
                        "-",
                        "NOLINT 缺理由（须写 `// NOLINT(naming-xxx): 理由`）",
                    )
                )

        for decl in extract_decls(source):
            for finding in check_decl(decl, source, registered):
                if _suppress(finding, by_line.get(finding.line, ()), suppressed):
                    continue
                findings.append(finding)

    used: set[int] = set()
    for identifier, check, path, line in suppressed:
        match = next(
            (index for index, row in enumerate(exemptions) if row.covers(identifier, check)),
            None,
        )
        if match is None:
            findings.append(
                Finding(
                    path,
                    line,
                    0,
                    CHECK_EXEMPT_UNREGISTERED,
                    identifier,
                    f"被豁免的 ({identifier}, {check}) 未登记在 naming-exemptions.md",
                )
            )
        else:
            used.add(match)
    for index, row in enumerate(exemptions):
        if index in used:
            continue
        findings.append(
            Finding(
                row.path,
                row.line,
                0,
                CHECK_EXEMPT_STALE,
                row.identifier,
                "豁免登记行没有对应的 NOLINT（失效条目应删除）",
            )
        )
    return findings


def _suppress(
    finding: Finding,
    directives: tuple,
    suppressed: list,
) -> bool:
    for directive in directives:
        if not directive.valid:
            continue
        if finding.check in directive.checks or "naming-*" in directive.checks:
            suppressed.append((finding.identifier, finding.check, finding.path, finding.line))
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="abacus-kernel 命名 lint：RULES §3 硬上限 + 严格缩写注册表",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="待检查文件/目录（默认 include/ src/ bindings/ server/ tests/ + tests/server_*.py）",
    )
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="仓库根目录（用于定位默认路径与文档）",
    )
    parser.add_argument("--registry", help="缩写注册表路径（默认 <root>/docs/design/abbreviations.md）")
    parser.add_argument(
        "--exemptions", help="豁免登记表路径（默认 <root>/docs/design/naming-exemptions.md）"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="只输出统计")
    arguments = parser.parse_args(argv)

    root = Path(arguments.root).resolve()
    registry_path = Path(arguments.registry).resolve() if arguments.registry else root / "docs/design/abbreviations.md"
    exemptions_path = (
        Path(arguments.exemptions).resolve()
        if arguments.exemptions
        else root / "docs/design/naming-exemptions.md"
    )

    if not registry_path.exists():
        print(f"error: 缩写注册表不存在：{registry_path}", file=sys.stderr)
        return 2

    registered, registry_warnings = load_abbreviations(registry_path)
    exemptions, exemption_warnings = load_exemptions(exemptions_path)
    warnings = registry_warnings + exemption_warnings

    targets = [Path(item) for item in arguments.paths] or default_targets(root)
    missing = [str(target) for target in targets if not target.exists()]
    if missing:
        print(f"error: 路径不存在：{', '.join(missing)}", file=sys.stderr)
        return 2

    files = iter_sources(targets)
    findings = lint(files, registered, exemptions)

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    if not arguments.quiet:
        for finding in findings:
            print(finding.render())

    violation_count = sum(1 for finding in findings if not finding.check.startswith("naming-exemption-stale"))
    print(
        f"lint_naming: 扫描 {len(files)} 个文件，{len(registered)} 个已登记缩写，"
        f"{len(exemptions)} 条豁免登记，发现 {len(findings)} 个问题"
        f"（其中 {len(findings) - violation_count} 条失效豁免登记）。"
    )
    return 1 if findings else 0
