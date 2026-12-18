"""规则检查：NOLINT 指令解析 + 命名硬上限/缩写合规判定（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。"""

from __future__ import annotations

import re

from lint_naming_constants import (
    ABBR_MAX_SEGMENT_LEN,
    CHECK_ABBR_CASE,
    CHECK_ABBR_UNREGISTERED,
    CHECK_MIN_LEN,
    CHECK_SEGMENT_LEN,
    CHECK_TOTAL_LEN,
    CHECK_UNDERSCORE_COUNT,
    CHECK_UNDERSCORE_FORM,
    CPP_TYPE_TOKENS,
    MAX_SEGMENT_LEN,
    MAX_TOTAL_LEN,
    MAX_UNDERSCORES,
    MIN_VARIABLE_LEN,
    PLAIN_SHORT_WORDS,
)
from lint_naming_model import Decl, Directive, Finding
from lint_naming_source import SourceFile


# ----------------------------------------------------------------------------------
# 规则检查
# ----------------------------------------------------------------------------------

RE_NOLINT = re.compile(r"NOLINT\s*\(\s*([^)]*)\)\s*,?\s*(.*)", re.S)


def parse_nolint_directives(source: SourceFile, exempt_checks: frozenset) -> list[Directive]:
    directives: list[Directive] = []
    code_lines = source.code.splitlines()
    for comment in source.comments:
        body = re.sub(r"^\s*(?://|/\*+|\*+)", "", comment.text)
        match = RE_NOLINT.search(body)
        if not match:
            continue
        requests = frozenset(part for part in re.split(r"[,;\s]+", match.group(1)) if part)
        reason = match.group(2).strip().rstrip("*/").strip().lstrip(":-").strip()
        checks = frozenset(check for check in requests if check in exempt_checks)
        line, _ = source.line_column(comment.offset)
        code_on_line = line - 1 < len(code_lines) and bool(code_lines[line - 1].strip())
        # 独占一行的 NOLINT 顺延到下一行有代码的行（最多看 3 行）。
        target_lines = [line]
        if comment.text.lstrip().startswith(("//", "/*")) and not code_on_line:
            for candidate in range(line, min(line + 3, len(code_lines))):
                if code_lines[candidate].strip():
                    target_lines.append(candidate + 1)
                    break
        direct_checks = checks or frozenset({"naming-*"})
        for target in target_lines:
            directives.append(
                Directive(
                    offset=comment.offset,
                    line=target,
                    checks=direct_checks,
                    reason=reason,
                    valid=len(reason) >= 3,
                )
            )
    return directives


def pascal_segments(name: str) -> list[str]:
    segments: list[str] = []
    for part in name.split("_"):
        if not part:
            continue
        current = part[0]
        for index in range(1, len(part)):
            char = part[index]
            previous_upper = part[index - 1].isupper()
            next_lower = index + 1 < len(part) and part[index + 1].islower()
            if char.isupper() and (not previous_upper or next_lower):
                segments.append(current)
                current = char
            else:
                current += char
        segments.append(current)
    return segments


def snake_segments(name: str) -> list[str]:
    return [part for part in name.split("_") if part]


def effective_name(decl: Decl, source: SourceFile | None = None) -> str:
    """去掉语言约定的私有标记：C++ 变量尾 `_`、Python 单前导 `_`。

    私有标记不参与长度与下划线计数（RULES §3 / ADR-0060 D5）；Python 双前导（非 dunder）
    与 dunder 不在此剥离，由 `check_decl` 分别按违规与豁免处理。
    """
    name = decl.name
    if decl.kind == "variable" and len(name) > 1 and name.endswith("_"):
        return name[:-1]
    if (
        source is not None
        and source.path.suffix == ".py"
        and len(name) > 1
        and name.startswith("_")
        and not name.startswith("__")
    ):
        return name[1:]
    return name


def is_dunder(name: str) -> bool:
    """Python dunder（双前后下划线，如 `__init__`）；ADR-0060 D5 允许。"""
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def is_test_function(decl: Decl, source: SourceFile) -> bool:
    """`tests/` 下的 Python `test_*` 函数：豁免总长/下划线数硬上限（ADR-0060 D5）。"""
    return (
        source.path.suffix == ".py"
        and decl.kind == "function"
        and decl.name.startswith("test_")
        and "tests" in source.path.parts
    )


def is_plain_word(segment: str) -> bool:
    """段是否只是普通英文短词（含简单复数形式）/ 语言内建类型名，从而不需要缩写登记。"""
    lowered = segment.lower()
    if lowered in PLAIN_SHORT_WORDS or lowered in CPP_TYPE_TOKENS:
        return True
    return lowered.endswith("s") and lowered[:-1] in PLAIN_SHORT_WORDS


def check_decl(decl: Decl, source: SourceFile, registered: frozenset) -> list[Finding]:
    is_python = source.path.suffix == ".py"
    dunder = is_python and is_dunder(decl.name)
    test_function = is_test_function(decl, source)
    name = effective_name(decl, source)
    path, line, column = source.locate(decl.offset)
    findings: list[Finding] = []

    def report(check: str, message: str) -> None:
        findings.append(Finding(path, line, column, check, decl.name, message))

    if len(name) > MAX_TOTAL_LEN and not test_function:
        report(CHECK_TOTAL_LEN, f"总长 {len(name)} > {MAX_TOTAL_LEN}")

    if decl.kind == "type":
        segments = pascal_segments(name)
    else:
        segments = snake_segments(name)

    too_long_segments = [segment for segment in segments if len(segment) > MAX_SEGMENT_LEN]
    if too_long_segments:
        detail = ", ".join(f"'{segment}'({len(segment)})" for segment in too_long_segments)
        report(CHECK_SEGMENT_LEN, f"段 {detail} 超过 {MAX_SEGMENT_LEN} 字符")

    if decl.kind == "type":
        if is_python:
            # 单前导 `_`（私有标记）已由 effective_name 剥离；其余位置仍禁下划线。
            if "_" in name:
                report(CHECK_UNDERSCORE_FORM, "PascalCase 类型名不得含下划线")
        elif "_" in decl.name:
            report(CHECK_UNDERSCORE_FORM, "PascalCase 类型名不得含下划线")
    elif dunder:
        pass  # Python dunder（__init__ 等）允许：不查下划线形态/数量（ADR-0060 D5）。
    elif is_python:
        if name.startswith("__"):
            report(CHECK_UNDERSCORE_FORM, "禁止双前导下划线（非 dunder）")
        elif "__" in name:
            report(CHECK_UNDERSCORE_FORM, "禁止连续下划线")
        if not test_function and name.count("_") > MAX_UNDERSCORES:
            report(CHECK_UNDERSCORE_COUNT, f"下划线 {name.count('_')} 个 > {MAX_UNDERSCORES}")
    else:
        if len(name) >= 2 and name.startswith("_"):
            report(CHECK_UNDERSCORE_FORM, "禁止前导下划线")
        if "__" in name:
            report(CHECK_UNDERSCORE_FORM, "禁止连续下划线")
        if name.count("_") > MAX_UNDERSCORES:
            report(CHECK_UNDERSCORE_COUNT, f"下划线 {name.count('_')} 个 > {MAX_UNDERSCORES}")

    if decl.kind == "variable" and len(name) < MIN_VARIABLE_LEN and name.lower() not in registered:
        report(CHECK_MIN_LEN, f"变量名长 {len(name)} < {MIN_VARIABLE_LEN} 且未登记短名")

    # 缩写合规：常量/宏（单位符号、ADM_ 配置宏）与命名空间（项目短名）不查注册表。
    if decl.kind in ("variable", "function", "type"):
        unregistered: list[str] = []
        mis_cased: list[str] = []
        for segment in segments:
            lowered = segment.lower()
            if not lowered:
                continue
            # 单字母段（循环变量 i/j、模板参数 T）属最小长度问题，由 naming-min-length 管，
            # 不再重复算作"未登记缩写"。
            if len(lowered) == 1:
                continue
            if decl.kind == "type" and len(segment) >= 2 and segment.isupper():
                mis_cased.append(segment)
                continue
            if len(lowered) > ABBR_MAX_SEGMENT_LEN:
                continue
            if lowered in registered or is_plain_word(lowered):
                continue
            unregistered.append(segment)
        if mis_cased:
            fixed = ", ".join(f"'{segment}'→'{segment[0]}{segment[1:].lower()}'" for segment in mis_cased)
            report(CHECK_ABBR_CASE, f"缩写按词，非全大写：{fixed}")
        if unregistered:
            report(CHECK_ABBR_UNREGISTERED, f"段 {', '.join(f'{s!r}' for s in unregistered)} 疑似未登记缩写")

    return findings
