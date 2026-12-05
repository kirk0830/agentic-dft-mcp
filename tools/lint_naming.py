#!/usr/bin/env python3
"""abacus-kernel 命名 lint（RULES §3 命名硬上限 + 严格缩写注册表）。

为什么自研：clang-tidy（LLVM 18）的 readability-identifier-naming 只管大小写/前后缀，
readability-identifier-length 只管**最小**长度；"总长 / 段长 / 下划线数 / 缩写合规"
没有现成 check（见 docs/tasks/wave-1/01-env-and-skeleton.md 的结论）。本工具补这一块。

检查项（check 名同时是 `// NOLINT(...)` 里要写的记号）：

  naming-total-length          标识符总长 ≤ 32（私有成员尾 `_` 不计）
  naming-segment-length        snake 词 / Pascal 大写词单段 ≤ 16
  naming-underscore-count      snake_case 下划线数 ≤ 3（尾 `_` 不计）
  naming-underscore-form       禁前导/双下划线；PascalCase 类型名不得含下划线
  naming-min-length            变量名 ≥ 2（注册短索引/别名豁免）
  naming-abbr-unregistered     短段（≤4 字符）视为疑似缩写，必须已登记
  naming-abbr-case             PascalCase 中缩写按词：Fft/Xc/Pw，不得 FFT/XC/PW

未被上面覆盖的两项由现成工具负责，本工具刻意不重复实现：
  - 大小写与前后缀：clang-tidy readability-identifier-naming
  - 最小长度下限的 clang 侧兜底：readability-identifier-length

标识符提取（命令行不传路径时的默认范围：include/ src/ tests/）：
  - 正则扫描声明处（namespace / class / struct / enum / using / typedef / 模板参数 /
    函数签名 / 变量声明 / 函数形参 / #define），扫描前先剥掉注释与字符串字面量。
  - 未使用 libclang AST：两个可用 Python 环境（系统 python3.12 与 abk-py）都没有
    clang 绑定，也没有可用的 compile_commands.json，AST 路线留待后续任务卡
    （接口已按"声明提取 → 规则检查"两段切开，换提取器不影响检查逻辑）。

缩写判定是启发式的（无 AST、无英文词典，见 docs/design/naming-lint.md"已知局限"）：
  - 段长 > 4 视为全称词，不查注册表；
  - 段长 ≤ 4 视为疑似缩写，必须命中注册表，或命中 PLAIN_SHORT_WORDS（既非缩写的普通
    英文短词，如 name/size/mix）；
  - UPPER_SNAKE 常量与 #define 配置宏、命名空间名不查缩写注册表（单位符号/项目短名）。

豁免：`// NOLINT(naming-xxx): 理由` 写在声明同一行，或独占一行放在声明上一行；
理由缺失视为无效豁免；被豁免的 (标识符, check) 必须登记在
docs/design/naming-exemptions.md，否则报 naming-exemption-unregistered；
登记了却没人用则报 naming-exemption-stale。

用法：
  python3 tools/lint_naming.py                  # 扫默认目录（include/ src/ bindings/ tests/）
  python3 tools/lint_naming.py src/foo.cpp      # 扫指定文件/目录
  python3 tools/lint_naming.py --registry R --exemptions E [paths...]

退出码：0 无问题；1 有 violation；2 用法/配置错误。
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import re
import sys
from pathlib import Path

# ----------------------------------------------------------------------------------
# 规则常量（RULES §3 已定的硬上限）
# ----------------------------------------------------------------------------------

MAX_TOTAL_LEN = 32
MAX_SEGMENT_LEN = 16
MAX_UNDERSCORES = 3
MIN_VARIABLE_LEN = 2

#: 段长不超过该值的段按"疑似缩写"处理，必须命中注册表或 PLAIN_SHORT_WORDS。
ABBR_MAX_SEGMENT_LEN = 4

SOURCE_SUFFIXES = frozenset({".h", ".hh", ".hpp", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh"})
#: `bindings/` 是 C++→Python 绑定层（ADR-0014），与 include/ src/ 同等受命名规范约束。
DEFAULT_SCAN_DIRS = ("include", "src", "bindings", "tests")

CHECK_TOTAL_LEN = "naming-total-length"
CHECK_SEGMENT_LEN = "naming-segment-length"
CHECK_UNDERSCORE_COUNT = "naming-underscore-count"
CHECK_UNDERSCORE_FORM = "naming-underscore-form"
CHECK_MIN_LEN = "naming-min-length"
CHECK_ABBR_UNREGISTERED = "naming-abbr-unregistered"
CHECK_ABBR_CASE = "naming-abbr-case"
CHECK_EXEMPT_INVALID = "naming-exemption-invalid"
CHECK_EXEMPT_UNREGISTERED = "naming-exemption-unregistered"
CHECK_EXEMPT_STALE = "naming-exemption-stale"

#: 非缩写的普通英文短词（政策无关的语言事实，非缩写白名单）。
#: 只放"本身就是一个完整英文词"的段；buf/vec/tmp/ptr 之类的短写一律不放，
#: 它们必须走 docs/design/abbreviations.md 登记。
#: 例外：`calc` 是 RULES §3 明定的物理量计算前缀（calc_<量>），按普通词处理。
#: 补录记录：`slab`（wave-3/01）—— 与已收录的 slot/spin/step 同类的完整英文词，
#: 是"实空间 z 向连续切片"的通用叫法；它不是缩写，故按本文档 §4 补进本表而非注册表。
#: 若评审认为它应作为领域术语进注册表，则回退此行并在 abbreviations.md 登记。
PLAIN_SHORT_WORDS = frozenset(
    """
    all am an and any are area as at atom auto back bad band base be best body both
    box by calc call case cell code copy core cost data do done down drop each edge
    else even ever fast few file fill find first fit flat form four free from full
    go grid grow half head here hide hold home if in into is it item join keep key
    kind last late left less like line link list load long loop main make many map
    mark mask mass math me mix mode more most move much must my name near need new
    next no node none norm note of old on one only open or over pair part pass path
    pick plan pull pure push rank rate read real rest root row same save seed self
    send show side sign size slab slot slow so some sort spin step stop sum swap tag
    tail take test text than that them then they this tie time to told tool trip true
    turn two type unit up upon us use used user very view wait want wave we well were
    what when will with word work year zero
    """.split()
)

#: 出现在标识符段里属于"语言内建类型名"，不是缩写（如 calc_rho_to_int 的 `int`）。
CPP_TYPE_TOKENS = frozenset(
    """
    bool char char8 char16 char32 double float int long short signed unsigned void auto
    """.split()
)

KEYWORDS = frozenset(
    """
    alignas alignof asm auto bool break case catch char char8_t char16_t char32_t
    class co_await co_return co_yield concept const consteval constexpr constinit
    const_cast continue decltype default delete do double dynamic_cast else enum
    explicit export extern false float for friend goto if inline int long mutable
    namespace new noexcept nullptr operator private protected public register
    reinterpret_cast requires return short signed sizeof static static_assert
    static_cast struct switch template this thread_local throw true try typedef
    typeid typename union unsigned using virtual void volatile wchar_t while
    defined include pragma ifdef ifndef endif define undef
    """.split()
)

#: 出现在"类型位置"就说明这不是变量/函数声明，而是语句关键字。
NON_TYPE_KEYWORDS = frozenset(
    """
    return delete case else do throw co_return co_yield goto using typedef namespace
    class struct enum template public private protected friend operator new break
    continue default if while for switch catch sizeof alignof decltype static_assert
    assert extern import module concept requires not and or xor true false nullptr
    this
    """.split()
)

#: `name(` 里 name 不可能是函数名的情形（关键字/内建运算符样式的关键字）。
NON_FUNC_NAMES = NON_TYPE_KEYWORDS | KEYWORDS

# 私有成员尾 `_`、以及形如 `[[nodiscard]]` 之类的属性都不参与长度统计（见文档）。


# ----------------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Finding:
    path: str
    line: int
    column: int
    check: str
    identifier: str
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: {self.check}: {self.message} [{self.identifier}]"


@dataclasses.dataclass(frozen=True)
class Decl:
    kind: str  # namespace | type | function | variable | constant | macro
    name: str
    offset: int


@dataclasses.dataclass(frozen=True)
class Comment:
    offset: int
    text: str


@dataclasses.dataclass(frozen=True)
class Directive:
    offset: int
    line: int
    checks: frozenset
    reason: str
    valid: bool


@dataclasses.dataclass(frozen=True)
class ExemptionRow:
    identifier: str
    checks: frozenset
    reason: str
    approver: str
    date: str
    path: str
    line: int

    @property
    def valid(self) -> bool:
        return bool(self.reason.strip()) and bool(self.approver.strip()) and bool(self.date.strip())

    def covers(self, identifier: str, check: str) -> bool:
        if self.identifier != identifier or not self.valid:
            return False
        return check in self.checks or "naming-*" in self.checks


# ----------------------------------------------------------------------------------
# 源码预处理：剥注释与字符串（保留偏移与换行），并单独收集注释体供 NOLINT 使用
# ----------------------------------------------------------------------------------


def strip_comments_and_literals(text: str) -> tuple[str, list[Comment]]:
    out = list(text)
    comments: list[Comment] = []
    total = len(text)
    index = 0

    def blank(begin: int, end: int) -> None:
        for pos in range(begin, end):
            if out[pos] != "\n":
                out[pos] = " "

    while index < total:
        char = text[index]
        if char == "/" and index + 1 < total and text[index + 1] == "/":
            end = text.find("\n", index)
            end = total if end < 0 else end
            comments.append(Comment(index, text[index:end]))
            blank(index, end)
            index = end
            continue
        if char == "/" and index + 1 < total and text[index + 1] == "*":
            end = text.find("*/", index + 2)
            end = total if end < 0 else end + 2
            comments.append(Comment(index, text[index:end]))
            blank(index, end)
            index = end
            continue
        if char == '"':
            cursor = index + 1
            while cursor < total and text[cursor] != '"':
                if text[cursor] == "\\":
                    cursor += 1
                cursor += 1
            end = min(cursor + 1, total)
            blank(index, end)
            index = end
            continue
        if char == "'" and not (index > 0 and (text[index - 1].isdigit() or text[index - 1].isalnum())):
            cursor = index + 1
            while cursor < total and text[cursor] != "'":
                if text[cursor] == "\\":
                    cursor += 1
                cursor += 1
            end = min(cursor + 1, total)
            blank(index, end)
            index = end
            continue
        index += 1
    return "".join(out), comments


class SourceFile:
    """一个待检查源文件：保留原文、剥净的代码文本、行号索引。"""

    def __init__(self, path: Path, text: str) -> None:
        self.path = path
        self.text = text
        self.code, self.comments = strip_comments_and_literals(text)
        self._line_starts = [0]
        for position, char in enumerate(text):
            if char == "\n":
                self._line_starts.append(position + 1)

    def line_column(self, offset: int) -> tuple[int, int]:
        line_index = bisect.bisect_right(self._line_starts, offset) - 1
        return line_index + 1, offset - self._line_starts[line_index] + 1

    def locate(self, offset: int) -> tuple[str, int, int]:
        line, column = self.line_column(offset)
        return str(self.path), line, column


# ----------------------------------------------------------------------------------
# 声明提取（正则启发式；只读注释剥净后的代码）
# ----------------------------------------------------------------------------------

RE_NAMESPACE = re.compile(r"\bnamespace\s+([A-Za-z_]\w*)")
RE_TYPE_DEF = re.compile(r"\b(?:class|struct|union|enum(?:\s+class)?)\s+([A-Za-z_]\w*)")
RE_USING = re.compile(r"\busing\s+([A-Za-z_]\w*)\s*=")
RE_TYPEDEF = re.compile(r"\btypedef\b[^;{}]*?([A-Za-z_]\w*)\s*;")
RE_TEMPLATE = re.compile(r"\btemplate\s*<([^;{}]*?)>\s*(?=[A-Za-z_]|template)")
RE_MACRO = re.compile(r"(?m)^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)")
RE_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
RE_VAR = re.compile(
    r"(?P<lead>(?:^|(?<=[;{}()\[\],=\n]))[ \t]*)"
    r"(?P<type>(?:(?:const|constexpr|static|inline|volatile|mutable|unsigned|signed|long|short)"
    r"[ \t]+)*"
    r"[A-Za-z_]\w*(?:[ \t]*<[^;{}()\[\]]*?>)?(?:[ \t]*::[ \t]*[A-Za-z_]\w*)*)"
    r"(?:[ \t]+|[ \t]*[*&]+[ \t]*)"
    r"(?P<name>[A-Za-z_]\w*)[ \t]*(?=[=;{,)\[])",
    re.M,
)
RE_IDENT = re.compile(r"[A-Za-z_]\w*")
#: 括号内出现 `name(` 说明被当成"形参表"的那段其实是**实参表**（构造调用）。
RE_CALL_EXPRESSION = re.compile(r"\b[A-Za-z_]\w*\s*\(")


def matching_paren(code: str, open_index: int) -> int | None:
    depth = 0
    for position in range(open_index, len(code)):
        char = code[position]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return position
    return None


def split_top_level(text: str, separator: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in text:
        if char in "(<[{":
            depth += 1
        elif char in ")>]}":
            depth -= 1
        if char == separator and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _known_type_names(code: str) -> set[str]:
    names: set[str] = set()
    for pattern in (RE_TYPE_DEF, RE_USING):
        for match in pattern.finditer(code):
            names.add(match.group(1))
    for word in RE_IDENT.findall(code):
        if word[:1].isupper():
            names.add(word)
    return names


def _looks_like_constructor_call(code: str, begin: int, end: int) -> bool:
    """判断 `name(...)` 的括号内是实参表（变量定义的构造调用）还是形参表。

    启发式：形参里出现 `名字(` 只有函数指针 / 尾置返回等罕见写法，实参里则几乎必然出现
    （`dtype::of<T>()`、`std::move(v)`、`buf.size()`）。宁可少报——误判方向是把函数声明
    当变量（不查形参），不会误改代码。
    """
    return RE_CALL_EXPRESSION.search(code, begin, end) is not None


def extract_decls(source: SourceFile) -> list[Decl]:
    code = source.code
    decls: list[Decl] = []
    known_types = _known_type_names(code)

    for match in RE_NAMESPACE.finditer(code):
        decls.append(Decl("namespace", match.group(1), match.start(1)))
    for pattern in (RE_TYPE_DEF, RE_USING, RE_TYPEDEF):
        for match in pattern.finditer(code):
            decls.append(Decl("type", match.group(1), match.start(1)))
    for match in RE_TEMPLATE.finditer(code):
        for word in re.finditer(r"\b(?:typename|class)\s+([A-Za-z_]\w*)", match.group(1)):
            offset = match.start(1) + word.start(1)
            decls.append(Decl("type", word.group(1), offset))
    for match in RE_MACRO.finditer(code):
        decls.append(Decl("macro", match.group(1), match.start(1)))

    function_lines: set[tuple[int, str]] = set()
    for match in RE_CALL.finditer(code):
        name = match.group(1)
        if name in NON_FUNC_NAMES:
            continue
        # 构造函数与类型同名：类型名本身已在 class/struct 处检查，此处不按函数名重复计票。
        if name in known_types:
            continue
        open_index = match.end() - 1
        close_index = matching_paren(code, open_index)
        if close_index is None:
            continue
        tail = code[close_index + 1 : close_index + 240]
        if not re.match(
            r"\s*(?:const\b\s*)?(?:noexcept\b(?:\s*\([^)]*\))?\s*)?(?:override\b\s*)?"
            r"(?:final\b\s*)?(?:->\s*[^;{]*?)?\s*[{;=]",
            tail,
        ):
            continue
        head = code[max(0, match.start() - 240) : match.start()]
        head = re.sub(r"(?:[A-Za-z_]\w*(?:[ \t]*<[^<>]*>)?[ \t]*::[ \t]*)+\s*$", "", head)
        if re.search(r"(?:\.|->)\s*$", head):
            continue
        if not re.search(r"(?:[A-Za-z_]\w*|[*&>])\s*$", head):
            continue
        head_words = RE_IDENT.findall(head)
        if head_words and head_words[-1] in NON_TYPE_KEYWORDS:
            continue
        if not head_words and not re.search(r"[*&>]\s*$", head):
            continue
        line, _ = source.line_column(match.start(1))
        if _looks_like_constructor_call(code, open_index + 1, close_index):
            # `Type name(实参...)` 是变量定义的构造调用，不是函数声明：只记变量名。否则构造
            # 实参会经 _extract_params 被登记成形参（如 `dtype::of<T>()` 把模板参数 `T`
            # 当变量报 naming-min-length），出现并不存在的违规。
            kind = "constant" if name.isupper() and len(name) > 1 else "variable"
            decls.append(Decl(kind, name, match.start(1)))
            continue
        decls.append(Decl("function", name, match.start(1)))
        function_lines.add((line, name))
        # 形参按变量处理（最小长度 / 缩写规则同样适用）。
        decls.extend(_extract_params(source, code, open_index + 1, close_index, known_types))

    for match in RE_VAR.finditer(code):
        name = match.group("name")
        type_text = match.group("type")
        if name in KEYWORDS:
            continue
        type_words = RE_IDENT.findall(type_text)
        if type_words and type_words[-1] in NON_TYPE_KEYWORDS:
            continue
        line, _ = source.line_column(match.start("name"))
        if (line, name) in function_lines:
            continue
        kind = "constant" if name.isupper() and len(name) > 1 else "variable"
        decls.append(Decl(kind, name, match.start("name")))

    # 形参会被"函数签名"与"变量声明"两条路径同时命中，按 (行, 名字, 类别) 去重。
    unique: dict[tuple[int, str, str], Decl] = {}
    for decl in decls:
        line, _ = source.line_column(decl.offset)
        unique.setdefault((line, decl.name, decl.kind), decl)
    return list(unique.values())


def _extract_params(
    source: SourceFile, code: str, begin: int, end: int, known_types: set[str]
) -> list[Decl]:
    decls: list[Decl] = []
    body = code[begin:end]
    offset = begin
    for chunk in split_top_level(body):
        chunk_start = offset
        offset += len(chunk) + 1
        text = chunk.split("=")[0]
        if not text.strip() or text.strip() in ("void", "..."):
            continue
        words = list(RE_IDENT.finditer(text))
        if not words:
            continue
        last = words[-1]
        name = last.group(0)
        if name in KEYWORDS:
            continue
        if len(words) == 1 and not re.search(r"[*&\[]", text):
            # `std::size_t` / `Buffer` 这类无名形参：唯一标识符是类型，不是变量。
            if name in known_types or name[:1].isupper():
                continue
        kind = "constant" if name.isupper() and len(name) > 1 else "variable"
        decls.append(Decl(kind, name, chunk_start + last.start()))
    return decls


# ----------------------------------------------------------------------------------
# 注册表与豁免表
# ----------------------------------------------------------------------------------


#: 分列符 = 未转义的 ASCII `|`。负向后顾排除 markdown 单元格内的 `\|`
#: （如 bra-ket 记号 `\|β_i Y_lm⟩⟨β_j Y_lm\|`）；Unicode 竖线（∣ U+2223 等）本就不是分列符。
RE_TABLE_DELIM = re.compile(r"(?<!\\)\|")


def _table_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    cells = RE_TABLE_DELIM.split(stripped)
    # 行首的 `|` 造出一个前导空元素；尾随的 `|` 同理。只丢弃这两个边界元素，不丢弃
    # 单元格内的空内容（如备注列留空），因此按"未转义分列符"的位置判断而非 strip("|")。
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return [cell.strip() for cell in cells]


def load_abbreviations(path: Path) -> tuple[frozenset, list[str]]:
    """从 abbreviations.md 读已登记缩写（首列 token + 状态列含"已登记"）。"""
    registered: set[str] = set()
    warnings: list[str] = []
    current_section = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            current_section = raw
            continue
        cells = _table_cells(raw)
        if len(cells) < 4:
            continue
        token = cells[0]
        if token in ("缩写",) or set(token) <= set("-: "):
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token):
            continue
        if "已登记" not in cells[3]:
            continue
        if "豁免" in current_section:
            continue
        registered.add(token.lower())
    if not registered:
        warnings.append(f"{path}: 未解析到任何已登记缩写（表头/状态列格式变了？）")
    return frozenset(registered), warnings


def load_exemptions(path: Path) -> tuple[list[ExemptionRow], list[str]]:
    if not path.exists():
        return [], [f"{path}: 不存在，按空豁免表处理"]
    rows: list[ExemptionRow] = []
    warnings: list[str] = []
    for index, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        cells = _table_cells(raw)
        if len(cells) < 5:
            continue
        identifier = cells[0]
        if identifier == "标识符" or set(identifier) <= set("-: "):
            continue
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
            continue
        checks = frozenset(part for part in re.split(r"[,;\s]+", cells[1]) if part)
        rows.append(
            ExemptionRow(
                identifier=identifier,
                checks=checks,
                reason=cells[2],
                approver=cells[3],
                date=cells[4],
                path=str(path),
                line=index,
            )
        )
    for row in rows:
        if not row.valid:
            warnings.append(f"{row.path}:{row.line}: 豁免行缺理由/批准人/日期，视为无效")
    return rows, warnings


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


def effective_name(decl: Decl) -> str:
    """去掉私有成员尾 `_`：它不参与长度与下划线计数。"""
    if decl.kind in ("variable",) and len(decl.name) > 1 and decl.name.endswith("_"):
        return decl.name[:-1]
    return decl.name


def is_plain_word(segment: str) -> bool:
    """段是否只是普通英文短词（含简单复数形式）/ 语言内建类型名，从而不需要缩写登记。"""
    lowered = segment.lower()
    if lowered in PLAIN_SHORT_WORDS or lowered in CPP_TYPE_TOKENS:
        return True
    return lowered.endswith("s") and lowered[:-1] in PLAIN_SHORT_WORDS


def check_decl(decl: Decl, source: SourceFile, registered: frozenset) -> list[Finding]:
    name = effective_name(decl)
    path, line, column = source.locate(decl.offset)
    findings: list[Finding] = []

    def report(check: str, message: str) -> None:
        findings.append(Finding(path, line, column, check, decl.name, message))

    if len(name) > MAX_TOTAL_LEN:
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
        if "_" in decl.name:
            report(CHECK_UNDERSCORE_FORM, "PascalCase 类型名不得含下划线")
    else:
        if len(name) >= 2 and name.startswith("_"):
            report(CHECK_UNDERSCORE_FORM, "禁止前导下划线")
        if "__" in name:
            report(CHECK_UNDERSCORE_FORM, "禁止连续下划线")
        if name.count("_") > MAX_UNDERSCORES:
            report(CHECK_UNDERSCORE_COUNT, f"下划线 {name.count('_')} 个 > {MAX_UNDERSCORES}")

    if decl.kind == "variable" and len(name) < MIN_VARIABLE_LEN and name.lower() not in registered:
        report(CHECK_MIN_LEN, f"变量名长 {len(name)} < {MIN_VARIABLE_LEN} 且未登记短名")

    # 缩写合规：常量/宏（单位符号、ABK_ 配置宏）与命名空间（项目短名）不查注册表。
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
    parser.add_argument("paths", nargs="*", help="待检查文件/目录（默认 include/ src/ bindings/ tests/）")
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

    targets = [Path(item) for item in arguments.paths] or [root / name for name in DEFAULT_SCAN_DIRS]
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


if __name__ == "__main__":
    sys.exit(main())
