"""C++ 声明提取：正则 + 声明/形参抽取（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。

只读剥净注释与字符串后的代码，规则检查留给 lint_naming_checks。
"""

from __future__ import annotations

import ast
import re

from lint_naming_constants import KEYWORDS, NON_FUNC_NAMES, NON_TYPE_KEYWORDS
from lint_naming_model import Decl
from lint_naming_source import SourceFile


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


def _python_offset(source: SourceFile, line: int, column: int) -> int:
    """AST 的 (行, UTF-8 字节列) → 字符偏移（与 SourceFile.line_column 同坐标）。"""
    lines = source.text.splitlines(keepends=True)
    offset = sum(len(text) for text in lines[: line - 1])
    if line - 1 < len(lines):
        prefix = lines[line - 1].encode("utf-8")[:column]
        offset += len(prefix.decode("utf-8", errors="ignore"))
    return offset


def _extract_python_decls(source: SourceFile) -> list[Decl] | None:
    """Python 文件用标准库 AST 提取 class / def / 形参。

    旧的 C++ 正则启发式对 Python 多行 def 漏报（`def name(` 的后括号与函数体 `=` 距离
    超过 240 字符窗口或中途遇 `{` 就丢），且带注解的形参把注解类型名当形参名。AST 是
    标准库、无第三方依赖；解析失败（语法错误）返回 None 回退到正则路径。
    """
    try:
        tree = ast.parse(source.text)
    except SyntaxError:
        return None
    decls: list[Decl] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            decls.append(
                Decl("type", node.name, _python_offset(source, node.lineno, node.col_offset))
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decls.append(
                Decl("function", node.name, _python_offset(source, node.lineno, node.col_offset))
            )
            arguments = node.args
            params = [
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
            ]
            if arguments.vararg is not None:
                params.append(arguments.vararg)
            if arguments.kwarg is not None:
                params.append(arguments.kwarg)
            for parameter in params:
                kind = (
                    "constant"
                    if parameter.arg.isupper() and len(parameter.arg) > 1
                    else "variable"
                )
                decls.append(
                    Decl(
                        kind,
                        parameter.arg,
                        _python_offset(source, parameter.lineno, parameter.col_offset),
                    )
                )
    return decls


def extract_decls(source: SourceFile) -> list[Decl]:
    if source.path.suffix == ".py":
        python_decls = _extract_python_decls(source)
        if python_decls is not None:
            return python_decls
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
