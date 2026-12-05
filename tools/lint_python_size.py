#!/usr/bin/env python3
"""abacus-kernel Python 文件代码行上限 lint（ADR-0028 §1/§2/§4/§5）。

检查项（check 名，报告里原样出现）：

  python-size-over-limit                单个 .py 文件"代码部分" > 500 行且不在整改 baseline（新文件硬门）
  python-size-baseline-growth           baseline 内文件的代码部分高于记录值（债务增长，禁）
  python-size-baseline-stale            baseline 条目已不必需（文件整改到位或已消失，条目须删）
  python-size-package-init-logic        包 __init__.py 承载业务逻辑（带体 def/class/if/try/...）
  python-size-package-star-import       包 __init__.py 用 `import *`（重导出契约不可机械核对）
  python-size-package-reexport-missing  __all__ 里的名字在 __init__.py 命名空间中未绑定
  python-size-package-exemption-stale   包化豁免登记不再被需要（失效条目应删除）
  python-size-parse-error               文件无法解析（语法错误 / 分词错误）

为什么自研（ADR-0028 §1）：现成工具没有"按代码部分计物理行"的口径（flake8/pylint 的
too-many-lines 按总行数），也没人检查"包化后 __init__.py 只重导出"这条契约。

度量口径（ADR-0028 §1，接口先行裁决 = ast 定位 docstring + tokenize 计物理行）：

  "代码部分" = 物理行中**非空行、非纯注释行、非 docstring** 的行；多行语句按实占物理行计。
  - 行内注释所在行**仍算代码**（该行有代码 token），只有"整行都是注释"才排除。
  - 多行字符串字面量（非 docstring）按它实占的物理行计（它是语句的一部分）。
  - docstring = 模块/类/函数（含 async）体第一条语句且其值是可静态求值的字符串常量
    （与 ast.get_docstring 同判据），其**实占物理行**整段排除；隐式拼接的多段 STRING 一并排除。
  为什么必须两个工具协作：
    * ast 能认出 docstring 及其跨度，但拿不到"纯注释行"（注释不进 AST）；
    * tokenize 能分出 COMMENT/NL/空行，但分不出"裸字符串表达式到底是不是 docstring"
      （`x = "..."` 与 `"..."` 只有 AST 上下文能区分）。
    故：ast 给出 docstring 跨度 → tokenize 对落在跨度内的 STRING token 不计 → 其余非空 token
    覆盖的物理行即代码行。两者都是标准库，无新依赖。

渐进整改 baseline（ADR-0028 §4，`tools/lint_size_baseline.json`）：

  - 只登记"当前实测代码部分 > 500"的现存文件，含记录值 + 整改说明；baseline 是**整改追踪**，
    不是永久豁免。
  - 实测 ≤ 记录值 → 通过（grandfather，待整改）；实测 > 记录值 → 债务增长，报错。
  - 实测回落到 ≤ 500 或文件已不存在 → 条目必须删除（`-stale`），否则 baseline 会越攒越像豁免。
  - 不在 baseline 的 > 500 文件 → 新文件硬门报错。
  - baseline 里的 `max_code_lines` 必须等于本工具的 500，改 JSON 不能放宽门。

包化重导出契约（ADR-0028 §2/§5，机械判据）：

  扫描范围内**每个含 `__init__.py` 的目录都视为包**（不猜测"它是不是由 foo.py 拆出来的"，
  因为拆出来的包与手写包在文件系统上无法区分；宁可对全部包一律要求 §5 的"只重导出"）。
  `__init__.py` 顶层语句只允许：模块 docstring / `import` / `from ... import ...`（非 `*`）/
  单个 `__all__` 赋值。其余（带体 def/class/if/try/for/with/其他赋值/表达式语句）即业务逻辑。
  例外：`package_exemptions` 登记的包（须写理由 + 日期），用于包级装配确实无法用纯重导出表达的
  场合（如 abk/__init__.py 的可选扩展装配，ADR-0017）；条目失效同样报 stale。
  "公开 API 可导入"的机械核对 = `__all__` 中每个名字必须由该文件的 import 绑定（不实际导入，
  以免执行重依赖；有 `import *` 时无法核对，先按 star-import 报错）。

用法：
  python3 tools/lint_python_size.py                      # 默认扫 python/abk、tests、tools
  python3 tools/lint_python_size.py tests/python         # 扫指定文件/目录
  python3 tools/lint_python_size.py --emit-over-limit    # 只打印超限文件与代码行数（生成 baseline 用）

退出码：0 无问题；1 有 violation；2 用法/配置错误。
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import io
import json
import sys
import tokenize
from pathlib import Path

# ----------------------------------------------------------------------------------
# 契约常量
# ----------------------------------------------------------------------------------

#: ADR-0028 §1 的硬上限（代码部分，不含空行/纯注释/docstring）。
MAX_CODE_LINES = 500

DEFAULT_SCAN_DIRS = ("python/abk", "tests", "tools")
BASELINE_RELPATH = "tools/lint_size_baseline.json"

CHECK_OVER_LIMIT = "python-size-over-limit"
CHECK_BASELINE_GROWTH = "python-size-baseline-growth"
CHECK_BASELINE_STALE = "python-size-baseline-stale"
CHECK_PACKAGE_LOGIC = "python-size-package-init-logic"
CHECK_PACKAGE_STAR = "python-size-package-star-import"
CHECK_PACKAGE_MISSING = "python-size-package-reexport-missing"
CHECK_PACKAGE_EXEMPT_STALE = "python-size-package-exemption-stale"
CHECK_PARSE = "python-size-parse-error"

#: 不计为代码 token 的类型：注释、行尾/逻辑行结束、缩进与文件尾。
NON_CODE_TOKENS = frozenset(
    {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
)

DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


# ----------------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Finding:
    path: str
    line: int
    column: int
    check: str
    subject: str
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: {self.check}: {self.message} [{self.subject}]"


@dataclasses.dataclass(frozen=True)
class Baseline:
    """整改 baseline：现存超限文件的记录值 + 包化豁免登记。"""

    entries: dict  # relpath -> 记录的代码行数
    notes: dict  # relpath -> 整改说明
    package_exemptions: dict  # relpath(__init__.py) -> (理由, 日期)

    def is_exempt_package(self, relpath: str) -> bool:
        return relpath in self.package_exemptions


class ConfigError(Exception):
    """baseline / 命令行配置错误（退出码 2）。"""


# ----------------------------------------------------------------------------------
# 度量：代码部分物理行数（ast 定位 docstring + tokenize 计行）
# ----------------------------------------------------------------------------------


def docstring_spans(tree: ast.AST) -> list:
    """返回所有 docstring 语句的 (起始行, 结束行) 跨度（1 起，含两端）。"""
    spans: list = []
    for node in ast.walk(tree):
        if not isinstance(node, DOCSTRING_OWNERS):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if not isinstance(first, ast.Expr):
            continue
        value = first.value
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        start = first.lineno
        end = getattr(value, "end_lineno", None) or start
        spans.append((start, end))
    return spans


def _in_spans(row: int, spans: list) -> bool:
    return any(start <= row <= end for start, end in spans)


def count_code_lines(text: str) -> int:
    """按 ADR-0028 §1 口径统计代码部分物理行数。

    抛 SyntaxError / tokenize.TokenError 表示文件不可度量（调用方转成 parse-error）。
    """
    spans = docstring_spans(ast.parse(text))
    rows: set = set()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type in NON_CODE_TOKENS:
            continue
        # docstring 的字符串字面量（含隐式拼接的多段）整段排除；同行其它 token 照常计。
        if token.type == tokenize.STRING and _in_spans(token.start[0], spans):
            continue
        rows.update(range(token.start[0], token.end[0] + 1))
    return len(rows)


# ----------------------------------------------------------------------------------
# 文件与包收集
# ----------------------------------------------------------------------------------


def collect_python_files(paths: list) -> list:
    files: list = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(child for child in path.rglob("*.py") if child.is_file()))
        elif path.is_file() and path.suffix == ".py":
            files.append(path)
    seen: set = set()
    unique: list = []
    for file in files:
        resolved = file.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(file)
    return unique


def collect_package_inits(paths: list) -> list:
    inits: list = []
    for path in paths:
        candidates = [path] if path.is_file() else sorted(path.rglob("__init__.py"))
        inits.extend(child for child in candidates if child.is_file() and child.name == "__init__.py")
    seen: set = set()
    unique: list = []
    for init in inits:
        resolved = init.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(init)
    return unique


def relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.resolve().as_posix()


# ----------------------------------------------------------------------------------
# 文件级 500 代码行门 + baseline 增长判定
# ----------------------------------------------------------------------------------


def measure_files(files: list, root: Path) -> tuple:
    """度量每个文件；返回 (relpath -> 代码行数, findings)。"""
    measured: dict = {}
    findings: list = []
    for file in files:
        relpath = relative_path(file, root)
        try:
            text = file.read_text(encoding="utf-8")
            measured[relpath] = count_code_lines(text)
        except (UnicodeDecodeError, OSError) as error:
            findings.append(Finding(relpath, 0, 0, CHECK_PARSE, relpath, f"无法读取：{error}"))
        except SyntaxError as error:
            findings.append(
                Finding(relpath, error.lineno or 0, error.offset or 0, CHECK_PARSE, relpath, f"语法错误：{error.msg}")
            )
        except tokenize.TokenError as error:
            findings.append(Finding(relpath, 0, 0, CHECK_PARSE, relpath, f"分词错误：{error}"))
    return measured, findings


def check_limits(measured: dict, baseline: Baseline, root: Path) -> list:
    findings: list = []
    for relpath, code_lines in sorted(measured.items()):
        if relpath in baseline.entries:
            continue
        if code_lines > MAX_CODE_LINES:
            findings.append(
                Finding(
                    relpath,
                    0,
                    0,
                    CHECK_OVER_LIMIT,
                    relpath,
                    f"代码部分 {code_lines} 行 > {MAX_CODE_LINES}（ADR-0028 §1 硬门；"
                    f"须按 §2 包化拆分，禁止加进 baseline）",
                )
            )
    for relpath, recorded in sorted(baseline.entries.items()):
        if relpath in measured:
            code_lines = measured[relpath]
            if code_lines > recorded:
                findings.append(
                    Finding(
                        relpath,
                        0,
                        0,
                        CHECK_BASELINE_GROWTH,
                        relpath,
                        f"代码部分 {code_lines} 行 > baseline 记录 {recorded} 行（债务增长，禁止；"
                        f"整改说明：{baseline.notes.get(relpath, '')}）",
                    )
                )
            elif code_lines <= MAX_CODE_LINES:
                findings.append(
                    Finding(
                        relpath,
                        0,
                        0,
                        CHECK_BASELINE_STALE,
                        relpath,
                        f"代码部分已降到 {code_lines} 行 ≤ {MAX_CODE_LINES}，baseline 条目须删除"
                        f"（baseline 只追踪待整改文件）",
                    )
                )
        elif not (root / relpath).exists():
            findings.append(
                Finding(
                    relpath,
                    0,
                    0,
                    CHECK_BASELINE_STALE,
                    relpath,
                    "baseline 条目指向的文件已不存在，条目须删除",
                )
            )
    return findings


# ----------------------------------------------------------------------------------
# 包化重导出契约（ADR-0028 §2/§5）
# ----------------------------------------------------------------------------------


def _bound_names(tree: ast.Module) -> tuple:
    """收集 __init__.py 顶层 import 绑定的名字 + 静态 __all__ + 是否出现 import *。"""
    bound: set = set()
    exported: list = []
    star_import = False
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if alias.name == "*":
                    star_import = True
                else:
                    bound.add(alias.asname or alias.name)
        elif isinstance(statement, ast.Assign):
            for target in statement.targets:
                if not (isinstance(target, ast.Name) and target.id == "__all__"):
                    continue
                if isinstance(statement.value, (ast.List, ast.Tuple)):
                    for element in statement.value.elts:
                        if isinstance(element, ast.Constant) and isinstance(element.value, str):
                            exported.append(element.value)
                        else:
                            return bound, exported, star_import, False
                    return bound, exported, star_import, True
    return bound, exported, star_import, True


def check_package_init(init: Path, root: Path) -> list:
    relpath = relative_path(init, root)
    try:
        text = init.read_text(encoding="utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, OSError) as error:
        return [Finding(relpath, 0, 0, CHECK_PARSE, relpath, f"无法读取：{error}")]
    except SyntaxError as error:
        return [
            Finding(relpath, error.lineno or 0, error.offset or 0, CHECK_PARSE, relpath, f"语法错误：{error.msg}")
        ]

    findings: list = []
    for index, statement in enumerate(tree.body):
        if isinstance(statement, (ast.Import, ast.ImportFrom, ast.Assign)):
            continue
        is_docstring = (
            index == 0
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        )
        if is_docstring:
            continue
        findings.append(
            Finding(
                relpath,
                statement.lineno,
                statement.col_offset + 1,
                CHECK_PACKAGE_LOGIC,
                relpath,
                f"包 __init__.py 只许重导出（ADR-0028 §5 / ADR-0013），"
                f"发现 {type(statement).__name__} 形式的业务逻辑",
            )
        )

    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if alias.name == "*":
                    findings.append(
                        Finding(
                            relpath,
                            statement.lineno,
                            statement.col_offset + 1,
                            CHECK_PACKAGE_STAR,
                            relpath,
                            "禁 `import *`：重导出须逐个显式列出（ADR-0028 §2/§5）",
                        )
                    )

    bound, exported, star_import, static_all = _bound_names(tree)
    if static_all and not star_import:
        for name in exported:
            if name not in bound:
                findings.append(
                    Finding(
                        relpath,
                        0,
                        0,
                        CHECK_PACKAGE_MISSING,
                        name,
                        f"__all__ 里的 {name!r} 没有在 __init__.py 中绑定（公开 API 契约不成立）",
                    )
                )
    return findings


def check_packages(inits: list, baseline: Baseline, root: Path) -> list:
    findings: list = []
    used: set = set()
    for init in inits:
        relpath = relative_path(init, root)
        package_findings = check_package_init(init, root)
        unreadable = [finding for finding in package_findings if finding.check == CHECK_PARSE]
        if package_findings and baseline.is_exempt_package(relpath) and not unreadable:
            used.add(relpath)  # 豁免已登记且违规确实存在：豁免有效（失效由下面的 stale 检查收口）
            continue
        findings.extend(package_findings)
    for relpath, (reason, date) in sorted(baseline.package_exemptions.items()):
        if relpath in used:
            continue
        findings.append(
            Finding(
                relpath,
                0,
                0,
                CHECK_PACKAGE_EXEMPT_STALE,
                relpath,
                f"包化豁免已不再需要（__init__.py 已是纯重导出或文件消失），登记须删除"
                f"（理由 {reason!r}，{date}）",
            )
        )
    return findings


# ----------------------------------------------------------------------------------
# baseline / 命令行
# ----------------------------------------------------------------------------------


def load_baseline(path: Path) -> Baseline:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, OSError) as error:
        raise ConfigError(f"无法读取 baseline：{path}（{error}）") from error
    except json.JSONDecodeError as error:
        raise ConfigError(f"baseline 不是合法 JSON：{path}（{error}）") from error

    if not isinstance(data, dict):
        raise ConfigError(f"baseline 顶层必须是对象：{path}")
    gate = data.get("max_code_lines")
    if gate != MAX_CODE_LINES:
        raise ConfigError(
            f"baseline 的 max_code_lines={gate!r} 与工具硬门 {MAX_CODE_LINES} 不一致："
            f"改 baseline 不能放宽门（ADR-0028 §1）"
        )

    entries: dict = {}
    notes: dict = {}
    for row in data.get("files", []):
        if not isinstance(row, dict):
            raise ConfigError(f"baseline files 条目必须是对象：{row!r}")
        relpath = str(row.get("path", "")).strip()
        count = row.get("code_lines")
        note = str(row.get("note", "")).strip()
        if not relpath or not isinstance(count, int) or count <= MAX_CODE_LINES:
            raise ConfigError(
                f"baseline files 条目非法（需 path + code_lines > {MAX_CODE_LINES}）：{row!r}；"
                f"baseline 只登记现存超限文件"
            )
        if not note:
            raise ConfigError(f"baseline 条目 {relpath} 缺 note 整改说明（baseline 是整改追踪，不是永久豁免）")
        entries[relpath] = count
        notes[relpath] = note

    package_exemptions: dict = {}
    for row in data.get("package_exemptions", []):
        if not isinstance(row, dict):
            raise ConfigError(f"baseline package_exemptions 条目必须是对象：{row!r}")
        relpath = str(row.get("path", "")).strip()
        reason = str(row.get("reason", "")).strip()
        date = str(row.get("date", "")).strip()
        if not relpath or not reason or not date:
            raise ConfigError(f"包化豁免须有 path + reason + date：{row!r}")
        package_exemptions[relpath] = (reason, date)
    return Baseline(entries, notes, package_exemptions)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="abacus-kernel Python 文件代码行上限 lint：ADR-0028 500 代码行门 + 包化重导出契约",
    )
    parser.add_argument("paths", nargs="*", help="待检查文件/目录（默认 python/abk tests tools）")
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="仓库根目录（用于定位默认路径与 baseline）",
    )
    parser.add_argument("--baseline", help=f"整改 baseline 路径（默认 <root>/{BASELINE_RELPATH}）")
    parser.add_argument(
        "--emit-over-limit",
        action="store_true",
        help="只打印超限文件与代码行数（<relpath>\\t<code_lines>），用于重新生成 baseline",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="只输出统计")
    arguments = parser.parse_args(argv)

    root = Path(arguments.root).resolve()
    baseline_path = Path(arguments.baseline).resolve() if arguments.baseline else root / BASELINE_RELPATH
    if not baseline_path.exists():
        print(f"error: 整改 baseline 不存在：{baseline_path}", file=sys.stderr)
        return 2
    try:
        baseline = load_baseline(baseline_path)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    targets = [Path(item) for item in arguments.paths] or [root / name for name in DEFAULT_SCAN_DIRS]
    missing = [str(target) for target in targets if not target.exists()]
    if missing:
        print(f"error: 路径不存在：{', '.join(missing)}", file=sys.stderr)
        return 2

    files = collect_python_files(targets)
    inits = collect_package_inits(targets)
    measured, findings = measure_files(files, root)

    if arguments.emit_over_limit:
        for relpath, code_lines in sorted(measured.items()):
            if code_lines > MAX_CODE_LINES:
                print(f"{relpath}\t{code_lines}")
        return 1 if findings else 0

    findings.extend(check_limits(measured, baseline, root))
    findings.extend(check_packages(inits, baseline, root))

    if not arguments.quiet:
        for finding in findings:
            print(finding.render())

    stale_suffixes = ("baseline-stale", "exemption-stale")
    stale_count = sum(1 for finding in findings if finding.check.endswith(stale_suffixes))
    largest = max(measured.values()) if measured else 0
    print(
        f"lint_python_size: 扫描 {len(files)} 个文件（{len(inits)} 个包 __init__），"
        f"代码行硬门 {MAX_CODE_LINES}，baseline {len(baseline.entries)} 条，"
        f"最大代码行 {largest}，发现 {len(findings)} 个问题"
        f"（其中 {stale_count} 条失效 baseline 条目）。"
    )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
