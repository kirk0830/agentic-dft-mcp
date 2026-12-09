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

标识符提取（命令行不传路径时的默认范围：include/ src/ bindings/ server/ tests/
+ tests/server_*.py 五个 Python 文件）：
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
  python3 tools/lint_naming.py                  # 扫默认目标（见上；含 server/ 与 tests/server_*.py）
  python3 tools/lint_naming.py src/foo.cpp      # 扫指定文件/目录
  python3 tools/lint_naming.py --registry R --exemptions E [paths...]

退出码：0 无问题；1 有 violation；2 用法/配置错误。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 按文件路径载入（importlib.util.spec_from_file_location）时 sys.path[0] 不是 tools/，
# 兄弟模块会 ImportError；入口负责这段 plumbing（非业务逻辑，ADR-0028 §5）。
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from lint_naming_checks import (  # noqa: E402
    RE_NOLINT,
    check_decl,
    effective_name,
    is_plain_word,
    parse_nolint_directives,
    pascal_segments,
    snake_segments,
)
from lint_naming_constants import (  # noqa: E402
    ABBR_MAX_SEGMENT_LEN,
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
    CPP_TYPE_TOKENS,
    DEFAULT_SCAN_DIRS,
    KEYWORDS,
    MAX_SEGMENT_LEN,
    MAX_TOTAL_LEN,
    MAX_UNDERSCORES,
    MIN_VARIABLE_LEN,
    NON_FUNC_NAMES,
    NON_TYPE_KEYWORDS,
    PLAIN_SHORT_WORDS,
    SOURCE_SUFFIXES,
)
from lint_naming_decls import (  # noqa: E402
    RE_CALL,
    RE_CALL_EXPRESSION,
    RE_IDENT,
    RE_MACRO,
    RE_NAMESPACE,
    RE_TEMPLATE,
    RE_TYPEDEF,
    RE_TYPE_DEF,
    RE_USING,
    RE_VAR,
    _extract_params,
    _known_type_names,
    _looks_like_constructor_call,
    extract_decls,
    matching_paren,
    split_top_level,
)
from lint_naming_driver import _suppress, iter_sources, lint, main  # noqa: E402
from lint_naming_model import Comment, Decl, Directive, ExemptionRow, Finding  # noqa: E402
from lint_naming_registry import (  # noqa: E402
    RE_TABLE_DELIM,
    _table_cells,
    load_abbreviations,
    load_exemptions,
)
from lint_naming_source import SourceFile, strip_comments_and_literals  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
