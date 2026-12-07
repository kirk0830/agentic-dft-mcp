"""命名 lint 的规则常量与词表（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。

RULES §3 硬上限、check 名、"疑似缩写"判据用的普通英文短词表 / C++ 内建类型名 / 关键字集。
纯数据无依赖，供 lint_naming_decls / lint_naming_checks / lint_naming_driver 引用。
"""

from __future__ import annotations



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
#: 补录记录：`per`（wave-3/16a-6a2）—— 已锁定的 `ng_per_k` 需要完整英文词 `per`
#: （"每个 k 点的 G 数"），它不是缩写，故补进本表而非 abbreviations.md。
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
    flux six gap plus trap term sine per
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
