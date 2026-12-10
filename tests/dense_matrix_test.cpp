#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "adm/scf/dense_matrix.h"

namespace {

using Complex = std::complex<double>;

//: 对 numpy 参考的判据（任务卡硬门 ~1e-12）。numpy 与 OpenBLAS 都是 IEEE double，差异只来自
//: 内积求和顺序，实测 ≪ 1e-13；1e-12 仍远小于任何实现错误的量级（读错 ld/padding 是 1e6 量级，
//: 漏 conj / 漏乘 alpha·beta 是 O(1)）。
constexpr double GOLDEN_TOL = 1e-12;
//: 解析参考判据（与内核同表达式、只剩一两次乘法舍入的用例）。
constexpr double ANALYTIC_TOL = 1e-15;
//: padding 判据：padding 内容不属矩阵值，任何算法都不得读写它 ⇒ 逐位相等。
constexpr double PADDING_SCALE = 1.0e6;

// --- 热路径零分配的旁证（ADR-0019：serial gemm 无工作区、无分配）-------------------------
std::atomic<std::size_t> allocation_count{0};
std::atomic<std::size_t> deallocation_count{0};
std::atomic<bool> tracking_enabled{false};

} // namespace

void* operator new(std::size_t size) {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        allocation_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* memory = std::malloc(size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        deallocation_count.fetch_add(1, std::memory_order_relaxed);
    }
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    ::operator delete(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    ::operator delete(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    ::operator delete(memory);
}

namespace {

class AllocationProbe {
public:
    AllocationProbe() {
        allocation_count.store(0, std::memory_order_relaxed);
        deallocation_count.store(0, std::memory_order_relaxed);
        tracking_enabled.store(true, std::memory_order_relaxed);
    }
    ~AllocationProbe() {
        tracking_enabled.store(false, std::memory_order_relaxed);
    }
    AllocationProbe(const AllocationProbe&) = delete;
    AllocationProbe& operator=(const AllocationProbe&) = delete;

    std::size_t allocations() const {
        return allocation_count.load(std::memory_order_relaxed);
    }
    std::size_t deallocations() const {
        return deallocation_count.load(std::memory_order_relaxed);
    }
};

// --- golden 数据（tools/gen_dense_matrix_golden.py 生成，%.17g / 复数 re-im 对落盘）--------
// 参考是 numpy 的 `alpha·op(A)·op(B) + beta·C`。A/B/C 落**整个带 padding 的存储缓冲**
// （行主序 `[i*ld + j]`，padding 是有限的 1e6 量级垃圾值），故「把行主序当列主序」「忽略 ld」
// 这两类实现错误都可逐元素观测，且能判「内核有没有动 padding」。
struct Golden {
    adm::Transpose trans_left = adm::Transpose::NONE;
    adm::Transpose trans_right = adm::Transpose::NONE;
    Complex alpha{0.0, 0.0};
    Complex beta{0.0, 0.0};
    std::size_t left_rows = 0;
    std::size_t left_cols = 0;
    std::size_t left_ld = 0;
    std::size_t right_rows = 0;
    std::size_t right_cols = 0;
    std::size_t right_ld = 0;
    std::size_t product_rows = 0;
    std::size_t product_cols = 0;
    std::size_t product_ld = 0;
    std::vector<Complex> left;        // [left_rows · left_ld]
    std::vector<Complex> right;       // [right_rows · right_ld]
    std::vector<Complex> product_in;  // [product_rows · product_ld]
    std::vector<Complex> product_out; // [product_rows · product_ld]
};

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/dense_matrix/" + name + ".txt";
}

bool parse_transpose(const std::string& token, adm::Transpose& transpose) {
    if (token == "N") {
        transpose = adm::Transpose::NONE;
        return true;
    }
    if (token == "T") {
        transpose = adm::Transpose::TRANSPOSE;
        return true;
    }
    if (token == "C") {
        transpose = adm::Transpose::CONJUGATE_TRANSPOSE;
        return true;
    }
    return false;
}

bool load_golden(const std::string& path, Golden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    std::size_t cursor = 0;
    auto read_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    // 先取两个 double 再构造：`Complex(read_double(), read_double())` 的两次调用的**求值顺序
    // 未指定**（实测 GCC 自右向左），会把 `re im` 读成 `im re`。
    auto read_complex = [&read_double]() {
        const double real = read_double();
        const double imaginary = read_double();
        return Complex(real, imaginary);
    };
    auto read_complex_list = [&read_size, &read_complex]() {
        const std::size_t count = read_size();
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_complex();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "trans_a") {
                if (!parse_transpose(read_token(), golden.trans_left)) {
                    return false;
                }
            } else if (key == "trans_b") {
                if (!parse_transpose(read_token(), golden.trans_right)) {
                    return false;
                }
            } else if (key == "alpha") {
                golden.alpha = read_complex();
            } else if (key == "beta") {
                golden.beta = read_complex();
            } else if (key == "a_rows") {
                golden.left_rows = read_size();
            } else if (key == "a_cols") {
                golden.left_cols = read_size();
            } else if (key == "a_ld") {
                golden.left_ld = read_size();
            } else if (key == "b_rows") {
                golden.right_rows = read_size();
            } else if (key == "b_cols") {
                golden.right_cols = read_size();
            } else if (key == "b_ld") {
                golden.right_ld = read_size();
            } else if (key == "c_rows") {
                golden.product_rows = read_size();
            } else if (key == "c_cols") {
                golden.product_cols = read_size();
            } else if (key == "c_ld") {
                golden.product_ld = read_size();
            } else if (key == "a") {
                golden.left = read_complex_list();
            } else if (key == "b") {
                golden.right = read_complex_list();
            } else if (key == "c_in") {
                golden.product_in = read_complex_list();
            } else if (key == "c_out") {
                golden.product_out = read_complex_list();
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.left.size() == golden.left_rows * golden.left_ld &&
           golden.right.size() == golden.right_rows * golden.right_ld &&
           golden.product_in.size() == golden.product_rows * golden.product_ld &&
           golden.product_out.size() == golden.product_in.size();
}

//: 用 golden 的**整个存储缓冲**（含 padding）建一个拥有模式的矩阵：先按 rows×ld 分配，再整块
//: 拷入，故 padding 里的垃圾值也原样到位（内核若读它，结果必然错）。
adm::DenseMatrix make_matrix(std::size_t rows, std::size_t cols, std::size_t ld,
                             const std::vector<Complex>& storage) {
    adm::DenseMatrix matrix(rows, cols, ld);
    for (std::size_t index = 0; index < storage.size(); ++index) {
        matrix.data()[index] = storage[index];
    }
    return matrix;
}

double effective_deviation(const adm::DenseMatrix& product, std::span<const Complex> expected,
                           std::size_t cols) {
    double worst = 0.0;
    for (std::size_t row = 0; row < product.rows(); ++row) {
        for (std::size_t column = 0; column < cols; ++column) {
            const Complex actual = product.data()[row * product.ld() + column];
            const Complex reference = expected[row * cols + column];
            worst = std::max(worst, std::abs(actual - reference));
        }
    }
    return worst;
}

//: padding 必须在 gemm 后**逐位**等于 gemm 前的 C（padding 不属矩阵值）。
double padding_deviation(const adm::DenseMatrix& product, const Golden& golden) {
    double worst = 0.0;
    for (std::size_t row = 0; row < golden.product_rows; ++row) {
        for (std::size_t column = golden.product_cols; column < golden.product_ld; ++column) {
            const Complex actual = product.data()[row * golden.product_ld + column];
            const Complex reference = golden.product_in[row * golden.product_ld + column];
            worst = std::max(worst, std::abs(actual - reference));
        }
    }
    return worst;
}

//: 有效区的参考值（golden 的 c_out 含 padding，故按 stride 取出 rows×cols 块）。
std::vector<Complex> effective_reference(const Golden& golden) {
    std::vector<Complex> expected(golden.product_rows * golden.product_cols);
    for (std::size_t row = 0; row < golden.product_rows; ++row) {
        for (std::size_t column = 0; column < golden.product_cols; ++column) {
            expected[row * golden.product_cols + column] =
                golden.product_out[row * golden.product_ld + column];
        }
    }
    return expected;
}

// --- 对 numpy 参考的逐用例对照（transa/transb 全组合 / alpha·beta / ld padding / 退化内维）--
constexpr const char* GOLDEN_CASES[] = {
    "nn_square_n3",
    "nn_square_n3_padded",
    "nn_rect_tall",
    "nn_rect_wide",
    "tn",
    "nt",
    "cn",
    "nc_accumulate",
    "cc",
    "tt",
    "alpha_only_beta_zero",
    "beta_only_alpha_zero",
    "nstart_like_n8_accumulate",
    "n1_scalar",
    "nn_k1",
    "k_zero",
};

TEST(DenseMatrixGemm, GoldenMatchesNumpy) {
    for (const char* name : GOLDEN_CASES) {
        SCOPED_TRACE(name);
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden))
            << "golden 缺失或格式不符: " << golden_path(name);
        adm::DenseMatrix left =
            make_matrix(golden.left_rows, golden.left_cols, golden.left_ld, golden.left);
        adm::DenseMatrix right =
            make_matrix(golden.right_rows, golden.right_cols, golden.right_ld, golden.right);
        adm::DenseMatrix product = make_matrix(golden.product_rows, golden.product_cols,
                                               golden.product_ld, golden.product_in);

        ASSERT_EQ(adm::gemm(golden.trans_left, golden.trans_right, golden.alpha, left, right,
                            golden.beta, product),
                  adm::GemmStatus::OK);
        EXPECT_LE(effective_deviation(product, effective_reference(golden), golden.product_cols),
                  GOLDEN_TOL)
            << "对 numpy 参考超差";
        EXPECT_EQ(padding_deviation(product, golden), 0.0)
            << "gemm 动了 C 的 padding（padding 不属矩阵值）";
    }
}

// --- 行主序钉：`[i*ld + j]`（非列主序），且 padding 里的垃圾值不参与计算 ---------------------
TEST(DenseMatrixGemm, RowMajorLeadingDimensionIsHonoured) {
    // A（2×2，ld = 3，第 3 列是 1e6 量级的 padding 垃圾）：[[1, 2, ·], [3, 4, ·]]。
    const std::size_t ld_left = 3;
    std::vector<Complex> left_storage(2 * ld_left, Complex(PADDING_SCALE, -PADDING_SCALE));
    left_storage[0] = Complex(1.0, 0.0);
    left_storage[1] = Complex(2.0, 0.0);
    left_storage[ld_left + 0] = Complex(3.0, 0.0);
    left_storage[ld_left + 1] = Complex(4.0, 0.0);
    // B = I（2×2 紧凑）：C = A·I 必须原样等于 A 的有效区。若内核把行主序当列主序（步长用 cols
    // 或按 `[j*ld + i]` 取元），C 会变成 Aᵀ 或读到 padding 垃圾 ⇒ 立刻不等。
    std::vector<Complex> identity_storage{Complex(1.0, 0.0), Complex(0.0, 0.0), Complex(0.0, 0.0),
                                          Complex(1.0, 0.0)};

    adm::DenseMatrix left = make_matrix(2, 2, ld_left, left_storage);
    adm::DenseMatrix right = make_matrix(2, 2, 2, identity_storage);
    adm::DenseMatrix product(2, 2);
    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);
    EXPECT_EQ(product.data()[0], Complex(1.0, 0.0));
    EXPECT_EQ(product.data()[1], Complex(2.0, 0.0));
    EXPECT_EQ(product.data()[1 * 2 + 0], Complex(3.0, 0.0));
    EXPECT_EQ(product.data()[1 * 2 + 1], Complex(4.0, 0.0));

    // 同一 A 的转置由 trans 参数表达（而非布局猜测）：op(A) = Aᵀ ⇒ [[1, 3], [2, 4]]。
    ASSERT_EQ(adm::gemm(adm::Transpose::TRANSPOSE, adm::Transpose::NONE, Complex(1.0, 0.0), left,
                        right, Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);
    EXPECT_EQ(product.data()[0], Complex(1.0, 0.0));
    EXPECT_EQ(product.data()[1], Complex(3.0, 0.0));
    EXPECT_EQ(product.data()[1 * 2 + 0], Complex(2.0, 0.0));
    EXPECT_EQ(product.data()[1 * 2 + 1], Complex(4.0, 0.0));
}

// --- transb = 'C' 是**共轭**转置（RR 的 hcc 收缩用），不是普通转置 ---------------------------
TEST(DenseMatrixGemm, ConjugateTransposeConjugates) {
    // A = [[1+i, 0], [0, 1]]、B = [[1+2i, 0], [0, 1-3i]] ⇒
    //   A·Bᵀ = [[(1+i)(1+2i), 0], [0, 1-3i]]，A·B† = [[(1+i)(1-2i), 0], [0, 1+3i]]。
    std::vector<Complex> left_storage{Complex(1.0, 1.0), Complex(0.0, 0.0), Complex(0.0, 0.0),
                                      Complex(1.0, 0.0)};
    std::vector<Complex> right_storage{Complex(1.0, 2.0), Complex(0.0, 0.0), Complex(0.0, 0.0),
                                       Complex(1.0, -3.0)};
    adm::DenseMatrix left = make_matrix(2, 2, 2, left_storage);
    adm::DenseMatrix right = make_matrix(2, 2, 2, right_storage);
    adm::DenseMatrix product(2, 2);

    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::TRANSPOSE, Complex(1.0, 0.0), left,
                        right, Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);
    const Complex transpose_entry = product.data()[1 * 2 + 1];
    EXPECT_LE(std::abs(transpose_entry - Complex(1.0, -3.0)), ANALYTIC_TOL);

    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::CONJUGATE_TRANSPOSE,
                        Complex(1.0, 0.0), left, right, Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);
    const Complex conjugate_entry = product.data()[1 * 2 + 1];
    EXPECT_LE(std::abs(conjugate_entry - Complex(1.0, 3.0)), ANALYTIC_TOL);
    // 上三角外积元也必须是共轭后的值 (1+i)(1−2i) = 3 − i。
    EXPECT_LE(std::abs(product.data()[0] - Complex(3.0, -1.0)), ANALYTIC_TOL);
    // 两条路径必须**不同**（漏 conj 会让它们相等）。
    EXPECT_GT(std::abs(conjugate_entry - transpose_entry), 1.0);
}

// --- alpha / beta 缩放：alpha = 0 ⇒ C = beta·C（不碰乘积累加）；beta = 0 ⇒ C 旧值不参与 ------
TEST(DenseMatrixGemm, AlphaAndBetaScaleCorrectly) {
    std::vector<Complex> left_storage{Complex(1.0, 0.0), Complex(2.0, 0.0), Complex(3.0, 1.0),
                                      Complex(-1.0, 2.0)};
    std::vector<Complex> right_storage{Complex(0.5, -0.5), Complex(1.0, 1.0), Complex(2.0, 0.0),
                                       Complex(-2.0, 0.5)};
    const std::vector<Complex> product_initial{Complex(1.0, 1.0), Complex(-2.0, 3.0),
                                               Complex(0.5, -0.5), Complex(4.0, 0.0)};
    adm::DenseMatrix left = make_matrix(2, 2, 2, left_storage);
    adm::DenseMatrix right = make_matrix(2, 2, 2, right_storage);

    const Complex beta(2.0, -1.5);
    adm::DenseMatrix zero_alpha_product = make_matrix(2, 2, 2, product_initial);
    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(0.0, 0.0), left, right,
                        beta, zero_alpha_product),
              adm::GemmStatus::OK);
    for (std::size_t index = 0; index < product_initial.size(); ++index) {
        EXPECT_LE(std::abs(zero_alpha_product.data()[index] - beta * product_initial[index]),
                  ANALYTIC_TOL);
    }

    // beta = 0：C 的旧值是 1e6 量级垃圾，结果必须与它无关（= alpha·A·B）。
    std::vector<Complex> garbage(4, Complex(PADDING_SCALE, PADDING_SCALE));
    const Complex alpha(0.5, 0.25);
    adm::DenseMatrix zero_beta_product = make_matrix(2, 2, 2, garbage);
    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, alpha, left, right,
                        Complex(0.0, 0.0), zero_beta_product),
              adm::GemmStatus::OK);
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t column = 0; column < 2; ++column) {
            Complex sum(0.0, 0.0);
            for (std::size_t inner = 0; inner < 2; ++inner) {
                sum += left_storage[row * 2 + inner] * right_storage[inner * 2 + column];
            }
            EXPECT_LE(std::abs(zero_beta_product.data()[row * 2 + column] - alpha * sum),
                      ANALYTIC_TOL);
        }
    }

    // alpha = beta = 0 ⇒ C 全零（不是保留旧值）。
    adm::DenseMatrix zeroed = make_matrix(2, 2, 2, product_initial);
    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(0.0, 0.0), left, right,
                        Complex(0.0, 0.0), zeroed),
              adm::GemmStatus::OK);
    for (std::size_t index = 0; index < product_initial.size(); ++index) {
        EXPECT_EQ(zeroed.data()[index], Complex(0.0, 0.0));
    }
}

// --- 形状守卫：op(A)/op(B)/C 维度不一致、ld 非法 ⇒ 状态码（非异常），且不改写 C ---------------
TEST(DenseMatrixGemm, ShapeGuardsAreReported) {
    const std::vector<Complex> two_by_three(6, Complex(1.0, 0.5));
    const std::vector<Complex> two_by_two(4, Complex(1.0, -1.0));
    const std::vector<Complex> three_by_two(6, Complex(2.0, 0.0));
    const Complex sentinel(7.5, -3.5);

    adm::DenseMatrix left = make_matrix(2, 3, 3, two_by_three); // op(A) = 2×3
    adm::DenseMatrix right = make_matrix(2, 2, 2, two_by_two);  // op(B) = 2×2（内维不符）
    adm::DenseMatrix matched_right = make_matrix(3, 2, 2, three_by_two); // op(B) = 3×2
    adm::DenseMatrix product = make_matrix(2, 2, 2, std::vector<Complex>(4, sentinel));

    // ① 内维不符（op(A) 的列 3 ≠ op(B) 的行 2）。
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), product),
              adm::GemmStatus::BAD_SHAPE);
    // ② C 的形状不是 op(A)·op(B)（行数不符）。
    adm::DenseMatrix three_row_product = make_matrix(3, 2, 2, std::vector<Complex>(6, sentinel));
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left,
                        matched_right, Complex(0.0, 0.0), three_row_product),
              adm::GemmStatus::BAD_SHAPE);
    // ③ C 的列数不符（2×3 而非 2×2）。
    adm::DenseMatrix three_column_product = make_matrix(2, 3, 3, std::vector<Complex>(6, sentinel));
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left,
                        matched_right, Complex(0.0, 0.0), three_column_product),
              adm::GemmStatus::BAD_SHAPE);
    // ④ 非法前导维（ld = 2 < cols = 3）：不是静默按 cols 走，而是报错。
    adm::DenseMatrix bad_ld_left(2, 3, 2);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), bad_ld_left,
                        matched_right, Complex(0.0, 0.0), product),
              adm::GemmStatus::BAD_SHAPE);
    adm::DenseMatrix bad_ld_product(2, 2, 1);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left,
                        matched_right, Complex(0.0, 0.0), bad_ld_product),
              adm::GemmStatus::BAD_SHAPE);
    // ⑤ 转置改变 op 的形状：同一个 A 用 transa = 'T' 后是 3×2，与 op(B) = 3×2 的内维不符。
    EXPECT_EQ(adm::gemm(adm::Transpose::TRANSPOSE, adm::Transpose::NONE, Complex(1.0, 0.0), left,
                        matched_right, Complex(0.0, 0.0), product),
              adm::GemmStatus::BAD_SHAPE);

    // 守卫失败时 product 的内容不被改写（"没算" 与 "算出别的" 必须可区分）。
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_EQ(product.data()[index], sentinel);
    }

    // 对照：同样的操作数在形状正确时是 OK（证明上面的 BAD_SHAPE 不是守卫过严）。
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left,
                        matched_right, Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);
}

// --- 退化维：空积是 no-op；k == 0 时按定义只剩 beta·C --------------------------------------
TEST(DenseMatrixGemm, EmptyInnerDimensionScalesProductOnly) {
    // m == 0：没有任何输出元素，OK 且不调 BLAS。
    adm::DenseMatrix empty_left(0, 3, 3);
    std::vector<Complex> three_by_two(6, Complex(1.0, 0.0));
    adm::DenseMatrix right = make_matrix(3, 2, 2, three_by_two);
    adm::DenseMatrix empty_product(0, 2, 2);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), empty_left,
                        right, Complex(1.0, 0.0), empty_product),
              adm::GemmStatus::OK);

    // k == 0：A 是 2×0、B 是 0×2 ⇒ C = beta·C（内积项按定义为 0）。
    adm::DenseMatrix zero_inner_left(2, 0, 1);
    adm::DenseMatrix zero_inner_right(0, 2, 2);
    const std::vector<Complex> initial{Complex(1.0, 1.0), Complex(-2.0, 3.0), Complex(0.5, -0.5),
                                       Complex(4.0, 0.0)};
    adm::DenseMatrix product = make_matrix(2, 2, 2, initial);
    const Complex beta(3.0, -0.5);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(2.0, 0.0),
                        zero_inner_left, zero_inner_right, beta, product),
              adm::GemmStatus::OK);
    for (std::size_t index = 0; index < initial.size(); ++index) {
        EXPECT_LE(std::abs(product.data()[index] - beta * initial[index]), ANALYTIC_TOL);
    }
}

// --- 分派结构（ADR-0029 裁决 2）：有 BLACS 句柄 ⇒ ScaLAPACK 路径 = step4 未实现（ADR-0027
// --- 禁则 5：明确报错，不静默零桩）；无句柄 ⇒ serial cblas_zgemm 实测 OK ---------------------
TEST(DenseMatrixGemm, DistributedRouteIsReportedNotImplemented) {
    std::vector<Complex> two_by_two(4, Complex(1.0, 0.0));
    adm::DenseMatrix left = make_matrix(2, 2, 2, two_by_two);
    adm::DenseMatrix right = make_matrix(2, 2, 2, two_by_two);
    const Complex sentinel(7.5, -3.5);
    adm::DenseMatrix product = make_matrix(2, 2, 2, std::vector<Complex>(4, sentinel));

    // 基线：无 BLACS ⇒ serial 路径（本卡唯一已实现路径）。
    ASSERT_EQ(left.blacs(), nullptr);
    ASSERT_EQ(right.blacs(), nullptr);
    ASSERT_EQ(product.blacs(), nullptr);
    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_EQ(product.data()[index], Complex(2.0, 0.0)) << "serial 路径的结果不对";
    }

    // 任一操作数带分布句柄 ⇒ 明确 "未实现"，且不改写 C（不假装算成零）。
    adm::BlacsHandle handle;
    adm::DenseMatrix distributed_product = make_matrix(2, 2, 2, std::vector<Complex>(4, sentinel));
    left.attach_blacs(&handle);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), distributed_product),
              adm::GemmStatus::NOT_IMPLEMENTED);
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_EQ(distributed_product.data()[index], sentinel) << "分布式路径写了零桩结果";
    }

    // 句柄挂在 B / C 上同样走分布式分支（分派查全部三个操作数）。
    left.attach_blacs(nullptr);
    right.attach_blacs(&handle);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), distributed_product),
              adm::GemmStatus::NOT_IMPLEMENTED);
    right.attach_blacs(nullptr);
    distributed_product.attach_blacs(&handle);
    EXPECT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), distributed_product),
              adm::GemmStatus::NOT_IMPLEMENTED);
    EXPECT_EQ(distributed_product.blacs(), &handle);
}

// --- 热路径零分配（ADR-0019）：serial gemm 不 new/malloc，无工作区 --------------------------
TEST(DenseMatrixGemm, KernelDoesNotAllocate) {
    std::vector<Complex> eight_by_eight(8 * 8);
    for (std::size_t index = 0; index < eight_by_eight.size(); ++index) {
        eight_by_eight[index] = Complex(0.1 * static_cast<double>(index), -0.05 * index);
    }
    adm::DenseMatrix left = make_matrix(8, 8, 8, eight_by_eight);
    adm::DenseMatrix right = make_matrix(8, 8, 8, eight_by_eight);
    adm::DenseMatrix product = make_matrix(8, 8, 8, eight_by_eight);

    // 预热：OpenBLAS 首次调用会初始化线程池（一次性），不属热路径行为。
    ASSERT_EQ(adm::gemm(adm::Transpose::NONE, adm::Transpose::NONE, Complex(1.0, 0.0), left, right,
                        Complex(0.0, 0.0), product),
              adm::GemmStatus::OK);

    adm::GemmStatus status = adm::GemmStatus::BAD_SHAPE;
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        status = adm::gemm(adm::Transpose::CONJUGATE_TRANSPOSE, adm::Transpose::CONJUGATE_TRANSPOSE,
                           Complex(0.5, 0.25), left, right, Complex(1.0, 0.0), product);
        allocations = probe.allocations();
    }
    EXPECT_EQ(status, adm::GemmStatus::OK);
    EXPECT_EQ(allocations, 0U) << "gemm 在热路径上分配了内存（违 ADR-0019）";
}

// --- 资源语义（T009）：拥有模式 RAII / 引用模式零拷贝 / 访问器 / BLACS 预留位 ---------------
TEST(DenseMatrixResource, OwningModeAllocatesOnceAndExposesLayout) {
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        adm::DenseMatrix measured(4, 5, 7);
        allocations = probe.allocations();
        EXPECT_EQ(measured.rows(), 4U);
        EXPECT_EQ(measured.cols(), 5U);
        EXPECT_EQ(measured.ld(), 7U);
        EXPECT_NE(measured.data(), nullptr);
        // 行主序 `[i*ld + j]`：写进去再按同一公式读回。
        measured.data()[2 * 7 + 3] = Complex(1.5, -2.5);
        EXPECT_EQ(measured.data()[2 * 7 + 3], Complex(1.5, -2.5));
        // 视图（T007）反映同一块存储：shape {rows, cols}、stride {ld, 1}。
        const adm::BufferView<Complex> view = measured.view();
        EXPECT_EQ(view.rank, 2U);
        EXPECT_EQ(view.shape[0], 4U);
        EXPECT_EQ(view.shape[1], 5U);
        EXPECT_EQ(view.stride[0], 7U);
        EXPECT_EQ(view.stride[1], 1U);
        EXPECT_EQ(view.data, measured.data());
        EXPECT_EQ(adm::view_size(view), 20U);
        EXPECT_EQ(adm::view_at(view, 2, 3), Complex(1.5, -2.5));
        // BLACS 字段是 step4 预留：本卡恒空（= serial host）。
        EXPECT_EQ(measured.blacs(), nullptr);
    }
    EXPECT_GT(allocations, 0U) << "拥有模式须在构造期分配 storage";
    // 紧凑构造（缺省 ld = cols）。
    const adm::DenseMatrix compact(3, 3);
    EXPECT_EQ(compact.ld(), 3U);
    // 空矩阵（0 行）：空视图（rank 0），不撞 build_view 的越界判据；data() 为空。
    const adm::DenseMatrix empty(0, 3, 3);
    EXPECT_EQ(empty.view().rank, 0U);
    EXPECT_EQ(adm::view_size(empty.view()), 0U);
    EXPECT_EQ(empty.data(), nullptr);
}

TEST(DenseMatrixResource, BorrowedModeIsZeroCopy) {
    const std::size_t ld = 4;
    std::vector<Complex> external(2 * ld, Complex(0.0, 0.0));
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        adm::DenseMatrix borrowed(2, 3, ld, external);
        allocations = probe.allocations();
        EXPECT_EQ(borrowed.data(), external.data()) << "引用模式必须零拷贝（指向外部存储）";
        EXPECT_EQ(borrowed.rows(), 2U);
        EXPECT_EQ(borrowed.cols(), 3U);
        EXPECT_EQ(borrowed.ld(), ld);
        EXPECT_EQ(borrowed.view().data, external.data());
        // 双向可见：经矩阵写 ⇒ 外部可见；经外部写 ⇒ 矩阵可见。
        borrowed.data()[1 * ld + 2] = Complex(3.0, -4.0);
        EXPECT_EQ(external[1 * ld + 2], Complex(3.0, -4.0));
        external[0] = Complex(-1.0, 2.0);
        EXPECT_EQ(borrowed.data()[0], Complex(-1.0, 2.0));
        EXPECT_EQ(borrowed.blacs(), nullptr);
    }
    EXPECT_EQ(allocations, 0U) << "引用模式不得分配 storage";
}

TEST(DenseMatrixResource, OwnedStorageIsReleasedByDestructor) {
    std::size_t allocations = 0;
    std::size_t deallocations = 0;
    {
        AllocationProbe probe;
        {
            adm::DenseMatrix matrix(6, 6, 6);
            matrix.data()[0] = Complex(1.0, 0.0);
            allocations = probe.allocations();
        }
        deallocations = probe.deallocations();
    }
    EXPECT_EQ(allocations, 1U) << "拥有模式构造应恰好分配一次 storage";
    EXPECT_EQ(deallocations, 1U) << "析构未释放 storage（RAII 泄漏）";
}

TEST(DenseMatrixResource, CopyIsDisabledAndMoveTransfersHandle) {
    static_assert(!std::is_copy_constructible_v<adm::DenseMatrix>,
                  "矩阵资源的隐式深拷贝是隐藏成本，复制须显式");
    static_assert(!std::is_copy_assignable_v<adm::DenseMatrix>);
    static_assert(std::is_move_constructible_v<adm::DenseMatrix>);

    adm::DenseMatrix source(3, 3);
    source.data()[4] = Complex(0.5, -0.5);
    const Complex* storage = source.data();
    adm::DenseMatrix moved = std::move(source);
    EXPECT_EQ(moved.data(), storage) << "移动应转移同一块 storage（非重新分配）";
    EXPECT_EQ(moved.data()[4], Complex(0.5, -0.5));
    EXPECT_EQ(moved.rows(), 3U);
    EXPECT_EQ(moved.cols(), 3U);
}

} // namespace
