#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <new>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/linear_algebra.h"
#include "adm/scf/rayleigh_ritz.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 参考 `adm.scf.rayleigh_ritz` 的判据（任务卡硬门 ~1e-12）。
//: 两条本征路径（Python 的 `S^{-1/2}`+eigh vs 本内核的 LAPACK
//: zhegv）的**本征值**差、Rayleigh 商、正交归一、
//: 相位对齐后的矢量差的量级都是 `cond(scc)·ε_machine·‖hcc‖`：
//: 本用例集的子空间矢量正交归一（`cond(scc) ≈ 1`）、`‖hcc‖ ≲ 3` Hartree，
//: 实测 ≲ 1e-14；1e-12 仍是「紧」的（远小于任何实现错误的量级：漏
//: allreduce 是 O(1)、漏 conj / 用 conj 转置是 O(1)、取错端是整组谱错）。
constexpr double GOLDEN_TOL = 1e-12;
//: 对称差的绝对地板：某些分量接近 0（对称相消），
//: 纯相对判据会被放得没有意义。
constexpr double GOLDEN_FLOOR = 1e-12;
//: 解析用例（空 overlap vs 显式 spsi = psi）判据：
//: 两路只差同一份输入的不同传入方式。
constexpr double ANALYTIC_TOL = 1e-15;

// --- 热路径零分配 / 禁 ng×ng 的旁证（ADR-0019 /
// ADR-0023）------------------------------------ 替换全局 operator new/delete
// 只做计数（分配仍走 malloc/free），
// 并记录**单次分配的最大字节数**：物化一张 ng×ng 复数矩阵至少需要一次
// 16·ng² 字节的分配，故「最大单次分配 < 16·ng²」就是「没有
// ng×ng」的可判据形式。
std::atomic<std::size_t> allocation_count{0};
std::atomic<std::size_t> allocation_largest{0};
std::atomic<bool> tracking_enabled{false};

} // namespace

void* operator new(std::size_t size) {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        allocation_count.fetch_add(1, std::memory_order_relaxed);
        std::size_t observed = allocation_largest.load(std::memory_order_relaxed);
        while (observed < size && !allocation_largest.compare_exchange_weak(
                                      observed, size, std::memory_order_relaxed)) {
        }
    }
    void* memory = std::malloc(size == 0 ? 1 : size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

namespace {

class AllocationProbe {
public:
    AllocationProbe() {
        allocation_count.store(0, std::memory_order_relaxed);
        allocation_largest.store(0, std::memory_order_relaxed);
        tracking_enabled.store(true, std::memory_order_relaxed);
    }
    ~AllocationProbe() {
        tracking_enabled.store(false, std::memory_order_relaxed);
    }
    AllocationProbe(const AllocationProbe&) = delete;
    AllocationProbe& operator=(const AllocationProbe&) = delete;

    std::size_t count() const {
        return allocation_count.load(std::memory_order_relaxed);
    }
    std::size_t largest() const {
        return allocation_largest.load(std::memory_order_relaxed);
    }
};

// --- golden 数据（tools/gen_rayleigh_ritz_golden.py 生成，%.17g / 复数 re-im
// 对落盘）--------- 参考是 Python `adm.scf.rayleigh_ritz`（wave-4/02）。
// 输入（psi/hpsi/spsi）与参考输出全部落盘，
// 因为本征矢的相位跨实现不可比（LAPACK zhegv vs numpy eigh），
// 只能用相位无关判据对照：
//   - evals 逐元素（相位不变）； - vcc/psi_rotated/hpsi_rotated
//   逐带相位对齐后比（非简并谱，相位是唯一自由度）； - vcc† scc vcc =
//   I、psi_rotated† psi_rotated = I（NCPP）、Rayleigh 商 == evals。
// hcc/scc 一并落盘：S-正交归一判据要用 scc，且测试侧用朴素收缩 +
// 归约独立复核这两个矩阵（「物理 == Σ_G conj(psi_i)
// ·applied_j」这条式子的可判据形式）。
struct Golden {
    std::size_t nstart = 0;
    std::size_t ng = 0; // 全局球内平面波数（各 rank 的本地列是它的一个划分）
    std::size_t nband = 0;
    bool with_spsi = false;
    bool with_dense = false;
    std::vector<Complex> psi;          // [nstart·ng] 行主序
    std::vector<Complex> hpsi;         // [nstart·ng]
    std::vector<Complex> spsi;         // [nstart·ng]（with_spsi 时）
    std::vector<Complex> dense_matrix; // [ng²]（with_dense 时，全谱交叉用）
    std::vector<Complex> hcc;          // [nstart²]
    std::vector<Complex> scc;          // [nstart²]
    std::vector<double> evals;         // [nband]
    std::vector<Complex> psi_rotated;  // [nband·ng]
    std::vector<Complex> hpsi_rotated; // [nband·ng]
    std::vector<Complex> vcc;          // [nstart·nband]
};

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/rayleigh_ritz/" + name + ".txt";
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
    auto expect_key = [&read_token](const char* key) {
        const std::string token = read_token();
        EXPECT_EQ(token, key) << "基准文件键序不符（期望 " << key << "，读到 " << token << "）";
    };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_boolean = [&read_token]() { return std::stoi(read_token()) != 0; };
    auto read_double_list = [&read_token](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t idx = 0; idx < count; ++idx) {
            values[idx] = std::strtod(read_token().c_str(), nullptr);
        }
        return values;
    };
    auto read_complex_list = [&read_token](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t idx = 0; idx < count; ++idx) {
            const double real_part = std::strtod(read_token().c_str(), nullptr);
            const double imaginary_part = std::strtod(read_token().c_str(), nullptr);
            values[idx] = Complex(real_part, imaginary_part);
        }
        return values;
    };

    expect_key("version");
    EXPECT_EQ(read_size(), 1u);
    expect_key("case");
    (void)read_token();
    expect_key("reference");
    (void)read_token();
    expect_key("nstart");
    golden.nstart = read_size();
    expect_key("ng");
    golden.ng = read_size();
    expect_key("nband");
    golden.nband = read_size();
    expect_key("has_spsi");
    golden.with_spsi = read_boolean();
    expect_key("has_dense");
    golden.with_dense = read_boolean();
    expect_key("psi");
    golden.psi = read_complex_list(golden.nstart * golden.ng);
    expect_key("hpsi");
    golden.hpsi = read_complex_list(golden.nstart * golden.ng);
    if (golden.with_spsi) {
        expect_key("spsi");
        golden.spsi = read_complex_list(golden.nstart * golden.ng);
    }
    if (golden.with_dense) {
        expect_key("dense_matrix");
        golden.dense_matrix = read_complex_list(golden.ng * golden.ng);
    }
    expect_key("hcc");
    golden.hcc = read_complex_list(golden.nstart * golden.nstart);
    expect_key("scc");
    golden.scc = read_complex_list(golden.nstart * golden.nstart);
    expect_key("evals");
    golden.evals = read_double_list(golden.nband);
    expect_key("psi_rotated");
    golden.psi_rotated = read_complex_list(golden.nband * golden.ng);
    expect_key("hpsi_rotated");
    golden.hpsi_rotated = read_complex_list(golden.nband * golden.ng);
    expect_key("vcc");
    golden.vcc = read_complex_list(golden.nstart * golden.nband);
    return true;
}

// --- 测试侧的 G 列划分（模拟 T003 的「同一 k 球的行切到各
// rank」）------------------------------ 生产里各 rank 持 T003
// 本地系数序（本地棒升序 × iz）的几行；
// 本原语对**具体切法无假设**（只对本地列求和，各 rank 的列只要构成全局
// G 集合的划分即可）。故这里用最简单的固定规则：连续块
// `[offset, offset + count)`，余数给前面的 rank。列数可以不等、也可以为
// 0（`ng < P` 时）——后者正是「零本地列的 rank
// 也照常参与两次归约」这条契约的测试点。
std::size_t local_offset(std::size_t ng, int size, int rank) {
    const std::size_t ranks = static_cast<std::size_t>(size);
    const std::size_t base = ng / ranks;
    const std::size_t extra = ng % ranks;
    const std::size_t index = static_cast<std::size_t>(rank);
    return index * base + std::min(index, extra);
}

std::size_t local_count(std::size_t ng, int size, int rank) {
    const std::size_t ranks = static_cast<std::size_t>(size);
    const std::size_t base = ng / ranks;
    const std::size_t extra = ng % ranks;
    return base + (static_cast<std::size_t>(rank) < extra ? 1 : 0);
}

// --- 一次调用的全部缓冲（caller-prealloc：跨用例/跨迭代复用，RB 内零分配）----------------------
struct Buffers {
    Buffers(std::size_t nstart, std::size_t ng_local, std::size_t nband, bool with_spsi)
        : psi(nstart, ng_local), hpsi(nstart, ng_local),
          spsi(with_spsi ? nstart : 0, with_spsi ? ng_local : 0), psi_rotated(nband, ng_local),
          hpsi_rotated(nband, ng_local), vcc(nstart, nband), hcc(nstart, nstart),
          scc(nstart, nstart), subspace_product(nstart, nstart), evecs_all(nstart, nstart),
          evals(nband), evals_all(nstart), work(adm::diagonalize_work_size(nstart)),
          real_work(adm::diagonalize_real_work_size(nstart)) {}

    adm::DenseMatrix psi;              // (nstart, ng_local) 本地列
    adm::DenseMatrix hpsi;             // (nstart, ng_local)
    adm::DenseMatrix spsi;             // (nstart, ng_local)；0×0 = NCPP
    adm::DenseMatrix psi_rotated;      // (nband, ng_local)
    adm::DenseMatrix hpsi_rotated;     // (nband, ng_local)
    adm::DenseMatrix vcc;              // (nstart, nband)
    adm::DenseMatrix hcc;              // (nstart, nstart)
    adm::DenseMatrix scc;              // (nstart, nstart)
    adm::DenseMatrix subspace_product; // (nstart, nstart)
    adm::DenseMatrix evecs_all;        // (nstart, nstart)
    std::vector<double> evals;         // [nband]
    std::vector<double> evals_all;     // [nstart]
    std::vector<Complex> work;         // diagonalize 复数工作区
    std::vector<double> real_work;     // diagonalize 实值工作区
};

adm::RayleighRitzStatus call(const adm::CommunicationDomain& cd, Buffers& buffers,
                             std::size_t nband) {
    return adm::rayleigh_ritz(cd, buffers.psi, buffers.hpsi, buffers.spsi, nband, buffers.evals,
                              buffers.psi_rotated, buffers.hpsi_rotated, buffers.vcc, buffers.hcc,
                              buffers.scc, buffers.subspace_product, buffers.evals_all,
                              buffers.evecs_all, buffers.work, buffers.real_work);
}

struct Case {
    Golden golden;
    std::size_t offset = 0;
    std::size_t count = 0;
};

bool load_case(const char* name, const adm::CommunicationDomain& cd, Case& test_case) {
    if (!load_golden(golden_path(name), test_case.golden)) {
        return false;
    }
    test_case.offset = local_offset(test_case.golden.ng, cd.size(), cd.rank());
    test_case.count = local_count(test_case.golden.ng, cd.size(), cd.rank());
    return true;
}

//: 本 rank 的局部列拷贝（全局 `[row·stride + offset + column]` → 紧凑
//: `[row·count + column]`）。
void copy_local_columns(const std::vector<Complex>& global, std::size_t rows, std::size_t stride,
                        std::size_t offset, adm::DenseMatrix& target) {
    Complex* element = target.data();
    const std::size_t count = target.cols();
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < count; ++column) {
            element[row * count + column] = global[row * stride + offset + column];
        }
    }
}

std::span<const Complex> const_span(const std::vector<Complex>& values) {
    return std::span<const Complex>(values.data(), values.size());
}

std::vector<Complex> matrix_column(const adm::DenseMatrix& matrix, std::size_t column) {
    std::vector<Complex> values(matrix.rows());
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        values[row] = matrix.data()[row * matrix.ld() + column];
    }
    return values;
}

std::vector<Complex> matrix_row(const adm::DenseMatrix& matrix, std::size_t row) {
    std::vector<Complex> values(matrix.cols());
    for (std::size_t column = 0; column < matrix.cols(); ++column) {
        values[column] = matrix.data()[row * matrix.ld() + column];
    }
    return values;
}

// 逐带相位对齐：本征矢的相位是实现自由度（LAPACK 与 numpy 各选各的），
// 故先估计 `alignment = Σ conj(golden_j)·computed_j / |·|`，再比
// `computed_j·conj(alignment)` 与 `golden_j`。
// 非简并谱下这是唯一自由度（基准生成时已断言相邻本征值间隙 > 1e-3，
// 见生成脚本）。
Complex estimate_phase(std::span<const Complex> computed, std::span<const Complex> expected) {
    Complex overlap(0.0, 0.0);
    for (std::size_t idx = 0; idx < computed.size(); ++idx) {
        overlap += std::conj(expected[idx]) * computed[idx];
    }
    const double magnitude = std::abs(overlap);
    return magnitude > 0.0 ? overlap / magnitude : Complex(1.0, 0.0);
}

// 相位对齐后的「相对量级」判据（同 hpsi_test 的 tolerance_ratio）：返回
// `max |computed·conj(alignment) − expected| / (tol·|expected| + floor)`，≤ 1
// 视为通过。
double aligned_ratio(std::span<const Complex> computed, std::span<const Complex> expected,
                     Complex alignment, double tolerance, double floor, double& largest) {
    double worst = 0.0;
    const Complex scale = std::conj(alignment);
    for (std::size_t idx = 0; idx < computed.size(); ++idx) {
        const double difference = std::abs(computed[idx] * scale - expected[idx]);
        largest = std::max(largest, difference);
        worst = std::max(worst, difference / (tolerance * std::abs(expected[idx]) + floor));
    }
    return worst;
}

// 本地部分收缩：
// `out[a·b_count + b] = Σ_column conj(left[a,column])·right[b,column]`（本地列，
// 未归约）。这是 hcc/scc 的**物理定义**（测试侧的独立 oracle，
// 不经过内核的 gemm）。
std::vector<Complex> naive_contraction(std::span<const Complex> left, std::size_t left_rows,
                                       std::span<const Complex> right, std::size_t right_rows,
                                       std::size_t columns) {
    std::vector<Complex> values(left_rows * right_rows, Complex(0.0, 0.0));
    for (std::size_t row = 0; row < left_rows; ++row) {
        for (std::size_t other = 0; other < right_rows; ++other) {
            Complex total(0.0, 0.0);
            for (std::size_t column = 0; column < columns; ++column) {
                total += std::conj(left[row * columns + column]) * right[other * columns + column];
            }
            values[row * right_rows + other] = total;
        }
    }
    return values;
}

//: 跨 rank 求和（测试侧的判据要全局量：Rayleigh 商、正交归一 Gram、
//: 朴素收缩）。
void sum_over_ranks(const adm::CommunicationDomain& cd, const std::vector<Complex>& local,
                    std::vector<Complex>& global) {
    global.assign(local.size(), Complex(0.0, 0.0));
    adm::allreduce(cd, local.data(), global.data(), local.size());
}

void sum_over_ranks(const adm::CommunicationDomain& cd, const std::vector<double>& local,
                    std::vector<double>& global) {
    global.assign(local.size(), 0.0);
    adm::allreduce(cd, local.data(), global.data(), local.size());
}

constexpr const char* CASES[] = {"ncpp_subspace", "ncpp_restart",          "ncpp_single_band",
                                 "ncpp_tiny",     "ncpp_full_span",        "ncpp_large",
                                 "spsi_scaled",   "applied_not_hermitian", "ncpp_nonorthogonal"};

//: `applied_not_hermitian` 的 hpsi 不是某个厄米算符的作用 ⇒
//: `diag(psi_rotated† hpsi_rotated)` 不等于 ε（那不是 bug，
//: 是那份输入的物理事实），故 Rayleigh 商判据只在本表上跑。
constexpr const char* RAYLEIGH_CASES[] = {"ncpp_subspace", "ncpp_restart",      "ncpp_single_band",
                                          "ncpp_tiny",     "ncpp_full_span",    "ncpp_large",
                                          "spsi_scaled",   "ncpp_nonorthogonal"};

// --- 硬门 1：evals + 相位鲁棒矢量 == Python `rayleigh_ritz` -----------------------------
TEST(RayleighRitzTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const Golden& golden = test_case.golden;
        Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
        if (golden.with_spsi) {
            copy_local_columns(golden.spsi, golden.nstart, golden.ng, test_case.offset,
                               buffers.spsi);
        }

        ASSERT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::OK) << name;

        // evals：升序 Hartree，相位不变 ⇒ 逐元素直接比。
        double largest_value = 0.0;
        double worst_value = 0.0;
        for (std::size_t band = 0; band < golden.nband; ++band) {
            const double difference = std::abs(buffers.evals[band] - golden.evals[band]);
            largest_value = std::max(largest_value, difference);
            worst_value =
                std::max(worst_value,
                         difference / (GOLDEN_TOL * std::abs(golden.evals[band]) + GOLDEN_FLOOR));
        }
        EXPECT_LE(worst_value, 1.0) << name << " evals 最大绝对差 " << largest_value;

        // 矢量：逐带相位对齐。vcc 是 replicated 的（nstart 行，各 rank 相同），
        // 故相位从这里估计； psi_rotated/hpsi_rotated 的行是**本地列**切片，
        // 用同一个相位因子对齐。
        double largest_vector = 0.0;
        double worst_vector = 0.0;
        for (std::size_t band = 0; band < golden.nband; ++band) {
            const std::vector<Complex> computed_column = matrix_column(buffers.vcc, band);
            std::vector<Complex> expected_column(golden.nstart);
            for (std::size_t row = 0; row < golden.nstart; ++row) {
                expected_column[row] = golden.vcc[row * golden.nband + band];
            }
            const Complex alignment =
                estimate_phase(const_span(computed_column), const_span(expected_column));
            worst_vector =
                std::max(worst_vector,
                         aligned_ratio(const_span(computed_column), const_span(expected_column),
                                       alignment, GOLDEN_TOL, GOLDEN_FLOOR, largest_vector));

            for (std::size_t component = 0; component < 2; ++component) {
                const adm::DenseMatrix& computed =
                    component == 0 ? buffers.psi_rotated : buffers.hpsi_rotated;
                const std::vector<Complex>& reference =
                    component == 0 ? golden.psi_rotated : golden.hpsi_rotated;
                const std::vector<Complex> computed_row = matrix_row(computed, band);
                std::vector<Complex> expected_row(test_case.count);
                for (std::size_t column = 0; column < test_case.count; ++column) {
                    expected_row[column] = reference[band * golden.ng + test_case.offset + column];
                }
                worst_vector =
                    std::max(worst_vector,
                             aligned_ratio(const_span(computed_row), const_span(expected_row),
                                           alignment, GOLDEN_TOL, GOLDEN_FLOOR, largest_vector));
            }
        }
        EXPECT_LE(worst_vector, 1.0) << name << " 相位对齐后矢量最大绝对差 " << largest_vector;
        std::printf("rayleigh_ritz_test: %-16s P=%d rank=%d  本地列 %zu/%zu  evals 最大差 %.3e  "
                    "相位对齐矢量最大差 %.3e\n",
                    name, cd.size(), cd.rank(), test_case.count, golden.ng, largest_value,
                    largest_vector);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有基准文件（tools/gen_rayleigh_ritz_golden.py 未运行？）";
    }
}

// --- 硬门 2：Rayleigh 商 diag(psi_rotated† hpsi_rotated) == evals（全局 G
// 求和）--------------- 这条判据同时钉住「旋转用 vccᵀ（非
// conj）」与「psi_rotated/hpsi_rotated 是同一旋转」：若旋转用了共轭转置，
// `Σ_G conj(psi_rot)[k,G]·hpsi_rot[k,G]` 不再等于 ε_k。
TEST(RayleighRitzTest, RayleighQuotientMatchesEvals) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : RAYLEIGH_CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const Golden& golden = test_case.golden;
        Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
        if (golden.with_spsi) {
            copy_local_columns(golden.spsi, golden.nstart, golden.ng, test_case.offset,
                               buffers.spsi);
        }
        ASSERT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::OK) << name;

        std::vector<Complex> local_product(golden.nband, Complex(0.0, 0.0));
        for (std::size_t band = 0; band < golden.nband; ++band) {
            Complex total(0.0, 0.0);
            for (std::size_t column = 0; column < test_case.count; ++column) {
                total += std::conj(buffers.psi_rotated.data()[band * test_case.count + column]) *
                         buffers.hpsi_rotated.data()[band * test_case.count + column];
            }
            local_product[band] = total;
        }
        std::vector<Complex> global_product;
        sum_over_ranks(cd, local_product, global_product);
        for (std::size_t band = 0; band < golden.nband; ++band) {
            const double difference =
                std::abs(global_product[band] - Complex(buffers.evals[band], 0.0));
            const double allowance = GOLDEN_TOL * std::abs(buffers.evals[band]) + GOLDEN_FLOOR;
            EXPECT_LE(difference, allowance)
                << name << " band " << band << " Rayleigh 商 " << global_product[band].real()
                << " != evals " << buffers.evals[band] << "（差 " << difference << "，虚部 "
                << global_product[band].imag() << "）";
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有基准文件";
    }
}

// --- 硬门 3：正交归一。NCPP：psi_rotated† psi_rotated = I（旋转是幺正的）；
// 通用：vcc† scc vcc = I（scc 取基准值，vcc 是 replicated 的，
// 故无需通信）--------------
TEST(RayleighRitzTest, RotatedSubspaceIsOrthonormal) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const Golden& golden = test_case.golden;
        Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
        if (golden.with_spsi) {
            copy_local_columns(golden.spsi, golden.nstart, golden.ng, test_case.offset,
                               buffers.spsi);
        }
        ASSERT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::OK) << name;

        // vcc† scc vcc = I（广义本征的 LAPACK 契约；NCPP 下 scc 是 ψ†ψ）。
        for (std::size_t first = 0; first < golden.nband; ++first) {
            for (std::size_t second = 0; second < golden.nband; ++second) {
                Complex total(0.0, 0.0);
                for (std::size_t left = 0; left < golden.nstart; ++left) {
                    for (std::size_t right = 0; right < golden.nstart; ++right) {
                        total += std::conj(buffers.vcc.data()[left * golden.nband + first]) *
                                 golden.scc[left * golden.nstart + right] *
                                 buffers.vcc.data()[right * golden.nband + second];
                    }
                }
                const double expected = first == second ? 1.0 : 0.0;
                EXPECT_NEAR(std::abs(total - Complex(expected, 0.0)), ANALYTIC_TOL, ANALYTIC_TOL)
                    << name << " vcc†sccvcc[" << first << "," << second << "] = " << total;
            }
        }

        if (golden.with_spsi) {
            continue; // S ≠ I 时旋转只保持 S-正交归一，不保持欧氏正交归一。
        }
        std::vector<Complex> local_overlap(golden.nband * golden.nband, Complex(0.0, 0.0));
        for (std::size_t row = 0; row < golden.nband; ++row) {
            for (std::size_t other = 0; other < golden.nband; ++other) {
                Complex total(0.0, 0.0);
                for (std::size_t column = 0; column < test_case.count; ++column) {
                    total += std::conj(buffers.psi_rotated.data()[row * test_case.count + column]) *
                             buffers.psi_rotated.data()[other * test_case.count + column];
                }
                local_overlap[row * golden.nband + other] = total;
            }
        }
        std::vector<Complex> global_overlap;
        sum_over_ranks(cd, local_overlap, global_overlap);
        for (std::size_t row = 0; row < golden.nband; ++row) {
            for (std::size_t other = 0; other < golden.nband; ++other) {
                const double expected = row == other ? 1.0 : 0.0;
                EXPECT_NEAR(
                    std::abs(global_overlap[row * golden.nband + other] - Complex(expected, 0.0)),
                    GOLDEN_TOL, GOLDEN_TOL)
                    << name << " psi_rotated†psi_rotated[" << row << "," << other
                    << "] = " << global_overlap[row * golden.nband + other];
            }
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有基准文件";
    }
}

// --- 硬门 4：hcc/scc == 朴素收缩 Σ_G conj(psi_i)·applied_j（全全局 ng），且 evals
// 跨 rank 一致 --
// ① 朴素收缩（测试侧 oracle：三重循环，不经过内核的
// gemm）在**本地列**上求和后归约，必须等于
//    基准的 hcc/scc ——
//    这把「物理定义」本身钉在基准上（内核的实现由硬门 1
//    的谱间接钉住）。
// ② P > 1 时**本地部分和 ≠ 全局值**：这就是「缺
// allreduce」的可观测性来源（3/10 KB becp 的
//    指纹：P=2 错、P=1 对）。若这条断言在 P>1 上失败，
//    说明本用例在该分布下抓不到缺归约的实现错误。
// ③ evals 是 replicated 的：各 rank 的求和 / P 必须等于本 rank 的 evals。
TEST(RayleighRitzTest, SubspaceMatrixAndEvalsAcrossRanks) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const Golden& golden = test_case.golden;
        Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
        if (golden.with_spsi) {
            copy_local_columns(golden.spsi, golden.nstart, golden.ng, test_case.offset,
                               buffers.spsi);
        }
        ASSERT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::OK) << name;

        std::vector<Complex> local_psi(buffers.psi.data(),
                                       buffers.psi.data() + golden.nstart * test_case.count);
        std::vector<Complex> local_hpsi(buffers.hpsi.data(),
                                        buffers.hpsi.data() + golden.nstart * test_case.count);
        // NCPP 下 scc 的右操作数就是 psi 本身（spsi ≡ psi，不复制）。
        std::vector<Complex> local_overlap;
        if (golden.with_spsi) {
            local_overlap.assign(buffers.spsi.data(),
                                 buffers.spsi.data() + golden.nstart * test_case.count);
        } else {
            local_overlap = local_psi;
        }

        for (std::size_t component = 0; component < 2; ++component) {
            const std::vector<Complex>& applied = component == 0 ? local_hpsi : local_overlap;
            const std::vector<Complex> local_entries =
                naive_contraction(const_span(local_psi), golden.nstart, const_span(applied),
                                  golden.nstart, test_case.count);
            std::vector<Complex> global_entries;
            sum_over_ranks(cd, local_entries, global_entries);
            // 厄米对称化 0.5·(x + x†)
            // 后与基准比（基准落的就是对称化后的矩阵）。
            const std::vector<Complex>& reference = component == 0 ? golden.hcc : golden.scc;
            double largest_entry = 0.0;
            double worst_entry = 0.0;
            for (std::size_t row = 0; row < golden.nstart; ++row) {
                for (std::size_t column = 0; column < golden.nstart; ++column) {
                    const Complex entry = global_entries[row * golden.nstart + column];
                    const Complex mirrored = global_entries[column * golden.nstart + row];
                    const Complex symmetrized = (entry + std::conj(mirrored)) / 2.0;
                    const double difference =
                        std::abs(symmetrized - reference[row * golden.nstart + column]);
                    largest_entry = std::max(largest_entry, difference);
                    worst_entry = std::max(
                        worst_entry,
                        difference /
                            (GOLDEN_TOL * std::abs(reference[row * golden.nstart + column]) +
                             GOLDEN_FLOOR));
                }
            }
            EXPECT_LE(worst_entry, 1.0) << name << (component == 0 ? " hcc" : " scc")
                                        << " 朴素收缩最大绝对差 " << largest_entry;

            // ② P > 1
            // 时本地部分和必须与全局值显著不同（否则本用例抓不到「漏归
            // 约」）。
            if (cd.size() > 1 && !local_entries.empty()) {
                double largest_local = 0.0;
                for (std::size_t idx = 0; idx < local_entries.size(); ++idx) {
                    largest_local =
                        std::max(largest_local, std::abs(local_entries[idx] - global_entries[idx]));
                }
                EXPECT_GT(largest_local, 1e-6)
                    << name << (component == 0 ? " hcc" : " scc")
                    << "：本地部分和与全局值几乎相同，本例在该分布下抓不到缺 allreduce";
            }
        }

        // ③ evals replicated：各 rank 求和取平均后必须等于本 rank 的 evals。
        std::vector<double> global_evals;
        sum_over_ranks(cd, buffers.evals, global_evals);
        for (std::size_t band = 0; band < golden.nband; ++band) {
            const double average = global_evals[band] / static_cast<double>(cd.size());
            EXPECT_NEAR(average, buffers.evals[band],
                        GOLDEN_TOL * std::abs(buffers.evals[band]) + GOLDEN_FLOOR)
                << name << " band " << band << " 跨 rank evals 不一致";
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有基准文件";
    }
}

// --- 硬门 5：小 ng 稠密全谱交叉（子空间张满整个球时 evals == 全谱最低
// nband）------------------- 用例 `ncpp_full_span` 有 nstart == ng：`hcc = psi†Hpsi` 与 H
// 酉相似 ⇒ 谱相同。测试侧用 3/11 的 `diagonalize`（S = I
// 的标准问题）独立算全谱，最低 nband 必须逐 ε 等于 RR 的输出，且
// psi_rotated 的行（= H 在 G 表象的本征矢）与全谱本征矢逐带相位对齐。
TEST(RayleighRitzTest, FullSpectrumCrossCheck) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_full_span", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_full_span 基准";
    }
    const Golden& golden = test_case.golden;
    ASSERT_TRUE(golden.with_dense);
    ASSERT_EQ(golden.nstart, golden.ng);
    Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
    copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
    copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
    ASSERT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::OK);

    std::vector<double> full_evals(golden.ng);
    std::vector<Complex> full_evecs(golden.ng * golden.ng);
    std::vector<Complex> full_work(adm::diagonalize_work_size(golden.ng));
    std::vector<double> full_real_work(adm::diagonalize_real_work_size(golden.ng));
    ASSERT_EQ(adm::diagonalize(const_span(golden.dense_matrix), std::span<const Complex>{},
                               std::span<double>(full_evals), std::span<Complex>(full_evecs),
                               std::span<Complex>(full_work), std::span<double>(full_real_work)),
              adm::DiagonalizeStatus::OK);

    for (std::size_t band = 0; band < golden.nband; ++band) {
        EXPECT_NEAR(buffers.evals[band], full_evals[band],
                    GOLDEN_TOL * std::abs(full_evals[band]) + GOLDEN_FLOOR)
            << "RR 的 ε_" << band << " 与稠密全谱最低 nband 不符（取错端？）";
    }

    // 本征矢：psi_rotated 的第 band 行（本地列）vs 全谱第 band 列，
    // 逐带相位对齐。
    double largest = 0.0;
    double worst = 0.0;
    for (std::size_t band = 0; band < golden.nband; ++band) {
        const std::vector<Complex> computed_row = matrix_row(buffers.psi_rotated, band);
        std::vector<Complex> expected_row(test_case.count);
        for (std::size_t column = 0; column < test_case.count; ++column) {
            expected_row[column] = full_evecs[(test_case.offset + column) * golden.ng + band];
        }
        const Complex alignment =
            estimate_phase(const_span(computed_row), const_span(expected_row));
        worst = std::max(worst, aligned_ratio(const_span(computed_row), const_span(expected_row),
                                              alignment, GOLDEN_TOL, GOLDEN_FLOOR, largest));
    }
    EXPECT_LE(worst, 1.0) << "psi_rotated 与稠密全谱本征矢（相位对齐后）最大绝对差 " << largest;
}

// --- 厄米对称化钉：ψ†Hψ 在 O(1) 尺度上非厄米时，内核仍给出 0.5·(x +
// x†) 的本征问题 ------------ 为什么需要这条用例：真实输入下
// ψ†Hψ只在舍入内非厄米（~1e-16），此时「漏对称化」在 1e-12
// 判据上不可观测（LAPACK 只读上三角，
// 丢掉的半个矩阵与留下的只差舍入）。
// 故基准专门构造一份**非厄米作用** 的 hpsi（ψ†Hψ 的非厄米部分 O(1)）：
// 内核若把矩阵原样交给 LAPACK，谱/本征矢会错 O(1)。
TEST(RayleighRitzTest, SymmetrizesSubspaceMatrices) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("applied_not_hermitian", cd, test_case)) {
        GTEST_SKIP() << "缺少 applied_not_hermitian 基准";
    }
    const Golden& golden = test_case.golden;
    Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
    copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
    copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);

    // ① 用例非空性：原始收缩 ψ†Hψ
    // 必须显著非厄米（否则此用例抓不到「漏对称化」）。
    const std::vector<Complex> local_psi(buffers.psi.data(),
                                         buffers.psi.data() + golden.nstart * test_case.count);
    const std::vector<Complex> local_hpsi(buffers.hpsi.data(),
                                          buffers.hpsi.data() + golden.nstart * test_case.count);
    const std::vector<Complex> local_entries =
        naive_contraction(const_span(local_psi), golden.nstart, const_span(local_hpsi),
                          golden.nstart, test_case.count);
    std::vector<Complex> unsymmetrized_entries;
    sum_over_ranks(cd, local_entries, unsymmetrized_entries);
    double unsymmetrized_asymmetry = 0.0;
    for (std::size_t row = 0; row < golden.nstart; ++row) {
        for (std::size_t column = 0; column < golden.nstart; ++column) {
            const Complex upper = unsymmetrized_entries[row * golden.nstart + column];
            const Complex lower = std::conj(unsymmetrized_entries[column * golden.nstart + row]);
            unsymmetrized_asymmetry = std::max(unsymmetrized_asymmetry, std::abs(upper - lower));
        }
    }
    EXPECT_GT(unsymmetrized_asymmetry, 0.1) << "用例的 ψ†Hψ 接近厄米，抓不到「漏对称化」";

    ASSERT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::OK);

    // ② 内核产出的 hcc 必须严格厄米（对称化的直接证据），且等于
    // 0.5·(raw + raw†)。
    double kernel_asymmetry = 0.0;
    double largest_entry = 0.0;
    for (std::size_t row = 0; row < golden.nstart; ++row) {
        for (std::size_t column = 0; column < golden.nstart; ++column) {
            const Complex produced = buffers.hcc.data()[row * golden.nstart + column];
            const Complex mirrored = std::conj(buffers.hcc.data()[column * golden.nstart + row]);
            kernel_asymmetry = std::max(kernel_asymmetry, std::abs(produced - mirrored));
            const Complex symmetrized =
                (unsymmetrized_entries[row * golden.nstart + column] +
                 std::conj(unsymmetrized_entries[column * golden.nstart + row])) /
                2.0;
            largest_entry = std::max(largest_entry, std::abs(produced - symmetrized));
        }
    }
    EXPECT_LE(kernel_asymmetry, GOLDEN_TOL) << "内核的 hcc 非厄米（漏 0.5·(x + x†)）";
    EXPECT_LE(largest_entry, GOLDEN_TOL)
        << "内核的 hcc 不等于 0.5·(ψ†Hψ + (ψ†Hψ)†)，最大差 " << largest_entry;

    // ③ 谱与矢量仍对 Python 基准（基准的 hcc 就是对称化后的矩阵）。
    double largest_vector = 0.0;
    for (std::size_t band = 0; band < golden.nband; ++band) {
        EXPECT_LE(std::abs(buffers.evals[band] - golden.evals[band]),
                  GOLDEN_TOL * std::abs(golden.evals[band]) + GOLDEN_FLOOR)
            << "band " << band;
        const std::vector<Complex> computed_column = matrix_column(buffers.vcc, band);
        std::vector<Complex> expected_column(golden.nstart);
        for (std::size_t row = 0; row < golden.nstart; ++row) {
            expected_column[row] = golden.vcc[row * golden.nband + band];
        }
        const Complex alignment =
            estimate_phase(const_span(computed_column), const_span(expected_column));
        EXPECT_LE(aligned_ratio(const_span(computed_column), const_span(expected_column), alignment,
                                GOLDEN_TOL, GOLDEN_FLOOR, largest_vector),
                  1.0)
            << "band " << band << " 相位对齐后矢量最大差 " << largest_vector;
    }
}

// --- 守卫：非法 nband / 形状不符 ⇒ 状态码，且输出**不被改写**（不写零桩）----------------------
TEST(RayleighRitzTest, RejectsIllegalRequest) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_subspace", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_subspace 基准";
    }
    const Golden& golden = test_case.golden;

    for (std::size_t requested : {std::size_t{0}, golden.nstart + 1}) {
        Buffers buffers(golden.nstart, test_case.count, golden.nband, false);
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
        const Complex sentinel(3.5, -2.25);
        std::fill(buffers.psi_rotated.data(),
                  buffers.psi_rotated.data() + golden.nband * test_case.count, sentinel);
        EXPECT_EQ(adm::rayleigh_ritz(cd, buffers.psi, buffers.hpsi, buffers.spsi, requested,
                                     buffers.evals, buffers.psi_rotated, buffers.hpsi_rotated,
                                     buffers.vcc, buffers.hcc, buffers.scc,
                                     buffers.subspace_product, buffers.evals_all, buffers.evecs_all,
                                     buffers.work, buffers.real_work),
                  adm::RayleighRitzStatus::BAD_SHAPE)
            << "nband = " << requested;
        for (std::size_t idx = 0; idx < golden.nband * test_case.count; ++idx) {
            ASSERT_EQ(buffers.psi_rotated.data()[idx], sentinel)
                << "非法 nband 被拒后输出被改写（不得写零桩）";
        }
    }

    // 形状不符：hpsi 少一行、vcc 宽一列、evals 短一个、spsi 列数不符 ——
    // 全部 BAD_SHAPE。
    {
        Buffers buffers(golden.nstart, test_case.count, golden.nband, true);
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.spsi);
        adm::DenseMatrix broken_hpsi(golden.nstart + 1, test_case.count);
        EXPECT_EQ(adm::rayleigh_ritz(cd, buffers.psi, broken_hpsi, buffers.spsi, golden.nband,
                                     buffers.evals, buffers.psi_rotated, buffers.hpsi_rotated,
                                     buffers.vcc, buffers.hcc, buffers.scc,
                                     buffers.subspace_product, buffers.evals_all, buffers.evecs_all,
                                     buffers.work, buffers.real_work),
                  adm::RayleighRitzStatus::BAD_SHAPE)
            << "hpsi 形状不符";

        adm::DenseMatrix broken_vcc(golden.nstart, golden.nband + 1);
        EXPECT_EQ(adm::rayleigh_ritz(cd, buffers.psi, buffers.hpsi, buffers.spsi, golden.nband,
                                     buffers.evals, buffers.psi_rotated, buffers.hpsi_rotated,
                                     broken_vcc, buffers.hcc, buffers.scc, buffers.subspace_product,
                                     buffers.evals_all, buffers.evecs_all, buffers.work,
                                     buffers.real_work),
                  adm::RayleighRitzStatus::BAD_SHAPE)
            << "vcc 形状不符";

        EXPECT_EQ(adm::rayleigh_ritz(cd, buffers.psi, buffers.hpsi, buffers.spsi, golden.nband,
                                     std::span<double>(buffers.evals).first(golden.nband - 1),
                                     buffers.psi_rotated, buffers.hpsi_rotated, buffers.vcc,
                                     buffers.hcc, buffers.scc, buffers.subspace_product,
                                     buffers.evals_all, buffers.evecs_all, buffers.work,
                                     buffers.real_work),
                  adm::RayleighRitzStatus::BAD_SHAPE)
            << "evals 长度不符";

        adm::DenseMatrix broken_spsi(golden.nstart, test_case.count + 1);
        EXPECT_EQ(adm::rayleigh_ritz(cd, buffers.psi, buffers.hpsi, broken_spsi, golden.nband,
                                     buffers.evals, buffers.psi_rotated, buffers.hpsi_rotated,
                                     buffers.vcc, buffers.hcc, buffers.scc,
                                     buffers.subspace_product, buffers.evals_all, buffers.evecs_all,
                                     buffers.work, buffers.real_work),
                  adm::RayleighRitzStatus::BAD_SHAPE)
            << "spsi 形状不符";
    }
}

// --- 护栏：scc
// 非正定必须如实报错（不静默给另一组谱）----------------------------------------
// -- `spsi = 0` ⇒ `scc = 0`（半正定但奇异）⇒ LAPACK zhegv 的 Cholesky
// 在第一个主元就失败。
TEST(RayleighRitzTest, PropagatesNotPositiveDefinite) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_subspace", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_subspace 基准";
    }
    const Golden& golden = test_case.golden;
    Buffers buffers(golden.nstart, test_case.count, golden.nband, true);
    copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
    copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
    std::fill(buffers.spsi.data(), buffers.spsi.data() + golden.nstart * test_case.count,
              Complex(0.0, 0.0));
    EXPECT_EQ(call(cd, buffers, golden.nband), adm::RayleighRitzStatus::NOT_POSITIVE_DEFINITE);
}

// --- 接口钉：空 spsi（NCPP S=I）与显式 spsi = psi 必须逐位一致 -------------------
TEST(RayleighRitzTest, NcppDefaultEqualsExplicitOverlap) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_subspace", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_subspace 基准";
    }
    const Golden& golden = test_case.golden;
    Buffers implicit(golden.nstart, test_case.count, golden.nband, false);
    Buffers explicit_overlap(golden.nstart, test_case.count, golden.nband, true);
    for (Buffers* buffers : {&implicit, &explicit_overlap}) {
        copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers->psi);
        copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers->hpsi);
    }
    copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset,
                       explicit_overlap.spsi);
    ASSERT_EQ(call(cd, implicit, golden.nband), adm::RayleighRitzStatus::OK);
    ASSERT_EQ(call(cd, explicit_overlap, golden.nband), adm::RayleighRitzStatus::OK);
    for (std::size_t band = 0; band < golden.nband; ++band) {
        EXPECT_NEAR(implicit.evals[band], explicit_overlap.evals[band], ANALYTIC_TOL);
    }
    for (std::size_t idx = 0; idx < golden.nstart * golden.nband; ++idx) {
        EXPECT_NEAR(std::abs(implicit.vcc.data()[idx] - explicit_overlap.vcc.data()[idx]),
                    ANALYTIC_TOL, ANALYTIC_TOL)
            << "vcc[" << idx
            << "] 在 S=I 的两种写法下不同（本征矢相位可不同，但同一次 LAPACK "
               "调用应逐位相同）";
    }
}

// --- 热路径零分配 + 禁 ng×ng（ADR-0019 /
// ADR-0023）-------------------------------------------- 只在 P=1 上断言「零分配」：MPI
// 库内部缓冲不属本内核的分配（P>1 时 MPI_Allreduce 可能自行分配，那与 RR
// 无关）。P=1 覆盖同一份 RR 代码路径（gemm + diagonalize + 逐元循环）。
TEST(RayleighRitzTest, HotPathDoesNotAllocate) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_large", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_large 基准";
    }
    if (cd.size() != 1) {
        GTEST_SKIP()
            << "P>1 时 MPI 库内部缓冲也会计入分配探针（非本内核行为），本用例只在 P=1 断言";
    }
    const Golden& golden = test_case.golden;
    Buffers buffers(golden.nstart, test_case.count, golden.nband, golden.with_spsi);
    copy_local_columns(golden.psi, golden.nstart, golden.ng, test_case.offset, buffers.psi);
    copy_local_columns(golden.hpsi, golden.nstart, golden.ng, test_case.offset, buffers.hpsi);
    if (golden.with_spsi) {
        copy_local_columns(golden.spsi, golden.nstart, golden.ng, test_case.offset, buffers.spsi);
    }

    adm::RayleighRitzStatus status = adm::RayleighRitzStatus::BAD_SHAPE;
    std::size_t observed_count = 0;
    std::size_t observed_largest = 0;
    {
        AllocationProbe probe;
        status = call(cd, buffers, golden.nband);
        observed_count = probe.count();
        observed_largest = probe.largest();
    }
    ASSERT_EQ(status, adm::RayleighRitzStatus::OK);
    EXPECT_EQ(observed_count, 0u) << "RR 在热路径上发生了堆分配（工作区应全部由调用方预分配）";
    // 禁 ng×ng：物化 (ng, ng) 复数至少是一次 16·ng² 字节的分配。
    EXPECT_LT(observed_largest, 16 * golden.ng * golden.ng) << "出现了 ng×ng 量级的分配";
}

} // namespace
