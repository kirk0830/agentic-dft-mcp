#include <algorithm>
#include <array>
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
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/linear_algebra.h"

#include "allocation_probe.h"
#include "tolerance_mode.h"

namespace {

using Complex = std::complex<double>;
using adm::allreduce;
using adm::CommunicationDomain;
using adm::DenseMatrix;
using adm::gemm;
using adm::GemmStatus;
using adm::Transpose;

//: 对 Python 参考 `adm.scf.davidson` 的硬门（任务卡 ~1e-10）。
//: 两条本征路径（numpy 的 `S^{-1/2}`+eigh vs 本内核 zhegv）每轮的差是舍入量级，
//: 迭代把它按收敛因子放大后仍 ~1e-12；1e-10 是「紧」的（任何实现错误的量级是
//: 1e-3 以上：漏 Teter / Ry 单位 / 缺残差归约 / 漏重启都会改整条轨迹）。
constexpr double GOLDEN_TOL = 1e-10;
//: 对称差的绝对地板：某些分量接近 0（对称相消）。
constexpr double GOLDEN_FLOOR = 1e-12;
//: 逐带收敛/归一/交叉 Gram 的内部恒等式判据（同一批数据的解析关系）。
constexpr double IDENTITY_TOL = 1e-12;
//: Teter 预条件解析判据（:667/:675）：P(x)=1+x+sqrt(1+(x−1)²) 与内核同表达式，只剩 sqrt
//: 舍入；照 :642 的 1e-8*scale 样板按 |expect| 量级相对化。Teter 是**纯标量 elementwise
//: 函数、无跨 rank 归约** ⇒ 两档同值。本机 GCC14 实测（serial + _mpi2/_mpi4）max|Δ|=0、
//: 相对偏差 worst=0（同表达式逐位一致）⇒ 选定 1e-13 / floor 1e-14（裕度 ≫1e2×，
//: 仍是紧界：单位错用 Ry 会差 O(1)）。
constexpr double TETER_SERIAL_TOL = 1e-13;
constexpr double TETER_MPI_TOL = 1e-13;
constexpr double TETER_FLOOR = 1e-14;

// --- golden 数据（tools/gen_davidson_golden.py 生成，%.17g / 复数 re-im 对落盘）---------
// 参考是 Python `adm.scf.davidson`（wave-4/03）。算符是**测试侧稠密** Hermitian H（扮演
// 生产 `hamiltonian.hpsi` 闭包的位置；PW 生产禁 ng×ng，ADR-0023 决策 1），可选合成 SPD
// 重叠 S（`apply_s` 接口位）。`growth`/`applied` 是纯整数迭代轨迹：前者 = 每轮 RR 的子空间
// 维数（重启与增量扩增的直接证据），后者 = 每次 `apply_h` 的行数（"只对新方向调算符"的
// 直接证据）——跨实现应逐位相同，故精确对照。
struct Golden {
    std::size_t ng = 0;
    std::size_t nband = 0;
    std::size_t expansion_factor = 0;
    double energy_tolerance = 0.0;
    double residual_tolerance = 0.0;
    std::size_t max_iterations = 0;
    bool with_overlap = false;
    std::vector<Complex> psi_init;      // [nband·ng]
    std::vector<double> kinetic;        // [ng]
    std::vector<Complex> operator_of;   // [ng²] 行主序（H）
    std::vector<Complex> overlap;       // [ng²]（with_overlap）
    std::vector<double> evals;          // [nband]
    std::vector<Complex> psi;           // [nband·ng]
    std::vector<Complex> hpsi;          // [nband·ng]
    std::vector<int> converged;         // [nband]
    std::vector<double> residual_norms; // [nband]
    std::size_t niter = 0;
    std::vector<std::size_t> growth;  // [niter]
    std::vector<std::size_t> applied; // [niter]
};

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/davidson/" + name + ".txt";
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
    EXPECT_EQ(read_size(), 2u);
    expect_key("case");
    (void)read_token();
    expect_key("reference");
    (void)read_token();
    expect_key("ng");
    golden.ng = read_size();
    expect_key("nband");
    golden.nband = read_size();
    expect_key("expansion_factor");
    golden.expansion_factor = read_size();
    expect_key("energy_tolerance");
    golden.energy_tolerance = std::strtod(read_token().c_str(), nullptr);
    expect_key("residual_tolerance");
    golden.residual_tolerance = std::strtod(read_token().c_str(), nullptr);
    expect_key("max_iterations");
    golden.max_iterations = read_size();
    expect_key("has_overlap");
    golden.with_overlap = read_boolean();
    expect_key("psi_init");
    golden.psi_init = read_complex_list(golden.nband * golden.ng);
    expect_key("kinetic");
    golden.kinetic = read_double_list(golden.ng);
    expect_key("operator");
    golden.operator_of = read_complex_list(golden.ng * golden.ng);
    if (golden.with_overlap) {
        expect_key("overlap");
        golden.overlap = read_complex_list(golden.ng * golden.ng);
    }
    expect_key("evals");
    golden.evals = read_double_list(golden.nband);
    expect_key("psi");
    golden.psi = read_complex_list(golden.nband * golden.ng);
    expect_key("hpsi");
    golden.hpsi = read_complex_list(golden.nband * golden.ng);
    expect_key("converged");
    golden.converged.resize(golden.nband);
    for (std::size_t band = 0; band < golden.nband; ++band) {
        golden.converged[band] = std::stoi(read_token());
    }
    expect_key("residual_norms");
    golden.residual_norms = read_double_list(golden.nband);
    expect_key("niter");
    golden.niter = read_size();
    expect_key("growth");
    for (std::size_t idx = 0; idx < golden.niter; ++idx) {
        golden.growth.push_back(read_size());
    }
    expect_key("applied");
    for (std::size_t idx = 0; idx < golden.niter; ++idx) {
        golden.applied.push_back(read_size());
    }
    return true;
}

// --- 测试侧的 G 列划分（模拟 T003 的「同一 k 球的行切到各 rank」；与 RR 测试同一规则）------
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

std::span<const Complex> const_span(const std::vector<Complex>& values) {
    return std::span<const Complex>(values.data(), values.size());
}

//: 稠密算符的**分布作用**（测试侧扮演生产 `hpsi` 的位置）：本 rank 只持局部列，故先把局部列
//: 散布进全全局 (batch, ng) 缓冲、归约、乘算符、再切回局部列。全部缓冲预分配（热路径零分配）。
//: 生产里这些通信藏在 hpsi 的 FFT/KB 里，本用例只需同一个「本地列 → 全局结果」语义。
class DistributedOperator {
public:
    DistributedOperator(const CommunicationDomain& cd, const std::vector<Complex>& matrix,
                        std::size_t ng, std::size_t batch_capacity)
        : cd_(cd), ng_(ng), offset_(local_offset(ng, cd.size(), cd.rank())),
          count_(local_count(ng, cd.size(), cd.rank())), transposed_(ng, ng),
          scatter_(batch_capacity, ng), gathered_(batch_capacity, ng),
          applied_(batch_capacity, ng) {
        // out[b, j] = Σ_k v[b, k]·H[j, k] ⇒ 行主序的「Hᵀ」是 gemm 的右操作数。
        for (std::size_t row = 0; row < ng; ++row) {
            for (std::size_t column = 0; column < ng; ++column) {
                transposed_.data()[row * ng + column] = matrix[column * ng + row];
            }
        }
    }

    void apply(const DenseMatrix& vectors, DenseMatrix& applied) {
        const std::size_t batch = vectors.rows();
        std::fill_n(scatter_.data(), batch * ng_, Complex(0.0, 0.0));
        for (std::size_t row = 0; row < batch; ++row) {
            std::copy_n(vectors.data() + row * vectors.ld(), count_,
                        scatter_.data() + row * ng_ + offset_);
        }
        allreduce(cd_, scatter_.data(), gathered_.data(), batch * ng_);
        DenseMatrix left(batch, ng_, ng_, std::span<Complex>(gathered_.data(), batch * ng_));
        DenseMatrix product(batch, ng_, ng_, std::span<Complex>(applied_.data(), batch * ng_));
        status = gemm(Transpose::NONE, Transpose::NONE, Complex(1.0, 0.0), left, transposed_,
                      Complex(0.0, 0.0), product);
        for (std::size_t row = 0; row < batch; ++row) {
            std::copy_n(applied_.data() + row * ng_ + offset_, count_,
                        applied.data() + row * applied.ld());
        }
    }

    std::size_t offset() const {
        return offset_;
    }
    std::size_t count() const {
        return count_;
    }
    GemmStatus status = GemmStatus::OK;

private:
    const CommunicationDomain& cd_;
    std::size_t ng_;
    std::size_t offset_;
    std::size_t count_;
    DenseMatrix transposed_;
    DenseMatrix scatter_;
    DenseMatrix gathered_;
    DenseMatrix applied_;
};

//: 迭代轨迹探针（在 `apply_h` 里记录；**不改被测逻辑**）：
//:   rows_/starts_：每次调用的行数 / 该批在 psi 工作区里的起始行（`apply_h` 的入参是工作区
//:     行块的借用视图，故指针差即 nstart）；
//:   全局范数：追加方向的行范数必须是**全局**范数 1（本地范数 ≈ 1/P 是缺 allreduce 的指纹）；
//:   交叉 Gram：新方向 vs 已有子空间的最大重叠（只 Euclidean 归一时显著非零；做了
//:     Gram-Schmidt/S-正交化会归零）。
class Recorder {
public:
    Recorder(const CommunicationDomain& cd, const std::size_t nband,
             const std::size_t batch_capacity, const std::size_t nbase_x,
             const DenseMatrix& psi_workspace, std::size_t max_iterations)
        : cd_(cd), nband_(nband), nbase_x_(nbase_x), psi_workspace_(psi_workspace),
          cross_local_(batch_capacity * nbase_x, Complex(0.0, 0.0)),
          cross_global_(batch_capacity * nbase_x, Complex(0.0, 0.0)),
          local_squared_(batch_capacity, 0.0), global_squared_(batch_capacity, 0.0) {
        rows.reserve(max_iterations + 2);
        starts.reserve(max_iterations + 2);
    }

    void record(const DenseMatrix& vectors) {
        const std::size_t batch = vectors.rows();
        //: 该批在 psi 工作区中的起始行（ld == 0 的 rank 无本地 G 列，行号取 0）。
        const std::size_t leading = psi_workspace_.ld();
        const std::size_t start =
            leading == 0
                ? 0
                : static_cast<std::size_t>(vectors.data() - psi_workspace_.data()) / leading;
        rows.push_back(batch);
        starts.push_back(start);
        if (rows.size() == 1) {
            return; // 初始猜测不是「追加方向」，不参与归一/交叉判据
        }
        for (std::size_t row = 0; row < batch; ++row) {
            double total = 0.0;
            for (std::size_t column = 0; column < vectors.cols(); ++column) {
                total += std::norm(vectors.data()[row * vectors.ld() + column]);
            }
            local_squared_[row] = total;
            const double local_norm = std::sqrt(total);
            smallest_local_norm = std::min(smallest_local_norm, local_norm);
            largest_local_norm = std::max(largest_local_norm, local_norm);
        }
        allreduce(cd_, local_squared_.data(), global_squared_.data(), batch);
        for (std::size_t row = 0; row < batch; ++row) {
            largest_global_deviation =
                std::max(largest_global_deviation, std::abs(std::sqrt(global_squared_[row]) - 1.0));
        }
        if (start <= nband_) {
            return; // 重启后的第一批面对的是 nband 行：交叉 Gram 的鉴别力来自「子空间里还有
                    // 更早一轮留下的方向」
        }
        if (vectors.cols() == 0) {
            return; // 本 rank 无本地 G 列：交叉 Gram 的本地部分和恒为 0（归约后仍是全局值，
                    // 但没有任何本 rank 的贡献可言，跳过以免把 0 当成"正交"的证据）
        }
        cross_observed = true;
        for (std::size_t row = 0; row < batch; ++row) {
            for (std::size_t other = 0; other < start; ++other) {
                Complex total(0.0, 0.0);
                for (std::size_t column = 0; column < vectors.cols(); ++column) {
                    total +=
                        std::conj(psi_workspace_.data()[other * psi_workspace_.ld() + column]) *
                        vectors.data()[row * vectors.ld() + column];
                }
                cross_local_[row * nbase_x_ + other] = total;
            }
        }
        allreduce(cd_, cross_local_.data(), cross_global_.data(), batch * start);
        for (std::size_t row = 0; row < batch; ++row) {
            for (std::size_t other = 0; other < start; ++other) {
                largest_cross_overlap = std::max(largest_cross_overlap,
                                                 std::abs(cross_global_[row * nbase_x_ + other]));
            }
        }
    }

    std::vector<std::size_t> rows;
    std::vector<std::size_t> starts;
    bool cross_observed = false;
    double smallest_local_norm = 1.0e9;
    double largest_local_norm = 0.0;
    double largest_global_deviation = 0.0;
    double largest_cross_overlap = 0.0;

private:
    const CommunicationDomain& cd_;
    std::size_t nband_;
    std::size_t nbase_x_;
    const DenseMatrix& psi_workspace_;
    std::vector<Complex> cross_local_;
    std::vector<Complex> cross_global_;
    std::vector<double> local_squared_;
    std::vector<double> global_squared_;
};

// --- 一次调用的全部工作区（caller-prealloc：与 RR 测试的 Buffers 同构）-----------------------
struct Workspace {
    Workspace(std::size_t nband, std::size_t ng_local, std::size_t nbase_x, bool with_overlap)
        : psi(nbase_x, ng_local), hpsi(nbase_x, ng_local),
          spsi(with_overlap ? nbase_x : 0, with_overlap ? ng_local : 0),
          correction(nband, ng_local), psi_rotated(nband, ng_local), hpsi_rotated(nband, ng_local),
          spsi_rotated(with_overlap ? nband : 0, with_overlap ? ng_local : 0), evals(nband),
          subspace_work(adm::davidson_work_size(nbase_x, nband)),
          real_work(adm::davidson_real_work_size(ng_local, nbase_x, nband)) {}

    DenseMatrix psi;          // (nbase_x, ng_local) 子空间
    DenseMatrix hpsi;         // (nbase_x, ng_local)
    DenseMatrix spsi;         // (nbase_x, ng_local) 或 0×0
    DenseMatrix correction;   // (nband, ng_local)
    DenseMatrix psi_rotated;  // (nband, ng_local) 输出
    DenseMatrix hpsi_rotated; // (nband, ng_local) 输出
    DenseMatrix spsi_rotated; // (nband, ng_local) 或 0×0
    std::vector<double> evals;
    std::array<bool, 64> converged{};
    std::array<double, 64> residual_norms{};
    std::vector<Complex> subspace_work;
    std::vector<double> real_work;
    std::size_t niter = 0;
};

struct Case {
    Golden golden;
    std::size_t offset = 0;
    std::size_t count = 0;
    std::size_t nbase_x = 0;
};

bool load_case(const char* name, const CommunicationDomain& cd, Case& test_case) {
    if (!load_golden(golden_path(name), test_case.golden)) {
        return false;
    }
    test_case.offset = local_offset(test_case.golden.ng, cd.size(), cd.rank());
    test_case.count = local_count(test_case.golden.ng, cd.size(), cd.rank());
    test_case.nbase_x = test_case.golden.expansion_factor * test_case.golden.nband;
    return true;
}

//: 本 rank 的局部列拷贝（全局 `[row·ng + offset + column]` → 紧凑 `[row·count + column]`）。
void copy_local_columns(const std::vector<Complex>& global, std::size_t rows, std::size_t stride,
                        std::size_t offset, DenseMatrix& target) {
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < target.cols(); ++column) {
            target.data()[row * target.ld() + column] = global[row * stride + offset + column];
        }
    }
}

std::vector<Complex> matrix_row(const DenseMatrix& matrix, std::size_t row) {
    std::vector<Complex> values(matrix.cols());
    for (std::size_t column = 0; column < matrix.cols(); ++column) {
        values[column] = matrix.data()[row * matrix.ld() + column];
    }
    return values;
}

//: 逐带相位因子：`Σ_全G conj(expected)·computed`（本地部分和 → allreduce）再归一成单位复数。
//: 相位是实现自由度（LAPACK vs numpy），但**全局**重叠才是相位无关判据（单 rank 的局部重叠
//: 可能接近 0，相位估计不可靠）。
std::vector<Complex> global_phases(const CommunicationDomain& cd,
                                   const std::vector<std::vector<Complex>>& computed,
                                   const std::vector<Complex>& expected, std::size_t stride,
                                   std::size_t offset, std::size_t count) {
    const std::size_t bands = computed.size();
    std::vector<Complex> local(bands, Complex(0.0, 0.0));
    std::vector<Complex> global(bands, Complex(0.0, 0.0));
    for (std::size_t band = 0; band < bands; ++band) {
        for (std::size_t column = 0; column < count; ++column) {
            local[band] +=
                std::conj(expected[band * stride + offset + column]) * computed[band][column];
        }
    }
    allreduce(cd, local.data(), global.data(), bands);
    for (std::size_t band = 0; band < bands; ++band) {
        const double magnitude = std::abs(global[band]);
        global[band] = magnitude > 0.0 ? global[band] / magnitude : Complex(1.0, 0.0);
    }
    return global;
}

//: 相位对齐后的「相对量级」判据：返回 `max |computed·conj(phase) − expected| / (tol·|expected| +
//: floor)`，≤ 1 视为通过。
double aligned_ratio(std::span<const Complex> computed, std::span<const Complex> expected,
                     Complex phase, double tolerance, double floor, double& largest) {
    double worst = 0.0;
    const Complex scale = std::conj(phase);
    for (std::size_t idx = 0; idx < computed.size(); ++idx) {
        const double difference = std::abs(computed[idx] * scale - expected[idx]);
        largest = std::max(largest, difference);
        worst = std::max(worst, difference / (tolerance * std::abs(expected[idx]) + floor));
    }
    return worst;
}

constexpr const char* CASES[] = {"ncpp_main",         "ncpp_single_band", "ncpp_near_solved",
                                 "ncpp_tiny",         "ncpp_capped",      "spsi_scaled",
                                 "ncpp_restart_large"};

//: 收敛用例（与稠密广义谱交叉，以及「本征方程残差」判据）。
constexpr const char* CONVERGED_CASES[] = {"ncpp_main", "ncpp_single_band", "ncpp_near_solved",
                                           "ncpp_tiny", "spsi_scaled",      "ncpp_restart_large"};

// --- 硬门 1：evals/niter/converged/轨迹 == Python `davidson`；矢量相位鲁棒 ----------------
TEST(DavidsonTest, MatchesPythonGolden) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    int cross_cases = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const Golden& golden = test_case.golden;
        Workspace workspace(golden.nband, test_case.count, test_case.nbase_x, golden.with_overlap);
        // psi_init 被 davidson 拷进工作区前 nband 行，故另给一份独立的猜测矩阵。
        DenseMatrix guess(golden.nband, test_case.count);
        copy_local_columns(golden.psi_init, golden.nband, golden.ng, test_case.offset, guess);

        DistributedOperator operator_h(cd, golden.operator_of, golden.ng, test_case.nbase_x);
        const bool with_overlap_enabled = golden.with_overlap;
        DistributedOperator operator_s =
            with_overlap_enabled
                ? DistributedOperator(cd, golden.overlap, golden.ng, test_case.nbase_x)
                : DistributedOperator(cd, std::vector<Complex>(golden.ng * golden.ng), golden.ng,
                                      test_case.nbase_x);
        Recorder recorder(cd, golden.nband, test_case.nbase_x, test_case.nbase_x, workspace.psi,
                          golden.max_iterations);
        const adm::DavidsonApplier apply_h = [&operator_h, &recorder](const DenseMatrix& vectors,
                                                                      DenseMatrix& applied) {
            recorder.record(vectors);
            operator_h.apply(vectors, applied);
        };
        const adm::DavidsonApplier apply_s = [&operator_s](const DenseMatrix& vectors,
                                                           DenseMatrix& applied) {
            operator_s.apply(vectors, applied);
        };

        std::vector<double> kinetic_local(test_case.count);
        for (std::size_t column = 0; column < test_case.count; ++column) {
            kinetic_local[column] = golden.kinetic[test_case.offset + column];
        }
        const adm::DavidsonStatus status = adm::davidson(
            cd, apply_h, with_overlap_enabled ? apply_s : adm::DavidsonApplier{}, guess,
            golden.nband, kinetic_local, golden.energy_tolerance, golden.residual_tolerance,
            golden.max_iterations, golden.expansion_factor, 0, workspace.psi, workspace.hpsi,
            workspace.spsi, workspace.correction, workspace.psi_rotated, workspace.hpsi_rotated,
            workspace.spsi_rotated, workspace.evals,
            std::span<bool>(workspace.converged.data(), golden.nband),
            std::span<double>(workspace.residual_norms.data(), golden.nband), workspace.niter,
            workspace.subspace_work, workspace.real_work);
        const bool golden_converged = std::all_of(golden.converged.begin(), golden.converged.end(),
                                                  [](int value) { return value != 0; });
        const adm::DavidsonStatus expected_status =
            golden_converged ? adm::DavidsonStatus::OK : adm::DavidsonStatus::NOT_CONVERGED;
        if (status != expected_status || operator_h.status != adm::GemmStatus::OK) {
            // 非预期状态立刻打印（各 rank 的状态必须一致；若不一致，继续往下会把后续
            // allreduce 挂死，故直接跳过这一例）。
            std::printf("davidson_test: %-20s P=%d rank=%d 状态 %d 期望 %d gemm %d\n", name,
                        cd.size(), cd.rank(), static_cast<int>(status),
                        static_cast<int>(expected_status), static_cast<int>(operator_h.status));
            std::fflush(stdout);
            ADD_FAILURE() << name << " davidson 状态与 Python golden 不符";
            continue;
        }

        // ① evals：升序 Hartree，相位不变 ⇒ 逐元素直接比。
        double largest_value = 0.0;
        double worst_value = 0.0;
        double largest_residual = 0.0;
        for (std::size_t band = 0; band < golden.nband; ++band) {
            const double difference = std::abs(workspace.evals[band] - golden.evals[band]);
            largest_value = std::max(largest_value, difference);
            worst_value =
                std::max(worst_value,
                         difference / (GOLDEN_TOL * std::abs(golden.evals[band]) + GOLDEN_FLOOR));
            EXPECT_EQ(workspace.converged[band], golden.converged[band] != 0)
                << name << " band " << band << " converged 掩码与 Python 不符";
            const double residual_difference =
                std::abs(workspace.residual_norms[band] - golden.residual_norms[band]);
            largest_residual = std::max(largest_residual, residual_difference);
            // 残差是 O(1) 项的相消量：矢量末位差 ~1e-12 直接映到残差范数绝对差 ~1e-12，
            // 故残差范数判据按 O(1) 尺度定界（1e-10 + 地板）；真错（如残差门/缓存用错）
            // 会把范数差到 1e-6 量级。
            EXPECT_LE(residual_difference,
                      GOLDEN_TOL * std::max(std::abs(golden.residual_norms[band]), 1.0) +
                          GOLDEN_FLOOR)
                << name << " band " << band << " 残差范数与 Python 不符";
        }
        EXPECT_LE(worst_value, 1.0) << name << " evals 最大绝对差 " << largest_value;

        // ② niter + 迭代轨迹（整数序列，跨实现应逐位相同）。
        EXPECT_EQ(workspace.niter, golden.niter) << name << " niter 与 Python 不符";
        EXPECT_EQ(recorder.rows, golden.applied) << name << " 每次 apply_h 的行数与 Python 不符";
        ASSERT_EQ(recorder.rows.size(), golden.niter) << name << " apply_h 次数 != niter";
        // 起始行靠指针差识别，只在有本地 G 列的 rank 上有意义（ld == 0 时恒为 0）。
        for (std::size_t index = 1; test_case.count > 0 && index < recorder.starts.size();
             ++index) {
            // 第 index 次调用发生在第 index−1 轮末尾：此刻的子空间维数是该轮 RR 的维数
            // （golden.growth[index−1]），若放不下这一轮的新方向就先塌缩回 nband（重启）。
            const std::size_t expected_start =
                golden.growth[index - 1] + golden.applied[index] > test_case.nbase_x
                    ? golden.nband
                    : golden.growth[index - 1];
            EXPECT_EQ(recorder.starts[index], expected_start)
                << name << " 第 " << index << " 次追加前的子空间维数与 Python 不符（重启/增量）";
            EXPECT_LE(recorder.starts[index] + recorder.rows[index], test_case.nbase_x)
                << name << " 子空间越界（漏重启？）";
        }
        EXPECT_EQ(recorder.rows.front(), golden.nband) << name << " 首次调用应给初始猜测 nband 行";

        // ③ 残差范数的归一用**全局**范数；P>1 时本地范数显著偏离 1（缺 allreduce 的指纹）。
        EXPECT_LT(recorder.largest_global_deviation, IDENTITY_TOL)
            << name << " 追加方向的全局范数不为 1（归一用了局部范数？）";
        if (cd.size() > 1) {
            const double local_deviation = std::max(std::abs(recorder.smallest_local_norm - 1.0),
                                                    std::abs(recorder.largest_local_norm - 1.0));
            EXPECT_GT(local_deviation, 0.05)
                << name << " P=" << cd.size()
                << " 下本地范数 ≈ 1（本例在该分布下抓不到「缺残差范数归约」）";
        }

        // ④ 矢量：逐带**全局**相位对齐后比（psi_rotated 与 hpsi_rotated 同一旋转）。
        std::vector<std::vector<Complex>> computed_rows;
        for (std::size_t band = 0; band < golden.nband; ++band) {
            computed_rows.push_back(matrix_row(workspace.psi_rotated, band));
        }
        const std::vector<Complex> phases = global_phases(cd, computed_rows, golden.psi, golden.ng,
                                                          test_case.offset, test_case.count);
        double largest_vector = 0.0;
        double worst_vector = 0.0;
        for (std::size_t band = 0; band < golden.nband; ++band) {
            for (std::size_t component = 0; component < 2; ++component) {
                const DenseMatrix& computed =
                    component == 0 ? workspace.psi_rotated : workspace.hpsi_rotated;
                const std::vector<Complex>& reference = component == 0 ? golden.psi : golden.hpsi;
                const std::vector<Complex> computed_row = matrix_row(computed, band);
                std::vector<Complex> expected_row(test_case.count);
                for (std::size_t column = 0; column < test_case.count; ++column) {
                    expected_row[column] = reference[band * golden.ng + test_case.offset + column];
                }
                worst_vector =
                    std::max(worst_vector,
                             aligned_ratio(const_span(computed_row), const_span(expected_row),
                                           phases[band], GOLDEN_TOL, GOLDEN_FLOOR, largest_vector));
            }
        }
        EXPECT_LE(worst_vector, 1.0) << name << " 相位对齐后矢量最大绝对差 " << largest_vector;

        // ⑤ Euclidean 归一（决策 6）：追加方向**不**与已有子空间正交（只除以范数），故交叉
        //    Gram 显著非零；若改成 S-正交/Gram-Schmidt，扩增方向会被压到正交补上（≈0）。
        if (recorder.cross_observed) {
            EXPECT_GT(recorder.largest_cross_overlap, 1e-2)
                << name << " 追加方向与已有子空间正交（做了 Gram-Schmidt / S-正交？）";
            cross_cases += 1;
        }

        std::printf("davidson_test: %-20s P=%d rank=%d 本地列 %zu/%zu niter %zu evals 最大差 %.3e "
                    "残差最大差 %.3e 矢量最大差 %.3e 交叉重叠 %.3e 本地范数 [%.3f, %.3f]\n",
                    name, cd.size(), cd.rank(), test_case.count, golden.ng, workspace.niter,
                    largest_value, largest_residual, largest_vector, recorder.largest_cross_overlap,
                    recorder.smallest_local_norm, recorder.largest_local_norm);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有基准文件（tools/gen_davidson_golden.py 未运行？）";
    }
    EXPECT_GT(cross_cases, 0) << "没有任何用例观察到扩增方向与已有子空间的交叉重叠";
}

// --- 硬门 2：小 ng 稠密全谱交叉（dense H 的广义谱最低 nband == Davidson 的 evals）----------
// 与 RR 的同类判据同构：收敛用例的 evals 必须逐 ε 等于稠密 `H`（S=I）或广义 `(H, S)` 的最低
// nband。这条同时钉住「取最低而非最高」与「谱没被预条件改写」。
TEST(DavidsonTest, DenseSpectrumCrossCheck) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CONVERGED_CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const Golden& golden = test_case.golden;
        const std::size_t ng = golden.ng;
        std::vector<double> full_evals(ng);
        std::vector<Complex> full_evecs(ng * ng);
        std::vector<Complex> work(adm::diagonalize_work_size(ng));
        std::vector<double> real_work(adm::diagonalize_real_work_size(ng));
        const std::span<const Complex> overlap =
            golden.with_overlap ? const_span(golden.overlap) : std::span<const Complex>{};
        ASSERT_EQ(adm::diagonalize(const_span(golden.operator_of), overlap,
                                   std::span<double>(full_evals), std::span<Complex>(full_evecs),
                                   std::span<Complex>(work), std::span<double>(real_work)),
                  adm::DiagonalizeStatus::OK)
            << name;

        Workspace workspace(golden.nband, test_case.count, test_case.nbase_x, golden.with_overlap);
        DenseMatrix guess(golden.nband, test_case.count);
        copy_local_columns(golden.psi_init, golden.nband, golden.ng, test_case.offset, guess);
        DistributedOperator operator_h(cd, golden.operator_of, ng, test_case.nbase_x);
        DistributedOperator operator_s =
            golden.with_overlap
                ? DistributedOperator(cd, golden.overlap, ng, test_case.nbase_x)
                : DistributedOperator(cd, std::vector<Complex>(ng * ng), ng, test_case.nbase_x);
        const adm::DavidsonApplier apply_h = [&operator_h](const DenseMatrix& vectors,
                                                           DenseMatrix& applied) {
            operator_h.apply(vectors, applied);
        };
        const adm::DavidsonApplier apply_s = [&operator_s](const DenseMatrix& vectors,
                                                           DenseMatrix& applied) {
            operator_s.apply(vectors, applied);
        };
        std::vector<double> kinetic_local(test_case.count);
        for (std::size_t column = 0; column < test_case.count; ++column) {
            kinetic_local[column] = golden.kinetic[test_case.offset + column];
        }
        ASSERT_EQ(adm::davidson(cd, apply_h, golden.with_overlap ? apply_s : adm::DavidsonApplier{},
                                guess, golden.nband, kinetic_local, golden.energy_tolerance,
                                golden.residual_tolerance, golden.max_iterations,
                                golden.expansion_factor, 0, workspace.psi, workspace.hpsi,
                                workspace.spsi, workspace.correction, workspace.psi_rotated,
                                workspace.hpsi_rotated, workspace.spsi_rotated, workspace.evals,
                                std::span<bool>(workspace.converged.data(), golden.nband),
                                std::span<double>(workspace.residual_norms.data(), golden.nband),
                                workspace.niter, workspace.subspace_work, workspace.real_work),
                  adm::DavidsonStatus::OK)
            << name;
        const double scale = std::max(std::abs(full_evals.front()), 1.0);
        for (std::size_t band = 0; band < golden.nband; ++band) {
            EXPECT_NEAR(workspace.evals[band], full_evals[band], 1e-8 * scale)
                << name << " band " << band << " 与稠密广义谱不符（取错端 / 谱被改写？）";
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有基准文件";
    }
}

// --- Teter 解析钉：P(x) = 1 + x + sqrt(1 + (x−1)²)，x = kinetic（**Hartree**）---------------
// 漏 1/2（Ry 约定 x = |G+k|²）在小 x 处差 ~2 倍，故解析对照抓得到；另外预条件只影响速率、
// 不影响谱（上一条的稠密交叉即证据，任何实现都收敛到同一 evals）。
TEST(DavidsonTest, TeterPreconditionerMatchesHartreeAnalytic) {
    const double teter_tol = adm_test::select_tol(TETER_SERIAL_TOL, TETER_MPI_TOL);
    const std::vector<double> kinetic{0.0, 0.25, 0.5, 1.0, 2.0, 5.5, 37.0};
    std::vector<double> factor(kinetic.size(), 0.0);
    ASSERT_EQ(
        adm::teter_preconditioner(std::span<const double>(kinetic), std::span<double>(factor)),
        adm::DavidsonStatus::OK);
    double worst = 0.0;
    double rydberg_worst = 0.0;
    for (std::size_t idx = 0; idx < kinetic.size(); ++idx) {
        const double kinetic_energy = kinetic[idx];
        const double expected =
            1.0 + kinetic_energy + std::sqrt(1.0 + (kinetic_energy - 1.0) * (kinetic_energy - 1.0));
        EXPECT_LE(std::abs(factor[idx] - expected), teter_tol * std::abs(expected) + TETER_FLOOR)
            << "x = " << kinetic_energy;
        worst = std::max(worst, std::abs(factor[idx] / expected - 1.0));
        // Ry 误用（漏 1/2）：x → 2x。球内大幅偏离 ⇒ 解析钉抓得到。
        const double rydberg =
            1.0 + 2.0 * kinetic_energy +
            std::sqrt(1.0 + (2.0 * kinetic_energy - 1.0) * (2.0 * kinetic_energy - 1.0));
        rydberg_worst = std::max(rydberg_worst, std::abs(rydberg / expected - 1.0));
    }
    EXPECT_LT(worst, teter_tol) << "Teter 相对偏差超界（worst = " << worst << "）";
    EXPECT_GT(rydberg_worst, 0.5) << "Ry 变体与 Hartree 版本的差别太小，解析钉抓不到单位错误";
    // P > 0：可安全做除数（x=0 ⇒ P=2）。
    for (const double value : factor) {
        EXPECT_GT(value, 1.0);
    }
    // 形状守卫：长度不符 ⇒ BAD_SHAPE（不静默只算前半段）。
    std::vector<double> shorter(kinetic.size() - 1, 0.0);
    EXPECT_EQ(
        adm::teter_preconditioner(std::span<const double>(kinetic), std::span<double>(shorter)),
        adm::DavidsonStatus::BAD_SHAPE);
    // 零本地列（该 rank 无球内 G）是合法输入，不是错误。
    EXPECT_EQ(adm::teter_preconditioner(std::span<const double>{}, std::span<double>{}),
              adm::DavidsonStatus::OK);
}

// --- 护栏：参数 / 形状 ⇒ 状态码，且输出**不被改写**（不写零桩）------------------------------
TEST(DavidsonTest, RejectsIllegalArguments) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_main", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_main 基准";
    }
    const Golden& golden = test_case.golden;
    DistributedOperator operator_h(cd, golden.operator_of, golden.ng, test_case.nbase_x);
    const adm::DavidsonApplier apply_h = [&operator_h](const DenseMatrix& vectors,
                                                       DenseMatrix& applied) {
        operator_h.apply(vectors, applied);
    };
    std::vector<double> kinetic_local(test_case.count);
    for (std::size_t column = 0; column < test_case.count; ++column) {
        kinetic_local[column] = golden.kinetic[test_case.offset + column];
    }
    auto call = [&](Workspace& workspace, const adm::DavidsonApplier& applier,
                    const DenseMatrix& guess, std::size_t nband, double tolerance,
                    double residual_tolerance, std::size_t iterations, std::size_t factor,
                    std::size_t max_subspace) {
        return adm::davidson(cd, applier, adm::DavidsonApplier{}, guess, nband, kinetic_local,
                             tolerance, residual_tolerance, iterations, factor, max_subspace,
                             workspace.psi, workspace.hpsi, workspace.spsi, workspace.correction,
                             workspace.psi_rotated, workspace.hpsi_rotated, workspace.spsi_rotated,
                             workspace.evals,
                             std::span<bool>(workspace.converged.data(), golden.nband),
                             std::span<double>(workspace.residual_norms.data(), golden.nband),
                             workspace.niter, workspace.subspace_work, workspace.real_work);
    };

    const std::size_t nband = golden.nband;
    const std::size_t nbase_x = test_case.nbase_x;
    const double residual_default = adm::DEFAULT_RESIDUAL_TOLERANCE;
    // BAD_PARAM 一族（参数非法在任何计算之前就拒掉）。
    {
        Workspace workspace(nband, test_case.count, nbase_x, false);
        DenseMatrix guess(nband, test_case.count);
        EXPECT_EQ(call(workspace, apply_h, guess, nband, 1e-10, residual_default, 10, 1, 0),
                  adm::DavidsonStatus::BAD_PARAM)
            << "expansion_factor < 2";
        EXPECT_EQ(call(workspace, apply_h, guess, nband, 1e-10, residual_default, 0, 2, 0),
                  adm::DavidsonStatus::BAD_PARAM)
            << "max_iterations < 1";
        EXPECT_EQ(call(workspace, apply_h, guess, nband, 0.0, residual_default, 10, 2, 0),
                  adm::DavidsonStatus::BAD_PARAM)
            << "energy_tolerance <= 0";
        EXPECT_EQ(call(workspace, apply_h, guess, nband, 1e-10, 0.0, 10, 2, 0),
                  adm::DavidsonStatus::BAD_PARAM)
            << "residual_tolerance <= 0";
        EXPECT_EQ(call(workspace, apply_h, guess, 0, 1e-10, residual_default, 10, 2, 0),
                  adm::DavidsonStatus::BAD_PARAM)
            << "nband < 1";
        EXPECT_EQ(call(workspace, apply_h, guess, nband, 1e-10, residual_default, 10, 2, nbase_x),
                  adm::DavidsonStatus::BAD_PARAM)
            << "nbase_x >= max_subspace（子空间超全 PW 空间）";
        EXPECT_EQ(call(workspace, adm::DavidsonApplier{}, guess, nband, 1e-10, residual_default, 10,
                       2, 0),
                  adm::DavidsonStatus::BAD_PARAM)
            << "apply_h 缺失";
    }
    // BAD_SHAPE 一族 + 输出不被改写。
    {
        Workspace workspace(nband, test_case.count, nbase_x, false);
        DenseMatrix guess(nband, test_case.count);
        const Complex sentinel(3.5, -2.25);
        std::fill_n(workspace.psi_rotated.data(), nband * test_case.count, sentinel);
        DenseMatrix short_guess(nband - 1, test_case.count);
        EXPECT_EQ(call(workspace, apply_h, short_guess, nband, 1e-10, residual_default, 10, 2, 0),
                  adm::DavidsonStatus::BAD_SHAPE)
            << "psi_init 行数 != nband";
        DenseMatrix padded_guess(nband, test_case.count + 1);
        EXPECT_EQ(call(workspace, apply_h, padded_guess, nband, 1e-10, residual_default, 10, 2, 0),
                  adm::DavidsonStatus::BAD_SHAPE)
            << "psi_init 列数 != kinetic 长度";
        Workspace broken(nband, test_case.count, nbase_x, true);
        EXPECT_EQ(adm::davidson(cd, apply_h, adm::DavidsonApplier{}, guess, nband, kinetic_local,
                                1e-10, residual_default, 10, 2, 0, broken.psi, broken.hpsi,
                                broken.spsi, broken.correction, broken.psi_rotated,
                                broken.hpsi_rotated, broken.spsi_rotated, broken.evals,
                                std::span<bool>(broken.converged.data(), nband),
                                std::span<double>(broken.residual_norms.data(), nband),
                                broken.niter, broken.subspace_work, broken.real_work),
                  adm::DavidsonStatus::BAD_SHAPE)
            << "apply_s 缺省却给了非空 spsi 工作区";
        for (std::size_t idx = 0; idx < nband * test_case.count; ++idx) {
            ASSERT_EQ(workspace.psi_rotated.data()[idx], sentinel)
                << "守卫失败后输出被改写（不得写零桩）";
        }
    }
}

// --- 秩亏护栏（决策 6 + ADR-0083 D13）：仅真正扩增时触发；残差 ~0 的精确猜测判收敛 -----
TEST(DavidsonTest, RankDeficiencyIsReported) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_main", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_main 基准";
    }
    const Golden& golden = test_case.golden;
    std::vector<double> kinetic_local(test_case.count);
    for (std::size_t column = 0; column < test_case.count; ++column) {
        kinetic_local[column] = golden.kinetic[test_case.offset + column];
    }
    auto invoke = [&](Workspace& workspace, const adm::DavidsonApplier& applier,
                      const DenseMatrix& guess, const std::vector<double>& kinetic,
                      std::size_t nband) {
        return adm::davidson(cd, applier, adm::DavidsonApplier{}, guess, nband, kinetic, 1e-10,
                             adm::DEFAULT_RESIDUAL_TOLERANCE, 50, 2, 0, workspace.psi,
                             workspace.hpsi, workspace.spsi, workspace.correction,
                             workspace.psi_rotated, workspace.hpsi_rotated, workspace.spsi_rotated,
                             workspace.evals, std::span<bool>(workspace.converged.data(), nband),
                             std::span<double>(workspace.residual_norms.data(), nband),
                             workspace.niter, workspace.subspace_work, workspace.real_work);
    };

    // ① 零算符：残差恒为零 ⇒ 首轮判收敛（ADR-0083 D13：首轮只接受残差 ~0；零算符所有带简并 0）。
    {
        const adm::DavidsonApplier zero = [](const DenseMatrix& vectors, DenseMatrix& applied) {
            std::fill_n(applied.data(), vectors.rows() * applied.ld(), Complex(0.0, 0.0));
        };
        Workspace workspace(golden.nband, test_case.count, test_case.nbase_x, false);
        DenseMatrix guess(golden.nband, test_case.count);
        copy_local_columns(golden.psi_init, golden.nband, golden.ng, test_case.offset, guess);
        EXPECT_EQ(invoke(workspace, zero, guess, kinetic_local, golden.nband),
                  adm::DavidsonStatus::OK)
            << "零算符残差为零 ⇒ 首轮判收敛（ADR-0083 D13：首轮只接受残差 ~0）";
        EXPECT_EQ(workspace.niter, 1u);
        for (std::size_t band = 0; band < golden.nband; ++band) {
            EXPECT_TRUE(workspace.converged[band]);
            EXPECT_LT(workspace.residual_norms[band], adm::DEFAULT_RESIDUAL_TOLERANCE);
        }
    }
    // ② 猜测恰是最低 nband 个精确本征矢：残差在舍入层为零 ⇒ 首轮判收敛（非秩亏报错）。
    {
        const std::size_t ng = golden.ng;
        std::vector<double> full_evals(ng);
        std::vector<Complex> full_evecs(ng * ng);
        std::vector<Complex> work(adm::diagonalize_work_size(ng));
        std::vector<double> real_work(adm::diagonalize_real_work_size(ng));
        ASSERT_EQ(adm::diagonalize(const_span(golden.operator_of), std::span<const Complex>{},
                                   std::span<double>(full_evals), std::span<Complex>(full_evecs),
                                   std::span<Complex>(work), std::span<double>(real_work)),
                  adm::DiagonalizeStatus::OK);
        DenseMatrix guess(golden.nband, test_case.count);
        for (std::size_t band = 0; band < golden.nband; ++band) {
            for (std::size_t column = 0; column < test_case.count; ++column) {
                guess.data()[band * guess.ld() + column] =
                    full_evecs[(test_case.offset + column) * ng + band];
            }
        }
        DistributedOperator operator_h(cd, golden.operator_of, ng, test_case.nbase_x);
        const adm::DavidsonApplier apply_h = [&operator_h](const DenseMatrix& vectors,
                                                           DenseMatrix& applied) {
            operator_h.apply(vectors, applied);
        };
        Workspace workspace(golden.nband, test_case.count, test_case.nbase_x, false);
        EXPECT_EQ(invoke(workspace, apply_h, guess, kinetic_local, golden.nband),
                  adm::DavidsonStatus::OK)
            << "精确本征基的残差 ~0（< FIRST_ROUND_EXACT_NORM）⇒ 首轮判收敛（ADR-0083 D13）";
        EXPECT_EQ(workspace.niter, 1u);
        for (std::size_t band = 0; band < golden.nband; ++band) {
            EXPECT_TRUE(workspace.converged[band]);
            EXPECT_LT(workspace.residual_norms[band], adm::DEFAULT_RESIDUAL_TOLERANCE);
        }
    }
    // ③ 真正扩增时的秩亏：残差未过门（~1.4e-4 ≫ 1e-5）但全局预条件范数 < 1e-12（动能极大）。
    {
        constexpr std::size_t NG = 4;
        constexpr std::size_t NBAND = 1;
        constexpr std::size_t NBASE = 2;
        const std::size_t offset = local_offset(NG, cd.size(), cd.rank());
        const std::size_t count = local_count(NG, cd.size(), cd.rank());
        const double weight = 1e-8; // 最后一个 G 分量：残差 ~sqrt(weight) = 1e-4 ≫ tolR
        std::vector<double> global_guess{std::sqrt(1.0 - weight), 0.0, 0.0, std::sqrt(weight)};
        const std::vector<double> kinetic(count,
                                          std::pow(10.0, 12.0)); // P ≈ 2*10^12 ⇒ 预条件范数 ≪ 1e-12
        DenseMatrix guess(NBAND, count);
        for (std::size_t column = 0; column < count; ++column) {
            guess.data()[column] = Complex(global_guess[offset + column], 0.0);
        }
        const adm::DavidsonApplier diagonal_h = [offset, count](const DenseMatrix& vectors,
                                                                DenseMatrix& applied) {
            for (std::size_t row = 0; row < vectors.rows(); ++row) {
                for (std::size_t column = 0; column < count; ++column) {
                    const bool last_column = offset + column == NG - 1;
                    applied.data()[row * applied.ld() + column] =
                        last_column ? vectors.data()[row * vectors.ld() + column]
                                    : Complex(0.0, 0.0);
                }
            }
        };
        Workspace workspace(NBAND, count, NBASE, false);
        EXPECT_EQ(invoke(workspace, diagonal_h, guess, kinetic, NBAND),
                  adm::DavidsonStatus::RANK_DEFICIENT)
            << "残差未收敛但预条件扩增方向范数 < 1e-12 ⇒ 真秩亏必须报错";
    }
}

// --- 传播 3/13 的状态码：scc 非正定必须如实报错（不静默给另一组谱）-------------------------
TEST(DavidsonTest, PropagatesNotPositiveDefinite) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("spsi_scaled", cd, test_case)) {
        GTEST_SKIP() << "缺少 spsi_scaled 基准";
    }
    const Golden& golden = test_case.golden;
    DistributedOperator operator_h(cd, golden.operator_of, golden.ng, test_case.nbase_x);
    const adm::DavidsonApplier apply_h = [&operator_h](const DenseMatrix& vectors,
                                                       DenseMatrix& applied) {
        operator_h.apply(vectors, applied);
    };
    // Sψ ≡ 0 ⇒ scc = 0（半正定但奇异）⇒ RR 的 zhegv Cholesky 在主元 0 就失败。
    const adm::DavidsonApplier zero_overlap = [](const DenseMatrix& vectors, DenseMatrix& applied) {
        std::fill_n(applied.data(), vectors.rows() * applied.ld(), Complex(0.0, 0.0));
    };
    Workspace workspace(golden.nband, test_case.count, test_case.nbase_x, true);
    DenseMatrix guess(golden.nband, test_case.count);
    copy_local_columns(golden.psi_init, golden.nband, golden.ng, test_case.offset, guess);
    std::vector<double> kinetic_local(test_case.count);
    for (std::size_t column = 0; column < test_case.count; ++column) {
        kinetic_local[column] = golden.kinetic[test_case.offset + column];
    }
    EXPECT_EQ(adm::davidson(cd, apply_h, zero_overlap, guess, golden.nband, kinetic_local, 1e-10,
                            adm::DEFAULT_RESIDUAL_TOLERANCE, 50, 2, 0, workspace.psi,
                            workspace.hpsi, workspace.spsi, workspace.correction,
                            workspace.psi_rotated, workspace.hpsi_rotated, workspace.spsi_rotated,
                            workspace.evals,
                            std::span<bool>(workspace.converged.data(), golden.nband),
                            std::span<double>(workspace.residual_norms.data(), golden.nband),
                            workspace.niter, workspace.subspace_work, workspace.real_work),
              adm::DavidsonStatus::NOT_POSITIVE_DEFINITE);
}

// --- 热路径零分配 + 禁 ng×ng（ADR-0019 / ADR-0023）----------------------------------------
// 只在 P=1 上断言「零分配」：MPI 库内部缓冲不属本内核的分配（P>1 时 Allreduce 可能自行分配）。
// P=1 覆盖同一份 Davidson/RR 代码路径（借用视图 + gemm + allreduce 的平凡分支）。
TEST(DavidsonTest, HotPathDoesNotAllocate) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("ncpp_main", cd, test_case)) {
        GTEST_SKIP() << "缺少 ncpp_main 基准";
    }
    if (cd.size() != 1) {
        GTEST_SKIP() << "P>1 时 MPI 库内部缓冲也会计入分配探针，本用例只在 P=1 断言";
    }
    const Golden& golden = test_case.golden;
    Workspace workspace(golden.nband, test_case.count, test_case.nbase_x, false);
    DenseMatrix guess(golden.nband, test_case.count);
    copy_local_columns(golden.psi_init, golden.nband, golden.ng, test_case.offset, guess);
    DistributedOperator operator_h(cd, golden.operator_of, golden.ng, test_case.nbase_x);
    Recorder recorder(cd, golden.nband, test_case.nbase_x, test_case.nbase_x, workspace.psi,
                      golden.max_iterations);
    const adm::DavidsonApplier apply_h = [&operator_h, &recorder](const DenseMatrix& vectors,
                                                                  DenseMatrix& applied) {
        recorder.record(vectors);
        operator_h.apply(vectors, applied);
    };
    std::vector<double> kinetic_local(test_case.count);
    for (std::size_t column = 0; column < test_case.count; ++column) {
        kinetic_local[column] = golden.kinetic[test_case.offset + column];
    }
    // 预热：首次 gemm（OpenBLAS 线程池）/ MPI 惰性初始化不属于「每轮」的分配。
    (void)operator_h.apply(guess, workspace.psi_rotated);

    adm::DavidsonStatus status = adm::DavidsonStatus::BAD_SHAPE;
    std::size_t observed_count = 0;
    std::size_t observed_largest = 0;
    {
        AllocationProbe probe;
        status =
            adm::davidson(cd, apply_h, adm::DavidsonApplier{}, guess, golden.nband, kinetic_local,
                          golden.energy_tolerance, golden.residual_tolerance, golden.max_iterations,
                          golden.expansion_factor, 0, workspace.psi, workspace.hpsi, workspace.spsi,
                          workspace.correction, workspace.psi_rotated, workspace.hpsi_rotated,
                          workspace.spsi_rotated, workspace.evals,
                          std::span<bool>(workspace.converged.data(), golden.nband),
                          std::span<double>(workspace.residual_norms.data(), golden.nband),
                          workspace.niter, workspace.subspace_work, workspace.real_work);
        observed_count = probe.count();
        observed_largest = probe.largest();
    }
    ASSERT_EQ(status, adm::DavidsonStatus::OK);
    EXPECT_EQ(observed_count, 0u) << "Davidson 在热路径上发生了堆分配（工作区应全部预分配）";
    // 禁 ng×ng：物化 (ng, ng) 复数至少是一次 16·ng² 字节的分配。
    EXPECT_LT(observed_largest, 16 * golden.ng * golden.ng) << "出现了 ng×ng 量级的分配";
}

} // namespace
