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
#include <vector>

#include "adm/scf/linear_algebra.h"

#include "allocation_probe.h"
#include "tolerance_mode.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 参考 `adm.scf.linear_algebra.diagonalize` 的判据（任务卡硬门 ~1e-12）。
//: 两条 PD 稳健路径（Python 的 S^{-1/2}+eigh vs 本内核的 LAPACK zhegv/Cholesky）的**本征值**差、
//: 残差、S-正交归一、子空间投影器四个量的量级都是 `cond(S)·ε_machine·‖H‖`：良态 S（cond ≲ 1e2）
//: 实测 ≲ 1e-14，病态 S（cond ~1e4、‖H‖ = 1）实测 ≲ 3.2e-13（最坏项是投影器）。
//: 本征值 O(1e0-1e2) ⇒ 改 rel·|expect| + floor；其余三量按 house norm 归一（量级 O(1)）。
//: diagonalize 是**纯局部 LAPACK 调用、无跨 rank 归约** ⇒ 跨构建差异两档同值
//: （ADR-0050 A1.1②）。本机 GCC14 实测（serial + _mpi2 最坏）：投影器 3.13e-13、
//: S-正交归一 1.85e-13、本征值 3.77e-14、列残差 3.74e-14 ⇒ 选定 1e-12 + floor 1e-14，
//: 最紧裕度 3.2×（仍远小于任何实现错误：漏 S 是 O(1)、读错三角是 O(1)）。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-12;
constexpr double GOLDEN_FLOOR = 1e-14;
//: 解析参考判据（对角 H/S、标量×I 等与内核同表达式的用例，只剩舍入）：
//: rel·|expect| + floor；本机实测 2.22e-16（serial + _mpi2）⇒ 选定 1e-13 / floor 1e-14，
//: 裕度 ≥4.5e2×。
constexpr double ANALYTIC_SERIAL_TOL = 1e-13;
constexpr double ANALYTIC_MPI_TOL = 1e-13;
constexpr double ANALYTIC_FLOOR = 1e-14;
//: 简并簇判据：相邻参考本征值差 ≤ 此值即视为同一简并子空间（黄金数据的简并簇实测差 ~1e-16，
//: 其余用例最小间隙 ≥ 3e-5，故 1e-6 干净地把两者分开）。
constexpr double CLUSTER_GAP = 1e-6;

// --- golden 数据（tools/gen_diagonalize_golden.py 生成，%.17g / 复数 re-im 对落盘）------------
// 参考是 Python `adm.scf.linear_algebra.diagonalize`。H/S 一并落盘，因为 evecs 的相位跨实现
// 不可比（本内核走 LAPACK zhegv/zheev），只能用相位无关判据（残差 / S-正交归一 / 子空间投影器）。
struct Golden {
    std::size_t dimension = 0;
    bool with_overlap = false;
    std::vector<Complex> hamiltonian; // [dimension²] 行主序
    std::vector<Complex> overlap;     // [dimension²]（with_overlap 时）
    std::vector<double> evals;        // [dimension]
    std::vector<Complex> evecs;       // [dimension²] 行主序，列 j = 第 j 个本征矢
};

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/diagonalize/" + name + ".txt";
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
    auto read_double_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    auto read_complex_list = [&read_double](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = read_double();
            const double imaginary = read_double();
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "n") {
                golden.dimension = read_size();
            } else if (key == "has_s") {
                golden.with_overlap = read_size() != 0;
            } else if (key == "h") {
                golden.hamiltonian = read_complex_list(read_size());
            } else if (key == "s") {
                golden.overlap = read_complex_list(read_size());
            } else if (key == "evals") {
                golden.evals = read_double_list(read_size());
            } else if (key == "evecs") {
                golden.evecs = read_complex_list(read_size());
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    const std::size_t matrix_size = golden.dimension * golden.dimension;
    if (golden.hamiltonian.size() != matrix_size || golden.evals.size() != golden.dimension ||
        golden.evecs.size() != matrix_size) {
        return false;
    }
    return golden.overlap.empty() || golden.overlap.size() == matrix_size;
}

//: 调用方预分配的复用工作区（ADR-0019）：尺寸只由 diagonalize_*_size 决定，调用方不猜。
struct Workspace {
    std::vector<Complex> work;
    std::vector<double> real_work;
    explicit Workspace(std::size_t dim)
        : work(adm::diagonalize_work_size(dim)), real_work(adm::diagonalize_real_work_size(dim)) {}
};

adm::DiagonalizeStatus call_diagonalize(const std::vector<Complex>& hamiltonian,
                                        const std::vector<Complex>& overlap,
                                        std::vector<double>& evals, std::vector<Complex>& evecs,
                                        Workspace& workspace) {
    return adm::diagonalize(hamiltonian, overlap, evals, evecs, workspace.work,
                            workspace.real_work);
}

//: S = I 时度量就是单位阵（Python 参考的 `s is None` 分支同一语义）。
std::vector<Complex> metric_matrix(const Golden& golden) {
    if (golden.with_overlap) {
        return golden.overlap;
    }
    std::vector<Complex> identity(golden.dimension * golden.dimension, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < golden.dimension; ++i) {
        identity[i * golden.dimension + i] = Complex(1.0, 0.0);
    }
    return identity;
}

double entry_deviation(std::span<const double> tested, std::span<const double> reference) {
    double worst = 0.0;
    for (std::size_t index = 0; index < tested.size(); ++index) {
        worst = std::max(worst, std::abs(tested[index] - reference[index]));
    }
    return worst;
}

//: 参考量级（house norm）：至少 1，避免小 expect 把相对 allowance 压到机器 eps 以下。
double reference_scale(std::span<const double> reference) {
    double scale = 1.0;
    for (const double value : reference) {
        scale = std::max(scale, std::abs(value));
    }
    return scale;
}

//: `‖E† S E − I‖_∞`：S-正交归一（S = I 时退化为普通正交归一）。
double orthonormality_deviation(std::size_t dim, std::span<const Complex> metric,
                                std::span<const Complex> evecs) {
    double worst = 0.0;
    for (std::size_t column = 0; column < dim; ++column) {
        for (std::size_t other = 0; other < dim; ++other) {
            Complex sum(0.0, 0.0);
            for (std::size_t row = 0; row < dim; ++row) {
                for (std::size_t inner = 0; inner < dim; ++inner) {
                    sum += std::conj(evecs[row * dim + column]) * metric[row * dim + inner] *
                           evecs[inner * dim + other];
                }
            }
            const double expected = column == other ? 1.0 : 0.0;
            worst = std::max(worst, std::abs(sum - Complex(expected, 0.0)));
        }
    }
    return worst;
}

//: 逐列残差 `max_j ‖H·c_j − ε_j·S·c_j‖_∞`：相位与简并旋转都不变，故是 evecs 的主判据。
double column_residual(std::size_t dim, std::span<const Complex> hamiltonian,
                       std::span<const Complex> metric, std::span<const double> evals,
                       std::span<const Complex> evecs) {
    double worst = 0.0;
    for (std::size_t column = 0; column < dim; ++column) {
        for (std::size_t row = 0; row < dim; ++row) {
            Complex applied(0.0, 0.0);
            Complex applied_overlap(0.0, 0.0);
            for (std::size_t inner = 0; inner < dim; ++inner) {
                applied += hamiltonian[row * dim + inner] * evecs[inner * dim + column];
                applied_overlap += metric[row * dim + inner] * evecs[inner * dim + column];
            }
            worst = std::max(worst, std::abs(applied - applied_overlap * evals[column]));
        }
    }
    return worst;
}

//: 简并簇的 S-正交投影器 `P = Σ_{j∈簇} c_j (S c_j)†`（P² = P、P c_j = c_j）。簇内本征矢可任意
//: 旋转、逐矢可带任意相位，而 P 唯一 ⇒ 这是「evecs 与 Python 一致」的相位/简并双不变的表述。
std::vector<Complex> cluster_projector(std::size_t dim, std::span<const Complex> metric,
                                       std::span<const Complex> evecs, std::size_t first,
                                       std::size_t last) {
    std::vector<Complex> projector(dim * dim, Complex(0.0, 0.0));
    std::vector<Complex> applied(dim);
    for (std::size_t column = first; column < last; ++column) {
        for (std::size_t row = 0; row < dim; ++row) {
            Complex sum(0.0, 0.0);
            for (std::size_t inner = 0; inner < dim; ++inner) {
                sum += metric[row * dim + inner] * evecs[inner * dim + column];
            }
            applied[row] = sum;
        }
        for (std::size_t row = 0; row < dim; ++row) {
            for (std::size_t other = 0; other < dim; ++other) {
                const Complex conjugate = std::conj(applied[other]);
                projector[row * dim + other] += evecs[row * dim + column] * conjugate;
            }
        }
    }
    return projector;
}

double projector_deviation(std::size_t dim, std::span<const Complex> metric,
                           std::span<const double> reference_evals,
                           std::span<const Complex> reference_evecs,
                           std::span<const Complex> evecs) {
    double worst = 0.0;
    std::size_t first = 0;
    while (first < dim) {
        std::size_t last = first + 1;
        while (last < dim && reference_evals[last] - reference_evals[last - 1] <= CLUSTER_GAP) {
            ++last;
        }
        const std::vector<Complex> expected =
            cluster_projector(dim, metric, reference_evecs, first, last);
        const std::vector<Complex> tested = cluster_projector(dim, metric, evecs, first, last);
        for (std::size_t index = 0; index < expected.size(); ++index) {
            worst = std::max(worst, std::abs(expected[index] - tested[index]));
        }
        first = last;
    }
    return worst;
}

// --- 对 Python 参考的逐用例对照（golden，覆盖维数阶梯 / S=I / 广义 / 病态 S / 简并）----------
constexpr const char* GOLDEN_CASES[] = {
    "n1_standard",          "n1_general",     "n2_standard", "n5_standard",
    "n20_standard",         "n10_general",    "n40_general", "n5_degenerate",
    "n5_degenerate_scaled", "n10_degenerate", "n10_illcond", "n20_illcond",
};

TEST(LinearAlgebraDiagonalize, GoldenSpectrumMatchesPython) {
    for (const char* name : GOLDEN_CASES) {
        SCOPED_TRACE(name);
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden))
            << "golden 缺失或格式不符: " << golden_path(name);

        Workspace workspace(golden.dimension);
        std::vector<double> evals(golden.dimension, 0.0);
        std::vector<Complex> evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));
        ASSERT_EQ(call_diagonalize(golden.hamiltonian, golden.overlap, evals, evecs, workspace),
                  adm::DiagonalizeStatus::OK);

        // evals 升序（LAPACK 固有顺序，调用方直接当 ε_1 ≤ … ≤ ε_n 用）。
        EXPECT_TRUE(std::is_sorted(evals.begin(), evals.end())) << "evals 未升序";

        const std::vector<Complex> metric = metric_matrix(golden);
        const double golden_tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
        // 本征值 O(1e0-1e2) 且简并敏感 ⇒ 按 |expect| 相对化；evec 的三种相位无关判据
        // 仍按原形态（残差 / S-正交归一 / 子空间投影器），只把绝对界按 house norm 归一。
        EXPECT_LE(entry_deviation(evals, golden.evals),
                  golden_tol * reference_scale(golden.evals) + GOLDEN_FLOOR)
            << "对 Python 本征值超差";
        EXPECT_LE(orthonormality_deviation(golden.dimension, metric, evecs),
                  golden_tol + GOLDEN_FLOOR)
            << "evecs 未 S-正交归一";
        EXPECT_LE(column_residual(golden.dimension, golden.hamiltonian, metric, evals, evecs),
                  golden_tol + GOLDEN_FLOOR)
            << "逐列残差 H·c_j − ε_j·S·c_j 超差";
        EXPECT_LE(projector_deviation(golden.dimension, metric, golden.evals, golden.evecs, evecs),
                  golden_tol + GOLDEN_FLOOR)
            << "简并子空间投影器与 Python 不一致";

        // S = I 时 S-正交归一退化为普通正交归一（标准厄米本征），显式钉住这条退化关系。
        if (!golden.with_overlap) {
            const std::vector<Complex> identity = metric_matrix(golden);
            EXPECT_LE(orthonormality_deviation(golden.dimension, identity, evecs),
                      golden_tol + GOLDEN_FLOOR);
        }
    }
}

// --- 解析参考（不经 golden）：对角 H/S 的广义问题、标量×I 的简并保持 --------------------------
TEST(LinearAlgebraDiagonalize, DiagonalMatricesGiveRatioSpectrum) {
    // H = diag(3, −2, 0.5)、S = diag(2, 4, 0.25) ⇒ ε_i = H_ii / S_ii（广义问题的解析解）。
    const std::size_t dim = 3;
    const double hamiltonian_diagonal[dim] = {3.0, -2.0, 0.5};
    const double overlap_diagonal[dim] = {2.0, 4.0, 0.25};
    std::vector<Complex> hamiltonian(dim * dim, Complex(0.0, 0.0));
    std::vector<Complex> overlap(dim * dim, Complex(0.0, 0.0));
    std::vector<double> expected(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        hamiltonian[i * dim + i] = Complex(hamiltonian_diagonal[i], 0.0);
        overlap[i * dim + i] = Complex(overlap_diagonal[i], 0.0);
        expected[i] = hamiltonian_diagonal[i] / overlap_diagonal[i];
    }
    std::sort(expected.begin(), expected.end());

    Workspace workspace(dim);
    std::vector<double> evals(dim, 0.0);
    std::vector<Complex> evecs(dim * dim, Complex(0.0, 0.0));
    ASSERT_EQ(call_diagonalize(hamiltonian, overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::OK);
    const double analytic_tol = adm_test::select_tol(ANALYTIC_SERIAL_TOL, ANALYTIC_MPI_TOL);
    EXPECT_LE(entry_deviation(evals, expected),
              analytic_tol * reference_scale(expected) + ANALYTIC_FLOOR);
    EXPECT_LE(orthonormality_deviation(dim, overlap, evecs), analytic_tol + ANALYTIC_FLOOR);
}

TEST(LinearAlgebraDiagonalize, ScaledIdentityOverlapPreservesDegeneracy) {
    // H = 2.5·I、S = 2·I ⇒ H c = ε S c 的每个方向都是本征矢，ε ≡ 2.5/2 = 1.25（精确简并）。
    const std::size_t dim = 4;
    const double hamiltonian_diagonal = 2.5;
    const double overlap_diagonal = 2.0;
    std::vector<Complex> hamiltonian(dim * dim, Complex(0.0, 0.0));
    std::vector<Complex> overlap(dim * dim, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < dim; ++i) {
        hamiltonian[i * dim + i] = Complex(hamiltonian_diagonal, 0.0);
        overlap[i * dim + i] = Complex(overlap_diagonal, 0.0);
    }
    Workspace workspace(dim);
    std::vector<double> evals(dim, 0.0);
    std::vector<Complex> evecs(dim * dim, Complex(0.0, 0.0));
    ASSERT_EQ(call_diagonalize(hamiltonian, overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::OK);
    const double analytic_tol = adm_test::select_tol(ANALYTIC_SERIAL_TOL, ANALYTIC_MPI_TOL);
    const std::vector<double> expected(dim, hamiltonian_diagonal / overlap_diagonal);
    EXPECT_LE(entry_deviation(evals, expected),
              analytic_tol * reference_scale(expected) + ANALYTIC_FLOOR);
    EXPECT_LE(orthonormality_deviation(dim, overlap, evecs), analytic_tol + ANALYTIC_FLOOR);

    // 同一 H 走标准路径（S = I）⇒ ε ≡ 2.5：钉住「S=I 退化标准厄米本征」这条分支。
    const std::vector<Complex> no_overlap;
    ASSERT_EQ(call_diagonalize(hamiltonian, no_overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::OK);
    const std::vector<double> standard_expected(dim, hamiltonian_diagonal);
    EXPECT_LE(entry_deviation(evals, standard_expected),
              analytic_tol * reference_scale(standard_expected) + ANALYTIC_FLOOR);
}

// --- 正定护栏（Python 参考同语义：`ValueError("overlap matrix is not positive definite")`）----
TEST(LinearAlgebraDiagonalize, NonPositiveDefiniteOverlapIsReported) {
    const std::size_t dim = 4;
    std::vector<Complex> hamiltonian(dim * dim, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
            hamiltonian[i * dim + j] = Complex(
                0.1 * static_cast<double>(i + 1) * static_cast<double>(j + 1), i == j ? 0.0 : 0.05);
        }
        hamiltonian[i * dim + i] += Complex(1.0, 0.0);
    }
    Workspace workspace(dim);
    std::vector<double> evals(dim, 0.0);
    std::vector<Complex> evecs(dim * dim, Complex(0.0, 0.0));

    // ① 明显不定（含负本征值 −0.5）；
    // ② 恰好奇异（对角上有一个 0 主元）；
    // ③ 半正定但秩亏（rank-1 外积，本征值含 −1e-16 量级的舍入负值）。
    std::vector<std::vector<Complex>> non_positive_definite;
    std::vector<Complex> indefinite(dim * dim, Complex(0.0, 0.0));
    indefinite[0] = Complex(1.0, 0.0);
    indefinite[1 * dim + 1] = Complex(-0.5, 0.0);
    indefinite[2 * dim + 2] = Complex(2.0, 0.0);
    indefinite[3 * dim + 3] = Complex(1.0, 0.0);
    non_positive_definite.push_back(indefinite);

    std::vector<Complex> singular(dim * dim, Complex(0.0, 0.0));
    singular[0] = Complex(1.0, 0.0);
    singular[2 * dim + 2] = Complex(2.0, 0.0);
    singular[3 * dim + 3] = Complex(1.0, 0.0);
    non_positive_definite.push_back(singular);

    std::vector<Complex> rank_one(dim * dim, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
            rank_one[i * dim + j] = Complex(1.0 / static_cast<double>(dim), 0.0);
        }
    }
    non_positive_definite.push_back(rank_one);

    for (const std::vector<Complex>& bad_overlap : non_positive_definite) {
        EXPECT_EQ(call_diagonalize(hamiltonian, bad_overlap, evals, evecs, workspace),
                  adm::DiagonalizeStatus::NOT_POSITIVE_DEFINITE);
    }
}

// --- 形状守卫（Python 参考同语义：H 非方阵 / S 形状不符 → ValueError）------------------------
TEST(LinearAlgebraDiagonalize, ShapeGuardsAreReported) {
    const std::size_t dim = 3;
    std::vector<Complex> hamiltonian(dim * dim, Complex(0.0, 0.0));
    std::vector<Complex> overlap(dim * dim, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < dim; ++i) {
        hamiltonian[i * dim + i] = Complex(1.0 + static_cast<double>(i), 0.0);
        overlap[i * dim + i] = Complex(1.0, 0.0);
    }
    Workspace workspace(dim + 1);
    std::vector<double> evals(dim, 0.0);
    std::vector<Complex> evecs(dim * dim, Complex(0.0, 0.0));

    // H 长度 ≠ n·n（既抓「少一个元素」也抓「多一个元素」）。
    std::vector<Complex> short_hamiltonian(hamiltonian.begin(), hamiltonian.end() - 1);
    std::vector<Complex> long_hamiltonian = hamiltonian;
    long_hamiltonian.push_back(Complex(0.0, 0.0));
    EXPECT_EQ(call_diagonalize(short_hamiltonian, overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::BAD_SHAPE);
    EXPECT_EQ(call_diagonalize(long_hamiltonian, overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::BAD_SHAPE);

    // S 非空但长度 ≠ n·n。
    std::vector<Complex> short_overlap(overlap.begin(), overlap.end() - 1);
    EXPECT_EQ(call_diagonalize(hamiltonian, short_overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::BAD_SHAPE);

    // evecs 输出长度 ≠ n·n。
    std::vector<Complex> short_evecs(dim * dim - 1, Complex(0.0, 0.0));
    EXPECT_EQ(call_diagonalize(hamiltonian, overlap, evals, short_evecs, workspace),
              adm::DiagonalizeStatus::BAD_SHAPE);

    // 空问题（n = 0）是合法 no-op，不是形状错误。
    std::vector<Complex> empty_matrix;
    std::vector<double> empty_evals;
    std::vector<Complex> empty_evecs;
    EXPECT_EQ(call_diagonalize(empty_matrix, empty_matrix, empty_evals, empty_evecs, workspace),
              adm::DiagonalizeStatus::OK);
}

// --- 厄米「只读上三角」（LAPACK uplo='U'，与 numpy eigh 同一条约定）---------------------------
TEST(LinearAlgebraDiagonalize, OnlyUpperTriangleIsRead) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("n10_general"), golden));
    Workspace workspace(golden.dimension);
    std::vector<double> reference_evals(golden.dimension, 0.0);
    std::vector<Complex> reference_evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));
    ASSERT_EQ(call_diagonalize(golden.hamiltonian, golden.overlap, reference_evals, reference_evecs,
                               workspace),
              adm::DiagonalizeStatus::OK);

    // 严格下三角塞垃圾 + 对角元塞虚部：上三角（厄米信息的唯一来源）不变，结果须**逐位**不变。
    std::vector<Complex> dirty_hamiltonian = golden.hamiltonian;
    std::vector<Complex> dirty_overlap = golden.overlap;
    for (std::size_t i = 0; i < golden.dimension; ++i) {
        dirty_hamiltonian[i * golden.dimension + i] += Complex(0.0, 0.7);
        dirty_overlap[i * golden.dimension + i] += Complex(0.0, -0.3);
        for (std::size_t j = 0; j < i; ++j) {
            dirty_hamiltonian[i * golden.dimension + j] = Complex(1e3, -1e3);
            dirty_overlap[i * golden.dimension + j] = Complex(-1e3, 1e3);
        }
    }
    std::vector<double> dirty_evals(golden.dimension, 0.0);
    std::vector<Complex> dirty_evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));
    ASSERT_EQ(
        call_diagonalize(dirty_hamiltonian, dirty_overlap, dirty_evals, dirty_evecs, workspace),
        adm::DiagonalizeStatus::OK);
    EXPECT_EQ(dirty_evals, reference_evals) << "下三角/对角虚部被读进了谱";
    EXPECT_EQ(dirty_evecs, reference_evecs) << "下三角/对角虚部被读进了本征矢";
}

// --- 工作区（ADR-0019）：零分配 + 复用与新鲜分配逐位一致（哨兵）-------------------------------
TEST(LinearAlgebraDiagonalize, KernelDoesNotAllocate) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("n20_illcond"), golden));
    Workspace workspace(golden.dimension);
    std::vector<double> evals(golden.dimension, 0.0);
    std::vector<Complex> evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));

    adm::DiagonalizeStatus status = adm::DiagonalizeStatus::BAD_SHAPE;
    {
        AllocationProbe probe;
        status = adm::diagonalize(golden.hamiltonian, golden.overlap, evals, evecs, workspace.work,
                                  workspace.real_work);
        EXPECT_EQ(probe.count(), 0U) << "diagonalize 在热路径上分配了内存（违 ADR-0019）";
    }
    EXPECT_EQ(status, adm::DiagonalizeStatus::OK);
}

TEST(LinearAlgebraDiagonalize, WorkReuseIsBitwiseStableAndContentsIrrelevant) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("n20_illcond"), golden));

    // 基准：新鲜分配（值初始化）的工作区。
    Workspace fresh(golden.dimension);
    std::vector<double> fresh_evals(golden.dimension, 0.0);
    std::vector<Complex> fresh_evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));
    ASSERT_EQ(call_diagonalize(golden.hamiltonian, golden.overlap, fresh_evals, fresh_evecs, fresh),
              adm::DiagonalizeStatus::OK);

    // 哨兵：把同一块工作区全灌成两种不同的脏值，结果须与新鲜分配**逐位**一致——这同时证明
    // ① 工作区可跨调用复用 ② 内核不读工作区的旧内容（每次都干净地整块重写）。
    const Complex dirty_values[2] = {Complex(1e18, -1e18), Complex(-7e17, 3e17)};
    const double dirty_real_values[2] = {-3e18, 5e17};
    for (std::size_t variant = 0; variant < 2; ++variant) {
        Workspace reused(golden.dimension);
        std::fill(reused.work.begin(), reused.work.end(), dirty_values[variant]);
        std::fill(reused.real_work.begin(), reused.real_work.end(), dirty_real_values[variant]);
        std::vector<double> evals(golden.dimension, 0.0);
        std::vector<Complex> evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));
        ASSERT_EQ(call_diagonalize(golden.hamiltonian, golden.overlap, evals, evecs, reused),
                  adm::DiagonalizeStatus::OK);
        EXPECT_EQ(evals, fresh_evals) << "复用工作区的 evals 与新鲜分配不一致";
        EXPECT_EQ(evecs, fresh_evecs) << "复用工作区的 evecs 与新鲜分配不一致";
    }
}

TEST(LinearAlgebraDiagonalize, WorkspaceSizesAreMonotoneAndSufficient) {
    // 尺寸 helper 是调用方唯一的预分配依据：只需保证下界（LAPACK 文档要求）与单调性，
    // 具体布局是内核实现细节，测试不钉死公式。
    for (std::size_t dim = 1; dim <= 40; ++dim) {
        EXPECT_GE(adm::diagonalize_work_size(dim), dim * dim);
        EXPECT_GE(adm::diagonalize_work_size(dim), 2 * dim - 1);
        EXPECT_GE(adm::diagonalize_real_work_size(dim), 3 * dim - 2);
        if (dim > 1) {
            EXPECT_GE(adm::diagonalize_work_size(dim), adm::diagonalize_work_size(dim - 1));
            EXPECT_GE(adm::diagonalize_real_work_size(dim),
                      adm::diagonalize_real_work_size(dim - 1));
        }
    }
    // 恰好按 helper 给的最小尺寸分配也必须能算（n = 40 的广义问题，最小工作区）。
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("n40_general"), golden));
    Workspace workspace(golden.dimension);
    ASSERT_EQ(workspace.work.size(), adm::diagonalize_work_size(golden.dimension));
    ASSERT_EQ(workspace.real_work.size(), adm::diagonalize_real_work_size(golden.dimension));
    std::vector<double> evals(golden.dimension, 0.0);
    std::vector<Complex> evecs(golden.dimension * golden.dimension, Complex(0.0, 0.0));
    EXPECT_EQ(call_diagonalize(golden.hamiltonian, golden.overlap, evals, evecs, workspace),
              adm::DiagonalizeStatus::OK);
}

} // namespace
