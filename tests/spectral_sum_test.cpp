#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/pw/spectral_sum.h"

// wave-21/W4（ADR-0063 D3、ADR-0060 D2/D10/D11）：任意点集谱求和核 ψ(r)=Σ_G ψ_G·e^{iG·r}。
//
// 参照独立性：测试侧**不用** std::exp(complex) 的内建路径，而是手算 cos/sin 相位 +
// 显式复数乘法 `(ar·pr − ai·pi) + i(ar·pi + ai·pr)` 的朴素三重循环（与核的分块/顺序累加
// 不同实现路径），因此相位符号错、漏项、布局错（result[b·n+p]）或分块边界错都会立刻显现。
// 单 G 平面波锚点用解析式 c·e^{iG·r}，多 G 小例用手算值（见用例注释）。
namespace {

using Complex = std::complex<double>;

//: 一圈弧度（避免 M_PI 的 _USE_MATH_DEFINES 平台差异）。
constexpr double TURN_RADIANS = 6.283185307179586476925286766559;

// 确定性伪随机源（线性同余；不用 <random> 以免平台分布差异）。
struct UniformSource {
    std::uint64_t state = 0x20261219ULL;

    double next(double lower, double upper) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double unit = static_cast<double>(state >> 11U) * (1.0 / 9007199254740992.0);
        return lower + (upper - lower) * unit;
    }
};

// 测试侧独立朴素参照：result[b·npoints + p] = Σ_g c[b,g]·(cos(phase_angle) + i·sin(phase_angle))，
// 手写复数乘法（与核的 std::exp + operator* 路径不同）。
Complex naive_direct_sum(std::span<const Complex> coefficients, std::size_t ng,
                         std::span<const double> g_vectors, std::span<const double> points,
                         std::size_t band, std::size_t point) {
    const double point_x = points[3U * point];
    const double point_y = points[3U * point + 1U];
    const double point_z = points[3U * point + 2U];
    double sum_real = 0.0;
    double sum_imaginary = 0.0;
    for (std::size_t g = 0; g < ng; ++g) {
        const double phase_angle = g_vectors[3U * g] * point_x + g_vectors[3U * g + 1U] * point_y +
                                   g_vectors[3U * g + 2U] * point_z;
        const double phase_real = std::cos(phase_angle);
        const double phase_imaginary = std::sin(phase_angle);
        const Complex coefficient = coefficients[band * ng + g];
        sum_real += coefficient.real() * phase_real - coefficient.imag() * phase_imaginary;
        sum_imaginary += coefficient.real() * phase_imaginary + coefficient.imag() * phase_real;
    }
    return Complex(sum_real, sum_imaginary);
}

// 逐元素比较：相对误差以该行 Σ_g |c| 为尺度（空和/零行退化为绝对 1）。
double max_relative_error(std::span<const Complex> actual, std::span<const Complex> expected,
                          std::span<const Complex> coefficients, std::size_t nbands, std::size_t ng,
                          std::size_t npoints) {
    double worst = 0.0;
    for (std::size_t band = 0; band < nbands; ++band) {
        double scale = 0.0;
        for (std::size_t g = 0; g < ng; ++g) {
            scale += std::abs(coefficients[band * ng + g]);
        }
        scale = std::max(1.0, scale);
        for (std::size_t point = 0; point < npoints; ++point) {
            const std::size_t index = band * npoints + point;
            worst = std::max(worst, std::abs(actual[index] - expected[index]) / scale);
        }
    }
    return worst;
}

// FNV-1a 64 位摘要（按位比较输出字节，供外部 OMP_NUM_THREADS=1/2/4 子进程对照）。
std::uint64_t digest_of(std::span<const Complex> values) {
    std::uint64_t digest_value = 1469598103934665603ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (std::size_t index = 0; index < values.size() * sizeof(Complex); ++index) {
        digest_value ^= bytes[index];
        digest_value *= 1099511628211ULL;
    }
    return digest_value;
}

std::span<const Complex> as_span(const std::vector<Complex>& values) {
    return std::span<const Complex>(values);
}

std::span<Complex> as_span(std::vector<Complex>& values) {
    return std::span<Complex>(values);
}

std::span<const double> as_span(const std::vector<double>& values) {
    return std::span<const double>(values);
}

// 确定性随机问题：coefficients (nbands, ng)、g_vectors (ng, 3)（Bohr⁻¹）、points (n, 3)。
struct RandomProblem {
    std::size_t nbands;
    std::size_t ng;
    std::size_t npoints;
    std::vector<Complex> coefficients;
    std::vector<double> g_vectors;
    std::vector<double> points;

    RandomProblem(std::size_t bands, std::size_t vectors, std::size_t targets)
        : nbands(bands), ng(vectors), npoints(targets) {
        UniformSource source;
        coefficients.resize(nbands * ng);
        for (Complex& value : coefficients) {
            value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
        }
        g_vectors.resize(3U * ng);
        for (double& value : g_vectors) {
            value = source.next(-2.0, 2.0);
        }
        points.resize(3U * npoints);
        for (double& value : points) {
            value = source.next(-3.0, 3.0);
        }
    }
};

} // namespace

TEST(SpectralSumTest, SinglePlaneWaveIsExact) {
    // 单 G 平面波：ψ_b(r) = c_b·e^{iG·r}（无 1/√Ω 的裸和）。解析参照 + 相位符号锚点。
    const std::vector<double> g_vectors = {0.4, -0.8, 1.3};
    const std::vector<Complex> coefficients = {Complex(1.0, 0.0), Complex(0.5, -0.25)};
    // 原点（相位 = 1）、沿 x 的 π/2 相位点、一般点。
    const std::vector<double> points = {
        0.0, 0.0, 0.0, 1.2, -0.5, 0.3, 2.0, 0.0, -1.0, -0.7, 0.9, 0.2,
    };
    const std::size_t nbands = 2U;
    const std::size_t ng = 1U;
    const std::size_t npoints = 4U;
    std::vector<Complex> results(nbands * npoints, Complex(-7.0, 9.0));
    adm::spectral_sum(as_span(coefficients), nbands, ng, as_span(g_vectors), as_span(points),
                      npoints, as_span(results));
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t point = 0; point < npoints; ++point) {
            const double phase_angle = g_vectors[0] * points[3U * point] +
                                       g_vectors[1] * points[3U * point + 1U] +
                                       g_vectors[2] * points[3U * point + 2U];
            const Complex expected =
                coefficients[band] * Complex(std::cos(phase_angle), std::sin(phase_angle));
            const Complex value = results[band * npoints + point];
            EXPECT_NEAR(value.real(), expected.real(), 1e-14);
            EXPECT_NEAR(value.imag(), expected.imag(), 1e-14);
        }
    }
    // 原点相位 = 1 ⇒ 结果 = 系数（逐位等于系数，零相位）。
    EXPECT_EQ(results[0], coefficients[0]);
    EXPECT_EQ(results[npoints], coefficients[1]);

    // 相位符号锚点：exp(+i·(π/2)) = +i（若核错用 −i 会得到 −i，校验立刻红）。
    const double quarter_turn = TURN_RADIANS / 4.0;
    const std::vector<double> sign_g = {quarter_turn, 0.0, 0.0};
    const std::vector<double> sign_point = {1.0, 0.0, 0.0};
    const std::vector<Complex> sign_coefficient = {Complex(1.0, 0.0)};
    std::vector<Complex> sign_result(1, Complex(0.0, 0.0));
    adm::spectral_sum(as_span(sign_coefficient), 1U, 1U, as_span(sign_g), as_span(sign_point), 1U,
                      as_span(sign_result));
    EXPECT_NEAR(sign_result[0].real(), 0.0, 1e-14);
    EXPECT_NEAR(sign_result[0].imag(), 1.0, 1e-14);
}

TEST(SpectralSumTest, MultiGHandComputedSmallExample) {
    // 手算小例：G = {(0,0,0), (1,0,0)}，两带、两点 r0 = (π/2, 0, 0)、r1 = (0, 0, 0)。
    //   r0 相位 = (1, i)：band0 = (2−i) + (0.5+0.25i)·i = 1.75 − 0.5i；band1 = (1+i) + (−2i)·i = 3
    //   + i； r1 相位 = (1, 1)：band0 = 2.5 − 0.75i；band1 = 1 − i。
    const double quarter_turn = TURN_RADIANS / 4.0;
    const std::vector<double> g_vectors = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const std::vector<Complex> coefficients = {Complex(2.0, -1.0), Complex(0.5, 0.25),
                                               Complex(1.0, 1.0), Complex(0.0, -2.0)};
    const std::vector<double> points = {quarter_turn, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::size_t nbands = 2U;
    const std::size_t ng = 2U;
    const std::size_t npoints = 2U;
    std::vector<Complex> results(nbands * npoints, Complex(-7.0, 9.0));
    adm::spectral_sum(as_span(coefficients), nbands, ng, as_span(g_vectors), as_span(points),
                      npoints, as_span(results));
    // 布局契约：result[b·npoints + p]。
    const std::vector<Complex> expected = {Complex(1.75, -0.5), Complex(2.5, -0.75),
                                           Complex(3.0, 1.0), Complex(1.0, -1.0)};
    for (std::size_t index = 0; index < expected.size(); ++index) {
        EXPECT_NEAR(results[index].real(), expected[index].real(), 1e-14) << "index=" << index;
        EXPECT_NEAR(results[index].imag(), expected[index].imag(), 1e-14) << "index=" << index;
    }
}

TEST(SpectralSumTest, MatchesNaiveDirectSumOnRandomProblem) {
    // 与测试侧独立朴素求和对照（容差：相对行尺度 1e-12；实测 ~1e-15 量级）。
    const RandomProblem problem(3U, 37U, 11U);
    std::vector<Complex> results(problem.nbands * problem.npoints, Complex(-7.0, 9.0));
    adm::spectral_sum(as_span(problem.coefficients), problem.nbands, problem.ng,
                      as_span(problem.g_vectors), as_span(problem.points), problem.npoints,
                      as_span(results));
    std::vector<Complex> expected(problem.nbands * problem.npoints);
    for (std::size_t band = 0; band < problem.nbands; ++band) {
        for (std::size_t point = 0; point < problem.npoints; ++point) {
            expected[band * problem.npoints + point] =
                naive_direct_sum(as_span(problem.coefficients), problem.ng,
                                 as_span(problem.g_vectors), as_span(problem.points), band, point);
        }
    }
    const double worst =
        max_relative_error(as_span(results), as_span(expected), as_span(problem.coefficients),
                           problem.nbands, problem.ng, problem.npoints);
    EXPECT_LT(worst, 1e-12);
    std::printf("SPECTRAL_SUM_NAIVE_REL_ERROR %.6e\n", worst);
}

TEST(SpectralSumTest, EmptyBatchesAndZeroGAreWellDefined) {
    const std::vector<double> g_vectors = {0.5, 0.0, 0.0, 0.0, -0.25, 0.75};
    const std::vector<Complex> coefficients = {Complex(1.0, 2.0), Complex(3.0, -4.0)};
    const std::vector<double> points = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, -1.0, 0.5, 0.25};

    // nbands = 0：空批（results 空），no-op。
    std::vector<Complex> empty_results;
    EXPECT_NO_THROW(adm::spectral_sum(std::span<const Complex>(), 0U, 2U, as_span(g_vectors),
                                      as_span(points), 3U, std::span<Complex>()));
    // npoints = 0：空批（results 空），no-op。
    EXPECT_NO_THROW(adm::spectral_sum(as_span(coefficients), 1U, 2U, as_span(g_vectors),
                                      std::span<const double>(), 0U, std::span<Complex>()));
    // 全零维度：三空表 + 空 results。
    EXPECT_NO_THROW(adm::spectral_sum(std::span<const Complex>(), 0U, 0U, std::span<const double>(),
                                      std::span<const double>(), 0U, std::span<Complex>()));
    // ng = 0：空和 ⇒ 输出显式写 0+0i（先毒化输出，确认被覆盖成精确零）。
    std::vector<Complex> zero_results(2U * 3U, Complex(-7.0, 9.0));
    adm::spectral_sum(std::span<const Complex>(), 2U, 0U, std::span<const double>(),
                      as_span(points), 3U, as_span(zero_results));
    for (const Complex value : zero_results) {
        EXPECT_EQ(value, Complex(0.0, 0.0));
    }
}

TEST(SpectralSumTest, ChunkBoundaryCrossingMatchesReference) {
    // 分块边界正确性：ng = 20000 时块点数上限 ≤ CHUNK_ELEMENTS/ng = 100（单线程最坏情况），
    // 故 npoints = 120 必然跨 ≥ 1 个块边界（任意线程数下块数 ≥ 2）；逐点对照朴素参照。
    const std::size_t ng = 20000U;
    const std::size_t nbands = 2U;
    const std::size_t npoints = 120U;
    RandomProblem problem(nbands, ng, npoints);
    std::vector<Complex> results(nbands * npoints, Complex(-7.0, 9.0));
    adm::spectral_sum(as_span(problem.coefficients), nbands, ng, as_span(problem.g_vectors),
                      as_span(problem.points), npoints, as_span(results));
    std::vector<Complex> expected(nbands * npoints);
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t point = 0; point < npoints; ++point) {
            expected[band * npoints + point] =
                naive_direct_sum(as_span(problem.coefficients), ng, as_span(problem.g_vectors),
                                 as_span(problem.points), band, point);
        }
    }
    const double worst = max_relative_error(as_span(results), as_span(expected),
                                            as_span(problem.coefficients), nbands, ng, npoints);
    EXPECT_LT(worst, 1e-11);
    // 跨块两侧都非平凡（防「只算第一块 / 尾部漏算」被测不出来）。
    double magnitude_sum = 0.0;
    for (const Complex value : results) {
        magnitude_sum += std::abs(value);
    }
    EXPECT_GT(magnitude_sum, 1.0);
    EXPECT_GT(std::abs(results[nbands * npoints - 1U]), 1e-6);
}

TEST(SpectralSumTest, RejectsInvalidShapes) {
    const RandomProblem problem(2U, 3U, 4U);
    std::vector<Complex> results(problem.nbands * problem.npoints);
    // coefficients 长 ≠ nbands·ng。
    EXPECT_THROW(adm::spectral_sum(as_span(problem.coefficients), 2U, 4U,
                                   as_span(problem.g_vectors), as_span(problem.points), 4U,
                                   as_span(results)),
                 std::invalid_argument);
    // g_vectors 长 ≠ 3·ng（含非 3 倍数）。
    std::vector<double> short_g(problem.g_vectors.begin(), problem.g_vectors.end() - 1U);
    EXPECT_THROW(adm::spectral_sum(as_span(problem.coefficients), 2U, 3U, as_span(short_g),
                                   as_span(problem.points), 4U, as_span(results)),
                 std::invalid_argument);
    // points 长 ≠ 3·npoints。
    std::vector<double> short_points(problem.points.begin(), problem.points.end() - 2U);
    EXPECT_THROW(adm::spectral_sum(as_span(problem.coefficients), 2U, 3U,
                                   as_span(problem.g_vectors), as_span(short_points), 4U,
                                   as_span(results)),
                 std::invalid_argument);
    // results 长 ≠ nbands·npoints。
    std::vector<Complex> short_results(results.size() - 1U);
    EXPECT_THROW(adm::spectral_sum(as_span(problem.coefficients), 2U, 3U,
                                   as_span(problem.g_vectors), as_span(problem.points), 4U,
                                   as_span(short_results)),
                 std::invalid_argument);
    // 维度乘积溢出：显式拒绝而不是静默回绕。
    const std::size_t overflowing_dimension = std::numeric_limits<std::size_t>::max() / 2U + 1U;
    EXPECT_THROW(adm::spectral_sum(std::span<const Complex>(), overflowing_dimension, 2U,
                                   std::span<const double>(), std::span<const double>(), 1U,
                                   std::span<Complex>()),
                 std::invalid_argument);
}

TEST(SpectralSumTest, NonFiniteInputsPropagateNan) {
    // 分支闭合：坐标/G 矢量/系数含 NaN/±∞ 不抛异常，按浮点语义传播 NaN。
    const double notfinite = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const std::vector<double> g_vectors = {0.3, -0.4, 0.5, 1.1, 0.2, -0.6};
    const std::vector<Complex> coefficients = {Complex(1.0, -0.5), Complex(0.25, 0.75)};
    const std::vector<double> points = {
        0.5,       0.25, -0.75, // 有限点
        notfinite, 0.0,  0.0,   // 坐标 NaN
        infinity,  0.0,  0.0    // 坐标 ∞：cos(∞) = NaN
    };
    const std::size_t npoints = 3U;
    std::vector<Complex> results(1U * npoints, Complex(-7.0, 9.0));
    EXPECT_NO_THROW(adm::spectral_sum(as_span(coefficients), 1U, 2U, as_span(g_vectors),
                                      as_span(points), npoints, as_span(results)));
    EXPECT_TRUE(std::isfinite(results[0].real()) && std::isfinite(results[0].imag()));
    EXPECT_TRUE(std::isnan(results[1].real()) || std::isnan(results[1].imag()));
    EXPECT_TRUE(std::isnan(results[2].real()) || std::isnan(results[2].imag()));

    // G 矢量含 NaN ⇒ 所有点 NaN。
    std::vector<double> bad_g = g_vectors;
    bad_g[1] = notfinite;
    std::vector<Complex> bad_vector_results(npoints, Complex(-7.0, 9.0));
    EXPECT_NO_THROW(adm::spectral_sum(as_span(coefficients), 1U, 2U, as_span(bad_g),
                                      as_span(points), npoints, as_span(bad_vector_results)));
    EXPECT_TRUE(std::isnan(bad_vector_results[0].real()) ||
                std::isnan(bad_vector_results[0].imag()));

    // 系数含 NaN ⇒ 该带 NaN，另一带不受影响。
    const std::vector<Complex> bad_coefficients = {Complex(notfinite, 0.0), Complex(0.25, 0.75),
                                                   Complex(1.0, -0.5), Complex(0.25, 0.75)};
    const std::vector<double> finite_point = {0.5, 0.25, -0.75};
    std::vector<Complex> bad_band_results(2U, Complex(-7.0, 9.0));
    EXPECT_NO_THROW(adm::spectral_sum(as_span(bad_coefficients), 2U, 2U, as_span(g_vectors),
                                      as_span(finite_point), 1U, as_span(bad_band_results)));
    EXPECT_TRUE(std::isnan(bad_band_results[0].real()) || std::isnan(bad_band_results[0].imag()));
    EXPECT_TRUE(std::isfinite(bad_band_results[1].real()) &&
                std::isfinite(bad_band_results[1].imag()));
}

TEST(SpectralSumTest, RepeatedCallsAreBitwiseIdenticalAndDigest) {
    // 逐位确定性：同一输入重复调用逐位一致（核无状态、每点对 G 升序顺序归约）；打印摘要行
    // 供外部 OMP_NUM_THREADS=1/2/4 子进程对照（线程数由 OMP env 决定，核内无线程数形参）。
    const std::size_t ng = 4000U;
    const std::size_t nbands = 2U;
    const std::size_t npoints = 1500U;
    RandomProblem problem(nbands, ng, npoints);
    std::vector<Complex> reference(nbands * npoints, Complex(-7.0, 9.0));
    adm::spectral_sum(as_span(problem.coefficients), nbands, ng, as_span(problem.g_vectors),
                      as_span(problem.points), npoints, as_span(reference));
    for (std::size_t repeat = 0; repeat < 3U; ++repeat) {
        std::vector<Complex> results(nbands * npoints, Complex(-7.0, 9.0));
        adm::spectral_sum(as_span(problem.coefficients), nbands, ng, as_span(problem.g_vectors),
                          as_span(problem.points), npoints, as_span(results));
        ASSERT_EQ(std::memcmp(results.data(), reference.data(), results.size() * sizeof(Complex)),
                  0)
            << "repeat=" << repeat;
    }
    std::printf("SPECTRAL_SUM_DIGEST digest=%016llx\n",
                static_cast<unsigned long long>(digest_of(as_span(reference))));
    // 朴素参照交叉（防止「逐位一致但都不对」）：抽一个点对参照。
    const Complex expected =
        naive_direct_sum(as_span(problem.coefficients), ng, as_span(problem.g_vectors),
                         as_span(problem.points), 0U, 0U);
    EXPECT_NEAR(reference[0].real(), expected.real(), 1e-12);
    EXPECT_NEAR(reference[0].imag(), expected.imag(), 1e-12);
}
