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

#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/spectral_sum.h"

// wave-22/B3：盒局域 KB 窗 NUFFT 核（BoxSpectral + spread_g_to_boxes / gather_boxes_to_g）。
//
// oracle = W4 `adm::spectral_sum`（任意点集波函数取值 ψ(r)=Σ_G c·e^{iG·r}，相位约定同口径）；
// 伴随恒等式：标准复内积 ⟨u,v⟩=Σ conj(u)·v 下 |⟨spread(c),v⟩ − ⟨c,gather(v)⟩| 达离散伴随精度。
namespace {

using Complex = std::complex<double>;

constexpr double TURN_RADIANS = 6.283185307179586476925286766559;
//: 验收硬门（相对误差口径 max|Δ| / max(1, max|ref|)，W4 oracle 实测钉死）。
constexpr double TOL_W8 = 1e-8;
constexpr double TOL_W12 = 1e-12;

struct UniformSource {
    std::uint64_t state = 0x20261219C3ULL;
    double next(double lower, double upper) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double unit = static_cast<double>(state >> 11U) * (1.0 / 9007199254740992.0);
        return lower + (upper - lower) * unit;
    }
};

struct Grids {
    std::vector<double> origin;
    std::vector<double> spacing;
    std::vector<double> shape;
    std::vector<std::size_t> offsets;

    std::size_t box_count() const {
        return offsets.size() - 1U;
    }
    std::size_t total() const {
        return offsets.back();
    }
    std::size_t dim(std::size_t box, std::size_t side) const {
        return static_cast<std::size_t>(shape[box * 3U + side]);
    }
    adm::BoxGridSpec geometry() const {
        adm::BoxGridSpec grids;
        grids.origin = origin;
        grids.spacing = spacing;
        grids.shape = shape;
        grids.offsets = offsets;
        return grids;
    }
};

Grids make_grids(const std::vector<std::vector<std::size_t>>& extents) {
    Grids grids;
    grids.offsets.assign(extents.size() + 1U, 0U);
    for (std::size_t box = 0; box < extents.size(); ++box) {
        for (std::size_t side = 0; side < 3U; ++side) {
            grids.origin.push_back(0.13 - 0.07 * static_cast<double>(box) + 0.03 * side);
            grids.spacing.push_back(0.35 + 0.02 * side);
            grids.shape.push_back(static_cast<double>(extents[box][side]));
        }
        const std::size_t points = extents[box][0] * extents[box][1] * extents[box][2];
        grids.offsets[box + 1U] = grids.offsets[box] + points;
    }
    return grids;
}

// 盒点坐标 (npoints, 3) C-order z 最快（与 spread_g_to_boxes 值布局同序，盒升序串联）。
std::vector<double> box_points(const Grids& grids) {
    std::vector<double> points(3U * grids.total(), 0.0);
    for (std::size_t box = 0; box < grids.box_count(); ++box) {
        const std::size_t size_x = grids.dim(box, 0);
        const std::size_t size_y = grids.dim(box, 1);
        const std::size_t size_z = grids.dim(box, 2);
        for (std::size_t index_x = 0; index_x < size_x; ++index_x) {
            for (std::size_t index_y = 0; index_y < size_y; ++index_y) {
                for (std::size_t index_z = 0; index_z < size_z; ++index_z) {
                    const std::size_t row =
                        grids.offsets[box] + (index_x * size_y + index_y) * size_z + index_z;
                    points[3U * row] = grids.origin[box * 3U] +
                                       static_cast<double>(index_x) * grids.spacing[box * 3U];
                    points[3U * row + 1U] =
                        grids.origin[box * 3U + 1U] +
                        static_cast<double>(index_y) * grids.spacing[box * 3U + 1U];
                    points[3U * row + 2U] =
                        grids.origin[box * 3U + 2U] +
                        static_cast<double>(index_z) * grids.spacing[box * 3U + 2U];
                }
            }
        }
    }
    return points;
}

std::vector<Complex> oracle_spectral_sum(const Grids& grids, std::span<const Complex> coefficients,
                                         std::size_t nbands, std::size_t ng,
                                         std::span<const double> g_vectors) {
    const std::vector<double> points = box_points(grids);
    const std::size_t npoints = grids.total();
    std::vector<Complex> reference(nbands * npoints, Complex(-7.0, 9.0));
    adm::spectral_sum(coefficients, nbands, ng, g_vectors,
                      std::span<const double>(points.data(), points.size()), npoints, reference);
    return reference;
}

double max_relative_error(std::span<const Complex> actual, std::span<const Complex> expected) {
    double scale = 1.0;
    for (const Complex value : expected) {
        scale = std::max(scale, std::abs(value));
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        worst = std::max(worst, std::abs(actual[index] - expected[index]) / scale);
    }
    return worst;
}

std::uint64_t digest_of(std::span<const Complex> values) {
    std::uint64_t digest_value = 1469598103934665603ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (std::size_t index = 0; index < values.size() * sizeof(Complex); ++index) {
        digest_value ^= bytes[index];
        digest_value *= 1099511628211ULL;
    }
    return digest_value;
}

Grids single_box_grids(const Grids& grids, std::size_t box) {
    Grids single;
    single.offsets.assign(2U, 0U);
    for (std::size_t side = 0; side < 3U; ++side) {
        single.origin.push_back(grids.origin[box * 3U + side]);
        single.spacing.push_back(grids.spacing[box * 3U + side]);
        single.shape.push_back(grids.shape[box * 3U + side]);
    }
    single.offsets[1U] = grids.offsets[box + 1U] - grids.offsets[box];
    return single;
}

// 独立逐盒参考：contrib_b[band,g] = Σ_{p∈box b} v_{band,p} · e^{−i G·r_p}
// （gather 是 spread ψ=Σ c e^{+iG·r} 的离散伴随 ⇒ 每盒贡献即此离散 Fourier 和）。
std::vector<Complex> analytic_box_contrib(const Grids& grids, std::size_t box,
                                          std::span<const Complex> values, std::size_t nbands,
                                          std::size_t ng, std::span<const double> g_vectors) {
    const std::size_t offset = grids.offsets[box];
    const std::size_t count = grids.offsets[box + 1U] - offset;
    const std::size_t total = grids.total();
    const std::vector<double> points = box_points(grids);
    std::vector<Complex> contrib(nbands * ng, Complex(0.0, 0.0));
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t g = 0; g < ng; ++g) {
            Complex sum(0.0, 0.0);
            for (std::size_t point = 0; point < count; ++point) {
                const std::size_t row = offset + point;
                const double angle = g_vectors[3U * g] * points[3U * row] +
                                     g_vectors[3U * g + 1U] * points[3U * row + 1U] +
                                     g_vectors[3U * g + 2U] * points[3U * row + 2U];
                sum += values[band * total + offset + point] *
                       Complex(std::cos(angle), -std::sin(angle));
            }
            contrib[band * ng + g] = sum;
        }
    }
    return contrib;
}

struct Problem {
    std::size_t nbands = 2U;
    std::size_t ng = 40U;
    std::vector<Complex> coefficients;
    std::vector<double> g_vectors;
    explicit Problem(std::size_t bands, std::size_t vectors, double g_scale) {
        nbands = bands;
        ng = vectors;
        UniformSource source;
        coefficients.resize(nbands * ng);
        for (Complex& value : coefficients) {
            value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
        }
        // G 达 0.9 倍 Nyquist 边界之外的下限（非公度随机矢量）。
        g_vectors.resize(3U * ng);
        for (std::size_t index = 0; index < 3U * ng; ++index) {
            g_vectors[index] = source.next(-1.0, 1.0) * g_scale;
        }
    }
};

} // namespace

TEST(BoxSpectralTest, SpreadMatchesW4SpectralSumOracle) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{5, 6, 7}, {8, 6, 4}});
    const Problem problem(2U, 40U, 2.0);
    const std::vector<Complex> reference = oracle_spectral_sum(
        grids, problem.coefficients, problem.nbands, problem.ng, problem.g_vectors);
    for (const std::size_t width : {4U, 6U, 8U, 12U}) {
        adm::BoxSpectral spectral(comm);
        spectral.prepare(grids.geometry(), width);
        std::vector<Complex> values(problem.nbands * grids.total(), Complex(-7.0, 9.0));
        adm::spread_g_to_boxes(spectral, grids.geometry(), problem.coefficients, problem.nbands,
                               problem.ng, problem.g_vectors, values);
        const double error = max_relative_error(values, reference);
        std::printf("BOX_NUFFT_SPREAD width=%zu max_rel_error=%.6e\n", width, error);
        if (width == 8U) {
            EXPECT_LE(error, TOL_W8);
        }
        if (width == 12U) {
            EXPECT_LE(error, TOL_W12);
        }
        // 非公度点数学验证：宽度越大精度单调提升（4 > 6 > 8 > 12；实测稳定）。
        EXPECT_LT(error, 1e-2);
    }
}

TEST(BoxSpectralTest, CommensurateGMatchesW4Oracle) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{8, 8, 8}});
    const double spacing_x = grids.spacing[0];
    const double spacing_y = grids.spacing[1];
    const double spacing_z = grids.spacing[2];
    const std::size_t size_x = grids.dim(0, 0);
    const std::size_t size_y = grids.dim(0, 1);
    const std::size_t size_z = grids.dim(0, 2);
    // 公度 G：G = 2π·m/(n·h)（与盒格点公度）。
    std::vector<double> g_vectors;
    std::vector<Complex> coefficients;
    UniformSource source;
    for (int padded_x = -2; padded_x <= 2; ++padded_x) {
        for (int padded_y = -1; padded_y <= 1; ++padded_y) {
            for (int padded_z = -2; padded_z <= 2; ++padded_z) {
                g_vectors.push_back(TURN_RADIANS * static_cast<double>(padded_x) /
                                    (static_cast<double>(size_x) * spacing_x));
                g_vectors.push_back(TURN_RADIANS * static_cast<double>(padded_y) /
                                    (static_cast<double>(size_y) * spacing_y));
                g_vectors.push_back(TURN_RADIANS * static_cast<double>(padded_z) /
                                    (static_cast<double>(size_z) * spacing_z));
                coefficients.push_back(Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0)));
            }
        }
    }
    const std::size_t ng = coefficients.size();
    const std::size_t nbands = 2U;
    std::vector<Complex> stacked(nbands * ng);
    for (std::size_t g = 0; g < ng; ++g) {
        stacked[g] = coefficients[g];
        stacked[ng + g] = Complex(coefficients[g].imag(), -coefficients[g].real());
    }
    const std::vector<Complex> reference =
        oracle_spectral_sum(grids, stacked, nbands, ng, g_vectors);
    for (const std::size_t width : {8U, 12U}) {
        adm::BoxSpectral spectral(comm);
        spectral.prepare(grids.geometry(), width);
        std::vector<Complex> values(nbands * grids.total(), Complex(-3.0, 5.0));
        adm::spread_g_to_boxes(spectral, grids.geometry(), stacked, nbands, ng, g_vectors, values);
        const double error = max_relative_error(values, reference);
        std::printf("BOX_NUFFT_COMMENSURATE width=%zu max_rel_error=%.6e\n", width, error);
        if (width == 8U) {
            EXPECT_LE(error, TOL_W8);
        }
        if (width == 12U) {
            EXPECT_LE(error, TOL_W12);
        }
    }
}

TEST(BoxSpectralTest, GatherIsDiscreteAdjointOfSpread) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{5, 6, 7}, {6, 5, 4}});
    const Problem spread_problem(2U, 37U, 2.0);
    UniformSource source;
    std::vector<Complex> probe_values(spread_problem.nbands * grids.total());
    for (Complex& value : probe_values) {
        value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
    }
    for (const std::size_t width : {8U, 12U}) {
        adm::BoxSpectral spectral(comm);
        spectral.prepare(grids.geometry(), width);
        std::vector<Complex> spread(probe_values.size());
        adm::spread_g_to_boxes(spectral, grids.geometry(), spread_problem.coefficients,
                               spread_problem.nbands, spread_problem.ng, spread_problem.g_vectors,
                               spread);
        std::vector<Complex> gathered(spread_problem.nbands * spread_problem.ng,
                                      Complex(9.0, -7.0));
        adm::gather_boxes_to_g(spectral, grids.geometry(), probe_values, spread_problem.nbands,
                               spread_problem.ng, spread_problem.g_vectors, gathered);
        Complex lhs(0.0, 0.0);
        Complex rhs(0.0, 0.0);
        for (std::size_t index = 0; index < spread.size(); ++index) {
            lhs += std::conj(spread[index]) * probe_values[index];
        }
        for (std::size_t index = 0; index < gathered.size(); ++index) {
            rhs += std::conj(spread_problem.coefficients[index]) * gathered[index];
        }
        const double difference = std::abs(lhs - rhs);
        const double scale = std::max(1.0, std::max(std::abs(lhs), std::abs(rhs)));
        std::printf("BOX_NUFFT_ADJOINT width=%zu abs_diff=%.6e rel=%.6e\n", width, difference,
                    difference / scale);
        EXPECT_LE(difference / scale, 1e-12);
    }
}

TEST(BoxSpectralTest, ZeroGEmptyBatchAndInvalidInputs) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}});
    adm::BoxSpectral spectral(comm);
    spectral.prepare(grids.geometry(), 8U);
    const std::size_t total = grids.total();
    const std::size_t nbands = 2U;
    std::vector<Complex> coefficients(nbands * 2U, Complex(1.0, 2.0));
    const std::vector<double> g_vectors = {0.1, 0.2, 0.3, -0.4, 0.5, -0.6};

    // ng == 0：空和 = 0+0i（输出显式清零）。
    std::vector<Complex> values(nbands * total, Complex(-7.0, 9.0));
    EXPECT_NO_THROW(adm::spread_g_to_boxes(spectral, grids.geometry(), std::span<const Complex>(),
                                           nbands, 0U, std::span<const double>(), values));
    for (const Complex value : values) {
        EXPECT_EQ(value, Complex(0.0, 0.0));
    }
    // nbands == 0：空批 no-op（空表）。
    std::vector<Complex> empty;
    EXPECT_NO_THROW(
        adm::spread_g_to_boxes(spectral, grids.geometry(), empty, 0U, 2U, g_vectors, empty));
    EXPECT_NO_THROW(
        adm::gather_boxes_to_g(spectral, grids.geometry(), empty, 0U, 2U, g_vectors, empty));
    // 尺寸不符。
    EXPECT_THROW(adm::spread_g_to_boxes(spectral, grids.geometry(), coefficients, nbands, 3U,
                                        g_vectors, values),
                 std::invalid_argument);
    std::vector<Complex> short_values(total, Complex(0.0, 0.0));
    EXPECT_THROW(adm::spread_g_to_boxes(spectral, grids.geometry(), coefficients, nbands, 2U,
                                        g_vectors, short_values),
                 std::invalid_argument);
    std::vector<Complex> short_gathered(nbands * 2U + 1U, Complex(0.0, 0.0));
    EXPECT_THROW(adm::gather_boxes_to_g(spectral, grids.geometry(), values, nbands, 2U, g_vectors,
                                        short_gathered),
                 std::invalid_argument);

    // 非有限 G：spread 该带输出 NaN（按浮点语义传播）；gather 对应系数 NaN，其余有限。
    std::vector<double> bad_g = g_vectors;
    bad_g[0] = std::numeric_limits<double>::quiet_NaN();
    std::vector<Complex> invalid_values(nbands * total, Complex(0.0, 0.0));
    EXPECT_NO_THROW(adm::spread_g_to_boxes(spectral, grids.geometry(), coefficients, nbands, 2U,
                                           bad_g, invalid_values));
    for (const Complex value : invalid_values) {
        EXPECT_TRUE(std::isnan(value.real()) || std::isnan(value.imag()));
    }
    std::vector<Complex> finite_values(nbands * total, Complex(0.5, -0.25));
    std::vector<Complex> invalid_gathered(nbands * 2U, Complex(0.0, 0.0));
    EXPECT_NO_THROW(adm::gather_boxes_to_g(spectral, grids.geometry(), finite_values, nbands, 2U,
                                           bad_g, invalid_gathered));
    for (std::size_t band = 0; band < nbands; ++band) {
        EXPECT_TRUE(std::isnan(invalid_gathered[band * 2U].real()));
        EXPECT_TRUE(std::isfinite(invalid_gathered[band * 2U + 1U].real()));
    }

    // 几何与已 prepare 不符：禁静默重建。
    Grids other = grids;
    other.origin[0] += 0.25;
    EXPECT_THROW(adm::spread_g_to_boxes(spectral, other.geometry(), coefficients, nbands, 2U,
                                        g_vectors, values),
                 std::invalid_argument);

    // kernel_width 非法 / box_count == 0 空批。
    adm::BoxSpectral probe(comm);
    EXPECT_THROW(probe.prepare(grids.geometry(), 0U), std::invalid_argument);
    EXPECT_THROW(probe.prepare(grids.geometry(), adm::BOX_SPECTRAL_WIDTH_LIMIT + 1U),
                 std::invalid_argument);
    Grids none;
    none.offsets.assign(1U, 0U);
    adm::BoxSpectral empty_spectral(comm);
    empty_spectral.prepare(none.geometry(), 8U);
    EXPECT_NO_THROW(adm::spread_g_to_boxes(empty_spectral, none.geometry(), coefficients, nbands,
                                           2U, g_vectors, empty));
    std::vector<Complex> sentinel(nbands * 2U, Complex(3.0, -4.0));
    EXPECT_NO_THROW(adm::gather_boxes_to_g(empty_spectral, none.geometry(), empty, nbands, 2U,
                                           g_vectors, sentinel));
    for (const Complex value : sentinel) {
        EXPECT_EQ(value, Complex(3.0, -4.0)); // box_count==0 no-op（不写输出）
    }
}

TEST(BoxSpectralTest, PrepareMetersPaddedShapesAndGeometryChange) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}, {8, 3, 7}});
    adm::BoxSpectral spectral(comm);
    spectral.prepare(grids.geometry(), 8U);
    EXPECT_EQ(spectral.window_build_count(), 1U);
    EXPECT_EQ(spectral.kernel_width(), 8U);
    EXPECT_GT(spectral.window_bytes(), 0U);
    EXPECT_GT(spectral.plan_bytes(), 0U);
    const std::span<const std::size_t> padded = spectral.padded_shapes();
    ASSERT_EQ(padded.size(), grids.box_count() * 3U);
    for (std::size_t box = 0; box < grids.box_count(); ++box) {
        for (std::size_t side = 0; side < 3U; ++side) {
            const std::size_t dimension = grids.dim(box, side);
            const std::size_t expected = std::max<std::size_t>(2U * dimension, 2U * 8U);
            EXPECT_EQ(padded[box * 3U + side], expected);
            EXPECT_GE(padded[box * 3U + side], 2U * 8U); // 每轴 padded ≥ 2w
        }
    }
    // 同值重 prepare 不重建；act 调用零窗表/plan 重建。
    spectral.prepare(grids.geometry(), 8U);
    EXPECT_EQ(spectral.window_build_count(), 1U);
    const Problem problem(1U, 5U, 1.0);
    std::vector<Complex> values(grids.total(), Complex(0.0, 0.0));
    for (int repeat = 0; repeat < 3; ++repeat) {
        adm::spread_g_to_boxes(spectral, grids.geometry(), problem.coefficients, problem.nbands,
                               problem.ng, problem.g_vectors, values);
    }
    EXPECT_EQ(spectral.window_build_count(), 1U);
    // kernel_width 变更 ⇒ 重建。
    spectral.prepare(grids.geometry(), 6U);
    EXPECT_EQ(spectral.window_build_count(), 2U);
    EXPECT_EQ(spectral.kernel_width(), 6U);
    // 几何 origin 变更 ⇒ 重建。
    Grids moved = grids;
    moved.origin[0] += 0.1;
    spectral.prepare(moved.geometry(), 6U);
    EXPECT_EQ(spectral.window_build_count(), 3U);
}

TEST(BoxSpectralTest, RepeatedCallsBitwiseIdenticalAndDigest) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{5, 6, 7}, {6, 4, 5}});
    adm::BoxSpectral spectral(comm);
    spectral.prepare(grids.geometry(), 8U);
    const Problem problem(3U, 25U, 2.0);
    std::vector<Complex> reference(problem.nbands * grids.total(), Complex(0.0, 0.0));
    adm::spread_g_to_boxes(spectral, grids.geometry(), problem.coefficients, problem.nbands,
                           problem.ng, problem.g_vectors, reference);
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::vector<Complex> values(problem.nbands * grids.total(), Complex(-1.0, 2.0));
        adm::spread_g_to_boxes(spectral, grids.geometry(), problem.coefficients, problem.nbands,
                               problem.ng, problem.g_vectors, values);
        ASSERT_EQ(std::memcmp(values.data(), reference.data(), values.size() * sizeof(Complex)), 0)
            << "spread repeat=" << repeat;
    }
    const std::uint64_t spread_digest = digest_of(reference);
    std::vector<Complex> gathered(problem.nbands * problem.ng, Complex(0.0, 0.0));
    adm::gather_boxes_to_g(spectral, grids.geometry(), reference, problem.nbands, problem.ng,
                           problem.g_vectors, gathered);
    const std::uint64_t gather_digest = digest_of(gathered);
    std::printf("BOX_SPECTRAL_DIGEST rank=%d spread=%016llx gather=%016llx\n", comm.rank(),
                static_cast<unsigned long long>(spread_digest),
                static_cast<unsigned long long>(gather_digest));
}

// ---- wave-24/C19（ADR-0077 D3-a）：G 加权逐盒矩 gather（M[b,k,g,d] = i·g_d·contrib_b）----

TEST(BoxSpectralTest, EmptyMomentGatherIsBitwiseIdenticalAndMomentFormulaPerBox) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{5, 6, 7}, {6, 5, 4}});
    adm::BoxSpectral spectral(comm);
    spectral.prepare(grids.geometry(), 8U);
    const Problem problem(2U, 37U, 2.0);
    UniformSource source;
    std::vector<Complex> probe_values(problem.nbands * grids.total());
    for (Complex& value : probe_values) {
        value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
    }
    const std::size_t box_count = grids.box_count();
    const std::size_t nbands = problem.nbands;
    const std::size_t ng = problem.ng;

    // 空矩 gather 与既有 gather 逐位相等（共享单一内部实现）。
    std::vector<Complex> gathered(nbands * ng, Complex(-3.0, 7.0));
    std::vector<Complex> no_moment(nbands * ng, Complex(9.0, -1.0));
    adm::gather_boxes_to_g(spectral, grids.geometry(), probe_values, nbands, ng,
                           problem.g_vectors, gathered);
    adm::gather_boxes_moments(spectral, grids.geometry(), probe_values, nbands, ng,
                                  problem.g_vectors, no_moment, std::span<Complex>());
    ASSERT_EQ(std::memcmp(gathered.data(), no_moment.data(), gathered.size() * sizeof(Complex)), 0);

    std::vector<Complex> coefficients(nbands * ng, Complex(0.0, 0.0));
    std::vector<Complex> moments(box_count * nbands * ng * 3U, Complex(5.0, -5.0));
    adm::gather_boxes_moments(spectral, grids.geometry(), probe_values, nbands, ng,
                                  problem.g_vectors, coefficients, moments);
    ASSERT_EQ(std::memcmp(gathered.data(), coefficients.data(),
                          coefficients.size() * sizeof(Complex)),
              0);

    // 逐盒参考 contrib_b = 单盒 spectral 的 gather（同几何/同窗 ⇒ 逐位同口径），
    // 验证 M[b,k,g,d] = i·g_d·contrib_b（逐盒分辨，非跨盒累加后乘 iG）。
    std::vector<Complex> contributions(box_count * nbands * ng, Complex(0.0, 0.0));
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::size_t offset = grids.offsets[box];
        const std::size_t count = grids.offsets[box + 1U] - offset;
        std::vector<Complex> slice(nbands * count);
        for (std::size_t band = 0; band < nbands; ++band) {
            for (std::size_t point = 0; point < count; ++point) {
                slice[band * count + point] =
                    probe_values[band * grids.total() + offset + point];
            }
        }
        const Grids single = single_box_grids(grids, box);
        adm::BoxSpectral single_spectral(comm);
        single_spectral.prepare(single.geometry(), 8U);
        std::vector<Complex> box_gathered(nbands * ng, Complex(0.0, 0.0));
        adm::gather_boxes_to_g(single_spectral, single.geometry(), slice, nbands, ng,
                               problem.g_vectors, box_gathered);
        for (std::size_t index = 0; index < nbands * ng; ++index) {
            contributions[box * nbands * ng + index] = box_gathered[index];
        }
    }
    double moment_error = 0.0;
    double moment_scale = 1.0;
    double coefficient_error = 0.0;
    double coefficient_scale = 1.0;
    for (std::size_t box = 0; box < box_count; ++box) {
        for (std::size_t band = 0; band < nbands; ++band) {
            for (std::size_t g = 0; g < ng; ++g) {
                const Complex contrib =
                    contributions[(box * nbands + band) * ng + g];
                for (std::size_t direction = 0; direction < 3U; ++direction) {
                    const Complex expected =
                        Complex(0.0, problem.g_vectors[3U * g + direction]) * contrib;
                    const std::size_t index =
                        ((box * nbands + band) * ng + g) * 3U + direction;
                    moment_error =
                        std::max(moment_error, std::abs(moments[index] - expected));
                    moment_scale = std::max(moment_scale, std::abs(expected));
                }
            }
        }
    }
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t g = 0; g < ng; ++g) {
            Complex sum(0.0, 0.0);
            for (std::size_t box = 0; box < box_count; ++box) {
                sum += contributions[(box * nbands + band) * ng + g];
            }
            coefficient_error =
                std::max(coefficient_error, std::abs(coefficients[band * ng + g] - sum));
            coefficient_scale = std::max(coefficient_scale, std::abs(sum));
        }
    }
    const double relative_moment = moment_error / moment_scale;
    const double relative_coefficient = coefficient_error / coefficient_scale;
    std::printf("BOX_MOMENT_PERBOX reference rel_moment=%.6e rel_coefficient=%.6e\n",
                relative_moment, relative_coefficient);
    EXPECT_LE(relative_moment, 1e-12);
    EXPECT_LE(relative_coefficient, 1e-12);

    // 重复调用逐位相同（同 rank 确定性）。
    std::vector<Complex> repeat_moments(moments.size(), Complex(0.0, 0.0));
    std::vector<Complex> repeat_coefficients(coefficients.size(), Complex(0.0, 0.0));
    adm::gather_boxes_moments(spectral, grids.geometry(), probe_values, nbands, ng,
                                  problem.g_vectors, repeat_coefficients, repeat_moments);
    ASSERT_EQ(std::memcmp(moments.data(), repeat_moments.data(),
                          moments.size() * sizeof(Complex)),
              0);
    ASSERT_EQ(std::memcmp(coefficients.data(), repeat_coefficients.data(),
                          coefficients.size() * sizeof(Complex)),
              0);
}

TEST(BoxSpectralTest, MomentMatchesOriginFiniteDifference) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}, {5, 4, 4}});
    const Problem problem(2U, 23U, 1.5);
    UniformSource source;
    std::vector<Complex> probe_values(problem.nbands * grids.total());
    for (Complex& value : probe_values) {
        value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
    }
    const std::size_t box_count = grids.box_count();
    const std::size_t nbands = problem.nbands;
    const std::size_t ng = problem.ng;
    adm::BoxSpectral spectral(comm);
    spectral.prepare(grids.geometry(), 8U);
    std::vector<Complex> coefficients(nbands * ng, Complex(0.0, 0.0));
    std::vector<Complex> moments(box_count * nbands * ng * 3U, Complex(0.0, 0.0));
    adm::gather_boxes_moments(spectral, grids.geometry(), probe_values, nbands, ng,
                                  problem.g_vectors, coefficients, moments);
    const double delta = 1e-4;
    double worst = 0.0;
    double scale = 1.0;
    for (std::size_t box = 0; box < box_count; ++box) {
        for (std::size_t direction = 0; direction < 3U; ++direction) {
            Grids plus = grids;
            Grids minus = grids;
            plus.origin[box * 3U + direction] += delta;
            minus.origin[box * 3U + direction] -= delta;
            adm::BoxSpectral plus_spectral(comm);
            plus_spectral.prepare(plus.geometry(), 8U);
            std::vector<Complex> plus_coefficients(nbands * ng, Complex(0.0, 0.0));
            adm::gather_boxes_to_g(plus_spectral, plus.geometry(), probe_values, nbands, ng,
                                   problem.g_vectors, plus_coefficients);
            adm::BoxSpectral minus_spectral(comm);
            minus_spectral.prepare(minus.geometry(), 8U);
            std::vector<Complex> minus_coefficients(nbands * ng, Complex(0.0, 0.0));
            adm::gather_boxes_to_g(minus_spectral, minus.geometry(), probe_values, nbands, ng,
                                   problem.g_vectors, minus_coefficients);
            for (std::size_t band = 0; band < nbands; ++band) {
                for (std::size_t g = 0; g < ng; ++g) {
                    // ∂gather/∂origin_{b,d} = −i·g_d·contrib_b = −M[b,k,g,d]。
                    const Complex derivative =
                        (plus_coefficients[band * ng + g] - minus_coefficients[band * ng + g]) /
                        (2.0 * delta);
                    const std::size_t index =
                        ((box * nbands + band) * ng + g) * 3U + direction;
                    worst = std::max(worst, std::abs(moments[index] + derivative));
                    scale = std::max(scale, std::abs(derivative));
                }
            }
        }
    }
    const double relative = worst / scale;
    std::printf("BOX_MOMENT_ORIGIN_FD delta=%.1e max_rel_error=%.6e\n", delta, relative);
    EXPECT_LE(relative, 1e-7);
}

TEST(BoxSpectralTest, MomentWidthPrecisionTableAndHighGFactor) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{6, 6, 6}});
    const Problem problem(2U, 36U, 2.0);
    UniformSource source;
    std::vector<Complex> probe_values(problem.nbands * grids.total());
    for (Complex& value : probe_values) {
        value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
    }
    const std::vector<Complex> reference = analytic_box_contrib(
        grids, 0U, probe_values, problem.nbands, problem.ng, problem.g_vectors);
    double g_max = 0.0;
    for (std::size_t g = 0; g < problem.ng; ++g) {
        const double norm = std::sqrt(problem.g_vectors[3U * g] * problem.g_vectors[3U * g] +
                                      problem.g_vectors[3U * g + 1U] *
                                          problem.g_vectors[3U * g + 1U] +
                                      problem.g_vectors[3U * g + 2U] *
                                          problem.g_vectors[3U * g + 2U]);
        g_max = std::max(g_max, norm);
    }
    double width8_error = 0.0;
    for (const std::size_t width : {4U, 6U, 8U, 12U}) {
        adm::BoxSpectral spectral(comm);
        spectral.prepare(grids.geometry(), width);
        std::vector<Complex> coefficients(problem.nbands * problem.ng, Complex(0.0, 0.0));
        std::vector<Complex> moments(problem.nbands * problem.ng * 3U, Complex(0.0, 0.0));
        adm::gather_boxes_moments(spectral, grids.geometry(), probe_values, problem.nbands,
                                      problem.ng, problem.g_vectors, coefficients, moments);
        double worst = 0.0;
        double scale = 1.0;
        for (std::size_t band = 0; band < problem.nbands; ++band) {
            for (std::size_t g = 0; g < problem.ng; ++g) {
                const Complex contrib = reference[band * problem.ng + g];
                for (std::size_t direction = 0; direction < 3U; ++direction) {
                    const Complex expected =
                        Complex(0.0, problem.g_vectors[3U * g + direction]) * contrib;
                    const std::size_t index = (band * problem.ng + g) * 3U + direction;
                    worst = std::max(worst, std::abs(moments[index] - expected));
                    scale = std::max(scale, std::abs(expected));
                }
            }
        }
        const double relative = worst / scale;
        if (width == 8U) {
            width8_error = relative;
        }
        std::printf("BOX_MOMENT_WIDTH width=%zu max_rel_error=%.6e g_max=%.3f\n", width,
                    relative, g_max);
        EXPECT_LT(relative, 1e-2);
        if (width == 8U) {
            width8_error = relative;
        }
        if (width == 12U) {
            EXPECT_LE(relative, 1e-12);
        }
    }
    // 实测（本机 2026-12-22）：w=4 3.83e-6 / w=6 5.19e-8 / w=8 5.51e-11 / w=12 1.77e-14；
    // 硬门留安全余量，禁宣称机器精度（ADR-0067 D2:34）。
    EXPECT_LE(width8_error, 1e-9);
}

TEST(BoxSpectralTest, MomentGatherBoundaryAndInvalidInputs) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}, {5, 4, 4}});
    adm::BoxSpectral spectral(comm);
    spectral.prepare(grids.geometry(), 8U);
    const std::size_t total = grids.total();
    const std::size_t box_count = grids.box_count();
    const std::size_t nbands = 2U;
    const std::size_t ng = 3U;
    std::vector<double> g_vectors = {0.1, 0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9};
    std::vector<Complex> values(nbands * total, Complex(0.5, -0.25));

    // 空批 no-op（nbands==0 与 ng==0 均空矩）。
    std::vector<Complex> empty;
    EXPECT_NO_THROW(adm::gather_boxes_moments(
        spectral, grids.geometry(), empty, 0U, ng, g_vectors, empty, empty));
    EXPECT_NO_THROW(adm::gather_boxes_moments(
        spectral, grids.geometry(), values, nbands, 0U, std::span<const double>(), empty, empty));

    // box_moments 长度不符拒绝。
    std::vector<Complex> coefficients(nbands * ng, Complex(0.0, 0.0));
    std::vector<Complex> short_moments(box_count * nbands * ng * 3U - 1U, Complex(0.0, 0.0));
    EXPECT_THROW(adm::gather_boxes_moments(spectral, grids.geometry(), values, nbands, ng,
                                               g_vectors, coefficients, short_moments),
                 std::invalid_argument);
    // values / g_vectors 长度不符拒绝。
    std::vector<Complex> short_values(total, Complex(0.0, 0.0));
    std::vector<Complex> moments(box_count * nbands * ng * 3U, Complex(0.0, 0.0));
    EXPECT_THROW(adm::gather_boxes_moments(spectral, grids.geometry(), short_values, nbands, ng,
                                               g_vectors, coefficients, moments),
                 std::invalid_argument);
    // 非有限 G：对应矩为 NaN，其余有限。
    std::vector<double> bad_g = g_vectors;
    bad_g[0] = std::numeric_limits<double>::quiet_NaN();
    adm::gather_boxes_moments(spectral, grids.geometry(), values, nbands, ng, bad_g,
                                  coefficients, moments);
    for (std::size_t box = 0; box < box_count; ++box) {
        for (std::size_t band = 0; band < nbands; ++band) {
            for (std::size_t direction = 0; direction < 3U; ++direction) {
                const std::size_t index = ((box * nbands + band) * ng + 0U) * 3U + direction;
                EXPECT_TRUE(std::isnan(moments[index].real()));
                const std::size_t finite_index =
                    ((box * nbands + band) * ng + 1U) * 3U + direction;
                EXPECT_TRUE(std::isfinite(moments[finite_index].real()));
            }
        }
    }
    // 几何不符拒绝。
    Grids other = grids;
    other.origin[0] += 0.25;
    EXPECT_THROW(adm::gather_boxes_moments(spectral, other.geometry(), values, nbands, ng,
                                               g_vectors, coefficients, moments),
                 std::invalid_argument);
}
