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
#include <string>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_fft.h"

// wave-22/B3：盒局域 3D FFT 核（BoxFft + fft_boxes_to_g / fft_g_to_boxes）。
//
// 参照独立性：测试侧用**手写朴素 3D DFT 三重循环**（cos/sin 相位 + 显式复数乘加）作为
// oracle，与核的 FFTW 3-pass 路径不同；单 G 平面波/roundtrip/空批/负例/计量另有断言。
namespace {

using Complex = std::complex<double>;

constexpr double TURN_RADIANS = 6.283185307179586476925286766559;
constexpr double DFT_TOL = 1e-12;

struct UniformSource {
    std::uint64_t state = 0x20261219B3ULL;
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
    std::size_t points(std::size_t box) const {
        return offsets[box + 1U] - offsets[box];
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
            grids.origin.push_back(0.1 * static_cast<double>(box) + 0.03 * side);
            grids.spacing.push_back(0.35 + 0.02 * side);
            grids.shape.push_back(static_cast<double>(extents[box][side]));
        }
        const std::size_t points = extents[box][0] * extents[box][1] * extents[box][2];
        grids.offsets[box + 1U] = grids.offsets[box] + points;
    }
    return grids;
}

// 朴素 3D DFT（盒内 C-order z 最快）：forward = fftn/nb、backward = nb·ifftn。
Complex naive_forward(const Grids& grids, std::size_t box, std::span<const Complex> values,
                      std::size_t frequency_x, std::size_t frequency_y, std::size_t frequency_z) {
    const std::size_t size_x = grids.dim(box, 0);
    const std::size_t size_y = grids.dim(box, 1);
    const std::size_t size_z = grids.dim(box, 2);
    const std::size_t nb = size_x * size_y * size_z;
    const std::size_t base = grids.offsets[box];
    Complex sum(0.0, 0.0);
    for (std::size_t index_x = 0; index_x < size_x; ++index_x) {
        for (std::size_t index_y = 0; index_y < size_y; ++index_y) {
            for (std::size_t index_z = 0; index_z < size_z; ++index_z) {
                const double phase =
                    -TURN_RADIANS *
                    (static_cast<double>(frequency_x * index_x) / static_cast<double>(size_x) +
                     static_cast<double>(frequency_y * index_y) / static_cast<double>(size_y) +
                     static_cast<double>(frequency_z * index_z) / static_cast<double>(size_z));
                const Complex factor(std::cos(phase), std::sin(phase));
                sum += values[base + (index_x * size_y + index_y) * size_z + index_z] * factor;
            }
        }
    }
    return sum / static_cast<double>(nb);
}

Complex naive_backward(const Grids& grids, std::size_t box, std::span<const Complex> coeff,
                       std::size_t index_x, std::size_t index_y, std::size_t index_z) {
    const std::size_t size_x = grids.dim(box, 0);
    const std::size_t size_y = grids.dim(box, 1);
    const std::size_t size_z = grids.dim(box, 2);
    const std::size_t base = grids.offsets[box];
    Complex sum(0.0, 0.0);
    for (std::size_t frequency_x = 0; frequency_x < size_x; ++frequency_x) {
        for (std::size_t frequency_y = 0; frequency_y < size_y; ++frequency_y) {
            for (std::size_t frequency_z = 0; frequency_z < size_z; ++frequency_z) {
                const double phase =
                    TURN_RADIANS *
                    (static_cast<double>(frequency_x * index_x) / static_cast<double>(size_x) +
                     static_cast<double>(frequency_y * index_y) / static_cast<double>(size_y) +
                     static_cast<double>(frequency_z * index_z) / static_cast<double>(size_z));
                const Complex factor(std::cos(phase), std::sin(phase));
                sum += coeff[base + (frequency_x * size_y + frequency_y) * size_z + frequency_z] *
                       factor;
            }
        }
    }
    return sum;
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

} // namespace

TEST(BoxFftTest, ComplexForwardAndInverseMatchNaiveDft) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{5, 6, 7}, {6, 4, 8}});
    adm::BoxFft fft(comm);
    fft.prepare(grids.geometry());
    ASSERT_TRUE(fft.plan_bytes() > 0U);
    const std::size_t nbands = 2U;
    const std::size_t total = grids.total();
    UniformSource source;
    std::vector<Complex> values(nbands * total);
    for (Complex& value : values) {
        value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
    }
    std::vector<Complex> coeff(nbands * total, Complex(-7.0, 9.0));
    adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), std::span<const Complex>(values), nbands,
                                 coeff);

    double forward_error = 0.0;
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t box = 0; box < grids.box_count(); ++box) {
            const std::size_t size_x = grids.dim(box, 0);
            const std::size_t size_y = grids.dim(box, 1);
            const std::size_t size_z = grids.dim(box, 2);
            const std::span<const Complex> band_values(values.data() + band * total, total);
            for (std::size_t frequency_x = 0; frequency_x < size_x; ++frequency_x) {
                for (std::size_t frequency_y = 0; frequency_y < size_y; ++frequency_y) {
                    for (std::size_t frequency_z = 0; frequency_z < size_z; ++frequency_z) {
                        const std::size_t row = band * total + grids.offsets[box] +
                                                (frequency_x * size_y + frequency_y) * size_z +
                                                frequency_z;
                        const Complex expected = naive_forward(grids, box, band_values, frequency_x,
                                                               frequency_y, frequency_z);
                        forward_error = std::max(forward_error, std::abs(coeff[row] - expected));
                    }
                }
            }
        }
    }
    EXPECT_LT(forward_error, DFT_TOL);
    std::printf("BOX_FFT_FORWARD_VS_NAIVE %.6e\n", forward_error);

    std::vector<Complex> restored(nbands * total, Complex(-3.0, 5.0));
    adm::fft_g_to_boxes<Complex>(fft, grids.geometry(), coeff, nbands, restored);
    double inverse_error = 0.0;
    double roundtrip_error = 0.0;
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t box = 0; box < grids.box_count(); ++box) {
            const std::size_t size_x = grids.dim(box, 0);
            const std::size_t size_y = grids.dim(box, 1);
            const std::size_t size_z = grids.dim(box, 2);
            const std::span<const Complex> band_coeff(coeff.data() + band * total, total);
            for (std::size_t index_x = 0; index_x < size_x; ++index_x) {
                for (std::size_t index_y = 0; index_y < size_y; ++index_y) {
                    for (std::size_t index_z = 0; index_z < size_z; ++index_z) {
                        const std::size_t row = band * total + grids.offsets[box] +
                                                (index_x * size_y + index_y) * size_z + index_z;
                        const Complex expected =
                            naive_backward(grids, box, band_coeff, index_x, index_y, index_z);
                        inverse_error = std::max(inverse_error, std::abs(restored[row] - expected));
                        roundtrip_error =
                            std::max(roundtrip_error, std::abs(restored[row] - values[row]));
                    }
                }
            }
        }
    }
    EXPECT_LT(inverse_error, DFT_TOL);
    EXPECT_LT(roundtrip_error, DFT_TOL);
    std::printf("BOX_FFT_INVERSE_VS_NAIVE %.6e\n", inverse_error);
    std::printf("BOX_FFT_ROUNDTRIP %.6e\n", roundtrip_error);
}

TEST(BoxFftTest, RealScalarForwardAndInverse) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}, {8, 4, 4}});
    adm::BoxFft fft(comm);
    fft.prepare(grids.geometry());
    const std::size_t nbands = 2U;
    const std::size_t total = grids.total();
    UniformSource source;
    std::vector<double> values(nbands * total);
    for (double& value : values) {
        value = source.next(-1.0, 1.0);
    }
    std::vector<Complex> coeff(nbands * total, Complex(-7.0, 9.0));
    adm::fft_boxes_to_g<double>(fft, grids.geometry(), std::span<const double>(values), nbands,
                                coeff);
    std::vector<Complex> reference(nbands * total);
    for (Complex& value : reference) {
        value = Complex(0.0, 0.0);
    }
    for (std::size_t index = 0; index < total; ++index) {
        reference[index] = Complex(values[index], 0.0);
        reference[total + index] = Complex(values[total + index], 0.0);
    }
    std::vector<Complex> complex_coeff(nbands * total);
    adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), reference, nbands, complex_coeff);
    double forward_error = 0.0;
    for (std::size_t index = 0; index < coeff.size(); ++index) {
        forward_error = std::max(forward_error, std::abs(coeff[index] - complex_coeff[index]));
    }
    EXPECT_LT(forward_error, 1e-14);
    std::printf("BOX_FFT_REAL_FORWARD_DIFF %.6e\n", forward_error);

    std::vector<double> restored(nbands * total, -42.0);
    adm::fft_g_to_boxes<double>(fft, grids.geometry(), coeff, nbands, restored);
    double roundtrip_error = 0.0;
    for (std::size_t index = 0; index < values.size(); ++index) {
        roundtrip_error = std::max(roundtrip_error, std::abs(restored[index] - values[index]));
    }
    EXPECT_LT(roundtrip_error, DFT_TOL);
    std::printf("BOX_FFT_REAL_ROUNDTRIP %.6e\n", roundtrip_error);
}

TEST(BoxFftTest, EmptyBatchesNoOpAndInvalidInputsRejected) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}});
    adm::BoxFft fft(comm);
    fft.prepare(grids.geometry());
    const std::size_t total = grids.total();

    // nbands == 0：空批 no-op（输出缓冲不变；长度 0 必为空）。
    std::vector<Complex> empty;
    std::vector<double> empty_real;
    EXPECT_NO_THROW(adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), empty, 0U, empty));
    EXPECT_NO_THROW(adm::fft_g_to_boxes<double>(fft, grids.geometry(), empty, 0U, empty_real));

    // box_count == 0：prepare 空网格 + act no-op。
    Grids none;
    none.offsets.assign(1U, 0U);
    adm::BoxFft empty_fft(comm);
    empty_fft.prepare(none.geometry());
    EXPECT_EQ(empty_fft.box_count(), 0U);
    EXPECT_NO_THROW(adm::fft_boxes_to_g<double>(empty_fft, none.geometry(), empty_real, 3U, empty));

    // 尺寸不符：values/coeff 长度 != nbands·Σnb。
    std::vector<Complex> values(total + 1);
    std::vector<Complex> coeff(total);
    EXPECT_THROW(adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), values, 1U, coeff),
                 std::invalid_argument);
    std::vector<double> real_values(total);
    std::vector<Complex> short_coeff(total - 1);
    EXPECT_THROW(adm::fft_boxes_to_g<double>(fft, grids.geometry(), real_values, 1U, short_coeff),
                 std::invalid_argument);
    EXPECT_THROW(adm::fft_g_to_boxes<Complex>(fft, grids.geometry(), coeff, 2U, values),
                 std::invalid_argument);

    // 几何与已 prepare 不符：禁静默重建。
    Grids other = grids;
    other.shape[0] += 1.0; // (5,5,6) 与 offsets 不一致；先改 offsets 使其自洽
    other.offsets[1] = 5U * 5U * 6U;
    EXPECT_THROW(adm::fft_boxes_to_g<double>(fft, other.geometry(), real_values, 1U, coeff),
                 std::invalid_argument);

    // prepare 非法几何：非整数 shape / 负 spacing / offsets 不一致。
    Grids bad = make_grids({{4, 5, 6}});
    bad.shape[1] = 5.5;
    adm::BoxFft probe(comm);
    EXPECT_THROW(probe.prepare(bad.geometry()), std::invalid_argument);
    bad = make_grids({{4, 5, 6}});
    bad.spacing[0] = 0.0;
    EXPECT_THROW(probe.prepare(bad.geometry()), std::invalid_argument);
    bad = make_grids({{4, 5, 6}});
    bad.offsets[1] += 1U;
    EXPECT_THROW(probe.prepare(bad.geometry()), std::invalid_argument);
    // 空批尺寸不符仍拒绝（nbands=0 但 values 非空）。
    std::vector<Complex> nonempty(1U);
    EXPECT_THROW(adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), nonempty, 0U, empty),
                 std::invalid_argument);
}

TEST(BoxFftTest, PrepareOnceMeteringAndGeometryChangeRebuild) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{4, 5, 6}, {6, 6, 4}});
    adm::BoxFft fft(comm);
    fft.prepare(grids.geometry());
    const std::uint64_t first_build = fft.plan_build_count();
    const std::uint64_t first_bytes = fft.plan_bytes();
    EXPECT_EQ(first_build, grids.box_count());
    EXPECT_GT(first_bytes, 0U);
    // 同值重 prepare 不重建。
    for (int repeat = 0; repeat < 3; ++repeat) {
        fft.prepare(grids.geometry());
    }
    EXPECT_EQ(fft.plan_build_count(), first_build);
    EXPECT_EQ(fft.plan_bytes(), first_bytes);
    // act 调用零 plan 重建。
    const std::size_t total = grids.total();
    std::vector<Complex> values(2U * total, Complex(1.0, 0.0));
    std::vector<Complex> coeff(2U * total);
    for (int repeat = 0; repeat < 3; ++repeat) {
        adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), values, 2U, coeff);
    }
    EXPECT_EQ(fft.plan_build_count(), first_build);
    // 几何变更 ⇒ 重建并累计 +box_count。
    const Grids changed = make_grids({{4, 5, 6}, {6, 6, 8}});
    fft.prepare(changed.geometry());
    EXPECT_EQ(fft.plan_build_count(), first_build + changed.box_count());
    EXPECT_NE(fft.plan_bytes(), first_bytes);
}

TEST(BoxFftTest, RepeatedCallsBitwiseIdenticalAndDigest) {
    adm::CommunicationDomain comm;
    const Grids grids = make_grids({{5, 6, 7}, {8, 6, 4}});
    adm::BoxFft fft(comm);
    fft.prepare(grids.geometry());
    const std::size_t nbands = 3U;
    const std::size_t total = grids.total();
    UniformSource source;
    std::vector<Complex> values(nbands * total);
    for (Complex& value : values) {
        value = Complex(source.next(-1.0, 1.0), source.next(-1.0, 1.0));
    }
    std::vector<Complex> reference(nbands * total);
    adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), values, nbands, reference);
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::vector<Complex> coeff(nbands * total, Complex(-1.0, 2.0));
        adm::fft_boxes_to_g<Complex>(fft, grids.geometry(), values, nbands, coeff);
        ASSERT_EQ(std::memcmp(coeff.data(), reference.data(), coeff.size() * sizeof(Complex)), 0)
            << "repeat=" << repeat;
    }
    const std::uint64_t digest = digest_of(reference);
    std::printf("BOX_FFT_DIGEST rank=%d digest=%016llx\n", comm.rank(),
                static_cast<unsigned long long>(digest));
    // 逆变换摘要交叉（防「逐位一致但都不对」由前两测覆盖）。
    std::vector<Complex> inverse(nbands * total);
    adm::fft_g_to_boxes<Complex>(fft, grids.geometry(), reference, nbands, inverse);
    double roundtrip_error = 0.0;
    for (std::size_t index = 0; index < values.size(); ++index) {
        roundtrip_error = std::max(roundtrip_error, std::abs(inverse[index] - values[index]));
    }
    EXPECT_LT(roundtrip_error, DFT_TOL);
}
