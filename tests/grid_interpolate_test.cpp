#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/pw/grid_interpolate.h"

// wave-21/W2（ADR-0060 D2/D3/D10/D11）：周期均匀 3D 网格 → 任意目标点的批量插值核。
//
// 参照独立性：解析场按**分数坐标**给出（节点值直接由 f(i/nx, j/ny, k/nz) 采样）；目标点先由
// 分数坐标按 r = frac·cell 搬到笛卡尔，再由**测试侧独立的高斯消元**（与核的伴随矩阵求逆
// 不同路径）解回 frac 作期望值——因此若核的 cell⁻¹（行向量约定）或分数坐标规约出错，误差
// 会立刻显现。跨缝点（frac 分量取 0 / 1−ε / ε）专门入样。
namespace {

using Complex = std::complex<double>;

//: 一圈弧度（避免 M_PI 的 _USE_MATH_DEFINES 平台差异）。
constexpr double TURN_RADIANS = 6.283185307179586476925286766559;

// 周期解析场（跨缝光滑）：cos(2π fx)·sin(2π fy) + 0.5·sin(4π fz)。
double periodic_field(double fraction_x, double fraction_y, double fraction_z) {
    return std::cos(TURN_RADIANS * fraction_x) * std::sin(TURN_RADIANS * fraction_y) +
           0.5 * std::sin(2.0 * TURN_RADIANS * fraction_z);
}

// 网格值采样（(nx,ny,nz) C-order；节点分数坐标 k/n）。
template <typename FieldFunction>
std::vector<double> sample_field(FieldFunction field, std::size_t ngrid_x, std::size_t ngrid_y,
                                 std::size_t ngrid_z) {
    std::vector<double> values(ngrid_x * ngrid_y * ngrid_z);
    for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
                values[(index_x * ngrid_y + index_y) * ngrid_z + index_z] =
                    field(static_cast<double>(index_x) / static_cast<double>(ngrid_x),
                          static_cast<double>(index_y) / static_cast<double>(ngrid_y),
                          static_cast<double>(index_z) / static_cast<double>(ngrid_z));
            }
        }
    }
    return values;
}

//: 正交胞（行 = 晶格矢 a_1/a_2/a_3）。
std::array<double, 9> orthorhombic_cell(double length_x, double length_y, double length_z) {
    return {length_x, 0.0, 0.0, 0.0, length_y, 0.0, 0.0, 0.0, length_z};
}

//: 三斜胞（三轴两两不垂直、行列式非零）：验分数坐标法对非正交胞成立。
std::array<double, 9> triclinic_cell() {
    return {2.0, 0.0, 0.0, 0.7, 1.9, 0.0, 0.4, 0.6, 2.1};
}

// 分数坐标 → 笛卡尔（r = frac·cell：行向量约定，r_j = Σ_i frac_i·cell[i·3 + j]）。
std::array<double, 3> cartesian_of_fraction(const std::array<double, 9>& cell, double fraction_x,
                                            double fraction_y, double fraction_z) {
    return {fraction_x * cell[0] + fraction_y * cell[3] + fraction_z * cell[6],
            fraction_x * cell[1] + fraction_y * cell[4] + fraction_z * cell[7],
            fraction_x * cell[2] + fraction_y * cell[5] + fraction_z * cell[8]};
}

// 独立参考：解 cellᵀ·frac = r（高斯消元 + 部分主元）——与核的伴随矩阵求逆不同路径。
std::array<double, 3> solve_fraction(const std::array<double, 9>& cell, double cart_x,
                                     double cart_y, double cart_z) {
    double matrix[3][4] = {{cell[0], cell[3], cell[6], cart_x},
                           {cell[1], cell[4], cell[7], cart_y},
                           {cell[2], cell[5], cell[8], cart_z}};
    for (std::size_t column = 0; column < 3U; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1U; row < 3U; ++row) {
            if (std::abs(matrix[row][column]) > std::abs(matrix[pivot][column])) {
                pivot = row;
            }
        }
        for (std::size_t entry = 0; entry < 4U; ++entry) {
            std::swap(matrix[column][entry], matrix[pivot][entry]);
        }
        for (std::size_t row = column + 1U; row < 3U; ++row) {
            const double factor = matrix[row][column] / matrix[column][column];
            for (std::size_t entry = column; entry < 4U; ++entry) {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
        }
    }
    std::array<double, 3> fraction{};
    for (std::size_t row = 3U; row-- > 0U;) {
        double sum = matrix[row][3];
        for (std::size_t column = row + 1U; column < 3U; ++column) {
            sum -= matrix[row][column] * fraction[column];
        }
        fraction[row] = sum / matrix[row][row];
    }
    return fraction;
}

// 测试点集（固定种子、确定性；含跨缝与周期平移点）。
struct FractionSamples {
    std::vector<std::array<double, 3>> fractions;
    std::vector<double> cartesian;
};

FractionSamples make_fraction_samples(const std::array<double, 9>& cell, std::size_t random_count) {
    FractionSamples samples;
    // 跨缝 / 极端分数坐标点（缝两侧、含恰在缝上）。
    samples.fractions = {{0.0, 0.0, 0.0},      {1.0 - 1e-9, 0.3, 0.7}, {1e-9, 0.5, 0.5},
                         {0.999999, 0.1, 0.2}, {0.25, 0.75, 0.6},      {0.5, 0.5, 0.5}};
    // 确定性伪随机点（线性同余；不用 <random> 以免平台分布差异）。
    std::uint64_t state = 0x20261218ULL;
    for (std::size_t index = 0; index < random_count; ++index) {
        std::array<double, 3> fraction{};
        for (std::size_t coordinate = 0; coordinate < 3U; ++coordinate) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const double unit = static_cast<double>(state >> 11U) * (1.0 / 9007199254740992.0);
            fraction[coordinate] = unit;
        }
        samples.fractions.push_back(fraction);
    }
    samples.cartesian.reserve(3U * samples.fractions.size());
    for (const std::array<double, 3>& fraction : samples.fractions) {
        const std::array<double, 3> cart =
            cartesian_of_fraction(cell, fraction[0], fraction[1], fraction[2]);
        samples.cartesian.insert(samples.cartesian.end(), cart.begin(), cart.end());
    }
    return samples;
}

// 测试侧独立期望：把笛卡尔目标点用高斯消元解回分数坐标（规约 [0,1)）后算解析场。
double expected_field(const std::array<double, 9>& cell, double cart_x, double cart_y,
                      double cart_z) {
    const std::array<double, 3> fraction = solve_fraction(cell, cart_x, cart_y, cart_z);
    const auto reduce = [](double value) { return value - std::floor(value); };
    return periodic_field(reduce(fraction[0]), reduce(fraction[1]), reduce(fraction[2]));
}

std::vector<double> expected_values(const std::array<double, 9>& cell,
                                    const std::vector<double>& points) {
    const std::size_t point_count = points.size() / 3U;
    std::vector<double> expected(point_count);
    for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
        expected[point_index] =
            expected_field(cell, points[3U * point_index], points[3U * point_index + 1U],
                           points[3U * point_index + 2U]);
    }
    return expected;
}

double max_difference(std::span<const double> left, std::span<const double> right) {
    double worst = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        worst = std::max(worst, std::abs(left[index] - right[index]));
    }
    return worst;
}

std::span<const double> as_span(const std::vector<double>& values) {
    return std::span<const double>(values);
}

std::string format_seconds(double seconds) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.6fs", seconds);
    return std::string(buffer);
}

} // namespace

TEST(GridInterpolateTest, ConstantFieldInterpolatesToConstant) {
    // 常值场：实场 1.0 与复场 2−3i 在任意点都应回到常数（Hermite 基的归一性 + 零导数表）。
    const std::array<double, 9> cell = orthorhombic_cell(7.0, 5.0, 3.0);
    const std::size_t ngrid_x = 5U;
    const std::size_t ngrid_y = 4U;
    const std::size_t ngrid_z = 6U;
    const std::size_t total = ngrid_x * ngrid_y * ngrid_z;

    const std::vector<double> ones(total, 1.0);
    const adm::PeriodicGridInterpolator real_handle(ones, ngrid_x, ngrid_y, ngrid_z, cell);
    EXPECT_EQ(real_handle.component_count(), 1U);
    EXPECT_EQ(real_handle.ngrid_x(), ngrid_x);
    EXPECT_EQ(real_handle.ngrid_y(), ngrid_y);
    EXPECT_EQ(real_handle.ngrid_z(), ngrid_z);

    const FractionSamples samples = make_fraction_samples(cell, 64U);
    std::vector<double> results(samples.fractions.size(), -1.0);
    adm::interpolate_points(real_handle, as_span(samples.cartesian), std::span<double>(results));
    for (const double value : results) {
        EXPECT_NEAR(value, 1.0, 1e-12);
    }

    const std::vector<Complex> constants(total, Complex(2.0, -3.0));
    const adm::PeriodicGridInterpolator complex_handle(constants, ngrid_x, ngrid_y, ngrid_z, cell);
    EXPECT_EQ(complex_handle.component_count(), 2U);
    std::vector<Complex> complex_results(samples.fractions.size());
    adm::interpolate_points(complex_handle, as_span(samples.cartesian),
                            std::span<Complex>(complex_results));
    for (const Complex value : complex_results) {
        EXPECT_NEAR(value.real(), 2.0, 1e-12);
        EXPECT_NEAR(value.imag(), -3.0, 1e-12);
    }

    // 分量访问器：实场只有 1 张表，问第 2 张越界拒绝（分支闭合）。
    EXPECT_NO_THROW((void)real_handle.component(0U));
    EXPECT_THROW((void)real_handle.component(1U), std::out_of_range);
    // cell⁻¹ 可见（9 分量；对角胞的逆应给出 1/L 对角）。
    const std::span<const double> inverse = real_handle.cell_inverse();
    ASSERT_EQ(inverse.size(), 9U);
    EXPECT_NEAR(inverse[0], 1.0 / 7.0, 1e-15);
    EXPECT_NEAR(inverse[4], 1.0 / 5.0, 1e-15);
    EXPECT_NEAR(inverse[8], 1.0 / 3.0, 1e-15);
}

TEST(GridInterpolateTest, PeriodicFieldAcrossSeamOrthorhombicCell) {
    const std::array<double, 9> cell = orthorhombic_cell(6.0, 5.0, 4.0);
    const std::size_t ngrid = 32U;
    const std::vector<double> values = sample_field(periodic_field, ngrid, ngrid, ngrid);
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    const FractionSamples samples = make_fraction_samples(cell, 500U);
    std::vector<double> results(samples.fractions.size());
    adm::interpolate_points(interpolator, as_span(samples.cartesian), std::span<double>(results));
    const std::vector<double> expected = expected_values(cell, samples.cartesian);
    // 32³ 网格实测最大误差 1.36e-4（跨缝点含在内）；判据取 1e-3（7× 余量）。
    EXPECT_LT(max_difference(as_span(results), as_span(expected)), 1e-3);
}

TEST(GridInterpolateTest, TriclinicCellFractionalCoordinates) {
    // 非正交胞：分数坐标法成立（不看胞形状）。若错误假设正交胞，误差会到 O(1)。
    const std::array<double, 9> cell = triclinic_cell();
    const std::size_t ngrid = 32U;
    const std::vector<double> values = sample_field(periodic_field, ngrid, ngrid, ngrid);
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    const FractionSamples samples = make_fraction_samples(cell, 500U);
    std::vector<double> results(samples.fractions.size());
    adm::interpolate_points(interpolator, as_span(samples.cartesian), std::span<double>(results));
    const std::vector<double> expected = expected_values(cell, samples.cartesian);
    EXPECT_LT(max_difference(as_span(results), as_span(expected)), 1e-3);
}

TEST(GridInterpolateTest, InterpolationErrorConvergesWithGridSpacing) {
    // 解析参照独立：h 减半时 4 阶收敛（not-a-knot 三次样条的 O(h⁴)；实测比值 ≈ 21 / 29）。
    const std::array<double, 9> cell = triclinic_cell();
    const FractionSamples samples = make_fraction_samples(cell, 400U);
    const std::vector<double> expected = expected_values(cell, samples.cartesian);
    std::vector<double> errors;
    for (const std::size_t ngrid : {8U, 16U, 32U}) {
        const std::vector<double> values = sample_field(periodic_field, ngrid, ngrid, ngrid);
        const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
        std::vector<double> results(samples.fractions.size());
        adm::interpolate_points(interpolator, as_span(samples.cartesian),
                                std::span<double>(results));
        const double error = max_difference(as_span(results), as_span(expected));
        std::printf("GRID_INTERPOLATE_CONVERGENCE ngrid=%zu max_error=%.6e\n", ngrid, error);
        errors.push_back(error);
    }
    ASSERT_EQ(errors.size(), 3U);
    EXPECT_GT(errors[0] / errors[1], 8.0);
    EXPECT_GT(errors[1] / errors[2], 8.0);
    EXPECT_LT(errors[2], 1e-3);
}

TEST(GridInterpolateTest, PeriodicityUnderLatticeTranslation) {
    // 值周期：r 与 r + a_i（晶格平移）插值结果一致（缝处函数值严格周期）。
    const std::array<double, 9> cell = triclinic_cell();
    const std::size_t ngrid = 16U;
    const std::vector<double> values = sample_field(periodic_field, ngrid, ngrid, ngrid);
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    const FractionSamples samples = make_fraction_samples(cell, 64U);
    std::vector<double> base(samples.fractions.size());
    adm::interpolate_points(interpolator, as_span(samples.cartesian), std::span<double>(base));
    for (std::size_t row = 0; row < 3U; ++row) {
        std::vector<double> shifted = samples.cartesian;
        for (std::size_t point_index = 0; point_index < samples.fractions.size(); ++point_index) {
            for (std::size_t coordinate = 0; coordinate < 3U; ++coordinate) {
                shifted[3U * point_index + coordinate] += cell[3U * row + coordinate];
            }
        }
        std::vector<double> results(samples.fractions.size());
        adm::interpolate_points(interpolator, as_span(shifted), std::span<double>(results));
        EXPECT_LT(max_difference(as_span(results), as_span(base)), 1e-10) << "晶格平移 row=" << row;
    }
}

TEST(GridInterpolateTest, SeamValueContinuousDerivativeDiscontinuous) {
    // 文档明示的已知性质：缝处函数值连续（按 1/nx 的三次插值误差量级），但一阶导不连续
    // （两端一阶导各自单侧逼近，跳变 O(h³) 且实测远大于舍入）。
    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::size_t ngrid = 16U;
    // 只依赖 fx 的场 ⇒ 张量积样条沿 x 退化为 1D 样条（y/z 方向导数全 0 权重贡献）。
    const auto cosine_field = [](double fraction_x, double, double) {
        return std::cos(TURN_RADIANS * fraction_x);
    };
    const std::vector<double> values = sample_field(cosine_field, ngrid, ngrid, ngrid);
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    const double delta = 1e-6;
    const double fraction_zero[3] = {0.0, 0.5, 0.5};
    const double fraction_plus[3] = {delta, 0.5, 0.5};
    const double fraction_minus[3] = {1.0 - delta, 0.5, 0.5};
    const auto values_at = [&](const double fraction[3]) {
        const std::array<double, 3> cart =
            cartesian_of_fraction(cell, fraction[0], fraction[1], fraction[2]);
        const std::vector<double> points(cart.begin(), cart.end());
        std::vector<double> results(1);
        adm::interpolate_points(interpolator, as_span(points), std::span<double>(results));
        return results[0];
    };
    const double value_zero = values_at(fraction_zero);
    const double value_plus = values_at(fraction_plus);
    const double value_minus = values_at(fraction_minus);
    // 值连续：恰在缝上的值 = 解析值 1（节点精确），缝左侧 1−δ 处仍逼近 1。
    EXPECT_NEAR(value_zero, 1.0, 1e-12);
    EXPECT_NEAR(value_minus, 1.0, 1e-6);
    const double slope_right = (value_plus - value_zero) / delta;
    const double slope_left = (value_zero - value_minus) / delta;
    // 解析斜率在缝上为 0；两侧单侧斜率各自 O(h³) 偏离 ⇒ 跳变非零（1D 实测 ≈ 0.126）。
    EXPECT_LT(std::abs(slope_right), 0.2);
    EXPECT_LT(std::abs(slope_left), 0.2);
    EXPECT_GT(std::abs(slope_right - slope_left), 1e-3);
    std::printf("GRID_INTERPOLATE_SEAM slope_left=%.6e slope_right=%.6e jump=%.6e\n", slope_left,
                slope_right, slope_right - slope_left);
}

TEST(GridInterpolateTest, ComplexFieldHandComputedSmallExample) {
    // 手算小例：4×4×4 网格、cell = 4·I（格距 1 Bohr），节点分数坐标 0, 1/4, 1/2, 3/4；
    // 场 = exp(i·2π·fx)，故节点上的实/虚部手算为 {1, i, −1, −i}（与 y/z 无关）。
    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::size_t ngrid = 4U;
    std::vector<Complex> values(ngrid * ngrid * ngrid);
    for (std::size_t index_x = 0; index_x < ngrid; ++index_x) {
        for (std::size_t index_y = 0; index_y < ngrid; ++index_y) {
            for (std::size_t index_z = 0; index_z < ngrid; ++index_z) {
                const double angle =
                    TURN_RADIANS * static_cast<double>(index_x) / static_cast<double>(ngrid);
                values[(index_x * ngrid + index_y) * ngrid + index_z] =
                    Complex(std::cos(angle), std::sin(angle));
            }
        }
    }
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    EXPECT_EQ(interpolator.component_count(), 2U);

    // 节点查询（含跨缝的 x = 5 Bohr ⇒ frac = 1.25 ⇒ 规约 0.25）——样条在节点上精确复现节点值。
    struct Query {
        double cart_x;
        double cart_y;
        double cart_z;
        Complex expected;
    };
    const std::vector<Query> queries = {
        {0.0, 0.0, 0.0, Complex(1.0, 0.0)},
        {1.0, 2.0, 3.0, Complex(0.0, 1.0)},   // frac = (0.25, 0.5, 0.75) ⇒ exp(iπ/2) = i
        {2.0, 0.0, 0.0, Complex(-1.0, 0.0)},  // frac_x = 0.5 ⇒ −1
        {3.0, 1.0, 2.0, Complex(0.0, -1.0)},  // frac_x = 0.75 ⇒ −i
        {5.0, 0.0, 0.0, Complex(0.0, 1.0)},   // 跨缝：frac_x = 1.25 → 0.25 ⇒ i
        {-1.0, 0.0, 0.0, Complex(0.0, -1.0)}, // 负坐标：frac_x = −0.25 → 0.75 ⇒ −i
    };
    std::vector<double> points;
    std::vector<Complex> expected;
    for (const Query& query : queries) {
        points.push_back(query.cart_x);
        points.push_back(query.cart_y);
        points.push_back(query.cart_z);
        expected.push_back(query.expected);
    }
    std::vector<Complex> results(queries.size());
    adm::interpolate_points(interpolator, as_span(points), std::span<Complex>(results));
    for (std::size_t index = 0; index < queries.size(); ++index) {
        EXPECT_NEAR(results[index].real(), expected[index].real(), 1e-12);
        EXPECT_NEAR(results[index].imag(), expected[index].imag(), 1e-12);
    }

    // 「实/虚部分别插值」契约：复场结果 == 实部实场插值 + i·虚部实场插值（逐位）。
    const FractionSamples samples = make_fraction_samples(cell, 128U);
    std::vector<Complex> complex_results(samples.fractions.size());
    adm::interpolate_points(interpolator, as_span(samples.cartesian),
                            std::span<Complex>(complex_results));
    std::vector<double> real_parts(values.size());
    std::vector<double> imaginary_parts(values.size());
    for (std::size_t element = 0; element < values.size(); ++element) {
        real_parts[element] = values[element].real();
        imaginary_parts[element] = values[element].imag();
    }
    const adm::PeriodicGridInterpolator real_handle(real_parts, ngrid, ngrid, ngrid, cell);
    const adm::PeriodicGridInterpolator imaginary_handle(imaginary_parts, ngrid, ngrid, ngrid,
                                                         cell);
    std::vector<double> real_results(samples.fractions.size());
    std::vector<double> imaginary_results(samples.fractions.size());
    adm::interpolate_points(real_handle, as_span(samples.cartesian),
                            std::span<double>(real_results));
    adm::interpolate_points(imaginary_handle, as_span(samples.cartesian),
                            std::span<double>(imaginary_results));
    for (std::size_t index = 0; index < samples.fractions.size(); ++index) {
        EXPECT_EQ(complex_results[index].real(), real_results[index]);
        EXPECT_EQ(complex_results[index].imag(), imaginary_results[index]);
    }
}

TEST(GridInterpolateTest, ComplexSmoothFieldConvergesAcrossSeam) {
    // 复场解析参照：exp(i·2π(fx + 2·fy − fz))（跨缝；实/虚各一张表分别逼近）。
    const std::array<double, 9> cell = triclinic_cell();
    const auto complex_field = [](double fraction_x, double fraction_y, double fraction_z) {
        const double phase = TURN_RADIANS * (fraction_x + 2.0 * fraction_y - fraction_z);
        return Complex(std::cos(phase), std::sin(phase));
    };
    const std::size_t ngrid = 32U;
    std::vector<Complex> values(ngrid * ngrid * ngrid);
    for (std::size_t index_x = 0; index_x < ngrid; ++index_x) {
        for (std::size_t index_y = 0; index_y < ngrid; ++index_y) {
            for (std::size_t index_z = 0; index_z < ngrid; ++index_z) {
                values[(index_x * ngrid + index_y) * ngrid + index_z] =
                    complex_field(static_cast<double>(index_x) / static_cast<double>(ngrid),
                                  static_cast<double>(index_y) / static_cast<double>(ngrid),
                                  static_cast<double>(index_z) / static_cast<double>(ngrid));
            }
        }
    }
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    const FractionSamples samples = make_fraction_samples(cell, 300U);
    std::vector<Complex> results(samples.fractions.size());
    adm::interpolate_points(interpolator, as_span(samples.cartesian), std::span<Complex>(results));
    std::vector<double> worst(1, 0.0);
    for (std::size_t index = 0; index < samples.fractions.size(); ++index) {
        const std::array<double, 3> fraction =
            solve_fraction(cell, samples.cartesian[3U * index], samples.cartesian[3U * index + 1U],
                           samples.cartesian[3U * index + 2U]);
        const auto reduce = [](double value) { return value - std::floor(value); };
        const Complex expected =
            complex_field(reduce(fraction[0]), reduce(fraction[1]), reduce(fraction[2]));
        worst[0] = std::max(worst[0], std::abs(results[index] - expected));
    }
    EXPECT_LT(worst[0], 2e-3);
}

TEST(GridInterpolateTest, RejectsInvalidInputs) {
    const std::size_t small_ngrid = 4U;
    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::vector<double> values(small_ngrid * small_ngrid * small_ngrid, 1.0);
    const adm::PeriodicGridInterpolator interpolator(values, small_ngrid, small_ngrid, small_ngrid,
                                                     cell);

    // 每轴点数低于样条要求（pad 后 4 节点 = NOT_A_KNOT 下限 ⇒ 每轴 ≥ 3）。
    EXPECT_THROW((adm::PeriodicGridInterpolator(values, 2U, 4U, 4U, cell)), std::invalid_argument);
    EXPECT_THROW((adm::PeriodicGridInterpolator(values, 4U, 4U, 2U, cell)), std::invalid_argument);
    EXPECT_THROW((adm::PeriodicGridInterpolator(std::vector<double>(), 0U, 4U, 4U, cell)),
                 std::invalid_argument);
    // values 长 ≠ nx·ny·nz（分布网格 / 局部 slab 也在此被拒：长度不匹配）。
    const std::vector<double> short_values(values.size() - 1U, 1.0);
    EXPECT_THROW((adm::PeriodicGridInterpolator(short_values, 4U, 4U, 4U, cell)),
                 std::invalid_argument);
    // 复场同样拒绝（复标量档）。
    const std::vector<Complex> complex_values(values.size(), Complex(1.0, 0.0));
    EXPECT_THROW((adm::PeriodicGridInterpolator(complex_values, 4U, 4U, 2U, cell)),
                 std::invalid_argument);
    const std::vector<Complex> short_complex(complex_values.size() - 1U, Complex(1.0, 0.0));
    EXPECT_THROW((adm::PeriodicGridInterpolator(short_complex, 4U, 4U, 4U, cell)),
                 std::invalid_argument);
    // cell 非 9 分量 / 奇异 / 含非有限分量。
    const std::vector<double> short_cell = {4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0};
    EXPECT_THROW((adm::PeriodicGridInterpolator(values, 4U, 4U, 4U, short_cell)),
                 std::invalid_argument);
    const std::array<double, 9> singular_cell = {4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0};
    EXPECT_THROW((adm::PeriodicGridInterpolator(values, 4U, 4U, 4U, singular_cell)),
                 std::invalid_argument);
    const std::array<double, 9> nonfinite_cell = {
        4.0, 0.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0, 4.0};
    EXPECT_THROW((adm::PeriodicGridInterpolator(values, 4U, 4U, 4U, nonfinite_cell)),
                 std::invalid_argument);

    // 求值侧：points 长 ≠ 3n。
    const std::vector<double> good_points = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
    std::vector<double> results(2, 0.0);
    adm::interpolate_points(interpolator, as_span(good_points), std::span<double>(results));
    const std::vector<double> short_points = {0.0, 0.0, 0.0, 1.0, 1.0};
    EXPECT_THROW(
        adm::interpolate_points(interpolator, as_span(short_points), std::span<double>(results)),
        std::invalid_argument);
    // 标量档与句柄分量数不匹配（D10 分支闭合：显式拒绝而不是静默取零）。
    std::vector<Complex> complex_results(2);
    EXPECT_THROW(adm::interpolate_points(interpolator, as_span(good_points),
                                         std::span<Complex>(complex_results)),
                 std::invalid_argument);
    const adm::PeriodicGridInterpolator complex_handle(complex_values, 4U, 4U, 4U, cell);
    EXPECT_THROW(
        adm::interpolate_points(complex_handle, as_span(good_points), std::span<double>(results)),
        std::invalid_argument);

    // 空批合法（no-op），实/复两档都成立。
    const std::vector<double> no_points;
    std::vector<double> no_results;
    EXPECT_NO_THROW(
        adm::interpolate_points(interpolator, as_span(no_points), std::span<double>(no_results)));
    std::vector<Complex> no_complex_results;
    EXPECT_NO_THROW(adm::interpolate_points(complex_handle, as_span(no_points),
                                            std::span<Complex>(no_complex_results)));
}

TEST(GridInterpolateTest, NonFiniteCoordinatesPropagateNan) {
    // 分支闭合：非有限目标坐标不抛异常，按浮点语义传播 NaN（不做未定义行为）。
    const std::size_t small_ngrid = 4U;
    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::vector<double> values(small_ngrid * small_ngrid * small_ngrid, 1.0);
    const adm::PeriodicGridInterpolator interpolator(values, small_ngrid, small_ngrid, small_ngrid,
                                                     cell);
    const double infinity = std::numeric_limits<double>::infinity();
    const std::vector<double> points = {
        std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, infinity, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<double> results(3, -1.0);
    EXPECT_NO_THROW(
        adm::interpolate_points(interpolator, as_span(points), std::span<double>(results)));
    EXPECT_TRUE(std::isnan(results[0]));
    EXPECT_TRUE(std::isnan(results[1]));
    EXPECT_NEAR(results[2], 1.0, 1e-12);
}

// ---- wave-22/B2a：几何量插值 stencil（与 W2 evaluate 共享 Hermite 基，唯一实现）------

namespace {

// 确定性伪随机实场（线性同余；不用 <random> 以免平台分布差异）。
std::vector<double> random_field(std::size_t total, std::uint64_t seed) {
    std::vector<double> values(total);
    std::uint64_t state = seed;
    for (std::size_t index = 0; index < total; ++index) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double unit = static_cast<double>(state >> 11U) * (1.0 / 9007199254740992.0);
        values[index] = 2.0 * unit - 1.0;
    }
    return values;
}

// stencil 稀疏乘（消费口径，头文件 build_interpolation_stencil 注释）：k 升序累积、table·weight 乘序。
std::vector<double> apply_stencil(const adm::CubicSpline3D& spline,
                                  std::span<const double> weights,
                                  std::span<const std::int64_t> offsets, std::size_t npoints) {
    std::vector<double> values(npoints, 0.0);
    for (std::size_t point = 0; point < npoints; ++point) {
        double total = 0.0;
        for (std::size_t entry = 0; entry < 64U; ++entry) {
            const std::size_t column = 64U * point + entry;
            const std::size_t table_index = entry % 8U;
            const std::span<const double> table = spline.hermite_table(table_index);
            const auto node_offset = static_cast<std::size_t>(offsets[column]);
            total += table[node_offset] * weights[column];
        }
        values[point] = total;
    }
    return values;
}

} // namespace

TEST(GridInterpolateTest, StencilSparseMultiplyMatchesW2EvaluateWithin1e12) {
    // 门 1：stencil 稀疏乘 vs W2 evaluate 逐点 ≤1e-12（随机场 + 随机点含周期 wrap 点；
    // ≥2 组网格尺寸）。同一个 W2 句柄的 8 张 Hermite 表被 stencil 稀疏乘消费。
    struct Case {
        std::array<double, 9> cell;
        std::size_t ngrid_x;
        std::size_t ngrid_y;
        std::size_t ngrid_z;
    };
    const std::vector<Case> cases = {
        {orthorhombic_cell(6.0, 5.0, 4.0), 8U, 8U, 8U},
        {triclinic_cell(), 5U, 6U, 7U},
    };
    for (const Case& item : cases) {
        const std::size_t total = item.ngrid_x * item.ngrid_y * item.ngrid_z;
        const std::vector<double> values = random_field(total, 0x20261219ULL + total);
        const adm::PeriodicGridInterpolator interpolator(values, item.ngrid_x, item.ngrid_y,
                                                         item.ngrid_z, item.cell);
        const adm::CubicSpline3D& spline = interpolator.component(0U);
        ASSERT_EQ(spline.ngrid_x(), item.ngrid_x + 1U);
        ASSERT_EQ(spline.hermite_table(0U).size(), (item.ngrid_x + 1U) * (item.ngrid_y + 1U) *
                                                       (item.ngrid_z + 1U));

        // 目标点：跨缝 / 周期平移（frac < 0 与 ≥ 1）/ 恰在网格节点 + 确定性随机点。
        FractionSamples samples = make_fraction_samples(item.cell, 200U);
        const std::size_t point_count = samples.fractions.size();
        std::vector<double> weights(64U * point_count, 0.0);
        std::vector<std::int64_t> offsets(64U * point_count, -1);
        adm::build_interpolation_stencil(samples.cartesian, point_count, item.ngrid_x,
                                         item.ngrid_y, item.ngrid_z, item.cell,
                                         std::span<double>(weights),
                                         std::span<std::int64_t>(offsets));
        // 偏移全部落在 pad+wrap 表的 C-order 索引空间内。
        const std::size_t padded_total =
            (item.ngrid_x + 1U) * (item.ngrid_y + 1U) * (item.ngrid_z + 1U);
        for (const std::int64_t offset : offsets) {
            ASSERT_GE(offset, 0);
            ASSERT_LT(static_cast<std::size_t>(offset), padded_total);
        }
        const std::vector<double> stencil_values =
            apply_stencil(spline, std::span<const double>(weights),
                          std::span<const std::int64_t>(offsets), point_count);
        std::vector<double> reference(point_count, 0.0);
        adm::interpolate_points(interpolator, as_span(samples.cartesian),
                                std::span<double>(reference));
        const double worst = max_difference(as_span(stencil_values), as_span(reference));
        std::printf("STENCIL_VS_W2 nx=%zu ny=%zu nz=%zu npoints=%zu max_abs_diff=%.6e\n",
                    item.ngrid_x, item.ngrid_y, item.ngrid_z, point_count, worst);
        EXPECT_LE(worst, 1e-12);
    }
}

TEST(GridInterpolateTest, StencilReproducesNodesAndPropagatesNonFiniteCoordinates) {
    // 网格节点上的目标点：stencil 精确复现节点值；非有限坐标按 W2 语义传播 NaN；
    // 空批合法（no-op）。
    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::size_t ngrid = 4U;
    const std::vector<double> values = random_field(ngrid * ngrid * ngrid, 0x51ULL);
    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);
    const adm::CubicSpline3D& spline = interpolator.component(0U);
    // 节点 (1,2,3) 的笛卡尔坐标 = frac·cell。
    const std::array<double, 3> node = cartesian_of_fraction(cell, 0.25, 0.5, 0.75);
    const std::vector<double> points = {
        node[0], node[1], node[2],
        std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0,
        std::numeric_limits<double>::infinity(), 0.0, 0.0,
    };
    const std::size_t point_count = 3U;
    std::vector<double> weights(64U * point_count, 0.0);
    std::vector<std::int64_t> offsets(64U * point_count, -1);
    adm::build_interpolation_stencil(points, point_count, ngrid, ngrid, ngrid, cell,
                                     std::span<double>(weights),
                                     std::span<std::int64_t>(offsets));
    const std::vector<double> stencil_values =
        apply_stencil(spline, std::span<const double>(weights),
                      std::span<const std::int64_t>(offsets), point_count);
    // 节点上的值 = 节点字段值（(ix·ny+iy)·nz+iz = (1·4+2)·4+3 = 27）。
    EXPECT_NEAR(stencil_values[0], values[(1U * ngrid + 2U) * ngrid + 3U], 1e-14);
    std::vector<double> reference(point_count, 0.0);
    adm::interpolate_points(interpolator, as_span(points), std::span<double>(reference));
    EXPECT_NEAR(stencil_values[0], reference[0], 1e-14);
    EXPECT_TRUE(std::isnan(stencil_values[1]));
    EXPECT_TRUE(std::isnan(stencil_values[2]));
    // 空批：不写任何项、不抛异常。
    adm::build_interpolation_stencil(std::vector<double>(), 0U, ngrid, ngrid, ngrid, cell,
                                     std::span<double>(), std::span<std::int64_t>());
}

TEST(GridInterpolateTest, StencilRejectsInvalidInputs) {
    // 分支闭合：尺寸不符 / 每轴点数 < 3 / cell 非法 显式 std::invalid_argument。
    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::vector<double> points = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
    std::vector<double> weights(128U, 0.0);
    std::vector<std::int64_t> offsets(128U, 0);
    // 合法基线（2 点）。
    EXPECT_NO_THROW(adm::build_interpolation_stencil(points, 2U, 4U, 4U, 4U, cell,
                                                     std::span<double>(weights),
                                                     std::span<std::int64_t>(offsets)));
    // points 长 ≠ 3·npoints。
    EXPECT_THROW(adm::build_interpolation_stencil(points, 3U, 4U, 4U, 4U, cell,
                                                  std::span<double>(weights),
                                                  std::span<std::int64_t>(offsets)),
                 std::invalid_argument);
    // weights / offsets 长 ≠ 64·npoints。
    std::vector<double> short_weights(127U, 0.0);
    EXPECT_THROW(adm::build_interpolation_stencil(points, 2U, 4U, 4U, 4U, cell,
                                                  std::span<double>(short_weights),
                                                  std::span<std::int64_t>(offsets)),
                 std::invalid_argument);
    std::vector<std::int64_t> short_offsets(127U, 0);
    EXPECT_THROW(adm::build_interpolation_stencil(points, 2U, 4U, 4U, 4U, cell,
                                                  std::span<double>(weights),
                                                  std::span<std::int64_t>(short_offsets)),
                 std::invalid_argument);
    // 每轴点数 < 3（pad 后 4 节点 = NOT_A_KNOT 下限）。
    EXPECT_THROW(adm::build_interpolation_stencil(points, 2U, 2U, 4U, 4U, cell,
                                                  std::span<double>(weights),
                                                  std::span<std::int64_t>(offsets)),
                 std::invalid_argument);
    // cell 非 9 分量 / 奇异 / 非有限。
    const std::vector<double> short_cell = {4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0};
    EXPECT_THROW(adm::build_interpolation_stencil(points, 2U, 4U, 4U, 4U, short_cell,
                                                  std::span<double>(weights),
                                                  std::span<std::int64_t>(offsets)),
                 std::invalid_argument);
    const std::array<double, 9> singular_cell = {4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0};
    EXPECT_THROW(adm::build_interpolation_stencil(points, 2U, 4U, 4U, 4U, singular_cell,
                                                  std::span<double>(weights),
                                                  std::span<std::int64_t>(offsets)),
                 std::invalid_argument);
    const std::array<double, 9> nonfinite_cell = {
        4.0, 0.0, 0.0, 0.0, std::numeric_limits<double>::infinity(), 0.0, 0.0, 0.0, 4.0};
    EXPECT_THROW(adm::build_interpolation_stencil(points, 2U, 4U, 4U, 4U, nonfinite_cell,
                                                  std::span<double>(weights),
                                                  std::span<std::int64_t>(offsets)),
                 std::invalid_argument);
}

TEST(GridInterpolateTest, SharedHermiteBasisAndTableAccessorContract) {
    // 共享 Hermite 基（唯一实现）自洽：节点处 weight 只落在节点函数值（value 权重 1、导数 0）；
    // 区间外外推支 weight[0][1] = query − node；表访问器越界抛 std::out_of_range。
    const std::vector<double> nodes = {0.0, 0.25, 0.5, 0.75, 1.0};
    const adm::HermiteBasis on_node = adm::calc_hermite_basis(nodes, 0.5);
    EXPECT_EQ(on_node.node[0], 2U);
    EXPECT_EQ(on_node.node[1], 3U);
    EXPECT_NEAR(on_node.weight[0][0], 1.0, 1e-15);
    EXPECT_NEAR(on_node.weight[1][0], 0.0, 1e-15);
    EXPECT_NEAR(on_node.weight[0][1], 0.0, 1e-15);
    EXPECT_NEAR(on_node.weight[1][1], 0.0, 1e-15);
    const adm::HermiteBasis below = adm::calc_hermite_basis(nodes, -0.5);
    EXPECT_EQ(below.node[0], 0U);
    EXPECT_EQ(below.node[1], 0U);
    EXPECT_NEAR(below.weight[0][0], 1.0, 1e-15);
    EXPECT_NEAR(below.weight[0][1], -0.5, 1e-15);
    const adm::HermiteBasis above = adm::calc_hermite_basis(nodes, 1.5);
    EXPECT_EQ(above.node[0], 4U);
    EXPECT_NEAR(above.weight[0][1], 0.5, 1e-15);
    // 区间内值的权重归一性（h00 + h01 = 1）在一般点成立；两点下标相邻。
    const adm::HermiteBasis middle = adm::calc_hermite_basis(nodes, 0.3);
    EXPECT_EQ(middle.node[1], middle.node[0] + 1U);
    EXPECT_NEAR(middle.weight[0][0] + middle.weight[1][0], 1.0, 1e-15);

    const std::array<double, 9> cell = orthorhombic_cell(4.0, 4.0, 4.0);
    const std::size_t ngrid = 4U;
    const std::vector<double> ones(ngrid * ngrid * ngrid, 1.0);
    const adm::PeriodicGridInterpolator interpolator(ones, ngrid, ngrid, ngrid, cell);
    const adm::CubicSpline3D& spline = interpolator.component(0U);
    EXPECT_EQ(spline.HERMITE_TABLE_COUNT, 8U);
    const std::size_t padded_count = (ngrid + 1U) * (ngrid + 1U) * (ngrid + 1U);
    for (std::size_t table = 0; table < 8U; ++table) {
        EXPECT_EQ(spline.hermite_table(table).size(), padded_count);
    }
    EXPECT_THROW((void)spline.hermite_table(8U), std::out_of_range);
}

TEST(GridInterpolateTest, PrebuiltReuseIsDeterministicAndSetupCostMeasured) {
    // 构建/求值分离：同一句柄反复求值（逐位一致、与重建逐位一致），并实测建表 vs 求值耗时
    // （A1 报告 Q9 口径）。**不做计时门**（A1 报告对计时门的批评：并发/机器负载下脆弱）：
    //   - 建表在 CubicSpline3D 内串行（消费冻结实现），求值按 OMP env 并行；
    //   - 实测耗时随 OMP_NUM_THREADS 与本机可用 CPU 拓扑变化（本机 6 线程 ≈ 0.16 ms / 10⁴ 点，
    //     但线程数 ≥ 8 时 WSL2 上的线程组唤醒使该批耗时反升到 ~8 ms，属环境现象不是核性质）；
    //   - 故本用例只打印实测数（供验收记录引用），硬判据是复用/重建的**逐位一致性**。
    const std::array<double, 9> cell = triclinic_cell();
    const std::size_t ngrid = 24U;
    const std::vector<double> values = sample_field(periodic_field, ngrid, ngrid, ngrid);
    const FractionSamples samples = make_fraction_samples(cell, 9990U);
    ASSERT_EQ(samples.fractions.size(), 9996U);

    const adm::PeriodicGridInterpolator interpolator(values, ngrid, ngrid, ngrid, cell);

    // 预热：连续求值 8 次（同一批 10⁴ 点），把 OpenMP 线程组创建/唤醒成本排除在计时之外。
    std::vector<double> reference(samples.fractions.size());
    for (std::size_t warmup = 0; warmup < 8U; ++warmup) {
        std::vector<double> warmup_results(samples.fractions.size());
        adm::interpolate_points(interpolator, as_span(samples.cartesian),
                                std::span<double>(warmup_results));
        reference = warmup_results;
    }

    // 求值计时：3 次背靠背取最小值（去抖；计时不冒充逐位精确）。
    double evaluate_seconds = std::numeric_limits<double>::infinity();
    for (std::size_t trial = 0; trial < 3U; ++trial) {
        std::vector<double> results(samples.fractions.size());
        const auto evaluate_begin = std::chrono::steady_clock::now();
        adm::interpolate_points(interpolator, as_span(samples.cartesian),
                                std::span<double>(results));
        const auto evaluate_finish = std::chrono::steady_clock::now();
        evaluate_seconds =
            std::min(evaluate_seconds,
                     std::chrono::duration<double>(evaluate_finish - evaluate_begin).count());
    }

    // 建表计时：3 次取最小值；同时钉住「重建句柄的求值结果与预建句柄逐位一致」（构造确定性）。
    double build_seconds = std::numeric_limits<double>::infinity();
    std::vector<double> rebuilt_results(samples.fractions.size(), -1.0);
    for (std::size_t trial = 0; trial < 3U; ++trial) {
        const auto build_begin = std::chrono::steady_clock::now();
        const adm::PeriodicGridInterpolator rebuilt(values, ngrid, ngrid, ngrid, cell);
        const auto build_finish = std::chrono::steady_clock::now();
        build_seconds = std::min(build_seconds,
                                 std::chrono::duration<double>(build_finish - build_begin).count());
        adm::interpolate_points(rebuilt, as_span(samples.cartesian),
                                std::span<double>(rebuilt_results));
    }

    // 复用：同一句柄再求值 4 次，结果逐位一致（句柄只读、无隐藏状态）；重建句柄同样逐位一致。
    for (std::size_t index = 0; index < reference.size(); ++index) {
        ASSERT_EQ(rebuilt_results[index], reference[index]);
    }
    for (std::size_t repeat = 0; repeat < 4U; ++repeat) {
        std::vector<double> again(samples.fractions.size(), -1.0);
        adm::interpolate_points(interpolator, as_span(samples.cartesian), std::span<double>(again));
        for (std::size_t index = 0; index < again.size(); ++index) {
            ASSERT_EQ(again[index], reference[index]);
        }
    }

    const char* const threads_text = std::getenv("OMP_NUM_THREADS");
    std::printf("GRID_INTERPOLATE_TIMING build_24cube=%s eval_1e4_points=%s build_over_eval=%.1f "
                "omp_threads_env=%s\n",
                format_seconds(build_seconds).c_str(), format_seconds(evaluate_seconds).c_str(),
                build_seconds / evaluate_seconds, threads_text == nullptr ? "unset" : threads_text);
}

// ---------------------------------------------------------------------------------------------
// wave-39/W3I（ADR-0085 增补 A2）：球格点紧凑张量积 stencil（每点 24 权 + 3 基下标）的构造性质。
// 用测试内显式 512 展开对拍：节点精确复现、一次多项式精确复现、512 下标互异且落在未 padded
// 网格内、权重行和 = 1、轴点数下限 8 与表长不符的显式拒绝。
// ---------------------------------------------------------------------------------------------
namespace {

std::array<double, 9> diagonal_cell(double side) {
    return {side, 0.0, 0.0, 0.0, side, 0.0, 0.0, 0.0, side};
}

} // namespace

TEST(GridInterpolateTest, CompactSphericalLagrangeStencilReproducesNodesAndPolynomials) {
    constexpr std::size_t NGRID = 10U;
    const std::array<double, 9> cell = diagonal_cell(10.0);
    const std::vector<double> points = {3.0, 4.0, 5.0, 3.37, 4.91, 3.64};
    constexpr std::size_t COUNT = 2U;
    constexpr std::size_t NODES = adm::SPHERICAL_NODES;
    std::vector<double> weights(adm::SPHERICAL_WEIGHTS * COUNT, 0.0);
    std::vector<std::int64_t> bases(adm::SPHERICAL_BASES * COUNT, 0);
    adm::build_spherical_lagrange_stencil(points, COUNT, NGRID, NGRID, NGRID, cell,
                                          std::span<double>(weights),
                                          std::span<std::int64_t>(bases));
    const std::size_t grid_points = NGRID * NGRID * NGRID;
    for (std::size_t point = 0; point < COUNT; ++point) {
        std::vector<std::int64_t> row;
        row.reserve(NODES * NODES * NODES);
        for (std::size_t component = 0; component < 3U; ++component) {
            const std::int64_t base = bases[point * 3U + component];
            EXPECT_GE(base, 0);
            EXPECT_LT(static_cast<std::size_t>(base), NGRID);
        }
        for (std::size_t component = 0; component < 3U; ++component) {
            double component_sum = 0.0;
            for (std::size_t node = 0; node < NODES; ++node) {
                component_sum += weights[point * adm::SPHERICAL_WEIGHTS +
                                    component * NODES + node];
            }
            EXPECT_NEAR(component_sum, 1.0, 1e-13);
        }
        for (std::size_t node_x = 0; node_x < NODES; ++node_x) {
            const std::int64_t index_x = (bases[point * 3U] + static_cast<std::int64_t>(node_x) - 3 +
                                     static_cast<std::int64_t>(NGRID)) %
                                    static_cast<std::int64_t>(NGRID);
            for (std::size_t node_y = 0; node_y < NODES; ++node_y) {
                const std::int64_t index_y = (bases[point * 3U + 1U] + static_cast<std::int64_t>(node_y) -
                                         3 + static_cast<std::int64_t>(NGRID)) %
                                        static_cast<std::int64_t>(NGRID);
                for (std::size_t node_z = 0; node_z < NODES; ++node_z) {
                    const std::int64_t index_z = (bases[point * 3U + 2U] + static_cast<std::int64_t>(node_z) -
                                             3 + static_cast<std::int64_t>(NGRID)) %
                                            static_cast<std::int64_t>(NGRID);
                    row.push_back((index_x * static_cast<std::int64_t>(NGRID) + index_y) *
                                      static_cast<std::int64_t>(NGRID) + index_z);
                }
            }
        }
        std::sort(row.begin(), row.end());
        for (std::size_t entry = 1U; entry < row.size(); ++entry) {
            ASSERT_GE(row.front(), 0);
            ASSERT_LT(static_cast<std::size_t>(row.back()), grid_points);
            ASSERT_NE(row[entry - 1U], row[entry]) << "同点 512 个下标须互不相同";
        }
    }
    // 节点精确复现：恰在节点 (3,4,5) ⇒ 该轴 u = 0 ⇒ 1D 权仅 L_3 = 1，512 展开只有单 1.0。
    const std::int64_t node_offset = (3 * static_cast<std::int64_t>(NGRID) + 4) *
                                         static_cast<std::int64_t>(NGRID) + 5;
    std::size_t nonzero = 0U;
    double node_weight = 0.0;
    for (std::size_t node_x = 0; node_x < NODES; ++node_x) {
        for (std::size_t node_y = 0; node_y < NODES; ++node_y) {
            for (std::size_t node_z = 0; node_z < NODES; ++node_z) {
                const double value =
                    (weights[node_x] * weights[NODES + node_y]) * weights[2U * NODES + node_z];
                if (value != 0.0) {
                    ++nonzero;
                    node_weight = value;
                }
            }
        }
    }
    EXPECT_EQ(nonzero, 1U);
    EXPECT_DOUBLE_EQ(node_weight, 1.0);
    EXPECT_EQ(bases[0], 3);
    EXPECT_EQ(bases[1], 4);
    EXPECT_EQ(bases[2], 5);
    // 一次多项式精确复现（x + 2y − 3z）：非节点点的显式 512 展开精确等于多项式在该点的值。
    const std::size_t shift = adm::SPHERICAL_WEIGHTS;
    const double expected_x = points[3U] + 2.0 * points[4U] - 3.0 * points[5U];
    double gathered_x = 0.0;
    for (std::size_t node_x = 0; node_x < NODES; ++node_x) {
        const std::int64_t index_x = (bases[3U] + static_cast<std::int64_t>(node_x) - 3 +
                                 static_cast<std::int64_t>(NGRID)) % static_cast<std::int64_t>(NGRID);
        for (std::size_t node_y = 0; node_y < NODES; ++node_y) {
            const std::int64_t index_y = (bases[4U] + static_cast<std::int64_t>(node_y) - 3 +
                                     static_cast<std::int64_t>(NGRID)) % static_cast<std::int64_t>(NGRID);
            for (std::size_t node_z = 0; node_z < NODES; ++node_z) {
                const std::int64_t index_z = (bases[5U] + static_cast<std::int64_t>(node_z) - 3 +
                                         static_cast<std::int64_t>(NGRID)) % static_cast<std::int64_t>(NGRID);
                const double value = (weights[shift + node_x] *
                                      weights[shift + NODES + node_y]) *
                                     weights[shift + 2U * NODES + node_z];
                gathered_x += value * (static_cast<double>(index_x) + 2.0 * static_cast<double>(index_y) -
                                       3.0 * static_cast<double>(index_z));
            }
        }
    }
    EXPECT_NEAR(gathered_x, expected_x, 1e-12);
    EXPECT_EQ(node_offset, 345);
}

TEST(GridInterpolateTest, CompactSphericalLagrangeStencilRejectsShortAxisAndBadSizes) {
    const std::array<double, 9> cell = diagonal_cell(8.0);
    const std::vector<double> points = {1.0, 1.0, 1.0};
    std::vector<double> weights(adm::SPHERICAL_WEIGHTS, 0.0);
    std::vector<std::int64_t> bases(adm::SPHERICAL_BASES, 0);
    EXPECT_THROW(adm::build_spherical_lagrange_stencil(points, 1U, 7U, 8U, 8U, cell,
                                                       std::span<double>(weights),
                                                       std::span<std::int64_t>(bases)),
                 std::invalid_argument);
    std::vector<double> short_weights(64U, 0.0);
    EXPECT_THROW(adm::build_spherical_lagrange_stencil(points, 1U, 8U, 8U, 8U, cell,
                                                       std::span<double>(short_weights),
                                                       std::span<std::int64_t>(bases)),
                 std::invalid_argument);
    std::vector<std::int64_t> short_bases(64U, 0);
    EXPECT_THROW(adm::build_spherical_lagrange_stencil(points, 1U, 8U, 8U, 8U, cell,
                                                       std::span<double>(weights),
                                                       std::span<std::int64_t>(short_bases)),
                 std::invalid_argument);
    EXPECT_NO_THROW(adm::build_spherical_lagrange_stencil(std::span<const double>(), 0U, 8U, 8U,
                                                          8U, cell, std::span<double>(),
                                                          std::span<std::int64_t>()));
}

