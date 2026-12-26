#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <gtest/gtest.h>
#include <span>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_cache.h"
#include "adm/scf/ewald.h"
#include "adm/scf/forces.h"

// C20（ADR-0077 D3-b/D5 步骤 1）：box 力核 b（∇βY 表 + calc_force_nonlocal_box）。硬门：
//   1. ∇(βY) 表 vs 既有 βY 表的 Cartesian 中心差分（覆盖 l=0/1/2、极点/一般方向）。
//   2. calc_force_nonlocal_box 二次型 vs 手算参考（与 accumulate_nonlocal_force 同式）。
namespace {

using Complex = std::complex<double>;
const adm::CommunicationDomain& world() {
    static const adm::CommunicationDomain DOMAIN;
    return DOMAIN;
}

template <typename T>
std::vector<std::span<const T>> const_spans(const std::vector<std::vector<T>>& items) {
    std::vector<std::span<const T>> spans;
    spans.reserve(items.size());
    for (const std::vector<T>& item : items) {
        spans.emplace_back(item);
    }
    return spans;
}

double beta_radial(double radius) {
    return std::exp(-0.6 * radius) * std::sin(0.7 * radius + 0.2);
}

std::vector<double> make_nodes() {
    std::vector<double> nodes(24, 0.0);
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        nodes[index] = 0.0 + 0.35 * static_cast<double>(index);
    }
    return nodes;
}

constexpr double TABULATE_CUTOFF = 10.0;

void tabulate_reference(const adm::CubicSpline1D& spline, const std::vector<int>& channels,
                        const std::vector<double>& radii, const std::vector<double>& unit,
                        std::vector<double>& values) {
    adm::calc_beta_y_table(spline, std::span<const int>(channels), TABULATE_CUTOFF,
                           std::span<const double>(radii), std::span<const double>(unit),
                           std::span<double>(values));
}

void tabulate_gradient(const adm::CubicSpline1D& spline, const std::vector<int>& channels,
                       const std::vector<double>& radii, const std::vector<double>& unit,
                       std::vector<double>& values) {
    adm::calc_beta_y_gradient(spline, std::span<const int>(channels), TABULATE_CUTOFF,
                              std::span<const double>(radii), std::span<const double>(unit),
                              std::span<double>(values));
}

} // namespace

TEST(BoxForceTest, BetaYGradientMatchesCentralDifference) {
    const std::vector<double> nodes = make_nodes();
    const std::vector<int> channels = {0, 1, 2};
    const std::size_t node_count = nodes.size();
    std::vector<double> values(node_count, 0.0);
    std::vector<std::vector<double>> channel_values(channels.size(),
                                                    std::vector<double>(node_count, 0.0));
    for (std::size_t node = 0; node < node_count; ++node) {
        const double base = beta_radial(nodes[node]);
        channel_values[0][node] = base;
        channel_values[1][node] = base * (1.0 + 0.2 * nodes[node]);
        channel_values[2][node] = base * (1.0 - 0.1 * nodes[node]);
    }
    std::vector<std::span<const double>> spans;
    spans.reserve(channels.size());
    for (const std::vector<double>& channel : channel_values) {
        spans.emplace_back(channel);
    }
    const adm::CubicSpline1D spline =
        adm::CubicSpline1D::vector_valued(std::span<const double>(nodes), spans,
                                          adm::SplineBoundary::NOT_A_KNOT);
    std::size_t rows = 0;
    for (const int angular : channels) {
        rows += 2U * static_cast<std::size_t>(angular) + 1U;
    }
    const std::vector<double> radii = {0.45, 1.10, 2.30, 3.70, 5.20};
    // 单位方向集合：一般方向 + 极点 + 轴点（覆盖 sinθ=0）。
    const std::vector<std::vector<double>> directions = {
        {0.0, 0.0, 1.0},          {1.0, 0.0, 0.0},          {0.0, 1.0, 0.0},
        {0.267261, 0.534522, 0.801784}, {-0.6, 0.0, 0.8},   {0.0, -0.8, 0.6}};
    const std::size_t points = radii.size();
    std::vector<double> unit(3 * points, 0.0);
    for (std::size_t point = 0; point < points; ++point) {
        const std::vector<double>& direction = directions[point % directions.size()];
        unit[3 * point] = direction[0];
        unit[3 * point + 1] = direction[1];
        unit[3 * point + 2] = direction[2];
    }
    std::vector<double> gradient(3 * rows * points, 0.0);
    tabulate_gradient(spline, channels, radii, unit, gradient);

    const double step = 1.0e-5;
    double worst = 0.0;
    for (std::size_t point = 0; point < points; ++point) {
        const double radius = radii[point];
        for (std::size_t component = 0; component < 3U; ++component) {
            std::vector<double> radii_pair(2, 0.0);
            std::vector<double> unit_pair(6, 0.0);
            for (int sign = 0; sign < 2; ++sign) {
                const double delta = sign == 0 ? step : -step;
                double point_position[3] = {radius * unit[3 * point],
                                            radius * unit[3 * point + 1],
                                            radius * unit[3 * point + 2]};
                point_position[component] += delta;
                const double norm = std::sqrt(point_position[0] * point_position[0] +
                                              point_position[1] * point_position[1] +
                                              point_position[2] * point_position[2]);
                radii_pair[sign] = norm;
                unit_pair[3 * sign] = point_position[0] / norm;
                unit_pair[3 * sign + 1] = point_position[1] / norm;
                unit_pair[3 * sign + 2] = point_position[2] / norm;
            }
            std::vector<double> values_pair(rows * 2, 0.0);
            tabulate_reference(spline, channels, radii_pair, unit_pair, values_pair);
            for (std::size_t row = 0; row < rows; ++row) {
                const double derivative =
                    (values_pair[row * 2] - values_pair[row * 2 + 1]) / (2.0 * step);
                const double actual = gradient[(3 * row + component) * points + point];
                const double difference = std::abs(actual - derivative);
                worst = std::max(worst, difference);
            }
        }
    }
    EXPECT_LT(worst, 1.0e-5);
}

TEST(BoxForceTest, BetaYGradientRejectsBadShapes) {
    const std::vector<double> nodes = make_nodes();
    std::vector<double> values(nodes.size(), 0.0);
    for (std::size_t node = 0; node < nodes.size(); ++node) {
        values[node] = beta_radial(nodes[node]);
    }
    const adm::CubicSpline1D spline(std::span<const double>(nodes),
                                    std::span<const double>(values),
                                    adm::SplineBoundary::NOT_A_KNOT);
    const std::vector<int> channels = {0};
    const std::vector<double> radii = {1.0};
    const std::vector<double> unit = {0.0, 0.0, 1.0};
    std::vector<double> wrong_size(2, 0.0);
    EXPECT_THROW(tabulate_gradient(spline, channels, radii, unit, wrong_size),
                 std::invalid_argument);
}

TEST(BoxForceTest, NonlocalBoxQuadraticMatchesManualReference) {
    const adm::CommunicationDomain& cd = world();
    const std::vector<std::vector<int>> angular = {{0, 0}};
    const std::vector<std::int32_t> species_index;
    const std::vector<std::size_t> offsets = {0U, 2U};
    const double volume = 100.0;
    const std::vector<std::vector<double>> coupling = {{0.3, -0.2, 0.25, 0.4}};
    const std::vector<double> occupations = {1.5};
    const double kweight = 0.75;
    const std::vector<Complex> projection = {Complex(0.3, 0.1), Complex(-0.2, 0.05)};
    const std::vector<Complex> gradient = {Complex(0.1, -0.05), Complex(-0.02, 0.03),
                                           Complex(0.04, 0.01), Complex(0.05, 0.02),
                                           Complex(0.07, -0.01), Complex(-0.03, 0.02)};
    std::vector<double> force(3, 0.0);
    const adm::NonlocalForceStatus status = adm::calc_force_nonlocal_box(
        cd, const_spans(angular), species_index, offsets, volume, const_spans(coupling),
        occupations, kweight, projection, gradient, force);
    ASSERT_EQ(status, adm::NonlocalForceStatus::OK);

    const std::size_t nband = occupations.size();
    const double weight = kweight / volume;
    for (std::size_t component = 0; component < 3U; ++component) {
        double quadratic = 0.0;
        for (std::size_t band = 0; band < nband; ++band) {
            double band_sum = 0.0;
            for (std::size_t source = 0; source < 2U; ++source) {
                for (std::size_t target = 0; target < 2U; ++target) {
                    const double entry = coupling[0][source * 2U + target];
                    const Complex value_u = gradient[(source * nband + band) * 3U + component];
                    const Complex value_a = projection[source * nband + band];
                    const Complex target_a = projection[target * nband + band];
                    const Complex target_u = gradient[(target * nband + band) * 3U + component];
                    const Complex term =
                        std::conj(value_u) * target_a + std::conj(value_a) * target_u;
                    band_sum += entry * term.real();
                }
            }
            quadratic += occupations[band] * band_sum;
        }
        EXPECT_NEAR(force[component], -weight * quadratic, 1.0e-15);
    }
}

TEST(BoxForceTest, NonlocalBoxRejectsBadInputs) {
    const adm::CommunicationDomain& cd = world();
    const std::vector<std::vector<int>> angular = {{0}};
    const std::vector<std::int32_t> species_index;
    const std::vector<std::size_t> offsets = {0U, 1U};
    const std::vector<std::vector<double>> coupling = {{1.0}};
    const std::vector<double> occupations = {1.0};
    const std::vector<Complex> projection = {Complex(1.0, 0.0)};
    const std::vector<Complex> gradient = {Complex(1.0, 0.0), Complex(0.0, 1.0),
                                           Complex(-1.0, 0.0)};
    std::vector<double> bad_size(2, 0.0);
    EXPECT_EQ(adm::calc_force_nonlocal_box(cd, const_spans(angular), species_index, offsets, 10.0,
                                           const_spans(coupling), occupations, 1.0, projection,
                                           gradient, bad_size),
              adm::NonlocalForceStatus::BAD_SHAPE);
    std::vector<double> force(3, 0.0);
    EXPECT_EQ(adm::calc_force_nonlocal_box(cd, const_spans(angular), species_index, offsets, 0.0,
                                           const_spans(coupling), occupations, 1.0, projection,
                                           gradient, force),
              adm::NonlocalForceStatus::BAD_VALUE);
    std::vector<Complex> bad_projection = {Complex(0.0, 0.0), Complex(0.0, 0.0)};
    EXPECT_EQ(adm::calc_force_nonlocal_box(cd, const_spans(angular), species_index, offsets, 10.0,
                                           const_spans(coupling), occupations, 1.0, bad_projection,
                                           gradient, force),
              adm::NonlocalForceStatus::BAD_SHAPE);
    std::vector<Complex> nan_projection = {Complex(std::nan(""), 0.0)};
    EXPECT_EQ(adm::calc_force_nonlocal_box(cd, const_spans(angular), species_index, offsets, 10.0,
                                           const_spans(coupling), occupations, 1.0, nan_projection,
                                           gradient, force),
              adm::NonlocalForceStatus::BAD_VALUE);
}

