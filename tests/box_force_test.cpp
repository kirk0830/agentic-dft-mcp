#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_cache.h"
#include "adm/scf/box_force.h"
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


// ADR-0085 A3.1（W4-2）：通用收缩核（去算符语境）硬门：手算参考 + 尺寸/数值守卫。
TEST(BoxForceTest, GradientTableForceMatchesManualAndGuards) {
    const std::size_t natom = 2;
    const std::size_t npoint = 3;
    const std::size_t nband = 2;
    const std::vector<Complex> psi = {
        Complex(1.0, -0.5), Complex(0.2, 0.3), Complex(-0.4, 0.7),
        Complex(0.5, 0.1), Complex(-0.3, -0.2), Complex(0.6, 0.9),
    };
    const std::vector<double> weights = {0.5, 0.25, 0.125};
    const std::vector<double> gradient = {1.0, 2.0, 3.0, -4.0, 0.5, 0.25, 2.0, -1.0, 0.75};
    const std::vector<std::int32_t> atom_of_point = {0, 1, 0};
    const std::vector<double> band_weights = {1.5, -0.5};
    const double normalization = 0.75;
    std::vector<double> force(3U * natom, 0.0);
    EXPECT_EQ(adm::calc_gradient_table_force(psi, weights, gradient, atom_of_point, band_weights,
                                             normalization, natom, force),
              adm::BoxForceStatus::OK);
    std::vector<double> reference(3U * natom, 0.0);
    for (std::size_t point = 0; point < npoint; ++point) {
        double density_weight = 0.0;
        for (std::size_t band = 0; band < nband; ++band) {
            density_weight += band_weights[band] * std::norm(psi[band * npoint + point]);
        }
        const double factor = normalization * weights[point] * density_weight;
        const std::size_t atom = static_cast<std::size_t>(atom_of_point[point]);
        for (std::size_t component = 0; component < 3U; ++component) {
            reference[3U * atom + component] += factor * gradient[3U * point + component];
        }
    }
    for (std::size_t index = 0; index < force.size(); ++index) {
        EXPECT_NEAR(force[index], reference[index], 1.0e-14);
    }
    // 守卫：尺寸不符 BAD_SHAPE；非有限/原子越界 BAD_VALUE；空点集合法
    std::vector<double> bad_weights = {0.5, 0.25};
    EXPECT_EQ(adm::calc_gradient_table_force(psi, bad_weights, gradient, atom_of_point,
                                             band_weights, normalization, natom, force),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<double> nan_gradient = gradient;
    nan_gradient[2] = std::nan("");
    EXPECT_EQ(adm::calc_gradient_table_force(psi, weights, nan_gradient, atom_of_point,
                                             band_weights, normalization, natom, force),
              adm::BoxForceStatus::BAD_VALUE);
    std::vector<std::int32_t> bad_atoms = {0, 2, 0};
    EXPECT_EQ(adm::calc_gradient_table_force(psi, weights, gradient, bad_atoms, band_weights,
                                             normalization, natom, force),
              adm::BoxForceStatus::BAD_VALUE);
    std::vector<double> small_force(6U, 7.0);
    EXPECT_EQ(adm::calc_gradient_table_force({}, {}, {}, {}, {}, normalization, natom,
                                             small_force),
              adm::BoxForceStatus::OK);
    for (const double value : small_force) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
}

TEST(BoxForceTest, QuadraticForceContractionMatchesManualAndGuards) {
    const std::size_t natom = 2;
    const std::size_t rank = 4;
    const std::size_t nband = 2;
    const std::vector<Complex> projection = {
        Complex(1.0, 0.5), Complex(-0.2, 0.7), Complex(0.4, -0.3), Complex(-0.8, 0.1),
        Complex(0.3, -0.6), Complex(0.9, 0.2), Complex(-0.5, -0.4), Complex(0.7, 0.8),
    };
    std::vector<Complex> projection_gradient(3U * nband * rank, Complex{});
    for (std::size_t index = 0; index < projection_gradient.size(); ++index) {
        projection_gradient[index] = Complex(0.1 * static_cast<double>(index + 1U),
                                  -0.05 * static_cast<double>(index + 2U));
    }
    const std::vector<std::vector<double>> blocks = {
        {2.0}, {1.0, 0.2, 0.1, 0.2, 0.5, -0.3, 0.1, -0.3, 0.75}};
    const std::vector<std::size_t> offsets = {0U, 1U, 4U};
    const std::vector<std::int32_t> atom_of_column = {0, 0, 1, 1};
    const std::vector<double> band_weights = {1.25, -0.75};
    const double normalization = -0.5;
    std::vector<std::span<const double>> block_spans;
    for (const std::vector<double>& block : blocks) {
        block_spans.emplace_back(block);
    }
    std::vector<double> force(3U * natom, 0.0);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(projection, projection_gradient, block_spans, offsets,
                                                    atom_of_column, band_weights, normalization,
                                                    natom, force),
              adm::BoxForceStatus::OK);
    // 手算 D·A
    std::vector<Complex> d_projection(nband * rank, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        d_projection[band * rank + 0U] = 2.0 * projection[band * rank + 0U];
        for (std::size_t target = 0; target < 3U; ++target) {
            Complex total{};
            for (std::size_t source = 0; source < 3U; ++source) {
                const double value =
                    blocks[1][target * 3U + source];
                total += value * projection[band * rank + 1U + source];
            }
            d_projection[band * rank + 1U + target] = total;
        }
    }
    std::vector<double> reference(3U * natom, 0.0);
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t column = 0; column < rank; ++column) {
            const std::size_t atom = static_cast<std::size_t>(atom_of_column[column]);
            for (std::size_t component = 0; component < 3U; ++component) {
                const Complex u_value = projection_gradient[(band * rank + column) * 3U + component];
                const Complex d_value = d_projection[band * rank + column];
                reference[3U * atom + component] +=
                    normalization * band_weights[band] * (std::conj(d_value) * u_value).real();
            }
        }
    }
    for (std::size_t index = 0; index < force.size(); ++index) {
        EXPECT_NEAR(force[index], reference[index], 1.0e-13);
    }
    // 守卫：块长/偏移/梯度长 BAD_SHAPE；非有限/列原子越界 BAD_VALUE；空 rank 合法
    const std::vector<std::vector<double>> bad_blocks = {{2.0, 0.0}, {1.0, 0.2, 0.2, 0.5}};
    std::vector<std::span<const double>> bad_spans;
    for (const std::vector<double>& block : bad_blocks) {
        bad_spans.emplace_back(block);
    }
    EXPECT_EQ(adm::calc_quadratic_force_contraction(projection, projection_gradient, bad_spans, offsets,
                                                    atom_of_column, band_weights, normalization,
                                                    natom, force),
              adm::BoxForceStatus::BAD_SHAPE);
    const std::vector<std::size_t> bad_offsets = {0U, 1U, 5U};
    EXPECT_EQ(adm::calc_quadratic_force_contraction(projection, projection_gradient, block_spans, bad_offsets,
                                                    atom_of_column, band_weights, normalization,
                                                    natom, force),
              adm::BoxForceStatus::BAD_SHAPE);
    const std::vector<Complex> short_gradient(projection_gradient.size() - 3U, Complex{1.0, 0.0});
    EXPECT_EQ(adm::calc_quadratic_force_contraction(projection, short_gradient, block_spans, offsets,
                                                    atom_of_column, band_weights, normalization,
                                                    natom, force),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<Complex> nan_projection = projection;
    nan_projection[0] = Complex(std::nan(""), 0.0);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(nan_projection, projection_gradient, block_spans, offsets,
                                                    atom_of_column, band_weights, normalization,
                                                    natom, force),
              adm::BoxForceStatus::BAD_VALUE);
    const std::vector<std::int32_t> bad_atoms = {0, 0, 1, 3};
    EXPECT_EQ(adm::calc_quadratic_force_contraction(projection, projection_gradient, block_spans, offsets,
                                                    bad_atoms, band_weights, normalization, natom,
                                                    force),
              adm::BoxForceStatus::BAD_VALUE);
    std::vector<double> empty_force(3U * natom, 5.0);
    const std::vector<std::span<const double>> no_blocks;
    const std::vector<std::size_t> zero_offsets = {0U};
    EXPECT_EQ(adm::calc_quadratic_force_contraction({}, {}, no_blocks, zero_offsets, {},
                                                    {}, normalization, natom, empty_force),
              adm::BoxForceStatus::OK);
    for (const double value : empty_force) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
}

TEST(BoxForceTest, QuadraticForceContractionNcompSixMatchesSingleComponent) {
    const std::size_t rank = 4;
    const std::size_t nband = 2;
    const std::size_t ncomp = 6;
    std::vector<Complex> projection(nband * rank);
    for (std::size_t index = 0; index < projection.size(); ++index) {
        projection[index] = Complex(0.2 * static_cast<double>(index + 1U),
                                    0.05 * static_cast<double>(index + 2U));
    }
    std::vector<Complex> gradient_six(ncomp * nband * rank);
    for (std::size_t index = 0; index < gradient_six.size(); ++index) {
        gradient_six[index] = Complex(0.1 * static_cast<double>(index + 1U),
                                      -0.03 * static_cast<double>(index + 4U));
    }
    const std::vector<std::vector<double>> blocks = {
        {2.0, 0.2, 0.2, 1.5},
        {1.0, -0.2, 0.3, 0.7},
    };
    std::vector<std::span<const double>> block_spans;
    for (const std::vector<double>& block : blocks) {
        block_spans.emplace_back(block);
    }
    const std::vector<std::size_t> offsets = {0U, 2U, 4U};
    const std::vector<std::int32_t> atom_of_column = {0, 0, 0, 0};
    const std::vector<double> band_weights = {1.0, -0.5};
    const double normalization = 3.0 / 7.0;
    std::vector<double> combined(ncomp, 0.0);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(
                  projection, gradient_six, block_spans, offsets, atom_of_column, band_weights,
                  normalization, 1U, combined, ncomp),
              adm::BoxForceStatus::OK);
    for (std::size_t component = 0; component < ncomp; ++component) {
        std::vector<Complex> single(nband * rank);
        for (std::size_t band = 0; band < nband; ++band) {
            for (std::size_t column = 0; column < rank; ++column) {
                single[band * rank + column] =
                    gradient_six[(band * rank + column) * ncomp + component];
            }
        }
        std::vector<double> one(1, 0.0);
        EXPECT_EQ(adm::calc_quadratic_force_contraction(
                      projection, single, block_spans, offsets, atom_of_column, band_weights,
                      normalization, 1U, one, 1U),
                  adm::BoxForceStatus::OK);
        EXPECT_NEAR(combined[component], one[0], 1.0e-14);
    }
    std::vector<double> rejected(ncomp, 0.0);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(
                  projection, gradient_six, block_spans, offsets, atom_of_column, band_weights,
                  normalization, 1U, rejected, 0U),
              adm::BoxForceStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(
                  projection, gradient_six, block_spans, offsets, atom_of_column, band_weights,
                  normalization, 1U, rejected, 5U),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<Complex> nan_gradient = gradient_six;
    nan_gradient[2] = Complex(std::nan(""), 0.0);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(
                  projection, nan_gradient, block_spans, offsets, atom_of_column, band_weights,
                  normalization, 1U, rejected, ncomp),
              adm::BoxForceStatus::BAD_VALUE);
}

TEST(BoxForceTest, GradientOuterStressMatchesManualAndGuards) {
    const std::size_t nband = 2;
    const std::size_t npoints = 3;
    std::vector<Complex> psi_points(nband * npoints);
    for (std::size_t index = 0; index < psi_points.size(); ++index) {
        psi_points[index] = Complex(0.3 * static_cast<double>(index + 1U),
                                    -0.2 * static_cast<double>(index + 2U));
    }
    const std::vector<double> point_weights = {0.5, 1.25, -0.75};
    const std::vector<double> gradient = {0.4, -0.3, 0.8, 0.2, 0.6, -0.5, -0.7, 0.1, 0.9};
    const std::vector<double> offsets = {1.0, 0.2, -0.4, 0.3, -0.9, 0.6, 0.8, 0.5, -0.2};
    const std::vector<double> band_weights = {1.5, -0.25};
    const double normalization = -2.5;
    std::vector<double> stress_6(6, 0.0);
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, point_weights, gradient, offsets,
                                              band_weights, normalization, stress_6),
              adm::BoxForceStatus::OK);
    std::vector<double> reference(6, 0.0);
    for (std::size_t point = 0; point < npoints; ++point) {
        double density_weight = 0.0;
        for (std::size_t band = 0; band < nband; ++band) {
            density_weight +=
                band_weights[band] * std::norm(psi_points[band * npoints + point]);
        }
        const double factor = normalization * point_weights[point] * density_weight;
        const double* gradient_row = gradient.data() + 3U * point;
        const double* offset = offsets.data() + 3U * point;
        reference[0] += factor * gradient_row[0] * offset[0];
        reference[1] += factor * gradient_row[1] * offset[1];
        reference[2] += factor * gradient_row[2] * offset[2];
        reference[3] +=
            factor * 0.5 * (gradient_row[1] * offset[2] + gradient_row[2] * offset[1]);
        reference[4] +=
            factor * 0.5 * (gradient_row[0] * offset[2] + gradient_row[2] * offset[0]);
        reference[5] +=
            factor * 0.5 * (gradient_row[0] * offset[1] + gradient_row[1] * offset[0]);
    }
    for (std::size_t component = 0; component < 6U; ++component) {
        EXPECT_NEAR(stress_6[component], reference[component], 1.0e-13);
    }
    // 守卫：输出/表长不符 BAD_SHAPE；非有限输入 BAD_VALUE。
    std::vector<double> short_output(5, 0.0);
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, point_weights, gradient, offsets,
                                              band_weights, normalization, short_output),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<double> short_offsets(offsets.size() - 1U, 0.0);
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, point_weights, gradient, short_offsets,
                                              band_weights, normalization, stress_6),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<double> wrong_bands = {1.0, -0.25, 0.5};
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, point_weights, gradient, offsets,
                                              wrong_bands, normalization, stress_6),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<double> nan_weights = point_weights;
    nan_weights[1] = std::nan("");
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, nan_weights, gradient, offsets,
                                              band_weights, normalization, stress_6),
              adm::BoxForceStatus::BAD_VALUE);
    std::vector<double> inf_gradient = gradient;
    inf_gradient[0] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, point_weights, inf_gradient, offsets,
                                              band_weights, normalization, stress_6),
              adm::BoxForceStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_gradient_outer_stress(psi_points, point_weights, gradient, offsets,
                                              band_weights, std::nan(""), stress_6),
              adm::BoxForceStatus::BAD_VALUE);
}
