#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/grid_interpolate.h"

// wave-22/B4（ADR-0064 D6.2/D6.5）：耦合原语单测（上盒 W / 伴随 Wᵀ / Hermite 表构建伴随）。
// 覆盖：
//   1. 单轴导数算子精确转置（CubicSpline3D 的 hermite_table(1/2/4) vs apply_derivative_adjoint）；
//   2. upload_boxes_from_grid vs 手工 Hermite 表 64 项稀疏乘；
//   3. 真伴随恒等式 <W g, f> = <g, Wᵀ f>（含非节点目标点 + 周期 wrap 点，2 带批量）；
//   4. Hermite 配对对称 <p1, Wᵀ diag(v) W p2> = conj(<p2, Wᵀ diag(v) W p1>)（随机实 v）；
//   5. s=1 节点选择 stencil：accumulate 与直接 scatter-add **逐位**一致（含 wrap 端点折叠）；
//   6. 空批/非法入参显式拒绝（分支闭合）。
namespace {

using Complex = std::complex<double>;

std::vector<double> random_values(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    std::vector<double> values(count, 0.0);
    for (double& value : values) {
        value = distribution(generator);
    }
    return values;
}

std::vector<Complex> random_complex(std::size_t count, std::uint64_t seed) {
    const std::vector<double> real = random_values(count, seed);
    const std::vector<double> imaginary = random_values(count, seed + 1U);
    std::vector<Complex> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        values[index] = Complex(real[index], imaginary[index]);
    }
    return values;
}

bool bitwise_equal(double left, double right) {
    return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
}

bool bitwise_equal(const Complex& left, const Complex& right) {
    return bitwise_equal(left.real(), right.real()) && bitwise_equal(left.imag(), right.imag());
}

double relative_gap(const Complex& left, const Complex& right) {
    const double scale = std::max(1.0, std::max(std::abs(left), std::abs(right)));
    return std::abs(left - right) / scale;
}

std::array<double, 9> make_cell(double length) {
    return {length, 0.0, 0.0, 0.0, length, 0.0, 0.0, 0.0, length};
}

std::vector<double> uniform_nodes(std::size_t node_count) {
    std::vector<double> nodes(node_count);
    for (std::size_t node = 0; node < node_count; ++node) {
        nodes[node] = static_cast<double>(node) / static_cast<double>(node_count - 1U);
    }
    return nodes;
}

// 非均匀严格递增节点（验证伴随不依赖均匀节点）。
std::vector<double> uneven_nodes(std::size_t node_count) {
    std::vector<double> nodes(node_count);
    double cursor = 0.0;
    for (std::size_t node = 0; node < node_count; ++node) {
        nodes[node] = cursor;
        cursor += 1.0 + 0.4 * std::sin(static_cast<double>(node) * 1.7);
    }
    for (double& value : nodes) {
        value /= nodes.back();
    }
    return nodes;
}

// 目标点（含非节点随机点 + 周期 wrap 邻域点：frac ≈ 1−1e-12 落 pad+wrap 表节点 n 的区间）。
struct PointCloud {
    std::vector<double> cartesian;
    std::size_t count = 0;
};

PointCloud make_target_points(std::uint64_t seed) {
    const double length = 4.0;
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(0.0, length);
    PointCloud points;
    points.cartesian.resize(3U * 22U);
    points.count = 22U;
    for (std::size_t point = 0; point < 20U; ++point) {
        points.cartesian[3U * point] = distribution(generator);
        points.cartesian[3U * point + 1U] = distribution(generator);
        points.cartesian[3U * point + 2U] = distribution(generator);
    }
    // 周期 wrap 邻域：frac = 0.999999999999（不下溢到节点 0；必须走 table 的 wrap 端点）。
    for (std::size_t side = 0; side < 3U; ++side) {
        points.cartesian[3U * 20U + side] = length * 0.999999999999;
        points.cartesian[3U * 21U + side] = 0.1 + 0.3 * static_cast<double>(side);
    }
    return points;
}

// 计算 CubicSpline3D 8 张 Hermite 表的 64 项稀疏乘（独立参考：调 hermit_table 逐表）。
std::vector<Complex> manual_stencil_upload(const std::vector<Complex>& grid, std::size_t nbands,
                                           std::size_t size_x, std::size_t size_y,
                                           std::size_t size_z, std::span<const double> weights,
                                           std::span<const std::int64_t> offsets,
                                           std::size_t total_points) {
    const std::vector<double> nodes_x = uniform_nodes(size_x + 1U);
    const std::vector<double> nodes_y = uniform_nodes(size_y + 1U);
    const std::vector<double> nodes_z = uniform_nodes(size_z + 1U);
    const std::size_t padded_x = size_x + 1U;
    const std::size_t padded_y = size_y + 1U;
    const std::size_t padded_z = size_z + 1U;
    std::vector<Complex> output(nbands * total_points, Complex{});
    std::vector<double> padded(padded_x * padded_y * padded_z, 0.0);
    for (std::size_t band = 0; band < nbands; ++band) {
        std::array<std::vector<Complex>, 8> tables;
        for (std::size_t table = 0; table < 8U; ++table) {
            tables[table].assign(padded_x * padded_y * padded_z, Complex{});
        }
        // 逐分量构造样条（与产品实现同一 CubicSpline3D；独立在“表→点”的稀疏乘处）。
        for (std::size_t component = 0; component < 2U; ++component) {
            for (std::size_t index_x = 0; index_x < padded_x; ++index_x) {
                const std::size_t source_x = index_x == size_x ? 0U : index_x;
                for (std::size_t index_y = 0; index_y < padded_y; ++index_y) {
                    const std::size_t source_y = index_y == size_y ? 0U : index_y;
                    for (std::size_t index_z = 0; index_z < padded_z; ++index_z) {
                        const std::size_t source_z = index_z == size_z ? 0U : index_z;
                        const Complex value =
                            grid[band * (size_x * size_y * size_z) +
                                 (source_x * size_y + source_y) * size_z + source_z];
                        padded[(index_x * padded_y + index_y) * padded_z + index_z] =
                            component == 0U ? value.real() : value.imag();
                    }
                }
            }
            const adm::CubicSpline3D spline(nodes_x, nodes_y, nodes_z, padded,
                                            adm::SplineBoundary::NOT_A_KNOT);
            for (std::size_t table = 0; table < 8U; ++table) {
                const std::span<const double> values = spline.hermite_table(table);
                for (std::size_t index = 0; index < values.size(); ++index) {
                    if (component == 0U) {
                        tables[table][index].real(values[index]);
                    } else {
                        tables[table][index].imag(values[index]);
                    }
                }
            }
        }
        for (std::size_t point = 0; point < total_points; ++point) {
            Complex total{};
            for (std::size_t entry = 0; entry < 64U; ++entry) {
                total +=
                    tables[entry % 8U][static_cast<std::size_t>(offsets[64U * point + entry])] *
                    weights[64U * point + entry];
            }
            output[band * total_points + point] = total;
        }
    }
    return output;
}

adm::BoxGridSpec make_box_spec(std::span<const double> origins, std::span<const double> spacings,
                               std::span<const double> shapes,
                               std::span<const std::size_t> offsets) {
    adm::BoxGridSpec grids;
    grids.origin = origins;
    grids.spacing = spacings;
    grids.shape = shapes;
    grids.offsets = offsets;
    return grids;
}

// 完整伴随链独立参考（wave-22/B4-opt 快路径对照）：Eᵀ(8 表) → Dᵀ(apply_derivative_adjoint)
// → Pᵀ(pad+wrap 折叠)；与产品慢路径同一数学/加法序，用来验证快路径逐位相等与非选择阵不变。
std::vector<Complex> full_adjoint_accumulate(std::size_t size_x, std::size_t size_y,
                                             std::size_t size_z, std::span<const double> weights,
                                             std::span<const std::int64_t> offsets,
                                             std::span<const Complex> box_values,
                                             std::size_t total_points, std::size_t nbands,
                                             std::vector<Complex> grid) {
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::size_t padded_x = size_x + 1U;
    const std::size_t padded_y = size_y + 1U;
    const std::size_t padded_z = size_z + 1U;
    const std::vector<double> nodes_x = uniform_nodes(padded_x);
    const std::vector<double> nodes_y = uniform_nodes(padded_y);
    const std::vector<double> nodes_z = uniform_nodes(padded_z);
    std::vector<double> padded_first(padded_x * padded_y * padded_z, 0.0);
    std::vector<double> padded_second(padded_x * padded_y * padded_z, 0.0);
    for (std::size_t band = 0; band < nbands; ++band) {
        for (std::size_t component = 0; component < 2U; ++component) {
            const bool imaginary = component == 1U;
            for (std::size_t table = 0; table < 8U; ++table) {
                std::fill(padded_first.begin(), padded_first.end(), 0.0);
                for (std::size_t point = 0; point < total_points; ++point) {
                    const double* const point_weights = weights.data() + 64U * point;
                    const double value = imaginary ? box_values[band * total_points + point].imag()
                                                   : box_values[band * total_points + point].real();
                    for (std::size_t slot = 0; slot < 8U; ++slot) {
                        const std::size_t entry = slot * 8U + table;
                        padded_first[static_cast<std::size_t>(offsets[64U * point + entry])] +=
                            point_weights[entry] * value;
                    }
                }
                std::span<double> current(padded_first);
                std::span<double> other(padded_second);
                const auto apply_direction = [&](std::size_t direction) {
                    adm::apply_derivative_adjoint(nodes_x, nodes_y, nodes_z,
                                                  adm::SplineBoundary::NOT_A_KNOT, direction,
                                                  current, other);
                    std::swap(current, other);
                };
                switch (table) {
                case 0U:
                    break;
                case 1U:
                    apply_direction(0U);
                    break;
                case 2U:
                    apply_direction(1U);
                    break;
                case 3U:
                    apply_direction(1U);
                    apply_direction(0U);
                    break;
                case 4U:
                    apply_direction(2U);
                    break;
                case 5U:
                    apply_direction(2U);
                    apply_direction(0U);
                    break;
                case 6U:
                    apply_direction(2U);
                    apply_direction(1U);
                    break;
                default:
                    apply_direction(1U);
                    apply_direction(2U);
                    apply_direction(0U);
                    break;
                }
                for (std::size_t index_x = 0; index_x <= size_x; ++index_x) {
                    const std::size_t grid_x = index_x % size_x;
                    for (std::size_t index_y = 0; index_y <= size_y; ++index_y) {
                        const std::size_t grid_y = index_y % size_y;
                        const std::size_t padded_row = (index_x * padded_y + index_y) * padded_z;
                        const std::size_t grid_row_offset = (grid_x * size_y + grid_y) * size_z;
                        for (std::size_t index_z = 0; index_z <= size_z; ++index_z) {
                            const double contribution = current[padded_row + index_z];
                            const std::size_t target = grid_row_offset + (index_z % size_z);
                            Complex& cell = grid[band * grid_points + target];
                            if (imaginary) {
                                cell = Complex(cell.real(), cell.imag() + contribution);
                            } else {
                                cell = Complex(cell.real() + contribution, cell.imag());
                            }
                        }
                    }
                }
            }
        }
    }
    return grid;
}

// wave-23/H47（H7）：核 `adm::accumulate_boxes_to_grid` 改收**预计算选择阵判定**为显式入参
// （单一 detect 实现移至调用方）——测试侧同口径自算一次（= 改动前核内 detect 的同一实现），
// 逐位行为不变。
void accumulate_with_selection(const adm::BoxGridSpec& grids,
                                        std::span<const std::size_t> grid_shape,
                                        std::span<const double> stencil_weights,
                                        std::span<const std::int64_t> stencil_offsets,
                                        std::span<const Complex> box_values, std::size_t nbands,
                                        std::span<Complex> grid_values) {
    const std::vector<std::uint8_t> selection_entries =
        adm::detect_selection_entries(stencil_weights.size() / 64U, stencil_weights);
    adm::accumulate_boxes_to_grid(grids, grid_shape, stencil_weights, stencil_offsets,
                                  selection_entries, box_values, nbands, grid_values);
}

} // namespace

TEST(BoxCouplingTest, DerivativeAdjointMatchesCubicSplineTables) {
    const std::size_t count_x = 6U;
    const std::size_t count_y = 5U;
    const std::size_t count_z = 7U;
    const std::size_t total = count_x * count_y * count_z;
    for (const bool uneven : {false, true}) {
        const std::vector<double> nodes_x = uneven ? uneven_nodes(count_x) : uniform_nodes(count_x);
        const std::vector<double> nodes_y = uneven ? uneven_nodes(count_y) : uniform_nodes(count_y);
        const std::vector<double> nodes_z = uneven ? uneven_nodes(count_z) : uniform_nodes(count_z);
        const std::vector<double> field = random_values(total, 0xB401ULL + uneven);
        const adm::CubicSpline3D spline(nodes_x, nodes_y, nodes_z, field,
                                        adm::SplineBoundary::NOT_A_KNOT);
        const std::vector<double> gradient = random_values(total, 0xB402ULL + uneven);
        const std::array<std::size_t, 3> directions = {0U, 1U, 2U};
        const std::size_t table_of_direction[3] = {1U, 2U, 4U};
        for (const std::size_t direction : directions) {
            const std::span<const double> derivative =
                spline.hermite_table(table_of_direction[direction]);
            double lhs = 0.0;
            for (std::size_t index = 0; index < total; ++index) {
                lhs += derivative[index] * gradient[index];
            }
            std::vector<double> values_gradient(total, 0.0);
            adm::apply_derivative_adjoint(nodes_x, nodes_y, nodes_z,
                                          adm::SplineBoundary::NOT_A_KNOT, direction, gradient,
                                          values_gradient);
            double rhs = 0.0;
            for (std::size_t index = 0; index < total; ++index) {
                rhs += field[index] * values_gradient[index];
            }
            const double scale = std::max(1.0, std::max(std::abs(lhs), std::abs(rhs)));
            EXPECT_LE(std::abs(lhs - rhs) / scale, 1e-13)
                << "uneven=" << uneven << " direction=" << direction;
        }
    }
}

TEST(BoxCouplingTest, UploadMatchesManualHermiteStencilAndAdjointHolds) {
    const std::size_t size_x = 5U;
    const std::size_t size_y = 6U;
    const std::size_t size_z = 7U;
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::array<double, 9> cell = make_cell(4.0);
    const PointCloud targets = make_target_points(0xB410ULL);
    std::vector<double> weights(64U * targets.count, 0.0);
    std::vector<std::int64_t> offsets(64U * targets.count, -1);
    adm::build_interpolation_stencil(targets.cartesian, targets.count, size_x, size_y, size_z, cell,
                                     weights, offsets);
    // 两盒（点集拆 12 + 10；shape 仅作几何合法性占位，与网格尺寸无关）。
    const std::vector<double> origins = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0};
    const std::vector<double> spacings = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::vector<double> shapes = {12.0, 1.0, 1.0, 10.0, 1.0, 1.0};
    const std::vector<std::size_t> box_offsets = {0U, 12U, 22U};
    const adm::BoxGridSpec grids = make_box_spec(origins, spacings, shapes, box_offsets);
    const std::array<std::size_t, 3> grid_shape = {size_x, size_y, size_z};
    const std::size_t nbands = 2U;
    const std::vector<Complex> grid = random_complex(nbands * grid_points, 0xB411ULL);
    std::vector<Complex> uploaded(nbands * targets.count, Complex{});
    adm::upload_boxes_from_grid(grids, grid_shape, weights, offsets, grid, nbands, uploaded);
    const std::vector<Complex> manual = manual_stencil_upload(grid, nbands, size_x, size_y, size_z,
                                                              weights, offsets, targets.count);
    for (std::size_t index = 0; index < uploaded.size(); ++index) {
        EXPECT_LE(std::abs(uploaded[index] - manual[index]), 1e-13) << "index=" << index;
    }
    // 真伴随恒等式：<W g, f> = <g, Wᵀ f>。
    const std::vector<Complex> probe = random_complex(nbands * targets.count, 0xB412ULL);
    Complex lhs{};
    for (std::size_t index = 0; index < uploaded.size(); ++index) {
        lhs += std::conj(uploaded[index]) * probe[index];
    }
    std::vector<Complex> accumulated(nbands * grid_points, Complex{});
    accumulate_with_selection(grids, grid_shape, weights, offsets, probe, nbands, accumulated);
    Complex rhs{};
    for (std::size_t index = 0; index < grid.size(); ++index) {
        rhs += std::conj(grid[index]) * accumulated[index];
    }
    EXPECT_LE(relative_gap(lhs, rhs), 1e-13);

    // Hermite 配对对称：<p1, Wᵀ diag(v) W p2> = conj(<p2, Wᵀ diag(v) W p1>)（随机实 v）。
    std::vector<double> v = random_values(nbands * targets.count, 0xB413ULL);
    const std::vector<Complex> p1 = random_complex(nbands * grid_points, 0xB414ULL);
    const std::vector<Complex> p2 = random_complex(nbands * grid_points, 0xB415ULL);
    const auto quadratic_form = [&](const std::vector<Complex>& left,
                                    const std::vector<Complex>& right) {
        std::vector<Complex> box_right(nbands * targets.count, Complex{});
        adm::upload_boxes_from_grid(grids, grid_shape, weights, offsets, right, nbands, box_right);
        for (std::size_t index = 0; index < box_right.size(); ++index) {
            box_right[index] *= v[index];
        }
        std::vector<Complex> applied(nbands * grid_points, Complex{});
        accumulate_with_selection(grids, grid_shape, weights, offsets, box_right, nbands,
                                      applied);
        Complex total{};
        for (std::size_t index = 0; index < left.size(); ++index) {
            total += std::conj(left[index]) * applied[index];
        }
        return total;
    };
    const Complex first = quadratic_form(p1, p2);
    const Complex second = std::conj(quadratic_form(p2, p1));
    EXPECT_LE(relative_gap(first, second), 1e-12);
}

TEST(BoxCouplingTest, UploadPointsFromGridMatchesStackedStencilAndRejectsInvalid) {
    // wave-22/B5a-sph：`upload_points_from_grid`（显式目标点数；球格点 stencil 消费的通用 U3 核）
    // 与 `upload_boxes_from_grid` **同一核**（单一实现）——同表同输入下逐位一致；非法入参显式拒绝。
    const std::size_t size_x = 5U;
    const std::size_t size_y = 6U;
    const std::size_t size_z = 7U;
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::array<double, 9> cell = make_cell(4.0);
    const PointCloud targets = make_target_points(0xB430ULL);
    std::vector<double> weights(64U * targets.count, 0.0);
    std::vector<std::int64_t> offsets(64U * targets.count, -1);
    adm::build_interpolation_stencil(targets.cartesian, targets.count, size_x, size_y, size_z, cell,
                                     weights, offsets);
    const std::vector<double> origins = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0};
    const std::vector<double> spacings = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::vector<double> shapes = {12.0, 1.0, 1.0, 10.0, 1.0, 1.0};
    const std::vector<std::size_t> box_offsets = {0U, 12U, 22U};
    const adm::BoxGridSpec grids = make_box_spec(origins, spacings, shapes, box_offsets);
    const std::array<std::size_t, 3> grid_shape = {size_x, size_y, size_z};
    const std::size_t nbands = 2U;
    const std::vector<Complex> grid = random_complex(nbands * grid_points, 0xB431ULL);
    std::vector<Complex> uploaded_boxes(nbands * targets.count, Complex{});
    std::vector<Complex> uploaded_points(nbands * targets.count, Complex{});
    adm::upload_boxes_from_grid(grids, grid_shape, weights, offsets, grid, nbands, uploaded_boxes);
    adm::upload_points_from_grid(grid_shape, targets.count, weights, offsets, grid, nbands,
                                 uploaded_points);
    for (std::size_t index = 0; index < uploaded_points.size(); ++index) {
        EXPECT_TRUE(bitwise_equal(uploaded_points[index], uploaded_boxes[index]))
            << "index=" << index;
    }
    // 非法入参：目标点数与表长不符 / grid_values 长不符；空批 no-op。
    const std::size_t short_points = targets.count - 1;
    std::vector<Complex> short_values(nbands * short_points, Complex{});
    EXPECT_THROW(adm::upload_points_from_grid(grid_shape, targets.count, weights, offsets, grid,
                                              nbands, short_values),
                 std::invalid_argument);
    std::vector<Complex> long_grid(grid_points + 1, Complex{});
    EXPECT_THROW(adm::upload_points_from_grid(grid_shape, targets.count, weights, offsets, long_grid,
                                              nbands, uploaded_points),
                 std::invalid_argument);
    std::vector<Complex> empty_grid;
    std::vector<Complex> empty_points;
    EXPECT_NO_THROW(adm::upload_points_from_grid(grid_shape, 0U, std::span<const double>(),
                                                 std::span<const std::int64_t>(), empty_grid, 0U,
                                                 empty_points));
}

TEST(BoxCouplingTest, SelectionStencilAccumulateIsBitwiseScatterAddWithWrapFold) {
    // s=1 语义（节点选择 stencil）：accumulate 与直接 scatter-add 逐位一致；含 pad+wrap 端点折叠。
    const std::size_t size_x = 4U;
    const std::size_t size_y = 3U;
    const std::size_t size_z = 5U;
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::size_t padded_z = size_z + 1U;
    const std::size_t padded_y = size_y + 1U;
    // 6 个目标节点（含两个盒重叠同一节点 + 一个 wrap 端点：padded node x=size_x 折回 0）。
    struct SelectionPoint {
        std::size_t padded_x;
        std::size_t padded_y_index;
        std::size_t padded_z_index;
        std::size_t grid_x;
        std::size_t grid_y;
        std::size_t grid_z;
    };
    const std::array<SelectionPoint, 6> selections = {{
        {0U, 0U, 0U, 0U, 0U, 0U},
        {1U, 2U, 3U, 1U, 2U, 3U},
        {2U, 2U, 3U, 2U, 2U, 3U},
        {0U, 0U, 0U, 0U, 0U, 0U},     // 与第 0 点同节点（跨盒重叠）
        {size_x, 1U, 2U, 0U, 1U, 2U}, // wrap 端点 node x = size_x → grid_x = 0
        {3U, 1U, 4U, 3U, 1U, 4U},
    }};
    const std::size_t total_points = selections.size();
    std::vector<double> weights(64U * total_points, 0.0);
    std::vector<std::int64_t> offsets(64U * total_points, 0);
    for (std::size_t point = 0; point < total_points; ++point) {
        weights[64U * point] = 1.0; // node_slot 0 · table_index 0
        const SelectionPoint& item = selections[point];
        offsets[64U * point] = static_cast<std::int64_t>(
            (item.padded_x * padded_y + item.padded_y_index) * padded_z + item.padded_z_index);
    }
    const std::vector<double> origins = {0.0, 0.0, 0.0, 0.5, 0.5, 0.5};
    const std::vector<double> spacings = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::vector<double> shapes = {3.0, 1.0, 1.0, 3.0, 1.0, 1.0};
    const std::vector<std::size_t> box_offsets = {0U, 3U, 6U};
    const adm::BoxGridSpec grids = make_box_spec(origins, spacings, shapes, box_offsets);
    const std::array<std::size_t, 3> grid_shape = {size_x, size_y, size_z};
    const std::size_t nbands = 2U;
    const std::vector<Complex> box_values = random_complex(nbands * total_points, 0xB420ULL);
    // grid_values 非零初值：参考 = 初值 + scatter-add(Wᵀ f)（先零起算再累加，与实现口径一致）。
    std::vector<Complex> initial = random_complex(nbands * grid_points, 0xB421ULL);
    std::vector<Complex> reference = initial;
    for (std::size_t band = 0; band < nbands; ++band) {
        std::vector<Complex> delta(grid_points, Complex{});
        for (std::size_t point = 0; point < total_points; ++point) {
            const SelectionPoint& item = selections[point];
            const std::size_t target = (item.grid_x * size_y + item.grid_y) * size_z + item.grid_z;
            delta[target] += box_values[band * total_points + point];
        }
        for (std::size_t index = 0; index < grid_points; ++index) {
            reference[band * grid_points + index] =
                initial[band * grid_points + index] + delta[index];
        }
    }
    std::vector<Complex> accumulated = initial;
    accumulate_with_selection(grids, grid_shape, weights, offsets, box_values, nbands,
                                  accumulated);
    for (std::size_t index = 0; index < accumulated.size(); ++index) {
        EXPECT_TRUE(bitwise_equal(accumulated[index], reference[index])) << "index=" << index;
    }
    // 重复调用两次 = 线性叠加（+= 语义）。
    accumulate_with_selection(grids, grid_shape, weights, offsets, box_values, nbands,
                                  accumulated);
    for (std::size_t index = 0; index < accumulated.size(); ++index) {
        EXPECT_LE(
            std::abs(accumulated[index] - reference[index] - (reference[index] - initial[index])),
            1e-13);
    }
}

TEST(BoxCouplingTest, SelectionStencilFastPathMatchesFullAdjointChainBitwise) {
    // wave-22/B4-opt：选择阵快路径（scatter-add 跳过 Dᵀ）vs 完整伴随链逐位相等；含跨盒重叠、
    // 同节点多 padded 端点折叠（wrap 顺序）；非选择阵路径逐位不变（仍等于完整链）。
    const std::size_t size_x = 4U;
    const std::size_t size_y = 3U;
    const std::size_t size_z = 5U;
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::size_t padded_y = size_y + 1U;
    const std::size_t padded_z = size_z + 1U;
    struct SelectionPoint {
        std::size_t padded_x;
        std::size_t padded_y_index;
        std::size_t padded_z_index;
    };
    const std::array<SelectionPoint, 9> selections = {{
        {0U, 0U, 0U},             // grid (0,0,0) via padded (0,0,0)
        {1U, 2U, 3U},             // 普通内部节点
        {2U, 2U, 3U},             // 普通内部节点
        {0U, 0U, 0U},             // 与第 0 点同 offset（跨盒重叠）
        {size_x, 0U, 0U},         // wrap x 端点 → grid (0,0,0)
        {0U, size_y, 0U},         // wrap y 端点 → grid (0,0,0)
        {0U, 0U, size_z},         // wrap z 端点 → grid (0,0,0)
        {size_x, size_y, size_z}, // 三角 wrap 端点 → grid (0,0,0)
        {3U, 1U, 4U},             // 另一内部节点
    }};
    const std::size_t total_points = selections.size();
    std::vector<double> weights(64U * total_points, 0.0);
    std::vector<std::int64_t> offsets(64U * total_points, 0);
    for (std::size_t point = 0; point < total_points; ++point) {
        weights[64U * point] = 1.0; // node_slot 0 · table_index 0
        offsets[64U * point] = static_cast<std::int64_t>(
            (selections[point].padded_x * padded_y + selections[point].padded_y_index) * padded_z +
            selections[point].padded_z_index);
    }
    const std::vector<double> origins = {0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0};
    const std::vector<double> spacings(9U, 1.0);
    const std::vector<double> shapes = {3.0, 1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0};
    const std::vector<std::size_t> box_offsets = {0U, 3U, 6U, 9U};
    const adm::BoxGridSpec grids = make_box_spec(origins, spacings, shapes, box_offsets);
    const std::array<std::size_t, 3> grid_shape = {size_x, size_y, size_z};
    const std::size_t nbands = 2U;
    const std::vector<Complex> box_values = random_complex(nbands * total_points, 0xB440ULL);
    const std::vector<Complex> initial = random_complex(nbands * grid_points, 0xB441ULL);
    const std::vector<Complex> full_chain = full_adjoint_accumulate(
        size_x, size_y, size_z, weights, offsets, box_values, total_points, nbands, initial);
    std::vector<Complex> accumulated = initial;
    accumulate_with_selection(grids, grid_shape, weights, offsets, box_values, nbands,
                                  accumulated);
    for (std::size_t index = 0; index < accumulated.size(); ++index) {
        EXPECT_TRUE(bitwise_equal(accumulated[index], full_chain[index])) << "index=" << index;
    }
    // 非选择阵（真三次样条插值 stencil：含非 table-0 权与分数权）：仍走完整伴随链、逐位不变。
    const std::size_t sample_size_x = 5U;
    const std::size_t sample_size_y = 6U;
    const std::size_t sample_size_z = 7U;
    const std::array<double, 9> cell = make_cell(4.0);
    const PointCloud targets = make_target_points(0xB442ULL);
    std::vector<double> other_weights(64U * targets.count, 0.0);
    std::vector<std::int64_t> other_offsets(64U * targets.count, -1);
    adm::build_interpolation_stencil(targets.cartesian, targets.count, sample_size_x, sample_size_y,
                                     sample_size_z, cell, other_weights, other_offsets);
    const std::vector<double> other_origins = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0};
    const std::vector<double> other_spacings(6U, 1.0);
    const std::vector<double> other_shapes = {12.0, 1.0, 1.0, 10.0, 1.0, 1.0};
    const std::vector<std::size_t> other_box_offsets = {0U, 12U, 22U};
    const adm::BoxGridSpec other_grids =
        make_box_spec(other_origins, other_spacings, other_shapes, other_box_offsets);
    const std::array<std::size_t, 3> other_shape = {sample_size_x, sample_size_y, sample_size_z};
    const std::vector<Complex> other_box = random_complex(nbands * targets.count, 0xB443ULL);
    const std::vector<Complex> other_initial =
        random_complex(nbands * sample_size_x * sample_size_y * sample_size_z, 0xB444ULL);
    const std::vector<Complex> other_full =
        full_adjoint_accumulate(sample_size_x, sample_size_y, sample_size_z, other_weights,
                                other_offsets, other_box, targets.count, nbands, other_initial);
    std::vector<Complex> other_accumulated = other_initial;
    accumulate_with_selection(other_grids, other_shape, other_weights, other_offsets, other_box,
                                  nbands, other_accumulated);
    for (std::size_t index = 0; index < other_accumulated.size(); ++index) {
        EXPECT_TRUE(bitwise_equal(other_accumulated[index], other_full[index]))
            << "index=" << index;
    }
}

TEST(BoxCouplingTest, ExplicitSelectionParameterContractAndRejectsInvalid) {
    // wave-23/H47（H7）：核改收预计算选择阵判定为显式入参——空表 = 无快路径（完整伴随链，
    // 逐位不变）；长度不符 / 非 table_index 0 选择项 ⇒ 显式 std::invalid_argument（禁越表索引）。
    const std::size_t size_x = 4U;
    const std::size_t size_y = 3U;
    const std::size_t size_z = 5U;
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::size_t padded_y = size_y + 1U;
    const std::size_t padded_z = size_z + 1U;
    const std::size_t total_points = 3U;
    std::vector<double> weights(64U * total_points, 0.0);
    std::vector<std::int64_t> offsets(64U * total_points, 0);
    for (std::size_t point = 0; point < total_points; ++point) {
        weights[64U * point] = 1.0; // node_slot 0 · table_index 0（节点选择阵）
        offsets[64U * point] =
            static_cast<std::int64_t>((point * padded_y + 0U) * padded_z + 0U);
    }
    const std::vector<double> origins = {0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0};
    const std::vector<double> spacings(9U, 1.0);
    const std::vector<double> shapes = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::vector<std::size_t> box_offsets = {0U, 1U, 2U, 3U};
    const adm::BoxGridSpec grids = make_box_spec(origins, spacings, shapes, box_offsets);
    const std::array<std::size_t, 3> grid_shape = {size_x, size_y, size_z};
    const std::size_t nbands = 2U;
    const std::vector<Complex> box_values = random_complex(nbands * total_points, 0xB450ULL);
    const std::vector<Complex> initial = random_complex(nbands * grid_points, 0xB451ULL);
    const std::vector<std::uint8_t> selection =
        adm::detect_selection_entries(total_points, weights);
    ASSERT_EQ(selection.size(), total_points);
    std::vector<Complex> fast_path = initial;
    adm::accumulate_boxes_to_grid(grids, grid_shape, weights, offsets, selection, box_values,
                                  nbands, fast_path);
    std::vector<Complex> full_path = initial;
    adm::accumulate_boxes_to_grid(grids, grid_shape, weights, offsets,
                                  std::span<const std::uint8_t>(), box_values, nbands, full_path);
    for (std::size_t index = 0; index < fast_path.size(); ++index) {
        EXPECT_TRUE(bitwise_equal(fast_path[index], full_path[index])) << "index=" << index;
    }
    std::vector<std::uint8_t> short_selection = selection;
    short_selection.pop_back();
    EXPECT_THROW(adm::accumulate_boxes_to_grid(grids, grid_shape, weights, offsets, short_selection,
                                               box_values, nbands, full_path),
                 std::invalid_argument);
    std::vector<std::uint8_t> bad_selection = selection;
    bad_selection[0] = 1U; // entry % 8 != 0（table_index 1 梯度表）
    EXPECT_THROW(adm::accumulate_boxes_to_grid(grids, grid_shape, weights, offsets, bad_selection,
                                               box_values, nbands, full_path),
                 std::invalid_argument);
    std::vector<std::uint8_t> overflow_selection = selection;
    overflow_selection[0] = 64U;
    EXPECT_THROW(adm::accumulate_boxes_to_grid(grids, grid_shape, weights, offsets,
                                               overflow_selection, box_values, nbands, full_path),
                 std::invalid_argument);
}

TEST(BoxCouplingTest, EmptyBatchAndInvalidInputsAreRejected) {
    const std::size_t size_x = 4U;
    const std::size_t size_y = 4U;
    const std::size_t size_z = 4U;
    const std::size_t grid_points = size_x * size_y * size_z;
    const std::size_t total_points = 3U;
    std::vector<double> weights(64U * total_points, 0.0);
    std::vector<std::int64_t> offsets(64U * total_points, 0);
    const std::vector<double> origins(3U, 0.0);
    const std::vector<double> spacings(3U, 1.0);
    const std::vector<double> shapes = {3.0, 1.0, 1.0};
    const std::vector<std::size_t> box_offsets = {0U, total_points};
    const adm::BoxGridSpec grids = make_box_spec(origins, spacings, shapes, box_offsets);
    const std::array<std::size_t, 3> grid_shape = {size_x, size_y, size_z};
    // 空带（nbands = 0）：no-op，长度须为 0。
    std::vector<Complex> empty_values;
    EXPECT_NO_THROW(adm::upload_boxes_from_grid(grids, grid_shape, weights, offsets, empty_values,
                                                0U, empty_values));
    EXPECT_NO_THROW(accumulate_with_selection(grids, grid_shape, weights, offsets, empty_values,
                                                  0U, empty_values));
    // 空盒（nbox = 0）：no-op（grid_values 仍须与 nbands·grid_points 同长）。
    const std::vector<double> no_origin;
    const std::vector<std::size_t> no_offsets = {0U};
    const adm::BoxGridSpec no_boxes = make_box_spec(no_origin, no_origin, no_origin, no_offsets);
    const std::vector<double> no_weights;
    const std::vector<std::int64_t> no_stencil_offsets;
    std::vector<Complex> empty_box_values;
    std::vector<Complex> unused_grid(grid_points, Complex{});
    EXPECT_NO_THROW(adm::upload_boxes_from_grid(
        no_boxes, grid_shape, no_weights, no_stencil_offsets, unused_grid, 1U, empty_box_values));
    EXPECT_NO_THROW(accumulate_with_selection(
        no_boxes, grid_shape, no_weights, no_stencil_offsets, empty_box_values, 1U, unused_grid));
    std::vector<Complex> valid_box_values(total_points, Complex{});
    // 网格轴 < 3（NOT_A_KNOT pad 下限）。
    const std::array<std::size_t, 3> short_shape = {2U, 4U, 4U};
    EXPECT_THROW(adm::upload_boxes_from_grid(grids, short_shape, weights, offsets, unused_grid, 1U,
                                             valid_box_values),
                 std::invalid_argument);
    // grid_shape 非 3 项。
    const std::array<std::size_t, 2> bad_shape = {4U, 4U};
    EXPECT_THROW(accumulate_with_selection(grids, bad_shape, weights, offsets, valid_box_values,
                                               1U, unused_grid),
                 std::invalid_argument);
    // grid_values 长不符。
    std::vector<Complex> long_grid(grid_points + 1, Complex{});
    EXPECT_THROW(adm::upload_boxes_from_grid(grids, grid_shape, weights, offsets, long_grid, 1U,
                                             valid_box_values),
                 std::invalid_argument);
    // box_values 长不符。
    std::vector<Complex> long_box(total_points + 1, Complex{});
    EXPECT_THROW(accumulate_with_selection(grids, grid_shape, weights, offsets, long_box, 1U,
                                               unused_grid),
                 std::invalid_argument);
    // stencil 长不符 / 偏移越界。
    std::vector<double> short_weights(weights.size() - 1U, 0.0);
    EXPECT_THROW(adm::upload_boxes_from_grid(grids, grid_shape, short_weights, offsets, unused_grid,
                                             1U, valid_box_values),
                 std::invalid_argument);
    std::vector<std::int64_t> bad_offsets = offsets;
    bad_offsets[0] = static_cast<std::int64_t>(5U * 5U * 5U);
    EXPECT_THROW(accumulate_with_selection(grids, grid_shape, weights, bad_offsets,
                                               valid_box_values, 1U, unused_grid),
                 std::invalid_argument);
}
