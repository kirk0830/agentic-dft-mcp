#include "adm/pw/box_cache.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/scf/spherical_harmonic.h"

namespace adm {
namespace {

//: 8 点 Gauss–Legendre 标准节点/权重（[-1, 1]；`calc_short_radial_fourier` 的分段求积表）。
constexpr double GAUSS_LEGENDRE_NODES[8] = {
    -0.96028985649753623168, -0.79666647741362673959, -0.52553240991632898582,
    -0.18343464249564980494, 0.18343464249564980494,  0.52553240991632898582,
    0.79666647741362673959,  0.96028985649753623168};
constexpr double GAUSS_LEGENDRE_WEIGHTS[8] = {
    0.10122853629037625915, 0.22238103445337447054, 0.31370664587788728734, 0.36268378337836198297,
    0.36268378337836198297, 0.31370664587788728734, 0.22238103445337447054, 0.10122853629037625915};

void require_radial_nodes(std::span<const double> nodes, const char* label) {
    if (nodes.size() < 4U) {
        throw std::invalid_argument(std::string(label) + ": 径向节点数须 ≥ 4（NOT_A_KNOT 下限），"
                                    "收到 " + std::to_string(nodes.size()));
    }
    for (std::size_t node = 0; node + 1U < nodes.size(); ++node) {
        if (!(nodes[node] < nodes[node + 1U])) {
            throw std::invalid_argument(std::string(label) + ": 节点须严格递增（下标 " +
                                        std::to_string(node) + " 处不再是）");
        }
    }
}

} // namespace

CubicSpline1D build_beta_radial_spline(std::span<const double> nodes,
                                       std::span<const double> radial,
                                       std::size_t channel_count) {
    require_radial_nodes(nodes, "build_beta_radial_spline");
    if (channel_count < 1U) {
        throw std::invalid_argument("build_beta_radial_spline: 至少需要一个 β 通道");
    }
    if (radial.size() != channel_count * nodes.size()) {
        throw std::invalid_argument("build_beta_radial_spline: radial 长(" +
                                    std::to_string(radial.size()) + ")须等于通道数(" +
                                    std::to_string(channel_count) + ")·节点数(" +
                                    std::to_string(nodes.size()) + ")");
    }
    const std::size_t node_count = nodes.size();
    std::vector<std::vector<double>> channel_values(channel_count,
                                                    std::vector<double>(node_count, 0.0));
    const bool zero_first_node = nodes.front() == 0.0;
    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        const std::span<const double> table(radial.data() + channel * node_count, node_count);
        if (!zero_first_node) {
            for (std::size_t node = 0; node < node_count; ++node) {
                channel_values[channel][node] = table[node] / nodes[node];
            }
            continue;
        }
        // 首点 r[0] = 0：l'Hôpital β(0) = lim f/r = f'(0)。复用 CubicSpline1D 端点线性外推
        // 语义（x < 首节点：f(x) = f(0) + f'(0)·x），x = −1 得 f'(0) = f(0) − f(−1)。
        // 与 Python `atom_box._species_splines` / `server/box_kernels.cpp::build_species_spline`
        // 逐式同口径（R7 双轨修复；本函数是 C++ 侧唯一实现）。
        const CubicSpline1D table_spline(nodes, table, SplineBoundary::NOT_A_KNOT);
        channel_values[channel][0] = table[0] - table_spline.evaluate(-1.0);
        for (std::size_t node = 1U; node < node_count; ++node) {
            channel_values[channel][node] = table[node] / nodes[node];
        }
    }
    std::vector<std::span<const double>> spans;
    spans.reserve(channel_count);
    for (const std::vector<double>& values : channel_values) {
        spans.emplace_back(values);
    }
    return CubicSpline1D::vector_valued(nodes, spans, SplineBoundary::NOT_A_KNOT);
}

CubicSpline1D build_short_radial_spline(std::span<const double> local_nodes,
                                      std::span<const double> local_values,
                                      std::span<const double> mask_nodes,
                                      std::span<const double> mask_values,
                                      double cutoff_radius) {
    require_radial_nodes(local_nodes, "build_short_radial_spline（V_loc）");
    require_radial_nodes(mask_nodes, "build_short_radial_spline（mask）");
    if (local_values.size() != local_nodes.size()) {
        throw std::invalid_argument("build_short_radial_spline: V_loc 表长(" +
                                    std::to_string(local_values.size()) + ")须等于节点数(" +
                                    std::to_string(local_nodes.size()) + ")");
    }
    if (mask_values.size() != mask_nodes.size()) {
        throw std::invalid_argument("build_short_radial_spline: mask 表长(" +
                                    std::to_string(mask_values.size()) + ")须等于 mask 节点数(" +
                                    std::to_string(mask_nodes.size()) + ")");
    }
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument("build_short_radial_spline: cutoff_radius 须为有限正数（Bohr）");
    }
    const CubicSpline1D mask_spline(mask_nodes, mask_values, SplineBoundary::NOT_A_KNOT);
    std::vector<double> node_values(local_nodes.size(), 0.0);
    for (std::size_t node = 0; node < local_nodes.size(); ++node) {
        const double radius = local_nodes[node];
        // m(r > rc) 严格 0（与 B1 calc_local_grid_mask 的截断口径一致）⇒ v_sr 节点值同为 0。
        const double mask = radius <= cutoff_radius ? mask_spline.evaluate(radius) : 0.0;
        node_values[node] = local_values[node] * mask;
    }
    return CubicSpline1D(local_nodes, node_values, SplineBoundary::NOT_A_KNOT);
}

std::size_t beta_y_row_count(std::span<const int> channel_angular) noexcept {
    std::size_t rows = 0U;
    for (const int angular : channel_angular) {
        if (angular >= 0) {
            rows += 2U * static_cast<std::size_t>(angular) + 1U;
        }
    }
    return rows;
}

void calc_beta_y_table(const CubicSpline1D& beta_spline, std::span<const int> channel_angular,
                       std::span<const double> radii, std::span<const double> unit,
                       std::span<double> values) {
    const std::size_t channels = beta_spline.channel_count();
    if (channel_angular.size() != channels) {
        throw std::invalid_argument("calc_beta_y_table: 通道角动量表长(" +
                                    std::to_string(channel_angular.size()) + ")须等于样条通道数(" +
                                    std::to_string(channels) + ")");
    }
    const std::size_t point_count = radii.size();
    if (unit.size() != 3U * point_count) {
        throw std::invalid_argument("calc_beta_y_table: unit 长(" + std::to_string(unit.size()) +
                                    ")须等于 3·点数(" + std::to_string(3U * point_count) + ")");
    }
    std::size_t rows = 0U;
    for (const int angular : channel_angular) {
        if (angular < 0) {
            throw std::invalid_argument("calc_beta_y_table: 通道角动量不得为负（收到 " +
                                        std::to_string(angular) + "）");
        }
        rows += 2U * static_cast<std::size_t>(angular) + 1U;
    }
    if (values.size() != rows * point_count) {
        throw std::invalid_argument("calc_beta_y_table: values 长(" +
                                    std::to_string(values.size()) + ")须等于行数(" +
                                    std::to_string(rows) + ")·点数(" +
                                    std::to_string(point_count) + ")");
    }
    if (point_count == 0U || rows == 0U) {
        return;
    }
    // 逐通道 β(r_p)（一次向量值批量求值；CubicSpline1D 是唯一径向插值实现）。
    std::vector<double> beta(channels * point_count, 0.0);
    std::vector<std::span<double>> beta_dst;
    beta_dst.reserve(channels);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        beta_dst.emplace_back(beta.data() + channel * point_count, point_count);
    }
    beta_spline.evaluate_vector_batch(radii, beta_dst);
    // 行序 = 通道序（l 升序、ζ 升序）→ m = −l..+l 升序（与既有每 act 求值路同序）。
    std::size_t row = 0U;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const int angular = channel_angular[channel];
        const std::span<const double> channel_beta(beta.data() + channel * point_count,
                                                   point_count);
        for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
            const std::span<double> target(values.data() + row * point_count, point_count);
            // calc_spherical_harmonic 直接写目标行，再乘 β(r)（唯一球谐实现）。
            calc_spherical_harmonic(angular, magnetic, unit, target);
            for (std::size_t point = 0; point < point_count; ++point) {
                target[point] *= channel_beta[point];
            }
            ++row;
        }
    }
}

void calc_short_box_table(const CubicSpline1D& short_spline, double cutoff_radius,
                        std::span<const double> radii, std::span<double> values) {
    if (values.size() != radii.size()) {
        throw std::invalid_argument("calc_short_box_table: values 长(" +
                                    std::to_string(values.size()) + ")须等于半径长(" +
                                    std::to_string(radii.size()) + ")");
    }
    short_spline.evaluate_batch(radii, values);
    for (std::size_t point = 0; point < radii.size(); ++point) {
        if (!(radii[point] <= cutoff_radius)) {
            values[point] = 0.0;
        }
    }
}

void calc_short_radial_fourier(const CubicSpline1D& short_spline, std::span<const double> nodes,
                               double cutoff_radius, std::span<const double> q_values,
                               std::span<double> values) {
    if (short_spline.channel_count() != 1U) {
        throw std::invalid_argument(std::string("calc_short_radial_fourier: v_sr 样条须为单通道（收到 ") +
                                    std::to_string(short_spline.channel_count()) + " 通道）");
    }
    require_radial_nodes(nodes, "calc_short_radial_fourier");
    if (short_spline.node_count() != nodes.size()) {
        throw std::invalid_argument("calc_short_radial_fourier: nodes 长(" +
                                    std::to_string(nodes.size()) + ")须等于样条节点数(" +
                                    std::to_string(short_spline.node_count()) + ")");
    }
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument("calc_short_radial_fourier: cutoff_radius 须为有限正数（Bohr）");
    }
    if (values.size() != q_values.size()) {
        throw std::invalid_argument("calc_short_radial_fourier: values 长(" +
                                    std::to_string(values.size()) + ")须等于 q_values 长(" +
                                    std::to_string(q_values.size()) + ")");
    }
    if (values.empty()) {
        return;
    }
    // 积分上界：rc 与样条末节点的较小者（m(r > rc) 严格 0 ⇒ v_sr 样条在 rc 之外不参与积分）。
    const double r_stop = cutoff_radius < nodes.back() ? cutoff_radius : nodes.back();
    // 面板边界：0、落在 (0, r_stop) 内的样条节点、r_stop（首节点 > 0 时首面板走线性外推）。
    std::vector<double> edges;
    edges.reserve(nodes.size() + 2U);
    edges.push_back(0.0);
    for (const double node : nodes) {
        if (node > 0.0 && node < r_stop) {
            edges.push_back(node);
        }
    }
    if (r_stop > edges.back()) {
        edges.push_back(r_stop);
    }
    // 每面板 8 点 Gauss–Legendre（积分变量 r 与求积权重全由节点/rc 决定，一次算定）。
    std::vector<double> sample_radius;
    std::vector<double> sample_weight;
    sample_radius.reserve(8U * (edges.size() - 1U));
    sample_weight.reserve(8U * (edges.size() - 1U));
    for (std::size_t panel = 0U; panel + 1U < edges.size(); ++panel) {
        const double lower = edges[panel];
        const double upper = edges[panel + 1U];
        if (!(upper > lower)) {
            continue;
        }
        const double half = 0.5 * (upper - lower);
        const double middle = 0.5 * (upper + lower);
        for (std::size_t point = 0U; point < 8U; ++point) {
            sample_radius.push_back(middle + half * GAUSS_LEGENDRE_NODES[point]);
            sample_weight.push_back(half * GAUSS_LEGENDRE_WEIGHTS[point]);
        }
    }
    // 样条全求值点一次批量求值（唯一径向插值实现），权重折入 v_sr·w·r²。
    std::vector<double> weighted(sample_radius.size(), 0.0);
    short_spline.evaluate_batch(std::span<const double>(sample_radius),
                                std::span<double>(weighted));
    for (std::size_t point = 0U; point < sample_radius.size(); ++point) {
        weighted[point] *= sample_weight[point] * sample_radius[point] * sample_radius[point];
    }
    // 逐 q 顺序归约（固定求和序 ⇒ 结果与调用方/rank 数无关）。
    constexpr double FOUR_PI = 4.0 * 3.14159265358979323846;
    for (std::size_t value_index = 0U; value_index < q_values.size(); ++value_index) {
        const double momentum = q_values[value_index];
        double total = 0.0;
        for (std::size_t point = 0U; point < sample_radius.size(); ++point) {
            const double argument = momentum * sample_radius[point];
            const double sine_quotient =
                argument == 0.0 ? 1.0 : std::sin(argument) / argument;
            total += weighted[point] * sine_quotient;
        }
        values[value_index] = FOUR_PI * total;
    }
}

void calc_local_grid_displacements(std::span<const double> origin,
                                   std::span<const double> spacing,
                                   std::span<const std::size_t> shape,
                                   std::span<const double> center,
                                   std::span<double> deltas) {
    if (origin.size() != 3U || spacing.size() != 3U || center.size() != 3U) {
        throw std::invalid_argument("calc_local_grid_displacements: origin/spacing/center 须各 3 分量");
    }
    if (shape.size() != 3U) {
        throw std::invalid_argument("calc_local_grid_displacements: shape 须为 (nx, ny, nz)");
    }
    const std::size_t count_x = shape[0];
    const std::size_t count_y = shape[1];
    const std::size_t count_z = shape[2];
    if (count_x == 0U || count_y == 0U || count_z == 0U) {
        throw std::invalid_argument("calc_local_grid_displacements: 每轴格点数须 ≥ 1");
    }
    const std::size_t total = count_x * count_y * count_z;
    if (deltas.size() != 3U * total) {
        throw std::invalid_argument("calc_local_grid_displacements: deltas 长须等于 3·prod(shape)");
    }
    std::size_t cursor = 0U;
    for (std::size_t index_x = 0; index_x < count_x; ++index_x) {
        for (std::size_t index_y = 0; index_y < count_y; ++index_y) {
            for (std::size_t index_z = 0; index_z < count_z; ++index_z) {
                const std::size_t counts[3] = {index_x, index_y, index_z};
                for (std::size_t component = 0; component < 3U; ++component) {
                    // 与 B1 `box_local_grid._local_deltas` 同式：(origin + i·h) − center。
                    deltas[cursor] = (origin[component] +
                                      static_cast<double>(counts[component]) * spacing[component]) -
                                     center[component];
                    ++cursor;
                }
            }
        }
    }
}

void calc_displacement_radii_unit(std::span<const double> deltas, std::span<double> radii,
                                  std::span<double> unit) {
    if (deltas.size() % 3U != 0U) {
        throw std::invalid_argument("calc_displacement_radii_unit: deltas 长须为 3 的倍数");
    }
    const std::size_t point_count = deltas.size() / 3U;
    if (radii.size() != point_count || unit.size() != 3U * point_count) {
        throw std::invalid_argument(
            "calc_displacement_radii_unit: radii 长须为 npoint、unit 长须为 3·npoint");
    }
    for (std::size_t point = 0; point < point_count; ++point) {
        const double delta_x = deltas[3U * point];
        const double delta_y = deltas[3U * point + 1U];
        const double delta_z = deltas[3U * point + 2U];
        const double radius = std::sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z);
        radii[point] = radius;
        for (std::size_t component = 0; component < 3U; ++component) {
            // 零向量给零方向（l ≥ 1 球谐随之取 0，沿既有单位方向约定）。
            unit[3U * point + component] =
                radius > 0.0 ? deltas[3U * point + component] / radius : 0.0;
        }
    }
}

} // namespace adm
