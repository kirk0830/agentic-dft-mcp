#include "adm/pw/box_cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/scf/bessel.h"
#include "adm/scf/spherical_harmonic.h"

namespace adm {
namespace {

// 与 `adm/scf/spherical_harmonic.cpp` 同一 convention（ADR-0052 D2）：实球谐归一常数
// √[(2l+1)/(4π)·(l−|m|)!/(l+|m|)!]·√(2−δ_m0)。梯度表用实心球谐递推直接求 ∇Y（不重复
// 值求值核；gtest 钉住与 calc_spherical_harmonic 逐值一致）。
double harmonic_gradient_norm(int angular_momentum, int magnetic, int order) {
    double ratio = 1.0;
    for (int divisor = angular_momentum - order + 1; divisor <= angular_momentum + order;
         ++divisor) {
        ratio /= static_cast<double>(divisor);
    }
    const double diagonal = magnetic == 0 ? 1.0 : 0.0;
    return std::sqrt((2.0 * static_cast<double>(angular_momentum) + 1.0) /
                     (4.0 * std::numbers::pi) * ratio * (2.0 - diagonal));
}

// 点 (ux,uy,uz) 上的归一化前复实心球谐 Q_l^{|m|}（r^l P_l^{|m|}(cosθ)e^{i|m|φ}）及其
// Cartesian 梯度（Q 为 l 次齐次多项式；梯度含 r² 项导数 ⇒ 与单位球面值求导一致）。
// 布局 q[m·stride + l]（m = 0..max_l，l = m..max_l）；gradient[d][m·stride + l]。
void solid_harmonic_gradients(double direction_x, double direction_y, double direction_z,
                                    int maximum_angular, std::vector<std::complex<double>>& solid,
                                    std::array<std::vector<std::complex<double>>, 3>& gradient) {
    using Complex = std::complex<double>;
    const int stride = maximum_angular + 1;
    const auto index = [stride](int angular, int order) {
        return static_cast<std::size_t>(order * stride + angular);
    };
    solid.assign(static_cast<std::size_t>(stride * stride), Complex(0.0, 0.0));
    for (std::size_t component = 0; component < 3U; ++component) {
        gradient[component].assign(static_cast<std::size_t>(stride * stride),
                                   Complex(0.0, 0.0));
    }
    solid[index(0, 0)] = Complex(1.0, 0.0);
    const Complex complex_w(direction_x, direction_y);
    const Complex complex_derivatives[3] = {Complex(1.0, 0.0), Complex(0.0, 1.0), Complex(0.0, 0.0)};
    const double directions[3] = {direction_x, direction_y, direction_z};
    const double radius_squared = direction_x * direction_x + direction_y * direction_y +
                                  direction_z * direction_z;
    // 对角：Q_k^k = (2k−1)·(x+iy)·Q_{k−1}^{k−1}。
    for (int order = 1; order <= maximum_angular; ++order) {
        const double factor = 2.0 * static_cast<double>(order) - 1.0;
        const std::size_t previous = index(order - 1, order - 1);
        const std::size_t current = index(order, order);
        solid[current] = factor * complex_w * solid[previous];
        for (std::size_t component = 0; component < 3U; ++component) {
            gradient[component][current] =
                factor * (complex_derivatives[component] * solid[previous] +
                          complex_w * gradient[component][previous]);
        }
    }
    // 次对角 + 通用三项递推。
    for (int order = 0; order <= maximum_angular; ++order) {
        if (order + 1 <= maximum_angular) {
            const double factor = 2.0 * static_cast<double>(order) + 1.0;
            const std::size_t previous = index(order, order);
            const std::size_t current = index(order + 1, order);
            solid[current] = factor * direction_z * solid[previous];
            for (std::size_t component = 0; component < 3U; ++component) {
                const double z_component = component == 2U ? 1.0 : 0.0;
                gradient[component][current] =
                    factor * (z_component * solid[previous] +
                              direction_z * gradient[component][previous]);
            }
        }
        for (int angular = order + 2; angular <= maximum_angular; ++angular) {
            const std::size_t previous_one = index(angular - 1, order);
            const std::size_t previous_two = index(angular - 2, order);
            const std::size_t current = index(angular, order);
            const double denominator = static_cast<double>(angular - order);
            const double first = 2.0 * static_cast<double>(angular) - 1.0;
            const double second = static_cast<double>(angular + order) - 1.0;
            solid[current] = (first * direction_z * solid[previous_one] -
                              second * radius_squared * solid[previous_two]) /
                             denominator;
            for (std::size_t component = 0; component < 3U; ++component) {
                const double z_component = component == 2U ? 1.0 : 0.0;
                const Complex first_term =
                    first * (z_component * solid[previous_one] +
                             direction_z * gradient[component][previous_one]);
                const Complex second_term =
                    second * (2.0 * directions[component] * solid[previous_two] +
                              radius_squared * gradient[component][previous_two]);
                gradient[component][current] = (first_term - second_term) / denominator;
            }
        }
    }
}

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
        // R7 双轨修复口径（l'Hôpital 首点 = 表三次样条在 r=0 的导数；本函数是 C++ 侧唯一实现，
        // Python 侧同一口径在 `adm.scf.box_local_grid` / 样条句柄构建处）。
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

namespace {

//: 均匀 `sr` 节点网格 `r_i = i·sr_dr`（含 r = 0），`n = ceil(r_cut/sr_dr)` ⇒ 末节点 ≥ r_cut。
std::vector<double> uniform_short_nodes(double cutoff_radius, double step) {
    const double ratio = cutoff_radius / step;
    std::size_t count = ratio <= 1.0 ? 1U : static_cast<std::size_t>(std::ceil(ratio - 1e-12));
    if (count < 3U) {
        count = 3U;  // NOT_A_KNOT 节点数下限（末节点 ≥ r_cut 仍成立）
    }
    std::vector<double> nodes(count + 1, 0.0);
    for (std::size_t index = 0; index <= count; ++index) {
        nodes[index] = static_cast<double>(index) * step;
    }
    return nodes;
}

//: n 点 Gauss–Legendre 节点/权重（[-1, 1]，Newton 迭代；确定性 ⇒ 跨平台逐位一致）。
//: mask 卷积 `(m*V_loc)` 的 `cosθ` 角度求积（ADR-0087 A2-3：≥ 32 点）。
void gauss_legendre_nodes(std::size_t count, std::vector<double>& nodes,
                          std::vector<double>& weights) {
    nodes.assign(count, 0.0);
    weights.assign(count, 0.0);
    for (std::size_t index = 0U; index < count; ++index) {
        double root = -std::cos(std::numbers::pi *
                                (static_cast<double>(index) + 0.75) /
                                (static_cast<double>(count) + 0.5));
        double derivative = 0.0;
        for (int iteration = 0; iteration < 100; ++iteration) {
            double previous = 1.0;
            double current = root;
            for (std::size_t degree = 2U; degree <= count; ++degree) {
                const double next =
                    ((2.0 * static_cast<double>(degree) - 1.0) * root * current -
                     (static_cast<double>(degree) - 1.0) * previous) /
                    static_cast<double>(degree);
                previous = current;
                current = next;
            }
            derivative = static_cast<double>(count) * (root * current - previous) /
                         (root * root - 1.0);
            const double step = current / derivative;
            root -= step;
            if (std::fabs(step) <= 1e-16) {
                break;
            }
        }
        nodes[index] = root;
        weights[index] = 2.0 / ((1.0 - root * root) * derivative * derivative);
    }
}

//: mask 卷积 `(m*V)(r)` 的径向 Simpson 区间数（≥ 400；偶数）。
constexpr std::size_t MASK_S_INTERVALS = 800U;
//: mask 卷积的 `cosθ` Gauss–Legendre 点数（≥ 32）。
constexpr std::size_t MASK_MU_POINTS = 32U;

}  // namespace

ShortRadialResult build_short_radial_spline(std::span<const double> local_nodes,
                                            std::span<const double> local_values,
                                            std::span<const double> mask_nodes,
                                            std::span<const double> mask_values,
                                            const ShortRadialSpec& spec) {
    const bool mask_method = spec.method == "mask";
    if (!mask_method && spec.method != "erf") {
        throw std::invalid_argument(
            "build_short_radial_spline: 非法 method（收到 \"" + spec.method +
            "\"；合法取值 \"mask\" / \"erf\"；\"erfc\" 是 \"erf\" 的别名，须在入口归一为 \"erf\"）");
    }
    require_radial_nodes(local_nodes, "build_short_radial_spline（V_loc）");
    if (local_values.size() != local_nodes.size()) {
        throw std::invalid_argument("build_short_radial_spline: V_loc 表长(" +
                                    std::to_string(local_values.size()) + ")须等于节点数(" +
                                    std::to_string(local_nodes.size()) + ")");
    }
    const double cutoff_radius = mask_method ? spec.rc_mask : spec.rmax_sr;
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument(std::string("build_short_radial_spline: ") +
                                    (mask_method ? "rc_mask" : "rmax_sr") +
                                    " 须为有限正数（Bohr），收到 " +
                                    std::to_string(cutoff_radius));
    }
    if (!std::isfinite(spec.sr_dr) || spec.sr_dr <= 0.0) {
        throw std::invalid_argument("build_short_radial_spline: sr_dr 须为有限正数（Bohr），收到 " +
                                    std::to_string(spec.sr_dr));
    }
    if (!std::isfinite(spec.z_valence) || spec.z_valence < 0.0) {
        throw std::invalid_argument(
            "build_short_radial_spline: z_valence 须为有限非负数（物种价电荷 Z_κ），收到 " +
            std::to_string(spec.z_valence));
    }
    if (!mask_method && (!std::isfinite(spec.beta_er) || spec.beta_er <= 0.0)) {
        throw std::invalid_argument("build_short_radial_spline: beta_er 须为有限正数（Bohr⁻¹），收到 " +
                                    std::to_string(spec.beta_er));
    }
    // V_loc 径向插值：UPF/pwproj 网格表（NOT_A_KNOT 样条）+ 表外连续库仑尾 −Z_κ/r。
    // 首个节点以下（UPF 网格 r[0] ≈ 1e-5）取首节点值（V_loc 光滑，误差 O(r[0])）。
    const CubicSpline1D local_spline(local_nodes, local_values, SplineBoundary::NOT_A_KNOT);
    const double local_radius = local_nodes.back();
    const double local_origin = local_values.front();
    const auto v_loc = [&](double radius) -> double {
        if (radius <= local_nodes.front()) {
            return local_origin;
        }
        if (radius <= local_radius) {
            return local_spline.evaluate(radius);
        }
        return spec.z_valence > 0.0 ? -spec.z_valence / radius : 0.0;
    };

    std::vector<double> nodes = uniform_short_nodes(cutoff_radius, spec.sr_dr);
    std::vector<double> values(nodes.size(), 0.0);
    if (mask_method) {
        require_radial_nodes(mask_nodes, "build_short_radial_spline（mask）");
        if (mask_values.size() != mask_nodes.size()) {
            throw std::invalid_argument("build_short_radial_spline: mask 表长(" +
                                        std::to_string(mask_values.size()) +
                                        ")须等于 mask 节点数(" +
                                        std::to_string(mask_nodes.size()) + ")");
        }
        const CubicSpline1D mask_spline(mask_nodes, mask_values, SplineBoundary::NOT_A_KNOT);
        const auto mask_at = [&](double radius) -> double {
            return radius <= spec.rc_mask ? mask_spline.evaluate(radius) : 0.0;
        };
        // s 求积表（复合 Simpson，[0, r_c] 上 MASK_S_INTERVALS 区间）：
        // 被积函数 s²·m(s)（s² 已就位，角度积分另乘 cosθ 求积权重）。
        std::vector<double> s_nodes(MASK_S_INTERVALS + 1, 0.0);
        std::vector<double> s_weights(MASK_S_INTERVALS + 1, 0.0);
        std::vector<double> s_squared_mask(MASK_S_INTERVALS + 1, 0.0);
        const double s_step = spec.rc_mask / static_cast<double>(MASK_S_INTERVALS);
        for (std::size_t index = 0; index <= MASK_S_INTERVALS; ++index) {
            const double radius = static_cast<double>(index) * s_step;
            const bool edge = (index % MASK_S_INTERVALS == 0);
            const double factor = edge ? 1.0 : ((index % 2 == 0) ? 2.0 : 4.0);
            s_nodes[index] = radius;
            s_weights[index] = factor * s_step / 3.0;
            s_squared_mask[index] = radius * radius * mask_at(radius);
        }
        std::vector<double> mu_nodes;
        std::vector<double> mu_weights;
        gauss_legendre_nodes(MASK_MU_POINTS, mu_nodes, mu_weights);
        for (std::size_t i = 0U; i < nodes.size(); ++i) {
            const double radius = nodes[i];
            if (radius > spec.rc_mask) {
                values[i] = 0.0;  // m 支撑外：壳层定理 ⇒ v_sr 严格 0
                continue;
            }
            double convolution = 0.0;
            for (std::size_t j = 0U; j <= MASK_S_INTERVALS; ++j) {
                if (s_squared_mask[j] == 0.0) {
                    continue;
                }
                const double distance_s = s_nodes[j];
                double angular = 0.0;
                for (std::size_t k = 0U; k < MASK_MU_POINTS; ++k) {
                    const double squared = radius * radius + distance_s * distance_s -
                                           2.0 * radius * distance_s * mu_nodes[k];
                    angular += mu_weights[k] *
                               v_loc(std::sqrt(squared > 0.0 ? squared : 0.0));
                }
                convolution += s_weights[j] * s_squared_mask[j] * angular;
            }
            values[i] = v_loc(radius) - 2.0 * std::numbers::pi * convolution;
        }
    } else {
        // erf：v_sr(r) = V_loc(r) + Z_κ·erf(β_er·r)/r；r→0 解析极限 V_loc(0) + 2Z_κβ_er/√π。
        const double origin_limit =
            v_loc(0.0) + 2.0 * spec.z_valence * spec.beta_er / std::sqrt(std::numbers::pi);
        for (std::size_t i = 0U; i < nodes.size(); ++i) {
            const double radius = nodes[i];
            if (radius > spec.rmax_sr) {
                values[i] = 0.0;
                continue;
            }
            if (radius < 1e-5) {
                values[i] = origin_limit;
                continue;
            }
            values[i] =
                v_loc(radius) + spec.z_valence * std::erf(spec.beta_er * radius) / radius;
        }
    }

    const CubicSpline1D spline(nodes, values, SplineBoundary::NOT_A_KNOT);
    const double window_start = 0.97 * cutoff_radius;
    double boundary_max = 0.0;
    for (std::size_t i = 0U; i < nodes.size(); ++i) {
        if (nodes[i] >= window_start && nodes[i] <= cutoff_radius) {
            boundary_max = std::max(boundary_max, std::fabs(values[i]));
        }
    }
    if (nodes.back() > cutoff_radius && cutoff_radius >= window_start) {
        // 截断点未必落在均匀节点上（r_cut 非 sr_dr 整数倍）⇒ 补一次样条值进诊断。
        boundary_max = std::max(boundary_max, std::fabs(spline.evaluate(cutoff_radius)));
    }
    if (spec.tol_boundary > 0.0 && !(boundary_max <= spec.tol_boundary)) {
        const std::string measured = std::to_string(boundary_max);
        const std::string limit = std::to_string(spec.tol_boundary);
        if (mask_method) {
            throw std::invalid_argument(
                "build_short_radial_spline: mask 边界残余 max|v_sr|(r ∈ [0.97·rc, rc]) = " +
                measured + " Ha 超过 tol_mask_boundary = " + limit +
                " Ha：请增大 rc（mask_rc / rc_by_species[κ]）或增大 tol_mask_boundary"
                "（残余随 rc 增大按 V_loc 的库仑偏差衰减；r > rc 的 v_sr 严格置 0）");
        }
        throw std::invalid_argument(
            "build_short_radial_spline: erf 边界残余 max|v_sr|(r ∈ [0.97·rmax_sr, rmax_sr]) = " +
            measured + " Ha 超过 tol_sr_boundary = " + limit +
            " Ha：请增大 rmax_sr 或增大 beta_er（远场 v_sr ~ −Z·erfc(β r)/r 需落到 tol 以下）");
    }
    return ShortRadialResult{std::move(spline), std::move(nodes), std::move(values),
                             cutoff_radius, boundary_max};
}

CubicSpline1D build_masked_projector_spline(const CubicSpline1D& beta_spline,
                                            std::span<const int> channel_angular,
                                            std::span<const double> beta_nodes,
                                            std::span<const double> beta_radial,
                                            std::span<const double> beta_support_radii,
                                            std::span<const double> mask_nodes,
                                            std::span<const double> mask_values,
                                            double cutoff_radius, double mask_parameter) {
    require_radial_nodes(beta_nodes, "build_masked_projector_spline（β）");
    require_radial_nodes(mask_nodes, "build_masked_projector_spline（mask）");
    const std::size_t channels = beta_spline.channel_count();
    const std::size_t beta_nodes_count = beta_nodes.size();
    if (channel_angular.size() != channels) {
        throw std::invalid_argument("build_masked_projector_spline: 通道角动量表长(" +
                                    std::to_string(channel_angular.size()) +
                                    ")须等于样条通道数(" + std::to_string(channels) + ")");
    }
    if (beta_radial.size() != channels * beta_nodes_count) {
        throw std::invalid_argument("build_masked_projector_spline: beta_radial 长(" +
                                    std::to_string(beta_radial.size()) +
                                    ")须等于通道数·节点数(" +
                                    std::to_string(channels * beta_nodes_count) + ")");
    }
    if (beta_support_radii.size() != channels) {
        throw std::invalid_argument("build_masked_projector_spline: 逐通道支撑半径表长(" +
                                    std::to_string(beta_support_radii.size()) +
                                    ")须等于样条通道数(" + std::to_string(channels) + ")");
    }
    if (mask_values.size() != mask_nodes.size()) {
        throw std::invalid_argument("build_masked_projector_spline: mask 表长(" +
                                    std::to_string(mask_values.size()) +
                                    ")须等于 mask 节点数(" + std::to_string(mask_nodes.size()) +
                                    ")");
    }
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument(
            "build_masked_projector_spline: cutoff_radius 须为有限正数（Bohr）");
    }
    if (!std::isfinite(mask_parameter) || mask_parameter <= 0.0) {
        throw std::invalid_argument("build_masked_projector_spline: mask 参数 η 须为有限正数");
    }
    if (!(mask_nodes.front() > 0.0)) {
        throw std::invalid_argument("build_masked_projector_spline: mask 节点须全为正（r > 0）");
    }
    for (const int angular : channel_angular) {
        if (angular < 0) {
            throw std::invalid_argument("build_masked_projector_spline: 通道角动量不得为负（收到 " +
                                        std::to_string(angular) + "）");
        }
    }
    // r_0 = UPF PP_BETA 原生 cutoff_radius（显式逐通道传入；禁扫描非零网格点推支撑尾）。
    for (std::size_t channel = 0U; channel < channels; ++channel) {
        const double support = beta_support_radii[channel];
        if (!std::isfinite(support) || !(support > 0.0)) {
            throw std::invalid_argument(
                "build_masked_projector_spline: 逐通道支撑半径 r_0 须为有限正数（Bohr，通道 " +
                std::to_string(channel) + "）");
        }
        if (!(cutoff_radius > support)) {
            throw std::invalid_argument(
                "build_masked_projector_spline: r_c(" + std::to_string(cutoff_radius) +
                ") 须大于 β 支撑 r_0(" + std::to_string(support) + ")（通道 " +
                std::to_string(channel) + "）");
        }
    }
    const CubicSpline1D mask_spline(mask_nodes, mask_values, SplineBoundary::NOT_A_KNOT);
    // 输出节点 = {0} ∪ mask_nodes（节点 0 的 g 值由逆 FT 在 r = 0 处求值 × mask 外推值）。
    std::vector<double> output_nodes;
    output_nodes.reserve(mask_nodes.size() + 1U);
    output_nodes.push_back(0.0);
    output_nodes.insert(output_nodes.end(), mask_nodes.begin(), mask_nodes.end());
    // 反/正变换 q 网格：16 面板复合 8 点 GL 于 [0, q_max]（C++/cupy 同序同常数）。
    constexpr std::size_t Q_PANEL_COUNT = 16U;
    constexpr std::size_t GL_POINT_COUNT = 8U;
    const double q_max = 2.0 * mask_parameter / cutoff_radius;
    const std::size_t q_count = Q_PANEL_COUNT * GL_POINT_COUNT;
    std::vector<double> q_radius(q_count, 0.0);
    std::vector<double> q_weight(q_count, 0.0);
    const double panel_width = q_max / static_cast<double>(Q_PANEL_COUNT);
    for (std::size_t panel = 0U; panel < Q_PANEL_COUNT; ++panel) {
        const double lower = panel_width * static_cast<double>(panel);
        const double upper = panel_width * static_cast<double>(panel + 1U);
        const double half = 0.5 * (upper - lower);
        const double middle = 0.5 * (upper + lower);
        for (std::size_t point = 0U; point < GL_POINT_COUNT; ++point) {
            q_radius[panel * GL_POINT_COUNT + point] = middle + half * GAUSS_LEGENDRE_NODES[point];
            q_weight[panel * GL_POINT_COUNT + point] = half * GAUSS_LEGENDRE_WEIGHTS[point];
        }
    }
    // mask 在输出节点的值（节点 0 走样条端点线性外推，与 `CubicSpline1D` 同口径）。
    std::vector<double> mask_output(output_nodes.size(), 0.0);
    mask_spline.evaluate_batch(std::span<const double>(output_nodes),
                               std::span<double>(mask_output));
    for (std::size_t index = 1U; index < output_nodes.size(); ++index) {
        mask_output[index] = mask_values[index - 1U];
    }
    if (!(mask_output[0] > 0.0)) {
        throw std::invalid_argument(
            "build_masked_projector_spline: mask 在 r = 0 的外推值须为正");
    }
    std::vector<std::vector<double>> channel_values(
        channels, std::vector<double>(output_nodes.size(), 0.0));
    // 逐通道：r_0 = 显式传入的 UPF 原生 cutoff_radius；w_m = β/m → 径向 FT → 带限 → 逆 FT → ×m。
    for (std::size_t channel = 0U; channel < channels; ++channel) {
        const std::span<const double> table(beta_radial.data() + channel * beta_nodes_count,
                                            beta_nodes_count);
        const bool all_zero = std::all_of(table.begin(), table.end(),
                                          [](double value) { return value == 0.0; });
        if (all_zero) {
            throw std::invalid_argument("build_masked_projector_spline: β 通道径向表全零（通道 " +
                                        std::to_string(channel) + "）");
        }
        const double support_radius = beta_support_radii[channel];
        // 面板边界 = {0, r_0} ∪ (β 节点 ∩ (0,r_0)) ∪ (mask 节点 ∩ (0,r_0))。
        std::vector<double> panel_edges;
        panel_edges.reserve(beta_nodes_count + mask_nodes.size() + 2U);
        panel_edges.push_back(0.0);
        for (const double node : beta_nodes) {
            if (node > 0.0 && node < support_radius) {
                panel_edges.push_back(node);
            }
        }
        for (const double node : mask_nodes) {
            if (node > 0.0 && node < support_radius) {
                panel_edges.push_back(node);
            }
        }
        panel_edges.push_back(support_radius);
        std::sort(panel_edges.begin(), panel_edges.end());
        panel_edges.erase(std::unique(panel_edges.begin(), panel_edges.end()), panel_edges.end());
        std::vector<double> sample_radius;
        std::vector<double> sample_weight;
        sample_radius.reserve(GL_POINT_COUNT * (panel_edges.size() - 1U));
        sample_weight.reserve(GL_POINT_COUNT * (panel_edges.size() - 1U));
        for (std::size_t panel = 0U; panel + 1U < panel_edges.size(); ++panel) {
            const double lower = panel_edges[panel];
            const double upper = panel_edges[panel + 1U];
            if (!(upper > lower)) {
                continue;
            }
            const double half = 0.5 * (upper - lower);
            const double middle = 0.5 * (upper + lower);
            for (std::size_t point = 0U; point < GL_POINT_COUNT; ++point) {
                sample_radius.push_back(middle + half * GAUSS_LEGENDRE_NODES[point]);
                sample_weight.push_back(half * GAUSS_LEGENDRE_WEIGHTS[point]);
            }
        }
        const std::size_t sample_count = sample_radius.size();
        std::vector<double> beta_samples(sample_radius.size() * channels, 0.0);
        std::vector<std::span<double>> beta_dst;
        beta_dst.reserve(channels);
        for (std::size_t other = 0U; other < channels; ++other) {
            beta_dst.emplace_back(beta_samples.data() + other * sample_count, sample_count);
        }
        beta_spline.evaluate_vector_batch(std::span<const double>(sample_radius),
                                          std::span<std::span<double>>(beta_dst));
        std::vector<double> mask_sample(sample_count, 0.0);
        mask_spline.evaluate_batch(std::span<const double>(sample_radius),
                                   std::span<double>(mask_sample));
        const double* const channel_beta = beta_samples.data() + channel * sample_count;
        std::vector<double> weighted_integrand(sample_count, 0.0);
        for (std::size_t point = 0U; point < sample_count; ++point) {
            if (!(mask_sample[point] > 0.0)) {
                throw std::invalid_argument(
                    "build_masked_projector_spline: 被积区间内 mask 须为正（通道 " +
                    std::to_string(channel) + "，r≈" + std::to_string(sample_radius[point]) + "）");
            }
            const double masked_quotient = channel_beta[point] / mask_sample[point];
            weighted_integrand[point] =
                masked_quotient * sample_radius[point] * sample_radius[point] * sample_weight[point];
        }
        const int angular = channel_angular[channel];
        std::vector<double> masked_fourier(q_count, 0.0);
        for (std::size_t q_index = 0U; q_index < q_count; ++q_index) {
            const double momentum = q_radius[q_index];
            double total = 0.0;
            for (std::size_t point = 0U; point < sample_count; ++point) {
                total += weighted_integrand[point] *
                         calc_spherical_bessel(angular, momentum * sample_radius[point]);
            }
            masked_fourier[q_index] = total;
        }
        std::vector<double> q_measure(q_count, 0.0);
        for (std::size_t q_index = 0U; q_index < q_count; ++q_index) {
            q_measure[q_index] = masked_fourier[q_index] * q_radius[q_index] *
                                 q_radius[q_index] * q_weight[q_index];
        }
        constexpr double INVERSE_FACTOR = 2.0 / 3.14159265358979323846;
        for (std::size_t node = 0U; node < output_nodes.size(); ++node) {
            const double radius = output_nodes[node];
            double total = 0.0;
            for (std::size_t q_index = 0U; q_index < q_count; ++q_index) {
                total += q_measure[q_index] *
                         calc_spherical_bessel(angular, radius * q_radius[q_index]);
            }
            channel_values[channel][node] = INVERSE_FACTOR * total * mask_output[node];
        }
    }
    std::vector<std::span<const double>> channel_spans;
    channel_spans.reserve(channels);
    for (const std::vector<double>& values : channel_values) {
        channel_spans.emplace_back(values);
    }
    return CubicSpline1D::vector_valued(output_nodes, channel_spans, SplineBoundary::NOT_A_KNOT);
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

void calc_beta_y_table(const CubicSpline1D& radial_spline, std::span<const int> channel_angular,
                       double cutoff_radius, std::span<const double> radii,
                       std::span<const double> unit, std::span<double> values) {
    const std::size_t channels = radial_spline.channel_count();
    if (channel_angular.size() != channels) {
        throw std::invalid_argument("calc_beta_y_table: 通道角动量表长(" +
                                    std::to_string(channel_angular.size()) + ")须等于样条通道数(" +
                                    std::to_string(channels) + ")");
    }
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument("calc_beta_y_table: cutoff_radius 须为有限正数（Bohr）");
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
    // 逐通道 g(r_p)（一次向量值批量求值；CubicSpline1D 是唯一径向插值实现）。
    std::vector<double> radial(channels * point_count, 0.0);
    std::vector<std::span<double>> radial_dst;
    radial_dst.reserve(channels);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        radial_dst.emplace_back(radial.data() + channel * point_count, point_count);
    }
    radial_spline.evaluate_vector_batch(radii, radial_dst);
    // 行序 = 通道序（l 升序、ζ 升序）→ m = −l..+l 升序（与既有每 act 求值路同序）。
    std::size_t row = 0U;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const int angular = channel_angular[channel];
        const std::span<const double> channel_radial(radial.data() + channel * point_count,
                                                     point_count);
        for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
            const std::span<double> target(values.data() + row * point_count, point_count);
            // calc_spherical_harmonic 直接写目标行，再乘 g(r)（唯一球谐实现）；r > rc 严格 0。
            calc_spherical_harmonic(angular, magnetic, unit, target);
            for (std::size_t point = 0; point < point_count; ++point) {
                target[point] = radii[point] <= cutoff_radius
                                    ? target[point] * channel_radial[point]
                                    : 0.0;
            }
            ++row;
        }
    }
}

void calc_beta_y_gradient(const CubicSpline1D& radial_spline,
                          std::span<const int> channel_angular, double cutoff_radius,
                          std::span<const double> radii, std::span<const double> unit,
                          std::span<double> values) {
    const std::size_t channels = radial_spline.channel_count();
    if (channel_angular.size() != channels) {
        throw std::invalid_argument("calc_beta_y_gradient: 通道角动量表长(" +
                                    std::to_string(channel_angular.size()) + ")须等于样条通道数(" +
                                    std::to_string(channels) + ")");
    }
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument("calc_beta_y_gradient: cutoff_radius 须为有限正数（Bohr）");
    }
    const std::size_t point_count = radii.size();
    if (unit.size() != 3U * point_count) {
        throw std::invalid_argument("calc_beta_y_gradient: unit 长(" +
                                    std::to_string(unit.size()) + ")须等于 3·点数(" +
                                    std::to_string(3U * point_count) + ")");
    }
    std::size_t rows = 0U;
    int maximum_angular = 0;
    for (const int angular : channel_angular) {
        if (angular < 0) {
            throw std::invalid_argument("calc_beta_y_gradient: 通道角动量不得为负（收到 " +
                                        std::to_string(angular) + "）");
        }
        rows += 2U * static_cast<std::size_t>(angular) + 1U;
        maximum_angular = angular > maximum_angular ? angular : maximum_angular;
    }
    const std::size_t expected = 3U * rows * point_count;
    if (values.size() != expected) {
        throw std::invalid_argument("calc_beta_y_gradient: values 长(" +
                                    std::to_string(values.size()) + ")须等于 3·行数(" +
                                    std::to_string(rows) + ")·点数(" +
                                    std::to_string(point_count) + ")");
    }
    if (point_count == 0U || rows == 0U) {
        return;
    }
    std::vector<double> beta(channels * point_count, 0.0);
    std::vector<double> beta_prime(channels * point_count, 0.0);
    std::vector<std::span<double>> beta_dst;
    std::vector<std::span<double>> beta_prime_dst;
    beta_dst.reserve(channels);
    beta_prime_dst.reserve(channels);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        beta_dst.emplace_back(beta.data() + channel * point_count, point_count);
        beta_prime_dst.emplace_back(beta_prime.data() + channel * point_count, point_count);
    }
    radial_spline.evaluate_vector_batch(radii, beta_dst);
    radial_spline.evaluate_vector_derivatives(radii, beta_prime_dst);
    // 逐行元数据（行序 = 通道序 → m=−l..+l；与 calc_beta_y_table 相同）。
    struct RowSpec {
        std::size_t channel;
        int angular;
        int magnetic;
        int order;
        double norm;
    };
    std::vector<RowSpec> row_specs;
    row_specs.reserve(rows);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const int angular = channel_angular[channel];
        for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
            const int order = magnetic < 0 ? -magnetic : magnetic;
            row_specs.push_back({channel, angular, magnetic, order,
                                 harmonic_gradient_norm(angular, magnetic, order)});
        }
    }
    std::vector<std::complex<double>> solid;
    std::array<std::vector<std::complex<double>>, 3> gradient;
    for (std::size_t point = 0; point < point_count; ++point) {
        const double radius = radii[point];
        const double* const direction = unit.data() + 3U * point;
        solid_harmonic_gradients(direction[0], direction[1], direction[2], maximum_angular,
                                 solid, gradient);
        const int stride = maximum_angular + 1;
        for (std::size_t row = 0; row < row_specs.size(); ++row) {
            const RowSpec& spec = row_specs[row];
            const std::size_t harmonic_index =
                static_cast<std::size_t>(spec.order * stride + spec.angular);
            const std::complex<double> harmonic = solid[harmonic_index];
            const double value = spec.magnetic >= 0 ? harmonic.real() : harmonic.imag();
            double gradient_value[3] = {0.0, 0.0, 0.0};
            if (radius > 0.0 && radius <= cutoff_radius) {
                const double beta_value = beta[spec.channel * point_count + point];
                const double beta_derivative = beta_prime[spec.channel * point_count + point];
                const double radial = beta_value / radius;
                for (std::size_t component = 0; component < 3U; ++component) {
                    const std::complex<double> term = gradient[component][harmonic_index];
                    const double harmonic_gradient = spec.magnetic >= 0 ? term.real() : term.imag();
                    gradient_value[component] =
                        (beta_derivative - static_cast<double>(spec.angular) * radial) *
                            spec.norm * value * direction[component] +
                        radial * spec.norm * harmonic_gradient;
                }
            }
            for (std::size_t component = 0; component < 3U; ++component) {
                values[(3U * row + component) * point_count + point] = gradient_value[component];
            }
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

void calc_short_gradient_table(const CubicSpline1D& short_spline, double cutoff_radius,
                                   std::span<const double> radii, std::span<const double> unit,
                                   std::span<double> gradient) {
    const std::size_t point_count = radii.size();
    if (unit.size() != 3U * point_count) {
        throw std::invalid_argument("calc_short_gradient_table: unit 长(" +
                                    std::to_string(unit.size()) + ")须等于 3·点数(" +
                                    std::to_string(3U * point_count) + ")");
    }
    if (gradient.size() != 3U * point_count) {
        throw std::invalid_argument("calc_short_gradient_table: gradient 长(" +
                                    std::to_string(gradient.size()) + ")须等于 3·点数(" +
                                    std::to_string(3U * point_count) + ")");
    }
    if (point_count == 0U) {
        return;
    }
    std::vector<double> derivative(point_count, 0.0);
    short_spline.evaluate_derivative_batch(radii, std::span<double>(derivative));
    for (std::size_t point = 0U; point < point_count; ++point) {
        const bool inside = radii[point] <= cutoff_radius;
        for (std::size_t component = 0U; component < 3U; ++component) {
            // 零半径点 unit = 0（既有 calc_displacement_radii_unit 约定）⇒ 梯度严格 0。
            gradient[3U * point + component] =
                inside ? derivative[point] * unit[3U * point + component] : 0.0;
        }
    }
}

namespace {

//: 通用径向样条 `f(r)` 的 8 点 Gauss–Legendre 面板求积准备（`calc_short_radial_fourier` 与
//: `radial_fourier_derivative` 共用同一面板/节点/上界口径）：返回 `(sample_radius,
//: sample_weight)`；调用方再决定被积函数的 r 幂次与球贝塞尔阶数。
void radial_gauss_panel_nodes(const CubicSpline1D& radial_spline,
                              std::span<const double> nodes, double cutoff_radius,
                              const char* what, std::vector<double>& sample_radius,
                              std::vector<double>& sample_weight) {
    if (radial_spline.channel_count() != 1U) {
        throw std::invalid_argument(std::string(what) + ": 径向样条须为单通道（收到 " +
                                    std::to_string(radial_spline.channel_count()) + " 通道）");
    }
    require_radial_nodes(nodes, what);
    if (radial_spline.node_count() != nodes.size()) {
        throw std::invalid_argument(std::string(what) + ": nodes 长(" +
                                    std::to_string(nodes.size()) + ")须等于样条节点数(" +
                                    std::to_string(radial_spline.node_count()) + ")");
    }
    if (!std::isfinite(cutoff_radius) || cutoff_radius <= 0.0) {
        throw std::invalid_argument(std::string(what) + ": cutoff_radius 须为有限正数（Bohr）");
    }
    // 积分上界：rc 与样条末节点的较小者（m(r > rc) 严格 0 ⇒ 样条在 rc 之外不参与积分）。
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
    sample_radius.clear();
    sample_weight.clear();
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
}

} // namespace

void calc_short_radial_fourier(const CubicSpline1D& short_spline, std::span<const double> nodes,
                               double cutoff_radius, std::span<const double> q_values,
                               std::span<double> values) {
    if (values.size() != q_values.size()) {
        throw std::invalid_argument("calc_short_radial_fourier: values 长(" +
                                    std::to_string(values.size()) + ")须等于 q_values 长(" +
                                    std::to_string(q_values.size()) + ")");
    }
    std::vector<double> sample_radius;
    std::vector<double> sample_weight;
    radial_gauss_panel_nodes(short_spline, nodes, cutoff_radius, "calc_short_radial_fourier",
                             sample_radius, sample_weight);
    if (values.empty()) {
        return;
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

void radial_fourier_derivative(const CubicSpline1D& radial_spline,
                                         std::span<const double> nodes, double cutoff_radius,
                                         std::span<const double> q_values,
                                         std::span<double> values) {
    if (values.size() != q_values.size()) {
        throw std::invalid_argument("radial_fourier_derivative: values 长(" +
                                    std::to_string(values.size()) + ")须等于 q_values 长(" +
                                    std::to_string(q_values.size()) + ")");
    }
    std::vector<double> sample_radius;
    std::vector<double> sample_weight;
    radial_gauss_panel_nodes(radial_spline, nodes, cutoff_radius,
                             "radial_fourier_derivative", sample_radius,
                             sample_weight);
    if (values.empty()) {
        return;
    }
    // 同一面板上的 ∂/∂|G|²[(4π)∫r²f(r)j₀(‖G‖r)dr] = −(1/(2‖G‖))·(4π)∫r³f(r)j₁(‖G‖r)dr。
    std::vector<double> weighted(sample_radius.size(), 0.0);
    radial_spline.evaluate_batch(std::span<const double>(sample_radius),
                                 std::span<double>(weighted));
    for (std::size_t point = 0U; point < sample_radius.size(); ++point) {
        weighted[point] *= sample_weight[point] * sample_radius[point] * sample_radius[point] *
                           sample_radius[point];
    }
    constexpr double FOUR_PI = 4.0 * 3.14159265358979323846;
    for (std::size_t value_index = 0U; value_index < q_values.size(); ++value_index) {
        const double momentum = q_values[value_index];
        if (!(momentum > 0.0)) {
            values[value_index] = 0.0;
            continue;
        }
        double total = 0.0;
        for (std::size_t point = 0U; point < sample_radius.size(); ++point) {
            const double argument = momentum * sample_radius[point];
            const double spherical_bessel_one =
                argument == 0.0 ? 0.0
                                : std::sin(argument) / (argument * argument) -
                                      std::cos(argument) / argument;
            total += weighted[point] * spherical_bessel_one;
        }
        values[value_index] = -0.5 * FOUR_PI * total / momentum;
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
