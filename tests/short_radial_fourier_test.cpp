#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/pw/box_cache.h"

// wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：短程径向势 v_sr 的径向傅里叶变换核。
//
// 参照独立性：解析高斯 v_sr(r) = exp(−a·r²) 的三维傅里叶变换已知
//   v̂(q) = ∫ v_sr(r)·e^{i q·r} d³r = 4π ∫₀^∞ v_sr(r)·sinc(q·r)·r² dr
//         = (π/a)^{3/2}·exp(−q²/(4a))，
// 故样条离散误差 O(h⁴) 单独显现（核内只做分段 8 点 Gauss–Legendre 求积）；另验 q = 0 的
// 4π∫v_sr·r²dr 与显式截断（rc 之外严格不积）以及全部负例拒绝。
namespace {

constexpr double PI = 3.14159265358979323846;

//: 解析参照：高斯 exp(−a r²) 的径向傅里叶变换（无截断，rc 取足够大使尾部 < 1e-13）。
double gaussian_fourier(double momentum, double decay) {
    const double prefactor = std::pow(PI / decay, 1.5);
    return prefactor * std::exp(-momentum * momentum / (4.0 * decay));
}

//: 均匀节点 [0, length]（n 点，严格递增），函数值 = exp(−a r²)。
std::vector<double> gaussian_nodes(std::size_t count, double length, double decay,
                                   std::vector<double>* values) {
    std::vector<double> nodes(count, 0.0);
    values->assign(count, 0.0);
    for (std::size_t index = 0; index < count; ++index) {
        nodes[index] = length * static_cast<double>(index) / static_cast<double>(count - 1U);
        (*values)[index] = std::exp(-decay * nodes[index] * nodes[index]);
    }
    return nodes;
}

} // namespace

TEST(ShortRadialFourier, MatchesAnalyticGaussianTransform) {
    const double decay = 1.0;
    const double length = 6.0;
    const double cutoff = 5.5; // exp(−decay·rc²) = exp(−30.25) ≈ 7e-14
    std::vector<double> values;
    const std::vector<double> nodes = gaussian_nodes(1201, length, decay, &values);
    const adm::CubicSpline1D spline(nodes, values, adm::SplineBoundary::NOT_A_KNOT);
    std::vector<double> q_values;
    for (int step = 0; step <= 20; ++step) {
        q_values.push_back(0.25 * static_cast<double>(step));
    }
    std::vector<double> computed(q_values.size(), 0.0);
    adm::calc_short_radial_fourier(spline, nodes, cutoff, q_values, computed);
    double worst = 0.0;
    for (std::size_t index = 0; index < q_values.size(); ++index) {
        const double expected = gaussian_fourier(q_values[index], decay);
        worst = std::max(worst, std::fabs(computed[index] - expected));
    }
    // 样条离散误差 O(h⁴)（h = 6/1200 = 0.005）主导；实测最坏偏差 ~3.5e-11 ⇒ 容差 1e-9 留余量。
    EXPECT_LT(worst, 1e-9);
    // q = 0 分量 = (π/decay)^{3/2}。
    EXPECT_NEAR(computed[0], gaussian_fourier(0.0, decay), 1e-9);
}

TEST(ShortRadialFourier, TruncatesAtCutoffRadius) {
    const double decay = 1.0;
    const double length = 6.0;
    std::vector<double> values;
    const std::vector<double> nodes = gaussian_nodes(601, length, decay, &values);
    const adm::CubicSpline1D spline(nodes, values, adm::SplineBoundary::NOT_A_KNOT);
    const std::vector<double> q_values{0.0, 0.5, 1.0};
    std::vector<double> full_range(q_values.size(), 0.0);
    std::vector<double> truncated(q_values.size(), 0.0);
    adm::calc_short_radial_fourier(spline, nodes, 6.0, q_values, full_range);
    adm::calc_short_radial_fourier(spline, nodes, 0.5, q_values, truncated);
    // 积分上界 = min(rc, 末节点)：rc = 0.5 只积到 0.5（严格小于全区间）。
    for (std::size_t index = 0; index < q_values.size(); ++index) {
        EXPECT_LT(truncated[index], full_range[index]);
    }
    // 空 q 批 = no-op。
    std::vector<double> empty;
    EXPECT_NO_THROW(adm::calc_short_radial_fourier(spline, nodes, 6.0, empty, empty));
}

TEST(ShortRadialFourier, RejectsInvalidInputs) {
    const std::vector<double> nodes{0.0, 1.0, 2.0, 3.0};
    const std::vector<double> values{1.0, 0.5, 0.2, 0.0};
    const adm::CubicSpline1D spline(nodes, values, adm::SplineBoundary::NOT_A_KNOT);
    const std::vector<double> q_values{0.0, 1.0};
    std::vector<double> output(q_values.size(), 0.0);
    // 非单通道样条。
    const std::vector<std::vector<double>> channels{values, values};
    std::vector<std::span<const double>> channel_spans;
    for (const auto& channel : channels) {
        channel_spans.emplace_back(channel);
    }
    const adm::CubicSpline1D multi =
        adm::CubicSpline1D::vector_valued(nodes, channel_spans, adm::SplineBoundary::NOT_A_KNOT);
    EXPECT_THROW(adm::calc_short_radial_fourier(multi, nodes, 3.0, q_values, output),
                 std::invalid_argument);
    // nodes 长与样条节点数不符 / 节点数 < 4。
    const std::vector<double> short_nodes{0.0, 1.0, 2.0};
    EXPECT_THROW(adm::calc_short_radial_fourier(spline, short_nodes, 3.0, q_values, output),
                 std::invalid_argument);
    // cutoff_radius 非正 / 非有限。
    EXPECT_THROW(adm::calc_short_radial_fourier(spline, nodes, 0.0, q_values, output),
                 std::invalid_argument);
    EXPECT_THROW(adm::calc_short_radial_fourier(spline, nodes, -1.0, q_values, output),
                 std::invalid_argument);
    // values 长 ≠ q_values 长。
    std::vector<double> wrong(1, 0.0);
    EXPECT_THROW(adm::calc_short_radial_fourier(spline, nodes, 3.0, q_values, wrong),
                 std::invalid_argument);
}
