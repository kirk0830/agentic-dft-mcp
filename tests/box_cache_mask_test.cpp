#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/pw/box_cache.h"

// wave-38/RS-C1：Wang 带限投影子构造（w_m'·m）C++ 单测。
//   1. r_c ≤ r_0 显式拒绝（r_0 = 显式传入的 UPF PP_BETA 原生 cutoff_radius）；
//   2. 显式 support_radii 被采用（积分上限随之改变），且非法支撑/长度不符显式拒绝；
//   3. 投影子表/梯度表的 r > r_c 紧支撑截断；
//   4. l=0、ψ=1（q=0）投影恒等式：∫ g(r) d³r ≈ ∫ β(r) d³r（误差由 mask q 空间尾控制）。
namespace {

constexpr double R0 = 1.5;
constexpr double RC = 2.0;
constexpr double ETA = 15.0;
constexpr std::size_t BETA_NODES = 31;
constexpr std::size_t MASK_NODES = 40;
constexpr std::size_t GL_NODES = 8;
//: 8 点 Gauss–Legendre（与 box_cache.cpp 同表）。
constexpr double GAUSS_NODES[GL_NODES] = {
    -0.96028985649753623168, -0.79666647741362673959, -0.52553240991632898582,
    -0.18343464249564980494, 0.18343464249564980494,  0.52553240991632898582,
    0.79666647741362673959,  0.96028985649753623168};
constexpr double GAUSS_WEIGHTS[GL_NODES] = {
    0.10122853629037625915, 0.22238103445337447054, 0.31370664587788728734, 0.36268378337836198297,
    0.36268378337836198297, 0.31370664587788728734, 0.22238103445337447054, 0.10122853629037625915};

double beta_radial(double radius) {
    if (radius >= R0) {
        return 0.0;
    }
    const double scaled = radius / R0;
    const double taper = 1.0 - scaled * scaled;
    return taper * taper * taper * taper;
}

struct Fixture {
    std::vector<double> nodes;
    std::vector<double> radial_table;
    adm::CubicSpline1D beta_spline;
    std::vector<double> mask_nodes;
    std::vector<double> mask_values;
    adm::CubicSpline1D projector;

    Fixture()
        : nodes(BETA_NODES, 0.0),
          radial_table(BETA_NODES, 0.0),
          beta_spline(make_spline()),
          mask_nodes(MASK_NODES, 0.0),
          mask_values(MASK_NODES, 0.0),
          projector(build_projector()) {}

    static std::vector<double> make_nodes() {
        std::vector<double> values(BETA_NODES, 0.0);
        for (std::size_t index = 0; index < BETA_NODES; ++index) {
            values[index] = R0 * static_cast<double>(index) / static_cast<double>(BETA_NODES - 1U);
        }
        return values;
    }

    adm::CubicSpline1D make_spline() {
        nodes = make_nodes();
        for (std::size_t index = 0; index < BETA_NODES; ++index) {
            radial_table[index] = nodes[index] * beta_radial(nodes[index]);
        }
        return adm::build_beta_radial_spline(nodes, radial_table, 1U);
    }

    std::vector<double> make_mask_nodes() const {
        std::vector<double> values(MASK_NODES, 0.0);
        for (std::size_t index = 0; index < MASK_NODES; ++index) {
            values[index] = RC * static_cast<double>(index + 1U) / static_cast<double>(MASK_NODES);
        }
        return values;
    }

    std::vector<double> make_mask_values() const {
        std::vector<double> values(MASK_NODES, 0.0);
        for (std::size_t index = 0; index < MASK_NODES; ++index) {
            const double scaled = mask_nodes[index] / RC;
            const double taper = 1.0 - scaled * scaled;
            values[index] = taper * taper * taper * taper;
        }
        return values;
    }

    adm::CubicSpline1D build_projector() {
        mask_nodes = make_mask_nodes();
        mask_values = make_mask_values();
        const std::array<int, 1> angular{0};
        const std::array<double, 1> support{R0};
        return adm::build_masked_projector_spline(
            beta_spline, std::span<const int>(angular), std::span<const double>(nodes),
            std::span<const double>(radial_table), std::span<const double>(support),
            std::span<const double>(mask_nodes), std::span<const double>(mask_values), RC, ETA);
    }
};

} // namespace

TEST(BoxCacheMaskTest, RejectsCutoffNotLargerThanSupport) {
    const Fixture fixture;
    const std::array<int, 1> angular{0};
    const std::vector<double> mask_nodes = fixture.make_mask_nodes();
    std::vector<double> mask_values(MASK_NODES, 0.0);
    for (std::size_t index = 0; index < MASK_NODES; ++index) {
        const double scaled = mask_nodes[index] / RC;
        const double taper = 1.0 - scaled * scaled;
        mask_values[index] = taper * taper;
    }
    const auto build = [&fixture, &angular, &mask_nodes, &mask_values](
                           double cutoff, const std::vector<double>& support) {
        return adm::build_masked_projector_spline(
            fixture.beta_spline, std::span<const int>(angular),
            std::span<const double>(fixture.nodes),
            std::span<const double>(fixture.radial_table), std::span<const double>(support),
            std::span<const double>(mask_nodes), std::span<const double>(mask_values), cutoff,
            ETA);
    };
    const std::vector<double> support{R0};
    EXPECT_THROW(build(R0, support), std::invalid_argument);       // r_c == r_0（严格不等式）
    EXPECT_THROW(build(0.5 * R0, support), std::invalid_argument); // r_c < r_0
    EXPECT_NO_THROW(build(RC, support));
    // 支撑半径表长不符 / 非正 / 非有限均显式拒绝。
    EXPECT_THROW(build(RC, std::vector<double>{}), std::invalid_argument);
    EXPECT_THROW(build(RC, std::vector<double>{R0, R0}), std::invalid_argument);
    EXPECT_THROW(build(RC, std::vector<double>{0.0}), std::invalid_argument);
    EXPECT_THROW(build(RC, std::vector<double>{-1.0}), std::invalid_argument);
    EXPECT_THROW(build(RC, std::vector<double>{std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
}

TEST(BoxCacheMaskTest, ExplicitSupportRadiusGovernsIntegrationUpperBound) {
    const Fixture fixture;
    const std::array<int, 1> angular{0};
    const std::vector<double> mask_nodes = fixture.make_mask_nodes();
    std::vector<double> mask_values(MASK_NODES, 0.0);
    for (std::size_t index = 0; index < MASK_NODES; ++index) {
        const double scaled = mask_nodes[index] / RC;
        const double taper = 1.0 - scaled * scaled;
        mask_values[index] = taper * taper;
    }
    const auto build = [&fixture, &angular, &mask_nodes, &mask_values](
                           const std::vector<double>& support) {
        return adm::build_masked_projector_spline(
            fixture.beta_spline, std::span<const int>(angular),
            std::span<const double>(fixture.nodes),
            std::span<const double>(fixture.radial_table), std::span<const double>(support),
            std::span<const double>(mask_nodes), std::span<const double>(mask_values), RC, ETA);
    };
    // β 表末个非零节点 = 1.45；显式支撑分别取 R0 = 1.5 与 1.0（均 < r_c = 2.0）。
    const adm::CubicSpline1D outer_spline = build(std::vector<double>{R0});
    const adm::CubicSpline1D inner_spline = build(std::vector<double>{1.0});
    const std::vector<double> queries{0.25, 0.75, 1.2};
    std::vector<double> outer_values(queries.size(), 0.0);
    std::vector<double> inner_values(queries.size(), 0.0);
    outer_spline.evaluate_batch(std::span<const double>(queries), std::span<double>(outer_values));
    inner_spline.evaluate_batch(std::span<const double>(queries), std::span<double>(inner_values));
    double worst = 0.0;
    for (std::size_t point = 0U; point < queries.size(); ++point) {
        worst = std::max(worst, std::abs(outer_values[point] - inner_values[point]));
    }
    // 积分上限随显式 support 改变（若仍取末个非零节点，两表必逐位相同）。
    EXPECT_GT(worst, 1.0e-4);
}

TEST(BoxCacheMaskTest, TableAndGradientTruncateBeyondCutoff) {
    const Fixture fixture;
    const std::array<int, 1> angular{0};
    const std::vector<double> radii{0.5, 1.9, RC + 1.0e-4, 2.1};
    const std::vector<double> unit{0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
    std::vector<double> values(radii.size(), 0.0);
    std::vector<double> gradient(3U * radii.size(), 0.0);
    adm::calc_beta_y_table(fixture.projector, std::span<const int>(angular), RC,
                           std::span<const double>(radii), std::span<const double>(unit),
                           std::span<double>(values));
    adm::calc_beta_y_gradient(fixture.projector, std::span<const int>(angular), RC,
                              std::span<const double>(radii), std::span<const double>(unit),
                              std::span<double>(gradient));
    EXPECT_GT(std::abs(values[0]), 1.0e-3);
    EXPECT_NE(values[1], 0.0);
    for (std::size_t point = 2U; point < radii.size(); ++point) {
        EXPECT_EQ(values[point], 0.0);
        for (std::size_t component = 0U; component < 3U; ++component) {
            EXPECT_EQ(gradient[component * radii.size() + point], 0.0);
        }
    }
}

TEST(BoxCacheMaskTest, ZeroMomentumProjectionMatchesBareRadialIntegral) {
    const Fixture fixture;
    // 独立参考：解析被积 β(r)=(1−(r/r0)²)^4 的 4π∫β r² dr 用密集梯形求和（与样条/变换无关）。
    const std::size_t dense = 200001U;
    double expected_radial = 0.0;
    for (std::size_t index = 0U; index < dense; ++index) {
        const double radius = R0 * static_cast<double>(index) / static_cast<double>(dense - 1U);
        const double weight = (index == 0U || index + 1U == dense) ? 0.5 : 1.0;
        expected_radial += weight * beta_radial(radius) * radius * radius;
    }
    expected_radial *= R0 / static_cast<double>(dense - 1U);
    const double expected = 4.0 * 3.14159265358979323846 * expected_radial;
    std::vector<double> edges;
    edges.reserve(MASK_NODES + 2U);
    edges.push_back(0.0);
    for (const double node : fixture.mask_nodes) {
        if (node < RC) {
            edges.push_back(node);
        }
    }
    edges.push_back(RC);
    std::vector<double> sample;
    std::vector<double> weight;
    for (std::size_t panel = 0U; panel + 1U < edges.size(); ++panel) {
        const double lower = edges[panel];
        const double upper = edges[panel + 1U];
        if (!(upper > lower)) {
            continue;
        }
        const double half = 0.5 * (upper - lower);
        const double middle = 0.5 * (upper + lower);
        for (std::size_t point = 0U; point < GL_NODES; ++point) {
            sample.push_back(middle + half * GAUSS_NODES[point]);
            weight.push_back(half * GAUSS_WEIGHTS[point]);
        }
    }
    std::vector<double> values(sample.size(), 0.0);
    fixture.projector.evaluate_batch(std::span<const double>(sample), std::span<double>(values));
    double integral = 0.0;
    for (std::size_t point = 0U; point < sample.size(); ++point) {
        integral += values[point] * sample[point] * sample[point] * weight[point];
    }
    const double actual = 4.0 * 3.14159265358979323846 * integral;
    EXPECT_NEAR(actual, expected, 1.0e-5 * std::abs(expected));
}
