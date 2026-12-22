#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/math/cubic_spline.h"

// 三次样条基础设施（ADR-0058 D2）单测：1D 标量/向量值 + 3D 张量积。
//
// 容差口径（任务卡「验收标准」）：
//   · 解析对照 1e-12（1D）/ 1e-10（3D）；
//   · 3D 张量积的**离节点**解析误差是 O(h⁴)（三次样条收敛阶），网格够密才到 1e-10——
//     实测 [0,π]×[0,2π]×[0,1] 上 sin·cos·exp 的误差：9³ → 1.2e-2、17³ → 5.9e-4、
//     33³ → 7.7e-6、65³ → 4.6e-7；推到 1e-10 需每轴 h ≲ 0.006（nx≈500 / ny≈1050 /
//     nz≈170 ≈ 1e8 节点，8 张 Hermite 表 ≈ 6 GB），单测不可行。故本文件把「3D 插值
//     正确性」拆成四条可测断言：
//       ① 节点值精确复现（1e-12）；
//       ② 每轴为三次多项式的可分离函数**精确**（1e-12，样条空间含全体三轴三次多项式）；
//       ③ sin·cos·exp 的离节点误差按 h⁴ 收敛（相邻两档误差比 ≈ 16）；
//       ④ 与「沿三轴逐次 1D 样条收缩」逐点一致（1e-12，张量积的等价判据）。
//   · 与 scipy 的逐点对照在 Python 侧（tests/python/test_spline.py）。

namespace {

using adm::CubicSpline1D;
using adm::CubicSpline3D;
using adm::SplineBoundary;
using adm::SplineGridFactor;

constexpr double PI = std::numbers::pi;

// 等间距节点（含两端点）。
std::vector<double> linspace(double start, double stop, std::size_t count) {
    std::vector<double> nodes(count, start);
    const double step = (stop - start) / static_cast<double>(count - 1);
    for (std::size_t i = 0; i < count; ++i) {
        nodes[i] = start + step * static_cast<double>(i);
    }
    nodes.back() = stop;
    return nodes;
}

// 逐点解析函数取样（sine 家族，供 1D/向量值/3D 共用）。
std::vector<double> sample(const std::vector<double>& nodes, double (*function)(double)) {
    std::vector<double> values(nodes.size(), 0.0);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        values[i] = function(nodes[i]);
    }
    return values;
}

double calc_cubic(double value) {
    return value * value * value;
}

// 两份等长向量的最大绝对差。
double largest_absolute_error(std::span<const double> left, std::span<const double> right) {
    double largest = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        largest = std::max(largest, std::abs(left[i] - right[i]));
    }
    return largest;
}

// 3D 可分离函数在 (nx, ny, nz) C-order 网格上的取值（z 最快）。
std::vector<double> sample_separable(std::span<const double> nodes_x,
                                     std::span<const double> nodes_y,
                                     std::span<const double> nodes_z) {
    std::vector<double> values(nodes_x.size() * nodes_y.size() * nodes_z.size(), 0.0);
    for (std::size_t index_x = 0; index_x < nodes_x.size(); ++index_x) {
        for (std::size_t index_y = 0; index_y < nodes_y.size(); ++index_y) {
            for (std::size_t index_z = 0; index_z < nodes_z.size(); ++index_z) {
                values[(index_x * nodes_y.size() + index_y) * nodes_z.size() + index_z] =
                    std::sin(nodes_x[index_x]) * std::cos(nodes_y[index_y]) *
                    std::exp(nodes_z[index_z]);
            }
        }
    }
    return values;
}

// 3D 张量积的**参考**实现：沿三轴逐次做 1D 样条收缩（Hermite 表路线的等价判据）。
double sequential_tensor_value(std::span<const double> nodes_x, std::span<const double> nodes_y,
                               std::span<const double> nodes_z, std::span<const double> values,
                               SplineBoundary boundary, double x_new, double y_new, double z_new) {
    const std::size_t ngrid_y = nodes_y.size();
    const std::size_t ngrid_z = nodes_z.size();
    // 沿 x 收缩：每个 (index_y, index_z) 一条线。
    std::vector<double> contracted_x(ngrid_y * ngrid_z, 0.0);
    std::vector<double> line_y(nodes_x.size(), 0.0);
    for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
        for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
            for (std::size_t index_x = 0; index_x < nodes_x.size(); ++index_x) {
                line_y[index_x] = values[(index_x * ngrid_y + index_y) * ngrid_z + index_z];
            }
            contracted_x[index_y * ngrid_z + index_z] =
                CubicSpline1D(nodes_x, line_y, boundary).evaluate(x_new);
        }
    }
    // 沿 y 收缩：每个 index_z 一条线。
    std::vector<double> contracted_y(ngrid_z, 0.0);
    std::vector<double> line_z(nodes_y.size(), 0.0);
    for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            line_z[index_y] = contracted_x[index_y * ngrid_z + index_z];
        }
        contracted_y[index_z] = CubicSpline1D(nodes_y, line_z, boundary).evaluate(y_new);
    }
    return CubicSpline1D(nodes_z, contracted_y, boundary).evaluate(z_new);
}

// 3D sin·cos·exp 在 (node_count, node_count, node_count) 网格上的离节点最大误差。
double separable_error(std::size_t node_count) {
    const std::vector<double> nodes_x = linspace(0.0, PI, node_count);
    const std::vector<double> nodes_y = linspace(0.0, 2.0 * PI, node_count);
    const std::vector<double> nodes_z = linspace(0.0, 1.0, node_count);
    const std::vector<double> values = sample_separable(nodes_x, nodes_y, nodes_z);
    const CubicSpline3D spline(nodes_x, nodes_y, nodes_z, values, SplineBoundary::NOT_A_KNOT);
    const std::vector<double> query_x = linspace(0.0, PI, 13);
    const std::vector<double> query_y = linspace(0.0, 2.0 * PI, 13);
    const std::vector<double> query_z = linspace(0.0, 1.0, 13);
    double largest = 0.0;
    for (std::size_t index_x = 0; index_x < query_x.size(); ++index_x) {
        for (std::size_t index_y = 0; index_y < query_y.size(); ++index_y) {
            for (std::size_t index_z = 0; index_z < query_z.size(); ++index_z) {
                const double expected = std::sin(query_x[index_x]) * std::cos(query_y[index_y]) *
                                        std::exp(query_z[index_z]);
                largest = std::max(
                    largest,
                    std::abs(spline.evaluate(query_x[index_x], query_y[index_y], query_z[index_z]) -
                             expected));
            }
        }
    }
    return largest;
}

} // namespace

// ---------------------------------------------------------------------------
// 1D：解析对照（1e-12）
// ---------------------------------------------------------------------------

// sin 在 [0, 2π]：sin''(0) = sin''(2π) = 0 ⇒ 自然边界条件被 sin 本身精确满足，误差纯 O(h⁴)。
// n = 4001（h ≈ 1.57e-3）时 (5/384)·h⁴ ≈ 8e-14。
TEST(CubicSpline1DTest, NaturalInterpolatesSineToMachinePrecision) {
    const std::vector<double> nodes = linspace(0.0, 2.0 * PI, 4001);
    const std::vector<double> values = sample(nodes, [](double value) { return std::sin(value); });
    const CubicSpline1D spline(nodes, values);
    const std::vector<double> queries = linspace(0.0, 2.0 * PI, 1001);
    std::vector<double> result(queries.size(), 0.0);
    spline.evaluate_batch(queries, result);
    std::vector<double> reference(queries.size(), 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        reference[i] = std::sin(queries[i]);
    }
    EXPECT_LT(largest_absolute_error(result, reference), 1e-12);
    // 节点上必须精确复现（插值契约本身）。
    for (std::size_t i = 0; i < nodes.size(); i += 97) {
        EXPECT_NEAR(spline.evaluate(nodes[i]), values[i], 1e-14);
    }
}

// exp 在 [0, 1]：exp''(0) = 1 ≠ 0 ⇒ 自然边界条件不精确满足 exp（自然样条误差在边界只有
// O(h²)），故这里用 not-a-knot（O(h⁴) 全域）。n = 1025（h ≈ 9.8e-4）时误差 ~7e-14。
TEST(CubicSpline1DTest, NotAKnotInterpolatesExponentialToMachinePrecision) {
    const std::vector<double> nodes = linspace(0.0, 1.0, 1025);
    const std::vector<double> values = sample(nodes, [](double value) { return std::exp(value); });
    const CubicSpline1D spline(nodes, values, SplineBoundary::NOT_A_KNOT);
    std::vector<double> queries(1001, 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        // 取区间内部点（含 0 与 1 的端点也验证）。
        queries[i] = 0.5 * (static_cast<double>(i) + 0.37) / 500.0;
    }
    queries.front() = 0.0;
    queries.back() = 1.0;
    std::vector<double> result(queries.size(), 0.0);
    spline.evaluate_batch(queries, result);
    std::vector<double> reference(queries.size(), 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        reference[i] = std::exp(queries[i]);
    }
    EXPECT_LT(largest_absolute_error(result, reference), 1e-12);
}

// x³ 在 [-1, 1]：not-a-knot 的样条空间含全体三次多项式（同一条三次多项式自动满足
// 「三阶导在第二/倒数第二节点连续」），故误差只剩舍入。
TEST(CubicSpline1DTest, NotAKnotReproducesCubicPolynomialExactly) {
    const std::vector<double> nodes = linspace(-1.0, 1.0, 33);
    const std::vector<double> values = sample(nodes, calc_cubic);
    const CubicSpline1D spline(nodes, values, SplineBoundary::NOT_A_KNOT);
    const std::vector<double> queries = linspace(-1.0, 1.0, 257);
    std::vector<double> result(queries.size(), 0.0);
    spline.evaluate_batch(queries, result);
    std::vector<double> reference(queries.size(), 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        reference[i] = calc_cubic(queries[i]);
    }
    EXPECT_LT(largest_absolute_error(result, reference), 1e-12);
    EXPECT_EQ(spline.boundary(), SplineBoundary::NOT_A_KNOT);
}

// 非等间距节点也必须正确（三对角系数只用间距 h_i，不假设等距）。
TEST(CubicSpline1DTest, HandlesNonUniformNodes) {
    const std::size_t node_count = 129;
    std::vector<double> nodes(node_count, 0.0);
    for (std::size_t i = 0; i < node_count; ++i) {
        const double fraction = static_cast<double>(i) / static_cast<double>(node_count - 1);
        nodes[i] = fraction * fraction; // 平方映射：[0,1] 上左密右疏
    }
    const std::vector<double> values = sample(nodes, [](double value) { return std::exp(value); });
    const CubicSpline1D spline(nodes, values, SplineBoundary::NOT_A_KNOT);
    std::vector<double> queries(101, 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = static_cast<double>(i) / 100.0;
    }
    std::vector<double> result(queries.size(), 0.0);
    spline.evaluate_batch(queries, result);
    std::vector<double> reference(queries.size(), 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        reference[i] = std::exp(queries[i]);
    }
    // 非均匀网格的局部 h 在右端 ~0.0156 ⇒ 误差 ~(5/384)·h⁴ ≈ 8e-9；量级判据即可。
    EXPECT_LT(largest_absolute_error(result, reference), 1e-7);
}

// 边界条件确实参与计算（两者的插值函数差 O(h²)，不是舍入级）。
// 用 x³ 在 9 节点网格上：not-a-knot 精确（样条空间含三次多项式），自然样条因端点二阶导被
// 强置为 0（x³ 在 ±1 处二阶导是 ∓6）而偏 O(h²)（实测 ~1e-3），两者相差同一量级。
TEST(CubicSpline1DTest, BoundaryConditionChangesTheInterpolant) {
    const std::vector<double> nodes = linspace(-1.0, 1.0, 9);
    const std::vector<double> values = sample(nodes, calc_cubic);
    const CubicSpline1D natural(nodes, values, SplineBoundary::NATURAL);
    const CubicSpline1D notaknot(nodes, values, SplineBoundary::NOT_A_KNOT);
    const double query = 0.37;
    EXPECT_NEAR(notaknot.evaluate(query), calc_cubic(query), 1e-12);
    EXPECT_GT(std::abs(natural.evaluate(query) - calc_cubic(query)), 1e-4);
    EXPECT_GT(std::abs(natural.evaluate(query) - notaknot.evaluate(query)), 1e-4);
    // 但节点值照样精确复现（这是插值契约，与边界条件无关）。
    EXPECT_NEAR(natural.evaluate(nodes[7]), values[7], 1e-14);
}

// ---------------------------------------------------------------------------
// 1D：向量值（多通道共用同一网格）
// ---------------------------------------------------------------------------

TEST(CubicSpline1DTest, VectorValuedMatchesPerChannelScalarSplines) {
    const std::vector<double> nodes = linspace(0.0, 1.0, 129);
    const std::vector<double> channel_sine =
        sample(nodes, [](double value) { return std::sin(value); });
    const std::vector<double> channel_exponential =
        sample(nodes, [](double value) { return std::exp(value); });
    const std::vector<double> channel_cosine =
        sample(nodes, [](double value) { return std::cos(2.0 * value); });
    const std::vector<std::span<const double>> channels{channel_sine, channel_exponential,
                                                        channel_cosine};
    const CubicSpline1D spline =
        CubicSpline1D::vector_valued(nodes, channels, SplineBoundary::NOT_A_KNOT);
    ASSERT_EQ(spline.channel_count(), 3u);
    ASSERT_EQ(spline.node_count(), nodes.size());

    const std::vector<double> queries = linspace(0.0, 1.0, 201);
    std::vector<std::vector<double>> outputs(3, std::vector<double>(queries.size(), 0.0));
    std::vector<std::span<double>> output_spans{outputs[0], outputs[1], outputs[2]};
    spline.evaluate_vector_batch(queries, output_spans);

    for (std::size_t channel = 0; channel < channels.size(); ++channel) {
        std::vector<double> expected(queries.size(), 0.0);
        CubicSpline1D(nodes, channels[channel], SplineBoundary::NOT_A_KNOT)
            .evaluate_batch(queries, expected);
        EXPECT_LT(largest_absolute_error(outputs[channel], expected), 1e-14);
    }
    // 通道 1 是 exp ⇒ 与解析值也在 1e-10 内（n = 129，h ≈ 0.0078 ⇒ (5/384)h⁴e ≈ 7e-11）。
    std::vector<double> reference(queries.size(), 0.0);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        reference[i] = std::exp(queries[i]);
    }
    EXPECT_LT(largest_absolute_error(outputs[1], reference), 1e-9);
}

// 多通道实例没有「单一标量值」：evaluate / evaluate_batch 须拒绝，而不是悄悄取第 0 通道。
TEST(CubicSpline1DTest, VectorValuedRejectsScalarEntryPoints) {
    const std::vector<double> nodes = linspace(0.0, 1.0, 9);
    const std::vector<std::vector<double>> raw{
        sample(nodes, [](double value) { return std::sin(value); }),
        sample(nodes, [](double value) { return std::cos(value); })};
    const std::vector<std::span<const double>> channels{raw[0], raw[1]};
    const CubicSpline1D spline = CubicSpline1D::vector_valued(nodes, channels);
    EXPECT_THROW((void)spline.evaluate(0.5), std::invalid_argument);
    std::vector<double> output(4, 0.0);
    const std::vector<double> queries{0.1, 0.2, 0.3, 0.4};
    EXPECT_THROW(spline.evaluate_batch(queries, output), std::invalid_argument);
    std::vector<std::vector<double>> outputs(2, std::vector<double>(queries.size(), 0.0));
    std::vector<std::span<double>> output_spans{outputs[0]}; // 通道数不足
    EXPECT_THROW(spline.evaluate_vector_batch(queries, output_spans), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// 1D：外推（端点一阶导线性延拓）
// ---------------------------------------------------------------------------

TEST(CubicSpline1DTest, LinearExtrapolationOutsideNodeRange) {
    const std::vector<double> nodes = linspace(0.0, 1.0, 11);
    // 线性函数：样条本身精确，线性外推也精确 ⇒ 区间外仍应精确。
    std::vector<double> values(nodes.size(), 0.0);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        values[i] = 3.0 * nodes[i] - 2.0;
    }
    const CubicSpline1D linear(nodes, values);
    EXPECT_NEAR(linear.evaluate(-0.5), 3.0 * (-0.5) - 2.0, 1e-13);
    EXPECT_NEAR(linear.evaluate(1.7), 3.0 * 1.7 - 2.0, 1e-13);

    // 非线性函数：区间外是端点一阶导的直线 ⇒
    //   ① 尾部三点共线（二阶差分为 0，1e-12）；
    //   ② 与边界值连续（x = −1e-13 处离 f(0) 只差 O(1e-13)）；
    //   ③ 尾部斜率 = 端点一阶导（sin'(0) = 1、sin'(1) = cos 1；not-a-knot 的端点导误差
    //      O(h⁴) ~ 1e-8，故 1e-6 判据足够紧也足够稳）。
    const std::vector<double> sine_nodes = linspace(0.0, 1.0, 65);
    const std::vector<double> sine_values =
        sample(sine_nodes, [](double value) { return std::sin(value); });
    const CubicSpline1D sine_spline(sine_nodes, sine_values, SplineBoundary::NOT_A_KNOT);
    const double below_outer = sine_spline.evaluate(-0.4);
    const double below_inner = sine_spline.evaluate(-0.2);
    const double below_near = sine_spline.evaluate(-0.05);
    const double slope_below_outer = (below_inner - below_outer) / 0.2;
    const double slope_inner = (below_near - below_inner) / 0.15;
    EXPECT_NEAR(slope_below_outer, slope_inner, 1e-12);
    EXPECT_NEAR(sine_spline.evaluate(-1e-13), sine_spline.evaluate(0.0), 1e-11);
    EXPECT_NEAR(slope_below_outer, 1.0, 1e-6);
    EXPECT_NEAR((sine_spline.evaluate(1.2) - sine_spline.evaluate(1.0)) / 0.2, std::cos(1.0), 1e-6);
}

// ---------------------------------------------------------------------------
// 1D：输入校验（边界处抛异常，不静默产出垃圾）
// ---------------------------------------------------------------------------

TEST(CubicSpline1DTest, RejectsInvalidInput) {
    const std::vector<double> nodes{0.0, 1.0, 2.0, 3.0};
    const std::vector<double> values{0.0, 1.0, 2.0, 3.0};
    // 节点非严格递增。
    const std::vector<double> unordered{0.0, 2.0, 1.0, 3.0};
    EXPECT_THROW(CubicSpline1D(unordered, values), std::invalid_argument);
    // 重复节点（不是严格递增）。
    const std::vector<double> repeated{0.0, 1.0, 1.0, 3.0};
    EXPECT_THROW(CubicSpline1D(repeated, values), std::invalid_argument);
    // 长度不符。
    const std::vector<double> short_values{0.0, 1.0, 2.0};
    EXPECT_THROW(CubicSpline1D(nodes, short_values), std::invalid_argument);
    // 节点数不足：NATURAL 要 ≥ 2、NOT_A_KNOT 要 ≥ 4。
    const std::vector<double> one_node{0.0};
    EXPECT_THROW(CubicSpline1D(one_node, std::vector<double>{1.0}), std::invalid_argument);
    const std::vector<double> three_nodes{0.0, 1.0, 2.0};
    const std::vector<double> three_values{0.0, 1.0, 2.0};
    EXPECT_NO_THROW(CubicSpline1D(three_nodes, three_values, SplineBoundary::NATURAL));
    EXPECT_THROW(CubicSpline1D(three_nodes, three_values, SplineBoundary::NOT_A_KNOT),
                 std::invalid_argument);
    // 只有 2 节点：NATURAL 退化为直线（二阶导恒 0）。
    const std::vector<double> two_nodes{0.0, 1.0};
    const std::vector<double> two_values{1.0, 3.0};
    const CubicSpline1D line(two_nodes, two_values);
    EXPECT_NEAR(line.evaluate(0.25), 1.5, 1e-14);
    // 批量输出长度不符。
    std::vector<double> short_output(2, 0.0);
    const std::vector<double> queries{0.1, 0.2, 0.3};
    EXPECT_THROW(line.evaluate_batch(queries, short_output), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// 3D 张量积
// ---------------------------------------------------------------------------

TEST(CubicSpline3DTest, ReproducesNodeValuesForBothBoundaryConditions) {
    const std::vector<double> nodes_x = linspace(0.0, PI, 9);
    const std::vector<double> nodes_y = linspace(0.0, 2.0 * PI, 11);
    const std::vector<double> nodes_z = linspace(0.0, 1.0, 7);
    const std::vector<double> values = sample_separable(nodes_x, nodes_y, nodes_z);
    for (const SplineBoundary boundary : {SplineBoundary::NATURAL, SplineBoundary::NOT_A_KNOT}) {
        const CubicSpline3D spline(nodes_x, nodes_y, nodes_z, values, boundary);
        EXPECT_EQ(spline.ngrid_x(), nodes_x.size());
        EXPECT_EQ(spline.ngrid_y(), nodes_y.size());
        EXPECT_EQ(spline.ngrid_z(), nodes_z.size());
        for (std::size_t index_x = 0; index_x < nodes_x.size(); ++index_x) {
            for (std::size_t index_y = 0; index_y < nodes_y.size(); ++index_y) {
                for (std::size_t index_z = 0; index_z < nodes_z.size(); ++index_z) {
                    const std::size_t offset =
                        (index_x * nodes_y.size() + index_y) * nodes_z.size() + index_z;
                    EXPECT_NEAR(
                        spline.evaluate(nodes_x[index_x], nodes_y[index_y], nodes_z[index_z]),
                        values[offset], 1e-12);
                }
            }
        }
    }
}

// 每轴三次多项式的可分离函数：not-a-knot 张量积空间含全体「三轴各自三次」的函数 ⇒ 精确。
TEST(CubicSpline3DTest, ReproducesSeparableCubicExactly) {
    const std::vector<double> nodes_x = linspace(-1.0, 1.0, 7);
    const std::vector<double> nodes_y = linspace(-2.0, 2.0, 9);
    const std::vector<double> nodes_z = linspace(0.0, 1.5, 5);
    const auto factor_x = [](double value) { return value * value * value - 2.0 * value + 1.0; };
    const auto factor_y = [](double value) { return value * value * value + value - 2.0; };
    const auto factor_z = [](double value) { return value * value * value - value + 0.5; };
    std::vector<double> values(nodes_x.size() * nodes_y.size() * nodes_z.size(), 0.0);
    for (std::size_t index_x = 0; index_x < nodes_x.size(); ++index_x) {
        for (std::size_t index_y = 0; index_y < nodes_y.size(); ++index_y) {
            for (std::size_t index_z = 0; index_z < nodes_z.size(); ++index_z) {
                values[(index_x * nodes_y.size() + index_y) * nodes_z.size() + index_z] =
                    factor_x(nodes_x[index_x]) * factor_y(nodes_y[index_y]) *
                    factor_z(nodes_z[index_z]);
            }
        }
    }
    const CubicSpline3D spline(nodes_x, nodes_y, nodes_z, values, SplineBoundary::NOT_A_KNOT);
    const std::vector<double> query_x = linspace(-1.0, 1.0, 11);
    const std::vector<double> query_y = linspace(-2.0, 2.0, 11);
    const std::vector<double> query_z = linspace(0.0, 1.5, 11);
    for (std::size_t index_x = 0; index_x < query_x.size(); ++index_x) {
        for (std::size_t index_y = 0; index_y < query_y.size(); ++index_y) {
            for (std::size_t index_z = 0; index_z < query_z.size(); ++index_z) {
                const double expected = factor_x(query_x[index_x]) * factor_y(query_y[index_y]) *
                                        factor_z(query_z[index_z]);
                EXPECT_NEAR(spline.evaluate(query_x[index_x], query_y[index_y], query_z[index_z]),
                            expected, 1e-12);
            }
        }
    }
}

// 张量积的等价判据：与「沿三轴逐次 1D 样条收缩」逐点一致（Hermite 表路线只是同一条函数
// 的 O(1) 求值形式）。
TEST(CubicSpline3DTest, MatchesSequentialTensorContraction) {
    const std::vector<double> nodes_x = linspace(0.0, 1.0, 6);
    const std::vector<double> nodes_y = linspace(0.0, 2.0, 7);
    const std::vector<double> nodes_z = linspace(0.0, 0.5, 5);
    const std::vector<double> values = sample_separable(nodes_x, nodes_y, nodes_z);
    for (const SplineBoundary boundary : {SplineBoundary::NATURAL, SplineBoundary::NOT_A_KNOT}) {
        const CubicSpline3D spline(nodes_x, nodes_y, nodes_z, values, boundary);
        const std::vector<double> query_x{0.0, 0.13, 0.5, 0.87, 1.0};
        const std::vector<double> query_y{0.0, 0.31, 1.0, 1.77, 2.0};
        const std::vector<double> query_z{0.0, 0.07, 0.25, 0.41, 0.5};
        for (std::size_t point = 0; point < query_x.size(); ++point) {
            const double expected =
                sequential_tensor_value(nodes_x, nodes_y, nodes_z, values, boundary, query_x[point],
                                        query_y[point], query_z[point]);
            EXPECT_NEAR(spline.evaluate(query_x[point], query_y[point], query_z[point]), expected,
                        1e-12);
        }
    }
}

// 平滑函数的离节点误差按 h⁴ 收敛（每轴节点数翻倍 ⇒ 误差降到 1/16 量级）。
TEST(CubicSpline3DTest, SmoothFunctionErrorConvergesAtFourthOrder) {
    const double sparse_error = separable_error(9);
    const double medium_error = separable_error(17);
    const double dense_error = separable_error(33);
    const double sparse_ratio = sparse_error / medium_error;
    const double medium_ratio = medium_error / dense_error;
    // h 每档减半 ⇒ 误差比 16（三次样条的 O(h⁴)；留出边界与舍入余量取 12）。
    EXPECT_GT(sparse_ratio, 12.0);
    EXPECT_GT(medium_ratio, 12.0);
    // 33³ 档的绝对误差量级（h ≈ 0.098 ⇒ (5/384)·h⁴ ≈ 1.2e-6）：量级断言防漏乘/漏项。
    EXPECT_LT(dense_error, 1e-5);
    EXPECT_GT(dense_error, 1e-9);
}

// 3D 外推：逐轴线性延拓（线性函数在区间外仍精确；非线性函数尾部沿该轴为直线）。
TEST(CubicSpline3DTest, LinearExtrapolationPerAxis) {
    const std::vector<double> nodes_x = linspace(0.0, 1.0, 6);
    const std::vector<double> nodes_y = linspace(0.0, 1.0, 6);
    const std::vector<double> nodes_z = linspace(0.0, 1.0, 6);
    std::vector<double> values(nodes_x.size() * nodes_y.size() * nodes_z.size(), 0.0);
    for (std::size_t index_x = 0; index_x < nodes_x.size(); ++index_x) {
        for (std::size_t index_y = 0; index_y < nodes_y.size(); ++index_y) {
            for (std::size_t index_z = 0; index_z < nodes_z.size(); ++index_z) {
                values[(index_x * nodes_y.size() + index_y) * nodes_z.size() + index_z] =
                    2.0 * nodes_x[index_x] - 3.0 * nodes_y[index_y] + 0.5 * nodes_z[index_z] + 1.0;
            }
        }
    }
    const CubicSpline3D linear(nodes_x, nodes_y, nodes_z, values, SplineBoundary::NOT_A_KNOT);
    EXPECT_NEAR(linear.evaluate(-0.5, 1.5, -1.0), 2.0 * (-0.5) - 3.0 * 1.5 + 0.5 * (-1.0) + 1.0,
                1e-12);
    EXPECT_NEAR(linear.evaluate(1.5, -0.25, 1.25), 2.0 * 1.5 - 3.0 * (-0.25) + 0.5 * 1.25 + 1.0,
                1e-12);

    // 非线性函数：z 轴越界后沿 z 是直线（与边界值 + 斜率线性相关），另两轴不变。
    const std::vector<double> smooth = sample_separable(nodes_x, nodes_y, nodes_z);
    const CubicSpline3D spline(nodes_x, nodes_y, nodes_z, smooth, SplineBoundary::NOT_A_KNOT);
    const double at_bound = spline.evaluate(0.4, 0.6, 1.0);
    const double at_step = spline.evaluate(0.4, 0.6, 1.1);
    const double at_outer = spline.evaluate(0.4, 0.6, 1.4);
    const double slope = (at_step - at_bound) / 0.1;
    EXPECT_NEAR(at_outer, at_bound + 0.4 * slope, 1e-12);
}

TEST(CubicSpline3DTest, RejectsInvalidInput) {
    const std::vector<double> nodes_x = linspace(0.0, 1.0, 5);
    const std::vector<double> nodes_y = linspace(0.0, 1.0, 6);
    const std::vector<double> nodes_z = linspace(0.0, 1.0, 4);
    const std::vector<double> values(nodes_x.size() * nodes_y.size() * nodes_z.size(), 1.0);
    // 长度不符（少一个）。
    const std::vector<double> short_values(values.size() - 1, 1.0);
    EXPECT_THROW(CubicSpline3D(nodes_x, nodes_y, nodes_z, short_values), std::invalid_argument);
    // 节点非严格递增。
    const std::vector<double> unordered_y{0.0, 0.5, 0.4, 0.8, 0.9, 1.0};
    EXPECT_THROW(CubicSpline3D(nodes_x, unordered_y, nodes_z, values), std::invalid_argument);
    // NOT_A_KNOT 要求每轴 ≥ 4：z 轴 3 节点。
    const std::vector<double> nodes_short = linspace(0.0, 1.0, 3);
    const std::vector<double> fit_values(nodes_x.size() * nodes_y.size() * nodes_short.size(), 1.0);
    EXPECT_NO_THROW(CubicSpline3D(nodes_x, nodes_y, nodes_short, fit_values));
    EXPECT_THROW(
        CubicSpline3D(nodes_x, nodes_y, nodes_short, fit_values, SplineBoundary::NOT_A_KNOT),
        std::invalid_argument);
    // 批量求值：三个自变量与输出须同长。
    const CubicSpline3D spline(nodes_x, nodes_y, nodes_z, values);
    std::vector<double> query_x{0.1, 0.2};
    std::vector<double> query_y{0.1, 0.2};
    std::vector<double> query_z{0.1};
    std::vector<double> output(2, 0.0);
    EXPECT_THROW(spline.evaluate_batch(query_x, query_y, query_z, output), std::invalid_argument);
    query_z = {0.1, 0.3};
    EXPECT_NO_THROW(spline.evaluate_batch(query_x, query_y, query_z, output));
}

// ---------------------------------------------------------------------------
// 性能（任务卡「验收标准 3」）：1D 批量 1000 点 < 1 ms；3D 批量 1000 点 < 5 ms
// 取 5 次中的最小耗时（抗调度抖动；余量 1D ~50×、3D ~25×，见自测报告）。
// ---------------------------------------------------------------------------

TEST(CubicSplinePerformanceTest, BatchEvaluationWithinBudget) {
    // 1D：1025 节点，1000 个求值点。
    const std::vector<double> nodes = linspace(0.0, 1.0, 1025);
    const std::vector<double> values = sample(nodes, [](double value) { return std::sin(value); });
    const CubicSpline1D spline(nodes, values, SplineBoundary::NOT_A_KNOT);
    const std::vector<double> queries = linspace(0.0, 1.0, 1000);
    std::vector<double> output(queries.size(), 0.0);
    // 预热（首次调用落页/热身分支）。
    spline.evaluate_batch(queries, output);
    double milliseconds = 1e9;
    for (int repeat = 0; repeat < 5; ++repeat) {
        const auto begin = std::chrono::steady_clock::now();
        spline.evaluate_batch(queries, output);
        const auto finish = std::chrono::steady_clock::now();
        milliseconds = std::min(milliseconds,
                                std::chrono::duration<double, std::milli>(finish - begin).count());
    }
    EXPECT_LT(milliseconds, 1.0);

    // 3D：17×19×13 网格（4199 节点），1000 个求值点。
    const std::vector<double> nodes_x = linspace(0.0, PI, 17);
    const std::vector<double> nodes_y = linspace(0.0, 2.0 * PI, 19);
    const std::vector<double> nodes_z = linspace(0.0, 1.0, 13);
    const std::vector<double> table = sample_separable(nodes_x, nodes_y, nodes_z);
    const CubicSpline3D volume_spline(nodes_x, nodes_y, nodes_z, table, SplineBoundary::NOT_A_KNOT);
    const std::vector<double> query_x = linspace(0.0, PI, 1000);
    const std::vector<double> query_y = linspace(0.0, 2.0 * PI, 1000);
    const std::vector<double> query_z = linspace(0.0, 1.0, 1000);
    std::vector<double> volume_output(1000, 0.0);
    volume_spline.evaluate_batch(query_x, query_y, query_z, volume_output);
    double milliseconds_volume = 1e9;
    for (int repeat = 0; repeat < 5; ++repeat) {
        const auto begin = std::chrono::steady_clock::now();
        volume_spline.evaluate_batch(query_x, query_y, query_z, volume_output);
        const auto finish = std::chrono::steady_clock::now();
        milliseconds_volume = std::min(
            milliseconds_volume, std::chrono::duration<double, std::milli>(finish - begin).count());
    }
    EXPECT_LT(milliseconds_volume, 5.0);
}

TEST(CubicSpline3DTest, ReusedGridFactorMatchesDefaultConstructorBitwise) {
    // ψ 无关因子复用（dgttrf 一次 + 每线 dgttrs）与默认构造（同参因子）逐位相同。
    const std::vector<double> nodes_x = linspace(0.0, PI, 9);
    const std::vector<double> nodes_y = linspace(0.0, 2.0 * PI, 13);
    const std::vector<double> nodes_z = linspace(0.0, 1.0, 7);
    const std::vector<double> values = sample_separable(nodes_x, nodes_y, nodes_z);
    for (const SplineBoundary boundary : {SplineBoundary::NATURAL, SplineBoundary::NOT_A_KNOT}) {
        const SplineGridFactor factor(nodes_x, nodes_y, nodes_z, boundary);
        EXPECT_EQ(factor.ngrid_x(), nodes_x.size());
        EXPECT_EQ(factor.ngrid_y(), nodes_y.size());
        EXPECT_EQ(factor.ngrid_z(), nodes_z.size());
        EXPECT_EQ(factor.boundary(), boundary);
        const CubicSpline3D direct(nodes_x, nodes_y, nodes_z, values, boundary);
        const CubicSpline3D reused(factor, values);
        const CubicSpline3D second(factor, values);
        for (std::size_t index = 0; index < CubicSpline3D::HERMITE_TABLE_COUNT; ++index) {
            const std::span<const double> expected = direct.hermite_table(index);
            const std::span<const double> actual = reused.hermite_table(index);
            const std::span<const double> again = second.hermite_table(index);
            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t entry = 0; entry < expected.size(); ++entry) {
                EXPECT_EQ(actual[entry], expected[entry]);
                EXPECT_EQ(again[entry], expected[entry]);
            }
        }
        const std::vector<double> queries = linspace(0.0, 1.0, 17);
        for (const double query : queries) {
            EXPECT_EQ(reused.evaluate(query, query, query), direct.evaluate(query, query, query));
        }
    }
    const SplineGridFactor factor(nodes_x, nodes_y, nodes_z, SplineBoundary::NOT_A_KNOT);
    std::vector<double> short_values(values.size() - 1U, 0.0);
    EXPECT_THROW(CubicSpline3D(factor, short_values), std::invalid_argument);
    const std::vector<double> unordered = {0.0, 2.0, 1.0, 3.0};
    EXPECT_THROW(SplineGridFactor(unordered, nodes_y, nodes_z), std::invalid_argument);
}
