#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <gtest/gtest.h>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_quadrature.h"

// wave-21/W1（ADR-0060 D2/D3/D10/D11）：格点无关批量加权内积 ⟨f|g⟩ = Σ conj(f)·g·w。
// 合成点+权重（整数坐标 + 小整数权重 + 小高斯整数场）：所有乘积/和都在 double 中**精确**，
// 故"逐位"判据不依赖求和序/编译优化差异，也不依赖 rank 数（MPI 归约里每盒只有一个 rank
// 贡献非零，其余 rank 贡献 +0）。MPI 构建下本二进制被 ctest 以 1（serial）/2/4 rank 重跑，
// 同一份用例在每个 rank 上都必须通过（所有集体调用在各 rank 同序执行）。
namespace {

using Complex = std::complex<double>;

//: 探针数据集常数（tests/python/test_box_quadrature_mpi.py 按同式独立重算 numpy 参考）。
constexpr std::size_t PROBE_BOX_COUNT = 7;

struct SyntheticBox {
    std::vector<double> points;
    std::vector<double> weights;
    std::vector<Complex> f_values;
    std::vector<Complex> g_values;
};

struct RealBox {
    std::vector<double> points;
    std::vector<double> weights;
    std::vector<double> f_values;
    std::vector<double> g_values;
};

// 确定性合成盒（整数数据）：npt 点，坐标由点序号循环取小整数；权重/场值均为小整数。
SyntheticBox make_probe_box(std::size_t box_index) {
    const std::size_t npt = 5U + box_index;
    SyntheticBox box;
    box.points.resize(3U * npt);
    box.weights.resize(npt);
    box.f_values.resize(npt);
    box.g_values.resize(npt);
    for (std::size_t point_index = 0; point_index < npt; ++point_index) {
        const int coord_x = static_cast<int>(point_index % 5U) - 2;
        const int coord_y = static_cast<int>(point_index % 3U) - 1;
        const int coord_z = static_cast<int>(point_index % 7U) - 3;
        box.points[3U * point_index] = static_cast<double>(coord_x);
        box.points[3U * point_index + 1U] = static_cast<double>(coord_y);
        box.points[3U * point_index + 2U] = static_cast<double>(coord_z);
        box.weights[point_index] = static_cast<double>((box_index + 1U) * (point_index + 1U));
        box.f_values[point_index] =
            Complex(static_cast<double>(coord_x), static_cast<double>(coord_y));
        box.g_values[point_index] =
            Complex(static_cast<double>(coord_y) + 1.0, static_cast<double>(coord_z));
    }
    return box;
}

std::vector<SyntheticBox> probe_boxes() {
    std::vector<SyntheticBox> boxes;
    for (std::size_t box_index = 0; box_index < PROBE_BOX_COUNT; ++box_index) {
        boxes.push_back(make_probe_box(box_index));
    }
    return boxes;
}

adm::BoxQuadratureView<Complex> complex_view(const SyntheticBox& box) {
    return adm::BoxQuadratureView<Complex>{box.points, box.weights, box.f_values, box.g_values};
}

RealBox real_of(const SyntheticBox& box) {
    RealBox result;
    result.points = box.points;
    result.weights = box.weights;
    result.f_values.resize(box.f_values.size());
    result.g_values.resize(box.g_values.size());
    for (std::size_t point_index = 0; point_index < box.f_values.size(); ++point_index) {
        result.f_values[point_index] = box.f_values[point_index].real();
        result.g_values[point_index] = box.g_values[point_index].real();
    }
    return result;
}

adm::BoxQuadratureView<double> real_view(const RealBox& box) {
    return adm::BoxQuadratureView<double>{box.points, box.weights, box.f_values, box.g_values};
}

// 向量 → 显式 span（模板参数由显式 span 推导；vector 不能隐式参与模板推导）。
template <typename Scalar>
std::span<const adm::BoxQuadratureView<Scalar>>
box_span(const std::vector<adm::BoxQuadratureView<Scalar>>& views) {
    return std::span<const adm::BoxQuadratureView<Scalar>>(views);
}

template <typename Scalar>
std::span<Scalar> result_span(std::vector<Scalar>& results) {
    return std::span<Scalar>(results);
}

// 独立参考：整数算术（int64）逐点求和后再转 double（与核的浮点求和序无关，精确）。
Complex exact_complex_sum(const SyntheticBox& box) {
    std::int64_t real_sum = 0;
    std::int64_t imaginary_sum = 0;
    for (std::size_t point_index = 0; point_index < box.weights.size(); ++point_index) {
        const std::int64_t f_real = static_cast<std::int64_t>(box.f_values[point_index].real());
        const std::int64_t f_imaginary =
            static_cast<std::int64_t>(box.f_values[point_index].imag());
        const std::int64_t g_real = static_cast<std::int64_t>(box.g_values[point_index].real());
        const std::int64_t g_imaginary =
            static_cast<std::int64_t>(box.g_values[point_index].imag());
        const std::int64_t weight = static_cast<std::int64_t>(box.weights[point_index]);
        // conj(f)·g = (f_real·g_real + f_imaginary·g_imaginary) + i(f_real·g_imaginary −
        // f_imaginary·g_real)
        real_sum += (f_real * g_real + f_imaginary * g_imaginary) * weight;
        imaginary_sum += (f_real * g_imaginary - f_imaginary * g_real) * weight;
    }
    return Complex(static_cast<double>(real_sum), static_cast<double>(imaginary_sum));
}

double exact_real_sum(const RealBox& box) {
    std::int64_t total = 0;
    for (std::size_t point_index = 0; point_index < box.weights.size(); ++point_index) {
        total += static_cast<std::int64_t>(box.f_values[point_index]) *
                 static_cast<std::int64_t>(box.g_values[point_index]) *
                 static_cast<std::int64_t>(box.weights[point_index]);
    }
    return static_cast<double>(total);
}

bool bitwise_equal(double left, double right) {
    return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
}

std::string format_value(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string(buffer);
}

} // namespace

TEST(BoxQuadratureTest, ConstantFieldEqualsWeightSum) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const SyntheticBox box = make_probe_box(1);
    const std::vector<Complex> ones(box.weights.size(), Complex(1.0, 0.0));
    const adm::BoxQuadratureView<Complex> view{box.points, box.weights, ones, ones};
    std::vector<Complex> results(1, Complex(-7.0, -7.0));
    adm::integrate_boxes(quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&view, 1),
                         result_span(results));
    double weight_sum = 0.0;
    for (const double weight : box.weights) {
        weight_sum += weight;
    }
    EXPECT_EQ(results[0], Complex(weight_sum, 0.0));
}

TEST(BoxQuadratureTest, LinearAndQuadraticFieldsExact) {
    // 整数坐标 (x,y,z)、小整数权重：线性场 x+2y−z 与二次场 x²+y²+z² 的加权和都是小整数 ⇒ 精确。
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::size_t npt = 9U;
    std::vector<double> points(3U * npt);
    std::vector<double> weights(npt);
    std::vector<double> linear_field(npt);
    std::vector<double> quadratic_field(npt);
    std::int64_t expected_linear = 0;
    std::int64_t expected_quadratic = 0;
    for (std::size_t point_index = 0; point_index < npt; ++point_index) {
        const std::int64_t coord_x = static_cast<std::int64_t>(point_index % 4U) - 1;
        const std::int64_t coord_y = static_cast<std::int64_t>(point_index % 3U) - 1;
        const std::int64_t coord_z = static_cast<std::int64_t>(point_index % 2U);
        points[3U * point_index] = static_cast<double>(coord_x);
        points[3U * point_index + 1U] = static_cast<double>(coord_y);
        points[3U * point_index + 2U] = static_cast<double>(coord_z);
        const std::int64_t weight = static_cast<std::int64_t>(point_index) + 1;
        weights[point_index] = static_cast<double>(weight);
        const std::int64_t linear = coord_x + 2 * coord_y - coord_z;
        const std::int64_t quadratic = coord_x * coord_x + coord_y * coord_y + coord_z * coord_z;
        linear_field[point_index] = static_cast<double>(linear);
        quadratic_field[point_index] = static_cast<double>(quadratic);
        expected_linear += linear * weight;
        expected_quadratic += quadratic * weight;
    }
    const std::vector<double> ones(npt, 1.0);
    std::vector<double> results(2, -1.0);
    const adm::BoxQuadratureView<double> linear_view{points, weights, ones, linear_field};
    const adm::BoxQuadratureView<double> quadratic_view{points, weights, ones, quadratic_field};
    const std::vector<adm::BoxQuadratureView<double>> views{linear_view, quadratic_view};
    adm::integrate_boxes(quadrature, box_span(views), result_span(results));
    EXPECT_EQ(results[0], static_cast<double>(expected_linear));
    EXPECT_EQ(results[1], static_cast<double>(expected_quadratic));
}

TEST(BoxQuadratureTest, ConjugateFirstArgumentHandComputed) {
    // 手算小例（w={2,3}, f={1+2i, 3−i}, g={2−i, 1+2i}）：
    //   point0: conj(1+2i)·(2−i)·2 = (1−2i)(2−i)·2 = (−5i)·2 = −10i
    //   point1: conj(3−i)·(1+2i)·3 = (3+i)(1+2i)·3 = (1+7i)·3 = 3+21i
    //   合计 = 3+11i；交换 f/g ⇒ ⟨g|f⟩ = conj(⟨f|g⟩) = 3−11i。
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<double> points = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const std::vector<double> weights = {2.0, 3.0};
    const std::vector<Complex> f_values = {Complex(1.0, 2.0), Complex(3.0, -1.0)};
    const std::vector<Complex> g_values = {Complex(2.0, -1.0), Complex(1.0, 2.0)};
    std::vector<Complex> results(1, Complex{});
    const adm::BoxQuadratureView<Complex> view{points, weights, f_values, g_values};
    adm::integrate_boxes(quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&view, 1),
                         result_span(results));
    EXPECT_EQ(results[0], Complex(3.0, 11.0));
    const adm::BoxQuadratureView<Complex> swapped{points, weights, g_values, f_values};
    adm::integrate_boxes(quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&swapped, 1),
                         result_span(results));
    EXPECT_EQ(results[0], Complex(3.0, -11.0));

    // 纯虚 bra 侧：⟨i|1⟩ = conj(i)·1·1 = −i（不共轭会得 +i）。
    const std::vector<double> unit_points = {0.0, 0.0, 0.0};
    const std::vector<double> unit_weights = {1.0};
    const std::vector<Complex> pure_i = {Complex(0.0, 1.0)};
    const std::vector<Complex> pure_one = {Complex(1.0, 0.0)};
    const adm::BoxQuadratureView<Complex> imaginary_view{unit_points, unit_weights, pure_i,
                                                         pure_one};
    adm::integrate_boxes(quadrature,
                         std::span<const adm::BoxQuadratureView<Complex>>(&imaginary_view, 1),
                         result_span(results));
    EXPECT_EQ(results[0], Complex(0.0, -1.0));
}

TEST(BoxQuadratureTest, RealScalarPathHasNoComplexImaginaryPart) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<double> points = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0};
    const std::vector<double> weights = {0.5, 1.5};
    const std::vector<double> f_values = {2.0, -1.0};
    const std::vector<double> g_values = {3.0, 4.0};
    const adm::BoxQuadratureView<double> view{points, weights, f_values, g_values};
    std::vector<double> results(1, 0.0);
    adm::integrate_boxes(quadrature, std::span<const adm::BoxQuadratureView<double>>(&view, 1),
                         result_span(results));
    // 2·3·0.5 + (−1)·4·1.5 = 3 − 6 = −3（实标量无共轭分支）。
    EXPECT_DOUBLE_EQ(results[0], -3.0);
}

TEST(BoxQuadratureTest, DistributiveAndLinear) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<double> points = {0.1, -0.2, 0.3, 0.4, 0.5, -0.6, -0.7, 0.8, 0.9};
    const std::vector<double> weights = {0.25, 0.5, 0.75};
    const std::vector<Complex> f_one = {Complex(0.3, 0.4), Complex(-0.2, 0.5), Complex(0.7, -0.1)};
    const std::vector<Complex> f_two = {Complex(-0.5, 0.2), Complex(0.1, -0.3), Complex(0.2, 0.6)};
    const std::vector<Complex> g_values = {Complex(0.8, -0.2), Complex(0.6, 0.4),
                                           Complex(-0.3, 0.9)};
    std::vector<Complex> f_sum(f_one.size());
    for (std::size_t point_index = 0; point_index < f_sum.size(); ++point_index) {
        f_sum[point_index] = f_one[point_index] + f_two[point_index];
    }
    const adm::BoxQuadratureView<Complex> view_sum{points, weights, f_sum, g_values};
    const adm::BoxQuadratureView<Complex> view_one{points, weights, f_one, g_values};
    const adm::BoxQuadratureView<Complex> view_two{points, weights, f_two, g_values};
    const std::vector<adm::BoxQuadratureView<Complex>> views{view_sum, view_one, view_two};
    std::vector<Complex> results(views.size(), Complex{});
    adm::integrate_boxes(quadrature, box_span(views), result_span(results));
    // 分配律：⟨f1+f2|g⟩ = ⟨f1|g⟩ + ⟨f2|g⟩（浮点容差）。
    EXPECT_NEAR(std::abs(results[0] - (results[1] + results[2])), 0.0, 1e-13);
}

TEST(BoxQuadratureTest, BatchMatchesPerBoxBitwise) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    std::vector<SyntheticBox> data;
    data.push_back(make_probe_box(0));
    data.back().points.clear();
    data.back().weights.clear();
    data.back().f_values.clear();
    data.back().g_values.clear(); // 空盒（0 点）→ 贡献 0
    data.push_back(make_probe_box(1));
    data.push_back(make_probe_box(2));
    data.push_back(make_probe_box(4));
    std::vector<adm::BoxQuadratureView<Complex>> views;
    for (const SyntheticBox& box : data) {
        views.push_back(complex_view(box));
    }
    std::vector<Complex> batch_results(data.size(), Complex(-1.0, -1.0));
    adm::integrate_boxes(quadrature, box_span(views), result_span(batch_results));
    for (std::size_t box_index = 0; box_index < data.size(); ++box_index) {
        const adm::BoxQuadratureView<Complex> single_view = complex_view(data[box_index]);
        std::vector<Complex> single_result(1, Complex(-1.0, -1.0));
        adm::integrate_boxes(quadrature,
                             std::span<const adm::BoxQuadratureView<Complex>>(&single_view, 1),
                             result_span(single_result));
        EXPECT_TRUE(bitwise_equal(batch_results[box_index].real(), single_result[0].real()));
        EXPECT_TRUE(bitwise_equal(batch_results[box_index].imag(), single_result[0].imag()));
        const Complex expected = exact_complex_sum(data[box_index]);
        EXPECT_TRUE(bitwise_equal(batch_results[box_index].real(), expected.real()));
        EXPECT_TRUE(bitwise_equal(batch_results[box_index].imag(), expected.imag()));
    }
}

TEST(BoxQuadratureTest, EmptyBatchLeavesNothingToWrite) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<adm::BoxQuadratureView<Complex>> views;
    std::vector<Complex> results;
    EXPECT_NO_THROW(adm::integrate_boxes(quadrature, box_span(views), result_span(results)));
    const std::vector<adm::BoxQuadratureView<double>> real_views;
    std::vector<double> real_results;
    EXPECT_NO_THROW(
        adm::integrate_boxes(quadrature, box_span(real_views), result_span(real_results)));
}

TEST(BoxQuadratureTest, RejectsShapeMismatches) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const SyntheticBox box = make_probe_box(0);
    const adm::BoxQuadratureView<Complex> view = complex_view(box);

    // results 长 != 盒数。
    std::vector<Complex> wrong_results;
    EXPECT_THROW(adm::integrate_boxes(quadrature,
                                      std::span<const adm::BoxQuadratureView<Complex>>(&view, 1),
                                      result_span(wrong_results)),
                 std::invalid_argument);

    // f_values 长 != weights 长。
    std::vector<Complex> short_f(box.f_values.size() - 1U, Complex(1.0, 0.0));
    const adm::BoxQuadratureView<Complex> short_f_view{box.points, box.weights, short_f,
                                                       box.g_values};
    std::vector<Complex> results(1, Complex{});
    EXPECT_THROW(adm::integrate_boxes(
                     quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&short_f_view, 1),
                     result_span(results)),
                 std::invalid_argument);

    // g_values 长 != weights 长。
    std::vector<Complex> short_g(box.g_values.size() - 1U, Complex(1.0, 0.0));
    const adm::BoxQuadratureView<Complex> short_g_view{box.points, box.weights, box.f_values,
                                                       short_g};
    EXPECT_THROW(adm::integrate_boxes(
                     quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&short_g_view, 1),
                     result_span(results)),
                 std::invalid_argument);

    // points 长不是 3 倍点数（每点 2 个分量）。
    std::vector<double> wrong_points(2U * box.weights.size(), 0.0);
    const adm::BoxQuadratureView<Complex> wrong_points_view{wrong_points, box.weights, box.f_values,
                                                            box.g_values};
    EXPECT_THROW(adm::integrate_boxes(
                     quadrature,
                     std::span<const adm::BoxQuadratureView<Complex>>(&wrong_points_view, 1),
                     result_span(results)),
                 std::invalid_argument);
}

TEST(BoxQuadratureTest, CollectiveGuardRejectsRankCountMismatch) {
    const adm::CommunicationDomain cd;
    if (cd.size() == 1) {
        GTEST_SKIP() << "rank 间盒数不一致只在多 rank 下存在（mpirun -n 2/4）";
    }
    const adm::BoxQuadrature quadrature(cd);
    const std::size_t box_count = static_cast<std::size_t>(cd.rank()) + 1U;
    std::vector<SyntheticBox> data;
    for (std::size_t box_index = 0; box_index < box_count; ++box_index) {
        data.push_back(make_probe_box(box_index));
    }
    std::vector<adm::BoxQuadratureView<Complex>> views;
    for (const SyntheticBox& box : data) {
        views.push_back(complex_view(box));
    }
    std::vector<Complex> results(data.size(), Complex{});
    // 集体守卫：所有 rank 无条件参与，盒数不一致 ⇒ 全 rank 一致 invalid_argument（不挂死）。
    EXPECT_THROW(adm::integrate_boxes(quadrature, box_span(views), result_span(results)),
                 std::invalid_argument);
}

TEST(BoxQuadratureTest, CollectiveGuardRejectsPeerLocalError) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const SyntheticBox box = make_probe_box(0);
    std::vector<Complex> results(1, Complex{});
    // rank 0 局部非法（f_values 短一），其余 rank 合法：仍须全 rank 一致 invalid_argument。
    if (cd.rank() == 0) {
        const std::vector<Complex> bad_f(box.f_values.size() - 1U, Complex(1.0, 0.0));
        const adm::BoxQuadratureView<Complex> bad_view{box.points, box.weights, bad_f,
                                                       box.g_values};
        EXPECT_THROW(adm::integrate_boxes(
                         quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&bad_view, 1),
                         result_span(results)),
                     std::invalid_argument);
    } else {
        const adm::BoxQuadratureView<Complex> valid_view = complex_view(box);
        EXPECT_THROW(
            adm::integrate_boxes(quadrature,
                                 std::span<const adm::BoxQuadratureView<Complex>>(&valid_view, 1),
                                 result_span(results)),
            std::invalid_argument);
    }
}

TEST(BoxQuadratureTest, MpiComplexResultsMatchSerialReference) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<SyntheticBox> data = probe_boxes();
    std::vector<adm::BoxQuadratureView<Complex>> views;
    for (const SyntheticBox& box : data) {
        views.push_back(complex_view(box));
    }
    std::vector<Complex> results(data.size(), Complex(-1.0, -1.0));
    adm::integrate_boxes(quadrature, box_span(views), result_span(results));
    for (std::size_t box_index = 0; box_index < data.size(); ++box_index) {
        const Complex expected = exact_complex_sum(data[box_index]);
        EXPECT_TRUE(bitwise_equal(results[box_index].real(), expected.real()));
        EXPECT_TRUE(bitwise_equal(results[box_index].imag(), expected.imag()));
    }
}

TEST(BoxQuadratureTest, MpiRealResultsMatchSerialReference) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<SyntheticBox> data = probe_boxes();
    std::vector<RealBox> real_data;
    std::vector<adm::BoxQuadratureView<double>> views;
    real_data.reserve(data.size());
    views.reserve(data.size());
    for (const SyntheticBox& box : data) {
        real_data.push_back(real_of(box));
        views.push_back(real_view(real_data.back()));
    }
    std::vector<double> results(data.size(), -1.0);
    adm::integrate_boxes(quadrature, box_span(views), result_span(results));
    for (std::size_t box_index = 0; box_index < data.size(); ++box_index) {
        const double expected = exact_real_sum(real_data[box_index]);
        EXPECT_TRUE(bitwise_equal(results[box_index], expected));
    }
}

TEST(BoxQuadratureTest, FewerBoxesThanRanksStillVisibleEverywhere) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<SyntheticBox> full = probe_boxes();
    std::vector<std::size_t> counts;
    counts.push_back(1U);
    if (cd.size() > 1) {
        counts.push_back(static_cast<std::size_t>(cd.size()) - 1U);
        if (counts[0] == counts[1]) {
            counts.pop_back();
        }
    }
    for (const std::size_t box_count : counts) {
        std::vector<adm::BoxQuadratureView<Complex>> views;
        for (std::size_t box_index = 0; box_index < box_count; ++box_index) {
            views.push_back(complex_view(full[box_index]));
        }
        std::vector<Complex> results(box_count, Complex(-1.0, -1.0));
        adm::integrate_boxes(quadrature, box_span(views), result_span(results));
        for (std::size_t box_index = 0; box_index < box_count; ++box_index) {
            const Complex expected = exact_complex_sum(full[box_index]);
            EXPECT_TRUE(bitwise_equal(results[box_index].real(), expected.real()));
            EXPECT_TRUE(bitwise_equal(results[box_index].imag(), expected.imag()));
        }
    }
}

TEST(BoxQuadratureTest, MultiRowBatchMatchesPerRowCallsBitwise) {
    // wave-22/B4：批量行档（f (rows, npt) 行主序）逐位等于逐行单行调用；含不同行数与空盒。
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    std::vector<SyntheticBox> data;
    data.push_back(make_probe_box(1));
    data.push_back(make_probe_box(2));
    SyntheticBox empty_box;
    data.push_back(empty_box);
    const std::vector<std::size_t> row_counts = {2U, 3U, 1U};
    std::vector<SyntheticBox> multi = data;
    for (std::size_t box_index = 0; box_index < data.size(); ++box_index) {
        const std::size_t npt = data[box_index].weights.size();
        multi[box_index].f_values.resize(row_counts[box_index] * npt);
        for (std::size_t row = 0; row < row_counts[box_index]; ++row) {
            for (std::size_t point = 0; point < npt; ++point) {
                const Complex base = data[box_index].f_values[point];
                multi[box_index].f_values[row * npt + point] =
                    Complex(base.real() + static_cast<double>(row),
                            base.imag() - static_cast<double>(row));
            }
        }
    }
    std::vector<adm::BoxQuadratureView<Complex>> views;
    for (const SyntheticBox& box : multi) {
        views.push_back(complex_view(box));
    }
    std::size_t total_rows = 0U;
    for (const std::size_t rows : row_counts) {
        total_rows += rows;
    }
    std::vector<Complex> results(total_rows, Complex(-1.0, -1.0));
    adm::integrate_boxes(quadrature, box_span(views), result_span(results));
    std::size_t offset = 0U;
    for (std::size_t box_index = 0; box_index < multi.size(); ++box_index) {
        const std::size_t npt = multi[box_index].weights.size();
        for (std::size_t row = 0; row < row_counts[box_index]; ++row) {
            SyntheticBox row_box = multi[box_index];
            row_box.f_values.assign(multi[box_index].f_values.begin() + row * npt,
                                    multi[box_index].f_values.begin() + (row + 1U) * npt);
            const Complex expected = exact_complex_sum(row_box);
            EXPECT_TRUE(bitwise_equal(results[offset + row].real(), expected.real()));
            EXPECT_TRUE(bitwise_equal(results[offset + row].imag(), expected.imag()));
        }
        offset += row_counts[box_index];
    }
}

TEST(BoxQuadratureTest, MultiRowRejectsShapeMismatches) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const SyntheticBox base = make_probe_box(1);
    const std::size_t npt = base.weights.size();
    std::vector<Complex> two_rows(2U * npt, Complex(1.0, 0.0));
    const adm::BoxQuadratureView<Complex> view{base.points, base.weights, two_rows, base.g_values};
    // 合法基线：results 长 = Σ rows = 2。
    std::vector<Complex> results(2U, Complex{});
    EXPECT_NO_THROW(adm::integrate_boxes(
        quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&view, 1),
        result_span(results)));
    // results 长 != 行数。
    std::vector<Complex> one_result(1U, Complex{});
    EXPECT_THROW(adm::integrate_boxes(quadrature,
                                      std::span<const adm::BoxQuadratureView<Complex>>(&view, 1),
                                      result_span(one_result)),
                 std::invalid_argument);
    // f_values 长不是 npt 的整数倍。
    std::vector<Complex> ragged(2U * npt - 1U, Complex(1.0, 0.0));
    const adm::BoxQuadratureView<Complex> ragged_view{base.points, base.weights, ragged,
                                                      base.g_values};
    EXPECT_THROW(adm::integrate_boxes(
                     quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&ragged_view, 1),
                     result_span(results)),
                 std::invalid_argument);
    // f_values 为空但点数非 0（行数 0 不接受）。
    const std::vector<Complex> empty_f;
    const adm::BoxQuadratureView<Complex> empty_view{base.points, base.weights, empty_f,
                                                     base.g_values};
    EXPECT_THROW(adm::integrate_boxes(
                     quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&empty_view, 1),
                     result_span(results)),
                 std::invalid_argument);
    // 0 点盒 + 非空 f_values：显式拒绝。
    const std::vector<double> empty_points;
    const std::vector<double> empty_weights;
    const std::vector<Complex> empty_g;
    const std::vector<Complex> stray_f(1U, Complex(1.0, 0.0));
    const adm::BoxQuadratureView<Complex> stray_view{empty_points, empty_weights, stray_f, empty_g};
    std::vector<Complex> empty_results(1U, Complex{});
    EXPECT_THROW(adm::integrate_boxes(
                     quadrature, std::span<const adm::BoxQuadratureView<Complex>>(&stray_view, 1),
                     result_span(empty_results)),
                 std::invalid_argument);
}

// 探针：每 rank 打印一行（%.17g 精确往返），供 tests/python/test_box_quadrature_mpi.py 解析并与
// numpy 独立参考逐位对拍（证明 mpirun -n 1/2/4 与串行逐值一致）。
TEST(BoxQuadratureTest, MpiProbePrintsRankResults) {
    const adm::CommunicationDomain cd;
    const adm::BoxQuadrature quadrature(cd);
    const std::vector<SyntheticBox> data = probe_boxes();
    std::vector<adm::BoxQuadratureView<Complex>> views;
    for (const SyntheticBox& box : data) {
        views.push_back(complex_view(box));
    }
    std::vector<Complex> results(data.size(), Complex(-1.0, -1.0));
    adm::integrate_boxes(quadrature, box_span(views), result_span(results));
    for (std::size_t box_index = 0; box_index < data.size(); ++box_index) {
        const Complex expected = exact_complex_sum(data[box_index]);
        EXPECT_TRUE(bitwise_equal(results[box_index].real(), expected.real()));
        EXPECT_TRUE(bitwise_equal(results[box_index].imag(), expected.imag()));
    }
    std::string line = "BOXQ_PROBE rank=" + std::to_string(cd.rank()) +
                       " nbox=" + std::to_string(data.size()) + " result=";
    for (const Complex value : results) {
        line += format_value(value.real());
        line += ' ';
        line += format_value(value.imag());
        line += ' ';
    }
    line += '\n';
    std::fwrite(line.data(), 1U, line.size(), stdout);
    std::fflush(stdout);
}
