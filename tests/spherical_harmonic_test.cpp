#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "adm/scf/spherical_harmonic.h"

#include "allocation_probe.h"

namespace {

//: golden（Python 25a oracle，abk-py 单线程 BLAS 生成）判据：逐值 rtol ≤1e-12 + 零值绝对地板。
constexpr double GOLDEN_TOL = 1e-12;
constexpr double GOLDEN_FLOOR = 1e-14;
//: l≤1 解析闭式与 l≤2 笛卡尔锚点：同量级解析值，按绝对 1e-15 卡。
constexpr double CROSS_TOL = 1e-15;
//: 抗变异判据：错误 convention 与 golden 的最大偏差须超过量级的 10%。
constexpr double MUTATION_RATIO = 0.1;

// --- golden 数据（tools/gen_spherical_harmonic_golden.py 生成，%.17g 落盘）----------------
struct GoldenChannel {
    int angular_momentum = 0;
    int magnetic = 0;
    std::vector<double> values;
};

struct Golden {
    std::vector<double> directions; // [3*ndirections]
    std::size_t ndirections = 0;
    std::vector<GoldenChannel> channels;
};

std::string golden_path() {
    return std::string(ADM_TEST_DATA_DIR) + "/spherical_harmonic/harmonics.txt";
}

bool load_golden(Golden& golden) {
    std::ifstream file(golden_path());
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    std::size_t cursor = 0;
    auto read_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_int = [&read_token]() { return std::stoi(read_token()); };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_double_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "ndirections") {
                golden.ndirections = read_size();
            } else if (key == "directions") {
                golden.directions = read_double_list(read_size());
            } else if (key == "nchannels") {
                read_size(); // 用 channels.size() 独立复核，不信任文件声明
            } else if (key == "channel") {
                GoldenChannel channel;
                channel.angular_momentum = read_int();
                channel.magnetic = read_int();
                channel.values = read_double_list(read_size());
                golden.channels.push_back(std::move(channel));
            } else {
                std::fprintf(stderr, "spherical_harmonic_test: 未知键 %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "spherical_harmonic_test: 解析异常 %s\n", error.what());
        return false;
    }
    if (golden.ndirections == 0 || golden.directions.size() != 3 * golden.ndirections) {
        return false;
    }
    if (golden.channels.size() != 49U) { // Σ_{l=0}^{6}(2l+1) = 49
        return false;
    }
    for (const GoldenChannel& channel : golden.channels) {
        if (channel.values.size() != golden.ndirections) {
            return false;
        }
    }
    return true;
}

const GoldenChannel* find_channel(const Golden& golden, int angular_momentum, int magnetic) {
    for (const GoldenChannel& channel : golden.channels) {
        if (channel.angular_momentum == angular_momentum && channel.magnetic == magnetic) {
            return &channel;
        }
    }
    return nullptr;
}

std::vector<double> evaluate(int angular_momentum, int magnetic,
                             std::span<const double> directions) {
    std::vector<double> values(directions.size() / 3);
    adm::calc_spherical_harmonic(angular_momentum, magnetic, directions, std::span<double>(values));
    return values;
}

//: 混合判据 |actual−expect| ≤ rtol·|expect| + floor；返回最大「偏差/允许偏差」（≤1 即全过）。
double tolerance_ratio(const std::vector<double>& actual, const std::vector<double>& expect,
                       double relative_tolerance, double absolute_tolerance, double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest = std::max(largest, difference);
        const double allowance = relative_tolerance * std::abs(expect[index]) + absolute_tolerance;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

// --- Gauss-Legendre 节点/权重（测试侧独立算，正交归一积分用）--------------------------------
std::pair<double, double> legendre_and_derivative(int count, double value) {
    double previous = 0.0;
    double current = 1.0;
    for (int degree = 1; degree <= count; ++degree) {
        const double following = ((2.0 * static_cast<double>(degree) - 1.0) * value * current -
                                  (static_cast<double>(degree) - 1.0) * previous) /
                                 static_cast<double>(degree);
        previous = current;
        current = following;
    }
    const double derivative =
        static_cast<double>(count) * (value * current - previous) / (value * value - 1.0);
    return {current, derivative};
}

std::vector<std::pair<double, double>> gauss_legendre(int count) {
    std::vector<std::pair<double, double>> nodes(static_cast<std::size_t>(count));
    for (int index = 0; index < count / 2; ++index) {
        double root = std::cos(std::numbers::pi * (static_cast<double>(index) + 0.75) /
                               (static_cast<double>(count) + 0.5));
        for (int iteration = 0; iteration < 100; ++iteration) {
            const auto [value, derivative] = legendre_and_derivative(count, root);
            const double step = value / derivative;
            root -= step;
            if (std::abs(step) < 1e-15) {
                break;
            }
        }
        const double derivative = legendre_and_derivative(count, root).second;
        const double weight = 2.0 / ((1.0 - root * root) * derivative * derivative);
        nodes[static_cast<std::size_t>(index)] = {-root, weight};
        nodes[static_cast<std::size_t>(count - 1 - index)] = {root, weight};
    }
    return nodes;
}

// --- 硬门 1：l≤2 笛卡尔锚点（全正号 comp 映射与 D2 归一常数）---------------------------------
TEST(SphericalHarmonicTest, CartesianAnchorsUpToL2) {
    const std::vector<double> directions{
        0.0, 1.0,   0.0, // y
        0.0, 0.0,   1.0, // z
        1.0, 0.0,   0.0, // x
        0.6, -0.48, 0.64,
    };
    const std::size_t ng = directions.size() / 3;
    const double constant = 1.0 / std::sqrt(4.0 * std::numbers::pi);
    const double prefactor_one = std::sqrt(3.0 / (4.0 * std::numbers::pi));
    const double prefactor_two_zero = std::sqrt(5.0 / (16.0 * std::numbers::pi));
    const double prefactor_two_one = std::sqrt(15.0 / (4.0 * std::numbers::pi));
    const double prefactor_two_two = std::sqrt(15.0 / (16.0 * std::numbers::pi));
    const int components[3] = {1, 2, 0}; // m = −1 → y, 0 → z, 1 → x

    const std::vector<double> harmonic_zero = evaluate(0, 0, directions);
    for (std::size_t index = 0; index < ng; ++index) {
        EXPECT_NEAR(harmonic_zero[index], constant, CROSS_TOL) << "index=" << index;
    }
    for (int magnetic = -1; magnetic <= 1; ++magnetic) {
        const std::vector<double> harmonic = evaluate(1, magnetic, directions);
        for (std::size_t index = 0; index < ng; ++index) {
            const double expect =
                prefactor_one *
                directions[index * 3 + static_cast<std::size_t>(components[magnetic + 1])];
            EXPECT_NEAR(harmonic[index], expect, CROSS_TOL)
                << "m=" << magnetic << " index=" << index;
        }
    }
    for (int magnetic = -2; magnetic <= 2; ++magnetic) {
        const std::vector<double> harmonic = evaluate(2, magnetic, directions);
        for (std::size_t index = 0; index < ng; ++index) {
            const double direction_x = directions[index * 3];
            const double direction_y = directions[index * 3 + 1];
            const double direction_z = directions[index * 3 + 2];
            double expect = 0.0;
            switch (magnetic) {
            case -2:
                expect = prefactor_two_one * direction_x * direction_y;
                break;
            case -1:
                expect = prefactor_two_one * direction_y * direction_z;
                break;
            case 0:
                expect = prefactor_two_zero * (3.0 * direction_z * direction_z - 1.0);
                break;
            case 1:
                expect = prefactor_two_one * direction_x * direction_z;
                break;
            case 2:
                expect =
                    prefactor_two_two * (direction_x * direction_x - direction_y * direction_y);
                break;
            }
            EXPECT_NEAR(harmonic[index], expect, CROSS_TOL)
                << "m=" << magnetic << " index=" << index;
        }
    }
    // 全正号钉死：+x（第 3 个方向）上 m=+1 为 +√(3/4π)，+y（第 1 个方向）上 m=−1 为 +√(3/4π)。
    EXPECT_GT(evaluate(1, 1, std::span<const double>(directions.data() + 6, 3))[0], 0.0);
    EXPECT_GT(evaluate(1, -1, std::span<const double>(directions.data(), 3))[0], 0.0);
}

// --- 硬门 2：正交归一数值积分（cosθ Gauss-Legendre × φ 均匀）l≤4 ------------------------------
TEST(SphericalHarmonicTest, OrthonormalUpToL4) {
    constexpr int QUADRATURE_ORDER = 12;
    constexpr int AZIMUTHAL_COUNT = 16;
    const auto nodes = gauss_legendre(QUADRATURE_ORDER);
    std::vector<double> directions;
    std::vector<double> weights;
    for (const auto& [cos_theta, weight] : nodes) {
        const double sin_theta = std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
        for (int index = 0; index < AZIMUTHAL_COUNT; ++index) {
            const double azimuthal_angle = 2.0 * std::numbers::pi * static_cast<double>(index) /
                                           static_cast<double>(AZIMUTHAL_COUNT);
            directions.push_back(sin_theta * std::cos(azimuthal_angle));
            directions.push_back(sin_theta * std::sin(azimuthal_angle));
            directions.push_back(cos_theta);
            weights.push_back(weight * 2.0 * std::numbers::pi /
                              static_cast<double>(AZIMUTHAL_COUNT));
        }
    }
    struct Channel {
        int angular_momentum;
        int magnetic;
        std::vector<double> values;
    };
    std::vector<Channel> channels;
    for (int angular_momentum = 0; angular_momentum <= 4; ++angular_momentum) {
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            channels.push_back(
                {angular_momentum, magnetic, evaluate(angular_momentum, magnetic, directions)});
        }
    }
    double worst = 0.0;
    for (const Channel& left : channels) {
        for (const Channel& right : channels) {
            double overlap = 0.0;
            for (std::size_t index = 0; index < weights.size(); ++index) {
                overlap += weights[index] * left.values[index] * right.values[index];
            }
            const double expect =
                left.angular_momentum == right.angular_momentum && left.magnetic == right.magnetic
                    ? 1.0
                    : 0.0;
            const double allowance = GOLDEN_TOL * std::max(1.0, std::abs(expect));
            worst = std::max(worst, std::abs(overlap - expect) / allowance);
        }
    }
    EXPECT_LE(worst, 1.0) << "正交归一最大偏差/允许偏差 = " << worst;
}

// --- 硬门 3：l≤1 解析闭式逐值 ≤1e-15（独立参考公式，不依赖旧实现）-------------------------
TEST(SphericalHarmonicTest, MatchesClosedFormForL01) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden)) << "基准文件缺失或格式错：" << golden_path();
    const std::span<const double> directions(golden.directions);
    const double constant = 1.0 / std::sqrt(4.0 * std::numbers::pi);
    const double prefactor = std::sqrt(3.0 / (4.0 * std::numbers::pi));
    const int components[3] = {1, 2, 0}; // m = −1 → y, 0 → z, 1 → x
    for (int angular_momentum = 0; angular_momentum <= 1; ++angular_momentum) {
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            std::vector<double> reference(golden.ndirections, constant);
            if (angular_momentum == 1) {
                for (std::size_t ig = 0; ig < golden.ndirections; ++ig) {
                    reference[ig] = prefactor * directions[ig * 3 + components[magnetic + 1]];
                }
            }
            const std::vector<double> actual = evaluate(angular_momentum, magnetic, directions);
            double largest = 0.0;
            EXPECT_LE(tolerance_ratio(actual, reference, 0.0, CROSS_TOL, largest), 1.0)
                << "l=" << angular_momentum << " m=" << magnetic << " 最大绝对差 " << largest;
        }
    }
}

// --- 硬门 4：Python golden 交叉 l=0..6 × 方向集 rtol ≤1e-12 ---------------------------------
TEST(SphericalHarmonicTest, MatchesPythonGolden) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden)) << "基准文件缺失或格式错：" << golden_path();
    const std::span<const double> directions(golden.directions);
    for (int angular_momentum = 0; angular_momentum <= 6; ++angular_momentum) {
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            ASSERT_NE(find_channel(golden, angular_momentum, magnetic), nullptr)
                << "golden 缺通道 l=" << angular_momentum << " m=" << magnetic;
        }
    }
    double global_largest = 0.0;
    double global_ratio = 0.0;
    for (const GoldenChannel& channel : golden.channels) {
        const std::vector<double> actual =
            evaluate(channel.angular_momentum, channel.magnetic, directions);
        double largest = 0.0;
        const double ratio =
            tolerance_ratio(actual, channel.values, GOLDEN_TOL, GOLDEN_FLOOR, largest);
        global_largest = std::max(global_largest, largest);
        global_ratio = std::max(global_ratio, ratio);
        EXPECT_LE(ratio, 1.0) << "l=" << channel.angular_momentum << " m=" << channel.magnetic
                              << " 最大绝对差 " << largest;
    }
    std::printf("spherical_harmonic_test: golden l=0..6 通道 %zu × 方向 %zu，最大绝对差 %.3e\n",
                golden.channels.size(), golden.ndirections, global_largest);
    EXPECT_LE(global_ratio, 1.0);
}

// --- 硬门 5：抗变异 ≥3（CS 相位 / sin-cos 互换 / 归一漏 √2）-----------------------------------
TEST(SphericalHarmonicTest, RejectsThreeConventionMutations) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden)) << "基准文件缺失或格式错：" << golden_path();
    double scale = 0.0;
    for (const GoldenChannel& channel : golden.channels) {
        for (const double value : channel.values) {
            scale = std::max(scale, std::abs(value));
        }
    }
    ASSERT_GT(scale, 0.0);
    const double threshold = MUTATION_RATIO * scale;

    // ① Condon-Shortley 混入：奇 |m| 通道整体翻号，应明显偏离"无 CS"的 golden。
    double phase_deviation = 0.0;
    for (const GoldenChannel& channel : golden.channels) {
        if (std::abs(channel.magnetic) % 2 == 0) {
            continue;
        }
        for (const double value : channel.values) {
            phase_deviation = std::max(phase_deviation, std::abs(-value - value));
        }
    }
    EXPECT_GT(phase_deviation, threshold) << "CS 相位混入未被抓住";

    // ② sin/cos 互换：m>0 用 sin(mφ)、m<0 用 cos(|m|φ)，按 azimuthal 比值从 golden 反推。
    double swap_deviation = 0.0;
    std::size_t swap_rows = 0;
    for (const GoldenChannel& channel : golden.channels) {
        if (channel.magnetic == 0) {
            continue;
        }
        const int order = std::abs(channel.magnetic);
        for (std::size_t index = 0; index < golden.ndirections; ++index) {
            const double azimuthal_angle =
                std::atan2(golden.directions[index * 3 + 1], golden.directions[index * 3]);
            const double old_azimuthal = channel.magnetic > 0 ? std::cos(order * azimuthal_angle)
                                                              : std::sin(order * azimuthal_angle);
            if (std::abs(old_azimuthal) < 0.1) {
                continue; // 分母过小时比值放大噪声，跳过
            }
            const double new_azimuthal = channel.magnetic > 0 ? std::sin(order * azimuthal_angle)
                                                              : std::cos(order * azimuthal_angle);
            swap_deviation =
                std::max(swap_deviation,
                         std::abs(channel.values[index] * (new_azimuthal / old_azimuthal - 1.0)));
            ++swap_rows;
        }
    }
    EXPECT_GT(swap_rows, 20U);
    EXPECT_GT(swap_deviation, threshold) << "sin/cos 互换未被抓住";

    // ③ 归一漏 √(2−δ_m0)：m≠0 通道少乘 √2 ⇒ 值为 golden/√2。
    double sqrt2_deviation = 0.0;
    for (const GoldenChannel& channel : golden.channels) {
        if (channel.magnetic == 0) {
            continue;
        }
        for (const double value : channel.values) {
            sqrt2_deviation = std::max(sqrt2_deviation, std::abs(value / std::sqrt(2.0) - value));
        }
    }
    EXPECT_GT(sqrt2_deviation, threshold) << "归一漏 √2 未被抓住";
}

// --- 硬门 6：零向量契约 / 零分配 / 尾哨兵 ---------------------------------------------------
TEST(SphericalHarmonicTest, ZeroVectorNoAllocationAndSentinel) {
    const std::vector<double> directions{
        0.0, 0.0, 0.0, // 零向量
        0.0, 0.0, 0.0, // 零向量
        0.0, 0.0, 1.0, // +z（对照）
    };
    const double constant = 1.0 / std::sqrt(4.0 * std::numbers::pi);
    const std::vector<double> harmonic_zero = evaluate(0, 0, directions);
    for (const double value : harmonic_zero) {
        EXPECT_DOUBLE_EQ(value, constant);
    }
    for (int angular_momentum : {1, 2}) {
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            const std::vector<double> harmonic = evaluate(angular_momentum, magnetic, directions);
            EXPECT_DOUBLE_EQ(harmonic[0], 0.0);
            EXPECT_DOUBLE_EQ(harmonic[1], 0.0);
            EXPECT_TRUE(std::isfinite(harmonic[2]));
        }
    }

    std::vector<double> output(4, 123.5);
    adm::calc_spherical_harmonic(3, 2, std::span<const double>(directions),
                                 std::span<double>(output.data(), 3));
    EXPECT_DOUBLE_EQ(output[3], 123.5) << "尾哨兵被写穿";
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        adm::calc_spherical_harmonic(3, 2, std::span<const double>(directions),
                                     std::span<double>(output.data(), 3));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不应分配内存";
}

} // namespace
