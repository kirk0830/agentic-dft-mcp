#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <new>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "abk/core/buffer.h"
#include "abk/parallel/communication_domain.h"
#include "abk/scf/bessel.h"

namespace {

//: 对 Python golden / 解析闭式 / std::sph_bessel 的相对判据（求和序与 numpy/BLAS 不同，非逐位）。
constexpr double GOLDEN_TOL = 1e-12;
//: 逐点 j_l 的绝对地板（零点附近只按绝对精度判；j_l 是 O(1) 量级）。
constexpr double POINT_FLOOR = 1e-14;
//: std::sph_bessel 交叉的绝对地板（实现在 x ≈ l 的不稳定区边界自身误差可达 ~2e-14）。
constexpr double STD_FLOOR = 1e-13;
//: 变换（离散求和）的绝对地板：nmesh 个 O(1) 项相消后的绝对舍入量。
constexpr double TRANSFORM_FLOOR = 1e-12;
//: 零点自洽判据：括号法把零点夹到机器精度后，j_l 的残差应是舍入级。
constexpr double ZERO_TOL = 1e-14;

// --- 热路径零分配的旁证（ADR-0019：逐 q 标量累加，O(1) 额外内存）--------------------------
// 替换全局 operator new/delete 只做计数（分配本身仍走 malloc/free），在探针窗口内统计
// 内核调用期间的分配次数：逐 q O(1) 累加 → 0 次；若物化 (npt, nmesh) 稠密表 → 至少 1 次。
std::atomic<std::size_t> allocation_count{0};
std::atomic<bool> tracking_enabled{false};

} // namespace

void* operator new(std::size_t size) {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        allocation_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* memory = std::malloc(size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

namespace {

class AllocationProbe {
public:
    AllocationProbe() {
        allocation_count.store(0, std::memory_order_relaxed);
        tracking_enabled.store(true, std::memory_order_relaxed);
    }
    ~AllocationProbe() {
        tracking_enabled.store(false, std::memory_order_relaxed);
    }
    AllocationProbe(const AllocationProbe&) = delete;
    AllocationProbe& operator=(const AllocationProbe&) = delete;

    std::size_t count() const {
        return allocation_count.load(std::memory_order_relaxed);
    }
};

// --- golden 数据（tools/gen_bessel_golden.py 生成，%.17g 落盘）-------------------------------
struct PointsGolden {
    std::vector<double> arguments;
    std::vector<double> values_zero; // l = 0
    std::vector<double> values_one;  // l = 1
};

struct TransformGolden {
    std::size_t nmesh = 0;
    std::vector<double> grid_radius;
    std::vector<double> integrand;
    std::size_t npt = 0;
    std::vector<double> g_norm;
    std::vector<double> transform_zero; // l = 0
    std::vector<double> transform_one;  // l = 1
};

std::string golden_path(const std::string& name, int nrank) {
    return std::string(ABK_TEST_DATA_DIR) + "/bessel/" + name + "_p" + std::to_string(nrank) +
           ".txt";
}

std::vector<std::string> read_tokens(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        return {};
    }
    return std::vector<std::string>{std::istream_iterator<std::string>(file),
                                    std::istream_iterator<std::string>()};
}

bool load_points_golden(const std::string& path, PointsGolden& golden) {
    const std::vector<std::string> tokens = read_tokens(path);
    if (tokens.empty()) {
        return false;
    }
    std::size_t cursor = 0;
    auto read_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "reference") {
                read_token();
            } else if (key == "npoint") {
                const std::size_t npoint = read_size();
                if (read_token() != "arguments") {
                    return false;
                }
                golden.arguments = read_list(npoint);
            } else if (key == "angle") {
                const std::size_t angular_momentum = read_size();
                if (read_token() != "bessel") {
                    return false;
                }
                if (angular_momentum == 0) {
                    golden.values_zero = read_list(golden.arguments.size());
                } else if (angular_momentum == 1) {
                    golden.values_one = read_list(golden.arguments.size());
                } else {
                    return false;
                }
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.arguments.size() == golden.values_zero.size() &&
           golden.arguments.size() == golden.values_one.size();
}

bool load_transform_golden(const std::string& path, TransformGolden& golden) {
    const std::vector<std::string> tokens = read_tokens(path);
    if (tokens.empty()) {
        return false;
    }
    std::size_t cursor = 0;
    auto read_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "reference" || key == "case") {
                read_token();
            } else if (key == "nmesh") {
                golden.nmesh = read_size();
                // 基准文件里的键名沿用 Python 侧的 mesh_radius（数据格式，不参与标识符命名规范）。
                if (read_token() != "mesh_radius") {
                    return false;
                }
                golden.grid_radius = read_list(golden.nmesh);
                if (read_token() != "integrand") {
                    return false;
                }
                golden.integrand = read_list(golden.nmesh);
            } else if (key == "npt") {
                golden.npt = read_size();
                if (read_token() != "g_norm") {
                    return false;
                }
                golden.g_norm = read_list(golden.npt);
            } else if (key == "angle") {
                const std::size_t angular_momentum = read_size();
                if (read_token() != "transform") {
                    return false;
                }
                if (angular_momentum == 0) {
                    golden.transform_zero = read_list(golden.npt);
                } else if (angular_momentum == 1) {
                    golden.transform_one = read_list(golden.npt);
                } else {
                    return false;
                }
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.transform_zero.size() == golden.npt && golden.transform_one.size() == golden.npt;
}

// 混合判据：逐元素要求 |actual − expect| ≤ relative_tolerance·|expect| + absolute_tolerance，
// 返回「实际偏差 / 允许偏差」的最大值（≤ 1 即全过）。absolute_tolerance 是绝对值地板：
// j_l 与 f(q) 都是 O(1) 量级，零点附近只能按绝对精度判。
double tolerance_ratio(std::span<const double> actual, std::span<const double> expect,
                       double relative_tolerance, double absolute_tolerance,
                       double& largest_absolute) {
    largest_absolute = 0.0;
    if (actual.size() != expect.size()) {
        largest_absolute = std::numeric_limits<double>::infinity();
        return largest_absolute;
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest_absolute = std::max(largest_absolute, difference);
        const double allowance = relative_tolerance * std::abs(expect[index]) + absolute_tolerance;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

// 测试侧独立参考：只用向上递推算 j_l（不复用被测的分支判据），用于与幂级数支交叉验证。
double recurrence_reference(int angular_momentum, double argument) {
    const double j_zero = std::sin(argument) / argument;
    if (angular_momentum == 0) {
        return j_zero;
    }
    double previous = j_zero;
    double current = (j_zero - std::cos(argument)) / argument;
    for (int order = 2; order <= angular_momentum; ++order) {
        const double next =
            (2.0 * static_cast<double>(order) - 1.0) / argument * current - previous;
        previous = current;
        current = next;
    }
    return current;
}

// 括号法求根：要求 calc_spherical_bessel(l, left_edge) 与 (l, right_edge) 异号；
// 二分到相邻浮点数相撞（无需 scipy/外部零点表），返回零点。
double bisect_zero(int angular_momentum, double left_edge, double right_edge) {
    double lower = left_edge;
    double upper = right_edge;
    double value_lower = abk::calc_spherical_bessel(angular_momentum, lower);
    for (int iteration = 0; iteration < 200; ++iteration) {
        const double middle = 0.5 * (lower + upper);
        if (middle == lower || middle == upper) {
            break;
        }
        const double value = abk::calc_spherical_bessel(angular_momentum, middle);
        if (value == 0.0) {
            return middle;
        }
        if ((value < 0.0) == (value_lower < 0.0)) {
            lower = middle;
            value_lower = value;
        } else {
            upper = middle;
        }
    }
    return 0.5 * (lower + upper);
}

std::vector<double> spherical_bessel_values(int angular_momentum, std::span<const double> points) {
    std::vector<double> values(points.size());
    for (std::size_t index = 0; index < points.size(); ++index) {
        values[index] = abk::calc_spherical_bessel(angular_momentum, points[index]);
    }
    return values;
}

// 被测内核的一次调用（输出由调用方预分配，ADR-0019）。
std::vector<double> transform_of(std::span<const double> integrand,
                                 std::span<const double> grid_radius, int angular_momentum,
                                 std::span<const double> g_norm) {
    std::vector<double> transform(g_norm.size());
    abk::calc_radial_bessel_transform(integrand, grid_radius, angular_momentum, g_norm,
                                      std::span<double>(transform));
    return transform;
}

// --- 硬门 1：l = 0 / 1 对 Python golden（x=0 / 近零 / 一般 / 大）----------------------------
TEST(BesselTest, SphericalBesselMatchesPython) {
    const abk::CommunicationDomain cd;
    PointsGolden golden;
    const std::string path = golden_path("points", cd.size());
    ASSERT_TRUE(load_points_golden(path, golden)) << "基准文件缺失或格式错：" << path;

    // l = 0：Python 用 np.sinc(x/π)，无相消，逐点 1e-12 相对判据。
    {
        const std::vector<double> actual = spherical_bessel_values(
            0, std::span<const double>(golden.arguments.data(), golden.arguments.size()));
        double largest = 0.0;
        const double ratio = tolerance_ratio(actual, std::span<const double>(golden.values_zero),
                                             GOLDEN_TOL, POINT_FLOOR, largest);
        EXPECT_LE(ratio, 1.0) << "l=0 最大绝对差 " << largest;
    }

    // l = 1：Python 参考写的是 sin(x)/x² − cos(x)/x，|x| ≥ 1e-8 时两个 ~1/x 的项相减，
    // 参考自身的绝对误差约 ε/x（Catastrophic cancellation，非本实现的误差）。故绝对地板取
    // GOLDEN_TOL_L1/x；小 x 段的真值精度另由级数（近零 j₁ ≈ x/3）与 std::sph_bessel 交叉兜底。
    for (std::size_t index = 0; index < golden.arguments.size(); ++index) {
        const double argument = golden.arguments[index];
        const double expect = golden.values_one[index];
        const double actual = abk::calc_spherical_bessel(1, argument);
        const double allowance =
            GOLDEN_TOL * std::abs(expect) + (argument > 0.0 ? 1e-15 / argument : POINT_FLOOR);
        EXPECT_LE(std::abs(actual - expect), allowance)
            << "l=1 x=" << argument << " actual=" << actual << " expect=" << expect;
    }
}

// --- 硬门 2：l = 2 / 3 对解析闭式（j₂/j₃ 无 Python 参考）------------------------------------
TEST(BesselTest, AnalyticClosureForOrderTwoAndThree) {
    // x 从 1 起（小 x 时闭式本身有 15/x⁴ 量级的相消误差），并避开 j₂/j₃ 零点
    // （5.76 / 6.38 / 9.10 / 9.76 …），让参考值可信。
    const std::vector<double> points{1.0,  1.9,  3.1,  4.2,  7.4,  8.3,
                                     11.0, 14.5, 20.0, 26.7, 33.0, 47.5};
    for (double argument : points) {
        const double cosine_of_argument = std::cos(argument);
        const double j_two =
            (3.0 / (argument * argument * argument) - 1.0 / argument) * std::sin(argument) -
            3.0 * cosine_of_argument / (argument * argument);
        const double j_three =
            (15.0 / (argument * argument * argument * argument) - 6.0 / (argument * argument)) *
                std::sin(argument) -
            (15.0 / (argument * argument * argument) - 1.0 / argument) * cosine_of_argument;
        const double actual_two = abk::calc_spherical_bessel(2, argument);
        const double actual_three = abk::calc_spherical_bessel(3, argument);
        EXPECT_NEAR(actual_two, j_two, GOLDEN_TOL * std::abs(j_two) + POINT_FLOOR)
            << "x=" << argument;
        EXPECT_NEAR(actual_three, j_three, GOLDEN_TOL * std::abs(j_three) + POINT_FLOOR)
            << "x=" << argument;
    }
}

// --- 硬门 3：l = 0..20 对 std::sph_bessel 独立交叉（验证通用 l 的稳定性/精度）----------------
TEST(BesselTest, MatchesStdSphBesselUpToOrderTwenty) {
    std::vector<double> points;
    for (double argument = 0.0; argument <= 60.0; argument += 0.25) {
        points.push_back(argument);
    }
    // 分支判据两侧与 x ≈ l 的不稳定区边界另补密集点（0.5 步长的粗扫会跳过这些位置）。
    for (int order = 0; order <= 20; ++order) {
        for (double offset : {-0.5, -0.1, -1e-3, 0.0, 1e-3, 0.1, 0.5}) {
            const double argument = static_cast<double>(order) * (1.0 + offset);
            if (argument >= 0.0) {
                points.push_back(argument);
            }
        }
    }
    for (int angular_momentum = 0; angular_momentum <= 20; ++angular_momentum) {
        const std::vector<double> actual = spherical_bessel_values(
            angular_momentum, std::span<const double>(points.data(), points.size()));
        std::vector<double> expect(points.size());
        for (std::size_t index = 0; index < points.size(); ++index) {
            expect[index] =
                std::sph_bessel(static_cast<unsigned int>(angular_momentum), points[index]);
        }
        double largest = 0.0;
        const double ratio = tolerance_ratio(actual, std::span<const double>(expect), GOLDEN_TOL,
                                             STD_FLOOR, largest);
        EXPECT_LE(ratio, 1.0) << "l=" << angular_momentum << " 最大绝对差 " << largest;
    }
}

// --- 硬门 4：x = 0 的解析极限（j₀(0) = 1、j_l>0(0) = 0，无 NaN/inf）-------------------------
TEST(BesselTest, ZeroArgumentExactLimit) {
    EXPECT_EQ(abk::calc_spherical_bessel(0, 0.0), 1.0);
    for (int angular_momentum = 1; angular_momentum <= 20; ++angular_momentum) {
        const double value = abk::calc_spherical_bessel(angular_momentum, 0.0);
        EXPECT_EQ(value, 0.0) << "l=" << angular_momentum;
        EXPECT_TRUE(std::isfinite(value)) << "l=" << angular_momentum;
    }
    // 近零（< Python 的 1e-8 阈值）仍走级数且有限。
    for (double argument : {1e-300, 1e-100, 1e-9}) {
        EXPECT_NEAR(abk::calc_spherical_bessel(0, argument), 1.0, POINT_FLOOR) << argument;
        EXPECT_TRUE(std::isfinite(abk::calc_spherical_bessel(20, argument))) << argument;
    }
    // j₁(x) ≈ x/3（Python 在 |x| < 1e-8 用同一近似，二者须一致到 ~1e-14）。
    EXPECT_NEAR(abk::calc_spherical_bessel(1, 1e-9), 1e-9 / 3.0, 1e-22);
    EXPECT_NEAR(abk::calc_spherical_bessel(1, 1e-12), 1e-12 / 3.0, 1e-25);
}

// --- 硬门 5：j₀ 的零点恰为 nπ（解析），残差在舍入级 ----------------------------------------
TEST(BesselTest, OrderZeroZerosAtIntegerPi) {
    for (int multiple = 1; multiple <= 8; ++multiple) {
        const double argument = static_cast<double>(multiple) * std::numbers::pi;
        EXPECT_LT(std::abs(abk::calc_spherical_bessel(0, argument)), ZERO_TOL) << "n=" << multiple;
    }
}

// --- 硬门 6：高 l 零点自洽（括号法定位后 |j_l(zero)| < 1e-14，不依赖 scipy）-----------------
TEST(BesselTest, HighOrderZerosSelfConsistent) {
    for (int angular_momentum = 2; angular_momentum <= 6; ++angular_momentum) {
        std::vector<double> zeros;
        double previous_argument = 0.05;
        double previous_value = abk::calc_spherical_bessel(angular_momentum, previous_argument);
        for (double argument = 0.06; argument <= 40.0; argument += 0.01) {
            const double value = abk::calc_spherical_bessel(angular_momentum, argument);
            if ((value < 0.0) != (previous_value < 0.0)) {
                zeros.push_back(bisect_zero(angular_momentum, previous_argument, argument));
            }
            previous_argument = argument;
            previous_value = value;
        }
        ASSERT_GE(zeros.size(), 4U) << "l=" << angular_momentum;
        for (double zero : zeros) {
            EXPECT_LT(std::abs(abk::calc_spherical_bessel(angular_momentum, zero)), ZERO_TOL)
                << "l=" << angular_momentum << " zero=" << zero;
        }
    }
}

// --- 硬门 7：级数支 ↔ 递推支在 x ≈ l 边界一致（证分支判据 x < l 正确）------------------------
TEST(BesselTest, SeriesAndRecurrenceAgreeAtBranchBoundary) {
    // x = l·(1 − δ) 落在幂级数支；测试侧独立用向上递推算同一 x。两支若判据错标
    // （例如边界写成 x < l/2 或漏掉大 l 的不稳定区），差异会到 1e-6 量级。
    for (int angular_momentum = 1; angular_momentum <= 20; ++angular_momentum) {
        for (double relative_offset : {1e-3, 1e-5, 1e-7}) {
            const double argument = static_cast<double>(angular_momentum) * (1.0 - relative_offset);
            const double from_series = abk::calc_spherical_bessel(angular_momentum, argument);
            const double from_recurrence = recurrence_reference(angular_momentum, argument);
            EXPECT_LE(std::abs(from_series - from_recurrence),
                      GOLDEN_TOL * std::abs(from_recurrence) + POINT_FLOOR)
                << "l=" << angular_momentum << " x=" << argument;
        }
    }
}

// --- 硬门 8：变换的单 mesh 点解析钉 f(q) = j_l(q·r)（integrand = 1）-------------------------
TEST(BesselTest, TransformSingleMeshPointIsBessel) {
    const double grid_radius = 1.7;
    const std::vector<double> single_radius{grid_radius};
    const std::vector<double> single_weight{1.0};
    const std::vector<double> g_norm{0.0, 1e-9, 0.1, 0.75, 1.9, 4.0, 7.25, 11.0, 18.0};
    for (int angular_momentum = 0; angular_momentum <= 3; ++angular_momentum) {
        const std::vector<double> actual = transform_of(
            std::span<const double>(single_weight), std::span<const double>(single_radius),
            angular_momentum, std::span<const double>(g_norm));
        ASSERT_EQ(actual.size(), g_norm.size());
        for (std::size_t index = 0; index < g_norm.size(); ++index) {
            // 同一表达式 → 逐位相同（不是近似）。
            const double expect =
                abk::calc_spherical_bessel(angular_momentum, g_norm[index] * grid_radius);
            EXPECT_DOUBLE_EQ(actual[index], expect)
                << "l=" << angular_momentum << " q=" << g_norm[index];
        }
    }
}

// --- 硬门 9：q = 0 解析（l = 0 → Σintegrand；l > 0 → 0）------------------------------------
TEST(BesselTest, TransformZeroWavevectorAnalytic) {
    const std::vector<double> grid_radius{0.1, 0.7, 1.3, 2.9, 4.4};
    const std::vector<double> integrand{0.5, -1.25, 2.0, 0.75, -0.3};
    const std::vector<double> g_norm{0.0};
    for (int angular_momentum = 0; angular_momentum <= 5; ++angular_momentum) {
        const std::vector<double> actual =
            transform_of(std::span<const double>(integrand), std::span<const double>(grid_radius),
                         angular_momentum, std::span<const double>(g_norm));
        ASSERT_EQ(actual.size(), 1U);
        if (angular_momentum == 0) {
            const double expect = 0.5 - 1.25 + 2.0 + 0.75 - 0.3;
            EXPECT_NEAR(actual[0], expect, 1e-15);
        } else {
            EXPECT_EQ(actual[0], 0.0) << "l=" << angular_momentum;
        }
    }
}

// --- 硬门 10：l = 0 / 1 变换对 Python golden（多 mesh + 单点，P = 1/2/4）--------------------
TEST(BesselTest, TransformMatchesPython) {
    const abk::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"uniform_mesh", "decaying_mesh", "single_point", "wide_q"}) {
        const std::string path = golden_path(name, cd.size());
        TransformGolden golden;
        if (!load_transform_golden(path, golden)) {
            continue;
        }
        for (int angular_momentum = 0; angular_momentum <= 1; ++angular_momentum) {
            const std::vector<double> actual =
                transform_of(std::span<const double>(golden.integrand),
                             std::span<const double>(golden.grid_radius), angular_momentum,
                             std::span<const double>(golden.g_norm));
            const std::vector<double>& expect =
                (angular_momentum == 0) ? golden.transform_zero : golden.transform_one;
            double largest = 0.0;
            const double ratio = tolerance_ratio(actual, std::span<const double>(expect),
                                                 GOLDEN_TOL, TRANSFORM_FLOOR, largest);
            EXPECT_LE(ratio, 1.0) << name << "（P=" << cd.size() << "）l=" << angular_momentum
                                  << " 最大绝对差 " << largest;
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 11：无通信本地独立 + 缓冲复用逐位 + 哨兵 + 零分配 + 空输入退化 ---------------------
TEST(BesselTest, TransformLocalDeterministicAndMemoryBounded) {
    const abk::CommunicationDomain cd;
    TransformGolden golden;
    const std::string path = golden_path("uniform_mesh", cd.size());
    ASSERT_TRUE(load_transform_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const std::size_t npt = golden.npt;

    // 缓冲复用（ADR-0019）：同尺寸缓冲跨调用、结果逐位相同。
    abk::Buffer<double> first(npt);
    abk::Buffer<double> second(npt);
    abk::calc_radial_bessel_transform(
        std::span<const double>(golden.integrand), std::span<const double>(golden.grid_radius), 0,
        std::span<const double>(golden.g_norm), std::span<double>(first.data(), npt));
    // 逐 q O(1) 累加：内核调用期间不得有任何堆分配（物化稠密表就做不到）。
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        abk::calc_radial_bessel_transform(
            std::span<const double>(golden.integrand), std::span<const double>(golden.grid_radius),
            0, std::span<const double>(golden.g_norm), std::span<double>(second.data(), npt));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "逐 q 标量累加不应分配内存（禁 (npt, nmesh) 稠密表）";
    for (std::size_t index = 0; index < npt; ++index) {
        EXPECT_EQ(first.data()[index], second.data()[index]) << "norm_index=" << index;
    }

    // 只写 [0, npt)：多给一个元素，末尾哨兵必须原样保留。
    abk::Buffer<double> padded(npt + 1);
    padded.data()[npt] = 1234.5;
    abk::calc_radial_bessel_transform(
        std::span<const double>(golden.integrand), std::span<const double>(golden.grid_radius), 1,
        std::span<const double>(golden.g_norm), std::span<double>(padded.data(), npt));
    EXPECT_EQ(padded.data()[npt], 1234.5);

    // 空输入退化：npt == 0 / nmesh == 0 都不崩、不写。
    abk::calc_radial_bessel_transform(std::span<const double>(golden.integrand),
                                      std::span<const double>(golden.grid_radius), 0,
                                      std::span<const double>{}, std::span<double>{});
    abk::Buffer<double> zeros(npt);
    abk::calc_radial_bessel_transform(std::span<const double>{}, std::span<const double>{}, 2,
                                      std::span<const double>(golden.g_norm),
                                      std::span<double>(zeros.data(), npt));
    for (std::size_t index = 0; index < npt; ++index) {
        EXPECT_EQ(zeros.data()[index], 0.0) << "norm_index=" << index;
    }
}

} // namespace
