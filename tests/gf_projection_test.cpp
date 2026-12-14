#include <algorithm>
#include <cmath>
#include <complex>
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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "adm/scf/bessel.h"
#include "adm/scf/gf_projection.h"

#include "allocation_probe.h"

namespace {

//: golden（tools/gen_gf_projection_golden.py 调 25a Python oracle 生成）判据：
//: 逐元素 |actual−expect| ≤ rtol·|expect| + floor。实测定档（本机 gcc14）：4 用例最大绝对差
//: 9.6e-15，故 floor = 1e-14 已足（两侧唯一的方法差异是 SBT 求和序 C++ 串行 vs Python BLAS dot
//: 与 j_l 尾项，~1e-15 量级）。
constexpr double GOLDEN_TOL = 1e-12;
constexpr double GOLDEN_FLOOR = 1e-14;
//: 抗变异判据：错误实现与 golden 的最大偏差须超过量级的 10%。
constexpr double MUTATION_RATIO = 0.1;
//: 小体系自洽判据（列序/相位/零向量钉死）：同式代数，按 1e-12 相对卡。
constexpr double PIN_TOL = 1e-12;
//: 毒化 scratch 的填充值：远超任何真实量，用于证明内核先写后读。
constexpr double POISON_VALUE = 1.0e300;

// --- golden 数据（单个文件含多个 case；token 流顺序解析）--------------------------------------
struct GoldenCase {
    std::string name;
    std::size_t channel_count = 0;
    std::vector<int> angular_momenta;
    std::vector<int> radial_indices;
    std::size_t atom_count = 0;
    std::vector<double> atom_positions; // [3·atom_count]
    std::size_t grid_size = 0;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> radial_table; // [channel_count·grid_size]
    std::size_t ng = 0;
    std::vector<double> g_shifted; // [3·ng]
    std::size_t column_count = 0;
    std::vector<std::complex<double>> projection; // [ng·column_count]
};

std::string golden_path() {
    return std::string(ADM_TEST_DATA_DIR) + "/gf_projection/projection.txt";
}

bool load_golden(std::vector<GoldenCase>& cases) {
    std::ifstream file(golden_path());
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    std::size_t cursor = 0;
    auto next_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto next_size = [&next_token]() {
        return static_cast<std::size_t>(std::stoull(next_token()));
    };
    auto next_int = [&next_token]() { return std::stoi(next_token()); };
    auto next_double = [&next_token]() { return std::strtod(next_token().c_str(), nullptr); };
    auto read_double_list = [&next_double](std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = next_double();
        }
        return values;
    };
    auto read_int_list = [&next_int](std::size_t count) {
        std::vector<int> values(count);
        for (int& value : values) {
            value = next_int();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = next_token();
            if (key == "version" || key == "reference") {
                next_token();
            } else if (key == "case") {
                cases.emplace_back();
                cases.back().name = next_token();
            } else if (key == "projection") {
                GoldenCase& current = cases.back();
                const std::size_t count = next_size();
                current.projection.resize(count);
                for (std::complex<double>& value : current.projection) {
                    const double real = next_double();
                    const double imaginary = next_double();
                    value = {real, imaginary};
                }
            } else {
                GoldenCase& current = cases.back();
                const std::size_t count = next_size();
                if (key == "channel_count") {
                    current.channel_count = count;
                } else if (key == "angular_momenta") {
                    current.angular_momenta = read_int_list(count);
                } else if (key == "radial_indices") {
                    current.radial_indices = read_int_list(count);
                } else if (key == "atom_count") {
                    current.atom_count = count;
                } else if (key == "atom_positions") {
                    current.atom_positions = read_double_list(count);
                } else if (key == "grid_size") {
                    current.grid_size = count;
                } else if (key == "grid_radius") {
                    current.grid_radius = read_double_list(count);
                } else if (key == "grid_weights") {
                    current.grid_weights = read_double_list(count);
                } else if (key == "radial_table") {
                    current.radial_table = read_double_list(count);
                } else if (key == "ng") {
                    current.ng = count;
                } else if (key == "g_shifted") {
                    current.g_shifted = read_double_list(count);
                } else if (key == "column_count") {
                    current.column_count = count;
                } else {
                    std::fprintf(stderr, "gf_projection_test: 未知键 %s\n", key.c_str());
                    return false;
                }
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "gf_projection_test: 解析异常 %s\n", error.what());
        return false;
    }
    for (const GoldenCase& item : cases) {
        const bool consistent = item.angular_momenta.size() == item.channel_count &&
                                item.radial_indices.size() == item.channel_count &&
                                item.atom_positions.size() == 3 * item.atom_count &&
                                item.grid_radius.size() == item.grid_size &&
                                item.grid_weights.size() == item.grid_size &&
                                item.radial_table.size() == item.channel_count * item.grid_size &&
                                item.g_shifted.size() == 3 * item.ng &&
                                item.projection.size() == item.ng * item.column_count;
        if (!consistent) {
            return false;
        }
    }
    return !cases.empty();
}

// --- 调用助手（caller-prealloc 输出 + scratch；测试侧只管尺寸）--------------------------------
struct ProjectionResult {
    std::size_t column_count = 0;
    std::vector<std::complex<double>> values;
};

ProjectionResult
evaluate_projection(std::span<const double> radial_table, std::span<const int> angular_momenta,
                    std::span<const int> radial_indices, std::span<const double> atom_positions,
                    std::span<const double> g_shifted, std::span<const double> grid_radius,
                    std::span<const double> grid_weights) {
    const std::size_t ng = g_shifted.size() / 3;
    ProjectionResult result;
    result.column_count = adm::gf_column_count(angular_momenta, atom_positions.size() / 3);
    result.values.assign(ng * result.column_count, {0.0, 0.0});
    std::vector<double> g_norm(ng);
    std::vector<double> unit_vectors(3 * ng);
    std::vector<double> integrand(grid_radius.size());
    std::vector<double> radial_fourier(ng);
    std::vector<double> harmonic(ng);
    adm::calc_gf_projection(radial_table, angular_momenta, radial_indices, atom_positions,
                            g_shifted, grid_radius, grid_weights, g_norm, unit_vectors, integrand,
                            radial_fourier, harmonic, result.values);
    return result;
}

ProjectionResult evaluate_projection(const GoldenCase& item) {
    return evaluate_projection(item.radial_table, item.angular_momenta, item.radial_indices,
                               item.atom_positions, item.g_shifted, item.grid_radius,
                               item.grid_weights);
}

//: 混合判据 |actual−expect| ≤ rtol·|expect| + floor；返回最大「偏差/允许偏差」（≤1 即全过）。
double tolerance_ratio(const std::vector<std::complex<double>>& actual,
                       const std::vector<std::complex<double>>& expect, double relative_tolerance,
                       double absolute_tolerance, double& largest) {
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

const GoldenCase* find_case(const std::vector<GoldenCase>& cases, const std::string& name) {
    for (const GoldenCase& item : cases) {
        if (item.name == name) {
            return &item;
        }
    }
    return nullptr;
}

// --- 自洽小体系构造 -------------------------------------------------------------------------
std::vector<double> uniform_radius(std::size_t count, double spacing) {
    std::vector<double> radius(count);
    for (std::size_t index = 0; index < count; ++index) {
        radius[index] = spacing * static_cast<double>(index + 1);
    }
    return radius;
}

//: 合成高斯通道的径向表 **r·f(r)**，f = r^l·e^{−αr²}（与 golden 的 gaussian 通道同形）。
std::vector<double> gaussian_radial(const std::vector<double>& radius, int angular_momentum,
                                    double alpha) {
    std::vector<double> radial(radius.size());
    for (std::size_t index = 0; index < radius.size(); ++index) {
        const double distance = radius[index];
        double power = distance; // r^{l+1}：r 自乘 l 次（避免引入 pow 的额外命名/依赖面）
        for (int factor = 0; factor < angular_momentum; ++factor) {
            power *= distance;
        }
        radial[index] = std::exp(-alpha * distance * distance) * power;
    }
    return radial;
}

// --- 硬门 1：golden 逐列交叉（Si/H 真实 β natom≥2 + 合成 l=2,3 + G+k=0）----------------------
TEST(GfProjectionTest, MatchesPythonGoldenAllCases) {
    std::vector<GoldenCase> cases;
    ASSERT_TRUE(load_golden(cases)) << "基准文件缺失或格式错：" << golden_path();
    ASSERT_EQ(cases.size(), 4U);
    for (const char* expected_name :
         {"si_diamond", "h_multi_projector", "gaussian_l23", "g_shifted_zero"}) {
        ASSERT_NE(find_case(cases, expected_name), nullptr) << "golden 缺用例 " << expected_name;
    }
    double global_ratio = 0.0;
    double global_largest = 0.0;
    for (const GoldenCase& item : cases) {
        const ProjectionResult actual = evaluate_projection(item);
        ASSERT_EQ(actual.column_count, item.column_count) << item.name;
        ASSERT_EQ(adm::gf_column_count(item.angular_momenta, item.atom_count), item.column_count)
            << item.name;
        double largest = 0.0;
        const double ratio =
            tolerance_ratio(actual.values, item.projection, GOLDEN_TOL, GOLDEN_FLOOR, largest);
        global_ratio = std::max(global_ratio, ratio);
        global_largest = std::max(global_largest, largest);
        EXPECT_LE(ratio, 1.0) << item.name << "（ng=" << item.ng << "，ncol=" << item.column_count
                              << "，最大绝对差 " << largest << "）";
    }
    std::printf("gf_projection_test: golden %zu 个用例，最大绝对差 %.3e，最大判据比 %.3e\n",
                cases.size(), global_largest, global_ratio);
    EXPECT_LE(global_ratio, 1.0);
}

// --- 硬门 2：列序钉死（ζ / atom / m 三个维度各自独立）----------------------------------------
TEST(GfProjectionTest, ColumnOrderPinsZetaAndAtom) {
    // 两个 l=0 通道（ζ=0,1）× 两个原子：列序必须是 [ζ0·atom0, ζ0·atom1, ζ1·atom0, ζ1·atom1]。
    const std::vector<double> radius = uniform_radius(200, 0.05);
    const std::vector<double> weights(radius.size(), 0.05);
    const std::vector<double> radial_zero = gaussian_radial(radius, 0, 1.0);
    const std::vector<double> radial_one = gaussian_radial(radius, 2, 0.7);
    std::vector<double> radial_table(radial_zero);
    radial_table.insert(radial_table.end(), radial_one.begin(), radial_one.end());
    const std::vector<int> angular_momenta{0, 0};
    const std::vector<int> radial_indices{0, 1};
    const std::vector<double> atom_positions{0.0, 0.0, 0.0, 0.7, -0.3, 1.1};
    const std::vector<double> g_shifted{0.6, 0.2, -0.4, -0.3, 0.5, 0.8};
    const ProjectionResult result = evaluate_projection(
        radial_table, angular_momenta, radial_indices, atom_positions, g_shifted, radius, weights);
    ASSERT_EQ(result.column_count, 4U);
    const std::size_t ng = g_shifted.size() / 3;

    // 独立算两条通道的 F（同一被积函数契约：radial·r·rab，两个 r）与相位差。
    std::vector<double> integrand(radius.size());
    for (std::size_t index = 0; index < radius.size(); ++index) {
        integrand[index] = radial_zero[index] * radius[index] * weights[index];
    }
    std::vector<double> norm(ng);
    for (std::size_t index = 0; index < ng; ++index) {
        norm[index] = std::sqrt(g_shifted[index * 3] * g_shifted[index * 3] +
                                g_shifted[index * 3 + 1] * g_shifted[index * 3 + 1] +
                                g_shifted[index * 3 + 2] * g_shifted[index * 3 + 2]);
    }
    std::vector<double> fourier_zero(ng);
    std::vector<double> fourier_one(ng);
    adm::calc_radial_bessel_transform(integrand, radius, 0, norm, fourier_zero);
    for (std::size_t index = 0; index < radius.size(); ++index) {
        integrand[index] = radial_one[index] * radius[index] * weights[index];
    }
    adm::calc_radial_bessel_transform(integrand, radius, 0, norm, fourier_one);

    for (std::size_t index = 0; index < ng; ++index) {
        const std::complex<double> column_zero = result.values[index * 4 + 0];
        const std::complex<double> atom_one = result.values[index * 4 + 1];
        const std::complex<double> zeta_one = result.values[index * 4 + 2];
        ASSERT_GT(std::abs(column_zero), 1e-6);
        // atom 维度：col1/col0 = e^{−i(G+k)·(τ1−τ0)}（atom 升序）。
        const double angle = g_shifted[index * 3] * (atom_positions[3] - atom_positions[0]) +
                             g_shifted[index * 3 + 1] * (atom_positions[4] - atom_positions[1]) +
                             g_shifted[index * 3 + 2] * (atom_positions[5] - atom_positions[2]);
        const std::complex<double> phase(std::cos(angle), -std::sin(angle));
        const std::complex<double> residual = atom_one - column_zero * phase;
        EXPECT_NEAR(residual.real(), 0.0, std::abs(column_zero) * PIN_TOL)
            << "atom 列序/相位 index=" << index;
        EXPECT_NEAR(residual.imag(), 0.0, std::abs(column_zero) * PIN_TOL)
            << "atom 列序/相位 index=" << index;
        // ζ 维度：col2/col0 = F_{ζ1}/F_{ζ0}（同 m、同原子，纯实数比）。
        const std::complex<double> ratio = zeta_one / column_zero;
        const double expected_ratio = fourier_one[index] / fourier_zero[index];
        EXPECT_NEAR(ratio.real(), expected_ratio, std::abs(expected_ratio) * PIN_TOL)
            << "ζ 列序 index=" << index;
        EXPECT_NEAR(ratio.imag(), 0.0, std::abs(expected_ratio) * PIN_TOL)
            << "ζ 列序 index=" << index;
    }
}

TEST(GfProjectionTest, ColumnOrderPinsMagnetic) {
    // 单通道 l=1 × 单原子（相位恒 1）：列序必须是 m=−1,0,+1 → (y,z,x) 分量（ADR-0052 D2 全正号）。
    const std::vector<double> radius = uniform_radius(300, 0.04);
    const std::vector<double> weights(radius.size(), 0.04);
    const std::vector<double> radial = gaussian_radial(radius, 1, 1.0);
    const std::vector<int> angular_momenta{1};
    const std::vector<int> radial_indices{0};
    const std::vector<double> atom_positions{0.0, 0.0, 0.0};
    const std::vector<double> g_shifted{0.36, 0.48, 0.8};
    const ProjectionResult result = evaluate_projection(radial, angular_momenta, radial_indices,
                                                        atom_positions, g_shifted, radius, weights);
    ASSERT_EQ(result.column_count, 3U);

    const std::complex<double> magnetic_minus = result.values[0];
    const std::complex<double> magnetic_zero = result.values[1];
    const std::complex<double> magnetic_plus = result.values[2];
    ASSERT_GT(std::abs(magnetic_zero), 1e-6);
    // m=−1 是 y 分量、m=0 是 z 分量、m=+1 是 x 分量（全正号）。
    EXPECT_NEAR((magnetic_minus / magnetic_zero).real(), 0.48 / 0.8, PIN_TOL);
    EXPECT_NEAR((magnetic_minus / magnetic_zero).imag(), 0.0, PIN_TOL);
    EXPECT_NEAR((magnetic_plus / magnetic_zero).real(), 0.36 / 0.8, PIN_TOL);
    EXPECT_NEAR((magnetic_plus / magnetic_zero).imag(), 0.0, PIN_TOL);
}

TEST(GfProjectionTest, MultiAtomPhaseMatchesStructureFactor) {
    // 两原子、一通道 l=0：col1 = col0·e^{−i(G+k)·(τ1−τ0)}（漏相位或错符号立刻不等）。
    const std::vector<double> radius = uniform_radius(200, 0.05);
    const std::vector<double> weights(radius.size(), 0.05);
    const std::vector<double> radial = gaussian_radial(radius, 0, 1.0);
    const std::vector<int> angular_momenta{0};
    const std::vector<int> radial_indices{0};
    const std::vector<double> atom_positions{-0.4, 0.9, 0.2, 2.1, -1.3, 0.7};
    const std::vector<double> g_shifted{0.7, -0.5, 0.3, -1.1, 0.2, 0.9, 0.4, 0.4, -0.8};
    const ProjectionResult result = evaluate_projection(radial, angular_momenta, radial_indices,
                                                        atom_positions, g_shifted, radius, weights);
    const std::size_t ng = g_shifted.size() / 3;
    for (std::size_t index = 0; index < ng; ++index) {
        const std::complex<double> column_zero = result.values[index * 2];
        const std::complex<double> column_one = result.values[index * 2 + 1];
        const double angle = g_shifted[index * 3] * (atom_positions[3] - atom_positions[0]) +
                             g_shifted[index * 3 + 1] * (atom_positions[4] - atom_positions[1]) +
                             g_shifted[index * 3 + 2] * (atom_positions[5] - atom_positions[2]);
        const std::complex<double> phase(std::cos(angle), -std::sin(angle));
        // 反向钉死：用 e^{+i(G+k)·τ} 的共轭相位应明显不等（mutant 方向的先验）。
        const std::complex<double> wrong_phase(std::cos(angle), std::sin(angle));
        EXPECT_LT(std::abs(column_one - column_zero * phase), 1e-9 * std::abs(column_zero) + 1e-13);
        EXPECT_GT(std::abs(column_one - column_zero * wrong_phase), 1e-6 * std::abs(column_zero));
    }
}

// --- 硬门 3：G+k = 0（l≥1 列精确 0、l=0 正常且逐原子同相）--------------------------------------
TEST(GfProjectionTest, ZeroVectorZeroesLGeOneKeepsLZero) {
    const std::vector<double> radius = uniform_radius(200, 0.05);
    const std::vector<double> weights(radius.size(), 0.05);
    const std::vector<double> radial_zero = gaussian_radial(radius, 0, 1.0);
    const std::vector<double> radial_one = gaussian_radial(radius, 1, 1.0);
    std::vector<double> radial_table(radial_zero);
    radial_table.insert(radial_table.end(), radial_one.begin(), radial_one.end());
    const std::vector<int> angular_momenta{0, 1};
    const std::vector<int> radial_indices{0, 0};
    const std::vector<double> atom_positions{0.0, 0.0, 0.0, 1.0, -2.0, 0.5};
    const std::vector<double> g_shifted{0.0, 0.0, 0.0, 0.5, 0.2, 0.3};
    const ProjectionResult result = evaluate_projection(
        radial_table, angular_momenta, radial_indices, atom_positions, g_shifted, radius, weights);
    ASSERT_EQ(result.column_count, 8U); // (1 + 3) 列 × 2 原子
    // 第 0 行是 G+k = 0：l=0 两列（atom0/atom1）有限且相等（相位恒 1）；l=1 六列精确 0。
    EXPECT_TRUE(std::isfinite(result.values[0].real()));
    EXPECT_TRUE(std::isfinite(result.values[1].real()));
    EXPECT_NEAR(std::abs(result.values[0] - result.values[1]), 0.0, 1e-13);
    for (std::size_t column = 2; column < 8; ++column) {
        EXPECT_EQ(result.values[column], std::complex<double>(0.0, 0.0))
            << "G+k=0 的 l≥1 列必须精确为 0，column=" << column;
    }
    // 非零行（第 1 行）的 l≥1 列必须非零（否则上一条退化成"恒零"假通过）。
    bool any_nonzero = false;
    for (std::size_t column = 2; column < 8; ++column) {
        any_nonzero = any_nonzero || std::abs(result.values[8 + column]) > 1e-8;
    }
    EXPECT_TRUE(any_nonzero);
}

// --- 硬门 4：抗变异 ≥3（相位符号 / 漏一个 r / 列序互换）----------------------------------------
TEST(GfProjectionTest, RejectsThreeMutations) {
    std::vector<GoldenCase> cases;
    ASSERT_TRUE(load_golden(cases)) << golden_path();
    const GoldenCase* item = find_case(cases, "gaussian_l23");
    ASSERT_NE(item, nullptr); // 2 原子、l=2/3：相位与列序都敏感。
    double scale = 0.0;
    for (const std::complex<double>& value : item->projection) {
        scale = std::max(scale, std::abs(value));
    }
    ASSERT_GT(scale, 0.0);
    const double threshold = MUTATION_RATIO * scale;

    const ProjectionResult reference = evaluate_projection(*item);
    double largest = 0.0;
    ASSERT_LE(
        tolerance_ratio(reference.values, item->projection, GOLDEN_TOL, GOLDEN_FLOOR, largest),
        1.0);

    // ① 相位符号错（e^{+i(G+k)·τ}）：位置取负等价于相位翻号。
    std::vector<double> negated_positions(item->atom_positions.size());
    for (std::size_t index = 0; index < negated_positions.size(); ++index) {
        negated_positions[index] = -item->atom_positions[index];
    }
    const ProjectionResult sign_mutant = evaluate_projection(
        item->radial_table, item->angular_momenta, item->radial_indices, negated_positions,
        item->g_shifted, item->grid_radius, item->grid_weights);
    double sign_deviation = 0.0;
    for (std::size_t index = 0; index < reference.values.size(); ++index) {
        sign_deviation =
            std::max(sign_deviation, std::abs(sign_mutant.values[index] - reference.values[index]));
    }
    EXPECT_GT(sign_deviation, threshold) << "相位符号错未被抓住";

    // ② 被积函数漏一个 r：把 radial/r 喂进去，等价于 integrand = radial·rab（少一个 r）。
    std::vector<double> missing_r_table(item->radial_table.size());
    for (std::size_t channel = 0; channel < item->channel_count; ++channel) {
        for (std::size_t grid_index = 0; grid_index < item->grid_size; ++grid_index) {
            const std::size_t offset = channel * item->grid_size + grid_index;
            missing_r_table[offset] = item->radial_table[offset] / item->grid_radius[grid_index];
        }
    }
    const ProjectionResult missing_r = evaluate_projection(
        missing_r_table, item->angular_momenta, item->radial_indices, item->atom_positions,
        item->g_shifted, item->grid_radius, item->grid_weights);
    double missing_r_deviation = 0.0;
    for (std::size_t index = 0; index < reference.values.size(); ++index) {
        missing_r_deviation = std::max(missing_r_deviation,
                                       std::abs(missing_r.values[index] - reference.values[index]));
    }
    EXPECT_GT(missing_r_deviation, threshold) << "漏一个 r 未被抓住";

    // ③ 列序 atom 互换：每个 (l,m) 组内把 atom 块反转后与 golden 比较（列映射错位应明显不同）。
    const std::size_t atom_count = item->atom_count;
    std::vector<std::complex<double>> swapped(reference.values.size());
    for (std::size_t row = 0; row < item->ng; ++row) {
        for (std::size_t group = 0; group * atom_count < item->column_count; ++group) {
            for (std::size_t atom = 0; atom < atom_count; ++atom) {
                const std::size_t target = group * atom_count + (atom_count - 1 - atom);
                swapped[row * item->column_count + group * atom_count + atom] =
                    reference.values[row * item->column_count + target];
            }
        }
    }
    double swap_deviation = 0.0;
    for (std::size_t index = 0; index < reference.values.size(); ++index) {
        swap_deviation =
            std::max(swap_deviation, std::abs(swapped[index] - item->projection[index]));
    }
    EXPECT_GT(swap_deviation, threshold) << "atom 列序互换未被抓住";

    // ④ 列序 m 块反转：每个通道块把 m 从 +l..−l 反排（m 顺序错应明显不同）。
    std::vector<std::complex<double>> reversed_m(reference.values.size());
    bool copied = true;
    std::size_t column_begin = 0;
    for (std::size_t channel = 0; channel < item->channel_count; ++channel) {
        const std::size_t width = static_cast<std::size_t>(2 * item->angular_momenta[channel] + 1);
        for (std::size_t block = 0; block < width; ++block) {
            const std::size_t source_block = width - 1 - block;
            for (std::size_t atom = 0; atom < atom_count; ++atom) {
                for (std::size_t row = 0; row < item->ng; ++row) {
                    const std::size_t target = column_begin + source_block * atom_count + atom;
                    reversed_m[row * item->column_count + column_begin + block * atom_count +
                               atom] = reference.values[row * item->column_count + target];
                }
            }
        }
        column_begin += width * atom_count;
        copied = copied && column_begin <= item->column_count;
    }
    ASSERT_TRUE(copied);
    double reversed_deviation = 0.0;
    for (std::size_t index = 0; index < reference.values.size(); ++index) {
        reversed_deviation =
            std::max(reversed_deviation, std::abs(reversed_m[index] - item->projection[index]));
    }
    EXPECT_GT(reversed_deviation, threshold) << "m 列序反转未被抓住";
}

// --- 硬门 5：scratch 契约 / 尾哨兵 / 毒化 / 零分配 ---------------------------------------------
TEST(GfProjectionTest, ScratchContractSentinelPoisonAndZeroAllocation) {
    const std::vector<double> radius = uniform_radius(150, 0.06);
    const std::vector<double> weights(radius.size(), 0.06);
    const std::vector<double> radial_zero = gaussian_radial(radius, 0, 1.0);
    const std::vector<double> radial_one = gaussian_radial(radius, 1, 1.0);
    std::vector<double> radial_table(radial_zero);
    radial_table.insert(radial_table.end(), radial_one.begin(), radial_one.end());
    const std::vector<int> angular_momenta{0, 1};
    const std::vector<int> radial_indices{0, 0};
    const std::vector<double> atom_positions{0.2, -0.5, 0.9};
    const std::vector<double> g_shifted{0.7, 0.1, -0.3, 0.0, 0.0, 0.0, -0.4, 0.6, 0.2};
    const std::size_t ng = g_shifted.size() / 3;
    const std::size_t column_count = 4;
    const ProjectionResult reference = evaluate_projection(
        radial_table, angular_momenta, radial_indices, atom_positions, g_shifted, radius, weights);
    ASSERT_EQ(reference.column_count, column_count);

    // scratch 尺寸契约：任何一条短了都必须显式拒绝（禁越界写）。
    std::vector<double> g_norm(ng);
    std::vector<double> unit_vectors(3 * ng);
    std::vector<double> integrand(radius.size());
    std::vector<double> radial_fourier(ng);
    std::vector<double> harmonic(ng);
    std::vector<std::complex<double>> output(ng * column_count);
    auto call = [&]() {
        adm::calc_gf_projection(radial_table, angular_momenta, radial_indices, atom_positions,
                                g_shifted, radius, weights, g_norm, unit_vectors, integrand,
                                radial_fourier, harmonic, output);
    };
    EXPECT_THROW(adm::calc_gf_projection(radial_table, angular_momenta, radial_indices,
                                         atom_positions, g_shifted, radius, weights,
                                         std::span<double>(g_norm.data(), ng - 1), unit_vectors,
                                         integrand, radial_fourier, harmonic, output),
                 std::invalid_argument);
    EXPECT_THROW(adm::calc_gf_projection(radial_table, angular_momenta, radial_indices,
                                         atom_positions, g_shifted, radius, weights, g_norm,
                                         std::span<double>(unit_vectors.data(), 3 * ng - 1),
                                         integrand, radial_fourier, harmonic, output),
                 std::invalid_argument);
    EXPECT_THROW(adm::calc_gf_projection(radial_table, angular_momenta, radial_indices,
                                         atom_positions, g_shifted, radius, weights, g_norm,
                                         unit_vectors,
                                         std::span<double>(integrand.data(), radius.size() - 1),
                                         radial_fourier, harmonic, output),
                 std::invalid_argument);
    EXPECT_THROW(
        adm::calc_gf_projection(radial_table, angular_momenta, radial_indices, atom_positions,
                                g_shifted, radius, weights, g_norm, unit_vectors, integrand,
                                std::span<double>(radial_fourier.data(), ng - 1), harmonic, output),
        std::invalid_argument);
    EXPECT_THROW(adm::calc_gf_projection(radial_table, angular_momenta, radial_indices,
                                         atom_positions, g_shifted, radius, weights, g_norm,
                                         unit_vectors, integrand, radial_fourier,
                                         std::span<double>(harmonic.data(), ng - 1), output),
                 std::invalid_argument);
    EXPECT_THROW(adm::calc_gf_projection(
                     radial_table, angular_momenta, radial_indices, atom_positions, g_shifted,
                     radius, weights, g_norm, unit_vectors, integrand, radial_fourier, harmonic,
                     std::span<std::complex<double>>(output.data(), ng * column_count - 1)),
                 std::invalid_argument);

    // 尾哨兵：输出缓冲多留一格，调用只覆盖前 ng·ncol 个元素。
    std::vector<std::complex<double>> sentinel(ng * column_count + 1, {9.5, -8.5});
    adm::calc_gf_projection(radial_table, angular_momenta, radial_indices, atom_positions,
                            g_shifted, radius, weights, g_norm, unit_vectors, integrand,
                            radial_fourier, harmonic,
                            std::span<std::complex<double>>(sentinel.data(), ng * column_count));
    EXPECT_EQ(sentinel.back(), std::complex<double>(9.5, -8.5)) << "尾哨兵被写穿";

    // 毒化 scratch：全部填 POISON_VALUE 后结果必须与干净 scratch 逐位相同（证明先写后读）。
    std::vector<double> poisoned(ng, POISON_VALUE);
    std::vector<double> poisoned_vectors(3 * ng, POISON_VALUE);
    std::vector<double> poisoned_integrand(radius.size(), POISON_VALUE);
    std::vector<double> poisoned_fourier(ng, POISON_VALUE);
    std::vector<double> poisoned_harmonic(ng, POISON_VALUE);
    std::vector<std::complex<double>> poisoned_output(ng * column_count, {7.0, 7.0});
    adm::calc_gf_projection(radial_table, angular_momenta, radial_indices, atom_positions,
                            g_shifted, radius, weights, poisoned, poisoned_vectors,
                            poisoned_integrand, poisoned_fourier, poisoned_harmonic,
                            poisoned_output);
    for (std::size_t index = 0; index < poisoned_output.size(); ++index) {
        EXPECT_EQ(poisoned_output[index], reference.values[index])
            << "毒化 scratch 影响结果 index=" << index;
    }

    // 零分配（ADR-0019）：探针窗口内只允许栈上 span 构造。
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        call();
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不应分配内存";
    for (std::size_t index = 0; index < output.size(); ++index) {
        EXPECT_EQ(output[index], reference.values[index]);
    }
}

// --- 硬门 6：非法输入显式拒绝（禁静默 stub / 禁越界）----------------------------------------
TEST(GfProjectionTest, RejectsInvalidInputs) {
    const std::vector<double> radius = uniform_radius(20, 0.1);
    const std::vector<double> weights(radius.size(), 0.1);
    const std::vector<double> radial = gaussian_radial(radius, 0, 1.0);
    const std::vector<double> atom_positions{0.0, 0.0, 0.0};
    const std::vector<double> g_shifted{0.5, 0.0, 0.0};
    const std::size_t ng = 1;
    std::vector<double> g_norm(ng);
    std::vector<double> unit_vectors(3 * ng);
    std::vector<double> integrand(radius.size());
    std::vector<double> radial_fourier(ng);
    std::vector<double> harmonic(ng);
    std::vector<std::complex<double>> output(ng);

    // 负 l / 负 ζ（gf_column_count 是列数的权威计数，也必须拒绝）。
    {
        const std::vector<int> negative_l{-1};
        const std::vector<int> zero_zeta{0};
        EXPECT_THROW(adm::gf_column_count(negative_l, 1), std::invalid_argument);
        EXPECT_THROW(adm::calc_gf_projection(radial, negative_l, zero_zeta, atom_positions,
                                             g_shifted, radius, weights, g_norm, unit_vectors,
                                             integrand, radial_fourier, harmonic, output),
                     std::invalid_argument);
    }
    {
        const std::vector<int> zero_l{0};
        const std::vector<int> negative_zeta{-1};
        EXPECT_THROW(adm::calc_gf_projection(radial, zero_l, negative_zeta, atom_positions,
                                             g_shifted, radius, weights, g_norm, unit_vectors,
                                             integrand, radial_fourier, harmonic, output),
                     std::invalid_argument);
    }
    // 乱序通道（(l,ζ) 降序）：零分配约束下不重排，必须显式拒绝。
    {
        std::vector<double> two_radial(radial);
        two_radial.insert(two_radial.end(), radial.begin(), radial.end());
        const std::vector<int> zero_zeta{0, 0};
        std::vector<std::complex<double>> two_output(ng * 4, {0.0, 0.0});
        const std::vector<int> descending_l{1, 0};
        EXPECT_THROW(adm::calc_gf_projection(two_radial, descending_l, zero_zeta, atom_positions,
                                             g_shifted, radius, weights, g_norm, unit_vectors,
                                             integrand, radial_fourier, harmonic, two_output),
                     std::invalid_argument);
        const std::vector<int> same_l{0, 0};
        const std::vector<int> descending_zeta{1, 0};
        EXPECT_THROW(adm::calc_gf_projection(two_radial, same_l, descending_zeta, atom_positions,
                                             g_shifted, radius, weights, g_norm, unit_vectors,
                                             integrand, radial_fourier, harmonic,
                                             std::span<std::complex<double>>(two_output.data(), 2)),
                     std::invalid_argument);
    }
    // radial_table 长度与 (channel_count, grid_size) 不符。
    {
        const std::vector<int> zero_l{0};
        const std::vector<int> zero_zeta{0};
        std::vector<double> short_radial(radial.begin(), radial.end() - 1);
        EXPECT_THROW(adm::calc_gf_projection(short_radial, zero_l, zero_zeta, atom_positions,
                                             g_shifted, radius, weights, g_norm, unit_vectors,
                                             integrand, radial_fourier, harmonic, output),
                     std::invalid_argument);
    }
    // 列数计数契约：l=0,1 × 3 原子 = (1+3)·3 = 12。
    {
        const std::vector<int> angular_momenta{0, 1};
        EXPECT_EQ(adm::gf_column_count(angular_momenta, 3), 12U);
        EXPECT_EQ(adm::gf_column_count(angular_momenta, 0), 0U);
    }
}

} // namespace
