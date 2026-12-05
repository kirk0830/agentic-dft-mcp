#include <algorithm>
#include <cmath>
#include <cstddef>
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

#include "abk/core/buffer.h"
#include "abk/parallel/communication_domain.h"
#include "abk/scf/potential.h"

namespace {

//: 对 Python 参考（calc_exc_vxc_lda_pz）的判据：相对差 <= 1e-12（任务卡硬门）。
constexpr double GOLDEN_TOL = 1e-12;
//: 相关能/势的闭式（PZ1981 独立转写）判据：只差舍入路径。
constexpr double CLOSED_FORM_TOL = 1e-14;
//: 真空判据（与 Python/内核逐字一致）：rho > 1e-14 才算占据。
constexpr double OCCUPIED_RHO_THRESHOLD = 1e-14;

//: PZ1981 对 Ceperley-Alder 均匀电子气的拟合常数（与 python/abk/scf/potential.py 一致）。
//: 本文件把它们再写一遍是**独立转写**（第二份阅读文献闭式），用于交叉验证内核；
//: 内核侧的权威基准仍是 Python 参考（golden，GOLDEN_TOL）。
constexpr double PZ_A = 0.0311;
constexpr double PZ_B = -0.048;
constexpr double PZ_C = 0.0020;
constexpr double PZ_D = -0.0116;
constexpr double PZ_BETA1 = 1.0529;
constexpr double PZ_BETA2 = 0.3334;
constexpr double PZ_GAMMA = -0.1423;

//: 解析交换常数 -(3/4)(3/π)^{1/3}（Hartree，e²=1）：ε_x = 该常数 · ρ^{1/3}。
constexpr double EXCHANGE_PREFACTOR = -0.73855876638202234;

double exchange_energy_analytic(double rho) {
    const double density_root = std::cbrt(rho);
    return EXCHANGE_PREFACTOR * density_root;
}

double exchange_potential_analytic(double rho) {
    return (4.0 / 3.0) * exchange_energy_analytic(rho);
}

double wigner_seitz_radius(double rho) {
    return std::cbrt(3.0 / (4.0 * std::numbers::pi * rho));
}

double correlation_energy_reference(double rs) {
    if (rs < 1.0) {
        const double rs_logarithm = std::log(rs);
        return PZ_A * rs_logarithm + PZ_B + PZ_C * rs * rs_logarithm + PZ_D * rs;
    }
    const double rs_root = std::sqrt(rs);
    return PZ_GAMMA / (1.0 + PZ_BETA1 * rs_root + PZ_BETA2 * rs);
}

double correlation_potential_reference(double rs) {
    if (rs < 1.0) {
        const double rs_logarithm = std::log(rs);
        return PZ_A * rs_logarithm + (PZ_B - PZ_A / 3.0) + (2.0 / 3.0) * PZ_C * rs * rs_logarithm +
               (2.0 * PZ_D - PZ_C) / 3.0 * rs;
    }
    const double rs_root = std::sqrt(rs);
    const double denominator = 1.0 + PZ_BETA1 * rs_root + PZ_BETA2 * rs;
    const double numerator = 1.0 + (7.0 / 6.0) * PZ_BETA1 * rs_root + (4.0 / 3.0) * PZ_BETA2 * rs;
    return (PZ_GAMMA / denominator) * numerator / denominator;
}

// --- 对 Python 参考的基准数据（golden，tools/gen_xc_golden.py 生成）------------------------
struct GoldenRank {
    std::size_t npt_loc = 0;
    std::vector<double> rho;
    std::vector<double> exc;
    std::vector<double> vxc;
};

struct Golden {
    std::size_t ngrid[3] = {0, 0, 0};
    std::size_t nrank = 0;
    std::vector<std::size_t> nplane;
    std::vector<GoldenRank> ranks;
};

bool load_golden(const std::string& path, Golden& golden) {
    std::ifstream file(path);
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
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_size_list = [&read_size](std::size_t count) {
        std::vector<std::size_t> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_size();
        }
        return values;
    };
    auto read_double_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    GoldenRank* current = nullptr;
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "ngrid") {
                for (std::size_t dim = 0; dim < 3; ++dim) {
                    golden.ngrid[dim] = read_size();
                }
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "nplane") {
                golden.nplane = read_size_list(golden.nrank);
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "npt_loc") {
                if (current == nullptr) {
                    return false;
                }
                current->npt_loc = read_size();
            } else if (key == "rho") {
                if (current == nullptr) {
                    return false;
                }
                current->rho = read_double_list(read_size());
            } else if (key == "exc") {
                if (current == nullptr) {
                    return false;
                }
                current->exc = read_double_list(read_size());
            } else if (key == "vxc") {
                if (current == nullptr) {
                    return false;
                }
                current->vxc = read_double_list(read_size());
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    if (golden.nrank == 0 || golden.ranks.size() != golden.nrank) {
        return false;
    }
    for (const GoldenRank& rank : golden.ranks) {
        if (rank.rho.size() != rank.npt_loc || rank.exc.size() != rank.npt_loc ||
            rank.vxc.size() != rank.npt_loc) {
            return false;
        }
    }
    return true;
}

std::string golden_path(const char* name, int nrank) {
    return std::string(ABK_TEST_DATA_DIR) + "/xc/" + name + "_p" + std::to_string(nrank) + ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

// 相对差 max|Δ| / max(1, max|期望|)，与 potential_test 同一判据。
double relative_difference(std::span<const double> actual, std::span<const double> expect,
                           double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double reference = 1.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        largest = std::max(largest, std::abs(actual[index] - expect[index]));
        reference = std::max(reference, std::abs(expect[index]));
    }
    return largest / reference;
}

// --- 硬门 1：C++ == Python（exc / vxc，逐 rank 本地 slab）----------------------------------
void check_golden_case(const char* name, const abk::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    abk::Buffer<double> exc_buf(expected.npt_loc);
    abk::Buffer<double> vxc_buf(expected.npt_loc);

    abk::calc_exc_vxc_pz(std::span<const double>(expected.rho.data(), expected.rho.size()),
                         std::span<double>(exc_buf.data(), exc_buf.size()),
                         std::span<double>(vxc_buf.data(), vxc_buf.size()));

    double largest_exc = 0.0;
    double largest_vxc = 0.0;
    const double exc_difference = relative_difference(
        std::span<const double>(exc_buf.data(), exc_buf.size()),
        std::span<const double>(expected.exc.data(), expected.exc.size()), largest_exc);
    const double vxc_difference = relative_difference(
        std::span<const double>(vxc_buf.data(), vxc_buf.size()),
        std::span<const double>(expected.vxc.data(), expected.vxc.size()), largest_vxc);
    EXPECT_LE(exc_difference, GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）exc 最大绝对差 " << largest_exc;
    EXPECT_LE(vxc_difference, GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）vxc 最大绝对差 " << largest_vxc;

    // 真空格点（rho <= 1e-14）必须**精确**为 0：不是近似，是分支语义。
    for (std::size_t index = 0; index < expected.npt_loc; ++index) {
        if (!(expected.rho[index] > OCCUPIED_RHO_THRESHOLD)) {
            EXPECT_EQ(exc_buf.data()[index], 0.0) << "index=" << index;
            EXPECT_EQ(vxc_buf.data()[index], 0.0) << "index=" << index;
        } else {
            // 占据格点不得被写成 0（分支反向错误会在此暴露）。
            EXPECT_TRUE(exc_buf.data()[index] != 0.0) << "index=" << index;
            EXPECT_TRUE(vxc_buf.data()[index] != 0.0) << "index=" << index;
        }
    }
}

TEST(XcTest, MatchesPythonReference) {
    const abk::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"spread4x3x5", "threshold2x2x4"}) {
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue;
        }
        check_golden_case(name, cd);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 2：解析交换 + PZ 相关闭式（独立转写）逐点核对 -----------------------------------
TEST(XcTest, AnalyticExchangeAndCorrelationClosedForms) {
    // rs 扫描覆盖两支：0.2/0.5/0.8（rs<1 对数支）、1.5/3/8（rs>=1 有理支），避开 rs=1 邻域。
    const std::vector<double> radii{0.2, 0.5, 0.8, 1.5, 3.0, 8.0};
    std::vector<double> rho;
    rho.reserve(radii.size());
    for (const double rs : radii) {
        rho.push_back(3.0 / (4.0 * std::numbers::pi * rs * rs * rs)); // ρ = 3/(4π rs³)
    }
    abk::Buffer<double> exc_buf(rho.size());
    abk::Buffer<double> vxc_buf(rho.size());
    abk::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
                         std::span<double>(exc_buf.data(), exc_buf.size()),
                         std::span<double>(vxc_buf.data(), vxc_buf.size()));

    for (std::size_t index = 0; index < rho.size(); ++index) {
        const double rs = wigner_seitz_radius(rho[index]);
        const double exchange_energy = exchange_energy_analytic(rho[index]);
        const double exchange_potential = exchange_potential_analytic(rho[index]);
        // 解析交换的关系式 vx = (4/3) εx（内核的交换部分必须落在该闭式上）。
        EXPECT_NEAR(exchange_potential, (4.0 / 3.0) * exchange_energy, CLOSED_FORM_TOL);
        // 反解内核的相关部分 = exc - εx、vxc - vx，与 PZ 闭式逐点对照。
        const double correlation_energy = exc_buf.data()[index] - exchange_energy;
        const double correlation_potential = vxc_buf.data()[index] - exchange_potential;
        EXPECT_NEAR(correlation_energy, correlation_energy_reference(rs), CLOSED_FORM_TOL)
            << "rs=" << rs;
        EXPECT_NEAR(correlation_potential, correlation_potential_reference(rs), CLOSED_FORM_TOL)
            << "rs=" << rs;
    }
}

// --- 硬门 3：v = ε - (rs/3)dε/drs（只消费内核输出，不依赖闭式转写）------------------------
TEST(XcTest, PotentialIsEnergyMinusRsOverThreeDerivative) {
    // 交换与相关都满足该恒等式（εx ∝ rs⁻¹ ⇒ vx = 4εx/3），故独立验证 exc/vxc 的组合。
    const std::vector<double> radii{0.2, 0.5, 0.8, 1.5, 3.0, 8.0};
    for (const double rs : radii) {
        const double step = 1e-4 * rs; // 中心差分步长（相对 1e-4，误差 O(step²)）
        const std::vector<double> shells{
            3.0 / (4.0 * std::numbers::pi * (rs - step) * (rs - step) * (rs - step)),
            3.0 / (4.0 * std::numbers::pi * rs * rs * rs),
            3.0 / (4.0 * std::numbers::pi * (rs + step) * (rs + step) * (rs + step))};
        abk::Buffer<double> exc_buf(shells.size());
        abk::Buffer<double> vxc_buf(shells.size());
        abk::calc_exc_vxc_pz(std::span<const double>(shells.data(), shells.size()),
                             std::span<double>(exc_buf.data(), exc_buf.size()),
                             std::span<double>(vxc_buf.data(), vxc_buf.size()));
        const double derivative = (exc_buf.data()[2] - exc_buf.data()[0]) / (2.0 * step); // dε/drs
        const double expected = exc_buf.data()[1] - (rs / 3.0) * derivative;
        EXPECT_NEAR(vxc_buf.data()[1], expected, 1e-7) << "rs=" << rs;
    }
}

// --- 硬门 4：rs = 1 两支交界（PZ 拟合只有 ~3e-5 的近似连续，不是 1e-12）-------------------
TEST(XcTest, BranchSelectionAtRsOne) {
    const double critical_rho = 3.0 / (4.0 * std::numbers::pi); // rs = 1 对应的密度
    // 两侧取 1±3e-12 的密度偏移（对数/有理两支各一侧），避开 1 ulp 量级的 cbrt 舍入。
    const std::vector<double> rho{critical_rho * (1.0 + 3e-12), critical_rho,
                                  critical_rho * (1.0 - 3e-12)};
    abk::Buffer<double> exc_buf(rho.size());
    abk::Buffer<double> vxc_buf(rho.size());
    abk::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
                         std::span<double>(exc_buf.data(), exc_buf.size()),
                         std::span<double>(vxc_buf.data(), vxc_buf.size()));

    ASSERT_LT(wigner_seitz_radius(rho[0]), 1.0) << "rs<1 侧（对数支）";
    ASSERT_GE(wigner_seitz_radius(rho[1]), 1.0) << "rs>=1 侧（有理支）";
    ASSERT_GE(wigner_seitz_radius(rho[2]), 1.0);

    // 提取相关部分：εc = exc - εx、vc = vxc - vx（εx/vx 解析）。
    auto correlation = [&](std::size_t index) {
        return std::pair<double, double>{
            exc_buf.data()[index] - exchange_energy_analytic(rho[index]),
            vxc_buf.data()[index] - exchange_potential_analytic(rho[index])};
    };
    const auto below_one = correlation(0); // rs < 1（对数支）极限
    const auto above_one = correlation(2); // rs > 1（有理支）极限

    // 两支在 rs=1 处的跳变 = 两个闭式在 rs=1 的差（PZ81 拟合本身不严格连续，~3e-5）。
    const double exc_discontinuity_reference =
        (PZ_B + PZ_D) - PZ_GAMMA / (1.0 + PZ_BETA1 + PZ_BETA2);
    const double vxc_discontinuity_reference =
        (PZ_B - PZ_A / 3.0 + (2.0 * PZ_D - PZ_C) / 3.0) - correlation_potential_reference(1.0);
    EXPECT_NEAR(below_one.first - above_one.first, exc_discontinuity_reference, GOLDEN_TOL)
        << "rs=1 两侧 εc 差与闭式差不再一致 ⇒ 分支判据或常量错";
    EXPECT_NEAR(below_one.second - above_one.second, vxc_discontinuity_reference, GOLDEN_TOL)
        << "rs=1 两侧 vc 差与闭式差不再一致 ⇒ 分支判据或 vc 闭式错";
    // 记录拟合的固有跳变（~3e-5），证明"连续"只是近似——不得用放宽容差掩盖。
    EXPECT_GT(std::abs(exc_discontinuity_reference), 1e-6);
    EXPECT_LT(std::abs(exc_discontinuity_reference), 1e-4);
    // rs = 1 精确点走 rs >= 1 支：与 rs > 1 侧同支，故二者相差仅 ~1e-11（密度偏移的线性项）。
    EXPECT_NEAR(correlation(1).first, above_one.first, 1e-9);
    EXPECT_NEAR(correlation(1).second, above_one.second, 1e-9);
}

// --- 硬门 5：真空阈值（0 / denormal / 1e-14 本身 → 0；nextafter 上侧 → 非 0）-------------
TEST(XcTest, VacuumThresholdIsExclusive) {
    const double above = std::nextafter(OCCUPIED_RHO_THRESHOLD, 1.0);
    const double below = std::nextafter(OCCUPIED_RHO_THRESHOLD, 0.0);
    const std::vector<double> rho{0.0, 5e-324, 1e-300, below, OCCUPIED_RHO_THRESHOLD, above};
    abk::Buffer<double> exc_buf(rho.size());
    abk::Buffer<double> vxc_buf(rho.size());
    abk::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
                         std::span<double>(exc_buf.data(), exc_buf.size()),
                         std::span<double>(vxc_buf.data(), vxc_buf.size()));

    for (std::size_t index = 0; index < 5; ++index) {
        EXPECT_EQ(exc_buf.data()[index], 0.0) << "rho=" << rho[index];
        EXPECT_EQ(vxc_buf.data()[index], 0.0) << "rho=" << rho[index];
    }
    // 阈值上侧：rs ≈ 2.9e4（远超 rs>=1 支的适用范围但仍有限），必须是非 0 的有限值。
    EXPECT_NE(exc_buf.data()[5], 0.0);
    EXPECT_NE(vxc_buf.data()[5], 0.0);
    EXPECT_TRUE(std::isfinite(exc_buf.data()[5]));
    EXPECT_TRUE(std::isfinite(vxc_buf.data()[5]));
    EXPECT_GT(exc_buf.data()[5], -0.001) << "大 rs 的 εc 应趋于 0⁻";
}

// --- 硬门 6：逐格点局部性（无通信）+ 输出缓冲复用（ADR-0019）------------------------------
TEST(XcTest, ElementwiseLocalityAndBufferReuse) {
    const std::vector<double> full{0.0, 1e-14, 1e-3, 0.1,   3.0 / (4.0 * std::numbers::pi),
                                   0.5, 1.0,   1e3,  2e-14, 0.02};
    abk::Buffer<double> exc_full(full.size());
    abk::Buffer<double> vxc_full(full.size());
    abk::Buffer<double> exc_part(full.size());
    abk::Buffer<double> vxc_part(full.size());

    abk::calc_exc_vxc_pz(std::span<const double>(full.data(), full.size()),
                         std::span<double>(exc_full.data(), exc_full.size()),
                         std::span<double>(vxc_full.data(), vxc_full.size()));

    // 同一个元素单独算（本 rank 本地、无邻居效应）必须与整段一致：逐格点、无通信。
    for (std::size_t index = 0; index < full.size(); ++index) {
        abk::calc_exc_vxc_pz(std::span<const double>(full.data() + index, 1),
                             std::span<double>(exc_part.data() + index, 1),
                             std::span<double>(vxc_part.data() + index, 1));
        EXPECT_EQ(exc_part.data()[index], exc_full.data()[index]) << "index=" << index;
        EXPECT_EQ(vxc_part.data()[index], vxc_full.data()[index]) << "index=" << index;
    }

    // 输出缓冲复用：重复调用逐位相同，且只写调用方给的 span（外部哨兵不被改写）。
    std::vector<double> exc_storage(full.size() + 2, -12345.0);
    std::vector<double> vxc_storage(full.size() + 2, -12345.0);
    const std::span<double> exc_span(exc_storage.data() + 1, full.size());
    const std::span<double> vxc_span(vxc_storage.data() + 1, full.size());
    for (int repeat = 0; repeat < 3; ++repeat) {
        abk::calc_exc_vxc_pz(std::span<const double>(full.data(), full.size()), exc_span, vxc_span);
        for (std::size_t index = 0; index < full.size(); ++index) {
            EXPECT_EQ(exc_span[index], exc_full.data()[index]) << "index=" << index;
            EXPECT_EQ(vxc_span[index], vxc_full.data()[index]) << "index=" << index;
        }
    }
    EXPECT_EQ(exc_storage.front(), -12345.0);
    EXPECT_EQ(exc_storage.back(), -12345.0);
    EXPECT_EQ(vxc_storage.front(), -12345.0);
    EXPECT_EQ(vxc_storage.back(), -12345.0);
}

// --- 硬门 7：空 slab（本 rank 无格点）不崩、不写 -------------------------------------------
TEST(XcTest, EmptySlabIsNoOp) {
    abk::calc_exc_vxc_pz(std::span<const double>{}, std::span<double>{}, std::span<double>{});
    SUCCEED();
}

} // namespace
