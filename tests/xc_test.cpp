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

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/potential.h"

namespace {

//: 对 Python 参考（calc_exc_vxc_lda_pz）的判据：相对差 <= 1e-12（任务卡硬门）。
constexpr double GOLDEN_TOL = 1e-12;
//: 相关能/势的闭式（PZ1981 独立转写）判据：只差舍入路径。
constexpr double CLOSED_FORM_TOL = 1e-14;
//: 真空判据（与 Python/内核逐字一致）：rho > 1e-14 才算占据。
constexpr double OCCUPIED_RHO_THRESHOLD = 1e-14;

//: PZ1981 对 Ceperley-Alder 均匀电子气的拟合常数（与 python/adm/scf/potential.py 一致）。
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
    return std::string(ADM_TEST_DATA_DIR) + "/xc/" + name + "_p" + std::to_string(nrank) + ".txt";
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
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    adm::Buffer<double> exc_buf(expected.npt_loc);
    adm::Buffer<double> vxc_buf(expected.npt_loc);

    adm::calc_exc_vxc_pz(std::span<const double>(expected.rho.data(), expected.rho.size()),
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
    const adm::CommunicationDomain cd;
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
    adm::Buffer<double> exc_buf(rho.size());
    adm::Buffer<double> vxc_buf(rho.size());
    adm::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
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
        adm::Buffer<double> exc_buf(shells.size());
        adm::Buffer<double> vxc_buf(shells.size());
        adm::calc_exc_vxc_pz(std::span<const double>(shells.data(), shells.size()),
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
    adm::Buffer<double> exc_buf(rho.size());
    adm::Buffer<double> vxc_buf(rho.size());
    adm::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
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
    adm::Buffer<double> exc_buf(rho.size());
    adm::Buffer<double> vxc_buf(rho.size());
    adm::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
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
    adm::Buffer<double> exc_full(full.size());
    adm::Buffer<double> vxc_full(full.size());
    adm::Buffer<double> exc_part(full.size());
    adm::Buffer<double> vxc_part(full.size());

    adm::calc_exc_vxc_pz(std::span<const double>(full.data(), full.size()),
                         std::span<double>(exc_full.data(), exc_full.size()),
                         std::span<double>(vxc_full.data(), vxc_full.size()));

    // 同一个元素单独算（本 rank 本地、无邻居效应）必须与整段一致：逐格点、无通信。
    for (std::size_t index = 0; index < full.size(); ++index) {
        adm::calc_exc_vxc_pz(std::span<const double>(full.data() + index, 1),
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
        adm::calc_exc_vxc_pz(std::span<const double>(full.data(), full.size()), exc_span, vxc_span);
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
    adm::calc_exc_vxc_pz(std::span<const double>{}, std::span<double>{}, std::span<double>{});
    SUCCEED();
}

// === libxc 接入管线（BL-gga-01 / ADR-0031）：同一 LDA 场的 C 库来源 ==========================
//
// 三条硬门：① C++ libxc == Python libxc（同源 5.2.3，判据 LIBXC_GOLDEN_TOL）
//           ② C++ libxc == C++ 硬编码 PZ（同一 PZ81 参数化，判据 LIBXC_PZ_TOL）
//           ③ 锚点/阈值/逐点局部性/缓冲复用（libxc 路径自己的分支语义）。
//
// **前提勘误（ADR-0050 A1.2 / ADR-0051 D5）**：原判据的前提是「C++ 与 Python 调同一个
// ``libxc.so.9`` ⇒ 逐点逐位相同（留 1e-15）」。该前提已失效：C++ 侧是 conda **源码构建**的
// libxc 5.2.3（ADR-0051 D5），Python 侧 golden 由另一份构建生成 ⇒ 两侧 libm/向量化不同，
// 逐位相同不再有保证。故判据一律改为 house norm 相对界 ``max|Δ| / max(1, max|expect|)``。
// **这是跨构建差异、不是归约序差异 ⇒ serial 与 MPI 档同值**（A1.2 第三条账，不接
// ``adm_test::select_tol`` 分档）。

//: 同源对拍判据（跨构建）。本机（conda 源码构建 + 已入库 golden）实测**逐位相同**（rel = 0），
//: 故 1e-13（≈450 ulp）只为吸收另一份 libxc 构建的超越函数求值差（1 ulp = 2.2e-16；相关能链
//: 十余次 log/cbrt ⇒ 预算 ~数十 ulp），仍比「用错泛函 id / 错单位」的 O(1e-2..1e0) 偏离小 11 个
//: 数量级以上。
constexpr double LIBXC_GOLDEN_TOL = 1e-13;
//: libxc 的 LDA_X+LDA_C_PZ 与硬编码 PZ81 是**同一参数化**，只差浮点求值路径：本机实测 house
//: norm 相对差 <= 2.0e-16（绝对 <= 8.9e-16）。跨构建时两侧 libm 都变 ⇒ 取 1e-12（~4500 ulp，
//: 实测值的 5000 倍余量）。用错泛函（如 LDA_C_PZ_MOD=10）或错单位会远超这条线。
constexpr double LIBXC_PZ_TOL = 1e-12;
//: 同进程内「单点 vs 整段」局部性判据：两侧是同一二进制、同一输入，只可能因 libxc 内部跨点
//: 状态而不同（那是 O(1) 偏离）；本机实测差 = 0。按 house norm 给 1e-13 是为不把 future libxc
//: 对长度 1 与长度 N 分别向量化的差异钉成失败（原为逐位 ``EXPECT_EQ``，见 ADR-0050 A1.2）。
constexpr double LIBXC_LOCALITY_TOL = 1e-13;

void check_libxc_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    const std::size_t npt_loc = expected.npt_loc;
    adm::Buffer<double> exc_buf(npt_loc);
    adm::Buffer<double> vxc_buf(npt_loc);
    adm::Buffer<double> pz_exc_buf(npt_loc);
    adm::Buffer<double> pz_vxc_buf(npt_loc);
    const std::span<const double> rho(expected.rho.data(), expected.rho.size());

    adm::calc_exc_vxc_libxc(rho, std::span<double>(exc_buf.data(), npt_loc),
                            std::span<double>(vxc_buf.data(), npt_loc));
    adm::calc_exc_vxc_pz(rho, std::span<double>(pz_exc_buf.data(), npt_loc),
                         std::span<double>(pz_vxc_buf.data(), npt_loc));

    // 硬门 ①：C++ libxc == Python libxc（基准 reference 为 python_calc_exc_vxc_lda_libxc）。
    double largest_exc = 0.0;
    double largest_vxc = 0.0;
    const double exc_difference = relative_difference(
        std::span<const double>(exc_buf.data(), npt_loc),
        std::span<const double>(expected.exc.data(), expected.exc.size()), largest_exc);
    const double vxc_difference = relative_difference(
        std::span<const double>(vxc_buf.data(), npt_loc),
        std::span<const double>(expected.vxc.data(), expected.vxc.size()), largest_vxc);
    EXPECT_LE(exc_difference, LIBXC_GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）libxc exc 最大绝对差 " << largest_exc;
    EXPECT_LE(vxc_difference, LIBXC_GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）libxc vxc 最大绝对差 " << largest_vxc;

    // 硬门 ②：C++ libxc == C++ 硬编码 PZ（同一 ρ、同一泛函，来源不同）。
    double largest_pz_exc = 0.0;
    double largest_pz_vxc = 0.0;
    const double pz_exc_difference =
        relative_difference(std::span<const double>(exc_buf.data(), npt_loc),
                            std::span<const double>(pz_exc_buf.data(), npt_loc), largest_pz_exc);
    const double pz_vxc_difference =
        relative_difference(std::span<const double>(vxc_buf.data(), npt_loc),
                            std::span<const double>(pz_vxc_buf.data(), npt_loc), largest_pz_vxc);
    EXPECT_LE(pz_exc_difference, LIBXC_PZ_TOL)
        << name << "（P=" << cd.size() << "）libxc vs PZ exc 最大绝对差 " << largest_pz_exc;
    EXPECT_LE(pz_vxc_difference, LIBXC_PZ_TOL)
        << name << "（P=" << cd.size() << "）libxc vs PZ vxc 最大绝对差 " << largest_pz_vxc;
    EXPECT_LE(pz_exc_difference, GOLDEN_TOL) << "任务卡硬门 1e-12（松口径，同上一事实）";

    // 真空格点（ρ <= 1e-14）两条路径都必须**精确**为 0（分支语义，不是近似）。
    for (std::size_t index = 0; index < npt_loc; ++index) {
        if (!(expected.rho[index] > OCCUPIED_RHO_THRESHOLD)) {
            EXPECT_EQ(exc_buf.data()[index], 0.0) << "index=" << index;
            EXPECT_EQ(vxc_buf.data()[index], 0.0) << "index=" << index;
            EXPECT_EQ(pz_exc_buf.data()[index], 0.0) << "index=" << index;
        }
    }
}

TEST(XcTest, LibxcMatchesPythonLibxcAndHardcodedPz) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"spread4x3x5_libxc", "threshold2x2x4_libxc"}) {
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue;
        }
        check_libxc_golden_case(name, cd);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 libxc 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 8：rs = 1 两支交界（libxc 走同一 PZ81 拟合 ⇒ 跳变与硬编码逐位同量级）-------------
TEST(XcTest, LibxcBranchSelectionAtRsOne) {
    const double critical_rho = 3.0 / (4.0 * std::numbers::pi); // rs = 1 对应的密度
    const std::vector<double> rho{critical_rho * (1.0 + 3e-12), critical_rho,
                                  critical_rho * (1.0 - 3e-12)};
    adm::Buffer<double> exc_libxc(rho.size());
    adm::Buffer<double> vxc_libxc(rho.size());
    adm::Buffer<double> exc_pz(rho.size());
    adm::Buffer<double> vxc_pz(rho.size());
    adm::calc_exc_vxc_libxc(std::span<const double>(rho.data(), rho.size()),
                            std::span<double>(exc_libxc.data(), exc_libxc.size()),
                            std::span<double>(vxc_libxc.data(), vxc_libxc.size()));
    adm::calc_exc_vxc_pz(std::span<const double>(rho.data(), rho.size()),
                         std::span<double>(exc_pz.data(), exc_pz.size()),
                         std::span<double>(vxc_pz.data(), vxc_pz.size()));

    const double libxc_branch_change = exc_libxc.data()[0] - exc_libxc.data()[2];
    const double pz_branch_change = exc_pz.data()[0] - exc_pz.data()[2];
    // 两条路径的支间跳变必须一致（同拟合），且量级就是 PZ81 固有的 ~3e-5（不得被容差掩盖）。
    // 实测：两侧跳变 3.206638e-05，差 = 0。
    EXPECT_NEAR(libxc_branch_change, pz_branch_change, LIBXC_PZ_TOL)
        << "libxc 与硬编码在 rs=1 的支间跳变不一致";
    EXPECT_GT(std::abs(libxc_branch_change), 1e-6) << "跳变消失 ⇒ 分支判据或泛函 id 疑似错";
    EXPECT_LT(std::abs(libxc_branch_change), 1e-4);
}

// --- 硬门 9：libxc 路径的真空阈值（含 0/denormal/阈值本身/NaN）与阈值上侧 ----------------
TEST(XcTest, LibxcVacuumThresholdIsExclusive) {
    const double above = std::nextafter(OCCUPIED_RHO_THRESHOLD, 1.0);
    const double invalid_density = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> rho{
        0.0, 5e-324, 1e-300, -1.0, OCCUPIED_RHO_THRESHOLD, invalid_density, above};
    adm::Buffer<double> exc_buf(rho.size());
    adm::Buffer<double> vxc_buf(rho.size());
    adm::calc_exc_vxc_libxc(std::span<const double>(rho.data(), rho.size()),
                            std::span<double>(exc_buf.data(), exc_buf.size()),
                            std::span<double>(vxc_buf.data(), vxc_buf.size()));
    for (std::size_t index = 0; index < 6; ++index) {
        EXPECT_EQ(exc_buf.data()[index], 0.0) << "rho=" << rho[index];
        EXPECT_EQ(vxc_buf.data()[index], 0.0) << "rho=" << rho[index];
    }
    // 阈值上侧（rs ≈ 2.9e4）：必须有限、非 0、为负——掩码不能把 libxc 的阈值放大到吃掉它。
    EXPECT_TRUE(std::isfinite(exc_buf.data()[6]) && std::isfinite(vxc_buf.data()[6]));
    EXPECT_LT(exc_buf.data()[6], 0.0);
    EXPECT_LT(vxc_buf.data()[6], 0.0);
    // 阈值邻域（1e-14, 2e-14]：libxc 的 LDA_X 若被误设 dens_threshold=1e-14 会在这里丢交换能，
    // 与硬编码的差会跳到 ~1.6e-5；本内核关掉 libxc 掩码，故必须仍落在同泛函判据内。
    const std::vector<double> neighbourhood{above, 1.1e-14, 1.5e-14, 2e-14, 4e-14};
    const std::size_t near_count = neighbourhood.size();
    adm::Buffer<double> near_libxc_exc(near_count);
    adm::Buffer<double> near_libxc_vxc(near_count);
    adm::Buffer<double> near_pz_exc(near_count);
    adm::Buffer<double> near_pz_vxc(near_count);
    const std::span<const double> near_rho(neighbourhood.data(), near_count);
    adm::calc_exc_vxc_libxc(near_rho, std::span<double>(near_libxc_exc.data(), near_count),
                            std::span<double>(near_libxc_vxc.data(), near_count));
    adm::calc_exc_vxc_pz(near_rho, std::span<double>(near_pz_exc.data(), near_count),
                         std::span<double>(near_pz_vxc.data(), near_count));
    for (std::size_t index = 0; index < near_count; ++index) {
        EXPECT_NEAR(near_libxc_exc.data()[index], near_pz_exc.data()[index], LIBXC_PZ_TOL)
            << "rho=" << neighbourhood[index] << " 阈值邻域的交换能疑似被 libxc 掩码吃掉";
        EXPECT_NEAR(near_libxc_vxc.data()[index], near_pz_vxc.data()[index], LIBXC_PZ_TOL)
            << "rho=" << neighbourhood[index];
    }
}

// --- 硬门 10：libxc 路径逐点局部性（分块无跨点状态）+ 输出缓冲复用（ADR-0019）--------------
TEST(XcTest, LibxcElementwiseLocalityAndBufferReuse) {
    const std::vector<double> full{0.0,   1e-14, 1e-3, 0.1,   3.0 / (4.0 * std::numbers::pi),
                                   0.5,   1.0,   1e3,  2e-14, 0.02,
                                   1e-13, 7.5};
    adm::Buffer<double> exc_full(full.size());
    adm::Buffer<double> vxc_full(full.size());
    adm::Buffer<double> exc_part(full.size());
    adm::Buffer<double> vxc_part(full.size());

    adm::calc_exc_vxc_libxc(std::span<const double>(full.data(), full.size()),
                            std::span<double>(exc_full.data(), exc_full.size()),
                            std::span<double>(vxc_full.data(), vxc_full.size()));

    // 单点单独调（libxc 内部按块循环的边界情形）必须与整段一致：逐点、无跨点状态。
    for (std::size_t index = 0; index < full.size(); ++index) {
        adm::calc_exc_vxc_libxc(std::span<const double>(full.data() + index, 1),
                                std::span<double>(exc_part.data() + index, 1),
                                std::span<double>(vxc_part.data() + index, 1));
        EXPECT_NEAR(exc_part.data()[index], exc_full.data()[index],
                    LIBXC_LOCALITY_TOL * std::max(1.0, std::abs(exc_full.data()[index])))
            << "index=" << index;
        EXPECT_NEAR(vxc_part.data()[index], vxc_full.data()[index],
                    LIBXC_LOCALITY_TOL * std::max(1.0, std::abs(vxc_full.data()[index])))
            << "index=" << index;
    }

    // 跨块边界（内核按栈缓冲分块调 libxc）：远多于一块的长 slab 上与逐点结果必须逐位一致。
    std::vector<double> long_rho(769);
    for (std::size_t index = 0; index < long_rho.size(); ++index) {
        long_rho[index] = 1e-3 * static_cast<double>(1 + index % 97);
    }
    adm::Buffer<double> long_exc(long_rho.size());
    adm::Buffer<double> long_vxc(long_rho.size());
    adm::calc_exc_vxc_libxc(std::span<const double>(long_rho.data(), long_rho.size()),
                            std::span<double>(long_exc.data(), long_exc.size()),
                            std::span<double>(long_vxc.data(), long_vxc.size()));
    for (std::size_t index = 0; index < long_rho.size(); ++index) {
        const double single_rho = long_rho[index];
        adm::Buffer<double> single_exc(1);
        adm::Buffer<double> single_vxc(1);
        adm::calc_exc_vxc_libxc(std::span<const double>(&single_rho, 1),
                                std::span<double>(single_exc.data(), 1),
                                std::span<double>(single_vxc.data(), 1));
        ASSERT_EQ(single_exc.data()[0], long_exc.data()[index]) << "index=" << index;
        ASSERT_EQ(single_vxc.data()[0], long_vxc.data()[index]) << "index=" << index;
    }

    // 输出缓冲跨调用复用：重复调用逐位相同，且哨兵（span 之外）不被改写。
    std::vector<double> exc_storage(full.size() + 2, -12345.0);
    std::vector<double> vxc_storage(full.size() + 2, -12345.0);
    const std::span<double> exc_span(exc_storage.data() + 1, full.size());
    const std::span<double> vxc_span(vxc_storage.data() + 1, full.size());
    for (int repeat = 0; repeat < 3; ++repeat) {
        adm::calc_exc_vxc_libxc(std::span<const double>(full.data(), full.size()), exc_span,
                                vxc_span);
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

// --- 硬门 11：libxc 路径空 slab 不崩（本 rank 无格点时不调 libxc、不写）-------------------
TEST(XcTest, LibxcEmptySlabIsNoOp) {
    adm::calc_exc_vxc_libxc(std::span<const double>{}, std::span<double>{}, std::span<double>{});
    SUCCEED();
}

} // namespace
