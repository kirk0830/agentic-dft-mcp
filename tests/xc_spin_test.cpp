#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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

#include "adm/core/buffer.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/potential.h"

// BL-spin-01 的门（对应 Python `adm.scf.potential.calc_exc_vxc_lda_spin`）：
//   1. 同源 golden：`calc_exc_vxc_spin(2, …)` 对 Python ctypes libxc（同一 libxc.so.15 7.2.1）
//      生成的 exc/vxc_up/vxc_down 基准（逐点 elementwise，只允许末位差）。
//   2. nspin=1 超集：同一内核在 nspin=1 时与 calc_exc_vxc_libxc **逐位**相同（非极化回归不变）。
//   3. 自旋物理锚点：ζ=0 退化到非极化、ζ=±1 的 PZ81 全极化闭式（独立转写）、上下势不对称、
//      总密度真空掩码（含单通道低于阈值、总密度高于阈值的情形）。
//   4. 运行期校验：非法 nspin / 尺寸不符 → std::invalid_argument，**不 abort**
//      （libxc 对 nspin ∉ {1,2} 直接 assert 中止；nspin=2 配 np 长数组则越界，两者都不可恢复）。
//
// 布局：interleaved rho/vrho（[up0, down0, up1, down1, …]），与 libxc nspin=2 契约一致；
// 内核逐格点、无通信，故 golden 按 rank 存，各 rank 只算自己的 slab。

namespace {

//: 同源对拍判据（跨构建，ADR-0050 A1.2 / ADR-0051 D5）：C++ 侧 libxc 是 conda **源码构建**，
//: Python 侧 golden 由另一份构建生成 ⇒「同一 ``libxc.so.15`` ⇒ 逐位相同」的前提对跨构建
//: 不成立，判据用 house norm 相对界。本机两端同一个 7.2.1 二进制实测逐位相同（rel = 0）；
//: 1e-13（≈450 ulp）只为吸收另一份构建的
//: 超越函数求值差，仍比用错泛函/错单位的 O(1e-2..1e0) 偏离小 11 个数量级以上。
constexpr double LIBXC_GOLDEN_TOL = 1e-13;
//: ζ=0 退化判据：nspin=1 与 nspin=2 是 libxc 内**不同求值路径**（自旋标度 vs 直接）。本机实测
//: house norm 相对差 <= 3.0e-17（绝对 <= 2.2e-16）；跨构建时两条路径的舍入各自漂移，故取
//: 1e-13（≈450 ulp，实测值 3000 倍余量）。用同一量级而不是 array_equal。
constexpr double ZETA_ZERO_TOL = 1e-13;
//: ζ=0 对**非极化 PZ81 闭式**（不经 libxc 非极化路径）的判据：一侧是 libxc 内部求值、另一侧是
//: 本文件的 log/sqrt 展开 ⇒ 两侧 libm 都随构建变。本机实测绝对差 <= 4.4e-16（值 O(0.1..1)）；
//: 取 1e-12（~250 倍余量），仍能抓住换参路径错误（那会到 1e-2 量级）。
constexpr double ZERO_POLARIZATION_CLOSED_TOL = 1e-12;
//: PZ81 全极化闭式的独立转写判据：libxc 的 ζ 插值端点与本闭式的实测相对差
//: <= 1.1e-11（rs=8，仅来自 libxc 内部求值路径）；rs <= 3 时 <= 6.4e-13。
constexpr double POLARIZED_CLOSED_FORM_TOL = 1e-10;
//: 交换常数的独立转写：ε_x = -(3/4)(3/π)^{1/3} ρ^{1/3}。
constexpr double EXCHANGE_PREFACTOR = -0.73855876638202234;
//: 真空判据（与内核/ Python 逐字一致）：总密度 ρ_up + ρ_down > 1e-14 才占据。
constexpr double OCCUPIED_RHO_THRESHOLD = 1e-14;

// PZ81 对 Ceperley-Alder 均匀电子气相关能的参数化（Hartree，e²=1），两套常数在这里**独立
// 转写**（第二份阅读文献闭式），用于交叉验证内核；内核侧的权威基准仍是 Python golden。
constexpr double PZ_A = 0.0311;
constexpr double PZ_B = -0.048;
constexpr double PZ_C = 0.0020;
constexpr double PZ_D = -0.0116;
constexpr double PZ_BETA1 = 1.0529;
constexpr double PZ_BETA2 = 0.3334;
constexpr double PZ_GAMMA = -0.1423;
// 全极化（ζ = ±1）参数集（PZ81 Table I 的 polarized 行）。
constexpr double PZ_POLARIZED_A = 0.01555;
constexpr double PZ_POLARIZED_B = -0.0269;
constexpr double PZ_POLARIZED_C = 0.0007;
constexpr double PZ_POLARIZED_D = -0.0048;
constexpr double PZ_POLARIZED_BETA1 = 1.3981;
constexpr double PZ_POLARIZED_BETA2 = 0.2611;
constexpr double PZ_POLARIZED_GAMMA = -0.0843;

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

//: 相关能闭式（非极化）：rs < 1 对数支、rs >= 1 有理支。
double correlation_energy_reference(double rs) {
    if (rs < 1.0) {
        const double rs_logarithm = std::log(rs);
        return PZ_A * rs_logarithm + PZ_B + PZ_C * rs * rs_logarithm + PZ_D * rs;
    }
    const double rs_root = std::sqrt(rs);
    return PZ_GAMMA / (1.0 + PZ_BETA1 * rs_root + PZ_BETA2 * rs);
}

//: 相关能闭式（全极化 ζ = ±1）：同一函数形式，换 PZ81 polarized 参数集。
double correlation_energy_polarized(double rs) {
    if (rs < 1.0) {
        const double rs_logarithm = std::log(rs);
        return PZ_POLARIZED_A * rs_logarithm + PZ_POLARIZED_B + PZ_POLARIZED_C * rs * rs_logarithm +
               PZ_POLARIZED_D * rs;
    }
    const double rs_root = std::sqrt(rs);
    return PZ_POLARIZED_GAMMA / (1.0 + PZ_POLARIZED_BETA1 * rs_root + PZ_POLARIZED_BETA2 * rs);
}

//: 相关势闭式 v_c = ε_c − (rs/3) dε_c/drs（非极化）。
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

//: 相关势闭式（全极化 ζ = ±1）。
double correlation_potential_polarized(double rs) {
    if (rs < 1.0) {
        const double rs_logarithm = std::log(rs);
        return PZ_POLARIZED_A * rs_logarithm + (PZ_POLARIZED_B - PZ_POLARIZED_A / 3.0) +
               (2.0 / 3.0) * PZ_POLARIZED_C * rs * rs_logarithm +
               (2.0 * PZ_POLARIZED_D - PZ_POLARIZED_C) / 3.0 * rs;
    }
    const double rs_root = std::sqrt(rs);
    const double denominator = 1.0 + PZ_POLARIZED_BETA1 * rs_root + PZ_POLARIZED_BETA2 * rs;
    const double numerator =
        1.0 + (7.0 / 6.0) * PZ_POLARIZED_BETA1 * rs_root + (4.0 / 3.0) * PZ_POLARIZED_BETA2 * rs;
    return (PZ_POLARIZED_GAMMA / denominator) * numerator / denominator;
}

// --- 同源基准（tools/gen_xc_spin_golden.py 生成，tests/data/xc_spin）------------------------
struct GoldenRank {
    std::size_t npt_loc = 0;
    std::vector<double> rho_up;
    std::vector<double> rho_down;
    std::vector<double> exc;
    std::vector<double> vxc_up;
    std::vector<double> vxc_down;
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
                const std::size_t rank_index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), rank_index + 1));
                current = &golden.ranks[rank_index];
            } else if (key == "npt_loc") {
                if (current == nullptr) {
                    return false;
                }
                current->npt_loc = read_size();
            } else if (key == "rho_up" || key == "rho_down" || key == "exc" || key == "vxc_up" ||
                       key == "vxc_down") {
                if (current == nullptr) {
                    return false;
                }
                const std::vector<double> values = read_double_list(read_size());
                if (key == "rho_up") {
                    current->rho_up = values;
                } else if (key == "rho_down") {
                    current->rho_down = values;
                } else if (key == "exc") {
                    current->exc = values;
                } else if (key == "vxc_up") {
                    current->vxc_up = values;
                } else {
                    current->vxc_down = values;
                }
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
        const std::size_t count = rank.npt_loc;
        if (rank.rho_up.size() != count || rank.rho_down.size() != count ||
            rank.exc.size() != count || rank.vxc_up.size() != count ||
            rank.vxc_down.size() != count) {
            return false;
        }
    }
    return true;
}

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/xc_spin/" + name + "_spin_p" + std::to_string(nrank) +
           ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

// 相对差 max|Δ| / max(1, max|期望|)，与 xc_test / potential_test 同一判据。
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

//: 两个自旋通道 → libxc 的格点交错布局（[up0, down0, up1, down1, …]）。
std::vector<double> interleave_spins(std::span<const double> spin_up,
                                     std::span<const double> spin_down) {
    std::vector<double> interleaved(spin_up.size() * 2);
    for (std::size_t index = 0; index < spin_up.size(); ++index) {
        interleaved[2 * index] = spin_up[index];
        interleaved[2 * index + 1] = spin_down[index];
    }
    return interleaved;
}

// --- 门 1：C++ libxc nspin=2 == Python libxc nspin=2（逐 rank 本地 slab）---------------------
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    const std::size_t point_count = expected.npt_loc;
    const std::vector<double> density =
        interleave_spins(std::span<const double>(expected.rho_up.data(), point_count),
                         std::span<const double>(expected.rho_down.data(), point_count));
    adm::Buffer<double> exc_buf(point_count);
    adm::Buffer<double> derivative_buf(2 * point_count);

    adm::calc_exc_vxc_spin(2, std::span<const double>(density.data(), density.size()),
                           std::span<double>(exc_buf.data(), exc_buf.size()),
                           std::span<double>(derivative_buf.data(), derivative_buf.size()));

    std::vector<double> derivative_up(point_count);
    std::vector<double> derivative_down(point_count);
    for (std::size_t index = 0; index < point_count; ++index) {
        derivative_up[index] = derivative_buf.data()[2 * index];
        derivative_down[index] = derivative_buf.data()[2 * index + 1];
    }

    double largest_exc = 0.0;
    double largest_up = 0.0;
    double largest_down = 0.0;
    const double exc_difference =
        relative_difference(std::span<const double>(exc_buf.data(), point_count),
                            std::span<const double>(expected.exc.data(), point_count), largest_exc);
    const double up_difference = relative_difference(
        std::span<const double>(derivative_up.data(), point_count),
        std::span<const double>(expected.vxc_up.data(), point_count), largest_up);
    const double down_difference = relative_difference(
        std::span<const double>(derivative_down.data(), point_count),
        std::span<const double>(expected.vxc_down.data(), point_count), largest_down);
    EXPECT_LE(exc_difference, LIBXC_GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）exc 最大绝对差 " << largest_exc;
    EXPECT_LE(up_difference, LIBXC_GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）vxc_up 最大绝对差 " << largest_up;
    EXPECT_LE(down_difference, LIBXC_GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）vxc_down 最大绝对差 " << largest_down;

    // 真空（总密度 <= 1e-14）必须**精确**为 0；占据点不得被掩码成 0。
    double local_vacuum = 0.0;
    double local_occupied = 0.0;
    double local_asymmetric = 0.0;
    for (std::size_t index = 0; index < point_count; ++index) {
        const double total = expected.rho_up[index] + expected.rho_down[index];
        if (!(total > OCCUPIED_RHO_THRESHOLD)) {
            local_vacuum += 1.0;
            EXPECT_EQ(exc_buf.data()[index], 0.0) << "index=" << index;
            EXPECT_EQ(derivative_up[index], 0.0) << "index=" << index;
            EXPECT_EQ(derivative_down[index], 0.0) << "index=" << index;
            continue;
        }
        local_occupied += 1.0;
        EXPECT_TRUE(std::isfinite(exc_buf.data()[index])) << "index=" << index;
        EXPECT_TRUE(std::isfinite(derivative_up[index])) << "index=" << index;
        EXPECT_TRUE(std::isfinite(derivative_down[index])) << "index=" << index;
        // 上下势不对称：同一格点上 ρ_up ≠ ρ_down（且都非零）时两个势必须不同（非平凡自旋物理）。
        if (expected.rho_up[index] != expected.rho_down[index]) {
            local_asymmetric += 1.0;
            EXPECT_NE(derivative_up[index], derivative_down[index]) << "index=" << index;
        }
    }
    // 真空/占据/不对称点按 z-slab 落在不同 rank：全局计数才有意义。
    double global_vacuum = 0.0;
    double global_occupied = 0.0;
    double global_asymmetric = 0.0;
    adm::allreduce(cd, &local_vacuum, &global_vacuum, 1);
    adm::allreduce(cd, &local_occupied, &global_occupied, 1);
    adm::allreduce(cd, &local_asymmetric, &global_asymmetric, 1);
    EXPECT_GT(global_vacuum, 0.0) << "基准必须覆盖真空点";
    EXPECT_GT(global_occupied, 0.0) << "基准必须覆盖占据点";
    EXPECT_GT(global_asymmetric, 0.0) << "基准必须覆盖上下密度不等的格点";
}

TEST(XcSpinTest, MatchesPythonGolden) {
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

// --- 门 2：nspin=1 时与 calc_exc_vxc_libxc 逐位相同（超集，不引入第二套物理）----------------
TEST(XcSpinTest, UnpolarizedChannelIsBitwiseIdenticalToLibxcKernel) {
    const std::vector<double> density{0.0,
                                      5e-324,
                                      OCCUPIED_RHO_THRESHOLD,
                                      std::nextafter(OCCUPIED_RHO_THRESHOLD, 1.0),
                                      1e-3,
                                      0.1,
                                      3.0 / (4.0 * std::numbers::pi),
                                      0.5,
                                      1e3,
                                      std::numeric_limits<double>::quiet_NaN()};
    const std::size_t point_count = density.size();
    adm::Buffer<double> exc_reference(point_count);
    adm::Buffer<double> vxc_reference(point_count);
    adm::Buffer<double> exc_spin(point_count);
    adm::Buffer<double> derivative_spin(point_count);

    adm::calc_exc_vxc_libxc(std::span<const double>(density.data(), point_count),
                            std::span<double>(exc_reference.data(), point_count),
                            std::span<double>(vxc_reference.data(), point_count));
    adm::calc_exc_vxc_spin(1, std::span<const double>(density.data(), point_count),
                           std::span<double>(exc_spin.data(), point_count),
                           std::span<double>(derivative_spin.data(), point_count));

    for (std::size_t index = 0; index < point_count; ++index) {
        EXPECT_EQ(exc_spin.data()[index], exc_reference.data()[index]) << "index=" << index;
        EXPECT_EQ(derivative_spin.data()[index], vxc_reference.data()[index]) << "index=" << index;
    }
}

// --- 门 3a：ζ = 0（ρ_up = ρ_down = ρ/2）退化到非极化 ---------------------------------------
TEST(XcSpinTest, DegeneratesToUnpolarizedAtZeroPolarization) {
    const std::vector<double> density{0.0,
                                      OCCUPIED_RHO_THRESHOLD,
                                      std::nextafter(OCCUPIED_RHO_THRESHOLD, 1.0),
                                      1e-6,
                                      1e-3,
                                      0.1,
                                      3.0 / (4.0 * std::numbers::pi),
                                      0.5,
                                      1.0,
                                      10.0,
                                      1e3};
    const std::size_t point_count = density.size();
    std::vector<double> spin_up(point_count);
    std::vector<double> spin_down(point_count);
    for (std::size_t index = 0; index < point_count; ++index) {
        spin_up[index] = 0.5 * density[index];
        spin_down[index] = density[index] - spin_up[index];
    }
    const std::vector<double> interleaved =
        interleave_spins(std::span<const double>(spin_up.data(), point_count),
                         std::span<const double>(spin_down.data(), point_count));
    adm::Buffer<double> exc_spin(point_count);
    adm::Buffer<double> derivative_spin(2 * point_count);
    adm::Buffer<double> exc_reference(point_count);
    adm::Buffer<double> vxc_reference(point_count);

    adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                           std::span<double>(exc_spin.data(), point_count),
                           std::span<double>(derivative_spin.data(), 2 * point_count));
    adm::calc_exc_vxc_libxc(std::span<const double>(density.data(), point_count),
                            std::span<double>(exc_reference.data(), point_count),
                            std::span<double>(vxc_reference.data(), point_count));

    double largest = 0.0;
    double largest_up = 0.0;
    double largest_down = 0.0;
    EXPECT_LE(relative_difference(std::span<const double>(exc_spin.data(), point_count),
                                  std::span<const double>(exc_reference.data(), point_count),
                                  largest),
              ZETA_ZERO_TOL)
        << "ζ=0 的 exc 不再退化到非极化；最大绝对差 " << largest;
    std::vector<double> derivative_up(point_count);
    std::vector<double> derivative_down(point_count);
    for (std::size_t index = 0; index < point_count; ++index) {
        derivative_up[index] = derivative_spin.data()[2 * index];
        derivative_down[index] = derivative_spin.data()[2 * index + 1];
    }
    EXPECT_LE(relative_difference(std::span<const double>(derivative_up.data(), point_count),
                                  std::span<const double>(vxc_reference.data(), point_count),
                                  largest_up),
              ZETA_ZERO_TOL)
        << "ζ=0 的 vxc_up 不再退化到非极化；最大绝对差 " << largest_up;
    EXPECT_LE(relative_difference(std::span<const double>(derivative_down.data(), point_count),
                                  std::span<const double>(vxc_reference.data(), point_count),
                                  largest_down),
              ZETA_ZERO_TOL)
        << "ζ=0 的 vxc_down 不再退化到非极化；最大绝对差 " << largest_down;
}

// --- 门 3a'：ζ=0 的另一条独立证据 —— 两通道各取 ρ/2 时等于非极化 PZ81 闭式（不经过 libxc
// 非极化路径）
TEST(XcSpinTest, ZeroPolarizationMatchesUnpolarizedPz81ClosedForm) {
    // rs 覆盖相关能闭式的两支：rs < 1（对数支）与 rs >= 1（有理支）。
    const std::vector<double> radii{0.2, 0.5, 0.8, 1.5, 3.0, 8.0};
    const std::size_t point_count = radii.size();
    std::vector<double> density(point_count);
    for (std::size_t index = 0; index < point_count; ++index) {
        density[index] = 3.0 / (4.0 * std::numbers::pi * std::pow(radii[index], 3));
    }
    std::vector<double> spin_up(point_count);
    std::vector<double> spin_down(point_count);
    for (std::size_t index = 0; index < point_count; ++index) {
        spin_up[index] = 0.5 * density[index];
        spin_down[index] = density[index] - spin_up[index];
    }
    const std::vector<double> interleaved =
        interleave_spins(std::span<const double>(spin_up.data(), point_count),
                         std::span<const double>(spin_down.data(), point_count));
    adm::Buffer<double> exc_buf(point_count);
    adm::Buffer<double> derivative_buf(2 * point_count);
    adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                           std::span<double>(exc_buf.data(), point_count),
                           std::span<double>(derivative_buf.data(), 2 * point_count));

    for (std::size_t index = 0; index < point_count; ++index) {
        const double rs = radii[index];
        EXPECT_NEAR(rs, wigner_seitz_radius(density[index]), 1e-13) << "index=" << index;
        const double expected_exc =
            exchange_energy_analytic(density[index]) + correlation_energy_reference(rs);
        const double expected_vxc =
            exchange_potential_analytic(density[index]) + correlation_potential_reference(rs);
        EXPECT_NEAR(exc_buf.data()[index], expected_exc,
                    ZERO_POLARIZATION_CLOSED_TOL * std::max(1.0, std::abs(expected_exc)))
            << "rs=" << rs;
        // ζ=0 时两通道势相等，且都等于非极化势。
        EXPECT_NEAR(derivative_buf.data()[2 * index], expected_vxc,
                    ZERO_POLARIZATION_CLOSED_TOL * std::max(1.0, std::abs(expected_vxc)))
            << "rs=" << rs;
        EXPECT_NEAR(derivative_buf.data()[2 * index + 1], expected_vxc,
                    ZERO_POLARIZATION_CLOSED_TOL * std::max(1.0, std::abs(expected_vxc)))
            << "rs=" << rs;
    }
}

// --- 门 3b：ζ = ±1 全极化 == 交换自旋标度 + PZ81 全极化相关闭式 ----------------------------
TEST(XcSpinTest, FullPolarizationMatchesPz81PolarizedClosedForm) {
    // rs <= 3：闭式与 libxc ζ 插值端点的实测相对差 <= 6.4e-13（rs=8 时为 1.1e-11，
    // 那是 libxc 内部求值路径，不作为本仓库的判决点）。
    const std::vector<double> radii{0.2, 0.5, 0.8, 1.5, 3.0};
    const std::size_t point_count = radii.size();
    std::vector<double> density(point_count);
    std::vector<double> zeros(point_count, 0.0);
    for (std::size_t index = 0; index < point_count; ++index) {
        density[index] = 3.0 / (4.0 * std::numbers::pi * std::pow(radii[index], 3));
    }
    // ζ = +1：ρ_down = 0；ζ = −1：ρ_up = 0。
    const std::vector<double> interleaved_up =
        interleave_spins(std::span<const double>(density.data(), point_count),
                         std::span<const double>(zeros.data(), point_count));
    const std::vector<double> interleaved_down =
        interleave_spins(std::span<const double>(zeros.data(), point_count),
                         std::span<const double>(density.data(), point_count));

    for (int sign : {1, -1}) {
        const std::vector<double>& interleaved = sign == 1 ? interleaved_up : interleaved_down;
        adm::Buffer<double> exc_buf(point_count);
        adm::Buffer<double> derivative_buf(2 * point_count);
        adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                               std::span<double>(exc_buf.data(), point_count),
                               std::span<double>(derivative_buf.data(), 2 * point_count));
        for (std::size_t index = 0; index < point_count; ++index) {
            const double rs = radii[index];
            // 交换自旋标度：全极化交换 = 2^{1/3}·εx_unpol(ρ)，势 = (4/3)·该值。
            const double exchange_energy =
                std::cbrt(2.0) * exchange_energy_analytic(density[index]);
            const double exchange_potential =
                std::cbrt(2.0) * exchange_potential_analytic(density[index]);
            const double expected_exc = exchange_energy + correlation_energy_polarized(rs);
            const double expected_majority =
                exchange_potential + correlation_potential_polarized(rs);
            EXPECT_NEAR(exc_buf.data()[index], expected_exc,
                        POLARIZED_CLOSED_FORM_TOL * std::max(1.0, std::abs(expected_exc)))
                << "rs=" << rs << " sign=" << sign;
            const std::size_t majority = sign == 1 ? 2 * index : 2 * index + 1;
            const std::size_t minority = sign == 1 ? 2 * index + 1 : 2 * index;
            EXPECT_NEAR(derivative_buf.data()[majority], expected_majority,
                        POLARIZED_CLOSED_FORM_TOL * std::max(1.0, std::abs(expected_majority)))
                << "rs=" << rs << " sign=" << sign;
            // 少数自旋通道的势没有这么简单的闭式（ζ 插值端点导数），但必须有限且明显**高于**
            // 多数通道：交换贡献 -> 0（ρ_σ = 0，自旋标度里 2ρ_σ 也 -> 0），相关贡献有限；
            // 实测上下势差在 rs ∈ [0.2, 3] 上 >= 0.14（见下方阈值 1e-3 的余量）。
            EXPECT_TRUE(std::isfinite(derivative_buf.data()[minority])) << "rs=" << rs;
            EXPECT_LT(derivative_buf.data()[majority], derivative_buf.data()[minority] - 1e-3)
                << "rs=" << rs << " sign=" << sign;
        }
    }
}

// --- 门 3c：上下势的方向（多数自旋的 XC 势更负，交换主导）----------------------------------
TEST(XcSpinTest, PotentialAsymmetryFollowsMajoritySpin) {
    const std::vector<std::pair<double, double>> densities{{0.1, 0.05}, {0.4, 0.1}, {0.05, 0.2}};
    for (const auto& entry : densities) {
        const std::vector<double> interleaved = interleave_spins(
            std::span<const double>(&entry.first, 1), std::span<const double>(&entry.second, 1));
        double exc_value = 0.0;
        std::array<double, 2> derivative{};
        adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                               std::span<double>(&exc_value, 1),
                               std::span<double>(derivative.data(), derivative.size()));
        EXPECT_TRUE(std::isfinite(exc_value));
        EXPECT_NE(derivative[0], derivative[1]);
        if (entry.first > entry.second) {
            EXPECT_LT(derivative[0], derivative[1])
                << "ρ_up > ρ_down 时多数自旋势应更负（交换主导）";
        } else {
            EXPECT_GT(derivative[0], derivative[1])
                << "ρ_up < ρ_down 时多数自旋势应更负（交换主导）";
        }
    }
}

// --- 门 3d：真空掩码按**总密度**（不是每自旋）-----------------------------------------------
TEST(XcSpinTest, VacuumMaskUsesTotalDensity) {
    struct Case {
        double spin_up;
        double spin_down;
        bool occupied;
    };
    const std::vector<Case> cases{
        {0.0, 0.0, false},
        {5e-324, 0.0, false},
        {OCCUPIED_RHO_THRESHOLD, 0.0, false},
        {0.0, OCCUPIED_RHO_THRESHOLD, false},
        {0.5 * OCCUPIED_RHO_THRESHOLD, 0.5 * OCCUPIED_RHO_THRESHOLD, false},
        {std::numeric_limits<double>::quiet_NaN(), 0.3, false}, // 总密度 NaN -> 真空
        {std::nextafter(OCCUPIED_RHO_THRESHOLD, 1.0), 0.0, true},
        {0.0, std::nextafter(OCCUPIED_RHO_THRESHOLD, 1.0), true},
        {1e-15, 0.5, true}, // 单通道远低于阈值，但总密度高 -> 必须照算（不是每自旋掩码）
        {0.5, 1e-15, true},
    };
    const std::size_t point_count = cases.size();
    std::vector<double> spin_up(point_count);
    std::vector<double> spin_down(point_count);
    for (std::size_t index = 0; index < point_count; ++index) {
        spin_up[index] = cases[index].spin_up;
        spin_down[index] = cases[index].spin_down;
    }
    const std::vector<double> interleaved =
        interleave_spins(std::span<const double>(spin_up.data(), point_count),
                         std::span<const double>(spin_down.data(), point_count));
    adm::Buffer<double> exc_buf(point_count);
    adm::Buffer<double> derivative_buf(2 * point_count);
    adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                           std::span<double>(exc_buf.data(), point_count),
                           std::span<double>(derivative_buf.data(), 2 * point_count));

    for (std::size_t index = 0; index < point_count; ++index) {
        if (!cases[index].occupied) {
            EXPECT_EQ(exc_buf.data()[index], 0.0) << "index=" << index;
            EXPECT_EQ(derivative_buf.data()[2 * index], 0.0) << "index=" << index;
            EXPECT_EQ(derivative_buf.data()[2 * index + 1], 0.0) << "index=" << index;
            continue;
        }
        EXPECT_NE(exc_buf.data()[index], 0.0) << "index=" << index;
        EXPECT_TRUE(std::isfinite(exc_buf.data()[index])) << "index=" << index;
        EXPECT_TRUE(std::isfinite(derivative_buf.data()[2 * index])) << "index=" << index;
        EXPECT_TRUE(std::isfinite(derivative_buf.data()[2 * index + 1])) << "index=" << index;
    }
}

// --- 门 4：运行期 nspin / 尺寸校验（不 abort）------------------------------------------------
TEST(XcSpinTest, RejectsInvalidNspinAndSizesWithoutAborting) {
    const std::size_t point_count = 4;
    // nspin=3 的尺寸按契约给足：唯一的问题是 nspin 本身（libxc 会直接 assert 中止）。
    std::vector<double> density(3 * point_count, 0.2);
    std::vector<double> exc(point_count, 0.0);
    std::vector<double> derivative(3 * point_count, 0.0);
    for (const int invalid_nspin : {0, 3, -1, 4}) {
        EXPECT_THROW(adm::calc_exc_vxc_spin(
                         invalid_nspin, std::span<const double>(density.data(), density.size()),
                         std::span<double>(exc.data(), exc.size()),
                         std::span<double>(derivative.data(), derivative.size())),
                     std::invalid_argument)
            << "nspin=" << invalid_nspin;
    }

    // BL-gga-01 的已知 abort 场景：nspin=2 却传 np 长的数组（libxc 越界读写）。
    std::vector<double> unpolarized_density(point_count, 0.2);
    std::vector<double> unpolarized_derivative(point_count, 0.0);
    EXPECT_THROW(
        adm::calc_exc_vxc_spin(2, std::span<const double>(unpolarized_density.data(), point_count),
                               std::span<double>(exc.data(), point_count),
                               std::span<double>(unpolarized_derivative.data(), point_count)),
        std::invalid_argument);
    // 势数组长度错（np 而非 2np）：同样拒绝。
    std::vector<double> polarized_density(2 * point_count, 0.2);
    EXPECT_THROW(adm::calc_exc_vxc_spin(
                     2, std::span<const double>(polarized_density.data(), 2 * point_count),
                     std::span<double>(exc.data(), point_count),
                     std::span<double>(unpolarized_derivative.data(), point_count)),
                 std::invalid_argument);
    // 合法尺寸不得抛（nspin=1 / 2 各一次）。
    EXPECT_NO_THROW(
        adm::calc_exc_vxc_spin(1, std::span<const double>(unpolarized_density.data(), point_count),
                               std::span<double>(exc.data(), point_count),
                               std::span<double>(unpolarized_derivative.data(), point_count)));
    std::vector<double> polarized_derivative(2 * point_count, 0.0);
    EXPECT_NO_THROW(adm::calc_exc_vxc_spin(
        2, std::span<const double>(polarized_density.data(), 2 * point_count),
        std::span<double>(exc.data(), point_count),
        std::span<double>(polarized_derivative.data(), 2 * point_count)));

    // 尺寸**自洽**的非法 nspin：rho/vrho = nspin·npt、exc = npt，尺寸校验放行 ⇒
    // 唯一拦截点是 xc_func_init 之前的 nspin 白名单。移除白名单后 libxc init 会对
    // nspin ∉ {1,2} assert 中止进程（exit 134），本用例以「不 abort + 抛 invalid_argument」
    // 独立钉住白名单（nspin=0 的零长通道与 nspin=4 的满尺寸通道都被尺寸校验放行）。
    constexpr std::size_t CONSISTENT_POINTS = 4;
    for (const int invalid_nspin : {3, 0, 4}) {
        const std::size_t channels = static_cast<std::size_t>(invalid_nspin);
        std::vector<double> consistent_density(channels * CONSISTENT_POINTS, 0.2);
        std::vector<double> consistent_exc(CONSISTENT_POINTS, 0.0);
        std::vector<double> consistent_derivative(channels * CONSISTENT_POINTS, 0.0);
        EXPECT_THROW(
            adm::calc_exc_vxc_spin(
                invalid_nspin,
                std::span<const double>(consistent_density.data(), consistent_density.size()),
                std::span<double>(consistent_exc.data(), consistent_exc.size()),
                std::span<double>(consistent_derivative.data(), consistent_derivative.size())),
            std::invalid_argument)
            << "尺寸自洽的非法 nspin=" << invalid_nspin << " 必须在 init 前拒绝";
    }
    // nspin=-1 同样由白名单拒绝（尺寸无法「自洽」：nspin·npt 在 size_t 下溢出，白名单
    // 先于尺寸校验命中）。
    EXPECT_THROW(adm::calc_exc_vxc_spin(-1, std::span<const double>(density.data(), density.size()),
                                        std::span<double>(exc.data(), exc.size()),
                                        std::span<double>(derivative.data(), derivative.size())),
                 std::invalid_argument);
}

// --- 门 5：逐点局部性（跨块无状态）+ 输出缓冲复用（ADR-0019）--------------------------------
TEST(XcSpinTest, ElementwiseLocalityAndBufferReuse) {
    // 300 点 > LIBXC_BLOCK_POINTS(256)：跨块边界。自旋劈分与 golden 生成器同一模式。
    constexpr std::size_t POINT_COUNT = 300;
    std::vector<double> spin_up(POINT_COUNT);
    std::vector<double> spin_down(POINT_COUNT);
    const std::array<double, 8> polarization{0.0, 1.0, -1.0, 0.5, -0.75, 0.25, 0.9, -0.1};
    for (std::size_t index = 0; index < POINT_COUNT; ++index) {
        const double density = 1e-3 * static_cast<double>(1 + index % 97);
        const double relative_spin = polarization[index % polarization.size()];
        spin_up[index] = 0.5 * density * (1.0 + relative_spin);
        spin_down[index] = density - spin_up[index];
    }
    const std::vector<double> interleaved =
        interleave_spins(std::span<const double>(spin_up.data(), POINT_COUNT),
                         std::span<const double>(spin_down.data(), POINT_COUNT));
    adm::Buffer<double> exc_full(POINT_COUNT);
    adm::Buffer<double> derivative_full(2 * POINT_COUNT);
    adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                           std::span<double>(exc_full.data(), POINT_COUNT),
                           std::span<double>(derivative_full.data(), 2 * POINT_COUNT));

    // 单点单独调必须与整段逐位一致：逐点、无跨点状态（含块边界）。
    for (std::size_t index = 0; index < POINT_COUNT; ++index) {
        const std::array<double, 2> single_density{interleaved[2 * index],
                                                   interleaved[2 * index + 1]};
        std::array<double, 1> single_exc{0.0};
        std::array<double, 2> single_derivative{0.0, 0.0};
        adm::calc_exc_vxc_spin(
            2, std::span<const double>(single_density.data(), single_density.size()),
            std::span<double>(single_exc.data(), single_exc.size()),
            std::span<double>(single_derivative.data(), single_derivative.size()));
        EXPECT_EQ(single_exc[0], exc_full.data()[index]) << "index=" << index;
        EXPECT_EQ(single_derivative[0], derivative_full.data()[2 * index]) << "index=" << index;
        EXPECT_EQ(single_derivative[1], derivative_full.data()[2 * index + 1]) << "index=" << index;
    }

    // 输出缓冲跨调用复用：重复调用逐位相同，且哨兵（span 之外）不被改写。
    std::vector<double> exc_storage(POINT_COUNT + 2, -12345.0);
    std::vector<double> derivative_storage(2 * POINT_COUNT + 2, -12345.0);
    const std::span<double> exc_span(exc_storage.data() + 1, POINT_COUNT);
    const std::span<double> derivative_span(derivative_storage.data() + 1, 2 * POINT_COUNT);
    for (int repeat = 0; repeat < 3; ++repeat) {
        adm::calc_exc_vxc_spin(2, std::span<const double>(interleaved.data(), interleaved.size()),
                               exc_span, derivative_span);
        for (std::size_t index = 0; index < POINT_COUNT; ++index) {
            EXPECT_EQ(exc_span[index], exc_full.data()[index]) << "index=" << index;
        }
        for (std::size_t index = 0; index < 2 * POINT_COUNT; ++index) {
            EXPECT_EQ(derivative_span[index], derivative_full.data()[index]) << "index=" << index;
        }
    }
    EXPECT_EQ(exc_storage.front(), -12345.0);
    EXPECT_EQ(exc_storage.back(), -12345.0);
    EXPECT_EQ(derivative_storage.front(), -12345.0);
    EXPECT_EQ(derivative_storage.back(), -12345.0);
}

// --- 门 6：空 slab（本 rank 无格点）不崩、不写 ----------------------------------------------
TEST(XcSpinTest, EmptySlabIsNoOp) {
    adm::calc_exc_vxc_spin(1, std::span<const double>{}, std::span<double>{}, std::span<double>{});
    adm::calc_exc_vxc_spin(2, std::span<const double>{}, std::span<double>{}, std::span<double>{});
    SUCCEED();
}

} // namespace
