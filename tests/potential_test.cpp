#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/potential.h"

namespace {

using Complex = std::complex<double>;

// ADR-0079 D3：校验函数收 caller-owned 工作区（测试侧临时分配）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

//: 对 Python 参考的判据（matmul/einsum 的求和路径不同，非逐位）。
constexpr double GOLDEN_TOL = 1e-12;
//: 解析参考（立方 cell 的 |G|²=(2π/a)²(h²+k²+l²)、单 G 的 4πρ/|G|²）判据。
constexpr double ANALYTIC_TOL = 1e-12;

// --- 对 Python 参考的基准数据（golden，tools/gen_vh_golden.py 生成）-------------------
struct GoldenRank {
    std::size_t ng = 0;
    std::vector<std::int32_t> g_index_fft;
    std::vector<std::int32_t> miller; // [3*ng] 有符号整数指标 (h,k,l)
    std::vector<double> g_cart;       // [3*ng]
    std::vector<double> g_squared;    // [ng]
    std::vector<double> kinetic;      // [ng]
    std::vector<Complex> rho_g;       // [ng]
    std::vector<Complex> vh_g;        // [ng]
};

struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::vector<std::size_t> stick_len;
    std::vector<std::int32_t> stick_columns;
    std::vector<std::int32_t> owner;
    std::vector<std::size_t> nplane;
    double cell[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double cutoff = 0.0;
    double reciprocal[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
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
    auto read_int = [&read_token]() { return static_cast<std::int32_t>(std::stol(read_token())); };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_double_into = [&read_double](double* target, std::size_t count) {
        for (std::size_t index = 0; index < count; ++index) {
            target[index] = read_double();
        }
    };
    auto read_int_list = [&read_int](std::size_t count) {
        std::vector<std::int32_t> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_int();
        }
        return values;
    };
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
    auto read_complex_list = [&read_double](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = read_double();
            const double imaginary = read_double();
            values[index] = Complex(real, imaginary);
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
                golden.ngrid_x = read_size();
                golden.ngrid_y = read_size();
                golden.ngrid_z = read_size();
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "ns_total") {
                golden.ns_total = read_size();
            } else if (key == "stick_len") {
                golden.stick_len = read_size_list(golden.ns_total);
            } else if (key == "stick_columns") {
                golden.stick_columns = read_int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = read_int_list(golden.ns_total);
            } else if (key == "nplane") {
                golden.nplane = read_size_list(golden.nrank);
            } else if (key == "cell") {
                read_double_into(golden.cell, 9);
            } else if (key == "cutoff") {
                golden.cutoff = read_double();
            } else if (key == "reciprocal") {
                read_double_into(golden.reciprocal, 9);
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                current->ng = read_size();
            } else if (key == "g_index_fft") {
                if (current == nullptr) {
                    return false;
                }
                current->g_index_fft = read_int_list(read_size());
            } else if (key == "miller") {
                if (current == nullptr) {
                    return false;
                }
                current->miller = read_int_list(read_size());
            } else if (key == "g_cart") {
                if (current == nullptr) {
                    return false;
                }
                current->g_cart = read_double_list(read_size());
            } else if (key == "g_squared") {
                if (current == nullptr) {
                    return false;
                }
                current->g_squared = read_double_list(read_size());
            } else if (key == "kinetic") {
                if (current == nullptr) {
                    return false;
                }
                current->kinetic = read_double_list(read_size());
            } else if (key == "rho_g") {
                if (current == nullptr) {
                    return false;
                }
                current->rho_g = read_complex_list(read_size());
            } else if (key == "vh_g") {
                if (current == nullptr) {
                    return false;
                }
                current->vh_g = read_complex_list(read_size());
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
        if (rank.g_index_fft.size() != rank.ng || rank.miller.size() != rank.ng * 3 ||
            rank.g_cart.size() != rank.ng * 3 || rank.g_squared.size() != rank.ng ||
            rank.kinetic.size() != rank.ng || rank.rho_g.size() != rank.ng ||
            rank.vh_g.size() != rank.ng) {
            return false;
        }
    }
    return true;
}

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/vh/" + name + "_p" + std::to_string(nrank) + ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

adm::FftGridRankPartition make_partition(const Golden& golden, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(golden.stick_len, golden.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

// 本 rank 的 T003 映射：只装索引（Miller 指标 + 本地系数序），物理量由被测 free function 算。
adm::PlanewaveParallelMapping mapping_of(const GoldenRank& rank) {
    adm::PlanewaveParallelMapping map;
    if (rank.ng == 0) {
        return map; // 零系数 rank：T003 空映射（nk == 0）
    }
    map.nk = 1;
    map.ngmax = rank.ng;
    map.ng_per_k.assign(1, rank.ng);
    map.g_miller_index = rank.miller;
    map.g_index_fft = rank.g_index_fft;
    map.g_index_glb.assign(rank.ng, 0);
    map.g_index_grid.assign(rank.ng, 0);
    return map;
}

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

// 复数按分量比较（实部与虚部分别取相对差，判定用较大者）。
double relative_difference_complex(std::span<const Complex> actual, std::span<const Complex> expect,
                                   double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double reference = 1.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        largest = std::max(largest, std::abs(actual[index].real() - expect[index].real()));
        largest = std::max(largest, std::abs(actual[index].imag() - expect[index].imag()));
        reference = std::max(reference, std::abs(expect[index]));
    }
    return largest / reference;
}

// --- 硬门 1：C++ == Python（g_cart / |G|² / 动能对角 / vh）--------------------------------
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const adm::FftGridRankPartition part = make_partition(golden, cd);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_EQ(part.stick_owner, golden.owner) << name << " 划分与 Python 参考不一致";
    ASSERT_EQ(part.nplane_per_rank, golden.nplane) << name << " z-slab 切段与 Python 参考不一致";

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    ASSERT_EQ(expected.ng, part.ng_local);

    const adm::PlanewaveParallelMapping map = mapping_of(expected);
    ASSERT_TRUE(adm::is_mapping_valid(map));
    ASSERT_TRUE(adm::mapping_fits_partition(map, part));

    const std::size_t ng = expected.ng;
    adm::Buffer<double> g_cart_buf(3 * ng);
    adm::Buffer<double> g_squared_buf(ng);
    adm::Buffer<double> kinetic_buf(ng);
    adm::Buffer<Complex> vh_buf(ng);

    adm::calc_g_squared_kinetic(map, std::span<const double, 9>(golden.reciprocal),
                                std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));

    double largest_cart = 0.0;
    double largest_squared = 0.0;
    double largest_kinetic = 0.0;
    const double cart_difference = relative_difference(
        std::span<const double>(g_cart_buf.data(), g_cart_buf.size()),
        std::span<const double>(expected.g_cart.data(), expected.g_cart.size()), largest_cart);
    const double squared_difference = relative_difference(
        std::span<const double>(g_squared_buf.data(), g_squared_buf.size()),
        std::span<const double>(expected.g_squared.data(), expected.g_squared.size()),
        largest_squared);
    const double kinetic_difference = relative_difference(
        std::span<const double>(kinetic_buf.data(), kinetic_buf.size()),
        std::span<const double>(expected.kinetic.data(), expected.kinetic.size()), largest_kinetic);
    EXPECT_LE(cart_difference, GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）g_cart 最大绝对差 " << largest_cart;
    EXPECT_LE(squared_difference, GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）|G|² 最大绝对差 " << largest_squared;
    EXPECT_LE(kinetic_difference, GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）kinetic 最大绝对差 " << largest_kinetic;

    // Hartree 势：直接消费上面的 |G|²（真实调用链），对照 Python calc_vhartree。
    adm::calc_vhartree(std::span<const Complex>(expected.rho_g.data(), expected.rho_g.size()),
                       std::span<const double>(g_squared_buf.data(), g_squared_buf.size()),
                       std::span<Complex>(vh_buf.data(), vh_buf.size()));
    double largest_vh = 0.0;
    const double vh_difference = relative_difference_complex(
        std::span<const Complex>(vh_buf.data(), vh_buf.size()),
        std::span<const Complex>(expected.vh_g.data(), expected.vh_g.size()), largest_vh);
    EXPECT_LE(vh_difference, GOLDEN_TOL)
        << name << "（P=" << cd.size() << "）vh 最大绝对差 " << largest_vh;
}

TEST(PotentialTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"cubic", "si_fcc", "triclinic"}) {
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

// --- 硬门 2：立方 cell 解析 |G|²=(2π/a)²(h²+k²+l²)、kinetic=|G|²/2（逐 rank 本地独立）----
TEST(PotentialTest, CubicSphereMatchesAnalytic) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("cubic", cd.size());
    if (!load_golden(path, golden)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 cubic 基准文件";
    }
    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    const adm::PlanewaveParallelMapping map = mapping_of(expected);
    const std::size_t ng = expected.ng;
    adm::Buffer<double> g_cart_buf(3 * ng);
    adm::Buffer<double> g_squared_buf(ng);
    adm::Buffer<double> kinetic_buf(ng);

    adm::calc_g_squared_kinetic(map, std::span<const double, 9>(golden.reciprocal),
                                std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));

    // 简单立方 a：b_i = (2π/a)·e_i ⇒ |G|² = (2π/a)²(h²+k²+l²)、g_cart = (2π/a)(h,k,l)。
    const double scale = 2.0 * std::numbers::pi / golden.cell[0];
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double miller_x = static_cast<double>(map.g_miller_index[ig * 3 + 0]);
        const double miller_y = static_cast<double>(map.g_miller_index[ig * 3 + 1]);
        const double miller_z = static_cast<double>(map.g_miller_index[ig * 3 + 2]);
        const double expect_squared =
            scale * scale * (miller_x * miller_x + miller_y * miller_y + miller_z * miller_z);
        EXPECT_LE(std::abs(g_squared_buf.data()[ig] - expect_squared), ANALYTIC_TOL)
            << "ig=" << ig << " 实测 " << g_squared_buf.data()[ig] << " 期望 " << expect_squared;
        EXPECT_LE(std::abs(kinetic_buf.data()[ig] - 0.5 * expect_squared), ANALYTIC_TOL)
            << "ig=" << ig;
        EXPECT_LE(std::abs(g_cart_buf.data()[ig * 3 + 0] - scale * miller_x), ANALYTIC_TOL);
        EXPECT_LE(std::abs(g_cart_buf.data()[ig * 3 + 1] - scale * miller_y), ANALYTIC_TOL);
        EXPECT_LE(std::abs(g_cart_buf.data()[ig * 3 + 2] - scale * miller_z), ANALYTIC_TOL);
        // 球内判据自洽：动能不超截断（Γ 球、无 k 偏移）。
        EXPECT_LE(kinetic_buf.data()[ig], golden.cutoff * (1.0 + 1e-12)) << "ig=" << ig;
    }
}

// --- 硬门 3：G=0 分量精确置零（中性化）；非零 G 精确 4πρ/|G|² --------------------------
TEST(PotentialTest, ZeroGCoefficientIsNeutralized) {
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 3;
    map.ng_per_k.assign(1, 3);
    map.g_miller_index = {0, 0, 0, 1, 0, 0, 0, -2, 1};
    map.g_index_glb.assign(3, 0);
    map.g_index_fft.assign(3, 0);
    map.g_index_grid.assign(3, 0);

    // 非正交倒格基本矢：连带验证 g_cart = M @ reciprocal 的分量组合。
    const std::array<double, 9> reciprocal{1.5, 0.25, 0.0, -0.5, 2.0, 0.75, 0.125, -0.25, 1.0};
    adm::Buffer<double> g_cart_buf(9);
    adm::Buffer<double> g_squared_buf(3);
    adm::Buffer<double> kinetic_buf(3);
    adm::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal),
                                std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
    EXPECT_EQ(g_squared_buf.data()[0], 0.0) << "G=0 的 |G|² 必须精确为 0";
    EXPECT_EQ(kinetic_buf.data()[0], 0.0);

    const std::vector<Complex> rho_g{Complex(3.0, 4.0), Complex(1.0, -2.0), Complex(-0.5, 0.25)};
    adm::Buffer<Complex> vh_buf(rho_g.size());
    adm::calc_vhartree(std::span<const Complex>(rho_g.data(), rho_g.size()),
                       std::span<const double>(g_squared_buf.data(), g_squared_buf.size()),
                       std::span<Complex>(vh_buf.data(), vh_buf.size()));

    // G=0：ρ 非零但 vh 必须精确为 0（中性化，不是近似）。
    EXPECT_EQ(vh_buf.data()[0].real(), 0.0);
    EXPECT_EQ(vh_buf.data()[0].imag(), 0.0);
    // 非零 G：vh = 4πρ/|G|²（同一表达式求值顺序，逐位相等）。
    for (std::size_t ig = 1; ig < rho_g.size(); ++ig) {
        const double factor = 4.0 * std::numbers::pi;
        const Complex expect = (factor * rho_g[ig]) / g_squared_buf.data()[ig];
        EXPECT_EQ(vh_buf.data()[ig].real(), expect.real()) << "ig=" << ig;
        EXPECT_EQ(vh_buf.data()[ig].imag(), expect.imag()) << "ig=" << ig;
    }
    // |G|² 由被测函数给出：交叉核对手算值（分量来自 M @ reciprocal）。
    for (std::size_t ig = 0; ig < 3; ++ig) {
        const double miller_x = static_cast<double>(map.g_miller_index[ig * 3 + 0]);
        const double miller_y = static_cast<double>(map.g_miller_index[ig * 3 + 1]);
        const double miller_z = static_cast<double>(map.g_miller_index[ig * 3 + 2]);
        for (std::size_t component = 0; component < 3; ++component) {
            const double expect = miller_x * reciprocal[component] +
                                  miller_y * reciprocal[3 + component] +
                                  miller_z * reciprocal[6 + component];
            EXPECT_NEAR(g_cart_buf.data()[ig * 3 + component], expect, ANALYTIC_TOL) << "ig=" << ig;
        }
    }
}

// --- 硬门 4：尾部 padding 置零（ng_per_k < ngmax 时不携带物理量）-------------------------
TEST(PotentialTest, PaddingEntriesAreZeroed) {
    adm::PlanewaveParallelMapping map;
    map.nk = 2;
    map.ngmax = 3;
    map.ng_per_k = {2, 1};
    map.g_miller_index = {0, 0, 0, 1, 0, 0, 7, 7, 7, 0, 0, 0, 5, 5, 5, 5, 5, 5};
    map.g_index_glb.assign(6, 0);
    map.g_index_fft.assign(6, 0);
    map.g_index_grid.assign(6, 0);

    const std::array<double, 9> reciprocal{2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    adm::Buffer<double> g_cart_buf(3 * map.nk * map.ngmax);
    adm::Buffer<double> g_squared_buf(map.nk * map.ngmax);
    adm::Buffer<double> kinetic_buf(map.nk * map.ngmax);
    std::fill_n(g_cart_buf.data(), g_cart_buf.size(), 123.0);
    std::fill_n(g_squared_buf.data(), g_squared_buf.size(), 123.0);
    std::fill_n(kinetic_buf.data(), kinetic_buf.size(), 123.0);

    adm::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal),
                                std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));

    // 有效项：g2 = |2·(h,k,l)|²。
    EXPECT_EQ(g_squared_buf.data()[0], 0.0);
    EXPECT_EQ(g_squared_buf.data()[1], 4.0);
    EXPECT_EQ(g_squared_buf.data()[4], 0.0);
    // padding 项（ig >= ng_per_k[ik]）必须被清零，不能用上一轮残留值。
    for (const std::size_t padding : {std::size_t{2}, std::size_t{3}, std::size_t{5}}) {
        EXPECT_EQ(g_squared_buf.data()[padding], 0.0) << "padding pos=" << padding;
        EXPECT_EQ(kinetic_buf.data()[padding], 0.0) << "padding pos=" << padding;
        for (std::size_t component = 0; component < 3; ++component) {
            EXPECT_EQ(g_cart_buf.data()[padding * 3 + component], 0.0) << "padding pos=" << padding;
        }
    }
}

// --- 硬门 5：本 rank 无本地系数（T003 空映射 nk=0）时不写任何东西、不崩 -------------------
TEST(PotentialTest, EmptyMapWritesNothing) {
    const adm::PlanewaveParallelMapping map; // nk == 0：本 rank 球内没有系数
    const std::array<double, 9> reciprocal{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    adm::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal), std::span<double>{},
                                std::span<double>{}, std::span<double>{});
    adm::calc_vhartree(std::span<const Complex>{}, std::span<const double>{}, std::span<Complex>{});
    EXPECT_TRUE(adm::is_mapping_valid(map));
}

// --- 硬门 6：输出缓冲调用方复用（ADR-0019）——重复调用逐位相同且不改写缓冲尺寸 -----------
TEST(PotentialTest, OutputBuffersAreReusedAcrossCalls) {
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 4;
    map.ng_per_k.assign(1, 4);
    map.g_miller_index = {0, 0, 0, 1, 1, 0, -1, 0, 2, 2, -1, -1};
    map.g_index_glb.assign(4, 0);
    map.g_index_fft.assign(4, 0);
    map.g_index_grid.assign(4, 0);

    const std::array<double, 9> reciprocal{0.9, 0.1, 0.0, 0.0, 1.1, 0.2, 0.05, 0.0, 1.3};
    adm::Buffer<double> g_cart_buf(12);
    adm::Buffer<double> g_squared_buf(4);
    adm::Buffer<double> kinetic_buf(4);
    adm::Buffer<Complex> vh_buf(4);
    adm::Buffer<double> g_squared_repeat(4);
    adm::Buffer<double> kinetic_repeat(4);
    adm::Buffer<Complex> vh_repeat(4);
    const std::vector<Complex> rho_g{Complex(1.0, 0.5), Complex(-0.25, 0.75), Complex(2.0, -1.0),
                                     Complex(0.0, 1.0)};

    for (int repeat = 0; repeat < 3; ++repeat) {
        adm::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal),
                                    std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                    std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                    std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
        adm::calc_vhartree(std::span<const Complex>(rho_g.data(), rho_g.size()),
                           std::span<const double>(g_squared_buf.data(), g_squared_buf.size()),
                           std::span<Complex>(vh_buf.data(), vh_buf.size()));
        if (repeat == 0) {
            std::copy_n(g_squared_buf.data(), 4, g_squared_repeat.data());
            std::copy_n(kinetic_buf.data(), 4, kinetic_repeat.data());
            std::copy_n(vh_buf.data(), 4, vh_repeat.data());
        }
        for (std::size_t ig = 0; ig < 4; ++ig) {
            EXPECT_EQ(g_squared_buf.data()[ig], g_squared_repeat.data()[ig]) << "ig=" << ig;
            EXPECT_EQ(kinetic_buf.data()[ig], kinetic_repeat.data()[ig]) << "ig=" << ig;
            EXPECT_EQ(vh_buf.data()[ig], vh_repeat.data()[ig]) << "ig=" << ig;
        }
    }
    // 截断之外的系数（球外）不参与计算：这里只需证明输出只落在调用方给的 span 内。
    EXPECT_EQ(g_cart_buf.size(), 12U);
    EXPECT_EQ(vh_buf.size(), rho_g.size());
}

// --- 逐 k G+k 位移场 / |G+k|² / 动能（tools/gen_k_shifted_kinetic_golden.py 生成）---------
struct ShiftedSphere {
    std::size_t ng = 0;
    std::vector<std::int32_t> index;  // [ng] 全局展平网格下标（升序）
    std::vector<std::int32_t> miller; // [3*ng]
    std::vector<double> gk_cart;      // [3*ng] Python gk_cart
    std::vector<double> gk2;          // [ng]
    std::vector<double> kinetic;      // [ng]
};

struct ShiftedCase {
    std::string name;
    std::array<double, 9> reciprocal{};
    double cutoff = 0.0;
    std::array<std::size_t, 3> ngrid = {0, 0, 0};
    std::vector<double> k_cart;              // [3*nk]
    std::vector<std::int32_t> union_columns; // [2*ns]
    std::vector<std::size_t> union_lengths;  // [ns]
    std::vector<ShiftedSphere> spheres;      // [nk]
};

bool read_shifted_marker(std::ifstream& stream, const char* marker) {
    std::string token;
    return static_cast<bool>(stream >> token) && token == marker;
}

bool read_shifted_cases(const std::string& path, std::vector<ShiftedCase>& cases) {
    std::ifstream stream(path);
    if (!stream) {
        return false;
    }
    std::size_t version = 0;
    if (!read_shifted_marker(stream, "version") || !(stream >> version) || version != 1) {
        return false;
    }
    std::size_t case_count = 0;
    if (!read_shifted_marker(stream, "cases") || !(stream >> case_count)) {
        return false;
    }
    cases.assign(case_count, ShiftedCase{});
    for (ShiftedCase& entry : cases) {
        if (!read_shifted_marker(stream, "case") || !(stream >> entry.name) ||
            !read_shifted_marker(stream, "reciprocal")) {
            return false;
        }
        for (double& value : entry.reciprocal) {
            if (!(stream >> value)) {
                return false;
            }
        }
        if (!read_shifted_marker(stream, "cutoff") || !(stream >> entry.cutoff) ||
            !read_shifted_marker(stream, "ngrid")) {
            return false;
        }
        for (std::size_t& axis : entry.ngrid) {
            if (!(stream >> axis)) {
                return false;
            }
        }
        std::size_t nk = 0;
        if (!read_shifted_marker(stream, "nk") || !(stream >> nk) ||
            !read_shifted_marker(stream, "k_cart")) {
            return false;
        }
        entry.k_cart.assign(3 * nk, 0.0);
        for (double& value : entry.k_cart) {
            if (!(stream >> value)) {
                return false;
            }
        }
        std::size_t ns = 0;
        if (!read_shifted_marker(stream, "union") || !(stream >> ns)) {
            return false;
        }
        if (!read_shifted_marker(stream, "union_columns")) {
            return false;
        }
        entry.union_columns.assign(2 * ns, 0);
        for (std::int32_t& value : entry.union_columns) {
            if (!(stream >> value)) {
                return false;
            }
        }
        if (!read_shifted_marker(stream, "union_lengths")) {
            return false;
        }
        entry.union_lengths.assign(ns, 0);
        for (std::size_t& value : entry.union_lengths) {
            if (!(stream >> value)) {
                return false;
            }
        }
        entry.spheres.assign(nk, ShiftedSphere{});
        for (std::size_t ik = 0; ik < nk; ++ik) {
            ShiftedSphere& sphere = entry.spheres[ik];
            std::size_t ik_read = 0;
            if (!read_shifted_marker(stream, "kblock") || !(stream >> ik_read) ||
                !(stream >> sphere.ng) || ik_read != ik) {
                return false;
            }
            sphere.index.assign(sphere.ng, 0);
            sphere.miller.assign(3 * sphere.ng, 0);
            for (std::size_t row = 0; row < sphere.ng; ++row) {
                if (!read_shifted_marker(stream, "row") || !(stream >> sphere.index[row])) {
                    return false;
                }
                for (std::size_t component = 0; component < 3; ++component) {
                    if (!(stream >> sphere.miller[3 * row + component])) {
                        return false;
                    }
                }
            }
            if (!read_shifted_marker(stream, "gk_cart")) {
                return false;
            }
            sphere.gk_cart.assign(3 * sphere.ng, 0.0);
            for (double& value : sphere.gk_cart) {
                if (!(stream >> value)) {
                    return false;
                }
            }
            if (!read_shifted_marker(stream, "gk2")) {
                return false;
            }
            sphere.gk2.assign(sphere.ng, 0.0);
            for (double& value : sphere.gk2) {
                if (!(stream >> value)) {
                    return false;
                }
            }
            if (!read_shifted_marker(stream, "kinetic")) {
                return false;
            }
            sphere.kinetic.assign(sphere.ng, 0.0);
            for (double& value : sphere.kinetic) {
                if (!(stream >> value)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// 每 k 的全局球 map：nk=1、ngmax=ng_k，物理量由被测 free function 算。
adm::PlanewaveParallelMapping sphere_mapping(const ShiftedSphere& sphere) {
    adm::PlanewaveParallelMapping map;
    if (sphere.ng == 0) {
        return map;
    }
    map.nk = 1;
    map.ngmax = sphere.ng;
    map.ng_per_k.assign(1, sphere.ng);
    map.g_miller_index = sphere.miller;
    map.g_index_glb.assign(sphere.ng, 0);
    map.g_index_fft.assign(sphere.ng, 0);
    map.g_index_grid.assign(sphere.ng, 0);
    return map;
}

// 一个 case 的全部 k 装进单个 map（nk>1、ngmax=max ng_k）；padding 行放哨兵指标。
adm::PlanewaveParallelMapping multi_k_mapping(const ShiftedCase& entry, std::size_t& ngmax) {
    ngmax = 0;
    for (const ShiftedSphere& sphere : entry.spheres) {
        ngmax = std::max(ngmax, sphere.ng);
    }
    adm::PlanewaveParallelMapping map;
    map.nk = entry.spheres.size();
    map.ngmax = ngmax;
    map.ng_per_k.assign(map.nk, 0);
    map.g_miller_index.assign(3 * map.nk * ngmax, 777);
    map.g_index_glb.assign(map.nk * ngmax, 0);
    map.g_index_fft.assign(map.nk * ngmax, 0);
    map.g_index_grid.assign(map.nk * ngmax, 0);
    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const ShiftedSphere& sphere = entry.spheres[ik];
        map.ng_per_k[ik] = sphere.ng;
        std::copy_n(sphere.miller.begin(), static_cast<std::ptrdiff_t>(3 * sphere.ng),
                    map.g_miller_index.begin() + static_cast<std::ptrdiff_t>(3 * ik * map.ngmax));
    }
    return map;
}

void expect_shifted_close(double actual, double expected, const std::string& label) {
    EXPECT_LE(std::abs(actual - expected), GOLDEN_TOL * std::max(1.0, std::abs(expected)))
        << label << " 实测 " << actual << " 期望 " << expected;
}

std::vector<ShiftedCase> load_shifted_golden() {
    std::vector<ShiftedCase> cases;
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/k_shifted_kinetic/cases.txt";
    if (!read_shifted_cases(path, cases)) {
        cases.clear();
    }
    return cases;
}

// 硬门 7：每 k 全局球 map 的 G+k / |G+k|² / 动能对 Python gk_cart / gk2 / kinetic（容差）。
TEST(PotentialTest, KShiftedKineticMatchesPythonReference) {
    const std::vector<ShiftedCase> cases = load_shifted_golden();
    ASSERT_EQ(cases.size(), 6U) << "缺少 tests/data/k_shifted_kinetic/cases.txt";
    std::size_t checked_points = 0;
    for (const ShiftedCase& entry : cases) {
        ASSERT_EQ(entry.k_cart.size(), 3U * entry.spheres.size()) << entry.name;
        for (std::size_t ik = 0; ik < entry.spheres.size(); ++ik) {
            const ShiftedSphere& sphere = entry.spheres[ik];
            ASSERT_GT(sphere.ng, 0U) << entry.name;
            const adm::PlanewaveParallelMapping map = sphere_mapping(sphere);
            adm::Buffer<double> shifted_buf(3 * sphere.ng);
            adm::Buffer<double> squared_buf(sphere.ng);
            adm::Buffer<double> kinetic_buf(sphere.ng);
            adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(entry.reciprocal),
                                        std::span<const double>(entry.k_cart.data() + 3 * ik, 3),
                                        std::span<double>(shifted_buf.data(), shifted_buf.size()),
                                        std::span<double>(squared_buf.data(), squared_buf.size()),
                                        std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
            const std::string label = entry.name + " ik=" + std::to_string(ik);
            for (std::size_t ig = 0; ig < sphere.ng; ++ig) {
                for (std::size_t component = 0; component < 3; ++component) {
                    expect_shifted_close(shifted_buf.data()[3 * ig + component],
                                         sphere.gk_cart[3 * ig + component], label);
                }
                expect_shifted_close(squared_buf.data()[ig], sphere.gk2[ig], label);
                expect_shifted_close(kinetic_buf.data()[ig], sphere.kinetic[ig], label);
            }
            checked_points += sphere.ng;
        }
    }
    EXPECT_GT(checked_points, 0U);
}

// 硬门 8：nk>1 的单一 map（k 外、本地 G 连续）逐 k 独立对 Python；padding 精确 0。
TEST(PotentialTest, KShiftedKineticCoversMultipleKPoints) {
    const std::vector<ShiftedCase> cases = load_shifted_golden();
    ASSERT_EQ(cases.size(), 6U) << "缺少 tests/data/k_shifted_kinetic/cases.txt";
    for (const ShiftedCase& entry : cases) {
        ASSERT_GT(entry.spheres.size(), 0U) << entry.name;
        std::size_t ngmax = 0;
        const adm::PlanewaveParallelMapping map = multi_k_mapping(entry, ngmax);
        const std::size_t entry_count = map.nk * map.ngmax;
        adm::Buffer<double> shifted_buf(3 * entry_count);
        adm::Buffer<double> squared_buf(entry_count);
        adm::Buffer<double> kinetic_buf(entry_count);
        adm::calc_k_shifted_kinetic(
            map, std::span<const double, 9>(entry.reciprocal),
            std::span<const double>(entry.k_cart.data(), entry.k_cart.size()),
            std::span<double>(shifted_buf.data(), shifted_buf.size()),
            std::span<double>(squared_buf.data(), squared_buf.size()),
            std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
        for (std::size_t ik = 0; ik < map.nk; ++ik) {
            const ShiftedSphere& sphere = entry.spheres[ik];
            const std::string label = entry.name + " ik=" + std::to_string(ik);
            const std::size_t row = adm::pw_row_offset(map, ik);
            for (std::size_t ig = 0; ig < ngmax; ++ig) {
                const std::size_t position = row + ig;
                if (ig < sphere.ng) {
                    for (std::size_t component = 0; component < 3; ++component) {
                        expect_shifted_close(shifted_buf.data()[3 * position + component],
                                             sphere.gk_cart[3 * ig + component], label);
                    }
                    expect_shifted_close(squared_buf.data()[position], sphere.gk2[ig], label);
                    expect_shifted_close(kinetic_buf.data()[position], sphere.kinetic[ig], label);
                } else {
                    for (std::size_t component = 0; component < 3; ++component) {
                        EXPECT_EQ(shifted_buf.data()[3 * position + component], 0.0) << label;
                    }
                    EXPECT_EQ(squared_buf.data()[position], 0.0) << label;
                    EXPECT_EQ(kinetic_buf.data()[position], 0.0) << label;
                }
            }
        }
    }
}

// 硬门 9：Γ 退化交叉——k_cart=0 时与 calc_g_squared_kinetic 一致（k 偏移推广的锚）。
TEST(PotentialTest, KShiftedKineticReducesToGammaSibling) {
    const std::vector<ShiftedCase> cases = load_shifted_golden();
    ASSERT_EQ(cases.size(), 6U) << "缺少 tests/data/k_shifted_kinetic/cases.txt";
    const ShiftedCase* gamma = nullptr;
    for (const ShiftedCase& entry : cases) {
        if (entry.k_cart.size() == 3 && entry.k_cart[0] == 0.0 && entry.k_cart[1] == 0.0 &&
            entry.k_cart[2] == 0.0) {
            gamma = &entry;
            break;
        }
    }
    ASSERT_NE(gamma, nullptr) << "golden 缺 Γ 点 case";
    ASSERT_EQ(gamma->spheres.size(), 1U);
    const ShiftedSphere& sphere = gamma->spheres[0];
    const adm::PlanewaveParallelMapping map = sphere_mapping(sphere);
    adm::Buffer<double> g_cart_buf(3 * sphere.ng);
    adm::Buffer<double> squared_buf(sphere.ng);
    adm::Buffer<double> kinetic_buf(sphere.ng);
    adm::Buffer<double> shifted_buf(3 * sphere.ng);
    adm::Buffer<double> shifted_squared_buf(sphere.ng);
    adm::Buffer<double> shifted_kinetic_buf(sphere.ng);
    adm::calc_g_squared_kinetic(map, std::span<const double, 9>(gamma->reciprocal),
                                std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                std::span<double>(squared_buf.data(), squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
    adm::calc_k_shifted_kinetic(
        map, std::span<const double, 9>(gamma->reciprocal),
        std::span<const double>(gamma->k_cart.data(), 3),
        std::span<double>(shifted_buf.data(), shifted_buf.size()),
        std::span<double>(shifted_squared_buf.data(), shifted_squared_buf.size()),
        std::span<double>(shifted_kinetic_buf.data(), shifted_kinetic_buf.size()));
    for (std::size_t ig = 0; ig < sphere.ng; ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            expect_shifted_close(shifted_buf.data()[3 * ig + component],
                                 g_cart_buf.data()[3 * ig + component], "gamma g_shifted");
        }
        expect_shifted_close(shifted_squared_buf.data()[ig], squared_buf.data()[ig],
                             "gamma g_squared");
        expect_shifted_close(shifted_kinetic_buf.data()[ig], kinetic_buf.data()[ig],
                             "gamma kinetic");
    }
}

// 硬门 10：padding（ngmax > ng_per_k）三场精确 0，不吃预填哨兵。
TEST(PotentialTest, KShiftedKineticZeroesPadding) {
    const std::vector<ShiftedCase> cases = load_shifted_golden();
    ASSERT_EQ(cases.size(), 6U) << "缺少 tests/data/k_shifted_kinetic/cases.txt";
    const ShiftedSphere& sphere = cases.front().spheres.front();
    const std::size_t ngmax = sphere.ng + 2;
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = ngmax;
    map.ng_per_k.assign(1, sphere.ng);
    map.g_miller_index.assign(3 * ngmax, 777);
    std::copy(sphere.miller.begin(), sphere.miller.end(), map.g_miller_index.begin());
    map.g_index_glb.assign(ngmax, 0);
    map.g_index_fft.assign(ngmax, 0);
    map.g_index_grid.assign(ngmax, 0);

    adm::Buffer<double> shifted_buf(3 * ngmax);
    adm::Buffer<double> squared_buf(ngmax);
    adm::Buffer<double> kinetic_buf(ngmax);
    std::fill_n(shifted_buf.data(), shifted_buf.size(), 123.0);
    std::fill_n(squared_buf.data(), squared_buf.size(), 123.0);
    std::fill_n(kinetic_buf.data(), kinetic_buf.size(), 123.0);
    adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(cases.front().reciprocal),
                                std::span<const double>(cases.front().k_cart.data(), 3),
                                std::span<double>(shifted_buf.data(), shifted_buf.size()),
                                std::span<double>(squared_buf.data(), squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));

    for (std::size_t ig = 0; ig < sphere.ng; ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            expect_shifted_close(shifted_buf.data()[3 * ig + component],
                                 sphere.gk_cart[3 * ig + component], "valid row");
        }
        expect_shifted_close(squared_buf.data()[ig], sphere.gk2[ig], "valid row");
        expect_shifted_close(kinetic_buf.data()[ig], sphere.kinetic[ig], "valid row");
    }
    for (std::size_t ig = sphere.ng; ig < ngmax; ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            EXPECT_EQ(shifted_buf.data()[3 * ig + component], 0.0) << "padding ig=" << ig;
        }
        EXPECT_EQ(squared_buf.data()[ig], 0.0) << "padding ig=" << ig;
        EXPECT_EQ(kinetic_buf.data()[ig], 0.0) << "padding ig=" << ig;
    }
}

// 硬门 11：6a3 本地 map 消费——calc_k_local_mapping 的本地行按全局球下标置换取 Python 值。
TEST(PotentialTest, KShiftedKineticConsumesLocalMapping) {
    const std::vector<ShiftedCase> cases = load_shifted_golden();
    ASSERT_EQ(cases.size(), 6U) << "缺少 tests/data/k_shifted_kinetic/cases.txt";
    constexpr std::size_t TAIL = 2;
    std::size_t checked_rows = 0;
    for (const ShiftedCase& entry : cases) {
        for (const std::size_t nrank : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
            if (nrank > entry.ngrid[2]) {
                continue;
            }
            for (std::size_t irank = 0; irank < nrank; ++irank) {
                const adm::FftGridRankPartition part = adm::build_fft_partition_balanced(
                    entry.union_lengths, entry.ngrid[2], nrank, irank);
                ASSERT_TRUE(partition_valid(part)) << entry.name;
                for (std::size_t ik = 0; ik < entry.spheres.size(); ++ik) {
                    const ShiftedSphere& sphere = entry.spheres[ik];
                    std::vector<std::int32_t> local_glb(sphere.ng + TAIL, -777);
                    std::vector<std::int32_t> local_miller(3 * (sphere.ng + TAIL), -777);
                    std::vector<std::int32_t> local_fft(sphere.ng + TAIL, -777);
                    std::vector<std::int32_t> local_grid(sphere.ng + TAIL, -777);
                    std::size_t ng_local = 999999;
                    ASSERT_TRUE(adm::calc_k_local_mapping(
                        sphere.index, sphere.miller, entry.union_columns, part, entry.ngrid,
                        local_glb, local_miller, local_fft, local_grid, ng_local))
                        << entry.name << " ik=" << ik;

                    adm::PlanewaveParallelMapping map;
                    map.nk = 1;
                    map.ngmax = ng_local;
                    map.ng_per_k.assign(1, ng_local);
                    map.g_miller_index.assign(local_miller.begin(),
                                              local_miller.begin() +
                                                  static_cast<std::ptrdiff_t>(3 * ng_local));
                    map.g_index_glb.assign(ng_local, 0);
                    map.g_index_fft.assign(ng_local, 0);
                    map.g_index_grid.assign(ng_local, 0);

                    adm::Buffer<double> shifted_buf(3 * ng_local);
                    adm::Buffer<double> squared_buf(ng_local);
                    adm::Buffer<double> kinetic_buf(ng_local);
                    adm::calc_k_shifted_kinetic(
                        map, std::span<const double, 9>(entry.reciprocal),
                        std::span<const double>(entry.k_cart.data() + 3 * ik, 3),
                        std::span<double>(shifted_buf.data(), shifted_buf.size()),
                        std::span<double>(squared_buf.data(), squared_buf.size()),
                        std::span<double>(kinetic_buf.data(), kinetic_buf.size()));

                    const std::string label = entry.name + " ik=" + std::to_string(ik) +
                                              " nrank=" + std::to_string(nrank) +
                                              " irank=" + std::to_string(irank);
                    for (std::size_t source = 0; source < ng_local; ++source) {
                        const auto found = std::lower_bound(sphere.index.begin(),
                                                            sphere.index.end(), local_glb[source]);
                        ASSERT_TRUE(found != sphere.index.end() && *found == local_glb[source])
                            << label << " 本地行不在全局球";
                        const std::size_t origin =
                            static_cast<std::size_t>(found - sphere.index.begin());
                        for (std::size_t component = 0; component < 3; ++component) {
                            expect_shifted_close(shifted_buf.data()[3 * source + component],
                                                 sphere.gk_cart[3 * origin + component], label);
                        }
                        expect_shifted_close(squared_buf.data()[source], sphere.gk2[origin], label);
                        expect_shifted_close(kinetic_buf.data()[source], sphere.kinetic[origin],
                                             label);
                    }
                    checked_rows += ng_local;
                }
            }
        }
    }
    EXPECT_GT(checked_rows, 0U);
}

// 硬门 12：nk=0（及 nk>0/ngmax=0 空行）不写、不崩，输出哨兵不变。
TEST(PotentialTest, KShiftedKineticEmptyMapWritesNothing) {
    const std::array<double, 9> reciprocal{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    adm::Buffer<double> shifted_buf(4);
    adm::Buffer<double> squared_buf(2);
    adm::Buffer<double> kinetic_buf(2);
    std::fill_n(shifted_buf.data(), shifted_buf.size(), 555.0);
    std::fill_n(squared_buf.data(), squared_buf.size(), 555.0);
    std::fill_n(kinetic_buf.data(), kinetic_buf.size(), 555.0);
    const adm::PlanewaveParallelMapping map;
    adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(reciprocal),
                                std::span<const double>{}, std::span<double>{}, std::span<double>{},
                                std::span<double>{});
    for (std::size_t index = 0; index < shifted_buf.size(); ++index) {
        EXPECT_EQ(shifted_buf.data()[index], 555.0);
    }
    EXPECT_EQ(squared_buf.data()[0], 555.0);
    EXPECT_EQ(kinetic_buf.data()[0], 555.0);

    // ADR-0035 空本地行：nk>0、ngmax==0、每 k 计数为 0，同样不写。
    adm::PlanewaveParallelMapping empty_rows;
    empty_rows.nk = 2;
    empty_rows.ngmax = 0;
    empty_rows.ng_per_k.assign(2, 0);
    const std::vector<double> k_cart(6, 0.25);
    adm::calc_k_shifted_kinetic(empty_rows, std::span<const double, 9>(reciprocal),
                                std::span<const double>(k_cart), std::span<double>{},
                                std::span<double>{}, std::span<double>{});
    EXPECT_EQ(shifted_buf.data()[0], 555.0);
}

// 硬门 13：重复调用（不同 k/reciprocal 后回原输入）结果一致，输出视图外尾哨兵不变。
TEST(PotentialTest, KShiftedKineticRepeatedCallsKeepTail) {
    const std::vector<ShiftedCase> cases = load_shifted_golden();
    ASSERT_EQ(cases.size(), 6U) << "缺少 tests/data/k_shifted_kinetic/cases.txt";
    const ShiftedCase* chosen = nullptr;
    for (const ShiftedCase& entry : cases) {
        if (entry.spheres.size() > 1) {
            chosen = &entry;
            break;
        }
    }
    ASSERT_NE(chosen, nullptr);
    std::size_t ngmax = 0;
    const adm::PlanewaveParallelMapping map = multi_k_mapping(*chosen, ngmax);
    const std::size_t entry_count = map.nk * map.ngmax;
    constexpr std::size_t TAIL = 3;
    std::vector<double> shifted_storage(3 * entry_count + TAIL, 999.0);
    std::vector<double> squared_storage(entry_count + TAIL, 999.0);
    std::vector<double> kinetic_storage(entry_count + TAIL, 999.0);
    std::vector<double> k_cart = chosen->k_cart;
    std::array<double, 9> reciprocal = chosen->reciprocal;
    const auto apply_kernel = [&]() {
        adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(reciprocal),
                                    std::span<const double>(k_cart.data(), k_cart.size()),
                                    std::span<double>(shifted_storage.data(), 3 * entry_count),
                                    std::span<double>(squared_storage.data(), entry_count),
                                    std::span<double>(kinetic_storage.data(), entry_count));
    };
    apply_kernel();
    const std::vector<double> shifted_first = shifted_storage;
    const std::vector<double> squared_first = squared_storage;
    const std::vector<double> kinetic_first = kinetic_storage;

    std::array<double, 9> other_reciprocal = reciprocal;
    for (double& value : other_reciprocal) {
        value *= 1.5;
    }
    for (double& value : k_cart) {
        value += 0.01;
    }
    const std::array<double, 9> saved_reciprocal = reciprocal;
    reciprocal = other_reciprocal;
    apply_kernel();
    reciprocal = saved_reciprocal;
    k_cart = chosen->k_cart;
    apply_kernel();

    EXPECT_EQ(shifted_storage, shifted_first);
    EXPECT_EQ(squared_storage, squared_first);
    EXPECT_EQ(kinetic_storage, kinetic_first);
    for (std::size_t index = 3 * entry_count; index < shifted_storage.size(); ++index) {
        EXPECT_EQ(shifted_storage[index], 999.0) << "g_shifted 尾哨兵";
    }
    for (std::size_t index = entry_count; index < squared_storage.size(); ++index) {
        EXPECT_EQ(squared_storage[index], 999.0) << "g_squared 尾哨兵";
        EXPECT_EQ(kinetic_storage[index], 999.0) << "kinetic 尾哨兵";
    }
}

// 硬门 14：尺寸不符即 debug assert 拒（单进程；MPI fork 下的死亡测试不作为门）。
TEST(PotentialTest, KShiftedKineticRejectsWrongSizes) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "尺寸断言死亡测试固定在单进程";
    }
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 2;
    map.ng_per_k.assign(1, 2);
    map.g_miller_index = {0, 0, 0, 1, 0, 0};
    map.g_index_glb.assign(2, 0);
    map.g_index_fft.assign(2, 0);
    map.g_index_grid.assign(2, 0);
    const std::array<double, 9> reciprocal{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const std::vector<double> k_cart{0.1, 0.2, 0.3};
    adm::Buffer<double> shifted_buf(6);
    adm::Buffer<double> squared_buf(2);
    adm::Buffer<double> kinetic_buf(2);

    const auto shifted = [&shifted_buf](std::size_t count) {
        return std::span<double>(shifted_buf.data(), count);
    };
    const auto squared = [&squared_buf](std::size_t count) {
        return std::span<double>(squared_buf.data(), count);
    };
    const auto kinetic = [&kinetic_buf](std::size_t count) {
        return std::span<double>(kinetic_buf.data(), count);
    };

    EXPECT_DEATH(adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(reciprocal),
                                             std::span<const double>(k_cart), shifted(5),
                                             squared(2), kinetic(2)),
                 "");
    EXPECT_DEATH(adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(reciprocal),
                                             std::span<const double>(k_cart), shifted(6),
                                             squared(3), kinetic(2)),
                 "");
    EXPECT_DEATH(adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(reciprocal),
                                             std::span<const double>(k_cart), shifted(6),
                                             squared(2), kinetic(1)),
                 "");
    {
        adm::PlanewaveParallelMapping short_miller = map;
        short_miller.g_miller_index.pop_back();
        EXPECT_DEATH(adm::calc_k_shifted_kinetic(
                         short_miller, std::span<const double, 9>(reciprocal),
                         std::span<const double>(k_cart), shifted(6), squared(2), kinetic(2)),
                     "");
    }
    {
        adm::PlanewaveParallelMapping short_counts = map;
        short_counts.ng_per_k.clear();
        EXPECT_DEATH(adm::calc_k_shifted_kinetic(
                         short_counts, std::span<const double, 9>(reciprocal),
                         std::span<const double>(k_cart), shifted(6), squared(2), kinetic(2)),
                     "");
    }
    {
        const std::vector<double> short_k{0.1, 0.2};
        EXPECT_DEATH(adm::calc_k_shifted_kinetic(map, std::span<const double, 9>(reciprocal),
                                                 std::span<const double>(short_k), shifted(6),
                                                 squared(2), kinetic(2)),
                     "");
    }
}

} // namespace
