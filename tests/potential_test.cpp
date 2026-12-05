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

#include "abk/core/buffer.h"
#include "abk/fft/fft_transpose.h"
#include "abk/parallel/communication_domain.h"
#include "abk/parallel/fft_grid_rank_partition.h"
#include "abk/pw/planewave_parallel_mapping.h"
#include "abk/scf/potential.h"

namespace {

using Complex = std::complex<double>;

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
                golden.stick_columns = read_int_list(golden.ns_total * abk::STICK_COLUMN_STRIDE);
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
    return std::string(ABK_TEST_DATA_DIR) + "/vh/" + name + "_p" + std::to_string(nrank) + ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

abk::FftGridRankPartition make_partition(const Golden& golden, const abk::CommunicationDomain& cd) {
    return abk::build_fft_partition_balanced(golden.stick_len, golden.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

// 本 rank 的 T003 映射：只装索引（Miller 指标 + 本地系数序），物理量由被测 free function 算。
abk::PlanewaveParallelMapping mapping_of(const GoldenRank& rank) {
    abk::PlanewaveParallelMapping map;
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
void check_golden_case(const char* name, const abk::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const abk::FftGridRankPartition part = make_partition(golden, cd);
    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    ASSERT_EQ(part.stick_owner, golden.owner) << name << " 划分与 Python 参考不一致";
    ASSERT_EQ(part.nplane_per_rank, golden.nplane) << name << " z-slab 切段与 Python 参考不一致";

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    ASSERT_EQ(expected.ng, part.ng_local);

    const abk::PlanewaveParallelMapping map = mapping_of(expected);
    ASSERT_TRUE(abk::is_mapping_valid(map));
    ASSERT_TRUE(abk::mapping_fits_partition(map, part));

    const std::size_t ng = expected.ng;
    abk::Buffer<double> g_cart_buf(3 * ng);
    abk::Buffer<double> g_squared_buf(ng);
    abk::Buffer<double> kinetic_buf(ng);
    abk::Buffer<Complex> vh_buf(ng);

    abk::calc_g_squared_kinetic(map, std::span<const double, 9>(golden.reciprocal),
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
    abk::calc_vhartree(std::span<const Complex>(expected.rho_g.data(), expected.rho_g.size()),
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
    const abk::CommunicationDomain cd;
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
    const abk::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("cubic", cd.size());
    if (!load_golden(path, golden)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 cubic 基准文件";
    }
    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    const abk::PlanewaveParallelMapping map = mapping_of(expected);
    const std::size_t ng = expected.ng;
    abk::Buffer<double> g_cart_buf(3 * ng);
    abk::Buffer<double> g_squared_buf(ng);
    abk::Buffer<double> kinetic_buf(ng);

    abk::calc_g_squared_kinetic(map, std::span<const double, 9>(golden.reciprocal),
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
    abk::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 3;
    map.ng_per_k.assign(1, 3);
    map.g_miller_index = {0, 0, 0, 1, 0, 0, 0, -2, 1};
    map.g_index_glb.assign(3, 0);
    map.g_index_fft.assign(3, 0);
    map.g_index_grid.assign(3, 0);

    // 非正交倒格基本矢：连带验证 g_cart = M @ reciprocal 的分量组合。
    const std::array<double, 9> reciprocal{1.5, 0.25, 0.0, -0.5, 2.0, 0.75, 0.125, -0.25, 1.0};
    abk::Buffer<double> g_cart_buf(9);
    abk::Buffer<double> g_squared_buf(3);
    abk::Buffer<double> kinetic_buf(3);
    abk::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal),
                                std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
    EXPECT_EQ(g_squared_buf.data()[0], 0.0) << "G=0 的 |G|² 必须精确为 0";
    EXPECT_EQ(kinetic_buf.data()[0], 0.0);

    const std::vector<Complex> rho_g{Complex(3.0, 4.0), Complex(1.0, -2.0), Complex(-0.5, 0.25)};
    abk::Buffer<Complex> vh_buf(rho_g.size());
    abk::calc_vhartree(std::span<const Complex>(rho_g.data(), rho_g.size()),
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
    abk::PlanewaveParallelMapping map;
    map.nk = 2;
    map.ngmax = 3;
    map.ng_per_k = {2, 1};
    map.g_miller_index = {0, 0, 0, 1, 0, 0, 7, 7, 7, 0, 0, 0, 5, 5, 5, 5, 5, 5};
    map.g_index_glb.assign(6, 0);
    map.g_index_fft.assign(6, 0);
    map.g_index_grid.assign(6, 0);

    const std::array<double, 9> reciprocal{2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    abk::Buffer<double> g_cart_buf(3 * map.nk * map.ngmax);
    abk::Buffer<double> g_squared_buf(map.nk * map.ngmax);
    abk::Buffer<double> kinetic_buf(map.nk * map.ngmax);
    std::fill_n(g_cart_buf.data(), g_cart_buf.size(), 123.0);
    std::fill_n(g_squared_buf.data(), g_squared_buf.size(), 123.0);
    std::fill_n(kinetic_buf.data(), kinetic_buf.size(), 123.0);

    abk::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal),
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
    const abk::PlanewaveParallelMapping map; // nk == 0：本 rank 球内没有系数
    const std::array<double, 9> reciprocal{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    abk::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal), std::span<double>{},
                                std::span<double>{}, std::span<double>{});
    abk::calc_vhartree(std::span<const Complex>{}, std::span<const double>{}, std::span<Complex>{});
    EXPECT_TRUE(abk::is_mapping_valid(map));
}

// --- 硬门 6：输出缓冲调用方复用（ADR-0019）——重复调用逐位相同且不改写缓冲尺寸 -----------
TEST(PotentialTest, OutputBuffersAreReusedAcrossCalls) {
    abk::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 4;
    map.ng_per_k.assign(1, 4);
    map.g_miller_index = {0, 0, 0, 1, 1, 0, -1, 0, 2, 2, -1, -1};
    map.g_index_glb.assign(4, 0);
    map.g_index_fft.assign(4, 0);
    map.g_index_grid.assign(4, 0);

    const std::array<double, 9> reciprocal{0.9, 0.1, 0.0, 0.0, 1.1, 0.2, 0.05, 0.0, 1.3};
    abk::Buffer<double> g_cart_buf(12);
    abk::Buffer<double> g_squared_buf(4);
    abk::Buffer<double> kinetic_buf(4);
    abk::Buffer<Complex> vh_buf(4);
    abk::Buffer<double> g_squared_repeat(4);
    abk::Buffer<double> kinetic_repeat(4);
    abk::Buffer<Complex> vh_repeat(4);
    const std::vector<Complex> rho_g{Complex(1.0, 0.5), Complex(-0.25, 0.75), Complex(2.0, -1.0),
                                     Complex(0.0, 1.0)};

    for (int repeat = 0; repeat < 3; ++repeat) {
        abk::calc_g_squared_kinetic(map, std::span<const double, 9>(reciprocal),
                                    std::span<double>(g_cart_buf.data(), g_cart_buf.size()),
                                    std::span<double>(g_squared_buf.data(), g_squared_buf.size()),
                                    std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
        abk::calc_vhartree(std::span<const Complex>(rho_g.data(), rho_g.size()),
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

} // namespace
