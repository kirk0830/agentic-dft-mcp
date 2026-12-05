#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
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
#include <vector>

#include "abk/core/buffer.h"
#include "abk/parallel/communication_domain.h"
#include "abk/scf/structure_factor.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 参考的判据（numpy 的 `exp(-1j*(g@R.T)).sum(axis=1)` 与本实现的逐原子累加求和路径
//: 不同，非逐位）。
constexpr double GOLDEN_TOL = 1e-12;
//: 解析参考（G=0 → natom、单原子模 1、晶格平移相位 2π 整数倍）判据。
constexpr double ANALYTIC_TOL = 1e-15;

// --- 对 Python 参考的基准数据（golden，tools/gen_structure_factor_golden.py 生成）----------
struct GoldenRank {
    std::size_t ng = 0;
    std::vector<double> g_cart;            // [3*ng]，本 rank 局部系数序
    std::vector<Complex> structure_factor; // [ng]
};

struct Golden {
    std::size_t nrank = 0;
    std::size_t natom = 0;
    double cell[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double cutoff = 0.0;
    std::vector<double> atom_positions; // [3*natom]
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
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "natom") {
                golden.natom = read_size();
            } else if (key == "cell") {
                const std::vector<double> values = read_double_list(9);
                std::copy(values.begin(), values.end(), golden.cell);
            } else if (key == "cutoff") {
                golden.cutoff = read_double();
            } else if (key == "atom_positions") {
                golden.atom_positions = read_double_list(golden.natom * 3);
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                current->ng = read_size();
            } else if (key == "g_cart") {
                if (current == nullptr) {
                    return false;
                }
                current->g_cart = read_double_list(read_size());
            } else if (key == "structure_factor") {
                if (current == nullptr) {
                    return false;
                }
                current->structure_factor = read_complex_list(read_size());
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
    if (golden.atom_positions.size() != golden.natom * 3) {
        return false;
    }
    for (const GoldenRank& rank : golden.ranks) {
        if (rank.g_cart.size() != rank.ng * 3 || rank.structure_factor.size() != rank.ng) {
            return false;
        }
    }
    return true;
}

std::string golden_path(const char* name, int nrank) {
    return std::string(ABK_TEST_DATA_DIR) + "/structure_factor/" + name + "_p" +
           std::to_string(nrank) + ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

// 复数按分量比较（实部与虚部分别取绝对差，判定用较大者，参考量取 max(1, max|期望|)）。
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

// 被测内核的一次调用（输出由调用方预分配，ADR-0019）。
std::vector<Complex> structure_factor_of(std::span<const double> g_cart,
                                         std::span<const double> atom_positions) {
    std::vector<Complex> factor(g_cart.size() / 3);
    abk::calc_structure_factor(g_cart, atom_positions, std::span<Complex>(factor));
    return factor;
}

// --- 硬门 1：C++ == Python（每个 rank 的局部 G 子集），且各 rank 本地独立 --------------------
// 每个进程都验证**所有 rank** 的切片：内核是纯局部 elementwise 函数，结果不得依赖本进程的
// rank 身份（这也顺带证明无通信——没有任何跨 rank 依赖参与结果）。
void check_golden_case(const char* name, const abk::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const std::span<const double> positions(golden.atom_positions.data(),
                                            golden.atom_positions.size());
    for (std::size_t irank = 0; irank < golden.ranks.size(); ++irank) {
        const GoldenRank& expect = golden.ranks[irank];
        const std::vector<Complex> actual = structure_factor_of(
            std::span<const double>(expect.g_cart.data(), expect.g_cart.size()), positions);
        double largest = 0.0;
        const double difference =
            relative_difference_complex(actual,
                                        std::span<const Complex>(expect.structure_factor.data(),
                                                                 expect.structure_factor.size()),
                                        largest);
        EXPECT_LE(difference, GOLDEN_TOL)
            << name << "（P=" << cd.size() << " rank " << irank << "）最大绝对差 " << largest;
        // 单位权重：|S(G)| ≤ natom（不乘电荷 Z，否则上限会被突破）。
        for (std::size_t ig = 0; ig < actual.size(); ++ig) {
            EXPECT_LE(std::abs(actual[ig]), static_cast<double>(golden.natom) * (1.0 + 1e-14))
                << name << " rank " << irank << " ig=" << ig;
        }
    }
}

TEST(StructureFactorTest, MatchesPythonReference) {
    const abk::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"single_atom", "si_diamond", "triclinic_asym", "small_sphere"}) {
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

// --- 硬门 2：G=0 解析 S(0) = natom（实数、虚部 0，精确）----------------------------------
TEST(StructureFactorTest, ZeroGGivesAtomCount) {
    // 合成输入：4 个一般位置的原子 + 3 个零矢量 G（重复出现也应各给 natom）。
    const std::vector<double> g_cart(9, 0.0);
    const std::vector<double> positions{0.31, -1.02, 2.13, 1.7, 0.4, -3.1,
                                        -2.9, 1.9,   0.7,  0.0, 0.0, 5.5};
    const std::vector<Complex> factor =
        structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                            std::span<const double>(positions.data(), positions.size()));
    ASSERT_EQ(factor.size(), 3U);
    for (std::size_t ig = 0; ig < factor.size(); ++ig) {
        EXPECT_EQ(factor[ig].real(), 4.0) << "ig=" << ig;
        EXPECT_EQ(factor[ig].imag(), 0.0) << "ig=" << ig;
    }

    // 真实基准：球内确实含 G=0（simple cubic / fcc / 三斜都含原点），逐 rank 检查该行。
    const abk::CommunicationDomain cd;
    for (const char* name : {"single_atom", "si_diamond", "triclinic_asym", "small_sphere"}) {
        Golden golden;
        const std::string path = golden_path(name, cd.size());
        if (!load_golden(path, golden)) {
            continue;
        }
        const std::span<const double> positions(golden.atom_positions.data(),
                                                golden.atom_positions.size());
        // G=0 只落在持有它的那个 rank 的本地子集里（其余 rank 可能只有非零 G，甚至 ng == 0），
        // 故按「整个划分里恰好出现一次 G=0」判。
        std::size_t zero_rows = 0;
        for (std::size_t irank = 0; irank < golden.ranks.size(); ++irank) {
            const GoldenRank& expect = golden.ranks[irank];
            const std::vector<Complex> actual = structure_factor_of(
                std::span<const double>(expect.g_cart.data(), expect.g_cart.size()), positions);
            for (std::size_t ig = 0; ig < expect.ng; ++ig) {
                const double* row = expect.g_cart.data() + ig * 3;
                if (row[0] != 0.0 || row[1] != 0.0 || row[2] != 0.0) {
                    continue;
                }
                zero_rows += 1;
                EXPECT_EQ(actual[ig].real(), static_cast<double>(golden.natom))
                    << name << " rank " << irank << " ig=" << ig;
                EXPECT_EQ(actual[ig].imag(), 0.0) << name << " rank " << irank << " ig=" << ig;
            }
        }
        EXPECT_EQ(zero_rows, 1U) << name << " 球内应恰含一个 G=0";
    }
}

// --- 硬门 3：单原子解析（R=0 → S ≡ 1；R≠0 → |S| = 1 且相位 = −G·R，负号不可反）------------
TEST(StructureFactorTest, SingleAtomAnalyticPhase) {
    const std::vector<double> origin{0.0, 0.0, 0.0};
    const std::vector<double> g_cart{0.0, 0.0, 0.0, 0.5, -1.25, 2.0, -3.0, 0.75, 1.5};
    const std::vector<Complex> at_origin =
        structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                            std::span<const double>(origin.data(), origin.size()));
    ASSERT_EQ(at_origin.size(), 3U);
    for (std::size_t ig = 0; ig < at_origin.size(); ++ig) {
        EXPECT_EQ(at_origin[ig].real(), 1.0) << "ig=" << ig;
        EXPECT_EQ(at_origin[ig].imag(), 0.0) << "ig=" << ig;
    }

    // R≠0：指定 G·R = π/2 → S = e^{−iπ/2} = −i（错误的 +i 约定会给 +i，一次判定即抓住）。
    const std::vector<double> position{2.0, -1.0, 0.5};
    const double g_x = 0.5 * std::numbers::pi / position[0]; // G·R = (π/2/2)·2 = π/2
    const std::vector<double> g_right_angle{g_x, 0.0, 0.0};
    const std::vector<Complex> quarter =
        structure_factor_of(std::span<const double>(g_right_angle.data(), g_right_angle.size()),
                            std::span<const double>(position.data(), position.size()));
    ASSERT_EQ(quarter.size(), 1U);
    EXPECT_NEAR(quarter[0].real(), 0.0, ANALYTIC_TOL);
    EXPECT_NEAR(quarter[0].imag(), -1.0, ANALYTIC_TOL) << "相位符号必须是 e^{−iG·R}";

    // 单原子模恒为 1（不论位置），且逐分量等于 e^{−iG·R} 的独立参考。
    const std::vector<double> g_general{1.3, -0.7, 2.9, -0.25, 4.5, -6.25, 0.0, 0.0, 1.75};
    const std::vector<Complex> general =
        structure_factor_of(std::span<const double>(g_general.data(), g_general.size()),
                            std::span<const double>(position.data(), position.size()));
    for (std::size_t ig = 0; ig < general.size(); ++ig) {
        const double* row = g_general.data() + ig * 3;
        const double phase_argument =
            row[0] * position[0] + row[1] * position[1] + row[2] * position[2];
        // 显式负号：与 Python 的 exp(-1j·(G·R)) 同。
        const Complex reference = std::polar(1.0, -phase_argument);
        EXPECT_NEAR(general[ig].real(), reference.real(), ANALYTIC_TOL) << "ig=" << ig;
        EXPECT_NEAR(general[ig].imag(), reference.imag(), ANALYTIC_TOL) << "ig=" << ig;
        EXPECT_NEAR(std::abs(general[ig]), 1.0, ANALYTIC_TOL) << "ig=" << ig;
    }
    EXPECT_NEAR(
        structure_factor_of(std::span<const double>(g_right_angle.data(), g_right_angle.size()),
                            std::span<const double>(position.data(), position.size()))[0]
            .real(),
        0.0, ANALYTIC_TOL);
}

// --- 硬门 4：单位权重（晶格平移不改变相位；不乘 Z）+ 立方解析 1+(−1)^{h+k+l} ----------------
TEST(StructureFactorTest, UnitWeightAndCubicAnalytic) {
    // 简单立方 a = 8 Bohr：b_i = (2π/a)e_i，两原子取原点与 (a/2,a/2,a/2) ⇒
    // S(G) = 1 + (−1)^{h+k+l}：偶和 → 2，奇和 → 0（单位权重；若误乘 Z 则变成 2Z / 0）。
    const double scale = 2.0 * std::numbers::pi / 8.0;
    const std::vector<std::array<int, 3>> miller{{0, 0, 0},  {1, 1, 0}, {1, 1, 1},
                                                 {-1, 2, 0}, {2, 0, 0}, {3, -1, -2}};
    std::vector<double> g_cart;
    for (const std::array<int, 3>& triple : miller) {
        g_cart.push_back(scale * static_cast<double>(triple[0]));
        g_cart.push_back(scale * static_cast<double>(triple[1]));
        g_cart.push_back(scale * static_cast<double>(triple[2]));
    }
    const std::vector<double> positions{0.0, 0.0, 0.0, 4.0, 4.0, 4.0};
    const std::vector<Complex> factor =
        structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                            std::span<const double>(positions.data(), positions.size()));
    ASSERT_EQ(factor.size(), miller.size());
    for (std::size_t ig = 0; ig < miller.size(); ++ig) {
        const int parity = (miller[ig][0] + miller[ig][1] + miller[ig][2]) % 2;
        const double expect = (parity == 0) ? 2.0 : 0.0;
        EXPECT_NEAR(factor[ig].real(), expect, 1e-14) << "ig=" << ig;
        EXPECT_NEAR(factor[ig].imag(), 0.0, 1e-14) << "ig=" << ig;
    }

    // 晶格平移：两原子相差一个 cell 矢量（a,0,0），对所有整数 (h,k,l) 相位差 = 2πh ⇒ S = 2。
    const std::vector<double> translated{0.0, 0.0, 0.0, 8.0, 0.0, 0.0};
    const std::vector<Complex> periodic =
        structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                            std::span<const double>(translated.data(), translated.size()));
    for (std::size_t ig = 0; ig < periodic.size(); ++ig) {
        EXPECT_NEAR(periodic[ig].real(), 2.0, 1e-13) << "ig=" << ig; // = natom，不是 natom·Z
        EXPECT_NEAR(periodic[ig].imag(), 0.0, 1e-13) << "ig=" << ig;
    }
}

// --- 硬门 5：无通信 / 本地独立（每进程算同一份输入必需同结果）+ 只写调用方给的 span ----------
TEST(StructureFactorTest, LocalDeterministicAndBufferBound) {
    const abk::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("triclinic_asym", cd.size());
    if (!load_golden(path, golden)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 triclinic_asym 基准文件";
    }
    const GoldenRank& expect = golden.ranks[0];
    const std::span<const double> g_cart(expect.g_cart.data(), expect.g_cart.size());
    const std::span<const double> positions(golden.atom_positions.data(),
                                            golden.atom_positions.size());

    // 缓冲复用（ADR-0019）：同尺寸缓冲跨调用、结果逐位相同；尾部哨兵不被越界写。
    abk::Buffer<Complex> factor_buf(expect.ng);
    abk::Buffer<Complex> repeat_buf(expect.ng);
    abk::calc_structure_factor(g_cart, positions, std::span<Complex>(factor_buf.data(), expect.ng));
    abk::calc_structure_factor(g_cart, positions, std::span<Complex>(repeat_buf.data(), expect.ng));
    for (std::size_t ig = 0; ig < expect.ng; ++ig) {
        EXPECT_EQ(factor_buf.data()[ig], repeat_buf.data()[ig]) << "ig=" << ig;
    }

    // 只写 [0, ng)：多给一个元素，末尾哨兵必须原样保留。
    abk::Buffer<Complex> padded(expect.ng + 1);
    padded.data()[expect.ng] = Complex(123.5, -678.5);
    abk::calc_structure_factor(g_cart, positions, std::span<Complex>(padded.data(), expect.ng));
    EXPECT_EQ(padded.data()[expect.ng], Complex(123.5, -678.5));

    // 原子顺序不影响结果（内层求和可交换）：倒序重排后与参考差在舍入级。
    std::vector<double> permuted;
    for (std::size_t atom = golden.natom; atom > 0; --atom) {
        const double* source = golden.atom_positions.data() + (atom - 1) * 3;
        permuted.insert(permuted.end(), source, source + 3);
    }
    const std::vector<Complex> permuted_factor =
        structure_factor_of(g_cart, std::span<const double>(permuted.data(), permuted.size()));
    double largest = 0.0;
    EXPECT_LE(relative_difference_complex(permuted_factor,
                                          std::span<const Complex>(expect.structure_factor.data(),
                                                                   expect.structure_factor.size()),
                                          largest),
              1e-12)
        << "原子顺序置换后最大绝对差 " << largest;

    // 空输入退化路径：ng == 0 / natom == 0 都不崩；无原子时 S(G) 恒为 0。
    abk::calc_structure_factor(std::span<const double>{}, positions, std::span<Complex>{});
    std::vector<Complex> no_atoms(expect.ng);
    abk::calc_structure_factor(g_cart, std::span<const double>{}, std::span<Complex>(no_atoms));
    for (const Complex& value : no_atoms) {
        EXPECT_EQ(value, Complex(0.0, 0.0));
    }
}

} // namespace
