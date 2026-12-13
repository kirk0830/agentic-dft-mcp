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

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/structure_factor.h"

#include "tolerance_mode.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 参考的判据（numpy 的 `exp(-1j*(g@R.T)).sum(axis=1)` 与本实现的逐原子累加求和路径
//: 不同，非逐位）。S(G)=Σρ_j e^{iG·R_j} 是**纯局部 elementwise 函数、无跨 rank 归约**
//: （golden 按 rank 切片但每片独立算）⇒ 跨 rank 差异不在分档机制内，两档同值。
//: 判据已是相对形态 max|Δ|/max(1,max|S|)（见 relative_difference_complex）。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4 逐 rank 取最坏）：归一偏差 4.44e-16
//: ⇒ 选定 1e-12，裕度 2.3e3×。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-12;
//: 解析参考（G=0 → natom、单原子模 1、晶格平移/立方手性相位 2π 整数倍）判据：
//: rel·|expect| + floor。单位根和是 O(1) 对消量（奇数 parity 期望为 0），floor 覆盖
//: 相位 O(10) 的舍入残差，不能拍脑袋放宽。
//: 本机 GCC14 实测最大残差 7.35e-16（立方平移相消的 imag）⇒ rel 1e-13 + floor 1e-14，
//: |expect|=1 时 allowance 1.1e-13，裕度 ≥1.5e2×。
constexpr double ANALYTIC_SERIAL_TOL = 1e-13;
constexpr double ANALYTIC_MPI_TOL = 1e-13;
constexpr double ANALYTIC_FLOOR = 1e-14;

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
    return std::string(ADM_TEST_DATA_DIR) + "/structure_factor/" + name + "_p" +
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
    adm::calc_structure_factor(g_cart, atom_positions, std::span<Complex>(factor));
    return factor;
}

// 加权版的一次调用（MS-02：weights 非空 ⇒ Σ_a w_a e^{−iG·R_a}）。
std::vector<Complex> weighted_structure_factor_of(std::span<const double> g_cart,
                                                  std::span<const double> atom_positions,
                                                  std::span<const double> weights) {
    std::vector<Complex> factor(g_cart.size() / 3);
    adm::calc_structure_factor(g_cart, atom_positions, std::span<Complex>(factor), weights);
    return factor;
}

// 测试侧独立参考：逐 G 显式用 std::exp(Complex)（内核用 std::polar），逐原子加权累加。
// 与内核实现路径不同（不同数学库入口），作数值对照而非逐位复制。
std::vector<Complex> weighted_reference_of(std::span<const double> g_cart,
                                           std::span<const double> atom_positions,
                                           std::span<const double> weights) {
    const std::size_t ng = g_cart.size() / 3;
    const std::size_t natom = atom_positions.size() / 3;
    std::vector<Complex> factor(ng);
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double* g_row = g_cart.data() + ig * 3;
        Complex acc(0.0, 0.0);
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double* position = atom_positions.data() + atom * 3;
            const double phase =
                -(g_row[0] * position[0] + g_row[1] * position[1] + g_row[2] * position[2]);
            acc += weights[atom] * std::exp(Complex(0.0, phase));
        }
        factor[ig] = acc;
    }
    return factor;
}

// --- 硬门 1：C++ == Python（每个 rank 的局部 G 子集），且各 rank 本地独立 --------------------
// 每个进程都验证**所有 rank** 的切片：内核是纯局部 elementwise 函数，结果不得依赖本进程的
// rank 身份（这也顺带证明无通信——没有任何跨 rank 依赖参与结果）。
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const std::span<const double> positions(golden.atom_positions.data(),
                                            golden.atom_positions.size());
    const double golden_tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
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
        EXPECT_LE(difference, golden_tol)
            << name << "（P=" << cd.size() << " rank " << irank << "）最大绝对差 " << largest;
        // 单位权重：|S(G)| ≤ natom（不乘电荷 Z，否则上限会被突破）。上界按 natom 量级相对化。
        for (std::size_t ig = 0; ig < actual.size(); ++ig) {
            EXPECT_LE(std::abs(actual[ig]),
                      static_cast<double>(golden.natom) * (1.0 + golden_tol) + ANALYTIC_FLOOR)
                << name << " rank " << irank << " ig=" << ig;
        }
    }
}

TEST(StructureFactorTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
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
    const adm::CommunicationDomain cd;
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
    const double analytic_tol = adm_test::select_tol(ANALYTIC_SERIAL_TOL, ANALYTIC_MPI_TOL);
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
    EXPECT_LE(std::abs(quarter[0].real()), ANALYTIC_FLOOR);
    EXPECT_LE(std::abs(quarter[0].imag() - (-1.0)), analytic_tol * 1.0 + ANALYTIC_FLOOR)
        << "相位符号必须是 e^{−iG·R}";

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
        EXPECT_LE(std::abs(general[ig].real() - reference.real()),
                  analytic_tol * std::abs(reference.real()) + ANALYTIC_FLOOR)
            << "ig=" << ig;
        EXPECT_LE(std::abs(general[ig].imag() - reference.imag()),
                  analytic_tol * std::abs(reference.imag()) + ANALYTIC_FLOOR)
            << "ig=" << ig;
        EXPECT_LE(std::abs(std::abs(general[ig]) - 1.0), analytic_tol + ANALYTIC_FLOOR)
            << "ig=" << ig;
    }
    EXPECT_LE(std::abs(structure_factor_of(
                           std::span<const double>(g_right_angle.data(), g_right_angle.size()),
                           std::span<const double>(position.data(), position.size()))[0]
                           .real()),
              ANALYTIC_FLOOR);
}

// --- 硬门 4：单位权重（晶格平移不改变相位；不乘 Z）+ 立方解析 1+(−1)^{h+k+l} ----------------
TEST(StructureFactorTest, UnitWeightAndCubicAnalytic) {
    const double analytic_tol = adm_test::select_tol(ANALYTIC_SERIAL_TOL, ANALYTIC_MPI_TOL);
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
        // 奇数 parity 的两个单位根相消（期望恰为 0）⇒ 用 floor 覆盖 O(10) 相位的舍入残差。
        EXPECT_LE(std::abs(factor[ig].real() - expect),
                  analytic_tol * std::abs(expect) + ANALYTIC_FLOOR)
            << "ig=" << ig;
        EXPECT_LE(std::abs(factor[ig].imag()), ANALYTIC_FLOOR) << "ig=" << ig;
    }

    // 晶格平移：两原子相差一个 cell 矢量（a,0,0），对所有整数 (h,k,l) 相位差 = 2πh ⇒ S = 2。
    const std::vector<double> translated{0.0, 0.0, 0.0, 8.0, 0.0, 0.0};
    const std::vector<Complex> periodic =
        structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                            std::span<const double>(translated.data(), translated.size()));
    for (std::size_t ig = 0; ig < periodic.size(); ++ig) {
        EXPECT_LE(std::abs(periodic[ig].real() - 2.0), analytic_tol * 2.0 + ANALYTIC_FLOOR)
            << "ig=" << ig; // = natom，不是 natom·Z
        EXPECT_LE(std::abs(periodic[ig].imag()), ANALYTIC_FLOOR) << "ig=" << ig;
    }
}

// --- 硬门 5：无通信 / 本地独立（每进程算同一份输入必需同结果）+ 只写调用方给的 span ----------
TEST(StructureFactorTest, LocalDeterministicAndBufferBound) {
    const adm::CommunicationDomain cd;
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
    adm::Buffer<Complex> factor_buf(expect.ng);
    adm::Buffer<Complex> repeat_buf(expect.ng);
    adm::calc_structure_factor(g_cart, positions, std::span<Complex>(factor_buf.data(), expect.ng));
    adm::calc_structure_factor(g_cart, positions, std::span<Complex>(repeat_buf.data(), expect.ng));
    for (std::size_t ig = 0; ig < expect.ng; ++ig) {
        EXPECT_EQ(factor_buf.data()[ig], repeat_buf.data()[ig]) << "ig=" << ig;
    }

    // 只写 [0, ng)：多给一个元素，末尾哨兵必须原样保留。
    adm::Buffer<Complex> padded(expect.ng + 1);
    padded.data()[expect.ng] = Complex(123.5, -678.5);
    adm::calc_structure_factor(g_cart, positions, std::span<Complex>(padded.data(), expect.ng));
    EXPECT_EQ(padded.data()[expect.ng], Complex(123.5, -678.5));

    // 原子顺序不影响结果（内层求和可交换）：倒序重排后与参考差在舍入级。
    std::vector<double> permuted;
    for (std::size_t atom = golden.natom; atom > 0; --atom) {
        const double* source = golden.atom_positions.data() + (atom - 1) * 3;
        permuted.insert(permuted.end(), source, source + 3);
    }
    const std::vector<Complex> permuted_factor =
        structure_factor_of(g_cart, std::span<const double>(permuted.data(), permuted.size()));
    const double golden_tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    double largest = 0.0;
    EXPECT_LE(relative_difference_complex(permuted_factor,
                                          std::span<const Complex>(expect.structure_factor.data(),
                                                                   expect.structure_factor.size()),
                                          largest),
              golden_tol)
        << "原子顺序置换后最大绝对差 " << largest;

    // 空输入退化路径：ng == 0 / natom == 0 都不崩；无原子时 S(G) 恒为 0。
    adm::calc_structure_factor(std::span<const double>{}, positions, std::span<Complex>{});
    std::vector<Complex> no_atoms(expect.ng);
    adm::calc_structure_factor(g_cart, std::span<const double>{}, std::span<Complex>(no_atoms));
    for (const Complex& value : no_atoms) {
        EXPECT_EQ(value, Complex(0.0, 0.0));
    }
}

// --- 硬门 6（MS-02）：默认空 span（单位权重）与既有 3 参调用逐位相同 ----------------------
TEST(StructureFactorTest, EmptyWeightsMatchLegacyCall) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("triclinic_asym", cd.size());
    if (!load_golden(path, golden)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 triclinic_asym 基准文件";
    }
    for (const GoldenRank& expect : golden.ranks) {
        const std::span<const double> g_cart(expect.g_cart.data(), expect.g_cart.size());
        const std::span<const double> positions(golden.atom_positions.data(),
                                                golden.atom_positions.size());
        const std::vector<Complex> legacy = structure_factor_of(g_cart, positions);
        const std::vector<Complex> empty_span =
            weighted_structure_factor_of(g_cart, positions, std::span<const double>{});
        ASSERT_EQ(legacy.size(), empty_span.size());
        for (std::size_t ig = 0; ig < legacy.size(); ++ig) {
            EXPECT_EQ(legacy[ig], empty_span[ig]) << "ig=" << ig;
        }
    }
}

// --- 硬门 7：全 1 权重与单位权重逐位相同（权重乘在相位项上，1.0 是精确乘法）-----------------
TEST(StructureFactorTest, UnitWeightsSpanMatchEmptySpan) {
    const std::vector<double> g_cart{0.0, 0.0, 0.0, 0.5, -1.25, 2.0, -3.0, 0.75, 1.5};
    const std::vector<double> positions{0.31, -1.02, 2.13, 1.7, 0.4, -3.1, -2.9, 1.9, 0.7};
    const std::vector<double> ones(3, 1.0);
    const std::vector<Complex> unit =
        structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                            std::span<const double>(positions.data(), positions.size()));
    const std::vector<Complex> weighted =
        weighted_structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                                     std::span<const double>(positions.data(), positions.size()),
                                     std::span<const double>(ones.data(), ones.size()));
    ASSERT_EQ(unit.size(), weighted.size());
    for (std::size_t ig = 0; ig < unit.size(); ++ig) {
        EXPECT_EQ(unit[ig], weighted[ig]) << "ig=" << ig;
    }
}

// --- 硬门 8：非空权重对独立参考（std::exp 路径）~1e-12，逐 rank 本地 G（无通信）------------
TEST(StructureFactorTest, WeightedMatchesIndependentReference) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("triclinic_asym", cd.size());
    if (!load_golden(path, golden)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 triclinic_asym 基准文件";
    }
    // 确定性、含负值与小数的一般权重（避免 0/1 mask 的平凡性）。
    std::vector<double> weights(golden.natom);
    std::vector<double> weights_negative(golden.natom);
    for (std::size_t atom = 0; atom < golden.natom; ++atom) {
        const double index = static_cast<double>(atom);
        weights[atom] = 0.75 + 0.5 * index - 0.25 * static_cast<double>(atom % 2);
        weights_negative[atom] = (atom % 2 == 0) ? -1.25 - 0.5 * index : 0.5 + 0.25 * index;
    }
    const std::span<const double> positions(golden.atom_positions.data(),
                                            golden.atom_positions.size());
    for (const GoldenRank& expect : golden.ranks) {
        const std::span<const double> g_cart(expect.g_cart.data(), expect.g_cart.size());
        for (const std::vector<double>* candidate : {&weights, &weights_negative}) {
            const std::span<const double> span(candidate->data(), candidate->size());
            const std::vector<Complex> actual =
                weighted_structure_factor_of(g_cart, positions, span);
            const std::vector<Complex> reference = weighted_reference_of(g_cart, positions, span);
            const double golden_tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
            double largest = 0.0;
            EXPECT_LE(relative_difference_complex(actual, reference, largest), golden_tol)
                << "P=" << cd.size() << " 最大绝对差 " << largest;
        }
    }
}

// --- 硬门 9：per-species mask ≡ 只对该子集原子求单位权重和（S_κ 语义）----------------------
TEST(StructureFactorTest, PerSpeciesMaskEqualsAtomSubset) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("triclinic_asym", cd.size());
    if (!load_golden(path, golden)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 triclinic_asym 基准文件";
    }
    ASSERT_GE(golden.natom, 2U);
    for (std::size_t selected = 0; selected < golden.natom; ++selected) {
        std::vector<double> mask(golden.natom, 0.0);
        mask[selected] = 1.0;
        const std::vector<double> subset(
            golden.atom_positions.begin() + static_cast<std::ptrdiff_t>(selected * 3),
            golden.atom_positions.begin() + static_cast<std::ptrdiff_t>(selected * 3 + 3));
        for (const GoldenRank& expect : golden.ranks) {
            const std::span<const double> g_cart(expect.g_cart.data(), expect.g_cart.size());
            const std::vector<Complex> masked = weighted_structure_factor_of(
                g_cart,
                std::span<const double>(golden.atom_positions.data(), golden.atom_positions.size()),
                std::span<const double>(mask.data(), mask.size()));
            const std::vector<Complex> single =
                structure_factor_of(g_cart, std::span<const double>(subset.data(), subset.size()));
            ASSERT_EQ(masked.size(), single.size());
            for (std::size_t ig = 0; ig < masked.size(); ++ig) {
                // 求和序相同（被 mask 掉的原子加 0 + 0i），理论上逐位一致；-0 用 DOUBLE_EQ。
                EXPECT_DOUBLE_EQ(masked[ig].real(), single[ig].real())
                    << "atom=" << selected << " ig=" << ig;
                EXPECT_DOUBLE_EQ(masked[ig].imag(), single[ig].imag())
                    << "atom=" << selected << " ig=" << ig;
            }
        }
    }
    // 各 mask 之和 == 单位权重（跨 rank 无关的逐 G 恒等式）。
    for (const GoldenRank& expect : golden.ranks) {
        const std::span<const double> g_cart(expect.g_cart.data(), expect.g_cart.size());
        const std::span<const double> positions(golden.atom_positions.data(),
                                                golden.atom_positions.size());
        std::vector<Complex> summed(expect.ng, Complex(0.0, 0.0));
        for (std::size_t selected = 0; selected < golden.natom; ++selected) {
            std::vector<double> mask(golden.natom, 0.0);
            mask[selected] = 1.0;
            const std::vector<Complex> part = weighted_structure_factor_of(
                g_cart, positions, std::span<const double>(mask.data(), mask.size()));
            for (std::size_t ig = 0; ig < summed.size(); ++ig) {
                summed[ig] += part[ig];
            }
        }
        const double mask_tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
        double largest = 0.0;
        EXPECT_LE(
            relative_difference_complex(summed, structure_factor_of(g_cart, positions), largest),
            mask_tol)
            << "PerSpeciesMaskSum P=" << cd.size() << " 最大绝对差 " << largest;
    }
}

// --- 硬门 10：G=0 加权 ⇒ Σ_a w_a（实数，虚部 0）--------------------------------------------
TEST(StructureFactorTest, WeightedZeroGIsWeightSum) {
    const std::vector<double> g_cart(9, 0.0); // 3 个 G = 0
    const std::vector<double> positions{0.31, -1.02, 2.13, 1.7, 0.4, -3.1, -2.9, 1.9, 0.7};
    const std::vector<double> weights{1.5, -0.25, 2.0};
    const std::vector<Complex> factor =
        weighted_structure_factor_of(std::span<const double>(g_cart.data(), g_cart.size()),
                                     std::span<const double>(positions.data(), positions.size()),
                                     std::span<const double>(weights.data(), weights.size()));
    ASSERT_EQ(factor.size(), 3U);
    double weight_sum = 0.0;
    for (const double weight : weights) {
        weight_sum += weight;
    }
    for (std::size_t ig = 0; ig < factor.size(); ++ig) {
        EXPECT_DOUBLE_EQ(factor[ig].real(), weight_sum) << "ig=" << ig;
        EXPECT_DOUBLE_EQ(factor[ig].imag(), 0.0) << "ig=" << ig;
    }
}

} // namespace
