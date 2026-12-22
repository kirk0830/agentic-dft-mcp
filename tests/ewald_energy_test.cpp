#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/ewald.h"
#include "allocation_probe.h"
#include "tolerance_mode.h"

// C++ Ewald 离子-离子能（wave-3/16a-1）：镜像 Python `adm.scf.ewald.calc_ewald_energy`。
// 硬门：
//  1. 总能对 golden `ewald_energy`（已对 Python 交叉校验 1e-11），自动 α（cubic/triclinic）
//     与显式 α（compact/neutral）双路径；
//  2. 四个分项（Σ_G/2、Σ_R/2、−Σ_{G=0}/2、−Σ_self/2）对 golden；
//  3. C++ 自枚举的 g_cart/g_squared/S_Z/pair 对 golden 输入字段（证枚举镜像 Python，不只是
//     能量凑对；S_Z 与 Python 正相位复共轭）；
//  4. α 搜索钉死（生产 α 规则 + err < 1e-7 门 + 失败状态码）；
//  5. 抗变异（漏 self/background、4π/Ω 误乘 self、G=0 误入 rec、r=0 误入 real、逐物种 Ewald
//     loop、漏 allreduce）均显著偏离；
//  6. 全局耦合（decision 9：charges 逐原子、Q=0 背景精确 0、无 species loop）；
//  7. P=1/2/4 块切分、空本地块、守卫、零热路径分配与 scratch 复用。

namespace {

using Complex = std::complex<double>;

//: 与 golden 的 house-norm 容差（Hartree）：allowance = tol·max(1, |参考量|)，按被判定量量级归一
//: （旧版是裸绝对 1e-11/1e-12；Ewald 实/倒双重和 + src/scf/ewald.cpp:493 标量 allreduce 强对消，
//: 总能 −2.32…−14.71，四分项各自 O(1) 相减 ⇒ 绝对界低于平台对消残差）。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4，全部 golden 判据逐处取最坏）：归一后最大偏差
//:   1.47e-14（serial 1.47e-14 / mpi2 1.47e-14 / mpi4 1.47e-14）。
//: serial 档求和序写死 ⇒ 选定 1e-12，裕度 6.8e1×。
//: MPI 档须吸收 ewald.cpp:493 的 allreduce 归约树重排（本地实测与 serial 同值，跨构建差异另计）
//:   ⇒ 选定 1e-11，裕度 6.8e2×。
//: 接卡 A 分档机制（ADR-0050 A1.1②）；三工具链矩阵由 CI 验证，红则按实测回填。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-11;
//: P=1 "本地即全局" 的解析锚（相对形态）保持不动，旧恒定值保留供其使用。
constexpr double ANCHOR_TOL = 1e-12;
constexpr double MUTATION_GAP = 1e-3;
constexpr double REDUCTION_FINGERPRINT = 1e-2;
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;
// --- golden（tools/gen_stress_ewald_golden.py 生成；本卡复用，不改数据/生成器）----------------
struct EwaldGolden {
    std::string name;
    std::size_t ng = 0;
    std::size_t npairs = 0;
    double volume = 0.0;
    double cutoff = 0.0;
    double alpha = 0.0;
    double total_charge = 0.0;
    double charge_squares = 0.0;
    double reciprocal_energy = 0.0; // Σ_G/2
    double real_energy = 0.0;       // Σ_R/2
    double background_energy = 0.0; // −Σ_{G=0}/2
    double self_energy = 0.0;       // −Σ_self/2
    double ewald_energy = 0.0;
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> charge_structure_factor;
    std::vector<double> pair_vectors;
    std::vector<double> pair_distances;
    std::vector<double> pair_charge_products;
};

class TokenStream {
public:
    explicit TokenStream(const std::vector<std::string>& tokens) : tokens_(tokens) {}
    bool done() const {
        return cursor_ >= tokens_.size();
    }
    std::string next() {
        return tokens_.at(cursor_++);
    }
    std::size_t next_size() {
        return static_cast<std::size_t>(std::stoull(next()));
    }
    double next_double() {
        return std::strtod(next().c_str(), nullptr);
    }
    Complex next_complex() {
        const double real = next_double();
        const double imaginary = next_double();
        return Complex(real, imaginary);
    }

private:
    const std::vector<std::string>& tokens_;
    std::size_t cursor_ = 0;
};

void load_vector(TokenStream& input, std::vector<double>& values) {
    const std::size_t count = input.next_size();
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
}

void load_complex_vector(TokenStream& input, std::vector<Complex>& values) {
    const std::size_t count = input.next_size();
    values.resize(count / 2);
    for (Complex& value : values) {
        value = input.next_complex();
    }
}

void drop_vector(TokenStream& input) {
    const std::size_t count = input.next_size();
    for (std::size_t index = 0; index < count; ++index) {
        input.next();
    }
}

bool load_golden(const std::string& path, EwaldGolden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    TokenStream input(tokens);
    while (!input.done()) {
        const std::string key = input.next();
        if (key == "version") {
            input.next_size();
        } else if (key == "case") {
            golden.name = input.next();
        } else if (key == "reference") {
            input.next();
        } else if (key == "impose_cubic" || key == "ng" || key == "npairs") {
            const std::size_t value = input.next_size();
            if (key == "ng") {
                golden.ng = value;
            } else if (key == "npairs") {
                golden.npairs = value;
            }
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            golden.cutoff = input.next_double();
        } else if (key == "alpha") {
            golden.alpha = input.next_double();
        } else if (key == "fd_step") {
            input.next_double();
        } else if (key == "total_charge") {
            golden.total_charge = input.next_double();
        } else if (key == "charge_squares") {
            golden.charge_squares = input.next_double();
        } else if (key == "ewald_reciprocal_energy") {
            golden.reciprocal_energy = input.next_double();
        } else if (key == "ewald_real_energy") {
            golden.real_energy = input.next_double();
        } else if (key == "ewald_background_energy") {
            golden.background_energy = input.next_double();
        } else if (key == "ewald_self_energy") {
            golden.self_energy = input.next_double();
        } else if (key == "ewald_energy") {
            golden.ewald_energy = input.next_double();
        } else if (key == "g_cart") {
            load_vector(input, golden.g_cart);
        } else if (key == "g_squared") {
            load_vector(input, golden.g_squared);
        } else if (key == "charge_structure_factor") {
            load_complex_vector(input, golden.charge_structure_factor);
        } else if (key == "pair_vectors") {
            load_vector(input, golden.pair_vectors);
        } else if (key == "pair_distances") {
            load_vector(input, golden.pair_distances);
        } else if (key == "pair_charge_products") {
            load_vector(input, golden.pair_charge_products);
        } else if (key == "analytic_ewald" || key == "analytic_ewald_rec_flipped" ||
                   key == "analytic_ewald_real_flipped" || key == "analytic_ewald_flux_flipped" ||
                   key == "analytic_ewald_background_power_wrong" || key == "fd_ewald") {
            drop_vector(input);
        } else if (key == "trace_fd_ewald") {
            input.next_double();
        } else {
            return false;
        }
    }
    return golden.ng * 3 == golden.g_cart.size() && golden.ng == golden.g_squared.size() &&
           golden.ng == golden.charge_structure_factor.size() &&
           golden.npairs * 3 == golden.pair_vectors.size() &&
           golden.npairs == golden.pair_distances.size() &&
           golden.npairs == golden.pair_charge_products.size();
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress_ewald/" + name + ".txt";
}

// --- 用例定义：与 tools/gen_stress_ewald_golden.py 的 CASES 逐字节一致 ------------------------
struct EwaldCase {
    const char* name;
    std::array<double, 9> cell;
    std::vector<double> charges;
    std::vector<double> fractional; // natom*3
    double cutoff;
    double alpha; // 0 ⇒ 自动搜索（生产路径）
};

std::vector<EwaldCase> ewald_cases() {
    return {
        {"cubic_symmetric",
         {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0},
         {4.0},
         {0.0, 0.0, 0.0},
         8.0,
         0.0},
        {"triclinic_general",
         {4.0, 0.0, 0.0, 0.6, 5.0, 0.0, 0.2, 0.4, 6.5},
         {4.0, 3.0, 5.0},
         {0.0, 0.0, 0.0, 0.173, 0.361, 0.529, 0.611, 0.107, 0.883},
         10.0,
         0.0},
        {"compact_triclinic",
         {3.2, 0.0, 0.0, 0.4, 3.8, 0.0, 0.1, 0.3, 4.1},
         {2.0, 1.0},
         {0.05, 0.1, 0.15, 0.55, 0.45, 0.6},
         6.0,
         0.3},
        {"neutral_two_sites",
         {6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0},
         {2.0, -2.0},
         {0.1, 0.2, 0.3, 0.6, 0.55, 0.5},
         6.0,
         0.3},
    };
}

EwaldCase find_case(const std::string& name) {
    for (const EwaldCase& ewald_case : ewald_cases()) {
        if (name == ewald_case.name) {
            return ewald_case;
        }
    }
    return {};
}

std::vector<double> positions_from_fractional(const EwaldCase& ewald_case) {
    const std::size_t natom = ewald_case.charges.size();
    std::vector<double> positions(natom * 3, 0.0);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            for (std::size_t direction = 0; direction < 3; ++direction) {
                positions[atom * 3 + coordinate] += ewald_case.fractional[atom * 3 + direction] *
                                                    ewald_case.cell[direction * 3 + coordinate];
            }
        }
    }
    return positions;
}

struct BlockSlice {
    std::size_t start = 0;
    std::size_t stop = 0;
    std::size_t size() const {
        return stop - start;
    }
};

BlockSlice block_slice(std::size_t total, int rank, int nrank) {
    const std::size_t denominator = static_cast<std::size_t>(nrank);
    const std::size_t numerator = static_cast<std::size_t>(rank);
    return BlockSlice{total * numerator / denominator, total * (numerator + 1) / denominator};
}

// --- 调用方预分配 scratch（容量由 ewald_g_capacity / ewald_pair_capacity 给出）------------------
struct EwaldBuffer {
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> charge_structure_factor;
    std::vector<double> pair_vectors;
    std::vector<double> pair_distances;
    std::vector<double> pair_charge_products;
};

EwaldBuffer make_buffer(const EwaldCase& ewald_case, double alpha, double fill,
                        std::size_t g_slack = 0, std::size_t pair_slack = 0) {
    EwaldBuffer buffer;
    const std::size_t g_capacity =
        adm::ewald_g_capacity(ewald_case.cell, ewald_case.cutoff) + g_slack;
    const std::size_t pair_capacity =
        adm::ewald_pair_capacity(ewald_case.cell, alpha, ewald_case.charges.size()) + pair_slack;
    buffer.g_cart.assign(g_capacity * 3, fill);
    buffer.g_squared.assign(g_capacity, fill);
    buffer.charge_structure_factor.assign(g_capacity, Complex(fill, fill));
    buffer.pair_vectors.assign(pair_capacity * 3, fill);
    buffer.pair_distances.assign(pair_capacity, fill);
    buffer.pair_charge_products.assign(pair_capacity, fill);
    return buffer;
}

adm::EwaldStatus call_energy(const adm::CommunicationDomain& cd, const EwaldCase& ewald_case,
                             const std::vector<double>& positions, double alpha,
                             EwaldBuffer& buffer, double& energy) {
    energy = std::numeric_limits<double>::quiet_NaN();
    return adm::calc_ewald_energy(cd, ewald_case.cell, positions, ewald_case.charges,
                                  ewald_case.cutoff, alpha, buffer.g_cart, buffer.g_squared,
                                  buffer.charge_structure_factor, buffer.pair_vectors,
                                  buffer.pair_distances, buffer.pair_charge_products, energy);
}

struct EnergyTerms {
    double reciprocal = 0.0; // Σ_G/2
    double real = 0.0;       // Σ_R/2
    double background = 0.0; // −Σ_{G=0}/2
    double self = 0.0;       // −Σ_self/2
};

double charge_total_of(const EwaldCase& ewald_case) {
    double total = 0.0;
    for (const double charge : ewald_case.charges) {
        total += charge;
    }
    return total;
}

double charge_squares_of(const EwaldCase& ewald_case) {
    double squares = 0.0;
    for (const double charge : ewald_case.charges) {
        squares += charge * charge;
    }
    return squares;
}

//: 从**内核自枚举**的本地块独立重建四个分项（各 rank 本地部分和 + allreduce）。
EnergyTerms compute_terms(const adm::CommunicationDomain& cd, const EwaldBuffer& buffer,
                          std::size_t g_count, std::size_t pair_count, double alpha,
                          const EwaldCase& ewald_case) {
    const double volume = std::abs(ewald_case.cell[0] * (ewald_case.cell[4] * ewald_case.cell[8] -
                                                         ewald_case.cell[5] * ewald_case.cell[7]) -
                                   ewald_case.cell[1] * (ewald_case.cell[3] * ewald_case.cell[8] -
                                                         ewald_case.cell[5] * ewald_case.cell[6]) +
                                   ewald_case.cell[2] * (ewald_case.cell[3] * ewald_case.cell[7] -
                                                         ewald_case.cell[4] * ewald_case.cell[6]));
    double local_reciprocal = 0.0;
    for (std::size_t ig = 0; ig < g_count; ++ig) {
        const double squared = buffer.g_squared[ig];
        if (!(squared > 0.0)) {
            continue;
        }
        local_reciprocal += std::norm(buffer.charge_structure_factor[ig]) *
                            std::exp(-0.25 * squared / alpha) / squared;
    }
    double global_reciprocal = 0.0;
    adm::allreduce(cd, &local_reciprocal, &global_reciprocal, 1);
    EnergyTerms terms;
    terms.reciprocal = 2.0 * std::numbers::pi / volume * global_reciprocal;

    const double root_alpha = std::sqrt(alpha);
    double local_real = 0.0;
    for (std::size_t pair_index = 0; pair_index < pair_count; ++pair_index) {
        const double distance = buffer.pair_distances[pair_index];
        local_real +=
            buffer.pair_charge_products[pair_index] * std::erfc(root_alpha * distance) / distance;
    }
    double global_real = 0.0;
    adm::allreduce(cd, &local_real, &global_real, 1);
    terms.real = 0.5 * global_real;

    const double charge_total = charge_total_of(ewald_case);
    const double charge_squares = charge_squares_of(ewald_case);
    terms.background = -0.5 * COULOMB_FACTOR / volume * charge_total * charge_total / (4.0 * alpha);
    terms.self = -std::sqrt(alpha / std::numbers::pi) * charge_squares;
    return terms;
}

double determinant_of(const std::array<double, 9>& cell) {
    return std::abs(cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                    cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                    cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]));
}

// --- 硬门 1/2/3：总能 + 四分项 + 自枚举输入对 golden ------------------------------------------
class EwaldEnergyGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(EwaldEnergyGoldenTest, MatchesGoldenEnergyTermsAndEnumeration) {
    const adm::CommunicationDomain cd;
    EwaldGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    const EwaldCase ewald_case = find_case(name);
    ASSERT_NE(ewald_case.name, nullptr) << name;
    const std::vector<double> positions = positions_from_fractional(ewald_case);
    // house norm + serial/MPI 分档（卡 A 机制）：先算常数再比较，禁断言内反复选档。
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const auto near_golden = [&](double actual, double reference, const char* label,
                                 std::size_t index) {
        EXPECT_NEAR(actual, reference,
                    tol * std::max(1.0, std::abs(reference)))
            << name << " " << label << " index=" << index;
    };

    const double charge_total = charge_total_of(ewald_case);
    const double g_max = std::sqrt(2.0 * ewald_case.cutoff);
    ASSERT_NEAR(charge_total, golden.total_charge,
                tol * std::max(1.0, std::abs(golden.total_charge)));
    ASSERT_NEAR(charge_squares_of(ewald_case), golden.charge_squares,
                tol * std::max(1.0, std::abs(golden.charge_squares)));

    // 自动 α 路径钉死：生产用例（cubic/triclinic）必须选出 golden 的 α。
    if (ewald_case.alpha <= 0.0) {
        double selected = 0.0;
        ASSERT_EQ(adm::select_ewald_alpha(charge_total, g_max, selected), adm::EwaldStatus::OK);
        EXPECT_NEAR(selected, golden.alpha,
                    tol * std::max(1.0, std::abs(golden.alpha)))
            << name << "：自动 α 与 golden 不符";
    }

    EwaldBuffer buffer = make_buffer(ewald_case, golden.alpha, 0.0);
    double energy = 0.0;
    ASSERT_EQ(call_energy(cd, ewald_case, positions, ewald_case.alpha, buffer, energy),
              adm::EwaldStatus::OK)
        << name;
    EXPECT_TRUE(std::isfinite(energy)) << name;
    EXPECT_NEAR(energy, golden.ewald_energy,
                tol * std::max(1.0, std::abs(golden.ewald_energy)))
        << name << "：calc_ewald_energy vs golden ewald_energy";

    // 双路径：自动 α 用例（入参 NaN）再喂同一 α 的显式值，两条入参路径必须同结果。
    if (ewald_case.alpha <= 0.0) {
        EwaldBuffer explicit_buffer = make_buffer(ewald_case, golden.alpha, 0.0);
        double explicit_energy = 0.0;
        ASSERT_EQ(
            call_energy(cd, ewald_case, positions, golden.alpha, explicit_buffer, explicit_energy),
            adm::EwaldStatus::OK);
        EXPECT_NEAR(explicit_energy, energy,
                    tol * std::max(1.0, std::abs(energy)))
            << name << "：显式 α 与自动 α 路径不一致";
    }

    // 枚举机制对 golden：逐块比较全局索引 [start, stop)。
    const BlockSlice g_slice = block_slice(golden.ng, cd.rank(), cd.size());
    const BlockSlice pair_slice = block_slice(golden.npairs, cd.rank(), cd.size());
    std::size_t g_count = 0;
    ASSERT_EQ(adm::enumerate_ewald_g(cd, ewald_case.cell, positions, ewald_case.charges,
                                     ewald_case.cutoff, buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, g_count),
              adm::EwaldStatus::OK);
    EXPECT_EQ(g_count, g_slice.size()) << name << "：本地 G 块大小与 golden 切分不符";
    double global_g_count = static_cast<double>(g_count);
    double reduced_g_count = 0.0;
    adm::allreduce(cd, &global_g_count, &reduced_g_count, 1);
    EXPECT_EQ(static_cast<std::size_t>(std::llround(reduced_g_count)), golden.ng) << name;

    for (std::size_t local = 0; local < g_count; ++local) {
        const std::size_t global = g_slice.start + local;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            const double expected = golden.g_cart[global * 3 + coordinate];
            near_golden(buffer.g_cart[local * 3 + coordinate], expected, "g_cart", global);
        }
        double squared = 0.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            const double value = buffer.g_cart[local * 3 + coordinate];
            squared += value * value;
        }
        near_golden(buffer.g_squared[local], golden.g_squared[global], "g_squared", global);
        near_golden(buffer.g_squared[local], squared, "g_squared vs |g_cart|^2", global);
        // S_Z：structure_factor 是负相位 e^{−iG·R}，golden 是正相位 ⇒ 实部同、虚部反号。
        const Complex expected = golden.charge_structure_factor[global];
        const Complex actual = buffer.charge_structure_factor[local];
        near_golden(actual.real(), expected.real(), "S_Z real", global);
        near_golden(actual.imag(), -expected.imag(), "S_Z imag", global);
    }

    std::size_t pair_count = 0;
    ASSERT_EQ(adm::enumerate_ewald_pairs(cd, ewald_case.cell, positions, ewald_case.charges,
                                         golden.alpha, buffer.pair_vectors, buffer.pair_distances,
                                         buffer.pair_charge_products, pair_count),
              adm::EwaldStatus::OK);
    EXPECT_EQ(pair_count, pair_slice.size()) << name << "：本地 pair 块大小与 golden 切分不符";
    double global_pair_count = static_cast<double>(pair_count);
    double reduced_pair_count = 0.0;
    adm::allreduce(cd, &global_pair_count, &reduced_pair_count, 1);
    EXPECT_EQ(static_cast<std::size_t>(std::llround(reduced_pair_count)), golden.npairs) << name;

    for (std::size_t local = 0; local < pair_count; ++local) {
        const std::size_t global = pair_slice.start + local;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            const double expected = golden.pair_vectors[global * 3 + coordinate];
            near_golden(buffer.pair_vectors[local * 3 + coordinate], expected, "pair_vectors",
                        global);
        }
        const double expected_distance = golden.pair_distances[global];
        near_golden(buffer.pair_distances[local], expected_distance, "pair_distances", global);
        EXPECT_GT(buffer.pair_distances[local], 1e-12) << name << "：r = 0 自能项必须被排除";
        near_golden(buffer.pair_charge_products[local], golden.pair_charge_products[global],
                    "pair_charge_products", global);
    }

    // 四分项对 golden（从自枚举数据独立重建）。
    const EnergyTerms terms =
        compute_terms(cd, buffer, g_count, pair_count, golden.alpha, ewald_case);
    near_golden(terms.reciprocal, golden.reciprocal_energy, "Σ_G/2", 0);
    near_golden(terms.real, golden.real_energy, "Σ_R/2", 0);
    near_golden(terms.background, golden.background_energy, "−Σ_{G=0}/2", 0);
    near_golden(terms.self, golden.self_energy, "−Σ_self/2", 0);
    const double terms_sum = terms.reciprocal + terms.real + terms.background + terms.self;
    EXPECT_NEAR(terms_sum, golden.ewald_energy,
                tol * std::max(1.0, std::abs(golden.ewald_energy)))
        << name << "：四项分解与 Python 参考总能量不一致";
}

INSTANTIATE_TEST_SUITE_P(Golden, EwaldEnergyGoldenTest,
                         ::testing::Values("cubic_symmetric", "triclinic_general",
                                           "compact_triclinic", "neutral_two_sites"));

// --- 硬门 4：α 搜索钉死 ----------------------------------------------------------------------
TEST(EwaldAlphaTest, ProductionRuleGateAndFailure) {
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    EwaldGolden cubic;
    ASSERT_TRUE(load_golden(golden_path("cubic_symmetric"), cubic));
    EwaldGolden triclinic;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), triclinic));

    for (const EwaldGolden* golden : {&cubic, &triclinic}) {
        double alpha = 0.0;
        ASSERT_EQ(
            adm::select_ewald_alpha(golden->total_charge, std::sqrt(2.0 * golden->cutoff), alpha),
            adm::EwaldStatus::OK);
        EXPECT_NEAR(alpha, golden->alpha,
                    tol * std::max(1.0, std::abs(golden->alpha)))
            << golden->name << "：生产 α 规则";
        const auto truncation_error = [](double charge_total, double g_max, double value) {
            const double tail = std::erfc(g_max / (2.0 * std::sqrt(value)));
            return 2.0 * charge_total * charge_total * std::sqrt(2.0 * value / std::numbers::pi) *
                   tail;
        };
        const double g_max = std::sqrt(2.0 * golden->cutoff);
        EXPECT_LT(truncation_error(golden->total_charge, g_max, alpha), 1e-7)
            << golden->name << "：选中 α 必须满足 err < 1e-7";
        EXPECT_GE(truncation_error(golden->total_charge, g_max, alpha + 0.1), 1e-7)
            << golden->name << "：α + 0.1 必须已不满足门限（首个满足者）";
    }

    // G_max 太小 / 电荷太多：α 降到下界仍不满足 ⇒ 显式失败状态码（不静默返回坏数）。
    double alpha = 0.0;
    EXPECT_EQ(adm::select_ewald_alpha(1.0, 1e-6, alpha), adm::EwaldStatus::ALPHA_NOT_FOUND);
    EXPECT_EQ(adm::select_ewald_alpha(1e6, 0.5, alpha), adm::EwaldStatus::ALPHA_NOT_FOUND);
    EXPECT_EQ(adm::select_ewald_alpha(1.0, 0.0, alpha), adm::EwaldStatus::BAD_VALUE);
    EXPECT_EQ(adm::select_ewald_alpha(std::numeric_limits<double>::quiet_NaN(), 1.0, alpha),
              adm::EwaldStatus::BAD_VALUE);
}

// 浮点累减边界（镜像 Python E1）：仅 α=0.10 满足门限时返回字面值 0.10，而不是提前失败。
TEST(EwaldAlphaTest, BoundaryStepEvaluatedAtLiteralMinimum) {
    const auto truncation_error = [](double charge_total, double g_max, double value) {
        const double tail = std::erfc(g_max / (2.0 * std::sqrt(value)));
        return 2.0 * charge_total * charge_total * std::sqrt(2.0 * value / std::numbers::pi) * tail;
    };
    // Q = 1, G_max = 2.4：err(0.2) ≈ 1.05e-4 ≥ 1e-7（前 28 档全拒绝），
    // err(0.1) ≈ 4.05e-8 < 1e-7（边界档 α=0.10 合法）。
    EXPECT_GE(truncation_error(1.0, 2.4, 0.2), 1e-7);
    EXPECT_LT(truncation_error(1.0, 2.4, 0.1), 1e-7);
    double selected = 0.0;
    ASSERT_EQ(adm::select_ewald_alpha(1.0, 2.4, selected), adm::EwaldStatus::OK);
    EXPECT_EQ(selected, 0.10);
}

// 边界档 α=0.10 也不满足门限时仍返回失败状态码（Q = 1, G_max = 1.0）。
TEST(EwaldAlphaTest, BoundaryStillFailsAtMinimumAlpha) {
    const double tail = std::erfc(1.0 / (2.0 * std::sqrt(0.1)));
    const double error_at_alpha_minimum = 2.0 * std::sqrt(2.0 * 0.1 / std::numbers::pi) * tail;
    EXPECT_GE(error_at_alpha_minimum, 1e-7);
    double selected = 0.0;
    EXPECT_EQ(adm::select_ewald_alpha(1.0, 1.0, selected), adm::EwaldStatus::ALPHA_NOT_FOUND);
}

// 边界修复不得改变现行可返回档位的浮点值（逐位钉死累减序列）。
TEST(EwaldAlphaTest, ExistingLevelsBitwiseUnchanged) {
    double middle = 0.0;
    ASSERT_EQ(adm::select_ewald_alpha(8.0, 8.0, middle), adm::EwaldStatus::OK);
    // 中间档（2.90 − 21 次 0.10 的累减值）
    EXPECT_EQ(middle, 0.7999999999999984);
    double closest = 0.0;
    ASSERT_EQ(adm::select_ewald_alpha(2.0, 4.0, closest), adm::EwaldStatus::OK);
    // 紧邻边界档的最后成功档（2.90 − 27 次 0.10 的累减值）
    EXPECT_EQ(closest, 0.19999999999999848);
}

TEST(EwaldAlphaTest, EnergyIsAlphaIndependentWithinSupport) {
    const adm::CommunicationDomain cd;
    const EwaldCase ewald_case = find_case("cubic_symmetric");
    const std::vector<double> positions = positions_from_fractional(ewald_case);
    double selected = 0.0;
    ASSERT_EQ(adm::select_ewald_alpha(charge_total_of(ewald_case),
                                      std::sqrt(2.0 * ewald_case.cutoff), selected),
              adm::EwaldStatus::OK);
    EwaldBuffer auto_buffer = make_buffer(ewald_case, selected, 0.0);
    double auto_energy = 0.0;
    ASSERT_EQ(call_energy(cd, ewald_case, positions, 0.0, auto_buffer, auto_energy),
              adm::EwaldStatus::OK);
    EwaldBuffer explicit_buffer = make_buffer(ewald_case, 0.25, 0.0);
    double explicit_energy = 0.0;
    ASSERT_EQ(call_energy(cd, ewald_case, positions, 0.25, explicit_buffer, explicit_energy),
              adm::EwaldStatus::OK);
    EXPECT_NEAR(auto_energy, explicit_energy, 1e-6)
        << "G_max 支撑得住时能量应与 α 无关（截断误差 ~2e-7）";
}

// --- 硬门 5：抗变异（用自枚举数据构造错项，量级必须显著）---------------------------------------
TEST(EwaldMutationTest, WrongTermsDeviateFromGolden) {
    const adm::CommunicationDomain cd;
    for (const char* name :
         {"cubic_symmetric", "triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        EwaldGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const EwaldCase ewald_case = find_case(name);
        const std::vector<double> positions = positions_from_fractional(ewald_case);
        EwaldBuffer buffer = make_buffer(ewald_case, golden.alpha, 0.0);
        double energy = 0.0;
        ASSERT_EQ(call_energy(cd, ewald_case, positions, golden.alpha, buffer, energy),
                  adm::EwaldStatus::OK);
        std::size_t g_count = 0;
        ASSERT_EQ(adm::enumerate_ewald_g(cd, ewald_case.cell, positions, ewald_case.charges,
                                         ewald_case.cutoff, buffer.g_cart, buffer.g_squared,
                                         buffer.charge_structure_factor, g_count),
                  adm::EwaldStatus::OK);
        std::size_t pair_count = 0;
        ASSERT_EQ(adm::enumerate_ewald_pairs(cd, ewald_case.cell, positions, ewald_case.charges,
                                             golden.alpha, buffer.pair_vectors,
                                             buffer.pair_distances, buffer.pair_charge_products,
                                             pair_count),
                  adm::EwaldStatus::OK);
        const EnergyTerms terms =
            compute_terms(cd, buffer, g_count, pair_count, golden.alpha, ewald_case);
        const double charge_total = charge_total_of(ewald_case);
        const double volume = determinant_of(ewald_case.cell);

        // ① 漏 self。
        const double missing_self = energy - terms.self;
        EXPECT_GT(std::abs(missing_self - energy), MUTATION_GAP) << name << "：漏 self 不可分辨";

        // ② 漏 background（Q = 0 时该项精确为 0，此时 mutant 与正确值逐位相同）。
        const double missing_background = energy - terms.background;
        if (charge_total != 0.0) {
            EXPECT_GT(std::abs(missing_background - energy), MUTATION_GAP)
                << name << "：漏 background 不可分辨";
        } else {
            EXPECT_DOUBLE_EQ(missing_background, energy) << name << "：Q = 0 时背景必须精确为 0";
        }

        // ③ 4π/Ω 误乘到自能项（自能不被 4π/Ω 缩放）。
        const double scaled_self = energy - terms.self + terms.self * COULOMB_FACTOR / volume;
        EXPECT_GT(std::abs(scaled_self - energy), MUTATION_GAP)
            << name << "：4π/Ω 误乘 self 不可分辨";

        // ④ G=0 误入 Σ_G：1/G² 发散（本卡用逐位同式 loop，未掩码者得非有限值）。
        double reciprocal_with_zero = 0.0;
        for (std::size_t ig = 0; ig < g_count; ++ig) {
            const double squared = buffer.g_squared[ig];
            reciprocal_with_zero += std::norm(buffer.charge_structure_factor[ig]) *
                                    std::exp(-0.25 * squared / golden.alpha) / squared;
        }
        double global_with_zero = 0.0;
        adm::allreduce(cd, &reciprocal_with_zero, &global_with_zero, 1);
        const double energy_with_zero =
            0.5 * (COULOMB_FACTOR / volume * global_with_zero + 2.0 * terms.real +
                   2.0 * terms.background + 2.0 * terms.self);
        EXPECT_FALSE(std::isfinite(energy_with_zero))
            << name << "：G=0 未掩码必须发散（内核掩码是必要条件）";

        // ⑤ r=0 自能误入 Σ_R：erfc(0)/0 发散（内核的 r > 1e-12 守卫是必要条件）。
        const double zero_distance = positions[0] - positions[0];
        const double self_pair = std::erfc(0.0 * zero_distance) * ewald_case.charges[0] *
                                 ewald_case.charges[0] / zero_distance;
        const double energy_with_self_pair = energy + 0.5 * self_pair;
        EXPECT_FALSE(std::isfinite(energy_with_self_pair)) << name << "：r=0 未排除必须发散";

        // ⑥ 漏 allreduce（P ≥ 2 时本地部分和 ≠ 全局通量和）。
        double local_reciprocal = 0.0;
        for (std::size_t ig = 0; ig < g_count; ++ig) {
            const double squared = buffer.g_squared[ig];
            if (squared > 0.0) {
                local_reciprocal += std::norm(buffer.charge_structure_factor[ig]) *
                                    std::exp(-0.25 * squared / golden.alpha) / squared;
            }
        }
        double local_real = 0.0;
        for (std::size_t pair_index = 0; pair_index < pair_count; ++pair_index) {
            const double distance = buffer.pair_distances[pair_index];
            local_real += buffer.pair_charge_products[pair_index] *
                          std::erfc(std::sqrt(golden.alpha) * distance) / distance;
        }
        const double global_flux = terms.reciprocal + terms.real;
        const double local_flux = 0.5 * (COULOMB_FACTOR / volume * local_reciprocal + local_real);
        if (cd.size() > 1) {
            EXPECT_GT(std::abs(local_flux - global_flux),
                      REDUCTION_FINGERPRINT * std::max(std::abs(global_flux), 1e-12))
                << name << "：本地部分和与全局通量和几乎相同，抓不到缺 allreduce";
        } else {
            EXPECT_NEAR(local_flux, global_flux, ANCHOR_TOL * std::max(1.0, std::abs(global_flux)))
                << name << "：P=1 时本地即全局";
        }
    }
}

// --- 硬门 6：全局耦合（decision 9）-----------------------------------------------------------
TEST(EwaldCouplingTest, PerSpeciesLoopIsDetectablyWrong) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const char* name :
         {"cubic_symmetric", "triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        EwaldGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const EwaldCase ewald_case = find_case(name);
        const std::vector<double> positions = positions_from_fractional(ewald_case);
        EwaldBuffer buffer = make_buffer(ewald_case, golden.alpha, 0.0);
        double energy = 0.0;
        ASSERT_EQ(call_energy(cd, ewald_case, positions, golden.alpha, buffer, energy),
                  adm::EwaldStatus::OK);
        EXPECT_NEAR(energy, golden.ewald_energy,
                    tol * std::max(1.0, std::abs(golden.ewald_energy)))
            << name << "：逐原子 charges 直接进全局 Ewald（无 species 维）";

        // 逐物种 loop 的错误做法：对每个原子单独算一份 Ewald 再相加（跨物种 pair 全漏）。
        double species_sum = 0.0;
        for (std::size_t species = 0; species < ewald_case.charges.size(); ++species) {
            EwaldCase single = ewald_case;
            single.charges.assign(ewald_case.charges.size(), 0.0);
            single.charges[species] = ewald_case.charges[species];
            EwaldBuffer single_buffer = make_buffer(single, golden.alpha, 0.0);
            double single_energy = 0.0;
            ASSERT_EQ(
                call_energy(cd, single, positions, golden.alpha, single_buffer, single_energy),
                adm::EwaldStatus::OK);
            species_sum += single_energy;
        }
        if (ewald_case.charges.size() == 1) {
            EXPECT_DOUBLE_EQ(species_sum, energy) << name << "：单物种时两者必须相同";
        } else {
            EXPECT_GT(std::abs(species_sum - energy), MUTATION_GAP)
                << name << "：逐物种 Ewald loop（决策 9 违例）必须显著偏离；实测 "
                << std::abs(species_sum - energy);
        }
    }
}

TEST(EwaldCouplingTest, NeutralSystemHasExactZeroBackground) {
    const adm::CommunicationDomain cd;
    EwaldGolden golden;
    ASSERT_TRUE(load_golden(golden_path("neutral_two_sites"), golden));
    const EwaldCase ewald_case = find_case("neutral_two_sites");
    EXPECT_DOUBLE_EQ(charge_total_of(ewald_case), 0.0);
    const double background = COULOMB_FACTOR / determinant_of(ewald_case.cell) *
                              charge_total_of(ewald_case) * charge_total_of(ewald_case) /
                              (4.0 * golden.alpha);
    EXPECT_DOUBLE_EQ(background, 0.0) << "Q = 0 ⇒ 背景项精确为 0";
    EXPECT_DOUBLE_EQ(golden.background_energy, 0.0);
}

// --- 硬门 7：守卫 / 状态码 -------------------------------------------------------------------
TEST(EwaldGuardTest, RejectsBadShapesValuesAndAlphaFailure) {
    const adm::CommunicationDomain cd;
    const EwaldCase cubic = find_case("cubic_symmetric");
    const std::vector<double> positions = positions_from_fractional(cubic);
    const std::array<double, 9> singular{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    EwaldBuffer buffer = make_buffer(cubic, 0.3, 0.0);
    double energy = 0.0;
    EXPECT_EQ(adm::calc_ewald_energy(cd, std::span<const double>(cubic.cell.data(), 8), positions,
                                     cubic.charges, cubic.cutoff, 0.3, buffer.g_cart,
                                     buffer.g_squared, buffer.charge_structure_factor,
                                     buffer.pair_vectors, buffer.pair_distances,
                                     buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_ewald_energy(
                  cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                  std::span<double>(buffer.g_cart.data(), buffer.g_cart.size() - 1),
                  buffer.g_squared, buffer.charge_structure_factor, buffer.pair_vectors,
                  buffer.pair_distances, buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                                     buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, buffer.pair_vectors,
                                     std::span<double>{}, buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                                     buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, buffer.pair_vectors,
                                     buffer.pair_distances, std::span<double>{}, energy),
              adm::EwaldStatus::BAD_SHAPE);
    // 容量不足：只给 3 个 double 的 g_cart（capacity = 1）。
    std::vector<double> narrow_g_cart(3, 0.0);
    std::vector<double> narrow_g_squared(1, 0.0);
    std::vector<Complex> narrow_structure(1, Complex(0.0, 0.0));
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                                     narrow_g_cart, narrow_g_squared, narrow_structure,
                                     buffer.pair_vectors, buffer.pair_distances,
                                     buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(
        adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                               buffer.g_cart, buffer.g_squared, buffer.charge_structure_factor,
                               std::span<double>(buffer.pair_vectors.data(), 2),
                               std::span<double>(buffer.pair_distances.data(), 0),
                               std::span<double>(buffer.pair_charge_products.data(), 0), energy),
        adm::EwaldStatus::BAD_SHAPE);

    // 数值非法。
    EXPECT_EQ(adm::calc_ewald_energy(cd, singular, positions, cubic.charges, cubic.cutoff, 0.3,
                                     buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, buffer.pair_vectors,
                                     buffer.pair_distances, buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, 0.0, 0.3,
                                     buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, buffer.pair_vectors,
                                     buffer.pair_distances, buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges,
                                     std::numeric_limits<double>::quiet_NaN(), 0.3, buffer.g_cart,
                                     buffer.g_squared, buffer.charge_structure_factor,
                                     buffer.pair_vectors, buffer.pair_distances,
                                     buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, cubic.cutoff,
                                     std::numeric_limits<double>::infinity(), buffer.g_cart,
                                     buffer.g_squared, buffer.charge_structure_factor,
                                     buffer.pair_vectors, buffer.pair_distances,
                                     buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_VALUE);
    std::vector<double> invalid_charges = cubic.charges;
    invalid_charges[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, invalid_charges, cubic.cutoff, 0.3,
                                     buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, buffer.pair_vectors,
                                     buffer.pair_distances, buffer.pair_charge_products, energy),
              adm::EwaldStatus::BAD_VALUE);

    // 自动 α 失败（G_max 太小）⇒ 显式状态码，不静默返回坏数。
    EXPECT_EQ(adm::calc_ewald_energy(cd, cubic.cell, positions, cubic.charges, 1e-12, 0.0,
                                     buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, buffer.pair_vectors,
                                     buffer.pair_distances, buffer.pair_charge_products, energy),
              adm::EwaldStatus::ALPHA_NOT_FOUND);

    // 容量 helper 对非法输入返回 0。
    EXPECT_EQ(adm::ewald_g_capacity(singular, 8.0), 0U);
    EXPECT_EQ(adm::ewald_g_capacity(cubic.cell, -1.0), 0U);
    EXPECT_EQ(adm::ewald_pair_capacity(singular, 0.3, 1), 0U);
    EXPECT_EQ(adm::ewald_pair_capacity(cubic.cell, -0.3, 1), 0U);
    EXPECT_EQ(adm::ewald_pair_capacity(cubic.cell, 0.3, 0), 0U);
}

// --- 硬门 8：空本地块 / 全空 pair 列表的合法退化 ----------------------------------------------
TEST(EwaldDegenerateTest, EmptyLocalBlocksAndNoPairsStayFinite) {
    const adm::CommunicationDomain cd;
    // G_max 极小 ⇒ 全局只有 G=0（P=4 时只落在 rank 3）；α 极大 ⇒ r_max = 0.4 < 最近镜像 50。
    EwaldCase degenerate{"degenerate", {50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0},
                         {1.0},        {0.0, 0.0, 0.0},
                         1e-3,         100.0};
    const std::vector<double> positions = positions_from_fractional(degenerate);
    EwaldBuffer buffer = make_buffer(degenerate, degenerate.alpha, 0.0);
    EXPECT_EQ(adm::ewald_g_capacity(degenerate.cell, degenerate.cutoff), 27U);
    EXPECT_EQ(adm::ewald_pair_capacity(degenerate.cell, degenerate.alpha, 1), 27U);

    std::size_t g_count = 0;
    ASSERT_EQ(adm::enumerate_ewald_g(cd, degenerate.cell, positions, degenerate.charges,
                                     degenerate.cutoff, buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, g_count),
              adm::EwaldStatus::OK);
    double local_g_count = static_cast<double>(g_count);
    double total_g_count = 0.0;
    adm::allreduce(cd, &local_g_count, &total_g_count, 1);
    EXPECT_EQ(static_cast<std::size_t>(std::llround(total_g_count)), 1U) << "只有 G = 0";
    std::size_t pair_count = 0;
    ASSERT_EQ(adm::enumerate_ewald_pairs(cd, degenerate.cell, positions, degenerate.charges,
                                         degenerate.alpha, buffer.pair_vectors,
                                         buffer.pair_distances, buffer.pair_charge_products,
                                         pair_count),
              adm::EwaldStatus::OK);
    EXPECT_EQ(pair_count, 0U) << "α 极大 ⇒ r_max 内无周期镜像 pair";

    double energy = 0.0;
    ASSERT_EQ(call_energy(cd, degenerate, positions, degenerate.alpha, buffer, energy),
              adm::EwaldStatus::OK);
    const double volume = 125000.0;
    const double background = COULOMB_FACTOR / volume * degenerate.charges[0] *
                              degenerate.charges[0] / (4.0 * degenerate.alpha);
    const double self_energy = 2.0 * std::sqrt(degenerate.alpha / std::numbers::pi) *
                               degenerate.charges[0] * degenerate.charges[0];
    const double expected = 0.5 * (0.0 + 0.0 - background - self_energy);
    EXPECT_TRUE(std::isfinite(energy));
    EXPECT_NEAR(energy, expected, 1e-12 * std::max(1.0, std::abs(expected)))
        << "空 pair / 仅 G=0：只剩背景与自能";
}

// --- 硬门 9：零热路径分配 + scratch 复用（含尾部哨兵）------------------------------------------
TEST(EwaldMemoryTest, ZeroAllocationScratchReuseAndTailSentinels) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    EwaldGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const EwaldCase ewald_case = find_case("triclinic_general");
    const std::vector<double> positions = positions_from_fractional(ewald_case);
    constexpr std::size_t TAIL = 7;
    EwaldBuffer buffer = make_buffer(ewald_case, golden.alpha, 0.0, TAIL, TAIL);
    const std::size_t g_capacity = buffer.g_squared.size() - TAIL;
    const std::size_t pair_capacity = buffer.pair_distances.size() - TAIL;

    double energy = 0.0;
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        const adm::EwaldStatus status =
            call_energy(cd, ewald_case, positions, golden.alpha, buffer, energy);
        allocations = probe.count();
        EXPECT_EQ(status, adm::EwaldStatus::OK);
    }
    EXPECT_EQ(allocations, 0U)
        << "内核不分配内存（枚举写调用方 scratch，逐 G/逐 pair O(1)，禁稠密表）";
    EXPECT_NEAR(energy, golden.ewald_energy,
                tol * std::max(1.0, std::abs(golden.ewald_energy)));

    // 尾部哨兵：内核只写本 rank 块，未用容量保持原值。
    for (std::size_t index = g_capacity; index < buffer.g_squared.size(); ++index) {
        EXPECT_EQ(buffer.g_squared[index], 0.0) << "g_squared 越界写 index=" << index;
    }
    for (std::size_t index = pair_capacity; index < buffer.pair_distances.size(); ++index) {
        EXPECT_EQ(buffer.pair_distances[index], 0.0) << "pair_distances 越界写 index=" << index;
    }
    for (std::size_t index = g_capacity * 3; index < buffer.g_cart.size(); ++index) {
        EXPECT_EQ(buffer.g_cart[index], 0.0) << "g_cart 越界写 index=" << index;
    }

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核不读旧内容）。
    EwaldBuffer fresh = make_buffer(ewald_case, golden.alpha, 0.0);
    EwaldBuffer dirty = make_buffer(ewald_case, golden.alpha, DIRTY_SCRATCH_VALUE);
    double fresh_energy = 0.0;
    double dirty_energy = 0.0;
    ASSERT_EQ(call_energy(cd, ewald_case, positions, golden.alpha, fresh, fresh_energy),
              adm::EwaldStatus::OK);
    ASSERT_EQ(call_energy(cd, ewald_case, positions, golden.alpha, dirty, dirty_energy),
              adm::EwaldStatus::OK);
    EXPECT_EQ(fresh_energy, dirty_energy) << "scratch 旧内容被读入";
}

} // namespace
