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

// C++ Ewald 离子-离子力（wave-3/16a-2）：镜像 Python `adm.scf.forces.calc_force_ewald`。
// 硬门：
//  1. 力对 golden `force_ewald`（Python 值，生成时已用能量中心差分 + ΣF=0 交叉校验），自动 + 显式
//     α 双路径；
//  2. **FD 自洽（北极星）**：力 vs C++ `calc_ewald_energy` 中心差分，纯 h² ratio ≈ 4，钉死相位/
//     符号/总因子；
//  3. Σ_a F_a = 0（平移不变，含中性 Q=0）；
//  4. 抗变异（f'(r) 漏第二项 / 漏因子 2 / 倒空间相位符号错 / 漏倒空间 / 漏实空间 / G=0 误入 /
//     逐物种 loop / 漏 allreduce）均显著偏离；
//  5. 全局耦合（decision 9：charges 逐原子、无 species loop）；
//  6. 守卫 / 退化（形状/非法值/α 失败状态码、空 G 球 / 无 pair 力 = 0 有限）；
//  7. 零热路径分配 + scratch 复用脏值逐位 + 尾部哨兵。

namespace {

using Complex = std::complex<double>;

//: 与 golden / 分项重建 / ΣF=0 的 house-norm 容差（Hartree/Bohr）：allowance = tol·max(1, max|F|)，
//: 按力模归一（旧版裸绝对 1e-11/1e-12；ΣF=0 旧 1e-10 未按力尺度归一，动量对消残差随力模缩放）。
//: 力经 src/scf/ewald.cpp:621 allreduce 归约（natom*3 个 double），量级 O(1e0-1e1)。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4，全部判据逐处取最坏）：归一后最大偏差
//:   6.24e-16（serial 6.24e-16 / mpi2 4.99e-16 / mpi4 4.99e-16）。
//: serial 档求和序写死 ⇒ 选定 1e-12，裕度 1.6e3×。
//: MPI 档须吸收 ewald.cpp:621 的 allreduce 归约树重排 ⇒ 选定 1e-11，裕度 1.6e4×。
//: 接卡 A 分档机制（ADR-0050 A1.1②）；三工具链矩阵由 CI 验证，红则按实测回填。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-11;
constexpr double MUTATION_GAP = 1e-3;
constexpr double REDUCTION_FINGERPRINT = 1e-2;
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;
// --- golden（tools/gen_ewald_force_golden.py 生成）--------------------------------------------
struct ForceGolden {
    std::string name;
    std::size_t natom = 0;
    double volume = 0.0;
    double cutoff = 0.0;
    double alpha = 0.0;
    double total_charge = 0.0;
    std::vector<double> force;
    std::vector<double> finite_difference;
    std::vector<double> force_sum;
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

bool load_golden(const std::string& path, ForceGolden& golden) {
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
        } else if (key == "natom") {
            golden.natom = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            golden.cutoff = input.next_double();
        } else if (key == "alpha") {
            golden.alpha = input.next_double();
        } else if (key == "total_charge") {
            golden.total_charge = input.next_double();
        } else if (key == "force_ewald") {
            load_vector(input, golden.force);
        } else if (key == "force_ewald_finite_difference") {
            load_vector(input, golden.finite_difference);
        } else if (key == "force_ewald_sum") {
            load_vector(input, golden.force_sum);
        } else {
            return false;
        }
    }
    return golden.natom * 3 == golden.force.size() &&
           golden.force.size() == golden.finite_difference.size() && golden.force_sum.size() == 3;
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/ewald_force/" + name + ".txt";
}

// --- 用例定义：与 tools/gen_ewald_force_golden.py 的 CASES 逐字节一致 -------------------------
struct ForceCase {
    const char* name;
    std::array<double, 9> cell;
    std::vector<double> charges;
    std::vector<double> fractional; // natom*3
    double cutoff;
    double alpha; // 0 ⇒ 自动搜索（生产路径）
};

std::vector<ForceCase> force_cases() {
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

ForceCase find_case(const std::string& name) {
    for (const ForceCase& force_case : force_cases()) {
        if (name == force_case.name) {
            return force_case;
        }
    }
    return {};
}

std::vector<double> positions_from_fractional(const ForceCase& force_case) {
    const std::size_t natom = force_case.charges.size();
    std::vector<double> positions(natom * 3, 0.0);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            for (std::size_t direction = 0; direction < 3; ++direction) {
                positions[atom * 3 + coordinate] += force_case.fractional[atom * 3 + direction] *
                                                    force_case.cell[direction * 3 + coordinate];
            }
        }
    }
    return positions;
}

double determinant_of(const std::array<double, 9>& cell) {
    return std::abs(cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                    cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                    cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]));
}

double charge_total_of(const ForceCase& force_case) {
    double total = 0.0;
    for (const double charge : force_case.charges) {
        total += charge;
    }
    return total;
}

// --- 调用方预分配 scratch（G 容量由 ewald_g_capacity 给出；pair 仅供能量 FD）-------------------
struct ForceBuffer {
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> charge_structure_factor;
    std::vector<double> force_work;
    std::vector<double> force_result;
};

ForceBuffer make_buffer(const ForceCase& force_case, double fill, std::size_t g_slack = 0) {
    ForceBuffer buffer;
    const std::size_t g_capacity =
        adm::ewald_g_capacity(force_case.cell, force_case.cutoff) + g_slack;
    const std::size_t fields = force_case.charges.size() * 3;
    buffer.g_cart.assign(g_capacity * 3, fill);
    buffer.g_squared.assign(g_capacity, fill);
    buffer.charge_structure_factor.assign(g_capacity, Complex(fill, fill));
    buffer.force_work.assign(fields, fill);
    buffer.force_result.assign(fields, fill);
    return buffer;
}

struct EnergyBuffer {
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> charge_structure_factor;
    std::vector<double> pair_vectors;
    std::vector<double> pair_distances;
    std::vector<double> pair_charge_products;
};

EnergyBuffer make_energy_buffer(const ForceCase& force_case, double alpha) {
    EnergyBuffer buffer;
    const std::size_t g_capacity = adm::ewald_g_capacity(force_case.cell, force_case.cutoff);
    const std::size_t pair_capacity =
        adm::ewald_pair_capacity(force_case.cell, alpha, force_case.charges.size());
    buffer.g_cart.assign(g_capacity * 3, 0.0);
    buffer.g_squared.assign(g_capacity, 0.0);
    buffer.charge_structure_factor.assign(g_capacity, Complex(0.0, 0.0));
    buffer.pair_vectors.assign(pair_capacity * 3, 0.0);
    buffer.pair_distances.assign(pair_capacity, 0.0);
    buffer.pair_charge_products.assign(pair_capacity, 0.0);
    return buffer;
}

adm::EwaldStatus call_force(const adm::CommunicationDomain& cd, const ForceCase& force_case,
                            const std::vector<double>& positions, double alpha,
                            ForceBuffer& buffer) {
    std::fill(buffer.force_result.begin(), buffer.force_result.end(),
              std::numeric_limits<double>::quiet_NaN());
    return adm::calc_force_ewald(
        cd, force_case.cell, positions, force_case.charges, force_case.cutoff, alpha, buffer.g_cart,
        buffer.g_squared, buffer.charge_structure_factor, buffer.force_work, buffer.force_result);
}

double energy_of(const adm::CommunicationDomain& cd, const ForceCase& force_case,
                 const std::vector<double>& positions, double alpha, EnergyBuffer& buffer) {
    double energy = 0.0;
    const adm::EwaldStatus status = adm::calc_ewald_energy(
        cd, force_case.cell, positions, force_case.charges, force_case.cutoff, alpha, buffer.g_cart,
        buffer.g_squared, buffer.charge_structure_factor, buffer.pair_vectors,
        buffer.pair_distances, buffer.pair_charge_products, energy);
    EXPECT_EQ(status, adm::EwaldStatus::OK);
    return energy;
}

// --- 测试侧重构：倒空间 / 实空间部分力（用于分项分解与抗变异）---------------------------------
// 倒空间：负相位 S_Z'（buffer 的 charge_structure_factor）+ conj·(−iG)e^{−iG·τ_a}。
// phase_sign = +1 正确（−iG）；−1 = 相位符号错（+iG）。include_zero = G=0 误入。
std::vector<double> build_reciprocal_force(const adm::CommunicationDomain& cd,
                                           const ForceCase& force_case,
                                           const std::vector<double>& positions, double alpha,
                                           ForceBuffer& buffer, int phase_sign, bool include_zero,
                                           bool reduce) {
    const std::size_t natom = force_case.charges.size();
    std::size_t g_count = 0;
    EXPECT_EQ(adm::enumerate_ewald_g(cd, force_case.cell, positions, force_case.charges,
                                     force_case.cutoff, buffer.g_cart, buffer.g_squared,
                                     buffer.charge_structure_factor, g_count),
              adm::EwaldStatus::OK);
    std::vector<double> local(natom * 3, 0.0);
    const double volume = determinant_of(force_case.cell);
    const double reciprocal_factor = COULOMB_FACTOR / volume;
    for (std::size_t ig = 0; ig < g_count; ++ig) {
        const double squared = buffer.g_squared[ig];
        if (!include_zero && !(squared > 0.0)) {
            continue;
        }
        const double damping = std::exp(-0.25 * squared / alpha) / squared;
        const Complex conjugate = std::conj(buffer.charge_structure_factor[ig]);
        const double* g_row = buffer.g_cart.data() + ig * 3;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double* position = positions.data() + atom * 3;
            const double theta =
                g_row[0] * position[0] + g_row[1] * position[1] + g_row[2] * position[2];
            const Complex phase(std::cos(theta), -std::sin(theta));
            const double imaginary = (conjugate * phase).imag() * static_cast<double>(phase_sign);
            const double scale =
                2.0 * force_case.charges[atom] * damping * reciprocal_factor * imaginary;
            local[atom * 3 + 0] += scale * g_row[0];
            local[atom * 3 + 1] += scale * g_row[1];
            local[atom * 3 + 2] += scale * g_row[2];
        }
    }
    std::vector<double> global(natom * 3, 0.0);
    if (reduce) {
        adm::allreduce(cd, local.data(), global.data(), local.size());
    } else {
        global = local;
    }
    for (double& value : global) {
        value *= -0.5;
    }
    return global;
}

// 实空间：自建 (translation,a,b) 循环，按 translation 块切分（与内核同一分区），
// second_term=false 漏 f' 第二项；amplitude=1 漏因子 2（correct=2）。
std::vector<double> build_real_force(const adm::CommunicationDomain& cd,
                                     const ForceCase& force_case,
                                     const std::vector<double>& positions, double alpha,
                                     bool second_term, double amplitude, bool reduce) {
    const std::size_t natom = force_case.charges.size();
    const auto& cell = force_case.cell;
    const double determinant = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                               cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                               cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
    // 倒格基矢 |b_i| = 2π|a_j × a_k|/|Ω|；width_i = ceil(r_max|b_i|/2π) = ceil(r_max|a_j×a_k|/|Ω|)
    // （2π 约掉）。与内核 pair_widths 同一数学量。
    const double radius_max = 4.0 / std::sqrt(alpha);
    const double absolute_determinant = std::abs(determinant);
    const auto cross_norm = [&](std::size_t first, std::size_t second) {
        const double* row_first = cell.data() + first * 3;
        const double* row_second = cell.data() + second * 3;
        const std::array<double, 3> cross{
            row_first[1] * row_second[2] - row_first[2] * row_second[1],
            row_first[2] * row_second[0] - row_first[0] * row_second[2],
            row_first[0] * row_second[1] - row_first[1] * row_second[0]};
        return std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]);
    };
    std::array<int, 3> width{};
    width[0] = static_cast<int>(std::ceil(radius_max * cross_norm(1, 2) / absolute_determinant));
    width[1] = static_cast<int>(std::ceil(radius_max * cross_norm(2, 0) / absolute_determinant));
    width[2] = static_cast<int>(std::ceil(radius_max * cross_norm(0, 1) / absolute_determinant));
    std::size_t total = 1;
    for (const int value : width) {
        total *= static_cast<std::size_t>(2 * value + 1);
    }
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t rank = static_cast<std::size_t>(cd.rank());
    const std::size_t local_start = total * rank / nrank;
    const std::size_t local_stop = total * (rank + 1) / nrank;
    const double root_alpha = std::sqrt(alpha);
    const double gaussian_factor = 2.0 * root_alpha / std::sqrt(std::numbers::pi);

    std::vector<double> local(natom * 3, 0.0);
    std::array<double, 3> translation{};
    std::array<double, 3> separation{};
    std::size_t index = 0;
    for (int offset_i = -width[0]; offset_i <= width[0]; ++offset_i) {
        for (int offset_j = -width[1]; offset_j <= width[1]; ++offset_j) {
            for (int offset_k = -width[2]; offset_k <= width[2]; ++offset_k) {
                const bool owned = index >= local_start && index < local_stop;
                ++index;
                if (!owned) {
                    continue;
                }
                for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                    translation[coordinate] = static_cast<double>(offset_i) * cell[coordinate] +
                                              static_cast<double>(offset_j) * cell[3 + coordinate] +
                                              static_cast<double>(offset_k) * cell[6 + coordinate];
                }
                for (std::size_t atom_i = 0; atom_i < natom; ++atom_i) {
                    for (std::size_t atom_j = 0; atom_j < natom; ++atom_j) {
                        double squared_distance = 0.0;
                        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                            separation[coordinate] = translation[coordinate] +
                                                     positions[atom_i * 3 + coordinate] -
                                                     positions[atom_j * 3 + coordinate];
                            squared_distance += separation[coordinate] * separation[coordinate];
                        }
                        const double distance = std::sqrt(squared_distance);
                        if (!(distance > 1e-12 && distance <= radius_max)) {
                            continue;
                        }
                        double derivative =
                            -std::erfc(root_alpha * distance) / (distance * distance);
                        if (second_term) {
                            derivative -=
                                gaussian_factor * std::exp(-alpha * squared_distance) / distance;
                        }
                        const double weight = amplitude * force_case.charges[atom_i] *
                                              force_case.charges[atom_j] * derivative / distance;
                        local[atom_i * 3 + 0] += weight * separation[0];
                        local[atom_i * 3 + 1] += weight * separation[1];
                        local[atom_i * 3 + 2] += weight * separation[2];
                    }
                }
            }
        }
    }
    std::vector<double> global(natom * 3, 0.0);
    if (reduce) {
        adm::allreduce(cd, local.data(), global.data(), local.size());
    } else {
        global = local;
    }
    for (double& value : global) {
        value *= -0.5;
    }
    return global;
}

double max_component(const std::vector<double>& values) {
    double maximum = 0.0;
    for (const double value : values) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

bool contains_nonfinite(const std::vector<double>& values) {
    for (const double value : values) {
        if (!std::isfinite(value)) {
            return true;
        }
    }
    return false;
}

double max_difference(const std::vector<double>& left, const std::vector<double>& right) {
    double maximum = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        maximum = std::max(maximum, std::abs(left[index] - right[index]));
    }
    return maximum;
}

// --- 硬门 1：力对 golden（自动 + 显式 α）-----------------------------------------------------
class EwaldForceGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(EwaldForceGoldenTest, MatchesGoldenAutoAndExplicitAlpha) {
    const adm::CommunicationDomain cd;
    ForceGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    const ForceCase force_case = find_case(name);
    ASSERT_NE(force_case.name, nullptr) << name;
    const std::vector<double> positions = positions_from_fractional(force_case);
    ASSERT_EQ(force_case.charges.size(), golden.natom);
    // house norm + serial/MPI 分档（卡 A 机制）：先算常数再比较，禁断言内反复选档。
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);

    if (force_case.alpha <= 0.0) {
        double selected = 0.0;
        ASSERT_EQ(adm::select_ewald_alpha(charge_total_of(force_case),
                                          std::sqrt(2.0 * force_case.cutoff), selected),
                  adm::EwaldStatus::OK);
        EXPECT_NEAR(selected, golden.alpha,
                    tol * std::max(1.0, std::abs(golden.alpha)))
            << name << "：自动 α 与 golden 不符";
    }

    // 生产路径（自动 α：入参 0）。
    ForceBuffer auto_buffer = make_buffer(force_case, 0.0);
    ASSERT_EQ(call_force(cd, force_case, positions, force_case.alpha, auto_buffer),
              adm::EwaldStatus::OK)
        << name;
    const double auto_scale = std::max(1.0, max_component(golden.force));
    const double auto_deviation = max_difference(auto_buffer.force_result, golden.force);
    EXPECT_LT(auto_deviation, tol * auto_scale)
        << name << "：calc_force_ewald vs golden force_ewald";
    for (const double value : auto_buffer.force_result) {
        EXPECT_TRUE(std::isfinite(value)) << name;
    }

    // 显式 α 路径（同 golden.alpha）：两条入参路径结果一致。
    ForceBuffer explicit_buffer = make_buffer(force_case, 0.0);
    ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, explicit_buffer),
              adm::EwaldStatus::OK);
    const double cross_scale = std::max(1.0, max_component(auto_buffer.force_result));
    const double cross_deviation =
        max_difference(explicit_buffer.force_result, auto_buffer.force_result);
    EXPECT_LT(cross_deviation, tol * cross_scale)
        << name << "：显式 α 与自动 α 路径不一致";
}

INSTANTIATE_TEST_SUITE_P(Golden, EwaldForceGoldenTest,
                         ::testing::Values("cubic_symmetric", "triclinic_general",
                                           "compact_triclinic", "neutral_two_sites"));

// --- 硬门 2：FD 自洽（北极星：力 vs 能量中心差分，纯 h² ratio ≈ 4）----------------------------
TEST(EwaldForceFiniteDifferenceTest, MatchesEnergyCentralDifferenceWithQuadraticScaling) {
    const adm::CommunicationDomain cd;
    const ForceCase force_case = find_case("triclinic_general");
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const std::vector<double> positions = positions_from_fractional(force_case);
    const std::size_t natom = force_case.charges.size();

    ForceBuffer force_buffer = make_buffer(force_case, 0.0);
    ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, force_buffer),
              adm::EwaldStatus::OK);

    const auto finite_difference = [&](double step) {
        EnergyBuffer energy_buffer = make_energy_buffer(force_case, golden.alpha);
        std::vector<double> fd(natom * 3, 0.0);
        for (std::size_t atom = 0; atom < natom; ++atom) {
            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                std::vector<double> plus = positions;
                std::vector<double> minus = positions;
                plus[atom * 3 + coordinate] += step;
                minus[atom * 3 + coordinate] -= step;
                const double energy_plus =
                    energy_of(cd, force_case, plus, golden.alpha, energy_buffer);
                const double energy_minus =
                    energy_of(cd, force_case, minus, golden.alpha, energy_buffer);
                fd[atom * 3 + coordinate] = -(energy_plus - energy_minus) / (2.0 * step);
            }
        }
        return max_difference(force_buffer.force_result, fd);
    };

    const double deviation_coarse = finite_difference(1e-3);
    const double deviation_half = finite_difference(5e-4);
    const double deviation_tight = finite_difference(1e-5);
    // 纯 h²：步长减半 ⇒ 偏差降 4×（相位/符号错会是 O(1) 偏离，绝无此比例）。
    const double ratio = deviation_coarse / deviation_half;
    EXPECT_GT(ratio, 3.5) << "FD ratio 太小（非 h²）：实测 " << ratio;
    EXPECT_LT(ratio, 4.5) << "FD ratio 太大（非 h²）：实测 " << ratio;
    EXPECT_LT(deviation_tight, 1e-7)
        << "力与能量中心差分的绝对偏差应远小于容差；实测 " << deviation_tight;
}

// --- 硬门 3：Σ_a F_a = 0 ---------------------------------------------------------------------
TEST(EwaldForceTranslationTest, SumOfForcesVanishes) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const char* name :
         {"cubic_symmetric", "triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        ForceGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const ForceCase force_case = find_case(name);
        const std::vector<double> positions = positions_from_fractional(force_case);
        ForceBuffer buffer = make_buffer(force_case, 0.0);
        ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, buffer),
                  adm::EwaldStatus::OK);
        std::array<double, 3> sum{0.0, 0.0, 0.0};
        for (std::size_t atom = 0; atom < force_case.charges.size(); ++atom) {
            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                sum[coordinate] += buffer.force_result[atom * 3 + coordinate];
            }
        }
        double gap = 0.0;
        for (const double component : sum) {
            gap = std::max(gap, std::abs(component));
        }
        // ΣF=0 是对消残差，须按力模归一（旧裸绝对 1e-10 与力尺度脱钩）。
        const double sum_scale = std::max(1.0, max_component(buffer.force_result));
        EXPECT_LT(gap, tol * sum_scale)
            << name << "：Σ_a F_a 应为 0；实测 " << gap;
    }
}

// --- 硬门 4：抗变异（分项分解 + 错项必须显著偏离）---------------------------------------------
TEST(EwaldForceMutationTest, DecompositionAndWrongTermsDeviate) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const char* name : {"triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        ForceGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const ForceCase force_case = find_case(name);
        const std::vector<double> positions = positions_from_fractional(force_case);
        ForceBuffer buffer = make_buffer(force_case, 0.0);
        ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, buffer),
                  adm::EwaldStatus::OK);
        const std::vector<double> kernel = buffer.force_result;

        // 分项分解：倒空间 + 实空间（正确约定）必须逐位重建内核力。
        const std::vector<double> reciprocal =
            build_reciprocal_force(cd, force_case, positions, golden.alpha, buffer, 1, false, true);
        const std::vector<double> real =
            build_real_force(cd, force_case, positions, golden.alpha, true, 2.0, true);
        std::vector<double> sum(reciprocal.size(), 0.0);
        for (std::size_t index = 0; index < sum.size(); ++index) {
            sum[index] = reciprocal[index] + real[index];
        }
        const double decomp_scale = std::max(1.0, max_component(kernel));
        const double decomposition_deviation = max_difference(sum, kernel);
        EXPECT_LT(decomposition_deviation, tol * decomp_scale)
            << name << "：倒空间 + 实空间分项未能重建内核力（相位约定不一致）";

        // ① 漏 f'(r) 第二项。
        const std::vector<double> first_only =
            build_real_force(cd, force_case, positions, golden.alpha, false, 2.0, true);
        std::vector<double> missing_second(first_only.size(), 0.0);
        for (std::size_t index = 0; index < sum.size(); ++index) {
            missing_second[index] = reciprocal[index] + first_only[index];
        }
        const double second_gap = max_difference(missing_second, kernel);
        EXPECT_GT(second_gap, MUTATION_GAP)
            << name << "：漏 f' 第二项不可分辨；实测 " << second_gap;

        // ② 漏实空间因子 2。
        const std::vector<double> half_real =
            build_real_force(cd, force_case, positions, golden.alpha, true, 1.0, true);
        std::vector<double> missing_factor(half_real.size(), 0.0);
        for (std::size_t index = 0; index < sum.size(); ++index) {
            missing_factor[index] = reciprocal[index] + half_real[index];
        }
        const double factor_gap = max_difference(missing_factor, kernel);
        EXPECT_GT(factor_gap, MUTATION_GAP) << name << "：漏因子 2 不可分辨；实测 " << factor_gap;

        // ③ 倒空间相位符号错（+iG 而非 −iG）。
        const std::vector<double> flipped = build_reciprocal_force(
            cd, force_case, positions, golden.alpha, buffer, -1, false, true);
        std::vector<double> wrong_phase(flipped.size(), 0.0);
        for (std::size_t index = 0; index < sum.size(); ++index) {
            wrong_phase[index] = flipped[index] + real[index];
        }
        const double phase_gap = max_difference(wrong_phase, kernel);
        EXPECT_GT(phase_gap, MUTATION_GAP)
            << name << "：倒空间相位符号错不可分辨；实测 " << phase_gap;

        // ④ 漏倒空间项 / ⑤ 漏实空间项。
        EXPECT_GT(max_difference(real, kernel), MUTATION_GAP) << name << "：漏倒空间项不可分辨";
        EXPECT_GT(max_difference(reciprocal, kernel), MUTATION_GAP)
            << name << "：漏实空间项不可分辨";

        // ⑥ G=0 误入倒空间：1/G² 发散 ⇒ 非有限（内核的 G=0 掩码是必要条件）。
        const std::vector<double> with_zero =
            build_reciprocal_force(cd, force_case, positions, golden.alpha, buffer, 1, true, true);
        EXPECT_TRUE(contains_nonfinite(with_zero)) << name << "：G=0 未掩码必须发散";

        // ⑦ 漏 allreduce：本地部分力 ≠ 全局力（P ≥ 2 指纹）。
        std::vector<double> local_rec = build_reciprocal_force(
            cd, force_case, positions, golden.alpha, buffer, 1, false, false);
        std::vector<double> local_real =
            build_real_force(cd, force_case, positions, golden.alpha, true, 2.0, false);
        std::vector<double> local_force(local_rec.size(), 0.0);
        for (std::size_t index = 0; index < local_force.size(); ++index) {
            local_force[index] = local_rec[index] + local_real[index];
        }
        if (cd.size() > 1) {
            EXPECT_GT(max_difference(local_force, kernel),
                      REDUCTION_FINGERPRINT * std::max(max_component(kernel), 1e-12))
                << name << "：本地部分力与全局力几乎相同，抓不到缺 allreduce";
        } else {
            const double local_deviation = max_difference(local_force, kernel);
            EXPECT_LT(local_deviation, tol * decomp_scale)
                << name << "：P=1 时本地即全局";
        }
    }
}

// --- 硬门 5：全局耦合（decision 9：逐物种 loop 可分辨）----------------------------------------
TEST(EwaldForceCouplingTest, PerSpeciesLoopIsDetectablyWrong) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const char* name : {"triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        ForceGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const ForceCase force_case = find_case(name);
        const std::vector<double> positions = positions_from_fractional(force_case);
        ForceBuffer buffer = make_buffer(force_case, 0.0);
        ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, buffer),
                  adm::EwaldStatus::OK);
        const std::vector<double> kernel = buffer.force_result;

        std::vector<double> species_sum(kernel.size(), 0.0);
        for (std::size_t species = 0; species < force_case.charges.size(); ++species) {
            ForceCase single = force_case;
            single.charges.assign(force_case.charges.size(), 0.0);
            single.charges[species] = force_case.charges[species];
            ForceBuffer single_buffer = make_buffer(single, 0.0);
            ASSERT_EQ(call_force(cd, single, positions, golden.alpha, single_buffer),
                      adm::EwaldStatus::OK);
            for (std::size_t index = 0; index < species_sum.size(); ++index) {
                species_sum[index] += single_buffer.force_result[index];
            }
        }
        if (force_case.charges.size() == 1) {
            const double species_deviation = max_difference(species_sum, kernel);
            const double species_scale = std::max(1.0, max_component(kernel));
            EXPECT_LT(species_deviation, tol * species_scale)
                << name << "：单物种时两者必须相同";
        } else {
            EXPECT_GT(max_difference(species_sum, kernel), MUTATION_GAP)
                << name << "：逐物种 Ewald loop（决策 9 违例）必须显著偏离；实测 "
                << max_difference(species_sum, kernel);
        }
    }
}

TEST(EwaldForceCouplingTest, NeutralSystemStaysFiniteWithZeroSum) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("neutral_two_sites"), golden));
    const ForceCase force_case = find_case("neutral_two_sites");
    EXPECT_DOUBLE_EQ(charge_total_of(force_case), 0.0);
    const std::vector<double> positions = positions_from_fractional(force_case);
    ForceBuffer buffer = make_buffer(force_case, 0.0);
    ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, buffer), adm::EwaldStatus::OK);
    for (const double value : buffer.force_result) {
        EXPECT_TRUE(std::isfinite(value)) << "中性 Q=0 出力必须有限";
    }
    const double sum = buffer.force_result[0] + buffer.force_result[3];
    // ΣF=0 按力模归一（非裸 1e-10）。
    const double sum_scale = std::max(1.0, max_component(buffer.force_result));
    EXPECT_NEAR(sum, 0.0, tol * sum_scale) << "Q=0 两体 ΣF = 0";
}

// --- 硬门 6：守卫 / 退化 ---------------------------------------------------------------------
TEST(EwaldForceGuardTest, RejectsBadShapesValuesAndAlphaFailure) {
    const adm::CommunicationDomain cd;
    const ForceCase cubic = find_case("cubic_symmetric");
    const std::vector<double> positions = positions_from_fractional(cubic);
    const std::array<double, 9> singular{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    ForceBuffer buffer = make_buffer(cubic, 0.0);

    // 形状。
    EXPECT_EQ(adm::calc_force_ewald(cd, std::span<const double>(cubic.cell.data(), 8), positions,
                                    cubic.charges, cubic.cutoff, 0.3, buffer.g_cart,
                                    buffer.g_squared, buffer.charge_structure_factor,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(
        adm::calc_force_ewald(cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                              std::span<double>(buffer.g_cart.data(), buffer.g_cart.size() - 1),
                              buffer.g_squared, buffer.charge_structure_factor, buffer.force_work,
                              buffer.force_result),
        adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_force_ewald(
                  cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3, buffer.g_cart,
                  buffer.g_squared, buffer.charge_structure_factor,
                  std::span<double>(buffer.force_work.data(), buffer.force_work.size() - 1),
                  buffer.force_result),
              adm::EwaldStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_force_ewald(
                  cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3, buffer.g_cart,
                  buffer.g_squared, buffer.charge_structure_factor, buffer.force_work,
                  std::span<double>(buffer.force_result.data(), buffer.force_result.size() - 1)),
              adm::EwaldStatus::BAD_SHAPE);
    // 容量不足：只给 3 个 double 的 g_cart（capacity = 1）。
    std::vector<double> narrow_g_cart(3, 0.0);
    std::vector<double> narrow_g_squared(1, 0.0);
    std::vector<Complex> narrow_structure(1, Complex(0.0, 0.0));
    EXPECT_EQ(adm::calc_force_ewald(cd, cubic.cell, positions, cubic.charges, cubic.cutoff, 0.3,
                                    narrow_g_cart, narrow_g_squared, narrow_structure,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::BAD_SHAPE);

    // 数值非法。
    EXPECT_EQ(adm::calc_force_ewald(cd, singular, positions, cubic.charges, cubic.cutoff, 0.3,
                                    buffer.g_cart, buffer.g_squared, buffer.charge_structure_factor,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_force_ewald(cd, cubic.cell, positions, cubic.charges, 0.0, 0.3,
                                    buffer.g_cart, buffer.g_squared, buffer.charge_structure_factor,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_force_ewald(cd, cubic.cell, positions, cubic.charges, cubic.cutoff,
                                    std::numeric_limits<double>::infinity(), buffer.g_cart,
                                    buffer.g_squared, buffer.charge_structure_factor,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::BAD_VALUE);
    std::vector<double> invalid_charges = cubic.charges;
    invalid_charges[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(adm::calc_force_ewald(cd, cubic.cell, positions, invalid_charges, cubic.cutoff, 0.3,
                                    buffer.g_cart, buffer.g_squared, buffer.charge_structure_factor,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::BAD_VALUE);

    // 自动 α 失败（G_max 太小）⇒ 显式状态码，不静默返回坏数。
    EXPECT_EQ(adm::calc_force_ewald(cd, cubic.cell, positions, cubic.charges, 1e-12, 0.0,
                                    buffer.g_cart, buffer.g_squared, buffer.charge_structure_factor,
                                    buffer.force_work, buffer.force_result),
              adm::EwaldStatus::ALPHA_NOT_FOUND);
}

TEST(EwaldForceDegenerateTest, EmptySphereAndNoPairsGiveZeroForce) {
    const adm::CommunicationDomain cd;
    // G_max 极小 ⇒ 只有 G=0（被掩码）；α 极大 ⇒ r_max 内无周期镜像 pair ⇒ 力 = 0。
    ForceCase degenerate{"degenerate", {50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0},
                         {1.0},        {0.0, 0.0, 0.0},
                         1e-3,         100.0};
    const std::vector<double> positions = positions_from_fractional(degenerate);
    ForceBuffer buffer = make_buffer(degenerate, 0.0);
    ASSERT_EQ(call_force(cd, degenerate, positions, degenerate.alpha, buffer),
              adm::EwaldStatus::OK);
    for (const double value : buffer.force_result) {
        EXPECT_TRUE(std::isfinite(value));
        EXPECT_DOUBLE_EQ(value, 0.0) << "空 G 球 + 无 pair ⇒ 力精确为 0";
    }
}

// --- 硬门 7：零热路径分配 + scratch 复用 + 尾部哨兵 ------------------------------------------
TEST(EwaldForceMemoryTest, ZeroAllocationScratchReuseAndTailSentinels) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const ForceCase force_case = find_case("triclinic_general");
    const std::vector<double> positions = positions_from_fractional(force_case);
    constexpr std::size_t TAIL = 7;
    ForceBuffer buffer = make_buffer(force_case, 0.0, TAIL);
    const std::size_t g_capacity = buffer.g_squared.size() - TAIL;

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        const adm::EwaldStatus status = call_force(cd, force_case, positions, golden.alpha, buffer);
        allocations = probe.count();
        EXPECT_EQ(status, adm::EwaldStatus::OK);
    }
    EXPECT_EQ(allocations, 0U) << "内核不分配内存（逐 G 逐原子 / 逐 (translation,a,b) O(1) 流式）";
    const double memory_scale = std::max(1.0, max_component(golden.force));
    const double memory_deviation = max_difference(buffer.force_result, golden.force);
    EXPECT_LT(memory_deviation, tol * memory_scale);

    // 尾部哨兵：内核只写本 rank 块，未用容量保持原值。
    for (std::size_t index = g_capacity; index < buffer.g_squared.size(); ++index) {
        EXPECT_EQ(buffer.g_squared[index], 0.0) << "g_squared 越界写 index=" << index;
    }
    for (std::size_t index = g_capacity * 3; index < buffer.g_cart.size(); ++index) {
        EXPECT_EQ(buffer.g_cart[index], 0.0) << "g_cart 越界写 index=" << index;
    }

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核清零 force_work、覆写 G scratch）。
    ForceBuffer fresh = make_buffer(force_case, 0.0);
    ForceBuffer dirty = make_buffer(force_case, DIRTY_SCRATCH_VALUE);
    ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, fresh), adm::EwaldStatus::OK);
    ASSERT_EQ(call_force(cd, force_case, positions, golden.alpha, dirty), adm::EwaldStatus::OK);
    for (std::size_t index = 0; index < fresh.force_result.size(); ++index) {
        EXPECT_EQ(fresh.force_result[index], dirty.force_result[index])
            << "scratch 旧内容被读入 index=" << index;
    }
}

} // namespace
