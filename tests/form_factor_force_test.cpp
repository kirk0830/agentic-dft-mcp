#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/forces.h"
#include "allocation_probe.h"
#include "tolerance_mode.h"

// C++ form-factor 力（wave-3/16a-3）：镜像 Python `adm.scf.forces` 的 `_calc_form_factor_force`
// / `calc_force_local` / `calc_force_nlcc`。硬门：
//  1. force_local / force_nlcc 对 golden（Python 值，生成时已用冻结场中心差分交叉校验）；
//  2. **冻结场 FD 自洽（北极星）**：力 vs 测试侧自建 E = Ω Re Σ field*·f·S(G) 的中心差分，
//     纯 h² ratio ≈ 4，钉死相位（e^{−iG·R}）/ conj(field) / −iG 展开 / 负号 / Ω 因子；
//  3. G = 0 贡献精确 0（仅 G=0 场 ⇒ 力 0；一般场里改 G=0 行不改变力）；
//  4. local / nlcc 同构（wrapper 与直调代数逐位相同）；
//  5. 抗变异（漏 −iG / 实部误取虚部 / 相位符号错 / 漏 conj / 漏 Ω / 漏负号 / 漏 allreduce）；
//  6. 守卫 / 退化（形状/非有限 → 状态码，空 G / 空 positions / 单原子不崩有限）；
//  7. 零热路径分配 + scratch 复用脏值逐位 + 尾部哨兵。

namespace {

using Complex = std::complex<double>;

//: house-norm 容差：allowance = tol·max(1, max|F|)，按力向量量级归一（旧版为裸绝对 1e-12）。
//: serial 档求和序确定 ⇒ 严格、MPI 档须吸收 src/scf/forces.cpp:104 的 allreduce 归约树重排
//: （残差已含在实测内）。接卡 A 分档机制（ADR-0050 A1.1②）；三工具链矩阵由 CI 验证。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4，全部 golden 判据逐处取最坏）：归一偏差最大
//:   2.55e-16（serial/mpi2 的 force_local，memory 判据同）⇒ serial 选定 1e-13，裕度 3.9e2×；
//:   MPI 选定 1e-11，裕度 3.9e4×。
constexpr double GOLDEN_FORCE_SERIAL_TOL = 1e-13;
constexpr double GOLDEN_FORCE_MPI_TOL = 1e-11;
//: 分解判据（G=0 行扰动不变 / 测试侧代数重建内核力 / P=1 本地即全局）：同一 house norm。
//: 实测最大偏差 3.06e-16（serial；MPI 1.53e-16）⇒ serial 选定 1e-13，裕度 3.3e2×；
//:   MPI 选定 1e-11，裕度 3.3e4×。
constexpr double DECOMPOSITION_SERIAL_TOL = 1e-13;
constexpr double DECOMPOSITION_MPI_TOL = 1e-11;
//: 跨语言 FD 交叉校验（测试侧显式和 vs 生成器落盘 FD，h=1e-5；旧版为裸绝对 1e-9）：
//: 按 FD 力自身量级归一（house norm）。此量不经 LocalBlock/归约、rank 无关 ⇒ 两档同值。
//: 实测最大偏差 8.99e-11（nlcc_fd；local_fd 5.10e-11，三档一致）⇒ 选定 1e-9，裕度 1.1e1×。
constexpr double FD_CROSS_SERIAL_TOL = 1e-9;
constexpr double FD_CROSS_MPI_TOL = 1e-9;
constexpr double MUTATION_GAP = 1e-3;
constexpr double REDUCTION_FINGERPRINT = 1e-2;
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
// --- golden（tools/gen_form_factor_force_golden.py 生成；文件自带全部输入）--------------------
struct ForceGolden {
    std::string name;
    std::size_t natom = 0;
    std::size_t npt = 0;
    double volume = 0.0;
    std::vector<double> positions;
    std::vector<double> g_cart;
    std::vector<Complex> density_g;
    std::vector<Complex> vloc_form_factor;
    std::vector<Complex> vxc_g;
    std::vector<Complex> core_form_factor;
    std::vector<double> force_local;
    std::vector<double> force_nlcc;
    std::vector<double> force_local_finite_difference;
    std::vector<double> force_nlcc_finite_difference;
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

//: complex 以交错的 `re im` 落盘；token 计数是 double 个数（2·npt）。
void load_complex_vector(TokenStream& input, std::vector<Complex>& values) {
    const std::size_t count = input.next_size();
    values.resize(count / 2);
    for (Complex& value : values) {
        const double real_part = input.next_double();
        const double imaginary_part = input.next_double();
        value = Complex(real_part, imaginary_part);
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
        } else if (key == "npt") {
            golden.npt = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "positions") {
            load_vector(input, golden.positions);
        } else if (key == "g_cart") {
            load_vector(input, golden.g_cart);
        } else if (key == "density_g") {
            load_complex_vector(input, golden.density_g);
        } else if (key == "vloc_form_factor") {
            load_complex_vector(input, golden.vloc_form_factor);
        } else if (key == "vxc_g") {
            load_complex_vector(input, golden.vxc_g);
        } else if (key == "core_form_factor") {
            load_complex_vector(input, golden.core_form_factor);
        } else if (key == "force_local") {
            load_vector(input, golden.force_local);
        } else if (key == "force_nlcc") {
            load_vector(input, golden.force_nlcc);
        } else if (key == "force_local_finite_difference") {
            load_vector(input, golden.force_local_finite_difference);
        } else if (key == "force_nlcc_finite_difference") {
            load_vector(input, golden.force_nlcc_finite_difference);
        } else {
            return false;
        }
    }
    const std::size_t fields = golden.natom * 3;
    return golden.positions.size() == fields && golden.g_cart.size() == golden.npt * 3 &&
           golden.density_g.size() == golden.npt && golden.vloc_form_factor.size() == golden.npt &&
           golden.vxc_g.size() == golden.npt && golden.core_form_factor.size() == golden.npt &&
           golden.force_local.size() == fields && golden.force_nlcc.size() == fields &&
           golden.force_local_finite_difference.size() == fields &&
           golden.force_nlcc_finite_difference.size() == fields;
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/form_factor_force/" + name + ".txt";
}

// --- 本 rank 的 G 块（调用方按 block_slice 切分；内核只看本地 span + cd 归约）-----------------
struct LocalBlock {
    std::span<const double> g_cart;
    std::span<const Complex> density_g;
    std::span<const Complex> vloc_form_factor;
    std::span<const Complex> vxc_g;
    std::span<const Complex> core_form_factor;
};

LocalBlock local_block(const ForceGolden& golden, const adm::CommunicationDomain& cd) {
    const std::size_t total = golden.npt;
    const std::size_t rank = static_cast<std::size_t>(cd.rank());
    const std::size_t size = static_cast<std::size_t>(cd.size());
    const std::size_t start = total * rank / size;
    const std::size_t count = total * (rank + 1) / size - start;
    return {std::span<const double>(golden.g_cart.data() + start * 3, count * 3),
            std::span<const Complex>(golden.density_g.data() + start, count),
            std::span<const Complex>(golden.vloc_form_factor.data() + start, count),
            std::span<const Complex>(golden.vxc_g.data() + start, count),
            std::span<const Complex>(golden.core_form_factor.data() + start, count)};
}

adm::FormFactorForceStatus call_local(const adm::CommunicationDomain& cd, const ForceGolden& golden,
                                      const LocalBlock& block, std::span<double> force_work,
                                      std::span<double> force_result) {
    return adm::calc_force_local(cd, golden.positions, block.g_cart, block.density_g,
                                 block.vloc_form_factor, golden.volume, force_work, force_result);
}

adm::FormFactorForceStatus call_nlcc(const adm::CommunicationDomain& cd, const ForceGolden& golden,
                                     const LocalBlock& block, std::span<double> force_work,
                                     std::span<double> force_result) {
    return adm::calc_force_nlcc(cd, golden.positions, block.g_cart, block.vxc_g,
                                block.core_form_factor, golden.volume, force_work, force_result);
}

double max_component(const std::vector<double>& values) {
    double maximum = 0.0;
    for (const double value : values) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

double max_difference(const std::vector<double>& left, const std::vector<double>& right) {
    double maximum = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        maximum = std::max(maximum, std::abs(left[index] - right[index]));
    }
    return maximum;
}

// --- 测试侧独立能量：Ω Re Σ_G conj(field)·f·S(G)，S(G) = Σ_a e^{−iG·R_a} 显式求和 ------------
// 不复用任何内核（含 structure_factor），只随 positions 变 S（field/form 冻结）。
double frozen_energy(const ForceGolden& golden, const std::vector<double>& positions,
                     const std::vector<Complex>& field, const std::vector<Complex>& form) {
    const std::size_t natom = positions.size() / 3;
    Complex total(0.0, 0.0);
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        Complex structure(0.0, 0.0);
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double theta = golden.g_cart[ig * 3] * positions[atom * 3] +
                                 golden.g_cart[ig * 3 + 1] * positions[atom * 3 + 1] +
                                 golden.g_cart[ig * 3 + 2] * positions[atom * 3 + 2];
            structure += Complex(std::cos(theta), -std::sin(theta));
        }
        total += std::conj(field[ig]) * form[ig] * structure;
    }
    return golden.volume * total.real();
}

std::vector<double> frozen_finite_difference(const ForceGolden& golden,
                                             const std::vector<double>& positions,
                                             const std::vector<Complex>& field,
                                             const std::vector<Complex>& form, double step) {
    const std::size_t natom = positions.size() / 3;
    std::vector<double> fd(natom * 3, 0.0);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            std::vector<double> plus = positions;
            std::vector<double> minus = positions;
            plus[atom * 3 + coordinate] += step;
            minus[atom * 3 + coordinate] -= step;
            fd[atom * 3 + coordinate] = -(frozen_energy(golden, plus, field, form) -
                                          frozen_energy(golden, minus, field, form)) /
                                        (2.0 * step);
        }
    }
    return fd;
}

// --- 抗变异：测试侧代数（同一数学，开关式植入错项）-------------------------------------------
enum class AlgebraVariant {
    CORRECT,
    NO_MINUS_I,           // 漏 −iG（用 G 而非 −iG）：Re[weight·phase]·G_r
    SWAP_REAL_IMAG,       // 实部误取虚部：Im[weight·(−iG_r)·phase]
    PHASE_SIGN_FLIP,      // e^{+iG·R_a}
    FIELD_NOT_CONJUGATED, // field 而非 conj(field)
    MISSING_VOLUME,       // 漏 Ω 因子
    PLUS_SIGN,            // 漏负号（F = +∂E）
    NO_REDUCE,            // 漏 allreduce（P ≥ 2 指纹）
};

std::vector<double> build_algebra(const adm::CommunicationDomain& cd, const ForceGolden& golden,
                                  const LocalBlock& block, AlgebraVariant variant) {
    const std::size_t npt = block.density_g.size();
    const std::size_t natom = golden.natom;
    std::vector<double> local(natom * 3, 0.0);
    for (std::size_t ig = 0; ig < npt; ++ig) {
        const Complex field = block.density_g[ig];
        const Complex form = block.vloc_form_factor[ig];
        const Complex conjugated =
            variant == AlgebraVariant::FIELD_NOT_CONJUGATED ? field : std::conj(field);
        const Complex base = conjugated * form;
        Complex weight = -golden.volume * base;
        if (variant == AlgebraVariant::MISSING_VOLUME) {
            weight = -base;
        } else if (variant == AlgebraVariant::PLUS_SIGN) {
            weight = golden.volume * base;
        }
        const double phase_sign =
            variant == AlgebraVariant::PHASE_SIGN_FLIP ? 1.0 : -1.0; // 正确：e^{−iG·R}
        const double* g_row = block.g_cart.data() + ig * 3;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double theta = g_row[0] * golden.positions[atom * 3] +
                                 g_row[1] * golden.positions[atom * 3 + 1] +
                                 g_row[2] * golden.positions[atom * 3 + 2];
            const Complex phase(std::cos(theta), phase_sign * std::sin(theta));
            const Complex product = weight * phase;
            double scale = product.imag();
            if (variant == AlgebraVariant::NO_MINUS_I) {
                scale = product.real();
            } else if (variant == AlgebraVariant::SWAP_REAL_IMAG) {
                scale = -product.real();
            }
            local[atom * 3 + 0] += scale * g_row[0];
            local[atom * 3 + 1] += scale * g_row[1];
            local[atom * 3 + 2] += scale * g_row[2];
        }
    }
    std::vector<double> global(natom * 3, 0.0);
    if (variant == AlgebraVariant::NO_REDUCE) {
        return local;
    }
    adm::allreduce(cd, local.data(), global.data(), local.size());
    return global;
}

// --- 硬门 1：force_local / force_nlcc 对 golden（P = 1/2/4 块切分）---------------------------
class FormFactorForceGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(FormFactorForceGoldenTest, MatchesGoldenLocalAndNlcc) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_FORCE_SERIAL_TOL, GOLDEN_FORCE_MPI_TOL);
    ForceGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    const LocalBlock block = local_block(golden, cd);
    const std::size_t fields = golden.natom * 3;

    std::vector<double> work(fields, 0.0);
    std::vector<double> result(fields, std::numeric_limits<double>::quiet_NaN());
    ASSERT_EQ(call_local(cd, golden, block, work, result), adm::FormFactorForceStatus::OK) << name;
    EXPECT_LT(max_difference(result, golden.force_local),
              tol * std::max(1.0, max_component(golden.force_local)))
        << name << "：calc_force_local vs golden force_local";
    for (const double value : result) {
        EXPECT_TRUE(std::isfinite(value)) << name;
    }

    std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
    ASSERT_EQ(call_nlcc(cd, golden, block, work, result), adm::FormFactorForceStatus::OK) << name;
    EXPECT_LT(max_difference(result, golden.force_nlcc),
              tol * std::max(1.0, max_component(golden.force_nlcc)))
        << name << "：calc_force_nlcc vs golden force_nlcc";
    for (const double value : result) {
        EXPECT_TRUE(std::isfinite(value)) << name;
    }
}

INSTANTIATE_TEST_SUITE_P(Golden, FormFactorForceGoldenTest,
                         ::testing::Values("triclinic_multi_atom", "single_atom_origin",
                                           "complex_form_factor", "zero_mode_only",
                                           "si_realistic"));

// --- 硬门 2：冻结场 FD 自洽（北极星：纯 h² ratio ≈ 4）----------------------------------------
TEST(FormFactorForceFiniteDifferenceTest, MatchesFrozenFieldEnergyWithQuadraticScaling) {
    const adm::CommunicationDomain cd;
    const double fd_tol = adm_test::select_tol(FD_CROSS_SERIAL_TOL, FD_CROSS_MPI_TOL);
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_multi_atom"), golden));
    const LocalBlock block = local_block(golden, cd);
    const std::size_t fields = golden.natom * 3;

    std::vector<double> work(fields, 0.0);
    std::vector<double> local_force(fields, 0.0);
    std::vector<double> nlcc_force(fields, 0.0);
    ASSERT_EQ(call_local(cd, golden, block, work, local_force), adm::FormFactorForceStatus::OK);
    ASSERT_EQ(call_nlcc(cd, golden, block, work, nlcc_force), adm::FormFactorForceStatus::OK);

    const auto check = [&](const std::vector<double>& kernel, const std::vector<Complex>& field,
                           const std::vector<Complex>& form, const char* label) {
        const double coarse = max_difference(
            kernel, frozen_finite_difference(golden, golden.positions, field, form, 1e-3));
        const double half = max_difference(
            kernel, frozen_finite_difference(golden, golden.positions, field, form, 5e-4));
        const double tight = max_difference(
            kernel, frozen_finite_difference(golden, golden.positions, field, form, 1e-5));
        // 纯 h²：步长减半 ⇒ 偏差降 4×（相位/conj/符号错会是 O(1) 偏离，绝无此比例）。
        const double ratio = coarse / half;
        EXPECT_GT(ratio, 3.5) << label << " FD ratio 太小（非 h²）：实测 " << ratio;
        EXPECT_LT(ratio, 4.5) << label << " FD ratio 太大（非 h²）：实测 " << ratio;
        EXPECT_LT(coarse, 1e-3) << label << "：h=1e-3 偏差过大；实测 " << coarse;
        EXPECT_LT(tight, 1e-7) << label << "：h=1e-5 绝对偏差应远小于容差；实测 " << tight;
    };
    check(local_force, golden.density_g, golden.vloc_form_factor, "force_local");
    check(nlcc_force, golden.vxc_g, golden.core_form_factor, "force_nlcc");

    // 与生成器落盘的 FD 证据一致（跨语言交叉校验）：按 FD 力自身量级归一（house norm）。
    const double local_fd =
        max_difference(frozen_finite_difference(golden, golden.positions, golden.density_g,
                                                golden.vloc_form_factor, 1e-5),
                       golden.force_local_finite_difference);
    const double nlcc_fd =
        max_difference(frozen_finite_difference(golden, golden.positions, golden.vxc_g,
                                                golden.core_form_factor, 1e-5),
                       golden.force_nlcc_finite_difference);
    EXPECT_LT(local_fd,
              fd_tol * std::max(1.0, max_component(golden.force_local_finite_difference)));
    EXPECT_LT(nlcc_fd, fd_tol * std::max(1.0, max_component(golden.force_nlcc_finite_difference)));
}

// --- 硬门 3：G = 0 贡献精确 0 -----------------------------------------------------------------
TEST(FormFactorForceZeroModeTest, ZeroWavevectorContributesExactlyZero) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(DECOMPOSITION_SERIAL_TOL, DECOMPOSITION_MPI_TOL);

    // (a) zero_mode_only：field/f 只在 G=0 非零 ⇒ force 精确 0（−iG = 0）。
    ForceGolden zero_golden;
    ASSERT_TRUE(load_golden(golden_path("zero_mode_only"), zero_golden));
    const LocalBlock zero_block = local_block(zero_golden, cd);
    std::vector<double> zero_work(zero_golden.natom * 3, 0.0);
    std::vector<double> zero_result(zero_golden.natom * 3, 1.0);
    ASSERT_EQ(call_local(cd, zero_golden, zero_block, zero_work, zero_result),
              adm::FormFactorForceStatus::OK);
    for (const double value : zero_result) {
        EXPECT_DOUBLE_EQ(value, 0.0) << "仅 G=0 场 ⇒ 局域力精确 0";
    }
    std::fill(zero_result.begin(), zero_result.end(), 1.0);
    ASSERT_EQ(call_nlcc(cd, zero_golden, zero_block, zero_work, zero_result),
              adm::FormFactorForceStatus::OK);
    for (const double value : zero_result) {
        EXPECT_DOUBLE_EQ(value, 0.0) << "仅 G=0 场 ⇒ NLCC 力精确 0";
    }

    // (b) 一般场：把 G=0 行的 field/form 乘一个常数，力必须逐位不变（G=0 行不贡献）。
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_multi_atom"), golden));
    const std::size_t fields = golden.natom * 3;
    std::vector<double> work(fields, 0.0);
    std::vector<double> reference(fields, 0.0);
    ASSERT_EQ(call_local(cd, golden, local_block(golden, cd), work, reference),
              adm::FormFactorForceStatus::OK);
    std::size_t origin = 0;
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        if (golden.g_cart[ig * 3] == 0.0 && golden.g_cart[ig * 3 + 1] == 0.0 &&
            golden.g_cart[ig * 3 + 2] == 0.0) {
            origin = ig;
        }
    }
    ForceGolden perturbed = golden;
    perturbed.density_g[origin] *= 3.5;
    perturbed.vloc_form_factor[origin] *= -2.0;
    std::vector<double> shifted(fields, 0.0);
    ASSERT_EQ(call_local(cd, perturbed, local_block(perturbed, cd), work, shifted),
              adm::FormFactorForceStatus::OK);
    EXPECT_LT(max_difference(shifted, reference), tol * std::max(1.0, max_component(reference)))
        << "G=0 行不应贡献力（−iG = 0）";

    // (c) 把一般场里除 G=0 外的所有行清零 ⇒ 力精确 0。
    ForceGolden masked = golden;
    for (std::size_t ig = 0; ig < masked.npt; ++ig) {
        if (ig != origin) {
            masked.density_g[ig] = Complex(0.0, 0.0);
            masked.vloc_form_factor[ig] = Complex(0.0, 0.0);
        }
    }
    std::vector<double> masked_result(fields, 1.0);
    ASSERT_EQ(call_local(cd, masked, local_block(masked, cd), work, masked_result),
              adm::FormFactorForceStatus::OK);
    for (const double value : masked_result) {
        EXPECT_DOUBLE_EQ(value, 0.0) << "只留 G=0 行 ⇒ 力精确 0";
    }
}

// --- 硬门 4：local / nlcc 同构（wrapper == 直调代数，逐位）------------------------------------
TEST(FormFactorForceWrapperTest, WrappersEqualDirectAlgebra) {
    const adm::CommunicationDomain cd;
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("complex_form_factor"), golden));
    const LocalBlock block = local_block(golden, cd);
    const std::size_t fields = golden.natom * 3;

    std::vector<double> work(fields, 0.0);
    std::vector<double> wrapper(fields, 0.0);
    std::vector<double> direct(fields, 0.0);
    ASSERT_EQ(call_local(cd, golden, block, work, wrapper), adm::FormFactorForceStatus::OK);
    ASSERT_EQ(adm::calc_form_factor_force(cd, golden.positions, block.g_cart, block.density_g,
                                          block.vloc_form_factor, golden.volume, work, direct),
              adm::FormFactorForceStatus::OK);
    for (std::size_t index = 0; index < fields; ++index) {
        EXPECT_EQ(wrapper[index], direct[index]) << "calc_force_local 与代数内核逐位不同";
    }

    ASSERT_EQ(call_nlcc(cd, golden, block, work, wrapper), adm::FormFactorForceStatus::OK);
    ASSERT_EQ(adm::calc_form_factor_force(cd, golden.positions, block.g_cart, block.vxc_g,
                                          block.core_form_factor, golden.volume, work, direct),
              adm::FormFactorForceStatus::OK);
    for (std::size_t index = 0; index < fields; ++index) {
        EXPECT_EQ(wrapper[index], direct[index]) << "calc_force_nlcc 与代数内核逐位不同";
    }
}

// --- 硬门 5：抗变异（严格代数重建 + 错项必须显著偏离）-----------------------------------------
TEST(FormFactorForceMutationTest, WrongTermsDeviateSignificantly) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(DECOMPOSITION_SERIAL_TOL, DECOMPOSITION_MPI_TOL);
    for (const char* name : {"triclinic_multi_atom", "complex_form_factor", "si_realistic"}) {
        ForceGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const LocalBlock block = local_block(golden, cd);
        const std::size_t fields = golden.natom * 3;
        std::vector<double> work(fields, 0.0);
        std::vector<double> kernel(fields, 0.0);
        ASSERT_EQ(call_local(cd, golden, block, work, kernel), adm::FormFactorForceStatus::OK);

        // 严格代数重建（测试侧独立实现）必须逐位/近逐位重建内核力。
        const std::vector<double> rebuilt =
            build_algebra(cd, golden, block, AlgebraVariant::CORRECT);
        EXPECT_LT(max_difference(rebuilt, kernel), tol * std::max(1.0, max_component(kernel)))
            << name << "：测试侧代数未能重建内核力";

        for (const AlgebraVariant variant :
             {AlgebraVariant::NO_MINUS_I, AlgebraVariant::SWAP_REAL_IMAG,
              AlgebraVariant::PHASE_SIGN_FLIP, AlgebraVariant::FIELD_NOT_CONJUGATED,
              AlgebraVariant::MISSING_VOLUME, AlgebraVariant::PLUS_SIGN}) {
            const double gap = max_difference(build_algebra(cd, golden, block, variant), kernel);
            EXPECT_GT(gap, MUTATION_GAP)
                << name << "：变异不可分辨 variant=" << static_cast<int>(variant) << "；实测 "
                << gap;
        }

        // 漏 allreduce：P=1 时本地即全局；P≥2 时本地部分力必须显著不同于全局力。
        const std::vector<double> local_only =
            build_algebra(cd, golden, block, AlgebraVariant::NO_REDUCE);
        const double local_gap = max_difference(local_only, kernel);
        if (cd.size() > 1) {
            EXPECT_GT(local_gap, REDUCTION_FINGERPRINT * std::max(max_component(kernel), 1e-12))
                << name << "：本地部分力与全局力几乎相同，抓不到缺 allreduce；实测 " << local_gap;
        } else {
            EXPECT_LT(local_gap, tol * std::max(1.0, max_component(kernel)))
                << name << "：P=1 时本地即全局";
        }
    }
}

// --- 硬门 6：守卫 / 退化 ---------------------------------------------------------------------
TEST(FormFactorForceGuardTest, RejectsBadShapesAndValues) {
    const adm::CommunicationDomain cd;
    std::vector<double> positions{0.0, 0.0, 0.0};
    std::vector<double> g_cart{0.0, 0.0, 0.0};
    std::vector<Complex> field{Complex(1.0, 0.0)};
    std::vector<Complex> form{Complex(1.0, 0.0)};
    std::vector<double> work(3, 0.0);
    std::vector<double> result(3, 0.0);

    const auto call = [&](std::span<const double> local_positions, std::span<const double> local_g,
                          std::span<const Complex> local_field, std::span<const Complex> local_form,
                          double volume, std::span<double> local_work,
                          std::span<double> local_result) {
        return adm::calc_form_factor_force(cd, local_positions, local_g, local_field, local_form,
                                           volume, local_work, local_result);
    };

    // 形状。
    EXPECT_EQ(
        call(std::span<const double>(positions.data(), 2), g_cart, field, form, 1.0, work, result),
        adm::FormFactorForceStatus::BAD_SHAPE);
    EXPECT_EQ(
        call(positions, std::span<const double>(g_cart.data(), 2), field, form, 1.0, work, result),
        adm::FormFactorForceStatus::BAD_SHAPE);
    EXPECT_EQ(
        call(positions, g_cart, std::span<const Complex>(field.data(), 0), form, 1.0, work, result),
        adm::FormFactorForceStatus::BAD_SHAPE);
    EXPECT_EQ(
        call(positions, g_cart, field, std::span<const Complex>(form.data(), 0), 1.0, work, result),
        adm::FormFactorForceStatus::BAD_SHAPE);
    EXPECT_EQ(call(positions, g_cart, field, form, 1.0, std::span<double>(work.data(), 2), result),
              adm::FormFactorForceStatus::BAD_SHAPE);
    EXPECT_EQ(call(positions, g_cart, field, form, 1.0, work, std::span<double>(result.data(), 2)),
              adm::FormFactorForceStatus::BAD_SHAPE);

    // 数值非法：体积 / 位置 / g_cart / field / form。
    EXPECT_EQ(call(positions, g_cart, field, form, 0.0, work, result),
              adm::FormFactorForceStatus::BAD_VALUE);
    EXPECT_EQ(call(positions, g_cart, field, form, -1.0, work, result),
              adm::FormFactorForceStatus::BAD_VALUE);
    EXPECT_EQ(call(positions, g_cart, field, form, std::numeric_limits<double>::quiet_NaN(), work,
                   result),
              adm::FormFactorForceStatus::BAD_VALUE);
    EXPECT_EQ(
        call(positions, g_cart, field, form, std::numeric_limits<double>::infinity(), work, result),
        adm::FormFactorForceStatus::BAD_VALUE);
    std::vector<double> invalid_positions = positions;
    invalid_positions[1] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(call(invalid_positions, g_cart, field, form, 1.0, work, result),
              adm::FormFactorForceStatus::BAD_VALUE);
    std::vector<double> invalid_g = g_cart;
    invalid_g[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(call(positions, invalid_g, field, form, 1.0, work, result),
              adm::FormFactorForceStatus::BAD_VALUE);
    std::vector<Complex> invalid_field{Complex(std::numeric_limits<double>::quiet_NaN(), 0.0)};
    EXPECT_EQ(call(positions, g_cart, invalid_field, form, 1.0, work, result),
              adm::FormFactorForceStatus::BAD_VALUE);
    std::vector<Complex> invalid_form{Complex(0.0, std::numeric_limits<double>::infinity())};
    EXPECT_EQ(call(positions, g_cart, field, invalid_form, 1.0, work, result),
              adm::FormFactorForceStatus::BAD_VALUE);
}

TEST(FormFactorForceDegenerateTest, EmptyGEmptyPositionsAndSingletonStayFinite) {
    const adm::CommunicationDomain cd;
    std::vector<double> positions{0.5, -0.25, 0.125};
    std::vector<double> g_cart{0.3, -0.2, 0.1};
    std::vector<Complex> field{Complex(0.4, -0.7)};
    std::vector<Complex> form{Complex(0.9, 0.2)};
    std::vector<double> work(3, 0.0);
    std::vector<double> result(3, 0.0);

    // 空 G 块（npt = 0）：合法退化，力精确 0 且有限。
    EXPECT_EQ(
        adm::calc_force_local(cd, positions, std::span<const double>(), {}, {}, 2.0, work, result),
        adm::FormFactorForceStatus::OK);
    for (const double value : result) {
        EXPECT_TRUE(std::isfinite(value));
        EXPECT_DOUBLE_EQ(value, 0.0) << "空 G 块 ⇒ 力 0";
    }

    // 空 positions（natom = 0）：输出为空，不崩。
    std::vector<double> empty_positions;
    std::vector<double> empty_work;
    std::vector<double> empty_force;
    EXPECT_EQ(adm::calc_force_nlcc(cd, empty_positions, g_cart, field, form, 2.0, empty_work,
                                   empty_force),
              adm::FormFactorForceStatus::OK);
    EXPECT_TRUE(empty_force.empty());

    // 单原子单 G：有限输出。
    EXPECT_EQ(adm::calc_force_local(cd, positions, g_cart, field, form, 2.0, work, result),
              adm::FormFactorForceStatus::OK);
    for (const double value : result) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

// --- 硬门 7：零热路径分配 + scratch 复用 + 尾部哨兵 ------------------------------------------
TEST(FormFactorForceMemoryTest, ZeroAllocationScratchReuseAndTailSentinels) {
    const adm::CommunicationDomain cd;
    const double tol = adm_test::select_tol(GOLDEN_FORCE_SERIAL_TOL, GOLDEN_FORCE_MPI_TOL);
    ForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_multi_atom"), golden));
    const LocalBlock block = local_block(golden, cd);
    const std::size_t fields = golden.natom * 3;
    constexpr std::size_t TAIL = 7;
    constexpr double SENTINEL = -12345.5;

    // 带尾部哨兵的存储：内核只允许写逻辑长度内的元素（span 长度即契约）。
    std::vector<double> g_cart(block.g_cart.begin(), block.g_cart.end());
    std::vector<Complex> field(block.density_g.begin(), block.density_g.end());
    std::vector<Complex> form(block.vloc_form_factor.begin(), block.vloc_form_factor.end());
    std::vector<double> work(fields, 0.0);
    std::vector<double> result(fields, 0.0);
    const std::size_t g_size = g_cart.size();
    const std::size_t field_size = field.size();
    g_cart.resize(g_size + TAIL, SENTINEL);
    field.resize(field_size + TAIL, Complex(SENTINEL, SENTINEL));
    form.resize(field_size + TAIL, Complex(SENTINEL, SENTINEL));
    work.resize(fields + TAIL, SENTINEL);
    result.resize(fields + TAIL, SENTINEL);

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        const adm::FormFactorForceStatus status = adm::calc_force_local(
            cd, golden.positions, std::span<const double>(g_cart.data(), g_size),
            std::span<const Complex>(field.data(), field_size),
            std::span<const Complex>(form.data(), field_size), golden.volume,
            std::span<double>(work.data(), fields), std::span<double>(result.data(), fields));
        allocations = probe.count();
        EXPECT_EQ(status, adm::FormFactorForceStatus::OK);
    }
    EXPECT_EQ(allocations, 0U) << "内核不分配内存（逐 G 逐原子 O(1)）";
    EXPECT_LT(max_difference(std::vector<double>(result.begin(), result.begin() + fields),
                             golden.force_local),
              tol * std::max(1.0, max_component(golden.force_local)));

    // 尾部哨兵：逻辑长度之外保持原值。
    for (std::size_t index = g_size; index < g_cart.size(); ++index) {
        EXPECT_EQ(g_cart[index], SENTINEL) << "g_cart 越界写 index=" << index;
    }
    for (std::size_t index = field_size; index < field.size(); ++index) {
        EXPECT_EQ(field[index], Complex(SENTINEL, SENTINEL)) << "field 越界写 index=" << index;
        EXPECT_EQ(form[index], Complex(SENTINEL, SENTINEL)) << "form 越界写 index=" << index;
    }
    for (std::size_t index = fields; index < work.size(); ++index) {
        EXPECT_EQ(work[index], SENTINEL) << "force_work 越界写 index=" << index;
        EXPECT_EQ(result[index], SENTINEL) << "force_result 越界写 index=" << index;
    }

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核清零 force_work）。
    std::vector<double> fresh_work(fields, 0.0);
    std::vector<double> dirty_work(fields, DIRTY_SCRATCH_VALUE);
    std::vector<double> fresh_result(fields, 0.0);
    std::vector<double> dirty_result(fields, DIRTY_SCRATCH_VALUE);
    ASSERT_EQ(call_local(cd, golden, block, fresh_work, fresh_result),
              adm::FormFactorForceStatus::OK);
    ASSERT_EQ(call_local(cd, golden, block, dirty_work, dirty_result),
              adm::FormFactorForceStatus::OK);
    for (std::size_t index = 0; index < fields; ++index) {
        EXPECT_EQ(fresh_result[index], dirty_result[index])
            << "scratch 旧内容被读入 index=" << index;
    }
}

} // namespace
