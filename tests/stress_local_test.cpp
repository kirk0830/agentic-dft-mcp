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

#include "abk/parallel/communication_domain.h"
#include "abk/scf/stress.h"

// 解析应力第二子卡：局域赝势项（report ②）+ dṽ/dG² 导数核。
// 硬门：
//  1. 对 Python 独立前向 FD 逐分量（tools/gen_stress_local_golden.py，固定 G 集合只仿射变形）；
//  2. report 的未定项「type3 减 / 库仑加」相对符号——由 golden 的 FD 与两个解析锚点钉死；
//  3. 立方对称 / G=0 跳过 / 归约指纹 / 守卫 / 零热路径分配。

namespace {

using Complex = std::complex<double>;

//: 对 Python 解析基准（numpy 独立转写）的判据：同一公式、只差求和顺序的舍入。
constexpr double GOLDEN_ANALYTIC_TOL = 1e-12;
//: 对 Python 有限差分基准的判据：h = 1e-3 固定 G 集合，实测最大偏差 ~9e-8（见数据目录 README），
//: 取 1e-6 留一个量级余量。
constexpr double GOLDEN_CENTRAL_TOL = 1e-6;
//: 解析锚点（闭式导数 / 对称构造）判据。
constexpr double ANCHOR_TOL = 1e-12;
//: 符号钉死的最小可观测差距：翻转相对符号后解析值偏离 FD 的量级应远大于此。
constexpr double SIGN_PINNING_MIN_GAP = 1e-2;
//: 归约抗变异指纹：本地部分和与全局值的差必须显著（缺 allreduce 时 P=2 只看本地）。
constexpr double REDUCTION_FINGERPRINT = 1e-2;
//: 脏 scratch 的哨兵量级（具名常量，避免字面量被命名 lint 误读成缩写段）。
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
//: 库仑因子 4π（e² = 1，Hartree）。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;

// --- 热路径零分配探针（ADR-0019：scratch/输出全由调用方给）----------------------------------
std::atomic<std::size_t> allocation_count{0};
std::atomic<bool> tracking_enabled{false};

class AllocationProbe {
public:
    AllocationProbe() {
        allocation_count.store(0, std::memory_order_relaxed);
        tracking_enabled.store(true, std::memory_order_relaxed);
    }
    ~AllocationProbe() {
        tracking_enabled.store(false, std::memory_order_relaxed);
    }
    AllocationProbe(const AllocationProbe&) = delete;
    AllocationProbe& operator=(const AllocationProbe&) = delete;
    std::size_t count() const {
        return allocation_count.load(std::memory_order_relaxed);
    }
};

//: 球 Bessel j₀/j₁ 的独立闭式（测试侧，不调被测 bessel，避免同源）。
double j_zero(double argument) {
    if (argument == 0.0) {
        return 1.0;
    }
    return std::sin(argument) / argument;
}

double j_one(double argument) {
    if (argument == 0.0) {
        return 0.0;
    }
    return std::sin(argument) / (argument * argument) - std::cos(argument) / argument;
}

} // namespace

void* operator new(std::size_t size) {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        allocation_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* memory = std::malloc(size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

namespace {

// --- golden 数据（tools/gen_stress_local_golden.py 生成；全局数组按块切给各 rank）-----------
struct Golden {
    std::string name;
    bool impose_cubic = false;
    std::size_t ng = 0;
    std::size_t nmesh = 0;
    double volume = 0.0;
    double central_step = 0.0;
    double valence_charge = 0.0;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> local_radial;
    std::vector<double> g_cart;            // (ng,3) 行主序
    std::vector<Complex> structure_factor; // (ng,)
    std::vector<Complex> rho_g;            // (ng,)
    double local_energy = 0.0;
    std::array<double, 6> analytic{};
    std::array<double, 6> analytic_flipped{};
    std::array<double, 6> central{};
    double trace_central = 0.0;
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

bool load_golden(const std::string& path, Golden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    TokenStream input(tokens);
    while (!input.done()) {
        const std::string key = input.next();
        if (key == "version" || key == "impose_cubic") {
            if (key == "impose_cubic") {
                golden.impose_cubic = input.next_size() != 0;
            } else {
                input.next_size();
            }
        } else if (key == "case") {
            golden.name = input.next();
        } else if (key == "reference") {
            input.next();
        } else if (key == "ng") {
            golden.ng = input.next_size();
        } else if (key == "nmesh") {
            golden.nmesh = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            input.next_double();
        } else if (key == "fd_step") {
            golden.central_step = input.next_double();
        } else if (key == "valence_charge") {
            golden.valence_charge = input.next_double();
        } else if (key == "grid_radius") {
            golden.grid_radius.resize(golden.nmesh);
            for (double& value : golden.grid_radius) {
                value = input.next_double();
            }
        } else if (key == "grid_weights") {
            golden.grid_weights.resize(golden.nmesh);
            for (double& value : golden.grid_weights) {
                value = input.next_double();
            }
        } else if (key == "local_radial") {
            golden.local_radial.resize(golden.nmesh);
            for (double& value : golden.local_radial) {
                value = input.next_double();
            }
        } else if (key == "g_cart") {
            const std::size_t count = input.next_size();
            golden.g_cart.resize(count);
            for (double& value : golden.g_cart) {
                value = input.next_double();
            }
        } else if (key == "structure_factor") {
            const std::size_t count = input.next_size(); // 复数的实/虚展开长度（= 2·ng）
            golden.structure_factor.resize(count / 2);
            for (Complex& value : golden.structure_factor) {
                value = input.next_complex();
            }
        } else if (key == "rho_g") {
            const std::size_t count = input.next_size();
            golden.rho_g.resize(count / 2);
            for (Complex& value : golden.rho_g) {
                value = input.next_complex();
            }
        } else if (key == "local_energy") {
            golden.local_energy = input.next_double();
        } else if (key == "analytic_local") {
            input.next_size();
            for (double& value : golden.analytic) {
                value = input.next_double();
            }
        } else if (key == "analytic_local_flipped") {
            input.next_size();
            for (double& value : golden.analytic_flipped) {
                value = input.next_double();
            }
        } else if (key == "fd_local") {
            input.next_size();
            for (double& value : golden.central) {
                value = input.next_double();
            }
        } else if (key == "trace_fd_local") {
            golden.trace_central = input.next_double();
        } else {
            return false;
        }
    }
    return golden.ng * 3 == golden.g_cart.size() && golden.ng == golden.structure_factor.size() &&
           golden.ng == golden.rho_g.size() && golden.nmesh == golden.grid_radius.size() &&
           golden.nmesh == golden.grid_weights.size() && golden.nmesh == golden.local_radial.size();
}

std::string golden_path(const std::string& name) {
    return std::string(ABK_TEST_DATA_DIR) + "/stress_local/" + name + ".txt";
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

//: 本 rank 的 G 侧局部输入（G 行、|G|²、S(G)、ρ(G)）；径向网格与 Z/Ω 是各 rank 复制的输入。
struct LocalG {
    std::size_t ng = 0;
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> structure_factor;
    std::vector<Complex> rho_g;
};

LocalG slice_g(const Golden& golden, const BlockSlice& slice) {
    LocalG local;
    local.ng = slice.size();
    local.g_cart.resize(local.ng * 3);
    local.g_squared.resize(local.ng);
    local.structure_factor.resize(local.ng);
    local.rho_g.resize(local.ng);
    for (std::size_t row = 0; row < local.ng; ++row) {
        const std::size_t global = slice.start + row;
        double squared = 0.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            const double value = golden.g_cart[global * 3 + coordinate];
            local.g_cart[row * 3 + coordinate] = value;
            squared += value * value;
        }
        local.g_squared[row] = squared;
        local.structure_factor[row] = golden.structure_factor[global];
        local.rho_g[row] = golden.rho_g[global];
    }
    return local;
}

std::array<double, 6> to_array(std::span<const double> values) {
    std::array<double, 6> result{};
    std::copy(values.begin(), values.begin() + 6, result.begin());
    return result;
}

void expect_close(std::span<const double> actual, const std::array<double, 6>& expected,
                  double tolerance, const std::string& label) {
    for (std::size_t component = 0; component < 6; ++component) {
        const double scale = std::max(1.0, std::abs(expected[component]));
        EXPECT_NEAR(actual[component], expected[component], tolerance * scale)
            << label << " component=" << component;
    }
}

//: scratch 集合（调用方预分配；热路径零分配）。
struct LocalScratch {
    std::vector<double> derivative_integrand; // nmesh
    std::vector<double> radial_derivative;    // ng
    std::vector<double> derivative;           // ng
    std::vector<double> weights;              // ng
};

LocalScratch make_scratch(std::size_t nmesh, std::size_t ng_local, double fill) {
    nmesh = std::max(nmesh, std::size_t{1});
    const std::size_t ng = std::max(ng_local, std::size_t{1});
    LocalScratch scratch;
    scratch.derivative_integrand.assign(nmesh, fill);
    scratch.radial_derivative.assign(ng, fill);
    scratch.derivative.assign(ng, fill);
    scratch.weights.assign(ng, fill);
    return scratch;
}

std::array<double, 6> call_local(const abk::CommunicationDomain& cd, const Golden& golden,
                                 const LocalG& local, LocalScratch& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5; // 尾哨兵：内核只写 [0,6)
    const abk::StressStatus status = abk::calc_stress_local(
        cd, local.rho_g, local.structure_factor, local.g_cart, local.g_squared, golden.grid_radius,
        golden.grid_weights, golden.local_radial, golden.local_energy, golden.volume,
        golden.valence_charge, scratch.derivative_integrand, scratch.radial_derivative,
        scratch.derivative, scratch.weights, std::span<double>(output.data(), 6));
    EXPECT_EQ(status, abk::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

// --- 硬门 1：逐分量对 Python FD + numpy 解析基准 ---------------------------------------------
class LocalGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(LocalGoldenTest, MatchesAnalyticAndFiniteDifference) {
    const abk::CommunicationDomain cd;
    Golden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;

    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    LocalScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    const std::array<double, 6> stress = call_local(cd, golden, local, scratch);

    for (const double value : stress) {
        EXPECT_TRUE(std::isfinite(value)) << "G=0 未跳过 / 导数核发散会得到非有限值";
    }
    expect_close(stress, golden.analytic, GOLDEN_ANALYTIC_TOL, name + "/analytic");
    expect_close(stress, golden.central, GOLDEN_CENTRAL_TOL, name + "/fd");

    // 体变迹交叉：Tr σ^loc 与独立体变 FD。
    const double trace = stress[0] + stress[1] + stress[2];
    EXPECT_NEAR(trace, golden.trace_central, GOLDEN_CENTRAL_TOL) << name << "：Tr σ^loc vs 体变 FD";
}

INSTANTIATE_TEST_SUITE_P(Golden, LocalGoldenTest,
                         ::testing::Values("si_cubic_symmetric", "si_triclinic_general",
                                           "si_large_cell_coulomb"));

// --- 硬门 2：report 未定项符号钉死（type3 减 / 库仑加）--------------------------------------
TEST(LocalSignPinningTest, FlippedRelativeSignDisagreesWithFiniteDifference) {
    // golden 的 analytic_local 用推导符号（type3 负、库仑正）；analytic_local_flipped 把两者
    // 同时取反。FD 与前者差 ~1e-8、与后者差 ~1e-1——这就是本卡「不照抄外部实现」的钉死证据。
    for (const char* name :
         {"si_cubic_symmetric", "si_triclinic_general", "si_large_cell_coulomb"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        double correct_difference = 0.0;
        double flipped_difference = 0.0;
        for (std::size_t component = 0; component < 6; ++component) {
            correct_difference = std::max(correct_difference, std::abs(golden.analytic[component] -
                                                                       golden.central[component]));
            flipped_difference =
                std::max(flipped_difference,
                         std::abs(golden.analytic_flipped[component] - golden.central[component]));
        }
        EXPECT_GT(flipped_difference, SIGN_PINNING_MIN_GAP)
            << name << "：翻转相对符号后仍贴近 FD，符号未被钉死";
        EXPECT_LT(correct_difference, GOLDEN_CENTRAL_TOL)
            << name << "：推导符号与 FD 不符（type3/库仑相对符号可能反了）";
        EXPECT_GT(flipped_difference, 1.0e4 * correct_difference) << name << "：钉死余量不足";
    }
}

// --- 硬门 3：导数核的两个闭式锚点（分别钉住 type3 与库仑项的符号/因子）----------------------
TEST(DerivativeKernelAnchorTest, Type3TermSignAndFactor) {
    // Z = 0、单点径向网格 r = rab = 1、V = 1 ⇒ short_range = 1、derivative_integrand = 1，
    // 故 dṽ/dG² = −(4π/(2ΩG))·j₁(G)（G > 0），G = 0 取 0。符号/因子全部闭式可核。
    const double volume = 5.0;
    const std::array<double, 1> radius{1.0};
    const std::array<double, 1> weights{1.0};
    const std::array<double, 1> local_radial{1.0};
    const std::array<double, 4> g_squared{0.0, 0.25, 1.0, 4.0};
    std::array<double, 4> derivative{};
    std::array<double, 4> radial_scratch{};
    std::array<double, 1> derivative_integrand{};
    abk::calc_vloc_derivative(g_squared, radius, weights, local_radial, volume, 0.0,
                              derivative_integrand, radial_scratch, derivative);
    EXPECT_DOUBLE_EQ(derivative[0], 0.0);
    for (std::size_t index = 1; index < g_squared.size(); ++index) {
        const double g_norm = std::sqrt(g_squared[index]);
        const double expected = -COULOMB_FACTOR / (2.0 * volume * g_norm) * j_one(g_norm);
        EXPECT_NEAR(derivative[index], expected, ANCHOR_TOL * std::max(1.0, std::abs(expected)))
            << "type3 导数锚点 G=" << g_norm;
    }
}

TEST(DerivativeKernelAnchorTest, CoulombTermSignAndFactor) {
    // V_loc(r) = −Z·erf(r)/r ⇒ short_range ≡ 0（type3 项精确为 0），导数只剩库仑回加项
    // dṽ/dG² = (4πZ/Ω)·e^{−G²/4}(G²/4+1)/G⁴（**正号**）。
    const double volume = 7.5;
    const double valence_charge = 2.0;
    const std::array<double, 3> radius{0.5, 1.5, 3.0};
    const std::array<double, 3> weights{0.4, 0.8, 1.5};
    std::array<double, 3> local_radial{};
    for (std::size_t index = 0; index < radius.size(); ++index) {
        local_radial[index] = -valence_charge * std::erf(radius[index]) / radius[index];
    }
    const std::array<double, 3> g_squared{0.0, 0.6, 2.5};
    std::array<double, 3> derivative{};
    std::array<double, 3> radial_scratch{};
    std::array<double, 3> derivative_integrand{};
    abk::calc_vloc_derivative(g_squared, radius, weights, local_radial, volume, valence_charge,
                              derivative_integrand, radial_scratch, derivative);
    EXPECT_DOUBLE_EQ(derivative[0], 0.0);
    for (std::size_t index = 1; index < g_squared.size(); ++index) {
        const double squared = g_squared[index];
        const double expected = COULOMB_FACTOR * valence_charge / volume *
                                std::exp(-0.25 * squared) * (0.25 * squared + 1.0) /
                                (squared * squared);
        EXPECT_NEAR(derivative[index], expected, ANCHOR_TOL * std::max(1.0, std::abs(expected)))
            << "库仑导数锚点 |G|²=" << squared;
    }
}

// --- 硬门 4：退化算例的独立 FD 直接钉死 calc_stress_local 的组装 -------------------------------
namespace {

double matrix_determinant(const std::array<double, 9>& matrix) {
    return matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
           matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
           matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
}

std::array<double, 9> invert_matrix(const std::array<double, 9>& matrix) {
    const double determinant = matrix_determinant(matrix);
    std::array<double, 9> inverse{};
    inverse[0] = (matrix[4] * matrix[8] - matrix[5] * matrix[7]) / determinant;
    inverse[1] = (matrix[2] * matrix[7] - matrix[1] * matrix[8]) / determinant;
    inverse[2] = (matrix[1] * matrix[5] - matrix[2] * matrix[4]) / determinant;
    inverse[3] = (matrix[5] * matrix[6] - matrix[3] * matrix[8]) / determinant;
    inverse[4] = (matrix[0] * matrix[8] - matrix[2] * matrix[6]) / determinant;
    inverse[5] = (matrix[2] * matrix[3] - matrix[0] * matrix[5]) / determinant;
    inverse[6] = (matrix[3] * matrix[7] - matrix[4] * matrix[6]) / determinant;
    inverse[7] = (matrix[1] * matrix[6] - matrix[0] * matrix[7]) / determinant;
    inverse[8] = (matrix[0] * matrix[4] - matrix[1] * matrix[3]) / determinant;
    return inverse;
}

} // namespace

TEST(DegenerateFiniteDifferenceTest, AssemblyMatchesIndependentEnergyDerivative) {
    // 小径向网格 + 小 G 集：短程化核 A·r·e^{−r²} 与真实库仑尾同时存在，两项量级相当，
    // 相对符号若弄反 FD 立刻分离。能量函数完全在测试侧用 j₀ 闭式重建（不调被测导数核）。
    const abk::CommunicationDomain cd;
    const std::array<double, 4> radius{0.5, 1.2, 2.5, 5.0};
    const std::array<double, 4> weights{0.35, 0.9, 1.7, 3.0};
    const double valence_charge = 2.0;
    const double volume = 3.0;
    const double short_range_amplitude = 0.3;
    std::array<double, 4> local_radial{};
    std::array<double, 4> integrand{};
    double alpha_zero = 0.0;
    for (std::size_t index = 0; index < radius.size(); ++index) {
        const double error_function = std::erf(radius[index]);
        const double gaussian = std::exp(-radius[index] * radius[index]);
        local_radial[index] =
            -valence_charge * error_function / radius[index] + short_range_amplitude * gaussian;
        const double short_range =
            radius[index] * local_radial[index] + valence_charge * error_function;
        integrand[index] = short_range * radius[index] * weights[index];
        alpha_zero +=
            radius[index] * (radius[index] * local_radial[index] + valence_charge) * weights[index];
    }

    const std::size_t ng = 4;
    const std::array<double, 12> g_cart{0.0,  0.0, 0.0,  0.9, 0.2,  0.1,
                                        -0.4, 1.1, -0.3, 0.6, -0.7, 1.3};
    const std::array<Complex, 4> rho_g{Complex(0.5, 0.0), Complex(0.3, -0.2), Complex(-0.1, 0.4),
                                       Complex(0.2, 0.15)};
    const std::array<Complex, 4> structure_factor{Complex(1.0, 0.0), Complex(0.7, 0.3),
                                                  Complex(-0.2, 0.6), Complex(0.4, -0.5)};

    // E_loc(ε) = 4π/det · Σ_G Re[ρ*S·F(|G(ε)|²)]，G(ε) = (1+ε)^{-T}G（测试侧独立实现）。
    const auto local_energy_at = [&](const std::array<double, 9>& factor) {
        const std::array<double, 9> inverse = invert_matrix(factor);
        double total = 0.0;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            std::array<double, 3> g_strained{};
            for (std::size_t row = 0; row < 3; ++row) {
                for (std::size_t column = 0; column < 3; ++column) {
                    g_strained[row] += inverse[row * 3 + column] * g_cart[ig * 3 + column];
                }
            }
            const double squared = g_strained[0] * g_strained[0] + g_strained[1] * g_strained[1] +
                                   g_strained[2] * g_strained[2];
            double form_factor = alpha_zero;
            if (squared > 0.0) {
                const double g_norm = std::sqrt(squared);
                double radial = 0.0;
                for (std::size_t index = 0; index < radius.size(); ++index) {
                    radial += integrand[index] * j_zero(g_norm * radius[index]);
                }
                form_factor = radial - valence_charge * std::exp(-0.25 * squared) / squared;
            }
            total += std::real(std::conj(rho_g[ig]) * structure_factor[ig]) * form_factor;
        }
        return COULOMB_FACTOR * total / matrix_determinant(factor);
    };

    std::array<double, 9> identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double local_energy = local_energy_at(identity);

    // 本 rank 的局部 G 切片（与 golden 测试同一套块划分，保证 P 任意）。
    const BlockSlice slice = block_slice(ng, cd.rank(), cd.size());
    LocalG local;
    local.ng = slice.size();
    local.g_cart.assign(g_cart.begin() + static_cast<std::ptrdiff_t>(slice.start * 3),
                        g_cart.begin() + static_cast<std::ptrdiff_t>(slice.stop * 3));
    local.g_squared.resize(local.ng);
    local.structure_factor.assign(
        structure_factor.begin() + static_cast<std::ptrdiff_t>(slice.start),
        structure_factor.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    local.rho_g.assign(rho_g.begin() + static_cast<std::ptrdiff_t>(slice.start),
                       rho_g.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    for (std::size_t row = 0; row < local.ng; ++row) {
        double squared = 0.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            squared += local.g_cart[row * 3 + coordinate] * local.g_cart[row * 3 + coordinate];
        }
        local.g_squared[row] = squared;
    }
    LocalScratch scratch = make_scratch(radius.size(), local.ng, 0.0);

    std::array<double, 6> stress{};
    ASSERT_EQ(abk::calc_stress_local(cd, local.rho_g, local.structure_factor, local.g_cart,
                                     local.g_squared, radius, weights, local_radial, local_energy,
                                     volume, valence_charge, scratch.derivative_integrand,
                                     scratch.radial_derivative, scratch.derivative, scratch.weights,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);

    constexpr double CENTRAL_STEP = 1e-4;
    constexpr std::array<std::array<std::size_t, 2>, 6> COMPONENT_PAIRS{
        {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}}};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = COMPONENT_PAIRS[component][0];
        const std::size_t columns = COMPONENT_PAIRS[component][1];
        const double strain = (rows == columns) ? CENTRAL_STEP : 0.5 * CENTRAL_STEP;
        std::array<double, 9> plus = identity;
        std::array<double, 9> minus = identity;
        plus[rows * 3 + columns] += strain;
        minus[rows * 3 + columns] -= strain;
        if (rows != columns) {
            plus[columns * 3 + rows] += strain;
            minus[columns * 3 + rows] -= strain;
        }
        const double expected =
            (local_energy_at(plus) - local_energy_at(minus)) / (2.0 * CENTRAL_STEP * volume);
        EXPECT_NEAR(stress[component], expected,
                    GOLDEN_CENTRAL_TOL * std::max(1.0, std::abs(expected)))
            << "退化 FD 分量 " << component;
    }
}

// --- 硬门 5：立方对称 + G=0（单原子大胞锚点）-------------------------------------------------
TEST(LocalCubicSymmetryTest, DiagonalEqualAndOffDiagonalZero) {
    const abk::CommunicationDomain cd;
    for (const char* name : {"si_cubic_symmetric", "si_large_cell_coulomb"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        ASSERT_TRUE(golden.impose_cubic);
        const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
        const LocalG local = slice_g(golden, slice);
        LocalScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
        const std::array<double, 6> stress = call_local(cd, golden, local, scratch);
        EXPECT_NEAR(stress[0], stress[1], ANCHOR_TOL) << name << "：σ_xx = σ_yy";
        EXPECT_NEAR(stress[0], stress[2], ANCHOR_TOL) << name << "：σ_xx = σ_zz";
        EXPECT_NEAR(stress[3], 0.0, ANCHOR_TOL) << name << "：立方对称 σ_yz = 0";
        EXPECT_NEAR(stress[4], 0.0, ANCHOR_TOL) << name << "：立方对称 σ_xz = 0";
        EXPECT_NEAR(stress[5], 0.0, ANCHOR_TOL) << name << "：立方对称 σ_xy = 0";
    }
}

// --- 硬门 6：归约抗变异（缺 allreduce：P=2 只看本地部分和，P=1 看 0）--------------------------
TEST(LocalReductionTest, GlobalReductionIsObservable) {
    const abk::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    LocalScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    const std::array<double, 6> global = call_local(cd, golden, local, scratch);

    // 本地部分和（只用本 rank 的 G 行 + 本地导数核，无 allreduce）——缺归约时这就是返回的东西。
    std::array<double, 6> local_only{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (local.ng > 0) {
        abk::calc_vloc_derivative(local.g_squared, golden.grid_radius, golden.grid_weights,
                                  golden.local_radial, golden.volume, golden.valence_charge,
                                  scratch.derivative_integrand, scratch.radial_derivative,
                                  scratch.derivative);
        for (std::size_t ig = 0; ig < local.ng; ++ig) {
            if (!(local.g_squared[ig] > 0.0)) {
                scratch.weights[ig] = 0.0;
                continue;
            }
            const double overlap =
                std::real(std::conj(local.rho_g[ig]) * local.structure_factor[ig]);
            scratch.weights[ig] = -2.0 * scratch.derivative[ig] * overlap;
        }
        abk::calc_strain_coupling_6(std::span<const double>(scratch.weights.data(), local.ng),
                                    local.g_cart,
                                    std::span<double>(local_only.data(), local_only.size()));
        for (std::size_t component = 0; component < 3; ++component) {
            local_only[component] += -golden.local_energy / golden.volume;
        }
    }

    if (cd.size() == 1 || local.ng == 0 || local.ng == golden.ng) {
        return; // P=1 或本 rank 无 G：本地即全局，无区分度。
    }
    double scale = 0.0;
    double difference = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        scale = std::max(scale, std::abs(global[component]));
        difference = std::max(difference, std::abs(global[component] - local_only[component]));
    }
    EXPECT_GT(difference, REDUCTION_FINGERPRINT * std::max(scale, 1e-12))
        << "本地部分和与全局值几乎相同：本例在该分布下抓不到缺 allreduce";
}

// --- 硬门 7：空输入 / 形状守卫 / 非法值（ADR-0027 禁则 5）------------------------------------
TEST(LocalGuardTest, EmptyAndBadInputs) {
    const abk::CommunicationDomain cd;
    std::array<double, 6> stress{};
    const std::array<double, 2> radius{1.0, 2.0};
    const std::array<double, 2> weights{0.5, 1.0};
    const std::array<double, 2> local_radial{-1.0, -0.2};
    std::array<double, 2> derivative_integrand{};
    std::array<double, 2> ng_scratch{};

    // 空 G 集（nmesh > 0）是合法退化：只剩 −δ·E_loc/Ω。
    ASSERT_EQ(abk::calc_stress_local(cd, std::span<const Complex>{}, std::span<const Complex>{},
                                     std::span<const double>{}, std::span<const double>{}, radius,
                                     weights, local_radial, -6.0, 4.0, 2.0, derivative_integrand,
                                     ng_scratch, ng_scratch, ng_scratch,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);
    for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(stress[component], 1.5, ANCHOR_TOL) << "空 G：−E_loc/Ω = 6/4";
    }
    for (std::size_t component = 3; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(stress[component], 0.0);
    }

    // nmesh = 0 也是合法退化（径向网格空 ⇒ 导数 0 ⇒ 只有对角项）。
    ASSERT_EQ(abk::calc_stress_local(cd, std::span<const Complex>{}, std::span<const Complex>{},
                                     std::span<const double>{}, std::span<const double>{},
                                     std::span<const double>{}, std::span<const double>{},
                                     std::span<const double>{}, -6.0, 4.0, 2.0, std::span<double>{},
                                     std::span<double>{}, std::span<double>{}, std::span<double>{},
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);
    EXPECT_NEAR(stress[0], 1.5, ANCHOR_TOL);

    const std::array<double, 4> bad_g{1.0, 0.0, 0.0, 0.0}; // 不是 3 的整数倍
    EXPECT_EQ(abk::calc_stress_local(cd, std::span<const Complex>{}, std::span<const Complex>{},
                                     bad_g, std::span<const double>{}, radius, weights,
                                     local_radial, 0.0, 4.0, 2.0, derivative_integrand, ng_scratch,
                                     ng_scratch, ng_scratch,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);

    const std::array<double, 3> one_g{1.0, 0.0, 0.0};
    const std::array<double, 1> one_squared{1.0};
    const std::array<Complex, 1> one_factor{Complex(1.0, 0.0)};
    // scratch 不足 ng。
    EXPECT_EQ(abk::calc_stress_local(cd, one_factor, one_factor, one_g, one_squared, radius,
                                     weights, local_radial, 0.0, 4.0, 2.0, derivative_integrand,
                                     std::span<double>{}, std::span<double>{}, std::span<double>{},
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // 体积非正 / 能量非有限 / Z 为负。
    EXPECT_EQ(abk::calc_stress_local(cd, one_factor, one_factor, one_g, one_squared, radius,
                                     weights, local_radial, 0.0, -1.0, 2.0, derivative_integrand,
                                     ng_scratch, ng_scratch, ng_scratch,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    EXPECT_EQ(abk::calc_stress_local(cd, one_factor, one_factor, one_g, one_squared, radius,
                                     weights, local_radial, std::numeric_limits<double>::infinity(),
                                     4.0, 2.0, derivative_integrand, ng_scratch, ng_scratch,
                                     ng_scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    EXPECT_EQ(abk::calc_stress_local(cd, one_factor, one_factor, one_g, one_squared, radius,
                                     weights, local_radial, 0.0, 4.0, -1.0, derivative_integrand,
                                     ng_scratch, ng_scratch, ng_scratch,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
}

// --- 硬门 8：零热路径分配 + scratch 复用逐位 ------------------------------------------------
TEST(LocalMemoryTest, ZeroAllocationAndScratchReuse) {
    const abk::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    LocalScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    std::array<double, 7> output{};

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        abk::calc_stress_local(cd, local.rho_g, local.structure_factor, local.g_cart,
                               local.g_squared, golden.grid_radius, golden.grid_weights,
                               golden.local_radial, golden.local_energy, golden.volume,
                               golden.valence_charge, scratch.derivative_integrand,
                               scratch.radial_derivative, scratch.derivative, scratch.weights,
                               std::span<double>(output.data(), 6));
        abk::calc_vloc_derivative(local.g_squared, golden.grid_radius, golden.grid_weights,
                                  golden.local_radial, golden.volume, golden.valence_charge,
                                  scratch.derivative_integrand, scratch.radial_derivative,
                                  scratch.derivative);
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U)
        << "内核不分配内存（scratch/输出由调用方复用，禁 (ng,nmesh) 稠密表）";

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核不读旧内容）。
    LocalScratch fresh = make_scratch(golden.nmesh, local.ng, 0.0);
    LocalScratch dirty = make_scratch(golden.nmesh, local.ng, DIRTY_SCRATCH_VALUE);
    const std::array<double, 6> reference = call_local(cd, golden, local, fresh);
    const std::array<double, 6> reused = call_local(cd, golden, local, dirty);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(reference[component], reused[component])
            << "scratch 旧内容被读入 component=" << component;
    }
}

} // namespace
