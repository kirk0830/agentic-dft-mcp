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
#include "adm/scf/stress.h"

// 解析应力第三子卡：NLCC 芯密度项（report ⑦）+ type1/type0 径向核。
// 硬门：
//  1. type1/type0 对闭式锚点（4π/Ω 前缀、j₀/j₁ 符号、G=0 约定）与彼此间的 FD 关系；
//  2. 逐分量对 Python 独立前向 FD（tools/gen_stress_nlcc_golden.py，固定 G 集合只仿射变形）；
//  3. 通量符号由 golden 的 FD 与「翻转符号」解析值钉死（report ⑦ 的 +Σ 形式被数据否决）；
//  4. 退化算例在测试侧独立重建能量函数直接钉死组装（含 G=0 的对角项）；
//  5. 立方对称 / E_cc 输入口径 / 归约指纹 / 守卫 / 零热路径分配。

namespace {

using Complex = std::complex<double>;

//: 对 Python 解析基准（numpy 独立转写）的判据：同一公式、只差求和顺序的舍入。
constexpr double GOLDEN_ANALYTIC_TOL = 1e-12;
//: 对 Python 有限差分基准的判据：h = 1e-3 固定 G 集合，实测最大偏差 ~1.5e-8（见数据目录 README），
//: 取 1e-6 留一个量级余量。
constexpr double GOLDEN_CENTRAL_TOL = 1e-6;
//: 解析锚点（闭式径向变换 / G=0 约定）判据。
constexpr double ANCHOR_TOL = 1e-12;
//: 符号钉死的最小可观测差距：翻转通量符号后解析值偏离 FD 的量级应显著大于此（实测 ≥1.8e-2）。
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

// --- golden 数据（tools/gen_stress_nlcc_golden.py 生成；全局数组按块切给各 rank）------------
struct NlccGolden {
    std::string name;
    bool impose_cubic = false;
    std::size_t ng = 0;
    std::size_t nmesh = 0;
    double volume = 0.0;
    double central_step = 0.0;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> core_radial;
    std::vector<double> g_cart;            // (ng,3) 行主序
    std::vector<Complex> structure_factor; // (ng,)
    std::vector<Complex> vxc_g;            // (ng,)
    std::vector<double> core_transform;    // (ng,) type1
    std::vector<double> core_derivative;   // (ng,) type0
    double nlcc_energy = 0.0;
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

void load_vector(TokenStream& input, std::vector<double>& values) {
    const std::size_t count = input.next_size();
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
}

//: 径向网格三件套在文件里不带计数（长度由 nmesh 决定）。
void load_fixed_vector(TokenStream& input, std::vector<double>& values, std::size_t count) {
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
}

void load_complex_vector(TokenStream& input, std::vector<Complex>& values) {
    const std::size_t count = input.next_size(); // 复数的实/虚展开长度（= 2·ng）
    values.resize(count / 2);
    for (Complex& value : values) {
        value = input.next_complex();
    }
}

bool load_golden(const std::string& path, NlccGolden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    TokenStream input(tokens);
    while (!input.done()) {
        const std::string key = input.next();
        if (key == "version" || key == "cutoff") {
            input.next_size();
        } else if (key == "case") {
            golden.name = input.next();
        } else if (key == "reference") {
            input.next();
        } else if (key == "impose_cubic") {
            golden.impose_cubic = input.next_size() != 0;
        } else if (key == "ng") {
            golden.ng = input.next_size();
        } else if (key == "nmesh") {
            golden.nmesh = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "fd_step") {
            golden.central_step = input.next_double();
        } else if (key == "grid_radius") {
            load_fixed_vector(input, golden.grid_radius, golden.nmesh);
        } else if (key == "grid_weights") {
            load_fixed_vector(input, golden.grid_weights, golden.nmesh);
        } else if (key == "core_radial") {
            load_fixed_vector(input, golden.core_radial, golden.nmesh);
        } else if (key == "g_cart") {
            load_vector(input, golden.g_cart);
        } else if (key == "structure_factor") {
            load_complex_vector(input, golden.structure_factor);
        } else if (key == "vxc_g") {
            load_complex_vector(input, golden.vxc_g);
        } else if (key == "core_transform") {
            load_vector(input, golden.core_transform);
        } else if (key == "core_derivative") {
            load_vector(input, golden.core_derivative);
        } else if (key == "nlcc_energy") {
            golden.nlcc_energy = input.next_double();
        } else if (key == "analytic_nlcc") {
            input.next_size();
            for (double& value : golden.analytic) {
                value = input.next_double();
            }
        } else if (key == "analytic_nlcc_flipped") {
            input.next_size();
            for (double& value : golden.analytic_flipped) {
                value = input.next_double();
            }
        } else if (key == "fd_nlcc") {
            input.next_size();
            for (double& value : golden.central) {
                value = input.next_double();
            }
        } else if (key == "trace_fd_nlcc") {
            golden.trace_central = input.next_double();
        } else {
            return false;
        }
    }
    return golden.ng * 3 == golden.g_cart.size() && golden.ng == golden.structure_factor.size() &&
           golden.ng == golden.vxc_g.size() && golden.ng == golden.core_transform.size() &&
           golden.ng == golden.core_derivative.size() &&
           golden.nmesh == golden.grid_radius.size() &&
           golden.nmesh == golden.grid_weights.size() && golden.nmesh == golden.core_radial.size();
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress_nlcc/" + name + ".txt";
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

//: 本 rank 的 G 侧局部输入（G 行、|G|²、S(G)、v_xc(G)）；径向网格与 E_cc/Ω 是各 rank 复制的输入。
struct LocalG {
    std::size_t ng = 0;
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> structure_factor;
    std::vector<Complex> vxc_g;
};

LocalG slice_g(const NlccGolden& golden, const BlockSlice& slice) {
    LocalG local;
    local.ng = slice.size();
    local.g_cart.resize(local.ng * 3);
    local.g_squared.resize(local.ng);
    local.structure_factor.resize(local.ng);
    local.vxc_g.resize(local.ng);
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
        local.vxc_g[row] = golden.vxc_g[global];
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

void expect_arrays_close(std::span<const double> actual, std::span<const double> expected,
                         double tolerance, const std::string& label) {
    ASSERT_EQ(actual.size(), expected.size()) << label << "：长度不一致";
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double scale = std::max(1.0, std::abs(expected[index]));
        EXPECT_NEAR(actual[index], expected[index], tolerance * scale)
            << label << " index=" << index;
    }
}

//: scratch 集合（调用方预分配；热路径零分配）。
struct NlccScratch {
    std::vector<double> derivative_integrand; // nmesh
    std::vector<double> radial_derivative;    // ng
    std::vector<double> core_derivative;      // ng
    std::vector<double> weights;              // ng
};

NlccScratch make_scratch(std::size_t nmesh, std::size_t ng_local, double fill) {
    nmesh = std::max(nmesh, std::size_t{1});
    const std::size_t ng = std::max(ng_local, std::size_t{1});
    NlccScratch scratch;
    scratch.derivative_integrand.assign(nmesh, fill);
    scratch.radial_derivative.assign(ng, fill);
    scratch.core_derivative.assign(ng, fill);
    scratch.weights.assign(ng, fill);
    return scratch;
}

std::array<double, 6> call_nlcc(const adm::CommunicationDomain& cd, const NlccGolden& golden,
                                const LocalG& local, NlccScratch& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5; // 尾哨兵：内核只写 [0,6)
    const adm::StressStatus status = adm::calc_stress_nlcc(
        cd, local.vxc_g, local.structure_factor, local.g_cart, local.g_squared, golden.grid_radius,
        golden.grid_weights, golden.core_radial, golden.nlcc_energy, golden.volume,
        scratch.derivative_integrand, scratch.radial_derivative, scratch.core_derivative,
        scratch.weights, std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

// --- 硬门 1：type1/type0 径向核的闭式锚点 -----------------------------------------------------
TEST(CoreKernelAnchorTest, TransformMatchesClosedForm) {
    // ρ_c(G) = (4π/Ω)Σ_k r_k²ρ_c(r_k)rab_k j₀(|G|r_k)；G = 0 是**有限**分量（j₀(0) = 1）。
    const double volume = 6.0;
    const std::array<double, 3> radius{0.5, 1.0, 2.0};
    const std::array<double, 3> weights{0.3, 0.7, 1.2};
    std::array<double, 3> core_radial{};
    for (std::size_t index = 0; index < radius.size(); ++index) {
        core_radial[index] = std::exp(-radius[index] * radius[index]) * 0.4;
    }
    const std::array<double, 4> g_squared{0.0, 0.25, 1.0, 4.0};
    std::array<double, 4> transform{};
    std::array<double, 4> transform_scratch{};
    std::array<double, 3> integrand{};
    adm::calc_rho_core_transform(g_squared, radius, weights, core_radial, volume, integrand,
                                 transform_scratch, transform);
    for (std::size_t index = 0; index < g_squared.size(); ++index) {
        const double g_norm = std::sqrt(g_squared[index]);
        double expected = 0.0;
        for (std::size_t grid = 0; grid < radius.size(); ++grid) {
            expected += radius[grid] * radius[grid] * core_radial[grid] * weights[grid] *
                        j_zero(g_norm * radius[grid]);
        }
        expected *= COULOMB_FACTOR / volume;
        EXPECT_NEAR(transform[index], expected, ANCHOR_TOL * std::max(1.0, std::abs(expected)))
            << "type1 锚点 |G|²=" << g_squared[index];
    }
    EXPECT_GT(transform[0], 0.0) << "type1 在 G=0 不得置零（芯电荷有限分量）";
}

TEST(CoreKernelAnchorTest, DerivativeMatchesClosedFormAndFiniteDifference) {
    // dρ_c/dG = −(4π/Ω)Σ_k r_k³ρ_c(r_k)rab_k j₁(|G|r_k)，G = 0 显式 0。
    // 另做 type1 的中心差分：d/dG[type1] 必须等于 type0（两条独立代码路径互相钉死）。
    const double volume = 6.0;
    const std::array<double, 3> radius{0.5, 1.0, 2.0};
    const std::array<double, 3> weights{0.3, 0.7, 1.2};
    std::array<double, 3> core_radial{};
    for (std::size_t index = 0; index < radius.size(); ++index) {
        core_radial[index] = std::exp(-radius[index] * radius[index]) * 0.4;
    }
    const std::array<double, 4> g_squared{0.0, 0.25, 1.0, 4.0};
    std::array<double, 4> derivative{};
    std::array<double, 4> radial_scratch{};
    std::array<double, 3> integrand{};
    adm::calc_rho_core_derivative(g_squared, radius, weights, core_radial, volume, integrand,
                                  radial_scratch, derivative);
    EXPECT_DOUBLE_EQ(derivative[0], 0.0) << "type0 在 G=0 必须为 0";
    for (std::size_t index = 1; index < g_squared.size(); ++index) {
        const double g_norm = std::sqrt(g_squared[index]);
        double expected = 0.0;
        for (std::size_t grid = 0; grid < radius.size(); ++grid) {
            const double radius_cubed = radius[grid] * radius[grid] * radius[grid];
            expected +=
                radius_cubed * core_radial[grid] * weights[grid] * j_one(g_norm * radius[grid]);
        }
        expected *= -COULOMB_FACTOR / volume;
        EXPECT_NEAR(derivative[index], expected, ANCHOR_TOL * std::max(1.0, std::abs(expected)))
            << "type0 锚点 |G|²=" << g_squared[index];
    }

    constexpr double STEP = 1e-4;
    for (std::size_t index = 1; index < g_squared.size(); ++index) {
        const double g_norm = std::sqrt(g_squared[index]);
        const std::array<double, 2> plus_squared{(g_norm + STEP) * (g_norm + STEP)};
        const std::array<double, 2> minus_squared{(g_norm - STEP) * (g_norm - STEP)};
        std::array<double, 2> plus{};
        std::array<double, 2> minus{};
        std::array<double, 2> scratch{};
        std::array<double, 3> plus_integrand{};
        std::array<double, 3> minus_integrand{};
        adm::calc_rho_core_transform(plus_squared, radius, weights, core_radial, volume,
                                     plus_integrand, scratch, plus);
        adm::calc_rho_core_transform(minus_squared, radius, weights, core_radial, volume,
                                     minus_integrand, scratch, minus);
        const double expected = (plus[0] - minus[0]) / (2.0 * STEP);
        EXPECT_NEAR(derivative[index], expected, 1e-6 * std::max(1.0, std::abs(expected)))
            << "type0 vs type1 中心差分 |G|=" << g_norm;
    }
}

TEST(CoreKernelAnchorTest, ZeroVectorCarriesDiagonalOnly) {
    // G 集只有 {0}：通量必须精确为 0（权重遮蔽，避免 1/|G| = 0/0 得 NaN），只剩下 −δ·E_cc/Ω。
    const adm::CommunicationDomain cd;
    const std::array<double, 2> radius{1.0, 2.0};
    const std::array<double, 2> weights{0.5, 1.0};
    const std::array<double, 2> core_radial{-0.3, -0.1};
    const std::array<double, 3> g_cart{0.0, 0.0, 0.0};
    const std::array<double, 1> g_squared{0.0};
    const std::array<Complex, 1> vxc_g{Complex(2.0, 0.5)};
    const std::array<Complex, 1> structure_factor{Complex(0.7, -0.4)};
    std::array<double, 2> derivative_integrand{};
    std::array<double, 1> radial_derivative{};
    std::array<double, 1> core_derivative{};
    std::array<double, 1> flux_weights{};
    std::array<double, 6> stress{};
    ASSERT_EQ(adm::calc_stress_nlcc(cd, vxc_g, structure_factor, g_cart, g_squared, radius, weights,
                                    core_radial, -6.0, 4.0, derivative_integrand, radial_derivative,
                                    core_derivative, flux_weights,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::OK);
    for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(stress[component], 1.5, ANCHOR_TOL) << "G=0：−E_cc/Ω = 6/4";
    }
    for (std::size_t component = 3; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(stress[component], 0.0) << "G=0 不得产生通量";
    }
    EXPECT_DOUBLE_EQ(flux_weights[0], 0.0) << "G=0 的 1/|G| 权重必须显式遮蔽";
}

// --- 硬门 2：E_cc 是输入（含 G=0），与 type1 的 4π/Ω 前缀同口径 -------------------------------
TEST(CoreEnergyConventionTest, TransformReproducesEnergyInput) {
    // 恒等式 E_cc = Ω·Σ_G Re[V_xc*(G)·S(G)]·ρ_c(G)（由 ρ_c(G) = (4π/Ω)∫r²ρ_c j₀ 推出）。
    // 该检验同时钉死 UPF ρ_c 的**体密度**口径（不乘 4πr²）与 4π/Ω 前缀。
    const adm::CommunicationDomain cd;
    NlccGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    NlccScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    adm::calc_rho_core_transform(local.g_squared, golden.grid_radius, golden.grid_weights,
                                 golden.core_radial, golden.volume, scratch.derivative_integrand,
                                 scratch.weights, scratch.core_derivative);
    expect_arrays_close(
        scratch.core_derivative,
        std::span<const double>(golden.core_transform).subspan(slice.start, local.ng),
        GOLDEN_ANALYTIC_TOL, "type1 golden");

    double local_sum = 0.0;
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        local_sum += std::real(std::conj(local.vxc_g[ig]) * local.structure_factor[ig]) *
                     scratch.core_derivative[ig];
    }
    double global_sum = 0.0;
    adm::allreduce(cd, &local_sum, &global_sum, 1);
    const double reconstructed = golden.volume * global_sum;
    EXPECT_NEAR(reconstructed, golden.nlcc_energy,
                GOLDEN_ANALYTIC_TOL * std::abs(golden.nlcc_energy))
        << "type1 与 E_cc 的 4π/Ω 口径不一致（UPF ρ_c 是否为体密度？）";
}

// --- 硬门 3：逐分量对 Python FD + numpy 解析基准 ---------------------------------------------
class NlccGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(NlccGoldenTest, MatchesAnalyticAndFiniteDifference) {
    const adm::CommunicationDomain cd;
    NlccGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;

    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    NlccScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    const std::array<double, 6> stress = call_nlcc(cd, golden, local, scratch);

    for (const double value : stress) {
        EXPECT_TRUE(std::isfinite(value)) << "G=0 未遮蔽 / 径向核发散会得到非有限值";
    }
    expect_close(stress, golden.analytic, GOLDEN_ANALYTIC_TOL, name + "/analytic");
    expect_close(stress, golden.central, GOLDEN_CENTRAL_TOL, name + "/fd");

    // 体变迹交叉：Tr σ^cc 与独立体变 FD。
    const double trace = stress[0] + stress[1] + stress[2];
    EXPECT_NEAR(trace, golden.trace_central, GOLDEN_CENTRAL_TOL) << name << "：Tr σ^cc vs 体变 FD";

    // 径向核本身也逐点对 numpy 基准（分开测，定位失配到 type0/type1）。
    adm::calc_rho_core_transform(local.g_squared, golden.grid_radius, golden.grid_weights,
                                 golden.core_radial, golden.volume, scratch.derivative_integrand,
                                 scratch.weights, scratch.core_derivative);
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        const double expected = golden.core_transform[slice.start + ig];
        EXPECT_NEAR(scratch.core_derivative[ig], expected,
                    GOLDEN_ANALYTIC_TOL * std::max(1.0, std::abs(expected)))
            << name << " type1 index=" << ig;
    }
    adm::calc_rho_core_derivative(local.g_squared, golden.grid_radius, golden.grid_weights,
                                  golden.core_radial, golden.volume, scratch.derivative_integrand,
                                  scratch.radial_derivative, scratch.core_derivative);
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        const double expected = golden.core_derivative[slice.start + ig];
        EXPECT_NEAR(scratch.core_derivative[ig], expected,
                    GOLDEN_ANALYTIC_TOL * std::max(1.0, std::abs(expected)))
            << name << " type0 index=" << ig;
    }
}

INSTANTIATE_TEST_SUITE_P(Golden, NlccGoldenTest,
                         ::testing::Values("si_cubic_symmetric", "si_triclinic_general",
                                           "si_large_cell_isotropic"));

// --- 硬门 4：通量符号钉死（report ⑦ 的 +Σ 形式）---------------------------------------------
TEST(NlccSignPinningTest, FlippedFluxSignDisagreesWithFiniteDifference) {
    // golden 的 analytic_nlcc 用推导符号（通量 −Σ）；analytic_nlcc_flipped 把通量取反
    // （= report 的 +Σ 形式）。FD 与前者差 ~1e-8、与后者差 ≥1.8e-2——不照抄外部公式的钉死证据。
    for (const char* name :
         {"si_cubic_symmetric", "si_triclinic_general", "si_large_cell_isotropic"}) {
        NlccGolden golden;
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
            << name << "：翻转通量符号后仍贴近 FD，符号未被钉死";
        EXPECT_LT(correct_difference, GOLDEN_CENTRAL_TOL)
            << name << "：推导符号与 FD 不符（通量符号可能取反了）";
        EXPECT_GT(flipped_difference, 1.0e4 * correct_difference) << name << "：钉死余量不足";
    }
}

// --- 硬门 5：退化算例的独立 FD 直接钉死 calc_stress_nlcc 的组装（含 G=0 对角项）----------------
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

TEST(NlccDegenerateFiniteDifferenceTest, AssemblyMatchesIndependentEnergyDerivative) {
    // 小径向网格 + 含 G=0 的小 G 集：能量函数完全在测试侧用 j₀ 闭式重建（不调被测径向核）：
    //   E_cc(ε) = (4π/det(1+ε))·Σ_G Re[V*S]·Σ_k r_k²ρ_c(r_k)rab_k·j₀(|G(ε)|r_k)
    // G=0 只进对角（|G|=0 无通量），其 R(0) 有限——1/|G| 若未遮蔽会立刻 NaN。
    const adm::CommunicationDomain cd;
    const std::array<double, 4> radius{0.6, 1.4, 2.7, 4.5};
    const std::array<double, 4> weights{0.4, 0.9, 1.8, 3.2};
    const double volume = 3.0;
    std::array<double, 4> core_radial{};
    for (std::size_t index = 0; index < radius.size(); ++index) {
        core_radial[index] = 0.35 * std::exp(-0.8 * radius[index] * radius[index]) + 0.02;
    }

    constexpr std::size_t NG = 5;
    const std::array<double, NG * 3> g_cart{0.0, 0.0, 0.0,  0.7, 0.2, -0.1, -0.5, 1.0,
                                            0.4, 0.3, -0.6, 1.2, 1.1, 0.5,  -0.8};
    const std::array<Complex, NG> vxc_g{Complex(0.9, 0.4), Complex(-0.3, 0.7), Complex(0.2, -0.5),
                                        Complex(-0.6, -0.1), Complex(0.5, 0.2)};
    const std::array<Complex, NG> structure_factor{Complex(1.0, 0.0), Complex(0.6, 0.5),
                                                   Complex(-0.4, 0.8), Complex(0.3, -0.9),
                                                   Complex(0.9, 0.1)};

    std::array<double, NG> g_squared{};
    for (std::size_t ig = 0; ig < NG; ++ig) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            g_squared[ig] += g_cart[ig * 3 + coordinate] * g_cart[ig * 3 + coordinate];
        }
    }

    const auto energy_at = [&](const std::array<double, 9>& factor) {
        const std::array<double, 9> inverse = invert_matrix(factor);
        double total = 0.0;
        for (std::size_t ig = 0; ig < NG; ++ig) {
            std::array<double, 3> g_strained{};
            for (std::size_t row = 0; row < 3; ++row) {
                for (std::size_t column = 0; column < 3; ++column) {
                    g_strained[row] += inverse[row * 3 + column] * g_cart[ig * 3 + column];
                }
            }
            const double squared = g_strained[0] * g_strained[0] + g_strained[1] * g_strained[1] +
                                   g_strained[2] * g_strained[2];
            const double g_norm = std::sqrt(squared);
            double radial = 0.0;
            for (std::size_t index = 0; index < radius.size(); ++index) {
                radial += radius[index] * radius[index] * core_radial[index] * weights[index] *
                          j_zero(g_norm * radius[index]);
            }
            total += std::real(std::conj(vxc_g[ig]) * structure_factor[ig]) * radial;
        }
        return COULOMB_FACTOR * total / matrix_determinant(factor);
    };

    std::array<double, 9> identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double nlcc_energy = energy_at(identity);

    // 本 rank 的局部 G 切片（与 golden 测试同一套块划分，保证 P 任意）。
    const BlockSlice slice = block_slice(NG, cd.rank(), cd.size());
    const std::size_t local_ng = slice.size();
    std::vector<double> local_g_cart(g_cart.begin() + static_cast<std::ptrdiff_t>(slice.start * 3),
                                     g_cart.begin() + static_cast<std::ptrdiff_t>(slice.stop * 3));
    std::vector<double> local_g_squared(
        g_squared.begin() + static_cast<std::ptrdiff_t>(slice.start),
        g_squared.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    std::vector<Complex> local_vxc(vxc_g.begin() + static_cast<std::ptrdiff_t>(slice.start),
                                   vxc_g.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    std::vector<Complex> local_factor(
        structure_factor.begin() + static_cast<std::ptrdiff_t>(slice.start),
        structure_factor.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    NlccScratch scratch = make_scratch(radius.size(), local_ng, 0.0);

    std::array<double, 6> stress{};
    ASSERT_EQ(adm::calc_stress_nlcc(cd, local_vxc, local_factor, local_g_cart, local_g_squared,
                                    radius, weights, core_radial, nlcc_energy, volume,
                                    scratch.derivative_integrand, scratch.radial_derivative,
                                    scratch.core_derivative, scratch.weights,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::OK);

    constexpr double CENTRAL_STEP = 1e-4;
    constexpr std::array<std::array<std::size_t, 2>, 6> COMPONENT_PAIRS{
        {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}}};
    std::array<double, 6> finite_difference{};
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
        finite_difference[component] =
            (energy_at(plus) - energy_at(minus)) / (2.0 * CENTRAL_STEP * volume);
        EXPECT_NEAR(stress[component], finite_difference[component],
                    GOLDEN_CENTRAL_TOL * std::max(1.0, std::abs(finite_difference[component])))
            << "退化 FD 分量 " << component;
    }

    // 同一算例的「翻转通量」对照：σ_flipped = 2·diag − σ（diag = −δ·E_cc/Ω）。
    std::array<double, 6> flipped{};
    for (std::size_t component = 0; component < 6; ++component) {
        flipped[component] = -stress[component];
    }
    for (std::size_t component = 0; component < 3; ++component) {
        flipped[component] += -2.0 * nlcc_energy / volume;
    }
    double separation = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        separation =
            std::max(separation, std::abs(flipped[component] - finite_difference[component]));
    }
    EXPECT_GT(separation, 1e-6) << "翻转通量后仍贴近独立 FD：内核符号未被本算例钉死";
}

// --- 硬门 6：立方对称 / 单原子大胞的非对角零 ------------------------------------------------
TEST(NlccCubicSymmetryTest, DiagonalEqualAndOffDiagonalZero) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"si_cubic_symmetric", "si_large_cell_isotropic"}) {
        NlccGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        ASSERT_TRUE(golden.impose_cubic);
        const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
        const LocalG local = slice_g(golden, slice);
        NlccScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
        const std::array<double, 6> stress = call_nlcc(cd, golden, local, scratch);
        EXPECT_NEAR(stress[0], stress[1], ANCHOR_TOL) << name << "：σ_xx = σ_yy";
        EXPECT_NEAR(stress[0], stress[2], ANCHOR_TOL) << name << "：σ_xx = σ_zz";
        EXPECT_NEAR(stress[3], 0.0, ANCHOR_TOL) << name << "：立方对称 σ_yz = 0";
        EXPECT_NEAR(stress[4], 0.0, ANCHOR_TOL) << name << "：立方对称 σ_xz = 0";
        EXPECT_NEAR(stress[5], 0.0, ANCHOR_TOL) << name << "：立方对称 σ_xy = 0";
    }
}

// --- 硬门 7：归约抗变异（缺 allreduce：P=2 只看本地部分和，P=1 看 0）--------------------------
TEST(NlccReductionTest, GlobalReductionIsObservable) {
    const adm::CommunicationDomain cd;
    NlccGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    NlccScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    const std::array<double, 6> global = call_nlcc(cd, golden, local, scratch);

    // 本地部分和（只用本 rank 的 G 行 + 本地径向核，无 allreduce）——缺归约时这就是返回的东西。
    std::array<double, 6> local_only{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (local.ng > 0) {
        adm::calc_rho_core_derivative(local.g_squared, golden.grid_radius, golden.grid_weights,
                                      golden.core_radial, golden.volume,
                                      scratch.derivative_integrand, scratch.radial_derivative,
                                      scratch.core_derivative);
        for (std::size_t ig = 0; ig < local.ng; ++ig) {
            if (!(local.g_squared[ig] > 0.0)) {
                scratch.weights[ig] = 0.0;
                continue;
            }
            const double overlap =
                std::real(std::conj(local.vxc_g[ig]) * local.structure_factor[ig]);
            scratch.weights[ig] =
                -overlap * scratch.core_derivative[ig] / std::sqrt(local.g_squared[ig]);
        }
        adm::calc_strain_coupling_6(std::span<const double>(scratch.weights.data(), local.ng),
                                    local.g_cart,
                                    std::span<double>(local_only.data(), local_only.size()));
        for (std::size_t component = 0; component < 3; ++component) {
            local_only[component] += -golden.nlcc_energy / golden.volume;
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

// --- 硬门 8：空输入 / 形状守卫 / 非法值（ADR-0027 禁则 5）------------------------------------
TEST(NlccGuardTest, EmptyAndBadInputs) {
    const adm::CommunicationDomain cd;
    std::array<double, 6> stress{};
    const std::array<double, 2> radius{1.0, 2.0};
    const std::array<double, 2> weights{0.5, 1.0};
    const std::array<double, 2> core_radial{-0.3, -0.1};
    std::array<double, 2> derivative_integrand{};
    std::array<double, 2> ng_scratch{};

    // 空 G 集（nmesh > 0）是合法退化：只剩 −δ·E_cc/Ω。
    ASSERT_EQ(adm::calc_stress_nlcc(cd, std::span<const Complex>{}, std::span<const Complex>{},
                                    std::span<const double>{}, std::span<const double>{}, radius,
                                    weights, core_radial, -6.0, 4.0, derivative_integrand,
                                    ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::OK);
    for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(stress[component], 1.5, ANCHOR_TOL) << "空 G：−E_cc/Ω = 6/4";
    }
    for (std::size_t component = 3; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(stress[component], 0.0);
    }

    // nmesh = 0 也是合法退化（径向网格空 ⇒ type0 全 0 ⇒ 只有对角项）。
    ASSERT_EQ(adm::calc_stress_nlcc(cd, std::span<const Complex>{}, std::span<const Complex>{},
                                    std::span<const double>{}, std::span<const double>{},
                                    std::span<const double>{}, std::span<const double>{},
                                    std::span<const double>{}, -6.0, 4.0, std::span<double>{},
                                    std::span<double>{}, std::span<double>{}, std::span<double>{},
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::OK);
    EXPECT_NEAR(stress[0], 1.5, ANCHOR_TOL);

    const std::array<double, 4> bad_g{1.0, 0.0, 0.0, 0.0}; // 不是 3 的整数倍
    EXPECT_EQ(adm::calc_stress_nlcc(cd, std::span<const Complex>{}, std::span<const Complex>{},
                                    bad_g, std::span<const double>{}, radius, weights, core_radial,
                                    0.0, 4.0, derivative_integrand, ng_scratch, ng_scratch,
                                    ng_scratch, std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);

    const std::array<double, 3> one_g{1.0, 0.0, 0.0};
    const std::array<double, 1> one_squared{1.0};
    const std::array<Complex, 1> one_complex{Complex(1.0, 0.0)};
    // stress_6 不是 6。
    std::array<double, 5> short_stress{};
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    weights, core_radial, 0.0, 4.0, derivative_integrand,
                                    ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(short_stress.data(), short_stress.size())),
              adm::StressStatus::BAD_SHAPE);
    // |G|² 与 g_cart 不同长。
    const std::array<double, 2> two_squared{1.0, 2.0};
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, two_squared, radius,
                                    weights, core_radial, 0.0, 4.0, derivative_integrand,
                                    ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);
    // scratch 不足 ng。
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    weights, core_radial, 0.0, 4.0, derivative_integrand,
                                    std::span<double>{}, std::span<double>{}, std::span<double>{},
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);
    // scratch 不足 nmesh。
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    weights, core_radial, 0.0, 4.0, std::span<double>{}, ng_scratch,
                                    ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);
    // 径向网格与权重不同长。
    const std::array<double, 3> three_weights{0.5, 1.0, 1.5};
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    three_weights, core_radial, 0.0, 4.0, derivative_integrand,
                                    ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);
    // 体积非正 / 能量非有限。
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    weights, core_radial, 0.0, -1.0, derivative_integrand,
                                    ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    weights, core_radial, std::numeric_limits<double>::infinity(),
                                    4.0, derivative_integrand, ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_nlcc(cd, one_complex, one_complex, one_g, one_squared, radius,
                                    weights, core_radial, std::numeric_limits<double>::quiet_NaN(),
                                    4.0, derivative_integrand, ng_scratch, ng_scratch, ng_scratch,
                                    std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_VALUE);
}

// --- 硬门 9：零热路径分配 + scratch 复用逐位 --------------------------------------------------
TEST(NlccMemoryTest, ZeroAllocationAndScratchReuse) {
    const adm::CommunicationDomain cd;
    NlccGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalG local = slice_g(golden, slice);
    NlccScratch scratch = make_scratch(golden.nmesh, local.ng, 0.0);
    std::array<double, 7> output{};

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        adm::calc_stress_nlcc(
            cd, local.vxc_g, local.structure_factor, local.g_cart, local.g_squared,
            golden.grid_radius, golden.grid_weights, golden.core_radial, golden.nlcc_energy,
            golden.volume, scratch.derivative_integrand, scratch.radial_derivative,
            scratch.core_derivative, scratch.weights, std::span<double>(output.data(), 6));
        adm::calc_rho_core_transform(local.g_squared, golden.grid_radius, golden.grid_weights,
                                     golden.core_radial, golden.volume,
                                     scratch.derivative_integrand, scratch.radial_derivative,
                                     scratch.core_derivative);
        adm::calc_rho_core_derivative(local.g_squared, golden.grid_radius, golden.grid_weights,
                                      golden.core_radial, golden.volume,
                                      scratch.derivative_integrand, scratch.radial_derivative,
                                      scratch.core_derivative);
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U)
        << "内核不分配内存（scratch/输出由调用方复用，禁 (ng,nmesh) 稠密表、禁 ng×ng）";

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核不读旧内容）。
    NlccScratch fresh = make_scratch(golden.nmesh, local.ng, 0.0);
    NlccScratch dirty = make_scratch(golden.nmesh, local.ng, DIRTY_SCRATCH_VALUE);
    const std::array<double, 6> reference = call_nlcc(cd, golden, local, fresh);
    const std::array<double, 6> reused = call_nlcc(cd, golden, local, dirty);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(reference[component], reused[component])
            << "scratch 旧内容被读入 component=" << component;
    }
}

} // namespace
