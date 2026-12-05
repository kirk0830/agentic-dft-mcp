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

#include "abk/parallel/comm_ops.h"
#include "abk/parallel/communication_domain.h"
#include "abk/scf/stress.h"

// 解析应力第四子卡：Ewald 离子-离子项（report ⑥：倒空间 + 实空间 pair + G=0 背景）。
// 硬门：
//  1. 逐分量对 Python 独立前向 FD（tools/gen_stress_ewald_golden.py，固定 G 集合/pair 列表
//     只仿射变形 G(ε)/d(ε)/Ω(ε)）与 numpy 解析值双重对照；
//  2. 四个分量（E_rec / Σ_R/2 / Σ_{G=0} / Σ_self）从输入 span 独立重建，钉死输入标量的口径；
//  3. rec/real 通量符号 + 背景项 Ω 幂由 golden 的 FD 与「翻转符号 / 错 Ω 幂」解析值钉死；
//  4. 退化算例（单原子 Q=Z、两点电荷 Q=0）在测试侧独立重建 Ewald 能量函数做前向 FD，
//     直接钉死组装（含背景项的 π/2 系数与 Ω² 幂）；
//  5. 立方对称 / 迹等式 / 归约域分层 / G=0 掩码 / 守卫 / 零热路径分配。

namespace {

using Complex = std::complex<double>;

//: 对 Python 解析基准（numpy 独立转写）的判据：同一公式、只差求和顺序的舍入。
constexpr double GOLDEN_ANALYTIC_TOL = 1e-12;
//: 对 Python 有限差分基准的判据：h = 1e-4 固定 G 集合/pair 列表，实测最大偏差 ~1e-9
//: （见数据目录 README），取 1e-6 留三个量级余量。
constexpr double GOLDEN_CENTRAL_TOL = 1e-6;
//: 解析锚点（能量口径 / G=0 / 立方对称）判据。
constexpr double ANCHOR_TOL = 1e-12;
//: 符号钉死「该项存在」的门限：翻转后解析值与正确值的差超过此值才要求 FD 判据。
constexpr double PINNING_TERM_FLOOR = 1e-3;
//: 背景项错 Ω 幂（Ω² → Ω¹）的最小可观测差距（Q ≠ 0 的退化算例实测 ≥1e-2 量级）。
constexpr double BACKGROUND_PINNING_MIN_GAP = 1e-2;
//: 退化算例里「通量整体翻符号」相对独立 FD 的最小偏离（实测 8.97e-2 / 5.18e-2）。
constexpr double DEGENERATE_SIGN_MIN_GAP = 1e-2;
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

// --- golden 数据（tools/gen_stress_ewald_golden.py 生成；全局数组按块切给各 rank）------------
struct EwaldGolden {
    std::string name;
    bool impose_cubic = false;
    std::size_t ng = 0;
    std::size_t npairs = 0;
    double volume = 0.0;
    double central_step = 0.0;
    double alpha = 0.0;
    double total_charge = 0.0;
    double charge_squares = 0.0;
    double reciprocal_energy = 0.0;
    double real_energy = 0.0;
    double background_energy = 0.0;
    double self_energy = 0.0;
    double ewald_energy = 0.0;
    std::vector<double> g_cart;                   // (ng,3) 行主序
    std::vector<double> g_squared;                // (ng,)
    std::vector<Complex> charge_structure_factor; // (ng,)
    std::vector<double> pair_vectors;             // (npairs,3) 行主序
    std::vector<double> pair_distances;           // (npairs,)
    std::vector<double> pair_charge_products;     // (npairs,)
    std::array<double, 6> analytic{};
    std::array<double, 6> rec_flipped{};
    std::array<double, 6> real_flipped{};
    std::array<double, 6> flux_flipped{};
    std::array<double, 6> background_wrong{};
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

void load_complex_vector(TokenStream& input, std::vector<Complex>& values) {
    const std::size_t count = input.next_size(); // 复数的实/虚展开长度（= 2·ng）
    values.resize(count / 2);
    for (Complex& value : values) {
        value = input.next_complex();
    }
}

void load_voigt(TokenStream& input, std::array<double, 6>& values) {
    input.next_size();
    for (double& value : values) {
        value = input.next_double();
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
        } else if (key == "impose_cubic") {
            golden.impose_cubic = input.next_size() != 0;
        } else if (key == "ng") {
            golden.ng = input.next_size();
        } else if (key == "npairs") {
            golden.npairs = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            input.next_double();
        } else if (key == "alpha") {
            golden.alpha = input.next_double();
        } else if (key == "fd_step") {
            golden.central_step = input.next_double();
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
        } else if (key == "analytic_ewald") {
            load_voigt(input, golden.analytic);
        } else if (key == "analytic_ewald_rec_flipped") {
            load_voigt(input, golden.rec_flipped);
        } else if (key == "analytic_ewald_real_flipped") {
            load_voigt(input, golden.real_flipped);
        } else if (key == "analytic_ewald_flux_flipped") {
            load_voigt(input, golden.flux_flipped);
        } else if (key == "analytic_ewald_background_power_wrong") {
            load_voigt(input, golden.background_wrong);
        } else if (key == "fd_ewald") {
            load_voigt(input, golden.central);
        } else if (key == "trace_fd_ewald") {
            golden.trace_central = input.next_double();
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
    return std::string(ABK_TEST_DATA_DIR) + "/stress_ewald/" + name + ".txt";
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

//: 本 rank 的 Ewald 输入切片：G 球按 rank 切行，pair 列表也按 rank 切（**不复制**，防 P 倍）。
struct LocalEwald {
    std::size_t ng = 0;
    std::size_t npairs = 0;
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> charge_structure_factor;
    std::vector<double> pair_vectors;
    std::vector<double> pair_distances;
    std::vector<double> pair_charge_products;
};

LocalEwald slice_ewald(const EwaldGolden& golden, const BlockSlice& g_slice,
                       const BlockSlice& pair_slice) {
    LocalEwald local;
    local.ng = g_slice.size();
    local.npairs = pair_slice.size();
    local.g_cart.assign(golden.g_cart.begin() + static_cast<std::ptrdiff_t>(g_slice.start * 3),
                        golden.g_cart.begin() + static_cast<std::ptrdiff_t>(g_slice.stop * 3));
    local.g_squared.assign(golden.g_squared.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
                           golden.g_squared.begin() + static_cast<std::ptrdiff_t>(g_slice.stop));
    local.charge_structure_factor.assign(
        golden.charge_structure_factor.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
        golden.charge_structure_factor.begin() + static_cast<std::ptrdiff_t>(g_slice.stop));
    local.pair_vectors.assign(
        golden.pair_vectors.begin() + static_cast<std::ptrdiff_t>(pair_slice.start * 3),
        golden.pair_vectors.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop * 3));
    local.pair_distances.assign(
        golden.pair_distances.begin() + static_cast<std::ptrdiff_t>(pair_slice.start),
        golden.pair_distances.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop));
    local.pair_charge_products.assign(
        golden.pair_charge_products.begin() + static_cast<std::ptrdiff_t>(pair_slice.start),
        golden.pair_charge_products.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop));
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

//: weights_scratch 长 ≥ max(ng, npairs)；热路径零分配。
std::vector<double> make_scratch(std::size_t ng, std::size_t npairs, double fill) {
    const std::size_t needed = std::max({ng, npairs, std::size_t{1}});
    return std::vector<double>(needed, fill);
}

std::array<double, 6> call_ewald(const abk::CommunicationDomain& cd, const EwaldGolden& golden,
                                 const LocalEwald& local, std::vector<double>& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5; // 尾哨兵：内核只写 [0,6)
    const abk::StressStatus status = abk::calc_stress_ewald(
        cd, local.charge_structure_factor, local.g_cart, local.g_squared, golden.alpha,
        golden.reciprocal_energy, golden.total_charge, golden.volume, local.pair_vectors,
        local.pair_distances, local.pair_charge_products, scratch,
        std::span<double>(output.data(), 6));
    EXPECT_EQ(status, abk::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

// --- 硬门 1/2：逐分量对 numpy 解析 + Python FD，且四个能量分量口径可重建 ----------------------
class EwaldGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(EwaldGoldenTest, MatchesAnalyticAndFiniteDifference) {
    const abk::CommunicationDomain cd;
    EwaldGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;

    const BlockSlice g_slice = block_slice(golden.ng, cd.rank(), cd.size());
    const BlockSlice pair_slice = block_slice(golden.npairs, cd.rank(), cd.size());
    const LocalEwald local = slice_ewald(golden, g_slice, pair_slice);
    std::vector<double> scratch = make_scratch(local.ng, local.npairs, 0.0);
    const std::array<double, 6> stress = call_ewald(cd, golden, local, scratch);

    for (const double value : stress) {
        EXPECT_TRUE(std::isfinite(value)) << "G=0 未遮蔽 / pair 距离退化会得到非有限值";
    }
    expect_close(stress, golden.analytic, GOLDEN_ANALYTIC_TOL, name + "/analytic");
    expect_close(stress, golden.central, GOLDEN_CENTRAL_TOL, name + "/fd");

    // 体变迹交叉：Tr σ^ewald 与独立体变 FD。
    const double trace = stress[0] + stress[1] + stress[2];
    EXPECT_NEAR(trace, golden.trace_central, GOLDEN_CENTRAL_TOL)
        << name << "：Tr σ^ewald vs 体变 FD";

    // 输入标量口径：四个能量分量都从本 rank 的 span 独立重建（G/pair 部分和 + allreduce）。
    double local_reciprocal = 0.0;
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        const double squared = local.g_squared[ig];
        if (!(squared > 0.0)) {
            continue;
        }
        local_reciprocal += std::norm(local.charge_structure_factor[ig]) *
                            std::exp(-0.25 * squared / golden.alpha) / squared;
    }
    double global_reciprocal = 0.0;
    abk::allreduce(cd, &local_reciprocal, &global_reciprocal, 1);
    const double reciprocal_energy = 2.0 * std::numbers::pi / golden.volume * global_reciprocal;
    EXPECT_NEAR(reciprocal_energy, golden.reciprocal_energy,
                ANCHOR_TOL * std::max(1.0, std::abs(golden.reciprocal_energy)))
        << name << "：E_rec 输入口径（(2π/Ω)Σ|S_Z|²e^{−G²/4α}/G²，跳 G=0）";

    double local_real = 0.0;
    for (std::size_t pair_index = 0; pair_index < local.npairs; ++pair_index) {
        const double distance = local.pair_distances[pair_index];
        local_real += local.pair_charge_products[pair_index] *
                      std::erfc(std::sqrt(golden.alpha) * distance) / distance;
    }
    double global_real = 0.0;
    abk::allreduce(cd, &local_real, &global_real, 1);
    const double real_energy = 0.5 * global_real;
    EXPECT_NEAR(real_energy, golden.real_energy,
                ANCHOR_TOL * std::max(1.0, std::abs(golden.real_energy)))
        << name << "：Σ_R/2 口径（½Σ'Z_aZ_b erfc(√α r)/r）";

    const double background_energy = -0.5 * COULOMB_FACTOR / golden.volume * golden.total_charge *
                                     golden.total_charge / (4.0 * golden.alpha);
    EXPECT_NEAR(background_energy, golden.background_energy,
                ANCHOR_TOL * std::max(1.0, std::abs(golden.background_energy)))
        << name << "：Σ_{G=0} 背景口径（−½(4π/Ω)Q²/(4α)）";

    const double self_energy = -std::sqrt(golden.alpha / std::numbers::pi) * golden.charge_squares;
    EXPECT_NEAR(self_energy, golden.self_energy,
                ANCHOR_TOL * std::max(1.0, std::abs(golden.self_energy)))
        << name << "：Σ_self 口径（−√(α/π)ΣZ_a²）";

    // 四项相加必须回到 Python `abk.scf.ewald.calc_ewald_energy` 的总能量（生成器已交叉校验）。
    const double total = reciprocal_energy + real_energy + background_energy + self_energy;
    EXPECT_NEAR(total, golden.ewald_energy,
                ANCHOR_TOL * std::max(1.0, std::abs(golden.ewald_energy)))
        << name << "：四项分解与 Python 参考总能量不一致";

    // g_squared 输入须与 g_cart 一致（调用方契约）。
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        double squared = 0.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            const double value = local.g_cart[ig * 3 + coordinate];
            squared += value * value;
        }
        EXPECT_NEAR(local.g_squared[ig], squared, ANCHOR_TOL * std::max(1.0, std::abs(squared)))
            << name << " g_squared 与 |g_cart|² 不一致 index=" << ig;
    }
}

INSTANTIATE_TEST_SUITE_P(Golden, EwaldGoldenTest,
                         ::testing::Values("cubic_symmetric", "triclinic_general",
                                           "compact_triclinic", "neutral_two_sites"));

// --- 硬门 3：通量符号钉死（rec / real 各自翻转；report ⑥ 的系数/符号不照抄）-------------------
namespace {

struct PinningMeasure {
    double correct_deviation = 0.0; // max|analytic − fd|
    double wrong_deviation = 0.0;   // max|variant  − fd|
    double magnitude = 0.0;         // max|variant  − analytic|（翻转掉的通量量级）
};

PinningMeasure measure_pinning(const std::array<double, 6>& analytic,
                               const std::array<double, 6>& variant,
                               const std::array<double, 6>& central) {
    PinningMeasure measure;
    for (std::size_t component = 0; component < 6; ++component) {
        measure.correct_deviation =
            std::max(measure.correct_deviation, std::abs(analytic[component] - central[component]));
        measure.wrong_deviation =
            std::max(measure.wrong_deviation, std::abs(variant[component] - central[component]));
        measure.magnitude =
            std::max(measure.magnitude, std::abs(variant[component] - analytic[component]));
    }
    return measure;
}

} // namespace

TEST(EwaldSignPinningTest, FlippedFluxSignsDisagreeWithFiniteDifference) {
    // golden 的 analytic_ewald 用推导符号（rec 通量 +、real 通量 −）；三个翻转变体把对应
    // 通量取反。FD 唯一选中推导符号——不照抄 report 的钉死证据。
    for (const char* name :
         {"cubic_symmetric", "triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        EwaldGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        const std::array<std::pair<const char*, const std::array<double, 6>*>, 3> variants{{
            {"rec_flipped", &golden.rec_flipped},
            {"real_flipped", &golden.real_flipped},
            {"flux_flipped", &golden.flux_flipped},
        }};
        for (const auto& [label, variant] : variants) {
            const PinningMeasure measure =
                measure_pinning(golden.analytic, *variant, golden.central);
            EXPECT_LT(measure.correct_deviation, GOLDEN_CENTRAL_TOL)
                << name << "：正确符号与 FD 不符";
            // 结构恒等式：错解到 FD 的距离 = 翻转量（± 正确残差）。防止变体写错文件。
            EXPECT_NEAR(measure.wrong_deviation, measure.magnitude,
                        2.0 * measure.correct_deviation + 1e-12)
                << name << " " << label << "：翻转变体与 analytic 的差不是通量本身的量级";
            if (measure.magnitude > PINNING_TERM_FLOOR) {
                EXPECT_GT(measure.wrong_deviation, PINNING_TERM_FLOOR)
                    << name << " " << label << "：翻转后仍贴近 FD，符号未被钉死";
                EXPECT_GT(measure.magnitude, 10.0 * measure.correct_deviation)
                    << name << " " << label << "：钉死余量不足";
            }
        }
    }
}

TEST(EwaldBackgroundPowerPinningTest, WrongVolumePowerDisagreesWithFiniteDifference) {
    // report ⑥ 只写「G=0/本底 ∝ Q²/(αΩ²)」；生成器的 background_power=1 变体把 Ω 幂写错
    // 一次。Q ≠ 0 的用例上 FD 唯一选中 Ω²（差距 = 背景应力 ×(Ω−1)）；Q = 0 时该项精确为 0。
    for (const char* name :
         {"cubic_symmetric", "triclinic_general", "compact_triclinic", "neutral_two_sites"}) {
        EwaldGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        const PinningMeasure measure =
            measure_pinning(golden.analytic, golden.background_wrong, golden.central);
        EXPECT_LT(measure.correct_deviation, GOLDEN_CENTRAL_TOL) << name << "：Ω² 幂与 FD 不符";
        if (std::abs(golden.total_charge) > 0.0) {
            EXPECT_GT(measure.wrong_deviation, BACKGROUND_PINNING_MIN_GAP)
                << name << "：错 Ω 幂仍贴近 FD，背景幂次未被钉死";
            EXPECT_GT(measure.magnitude, BACKGROUND_PINNING_MIN_GAP)
                << name << "：错幂变体量级不足";
        } else {
            EXPECT_DOUBLE_EQ(measure.magnitude, 0.0) << name << "：Q = 0 时背景项必须精确为 0";
        }
    }
}

// --- 硬门 4：退化算例的独立 FD（单原子 Q=Z / 两点电荷 Q=0）直接钉死组装 ------------------------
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

//: 测试侧独立重建的 Ewald 能量（固定 G 集合 / pair 列表 / α；只让 G(ε)/d(ε)/Ω(ε) 仿射变形）。
struct DegenerateEwald {
    std::array<double, 9> cell{};
    std::vector<double> positions; // natom*3（笛卡尔，Bohr）
    std::vector<double> charges;   // natom
    std::vector<double> g_cart;    // ng*3（固定整数三元组的参考 G）
    std::vector<Complex> charge_structure_factor;
    std::vector<double> pair_vectors;   // npairs*3
    std::vector<double> pair_distances; // npairs
    std::vector<double> pair_charge_products;
    double alpha = 0.0;
    double volume = 0.0;
    double total_charge = 0.0;
    double charge_squares = 0.0;

    double reciprocal_energy() const {
        double total = 0.0;
        for (std::size_t ig = 0; ig < charge_structure_factor.size(); ++ig) {
            double squared = 0.0;
            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                const double value = g_cart[ig * 3 + coordinate];
                squared += value * value;
            }
            if (squared > 0.0) {
                total += std::norm(charge_structure_factor[ig]) *
                         std::exp(-0.25 * squared / alpha) / squared;
            }
        }
        return 2.0 * std::numbers::pi / volume * total;
    }

    double energy(const std::array<double, 9>& factor) const {
        const double determinant = matrix_determinant(factor);
        const std::array<double, 9> inverse = invert_matrix(factor);
        double reciprocal = 0.0;
        for (std::size_t ig = 0; ig < charge_structure_factor.size(); ++ig) {
            std::array<double, 3> strained{};
            for (std::size_t row = 0; row < 3; ++row) {
                for (std::size_t column = 0; column < 3; ++column) {
                    // G(ε) = (1+ε)^{-T}G（行向量写法 g @ inv(F).T）。
                    strained[row] += inverse[column * 3 + row] * g_cart[ig * 3 + column];
                }
            }
            const double squared =
                strained[0] * strained[0] + strained[1] * strained[1] + strained[2] * strained[2];
            if (squared > 0.0) {
                reciprocal += std::norm(charge_structure_factor[ig]) *
                              std::exp(-0.25 * squared / alpha) / squared;
            }
        }
        double real = 0.0;
        for (std::size_t pair_index = 0; pair_index < pair_distances.size(); ++pair_index) {
            std::array<double, 3> strained{};
            for (std::size_t row = 0; row < 3; ++row) {
                for (std::size_t column = 0; column < 3; ++column) {
                    // d(ε) = (1+ε)d（对称应变下与 d @ F 同值）。
                    strained[row] +=
                        factor[row * 3 + column] * pair_vectors[pair_index * 3 + column];
                }
            }
            const double distance = std::sqrt(
                strained[0] * strained[0] + strained[1] * strained[1] + strained[2] * strained[2]);
            real += pair_charge_products[pair_index] * std::erfc(std::sqrt(alpha) * distance) /
                    distance;
        }
        const double background =
            COULOMB_FACTOR / (volume * determinant) * total_charge * total_charge / (4.0 * alpha);
        const double self_energy = std::sqrt(4.0 * alpha / std::numbers::pi) * charge_squares;
        return 0.5 * (real + COULOMB_FACTOR / (volume * determinant) * reciprocal - background -
                      self_energy);
    }
};

DegenerateEwald build_degenerate(const std::array<double, 9>& cell,
                                 const std::vector<double>& positions,
                                 const std::vector<double>& charges, int half_width, double alpha) {
    DegenerateEwald system;
    system.cell = cell;
    system.positions = positions;
    system.charges = charges;
    system.alpha = alpha;
    system.volume = matrix_determinant(cell);
    // 倒格基矢（行）：b = 2π·A^{-T}；固定整数三元组给固定 G 集合（含 G = 0）。
    const std::array<double, 9> inverse = invert_matrix(cell);
    std::array<double, 9> reciprocal{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            reciprocal[row * 3 + column] = 2.0 * std::numbers::pi * inverse[column * 3 + row];
        }
    }
    const std::size_t natom = charges.size();
    system.total_charge = 0.0;
    system.charge_squares = 0.0;
    for (const double charge : charges) {
        system.total_charge += charge;
        system.charge_squares += charge * charge;
    }
    for (int offset_x = -half_width; offset_x <= half_width; ++offset_x) {
        for (int offset_y = -half_width; offset_y <= half_width; ++offset_y) {
            for (int offset_z = -half_width; offset_z <= half_width; ++offset_z) {
                const std::array<int, 3> triple{offset_x, offset_y, offset_z};
                std::array<double, 3> wave_vector{};
                for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                    for (std::size_t direction = 0; direction < 3; ++direction) {
                        wave_vector[coordinate] += static_cast<double>(triple[direction]) *
                                                   reciprocal[direction * 3 + coordinate];
                    }
                }
                Complex structure(0.0, 0.0);
                for (std::size_t atom = 0; atom < natom; ++atom) {
                    const double phase = wave_vector[0] * positions[atom * 3] +
                                         wave_vector[1] * positions[atom * 3 + 1] +
                                         wave_vector[2] * positions[atom * 3 + 2];
                    structure += charges[atom] * Complex(std::cos(phase), std::sin(phase));
                }
                for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                    system.g_cart.push_back(wave_vector[coordinate]);
                }
                system.charge_structure_factor.push_back(structure);
            }
        }
    }
    const double radius_max = 4.0 / std::sqrt(alpha);
    for (int image_x = -half_width; image_x <= half_width; ++image_x) {
        for (int image_y = -half_width; image_y <= half_width; ++image_y) {
            for (int image_z = -half_width; image_z <= half_width; ++image_z) {
                for (std::size_t atom_a = 0; atom_a < natom; ++atom_a) {
                    for (std::size_t atom_b = 0; atom_b < natom; ++atom_b) {
                        std::array<double, 3> delta{};
                        const std::array<int, 3> triple{image_x, image_y, image_z};
                        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                            delta[coordinate] = triple[0] * cell[0 * 3 + coordinate] +
                                                triple[1] * cell[1 * 3 + coordinate] +
                                                triple[2] * cell[2 * 3 + coordinate] +
                                                positions[atom_a * 3 + coordinate] -
                                                positions[atom_b * 3 + coordinate];
                        }
                        const double distance = std::sqrt(
                            delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
                        if (!(distance > 1e-12) || distance > radius_max) {
                            continue;
                        }
                        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                            system.pair_vectors.push_back(delta[coordinate]);
                        }
                        system.pair_distances.push_back(distance);
                        system.pair_charge_products.push_back(charges[atom_a] * charges[atom_b]);
                    }
                }
            }
        }
    }
    return system;
}

//: 用测试侧的能量函数做六分量中心差分（ASE 半入口径 + 体变迹）。
std::array<double, 6> degenerate_finite_difference(const DegenerateEwald& system, double step) {
    constexpr std::array<std::array<std::size_t, 2>, 6> COMPONENTS{
        {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}}};
    const std::array<double, 9> identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::array<double, 6> stress{};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = COMPONENTS[component][0];
        const std::size_t columns = COMPONENTS[component][1];
        const double strain = (rows == columns) ? step : 0.5 * step;
        std::array<double, 9> plus = identity;
        std::array<double, 9> minus = identity;
        plus[rows * 3 + columns] += strain;
        minus[rows * 3 + columns] -= strain;
        if (rows != columns) {
            plus[columns * 3 + rows] += strain;
            minus[columns * 3 + rows] -= strain;
        }
        stress[component] =
            (system.energy(plus) - system.energy(minus)) / (2.0 * step * system.volume);
    }
    return stress;
}

//: 退化算例的共同断言：内核 vs 测试侧独立 FD、错 Ω 幂与翻转符号的可分辨性。
void expect_degenerate_matches(const DegenerateEwald& system, const std::string& label) {
    const abk::CommunicationDomain cd;
    const std::size_t ng = system.charge_structure_factor.size();
    const std::size_t pair_count = system.pair_distances.size();
    ASSERT_GT(ng, 1U) << label;
    ASSERT_GT(pair_count, 0U) << label;

    std::vector<double> g_cart;
    std::vector<double> g_squared;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        double squared = 0.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            const double value = system.g_cart[ig * 3 + coordinate];
            g_cart.push_back(value);
            squared += value * value;
        }
        g_squared.push_back(squared);
    }
    const BlockSlice g_slice = block_slice(ng, cd.rank(), cd.size());
    const BlockSlice pair_slice = block_slice(pair_count, cd.rank(), cd.size());
    std::vector<double> local_g_cart(
        g_cart.begin() + static_cast<std::ptrdiff_t>(g_slice.start * 3),
        g_cart.begin() + static_cast<std::ptrdiff_t>(g_slice.stop * 3));
    std::vector<double> local_g_squared(
        g_squared.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
        g_squared.begin() + static_cast<std::ptrdiff_t>(g_slice.stop));
    std::vector<Complex> local_structure(
        system.charge_structure_factor.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
        system.charge_structure_factor.begin() + static_cast<std::ptrdiff_t>(g_slice.stop));
    std::vector<double> local_pair_vectors(
        system.pair_vectors.begin() + static_cast<std::ptrdiff_t>(pair_slice.start * 3),
        system.pair_vectors.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop * 3));
    std::vector<double> local_pair_distances(
        system.pair_distances.begin() + static_cast<std::ptrdiff_t>(pair_slice.start),
        system.pair_distances.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop));
    std::vector<double> local_pair_products(
        system.pair_charge_products.begin() + static_cast<std::ptrdiff_t>(pair_slice.start),
        system.pair_charge_products.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop));
    std::vector<double> scratch =
        make_scratch(local_g_squared.size(), local_pair_distances.size(), 0.0);

    std::array<double, 6> stress{};
    ASSERT_EQ(abk::calc_stress_ewald(cd, local_structure, local_g_cart, local_g_squared,
                                     system.alpha, system.reciprocal_energy(), system.total_charge,
                                     system.volume, local_pair_vectors, local_pair_distances,
                                     local_pair_products, scratch,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);

    constexpr double CENTRAL_STEP = 1e-4;
    const std::array<double, 6> finite_difference =
        degenerate_finite_difference(system, CENTRAL_STEP);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_NEAR(stress[component], finite_difference[component],
                    GOLDEN_CENTRAL_TOL * std::max(1.0, std::abs(finite_difference[component])))
            << label << " 退化 FD 分量 " << component;
    }

    // 背景项 Ω 幂钉死：错写成 Ω¹ 时对角偏离 FD = πQ²/(2α)·(1/Ω − 1/Ω²)。
    const double background_squared = std::numbers::pi * system.total_charge * system.total_charge /
                                      (2.0 * system.alpha * system.volume * system.volume);
    const double background_linear = std::numbers::pi * system.total_charge * system.total_charge /
                                     (2.0 * system.alpha * system.volume);
    double power_deviation = 0.0;
    for (std::size_t component = 0; component < 3; ++component) {
        power_deviation =
            std::max(power_deviation, std::abs(background_linear - background_squared));
    }
    if (power_deviation > 0.0) {
        EXPECT_GT(power_deviation, BACKGROUND_PINNING_MIN_GAP) << label << "：错 Ω 幂不可分辨";
    } else {
        EXPECT_DOUBLE_EQ(background_linear, background_squared) << label << "：Q = 0 时背景恒为 0";
    }

    // 通量符号钉死：把 rec + real 通量整体取反（保留对角），必须显著偏离独立 FD。
    const double diagonal = -system.reciprocal_energy() / system.volume + background_squared;
    double sign_deviation = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        const double flipped =
            (component < 3) ? 2.0 * diagonal - stress[component] : -stress[component];
        sign_deviation = std::max(sign_deviation, std::abs(flipped - finite_difference[component]));
    }
    EXPECT_GT(sign_deviation, DEGENERATE_SIGN_MIN_GAP)
        << label << "：翻转通量符号后仍贴近独立 FD（实测 8.97e-2 / 5.18e-2）";
}

} // namespace

TEST(EwaldDegenerateFiniteDifferenceTest, SingleAtomMatchesIndependentEnergyDerivative) {
    // 单原子无电子：Q = Z，背景项非零量大（钉 Ω² 幂与 π/2 系数）；G 集合含 {0}；
    // 胞足够小（3 Bohr）使 α = 1.2 下仍有最近镜像对（r = 3 < 4/√α = 3.65），实空间非空。
    const std::array<double, 9> cell{3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0};
    const std::vector<double> positions{0.0, 0.0, 0.0};
    const std::vector<double> charges{2.0};
    const DegenerateEwald system = build_degenerate(cell, positions, charges, 3, 1.2);
    expect_degenerate_matches(system, "single_atom");
}

TEST(EwaldDegenerateFiniteDifferenceTest, TwoPointChargesMatchIndependentEnergyDerivative) {
    // 两点电荷（Q = 0）：背景项精确为 0，FD 只选中 rec + real 通量；三斜胞抓非对角。
    const std::array<double, 9> cell{4.4, 0.0, 0.0, 0.5, 5.1, 0.0, 0.2, 0.3, 4.7};
    const std::vector<double> positions{0.3, 0.4, 0.2, 2.6, 2.9, 2.2};
    const std::vector<double> charges{2.0, -2.0};
    const DegenerateEwald system = build_degenerate(cell, positions, charges, 2, 0.6);
    expect_degenerate_matches(system, "two_point_charges");
}

// --- 硬门 5：立方对称（对角相等、非对角为零）-----------------------------------------------
TEST(EwaldCubicSymmetryTest, DiagonalEqualAndOffDiagonalZero) {
    const abk::CommunicationDomain cd;
    EwaldGolden golden;
    ASSERT_TRUE(load_golden(golden_path("cubic_symmetric"), golden));
    ASSERT_TRUE(golden.impose_cubic);
    const LocalEwald local = slice_ewald(golden, block_slice(golden.ng, cd.rank(), cd.size()),
                                         block_slice(golden.npairs, cd.rank(), cd.size()));
    std::vector<double> scratch = make_scratch(local.ng, local.npairs, 0.0);
    const std::array<double, 6> stress = call_ewald(cd, golden, local, scratch);
    EXPECT_NEAR(stress[0], stress[1], ANCHOR_TOL) << "立方对称 σ_xx = σ_yy";
    EXPECT_NEAR(stress[0], stress[2], ANCHOR_TOL) << "立方对称 σ_xx = σ_zz";
    EXPECT_NEAR(stress[3], 0.0, ANCHOR_TOL) << "立方对称 σ_yz = 0";
    EXPECT_NEAR(stress[4], 0.0, ANCHOR_TOL) << "立方对称 σ_xz = 0";
    EXPECT_NEAR(stress[5], 0.0, ANCHOR_TOL) << "立方对称 σ_xy = 0";
}

// --- 硬门 6：归约域分层（G 球与 pair 列表都按 rank 切；对角/背景只加一次）---------------------
TEST(EwaldReductionTest, PartialSumsAndGlobalScalarsAreObservable) {
    const abk::CommunicationDomain cd;
    EwaldGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const LocalEwald local = slice_ewald(golden, block_slice(golden.ng, cd.rank(), cd.size()),
                                         block_slice(golden.npairs, cd.rank(), cd.size()));
    std::vector<double> scratch = make_scratch(local.ng, local.npairs, 0.0);
    const std::array<double, 6> global = call_ewald(cd, golden, local, scratch);

    // 本地部分和（只用本 rank 的 G 行 + pair 行，不做 allreduce、不加对角）：缺 allreduce 时
    // 这就是返回的东西。
    std::array<double, 6> local_only{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> coupling{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        const double squared = local.g_squared[ig];
        scratch[ig] = squared > 0.0
                          ? COULOMB_FACTOR / (golden.volume * golden.volume) *
                                std::norm(local.charge_structure_factor[ig]) *
                                std::exp(-0.25 * squared / golden.alpha) *
                                (0.25 * squared / golden.alpha + 1.0) / (squared * squared)
                          : 0.0;
    }
    abk::calc_strain_coupling_6(std::span<const double>(scratch.data(), local.ng), local.g_cart,
                                std::span<double>(coupling.data(), coupling.size()));
    for (std::size_t component = 0; component < 6; ++component) {
        local_only[component] += coupling[component];
    }
    const double root_alpha = std::sqrt(golden.alpha);
    for (std::size_t pair_index = 0; pair_index < local.npairs; ++pair_index) {
        const double distance = local.pair_distances[pair_index];
        const double inverse = 1.0 / distance;
        const double kernel = std::erfc(root_alpha * distance) * inverse * inverse * inverse +
                              2.0 * std::sqrt(golden.alpha / std::numbers::pi) *
                                  std::exp(-golden.alpha * distance * distance) * inverse * inverse;
        scratch[pair_index] =
            -0.5 / golden.volume * local.pair_charge_products[pair_index] * kernel;
    }
    abk::calc_strain_coupling_6(std::span<const double>(scratch.data(), local.npairs),
                                local.pair_vectors,
                                std::span<double>(coupling.data(), coupling.size()));
    for (std::size_t component = 0; component < 6; ++component) {
        local_only[component] += coupling[component];
    }

    if (cd.size() == 1 || (local.ng == golden.ng && local.npairs == golden.npairs)) {
        return; // P=1 或本 rank 拿全量：本地即全局，无区分度。
    }
    // 同口径通量比较：先剥掉已知的对角/背景标量（只进 Voigt xx/yy/zz），使 global_flux 与
    // local_only 都是纯通量部分和。正确核在 allreduce 后 P≥2 时 global_flux = 全 rank 通量之和
    // ≠ 本 rank 的 local_only；缺 allreduce 时 global_flux = 本地通量 = local_only，
    // difference ≈ 0 由本测试直接抓到。若用未剥对角的 global 比较，|diagonal| 恒使
    // difference ≥ |diagonal| ≠ 0，即便缺 allreduce 也照样过，区分度被淹没。
    const double diagonal = -golden.reciprocal_energy / golden.volume +
                            std::numbers::pi * golden.total_charge * golden.total_charge /
                                (2.0 * golden.alpha * golden.volume * golden.volume);
    std::array<double, 6> global_flux = global;
    for (std::size_t component = 0; component < 3; ++component) {
        global_flux[component] -= diagonal;
    }
    double scale = 0.0;
    double difference = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        scale = std::max(scale, std::abs(global_flux[component]));
        difference = std::max(difference, std::abs(global_flux[component] - local_only[component]));
    }
    EXPECT_GT(difference, REDUCTION_FINGERPRINT * std::max(scale, 1e-12))
        << "本地通量部分和与全局通量和几乎相同：本例在该分布下抓不到缺 allreduce";

    // 对角/背景若误入本地部分和，allreduce 后会被放大 P 倍：与正确结果差 (P−1)·diag。
    const double diagonal_magnitude = std::abs(diagonal);
    const double amplification = diagonal_magnitude * static_cast<double>(cd.size() - 1);
    EXPECT_GT(amplification, REDUCTION_FINGERPRINT * std::max(std::abs(global[0]), 1e-12))
        << "本例对角项太小，P=" << cd.size() << " 抓不到「对角进本地部分和」的 P 倍放大";
}

// --- 硬门 7：G = 0 掩码 / 空输入 / 形状守卫 / 非法值（ADR-0027 禁则 5）-------------------------
TEST(EwaldGuardTest, ZeroVectorAndEmptyInputsCarryDiagonalOnly) {
    const abk::CommunicationDomain cd;
    std::array<double, 6> stress{};
    const double alpha = 0.4;
    const double volume = 4.0;
    const double total_charge = 3.0;
    const double reciprocal_energy = -6.0;
    const double background =
        std::numbers::pi * total_charge * total_charge / (2.0 * alpha * volume * volume);
    const double diagonal = -reciprocal_energy / volume + background;

    // G 集只有 {0}：通量必须精确为 0（G⁴ 遮蔽），只剩对角项。
    const std::array<double, 3> zero_g{0.0, 0.0, 0.0};
    const std::array<double, 1> zero_squared{0.0};
    const std::array<Complex, 1> one_structure{Complex(2.0, 0.5)};
    std::array<double, 1> flux_weights{};
    ASSERT_EQ(abk::calc_stress_ewald(cd, one_structure, zero_g, zero_squared, alpha,
                                     reciprocal_energy, total_charge, volume,
                                     std::span<const double>{}, std::span<const double>{},
                                     std::span<const double>{}, flux_weights,
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);
    EXPECT_DOUBLE_EQ(flux_weights[0], 0.0) << "G=0 的 1/G⁴ 权重必须显式遮蔽";
    for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(stress[component], diagonal, ANCHOR_TOL) << "G=0：−E_rec/Ω + πQ²/(2αΩ²)";
    }
    for (std::size_t component = 3; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(stress[component], 0.0) << "G=0 不得产生通量";
    }

    // 空 G 集 + 空 pair 列表（P 任意）也是合法退化：只剩对角项，仍参与 allreduce。
    ASSERT_EQ(abk::calc_stress_ewald(
                  cd, std::span<const Complex>{}, std::span<const double>{},
                  std::span<const double>{}, alpha, reciprocal_energy, total_charge, volume,
                  std::span<const double>{}, std::span<const double>{}, std::span<const double>{},
                  std::span<double>{}, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);
    for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(stress[component], diagonal, ANCHOR_TOL) << "空输入：对角只加一次";
    }

    // Q = 0 时背景项精确为 0（中性体系）。
    ASSERT_EQ(abk::calc_stress_ewald(cd, std::span<const Complex>{}, std::span<const double>{},
                                     std::span<const double>{}, alpha, reciprocal_energy, 0.0,
                                     volume, std::span<const double>{}, std::span<const double>{},
                                     std::span<const double>{}, std::span<double>{},
                                     std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);
    EXPECT_NEAR(stress[0], -reciprocal_energy / volume, ANCHOR_TOL) << "Q=0：背景项必须消失";
}

TEST(EwaldGuardTest, RejectsBadShapesAndValues) {
    const abk::CommunicationDomain cd;
    std::array<double, 6> stress{};
    std::array<double, 1> scratch{};
    const std::array<double, 3> one_g{1.0, 0.0, 0.0};
    const std::array<double, 1> one_squared{1.0};
    const std::array<Complex, 1> one_structure{Complex(1.0, 0.0)};
    const std::array<double, 3> one_pair{1.0, 0.0, 0.0};
    const std::array<double, 1> one_distance{1.0};
    const std::array<double, 1> one_product{4.0};

    const auto call = [&](std::span<const Complex> structure, std::span<const double> g_cart,
                          std::span<const double> g_squared, double alpha, double energy,
                          double charge, double volume, std::span<const double> pair_vectors,
                          std::span<const double> pair_distances,
                          std::span<const double> pair_products, std::span<double> weights,
                          std::span<double> output) {
        return abk::calc_stress_ewald(cd, structure, g_cart, g_squared, alpha, energy, charge,
                                      volume, pair_vectors, pair_distances, pair_products, weights,
                                      output);
    };

    // stress_6 不是 6。
    std::array<double, 5> short_stress{};
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair, one_distance,
                   one_product, scratch,
                   std::span<double>(short_stress.data(), short_stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // g_cart 不是 3 的整数倍。
    const std::array<double, 4> bad_g{1.0, 0.0, 0.0, 0.0};
    EXPECT_EQ(call(one_structure, bad_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // pair_vectors 不是 3 的整数倍。
    const std::array<double, 4> bad_pair{1.0, 0.0, 0.0, 0.0};
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, bad_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // |G|² 与 g_cart 不同长。
    const std::array<double, 2> two_squared{1.0, 2.0};
    EXPECT_EQ(call(one_structure, one_g, two_squared, 1.0, 0.0, 1.0, 1.0, one_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // S_Z 与 g_cart 不同长。
    EXPECT_EQ(call(std::span<const Complex>{}, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair,
                   one_distance, one_product, scratch,
                   std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // pair 距离 / 电荷积与 pair 矢量不同长。
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair,
                   std::span<const double>{}, one_product, scratch,
                   std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // scratch 不足 max(ng, npairs)。
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair, one_distance,
                   one_product, std::span<double>{},
                   std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_SHAPE);
    // 体积非正 / α 非正或非有限 / 能量非有限 / 电荷非有限。
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, -1.0, one_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    EXPECT_EQ(call(one_structure, one_g, one_squared, 0.0, 0.0, 1.0, 1.0, one_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, std::numeric_limits<double>::infinity(),
                   1.0, 1.0, one_pair, one_distance, one_product, scratch,
                   std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0,
                   std::numeric_limits<double>::quiet_NaN(), 1.0, one_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    // pair 距离 ≤ 0 会让 erfc/r³ 发散。
    const std::array<double, 1> zero_distance{0.0};
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair, zero_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    const std::array<double, 1> negative_distance{-1.0};
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair,
                   negative_distance, one_product, scratch,
                   std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::BAD_VALUE);
    // 合法最小输入回到 OK。
    EXPECT_EQ(call(one_structure, one_g, one_squared, 1.0, 0.0, 1.0, 1.0, one_pair, one_distance,
                   one_product, scratch, std::span<double>(stress.data(), stress.size())),
              abk::StressStatus::OK);
}

// --- 硬门 8：零热路径分配 + scratch 复用逐位 --------------------------------------------------
TEST(EwaldMemoryTest, ZeroAllocationAndScratchReuse) {
    const abk::CommunicationDomain cd;
    EwaldGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const LocalEwald local = slice_ewald(golden, block_slice(golden.ng, cd.rank(), cd.size()),
                                         block_slice(golden.npairs, cd.rank(), cd.size()));
    std::vector<double> scratch = make_scratch(local.ng, local.npairs, 0.0);
    std::array<double, 7> output{};

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        abk::calc_stress_ewald(cd, local.charge_structure_factor, local.g_cart, local.g_squared,
                               golden.alpha, golden.reciprocal_energy, golden.total_charge,
                               golden.volume, local.pair_vectors, local.pair_distances,
                               local.pair_charge_products, scratch,
                               std::span<double>(output.data(), 6));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U)
        << "内核不分配内存（scratch/输出由调用方复用，逐 G/逐 pair O(1)，禁 ng×ng）";

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核不读旧内容）。
    std::vector<double> fresh = make_scratch(local.ng, local.npairs, 0.0);
    std::vector<double> dirty = make_scratch(local.ng, local.npairs, DIRTY_SCRATCH_VALUE);
    const std::array<double, 6> reference = call_ewald(cd, golden, local, fresh);
    const std::array<double, 6> reused = call_ewald(cd, golden, local, dirty);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(reference[component], reused[component])
            << "scratch 旧内容被读入 component=" << component;
    }
}

} // namespace
