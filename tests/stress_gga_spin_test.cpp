// 自旋极化（nspin = 2 共线）GGA XC 应力的硬门（BL-stress-gga-02）。
//
// 被测：``adm::calc_stress_xc_spin``（per-channel 对角）与 ``adm::calc_stress_flux_spin``
// （GGA 交叉通道通量，stress.h / src/scf/stress_gga_spin.cpp）。完整自旋 XC 应力 6 矢量 =
// 对角 **加** 通量；对照 ``tools/gen_stress_gga_spin_golden.py`` 的**独立前向 FD**（固定 G
// 集合、每通道仿射变形、半入口径）与 numpy 解析转写。符号/交叉因子由 FD 仲裁，report 只作
// cross-check。
//
// 门：
//   1. 逐分量 analytic（对角+通量）与 FD 一致（实测 ~2e-11，容差 1e-9）；
//   2. 符号/因子仲裁：漏通量 / 翻符号 / 通量翻倍与 FD 的差都远超容差；
//   3. **ζ=0 退化**：ρ_up = ρ_down ⇒ 自旋核与**未改动的** nspin=1 核（calc_stress_xc +
//      calc_stress_gga_flux）在机器精度内相等（实测 ≤2e-16 / 4e-20）；
//   4. **交叉通道**：真极化构型漏 vsigma_ud 交叉项 / 错因子 2 被 FD 拒绝（实测 1e-4 级）；
//   5. 各向异性非对角非零；各向同性非对角机器零；
//   6. 对称：Σ_s A_{s,i}∂_jρ_s 的两种乘法顺序给出同一通量（反对称部分机器零）；
//   7. 迹等式：Tr σ_xc = (3/Ω)·∂E_xc/∂lnΩ（体变 FD 交叉）；
//   8. 掩码：A 在真空点已归零（真空洞用例 FD 一致 + 人造掩码点）；全零 A ⇒ 纯对角；
//   9. 均匀 ∇ρ = 0 ⇒ 通量逐位 0 ⇒ 自旋 XC 应力逐位 == 对角项；
//  10. U8 自旋：对角必须喂完整 v_xc^σ = vrho_σ − ∇·A_σ（用 vrho 的重心被 FD 拒绝）；
//  11. 归约：P ≥ 2 时本地部分和与全局值显著不同（缺 allreduce 的直接指纹）；
//  12. 守卫（任何写入前返回，输出不被零桩污染）+ 热路径零堆分配 + 重复调用逐位一致。

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/stress.h"

namespace {

//: 对 numpy 解析转写（只差求和顺序的舍入）。
constexpr double ANALYTIC_TOL = 1e-12;
//: 对独立前向 FD（h = 1e-5，实测 ~2.3e-11）。
constexpr double FINITE_DIFFERENCE_TOL = 1e-9;
//: 符号/因子抗变异指纹（漏通量/翻符号/翻倍实测 2.8e-6 … 6.8e-4）。
constexpr double SIGN_FINGERPRINT = 1e-6;
//: 交叉通道 vsigma_ud 抗变异指纹（漏交叉 / 错因子 2 实测 9.7e-5 … 8.8e-4）。
constexpr double CROSS_FINGERPRINT = 1e-6;
//: ζ=0 退化容差（实测对角 ≤2.2e-16、通量 ≤4.1e-20）。
constexpr double DEGENERACY_TOL = 1e-12;
//: 归约抗变异指纹（本地部分和 vs 全局值必须显著不同）。
constexpr double REDUCTION_FINGERPRINT = 1e-2;
//: 对称性（反对称部分应为机器零）。
constexpr double SYMMETRY_TOL = 1e-14;
//: 输出写入边界哨兵。
constexpr double WRITE_SENTINEL = 7.5;

// --- 热路径零分配探针（ADR-0019）------------------------------------------------------------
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

//: golden 的向量键（每份文件含全局数组；测试按 rank 块切 slab）。
const std::array<const char*, 21> REQUIRED_VECTORS = {
    "rho_up",        "rho_down",      "vxc_up",          "vxc_down",        "vrho_up",
    "vrho_down",     "vsigma_uu",     "vsigma_ud",       "vsigma_dd",       "gradient_up_x",
    "gradient_up_y", "gradient_up_z", "gradient_down_x", "gradient_down_y", "gradient_down_z",
    "flux_up_x",     "flux_up_y",     "flux_up_z",       "flux_down_x",     "flux_down_y",
    "flux_down_z"};

//: ζ=0 退化对照的 nspin=1 向量键（仅 spin_zeta0_* 文件携带）。
const std::array<const char*, 7> DEGENERATE_VECTORS = {
    "rho_total",        "vxc_total",    "gradient_total_x", "gradient_total_y",
    "gradient_total_z", "flux_total_x", "flux_total_y"};

struct Golden {
    std::string name;
    std::size_t npt = 0;
    double volume = 0.0;
    double fd_step = 0.0;
    double exc_energy = 0.0;
    double exc_energy_total = 0.0;
    double trace_fd_xc = 0.0;
    std::map<std::string, std::vector<double>> vectors;
    std::array<double, 6> analytic_diagonal{};
    std::array<double, 6> analytic_flux{};
    std::array<double, 6> analytic_total{};
    std::array<double, 6> fd_xc{};

    const std::vector<double>& lookup(const std::string& key) const {
        return vectors.at(key);
    }
    bool contains(const std::string& key) const {
        return vectors.find(key) != vectors.end();
    }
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

std::array<double, 6> load_six(TokenStream& input) {
    input.next_size();
    std::array<double, 6> values{};
    for (double& value : values) {
        value = input.next_double();
    }
    return values;
}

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
        if (key == "version") {
            input.next_size();
        } else if (key == "grid") {
            for (int direction = 0; direction < 3; ++direction) {
                input.next_size();
            }
        } else if (key == "case") {
            golden.name = input.next();
        } else if (key == "reference") {
            input.next();
        } else if (key == "npt") {
            golden.npt = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "fd_step") {
            golden.fd_step = input.next_double();
        } else if (key == "exc_energy") {
            golden.exc_energy = input.next_double();
        } else if (key == "exc_energy_total") {
            golden.exc_energy_total = input.next_double();
        } else if (key == "trace_fd_xc") {
            golden.trace_fd_xc = input.next_double();
        } else if (key == "analytic_diagonal") {
            golden.analytic_diagonal = load_six(input);
        } else if (key == "analytic_flux") {
            golden.analytic_flux = load_six(input);
        } else if (key == "analytic_total") {
            golden.analytic_total = load_six(input);
        } else if (key == "fd_xc") {
            golden.fd_xc = load_six(input);
        } else {
            const std::size_t count = input.next_size();
            std::vector<double>& values = golden.vectors[key];
            values.resize(count);
            for (double& value : values) {
                value = input.next_double();
            }
        }
    }
    for (const char* key : REQUIRED_VECTORS) {
        const auto found = golden.vectors.find(key);
        if (found == golden.vectors.end() || found->second.size() != golden.npt) {
            return false;
        }
    }
    return true;
}

bool contains_degenerate_arrays(const Golden& golden) {
    if (!golden.contains("flux_total_z")) {
        return false;
    }
    for (const char* key : DEGENERATE_VECTORS) {
        if (!golden.contains(key) || golden.lookup(key).size() != golden.npt) {
            return false;
        }
    }
    return true;
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress_gga_spin/" + name + ".txt";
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

std::span<const double> slab_of(const std::vector<double>& values, const BlockSlice& slice) {
    return std::span<const double>(values.data() + slice.start, slice.size());
}

std::array<double, 6> to_array(std::span<const double> values) {
    std::array<double, 6> result{};
    std::copy(values.begin(), values.begin() + 6, result.begin());
    return result;
}

std::array<double, 6> call_diagonal(const adm::CommunicationDomain& cd, const Golden& golden,
                                    const BlockSlice& slice, const std::vector<double>& vxc_up,
                                    const std::vector<double>& vxc_down, double exc_energy) {
    std::array<double, 7> output{};
    output[6] = WRITE_SENTINEL;
    const adm::StressStatus status = adm::calc_stress_xc_spin(
        cd, exc_energy, slab_of(vxc_up, slice), slab_of(golden.lookup("rho_up"), slice),
        slab_of(vxc_down, slice), slab_of(golden.lookup("rho_down"), slice), golden.volume,
        golden.npt, std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], WRITE_SENTINEL) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_diagonal_golden(const adm::CommunicationDomain& cd, const Golden& golden,
                                           const BlockSlice& slice) {
    return call_diagonal(cd, golden, slice, golden.lookup("vxc_up"), golden.lookup("vxc_down"),
                         golden.exc_energy);
}

std::array<double, 6> call_flux(const adm::CommunicationDomain& cd, const Golden& golden,
                                const BlockSlice& slice,
                                const std::array<std::vector<double>, 3>& flux_up,
                                const std::array<std::vector<double>, 3>& flux_down) {
    std::array<double, 7> output{};
    output[6] = WRITE_SENTINEL;
    const adm::StressStatus status = adm::calc_stress_flux_spin(
        cd, slab_of(flux_up[0], slice), slab_of(flux_up[1], slice), slab_of(flux_up[2], slice),
        slab_of(flux_down[0], slice), slab_of(flux_down[1], slice), slab_of(flux_down[2], slice),
        slab_of(golden.lookup("gradient_up_x"), slice),
        slab_of(golden.lookup("gradient_up_y"), slice),
        slab_of(golden.lookup("gradient_up_z"), slice),
        slab_of(golden.lookup("gradient_down_x"), slice),
        slab_of(golden.lookup("gradient_down_y"), slice),
        slab_of(golden.lookup("gradient_down_z"), slice), golden.volume, golden.npt,
        std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], WRITE_SENTINEL) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<std::vector<double>, 3> golden_flux_up(const Golden& golden) {
    return {golden.lookup("flux_up_x"), golden.lookup("flux_up_y"), golden.lookup("flux_up_z")};
}

std::array<std::vector<double>, 3> golden_flux_down(const Golden& golden) {
    return {golden.lookup("flux_down_x"), golden.lookup("flux_down_y"),
            golden.lookup("flux_down_z")};
}

std::array<double, 6> call_flux_golden(const adm::CommunicationDomain& cd, const Golden& golden,
                                       const BlockSlice& slice) {
    return call_flux(cd, golden, slice, golden_flux_up(golden), golden_flux_down(golden));
}

void expect_close(std::span<const double> actual, const std::array<double, 6>& expected,
                  double tolerance, const std::string& label) {
    for (std::size_t component = 0; component < 6; ++component) {
        const double scale = std::max(1.0, std::abs(expected[component]));
        EXPECT_NEAR(actual[component], expected[component], tolerance * scale)
            << label << " component=" << component;
    }
}

std::array<double, 6> sum_of(const std::array<double, 6>& first,
                             const std::array<double, 6>& second) {
    std::array<double, 6> result{};
    for (std::size_t component = 0; component < 6; ++component) {
        result[component] = first[component] + second[component];
    }
    return result;
}

//: 交叉通道反例：把 vsigma_ud 交叉项从 A 中**去掉**（sign = -1）或**再加一份**（sign = +1）。
std::array<std::vector<double>, 3>
shifted_cross_flux(const Golden& golden, const std::array<std::vector<double>, 3>& base,
                   bool up_channel, double sign) {
    const std::vector<double>& cross = golden.lookup("vsigma_ud");
    const char* gradient_key = up_channel ? "gradient_down_x" : "gradient_up_x";
    std::array<std::vector<double>, 3> shifted = base;
    const std::array<const char*, 3> keys = {gradient_key,
                                             up_channel ? "gradient_down_y" : "gradient_up_y",
                                             up_channel ? "gradient_down_z" : "gradient_up_z"};
    for (std::size_t direction = 0; direction < 3; ++direction) {
        const std::vector<double>& gradient = golden.lookup(keys[direction]);
        for (std::size_t index = 0; index < golden.npt; ++index) {
            shifted[direction][index] += sign * cross[index] * gradient[index];
        }
    }
    return shifted;
}

// --- 门 1/5：逐分量 analytic（对角+通量）对 FD / numpy 解析 --------------------------------
class SpinStressGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(SpinStressGoldenTest, MatchesAnalyticFluxAndFiniteDifference) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准缺失或格式错：" << name;
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

    const std::array<double, 6> diagonal = call_diagonal_golden(cd, golden, slice);
    expect_close(diagonal, golden.analytic_diagonal, ANALYTIC_TOL, name + "/diagonal");

    const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);
    expect_close(flux, golden.analytic_flux, ANALYTIC_TOL, name + "/flux");

    const std::array<double, 6> total = sum_of(diagonal, flux);
    expect_close(total, golden.fd_xc, FINITE_DIFFERENCE_TOL, name + "/fd");
    expect_close(total, golden.analytic_total, ANALYTIC_TOL, name + "/analytic_total");

    // 迹等式：Tr σ_xc = (3/Ω)∂E_xc/∂lnΩ（体变 FD 交叉）。
    const double trace = total[0] + total[1] + total[2];
    EXPECT_NEAR(trace, golden.trace_fd_xc, FINITE_DIFFERENCE_TOL * std::max(1.0, std::abs(trace)))
        << name << "：迹等式 vs 体变 FD";

    // 各向同性锚点：非对角通量机器零；各向异性：非对角必须非零（非空断言）。
    const double shear_components = std::abs(flux[3]) + std::abs(flux[4]) + std::abs(flux[5]);
    if (std::string(name) == "spin_zeta0_isotropic") {
        EXPECT_LT(shear_components, 1e-15) << name << "：立方对称非对角通量应机器零";
    } else if (std::string(name) != "spin_uniform") {
        EXPECT_GT(shear_components, 1e-7) << name << "：各向异性非对角通量必须非零";
    }
}

INSTANTIATE_TEST_SUITE_P(Golden, SpinStressGoldenTest,
                         ::testing::Values("spin_zeta0_isotropic", "spin_zeta0_anisotropic",
                                           "spin_polarized_anisotropic", "spin_vacuum",
                                           "spin_uniform"));

// --- 门 2：符号/因子 FD 仲裁（负号通量由 FD 唯一选中）--------------------------------------
TEST(SpinStressSignTest, FluxSignAndFactorArePinnedByFiniteDifference) {
    const adm::CommunicationDomain cd;
    for (const char* name :
         {"spin_zeta0_anisotropic", "spin_polarized_anisotropic", "spin_vacuum"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
        const std::array<double, 6> diagonal = call_diagonal_golden(cd, golden, slice);
        const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);

        double correct = 0.0;
        double missing = 0.0;
        double flipped = 0.0;
        double doubled = 0.0;
        for (std::size_t component = 0; component < 6; ++component) {
            const double finite_difference = golden.fd_xc[component];
            correct = std::max(correct,
                               std::abs(diagonal[component] + flux[component] - finite_difference));
            missing = std::max(missing, std::abs(diagonal[component] - finite_difference));
            flipped = std::max(flipped,
                               std::abs(diagonal[component] - flux[component] - finite_difference));
            doubled = std::max(
                doubled, std::abs(diagonal[component] + 2.0 * flux[component] - finite_difference));
        }
        EXPECT_LT(correct, FINITE_DIFFERENCE_TOL) << name << "：负号通量必须与 FD 一致";
        EXPECT_GT(missing, SIGN_FINGERPRINT) << name << "：漏通量必须被 FD 拒绝";
        EXPECT_GT(flipped, SIGN_FINGERPRINT) << name << "：翻符号必须被 FD 拒绝";
        EXPECT_GT(doubled, SIGN_FINGERPRINT) << name << "：通量翻倍必须被 FD 拒绝";
    }
}

// --- 门 3：ζ=0 退化 —— 自旋核 == 未改动的 nspin=1 核（机器精度）-----------------------------
TEST(SpinStressZetaZeroTest, DegeneratesToNspinOneKernels) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"spin_zeta0_isotropic", "spin_zeta0_anisotropic"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        ASSERT_TRUE(contains_degenerate_arrays(golden)) << name << "：缺 nspin=1 对照数组";
        const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

        // 自旋核（本卡新增）。
        const std::array<double, 6> spin_diagonal = call_diagonal_golden(cd, golden, slice);
        const std::array<double, 6> spin_flux = call_flux_golden(cd, golden, slice);

        // nspin=1 核（本卡零改）：用同一 rho_total / vxc_total / A_total / ∇ρ_total。
        std::array<double, 7> output{};
        ASSERT_EQ(adm::calc_stress_xc(cd, golden.exc_energy_total,
                                      slab_of(golden.lookup("vxc_total"), slice),
                                      slab_of(golden.lookup("rho_total"), slice), golden.volume,
                                      golden.npt, std::span<double>(output.data(), 6)),
                  adm::StressStatus::OK);
        const std::array<double, 6> single_diagonal =
            to_array(std::span<const double>(output.data(), 6));

        const std::array<std::vector<double>, 3> flux_total = {golden.lookup("flux_total_x"),
                                                               golden.lookup("flux_total_y"),
                                                               golden.lookup("flux_total_z")};
        ASSERT_EQ(adm::calc_stress_gga_flux(
                      cd, slab_of(flux_total[0], slice), slab_of(flux_total[1], slice),
                      slab_of(flux_total[2], slice),
                      slab_of(golden.lookup("gradient_total_x"), slice),
                      slab_of(golden.lookup("gradient_total_y"), slice),
                      slab_of(golden.lookup("gradient_total_z"), slice), golden.volume, golden.npt,
                      std::span<double>(output.data(), 6)),
                  adm::StressStatus::OK);
        const std::array<double, 6> single_flux =
            to_array(std::span<const double>(output.data(), 6));

        // ζ=0 退化：自旋（对角+通量）== nspin=1（对角+通量），逐分量机器精度。
        const std::array<double, 6> spin_total = sum_of(spin_diagonal, spin_flux);
        const std::array<double, 6> single_total = sum_of(single_diagonal, single_flux);
        for (std::size_t component = 0; component < 6; ++component) {
            const double scale = std::max(1.0, std::abs(single_diagonal[component]));
            EXPECT_NEAR(spin_diagonal[component], single_diagonal[component],
                        DEGENERACY_TOL * scale)
                << name << "：ζ=0 对角必须退化为 nspin=1 component=" << component;
            EXPECT_NEAR(spin_flux[component], single_flux[component], DEGENERACY_TOL)
                << name << "：ζ=0 通量必须退化为 nspin=1 component=" << component;
            EXPECT_NEAR(spin_total[component], single_total[component], DEGENERACY_TOL * scale)
                << name << "：ζ=0 完整 XC 应力必须退化为 nspin=1 component=" << component;
        }
    }
}

// --- 门 4：交叉通道 vsigma_ud —— 漏交叉 / 错因子 2 被 FD 拒绝 --------------------------------
TEST(SpinStressCrossChannelTest, MissingOrDoubledCrossChannelIsRejectedByFiniteDifference) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"spin_zeta0_anisotropic", "spin_polarized_anisotropic"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
        const std::array<double, 6> diagonal = call_diagonal_golden(cd, golden, slice);

        // 交叉通道材料必须非零（否则本门是空断言）。
        double cross_scale = 0.0;
        for (const double value : golden.lookup("vsigma_ud")) {
            cross_scale = std::max(cross_scale, std::abs(value));
        }
        EXPECT_GT(cross_scale, 1e-3) << name << "：vsigma_ud 必须非零，交叉门才有效";

        const std::array<std::vector<double>, 3> flux_up = golden_flux_up(golden);
        const std::array<std::vector<double>, 3> flux_down = golden_flux_down(golden);
        // A_up 的交叉项 = vsigma_ud·∇ρ_down；A_down 的 = vsigma_ud·∇ρ_up。
        const std::array<std::vector<double>, 3> missing_up =
            shifted_cross_flux(golden, flux_up, true, -1.0);
        const std::array<std::vector<double>, 3> missing_down =
            shifted_cross_flux(golden, flux_down, false, -1.0);
        const std::array<std::vector<double>, 3> doubled_up =
            shifted_cross_flux(golden, flux_up, true, +1.0);
        const std::array<std::vector<double>, 3> doubled_down =
            shifted_cross_flux(golden, flux_down, false, +1.0);

        double missing = 0.0;
        double doubled = 0.0;
        for (std::size_t component = 0; component < 6; ++component) {
            const std::array<double, 6> missing_flux =
                call_flux(cd, golden, slice, missing_up, missing_down);
            const std::array<double, 6> doubled_flux =
                call_flux(cd, golden, slice, doubled_up, doubled_down);
            missing = std::max(missing, std::abs(diagonal[component] + missing_flux[component] -
                                                 golden.fd_xc[component]));
            doubled = std::max(doubled, std::abs(diagonal[component] + doubled_flux[component] -
                                                 golden.fd_xc[component]));
        }
        EXPECT_GT(missing, CROSS_FINGERPRINT)
            << name << "：漏交叉通道（vsigma_ud 项）必须被 FD 拒绝";
        EXPECT_GT(doubled, CROSS_FINGERPRINT) << name << "：交叉通道错因子 2 必须被 FD 拒绝";
    }
}

// --- 门 10：U8 自旋 —— 对角必须喂完整 v_xc^σ = vrho_σ − ∇·A_σ --------------------------------
TEST(SpinStressU8Test, DiagonalMustUseFullSpinGgaPotential) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"spin_zeta0_anisotropic", "spin_polarized_anisotropic"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
        const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);
        // 错口径：只喂 vrho_σ（漏掉每通道的 −∇·A_σ）。
        const std::array<double, 6> diagonal =
            call_diagonal(cd, golden, slice, golden.lookup("vrho_up"), golden.lookup("vrho_down"),
                          golden.exc_energy);
        double deviation = 0.0;
        for (std::size_t component = 0; component < 6; ++component) {
            deviation = std::max(deviation, std::abs(diagonal[component] + flux[component] -
                                                     golden.fd_xc[component]));
        }
        EXPECT_GT(deviation, CROSS_FINGERPRINT)
            << name << "：对角若用 vrho_σ（而非完整 v_xc^σ）必被 FD 拒绝";
    }
}

// --- 门 6：对称性（两种乘法顺序同一通量；反对称部分机器零）-----------------------------------
TEST(SpinStressSymmetryTest, FluxTensorIsSymmetric) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("spin_polarized_anisotropic"), golden));
    const std::array<std::vector<double>, 3> flux_up = golden_flux_up(golden);
    const std::array<std::vector<double>, 3> flux_down = golden_flux_down(golden);
    const std::array<std::vector<double>, 3> gradient_up = {golden.lookup("gradient_up_x"),
                                                            golden.lookup("gradient_up_y"),
                                                            golden.lookup("gradient_up_z")};
    const std::array<std::vector<double>, 3> gradient_down = {golden.lookup("gradient_down_x"),
                                                              golden.lookup("gradient_down_y"),
                                                              golden.lookup("gradient_down_z")};
    const std::array<std::array<std::size_t, 2>, 3> pairs = {std::array<std::size_t, 2>{0, 1},
                                                             std::array<std::size_t, 2>{0, 2},
                                                             std::array<std::size_t, 2>{1, 2}};
    for (const std::array<std::size_t, 2>& pair : pairs) {
        double forward = 0.0;
        double backward = 0.0;
        for (std::size_t index = 0; index < golden.npt; ++index) {
            forward += flux_up[pair[0]][index] * gradient_up[pair[1]][index] +
                       flux_down[pair[0]][index] * gradient_down[pair[1]][index];
            backward += flux_up[pair[1]][index] * gradient_up[pair[0]][index] +
                        flux_down[pair[1]][index] * gradient_down[pair[0]][index];
        }
        forward = -forward / static_cast<double>(golden.npt);
        backward = -backward / static_cast<double>(golden.npt);
        EXPECT_LE(std::abs(forward - backward), SYMMETRY_TOL)
            << "反对称部分必须机器零 pair=(" << pair[0] << "," << pair[1] << ")";
        const std::size_t component = pair[0] == 0 && pair[1] == 1   ? 5
                                      : pair[0] == 0 && pair[1] == 2 ? 4
                                                                     : 3;
        EXPECT_NEAR(forward, golden.analytic_flux[component], ANALYTIC_TOL)
            << "上三角选择必须与任一顺序一致 component=" << component;
    }
}

// --- 门 9：均匀 ∇ρ = 0 ⇒ 通量逐位 0 ⇒ 自旋 XC 应力逐位 == 对角项 -----------------------------
TEST(SpinStressDegenerateTest, ZeroGradientIsBitwiseDiagonal) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("spin_uniform"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
    const std::array<double, 6> diagonal = call_diagonal_golden(cd, golden, slice);
    const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);
    for (const double value : flux) {
        EXPECT_EQ(value, 0.0) << "均匀气：自旋通量必须逐位为 0";
    }
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(diagonal[component] + flux[component], diagonal[component])
            << "退化后自旋 XC 应力必须逐位等于对角项 component=" << component;
    }
}

// --- 门 8：掩码域（A 已按总密度占据掩码归零 ⇒ 真空点不进通量；全零 A ⇒ 纯对角）--------------
TEST(SpinStressMaskTest, MaskedFluxPointsLeaveOnlyOccupiedContribution) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("spin_vacuum"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

    // 真空洞用例：A 在真空点已为 0（势核总密度掩码），FD 仍一致（在 golden 门已断言）；这里
    // 再断言真空点确实 A ≡ 0，否则掩码门无意义。
    std::size_t vacuum_points = 0;
    double vacuum_flux = 0.0;
    for (std::size_t index = 0; index < golden.npt; ++index) {
        const bool occupied =
            golden.lookup("rho_up")[index] + golden.lookup("rho_down")[index] > 1e-14;
        if (!occupied) {
            ++vacuum_points;
            vacuum_flux = std::max(
                vacuum_flux,
                std::max(
                    std::abs(golden.lookup("flux_up_x")[index]),
                    std::max(
                        std::abs(golden.lookup("flux_up_y")[index]),
                        std::max(
                            std::abs(golden.lookup("flux_up_z")[index]),
                            std::max(std::abs(golden.lookup("flux_down_x")[index]),
                                     std::max(std::abs(golden.lookup("flux_down_y")[index]),
                                              std::abs(golden.lookup("flux_down_z")[index])))))));
        }
    }
    EXPECT_GT(vacuum_points, 0U) << "真空洞用例必须含真空点";
    EXPECT_EQ(vacuum_flux, 0.0) << "总密度掩码下真空点的 A 必须逐位为 0";

    // 人造掩码：每 3 个点把 A（两通道三分量）置 0，梯度保留非零 ⇒ 只剩未掩码点的和。
    std::array<std::vector<double>, 3> masked_up = golden_flux_up(golden);
    std::array<std::vector<double>, 3> masked_down = golden_flux_down(golden);
    for (std::size_t direction = 0; direction < 3; ++direction) {
        for (std::size_t index = 0; index < golden.npt; index += 3) {
            masked_up[direction][index] = 0.0;
            masked_down[direction][index] = 0.0;
        }
    }
    const std::array<double, 6> masked = call_flux(cd, golden, slice, masked_up, masked_down);
    std::array<double, 6> expected{};
    const std::array<const char*, 3> up_keys = {"gradient_up_x", "gradient_up_y", "gradient_up_z"};
    const std::array<const char*, 3> down_keys = {"gradient_down_x", "gradient_down_y",
                                                  "gradient_down_z"};
    const std::array<std::array<std::size_t, 2>, 6> components = {
        std::array<std::size_t, 2>{0, 0}, std::array<std::size_t, 2>{1, 1},
        std::array<std::size_t, 2>{2, 2}, std::array<std::size_t, 2>{1, 2},
        std::array<std::size_t, 2>{0, 2}, std::array<std::size_t, 2>{0, 1}};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t first = components[component][0];
        const std::size_t second = components[component][1];
        for (std::size_t index = 0; index < golden.npt; ++index) {
            expected[component] +=
                masked_up[first][index] * golden.lookup(up_keys[second])[index] +
                masked_down[first][index] * golden.lookup(down_keys[second])[index];
        }
        expected[component] *= -1.0 / static_cast<double>(golden.npt);
    }
    expect_close(std::span<const double>(masked.data(), 6), expected, ANALYTIC_TOL, "masked");

    // 非空断言：掩码确实把结果改变到可观测的量级（不是「两边都零」）。
    const std::array<double, 6> unmasked = call_flux_golden(cd, golden, slice);
    double change = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        change = std::max(change, std::abs(unmasked[component] - masked[component]));
    }
    EXPECT_GT(change, SIGN_FINGERPRINT) << "掩码点贡献必须可观测，否则门无效";

    // 全掩掉 = 纯对角：自旋 XC 应力逐位等于对角项。
    const std::array<std::vector<double>, 3> zero = {std::vector<double>(golden.npt, 0.0),
                                                     std::vector<double>(golden.npt, 0.0),
                                                     std::vector<double>(golden.npt, 0.0)};
    const std::array<double, 6> all_masked = call_flux(cd, golden, slice, zero, zero);
    const std::array<double, 6> diagonal = call_diagonal_golden(cd, golden, slice);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(diagonal[component] + all_masked[component], diagonal[component])
            << "全掩掉必须退化为纯对角项 component=" << component;
    }
}

// --- 门 11：归约（本地部分和 vs 全局值；缺 allreduce 在 P ≥ 2 被抓）-------------------------
TEST(SpinStressReductionTest, GlobalReductionIsObservable) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("spin_polarized_anisotropic"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
    const std::array<double, 6> global = call_flux_golden(cd, golden, slice);

    const std::array<std::vector<double>, 3> flux_up = golden_flux_up(golden);
    const std::array<std::vector<double>, 3> flux_down = golden_flux_down(golden);
    const std::array<std::vector<double>, 3> gradient_up = {golden.lookup("gradient_up_x"),
                                                            golden.lookup("gradient_up_y"),
                                                            golden.lookup("gradient_up_z")};
    const std::array<std::vector<double>, 3> gradient_down = {golden.lookup("gradient_down_x"),
                                                              golden.lookup("gradient_down_y"),
                                                              golden.lookup("gradient_down_z")};
    const std::array<std::array<std::size_t, 2>, 6> components = {
        std::array<std::size_t, 2>{0, 0}, std::array<std::size_t, 2>{1, 1},
        std::array<std::size_t, 2>{2, 2}, std::array<std::size_t, 2>{1, 2},
        std::array<std::size_t, 2>{0, 2}, std::array<std::size_t, 2>{0, 1}};
    std::array<double, 6> local_only{};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t first = components[component][0];
        const std::size_t second = components[component][1];
        for (std::size_t index = slice.start; index < slice.stop; ++index) {
            local_only[component] += flux_up[first][index] * gradient_up[second][index] +
                                     flux_down[first][index] * gradient_down[second][index];
        }
        local_only[component] *= -1.0 / static_cast<double>(golden.npt);
    }
    if (cd.size() == 1 || slice.size() == 0 || slice.size() == golden.npt) {
        return; // P=1 或本 rank 持有全部点：本地即全局，无区分度。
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

// --- 门 12a：守卫（ADR-0027 禁则 5：任何写入前返回，输出不被零桩污染）-----------------------
TEST(SpinStressGuardTest, BadInputsLeaveOutputUntouched) {
    const adm::CommunicationDomain cd;
    const std::array<double, 6> stress_sentinel{WRITE_SENTINEL, WRITE_SENTINEL, WRITE_SENTINEL,
                                                WRITE_SENTINEL, WRITE_SENTINEL, WRITE_SENTINEL};
    std::array<double, 6> stress = stress_sentinel;
    const std::array<double, 1> one{1.0};
    const std::array<double, 2> two{1.0, 0.5};
    const std::array<double, 1> nan_value{std::numeric_limits<double>::quiet_NaN()};
    std::array<double, 5> short_output{};
    const std::span<double> output(stress.data(), 6);

    // 对角核形状守卫：stress_6 不是 6 / 通道 slab 不同长。
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, 1.0, one, one, one, one, 8.0, 1,
                                       std::span<double>(short_output.data(), 5)),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, 1.0, one, one, one, two, 8.0, 1, output),
              adm::StressStatus::BAD_SHAPE);
    // 对角核数值守卫：体积非正 / E_xc 非有限 / npt = 0 / 输入非有限。
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, 1.0, one, one, one, one, -1.0, 1, output),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, std::numeric_limits<double>::infinity(), one, one, one,
                                       one, 8.0, 1, output),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, 1.0, one, one, one, one, 8.0, 0, output),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, 1.0, nan_value, one, one, one, 8.0, 1, output),
              adm::StressStatus::BAD_VALUE);

    // 通量核形状守卫：stress_6 不是 6 / 分量 slab 不同长。
    EXPECT_EQ(adm::calc_stress_flux_spin(cd, one, one, one, one, one, one, one, one, one, one, one,
                                         one, 8.0, 1, std::span<double>(short_output.data(), 5)),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_stress_flux_spin(cd, two, one, one, one, one, one, one, one, one, one, one,
                                         one, 8.0, 2, output),
              adm::StressStatus::BAD_SHAPE);
    // 通量核数值守卫：体积非正 / npt = 0 / 输入非有限。
    EXPECT_EQ(adm::calc_stress_flux_spin(cd, one, one, one, one, one, one, one, one, one, one, one,
                                         one, -1.0, 1, output),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_flux_spin(cd, one, one, one, one, one, one, one, one, one, one, one,
                                         one, 8.0, 0, output),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_flux_spin(cd, nan_value, one, one, one, one, one, one, one, one, one,
                                         one, one, 8.0, 1, output),
              adm::StressStatus::BAD_VALUE);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(stress[component], stress_sentinel[component])
            << "出错时 stress_6 不得被修改 component=" << component;
    }

    // 空 slab 是合法退化：仍参与归约，结果为 0。
    std::array<double, 6> empty_output{};
    EXPECT_EQ(adm::calc_stress_xc_spin(cd, 0.0, std::span<const double>{},
                                       std::span<const double>{}, std::span<const double>{},
                                       std::span<const double>{}, 8.0, 1,
                                       std::span<double>(empty_output.data(), 6)),
              adm::StressStatus::OK);
    for (const double value : empty_output) {
        EXPECT_EQ(value, 0.0);
    }
    EXPECT_EQ(adm::calc_stress_flux_spin(
                  cd, std::span<const double>{}, std::span<const double>{},
                  std::span<const double>{}, std::span<const double>{}, std::span<const double>{},
                  std::span<const double>{}, std::span<const double>{}, std::span<const double>{},
                  std::span<const double>{}, std::span<const double>{}, std::span<const double>{},
                  std::span<const double>{}, 8.0, 1, std::span<double>(empty_output.data(), 6)),
              adm::StressStatus::OK);
    for (const double value : empty_output) {
        EXPECT_EQ(value, 0.0);
    }
}

// --- 门 12b：零热路径分配 + 重复调用逐位一致 -------------------------------------------------
TEST(SpinStressMemoryTest, ZeroAllocationAndDeterministic) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("spin_polarized_anisotropic"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

    // 反例数组先在探针外构造好：热路径只允许栈上 std::array 与调用方预分配的 span。
    const std::array<std::vector<double>, 3> flux_up = golden_flux_up(golden);
    const std::array<std::vector<double>, 3> flux_down = golden_flux_down(golden);
    std::array<double, 6> diagonal_first{};
    std::array<double, 6> diagonal_second{};
    std::array<double, 6> flux_first{};
    std::array<double, 6> flux_second{};
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        diagonal_first = call_diagonal_golden(cd, golden, slice);
        diagonal_second = call_diagonal_golden(cd, golden, slice);
        flux_first = call_flux(cd, golden, slice, flux_up, flux_down);
        flux_second = call_flux(cd, golden, slice, flux_up, flux_down);
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "自旋应力核热路径不得分配内存（ADR-0019）";
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(diagonal_first[component], diagonal_second[component])
            << "对角核重复调用必须逐位一致";
        EXPECT_EQ(flux_first[component], flux_second[component]) << "通量核重复调用必须逐位一致";
    }
}

} // namespace
