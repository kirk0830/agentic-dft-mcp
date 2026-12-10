// GGA（PBE）XC 应力 vsigma 通量项的硬门（BL-stress-gga-01）。
//
// 被测：``adm::calc_stress_gga_flux``（stress.h / src/scf/stress_gga.cpp）。完整 GGA XC 应力
// = ``calc_stress_xc``（对角，喂 GGA E_xc + 完整 v_xc = vrho − ∇·A + ρ_val）**加** 本项目
// 通量 6 矢量；两条门都对照 ``tools/gen_stress_gga_golden.py`` 的**独立前向 FD**（固定 G
// 集合、仿射变形、半入口径）与 numpy 解析转写。符号/因子由 FD 仲裁，report 只作 cross-check。
//
// 门：
//   1. 逐分量 analytic（diag+flux）与 FD 一致（实测 ~1e-11，容差 1e-9）；
//   2. 符号仲裁：漏通量 / 翻符号 / 错因子 2 与 FD 的差都远超容差（实测 1e-4 级）；
//   3. 退化：∇ρ = 0 ⇒ 通量逐位 0 ⇒ GGA XC 应力逐位 == LDA 对角；
//   4. 对称：∂⊗∂ 的两种乘法顺序给出同一通量（反对称部分机器零）；
//   5. 掩码：A 在真空点已归零 ⇒ 真空梯度不进通量；全零 A ⇒ 纯 LDA 对角；
//   6. 迹等式：Tr σ_xc = (3/Ω)·∂E_xc/∂lnΩ（体变 FD 交叉）；
//   7. 归约：P ≥ 2 时本地部分和与全局值显著不同（缺 allreduce 的直接指纹）；
//   8. 守卫：BAD_SHAPE/BAD_VALUE 在任何写入前返回，输出不被零桩污染；
//   9. 内存：热路径零堆分配、重复调用逐位一致。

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
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/stress.h"

namespace {

//: 对 numpy 解析转写（只差求和顺序的舍入）。
constexpr double ANALYTIC_TOL = 1e-12;
//: 对独立前向 FD（h = 1e-5，实测 ~1.6e-11）。
constexpr double FINITE_DIFFERENCE_TOL = 1e-9;
//: 符号/因子抗变异指纹：漏通量、翻符号、翻倍与 FD 的差（实测 2.7e-6 … 1.6e-4）。
constexpr double SIGN_FINGERPRINT = 1e-6;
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

struct Golden {
    std::string name;
    std::size_t npt = 0;
    double volume = 0.0;
    double fd_step = 0.0;
    std::vector<double> rho;
    std::vector<double> vxc;
    std::vector<double> vrho;
    std::vector<double> gradient_x;
    std::vector<double> gradient_y;
    std::vector<double> gradient_z;
    std::vector<double> flux_x;
    std::vector<double> flux_y;
    std::vector<double> flux_z;
    double exc_energy = 0.0;
    std::array<double, 6> analytic_diagonal{};
    std::array<double, 6> analytic_flux{};
    std::array<double, 6> analytic_total{};
    std::array<double, 6> fd_xc{};
    double trace_fd_xc = 0.0;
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

bool load_vector(TokenStream& input, std::vector<double>& values) {
    const std::size_t count = input.next_size();
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
    return true;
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
            for (int index = 0; index < 3; ++index) {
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
        } else if (key == "rho_slab") {
            load_vector(input, golden.rho);
        } else if (key == "vxc_slab") {
            load_vector(input, golden.vxc);
        } else if (key == "vrho_slab") {
            load_vector(input, golden.vrho);
        } else if (key == "gradient_x") {
            load_vector(input, golden.gradient_x);
        } else if (key == "gradient_y") {
            load_vector(input, golden.gradient_y);
        } else if (key == "gradient_z") {
            load_vector(input, golden.gradient_z);
        } else if (key == "flux_x") {
            load_vector(input, golden.flux_x);
        } else if (key == "flux_y") {
            load_vector(input, golden.flux_y);
        } else if (key == "flux_z") {
            load_vector(input, golden.flux_z);
        } else if (key == "exc_energy") {
            golden.exc_energy = input.next_double();
        } else if (key == "analytic_diagonal" || key == "analytic_flux" ||
                   key == "analytic_total" || key == "fd_xc") {
            input.next_size();
            std::array<double, 6>& target = key == "analytic_diagonal" ? golden.analytic_diagonal
                                            : key == "analytic_flux"   ? golden.analytic_flux
                                            : key == "analytic_total"  ? golden.analytic_total
                                                                       : golden.fd_xc;
            for (double& value : target) {
                value = input.next_double();
            }
        } else if (key == "trace_fd_xc") {
            golden.trace_fd_xc = input.next_double();
        } else {
            return false;
        }
    }
    return golden.npt == golden.rho.size() && golden.npt == golden.vxc.size() &&
           golden.npt == golden.vrho.size() && golden.npt == golden.gradient_x.size() &&
           golden.npt == golden.flux_x.size() && golden.npt == golden.gradient_y.size() &&
           golden.npt == golden.flux_y.size() && golden.npt == golden.gradient_z.size() &&
           golden.npt == golden.flux_z.size();
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress_gga/" + name + ".txt";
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
                                    const BlockSlice& slice) {
    std::array<double, 7> output{};
    output[6] = WRITE_SENTINEL;
    const adm::StressStatus status = adm::calc_stress_xc(
        cd, golden.exc_energy, slab_of(golden.vxc, slice), slab_of(golden.rho, slice),
        golden.volume, golden.npt, std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], WRITE_SENTINEL) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6>
call_flux(const adm::CommunicationDomain& cd, const Golden& golden, const BlockSlice& slice,
          const std::vector<double>& flux_x, const std::vector<double>& flux_y,
          const std::vector<double>& flux_z, const std::vector<double>& gradient_x,
          const std::vector<double>& gradient_y, const std::vector<double>& gradient_z) {
    std::array<double, 7> output{};
    output[6] = WRITE_SENTINEL;
    const adm::StressStatus status = adm::calc_stress_gga_flux(
        cd, slab_of(flux_x, slice), slab_of(flux_y, slice), slab_of(flux_z, slice),
        slab_of(gradient_x, slice), slab_of(gradient_y, slice), slab_of(gradient_z, slice),
        golden.volume, golden.npt, std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], WRITE_SENTINEL) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_flux_golden(const adm::CommunicationDomain& cd, const Golden& golden,
                                       const BlockSlice& slice) {
    return call_flux(cd, golden, slice, golden.flux_x, golden.flux_y, golden.flux_z,
                     golden.gradient_x, golden.gradient_y, golden.gradient_z);
}

void expect_close(std::span<const double> actual, const std::array<double, 6>& expected,
                  double tolerance, const std::string& label) {
    for (std::size_t component = 0; component < 6; ++component) {
        const double scale = std::max(1.0, std::abs(expected[component]));
        EXPECT_NEAR(actual[component], expected[component], tolerance * scale)
            << label << " component=" << component;
    }
}

// --- 门 1：逐分量 analytic（对角+通量）对 Python FD / numpy 解析 -----------------------------
class GgaStressGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(GgaStressGoldenTest, MatchesAnalyticFluxAndFiniteDifference) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准缺失或格式错：" << name;
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

    const std::array<double, 6> diagonal = call_diagonal(cd, golden, slice);
    expect_close(diagonal, golden.analytic_diagonal, ANALYTIC_TOL, name + "/diagonal");

    const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);
    expect_close(flux, golden.analytic_flux, ANALYTIC_TOL, name + "/flux");

    std::array<double, 6> total{};
    for (std::size_t component = 0; component < 6; ++component) {
        total[component] = diagonal[component] + flux[component];
    }
    expect_close(total, golden.fd_xc, FINITE_DIFFERENCE_TOL, name + "/fd");

    // 迹等式：Tr σ_xc = (3/Ω)∂E_xc/∂lnΩ（体变 FD 交叉）。
    const double trace = total[0] + total[1] + total[2];
    EXPECT_NEAR(trace, golden.trace_fd_xc, FINITE_DIFFERENCE_TOL * std::max(1.0, std::abs(trace)))
        << name << "：迹等式 vs 体变 FD";
}

INSTANTIATE_TEST_SUITE_P(Golden, GgaStressGoldenTest,
                         ::testing::Values("pbe_isotropic", "pbe_anisotropic", "pbe_uniform"));

// --- 门 2：符号/因子 FD 仲裁（先用负号实现，FD 唯一选中它）----------------------------------
TEST(GgaStressSignTest, FluxSignIsPinnedByFiniteDifference) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"pbe_isotropic", "pbe_anisotropic"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
        const std::array<double, 6> diagonal = call_diagonal(cd, golden, slice);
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
        EXPECT_GT(doubled, SIGN_FINGERPRINT) << name << "：错因子 2 必须被 FD 拒绝";
        // 非对角通量非零（非「两边都零」的空断言；立方对称用例的非对角本就应为 0）。
        if (std::string(name) == "pbe_anisotropic") {
            EXPECT_GT(std::abs(flux[3]) + std::abs(flux[4]) + std::abs(flux[5]), 1e-7)
                << name << "：各向异性用例非对角通量必须非零";
        }
    }
}

// --- 门 2b：U8 —— 对角项必须喂**完整** GGA v_xc = vrho − ∇·A（不是仅 vrho）---------------
TEST(GgaStressU8Test, DiagonalMustUseFullGgaPotential) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("pbe_anisotropic"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
    const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);

    // 错口径：只用 vrho（漏掉通量散度 −∇·A）做 ∫v·ρ。
    std::array<double, 7> output{};
    ASSERT_EQ(adm::calc_stress_xc(cd, golden.exc_energy, slab_of(golden.vrho, slice),
                                  slab_of(golden.rho, slice), golden.volume, golden.npt,
                                  std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    double deviation = 0.0;
    for (std::size_t component = 0; component < 3; ++component) {
        deviation = std::max(
            deviation, std::abs(output[component] + flux[component] - golden.fd_xc[component]));
    }
    EXPECT_GT(deviation, SIGN_FINGERPRINT)
        << "对角项若用 vrho（而非完整 v_xc = vrho − ∇·A）必被 FD 拒绝";
}

// --- 门 3：∇ρ = 0 退化 ⇒ 通量逐位 0 ⇒ GGA XC 应力逐位 == LDA 对角 ---------------------------
TEST(GgaStressDegenerateTest, ZeroGradientIsBitwiseLda) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("pbe_uniform"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
    const std::array<double, 6> diagonal = call_diagonal(cd, golden, slice);
    const std::array<double, 6> flux = call_flux_golden(cd, golden, slice);
    for (const double value : flux) {
        EXPECT_EQ(value, 0.0) << "均匀气：通量必须逐位为 0";
    }
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(diagonal[component] + flux[component], diagonal[component])
            << "退化后 GGA XC 应力必须逐位等于 LDA 对角 component=" << component;
    }

    // 独立构造：∇ρ 非零但 A ≡ 0（全被占据掩码归零）⇒ 通量逐位 0。
    std::vector<double> zero_flux(golden.npt, 0.0);
    const std::array<double, 6> masked =
        call_flux(cd, golden, slice, zero_flux, zero_flux, zero_flux, golden.gradient_x,
                  golden.gradient_y, golden.gradient_z);
    for (const double value : masked) {
        EXPECT_EQ(value, 0.0) << "A ≡ 0：真空通量逐位 0（不读取被掩码点的梯度）";
    }
}

// --- 门 4：对称性（两种乘法顺序同一通量；反对称部分机器零）-----------------------------------
TEST(GgaStressSymmetryTest, FluxTensorIsSymmetric) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("pbe_anisotropic"), golden));
    // 全局数组（每个 rank 都有完整 golden）：对比 A_i·∂_jρ 与 A_j·∂_iρ 的两种求和顺序。
    for (const std::array<std::size_t, 2>& pair :
         {std::array<std::size_t, 2>{0, 1}, std::array<std::size_t, 2>{0, 2},
          std::array<std::size_t, 2>{1, 2}}) {
        const std::vector<double>& first_flux =
            pair[0] == 0 ? golden.flux_x : (pair[0] == 1 ? golden.flux_y : golden.flux_z);
        const std::vector<double>& second_flux =
            pair[1] == 0 ? golden.flux_x : (pair[1] == 1 ? golden.flux_y : golden.flux_z);
        const std::vector<double>& first_gradient =
            pair[0] == 0 ? golden.gradient_x
                         : (pair[0] == 1 ? golden.gradient_y : golden.gradient_z);
        const std::vector<double>& second_gradient =
            pair[1] == 0 ? golden.gradient_x
                         : (pair[1] == 1 ? golden.gradient_y : golden.gradient_z);
        double forward = 0.0;
        double backward = 0.0;
        for (std::size_t index = 0; index < golden.npt; ++index) {
            forward += first_flux[index] * second_gradient[index];
            backward += second_flux[index] * first_gradient[index];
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

// --- 门 5：掩码域复用（A 已按占据掩码归零 ⇒ 真空梯度不进通量；全零 A ⇒ 纯 LDA）------------
TEST(GgaStressMaskTest, MaskedFluxPointsLeaveOnlyOccupiedContribution) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("pbe_anisotropic"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

    // 人造真空：每 3 个点把 A 置 0（梯度保留非零），通量只能取未掩码点的和。
    std::vector<double> masked_x = golden.flux_x;
    std::vector<double> masked_y = golden.flux_y;
    std::vector<double> masked_z = golden.flux_z;
    for (std::size_t index = 0; index < golden.npt; index += 3) {
        masked_x[index] = 0.0;
        masked_y[index] = 0.0;
        masked_z[index] = 0.0;
    }
    const std::array<double, 6> masked =
        call_flux(cd, golden, slice, masked_x, masked_y, masked_z, golden.gradient_x,
                  golden.gradient_y, golden.gradient_z);
    std::array<double, 6> expected{};
    for (std::size_t index = 0; index < golden.npt; ++index) {
        expected[0] += masked_x[index] * golden.gradient_x[index];
        expected[1] += masked_y[index] * golden.gradient_y[index];
        expected[2] += masked_z[index] * golden.gradient_z[index];
        expected[3] += masked_y[index] * golden.gradient_z[index];
        expected[4] += masked_x[index] * golden.gradient_z[index];
        expected[5] += masked_x[index] * golden.gradient_y[index];
    }
    for (double& value : expected) {
        value *= -1.0 / static_cast<double>(golden.npt);
    }
    expect_close(std::span<const double>(masked.data(), 6), expected, ANALYTIC_TOL, "masked");

    // 非空断言：掩码确实把结果改变到可观测的量级（不是「两边都零」）。
    const std::array<double, 6> unmasked = call_flux_golden(cd, golden, slice);
    double change = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        change = std::max(change, std::abs(unmasked[component] - masked[component]));
    }
    EXPECT_GT(change, SIGN_FINGERPRINT) << "掩码点贡献必须可观测，否则门无效";

    // 全掩掉 = 纯 LDA 对角：GGA XC 应力逐位等于 calc_stress_xc。
    std::vector<double> zero(golden.npt, 0.0);
    const std::array<double, 6> all_masked =
        call_flux(cd, golden, slice, zero, zero, zero, golden.gradient_x, golden.gradient_y,
                  golden.gradient_z);
    const std::array<double, 6> diagonal = call_diagonal(cd, golden, slice);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(diagonal[component] + all_masked[component], diagonal[component])
            << "全掩掉必须退化为纯 LDA 对角 component=" << component;
    }
}

// --- 门 6：归约（本地部分和 vs 全局值；缺 allreduce 在 P ≥ 2 被抓）-------------------------
TEST(GgaStressReductionTest, GlobalReductionIsObservable) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("pbe_anisotropic"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());
    const std::array<double, 6> global = call_flux_golden(cd, golden, slice);

    std::array<double, 6> local_only{};
    for (std::size_t index = slice.start; index < slice.stop; ++index) {
        local_only[0] += golden.flux_x[index] * golden.gradient_x[index];
        local_only[1] += golden.flux_y[index] * golden.gradient_y[index];
        local_only[2] += golden.flux_z[index] * golden.gradient_z[index];
        local_only[3] += golden.flux_y[index] * golden.gradient_z[index];
        local_only[4] += golden.flux_x[index] * golden.gradient_z[index];
        local_only[5] += golden.flux_x[index] * golden.gradient_y[index];
    }
    for (double& value : local_only) {
        value *= -1.0 / static_cast<double>(golden.npt);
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

// --- 门 7：守卫（ADR-0027 禁则 5：任何写入前返回，输出不被零桩污染）-------------------------
TEST(GgaStressGuardTest, BadInputsLeaveOutputUntouched) {
    const adm::CommunicationDomain cd;
    const std::array<double, 6> stress_sentinel{WRITE_SENTINEL, WRITE_SENTINEL, WRITE_SENTINEL,
                                                WRITE_SENTINEL, WRITE_SENTINEL, WRITE_SENTINEL};
    std::array<double, 6> stress = stress_sentinel;
    const std::array<double, 1> one{1.0};
    const std::array<double, 2> two{1.0, 0.5};
    const std::array<double, 1> nan_value{std::numeric_limits<double>::quiet_NaN()};
    std::array<double, 5> short_output{};

    // 形状守卫：stress_6 不是 6。
    EXPECT_EQ(adm::calc_stress_gga_flux(cd, one, one, one, one, one, one, 8.0, 1,
                                        std::span<double>(short_output.data(), 5)),
              adm::StressStatus::BAD_SHAPE);
    // 形状守卫：分量 slab 长度不一致。
    EXPECT_EQ(adm::calc_stress_gga_flux(cd, two, one, one, one, one, one, 8.0, 2,
                                        std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_SHAPE);
    // 数值守卫：体积非正 / npt = 0。
    EXPECT_EQ(adm::calc_stress_gga_flux(cd, one, one, one, one, one, one, -1.0, 1,
                                        std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_gga_flux(cd, one, one, one, one, one, one, 8.0, 0,
                                        std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_VALUE);
    // 数值守卫：输入非有限。各 rank 持有同一份 1 点输入，均在 allreduce 前返回（无死锁）。
    EXPECT_EQ(adm::calc_stress_gga_flux(cd, nan_value, one, one, one, one, one, 8.0, 1,
                                        std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_VALUE);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(stress[component], stress_sentinel[component])
            << "出错时 stress_6 不得被修改 component=" << component;
    }

    // 空 slab 是合法退化：仍参与归约，结果 0。
    std::array<double, 6> empty_output{};
    EXPECT_EQ(adm::calc_stress_gga_flux(cd, std::span<const double>{}, std::span<const double>{},
                                        std::span<const double>{}, std::span<const double>{},
                                        std::span<const double>{}, std::span<const double>{}, 8.0,
                                        1, std::span<double>(empty_output.data(), 6)),
              adm::StressStatus::OK);
    for (const double value : empty_output) {
        EXPECT_EQ(value, 0.0);
    }
}

// --- 门 8：零热路径分配 + 重复调用逐位一致 ---------------------------------------------------
TEST(GgaStressMemoryTest, ZeroAllocationAndDeterministic) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("pbe_anisotropic"), golden));
    const BlockSlice slice = block_slice(golden.npt, cd.rank(), cd.size());

    std::array<double, 6> first{};
    std::array<double, 6> second{};
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        first = call_flux_golden(cd, golden, slice);
        second = call_flux_golden(cd, golden, slice);
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "通量核热路径不得分配内存（ADR-0019）";
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(first[component], second[component]) << "重复调用必须逐位一致";
    }
}

} // namespace
