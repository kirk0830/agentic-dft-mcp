#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <new>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "adm/scf/potential.h"
#include "adm/scf/rho.h"
#include "adm/scf/structure_factor.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python golden 的判据：径向和的求和序与 numpy BLAS dot 不同（~1e-15 相对），非逐位。
constexpr double GOLDEN_TOL = 1e-12;
//: 独立解析 oracle（本文件自写的 sin(x)/x）对内核中间量的判据，只剩 j₀ 求值舍入。
constexpr double ANALYTIC_TOL = 1e-12;

// --- 热路径零分配的旁证（ADR-0019：scratch 全由调用方给，内核不分配）-----------------------
std::atomic<std::size_t> allocation_count{0};
std::atomic<bool> tracking_enabled{false};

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

// --- golden 数据（tools/gen_rho_from_core_golden.py 生成，%.17g 落盘）----------------------
// 参考是 Python 串行 `adm.scf.density.calc_rho_from_core`（真实有芯 Si UPF 的 PP_NLCC 体密度）。
struct Golden {
    std::size_t natom = 0;
    double volume = 0.0;
    double z_valence = 0.0;
    double core_charge = 0.0;
    std::vector<double> atom_positions; // [3*natom]
    std::size_t nmesh = 0;
    std::vector<double> grid_radius;  // [nmesh] Bohr
    std::vector<double> grid_weights; // [nmesh] Bohr（rab）
    std::vector<double> core_radial;  // [nmesh] Bohr⁻³（体密度 ρ_c，不含 4πr²）
    std::size_t npt = 0;
    std::vector<double> g_cart;            // [3*npt] Bohr⁻¹
    std::vector<double> g_norm;            // [npt] Bohr⁻¹
    std::vector<Complex> structure_factor; // [npt]
    std::vector<Complex> rho_g;            // [npt] Bohr⁻³
};

std::string golden_path(const char* name) {
    return std::string(ADM_TEST_DATA_DIR) + "/rho_core/" + name + ".txt";
}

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
            // 实部/虚部分开读：函数实参求值序未指定，不能写成 Complex(read(), read())。
            const double real = read_double();
            const double imaginary = read_double();
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "natom") {
                golden.natom = read_size();
            } else if (key == "volume") {
                golden.volume = read_double();
            } else if (key == "z_valence") {
                golden.z_valence = read_double();
            } else if (key == "core_charge") {
                golden.core_charge = read_double();
            } else if (key == "atom_positions") {
                golden.atom_positions = read_double_list(golden.natom * 3);
            } else if (key == "nmesh") {
                golden.nmesh = read_size();
            } else if (key == "grid_radius") {
                golden.grid_radius = read_double_list(golden.nmesh);
            } else if (key == "grid_weights") {
                golden.grid_weights = read_double_list(golden.nmesh);
            } else if (key == "core_radial") {
                golden.core_radial = read_double_list(golden.nmesh);
            } else if (key == "npt") {
                golden.npt = read_size();
            } else if (key == "g_cart") {
                golden.g_cart = read_double_list(golden.npt * 3);
            } else if (key == "g_norm") {
                golden.g_norm = read_double_list(golden.npt);
            } else if (key == "structure_factor") {
                golden.structure_factor = read_complex_list(golden.npt);
            } else if (key == "rho_g") {
                golden.rho_g = read_complex_list(golden.npt);
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.natom > 0 && golden.nmesh > 0 && golden.npt > 0 &&
           golden.atom_positions.size() == golden.natom * 3 &&
           golden.grid_radius.size() == golden.nmesh &&
           golden.grid_weights.size() == golden.nmesh &&
           golden.core_radial.size() == golden.nmesh && golden.g_cart.size() == golden.npt * 3 &&
           golden.g_norm.size() == golden.npt && golden.structure_factor.size() == golden.npt &&
           golden.rho_g.size() == golden.npt;
}

const Golden& golden_case(const char* name) {
    static Golden silicon_golden;
    static bool loaded_silicon = load_golden(golden_path("si_diamond"), silicon_golden);
    static Golden empty;
    if (std::string(name) == "si_diamond") {
        return loaded_silicon ? silicon_golden : empty;
    }
    return empty;
}

// --- 调用封装：三条 scratch 由调用方持有（可观察中间量）。std::vector 只作容器，内核不分配 ----
void rho_core_call(std::span<const double> g_norm, std::span<const Complex> structure_factor,
                   std::span<const double> grid_radius, std::span<const double> grid_weights,
                   std::span<const double> core_radial, double volume,
                   std::vector<double>& radial_density, std::vector<double>& integrand,
                   std::vector<double>& radial_sum, std::span<Complex> rho_g) {
    adm::calc_rho_from_core(g_norm, structure_factor, grid_radius, grid_weights, core_radial,
                            volume, std::span<double>(radial_density.data(), radial_density.size()),
                            std::span<double>(integrand.data(), integrand.size()),
                            std::span<double>(radial_sum.data(), radial_sum.size()), rho_g);
}

void golden_call(const Golden& golden, std::vector<double>& radial_density,
                 std::vector<double>& integrand, std::vector<double>& radial_sum,
                 std::span<Complex> rho_g) {
    rho_core_call(golden.g_norm, golden.structure_factor, golden.grid_radius, golden.grid_weights,
                  golden.core_radial, golden.volume, radial_density, integrand, radial_sum, rho_g);
}

// 独立解析 j₀（不复用 bessel 内核与标准库球贝塞尔）：sin(x)/x，x=0 取解析极限 1。
double bessel_zero(double argument) {
    if (argument == 0.0) {
        return 1.0;
    }
    return std::sin(argument) / argument;
}

// 体密度 → PP_RHOATOM 约定径向密度 4πr²ρ_c（测试侧独立表达式，不复用被测内核）。
std::vector<double> premultiplied_density(std::span<const double> core_radial,
                                          std::span<const double> grid_radius) {
    constexpr double RADIAL_MEASURE = 4.0 * std::numbers::pi;
    std::vector<double> radial_density(core_radial.size());
    for (std::size_t k = 0; k < core_radial.size(); ++k) {
        radial_density[k] = RADIAL_MEASURE * grid_radius[k] * grid_radius[k] * core_radial[k];
    }
    return radial_density;
}

// 独立解析参考（不复用被测内核与 bessel）：Σ rad_density·rab·j₀(G·r)，rad_density=4πr²ρ_c。
std::vector<double> radial_reference_spectrum(const Golden& golden) {
    const std::vector<double> radial_density =
        premultiplied_density(golden.core_radial, golden.grid_radius);
    std::vector<double> values(golden.npt, 0.0);
    for (std::size_t norm_index = 0; norm_index < golden.npt; ++norm_index) {
        double accumulator = 0.0;
        for (std::size_t k = 0; k < golden.nmesh; ++k) {
            accumulator += radial_density[k] * golden.grid_weights[k] *
                           bessel_zero(golden.g_norm[norm_index] * golden.grid_radius[k]);
        }
        values[norm_index] = accumulator;
    }
    return values;
}

// 有效部分芯电荷 N_eff = Σ 4πr²ρ_c·rab（原始值，禁归一化）。
double effective_core_charge(const Golden& golden) {
    const std::vector<double> radial_density =
        premultiplied_density(golden.core_radial, golden.grid_radius);
    double charge = 0.0;
    for (std::size_t k = 0; k < golden.nmesh; ++k) {
        charge += radial_density[k] * golden.grid_weights[k];
    }
    return charge;
}

double largest_magnitude(std::span<const Complex> values) {
    double maximum = 0.0;
    for (const Complex& value : values) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

// 混合判据「实际偏差 / 允许偏差」的最大值（≤ 1 即全过）；绝对项按量级缩放，避免近零行放水。
double tolerance_ratio(std::span<const Complex> actual, std::span<const Complex> expect,
                       double relative_tolerance, double& largest) {
    largest = 0.0;
    const double scale = std::max(largest_magnitude(expect), 1e-300);
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest = std::max(largest, difference);
        const double allowance =
            relative_tolerance * std::abs(expect[index]) + relative_tolerance * scale;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

// --- 硬门 1：C++ == Python（真实有芯 UPF Si 金刚石 nlcc，含 G=0）-----------------------------
TEST(RhoCoreTest, MatchesPythonReference) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0)) << "基准文件缺失或格式错：si_diamond";
    std::vector<double> radial_density(golden.nmesh);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(actual));

    double largest = 0.0;
    const double ratio = tolerance_ratio(actual, golden.rho_g, GOLDEN_TOL, largest);
    EXPECT_LE(ratio, 1.0) << "最大绝对偏差 " << largest;
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_TRUE(std::isfinite(actual[ig].real())) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(actual[ig].imag())) << "ig=" << ig;
    }
}

// --- 硬门 2：G=0 芯电荷 = N_eff·natom，**不归一化**（N_eff 是赝势设计值，≠ z_valence）--------
TEST(RhoCoreTest, G0CoreChargeNotNormalized) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    // 原始有效芯电荷（Si TM 约 1.6976），既不是 z_valence 也不是 1。
    const double core_charge = effective_core_charge(golden);
    EXPECT_DOUBLE_EQ(core_charge, golden.core_charge) << "golden core_charge 与独立积分不一致";
    EXPECT_GT(core_charge, 1.0);
    EXPECT_LT(core_charge, golden.z_valence) << "Si 有效芯电荷应显著小于 z_valence";

    std::size_t zero_index = golden.npt;
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        if (golden.g_norm[ig] == 0.0) {
            zero_index = ig;
            break;
        }
    }
    ASSERT_LT(zero_index, golden.npt) << "基准里没有 G=0";

    std::vector<double> radial_density(golden.nmesh);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(actual));

    // G=0 无特殊分支：j₀(0)=1、radial_sum(0)=Σ 4πr²ρ_c·rab、S(0)=natom。
    const double expected_charge = core_charge * static_cast<double>(golden.natom);
    const Complex zero_charge = actual[zero_index] * golden.volume;
    EXPECT_LE(std::abs(zero_charge.real() - expected_charge), GOLDEN_TOL * expected_charge);
    EXPECT_LE(std::abs(zero_charge.imag()), GOLDEN_TOL * expected_charge);
    EXPECT_LE(std::abs(radial_sum[zero_index] - core_charge), GOLDEN_TOL * core_charge);

    // 归一化到 z_valence 或 N_eff→1 都会让上式差出量级：显式钉住「没有被缩放」。
    const double normalized_charge = golden.z_valence * static_cast<double>(golden.natom);
    EXPECT_GT(std::abs(zero_charge.real() - normalized_charge), 0.1 * normalized_charge)
        << "ρ_core(0)·Ω 落到 z_valence·natom（芯电荷被归一化）";
    EXPECT_GT(std::abs(zero_charge.real() - static_cast<double>(golden.natom)), 0.1)
        << "芯电荷被缩放到 1";
}

// --- 硬门 3：4πr² 预乘逐点 + 独立解析径向 oracle --------------------------------------------
TEST(RhoCoreTest, FourPiRSquaredPremultiply) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    std::vector<double> radial_density(golden.nmesh, 0.0);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(actual));

    // 预乘是纯算术：radial_density 逐点与 4π·r²·core_radial 完全相同（逐位）。
    constexpr double RADIAL_MEASURE = 4.0 * std::numbers::pi;
    for (std::size_t k = 0; k < golden.nmesh; ++k) {
        EXPECT_EQ(radial_density[k], RADIAL_MEASURE * golden.grid_radius[k] *
                                         golden.grid_radius[k] * golden.core_radial[k])
            << "k=" << k;
    }

    // 独立解析 oracle（bessel_zero）对 radial_sum 与 rho_g 的交叉。
    const std::vector<double> oracle_radial = radial_reference_spectrum(golden);
    double radial_scale = 0.0;
    for (const double value : oracle_radial) {
        radial_scale = std::max(radial_scale, std::abs(value));
    }
    const double radial_floor = 1e-8 * radial_scale;
    const double output_scale = std::max(largest_magnitude(actual), 1e-300);
    for (std::size_t norm_index = 0; norm_index < golden.npt; ++norm_index) {
        const double allowance = ANALYTIC_TOL * std::abs(oracle_radial[norm_index]) + radial_floor;
        EXPECT_LE(std::abs(radial_sum[norm_index] - oracle_radial[norm_index]), allowance)
            << "norm_index=" << norm_index;
        const Complex reference =
            oracle_radial[norm_index] * golden.structure_factor[norm_index] / golden.volume;
        EXPECT_LE(std::abs(actual[norm_index] - reference),
                  ANALYTIC_TOL * std::abs(reference) + ANALYTIC_TOL * output_scale)
            << "norm_index=" << norm_index;
    }
}

// --- 硬门 4：同构委托门（6c == 直接调 6b，rhoatom=4πr²ρ_c，逐位）-----------------------------
TEST(RhoCoreTest, DelegatesToAtomic) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    std::vector<double> radial_density(golden.nmesh);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(actual));

    // 直接走 6b：rhoatom 就用本核产出的 radial_density（同输入、同委托路径 ⇒ 逐位相同）。
    std::vector<double> atomic_integrand(golden.nmesh);
    std::vector<double> atomic_radial(golden.npt);
    std::vector<Complex> atomic(golden.npt);
    adm::calc_rho_from_atomic(golden.g_norm, golden.structure_factor, golden.grid_radius,
                              golden.grid_weights, std::span<const double>(radial_density),
                              golden.volume, std::span<double>(atomic_integrand),
                              std::span<double>(atomic_radial), std::span<Complex>(atomic));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_EQ(actual[ig], atomic[ig]) << "ig=" << ig << "（6c 不是 6b 的薄包装）";
    }
}

// --- 硬门 5：/volume 恰一次；S 负相位（对 C++ calc_structure_factor 输出交叉）----------------
TEST(RhoCoreTest, VolumeOnceAndStructureFactorPhase) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    std::vector<double> radial_density(golden.nmesh);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(actual));

    // S 由 C++ 负相位内核重算（真实 g_cart 与原子位置），与 golden 的 Python S 交叉。
    std::vector<Complex> structure_factor(golden.npt);
    adm::calc_structure_factor(golden.g_cart, golden.atom_positions,
                               std::span<Complex>(structure_factor));
    double largest = 0.0;
    EXPECT_LE(tolerance_ratio(structure_factor, golden.structure_factor, GOLDEN_TOL, largest), 1.0)
        << "C++ S 与 Python S 偏差 " << largest;

    // 组装 = radial_sum·S/Ω，且 Ω 只出现一次：把体积加倍，结果必须精确减半。
    const double scale = std::max(largest_magnitude(actual), 1e-300);
    std::vector<double> doubled_density(golden.nmesh);
    std::vector<double> doubled_integrand(golden.nmesh);
    std::vector<double> doubled_radial(golden.npt);
    std::vector<Complex> doubled(golden.npt);
    rho_core_call(golden.g_norm, structure_factor, golden.grid_radius, golden.grid_weights,
                  golden.core_radial, 2.0 * golden.volume, doubled_density, doubled_integrand,
                  doubled_radial, std::span<Complex>(doubled));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_LE(std::abs(doubled[ig] - 0.5 * actual[ig]),
                  ANALYTIC_TOL * std::abs(actual[ig]) + ANALYTIC_TOL * scale)
            << "ig=" << ig << "（/Ω 出现次数不为 1）";
    }

    // 负相位：金刚石两原子给出非零虚部；conj(S) 必须给出 conj(ρ_core)（径向和是实数）。
    std::size_t phase_index = golden.npt;
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        if (std::abs(structure_factor[ig].imag()) > 1e-3) {
            phase_index = ig;
            break;
        }
    }
    ASSERT_LT(phase_index, golden.npt) << "没有带相位的 G，无法钉负相位约定";
    EXPECT_GT(std::abs(actual[phase_index].imag()), 0.0);
    std::vector<Complex> conjugate_factor(golden.npt);
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        conjugate_factor[ig] = std::conj(structure_factor[ig]);
    }
    std::vector<double> conjugate_density(golden.nmesh);
    std::vector<double> conjugate_integrand(golden.nmesh);
    std::vector<double> conjugate_radial(golden.npt);
    std::vector<Complex> conjugate(golden.npt);
    rho_core_call(golden.g_norm, conjugate_factor, golden.grid_radius, golden.grid_weights,
                  golden.core_radial, golden.volume, conjugate_density, conjugate_integrand,
                  conjugate_radial, std::span<Complex>(conjugate));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_LE(std::abs(conjugate[ig] - std::conj(actual[ig])),
                  ANALYTIC_TOL * std::abs(actual[ig]) + ANALYTIC_TOL * scale)
            << "ig=" << ig;
    }
}

// --- 硬门 6：scratch 复用 + poison 完全覆盖 + 尾哨兵 + 重复一致 + 零堆分配 -------------------
TEST(RhoCoreTest, ScratchReusePoisonSentinel) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    std::vector<double> radial_density(golden.nmesh);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> first(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(first));

    // poison 三条 scratch（NaN）：内核完全覆盖，结果须与首次逐位相同。
    const double poison_value = std::numeric_limits<double>::quiet_NaN();
    std::fill(radial_density.begin(), radial_density.end(), poison_value);
    std::fill(integrand.begin(), integrand.end(), poison_value);
    std::fill(radial_sum.begin(), radial_sum.end(), poison_value);
    std::vector<Complex> second(golden.npt);
    golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(second));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_EQ(first[ig], second[ig]) << "ig=" << ig << "（poison scratch 影响结果）";
    }

    // 零堆分配（物化 (npt, nmesh) 稠密 j₀ 表就做不到）。
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        golden_call(golden, radial_density, integrand, radial_sum, std::span<Complex>(second));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不应分配内存（scratch 由调用方复用）";

    // 只写 [0, n)：四条数组各多给一个元素，末尾哨兵必须原样保留。
    std::vector<double> padded_density(golden.nmesh + 1, -1.0);
    std::vector<double> padded_integrand(golden.nmesh + 1, -1.0);
    std::vector<double> padded_radial(golden.npt + 1, -1.0);
    std::vector<Complex> padded_rho(golden.npt + 1);
    padded_rho[golden.npt] = Complex(123.5, -678.5);
    adm::calc_rho_from_core(golden.g_norm, golden.structure_factor, golden.grid_radius,
                            golden.grid_weights, golden.core_radial, golden.volume,
                            std::span<double>(padded_density.data(), golden.nmesh),
                            std::span<double>(padded_integrand.data(), golden.nmesh),
                            std::span<double>(padded_radial.data(), golden.npt),
                            std::span<Complex>(padded_rho.data(), golden.npt));
    EXPECT_EQ(padded_density[golden.nmesh], -1.0);
    EXPECT_EQ(padded_integrand[golden.nmesh], -1.0);
    EXPECT_EQ(padded_radial[golden.npt], -1.0);
    EXPECT_EQ(padded_rho[golden.npt], Complex(123.5, -678.5));
}

// --- 硬门 7：无芯（core_radial 全零）⇒ rho_g 全零 -------------------------------------------
TEST(RhoCoreTest, NoCoreZero) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    const std::vector<double> zero_core(golden.nmesh, 0.0);
    std::vector<double> radial_density(golden.nmesh, 42.0);
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> rho_g(golden.npt);
    rho_core_call(golden.g_norm, golden.structure_factor, golden.grid_radius, golden.grid_weights,
                  std::span<const double>(zero_core), golden.volume, radial_density, integrand,
                  radial_sum, std::span<Complex>(rho_g));
    for (std::size_t k = 0; k < golden.nmesh; ++k) {
        EXPECT_EQ(radial_density[k], 0.0) << "k=" << k;
    }
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_EQ(rho_g[ig], Complex(0.0, 0.0)) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(radial_sum[ig])) << "ig=" << ig;
    }
}

// --- 硬门 8：空输入退化（npt == 0 / nmesh == 0）安全 ----------------------------------------
TEST(RhoCoreTest, DegenerateEmpty) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));

    adm::calc_rho_from_core(std::span<const double>{}, std::span<const Complex>{},
                            std::span<const double>{}, std::span<const double>{},
                            std::span<const double>{}, golden.volume, std::span<double>{},
                            std::span<double>{}, std::span<double>{}, std::span<Complex>{});

    // nmesh == 0：radial_sum 全零 ⇒ ρ_core 全零且有限（不进入径向求和）。
    std::vector<double> radial_sum(golden.npt, 42.0);
    std::vector<Complex> rho_g(golden.npt, Complex(-1.0, -1.0));
    adm::calc_rho_from_core(golden.g_norm, golden.structure_factor, std::span<const double>{},
                            std::span<const double>{}, std::span<const double>{}, golden.volume,
                            std::span<double>{}, std::span<double>{}, std::span<double>(radial_sum),
                            std::span<Complex>(rho_g));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_EQ(radial_sum[ig], 0.0) << "ig=" << ig;
        EXPECT_EQ(rho_g[ig], Complex(0.0, 0.0)) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(rho_g[ig].real())) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(rho_g[ig].imag())) << "ig=" << ig;
    }
}

// --- 硬门 9：尺寸/体积不符即 debug assert 拒（单进程；MPI 下死亡测试不作为门）----------------
TEST(RhoCoreTest, RejectsWrongSizes) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "尺寸断言死亡测试固定在单进程";
    }
    const std::size_t point_count = 3;
    const std::size_t grid_count = 4;
    const std::vector<double> g_norm{0.0, 0.5, 1.0};
    const std::vector<Complex> factor(point_count, Complex(1.0, 0.0));
    const std::vector<double> grid_radius{0.1, 0.2, 0.3, 0.4};
    const std::vector<double> grid_weights(grid_count, 0.1);
    const std::vector<double> core_radial(grid_count, 1.0);
    std::vector<double> radial_density(grid_count);
    std::vector<double> integrand(grid_count);
    std::vector<double> radial_sum(point_count);
    std::vector<Complex> rho_g(point_count);

    const auto call = [&](std::span<const double> norm_vector, std::span<const Complex> factor_span,
                          std::span<const double> weight_vector, std::span<const double> core_span,
                          double volume, std::span<double> density_span,
                          std::span<double> integrand_span, std::span<double> radial_span,
                          std::span<Complex> output) {
        adm::calc_rho_from_core(norm_vector, factor_span, grid_radius, weight_vector, core_span,
                                volume, density_span, integrand_span, radial_span, output);
    };
    const auto norm_span = std::span<const double>(g_norm);
    const auto factor_span = std::span<const Complex>(factor);
    const auto weights = std::span<const double>(grid_weights);
    const auto core = std::span<const double>(core_radial);
    const auto density = std::span<double>(radial_density);
    const auto integrand_span = std::span<double>(integrand);
    const auto radial_span = std::span<double>(radial_sum);
    const auto output = std::span<Complex>(rho_g);

    // structure_factor / radial_sum / rho_g 与 g_norm 不同长。
    EXPECT_DEATH(call(norm_span, std::span<const Complex>(factor).first(point_count - 1), weights,
                      core, 10.0, density, integrand_span, radial_span, output),
                 "");
    EXPECT_DEATH(call(norm_span, factor_span, weights, core, 10.0, density, integrand_span,
                      std::span<double>(radial_sum).first(point_count - 1), output),
                 "");
    EXPECT_DEATH(call(norm_span, factor_span, weights, core, 10.0, density, integrand_span,
                      radial_span, std::span<Complex>(rho_g).first(point_count - 1)),
                 "");
    // grid_weights / core_radial / radial_density / integrand 与 grid_radius 不同长。
    EXPECT_DEATH(call(norm_span, factor_span,
                      std::span<const double>(grid_weights).first(grid_count - 1), core, 10.0,
                      density, integrand_span, radial_span, output),
                 "");
    EXPECT_DEATH(call(norm_span, factor_span, weights,
                      std::span<const double>(core_radial).first(grid_count - 1), 10.0, density,
                      integrand_span, radial_span, output),
                 "");
    EXPECT_DEATH(call(norm_span, factor_span, weights, core, 10.0,
                      std::span<double>(radial_density).first(grid_count - 1), integrand_span,
                      radial_span, output),
                 "");
    EXPECT_DEATH(call(norm_span, factor_span, weights, core, 10.0, density,
                      std::span<double>(integrand).first(grid_count - 1), radial_span, output),
                 "");
    // volume ≤ 0。
    EXPECT_DEATH(call(norm_span, factor_span, weights, core, 0.0, density, integrand_span,
                      radial_span, output),
                 "");
    EXPECT_DEATH(call(norm_span, factor_span, weights, core, -1.0, density, integrand_span,
                      radial_span, output),
                 "");
}

} // namespace
