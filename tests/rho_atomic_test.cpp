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
#include <span>
#include <string>
#include <vector>

#include "abk/scf/bessel.h"
#include "abk/scf/potential.h"
#include "abk/scf/rho.h"
#include "abk/scf/structure_factor.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python golden 的判据：径向和的求和序与 numpy BLAS dot 不同（~1e-15 相对），非逐位。
constexpr double GOLDEN_TOL = 1e-12;
//: 独立解析 oracle（本文件自写的 sin(x)/x）对内核中间量的判据，只剩 j₀ 求值舍入。
constexpr double ANALYTIC_TOL = 1e-12;
//: UPF 文件保证 Σ rhoatom·rab ≈ z_valence（离散网格，实测残差 ~1e-6 相对量级）。
constexpr double UPF_CHARGE_TOL = 1e-5;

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

// --- golden 数据（tools/gen_rho_from_atomic_golden.py 生成，%.17g 落盘）--------------------
// 参考是 Python 串行 `abk.scf.density.calc_rho_from_atomic`（真实 Si/H UPF 的 PP_RHOATOM）。
struct Golden {
    std::size_t natom = 0;
    double volume = 0.0;
    double z_valence = 0.0;
    double radial_charge = 0.0;
    std::vector<double> atom_positions; // [3*natom]
    std::size_t nmesh = 0;
    std::vector<double> grid_radius;  // [nmesh] Bohr
    std::vector<double> grid_weights; // [nmesh] Bohr（rab）
    std::vector<double> rhoatom;      // [nmesh] Bohr⁻¹（4πr²ρ）
    std::size_t npt = 0;
    std::vector<double> g_cart;            // [3*npt] Bohr⁻¹
    std::vector<double> g_norm;            // [npt] Bohr⁻¹
    std::vector<Complex> structure_factor; // [npt]
    std::vector<Complex> rho_g;            // [npt] Bohr⁻³
};

std::string golden_path(const char* name) {
    return std::string(ABK_TEST_DATA_DIR) + "/rho_atomic/" + name + ".txt";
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
            } else if (key == "radial_charge") {
                golden.radial_charge = read_double();
            } else if (key == "atom_positions") {
                golden.atom_positions = read_double_list(golden.natom * 3);
            } else if (key == "nmesh") {
                golden.nmesh = read_size();
            } else if (key == "grid_radius") {
                golden.grid_radius = read_double_list(golden.nmesh);
            } else if (key == "grid_weights") {
                golden.grid_weights = read_double_list(golden.nmesh);
            } else if (key == "rhoatom") {
                golden.rhoatom = read_double_list(golden.nmesh);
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
           golden.grid_weights.size() == golden.nmesh && golden.rhoatom.size() == golden.nmesh &&
           golden.g_cart.size() == golden.npt * 3 && golden.g_norm.size() == golden.npt &&
           golden.structure_factor.size() == golden.npt && golden.rho_g.size() == golden.npt;
}

const Golden& golden_case(const char* name) {
    static Golden diamond_golden;
    static Golden cubic_golden;
    static bool loaded_diamond = load_golden(golden_path("si_diamond"), diamond_golden);
    static bool loaded_cubic = load_golden(golden_path("h_cubic"), cubic_golden);
    static Golden empty;
    if (std::string(name) == "si_diamond") {
        return loaded_diamond ? diamond_golden : empty;
    }
    return loaded_cubic ? cubic_golden : empty;
}

// --- 调用封装：两条 scratch 由调用方持有（可观察中间量）。std::vector 只作容器，内核不分配 -----
void rho_atomic_call(std::span<const double> g_norm, std::span<const Complex> structure_factor,
                     std::span<const double> grid_radius, std::span<const double> grid_weights,
                     std::span<const double> rhoatom, double volume, std::vector<double>& integrand,
                     std::vector<double>& radial_sum, std::span<Complex> rho_g) {
    abk::calc_rho_from_atomic(g_norm, structure_factor, grid_radius, grid_weights, rhoatom, volume,
                              std::span<double>(integrand.data(), integrand.size()),
                              std::span<double>(radial_sum.data(), radial_sum.size()), rho_g);
}

void golden_call(const Golden& golden, std::vector<double>& integrand,
                 std::vector<double>& radial_sum, std::span<Complex> rho_g) {
    rho_atomic_call(golden.g_norm, golden.structure_factor, golden.grid_radius, golden.grid_weights,
                    golden.rhoatom, golden.volume, integrand, radial_sum, rho_g);
}

// 独立解析 j₀（不复用 bessel 内核与标准库球贝塞尔）：sin(x)/x，x=0 取解析极限 1。
double bessel_zero(double argument) {
    if (argument == 0.0) {
        return 1.0;
    }
    return std::sin(argument) / argument;
}

// 测试侧独立参考（不复用被测内核与 bessel）：按定义逐项求和，用 bessel_zero 独立求值。
double radial_reference(std::span<const double> rhoatom, std::span<const double> grid_radius,
                        std::span<const double> grid_weights, double g_norm_value) {
    double accumulator = 0.0;
    for (std::size_t index = 0; index < grid_radius.size(); ++index) {
        accumulator +=
            rhoatom[index] * grid_weights[index] * bessel_zero(g_norm_value * grid_radius[index]);
    }
    return accumulator;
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

// 解析参考整条谱：oracle_radial[norm_index] = Σ rhoatom·rab·j₀(G·r)。
std::vector<double> radial_reference_spectrum(const Golden& golden) {
    std::vector<double> values(golden.npt);
    for (std::size_t norm_index = 0; norm_index < golden.npt; ++norm_index) {
        values[norm_index] = radial_reference(golden.rhoatom, golden.grid_radius,
                                              golden.grid_weights, golden.g_norm[norm_index]);
    }
    return values;
}

// --- 硬门 1：C++ == Python（真实 UPF Si 金刚石 + H 简立方，含 G=0）---------------------------
void check_python_reference(const char* name) {
    const Golden& golden = golden_case(name);
    ASSERT_TRUE((golden.npt > 0)) << "基准文件缺失或格式错：" << name;
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, integrand, radial_sum, std::span<Complex>(actual));

    double largest = 0.0;
    const double ratio = tolerance_ratio(actual, golden.rho_g, GOLDEN_TOL, largest);
    EXPECT_LE(ratio, 1.0) << name << "：最大绝对偏差 " << largest;
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_TRUE(std::isfinite(actual[ig].real())) << name << " ig=" << ig;
        EXPECT_TRUE(std::isfinite(actual[ig].imag())) << name << " ig=" << ig;
    }
}

TEST(RhoAtomicTest, MatchesPythonReference) {
    check_python_reference("si_diamond");
    check_python_reference("h_cubic");
}

// --- 硬门 2：G=0 电荷归一化（ρ(0)·Ω == Σ rhoatom·rab·natom，S(0)=natom，无显式覆盖）---------
TEST(RhoAtomicTest, G0ChargeNormalization) {
    for (const char* name : {"si_diamond", "h_cubic"}) {
        const Golden& golden = golden_case(name);
        ASSERT_TRUE((golden.npt > 0)) << name;
        // UPF 文件自洽：Σ rhoatom·rab ≈ z_valence（离散网格残差）。
        EXPECT_LE(std::abs(golden.radial_charge - golden.z_valence),
                  UPF_CHARGE_TOL * golden.z_valence)
            << name;

        std::size_t zero_index = golden.npt;
        for (std::size_t ig = 0; ig < golden.npt; ++ig) {
            if (golden.g_norm[ig] == 0.0) {
                zero_index = ig;
                break;
            }
        }
        ASSERT_LT(zero_index, golden.npt) << name << "：基准里没有 G=0";

        std::vector<double> integrand(golden.nmesh);
        std::vector<double> radial_sum(golden.npt);
        std::vector<Complex> actual(golden.npt);
        golden_call(golden, integrand, radial_sum, std::span<Complex>(actual));

        // G=0 无特殊分支：j₀(0)=1、radial_sum(0)=Σ rhoatom·rab、S(0)=natom。
        const double expected_charge = golden.radial_charge * static_cast<double>(golden.natom);
        const Complex zero_charge = actual[zero_index] * golden.volume;
        EXPECT_LE(std::abs(zero_charge.real() - expected_charge), GOLDEN_TOL * expected_charge)
            << name;
        EXPECT_LE(std::abs(zero_charge.imag()), GOLDEN_TOL * expected_charge) << name;
        EXPECT_LE(std::abs(radial_sum[zero_index] - golden.radial_charge),
                  GOLDEN_TOL * golden.radial_charge)
            << name;
    }
}

// --- 硬门 3：积分权重折入 integrand（逐点）+ 独立解析径向 oracle ----------------------------
TEST(RhoAtomicTest, IntegrandWeightFolding) {
    for (const char* name : {"si_diamond", "h_cubic"}) {
        const Golden& golden = golden_case(name);
        ASSERT_TRUE((golden.npt > 0)) << name;
        std::vector<double> integrand(golden.nmesh, 0.0);
        std::vector<double> radial_sum(golden.npt, 0.0);
        std::vector<Complex> actual(golden.npt);
        golden_call(golden, integrand, radial_sum, std::span<Complex>(actual));

        // 权重折入：integrand 逐点 == rhoatom·rab（同一表达式，逐位相同）。
        for (std::size_t k = 0; k < golden.nmesh; ++k) {
            EXPECT_EQ(integrand[k], golden.rhoatom[k] * golden.grid_weights[k])
                << name << " k=" << k;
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
            const double allowance =
                ANALYTIC_TOL * std::abs(oracle_radial[norm_index]) + radial_floor;
            EXPECT_LE(std::abs(radial_sum[norm_index] - oracle_radial[norm_index]), allowance)
                << name << " norm_index=" << norm_index;
            const Complex reference =
                oracle_radial[norm_index] * golden.structure_factor[norm_index] / golden.volume;
            EXPECT_LE(std::abs(actual[norm_index] - reference),
                      ANALYTIC_TOL * std::abs(reference) + ANALYTIC_TOL * output_scale)
                << name << " norm_index=" << norm_index;
        }
    }
}

// --- 硬门 4：/volume 恰一次；S 负相位（对 C++ calc_structure_factor 输出交叉）----------------
TEST(RhoAtomicTest, VolumeOnceAndStructureFactorPhase) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> actual(golden.npt);
    golden_call(golden, integrand, radial_sum, std::span<Complex>(actual));

    // S 由 C++ 负相位内核重算（真实 g_cart 与原子位置），与 golden 的 Python S 交叉。
    std::vector<Complex> structure_factor(golden.npt);
    abk::calc_structure_factor(golden.g_cart, golden.atom_positions,
                               std::span<Complex>(structure_factor));
    double largest = 0.0;
    EXPECT_LE(tolerance_ratio(structure_factor, golden.structure_factor, GOLDEN_TOL, largest), 1.0)
        << "C++ S 与 Python S 偏差 " << largest;

    // 组装 = radial_sum·S/Ω，且 Ω 只出现一次：把体积加倍，结果必须精确减半。
    const double scale = std::max(largest_magnitude(actual), 1e-300);
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        const Complex reference = radial_sum[ig] * structure_factor[ig] / golden.volume;
        EXPECT_LE(std::abs(actual[ig] - reference),
                  ANALYTIC_TOL * std::abs(reference) + ANALYTIC_TOL * scale)
            << "ig=" << ig;
    }
    std::vector<double> doubled_integrand(golden.nmesh);
    std::vector<double> doubled_radial(golden.npt);
    std::vector<Complex> doubled(golden.npt);
    rho_atomic_call(golden.g_norm, structure_factor, golden.grid_radius, golden.grid_weights,
                    golden.rhoatom, 2.0 * golden.volume, doubled_integrand, doubled_radial,
                    std::span<Complex>(doubled));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_LE(std::abs(doubled[ig] - 0.5 * actual[ig]),
                  ANALYTIC_TOL * std::abs(actual[ig]) + ANALYTIC_TOL * scale)
            << "ig=" << ig << "（/Ω 出现次数不为 1）";
    }

    // 负相位：金刚石两原子给出非零虚部；conj(S) 必须给出 conj(ρ_g)（径向和是实数）。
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
    std::vector<double> conjugate_integrand(golden.nmesh);
    std::vector<double> conjugate_radial(golden.npt);
    std::vector<Complex> conjugate(golden.npt);
    rho_atomic_call(golden.g_norm, conjugate_factor, golden.grid_radius, golden.grid_weights,
                    golden.rhoatom, golden.volume, conjugate_integrand, conjugate_radial,
                    std::span<Complex>(conjugate));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_LE(std::abs(conjugate[ig] - std::conj(actual[ig])),
                  ANALYTIC_TOL * std::abs(actual[ig]) + ANALYTIC_TOL * scale)
            << "ig=" << ig;
    }
}

// --- 硬门 5：scratch 复用 + poison 完全覆盖 + 尾哨兵 + 重复一致 + 零堆分配 -------------------
TEST(RhoAtomicTest, ScratchReusePoisonSentinel) {
    const Golden& golden = golden_case("si_diamond");
    ASSERT_TRUE((golden.npt > 0));
    std::vector<double> integrand(golden.nmesh);
    std::vector<double> radial_sum(golden.npt);
    std::vector<Complex> first(golden.npt);
    golden_call(golden, integrand, radial_sum, std::span<Complex>(first));

    // poison 两条 scratch（NaN）：内核完全覆盖，结果须与首次逐位相同。
    std::fill(integrand.begin(), integrand.end(), std::numeric_limits<double>::quiet_NaN());
    std::fill(radial_sum.begin(), radial_sum.end(), std::numeric_limits<double>::quiet_NaN());
    std::vector<Complex> second(golden.npt);
    golden_call(golden, integrand, radial_sum, std::span<Complex>(second));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_EQ(first[ig], second[ig]) << "ig=" << ig << "（poison scratch 影响结果）";
    }

    // 零堆分配（物化 (npt, nmesh) 稠密 j₀ 表就做不到）。
    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        golden_call(golden, integrand, radial_sum, std::span<Complex>(second));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不应分配内存（scratch 由调用方复用）";

    // 只写 [0, npt)：多给一个元素，末尾哨兵必须原样保留。
    std::vector<Complex> padded(golden.npt + 1);
    padded[golden.npt] = Complex(123.5, -678.5);
    golden_call(golden, integrand, radial_sum, std::span<Complex>(padded.data(), golden.npt));
    EXPECT_EQ(padded[golden.npt], Complex(123.5, -678.5));
}

// --- 硬门 6：自旋播种复用同核（只换加权 S，任意 complex S，签名不变）-------------------------
TEST(RhoAtomicTest, SpinSeedingReuse) {
    // 单原子（H 简立方）：加权 S(G) ≡ w，故 ρ_w(G) = w·ρ_unit(G)。
    const Golden& hydrogen = golden_case("h_cubic");
    ASSERT_GT(hydrogen.npt, 0U);
    const std::vector<double> spin_weight{0.5};
    std::vector<Complex> weighted_factor(hydrogen.npt);
    abk::calc_structure_factor(hydrogen.g_cart, hydrogen.atom_positions,
                               std::span<Complex>(weighted_factor),
                               std::span<const double>(spin_weight));
    std::vector<double> integrand(hydrogen.nmesh);
    std::vector<double> radial_sum(hydrogen.npt);
    std::vector<Complex> weighted(hydrogen.npt);
    rho_atomic_call(hydrogen.g_norm, weighted_factor, hydrogen.grid_radius, hydrogen.grid_weights,
                    hydrogen.rhoatom, hydrogen.volume, integrand, radial_sum,
                    std::span<Complex>(weighted));
    const double scale = std::max(largest_magnitude(weighted), 1e-300);
    for (std::size_t ig = 0; ig < hydrogen.npt; ++ig) {
        const Complex reference = 0.5 * hydrogen.rho_g[ig];
        EXPECT_LE(std::abs(weighted[ig] - reference),
                  GOLDEN_TOL * std::abs(reference) + GOLDEN_TOL * scale)
            << "ig=" << ig;
    }

    // 两原子磁矩分量 ζ_a = ±1/2（Si 金刚石）：S_ζ 有真实相位，核天然支持。
    const Golden& silicon = golden_case("si_diamond");
    ASSERT_GT(silicon.npt, 0U);
    const std::vector<double> spin_weights{0.5, -0.5};
    std::vector<Complex> magnetic_factor(silicon.npt);
    abk::calc_structure_factor(silicon.g_cart, silicon.atom_positions,
                               std::span<Complex>(magnetic_factor),
                               std::span<const double>(spin_weights));
    std::vector<double> magnetic_integrand(silicon.nmesh);
    std::vector<double> magnetic_radial(silicon.npt);
    std::vector<Complex> magnetic(silicon.npt);
    rho_atomic_call(silicon.g_norm, magnetic_factor, silicon.grid_radius, silicon.grid_weights,
                    silicon.rhoatom, silicon.volume, magnetic_integrand, magnetic_radial,
                    std::span<Complex>(magnetic));
    const std::vector<double> oracle_radial = radial_reference_spectrum(silicon);
    const double magnetic_scale = std::max(largest_magnitude(magnetic), 1e-300);
    for (std::size_t ig = 0; ig < silicon.npt; ++ig) {
        const Complex reference = oracle_radial[ig] * magnetic_factor[ig] / silicon.volume;
        EXPECT_LE(std::abs(magnetic[ig] - reference),
                  ANALYTIC_TOL * std::abs(reference) + ANALYTIC_TOL * magnetic_scale)
            << "ig=" << ig;
    }
}

// --- 硬门 7：空输入退化（npt == 0 / nmesh == 0）安全 ----------------------------------------
TEST(RhoAtomicTest, DegenerateEmpty) {
    const Golden& golden = golden_case("h_cubic");
    ASSERT_TRUE((golden.npt > 0));

    abk::calc_rho_from_atomic(std::span<const double>{}, std::span<const Complex>{},
                              std::span<const double>{}, std::span<const double>{},
                              std::span<const double>{}, golden.volume, std::span<double>{},
                              std::span<double>{}, std::span<Complex>{});

    // nmesh == 0：radial_sum 全零 ⇒ ρ_g 全零且有限（不进入径向求和）。
    std::vector<double> radial_sum(golden.npt, 42.0);
    std::vector<Complex> rho_g(golden.npt, Complex(-1.0, -1.0));
    abk::calc_rho_from_atomic(golden.g_norm, golden.structure_factor, std::span<const double>{},
                              std::span<const double>{}, std::span<const double>{}, golden.volume,
                              std::span<double>{}, std::span<double>(radial_sum),
                              std::span<Complex>(rho_g));
    for (std::size_t ig = 0; ig < golden.npt; ++ig) {
        EXPECT_EQ(radial_sum[ig], 0.0) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(rho_g[ig].real())) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(rho_g[ig].imag())) << "ig=" << ig;
        EXPECT_EQ(rho_g[ig], Complex(0.0, 0.0)) << "ig=" << ig;
    }
}

// --- 硬门 8：尺寸/体积不符即 debug assert 拒（单进程；MPI 下死亡测试不作为门）----------------
TEST(RhoAtomicTest, RejectsWrongSizes) {
    const abk::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "尺寸断言死亡测试固定在单进程";
    }
    const std::size_t point_count = 3;
    const std::size_t grid_count = 4;
    const std::vector<double> g_norm{0.0, 0.5, 1.0};
    const std::vector<Complex> factor(point_count, Complex(1.0, 0.0));
    const std::vector<double> grid_radius{0.1, 0.2, 0.3, 0.4};
    const std::vector<double> grid_weights(grid_count, 0.1);
    const std::vector<double> rhoatom(grid_count, 1.0);
    std::vector<double> integrand(grid_count);
    std::vector<double> radial_sum(point_count);
    std::vector<Complex> rho_g(point_count);

    const auto call =
        [&](std::span<const double> norm_vector, std::span<const Complex> structure_span,
            std::span<const double> weight_vector, std::span<const double> atomic_density,
            double volume, std::span<double> integrand_span, std::span<double> radial_span,
            std::span<Complex> output) {
            abk::calc_rho_from_atomic(norm_vector, structure_span, grid_radius, weight_vector,
                                      atomic_density, volume, integrand_span, radial_span, output);
        };
    const auto weights = std::span<const double>(grid_weights);
    const auto density = std::span<const double>(rhoatom);
    const auto output = std::span<Complex>(rho_g);
    const auto integrand_span = std::span<double>(integrand);
    const auto radial_span = std::span<double>(radial_sum);
    const auto factor_span = std::span<const Complex>(factor);

    // structure_factor / radial_sum / rho_g 与 g_norm 不同长。
    EXPECT_DEATH(call(std::span<const double>(g_norm),
                      std::span<const Complex>(factor).first(point_count - 1), weights, density,
                      10.0, integrand_span, radial_span, output),
                 "");
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span, weights, density, 10.0,
                      integrand_span, std::span<double>(radial_sum).first(point_count - 1), output),
                 "");
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span, weights, density, 10.0,
                      integrand_span, radial_span,
                      std::span<Complex>(rho_g).first(point_count - 1)),
                 "");
    // grid_weights / rhoatom / integrand 与 grid_radius 不同长。
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span,
                      std::span<const double>(grid_weights).first(grid_count - 1), density, 10.0,
                      integrand_span, radial_span, output),
                 "");
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span, weights,
                      std::span<const double>(rhoatom).first(grid_count - 1), 10.0, integrand_span,
                      radial_span, output),
                 "");
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span, weights, density, 10.0,
                      std::span<double>(integrand).first(grid_count - 1), radial_span, output),
                 "");
    // volume ≤ 0。
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span, weights, density, 0.0,
                      integrand_span, radial_span, output),
                 "");
    EXPECT_DEATH(call(std::span<const double>(g_norm), factor_span, weights, density, -1.0,
                      integrand_span, radial_span, output),
                 "");
}

} // namespace
