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

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/potential.h"

#include "allocation_probe.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python golden 的判据（参考的 numpy 成对求和 + BLAS dot 与本实现的顺序求和不同，非逐位）。
//: 纯相对不够：golden 里有一批 |vloc| 极小（< 1e-6，最小 2.32e-18）的对称禁戒 G，它们的绝对
//: 允许偏差会是 1e-30 量级（低于 double 的物理残差下界 ⇒ 不可达）。故按本文件的量级归一：
//: 允许偏差 = GOLDEN_TOL·|期望值| + vloc_floor（见 check_golden_case：按 G=0 对消前量级
//: 推出的绝对底，与 potential_grid_test 的 max|Δ|/max(1,max|expect|) 同一 house norm）。
constexpr double GOLDEN_TOL = 1e-12;
//: 解析参考（G=0 的 α_Z、单位权重装配、erf 尾对消）判据：与内核同表达式、序也相同，只剩舍入。
constexpr double ANALYTIC_TOL = 1e-13;
//: 「erf 参数只是数值技巧」的判据：a=1 与 a=2 的短程化积分差 = 两者解析尾之差 + **UPF 网格的
//: 离散求积残差**（不是零；实测 ~1e-12 相对）。真实的实现错误（漏加回、符号错、1/4 因子错）
//: 是 O(1) 量级的差异，故 1e-10 足够严。
constexpr double TRICK_TOL = 1e-10;
//: 合成库仑网格（V = −Z/r）上的判据：瓶颈是**离散求积残差**（一阶，20000 点实测 ~1e-7 相对），
//: 不是实现精度；漏加回 / 符号错 / exp 因子错都是 O(1) 差异。
constexpr double QUADRATURE_TOL = 1e-5;

// --- golden 数据（tools/gen_vloc_golden.py 生成，%.17g 落盘）---------------------------------
// 参考是 Python 串行 `adm.scf.potential.calc_vloc`（wave-1 Si UPF 的真实 PP_LOCAL）。
struct GoldenRank {
    std::size_t ng = 0;
    std::vector<double> g_squared;         // [ng]
    std::vector<Complex> structure_factor; // [ng]
    std::vector<Complex> vloc_g;           // [ng]
};

struct Golden {
    std::size_t nrank = 0;
    std::size_t natom = 0;
    double cell[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double cutoff = 0.0;
    std::vector<double> atom_positions; // [3*natom]
    double volume = 0.0;
    double valence_charge = 0.0;
    std::size_t nmesh = 0;
    std::vector<double> grid_radius;  // [nmesh] Bohr
    std::vector<double> grid_weights; // [nmesh] Bohr（rab）
    std::vector<double> local_radial; // [nmesh] Hartree
    std::vector<GoldenRank> ranks;
};

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/vloc/" + name + "_p" + std::to_string(nrank) + ".txt";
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
            const double real = read_double();
            const double imaginary = read_double();
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    GoldenRank* current = nullptr;
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "natom") {
                golden.natom = read_size();
            } else if (key == "cell") {
                const std::vector<double> values = read_double_list(9);
                std::copy(values.begin(), values.end(), golden.cell);
            } else if (key == "cutoff") {
                golden.cutoff = read_double();
            } else if (key == "atom_positions") {
                golden.atom_positions = read_double_list(golden.natom * 3);
            } else if (key == "volume") {
                golden.volume = read_double();
            } else if (key == "valence_charge") {
                golden.valence_charge = read_double();
            } else if (key == "nmesh") {
                golden.nmesh = read_size();
            } else if (key == "grid_radius") {
                golden.grid_radius = read_double_list(golden.nmesh);
            } else if (key == "grid_weights") {
                golden.grid_weights = read_double_list(golden.nmesh);
            } else if (key == "local_radial") {
                golden.local_radial = read_double_list(golden.nmesh);
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                current->ng = read_size();
            } else if (key == "g_squared") {
                if (current == nullptr) {
                    return false;
                }
                current->g_squared = read_double_list(read_size());
            } else if (key == "structure_factor") {
                if (current == nullptr) {
                    return false;
                }
                current->structure_factor = read_complex_list(read_size());
            } else if (key == "vloc_g") {
                if (current == nullptr) {
                    return false;
                }
                current->vloc_g = read_complex_list(read_size());
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    if (golden.nrank == 0 || golden.ranks.size() != golden.nrank) {
        return false;
    }
    if (golden.atom_positions.size() != golden.natom * 3) {
        return false;
    }
    if (golden.grid_radius.size() != golden.nmesh || golden.grid_weights.size() != golden.nmesh ||
        golden.local_radial.size() != golden.nmesh) {
        return false;
    }
    for (const GoldenRank& rank : golden.ranks) {
        if (rank.g_squared.size() != rank.ng || rank.structure_factor.size() != rank.ng ||
            rank.vloc_g.size() != rank.ng) {
            return false;
        }
    }
    return true;
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

// --- 被测内核的一次调用（四条 scratch 全部由调用方预分配，ADR-0019）--------------------------
struct Scratch {
    adm::Buffer<double> radial_sum;
    adm::Buffer<double> form_factor;
    adm::Buffer<double> short_range;
    adm::Buffer<double> integrand;

    Scratch(std::size_t local_count, std::size_t grid_size)
        : radial_sum(local_count), form_factor(local_count), short_range(grid_size),
          integrand(grid_size) {}

    std::span<double> radial_span() {
        return std::span<double>(radial_sum.data(), radial_sum.size());
    }
    std::span<double> factor_span() {
        return std::span<double>(form_factor.data(), form_factor.size());
    }
    std::span<double> short_range_span() {
        return std::span<double>(short_range.data(), short_range.size());
    }
    std::span<double> integrand_span() {
        return std::span<double>(integrand.data(), integrand.size());
    }
};

// 一次完整调用：返回 vloc_g；scratch 由调用方持有（可观察内部中间量）。
void vloc_call(const Golden& radial_grid, std::span<const double> g_squared,
               std::span<const Complex> structure_factor, double valence_charge, Scratch& scratch,
               std::span<Complex> vloc_g) {
    adm::calc_vloc(
        g_squared, structure_factor,
        std::span<const double>(radial_grid.grid_radius.data(), radial_grid.grid_radius.size()),
        std::span<const double>(radial_grid.grid_weights.data(), radial_grid.grid_weights.size()),
        std::span<const double>(radial_grid.local_radial.data(), radial_grid.local_radial.size()),
        radial_grid.volume, valence_charge, scratch.radial_span(), scratch.factor_span(),
        scratch.short_range_span(), scratch.integrand_span(), vloc_g);
}

// 测试侧独立参考（不复用被测内核）：form factor 按**定义**逐项求和，用 std::erf 与
// std::sph_bessel 独立求值。error_function_parameter 是短程化 Z·erf(a·r) 的参数 a（内核固定 a =
// 1）。
double reference_form_factor(const Golden& radial_grid, double g_squared, double valence_charge,
                             double error_function_parameter) {
    if (!(g_squared > 0.0)) {
        // G = 0：α_Z = Σ r·(r·V + Z)·rab（不含 erf）。
        double accumulator = 0.0;
        for (std::size_t index = 0; index < radial_grid.nmesh; ++index) {
            const double radius = radial_grid.grid_radius[index];
            accumulator += radius * (radius * radial_grid.local_radial[index] + valence_charge) *
                           radial_grid.grid_weights[index];
        }
        return accumulator;
    }
    const double g_norm = std::sqrt(g_squared);
    double accumulator = 0.0;
    for (std::size_t index = 0; index < radial_grid.nmesh; ++index) {
        const double radius = radial_grid.grid_radius[index];
        const double tail_factor = std::erf(error_function_parameter * radius);
        const double short_range =
            radius * radial_grid.local_radial[index] + valence_charge * tail_factor;
        const double bessel_value = std::sph_bessel(0, g_norm * radius);
        accumulator += short_range * radius * radial_grid.grid_weights[index] * bessel_value;
    }
    // 加回 Z·erf(a·r)/r 的解析 FT：Z·exp(−G²/(4a²))/G²（a = 1 时即 exp(−G²/4)）。
    accumulator -=
        valence_charge *
        std::exp(-0.25 * g_squared / (error_function_parameter * error_function_parameter)) /
        g_squared;
    return accumulator;
}

// 混合判据：|actual − expect| ≤ relative_tolerance·|expect| + absolute_tolerance，返回
// 「实际偏差 / 允许偏差」的最大值（≤ 1 即全过）。
double tolerance_ratio(std::span<const Complex> actual, std::span<const Complex> expect,
                       double relative_tolerance, double absolute_tolerance, double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest = std::max(largest, difference);
        const double allowance = relative_tolerance * std::abs(expect[index]) + absolute_tolerance;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

// --- 硬门 1：C++ == Python（golden P=1/2/4，三斜一般位置 + 真实 Si UPF + 含 G=0）------------
// 每个进程都验证**所有 rank** 的切片：内核是纯局部函数，结果不得依赖本进程的 rank 身份
// （这也顺带证明无通信——没有任何跨 rank 依赖参与结果）。
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    for (std::size_t irank = 0; irank < golden.ranks.size(); ++irank) {
        const GoldenRank& expect = golden.ranks[irank];
        Scratch scratch(expect.ng, golden.nmesh);
        std::vector<Complex> actual(expect.ng);
        vloc_call(golden, std::span<const double>(expect.g_squared.data(), expect.g_squared.size()),
                  std::span<const Complex>(expect.structure_factor.data(),
                                           expect.structure_factor.size()),
                  golden.valence_charge, scratch, std::span<Complex>(actual));
        // 小 |vloc| 点的绝对底不能取「输出量级 × GOLDEN_TOL」：zero_wavevector_only 的唯一
        // 输出就是 G=0 点（S(0)=natom=3，vloc(0)=(4π/Ω)·α_Z·natom），而 α_Z = Σ r(rV+Z)rab
        // 由 r·V ≈ −Z 与 Z 两项对消而来 ⇒ 输出量级本身已是被对消掉的小量，地板须按**对消前**
        // 量级：两侧独立实现的 α_Z 差 ≤ 2·eps·Z·Σ r·rab，再乘组装因子 (4π/Ω)·natom；
        // 沿用 alpha_floor（ErfTailCancellationForCoulombPotential）的 4× 裕度系数 ⇒ 8×。
        // 实测最大偏差 2.58313336e-14（CI GCC15/resolute，job 150937874335；zero_wavevector_only
        // P=1 rank 0 的唯一 G=0 点）→ 选定 8·eps·Z·(4π/Ω)·natom·Σ r·rab（该用例 1.06e-11）
        // → 裕度 409×（≥10×，ADR-0050 A1.7②）；仍是绝对小量，不影响 O(1e-6) 真错的判别。
        double radial_cancellation_scale = 0.0;
        for (std::size_t index = 0; index < golden.nmesh; ++index) {
            radial_cancellation_scale += golden.grid_radius[index] * golden.grid_weights[index];
        }
        const double prefactor = 4.0 * std::numbers::pi / golden.volume;
        const double vloc_floor = 8.0 * std::numeric_limits<double>::epsilon() *
                                  golden.valence_charge * prefactor *
                                  static_cast<double>(golden.natom) * radial_cancellation_scale;
        double scale = 0.0;
        for (const Complex value : expect.vloc_g) {
            scale = std::max(scale, std::abs(value));
        }
        double largest = 0.0;
        const double ratio = tolerance_ratio(
            actual, std::span<const Complex>(expect.vloc_g.data(), expect.vloc_g.size()),
            GOLDEN_TOL, vloc_floor, largest);
        EXPECT_LE(ratio, 1.0) << name << "（P=" << cd.size() << " rank " << irank << "）最大绝对差 "
                              << largest << " 量级 " << scale;
    }
}

TEST(VlocTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name :
         {"si_triclinic", "si_diamond", "single_at_origin", "zero_wavevector_only"}) {
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue;
        }
        check_golden_case(name, cd);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 2：G=0 的 α_Z 解析（独立求和）且 vloc_g(0) = (4π/Ω)·α_Z·natom 有限 ----------------
TEST(VlocTest, ZeroWavevectorAlphaAnalyticAndFinite) {
    const adm::CommunicationDomain cd;
    for (const char* name :
         {"si_triclinic", "si_diamond", "single_at_origin", "zero_wavevector_only"}) {
        Golden golden;
        if (!load_golden(golden_path(name, cd.size()), golden)) {
            continue;
        }
        // 独立的 α_Z 求和（测试侧自己写一遍 Σ r(rV+Z)rab，且**刻意不引用 erf**）。
        double alpha = 0.0;
        for (std::size_t index = 0; index < golden.nmesh; ++index) {
            const double radius = golden.grid_radius[index];
            alpha += radius * (radius * golden.local_radial[index] + golden.valence_charge) *
                     golden.grid_weights[index];
        }
        ASSERT_TRUE(std::isfinite(alpha)) << name;

        std::size_t zero_rows = 0;
        for (std::size_t irank = 0; irank < golden.ranks.size(); ++irank) {
            const GoldenRank& expect = golden.ranks[irank];
            Scratch scratch(expect.ng, golden.nmesh);
            std::vector<Complex> actual(expect.ng);
            vloc_call(golden,
                      std::span<const double>(expect.g_squared.data(), expect.g_squared.size()),
                      std::span<const Complex>(expect.structure_factor.data(),
                                               expect.structure_factor.size()),
                      golden.valence_charge, scratch, std::span<Complex>(actual));
            for (std::size_t ig = 0; ig < expect.ng; ++ig) {
                if (expect.g_squared[ig] > 0.0) {
                    continue;
                }
                zero_rows += 1;
                // form factor（scratch 直接暴露）：G=0 分支不含 erf，须精确等于独立求和。
                EXPECT_LE(std::abs(scratch.form_factor.data()[ig] - alpha),
                          ANALYTIC_TOL * std::abs(alpha))
                    << name << " rank " << irank << " ig=" << ig;
                // 组装：S(0) = natom（单位权重） ⇒ vloc_g(0) = (4π/Ω)·α_Z·natom，实数且有限。
                const double prefactor = 4.0 * std::numbers::pi / golden.volume;
                const Complex reference =
                    Complex(prefactor * alpha * static_cast<double>(golden.natom), 0.0);
                EXPECT_LE(std::abs(actual[ig] - reference),
                          GOLDEN_TOL * std::abs(reference) + 1e-14)
                    << name << " rank " << irank << " ig=" << ig;
                EXPECT_TRUE(std::isfinite(actual[ig].real())) << name;
                EXPECT_TRUE(std::isfinite(actual[ig].imag())) << name;
                // 不发散：α_Z 是有限的短程平均，|V_loc(0)| 必须远小于库仑发散的 1/G² 量级。
                EXPECT_LT(std::abs(actual[ig]), 1e6) << name << "（G=0 不得发散）";
            }
        }
        EXPECT_EQ(zero_rows, 1U) << name << " 球内应恰含一个 G=0";
    }
}

// --- 硬门 3：erf 尾扣除与加回的**精确对消**（V = −Z/r 时 r·V + Z·erf = −Z·erfc）-------------
TEST(VlocTest, ErfTailCancellationForCoulombPotential) {
    // 合成网格：V(r) = −Z/r（裸库仑）。此时短程化核是精确恒等式 r·V + Z·erf(r) = −Z·erfc(r)，
    // 而「径向求和 − Z·exp(−G²/4)/G²」必须还原解析库仑 form factor −Z/G²。
    // 网格取得足够密（20000 点）：本判据的瓶颈是**离散求积残差**（一阶 ~1e-7 相对），
    // 不是实现精度；任何真实错误（漏加回 / 符号错 / exp 指数因子错）都是 O(1) 差异。
    const double valence_charge = 4.0;
    const std::size_t grid_size = 20000;
    // r ∈ (1e-6, 12]：erfc(12) ≈ 1e-65 已到舍入地板下；下限不为 0 只为避开 V = −Z/r 的奇点，
    // 其遗漏区间 ∫_0^{1e-6} r dr ≈ 5e-13 远在判据之下（V 在 r = 0 处不可表示）。
    const double radial_extent = 12.0;
    const double first_radius = 1e-6;
    Golden radial_grid;
    radial_grid.nmesh = grid_size;
    radial_grid.grid_radius.resize(grid_size);
    radial_grid.grid_weights.resize(grid_size);
    radial_grid.local_radial.resize(grid_size);
    radial_grid.volume = 125.0;
    radial_grid.valence_charge = valence_charge;
    const double radial_step = (radial_extent - first_radius) / static_cast<double>(grid_size);
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double radius = first_radius + radial_step * static_cast<double>(index + 1);
        radial_grid.grid_radius[index] = radius;
        radial_grid.grid_weights[index] = radial_step;
        radial_grid.local_radial[index] = -valence_charge / radius;
    }
    const std::vector<double> g_squared{0.0, 0.04, 0.37, 1.0, 2.5, 6.25, 12.0};
    const std::vector<Complex> unit_factor(g_squared.size(), Complex(1.0, 0.0));

    Scratch scratch(g_squared.size(), grid_size);
    std::vector<Complex> actual(g_squared.size());
    vloc_call(radial_grid, std::span<const double>(g_squared),
              std::span<const Complex>(unit_factor), valence_charge, scratch,
              std::span<Complex>(actual));

    const double prefactor = 4.0 * std::numbers::pi / radial_grid.volume;
    // 对消残差的物理下界（不是拍脑袋的绝对地板）：G=0 的 α_Z = Σ r·(r·V + Z)·rab 里，
    // r·V = fl(r·fl(−Z/r)) 与 Z 是两个 O(Z) 量，两次舍入使二者之差 ≤ 2·eps·Z；逐项乘 r·rab
    // 后**同相**累计的最坏值 = 2·eps·Z·Σ r·rab（本网格 Σ r·rab = 72、Z = 4 ⇒ 1.3e-13，
    // 实测残差 4.0e-15）。地板取该上界的 4 倍作裕度。任何真实错误（erf 漏进 G=0 分支、
    // 漏 Z、符号错）都偏离 O(Z·Σ r·rab) 的量级，远超这条线。
    double cancellation_scale = 0.0;
    for (std::size_t index = 0; index < grid_size; ++index) {
        cancellation_scale += radial_grid.grid_radius[index] * radial_grid.grid_weights[index];
    }
    const double alpha_floor =
        8.0 * std::numeric_limits<double>::epsilon() * valence_charge * cancellation_scale;
    for (std::size_t ig = 0; ig < g_squared.size(); ++ig) {
        if (g_squared[ig] > 0.0) {
            // 解析库仑 form factor（裸库仑 r²V 的 j₀ 变换，**不含任何 erf/exp 加回项**）：
            // ff(G) = −Z/G²。加回项若写错，这里立刻出现 O(1) 量级的偏差。
            const double reference = prefactor * (-valence_charge / g_squared[ig]);
            EXPECT_LE(std::abs(actual[ig] - reference), QUADRATURE_TOL * std::abs(reference))
                << "ig=" << ig << "（erf 尾扣除/加回不精确对消）";
            continue;
        }
        // G = 0：α_Z = Σ r(rV + Z)rab = Σ r(−Z + Z)rab = 0（**只有 G=0 分支不含 erf 才成立**）。
        EXPECT_LT(std::abs(scratch.form_factor.data()[ig]), alpha_floor)
            << "G=0 的 α_Z 必须不含 erf（否则 Σ r(rV+Z)rab 远离 0）；地板 " << alpha_floor;
        // V_loc(0) = prefactor·α_Z·S(0)，S(0) = 1（单位权重）⇒ 地板按同一 α 界换算。
        EXPECT_LT(std::abs(actual[ig]), prefactor * alpha_floor)
            << "G=0 的 V_loc 应为 0（纯库仑势的平均）";
    }

    // 短程化验证：被积核 r·V + Z·erf(r) = −Z·erfc(r) 在大 r 处指数衰减到 0（scratch 可观察）。
    const double* short_range = scratch.short_range.data();
    // 大 r 处 erf(r) 在 double 里精确等于 1（r = 12 时 erfc(12) ≈ 1.4e-64，加不到 1 上），
    // 故这一项不是"渐近小量"而是**两个 O(Z) 量精确对消**：fl(r·V) 与 Z·erf 各含一次舍入
    // ⇒ 残差 ≤ 2·eps·Z（Z = 4 时 1.8e-15），取 4 倍裕度。旧判据 1e-60 永不可达
    // （本机为 0 只因该网格上 fl(r·fl(Z/r)) 恰好逐位等于 Z，是运气）。
    const double short_range_floor = 4.0 * std::numeric_limits<double>::epsilon() * valence_charge;
    EXPECT_LT(std::abs(short_range[grid_size - 1]), short_range_floor)
        << "大 r 处 short_range 应指数衰减（短程化失败会留下 −Z 常数尾）；地板 "
        << short_range_floor;
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double complement_value = std::erfc(radial_grid.grid_radius[index]);
        const double reference = -valence_charge * complement_value; // 精确恒等式，非近似
        EXPECT_LE(std::abs(short_range[index] - reference),
                  ANALYTIC_TOL * (valence_charge + std::abs(reference)))
            << "index=" << index;
    }
}

// --- 硬门 4：erf 参数是纯数值技巧（a = 1 与 a = 2 的独立参考同结果），且内核钉在 a = 1 ------
TEST(VlocTest, ErfParameterIsNumericalTrick) {
    const adm::CommunicationDomain cd;
    Golden golden;
    bool loaded = false;
    for (const char* name : {"si_triclinic", "si_diamond", "single_at_origin"}) {
        loaded = load_golden(golden_path(name, cd.size()), golden);
        if (loaded) {
            break;
        }
    }
    if (!loaded) {
        GTEST_SKIP() << "缺少任一 P=" << cd.size() << " 的基准文件（用于取真实径向网格）";
    }
    const GoldenRank& expect = golden.ranks[0];
    Scratch scratch(expect.ng, golden.nmesh);
    std::vector<Complex> actual(expect.ng);
    vloc_call(
        golden, std::span<const double>(expect.g_squared.data(), expect.g_squared.size()),
        std::span<const Complex>(expect.structure_factor.data(), expect.structure_factor.size()),
        golden.valence_charge, scratch, std::span<Complex>(actual));

    std::size_t nonzero_rows = 0;
    for (std::size_t ig = 0; ig < expect.ng; ++ig) {
        if (!(expect.g_squared[ig] > 0.0)) {
            continue;
        }
        nonzero_rows += 1;
        const double one =
            reference_form_factor(golden, expect.g_squared[ig], golden.valence_charge, 1.0);
        const double two =
            reference_form_factor(golden, expect.g_squared[ig], golden.valence_charge, 2.0);
        // 内核的中间量 form factor（scratch 可观察）== a=1 的参考（钉住实现本身）。
        EXPECT_LE(std::abs(scratch.form_factor.data()[ig] - one), ANALYTIC_TOL * std::abs(one))
            << "ig=" << ig;
        // a=1 与 a=2 的参考结果相同（数值技巧可换，物理结果唯一）。
        EXPECT_LE(std::abs(one - two), TRICK_TOL * std::abs(one))
            << "ig=" << ig << "（erf 参数取值影响结果 ⇒ 短程化技巧失效）";
    }
    EXPECT_GT(nonzero_rows, 0U);
}

// --- 硬门 5：组装 = (4π/Ω)·form_factor·S(G)，且 S 是**单位权重**（非电荷权重）---------------
TEST(VlocTest, AssemblyUsesUnitWeightStructureFactor) {
    const adm::CommunicationDomain cd;
    {
        // 单原子 R = 0：S = 1 ⇒ vloc_g = (4π/Ω)·form_factor（4π/Ω 因子被单独钉住）。
        Golden golden;
        const std::string path = golden_path("single_at_origin", cd.size());
        if (!load_golden(path, golden)) {
            GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 single_at_origin 基准文件";
        }
        const GoldenRank& expect = golden.ranks[0];
        Scratch scratch(expect.ng, golden.nmesh);
        std::vector<Complex> actual(expect.ng);
        vloc_call(golden, std::span<const double>(expect.g_squared.data(), expect.g_squared.size()),
                  std::span<const Complex>(expect.structure_factor.data(),
                                           expect.structure_factor.size()),
                  golden.valence_charge, scratch, std::span<Complex>(actual));
        const double prefactor = 4.0 * std::numbers::pi / golden.volume;
        for (std::size_t ig = 0; ig < expect.ng; ++ig) {
            const double reference = prefactor * reference_form_factor(golden, expect.g_squared[ig],
                                                                       golden.valence_charge, 1.0);
            EXPECT_LE(std::abs(actual[ig] - reference), GOLDEN_TOL * std::abs(reference) + 1e-14)
                << "ig=" << ig;
        }
    }
    {
        // 多原子：vloc_g 必须逐点等于 (4π/Ω)·form_factor·S(G)，其中 S 是**单位权重**结构因子。
        // 误用电荷权重 S_Z = Z·S 会整体差 Z 倍（Z = 4），漏掉 S 则虚部恒 0——两种变异都被抓。
        Golden golden;
        const std::string path = golden_path("si_diamond", cd.size());
        if (!load_golden(path, golden)) {
            GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_diamond 基准文件";
        }
        const double prefactor = 4.0 * std::numbers::pi / golden.volume;
        for (const GoldenRank& expect : golden.ranks) {
            Scratch scratch(expect.ng, golden.nmesh);
            std::vector<Complex> actual(expect.ng);
            vloc_call(golden,
                      std::span<const double>(expect.g_squared.data(), expect.g_squared.size()),
                      std::span<const Complex>(expect.structure_factor.data(),
                                               expect.structure_factor.size()),
                      golden.valence_charge, scratch, std::span<Complex>(actual));
            for (std::size_t ig = 0; ig < expect.ng; ++ig) {
                const double form = prefactor * reference_form_factor(golden, expect.g_squared[ig],
                                                                      golden.valence_charge, 1.0);
                const Complex reference = form * expect.structure_factor[ig];
                EXPECT_LE(std::abs(actual[ig] - reference),
                          GOLDEN_TOL * static_cast<double>(golden.natom) * std::abs(form) + 1e-14)
                    << "ig=" << ig;
            }
        }
    }
}

// --- 硬门 6：无通信本地独立 + scratch 复用逐位 + 哨兵 + 零分配 + 空输入退化 ------------------
TEST(VlocTest, LocalDeterministicAndMemoryBounded) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("si_triclinic", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const GoldenRank& expect = golden.ranks[0];
    const std::span<const double> g_squared(expect.g_squared.data(), expect.g_squared.size());
    const std::span<const Complex> factor(expect.structure_factor.data(),
                                          expect.structure_factor.size());

    // 缓冲复用（ADR-0019）：同一组 scratch 跨调用、结果逐位相同。
    Scratch scratch(expect.ng, golden.nmesh);
    adm::Buffer<Complex> first(expect.ng);
    adm::Buffer<Complex> second(expect.ng);
    vloc_call(golden, g_squared, factor, golden.valence_charge, scratch,
              std::span<Complex>(first.data(), expect.ng));

    std::size_t allocations = 0;
    {
        // 四条 scratch 都由调用方给 ⇒ 内核调用期间不得有任何堆分配（物化 (ng, nmesh) 稠密
        // j₀ 表就做不到）。
        AllocationProbe probe;
        vloc_call(golden, g_squared, factor, golden.valence_charge, scratch,
                  std::span<Complex>(second.data(), expect.ng));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不应分配内存（scratch 由调用方复用）";
    for (std::size_t ig = 0; ig < expect.ng; ++ig) {
        EXPECT_EQ(first.data()[ig], second.data()[ig]) << "ig=" << ig;
    }

    // 只写 [0, ng)：多给一个元素，末尾哨兵必须原样保留。
    adm::Buffer<Complex> padded(expect.ng + 1);
    padded.data()[expect.ng] = Complex(123.5, -678.5);
    vloc_call(golden, g_squared, factor, golden.valence_charge, scratch,
              std::span<Complex>(padded.data(), expect.ng));
    EXPECT_EQ(padded.data()[expect.ng], Complex(123.5, -678.5));

    // 空输入退化：ng == 0 / nmesh == 0 都不崩、不写、无 NaN。
    Scratch empty_output(0, golden.nmesh);
    adm::calc_vloc(std::span<const double>{}, std::span<const Complex>{},
                   std::span<const double>(golden.grid_radius.data(), golden.grid_radius.size()),
                   std::span<const double>(golden.grid_weights.data(), golden.grid_weights.size()),
                   std::span<const double>(golden.local_radial.data(), golden.local_radial.size()),
                   golden.volume, golden.valence_charge, empty_output.radial_span(),
                   empty_output.factor_span(), empty_output.short_range_span(),
                   empty_output.integrand_span(), std::span<Complex>{});
    Scratch empty_grid(expect.ng, 0);
    adm::Buffer<Complex> from_empty_grid(expect.ng);
    adm::calc_vloc(g_squared, factor, std::span<const double>{}, std::span<const double>{},
                   std::span<const double>{}, golden.volume, golden.valence_charge,
                   empty_grid.radial_span(), empty_grid.factor_span(),
                   empty_grid.short_range_span(), empty_grid.integrand_span(),
                   std::span<Complex>(from_empty_grid.data(), expect.ng));
    for (std::size_t ig = 0; ig < expect.ng; ++ig) {
        EXPECT_TRUE(std::isfinite(from_empty_grid.data()[ig].real())) << "ig=" << ig;
        EXPECT_TRUE(std::isfinite(from_empty_grid.data()[ig].imag())) << "ig=" << ig;
    }
}

} // namespace
