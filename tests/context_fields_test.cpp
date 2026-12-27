#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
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

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/core/buffer.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_enumeration.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/potential.h"
#include "adm/scf/rho.h"

#include "allocation_probe.h"
#include "tolerance_mode.h"

// wave-3/16a-7-T3b：rho/potential/fft 热点栈（calc_rho_from_wfc / calc_potential_grid /
// fft_grid_to_g / fft_g_to_grid）绑定到 T2/T3a 驻留 scope。本文件钉住：①4 包装与手工提取
// 访问器直调 free-chain 逐位一致（证明包装零新数值）；②端到端对 Python 串行参考（density.py
// 公式 / _assemble_potential 公式）容差 + P=1 复用 potential_grid golden；③热路径零额外分配；
// ④staging 真被消费（取错势/错 k/置零反向断言 + rho 覆盖写语义）；⑤prepare 守卫；⑥全驻留一步
// SCF 闭环（eigensolve→rho→Python 累加/填 staging→potential→再 eigensolve）。**三势/k-累加/
// ρ 加宽数值全部测试侧 Python 口径模拟**（真生产填充归 T4/T5）。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 对 Python 串行参考的判据（直接 Fourier 和 vs C++ 3-pass FFTW 的舍入/求和序差）。
//: relative_*_difference 已按 max(1, max|expect|) 归一；ρ/V 场是本地 FFT + 逐元运算、
//: 无跨 rank 归约（FFT transpose 只重分布不求和）⇒ 跨构建差异两档同值。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4 最坏）：V(r) 4.06e-15、V(G) 2.29e-16、
//: ρ 1.25e-16、往返 1.73e-17 ⇒ 选定 1e-10，最紧裕度 2.5e4×。
constexpr double REFERENCE_SERIAL_TOL = 1e-10;
constexpr double REFERENCE_MPI_TOL = 1e-10;
//: 复用既有 potential_grid golden 的判据（同 potential_grid_test，P=1 专用、无归约）。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-12;
//: 电荷守恒判据：global_charge 走 allreduce ⇒ 接分档，按 Σocc 量级相对化 + floor。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4 最坏）|ΔQ| = 4.44e-15（Σocc ≈ 4.25/8.5）⇒
//: serial 选定 1e-10·|Q| + floor 1e-12（裕度 ≥9.6e4×）、MPI 1e-9·|Q| + floor（裕度 ≥9.6e5×）。
constexpr double CHARGE_SERIAL_TOL = 1e-10;
constexpr double CHARGE_MPI_TOL = 1e-9;
constexpr double CHARGE_FLOOR = 1e-12;
constexpr double TWO_PI = 6.283185307179586476925286766559;
constexpr double FOUR_PI = 12.566370614359172953850573533118;
constexpr Complex POISON(1234.5, -987.25);

template <typename Runner>
std::size_t count_allocations(Runner&& runner) {
    AllocationProbe probe;
    runner();
    return probe.count();
}

// --- 极简 token 读取（复用既有 golden 的空白分隔键值流读法） ---------------------------------
class Tokens {
public:
    explicit Tokens(const std::string& path) {
        std::ifstream stream(path);
        if (!stream) {
            return;
        }
        words_.assign(std::istream_iterator<std::string>(stream),
                      std::istream_iterator<std::string>());
        valid_ = true;
    }
    bool valid() const noexcept {
        return valid_;
    }
    bool done() const noexcept {
        return cursor_ >= words_.size();
    }
    std::string word() {
        return words_.at(cursor_++);
    }
    std::size_t size() {
        return static_cast<std::size_t>(std::stoull(word()));
    }
    int integer() {
        return std::stoi(word());
    }
    double real() {
        return std::strtod(word().c_str(), nullptr);
    }
    std::vector<Int> int_list(std::size_t count) {
        std::vector<Int> values(count);
        for (Int& value : values) {
            value = integer();
        }
        return values;
    }
    std::vector<double> real_list(std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = real();
        }
        return values;
    }
    std::vector<Complex> complex_list(std::size_t count) {
        std::vector<Complex> values(count);
        for (Complex& value : values) {
            const double real_part = real();
            const double imaginary_part = real();
            value = Complex(real_part, imaginary_part);
        }
        return values;
    }
    void advance(std::size_t count) {
        cursor_ += count;
    }

private:
    std::vector<std::string> words_;
    std::size_t cursor_ = 0;
    bool valid_ = false;
};

// --- 合成注入用例（cutoff 1.0 + cubic 8 Bohr ⇒ 9³ 网格、非 Γ k；多投影子两种 rank）---------
struct Scenario {
    std::vector<double> lattice;
    double cutoff = 0.0;
    std::vector<double> k_cart;
    std::vector<int> angular_momenta;
    std::size_t natom = 0;
};

//: H 型：l = [0,0,1]（rank 5/atom，natom 2 ⇒ rank 10）。
Scenario hydrogen_like() {
    Scenario scenario;
    scenario.lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    scenario.cutoff = 1.0;
    scenario.k_cart = {0.31, -0.47, 0.23};
    scenario.angular_momenta = {0, 0, 1};
    scenario.natom = 2;
    return scenario;
}

//: Si 型：l = [0,1]（rank 4/atom，natom 2 ⇒ rank 8），另一非 Γ k。
Scenario silicon_like() {
    Scenario scenario;
    scenario.lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    scenario.cutoff = 1.0;
    scenario.k_cart = {-0.23, 0.31, 0.47};
    scenario.angular_momenta = {0, 1};
    scenario.natom = 2;
    return scenario;
}

//: 两个模长相同、方向不同的 k（用于覆盖写 / 取错 k 对照）。
Scenario two_k_scenario() {
    Scenario scenario = hydrogen_like();
    scenario.k_cart = {0.31, -0.47, 0.23, -0.23, 0.31, 0.47};
    return scenario;
}

void prepare_scope(adm::CpuCalculationContext& scope, const Scenario& scenario, std::size_t nband,
                   std::size_t expansion_factor) {
    scope.init(1);
    scope.setup(scenario.lattice, scenario.cutoff, scenario.k_cart);
    scope.prepare_eigensolve(nband, expansion_factor);
    scope.prepare_kb(scenario.angular_momenta, scenario.natom);
    scope.prepare_rho();
    scope.prepare_potential();
}

// --- 几何 / 判据工具 -------------------------------------------------------------------------
std::span<const double, 9> reciprocal9(const adm::CpuCalculationContext& scope) {
    return std::span<const double, 9>(scope.reciprocal().data(), 9U);
}

struct Comparison {
    std::size_t mismatches = 0;
    double largest = 0.0;
};

Comparison compare_spans(std::span<const Complex> left, std::span<const Complex> right) {
    Comparison comparison;
    if (left.size() != right.size()) {
        comparison.mismatches = left.size() + right.size() + 1;
        comparison.largest = std::numeric_limits<double>::infinity();
        return comparison;
    }
    for (std::size_t position = 0; position < left.size(); ++position) {
        if (left[position] != right[position]) {
            ++comparison.mismatches;
        }
        comparison.largest =
            std::max(comparison.largest, std::abs(left[position] - right[position]));
    }
    return comparison;
}

Comparison compare_reals(std::span<const double> left, std::span<const double> right) {
    Comparison comparison;
    if (left.size() != right.size()) {
        comparison.mismatches = left.size() + right.size() + 1;
        comparison.largest = std::numeric_limits<double>::infinity();
        return comparison;
    }
    for (std::size_t position = 0; position < left.size(); ++position) {
        if (left[position] != right[position]) {
            ++comparison.mismatches;
        }
        comparison.largest =
            std::max(comparison.largest, std::abs(left[position] - right[position]));
    }
    return comparison;
}

//: 相对判据 max|差| / max(1, max|期望|)；largest 回传绝对最大差（不粉饰成逐位）。
double relative_complex_difference(std::span<const Complex> actual, std::span<const Complex> expect,
                                   double& largest) {
    largest = 0.0;
    double reference = 1.0;
    for (std::size_t position = 0; position < actual.size(); ++position) {
        largest = std::max(largest, std::abs(actual[position] - expect[position]));
        reference = std::max(reference, std::abs(expect[position]));
    }
    return largest / reference;
}

double relative_real_difference(std::span<const double> actual, std::span<const double> expect,
                                double& largest) {
    largest = 0.0;
    double reference = 1.0;
    for (std::size_t position = 0; position < actual.size(); ++position) {
        largest = std::max(largest, std::abs(actual[position] - expect[position]));
        reference = std::max(reference, std::abs(expect[position]));
    }
    return largest / reference;
}

// --- Python 口径的注入数据（全局同一公式；参考与生产输入共用） --------------------------------
//: 倒空间三势的解析形式（G=0 处 vh 钉零、vloc 保留有限常数，同生产上游约定）。
Complex analytic_vh_g(Int miller_x, Int miller_y, Int miller_z) {
    const double denominator =
        static_cast<double>(miller_x * miller_x + miller_y * miller_y + miller_z * miller_z);
    if (denominator == 0.0) {
        return Complex(0.0, 0.0);
    }
    return Complex(0.6 / denominator, -0.15 * static_cast<double>(miller_z) / denominator);
}

Complex analytic_vloc_g(Int miller_x, Int miller_y, Int miller_z) {
    return Complex(-0.3 + 0.02 * static_cast<double>(miller_x),
                   0.04 * static_cast<double>(miller_y * miller_z));
}

//: 实空间 XC 型势（解析、处处非零；生产由 PZ/libxc numpy 填）。
double analytic_vxc_grid(std::size_t grid_x, std::size_t grid_y, std::size_t grid_z,
                         std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    const double phase_x = TWO_PI * static_cast<double>(grid_x) / static_cast<double>(ngrid_x);
    const double phase_y = TWO_PI * static_cast<double>(grid_y) / static_cast<double>(ngrid_y);
    const double phase_z = TWO_PI * static_cast<double>(grid_z) / static_cast<double>(ngrid_z);
    return -0.4 + 0.6 * std::cos(phase_x) + 0.35 * std::cos(phase_y) + 0.25 * std::sin(phase_z);
}

Complex fourier_mode(Int miller_x, Int miller_y, Int miller_z, std::size_t ngrid_x,
                     std::size_t ngrid_y, std::size_t ngrid_z, std::size_t grid_x,
                     std::size_t grid_y, std::size_t grid_z) {
    const double phase = TWO_PI * (static_cast<double>(miller_x) * static_cast<double>(grid_x) /
                                       static_cast<double>(ngrid_x) +
                                   static_cast<double>(miller_y) * static_cast<double>(grid_y) /
                                       static_cast<double>(ngrid_y) +
                                   static_cast<double>(miller_z) * static_cast<double>(grid_z) /
                                       static_cast<double>(ngrid_z));
    return Complex(std::cos(phase), std::sin(phase));
}

//: 全局同一带系数（按球行给值；各 rank 一致）。
Complex band_coefficient(std::size_t band, Int miller_x, Int miller_y, Int miller_z) {
    const double scale = 0.3 + 0.1 * static_cast<double>(band);
    return Complex(
        scale *
            std::cos(0.7 * static_cast<double>(miller_x) + 0.31 * static_cast<double>(miller_y) -
                     0.53 * static_cast<double>(miller_z) + 0.4 * static_cast<double>(band)),
        scale *
            std::sin(0.29 * static_cast<double>(miller_x) - 0.61 * static_cast<double>(miller_y) +
                     0.43 * static_cast<double>(miller_z) + 0.9 * static_cast<double>(band)));
}

void fill_kinetic_shifted(adm::CpuCalculationContext& scope, std::span<const double> k_cart) {
    std::vector<double> g_squared;
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        g_squared.assign(scope.kinetic(ik).size(), 0.0);
        adm::calc_k_shifted_kinetic(scope.map_wave(ik), reciprocal9(scope),
                                    k_cart.subspan(3U * ik, 3U), scope.g_shifted(ik), g_squared,
                                    scope.kinetic(ik));
    }
}

//: 合成 per-k KB cache（非物理，只为满足 prepare/consume 契约；真生产填充归 Python）。
void fill_synthetic_kb(adm::CpuCalculationContext& scope) {
    const std::size_t rank = scope.kb_rank();
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        std::span<Complex> projectors = scope.kb_p(ik);
        const std::size_t ng = scope.map_wave(ik).ngmax;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            for (std::size_t is = 0; is < rank; ++is) {
                const double phase =
                    0.11 * static_cast<double>(ig) + 0.37 * static_cast<double>(is);
                projectors[ig * rank + is] =
                    Complex(std::cos(phase) + 0.1 * static_cast<double>(ik),
                            std::sin(phase) - 0.05 * static_cast<double>(ik));
            }
        }
        // 25f-4：耦合以块存储（未 prepare_forces ⇒ 单块 = 全矩阵）。
        std::span<double> coupling = scope.kb_c_block(0);
        for (std::size_t is = 0; is < rank; ++is) {
            for (std::size_t it = 0; it < rank; ++it) {
                coupling[is * rank + it] = is == it ? 0.5 + 0.05 * static_cast<double>(is)
                                                    : 0.01 * std::cos(static_cast<double>(is + it));
            }
        }
    }
}

//: 解析实空间势 V(r) = v0 + 2·v1·Σ_i cos(2π x_i/n_i)（首代 eigensolve 的注入势）。
void fill_analytic_potential(adm::CpuCalculationContext& scope, double offset, double amplitude) {
    const adm::FftGridRankPartition& part = scope.partition_density();
    std::span<Complex> potential = scope.potential_grid();
    const std::size_t ngrid[3] = {scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z()};
    const std::size_t first_plane = part.plane_start[part.irank];
    for (std::size_t plane = 0; plane < part.nplane_local; ++plane) {
        const double term_plane = std::cos(TWO_PI * static_cast<double>(first_plane + plane) /
                                           static_cast<double>(ngrid[2]));
        for (std::size_t row = 0; row < ngrid[1]; ++row) {
            const double term_row =
                std::cos(TWO_PI * static_cast<double>(row) / static_cast<double>(ngrid[1]));
            for (std::size_t column = 0; column < ngrid[0]; ++column) {
                const double term_column =
                    std::cos(TWO_PI * static_cast<double>(column) / static_cast<double>(ngrid[0]));
                potential[(plane * ngrid[1] + row) * ngrid[0] + column] =
                    Complex(offset + 2.0 * amplitude * (term_column + term_row + term_plane), 0.0);
            }
        }
    }
}

//: 首代初猜（镜像 _calc_initial_guess：最低 kinetic 的 nband 个本地行取单位矢）。
void write_initial_guess(adm::CpuCalculationContext& scope, std::size_t ik, std::size_t nband) {
    std::span<Complex> front = scope.wfc(ik);
    std::fill_n(front.data(), front.size(), Complex(0.0, 0.0));
    std::span<double> kinetic = scope.kinetic(ik);
    std::vector<std::size_t> order(kinetic.size());
    for (std::size_t ig = 0; ig < order.size(); ++ig) {
        order[ig] = ig;
    }
    const std::size_t ng = kinetic.size();
    std::stable_sort(order.begin(), order.end(), [&kinetic](std::size_t left, std::size_t right) {
        return kinetic[left] < kinetic[right];
    });
    const std::size_t picks = std::min(nband, ng);
    for (std::size_t band = 0; band < picks; ++band) {
        front[band * ng + order[band]] = Complex(1.0, 0.0);
    }
}

// --- 全局球（逐 k）与参考实现 ----------------------------------------------------------------
struct Sphere {
    std::vector<Int> flat;   // [ng] 升序（x 慢速 flat 序 = g_index_glb）
    std::vector<Int> miller; // [3*ng]
};

Sphere wave_sphere(const adm::CpuCalculationContext& scope, const Scenario& scenario,
                   std::size_t ik) {
    const std::size_t npt = scope.ngrid_x() * scope.ngrid_y() * scope.ngrid_z();
    std::vector<Int> flat(npt, 0);
    std::vector<Int> miller(3U * npt, 0);
    std::vector<std::size_t> per_k(1U, 0U);
    std::size_t largest = 0;
    const std::array<std::size_t, 3> ngrid{scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z()};
    const bool valid =
        adm::calc_k_sphere_indices(reciprocal9(scope), ngrid, scenario.cutoff,
                                   std::span<const double>(scenario.k_cart.data() + 3U * ik, 3U),
                                   flat, miller, per_k, largest);
    EXPECT_TRUE(valid) << "参考球枚举失败";
    Sphere sphere;
    sphere.flat.assign(flat.begin(), flat.begin() + static_cast<std::ptrdiff_t>(per_k[0]));
    sphere.miller.assign(miller.begin(),
                         miller.begin() + static_cast<std::ptrdiff_t>(3U * per_k[0]));
    return sphere;
}

//: 全局球上每带的 Σ_G|c|²（归一化因子；电荷守恒参照 Σocc 需要归一化波函数）。
std::vector<double> band_norms(const Sphere& sphere, std::size_t nband) {
    std::vector<double> norms(nband, 0.0);
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < sphere.flat.size(); ++row) {
            norms[band] += std::norm(band_coefficient(band, sphere.miller[3U * row],
                                                      sphere.miller[3U * row + 1U],
                                                      sphere.miller[3U * row + 2U]));
        }
    }
    return norms;
}

Complex normalized_band_coefficient(std::size_t band, Int miller_x, Int miller_y, Int miller_z,
                                    std::span<const double> norms) {
    const Complex value = band_coefficient(band, miller_x, miller_y, miller_z);
    if (norms.empty()) {
        return value;
    }
    return value / std::sqrt(norms[band]);
}

//: 按全局球写本地 wfc 行（全局公式；可选逐带归一化因子，各 rank 用同一值）。
void write_band_pattern(adm::CpuCalculationContext& scope, std::size_t ik, std::size_t nband,
                        std::span<const double> norms = {}) {
    std::span<Complex> front = scope.wfc(ik);
    const adm::PlanewaveParallelMapping& map = scope.map_wave(ik);
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < map.ngmax; ++row) {
            front[band * map.ngmax + row] = normalized_band_coefficient(
                band, map.g_miller_index[3U * row], map.g_miller_index[3U * row + 1U],
                map.g_miller_index[3U * row + 2U], norms);
        }
    }
}

//: density.py 串行参考（直接 Fourier 和 → 本 rank 的 z-slab，x 最快 [iz][iy][ix]）。
std::vector<double> reference_density_slab(adm::CpuCalculationContext& scope, const Sphere& sphere,
                                           std::size_t nband, std::span<const double> occupation,
                                           std::span<const double> norms = {}) {
    const std::size_t ng = sphere.flat.size();
    const std::size_t ngrid_x = scope.ngrid_x();
    const std::size_t ngrid_y = scope.ngrid_y();
    const std::size_t ngrid_z = scope.ngrid_z();
    const adm::FftGridRankPartition& part = scope.partition_wave();
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    const std::size_t plane_base = part.plane_start[part.irank];
    const double inverse_volume = 1.0 / scope.volume();
    std::vector<double> slab(part.nplane_local * npt_plane, 0.0);
    std::vector<Complex> values(nband * ng, Complex(0.0, 0.0));
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < ng; ++row) {
            values[band * ng + row] = normalized_band_coefficient(
                band, sphere.miller[3U * row], sphere.miller[3U * row + 1U],
                sphere.miller[3U * row + 2U], norms);
        }
    }
    constexpr std::size_t MILLER_STRIDE = 3U;
    for (std::size_t plane = 0; plane < part.nplane_local; ++plane) {
        const std::size_t grid_z = plane_base + plane;
        for (std::size_t grid_y = 0; grid_y < ngrid_y; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < ngrid_x; ++grid_x) {
                double density = 0.0;
                for (std::size_t band = 0; band < occupation.size(); ++band) {
                    Complex psi(0.0, 0.0);
                    for (std::size_t row = 0; row < ng; ++row) {
                        psi += values[band * ng + row] *
                               fourier_mode(sphere.miller[MILLER_STRIDE * row],
                                            sphere.miller[MILLER_STRIDE * row + 1],
                                            sphere.miller[MILLER_STRIDE * row + 2], ngrid_x,
                                            ngrid_y, ngrid_z, grid_x, grid_y, grid_z);
                    }
                    density += occupation[band] * std::norm(psi) * inverse_volume;
                }
                slab[(plane * ngrid_y + grid_y) * ngrid_x + grid_x] = density;
            }
        }
    }
    return slab;
}

//: _assemble_potential + fft_g_to_grid 的串行参考：全网格 V(G)（flat 序 = g_index_glb）。
std::vector<Complex> reference_potential_g_global(adm::CpuCalculationContext& scope) {
    const std::size_t ngrid_x = scope.ngrid_x();
    const std::size_t ngrid_y = scope.ngrid_y();
    const std::size_t ngrid_z = scope.ngrid_z();
    const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
    const std::array<std::size_t, 3> ngrid{ngrid_x, ngrid_y, ngrid_z};
    std::vector<Int> miller(3U * npt, 0);
    EXPECT_TRUE(adm::calc_grid_miller_triples(ngrid, miller));
    std::vector<Complex> potential_g(npt, Complex(0.0, 0.0));
    for (std::size_t flat = 0; flat < npt; ++flat) {
        const Int miller_x = miller[3U * flat];
        const Int miller_y = miller[3U * flat + 1U];
        const Int miller_z = miller[3U * flat + 2U];
        Complex forward(0.0, 0.0); // (1/npt)·Σ_r vxc(r)·e^{-iG·r}
        for (std::size_t point_z = 0; point_z < ngrid_z; ++point_z) {
            for (std::size_t point_y = 0; point_y < ngrid_y; ++point_y) {
                for (std::size_t point_x = 0; point_x < ngrid_x; ++point_x) {
                    const Complex phase = fourier_mode(miller_x, miller_y, miller_z, ngrid_x,
                                                       ngrid_y, ngrid_z, point_x, point_y, point_z);
                    const Complex conjugated_phase = std::conj(phase);
                    forward +=
                        analytic_vxc_grid(point_x, point_y, point_z, ngrid_x, ngrid_y, ngrid_z) *
                        conjugated_phase;
                }
            }
        }
        potential_g[flat] = analytic_vh_g(miller_x, miller_y, miller_z) +
                            forward / static_cast<double>(npt) +
                            analytic_vloc_g(miller_x, miller_y, miller_z);
    }
    return potential_g;
}

//: V(r) = Σ_G V(G)·e^{+iG·r} 在本 rank density slab 上（直接求和，不依赖 C++ FFT）。
std::vector<Complex> reference_potential_grid_local(adm::CpuCalculationContext& scope,
                                                    const std::vector<Complex>& potential_g) {
    const std::size_t ngrid_x = scope.ngrid_x();
    const std::size_t ngrid_y = scope.ngrid_y();
    const std::size_t ngrid_z = scope.ngrid_z();
    const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
    const std::array<std::size_t, 3> ngrid{ngrid_x, ngrid_y, ngrid_z};
    std::vector<Int> miller(3U * npt, 0);
    EXPECT_TRUE(adm::calc_grid_miller_triples(ngrid, miller));
    const adm::FftGridRankPartition& part = scope.partition_density();
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    std::vector<Complex> slab(part.nplane_local * npt_plane, Complex(0.0, 0.0));
    constexpr std::size_t MILLER_STRIDE = 3U;
    for (std::size_t plane = 0; plane < part.nplane_local; ++plane) {
        const std::size_t grid_z = part.plane_start[part.irank] + plane;
        for (std::size_t grid_y = 0; grid_y < ngrid_y; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < ngrid_x; ++grid_x) {
                Complex value(0.0, 0.0);
                for (std::size_t flat = 0; flat < npt; ++flat) {
                    value +=
                        potential_g[flat] * fourier_mode(miller[MILLER_STRIDE * flat],
                                                         miller[MILLER_STRIDE * flat + 1],
                                                         miller[MILLER_STRIDE * flat + 2], ngrid_x,
                                                         ngrid_y, ngrid_z, grid_x, grid_y, grid_z);
                }
                slab[(plane * ngrid_y + grid_y) * ngrid_x + grid_x] = value;
            }
        }
    }
    return slab;
}

//: 按解析三势填 scope staging（Python B1 填充的测试侧替身）。
void fill_staging_from_analytic(adm::CpuCalculationContext& scope) {
    const adm::PlanewaveParallelMapping& map = scope.map_density();
    std::span<Complex> hartree = scope.vh_g();
    std::span<Complex> local = scope.vloc_g();
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        hartree[row] =
            analytic_vh_g(map.g_miller_index[3U * row], map.g_miller_index[3U * row + 1U],
                          map.g_miller_index[3U * row + 2U]);
        local[row] =
            analytic_vloc_g(map.g_miller_index[3U * row], map.g_miller_index[3U * row + 1U],
                            map.g_miller_index[3U * row + 2U]);
    }
    const adm::FftGridRankPartition& part = scope.partition_density();
    const std::size_t ngrid_x = scope.ngrid_x();
    const std::size_t ngrid_y = scope.ngrid_y();
    const std::size_t ngrid_z = scope.ngrid_z();
    std::span<double> exchange_correlation = scope.vxc_grid();
    for (std::size_t plane = 0; plane < part.nplane_local; ++plane) {
        const std::size_t grid_z = part.plane_start[part.irank] + plane;
        for (std::size_t grid_y = 0; grid_y < ngrid_y; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < ngrid_x; ++grid_x) {
                exchange_correlation[(plane * ngrid_y + grid_y) * ngrid_x + grid_x] =
                    analytic_vxc_grid(grid_x, grid_y, grid_z, ngrid_x, ngrid_y, ngrid_z);
            }
        }
    }
}

//: dV 加权的本 rank 电荷贡献（Σρ·dV），返回全局和（allreduce）。
double global_charge(const adm::CommunicationDomain& cd, std::span<const double> density,
                     double volume, std::size_t npt) {
    double local = 0.0;
    for (const double value : density) {
        local += value;
    }
    local *= volume / static_cast<double>(npt);
    double total = 0.0;
    adm::allreduce(cd, &local, &total, 1U);
    return total;
}

// --- 复用 potential_grid golden（仅 P=1 锚定；核网格与 scope setup 网格须一致） ----------------
struct GoldenAnchor {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t ng = 0;
    std::size_t npt_loc = 0;
    std::vector<Int> g_index_glb;
    std::vector<Complex> vh_g;
    std::vector<Complex> vloc_g;
    std::vector<double> vxc_grid;
    std::vector<Complex> potential_g;
    std::vector<Complex> potential_grid;
};

//: golden 是「键 + 若干值」的空白流；标量键直接取值，长数组键为「键 + 计数 + 值」，
//: 计数由 grid/ns 量交叉校验。
bool load_golden_anchor(const std::string& path, GoldenAnchor& golden) {
    Tokens tokens(path);
    if (!tokens.valid()) {
        return false;
    }
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    try {
        while (!tokens.done()) {
            const std::string key = tokens.word();
            if (key == "version" || key == "case" || key == "reference") {
                tokens.word();
            } else if (key == "ngrid") {
                golden.ngrid_x = tokens.size();
                golden.ngrid_y = tokens.size();
                golden.ngrid_z = tokens.size();
            } else if (key == "nrank") {
                nrank = tokens.size();
            } else if (key == "ns_total") {
                ns_total = tokens.size();
            } else if (key == "volume" || key == "rank") {
                tokens.size();
            } else if (key == "stick_len") {
                tokens.advance(ns_total);
            } else if (key == "stick_columns") {
                tokens.advance(2U * ns_total);
            } else if (key == "owner") {
                tokens.advance(ns_total);
            } else if (key == "nplane") {
                tokens.advance(nrank);
            } else if (key == "npt_loc") {
                golden.npt_loc = tokens.size();
            } else if (key == "ng") {
                golden.ng = tokens.size();
            } else if (key == "g_index_fft" || key == "g_index_grid") {
                tokens.size();
                tokens.advance(golden.ng);
            } else if (key == "g_index_glb") {
                tokens.size();
                golden.g_index_glb = tokens.int_list(golden.ng);
            } else if (key == "g_miller_index") {
                tokens.size();
                tokens.advance(3U * golden.ng);
            } else if (key == "vh_g") {
                tokens.size();
                golden.vh_g = tokens.complex_list(golden.ng);
            } else if (key == "vloc_g") {
                tokens.size();
                golden.vloc_g = tokens.complex_list(golden.ng);
            } else if (key == "vxc_grid") {
                tokens.size();
                golden.vxc_grid = tokens.real_list(golden.npt_loc);
            } else if (key == "rho_grid" || key == "vxc_only") {
                tokens.size();
                // rho_grid 为实数网格（npt_loc 个），vxc_only 为复数 G 空间（ng 个对）。
                tokens.advance(key == "rho_grid" ? golden.npt_loc : 2U * golden.ng);
            } else if (key == "potential_g") {
                tokens.size();
                golden.potential_g = tokens.complex_list(golden.ng);
            } else if (key == "potential_grid") {
                tokens.size();
                golden.potential_grid = tokens.complex_list(golden.npt_loc);
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.ng > 0 && golden.npt_loc > 0 && golden.g_index_glb.size() == golden.ng &&
           golden.vh_g.size() == golden.ng && golden.vloc_g.size() == golden.ng &&
           golden.potential_g.size() == golden.ng && golden.vxc_grid.size() == golden.npt_loc &&
           golden.potential_grid.size() == golden.npt_loc;
}

//: 4 包装与手工 free-chain 的同输入直调（G1 用；不经过包装）。
void free_chain_density(adm::CpuCalculationContext& scope, std::size_t ik,
                        std::span<const Complex> wfc_borrowed, std::span<const double> occupation,
                        std::span<double> rho_output) {
    adm::calc_rho_from_wfc(scope.comm(), scope.partition_wave(), scope.map_wave(ik),
                           scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                           scope.stick_columns_wave(), wfc_borrowed, occupation, scope.volume(),
                           rho_output, scope.slab_work(), scope.stick_work_wave(), scope.send_buf(),
                           scope.recv_buf(), scope.plans_wave(), scope.validate_taken_wave(),
                           scope.validate_locals_wave(), scope.validate_counts_wave());
}

void free_chain_potential(adm::CpuCalculationContext& scope, std::span<const Complex> hartree,
                          std::span<const double> exchange_correlation,
                          std::span<const Complex> local, std::span<Complex> potential_output,
                          std::span<Complex> complex_scratch, std::span<Complex> g_scratch) {
    adm::calc_potential_grid(scope.comm(), scope.partition_density(), scope.map_density(),
                             scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                             scope.stick_columns_density(), hartree, exchange_correlation, local,
                             potential_output, complex_scratch, g_scratch, scope.slab_work(),
                             scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                             scope.plans_density(), scope.validate_taken_density(),
                             scope.validate_locals_density(), scope.validate_counts_density());
}

} // namespace

// ============================================================================================
// G1：4 包装 vs 手工自由链（同输入逐位一致；staging 先 POISON 证明核真消费/覆盖）
// ============================================================================================
TEST(ContextFields, WrapperMatchesFreeChain) {
    Scenario scenario = hydrogen_like();
    constexpr std::size_t NBAND = 3;
    constexpr std::size_t EXPANSION_FACTOR = 2;

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    fill_kinetic_shifted(scope, scenario.k_cart);
    fill_synthetic_kb(scope);
    fill_analytic_potential(scope, 0.25, 0.05);

    const std::size_t ik = 0;
    const std::size_t ng = scope.map_wave(ik).ngmax;
    const std::vector<double> occupation = {2.0, 1.5, 0.75};
    write_band_pattern(scope, ik, NBAND);
    const std::span<const Complex> wavefunction =
        std::span<const Complex>(scope.wfc(ik).data(), NBAND * ng);

    // ① ρ_k：先 POISON 输出缓冲，包装覆盖写后必须等于自由链结果（非 POISON）。
    std::fill(scope.rho_grid().begin(), scope.rho_grid().end(), POISON.real());
    adm::context_rho_from_wfc(scope, ik, wavefunction, occupation);
    const std::vector<double> wrapper_density(scope.rho_grid().begin(), scope.rho_grid().end());
    std::vector<double> free_density(wrapper_density.size(), 0.0);
    free_chain_density(scope, ik, wavefunction, occupation, free_density);
    EXPECT_EQ(compare_reals(wrapper_density, free_density).mismatches, 0U)
        << "context_rho_from_wfc 与自由链不逐位相等";
    double density_largest = 0.0;
    (void)relative_real_difference(wrapper_density, free_density, density_largest);
    EXPECT_GT(
        compare_reals(wrapper_density, std::vector<double>(wrapper_density.size(), POISON.real()))
            .mismatches,
        0U)
        << "ρ 核未覆盖写（仍是 POISON）";

    // ② V(r)：staging POISON→解析填充；scratch POISON 也不能泄漏进结果。
    fill_staging_from_analytic(scope);
    std::fill(scope.vxc_complex().begin(), scope.vxc_complex().end(), POISON);
    std::fill(scope.vxc_g().begin(), scope.vxc_g().end(), POISON);
    adm::context_potential_grid(scope);
    const std::vector<Complex> wrapper_potential(scope.potential_grid().begin(),
                                                 scope.potential_grid().end());
    const std::vector<Complex> wrapper_potential_g(scope.vxc_g().begin(), scope.vxc_g().end());
    std::vector<Complex> free_potential(wrapper_potential.size(), Complex(0.0, 0.0));
    std::vector<Complex> free_complex_scratch(wrapper_potential.size(), Complex(0.0, 0.0));
    std::vector<Complex> free_g_scratch(wrapper_potential_g.size(), Complex(0.0, 0.0));
    free_chain_potential(scope, scope.vh_g(), scope.vxc_grid(), scope.vloc_g(), free_potential,
                         free_complex_scratch, free_g_scratch);
    EXPECT_EQ(compare_spans(wrapper_potential, free_potential).mismatches, 0U)
        << "context_potential_grid 的 V(r) 与自由链不逐位相等";
    EXPECT_EQ(compare_spans(wrapper_potential_g, free_g_scratch).mismatches, 0U)
        << "context_potential_grid 的 V(G) 与自由链不逐位相等";

    // ③ FFT 往返：包装 vs 自由链逐位一致（正向 + 逆向各一次）。
    std::span<Complex> complex_field = scope.rho_complex();
    for (std::size_t position = 0; position < complex_field.size(); ++position) {
        complex_field[position] = Complex(std::cos(0.11 * static_cast<double>(position)),
                                          std::sin(0.17 * static_cast<double>(position)));
    }
    std::vector<Complex> wrapper_g(scope.ng_local_density(), Complex(0.0, 0.0));
    adm::context_grid_to_g(scope, complex_field, wrapper_g);
    std::vector<Complex> free_g(scope.ng_local_density(), Complex(0.0, 0.0));
    adm::fft_grid_to_g(scope.comm(), scope.partition_density(), scope.map_density(),
                       scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                       scope.stick_columns_density(), complex_field, free_g, scope.slab_work(),
                       scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                       scope.plans_density(), scope.validate_taken_density(),
                       scope.validate_locals_density(), scope.validate_counts_density());
    EXPECT_EQ(compare_spans(wrapper_g, free_g).mismatches, 0U)
        << "context_grid_to_g 与自由链不逐位相等";

    for (std::size_t row = 0; row < wrapper_g.size(); ++row) {
        wrapper_g[row] = band_coefficient(0, static_cast<Int>(row), 0, 1);
    }
    std::vector<Complex> wrapper_grid(complex_field.size(), Complex(0.0, 0.0));
    adm::context_g_to_grid(scope, wrapper_g, wrapper_grid);
    std::vector<Complex> free_grid(complex_field.size(), Complex(0.0, 0.0));
    adm::fft_g_to_grid(scope.comm(), scope.partition_density(), scope.map_density(),
                       scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                       scope.stick_columns_density(), wrapper_g, free_grid, scope.slab_work(),
                       scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                       scope.plans_density(), scope.validate_taken_density(),
                       scope.validate_locals_density(), scope.validate_counts_density());
    EXPECT_EQ(compare_spans(wrapper_grid, free_grid).mismatches, 0U)
        << "context_g_to_grid 与自由链不逐位相等";
}

// ============================================================================================
// G2：端到端对 Python 串行参考（density.py / _assemble_potential 公式）+ P=1 golden 锚定
// ============================================================================================
TEST(ContextFields, EndToEndVsPython) {
    const double reference_tol = adm_test::select_tol(REFERENCE_SERIAL_TOL, REFERENCE_MPI_TOL);
    const double golden_tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const double charge_tol = adm_test::select_tol(CHARGE_SERIAL_TOL, CHARGE_MPI_TOL);
    for (const Scenario& scenario : {hydrogen_like(), silicon_like(), two_k_scenario()}) {
        constexpr std::size_t NBAND = 3;
        constexpr std::size_t EXPANSION_FACTOR = 2;
        adm::CpuCalculationContext scope;
        prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
        fill_kinetic_shifted(scope, scenario.k_cart);
        fill_synthetic_kb(scope);

        const std::size_t ik = 0;
        const std::size_t ng = scope.map_wave(ik).ngmax;
        const std::size_t npt = scope.ngrid_x() * scope.ngrid_y() * scope.ngrid_z();
        const std::vector<double> occupation = {2.0, 1.5, 0.75};
        const Sphere sphere = wave_sphere(scope, scenario, ik);
        const std::vector<double> norms = band_norms(sphere, NBAND);
        write_band_pattern(scope, ik, NBAND, norms);
        const std::span<const Complex> wavefunction =
            std::span<const Complex>(scope.wfc(ik).data(), NBAND * ng);

        // ① ρ_k 对 density.py 串行公式（直接 Fourier 和）。
        adm::context_rho_from_wfc(scope, ik, wavefunction, occupation);
        const std::vector<double> reference_density =
            reference_density_slab(scope, sphere, NBAND, occupation, norms);
        ASSERT_EQ(reference_density.size(), scope.rho_grid().size());
        double density_largest = 0.0;
        const double density_difference = relative_real_difference(
            scope.rho_grid(),
            std::span<const double>(reference_density.data(), reference_density.size()),
            density_largest);
        EXPECT_LE(density_difference, reference_tol)
            << "ρ_k 对 Python 参考相对偏差 " << density_difference << "（最大绝对差 "
            << density_largest << "）";

        // ② 电荷守恒：Σρ_k·dV（allreduce）== Σocc。
        double expected_charge = 0.0;
        for (const double value : occupation) {
            expected_charge += value;
        }
        const double density_charge =
            global_charge(scope.comm(), scope.rho_grid(), scope.volume(), npt);
        EXPECT_LE(std::abs(density_charge - expected_charge),
                  charge_tol * std::abs(expected_charge) + CHARGE_FLOOR)
            << "ρ_k 电荷 " << density_charge << " ≠ Σocc " << expected_charge;

        // ③ V(r)/V(G) 对 _assemble_potential 串行参考（正向 vxc FFT + 逆变换直接求和）。
        fill_staging_from_analytic(scope);
        adm::context_potential_grid(scope);
        const std::vector<Complex> reference_g = reference_potential_g_global(scope);
        const std::vector<Complex> reference_grid =
            reference_potential_grid_local(scope, reference_g);
        const adm::PlanewaveParallelMapping& density_map = scope.map_density();
        std::vector<Complex> reference_local_g(density_map.ngmax, Complex(0.0, 0.0));
        for (std::size_t row = 0; row < density_map.ngmax; ++row) {
            reference_local_g[row] =
                reference_g[static_cast<std::size_t>(density_map.g_index_glb[row])];
        }
        double potential_g_largest = 0.0;
        const double potential_g_difference =
            relative_complex_difference(scope.vxc_g(), reference_local_g, potential_g_largest);
        EXPECT_LE(potential_g_difference, reference_tol)
            << "V(G) 对 Python 参考相对偏差 " << potential_g_difference;
        double potential_grid_largest = 0.0;
        const double potential_grid_difference = relative_complex_difference(
            scope.potential_grid(), reference_grid, potential_grid_largest);
        EXPECT_LE(potential_grid_difference, reference_tol)
            << "V(r) 对 Python 参考相对偏差 " << potential_grid_difference;

        // ④ Python k-累加（rho_grid += w_k·ρ_k，本地 elementwise 无 allreduce）电荷守恒。
        if (scope.nk() >= 2U) {
            std::vector<double> accumulated(scope.rho_grid().size(), 0.0);
            const std::vector<double> weights = {0.5, 0.5};
            double expected_accumulated = 0.0;
            for (std::size_t ik_index = 0; ik_index < 2U; ++ik_index) {
                const std::size_t local_ng = scope.map_wave(ik_index).ngmax;
                const Sphere local_sphere = wave_sphere(scope, scenario, ik_index);
                const std::vector<double> local_norms = band_norms(local_sphere, NBAND);
                write_band_pattern(scope, ik_index, NBAND, local_norms);
                adm::context_rho_from_wfc(
                    scope, ik_index,
                    std::span<const Complex>(scope.wfc(ik_index).data(), NBAND * local_ng),
                    occupation);
                for (std::size_t position = 0; position < accumulated.size(); ++position) {
                    accumulated[position] += weights[ik_index] * scope.rho_grid()[position];
                }
                expected_accumulated += weights[ik_index] * expected_charge;
            }
            const double accumulated_charge =
                global_charge(scope.comm(), accumulated, scope.volume(), npt);
            EXPECT_LE(std::abs(accumulated_charge - expected_accumulated),
                      charge_tol * std::abs(expected_accumulated) + CHARGE_FLOOR)
                << "k-累加后电荷 " << accumulated_charge << " ≠ " << expected_accumulated;
        }
    }

    // ⑤ P=1 复用既有 potential_grid golden（真 Python numpy 参考；网格与划分须一致）。
    const adm::CommunicationDomain domain;
    if (domain.size() == 1) {
        GoldenAnchor golden;
        const std::string path = std::string(ADM_TEST_DATA_DIR) + "/potential_grid/h_cubic_p1.txt";
        ASSERT_TRUE(load_golden_anchor(path, golden)) << path;
        const std::vector<double> lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
        const std::vector<double> k_cart = {0.31, -0.47, 0.23};
        adm::CpuCalculationContext anchor;
        anchor.init(1);
        anchor.setup(lattice, 2.0, k_cart);
        anchor.prepare_potential();
        ASSERT_EQ(anchor.ngrid_x(), golden.ngrid_x);
        ASSERT_EQ(anchor.ngrid_y(), golden.ngrid_y);
        ASSERT_EQ(anchor.ngrid_z(), golden.ngrid_z);
        ASSERT_EQ(anchor.ng_local_density(), golden.ng);
        for (std::size_t row = 0; row < golden.ng; ++row) {
            ASSERT_EQ(anchor.map_density().g_index_glb[row], golden.g_index_glb[row]);
        }
        std::copy(golden.vh_g.begin(), golden.vh_g.end(), anchor.vh_g().begin());
        std::copy(golden.vloc_g.begin(), golden.vloc_g.end(), anchor.vloc_g().begin());
        std::copy(golden.vxc_grid.begin(), golden.vxc_grid.end(), anchor.vxc_grid().begin());
        adm::context_potential_grid(anchor);
        double grid_largest = 0.0;
        const double grid_difference = relative_complex_difference(
            anchor.potential_grid(),
            std::span<const Complex>(golden.potential_grid.data(), golden.potential_grid.size()),
            grid_largest);
        EXPECT_LE(grid_difference, golden_tol) << "P=1 golden V(r) 相对偏差 " << grid_difference;
        double anchor_g_largest = 0.0;
        const double anchor_g_difference = relative_complex_difference(
            anchor.vxc_g(),
            std::span<const Complex>(golden.potential_g.data(), golden.potential_g.size()),
            anchor_g_largest);
        EXPECT_LE(anchor_g_difference, golden_tol)
            << "P=1 golden V(G) 相对偏差 " << anchor_g_difference;
    }
}

// ============================================================================================
// G3：热路径零额外分配（包装与 free-chain 同口径；rho/potential/fft 无 applier 豁免）
// ============================================================================================
TEST(ContextFields, ZeroHotPathAlloc) {
    Scenario scenario = hydrogen_like();
    constexpr std::size_t NBAND = 2;
    constexpr std::size_t EXPANSION_FACTOR = 2;

    EXPECT_EQ(count_allocations([] { std::vector<Complex> scratch(64); }), 1U);

    std::size_t prepare_allocations = 0;
    std::size_t lifetime_outstanding = 0;
    {
        AllocationProbe probe;
        {
            adm::CpuCalculationContext lifetime;
            lifetime.init(1);
            lifetime.setup(scenario.lattice, scenario.cutoff, scenario.k_cart);
            const std::size_t before = probe.count();
            lifetime.prepare_rho();
            lifetime.prepare_potential();
            prepare_allocations = probe.count() - before;
        }
        lifetime_outstanding = probe.outstanding();
    }
    EXPECT_GT(prepare_allocations, 0U) << "prepare_rho/prepare_potential 必须一次性建好驻留缓冲";
    EXPECT_EQ(lifetime_outstanding, 0U) << "scope 析构后仍有未释放分配（含 T3b C 组/ρ staging）";

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    fill_kinetic_shifted(scope, scenario.k_cart);
    fill_synthetic_kb(scope);
    fill_staging_from_analytic(scope);
    const std::size_t ik = 0;
    const std::size_t local_ng = scope.map_wave(ik).ngmax;
    const std::size_t slab_count = scope.nplane_local() * scope.ngrid_x() * scope.ngrid_y();
    const std::vector<double> occupation = {2.0, 1.5};
    write_band_pattern(scope, ik, NBAND);
    const std::span<const Complex> wavefunction =
        std::span<const Complex>(scope.wfc(ik).data(), NBAND * local_ng);

    // ρ 包装 vs 自由链（输出缓冲两侧都在计数区外）。
    std::vector<double> free_density(slab_count, 0.0);
    const std::size_t rho_wrapper_allocations =
        count_allocations([&] { adm::context_rho_from_wfc(scope, ik, wavefunction, occupation); });
    const std::size_t rho_chain_allocations = count_allocations(
        [&] { free_chain_density(scope, ik, wavefunction, occupation, free_density); });
    EXPECT_EQ(rho_wrapper_allocations, 0U)
        << "ρ 包装热路径分配 " << rho_wrapper_allocations << " ≠ 0（ADR-0079 D4 全零门）";
    EXPECT_EQ(rho_wrapper_allocations, rho_chain_allocations)
        << "ρ 包装热路径分配 " << rho_wrapper_allocations << " ≠ 基线 " << rho_chain_allocations;

    // potential 包装 vs 自由链。
    std::vector<Complex> free_potential(slab_count, Complex(0.0, 0.0));
    std::vector<Complex> free_complex_scratch(slab_count, Complex(0.0, 0.0));
    std::vector<Complex> free_g_scratch(scope.ng_local_density(), Complex(0.0, 0.0));
    const std::size_t potential_wrapper_allocations =
        count_allocations([&] { adm::context_potential_grid(scope); });
    const std::size_t potential_chain_allocations = count_allocations([&] {
        free_chain_potential(scope, scope.vh_g(), scope.vxc_grid(), scope.vloc_g(), free_potential,
                             free_complex_scratch, free_g_scratch);
    });
    EXPECT_EQ(potential_wrapper_allocations, 0U)
        << "potential 包装热路径分配 " << potential_wrapper_allocations << " ≠ 0（ADR-0079 D4）";
    EXPECT_EQ(potential_wrapper_allocations, potential_chain_allocations)
        << "potential 包装热路径分配 " << potential_wrapper_allocations << " ≠ 基线 "
        << potential_chain_allocations;

    // FFT 包装 vs 自由链（两个方向）。
    std::vector<Complex> free_g(scope.ng_local_density(), Complex(0.0, 0.0));
    std::vector<Complex> free_grid(slab_count, Complex(0.0, 0.0));
    const std::size_t forward_wrapper_allocations =
        count_allocations([&] { adm::context_grid_to_g(scope, scope.rho_complex(), free_g); });
    const std::size_t forward_chain_allocations = count_allocations([&] {
        adm::fft_grid_to_g(scope.comm(), scope.partition_density(), scope.map_density(),
                           scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                           scope.stick_columns_density(), scope.rho_complex(), free_g,
                           scope.slab_work(), scope.stick_work_density(), scope.send_buf(),
                           scope.recv_buf(), scope.plans_density(), scope.validate_taken_density(),
                           scope.validate_locals_density(), scope.validate_counts_density());
    });
    EXPECT_EQ(forward_wrapper_allocations, 0U)
        << "fft_grid_to_g 包装热路径分配 " << forward_wrapper_allocations << " ≠ 0（ADR-0079 D4）";
    EXPECT_EQ(forward_wrapper_allocations, forward_chain_allocations)
        << "fft_grid_to_g 包装热路径分配 " << forward_wrapper_allocations << " ≠ 基线 "
        << forward_chain_allocations;
    const std::size_t backward_wrapper_allocations =
        count_allocations([&] { adm::context_g_to_grid(scope, free_g, free_grid); });
    const std::size_t backward_chain_allocations = count_allocations([&] {
        adm::fft_g_to_grid(scope.comm(), scope.partition_density(), scope.map_density(),
                           scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                           scope.stick_columns_density(), free_g, free_grid, scope.slab_work(),
                           scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                           scope.plans_density(), scope.validate_taken_density(),
                           scope.validate_locals_density(), scope.validate_counts_density());
    });
    EXPECT_EQ(backward_wrapper_allocations, 0U)
        << "fft_g_to_grid 包装热路径分配 " << backward_wrapper_allocations << " ≠ 0（ADR-0079 D4）";
    EXPECT_EQ(backward_wrapper_allocations, backward_chain_allocations)
        << "fft_g_to_grid 包装热路径分配 " << backward_wrapper_allocations << " ≠ 基线 "
        << backward_chain_allocations;
}

// ============================================================================================
// G4：staging 真被消费（取错势/错 k/置零反向断言 + ρ 覆盖写语义 + vxc_g == V(G)）
// ============================================================================================
TEST(ContextFields, StagingConsumption) {
    const double reference_tol = adm_test::select_tol(REFERENCE_SERIAL_TOL, REFERENCE_MPI_TOL);
    Scenario scenario = two_k_scenario();
    constexpr std::size_t NBAND = 2;
    constexpr std::size_t EXPANSION_FACTOR = 2;

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    fill_kinetic_shifted(scope, scenario.k_cart);
    fill_synthetic_kb(scope);
    fill_analytic_potential(scope, 0.25, 0.05);
    ASSERT_EQ(scope.nk(), 2U);

    const std::vector<double> occupation = {2.0, 2.0};
    const std::size_t ng_first = scope.map_wave(0).ngmax;
    const std::size_t ng_second = scope.map_wave(1).ngmax;

    // ① ρ 覆盖写语义：第二 k 的结果不得残留第一 k 的贡献；重复调用逐位稳定。
    write_band_pattern(scope, 0, NBAND);
    adm::context_rho_from_wfc(
        scope, 0, std::span<const Complex>(scope.wfc(0).data(), NBAND * ng_first), occupation);
    const std::vector<double> density_first(scope.rho_grid().begin(), scope.rho_grid().end());
    write_band_pattern(scope, 1, NBAND);
    adm::context_rho_from_wfc(
        scope, 1, std::span<const Complex>(scope.wfc(1).data(), NBAND * ng_second), occupation);
    const std::vector<double> density_second(scope.rho_grid().begin(), scope.rho_grid().end());
    adm::context_rho_from_wfc(
        scope, 1, std::span<const Complex>(scope.wfc(1).data(), NBAND * ng_second), occupation);
    const std::vector<double> density_repeat(scope.rho_grid().begin(), scope.rho_grid().end());
    EXPECT_EQ(compare_reals(density_second, density_repeat).mismatches, 0U)
        << "ρ 第二次调用残留前次累加（应为覆盖写）";
    if (ng_first == ng_second) {
        EXPECT_GT(compare_reals(density_first, density_second).mismatches, 0U)
            << "两个不同 k 的 ρ_k 逐位相同 ⇒ wfc 借用视图未被消费";
        // 取错 k：ik=0 配 k=1 的 wfc 行 ⇒ 结果必须改变。
        const std::vector<double> correct(scope.rho_grid().begin(), scope.rho_grid().end());
        adm::context_rho_from_wfc(
            scope, 0, std::span<const Complex>(scope.wfc(1).data(), NBAND * ng_first), occupation);
        EXPECT_GT(compare_reals(correct, scope.rho_grid()).mismatches, 0U)
            << "取错 k 的 wfc 行结果不变 ⇒ wfc 未被消费";
    }

    // ② 三势 staging 被消费：逐项置零 ⇒ V(r) 必须改变（vh 与 vloc 在求和里对称，故用置零
    //    而非互换来区分「漏掉某一路」；互换 addend 在数学上恒等，无法作为消费证据）。
    fill_staging_from_analytic(scope);
    adm::context_potential_grid(scope);
    const std::vector<Complex> baseline(scope.potential_grid().begin(),
                                        scope.potential_grid().end());
    const std::vector<Complex> saved_vh(scope.vh_g().begin(), scope.vh_g().end());
    std::fill(scope.vh_g().begin(), scope.vh_g().end(), Complex(0.0, 0.0));
    adm::context_potential_grid(scope);
    EXPECT_GT(compare_spans(baseline, scope.potential_grid()).largest, 1e-6)
        << "vh_g 置零后 V(r) 不变 ⇒ Hartree staging 未被消费";
    std::copy(saved_vh.begin(), saved_vh.end(), scope.vh_g().begin());

    fill_staging_from_analytic(scope);
    adm::context_potential_grid(scope);
    const std::vector<Complex> baseline_local(scope.potential_grid().begin(),
                                              scope.potential_grid().end());
    std::fill(scope.vloc_g().begin(), scope.vloc_g().end(), Complex(0.0, 0.0));
    adm::context_potential_grid(scope);
    EXPECT_GT(compare_spans(baseline_local, scope.potential_grid()).largest, 1e-6)
        << "vloc_g 置零后 V(r) 不变 ⇒ 局域势 staging 未被消费";

    // ③ vxc staging 置零 ⇒ V(r) 必须改变。
    fill_staging_from_analytic(scope);
    adm::context_potential_grid(scope);
    const std::vector<Complex> baseline_restored(scope.potential_grid().begin(),
                                                 scope.potential_grid().end());
    std::fill(scope.vxc_grid().begin(), scope.vxc_grid().end(), 0.0);
    adm::context_potential_grid(scope);
    EXPECT_GT(compare_spans(baseline_restored, scope.potential_grid()).largest, 1e-6)
        << "vxc_grid 置零后 V(r) 不变 ⇒ vxc staging 未被消费";

    // ④ 返回后 vxc_g == V(G)（对 _assemble_potential 串行参考）。
    fill_staging_from_analytic(scope);
    adm::context_potential_grid(scope);
    const std::vector<Complex> reference_g = reference_potential_g_global(scope);
    std::vector<Complex> reference_local_g(scope.map_density().ngmax, Complex(0.0, 0.0));
    for (std::size_t row = 0; row < scope.map_density().ngmax; ++row) {
        reference_local_g[row] =
            reference_g[static_cast<std::size_t>(scope.map_density().g_index_glb[row])];
    }
    double g_largest = 0.0;
    EXPECT_LE(relative_complex_difference(scope.vxc_g(), reference_local_g, g_largest),
              reference_tol)
        << "返回后 vxc_g 不持 V(G)（最大绝对差 " << g_largest << "）";
}

// ============================================================================================
// G5：prepare/setup 守卫（death test；MPI 活跃合法 skip 循 T3a 先例）
// ============================================================================================
TEST(ContextFields, PrepareGuard) {
    const adm::CommunicationDomain domain;
    if (domain.size() != 1) {
        GTEST_SKIP() << "prepare 守卫 death test 只在单进程钉（MPI 多进程 forked 子进程不稳定）";
    }
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.31, -0.47, 0.23};
    const std::vector<int> angular_momenta = {0, 0, 1};
    constexpr std::size_t NBAND = 2;

    // ① 未 setup 调 fft 包装（setup_done 守卫）。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            adm::context_grid_to_g(scope, std::span<const Complex>(), std::span<Complex>());
        },
        "");
    // ② 未 prepare_potential 调 potential 包装。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            adm::context_potential_grid(scope);
        },
        "");
    // ③ 未 prepare_eigensolve 调 ρ 包装。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_rho();
            adm::context_rho_from_wfc(scope, 0, std::span<const Complex>(),
                                      std::span<const double>());
        },
        "");
    // ④ ik 越界（nk == 1）。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_rho();
            adm::context_rho_from_wfc(scope, 3, std::span<const Complex>(),
                                      std::span<const double>());
        },
        "");
    // ⑤ 重 setup（F7）令 prepare_potential 失效 ⇒ 拒。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_potential();
            std::vector<double> other_k(3U, 0.0);
            other_k[0] = -0.31;
            other_k[1] = 0.47;
            other_k[2] = -0.23;
            scope.setup(cubic, 1.0, other_k);
            adm::context_potential_grid(scope);
        },
        "");

    // 对照组：完整 prepare 后四个包装均不触发守卫。
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    scope.prepare_eigensolve(NBAND, 2);
    scope.prepare_kb(angular_momenta, 2);
    scope.prepare_rho();
    scope.prepare_potential();
    const std::size_t ng = scope.map_wave(0).ngmax;
    ASSERT_GT(ng, 0U);
    const std::vector<double> occupation = {1.0, 1.0};
    std::vector<Complex> wavefunction(NBAND * ng, Complex(0.0, 0.0));
    EXPECT_NO_THROW(adm::context_rho_from_wfc(
        scope, 0, std::span<const Complex>(wavefunction.data(), wavefunction.size()), occupation));
    EXPECT_NO_THROW(adm::context_potential_grid(scope));
    const std::size_t slab_count = scope.nplane_local() * scope.ngrid_x() * scope.ngrid_y();
    std::vector<Complex> field_grid(slab_count, Complex(0.0, 0.0));
    std::vector<Complex> field_g(scope.ng_local_density(), Complex(0.0, 0.0));
    EXPECT_NO_THROW(adm::context_grid_to_g(scope, field_grid, field_g));
    EXPECT_NO_THROW(adm::context_g_to_grid(scope, field_g, field_grid));
}

// ============================================================================================
// G6：全驻留一步 SCF 闭环（eigensolve→rho→Python 累加/填 staging→potential→再 eigensolve）
// ============================================================================================
TEST(ContextFields, ResidentScfStep) {
    const double reference_tol = adm_test::select_tol(REFERENCE_SERIAL_TOL, REFERENCE_MPI_TOL);
    const double charge_tol = adm_test::select_tol(CHARGE_SERIAL_TOL, CHARGE_MPI_TOL);
    Scenario scenario = two_k_scenario();
    constexpr std::size_t NBAND = 2;
    constexpr std::size_t EXPANSION_FACTOR = 2;
    const std::vector<double> weights = {0.5, 0.5};
    const std::vector<double> occupation = {2.0, 2.0};

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    fill_kinetic_shifted(scope, scenario.k_cart);
    fill_synthetic_kb(scope);
    fill_analytic_potential(scope, 0.25, 0.05);
    ASSERT_EQ(scope.nk(), 2U);

    const std::size_t npt = scope.ngrid_x() * scope.ngrid_y() * scope.ngrid_z();

    // 首次 eigensolve（冷启动）。
    std::vector<double> first_evals;
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        write_initial_guess(scope, ik, NBAND);
        std::array<bool, 8> converged{};
        std::array<double, 8> residual_norms{};
        std::size_t niter = 0;
        // 合成算符（随机 KB 投影子/耦合）在带 1 上有一处残差平台（>1e-6）：旧判据静默返回
        // OK，ADR-0083 D3 起如实返回 NOT_CONVERGED（结果仍是末轮最佳估计、带残差诊断）。
        // 本测试只验驻留一步 SCF 流水线（ρ/势/往返），两种核结果态都合法。
        const adm::DavidsonStatus first_status = adm::context_eigensolve(
            scope, ik, NBAND, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE, 200, EXPANSION_FACTOR, 0,
            std::span<bool>(converged.data(), NBAND),
            std::span<double>(residual_norms.data(), NBAND), niter);
        ASSERT_TRUE(first_status == adm::DavidsonStatus::OK ||
                    first_status == adm::DavidsonStatus::NOT_CONVERGED)
            << "ik=" << ik << " status=" << static_cast<int>(first_status)
            << " niter=" << niter << " residual[0]=" << residual_norms[0]
            << " residual[1]=" << residual_norms[1];
        for (std::size_t band = 0; band < NBAND; ++band) {
            ASSERT_TRUE(std::isfinite(residual_norms[band]));
        }
        first_evals.push_back(scope.evals(ik)[0]);
    }

    // 逐 k 求 ρ_k（占用本征矢前缀），Python 侧 k-加权累加。
    std::vector<double> accumulated(scope.rho_grid().size(), 0.0);
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        const std::size_t ng = scope.map_wave(ik).ngmax;
        adm::context_rho_from_wfc(
            scope, ik, std::span<const Complex>(scope.wfc(ik).data(), NBAND * ng), occupation);
        for (std::size_t position = 0; position < accumulated.size(); ++position) {
            accumulated[position] += weights[ik] * scope.rho_grid()[position];
        }
    }
    double expected_charge = 0.0;
    for (const double value : occupation) {
        expected_charge += value;
    }
    expected_charge *= (weights[0] + weights[1]);
    const double accumulated_charge = global_charge(scope.comm(), accumulated, scope.volume(), npt);
    EXPECT_LE(std::abs(accumulated_charge - expected_charge),
              charge_tol * std::abs(expected_charge) + CHARGE_FLOOR)
        << "驻留闭环电荷 " << accumulated_charge << " ≠ " << expected_charge;

    // Python 侧实→复加宽（非热点）→ 独立 FFT 正向原语得 ρ(G) → 逆变换往返校验。
    std::span<Complex> complex_density = scope.rho_complex();
    for (std::size_t position = 0; position < accumulated.size(); ++position) {
        complex_density[position] = Complex(accumulated[position], 0.0);
    }
    adm::context_grid_to_g(scope, complex_density, scope.rho_g());
    std::vector<Complex> roundtrip(accumulated.size(), Complex(0.0, 0.0));
    adm::context_g_to_grid(scope, scope.rho_g(), roundtrip);
    double roundtrip_largest = 0.0;
    EXPECT_LE(relative_complex_difference(roundtrip, complex_density, roundtrip_largest),
              reference_tol)
        << "ρ(G) 往返相对偏差 " << roundtrip_largest;

    // Python 侧三势 numpy 填充（测试替身）：Hartree 4πρ(G)/g²、局域解析、LDA 型 vxc。
    const adm::PlanewaveParallelMapping& density_map = scope.map_density();
    std::span<Complex> hartree = scope.vh_g();
    std::span<Complex> local = scope.vloc_g();
    const std::span<Complex> density_g = scope.rho_g();
    for (std::size_t row = 0; row < density_map.ngmax; ++row) {
        const Int miller_x = density_map.g_miller_index[3U * row];
        const Int miller_y = density_map.g_miller_index[3U * row + 1U];
        const Int miller_z = density_map.g_miller_index[3U * row + 2U];
        double g_squared = 0.0;
        for (std::size_t direction = 0; direction < 3U; ++direction) {
            const double g_cart =
                static_cast<double>(miller_x) * scope.reciprocal()[direction * 3U + 0U] +
                static_cast<double>(miller_y) * scope.reciprocal()[direction * 3U + 1U] +
                static_cast<double>(miller_z) * scope.reciprocal()[direction * 3U + 2U];
            g_squared += g_cart * g_cart;
        }
        hartree[row] = g_squared > 0.0 ? FOUR_PI * density_g[row] / g_squared : Complex(0.0, 0.0);
        local[row] = analytic_vloc_g(miller_x, miller_y, miller_z);
    }
    const adm::FftGridRankPartition& density_part = scope.partition_density();
    std::span<double> exchange_correlation = scope.vxc_grid();
    for (std::size_t plane = 0; plane < density_part.nplane_local; ++plane) {
        for (std::size_t grid_y = 0; grid_y < scope.ngrid_y(); ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < scope.ngrid_x(); ++grid_x) {
                const std::size_t position =
                    (plane * scope.ngrid_y() + grid_y) * scope.ngrid_x() + grid_x;
                const double density = accumulated[position];
                const double root_density = std::cbrt(density > 0.0 ? density : 0.0);
                exchange_correlation[position] = -0.75 * root_density;
            }
        }
    }
    adm::context_potential_grid(scope);
    for (const Complex value : scope.potential_grid()) {
        ASSERT_TRUE(std::isfinite(value.real()) && std::isfinite(value.imag()));
    }

    // 再 eigensolve：势已由驻留栈更新，本征值必须改变且仍收敛。
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        std::array<bool, 8> converged{};
        std::array<double, 8> residual_norms{};
        std::size_t niter = 0;
        const adm::DavidsonStatus second_status = adm::context_eigensolve(
            scope, ik, NBAND, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE, 200, EXPANSION_FACTOR, 0,
            std::span<bool>(converged.data(), NBAND),
            std::span<double>(residual_norms.data(), NBAND), niter);
        ASSERT_TRUE(second_status == adm::DavidsonStatus::OK ||
                    second_status == adm::DavidsonStatus::NOT_CONVERGED)
            << "ik=" << ik << " status=" << static_cast<int>(second_status);
        EXPECT_GT(std::abs(scope.evals(ik)[0] - first_evals[ik]), 1e-6)
            << "ik=" << ik << " 更新势后本征值未改变";
    }

    // 空 occupation（nb=0）退化：所有 rank 一起进，ρ 输出全零。
    adm::context_rho_from_wfc(scope, 0, std::span<const Complex>(), std::span<const double>());
    double largest_density = 0.0;
    for (const double value : scope.rho_grid()) {
        largest_density = std::max(largest_density, std::abs(value));
    }
    EXPECT_EQ(largest_density, 0.0) << "空 occupation 的 ρ_k 应精确为零";

    // 零棒/零行 rank：本 rank 若无本地波函数行，上面的所有集合调用已走退化路径。
    double local_zero_rows = scope.map_wave(0).ngmax == 0U ? 1.0 : 0.0;
    double zero_row_ranks = 0.0;
    adm::allreduce(scope.comm(), &local_zero_rows, &zero_row_ranks, 1U);
    (void)zero_row_ranks; // >0 时本测试即已在零行 rank 上跑过全部集合包装
}

// ============================================================================================
// 25f-4（ADR-0055 D2）：KB 耦合逐物种块存储 —— 块划分 / 新 push 面 / 全矩阵适配器 / 观测重建
// ============================================================================================
TEST(ContextFields, KbCouplingBlockStorageAndAdapter) {
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    scope.prepare_eigensolve(1, 2);
    // 物种 0：2 原子 l={0,1}（块秩 2·4=8）；物种 1：1 原子 l={0,0,1}（块秩 5）；总秩 13。
    const std::vector<int> flat = {0, 1, 0, 1, 0, 0, 1};
    scope.prepare_kb(flat, 1);
    ASSERT_EQ(scope.kb_rank(), 13U);
    const std::vector<int> species0 = {0, 1};
    const std::vector<int> species1 = {0, 0, 1};
    const std::vector<std::span<const int>> angular = {species0, species1};
    const std::vector<std::size_t> radial_sizes = {4U, 4U};
    const std::vector<std::uint8_t> presence = {0U, 0U};
    const std::vector<std::int32_t> labels = {0, 0, 1};
    scope.prepare_forces(3, angular, radial_sizes, presence, labels, 4.0);

    ASSERT_EQ(scope.kb_c_block_count(), 2U);
    ASSERT_EQ(scope.kb_c_block_offsets().size(), 3U);
    EXPECT_EQ(scope.kb_c_block_offsets()[0], 0U);
    EXPECT_EQ(scope.kb_c_block_offsets()[1], 8U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 13U);
    EXPECT_EQ(scope.kb_c_block_rank(0), 8U);
    EXPECT_EQ(scope.kb_c_block_rank(1), 5U);
    EXPECT_EQ(scope.kb_c_block_views().size(), 2U);

    // 新 push 面：逐物种块写入（长度/序号守卫）。
    ASSERT_EQ(scope.kb_c_block(0).size(), 64U);
    ASSERT_EQ(scope.kb_c_block(1).size(), 25U);
    std::vector<double> block0(64U, 0.0);
    std::vector<double> block1(25U, 0.0);
    for (std::size_t index = 0; index < block0.size(); ++index) {
        block0[index] = 0.5 + static_cast<double>(index);
    }
    for (std::size_t index = 0; index < block1.size(); ++index) {
        block1[index] = -0.25 - static_cast<double>(index);
    }
    scope.push_kb_c_block(0, block0);
    scope.push_kb_c_block(1, block1);
    EXPECT_THROW(scope.push_kb_c_block(0, std::span<const double>(block0.data(), 63U)),
                 std::invalid_argument);
    EXPECT_THROW(scope.push_kb_c_block(2, block1), std::invalid_argument);
    for (std::size_t index = 0; index < block0.size(); ++index) {
        ASSERT_EQ(scope.kb_c_block(0)[index], block0[index]);
    }
    for (std::size_t index = 0; index < block1.size(); ++index) {
        ASSERT_EQ(scope.kb_c_block(1)[index], block1[index]);
    }

    // 25e-3b：全矩阵观测重建 / 全矩阵适配器已删（块存储是唯一权威口径）。

    // prepare_kb 重入（forces 已备料）保留逐物种块划分（不退回单块）。
    scope.prepare_kb(flat, 1);
    EXPECT_EQ(scope.kb_c_block_count(), 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 13U);
}

// ============================================================================================
// 25f-4a：KB 耦合块存储生命周期 —— prepare_forces 同偏移保内容 / 异偏移清零；prepare_kb 清零
// ============================================================================================
TEST(ContextFields, KbCouplingBlockLifecycleOnReentry) {
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    scope.prepare_eigensolve(1, 2);
    // 物种 0：2 原子 l={0,1}（块秩 8）；物种 1：1 原子 l={0,0,1}（块秩 5）；总秩 13。
    const std::vector<int> flat = {0, 1, 0, 1, 0, 0, 1};
    scope.prepare_kb(flat, 1);
    const std::vector<int> species0 = {0, 1};
    const std::vector<int> species1 = {0, 0, 1};
    const std::vector<std::span<const int>> angular = {species0, species1};
    const std::vector<std::size_t> radial_sizes = {4U, 4U};
    const std::vector<std::uint8_t> presence = {0U, 0U};
    const std::vector<std::int32_t> labels = {0, 0, 1};
    scope.prepare_forces(3, angular, radial_sizes, presence, labels, 4.0);
    ASSERT_EQ(scope.kb_c_block_count(), 2U);
    std::vector<std::vector<double>> before;
    for (std::size_t kappa = 0; kappa < 2U; ++kappa) {
        std::span<double> block = scope.kb_c_block(kappa);
        for (std::size_t index = 0; index < block.size(); ++index) {
            block[index] = 0.25 + static_cast<double>(index) + 10.0 * static_cast<double>(kappa);
        }
        before.emplace_back(block.begin(), block.end());
    }

    // 同偏移重入 prepare_forces：偏移逐值相同 ⇒ 保留块内容（逐位；恢复旧 kb_c_ 生命周期）。
    scope.prepare_forces(3, angular, radial_sizes, presence, labels, 4.0);
    ASSERT_EQ(scope.kb_c_block_count(), 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[1], 8U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 13U);
    for (std::size_t kappa = 0; kappa < 2U; ++kappa) {
        const std::span<const double> block = scope.kb_c_block(kappa);
        ASSERT_EQ(block.size(), before[kappa].size());
        for (std::size_t index = 0; index < block.size(); ++index) {
            ASSERT_EQ(block[index], before[kappa][index]);
        }
    }

    // prepare_kb 重入：仍清零重划（旧语义：新 KB 分配 = 新赝势上下文，须重推）。
    scope.prepare_kb(flat, 1);
    ASSERT_EQ(scope.kb_c_block_count(), 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 13U);
    for (std::size_t kappa = 0; kappa < 2U; ++kappa) {
        for (const double value : scope.kb_c_block(kappa)) {
            EXPECT_EQ(value, 0.0);
        }
    }

    // 异偏移重入 prepare_forces：偏移变更 ⇒ 清零重划（块形状随新偏移，内容归零）。
    for (std::size_t kappa = 0; kappa < 2U; ++kappa) {
        std::span<double> block = scope.kb_c_block(kappa);
        std::fill(block.begin(), block.end(), 7.0);
    }
    const std::vector<int> species0_changed = {0};
    const std::vector<int> species1_changed = {0};
    const std::vector<std::span<const int>> changed = {species0_changed, species1_changed};
    scope.prepare_forces(3, changed, radial_sizes, presence, labels, 4.0);
    ASSERT_EQ(scope.kb_c_block_count(), 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[1], 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 3U);
    EXPECT_EQ(scope.kb_c_block_rank(0), 2U);
    EXPECT_EQ(scope.kb_c_block_rank(1), 1U);
    for (std::size_t kappa = 0; kappa < 2U; ++kappa) {
        for (const double value : scope.kb_c_block(kappa)) {
            EXPECT_EQ(value, 0.0);
        }
    }
}

// ============================================================================================
// MS-C1（ADR-0033 增补 D2 残留清理）：prepare_kb 物种偏移不匹配显式抛错（失败时机提前）
// ============================================================================================
TEST(ContextFields, PrepareKbRejectsSpeciesRankMismatch) {
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    scope.prepare_eigensolve(1, 2);
    // 物种 0：2 原子 l={0,1}（块秩 8）；物种 1：1 原子 l={0,0,1}（块秩 5）；总秩 13。
    const std::vector<int> flat = {0, 1, 0, 1, 0, 0, 1};
    scope.prepare_kb(flat, 1);
    const std::vector<int> species0 = {0, 1};
    const std::vector<int> species1 = {0, 0, 1};
    const std::vector<std::span<const int>> angular = {species0, species1};
    const std::vector<std::size_t> radial_sizes = {4U, 4U};
    const std::vector<std::uint8_t> presence = {0U, 0U};
    const std::vector<std::int32_t> labels = {0, 0, 1};
    scope.prepare_forces(3, angular, radial_sizes, presence, labels, 4.0);
    ASSERT_EQ(scope.kb_c_block_offsets().back(), 13U);

    // 物种划分不匹配（rank 1 != 物种列偏移总秩 13）⇒ prepare_kb 当场抛 std::invalid_argument
    // （旧实现静默退化为单块，错误延后到 push_kb_c_block 的 require_bounds 才炸）。
    const std::vector<int> mismatch = {0};
    EXPECT_THROW(scope.prepare_kb(mismatch, 1), std::invalid_argument);
    // 失败路径不动已备料状态：kb_rank 与逐物种块布局保持原样，正确块 push 仍可接受。
    EXPECT_EQ(scope.kb_rank(), 13U);
    EXPECT_EQ(scope.kb_c_block_count(), 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[1], 8U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 13U);
    std::vector<double> block0(64U, 0.0);
    EXPECT_NO_THROW(scope.push_kb_c_block(0, block0));

    // 匹配秩重入（多物种平铺 natom=1）不报错且保持逐物种块划分、内容清零（25f-4a 契约不变）。
    EXPECT_NO_THROW(scope.prepare_kb(flat, 1));
    EXPECT_EQ(scope.kb_c_block_count(), 2U);
    EXPECT_EQ(scope.kb_c_block_offsets()[2], 13U);
    for (const double value : scope.kb_c_block(0)) {
        EXPECT_EQ(value, 0.0);
    }
}

// nspecies==1 逐位退化：单物种 natom=2 的 `natom·Σ_l …` 秩与物种偏移匹配，行为不变。
TEST(ContextFields, PrepareKbSingleSpeciesDegenerateUnchanged) {
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    scope.prepare_eigensolve(1, 2);
    const std::vector<int> angular_species = {0, 0, 1};
    scope.prepare_kb(angular_species, 2);
    ASSERT_EQ(scope.kb_rank(), 10U);
    const std::vector<std::span<const int>> angular = {angular_species};
    const std::vector<std::size_t> radial_sizes = {4U};
    const std::vector<std::uint8_t> presence = {0U};
    const std::vector<std::int32_t> labels = {0, 0};
    scope.prepare_forces(2, angular, radial_sizes, presence, labels, 4.0);
    EXPECT_NO_THROW(scope.prepare_kb(angular_species, 2));
    EXPECT_EQ(scope.kb_rank(), 10U);
    EXPECT_EQ(scope.kb_c_block_count(), 1U);
    EXPECT_EQ(scope.kb_c_block_offsets()[1], 10U);
}
