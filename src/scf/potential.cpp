#include "abk/scf/potential.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>

#include "abk/scf/bessel.h"

namespace abk {

namespace {

// 库仑因子 4π（e²=1、Hartree 原子单位）：vh = 4πρ/|G|²。与 Python 逐字一致。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;

// LDA 相关的真空判据：与 Python 逐字一致（occupied = rho > 1e-14），避免 rs → ∞。
constexpr double OCCUPIED_RHO_THRESHOLD = 1e-14;

// Perdew-Zunger (1981) 对 Ceperley-Alder 均匀电子气相关能的参数化（Hartree，e²=1）。
// 数值精确复制 `python/abk/scf/potential.py` 顶部常量；Python 侧是本内核的契约权威。
constexpr double PZ_A = 0.0311;
constexpr double PZ_B = -0.048;
constexpr double PZ_C = 0.0020;
constexpr double PZ_D = -0.0116;
constexpr double PZ_BETA1 = 1.0529;
constexpr double PZ_BETA2 = 0.3334;
constexpr double PZ_GAMMA = -0.1423;

// 交换常数 -(3/4)(3/π)^{1/3}（Hartree，e²=1）：ε_x = 该常数 · ρ^{1/3}。
// 数值 = -0.75·(3/π)^{1/3}（用 %.17g 离线求得，与 Python 的同一闭式只差最后一位舍入），
// 在此写成 constexpr 字面量以免逐格点重复求值；golden 对照（1e-12）会钉住它的正确性。
constexpr double EXCHANGE_PREFACTOR = -0.73855876638202234;

} // namespace

void calc_g_squared_kinetic(const PlanewaveParallelMapping& map,
                            std::span<const double, 9> reciprocal_lattice, std::span<double> g_cart,
                            std::span<double> g_squared, std::span<double> kinetic) {
    const std::size_t entry_count = map.nk * map.ngmax;
    assert(g_cart.size() == entry_count * 3 && "g_cart 须为 [nk*ngmax*3]");
    assert(g_squared.size() == entry_count && "g_squared 须为 [nk*ngmax]");
    assert(kinetic.size() == entry_count && "kinetic 须为 [nk*ngmax]");
    assert(map.g_miller_index.size() == entry_count * 3 && "Miller 指标表须覆盖 [nk*ngmax*3]");
    assert(map.ng_per_k.size() == map.nk && "每 k 计数须与 nk 一致");

    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const std::size_t row = pw_row_offset(map, ik);
        const std::size_t ng = map.ng_per_k[ik];
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            const std::size_t position = row + ig;
            double* cart = g_cart.data() + position * 3;
            if (ig >= ng) {
                // 尾部 padding 不携带物理量：显式置零，避免把上层残留值当成有效 G。
                cart[0] = 0.0;
                cart[1] = 0.0;
                cart[2] = 0.0;
                g_squared[position] = 0.0;
                kinetic[position] = 0.0;
                continue;
            }
            const std::int32_t* miller = map.g_miller_index.data() + position * 3;
            // g_cart[a] = Σ_i M_i · b_i[a]：reciprocal_lattice 行主序，第 i 行是 b_i。
            for (std::size_t component = 0; component < 3; ++component) {
                cart[component] =
                    static_cast<double>(miller[0]) * reciprocal_lattice[component] +
                    static_cast<double>(miller[1]) * reciprocal_lattice[3 + component] +
                    static_cast<double>(miller[2]) * reciprocal_lattice[6 + component];
            }
            const double squared = cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2];
            g_squared[position] = squared;
            kinetic[position] = 0.5 * squared;
        }
    }
}

void calc_vhartree(std::span<const std::complex<double>> rho_g, std::span<const double> g_squared,
                   std::span<std::complex<double>> vh_g) {
    assert(g_squared.size() == rho_g.size() && "g_squared 须与 rho_g 同长");
    assert(vh_g.size() == rho_g.size() && "vh_g 输出须与 rho_g 同长");

    for (std::size_t ig = 0; ig < rho_g.size(); ++ig) {
        // 判据与 Python 逐字一致（g2 > 0）：G=0（及任何非正模方）取 0，即库仑项的中性化。
        if (g_squared[ig] > 0.0) {
            vh_g[ig] = (COULOMB_FACTOR * rho_g[ig]) / g_squared[ig];
        } else {
            vh_g[ig] = std::complex<double>(0.0, 0.0);
        }
    }
}

void calc_exc_vxc_pz(std::span<const double> rho_slab, std::span<double> exc_slab,
                     std::span<double> vxc_slab) {
    assert(exc_slab.size() == rho_slab.size() && "exc_slab 输出须与 rho_slab 同长");
    assert(vxc_slab.size() == rho_slab.size() && "vxc_slab 输出须与 rho_slab 同长");

    for (std::size_t index = 0; index < rho_slab.size(); ++index) {
        const double rho = rho_slab[index];
        // 真空判据与 Python 逐字一致（occupied = rho > 1e-14）：rs → ∞ 无定义，两场取 0。
        // 写成 !(rho > 阈值) 而非 rho <= 阈值，使 NaN 也与 Python 同路（取 0）。
        if (!(rho > OCCUPIED_RHO_THRESHOLD)) {
            exc_slab[index] = 0.0;
            vxc_slab[index] = 0.0;
            continue;
        }

        const double rs = std::cbrt(3.0 / (COULOMB_FACTOR * rho)); // (3/(4πρ))^{1/3}，Bohr
        const double density_root = std::cbrt(rho);                // ρ^{1/3}
        const double exchange_energy = EXCHANGE_PREFACTOR * density_root;
        const double exchange_potential = (4.0 / 3.0) * exchange_energy;

        double correlation_energy = 0.0;
        double correlation_potential = 0.0;
        // 分支判据与 Python 逐字一致（low = rs < 1，其余走 rs >= 1 闭式）。
        if (rs < 1.0) {
            const double rs_logarithm = std::log(rs);
            correlation_energy = PZ_A * rs_logarithm + PZ_B + PZ_C * rs * rs_logarithm + PZ_D * rs;
            // v_c = ε_c - (rs/3)dε_c/drs 的等价闭式（与 Python 同一表达式）。
            correlation_potential = PZ_A * rs_logarithm + (PZ_B - PZ_A / 3.0) +
                                    (2.0 / 3.0) * PZ_C * rs * rs_logarithm +
                                    (2.0 * PZ_D - PZ_C) / 3.0 * rs;
        } else {
            const double rs_root = std::sqrt(rs);
            const double denominator = 1.0 + PZ_BETA1 * rs_root + PZ_BETA2 * rs;
            correlation_energy = PZ_GAMMA / denominator;
            const double numerator =
                1.0 + (7.0 / 6.0) * PZ_BETA1 * rs_root + (4.0 / 3.0) * PZ_BETA2 * rs;
            correlation_potential = correlation_energy * numerator / denominator;
        }

        // 调用方按 E_xc = ∫ρ ε_xc 积分（不是 ∫ρ v_xc）：本内核只产场。
        exc_slab[index] = exchange_energy + correlation_energy;
        vxc_slab[index] = exchange_potential + correlation_potential;
    }
}

void calc_vloc(std::span<const double> g_squared,
               std::span<const std::complex<double>> structure_factor,
               std::span<const double> grid_radius, std::span<const double> grid_weights,
               std::span<const double> local_radial, double volume, double valence_charge,
               std::span<double> radial_sum, std::span<double> form_factor,
               std::span<double> short_range, std::span<double> integrand,
               std::span<std::complex<double>> vloc_g) {
    const std::size_t grid_size = grid_radius.size();
    assert(grid_weights.size() == grid_size && "grid_weights 须与 grid_radius 同长");
    assert(local_radial.size() == grid_size && "local_radial 须与 grid_radius 同长");
    assert(short_range.size() == grid_size && "short_range scratch 须为 [nmesh]");
    assert(integrand.size() == grid_size && "integrand scratch 须为 [nmesh]");
    const std::size_t local_count = g_squared.size();
    assert(structure_factor.size() == local_count && "structure_factor 须与 g_squared 同长");
    assert(radial_sum.size() == local_count && "radial_sum scratch 须为 [ng]");
    assert(form_factor.size() == local_count && "form_factor scratch 须为 [ng]");
    assert(vloc_g.size() == local_count && "vloc_g 输出须与 g_squared 同长");

    // ① 短程化 r·V + Z·erf(r)（erf 的自变量是**裸 r**，Bohr；参数 1 是数值技巧，见头注释），
    //    同时把 integrand = short_range·r·rab 折好（径向变换只做 Σ integrand·j₀，不再乘权重），
    //    并顺带累加 G=0 的 α_Z = Σ r·(r·V + Z)·rab（**不含 erf**：那一项在 G=0 分支精确对消）。
    double zero_wavevector_average = 0.0;
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double radius = grid_radius[index];
        const double weighted_local = radius * local_radial[index]; // r·V_loc(r)
        const double short_range_factor = std::erf(radius); // erf(裸 r)：短程化用的纯数值技巧
        short_range[index] = weighted_local + valence_charge * short_range_factor;
        integrand[index] = short_range[index] * radius * grid_weights[index];
        zero_wavevector_average += radius * (weighted_local + valence_charge) * grid_weights[index];
    }

    // ② g_norm = √|G|²（form_factor 缓冲先当工作区用，随后被 ③ 的 form factor 覆盖），
    //    再交给 07 的 l=0 径向变换：I(G) = Σ_k integrand_k·j₀(G·r_k)，逐 q O(1) 无稠密表。
    for (std::size_t index = 0; index < local_count; ++index) {
        form_factor[index] = std::sqrt(g_squared[index]);
    }
    calc_radial_bessel_transform(integrand, grid_radius, 0, form_factor, radial_sum);

    // ③ 加回解析尾：Z·erf(r)/r 的傅里叶变换是 Z·exp(−G²/4)/G²；G=0 取 α_Z（有限）。
    //    （Python 写 g_norm²，本实现直接用 g_squared，二者只差一次开方/平方的舍入。）
    for (std::size_t index = 0; index < local_count; ++index) {
        const double squared = g_squared[index];
        if (squared > 0.0) {
            form_factor[index] =
                radial_sum[index] - valence_charge * std::exp(-0.25 * squared) / squared;
        } else {
            form_factor[index] = zero_wavevector_average;
        }
    }

    // ④ 组装：V_loc(G) = (4π/Ω)·form_factor(G)·S(G)（S 是**单位权重**结构因子，非电荷权重）。
    const double prefactor = COULOMB_FACTOR / volume;
    for (std::size_t index = 0; index < local_count; ++index) {
        vloc_g[index] = (prefactor * form_factor[index]) * structure_factor[index];
    }
}

} // namespace abk
