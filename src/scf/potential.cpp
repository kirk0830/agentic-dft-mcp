#include "abk/scf/potential.h"

#include <cassert>
#include <numbers>

namespace abk {

namespace {

// 库仑因子 4π（e²=1、Hartree 原子单位）：vh = 4πρ/|G|²。与 Python 逐字一致。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;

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

} // namespace abk
