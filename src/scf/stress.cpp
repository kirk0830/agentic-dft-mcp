#include "abk/scf/stress.h"

#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>

#include "abk/parallel/comm_ops.h"
#include "abk/scf/bessel.h"

namespace abk {
namespace {

//: 库仑因子 4π（e²=1、Hartree 原子单位；与 scf/potential.cpp 同一约定）。局域赝势的
//: 形式因子 ṽ = (4π/Ω)·F，故其导数也带同一因子。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;

//: 把各向同性标量加到 Voigt 6 的三个对角分量（xx/yy/zz = 0/1/2）。内部 helper：
//: 累加器是调用方 span，不引入容器类型（ADR-0009/0013）。
void accumulate_diagonal(std::span<double> stress_6, double value) {
    stress_6[0] += value;
    stress_6[1] += value;
    stress_6[2] += value;
}

bool is_positive_finite(double value) {
    return std::isfinite(value) && value > 0.0;
}

} // namespace

double calc_strain_coupling_6(std::span<const double> weights, std::span<const double> directions,
                              std::span<double> coupling_6) {
    const std::size_t ng = weights.size();
    assert(directions.size() == ng * 3 && "directions 须为 [ng*3] 行主序");
    assert(coupling_6.size() == 6 && "coupling_6 须为 Voigt 6 分量");

    std::array<double, 6> accumulation{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double weight_sum = 0.0;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double weight = weights[ig];
        // 权重为 0 的 G 不上算：既省循环，也避免 0 × 非有限方向产生 NaN（G=0 的 Hartree 项
        // 由调用方把权重置 0 后经这里落地）。
        if (weight == 0.0) {
            continue;
        }
        const double* direction = directions.data() + ig * 3;
        const double direction_x = direction[0];
        const double direction_y = direction[1];
        const double direction_z = direction[2];
        accumulation[0] += weight * direction_x * direction_x;
        accumulation[1] += weight * direction_y * direction_y;
        accumulation[2] += weight * direction_z * direction_z;
        accumulation[3] += weight * direction_y * direction_z;
        accumulation[4] += weight * direction_x * direction_z;
        accumulation[5] += weight * direction_x * direction_y;
        weight_sum += weight;
    }
    for (std::size_t component = 0; component < 6; ++component) {
        coupling_6[component] = accumulation[component];
    }
    return weight_sum;
}

StressStatus calc_stress_kinetic(const CommunicationDomain& cd, std::span<const double> occupation,
                                 std::span<const std::complex<double>> psi,
                                 std::span<const double> g_shifted, double volume,
                                 std::span<double> weights_scratch, std::span<double> stress_6) {
    const std::size_t nband = occupation.size();
    if (stress_6.size() != 6 || !is_positive_finite(volume)) {
        return stress_6.size() != 6 ? StressStatus::BAD_SHAPE : StressStatus::BAD_VALUE;
    }
    std::size_t ng = 0;
    if (nband == 0) {
        // 无能带：本 k 无贡献。要求其余 G 侧输入同样为空（否则形状无法自洽）。
        if (!psi.empty() || !g_shifted.empty()) {
            return StressStatus::BAD_SHAPE;
        }
    } else {
        if (psi.size() % nband != 0) {
            return StressStatus::BAD_SHAPE;
        }
        ng = psi.size() / nband;
        if (g_shifted.size() != ng * 3 || weights_scratch.size() < ng) {
            return StressStatus::BAD_SHAPE;
        }
    }

    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> band{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::span<const double> directions = g_shifted;
    for (std::size_t ib = 0; ib < nband; ++ib) {
        const double occupation_nk = occupation[ib];
        if (occupation_nk == 0.0) {
            continue; // 空带贡献精确为 0（report：只累 f≠0 带）。
        }
        const std::complex<double>* coefficients = psi.data() + ib * ng;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            weights_scratch[ig] = occupation_nk * std::norm(coefficients[ig]);
        }
        calc_strain_coupling_6(std::span<const double>(weights_scratch.data(), ng), directions,
                               std::span<double>(band.data(), band.size()));
        for (std::size_t component = 0; component < 6; ++component) {
            local[component] += band[component];
        }
    }
    // σ^kin_ij = −(1/Ω)·Σ f |c|² q_i q_j（无 δ 项；∂|q|²/∂ε_ij = −2q_iq_j 已由原语的
    // 单次 G_iG_j 吸收，此处不再出现第二个 2）。
    const double inverse_volume = 1.0 / volume;
    for (double& value : local) {
        value *= -inverse_volume;
    }
    allreduce(cd, local.data(), stress_6.data(), local.size());
    return StressStatus::OK;
}

StressStatus calc_stress_hartree(const CommunicationDomain& cd,
                                 std::span<const std::complex<double>> rho_g,
                                 std::span<const double> g_cart, double hartree_energy,
                                 double volume, std::span<double> weights_scratch,
                                 std::span<double> stress_6) {
    if (stress_6.size() != 6 || g_cart.size() % 3 != 0) {
        return StressStatus::BAD_SHAPE;
    }
    const std::size_t ng = g_cart.size() / 3;
    if (rho_g.size() != ng || weights_scratch.size() < ng) {
        return StressStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(volume) || !std::isfinite(hartree_energy)) {
        return StressStatus::BAD_VALUE;
    }

    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double* g_vector = g_cart.data() + ig * 3;
        const double g_squared =
            g_vector[0] * g_vector[0] + g_vector[1] * g_vector[1] + g_vector[2] * g_vector[2];
        // G = 0 精确跳过（不是近似）：1/G² 发散由背景中性化吸收，且 4π|ρ|²G_iG_j/G⁴ 在
        // G=0 处无定义。判据与 calc_vhartree 的 `g2 > 0` 一致。
        weights_scratch[ig] = g_squared > 0.0 ? 4.0 * std::numbers::pi * std::norm(rho_g[ig]) /
                                                    (g_squared * g_squared)
                                              : 0.0;
    }

    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    calc_strain_coupling_6(std::span<const double>(weights_scratch.data(), ng), g_cart,
                           std::span<double>(local.data(), local.size()));
    // −δ_ij·E_H/Ω（对角）是**全局标量**，不能进本地部分和（否则会被所有 rank 各加一次、
    // allreduce 后放大 P 倍）。先归约通量部分和，再在归约结果上加一次。
    allreduce(cd, local.data(), stress_6.data(), local.size());
    accumulate_diagonal(stress_6, -hartree_energy / volume);
    return StressStatus::OK;
}

StressStatus calc_stress_xc(const CommunicationDomain& cd, double exchange_correlation_energy,
                            std::span<const double> vxc_slab, std::span<const double> rho_slab,
                            double volume, std::size_t npt, std::span<double> stress_6) {
    if (stress_6.size() != 6 || vxc_slab.size() != rho_slab.size()) {
        return StressStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(volume) || !std::isfinite(exchange_correlation_energy) || npt == 0) {
        return StressStatus::BAD_VALUE;
    }

    // ∫v_xc·ρ_val dr：各 rank 只持本地 slab，标量部分和须跨池 allreduce（Δr = Ω/npt 在归约后乘
    // 一次，各 rank 结果逐位一致）。
    double local_integral = 0.0;
    for (std::size_t index = 0; index < rho_slab.size(); ++index) {
        local_integral += vxc_slab[index] * rho_slab[index];
    }
    double global_integral = 0.0;
    allreduce(cd, &local_integral, &global_integral, 1);
    global_integral *= volume / static_cast<double>(npt);

    const double diagonal_value = (exchange_correlation_energy - global_integral) / volume;
    for (std::size_t component = 0; component < 6; ++component) {
        stress_6[component] = 0.0;
    }
    accumulate_diagonal(stress_6, diagonal_value);
    return StressStatus::OK;
}

void calc_vloc_derivative(std::span<const double> g_squared, std::span<const double> grid_radius,
                          std::span<const double> grid_weights,
                          std::span<const double> local_radial, double volume,
                          double valence_charge, std::span<double> derivative_integrand,
                          std::span<double> radial_derivative_scratch,
                          std::span<double> vloc_derivative) {
    const std::size_t grid_size = grid_radius.size();
    assert(grid_weights.size() == grid_size && "grid_weights 须与 grid_radius 同长");
    assert(local_radial.size() == grid_size && "local_radial 须与 grid_radius 同长");
    assert(derivative_integrand.size() == grid_size && "derivative_integrand 须为 [nmesh]");
    const std::size_t local_count = g_squared.size();
    assert(radial_derivative_scratch.size() == local_count && "径向导数 scratch 须为 [ng]");
    assert(vloc_derivative.size() == local_count && "vloc_derivative 输出须与 g_squared 同长");

    // ① 短程化核的 j₁ 被积函数：short_range(r)·r²·rab（对比 calc_vloc 的 j₀ 版 integrand
    //    多乘一个 r，因为 d/dG²[j₀(Gr)] = −r·j₁(Gr)/(2G)）。
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double radius = grid_radius[index];
        const double error_function = std::erf(radius);
        const double short_range = radius * local_radial[index] + valence_charge * error_function;
        derivative_integrand[index] = short_range * radius * radius * grid_weights[index];
    }

    // ② g_norm = √|G|²（vloc_derivative 先当工作区，随后被 ③ 的导数覆盖），
    //    再做 l=1 径向变换：Σ_k derivative_integrand_k·j₁(G·r_k)，逐 q O(nmesh) 无稠密表。
    const std::span<const double> g_norm = vloc_derivative;
    for (std::size_t index = 0; index < local_count; ++index) {
        vloc_derivative[index] = std::sqrt(g_squared[index]);
    }
    calc_radial_bessel_transform(derivative_integrand, grid_radius, 1, g_norm,
                                 radial_derivative_scratch);

    // ③ dṽ/dG² = (4π/Ω)·[ −(1/(2G))·Σ integrand·r·j₁  +  Z·e^{−G²/4}(G²/4+1)/G⁴ ]。
    //    相对符号由 tests/stress_local_test.cpp 的退化 FD 钉死：type3 **负**、库仑 **正**。
    const double prefactor = COULOMB_FACTOR / volume;
    for (std::size_t index = 0; index < local_count; ++index) {
        const double squared = g_squared[index];
        if (!(squared > 0.0)) {
            // G = 0：导数无定义（1/G、1/G⁴），通量项 G_iG_j = 0 本就不含它 ⇒ 显式写 0。
            vloc_derivative[index] = 0.0;
            continue;
        }
        const double g_norm = std::sqrt(squared);
        const double type3 = -0.5 * radial_derivative_scratch[index] / g_norm;
        const double coulomb = valence_charge * std::exp(-0.25 * squared) * (0.25 * squared + 1.0) /
                               (squared * squared);
        vloc_derivative[index] = prefactor * (type3 + coulomb);
    }
}

StressStatus
calc_stress_local(const CommunicationDomain& cd, std::span<const std::complex<double>> rho_g,
                  std::span<const std::complex<double>> structure_factor,
                  std::span<const double> g_cart, std::span<const double> g_squared,
                  std::span<const double> grid_radius, std::span<const double> grid_weights,
                  std::span<const double> local_radial, double local_energy, double volume,
                  double valence_charge, std::span<double> derivative_integrand_scratch,
                  std::span<double> radial_derivative_scratch, std::span<double> derivative_scratch,
                  std::span<double> weights_scratch, std::span<double> stress_6) {
    if (stress_6.size() != 6 || g_cart.size() % 3 != 0) {
        return StressStatus::BAD_SHAPE;
    }
    const std::size_t ng = g_cart.size() / 3;
    const std::size_t nmesh = grid_radius.size();
    if (g_squared.size() != ng || rho_g.size() != ng || structure_factor.size() != ng) {
        return StressStatus::BAD_SHAPE;
    }
    if (grid_weights.size() != nmesh || local_radial.size() != nmesh) {
        return StressStatus::BAD_SHAPE;
    }
    if (derivative_integrand_scratch.size() < nmesh || radial_derivative_scratch.size() < ng ||
        derivative_scratch.size() < ng || weights_scratch.size() < ng) {
        return StressStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(volume) || !std::isfinite(local_energy) ||
        !std::isfinite(valence_charge) || valence_charge < 0.0) {
        return StressStatus::BAD_VALUE;
    }

    // ① dṽ/dG²（含 4π/Ω）：径向网格与短程化核是各 rank 复制的输入，只消费本 rank 的 G。
    const std::span<double> derivative_integrand(derivative_integrand_scratch.data(), nmesh);
    const std::span<double> radial_derivative(radial_derivative_scratch.data(), ng);
    const std::span<double> vloc_derivative(derivative_scratch.data(), ng);
    calc_vloc_derivative(g_squared, grid_radius, grid_weights, local_radial, volume, valence_charge,
                         derivative_integrand, radial_derivative, vloc_derivative);

    // ② 通量权重 w_G = −2·(dṽ/dG²)·Re[ρ*(G)·S(G)]（唯一的 2 来自 ∂|G|²/∂ε = −2G_iG_j，
    //    已在此吸收；coupling 原语只做 G_iG_j 的单次计数）。G = 0 权重置 0（跳发散）。
    for (std::size_t ig = 0; ig < ng; ++ig) {
        if (!(g_squared[ig] > 0.0)) {
            weights_scratch[ig] = 0.0;
            continue;
        }
        const double overlap = std::real(std::conj(rho_g[ig]) * structure_factor[ig]);
        weights_scratch[ig] = -2.0 * vloc_derivative[ig] * overlap;
    }

    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    calc_strain_coupling_6(std::span<const double>(weights_scratch.data(), ng), g_cart,
                           std::span<double>(local.data(), local.size()));
    // −δ_ij·E_loc/Ω 是**全局标量**，不能进本地部分和（否则 allreduce 后放大 P 倍）：
    // 先归约通量部分和，再在归约结果上加一次（同 calc_stress_hartree 的 δ 项处理）。
    allreduce(cd, local.data(), stress_6.data(), local.size());
    accumulate_diagonal(stress_6, -local_energy / volume);
    return StressStatus::OK;
}

void calc_rho_core_transform(std::span<const double> g_squared, std::span<const double> grid_radius,
                             std::span<const double> grid_weights,
                             std::span<const double> core_radial, double volume,
                             std::span<double> core_integrand, std::span<double> transform_scratch,
                             std::span<double> rho_core_transform) {
    const std::size_t grid_size = grid_radius.size();
    assert(grid_weights.size() == grid_size && "grid_weights 须与 grid_radius 同长");
    assert(core_radial.size() == grid_size && "core_radial 须与 grid_radius 同长");
    assert(core_integrand.size() == grid_size && "core_integrand 须为 [nmesh]");
    const std::size_t local_count = g_squared.size();
    assert(transform_scratch.size() == local_count && "l=0 变换 scratch 须为 [ng]");
    assert(rho_core_transform.size() == local_count && "rho_core_transform 须与 g_squared 同长");

    // PP_NLCC 是体密度 ρ_c（不含 4πr²），故 l=0 被积函数是 4πr²ρ_c 折入 r²ρ_c·rab 后
    // 统一乘 4π 前缀（与 calc_rho_from_atomic 的 4πr²ρ 约定等价）。
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double radius = grid_radius[index];
        core_integrand[index] = radius * radius * core_radial[index] * grid_weights[index];
    }

    // g_norm = √|G|² 先放输出区（随后被 ③ 覆盖），再做 l=0 径向变换，逐 q O(nmesh)。
    const std::span<const double> g_norm = rho_core_transform;
    for (std::size_t index = 0; index < local_count; ++index) {
        rho_core_transform[index] = std::sqrt(g_squared[index]);
    }
    calc_radial_bessel_transform(core_integrand, grid_radius, 0, g_norm, transform_scratch);

    const double prefactor = COULOMB_FACTOR / volume;
    for (std::size_t index = 0; index < local_count; ++index) {
        // G = 0 是有限分量（j₀(0) = 1），不置零。
        rho_core_transform[index] = prefactor * transform_scratch[index];
    }
}

void calc_rho_core_derivative(std::span<const double> g_squared,
                              std::span<const double> grid_radius,
                              std::span<const double> grid_weights,
                              std::span<const double> core_radial, double volume,
                              std::span<double> derivative_integrand,
                              std::span<double> radial_derivative_scratch,
                              std::span<double> rho_core_derivative) {
    const std::size_t grid_size = grid_radius.size();
    assert(grid_weights.size() == grid_size && "grid_weights 须与 grid_radius 同长");
    assert(core_radial.size() == grid_size && "core_radial 须与 grid_radius 同长");
    assert(derivative_integrand.size() == grid_size && "derivative_integrand 须为 [nmesh]");
    const std::size_t local_count = g_squared.size();
    assert(radial_derivative_scratch.size() == local_count && "l=1 变换 scratch 须为 [ng]");
    assert(rho_core_derivative.size() == local_count && "rho_core_derivative 须与 g_squared 同长");

    // d/dG[j₀(Gr)] = −r·j₁(Gr) ⇒ 被积函数多乘一个 r（r³ρ_c·rab）。
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double radius = grid_radius[index];
        derivative_integrand[index] =
            radius * radius * radius * core_radial[index] * grid_weights[index];
    }

    const std::span<const double> g_norm = rho_core_derivative;
    for (std::size_t index = 0; index < local_count; ++index) {
        rho_core_derivative[index] = std::sqrt(g_squared[index]);
    }
    calc_radial_bessel_transform(derivative_integrand, grid_radius, 1, g_norm,
                                 radial_derivative_scratch);

    const double prefactor = COULOMB_FACTOR / volume;
    for (std::size_t index = 0; index < local_count; ++index) {
        // 符号与 report ⑦ 的 type0 一致：dρ_c/dG = −(4π/Ω)∫r³ρ_c j₁ dr。
        // G = 0 显式写 0（j₁(0)=0 本已为 0；避免下游 1/|G| 出现 0/0）。
        rho_core_derivative[index] =
            g_squared[index] > 0.0 ? -prefactor * radial_derivative_scratch[index] : 0.0;
    }
}

StressStatus calc_stress_nlcc(
    const CommunicationDomain& cd, std::span<const std::complex<double>> vxc_g,
    std::span<const std::complex<double>> structure_factor, std::span<const double> g_cart,
    std::span<const double> g_squared, std::span<const double> grid_radius,
    std::span<const double> grid_weights, std::span<const double> core_radial, double nlcc_energy,
    double volume, std::span<double> derivative_integrand_scratch,
    std::span<double> radial_derivative_scratch, std::span<double> core_derivative_scratch,
    std::span<double> weights_scratch, std::span<double> stress_6) {
    if (stress_6.size() != 6 || g_cart.size() % 3 != 0) {
        return StressStatus::BAD_SHAPE;
    }
    const std::size_t ng = g_cart.size() / 3;
    const std::size_t nmesh = grid_radius.size();
    if (g_squared.size() != ng || vxc_g.size() != ng || structure_factor.size() != ng) {
        return StressStatus::BAD_SHAPE;
    }
    if (grid_weights.size() != nmesh || core_radial.size() != nmesh) {
        return StressStatus::BAD_SHAPE;
    }
    if (derivative_integrand_scratch.size() < nmesh || radial_derivative_scratch.size() < ng ||
        core_derivative_scratch.size() < ng || weights_scratch.size() < ng) {
        return StressStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(volume) || !std::isfinite(nlcc_energy)) {
        return StressStatus::BAD_VALUE;
    }

    // ① dρ_c/dG（含 4π/Ω）：径向网格与 ρ_c 是各 rank 复制的输入，只消费本 rank 的 G。
    const std::span<double> derivative_integrand(derivative_integrand_scratch.data(), nmesh);
    const std::span<double> radial_derivative(radial_derivative_scratch.data(), ng);
    const std::span<double> core_derivative(core_derivative_scratch.data(), ng);
    calc_rho_core_derivative(g_squared, grid_radius, grid_weights, core_radial, volume,
                             derivative_integrand, radial_derivative, core_derivative);

    // ② 通量权重 w_G = −Re[V*S·dρ_c/dG]/|G|（1/|G| 只在此吸收一次；coupling 原语单次 G_iG_j）。
    //    G = 0：dρ_c/dG 为 0 但 1/|G| 无定义，权重置 0（G_iG_j = 0，本无通量贡献）。
    for (std::size_t ig = 0; ig < ng; ++ig) {
        if (!(g_squared[ig] > 0.0)) {
            weights_scratch[ig] = 0.0;
            continue;
        }
        const double overlap = std::real(std::conj(vxc_g[ig]) * structure_factor[ig]);
        const double g_norm = std::sqrt(g_squared[ig]);
        weights_scratch[ig] = -overlap * core_derivative[ig] / g_norm;
    }

    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    calc_strain_coupling_6(std::span<const double>(weights_scratch.data(), ng), g_cart,
                           std::span<double>(local.data(), local.size()));
    // −δ_ij·E_cc/Ω 是**全局标量**，不能进本地部分和（否则 allreduce 后放大 P 倍）：
    // 先归约通量部分和，再在归约结果上加一次（同 calc_stress_hartree/calc_stress_local）。
    allreduce(cd, local.data(), stress_6.data(), local.size());
    accumulate_diagonal(stress_6, -nlcc_energy / volume);
    return StressStatus::OK;
}

StressStatus calc_stress_ewald(const CommunicationDomain& cd,
                               std::span<const std::complex<double>> charge_structure_factor,
                               std::span<const double> g_cart, std::span<const double> g_squared,
                               double alpha, double ewald_reciprocal_energy, double total_charge,
                               double volume, std::span<const double> pair_vectors,
                               std::span<const double> pair_distances,
                               std::span<const double> pair_charge_products,
                               std::span<double> weights_scratch, std::span<double> stress_6) {
    if (stress_6.size() != 6 || g_cart.size() % 3 != 0 || pair_vectors.size() % 3 != 0) {
        return StressStatus::BAD_SHAPE;
    }
    const std::size_t ng = g_cart.size() / 3;
    const std::size_t pair_count = pair_vectors.size() / 3;
    if (g_squared.size() != ng || charge_structure_factor.size() != ng ||
        pair_distances.size() != pair_count || pair_charge_products.size() != pair_count) {
        return StressStatus::BAD_SHAPE;
    }
    const std::size_t scratch_needed = ng > pair_count ? ng : pair_count;
    if (weights_scratch.size() < scratch_needed) {
        return StressStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(volume) || !is_positive_finite(alpha) ||
        !std::isfinite(ewald_reciprocal_energy) || !std::isfinite(total_charge)) {
        return StressStatus::BAD_VALUE;
    }
    for (const double distance : pair_distances) {
        // r > 0 是调用方的契约（r → 0 的自能项不进 pair 列表）；r ≤ 0 会让 erfc/r³ 发散。
        if (!is_positive_finite(distance)) {
            return StressStatus::BAD_VALUE;
        }
    }

    const double inverse_volume = 1.0 / volume;
    // ① rec 通量权重 w_G = (4π/Ω²)·|S_Z|²·e^{−G²/4α}·(G²/4α+1)/G⁴。
    //    注意这里是 **Ω²**：E_rec = (2π/Ω)Σ|S_Z|²e^{−G²/4α}/G²，应力还要再除一次 Ω
    //    （σ = (1/Ω)∂E/∂ε），故 ∂E/∂ε 的 4π/Ω 通量在应力里变成 4π/Ω²。report ⑥ 写
    //    (4π/Ω) 少了一次 1/Ω；退化算例的独立 FD 唯一选中 Ω²（见
    //    tests/data/stress_ewald/README.md）。 G = 0 权重置 0：G⁴ 分母发散（G_iG_j = 0
    //    本无通量贡献），对角项另行累加。
    const double inverse_square_volume = inverse_volume * inverse_volume;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double squared = g_squared[ig];
        if (!(squared > 0.0)) {
            weights_scratch[ig] = 0.0;
            continue;
        }
        const double gaussian = std::exp(-0.25 * squared / alpha);
        weights_scratch[ig] = COULOMB_FACTOR * inverse_square_volume *
                              std::norm(charge_structure_factor[ig]) * gaussian *
                              (0.25 * squared / alpha + 1.0) / (squared * squared);
    }
    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> pair_coupling{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    calc_strain_coupling_6(std::span<const double>(weights_scratch.data(), ng), g_cart,
                           std::span<double>(local.data(), local.size()));

    // ② 实空间 pair 通量：w_pair = −(1/2Ω)·Z_aZ_b·[erfc(√α r)/r³ + 2√(α/π)e^{−αr²}/r²]。
    //    负号与 ½ 来自能量 E = ½Σ'Z_aZ_b erfc/r 对 r 的导数（f' < 0）与 ∂r/∂ε_ij = r_i r_j/r；
    //    r_i r_j 由 coupling 原语单次计数，故此处只有一次（不写第二个 2）。
    //    复用同一 scratch（长度 ≥ npairs）。
    const double root_alpha = std::sqrt(alpha);
    //: 2√(α/π) 写成单个根式（√(4α/π)）：数值等价，且避免 `2.0 * std::sqrt(...)` 这种形式。
    const double gaussian_coefficient = std::sqrt(4.0 * alpha / std::numbers::pi);
    for (std::size_t pair_index = 0; pair_index < pair_count; ++pair_index) {
        const double distance = pair_distances[pair_index];
        const double inverse_distance = 1.0 / distance;
        const double inverse_squared = inverse_distance * inverse_distance;
        const double radial_kernel =
            std::erfc(root_alpha * distance) * inverse_squared * inverse_distance +
            gaussian_coefficient * std::exp(-alpha * distance * distance) * inverse_squared;
        weights_scratch[pair_index] =
            -0.5 * inverse_volume * pair_charge_products[pair_index] * radial_kernel;
    }
    calc_strain_coupling_6(std::span<const double>(weights_scratch.data(), pair_count),
                           pair_vectors,
                           std::span<double>(pair_coupling.data(), pair_coupling.size()));
    for (std::size_t component = 0; component < 6; ++component) {
        local[component] += pair_coupling[component];
    }

    // ③ rec 通量与 pair 和都是本地部分和（线性项），一次 allreduce；
    //    对角两项是**全局标量**，在归约结果上各加一次（防 P 倍放大）。
    allreduce(cd, local.data(), stress_6.data(), local.size());
    accumulate_diagonal(stress_6, -ewald_reciprocal_energy / volume);
    // 背景（G=0）项：σ_bg = +δ·πQ²/(2αΩ²) = 4π·Q²/(8αΩ²)。符号/Ω 幂/系数由退化 FD 钉死
    // （单原子 Q=Z 与两点电荷 Q=0 的独立前向 FD，见 tests/data/stress_ewald/README.md）。
    accumulate_diagonal(stress_6, COULOMB_FACTOR * total_charge * total_charge /
                                      (8.0 * alpha * volume * volume));
    return StressStatus::OK;
}

} // namespace abk
