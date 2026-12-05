#include "abk/scf/stress.h"

#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>

#include "abk/parallel/comm_ops.h"

namespace abk {
namespace {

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

} // namespace abk
