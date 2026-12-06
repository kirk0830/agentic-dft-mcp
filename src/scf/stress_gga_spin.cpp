#include <array>
#include <cmath>
#include <cstddef>
#include <span>

#include "abk/parallel/comm_ops.h"
#include "abk/scf/stress.h"

// ADR-0013 分层的 scf 层：自旋（nspin = 2 共线）XC 应力的 per-channel 对角项与 GGA 交叉
// 通道通量项（应力核的加法扩展，独立翻译单元——stress.cpp 的 LDA 对角核/总装、stress_gga.cpp
// 的 nspin=1 通量核、gga.h 与势管线保持逐字不变，见 BL-stress-gga-02）。

namespace abk {

StressStatus calc_stress_xc_spin(const CommunicationDomain& cd, double exchange_correlation_energy,
                                 std::span<const double> vxc_up_slab,
                                 std::span<const double> rho_up_slab,
                                 std::span<const double> vxc_down_slab,
                                 std::span<const double> rho_down_slab, double volume,
                                 std::size_t npt, std::span<double> stress_6) {
    const std::size_t npt_local = vxc_up_slab.size();
    if (stress_6.size() != 6 || rho_up_slab.size() != npt_local ||
        vxc_down_slab.size() != npt_local || rho_down_slab.size() != npt_local) {
        return StressStatus::BAD_SHAPE;
    }
    if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(exchange_correlation_energy) ||
        npt == 0) {
        return StressStatus::BAD_VALUE;
    }

    // Σ_s∫v_xc^s·ρ_s dr 的本地部分和（两通道各只持本 rank slab）。
    double local_integral = 0.0;
    bool finite = true;
    for (std::size_t index = 0; index < npt_local; ++index) {
        finite = finite && std::isfinite(vxc_up_slab[index]) && std::isfinite(rho_up_slab[index]) &&
                 std::isfinite(vxc_down_slab[index]) && std::isfinite(rho_down_slab[index]);
        local_integral +=
            vxc_up_slab[index] * rho_up_slab[index] + vxc_down_slab[index] * rho_down_slab[index];
    }
    // 校验在任何写入（含集合通信）之前：非有限输入不得产生部分归约后的半个结果。
    if (!finite) {
        return StressStatus::BAD_VALUE;
    }

    // 池内标量 allreduce；Ω/npt 测度在归约后乘一次（与 calc_stress_xc 逐字同口径）。
    double global_integral = 0.0;
    allreduce(cd, &local_integral, &global_integral, 1);
    global_integral *= volume / static_cast<double>(npt);

    const double diagonal_value = (exchange_correlation_energy - global_integral) / volume;
    stress_6[0] = diagonal_value;
    stress_6[1] = diagonal_value;
    stress_6[2] = diagonal_value;
    stress_6[3] = 0.0;
    stress_6[4] = 0.0;
    stress_6[5] = 0.0;
    return StressStatus::OK;
}

StressStatus
calc_stress_flux_spin(const CommunicationDomain& cd, std::span<const double> flux_up_x,
                      std::span<const double> flux_up_y, std::span<const double> flux_up_z,
                      std::span<const double> flux_down_x, std::span<const double> flux_down_y,
                      std::span<const double> flux_down_z, std::span<const double> gradient_up_x,
                      std::span<const double> gradient_up_y, std::span<const double> gradient_up_z,
                      std::span<const double> gradient_down_x,
                      std::span<const double> gradient_down_y,
                      std::span<const double> gradient_down_z, double volume, std::size_t npt,
                      std::span<double> stress_6) {
    const std::size_t npt_local = flux_up_x.size();
    if (stress_6.size() != 6 || flux_up_y.size() != npt_local || flux_up_z.size() != npt_local ||
        flux_down_x.size() != npt_local || flux_down_y.size() != npt_local ||
        flux_down_z.size() != npt_local || gradient_up_x.size() != npt_local ||
        gradient_up_y.size() != npt_local || gradient_up_z.size() != npt_local ||
        gradient_down_x.size() != npt_local || gradient_down_y.size() != npt_local ||
        gradient_down_z.size() != npt_local) {
        return StressStatus::BAD_SHAPE;
    }
    if (!std::isfinite(volume) || volume <= 0.0 || npt == 0) {
        return StressStatus::BAD_VALUE;
    }

    // 上三角 6 分量局部部分和：flux_ij = Σ_grid [A_up,i·∂_jρ_up + A_down,i·∂_jρ_down]
    // （i ≤ j 各计一次；镜像对称由 Voigt 表示天然精确）。交叉 vsigma_ud 的系数已由 A 吸收，
    // 本函数不再出现任何 vsigma 标量，故不存在因子 2 的二次引入。
    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool finite = true;
    for (std::size_t index = 0; index < npt_local; ++index) {
        const double up_x = flux_up_x[index];
        const double up_y = flux_up_y[index];
        const double up_z = flux_up_z[index];
        const double down_x = flux_down_x[index];
        const double down_y = flux_down_y[index];
        const double down_z = flux_down_z[index];
        const double gradient_up_x_value = gradient_up_x[index];
        const double gradient_up_y_value = gradient_up_y[index];
        const double gradient_up_z_value = gradient_up_z[index];
        const double gradient_down_x_value = gradient_down_x[index];
        const double gradient_down_y_value = gradient_down_y[index];
        const double gradient_down_z_value = gradient_down_z[index];
        finite = finite && std::isfinite(up_x) && std::isfinite(up_y) && std::isfinite(up_z) &&
                 std::isfinite(down_x) && std::isfinite(down_y) && std::isfinite(down_z) &&
                 std::isfinite(gradient_up_x_value) && std::isfinite(gradient_up_y_value) &&
                 std::isfinite(gradient_up_z_value) && std::isfinite(gradient_down_x_value) &&
                 std::isfinite(gradient_down_y_value) && std::isfinite(gradient_down_z_value);
        local[0] += up_x * gradient_up_x_value + down_x * gradient_down_x_value;
        local[1] += up_y * gradient_up_y_value + down_y * gradient_down_y_value;
        local[2] += up_z * gradient_up_z_value + down_z * gradient_down_z_value;
        local[3] += up_y * gradient_up_z_value + down_y * gradient_down_z_value;
        local[4] += up_x * gradient_up_z_value + down_x * gradient_down_z_value;
        local[5] += up_x * gradient_up_y_value + down_x * gradient_down_y_value;
    }
    if (!finite) {
        return StressStatus::BAD_VALUE;
    }

    // 池内 6 分量 allreduce；−1/npt 只在归约后乘一次（防 P 倍/漏归一化）。
    allreduce(cd, local.data(), stress_6.data(), local.size());
    const double normalization = -1.0 / static_cast<double>(npt);
    for (std::size_t component = 0; component < 6; ++component) {
        stress_6[component] *= normalization;
    }
    return StressStatus::OK;
}

} // namespace abk
