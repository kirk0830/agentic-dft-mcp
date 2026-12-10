#include <array>
#include <cmath>
#include <cstddef>
#include <span>

#include "adm/parallel/comm_ops.h"
#include "adm/scf/stress.h"

// ADR-0013 分层的 scf 层：GGA XC 应力的 vsigma 通量项（应力核的加法扩展，独立翻译单元——
// stress.cpp 的 LDA 对角核/总装/其他分项保持逐字不变，见 BL-stress-gga-01）。

namespace adm {

StressStatus calc_stress_gga_flux(const CommunicationDomain& cd, std::span<const double> flux_x,
                                  std::span<const double> flux_y, std::span<const double> flux_z,
                                  std::span<const double> gradient_x,
                                  std::span<const double> gradient_y,
                                  std::span<const double> gradient_z, double volume,
                                  std::size_t npt, std::span<double> stress_6) {
    const std::size_t npt_local = flux_x.size();
    if (stress_6.size() != 6 || flux_y.size() != npt_local || flux_z.size() != npt_local ||
        gradient_x.size() != npt_local || gradient_y.size() != npt_local ||
        gradient_z.size() != npt_local) {
        return StressStatus::BAD_SHAPE;
    }
    if (!std::isfinite(volume) || volume <= 0.0 || npt == 0) {
        return StressStatus::BAD_VALUE;
    }

    // 上三角 6 分量局部部分和：flux_ij = Σ_grid A_i·(∂_jρ)（i ≤ j 各计一次）。镜像对称由
    // Voigt 表示天然精确，不对 (i, j)/(j, i) 两种乘法顺序做平均（不引入额外舍入）。
    std::array<double, 6> local{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool finite = true;
    for (std::size_t index = 0; index < npt_local; ++index) {
        const double flux_x_value = flux_x[index];
        const double flux_y_value = flux_y[index];
        const double flux_z_value = flux_z[index];
        const double gradient_x_value = gradient_x[index];
        const double gradient_y_value = gradient_y[index];
        const double gradient_z_value = gradient_z[index];
        finite = finite && std::isfinite(flux_x_value) && std::isfinite(flux_y_value) &&
                 std::isfinite(flux_z_value) && std::isfinite(gradient_x_value) &&
                 std::isfinite(gradient_y_value) && std::isfinite(gradient_z_value);
        local[0] += flux_x_value * gradient_x_value;
        local[1] += flux_y_value * gradient_y_value;
        local[2] += flux_z_value * gradient_z_value;
        local[3] += flux_y_value * gradient_z_value;
        local[4] += flux_x_value * gradient_z_value;
        local[5] += flux_x_value * gradient_y_value;
    }
    // 校验在任何写入（含集合通信）之前：非有限输入不得产生部分归约后的半个结果。
    if (!finite) {
        return StressStatus::BAD_VALUE;
    }

    // 池内 6 分量 allreduce（A 与 ∇ρ 同池分布）；−1/npt 只在归约后乘一次（防 P 倍/漏归一化）。
    allreduce(cd, local.data(), stress_6.data(), local.size());
    const double normalization = -1.0 / static_cast<double>(npt);
    for (std::size_t component = 0; component < 6; ++component) {
        stress_6[component] *= normalization;
    }
    return StressStatus::OK;
}

} // namespace adm
