#include "adm/scf/gga.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>

#include "adm/fft/fft_kernel.h"

namespace adm {
namespace {

// 真空判据：与 LDA 内核逐字一致（occupied = rho > 1e-14），见 potential.cpp。
constexpr double OCCUPIED_RHO_THRESHOLD = 1e-14;

std::size_t coefficient_count(const PlanewaveParallelMapping& map) {
    return map.nk * map.ngmax;
}

// 实值 slab → 复数网格暂存（谱算子的输入口径是 complex span；逐格点一次拷贝，无分配）。
void stage_real_slab(std::span<const double> values, std::span<std::complex<double>> staging) {
    for (std::size_t index = 0; index < values.size(); ++index) {
        staging[index] = std::complex<double>(values[index], 0.0);
    }
}

void assert_spectral_arguments(const CommunicationDomain& cd, const FftGridRankPartition& part,
                               const PlanewaveParallelMapping& map, std::span<const double> g_cart,
                               std::size_t npt_loc, std::span<const std::complex<double>> g_scratch,
                               std::span<const std::complex<double>> grid_scratch) {
    assert(cd.size() == static_cast<int>(part.nrank) && "通讯域大小必须等于划分的 rank 数");
    assert(cd.rank() == static_cast<int>(part.irank) && "实例视角必须是通讯域里的本 rank");
    assert(g_cart.size() == coefficient_count(map) * 3 && "g_cart 须为 [nk*ngmax*3]");
    assert(g_scratch.size() >= coefficient_count(map) && "G scratch 须覆盖 [nk*ngmax]");
    assert(grid_scratch.size() == npt_loc && "复数网格 scratch 须为 [npt_loc]");
}

} // namespace

void calc_rho_gradient(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const double> g_cart, std::span<const double> rho_slab, std::span<double> gradient_x,
    std::span<double> gradient_y, std::span<double> gradient_z,
    std::span<std::complex<double>> rho_g, std::span<std::complex<double>> component_g,
    std::span<std::complex<double>> grid_scratch, Buffer<std::complex<double>>& slab_work,
    Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
    Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
    std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
    std::span<std::size_t> count_scratch) {
    const std::size_t npt_loc = rho_slab.size();
    assert(gradient_x.size() == npt_loc && "gradient_x 须为 [npt_loc]");
    assert(gradient_y.size() == npt_loc && "gradient_y 须为 [npt_loc]");
    assert(gradient_z.size() == npt_loc && "gradient_z 须为 [npt_loc]");
    assert_spectral_arguments(cd, part, map, g_cart, npt_loc, rho_g, grid_scratch);
    assert(component_g.size() >= coefficient_count(map) && "分量 scratch 须覆盖 [nk*ngmax]");

    // 正向：field_G = fftn(field_r)/npt（padding 先清零，FFT 只写球内 ng_per_k 项）。
    std::fill(rho_g.begin(), rho_g.end(), std::complex<double>(0.0, 0.0));
    stage_real_slab(rho_slab, grid_scratch);
    fft_grid_to_g(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                  std::span<const std::complex<double>>(grid_scratch.data(), grid_scratch.size()),
                  rho_g, slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                  locals_scratch, count_scratch);

    std::span<double> components[3] = {gradient_x, gradient_y, gradient_z};
    for (std::size_t component = 0; component < 3; ++component) {
        // iG_a·ρ(G)：逆变换即实空间 ∂_a ρ（见头注释的归一化约定）。
        for (std::size_t ig = 0; ig < rho_g.size(); ++ig) {
            component_g[ig] =
                std::complex<double>(0.0, 1.0) * g_cart[ig * 3 + component] * rho_g[ig];
        }
        fft_g_to_grid(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                      std::span<const std::complex<double>>(component_g.data(), component_g.size()),
                      grid_scratch, slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                      locals_scratch, count_scratch);
        // 实场梯度的虚部只是 f(-G)=f(G)* 的舍入伴侣，取实部（与 Python numpy 参考同口径）。
        for (std::size_t index = 0; index < npt_loc; ++index) {
            components[component][index] = grid_scratch[index].real();
        }
    }
}

void calc_field_divergence(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const double> g_cart, std::span<const double> field_x,
    std::span<const double> field_y, std::span<const double> field_z, std::span<double> divergence,
    std::span<std::complex<double>> g_field, std::span<std::complex<double>> g_accum,
    std::span<std::complex<double>> grid_scratch, Buffer<std::complex<double>>& slab_work,
    Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
    Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
    std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
    std::span<std::size_t> count_scratch) {
    const std::size_t npt_loc = divergence.size();
    assert(field_x.size() == npt_loc && "field_x 须为 [npt_loc]");
    assert(field_y.size() == npt_loc && "field_y 须为 [npt_loc]");
    assert(field_z.size() == npt_loc && "field_z 须为 [npt_loc]");
    assert_spectral_arguments(cd, part, map, g_cart, npt_loc, g_field, grid_scratch);
    assert(g_accum.size() >= coefficient_count(map) && "累加 scratch 须覆盖 [nk*ngmax]");

    const std::size_t coefficient_total = coefficient_count(map);
    std::fill(g_accum.begin(), g_accum.begin() + coefficient_total, std::complex<double>(0.0, 0.0));
    std::span<const double> components[3] = {field_x, field_y, field_z};
    for (std::size_t component = 0; component < 3; ++component) {
        std::fill(g_field.begin(), g_field.begin() + coefficient_total,
                  std::complex<double>(0.0, 0.0));
        stage_real_slab(components[component], grid_scratch);
        fft_grid_to_g(
            cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
            std::span<const std::complex<double>>(grid_scratch.data(), grid_scratch.size()),
            g_field, slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
            locals_scratch, count_scratch);
        // Σ_a iG_a·A_a(G)：一次逆变换即散度（G=0 分量的 iG = 0，常数场不贡献）。
        for (std::size_t ig = 0; ig < coefficient_total; ++ig) {
            g_accum[ig] +=
                std::complex<double>(0.0, 1.0) * g_cart[ig * 3 + component] * g_field[ig];
        }
    }
    fft_g_to_grid(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                  std::span<const std::complex<double>>(g_accum.data(), g_accum.size()),
                  grid_scratch, slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                  locals_scratch, count_scratch);
    for (std::size_t index = 0; index < npt_loc; ++index) {
        divergence[index] = grid_scratch[index].real();
    }
}

void calc_gga_sigma(std::span<const double> gradient_x, std::span<const double> gradient_y,
                    std::span<const double> gradient_z, std::span<double> sigma) {
    const std::size_t npt_loc = sigma.size();
    assert(gradient_x.size() == npt_loc && "gradient_x 须为 [npt_loc]");
    assert(gradient_y.size() == npt_loc && "gradient_y 须为 [npt_loc]");
    assert(gradient_z.size() == npt_loc && "gradient_z 须为 [npt_loc]");
    for (std::size_t index = 0; index < npt_loc; ++index) {
        sigma[index] = gradient_x[index] * gradient_x[index] +
                       gradient_y[index] * gradient_y[index] +
                       gradient_z[index] * gradient_z[index];
    }
}

void calc_gga_flux(std::span<const double> sigma_derivative, std::span<const double> gradient_x,
                   std::span<const double> gradient_y, std::span<const double> gradient_z,
                   std::span<double> flux_x, std::span<double> flux_y, std::span<double> flux_z) {
    const std::size_t npt_loc = sigma_derivative.size();
    assert(gradient_x.size() == npt_loc && "gradient_x 须为 [npt_loc]");
    assert(gradient_y.size() == npt_loc && "gradient_y 须为 [npt_loc]");
    assert(gradient_z.size() == npt_loc && "gradient_z 须为 [npt_loc]");
    assert(flux_x.size() == npt_loc && "flux_x 须为 [npt_loc]");
    assert(flux_y.size() == npt_loc && "flux_y 须为 [npt_loc]");
    assert(flux_z.size() == npt_loc && "flux_z 须为 [npt_loc]");
    for (std::size_t index = 0; index < npt_loc; ++index) {
        const double scaled = 2.0 * sigma_derivative[index];
        flux_x[index] = scaled * gradient_x[index];
        flux_y[index] = scaled * gradient_y[index];
        flux_z[index] = scaled * gradient_z[index];
    }
}

void calc_vxc_gga(std::span<const double> rho_slab, std::span<const double> rho_derivative_slab,
                  std::span<const double> divergence_slab, std::span<double> vxc_slab) {
    const std::size_t npt_loc = vxc_slab.size();
    assert(rho_slab.size() == npt_loc && "rho_slab 须为 [npt_loc]");
    assert(rho_derivative_slab.size() == npt_loc && "rho_derivative_slab 须为 [npt_loc]");
    assert(divergence_slab.size() == npt_loc && "divergence_slab 须为 [npt_loc]");
    for (std::size_t index = 0; index < npt_loc; ++index) {
        // 真空判据与 LDA 内核逐字一致（写成 !(> 阈值) 使 NaN 同路取 0）。
        if (!(rho_slab[index] > OCCUPIED_RHO_THRESHOLD)) {
            vxc_slab[index] = 0.0;
            continue;
        }
        vxc_slab[index] = rho_derivative_slab[index] - divergence_slab[index];
    }
}

void calc_vxc_gga_spin(std::span<const double> rho_slab,
                       std::span<const double> rho_derivative_slab,
                       std::span<const double> divergence_slab, std::span<double> vxc_slab) {
    const std::size_t channel_count = 2;
    assert(vxc_slab.size() % channel_count == 0 && "vxc_slab 须为 [2*npt_loc]");
    const std::size_t point_count = vxc_slab.size() / channel_count;
    assert(rho_slab.size() == vxc_slab.size() && "rho_slab 须为 [2*npt_loc]");
    assert(rho_derivative_slab.size() == vxc_slab.size() && "rho_derivative_slab 须为 [2*npt_loc]");
    assert(divergence_slab.size() == vxc_slab.size() && "divergence_slab 须为 [2*npt_loc]");
    for (std::size_t point = 0; point < point_count; ++point) {
        double total_density = 0.0;
        for (std::size_t channel = 0; channel < channel_count; ++channel) {
            total_density += rho_slab[point * channel_count + channel];
        }
        // 总密度掩码与非极化内核逐字一致（!(> 阈值) 使 NaN 同路取 0）；两通道一起置零，
        // 与 calc_exc_vxc_gga（nspin=2）的 vsigma/vrho 掩码域严格一致（FD 硬门的前提）。
        for (std::size_t channel = 0; channel < channel_count; ++channel) {
            const std::size_t index = point * channel_count + channel;
            vxc_slab[index] = total_density > OCCUPIED_RHO_THRESHOLD
                                  ? rho_derivative_slab[index] - divergence_slab[index]
                                  : 0.0;
        }
    }
}

void calc_gga_sigma_spin(std::span<const double> gradient_up_x,
                         std::span<const double> gradient_up_y,
                         std::span<const double> gradient_up_z,
                         std::span<const double> gradient_down_x,
                         std::span<const double> gradient_down_y,
                         std::span<const double> gradient_down_z, std::span<double> sigma) {
    const std::size_t point_count = sigma.size() / 3;
    assert(sigma.size() % 3 == 0 && "sigma 须为 [3*npt_loc]（交错 uu/ud/dd）");
    assert(gradient_up_x.size() == point_count && "gradient_up_x 须为 [npt_loc]");
    assert(gradient_up_y.size() == point_count && "gradient_up_y 须为 [npt_loc]");
    assert(gradient_up_z.size() == point_count && "gradient_up_z 须为 [npt_loc]");
    assert(gradient_down_x.size() == point_count && "gradient_down_x 须为 [npt_loc]");
    assert(gradient_down_y.size() == point_count && "gradient_down_y 须为 [npt_loc]");
    assert(gradient_down_z.size() == point_count && "gradient_down_z 须为 [npt_loc]");
    for (std::size_t point = 0; point < point_count; ++point) {
        sigma[point * 3 + 0] = gradient_up_x[point] * gradient_up_x[point] +
                               gradient_up_y[point] * gradient_up_y[point] +
                               gradient_up_z[point] * gradient_up_z[point];
        sigma[point * 3 + 1] = gradient_up_x[point] * gradient_down_x[point] +
                               gradient_up_y[point] * gradient_down_y[point] +
                               gradient_up_z[point] * gradient_down_z[point];
        sigma[point * 3 + 2] = gradient_down_x[point] * gradient_down_x[point] +
                               gradient_down_y[point] * gradient_down_y[point] +
                               gradient_down_z[point] * gradient_down_z[point];
    }
}

void calc_gga_flux_spin(
    std::span<const double> sigma_derivative, std::span<const double> gradient_up_x,
    std::span<const double> gradient_up_y, std::span<const double> gradient_up_z,
    std::span<const double> gradient_down_x, std::span<const double> gradient_down_y,
    std::span<const double> gradient_down_z, std::span<double> flux_up_x,
    std::span<double> flux_up_y, std::span<double> flux_up_z, std::span<double> flux_down_x,
    std::span<double> flux_down_y, std::span<double> flux_down_z) {
    const std::size_t point_count = sigma_derivative.size() / 3;
    assert(sigma_derivative.size() % 3 == 0 && "sigma_derivative 须为 [3*npt_loc]");
    assert(gradient_up_x.size() == point_count && "gradient_up_x 须为 [npt_loc]");
    assert(gradient_up_y.size() == point_count && "gradient_up_y 须为 [npt_loc]");
    assert(gradient_up_z.size() == point_count && "gradient_up_z 须为 [npt_loc]");
    assert(gradient_down_x.size() == point_count && "gradient_down_x 须为 [npt_loc]");
    assert(gradient_down_y.size() == point_count && "gradient_down_y 须为 [npt_loc]");
    assert(gradient_down_z.size() == point_count && "gradient_down_z 须为 [npt_loc]");
    assert(flux_up_x.size() == point_count && "flux_up_x 须为 [npt_loc]");
    assert(flux_up_y.size() == point_count && "flux_up_y 须为 [npt_loc]");
    assert(flux_up_z.size() == point_count && "flux_up_z 须为 [npt_loc]");
    assert(flux_down_x.size() == point_count && "flux_down_x 须为 [npt_loc]");
    assert(flux_down_y.size() == point_count && "flux_down_y 须为 [npt_loc]");
    assert(flux_down_z.size() == point_count && "flux_down_z 须为 [npt_loc]");
    for (std::size_t point = 0; point < point_count; ++point) {
        const double sigma_derivative_up_up = sigma_derivative[point * 3 + 0];
        const double sigma_derivative_up_down = sigma_derivative[point * 3 + 1];
        const double sigma_derivative_down_down = sigma_derivative[point * 3 + 2];
        // 交叉项：σ_uu/σ_dd 的二次型系数 2，σ_ud 的双线性系数 1（见头注释的推导）。
        flux_up_x[point] = 2.0 * sigma_derivative_up_up * gradient_up_x[point] +
                           sigma_derivative_up_down * gradient_down_x[point];
        flux_up_y[point] = 2.0 * sigma_derivative_up_up * gradient_up_y[point] +
                           sigma_derivative_up_down * gradient_down_y[point];
        flux_up_z[point] = 2.0 * sigma_derivative_up_up * gradient_up_z[point] +
                           sigma_derivative_up_down * gradient_down_z[point];
        flux_down_x[point] = sigma_derivative_up_down * gradient_up_x[point] +
                             2.0 * sigma_derivative_down_down * gradient_down_x[point];
        flux_down_y[point] = sigma_derivative_up_down * gradient_up_y[point] +
                             2.0 * sigma_derivative_down_down * gradient_down_y[point];
        flux_down_z[point] = sigma_derivative_up_down * gradient_up_z[point] +
                             2.0 * sigma_derivative_down_down * gradient_down_z[point];
    }
}

} // namespace adm
