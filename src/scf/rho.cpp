#include "adm/scf/rho.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>

#include "adm/fft/fft_kernel.h"
#include "adm/scf/bessel.h"

namespace adm {

void calc_rho_from_wfc(const CommunicationDomain& cd, const FftGridRankPartition& part,
                       const PlanewaveParallelMapping& map, std::size_t ngrid_x,
                       std::size_t ngrid_y, std::size_t ngrid_z,
                       std::span<const std::int32_t> stick_columns,
                       std::span<const std::complex<double>> wfc_g,
                       std::span<const double> occupation, double volume, std::span<double> rho,
                       Buffer<std::complex<double>>& slab_work,
                       Buffer<std::complex<double>>& stick_work,
                       Buffer<std::complex<double>>& send_buf,
                       Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
                       std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                       std::span<std::size_t> count_scratch) {
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    const std::size_t npt_loc = part.nplane_local * npt_plane;
    const std::size_t nband = occupation.size();
    assert(volume > 0.0 && "体积必须为正（ψ 除 √volume，ρ 标注 Bohr⁻³）");
    assert(rho.size() == npt_loc && "rho 输出须为 npt_loc = nplane_local·nx·ny");
    assert(slab_work.size() == npt_loc && "slab 工作缓冲长度须等于 rho slab");
    assert(wfc_g.size() == nband * map.ngmax && "wfc 须为 (nb, ngmax) 行主序（T003 布局）");

    // 单 k 的 FFT 内核按逐带散射系数，故每带一次 fft_g_to_grid；各带独立、线性叠加。
    const double inverse_volume = 1.0 / volume;
    std::fill_n(rho.data(), rho.size(), 0.0);

    for (std::size_t ib = 0; ib < nband; ++ib) {
        const std::span<const std::complex<double>> band = wfc_g.subspan(ib * map.ngmax, map.ngmax);
        // ψ_i slab 直接复用 slab_work：fft_g_to_grid 的逆变换结果写回它（field_grid
        // 与工作缓冲同址， 末步自拷贝），随后原位读 |ψ_i|² 累积，故热路径不额外分配。
        fft_g_to_grid(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns, band,
                      std::span<std::complex<double>>(slab_work.data(), slab_work.size()),
                      slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                      locals_scratch, count_scratch);
        // ψ_i = field/√volume ⇒ |ψ_i|² = |field|²/volume；ρ += occ_i·|field_i|²/volume。
        const double weight = occupation[ib] * inverse_volume;
        const std::complex<double>* psi = slab_work.data();
        for (std::size_t index = 0; index < npt_loc; ++index) {
            rho[index] += weight * std::norm(psi[index]);
        }
    }
}

void calc_rho_from_atomic(std::span<const double> g_norm,
                          std::span<const std::complex<double>> structure_factor,
                          std::span<const double> grid_radius, std::span<const double> grid_weights,
                          std::span<const double> rhoatom, double volume,
                          std::span<double> integrand, std::span<double> radial_sum,
                          std::span<std::complex<double>> rho_g) {
    const std::size_t npt = g_norm.size();
    const std::size_t nmesh = grid_radius.size();
    assert(volume > 0.0 && "体积必须为正（ρ 标注 Bohr⁻³）");
    assert(structure_factor.size() == npt && "structure_factor 须与 g_norm 同长（npt）");
    assert(radial_sum.size() == npt && "radial_sum scratch 须为 npt");
    assert(rho_g.size() == npt && "rho_g 输出须为 npt");
    assert(grid_weights.size() == nmesh && "grid_weights 须与 grid_radius 同长（nmesh）");
    assert(rhoatom.size() == nmesh && "rhoatom 须与 grid_radius 同长（nmesh）");
    assert(integrand.size() == nmesh && "integrand scratch 须为 nmesh");

    // UPF 的 rab 积分权重折入 integrand（bessel 变换本身不做任何归一化）。
    for (std::size_t k = 0; k < nmesh; ++k) {
        integrand[k] = rhoatom[k] * grid_weights[k];
    }
    calc_radial_bessel_transform(integrand, grid_radius, 0, g_norm, radial_sum);
    const double inverse_volume = 1.0 / volume;
    for (std::size_t i = 0; i < npt; ++i) {
        rho_g[i] = radial_sum[i] * structure_factor[i] * inverse_volume;
    }
}

void calc_rho_from_core(std::span<const double> g_norm,
                        std::span<const std::complex<double>> structure_factor,
                        std::span<const double> grid_radius, std::span<const double> grid_weights,
                        std::span<const double> core_radial, double volume,
                        std::span<double> radial_density, std::span<double> integrand,
                        std::span<double> radial_sum, std::span<std::complex<double>> rho_g) {
    const std::size_t npt = g_norm.size();
    const std::size_t nmesh = grid_radius.size();
    assert(volume > 0.0 && "体积必须为正（ρ 标注 Bohr⁻³）");
    assert(structure_factor.size() == npt && "structure_factor 须与 g_norm 同长（npt）");
    assert(radial_sum.size() == npt && "radial_sum scratch 须为 npt");
    assert(rho_g.size() == npt && "rho_g 输出须为 npt");
    assert(grid_weights.size() == nmesh && "grid_weights 须与 grid_radius 同长（nmesh）");
    assert(core_radial.size() == nmesh && "core_radial 须与 grid_radius 同长（nmesh）");
    assert(radial_density.size() == nmesh && "radial_density scratch 须为 nmesh");
    assert(integrand.size() == nmesh && "integrand scratch 须为 nmesh");

    // 体密度 ρ_c → PP_RHOATOM 约定 4πr²ρ（不归一化：N_eff 是赝势设计值）。
    constexpr double RADIAL_MEASURE = 4.0 * std::numbers::pi;
    for (std::size_t k = 0; k < nmesh; ++k) {
        radial_density[k] = RADIAL_MEASURE * grid_radius[k] * grid_radius[k] * core_radial[k];
    }
    calc_rho_from_atomic(g_norm, structure_factor, grid_radius, grid_weights, radial_density,
                         volume, integrand, radial_sum, rho_g);
}

} // namespace adm
