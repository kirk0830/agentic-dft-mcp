#include "abk/scf/rho.h"

#include <algorithm>
#include <cassert>
#include <cmath>

#include "abk/fft/fft_kernel.h"

namespace abk {

void calc_rho_from_wfc(const CommunicationDomain& cd, const FftGridRankPartition& part,
                       const PlanewaveParallelMapping& map, std::size_t ngrid_x,
                       std::size_t ngrid_y, std::size_t ngrid_z,
                       std::span<const std::int32_t> stick_columns,
                       std::span<const std::complex<double>> wfc_g,
                       std::span<const double> occupation, double volume, std::span<double> rho,
                       Buffer<std::complex<double>>& slab_work,
                       Buffer<std::complex<double>>& stick_work,
                       Buffer<std::complex<double>>& send_buf,
                       Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans) {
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
                      slab_work, stick_work, send_buf, recv_buf, plans);
        // ψ_i = field/√volume ⇒ |ψ_i|² = |field|²/volume；ρ += occ_i·|field_i|²/volume。
        const double weight = occupation[ib] * inverse_volume;
        const std::complex<double>* psi = slab_work.data();
        for (std::size_t index = 0; index < npt_loc; ++index) {
            rho[index] += weight * std::norm(psi[index]);
        }
    }
}

} // namespace abk
