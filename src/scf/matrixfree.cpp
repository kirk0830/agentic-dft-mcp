#include "adm/scf/matrixfree.h"

#include <cstddef>

#include "adm/pw/hpsi.h"

namespace adm {

DavidsonApplier make_hpsi_applier(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const double> kinetic, std::span<const std::complex<double>> potential_grid,
    std::span<const std::complex<double>> kb_projectors, std::size_t kb_rank,
    std::span<const std::span<const double>> kb_coupling_blocks,
    std::span<const std::size_t> kb_coupling_offsets, double volume,
    Buffer<std::complex<double>>& slab_work, Buffer<std::complex<double>>& stick_work,
    Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
    const Buffer<fftw_plan>& plans, std::span<char> taken_scratch,
    std::span<std::size_t> locals_scratch, std::span<std::size_t> count_scratch,
    std::span<std::complex<double>> band_potential, std::span<std::complex<double>> kb_overlap,
    std::span<std::complex<double>> kb_projected) {
    // 捕获纪律：span 形参按值捕获（按引用会悬垂到本函数栈帧之后），caller-owned 对象按引用。
    return [&cd, &part, &map, ngrid_x, ngrid_y, ngrid_z, stick_columns, kinetic, potential_grid,
            kb_projectors, kb_rank, kb_coupling_blocks, kb_coupling_offsets, volume, &slab_work,
            &stick_work, &send_buf, &recv_buf, &plans, taken_scratch, locals_scratch, count_scratch,
            band_potential, kb_overlap,
            kb_projected](const DenseMatrix& vectors, DenseMatrix& applied) {
        const std::size_t batch = vectors.rows();
        const std::size_t ng = vectors.cols();
        hpsi(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns, {vectors.data(), batch * ng},
             batch, kinetic, potential_grid, kb_projectors, kb_rank, kb_coupling_blocks,
             kb_coupling_offsets, volume, {applied.data(), batch * ng}, slab_work, stick_work,
             send_buf, recv_buf, plans, taken_scratch, locals_scratch, count_scratch,
             band_potential, kb_overlap, kb_projected);
    };
}

} // namespace adm
