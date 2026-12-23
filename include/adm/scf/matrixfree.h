#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <fftw3.h>
#include <span>

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/davidson.h"

namespace adm {

// 把 pw 顶层 hpsi 适配成 DavidsonApplier（镜像 Python _matrixfree._calc_apply_h）。
// 返回的闭包捕获下列 caller-owned 上下文，每次调用以 vectors(batch,ng_local) 为系数、
// 调 hpsi 写 applied(同形)。闭包寿命限于调用方保证上下文存活期间（一次 davidson 调用内）。
// 25f-4（ADR-0055 D2）：KB 耦合以**逐物种小块 + 块列偏移**给出（不再是全 rank² C）。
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
    std::span<std::complex<double>> kb_projected);

} // namespace adm
