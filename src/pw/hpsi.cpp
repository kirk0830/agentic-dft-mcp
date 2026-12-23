#include "adm/pw/hpsi.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>

#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"

namespace adm {
namespace {

// 系数/输出的共同布局不变量：nband 行 × ng 列（T003 行主序，行内 = 本地球内系数序）。
bool covers_bands(std::size_t count, std::size_t nband, std::size_t ng) noexcept {
    return count == nband * ng;
}

// KB 耦合块布局不变量（25f-4 / ADR-0055 D2）：逐物种块 + 块列偏移。
//   kb_rank == 0：无块（blocks 空即合法，offsets 可空）；
//   kb_rank > 0 ：blocks 非空、offsets 长 blocks.size()+1、[0]=0、单调、back()==kb_rank，
//                 且每块为 row-major (rank_κ, rank_κ)（rank_κ = offsets[κ+1]−offsets[κ]）。
bool valid_kb_blocks(std::span<const std::span<const double>> blocks,
                     std::span<const std::size_t> offsets, std::size_t rank) noexcept {
    if (rank == 0U) {
        return blocks.empty();
    }
    if (offsets.size() != blocks.size() + 1U || offsets.front() != 0U || offsets.back() != rank) {
        return false;
    }
    for (std::size_t kappa = 0; kappa < blocks.size(); ++kappa) {
        if (offsets[kappa + 1U] < offsets[kappa]) {
            return false;
        }
        const std::size_t width = offsets[kappa + 1U] - offsets[kappa];
        if (blocks[kappa].size() != width * width) {
            return false;
        }
    }
    return true;
}

} // namespace

void hpsi_kinetic(std::span<const std::complex<double>> coefficients,
                  std::span<const double> kinetic, std::size_t nband,
                  std::span<std::complex<double>> result) {
    const std::size_t ng = kinetic.size();
    assert(covers_bands(coefficients.size(), nband, ng) && "系数须为 (nband, ng) 行主序");
    assert(result.size() == coefficients.size() && "输出须与系数同形");

    // 逐 G 对角：动能不含任何 G 间耦合，故无 FFT、无通信（k 的全部影响已落在 kinetic 里）。
    for (std::size_t ib = 0; ib < nband; ++ib) {
        const std::size_t row = ib * ng;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            result[row + ig] += coefficients[row + ig] * kinetic[ig];
        }
    }
}

void hpsi_potential(const CommunicationDomain& cd, const FftGridRankPartition& part,
                    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
                    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
                    std::span<const std::complex<double>> coefficients, std::size_t nband,
                    std::span<const std::complex<double>> potential_grid,
                    std::span<std::complex<double>> result,
                    std::span<std::complex<double>> band_potential,
                    Buffer<std::complex<double>>& slab_work,
                    Buffer<std::complex<double>>& stick_work,
                    Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
                    const Buffer<fftw_plan>& plans, std::span<char> taken_scratch,
                    std::span<std::size_t> locals_scratch, std::span<std::size_t> count_scratch) {
    const std::size_t npt_loc = part.nplane_local * ngrid_x * ngrid_y;
    const std::size_t ng = map.ngmax;
    assert(covers_bands(coefficients.size(), nband, ng) && "系数须为 (nband, ng) 行主序");
    assert(result.size() == coefficients.size() && "输出须与系数同形");
    assert(potential_grid.size() == npt_loc && "V(r) 须覆盖本 rank 的 npt_loc 个格点");
    assert(band_potential.size() >= ng && "势项 scratch 须至少 ng 长（逐带复用）");
    assert(slab_work.size() == npt_loc && "slab 工作缓冲长度须等于 npt_loc");

    // nband == 0：各 rank 同时不进任何集合操作（逐带集合语义的安全退出）。
    if (nband == 0) {
        return;
    }

    // u_k(r) 直接落在 slab_work（与 calc_rho_from_wfc 同一做法：fft_g_to_grid 末步是
    // slab_work → field_grid 的自拷贝），故本项额外只需要调用方给的一块 V(r) 缓冲。
    for (std::size_t ib = 0; ib < nband; ++ib) {
        const std::span<const std::complex<double>> band = coefficients.subspan(ib * ng, ng);
        // 球内系数 → 网格（球外整列由 02 的 fft_g_to_grid 清零），再逆变换成 u_k(r)。
        fft_g_to_grid(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns, band,
                      std::span<std::complex<double>>(slab_work.data(), slab_work.size()),
                      slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                      locals_scratch, count_scratch);
        // 实空间逐格点乘 V(r)：即 Σ_j V(G_i−G_j)ψ_j 的 FFT 等价式（u_k gauge，无 k 相位）。
        for (std::size_t index = 0; index < npt_loc; ++index) {
            slab_work.data()[index] *= potential_grid[index];
        }
        // 正变换回 G 并 gather 本 rank 球内（fftn/npt 与上一步的 npt·ifftn 相消）。
        // gather 是**覆盖写**（不是累加），故先落到 band_potential 再累加进 result。
        fft_grid_to_g(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                      std::span<const std::complex<double>>(slab_work.data(), slab_work.size()),
                      band_potential.subspan(0, ng), slab_work, stick_work, send_buf, recv_buf,
                      plans, taken_scratch, locals_scratch, count_scratch);
        for (std::size_t ig = 0; ig < ng; ++ig) {
            result[ib * ng + ig] += band_potential[ig];
        }
    }
}

void hpsi_kb(const CommunicationDomain& cd, std::span<const std::complex<double>> coefficients,
             std::size_t nband, std::span<const std::complex<double>> kb_projectors,
             std::size_t kb_rank, std::span<const std::span<const double>> kb_coupling_blocks,
             std::span<const std::size_t> kb_coupling_offsets, double volume,
             std::span<std::complex<double>> result, std::span<std::complex<double>> kb_overlap,
             std::span<std::complex<double>> kb_projected,
             std::span<const std::complex<double>> becp_input) {
    assert(nband == 0 || coefficients.size() % nband == 0);
    const std::size_t ng = nband == 0 ? 0 : coefficients.size() / nband;
    assert(result.size() == coefficients.size() && "输出须与系数同形");
    assert(kb_projectors.size() == ng * kb_rank && "P 须为 (ng, rank) 行主序");
    assert(valid_kb_blocks(kb_coupling_blocks, kb_coupling_offsets, kb_rank) &&
           "C 须为逐物种块对角：块 κ 为 (rank_κ, rank_κ) 行主序 + 块偏移首尾相接至 kb_rank");
    assert(kb_overlap.size() >= kb_rank && "becp scratch 须至少 rank 长");
    assert(kb_projected.size() >= kb_rank && "C·becp scratch 须至少 rank 长");
    assert(volume > 0.0 && "体积必须为正（1/Ω 只在 KB 项乘一次）");

    // D9/D10：注入缝由 becp_input 数据存在性单维导出（空 = 内部计算；非空 = 注入）。
    // 非法组合（非空但尺寸不符，含 kb_rank == 0 的非空输入）显式拒绝（运行时校验，release 生效）。
    const bool inject_becp = !becp_input.empty();
    if (inject_becp && becp_input.size() != nband * kb_rank) {
        throw std::invalid_argument(
            "hpsi_kb: becp_input 非空时须为 (nband, rank) 行主序（空 span = 内部计算 P†ψ）");
    }

    // rank == 0（无投影子）与 nband == 0 都是"没有 KB 项"，两项都不必进循环。
    if (nband == 0 || kb_rank == 0) {
        return;
    }

    // rank 一致性可执行校验：注入缝是集合语义，各 rank 必须同为空/同非空（否则半集合 allreduce
    // 死锁）。默认空路径上 sum_inject 恒 0（多一次 1 元素标量 allreduce，不改变任何数值）。
    {
        const std::int32_t local_inject = inject_becp ? 1 : 0;
        std::int32_t sum_inject = 0;
        allreduce(cd, &local_inject, &sum_inject, 1);
        if (sum_inject != 0 && sum_inject != static_cast<std::int32_t>(cd.size())) {
            throw std::runtime_error(
                "hpsi_kb: 各 rank 的 becp_input 空/非空不一致（注入缝须全 rank 同一分支）");
        }
    }

    const double inverse_volume = 1.0 / volume;
    for (std::size_t ib = 0; ib < nband; ++ib) {
        const std::complex<double>* band = coefficients.data() + ib * ng;
        std::complex<double>* band_out = result.data() + ib * ng;
        if (inject_becp) {
            // 注入缝（ADR-0058 D1 Layer 4a）：调用方已给全局 becp ⇒ 跳过 P†ψ 与全归约（唯一通信）。
            // 拷进 kb_overlap 保持「kb_overlap = 全归约后 becp」的既有输出语义（C·becp 仍从它读，
            // stress/forces 链也照旧消费它）；C·becp 与 P·x/Ω 两步一字不改。
            const std::complex<double>* injected = becp_input.data() + ib * kb_rank;
            std::copy_n(injected, kb_rank, kb_overlap.data());
        } else {
            // becp = P†ψ（(rank,)，逐带复用 scratch；conj 在 P 上是"ket 取 bra"的唯一正确位置）。
            // G 分在各 rank ⇒ 这里先只累本 rank 的行（becp 的部分和），落在 kb_projected（归约
            // send）。
            std::fill_n(kb_projected.data(), kb_rank, std::complex<double>{});
            for (std::size_t ig = 0; ig < ng; ++ig) {
                const std::complex<double>* projector_row = kb_projectors.data() + ig * kb_rank;
                const std::complex<double> coefficient = band[ig];
                for (std::size_t source = 0; source < kb_rank; ++source) {
                    kb_projected[source] += std::conj(projector_row[source]) * coefficient;
                }
            }
            // 跨 rank 求和得全局 becp（唯一通信；size() == 1 时是平凡拷贝）。缺了它，每个 rank 只会
            // 看到自己那几个 G 的部分和，KB 项系统性偏小/偏大。
            allreduce(cd, kb_projected.data(), kb_overlap.data(), kb_rank);
        }
        // x = C·becp：C 是 rank×rank 的耦合，夹在两个投影子之间（顺序不可换，见头文件）。
        // 25f-4：C 以逐物种块对角给出（跨物种块外恒 0）⇒ 按块做小 GEMV（块内 source 升序，
        // 与全矩阵走法的有效累加序逐位一致）。becp 在 kb_overlap，故这里可以安全地覆盖
        // kb_projected（同一块 rank 长缓冲复用）。
        for (std::size_t kappa = 0; kappa < kb_coupling_blocks.size(); ++kappa) {
            const std::size_t begin = kb_coupling_offsets[kappa];
            const std::size_t block_rank = kb_coupling_offsets[kappa + 1U] - begin;
            const double* block = kb_coupling_blocks[kappa].data();
            for (std::size_t target = 0; target < block_rank; ++target) {
                const double* coupling_row = block + target * block_rank;
                std::complex<double> sum{};
                for (std::size_t source = 0; source < block_rank; ++source) {
                    sum += coupling_row[source] * kb_overlap[begin + source];
                }
                kb_projected[begin + target] = sum;
            }
        }
        // result += P·x / Ω：1/Ω 只在这里乘一次（P/C 与 wave-3/09 同口径，都不含 1/Ω）
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const std::complex<double>* projector_row = kb_projectors.data() + ig * kb_rank;
            std::complex<double> sum{};
            for (std::size_t target = 0; target < kb_rank; ++target) {
                sum += projector_row[target] * kb_projected[target];
            }
            band_out[ig] += sum * inverse_volume;
        }
    }
}

void hpsi(const CommunicationDomain& cd, const FftGridRankPartition& part,
          const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
          std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
          std::span<const std::complex<double>> coefficients, std::size_t nband,
          std::span<const double> kinetic, std::span<const std::complex<double>> potential_grid,
          std::span<const std::complex<double>> kb_projectors, std::size_t kb_rank,
          std::span<const std::span<const double>> kb_coupling_blocks,
          std::span<const std::size_t> kb_coupling_offsets, double volume,
          std::span<std::complex<double>> result, Buffer<std::complex<double>>& slab_work,
          Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
          Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
          std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
          std::span<std::size_t> count_scratch, std::span<std::complex<double>> band_potential,
          std::span<std::complex<double>> kb_overlap,
          std::span<std::complex<double>> kb_projected) {
    assert(covers_bands(result.size(), nband, map.ngmax) && "输出须为 (nband, ngmax) 行主序");

    // 对外是覆盖语义：三项各在内部累加（省临时大数组），调用方不必记得先清零。
    std::fill(result.begin(), result.end(), std::complex<double>{});
    if (nband == 0) {
        return;
    }

    // 薄 sum 驱动：只按算符顺序编排，不做任何逐元素运算（每项的算法在各自的 helper 里）。
    // 顺序与 Python hpsi 一致（kinetic → potential → kb），使舍入路径也一致。
    hpsi_kinetic(coefficients, kinetic, nband, result);
    hpsi_potential(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns, coefficients, nband,
                   potential_grid, result, band_potential, slab_work, stick_work, send_buf,
                   recv_buf, plans, taken_scratch, locals_scratch, count_scratch);
    hpsi_kb(cd, coefficients, nband, kb_projectors, kb_rank, kb_coupling_blocks,
            kb_coupling_offsets, volume, result, kb_overlap, kb_projected);
}

} // namespace adm
