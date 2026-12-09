#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <fftw3.h>
#include <span>
#include <vector>

#include "abk/core/buffer.h"
#include "abk/parallel/communication_domain.h"
#include "abk/parallel/fft_grid_rank_partition.h"
#include "abk/pw/planewave_parallel_mapping.h"

// T010（docs/design/type-register.md）：绑定层驻留资源 ownership scope（ADR-0039 D2/D3）。
// 只承所有权/资源生命周期、不承领域算法（ADR-0035 层区分）：核仍是 free function 取彼此
// 独立的 comm/partition/map/span（ADR-0009），本 scope 只 own + 提取参数 + 机械装填布局表。
// FFT 类核在同一 scope 上必须严格串行（独占工作区）。
namespace abk {

class CpuCalculationContext {
public:
    // 通讯域默认 ctor：MPI 构建借 world，非 MPI 构建 serial 单 rank（T004）。
    CpuCalculationContext();
    ~CpuCalculationContext(); // = clean()，plans 先于工作缓冲销毁
    CpuCalculationContext(const CpuCalculationContext&) = delete;
    CpuCalculationContext& operator=(const CpuCalculationContext&) = delete;
    CpuCalculationContext(CpuCalculationContext&&) noexcept = default;
    CpuCalculationContext& operator=(CpuCalculationContext&&) noexcept = default;

    // 配置 FFTW 全局 planner（调 init_fft_threads，进程一次初始化；须在 make_fft_plans 之前）。
    // nthreads >= 1。v1 每进程单一 nthreads：多 session 共享同一全局配置（T1 契约）。
    void init(int n_threads);

    // 备料一次：几何 → 枚举 → 两布局划分/映射/棒表 → FFT 工作区/plans ×2 → 场存储。
    // lattice 行主序 9 项（行 a_i，Bohr）；cutoff Hartree；k_cart 3*nk（Bohr⁻¹，调用方供）。
    // F7：grid/nplane/ns 变才重建 plans（先 destroy 再换 Buffer 再 make）；仅 k 变只重建 map。
    // 非法输入（lattice 非 9/cutoff<=0/k_cart 非 3*nk/空球触网格边界）由 assert 拒绝。
    void setup(std::span<const double> lattice, double cutoff, std::span<const double> k_cart);

    // 释放驻留资源（destroy_fft_plans ×2 + 清 buffer）。禁调 cleanup_fft_threads：
    // 那是进程 teardown 的一次性动作（T1 契约），多 session 每 session 调是未定义行为。
    void clean() noexcept;

    // ---- 访问器：提取彼此独立参数喂核（scope 自身不作聚合 kernel-arg 传核，ADR-0035 判据 ii）----
    const CommunicationDomain& comm() const noexcept;
    const FftGridRankPartition& partition_wave() const noexcept;
    const FftGridRankPartition& partition_density() const noexcept;
    const PlanewaveParallelMapping& map_wave(std::size_t ik) const noexcept; // per-k nk=1
    const PlanewaveParallelMapping& map_density() const noexcept;            // nk=1
    std::span<const std::int32_t> stick_columns_wave() const noexcept;
    std::span<const std::int32_t> stick_columns_density() const noexcept;
    std::size_t ngrid_x() const noexcept;
    std::size_t ngrid_y() const noexcept;
    std::size_t ngrid_z() const noexcept;
    double volume() const noexcept;
    std::size_t nk() const noexcept;

    // FFT 工作区（非 const 引用：plan 烘进缓冲地址；slab_work 两布局共享，stick_work 两套独立）。
    Buffer<std::complex<double>>& slab_work() noexcept;
    Buffer<std::complex<double>>& stick_work_wave() noexcept;
    Buffer<std::complex<double>>& stick_work_density() noexcept;
    Buffer<std::complex<double>>& send_buf() noexcept;
    Buffer<std::complex<double>>& recv_buf() noexcept;
    const Buffer<fftw_plan>& plans_wave() const noexcept;
    const Buffer<fftw_plan>& plans_density() const noexcept;

    // 场存储（geometry-sized 驻留场，内容由 T3 核填充/消费）。
    std::span<double> rho_grid() noexcept;                     // nplane_local_density*nx*ny
    std::span<std::complex<double>> potential_grid() noexcept; // 同长 complex slab
    std::span<std::complex<double>> rho_g() noexcept;          // ng_density

private:
    // 声明序：buffer 先于 plans（reverse-order 析构 plans 先于 buffer）；clean() 亦显式先 destroy。
    CommunicationDomain cd_;
    std::size_t ngrid_x_ = 0;
    std::size_t ngrid_y_ = 0;
    std::size_t ngrid_z_ = 0;
    std::size_t nk_ = 0;
    std::size_t nplane_local_ = 0;
    std::size_t ns_local_wave_ = 0;
    std::size_t ns_local_density_ = 0;
    std::size_t ng_local_density_ = 0;
    double volume_ = 0.0;
    double cutoff_ = 0.0;
    std::vector<double> reciprocal_; // 9（Bohr⁻¹）
    std::vector<double> lattice_;    // 9（Bohr，F7 判据留存）
    FftGridRankPartition part_wave_;
    FftGridRankPartition part_density_;
    std::vector<PlanewaveParallelMapping> maps_wave_; // per-k nk=1
    PlanewaveParallelMapping map_density_;
    std::vector<std::int32_t> stick_columns_wave_;
    std::vector<std::int32_t> stick_columns_density_;
    std::vector<std::size_t> stick_len_wave_;
    std::vector<std::size_t> stick_len_density_;
    Buffer<std::complex<double>> slab_work_;
    Buffer<std::complex<double>> stick_work_wave_;
    Buffer<std::complex<double>> stick_work_density_;
    Buffer<std::complex<double>> send_buf_;
    Buffer<std::complex<double>> recv_buf_;
    Buffer<double> rho_grid_;
    Buffer<std::complex<double>> potential_grid_;
    Buffer<std::complex<double>> rho_g_;
    Buffer<fftw_plan> plans_wave_; // 最后声明：析构先于工作缓冲
    Buffer<fftw_plan> plans_density_;
    int n_threads_ = 1;
    bool setup_done_ = false;
};

} // namespace abk
