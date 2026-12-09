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

    // ---- T3a（eigensolve 驻留绑定，纯追加；T2 既有成员/setup 签名不变）----
    // 几何/布局独立参数的提取（本征求解链与 per-k cache 填充用）。
    std::span<const double> reciprocal() const noexcept; // 9，行主序（Bohr^-1）
    std::span<const double> lattice() const noexcept;    // 9，行主序（Bohr）
    std::size_t nplane_local() const noexcept;
    std::size_t ng_local_density() const noexcept;

    // 备料 A 组（eigensolve 工作区）：纯尺寸计算 + Buffer 构造，不调数值核。须 setup 之后。
    // 重调 = 重建全部 A 组 Buffer；之后须重填 per-k cache 的消费方状态（wfc/evals 内容未定义）。
    void prepare_eigensolve(std::size_t nband, std::size_t expansion_factor);

    // 备料 B 组（per-k cache 存储 + applier scratch）：rank 由 kb_column_rank 纯计数得出。
    // **只 own 存储**：kinetic/g_shifted/kb_p/kb_c 的内容由 Python 非热点原语填（T3a 边界）。
    void prepare_kb(std::span<const int> angular_momenta, std::size_t natom);

    // prepare 完成状态（包装入口的 debug 守卫用；setup 会令其失效，须重 prepare）。
    bool eigensolve_ready() const noexcept;
    bool kb_ready() const noexcept;
    std::size_t nband() const noexcept;
    std::size_t expansion_factor() const noexcept;
    std::size_t kb_rank() const noexcept;

    // wfc ping-pong：per-k (nband, ng_w(ik)) 紧凑行主序，front/back 不别名。
    //   本征求解读 front 作 psi_init、写 back 作 psi_rotated；OK 后 accept_wfc 才交换。
    std::span<std::complex<double>> wfc(std::size_t ik) noexcept;
    std::span<const std::complex<double>> wfc(std::size_t ik) const noexcept;
    std::span<std::complex<double>> wfc_back(std::size_t ik) noexcept;
    std::span<const std::complex<double>> wfc_back(std::size_t ik) const noexcept;
    // 奇偶交换（纯资源记账，无数值）：把 back 提升为 front。
    void accept_wfc(std::size_t ik) noexcept;

    // 驻留结果 / per-k cache 视图（cache 内容由调用方填；scope 不算）。
    std::span<double> evals(std::size_t ik) noexcept; // nband
    std::span<const double> evals(std::size_t ik) const noexcept;
    std::span<double> kinetic(std::size_t ik) noexcept; // ng_w(ik)，Hartree
    std::span<const double> kinetic(std::size_t ik) const noexcept;
    std::span<double> g_shifted(std::size_t ik) noexcept; // 3*ng_w(ik)，Bohr^-1
    std::span<const double> g_shifted(std::size_t ik) const noexcept;
    std::span<std::complex<double>> kb_p(std::size_t ik) noexcept; // ng_w(ik)*rank
    std::span<const std::complex<double>> kb_p(std::size_t ik) const noexcept;
    std::span<double> kb_c() noexcept; // rank*rank（C 与 k 无关，单份）
    std::span<const double> kb_c() const noexcept;

    // ---- T3b（rho/potential/fft 驻留绑定，纯追加；T2/T3a 既有成员与方法签名不变）----
    // 备料 ρ staging：ρ_total 实→复 staging（numpy 加宽，Python 填）。须 setup 之后；可重入。
    void prepare_rho();
    // 备料 C 组（三势 staging + 组装 scratch）。内容由 Python 非热点原语填（B1）。
    void prepare_potential();
    bool rho_ready() const noexcept;
    bool potential_ready() const noexcept;
    // setup 完成状态（fft 独立包装的守卫；T2 只暴露了 prepare 级标志）。
    bool setup_done() const noexcept;

    // C 组 / ρ staging 视图（非 const：内容由调用方/Python 填；scratch 由核写）。
    std::span<std::complex<double>> rho_complex() noexcept; // slab_count
    std::span<std::complex<double>> vh_g() noexcept;        // ng_density
    std::span<std::complex<double>> vloc_g() noexcept;      // ng_density
    std::span<double> vxc_grid() noexcept;                  // slab_count
    std::span<std::complex<double>> vxc_complex() noexcept; // slab_count
    std::span<std::complex<double>> vxc_g() noexcept;       // ng_density，返回后持 V(G)

    // A 组工作区（容量按 ng_w_max，包装按 ng_w(ik) 造借用 DenseMatrix 视图取前缀）。
    Buffer<std::complex<double>>& psi_work() noexcept;   // expansion_factor*nband × ng_w_max
    Buffer<std::complex<double>>& hpsi_work() noexcept;  // 同形
    Buffer<std::complex<double>>& correction() noexcept; // nband × ng_w_max
    Buffer<std::complex<double>>& hpsi_rotated() noexcept;
    Buffer<std::complex<double>>& hpsi_apply() noexcept;
    Buffer<std::complex<double>>& subspace_work() noexcept; // davidson_work_size 复数 scratch
    Buffer<double>& real_work() noexcept; // davidson_real_work_size double scratch
    Buffer<std::complex<double>>& band_potential() noexcept;
    Buffer<std::complex<double>>& kb_overlap() noexcept;
    Buffer<std::complex<double>>& kb_projected() noexcept;

private:
    // 释放 T3a A/B 组（setup 重建/clean 时）；标志复位，故 prepare 须重跑。
    void release_prepared() noexcept;
    // 本 rank 的 max_ik ng_w(ik)（纯读 maps_wave_）。
    std::size_t wave_max() const noexcept;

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
    // T3a A/B 组（声明在 plans 之前：plans 仍最后声明并先析构）。
    std::vector<Buffer<std::complex<double>>> wfc_a_;
    std::vector<Buffer<std::complex<double>>> wfc_b_;
    std::vector<std::size_t> wfc_front_; // per-k 奇偶：0=a front，1=b front
    Buffer<std::complex<double>> psi_work_;
    Buffer<std::complex<double>> hpsi_work_;
    Buffer<std::complex<double>> correction_;
    Buffer<std::complex<double>> hpsi_rotated_;
    Buffer<std::complex<double>> hpsi_apply_;
    Buffer<std::complex<double>> subspace_work_;
    Buffer<double> real_work_;
    Buffer<double> evals_;
    Buffer<std::complex<double>> band_potential_;
    Buffer<std::complex<double>> kb_overlap_;
    Buffer<std::complex<double>> kb_projected_;
    std::vector<Buffer<double>> kinetic_;
    std::vector<Buffer<double>> g_shifted_;
    std::vector<Buffer<std::complex<double>>> kb_p_;
    Buffer<double> kb_c_;
    // T3b C 组：三势 staging + 组装 scratch + ρ 复数 staging（全 Buffer，无新类型本体）。
    Buffer<std::complex<double>> vh_g_;
    Buffer<std::complex<double>> vloc_g_;
    Buffer<double> vxc_grid_;
    Buffer<std::complex<double>> vxc_complex_;
    Buffer<std::complex<double>> vxc_g_;
    Buffer<std::complex<double>> rho_complex_;
    Buffer<fftw_plan> plans_wave_; // 最后声明：析构先于工作缓冲
    Buffer<fftw_plan> plans_density_;
    int n_threads_ = 1;
    bool setup_done_ = false;
    std::size_t nband_ = 0;
    std::size_t expansion_factor_ = 0;
    std::size_t ng_w_max_ = 0;
    std::size_t kb_rank_ = 0;
    bool eigensolve_ready_ = false;
    bool kb_ready_ = false;
    bool rho_ready_ = false;
    bool potential_ready_ = false;
};

} // namespace abk
