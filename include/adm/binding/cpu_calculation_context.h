#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <fftw3.h>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/math/cubic_spline.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/box_fft.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/planewave_parallel_mapping.h"

// T010（docs/design/type-register.md）：绑定层驻留资源 ownership scope（ADR-0039 D2/D3）。
// 只承所有权/资源生命周期、不承领域算法（ADR-0035 层区分）：核仍是 free function 取彼此
// 独立的 comm/partition/map/span（ADR-0009），本 scope 只 own + 提取参数 + 机械装填布局表。
// FFT 类核在同一 scope 上必须严格串行（独占工作区）。
namespace adm {

// wave-39/W3-B1（ADR-0085 D6）：H_box 属主空间分治计划（opaque；完整定义仅在
// src/scf/box_hamiltonian.cpp，本头只持 shared_ptr，析构在 .cpp 非 inline）。
struct BoxDomainPlan;

// ADR-0085 D4：盒力核返回码（定义在 adm/scf/box_force.h；本头只前向声明以避免环依赖）。
enum class BoxForceStatus : int;

//: Wang mask 径向表单物种元素数上界（防失误/恶意请求触发巨量驻留分配；物理上 nmesh 为 O(10²–10⁴)，
//: 1M double = 8 MiB/物种，留约 3 个数量级余量，同时把单槽置于 8 GB 显存/19 GB 主机内存预算内）。
inline constexpr std::size_t MASK_RADIAL_LIMIT = 1u << 20;

//: 小盒几何大数组的单表元素数上界（防失误/恶意请求触发巨量驻留分配；网格点数量级远低于此）。
inline constexpr std::size_t BOX_GEOMETRY_LIMIT = 1u << 24;

//: 盒缓存表（S2）单表元素数上界（wave-22/B2a；stencil 64×点数，1 GiB 预算内；s=3 例 ~290MB）。
inline constexpr std::size_t BOX_CACHE_ENTRY_LIMIT = 1u << 27;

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

    // FFT 布局校验工作区（ADR-0079 D3：per-partition-slot 持有、setup 定尺复用；校验腿零分配）。
    // 尺寸：taken = ngrid_x·ngrid_y 字符、locals = 该 slot 的 ns_local、counts = nrank；
    // 语义契约见 fft_transpose.h::is_transpose_layout_valid。内容由校验函数消费，不保留。
    std::span<char> validate_taken_wave() noexcept;
    std::span<std::size_t> validate_locals_wave() noexcept;
    std::span<std::size_t> validate_counts_wave() noexcept;
    std::span<char> validate_taken_density() noexcept;
    std::span<std::size_t> validate_locals_density() noexcept;
    std::span<std::size_t> validate_counts_density() noexcept;

    // 通信计数/游标 scratch（ADR-0079 P3：server 串行会话 per-session 槽、setup 定尺 nrank、
    // 跨调用复用；零额外分配）。
    //   · comm_count_int()/comm_start_int()：gatherv/scatterv 的 caller-owned int 计数/位移缓冲
    //     （长 nrank；调用方先把 size_t 表经 detail::to_int_in_place 就地转换）。
    //   · exchange_cursor()：box_exchange 三 cursor 的 caller-owned span<size_t> 落点
    //     （长 nrank；函数内按 plan 起点初始化）。
    // 语义同 validate_*：内容由消费函数覆写，不保留。
    std::span<std::int32_t> comm_count_int() noexcept;
    std::span<std::int32_t> comm_start_int() noexcept;
    std::span<std::size_t> exchange_cursor() noexcept;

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
    // **只 own 存储**：kinetic/g_shifted/kb_p/耦合块的内容由非热点原语填（T3a 边界）。
    // **多物种生产口径（无独立重载，ADR-0033 决策3/5）**：逐原子所属物种的通道 l 表平铺成
    // 一维 `angular_momenta`（按原子升序）、`natom` 传 1，秩 = Σ_a Σ_l channel_projectors_l(a)·
    // (2l+1) = Σ_κ natom_κ·Σ_l(2l+1)_κ；单物种 `natom > 1` 是 nspecies==1 退化（逐位）。列序
    // 置换单一权威在 Python `AtomicRadialFlattenedMapping`（见本头 `prepare_kb_from_pwproj`）。
    // KB 耦合块初始按单块 (rank, rank) 分配；prepare_forces 后按物种重划（见下）。若 forces 已
    // 备料且物种列偏移总秩 != rank（物种划分不匹配），**抛 std::invalid_argument**（失败提前在
    // prepare_kb，不静默退化为单块；失败路径不改动已备料状态）。
    // **重入仍清零重划**（旧语义对齐：新 KB 分配 = 新赝势上下文，须重推耦合；内容不保留）。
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
    // ---- wave-14/25f-4（ADR-0055 D2）：KB 耦合 per-species 块存储（单一权威；无全 C 驻留）----
    // 块 κ = 物种 κ 的 (rank_κ, rank_κ) 行主序耦合 D_κ（KB 列序；跨物种块外恒 0 是 blockdiag 的
    // 数学事实，**不物化**）。块列偏移来自 prepare_forces 的 species_column_offsets（未 prepare_
    // forces 时单块 [0, rank)）。热路径（hpsi/forces/stress）一律消费块，禁物化全 C。
    // **块存储生命周期契约（25f-4a）**：prepare_forces 重入时物种列偏移逐值相同 ⇒ 保留块内容
    // （耦合只依赖物种/列布局，不依赖 positions/bands）；偏移变更 ⇒ 清零重划（须重 push）；
    // prepare_kb 重入 ⇒ 清零重划（旧语义：新 KB 分配须重推）。
    std::size_t kb_c_block_count() const noexcept;
    std::size_t kb_c_block_rank(std::size_t kappa) const noexcept;
    std::span<double> kb_c_block(std::size_t kappa) noexcept; // 块视图（可写）
    std::span<const double> kb_c_block(std::size_t kappa) const noexcept;
    // 逐物种块视图表（长 nblocks；供 kernel 的 span-of-spans 入参）与块列偏移（长 nblocks+1）。
    std::span<const std::span<const double>> kb_c_block_views() const noexcept;
    std::span<const std::size_t> kb_c_block_offsets() const noexcept;
    // 新 push 面（25f-4）：直推物种 κ 的 D_κ 块（长 rank_κ²；长度不符 std::invalid_argument）。
    void push_kb_c_block(std::size_t kappa, std::span<const double> values);
    // 〔25e-3b 删除〕全矩阵适配器与全矩阵观测重建（块存储为单一权威；id 不复用）。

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

    // ---- T3c（forces 驻留绑定，纯追加；T2/T3a/T3b 既有签名不变）----
    // 备料 D 组：forces scratch + UPF/positions/charges staging + 驻留 span 表 + KB 物种列偏移。
    // 纯尺寸计算（kb_column_rank/ewald_g_capacity）+ Buffer 构造，不调数值核。须 setup +
    // prepare_eigensolve + prepare_kb（消费 wfc/g_shifted/nband 上界）；可重入。staging 内容由
    // Python 非热点原语填（ADR-0034/0039:142）；整数元数据（species_index/angular/presence）
    // caller-owned（Buffer scalar_name 只登记 float64/complex128）。
    // **25f-4 / 25f-4a**：本方法按物种列偏移把 KB 耦合块划分为逐物种 D_κ 块。重入时若物种列
    // 偏移与当前块布局**逐值相同**（显式比较）⇒ 保留块内容（恢复旧 kb_c_ 生命周期语义；耦合
    // 只依赖物种/列布局）；偏移变更 ⇒ 清零重划（须重新 push）。`prepare_kb` 重入若 forces 已备料
    // 且物种列偏移总秩一致，则保留逐物种划分（内容仍清零）；总秩不一致则 `prepare_kb` 抛
    // std::invalid_argument（失败提前，不静默退化）。
    void prepare_forces(std::size_t natom,
                        std::span<const std::span<const int>> angular_momenta_by_species,
                        std::span<const std::size_t> radial_sizes,
                        std::span<const std::uint8_t> nlcc_presence_by_species,
                        std::span<const std::int32_t> species_index, double cutoff_rho_hartree);
    bool forces_ready() const noexcept;
    std::size_t forces_natom() const noexcept;
    std::size_t forces_nspecies() const noexcept;
    double forces_cutoff_rho_hartree() const noexcept;

    // D-staging 视图（非 const：内容由调用方/Python 填）。
    // 〔25e-3b 删除〕D 组径向四槽（beta_radial/projector_coupling/grid_radius/grid_weights）：
    // 三轨径向表统一走 pwproj F 组，槽定义随 ADR-0055 D3 删除闭合。
    std::span<double> positions() noexcept;                    // 3·natom，Bohr
    std::span<double> charges() noexcept;                      // natom，Z_valence
    std::span<std::complex<double>> vloc_form_factor(std::size_t kappa) noexcept; // ng_density
    // presence=0 的物种恒为空（核契约 presence=0 须空 span）。
    std::span<std::complex<double>> core_form_factor(std::size_t kappa) noexcept;

    // D-scratch（核写）视图；容量按 forces.h 的逐项契约。
    std::span<std::complex<double>> forces_grid_scratch() noexcept;           // slab_count
    std::span<std::complex<double>> forces_field_g() noexcept;                // ng_density
    std::span<double> forces_g_cart() noexcept;                               // 3·ng_density
    std::span<double> forces_g_squared() noexcept;                            // ng_density
    std::span<double> forces_kinetic() noexcept;                              // ng_density
    std::span<double> force_work() noexcept;                                  // 3·natom
    std::span<double> force_component() noexcept;                             // 3·natom
    std::span<double> masked_positions() noexcept;                            // 3·natom
    std::span<double> ewald_g_cart() noexcept;                                // 3·cap
    std::span<double> ewald_g_squared() noexcept;                             // cap
    std::span<std::complex<double>> ewald_charge_structure_factor() noexcept; // cap
    std::span<std::complex<double>> kb_force_projection_local() noexcept;     // kb_rank·nb
    std::span<std::complex<double>> kb_force_projection() noexcept;           // kb_rank·nb
    std::span<std::complex<double>> kb_force_gradient_local() noexcept;       // 3·kb_rank·nb
    std::span<std::complex<double>> kb_force_gradient() noexcept;             // 3·kb_rank·nb
    // 全局 KB 物种列块前缀和（长 nspecies+1；由 rank_by_species_ 的 kb_column_rank 计数推出）。
    std::span<const std::size_t> species_column_offsets() const noexcept;

    // 驻留 span-of-spans 表（纯资源记账）：2 条逐物种 form factor 表在 prepare 期定死（Buffer
    // 指针此后稳定），per-k 表**每调用刷新**（wfc front 随 accept_wfc 奇偶交换变指针）。
    std::span<std::span<const std::complex<double>>> vloc_species_views() noexcept;
    std::span<std::span<const std::complex<double>>> core_species_views() noexcept;
    std::span<std::span<const std::complex<double>>> wfc_band_views() noexcept;
    std::span<std::span<const double>> g_shifted_views() noexcept;
    // 全局 kb_p(ik) 的 per-k 只读视图表（prepare_kb 期定尺，指针此后稳定）。
    std::span<std::span<const std::complex<double>>> kb_p_views() noexcept;

    // ---- T3c-4b（stress 驻留绑定，纯追加；T2/T3a/T3b/T3c 既有签名不变）----
    // 备料 E 组：七个应力分项的 staging + 导数/通量 scratch + Ewald 表（G 球与 pair 列表）。
    // 纯尺寸计算 + Buffer 构造，**不调数值核**；须 setup + prepare_eigensolve + prepare_kb +
    // prepare_forces（应力与力共享同一份 UPF 表/positions/charges，只在最后一层微分分叉）。
    // alpha 只用于 pair 列表容量上界（`ewald_pair_capacity`），并驻留供 ewald 原语复用
    // （α 按参考胞选定后视为常数，不随应变重选）。可重入。
    // nspecies = 逐物种 staging 槽数，须等于 prepare_forces 的物种数（多物种逐物种调核由
    // 调用方循环：本层只 own 逐物种槽位与共享 scratch，**不做任何求和**）。
    void prepare_stress(double alpha, std::size_t nspecies);
    bool stress_ready() const noexcept;
    double stress_alpha() const noexcept;
    // 容量/形状记账（Python staging 填写的填充上界与表形状）。
    std::size_t stress_ewald_g_capacity() const noexcept;
    std::size_t stress_ewald_pair_capacity() const noexcept;
    std::size_t stress_nspecies() const noexcept;
    // 逐物种标量槽（`kappa` 缺省 0 = 单物种退化；越界为调用方错误）。
    std::size_t stress_projector_count(std::size_t kappa = 0) const noexcept; // nproj_κ
    std::size_t stress_radial_size(std::size_t kappa = 0) const noexcept;     // nmesh_κ
    std::size_t stress_kb_rank(std::size_t kappa = 0) const noexcept;         // 列秩_κ

    // E-staging 视图（非 const：内容由 Python 非热点原语填）。长度见各条注释；
    // G 球/结构因子/Ewald 表都是**本 rank 的球内行**，写出界由调用方保证。
    // `kappa` 缺省 0 = 单物种退化（既有单物种调用逐字不变）。
    std::span<double> stress_g_cart() noexcept;    // 3·ng_density
    std::span<double> stress_g_squared() noexcept; // ng_density
    std::span<std::complex<double>> stress_structure_factor(std::size_t kappa = 0) noexcept;
    std::span<std::complex<double>> stress_vxc_g() noexcept;                  // ng_density
    std::span<double> stress_ewald_g_cart() noexcept;                         // 3·cap
    std::span<double> stress_ewald_g_squared() noexcept;                      // cap
    std::span<std::complex<double>> stress_ewald_structure_factor() noexcept; // cap
    std::span<double> stress_pair_vectors() noexcept;                         // 3·pair_cap
    std::span<double> stress_pair_distances() noexcept;                       // pair_cap
    std::span<double> stress_pair_charge_products() noexcept;                 // pair_cap
    // UPF 逐物种表：V_loc,κ(r) 与 NLCC 芯**体**密度 ρ_c,κ(r)（各 nmesh_κ）、该物种原子子集
    // 的 positions（3·natom_κ，KB 相位用）、Z_κ 标量槽（长 1）。
    // 〔wave-22/B2a 解耦应力门（ADR-0056 §11 / ADR-0064 D6.5）：`stress_local_radial` 槽随
    // `prepare_pwproj` 按 pwproj 网格定尺（**不**再等 prepare_stress；禁第二张 V_loc r 表），
    // 故 setup 链（S1 v_sr 构建）在应力未备时也可读/写该槽；内容仍由 `init_stress_staging`
    // 一次性 push（`FIELD_STRESS_LOCAL_RADIAL`）。其余 E-staging 槽仍挂在 stress 门后。〕
    std::span<double> stress_local_radial(std::size_t kappa = 0) noexcept;
    std::span<double> stress_core_radial(std::size_t kappa = 0) noexcept;
    std::span<double> stress_positions(std::size_t kappa = 0) noexcept;
    std::span<double> stress_valence_charge(std::size_t kappa = 0) noexcept;
    // 〔25e-3b 删除〕E 组耦合槽（应力核消费驻留 kb_c_block(kappa)）。

    // E-scratch（核写）视图；容量按 include/adm/scf/stress.h 的逐项契约。
    std::span<double> stress_weights() noexcept;                               // ng_density
    std::span<double> stress_local_deriv_integrand() noexcept;                 // nmesh
    std::span<double> stress_local_radial_derivative() noexcept;               // ng_density
    std::span<double> stress_local_derivative() noexcept;                      // ng_density
    std::span<double> stress_core_derivative_integrand() noexcept;             // nmesh
    std::span<double> stress_core_radial_derivative() noexcept;                // ng_density
    std::span<double> stress_core_derivative() noexcept;                       // ng_density
    std::span<double> stress_ewald_weights() noexcept;                         // max(cap, pair_cap)
    std::span<double> stress_kinetic_weights() noexcept;                       // ng_w_max
    std::span<double> stress_kb_g_norm() noexcept;                             // ng_w_max
    std::span<double> stress_kb_unit_vectors() noexcept;                       // 3·ng_w_max
    std::span<double> stress_kb_integrand() noexcept;                          // nmesh
    std::span<double> stress_kb_radial_fourier() noexcept;                     // nproj·ng_w_max
    std::span<double> stress_kb_radial_derivative() noexcept;                  // nproj·ng_w_max
    std::span<double> stress_kb_harmonic() noexcept;                           // ng_w_max
    std::span<std::complex<double>> stress_kb_atom_phase() noexcept;           // ng_w_max
    std::span<std::complex<double>> stress_kb_projector_derivative() noexcept; // ng_w_max·rank
    std::span<std::complex<double>> stress_kb_derivative_local() noexcept;     // nband·rank

    // ---- wave-14/25c-1（pwproj 驻留绑定，纯追加；T2/T3* 既有签名不变）----
    // 备料 F 组：通用 ⟨G|f⟩ 投影（ADR-0052 D5/D7）的 per-species 径向 staging + per-k 投影系数槽。
    // 纯尺寸计算 + Buffer 构造，**不调数值核**（沿 prepare_forces 先例）；须 setup + prepare_kb
    // （g_shifted 的球内行数）+ prepare_forces（positions() 槽在本组之后由 wrapper 消费）。可重入。
    // **通道元数据校验在备料期**：l/ζ 非负、同物种内按 (l, ζ) 升序；乱序/形状不符抛
    // std::invalid_argument（核内零分配不重排，禁静默）。
    // **per-k 列块契约**：pwproj_p(ik) 是 (ng_w(ik), Σ_κ ncol_κ) 行主序；列按 `kappa` 升序首尾
    // 相接成块、块内列序 = (l, ζ) → m → atom（由 calc_pwproj 钉死）。每物种通道族作用于
    // positions() 的**全部** natom 原子（与 calc_pwproj 的单一 atom_positions 参数同构）。
    // **机制 G 卡绑定临时重复**（AGENTS.md 取代闭合规则）：25d-3b 已闭 threads 侧重复；
    // 25e-1b 起 MPI 经 25e-1a RPC 面消费本 F 组（生产 staging/应力径向表同源），D 组径向四槽
    // 仅 GPU 生产填写（槽定义保留 = 跨轨 harness/GPU 临时态，25e-3 删除闭合）。
    // **wave-23/C2（F3a）同键跳过**：key = 布局全维（natom ‖ 逐物种 (l,ζ) ‖ nmesh ‖ nk ‖
    // wave_max）；同键且 `pwproj_ready` ⇒ **不重分配/不清零** F 组缓冲（内容保留，调用方按原位
    // 重写）；下游（S1/S2/耦合/vloc_lr）仍保守作废（其真实输入含三表**内容**，本函数无法判等）。
    // 整链「同值（布局+内容）跳过」由 Python `init_pwproj_tables` 的恒等判定承担（不调本函数）。
    void prepare_pwproj(std::size_t natom,
                        std::span<const std::span<const int>> angular_momenta_by_species,
                        std::span<const std::span<const int>> radial_indices_by_species,
                        std::span<const std::size_t> radial_sizes);
    bool pwproj_ready() const noexcept;
    std::size_t pwproj_natom() const noexcept;
    std::size_t pwproj_nspecies() const noexcept;
    // 逐物种形状记账（`kappa` 缺省 0 = 单物种退化；越界为调用方错误）。
    std::size_t pwproj_channel_count(std::size_t kappa = 0) const noexcept; // 通道数 nchan_κ
    std::size_t pwproj_radial_size(std::size_t kappa = 0) const noexcept; // 径向网格点数 nmesh_κ
    std::size_t pwproj_columns(std::size_t kappa = 0) const noexcept;     // 列块长 ncol_κ
    std::size_t pwproj_column_total() const noexcept;                     // Σ_κ ncol_κ

    // F-staging 视图（非 const：内容由调用方/Python 填）。长度见各条注释；通道元数据（int）
    // 在 prepare 期一次拷入、只读导出（沿 D 组「整数元数据非 Buffer」先例）。
    std::span<double> pwproj_radial(std::size_t kappa = 0) noexcept; // nchan_κ·nmesh_κ，r·f 原样
    std::span<const int> pwproj_angular_momenta(std::size_t kappa = 0) const noexcept; // nchan_κ
    std::span<const int> pwproj_radial_indices(std::size_t kappa = 0) const noexcept;  // nchan_κ
    std::span<double> pwproj_grid_radius(std::size_t kappa = 0) noexcept;  // nmesh_κ，Bohr
    std::span<double> pwproj_grid_weights(std::size_t kappa = 0) noexcept; // nmesh_κ，rab
    // per-k 投影系数（核写）：(ng_w(ik), pwproj_column_total()) complex128 行主序。
    std::span<std::complex<double>> pwproj_p(std::size_t ik) noexcept;
    std::span<const std::complex<double>> pwproj_p(std::size_t ik) const noexcept;

    // F-scratch（核写）视图；容量按 include/adm/scf/pwproj.h 的 scratch 契约上界
    // （ng_w_max / 最大网格 / 最大列块）；wrapper 按本次 ng/网格/块长取前缀。
    std::span<double> pwproj_g_norm() noexcept;         // ng_w_max
    std::span<double> pwproj_unit_vectors() noexcept;   // 3·ng_w_max
    std::span<double> pwproj_integrand() noexcept;      // max_κ nmesh_κ
    std::span<double> pwproj_radial_fourier() noexcept; // ng_w_max
    std::span<double> pwproj_harmonic() noexcept;       // ng_w_max
    std::span<std::complex<double>> pwproj_block() noexcept; // ng_w_max·max_κ ncol_κ（逐物种中转）

    // ---- wave-14/25d-1 + 25f-2：KB 序 P 就地算的列序置换备料（消费 mapping 供序；kb_p/kb_c 槽、
    // prepare_kb 零改）----
    // 备料 G 组：**消费调用方给的现成置换表**并驻留（纯校验/拷贝，不调数值核、不做建表 walk；
    // 可重入）。行序不动（两者都是本 rank 的 ng_w(ik) 行），只重排列。
    //
    // 置换表语义：第 j 个 KB 列取自 `pwproj_p(ik)` 的第 columns[j] 列。KB/pwproj 两套列序的
    // 单一权威是 Python 侧 `AtomicRadialFlattenedMapping`（ADR-0055 D1）：列序由
    // `mapping.pwproj_column_indices()` 显式给出，本层只按它重排（禁止在 C++ 复原列序 walk）。
    //
    // 校验（备料期，std::invalid_argument → 绑定层 ValueError；失败路径不动已备料状态）：
    //   columns 长度须等于 prepare_kb 的 kb_rank()；每项值域 [0, pwproj_column_total())；
    //   全表单射（同一 pwproj 源列不得被两个 KB 列引用）。
    // 重跑 prepare_kb / prepare_pwproj 后须重跑本备料（列布局变了）；prepare_forces
    // 仅偏移变更时须重跑。
    void prepare_kb_from_pwproj(std::span<const std::size_t> columns);
    bool kb_from_pwproj_ready() const noexcept;
    // 置换表（长 kb_rank()）：第 j 个 KB 列取自 `pwproj_p(ik)` 的第 `[j]` 列（纯索引，只读）。
    std::span<const std::size_t> kb_from_pwproj_columns() const noexcept;

    // ---- wave-18/B1（ADR-0058 D1 Layer 1）：Wang mask 径向表驻留（纯追加）----
    // 备料：逐物种 mask 径向表槽位（`mask_sizes[kappa]` 个 double，零初始化；内容由
    // `PUSH_FIELD(FIELD_MASK_RADIAL, kappa)` 下行）。纯尺寸计算 + Buffer 构造，**不调数值核**；
    // 只要求 setup 之后（槽位定尺不依赖其它备料）；可重入（重建全部槽位，旧内容不保留）。
    // **旧视图失效语义（ADR-0056 §3.2）**：每次 prepare_mask_radial 都换新 Buffer 槽位，此前
    // 由 mask_radial(kappa) 取出的 span/视图**立即失效**（不得再读写）；重入后须重新调用
    // mask_radial(kappa) 取新视图。setup 重建 / clean 同样作废旧槽位与视图（ready 复位）。
    // mask_sizes[kappa] 须在 [1, MASK_RADIAL_LIMIT]（越界抛 std::invalid_argument）。
    void prepare_mask_radial(std::size_t nspecies, std::span<const std::size_t> mask_sizes);
    bool mask_radial_ready() const noexcept;
    std::size_t mask_radial_nspecies() const noexcept;
    // 逐物种径向表视图（`kappa` 越界为调用方错误；长度 = `mask_sizes[kappa]`；视图寿命只在
    // 下次 prepare_mask_radial / setup / clean 之前有效）。
    std::span<double> mask_radial(std::size_t kappa = 0) noexcept;
    std::span<const double> mask_radial(std::size_t kappa = 0) const noexcept;

    // ---- wave-21/E3（ADR-0062 K3）：小盒几何驻留槽（单一 owner；Buffer 槽 + release_prepared 作废）----
    // 备料：按 box_grid_offsets（长 nbox+1，wave-22/B1 盒自有格点 prod(n_a) 前缀和）定尺盒自有
    // 格点五张（grid_origin / grid_spacing / grid_shape / grid_weights / grid_mask），全部零初始化
    // （内容由调用方写入视图：threads 绑定一次拷贝 / MPI server 经 FIELD_BOX_* 的 PUSH_FIELD 下行）。
    // 纯定尺，不调数值核；须 setup 之后；可重入（校验通过后换槽位，失败保留旧内容）。整数语义表
    // （grid_shape）以 f64 精确保存（< 2^53）。槽位生命周期与 mask_radial 同语义：setup 重建 /
    // clean 随 release_prepared 作废，此前取出的 span/视图立即失效。
    // 〔wave-22/B5-del（ADR-0064 D6.5）：旧全局子集几何四张（展平下标/求积权重/周期镜像/盒格点
    // mask）与旧盒格点前缀和、nimage 入参一并退役（B5-del 取代）。〕
    // wave-23/C2（F3c）：本函数作废 S2/耦合/rank 计划/vloc_lr（几何相关），但**不再**无条件
    // 作废盒局域 FFT/NUFFT 句柄与加密网格 FFT 槽（真实输入分别 = 尺寸 / origin‖spacing‖shape /
    // (refine, setup 网格, maps_wave_, 划分)；就绪位签名自校验 + prepare_* 键比对裁决）。
    void prepare_boxes(std::span<const std::size_t> box_grid_offsets);
    bool boxes_ready() const noexcept;
    std::size_t boxes_count() const noexcept;
    std::span<const std::size_t> box_grid_offsets() const noexcept;
    std::span<double> box_grid_origin() noexcept;
    std::span<double> box_grid_spacing() noexcept;
    std::span<double> box_grid_shape() noexcept;
    std::span<double> box_grid_weights() noexcept;
    std::span<double> box_grid_mask() noexcept;

    // ---- wave-21/E4（ADR-0062 K2）：球格点求积表驻留槽（W3 build_spherical_grid 一次构建后下推）----
    // 两张 f64 Buffer：points = (npoint_sph, 3) 展平（相对原子中心的偏移，Bohr）、weights =
    // (npoint_sph,)（含 Jacobian 与 r^2 体积元，Bohr^3）；逐物种按物种号升序串联（每物种点数见
    // Python 描述符 spherical_grid）。纯定尺+拷贝、不调数值核；须 setup 之后；可重入（校验通过
    // 后换槽位，失败保留旧内容）。槽位生命周期与 boxes 槽同语义（setup 重建 / clean 随
    // release_prepared 作废，此前取出的 span/视图立即失效）。
    void prepare_box_spherical(std::span<const double> points, std::span<const double> weights);
    bool box_spherical_ready() const noexcept;
    std::span<double> box_spherical_points() noexcept;
    std::span<double> box_spherical_weights() noexcept;

    // 〔wave-22/B5-del（ADR-0064 D6.5）：wave-21/W5 的小盒通信计划驻留槽（旧全局子集逐点 owner /
    // offset 两表 + 就绪位）随 legacy 全局下标退役；计划本体构建（B6 新语义）另行重建。〕

    // ---- wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划驻留槽（新语义 + 新 id，纯消费）----
    // Python 单一实现构建 owned_range 划分（各 rank 连续区间，无重叠无遗漏）+ 盒→rank 路由表，
    // setup 一次下推；C++ 只消费（禁第二套计划推导/几何解码）。两张 f64 表以精确整数语义保存
    // （< 2^53）：ranges = (nrank, 2) 展平（每 rank [begin, stop)），route = (nbox,) 每盒 owner rank。
    // 校验：区间连续覆盖 [0, nbox)、route 与区间一致；同值（keys + nrank + 两表逐值相同）不重建
    // （返回累计 build_count 不变）；失败保留旧槽位。生命周期：prepare_boxes / setup / clean
    // 作废（计数器单调保留）；就绪位盒划分专用（见 ops.h READY_BOX_RANK）。
    std::uint64_t prepare_box_rank_plan(std::size_t nrank,
                                        std::span<const std::size_t> owned_ranges,
                                        std::span<const std::size_t> route,
                                        std::uint64_t positions_key,
                                        std::uint64_t declaration_key);
    bool box_rank_ready() const noexcept;
    std::uint64_t box_rank_build_count() const noexcept;
    std::size_t box_rank_count() const noexcept;
    std::span<double> box_rank_ranges() noexcept;
    std::span<const double> box_rank_ranges() const noexcept;
    std::span<double> box_rank_route() noexcept;
    std::span<const double> box_rank_route() const noexcept;
    // C++ 消费入口（只读已驻留计划，禁第二套推导）：rank 的 owned 盒区间 [begin, stop) / 盒的 owner rank。
    std::pair<std::size_t, std::size_t> owned_box_range(std::size_t rank) const;
    std::size_t box_owner_rank(std::size_t box) const;

    // ---- wave-22/B2a（ADR-0056 §11 生命周期融合；ADR-0064 D6.5）：S1/S2 盒缓存表驻留槽 ----
    // 备料：S1 物种级径向样条（投影子族 = Wang 带限 w_m'·m（wave-38/RS-C1，ADR-0084 D1；
    // 消费 mask 表 + η + r_c，按通道 r_0 = UPF `PP_BETA` 原生 `cutoff_radius`
    // （`beta_support_radii`，长 = Σ_κ 通道数、物种升序通道序，显式传入））+ v_sr = V_loc·m；
    // C++ 构建，物种级一份）+ S2 盒几何派生表（kb 投影子盒表 uniform 每盒 / spherical 每物种
    // + v_sr 盒表 + 上盒 stencil 64 权/偏移）。
    // 纯构建（核内调 `adm/pw/box_cache.h` 与 `build_interpolation_stencil`，无 host 往返）。
    // 前置：setup + prepare_forces（positions 槽）+ prepare_boxes + prepare_pwproj。V_loc 读
    // **既有** `stress_local_radial` 槽（与应力门解耦：该槽随 prepare_pwproj 按 pwproj 网格
    // 定尺，无第二张 V_loc r 表）；mask 径向表由调用方给（setup 一次性小表，build_mask 产物）。
    //
    // 失效（S1/S2 分槽分指纹，无布尔 stale 旗标）：
    //   - `species_key` 相同且 S1 就绪 ⇒ **跳过 S1 重建**（重复缓存读/同值重备不触发 CubicSpline
    //     构造；计量 = `box_spline_build_count`）；prepare_pwproj / setup / clean 作废 S1；
    //     positions 移动**不**作废 S1（prepare_boxes 不动 S1）。
    //   - `box_key` 相同且 S2 就绪 ⇒ 跳过 S2 重建（计量 = `box_table_build_count`）；
    //     prepare_boxes / prepare_pwproj / setup / clean 作废 S2（几何/物种级依赖变更）。
    //   - β·Y **球格点表**（`box_beta_y_spherical`）用独立槽生命周期：键 = `species_key` ∪ 球
    //     格点偏移 ∪ 球点/权内容位模式 ∪ **相对固定锚的原子位移**（`current_positions −
    //     box_anchor_centers`；ADR-0085 D4 固定锚后球表值随原子离锚而变）——C++ 就地 FNV
    //     内容指纹，零 wire 传参。`species_key` 变、球内容变（重推或 agent 直改）或原子偏离
    //     固定锚才重建（计量 = `spherical_table_build_count`）。
    //     **`prepare_boxes` 不再连坐作废本表**；setup/clean（`release_prepared`）与 pwproj 重建
    //     （`invalidate_box_cache_dependents`）作废。位置依赖的球格点 stencil 绝对坐标 =
    //     `box_anchor_centers + 球格点偏移`（固定锚，代际内不动）⇒ 仍随 S2 按 `box_key` 每离子
    //     步重建（C3 底保留）。
    //   - 校验整批先于任何槽位改动（失败路径保留旧缓存，重入语义干净）。
    // 形状/布局（全 f64；盒升序 / 物种升序串联；点序 = 盒内 C-order z 最快，与 box_grid_* 同序）：
    //   - box_beta_y_uniform：逐盒 (nrow_κ, npoint_b) 行主序相接（nrow_κ = Σ(2l+1)；行序 =
    //     通道序 l 升序、ζ 升序 → m = −l..+l 升序；**不折权重 w**——W1 integrate_boxes 自带权重）；
    //   - box_beta_y_spherical：**按盒堆叠**（ADR-0085 D4；与 box_beta_y_uniform 同构）——盒 b
    //     (nrow_{κ(b)}, npoint_sph_{κ(b)}) 行主序相接，盒升序；球格点未 setup ⇒ 空。行数/偏移由
    //     Python 描述符 `beta_y_spherical_rows` / `beta_y_spherical_offsets`（逐盒）给出；
    //   - box_short_values：(Σnb,)，v_sr 样条在盒点半径求值（r > rc 严格 0）；
    //   - box_upload_weights / box_upload_offsets：(Σnb·64,)，逐点 64 项 stencil（列序与
    //     `build_interpolation_stencil` 同；偏移 = f64 精确保存整数语义 = W2 pad+wrap 表 C-order
    //     偏移；s = 全局/盒格距公度整数，stencil 建在 s 倍过采样网格上；混合 s/非公度显式拒绝）。
    //   mask 盒采样**不**新建表（消费 B1 `box_grid_mask`）。
    // 返回 `(S1 重建次数, S2 重建次数)`（构造器计数；与 box_spline_build_count /
    // box_table_build_count 同值）。
    // 固定锚/非正交（ADR-0085 D4/D8）：Python 唯一生成固定盒点集 `box_points`（(Σnb,3) 展平
    // C-order，点序与 box_grid_* 同序）并显式给公度加密整数 `box_refine`（s ≥ 1）与逐盒球
    // 固定锚中心 `box_anchor_centers`（分配时该盒原子 positions 快照，(nbox,3) 展平）。C++ 不再
    // 由 origin + i·spacing 自行推点，也不再从 cell 对角比推 refine；S2 数值按 `box_points −
    // current_positions`（uniform）与 `spherical_offset − (current_positions − anchor)`（球表）重建。
    // `box_points_` 与本 S2 表同批提交/同批作废（release_prepared / prepare_boxes /
    // invalidate_box_cache_dependents 同步清理）。
    std::pair<std::uint64_t, std::uint64_t> prepare_box_cache(
        std::span<const double> cutoff_by_species, std::span<const std::uint32_t> box_species,
        std::span<const std::size_t> spherical_offsets,
        std::span<const std::span<const double>> mask_nodes,
        std::span<const std::span<const double>> mask_values, std::uint64_t species_key,
        std::uint64_t box_key, double mask_parameter,
        std::span<const double> beta_support_radii, std::span<const double> box_points,
        std::uint64_t box_refine, std::span<const double> box_anchor_centers);
    bool box_cache_ready() const noexcept;
    bool box_spline_ready() const noexcept;
    std::uint64_t box_spline_build_count() const noexcept;
    std::uint64_t box_table_build_count() const noexcept;
    //: β·Y 球格点表独立槽就绪位（wave-23/H23 H2：位置无关；setup/clean 与 pwproj 重建作废）。
    bool spherical_table_ready() const noexcept;
    //: β·Y 球格点表实际重建计数（单调；同内容键跳过不增）。
    std::uint64_t spherical_table_build_count() const noexcept;
    std::span<double> box_beta_y_uniform() noexcept;
    //: β·Y 的 Cartesian 梯度表（uniform 档，ADR-0085 D4 uniform 力；S2 uniform 族，与
    //: `box_beta_y_uniform` 同批构建/同槽生命周期/同内容键）：逐盒 (3·nrow_{κ(b)}, npoint_b)
    //: 行主序相接（盒升序，与 box_beta_y_uniform 同切分），行序 = 3·table_row + component
    //: （component 0/1/2 = x/y/z）；与 `calc_beta_y_gradient` 同一 C++ 核（零新梯度公式）。
    std::span<double> beta_y_uniform_gradient() noexcept;
    std::span<double> box_beta_y_spherical() noexcept;
    //: β·Y 的 Cartesian 梯度表（C20 盒 KB 力核 b 的 `u` 行表；S2 球格点族，与
    //: `box_beta_y_spherical` 同槽生命周期/内容键）：**按盒堆叠**逐盒 (3·nrow_{κ(b)},
    //: npoint_sph_{κ(b)}) 行主序相接（盒升序，与 box_beta_y_spherical 同切分），行序 =
    //: 3·table_row + component（component 0/1/2 = x/y/z）；球格点未 setup ⇒ 空。
    std::span<double> box_beta_y_gradient() noexcept;
    std::span<double> box_short_values() noexcept;
    //: v_sr 盒点空间梯度表（ADR-0085 D4）：扁平 (Σnb, 3) 点主序 `gradient[3·p + comp]`
    //: （与 box_short_values 同批构建/同批作废；radii > cutoff_radius 或零半径点严格 0）。
    std::span<double> box_short_gradient() noexcept;
    //: 固定盒点绝对坐标 (Σnb, 3) 展平（Python 唯一生成，prepare_box_cache 提交；与 S2 表同批
    //: 提交/作废；零拷贝只读视图，供 agent 数据面与耦合原语共用）。
    std::span<double> box_points() noexcept;
    //: 逐盒固定锚中心 ``(nbox, 3)`` 展平（prepare_box_cache 输入小表的只读视图；与 S2 表同批
    //: 提交/作废；ADR-0085 D5 盒应力 S2 相对偏移自变量 ``u_p = 球格点偏移 − (R − anchor)`` 消费）。
    std::span<const double> box_anchor_centers() const noexcept;
    std::span<double> box_upload_weights() noexcept;
    std::span<double> box_upload_offsets() noexcept;
    //: 逐原子物种号（prepare_box_cache 输入小表的只读视图；server kb act 消费）。
    std::span<const std::uint32_t> box_species() const noexcept;

    // ---- ADR-0085 D4（W4-2）：盒力长程项与 Ewald 项（驻留表消费；结果累加进 force_result）----
    //: 盒长程局域力 F_lr：每次调用按当前驻留密度 G 块 |G| 用 S1 ``box_short_splines_`` 调既有
    //: ``calc_short_radial_fourier`` 得 v̂_sr,κ(|G|)/Ω，配驻留 ``vloc_form_factor`` 构造逐物种
    //: Ṽ_lr,κ = Ṽ_loc,κ − v̂_sr,κ/Ω，逐物种调 ``calc_form_factor_force``（内部 allreduce），
    //: 结果按物种原子行累加进 ``force_result``（(natom,3) 行主序；不清零）。
    BoxForceStatus box_hamiltonian_forces_lr(std::span<double> force_result);
    //: 盒应力长程项 S_lr（ADR-0085 D5，Voigt 6 覆盖写）：逐物种构造长程形式因子导数
    //: ``dṼ_lr,κ/dG² = dṽ_loc,κ/dG² − dv̂_sr,κ/dG²``（前者既有 ``calc_vloc_derivative``、后者通用
    //: 径向样条导数核 ``radial_fourier_derivative``），再调扩参后的既有
    //: ``calc_stress_local``（override span 路径，逐物种各按 canonical 口径 allreduce 一次）；
    //: 对角能量项取逐物种长程能量 ``E_lr,κ``（与 ``calc_energy(strategy='box')`` 的 ``E_lr``
    //: 同源）。须 ``prepare_stress`` + 逐物种局域径向/结构因子 staging 就绪。
    BoxForceStatus box_hamiltonian_stress_lr(std::span<double> stress_6);
    //: 盒 Ewald 力：复用驻留 ``ewald_g_cart_``/… 缓冲调 ``calc_force_ewald``（内部单次 allreduce），
    //: 结果累加进 ``force_result``（不覆盖；不重置其余分项）。``alpha <= 0`` 走自动选取。
    BoxForceStatus box_hamiltonian_forces_ewald(double alpha, std::span<double> force_result);
    //: 球格点逐物种前缀和（长 nspecies+1；球格点未 setup ⇒ 空）。server kb spherical 消费。
    std::span<const std::size_t> box_spherical_offsets() const noexcept;

    // ---- wave-22/B5a-sph（ADR-0064 D6.5）：球格点 stencil S2 表（kb box_spherical 的 ψ 上盒）----
    // **wave-39/W3I（ADR-0085 增补 A2）起唯一语义**：球格点绝对坐标（固定锚中心 + 该盒物种的球格点
    // 偏移）上的**紧凑张量积表**：每点 24 个一维 Lagrange 权 `[Lx,Ly,Lz]` + 3 个基格点下标 `b0`
    // （`build_spherical_lagrange_stencil`，**同一 stencil 网格** `box_grid_refine × 全局网格`）；
    // 8×8×8 = 512 项由 `points_compact_gather` / `points_compact_scatter` 按 a,b,c 升序现场展开
    // （禁第二套几何解码/样条表/512 展开表）。逐盒取该盒物种球格点表切片（盒升序；
    // 点序 = 球格点物种表原序），点数 S = Σ_b npoint_sph_{κ(b)}。
    //   - spherical_upload_weights：(S·24,) f64；
    //   - spherical_upload_offsets / spherical_upload_offsets_long_：(S·3,) f64 精确整数 / int64
    //     本地副本（每点 `[b0_x, b0_y, b0_z]`，已 mod ngrid_axis 折回）。
    // 生命周期：与 B2a S2 表同槽同 key（prepare_box_cache 同批构建；prepare_boxes/prepare_pwproj/
    // setup/clean 作废；球格点未 setup ⇒ 空）。
    std::span<double> spherical_upload_weights() noexcept;
    std::span<double> spherical_upload_offsets() noexcept;
    //: 球格点 stencil 点数 S（= Σ_b npoint_sph_{κ(b)}；球格点未 setup ⇒ 0）。
    std::size_t spherical_stencil_points() const noexcept;
    // act 原语（threads 轨）：stencil 网格场 (nbands, prod(stencil_grid_shape)) complex128 →
    // 球格点值 (nbands, spherical_stencil_points()) complex128（紧凑张量积现场展开 512 项
    // `adm::points_compact_gather`；act 期零重建、零样条表）。
    void upload_grid_to_spherical(std::span<const std::complex<double>> grid_values,
                                  std::size_t nbands,
                                  std::span<std::complex<double>> box_values);

    // ---- wave-22/B2b（ADR-0064 D6.4）：会话驻留惰性块 psinkr（当前 (ik, iband) 的实空间 ψ）----
    // **不是算符管理的内存**（用户架构纠正）：owner = session/驻留侧；块标签 = (ik, iband,
    // wfc_version)；标签相同且就绪 ⇒ **零 iFFT**（返回计数不变）；否则触发/提交一次 iFFT
    // （消费既有 `fft_g_to_grid` + wave 划分；禁第二套 FFT/scatter）。
    // 规模/布局 = density 实空间 slab 布局（nplane_local·nx·ny complex128，与 `rho_grid` /
    // `potential_grid` 共格——缺省 ρ-padded 网格约定；ψ-尺度稀疏格点本卡未实装）；数值 = 本 rank
    // 球内系数 `wfc(ik)[iband]` 的 iFFT（与 `fft_g_to_grid` 同口径：**不除 √volume**）。
    // 生命周期：`prepare_eigensolve` 定尺并作废；`accept_wfc`（front/back 奇偶换指针）作废；
    // setup / clean 随 `release_prepared` 作废；显式 `invalidate_psinkr` 亦作废。计数器
    // `psinkr_refresh_count` 单调累计（不随 release 归零），供惰性计量硬门。
    //   - `ensure_psinkr`：驻留侧就地 iFFT（MPI server 轨；返回累计 iFFT 计数）；
    //   - `commit_psinkr`：threads 参考路径（Python numpy `fft_g_to_grid`）结果写回驻留槽
    //     （slab 布局；设标签并计一次；返回累计计数）；
    //   - `invalidate_psinkr`：显式作废（threads 零拷视图就地改 wfc 后的契约入口）；
    //   - `psinkr()`：驻留零拷贝视图（须先 ready）。
    std::uint64_t ensure_psinkr(std::size_t ik, std::size_t iband, std::uint64_t wfc_version);
    std::uint64_t commit_psinkr(std::size_t ik, std::size_t iband, std::uint64_t wfc_version,
                                std::span<const std::complex<double>> values);
    void invalidate_psinkr() noexcept;
    bool psinkr_ready() const noexcept;
    std::uint64_t psinkr_refresh_count() const noexcept;
    std::span<std::complex<double>> psinkr() noexcept;
    std::span<const std::complex<double>> psinkr() const noexcept;

    // ---- wave-22/B6b-2：盒 act 与 psinkr 同带共享（s=1 粗网格；计数与 wfc 版本镜像）--------
    // 驻留侧 wfc 版本索引（逐 k；与 client 会话 `wfc_version` 同事件递增：`prepare_eigensolve`
    // 清零、`accept_wfc`（含 eigensolve OK 内部 accept）与 `note_wfc_write`（PUSH_FIELD wfc）
    // 递增）。盒 handler 的 operand 同一性判定失败时**不**触碰 psinkr；成功时以本版本调
    // `ensure_psinkr`（同一标签 ⇒ 零 iFFT）。
    std::uint64_t wfc_version(std::size_t ik) const noexcept;
    void note_wfc_write(std::size_t ik) noexcept;
    //: 盒路径自行 iFFT 累计计数（单调；`psinkr_refresh_count` 只计 `ensure_psinkr`/`commit_psinkr`
    //: 的 iFFT，本计数另计 `box_kernels` 自行 `fft_g_to_grid` 的盒路径 iFFT；测试可读）。
    std::uint64_t box_fft_count() const noexcept;
    void note_box_fft() noexcept;

    // ---- wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：长程局域势 G 表 vloc_lr_g setup 驻留槽 ----
    // `V_lr(G) = vloc_g(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)`（`S_κ` = 物种 κ 单位权重结构因子，
    // 消费既有 `calc_structure_factor`；`v̂_sr` = S1 v_sr 样条的 `calc_short_radial_fourier` 求积
    // （未归一化径向 FT）；**(1/Ω) 是 G 空间系数归一化**——与 `vloc_g` 的 `(4π/Ω)` 口径一致，
    // 分配恒等式 V_sr(G)+V_lr(G)=vloc_g(G) 由它闭合；禁第二套相位求和/径向 FT）。
    // 驻留侧就地构建（无 host 大数组下行）：每 rank 只算本 rank 的 density G 行（逐行 pointwise
    // ⇒ 与 rank 数逐位无关）。
    // 前置：setup + prepare_potential（vloc_g 槽）+ prepare_forces（positions 槽 +
    //       逐原子物种号驻留）；盒复用路径还需 prepare_box_cache，非盒路径用显式逐物种 V_loc
    //       径向表（或已备的 pwproj_grid_radius + stress_local_radial）现场建统一 v_sr 样条。
    //       `key` = sha256(positions 指纹 ‖ s1_key ‖ vloc_g 内容指纹 ‖ 方法参数)：相同且就绪 ⇒
    //       跳过重算（计量 = `vloc_lr_build_count`）。
    // 失效：setup/clean、prepare_potential、prepare_forces、prepare_boxes、prepare_pwproj、
    //       S1 重建（prepare_box_cache rebuild_spline）均作废（无布尔 stale 旗标）。
    // 返回累计构建计数（u64）。
    // 〔U1（ADR-0087 增补 A2，2026-12-27）：`v_sr` 公式按 `method` 显式分派〕
    //   - `method="mask"`：`v_sr(r) = V_loc(r) − (m*V_loc)(r)`（mask 表由调用方给，`rc_mask`
    //     逐物种）；`method="erf"`：`v_sr(r) = V_loc(r) + Z_κ erf(β_er r)/r`（`z_valence` 逐
    //     物种、`beta_er`（Bohr⁻¹）、`rmax_sr`（Bohr））。`"erfc"` 须由入口归一为 `"erf"`。
    //   - `reuse_box_short=true`（method="mask" 且参数与盒 S1 完全一致）：直接复用
    //     `box_short_splines_`（与 `box_short_values`/盒力应力**同一对象**），保证盒 SR/LR 同源。
    //   - 否则用统一构建器 `adm::build_short_radial_spline` 现场建本地 `v_sr` 样条（节点 =
    //     均匀 sr 网格），并把每物种径向表（节点/值/截断）存入 `vloc_sr_*` 槽供显式读回
    //     （`vloc_sr_radial_*` 访问器；KB 级小表，setup 一次）。
    //   - 边界残余门：mask 用 `tol_mask_boundary`、erf 用 `tol_sr_boundary`（≤ 0 ⇒ 不设门）；
    //     超限抛 std::invalid_argument（可恢复参数错误，含实测残余与建议）。
    struct VlocLrSpec {
        std::string method = "mask";       // "mask" | "erf"（"erfc" 入口归一为 "erf"）
        double beta_er = 0.5;              // erf：β_er（Bohr⁻¹）
        double rmax_sr = 20.0;             // erf：rmax_sr（Bohr）
        double tol_sr_boundary = 1e-7;     // erf：边界残余上限（Ha）
        double tol_mask_boundary = 1e-3;   // mask：边界残余上限（Ha；Si 实测 rc=4 → 9.7e-5）
        double sr_dr = 0.02;               // 均匀 sr 节点步长（Bohr）
        bool reuse_box_short = false;      // true ⇒ 复用 box_short_splines_（与盒 S1 同源）
    };
    std::uint64_t prepare_vloc_lr(std::uint64_t key, const VlocLrSpec& spec,
                                  std::span<const double> z_valence_by_species,
                                  std::span<const double> mask_rc_by_species,
                                  std::span<const std::span<const double>> mask_nodes,
                                  std::span<const std::span<const double>> mask_values,
                                  std::span<const std::span<const double>> local_nodes = {},
                                  std::span<const std::span<const double>> local_values = {});
    //: 本次 `vloc_lr_g` 构建所用的逐物种 `v_sr` 径向表（显式读回；硬门 3）。缺槽 ⇒ 空。
    std::size_t vloc_sr_nspecies() const noexcept;
    std::span<double> vloc_sr_radial_nodes(std::size_t kappa);
    std::span<double> vloc_sr_radial_values(std::size_t kappa);
    std::span<double> vloc_sr_cutoffs();
    bool vloc_lr_ready() const noexcept;
    std::uint64_t vloc_lr_build_count() const noexcept;
    std::span<std::complex<double>> vloc_lr_g() noexcept;
    std::span<const std::complex<double>> vloc_lr_g() const noexcept;

    // ---- wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 核驻留句柄与 act 原语 ----
    // 句柄归本 context（setup prepare 一次；禁静默重建）：
    //   - prepare_box_fft：按驻留盒自有格点尺寸（box_grid_shape/offsets；plan 不读 origin/spacing）
    //     建每盒 FFT plan 缓存；`key`（= 盒格点尺寸指纹）相同且驻留 shape/offsets 未变 ⇒ 跳过重建
    //     （计量 = box_fft_build_count）。返回 (累计 plan 构建计数, plan_bytes)。前置：setup +
    //     prepare_boxes。wave-23/C2（F3c）：纯位置平移（origin 变、shape 不变）不再重建 plan。
    //   - prepare_box_spectral：按同四表（含 origin/spacing：shifted_origin/spacings 参与 act
    //     相位/频率换算，check_grids_match 强制相等）+ `kernel_width` 建 KB 窗/去卷积表与 padded
    //     盒 FFT 计划（per-axis padded ≥ 2w）。`key` 相同 + 同 kernel_width + 驻留四表未变 ⇒ 跳过
    //     重建（计量 = box_spectral_build_count）。返回 (累计窗表重建计数, window_bytes)。
    //     前置：setup + prepare_boxes。
    //   - 失效：setup/clean（release_prepared）作废两句柄与就绪位；`prepare_boxes` **不再**无条件
    //     作废（wave-23/C2 F3c）——就绪位按建句柄时的驻留几何签名自校验（`box_fft_ready` /
    //     `box_spectral_ready` 只在签名与当前驻留表一致时为真），消费侧过期即显式拒绝（act 核内
    //     `check_*` 同样拒绝）。计数器单调保留。计划/窗表是不透明 C++ 对象，**不进 Field 数据面**；
    //     Python 描述符只留标量元数据（nbox / kernel_width / padded shapes / plan_bytes /
    //     window_bytes）。
    //   - act 原语（threads 轨；MPI 盒划分/act 归 B6）：对同一批 resident 几何四表调用
    //     `adm/pw/box_fft.h` / `box_spectral.h` 的本地核；输出由调用方（Python 绑定）分配。
    std::pair<std::uint64_t, std::uint64_t> prepare_box_fft(std::uint64_t key);
    bool box_fft_ready() const noexcept;
    std::uint64_t box_fft_build_count() const noexcept;
    std::uint64_t box_fft_plan_bytes() const noexcept;
    std::size_t box_fft_worker_count() const noexcept;
    std::pair<std::uint64_t, std::uint64_t> prepare_box_spectral(std::size_t kernel_width,
                                                                 std::uint64_t key);
    bool box_spectral_ready() const noexcept;
    std::uint64_t box_spectral_build_count() const noexcept;
    std::uint64_t box_spectral_window_bytes() const noexcept;
    std::uint64_t box_spectral_plan_bytes() const noexcept;
    std::size_t box_spectral_kernel_width() const noexcept;
    std::span<const std::size_t> box_spectral_padded_shapes() const noexcept;
    void box_fft_to_g(std::span<const double> values, std::size_t nbands,
                      std::span<std::complex<double>> coeff);
    void box_fft_to_g(std::span<const std::complex<double>> values, std::size_t nbands,
                      std::span<std::complex<double>> coeff);
    void box_fft_to_boxes(std::span<const std::complex<double>> coeff, std::size_t nbands,
                            std::span<double> values);
    void box_fft_to_boxes(std::span<const std::complex<double>> coeff, std::size_t nbands,
                            std::span<std::complex<double>> values);
    void box_spectral_spread(std::span<const std::complex<double>> coefficients,
                             std::size_t nbands, std::size_t ng,
                             std::span<const double> g_vectors,
                             std::span<std::complex<double>> values);
    void box_spectral_gather(std::span<const std::complex<double>> values, std::size_t nbands,
                             std::size_t ng, std::span<const double> g_vectors,
                             std::span<std::complex<double>> coefficients);
    //: 与 box_spectral_gather 同一内部实现的 G 加权逐盒矩变体（ADR-0077 D3-a）；box_moments
    //: 形状 (nbox, nbands, ng, 3)，M[b,k,g,d] = i·g_d·contrib_b（逐盒分辨）。矩 scratch 由调用方
    //: 分配/持有（不新增默认生产 owner/wire）。
    void box_spectral_gather_moment(std::span<const std::complex<double>> values, std::size_t nbands,
                                    std::size_t ng, std::span<const double> g_vectors,
                                    std::span<std::complex<double>> coefficients,
                                    std::span<std::complex<double>> box_moments);

    // ---- wave-22/B4（ADR-0064 D6.2/D6.5）：耦合原语（上盒 stencil / 伴随累加 / S2 索引映射）----
    // S2 派生表（随 box_table_ready_ 同生共死；prepare_box_cache 在驻留侧就地构建，无 host 往返）：
    //   - `box_grid_index_`：(Σnb,) int64，盒点 → stencil 网格 C-order 节点下标（公度整数算术，
    //     消费 B1 origin/spacing，setup 一次；禁 act 期推导/第二套几何解码）；
    //   - `box_upload_offsets_long_`：(Σnb·64,) int64，B2a stencil 偏移的本地类型化副本（f64 Field
    //     表之外的内部驻留副本；C++ 耦合核消费 int64）；
    //   - `box_grid_refine_`：全部盒同一公度整数 s（B2a 显式拒绝混合 s）；`box_grid_node_aligned_`：
    //     盒点是否落在 stencil 网格节点上（B1 origin snap；false ⇒ grid_gather/grid_refine 显式
    //     拒绝，spline/box_nufft 可用）；
    //   - `box_upload_selection_`（wave-23/H47 H7）：(Σnb,) uint8 上盒选择阵**判定表**
    //     （`detect_selection_entries` 产出；空 = 无快路径）。键 = 既有 box_key（s2_key）、与
    //     `box_grid_index_` **同批驻留 + 同批作废**（`clear_box_coupling_tables`），随
    //     prepare_box_cache 每次调用按活 stencil 表刷新（agent 直改 stencil 活表后按既有 init
    //     链重算，无新键/新计数器/新失效机制）。消费 = 本 context 的 accumulate_boxes_to_grid
    //     act（threads 与 server 同 context 共用）。
    std::size_t box_grid_refine() const noexcept;
    bool box_grid_node_aligned() const noexcept;
    std::span<const std::int64_t> box_grid_index() const noexcept;
    //: 判定表字节数（只读诊断；0 = 空/无快路径或无缓存。非 wire 面）。
    std::size_t box_upload_selection_bytes() const noexcept;
    // act 原语（threads 轨；MPI 盒划分 / act 归 B6）：消费驻留几何/stencil/索引表，act 期零重建。
    //   - gather_boxes_from_grid：全局 stencil 网格场 (nbands, prod(grid_shape)) → 盒值 (nbands, Σnb)
    //     （U1/U2 节点取值；需 node_aligned，否则 std::invalid_argument）；
    //   - upload_boxes_from_grid：U3 上盒稀疏乘（Hermite 表 + 64 项 stencil 乘）；
    //   - accumulate_boxes_to_grid：C3 返回耦合（上述上盒算子链的真离散伴随 Wᵀ；累加 +=）。
    // 输出/输入缓冲由调用方分配（借用 span）；grid_shape = box_grid_refine × (ngrid_x,y,z)。
    void gather_boxes_from_grid(std::span<const std::complex<double>> grid_values,
                                std::size_t nbands, std::span<std::complex<double>> box_values);
    void upload_boxes_from_grid(std::span<const std::complex<double>> grid_values,
                                std::size_t nbands, std::span<std::complex<double>> box_values);
    void accumulate_boxes_to_grid(std::span<const std::complex<double>> box_values,
                                  std::size_t nbands, std::span<std::complex<double>> grid_values);
    // 球格点伴随累加 Wᵀ（threads 与 server 共用同一 C++ 核，无第二套 stencil/Python 循环）：
    // point_values (nbands, spherical_stencil_points()) → 累加（+=）进 grid_values
    // (nbands, prod(stencil_grid_shape))；消费驻留 spherical_upload_weights_/
    // spherical_upload_offsets_long_ 的紧凑张量积表（`adm::points_compact_scatter`，
    // 与 `upload_grid_to_spherical` 精确互伴；无样条表、无三对角伴随链）。
    void accumulate_spherical_to_grid(std::span<const std::complex<double>> point_values,
                                      std::size_t nbands,
                                      std::span<std::complex<double>> grid_values);

    // ---- wave-39/W3-B1（ADR-0085 D6）：H_box 属主计划与通信结构计数 ----
    // 计划随 S2/盒表与几何代际在 clear_box_coupling_tables() 失效；同代际复用不重建。
    const std::shared_ptr<BoxDomainPlan>& box_domain_plan() const noexcept;
    std::shared_ptr<BoxDomainPlan>& mutable_box_domain_plan() noexcept;
    // 10 槽局部计数（各 rank 同型；域核仅在本 rank 累加，读取经 box_domain_stats() 跨 rank 汇总）：
    // 0 plan_build_count / 1 owned_points_total / 2 full_grid_collective_bytes /
    // 3 overlap_allreduce_calls / 4 overlap_allreduce_bytes / 5 plane_exchange_send_bytes /
    // 6 plane_exchange_recv_bytes / 7 owned_points_min / 8 owned_points_max / 9 owned_points_mean。
    std::array<std::uint64_t, 10>& mutable_box_domain_stats() noexcept;
    void record_uniform_owned(std::uint64_t count) noexcept;
    std::array<std::uint64_t, 10> box_domain_stats() const;
    void reset_box_domain_stats() noexcept;

    // ---- wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用任意点集紧凑 stencil token 槽 ----
    // token → 属主域计划（`BoxDomainPlan` 的 generic 点集槽）；与内置 uniform/spherical 盒与
    // 球格点表**完全独立**（禁借用 spherical_upload_* 槽做暂存）。容量上限由
    // `POINT_STENCIL_SLOT_LIMIT`（见 `adm/scf/box_hamiltonian.h`）约束，满时丢最旧 token；
    // setup/clean（`release_prepared`）全清。跨会话隔离 = 每会话独立 context 实例自带本表。
    std::map<std::uint64_t, std::shared_ptr<BoxDomainPlan>>& point_stencil_plans() noexcept;
    std::uint64_t& mutable_point_stencil_seed() noexcept;

    // ---- wave-22/B6a-3（ADR-0064 D6.3/D6.5）：加密网格（s≥2）分布式 FFT 槽 ----
    // 仅 `box_grid_refine() > 1` 时在 `prepare_box_cache`（setup 一次）建立：`refine × global` 网格
    // 的 `FftGridRankPartition` + 每 k `PlanewaveParallelMapping` + 棒表 + 4 槽 FFTW plan +
    // 工作缓冲。**同一 FFT 核 `adm/fft/fft_kernel.h` 与既有划分/映射构建器在不同网格上的第二套
    // plan，非第二套 FFT 实现**：映射由全局 G 的 Miller 三元组按 refined 形状取模重建，划分
    // 经 `build_fft_partition_inherit` 继承粗网格棒 owner（⇒ 每 rank 本地行序与粗网格
    // `map_wave(ik)` 逐行同序，可直接喂 `fft_g_to_grid`）。
    // 生命周期（wave-23/C2 F3b 键修正）：真实输入 =（refine s、setup 网格 ngrid_*、maps_wave_、
    // 划分）；setup/clean（`release_prepared`）作废；**`prepare_boxes` / `prepare_pwproj` 不再
    // 连带作废**（它们不动这些输入）；s 变更时在 `prepare_box_cache` 按 refine 键重建、同键
    // 跳过（build_count 不变；省每离子步 O(ng) 通信 + plan 建）。`refined_fft_bytes()` 如实记录
    // 本 rank 驻留工作缓冲 + plan 句柄槽字节数（FFTW 内部 plan 对象不透明不计）；s=2 ⇒ 网格
    // 点数 8×（`refine³·npt`）。
    bool refined_fft_ready() const noexcept;
    std::size_t refined_fft_refine() const noexcept;
    std::uint64_t refined_fft_build_count() const noexcept;
    std::uint64_t refined_fft_bytes() const noexcept;
    const FftGridRankPartition& partition_refined() const noexcept;
    const PlanewaveParallelMapping& map_refined(std::size_t ik) const noexcept;
    std::span<const std::int32_t> stick_columns_refined() const noexcept;
    Buffer<std::complex<double>>& slab_work_refined() noexcept;
    Buffer<std::complex<double>>& stick_work_refined() noexcept;
    Buffer<std::complex<double>>& send_buf_refined() noexcept;
    Buffer<std::complex<double>>& recv_buf_refined() noexcept;
    const Buffer<fftw_plan>& plans_refined() const noexcept;
    // 加密网格 FFT 布局校验工作区（ADR-0079 D3：per-slot 持有，setup/refine 定尺复用）。
    std::span<char> validate_taken_refined() noexcept;
    std::span<std::size_t> validate_locals_refined() noexcept;
    std::span<std::size_t> validate_counts_refined() noexcept;

private:
    //: 盒局域 FFT/NUFFT 句柄作废（setup/clean；计数器保留）。wave-23/C2（F3c）：`prepare_boxes`
    //: 不再无条件调它——句柄真实输入分别是盒格点尺寸（BoxFft）与 origin‖spacing‖shape‖offsets +
    //: kernel_width（BoxSpectral），由就绪位自校验（签名比对）与 prepare_*_box_* 的键比对裁决。
    void invalidate_box_transforms() noexcept;
    //: BoxFft plan 的驻留几何签名比对（只比 offsets + shape：plan 真实输入；origin/spacing 无关）。
    bool box_fft_signature_matches() const noexcept;
    //: BoxSpectral 句柄的驻留几何签名比对（origin‖spacing‖shape‖offsets：shifted_origin /
    //: spacings 参与 act 且 check_grids_match 强制相等 ⇒ 均为真实输入）。
    bool box_spectral_signature_matches() const noexcept;
    //: S2 耦合派生表作废（与 box_table_ready_ 同批；prepare_boxes/prepare_pwproj/release 调）。
    //: wave-23/C2（F3b）：不再连带作废加密网格 FFT 槽（其真实输入不含盒几何/pwproj 布局）。
    void clear_box_coupling_tables() noexcept;
    //: pwproj 派生下游作废（S1/S2 盒缓存表 + 耦合派生表 + vloc_lr_g）：`prepare_pwproj` 的重建
    //: 与同键路径共用（wave-23/C2 F3a）。
    void invalidate_box_cache_dependents() noexcept;
    //: β·Y 球格点表的独立构建体（wave-23/H23 H2；不写成 rebuild_table 循环内 if）：
    //: 只读 β 样条 + pwproj 角动量 + 球格点相对偏移与球格点两表内容，**不读 positions / 盒几何**；
    //: 返回按物种升序相接的行主序表（球格点未 setup ⇒ 空表），调用方整批换槽。
    std::vector<double> build_spherical_table(
        const std::vector<CubicSpline1D>& projector_splines,
        std::span<const std::uint32_t> box_species,
        std::span<const std::size_t> spherical_offsets,
        std::span<const double> cutoff_by_species, std::span<const double> current_positions,
        std::span<const double> box_anchor_centers) const;
    //: β·Y 球格点梯度表的独立构建体（与 build_spherical_table 同输入/同按盒堆叠布局）。
    std::vector<double> build_spherical_gradient_table(
        const std::vector<CubicSpline1D>& projector_splines,
        std::span<const std::uint32_t> box_species,
        std::span<const std::size_t> spherical_offsets,
        std::span<const double> cutoff_by_species, std::span<const double> current_positions,
        std::span<const double> box_anchor_centers) const;
    //: stencil 网格点数 = box_grid_refine · ngrid_x · ngrid_y · ngrid_z（setup 期已校验）。
    std::size_t stencil_grid_points() const noexcept;
    //: 当前驻留 stencil 网格形状 (refine·ngrid_x, refine·ngrid_y, refine·ngrid_z)。
    std::array<std::size_t, 3> stencil_grid_shape() const noexcept;
    //: 当前驻留盒自有格点四表的借用视图（仅 boxes_ready_ 时有效）。
    BoxGridSpec resident_box_geometry() const;
    // 释放 T3a A/B 组（setup 重建/clean 时）；标志复位，故 prepare 须重跑。
    void release_prepared() noexcept;
    // 本 rank 的 max_ik ng_w(ik)（纯读 maps_wave_）。
    std::size_t wave_max() const noexcept;
    // 按块列偏移（长 nblocks+1、首尾相接）重划 KB 耦合块存储（单一权威）。
    // preserve_content=true 且现有布局偏移与新偏移逐值相同 ⇒ 保留块内容（不重划）；否则清零重划。
    void layout_kb_c_blocks(std::span<const std::size_t> offsets, bool preserve_content);
    // 显式逐值比较：现有 KB 耦合块布局偏移与给定偏移同长且逐值相同。
    bool kb_c_offsets_match(std::span<const std::size_t> offsets) const noexcept;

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
    // ADR-0079 D3：wave/density 划分槽的 FFT 布局校验工作区（setup 定尺；std::vector 因
    // Buffer 只收 f64/complex128，沿 stick_columns_wave_ 先例）。
    std::vector<char> validate_taken_wave_;
    std::vector<std::size_t> validate_locals_wave_;
    std::vector<std::size_t> validate_counts_wave_;
    std::vector<char> validate_taken_density_;
    std::vector<std::size_t> validate_locals_density_;
    std::vector<std::size_t> validate_counts_density_;
    // ADR-0079 P3：通信计数/游标 scratch（setup 定尺 nrank；per-session 持有、跨调用复用）。
    std::vector<std::int32_t> comm_count_int_;
    std::vector<std::int32_t> comm_start_int_;
    std::vector<std::size_t> exchange_cursor_;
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
    // wave-14/25f-4：KB 耦合逐物种块存储（单一权威；取消 rank² 全矩阵驻留）。
    std::vector<Buffer<double>> kb_c_blocks_;
    std::vector<std::span<const double>> kb_c_block_views_;
    std::vector<std::size_t> kb_c_block_offsets_;
    // T3b C 组：三势 staging + 组装 scratch + ρ 复数 staging（全 Buffer，无新类型本体）。
    Buffer<std::complex<double>> vh_g_;
    Buffer<std::complex<double>> vloc_g_;
    Buffer<double> vxc_grid_;
    Buffer<std::complex<double>> vxc_complex_;
    Buffer<std::complex<double>> vxc_g_;
    Buffer<std::complex<double>> rho_complex_;
    // T3c D 组：19 条 forces scratch + UPF/positions/charges staging + 驻留 span 表。
    Buffer<std::complex<double>> forces_grid_scratch_;
    Buffer<std::complex<double>> forces_field_g_;
    Buffer<double> forces_g_cart_;
    Buffer<double> forces_g_squared_;
    Buffer<double> forces_kinetic_;
    Buffer<double> force_work_;
    Buffer<double> force_component_;
    Buffer<double> masked_positions_;
    Buffer<double> ewald_g_cart_;
    Buffer<double> ewald_g_squared_;
    Buffer<std::complex<double>> ewald_charge_structure_factor_;
    Buffer<std::complex<double>> kb_force_projection_local_;
    Buffer<std::complex<double>> kb_force_projection_;
    Buffer<std::complex<double>> kb_force_gradient_local_;
    Buffer<std::complex<double>> kb_force_gradient_;
    Buffer<double> positions_;
    Buffer<double> charges_;
    std::vector<Buffer<std::complex<double>>> vloc_form_factor_;
    std::vector<Buffer<std::complex<double>>> core_form_factor_;
    std::vector<std::span<const std::complex<double>>> vloc_species_views_;
    std::vector<std::span<const std::complex<double>>> core_species_views_;
    std::vector<std::span<const std::complex<double>>> wfc_band_views_;
    std::vector<std::span<const double>> g_shifted_views_;
    std::vector<std::span<const std::complex<double>>> kb_p_views_;
    // 逐物种记账（prepare_stress 的逐物种槽位定尺用；prepare_forces 时一次算定）。
    std::vector<std::size_t> rank_by_species_;
    std::vector<std::size_t> atoms_by_species_;
    std::vector<std::size_t> species_column_offsets_;
    std::size_t natom_forces_ = 0;
    std::size_t nspecies_forces_ = 0;
    // U1 收尾：prepare_forces 已传入的逐原子物种号驻留（与 forces_ready_ 同寿命；
    // 非盒 prepare_vloc_lr 复用，非平行新表）。
    std::vector<std::int32_t> forces_species_index_;
    double cutoff_rho_hartree_ = 0.0;
    bool forces_ready_ = false;
    // T3c-4b E 组：10 条 staging（Python 填）+ 17 条 scratch（核写）+ Ewald 表容量。
    // 逐物种 staging（vector 下标 = `kappa`）：结构因子 / V_loc / ρ_c / positions / Z / KB 耦合块。
    Buffer<double> stress_g_cart_;
    Buffer<double> stress_g_squared_;
    std::vector<Buffer<std::complex<double>>> stress_structure_factor_;
    Buffer<std::complex<double>> stress_vxc_g_;
    Buffer<double> stress_ewald_g_cart_;
    Buffer<double> stress_ewald_g_squared_;
    Buffer<std::complex<double>> stress_ewald_structure_factor_;
    Buffer<double> stress_pair_vectors_;
    Buffer<double> stress_pair_distances_;
    Buffer<double> stress_pair_charge_products_;
    std::vector<Buffer<double>> stress_local_radial_;
    std::vector<Buffer<double>> stress_core_radial_;
    std::vector<Buffer<double>> stress_positions_;
    std::vector<Buffer<double>> stress_valence_charge_;
    Buffer<double> stress_weights_;
    Buffer<double> stress_local_deriv_integrand_;
    Buffer<double> stress_local_radial_derivative_;
    Buffer<double> stress_local_derivative_;
    Buffer<double> stress_core_derivative_integrand_;
    Buffer<double> stress_core_radial_derivative_;
    Buffer<double> stress_core_derivative_;
    Buffer<double> stress_ewald_weights_;
    Buffer<double> stress_kinetic_weights_;
    Buffer<double> stress_kb_g_norm_;
    Buffer<double> stress_kb_unit_vectors_;
    Buffer<double> stress_kb_integrand_;
    Buffer<double> stress_kb_radial_fourier_;
    Buffer<double> stress_kb_radial_derivative_;
    Buffer<double> stress_kb_harmonic_;
    Buffer<std::complex<double>> stress_kb_atom_phase_;
    Buffer<std::complex<double>> stress_kb_projector_derivative_;
    Buffer<std::complex<double>> stress_kb_derivative_local_;
    std::size_t stress_ewald_g_capacity_ = 0;
    std::size_t stress_pair_capacity_ = 0;
    std::vector<std::size_t> stress_projectors_by_species_;
    std::vector<std::size_t> stress_radial_by_species_;
    std::vector<std::size_t> stress_rank_by_species_;
    double stress_alpha_ = 0.0;
    bool stress_ready_ = false;
    // wave-14/25c-1 F 组（pwproj）：per-species 径向 staging（int 元数据非 Buffer）+ per-k 投影
    // 系数槽 + scratch（核写）+ 逐物种列块记账。
    std::vector<Buffer<double>> pwproj_radial_;
    std::vector<std::vector<int>> pwproj_angular_momenta_;
    std::vector<std::vector<int>> pwproj_radial_indices_;
    std::vector<Buffer<double>> pwproj_grid_radius_;
    std::vector<Buffer<double>> pwproj_grid_weights_;
    std::vector<Buffer<std::complex<double>>> pwproj_p_;
    Buffer<double> pwproj_g_norm_;
    Buffer<double> pwproj_unit_vectors_;
    Buffer<double> pwproj_integrand_;
    Buffer<double> pwproj_radial_fourier_;
    Buffer<double> pwproj_harmonic_;
    Buffer<std::complex<double>> pwproj_block_;
    std::vector<std::size_t> pwproj_columns_by_species_;
    std::vector<std::size_t> pwproj_radial_by_species_;
    std::size_t pwproj_natom_ = 0;
    std::size_t pwproj_column_total_ = 0;
    //: wave-23/C2（F3a）：`prepare_pwproj` 布局 key（natom/逐物种 (l,ζ)/nmesh/nk/wave_max）；
    //: 同键跳过 F 组缓冲重分配与清零。0 = 未备料（release_prepared 归零）。
    std::uint64_t pwproj_key_ = 0U;
    bool pwproj_ready_ = false;
    // wave-14/25d-1 G 组：KB 列 → pwproj 列的置换表（整数元数据，非 Buffer；prepare 期一次定尺）。
    std::vector<std::size_t> kb_from_pwproj_columns_;
    bool kb_from_pwproj_ready_ = false;
    // wave-18/B1：mask 径向表驻留槽（逐物种，f64；prepare_mask_radial 定尺，push 填内容）。
    std::vector<Buffer<double>> mask_radial_;
    bool mask_radial_ready_ = false;
    // wave-21/E3 + wave-22/B1（ADR-0064 D2）：盒自有格点槽（origin/spacing/shape 各 nbox*3；
    // weights/mask 各 Σnb；offsets 随 prepare_boxes 定尺为 (nbox+1) 元数据）。
    std::vector<std::size_t> box_grid_offsets_;
    Buffer<double> box_grid_origin_;
    Buffer<double> box_grid_spacing_;
    Buffer<double> box_grid_shape_;
    Buffer<double> box_grid_weights_;
    Buffer<double> box_grid_mask_;
    bool boxes_ready_ = false;
    // wave-21/E4：球格点求积表驻留槽（f64 Buffer 定尺；内容由 setup 下推/数据平面写入）。
    Buffer<double> box_spherical_points_;
    Buffer<double> box_spherical_weights_;
    bool box_spherical_ready_ = false;
    // wave-22/B6a-1a：盒→rank 划分计划槽（ranges (nrank,2) + route (nbox,)，f64 精确整数语义）。
    Buffer<double> box_rank_ranges_;
    Buffer<double> box_rank_route_;
    std::size_t box_rank_nrank_ = 0U;
    std::uint64_t box_rank_positions_key_ = 0U;
    std::uint64_t box_rank_declaration_key_ = 0U;
    bool box_rank_ready_ = false;
    std::uint64_t box_rank_build_count_ = 0U;
    // wave-22/B2a：S1/S2 盒缓存表（S1 = 物种级径向样条；S2 = 盒几何派生 f64 表）。
    // 计数器单调累计（不随 release 归零）：供 setup 一次/不重建的计量硬门。
    // wave-38/RS-C1：`box_projector_splines_` = S1 掩模带限投影子径向样条 g = w_m'·m
    // （`build_masked_projector_spline` 产物；S2 盒表由它 × Y 生成）。
    std::vector<CubicSpline1D> box_projector_splines_;
    std::vector<CubicSpline1D> box_short_splines_;
    std::vector<double> box_rc_;
    std::uint64_t box_species_key_ = 0U;
    std::uint64_t box_shape_key_ = 0U;
    bool box_spline_ready_ = false;
    bool box_table_ready_ = false;
    std::uint64_t box_spline_build_count_ = 0U;
    std::uint64_t box_table_build_count_ = 0U;
    //: wave-23/H23（H2）：β·Y 球格点表独立槽生命周期（键 = species_key ∪ 球内容指纹；位置无关）。
    //: 计数器单调累计（不随 release 归零）；`box_beta_y_spherical_` 同槽复用（无新增驻留槽）。
    std::uint64_t spherical_table_key_ = 0U;
    bool spherical_table_ready_ = false;
    std::uint64_t spherical_table_build_count_ = 0U;
    Buffer<double> box_beta_y_uniform_;
    //: ADR-0085 D4：β·Y 梯度表（uniform 档；3·行 × 点；与 box_beta_y_uniform 同批提交/作废）。
    Buffer<double> beta_y_uniform_gradient_;
    Buffer<double> box_beta_y_spherical_;
    //: C20：β·Y 球格点梯度表（3·行 × 点；与 box_beta_y_spherical 同独立键/同生命周期）。
    Buffer<double> box_beta_y_gradient_;
    Buffer<double> box_short_values_;
    //: ADR-0085 D4：v_sr 盒点梯度表（扁平 (Σnb,3) 点主序；与 box_short_values_ 同批生命周期）。
    Buffer<double> box_short_gradient_;
    //: ADR-0085 D4/D8：固定盒点绝对坐标（(Σnb,3) 展平；与 S2 表同批提交/作废）。
    Buffer<double> box_points_;
    //: ADR-0085 D5：逐盒固定锚中心小表（(nbox,3) 展平；与 box_points_ 同批提交/作废）。
    Buffer<double> box_anchor_centers_;
    Buffer<double> box_upload_weights_;
    Buffer<double> box_upload_offsets_;
    // wave-22/B5a-sph：球格点 stencil S2 表（与 S2 同生命周期；int64 本地副本同 B4 口径）。
    Buffer<double> spherical_upload_weights_;
    Buffer<double> spherical_upload_offsets_;
    std::vector<std::int64_t> spherical_upload_offsets_long_;
    std::size_t spherical_stencil_points_ = 0U;
    //: wave-23/C16：stencil 网格样条 ψ 无关因子（三轴均匀节点 + 每轴三对角分解；ADR-0056 §11
    //: 固定基础设施）。真实输入 = stencil 网格形状（refine·ngrid，setup/盒几何定），与 ψ/带/
    //: 分量/act 无关：在 `prepare_box_cache` 的 S2 重建批内按形状比对构建（同形状跨离子步保留），
    //: setup 重建/clean（`release_prepared`）作废；act 上盒传入 `upload_*` 因子重载复用。
    std::optional<SplineGridFactor> stencil_spline_factor_;
    // wave-22/B4：S2 耦合派生表（与 S2 同生命周期；setup 在 prepare_box_cache 就地构建）。
    std::vector<std::int64_t> box_grid_index_;
    std::vector<std::int64_t> box_upload_offsets_long_;
    //: wave-23/H47（H7）：上盒选择阵判定表（(Σnb,) uint8；空 = 无快路径）。与 `box_grid_index_`
    //: 同批驻留/同批作废（`clear_box_coupling_tables`）；键 = 既有 box_key（s2_key），无新键/
    //: 新计数器/新失效机制。
    std::vector<std::uint8_t> box_upload_selection_;
    std::size_t box_grid_refine_ = 1U;
    bool box_grid_node_aligned_ = false;
    //: 逐原子物种号（prepare_box_cache 的 `box_species` 小表；vloc_lr_g 装配的 S_κ 用）。
    std::vector<std::uint32_t> box_species_;
    //: 球格点逐物种前缀和（prepare_box_cache 输入的小表副本；球格点未 setup ⇒ 空）。
    std::vector<std::size_t> box_spherical_offsets_;
    // wave-22/B6a-3：加密网格（s≥2）分布式 FFT 槽（与 S2 表同生命周期；计数器单调保留）。
    void build_refined_fft_slot(std::size_t refine);
    void invalidate_refined_fft() noexcept;
    FftGridRankPartition part_refined_;
    std::vector<PlanewaveParallelMapping> maps_refined_;
    std::vector<std::int32_t> stick_columns_refined_;
    Buffer<std::complex<double>> slab_work_refined_;
    Buffer<std::complex<double>> stick_work_refined_;
    Buffer<std::complex<double>> send_buf_refined_;
    Buffer<std::complex<double>> recv_buf_refined_;
    // ADR-0079 D3：加密网格槽的 FFT 布局校验工作区（与 refined 槽同生命周期）。
    std::vector<char> validate_taken_refined_;
    std::vector<std::size_t> validate_locals_refined_;
    std::vector<std::size_t> validate_counts_refined_;
    bool refined_fft_ready_ = false;
    std::size_t refined_fft_refine_ = 1U;
    std::uint64_t refined_fft_build_count_ = 0U;
    std::uint64_t refined_fft_bytes_ = 0U;
    // S1 v_sr 样条节点（均匀 sr 网格）与节点值（U1：`v_sr` 样条从 UPF 网格改为均匀 sr 网格，
    // `calc_short_radial_fourier`/盒表/力应力/`vloc_lr` 同源消费；与 v_sr 样条同批驻留/作废）。
    std::vector<Buffer<double>> box_short_nodes_;
    std::vector<Buffer<double>> box_short_node_values_;
    // U1：本次 `vloc_lr_g` 构建所用逐物种 `v_sr` 径向表（显式读回；与 vloc_lr_g 同批作废）。
    std::vector<Buffer<double>> vloc_sr_nodes_;
    std::vector<Buffer<double>> vloc_sr_values_;
    Buffer<double> vloc_sr_cutoffs_;
    // wave-22/B2b：长程局域势 G 表槽（prepare_potential 定尺 ng_density；prepare_vloc_lr 填值）。
    Buffer<std::complex<double>> vloc_lr_g_;
    bool vloc_lr_ready_ = false;
    std::uint64_t vloc_lr_key_ = 0U;
    std::uint64_t vloc_lr_build_count_ = 0U;
    // wave-22/B3：盒局域 FFT / NUFFT 驻留句柄与计量（计数器单调累计，不随 release 归零）。
    std::optional<BoxFft> box_fft_;
    std::optional<BoxSpectral> box_spectral_;
    bool box_fft_ready_ = false;
    bool box_spectral_ready_ = false;
    std::uint64_t box_fft_key_ = 0U;
    std::uint64_t box_spectral_key_ = 0U;
    std::uint64_t box_fft_build_count_ = 0U;
    std::uint64_t box_spectral_build_count_ = 0U;
    std::uint64_t box_fft_plan_bytes_ = 0U;
    std::uint64_t box_spectral_window_bytes_ = 0U;
    std::uint64_t box_spectral_plan_bytes_ = 0U;
    std::size_t box_spectral_kernel_width_ = 0U;
    std::vector<std::size_t> box_spectral_padded_shapes_;
    // wave-23/C2（F3c）：句柄建 plan/prepare 时的驻留几何签名（O(nbox) 小表；就绪位自校验用）。
    // box_fft 只记 shape+offsets（plan 真实输入）；box_spectral 记 origin+spacing+shape+offsets。
    std::vector<double> box_fft_shape_signature_;
    std::vector<std::size_t> box_fft_offset_signature_;
    std::vector<double> box_spectral_origin_signature_;
    std::vector<double> box_spectral_spacing_signature_;
    std::vector<double> box_spectral_shape_signature_;
    std::vector<std::size_t> box_spectral_offset_signature_;
    // wave-22/B2b：psinkr 惰性驻留块（prepare_eigensolve 定尺 slab_count；标签 (ik, iband,
    // wfc_version) 相同则零 iFFT）。计数器单调累计（不随 release 归零）。
    Buffer<std::complex<double>> psinkr_;
    bool psinkr_ready_ = false;
    std::size_t psinkr_ik_ = 0U;
    std::size_t psinkr_iband_ = 0U;
    std::uint64_t psinkr_version_ = 0U;
    std::uint64_t psinkr_refresh_count_ = 0U;
    // wave-22/B6b-2：逐 k wfc 版本（client wfc_version 镜像）+ 盒路径自行 iFFT 计数（单调）。
    std::vector<std::uint64_t> wfc_versions_;
    std::uint64_t box_fft_count_ = 0U;
    // wave-39/W3-B1（ADR-0085 D6）：属主计划与通信结构计数（10 槽定义见 box_domain_stats）。
    std::shared_ptr<BoxDomainPlan> box_domain_plan_;
    std::array<std::uint64_t, 10> box_domain_stats_local_{};
    // wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集紧凑 stencil 槽（token 从 1 起单调递增）。
    std::map<std::uint64_t, std::shared_ptr<BoxDomainPlan>> point_stencil_plans_;
    std::uint64_t point_stencil_seed_ = 1U;
    std::uint64_t box_domain_owned_uniform_ = 0U;
    Buffer<fftw_plan> plans_wave_; // 最后声明：析构先于工作缓冲
    Buffer<fftw_plan> plans_density_;
    Buffer<fftw_plan> plans_refined_; // wave-22/B6a-3：加密网格 plan（先于其工作缓冲析构）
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

} // namespace adm
