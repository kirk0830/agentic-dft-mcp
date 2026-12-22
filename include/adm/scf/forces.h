#pragma once

#include <complex>
#include <cstdint>
#include <span>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/planewave_parallel_mapping.h"

// ADR-0013 分层的 scf 层：form-factor 力的两个分项（局域赝势力 + NLCC 芯力），共用一条
// "结构因子相位导数"代数（镜像 Python `adm.scf.forces` 的 `_calc_form_factor_force` /
// `calc_force_local` / `calc_force_nlcc`，wave-2/15 已验收）：
//
//   F_a = −Ω·Re Σ_G field*(G)·f(G)·(−iG)·e^{−iG·R_a}          (Hartree / Bohr)
//
// f 是某个**刚性随原子平移**的球对称量的单原子倒空间变换（局域赝势 ṽ_loc 或芯密度 f_c），
// field 是对它求导时被当成常数的场（价密度 ρ_val 或 XC 势 v_xc）。两项只在 field/f 上不同：
//   calc_force_local：field = ρ_val(G)，f = ṽ_loc(G)（calc_vloc 的 S ≡ 1 输出）
//   calc_force_nlcc ：field = v_xc(G) ，f = f_c(G)  （calc_rho_from_core 的 S ≡ 1 输出）
//
// 相位约定与 structure_factor.h 一致（**负相位** e^{−iG·R_a}）。**G = 0 分量贡献为 0**
// （−iG = 0）：局域势的常数平移不产生力，无需特判。
//
// **物种无关**：只取一个 form_factor + 全/子集 positions；逐物种 scatter 是装配层职责
// （wave-3/16a-5），本内核没有 species 维。
//
// **本内核不做 FFT、不读 UPF、不建结构**：g_cart / field_g / form_factor / volume 全由调用方
// 以 G 空间 span 给出（field_g 是调用方 `fft_grid_to_g` 的输出）。
//
// 并行（同 scf/stress 的归约口径）：G 是**本地块**（本 rank 的系数子集；cd 只用于归约），逐本地
// G 逐原子 O(1) 累加到 force_work，合并成**一次** `allreduce(double, natom*3)`；空本地块
// （npt == 0）是合法退化。
//
// 内存（ADR-0019 / 0022）：force_work / force_result 由调用方预分配（natom*3）并跨调用复用；
// 热路径**零堆分配**；不物化 (npt, natom) 相位矩阵或 (npt, natom, 3) contributions 张量。
//
// 复数展开锁定为 Re[weight_G·(−iG_r)·e^{−iG·R_a}] = G_r·Im[weight_G·e^{−iG·R_a}]，
// weight_G = −Ω·conj(field_g[G])·form_factor[G]（有限差分硬门钉死，禁止符号/conj 错）。
//
// 错误处理（ADR-0027）：返回 `FormFactorForceStatus`，不抛异常；形状/数值非法是显式状态码。
// 校验在任何集合通信之前完成，且要求各 rank 入参一致（不一致是调用方的程序错误，会导致集合
// 通信失配）。

namespace adm {

//: form-factor 力内核返回码（与 EwaldStatus/StressStatus 同类，仅返回码，不是数据对象）。
enum class FormFactorForceStatus {
    OK = 0,
    //: span 长度不满足本头契约（field/form 长度 ≠ |G|、g_cart 非 3 倍数、force 缓冲 ≠ natom*3）。
    BAD_SHAPE = 1,
    //: 数值入参非法：volume 非正/非有限，或 positions/g_cart/field/form 含非有限值。
    BAD_VALUE = 2,
};

// 共用代数内核（两个语义 wrapper 的唯一实现）。
//
// 参数（全部 Hartree / Bohr / Bohr⁻¹ / Bohr³，RULES §5）：
//   atom_positions  原子位置 [natom*3] 行主序（笛卡尔 Bohr），**全部 rank 复制**。
//   g_cart          **本 rank 的 G 块** [3*npt] 行主序（Bohr⁻¹）。
//   field_g         本 rank 的 G 块 [npt] complex，`field(G)`。
//   form_factor     本 rank 的 G 块 [npt] complex，单原子变换 `f(G)`（实 f 取虚部 0）。
//   volume          晶胞体积 Ω（Bohr³），正有限。
//   force_work      调用方预分配 scratch [natom*3]（初值无关，函数内清零）；不得与 force_result
//                   别名（allreduce 的 send/recv）。
//   force_result    输出 [natom*3] 行主序 (natom, 3)，Hartree/Bohr。
FormFactorForceStatus calc_form_factor_force(const CommunicationDomain& cd,
                                             std::span<const double> atom_positions,
                                             std::span<const double> g_cart,
                                             std::span<const std::complex<double>> field_g,
                                             std::span<const std::complex<double>> form_factor,
                                             double volume, std::span<double> force_work,
                                             std::span<double> force_result);

// 局域赝势力 F_a^loc（Hartree/Bohr）：field = ρ_val(G)，f = ṽ_loc(G)。
// 逐原子位置、G 块、scratch 与输出语义同 calc_form_factor_force。
FormFactorForceStatus
calc_force_local(const CommunicationDomain& cd, std::span<const double> atom_positions,
                 std::span<const double> g_cart, std::span<const std::complex<double>> density_g,
                 std::span<const std::complex<double>> vloc_form_factor, double volume,
                 std::span<double> force_work, std::span<double> force_result);

// NLCC 芯力 F_a^NLCC（Hartree/Bohr）：field = v_xc(G)，f = f_c(G)。
// 赝势无 PP_NLCC 段时调用方跳过本项。其余同 calc_force_local。
FormFactorForceStatus
calc_force_nlcc(const CommunicationDomain& cd, std::span<const double> atom_positions,
                std::span<const double> g_cart, std::span<const std::complex<double>> vxc_g,
                std::span<const std::complex<double>> core_form_factor, double volume,
                std::span<double> force_work, std::span<double> force_result);

// ---------------------------------------------------------------------------------
// Kleinman-Bylander 非局域力 F_a^nl（镜像 Python `adm.scf.forces.calc_force_nonlocal`）
// ---------------------------------------------------------------------------------
//
// 投影子 `side_i^a(G+k) = β̃_i(G+k)·e^{−i(G+k)·R_a}` **只有相位依赖 R_a** ⇒
//
//     ∂side_i^a/∂R_a = −i(G+k)·side_i^a
//
// 即力**不需要任何球谐或贝塞尔导数**（那些只出现在应力；解析相位导数与量子化学代码的
// Us 力一致，见 docs/tasks/backlog/BL-investigate-ylm-derivative-report.md）。用投影系数
// `A_i = Σ_G conj(side_i^a)·ψ_nk` 与它的梯度 `u_i = ∂A_i/∂R_a`（三分量复向量）表示：
//
//     F_a^nl = −(1/Ω)Σ_k w_k Σ_n f_nk Σ_{lm} Σ_{ij} D_ij Re[conj(u_i)·A_j + conj(A_i)·u_j]
//     A_i = Σ_G conj(P[G,(a,i)])·ψ_nk(G)                  （= becp，hpsi_kb 的全 G 归约同款）
//     u_i = i·Σ_G (G+k)·conj(P[G,(a,i)])·ψ_nk(G)         （**G+k 不是 G**；i 因子不可漏）
//
// 二次型有**两项**（conj(u)A + conj(A)u），占据 f_nk 只出现**一次**（在二次型外面按带加权；
// 先乘进系数会变成 f_n²）。D_ij 只在本原子、同 (l, m) 通道内耦合（C 的 δ_ab 块，
// **绝不是** S(G)S*(G') 的秩 1 坍缩）。
//
// **输入是驻留侧全局 KB 序 P/C（25d-3a 取代闭合；25f-4 / ADR-0055 D2 起 C 逐物种块）**：
// P 由 pwproj 链（calc_pwproj + context_kb_from_pwproj 列序置换）产出、C 为 ntyp 个 per-species
// D_κ 小块（`kb_c` 全矩阵不再物化）。本核不再自行算 P/C（旧 C++ 分解核已删除）；P 的列就是
// side，与 KB 算符（hpsi_kb）**同一约定**（逐列可对照）。
//
// 多物种：`kb_p(ik)` 是 (ng_k, rank_total) 行主序、**物种块是列块子集**（物种 κ 块为
// [offset_κ, offset_κ+1)）；耦合以 `species_column_offsets`（长 nspecies+1 的前缀和；偏移由
// 共享 `kb_column_rank` 计数推出）切出逐物种块 `kb_c_blocks[κ]`（rank_κ×rank_κ，跨物种块外
// 恒 0 不物化）。本核按偏移 **内部按物种循环**取列块与原子子集（species_index 为空 = 单袋
// 覆盖全部原子）。
//
// **同一 l 的多个投影子完全支持**（H / C / ONCV 赝势的 PP_BETA 就是 `l = (0,0,1[,…])`）：
// 列数与 C 的阶走共享的 `kb_column_rank`（`rank = natom·Σ_l channel_projectors_l·(2l+1)`，
// 真实 H 每原子 5 列），物种块内列序 = (l, m, 原子子集升序, 投影子)。同通道的 `D_ij` 块因此
// 自然进力（`C` 的 δ_ab 块大小 = `channel_projectors_l`）。
//
// 运行结构（逐 k 串行，**k 并行编排属驱动层**）：逐带算 A/u 的**本地部分和**（G 按 T003 分布
// 在各 rank）→ **两次 allreduce**（A 为 rank_total·nband 个复数、u 为 rank_total·nband·3）
// → 用**全局** A/u 做 C 二次型（物种循环、per atom）→ force[a] −= w_k·quad/Ω。A/u 归约后每个
// rank 都得到全局量 ⇒ **力不再需要第二次归约**（也不可能出现 P 倍放大）。
//
// 内存（ADR-0019 / 0022）：P (ng,rank_total)、A (rank_total,nband)、u (rank_total,nband,3) 由
// 调用方预分配并通过驻留槽提供，热路径**零堆分配**；代价 O(ng·rank_total + rank_total·nband)，
// **禁 ng×ng**，也禁物化 (ng,natom) 相位矩阵。
//
// 单位（RULES §5）：头文件同款 Hartree/Bohr；kb_c_blocks 为 Hartree（D_ij 块，I/O 边界已 Ry/2），
// wfc_bands 为每 k 球内**占据带**系数 (nband, ng) 行主序，occupations 含自旋简并、可分数，
// g_shifted 每 k 为 (ng,3) 的 G+k（Bohr⁻¹），kweights Σ = 1。
//
// 错误处理（ADR-0027）：返回 `NonlocalForceStatus`，不抛异常。**全部校验在任何集合通信之前**
// 完成（per-k 列表长度、wfc/occupations/g_shifted/kb_p 自洽、species_index/偏移前缀与列秩一致、
// kb_c_blocks 块形状、scratch 最小长度、数值有限性）；各 rank 入参必须一致
// （不一致是调用方的程序错误，会导致集合通信失配）。

//: KB 非局域力内核返回码（与 FormFactorForceStatus 同类：返回码，不是数据对象）。
enum class NonlocalForceStatus {
    OK = 0,
    //: span 长度不满足本头契约：force_result 非 3 倍数、per-k 列表长度不一致、
    //: wfc_bands ≠ (nband, ng)、kb_p ≠ (ng, rank_total)、kb_c_blocks 块数/块长与偏移不符、
    //: species_index/偏移与列秩不一致、或 scratch 小于逻辑长度。
    BAD_SHAPE = 1,
    //: 数值入参非法：volume 非正/非有限，或任一输入含非有限值。
    BAD_VALUE = 2,
};

// 参数（全部行主序；**逐 k 列表用 span-of-spans**，顺序与 kweights 一致）：
//   cd                      归约域（A/u 的两次全局求和走它；size() == 1 时退化为平凡拷贝）。
//   angular_momenta_by_species  逐物种投影子角动量 (nproj_κ,)（列走查通道分组用）。
//   species_index           (natom,) 逐原子物种标签；空 = 单袋（nspecies 须为 1，覆盖全部原子）。
//   species_column_offsets  (nspecies+1,) 物种列块前缀和；须等于逐物种 kb_column_rank 计数之和。
//   volume                  Ω（Bohr³，> 0）。
//   kb_p                    长度 nk：每项 (ng_k, rank_total) 全局 KB 序投影子（驻留 kb_p(ik)）。
//   kb_c_blocks             逐物种 KB 耦合块（长度 nspecies；块 κ 为 row-major (rank_κ, rank_κ)
//                           D_κ，rank_κ = offsets[κ+1]−offsets[κ]；跨物种块外恒 0 不物化）。
//   wfc_bands               长度 nk：每项 (nband_k, ng_k) 本 rank G 球内的占据带系数（行带列 PW）。
//   occupations             长度 nk：每项 (nband_k,) 占据数 f_nk（含自旋简并，可分数）。
//   g_shifted               长度 nk：每项 (ng_k, 3) 本 rank G 球的 **G+k**（Bohr⁻¹）。
//   kweights                (nk,) k 点权重（Σ_k w_k = 1，不校验——调用方口径）。
//   projection_local        scratch (≥ rank_total·nband_max)：A 本地部分和（send）。
//
//   projection              输出 scratch：全局 A = P†ψ（供测试对照 becp）。
//
//   gradient_local          scratch (≥ 3·rank_total·nband_max)：u 本地部分和。
//
//   gradient                输出 scratch：全局 u（布局 (rank, nband, 3)）。
//
//   force_result            输出 (natom, 3) Hartree/Bohr，**覆盖写**。
NonlocalForceStatus calc_force_nonlocal(
    const CommunicationDomain& cd, std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::int32_t> species_index,
    std::span<const std::size_t> species_column_offsets, double volume,
    std::span<const std::span<const std::complex<double>>> kb_p,
    std::span<const std::span<const double>> kb_c_blocks,
    std::span<const std::span<const std::complex<double>>> wfc_bands,
    std::span<const std::span<const double>> occupations,
    std::span<const std::span<const double>> g_shifted, std::span<const double> kweights,
    std::span<std::complex<double>> projection_local, std::span<std::complex<double>> projection,
    std::span<std::complex<double>> gradient_local, std::span<std::complex<double>> gradient,
    std::span<double> force_result);

// ---------------------------------------------------------------------------------
// 盒（小盒）KB 非局域力核 b（ADR-0077 D3-b，C20；Γ-only 阶段 A）
// ---------------------------------------------------------------------------------
// 与 calc_force_nonlocal 同一二次型（accumulate_nonlocal_force 原样消费），但 A/u 由盒求积
// 给出（盒值借 B5a-sph 球格点 + S2 β·Y / ∇β·Y 表，Python `_forces_box` 经既有 W1 求积后按
// `kb_flat_index` 装配为**全局** A/u）：
//   A_i = ∫ βY ψ ≈ Σ_p w_p βY(p) ψ(p)          （= projection，source-major (rank, nband)）
//   u_i = −∫ ∇(βY) ψ ≈ −Σ_p w_p ∇(βY)(p) ψ(p)  （= gradient，source-major (rank, nband, 3)）
// 盒求积是全盒 collective（W1 integrate_boxes 已含 A/u 的 allreduce，与 calc_force_nonlocal
// 的两次 A/u 归约同一模式）⇒ 本核消费全局 A/u、不再二次归约（否则 nrank 倍放大）。cd 保留
// 供调用/未来本地分片对齐；Γ-only（k=0，G+k=G）语义由调用方阶段 A 守卫保证。
// 参数：
//   angular_momenta_by_species / species_index / species_column_offsets / volume /
//   kb_c_blocks 同 calc_force_nonlocal；
//   occupations  (nband,) 占据 f_nk（含自旋简并，可分数）；
//   kweight      Γ 点权重 w_0（Σ_k w_k = 1）；
//   projection   全局 A (rank_total, nband) 行主序（source*nband + band）；
//   gradient     全局 u (rank_total, nband, 3)（(source*nband + band)*3 + component）；
//   force_result 输出 (natom, 3) Hartree/Bohr，覆盖写（函数内清零）。
NonlocalForceStatus calc_force_nonlocal_box(
    const CommunicationDomain& cd,
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::int32_t> species_index,
    std::span<const std::size_t> species_column_offsets, double volume,
    std::span<const std::span<const double>> kb_c_blocks, std::span<const double> occupations,
    double kweight, std::span<const std::complex<double>> projection,
    std::span<const std::complex<double>> gradient, std::span<double> force_result);

// ---------------------------------------------------------------------------------
// 总 Hellmann-Feynman 力装配（镜像 Python `adm.scf.forces.calc_forces`）
// ---------------------------------------------------------------------------------
// F_a = F_a^loc + F_a^nl + F_a^Ewald + F_a^NLCC（Hartree/Bohr），固定求和序
// local → KB（逐物种）→ Ewald（全原子一次）→ NLCC（逐物种）；内部两次正向 FFT
// （rho_val→density_g、vxc→vxc_g）。plans 与全部 scratch 由调用方持有、地址绑定并跨调用复用，
// 本函数只做编排。
//
// 归一化（逐分项独立）：span-of-spans 的 outer 长度 ∈ {0,1,nspecies}；长度 >1 的项按
// species_index 分组，长度 ≤1 ⇒ 该分项是一个覆盖全部原子的袋（不是 species 0），不读标签；
// species_index 仅 nspecies>1 时必需并校验值域，给出时长度须为 natom。
//
// KB 非局域项消费**全局驻留 P + 逐物种耦合块**（裁决①，25d-3a；25f-4 ADR-0055 D2 块化）：
// 逐 k kb_p(ik)（(ng_w(ik), kb_rank)）+ kb_c_blocks（逐物种 D_κ 小块）+ species_column_offsets
// （长 nspecies+1，由 kb_column_rank 推出的逐物种列块前缀和），不再消费逐物种 beta/dij/径向
// 网格；内核内按物种循环。调用方须先在驻留槽填好 kb_p/耦合块（沿既有 context 调用序）。
//
// G 序：density_g/vxc_g 按 fft_grid_to_g 的 g_index_fft 行序，map 须携带 signed centered 三元组
// （完整 FFT mesh，非球截断）；分项一律取 `.first(map.ng_per_k[0])` 的 active 行，非 ngmax。
// Ewald 与 KB 各消费自己的 G 集。
//
// NLCC presence（replicated 全局属性）：nlcc_presence_by_species 与 core outer 同长，非零 = 有芯；
// 有芯 species 的 core 长度须等于本 rank active 行数 ng0（零行 rank 即 0），无芯须为空；有芯而
// vxc_slab 空 → MISSING_VXC；整袋无芯 ⇒ 跳过 NLCC 与 vxc FFT。判据只取 presence，零本地行 rank
// 同样按同序进入集合通信。
//
// 返回 ForcesStatus，不抛异常；入参校验先于任何集合通信，全局元数据（组数、标签、presence 等）
// 各 rank 须一致，本地场按 partition 分布。禁 ng×ng、
// (ng,natom) 相位表、(ng,nmesh) Bessel 表。

//: 总力装配返回码（聚合四个内核的返回码；不抛异常）。
enum class ForcesStatus {
    OK = 0,
    //: span 长度/容量不满足本头契约（含 per-k、逐物种、FFT slab、Ewald/KB scratch 容量）。
    BAD_SHAPE = 1,
    //: 本函数已校验的数值入参非法（如 volume 非正/非有限、已校验场的非有限值），不覆盖全部输入。
    BAD_VALUE = 2,
    //: 逐物种 list（outer 长度 > 1）但 `species_index` 为空 —— 无法把原子分到物种。
    MISSING_SPECIES_INDEX = 3,
    //: replicated `nlcc_presence_by_species` 标记有芯但 `vxc_slab` 为空 —— 否则丢分项。
    MISSING_VXC = 4,
    //: 某个子内核返回非 OK（汇总分项失败，不返回伪零成功）。
    KERNEL_FAILED = 5,
};

// 参数（行主序；Hartree/Bohr/Bohr⁻¹/Bohr³）：
// FFT/几何：cd, part, map, ngrid_x/y/z, stick_columns 见 fft_kernel.h（map 须单带单 k、signed
//   triples）；reciprocal_lattice T002 倒格基矢 3x3（Bohr⁻¹）；cell 实空间晶格 3x3（Bohr）；
//   atom_positions (natom,3)（Bohr）；species_index (natom,)，单袋形态可空；volume Ω（Bohr³，>0）；
//   rho_value_slab 本 rank 价密度 slab（Bohr⁻³，part.nplane_local·nx·ny）；vxc_slab 同长约，
//   空 = 仅全部 species 无芯时可空。
// 逐物种（span-of-spans；outer 长度 1 = 单袋覆盖全原子）：vloc/core_form_factor 每物种每 active
//   G 行；angular_momenta (nproj,)（KB 列走查通道分组）；nlcc_presence 见上；
//   species_column_offsets (nspecies+1,) 物种 KB 列块前缀和（须等于逐物种 kb_column_rank 之和）。
// KB 全局驻留输入：kb_p_by_k 长 nk，每项 (ng_k, kb_rank) 行主序全局 KB 序投影子；kb_c_blocks
//   逐物种耦合块（长度 nspecies；块 κ 为 (rank_κ, rank_κ) 行主序；跨物种块外恒 0 不物化）。
// Ewald（全原子一次）：cutoff_rho_hartree、alpha（语义同 calc_force_ewald，!(alpha>0) ⇒ 自动
//   搜索）、charges[natom]。
// 逐 k（KB，装配层只透传布局）：wfc_bands (nband_k,ng_k)、occupations (nband_k,)、g_shifted
//   (ng_k,3)、kweights。
// scratch（调用方预分配、跨调用复用；各分项容量见对应 kernel 头）：field_g ≥ nk·ngmax，正向 FFT
//   输出，顺序复用于 density 与 vxc；g_cart ≥ 3·nk·ngmax，g_squared/kinetic ≥ nk·ngmax（T003
//   行序）；grid_scratch = part.nplane_local·nx·ny（等于 slab 长度）；force_work/component/
//   masked_positions 各 natom·3；ewald_* 与 kb_projection_local/projection/gradient_local/gradient
//   见 calc_force_ewald / calc_force_nonlocal。
// 输出：force_result (natom,3)（Hartree/Bohr），覆盖写（函数内清零），不得别名 force_work /
//   component。
ForcesStatus
calc_forces(const CommunicationDomain& cd, const FftGridRankPartition& part,
            const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
            std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
            std::span<const double, 9> reciprocal_lattice, std::span<const double> cell,
            std::span<const double> atom_positions, std::span<const std::int32_t> species_index,
            double volume, std::span<const double> rho_value_slab, std::span<const double> vxc_slab,
            std::span<const std::span<const std::complex<double>>> vloc_form_factor_species,
            std::span<const std::span<const std::complex<double>>> core_form_factor_species,
            std::span<const std::uint8_t> nlcc_presence_by_species,
            std::span<const std::span<const int>> angular_momenta_by_species,
            std::span<const std::size_t> species_column_offsets,
            std::span<const std::span<const std::complex<double>>> kb_p_by_k,
            std::span<const std::span<const double>> kb_c_blocks, double cutoff_rho_hartree,
            double alpha, std::span<const double> charges,
            std::span<const std::span<const std::complex<double>>> wfc_bands_by_k,
            std::span<const std::span<const double>> occupations_by_k,
            std::span<const std::span<const double>> g_shifted_by_k,
            std::span<const double> kweights, std::span<std::complex<double>> grid_scratch,
            std::span<std::complex<double>> field_g, std::span<double> g_cart,
            std::span<double> g_squared, std::span<double> kinetic,
            Buffer<std::complex<double>>& slab_work, Buffer<std::complex<double>>& stick_work,
            Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
            const Buffer<fftw_plan>& plans, std::span<double> force_work,
            std::span<double> component, std::span<double> masked_positions,
            std::span<double> ewald_g_cart, std::span<double> ewald_g_squared,
            std::span<std::complex<double>> ewald_charge_structure_factor,
            std::span<std::complex<double>> kb_projection_local,
            std::span<std::complex<double>> kb_projection,
            std::span<std::complex<double>> kb_gradient_local,
            std::span<std::complex<double>> kb_gradient, std::span<double> force_result);

// ---------------------------------------------------------------------------------
// 盒（小盒）力装配（ADR-0077 D2/D5；C20）：局域 HF / NLCC / KB 盒项 + Ewald 全局项
// ---------------------------------------------------------------------------------
// 与 calc_forces 同一求和序 local → KB → Ewald → NLCC，复用既有四核（calc_force_local /
// calc_force_nonlocal_box / calc_force_ewald / calc_force_nlcc）**零改代数**；差别只在
// ① 局域/NLCC 的 G 空间场由盒 gather 提供（rho_box_g / vxc_box_g，density G 行序），
// ② KB 消费盒求积装配的全局 A/u（kb_projection / kb_gradient，source-major）。
// Ewald 消费与 calc_forces 相同输入/scratch ⇒ 其分量逐位不变（与 canonical 同一调用）。
// 无 FFT、无 Pulay（PW 基与原子位置无关）；Γ-only（occupations/kweight 单点，由调用方守卫）。
// 校验先于任何集合通信；返回 ForcesStatus（BAD_SHAPE/BAD_VALUE/MISSING_VXC/KERNEL_FAILED）。
// g_cart_density 为 density G 行序的 active G 矢量 (3·ng,)；rho_box_g 长 ng；vxc_box_g 空或 ng
// （有芯而空 ⇒ MISSING_VXC）。occupations (nband,)、kweight Γ 权重。
ForcesStatus
calc_forces_box(const CommunicationDomain& cd, std::span<const double> cell,
                std::span<const double> atom_positions,
                std::span<const std::int32_t> species_index, double volume,
                std::span<const double> charges, std::span<const double> g_cart_density,
                std::span<const std::complex<double>> rho_box_g,
                std::span<const std::complex<double>> vxc_box_g,
                std::span<const std::span<const std::complex<double>>> vloc_form_factor_species,
                std::span<const std::span<const std::complex<double>>> core_form_factor_species,
                std::span<const std::uint8_t> nlcc_presence_by_species,
                std::span<const std::span<const int>> angular_momenta_by_species,
                std::span<const std::size_t> species_column_offsets,
                std::span<const std::span<const double>> kb_c_blocks,
                std::span<const double> occupations, double kweight,
                std::span<const std::complex<double>> kb_projection,
                std::span<const std::complex<double>> kb_gradient, double cutoff_rho_hartree,
                double alpha, std::span<double> force_work, std::span<double> component,
                std::span<double> masked_positions, std::span<double> ewald_g_cart,
                std::span<double> ewald_g_squared,
                std::span<std::complex<double>> ewald_charge_structure_factor,
                std::span<double> force_result);

} // namespace adm
