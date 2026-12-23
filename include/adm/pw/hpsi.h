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

// ADR-0013 分层的 pw 层：**矩阵自由 hpsi（Hψ 作用）**，镜像 Python `adm.scf.hamiltonian`
// （wave-4/01 已验收；ADR-0017：先 Python 验证再下沉）。ADR-0023：PW 生产永不物化 ng×ng，
// H 只以"作用在波函数上"的形式存在；稠密 ng×ng 只作小 ng 测试的 golden。
//
//   H = diag(kinetic) + V(r)·（实空间乘） + (1/Ω)·P·C·P†
//   Hψ = 动能项 + 局域势项 + KB 非局域项（**三项 accumulate 进同一 result**）
//
// 单位（RULES §5 原子单位）：coefficients 无量纲、kinetic = |G+k|²/2 **Hartree**（ħ²/2m=1）、
// potential_grid = Hartree、kb_coupling = Hartree、volume = Bohr³（1/Ω 只在 KB 项乘**一次**）、
// result = Hartree。**本层的 1/2 不在内核里**：kinetic 由调用方按 |G+k|²/2 给出（与 Python
// `basis["kinetic"]` 同位；|G|²→kinetic 的 1/2 归 wave-3/04 的 calc_g_squared_kinetic）。
//
// 单一规范索引序（ADR-0013，与 T003/rho 同一套）：系数与输出都是 **(nband, ngmax) 行主序**
// [ib*ngmax + ig]，行内 = 本 rank 球内系数序（T003 g_index_fft 序）；实空间量是 z-slab、
// [iz][iy][ix] x 最快、本 rank 长 npt_loc = nplane_local·nx·ny。
//
// u_k gauge（**本头无 k 参数的原因**）：系数是布洛赫函数周期部分 u_k = Σ_G c_G e^{iG·r} 的系数，
// ⟨G_i+k|V|G_j+k⟩ = V(G_i−G_j) 只依赖差矢 ⇒ 局域势作用在 u_k 上就是周期势作用，**k 相位在势项里
// 消去**（与 Python hpsi_potential 同一论证）。k 的全部影响只在 kinetic（|G+k|²/2）与 KB 的
// g_shifted（由调用方的映射/投影子携带，见 wave-3/09）。
//
// 内存生命周期（ADR-0019 第一原则）：FFT plan 与 slab/stick/transpose scratch 由调用方**预分配
// 并跨带、跨调用复用**（与本层消费的 wave-3/02 3-pass FFT 同一份，**plan 绑定它们的地址**，故
// 必须是 make_fft_plans 用过的那几个缓冲）；KB 的两个 rank 长小 scratch 同样由调用方给。
// 热路径零大数组分配、**禁 ng×ng**：动能逐 G 对角、局域势走网格（npt 级）、KB 两次 GEMV
// O(ngmax·rank)，全程没有任何 ng×ng 中间阵。
//
// 并行（ADR-0027 禁则 6：先单进程语义清晰、并行后接）：**G 按 T003 分布在各 rank**（本 rank 只持
// 自己那几个球内行 / 棒），三维度各自不同：
//   - 动能：**无通信**（逐 G 对角，各 rank 只用自己的行）。
//   - 局域势：通信全在 wave-3/02 FFT 的 slab↔stick 分布里（每带一次 alltoallv）。
//   - KB：becp = P†ψ 是**全 G 求和**，本地行只给出部分和 ⇒ 每带一次 kb_rank 长的求和全归约
//     （P 是 per-k 全球量，各 rank 只碰自己的行；C·becp 与 P·x 之后都不再通信）。
// 故本头的函数**逐带是集合语义**：nband 各 rank 必须一致，零本地系数的 rank 也照常逐带进入
// （与 calc_rho_from_wfc 同一约定；nband == 0 时各 rank 同时不进入 = 安全）。

namespace adm {

// 动能项：result += coefficients ⊙ kinetic（G 表象对角，逐 G 相乘，**无 FFT、无通信**）。
//
// 参数（行主序，T003 布局）：
//   coefficients  本 rank 球内系数 (nband·ng,)，行内与 kinetic 同序
//   kinetic       对应动能对角 |G+k|²/2 [ng]（Hartree，含 k 偏移；调用方给）
//   nband         能带数（各 rank 一致）
//   result         输入输出 (nband·ng,)：**累加**，调用方负责初值（hpsi 会先清零）
//
// ng == 0（本 rank 无球内系数）时 coefficients/result 必须为空，什么也不做。
void hpsi_kinetic(std::span<const std::complex<double>> coefficients,
                  std::span<const double> kinetic, std::size_t nband,
                  std::span<std::complex<double>> result);

// 局域势项：result += FFT⁻¹[ FFT[u_k] · V(r) ]（**u_k gauge，无 k 相位**）。
//
// 逐带：球内系数 scatter 到 FFT 网格（**球外整列置 0**，由 02 的 fft_g_to_grid 保证）→ 逆变换得
// u_k(r) = Σ_G c_G e^{iG·r} → 逐格点乘 V(r) → 正变换回 G → gather 球内 → 累加进 result。
// 归一化逐字沿用 02（逆 npt·ifftn、正 fftn/npt），两次相消，故乘一次 V(r) 即得 ⟨G|V|G'⟩ 作用；
// 抗混叠靠 padded 网格（|G_i−G_j| ≤ 2G_max 不折叠），与 Python 同一口径。
//
// **势为什么收实空间 V(r)（接口先行裁决，ADR-0020 阶段 2）**：局域势在 G 空间的矩阵元是
// V(G_i−G_j)，差矢可达 2G_max，故势必须覆盖**以 Γ 为心、半径 2G_max 的球**（= 4·ecut 密度球），
// 它与波函数球（球心 −k）**不是同一个球**。三种走法里：
//   ① 势塞进波函数球（唯一 02 能直接变换的球）→ k≠0 时截断随 k 变 ⇒ 算符随 k 变，物理错；
//   ② 为势另建一套 stick/partition/plan → 02 内核会被要求服务"棒集 ≠ 变换球"的配置
//      （is_fft_kernel_valid 只允许 nk==0 当 ng_local==0），且重复一份 plan/scratch；
//   ③ 收实空间 V(r) —— 本卡取此：V(r) 天然 k 无关（周期函数），G→R 属**势装配**（C++ SCF
//      驱动 wave-3/13 的"光滑网格"），本内核只做乘积。
// 归一化口径：potential_grid 就是 V(r) 本身 = Σ_G V(G)·e^{iG·r}（即 fft_g_to_grid 的输出口径，
// **不再除/乘 npt**）；三势（vloc/vh/vxc）的 G 空间求和是 FFT 线性等价的调用方一行 elementwise，
// 故本内核只收**一份**合并后的 V(r)（ML 注入粒度仍在调用方的三份 buffer 上）。
//
// 参数（cd/part/map/ngrid/stick_columns 与 fft_g_to_grid 同义同序）：
//   cd             池内通讯域（T004；size()/rank() 必须等于 T005 的 nrank/irank）
//   part           跨 rank 划分数学（T005）
//   map            T003 映射：本 rank 波函数球（scatter/gather 用；nk 必须为 0 或 1，同 02）
//   ngrid_x/y/z    FFT 网格维度
//   stick_columns  球内 stick 的 (ix,iy) 表（ns_total·STICK_COLUMN_STRIDE，升序排棒）
//   coefficients   本 rank 球内系数 (nband·ng,)
//   nband          能带数（各 rank 一致；逐带集合语义）
//   potential_grid 本 rank 的 V(r) slab (npt_loc,) complex（Hartree，复数是保守表示：NCPP 的
//                  vloc/vh/vxc 为实，虚部只含舍入；收复数免掉一次未审计的"势必为实"假设）
//   result         输入输出 (nband·ng,)：**累加**
//   band_potential 单带的 G 空间势项结果 scratch (≥ ng,)：为什么需要它——wave-3/02 的
//                  fft_grid_to_g 是**覆盖写**（数学上是 gather，不是累加），故势项不能直接写进
//                  result；逐带 gather 到这里再累加进 result。逐带复用，长度只需 ng（各 rank
//                  自备）。
//   slab_work/stick_work/send_buf/recv_buf/plans  FFT 工作缓冲与 plan（**须是 make_fft_plans 用的
//                  那一组**；u_k(r) 直接复用 slab_work，与 calc_rho_from_wfc 同一做法）
//   taken_scratch/locals_scratch/count_scratch  布局校验工作区（caller-owned、setup 定尺复用；
//                  契约同 fft_kernel.h，ADR-0079 D3：逐带热路径零校验分配）
//
// 逐带集合语义：每带两次变换（各一次 alltoallv），**所有 rank 逐带一起进**（零本地系数的 rank
// 也进）。nband == 0 时各 rank 同时不进入 = 安全。P == 1 走 FFT 的 memcpy 平凡分支。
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
                    std::span<std::size_t> locals_scratch, std::span<std::size_t> count_scratch);

// KB 非局域项（消费 wave-3/09 的矩阵自由分解 P/C；25f-4 / ADR-0055 D2 起 C 以**逐物种小块**
// 给出）：result += (1/Ω)·P·(C·(P†ψ))。
//
// 逐带两次 GEMV + 一次 rank×rank 收缩 + **一次 rank 长求和全归约**，**永不出现 ng×ng**：
//   becp[s] = Σ_{全 G} conj(P[ig,s])·ψ[ig]        （P†ψ，(rank,)；G 分在各 rank，故要全归约）
//   x[t]    = Σ_s C[t,s]·becp[s]                 （C·becp，(rank,)）
//   result[ig] += (1/Ω)·Σ_t P[ig,t]·x[t]            （P·x/Ω，只写本 rank 球内的行）
// 顺序不可换：P 与 P† 夹住 C 才是 V_NL = Σ_ij D_ij|β_i⟩⟨β_j| 的可分离形式；写成 C·(P†P)·ψ 或
// P·C·P† 的其他结合次序都会把 rank×rank 的耦合错配到不同投影子上。**1/Ω 只在这里乘一次**
// （P/C 本身不含，见 wave-3/09）。**归约是唯一的通信**：P/C 是 per-k 全球量，becp 必须跨 rank
// 求和（只累加本地行 = 漏掉其它 rank 的 G，物理错），C·becp 与 P·x 因此不再通信。
//
// **注入缝（ADR-0058 D1 Layer 4a，wave-18/C1；ADR-0060 D9 去布尔路由）**：行为由
// `becp_input` 的**数据存在性单维导出**（无布尔旗标）：
//   · `becp_input` 为空 ⇒ 内部计算 becp = P†ψ + 全 G 归约（默认路径，逐位不变）；
//   · `becp_input` 非空 ⇒ 跳过内部 becp 计算，直接把调用方给的全局 becp（列序同
//     kb_projectors）逐带拷进 kb_overlap；C·becp 与 P·x/Ω 两步一字不改。
// 非法组合显式拒绝：非空但长度 != nband·kb_rank（含 kb_rank == 0 时的非空输入）抛
// `std::invalid_argument`（运行时校验，release 构建也生效）。kb_overlap 的输出语义（全归约后
// becp）与默认路径一致，故 stress/forces 链照旧可读它。
// **rank 一致性（集合语义）**：所有 rank 必须以相同的 becp_input 空/非空状态进入本函数；否则
// 一半 allreduce 一半跳过会死锁。server/RPC 路径由 service_loop 把同一帧逐字节广播到全 rank
// 后同 decode/dispatch，构造性保证一致；直接 C++ 调用由本内核在进入逐带循环前做一次 rank 长
// 一致性 allreduce 显式校验（混合状态抛 `std::runtime_error`，全 rank 一致拒绝）。
//
// **C = 逐物种块对角（25f-4）**：真实数据只有 ntyp 个 per-species 耦合块 D_κ（rank_κ×rank_κ），
// 跨物种块外全零是 blockdiag 的数学事实、**不物化**。`C·becp` 按块做小 GEMV（块 κ 用
// becp[offset_κ, offset_κ+rank_κ)），再在**完整 target 序**上做一次 P·x（与原全矩阵走法同序，
// 末 ulp 逐位一致）。**热路径禁物化全 C 矩阵**。
//
// 参数（全部行主序）：
//   cd             池内通讯域（becp 的全归约走它；size() == 1 时退化为平凡拷贝）
//   coefficients   本 rank 球内系数 (nband·ng,)
//   nband          能带数（各 rank 一致）
//   kb_projectors  P (ng·rank,)：第 ig 行的 rank 个复数连续（= 09 的 projectors 按本地球序）
//   kb_rank        投影子秩（rank，Si 金刚石 2 原子 s+p → 8；0 表示无 KB ⇒ 本函数是 no-op）
//   kb_coupling_blocks  逐物种耦合块：块 κ 为 row-major 的 (rank_κ, rank_κ) D_κ（Hartree）；
//                  跨物种块外恒 0 不物化（kb_rank == 0 时可为空）
//   kb_coupling_offsets 块列偏移（长 nblocks+1，[0]=0、首尾相接、back()==kb_rank；kb_rank==0
//                  时可为空）
//   volume         晶胞体积 Ω（Bohr³，>0）
//   result         输入输出 (nband·ng,)：**累加**
//   kb_overlap     scratch (rank,)：becp（全归约后的 ⟨β|ψ⟩），逐带复用
//   kb_projected   scratch (rank,)：本 rank 的 becp 部分先累在这里作归约的 send 缓冲（免第三块
//                  scratch，ADR-0019），归约后同一块被覆盖为 C·becp，逐带复用
//   becp_input     注入缝（ADR-0058 D1 Layer 4a）：已算好的全局 becp (nband·rank,) 行主序
//                  （列序 = kb_projectors 列序，即 AtomicRadialFlattenedMapping 的 KB 规范序）。
//                  **空 span（默认）= 内部计算 P†ψ + allreduce（原流程逐位不变）**；**非空 =
//                  注入**（跳过内部计算，逐带拷进 kb_overlap 供 C·becp 消费）。非空但尺寸不符
//                  显式抛 `std::invalid_argument`。**只读**，不改 kb_overlap 语义
void hpsi_kb(const CommunicationDomain& cd, std::span<const std::complex<double>> coefficients,
             std::size_t nband, std::span<const std::complex<double>> kb_projectors,
             std::size_t kb_rank, std::span<const std::span<const double>> kb_coupling_blocks,
             std::span<const std::size_t> kb_coupling_offsets, double volume,
             std::span<std::complex<double>> result, std::span<std::complex<double>> kb_overlap,
             std::span<std::complex<double>> kb_projected,
             std::span<const std::complex<double>> becp_input = {});

// 哈密顿量作用 Hψ（**运行时算符和的薄 sum 驱动**，ADR-0027 禁则 4：本函数只编排不加算法）。
//
// result ← 0；result += 动能；result += 局域势；result += KB。三项的算法各在自己那一个 helper 里，
// 本函数不碰 G/网格的任何逐元素运算——故加一项算符=加一行，不改这里的逻辑。
// 表达式模板（延迟表达式对象）被否：数值内核要能被单独测试、单独取用，ET 会把三个算符的
// 语义耦合进一个模板迷宫（ADR-0019 戒过早抽象）。
//
// **输出语义：result 被整体覆盖（overwrite）**，不是"调用方先清零再累加"——三项内部的 accumulate
// 是为了省临时大数组，对外则是确定的 Hψ 值，调用方无需记得清零（ADR-0019 生命周期自明）。
// 需要自己组合分项（如只算动能+KB）时直接调上面三个 helper 并自行清零。
//
// 参数：nband/coefficients/kinetic/potential_grid/kb_*/volume/result 语义见三个 helper；
// 其余（cd/part/map/ngrid/stick_columns/FFT scratch/plans/校验 scratch/band_potential）同
// hpsi_potential。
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
          std::span<std::complex<double>> kb_overlap, std::span<std::complex<double>> kb_projected);

} // namespace adm
