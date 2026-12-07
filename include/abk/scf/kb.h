#pragma once

#include <complex>
#include <cstddef>
#include <span>

// ADR-0013 分层的 scf 层：Kleinman-Bylander 非局域赝势算符的**矩阵自由分解**
// `H_KB = (1/Ω)·P·C·P†`。对应 Python `abk.scf.hamiltonian_gpu.calc_kb_factorization`
// （ADR-0017：先 Python 验证再下沉；ADR-0022 决策 1/6：吸收 jinzx10 的"三明治"结构，但按本仓库
// 的 PW 用例重写，不吸收其 NAO 组装接口）。
//
// 为什么矩阵自由（ADR-0022 决策 4，内存裁决）：稠密 `H_KB` 是 `ng × ng`，Si 体系 ng ~ 1e4 时
// 单精度都装不下，且它每次作用在波函数上只做一次 GEMV。改为预分解「投影子 P (ng, rank) +
// 耦合 C (rank, rank)」后，本层内存是 `O(ng·rank + rank²)`（rank 只随原子数线性长，Si 的
// rank = natom·Σ_l channel_projectors_l·(2l+1) = 8），作用代价是两次 GEMV（`P†ψ` 与 `P·x`，
// 属 hpsi，wave-3/11）。
// **本内核绝不构造 ng × ng**：那是测试侧 golden 展开的对照物，不是内核输出。
//
// 物理（与 Python 逐字一致，见 docs/design/upf-parser.md §10.2）：
//
//   V_NL = Σ_{ij} D_ij Σ_m |β_i Y_{l_i m}⟩ ⟨β_j Y_{l_j m}|
//   β̃_i(q) = 4π (−i)^l Y_lm(q̂) ∫ r²·β_i(r)·j_l(qr) dr
//
// 单物种假设：所有原子共用一套 β/D（多物种见 backlog BL-multispecies-kb，本卡不做）。
//
// 单位（RULES §5 原子单位）：g_shifted = Bohr⁻¹，atom_positions = Bohr，grid_radius = Bohr，
// projector_coupling = Hartree，故 projectors 无量纲×Hartree⁰（β̃ 的量纲由 β 决定）、
// channel_coupling = Hartree。**1/Ω 不在本卡**：它在 hpsi 作用时乘一次（与 Python 一致，
// 故本函数没有 volume 参数）。
//
// 内存生命周期（ADR-0019）：所有 scratch 与输出都由**调用方预分配并跨调用复用**，内核不做任何
// 堆分配；β̃ 径向变换复用 wave-3/07 的逐 q `O(1)` 离散求和（禁物化 (ng, nmesh) 稠密 j_l 表）。
//
// 并行（ADR-0022 决策 3）：**无 comm 参数**——投影子是 per-k 的全球量（G+k 球由调用方给），
// 各 rank 独立建自己 k 球的 P/C；跨 rank 的 k 点并行属驱动层（wave-3/13），编译期即保证无通信。

namespace abk {

// 实球谐 `Y_lm(r̂)`（实值、正交归一，`∫Y²dΩ = 1`），**只覆盖 l = 0, 1**（与 Python
// `abk.scf.kb._real_spherical_harmonic` 同一份语义；C++ 侧也只有这一份实现，不复制公式）。
//
//   l = 0, m = 0  → 1/√(4π)（各向同性常数）
//   l = 1, m ∈ {−1, 0, 1} → √(3/(4π))·unit_vectors[:, comp]，
//                            comp 映射 {−1 → 1 (y), 0 → 2 (z), 1 → 0 (x)}
//
// **comp 映射是约定，不是推导**：l=1 的实球谐基可以取 (x,y,z) 的任意排列与符号；本仓库与
// Python 统一取 (m=−1, 0, 1) = (y, z, x)，因为 KB 算符对 m 求和（Σ_m |Y_lm⟩⟨Y_lm| 在立方对称下
// 与具体基选取无关），但**跨实现的逐列对照要求两边完全一致**。
//
// 参数：
//   angular_momentum  l（仅 0 / 1；l ≥ 2 未实现，debug 断言失败并置零——高 l 需另立卡）
//   magnetic          m（须落在 −l..l；越界同 l ≥ 2 处理）
//   unit_vectors      (ng, 3) 行主序单位方向 r̂（**G+k 方向**，由本层按 safe_norm 归一化后传入）
//   harmonic          输出 (ng,) 实球谐值
//
// 不变量（debug 断言）：unit_vectors.size() % 3 == 0，harmonic.size() == unit_vectors.size()/3。
void calc_real_spherical_harmonic(int angular_momentum, int magnetic,
                                  std::span<const double> unit_vectors, std::span<double> harmonic);

// KB 列序秩（**纯计数**，无分配、无热路径开销）：`calc_kb_factorization` 的 P 列数与 C 的阶，
//
//     rank = natom·Σ_{l∈唯一值} channel_projectors_l·(2l+1)
//
// 其中 `channel_projectors_l` 是 `angular_momenta` 里等于 l 的投影子个数（同 l 可以有多套 β，
// 真实 H 的 `l = [0, 0, 1]` 即 2 个 s + 1 个 p → 每原子 5 列）。**公式必须带这个因子**：
// 列走查按 (l, m, atom, projector) 为每个投影子各铺一列，漏乘会让 rank 小于实际列数、把 P/C
// 写出缓冲（ONCV/多投影子赝势才暴露，Si 的 l 各异时该因子恒 1）。
//
// l 扫描与 `calc_kb_factorization` 的列走查同序（l 升序去重），故 `natom = 0` / 空
// `angular_momenta` 退化为 0。
//
// 参数：
//   angular_momenta   (nproj,) 每个投影子的 l（**不是**去重后的 l 列表）
//   natom             原子数
// 返回：
//   列序 (l, m, atom, projector) 的总列数（P 的列数、C 的阶）。
std::size_t kb_column_rank(std::span<const int> angular_momenta, std::size_t natom);

// KB 算符的矩阵自由分解：返回投影子 P (ng, rank)（复）与耦合 C (rank, rank)（实），使
//
//     H_KB = (1/Ω)·P·C·P†，   H_KB[G, G'] = (1/Ω)·Σ_{s,t} P[G,s]·C[s,t]·conj(P[G',t])
//
// 与 `abk.scf.kb.calc_kb_operator` 的稠密 `V_NL` **同物理**（逐点相等，测试侧交叉验证）：
//
//   P[G, (a, i)] = β̃_i(G+k)·e^{−i(G+k)·R_a}          （**G+k，不是 G**）
//   C[(a,i), (b,j)] = δ_ab·D_ij，且只在**同原子、同 (l, m) 通道**非零
//
// 逐原子相位 `e^{−i(G+k)·R_a}` 是结构因子的来源：`Σ_a e^{−i(G−G')·R_a} = S(G−G')`（差矢）。
// 误写成 `β̃(G)·S(G)·[β̃(G')·S(G')]^*`（= `S(G)S*(G')`）会多出 a≠b 的跨原子干涉项，并把 natom 个
// 独立投影子坍缩到同一方向（秩从 `natom·Σ_l channel_projectors_l·(2l+1)` 掉到
// `Σ_l channel_projectors_l·(2l+1)`）；R = 0 的单原子两种写法等价。
//
// **列序 (l, m, atom, projector)**（Python 同一序，逐列可对照）：
//   l 取 angular_momenta 的升序去重值；每个 l 内 m 从 −l 升到 +l；每个 (l, m) 内先按 atom
//   再按 projector（projector 按全局索引升序，只取 `angular_momenta[p] == l` 的那些）。
//   rank = natom·Σ_{l∈唯一值} channel_projectors_l·(2l+1)（见 `kb_column_rank`；由本函数按
//   angular_momenta 与 natom 推出，不需要额外参数；Si 的 number_of_proj = 2（s + p）→ 每原子
//   4 列，2 原子 rank = 8；真实 H 的 l = [0, 0, 1] → 每原子 5 列）。
//
// 耦合 C 的块结构：`H_KB = Σ_ij D_ij Σ_m |β_i Y_lm⟩⟨β_j Y_lm|`，ket 与 bra 的 (l, m) 必须相同，
// 跨 m / 跨 l / 跨原子的 D_ij 项**不进算符**（UPF 的 PP_DIJ 亦按 l 分块对角）。故 C 只在本
// 内核里按「同原子 + 同 (l, m)」落块，其余元素**显式置 0**（不是靠调用方清零）。
//
// G+k = 0 的处理（取向无定义）：`g_norm = |G+k|`、`unit_vectors = (G+k)/max(g_norm, 1)` 避免 0/0；
// **l ≥ 1 的通道在该行的 P 列精确为 0**（j_l(0) = 0，取向无意义），l = 0 通道正常（Y_00
// 各向同性）。
//
// 参数（全部行主序；长度不变量用 debug 断言）：
//   beta_radial        (nproj, nmesh) UPF 径向表 **r·β(r)**（文件原样，不换算；两个 r 见下）
//   angular_momenta    (nproj,) 每个投影子的 l
//   projector_coupling (nproj, nproj) UPF 的 **D_ij**（Hartree，I/O 边界已由 Ry/2 换算）
//   atom_positions     (natom, 3) 离子坐标（Bohr），所有原子共用本赝势
//   g_shifted          (ng, 3) 球内 **G+k**（Bohr⁻¹）——投影子的自变量，**不是 G**
//   grid_radius        (nmesh,) UPF 径向网格 r（Bohr）
//   grid_weights       (nmesh,) 对应积分权重 rab（Bohr，**不插值**）
//   g_norm             scratch (ng,)            |G+k|（Bohr⁻¹）
//   unit_vectors       scratch (ng, 3)          (G+k)/safe_norm
//   integrand          scratch (nmesh,)         beta_radial[k]·grid_radius[k]·grid_weights[k]
//   radial_fourier     scratch (nproj, ng)      β̃_i 的径向部分 ∫r²β j_l dr（07 bessel 的输出）
//   channel_fourier    scratch (nproj, ng)      4π·Y_lm·radial_fourier（含 l≥1 的 G+k=0 置零）
//   atom_phase         scratch (ng,)            当前原子的 e^{−i(G+k)·R_a}（逐原子重算）
//   projectors         输出 (ng, rank) complex128：P（列序见上）
//   channel_coupling   输出 (rank, rank) float64：C（δ_ab·D_ij，同 (l,m) 块，其余 0）
//
// β̃ 的两个 r：UPF 表存的是 r·β(r)，而 `∫r²β j_l dr` 的测度再带一个 r，故被积函数是
// `beta_radial·r·rab`（**两个** grid_radius 因子，加 rab 权重），交给
// `calc_radial_bessel_transform`（本仓库的离散求和契约，无 sqrt(2/π) 归一化）。
//
// 空输入退化：ng == 0 / nproj == 0 / natom == 0 都不崩、不写越界（rank 随之退化为 0）。
//
// 热路径内存（ADR-0019/0022 决策 4）：七条 scratch 全由调用方预分配并跨调用复用，内核**零堆分配**；
// 输出 `O(ng·rank + rank²)`，**禁 ng × ng**；β̃ 径向变换是 07 的逐 q `O(1)` 求和。
// **无 comm 参数**：per-k 独立，编译期即保证无通信（任意 P）。
void calc_kb_factorization(
    std::span<const double> beta_radial, std::span<const int> angular_momenta,
    std::span<const double> projector_coupling, std::span<const double> atom_positions,
    std::span<const double> g_shifted, std::span<const double> grid_radius,
    std::span<const double> grid_weights, std::span<double> g_norm, std::span<double> unit_vectors,
    std::span<double> integrand, std::span<double> radial_fourier,
    std::span<double> channel_fourier, std::span<std::complex<double>> atom_phase,
    std::span<std::complex<double>> projectors, std::span<double> channel_coupling);

} // namespace abk
