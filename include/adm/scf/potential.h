#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <fftw3.h>
#include <span>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

// ADR-0013 分层的 scf 层（SCF 哈密顿量的对角场）：本头装**三个 elementwise 内核**，
// 都不做通信、不做 FFT，只消费本 rank 的索引/系数（T003 本地系数序）或实空间 slab：
//   1. calc_g_squared_kinetic —— 由 Miller 指标 + 倒格基本矢得到 g_cart / |G|² / 动能对角；
//      对应 Python `adm.scf.planewave.enumerate_planewaves` 的 g_cart / g2 / kinetic（Γ 球，无 k
//      偏移）。
//   2. calc_vhartree —— Hartree 势 vh(G) = 4πρ(G)/|G|²，G=0 分量取 0（中性化）；
//      对应 Python `adm.scf.potential.calc_vhartree`（ADR-0017：先 Python 验证再下沉）。
//   3. calc_exc_vxc_pz —— 实空间 LDA（Perdew-Zunger 1981 参数化）交换关联场 ε_xc / v_xc，
//      逐格点，消费实空间 ρ slab（wave-3/03 产出）；对应 Python
//      `adm.scf.potential.calc_exc_vxc_lda_pz`（ADR-0017：先 Python 验证再下沉）。
//
//   4. calc_vloc —— UPF 局域赝势的倒空间值 V_loc(G)（长程 −Z/r 尾解析扣除，含有限的 G=0
//      分量 α_Z）；对应 Python `adm.scf.potential.calc_vloc`（ADR-0017：先 Python 验证再下沉）。
//
//   5. calc_exc_vxc_libxc —— 同 3 的 LDA 场，但由 C libxc 7.2.1 求值（Python 侧 = ctypes 桥
//      `adm.scf.potential.calc_exc_vxc_lda_libxc`）；ADR-0031 的接入管线验证，未接进默认流程。
//
//   6. calc_exc_vxc_gga —— GGA（PBE）的 ε_xc / vrho / vsigma，同样由 libxc 7.2.1 求值
//      （Python 侧 = `adm.scf.potential.calc_exc_vxc_gga_libxc`）。**只给偏导**：实空间散度势
//      v_xc = vrho − ∇·(2·vsigma·∇ρ) 的谱算子与组装在 `adm/scf/gga.h`（BL-gga-02）。
//
//   7. calc_exc_vxc_spin —— 5 的**共线自旋极化**变体（nspin ∈ {1,2}，rho/vrho 按格点交错）：
//      上下势不同；含运行期 nspin/尺寸校验（Python 侧 = `adm.scf.potential.calc_exc_vxc_lda_spin`，
//      BL-spin-01）。
//
//   8. calc_exc_vxc_gga（nspin 重载）—— 6 的**共线自旋极化**变体（sigma/vsigma 按格点交错
//      三分量 uu/ud/dd）；掩码用总密度；含运行期 nspin/尺寸校验（Python 侧 =
//      `adm.scf.potential.calc_exc_vxc_gga_spin_libxc`，BL-spin-02）。交叉通量的散度势在
//      `adm/scf/gga.h` 的 spin 变体里组装。
//
// 为什么在 scf 层：四者的输出都是 SCF 哈密顿量的对角场（动能对角 / 库仑对角 / XC 对角 /
// 局域赝势对角），与 wave-3/03 的实空间密度同层；KB 投影子不在此头（后续波次）。
//
// 单位（RULES §5 原子单位）：g_cart = Bohr⁻¹、g_squared = Bohr⁻²、kinetic = Hartree（ħ²/2m=1）、
// vh = Hartree、exc = Hartree/电子、vxc = Hartree。倒格基本矢约定取自 T002：reciprocal_lattice
// 的行是 b_i、a_i·b_j = 2π δ_ij（2π 已吸收进倒格矢量），故 |G|² 直接是笛卡尔模方，不再乘 (2π)²。
//
// 单一规范索引序（ADR-0013）：per-k 行按 [ik * ngmax + ig] 排（k 外、本地 G 连续），与 T003 同
// 一套；某 k 有效长度 ng_per_k[ik] < ngmax 时尾部 padding 由计数标出（本头将其置零，不含物理量）。
// 实空间 slab 是 [iz][iy][ix]、x 最快（同 wave-3/01–03）。
//
// 内存生命周期（ADR-0019）：所有输出由调用方预分配并跨调用复用；本头函数不做堆分配，
// elementwise 逐系数/逐格点、无临时大数组（GPU 后置时天然逐元素并行）。

namespace adm {

// 由本 rank 的 Miller 指标逐系数算倒格矢、模方与动能对角（Γ 球，**无 k 偏移**）。
//
// 逐本地 G（局部系数序 [ik*ngmax + ig]）：
//   g_cart   = M @ reciprocal_lattice      （M = (h,k,l) 整数指标行，Bohr⁻¹）
//   g_squared = g_cart · g_cart            （Bohr⁻²）
//   kinetic   = 0.5 * g_squared            （Hartree）
//
// 参数：
//   map                 T003 映射：本 rank 球内系数的整数指标 g_miller_index[(h,k,l)] 与计数。
//                       nk 可为 0（本 rank 无系数，此时什么也不写）；ng_per_k[ik] 之外的
//                       尾部 padding 被置零（不携带物理量）。
//   reciprocal_lattice  T002 方案里的倒格基本矢，**行主序 3x3**（第 i 行 = b_i，Bohr⁻¹）。
//   g_cart             输出 [nk*ngmax*3] double（Bohr⁻¹），逐 G 三个笛卡尔分量连续存。
//   g_squared          输出 [nk*ngmax] double（Bohr⁻²）。
//   kinetic            输出 [nk*ngmax] double（Hartree）；调用方按 [ik*ngmax+ig] 取用。
//
// 三个输出长度须分别等于 3*nk*ngmax、nk*ngmax、nk*ngmax（不变量，debug 断言）。
// 命名说明：g_squared/kinetic 是物理量，按 type-register 的 T003 边界**不由映射携带**，
// 由本 free function 算（ADR-0009：物理量计算用 calc_<具体量>）。
void calc_g_squared_kinetic(const PlanewaveParallelMapping& map,
                            std::span<const double, 9> reciprocal_lattice, std::span<double> g_cart,
                            std::span<double> g_squared, std::span<double> kinetic);

// 同一动能对角的 k 偏移推广：逐 k 产出 G+k / |G+k|² / 动能（k_cart 为 0 时与上式一致）。
void calc_k_shifted_kinetic(const PlanewaveParallelMapping& map,
                            std::span<const double, 9> reciprocal_lattice,
                            std::span<const double> k_cart, std::span<double> g_shifted,
                            std::span<double> g_squared, std::span<double> kinetic);

// Hartree 势的倒空间值（G 空间逐系数、无通信无 FFT）：
//   g_squared > 0 → vh(G) = 4π·ρ(G)/|G|²
//   g_squared <= 0 → vh(G) = 0
//
// 判据与 Python 逐字一致（nonzero = g2 > 0）。G=0 置零即"中性化"：周期体系里电子与补偿正电荷
// 背景的 G=0 库仑项精确抵消，保留它会让 1/G² 发散（精确 0，不是近似）。
//
// 参数：
//   rho_g      本 rank 球内密度倒空间系数 [ng] complex128（Bohr⁻³，wave-3/02/03 产出）。
//   g_squared  对应 |G|² [ng] double（Bohr⁻²，calc_g_squared_kinetic 的输出）。
//   vh_g       输出 [ng] complex128（Hartree），调用方预分配复用。
//
// 三者长度须相等（不变量，debug 断言）。
void calc_vhartree(std::span<const std::complex<double>> rho_g, std::span<const double> g_squared,
                   std::span<std::complex<double>> vh_g);

// LDA（Perdew-Zunger 1981 参数化）的 ε_xc 与 v_xc，实空间逐格点、**无通信无 FFT**。
//
// 逐格点（ρ = rho_slab[i]，Bohr⁻³；单位 Hartree，RULES §5）：
//   ρ > 1e-14（占据）：rs = (3/(4πρ))^{1/3}（Bohr，Wigner-Seitz 半径）
//     交换：ε_x = -(3/4)(3/π)^{1/3} ρ^{1/3}，v_x = (4/3) ε_x
//     相关：rs < 1 → ε_c = A ln rs + B + C rs ln rs + D rs
//                    v_c = A ln rs + (B - A/3) + (2/3)C rs ln rs + ((2D - C)/3) rs
//           rs >= 1 → ε_c = γ/(1 + β1 √rs + β2 rs)
//                    v_c = ε_c (1 + (7/6)β1 √rs + (4/3)β2 rs) / (1 + β1 √rs + β2 rs)
//     exc_slab[i] = ε_x + ε_c，vxc_slab[i] = v_x + v_c
//   ρ <= 1e-14（真空）：exc_slab[i] = vxc_slab[i] = 0（rs → ∞ 无定义，Python 同判据）
//
// PZ 常数（A/B/C/D/β1/β2/γ）是 PZ1981 对 Ceperley-Alder 均匀电子气相关能的拟合值，精确复制
// Python `python/adm/scf/potential.py` 顶部常量；该拟合在 rs = 1 处**只有 ~3e-5 量级的近似
// 连续**（不是 1e-12），这是参数化本身的性质，不在此改动（本内核与 Python 逐字一致）。
//
// v_c 是 v_c = ε_c - (rs/3) dε_c/drs 的等价闭式（与 Python 一致），不是独立拟合。
//
// 调用方职责：E_xc = ∫ρ ε_xc dr（**不是** ∫ρ v_xc dr）——本内核只产场，不做积分。
//
// 参数：
//   rho_slab  本 rank 的实空间密度 slab [npt_loc] double（Bohr⁻³，[iz][iy][ix] x 最快）。
//   exc_slab  输出 [npt_loc] double（Hartree/电子），调用方预分配复用。
//   vxc_slab  输出 [npt_loc] double（Hartree），调用方预分配复用。
//
// 三者长度须相等（不变量，debug 断言）。逐格点本地 elementwise，**无 comm 参数**：各 rank 只算
// 自己的 slab，编译期即保证无通信（P 任意，含 npt_loc == 0 的空 slab）。
void calc_exc_vxc_pz(std::span<const double> rho_slab, std::span<double> exc_slab,
                     std::span<double> vxc_slab);

// 同一 LDA 交换关联场的 **libxc（C 库 7.2.1）来源**，实空间逐格点、**无通信无 FFT**。
//
// 与 calc_exc_vxc_pz 是「同一物理量、两个来源」：本内核调 libxc 的 LDA_X(1) + LDA_C_PZ(9)，
// 各做一次 xc_lda_exc_vxc 后逐点求和（x + c 顺序固定为 exc = εx + εc、vxc = vx + vc）；
// calc_exc_vxc_pz 是同一 PZ81 参数化的闭式硬编码。两者对拍实测相对差 ~2e-16（只差浮点求值
// 路径，rs = 1 处两支的 ~3e-5 跳变两者一致），见 tests/xc_test.cpp。本内核是 BL-gga-01 对
// ADR-0031 接入管线（C 库直调）的验证载体，**未**接进 SCF 默认流程。
//
// 逐格点（ρ = rho_slab[i]，Bohr⁻³；Hartree，RULES §5）：
//   ρ > 1e-14（占据）：exc = εx(libxc) + εc(libxc)，vxc = vx(libxc) + vc(libxc)
//   ρ <= 1e-14（真空）：exc = vxc = 0（判据与 calc_exc_vxc_pz 逐字一致）
//
// 真空判据**只**由本内核的掩码定义，libxc 的 dens_threshold 被显式关掉（0.0）：libxc 的
// LDA_X 把该阈值作用在自旋缩放后的密度（ρ/2）上，照抄 1e-14 会让 ρ ∈ (1e-14, 2e-14] 的交换
// 能被打成 0 而相关能照算（~1.6e-5 假差）。libxc 对 ρ ≤ 0 / NaN 自己写 0，ρ = +inf 会写出
// 非有限值——都在掩码区内，不会外泄。
//
// 求值按固定大小的栈块分批调 libxc：只为让内核**不做堆分配**（ADR-0019），逐点结果与一整段
// 调用逐位相同（libxc 的 LDA 求值逐点独立）。xc_func 生命周期 = 每次调用 init/end 一对
// （首卡取简单正确的 per-call 方案；缓存须线程/MPI 安全，后置），各 rank 句柄独立。
//
// 参数：
//   rho_slab  本 rank 的实空间密度 slab [npt_loc] double（Bohr⁻³，[iz][iy][ix] x 最快）。
//   exc_slab  输出 [npt_loc] double（Hartree/电子），调用方预分配复用。
//   vxc_slab  输出 [npt_loc] double（Hartree），调用方预分配复用。
//
// 三者长度须相等（不变量，debug 断言）。逐格点本地 elementwise，**无 comm 参数**：各 rank
// 只算自己的 slab，编译期即保证无通信（P 任意，含 npt_loc == 0 的空 slab）。
//
// 异常：xc_func_init 失败（libxc 安装/版本错）抛 std::runtime_error——不静默产出零场。
void calc_exc_vxc_libxc(std::span<const double> rho_slab, std::span<double> exc_slab,
                        std::span<double> vxc_slab);

// 同一 LDA 交换关联场的**共线自旋极化**变体（nspin ∈ {1, 2}），由 C libxc 7.2.1 求值，
// 实空间逐格点、**无通信无 FFT**（Python 侧 =
// `adm.scf.potential.calc_exc_vxc_lda_spin`，BL-spin-01）。
//
// 数组布局（7.2.1 实测钉死，5.2.3 起同序）：rho 与 rho_derivative 是**按格点交错**的 nspin·npt 长数组
//   rho[point*nspin + channel]，即 nspin=2 时 [up0, down0, up1, down1, …]（**不是**分块
//   [all_up; all_down]）；exc 是 npt 长。channel 0 = 自旋上（ρ_up）、1 = 自旋下（ρ_down）。
//
// 物理（原子单位 Hartree/Bohr，RULES §5；ADR-0008 共线 LSDA：nspin = 密度分量数）：
//   ρ = ρ_up + ρ_down；exc = ε_x + ε_c（LDA_X(1) + LDA_C_PZ(9)，x 前 c 后）；
//   rho_derivative = (∂(ρε)/∂ρ_up, ∂(ρε)/∂ρ_down)，即 libxc 的 vrho —— **上下势不同**。
//   交换按精确自旋标度 E_x[ρ_up,ρ_down] = ½(E_x[2ρ_up,0] + E_x[0,2ρ_down])；相关按 PZ81 的
//   ζ = (ρ_up − ρ_down)/ρ 插值（ζ=0 退化到非极化）。E_xc = ∫ρ·exc dr（不是 ∫ρ·v_xc）。
//
// 真空判据用**总密度**：ρ_up + ρ_down > 1e-14 才占据，否则 exc 与该点所有通道的 vrho 都取 0
// （nspin = 1 时与非极化内核的 ρ > 1e-14 逐字一致）。libxc 的 dens_threshold 关掉（0.0），
// 真空语义只由此掩码定义（极化时 libxc 的阈值按每个自旋密度 ρ_σ 作用，语义会分叉）。
//
// **运行期校验（BL-gga-01 已知 abort 限制的修复）**，全部在 xc_func_init 之前完成：
//   nspin ∉ {1, 2} → throw std::invalid_argument（libxc 自己会 assert 中止进程，不能让它走到
//     那里）；rho/vrho 长 ≠ nspin·npt 或 vrho 长 ≠ rho 长 → throw std::invalid_argument
//     （否则 libxc 越界读写，是 UB）。nspin=1 + 正确尺寸时本内核与 calc_exc_vxc_libxc **逐位
//     相同**（同一 init/分块/求和顺序），故它是同一内核的超集而非第二套物理。
//   xc_func_init 失败（libxc 安装/版本错）→ throw std::runtime_error，不静默产出零场；
//   init 成功后还会核对 libxc 自己声明的 nspin / dim.rho，契约漂移同样 throw。
//
// 求值按固定大小栈块分批调 libxc（内核**不做堆分配**，ADR-0019）；交错块缓冲上限
// 2·LIBXC_BLOCK_POINTS，nspin=1 时只用其一半。逐格点、无跨点状态，各 rank 句柄独立。
//
// 参数：
//   nspin               自旋通道数：XC_UNPOLARIZED(1) 或 XC_POLARIZED(2)。
//   rho_slab            本 rank 的实空间密度 slab [nspin*npt_loc] double（Bohr⁻³，交错）。
//   exc_slab            输出 [npt_loc] double（Hartree/电子），调用方预分配复用。
//   rho_derivative_slab 输出 [nspin*npt_loc] double（Hartree，交错），调用方预分配复用。
//
// 异常：见上（std::invalid_argument / std::runtime_error）。
void calc_exc_vxc_spin(int nspin, std::span<const double> rho_slab, std::span<double> exc_slab,
                       std::span<double> rho_derivative_slab);

// GGA（Perdew-Burke-Ernzerhof）的 ε_xc 与两个偏导，由 C libxc 7.2.1 求值，实空间逐格点、
// **无通信无 FFT**（Python 侧 = `adm.scf.potential.calc_exc_vxc_gga_libxc` 的前半段）。
//
// PBE 在 libxc 里**没有合并 id**，故 x + c 两次 `xc_gga_exc_vxc` 再逐点求和：
//   exc = εx(GGA_X_PBE=101) + εc(GGA_C_PBE=130)（Hartree/电子）
//   vrho = ∂(ρε)/∂ρ（Hartree）、vsigma = ∂(ρε)/∂σ（Hartree·Bohr⁸）
// 求和顺序与 LDA 内核一致（x 在前、c 在后）。
//
// 输入 σ = ∇ρ·∇ρ（Bohr⁻⁸，**标量收缩**）由调用方给（谱梯度在 `adm/scf/gga.h` 的
// calc_rho_gradient + calc_gga_sigma）；本内核**不**做 FFT、也不组装散度势
// v_xc = vrho − ∇·(2·vsigma·∇ρ)。这是刻意的分层：libxc 的 GGA 契约只到一阶偏导。
//
// 逐格点（ρ = rho_slab[i]，σ = sigma_slab[i]）：
//   ρ > 1e-14（占据）：exc/vrho/vsigma 取 x + c 之和
//   ρ <= 1e-14（真空）：三者都取 0（判据与 calc_exc_vxc_libxc 逐字一致）
//
// 真空判据**只**由本内核的掩码定义：libxc 的 dens_threshold 与 sigma_threshold 都被显式关掉
// （0.0，理由同 calc_exc_vxc_libxc：阈值语义只留一处）。σ 无需掩码——真空的 vsigma 会经
// 调用方的通量掩码归零（见 `adm/scf/gga.h` 的 calc_vxc_gga）。
//
// 求值按固定大小的栈块分批调 libxc（内核**不做堆分配**，ADR-0019）；xc_func 生命周期 =
// 每次调用 init/end 一对，各 rank 句柄独立（同 calc_exc_vxc_libxc 的首卡方案）。
//
// 参数：
//   rho_slab    本 rank 的实空间密度 slab [npt_loc] double（Bohr⁻³）。
//   sigma_slab  对应 σ [npt_loc] double（Bohr⁻⁸）。
//   exc_slab    输出 [npt_loc] double（Hartree/电子），调用方预分配复用。
//   rho_derivative_slab    输出 [npt_loc] double（Hartree；即 libxc 的 vrho = ∂(ρε)/∂ρ）。
//   sigma_derivative_slab  输出 [npt_loc] double（Hartree·Bohr⁸；即 libxc 的 vsigma）。
//
// 五者长度须相等（不变量，debug 断言）。逐格点本地 elementwise，**无 comm 参数**。
//
// 异常：xc_func_init 失败（libxc 安装/版本错）抛 std::runtime_error——不静默产出零场。
void calc_exc_vxc_gga(std::span<const double> rho_slab, std::span<const double> sigma_slab,
                      std::span<double> exc_slab, std::span<double> rho_derivative_slab,
                      std::span<double> sigma_derivative_slab);

// 同一 GGA 场（PBE，libxc 7.2.1）的**共线自旋极化**变体（nspin ∈ {1, 2}），实空间逐格点、
// **无通信无 FFT**（Python 侧 = `adm.scf.potential.calc_exc_vxc_gga_spin_libxc` 的前半段，
// BL-spin-02）。
//
// 命名：它是上一个函数的**重载**而不是新名字。理由：RULES §3 要求「多输出函数名诚实列全
// 输出」且 `calc_<具体量>` 前缀 + 下划线数 ≤ 3 同时成立——`calc_exc_vxc_gga_spin` 是 4 个
// 下划线（违规），而 `calc_gga_spin` 之类的短名会丢掉 exc/vrho/vsigma 的语义。同名重载让
// 「同一物理量、同一输出集合，按 nspin 参数化」在签名上自明（与 calc_exc_vxc_spin 对 LDA
// 的命名思路一致：那里省掉的 lda 这里的 gga 省不掉，故用重载）。
//
// 数组布局（本地 7.2.1 实测钉死，与 LDA 自旋内核同构）：
//   rho / rho_derivative 是**按格点交错**的 nspin·npt 长数组（`rho[point*nspin + channel]`）；
//   sigma / sigma_derivative 是**按格点交错**的 `_sigma_channel_count(nspin)·npt` 长数组，
//   nspin=2 时每格点连续三项 `[σ_uu, σ_ud, σ_dd]`（**不是分块** [all_uu; all_ud; all_dd]）；
//   exc 是 npt 长。channel 0 = 自旋上（ρ_up）、1 = 自旋下（ρ_down）。
//
// 排布与系数的实测依据（不是照抄惯例）：交换的精确自旋标度
//   f_x(ρ_up,ρ_down,σ) = ½[f_x^unpol(2ρ_up, 4σ_uu) + f_x^unpol(2ρ_down, 4σ_dd)]
// 逐点对上（且交换的 vsigma_ud 精确为 0），PBE 相关只经 `S = σ_uu + 2σ_ud + σ_dd` 依赖 σ
// （故 vsigma_uu = vsigma_dd = vsigma_ud/2）——两条都被 tests/python/test_scf/
// test_potential_gga_spin.py 的布局/锚点断言与 tests/gga_spin_test.cpp 的 golden 抓死。
//
// 与上一个函数的区别只有布局与掩码判据（**总密度** ρ_up + ρ_down > 1e-14 才占据，该点
// exc 与两个通道的 vrho/vsigma 都取 0；nspin=1 时与非极化版逐字一致）。nspin=1 + 正确尺寸时
// 本重载与上一个函数**逐位相同**（同一 init/分块/求和顺序），故它也是同一内核的超集。
//
// 运行期校验（同 calc_exc_vxc_spin，全部在 xc_func_init 之前）：nspin ∉ {1,2}、rho/vrho 长
// ≠ nspin·npt、sigma/vsigma 长 ≠ sigma_channels·npt → std::invalid_argument（libxc 对非法
// nspin 直接 assert 中止、对尺寸不符会越界读写）；init 后核对 libxc 声明的 nspin / dim.rho /
// dim.sigma，契约漂移 → std::runtime_error。init 失败 → std::runtime_error（不静默产零场）。
//
// 求值按固定大小栈块分批（内核不做堆分配，ADR-0019）；交错块缓冲上限
// 2·LIBXC_BLOCK_POINTS（rho/vrho）与 3·LIBXC_BLOCK_POINTS（sigma/vsigma）。
//
// 参数：
//   nspin               自旋通道数：XC_UNPOLARIZED(1) 或 XC_POLARIZED(2)。
//   rho_slab            本 rank 的实空间密度 slab [nspin*npt_loc] double（Bohr⁻³，交错）。
//   sigma_slab          σ 上三角分量 [sigma_channels*npt_loc] double（Bohr⁻⁸，交错）。
//   exc_slab            输出 [npt_loc] double（Hartree/电子）。
//   rho_derivative_slab 输出 [nspin*npt_loc] double（Hartree，交错）。
//   sigma_derivative_slab 输出 [sigma_channels*npt_loc] double（Hartree·Bohr⁸，交错）。
void calc_exc_vxc_gga(int nspin, std::span<const double> rho_slab,
                      std::span<const double> sigma_slab, std::span<double> exc_slab,
                      std::span<double> rho_derivative_slab,
                      std::span<double> sigma_derivative_slab);

// UPF 局域赝势的倒空间值 V_loc(G)（**长程 −Z/r 尾解析扣除**，G=0 分量有限）：G 空间逐系数本地、
// **无通信无 FFT**（径向求和是 UPF 径向网格求积，不是网格 FFT）。对应 Python
// `adm.scf.potential.calc_vloc`。
//
// 为什么扣除长程尾：局域赝势的尾巴是裸库仑 V_loc(r) = −Z/r，直接对 r ∈ [0, r_max] 做 j₀ 变换是
// **条件收敛**的（截断振荡主导小 G 分量，价电子被过束缚）。做法是减去已知的长程项 Z·erf(r)/r，
// 再解析加回它的傅里叶变换——短程化后的被积核在大 r 指数衰减：
//
//   short_range(r) = r·V_loc(r) + Z·erf(r)
//   I(G)           = ∫ short_range(r)·sin(Gr)/G dr = ∫ short_range(r)·r·j₀(Gr) dr  (G ≠ 0)
//                  = Σ_k short_range_k · r_k · rab_k · j₀(G·r_k)      （UPF 网格、不插值）
//   V_loc(G)       = S(G)·(4π/Ω)·[ I(G) − Z·exp(−G²/4)/G² ]                      (G ≠ 0)
//   V_loc(0)       = S(0)·(4π/Ω)·α_Z，α_Z = Σ_k r_k·( r_k·V_loc_k + Z )·rab_k   （**不含 erf**）
//
// erf 的**自变量是裸 r（Bohr）**，其参数 1 是纯数值技巧：减去与加回精确对消，结果与该参数取值
// 无关（测试用参数 2 的独立参考交叉验证）。它**不是** Ewald 的收敛参数 α，两者不可统一。
//
// G = 0 必须留在哈密顿量里：它是所有 G 的常数平移（本征值整体偏移 V_loc(0)，电荷密度不变），
// 对应能量由调用方按含 G=0 分量的 ⟨ρ(G), V_loc(G)⟩ 一致计入。库仑 G=0 发散由背景中性化吸收
// （Hartree G=0 置零 + Ewald 背景项），**本内核不加任何发散项**；α_Z 有限（−Z/r 的 ∫r²V dr 与
// +Z·r 精确对消）。
//
// 核单-κ 形（一组径向表）：所有传入原子使用同一价电子数 Z；多物种由驱动层逐物种调用累加
// （已交付，ADR-0033 决策3：核零改＋驱动层装配，无单/多物种物理分支）。
//
// 参数：
//   g_squared        本 rank 球内 |G|² [ng] double（Bohr⁻²，calc_g_squared_kinetic 的输出）。
//   structure_factor 对应 S(G) [ng] complex128（**单位权重**，calc_structure_factor 的输出；
//                    Ewald 的电荷权重结构因子 S_Z 是另一个量，不可混用）。
//   grid_radius      UPF 径向网格 r [nmesh] double（Bohr）。
//   grid_weights     对应积分权重 rab [nmesh] double（Bohr；Σ f(r_k)·rab_k，**不插值**）。
//   local_radial     V_loc(r) [nmesh] double（**Hartree**，read_upf 已换算）。
//   volume           晶胞体积 Ω（Bohr³）。
//   valence_charge   价电子数 Z ≥ 0（长程项 −Z/r 的系数；Hartree 下 e² = 1）。
//   radial_sum       scratch [ng] double：径向变换 I(G) = Σ_k integrand_k·j₀(G·r_k) 的输出
//                    （G=0 处也是同一求和，但随后只有 form_factor 被 α_Z 覆盖，本缓冲不再被读）。
//   form_factor      scratch [ng] double：内部**先用作 g_norm = √|G|² 的工作区**，随后存
//                    form_factor(G)（方括号里的量）。初值不被保留。
//   short_range      scratch [nmesh] double：r·V_loc(r) + Z·erf(r)（短程化后的核）。
//   integrand        scratch [nmesh] double：short_range_k·r_k·rab_k（馈给径向变换）。
//   vloc_g           输出 [ng] complex128（Hartree），调用方预分配并跨调用复用。
//
// 不变量（debug 断言）：grid_radius/grid_weights/local_radial 同长（nmesh）；g_squared/
// structure_factor/radial_sum/form_factor/vloc_g 同长（ng）；short_range/integrand 长 nmesh。
//
// 热路径内存（ADR-0019/0022）：四次 scratch 全由调用方预分配并跨调用复用，内核**不做任何堆分配**；
// 径向变换是 07 的逐 q O(1) 离散求和（**禁物化 (ng, nmesh) 稠密 j₀ 表**）。
// **无 comm 参数**：径向网格与 Z 是各 rank 复制的输入，各 rank 只算自己球内的 G，编译期即保证
// 无通信（任意 P，含 ng == 0 / nmesh == 0 的退化情形）。
void calc_vloc(std::span<const double> g_squared,
               std::span<const std::complex<double>> structure_factor,
               std::span<const double> grid_radius, std::span<const double> grid_weights,
               std::span<const double> local_radial, double volume, double valence_charge,
               std::span<double> radial_sum, std::span<double> form_factor,
               std::span<double> short_range, std::span<double> integrand,
               std::span<std::complex<double>> vloc_g);

// 三势独立注入后的网格级组装：V(r) = npt·ifftn( vh(G) + fftn(vxc(r))/npt + v_loc(G) )
// （镜像 Python `_assemble_potential` + hpsi 内部 `fft_g_to_grid`）。归一化逐字沿用 fft 核：
// 正变换 `/npt`、逆变换 `·npt`，两次相消口径与 hpsi/rho 同一套。
//
// 为什么在 scf 层且只做组装：三势（Hartree / XC / 局域赝势）由既有独立注入核
// calc_vhartree / calc_exc_vxc_pz / calc_vloc 各自算好传入（ADR-0015 注入粒度保留），调用方
// 编排顺序调用并注入；本核只补齐「三势 → V(r)」这两步分布数组上的网格级数值（vxc 正 FFT +
// G 空间求和 + 逆 FFT），Python 绕过 MPI 无法在不 gather 大数组下完成（ADR-0036）。
//
// 布局：密度 fullmesh（ADR-0035，`map.nk==1`，`ng`/`npt_loc` 都是本 rank 的密度球/slab 长度，
// 非波函数逐 k 球）。两次 FFT 共享同一组 caller-prealloc FFT scratch/plans（顺序调用）。
// G=0 由上游钉死：vh_g[0] == 0（calc_vhartree 中性化）、vloc_g[0] 保留有限常数；本核只逐元
// 求和（左结合 `(vh + vxc) + vloc`，与 Python `vh_g + fft(vxc) + vloc_g` 同序），不另做特殊处理。
//
// 参数：
//   cd/part/map/ngrid_x/y/z/stick_columns  FFT 核的分布上下文（见 fft_kernel.h，单带单 k）。
//   vh_g        输入 [ng] complex128（Hartree，G 空间，calc_vhartree 产，G=0 已置零）。
//   vxc_grid    输入 [npt_loc] double（Hartree，实空间，calc_exc_vxc_pz 产，真空点已为 0）。
//   vloc_g      输入 [ng] complex128（Hartree，G 空间，calc_vloc 产，G=0 保留有限常数）。
//   potential_grid  输出 [npt_loc] complex128：V(r)，喂 C++ hpsi（虚部只含舍入，同 hpsi 口径）。
//   vxc_complex scratch [npt_loc]：vxc 实→复暂存（正 FFT 输入口径）。
//   vxc_g       scratch [ng]：正 FFT 输出，随后**原位累加**成 V(G)（省一块 scratch，ADR-0019）。
//               调用返回后它持有 V(G)，供调用方/测试对照中间量。
//   slab_work/stick_work/send_buf/recv_buf/plans  两次 FFT 共享（make_fft_plans 建的那组）。
//   taken_scratch/locals_scratch/count_scratch  布局校验工作区（caller-owned、setup 定尺复用；
//                  契约同 fft_kernel.h，ADR-0079 D3：热路径零校验分配）。
//
// 不变量（debug 断言）：vh_g/vloc_g/vxc_g 同长 ng；vxc_grid/vxc_complex/potential_grid 同长
// npt_loc；形状/契约守卫全在这里断言，无错误通道（void，同本头其它字段核）。
// 集合语义：`cd` 域内所有 rank 一起调，两次 FFT 各一次 alltoallv，零棒/零行 rank 照常进；
// npt_loc==0 / ng==0 空输入安全。热路径零分配（全部 scratch caller-owned）。
void calc_potential_grid(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const std::complex<double>> vh_g, std::span<const double> vxc_grid,
    std::span<const std::complex<double>> vloc_g, std::span<std::complex<double>> potential_grid,
    std::span<std::complex<double>> vxc_complex, std::span<std::complex<double>> vxc_g,
    Buffer<std::complex<double>>& slab_work, Buffer<std::complex<double>>& stick_work,
    Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
    const Buffer<fftw_plan>& plans, std::span<char> taken_scratch,
    std::span<std::size_t> locals_scratch, std::span<std::size_t> count_scratch);

} // namespace adm
