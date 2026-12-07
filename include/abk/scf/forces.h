#pragma once

#include <complex>
#include <span>

#include "abk/parallel/communication_domain.h"

// ADR-0013 分层的 scf 层：form-factor 力的两个分项（局域赝势力 + NLCC 芯力），共用一条
// "结构因子相位导数"代数（镜像 Python `abk.scf.forces` 的 `_calc_form_factor_force` /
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

namespace abk {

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

} // namespace abk
