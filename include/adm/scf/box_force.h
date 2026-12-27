#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/scf/box_hamiltonian.h"

// ADR-0085 D4（W4-2）：自洽盒力通用收缩核与装配（threads / MPI server 共用）。
//
// 去算符语义自我约束（ADR-0085 增补 A3.1）：本文件的两个通用核只接受通用数学对象
// （投影 A、导数投影 u、任意耦合块列表 D 及块偏移、逐列/逐点原子归属、带权与显式归一常数；
// 或点集 ψ、权重、势梯度表），**不读 UPF dij、不硬编码 β·Y 通道表**；KB 专属 `kb_c_block_layout`
// / 通道表只由薄封装层（`box_hamiltonian.cpp` 的盒域装配与 Python threads 薄层）喂入。
//
// 通信约定：两个通用核为纯本地收缩（零通信）；调用方负责先对 A 做全局归约、并在本地部分和
// 合并后统一做一次 `(3·natom)` allreduce（`calc_box_hamiltonian_forces` 已按此组装）。
namespace adm {

//: 盒力核返回码（与 ForcesStatus 同类，仅返回码不是数据对象）。
enum class BoxForceStatus : int {
    OK = 0,
    //: 形状/尺寸不满足本头契约。
    BAD_SHAPE = 1,
    //: 数值入参非法（非有限、归一常数非法、原子归属越界等）。
    BAD_VALUE = 2,
};

//: 通用加权势梯度表力核（A3.1）：对 ``E = normalization · Σ_n f_n Σ_p w_p v[p] |ψ[n,p]|²``
//: 的解析梯度形式
//:   ``F[a, α] = normalization · Σ_n f_n Σ_{p: atom_of_point[p] == a} w_p · g[p, α] · |ψ[n,p]|²``
//: 输入：
//:   psi_points      (nband, npoints) complex128 行主序；
//:   point_weights   (npoints,) 求积权重 ``w_p``；
//:   gradient_table  (npoints, 3) 点主序 ``g[3·p + α]``（对格点坐标的梯度，含符号约定由调用方定）；
//:   atom_of_point   (npoints,) 逐点原子归属（值域 [0, natom)）；
//:   band_weights    (nband,) 带有效权重 ``f_n``；
//:   normalization   显式归一常数（例如 1/Ω）；
//:   force_result    输出 ``(natom, 3)`` 行主序（覆盖写）。
BoxForceStatus calc_gradient_table_force(std::span<const std::complex<double>> psi_points,
                                         std::span<const double> point_weights,
                                         std::span<const double> gradient_table,
                                         std::span<const std::int32_t> atom_of_point,
                                         std::span<const double> band_weights, double normalization,
                                         std::size_t natom, std::span<double> force_result);

//: 通用二次型导数收缩核（A3.1）：二次型 ``E = c_E Re Σ_n f_n A_n† D A_n`` 的一阶导数
//:   ``R[a, α] = normalization · Re Σ_n f_n Σ_{c: atom_of_column[c] == a}
//:              conj((D A)[n, c]) · u[n, c, α]``
//: 其中 ``A`` 为投影 ``(nband, rank)`` 行主序，``u`` 为**导数投影**
//: ``∂A/∂X_{atom(c), α}``（``(nband, rank, ncomp)`` 行主序 ``((n·rank + c)·ncomp + α)``，
//: 位置力取 ``ncomp=3``、应变 Voigt 6 分量取 ``ncomp=6``）；``ncomp`` 为尾维分量数（缺省 3，
//: 即 W4-2 位置力口径逐位不变）；
//: ``D`` 是任意实对称块列表：``blocks[k]`` 为 ``(w_k, w_k)`` 行主序实块，
//: ``block_offsets[k]`` 为块在 rank 空间的列偏移前缀和（长 ``nblocks+1``，首 0、末 rank）；
//: ``atom_of_column`` 为逐列原子归属（长 rank，值域 [0, natom)）；
//: ``band_weights`` 为逐带有效权重（长 nband）；``normalization`` 为显式归一常数（含符号）；
//: ``force_result`` 输出 ``(natom, ncomp)`` 行主序（覆盖写；**纯本地部分和，不做通信**，
//: 调用方在本地部分和合并后统一 allreduce）。
BoxForceStatus calc_quadratic_force_contraction(
    std::span<const std::complex<double>> projection,
    std::span<const std::complex<double>> projection_gradient,
    std::span<const std::span<const double>> blocks, std::span<const std::size_t> block_offsets,
    std::span<const std::int32_t> atom_of_column, std::span<const double> band_weights,
    double normalization, std::size_t natom, std::span<double> force_result,
    std::size_t ncomp = 3U);

//: 通用点集梯度×偏移外积应力收缩核（A3.1 去算符语义）：标量场 ``V`` 的
//:   ``E = normalization · Σ_n f_n Σ_p w_p · V[p] · |ψ[n,p]|²``
//: 对均匀仿射应变（点相对偏移 ``u_p`` 与场梯度表 ``g[p]`` 的链式导数）的 Voigt 6 分量导数
//:   ``J_p = [g0·u0, g1·u1, g2·u2, (g1·u2+g2·u1)/2, (g0·u2+g2·u0)/2, (g0·u1+g1·u0)/2]``
//:   ``stress_6[c] = normalization · Σ_n f_n Σ_p w_p · |ψ[n,p]|² · J_p[c]``
//: （Voigt 序 xx,yy,zz,yz,xz,xy；非对角取对称半格组合）。输入：
//:   psi_points      (nband, npoints) complex128 行主序；
//:   point_weights   (npoints,) 逐点求积权重 ``w_p``；
//:   gradient_table  (npoints, 3) 点主序 ``g[3·p + k]``（任意标量场对点坐标的梯度）；
//:   offset_vectors  (npoints, 3) 点主序 ``u[3·p + k]``（任意点相对偏移向量）；
//:   band_weights    (nband,) 带有效权重 ``f_n``；
//:   normalization   显式归一常数；
//:   stress_6        输出 Voigt 6（覆盖写；纯本地，零通信）。
BoxForceStatus calc_gradient_outer_stress(std::span<const std::complex<double>> psi_points,
                                          std::span<const double> point_weights,
                                          std::span<const double> gradient_table,
                                          std::span<const double> offset_vectors,
                                          std::span<const double> band_weights,
                                          double normalization, std::span<double> stress_6);

//: 盒自洽力总装（threads 绑定与 MPI server 共用同一实现）：读驻留几何/盒表/KB 块/ψ/密度谱，
//: 按属主空间分治核组装 ``F = F_sr + F_kb + F_lr + F_ewald``（Hartree/Bohr）：
//:   - ``F_sr``/``F_kb`` 由 ``box_domain_forces`` 算本地部分和，合并后**单次** ``(3·natom)``
//:     allreduce；
//:   - ``F_lr`` 走 ``CpuCalculationContext::box_hamiltonian_forces_lr``（内部 ``calc_form_factor_force``
//:     逐物种 allreduce）；
//:   - ``F_ewald`` 走 ``CpuCalculationContext::box_hamiltonian_forces_ewald``（内部单次 allreduce）。
//: ``band_weights`` 长 = 参与力计算的带数（前若干行 ψ；空/零权重时 F_sr/F_kb 为 0 而长程/Ewald
//: 仍按物理计算）。``force_result`` 覆盖写 ``(natom, 3)``。
BoxForceStatus calc_box_hamiltonian_forces(CpuCalculationContext& context, std::size_t ik,
                                           bool kb_spherical, const BoxHpsiLayout& layout,
                                           std::span<const double> band_weights, double alpha,
                                           std::span<double> force_result);

//: 分项调试版：同时输出 ``F_sr``/``F_kb``/``F_lr``/``F_ewald`` 四个 ``(natom, 3)`` 分量
//: （各自覆盖写；仅在测试/调试路径使用，主路径只走上面单次归约版）。
BoxForceStatus calc_box_forces_parts(
    CpuCalculationContext& context, std::size_t ik, bool kb_spherical, const BoxHpsiLayout& layout,
    std::span<const double> band_weights, double alpha, std::span<double> force_result,
    std::span<double> short_part, std::span<double> kb_part, std::span<double> long_part,
    std::span<double> ewald_part);

//: 自洽盒应力三项总装（ADR-0085 D5，threads 绑定与 MPI server 共用同一实现）：读驻留几何/
//: 盒表/KB 块/ψ/密度谱与应力 staging（``prepare_stress`` + 逐物种局域径向表），组装
//: ``σ_box = S_sr_box + S_kb_box + S_lr`` 的 Voigt 6 分量（Hartree/Bohr³，拉伸正
//: ``σ = +(1/Ω₀)∂E/∂ε``）：
//:   - ``S_sr_box``/``S_kb_box`` 由 ``box_domain_stress`` 算本地部分和，合并后**单次** 12 元
//:     allreduce（SR 6 + KB 6），KB 的对角体积项在归约结果上按全局标量加一次；
//:   - ``S_lr`` 走 ``CpuCalculationContext::box_hamiltonian_stress_lr``（逐物种
//:     ``calc_stress_local`` 同源组装，
//:     内部按 canonical 归约口径各归约一次）。
//: 不包含 canonical 保留四项（kinetic/hartree/xc/ewald）——它们在 Python 侧复用 canonical 分项
//: 原语（``stress_kinetic``/``_global_terms``）。
BoxForceStatus calc_box_hamiltonian_stress(CpuCalculationContext& context, std::size_t ik,
                                           bool kb_spherical, const BoxHpsiLayout& layout,
                                           std::span<const double> band_weights,
                                           std::span<double> stress_6);

//: 分项调试版：同时输出 ``S_sr_box``/``S_kb_box``/``S_lr`` 三个 6 分量（各自覆盖写；仅测试/调试
//: 路径使用，主路径只走上面单次归约版）。
BoxForceStatus calc_box_stress_parts(CpuCalculationContext& context, std::size_t ik,
                                     bool kb_spherical, const BoxHpsiLayout& layout,
                                     std::span<const double> band_weights,
                                     std::span<double> stress_6, std::span<double> short_part,
                                     std::span<double> kb_part, std::span<double> long_part);

} // namespace adm
