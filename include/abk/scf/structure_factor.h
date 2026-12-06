#pragma once

#include <complex>
#include <span>

// ADR-0013 分层的 scf 层：离子结构因子 S(G) 的 G 空间逐系数内核。
// 与 potential.h 的 elementwise 内核同类：**不做通信、不做 FFT**，只消费本 rank 球内局部 G
// （T003 本地系数序，由 wave-3/04 的 calc_g_squared_kinetic 产出的 g_cart 提供）与调用方给出的
// 原子位置。对应 Python `abk.scf.potential.calc_structure_factor`（ADR-0017：先 Python
// 验证再下沉）。
//
// 为什么单独成头而不并入 potential.h：S(G) 是几何量（只依赖原子位置与 G），与 Hartree/XC 的场
// 计算没有共享不变量；独立头避免两处并发改动互相耦合（ADR-0013 目录即语义）。
//
// 单位（RULES §5 原子单位）：atom_positions 为笛卡尔坐标 Bohr，g_cart 为 Bohr⁻¹，故相位
// G·R 无量纲、S(G) 无量纲。

namespace abk {

// 结构因子 S(G) = Σ_a w_a exp(−i G·R_a)（**离子位置**；w_a 默认 1 即单位权重，不乘电荷 Z）。
//
// 约定（与 Python 逐字一致，也是本仓库倒空间约定 ρ(G) = (1/Ω)∫ρ e^{−iG·r} 的伙伴）：
//   相位 = −G·R_a（**负号**，e^{−iG·R}）；G=0 处 S(0) = Σ_a w_a（实数，虚部 0；
//   单位权重时即 natom）。|S(G)| ≤ Σ_a |w_a| 恒成立；多原子求和顺序不影响结果（仅浮点舍入级差异）。
//
// 逐本地 G（ig = 0..ng−1，局部系数序）：
//   acc = 0 + 0i
//   for a = 0..natom−1: acc += w_a · exp(i · (−(g_cart[ig]·R_a)))
//   structure_factor[ig] = acc
// 内层对原子标量累加，**不物化 (ng, natom) 相位矩阵**（Python 的 `g_cart @ positions.T` 是
// (npt, natom) 临时数组）；本实现额外内存 O(1)，输出之外不分配（ADR-0019：GPU 后置时
// 逐 G 天然并行，内层对原子求和是 reduction）。
//
// 参数：
//   g_cart            本 rank 球内倒格矢，**行主序 [ng*3]**（Bohr⁻¹；wave-3/04 的输出）。
//   atom_positions    原子位置，**行主序 [natom*3]**（笛卡尔 Bohr），由调用方从结构/cell 构造；
//                     本内核不读 UPF、不建结构。
//   structure_factor  输出 [ng] complex128（无量纲），调用方预分配并跨调用复用。
//   weights           语义为 w_a 的逐原子权重 [natom]（无量纲），**默认空 span = 单位权重**
//                     （既有 3 参调用逐位不变）；非空时须恰好 natom 个（debug 断言）。
//                     用途：per-species mask（S_κ）、自旋 ζ_a、Ewald 电荷
//                     Z_a（MS-02，纯内核加法）。
//
// 不变量（debug 断言）：g_cart.size() 与 atom_positions.size() 均为 3 的整数倍，
// structure_factor.size() == g_cart.size() / 3，weights 为空或 size() == natom。
// natom 由 atom_positions.size()/3 推出。
//
// **无 comm 参数**：各 rank 只算自己球内的 G，编译期即保证无通信（任意 P，含 ng == 0 的空本地集）；
// weights 是全 natom 向量，各 rank 只读自己 G 行需要对原子求和的分量，同样无通信。
void calc_structure_factor(std::span<const double> g_cart, std::span<const double> atom_positions,
                           std::span<std::complex<double>> structure_factor,
                           std::span<const double> weights = {});

} // namespace abk
