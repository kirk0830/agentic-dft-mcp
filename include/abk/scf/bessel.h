#pragma once

#include <span>

// ADR-0013 分层的 scf 层数学 helper：球 Bessel 函数 j_l 与径向（球 Bessel）变换。
// 对应 Python `abk.scf.bessel`（ADR-0017：先 Python 验证再下沉；ADR-0022 决策 1 保留本仓库的
// **离散求和**变换契约，不吸收隔壁的 Hankel 连续积分约定）。
//
// 为什么独立成头：这两个函数是纯数学量（无量纲 j_l 与一次离散求和），不共享 potential.h /
// structure_factor.h 的任何不变量（后者消费 G 空间系数与原子位置），独立头避免并发改动耦合。
//
// 单位（RULES §5 原子单位）：grid_radius 为 Bohr，g_norm 为 Bohr⁻¹，故自变量 q·r 无量纲、
// j_l 无量纲；变换输出的单位由调用方折入的 integrand 决定，本层不做任何换算。

namespace abk {

// 球 Bessel 函数 j_l(argument)（第一类，整数阶 l ≥ 0），纯标量求值、无分配、无通信。
//
// 分支策略（ADR-0022 决策 2 移植的受控策略，通用 l，稳定性受控）：
//   - argument == 0：解析极限——l == 0 取 1，l > 0 取 0（不产生 NaN/inf）。
//   - argument < l（**l > x 的不稳定区**）：幂级数
//         j_l(x) = x^l/(2l+1)!! · Σ_k (−1)^k x^{2k} / (2^k k! (2l+2k+1)!!)
//     首项 x^l/(2l+1)!! 用连乘算（避阶乘溢出），逐项比 summand_k/summand_{k−1} =
//     −x²/(2k(2l+2k+1))， 终止判据 |summand| ≤ 1e-17·|sum|（相对阈值，相对机器精度留一倍余量）。
//   - argument >= l（**向上递推稳定区**）：j₀ = sin x/x、j₁ = (j₀ − cos x)/x 解析，
//     l ≥ 2 用 j_l = (2l−1)/x·j_{l−1} − j_{l−2} 向上递推。
//
// 稳定性理由（为什么用这个判据）：向上递推在 x ≥ l 时安全——j_{l−1}/j_l 的量级比不随 l
// 指数放大，舍入误差不放大；而 x < l 时 j_l 相对 j₀ 指数小，任何向上递推都会把舍入误差放大到
// 淹没真值，故该区改用全正项级数（直接求和，无相消放大）。**不是** Miller 向下归一化递推。
//
// 前置条件：argument ≥ 0（本仓库所有消费者给的都是 |G|·r ≥ 0）。负值不做镜像补偿，
// 调用方须自行保证非负。
double calc_spherical_bessel(int angular_momentum, double argument);

// 径向球 Bessel 变换（**本仓库离散求和契约**，与 Python `calc_radial_bessel_transform` 逐字一致）：
//
//   transform[iq] = Σ_{k=0}^{grid_size−1} integrand[k] · j_l(g_norm[iq] · grid_radius[k])
//
// 关键约定（ADR-0022 决策 1）：
//   - **无 sqrt(2/π) 归一化**，也不是连续积分——UPF 径向网格自带积分权重 rab，调用方把权重
//     （以及 r 的幂次、r× 约定补偿）**折入 integrand**，本函数只做求和。
//   - 逐 q 内层对径向网格标量累加：**额外内存 O(1)**，**禁止物化 (npt, grid_size) 稠密 j_l 表**
//     （ADR-0019/0022 决策 3：N = 10000 时该表约 800 MB，超本机内存预算）。输出之外不分配。
//   - 求和序与 Python 的 `bessel @ integrand`（BLAS dot）不同，结果差在 ~1e-15 相对量级。
//   - **无 comm 参数**：各 rank 对自己的 g_norm 独立算，径向网格与 integrand 是各 rank 复制的
//     输入，编译期即保证无通信（任意 P，含 npt == 0 / grid_size == 0 的退化情形）。
//
// 参数：
//   integrand      (grid_size,) 已含积分权重与 r 因子的被积函数。
//   grid_radius    (grid_size,) 径向网格（Bohr）。参数名不用 Python 的 mesh_r / mesh_radius：
//                  命名 lint 把 ≤4 字符的段当疑似缩写，而 `mesh` 未登记（见任务回报）。
//   angular_momentum  l ≥ 0。
//   g_norm         (npt,) 自变量 q（Bohr⁻¹）。
//   transform      (npt,) 输出，调用方预分配并跨调用复用。
//
// 不变量（debug 断言）：integrand.size() == grid_radius.size()，transform.size() == g_norm.size()。
void calc_radial_bessel_transform(std::span<const double> integrand,
                                  std::span<const double> grid_radius, int angular_momentum,
                                  std::span<const double> g_norm, std::span<double> transform);

} // namespace abk
