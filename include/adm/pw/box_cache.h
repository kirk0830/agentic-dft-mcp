#pragma once

#include <cstddef>
#include <span>

#include "adm/math/cubic_spline.h"

// wave-22/B2a（ADR-0056 §11 生命周期融合，ADR-0064 D6.5）：S1 物种径向样条 + S2 盒几何派生表
// 的**构建原语**（纯 free function，无 context/通信依赖 ⇒ 可独立单测；驻留与生命周期归
// `CpuCalculationContext::prepare_box_cache`）。
//
// 分类（ADR-0056 §11 第 3 条 + ADR-0064 D6）：
//   - **S1 物种径向**（仅赝势/物种表变更失效，positions 移动不失效）：β 族（`CubicSpline1D`
//     向量值，r[0] = 0 首点按 l'Hôpital β(0) = f'(0)）与 v_sr 族（`V_loc,κ(r)·m_κ(r)`，
//     **不是** erf 分离）。
//   - **S2 盒几何派生**（positions/几何指纹失效）：β·Y 盒表（uniform 每盒 / spherical 每物种）、
//     v_sr 盒表、上盒 stencil（`adm/pw/grid_interpolate.h::build_interpolation_stencil`）。
//   - **S3 act 场（ψ）永不缓存**（不在本头）。
//
// 复用（机制 G，禁第二套）：样条 = `CubicSpline1D`（唯一实现，NOT_A_KNOT 口径；r[0]=0 的
// l'Hôpital 首点口径见 `adm/pw/box_cache.cpp` 的 `build_*_radial_spline`——C++ 侧唯一实现）；
// 球谐 = `calc_spherical_harmonic`（唯一实现）；stencil = `build_interpolation_stencil`
// （与 W2 evaluate 共享 Hermite 基）；mask 径向采样 = Python `atom_box.build_mask`（setup
// 特征值问题一次，本头只消费其径向表）。
namespace adm {

// S1 β 径向样条：`nodes` = 径向网格 r（Bohr，nmesh，须长度 ≥ 4 且严格递增）；`radial` =
// `channel_count·nmesh` 的 `r·β(r)` 原样串联（pwproj_radial 口径）；`channel_count ≥ 1`。
// 返回向量值 `CubicSpline1D`（`vector_valued`，NOT_A_KNOT；通道序 = 表通道序）。
//   - r[0] > 0：`β(r_i) = f(r_i)/r_i`（逐位同既有两轨）；
//   - r[0] = 0（ONCV/PseudoDojo 合法网格）：l'Hôpital `β(0) = lim f/r = f'(0)`——首点取
//     同节点同边界条件的 f 表样条的端点线性外推语义 `f'(0) = f(0) − f(−1)`（R7 已落
//     双轨同口径；本函数是 C++ 侧唯一实现，续接 `box_kernels.cpp` 的 B6 重写）。
// 显式拒绝（std::invalid_argument）：节点数 < 4 / 非严格递增 / 通道数 < 1 / radial 长不符。
CubicSpline1D build_beta_radial_spline(std::span<const double> nodes,
                                       std::span<const double> radial,
                                       std::size_t channel_count);

// S1 v_sr 径向样条：`v_sr,κ(r) := V_loc,κ(r)·m_κ(r)`（Wang mask 乘积，非 erf 范围分离）。
// `local_nodes`/`local_values` = V_loc 径向表（裸 Hartree 原样表，与 pwproj 网格同尺）；
// `mask_nodes`/`mask_values` = Wang mask 径向表（`build_mask` 产物）；`cutoff_radius` = rc
// （Bohr）。节点值 = `local_values[i] · (local_nodes[i] ≤ rc ? mask_spline(local_nodes[i]) : 0)`；
// 返回 NOT_A_KNOT 样条（节点 = local_nodes）。m(r > rc) **严格 0**（r ≤ rc 的截断口径同
// B1 `calc_local_grid_mask`）；mask 样条在 mask 网格首节点以下的线性外推与
// `CubicSpline1D` 一致（确定性）。
// 显式拒绝：两表长度不符 / 节点数 < 4 / 非严格递增 / rc 非有限或 ≤ 0。
CubicSpline1D build_short_radial_spline(std::span<const double> local_nodes,
                                      std::span<const double> local_values,
                                      std::span<const double> mask_nodes,
                                      std::span<const double> mask_values,
                                      double cutoff_radius);

// β·Y 表行数 `Σ_通道 (2·l_通道 + 1)`（通道序 = pwproj/样条通道序；l 非负校验在
// `calc_beta_y_table` 做）。空通道表返回 0。
std::size_t beta_y_row_count(std::span<const int> channel_angular) noexcept;

// kb β·Y 表（S2）：`beta_spline` 在 `radii` 逐通道求值 × 实球谐 `calc_spherical_harmonic`
// 于 `unit`（(npoint, 3) 行主序单位方向；零向量 ⇒ l≥1 取 0、l=0 取各向同性常数，沿既有核
// 契约）。`channel_angular` 逐通道 l（长度 = 样条通道数；序 = 表通道序，即 l 升序、ζ 升序）。
// `values` 行主序 `(nrows, npoint)` 调用方分配：行序 = 通道序 → m = −l..+l 升序（与
// `adm.scf.box_local_grid` 的通道列序口径一致）。
// 显式拒绝：尺寸不符 / 通道数不符 / l < 0（std::invalid_argument）。
void calc_beta_y_table(const CubicSpline1D& beta_spline, std::span<const int> channel_angular,
                       std::span<const double> radii, std::span<const double> unit,
                       std::span<double> values);

// β·Y 的 Cartesian 梯度表（S2，C20 盒 KB 力位置导数核 b 的 `u` 行表；setup 一次）：
// ∇(β(r)·Y_lm(r̂)) 在球格点 `radii`/`unit`（(npoint,3) 行主序单位方向）上逐行求值。
// `values` 行主序 `(3·nrows, npoint)` 调用方分配：行序 = 3·table_row + component（component
// 0/1/2 = x/y/z；table_row 序与 `calc_beta_y_table` 完全相同：通道序 → m=−l..+l）。与
// `calc_beta_y_table` 同口径的显式拒绝（尺寸/通道数/l<0）；零半径点梯度置 0（退化，球格点
// 不含 r=0 节点）。
void calc_beta_y_gradient(const CubicSpline1D& beta_spline,
                                std::span<const int> channel_angular,
                                std::span<const double> radii, std::span<const double> unit,
                                std::span<double> values);

// v_sr 盒表（S2）：v_sr 样条在盒点半径 `radii` 求值；`radii[i] > cutoff_radius`（或非有限）
// 严格取 0（与 S1 节点截断口径一致）。`values` 长 = radii 长，调用方分配。
void calc_short_box_table(const CubicSpline1D& short_spline, double cutoff_radius,
                        std::span<const double> radii, std::span<double> values);

// v̂_sr,κ(q) 径向傅里叶变换（wave-22/B2b；长程局域势 V_lr 装配的 setup 求积）：
//   v̂_sr,κ(q) = 4π ∫₀^{rc} v_sr,κ(r)·sinc(q·r)·r² dr，sinc(x) = sin(x)/x（sinc(0) = 1）。
// 消费 B2a S1 v_sr 样条（`short_spline` 单通道 NOT_A_KNOT 口径；`nodes` = 其节点表，与样条
// 同长同序，即 `pwproj_grid_radius(κ)`）；积分上界 = `min(cutoff_radius, nodes.back())`，
// 按样条节点分面板（首节点 > 0 时首面板 [0, nodes[0]] 走样条线性外推；rc 落在节点之间时末面板
// 裁到 rc），**每面板 8 点 Gauss–Legendre**（分段三次样条 × 光滑 sinc 的 8 阶求积，逐 q 独立
// ⇒ 结果与 rank 数/调用顺序逐位无关）。`q_values` 长 = `values` 长（调用方分配，通常为密度
// 网格 |G| 去重值）。
// 显式拒绝（std::invalid_argument）：样条非单通道 / `nodes` 长与样条节点数不符 / 节点数 < 4 /
// `cutoff_radius` 非有限或 ≤ 0 / `values` 长 ≠ `q_values` 长。
void calc_short_radial_fourier(const CubicSpline1D& short_spline, std::span<const double> nodes,
                               double cutoff_radius, std::span<const double> q_values,
                               std::span<double> values);

// 盒自有格点坐标（唯一实现，镜像 B1 `box_local_grid._local_deltas`）：`deltas[(i·ny + j)·nz + k]`
// = `origin + (i·hx, j·hy, k·hz) − center`（盒内 C-order，z 最快；`shape` = (nx,ny,nz)）。
// `deltas` 长 = 3·prod(shape)，调用方分配。显式拒绝：形状/长度不符。
void calc_local_grid_displacements(std::span<const double> origin,
                                   std::span<const double> spacing,
                                   std::span<const std::size_t> shape,
                                   std::span<const double> center,
                                   std::span<double> deltas);

// 位移 → 半径 `|δ|`（Bohr）与单位方向 `δ/|δ|`（零向量给零方向）。
// `deltas` 长 = 3·npoint；`radii` 长 = npoint；`unit` 长 = 3·npoint（调用方分配）。
void calc_displacement_radii_unit(std::span<const double> deltas, std::span<double> radii,
                                  std::span<double> unit);

} // namespace adm
