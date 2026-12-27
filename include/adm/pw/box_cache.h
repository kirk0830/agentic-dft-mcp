#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "adm/math/cubic_spline.h"

// wave-22/B2a（ADR-0056 §11 生命周期融合，ADR-0064 D6.5）：S1 物种径向样条 + S2 盒几何派生表
// 的**构建原语**（纯 free function，无 context/通信依赖 ⇒ 可独立单测；驻留与生命周期归
// `CpuCalculationContext::prepare_box_cache`）。
//
// 分类（ADR-0056 §11 第 3 条 + ADR-0064 D6）：
//   - **S1 物种径向**（仅赝势/物种表变更失效，positions 移动不失效）：投影子族（wave-38/
//     RS-C1，ADR-0084 D1：Wang 带限投影子径向样条 `g = w_m'·m`，`w_m = β/m` → 径向球 Bessel
//     FT → 带限 `|q|<2η/r_c` → 逆 FT，见 `build_masked_projector_spline`；其 β 输入由
//     `build_beta_radial_spline` 构造，r[0] = 0 首点按 l'Hôpital β(0) = f'(0)）与 v_sr 族
//     （`v_sr,κ(r) = V_loc,κ(r) − (m*V_loc,κ)(r)` mask 卷积分离 / `V_loc,κ(r) + Z_κ erf(β r)/r`
//     erf 分离，方法显式分派；旧裸 `V_loc·m` 公式 superseded by ADR-0087 增补 A2）。
//   - **S2 盒几何派生**（positions/几何指纹失效）：投影子·Y 盒表（数据面名 `box_beta_y_*`；
//     uniform 每盒 / spherical 每物种，content = `g(r)·Y_lm(r̂)`，r > rc 严格 0）、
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

// S1 v_sr 径向样条构建参数（ADR-0087 增补 A2 / U1：`method` 显式分派，旧裸 `V_loc·m` 公式
// 已原位删除）。单位：Bohr / Ha（库仑常数 1）。
//   - method="mask"（修复版 Wang mask 卷积分离）：`v_sr,κ(r) = V_loc,κ(r) − (m*V_loc,κ)(r)`，
//     mask `m` 唯一来源 = 调用方传入的 `mask_nodes/mask_values`（Python `build_mask` 产物，
//     积分归一 `∫m d³r = 1`；**不是** 窗口函数），`rc_mask` = mask 支撑/短程截断 r_c。
//     `v_sr(r > rc_mask)` **严格 0**（壳层定理：库仑尾在 r ≥ r_c 严格抵消）。
//   - method="erf"（别名 "erfc" 于入口归一为 "erf"）：`v_sr,κ(r) = V_loc,κ(r) + Z_κ·erf(β_er·r)/r`
//     （远场 `−Z_κ·erfc(β_er·r)/r`），`z_valence` = 物种价电荷 `Z_κ`（与 `calc_vloc` 同源），
//     `beta_er`（Bohr⁻¹）、`rmax_sr`（Bohr，短程截断）。r→0 用解析极限
//     `V_loc(0) + 2 Z_κ β_er/√π`（`r < 1e-5`）；超出 V_loc 表网格按库仑尾 `−Z_κ/r` 外推。
// 两方法共用的样条节点网格 = 均匀 `sr` 网格 `r_i = i·sr_dr`（含 r = 0），覆盖到有效截断
// `r_cut_sr`（mask: rc_mask；erf: rmax_sr），返回节点表与节点值供 `calc_short_radial_fourier`
// 与盒表逐位同源消费；`r_i > r_cut_sr` 的节点值严格 0。
// 边界残余门：`tol_boundary > 0` 时 `max_{r∈[0.97·r_cut_sr, r_cut_sr]} |v_sr(r)| > tol_boundary`
// 抛 `std::invalid_argument`（消息含实测残余值与「增大 rc / 增大 rmax_sr 或 beta_er」建议）；
// `tol_boundary ≤ 0` 只回报诊断不设门。
struct ShortRadialSpec {
    std::string method = "mask";  // "mask" | "erf"
    double z_valence = 0.0;       // erf 用：物种价电荷 Z_κ（不参与 mask 公式）
    double rc_mask = 4.0;         // mask 用：mask 支撑/短程截断 r_c（Bohr）
    double rmax_sr = 20.0;        // erf 用：短程上限 rmax_sr（Bohr）
    double beta_er = 0.5;         // erf 用：β_er（Bohr⁻¹）
    double tol_boundary = 0.0;    // Ha；≤ 0 ⇒ 不设门（仅诊断回报）
    double sr_dr = 0.02;          // 均匀 sr 节点步长（Bohr）
};

// 统一 `v_sr` 构建结果（样条 + 节点 + 节点值 + 边界残余诊断）。
struct ShortRadialResult {
    CubicSpline1D spline;          // NOT_A_KNOT 单通道样条（节点 = `nodes`）
    std::vector<double> nodes;     // 均匀 sr 网格（Bohr；含 r = 0）
    std::vector<double> values;    // 节点上的 v_sr（Ha；`r > cutoff_radius` 严格 0）
    double cutoff_radius = 0.0;    // 有效截断 r_cut_sr（Bohr）
    double boundary_max = 0.0;     // max_{r∈[0.97·r_cut_sr, r_cut_sr]} |v_sr(r)|（Ha）
};

// 统一 `v_sr` 径向样条构建器（C++ 侧唯一实现；`prepare_box_cache` 与 `prepare_vloc_lr` 共用）。
// `local_nodes`/`local_values` = V_loc 径向表（裸 Hartree 原样表）；`mask_nodes`/`mask_values`
// = mask 径向表（仅 method="mask" 消费，erf 可传空）。显式拒绝（std::invalid_argument）：
// 非法 method / 两表长度不符 / 节点数 < 4 / 非严格递增 / 截断半径与 sr_dr 非有限或 ≤ 0 /
// 边界残余超 tol_boundary。
ShortRadialResult build_short_radial_spline(std::span<const double> local_nodes,
                                            std::span<const double> local_values,
                                            std::span<const double> mask_nodes,
                                            std::span<const double> mask_values,
                                            const ShortRadialSpec& spec);

// S1 掩模带限投影子径向样条（Wang PRB 64, 201107(R) Eq.3-4；ADR-0084 D1 投影子式）：
// 对每个 β 通道（l,ζ）三步构造 `g(r) := w_m'(r)·m(r)`：
//   1) 实空间除：`w_m(r) = β(r)/m(r)`（r ≤ r_0；`r_0` = UPF `PP_BETA` 原生 `cutoff_radius`
//      （显式传入 `beta_support_radii`），`r > r_0` 置 0；显式要求 `cutoff_radius > r_0`，
//      否则 `std::invalid_argument`）；
//   2) 径向球 Bessel FT → 带限 → 逆 FT：`w_m'(r) = IFT_{|q|<q_max}[FT_r(w_m)]`，
//      `q_max = 2·eta/cutoff_radius`（η = mask 表参数 q_c·r_c）；正向复合 8 点 GL（面板边界 =
//      β 节点 ∪ mask 节点 ∪ {0, r_0}）、反向 16 面板复合 8 点 GL 于 [0, q_max]、逆变换含
//      (2/π) 归一（无 sqrt(2/π)），j_l = `calc_spherical_bessel`（唯一实现）；
//   3) 实空间乘：`g(r) = w_m'(r)·m(r)`（节点 `{0} ∪ mask_nodes`；`r > r_c` 的严格 0 由
//      `calc_beta_y_table` / `calc_beta_y_gradient` 的 `cutoff_radius` 截断施加）。
// `beta_spline` = S1 β 径向样条（`build_beta_radial_spline` 产物，通道序同 `channel_angular`）；
// `beta_nodes` = `pwproj_grid_radius`；`beta_radial` = `pwproj_radial` 原样 `r·β` 通道串联表
// （通道数 × 节点数）；`beta_support_radii` = 逐通道支撑半径 r_0（长 = 通道数，通道序 = 样条
// 通道序；取自 UPF `PP_BETA` 原生 `cutoff_radius`，显式传入、禁由网格非零扫描推导）；
// `mask_nodes`/`mask_values` = Wang mask 径向表（`build_mask` 产物）。
// 返回节点 = `{0} ∪ mask_nodes` 的逐通道向量值 NOT_A_KNOT 样条（通道序不变）。
// 显式拒绝：节点/表长/通道数不符 / 节点非法 / `cutoff_radius` 或 mask 参数 η 非有限或 ≤ 0 /
// β 通道全零 / `beta_support_radii` 长度不符或非有限非正 / `cutoff_radius ≤ r_0` /
// 被积区间 mask ≤ 0。
CubicSpline1D build_masked_projector_spline(const CubicSpline1D& beta_spline,
                                            std::span<const int> channel_angular,
                                            std::span<const double> beta_nodes,
                                            std::span<const double> beta_radial,
                                            std::span<const double> beta_support_radii,
                                            std::span<const double> mask_nodes,
                                            std::span<const double> mask_values,
                                            double cutoff_radius, double mask_parameter);

// β·Y 表行数 `Σ_通道 (2·l_通道 + 1)`（通道序 = pwproj/样条通道序；l 非负校验在
// `calc_beta_y_table` 做）。空通道表返回 0。
std::size_t beta_y_row_count(std::span<const int> channel_angular) noexcept;

// kb 投影子表（S2，数据面名沿用 `box_beta_y_*`；语义 = Wang 带限投影子
// `g(r)·Y_lm(r̂)`，`g` = `build_masked_projector_spline` 产物）：`radial_spline` 在 `radii`
// 逐通道求值 × 实球谐 `calc_spherical_harmonic` 于 `unit`（(npoint, 3) 行主序单位方向；零向量
// ⇒ l≥1 取 0、l=0 取各向同性常数，沿既有核契约）；`radii[i] > cutoff_radius`（或非有限）严格
// 取 0（`r > r_c` 紧支撑截断——`g` 在 mask 节点外不参与）。`channel_angular` 逐通道 l（长度 =
// 样条通道数；序 = 表通道序，即 l 升序、ζ 升序）。`values` 行主序 `(nrows, npoint)` 调用方
// 分配：行序 = 通道序 → m = −l..+l 升序（与 `adm.scf.box_local_grid` 的通道列序口径一致）。
// 显式拒绝：尺寸不符 / 通道数不符 / l < 0 / cutoff_radius 非有限或 ≤ 0（std::invalid_argument）。
void calc_beta_y_table(const CubicSpline1D& radial_spline, std::span<const int> channel_angular,
                       double cutoff_radius, std::span<const double> radii,
                       std::span<const double> unit, std::span<double> values);

// 投影子表 `g(r)·Y_lm(r̂)` 的 Cartesian 梯度表（S2，C20 盒 KB 力位置导数核 b 的 `u` 行表；
// setup 一次）：∇(g(r)·Y_lm(r̂)) 在球格点 `radii`/`unit`（(npoint,3) 行主序单位方向）上逐行
// 求值。`values` 行主序 `(3·nrows, npoint)` 调用方分配：行序 = 3·table_row + component
// （component 0/1/2 = x/y/z；table_row 序与 `calc_beta_y_table` 完全相同：通道序 → m=−l..+l）。
// 与 `calc_beta_y_table` 同口径的显式拒绝（尺寸/通道数/l<0/cutoff_radius）；零半径点与
// `r > cutoff_radius`（或非有限）点梯度置 0。
void calc_beta_y_gradient(const CubicSpline1D& radial_spline,
                          std::span<const int> channel_angular, double cutoff_radius,
                          std::span<const double> radii, std::span<const double> unit,
                          std::span<double> values);

// v_sr 盒表（S2）：v_sr 样条在盒点半径 `radii` 求值；`radii[i] > cutoff_radius`（或非有限）
// 严格取 0（与 S1 节点截断口径一致）。`values` 长 = radii 长，调用方分配。
void calc_short_box_table(const CubicSpline1D& short_spline, double cutoff_radius,
                        std::span<const double> radii, std::span<double> values);

// v_sr 盒点空间梯度表（S2，ADR-0085 D4）：`∇_r v_sr(r_p) = (dv_sr/dr)(r_p) · unit_p`，径向
// 导数取 S1 `v_sr` 样条的解析一阶导（`CubicSpline1D::evaluate_derivative_batch`，禁有限差分
// 近似）。`radii` 长 = npoint；`unit` 长 = 3·npoint（(npoint,3) 行主序单位方向，同
// `calc_displacement_radii_unit` 输出；零半径点 unit 为零向量 ⇒ 梯度严格 0）；`radii[p] >
// cutoff_radius`（即 `!(radii[p] <= cutoff_radius)`）或非有限半径严格取 0（与
// `calc_short_box_table` 同一截断条件）。输出布局 = 扁平 **`(npoint, 3)` C-order 点主序**：
// `gradient[3·p + component]`（component 0/1/2 = x/y/z；与 `calc_beta_y_gradient` 的
// `(3·nrows, npoint)` 布局不同）。`gradient` 长 = 3·npoint，调用方分配。
// 显式拒绝（std::invalid_argument）：尺寸不符。
void calc_short_gradient_table(const CubicSpline1D& short_spline, double cutoff_radius,
                                   std::span<const double> radii, std::span<const double> unit,
                                   std::span<double> gradient);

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

// 通用径向 f(r) 样条的倒空间形式因子 |G|²-导数（ADR-0085 D5，算符中立）：
//   (4π)∫₀^{rc} r² f(r) j₀(‖G‖r)dr 对 ‖G‖² 的导数 = −(1/(2‖G‖))·(4π)∫₀^{rc} r³ f(r) j₁(‖G‖r)dr
// 与 `calc_short_radial_fourier` 完全同一面板/上界/8 点 Gauss–Legendre 口径（同一径向插值唯一
// 实现）。`q_values` 长 = `values` 长（调用方分配）；‖G‖ = 0 处置 0（j₁(0)/G 有限极限与通量权重
// 的 G_iG_j 均不取该点）。显式拒绝：尺寸不符 / 样条非单通道 / nodes 不符 / rc 非法。
void radial_fourier_derivative(const CubicSpline1D& radial_spline,
                                         std::span<const double> nodes, double cutoff_radius,
                                         std::span<const double> q_values,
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
