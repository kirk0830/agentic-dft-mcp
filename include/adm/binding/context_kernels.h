#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/forces.h"
#include "adm/scf/rayleigh_ritz.h"
#include "adm/scf/stress.h"

// T010（docs/design/type-register.md）：绑定层 context_* 包装（ADR-0039 T3a）。
// 包装 = 从 CpuCalculationContext 的访问器提取**彼此独立**的 span/map/partition/comm →
// 调既有 free function 热点核 → 状态码原样透传。**无新数值、无 fusion、无新返回聚合类型**
// （F-RHO/F-MIX；ADR-0035 判定 ii：核仍取独立参数）。暖启动 RR 旁路 / psi_init 选择 /
// 残差护栏比较一律留 Python（用户 2026-12-09 裁决），本层不含任何编排逻辑。
namespace adm {

// 一次 block Davidson 本征求解（内部 = make_hpsi_applier + davidson，无暖启动编排）。
//   psi_init = wfc(ik) 借用视图（nband × ng_w(ik)）；psi_rotated = wfc_back(ik)；
//   evals → evals(ik)；apply_s 空（S = I，spsi/spsi_rotated 为 0×0）。
//   仅 OK 才交换 ping-pong（accept_wfc）；converged/niter 是 caller out（不驻留 converged，
//   Buffer<bool> 不可用）。须先 setup + prepare_eigensolve + prepare_kb。
DavidsonStatus context_eigensolve(CpuCalculationContext& context, std::size_t ik, std::size_t nband,
                                  double energy_tolerance, std::size_t max_iterations,
                                  std::size_t expansion_factor, std::size_t max_subspace,
                                  std::span<bool> converged, std::size_t& niter);

// 独立 Hψ 作用（暖启动 RR 路径与通用原语用）：coefficients = psi_borrowed，覆盖写 result。
// result 通常取 hpsi_apply() 驻留缓冲的借用视图；两者须紧凑 (nband, ng_w(ik))。
void context_hpsi(CpuCalculationContext& context, std::size_t ik, const DenseMatrix& psi_borrowed,
                  DenseMatrix& result_borrowed);

// 独立一次 Rayleigh-Ritz（暖启动判定用）：psi = wfc(ik)、hpsi = hpsi_apply()（调用方先
// context_hpsi）；psi_rotated → wfc_back(ik)、hpsi_rotated → hpsi_rotated() 驻留缓冲。
// 子空间小矩阵（nband² 量级）caller-owned；**不调 hpsi、不自动 accept**（RR 契约）。
RayleighRitzStatus context_rayleigh_ritz(CpuCalculationContext& context, std::size_t ik,
                                         std::size_t nband, std::span<double> evals_output,
                                         DenseMatrix& vcc, DenseMatrix& hcc, DenseMatrix& scc,
                                         DenseMatrix& subspace_product, std::span<double> evals_all,
                                         DenseMatrix& evecs_all,
                                         std::span<std::complex<double>> work,
                                         std::span<double> real_work);

// 纯奇偶交换（资源操作，无数值）：把 wfc_back 提升为 wfc front。
void context_accept_wfc(CpuCalculationContext& context, std::size_t ik);

// ---- T3b：rho/potential/fft 热点核驻留绑定（纯追加；无 fusion、无新数值）----
// 单 k ρ_k：输出**覆盖写**驻留 rho_grid()（核内自清零）。wfc_borrowed 通常 = wfc(ik) 的
// 前 nb_occ 行（evals 升序 ⇒ 占据带是前缀，零拷子 span）；occupation caller-owned。
// 守卫：eigensolve_ready + ik<nk + wfc_borrowed.size()==occupation.size()*ng_w(ik)。
// **不要求 kb_ready**（ρ 不消费 KB）。occupation 长度各 rank 一致由 caller 保证。
void context_rho_from_wfc(CpuCalculationContext& context, std::size_t ik,
                          std::span<const std::complex<double>> wfc_borrowed,
                          std::span<const double> occupation);

// 三势 → V(r)：全驻留无额外参数。守卫 potential_ready()。density fullmesh 布局；
// 返回后 vxc_g() 持 V(G)（供调用方/测试对照中间量）。
void context_potential_grid(CpuCalculationContext& context);

// 独立 FFT 往返原语（density 布局；field spans caller 借用，典型 rho_complex()↔rho_g()）。
// 守卫 setup_done() + field_grid.size()==nplane_local·nx·ny + field_g.size()==ng_density。
void context_grid_to_g(CpuCalculationContext& context,
                       std::span<const std::complex<double>> field_grid,
                       std::span<std::complex<double>> field_g);
void context_g_to_grid(CpuCalculationContext& context,
                       std::span<const std::complex<double>> field_g,
                       std::span<std::complex<double>> field_grid);

// ---- T3c：forces 驻留绑定（纯追加；无 fusion、无新数值）----
// 总 Hellmann-Feynman 力：提取访问器喂既有 calc_forces，ForcesStatus 原样透传。
// 守卫：setup + eigensolve_ready + kb_ready + forces_ready；occupations_by_k/kweights 长度 ==
// nk()；
//   逐 k nb_occ ≤ nband()；angular/presence outer == forces_nspecies()；
//   force_result.size() == 3·forces_natom()。
// **KB 非局域项消费全局驻留 kb_p(ik) + 逐物种耦合块 + 物种列块偏移**（25d-3a；25f-4 块化，
// kb_p 内容须已由 prepare_kb 之后的 Python push 或 context_kb_from_pwproj 填好，沿既有 context
// 调用序）。
// ρ_total 约定：调用前 Python 把累加价密度写进 rho_grid() 视图（staging 角色）。
// vxc_slab：potential_ready() ? vxc_grid() 视图 : 空 span（MISSING_VXC 由核判，包装不读
// presence）。 物种循环/mask-scatter/三处归约/Ewald 耦合/两次 FFT 全在核内；包装只刷新 per-k 驻留
// span 表， 严格零堆分配。force_result 是 caller out（(natom,3) Hartree/Bohr 覆盖写）。
ForcesStatus context_forces(CpuCalculationContext& context,
                            std::span<const std::int32_t> species_index,
                            std::span<const std::span<const int>> angular_momenta_by_species,
                            std::span<const std::uint8_t> nlcc_presence_by_species,
                            std::span<const std::span<const double>> occupations_by_k,
                            std::span<const double> kweights, double alpha,
                            std::span<double> force_result);

// ---- C20（ADR-0077 D5 步骤1）：CPU box 力装配绑定（纯追加；数值全在 calc_forces_box）----
// 与 context_forces 同形 + 盒 gather 的 G 空间场与盒 KB A/u：
//   rho_box_g   (active_rows,) 盒 gather 的 ρ(G)（density G 行序）；
//   vxc_box_g   (active_rows,) 盒 gather 的 v_xc(G)，无芯可空（有芯而空 ⇒ MISSING_VXC）；
//   kb_projection 全局 A (rank_total, n_occ) source-major；kb_gradient 全局 u (rank_total, n_occ, 3)。
// 守卫与 context_forces 相同 + Γ-only（nk()==1）；内部调 calc_g_squared_kinetic 填
// forces_g_cart()/g_squared/kinetic（与 calc_forces 同源），再调 calc_forces_box（Ewald 逐位
// 同 canonical）。box 策略的阶段 A/盒守卫留 Python（违例指路 canonical）。
ForcesStatus context_forces_box(
    CpuCalculationContext& context, std::span<const std::int32_t> species_index,
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::uint8_t> nlcc_presence_by_species,
    std::span<const std::span<const double>> occupations_by_k, std::span<const double> kweights,
    double alpha, std::span<const std::complex<double>> rho_box_g,
    std::span<const std::complex<double>> vxc_box_g,
    std::span<const std::complex<double>> kb_projection,
    std::span<const std::complex<double>> kb_gradient, std::span<double> force_result);

// ---- T3c-4b：stress 驻留绑定（纯追加；无 fusion、无新数值、无 k 循环）----
// 七个解析应力分项各一个原语：从 CpuCalculationContext 取**彼此独立**的 span →
// 调 include/adm/scf/stress.h 的既有 free function（数值核零改）→ StressStatus 原样透传。
// 逐 k 项（动能/非局域）由调用方按 ik 逐点调用；**k 加权求和留 Python**（calc_stress_total
// 是 thin accumulator，BL-stress-analytic-06 裁决），本层不含任何 k 编排。
//
// 共同守卫：setup + eigensolve + kb + forces + stress（prepare_stress）已完成；stress_6 长 6。
// 大场（G 球/结构因子/v_xc(G)/Ewald 表/pair 列表）全驻留、内容由 Python 非热点原语填
// （T010 口径：scope 只 own 存储），跨界只有 6 分量。
//
// 逐 k 动能项：occupation = f_nk（长度 nb_occ ≤ nband）；psi 取 wfc(ik) 前 nb_occ 行，
// g_shifted(ik) 驻留；weights scratch 驻留。
StressStatus context_stress_kinetic(CpuCalculationContext& context, std::size_t ik,
                                    std::span<const double> occupation, std::span<double> stress_6);

// 逐 k 非局域（NCPP）项：becp = ⟨n|β⟩ (nb_occ, rank_κ) 是**调用方给的全局量**
// （Python 由驻留 wfc 与 kb_p 收缩得到；核不重算 hpsi_kb）；positions 取 `kappa` 物种的
// E 组 staging；**径向表显式入参**（beta_radial/grid_radius/grid_weights）——threads 绑定与
// MPI dispatch（25e-1b）均传 F 组（pwproj）视图（单核双源入参收敛）。
// **耦合块单核双源（25f-4 / ADR-0055 D2，显式入参）**：`channel_coupling` 传物种 kappa 的
// `(rank_κ, rank_κ)` 耦合块——threads 绑定与 MPI dispatch（25e-1b）均传驻留逐物种耦合块
// `kb_c_block(kappa)`；E 组耦合槽 25e-3b 已删。
// 禁第二套应力核。`kappa` 缺省 0 = 单物种退化（既有调用逐字不变）。
StressStatus context_stress_nonlocal(
    CpuCalculationContext& context, std::size_t ik, std::span<const double> occupation,
    std::span<const int> angular_momenta, std::span<const std::complex<double>> kb_overlap,
    std::span<const double> channel_coupling, std::span<const double> beta_radial,
    std::span<const double> grid_radius, std::span<const double> grid_weights,
    std::span<double> stress_6, std::size_t kappa = 0);

// Hartree 项：ρ(G) 取 rho_g() 驻留、G 球与 |G|² 取 stress staging；hartree_energy 是 E_H
// （Hartree，含 G=0 的零点约定由调用方保证，核只跳 |G|² > 0 的流量项）。
StressStatus context_stress_hartree(CpuCalculationContext& context, double hartree_energy,
                                    std::span<double> stress_6);

// XC（LDA）项：v_xc(r) 取 potential 组 vxc_grid() 驻留（须 prepare_potential）、ρ_val(r) 取
// rho_grid()；exchange_correlation_energy 是 E_xc（与两块 slab 同一胞）。
StressStatus context_stress_xc(CpuCalculationContext& context, double exchange_correlation_energy,
                               std::span<double> stress_6);

// 局域赝势项：local_energy 是 E_loc,κ（含该物种 G=0 的 α_Z,κ 分量——**逐物种**给，喂总 E_loc
// 会让对角被放大 nspecies 倍）；S_κ(G)/V_loc,κ(r)/Z_κ 取 `kappa` 物种的 staging；**网格显式
// 入参**（threads 传 F 组、MPI 传 D 组；25d-3b 单核双源分轨）。`kappa` 缺省 0 = 单物种退化。
StressStatus context_stress_local(CpuCalculationContext& context, double local_energy,
                                  std::span<const double> grid_radius,
                                  std::span<const double> grid_weights, std::span<double> stress_6,
                                  std::size_t kappa = 0);

// NLCC 芯密度项（实验性）：v_xc(G) 取 stress staging（Python 一次 FFT 填入，**不是** potential
// 组组装后的总 V(G)）；nlcc_energy 是 E_cc,κ；S_κ(G)/ρ_c,κ(r) 取 `kappa` 物种的 staging；**网格
// 显式入参**（threads 传 F 组、MPI 传 D 组；25d-3b 单核双源分轨）。`kappa` 缺省 0 = 单物种退化。
StressStatus context_stress_nlcc(CpuCalculationContext& context, double nlcc_energy,
                                 std::span<const double> grid_radius,
                                 std::span<const double> grid_weights, std::span<double> stress_6,
                                 std::size_t kappa = 0);

// ---- C21（ADR-0077 D5 步骤2）：CPU box 应力 part1-only 纯场注入胶水（两薄变体）----
// stress.cpp 七核/总装**零改**：既有核的场已是入参（calc_stress_local rho_g /
// calc_stress_nlcc vxc_g），本层只把 context 驻留槽换成盒 gather 场（density G 行序，
// 长度 = ng_density）：
//   context_stress_local_box：rho_box_g 替 context.rho_g() 调用 calc_stress_local（零改）；
//   context_stress_nlcc_box ：vxc_box_g 替 context.stress_vxc_g() 调用 calc_stress_nlcc（零改）。
// 能量标量（local_energy / nlcc_energy）与 canonical 同源（reference energy_terms /
// _nlcc_energy），box 只换通量场（差 O(εq) 求积误差），**禁第二套能量**。
// **硬门**：注入 canonical 场（rho_g() / stress_vxc_g()）时输出与 context_stress_local /
// context_stress_nlcc 逐位相等。`kappa` 缺省 0 = 单物种退化。
StressStatus context_stress_local_box(CpuCalculationContext& context, double local_energy,
                                      std::span<const std::complex<double>> rho_box_g,
                                      std::span<const double> grid_radius,
                                      std::span<const double> grid_weights,
                                      std::span<double> stress_6, std::size_t kappa = 0);

StressStatus context_stress_nlcc_box(CpuCalculationContext& context, double nlcc_energy,
                                     std::span<const std::complex<double>> vxc_box_g,
                                     std::span<const double> grid_radius,
                                     std::span<const double> grid_weights,
                                     std::span<double> stress_6, std::size_t kappa = 0);

// Ewald 项：α 用 prepare_stress 驻留值（参考胞选定后视为常数）；g_count/pair_count 是本 rank
// staging 表**实际填充**的条目数（G 球含 G=0 行；pair 列表已排除 r → 0），上界见
// stress_ewald_g_capacity()/stress_ewald_pair_capacity()。
StressStatus context_stress_ewald(CpuCalculationContext& context, double ewald_reciprocal_energy,
                                  double total_charge, std::size_t g_count, std::size_t pair_count,
                                  std::span<double> stress_6);

// ---- 18f：自旋 / GGA 的 XC 应力三项（纯追加；公式零改，只做搬参）----------------------
// 契约见 include/adm/scf/stress.h（calc_stress_xc_spin / calc_stress_flux_spin /
// calc_stress_gga_flux）。驻留态**不需要**自旋/GGA 场：per-channel 势/密度/通量/梯度都是
// **调用方给的实空间 slab**（与 Python 参考 stress_xc_spin.py 同形），本层只借 span 调既有
// free function。维度取本 rank 的 density slab 长度（与 vxc_grid()/rho_grid() 同长）。
//
// `vxc_spin` / `rho_spin`：行主序 `[up, down]`（各 `slab_count` 长，共 `2·slab_count`），
// 即 channel-major 打包（Python 侧 `(npt, 2)` 的 C-order 转置即此序）。
StressStatus context_stress_xc_spin(CpuCalculationContext& context,
                                    double exchange_correlation_energy,
                                    std::span<const double> vxc_spin,
                                    std::span<const double> rho_spin, std::span<double> stress_6);

// `flux` / `gradient`：行主序 `[x, y, z]`（共 `3·slab_count`）；A = 2·vsigma·∇ρ 已由势管线
// 算好（本层不重算 vsigma）。
StressStatus context_stress_gga_flux(CpuCalculationContext& context, std::span<const double> flux,
                                     std::span<const double> gradient, std::span<double> stress_6);

// `flux` / `gradient`：行主序 `[up_x, up_y, up_z, down_x, down_y, down_z]`（共 `6·slab_count`）。
StressStatus context_stress_flux_spin(CpuCalculationContext& context, std::span<const double> flux,
                                      std::span<const double> gradient, std::span<double> stress_6);

// ---- wave-14/25c-1：pwproj 投影（⟨G|f⟩ 组装核，ADR-0052 D5/D7）驻留绑定（纯追加）----
// 消费驻留 `g_shifted(ik)`（**G+k**）+ `positions()`（原子位置）+ F 组 per-species 径向
// staging → 调既有 `calc_pwproj`（数值核零改：零分配、无通信、列序 (l,ζ)→m→atom）→
// **覆盖写** `pwproj_p(ik)`（(ng_w(ik), pwproj_column_total()) 行主序）。无 fusion、无新数值。
//
// 逐物种通道族写 pwproj_p 的**列块**（块长 `pwproj_columns(kappa)`，块序 = kappa 升序，块内
// 行仍跨全 G 球）；单物种时直接写 pwproj_p（不经中转），多物种经 F 组 block scratch 中转。
// scratch 取自 context 的 F 组定尺缓冲（按本次 ng/网格/块长取前缀）⇒ 本层零堆分配。
// 空球（ng_w(ik) == 0）与零通道（pwproj_column_total() == 0）是合法退化：不写、不崩。
// 守卫：setup + kb_ready + forces_ready（positions）+ pwproj_ready + ik < nk()。
// **ADR-0053 自查**：跨界只有小径向表（Python 下行）与 P 的驻留视图（buf 句柄口径），
// G 规模数据全程在本 rank 驻留侧产生与消费。
void context_pwproj(CpuCalculationContext& context, std::size_t ik);

// ---- wave-14/25d-1：KB 序 P 就地算（消费 F 组 pwproj 输出 → 列序置换写既有 kb_p）----
// 一步完成「pwproj 驻留侧算 P + 列序置换写 kb_p(ik)」：调 context_pwproj（**覆盖写**
// pwproj_p(ik)）后按 prepare_kb_from_pwproj 驻留的置换表把列重排进 kb_p(ik)（**纯索引重排，
// 无新数值**，数值只来自既有 calc_pwproj）。KB 列序 = kb.h:93-98（物种 κ 块升序 → l → m →
// 该物种原子 → 投影子）；pwproj 列序 = (l,ζ) → m → 全部原子。
// **C（D_ij 耦合）不在本原语**：rank² 小表由 Python 组装 push（ADR-0053 D1 允许小规模下行）。
// 守卫：setup + kb_ready + forces_ready + pwproj_ready + kb_from_pwproj_ready + ik < nk()。
// 空球（ng_w(ik) == 0）/ 零秩（kb_rank() == 0）是合法退化：不写、不崩。scratch 全用 F 组
// 定尺缓冲 ⇒ 本层零堆分配、无通信（per-k 局部量，各 rank 独立算自己的球）。
void context_kb_from_pwproj(CpuCalculationContext& context, std::size_t ik);

} // namespace adm
