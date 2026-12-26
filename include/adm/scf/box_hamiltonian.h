#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/scf/davidson.h"

namespace adm {

// wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用任意点集紧凑 stencil token 槽容量上限（满时按
// token 升序淘汰最旧 ⇒ 显式有界缓存，禁无界驻留）。
inline constexpr std::size_t POINT_STENCIL_SLOT_LIMIT = 8U;

// wave-39/W6-3b（ADR-0085 A3.3 G-A）：任意点集紧凑 Lagrange 表 → 属主空间分治域计划。
// 输入 `weights` (24·npoints,) / `base` (3·npoints,) 与内置球格点表同格式（本函数与内置盒/
// 球格点表**完全独立**，不读也不写 `spherical_upload_*` 槽）。计划自带 FFT 平面划分 +
// 点属主表 + 窄 halo 通信清单；网格 = setup 全局网格（非加密 s）。
std::shared_ptr<BoxDomainPlan> build_point_domain_plan(CpuCalculationContext& context,
                                                       std::span<const double> weights,
                                                       std::span<const std::int64_t> base,
                                                       std::size_t npoints);

// 登记/替换通用点集 stencil（token 从 1 单调递增；满容量淘汰最旧）。返回 token。
std::uint64_t store_point_stencil(CpuCalculationContext& context,
                                  std::span<const double> weights,
                                  std::span<const std::int64_t> base, std::size_t npoints);

// 取已登记 token 的域计划；未登记 token 抛 std::invalid_argument。
const std::shared_ptr<BoxDomainPlan>& point_stencil_plan(CpuCalculationContext& context,
                                                         std::uint64_t token);

// 通用点集域计划的全局点数（`BoxDomainPlan` 对调用方不透明，经本入口读）。
std::size_t point_plan_count(const std::shared_ptr<BoxDomainPlan>& plan);

// 通用点集 W（gather）：coefficients = 本 rank 局部波系数 (nband, ng_w(ik))；`point_values`
// (nband, npoints) 覆盖写为**全局点序**点值（各 rank 经 nband·npoints 规模小 allreduce 取得
// 同一份，禁全网格集合通信）。
void point_domain_gather(CpuCalculationContext& context, std::size_t ik,
                         const std::shared_ptr<BoxDomainPlan>& plan,
                         const DenseMatrix& coefficients,
                         std::span<std::complex<double>> point_values);

// 通用点集 Wᵀ（scatter）：`point_values` (nband, npoints) 全局点序；输出 `applied`
// += scale·(局部 G 行 transpose 变换)，与 `point_domain_gather` 的 FFT 链精确互伴
// （scale = prod(网格) 时 `<Wψ, φ>_points == <ψ, W†φ>_G` 逐位；FFT 归一约定见 docstring）。
void point_domain_scatter(CpuCalculationContext& context, std::size_t ik,
                          const std::shared_ptr<BoxDomainPlan>& plan,
                          std::span<const std::complex<double>> point_values, std::size_t batch,
                          double scale,
                          DenseMatrix& applied);

// KB S2 行表布局（由 Python 描述符在 setup 期预计算并显式传入，禁在 C++ 复原映射列序）。
struct BoxHpsiLayout {
    std::vector<std::int64_t> flat_index;   // 长 kb_rank：KB 列 → S2 β·Y 展平行
    std::vector<std::int64_t> row_offsets;  // 长 nbox+1：逐盒 B 元素偏移，[0]=0，back=B.size()
    std::vector<std::int64_t> row_counts;   // 长 nbox：逐盒 B 行数 nrow_b
};

// wave-39/W3-B1（ADR-0085 D6）：D6 空间属主分治域核（comm=1 退化为同一路径）。
// 计划由 context 按 S2/盒表代际缓存；同代际重复调用返回同一指针，零重建。
std::shared_ptr<BoxDomainPlan> ensure_box_domain_plan(CpuCalculationContext& context);

// domain SR 算子：applied += scale·Wᵀ diag(v_sr_box) W coefficients（scale = 1.0）。
// coefficients / applied 均为紧凑 (nband, ng_w(ik)) 矩阵，batch 各 rank 一致。
void box_domain_sr_apply(CpuCalculationContext& context, std::size_t ik,
                         const std::shared_ptr<BoxDomainPlan>& plan,
                         const DenseMatrix& coefficients, DenseMatrix& applied);

// domain KB 算子：applied += C_kb · Wᵀ Bᵀ D B Q coefficients（严格 Q†DQ 伴随）。
void box_domain_kb_apply(CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
                         const BoxHpsiLayout& layout,
                         const std::shared_ptr<BoxDomainPlan>& plan,
                         const DenseMatrix& coefficients, DenseMatrix& applied);

// 构造完整盒 Hψ applier（势格 potential_grid_box 与全部索引表仅在此构建一次）；
// 返回闭包与 make_hpsi_applier 同型，供 context_hpsi 与 davidson 内环共用（ADR-0085 D7）。
DavidsonApplier make_box_hpsi_applier(
    CpuCalculationContext& context, std::size_t ik, bool kb_spherical, BoxHpsiLayout layout);

// ADR-0085 D4（W4-2）：盒力 SR/KB 两分项的**本 rank 本地部分和**（属主空间分治核，零额外
// 全网格收集）：``coefficients`` 为 (nband, ng_w(ik)) 待求力波函数系数；
// ``band_weights`` 逐带有效权重（与 coefficients 行对齐）；输出 ``short_partial``（F_sr，
// (natom,3) 覆盖写）与 ``kb_partial``（F_kb，纯本地部分和，覆盖写）。两者合并后由调用方做
// 单次 allreduce。F_sr 始终用均匀盒点；F_kb 按 ``kb_spherical`` 选球格点/均匀盒点。
void box_domain_forces(CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
                       const BoxHpsiLayout& layout, const std::shared_ptr<BoxDomainPlan>& plan,
                       const DenseMatrix& coefficients, std::span<const double> band_weights,
                       std::span<double> short_partial, std::span<double> kb_partial);

// ADR-0085 D5（W5）：盒应变应力 SR/KB 两分项的**本 rank 本地部分和**（Voigt 6，拉伸正
// ``σ = +(1/Ω₀)∂E/∂ε``）：``short_partial`` = S_sr（均匀盒点梯度×相对偏移外积收缩）、
// ``kb_partial`` = S_kb 的通量项（复用 W4-2 同一二次型收缩核 ncomp=6，投影/导数投影均取
// 物理权重求积）；``kb_diagonal`` 输出 KB 对角体积项标量 ``Re Σ_n f_n A_n† D A_n / Ω²``
// （全局量：全 rank 同值，调用方须在全局归约**之后**按一次加上，防 P 倍放大）。两者合并后
// 由调用方做单次 12 元 allreduce。
void box_domain_stress(CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
                       const BoxHpsiLayout& layout, const std::shared_ptr<BoxDomainPlan>& plan,
                       const DenseMatrix& coefficients, std::span<const double> band_weights,
                       std::span<double> short_partial, std::span<double> kb_partial,
                       double& kb_diagonal);

} // namespace adm
