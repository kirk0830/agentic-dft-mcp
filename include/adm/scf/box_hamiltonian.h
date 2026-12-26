#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/scf/davidson.h"

namespace adm {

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

} // namespace adm
