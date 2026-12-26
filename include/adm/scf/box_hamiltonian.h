#pragma once

#include <cstddef>
#include <cstdint>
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

// 构造完整盒 Hψ applier（势格 potential_grid_box 与全部索引表仅在此构建一次）；
// 返回闭包与 make_hpsi_applier 同型，供 context_hpsi 与 davidson 内环共用（ADR-0085 D7）。
DavidsonApplier make_box_hpsi_applier(
    CpuCalculationContext& context, std::size_t ik, bool kb_spherical, BoxHpsiLayout layout);

} // namespace adm
