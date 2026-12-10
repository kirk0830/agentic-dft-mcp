#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/parallel/fft_grid_rank_partition.h"

namespace adm {

// T003（docs/design/type-register.md）：每 k 点截断内平面波的已枚举索引集与本地映射。
// 边界（type-register 钉死）：
// - **只装纯索引/映射**：G 列表 + per-k 计数 + 本地↔全局 G + 本地↔stick-z + 线性化网格位置。
// - **不含物理量**：(G+k)² 动能对角、G 笛卡尔分量由 free function 另算或另存独立场。
// - **不含 rank 划分/通讯域**：那属 T005（本类型只消费其本地计数做一致性校验）。
// 布局（ADR-0013 单一规范索引序）：所有 per-k 表按 [ik * ngmax + ig] 排（k 外、本地 G 连续）；
// 某 k 有效长度 ng_per_k[ik] < ngmax 时尾部 padding 由计数标出，不做变长偏移表。
struct PlanewaveParallelMapping {
    std::size_t nk = 0;    // k 点数（缩写 nk 已登记）
    std::size_t ngmax = 0; // 每 k 行宽 = 本 rank 本地平面波数上界

    std::vector<std::size_t> ng_per_k;        // [nk] 每 k 截断内本 rank 平面波数
    std::vector<std::int32_t> g_miller_index; // [nk*ngmax*3] 整数网格指标 (ix,iy,iz)，即 G 列表
    std::vector<std::int32_t> g_index_glb; // [nk*ngmax] → 全局 G 序号（网格级枚举序）
    std::vector<std::int32_t> g_index_fft; // [nk*ngmax] → stick 内 FFT 位置 = stick*ngrid_z+iz
    std::vector<std::int32_t> g_index_grid; // [nk*ngmax] → 实空间网格线性位置（x 最快）
};

// 第 ik 个 k 的 per-k 表行起点；消费者不必重复 ik*ngmax 算术。
std::size_t pw_row_offset(const PlanewaveParallelMapping& map, std::size_t ik) noexcept;

// debug 校验：表尺寸与 ng_per_k ≤ ngmax 等内部不变量（ADR-0013 setup/校验分离）。
// 空本地行（ADR-0035）：nk>0、ngmax==0 仅当每 k 计数为 0 且四表全空时合法；nk==0 仍须严格空。
bool is_mapping_valid(const PlanewaveParallelMapping& map) noexcept;

// debug 校验：本 k 集的本地平面波上界不得超过划分给本 rank 的平面波数
// （stick 集合与 k 无关、逐 k 只做截断过滤 → 每个 k 的本地列表是本地 stick 集合的子集）。
bool mapping_fits_partition(const PlanewaveParallelMapping& map,
                            const FftGridRankPartition& part) noexcept;

// debug 校验：系数 buffer 是否覆盖 [nk][nb][npol][ngmax] 布局（wave-0/01 §1 的地址规则
// addr(ik,ib,ipol,ig) = ((ik*nb + ib)*npol + ipol)*ngmax + ig）。buffer/索引/划分三独立参数。
template <typename T>
bool buffer_covers_wfc(const Buffer<T>& buf, const PlanewaveParallelMapping& map, std::size_t nb,
                       std::size_t npol) noexcept {
    return buf.size() >= map.nk * nb * npol * map.ngmax;
}

} // namespace adm
