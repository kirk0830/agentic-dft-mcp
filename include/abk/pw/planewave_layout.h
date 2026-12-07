#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "abk/parallel/fft_grid_rank_partition.h"

// ADR-0035 双布局分布装配：只产计数与索引表（不含 plans/工作区/物理场），失败不发布部分结果。
namespace abk {

// 并集表 → 完整网格 parent_stick：parent_stick[s] = 并集表下标（-1 = 并集外）；长度精确 nx*ny。
bool calc_parent_stick_table(std::span<const std::int32_t> stick_columns,
                             std::span<const std::size_t> ngrid,
                             std::span<std::int32_t> parent_stick) noexcept;

// 单 k 全局紧凑块 → 本地四表；本地棒序按并集表序过滤 owner，g_index_fft 的 local_row 是本地棒序。
bool calc_k_local_mapping(std::span<const std::int32_t> g_index_glb,
                          std::span<const std::int32_t> g_miller,
                          std::span<const std::int32_t> stick_columns,
                          const FftGridRankPartition& part, std::span<const std::size_t> ngrid,
                          std::span<std::int32_t> local_glb, std::span<std::int32_t> local_miller,
                          std::span<std::int32_t> g_index_fft, std::span<std::int32_t> g_index_grid,
                          std::size_t& ng_local) noexcept;

// 密度 fullmesh 本地四表（棒序 = 全局棒号 0..nx*ny-1，signed Miller 自带 helper 反解）。
bool calc_full_grid_mapping(const FftGridRankPartition& part, std::span<const std::size_t> ngrid,
                            std::span<std::int32_t> local_glb, std::span<std::int32_t> local_miller,
                            std::span<std::int32_t> g_index_fft,
                            std::span<std::int32_t> g_index_grid, std::size_t& ng_local) noexcept;

} // namespace abk
