#include "abk/pw/planewave_parallel_mapping.h"

namespace abk {

std::size_t pw_row_offset(const PlanewaveParallelMapping& map, std::size_t ik) noexcept {
    return ik * map.ngmax;
}

bool is_mapping_valid(const PlanewaveParallelMapping& map) noexcept {
    if (map.ng_per_k.size() != map.nk) {
        return false;
    }
    if (map.nk == 0) {
        return map.ngmax == 0 && map.g_miller_index.empty() && map.g_index_glb.empty() &&
               map.g_index_fft.empty() && map.g_index_grid.empty();
    }
    if (map.ngmax == 0) {
        return false;
    }
    const std::size_t row = map.nk * map.ngmax;
    if (map.g_miller_index.size() != row * 3 || map.g_index_glb.size() != row ||
        map.g_index_fft.size() != row || map.g_index_grid.size() != row) {
        return false;
    }
    for (const std::size_t ng : map.ng_per_k) {
        if (ng > map.ngmax) {
            return false;
        }
    }
    return true;
}

bool mapping_fits_partition(const PlanewaveParallelMapping& map,
                            const FftGridRankPartition& part) noexcept {
    if (!is_mapping_valid(map)) {
        return false;
    }
    // 每 k 的有效列表是本地 stick 集合的子集，故行宽上界不得超过划分给本 rank 的平面波数。
    return map.ngmax <= part.ng_local;
}

} // namespace abk
