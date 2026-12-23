#include "adm/pw/planewave_layout.h"

#include <limits>
#include <new>
#include <vector>

namespace adm {
namespace {

// 棒表列对宽度，与 fft 层 STICK_COLUMN_STRIDE 同一 (column_x, column_y) 表示。
constexpr std::size_t COLUMN_STRIDE = 2U;

// 全局网格下标是 int32（ADR-0035 g_index_glb），故 npt - 1 <= INT32_MAX。
constexpr std::size_t MAX_GRID_POINTS =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U;

// 各轴为正且展平点数不超过 int32 可表示范围；失败不改 npt。
bool check_grid(std::span<const std::size_t> ngrid, std::size_t& npt) noexcept {
    if (ngrid.size() != 3U) {
        return false;
    }
    std::size_t product = 1U;
    for (const std::size_t axis_shape : ngrid) {
        if (axis_shape == 0U || axis_shape > MAX_GRID_POINTS / product) {
            return false;
        }
        product *= axis_shape;
    }
    npt = product;
    return true;
}

// 列值在 [0,ngrid_x)×[0,ngrid_y)、长度偶数且全局棒号 ix*ngrid_y+iy 严格升序（蕴含去重）。
bool check_stick_columns(std::span<const std::int32_t> stick_columns, std::size_t ngrid_x,
                         std::size_t ngrid_y) noexcept {
    if (stick_columns.size() % COLUMN_STRIDE != 0U) {
        return false;
    }
    std::size_t previous_stick = 0;
    for (std::size_t istick = 0; istick < stick_columns.size() / COLUMN_STRIDE; ++istick) {
        const std::int32_t column_x = stick_columns[COLUMN_STRIDE * istick];
        const std::int32_t column_y = stick_columns[COLUMN_STRIDE * istick + 1U];
        if (column_x < 0 || column_y < 0) {
            return false;
        }
        if (static_cast<std::size_t>(column_x) >= ngrid_x ||
            static_cast<std::size_t>(column_y) >= ngrid_y) {
            return false;
        }
        const std::size_t stick =
            static_cast<std::size_t>(column_x) * ngrid_y + static_cast<std::size_t>(column_y);
        if (istick != 0U && stick <= previous_stick) {
            return false;
        }
        previous_stick = stick;
    }
    return true;
}

// 对齐 numpy rint(fftfreq(size)*size)：偶数网格 Nyquist 取最负 -size/2。
std::int32_t signed_frequency(std::size_t position, std::size_t size) noexcept {
    const std::size_t half = (size - 1U) / 2U;
    if (position <= half) {
        return static_cast<std::int32_t>(position);
    }
    return static_cast<std::int32_t>(static_cast<std::int64_t>(position) -
                                     static_cast<std::int64_t>(size));
}

// 并集表第 istick 项的全局棒号 ix*ngrid_y+iy。
std::size_t union_stick(std::span<const std::int32_t> stick_columns, std::size_t istick,
                        std::size_t ngrid_y) noexcept {
    return static_cast<std::size_t>(stick_columns[COLUMN_STRIDE * istick]) * ngrid_y +
           static_cast<std::size_t>(stick_columns[COLUMN_STRIDE * istick + 1U]);
}

} // namespace

bool calc_parent_stick_table(std::span<const std::int32_t> stick_columns,
                             std::span<const std::size_t> ngrid,
                             std::span<std::int32_t> parent_stick) noexcept {
    std::size_t npt = 0;
    if (!check_grid(ngrid, npt)) {
        return false;
    }
    const std::size_t ngrid_y = ngrid[1];
    const std::size_t nstick = ngrid[0] * ngrid_y;
    if (parent_stick.size() != nstick) {
        return false;
    }
    if (!check_stick_columns(stick_columns, ngrid[0], ngrid_y)) {
        return false;
    }
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        parent_stick[istick] = -1;
    }
    const std::size_t union_size = stick_columns.size() / COLUMN_STRIDE;
    for (std::size_t istick = 0; istick < union_size; ++istick) {
        parent_stick[union_stick(stick_columns, istick, ngrid_y)] =
            static_cast<std::int32_t>(istick);
    }
    return true;
}

bool calc_k_local_mapping(std::span<const std::int32_t> g_index_glb,
                          std::span<const std::int32_t> g_miller,
                          std::span<const std::int32_t> stick_columns,
                          const FftGridRankPartition& part, std::span<const std::size_t> ngrid,
                          std::span<std::int32_t> local_glb, std::span<std::int32_t> local_miller,
                          std::span<std::int32_t> g_index_fft, std::span<std::int32_t> g_index_grid,
                          std::size_t& ng_local) noexcept {
    std::size_t npt = 0;
    if (!check_grid(ngrid, npt)) {
        return false;
    }
    const std::size_t ngrid_x = ngrid[0];
    const std::size_t ngrid_y = ngrid[1];
    const std::size_t ngrid_z = ngrid[2];
    const std::size_t ng_k = g_index_glb.size();
    if (ng_k == 0U || ng_k > std::numeric_limits<std::size_t>::max() / 3U ||
        g_miller.size() != 3U * ng_k) {
        return false;
    }
    if (part.ns_total > std::numeric_limits<std::size_t>::max() / COLUMN_STRIDE ||
        stick_columns.size() != COLUMN_STRIDE * part.ns_total) {
        return false;
    }
    // setup-only 映射装配（非热路径）：校验工作区就地分配；bad_alloc 仍按本函数 noexcept 契约
    // 折成 false（ADR-0079 D3 的 caller-owned 工作区只对 FFT 热路径强制）。
    try {
        std::vector<std::size_t> ns_counted(part.nrank, 0U);
        if (!is_fft_partition_valid(part, ns_counted)) {
            return false;
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    if (!check_stick_columns(stick_columns, ngrid_x, ngrid_y)) {
        return false;
    }
    if (local_glb.size() < ng_k || g_index_fft.size() < ng_k || g_index_grid.size() < ng_k ||
        local_miller.size() < 3U * ng_k) {
        return false;
    }
    if (part.ns_local > MAX_GRID_POINTS / ngrid_z) {
        return false;
    }
    for (std::size_t row = 0; row < ng_k; ++row) {
        const std::int32_t global_index = g_index_glb[row];
        if (global_index < 0 || static_cast<std::size_t>(global_index) >= npt) {
            return false;
        }
        if (row != 0U && global_index <= g_index_glb[row - 1U]) {
            return false;
        }
    }

    // 归并扫描：输入行按 (棒, iz) 升序 × 并集棒升序，故并集游标单调；local_row 只数本 rank 棒。
    const std::size_t union_size = stick_columns.size() / COLUMN_STRIDE;
    const auto rank_stick = [&part](std::size_t istick) {
        return static_cast<std::size_t>(part.stick_owner[istick]) == part.irank;
    };
    const auto advance = [&](std::size_t& cursor, std::size_t& local_rows, std::size_t stick) {
        while (cursor < union_size && union_stick(stick_columns, cursor, ngrid_y) < stick) {
            if (rank_stick(cursor)) {
                ++local_rows;
            }
            ++cursor;
        }
        return cursor < union_size && union_stick(stick_columns, cursor, ngrid_y) == stick;
    };

    // 第一遍只计数/校验：任何失败都不写调用者输出。
    std::size_t cursor = 0;
    std::size_t local_rows = 0;
    std::size_t published = 0;
    for (std::size_t row = 0; row < ng_k; ++row) {
        const std::size_t stick = static_cast<std::size_t>(g_index_glb[row]) / ngrid_z;
        if (!advance(cursor, local_rows, stick)) {
            return false;
        }
        if (rank_stick(cursor)) {
            ++published;
        }
    }
    if (published > part.ng_local) {
        return false;
    }

    // 第二遍写入（只发布前 published 行，尾哨兵由调用者保持）。
    cursor = 0;
    local_rows = 0;
    published = 0;
    for (std::size_t row = 0; row < ng_k; ++row) {
        const std::size_t global_index = static_cast<std::size_t>(g_index_glb[row]);
        const std::size_t stick = global_index / ngrid_z;
        advance(cursor, local_rows, stick);
        if (!rank_stick(cursor)) {
            continue;
        }
        const std::size_t plane_z = global_index % ngrid_z;
        const std::size_t column_x =
            static_cast<std::size_t>(stick_columns[COLUMN_STRIDE * cursor]);
        const std::size_t column_y =
            static_cast<std::size_t>(stick_columns[COLUMN_STRIDE * cursor + 1U]);
        local_glb[published] = g_index_glb[row];
        for (std::size_t direction = 0; direction < 3U; ++direction) {
            local_miller[3U * published + direction] = g_miller[3U * row + direction];
        }
        g_index_fft[published] = static_cast<std::int32_t>(local_rows * ngrid_z + plane_z);
        g_index_grid[published] =
            static_cast<std::int32_t>(plane_z * ngrid_x * ngrid_y + column_y * ngrid_x + column_x);
        ++published;
    }
    ng_local = published;
    return true;
}

bool calc_full_grid_mapping(const FftGridRankPartition& part, std::span<const std::size_t> ngrid,
                            std::span<std::int32_t> local_glb, std::span<std::int32_t> local_miller,
                            std::span<std::int32_t> g_index_fft,
                            std::span<std::int32_t> g_index_grid, std::size_t& ng_local) noexcept {
    std::size_t npt = 0;
    if (!check_grid(ngrid, npt)) {
        return false;
    }
    const std::size_t ngrid_x = ngrid[0];
    const std::size_t ngrid_y = ngrid[1];
    const std::size_t ngrid_z = ngrid[2];
    // setup-only 映射装配（非热路径）：校验工作区就地分配；bad_alloc 仍按本函数 noexcept 契约
    // 折成 false（ADR-0079 D3 的 caller-owned 工作区只对 FFT 热路径强制）。
    try {
        std::vector<std::size_t> ns_counted(part.nrank, 0U);
        if (!is_fft_partition_valid(part, ns_counted)) {
            return false;
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    if (part.ns_total != ngrid_x * ngrid_y) {
        return false;
    }
    if (part.ns_local > MAX_GRID_POINTS / ngrid_z || part.ng_local != part.ns_local * ngrid_z) {
        return false;
    }
    if (local_glb.size() < part.ng_local || g_index_fft.size() < part.ng_local ||
        g_index_grid.size() < part.ng_local ||
        part.ng_local > std::numeric_limits<std::size_t>::max() / 3U ||
        local_miller.size() < 3U * part.ng_local) {
        return false;
    }

    std::size_t local_row = 0;
    std::size_t published = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (static_cast<std::size_t>(part.stick_owner[istick]) != part.irank) {
            continue;
        }
        const std::size_t column_x = istick / ngrid_y;
        const std::size_t column_y = istick % ngrid_y;
        for (std::size_t plane_z = 0; plane_z < ngrid_z; ++plane_z) {
            local_glb[published] = static_cast<std::int32_t>(istick * ngrid_z + plane_z);
            local_miller[3U * published] = signed_frequency(column_x, ngrid_x);
            local_miller[3U * published + 1U] = signed_frequency(column_y, ngrid_y);
            local_miller[3U * published + 2U] = signed_frequency(plane_z, ngrid_z);
            g_index_fft[published] = static_cast<std::int32_t>(local_row * ngrid_z + plane_z);
            g_index_grid[published] = static_cast<std::int32_t>(plane_z * ngrid_x * ngrid_y +
                                                                column_y * ngrid_x + column_x);
            ++published;
        }
        ++local_row;
    }
    ng_local = published;
    return true;
}

} // namespace adm
