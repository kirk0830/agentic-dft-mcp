#include "adm/fft/fft_transpose.h"

#include <algorithm>
#include <cassert>

#include "adm/parallel/comm_ops.h"

namespace adm {
namespace {

// 一根 stick 在 slab 单个 z 平面内的线性偏移（slab 布局 x 最快 ⇒ iy*ngrid_x + ix）。
// stick_columns 的两列就是 T003 g_miller_index 的 (ix, iy)。
std::size_t column_offset(std::span<const std::int32_t> stick_columns, std::size_t istick,
                          std::size_t ngrid_x) noexcept {
    const std::int32_t* pair = stick_columns.data() + istick * STICK_COLUMN_STRIDE;
    return static_cast<std::size_t>(pair[1]) * ngrid_x + static_cast<std::size_t>(pair[0]);
}

std::size_t total_of(std::span<const std::size_t> counts) noexcept {
    std::size_t total = 0;
    for (const std::size_t count : counts) {
        total += count;
    }
    return total;
}

// 空工作条件（全局一致：ns_total 与 ngrid_z 各 rank 相同）——此时两方向都没有数据要动，
// 各 rank 同时提前退出，故不会破坏集合操作的“所有 rank 一起进”前提。
bool transpose_is_empty(const FftGridRankPartition& part, std::size_t ngrid_z) noexcept {
    return part.ns_total == 0 || ngrid_z == 0;
}

} // namespace

bool is_transpose_layout_valid(const PlanewaveParallelMapping& map,
                               const FftGridRankPartition& part, std::size_t ngrid_x,
                               std::size_t ngrid_y, std::size_t ngrid_z,
                               std::span<const std::int32_t> stick_columns,
                               std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                               std::span<std::size_t> count_scratch) {
    if (!is_fft_partition_valid(part, count_scratch) || !is_mapping_valid(map)) {
        return false;
    }
    if (ngrid_x == 0 || ngrid_y == 0 || ngrid_z == 0) {
        return false;
    }
    if (stick_columns.size() != part.ns_total * STICK_COLUMN_STRIDE) {
        return false;
    }

    // 每根球内 stick 占一个网格列，列互不相同（球外列不在表内），且表序就是规范棒序
    // （全局棒号 ix*ngrid_y+iy 严格升序）——划分的 owner[] 按同一序号索引，表序错即整体错位。
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    if (taken_scratch.size() < npt_plane) {
        return false; // caller-owned 校验工作区不足（ADR-0079 D3）
    }
    std::fill_n(taken_scratch.data(), npt_plane, char{0});
    std::size_t previous_index = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        const std::int32_t* pair = stick_columns.data() + istick * STICK_COLUMN_STRIDE;
        if (pair[0] < 0 || pair[1] < 0) {
            return false;
        }
        if (static_cast<std::size_t>(pair[0]) >= ngrid_x ||
            static_cast<std::size_t>(pair[1]) >= ngrid_y) {
            return false;
        }
        const auto global_index =
            static_cast<std::size_t>(pair[0]) * ngrid_y + static_cast<std::size_t>(pair[1]);
        if (istick != 0 && global_index <= previous_index) {
            return false;
        }
        previous_index = global_index;
        const std::size_t offset = column_offset(stick_columns, istick, ngrid_x);
        if (taken_scratch.data()[offset] != 0) {
            return false;
        }
        taken_scratch.data()[offset] = 1;
    }

    // 本 rank 的棒（全局序号升序）：g_index_fft 的本地棒序就是它在这张表里的下标。
    if (locals_scratch.size() < part.ns_local) {
        return false; // caller-owned 校验工作区不足（ADR-0079 D3）
    }
    std::size_t local_count = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        // T005 的 per-stick cursor 序号与本 rank 本地棒序同源（ADR-0079 D1）：第 local_count
        // 根本 rank 棒的 cursor 必须等于 local_count —— 这是 cursor 表升序不变量的热路径钉死。
        if (part.stick_cursor[istick] != static_cast<std::int32_t>(local_count)) {
            return false;
        }
        locals_scratch[local_count] = istick;
        local_count += 1;
    }
    if (local_count != part.ns_local) {
        return false;
    }

    // T003 与本地 slab 的索引序一致性：g_index_grid 必须等于“列偏移 + iplane*npt_plane”。
    // 这是 x 最快（slab）与 z 最快（串行 numpy C 序）混淆的唯一检测点。
    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const std::size_t row = pw_row_offset(map, ik);
        for (std::size_t ig = 0; ig < map.ng_per_k[ik]; ++ig) {
            const std::int32_t fft_index = map.g_index_fft[row + ig];
            const std::int32_t grid_index = map.g_index_grid[row + ig];
            if (fft_index < 0 || grid_index < 0) {
                return false;
            }
            const auto local_row = static_cast<std::size_t>(fft_index) / ngrid_z;
            const auto iplane = static_cast<std::size_t>(fft_index) % ngrid_z;
            if (local_row >= local_count) {
                return false;
            }
            const std::size_t expect =
                column_offset(stick_columns, locals_scratch[local_row], ngrid_x) +
                iplane * npt_plane;
            if (static_cast<std::size_t>(grid_index) != expect) {
                return false;
            }
        }
    }
    return true;
}

void transpose_slab_to_stick(const CommunicationDomain& cd, const FftGridRankPartition& part,
                             [[maybe_unused]] const PlanewaveParallelMapping& map,
                             std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<const std::int32_t> stick_columns,
                             std::span<const std::complex<double>> slab,
                             std::span<std::complex<double>> stick,
                             Buffer<std::complex<double>>& send_buf,
                             Buffer<std::complex<double>>& recv_buf, std::span<char> taken_scratch,
                             std::span<std::size_t> locals_scratch,
                             std::span<std::size_t> count_scratch) {
    assert(cd.size() == static_cast<int>(part.nrank) && "通讯域大小必须等于划分的 rank 数");
    assert(cd.rank() == static_cast<int>(part.irank) && "实例视角必须是通讯域里的本 rank");
    assert(is_transpose_layout_valid(map, part, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                                     taken_scratch, locals_scratch, count_scratch));

    const std::size_t nrank = part.nrank;
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    const std::size_t nplane_local = part.nplane_local;
    // 换向读计数：slab→stick 的发送块按对方棒分组（= T005 的 recv 侧），
    // 接收块按我的棒 × 对方平面分组（= T005 的 send 侧）。
    const std::size_t send_total = total_of(part.recv_count);
    const std::size_t recv_total = total_of(part.send_count);

    assert(slab.size() == nplane_local * npt_plane && "slab 长须为 nplane_local*nx*ny");
    assert(stick.size() == part.ns_local * ngrid_z && "stick 长须为 ns_local*nz");
    assert(send_buf.size() >= send_total && "send scratch 太小");
    assert(recv_buf.size() >= recv_total && "recv scratch 太小");

    if (transpose_is_empty(part, ngrid_z)) {
        return;
    }

    // 发送块序：对方棒升序 × 我的平面升序。全局棒升序一遍填完，序号直接读 T005 的 per-stick
    // cursor 表（ADR-0079 D1：热路径零逐调用游标临时态，两方向共用同一份表）。
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        const auto owner = static_cast<std::size_t>(part.stick_owner[istick]);
        if (part.recv_count[owner] == 0) {
            continue;
        }
        const std::size_t serial = static_cast<std::size_t>(part.stick_cursor[istick]);
        std::complex<double>* dst =
            send_buf.data() + part.recv_start[owner] + serial * nplane_local;
        const std::complex<double>* src =
            slab.data() + column_offset(stick_columns, istick, ngrid_x);
        for (std::size_t kplane = 0; kplane < nplane_local; ++kplane) {
            dst[kplane] = src[kplane * npt_plane];
        }
    }

    // 集合操作：计数全 0 的 rank 也必须进（wave-2/22 抓修的死锁坑）。计数/位移直传 T005 的
    // int 镜像（ADR-0079 D2：alltoallv 收 int，热路径零 size_t→int 转换）。
    alltoallv(cd, send_buf.data(), part.recv_count_int.data(), part.recv_start_int.data(),
              recv_buf.data(), part.send_count_int.data(), part.send_start_int.data());

    // 接收块序：我的棒升序 × 对方平面升序 → 直接落到 stick[local_row*nz + 全局平面下标]。
    // 各 rank 的平面区间并起来正好覆盖完整 z 方向，故 stick 全量被写满，无需预清零。
    std::size_t local_row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
            const std::size_t count = part.nplane_per_rank[jrank];
            if (count == 0) {
                continue;
            }
            const std::complex<double>* src =
                recv_buf.data() + part.send_start[jrank] + local_row * count;
            std::copy_n(src, count, stick.data() + local_row * ngrid_z + part.plane_start[jrank]);
        }
        local_row += 1;
    }
    assert(local_row == part.ns_local && "本地棒数须与划分一致");
}

void transpose_stick_to_slab(const CommunicationDomain& cd, const FftGridRankPartition& part,
                             [[maybe_unused]] const PlanewaveParallelMapping& map,
                             std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<const std::int32_t> stick_columns,
                             std::span<const std::complex<double>> stick,
                             std::span<std::complex<double>> slab,
                             Buffer<std::complex<double>>& send_buf,
                             Buffer<std::complex<double>>& recv_buf, std::span<char> taken_scratch,
                             std::span<std::size_t> locals_scratch,
                             std::span<std::size_t> count_scratch) {
    assert(cd.size() == static_cast<int>(part.nrank) && "通讯域大小必须等于划分的 rank 数");
    assert(cd.rank() == static_cast<int>(part.irank) && "实例视角必须是通讯域里的本 rank");
    assert(is_transpose_layout_valid(map, part, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                                     taken_scratch, locals_scratch, count_scratch));

    const std::size_t nrank = part.nrank;
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    const std::size_t nplane_local = part.nplane_local;
    const std::size_t send_total = total_of(part.send_count);
    const std::size_t recv_total = total_of(part.recv_count);

    assert(stick.size() == part.ns_local * ngrid_z && "stick 长须为 ns_local*nz");
    assert(slab.size() == nplane_local * npt_plane && "slab 长须为 nplane_local*nx*ny");
    assert(send_buf.size() >= send_total && "send scratch 太小");
    assert(recv_buf.size() >= recv_total && "recv scratch 太小");

    // 球外整列不参与变换：整块先清零，球外回填 0 才与“球内系数按约定取、球外取 0”的
    // 串行语义逐位一致（Python 参考同样先 zeros 再散射）。
    std::fill(slab.begin(), slab.end(), std::complex<double>{});

    if (transpose_is_empty(part, ngrid_z)) {
        return;
    }

    // 发送块序：我的棒升序 × 对方平面升序（T005 send 侧原向）。
    std::size_t local_row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
            const std::size_t count = part.nplane_per_rank[jrank];
            if (count == 0) {
                continue;
            }
            std::copy_n(stick.data() + local_row * ngrid_z + part.plane_start[jrank], count,
                        send_buf.data() + part.send_start[jrank] + local_row * count);
        }
        local_row += 1;
    }
    assert(local_row == part.ns_local && "本地棒数须与划分一致");

    alltoallv(cd, send_buf.data(), part.send_count_int.data(), part.send_start_int.data(),
              recv_buf.data(), part.recv_count_int.data(), part.recv_start_int.data());

    // 接收块序：发送方棒升序 × 我的平面升序 → 全局棒升序一遍写回各自的 slab 列。
    // 序号直接读 T005 的 per-stick cursor 表（ADR-0079 D1：零逐调用游标临时态）。
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        const auto owner = static_cast<std::size_t>(part.stick_owner[istick]);
        if (part.recv_count[owner] == 0) {
            continue;
        }
        const std::size_t serial = static_cast<std::size_t>(part.stick_cursor[istick]);
        const std::complex<double>* src =
            recv_buf.data() + part.recv_start[owner] + serial * nplane_local;
        std::complex<double>* dst = slab.data() + column_offset(stick_columns, istick, ngrid_x);
        for (std::size_t kplane = 0; kplane < nplane_local; ++kplane) {
            dst[kplane * npt_plane] = src[kplane];
        }
    }
}

} // namespace adm
