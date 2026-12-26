#include "adm/scf/box_hamiltonian.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/grid_interpolate.h"
#include "adm/pw/hpsi.h"
#include "adm/scf/box_force.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/potential.h"

namespace adm {

// wave-39/W3-B1（ADR-0085 D6）：H_box 空间属主分治核（同一代码路径，comm=1 退化）。
// 设计事实核实（src/pw/box_spectral.cpp:747-786/850-899/1081-1139）：
// `build_stencil_layout` 不仅以 prod(grid_shape) 校验 grid_points，还用 grid_shape 三轴做
// pad+wrap 表与 `SplineGridFactor` 构建；核内 `stencil_offsets` 直接作为 `grid_values` /
// padded 表的线性下标（不按 grid_shape 重算 (x,y,z)）。故本域核传真实 (size_x,size_y,size_z) 形状
// 与全局 C-order 偏移，本地平面缓冲按 (x,y,z) C-order 存 size_z 全 z 层、仅填充/交换所需平面。
// wave-39/W3I（ADR-0085 增补 A2）：球格点走紧凑张量积（`compactlagrange`）路径——驻留表每点
// 24 权 + 3 基下标，本地缓冲为紧凑平面槽 {nz_slots, ny, nx}（`sparse_slot_of_z` 映射），
// needed_z 仍只取 owned 点 512 邻层的真实 z 平面并集，plan 另缓存每点 8 个本地 z 槽号
// `compact_z_slots` 传给 C++ 紧凑核；uniform 64 列 Hermite/选择路径逐位不变。

namespace {

using Complex = std::complex<double>;

constexpr int TAG_DOMAIN_WAVE = 0x5A31;
constexpr int TAG_DOMAIN_KET = 0x5A32;

struct PlaneTransfer {
    int other_rank = 0;
    std::size_t global_z = 0;   // 全局 z 平面编号
    std::size_t local_idx = 0;  // recv: plane_buf 的 z 槽；send: FFT slab 的 local_z
};

// stencil 表语义类别（数据结构事实，非布尔开关）：
//   - hermitepadded：64 列 Hermite stencil，偏移 = W2 pad+wrap 表 C-order（uniform 均匀盒表）；
//   - compactlagrange：wave-39/W3I（ADR-0085 增补 A2）球格点紧凑张量积表（每点 24 权 + 3 基下标，
//     现场展开 512 项规范未 padded 网格下标的 gather / 精确转置 scatter）。
enum class DomainStencilKind { hermitepadded, compactlagrange };

// 一个点集（均匀 U 或球格点 S）的属主计划与通信清单。
struct DomainPointPlan {
    std::size_t total_points = 0;
    std::size_t owned_count = 0;
    std::size_t compact_width = 0;                 // 非 0 ⇒ 紧凑张量积路径（= 24；= 0 走旧路径）
    std::size_t sparse_plane_slots = 0;               // 本地紧凑 z 槽数（仅紧凑路径）
    std::size_t sparse_grid_points = 0;            // sparse_plane_slots·nx·ny（仅紧凑路径）
    std::vector<std::size_t> owned_global_ids;     // 升序全局点下标
    std::vector<std::size_t> owned_local_p;        // 盒内局部点号
    std::vector<std::size_t> owned_box;            // 所属盒号
    std::vector<std::size_t> box_own_range;        // nbox+1，owned 数组中的逐盒区间
    std::vector<double> owned_int_weights;         // 盒积分权重 w（Q 积分，非 stencil_w）
    std::vector<double> owned_stencil_w;           // 64·owned_count，插值权重
    std::vector<std::int64_t> owned_stencil_off;   // 64·owned_count，pad+wrap 表偏移（原表）
    std::vector<double> owned_compact_w;           // 24·owned_count，紧凑一维 Lagrange 权
    std::vector<std::int64_t> owned_compact_base;  // 3·owned_count，全局基格点下标 b0
    std::vector<std::int64_t> compact_z_slots;     // 8·owned_count，每点 8 个邻点的本地 z 槽号
    std::vector<std::size_t> sparse_slot_of_z;     // size_z，全局 z 平面 → 本地槽（未用 = size_z）
    std::vector<std::uint8_t> owned_selection;     // 非空 ⇒ 节点选择阵，走纯取值/散射
    std::vector<std::int64_t> owned_selection_off; // 选择阵项的 C-order 全局网格下标
    std::vector<std::uint8_t> needed_z;            // size_z，本 rank 需要的全局 z 平面
    std::vector<PlaneTransfer> wave_recv;
    std::vector<PlaneTransfer> wave_send;
    std::vector<PlaneTransfer> ket_send;
    std::vector<PlaneTransfer> ket_recv;
};

struct DomainScratch {
    std::vector<Complex> plane_buf;
    std::vector<Complex> fft_slab;
    std::vector<Complex> fft_slab_acc;
    std::vector<Complex> send_buf;
    std::vector<Complex> recv_buf;
    std::vector<Complex> band_g;
    std::vector<MpiRequest> requests;
};
} // namespace

struct BoxDomainPlan {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t plane_stride = 0;
    std::size_t grid_points = 0;
    std::vector<std::size_t> fft_owner_of_z;
    std::vector<std::size_t> fft_plane_start;
    std::vector<std::size_t> fft_nplane_per_rank;
    DomainPointPlan uniform;
    DomainPointPlan spherical;
    // wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用任意点集紧凑 stencil 点集槽（与 uniform/spherical
    // 内置盒表独立；由 `build_point_domain_plan` 单组点表填充）。
    DomainPointPlan generic;
    DomainScratch scratch;
};

namespace {

struct DomainFftRoute {
    const CommunicationDomain& cd;
    const FftGridRankPartition& part;
    const PlanewaveParallelMapping& map;
    std::span<const std::int32_t> sticks;
    std::size_t ngrid_x;
    std::size_t ngrid_y;
    std::size_t ngrid_z;
    Buffer<Complex>& slab_work;
    Buffer<Complex>& stick_work;
    Buffer<Complex>& send_buf;
    Buffer<Complex>& recv_buf;
    const Buffer<fftw_plan>& plans;
    std::span<char> taken_scratch;
    std::span<std::size_t> locals_scratch;
    std::span<std::size_t> counts_scratch;
};

DomainFftRoute make_domain_fft_route(CpuCalculationContext& context, std::size_t ik) {
    const std::size_t refine = context.box_grid_refine();
    const bool use_refined = refine > 1U;
    return DomainFftRoute{
        context.comm(),
        use_refined ? context.partition_refined() : context.partition_wave(),
        use_refined ? context.map_refined(ik) : context.map_wave(ik),
        use_refined ? context.stick_columns_refined() : context.stick_columns_wave(),
        refine * context.ngrid_x(),
        refine * context.ngrid_y(),
        refine * context.ngrid_z(),
        use_refined ? context.slab_work_refined() : context.slab_work(),
        use_refined ? context.stick_work_refined() : context.stick_work_wave(),
        use_refined ? context.send_buf_refined() : context.send_buf(),
        use_refined ? context.recv_buf_refined() : context.recv_buf(),
        use_refined ? context.plans_refined() : context.plans_wave(),
        use_refined ? context.validate_taken_refined() : context.validate_taken_wave(),
        use_refined ? context.validate_locals_refined() : context.validate_locals_wave(),
        use_refined ? context.validate_counts_refined() : context.validate_counts_wave(),
    };
}

void grow_zero(std::vector<Complex>& buffer, std::size_t count) {
    if (buffer.size() < count) {
        buffer.resize(count);
    }
    std::fill(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(count), Complex{});
}

// FFT slab 平面 (index_y,index_x) → 本地 C-order (x,y,z) 平面缓冲的全局 z 层。
void scatter_slab_plane(std::size_t global_z, std::size_t size_x, std::size_t size_y, std::size_t size_z,
                        const Complex* plane, Complex* grid_band) {
    for (std::size_t index_y = 0; index_y < size_y; ++index_y) {
        for (std::size_t index_x = 0; index_x < size_x; ++index_x) {
            grid_band[(index_x * size_y + index_y) * size_z + global_z] = plane[index_y * size_x + index_x];
        }
    }
}

// 本地 C-order 平面缓冲的全局 z 层 → FFT slab 平面 (index_y,index_x)。
void gather_slab_plane(Complex* dst, std::size_t global_z, std::size_t size_x, std::size_t size_y,
                       std::size_t size_z, const Complex* grid_band, bool accumulate) {
    for (std::size_t index_y = 0; index_y < size_y; ++index_y) {
        for (std::size_t index_x = 0; index_x < size_x; ++index_x) {
            const Complex value = grid_band[(index_x * size_y + index_y) * size_z + global_z];
            if (accumulate) {
                dst[index_y * size_x + index_x] += value;
            } else {
                dst[index_y * size_x + index_x] = value;
            }
        }
    }
}

// wave-39/W3I（ADR-0085 增补 A2）球格点纯稀疏路径的本地紧凑平面槽缓冲：维度 {nz_slots, ny, nx}
// （平面步长 = nx·ny，槽号 = `sparse_slot_of_z[global_z]`）；slab 平面内序同为 (index_y,index_x)
// ⇒ 槽 ↔ slab 平面是整块拷贝（零重排）。
void store_slab_plane_slot(std::size_t slot, std::size_t plane_stride, const Complex* plane,
                           Complex* grid_band) {
    std::copy(plane, plane + plane_stride, grid_band + slot * plane_stride);
}

void load_slab_plane_slot(std::size_t slot, std::size_t plane_stride, const Complex* grid_band,
                          Complex* dst) {
    std::copy(grid_band + slot * plane_stride, grid_band + (slot + 1U) * plane_stride, dst);
}

// pad+wrap 表线性下标 → 真实 (size_x,size_y,size_z) C-order 网格下标（wrap 端点折叠）。
std::int64_t padded_to_grid_offset(std::int64_t padded_index, std::size_t size_x, std::size_t size_y,
                                   std::size_t size_z) {
    const std::size_t padded_z = size_z + 1U;
    const std::size_t padded_y = size_y + 1U;
    const std::size_t index_x = static_cast<std::size_t>(padded_index) / (padded_y * padded_z);
    const std::size_t index_y = (static_cast<std::size_t>(padded_index) / padded_z) % padded_y;
    const std::size_t index_z = static_cast<std::size_t>(padded_index) % padded_z;
    return static_cast<std::int64_t>(((index_x % size_x) * size_y + (index_y % size_y)) * size_z + (index_z % size_z));
}

// setup 期一次性构建点集属主计划（静态确定性配平 + 非阻塞平面路由清单）。
void build_domain_point_plan(CpuCalculationContext& context, const BoxDomainPlan& plan,
                          DomainStencilKind stencil_kind, std::size_t entries_per_point,
                          const std::vector<std::size_t>& point_offsets,
                          const std::vector<std::size_t>& point_counts,
                          const std::vector<double>& int_weights,
                          std::span<const double> stencil_w, std::span<const double> stencil_offset_double,
                          DomainPointPlan& result) {
    const CommunicationDomain& cd = context.comm();
    const int nrank = cd.size();
    const int my_rank = cd.rank();
    const std::size_t size_z = plan.ngrid_z;
    const std::size_t total_points = int_weights.size();
    result = DomainPointPlan{};
    result.total_points = total_points;
    if (total_points == 0U) {
        result.needed_z.assign(size_z, 0U);
        return;
    }
    constexpr double MAX_EXACT_INT = 9007199254740992.0; // 2^53
    std::vector<std::int64_t> off64(stencil_offset_double.size());
    for (std::size_t i = 0; i < stencil_offset_double.size(); ++i) {
        const double value = stencil_offset_double[i];
        if (value < 0.0 || value >= MAX_EXACT_INT) {
            throw std::invalid_argument("box domain: stencil 偏移超出 f64 精确整数范围");
        }
        off64[i] = static_cast<std::int64_t>(value);
    }
    // wave-39/W3I（ADR-0085 增补 A2）：球格点紧凑张量积表（24 权 + 3 基下标/点）⇒ 纯稀疏
    // gather/scatter，needed_z 只取 owned 点 512 邻层真实 z 平面并集；uniform 路径逐字不变。
    const bool compact_regime = stencil_kind == DomainStencilKind::compactlagrange;
    if (stencil_w.size() != entries_per_point * total_points ||
        off64.size() != (compact_regime ? SPHERICAL_BASES : entries_per_point) * total_points) {
        throw std::invalid_argument("box domain: stencil 权重/偏移表长与点数不符（须重跑 init_box_cache）");
    }
    const auto periodic_base_z = [size_z](std::int64_t base, std::int64_t shift) {
        std::int64_t value = (base + shift) % static_cast<std::int64_t>(size_z);
        if (value < 0) {
            value += static_cast<std::int64_t>(size_z);
        }
        return static_cast<std::size_t>(value);
    };
    if (compact_regime) {
        for (std::size_t point = 0; point < total_points; ++point) {
            const std::size_t cursor = SPHERICAL_BASES * point;
            if (off64[cursor] < 0 || off64[cursor] >= static_cast<std::int64_t>(plan.ngrid_x) ||
                off64[cursor + 1U] < 0 || off64[cursor + 1U] >= static_cast<std::int64_t>(plan.ngrid_y) ||
                off64[cursor + 2U] < 0 || off64[cursor + 2U] >= static_cast<std::int64_t>(size_z)) {
                throw std::invalid_argument("box domain: 球格点紧凑基下标越界");
            }
        }
    }

    // 节点选择阵（s=1 公度盒点）：纯取值/散射，无需全局样条导数 ⇒ 只需稀疏平面。
    // 非选择阵（Hermite 表路径）：CubicSpline3D 的 NOT_A_KNOT 三对角求解沿 z 全局耦合，
    // 稀疏平面无法逐位复现 W2 插值，故 needed_z 扩为全平面（精确但通信 O(N_grid)）。
    // 球格点（compact_regime）：512 项局部 Lagrange 纯稀疏，needed_z 只取 owned 点 512 邻层
    // 的真实 z 平面并集 ⇒ 恢复窄 halo（不再全 z 平面交换）。
    const std::vector<std::uint8_t> selection =
        compact_regime
            ? std::vector<std::uint8_t>{}
            : detect_selection_entries(total_points,
                                       std::span<const double>(stencil_w.data(), stencil_w.size()));
    const bool selection_regime = !selection.empty();

    // 静态确定性配平：按 (z_key, 全局点号) 稳定排序后按累计点数等分。
    std::vector<std::size_t> z_key(total_points, 0U);
    for (std::size_t point = 0; point < total_points; ++point) {
        if (compact_regime) {
            z_key[point] = periodic_base_z(off64[SPHERICAL_BASES * point + 2U], -3);
        } else {
            const std::int64_t first_offset = off64[entries_per_point * point];
            z_key[point] = static_cast<std::size_t>(
                padded_to_grid_offset(first_offset, plan.ngrid_x, plan.ngrid_y, size_z) %
                static_cast<std::int64_t>(size_z));
        }
    }
    std::vector<std::size_t> order(total_points);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t left_point, std::size_t right_point) {
        if (z_key[left_point] != z_key[right_point]) {
            return z_key[left_point] < z_key[right_point];
        }
        return left_point < right_point;
    });
    const std::size_t begin = (static_cast<std::size_t>(my_rank) * total_points) /
                              static_cast<std::size_t>(nrank);
    const std::size_t end = (static_cast<std::size_t>(my_rank) + 1U) * total_points /
                            static_cast<std::size_t>(nrank);
    std::vector<std::size_t> owned = order;
    std::sort(owned.begin() + static_cast<std::ptrdiff_t>(begin),
              owned.begin() + static_cast<std::ptrdiff_t>(end));
    result.owned_count = end - begin;
    result.owned_global_ids.assign(owned.begin() + static_cast<std::ptrdiff_t>(begin),
                                owned.begin() + static_cast<std::ptrdiff_t>(end));
    result.owned_stencil_w.reserve(entries_per_point * result.owned_count);
    result.owned_stencil_off.reserve(entries_per_point * result.owned_count);
    if (compact_regime) {
        result.compact_width = entries_per_point;
        result.owned_compact_w.reserve(entries_per_point * result.owned_count);
        result.owned_compact_base.reserve(SPHERICAL_BASES * result.owned_count);
        result.compact_z_slots.reserve(SPHERICAL_NODES * result.owned_count);
        result.sparse_slot_of_z.assign(size_z, size_z);
    }
    result.owned_int_weights.reserve(result.owned_count);
    result.owned_local_p.reserve(result.owned_count);
    result.owned_box.reserve(result.owned_count);
    result.needed_z.assign(size_z, 0U);
    result.box_own_range.assign(point_offsets.size() + 1U, 0U);

    for (const std::size_t global_p : result.owned_global_ids) {
        auto upper = std::upper_bound(point_offsets.begin(), point_offsets.end(), global_p);
        std::size_t box = static_cast<std::size_t>(upper - point_offsets.begin()) - 1U;
        if (box >= point_counts.size() ||
            global_p >= point_offsets[box] + point_counts[box]) {
            throw std::invalid_argument("box domain: 盒点全局下标与盒偏移表不符");
        }
        result.owned_box.push_back(box);
        result.owned_local_p.push_back(global_p - point_offsets[box]);
        result.owned_int_weights.push_back(int_weights[global_p]);
        if (compact_regime) {
            // 球格点窄 halo：本点 512 邻层的 z 平面并集（与首版 flat-512 的 needed_z 完全相同）。
            for (std::size_t node = 0; node < SPHERICAL_NODES; ++node) {
                const std::size_t global_z = periodic_base_z(
                    off64[SPHERICAL_BASES * global_p + 2U],
                    static_cast<std::int64_t>(node) - 3);
                result.needed_z[global_z] = 1U;
            }
        } else if (selection_regime) {
            const std::uint8_t entry = selection[global_p];
            const std::int64_t offset = off64[entries_per_point * global_p + entry];
            result.owned_selection.push_back(entry);
            result.owned_selection_off.push_back(
                padded_to_grid_offset(offset, plan.ngrid_x, plan.ngrid_y, size_z));
            result.needed_z[static_cast<std::size_t>(
                padded_to_grid_offset(offset, plan.ngrid_x, plan.ngrid_y, size_z) %
                static_cast<std::int64_t>(size_z))] = 1U;
        } else {
            std::fill(result.needed_z.begin(), result.needed_z.end(), 1U);
        }
        if (compact_regime) {
            const std::size_t w_cursor = entries_per_point * global_p;
            const std::size_t b_cursor = SPHERICAL_BASES * global_p;
            result.owned_compact_w.insert(result.owned_compact_w.end(),
                                          stencil_w.begin() + static_cast<std::ptrdiff_t>(w_cursor),
                                          stencil_w.begin() + static_cast<std::ptrdiff_t>(w_cursor + entries_per_point));
            result.owned_compact_base.insert(result.owned_compact_base.end(),
                                             off64.begin() + static_cast<std::ptrdiff_t>(b_cursor),
                                             off64.begin() + static_cast<std::ptrdiff_t>(b_cursor + SPHERICAL_BASES));
        } else {
            for (std::size_t entry = 0; entry < entries_per_point; ++entry) {
                result.owned_stencil_w.push_back(stencil_w[entries_per_point * global_p + entry]);
                result.owned_stencil_off.push_back(off64[entries_per_point * global_p + entry]);
            }
        }
        ++result.box_own_range[box + 1U];
    }
    for (std::size_t box = 0; box < point_offsets.size(); ++box) {
        result.box_own_range[box + 1U] += result.box_own_range[box];
    }
    if (compact_regime) {
        // 本地紧凑平面槽：needed 的全局 z 平面按升序编号 → slot；平面步长 = nx·ny。
        std::size_t slots = 0U;
        for (std::size_t global_plane = 0; global_plane < size_z; ++global_plane) {
            if (result.needed_z[global_plane] != 0U) {
                result.sparse_slot_of_z[global_plane] = slots;
                ++slots;
            }
        }
        result.sparse_plane_slots = slots;
        result.sparse_grid_points = slots * plan.ngrid_y * plan.ngrid_x;
        for (const std::size_t global_p : result.owned_global_ids) {
            const std::int64_t base_z = off64[SPHERICAL_BASES * global_p + 2U];
            for (std::size_t node = 0; node < SPHERICAL_NODES; ++node) {
                const std::size_t global_z = periodic_base_z(
                    base_z, static_cast<std::int64_t>(node) - 3);
                result.compact_z_slots.push_back(
                    static_cast<std::int64_t>(result.sparse_slot_of_z[global_z]));
            }
        }
    }

    // setup 期一次小整数集合通信，收集所有 rank 的 needed_z（非 act 内环）。
    std::vector<std::uint8_t> all_needed(static_cast<std::size_t>(nrank) * size_z, 0U);
    allgather(cd, result.needed_z.data(), size_z, all_needed.data());
    const std::size_t local_plane_start = plan.fft_plane_start[static_cast<std::size_t>(my_rank)];
    // 接收侧：每个非本地 needed 平面恰一次（不随 other_rank 重复）。
    for (std::size_t global_plane = 0; global_plane < size_z; ++global_plane) {
        const std::size_t owner = plan.fft_owner_of_z[global_plane];
        if (owner != static_cast<std::size_t>(my_rank) && result.needed_z[global_plane] != 0U) {
            result.wave_recv.push_back({static_cast<int>(owner), global_plane, global_plane});
            result.ket_send.push_back({static_cast<int>(owner), global_plane, global_plane});
        }
    }
    // 发送侧：对每个其它 rank，本 rank FFT 属主平面中对方需要的逐项发出。
    for (int other_rank = 0; other_rank < nrank; ++other_rank) {
        if (other_rank == my_rank) {
            continue;
        }
        const std::uint8_t* other_rank_needed =
            all_needed.data() + static_cast<std::size_t>(other_rank) * size_z;
        for (std::size_t global_plane = 0; global_plane < size_z; ++global_plane) {
            if (plan.fft_owner_of_z[global_plane] == static_cast<std::size_t>(my_rank) &&
                other_rank_needed[global_plane] != 0U) {
                result.wave_send.push_back(
                    {other_rank, global_plane, global_plane - local_plane_start});
                result.ket_recv.push_back(
                    {other_rank, global_plane, global_plane - local_plane_start});
            }
        }
    }
    const auto by_rank_plane = [](const PlaneTransfer& left_transfer,
                                  const PlaneTransfer& right_transfer) {
        if (left_transfer.other_rank != right_transfer.other_rank) {
            return left_transfer.other_rank < right_transfer.other_rank;
        }
        return left_transfer.global_z < right_transfer.global_z;
    };
    std::sort(result.wave_recv.begin(), result.wave_recv.end(), by_rank_plane);
    std::sort(result.wave_send.begin(), result.wave_send.end(), by_rank_plane);
    std::sort(result.ket_send.begin(), result.ket_send.end(), by_rank_plane);
    std::sort(result.ket_recv.begin(), result.ket_recv.end(), by_rank_plane);
}

// bra 侧 domain W：系数 (batch, ng_local) → 本 rank owned 点 ψ (batch, owned_count)。
void domain_w_apply(CpuCalculationContext& context, const DomainFftRoute& fft, BoxDomainPlan& plan,
                    const DomainPointPlan& point_plan, const DenseMatrix& coefficients,
                    std::span<Complex> psi_owned) {
    const CommunicationDomain& cd = context.comm();
    const std::size_t batch = coefficients.rows();
    const std::size_t size_x = plan.ngrid_x;
    const std::size_t size_y = plan.ngrid_y;
    const std::size_t size_z = plan.ngrid_z;
    const std::size_t stride = plan.plane_stride;
    const std::size_t grid_points = plan.grid_points;
    const bool sparse = point_plan.compact_width != 0U;
    const std::size_t band_points = sparse ? point_plan.sparse_grid_points : grid_points;
    const std::size_t ng = coefficients.cols();
    const int my_rank = cd.rank();
    DomainScratch& scratch = plan.scratch;
    grow_zero(scratch.plane_buf, batch * band_points);
    grow_zero(scratch.fft_slab, fft.part.nplane_local * stride);
    grow_zero(scratch.recv_buf, point_plan.wave_recv.size() * stride);
    scratch.requests.clear();

    for (std::size_t ib = 0; ib < batch; ++ib) {
        fft_g_to_grid(cd, fft.part, fft.map, size_x, size_y, size_z, fft.sticks,
                      std::span<const Complex>(coefficients.data() + ib * ng, ng),
                      std::span<Complex>(scratch.fft_slab.data(), fft.part.nplane_local * stride),
                      fft.slab_work, fft.stick_work, fft.send_buf, fft.recv_buf, fft.plans,
                      fft.taken_scratch, fft.locals_scratch, fft.counts_scratch);
        Complex* grid_band = scratch.plane_buf.data() + ib * band_points;
        for (std::size_t local_plane = 0; local_plane < fft.part.nplane_local; ++local_plane) {
            const std::size_t global_plane = fft.part.plane_start[static_cast<std::size_t>(my_rank)] + local_plane;
            if (point_plan.needed_z[global_plane] != 0U) {
                if (sparse) {
                    store_slab_plane_slot(point_plan.sparse_slot_of_z[global_plane], stride,
                                          scratch.fft_slab.data() + local_plane * stride, grid_band);
                } else {
                    scatter_slab_plane(global_plane, size_x, size_y, size_z,
                                       scratch.fft_slab.data() + local_plane * stride, grid_band);
                }
            }
        }
        // 先全部 post irecv，再全部 post isend，最后统一 wait（零死锁）。
        for (std::size_t k = 0; k < point_plan.wave_recv.size(); ++k) {
            scratch.requests.emplace_back(irecv(cd, scratch.recv_buf.data() + k * stride, stride,
                                           point_plan.wave_recv[k].other_rank, TAG_DOMAIN_WAVE));
        }
        for (const PlaneTransfer& item : point_plan.wave_send) {
            scratch.requests.emplace_back(isend(cd, scratch.fft_slab.data() + item.local_idx * stride, stride,
                                           item.other_rank, TAG_DOMAIN_WAVE));
        }
        for (MpiRequest& request : scratch.requests) {
            request.wait();
        }
        scratch.requests.clear();
        for (std::size_t k = 0; k < point_plan.wave_recv.size(); ++k) {
            if (sparse) {
                store_slab_plane_slot(point_plan.sparse_slot_of_z[point_plan.wave_recv[k].global_z],
                                      stride, scratch.recv_buf.data() + k * stride, grid_band);
            } else {
                scatter_slab_plane(point_plan.wave_recv[k].global_z, size_x, size_y, size_z,
                                   scratch.recv_buf.data() + k * stride, grid_band);
            }
        }
    }
    std::array<std::uint64_t, 10>& stats = context.mutable_box_domain_stats();
    stats[5] += static_cast<std::uint64_t>(point_plan.wave_send.size()) * stride * sizeof(Complex) * batch;
    stats[6] += static_cast<std::uint64_t>(point_plan.wave_recv.size()) * stride * sizeof(Complex) * batch;

    const std::array<std::size_t, 3> grid_shape{size_x, size_y, size_z};
    if (sparse) {
        points_compact_gather(
            std::span<const double>(point_plan.owned_compact_w.data(),
                                    point_plan.owned_compact_w.size()),
            std::span<const std::int64_t>(point_plan.owned_compact_base.data(),
                                          point_plan.owned_compact_base.size()),
            std::span<const std::int64_t>(point_plan.compact_z_slots.data(),
                                          point_plan.compact_z_slots.size()),
            point_plan.owned_count, size_x, size_y, point_plan.sparse_plane_slots,
            std::span<const Complex>(scratch.plane_buf.data(), batch * band_points),
            batch, psi_owned);
    } else if (!point_plan.owned_selection.empty()) {
        for (std::size_t ib = 0; ib < batch; ++ib) {
            const Complex* grid_band = scratch.plane_buf.data() + ib * grid_points;
            for (std::size_t j = 0; j < point_plan.owned_count; ++j) {
                psi_owned[ib * point_plan.owned_count + j] =
                    grid_band[static_cast<std::size_t>(point_plan.owned_selection_off[j])];
            }
        }
    } else {
        upload_points_from_grid(grid_shape, point_plan.owned_count,
                                std::span<const double>(point_plan.owned_stencil_w.data(),
                                                        point_plan.owned_stencil_w.size()),
                                std::span<const std::int64_t>(point_plan.owned_stencil_off.data(),
                                                              point_plan.owned_stencil_off.size()),
                                std::span<const Complex>(scratch.plane_buf.data(), batch * grid_points),
                                batch, psi_owned);
    }
}

// ket 侧 domain Wᵀ：owned 点场 (batch, owned_count) → applied += scale·FFT 回变换。
void domain_transpose_apply(CpuCalculationContext& context, const DomainFftRoute& fft, BoxDomainPlan& plan,
                     const DomainPointPlan& point_plan, std::span<const Complex> owned_values, std::size_t batch,
                     double scale, DenseMatrix& applied) {
    const CommunicationDomain& cd = context.comm();
    const std::size_t size_x = plan.ngrid_x;
    const std::size_t size_y = plan.ngrid_y;
    const std::size_t size_z = plan.ngrid_z;
    const std::size_t stride = plan.plane_stride;
    const std::size_t grid_points = plan.grid_points;
    const bool sparse = point_plan.compact_width != 0U;
    const std::size_t band_points = sparse ? point_plan.sparse_grid_points : grid_points;
    const std::size_t ng = applied.cols();
    const int my_rank = cd.rank();
    DomainScratch& scratch = plan.scratch;
    grow_zero(scratch.plane_buf, batch * band_points);
    grow_zero(scratch.fft_slab_acc, batch * fft.part.nplane_local * stride);
    grow_zero(scratch.send_buf, point_plan.ket_send.size() * stride);
    grow_zero(scratch.recv_buf, point_plan.ket_recv.size() * stride);
    grow_zero(scratch.band_g, ng);
    scratch.requests.clear();

    const std::array<std::size_t, 3> grid_shape{size_x, size_y, size_z};
    if (sparse) {
        points_compact_scatter(
            std::span<const double>(point_plan.owned_compact_w.data(),
                                    point_plan.owned_compact_w.size()),
            std::span<const std::int64_t>(point_plan.owned_compact_base.data(),
                                          point_plan.owned_compact_base.size()),
            std::span<const std::int64_t>(point_plan.compact_z_slots.data(),
                                          point_plan.compact_z_slots.size()),
            point_plan.owned_count, size_x, size_y, point_plan.sparse_plane_slots,
            owned_values, batch,
            std::span<Complex>(scratch.plane_buf.data(), batch * band_points));
    } else {
        accumulate_points_to_grid(point_plan.owned_count, grid_shape,
                                  std::span<const double>(point_plan.owned_stencil_w.data(),
                                                          point_plan.owned_stencil_w.size()),
                                  std::span<const std::int64_t>(point_plan.owned_stencil_off.data(),
                                                                point_plan.owned_stencil_off.size()),
                                  std::span<const std::uint8_t>(point_plan.owned_selection.data(),
                                                                point_plan.owned_selection.size()),
                                  owned_values, batch,
                                  std::span<Complex>(scratch.plane_buf.data(), batch * band_points));
    }

    for (std::size_t ib = 0; ib < batch; ++ib) {
        const Complex* grid_band = scratch.plane_buf.data() + ib * band_points;
        Complex* slab_band = scratch.fft_slab_acc.data() + ib * fft.part.nplane_local * stride;
        for (std::size_t local_plane = 0; local_plane < fft.part.nplane_local; ++local_plane) {
            const std::size_t global_plane = fft.part.plane_start[static_cast<std::size_t>(my_rank)] + local_plane;
            if (point_plan.needed_z[global_plane] != 0U) {
                if (sparse) {
                    load_slab_plane_slot(point_plan.sparse_slot_of_z[global_plane], stride, grid_band,
                                         slab_band + local_plane * stride);
                } else {
                    gather_slab_plane(slab_band + local_plane * stride, global_plane, size_x, size_y, size_z, grid_band, false);
                }
            }
        }
        for (std::size_t k = 0; k < point_plan.ket_send.size(); ++k) {
            if (sparse) {
                load_slab_plane_slot(point_plan.sparse_slot_of_z[point_plan.ket_send[k].global_z],
                                     stride, grid_band, scratch.send_buf.data() + k * stride);
            } else {
                gather_slab_plane(scratch.send_buf.data() + k * stride, point_plan.ket_send[k].global_z, size_x, size_y,
                                  size_z, grid_band, false);
            }
        }
        for (std::size_t k = 0; k < point_plan.ket_recv.size(); ++k) {
            scratch.requests.emplace_back(irecv(cd, scratch.recv_buf.data() + k * stride, stride,
                                           point_plan.ket_recv[k].other_rank, TAG_DOMAIN_KET));
        }
        for (std::size_t k = 0; k < point_plan.ket_send.size(); ++k) {
            scratch.requests.emplace_back(isend(cd, scratch.send_buf.data() + k * stride, stride,
                                           point_plan.ket_send[k].other_rank, TAG_DOMAIN_KET));
        }
        for (MpiRequest& request : scratch.requests) {
            request.wait();
        }
        scratch.requests.clear();
        for (std::size_t k = 0; k < point_plan.ket_recv.size(); ++k) {
            Complex* dst = slab_band + point_plan.ket_recv[k].local_idx * stride;
            const Complex* src = scratch.recv_buf.data() + k * stride;
            for (std::size_t element = 0; element < stride; ++element) {
                dst[element] += src[element];
            }
        }
        fft_grid_to_g(cd, fft.part, fft.map, size_x, size_y, size_z, fft.sticks,
                      std::span<const Complex>(slab_band, fft.part.nplane_local * stride),
                      std::span<Complex>(scratch.band_g.data(), ng), fft.slab_work, fft.stick_work,
                      fft.send_buf, fft.recv_buf, fft.plans, fft.taken_scratch, fft.locals_scratch,
                      fft.counts_scratch);
        Complex* output = applied.data() + ib * ng;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            output[ig] += scratch.band_g[ig] * scale;
        }
    }
    std::array<std::uint64_t, 10>& stats = context.mutable_box_domain_stats();
    stats[5] += static_cast<std::uint64_t>(point_plan.ket_send.size()) * stride * sizeof(Complex) * batch;
    stats[6] += static_cast<std::uint64_t>(point_plan.ket_recv.size()) * stride * sizeof(Complex) * batch;
}

struct KappaCouplingData {
    std::vector<std::size_t> point_offsets;
    std::vector<std::size_t> point_counts;
    std::vector<double> point_weights;
    std::vector<std::int64_t> flat_index;
    std::vector<std::int64_t> row_offsets;
    std::vector<std::int64_t> row_counts;
    std::vector<std::int64_t> inv_perm;
    std::span<const double> beta_y;
    std::span<const std::span<const double>> blocks;
    std::span<const std::size_t> block_offsets;
    std::size_t total_flat_rows = 0;
    double c_kb = 0.0;
};

KappaCouplingData validate_kappa_coupling(CpuCalculationContext& context, bool kb_spherical,
                        const BoxHpsiLayout& layout, std::size_t stencil_npt) {
    KappaCouplingData coupling;
    const std::size_t box_count = context.boxes_count();
    const auto box_grid_offsets = context.box_grid_offsets();
    const auto box_grid_weights = context.box_grid_weights();
    const auto box_species = context.box_species();
    const auto spherical_offsets = context.box_spherical_offsets();
    const auto spherical_weights =
        context.box_spherical_ready() ? context.box_spherical_weights() : std::span<double>{};
    const std::size_t total_uniform_points =
        box_grid_offsets.empty() ? 0U : box_grid_offsets.back();
    const std::size_t total_spherical_points =
        static_cast<std::size_t>(context.spherical_stencil_points());
    coupling.row_offsets = layout.row_offsets;
    coupling.row_counts = layout.row_counts;
    coupling.flat_index = layout.flat_index;
    coupling.beta_y = kb_spherical ? context.box_beta_y_spherical() : context.box_beta_y_uniform();
    if (coupling.row_offsets.size() != box_count + 1U || coupling.row_counts.size() != box_count ||
        coupling.flat_index.size() != context.kb_rank() || coupling.row_offsets.front() != 0 ||
        coupling.row_offsets.back() != static_cast<std::int64_t>(coupling.beta_y.size())) {
        throw std::invalid_argument("box Hpsi 的 S2 行表布局与驻留盒表不符（须重跑 init_box_cache）");
    }
    coupling.point_offsets.assign(box_count, 0U);
    coupling.point_counts.assign(box_count, 0U);
    std::size_t total_kb_points = 0U;
    if (kb_spherical) {
        if (spherical_offsets.empty() || box_species.size() != box_count) {
            throw std::invalid_argument("box Hpsi 的球格点偏移表未就绪（须先 setup 球格点）");
        }
        coupling.point_weights.reserve(total_spherical_points);
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            const std::size_t count = spherical_offsets[kappa + 1U] - spherical_offsets[kappa];
            coupling.point_offsets[box] = total_kb_points;
            coupling.point_counts[box] = count;
            for (std::size_t point = 0; point < count; ++point) {
                coupling.point_weights.push_back(spherical_weights[spherical_offsets[kappa] + point]);
            }
            total_kb_points += count;
        }
    } else {
        if (box_grid_offsets.size() != box_count + 1U ||
            box_grid_weights.size() != total_uniform_points ||
            context.box_short_values().size() != total_uniform_points) {
            throw std::invalid_argument("box Hpsi 的均匀盒点表与盒数不符（须重跑 init_box_cache）");
        }
        coupling.point_weights.assign(box_grid_weights.begin(), box_grid_weights.end());
        total_kb_points = total_uniform_points;
        for (std::size_t box = 0; box < box_count; ++box) {
            coupling.point_offsets[box] = box_grid_offsets[box];
            coupling.point_counts[box] = box_grid_offsets[box + 1U] - box_grid_offsets[box];
        }
    }
    // ADR-0085 D4：flat_index 处在**逐盒行相接的行空间**（长 Σ_b row_counts[b]），
    // row_offsets 是 β·Y 元素表偏移（长 Σ_b row_counts[b]·npt_b ⇒ row_offsets.back() == beta_y.size()）。
    // 旧实现把 row_offsets（元素偏移）当 flat 下标，多盒（npt_b>1）时会漏掉后续盒的 KB 贡献。
    std::size_t total_rows = 0U;
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
        if (row_count * coupling.point_counts[box] !=
            static_cast<std::size_t>(coupling.row_offsets[box + 1U] - coupling.row_offsets[box])) {
            throw std::invalid_argument("box Hpsi 的 S2 行数与盒点数不符（须重跑 init_box_cache）");
        }
        total_rows += row_count;
    }
    coupling.total_flat_rows = total_rows;
    for (const std::int64_t value : coupling.flat_index) {
        if (value < 0 || static_cast<std::size_t>(value) >= coupling.total_flat_rows) {
            throw std::invalid_argument("box Hpsi 的 KB 行下标超出逐盒行表行数（须重跑 init_box_cache）");
        }
    }
    if (coupling.flat_index.size() == coupling.total_flat_rows) {
        std::vector<bool> visited(coupling.total_flat_rows, false);
        bool is_permutation = true;
        for (const std::int64_t value : coupling.flat_index) {
            if (visited[static_cast<std::size_t>(value)]) {
                is_permutation = false;
                break;
            }
            visited[static_cast<std::size_t>(value)] = true;
        }
        if (is_permutation) {
            coupling.inv_perm.resize(coupling.total_flat_rows);
            for (std::size_t column = 0; column < coupling.flat_index.size(); ++column) {
                coupling.inv_perm[static_cast<std::size_t>(coupling.flat_index[column])] = column;
            }
        }
    }
    coupling.blocks = context.kb_c_block_views();
    coupling.block_offsets = context.kb_c_block_offsets();
    coupling.c_kb = static_cast<double>(stencil_npt) / context.volume();
    return coupling;
}

// 域计划公共外壳：全局网格形状 + 波 FFT 平面划分表（不填任何点集槽）。
std::shared_ptr<BoxDomainPlan> make_base_domain_plan(CpuCalculationContext& context) {
    const FftGridRankPartition& part = context.partition_wave();
    const std::size_t nrank = static_cast<std::size_t>(context.comm().size());
    const std::size_t size_z = context.ngrid_z();
    std::size_t total_part_planes = 0U;
    for (std::size_t rank_index = 0; rank_index < nrank; ++rank_index) {
        total_part_planes += part.nplane_per_rank[rank_index];
    }
    if (total_part_planes != size_z || part.nplane_per_rank.size() != nrank) {
        throw std::invalid_argument("box domain: FFT 平面划分总数与 stencil 网格 nz 不符");
    }
    auto plan = std::make_shared<BoxDomainPlan>();
    plan->ngrid_x = context.ngrid_x();
    plan->ngrid_y = context.ngrid_y();
    plan->ngrid_z = size_z;
    plan->plane_stride = plan->ngrid_x * plan->ngrid_y;
    plan->grid_points = plan->plane_stride * size_z;
    plan->fft_plane_start = part.plane_start;
    plan->fft_nplane_per_rank = part.nplane_per_rank;
    plan->fft_owner_of_z.assign(size_z, nrank);
    for (std::size_t rank_index = 0; rank_index < nrank; ++rank_index) {
        for (std::size_t local_plane = 0; local_plane < part.nplane_per_rank[rank_index];
             ++local_plane) {
            plan->fft_owner_of_z[part.plane_start[rank_index] + local_plane] = rank_index;
        }
    }
    return plan;
}

// 非加密（s=1）波网格域 FFT 路由：与 setup 全局网格/`map_wave(ik)` 同口径（G-A 不碰加密槽）。
DomainFftRoute make_wave_route(CpuCalculationContext& context, std::size_t ik) {
    return DomainFftRoute{
        context.comm(),
        context.partition_wave(),
        context.map_wave(ik),
        context.stick_columns_wave(),
        context.ngrid_x(),
        context.ngrid_y(),
        context.ngrid_z(),
        context.slab_work(),
        context.stick_work_wave(),
        context.send_buf(),
        context.recv_buf(),
        context.plans_wave(),
        context.validate_taken_wave(),
        context.validate_locals_wave(),
        context.validate_counts_wave(),
    };
}

} // namespace

std::shared_ptr<BoxDomainPlan> ensure_box_domain_plan(CpuCalculationContext& context) {
    if (context.box_domain_plan()) {
        return context.box_domain_plan();
    }
    const DomainFftRoute fft = make_domain_fft_route(context, 0U);
    const std::size_t nrank = static_cast<std::size_t>(fft.cd.size());
    const std::size_t size_z = fft.ngrid_z;
    std::size_t total_part_planes = 0U;
    for (std::size_t rank_index = 0; rank_index < nrank; ++rank_index) {
        total_part_planes += fft.part.nplane_per_rank[rank_index];
    }
    if (total_part_planes != size_z || fft.part.nplane_per_rank.size() != nrank) {
        throw std::invalid_argument("box domain: FFT 平面划分总数与 stencil 网格 nz 不符");
    }
    auto plan = std::make_shared<BoxDomainPlan>();
    plan->ngrid_x = fft.ngrid_x;
    plan->ngrid_y = fft.ngrid_y;
    plan->ngrid_z = size_z;
    plan->plane_stride = fft.ngrid_x * fft.ngrid_y;
    plan->grid_points = plan->plane_stride * size_z;
    plan->fft_plane_start = fft.part.plane_start;
    plan->fft_nplane_per_rank = fft.part.nplane_per_rank;
    plan->fft_owner_of_z.assign(size_z, nrank);
    for (std::size_t rank_index = 0; rank_index < nrank; ++rank_index) {
        for (std::size_t local_plane = 0; local_plane < fft.part.nplane_per_rank[rank_index]; ++local_plane) {
            plan->fft_owner_of_z[fft.part.plane_start[rank_index] + local_plane] = rank_index;
        }
    }

    const auto box_grid_offsets = context.box_grid_offsets();
    const auto box_grid_weights = context.box_grid_weights();
    const std::size_t box_count = context.boxes_count();
    std::vector<std::size_t> uniform_offsets(box_count, 0U);
    std::vector<std::size_t> uniform_counts(box_count, 0U);
    for (std::size_t box = 0; box < box_count; ++box) {
        uniform_offsets[box] = box_grid_offsets[box];
        uniform_counts[box] = box_grid_offsets[box + 1U] - box_grid_offsets[box];
    }
    std::vector<double> uniform_weights(box_grid_weights.begin(), box_grid_weights.end());
    build_domain_point_plan(context, *plan, DomainStencilKind::hermitepadded, 64U, uniform_offsets,
                            uniform_counts, uniform_weights, context.box_upload_weights(),
                            context.box_upload_offsets(), plan->uniform);
    context.record_uniform_owned(static_cast<std::uint64_t>(plan->uniform.owned_count));

    // 球格点点序与逐盒权重映射与 W2 box_hamiltonian.cpp 原段完全一致。
    const auto box_species = context.box_species();
    const auto spherical_offsets = context.box_spherical_offsets();
    const auto spherical_weights =
        context.box_spherical_ready() ? context.box_spherical_weights() : std::span<double>{};
    if (!spherical_offsets.empty() && box_species.size() == box_count) {
        std::vector<std::size_t> spherical_point_offsets(box_count, 0U);
        std::vector<std::size_t> spherical_point_counts(box_count, 0U);
        std::vector<double> spherical_int_weights;
        spherical_int_weights.reserve(context.spherical_stencil_points());
        std::size_t total_spherical = 0U;
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            const std::size_t count = spherical_offsets[kappa + 1U] - spherical_offsets[kappa];
            spherical_point_offsets[box] = total_spherical;
            spherical_point_counts[box] = count;
            for (std::size_t point = 0; point < count; ++point) {
                spherical_int_weights.push_back(spherical_weights[spherical_offsets[kappa] + point]);
            }
            total_spherical += count;
        }
        if (spherical_int_weights.size() == context.spherical_stencil_points() &&
            !context.spherical_upload_weights().empty()) {
            build_domain_point_plan(context, *plan, DomainStencilKind::compactlagrange,
                                    SPHERICAL_WEIGHTS, spherical_point_offsets,
                                    spherical_point_counts, spherical_int_weights,
                                    context.spherical_upload_weights(),
                                    context.spherical_upload_offsets(), plan->spherical);
        }
    }
    context.mutable_box_domain_plan() = plan;
    ++context.mutable_box_domain_stats()[0];
    return plan;
}

void box_domain_sr_apply(CpuCalculationContext& context, std::size_t ik,
                         const std::shared_ptr<BoxDomainPlan>& plan,
                         const DenseMatrix& coefficients, DenseMatrix& applied) {
    DomainPointPlan& point_plan = plan->uniform;
    const std::span<const double> v_sr = context.box_short_values();
    const std::size_t batch = coefficients.rows();
    if (batch == 0U || v_sr.empty()) {
        return;
    }
    const DomainFftRoute fft = make_domain_fft_route(context, ik);
    std::vector<Complex> psi_owned(batch * point_plan.owned_count);
    domain_w_apply(context, fft, *plan, point_plan, coefficients, psi_owned);
    std::vector<Complex> short_values(batch * point_plan.owned_count);
    for (std::size_t ib = 0; ib < batch; ++ib) {
        for (std::size_t j = 0; j < point_plan.owned_count; ++j) {
            short_values[ib * point_plan.owned_count + j] =
                psi_owned[ib * point_plan.owned_count + j] * v_sr[point_plan.owned_global_ids[j]];
        }
    }
    domain_transpose_apply(context, fft, *plan, point_plan, short_values, batch, 1.0, applied);
}

void box_domain_kb_apply(CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
                         const BoxHpsiLayout& layout,
                         const std::shared_ptr<BoxDomainPlan>& plan,
                         const DenseMatrix& coefficients, DenseMatrix& applied) {
    const DomainFftRoute fft = make_domain_fft_route(context, ik);
    const KappaCouplingData coupling = validate_kappa_coupling(context, kb_spherical, layout, plan->grid_points);
    DomainPointPlan& point_plan = kb_spherical ? plan->spherical : plan->uniform;
    const std::size_t batch = coefficients.rows();
    const std::size_t kb_rank = coupling.flat_index.size();
    const std::size_t total_flat_rows = coupling.total_flat_rows;
    std::vector<std::size_t> row_bases(coupling.row_counts.size() + 1U, 0U);
    for (std::size_t box = 0; box < coupling.row_counts.size(); ++box) {
        row_bases[box + 1U] =
            row_bases[box] + static_cast<std::size_t>(coupling.row_counts[box]);
    }
    std::array<std::uint64_t, 10>& stats = context.mutable_box_domain_stats();

    // 紧凑 flat Allreduce：全 rank 每次 KB apply 精确执行 1 次（total_flat_rows==0 亦一致）。
    std::vector<Complex> flat_local(batch * total_flat_rows, Complex{});
    std::vector<Complex> flat_sum(batch * total_flat_rows, Complex{});
    if (batch > 0U && kb_rank > 0U && total_flat_rows > 0U) {
        std::vector<Complex> psi_kb_owned(batch * point_plan.owned_count);
        domain_w_apply(context, fft, *plan, point_plan, coefficients, psi_kb_owned);
        for (std::size_t ib = 0; ib < batch; ++ib) {
            const Complex* psi_band = psi_kb_owned.data() + ib * point_plan.owned_count;
            Complex* flat_band = flat_local.data() + ib * total_flat_rows;
            for (std::size_t box = 0; box < coupling.point_offsets.size(); ++box) {
                const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
                const std::size_t npt = coupling.point_counts[box];
                const std::size_t element_start = static_cast<std::size_t>(coupling.row_offsets[box]);
                const std::size_t begin = point_plan.box_own_range[box];
                const std::size_t end = point_plan.box_own_range[box + 1U];
                for (std::size_t j = begin; j < end; ++j) {
                    const Complex weighted =
                        psi_band[j] * point_plan.owned_int_weights[j];
                    const double* beta_column = coupling.beta_y.data() + element_start +
                                         point_plan.owned_local_p[j];
                    const std::size_t row_base = row_bases[box];
                    for (std::size_t row = 0; row < row_count; ++row) {
                        flat_band[row_base + row] += beta_column[row * npt] * weighted;
                    }
                }
            }
        }
    }
    allreduce(fft.cd, flat_local.data(), flat_sum.data(), batch * total_flat_rows);
    ++stats[3];
    stats[4] += static_cast<std::uint64_t>(batch) * total_flat_rows * sizeof(Complex);
    if (batch == 0U || kb_rank == 0U || total_flat_rows == 0U) {
        return;
    }

    std::vector<Complex> a(batch * kb_rank);
    std::vector<Complex> d_a(batch * kb_rank);
    std::vector<Complex> box_field_owned(batch * point_plan.owned_count);
    for (std::size_t ib = 0; ib < batch; ++ib) {
        Complex* sum_band = flat_sum.data() + ib * total_flat_rows;
        Complex* a_band = a.data() + ib * kb_rank;
        Complex* d_a_band = d_a.data() + ib * kb_rank;
        for (std::size_t column = 0; column < kb_rank; ++column) {
            a_band[column] = sum_band[coupling.flat_index[column]];
        }
        for (std::size_t kappa = 0; kappa < coupling.blocks.size(); ++kappa) {
            const std::size_t begin = coupling.block_offsets[kappa];
            const std::size_t width = coupling.block_offsets[kappa + 1U] - begin;
            const double* block = coupling.blocks[kappa].data();
            for (std::size_t target = 0; target < width; ++target) {
                const double* coupling_row = block + target * width;
                Complex total{};
                for (std::size_t source = 0; source < width; ++source) {
                    total += coupling_row[source] * a_band[begin + source];
                }
                d_a_band[begin + target] = total;
            }
        }
        if (!coupling.inv_perm.empty()) {
            for (std::size_t row = 0; row < total_flat_rows; ++row) {
                sum_band[row] = d_a_band[coupling.inv_perm[row]];
            }
        } else {
            std::fill(sum_band, sum_band + total_flat_rows, Complex{});
            for (std::size_t column = 0; column < kb_rank; ++column) {
                sum_band[coupling.flat_index[column]] += d_a_band[column];
            }
        }
        for (std::size_t box = 0; box < coupling.point_offsets.size(); ++box) {
            const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
            const std::size_t npt = coupling.point_counts[box];
            const std::size_t element_start = static_cast<std::size_t>(coupling.row_offsets[box]);
            const std::size_t begin = point_plan.box_own_range[box];
            const std::size_t end = point_plan.box_own_range[box + 1U];
            for (std::size_t j = begin; j < end; ++j) {
                Complex total{};
                const double* beta_column = coupling.beta_y.data() + element_start + point_plan.owned_local_p[j];
                const std::size_t row_base = row_bases[box];
                for (std::size_t row = 0; row < row_count; ++row) {
                    total += sum_band[row_base + row] * beta_column[row * npt];
                }
                box_field_owned[ib * point_plan.owned_count + j] = total * point_plan.owned_int_weights[j];
            }
        }
    }
    domain_transpose_apply(context, fft, *plan, point_plan, box_field_owned, batch, coupling.c_kb, applied);
}

// ADR-0085 D4（W4-2）：盒力 SR/KB 两分项的属主空间分治本地部分和（同一域计划/同一 ψ 上盒；
// F_sr 恒用均匀盒点，F_kb 按 kb_spherical 选点集；两者合并后由调用方单次 allreduce）。
void box_domain_forces(CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
                       const BoxHpsiLayout& layout, const std::shared_ptr<BoxDomainPlan>& plan,
                       const DenseMatrix& coefficients, std::span<const double> band_weights,
                       std::span<double> short_partial, std::span<double> kb_partial) {
    const std::size_t natom = context.forces_natom();
    const std::size_t box_count = context.boxes_count();
    const std::size_t total = 3U * natom;
    if (short_partial.size() != total || kb_partial.size() != total) {
        throw std::invalid_argument("box_domain_forces: 输出缓冲须为 (natom,3)");
    }
    std::fill(short_partial.begin(), short_partial.end(), 0.0);
    std::fill(kb_partial.begin(), kb_partial.end(), 0.0);
    const std::size_t band_count = band_weights.size();
    if (natom == 0U || band_count == 0U) {
        return;
    }
    if (box_count != natom) {
        throw std::invalid_argument("box_domain_forces: 盒力要求一盒一原子（nbox == natom）");
    }
    if (static_cast<std::size_t>(coefficients.rows()) != band_count ||
        static_cast<std::size_t>(coefficients.cols()) != context.map_wave(ik).ngmax) {
        throw std::invalid_argument("box_domain_forces: 系数矩阵形状与带权/波映射不符");
    }
    const DomainFftRoute fft = make_domain_fft_route(context, ik);
    const DomainPointPlan& uniform_plan = plan->uniform;
    std::vector<Complex> psi_uniform;
    if (uniform_plan.total_points > 0U) {
        psi_uniform.assign(band_count * uniform_plan.owned_count, Complex{});
        domain_w_apply(context, fft, *plan, uniform_plan, coefficients, psi_uniform);
        const std::span<const double> short_gradient = context.box_short_gradient();
        if (short_gradient.size() != 3U * uniform_plan.total_points) {
            throw std::invalid_argument("box_domain_forces: v_sr 盒梯度表长与盒点数不符");
        }
        const double inverse_volume = 1.0 / context.volume();
        const std::size_t owned = uniform_plan.owned_count;
        for (std::size_t j = 0; j < owned; ++j) {
            const std::size_t box = uniform_plan.owned_box[j];
            const std::size_t global_p = uniform_plan.owned_global_ids[j];
            double weight_sum = 0.0;
            for (std::size_t band = 0; band < band_count; ++band) {
                const double weight = band_weights[band];
                if (weight == 0.0) {
                    continue;
                }
                weight_sum += weight * std::norm(psi_uniform[band * owned + j]);
            }
            if (weight_sum == 0.0) {
                continue;
            }
            const double factor = inverse_volume * uniform_plan.owned_int_weights[j] * weight_sum;
            double* target = short_partial.data() + 3U * box;
            target[0] += factor * short_gradient[3U * global_p];
            target[1] += factor * short_gradient[3U * global_p + 1U];
            target[2] += factor * short_gradient[3U * global_p + 2U];
        }
    }
    const KappaCouplingData coupling =
        validate_kappa_coupling(context, kb_spherical, layout, plan->grid_points);
    const DomainPointPlan& kb_plan = kb_spherical ? plan->spherical : plan->uniform;
    if (kb_plan.total_points == 0U) {
        if (kb_spherical) {
            throw std::invalid_argument("box_domain_forces: 球格点 KB 力要求已 setup 球格点");
        }
        return;
    }
    const std::size_t kb_rank = coupling.flat_index.size();
    if (kb_rank == 0U) {
        return;
    }
    const std::span<const double> gradient_table =
        kb_spherical ? context.box_beta_y_gradient() : context.beta_y_uniform_gradient();
    if (gradient_table.size() != 3U * coupling.beta_y.size()) {
        throw std::invalid_argument("box_domain_forces: β·Y 梯度表长与 β·Y 表不符（须重跑 init_box_cache）");
    }
    std::vector<std::size_t> row_bases(box_count + 1, std::size_t{0});
    for (std::size_t box = 0; box < box_count; ++box) {
        row_bases[box + 1U] = row_bases[box] + static_cast<std::size_t>(coupling.row_counts[box]);
    }
    const std::size_t total_rows = row_bases.back();
    if (total_rows == 0U) {
        return;
    }
    std::vector<Complex> psi_kb_storage;
    const Complex* psi_kb = psi_uniform.data();
    if (kb_spherical) {
        psi_kb_storage.assign(band_count * kb_plan.owned_count, Complex{});
        domain_w_apply(context, fft, *plan, kb_plan, coefficients, psi_kb_storage);
        psi_kb = psi_kb_storage.data();
    }
    const std::size_t owned = kb_plan.owned_count;
    std::vector<Complex> flat_local(band_count * total_rows, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        Complex* flat_band = flat_local.data() + band * total_rows;
        for (std::size_t j = 0; j < owned; ++j) {
            const std::size_t box = kb_plan.owned_box[j];
            const std::size_t local_p = kb_plan.owned_local_p[j];
            const std::size_t npt = coupling.point_counts[box];
            const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
            const std::size_t element_start = static_cast<std::size_t>(coupling.row_offsets[box]);
            const std::size_t row_base = row_bases[box];
            const Complex weighted = kb_plan.owned_int_weights[j] * psi_kb[band * owned + j];
            for (std::size_t row = 0; row < row_count; ++row) {
                flat_band[row_base + row] +=
                    coupling.beta_y[element_start + row * npt + local_p] * weighted;
            }
        }
    }
    std::vector<Complex> flat_sum(band_count * total_rows, Complex{});
    allreduce(fft.cd, flat_local.data(), flat_sum.data(), band_count * total_rows);
    std::vector<Complex> projection(band_count * kb_rank, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        for (std::size_t column = 0; column < kb_rank; ++column) {
            const std::size_t row = static_cast<std::size_t>(coupling.flat_index[column]);
            if (row >= total_rows) {
                throw std::invalid_argument("box_domain_forces: KB 行下标越界（须重跑 init_box_cache）");
            }
            projection[band * kb_rank + column] = flat_sum[band * total_rows + row];
        }
    }
    struct ColumnSlot {
        std::size_t column;
        std::size_t row_in_box;
    };
    std::vector<std::vector<ColumnSlot>> box_columns(box_count);
    std::vector<std::int32_t> atom_of_column(kb_rank, 0);
    for (std::size_t column = 0; column < kb_rank; ++column) {
        const std::size_t row = static_cast<std::size_t>(coupling.flat_index[column]);
        const auto upper = std::upper_bound(row_bases.begin(), row_bases.end(), row);
        if (upper == row_bases.begin()) {
            throw std::invalid_argument("box_domain_forces: KB 行下标不属于任何盒");
        }
        const std::size_t box =
            static_cast<std::size_t>(upper - row_bases.begin()) - 1U;
        if (box >= box_count || row >= row_bases[box + 1U]) {
            throw std::invalid_argument("box_domain_forces: KB 行下标不属于任何盒");
        }
        atom_of_column[column] = static_cast<std::int32_t>(box);
        box_columns[box].push_back(ColumnSlot{column, row - row_bases[box]});
    }
    std::vector<Complex> gradient_projection(band_count * kb_rank * 3, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        const Complex* psi_band = psi_kb + band * owned;
        for (std::size_t j = 0; j < owned; ++j) {
            const std::size_t box = kb_plan.owned_box[j];
            if (box_columns[box].empty()) {
                continue;
            }
            const std::size_t local_p = kb_plan.owned_local_p[j];
            const std::size_t npt = coupling.point_counts[box];
            const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
            const std::size_t element_start = static_cast<std::size_t>(coupling.row_offsets[box]);
            const Complex weighted = kb_plan.owned_int_weights[j] * psi_band[j];
            for (const ColumnSlot& slot : box_columns[box]) {
                if (slot.row_in_box >= row_count) {
                    throw std::invalid_argument("box_domain_forces: KB 行号超出盒 β·Y 行数");
                }
                Complex* u_value =
                    gradient_projection.data() + (band * kb_rank + slot.column) * 3U;
                for (std::size_t component = 0; component < 3U; ++component) {
                    const std::size_t index =
                        3U * element_start + (3U * slot.row_in_box + component) * npt + local_p;
                    // ∂A/∂R_a = −∫ ∇_r(β·Y) ψ（对固定盒点求导的两次负号之一在此体现）
                    u_value[component] -= weighted * gradient_table[index];
                }
            }
        }
    }
    std::vector<double> kb_local(total, 0.0);
    const BoxForceStatus status = calc_quadratic_force_contraction(
        projection, gradient_projection, coupling.blocks, coupling.block_offsets, atom_of_column,
        band_weights, -2.0 / context.volume(), natom, kb_local, 3U);
    if (status != BoxForceStatus::OK) {
        throw std::invalid_argument("box_domain_forces: KB 二次型力收缩核拒绝输入");
    }
    for (std::size_t index = 0; index < total; ++index) {
        kb_partial[index] += kb_local[index];
    }
}

// ADR-0085 D5（W5）：盒应变应力 SR/KB 两分项的属主空间分治本地部分和（同一域计划/同一 ψ 上盒；
// S_sr 恒用均匀盒点、S_kb 按 kb_spherical 选点集；两者合并后由调用方单次 12 元 allreduce）。
void box_domain_stress(CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
                       const BoxHpsiLayout& layout, const std::shared_ptr<BoxDomainPlan>& plan,
                       const DenseMatrix& coefficients, std::span<const double> band_weights,
                       std::span<double> short_partial, std::span<double> kb_partial,
                       double& kb_diagonal) {
    kb_diagonal = 0.0;
    if (short_partial.size() != 6U || kb_partial.size() != 6U) {
        throw std::invalid_argument("box_domain_stress: 输出缓冲须为 Voigt 6");
    }
    std::fill(short_partial.begin(), short_partial.end(), 0.0);
    std::fill(kb_partial.begin(), kb_partial.end(), 0.0);
    const std::size_t natom = context.forces_natom();
    const std::size_t box_count = context.boxes_count();
    const std::size_t band_count = band_weights.size();
    if (natom == 0U || band_count == 0U) {
        return;
    }
    if (box_count != natom) {
        throw std::invalid_argument("box_domain_stress: 盒应力要求一盒一原子（nbox == natom）");
    }
    if (static_cast<std::size_t>(coefficients.rows()) != band_count ||
        static_cast<std::size_t>(coefficients.cols()) != context.map_wave(ik).ngmax) {
        throw std::invalid_argument("box_domain_stress: 系数矩阵形状与带权/波映射不符");
    }
    const double volume = context.volume();
    const double inverse_volume_squared = 1.0 / (volume * volume);
    const DomainFftRoute fft = make_domain_fft_route(context, ik);
    const DomainPointPlan& uniform_plan = plan->uniform;
    const std::span<double> fixed_points = context.box_points();
    const std::span<double> positions_now = context.positions();
    std::vector<Complex> psi_uniform;
    if (uniform_plan.total_points > 0U) {
        psi_uniform.assign(band_count * uniform_plan.owned_count, Complex{});
        domain_w_apply(context, fft, *plan, uniform_plan, coefficients, psi_uniform);
        const std::span<const double> short_gradient = context.box_short_gradient();
        if (short_gradient.size() != 3U * uniform_plan.total_points ||
            fixed_points.size() != 3U * uniform_plan.total_points) {
            throw std::invalid_argument("box_domain_stress: v_sr 盒梯度/盒点表长与盒点数不符");
        }
        const std::size_t owned = uniform_plan.owned_count;
        std::vector<double> gradients(3U * owned, 0.0);
        std::vector<double> offsets(3U * owned, 0.0);
        std::vector<double> weights(owned, 0.0);
        for (std::size_t j = 0; j < owned; ++j) {
            const std::size_t box = uniform_plan.owned_box[j];
            const std::size_t global_p = uniform_plan.owned_global_ids[j];
            weights[j] = uniform_plan.owned_int_weights[j];
            for (std::size_t component = 0; component < 3U; ++component) {
                gradients[3U * j + component] = short_gradient[3U * global_p + component];
                offsets[3U * j + component] =
                    fixed_points[3U * global_p + component] - positions_now[3U * box + component];
            }
        }
        const BoxForceStatus short_status = calc_gradient_outer_stress(
            psi_uniform, weights, gradients, offsets, band_weights, inverse_volume_squared,
            short_partial);
        if (short_status != BoxForceStatus::OK) {
            throw std::invalid_argument("box_domain_stress: SR 外积应力收缩核拒绝输入");
        }
    }
    const KappaCouplingData coupling =
        validate_kappa_coupling(context, kb_spherical, layout, plan->grid_points);
    const DomainPointPlan& kb_plan = kb_spherical ? plan->spherical : plan->uniform;
    if (kb_plan.total_points == 0U) {
        if (kb_spherical) {
            throw std::invalid_argument("box_domain_stress: 球格点 KB 应力要求已 setup 球格点");
        }
        return;
    }
    const std::size_t kb_rank = coupling.flat_index.size();
    if (kb_rank == 0U) {
        return;
    }
    const std::span<const double> gradient_table =
        kb_spherical ? context.box_beta_y_gradient() : context.beta_y_uniform_gradient();
    if (gradient_table.size() != 3U * coupling.beta_y.size()) {
        throw std::invalid_argument(
            "box_domain_stress: β·Y 梯度表长与 β·Y 表不符（须重跑 init_box_cache）");
    }
    std::vector<std::size_t> row_bases(box_count + 1, std::size_t{0});
    for (std::size_t box = 0; box < box_count; ++box) {
        row_bases[box + 1U] = row_bases[box] + static_cast<std::size_t>(coupling.row_counts[box]);
    }
    const std::size_t total_rows = row_bases.back();
    if (total_rows == 0U) {
        return;
    }
    std::vector<Complex> psi_kb_storage;
    const Complex* psi_kb = psi_uniform.data();
    if (kb_spherical) {
        psi_kb_storage.assign(band_count * kb_plan.owned_count, Complex{});
        domain_w_apply(context, fft, *plan, kb_plan, coefficients, psi_kb_storage);
        psi_kb = psi_kb_storage.data();
    }
    const std::size_t owned = kb_plan.owned_count;
    std::vector<Complex> flat_local(band_count * total_rows, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        Complex* flat_band = flat_local.data() + band * total_rows;
        for (std::size_t j = 0; j < owned; ++j) {
            const std::size_t box = kb_plan.owned_box[j];
            const std::size_t local_p = kb_plan.owned_local_p[j];
            const std::size_t npt = coupling.point_counts[box];
            const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
            const std::size_t element_start = static_cast<std::size_t>(coupling.row_offsets[box]);
            const std::size_t row_base = row_bases[box];
            const Complex weighted = kb_plan.owned_int_weights[j] * psi_kb[band * owned + j];
            for (std::size_t row = 0; row < row_count; ++row) {
                flat_band[row_base + row] +=
                    coupling.beta_y[element_start + row * npt + local_p] * weighted;
            }
        }
    }
    std::vector<Complex> flat_sum(band_count * total_rows, Complex{});
    allreduce(fft.cd, flat_local.data(), flat_sum.data(), band_count * total_rows);
    std::vector<Complex> projection(band_count * kb_rank, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        for (std::size_t column = 0; column < kb_rank; ++column) {
            const std::size_t row = static_cast<std::size_t>(coupling.flat_index[column]);
            if (row >= total_rows) {
                throw std::invalid_argument(
                    "box_domain_stress: KB 行下标越界（须重跑 init_box_cache）");
            }
            projection[band * kb_rank + column] = flat_sum[band * total_rows + row];
        }
    }
    struct ColumnSlot {
        std::size_t column;
        std::size_t row_in_box;
    };
    std::vector<std::vector<ColumnSlot>> box_columns(box_count);
    for (std::size_t column = 0; column < kb_rank; ++column) {
        const std::size_t row = static_cast<std::size_t>(coupling.flat_index[column]);
        const auto upper = std::upper_bound(row_bases.begin(), row_bases.end(), row);
        if (upper == row_bases.begin()) {
            throw std::invalid_argument("box_domain_stress: KB 行下标不属于任何盒");
        }
        const std::size_t box = static_cast<std::size_t>(upper - row_bases.begin()) - 1U;
        if (box >= box_count || row >= row_bases[box + 1U]) {
            throw std::invalid_argument("box_domain_stress: KB 行下标不属于任何盒");
        }
        box_columns[box].push_back(ColumnSlot{column, row - row_bases[box]});
    }
    // 逐点相对偏移 u_p（S2 表的应变自变量）：uniform = 固定盒点 − 原子位置；
    // spherical = 球格点偏移 − (原子位置 − 固定锚中心)。
    std::vector<std::size_t> spherical_first(box_count, 0U);
    std::span<const double> spherical_points;
    if (kb_spherical) {
        const std::span<const std::size_t> offsets = context.box_spherical_offsets();
        const std::span<const std::uint32_t> box_species = context.box_species();
        const std::span<double> spherical_span = context.box_spherical_points();
        const std::span<const double> anchor_centers = context.box_anchor_centers();
        if (offsets.size() < 2U || box_species.size() != box_count ||
            anchor_centers.size() != 3U * box_count) {
            throw std::invalid_argument("box_domain_stress: 球格点偏移/锚中心表未就绪");
        }
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::uint32_t kappa = box_species[box];
            if (static_cast<std::size_t>(kappa) + 1U >= offsets.size()) {
                throw std::invalid_argument("box_domain_stress: 球格点物种标签越界");
            }
            spherical_first[box] = offsets[kappa];
        }
        spherical_points = std::span<const double>(spherical_span.data(),
                                                   spherical_span.size());
    }
    std::vector<Complex> gradient_projection(band_count * kb_rank * std::size_t{6}, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        const Complex* psi_band = psi_kb + band * owned;
        for (std::size_t j = 0; j < owned; ++j) {
            const std::size_t box = kb_plan.owned_box[j];
            if (box_columns[box].empty()) {
                continue;
            }
            const std::size_t local_p = kb_plan.owned_local_p[j];
            const std::size_t npt = coupling.point_counts[box];
            const std::size_t row_count = static_cast<std::size_t>(coupling.row_counts[box]);
            const std::size_t element_start = static_cast<std::size_t>(coupling.row_offsets[box]);
            const Complex weighted = kb_plan.owned_int_weights[j] * psi_band[j];
            double offset[3] = {0.0, 0.0, 0.0};
            for (std::size_t component = 0; component < 3U; ++component) {
                double point_value = 0.0;
                double anchor_shift = 0.0;
                if (kb_spherical) {
                    const std::size_t point_index =
                        spherical_first[box] + local_p;
                    if (3U * point_index + component >= spherical_points.size()) {
                        throw std::invalid_argument("box_domain_stress: 球格点偏移表越界");
                    }
                    point_value = spherical_points[3U * point_index + component];
                    anchor_shift = positions_now[3U * box + component] -
                                   context.box_anchor_centers()[3U * box + component];
                } else {
                    const std::size_t point_index = kb_plan.owned_global_ids[j];
                    point_value = fixed_points[3U * point_index + component];
                    anchor_shift = positions_now[3U * box + component];
                }
                offset[component] = point_value - anchor_shift;
            }
            for (const ColumnSlot& slot : box_columns[box]) {
                if (slot.row_in_box >= row_count) {
                    throw std::invalid_argument("box_domain_stress: KB 行号超出盒 β·Y 行数");
                }
                Complex* u_value =
                    gradient_projection.data() + (band * kb_rank + slot.column) * 6U;
                double gradient[3] = {0.0, 0.0, 0.0};
                for (std::size_t component = 0; component < 3U; ++component) {
                    const std::size_t index =
                        3U * element_start + (3U * slot.row_in_box + component) * npt + local_p;
                    gradient[component] = gradient_table[index];
                }
                // ∂f_row/∂h_α = ∇_r f_row · ∂u/∂h_α（对角 = g_i u_i；非对角 Voigt 半格 =
                // (g_i u_j + g_j u_i)/2），与 calc_strain_coupling_6 的 Voigt 序对齐。
                const double voigt[6] = {
                    gradient[0] * offset[0],
                    gradient[1] * offset[1],
                    gradient[2] * offset[2],
                    0.5 * (gradient[1] * offset[2] + gradient[2] * offset[1]),
                    0.5 * (gradient[0] * offset[2] + gradient[2] * offset[0]),
                    0.5 * (gradient[0] * offset[1] + gradient[1] * offset[0]),
                };
                for (std::size_t component = 0; component < 6U; ++component) {
                    u_value[component] += weighted * voigt[component];
                }
            }
        }
    }
    std::vector<std::int32_t> atom_of_column(kb_rank, 0);
    std::vector<double> kb_local(6, 0.0);
    const BoxForceStatus status = calc_quadratic_force_contraction(
        projection, gradient_projection, coupling.blocks, coupling.block_offsets,
        atom_of_column, band_weights, 2.0 * inverse_volume_squared, 1U, kb_local, 6U);
    if (status != BoxForceStatus::OK) {
        throw std::invalid_argument("box_domain_stress: KB 二次型应力收缩核拒绝输入");
    }
    for (std::size_t component = 0; component < 6U; ++component) {
        kb_partial[component] += kb_local[component];
    }
    // KB 对角体积项 Re Σ_n f_n A_n† D A_n / Ω²（∂(1/Ω)/∂h = −δ/Ω 与物理求积权 ∂w_p/∂h = δw_p
    // 合并后的净项）：A 已全局归约 ⇒ 各 rank 同值（全局标量），须在全局归约后按一次加上。
    double quality = 0.0;
    for (std::size_t band = 0; band < band_count; ++band) {
        const double weight = band_weights[band];
        if (weight == 0.0) {
            continue;
        }
        const Complex* a_band = projection.data() + band * kb_rank;
        for (std::size_t kappa = 0; kappa < coupling.blocks.size(); ++kappa) {
            const std::size_t begin = coupling.block_offsets[kappa];
            const std::size_t width = coupling.block_offsets[kappa + 1U] - begin;
            const double* block = coupling.blocks[kappa].data();
            for (std::size_t target = 0; target < width; ++target) {
                const double* block_row = block + target * width;
                Complex total{};
                for (std::size_t source = 0; source < width; ++source) {
                    total += block_row[source] * a_band[begin + source];
                }
                quality += weight * (std::conj(a_band[begin + target]) * total).real();
            }
        }
    }
    kb_diagonal = quality * inverse_volume_squared;
}

DavidsonApplier make_box_hpsi_applier(CpuCalculationContext& context, std::size_t ik,
                                      bool kb_spherical, BoxHpsiLayout layout) {
    const std::shared_ptr<BoxDomainPlan> domain_plan = ensure_box_domain_plan(context);
    (void)validate_kappa_coupling(context, kb_spherical, layout, domain_plan->grid_points);

    // 势格只在 applier 构造时组装一次；Davidson 内环固定势，零建势 FFT。
    const std::size_t npt_loc = context.partition_density().nplane_local * context.ngrid_x() *
                                context.ngrid_y();
    std::vector<Complex> potential_grid_box(npt_loc, Complex{});
    std::vector<Complex> vxc_complex(npt_loc, Complex{});
    std::vector<Complex> vxc_g(context.ng_local_density(), Complex{});
    calc_potential_grid(context.comm(), context.partition_density(), context.map_density(),
                        context.ngrid_x(), context.ngrid_y(), context.ngrid_z(),
                        context.stick_columns_density(), context.vh_g(), context.vxc_grid(),
                        context.vloc_lr_g(), potential_grid_box, vxc_complex, vxc_g,
                        context.slab_work(), context.stick_work_density(), context.send_buf(),
                        context.recv_buf(), context.plans_density(), context.validate_taken_density(),
                        context.validate_locals_density(), context.validate_counts_density());

    const std::span<const double> kinetic = context.kinetic(ik);
    const std::size_t ng = context.map_wave(ik).ngmax;

    return [&context, ik, kb_spherical, domain_plan, potential_grid_box, layout, kinetic,
            ng](const DenseMatrix& vectors, DenseMatrix& applied) {
        const std::size_t batch = vectors.rows();
        if (batch == 0) {
            return;
        }
        assert(vectors.cols() == ng && applied.rows() == batch && applied.cols() == ng &&
               "box Hpsi 的波函数/输出须紧凑 (nband, ng_w(ik))");
        std::fill(applied.data(), applied.data() + batch * ng, Complex{});

        adm::hpsi_kinetic({vectors.data(), batch * ng}, kinetic, batch,
                          {applied.data(), batch * ng});
        adm::hpsi_potential(
            context.comm(), context.partition_wave(), context.map_wave(ik), context.ngrid_x(),
            context.ngrid_y(), context.ngrid_z(), context.stick_columns_wave(),
            {vectors.data(), batch * ng}, batch, potential_grid_box,
            {applied.data(), batch * ng}, {context.band_potential().data(), ng},
            context.slab_work(), context.stick_work_wave(), context.send_buf(), context.recv_buf(),
            context.plans_wave(), context.validate_taken_wave(), context.validate_locals_wave(),
            context.validate_counts_wave());

        box_domain_sr_apply(context, ik, domain_plan, vectors, applied);
        box_domain_kb_apply(context, ik, kb_spherical, layout, domain_plan, vectors, applied);
    };
}

// ---- wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用任意点集紧凑 stencil 属主分治 W / Wᵀ ----
// 机制 G：与内置球格点路径共用 `domain_w_apply` / `domain_transpose_apply` 同一份 W/Wᵀ 核
// （窄 halo 平面交换 + `points_compact_gather`/`points_compact_scatter`），仅把点表来源换成
// 调用方驻留的通用紧凑表；不复制任何域 gather/scatter 代码，也不借用内置球格点槽。

std::shared_ptr<BoxDomainPlan> build_point_domain_plan(CpuCalculationContext& context,
                                                       std::span<const double> weights,
                                                       std::span<const std::int64_t> base,
                                                       std::size_t npoints) {
    if (weights.size() != SPHERICAL_WEIGHTS * npoints ||
        base.size() != SPHERICAL_BASES * npoints) {
        throw std::invalid_argument("build_point_domain_plan: 紧凑表长须为 24·npoints / 3·npoints");
    }
    const std::array<std::size_t, 3> extents{context.ngrid_x(), context.ngrid_y(),
                                            context.ngrid_z()};
    for (std::size_t point = 0; point < npoints; ++point) {
        for (std::size_t component = 0; component < 3U; ++component) {
            const std::int64_t value = base[3U * point + component];
            if (value < 0 || static_cast<std::size_t>(value) >= extents[component]) {
                throw std::invalid_argument("build_point_domain_plan: 基格点下标为负或越界");
            }
        }
    }
    std::shared_ptr<BoxDomainPlan> plan = make_base_domain_plan(context);
    std::vector<double> offset_double(base.size(), 0.0);
    for (std::size_t index = 0; index < base.size(); ++index) {
        offset_double[index] = static_cast<double>(base[index]);
    }
    const std::vector<std::size_t> point_offsets{0U};
    const std::vector<std::size_t> point_counts{npoints};
    const std::vector<double> int_weights(npoints, 1.0);
    build_domain_point_plan(context, *plan, DomainStencilKind::compactlagrange, SPHERICAL_WEIGHTS,
                            point_offsets, point_counts, int_weights, weights, offset_double,
                            plan->generic);
    if (plan->generic.total_points != npoints ||
        plan->generic.owned_compact_w.size() != SPHERICAL_WEIGHTS * plan->generic.owned_count ||
        plan->generic.owned_compact_base.size() != SPHERICAL_BASES * plan->generic.owned_count) {
        throw std::invalid_argument("build_point_domain_plan: 域点计划与紧凑表不符");
    }
    return plan;
}

std::uint64_t store_point_stencil(CpuCalculationContext& context,
                                  std::span<const double> weights,
                                  std::span<const std::int64_t> base, std::size_t npoints) {
    std::shared_ptr<BoxDomainPlan> plan =
        build_point_domain_plan(context, weights, base, npoints);
    auto& plans = context.point_stencil_plans();
    std::uint64_t& seed = context.mutable_point_stencil_seed();
    while (plans.size() >= POINT_STENCIL_SLOT_LIMIT) {
        plans.erase(plans.begin());
    }
    const std::uint64_t token = seed;
    ++seed;
    plans.emplace(token, std::move(plan));
    return token;
}

std::size_t point_plan_count(const std::shared_ptr<BoxDomainPlan>& plan) {
    if (!plan) {
        throw std::invalid_argument("point_plan_count: 域计划为空");
    }
    return plan->generic.total_points;
}

const std::shared_ptr<BoxDomainPlan>& point_stencil_plan(CpuCalculationContext& context,
                                                         std::uint64_t token) {
    auto& plans = context.point_stencil_plans();
    const auto found = plans.find(token);
    if (found == plans.end()) {
        throw std::invalid_argument("point_stencil_plan: 未知 stencil token " +
                                    std::to_string(token));
    }
    return found->second;
}

void point_domain_gather(CpuCalculationContext& context, std::size_t ik,
                         const std::shared_ptr<BoxDomainPlan>& plan,
                         const DenseMatrix& coefficients, std::span<Complex> point_values) {
    if (!plan) {
        throw std::invalid_argument("point_domain_gather: 域计划为空");
    }
    const DomainPointPlan& point_plan = plan->generic;
    const std::size_t batch = coefficients.rows();
    const std::size_t total = point_plan.total_points;
    if (point_values.size() != batch * total) {
        throw std::invalid_argument("point_domain_gather: point_values 长须为 nband·npoints");
    }
    if (static_cast<std::size_t>(coefficients.cols()) != context.map_wave(ik).ngmax ||
        plan->ngrid_x != context.ngrid_x() || plan->ngrid_y != context.ngrid_y() ||
        plan->ngrid_z != context.ngrid_z()) {
        throw std::invalid_argument("point_domain_gather: 系数列数或网格形状与驻留计划不符");
    }
    if (batch == 0U || total == 0U) {
        return;
    }
    const DomainFftRoute fft = make_wave_route(context, ik);
    std::vector<Complex> owned_values(batch * point_plan.owned_count, Complex{});
    domain_w_apply(context, fft, *plan, point_plan, coefficients, owned_values);
    std::vector<Complex> local_global(batch * total, Complex{});
    for (std::size_t j = 0; j < point_plan.owned_count; ++j) {
        const std::size_t global_point = point_plan.owned_global_ids[j];
        for (std::size_t band = 0; band < batch; ++band) {
            local_global[band * total + global_point] =
                owned_values[band * point_plan.owned_count + j];
        }
    }
    // 点值规模（nband·npoints）小 allreduce：各 rank 拿到同一份全局点序点值（非全网格集合通信）。
    std::vector<Complex> summed(batch * total, Complex{});
    allreduce(fft.cd, local_global.data(), summed.data(), batch * total);
    std::copy(summed.begin(), summed.end(), point_values.begin());
}

void point_domain_scatter(CpuCalculationContext& context, std::size_t ik,
                          const std::shared_ptr<BoxDomainPlan>& plan,
                          std::span<const Complex> point_values, std::size_t batch, double scale,
                          DenseMatrix& applied) {
    if (!plan) {
        throw std::invalid_argument("point_domain_scatter: 域计划为空");
    }
    const DomainPointPlan& point_plan = plan->generic;
    const std::size_t total = point_plan.total_points;
    if (point_values.size() != batch * total) {
        throw std::invalid_argument("point_domain_scatter: point_values 长须为 nband·npoints");
    }
    if (static_cast<std::size_t>(applied.rows()) != batch ||
        static_cast<std::size_t>(applied.cols()) != context.map_wave(ik).ngmax ||
        plan->ngrid_x != context.ngrid_x() || plan->ngrid_y != context.ngrid_y() ||
        plan->ngrid_z != context.ngrid_z()) {
        throw std::invalid_argument("point_domain_scatter: 输出形状或网格与驻留计划不符");
    }
    if (batch == 0U || total == 0U) {
        return;
    }
    const DomainFftRoute fft = make_wave_route(context, ik);
    std::vector<Complex> owned_values(batch * point_plan.owned_count, Complex{});
    for (std::size_t j = 0; j < point_plan.owned_count; ++j) {
        const std::size_t global_point = point_plan.owned_global_ids[j];
        for (std::size_t band = 0; band < batch; ++band) {
            owned_values[band * point_plan.owned_count + j] =
                point_values[band * total + global_point];
        }
    }
    domain_transpose_apply(context, fft, *plan, point_plan, owned_values, batch, scale, applied);
}

} // namespace adm
