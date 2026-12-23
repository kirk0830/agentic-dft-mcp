#include "adm/pw/box_fft.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

#include "box_grid_parse.h"

// wave-22/B3：批量盒局域 3D FFT 核。
//
// 机器映射（复用唯一 FFT 实现 `adm/fft/fft_kernel.h`，无第二套 FFT）：
//   - 盒内 C-order（z 最快）数组 `[ix][iy][iz]` 的展平序 == FFT 核的 z-slab 布局
//     `[iz_k][iy_k][ix_k]`（x 最快）在轴重标 `(ix_k = iz, iy_k = iy, iz_k = ix)` 下逐字节相同；
//     核维度取 `(ngrid_x_k, ngrid_y_k, ngrid_z_k) = (size_z, size_y, size_x)`。
//   - 本 rank 单例域（P=1）上全部 (iy_k, ix_k) 列都是 stick（ns_total = size_y·size_z、长
//   size_x），
//     每盒一份既有 `make_fft_plans` plan 缓存 + 工作缓冲；map 的 `g_index_fft` 按盒内 C-order
//     输出行 `(frequency_x,frequency_y,frequency_z)` 指向 `stick(frequency_z,frequency_y)·size_x +
//     frequency_x`，于是 `fft_grid_to_g` 的散出顺序恰为 盒内 C-order，且其 `fft_g_to_grid` 写回
//     slab 的线性序 = 盒内 C-order。
//   - 反向同理；归一化由核本身给出（forward = fftn/nb，backward = nb·ifftn）。
//
// 线程模型：prepare 建 `worker_count = max(1, omp_get_max_threads())` 个 worker 副本
// （每盒每 worker 一对工作缓冲 + 一套 FFTW plan；plan 绑定缓冲地址的既有约束）；批量核按
// (box, band) 分任务、每任务独占自己的输出槽与 worker 副本 ⇒ 逐位与线程数无关。
namespace adm {

using Complex = std::complex<double>;

namespace {

struct WorkerWorkspace {
    Buffer<Complex> slab_work;
    Buffer<Complex> stick_work;
    Buffer<fftw_plan> plans;
};

struct BoxPlan {
    std::size_t size_x = 0;
    std::size_t size_y = 0;
    std::size_t size_z = 0;
    std::size_t nb = 0;
    FftGridRankPartition part;
    PlanewaveParallelMapping map;
    std::vector<std::int32_t> stick_columns;
    std::vector<WorkerWorkspace> workers;
};

std::size_t checked_int_dimension(std::size_t value, const char* what) {
    if (value == 0U || value > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("box_fft: ") + what + " 须在 [1, INT32_MAX]");
    }
    return value;
}

//: 单盒 plan 构建（校验已通过；dims = 盒内 C-order (size_x,size_y,size_z)）。
BoxPlan build_box_plan(std::size_t size_x, std::size_t size_y, std::size_t size_z,
                       std::size_t worker_count) {
    BoxPlan plan;
    plan.size_x = size_x;
    plan.size_y = size_y;
    plan.size_z = size_z;
    plan.nb = size_x * size_y * size_z;
    const std::size_t ngrid_x = size_z; // 内核 x 轴 = 盒 z（C-order 最快）
    const std::size_t ngrid_y = size_y;
    const std::size_t ngrid_z = size_x; // 内核 z 轴 = 盒 x
    const std::size_t ns_total = ngrid_x * ngrid_y;

    std::vector<std::size_t> stick_len(ns_total, ngrid_z);
    plan.part = build_fft_partition_balanced(stick_len, ngrid_z, 1U, 0U);
    // setup 期（每盒一次、非热路径）的校验工作区：本地临时（热路径的 per-worker 槽在
    // Detail::validate_* 里，见 prepare；ADR-0079 D3）。
    std::vector<std::size_t> counts_scratch(1U, 0U);
    assert(is_fft_partition_valid(plan.part, counts_scratch));

    plan.stick_columns.resize(ns_total * STICK_COLUMN_STRIDE);
    for (std::size_t istick = 0; istick < ns_total; ++istick) {
        // 棒按全局棒号 ix_k·ngrid_y + iy_k 升序；ix_k 对应盒 frequency_z，iy_k 对应盒 frequency_y。
        plan.stick_columns[istick * STICK_COLUMN_STRIDE] =
            static_cast<std::int32_t>(istick / ngrid_y);
        plan.stick_columns[istick * STICK_COLUMN_STRIDE + 1U] =
            static_cast<std::int32_t>(istick % ngrid_y);
    }

    plan.map.nk = 1U;
    plan.map.ngmax = plan.nb;
    plan.map.ng_per_k.assign(1U, plan.nb);
    plan.map.g_miller_index.resize(plan.nb * 3U);
    plan.map.g_index_glb.resize(plan.nb);
    plan.map.g_index_fft.resize(plan.nb);
    plan.map.g_index_grid.resize(plan.nb);
    for (std::size_t frequency_x = 0; frequency_x < size_x; ++frequency_x) {
        for (std::size_t frequency_y = 0; frequency_y < size_y; ++frequency_y) {
            for (std::size_t frequency_z = 0; frequency_z < size_z; ++frequency_z) {
                const std::size_t row = (frequency_x * size_y + frequency_y) * size_z +
                                        frequency_z; // 盒内 C-order 输出行
                const std::size_t stick =
                    frequency_z * size_y + frequency_y; // (ix_k=frequency_z, iy_k=frequency_y)
                const auto position = static_cast<std::int32_t>(stick * size_x + frequency_x);
                plan.map.g_index_fft[row] = position;
                const auto grid_index = static_cast<std::int32_t>(row);
                plan.map.g_index_grid[row] = grid_index;
                plan.map.g_index_glb[row] = grid_index;
                plan.map.g_miller_index[row * 3U] = static_cast<std::int32_t>(frequency_x);
                plan.map.g_miller_index[row * 3U + 1U] = static_cast<std::int32_t>(frequency_y);
                plan.map.g_miller_index[row * 3U + 2U] = static_cast<std::int32_t>(frequency_z);
            }
        }
    }
    std::vector<char> taken_scratch(ngrid_x * ngrid_y, char{0});
    std::vector<std::size_t> locals_scratch(ns_total, 0U);
    assert(is_fft_kernel_valid(plan.part, plan.map, ngrid_x, ngrid_y, ngrid_z, counts_scratch));
    assert(is_transpose_layout_valid(plan.map, plan.part, ngrid_x, ngrid_y, ngrid_z,
                                     plan.stick_columns, taken_scratch, locals_scratch,
                                     counts_scratch));

    plan.workers.resize(worker_count);
    for (WorkerWorkspace& workspace : plan.workers) {
        workspace.slab_work = Buffer<Complex>(plan.nb);
        workspace.stick_work = Buffer<Complex>(plan.nb);
        workspace.plans = Buffer<fftw_plan>(FFT_PLAN_COUNT);
        make_fft_plans(ngrid_x, ngrid_y, ngrid_z, plan.part.nplane_local, plan.part.ns_local,
                       workspace.slab_work, workspace.stick_work, workspace.plans);
    }
    return plan;
}

} // namespace

struct BoxFft::Detail {
    std::size_t nboxes = 0;
    std::vector<std::size_t> offsets;     // box_count+1
    std::vector<std::size_t> shapes_flat; // box_count*3
    std::vector<BoxPlan> boxes;
    std::size_t workers = 1;
    std::vector<Buffer<Complex>> send_scratch;
    std::vector<Buffer<Complex>> recv_scratch;
    std::vector<Buffer<Complex>> convert;
    // ADR-0079 D3：布局校验工作区 per-worker（并发 worker 各持，沿 send_scratch 先例；定尺 =
    // 全盒最大值：taken = max(size_z·size_y)、locals = max(size_y·size_z)、counts = nrank = 1）。
    std::vector<std::vector<char>> validate_taken;
    std::vector<std::vector<std::size_t>> validate_locals;
    std::vector<std::vector<std::size_t>> validate_counts;
    std::uint64_t plan_build_count = 0U;
    std::uint64_t plan_bytes = 0U;

    // plan 必须在其绑定的工作缓冲之前销毁。
    void clear_plans() noexcept {
        for (BoxPlan& box : boxes) {
            for (WorkerWorkspace& workspace : box.workers) {
                destroy_fft_plans(workspace.plans);
            }
        }
    }
    ~Detail() {
        clear_plans();
    }
    Detail() = default;
    Detail(const Detail&) = delete;
    Detail& operator=(const Detail&) = delete;
};

namespace {

std::uint64_t sum_plan_bytes(const BoxFft::Detail& detail) {
    std::uint64_t bytes = 0U;
    for (const BoxPlan& box : detail.boxes) {
        bytes += static_cast<std::uint64_t>(box.workers.size()) * 2U *
                 static_cast<std::uint64_t>(box.nb) * static_cast<std::uint64_t>(sizeof(Complex));
        bytes += static_cast<std::uint64_t>(box.workers.size()) *
                 static_cast<std::uint64_t>(FFT_PLAN_COUNT) *
                 static_cast<std::uint64_t>(sizeof(fftw_plan));
    }
    const std::size_t max_points = detail.offsets.empty() ? 0U : detail.offsets.back();
    // 每 worker 共享 send/recv/convert 三块（convert 仅实标量入口用；统一计入预算）。
    bytes += static_cast<std::uint64_t>(detail.workers) * 3U *
             static_cast<std::uint64_t>(max_points) * static_cast<std::uint64_t>(sizeof(Complex));
    return bytes;
}

} // namespace

BoxFft::BoxFft(const CommunicationDomain& cd) noexcept : cd_(cd) {
#ifdef ADM_HAS_MPI
    // 中间件服务器每 rank 的本地核不需要跨 rank 通信：构造期取本 rank 单例域。
    // 集合操作：各 rank 须按同序构造（服务器 prepare 路径三者天然同序）。
    if (cd.size() > 1) {
        serial_domain_.emplace(split_comm(cd, cd.rank(), 0));
    }
#endif
}

BoxFft::~BoxFft() = default;
BoxFft::BoxFft(BoxFft&&) noexcept = default;
BoxFft& BoxFft::operator=(BoxFft&&) noexcept = default;

const CommunicationDomain& BoxFft::local_domain() const noexcept {
    if (serial_domain_.has_value()) {
        return *serial_domain_;
    }
    return cd_.get();
}

const CommunicationDomain& BoxFft::domain() const noexcept {
    return cd_.get();
}

BoxFft::Detail& BoxFft::require_detail() const {
    if (!detail_) {
        throw std::invalid_argument("box_fft: 须先 BoxFft::prepare 才能使用核（禁静默建 plan）");
    }
    return *detail_;
}

std::size_t BoxFft::worker_count() const noexcept {
    return detail_ ? detail_->workers : 1U;
}

std::uint64_t BoxFft::plan_build_count() const noexcept {
    return detail_ ? detail_->plan_build_count : 0U;
}

std::uint64_t BoxFft::plan_bytes() const noexcept {
    return detail_ ? detail_->plan_bytes : 0U;
}

std::size_t BoxFft::box_count() const noexcept {
    return detail_ ? detail_->nboxes : 0U;
}

void BoxFft::prepare(const BoxGridSpec& grids) {
    const box_detail::ParsedBoxGrid parsed =
        box_detail::parse_box_grids(grids, BOX_FFT_POINT_LIMIT);
    const bool same = detail_ && detail_->nboxes == parsed.box_count &&
                      detail_->offsets == parsed.offsets &&
                      detail_->shapes_flat == parsed.shapes_flat;
    if (same) {
        return; // 同值重 prepare 不重建（setup 一次硬门）
    }
    auto fresh = std::make_unique<Detail>();
    fresh->nboxes = parsed.box_count;
    fresh->offsets = parsed.offsets;
    fresh->shapes_flat = parsed.shapes_flat;
    fresh->workers = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
    fresh->boxes.reserve(parsed.box_count);
    for (std::size_t box = 0; box < parsed.box_count; ++box) {
        const std::size_t size_x = checked_int_dimension(parsed.shapes_flat[box * 3U], "shape[x]");
        const std::size_t size_y =
            checked_int_dimension(parsed.shapes_flat[box * 3U + 1U], "shape[y]");
        const std::size_t size_z =
            checked_int_dimension(parsed.shapes_flat[box * 3U + 2U], "shape[z]");
        fresh->boxes.push_back(build_box_plan(size_x, size_y, size_z, fresh->workers));
    }
    const std::size_t max_points = parsed.offsets.back();
    // 每盒 FFT 的划分恒为单 rank（build_box_plan 传 nrank=1）⇒ counts 槽宽 1；taken/locals 的
    // 定尺取全盒最大值（max_panel = max(ngrid_x_k·ngrid_y_k) = max(size_z·size_y)）。
    std::size_t max_panel = 0U;
    for (const BoxPlan& box : fresh->boxes) {
        max_panel = std::max(max_panel, box.size_y * box.size_z);
    }
    fresh->send_scratch.reserve(fresh->workers);
    fresh->recv_scratch.reserve(fresh->workers);
    fresh->convert.reserve(fresh->workers);
    fresh->validate_taken.reserve(fresh->workers);
    fresh->validate_locals.reserve(fresh->workers);
    fresh->validate_counts.reserve(fresh->workers);
    for (std::size_t worker = 0; worker < fresh->workers; ++worker) {
        fresh->send_scratch.emplace_back(max_points);
        fresh->recv_scratch.emplace_back(max_points);
        fresh->convert.emplace_back(max_points);
        fresh->validate_taken.emplace_back(max_panel, char{0});
        fresh->validate_locals.emplace_back(max_panel, std::size_t{0});
        fresh->validate_counts.emplace_back(1U, std::size_t{0});
    }
    fresh->plan_bytes = sum_plan_bytes(*fresh);
    const std::uint64_t previous = detail_ ? detail_->plan_build_count : 0U;
    fresh->plan_build_count = previous + static_cast<std::uint64_t>(parsed.box_count);
    // 旧 detail_ 在新 plan 构建成功后才释放（失败路径保留旧缓存，禁半重建）。
    detail_ = std::move(fresh);
}

namespace {

struct BoxSpanGeometry {
    std::size_t size_x = 0;
    std::size_t size_y = 0;
    std::size_t size_z = 0;
    std::size_t nb = 0;
};

// 以已 prepare 的缓存为权威，O(1) 校验该盒几何与传参一致（禁静默消费过期 plan）。
BoxSpanGeometry check_box_against_detail(const BoxFft::Detail& detail, const BoxGridSpec& grids,
                                         std::size_t box) {
    if (grids.offsets.size() != detail.offsets.size() ||
        grids.shape.size() != detail.shapes_flat.size() ||
        grids.origin.size() != detail.nboxes * 3U || grids.spacing.size() != detail.nboxes * 3U) {
        throw std::invalid_argument(
            "box_fft: grids 与已 prepare 的盒几何表长度不符（须先以相同几何 prepare）");
    }
    if (box >= detail.nboxes) {
        throw std::invalid_argument("box_fft: 盒下标越界（" + std::to_string(box) +
                                    " >= " + std::to_string(detail.nboxes) + "）");
    }
    for (std::size_t side = 0; side < 3U; ++side) {
        const double expected = static_cast<double>(detail.shapes_flat[box * 3U + side]);
        if (grids.shape[box * 3U + side] != expected) {
            throw std::invalid_argument("box_fft: 盒 shape 与已 prepare 的 plan 不符（盒 " +
                                        std::to_string(box) +
                                        "）；几何变更须显式重新 prepare（禁静默重建）");
        }
    }
    if (grids.offsets[box] != detail.offsets[box] ||
        grids.offsets[box + 1U] != detail.offsets[box + 1U]) {
        throw std::invalid_argument("box_fft: 盒 offsets 与已 prepare 的 plan 不符（盒 " +
                                    std::to_string(box) + "）");
    }
    BoxSpanGeometry geometry;
    geometry.size_x = detail.shapes_flat[box * 3U];
    geometry.size_y = detail.shapes_flat[box * 3U + 1U];
    geometry.size_z = detail.shapes_flat[box * 3U + 2U];
    geometry.nb = detail.offsets[box + 1U] - detail.offsets[box];
    return geometry;
}

void check_batch_grids(const BoxFft::Detail& detail, const BoxGridSpec& grids) {
    if (grids.offsets.size() != detail.offsets.size() ||
        grids.shape.size() != detail.shapes_flat.size() ||
        grids.origin.size() != detail.nboxes * 3U || grids.spacing.size() != detail.nboxes * 3U) {
        throw std::invalid_argument(
            "box_fft: grids 与已 prepare 的盒几何表长度不符（须先以相同几何 prepare）");
    }
    for (std::size_t index = 0; index < detail.offsets.size(); ++index) {
        if (grids.offsets[index] != detail.offsets[index]) {
            throw std::invalid_argument(
                "box_fft: offsets 与已 prepare 的 plan 不符；几何变更须显式重新 prepare"
                "（禁静默重建）");
        }
    }
    for (std::size_t index = 0; index < detail.shapes_flat.size(); ++index) {
        if (grids.shape[index] != static_cast<double>(detail.shapes_flat[index])) {
            throw std::invalid_argument(
                "box_fft: shape 与已 prepare 的 plan 不符；几何变更须显式重新 prepare"
                "（禁静默重建）");
        }
    }
}

std::size_t checked_product(std::size_t left, std::size_t right, const char* what) {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::invalid_argument(std::string("box_fft: ") + what + " 乘积溢出");
    }
    return left * right;
}

} // namespace

void fft_box_to_g(const BoxFft& box_fft, const BoxGridSpec& grids, std::size_t box,
                  std::span<const Complex> values, std::span<Complex> coeff, std::size_t worker) {
    BoxFft::Detail& detail = box_fft.require_detail();
    const BoxSpanGeometry geometry = check_box_against_detail(detail, grids, box);
    if (worker >= detail.workers) {
        throw std::invalid_argument("box_fft: worker 下标越界（worker=" + std::to_string(worker) +
                                    "，worker_count=" + std::to_string(detail.workers) + "）");
    }
    if (values.size() != geometry.nb || coeff.size() != geometry.nb) {
        throw std::invalid_argument("box_fft: 单盒值/系数长度须等于该盒格点数 " +
                                    std::to_string(geometry.nb));
    }
    BoxPlan& plan = detail.boxes[box];
    WorkerWorkspace& workspace = plan.workers[worker];
    const std::size_t ngrid_x = plan.size_z;
    const std::size_t ngrid_y = plan.size_y;
    const std::size_t ngrid_z = plan.size_x;
    fft_grid_to_g(box_fft.local_domain(), plan.part, plan.map, ngrid_x, ngrid_y, ngrid_z,
                  plan.stick_columns, values, coeff, workspace.slab_work, workspace.stick_work,
                  detail.send_scratch[worker], detail.recv_scratch[worker], workspace.plans,
                  std::span<char>(detail.validate_taken[worker].data(), ngrid_x * ngrid_y),
                  std::span<std::size_t>(detail.validate_locals[worker].data(), plan.part.ns_local),
                  std::span<std::size_t>(detail.validate_counts[worker].data(),
                                         detail.validate_counts[worker].size()));
}

void fft_g_to_box(const BoxFft& box_fft, const BoxGridSpec& grids, std::size_t box,
                  std::span<const Complex> coeff, std::span<Complex> values, std::size_t worker) {
    BoxFft::Detail& detail = box_fft.require_detail();
    const BoxSpanGeometry geometry = check_box_against_detail(detail, grids, box);
    if (worker >= detail.workers) {
        throw std::invalid_argument("box_fft: worker 下标越界（worker=" + std::to_string(worker) +
                                    "，worker_count=" + std::to_string(detail.workers) + "）");
    }
    if (values.size() != geometry.nb || coeff.size() != geometry.nb) {
        throw std::invalid_argument("box_fft: 单盒值/系数长度须等于该盒格点数 " +
                                    std::to_string(geometry.nb));
    }
    BoxPlan& plan = detail.boxes[box];
    WorkerWorkspace& workspace = plan.workers[worker];
    const std::size_t ngrid_x = plan.size_z;
    const std::size_t ngrid_y = plan.size_y;
    const std::size_t ngrid_z = plan.size_x;
    fft_g_to_grid(box_fft.local_domain(), plan.part, plan.map, ngrid_x, ngrid_y, ngrid_z,
                  plan.stick_columns, coeff, values, workspace.slab_work, workspace.stick_work,
                  detail.send_scratch[worker], detail.recv_scratch[worker], workspace.plans,
                  std::span<char>(detail.validate_taken[worker].data(), ngrid_x * ngrid_y),
                  std::span<std::size_t>(detail.validate_locals[worker].data(), plan.part.ns_local),
                  std::span<std::size_t>(detail.validate_counts[worker].data(),
                                         detail.validate_counts[worker].size()));
}

template <typename Scalar>
void fft_boxes_to_g(const BoxFft& box_fft, const BoxGridSpec& grids, std::span<const Scalar> values,
                    std::size_t nbands, std::span<Complex> coeff) {
    static_assert(std::is_same_v<Scalar, double> || std::is_same_v<Scalar, Complex>,
                  "fft_boxes_to_g 仅实例化 double 与 std::complex<double>");
    BoxFft::Detail& detail = box_fft.require_detail();
    check_batch_grids(detail, grids);
    const std::size_t total_points = detail.offsets.back();
    const std::size_t expected = checked_product(nbands, total_points, "nbands·Σnb");
    if (values.size() != expected || coeff.size() != expected) {
        throw std::invalid_argument(
            "box_fft: values/coeff 长须为 nbands·Σnb（期望 " + std::to_string(expected) +
            "，收到 " + std::to_string(values.size()) + "/" + std::to_string(coeff.size()) + "）");
    }
    if (nbands == 0U || detail.nboxes == 0U) {
        return;
    }
    const std::size_t total_tasks = checked_product(detail.nboxes, nbands, "box_count·nbands");
    if (omp_get_max_threads() > static_cast<int>(detail.workers) ||
        detail.convert.size() != detail.workers) {
        throw std::invalid_argument(
            "box_fft: act 期 OMP 最大线程数超过 prepare 期 worker 副本数（OMP_NUM_THREADS 在 "
            "prepare 后被调大）；请重新 prepare（禁静默重建）");
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t work = 0; work < static_cast<std::int64_t>(total_tasks); ++work) {
        const std::size_t work_index = static_cast<std::size_t>(work);
        const std::size_t box = work_index / nbands;
        const std::size_t band = work_index % nbands;
        const std::size_t worker = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t begin = band * total_points + detail.offsets[box];
        const std::size_t count = detail.offsets[box + 1U] - detail.offsets[box];
        std::span<Complex> output = coeff.subspan(begin, count);
        if constexpr (std::is_same_v<Scalar, Complex>) {
            const std::span<const Complex> input = values.subspan(begin, count);
            fft_box_to_g(box_fft, grids, box, input, output, worker);
        } else {
            Buffer<Complex>& conversion = detail.convert[worker];
            for (std::size_t index = 0; index < count; ++index) {
                conversion.data()[index] = Complex(static_cast<double>(values[begin + index]), 0.0);
            }
            const std::span<const Complex> input(conversion.data(), count);
            fft_box_to_g(box_fft, grids, box, input, output, worker);
        }
    }
}

template <typename Scalar>
void fft_g_to_boxes(const BoxFft& box_fft, const BoxGridSpec& grids, std::span<const Complex> coeff,
                    std::size_t nbands, std::span<Scalar> values) {
    static_assert(std::is_same_v<Scalar, double> || std::is_same_v<Scalar, Complex>,
                  "fft_g_to_boxes 仅实例化 double 与 std::complex<double>");
    BoxFft::Detail& detail = box_fft.require_detail();
    check_batch_grids(detail, grids);
    const std::size_t total_points = detail.offsets.back();
    const std::size_t expected = checked_product(nbands, total_points, "nbands·Σnb");
    if (coeff.size() != expected || values.size() != expected) {
        throw std::invalid_argument(
            "box_fft: coeff/values 长须为 nbands·Σnb（期望 " + std::to_string(expected) +
            "，收到 " + std::to_string(coeff.size()) + "/" + std::to_string(values.size()) + "）");
    }
    if (nbands == 0U || detail.nboxes == 0U) {
        return;
    }
    const std::size_t total_tasks = checked_product(detail.nboxes, nbands, "box_count·nbands");
    if (omp_get_max_threads() > static_cast<int>(detail.workers) ||
        detail.convert.size() != detail.workers) {
        throw std::invalid_argument(
            "box_fft: act 期 OMP 最大线程数超过 prepare 期 worker 副本数（OMP_NUM_THREADS 在 "
            "prepare 后被调大）；请重新 prepare（禁静默重建）");
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t work = 0; work < static_cast<std::int64_t>(total_tasks); ++work) {
        const std::size_t work_index = static_cast<std::size_t>(work);
        const std::size_t box = work_index / nbands;
        const std::size_t band = work_index % nbands;
        const std::size_t worker = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t begin = band * total_points + detail.offsets[box];
        const std::size_t count = detail.offsets[box + 1U] - detail.offsets[box];
        const std::span<const Complex> input = coeff.subspan(begin, count);
        if constexpr (std::is_same_v<Scalar, Complex>) {
            std::span<Complex> output = values.subspan(begin, count);
            fft_g_to_box(box_fft, grids, box, input, output, worker);
        } else {
            Buffer<Complex>& conversion = detail.convert[worker];
            std::span<Complex> scratch_output(conversion.data(), count);
            fft_g_to_box(box_fft, grids, box, input, scratch_output, worker);
            for (std::size_t index = 0; index < count; ++index) {
                values[begin + index] = scratch_output[index].real();
            }
        }
    }
}

template void fft_boxes_to_g<double>(const BoxFft&, const BoxGridSpec&, std::span<const double>,
                                     std::size_t, std::span<std::complex<double>>);
template void fft_boxes_to_g<std::complex<double>>(const BoxFft&, const BoxGridSpec&,
                                                   std::span<const std::complex<double>>,
                                                   std::size_t, std::span<std::complex<double>>);
template void fft_g_to_boxes<double>(const BoxFft&, const BoxGridSpec&,
                                     std::span<const std::complex<double>>, std::size_t,
                                     std::span<double>);
template void fft_g_to_boxes<std::complex<double>>(const BoxFft&, const BoxGridSpec&,
                                                   std::span<const std::complex<double>>,
                                                   std::size_t, std::span<std::complex<double>>);

} // namespace adm
