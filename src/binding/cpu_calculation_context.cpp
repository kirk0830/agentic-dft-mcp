#include "abk/binding/cpu_calculation_context.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <utility>

#include "abk/fft/fft_kernel.h"
#include "abk/fft/fft_threads.h"
#include "abk/geometry/real_space_partition_scheme.h"
#include "abk/geometry/reciprocal_space_partition_scheme.h"
#include "abk/pw/planewave_enumeration.h"
#include "abk/pw/planewave_layout.h"
#include "abk/scf/davidson.h"
#include "abk/scf/kb.h"

namespace abk {
namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

constexpr std::size_t SPHERE_K_STRIDE = 3U;

// 密度 fullmesh 棒表：棒序 = 全局棒号 0..nx*ny-1（与 calc_full_grid_mapping 内部反解同序）。
// 这是 scope 内部机械装填，不新增核层公共 free function（ADR-0035 层区分）。
void fill_full_stick_columns(std::vector<Int>& columns, std::size_t ngrid_x, std::size_t ngrid_y) {
    const std::size_t nstick = ngrid_x * ngrid_y;
    columns.assign(2U * nstick, 0);
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        columns[2U * istick] = static_cast<Int>(istick / ngrid_y);
        columns[2U * istick + 1U] = static_cast<Int>(istick % ngrid_y);
    }
}

// 单 k 本地四表 → T003 映射（nk=1；空本地行即 ngmax=0 四表全空，属合法退化）。
PlanewaveParallelMapping build_single_k_mapping(std::span<const Int> g_index_glb,
                                                std::span<const Int> g_miller,
                                                std::span<const Int> stick_columns,
                                                const FftGridRankPartition& part,
                                                std::span<const std::size_t> ngrid) {
    const std::size_t ng_k = g_index_glb.size();
    std::vector<Int> local_glb(ng_k, 0);
    std::vector<Int> local_miller(3U * ng_k, 0);
    std::vector<Int> local_fft(ng_k, 0);
    std::vector<Int> local_grid(ng_k, 0);
    std::size_t ng_local = 0;
    const bool mapped =
        calc_k_local_mapping(g_index_glb, g_miller, stick_columns, part, ngrid, local_glb,
                             local_miller, local_fft, local_grid, ng_local);
    assert(mapped && "逐 k 本地映射装配失败");

    PlanewaveParallelMapping map;
    map.nk = 1U;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1U, ng_local);
    map.g_index_glb.assign(local_glb.begin(),
                           local_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_miller_index.assign(local_miller.begin(),
                              local_miller.begin() + static_cast<std::ptrdiff_t>(3U * ng_local));
    map.g_index_fft.assign(local_fft.begin(),
                           local_fft.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_grid.assign(local_grid.begin(),
                            local_grid.begin() + static_cast<std::ptrdiff_t>(ng_local));
    assert(is_mapping_valid(map) && "T003 映射内部不变量不成立");
    assert(mapping_fits_partition(map, part) && "T003 映射超出本 rank 平面波上界");
    return map;
}

} // namespace

CpuCalculationContext::CpuCalculationContext() = default;

CpuCalculationContext::~CpuCalculationContext() {
    clean();
}

void CpuCalculationContext::init(int n_threads) {
    assert(n_threads >= 1 && "FFTW 线程数至少为 1");
    n_threads_ = n_threads;
    init_fft_threads(n_threads);
}

void CpuCalculationContext::setup(std::span<const double> lattice, double cutoff,
                                  std::span<const double> k_cart) {
    assert(lattice.size() == 9U && "lattice 必须恰 9 项行主序（Bohr）");
    assert(cutoff > 0.0 && "cutoff 必须为正（Hartree）");
    assert(k_cart.size() % SPHERE_K_STRIDE == 0U && !k_cart.empty() &&
           "k_cart 必须为 3*nk（Bohr^-1）");

    // 几何/k 变都会改 ng_w 与 per-k 尺寸 ⇒ 任何 setup 都令 T3a 备料失效（须重 prepare）。
    release_prepared();

    std::size_t ngrid[3] = {0U, 0U, 0U};
    const std::span<std::size_t, 3U> ngrid_target(ngrid);
    const bool grid_valid = calc_padded_grid_shape(lattice, cutoff, ngrid_target);
    assert(grid_valid && "padded grid shape 计算失败（lattice 奇异或非 9 项）");
    const std::span<const std::size_t, 3U> ngrid_span(ngrid);

    std::vector<double> reciprocal(9U, 0.0);
    const bool reciprocal_valid = calc_reciprocal_lattice(lattice, reciprocal);
    assert(reciprocal_valid && "倒格矢计算失败");
    double volume = 0.0;
    const bool volume_valid = calc_cell_volume(lattice, volume);
    assert(volume_valid && "晶胞体积计算失败");

    const std::size_t nk = k_cart.size() / SPHERE_K_STRIDE;
    const std::size_t npt = ngrid[0] * ngrid[1] * ngrid[2];
    const std::size_t nstick = ngrid[0] * ngrid[1];

    // 逐 k 球（跨 k 紧凑拼接）：每次只按单 k 容量枚举，避免 nk*npt 的最坏情况临时分配。
    std::vector<std::size_t> ng_per_k(nk, 0U);
    std::vector<Int> sphere_index;
    std::vector<Int> sphere_miller;
    std::vector<Int> index_buffer(npt, 0);
    std::vector<Int> miller_buffer(SPHERE_K_STRIDE * npt, 0);
    for (std::size_t ik = 0; ik < nk; ++ik) {
        std::vector<std::size_t> one_count(1U, 0U);
        std::size_t one_max = 0; // 全局 ngmax 只作核层回传，per-k 映射各用自己的 ngmax（nk=1）
        const bool sphere_valid = calc_k_sphere_indices(
            reciprocal, ngrid_span, cutoff, k_cart.subspan(SPHERE_K_STRIDE * ik, SPHERE_K_STRIDE),
            index_buffer, miller_buffer, one_count, one_max);
        assert(sphere_valid && "k 球枚举失败：空球或触网格边界");
        const std::size_t count = one_count[0];
        ng_per_k[ik] = count;
        sphere_index.insert(sphere_index.end(), index_buffer.begin(),
                            index_buffer.begin() + static_cast<std::ptrdiff_t>(count));
        sphere_miller.insert(sphere_miller.end(), miller_buffer.begin(),
                             miller_buffer.begin() +
                                 static_cast<std::ptrdiff_t>(SPHERE_K_STRIDE * count));
    }

    std::vector<Int> columns(2U * nstick, 0);
    std::vector<std::size_t> union_lengths(nstick, 0U);
    std::size_t ns_union = 0;
    const bool union_valid = calc_stick_union_table(sphere_index, ng_per_k, ngrid_span, columns,
                                                    union_lengths, ns_union);
    assert(union_valid && "并集棒表装配失败");
    columns.resize(2U * ns_union);
    union_lengths.resize(ns_union);

    std::vector<Int> parent_stick(nstick, -1);
    const bool parent_valid = calc_parent_stick_table(columns, ngrid_span, parent_stick);
    assert(parent_valid && "parent stick 表装配失败");

    const std::size_t nrank = static_cast<std::size_t>(cd_.size());
    const std::size_t irank = static_cast<std::size_t>(cd_.rank());
    assert(nrank <= ngrid[2] && "每 rank 至少一层 z-slab（nrank <= ngrid_z）");
    FftGridRankPartition part_wave =
        build_fft_partition_balanced(union_lengths, ngrid[2], nrank, irank);
    const bool wave_valid = is_fft_partition_valid(part_wave);
    assert(wave_valid && "波函数布局划分非法");
    std::vector<std::size_t> density_lengths(nstick, ngrid[2]);
    FftGridRankPartition part_density = build_fft_partition_inherit(
        density_lengths, parent_stick, part_wave, ngrid[2], nrank, irank);
    const bool density_valid = is_fft_partition_valid(part_density);
    assert(density_valid && "密度布局划分非法");

    std::vector<Int> density_columns;
    fill_full_stick_columns(density_columns, ngrid[0], ngrid[1]);

    std::vector<PlanewaveParallelMapping> maps_wave;
    maps_wave.reserve(nk);
    std::size_t sphere_offset = 0;
    for (std::size_t ik = 0; ik < nk; ++ik) {
        const std::size_t ng_k = ng_per_k[ik];
        maps_wave.push_back(build_single_k_mapping(
            std::span<const Int>(sphere_index.data() + sphere_offset, ng_k),
            std::span<const Int>(sphere_miller.data() + SPHERE_K_STRIDE * sphere_offset,
                                 SPHERE_K_STRIDE * ng_k),
            columns, part_wave, ngrid_span));
        sphere_offset += ng_k;
    }

    const std::size_t ng_density = part_density.ng_local;
    std::vector<Int> density_glb(ng_density, 0);
    std::vector<Int> density_miller(SPHERE_K_STRIDE * ng_density, 0);
    std::vector<Int> density_fft(ng_density, 0);
    std::vector<Int> density_grid(ng_density, 0);
    std::size_t ng_density_published = 0;
    const bool density_map_valid =
        calc_full_grid_mapping(part_density, ngrid_span, density_glb, density_miller, density_fft,
                               density_grid, ng_density_published);
    assert(density_map_valid && "密度 fullmesh 映射装配失败");
    assert(ng_density_published == ng_density && "密度映射发布行数与划分不一致");
    PlanewaveParallelMapping map_density;
    map_density.nk = 1U;
    map_density.ngmax = ng_density;
    map_density.ng_per_k.assign(1U, ng_density);
    map_density.g_index_glb = std::move(density_glb);
    map_density.g_miller_index = std::move(density_miller);
    map_density.g_index_fft = std::move(density_fft);
    map_density.g_index_grid = std::move(density_grid);
    assert(is_mapping_valid(map_density) && "密度 T003 映射内部不变量不成立");
    assert(mapping_fits_partition(map_density, part_density) && "密度映射超出本 rank 上界");

    const std::size_t nplane_local = part_wave.nplane_local;
    assert(part_density.nplane_local == nplane_local &&
           "z-slab 计数与 stick 表无关 ⇒ 两布局共享一个 slab_work");
    const std::size_t slab_count = nplane_local * ngrid[0] * ngrid[1];
    const std::size_t wave_stick_count = part_wave.ns_local * ngrid[2];
    const std::size_t density_stick_count = part_density.ns_local * ngrid[2];
    const std::size_t scratch_count = fft_transpose_scratch_count(part_density, ngrid[2]);

    // F7 判据：plans 只依赖 (nx,ny,nz,nplane_local,ns_local) 与工作缓冲地址，故只有这些变才重建。
    const bool geometry_same =
        setup_done_ && ngrid[0] == ngrid_x_ && ngrid[1] == ngrid_y_ && ngrid[2] == ngrid_z_ &&
        nplane_local == nplane_local_ && part_wave.ns_local == ns_local_wave_ &&
        part_density.ns_local == ns_local_density_ && ng_density == ng_local_density_;

    if (!geometry_same) {
        // 换缓冲前必须先 destroy：否则旧 plan 句柄随旧 Buffer 一起消失 → 泄漏（Release
        // 无断言可依赖）。
        destroy_fft_plans(plans_wave_);
        destroy_fft_plans(plans_density_);
        slab_work_ = Buffer<Complex>(slab_count);
        stick_work_wave_ = Buffer<Complex>(wave_stick_count);
        stick_work_density_ = Buffer<Complex>(density_stick_count);
        send_buf_ = Buffer<Complex>(scratch_count);
        recv_buf_ = Buffer<Complex>(scratch_count);
        rho_grid_ = Buffer<double>(slab_count);
        potential_grid_ = Buffer<Complex>(slab_count);
        rho_g_ = Buffer<Complex>(ng_density);
        plans_wave_ = Buffer<fftw_plan>(FFT_PLAN_COUNT);
        plans_density_ = Buffer<fftw_plan>(FFT_PLAN_COUNT);
    } else {
        // 仅 k 数/球变：map 重建、plans 与工作缓冲原地保留（地址绑定不破）。
        assert(slab_work_.size() == slab_count && "同几何 setup 的 slab 尺寸必须不变");
        assert(stick_work_wave_.size() == wave_stick_count &&
               "同几何 setup 的 wave stick 尺寸必须不变");
        assert(stick_work_density_.size() == density_stick_count &&
               "同几何 setup 的 density stick 尺寸必须不变");
        assert(rho_g_.size() == ng_density && "同几何 setup 的 rho_g 尺寸必须不变");
    }

    ngrid_x_ = ngrid[0];
    ngrid_y_ = ngrid[1];
    ngrid_z_ = ngrid[2];
    nk_ = nk;
    nplane_local_ = nplane_local;
    ns_local_wave_ = part_wave.ns_local;
    ns_local_density_ = part_density.ns_local;
    ng_local_density_ = ng_density;
    volume_ = volume;
    cutoff_ = cutoff;
    lattice_.assign(lattice.begin(), lattice.end());
    reciprocal_ = std::move(reciprocal);
    part_wave_ = std::move(part_wave);
    part_density_ = std::move(part_density);
    maps_wave_ = std::move(maps_wave);
    map_density_ = std::move(map_density);
    stick_columns_wave_ = std::move(columns);
    stick_columns_density_ = std::move(density_columns);
    stick_len_wave_ = std::move(union_lengths);
    stick_len_density_ = std::move(density_lengths);

    if (!geometry_same) {
        init_fft_threads(n_threads_); // plan 创建前串行配置全局 planner（T1）
        make_fft_plans(ngrid_x_, ngrid_y_, ngrid_z_, nplane_local_, ns_local_wave_, slab_work_,
                       stick_work_wave_, plans_wave_);
        make_fft_plans(ngrid_x_, ngrid_y_, ngrid_z_, nplane_local_, ns_local_density_, slab_work_,
                       stick_work_density_, plans_density_);
    }
    setup_done_ = true;
}

void CpuCalculationContext::clean() noexcept {
    release_prepared();
    destroy_fft_plans(plans_wave_); // plans 先于工作缓冲销毁（FFTW 烘进缓冲地址）
    destroy_fft_plans(plans_density_);
    plans_wave_ = Buffer<fftw_plan>();
    plans_density_ = Buffer<fftw_plan>();
    slab_work_ = Buffer<Complex>();
    stick_work_wave_ = Buffer<Complex>();
    stick_work_density_ = Buffer<Complex>();
    send_buf_ = Buffer<Complex>();
    recv_buf_ = Buffer<Complex>();
    rho_grid_ = Buffer<double>();
    potential_grid_ = Buffer<Complex>();
    rho_g_ = Buffer<Complex>();
    std::vector<PlanewaveParallelMapping>().swap(maps_wave_);
    map_density_ = PlanewaveParallelMapping{};
    std::vector<Int>().swap(stick_columns_wave_);
    std::vector<Int>().swap(stick_columns_density_);
    std::vector<std::size_t>().swap(stick_len_wave_);
    std::vector<std::size_t>().swap(stick_len_density_);
    part_wave_ = FftGridRankPartition{};
    part_density_ = FftGridRankPartition{};
    std::vector<double>().swap(lattice_);
    std::vector<double>().swap(reciprocal_);
    ngrid_x_ = 0U;
    ngrid_y_ = 0U;
    ngrid_z_ = 0U;
    nk_ = 0U;
    nplane_local_ = 0U;
    ns_local_wave_ = 0U;
    ns_local_density_ = 0U;
    ng_local_density_ = 0U;
    volume_ = 0.0;
    cutoff_ = 0.0;
    setup_done_ = false;
}

const CommunicationDomain& CpuCalculationContext::comm() const noexcept {
    return cd_;
}

const FftGridRankPartition& CpuCalculationContext::partition_wave() const noexcept {
    return part_wave_;
}

const FftGridRankPartition& CpuCalculationContext::partition_density() const noexcept {
    return part_density_;
}

const PlanewaveParallelMapping& CpuCalculationContext::map_wave(std::size_t ik) const noexcept {
    assert(ik < maps_wave_.size() && "k 点下标越界");
    return maps_wave_[ik];
}

const PlanewaveParallelMapping& CpuCalculationContext::map_density() const noexcept {
    return map_density_;
}

std::span<const Int> CpuCalculationContext::stick_columns_wave() const noexcept {
    return std::span<const Int>(stick_columns_wave_.data(), stick_columns_wave_.size());
}

std::span<const Int> CpuCalculationContext::stick_columns_density() const noexcept {
    return std::span<const Int>(stick_columns_density_.data(), stick_columns_density_.size());
}

std::size_t CpuCalculationContext::ngrid_x() const noexcept {
    return ngrid_x_;
}

std::size_t CpuCalculationContext::ngrid_y() const noexcept {
    return ngrid_y_;
}

std::size_t CpuCalculationContext::ngrid_z() const noexcept {
    return ngrid_z_;
}

double CpuCalculationContext::volume() const noexcept {
    return volume_;
}

std::size_t CpuCalculationContext::nk() const noexcept {
    return nk_;
}

Buffer<Complex>& CpuCalculationContext::slab_work() noexcept {
    return slab_work_;
}

Buffer<Complex>& CpuCalculationContext::stick_work_wave() noexcept {
    return stick_work_wave_;
}

Buffer<Complex>& CpuCalculationContext::stick_work_density() noexcept {
    return stick_work_density_;
}

Buffer<Complex>& CpuCalculationContext::send_buf() noexcept {
    return send_buf_;
}

Buffer<Complex>& CpuCalculationContext::recv_buf() noexcept {
    return recv_buf_;
}

const Buffer<fftw_plan>& CpuCalculationContext::plans_wave() const noexcept {
    return plans_wave_;
}

const Buffer<fftw_plan>& CpuCalculationContext::plans_density() const noexcept {
    return plans_density_;
}

std::span<double> CpuCalculationContext::rho_grid() noexcept {
    return std::span<double>(rho_grid_.data(), rho_grid_.size());
}

std::span<Complex> CpuCalculationContext::potential_grid() noexcept {
    return std::span<Complex>(potential_grid_.data(), potential_grid_.size());
}

std::span<Complex> CpuCalculationContext::rho_g() noexcept {
    return std::span<Complex>(rho_g_.data(), rho_g_.size());
}

// ---- T3a：eigensolve 驻留（纯追加） --------------------------------------------------------

void CpuCalculationContext::release_prepared() noexcept {
    std::vector<Buffer<Complex>>().swap(wfc_a_);
    std::vector<Buffer<Complex>>().swap(wfc_b_);
    std::vector<std::size_t>().swap(wfc_front_);
    psi_work_ = Buffer<Complex>();
    hpsi_work_ = Buffer<Complex>();
    correction_ = Buffer<Complex>();
    hpsi_rotated_ = Buffer<Complex>();
    hpsi_apply_ = Buffer<Complex>();
    subspace_work_ = Buffer<Complex>();
    real_work_ = Buffer<double>();
    evals_ = Buffer<double>();
    band_potential_ = Buffer<Complex>();
    kb_overlap_ = Buffer<Complex>();
    kb_projected_ = Buffer<Complex>();
    std::vector<Buffer<double>>().swap(kinetic_);
    std::vector<Buffer<double>>().swap(g_shifted_);
    std::vector<Buffer<Complex>>().swap(kb_p_);
    kb_c_ = Buffer<double>();
    vh_g_ = Buffer<Complex>();
    vloc_g_ = Buffer<Complex>();
    vxc_grid_ = Buffer<double>();
    vxc_complex_ = Buffer<Complex>();
    vxc_g_ = Buffer<Complex>();
    rho_complex_ = Buffer<Complex>();
    nband_ = 0U;
    expansion_factor_ = 0U;
    ng_w_max_ = 0U;
    kb_rank_ = 0U;
    eigensolve_ready_ = false;
    kb_ready_ = false;
    rho_ready_ = false;
    potential_ready_ = false;
}

std::size_t CpuCalculationContext::wave_max() const noexcept {
    std::size_t largest = 0U;
    for (const PlanewaveParallelMapping& map : maps_wave_) {
        largest = std::max(largest, map.ngmax);
    }
    return largest;
}

void CpuCalculationContext::prepare_eigensolve(std::size_t nband, std::size_t expansion_factor) {
    assert(setup_done_ && "prepare_eigensolve 须在 setup 之后");
    assert(nband >= 1U && "nband 至少为 1");
    assert(expansion_factor >= 2U && "expansion_factor 至少为 2（ndim=2，Davidson 契约）");
    assert(nband <= std::numeric_limits<std::size_t>::max() / expansion_factor &&
           "nbase_x = expansion_factor·nband 溢出");
    const std::size_t nbase_x = expansion_factor * nband;
    const std::size_t ng_w_max = wave_max();
    assert(ng_w_max == 0U || nbase_x <= std::numeric_limits<std::size_t>::max() / ng_w_max);

    wfc_a_.clear();
    wfc_b_.clear();
    wfc_a_.reserve(nk_);
    wfc_b_.reserve(nk_);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        const std::size_t count = nband * maps_wave_[ik].ngmax;
        wfc_a_.emplace_back(count);
        wfc_b_.emplace_back(count);
    }
    wfc_front_.assign(nk_, 0U);
    psi_work_ = Buffer<Complex>(nbase_x * ng_w_max);
    hpsi_work_ = Buffer<Complex>(nbase_x * ng_w_max);
    correction_ = Buffer<Complex>(nband * ng_w_max);
    hpsi_rotated_ = Buffer<Complex>(nband * ng_w_max);
    hpsi_apply_ = Buffer<Complex>(nband * ng_w_max);
    subspace_work_ = Buffer<Complex>(davidson_work_size(nbase_x, nband));
    real_work_ = Buffer<double>(davidson_real_work_size(ng_w_max, nbase_x, nband));
    evals_ = Buffer<double>(nk_ * nband);
    nband_ = nband;
    expansion_factor_ = expansion_factor;
    ng_w_max_ = ng_w_max;
    eigensolve_ready_ = true;
}

void CpuCalculationContext::prepare_kb(std::span<const int> angular_momenta, std::size_t natom) {
    assert(setup_done_ && "prepare_kb 须在 setup 之后");
    const std::size_t rank = kb_column_rank(angular_momenta, natom);
    const std::size_t ng_w_max = wave_max();
    kinetic_.clear();
    kinetic_.reserve(nk_);
    g_shifted_.clear();
    g_shifted_.reserve(nk_);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        const std::size_t ng_w = maps_wave_[ik].ngmax;
        kinetic_.emplace_back(ng_w);
        g_shifted_.emplace_back(SPHERE_K_STRIDE * ng_w);
    }
    kb_p_.clear();
    kb_p_.reserve(nk_);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        kb_p_.emplace_back(maps_wave_[ik].ngmax * rank);
    }
    kb_c_ = Buffer<double>(rank * rank);
    // applier scratch（逐带势项 + KB 两个 rank 长缓冲），逐带复用。
    band_potential_ = Buffer<Complex>(ng_w_max);
    kb_overlap_ = Buffer<Complex>(rank);
    kb_projected_ = Buffer<Complex>(rank);
    kb_rank_ = rank;
    kb_ready_ = true;
}

bool CpuCalculationContext::eigensolve_ready() const noexcept {
    return eigensolve_ready_;
}

bool CpuCalculationContext::kb_ready() const noexcept {
    return kb_ready_;
}

std::size_t CpuCalculationContext::nband() const noexcept {
    return nband_;
}

std::size_t CpuCalculationContext::expansion_factor() const noexcept {
    return expansion_factor_;
}

std::size_t CpuCalculationContext::kb_rank() const noexcept {
    return kb_rank_;
}

std::span<const double> CpuCalculationContext::reciprocal() const noexcept {
    return std::span<const double>(reciprocal_.data(), reciprocal_.size());
}

std::span<const double> CpuCalculationContext::lattice() const noexcept {
    return std::span<const double>(lattice_.data(), lattice_.size());
}

std::size_t CpuCalculationContext::nplane_local() const noexcept {
    return nplane_local_;
}

std::size_t CpuCalculationContext::ng_local_density() const noexcept {
    return ng_local_density_;
}

std::span<Complex> CpuCalculationContext::wfc(std::size_t ik) noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "wfc 须先 prepare_eigensolve 且 ik 在范围内");
    Buffer<Complex>& front = wfc_front_[ik] == 0U ? wfc_a_[ik] : wfc_b_[ik];
    return std::span<Complex>(front.data(), front.size());
}

std::span<const Complex> CpuCalculationContext::wfc(std::size_t ik) const noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "wfc 须先 prepare_eigensolve 且 ik 在范围内");
    const Buffer<Complex>& front = wfc_front_[ik] == 0U ? wfc_a_[ik] : wfc_b_[ik];
    return std::span<const Complex>(front.data(), front.size());
}

std::span<Complex> CpuCalculationContext::wfc_back(std::size_t ik) noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "wfc_back 须先 prepare_eigensolve 且 ik 在范围内");
    Buffer<Complex>& back = wfc_front_[ik] == 0U ? wfc_b_[ik] : wfc_a_[ik];
    return std::span<Complex>(back.data(), back.size());
}

std::span<const Complex> CpuCalculationContext::wfc_back(std::size_t ik) const noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "wfc_back 须先 prepare_eigensolve 且 ik 在范围内");
    const Buffer<Complex>& back = wfc_front_[ik] == 0U ? wfc_b_[ik] : wfc_a_[ik];
    return std::span<const Complex>(back.data(), back.size());
}

void CpuCalculationContext::accept_wfc(std::size_t ik) noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "accept_wfc 须先 prepare_eigensolve 且 ik 在范围内");
    wfc_front_[ik] ^= 1U; // 纯奇偶交换：无数值、无拷贝
}

std::span<double> CpuCalculationContext::evals(std::size_t ik) noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "evals 须先 prepare_eigensolve 且 ik 在范围内");
    return std::span<double>(evals_.data() + ik * nband_, nband_);
}

std::span<const double> CpuCalculationContext::evals(std::size_t ik) const noexcept {
    assert(eigensolve_ready_ && ik < nk_ && "evals 须先 prepare_eigensolve 且 ik 在范围内");
    return std::span<const double>(evals_.data() + ik * nband_, nband_);
}

std::span<double> CpuCalculationContext::kinetic(std::size_t ik) noexcept {
    assert(kb_ready_ && ik < kinetic_.size() && "kinetic 须先 prepare_kb 且 ik 在范围内");
    return std::span<double>(kinetic_[ik].data(), kinetic_[ik].size());
}

std::span<const double> CpuCalculationContext::kinetic(std::size_t ik) const noexcept {
    assert(kb_ready_ && ik < kinetic_.size() && "kinetic 须先 prepare_kb 且 ik 在范围内");
    return std::span<const double>(kinetic_[ik].data(), kinetic_[ik].size());
}

std::span<double> CpuCalculationContext::g_shifted(std::size_t ik) noexcept {
    assert(kb_ready_ && ik < g_shifted_.size() && "g_shifted 须先 prepare_kb 且 ik 在范围内");
    return std::span<double>(g_shifted_[ik].data(), g_shifted_[ik].size());
}

std::span<const double> CpuCalculationContext::g_shifted(std::size_t ik) const noexcept {
    assert(kb_ready_ && ik < g_shifted_.size() && "g_shifted 须先 prepare_kb 且 ik 在范围内");
    return std::span<const double>(g_shifted_[ik].data(), g_shifted_[ik].size());
}

std::span<Complex> CpuCalculationContext::kb_p(std::size_t ik) noexcept {
    assert(kb_ready_ && ik < kb_p_.size() && "kb_p 须先 prepare_kb 且 ik 在范围内");
    return std::span<Complex>(kb_p_[ik].data(), kb_p_[ik].size());
}

std::span<const Complex> CpuCalculationContext::kb_p(std::size_t ik) const noexcept {
    assert(kb_ready_ && ik < kb_p_.size() && "kb_p 须先 prepare_kb 且 ik 在范围内");
    return std::span<const Complex>(kb_p_[ik].data(), kb_p_[ik].size());
}

std::span<double> CpuCalculationContext::kb_c() noexcept {
    assert(kb_ready_ && "kb_c 须先 prepare_kb");
    return std::span<double>(kb_c_.data(), kb_c_.size());
}

std::span<const double> CpuCalculationContext::kb_c() const noexcept {
    assert(kb_ready_ && "kb_c 须先 prepare_kb");
    return std::span<const double>(kb_c_.data(), kb_c_.size());
}

Buffer<Complex>& CpuCalculationContext::psi_work() noexcept {
    assert(eigensolve_ready_ && "psi_work 须先 prepare_eigensolve");
    return psi_work_;
}

Buffer<Complex>& CpuCalculationContext::hpsi_work() noexcept {
    assert(eigensolve_ready_ && "hpsi_work 须先 prepare_eigensolve");
    return hpsi_work_;
}

Buffer<Complex>& CpuCalculationContext::correction() noexcept {
    assert(eigensolve_ready_ && "correction 须先 prepare_eigensolve");
    return correction_;
}

Buffer<Complex>& CpuCalculationContext::hpsi_rotated() noexcept {
    assert(eigensolve_ready_ && "hpsi_rotated 须先 prepare_eigensolve");
    return hpsi_rotated_;
}

Buffer<Complex>& CpuCalculationContext::hpsi_apply() noexcept {
    assert(eigensolve_ready_ && "hpsi_apply 须先 prepare_eigensolve");
    return hpsi_apply_;
}

Buffer<Complex>& CpuCalculationContext::subspace_work() noexcept {
    assert(eigensolve_ready_ && "subspace_work 须先 prepare_eigensolve");
    return subspace_work_;
}

Buffer<double>& CpuCalculationContext::real_work() noexcept {
    assert(eigensolve_ready_ && "real_work 须先 prepare_eigensolve");
    return real_work_;
}

Buffer<Complex>& CpuCalculationContext::band_potential() noexcept {
    assert(kb_ready_ && "band_potential 须先 prepare_kb");
    return band_potential_;
}

Buffer<Complex>& CpuCalculationContext::kb_overlap() noexcept {
    assert(kb_ready_ && "kb_overlap 须先 prepare_kb");
    return kb_overlap_;
}

Buffer<Complex>& CpuCalculationContext::kb_projected() noexcept {
    assert(kb_ready_ && "kb_projected 须先 prepare_kb");
    return kb_projected_;
}

// ---- T3b：rho/potential/fft 驻留（纯追加） ------------------------------------------------

void CpuCalculationContext::prepare_rho() {
    assert(setup_done_ && "prepare_rho 须在 setup 之后");
    const std::size_t slab_count = nplane_local_ * ngrid_x_ * ngrid_y_;
    rho_complex_ = Buffer<Complex>(slab_count);
    rho_ready_ = true;
}

void CpuCalculationContext::prepare_potential() {
    assert(setup_done_ && "prepare_potential 须在 setup 之后");
    const std::size_t slab_count = nplane_local_ * ngrid_x_ * ngrid_y_;
    vh_g_ = Buffer<Complex>(ng_local_density_);
    vloc_g_ = Buffer<Complex>(ng_local_density_);
    vxc_grid_ = Buffer<double>(slab_count);
    vxc_complex_ = Buffer<Complex>(slab_count);
    vxc_g_ = Buffer<Complex>(ng_local_density_);
    potential_ready_ = true;
}

bool CpuCalculationContext::rho_ready() const noexcept {
    return rho_ready_;
}

bool CpuCalculationContext::potential_ready() const noexcept {
    return potential_ready_;
}

bool CpuCalculationContext::setup_done() const noexcept {
    return setup_done_;
}

std::span<Complex> CpuCalculationContext::rho_complex() noexcept {
    assert(rho_ready_ && "rho_complex 须先 prepare_rho");
    return std::span<Complex>(rho_complex_.data(), rho_complex_.size());
}

std::span<Complex> CpuCalculationContext::vh_g() noexcept {
    assert(potential_ready_ && "vh_g 须先 prepare_potential");
    return std::span<Complex>(vh_g_.data(), vh_g_.size());
}

std::span<Complex> CpuCalculationContext::vloc_g() noexcept {
    assert(potential_ready_ && "vloc_g 须先 prepare_potential");
    return std::span<Complex>(vloc_g_.data(), vloc_g_.size());
}

std::span<double> CpuCalculationContext::vxc_grid() noexcept {
    assert(potential_ready_ && "vxc_grid 须先 prepare_potential");
    return std::span<double>(vxc_grid_.data(), vxc_grid_.size());
}

std::span<Complex> CpuCalculationContext::vxc_complex() noexcept {
    assert(potential_ready_ && "vxc_complex 须先 prepare_potential");
    return std::span<Complex>(vxc_complex_.data(), vxc_complex_.size());
}

std::span<Complex> CpuCalculationContext::vxc_g() noexcept {
    assert(potential_ready_ && "vxc_g 须先 prepare_potential");
    return std::span<Complex>(vxc_g_.data(), vxc_g_.size());
}

} // namespace abk
