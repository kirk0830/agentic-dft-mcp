#include "adm/binding/cpu_calculation_context.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_threads.h"
#include "adm/geometry/real_space_partition_scheme.h"
#include "adm/geometry/reciprocal_space_partition_scheme.h"
#include "adm/parallel/comm_ops.h"
#include "adm/pw/box_cache.h"
#include "adm/pw/grid_interpolate.h"
#include "adm/pw/planewave_enumeration.h"
#include "adm/pw/planewave_layout.h"
#include "adm/scf/davidson.h"
#include "adm/scf/ewald.h"
#include "adm/scf/kb.h"
#include "adm/scf/potential.h"
#include "adm/scf/pwproj.h"
#include "adm/scf/spherical_harmonic.h"
#include "adm/scf/structure_factor.h"

namespace adm {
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
    // ADR-0079 D3：布局校验工作区按 slot 定尺（这本就是 setup 的唯一权威尺寸来源）。
    const std::size_t npt_plane = ngrid[0] * ngrid[1];
    validate_taken_wave_.assign(npt_plane, 0);
    validate_locals_wave_.assign(part_wave.ns_local, 0U);
    validate_counts_wave_.assign(nrank, 0U);
    const bool wave_valid = is_fft_partition_valid(part_wave, validate_counts_wave_);
    assert(wave_valid && "波函数布局划分非法");
    std::vector<std::size_t> density_lengths(nstick, ngrid[2]);
    FftGridRankPartition part_density = build_fft_partition_inherit(
        density_lengths, parent_stick, part_wave, ngrid[2], nrank, irank);
    validate_taken_density_.assign(npt_plane, 0);
    validate_locals_density_.assign(part_density.ns_local, 0U);
    validate_counts_density_.assign(nrank, 0U);
    const bool density_valid = is_fft_partition_valid(part_density, validate_counts_density_);
    assert(density_valid && "密度布局划分非法");
    // ADR-0079 P3：通信计数/游标 scratch 按 nrank 定尺（server 串行会话 per-session 复用；
    // gatherv/scatterv 就地转换缓冲与 box_exchange cursor 落点，热路径零分配）。
    comm_count_int_.assign(nrank, 0);
    comm_start_int_.assign(nrank, 0);
    exchange_cursor_.assign(nrank, 0U);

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
    // ADR-0079 D3：校验工作区随 setup 槽释放（setup 重建时定尺复用）。
    std::vector<char>().swap(validate_taken_wave_);
    std::vector<std::size_t>().swap(validate_locals_wave_);
    std::vector<std::size_t>().swap(validate_counts_wave_);
    std::vector<char>().swap(validate_taken_density_);
    std::vector<std::size_t>().swap(validate_locals_density_);
    std::vector<std::size_t>().swap(validate_counts_density_);
    // ADR-0079 P3：通信计数/游标 scratch 随 setup 槽释放（setup 重建时定尺复用）。
    std::vector<std::int32_t>().swap(comm_count_int_);
    std::vector<std::int32_t>().swap(comm_start_int_);
    std::vector<std::size_t>().swap(exchange_cursor_);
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

std::span<char> CpuCalculationContext::validate_taken_wave() noexcept {
    assert(setup_done_ && "validate_taken_wave 须先 setup");
    return std::span<char>(validate_taken_wave_.data(), validate_taken_wave_.size());
}

std::span<std::size_t> CpuCalculationContext::validate_locals_wave() noexcept {
    assert(setup_done_ && "validate_locals_wave 须先 setup");
    return std::span<std::size_t>(validate_locals_wave_.data(), validate_locals_wave_.size());
}

std::span<std::size_t> CpuCalculationContext::validate_counts_wave() noexcept {
    assert(setup_done_ && "validate_counts_wave 须先 setup");
    return std::span<std::size_t>(validate_counts_wave_.data(), validate_counts_wave_.size());
}

std::span<char> CpuCalculationContext::validate_taken_density() noexcept {
    assert(setup_done_ && "validate_taken_density 须先 setup");
    return std::span<char>(validate_taken_density_.data(), validate_taken_density_.size());
}

std::span<std::size_t> CpuCalculationContext::validate_locals_density() noexcept {
    assert(setup_done_ && "validate_locals_density 须先 setup");
    return std::span<std::size_t>(validate_locals_density_.data(), validate_locals_density_.size());
}

std::span<std::size_t> CpuCalculationContext::validate_counts_density() noexcept {
    assert(setup_done_ && "validate_counts_density 须先 setup");
    return std::span<std::size_t>(validate_counts_density_.data(), validate_counts_density_.size());
}

std::span<std::int32_t> CpuCalculationContext::comm_count_int() noexcept {
    assert(setup_done_ && "comm_count_int 须先 setup");
    return std::span<std::int32_t>(comm_count_int_.data(), comm_count_int_.size());
}

std::span<std::int32_t> CpuCalculationContext::comm_start_int() noexcept {
    assert(setup_done_ && "comm_start_int 须先 setup");
    return std::span<std::int32_t>(comm_start_int_.data(), comm_start_int_.size());
}

std::span<std::size_t> CpuCalculationContext::exchange_cursor() noexcept {
    assert(setup_done_ && "exchange_cursor 须先 setup");
    return std::span<std::size_t>(exchange_cursor_.data(), exchange_cursor_.size());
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
    // wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集 stencil 计划随 setup/clean 全清（依赖网格
    // 形状/划分/映射，重建须重发 token；token 种子不回退，避免旧 token 撞上新表）。
    point_stencil_plans_.clear();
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
    std::vector<Buffer<double>>().swap(kb_c_blocks_);
    std::vector<std::span<const double>>().swap(kb_c_block_views_);
    std::vector<std::size_t>().swap(kb_c_block_offsets_);
    vh_g_ = Buffer<Complex>();
    vloc_g_ = Buffer<Complex>();
    vxc_grid_ = Buffer<double>();
    vxc_complex_ = Buffer<Complex>();
    vxc_g_ = Buffer<Complex>();
    rho_complex_ = Buffer<Complex>();
    forces_grid_scratch_ = Buffer<Complex>();
    forces_field_g_ = Buffer<Complex>();
    forces_g_cart_ = Buffer<double>();
    forces_g_squared_ = Buffer<double>();
    forces_kinetic_ = Buffer<double>();
    force_work_ = Buffer<double>();
    force_component_ = Buffer<double>();
    masked_positions_ = Buffer<double>();
    ewald_g_cart_ = Buffer<double>();
    ewald_g_squared_ = Buffer<double>();
    ewald_charge_structure_factor_ = Buffer<Complex>();
    kb_force_projection_local_ = Buffer<Complex>();
    kb_force_projection_ = Buffer<Complex>();
    kb_force_gradient_local_ = Buffer<Complex>();
    kb_force_gradient_ = Buffer<Complex>();
    positions_ = Buffer<double>();
    charges_ = Buffer<double>();
    std::vector<Buffer<Complex>>().swap(vloc_form_factor_);
    std::vector<Buffer<Complex>>().swap(core_form_factor_);
    std::vector<std::span<const Complex>>().swap(vloc_species_views_);
    std::vector<std::span<const Complex>>().swap(core_species_views_);
    std::vector<std::span<const Complex>>().swap(wfc_band_views_);
    std::vector<std::span<const double>>().swap(g_shifted_views_);
    std::vector<std::span<const Complex>>().swap(kb_p_views_);
    std::vector<std::size_t>().swap(rank_by_species_);
    std::vector<std::size_t>().swap(atoms_by_species_);
    std::vector<std::size_t>().swap(species_column_offsets_);
    // T3c-4b E 组（stress）：staging + scratch + Ewald 表 + 记账。
    stress_g_cart_ = Buffer<double>();
    stress_g_squared_ = Buffer<double>();
    std::vector<Buffer<Complex>>().swap(stress_structure_factor_);
    stress_vxc_g_ = Buffer<Complex>();
    stress_ewald_g_cart_ = Buffer<double>();
    stress_ewald_g_squared_ = Buffer<double>();
    stress_ewald_structure_factor_ = Buffer<Complex>();
    stress_pair_vectors_ = Buffer<double>();
    stress_pair_distances_ = Buffer<double>();
    stress_pair_charge_products_ = Buffer<double>();
    std::vector<Buffer<double>>().swap(stress_local_radial_);
    std::vector<Buffer<double>>().swap(stress_core_radial_);
    std::vector<Buffer<double>>().swap(stress_positions_);
    std::vector<Buffer<double>>().swap(stress_valence_charge_);
    stress_weights_ = Buffer<double>();
    stress_local_deriv_integrand_ = Buffer<double>();
    stress_local_radial_derivative_ = Buffer<double>();
    stress_local_derivative_ = Buffer<double>();
    stress_core_derivative_integrand_ = Buffer<double>();
    stress_core_radial_derivative_ = Buffer<double>();
    stress_core_derivative_ = Buffer<double>();
    stress_ewald_weights_ = Buffer<double>();
    stress_kinetic_weights_ = Buffer<double>();
    stress_kb_g_norm_ = Buffer<double>();
    stress_kb_unit_vectors_ = Buffer<double>();
    stress_kb_integrand_ = Buffer<double>();
    stress_kb_radial_fourier_ = Buffer<double>();
    stress_kb_radial_derivative_ = Buffer<double>();
    stress_kb_harmonic_ = Buffer<double>();
    stress_kb_atom_phase_ = Buffer<Complex>();
    stress_kb_projector_derivative_ = Buffer<Complex>();
    stress_kb_derivative_local_ = Buffer<Complex>();
    stress_ewald_g_capacity_ = 0U;
    stress_pair_capacity_ = 0U;
    std::vector<std::size_t>().swap(stress_projectors_by_species_);
    std::vector<std::size_t>().swap(stress_radial_by_species_);
    std::vector<std::size_t>().swap(stress_rank_by_species_);
    stress_alpha_ = 0.0;
    stress_ready_ = false;
    // wave-14/25c-1 F 组（pwproj）：staging + per-k 投影槽 + scratch + 记账。
    std::vector<Buffer<double>>().swap(pwproj_radial_);
    std::vector<std::vector<int>>().swap(pwproj_angular_momenta_);
    std::vector<std::vector<int>>().swap(pwproj_radial_indices_);
    std::vector<Buffer<double>>().swap(pwproj_grid_radius_);
    std::vector<Buffer<double>>().swap(pwproj_grid_weights_);
    std::vector<Buffer<Complex>>().swap(pwproj_p_);
    pwproj_g_norm_ = Buffer<double>();
    pwproj_unit_vectors_ = Buffer<double>();
    pwproj_integrand_ = Buffer<double>();
    pwproj_radial_fourier_ = Buffer<double>();
    pwproj_harmonic_ = Buffer<double>();
    pwproj_block_ = Buffer<Complex>();
    std::vector<std::size_t>().swap(pwproj_columns_by_species_);
    std::vector<std::size_t>().swap(pwproj_radial_by_species_);
    pwproj_natom_ = 0U;
    pwproj_column_total_ = 0U;
    pwproj_key_ = 0U;
    pwproj_ready_ = false;
    // wave-14/25d-1 G 组（KB 列置换表）：随 F 组一起作废（列布局的派生量）。
    std::vector<std::size_t>().swap(kb_from_pwproj_columns_);
    kb_from_pwproj_ready_ = false;
    // wave-18/B1：mask 径向表驻留槽（setup 重建/clean 一律作废，须重 prepare + push）。
    std::vector<Buffer<double>>().swap(mask_radial_);
    mask_radial_ready_ = false;
    // wave-21/E3 + wave-22/B1：小盒几何驻留槽随 setup 重建 / clean 一律作废（须重 prepare + 下行）。
    std::vector<std::size_t>().swap(box_grid_offsets_);
    box_grid_origin_ = Buffer<double>();
    box_grid_spacing_ = Buffer<double>();
    box_grid_shape_ = Buffer<double>();
    box_grid_weights_ = Buffer<double>();
    box_grid_mask_ = Buffer<double>();
    boxes_ready_ = false;
    // wave-22/B6a-1a：盒→rank 划分计划槽随 setup 重建 / clean 作废（计数器保留：单调计量）。
    box_rank_ranges_ = Buffer<double>();
    box_rank_route_ = Buffer<double>();
    box_rank_nrank_ = 0U;
    box_rank_positions_key_ = 0U;
    box_rank_declaration_key_ = 0U;
    box_rank_ready_ = false;
    // wave-21/E4：球格点求积表驻留槽随 setup 重建 / clean 一并作废（须重 setup 下推）。
    box_spherical_points_ = Buffer<double>();
    box_spherical_weights_ = Buffer<double>();
    box_spherical_ready_ = false;
    // wave-22/B2a：S1/S2 盒缓存表随 setup 重建 / clean 一并作废（计数器保留：单调计量，不随
    // release 归零）。S1 物种径向样条 + S2 几何派生表全清，须重 prepare_box_cache。
    std::vector<CubicSpline1D>().swap(box_projector_splines_);
    std::vector<CubicSpline1D>().swap(box_short_splines_);
    std::vector<Buffer<double>>().swap(box_short_nodes_);
    std::vector<Buffer<double>>().swap(box_short_node_values_);
    std::vector<double>().swap(box_rc_);
    box_species_key_ = 0U;
    box_shape_key_ = 0U;
    box_spline_ready_ = false;
    box_table_ready_ = false;
    // wave-23/H23（H2）：β·Y 球格点表独立槽随 setup 重建 / clean 作废（计数器保留：单调计量）。
    spherical_table_key_ = 0U;
    spherical_table_ready_ = false;
    box_beta_y_uniform_ = Buffer<double>();
    beta_y_uniform_gradient_ = Buffer<double>();
    box_beta_y_spherical_ = Buffer<double>();
    box_beta_y_gradient_ = Buffer<double>();
    box_short_values_ = Buffer<double>();
    box_short_gradient_ = Buffer<double>();
    box_points_ = Buffer<double>();
    box_anchor_centers_ = Buffer<double>();
    box_upload_weights_ = Buffer<double>();
    box_upload_offsets_ = Buffer<double>();
    spherical_upload_weights_ = Buffer<double>();
    spherical_upload_offsets_ = Buffer<double>();
    std::vector<std::int64_t>().swap(spherical_upload_offsets_long_);
    spherical_stencil_points_ = 0U;
    // wave-23/C16：stencil 网格样条因子随 setup 重建 / clean 作废（须重 prepare_box_cache）。
    stencil_spline_factor_.reset();
    clear_box_coupling_tables();
    // wave-23/C2（F3b）：加密网格（s≥2）FFT 槽的真实输入含 setup 期布局（ngrid_* / maps_wave_ /
    // part_wave_ / stick_columns_wave_），setup 重建 / clean 必须作废它（`prepare_boxes` /
    // `prepare_pwproj` 不再连带作废——它们不动这些输入；槽自身按 refine 键跳过重建）。
    invalidate_refined_fft();
    std::vector<std::uint32_t>().swap(box_species_);
    std::vector<std::size_t>().swap(box_spherical_offsets_);
    // wave-22/B2b：长程局域势 G 表槽 + psinkr 惰性块随 release 作废（计数器保留：单调计量）。
    vloc_lr_g_ = Buffer<Complex>();
    std::vector<Buffer<double>>().swap(vloc_sr_nodes_);
    std::vector<Buffer<double>>().swap(vloc_sr_values_);
    vloc_sr_cutoffs_ = Buffer<double>();
    vloc_lr_ready_ = false;
    vloc_lr_key_ = 0U;
    psinkr_ = Buffer<Complex>();
    psinkr_ready_ = false;
    psinkr_ik_ = 0U;
    psinkr_iband_ = 0U;
    psinkr_version_ = 0U;
    // wave-22/B6b-2：wfc 版本镜像随 release 清空（盒路径计数保留：单调计量）。
    std::vector<std::uint64_t>().swap(wfc_versions_);
    // wave-22/B3：盒局域 FFT/NUFFT 句柄随 setup 重建 / clean 作废（计数器保留：单调计量）。
    invalidate_box_transforms();
    natom_forces_ = 0U;
    nspecies_forces_ = 0U;
    std::vector<std::int32_t>().swap(forces_species_index_);
    cutoff_rho_hartree_ = 0.0;
    nband_ = 0U;
    expansion_factor_ = 0U;
    ng_w_max_ = 0U;
    kb_rank_ = 0U;
    eigensolve_ready_ = false;
    kb_ready_ = false;
    rho_ready_ = false;
    potential_ready_ = false;
    forces_ready_ = false;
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
    // wave-22/B2b：psinkr 惰性驻留块随 eigensolve 组定尺（density 实空间 slab 布局）；重备料
    // 作废旧块（标签失配 ⇒ 下次 ensure 重 iFFT；计数器单调累计不归零）。
    psinkr_ = Buffer<Complex>(nplane_local_ * ngrid_x_ * ngrid_y_);
    psinkr_ready_ = false;
    psinkr_ik_ = 0U;
    psinkr_iband_ = 0U;
    psinkr_version_ = 0U;
    // wave-22/B6b-2：wfc 版本镜像随 prepare_eigensolve 归零（与 client `allocate_eigensolve`
    // 的 `record_wfc_reset` 同事件）。
    wfc_versions_.assign(nk_, 0U);
    nband_ = nband;
    expansion_factor_ = expansion_factor;
    ng_w_max_ = ng_w_max;
    eigensolve_ready_ = true;
}

bool CpuCalculationContext::kb_c_offsets_match(
    std::span<const std::size_t> offsets) const noexcept {
    if (offsets.size() != kb_c_block_offsets_.size() ||
        kb_c_block_views_.size() + 1U != offsets.size()) {
        return false;
    }
    for (std::size_t index = 0; index < offsets.size(); ++index) {
        if (offsets[index] != kb_c_block_offsets_[index]) {
            return false;
        }
    }
    return true;
}

void CpuCalculationContext::layout_kb_c_blocks(std::span<const std::size_t> offsets,
                                               bool preserve_content) {
    assert(!offsets.empty() && offsets.front() == 0U && "KB 耦合块偏移须从 0 起");
    // 25f-4a 生命周期契约：prepare_forces 重入且物种列偏移逐值相同 ⇒ 保留块内容（耦合只依赖
    // 物种/列布局，不依赖 positions/bands；恢复旧 kb_c_ 语义）；偏移变更或 prepare_kb 重入 ⇒
    // 清零重划（须重 push）。
    if (preserve_content && kb_c_offsets_match(offsets)) {
        return;
    }
    kb_c_blocks_.clear();
    kb_c_blocks_.reserve(offsets.size() - 1U);
    for (std::size_t kappa = 0; kappa + 1U < offsets.size(); ++kappa) {
        const std::size_t width = offsets[kappa + 1U] - offsets[kappa];
        kb_c_blocks_.emplace_back(width * width);
    }
    kb_c_block_views_.clear();
    kb_c_block_views_.reserve(kb_c_blocks_.size());
    for (const Buffer<double>& block : kb_c_blocks_) {
        kb_c_block_views_.emplace_back(block.data(), block.size());
    }
    kb_c_block_offsets_.assign(offsets.begin(), offsets.end());
}

void CpuCalculationContext::prepare_kb(std::span<const int> angular_momenta, std::size_t natom) {
    assert(setup_done_ && "prepare_kb 须在 setup 之后");
    const std::size_t rank = kb_column_rank(angular_momenta, natom);
    // 25f-4 / MS-C1：forces 已备料时物种列偏移总秩必须与本次 rank 一致；不一致是调用方配置
    // 错误（多物种平铺 angular_momenta 与 prepare_forces 的逐物种通道表不同源），**显式抛错**
    // 把失败提前到 prepare_kb（旧实现静默退化为单块，错误延后到 push_kb_c_block 才炸）。
    // 校验先于任何状态改动 ⇒ 失败路径保留既有已备料状态。
    if (forces_ready_ && species_column_offsets_.size() >= 2U &&
        species_column_offsets_.back() != rank) {
        throw std::invalid_argument(
            "prepare_kb: 列秩 " + std::to_string(rank) +
            " 与 prepare_forces 的物种列偏移总秩 " +
            std::to_string(species_column_offsets_.back()) +
            " 不一致（多物种平铺 angular_momenta 须与 prepare_forces 的逐物种通道表同源）");
    }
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
    kb_p_views_.clear();
    kb_p_views_.reserve(nk_);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        kb_p_views_.emplace_back(kb_p_[ik].data(), kb_p_[ik].size());
    }
    // 25f-4（ADR-0055 D2）：耦合以逐物种块存储（单一权威；无 rank² 全矩阵驻留）。
    // forces 已备料且物种列偏移与总秩一致 ⇒ 保持逐物种划分（重入不丢物种块）；未备料 forces
    // 时单块 (rank, rank)（不匹配已在函数入口显式拒绝）。25f-4a：prepare_kb 重入**一律清零
    // 重划**（旧语义对齐：新 KB 分配须重推耦合）。
    const std::size_t single_offsets[2U] = {0U, rank};
    if (forces_ready_ && species_column_offsets_.size() >= 2U) {
        layout_kb_c_blocks(species_column_offsets_, false);
    } else {
        layout_kb_c_blocks(single_offsets, false);
    }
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
    // wave-22/B2b：front 指针变了 ⇒ psinkr 惰性块标签失效（下次 ensure 重 iFFT；零拷贝视图
    // 就地改 wfc 无法自动探测，由调用方显式 invalidate_psinkr 契约补齐）。
    psinkr_ready_ = false;
    // wave-22/B6b-2：wfc 版本递增（与 client `accept_wfc` / eigensolve-OK 的自动脏事件同拍）。
    if (ik < wfc_versions_.size()) {
        ++wfc_versions_[ik];
    }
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

std::size_t CpuCalculationContext::kb_c_block_count() const noexcept {
    return kb_ready_ ? kb_c_blocks_.size() : 0U;
}

std::size_t CpuCalculationContext::kb_c_block_rank(std::size_t kappa) const noexcept {
    assert(kb_ready_ && kappa + 1U < kb_c_block_offsets_.size() && "kb_c_block_rank 的 kappa 越界");
    return kb_c_block_offsets_[kappa + 1U] - kb_c_block_offsets_[kappa];
}

std::span<double> CpuCalculationContext::kb_c_block(std::size_t kappa) noexcept {
    assert(kb_ready_ && kappa < kb_c_blocks_.size() && "kb_c_block 的 kappa 越界");
    return std::span<double>(kb_c_blocks_[kappa].data(), kb_c_blocks_[kappa].size());
}

std::span<const double> CpuCalculationContext::kb_c_block(std::size_t kappa) const noexcept {
    assert(kb_ready_ && kappa < kb_c_block_views_.size() && "kb_c_block 的 kappa 越界");
    return kb_c_block_views_[kappa];
}

std::span<const std::span<const double>> CpuCalculationContext::kb_c_block_views() const noexcept {
    assert(kb_ready_ && "kb_c_block_views 须先 prepare_kb");
    return std::span<const std::span<const double>>(kb_c_block_views_.data(),
                                                    kb_c_block_views_.size());
}

std::span<const std::size_t> CpuCalculationContext::kb_c_block_offsets() const noexcept {
    assert(kb_ready_ && "kb_c_block_offsets 须先 prepare_kb");
    return std::span<const std::size_t>(kb_c_block_offsets_.data(), kb_c_block_offsets_.size());
}

void CpuCalculationContext::push_kb_c_block(std::size_t kappa, std::span<const double> values) {
    assert(kb_ready_ && "push_kb_c_block 须先 prepare_kb");
    if (kappa >= kb_c_blocks_.size()) {
        throw std::invalid_argument("push_kb_c_block: 物种块 " + std::to_string(kappa) +
                                    " 越界（块数 " + std::to_string(kb_c_blocks_.size()) + "）");
    }
    const std::size_t width = kb_c_block_rank(kappa);
    if (values.size() != width * width) {
        throw std::invalid_argument("push_kb_c_block: 物种 " + std::to_string(kappa) + " 块长 " +
                                    std::to_string(values.size()) + " != rank_κ² (" +
                                    std::to_string(width * width) + ")");
    }
    std::copy(values.begin(), values.end(), kb_c_blocks_[kappa].data());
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
    // wave-22/B2b：长程局域势 G 表槽随 potential 组定尺（与 vloc_g 同槽型近邻）；重备料清零
    // ⇒ vloc_lr 作废（须重 prepare_vloc_lr）。
    vloc_lr_g_ = Buffer<Complex>(ng_local_density_);
    vloc_lr_ready_ = false;
    vloc_lr_key_ = 0U;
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

// ---- T3c：forces 驻留（纯追加） ------------------------------------------------------------

void CpuCalculationContext::prepare_forces(
    std::size_t natom, std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::size_t> radial_sizes,
    std::span<const std::uint8_t> nlcc_presence_by_species,
    std::span<const std::int32_t> species_index, double cutoff_rho_hartree) {
    assert(setup_done_ && "prepare_forces 须在 setup 之后");
    assert(eigensolve_ready_ && "prepare_forces 须在 prepare_eigensolve 之后（消费 nband/wfc）");
    // U1 收尾：非盒 AO 路径无需 prepare_kb；KB 力 scratch 的列秩由本函数逐物种 rank 求和定尺。
    assert(natom >= 1U && "natom 至少为 1");
    const std::size_t nspecies = angular_momenta_by_species.size();
    assert(nspecies >= 1U && "angular_momenta_by_species outer 至少一项");
    assert(radial_sizes.size() == nspecies && "逐物种径向网格点数与 angular outer 同长");
    assert(nlcc_presence_by_species.size() == nspecies && "presence 与 angular outer 同长");
    assert((species_index.empty() || species_index.size() == natom) &&
           "species_index 须为空（单袋）或长度 natom");
    assert((nspecies <= 1U || species_index.size() == natom) &&
           "多物种 prepare 须给出长度 natom 的 species_index");
    for (const std::int32_t label : species_index) {
        assert(label >= 0 && static_cast<std::size_t>(label) < nspecies &&
               "species_index 标签越界");
    }
    assert(cutoff_rho_hartree > 0.0 && "cutoff_rho_hartree 必须为正（Ewald 容量上界）");

    const std::size_t slab_count = nplane_local_ * ngrid_x_ * ngrid_y_;
    const std::size_t ng_d = ng_local_density_;
    const std::size_t nband_max = nband_;
    // 逐原子物种号驻留（单物种空输入 ⇒ 全 0；非盒 prepare_vloc_lr 消费同一输入）。
    forces_species_index_.assign(natom, 0);
    if (species_index.size() == natom) {
        std::copy(species_index.begin(), species_index.end(), forces_species_index_.begin());
    }
    rank_by_species_.assign(nspecies, 0U);
    atoms_by_species_.assign(nspecies, 0U);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        std::size_t atoms = natom;
        if (nspecies > 1U) {
            atoms = 0U;
            for (const std::int32_t label : species_index) {
                atoms += static_cast<std::size_t>(label) == kappa ? 1U : 0U;
            }
        }
        atoms_by_species_[kappa] = atoms;
        rank_by_species_[kappa] = kb_column_rank(angular_momenta_by_species[kappa], atoms);
    }
    const std::size_t ewald_capacity = ewald_g_capacity(
        std::span<const double>(lattice_.data(), lattice_.size()), cutoff_rho_hartree);
    assert(ewald_capacity > 0U && "Ewald G 球容量为 0（cell 退化或 cutoff 非法）");

    forces_grid_scratch_ = Buffer<Complex>(slab_count);
    forces_field_g_ = Buffer<Complex>(ng_d);
    forces_g_cart_ = Buffer<double>(3U * ng_d);
    forces_g_squared_ = Buffer<double>(ng_d);
    forces_kinetic_ = Buffer<double>(ng_d);
    force_work_ = Buffer<double>(3U * natom);
    force_component_ = Buffer<double>(3U * natom);
    masked_positions_ = Buffer<double>(3U * natom);
    ewald_g_cart_ = Buffer<double>(3U * ewald_capacity);
    ewald_g_squared_ = Buffer<double>(ewald_capacity);
    ewald_charge_structure_factor_ = Buffer<Complex>(ewald_capacity);
    // KB 非局域力全局 scratch：内核一次消费全局 kb_p + 耦合块，按本函数逐物种总列秩定尺
    // （与 prepare_kb 的 kb_rank_ 同值，但非盒路径无需先 prepare_kb）。
    std::size_t total_column_rank = 0U;
    for (const std::size_t rank : rank_by_species_) {
        total_column_rank += rank;
    }
    kb_force_projection_local_ = Buffer<Complex>(total_column_rank * nband_max);
    kb_force_projection_ = Buffer<Complex>(total_column_rank * nband_max);
    kb_force_gradient_local_ = Buffer<Complex>(3U * total_column_rank * nband_max);
    kb_force_gradient_ = Buffer<Complex>(3U * total_column_rank * nband_max);

    // D-staging：UPF 表/positions/charges 只 own 存储，内容由 Python 非热点原语填。
    positions_ = Buffer<double>(3U * natom);
    charges_ = Buffer<double>(natom);
    vloc_form_factor_.clear();
    core_form_factor_.clear();
    vloc_form_factor_.reserve(nspecies);
    core_form_factor_.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        vloc_form_factor_.emplace_back(ng_d);
        core_form_factor_.emplace_back(nlcc_presence_by_species[kappa] == 0U ? 0U : ng_d);
    }

    // 驻留 span 表：此处一次性建好（Buffer 指针此后稳定），per-k 两条每调用刷新。
    vloc_species_views_.clear();
    core_species_views_.clear();
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        vloc_species_views_.emplace_back(vloc_form_factor_[kappa].data(),
                                         vloc_form_factor_[kappa].size());
        core_species_views_.emplace_back(core_form_factor_[kappa].data(),
                                         core_form_factor_[kappa].size());
    }
    wfc_band_views_.assign(nk_, std::span<const Complex>());
    g_shifted_views_.assign(nk_, std::span<const double>());
    // 物种列块前缀和（长 nspecies+1；偏移由既有 kb_column_rank 计数推出，不重算）。
    species_column_offsets_.assign(nspecies + 1U, 0U);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        species_column_offsets_[kappa + 1U] =
            species_column_offsets_[kappa] + rank_by_species_[kappa];
    }
    // 25f-4 / 25f-4a：KB 耦合块按物种列偏移布局（逐物种 D_κ 块）。重入时偏移逐值相同 ⇒ 保留
    // 块内容（耦合只依赖物种/列布局；覆盖 nspin=2 重入 allocate_forces 路径）；偏移变更 ⇒
    // 清零重划。
    layout_kb_c_blocks(species_column_offsets_, true);

    natom_forces_ = natom;
    nspecies_forces_ = nspecies;
    cutoff_rho_hartree_ = cutoff_rho_hartree;
    // wave-22/B2b：positions 槽重建 ⇒ vloc_lr_g（依赖结构因子）作废。
    vloc_lr_ready_ = false;
    vloc_lr_key_ = 0U;
    forces_ready_ = true;
}

bool CpuCalculationContext::forces_ready() const noexcept {
    return forces_ready_;
}

std::size_t CpuCalculationContext::forces_natom() const noexcept {
    return natom_forces_;
}

std::size_t CpuCalculationContext::forces_nspecies() const noexcept {
    return nspecies_forces_;
}

double CpuCalculationContext::forces_cutoff_rho_hartree() const noexcept {
    return cutoff_rho_hartree_;
}

std::span<double> CpuCalculationContext::positions() noexcept {
    assert(forces_ready_ && "positions 须先 prepare_forces");
    return std::span<double>(positions_.data(), positions_.size());
}

std::span<double> CpuCalculationContext::charges() noexcept {
    assert(forces_ready_ && "charges 须先 prepare_forces");
    return std::span<double>(charges_.data(), charges_.size());
}

std::span<Complex> CpuCalculationContext::vloc_form_factor(std::size_t kappa) noexcept {
    assert(forces_ready_ && kappa < vloc_form_factor_.size() &&
           "vloc_form_factor 须先 prepare_forces");
    return std::span<Complex>(vloc_form_factor_[kappa].data(), vloc_form_factor_[kappa].size());
}

std::span<Complex> CpuCalculationContext::core_form_factor(std::size_t kappa) noexcept {
    assert(forces_ready_ && kappa < core_form_factor_.size() &&
           "core_form_factor 须先 prepare_forces");
    return std::span<Complex>(core_form_factor_[kappa].data(), core_form_factor_[kappa].size());
}

std::span<Complex> CpuCalculationContext::forces_grid_scratch() noexcept {
    assert(forces_ready_ && "forces_grid_scratch 须先 prepare_forces");
    return std::span<Complex>(forces_grid_scratch_.data(), forces_grid_scratch_.size());
}

std::span<Complex> CpuCalculationContext::forces_field_g() noexcept {
    assert(forces_ready_ && "forces_field_g 须先 prepare_forces");
    return std::span<Complex>(forces_field_g_.data(), forces_field_g_.size());
}

std::span<double> CpuCalculationContext::forces_g_cart() noexcept {
    assert(forces_ready_ && "forces_g_cart 须先 prepare_forces");
    return std::span<double>(forces_g_cart_.data(), forces_g_cart_.size());
}

std::span<double> CpuCalculationContext::forces_g_squared() noexcept {
    assert(forces_ready_ && "forces_g_squared 须先 prepare_forces");
    return std::span<double>(forces_g_squared_.data(), forces_g_squared_.size());
}

std::span<double> CpuCalculationContext::forces_kinetic() noexcept {
    assert(forces_ready_ && "forces_kinetic 须先 prepare_forces");
    return std::span<double>(forces_kinetic_.data(), forces_kinetic_.size());
}

std::span<double> CpuCalculationContext::force_work() noexcept {
    assert(forces_ready_ && "force_work 须先 prepare_forces");
    return std::span<double>(force_work_.data(), force_work_.size());
}

std::span<double> CpuCalculationContext::force_component() noexcept {
    assert(forces_ready_ && "force_component 须先 prepare_forces");
    return std::span<double>(force_component_.data(), force_component_.size());
}

std::span<double> CpuCalculationContext::masked_positions() noexcept {
    assert(forces_ready_ && "masked_positions 须先 prepare_forces");
    return std::span<double>(masked_positions_.data(), masked_positions_.size());
}

std::span<double> CpuCalculationContext::ewald_g_cart() noexcept {
    assert(forces_ready_ && "ewald_g_cart 须先 prepare_forces");
    return std::span<double>(ewald_g_cart_.data(), ewald_g_cart_.size());
}

std::span<double> CpuCalculationContext::ewald_g_squared() noexcept {
    assert(forces_ready_ && "ewald_g_squared 须先 prepare_forces");
    return std::span<double>(ewald_g_squared_.data(), ewald_g_squared_.size());
}

std::span<Complex> CpuCalculationContext::ewald_charge_structure_factor() noexcept {
    assert(forces_ready_ && "ewald_charge_structure_factor 须先 prepare_forces");
    return std::span<Complex>(ewald_charge_structure_factor_.data(),
                              ewald_charge_structure_factor_.size());
}

std::span<Complex> CpuCalculationContext::kb_force_projection_local() noexcept {
    assert(forces_ready_ && "kb_force_projection_local 须先 prepare_forces");
    return std::span<Complex>(kb_force_projection_local_.data(), kb_force_projection_local_.size());
}

std::span<Complex> CpuCalculationContext::kb_force_projection() noexcept {
    assert(forces_ready_ && "kb_force_projection 须先 prepare_forces");
    return std::span<Complex>(kb_force_projection_.data(), kb_force_projection_.size());
}

std::span<Complex> CpuCalculationContext::kb_force_gradient_local() noexcept {
    assert(forces_ready_ && "kb_force_gradient_local 须先 prepare_forces");
    return std::span<Complex>(kb_force_gradient_local_.data(), kb_force_gradient_local_.size());
}

std::span<Complex> CpuCalculationContext::kb_force_gradient() noexcept {
    assert(forces_ready_ && "kb_force_gradient 须先 prepare_forces");
    return std::span<Complex>(kb_force_gradient_.data(), kb_force_gradient_.size());
}

std::span<const std::size_t> CpuCalculationContext::species_column_offsets() const noexcept {
    assert(forces_ready_ && "species_column_offsets 须先 prepare_forces");
    return std::span<const std::size_t>(species_column_offsets_.data(),
                                        species_column_offsets_.size());
}

std::span<std::span<const Complex>> CpuCalculationContext::vloc_species_views() noexcept {
    assert(forces_ready_ && "vloc_species_views 须先 prepare_forces");
    return std::span<std::span<const Complex>>(vloc_species_views_.data(),
                                               vloc_species_views_.size());
}

std::span<std::span<const Complex>> CpuCalculationContext::core_species_views() noexcept {
    assert(forces_ready_ && "core_species_views 须先 prepare_forces");
    return std::span<std::span<const Complex>>(core_species_views_.data(),
                                               core_species_views_.size());
}

std::span<std::span<const Complex>> CpuCalculationContext::wfc_band_views() noexcept {
    assert(forces_ready_ && "wfc_band_views 须先 prepare_forces");
    return std::span<std::span<const Complex>>(wfc_band_views_.data(), wfc_band_views_.size());
}

std::span<std::span<const double>> CpuCalculationContext::g_shifted_views() noexcept {
    assert(forces_ready_ && "g_shifted_views 须先 prepare_forces");
    return std::span<std::span<const double>>(g_shifted_views_.data(), g_shifted_views_.size());
}

std::span<std::span<const Complex>> CpuCalculationContext::kb_p_views() noexcept {
    assert(kb_ready_ && "kb_p_views 须先 prepare_kb");
    return std::span<std::span<const Complex>>(kb_p_views_.data(), kb_p_views_.size());
}

// ---- T3c-4b：stress 驻留（纯追加） ---------------------------------------------------------

void CpuCalculationContext::prepare_stress(double alpha, std::size_t nspecies) {
    assert(setup_done_ && "prepare_stress 须在 setup 之后");
    assert(eigensolve_ready_ && "prepare_stress 须在 prepare_eigensolve 之后（消费 nband_）");
    assert(kb_ready_ && "prepare_stress 须在 prepare_kb 之后（消费 kb_rank_）");
    assert(forces_ready_ && "prepare_stress 须在 prepare_forces 之后（共享 UPF 表/positions）");
    assert(nspecies >= 1U && "stress 逐物种槽数至少为 1");
    assert(nspecies == nspecies_forces_ &&
           "prepare_stress 的 nspecies 须等于 prepare_forces 的物种数（逐物种槽位逐物种定尺）");
    assert(alpha > 0.0 && "alpha 必须为正（Bohr^-2；Ewald pair 列表容量上界）");

    const std::size_t ng_d = ng_local_density_;
    const std::size_t ng_w_max = wave_max();
    const std::span<const double> cell(lattice_.data(), lattice_.size());
    const std::size_t g_capacity = ewald_g_capacity(cell, cutoff_rho_hartree_);
    assert(g_capacity > 0U && "Ewald G 球容量为 0（cell 退化或 cutoff 非法）");
    const std::size_t pair_capacity = ewald_pair_capacity(cell, alpha, natom_forces_);
    assert(pair_capacity > 0U && "Ewald pair 容量为 0（cell/α 非法）");
    const std::size_t ewald_weights = std::max(g_capacity, pair_capacity);

    // 逐物种槽位的定尺（各物种 mesh/投影子数/列秩可不同）⇒ 先扫一遍取 scratch 上界。
    std::size_t max_projectors = 0U;
    std::size_t max_radial = 0U;
    std::size_t max_rank = 0U;
    std::vector<std::size_t> projectors_by_species(nspecies, 0U);
    std::vector<std::size_t> radial_by_species(nspecies, 0U);
    // 25e-3b：F 组（pwproj）是径向表唯一权威来源；D 径向四槽删除后反推兜底退役 ⇒
    // prepare_stress 硬前置 prepare_pwproj（缺则调用序错误，断言即失败，不静默降级）。
    assert(pwproj_ready_ &&
           "prepare_stress 须在 prepare_pwproj 之后（F 组是应力径向表唯一权威来源）");
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        assert(nspecies == pwproj_nspecies() &&
               "prepare_pwproj 的物种数须等于 prepare_forces（应力逐物种槽位定尺取 F 组）");
        const std::size_t radial = pwproj_radial_size(kappa);
        const std::size_t projectors = pwproj_channel_count(kappa);
        assert(radial >= 1U && "pwproj 径向网格点数至少为 1");
        assert(projectors >= 1U && "pwproj 通道数至少为 1");
        const std::size_t rank = rank_by_species_.empty() ? 0U : rank_by_species_[kappa];
        assert(rank >= 1U && "物种列秩至少为 1（prepare_kb 的 flat angular 须覆盖全部原子）");
        radial_by_species[kappa] = radial;
        projectors_by_species[kappa] = projectors;
        max_radial = std::max(max_radial, radial);
        max_projectors = std::max(max_projectors, projectors);
        max_rank = std::max(max_rank, rank);
    }

    // staging（Python 填）：球内 G/结构因子/v_xc(G) + Ewald G 球 + pair 列表。
    stress_g_cart_ = Buffer<double>(SPHERE_K_STRIDE * ng_d);
    stress_g_squared_ = Buffer<double>(ng_d);
    stress_vxc_g_ = Buffer<Complex>(ng_d);
    stress_ewald_g_cart_ = Buffer<double>(SPHERE_K_STRIDE * g_capacity);
    stress_ewald_g_squared_ = Buffer<double>(g_capacity);
    stress_ewald_structure_factor_ = Buffer<Complex>(g_capacity);
    stress_pair_vectors_ = Buffer<double>(SPHERE_K_STRIDE * pair_capacity);
    stress_pair_distances_ = Buffer<double>(pair_capacity);
    stress_pair_charge_products_ = Buffer<double>(pair_capacity);
    // scratch（核写）：五个全局项的通量权重 + 局域/NLCC 导数链 + Ewald 权重。
    stress_weights_ = Buffer<double>(ng_d);
    stress_local_deriv_integrand_ = Buffer<double>(max_radial);
    stress_local_radial_derivative_ = Buffer<double>(ng_d);
    stress_local_derivative_ = Buffer<double>(ng_d);
    stress_core_derivative_integrand_ = Buffer<double>(max_radial);
    stress_core_radial_derivative_ = Buffer<double>(ng_d);
    stress_core_derivative_ = Buffer<double>(ng_d);
    stress_ewald_weights_ = Buffer<double>(ewald_weights);
    // 逐 k 项（动能/非局域）的 scratch：都按本 rank 最大球长定价。
    stress_kinetic_weights_ = Buffer<double>(ng_w_max);
    stress_kb_g_norm_ = Buffer<double>(ng_w_max);
    stress_kb_unit_vectors_ = Buffer<double>(SPHERE_K_STRIDE * ng_w_max);
    stress_kb_integrand_ = Buffer<double>(max_radial);
    stress_kb_radial_fourier_ = Buffer<double>(max_projectors * ng_w_max);
    stress_kb_radial_derivative_ = Buffer<double>(max_projectors * ng_w_max);
    stress_kb_harmonic_ = Buffer<double>(ng_w_max);
    stress_kb_atom_phase_ = Buffer<Complex>(ng_w_max);
    stress_kb_projector_derivative_ = Buffer<Complex>(ng_w_max * max_rank);
    stress_kb_derivative_local_ = Buffer<Complex>(nband_ * max_rank);

    // wave-22/B2a：`stress_local_radial` 槽已随 prepare_pwproj 定尺（解耦应力门）——本函数
    // **不重建**它（保留可能已 push 的 V_loc 内容；禁第二张 V_loc r 表）。只核对形状一致。
    if (stress_local_radial_.size() != nspecies) {
        throw std::invalid_argument(
            "prepare_stress: stress_local_radial 槽须由 prepare_pwproj 按物种数定尺（当前 " +
            std::to_string(stress_local_radial_.size()) + " vs nspecies " +
            std::to_string(nspecies) + "），请先 prepare_pwproj");
    }
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        if (stress_local_radial_[kappa].size() != radial_by_species[kappa]) {
            throw std::invalid_argument("prepare_stress: stress_local_radial 物种 " +
                                        std::to_string(kappa) + " 槽长与 pwproj 径向网格不符");
        }
    }
    // 逐物种 staging 槽（order = kappa；reserve 后 emplace，指针此后稳定）。
    stress_structure_factor_.clear();
    stress_core_radial_.clear();
    stress_positions_.clear();
    stress_valence_charge_.clear();
    stress_structure_factor_.reserve(nspecies);
    stress_core_radial_.reserve(nspecies);
    stress_positions_.reserve(nspecies);
    stress_valence_charge_.reserve(nspecies);
    stress_projectors_by_species_.clear();
    stress_radial_by_species_.clear();
    stress_rank_by_species_.clear();
    stress_projectors_by_species_.reserve(nspecies);
    stress_radial_by_species_.reserve(nspecies);
    stress_rank_by_species_.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t rank = rank_by_species_[kappa];
        stress_structure_factor_.emplace_back(ng_d);
        stress_core_radial_.emplace_back(radial_by_species[kappa]);
        stress_positions_.emplace_back(3U * atoms_by_species_[kappa]);
        stress_valence_charge_.emplace_back(1U);
        stress_projectors_by_species_.push_back(projectors_by_species[kappa]);
        stress_radial_by_species_.push_back(radial_by_species[kappa]);
        stress_rank_by_species_.push_back(rank);
    }

    stress_ewald_g_capacity_ = g_capacity;
    stress_pair_capacity_ = pair_capacity;
    stress_alpha_ = alpha;
    stress_ready_ = true;
}

bool CpuCalculationContext::stress_ready() const noexcept {
    return stress_ready_;
}

double CpuCalculationContext::stress_alpha() const noexcept {
    return stress_alpha_;
}

std::size_t CpuCalculationContext::stress_ewald_g_capacity() const noexcept {
    return stress_ewald_g_capacity_;
}

std::size_t CpuCalculationContext::stress_ewald_pair_capacity() const noexcept {
    return stress_pair_capacity_;
}

std::size_t CpuCalculationContext::stress_nspecies() const noexcept {
    return stress_rank_by_species_.size();
}

std::size_t CpuCalculationContext::stress_projector_count(std::size_t kappa) const noexcept {
    assert(kappa < stress_projectors_by_species_.size() && "stress_projector_count 的 kappa 越界");
    return kappa < stress_projectors_by_species_.size() ? stress_projectors_by_species_[kappa] : 0U;
}

std::size_t CpuCalculationContext::stress_radial_size(std::size_t kappa) const noexcept {
    assert(kappa < stress_radial_by_species_.size() && "stress_radial_size 的 kappa 越界");
    return kappa < stress_radial_by_species_.size() ? stress_radial_by_species_[kappa] : 0U;
}

std::size_t CpuCalculationContext::stress_kb_rank(std::size_t kappa) const noexcept {
    assert(kappa < stress_rank_by_species_.size() && "stress_kb_rank 的 kappa 越界");
    return kappa < stress_rank_by_species_.size() ? stress_rank_by_species_[kappa] : 0U;
}

std::span<double> CpuCalculationContext::stress_g_cart() noexcept {
    assert(stress_ready_ && "stress_g_cart 须先 prepare_stress");
    return std::span<double>(stress_g_cart_.data(), stress_g_cart_.size());
}

std::span<double> CpuCalculationContext::stress_g_squared() noexcept {
    assert(stress_ready_ && "stress_g_squared 须先 prepare_stress");
    return std::span<double>(stress_g_squared_.data(), stress_g_squared_.size());
}

std::span<Complex> CpuCalculationContext::stress_structure_factor(std::size_t kappa) noexcept {
    assert(stress_ready_ && "stress_structure_factor 须先 prepare_stress");
    assert(kappa < stress_structure_factor_.size() && "stress_structure_factor 的 kappa 越界");
    return std::span<Complex>(stress_structure_factor_[kappa].data(),
                              stress_structure_factor_[kappa].size());
}

std::span<Complex> CpuCalculationContext::stress_vxc_g() noexcept {
    assert(stress_ready_ && "stress_vxc_g 须先 prepare_stress");
    return std::span<Complex>(stress_vxc_g_.data(), stress_vxc_g_.size());
}

std::span<double> CpuCalculationContext::stress_ewald_g_cart() noexcept {
    assert(stress_ready_ && "stress_ewald_g_cart 须先 prepare_stress");
    return std::span<double>(stress_ewald_g_cart_.data(), stress_ewald_g_cart_.size());
}

std::span<double> CpuCalculationContext::stress_ewald_g_squared() noexcept {
    assert(stress_ready_ && "stress_ewald_g_squared 须先 prepare_stress");
    return std::span<double>(stress_ewald_g_squared_.data(), stress_ewald_g_squared_.size());
}

std::span<Complex> CpuCalculationContext::stress_ewald_structure_factor() noexcept {
    assert(stress_ready_ && "stress_ewald_structure_factor 须先 prepare_stress");
    return std::span<Complex>(stress_ewald_structure_factor_.data(),
                              stress_ewald_structure_factor_.size());
}

std::span<double> CpuCalculationContext::stress_pair_vectors() noexcept {
    assert(stress_ready_ && "stress_pair_vectors 须先 prepare_stress");
    return std::span<double>(stress_pair_vectors_.data(), stress_pair_vectors_.size());
}

std::span<double> CpuCalculationContext::stress_pair_distances() noexcept {
    assert(stress_ready_ && "stress_pair_distances 须先 prepare_stress");
    return std::span<double>(stress_pair_distances_.data(), stress_pair_distances_.size());
}

std::span<double> CpuCalculationContext::stress_pair_charge_products() noexcept {
    assert(stress_ready_ && "stress_pair_charge_products 须先 prepare_stress");
    return std::span<double>(stress_pair_charge_products_.data(),
                             stress_pair_charge_products_.size());
}

std::span<double> CpuCalculationContext::stress_local_radial(std::size_t kappa) noexcept {
    // wave-22/B2a：解耦应力门——该槽随 prepare_pwproj 定尺（S1 v_sr 构建在应力未备时也读它）。
    assert(pwproj_ready_ && "stress_local_radial 须先 prepare_pwproj（应力门已解耦）");
    assert(kappa < stress_local_radial_.size() && "stress_local_radial 的 kappa 越界");
    return std::span<double>(stress_local_radial_[kappa].data(),
                             stress_local_radial_[kappa].size());
}

std::span<double> CpuCalculationContext::stress_core_radial(std::size_t kappa) noexcept {
    assert(stress_ready_ && "stress_core_radial 须先 prepare_stress");
    assert(kappa < stress_core_radial_.size() && "stress_core_radial 的 kappa 越界");
    return std::span<double>(stress_core_radial_[kappa].data(), stress_core_radial_[kappa].size());
}

std::span<double> CpuCalculationContext::stress_positions(std::size_t kappa) noexcept {
    assert(stress_ready_ && "stress_positions 须先 prepare_stress");
    assert(kappa < stress_positions_.size() && "stress_positions 的 kappa 越界");
    return std::span<double>(stress_positions_[kappa].data(), stress_positions_[kappa].size());
}

std::span<double> CpuCalculationContext::stress_valence_charge(std::size_t kappa) noexcept {
    assert(stress_ready_ && "stress_valence_charge 须先 prepare_stress");
    assert(kappa < stress_valence_charge_.size() && "stress_valence_charge 的 kappa 越界");
    return std::span<double>(stress_valence_charge_[kappa].data(),
                             stress_valence_charge_[kappa].size());
}

std::span<double> CpuCalculationContext::stress_weights() noexcept {
    assert(stress_ready_ && "stress_weights 须先 prepare_stress");
    return std::span<double>(stress_weights_.data(), stress_weights_.size());
}

std::span<double> CpuCalculationContext::stress_local_deriv_integrand() noexcept {
    assert(stress_ready_ && "stress_local_deriv_integrand 须先 prepare_stress");
    return std::span<double>(stress_local_deriv_integrand_.data(),
                             stress_local_deriv_integrand_.size());
}

std::span<double> CpuCalculationContext::stress_local_radial_derivative() noexcept {
    assert(stress_ready_ && "stress_local_radial_derivative 须先 prepare_stress");
    return std::span<double>(stress_local_radial_derivative_.data(),
                             stress_local_radial_derivative_.size());
}

std::span<double> CpuCalculationContext::stress_local_derivative() noexcept {
    assert(stress_ready_ && "stress_local_derivative 须先 prepare_stress");
    return std::span<double>(stress_local_derivative_.data(), stress_local_derivative_.size());
}

std::span<double> CpuCalculationContext::stress_core_derivative_integrand() noexcept {
    assert(stress_ready_ && "stress_core_derivative_integrand 须先 prepare_stress");
    return std::span<double>(stress_core_derivative_integrand_.data(),
                             stress_core_derivative_integrand_.size());
}

std::span<double> CpuCalculationContext::stress_core_radial_derivative() noexcept {
    assert(stress_ready_ && "stress_core_radial_derivative 须先 prepare_stress");
    return std::span<double>(stress_core_radial_derivative_.data(),
                             stress_core_radial_derivative_.size());
}

std::span<double> CpuCalculationContext::stress_core_derivative() noexcept {
    assert(stress_ready_ && "stress_core_derivative 须先 prepare_stress");
    return std::span<double>(stress_core_derivative_.data(), stress_core_derivative_.size());
}

std::span<double> CpuCalculationContext::stress_ewald_weights() noexcept {
    assert(stress_ready_ && "stress_ewald_weights 须先 prepare_stress");
    return std::span<double>(stress_ewald_weights_.data(), stress_ewald_weights_.size());
}

std::span<double> CpuCalculationContext::stress_kinetic_weights() noexcept {
    assert(stress_ready_ && "stress_kinetic_weights 须先 prepare_stress");
    return std::span<double>(stress_kinetic_weights_.data(), stress_kinetic_weights_.size());
}

std::span<double> CpuCalculationContext::stress_kb_g_norm() noexcept {
    assert(stress_ready_ && "stress_kb_g_norm 须先 prepare_stress");
    return std::span<double>(stress_kb_g_norm_.data(), stress_kb_g_norm_.size());
}

std::span<double> CpuCalculationContext::stress_kb_unit_vectors() noexcept {
    assert(stress_ready_ && "stress_kb_unit_vectors 须先 prepare_stress");
    return std::span<double>(stress_kb_unit_vectors_.data(), stress_kb_unit_vectors_.size());
}

std::span<double> CpuCalculationContext::stress_kb_integrand() noexcept {
    assert(stress_ready_ && "stress_kb_integrand 须先 prepare_stress");
    return std::span<double>(stress_kb_integrand_.data(), stress_kb_integrand_.size());
}

std::span<double> CpuCalculationContext::stress_kb_radial_fourier() noexcept {
    assert(stress_ready_ && "stress_kb_radial_fourier 须先 prepare_stress");
    return std::span<double>(stress_kb_radial_fourier_.data(), stress_kb_radial_fourier_.size());
}

std::span<double> CpuCalculationContext::stress_kb_radial_derivative() noexcept {
    assert(stress_ready_ && "stress_kb_radial_derivative 须先 prepare_stress");
    return std::span<double>(stress_kb_radial_derivative_.data(),
                             stress_kb_radial_derivative_.size());
}

std::span<double> CpuCalculationContext::stress_kb_harmonic() noexcept {
    assert(stress_ready_ && "stress_kb_harmonic 须先 prepare_stress");
    return std::span<double>(stress_kb_harmonic_.data(), stress_kb_harmonic_.size());
}

std::span<Complex> CpuCalculationContext::stress_kb_atom_phase() noexcept {
    assert(stress_ready_ && "stress_kb_atom_phase 须先 prepare_stress");
    return std::span<Complex>(stress_kb_atom_phase_.data(), stress_kb_atom_phase_.size());
}

std::span<Complex> CpuCalculationContext::stress_kb_projector_derivative() noexcept {
    assert(stress_ready_ && "stress_kb_projector_derivative 须先 prepare_stress");
    return std::span<Complex>(stress_kb_projector_derivative_.data(),
                              stress_kb_projector_derivative_.size());
}

std::span<Complex> CpuCalculationContext::stress_kb_derivative_local() noexcept {
    assert(stress_ready_ && "stress_kb_derivative_local 须先 prepare_stress");
    return std::span<Complex>(stress_kb_derivative_local_.data(),
                              stress_kb_derivative_local_.size());
}

// ---- wave-14/25c-1：pwproj 驻留（纯追加） ---------------------------------------------------

namespace {

// 通道元数据备料期校验：l/ζ 非负 + 同物种内按 (l, ζ) 升序。calc_pwproj 零分配、不重排乱序输入
// （静默重排会让调用方列映射错位），故乱序/不合法在此显式拒绝；通道元数据可能来自 Python，
// 用 std::invalid_argument 而非 assert（绑定层把它翻成 ValueError）。
void require_pwproj_channels(std::span<const int> angular_momenta,
                             std::span<const int> radial_indices, std::size_t kappa) {
    const std::string prefix = "prepare_pwproj: 物种 " + std::to_string(kappa);
    if (angular_momenta.size() != radial_indices.size()) {
        throw std::invalid_argument(prefix + " 的 angular_momenta 与 radial_indices 须同长");
    }
    for (std::size_t channel = 0; channel < angular_momenta.size(); ++channel) {
        if (angular_momenta[channel] < 0 || radial_indices[channel] < 0) {
            throw std::invalid_argument(prefix + " 的 angular_momenta/radial_indices 须非负");
        }
        if (channel == 0U) {
            continue;
        }
        const bool ascending = angular_momenta[channel] > angular_momenta[channel - 1U] ||
                               (angular_momenta[channel] == angular_momenta[channel - 1U] &&
                                radial_indices[channel] >= radial_indices[channel - 1U]);
        if (!ascending) {
            throw std::invalid_argument(prefix + " 的通道须按 (l, ζ) 升序");
        }
    }
}

// wave-23/C2（F3a）：`prepare_pwproj` 布局 key（FNV-1a 64，只喂整数布局维 ⇒ 逐位确定、无分配）。
// 覆盖该备料产物（缓冲尺寸/元数据）的**全部**真实输入：natom（列块长）、逐物种通道元数据
// (l, ζ) 与径向网格点数、setup 期固定的波函数布局（nk_ 与 wave_max()）。内容（径向三表的值）
// 不是本函数的输入——由调用方随后写入；内容键在 `prepare_box_cache` 侧（species_key/s2_key）。
std::uint64_t pwproj_layout_key(std::size_t natom,
                                std::span<const std::span<const int>> angular_momenta_by_species,
                                std::span<const std::span<const int>> radial_indices_by_species,
                                std::span<const std::size_t> radial_sizes, std::size_t nk,
                                std::size_t wave_max) {
    std::uint64_t folded = 14695981039346656037ULL;
    const auto mix = [&folded](std::uint64_t value) {
        folded ^= value;
        folded *= 1099511628211ULL;
    };
    const auto mix_int = [&mix](int value) {
        mix(static_cast<std::uint64_t>(static_cast<std::int64_t>(value)));
    };
    mix(static_cast<std::uint64_t>(natom));
    mix(static_cast<std::uint64_t>(angular_momenta_by_species.size()));
    mix(static_cast<std::uint64_t>(nk));
    mix(static_cast<std::uint64_t>(wave_max));
    for (std::size_t kappa = 0; kappa < angular_momenta_by_species.size(); ++kappa) {
        const std::span<const int> angular = angular_momenta_by_species[kappa];
        const std::span<const int> indices = radial_indices_by_species[kappa];
        mix(static_cast<std::uint64_t>(angular.size()));
        for (const int value : angular) {
            mix_int(value);
        }
        mix(static_cast<std::uint64_t>(indices.size()));
        for (const int value : indices) {
            mix_int(value);
        }
        mix(static_cast<std::uint64_t>(radial_sizes[kappa]));
    }
    return folded;
}

// ADR-0085 D8：晶格矩阵（行 = 晶格矢）3×3 求逆（与 grid_interpolate.cpp invert_cell 同式；
// 仅 setup/S2 构建期调用，非 act 热路径）。
std::array<double, 9> invert_lattice_cell(std::span<const double> cell) {
    if (cell.size() != 9U) {
        throw std::invalid_argument("prepare_box_cache: cell 须为 9 个分量（3×3 行主序）");
    }
    for (const double value : cell) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("prepare_box_cache: cell 含非有限分量");
        }
    }
    const double first_x = cell[0];
    const double first_y = cell[1];
    const double first_z = cell[2];
    const double second_x = cell[3];
    const double second_y = cell[4];
    const double second_z = cell[5];
    const double third_x = cell[6];
    const double third_y = cell[7];
    const double third_z = cell[8];
    const double determinant = first_x * (second_y * third_z - second_z * third_y) -
                               first_y * (second_x * third_z - second_z * third_x) +
                               first_z * (second_x * third_y - second_y * third_x);
    if (!std::isfinite(determinant) || determinant == 0.0) {
        throw std::invalid_argument("prepare_box_cache: cell 奇异（det = 0）或非有限");
    }
    const double scale = 1.0 / determinant;
    return {scale * (second_y * third_z - second_z * third_y),
            scale * (first_z * third_y - first_y * third_z),
            scale * (first_y * second_z - first_z * second_y),
            scale * (second_z * third_x - second_x * third_z),
            scale * (first_x * third_z - first_z * third_x),
            scale * (first_z * second_x - first_x * second_z),
            scale * (second_x * third_y - second_y * third_x),
            scale * (first_y * third_x - first_x * third_y),
            scale * (first_x * second_y - first_y * second_x)};
}

// wave-23/H23（H2）+ ADR-0085 D4：β·Y 球格点表内容键（FNV-1a 64；只喂整数与 f64 位模式 ⇒
// 逐位确定、无分配）。覆盖该表的**全部真实输入**：species_key、spherical_offsets、球点/权
// 内容位模式与**相对固定锚的原子位移** `current_positions − anchor_centers`（原子移动 ⇒ 键变 ⇒
// 球表数值重建；仅几何重锚到新原子位置使相对位移归零 ⇒ 键回原值、表值不变）。C++ 就地算。
std::uint64_t spherical_table_key(std::uint64_t species_key,
                                  std::span<const std::size_t> spherical_offsets,
                                  std::span<const double> spherical_points,
                                  std::span<const double> spherical_weights,
                                  std::span<const double> relative_positions) {
    std::uint64_t folded = 14695981039346656037ULL;
    const auto mix = [&folded](std::uint64_t value) {
        folded ^= value;
        folded *= 1099511628211ULL;
    };
    mix(species_key);
    mix(static_cast<std::uint64_t>(spherical_offsets.size()));
    for (const std::size_t offset : spherical_offsets) {
        mix(static_cast<std::uint64_t>(offset));
    }
    mix(static_cast<std::uint64_t>(spherical_points.size()));
    for (const double value : spherical_points) {
        mix(std::bit_cast<std::uint64_t>(value));
    }
    mix(static_cast<std::uint64_t>(spherical_weights.size()));
    for (const double value : spherical_weights) {
        mix(std::bit_cast<std::uint64_t>(value));
    }
    mix(static_cast<std::uint64_t>(relative_positions.size()));
    for (const double value : relative_positions) {
        mix(std::bit_cast<std::uint64_t>(value));
    }
    return folded;
}

} // namespace

void CpuCalculationContext::prepare_pwproj(
    std::size_t natom, std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::span<const int>> radial_indices_by_species,
    std::span<const std::size_t> radial_sizes) {
    assert(setup_done_ && "prepare_pwproj 须在 setup 之后");
    assert(kb_ready_ && "prepare_pwproj 须在 prepare_kb 之后（g_shifted 的球内行数）");
    assert(forces_ready_ && "prepare_pwproj 须在 prepare_forces 之后（消费 positions 槽）");
    if (natom < 1U) {
        throw std::invalid_argument("prepare_pwproj: natom 至少为 1");
    }
    if (natom != natom_forces_) {
        throw std::invalid_argument(
            "prepare_pwproj: natom 须等于 prepare_forces 的原子数（positions 槽共用）；当前 " +
            std::to_string(natom_forces_) + "，收到 " + std::to_string(natom));
    }
    const std::size_t nspecies = angular_momenta_by_species.size();
    if (nspecies < 1U) {
        throw std::invalid_argument("prepare_pwproj: 至少一物种通道族");
    }
    if (radial_indices_by_species.size() != nspecies) {
        throw std::invalid_argument(
            "prepare_pwproj: radial_indices_by_species 的物种数须等于 angular_momenta_by_species");
    }
    if (radial_sizes.size() != nspecies) {
        throw std::invalid_argument(
            "prepare_pwproj: radial_sizes 的物种数须等于 angular_momenta_by_species");
    }

    // 先整表校验再动驻留缓冲（失败路径保留旧内容，重入语义干净）。
    std::size_t column_total = 0U;
    std::size_t max_columns = 0U;
    std::size_t max_radial = 0U;
    std::vector<std::size_t> columns_by_species(nspecies, 0U);
    std::vector<std::size_t> radial_by_species(nspecies, 0U);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        if (radial_sizes[kappa] < 1U) {
            throw std::invalid_argument("prepare_pwproj: 物种 " + std::to_string(kappa) +
                                        " 的径向网格点数至少为 1");
        }
        const std::span<const int> angular = angular_momenta_by_species[kappa];
        const std::span<const int> indices = radial_indices_by_species[kappa];
        require_pwproj_channels(angular, indices, kappa);
        const std::size_t columns = pwproj_column_count(angular, natom);
        columns_by_species[kappa] = columns;
        radial_by_species[kappa] = radial_sizes[kappa];
        column_total += columns;
        max_columns = std::max(max_columns, columns);
        max_radial = std::max(max_radial, radial_sizes[kappa]);
    }

    const std::size_t ng_w_max = wave_max();
    assert(max_columns == 0U || ng_w_max <= std::numeric_limits<std::size_t>::max() / max_columns);

    // wave-23/C2（F3a）：同键（布局全维相同）⇒ 跳过全部 F 组驻留缓冲的重分配与清零（内容保留，
    // 调用方按原位重写），分配频次不增。下游（S1/S2/耦合/vloc_lr）保守作废：它们的真实输入含
    // 径向三表的内容，而内容由调用方在本次返回后写入、本函数无法判等（内容键在 Python 侧
    // `init_box_cache` 的 species_key/s2_key 重算；整链同值跳过由 `init_pwproj_tables` 的
    // 布局+内容恒等判定承担）。
    const std::uint64_t layout_key = pwproj_layout_key(
        natom, angular_momenta_by_species, radial_indices_by_species, radial_sizes, nk_, ng_w_max);
    if (pwproj_ready_ && pwproj_key_ == layout_key) {
        kb_from_pwproj_ready_ = false; // 列布局虽同，保守并入下游作废（与重建路径同语义）
        invalidate_box_cache_dependents();
        return;
    }

    // 25d-1 G 组：列布局重建 ⇒ 由旧布局推出的 KB 列置换表作废（须重跑 prepare_kb_from_pwproj）。
    kb_from_pwproj_ready_ = false;

    pwproj_radial_.clear();
    pwproj_angular_momenta_.clear();
    pwproj_radial_indices_.clear();
    pwproj_grid_radius_.clear();
    pwproj_grid_weights_.clear();
    pwproj_radial_.reserve(nspecies);
    pwproj_angular_momenta_.reserve(nspecies);
    pwproj_radial_indices_.reserve(nspecies);
    pwproj_grid_radius_.reserve(nspecies);
    pwproj_grid_weights_.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::span<const int> angular = angular_momenta_by_species[kappa];
        const std::span<const int> indices = radial_indices_by_species[kappa];
        const std::size_t channels = angular.size();
        const std::size_t radial = radial_by_species[kappa];
        pwproj_radial_.emplace_back(channels * radial); // 通道串联：每通道一张 r·f(r)
        pwproj_angular_momenta_.emplace_back(angular.begin(), angular.end());
        pwproj_radial_indices_.emplace_back(indices.begin(), indices.end());
        pwproj_grid_radius_.emplace_back(radial);
        pwproj_grid_weights_.emplace_back(radial);
    }
    // wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：V_loc 径向槽（`stress_local_radial`，
    // **既有唯一槽，禁第二张 V_loc r 表**）随 F 组按 pwproj 网格定尺 ⇒ S1 v_sr 构建与应力门
    // 解耦（setup 链在应力未备时也可读/写该槽）。内容仍由 init_stress_staging 一次性 push。
    stress_local_radial_.clear();
    stress_local_radial_.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        stress_local_radial_.emplace_back(radial_by_species[kappa]);
    }
    // pwproj 三表重建 ⇒ S1（β 样条源）与 S2（消费 S1）一并作废（须重 prepare_box_cache）。
    invalidate_box_cache_dependents();
    pwproj_p_.clear();
    pwproj_p_.reserve(nk_);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        pwproj_p_.emplace_back(maps_wave_[ik].ngmax * column_total);
    }
    pwproj_g_norm_ = Buffer<double>(ng_w_max);
    pwproj_unit_vectors_ = Buffer<double>(SPHERE_K_STRIDE * ng_w_max);
    pwproj_integrand_ = Buffer<double>(max_radial);
    pwproj_radial_fourier_ = Buffer<double>(ng_w_max);
    pwproj_harmonic_ = Buffer<double>(ng_w_max);
    pwproj_block_ = Buffer<Complex>(ng_w_max * max_columns);

    pwproj_columns_by_species_ = std::move(columns_by_species);
    pwproj_radial_by_species_ = std::move(radial_by_species);
    pwproj_natom_ = natom;
    pwproj_column_total_ = column_total;
    pwproj_key_ = layout_key;
    pwproj_ready_ = true;
}

// wave-23/C2（F3a 辅助）：pwproj 派生下游的表作废（S1/S2 盒缓存表、耦合派生表、vloc_lr_g）。
// 唯一实现：`prepare_pwproj` 的重建路径 / 同键路径与 `prepare_box_cache` 的独立调用方共用同一口径。
void CpuCalculationContext::invalidate_box_cache_dependents() noexcept {
    std::vector<CubicSpline1D>().swap(box_projector_splines_);
    std::vector<CubicSpline1D>().swap(box_short_splines_);
    std::vector<Buffer<double>>().swap(box_short_nodes_);
    std::vector<Buffer<double>>().swap(box_short_node_values_);
    std::vector<double>().swap(box_rc_);
    box_species_key_ = 0U;
    box_shape_key_ = 0U;
    box_spline_ready_ = false;
    box_table_ready_ = false;
    // wave-23/H23（H2）：pwproj 重建 ⇒ S1（β 样条源）变 ⇒
    // 球格点表独立槽一并作废（语义正确，保留）。
    spherical_table_key_ = 0U;
    spherical_table_ready_ = false;
    box_beta_y_uniform_ = Buffer<double>();
    beta_y_uniform_gradient_ = Buffer<double>();
    box_beta_y_spherical_ = Buffer<double>();
    box_beta_y_gradient_ = Buffer<double>();
    box_short_values_ = Buffer<double>();
    box_short_gradient_ = Buffer<double>();
    box_points_ = Buffer<double>();
    box_anchor_centers_ = Buffer<double>();
    box_upload_weights_ = Buffer<double>();
    box_upload_offsets_ = Buffer<double>();
    spherical_upload_weights_ = Buffer<double>();
    spherical_upload_offsets_ = Buffer<double>();
    std::vector<std::int64_t>().swap(spherical_upload_offsets_long_);
    spherical_stencil_points_ = 0U;
    clear_box_coupling_tables();
    std::vector<std::size_t>().swap(box_spherical_offsets_);
    // wave-22/B2b：S1 径向表重建 ⇒ vloc_lr_g（消费 S1 v_sr 样条）作废。
    std::vector<Buffer<double>>().swap(vloc_sr_nodes_);
    std::vector<Buffer<double>>().swap(vloc_sr_values_);
    vloc_sr_cutoffs_ = Buffer<double>();
    vloc_lr_ready_ = false;
    vloc_lr_key_ = 0U;
}

// wave-23/H23（H2）：β·Y 球格点表的独立构建体（位置无关：只读 β 样条、pwproj 角动量、球格点
// 相对偏移与球格点两表内容；不读 positions / 盒几何 / 盒格点）。返回按物种升序相接的行主序
// 表（球格点未 setup ⇒ 空表）；调用方在全部构建成功后整批换槽（失败路径保留旧表）。
std::vector<double>
CpuCalculationContext::build_spherical_table(
    const std::vector<CubicSpline1D>& projector_splines,
    std::span<const std::uint32_t> box_species,
    std::span<const std::size_t> spherical_offsets,
    std::span<const double> cutoff_by_species, std::span<const double> current_positions,
    std::span<const double> box_anchor_centers) const {
    std::vector<double> values;
    if (spherical_offsets.empty()) {
        return values;
    }
    const std::size_t nspecies = spherical_offsets.size() - 1U;
    if (cutoff_by_species.size() != nspecies) {
        throw std::invalid_argument("prepare_box_cache: cutoff_by_species 长须等于物种数（球表）");
    }
    const std::size_t box_count = box_species.size();
    if (current_positions.size() != 3U * box_count ||
        box_anchor_centers.size() != 3U * box_count) {
        throw std::invalid_argument(
            "prepare_box_cache: 球表需要逐盒 positions 与固定锚中心（长 3·nbox）");
    }
    std::vector<std::span<const int>> angular(nspecies);
    std::vector<std::size_t> rows(nspecies, 0U);
    std::size_t spherical_total = 0U;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        angular[kappa] = pwproj_angular_momenta(kappa);
        rows[kappa] = beta_y_row_count(angular[kappa]);
    }
    for (const std::uint32_t label : box_species) {
        if (label >= nspecies) {
            throw std::invalid_argument("prepare_box_cache: 球表 box_species 标签越界");
        }
        spherical_total += rows[label] *
                           (spherical_offsets[label + 1U] - spherical_offsets[label]);
    }
    if (spherical_total > BOX_CACHE_ENTRY_LIMIT) {
        throw std::invalid_argument("prepare_box_cache: 盒缓存表元素数 " +
                                    std::to_string(spherical_total) + " 超出上界 " +
                                    std::to_string(BOX_CACHE_ENTRY_LIMIT));
    }
    const std::span<const double> spherical_points(box_spherical_points_.data(),
                                                   box_spherical_points_.size());
    values.reserve(spherical_total);
    std::vector<double> relative;
    std::vector<double> radii;
    std::vector<double> unit;
    std::vector<double> block;
    // 按盒堆叠（ADR-0085 D4）：同物种不同盒的固定锚与相对位移不同 ⇒ 逐盒建表。
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::uint32_t kappa = box_species[box];
        const std::size_t first = spherical_offsets[kappa];
        const std::size_t count = spherical_offsets[kappa + 1U] - first;
        if (count == 0U || rows[kappa] == 0U) {
            continue;
        }
        relative.assign(3U * count, 0.0);
        for (std::size_t point = 0; point < count; ++point) {
            for (std::size_t component = 0; component < 3U; ++component) {
                const double shift = current_positions[3U * box + component] -
                                     box_anchor_centers[3U * box + component];
                relative[3U * point + component] =
                    spherical_points[3U * (first + point) + component] - shift;
            }
        }
        radii.assign(count, 0.0);
        unit.assign(3U * count, 0.0);
        calc_displacement_radii_unit(relative, radii, unit);
        block.assign(rows[kappa] * count, 0.0);
        calc_beta_y_table(projector_splines[kappa], angular[kappa], cutoff_by_species[kappa],
                          radii, unit, block);
        values.insert(values.end(), block.begin(), block.end());
    }
    return values;
}

std::vector<double>
CpuCalculationContext::build_spherical_gradient_table(
    const std::vector<CubicSpline1D>& projector_splines,
    std::span<const std::uint32_t> box_species,
    std::span<const std::size_t> spherical_offsets,
    std::span<const double> cutoff_by_species, std::span<const double> current_positions,
    std::span<const double> box_anchor_centers) const {
    std::vector<double> values;
    if (spherical_offsets.empty()) {
        return values;
    }
    const std::size_t nspecies = spherical_offsets.size() - 1U;
    if (cutoff_by_species.size() != nspecies) {
        throw std::invalid_argument("prepare_box_cache: cutoff_by_species 长须等于物种数（球梯度表）");
    }
    const std::size_t box_count = box_species.size();
    if (current_positions.size() != 3U * box_count ||
        box_anchor_centers.size() != 3U * box_count) {
        throw std::invalid_argument(
            "prepare_box_cache: 球梯度表需要逐盒 positions 与固定锚中心（长 3·nbox）");
    }
    std::vector<std::span<const int>> angular(nspecies);
    std::vector<std::size_t> rows(nspecies, 0U);
    std::size_t spherical_total = 0U;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        angular[kappa] = pwproj_angular_momenta(kappa);
        rows[kappa] = beta_y_row_count(angular[kappa]);
    }
    for (const std::uint32_t label : box_species) {
        if (label >= nspecies) {
            throw std::invalid_argument("prepare_box_cache: 球梯度表 box_species 标签越界");
        }
        spherical_total += 3U * rows[label] *
                           (spherical_offsets[label + 1U] - spherical_offsets[label]);
    }
    if (spherical_total > BOX_CACHE_ENTRY_LIMIT) {
        throw std::invalid_argument("prepare_box_cache: β·Y 梯度表元素数 " +
                                    std::to_string(spherical_total) + " 超出上界 " +
                                    std::to_string(BOX_CACHE_ENTRY_LIMIT));
    }
    const std::span<const double> spherical_points(box_spherical_points_.data(),
                                                   box_spherical_points_.size());
    values.reserve(spherical_total);
    std::vector<double> relative;
    std::vector<double> radii;
    std::vector<double> unit;
    std::vector<double> block;
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::uint32_t kappa = box_species[box];
        const std::size_t first = spherical_offsets[kappa];
        const std::size_t count = spherical_offsets[kappa + 1U] - first;
        if (count == 0U || rows[kappa] == 0U) {
            continue;
        }
        relative.assign(3U * count, 0.0);
        for (std::size_t point = 0; point < count; ++point) {
            for (std::size_t component = 0; component < 3U; ++component) {
                const double shift = current_positions[3U * box + component] -
                                     box_anchor_centers[3U * box + component];
                relative[3U * point + component] =
                    spherical_points[3U * (first + point) + component] - shift;
            }
        }
        radii.assign(count, 0.0);
        unit.assign(3U * count, 0.0);
        calc_displacement_radii_unit(relative, radii, unit);
        block.assign(3U * rows[kappa] * count, 0.0);
        calc_beta_y_gradient(projector_splines[kappa], angular[kappa], cutoff_by_species[kappa],
                             radii, unit, block);
        values.insert(values.end(), block.begin(), block.end());
    }
    return values;
}

bool CpuCalculationContext::pwproj_ready() const noexcept {
    return pwproj_ready_;
}

std::size_t CpuCalculationContext::pwproj_natom() const noexcept {
    return pwproj_natom_;
}

std::size_t CpuCalculationContext::pwproj_nspecies() const noexcept {
    return pwproj_columns_by_species_.size();
}

std::size_t CpuCalculationContext::pwproj_channel_count(std::size_t kappa) const noexcept {
    assert(kappa < pwproj_angular_momenta_.size() && "pwproj_channel_count 的 kappa 越界");
    return kappa < pwproj_angular_momenta_.size() ? pwproj_angular_momenta_[kappa].size() : 0U;
}

std::size_t CpuCalculationContext::pwproj_radial_size(std::size_t kappa) const noexcept {
    assert(kappa < pwproj_radial_by_species_.size() && "pwproj_radial_size 的 kappa 越界");
    return kappa < pwproj_radial_by_species_.size() ? pwproj_radial_by_species_[kappa] : 0U;
}

std::size_t CpuCalculationContext::pwproj_columns(std::size_t kappa) const noexcept {
    assert(kappa < pwproj_columns_by_species_.size() && "pwproj_columns 的 kappa 越界");
    return kappa < pwproj_columns_by_species_.size() ? pwproj_columns_by_species_[kappa] : 0U;
}

std::size_t CpuCalculationContext::pwproj_column_total() const noexcept {
    return pwproj_column_total_;
}

std::span<double> CpuCalculationContext::pwproj_radial(std::size_t kappa) noexcept {
    assert(pwproj_ready_ && kappa < pwproj_radial_.size() && "pwproj_radial 须先 prepare_pwproj");
    return std::span<double>(pwproj_radial_[kappa].data(), pwproj_radial_[kappa].size());
}

std::span<const int>
CpuCalculationContext::pwproj_angular_momenta(std::size_t kappa) const noexcept {
    assert(pwproj_ready_ && kappa < pwproj_angular_momenta_.size() &&
           "pwproj_angular_momenta 须先 prepare_pwproj");
    const std::vector<int>& values = pwproj_angular_momenta_[kappa];
    return std::span<const int>(values.data(), values.size());
}

std::span<const int>
CpuCalculationContext::pwproj_radial_indices(std::size_t kappa) const noexcept {
    assert(pwproj_ready_ && kappa < pwproj_radial_indices_.size() &&
           "pwproj_radial_indices 须先 prepare_pwproj");
    const std::vector<int>& values = pwproj_radial_indices_[kappa];
    return std::span<const int>(values.data(), values.size());
}

std::span<double> CpuCalculationContext::pwproj_grid_radius(std::size_t kappa) noexcept {
    assert(pwproj_ready_ && kappa < pwproj_grid_radius_.size() &&
           "pwproj_grid_radius 须先 prepare_pwproj");
    return std::span<double>(pwproj_grid_radius_[kappa].data(), pwproj_grid_radius_[kappa].size());
}

std::span<double> CpuCalculationContext::pwproj_grid_weights(std::size_t kappa) noexcept {
    assert(pwproj_ready_ && kappa < pwproj_grid_weights_.size() &&
           "pwproj_grid_weights 须先 prepare_pwproj");
    return std::span<double>(pwproj_grid_weights_[kappa].data(),
                             pwproj_grid_weights_[kappa].size());
}

std::span<Complex> CpuCalculationContext::pwproj_p(std::size_t ik) noexcept {
    assert(pwproj_ready_ && ik < pwproj_p_.size() && "pwproj_p 须先 prepare_pwproj 且 ik 在范围内");
    return std::span<Complex>(pwproj_p_[ik].data(), pwproj_p_[ik].size());
}

std::span<const Complex> CpuCalculationContext::pwproj_p(std::size_t ik) const noexcept {
    assert(pwproj_ready_ && ik < pwproj_p_.size() && "pwproj_p 须先 prepare_pwproj 且 ik 在范围内");
    return std::span<const Complex>(pwproj_p_[ik].data(), pwproj_p_[ik].size());
}

std::span<double> CpuCalculationContext::pwproj_g_norm() noexcept {
    assert(pwproj_ready_ && "pwproj_g_norm 须先 prepare_pwproj");
    return std::span<double>(pwproj_g_norm_.data(), pwproj_g_norm_.size());
}

std::span<double> CpuCalculationContext::pwproj_unit_vectors() noexcept {
    assert(pwproj_ready_ && "pwproj_unit_vectors 须先 prepare_pwproj");
    return std::span<double>(pwproj_unit_vectors_.data(), pwproj_unit_vectors_.size());
}

std::span<double> CpuCalculationContext::pwproj_integrand() noexcept {
    assert(pwproj_ready_ && "pwproj_integrand 须先 prepare_pwproj");
    return std::span<double>(pwproj_integrand_.data(), pwproj_integrand_.size());
}

std::span<double> CpuCalculationContext::pwproj_radial_fourier() noexcept {
    assert(pwproj_ready_ && "pwproj_radial_fourier 须先 prepare_pwproj");
    return std::span<double>(pwproj_radial_fourier_.data(), pwproj_radial_fourier_.size());
}

std::span<double> CpuCalculationContext::pwproj_harmonic() noexcept {
    assert(pwproj_ready_ && "pwproj_harmonic 须先 prepare_pwproj");
    return std::span<double>(pwproj_harmonic_.data(), pwproj_harmonic_.size());
}

std::span<Complex> CpuCalculationContext::pwproj_block() noexcept {
    assert(pwproj_ready_ && "pwproj_block 须先 prepare_pwproj");
    return std::span<Complex>(pwproj_block_.data(), pwproj_block_.size());
}

// ---- wave-14/25d-1 + 25f-2：KB 序 P 就地算的列序置换备料（消费 mapping 供表，无建表 walk） ----

void CpuCalculationContext::prepare_kb_from_pwproj(std::span<const std::size_t> columns) {
    assert(setup_done_ && "prepare_kb_from_pwproj 须在 setup 之后");
    assert(kb_ready_ && "prepare_kb_from_pwproj 须在 prepare_kb 之后（kb_rank 的权威来源）");
    assert(pwproj_ready_ && "prepare_kb_from_pwproj 须在 prepare_pwproj 之后（列总长来源）");
    if (columns.size() != kb_rank_) {
        throw std::invalid_argument("prepare_kb_from_pwproj: 置换表长度 " +
                                    std::to_string(columns.size()) + " != prepare_kb 的 kb_rank " +
                                    std::to_string(kb_rank_) +
                                    "（列序置换须由 mapping.pwproj_column_indices() 提供）");
    }
    // 先整表校验（长度/值域/单射）再动驻留状态（失败路径保留旧表，重入语义干净）。
    std::vector<std::uint8_t> taken(pwproj_column_total_, 0U);
    for (std::size_t kb_column = 0; kb_column < columns.size(); ++kb_column) {
        const std::size_t source = columns[kb_column];
        if (source >= pwproj_column_total_) {
            throw std::invalid_argument("prepare_kb_from_pwproj: 置换表第 " +
                                        std::to_string(kb_column) + " 项 " +
                                        std::to_string(source) + " 越界：值域 [0, " +
                                        std::to_string(pwproj_column_total_) + ")");
        }
        if (taken[source] != 0U) {
            throw std::invalid_argument("prepare_kb_from_pwproj: 置换表非单射（pwproj 列 " +
                                        std::to_string(source) + " 被重复引用）");
        }
        taken[source] = 1U;
    }
    kb_from_pwproj_columns_.assign(columns.begin(), columns.end());
    kb_from_pwproj_ready_ = true;
}

bool CpuCalculationContext::kb_from_pwproj_ready() const noexcept {
    return kb_from_pwproj_ready_;
}

std::span<const std::size_t> CpuCalculationContext::kb_from_pwproj_columns() const noexcept {
    assert(kb_from_pwproj_ready_ && "kb_from_pwproj_columns 须先 prepare_kb_from_pwproj");
    return std::span<const std::size_t>(kb_from_pwproj_columns_.data(),
                                        kb_from_pwproj_columns_.size());
}

// ---- wave-18/B1：mask 径向表驻留（逐物种槽位；纯定尺，内容由数据平面 push） ----

void CpuCalculationContext::prepare_mask_radial(std::size_t nspecies,
                                                std::span<const std::size_t> mask_sizes) {
    assert(setup_done_ && "prepare_mask_radial 须在 setup 之后");
    if (nspecies < 1U) {
        throw std::invalid_argument("prepare_mask_radial: 至少一个物种槽位");
    }
    if (mask_sizes.size() != nspecies) {
        throw std::invalid_argument(
            "prepare_mask_radial: mask_sizes 长度须等于 nspecies（逐物种槽位逐物种定尺）");
    }
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        if (mask_sizes[kappa] < 1U) {
            throw std::invalid_argument("prepare_mask_radial: 物种 " + std::to_string(kappa) +
                                        " 的 mask 径向表长度至少为 1");
        }
        if (mask_sizes[kappa] > MASK_RADIAL_LIMIT) {
            throw std::invalid_argument("prepare_mask_radial: 物种 " + std::to_string(kappa) +
                                        " 的 mask 径向表长度超出上界 " +
                                        std::to_string(MASK_RADIAL_LIMIT));
        }
    }
    std::vector<Buffer<double>> slots;
    slots.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        slots.emplace_back(mask_sizes[kappa]);
    }
    // 整表校验通过后再换槽位（失败路径保留旧内容，重入语义干净）。
    mask_radial_ = std::move(slots);
    mask_radial_ready_ = true;
}

bool CpuCalculationContext::mask_radial_ready() const noexcept {
    return mask_radial_ready_;
}

std::size_t CpuCalculationContext::mask_radial_nspecies() const noexcept {
    return mask_radial_.size();
}

std::span<double> CpuCalculationContext::mask_radial(std::size_t kappa) noexcept {
    assert(mask_radial_ready_ && "mask_radial 须先 prepare_mask_radial");
    assert(kappa < mask_radial_.size() && "mask_radial 物种序号越界");
    Buffer<double>& slot = mask_radial_[kappa];
    return std::span<double>(slot.data(), slot.size());
}

std::span<const double> CpuCalculationContext::mask_radial(std::size_t kappa) const noexcept {
    assert(mask_radial_ready_ && "mask_radial 须先 prepare_mask_radial");
    assert(kappa < mask_radial_.size() && "mask_radial 物种序号越界");
    const Buffer<double>& slot = mask_radial_[kappa];
    return std::span<const double>(slot.data(), slot.size());
}

// ---- wave-21/E3：小盒几何驻留槽（单一 owner；Buffer 槽定尺，内容由调用方/数据平面写入）----
// wave-22/B1（ADR-0064 D2）：同一备料同时为盒自有格点五张场定尺（box_grid_offsets = prod(n_a)
// 前缀和；origin/spacing/shape 各 nbox*3；weights/mask 各 Σnb）。
// wave-22/B5-del（ADR-0064 D6.5）：旧全局子集几何四张 + 旧盒格点前缀和 + nimage 入参退役。

void CpuCalculationContext::prepare_boxes(std::span<const std::size_t> box_grid_offsets) {
    assert(setup_done_ && "prepare_boxes 须在 setup 之后");
    if (box_grid_offsets.size() < 2U) {
        throw std::invalid_argument("prepare_boxes: box_grid_offsets 至少 2 项（nbox >= 1）");
    }
    if (box_grid_offsets[0] != 0U) {
        throw std::invalid_argument("prepare_boxes: box_grid_offsets[0] 须为 0");
    }
    for (std::size_t box = 1U; box < box_grid_offsets.size(); ++box) {
        if (box_grid_offsets[box] < box_grid_offsets[box - 1U]) {
            throw std::invalid_argument("prepare_boxes: box_grid_offsets 须非递减（前缀和）");
        }
    }
    const std::size_t box_count = box_grid_offsets.size() - 1U;
    const std::size_t grid_points = box_grid_offsets.back();
    if (grid_points > BOX_GEOMETRY_LIMIT || box_count > BOX_GEOMETRY_LIMIT / 3U) {
        throw std::invalid_argument("prepare_boxes: 盒自有格点总数 " +
                                    std::to_string(grid_points) + " 或盒数 " +
                                    std::to_string(box_count) + " 超出上界 " +
                                    std::to_string(BOX_GEOMETRY_LIMIT));
    }
    // 整表校验通过后再换槽位（失败路径保留旧内容，重入语义干净）。
    std::vector<std::size_t> grid_offsets(box_grid_offsets.begin(), box_grid_offsets.end());
    // wave-22/B1：盒自有格点五张场（origin/spacing/shape 各 nbox*3；weights/mask 各 Σnb）。
    Buffer<double> local_origin(box_count * 3);
    Buffer<double> local_spacing(box_count * 3);
    Buffer<double> local_shape(box_count * 3);
    Buffer<double> local_weights(grid_points);
    Buffer<double> local_mask(grid_points);
    box_grid_offsets_ = std::move(grid_offsets);
    box_grid_origin_ = std::move(local_origin);
    box_grid_spacing_ = std::move(local_spacing);
    box_grid_shape_ = std::move(local_shape);
    box_grid_weights_ = std::move(local_weights);
    box_grid_mask_ = std::move(local_mask);
    boxes_ready_ = true;
    // wave-22/B6a-1a：盒几何重建 ⇒ 盒→rank 划分计划作废（须重 prepare_box_rank_plan；计数器保留）。
    box_rank_ranges_ = Buffer<double>();
    box_rank_route_ = Buffer<double>();
    box_rank_nrank_ = 0U;
    box_rank_positions_key_ = 0U;
    box_rank_declaration_key_ = 0U;
    box_rank_ready_ = false;
    // wave-22/B2a：盒几何重建 ⇒ S2 几何派生表作废（须重 prepare_box_cache）；**S1 物种径向
    // 样条不动**（positions 移动不失效 S1，ADR-0056 §11 第 3 条）。
    // wave-23/H23（H2）：β·Y 球格点表（`box_beta_y_spherical_`）与球格点逐物种偏移表**位置无关**
    // ⇒ 不再连坐清空（其独立键在 `prepare_box_cache` 内按 species_key ∪ 球内容裁决，缓存在这里
    // 保留跨离子步）；位置依赖的球格点 stencil（`spherical_upload_*`，读 positions）照旧作废。
    box_shape_key_ = 0U;
    box_table_ready_ = false;
    box_beta_y_uniform_ = Buffer<double>();
    beta_y_uniform_gradient_ = Buffer<double>();
    box_short_values_ = Buffer<double>();
    box_short_gradient_ = Buffer<double>();
    box_points_ = Buffer<double>();
    box_anchor_centers_ = Buffer<double>();
    box_upload_weights_ = Buffer<double>();
    box_upload_offsets_ = Buffer<double>();
    spherical_upload_weights_ = Buffer<double>();
    spherical_upload_offsets_ = Buffer<double>();
    std::vector<std::int64_t>().swap(spherical_upload_offsets_long_);
    spherical_stencil_points_ = 0U;
    clear_box_coupling_tables();
    // wave-22/B2b：盒几何重建 ⇒ S1/S2 作废（见上）兼 vloc_lr_g（消费 S1）作废。
    vloc_lr_ready_ = false;
    vloc_lr_key_ = 0U;
    // wave-23/C2（F3c）：盒局域 FFT / NUFFT 句柄**不再**在此无条件作废——它们的真实输入分别是
    // 盒格点尺寸（BoxFft plan）与（origin‖spacing‖shape‖offsets + kernel_width）（BoxSpectral）。
    // 本函数看不到新几何值（origin/spacing/shape 由调用方随后写入五张表），故不在此裁决失效：
    // 就绪位按驻留几何签名自校验（见 box_fft_ready / box_spectral_ready），消费侧显式拒绝
    // 过期句柄；重建由 prepare_box_fft / prepare_box_spectral 的键比对触发（同键跳过）。
}

bool CpuCalculationContext::boxes_ready() const noexcept {
    return boxes_ready_;
}

std::size_t CpuCalculationContext::boxes_count() const noexcept {
    return box_grid_offsets_.empty() ? 0U : box_grid_offsets_.size() - 1U;
}

std::span<const std::size_t> CpuCalculationContext::box_grid_offsets() const noexcept {
    assert(boxes_ready_ && "box_grid_offsets 须先 prepare_boxes");
    return std::span<const std::size_t>(box_grid_offsets_.data(), box_grid_offsets_.size());
}

std::span<double> CpuCalculationContext::box_grid_origin() noexcept {
    assert(boxes_ready_ && "box_grid_origin 须先 prepare_boxes");
    return std::span<double>(box_grid_origin_.data(), box_grid_origin_.size());
}

std::span<double> CpuCalculationContext::box_grid_spacing() noexcept {
    assert(boxes_ready_ && "box_grid_spacing 须先 prepare_boxes");
    return std::span<double>(box_grid_spacing_.data(), box_grid_spacing_.size());
}

std::span<double> CpuCalculationContext::box_grid_shape() noexcept {
    assert(boxes_ready_ && "box_grid_shape 须先 prepare_boxes");
    return std::span<double>(box_grid_shape_.data(), box_grid_shape_.size());
}

std::span<double> CpuCalculationContext::box_grid_weights() noexcept {
    assert(boxes_ready_ && "box_grid_weights 须先 prepare_boxes");
    return std::span<double>(box_grid_weights_.data(), box_grid_weights_.size());
}

std::span<double> CpuCalculationContext::box_grid_mask() noexcept {
    assert(boxes_ready_ && "box_grid_mask 须先 prepare_boxes");
    return std::span<double>(box_grid_mask_.data(), box_grid_mask_.size());
}

// ---- wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划驻留槽（纯消费，禁第二套推导）----
// Python 构建 owned_range 划分 + 盒→rank 路由表并 setup 一次下推；本函数只校验/驻留/计次。

std::uint64_t CpuCalculationContext::prepare_box_rank_plan(
    std::size_t nrank, std::span<const std::size_t> owned_ranges,
    std::span<const std::size_t> route, std::uint64_t positions_key,
    std::uint64_t declaration_key) {
    assert(setup_done_ && "prepare_box_rank_plan 须在 setup 之后");
    if (!boxes_ready_) {
        throw std::invalid_argument("prepare_box_rank_plan 须先 prepare_boxes");
    }
    if (nrank < 1U) {
        throw std::invalid_argument("prepare_box_rank_plan: nrank 至少为 1");
    }
    if (owned_ranges.size() != nrank * 2U) {
        throw std::invalid_argument("prepare_box_rank_plan: owned_ranges 长须为 2·nrank（每 rank [begin,stop)）");
    }
    const std::size_t box_count = boxes_count();
    if (route.size() != box_count) {
        throw std::invalid_argument("prepare_box_rank_plan: route 长须等于盒数 " +
                                    std::to_string(box_count));
    }
    // 划分无重叠无遗漏：区间首尾相接覆盖 [0, box_count)。
    std::size_t expected_begin = 0U;
    for (std::size_t rank = 0U; rank < nrank; ++rank) {
        const std::size_t begin = owned_ranges[2U * rank];
        const std::size_t stop = owned_ranges[2U * rank + 1U];
        if (begin > stop || stop > box_count) {
            throw std::invalid_argument("prepare_box_rank_plan: rank " + std::to_string(rank) +
                                        " 的 owned 区间非法（须 0 ≤ begin ≤ stop ≤ box_count）");
        }
        if (begin != expected_begin) {
            throw std::invalid_argument("prepare_box_rank_plan: owned 区间不连续（重叠或遗漏）");
        }
        expected_begin = stop;
    }
    if (expected_begin != box_count) {
        throw std::invalid_argument("prepare_box_rank_plan: owned 区间未覆盖全部盒（遗漏）");
    }
    // 路由表与划分一致：每盒 owner rank 的区间须包含该盒。
    for (std::size_t box = 0U; box < box_count; ++box) {
        const std::size_t rank = route[box];
        if (rank >= nrank) {
            throw std::invalid_argument("prepare_box_rank_plan: route 含越界 rank");
        }
        const std::size_t begin = owned_ranges[2U * rank];
        const std::size_t stop = owned_ranges[2U * rank + 1U];
        if (box < begin || box >= stop) {
            throw std::invalid_argument("prepare_box_rank_plan: route 与 owned 区间不一致（盒 " +
                                        std::to_string(box) + "）");
        }
    }
    const std::size_t range_values = owned_ranges.size();
    const bool same_value =
        box_rank_ready_ && box_rank_nrank_ == nrank &&
        box_rank_positions_key_ == positions_key && box_rank_declaration_key_ == declaration_key &&
        box_rank_ranges_.size() == range_values && box_rank_route_.size() == box_count &&
        [&]() {
            for (std::size_t index = 0U; index < range_values; ++index) {
                if (static_cast<std::size_t>(box_rank_ranges_.data()[index]) != owned_ranges[index]) {
                    return false;
                }
            }
            for (std::size_t index = 0U; index < box_count; ++index) {
                if (static_cast<std::size_t>(box_rank_route_.data()[index]) != route[index]) {
                    return false;
                }
            }
            return true;
        }();
    if (same_value) {
        return box_rank_build_count_;
    }
    // 全部校验通过后再换槽位（失败路径保留旧内容，重入语义干净）。
    Buffer<double> local_ranges(range_values);
    for (std::size_t index = 0U; index < range_values; ++index) {
        local_ranges.data()[index] = static_cast<double>(owned_ranges[index]);
    }
    Buffer<double> local_route(box_count);
    for (std::size_t index = 0U; index < box_count; ++index) {
        local_route.data()[index] = static_cast<double>(route[index]);
    }
    box_rank_ranges_ = std::move(local_ranges);
    box_rank_route_ = std::move(local_route);
    box_rank_nrank_ = nrank;
    box_rank_positions_key_ = positions_key;
    box_rank_declaration_key_ = declaration_key;
    box_rank_ready_ = true;
    ++box_rank_build_count_;
    return box_rank_build_count_;
}

bool CpuCalculationContext::box_rank_ready() const noexcept {
    return box_rank_ready_;
}

std::uint64_t CpuCalculationContext::box_rank_build_count() const noexcept {
    return box_rank_build_count_;
}

std::size_t CpuCalculationContext::box_rank_count() const noexcept {
    return box_rank_nrank_;
}

std::span<double> CpuCalculationContext::box_rank_ranges() noexcept {
    assert(box_rank_ready_ && "box_rank_ranges 须先 prepare_box_rank_plan");
    return std::span<double>(box_rank_ranges_.data(), box_rank_ranges_.size());
}

std::span<const double> CpuCalculationContext::box_rank_ranges() const noexcept {
    assert(box_rank_ready_ && "box_rank_ranges 须先 prepare_box_rank_plan");
    return std::span<const double>(box_rank_ranges_.data(), box_rank_ranges_.size());
}

std::span<double> CpuCalculationContext::box_rank_route() noexcept {
    assert(box_rank_ready_ && "box_rank_route 须先 prepare_box_rank_plan");
    return std::span<double>(box_rank_route_.data(), box_rank_route_.size());
}

std::span<const double> CpuCalculationContext::box_rank_route() const noexcept {
    assert(box_rank_ready_ && "box_rank_route 须先 prepare_box_rank_plan");
    return std::span<const double>(box_rank_route_.data(), box_rank_route_.size());
}

std::pair<std::size_t, std::size_t>
CpuCalculationContext::owned_box_range(std::size_t rank) const {
    assert(box_rank_ready_ && "owned_box_range 须先 prepare_box_rank_plan");
    if (rank >= box_rank_nrank_) {
        throw std::invalid_argument("owned_box_range: rank 越界（nrank = " +
                                    std::to_string(box_rank_nrank_) + "）");
    }
    return {static_cast<std::size_t>(box_rank_ranges_.data()[2U * rank]),
            static_cast<std::size_t>(box_rank_ranges_.data()[2U * rank + 1U])};
}

std::size_t CpuCalculationContext::box_owner_rank(std::size_t box) const {
    assert(box_rank_ready_ && "box_owner_rank 须先 prepare_box_rank_plan");
    if (box >= box_rank_route_.size()) {
        throw std::invalid_argument("box_owner_rank: box 越界（nbox = " +
                                    std::to_string(box_rank_route_.size()) + "）");
    }
    return static_cast<std::size_t>(box_rank_route_.data()[box]);
}

// ---- wave-22/B2a（ADR-0056 §11 生命周期融合；ADR-0064 D6.5）：S1/S2 盒缓存表驻留槽 ----
// 纯构建（无 host 往返）：S1 物种径向样条（β 族 + v_sr = V_loc·m，C++ `build_*_radial_spline`）
// + S2 几何派生表（kb β·Y uniform/spherical、v_sr 盒表、上盒 stencil）。形状/失效契约见头文件。

std::pair<std::uint64_t, std::uint64_t> CpuCalculationContext::prepare_box_cache(
    std::span<const double> cutoff_by_species, std::span<const std::uint32_t> box_species,
    std::span<const std::size_t> spherical_offsets,
    std::span<const std::span<const double>> mask_nodes,
    std::span<const std::span<const double>> mask_values, std::uint64_t species_key,
    std::uint64_t box_key, double mask_parameter,
    std::span<const double> beta_support_radii, std::span<const double> box_points,
    std::uint64_t box_refine, std::span<const double> box_anchor_centers) {
    assert(setup_done_ && "prepare_box_cache 须在 setup 之后");
    assert(forces_ready_ && "prepare_box_cache 须在 prepare_forces 之后（positions 槽）");
    assert(pwproj_ready_ && "prepare_box_cache 须在 prepare_pwproj 之后");
    assert(boxes_ready_ && "prepare_box_cache 须在 prepare_boxes 之后");
    const std::size_t nspecies = pwproj_nspecies();
    if (nspecies < 1U || nspecies != nspecies_forces_) {
        throw std::invalid_argument(
            "prepare_box_cache: 物种数须与 prepare_forces/prepare_pwproj 一致（pwproj " +
            std::to_string(nspecies) + " vs forces " + std::to_string(nspecies_forces_) + "）");
    }
    if (cutoff_by_species.size() != nspecies) {
        throw std::invalid_argument("prepare_box_cache: cutoff_by_species 长(" +
                                    std::to_string(cutoff_by_species.size()) + ")须等于物种数(" +
                                    std::to_string(nspecies) + ")");
    }
    for (const double radius : cutoff_by_species) {
        if (!std::isfinite(radius) || radius <= 0.0) {
            throw std::invalid_argument("prepare_box_cache: cutoff_by_species 须为有限正数（Bohr）");
        }
    }
    if (!std::isfinite(mask_parameter) || mask_parameter <= 0.0) {
        throw std::invalid_argument(
            "prepare_box_cache: mask 参数 η 须为有限正数（无量纲）");
    }
    const std::size_t box_count = boxes_count();
    if (box_count < 1U) {
        throw std::invalid_argument("prepare_box_cache: 至少 1 个盒");
    }
    if (box_count != natom_forces_) {
        throw std::invalid_argument("prepare_box_cache: 盒数(" + std::to_string(box_count) +
                                    ")须等于原子数(" + std::to_string(natom_forces_) +
                                    ")（每原子一盒契约）");
    }
    if (box_species.size() != box_count) {
        throw std::invalid_argument("prepare_box_cache: box_species 长(" +
                                    std::to_string(box_species.size()) + ")须等于盒数(" +
                                    std::to_string(box_count) + ")");
    }
    for (const std::uint32_t label : box_species) {
        if (label >= nspecies) {
            throw std::invalid_argument("prepare_box_cache: box_species 标签越界（收到 " +
                                        std::to_string(label) + "，物种数 " +
                                        std::to_string(nspecies) + "）");
        }
    }
    // 逐通道支撑半径表：长 = Σ_κ pwproj 通道数（物种升序、物种内通道序，同 β·Y 通道序）。
    std::vector<std::size_t> channel_offsets;
    channel_offsets.assign(nspecies + 1U, 0U);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        channel_offsets[kappa + 1U] =
            channel_offsets[kappa] + pwproj_channel_count(kappa);
    }
    if (beta_support_radii.size() != channel_offsets[nspecies]) {
        throw std::invalid_argument(
            "prepare_box_cache: beta_support_radii 长(" +
            std::to_string(beta_support_radii.size()) + ")须等于逐物种通道总数(" +
            std::to_string(channel_offsets[nspecies]) + ")");
    }
    for (std::size_t channel = 0; channel < beta_support_radii.size(); ++channel) {
        const double support = beta_support_radii[channel];
        if (!std::isfinite(support) || !(support > 0.0)) {
            throw std::invalid_argument(
                "prepare_box_cache: beta_support_radii[" + std::to_string(channel) +
                "] 须为有限正数（Bohr；UPF PP_BETA cutoff_radius）");
        }
    }
    if (mask_nodes.size() != nspecies || mask_values.size() != nspecies) {
        throw std::invalid_argument("prepare_box_cache: mask_nodes/mask_values 须每物种一项（物种数 " +
                                    std::to_string(nspecies) + "）");
    }
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        if (mask_nodes[kappa].size() != mask_values[kappa].size()) {
            throw std::invalid_argument("prepare_box_cache: 物种 " + std::to_string(kappa) +
                                        " 的 mask 节点表与值表长度不符");
        }
    }
    const bool with_spherical = !spherical_offsets.empty();
    if (with_spherical) {
        if (!box_spherical_ready_) {
            throw std::invalid_argument(
                "prepare_box_cache: 给了球格点偏移但球格点槽未备料（须先 prepare_box_spherical）");
        }
        if (spherical_offsets.size() != nspecies + 1U) {
            throw std::invalid_argument("prepare_box_cache: spherical_offsets 长须为物种数 + 1");
        }
        if (spherical_offsets[0] != 0U) {
            throw std::invalid_argument("prepare_box_cache: spherical_offsets[0] 须为 0");
        }
        for (std::size_t kappa = 1U; kappa < spherical_offsets.size(); ++kappa) {
            if (spherical_offsets[kappa] < spherical_offsets[kappa - 1U]) {
                throw std::invalid_argument("prepare_box_cache: spherical_offsets 须非递减");
            }
        }
        if (3U * spherical_offsets.back() != box_spherical_points_.size() ||
            spherical_offsets.back() != box_spherical_weights_.size()) {
            throw std::invalid_argument(
                "prepare_box_cache: spherical_offsets 末项须等于球格点点数（与球格点两表同尺）");
        }
    }
    // 盒自有格点几何一致性（形状 = f64 精确整数语义；prod(shape) = box_grid_offsets 差分）。
    const std::span<const std::size_t> grid_offsets = box_grid_offsets();
    const std::size_t total_points = grid_offsets.empty() ? 0U : grid_offsets.back();
    if (box_points.size() != 3U * total_points) {
        throw std::invalid_argument("prepare_box_cache: box_points 长(" +
                                    std::to_string(box_points.size()) + ")须等于 3·总点数(" +
                                    std::to_string(3U * total_points) + ")");
    }
    if (box_anchor_centers.size() != 3U * box_count) {
        throw std::invalid_argument("prepare_box_cache: box_anchor_centers 长(" +
                                    std::to_string(box_anchor_centers.size()) +
                                    ")须等于 3·盒数(" + std::to_string(3U * box_count) + ")");
    }
    if (box_refine < 1U || box_refine > static_cast<std::uint64_t>(BOX_CACHE_ENTRY_LIMIT)) {
        throw std::invalid_argument("prepare_box_cache: 显式 box_refine 公度加密倍数 s 越界（须 ≥ 1）");
    }
    for (const double value : box_points) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("prepare_box_cache: box_points 含非有限分量");
        }
    }
    // 球表相对固定锚的位移（current_positions − box_anchor_centers；等长 3·nbox）。
    std::vector<double> relative_positions(3U * box_count, 0.0);
    {
        const std::span<double> live_span = positions();
        if (live_span.size() != 3U * box_count) {
            throw std::invalid_argument(
                "prepare_box_cache: positions 长须等于 3·盒数（每原子一盒契约）");
        }
        for (std::size_t index = 0; index < 3U * box_count; ++index) {
            relative_positions[index] = live_span[index] - box_anchor_centers[index];
        }
    }
    // wave-23/H23（H2）+ ADR-0085 D4：β·Y 球格点表内容键（species_key ∪ 球格点偏移 ∪ 球两表
    // 内容 ∪ 相对固定锚的原子位移；原子移动 ⇒ 键变 ⇒ 球表数值更新）。
    const std::uint64_t spherical_key = spherical_table_key(
        species_key, spherical_offsets,
        std::span<const double>(box_spherical_points_.data(), box_spherical_points_.size()),
        std::span<const double>(box_spherical_weights_.data(), box_spherical_weights_.size()),
        relative_positions);
    std::vector<std::array<std::size_t, 3>> box_shapes(box_count);
    for (std::size_t box = 0; box < box_count; ++box) {
        std::size_t counts[3] = {1U, 1U, 1U};
        for (std::size_t component = 0; component < 3U; ++component) {
            const double stored = box_grid_shape_.data()[3U * box + component];
            const double rounded = std::round(stored);
            if (!(std::fabs(stored - rounded) <= 1e-12) || rounded < 1.0 ||
                rounded > static_cast<double>(BOX_GEOMETRY_LIMIT)) {
                throw std::invalid_argument("prepare_box_cache: 盒 " + std::to_string(box) +
                                            " 的 shape 非合法正整数（f64 精确整数语义）");
            }
            counts[component] = static_cast<std::size_t>(rounded);
        }
        const std::size_t box_points_count = grid_offsets[box + 1U] - grid_offsets[box];
        if (counts[0] * counts[1] * counts[2] != box_points_count) {
            throw std::invalid_argument("prepare_box_cache: 盒 " + std::to_string(box) +
                                        " 的 prod(shape) 与 box_grid_offsets 差分不符");
        }
        box_shapes[box] = {counts[0], counts[1], counts[2]};
    }

    // ---- S1：物种径向样条（β 族 + v_sr；key 相同则跳过 ⇒ 不构造 CubicSpline1D）----
    const bool rebuild_spline = !(box_spline_ready_ && box_species_key_ == species_key);
    std::vector<CubicSpline1D> projector_splines;
    std::vector<CubicSpline1D> short_splines;
    std::vector<std::vector<double>> short_nodes;
    std::vector<std::vector<double>> short_node_values;
    std::vector<double> cutoff_copy(cutoff_by_species.begin(), cutoff_by_species.end());
    if (rebuild_spline) {
        projector_splines.reserve(nspecies);
        short_splines.reserve(nspecies);
        short_nodes.reserve(nspecies);
        short_node_values.reserve(nspecies);
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            const std::span<double> nodes_span = pwproj_grid_radius(kappa);
            const std::span<const double> nodes(nodes_span.data(), nodes_span.size());
            const std::span<double> radial_span = pwproj_radial(kappa);
            const std::span<const double> radial(radial_span.data(), radial_span.size());
            const CubicSpline1D beta_spline =
                build_beta_radial_spline(nodes, radial, pwproj_channel_count(kappa));
            const std::size_t channel_count = pwproj_channel_count(kappa);
            const std::span<const double> species_support = beta_support_radii.subspan(
                channel_offsets[kappa], channel_count);
            projector_splines.push_back(build_masked_projector_spline(
                beta_spline, pwproj_angular_momenta(kappa), nodes, radial, species_support,
                mask_nodes[kappa], mask_values[kappa], cutoff_by_species[kappa],
                mask_parameter));
            // V_loc 读既有 stress_local_radial 槽（与应力门解耦；禁第二张 V_loc r 表）。
            const std::span<double> local = stress_local_radial(kappa);
            if (local.size() != nodes.size()) {
                throw std::invalid_argument(
                    "prepare_box_cache: 物种 " + std::to_string(kappa) +
                    " 的 V_loc 径向表长(" + std::to_string(local.size()) +
                    ")须等于 pwproj 径向网格点数(" + std::to_string(nodes.size()) + ")");
            }
            // U1（ADR-0087 A2）：统一 v_sr 构建器（method="mask" 修复版：v_sr = V_loc − m*V_loc）；
            // 盒 S1 用默认均匀 sr 步长（0.02 Bohr，与 Python `init_vloc_lr_g` reuse 判定同源）；
            // 盒几何的 r_c 由调用方声明 ⇒ 不在此设边界残余门（诊断由 Python 描述符回报）。
            ShortRadialSpec radial_spec;
            radial_spec.method = "mask";
            radial_spec.rc_mask = cutoff_by_species[kappa];
            radial_spec.tol_boundary = 0.0;
            ShortRadialResult short_result = build_short_radial_spline(
                nodes, std::span<const double>(local.data(), local.size()), mask_nodes[kappa],
                mask_values[kappa], radial_spec);
            short_splines.push_back(std::move(short_result.spline));
            short_nodes.emplace_back(short_result.nodes.begin(), short_result.nodes.end());
            short_node_values.emplace_back(short_result.values.begin(),
                                           short_result.values.end());
        }
    }
    const std::vector<CubicSpline1D>& projector_ref =
        rebuild_spline ? projector_splines : box_projector_splines_;
    const std::vector<CubicSpline1D>& short_ref = rebuild_spline ? short_splines : box_short_splines_;

    // ---- S2：盒几何派生表（β·Y uniform、v_sr 盒表、上盒 stencil、球格点 stencil）----
    const bool rebuild_table = rebuild_spline || !(box_table_ready_ && box_shape_key_ == box_key);
    // ---- wave-23/H23（H2）：β·Y 球格点表独立分支（位置无关；与 rebuild_table 各自裁决）----
    // 真输入 = β 样条（species_key/S1）+ 球格点偏移/点/权内容（spherical_key）⇒ 独立就绪位/键/
    // 计数器；`prepare_boxes` 不再连坐作废本表，故普通离子步（球内容键不变）不重建。
    const bool rebuild_spherical =
        rebuild_spline || !(spherical_table_ready_ && spherical_table_key_ == spherical_key);
    std::vector<double> uniform_values;
    //: ADR-0085 D4：uniform β·Y Cartesian 梯度表（与 uniform_values 同批同盒堆叠；3·行 × 点）。
    std::vector<double> uniform_gradient_values;
    std::vector<double> spherical_values;
    std::vector<double> spherical_gradient_values;
    std::vector<double> short_values;
    std::vector<double> short_gradient_values;
    std::vector<double> stencil_weights;
    std::vector<double> stencil_offsets;
    // wave-22/B5a-sph：球格点 stencil S2 表构建结果（仅 rebuild_table 且 with_spherical 填充；
    // 与 S2 表同批换入）。
    std::vector<double> spherical_stencil_weights;
    std::vector<double> spherical_stencil_offsets;
    std::vector<std::int64_t> spherical_stencil_offsets_long;
    std::size_t spherical_stencil_points = 0U;
    // wave-22/B4：S2 耦合派生表构建结果（仅 rebuild_table 填充；提交时与 S2 表同批换入）。
    std::vector<std::int64_t> grid_index_values;
    std::vector<std::int64_t> stencil_offsets_long;
    //: wave-23/H47（H7）：上盒选择阵判定表构建结果（仅 rebuild_table 填充；与 `box_grid_index_`
    //: 同批提交/同批作废；空 = 无快路径）。
    std::vector<std::uint8_t> selection_entries;
    //: wave-23/C16：stencil 网格样条因子重建结果（仅 rebuild_table 且形状变更/首次时填充；
    //: 失败路径保留旧因子，与 S2 表同批换入）。
    std::optional<SplineGridFactor> rebuilt_spline_factor;
    std::size_t refine = 1U;
    bool node_aligned = false;
    if (rebuild_table) {
        std::vector<std::span<const int>> angular(nspecies);
        std::vector<std::size_t> rows(nspecies, 0U);
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            angular[kappa] = pwproj_angular_momenta(kappa);
            rows[kappa] = beta_y_row_count(angular[kappa]);
        }
        // 公度整数 s：显式传入（Python 校验公度声明）；C++ 不再由 cell 对角推 refine。
        const std::span<const double> cell = lattice();
        const std::array<double, 9> inverse_cell = invert_lattice_cell(cell);
        refine = static_cast<std::size_t>(box_refine);
        node_aligned = true;
        // wave-22/B4：stencil 网格形状（refine·全局网格）与 S2 耦合派生表（盒点→节点索引映射）。
        if (refine < 1U || refine > static_cast<std::size_t>(BOX_CACHE_ENTRY_LIMIT)) {
            throw std::invalid_argument("prepare_box_cache: 公度加密倍数 s 越界");
        }
        const std::size_t global_shape[3] = {ngrid_x_, ngrid_y_, ngrid_z_};
        const std::size_t refined_shape[3] = {refine * global_shape[0],
                                              refine * global_shape[1],
                                              refine * global_shape[2]};
        std::size_t refined_points = 1U;
        for (std::size_t component = 0; component < 3U; ++component) {
            if (refined_shape[component] == 0U ||
                refined_shape[component] >
                    static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("prepare_box_cache: stencil 网格轴尺寸越界");
            }
            if (refined_points > BOX_SPECTRAL_POINT_LIMIT / refined_shape[component]) {
                throw std::invalid_argument("prepare_box_cache: stencil 网格点数超出上界");
            }
            refined_points *= refined_shape[component];
        }
        grid_index_values.clear();
        grid_index_values.reserve(total_points);
        stencil_offsets_long.clear();
        stencil_offsets_long.reserve(64U * total_points);
        // 容量上界（防失误触发巨量驻留分配）+ 预分配。
        std::size_t uniform_total = 0U;
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t box_points = grid_offsets[box + 1U] - grid_offsets[box];
            uniform_total += rows[box_species[box]] * box_points;
        }
        const std::size_t stencil_total = 64U * total_points;
        for (const std::size_t total : {uniform_total, stencil_total}) {
            if (total > BOX_CACHE_ENTRY_LIMIT) {
                throw std::invalid_argument("prepare_box_cache: 盒缓存表元素数 " +
                                            std::to_string(total) + " 超出上界 " +
                                            std::to_string(BOX_CACHE_ENTRY_LIMIT));
            }
        }
        uniform_values.reserve(uniform_total);
        uniform_gradient_values.reserve(3U * uniform_total);
        short_values.reserve(total_points);
        stencil_weights.reserve(stencil_total);
        stencil_offsets.reserve(stencil_total);
        const std::span<double> positions_span = positions();
        const std::span<const double> positions(positions_span.data(), positions_span.size());
        std::vector<double> deltas;
        std::vector<double> radii;
        std::vector<double> unit;
        std::vector<double> points;
        std::vector<double> block;
        std::vector<double> gradient_block;
        std::vector<std::int64_t> box_offsets_raw;
        // 球格点两表仅在球格点 setup 后可用（未 setup 时不得取访问器：其 assert 守卫会中止）。
        const std::span<const double> spherical_points = with_spherical
            ? std::span<const double>(box_spherical_points_.data(), box_spherical_points_.size())
            : std::span<const double>();
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            const std::size_t box_point_count = grid_offsets[box + 1U] - grid_offsets[box];
            const double* const box_point = box_points.data() + 3U * grid_offsets[box];
            // ADR-0085 D4/D8：uniform 位移 = 固定绝对盒点 − 实时原子位置（box_points 代际内不动）。
            deltas.assign(3U * box_point_count, 0.0);
            for (std::size_t point = 0; point < box_point_count; ++point) {
                for (std::size_t component = 0; component < 3U; ++component) {
                    deltas[3U * point + component] =
                        box_point[3U * point + component] - positions[3U * box + component];
                }
            }
            radii.assign(box_point_count, 0.0);
            unit.assign(3U * box_point_count, 0.0);
            calc_displacement_radii_unit(deltas, radii, unit);
            // kb 投影子盒表（uniform）：g(r_p)·Y_lm(r̂_p)（g = w_m'·m，r > rc 严格 0；
            // **不折权重 w**：W1 自带权重）。
            block.assign(rows[kappa] * box_point_count, 0.0);
            calc_beta_y_table(projector_ref[kappa], angular[kappa], cutoff_by_species[kappa],
                              radii, unit, block);
            uniform_values.insert(uniform_values.end(), block.begin(), block.end());
            // ADR-0085 D4：uniform β·Y Cartesian 梯度表（同一 calc_beta_y_gradient 核，布局
            // 与 box_beta_y_uniform 同盒切分、行序 3·table_row + component）。
            gradient_block.assign(3U * rows[kappa] * box_point_count, 0.0);
            calc_beta_y_gradient(projector_ref[kappa], angular[kappa], cutoff_by_species[kappa],
                                 radii, unit, gradient_block);
            uniform_gradient_values.insert(uniform_gradient_values.end(), gradient_block.begin(),
                                           gradient_block.end());
            // v_sr 盒表 + 盒点空间梯度表（S1 v_sr 样条解析导数 × unit；r > rc 严格 0）。
            block.assign(box_point_count, 0.0);
            calc_short_box_table(short_ref[kappa], cutoff_by_species[kappa], radii, block);
            short_values.insert(short_values.end(), block.begin(), block.end());
            gradient_block.assign(3U * box_point_count, 0.0);
            calc_short_gradient_table(short_ref[kappa], cutoff_by_species[kappa], radii, unit,
                                          gradient_block);
            short_gradient_values.insert(short_gradient_values.end(), gradient_block.begin(),
                                         gradient_block.end());
            // 上盒 stencil（建在 s 倍过采样网格上；点 = 固定绝对盒点 box_points 切片）。
            block.assign(64U * box_point_count, 0.0);
            box_offsets_raw.assign(64U * box_point_count, 0);
            build_interpolation_stencil(std::span<const double>(box_point, 3U * box_point_count),
                                        box_point_count, refined_shape[0], refined_shape[1],
                                        refined_shape[2], cell, std::span<double>(block),
                                        std::span<std::int64_t>(box_offsets_raw));
            stencil_weights.insert(stencil_weights.end(), block.begin(), block.end());
            // 偏移以 f64 精确保存整数语义（E3/B1 口径；pad+wrap 表索引 << 2^53）；同批保留
            // int64 本地驻留副本（C++ 耦合核消费，无第二套解码）。
            for (const std::int64_t offset : box_offsets_raw) {
                stencil_offsets.push_back(static_cast<double>(offset));
                stencil_offsets_long.push_back(offset);
            }
            // 盒点 → stencil 网格 C-order 节点索引映射（分数坐标 frac = point · cell⁻¹；
            // setup 一次驻留，禁 act 期推导；点序 = box_points C-order）。
            for (std::size_t point = 0; point < box_point_count; ++point) {
                std::size_t wrapped_index[3] = {0U, 0U, 0U};
                for (std::size_t component = 0; component < 3U; ++component) {
                    const double point_value =
                        box_point[3U * point] * inverse_cell[component] +
                        box_point[3U * point + 1U] * inverse_cell[3U + component] +
                        box_point[3U * point + 2U] * inverse_cell[6U + component];
                    const double scaled = point_value * static_cast<double>(refined_shape[component]);
                    if (!std::isfinite(scaled) || scaled > 4.0e18 || scaled < -4.0e18) {
                        throw std::invalid_argument(
                            "prepare_box_cache: 盒点坐标越界（无法映射到 stencil 节点索引）");
                    }
                    const double nearest = std::round(scaled);
                    const double tolerance = 1e-12 * std::max(1.0, std::abs(scaled));
                    if (std::abs(scaled - nearest) > tolerance) {
                        node_aligned = false;
                    }
                    const std::int64_t modulus =
                        static_cast<std::int64_t>(refined_shape[component]);
                    std::int64_t wrapped = static_cast<std::int64_t>(nearest) % modulus;
                    if (wrapped < 0) {
                        wrapped += modulus;
                    }
                    wrapped_index[component] = static_cast<std::size_t>(wrapped);
                }
                grid_index_values.push_back(static_cast<std::int64_t>(
                    (wrapped_index[0] * refined_shape[1] + wrapped_index[1]) *
                        refined_shape[2] +
                    wrapped_index[2]));
            }
        }
        // wave-23/H47（H7）：上盒选择阵判定（从本批刚构建的 stencil 权重读出数据事实；真实周期 =
        // 本 S2 表代际 = 既有 box_key，与 `box_grid_index_` 同批提交/作废；**单一 detect 实现移至
        // 调用方**，核 `adm::accumulate_boxes_to_grid` 改收判定表为显式入参、不再每带重扫）。
        selection_entries = detect_selection_entries(total_points, stencil_weights);
        if (with_spherical) {
            // ADR-0085 D4：球格点绝对坐标固定为 `固定锚中心 + 球格点偏移`（不再跟随实时原子
            // 位置；代际内不随 positions 移动变）。球 β·Y 表数值由独立分支 `rebuild_spherical`
            // 按相对固定锚的原子位移重建。插值表 = wave-39/W3I（ADR-0085 增补 A2）球格点专用
            // `build_spherical_lagrange_stencil`（紧凑张量积：每点 24 个一维 Lagrange 权 + 3 个基格点
            // 下标，512 项由核内现场展开），同一 stencil 网格 refine·全局网格（禁第二套几何解码）；
            // uniform 表仍走 `build_interpolation_stencil`（64 列，一字不动）。
            std::size_t spherical_point_total = 0U;
            for (std::size_t box = 0; box < box_count; ++box) {
                const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
                spherical_point_total +=
                    spherical_offsets[kappa + 1U] - spherical_offsets[kappa];
            }
            const std::size_t spherical_stencil_total =
                SPHERICAL_WEIGHTS * spherical_point_total;
            if (spherical_stencil_total > BOX_CACHE_ENTRY_LIMIT) {
                throw std::invalid_argument(
                    "prepare_box_cache: 球格点 stencil 表元素数 " +
                    std::to_string(spherical_stencil_total) + " 超出上界 " +
                    std::to_string(BOX_CACHE_ENTRY_LIMIT));
            }
            spherical_stencil_weights.reserve(spherical_stencil_total);
            spherical_stencil_offsets.reserve(spherical_stencil_total);
            spherical_stencil_offsets_long.reserve(spherical_stencil_total);
            for (std::size_t box = 0; box < box_count; ++box) {
                const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
                const std::size_t first = spherical_offsets[kappa];
                const std::size_t count = spherical_offsets[kappa + 1U] - first;
                if (count == 0U) {
                    continue;
                }
                const double* const anchor_ptr = box_anchor_centers.data() + 3U * box;
                points.assign(3U * count, 0.0);
                for (std::size_t point = 0; point < count; ++point) {
                    for (std::size_t component = 0; component < 3U; ++component) {
                        points[3U * point + component] =
                            spherical_points.data()[3U * (first + point) + component] +
                            anchor_ptr[component];
                    }
                }
                block.assign(SPHERICAL_WEIGHTS * count, 0.0);
                box_offsets_raw.assign(SPHERICAL_BASES * count, 0);
                build_spherical_lagrange_stencil(points, count, refined_shape[0], refined_shape[1],
                                                 refined_shape[2], cell, std::span<double>(block),
                                                 std::span<std::int64_t>(box_offsets_raw));
                spherical_stencil_weights.insert(spherical_stencil_weights.end(), block.begin(),
                                                 block.end());
                for (const std::int64_t offset : box_offsets_raw) {
                    spherical_stencil_offsets.push_back(static_cast<double>(offset));
                    spherical_stencil_offsets_long.push_back(offset);
                }
            }
            spherical_stencil_points = spherical_point_total;
        }
        // wave-22/B6a-3：加密网格（s≥2）分布式 FFT 槽（与 S2 表同批建立/作废；s=1 清空旧槽）。
        build_refined_fft_slot(refine);
        // wave-23/C16：stencil 网格样条因子只在形状变更/首次时构建（同形状跨离子步/act 复用；
        // 节点与分解只依赖形状 = refine·ngrid，与 ψ/positions 无关）。
        const bool spline_factor_matches =
            stencil_spline_factor_.has_value() &&
            stencil_spline_factor_->ngrid_x() == refined_shape[0] + 1U &&
            stencil_spline_factor_->ngrid_y() == refined_shape[1] + 1U &&
            stencil_spline_factor_->ngrid_z() == refined_shape[2] + 1U &&
            stencil_spline_factor_->boundary() == SplineBoundary::NOT_A_KNOT;
        if (!spline_factor_matches) {
            const std::span<const std::size_t> refined_span(refined_shape, 3U);
            rebuilt_spline_factor.emplace(adm::build_stencil_spline_factor(refined_span));
        }
    }
    // ---- ADR-0085 D4：β·Y 球格点表 / ∇β·Y（按盒堆叠；位置依赖 = 相对固定锚位移）----
    if (rebuild_spherical) {
        const std::span<double> current_positions_span = positions();
        const std::span<const double> current_positions(current_positions_span.data(),
                                                     current_positions_span.size());
        spherical_values = build_spherical_table(projector_ref, box_species, spherical_offsets,
                                                 cutoff_by_species, current_positions,
                                                 box_anchor_centers);
        spherical_gradient_values = build_spherical_gradient_table(
            projector_ref, box_species, spherical_offsets, cutoff_by_species, current_positions,
            box_anchor_centers);
    }

    // ---- 提交（全部构建成功后才换槽；失败路径保留旧缓存）----
    // wave-22/B2b：逐原子物种号小表（vloc_lr_g 的 S_κ 装配消费；与 S1/S2 同一次 setup 下推）。
    std::vector<std::uint32_t> species_copy(box_species.begin(), box_species.end());
    std::vector<std::size_t> spherical_offsets_copy;
    if (with_spherical) {
        spherical_offsets_copy.assign(spherical_offsets.begin(), spherical_offsets.end());
    }
    if (rebuild_spline) {
        box_projector_splines_ = std::move(projector_splines);
        box_short_splines_ = std::move(short_splines);
        box_short_nodes_.clear();
        box_short_node_values_.clear();
        box_short_nodes_.reserve(short_nodes.size());
        box_short_node_values_.reserve(short_node_values.size());
        for (std::size_t kappa = 0U; kappa < short_nodes.size(); ++kappa) {
            box_short_nodes_.emplace_back(short_nodes[kappa].size());
            std::copy(short_nodes[kappa].begin(), short_nodes[kappa].end(),
                      box_short_nodes_.back().data());
            box_short_node_values_.emplace_back(short_node_values[kappa].size());
            std::copy(short_node_values[kappa].begin(), short_node_values[kappa].end(),
                      box_short_node_values_.back().data());
        }
        box_rc_ = std::move(cutoff_copy);
        box_species_key_ = species_key;
        box_spline_ready_ = true;
        // 构造器计数：每次 S1 重建构造 nspecies 张投影子（w_m'·m）+ nspecies 张 v_sr 样条。
        box_spline_build_count_ += 2U * nspecies;
        // wave-22/B2b：S1 重建 ⇒ vloc_lr_g（消费 v_sr 样条）作废。
        vloc_lr_ready_ = false;
        vloc_lr_key_ = 0U;
    }
    box_species_ = std::move(species_copy);
    box_spherical_offsets_ = std::move(spherical_offsets_copy);
    if (rebuild_table) {
        box_beta_y_uniform_ = Buffer<double>(uniform_values.size());
        std::copy(uniform_values.begin(), uniform_values.end(), box_beta_y_uniform_.data());
        beta_y_uniform_gradient_ = Buffer<double>(uniform_gradient_values.size());
        if (!uniform_gradient_values.empty()) {
            std::copy(uniform_gradient_values.begin(), uniform_gradient_values.end(),
                      beta_y_uniform_gradient_.data());
        }
        box_short_values_ = Buffer<double>(short_values.size());
        std::copy(short_values.begin(), short_values.end(), box_short_values_.data());
        box_short_gradient_ = Buffer<double>(short_gradient_values.size());
        std::copy(short_gradient_values.begin(), short_gradient_values.end(),
                  box_short_gradient_.data());
        box_points_ = Buffer<double>(box_points.size());
        std::copy(box_points.begin(), box_points.end(), box_points_.data());
        box_anchor_centers_ = Buffer<double>(box_anchor_centers.size());
        std::copy(box_anchor_centers.begin(), box_anchor_centers.end(),
                  box_anchor_centers_.data());
        box_upload_weights_ = Buffer<double>(stencil_weights.size());
        std::copy(stencil_weights.begin(), stencil_weights.end(), box_upload_weights_.data());
        box_upload_offsets_ = Buffer<double>(stencil_offsets.size());
        std::copy(stencil_offsets.begin(), stencil_offsets.end(), box_upload_offsets_.data());
        // wave-22/B5a-sph：球格点 stencil S2 表同批提交（球格点未 setup ⇒ 空表）。
        spherical_upload_weights_ = Buffer<double>(spherical_stencil_weights.size());
        if (!spherical_stencil_weights.empty()) {
            std::copy(spherical_stencil_weights.begin(), spherical_stencil_weights.end(),
                      spherical_upload_weights_.data());
        }
        spherical_upload_offsets_ = Buffer<double>(spherical_stencil_offsets.size());
        if (!spherical_stencil_offsets.empty()) {
            std::copy(spherical_stencil_offsets.begin(), spherical_stencil_offsets.end(),
                      spherical_upload_offsets_.data());
        }
        spherical_upload_offsets_long_ = std::move(spherical_stencil_offsets_long);
        spherical_stencil_points_ = spherical_stencil_points;
        // wave-22/B4：S2 耦合派生表同批提交（失败路径保留旧缓存）。
        box_grid_index_ = std::move(grid_index_values);
        box_upload_offsets_long_ = std::move(stencil_offsets_long);
        // wave-23/H47（H7）：选择阵判定表与 `box_grid_index_` **同批**提交/作废（随 box_table_ready_
        // 同生共死；键 = 既有 box_key，无新键/新计数器/新失效机制）。
        box_upload_selection_ = std::move(selection_entries);
        // wave-23/C16：样条因子与 S2 表同批换入（形状未变时为空，旧因子保留）。
        if (rebuilt_spline_factor.has_value()) {
            stencil_spline_factor_ = std::move(*rebuilt_spline_factor);
        }
        box_grid_refine_ = refine;
        box_grid_node_aligned_ = node_aligned;
        box_shape_key_ = box_key;
        box_table_ready_ = true;
        box_table_build_count_ += 1U;
    } else if (box_table_ready_ && box_upload_weights_.size() == 64U * total_points) {
        // wave-23/H47（H7）：本批不重建（同 box_key）⇒ 判定表按**活 stencil 表**重算（agent 直改
        // stencil 表后经既有 `init_box_cache` 链即刷新；数据面保留，无新键/新计数器/新失效机制）。
        box_upload_selection_ = detect_selection_entries(
            total_points, std::span<const double>(box_upload_weights_.data(),
                                                  box_upload_weights_.size()));
    }
    // wave-23/H23（H2）：β·Y 球格点表独立提交（同槽复用 `box_beta_y_spherical_`，无新增驻留槽；
    // 独立就绪位/键/计数器）。球格点未 setup ⇒ 空表（同样按内容键裁决，键变即清空）。
    if (rebuild_spherical) {
        box_beta_y_spherical_ = Buffer<double>(spherical_values.size());
        if (!spherical_values.empty()) {
            std::copy(spherical_values.begin(), spherical_values.end(),
                      box_beta_y_spherical_.data());
        }
        box_beta_y_gradient_ = Buffer<double>(spherical_gradient_values.size());
        if (!spherical_gradient_values.empty()) {
            std::copy(spherical_gradient_values.begin(), spherical_gradient_values.end(),
                      box_beta_y_gradient_.data());
        }
        spherical_table_key_ = spherical_key;
        spherical_table_ready_ = true;
        spherical_table_build_count_ += 1U;
    }
    return {box_spline_build_count_, box_table_build_count_};
}

bool CpuCalculationContext::box_cache_ready() const noexcept {
    return box_spline_ready_ && box_table_ready_;
}

bool CpuCalculationContext::box_spline_ready() const noexcept {
    return box_spline_ready_;
}

std::uint64_t CpuCalculationContext::box_spline_build_count() const noexcept {
    return box_spline_build_count_;
}

std::uint64_t CpuCalculationContext::box_table_build_count() const noexcept {
    return box_table_build_count_;
}

bool CpuCalculationContext::spherical_table_ready() const noexcept {
    return spherical_table_ready_;
}

std::uint64_t CpuCalculationContext::spherical_table_build_count() const noexcept {
    return spherical_table_build_count_;
}

std::span<double> CpuCalculationContext::box_beta_y_uniform() noexcept {
    assert(box_table_ready_ && "box_beta_y_uniform 须先 prepare_box_cache");
    return std::span<double>(box_beta_y_uniform_.data(), box_beta_y_uniform_.size());
}

std::span<double> CpuCalculationContext::box_beta_y_spherical() noexcept {
    assert(spherical_table_ready_ && "box_beta_y_spherical 须先 prepare_box_cache");
    return std::span<double>(box_beta_y_spherical_.data(), box_beta_y_spherical_.size());
}

std::span<double> CpuCalculationContext::beta_y_uniform_gradient() noexcept {
    assert(box_table_ready_ && "beta_y_uniform_gradient 须先 prepare_box_cache");
    return std::span<double>(beta_y_uniform_gradient_.data(),
                             beta_y_uniform_gradient_.size());
}

std::span<double> CpuCalculationContext::box_beta_y_gradient() noexcept {
    assert(spherical_table_ready_ && "box_beta_y_gradient 须先 prepare_box_cache");
    return std::span<double>(box_beta_y_gradient_.data(),
                             box_beta_y_gradient_.size());
}

std::span<double> CpuCalculationContext::box_short_values() noexcept {
    assert(box_table_ready_ && "box_short_values 须先 prepare_box_cache");
    return std::span<double>(box_short_values_.data(), box_short_values_.size());
}

std::span<double> CpuCalculationContext::box_short_gradient() noexcept {
    assert(box_table_ready_ && "box_short_gradient 须先 prepare_box_cache");
    return std::span<double>(box_short_gradient_.data(), box_short_gradient_.size());
}

std::span<double> CpuCalculationContext::box_points() noexcept {
    assert(box_table_ready_ && "box_points 须先 prepare_box_cache");
    return std::span<double>(box_points_.data(), box_points_.size());
}

std::span<const double> CpuCalculationContext::box_anchor_centers() const noexcept {
    assert(box_table_ready_ && "box_anchor_centers 须先 prepare_box_cache");
    return std::span<const double>(box_anchor_centers_.data(), box_anchor_centers_.size());
}

std::span<double> CpuCalculationContext::box_upload_weights() noexcept {
    assert(box_table_ready_ && "box_upload_weights 须先 prepare_box_cache");
    return std::span<double>(box_upload_weights_.data(), box_upload_weights_.size());
}

std::span<double> CpuCalculationContext::box_upload_offsets() noexcept {
    assert(box_table_ready_ && "box_upload_offsets 须先 prepare_box_cache");
    return std::span<double>(box_upload_offsets_.data(), box_upload_offsets_.size());
}

std::span<const std::uint32_t> CpuCalculationContext::box_species() const noexcept {
    return std::span<const std::uint32_t>(box_species_.data(), box_species_.size());
}

std::span<const std::size_t> CpuCalculationContext::box_spherical_offsets() const noexcept {
    return std::span<const std::size_t>(box_spherical_offsets_.data(), box_spherical_offsets_.size());
}

// ---- wave-22/B5a-sph（ADR-0064 D6.5）：球格点 stencil S2 表 + ψ 上球格点 act --------------
// 表在 prepare_box_cache 就地构建（与 S2 表同批/同 key/同生命周期），act 期零重建。

std::span<double> CpuCalculationContext::spherical_upload_weights() noexcept {
    assert(box_table_ready_ && "spherical_upload_weights 须先 prepare_box_cache");
    return std::span<double>(spherical_upload_weights_.data(),
                             spherical_upload_weights_.size());
}

std::span<double> CpuCalculationContext::spherical_upload_offsets() noexcept {
    assert(box_table_ready_ && "spherical_upload_offsets 须先 prepare_box_cache");
    return std::span<double>(spherical_upload_offsets_.data(),
                             spherical_upload_offsets_.size());
}

std::size_t CpuCalculationContext::spherical_stencil_points() const noexcept {
    return spherical_stencil_points_;
}

// ---- wave-22/B6a-3（ADR-0064 D6.3/D6.5）：加密网格（s≥2）分布式 FFT 槽 --------------------

void CpuCalculationContext::invalidate_refined_fft() noexcept {
    destroy_fft_plans(plans_refined_);
    plans_refined_ = Buffer<fftw_plan>();
    slab_work_refined_ = Buffer<Complex>();
    stick_work_refined_ = Buffer<Complex>();
    send_buf_refined_ = Buffer<Complex>();
    recv_buf_refined_ = Buffer<Complex>();
    std::vector<PlanewaveParallelMapping>().swap(maps_refined_);
    std::vector<Int>().swap(stick_columns_refined_);
    // ADR-0079 D3：加密网格校验工作区与槽同批作废。
    std::vector<char>().swap(validate_taken_refined_);
    std::vector<std::size_t>().swap(validate_locals_refined_);
    std::vector<std::size_t>().swap(validate_counts_refined_);
    part_refined_ = FftGridRankPartition{};
    refined_fft_ready_ = false;
    refined_fft_refine_ = 1U;
    refined_fft_bytes_ = 0U;
}

void CpuCalculationContext::build_refined_fft_slot(std::size_t refine) {
    if (refine <= 1U) {
        invalidate_refined_fft();
        return;
    }
    // wave-23/C2（F3b）：槽的真实输入 =（refine s、setup 网格 ngrid_*、maps_wave_、划分
    // part_wave_/stick_columns_wave_、通信域 cd_）——**不含 positions**。setup/clean 经
    // `release_prepared` 的 invalidate_refined_fft() 作废（其上各输入只在 setup 变）；
    // 本函数内仅按 refine 比对：同键（且槽就绪）⇒ 跳过重建（省 O(ng) allgather/gatherv/bcast +
    // 棒并集 + make_fft_plans + 换缓冲）。
    if (refined_fft_ready_ && refined_fft_refine_ == refine) {
        return;
    }
    assert(setup_done_ && "refine FFT 槽须在 setup 之后（prepare_box_cache）建立");
    const std::size_t refined_x = refine * ngrid_x_;
    const std::size_t refined_y = refine * ngrid_y_;
    const std::size_t refined_z = refine * ngrid_z_;
    const std::size_t npt_r = refined_x * refined_y * refined_z;
    if (npt_r > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U) {
        throw std::invalid_argument("prepare_box_cache: 加密网格点数超出 int32 索引上界");
    }
    const std::size_t refined_grid[3] = {refined_x, refined_y, refined_z};
    const std::span<const std::size_t> refined_grid_span(refined_grid, 3U);
    const int nrank = cd_.size();
    const int rank = cd_.rank();
    // 粗网格棒表按全局棒号严格升序（setup 构建）；二分查 coarse global stick → union 下标。
    const auto coarse_union_of = [this](std::size_t global_stick) -> std::int32_t {
        std::size_t lower = 0U;
        std::size_t upper = stick_columns_wave_.size() / 2U;
        const std::size_t grid_y = ngrid_y_;
        while (lower < upper) {
            const std::size_t middle = lower + (upper - lower) / 2U;
            const std::size_t column =
                static_cast<std::size_t>(stick_columns_wave_[2U * middle]) * grid_y +
                static_cast<std::size_t>(stick_columns_wave_[2U * middle + 1U]);
            if (column < global_stick) {
                lower = middle + 1U;
            } else {
                upper = middle;
            }
        }
        if (lower < stick_columns_wave_.size() / 2U) {
            const std::size_t column =
                static_cast<std::size_t>(stick_columns_wave_[2U * lower]) * grid_y +
                static_cast<std::size_t>(stick_columns_wave_[2U * lower + 1U]);
            if (column == global_stick) {
                return static_cast<std::int32_t>(lower);
            }
        }
        return -1;
    };
    const auto modulo_index = [](std::int32_t value, std::size_t modulus) -> std::size_t {
        const std::int64_t m = static_cast<std::int64_t>(modulus);
        std::int64_t reduced = static_cast<std::int64_t>(value) % m;
        if (reduced < 0) {
            reduced += m;
        }
        return static_cast<std::size_t>(reduced);
    };
    std::vector<std::vector<Int>> refined_glb(nk_);
    std::vector<std::vector<Int>> refined_miller(nk_);
    std::vector<std::size_t> ng_per_k_refined(nk_, 0U);
    // refined global stick → 粗网格 union stick 下标（行级一致性检查）。
    std::vector<std::pair<std::size_t, std::int32_t>> parent_pairs;
    std::vector<std::int64_t> gathered_counts(static_cast<std::size_t>(nrank), 0);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        const PlanewaveParallelMapping& coarse = maps_wave_[ik];
        const std::size_t local_rows = coarse.ngmax;
        const std::int64_t local_count = static_cast<std::int64_t>(local_rows);
        allgather(cd_, &local_count, 1, gathered_counts.data());
        std::size_t total = 0U;
        std::vector<std::size_t> counts(static_cast<std::size_t>(nrank), 0U);
        std::vector<std::size_t> starts(static_cast<std::size_t>(nrank), 0U);
        for (int irank = 0; irank < nrank; ++irank) {
            if (gathered_counts[static_cast<std::size_t>(irank)] < 0) {
                throw std::invalid_argument("prepare_box_cache: 加密网格 FFT 的逐 rank 行数异常");
            }
            counts[static_cast<std::size_t>(irank)] =
                static_cast<std::size_t>(gathered_counts[static_cast<std::size_t>(irank)]);
            starts[static_cast<std::size_t>(irank)] = total;
            total += counts[static_cast<std::size_t>(irank)];
        }
        std::vector<std::size_t> counts3(static_cast<std::size_t>(nrank), 0U);
        std::vector<std::size_t> starts3(static_cast<std::size_t>(nrank), 0U);
        for (int irank = 0; irank < nrank; ++irank) {
            counts3[static_cast<std::size_t>(irank)] = 3U * counts[static_cast<std::size_t>(irank)];
            starts3[static_cast<std::size_t>(irank)] = 3U * starts[static_cast<std::size_t>(irank)];
        }
        // ADR-0079 P3（setup 一次性，非热路径）：计数/位移经唯一 helper 就地转进 int scratch。
        const std::span<std::int32_t> count_scratch = comm_count_int();
        const std::span<std::int32_t> start_scratch = comm_start_int();
        std::vector<Int> all_miller(3U * total, 0);
        std::vector<Int> all_glb(total, 0);
        detail::to_int_in_place(count_scratch, counts3);
        detail::to_int_in_place(start_scratch, starts3);
        gatherv(cd_, coarse.g_miller_index.data(), 3U * local_rows, all_miller.data(),
                count_scratch.data(), start_scratch.data(), 0);
        detail::to_int_in_place(count_scratch, counts);
        detail::to_int_in_place(start_scratch, starts);
        gatherv(cd_, coarse.g_index_glb.data(), local_rows, all_glb.data(), count_scratch.data(),
                start_scratch.data(), 0);
        bcast(cd_, all_miller.data(), all_miller.size(), 0);
        bcast(cd_, all_glb.data(), all_glb.size(), 0);
        struct RefinedRow {
            std::size_t flat;
            Int miller[3];
            Int coarse_glb;
        };
        std::vector<RefinedRow> rows;
        rows.reserve(total);
        for (std::size_t row = 0; row < total; ++row) {
            RefinedRow entry{};
            for (std::size_t component = 0; component < 3U; ++component) {
                entry.miller[component] = all_miller[3U * row + component];
            }
            const std::size_t reduced_x = modulo_index(entry.miller[0], refined_x);
            const std::size_t reduced_y = modulo_index(entry.miller[1], refined_y);
            const std::size_t reduced_z = modulo_index(entry.miller[2], refined_z);
            entry.flat = (reduced_x * refined_y + reduced_y) * refined_z + reduced_z;
            entry.coarse_glb = all_glb[row];
            rows.push_back(entry);
        }
        std::sort(rows.begin(), rows.end(),
                  [](const RefinedRow& lhs, const RefinedRow& rhs) { return lhs.flat < rhs.flat; });
        for (std::size_t row = 1U; row < rows.size(); ++row) {
            if (rows[row].flat == rows[row - 1U].flat) {
                throw std::invalid_argument(
                    "prepare_box_cache: 加密网格映射出现频率位置冲突（Miller 取模不单射？）");
            }
        }
        refined_glb[ik].resize(total);
        refined_miller[ik].resize(3U * total);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            refined_glb[ik][row] = static_cast<Int>(rows[row].flat);
            for (std::size_t component = 0; component < 3U; ++component) {
                refined_miller[ik][3U * row + component] = rows[row].miller[component];
            }
            const std::size_t refined_stick = rows[row].flat / refined_z;
            const std::size_t coarse_stick =
                static_cast<std::size_t>(rows[row].coarse_glb) / ngrid_z_;
            const std::int32_t parent = coarse_union_of(coarse_stick);
            if (parent < 0) {
                throw std::invalid_argument(
                    "prepare_box_cache: 加密网格行找不到粗网格棒归属（驻留映射不一致）");
            }
            parent_pairs.emplace_back(refined_stick, parent);
        }
        ng_per_k_refined[ik] = total;
    }
    std::sort(parent_pairs.begin(), parent_pairs.end());
    {
        std::vector<std::pair<std::size_t, Int>> deduplicated;
        deduplicated.reserve(parent_pairs.size());
        for (const auto& entry : parent_pairs) {
            if (!deduplicated.empty() && deduplicated.back().first == entry.first) {
                if (deduplicated.back().second != entry.second) {
                    throw std::invalid_argument(
                        "prepare_box_cache: 同一加密网格棒的不同行归属不同粗网格棒（映射构造矛盾）");
                }
                continue;
            }
            deduplicated.push_back(entry);
        }
        parent_pairs = std::move(deduplicated);
    }
    // 加密网格并集棒表 + 划分（既有构建器；划分继承粗网格棒 owner）。
    std::size_t total_rows = 0U;
    for (const std::size_t count : ng_per_k_refined) {
        total_rows += count;
    }
    std::vector<Int> all_refined_glb;
    all_refined_glb.reserve(total_rows);
    for (const auto& list : refined_glb) {
        all_refined_glb.insert(all_refined_glb.end(), list.begin(), list.end());
    }
    std::vector<Int> refined_columns(2U * total_rows, 0);
    std::vector<std::size_t> stick_lengths(total_rows, 0U);
    std::size_t ns_union = 0U;
    const bool union_valid = calc_stick_union_table(
        all_refined_glb, ng_per_k_refined, refined_grid_span, refined_columns, stick_lengths, ns_union);
    if (!union_valid) {
        throw std::invalid_argument("prepare_box_cache: 加密网格并集棒表装配失败");
    }
    refined_columns.resize(2U * ns_union);
    stick_lengths.resize(ns_union);
    std::vector<Int> parent_stick(ns_union, -1);
    for (std::size_t istick = 0; istick < ns_union; ++istick) {
        const std::size_t global_stick =
            static_cast<std::size_t>(refined_columns[2U * istick]) * refined_y +
            static_cast<std::size_t>(refined_columns[2U * istick + 1U]);
        const auto found =
            std::lower_bound(parent_pairs.begin(), parent_pairs.end(), global_stick,
                             [](const auto& entry, std::size_t value) {
                                 return entry.first < value;
                             });
        if (found == parent_pairs.end() || found->first != global_stick) {
            throw std::invalid_argument(
                "prepare_box_cache: 加密网格并集棒缺粗网格归属（驻留映射不一致）");
        }
        parent_stick[istick] = found->second;
    }
    FftGridRankPartition refined_part = build_fft_partition_inherit(
        stick_lengths, parent_stick, part_wave_, refined_z, static_cast<std::size_t>(nrank),
        static_cast<std::size_t>(rank));
    // ADR-0079 D3：校验工作区先按本次 refined 划分定尺（本地构造，提交时才换槽）。
    std::vector<std::size_t> refined_counts(static_cast<std::size_t>(nrank), 0U);
    if (!is_fft_partition_valid(refined_part, refined_counts)) {
        throw std::invalid_argument("prepare_box_cache: 加密网格 FFT 划分非法");
    }
    std::vector<std::size_t> refined_locals(refined_part.ns_local, 0U);
    std::vector<char> refined_taken(refined_x * refined_y, 0);
    std::vector<PlanewaveParallelMapping> maps_ref;
    maps_ref.reserve(nk_);
    for (std::size_t ik = 0; ik < nk_; ++ik) {
        maps_ref.push_back(build_single_k_mapping(refined_glb[ik], refined_miller[ik],
                                                  refined_columns, refined_part, refined_grid_span));
        // 行对齐保证：加密网格本地行序须与粗网格 map_wave(ik) 逐行同序号（同 Miller 三元组），
        // 从而 act 期可直接把本地 ψ 系数喂给加密网格 FFT 核（零重分布）。
        if (maps_ref[ik].ngmax != maps_wave_[ik].ngmax ||
            maps_ref[ik].g_miller_index != maps_wave_[ik].g_miller_index) {
            throw std::invalid_argument(
                "prepare_box_cache: 加密网格本地行序与粗网格不一致（无法零重分布喂 FFT）");
        }
    }
    const std::size_t slab_count = refined_part.nplane_local * refined_x * refined_y;
    const std::size_t stick_count = refined_part.ns_local * refined_z;
    const std::size_t scratch_count = fft_transpose_scratch_count(refined_part, refined_z);
    Buffer<Complex> slab(slab_count);
    Buffer<Complex> stick(stick_count);
    Buffer<Complex> send(scratch_count);
    Buffer<Complex> recv(scratch_count);
    Buffer<fftw_plan> plans(FFT_PLAN_COUNT);
    make_fft_plans(refined_x, refined_y, refined_z, refined_part.nplane_local, refined_part.ns_local, slab, stick, plans);
    // 提交（全部成功后才换槽；旧 plan 先销毁再换缓冲）。
    destroy_fft_plans(plans_refined_);
    part_refined_ = std::move(refined_part);
    maps_refined_ = std::move(maps_ref);
    stick_columns_refined_ = std::move(refined_columns);
    validate_taken_refined_ = std::move(refined_taken);
    validate_locals_refined_ = std::move(refined_locals);
    validate_counts_refined_ = std::move(refined_counts);
    slab_work_refined_ = std::move(slab);
    stick_work_refined_ = std::move(stick);
    send_buf_refined_ = std::move(send);
    recv_buf_refined_ = std::move(recv);
    plans_refined_ = std::move(plans);
    refined_fft_refine_ = refine;
    refined_fft_bytes_ =
        static_cast<std::uint64_t>((slab_count + stick_count + 2U * scratch_count) * sizeof(Complex) +
                                   FFT_PLAN_COUNT * sizeof(fftw_plan));
    refined_fft_ready_ = true;
    refined_fft_build_count_ += 1U;
}

bool CpuCalculationContext::refined_fft_ready() const noexcept {
    return refined_fft_ready_;
}

std::size_t CpuCalculationContext::refined_fft_refine() const noexcept {
    return refined_fft_refine_;
}

std::uint64_t CpuCalculationContext::refined_fft_build_count() const noexcept {
    return refined_fft_build_count_;
}

std::uint64_t CpuCalculationContext::refined_fft_bytes() const noexcept {
    return refined_fft_bytes_;
}

const FftGridRankPartition& CpuCalculationContext::partition_refined() const noexcept {
    assert(refined_fft_ready_ && "partition_refined 须先建立加密网格 FFT 槽");
    return part_refined_;
}

const PlanewaveParallelMapping& CpuCalculationContext::map_refined(std::size_t ik) const noexcept {
    assert(refined_fft_ready_ && ik < maps_refined_.size() && "map_refined 下标越界或槽未就绪");
    return maps_refined_[ik];
}

std::span<const Int> CpuCalculationContext::stick_columns_refined() const noexcept {
    return std::span<const Int>(stick_columns_refined_.data(), stick_columns_refined_.size());
}

Buffer<Complex>& CpuCalculationContext::slab_work_refined() noexcept {
    assert(refined_fft_ready_ && "slab_work_refined 须先建立加密网格 FFT 槽");
    return slab_work_refined_;
}

Buffer<Complex>& CpuCalculationContext::stick_work_refined() noexcept {
    assert(refined_fft_ready_ && "stick_work_refined 须先建立加密网格 FFT 槽");
    return stick_work_refined_;
}

Buffer<Complex>& CpuCalculationContext::send_buf_refined() noexcept {
    assert(refined_fft_ready_ && "send_buf_refined 须先建立加密网格 FFT 槽");
    return send_buf_refined_;
}

Buffer<Complex>& CpuCalculationContext::recv_buf_refined() noexcept {
    assert(refined_fft_ready_ && "recv_buf_refined 须先建立加密网格 FFT 槽");
    return recv_buf_refined_;
}

const Buffer<fftw_plan>& CpuCalculationContext::plans_refined() const noexcept {
    assert(refined_fft_ready_ && "plans_refined 须先建立加密网格 FFT 槽");
    return plans_refined_;
}

std::span<char> CpuCalculationContext::validate_taken_refined() noexcept {
    assert(refined_fft_ready_ && "validate_taken_refined 须先建立加密网格 FFT 槽");
    return std::span<char>(validate_taken_refined_.data(), validate_taken_refined_.size());
}

std::span<std::size_t> CpuCalculationContext::validate_locals_refined() noexcept {
    assert(refined_fft_ready_ && "validate_locals_refined 须先建立加密网格 FFT 槽");
    return std::span<std::size_t>(validate_locals_refined_.data(), validate_locals_refined_.size());
}

std::span<std::size_t> CpuCalculationContext::validate_counts_refined() noexcept {
    assert(refined_fft_ready_ && "validate_counts_refined 须先建立加密网格 FFT 槽");
    return std::span<std::size_t>(validate_counts_refined_.data(), validate_counts_refined_.size());
}

void CpuCalculationContext::upload_grid_to_spherical(
    std::span<const Complex> grid_values, std::size_t nbands,
    std::span<Complex> box_values) {
    if (!boxes_ready_ || !box_table_ready_ || !box_spherical_ready_ ||
        spherical_stencil_points_ == 0U) {
        throw std::invalid_argument(
            "upload_grid_to_spherical 须先 prepare_box_cache 且球格点已 setup"
            "（setup + allocate_boxes(…, spherical_radial_order, spherical_angular_order) + "
            "init_box_cache 之后）");
    }
    if (spherical_upload_weights_.size() !=
            SPHERICAL_WEIGHTS * spherical_stencil_points_ ||
        spherical_upload_offsets_long_.size() !=
            SPHERICAL_BASES * spherical_stencil_points_) {
        throw std::invalid_argument(
            "upload_grid_to_spherical: 球格点紧凑 stencil 驻留表长须为 24·S / 3·S（缓存损坏？）");
    }
    const std::array<std::size_t, 3> shape = stencil_grid_shape();
    const std::span<const double> weights(spherical_upload_weights_.data(),
                                          spherical_upload_weights_.size());
    const std::span<const std::int64_t> offsets(spherical_upload_offsets_long_.data(),
                                                spherical_upload_offsets_long_.size());
    adm::points_compact_gather(weights, offsets, {}, spherical_stencil_points_,
                               shape[0], shape[1], shape[2], grid_values, nbands, box_values);
}

// ---- wave-21/E4：球格点求积表驻留槽（单一 owner；Buffer 槽定尺 + 拷贝，内容由 setup 下推）----

void CpuCalculationContext::prepare_box_spherical(std::span<const double> points,
                                                  std::span<const double> weights) {
    assert(setup_done_ && "prepare_box_spherical 须在 setup 之后");
    if (points.size() % 3U != 0U) {
        throw std::invalid_argument("prepare_box_spherical: points 须为 (npoint, 3) 展平（3 的倍数）");
    }
    const std::size_t npoint = points.size() / 3U;
    if (npoint == 0U) {
        throw std::invalid_argument("prepare_box_spherical: 至少 1 个球格点");
    }
    if (weights.size() != npoint) {
        throw std::invalid_argument("prepare_box_spherical: weights 长度 " +
                                    std::to_string(weights.size()) + " 须等于球格点数 " +
                                    std::to_string(npoint));
    }
    if (npoint > BOX_GEOMETRY_LIMIT) {
        throw std::invalid_argument("prepare_box_spherical: 球格点总数 " + std::to_string(npoint) +
                                    " 超出上界 " + std::to_string(BOX_GEOMETRY_LIMIT));
    }
    // 整表校验通过后再换槽位（失败路径保留旧内容，重入语义干净）。
    Buffer<double> point_buffer(points.size());
    Buffer<double> weight_buffer(weights.size());
    std::copy(points.begin(), points.end(), point_buffer.data());
    std::copy(weights.begin(), weights.end(), weight_buffer.data());
    box_spherical_points_ = std::move(point_buffer);
    box_spherical_weights_ = std::move(weight_buffer);
    box_spherical_ready_ = true;
}

bool CpuCalculationContext::box_spherical_ready() const noexcept {
    return box_spherical_ready_;
}

std::span<double> CpuCalculationContext::box_spherical_points() noexcept {
    assert(box_spherical_ready_ && "box_spherical_points 须先 prepare_box_spherical");
    return std::span<double>(box_spherical_points_.data(), box_spherical_points_.size());
}

std::span<double> CpuCalculationContext::box_spherical_weights() noexcept {
    assert(box_spherical_ready_ && "box_spherical_weights 须先 prepare_box_spherical");
    return std::span<double>(box_spherical_weights_.data(), box_spherical_weights_.size());
}

// ---- wave-22/B2b（ADR-0064 D6.4）：psinkr 惰性驻留块（当前 (ik, iband) 的实空间 ψ）----------
// 惰性：标签 (ik, iband, wfc_version) 相同且就绪 ⇒ 零 iFFT；否则重算（消费既有
// `fft_g_to_grid` + wave 划分，禁第二套 FFT/scatter）。布局 = density 实空间 slab（与
// rho_grid/potential_grid 共格）；数值不除 √volume（与 fft_g_to_grid 同口径）。

std::uint64_t CpuCalculationContext::ensure_psinkr(std::size_t ik, std::size_t iband,
                                                   std::uint64_t wfc_version) {
    assert(setup_done_ && "ensure_psinkr 须在 setup 之后");
    assert(eigensolve_ready_ && "ensure_psinkr 须先 prepare_eigensolve");
    assert(ik < nk_ && iband < nband_ && "ensure_psinkr 的 ik/iband 越界");
    if (psinkr_ready_ && psinkr_ik_ == ik && psinkr_iband_ == iband &&
        psinkr_version_ == wfc_version) {
        return psinkr_refresh_count_; // 同标签 ⇒ 零 iFFT（计量硬门）
    }
    const std::size_t ng_w = maps_wave_[ik].ngmax;
    const std::span<Complex> front = wfc(ik);
    assert(front.size() == nband_ * ng_w && "wfc(ik) 尺寸须为 nband×ng_w(ik)");
    const std::span<const Complex> band(front.data() + iband * ng_w, ng_w);
    const std::span<Complex> target(psinkr_.data(), psinkr_.size());
    fft_g_to_grid(cd_, part_wave_, maps_wave_[ik], ngrid_x_, ngrid_y_, ngrid_z_,
                  stick_columns_wave_, band, target, slab_work_, stick_work_wave_, send_buf_,
                  recv_buf_, plans_wave_, validate_taken_wave(), validate_locals_wave(),
                  validate_counts_wave());
    psinkr_ik_ = ik;
    psinkr_iband_ = iband;
    psinkr_version_ = wfc_version;
    psinkr_ready_ = true;
    ++psinkr_refresh_count_;
    return psinkr_refresh_count_;
}

std::uint64_t CpuCalculationContext::commit_psinkr(std::size_t ik, std::size_t iband,
                                                   std::uint64_t wfc_version,
                                                   std::span<const std::complex<double>> values) {
    assert(setup_done_ && "commit_psinkr 须在 setup 之后");
    assert(eigensolve_ready_ && "commit_psinkr 须先 prepare_eigensolve");
    assert(ik < nk_ && iband < nband_ && "commit_psinkr 的 ik/iband 越界");
    if (values.size() != psinkr_.size()) {
        throw std::invalid_argument("commit_psinkr: values 长(" + std::to_string(values.size()) +
                                    ")须等于 psinkr 槽长(" + std::to_string(psinkr_.size()) + ")");
    }
    if (!values.empty()) {
        std::copy(values.begin(), values.end(), psinkr_.data());
    }
    psinkr_ik_ = ik;
    psinkr_iband_ = iband;
    psinkr_version_ = wfc_version;
    psinkr_ready_ = true;
    ++psinkr_refresh_count_;
    return psinkr_refresh_count_;
}

void CpuCalculationContext::invalidate_psinkr() noexcept {
    psinkr_ready_ = false;
    psinkr_ik_ = 0U;
    psinkr_iband_ = 0U;
    psinkr_version_ = 0U;
}

bool CpuCalculationContext::psinkr_ready() const noexcept {
    return psinkr_ready_;
}

std::uint64_t CpuCalculationContext::psinkr_refresh_count() const noexcept {
    return psinkr_refresh_count_;
}

std::span<Complex> CpuCalculationContext::psinkr() noexcept {
    assert(psinkr_ready_ && "psinkr 须先 ensure_psinkr/commit_psinkr");
    return std::span<Complex>(psinkr_.data(), psinkr_.size());
}

std::span<const Complex> CpuCalculationContext::psinkr() const noexcept {
    assert(psinkr_ready_ && "psinkr 须先 ensure_psinkr/commit_psinkr");
    return std::span<const Complex>(psinkr_.data(), psinkr_.size());
}

// ---- wave-22/B6b-2：wfc 版本镜像 + 盒路径自行 iFFT 计数 --------------------------------

std::uint64_t CpuCalculationContext::wfc_version(std::size_t ik) const noexcept {
    return ik < wfc_versions_.size() ? wfc_versions_[ik] : 0U;
}

void CpuCalculationContext::note_wfc_write(std::size_t ik) noexcept {
    if (ik < wfc_versions_.size()) {
        ++wfc_versions_[ik];
    }
}

std::uint64_t CpuCalculationContext::box_fft_count() const noexcept {
    return box_fft_count_;
}

void CpuCalculationContext::note_box_fft() noexcept {
    ++box_fft_count_;
}

// ---- wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：长程局域势 G 表 vloc_lr_g（setup 驻留）----
// V_lr(G) = vloc_g(G) − Σ_κ S_κ(G)·v̂_sr,κ(|G|)：S_κ 消费既有 `calc_structure_factor`
// （逐物种原子子集、单位权重；与 Python `_vloc_from_tables` 同式），v̂_sr 消费 S1 v_sr
// 样条的 `calc_short_radial_fourier` 求积。逐行 pointwise、固定求和序 ⇒ 与 rank 数逐位无关。

std::uint64_t CpuCalculationContext::prepare_vloc_lr(
    std::uint64_t key, const VlocLrSpec& spec, std::span<const double> z_valence_by_species,
    std::span<const double> mask_rc_by_species,
    std::span<const std::span<const double>> mask_nodes,
    std::span<const std::span<const double>> mask_values,
    std::span<const std::span<const double>> local_nodes,
    std::span<const std::span<const double>> local_values) {
    assert(setup_done_ && "prepare_vloc_lr 须在 setup 之后");
    assert(potential_ready_ && "prepare_vloc_lr 须先 prepare_potential（vloc_g 槽）");
    assert(forces_ready_ && "prepare_vloc_lr 须先 prepare_forces（positions 槽）");
    const std::size_t nspecies = nspecies_forces_;
    if (nspecies < 1U || forces_species_index_.size() != natom_forces_) {
        throw std::invalid_argument(
            "prepare_vloc_lr: 逐原子物种号表长(" + std::to_string(forces_species_index_.size()) +
            ")须等于原子数(" + std::to_string(natom_forces_) + ")（须先 prepare_forces）");
    }
    const bool use_box = box_cache_ready();
    std::vector<std::int32_t> species_of_atom;
    species_of_atom.reserve(natom_forces_);
    if (use_box) {
        if (box_species_.size() != natom_forces_) {
            throw std::invalid_argument(
                "prepare_vloc_lr: 盒逐原子物种号表长(" + std::to_string(box_species_.size()) +
                ")须等于原子数(" + std::to_string(natom_forces_) + ")");
        }
        for (const std::uint32_t label : box_species_) {
            species_of_atom.push_back(static_cast<std::int32_t>(label));
        }
    } else {
        species_of_atom.assign(forces_species_index_.begin(), forces_species_index_.end());
    }
    if (vloc_lr_ready_ && vloc_lr_key_ == key) {
        return vloc_lr_build_count_; // 同 key ⇒ 同值不重算（计量硬门）
    }
    const bool mask_method = spec.method == "mask";
    if (!mask_method && spec.method != "erf") {
        throw std::invalid_argument(
            "prepare_vloc_lr: 非法 method（收到 \"" + spec.method +
            "\"；合法取值 \"mask\" / \"erf\"；\"erfc\" 是 \"erf\" 的别名，须在入口归一为 \"erf\"）");
    }
    if (!std::isfinite(spec.sr_dr) || spec.sr_dr <= 0.0) {
        throw std::invalid_argument("prepare_vloc_lr: sr_dr 须为有限正数（Bohr）");
    }
    // ---- 逐物种 v_sr 样条/节点/截断：盒 S1 复用（同一对象）或统一构建器现场建本地样条 ----
    std::vector<CubicSpline1D> local_splines;
    std::vector<std::vector<double>> radial_nodes(nspecies);
    std::vector<std::vector<double>> radial_values(nspecies);
    std::vector<double> radial_cutoffs(nspecies, 0.0);
    if (spec.reuse_box_short) {
        if (!use_box || !mask_method) {
            throw std::invalid_argument(
                "prepare_vloc_lr: reuse_box_short 只适用于已 prepare_box_cache 的 "
                "method=\"mask\"（盒 S1 v_sr 是 mask 方法）");
        }
        if (box_short_splines_.size() != nspecies || box_short_nodes_.size() != nspecies ||
            box_short_node_values_.size() != nspecies || box_rc_.size() != nspecies) {
            throw std::invalid_argument(
                "prepare_vloc_lr: 盒 S1 v_sr 节点/截断槽不完整（须重 prepare_box_cache）");
        }
        for (std::size_t kappa = 0U; kappa < nspecies; ++kappa) {
            const std::span<double> nodes_span(box_short_nodes_[kappa].data(),
                                               box_short_nodes_[kappa].size());
            const std::span<double> values_span(box_short_node_values_[kappa].data(),
                                                box_short_node_values_[kappa].size());
            radial_nodes[kappa].assign(nodes_span.begin(), nodes_span.end());
            radial_values[kappa].assign(values_span.begin(), values_span.end());
            if (radial_nodes[kappa].size() != box_short_splines_[kappa].node_count()) {
                throw std::invalid_argument(
                    "prepare_vloc_lr: 盒 S1 v_sr 节点表长与样条节点数不符（物种 " +
                    std::to_string(kappa) + "）");
            }
            radial_cutoffs[kappa] = box_rc_[kappa];
        }
    } else {
        if (mask_method) {
            if (mask_rc_by_species.size() != nspecies || mask_nodes.size() != nspecies ||
                mask_values.size() != nspecies) {
                throw std::invalid_argument(
                    "prepare_vloc_lr: method=\"mask\" 须给逐物种 mask_rc_by_species / "
                    "mask_nodes / mask_values（长 = 物种数 " +
                    std::to_string(nspecies) + "）");
            }
        } else {
            if (z_valence_by_species.size() != nspecies) {
                throw std::invalid_argument(
                    "prepare_vloc_lr: method=\"erf\" 须给逐物种 z_valence_by_species（长 = 物种数 " +
                    std::to_string(nspecies) + "）");
            }
            if (!std::isfinite(spec.beta_er) || spec.beta_er <= 0.0) {
                throw std::invalid_argument("prepare_vloc_lr: beta_er 须为有限正数（Bohr⁻¹）");
            }
            if (!std::isfinite(spec.rmax_sr) || spec.rmax_sr <= 0.0) {
                throw std::invalid_argument("prepare_vloc_lr: rmax_sr 须为有限正数（Bohr）");
            }
        }
        const bool explicit_local = !local_nodes.empty() && !local_values.empty();
        if (!explicit_local && !pwproj_ready()) {
            throw std::invalid_argument(
                "prepare_vloc_lr: 非盒/本地 v_sr 构建需要逐物种 V_loc 径向表（local_nodes / "
                "local_values）或已备的 pwproj_grid_radius + stress_local_radial "
                "（先 init_pwproj_tables / 填 V_loc 槽）");
        }
        if (explicit_local && (local_nodes.size() != nspecies || local_values.size() != nspecies)) {
            throw std::invalid_argument(
                "prepare_vloc_lr: local_nodes / local_values 逐物种项数须等于物种数(" +
                std::to_string(nspecies) + ")");
        }
        local_splines.reserve(nspecies);
        for (std::size_t kappa = 0U; kappa < nspecies; ++kappa) {
            std::span<const double> grid{};
            std::span<const double> local{};
            if (explicit_local) {
                grid = local_nodes[kappa];
                local = local_values[kappa];
            } else {
                const std::span<double> grid_span = pwproj_grid_radius(kappa);
                const std::span<double> local_dest = stress_local_radial(kappa);
                grid = std::span<const double>(grid_span.data(), grid_span.size());
                local = std::span<const double>(local_dest.data(), local_dest.size());
            }
            ShortRadialSpec radial_spec;
            radial_spec.method = spec.method;
            radial_spec.sr_dr = spec.sr_dr;
            radial_spec.beta_er = spec.beta_er;
            radial_spec.rmax_sr = spec.rmax_sr;
            radial_spec.tol_boundary = mask_method ? spec.tol_mask_boundary : spec.tol_sr_boundary;
            if (mask_method) {
                radial_spec.rc_mask = mask_rc_by_species[kappa];
            } else {
                radial_spec.z_valence = z_valence_by_species[kappa];
            }
            ShortRadialResult radial = build_short_radial_spline(
                grid, std::span<const double>(local.data(), local.size()),
                mask_method ? mask_nodes[kappa] : std::span<const double>(),
                mask_method ? mask_values[kappa] : std::span<const double>(), radial_spec);
            radial_nodes[kappa] = std::move(radial.nodes);
            radial_values[kappa] = std::move(radial.values);
            radial_cutoffs[kappa] = radial.cutoff_radius;
            local_splines.push_back(std::move(radial.spline));
        }
    }
    const std::vector<CubicSpline1D>& radial_splines =
        spec.reuse_box_short ? box_short_splines_ : local_splines;
    const std::size_t ng = ng_local_density_;
    const std::span<const double, 9U> reciprocal(reciprocal_.data(), 9U);
    std::vector<double> g_cart(3U * ng, 0.0);
    std::vector<double> g_squared(ng, 0.0);
    std::vector<double> kinetic(ng, 0.0);
    // 消费既有 G 装配核（唯一实现；禁第二套 Miller→G 换算）。
    calc_g_squared_kinetic(map_density_, reciprocal, g_cart, g_squared, kinetic);
    std::vector<double> q_row(ng, 0.0);
    for (std::size_t row = 0U; row < ng; ++row) {
        q_row[row] = std::sqrt(g_squared[row]);
    }
    // 本地 |G| 去重（同值只求积一次；值本身与去重/rank 划分无关）。
    std::vector<double> q_unique(q_row);
    std::sort(q_unique.begin(), q_unique.end());
    q_unique.erase(std::unique(q_unique.begin(), q_unique.end()), q_unique.end());
    std::vector<std::size_t> q_index(ng, 0U);
    for (std::size_t row = 0U; row < ng; ++row) {
        q_index[row] = static_cast<std::size_t>(
            std::lower_bound(q_unique.begin(), q_unique.end(), q_row[row]) - q_unique.begin());
    }
    std::vector<Complex> correction(ng, Complex(0.0, 0.0));
    std::vector<Complex> structure_factor(ng, Complex(0.0, 0.0));
    std::vector<double> species_positions;
    std::vector<double> radial_fourier(q_unique.size(), 0.0);
    const std::span<double> positions_span = positions();
    for (std::size_t kappa = 0U; kappa < nspecies; ++kappa) {
        species_positions.clear();
        for (std::size_t atom = 0U; atom < natom_forces_; ++atom) {
            if (static_cast<std::size_t>(species_of_atom[atom]) != kappa) {
                continue;
            }
            species_positions.push_back(positions_span[3U * atom]);
            species_positions.push_back(positions_span[3U * atom + 1U]);
            species_positions.push_back(positions_span[3U * atom + 2U]);
        }
        if (species_positions.empty()) {
            continue;
        }
        // S_κ(G) = Σ_{a∈κ} e^{−iG·τ_a}（既有唯一结构因子核，单位权重）。
        calc_structure_factor(g_cart, species_positions, structure_factor);
        // v̂_sr 来自本次选定的 v_sr 样条（与盒短程表同一对象或同一统一构建器产物），
        // 节点 = 该样条的均匀 sr 节点表、上界 = 该方法的截断半径。
        calc_short_radial_fourier(radial_splines[kappa], radial_nodes[kappa],
                                  radial_cutoffs[kappa], q_unique, radial_fourier);
        // G 空间系数归一化口径（与 vloc_g 一致：V(G) = (1/Ω)∫V(r)e^{−iG·r}d³r）⇒ v̂_sr 除 Ω。
        const double inverse_volume = 1.0 / volume_;
        for (std::size_t value_index = 0U; value_index < radial_fourier.size(); ++value_index) {
            radial_fourier[value_index] *= inverse_volume;
        }
        for (std::size_t row = 0U; row < ng; ++row) {
            correction[row] += structure_factor[row] * radial_fourier[q_index[row]];
        }
    }
    const std::span<const Complex> vloc = vloc_g();
    assert(vloc.size() == ng && "vloc_g 槽长须等于 density G 行数");
    for (std::size_t row = 0U; row < ng; ++row) {
        vloc_lr_g_.data()[row] = vloc[row] - correction[row];
    }
    // 显式读回槽（KB 级小表）：本次实际消费的逐物种 v_sr 径向表 + 截断半径。
    vloc_sr_nodes_.clear();
    vloc_sr_values_.clear();
    vloc_sr_nodes_.reserve(nspecies);
    vloc_sr_values_.reserve(nspecies);
    for (std::size_t kappa = 0U; kappa < nspecies; ++kappa) {
        vloc_sr_nodes_.emplace_back(radial_nodes[kappa].size());
        std::copy(radial_nodes[kappa].begin(), radial_nodes[kappa].end(),
                  vloc_sr_nodes_.back().data());
        vloc_sr_values_.emplace_back(radial_values[kappa].size());
        std::copy(radial_values[kappa].begin(), radial_values[kappa].end(),
                  vloc_sr_values_.back().data());
    }
    vloc_sr_cutoffs_ = Buffer<double>(nspecies);
    std::copy(radial_cutoffs.begin(), radial_cutoffs.end(), vloc_sr_cutoffs_.data());
    vloc_lr_key_ = key;
    vloc_lr_ready_ = true;
    ++vloc_lr_build_count_;
    return vloc_lr_build_count_;
}

std::size_t CpuCalculationContext::vloc_sr_nspecies() const noexcept {
    return vloc_sr_nodes_.size();
}

std::span<double> CpuCalculationContext::vloc_sr_radial_nodes(std::size_t kappa) {
    assert(vloc_lr_ready_ && "vloc_sr_radial_nodes 须先 prepare_vloc_lr");
    assert(kappa < vloc_sr_nodes_.size() && "vloc_sr_radial_nodes 的 kappa 越界");
    return std::span<double>(vloc_sr_nodes_[kappa].data(), vloc_sr_nodes_[kappa].size());
}

std::span<double> CpuCalculationContext::vloc_sr_radial_values(std::size_t kappa) {
    assert(vloc_lr_ready_ && "vloc_sr_radial_values 须先 prepare_vloc_lr");
    assert(kappa < vloc_sr_values_.size() && "vloc_sr_radial_values 的 kappa 越界");
    return std::span<double>(vloc_sr_values_[kappa].data(), vloc_sr_values_[kappa].size());
}

std::span<double> CpuCalculationContext::vloc_sr_cutoffs() {
    assert(vloc_lr_ready_ && "vloc_sr_cutoffs 须先 prepare_vloc_lr");
    return std::span<double>(vloc_sr_cutoffs_.data(), vloc_sr_cutoffs_.size());
}

bool CpuCalculationContext::vloc_lr_ready() const noexcept {
    return vloc_lr_ready_;
}

std::uint64_t CpuCalculationContext::vloc_lr_build_count() const noexcept {
    return vloc_lr_build_count_;
}

std::span<Complex> CpuCalculationContext::vloc_lr_g() noexcept {
    assert(potential_ready_ && "vloc_lr_g 须先 prepare_potential");
    assert(vloc_lr_ready_ && "vloc_lr_g 须先 prepare_vloc_lr");
    return std::span<Complex>(vloc_lr_g_.data(), vloc_lr_g_.size());
}

std::span<const Complex> CpuCalculationContext::vloc_lr_g() const noexcept {
    assert(potential_ready_ && "vloc_lr_g 须先 prepare_potential");
    assert(vloc_lr_ready_ && "vloc_lr_g 须先 prepare_vloc_lr");
    return std::span<const Complex>(vloc_lr_g_.data(), vloc_lr_g_.size());
}

// ---- wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 驻留句柄与 act 原语 ----------

void CpuCalculationContext::invalidate_box_transforms() noexcept {
    box_fft_.reset();
    box_spectral_.reset();
    box_fft_ready_ = false;
    box_spectral_ready_ = false;
    box_fft_key_ = 0U;
    box_spectral_key_ = 0U;
    box_spectral_kernel_width_ = 0U;
    box_fft_plan_bytes_ = 0U;
    box_spectral_window_bytes_ = 0U;
    box_spectral_plan_bytes_ = 0U;
    std::vector<std::size_t>().swap(box_spectral_padded_shapes_);
    std::vector<double>().swap(box_fft_shape_signature_);
    std::vector<std::size_t>().swap(box_fft_offset_signature_);
    std::vector<double>().swap(box_spectral_origin_signature_);
    std::vector<double>().swap(box_spectral_spacing_signature_);
    std::vector<double>().swap(box_spectral_shape_signature_);
    std::vector<std::size_t>().swap(box_spectral_offset_signature_);
}

BoxGridSpec CpuCalculationContext::resident_box_geometry() const {
    assert(boxes_ready_ && "resident_box_geometry 须先 prepare_boxes");
    BoxGridSpec spec;
    spec.origin = std::span<const double>(box_grid_origin_.data(), box_grid_origin_.size());
    spec.spacing = std::span<const double>(box_grid_spacing_.data(), box_grid_spacing_.size());
    spec.shape = std::span<const double>(box_grid_shape_.data(), box_grid_shape_.size());
    spec.offsets = std::span<const std::size_t>(box_grid_offsets_.data(), box_grid_offsets_.size());
    return spec;
}

// wave-23/C2（F3c）：BoxFft plan 的真实输入只有盒格点尺寸（+ offsets = prod(shape) 前缀和，
// 由 parse_box_grids 校验一致）——`build_box_plan(size_x,size_y,size_z,…)` 不读 origin/spacing，
// `check_box_against_detail`/`check_batch_grids` 也只比 offsets+shape。故就绪位按「驻留
// shape/offsets 是否与建 plan 时一致」自校验（单维分派，D10 无布尔 stale 旗标）：只改
// origin/spacing 不失效。
bool CpuCalculationContext::box_fft_signature_matches() const noexcept {
    if (!boxes_ready_) {
        return false;
    }
    return box_grid_shape_.size() == box_fft_shape_signature_.size() &&
           std::equal(box_grid_shape_.data(), box_grid_shape_.data() + box_grid_shape_.size(),
                      box_fft_shape_signature_.begin()) &&
           box_grid_offsets_ == box_fft_offset_signature_;
}

// wave-23/C2（F3c）：BoxSpectral 的真实输入 =（origin‖spacing‖shape‖offsets + kernel_width）：
// 窗表只依赖 kernel_width、去卷积/padded 索引只依赖 shape（静态证明见任务卡），但
// `shifted_origin = origin + (shape//2)·spacing` 与 `spacings_flat` 在 act 相位/频率换算里被读，
// 且 `check_grids_match` 强制 origin/spacing 相等 ⇒ origin/spacing 是真实输入，必须计入签名。
bool CpuCalculationContext::box_spectral_signature_matches() const noexcept {
    if (!boxes_ready_) {
        return false;
    }
    return box_grid_origin_.size() == box_spectral_origin_signature_.size() &&
           std::equal(box_grid_origin_.data(), box_grid_origin_.data() + box_grid_origin_.size(),
                      box_spectral_origin_signature_.begin()) &&
           std::equal(box_grid_spacing_.data(), box_grid_spacing_.data() + box_grid_spacing_.size(),
                      box_spectral_spacing_signature_.begin()) &&
           std::equal(box_grid_shape_.data(), box_grid_shape_.data() + box_grid_shape_.size(),
                      box_spectral_shape_signature_.begin()) &&
           box_grid_offsets_ == box_spectral_offset_signature_;
}

std::pair<std::uint64_t, std::uint64_t> CpuCalculationContext::prepare_box_fft(std::uint64_t key) {
    if (!setup_done_ || !boxes_ready_) {
        throw std::invalid_argument("prepare_box_fft 须在 SETUP + PREPARE_BOXES 之后");
    }
    // 同键且驻留 shape/offsets 仍与 plan 一致 ⇒ 跳过重建（键只覆盖 plan 真实输入：盒格点尺寸）。
    if (box_fft_ready_ && box_fft_.has_value() && box_fft_key_ == key &&
        box_fft_signature_matches()) {
        return {box_fft_build_count_, box_fft_plan_bytes_};
    }
    const BoxGridSpec spec = resident_box_geometry();
    BoxFft candidate(cd_);
    candidate.prepare(spec); // 失败路径：candidate 析构，旧缓存保留
    const std::uint64_t bytes = candidate.plan_bytes();
    const std::uint64_t workers = static_cast<std::uint64_t>(candidate.worker_count());
    (void)workers;
    box_fft_.emplace(std::move(candidate));
    box_fft_ready_ = true;
    box_fft_key_ = key;
    box_fft_plan_bytes_ = bytes;
    box_fft_shape_signature_.assign(box_grid_shape_.data(),
                                    box_grid_shape_.data() + box_grid_shape_.size());
    box_fft_offset_signature_ = box_grid_offsets_;
    box_fft_build_count_ += static_cast<std::uint64_t>(boxes_count());
    return {box_fft_build_count_, box_fft_plan_bytes_};
}

bool CpuCalculationContext::box_fft_ready() const noexcept {
    return box_fft_ready_ && box_fft_.has_value() && box_fft_signature_matches();
}

std::uint64_t CpuCalculationContext::box_fft_build_count() const noexcept {
    return box_fft_build_count_;
}

std::uint64_t CpuCalculationContext::box_fft_plan_bytes() const noexcept {
    return box_fft_plan_bytes_;
}

std::size_t CpuCalculationContext::box_fft_worker_count() const noexcept {
    return box_fft_.has_value() ? box_fft_->worker_count() : 1U;
}

std::pair<std::uint64_t, std::uint64_t> CpuCalculationContext::prepare_box_spectral(
    std::size_t kernel_width, std::uint64_t key) {
    if (!setup_done_ || !boxes_ready_) {
        throw std::invalid_argument("prepare_box_spectral 须在 SETUP + PREPARE_BOXES 之后");
    }
    // 同键 + 同 kernel_width 且驻留（origin‖spacing‖shape‖offsets）仍与句柄一致 ⇒ 跳过重建。
    if (box_spectral_ready_ && box_spectral_.has_value() && box_spectral_key_ == key &&
        box_spectral_kernel_width_ == kernel_width && box_spectral_signature_matches()) {
        return {box_spectral_build_count_, box_spectral_window_bytes_};
    }
    const BoxGridSpec spec = resident_box_geometry();
    BoxSpectral candidate(cd_);
    candidate.prepare(spec, kernel_width); // 失败路径：candidate 析构，旧缓存保留
    const std::uint64_t window_bytes = candidate.window_bytes();
    const std::uint64_t plan_bytes = candidate.plan_bytes();
    std::vector<std::size_t> padded_shapes(candidate.padded_shapes().begin(),
                                           candidate.padded_shapes().end());
    box_spectral_.emplace(std::move(candidate));
    box_spectral_ready_ = true;
    box_spectral_key_ = key;
    box_spectral_kernel_width_ = kernel_width;
    box_spectral_window_bytes_ = window_bytes;
    box_spectral_plan_bytes_ = plan_bytes;
    box_spectral_padded_shapes_ = std::move(padded_shapes);
    box_spectral_origin_signature_.assign(box_grid_origin_.data(),
                                          box_grid_origin_.data() + box_grid_origin_.size());
    box_spectral_spacing_signature_.assign(box_grid_spacing_.data(),
                                           box_grid_spacing_.data() + box_grid_spacing_.size());
    box_spectral_shape_signature_.assign(box_grid_shape_.data(),
                                         box_grid_shape_.data() + box_grid_shape_.size());
    box_spectral_offset_signature_ = box_grid_offsets_;
    box_spectral_build_count_ += 1U;
    return {box_spectral_build_count_, box_spectral_window_bytes_};
}

bool CpuCalculationContext::box_spectral_ready() const noexcept {
    return box_spectral_ready_ && box_spectral_.has_value() && box_spectral_signature_matches();
}

std::uint64_t CpuCalculationContext::box_spectral_build_count() const noexcept {
    return box_spectral_build_count_;
}

std::uint64_t CpuCalculationContext::box_spectral_window_bytes() const noexcept {
    return box_spectral_window_bytes_;
}

std::uint64_t CpuCalculationContext::box_spectral_plan_bytes() const noexcept {
    return box_spectral_plan_bytes_;
}

std::size_t CpuCalculationContext::box_spectral_kernel_width() const noexcept {
    return box_spectral_kernel_width_;
}

std::span<const std::size_t> CpuCalculationContext::box_spectral_padded_shapes() const noexcept {
    return std::span<const std::size_t>(box_spectral_padded_shapes_.data(),
                                        box_spectral_padded_shapes_.size());
}

void CpuCalculationContext::box_fft_to_g(std::span<const double> values, std::size_t nbands,
                                         std::span<Complex> coeff) {
    if (!box_fft_ready_ || !box_fft_.has_value()) {
        throw std::invalid_argument("box_fft_to_g 须先 prepare_box_fft");
    }
    const BoxGridSpec spec = resident_box_geometry();
    fft_boxes_to_g<double>(*box_fft_, spec, values, nbands, coeff);
}

void CpuCalculationContext::box_fft_to_g(std::span<const Complex> values, std::size_t nbands,
                                         std::span<Complex> coeff) {
    if (!box_fft_ready_ || !box_fft_.has_value()) {
        throw std::invalid_argument("box_fft_to_g 须先 prepare_box_fft");
    }
    const BoxGridSpec spec = resident_box_geometry();
    fft_boxes_to_g<Complex>(*box_fft_, spec, values, nbands, coeff);
}

void CpuCalculationContext::box_fft_to_boxes(std::span<const Complex> coeff, std::size_t nbands,
                                               std::span<double> values) {
    if (!box_fft_ready_ || !box_fft_.has_value()) {
        throw std::invalid_argument("box_fft_to_boxes 须先 prepare_box_fft");
    }
    const BoxGridSpec spec = resident_box_geometry();
    fft_g_to_boxes<double>(*box_fft_, spec, coeff, nbands, values);
}

void CpuCalculationContext::box_fft_to_boxes(std::span<const Complex> coeff, std::size_t nbands,
                                               std::span<Complex> values) {
    if (!box_fft_ready_ || !box_fft_.has_value()) {
        throw std::invalid_argument("box_fft_to_boxes 须先 prepare_box_fft");
    }
    const BoxGridSpec spec = resident_box_geometry();
    fft_g_to_boxes<Complex>(*box_fft_, spec, coeff, nbands, values);
}

void CpuCalculationContext::box_spectral_spread(std::span<const Complex> coefficients,
                                                std::size_t nbands, std::size_t ng,
                                                std::span<const double> g_vectors,
                                                std::span<Complex> values) {
    if (!box_spectral_ready_ || !box_spectral_.has_value()) {
        throw std::invalid_argument("box_spectral_spread 须先 prepare_box_spectral");
    }
    const BoxGridSpec spec = resident_box_geometry();
    spread_g_to_boxes(*box_spectral_, spec, coefficients, nbands, ng, g_vectors, values);
}

void CpuCalculationContext::box_spectral_gather(std::span<const Complex> values, std::size_t nbands,
                                                std::size_t ng, std::span<const double> g_vectors,
                                                std::span<Complex> coefficients) {
    if (!box_spectral_ready_ || !box_spectral_.has_value()) {
        throw std::invalid_argument("box_spectral_gather 须先 prepare_box_spectral");
    }
    const BoxGridSpec spec = resident_box_geometry();
    gather_boxes_to_g(*box_spectral_, spec, values, nbands, ng, g_vectors, coefficients);
}

void CpuCalculationContext::box_spectral_gather_moment(std::span<const Complex> values,
                                                       std::size_t nbands, std::size_t ng,
                                                       std::span<const double> g_vectors,
                                                       std::span<Complex> coefficients,
                                                       std::span<Complex> box_moments) {
    if (!box_spectral_ready_ || !box_spectral_.has_value()) {
        throw std::invalid_argument("box_spectral_gather_moment 须先 prepare_box_spectral");
    }
    const BoxGridSpec spec = resident_box_geometry();
    gather_boxes_moments(*box_spectral_, spec, values, nbands, ng, g_vectors, coefficients,
                             box_moments);
}

// ---- wave-22/B4（ADR-0064 D6.2/D6.5）：耦合原语驻留派生表与 act 封装 ----

void CpuCalculationContext::clear_box_coupling_tables() noexcept {
    box_domain_plan_.reset();
    std::vector<std::int64_t>().swap(box_grid_index_);
    std::vector<std::int64_t>().swap(box_upload_offsets_long_);
    // wave-23/H47（H7）：选择阵判定表与 `box_grid_index_` **同批作废**（release_prepared /
    // invalidate_box_cache_dependents / prepare_boxes 三调用点同一清除链）。
    std::vector<std::uint8_t>().swap(box_upload_selection_);
    box_grid_refine_ = 1U;
    box_grid_node_aligned_ = false;
    // wave-23/C2（F3b）：加密网格 FFT 槽**不**在此作废——它的真实输入 =（refine s、setup 网格、
    // maps_wave_、划分），与 S2 盒几何表 / pwproj 布局无关；setup 重建 / clean 由
    // `release_prepared` 显式作废，refine 变更由 `build_refined_fft_slot` 的键比对处理
    // （计数器单调保留）。
}

const std::shared_ptr<BoxDomainPlan>& CpuCalculationContext::box_domain_plan() const noexcept {
    return box_domain_plan_;
}

std::shared_ptr<BoxDomainPlan>& CpuCalculationContext::mutable_box_domain_plan() noexcept {
    return box_domain_plan_;
}

std::array<std::uint64_t, 10>& CpuCalculationContext::mutable_box_domain_stats() noexcept {
    return box_domain_stats_local_;
}

void CpuCalculationContext::reset_box_domain_stats() noexcept {
    box_domain_stats_local_.fill(0U);
}

void CpuCalculationContext::record_uniform_owned(std::uint64_t count) noexcept {
    box_domain_owned_uniform_ = count;
}

// wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集紧凑 stencil token 槽（每会话 context 独立）。
std::map<std::uint64_t, std::shared_ptr<BoxDomainPlan>>&
CpuCalculationContext::point_stencil_plans() noexcept {
    return point_stencil_plans_;
}

std::uint64_t& CpuCalculationContext::mutable_point_stencil_seed() noexcept {
    return point_stencil_seed_;
}

std::array<std::uint64_t, 10> CpuCalculationContext::box_domain_stats() const {
    const CommunicationDomain& cd = comm();
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    std::array<std::uint64_t, 10> sum{};
    allreduce(cd, box_domain_stats_local_.data(), sum.data(), 10U);
    const std::uint64_t owned_local = box_domain_owned_uniform_;
    std::uint64_t owned_total = 0U;
    allreduce(cd, &owned_local, &owned_total, 1U);
    std::uint64_t lowest_owned = owned_local;
    std::uint64_t highest_owned = owned_local;
#ifdef ADM_HAS_MPI
    if (nrank > 1U) {
        MPI_Allreduce(&owned_local, &lowest_owned, 1, MPI_UINT64_T, MPI_MIN, cd.handle());
        MPI_Allreduce(&owned_local, &highest_owned, 1, MPI_UINT64_T, MPI_MAX, cd.handle());
    }
#endif
    std::array<std::uint64_t, 10> out{};
    out[0] = sum[0] / nrank;
    out[1] = owned_total;
    out[2] = sum[2];
    out[3] = sum[3] / nrank;
    out[4] = sum[4] / nrank;
    out[5] = sum[5];
    out[6] = sum[6];
    out[7] = lowest_owned;
    out[8] = highest_owned;
    out[9] = owned_total / nrank;
    return out;
}

std::size_t CpuCalculationContext::box_grid_refine() const noexcept {
    return box_grid_refine_;
}

bool CpuCalculationContext::box_grid_node_aligned() const noexcept {
    return box_grid_node_aligned_;
}

std::span<const std::int64_t> CpuCalculationContext::box_grid_index() const noexcept {
    return std::span<const std::int64_t>(box_grid_index_.data(), box_grid_index_.size());
}

std::size_t CpuCalculationContext::box_upload_selection_bytes() const noexcept {
    return box_upload_selection_.size() * sizeof(std::uint8_t);
}

std::size_t CpuCalculationContext::stencil_grid_points() const noexcept {
    return (box_grid_refine_ * ngrid_x_) * (box_grid_refine_ * ngrid_y_) *
           (box_grid_refine_ * ngrid_z_);
}

std::array<std::size_t, 3> CpuCalculationContext::stencil_grid_shape() const noexcept {
    return {box_grid_refine_ * ngrid_x_, box_grid_refine_ * ngrid_y_,
            box_grid_refine_ * ngrid_z_};
}

void CpuCalculationContext::gather_boxes_from_grid(std::span<const Complex> grid_values,
                                                   std::size_t nbands,
                                                   std::span<Complex> box_values) {
    if (!boxes_ready_ || !box_table_ready_) {
        throw std::invalid_argument(
            "gather_boxes_from_grid 须先 prepare_box_cache（setup + allocate_boxes + "
            "init_box_cache 之后）");
    }
    if (!box_grid_node_aligned_) {
        throw std::invalid_argument(
            "gather_boxes_from_grid: 盒点未与网格节点对齐（grid_gather/grid_refine 需公度节点几何；"
            "请用 spline 或 box_nufft 上盒路线）");
    }
    const std::size_t grid_points = stencil_grid_points();
    const std::size_t total_points = box_grid_index_.size();
    if (grid_values.size() != nbands * grid_points ||
        box_values.size() != nbands * total_points) {
        throw std::invalid_argument(
            "gather_boxes_from_grid: grid_values/box_values 长度不符（须为 nbands·prod(grid_shape) / "
            "nbands·Σnb）");
    }
    for (const std::int64_t index : box_grid_index_) {
        if (index < 0 || static_cast<std::size_t>(index) >= grid_points) {
            throw std::invalid_argument(
                "gather_boxes_from_grid: 驻留索引映射越界（须 < prod(grid_shape)）");
        }
    }
    if (nbands == 0U || total_points == 0U) {
        return;
    }
#pragma omp parallel for collapse(2) schedule(static)
    for (std::int64_t band_index = 0; band_index < static_cast<std::int64_t>(nbands);
         ++band_index) {
        for (std::int64_t point_index = 0; point_index < static_cast<std::int64_t>(total_points);
             ++point_index) {
            const std::size_t band = static_cast<std::size_t>(band_index);
            const std::size_t point = static_cast<std::size_t>(point_index);
            box_values[band * total_points + point] =
                grid_values[band * grid_points + static_cast<std::size_t>(box_grid_index_[point])];
        }
    }
}

void CpuCalculationContext::upload_boxes_from_grid(std::span<const Complex> grid_values,
                                                   std::size_t nbands,
                                                   std::span<Complex> box_values) {
    if (!boxes_ready_ || !box_table_ready_) {
        throw std::invalid_argument(
            "upload_boxes_from_grid 须先 prepare_box_cache（setup + allocate_boxes + "
            "init_box_cache 之后）");
    }
    const BoxGridSpec spec = resident_box_geometry();
    const std::array<std::size_t, 3> shape = stencil_grid_shape();
    const std::span<const std::size_t> shape_span(shape.data(), shape.size());
    const std::span<const double> weights(box_upload_weights_.data(),
                                          box_upload_weights_.size());
    const std::span<const std::int64_t> offsets(box_upload_offsets_long_.data(),
                                                box_upload_offsets_long_.size());
    if (!stencil_spline_factor_.has_value()) {
        throw std::invalid_argument(
            "upload_boxes_from_grid: stencil 样条因子缓存缺失（缓存损坏？）");
    }
    adm::upload_boxes_from_grid(spec, shape_span, weights, offsets, *stencil_spline_factor_,
                                grid_values, nbands, box_values);
}

void CpuCalculationContext::accumulate_boxes_to_grid(std::span<const Complex> box_values,
                                                     std::size_t nbands,
                                                     std::span<Complex> grid_values) {
    if (!boxes_ready_ || !box_table_ready_) {
        throw std::invalid_argument(
            "accumulate_boxes_to_grid 须先 prepare_box_cache（setup + allocate_boxes + "
            "init_box_cache 之后）");
    }
    const BoxGridSpec spec = resident_box_geometry();
    const std::array<std::size_t, 3> shape = stencil_grid_shape();
    const std::span<const std::size_t> shape_span(shape.data(), shape.size());
    const std::span<const double> weights(box_upload_weights_.data(),
                                          box_upload_weights_.size());
    const std::span<const std::int64_t> offsets(box_upload_offsets_long_.data(),
                                                box_upload_offsets_long_.size());
    // wave-23/H47（H7）：判定表随 S2 表同批驻留（prepare_box_cache 刷新），act 期零 detect 扫描。
    const std::span<const std::uint8_t> selection(box_upload_selection_.data(),
                                                  box_upload_selection_.size());
    adm::accumulate_boxes_to_grid(spec, shape_span, weights, offsets, selection, box_values,
                                  nbands, grid_values);
}

void CpuCalculationContext::accumulate_spherical_to_grid(std::span<const Complex> point_values,
                                                         std::size_t nbands,
                                                         std::span<Complex> grid_values) {
    if (!boxes_ready_ || !box_table_ready_) {
        throw std::invalid_argument(
            "accumulate_spherical_to_grid 须先 prepare_box_cache（setup + allocate_boxes + "
            "init_box_cache 之后）");
    }
    if (point_values.size() != nbands * spherical_stencil_points_) {
        throw std::invalid_argument(
            "accumulate_spherical_to_grid: point_values 元素数须为 nbands·spherical_stencil_points");
    }
    if (spherical_upload_weights_.size() !=
            SPHERICAL_WEIGHTS * spherical_stencil_points_ ||
        spherical_upload_offsets_long_.size() !=
            SPHERICAL_BASES * spherical_stencil_points_) {
        throw std::invalid_argument(
            "accumulate_spherical_to_grid: 球格点紧凑 stencil 驻留表长须为 24·S / 3·S（缓存损坏？）");
    }
    const std::array<std::size_t, 3> shape = stencil_grid_shape();
    const std::span<const double> weights(spherical_upload_weights_.data(),
                                          spherical_upload_weights_.size());
    const std::span<const std::int64_t> offsets(spherical_upload_offsets_long_.data(),
                                                spherical_upload_offsets_long_.size());
    adm::points_compact_scatter(weights, offsets, {}, spherical_stencil_points_,
                                shape[0], shape[1], shape[2], point_values, nbands, grid_values);
}

} // namespace adm
