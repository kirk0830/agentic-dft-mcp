#include "adm/binding/cpu_calculation_context.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_threads.h"
#include "adm/geometry/real_space_partition_scheme.h"
#include "adm/geometry/reciprocal_space_partition_scheme.h"
#include "adm/pw/planewave_enumeration.h"
#include "adm/pw/planewave_layout.h"
#include "adm/scf/davidson.h"
#include "adm/scf/ewald.h"
#include "adm/scf/kb.h"
#include "adm/scf/pwproj.h"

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
    kb_force_g_norm_ = Buffer<double>();
    kb_force_unit_vectors_ = Buffer<double>();
    kb_force_integrand_ = Buffer<double>();
    kb_force_radial_fourier_ = Buffer<double>();
    kb_force_channel_fourier_ = Buffer<double>();
    kb_force_atom_phase_ = Buffer<Complex>();
    kb_force_projectors_ = Buffer<Complex>();
    kb_force_channel_coupling_ = Buffer<double>();
    kb_force_projection_local_ = Buffer<Complex>();
    kb_force_projection_ = Buffer<Complex>();
    kb_force_gradient_local_ = Buffer<Complex>();
    kb_force_gradient_ = Buffer<Complex>();
    positions_ = Buffer<double>();
    charges_ = Buffer<double>();
    std::vector<Buffer<double>>().swap(beta_radial_);
    std::vector<Buffer<double>>().swap(projector_coupling_);
    std::vector<Buffer<double>>().swap(grid_radius_);
    std::vector<Buffer<double>>().swap(grid_weights_);
    std::vector<Buffer<Complex>>().swap(vloc_form_factor_);
    std::vector<Buffer<Complex>>().swap(core_form_factor_);
    std::vector<std::span<const Complex>>().swap(vloc_species_views_);
    std::vector<std::span<const Complex>>().swap(core_species_views_);
    std::vector<std::span<const double>>().swap(beta_species_views_);
    std::vector<std::span<const double>>().swap(coupling_species_views_);
    std::vector<std::span<const double>>().swap(radius_species_views_);
    std::vector<std::span<const double>>().swap(weights_species_views_);
    std::vector<std::span<const Complex>>().swap(wfc_band_views_);
    std::vector<std::span<const double>>().swap(g_shifted_views_);
    std::vector<std::size_t>().swap(rank_by_species_);
    std::vector<std::size_t>().swap(atoms_by_species_);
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
    std::vector<Buffer<double>>().swap(stress_kb_coupling_);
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
    pwproj_ready_ = false;
    // wave-14/25d-1 G 组（KB 列置换表）：随 F 组一起作废（列布局的派生量）。
    std::vector<std::size_t>().swap(kb_from_pwproj_columns_);
    kb_from_pwproj_ready_ = false;
    natom_forces_ = 0U;
    nspecies_forces_ = 0U;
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

// ---- T3c：forces 驻留（纯追加） ------------------------------------------------------------

void CpuCalculationContext::prepare_forces(
    std::size_t natom, std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::size_t> radial_sizes,
    std::span<const std::uint8_t> nlcc_presence_by_species,
    std::span<const std::int32_t> species_index, double cutoff_rho_hartree) {
    assert(setup_done_ && "prepare_forces 须在 setup 之后");
    assert(eigensolve_ready_ && "prepare_forces 须在 prepare_eigensolve 之后（消费 nband/wfc）");
    assert(kb_ready_ && "prepare_forces 须在 prepare_kb 之后（消费 g_shifted 尺寸）");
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
    const std::size_t ng_w_max = wave_max();
    const std::size_t nband_max = nband_;
    std::size_t max_projectors = 0U;
    std::size_t max_radial = 0U;
    std::size_t max_rank = 0U;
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
        max_rank = std::max(max_rank, rank_by_species_[kappa]);
        max_projectors = std::max(max_projectors, angular_momenta_by_species[kappa].size());
        max_radial = std::max(max_radial, radial_sizes[kappa]);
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
    kb_force_g_norm_ = Buffer<double>(ng_w_max);
    kb_force_unit_vectors_ = Buffer<double>(3U * ng_w_max);
    kb_force_integrand_ = Buffer<double>(max_radial);
    kb_force_radial_fourier_ = Buffer<double>(max_projectors * ng_w_max);
    kb_force_channel_fourier_ = Buffer<double>(max_projectors * ng_w_max);
    kb_force_atom_phase_ = Buffer<Complex>(ng_w_max);
    kb_force_projectors_ = Buffer<Complex>(ng_w_max * max_rank);
    kb_force_channel_coupling_ = Buffer<double>(max_rank * max_rank);
    kb_force_projection_local_ = Buffer<Complex>(max_rank * nband_max);
    kb_force_projection_ = Buffer<Complex>(max_rank * nband_max);
    kb_force_gradient_local_ = Buffer<Complex>(3U * max_rank * nband_max);
    kb_force_gradient_ = Buffer<Complex>(3U * max_rank * nband_max);

    // D-staging：UPF 表/positions/charges 只 own 存储，内容由 Python 非热点原语填。
    positions_ = Buffer<double>(3U * natom);
    charges_ = Buffer<double>(natom);
    beta_radial_.clear();
    projector_coupling_.clear();
    grid_radius_.clear();
    grid_weights_.clear();
    vloc_form_factor_.clear();
    core_form_factor_.clear();
    beta_radial_.reserve(nspecies);
    projector_coupling_.reserve(nspecies);
    grid_radius_.reserve(nspecies);
    grid_weights_.reserve(nspecies);
    vloc_form_factor_.reserve(nspecies);
    core_form_factor_.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t projectors = angular_momenta_by_species[kappa].size();
        const std::size_t radial = radial_sizes[kappa];
        beta_radial_.emplace_back(projectors * radial);
        projector_coupling_.emplace_back(projectors * projectors);
        grid_radius_.emplace_back(radial);
        grid_weights_.emplace_back(radial);
        vloc_form_factor_.emplace_back(ng_d);
        core_form_factor_.emplace_back(nlcc_presence_by_species[kappa] == 0U ? 0U : ng_d);
    }

    // 驻留 span 表：此处一次性建好（Buffer 指针此后稳定），per-k 两条每调用刷新。
    vloc_species_views_.clear();
    core_species_views_.clear();
    beta_species_views_.clear();
    coupling_species_views_.clear();
    radius_species_views_.clear();
    weights_species_views_.clear();
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        vloc_species_views_.emplace_back(vloc_form_factor_[kappa].data(),
                                         vloc_form_factor_[kappa].size());
        core_species_views_.emplace_back(core_form_factor_[kappa].data(),
                                         core_form_factor_[kappa].size());
        beta_species_views_.emplace_back(beta_radial_[kappa].data(), beta_radial_[kappa].size());
        coupling_species_views_.emplace_back(projector_coupling_[kappa].data(),
                                             projector_coupling_[kappa].size());
        radius_species_views_.emplace_back(grid_radius_[kappa].data(), grid_radius_[kappa].size());
        weights_species_views_.emplace_back(grid_weights_[kappa].data(),
                                            grid_weights_[kappa].size());
    }
    wfc_band_views_.assign(nk_, std::span<const Complex>());
    g_shifted_views_.assign(nk_, std::span<const double>());

    natom_forces_ = natom;
    nspecies_forces_ = nspecies;
    cutoff_rho_hartree_ = cutoff_rho_hartree;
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

std::span<double> CpuCalculationContext::beta_radial(std::size_t kappa) noexcept {
    assert(forces_ready_ && kappa < beta_radial_.size() && "beta_radial 须先 prepare_forces");
    return std::span<double>(beta_radial_[kappa].data(), beta_radial_[kappa].size());
}

std::span<double> CpuCalculationContext::projector_coupling(std::size_t kappa) noexcept {
    assert(forces_ready_ && kappa < projector_coupling_.size() &&
           "projector_coupling 须先 prepare_forces");
    return std::span<double>(projector_coupling_[kappa].data(), projector_coupling_[kappa].size());
}

std::span<double> CpuCalculationContext::grid_radius(std::size_t kappa) noexcept {
    assert(forces_ready_ && kappa < grid_radius_.size() && "grid_radius 须先 prepare_forces");
    return std::span<double>(grid_radius_[kappa].data(), grid_radius_[kappa].size());
}

std::span<double> CpuCalculationContext::grid_weights(std::size_t kappa) noexcept {
    assert(forces_ready_ && kappa < grid_weights_.size() && "grid_weights 须先 prepare_forces");
    return std::span<double>(grid_weights_[kappa].data(), grid_weights_[kappa].size());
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

std::span<double> CpuCalculationContext::kb_force_g_norm() noexcept {
    assert(forces_ready_ && "kb_force_g_norm 须先 prepare_forces");
    return std::span<double>(kb_force_g_norm_.data(), kb_force_g_norm_.size());
}

std::span<double> CpuCalculationContext::kb_force_unit_vectors() noexcept {
    assert(forces_ready_ && "kb_force_unit_vectors 须先 prepare_forces");
    return std::span<double>(kb_force_unit_vectors_.data(), kb_force_unit_vectors_.size());
}

std::span<double> CpuCalculationContext::kb_force_integrand() noexcept {
    assert(forces_ready_ && "kb_force_integrand 须先 prepare_forces");
    return std::span<double>(kb_force_integrand_.data(), kb_force_integrand_.size());
}

std::span<double> CpuCalculationContext::kb_force_radial_fourier() noexcept {
    assert(forces_ready_ && "kb_force_radial_fourier 须先 prepare_forces");
    return std::span<double>(kb_force_radial_fourier_.data(), kb_force_radial_fourier_.size());
}

std::span<double> CpuCalculationContext::kb_force_channel_fourier() noexcept {
    assert(forces_ready_ && "kb_force_channel_fourier 须先 prepare_forces");
    return std::span<double>(kb_force_channel_fourier_.data(), kb_force_channel_fourier_.size());
}

std::span<Complex> CpuCalculationContext::kb_force_atom_phase() noexcept {
    assert(forces_ready_ && "kb_force_atom_phase 须先 prepare_forces");
    return std::span<Complex>(kb_force_atom_phase_.data(), kb_force_atom_phase_.size());
}

std::span<Complex> CpuCalculationContext::kb_force_projectors() noexcept {
    assert(forces_ready_ && "kb_force_projectors 须先 prepare_forces");
    return std::span<Complex>(kb_force_projectors_.data(), kb_force_projectors_.size());
}

std::span<double> CpuCalculationContext::kb_force_channel_coupling() noexcept {
    assert(forces_ready_ && "kb_force_channel_coupling 须先 prepare_forces");
    return std::span<double>(kb_force_channel_coupling_.data(), kb_force_channel_coupling_.size());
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

std::span<std::span<const double>> CpuCalculationContext::beta_species_views() noexcept {
    assert(forces_ready_ && "beta_species_views 须先 prepare_forces");
    return std::span<std::span<const double>>(beta_species_views_.data(),
                                              beta_species_views_.size());
}

std::span<std::span<const double>> CpuCalculationContext::coupling_species_views() noexcept {
    assert(forces_ready_ && "coupling_species_views 须先 prepare_forces");
    return std::span<std::span<const double>>(coupling_species_views_.data(),
                                              coupling_species_views_.size());
}

std::span<std::span<const double>> CpuCalculationContext::radius_species_views() noexcept {
    assert(forces_ready_ && "radius_species_views 须先 prepare_forces");
    return std::span<std::span<const double>>(radius_species_views_.data(),
                                              radius_species_views_.size());
}

std::span<std::span<const double>> CpuCalculationContext::weights_species_views() noexcept {
    assert(forces_ready_ && "weights_species_views 须先 prepare_forces");
    return std::span<std::span<const double>>(weights_species_views_.data(),
                                              weights_species_views_.size());
}

std::span<std::span<const Complex>> CpuCalculationContext::wfc_band_views() noexcept {
    assert(forces_ready_ && "wfc_band_views 须先 prepare_forces");
    return std::span<std::span<const Complex>>(wfc_band_views_.data(), wfc_band_views_.size());
}

std::span<std::span<const double>> CpuCalculationContext::g_shifted_views() noexcept {
    assert(forces_ready_ && "g_shifted_views 须先 prepare_forces");
    return std::span<std::span<const double>>(g_shifted_views_.data(), g_shifted_views_.size());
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
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t radial = grid_radius_.empty() ? 0U : grid_radius_[kappa].size();
        assert(radial >= 1U && "径向网格点数至少为 1");
        const std::size_t beta_size = beta_radial_.empty() ? 0U : beta_radial_[kappa].size();
        assert(beta_size % radial == 0U && "beta_radial 须为 nproj·nmesh");
        const std::size_t projectors = beta_size / radial;
        assert(projectors >= 1U && "投影子数至少为 1（beta_radial 须为 nproj·nmesh）");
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

    // 逐物种 staging 槽（order = kappa；reserve 后 emplace，指针此后稳定）。
    stress_structure_factor_.clear();
    stress_local_radial_.clear();
    stress_core_radial_.clear();
    stress_positions_.clear();
    stress_valence_charge_.clear();
    stress_kb_coupling_.clear();
    stress_structure_factor_.reserve(nspecies);
    stress_local_radial_.reserve(nspecies);
    stress_core_radial_.reserve(nspecies);
    stress_positions_.reserve(nspecies);
    stress_valence_charge_.reserve(nspecies);
    stress_kb_coupling_.reserve(nspecies);
    stress_projectors_by_species_.clear();
    stress_radial_by_species_.clear();
    stress_rank_by_species_.clear();
    stress_projectors_by_species_.reserve(nspecies);
    stress_radial_by_species_.reserve(nspecies);
    stress_rank_by_species_.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t rank = rank_by_species_[kappa];
        stress_structure_factor_.emplace_back(ng_d);
        stress_local_radial_.emplace_back(radial_by_species[kappa]);
        stress_core_radial_.emplace_back(radial_by_species[kappa]);
        stress_positions_.emplace_back(3U * atoms_by_species_[kappa]);
        stress_valence_charge_.emplace_back(1U);
        stress_kb_coupling_.emplace_back(rank * rank);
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
    assert(stress_ready_ && "stress_local_radial 须先 prepare_stress");
    assert(kappa < stress_local_radial_.size() && "stress_local_radial 的 kappa 越界");
    return std::span<double>(stress_local_radial_[kappa].data(), stress_local_radial_[kappa].size());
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

std::span<double> CpuCalculationContext::stress_kb_coupling(std::size_t kappa) noexcept {
    assert(stress_ready_ && "stress_kb_coupling 须先 prepare_stress");
    assert(kappa < stress_kb_coupling_.size() && "stress_kb_coupling 的 kappa 越界");
    return std::span<double>(stress_kb_coupling_[kappa].data(), stress_kb_coupling_[kappa].size());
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
    pwproj_ready_ = true;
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

// ---- wave-14/25d-1：KB 序 P 就地算的列序置换备料（纯索引计算，无新数值） ---------------------

void CpuCalculationContext::prepare_kb_from_pwproj(std::size_t natom,
                                                   std::span<const std::int32_t> species_index) {
    assert(setup_done_ && "prepare_kb_from_pwproj 须在 setup 之后");
    assert(kb_ready_ && "prepare_kb_from_pwproj 须在 prepare_kb 之后（kb_rank 的权威来源）");
    assert(forces_ready_ && "prepare_kb_from_pwproj 须在 prepare_forces 之后（原子数记账）");
    assert(pwproj_ready_ && "prepare_kb_from_pwproj 须在 prepare_pwproj 之后（通道表来源）");
    if (natom < 1U) {
        throw std::invalid_argument("prepare_kb_from_pwproj: natom 至少为 1");
    }
    if (natom != natom_forces_ || natom != pwproj_natom_) {
        throw std::invalid_argument(
            "prepare_kb_from_pwproj: natom 须等于 prepare_forces/prepare_pwproj 的原子数；当前 "
            "prepare_forces " +
            std::to_string(natom_forces_) + "、prepare_pwproj " + std::to_string(pwproj_natom_) +
            "，收到 " + std::to_string(natom));
    }
    const std::size_t nspecies = pwproj_columns_by_species_.size();
    if (species_index.empty()) {
        if (nspecies != 1U) {
            throw std::invalid_argument(
                "prepare_kb_from_pwproj: 空 species_index 表示单袋，通道族数须为 1；当前 " +
                std::to_string(nspecies));
        }
    } else if (species_index.size() != natom) {
        throw std::invalid_argument(
            "prepare_kb_from_pwproj: species_index 须为空（单袋）或长度 natom；当前 " +
            std::to_string(species_index.size()) + "，natom " + std::to_string(natom));
    }

    // 逐物种原子表（全局原子下标升序）与逐物种列秩（**消费既有 kb_column_rank，不重实现**）。
    std::vector<std::vector<std::size_t>> atoms_by_species(nspecies);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        const std::int32_t label = species_index.empty() ? 0 : species_index[atom];
        if (label < 0 || static_cast<std::size_t>(label) >= nspecies) {
            throw std::invalid_argument(
                "prepare_kb_from_pwproj: species_index 的物种标签越界（原子 " +
                std::to_string(atom) + " 标签 " + std::to_string(label) + "，通道族数 " +
                std::to_string(nspecies) + "）");
        }
        atoms_by_species[static_cast<std::size_t>(label)].push_back(atom);
    }
    std::vector<std::size_t> rank_by_species(nspecies, 0U);
    std::vector<std::size_t> block_offset(nspecies, 0U);
    std::size_t total_rank = 0U;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        rank_by_species[kappa] =
            kb_column_rank(pwproj_angular_momenta_[kappa], atoms_by_species[kappa].size());
        block_offset[kappa] = total_rank;
        total_rank += rank_by_species[kappa];
    }
    if (total_rank != kb_rank_) {
        throw std::invalid_argument("prepare_kb_from_pwproj: 置换后列数 " +
                                    std::to_string(total_rank) + " != prepare_kb 的 kb_rank " +
                                    std::to_string(kb_rank_) +
                                    "（pwproj 通道族须与 prepare_kb 的 KB 投影子同源）");
    }

    // 构造置换表：KB 列 j 取自 pwproj_p(ik) 的第 columns[j] 列（**纯索引重排**）。
    // KB 块内：l 升序去重 → m → 该物种原子（全局下标升序）→ 该 l 的投影子（ζ 升序）。
    // pwproj 块内：通道 c 起始列 + (m + l_c)·natom + 原子（**全部** natom 原子，每物种共享）。
    std::vector<std::size_t> columns(total_rank, 0U);
    std::vector<std::size_t> channel_offsets;
    std::size_t pwproj_block = 0U;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::vector<int>& angular = pwproj_angular_momenta_[kappa];
        const std::vector<std::size_t>& atoms = atoms_by_species[kappa];
        channel_offsets.assign(angular.size(), 0U);
        std::size_t offset = 0U;
        for (std::size_t channel = 0; channel < angular.size(); ++channel) {
            channel_offsets[channel] = offset;
            offset += static_cast<std::size_t>(2 * angular[channel] + 1) * natom;
        }
        std::size_t kb_column = block_offset[kappa];
        std::size_t channel = 0U;
        while (channel < angular.size()) {
            const int angular_momentum = angular[channel];
            std::size_t group = 0U;
            while (channel + group < angular.size() &&
                   angular[channel + group] == angular_momentum) {
                ++group;
            }
            for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
                for (const std::size_t atom : atoms) {
                    for (std::size_t projector = 0; projector < group; ++projector) {
                        const std::size_t source_channel = channel + projector;
                        columns[kb_column] =
                            pwproj_block + channel_offsets[source_channel] +
                            static_cast<std::size_t>(magnetic + angular_momentum) * natom + atom;
                        ++kb_column;
                    }
                }
            }
            channel += group;
        }
        assert(kb_column == block_offset[kappa] + rank_by_species[kappa] &&
               "KB 块内列数与 kb_column_rank 不一致");
        pwproj_block += pwproj_columns_by_species_[kappa];
    }
    assert(pwproj_block == pwproj_column_total_ && "pwproj 列块记账与列总长不一致");

    kb_from_pwproj_columns_ = std::move(columns);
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

} // namespace adm
