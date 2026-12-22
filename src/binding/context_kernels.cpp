#include "adm/binding/context_kernels.h"

#include <algorithm>
#include <cassert>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/pw/hpsi.h"
#include "adm/scf/matrixfree.h"
#include "adm/scf/potential.h"
#include "adm/scf/pwproj.h"
#include "adm/scf/rho.h"

namespace adm {
namespace {

using Complex = std::complex<double>;

// 紧凑借用视图：从驻留缓冲的首元素起取 (rows, cols)（ld == cols，零分配）。
DenseMatrix borrow_prefix(Buffer<Complex>& buffer, std::size_t rows, std::size_t cols) {
    assert(buffer.size() >= rows * cols && "借用视图超出驻留缓冲");
    return DenseMatrix(rows, cols, cols, std::span<Complex>(buffer.data(), rows * cols));
}

std::span<Complex> span_of(Buffer<Complex>& buffer) noexcept {
    return std::span<Complex>(buffer.data(), buffer.size());
}

// 三个包装共用的前置守卫（未 setup / 未 prepare / ik 越界在 debug 下拒绝）。
void require_prepared(const CpuCalculationContext& context, std::size_t ik,
                      const char* kernel_name) {
    assert(context.eigensolve_ready() && "须先 prepare_eigensolve");
    assert(context.kb_ready() && "须先 prepare_kb");
    assert(ik < context.nk() && "k 点下标越界");
    (void)kernel_name;
}

} // namespace

DavidsonStatus context_eigensolve(CpuCalculationContext& context, std::size_t ik, std::size_t nband,
                                  double energy_tolerance, std::size_t max_iterations,
                                  std::size_t expansion_factor, std::size_t max_subspace,
                                  std::span<bool> converged, std::size_t& niter) {
    require_prepared(context, ik, "context_eigensolve");
    assert(nband == context.nband() && "nband 与 prepare_eigensolve 不一致");
    assert(expansion_factor == context.expansion_factor() &&
           "expansion_factor 与 prepare_eigensolve 不一致（工作区尺寸）");
    assert(converged.size() == nband && "converged 是 caller out span（长度 nband）");

    const PlanewaveParallelMapping& map = context.map_wave(ik);
    const std::size_t ng_w = map.ngmax;
    const std::size_t nbase_x = expansion_factor * nband;
    std::span<Complex> front = context.wfc(ik);
    std::span<Complex> back = context.wfc_back(ik);
    assert(front.size() == nband * ng_w && back.size() == nband * ng_w &&
           "wfc front/back 尺寸须为 nband×ng_w(ik)");
    assert(front.data() != back.data() && "psi_init 与 psi_rotated 不得别名（ping-pong）");
    assert(context.psi_work().size() >= nbase_x * ng_w &&
           context.hpsi_work().size() >= nbase_x * ng_w && "子空间工作区按 nbase_x×ng_w(ik)");
    assert(context.correction().size() >= nband * ng_w &&
           context.hpsi_rotated().size() >= nband * ng_w && "nband 行工作区按 nband×ng_w(ik)");

    // 闭包捕获 caller-owned per-k 上下文，寿命限于本次 davidson 调用（构造一次小堆分配，
    // 21 形参超 SBO；零分配门以 free-chain 同口径为基线）。
    Buffer<Complex>& band_potential = context.band_potential();
    DavidsonApplier apply_h = make_hpsi_applier(
        context.comm(), context.partition_wave(), map, context.ngrid_x(), context.ngrid_y(),
        context.ngrid_z(), context.stick_columns_wave(), context.kinetic(ik),
        context.potential_grid(), context.kb_p(ik), context.kb_rank(), context.kb_c_block_views(),
        context.kb_c_block_offsets(), context.volume(), context.slab_work(),
        context.stick_work_wave(), context.send_buf(), context.recv_buf(), context.plans_wave(),
        span_of(band_potential), span_of(context.kb_overlap()), span_of(context.kb_projected()));

    const DavidsonApplier apply_s; // 空 = S = I（NCPP）：spsi/spsi_rotated 须 0×0
    const DenseMatrix psi_init(nband, ng_w, ng_w, front);
    DenseMatrix psi = borrow_prefix(context.psi_work(), nbase_x, ng_w);
    DenseMatrix hpsi = borrow_prefix(context.hpsi_work(), nbase_x, ng_w);
    DenseMatrix spsi(0, 0);
    DenseMatrix correction = borrow_prefix(context.correction(), nband, ng_w);
    DenseMatrix psi_rotated(nband, ng_w, ng_w, back);
    DenseMatrix hpsi_rotated = borrow_prefix(context.hpsi_rotated(), nband, ng_w);
    DenseMatrix spsi_rotated(0, 0);

    std::span<Complex> subspace_work = span_of(context.subspace_work());
    std::span<double> real_work(context.real_work().data(), context.real_work().size());
    const DavidsonStatus status = davidson(
        context.comm(), apply_h, apply_s, psi_init, nband, context.kinetic(ik), energy_tolerance,
        max_iterations, expansion_factor, max_subspace, psi, hpsi, spsi, correction, psi_rotated,
        hpsi_rotated, spsi_rotated, context.evals(ik), converged, niter, subspace_work, real_work);
    if (status == DavidsonStatus::OK) {
        context.accept_wfc(ik); // 末轮 RR 的 Ritz 矢量已写进 back，OK 才提升为 front
    }
    return status;
}

void context_hpsi(CpuCalculationContext& context, std::size_t ik, const DenseMatrix& psi_borrowed,
                  DenseMatrix& result_borrowed) {
    require_prepared(context, ik, "context_hpsi");
    const std::size_t nband = psi_borrowed.rows();
    const std::size_t ng_w = context.map_wave(ik).ngmax;
    assert(nband == context.nband() && "nband 与 prepare_eigensolve 不一致");
    assert(psi_borrowed.cols() == ng_w && psi_borrowed.ld() == psi_borrowed.cols() &&
           "coefficients 须紧凑 (nband, ng_w(ik))");
    assert(result_borrowed.rows() == nband && result_borrowed.cols() == ng_w &&
           result_borrowed.ld() == result_borrowed.cols() && "result 须同形紧凑");

    hpsi(context.comm(), context.partition_wave(), context.map_wave(ik), context.ngrid_x(),
         context.ngrid_y(), context.ngrid_z(), context.stick_columns_wave(),
         {psi_borrowed.data(), nband * ng_w}, nband, context.kinetic(ik), context.potential_grid(),
         context.kb_p(ik), context.kb_rank(), context.kb_c_block_views(),
         context.kb_c_block_offsets(), context.volume(), {result_borrowed.data(), nband * ng_w},
         context.slab_work(), context.stick_work_wave(), context.send_buf(), context.recv_buf(),
         context.plans_wave(), span_of(context.band_potential()), span_of(context.kb_overlap()),
         span_of(context.kb_projected()));
}

RayleighRitzStatus context_rayleigh_ritz(CpuCalculationContext& context, std::size_t ik,
                                         std::size_t nband, std::span<double> evals_output,
                                         DenseMatrix& vcc, DenseMatrix& hcc, DenseMatrix& scc,
                                         DenseMatrix& subspace_product, std::span<double> evals_all,
                                         DenseMatrix& evecs_all,
                                         std::span<std::complex<double>> work,
                                         std::span<double> real_work) {
    require_prepared(context, ik, "context_rayleigh_ritz");
    assert(nband == context.nband() && "nband 与 prepare_eigensolve 不一致");
    const std::size_t ng_w = context.map_wave(ik).ngmax;
    std::span<Complex> front = context.wfc(ik);
    std::span<Complex> back = context.wfc_back(ik);
    assert(front.size() == nband * ng_w && back.size() == nband * ng_w);
    assert(front.data() != back.data() && "psi 与 psi_rotated 不得别名（ping-pong）");

    const DenseMatrix psi(nband, ng_w, ng_w, front);
    DenseMatrix hpsi = borrow_prefix(context.hpsi_apply(), nband, ng_w); // 调用方先 context_hpsi
    const DenseMatrix spsi(0, 0);                                        // NCPP：S = I
    DenseMatrix psi_rotated(nband, ng_w, ng_w, back);
    DenseMatrix hpsi_rotated = borrow_prefix(context.hpsi_rotated(), nband, ng_w);
    return rayleigh_ritz(context.comm(), psi, hpsi, spsi, nband, evals_output, psi_rotated,
                         hpsi_rotated, vcc, hcc, scc, subspace_product, evals_all, evecs_all, work,
                         real_work);
}

void context_accept_wfc(CpuCalculationContext& context, std::size_t ik) {
    require_prepared(context, ik, "context_accept_wfc");
    context.accept_wfc(ik);
}

// ---- T3b：rho/potential/fft 驻留绑定（纯提取参数 → 既有核） --------------------------------

void context_rho_from_wfc(CpuCalculationContext& context, std::size_t ik,
                          std::span<const std::complex<double>> wfc_borrowed,
                          std::span<const double> occupation) {
    assert(context.eigensolve_ready() && "context_rho_from_wfc 须先 prepare_eigensolve");
    assert(ik < context.nk() && "context_rho_from_wfc 的 k 点下标越界");
    const std::size_t ng_w = context.map_wave(ik).ngmax;
    assert(wfc_borrowed.size() == occupation.size() * ng_w &&
           "wfc_borrowed 须为 (nb, ng_w(ik)) 紧凑行主序，nb = occupation.size()");
    calc_rho_from_wfc(context.comm(), context.partition_wave(), context.map_wave(ik),
                      context.ngrid_x(), context.ngrid_y(), context.ngrid_z(),
                      context.stick_columns_wave(), wfc_borrowed, occupation, context.volume(),
                      context.rho_grid(), context.slab_work(), context.stick_work_wave(),
                      context.send_buf(), context.recv_buf(), context.plans_wave());
}

void context_potential_grid(CpuCalculationContext& context) {
    assert(context.potential_ready() && "context_potential_grid 须先 prepare_potential");
    calc_potential_grid(context.comm(), context.partition_density(), context.map_density(),
                        context.ngrid_x(), context.ngrid_y(), context.ngrid_z(),
                        context.stick_columns_density(), context.vh_g(), context.vxc_grid(),
                        context.vloc_g(), context.potential_grid(), context.vxc_complex(),
                        context.vxc_g(), context.slab_work(), context.stick_work_density(),
                        context.send_buf(), context.recv_buf(), context.plans_density());
}

void context_grid_to_g(CpuCalculationContext& context,
                       std::span<const std::complex<double>> field_grid,
                       std::span<std::complex<double>> field_g) {
    assert(context.setup_done() && "context_grid_to_g 须先 setup");
    assert(field_grid.size() == context.nplane_local() * context.ngrid_x() * context.ngrid_y() &&
           "field_grid 须为本 rank 的 density slab（nplane_local·nx·ny）");
    assert(field_g.size() == context.ng_local_density() &&
           "field_g 须为本 rank 的 density 球长（ng_density）");
    fft_grid_to_g(context.comm(), context.partition_density(), context.map_density(),
                  context.ngrid_x(), context.ngrid_y(), context.ngrid_z(),
                  context.stick_columns_density(), field_grid, field_g, context.slab_work(),
                  context.stick_work_density(), context.send_buf(), context.recv_buf(),
                  context.plans_density());
}

void context_g_to_grid(CpuCalculationContext& context,
                       std::span<const std::complex<double>> field_g,
                       std::span<std::complex<double>> field_grid) {
    assert(context.setup_done() && "context_g_to_grid 须先 setup");
    assert(field_g.size() == context.ng_local_density() &&
           "field_g 须为本 rank 的 density 球长（ng_density）");
    assert(field_grid.size() == context.nplane_local() * context.ngrid_x() * context.ngrid_y() &&
           "field_grid 须为本 rank 的 density slab（nplane_local·nx·ny）");
    fft_g_to_grid(context.comm(), context.partition_density(), context.map_density(),
                  context.ngrid_x(), context.ngrid_y(), context.ngrid_z(),
                  context.stick_columns_density(), field_g, field_grid, context.slab_work(),
                  context.stick_work_density(), context.send_buf(), context.recv_buf(),
                  context.plans_density());
}

// ---- T3c：forces 驻留绑定（纯提取参数 + 刷新 per-k span 表 → 既有核） -----------------------

ForcesStatus context_forces(CpuCalculationContext& context,
                            std::span<const std::int32_t> species_index,
                            std::span<const std::span<const int>> angular_momenta_by_species,
                            std::span<const std::uint8_t> nlcc_presence_by_species,
                            std::span<const std::span<const double>> occupations_by_k,
                            std::span<const double> kweights, double alpha,
                            std::span<double> force_result) {
    assert(context.setup_done() && "context_forces 须先 setup");
    assert(context.eigensolve_ready() && "context_forces 须先 prepare_eigensolve");
    assert(context.kb_ready() && "context_forces 须先 prepare_kb");
    assert(context.forces_ready() && "context_forces 须先 prepare_forces");
    const std::size_t nk = context.nk();
    assert(occupations_by_k.size() == nk && "occupations_by_k outer 须等于 nk()");
    assert(kweights.size() == nk && "kweights 长度须等于 nk()");
    assert(angular_momenta_by_species.size() == context.forces_nspecies() &&
           "angular outer 须等于 forces_nspecies()");
    assert(nlcc_presence_by_species.size() == context.forces_nspecies() &&
           "presence 长度须等于 forces_nspecies()");
    assert(force_result.size() == 3U * context.forces_natom() && "force_result 须为 (natom, 3)");

    // 驻留 span 表刷新：wfc front 随 accept_wfc 奇偶交换变指针，不能 prepare 期钉死；占据带是
    // 每带连续行的前缀（ng_w(ik) 为本地球行数）。纯赋值，无堆分配。
    std::span<std::span<const Complex>> wfc_views = context.wfc_band_views();
    std::span<std::span<const double>> shifted_views = context.g_shifted_views();
    for (std::size_t ik = 0; ik < nk; ++ik) {
        const std::size_t ng_w = context.map_wave(ik).ngmax;
        const std::size_t occupied = occupations_by_k[ik].size();
        assert(occupied <= context.nband() && "逐 k 占据带数不得超过 nband()");
        const std::span<Complex> wfc = context.wfc(ik);
        assert(wfc.size() == context.nband() * ng_w && "wfc(ik) 尺寸须为 nband×ng_w(ik)");
        wfc_views[ik] = wfc.first(occupied * ng_w);
        const std::span<double> shifted = context.g_shifted(ik);
        assert(shifted.size() == 3U * ng_w && "g_shifted(ik) 尺寸须为 3×ng_w(ik)");
        shifted_views[ik] = shifted;
    }
    const std::span<const double> vxc_slab = context.potential_ready()
                                                 ? std::span<const double>(context.vxc_grid())
                                                 : std::span<const double>();

    return calc_forces(
        context.comm(), context.partition_density(), context.map_density(), context.ngrid_x(),
        context.ngrid_y(), context.ngrid_z(), context.stick_columns_density(),
        std::span<const double, 9>(context.reciprocal().data(), 9U), context.lattice(),
        context.positions(), species_index, context.volume(), context.rho_grid(), vxc_slab,
        context.vloc_species_views(), context.core_species_views(), nlcc_presence_by_species,
        angular_momenta_by_species, context.species_column_offsets(), context.kb_p_views(),
        context.kb_c_block_views(), context.forces_cutoff_rho_hartree(), alpha, context.charges(),
        wfc_views, occupations_by_k, shifted_views, kweights, context.forces_grid_scratch(),
        context.forces_field_g(), context.forces_g_cart(), context.forces_g_squared(),
        context.forces_kinetic(), context.slab_work(), context.stick_work_density(),
        context.send_buf(), context.recv_buf(), context.plans_density(), context.force_work(),
        context.force_component(), context.masked_positions(), context.ewald_g_cart(),
        context.ewald_g_squared(), context.ewald_charge_structure_factor(),
        context.kb_force_projection_local(), context.kb_force_projection(),
        context.kb_force_gradient_local(), context.kb_force_gradient(), force_result);
}

ForcesStatus context_forces_box(
    CpuCalculationContext& context, std::span<const std::int32_t> species_index,
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::uint8_t> nlcc_presence_by_species,
    std::span<const std::span<const double>> occupations_by_k, std::span<const double> kweights,
    double alpha, std::span<const std::complex<double>> rho_box_g,
    std::span<const std::complex<double>> vxc_box_g,
    std::span<const std::complex<double>> kb_projection,
    std::span<const std::complex<double>> kb_gradient, std::span<double> force_result) {
    assert(context.setup_done() && "context_forces_box 须先 setup");
    assert(context.eigensolve_ready() && "context_forces_box 须先 prepare_eigensolve");
    assert(context.kb_ready() && "context_forces_box 须先 prepare_kb");
    assert(context.forces_ready() && "context_forces_box 须先 prepare_forces");
    const std::size_t nk = context.nk();
    assert(occupations_by_k.size() == nk && "occupations_by_k outer 须等于 nk()");
    assert(kweights.size() == nk && "kweights 长度须等于 nk()");
    assert(angular_momenta_by_species.size() == context.forces_nspecies() &&
           "angular outer 须等于 forces_nspecies()");
    assert(nlcc_presence_by_species.size() == context.forces_nspecies() &&
           "presence 长度须等于 forces_nspecies()");
    assert(force_result.size() == 3U * context.forces_natom() && "force_result 须为 (natom, 3)");
    if (nk != 1U) {
        return ForcesStatus::BAD_SHAPE; // 盒 KB 核 b Γ-only（阶段 A）
    }
    const PlanewaveParallelMapping& map_density = context.map_density();
    const std::size_t active_rows = map_density.nk > 0 ? map_density.ng_per_k[0] : 0U;
    if (rho_box_g.size() != active_rows ||
        (!vxc_box_g.empty() && vxc_box_g.size() != active_rows)) {
        return ForcesStatus::BAD_SHAPE;
    }
    // 与 calc_forces 同源填 density G 的 g_cart / g_squared / kinetic（T003 行序）。
    calc_g_squared_kinetic(map_density, std::span<const double, 9>(context.reciprocal().data(), 9U),
                           context.forces_g_cart(), context.forces_g_squared(),
                           context.forces_kinetic());
    const std::span<const double> g_cart_active(context.forces_g_cart().data(),
                                                 3U * active_rows);
    return calc_forces_box(
        context.comm(), context.lattice(), context.positions(), species_index, context.volume(),
        context.charges(), g_cart_active, rho_box_g, vxc_box_g, context.vloc_species_views(),
        context.core_species_views(), nlcc_presence_by_species, angular_momenta_by_species,
        context.species_column_offsets(), context.kb_c_block_views(), occupations_by_k[0],
        kweights[0], kb_projection, kb_gradient, context.forces_cutoff_rho_hartree(), alpha,
        context.force_work(), context.force_component(), context.masked_positions(),
        context.ewald_g_cart(), context.ewald_g_squared(),
        context.ewald_charge_structure_factor(), force_result);
}

// ---- T3c-4b：stress 驻留绑定（纯提取参数 → 既有核；无 k 循环、无 fusion）----------------------

namespace {

// 七个应力原语的共同前置守卫（未 prepare 的组在 debug 下拒绝）。
void require_stress(const CpuCalculationContext& context) {
    assert(context.setup_done() && "stress 原语须先 setup");
    assert(context.eigensolve_ready() && "stress 原语须先 prepare_eigensolve");
    assert(context.kb_ready() && "stress 原语须先 prepare_kb");
    assert(context.forces_ready() && "stress 原语须先 prepare_forces（共享 UPF 表/positions）");
    assert(context.stress_ready() && "stress 原语须先 prepare_stress");
}

// 逐 k 项的 psi：占据带是 evals 升序的前缀 ⇒ wfc(ik) 的前 nb_occ 行，零拷贝。
std::span<const Complex> occupied_bands(const CpuCalculationContext& context, std::size_t ik,
                                        std::size_t occupied) {
    const std::size_t ng_w = context.map_wave(ik).ngmax;
    assert(occupied <= context.nband() && "占据带数不得超过 nband()");
    const std::span<const Complex> wfc = context.wfc(ik);
    assert(wfc.size() == context.nband() * ng_w && "wfc(ik) 尺寸须为 nband×ng_w(ik)");
    return std::span<const Complex>(wfc.data(), occupied * ng_w);
}

} // namespace

StressStatus context_stress_kinetic(CpuCalculationContext& context, std::size_t ik,
                                    std::span<const double> occupation,
                                    std::span<double> stress_6) {
    require_stress(context);
    assert(ik < context.nk() && "stress_kinetic 的 k 点下标越界");
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    return calc_stress_kinetic(
        context.comm(), occupation, occupied_bands(context, ik, occupation.size()),
        context.g_shifted(ik), context.volume(), context.stress_kinetic_weights(), stress_6);
}

StressStatus context_stress_nonlocal(
    CpuCalculationContext& context, std::size_t ik, std::span<const double> occupation,
    std::span<const int> angular_momenta, std::span<const std::complex<double>> kb_overlap,
    std::span<const double> channel_coupling, std::span<const double> beta_radial,
    std::span<const double> grid_radius, std::span<const double> grid_weights,
    std::span<double> stress_6, std::size_t kappa) {
    require_stress(context);
    assert(ik < context.nk() && "stress_nonlocal 的 k 点下标越界");
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    assert(kappa < context.stress_nspecies() && "stress_nonlocal 的 kappa 越界");
    const std::size_t rank = context.stress_kb_rank(kappa);
    assert(kb_overlap.size() == occupation.size() * rank && "kb_overlap 须为 (nb_occ, rank_κ)");
    assert(channel_coupling.size() == rank * rank && "channel_coupling 须为 (rank_κ, rank_κ)");
    return calc_stress_nonlocal(
        context.comm(), occupation, occupied_bands(context, ik, occupation.size()), kb_overlap,
        beta_radial, angular_momenta, channel_coupling, context.stress_positions(kappa),
        context.g_shifted(ik), grid_radius, grid_weights, context.volume(),
        context.stress_kb_g_norm(), context.stress_kb_unit_vectors(), context.stress_kb_integrand(),
        context.stress_kb_radial_fourier(), context.stress_kb_radial_derivative(),
        context.stress_kb_harmonic(), context.stress_kb_atom_phase(),
        context.stress_kb_projector_derivative(), context.stress_kb_derivative_local(), stress_6);
}

StressStatus context_stress_hartree(CpuCalculationContext& context, double hartree_energy,
                                    std::span<double> stress_6) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    return calc_stress_hartree(context.comm(), context.rho_g(), context.stress_g_cart(),
                               hartree_energy, context.volume(), context.stress_weights(),
                               stress_6);
}

StressStatus context_stress_xc(CpuCalculationContext& context, double exchange_correlation_energy,
                               std::span<double> stress_6) {
    require_stress(context);
    assert(context.potential_ready() && "stress_xc 须先 prepare_potential（V_xc(r) 驻留）");
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    const std::size_t npt = context.ngrid_x() * context.ngrid_y() * context.ngrid_z();
    return calc_stress_xc(context.comm(), exchange_correlation_energy, context.vxc_grid(),
                          context.rho_grid(), context.volume(), npt, stress_6);
}

StressStatus context_stress_local(CpuCalculationContext& context, double local_energy,
                                  std::span<const double> grid_radius,
                                  std::span<const double> grid_weights, std::span<double> stress_6,
                                  std::size_t kappa) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    assert(kappa < context.stress_nspecies() && "stress_local 的 kappa 越界");
    const std::span<const double> charges = context.stress_valence_charge(kappa);
    assert(charges.size() == 1U && "Z_κ 标量槽须先填（stress_valence_charge）");
    return calc_stress_local(
        context.comm(), context.rho_g(), context.stress_structure_factor(kappa),
        context.stress_g_cart(), context.stress_g_squared(), grid_radius, grid_weights,
        context.stress_local_radial(kappa), local_energy, context.volume(), charges[0],
        context.stress_local_deriv_integrand(), context.stress_local_radial_derivative(),
        context.stress_local_derivative(), context.stress_weights(), stress_6);
}

StressStatus context_stress_nlcc(CpuCalculationContext& context, double nlcc_energy,
                                 std::span<const double> grid_radius,
                                 std::span<const double> grid_weights, std::span<double> stress_6,
                                 std::size_t kappa) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    assert(kappa < context.stress_nspecies() && "stress_nlcc 的 kappa 越界");
    return calc_stress_nlcc(
        context.comm(), context.stress_vxc_g(), context.stress_structure_factor(kappa),
        context.stress_g_cart(), context.stress_g_squared(), grid_radius, grid_weights,
        context.stress_core_radial(kappa), nlcc_energy, context.volume(),
        context.stress_core_derivative_integrand(), context.stress_core_radial_derivative(),
        context.stress_core_derivative(), context.stress_weights(), stress_6);
}

// ---- C21（ADR-0077 D5 步骤2）：box 应力 part1-only 纯场注入胶水 ------------------------------
// 与上面两个 canonical 原语逐参数同形，唯一差别是通量场来自盒 gather（rho_box_g / vxc_box_g）
// 而不是 context 驻留槽；核（stress.cpp:255/:384）与能量标量口径零改。注入 canonical 场时
// 与 canonical 原语逐位相等（同一核、同一 span 内容与同一调用序）。
StressStatus context_stress_local_box(CpuCalculationContext& context, double local_energy,
                                      std::span<const std::complex<double>> rho_box_g,
                                      std::span<const double> grid_radius,
                                      std::span<const double> grid_weights,
                                      std::span<double> stress_6, std::size_t kappa) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    assert(kappa < context.stress_nspecies() && "stress_local_box 的 kappa 越界");
    const std::span<const double> charges = context.stress_valence_charge(kappa);
    assert(charges.size() == 1U && "Z_κ 标量槽须先填（stress_valence_charge）");
    return calc_stress_local(
        context.comm(), rho_box_g, context.stress_structure_factor(kappa),
        context.stress_g_cart(), context.stress_g_squared(), grid_radius, grid_weights,
        context.stress_local_radial(kappa), local_energy, context.volume(), charges[0],
        context.stress_local_deriv_integrand(), context.stress_local_radial_derivative(),
        context.stress_local_derivative(), context.stress_weights(), stress_6);
}

StressStatus context_stress_nlcc_box(CpuCalculationContext& context, double nlcc_energy,
                                     std::span<const std::complex<double>> vxc_box_g,
                                     std::span<const double> grid_radius,
                                     std::span<const double> grid_weights,
                                     std::span<double> stress_6, std::size_t kappa) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    assert(kappa < context.stress_nspecies() && "stress_nlcc_box 的 kappa 越界");
    return calc_stress_nlcc(
        context.comm(), vxc_box_g, context.stress_structure_factor(kappa),
        context.stress_g_cart(), context.stress_g_squared(), grid_radius, grid_weights,
        context.stress_core_radial(kappa), nlcc_energy, context.volume(),
        context.stress_core_derivative_integrand(), context.stress_core_radial_derivative(),
        context.stress_core_derivative(), context.stress_weights(), stress_6);
}

StressStatus context_stress_ewald(CpuCalculationContext& context, double ewald_reciprocal_energy,
                                  double total_charge, std::size_t g_count, std::size_t pair_count,
                                  std::span<double> stress_6) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    assert(g_count <= context.stress_ewald_g_capacity() && "g_count 超出 Ewald G 球容量");
    assert(pair_count <= context.stress_ewald_pair_capacity() && "pair_count 超出 pair 列表容量");
    return calc_stress_ewald(context.comm(), context.stress_ewald_structure_factor().first(g_count),
                             context.stress_ewald_g_cart().first(3U * g_count),
                             context.stress_ewald_g_squared().first(g_count),
                             context.stress_alpha(), ewald_reciprocal_energy, total_charge,
                             context.volume(), context.stress_pair_vectors().first(3U * pair_count),
                             context.stress_pair_distances().first(pair_count),
                             context.stress_pair_charge_products().first(pair_count),
                             context.stress_ewald_weights(), stress_6);
}

// ---- 18f：自旋 / GGA 的 XC 应力三项（公式零改，只搬参）--------------------------------
//
// 三个包装的**共同口径**：per-channel 场是调用方给的实空间 slab（本 rank 的 density slab
// 长度 = nplane_local·nx·ny），与 Python 参考 stress_xc_spin.py 的 `(npt, …)` 数组同源；
// `npt` 一律是**全局**网格点数（Ω/npt 测度只在归约后除一次，与 calc_stress_xc 同式）。
// 空 slab（npt_loc == 0）是合法退化：核仍参与集合通信，结果为 0（见 stress.h）。

StressStatus context_stress_xc_spin(CpuCalculationContext& context,
                                    double exchange_correlation_energy,
                                    std::span<const double> vxc_spin,
                                    std::span<const double> rho_spin, std::span<double> stress_6) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    const std::size_t slab = context.nplane_local() * context.ngrid_x() * context.ngrid_y();
    assert(vxc_spin.size() == 2U * slab && "vxc_spin 须为 2·slab（[up, down]）");
    assert(rho_spin.size() == 2U * slab && "rho_spin 须为 2·slab（[up, down]）");
    const std::size_t npt = context.ngrid_x() * context.ngrid_y() * context.ngrid_z();
    return calc_stress_xc_spin(context.comm(), exchange_correlation_energy, vxc_spin.first(slab),
                               rho_spin.first(slab), vxc_spin.subspan(slab, slab),
                               rho_spin.subspan(slab, slab), context.volume(), npt, stress_6);
}

StressStatus context_stress_gga_flux(CpuCalculationContext& context, std::span<const double> flux,
                                     std::span<const double> gradient, std::span<double> stress_6) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    const std::size_t slab = context.nplane_local() * context.ngrid_x() * context.ngrid_y();
    assert(flux.size() == 3U * slab && "flux 须为 3·slab（[x, y, z]）");
    assert(gradient.size() == 3U * slab && "gradient 须为 3·slab（[x, y, z]）");
    const std::size_t npt = context.ngrid_x() * context.ngrid_y() * context.ngrid_z();
    return calc_stress_gga_flux(context.comm(), flux.first(slab), flux.subspan(slab, slab),
                                flux.subspan(2U * slab, slab), gradient.first(slab),
                                gradient.subspan(slab, slab), gradient.subspan(2U * slab, slab),
                                context.volume(), npt, stress_6);
}

StressStatus context_stress_flux_spin(CpuCalculationContext& context, std::span<const double> flux,
                                      std::span<const double> gradient,
                                      std::span<double> stress_6) {
    require_stress(context);
    assert(stress_6.size() == 6 && "stress_6 须为 6");
    const std::size_t slab = context.nplane_local() * context.ngrid_x() * context.ngrid_y();
    assert(flux.size() == 6U * slab && "flux 须为 6·slab（[up_xyz, down_xyz]）");
    assert(gradient.size() == 6U * slab && "gradient 须为 6·slab（[up_xyz, down_xyz]）");
    const std::size_t npt = context.ngrid_x() * context.ngrid_y() * context.ngrid_z();
    return calc_stress_flux_spin(
        context.comm(), flux.first(slab), flux.subspan(slab, slab), flux.subspan(2U * slab, slab),
        flux.subspan(3U * slab, slab), flux.subspan(4U * slab, slab), flux.subspan(5U * slab, slab),
        gradient.first(slab), gradient.subspan(slab, slab), gradient.subspan(2U * slab, slab),
        gradient.subspan(3U * slab, slab), gradient.subspan(4U * slab, slab),
        gradient.subspan(5U * slab, slab), context.volume(), npt, stress_6);
}

// ---- wave-14/25c-1：pwproj 投影驻留绑定（纯提取参数 → 既有核；无 fusion、无通信）-------------

void context_pwproj(CpuCalculationContext& context, std::size_t ik) {
    assert(context.setup_done() && "context_pwproj 须先 setup");
    assert(context.kb_ready() && "context_pwproj 须先 prepare_kb（g_shifted）");
    assert(context.forces_ready() && "context_pwproj 须先 prepare_forces（positions）");
    assert(context.pwproj_ready() && "context_pwproj 须先 prepare_pwproj");
    assert(ik < context.nk() && "context_pwproj 的 k 点下标越界");

    const std::size_t ng = context.map_wave(ik).ngmax;
    const std::size_t column_total = context.pwproj_column_total();
    std::span<Complex> output = context.pwproj_p(ik);
    assert(output.size() == ng * column_total && "pwproj_p(ik) 须为 (ng_w(ik), Σ_κ ncol_κ)");
    if (ng == 0U || column_total == 0U) {
        return; // 空球 / 零通道退化：无列可写（scratch 也不必触碰；核契约同样允许空输入）
    }

    const std::size_t nspecies = context.pwproj_nspecies();
    const std::span<const double> positions = context.positions();
    const std::span<const double> g_shifted = context.g_shifted(ik);
    // scratch 按 pwproj.h 契约精确裁到本次 ng / 网格 / 块长（容量是上界，长度必须精确）。
    std::span<double> g_norm = context.pwproj_g_norm().first(ng);
    std::span<double> unit_vectors = context.pwproj_unit_vectors().first(3U * ng);
    std::span<double> radial_fourier = context.pwproj_radial_fourier().first(ng);
    std::span<double> harmonic = context.pwproj_harmonic().first(ng);

    std::size_t column_offset = 0U;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t columns = context.pwproj_columns(kappa);
        if (columns > 0U) {
            const std::span<double> grid_radius = context.pwproj_grid_radius(kappa);
            std::span<double> integrand = context.pwproj_integrand().first(grid_radius.size());
            // 单物种直接写 pwproj_p（无中转）；多物种逐块写 block scratch 再散播到列块。
            std::span<Complex> block =
                nspecies == 1U ? output : context.pwproj_block().first(ng * columns);
            calc_pwproj(context.pwproj_radial(kappa), context.pwproj_angular_momenta(kappa),
                        context.pwproj_radial_indices(kappa), positions, g_shifted, grid_radius,
                        context.pwproj_grid_weights(kappa), g_norm, unit_vectors, integrand,
                        radial_fourier, harmonic, block);
            if (nspecies != 1U) {
                for (std::size_t row = 0; row < ng; ++row) {
                    std::copy_n(block.begin() + static_cast<std::ptrdiff_t>(row * columns), columns,
                                output.begin() + static_cast<std::ptrdiff_t>(row * column_total +
                                                                             column_offset));
                }
            }
        }
        column_offset += columns;
    }
}

// ---- wave-14/25d-1：KB 序 P 就地算（pwproj → 列序置换 → 既有 kb_p；纯索引重排） -------------

void context_kb_from_pwproj(CpuCalculationContext& context, std::size_t ik) {
    assert(context.setup_done() && "context_kb_from_pwproj 须先 setup");
    assert(context.kb_ready() && "context_kb_from_pwproj 须先 prepare_kb（kb_p 槽）");
    assert(context.forces_ready() && "context_kb_from_pwproj 须先 prepare_forces（positions）");
    assert(context.pwproj_ready() && "context_kb_from_pwproj 须先 prepare_pwproj");
    assert(context.kb_from_pwproj_ready() &&
           "context_kb_from_pwproj 须先 prepare_kb_from_pwproj（列序置换表）");
    assert(ik < context.nk() && "context_kb_from_pwproj 的 k 点下标越界");

    // ① pwproj 驻留侧算 P（覆盖写 pwproj_p(ik)；数值唯一来源 = 既有 calc_pwproj）。
    context_pwproj(context, ik);

    // ② 纯索引重排：kb_p(ik) 的第 j 列 ← pwproj_p(ik) 的第 columns[j] 列（行序不动）。
    const std::size_t ng = context.map_wave(ik).ngmax;
    const std::size_t rank = context.kb_rank();
    const std::size_t column_total = context.pwproj_column_total();
    std::span<Complex> target = context.kb_p(ik);
    const std::span<const Complex> source = context.pwproj_p(ik);
    const std::span<const std::size_t> columns = context.kb_from_pwproj_columns();
    assert(target.size() == ng * rank && "kb_p(ik) 须为 (ng_w(ik), kb_rank())");
    assert(source.size() == ng * column_total && "pwproj_p(ik) 须为 (ng_w(ik), Σ_κ ncol_κ)");
    assert(columns.size() == rank && "列序置换表长须等于 kb_rank()");
    if (ng == 0U || rank == 0U) {
        return; // 空球 / 零秩退化：无元素可写（scratch 也不必触碰）
    }
    for (std::size_t row = 0; row < ng; ++row) {
        const Complex* input = source.data() + row * column_total;
        Complex* output = target.data() + row * rank;
        for (std::size_t column = 0; column < rank; ++column) {
            output[column] = input[columns[column]];
        }
    }
}

} // namespace adm
