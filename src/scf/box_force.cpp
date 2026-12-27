#include "adm/scf/box_force.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/pw/box_cache.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/ewald.h"
#include "adm/scf/forces.h"
#include "adm/scf/potential.h"
#include "adm/scf/stress.h"

namespace adm {
namespace {

using Complex = std::complex<double>;

bool is_finite(double value) {
    return std::isfinite(value);
}

bool finite_values(std::span<const double> values) {
    for (const double value : values) {
        if (!is_finite(value)) {
            return false;
        }
    }
    return true;
}

bool finite_complex(std::span<const Complex> values) {
    for (const Complex& value : values) {
        if (!is_finite(value.real()) || !is_finite(value.imag())) {
            return false;
        }
    }
    return true;
}

} // namespace

BoxForceStatus calc_gradient_table_force(std::span<const Complex> psi_points,
                                         std::span<const double> point_weights,
                                         std::span<const double> gradient_table,
                                         std::span<const std::int32_t> atom_of_point,
                                         std::span<const double> band_weights, double normalization,
                                         std::size_t natom, std::span<double> force_result) {
    const std::size_t point_count = point_weights.size();
    if (gradient_table.size() != 3U * point_count || atom_of_point.size() != point_count ||
        force_result.size() != 3U * natom) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (point_count == 0U) {
        if (!psi_points.empty() || band_weights.size() != psi_points.size()) {
            return BoxForceStatus::BAD_SHAPE;
        }
    } else if (psi_points.size() % point_count != 0U ||
               band_weights.size() != psi_points.size() / point_count) {
        return BoxForceStatus::BAD_SHAPE;
    }
    const std::size_t band_count = band_weights.size();
    if (!is_finite(normalization) || !finite_values(point_weights) ||
        !finite_values(gradient_table) || !finite_values(band_weights) ||
        !finite_complex(psi_points)) {
        return BoxForceStatus::BAD_VALUE;
    }
    for (const std::int32_t atom : atom_of_point) {
        if (atom < 0 || static_cast<std::size_t>(atom) >= natom) {
            return BoxForceStatus::BAD_VALUE;
        }
    }
    std::fill(force_result.begin(), force_result.end(), 0.0);
    for (std::size_t point = 0; point < point_count; ++point) {
        double density_weight = 0.0;
        for (std::size_t band = 0; band < band_count; ++band) {
            const double weight = band_weights[band];
            if (weight == 0.0) {
                continue;
            }
            const Complex& value = psi_points[band * point_count + point];
            density_weight += weight * std::norm(value);
        }
        if (density_weight == 0.0) {
            continue;
        }
        const double factor = normalization * point_weights[point] * density_weight;
        double* target = force_result.data() + 3U * static_cast<std::size_t>(atom_of_point[point]);
        target[0] += factor * gradient_table[3U * point];
        target[1] += factor * gradient_table[3U * point + 1U];
        target[2] += factor * gradient_table[3U * point + 2U];
    }
    return BoxForceStatus::OK;
}

BoxForceStatus calc_gradient_outer_stress(std::span<const Complex> psi_points,
                                          std::span<const double> point_weights,
                                          std::span<const double> gradient_table,
                                          std::span<const double> offset_vectors,
                                          std::span<const double> band_weights,
                                          double normalization, std::span<double> stress_6) {
    const std::size_t point_count = point_weights.size();
    if (stress_6.size() != 6U || gradient_table.size() != 3U * point_count ||
        offset_vectors.size() != 3U * point_count) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (point_count == 0U) {
        if (!psi_points.empty() || band_weights.size() != psi_points.size()) {
            return BoxForceStatus::BAD_SHAPE;
        }
    } else if (psi_points.size() % point_count != 0U ||
               band_weights.size() != psi_points.size() / point_count) {
        return BoxForceStatus::BAD_SHAPE;
    }
    const std::size_t band_count = band_weights.size();
    if (!is_finite(normalization) || !finite_values(point_weights) ||
        !finite_values(gradient_table) || !finite_values(offset_vectors) ||
        !finite_values(band_weights) || !finite_complex(psi_points)) {
        return BoxForceStatus::BAD_VALUE;
    }
    std::fill(stress_6.begin(), stress_6.end(), 0.0);
    for (std::size_t point = 0; point < point_count; ++point) {
        double density_weight = 0.0;
        for (std::size_t band = 0; band < band_count; ++band) {
            const double weight = band_weights[band];
            if (weight == 0.0) {
                continue;
            }
            const Complex& value = psi_points[band * point_count + point];
            density_weight += weight * std::norm(value);
        }
        if (density_weight == 0.0) {
            continue;
        }
        const double factor = normalization * point_weights[point] * density_weight;
        const double* gradient = gradient_table.data() + 3U * point;
        const double* offset = offset_vectors.data() + 3U * point;
        stress_6[0] += factor * gradient[0] * offset[0];
        stress_6[1] += factor * gradient[1] * offset[1];
        stress_6[2] += factor * gradient[2] * offset[2];
        stress_6[3] += factor * 0.5 * (gradient[1] * offset[2] + gradient[2] * offset[1]);
        stress_6[4] += factor * 0.5 * (gradient[0] * offset[2] + gradient[2] * offset[0]);
        stress_6[5] += factor * 0.5 * (gradient[0] * offset[1] + gradient[1] * offset[0]);
    }
    return BoxForceStatus::OK;
}

BoxForceStatus calc_quadratic_force_contraction(
    std::span<const Complex> projection, std::span<const Complex> projection_gradient,
    std::span<const std::span<const double>> blocks, std::span<const std::size_t> block_offsets,
    std::span<const std::int32_t> atom_of_column, std::span<const double> band_weights,
    double normalization, std::size_t natom, std::span<double> force_result,
    std::size_t ncomp) {
    const std::size_t rank = atom_of_column.size();
    if (ncomp == 0U || blocks.size() + 1U != block_offsets.size() ||
        force_result.size() != ncomp * natom) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (block_offsets[0] != 0U || block_offsets.back() != rank) {
        return BoxForceStatus::BAD_SHAPE;
    }
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        if (block_offsets[block + 1U] < block_offsets[block]) {
            return BoxForceStatus::BAD_SHAPE;
        }
        const std::size_t width = block_offsets[block + 1U] - block_offsets[block];
        if (blocks[block].size() != width * width) {
            return BoxForceStatus::BAD_SHAPE;
        }
    }
    std::size_t band_count = band_weights.size();
    if (rank == 0U) {
        if (!projection.empty() || !projection_gradient.empty()) {
            return BoxForceStatus::BAD_SHAPE;
        }
    } else {
        if (projection.size() % rank != 0U) {
            return BoxForceStatus::BAD_SHAPE;
        }
        band_count = projection.size() / rank;
        if (band_weights.size() != band_count ||
            projection_gradient.size() != ncomp * band_count * rank) {
            return BoxForceStatus::BAD_SHAPE;
        }
    }
    if (!is_finite(normalization) || !finite_values(band_weights) || !finite_complex(projection) ||
        !finite_complex(projection_gradient)) {
        return BoxForceStatus::BAD_VALUE;
    }
    for (const std::span<const double> block : blocks) {
        if (!finite_values(block)) {
            return BoxForceStatus::BAD_VALUE;
        }
    }
    for (const std::int32_t atom : atom_of_column) {
        if (atom < 0 || static_cast<std::size_t>(atom) >= natom) {
            return BoxForceStatus::BAD_VALUE;
        }
    }
    std::fill(force_result.begin(), force_result.end(), 0.0);
    if (rank == 0U || band_count == 0U) {
        return BoxForceStatus::OK;
    }
    std::vector<Complex> d_projection(band_count * rank, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        const Complex* projection_band = projection.data() + band * rank;
        Complex* d_band = d_projection.data() + band * rank;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            const std::size_t begin = block_offsets[block];
            const std::size_t width = block_offsets[block + 1U] - begin;
            const double* coupling = blocks[block].data();
            for (std::size_t target = 0; target < width; ++target) {
                const double* row = coupling + target * width;
                Complex total{};
                for (std::size_t source = 0; source < width; ++source) {
                    total += row[source] * projection_band[begin + source];
                }
                d_band[begin + target] = total;
            }
        }
    }
    for (std::size_t band = 0; band < band_count; ++band) {
        const double weight = band_weights[band];
        if (weight == 0.0) {
            continue;
        }
        const Complex* d_band = d_projection.data() + band * rank;
        const Complex* u_band = projection_gradient.data() + band * rank * ncomp;
        for (std::size_t column = 0; column < rank; ++column) {
            const Complex& d_value = d_band[column];
            double* target = force_result.data() +
                             ncomp * static_cast<std::size_t>(atom_of_column[column]);
            for (std::size_t component = 0; component < ncomp; ++component) {
                const Complex& u_value = u_band[column * ncomp + component];
                target[component] += normalization * weight *
                                     (std::conj(d_value) * u_value).real();
            }
        }
    }
    return BoxForceStatus::OK;
}

BoxForceStatus CpuCalculationContext::box_hamiltonian_forces_lr(std::span<double> force_result) {
    assert(setup_done() && "box_hamiltonian_forces_lr 须在 setup 之后");
    assert(forces_ready_ && "box_hamiltonian_forces_lr 须先 prepare_forces");
    assert(potential_ready_ && "box_hamiltonian_forces_lr 须先 prepare_potential");
    assert(box_cache_ready() && "box_hamiltonian_forces_lr 须先 prepare_box_cache（S1 v_sr）");
    assert(force_result.size() == 3U * natom_forces_ &&
           "box_hamiltonian_forces_lr 输出须为 (natom,3)");
    const std::size_t natom = natom_forces_;
    const std::size_t ng = ng_local_density_;
    if (natom == 0U || ng == 0U) {
        return BoxForceStatus::OK;
    }
    std::vector<double> g_cart(3U * ng, 0.0);
    std::vector<double> g_squared(ng, 0.0);
    std::vector<double> kinetic(ng, 0.0);
    calc_g_squared_kinetic(map_density_, std::span<const double, 9U>(reciprocal_.data(), 9U),
                           std::span<double>(g_cart.data(), g_cart.size()),
                           std::span<double>(g_squared.data(), g_squared.size()),
                           std::span<double>(kinetic.data(), kinetic.size()));
    std::vector<double> q_row(ng, 0.0);
    for (std::size_t row = 0; row < ng; ++row) {
        q_row[row] = std::sqrt(g_squared[row]);
    }
    std::vector<double> q_unique(q_row);
    std::sort(q_unique.begin(), q_unique.end());
    q_unique.erase(std::unique(q_unique.begin(), q_unique.end()), q_unique.end());
    std::vector<std::size_t> q_index(ng, 0U);
    for (std::size_t row = 0; row < ng; ++row) {
        q_index[row] = static_cast<std::size_t>(
            std::lower_bound(q_unique.begin(), q_unique.end(), q_row[row]) - q_unique.begin());
    }
    const std::span<const Complex> rho =
        std::span<const Complex>(rho_g_.data(), ng_local_density_);
    const std::span<const double> positions_span = positions();
    const std::size_t species_count = box_short_splines_.size();
    std::vector<double> species_positions;
    std::vector<double> radial_fourier(q_unique.size(), 0.0);
    std::vector<Complex> form_factor(ng, Complex{});
    for (std::size_t kappa = 0; kappa < species_count; ++kappa) {
        species_positions.clear();
        for (std::size_t atom = 0; atom < natom; ++atom) {
            if (static_cast<std::size_t>(box_species_[atom]) != kappa) {
                continue;
            }
            species_positions.push_back(positions_span[3U * atom]);
            species_positions.push_back(positions_span[3U * atom + 1U]);
            species_positions.push_back(positions_span[3U * atom + 2U]);
        }
        if (species_positions.empty()) {
            continue;
        }
        const std::span<double> nodes_span = pwproj_grid_radius(kappa);
        const std::span<const double> nodes(nodes_span.data(), nodes_span.size());
        // U1：v_sr 样条节点 = 均匀 sr 网格（`box_short_nodes_`，与 S1/`vloc_lr` 同源）。
        const Buffer<double>& short_node_table = box_short_nodes_.at(kappa);
        const std::span<const double> short_nodes(short_node_table.data(),
                                                  short_node_table.size());
        calc_short_radial_fourier(box_short_splines_[kappa], short_nodes, box_rc_[kappa],
                                  q_unique, radial_fourier);
        const std::span<const Complex> vloc = vloc_form_factor(kappa);
        const double inverse_volume = 1.0 / volume_;
        for (std::size_t row = 0; row < ng; ++row) {
            const double correction = radial_fourier[q_index[row]] * inverse_volume;
            form_factor[row] = vloc[row] - Complex(correction, 0.0);
        }
        const std::size_t subset_atoms = species_positions.size() / 3U;
        const std::span<double> work(force_work_.data(), 3U * subset_atoms);
        const std::span<double> part(force_component_.data(), 3U * subset_atoms);
        const FormFactorForceStatus status = calc_form_factor_force(
            cd_, std::span<const double>(species_positions.data(), species_positions.size()),
            g_cart, rho, form_factor, volume_, work, part);
        if (status != FormFactorForceStatus::OK) {
            return BoxForceStatus::BAD_VALUE;
        }
        std::size_t subset_index = 0U;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            if (static_cast<std::size_t>(box_species_[atom]) != kappa) {
                continue;
            }
            for (std::size_t component = 0; component < 3U; ++component) {
                force_result[3U * atom + component] += part[3U * subset_index + component];
            }
            ++subset_index;
        }
    }
    return BoxForceStatus::OK;
}

BoxForceStatus CpuCalculationContext::box_hamiltonian_forces_ewald(double alpha,
                                                                   std::span<double> force_result) {
    assert(setup_done() && "box_hamiltonian_forces_ewald 须在 setup 之后");
    assert(forces_ready_ && "box_hamiltonian_forces_ewald 须先 prepare_forces");
    assert(force_result.size() == 3U * natom_forces_ &&
           "box_hamiltonian_forces_ewald 输出须为 (natom,3)");
    const std::size_t natom = natom_forces_;
    const std::size_t capacity = ewald_g_squared_.size();
    const std::span<double> work(force_work_.data(), 3U * natom);
    const std::span<double> part(force_component_.data(), 3U * natom);
    const EwaldStatus status = calc_force_ewald(
        cd_, std::span<const double, 9U>(lattice_.data(), 9U),
        std::span<const double>(positions_.data(), 3U * natom),
        std::span<const double>(charges_.data(), natom), cutoff_rho_hartree_, alpha,
        std::span<double>(ewald_g_cart_.data(), 3U * capacity),
        std::span<double>(ewald_g_squared_.data(), capacity),
        std::span<Complex>(ewald_charge_structure_factor_.data(), capacity), work, part);
    if (status != EwaldStatus::OK) {
        return BoxForceStatus::BAD_VALUE;
    }
    for (std::size_t index = 0; index < 3U * natom; ++index) {
        force_result[index] += part[index];
    }
    return BoxForceStatus::OK;
}

BoxForceStatus calc_box_forces_parts(
    CpuCalculationContext& context, std::size_t ik, bool kb_spherical, const BoxHpsiLayout& layout,
    std::span<const double> band_weights, double alpha, std::span<double> force_result,
    std::span<double> short_part, std::span<double> kb_part, std::span<double> long_part,
    std::span<double> ewald_part) {
    const std::size_t natom = context.forces_natom();
    const std::size_t total = 3U * natom;
    if (force_result.size() != total || short_part.size() != total || kb_part.size() != total ||
        long_part.size() != total || ewald_part.size() != total) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (ik >= context.nk()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    const std::size_t band_count = band_weights.size();
    if (band_count > context.nband()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (!finite_values(band_weights) || !is_finite(alpha) ||
        (alpha > 0.0 && !is_finite(alpha))) {
        return BoxForceStatus::BAD_VALUE;
    }
    const std::size_t band_total = context.nband();
    const std::size_t ng = context.map_wave(ik).ngmax;
    const std::span<Complex> wfc = context.wfc(ik);
    if (wfc.size() != band_total * ng) {
        return BoxForceStatus::BAD_SHAPE;
    }
    std::fill(short_part.begin(), short_part.end(), 0.0);
    std::fill(kb_part.begin(), kb_part.end(), 0.0);
    if (band_count > 0U) {
        const std::shared_ptr<BoxDomainPlan> plan = ensure_box_domain_plan(context);
        DenseMatrix coefficients(
            band_count, ng, ng,
            std::span<Complex>(const_cast<Complex*>(wfc.data()), band_count * ng));
        box_domain_forces(context, ik, kb_spherical, layout, plan, coefficients, band_weights,
                          short_part, kb_part);
    }
    std::vector<double> short_global(total, 0.0);
    std::vector<double> kb_global(total, 0.0);
    if (total > 0U) {
        if (context.comm().size() == 1) {
            short_global = std::vector<double>(short_part.begin(), short_part.end());
            kb_global = std::vector<double>(kb_part.begin(), kb_part.end());
        } else {
            allreduce(context.comm(), short_part.data(), short_global.data(), total);
            allreduce(context.comm(), kb_part.data(), kb_global.data(), total);
        }
    }
    for (std::size_t index = 0; index < total; ++index) {
        short_part[index] = short_global[index];
        kb_part[index] = kb_global[index];
    }
    std::fill(long_part.begin(), long_part.end(), 0.0);
    std::fill(ewald_part.begin(), ewald_part.end(), 0.0);
    const BoxForceStatus lr_status = context.box_hamiltonian_forces_lr(long_part);
    if (lr_status != BoxForceStatus::OK) {
        return lr_status;
    }
    const BoxForceStatus ewald_status = context.box_hamiltonian_forces_ewald(alpha, ewald_part);
    if (ewald_status != BoxForceStatus::OK) {
        return ewald_status;
    }
    for (std::size_t index = 0; index < total; ++index) {
        force_result[index] = short_part[index] + kb_part[index] + long_part[index] +
                              ewald_part[index];
    }
    return BoxForceStatus::OK;
}

BoxForceStatus calc_box_hamiltonian_forces(CpuCalculationContext& context, std::size_t ik,
                                           bool kb_spherical, const BoxHpsiLayout& layout,
                                           std::span<const double> band_weights, double alpha,
                                           std::span<double> force_result) {
    const std::size_t natom = context.forces_natom();
    const std::size_t total = 3U * natom;
    if (force_result.size() != total || ik >= context.nk()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    const std::size_t band_count = band_weights.size();
    if (band_count > context.nband()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (!finite_values(band_weights) || !is_finite(alpha)) {
        return BoxForceStatus::BAD_VALUE;
    }
    const std::size_t band_total = context.nband();
    const std::size_t ng = context.map_wave(ik).ngmax;
    const std::span<Complex> wfc = context.wfc(ik);
    if (wfc.size() != band_total * ng) {
        return BoxForceStatus::BAD_SHAPE;
    }
    std::fill(force_result.begin(), force_result.end(), 0.0);
    std::vector<double> short_part(total, 0.0);
    std::vector<double> kb_part(total, 0.0);
    if (band_count > 0U) {
        const std::shared_ptr<BoxDomainPlan> plan = ensure_box_domain_plan(context);
        DenseMatrix coefficients(
            band_count, ng, ng,
            std::span<Complex>(const_cast<Complex*>(wfc.data()), band_count * ng));
        box_domain_forces(context, ik, kb_spherical, layout, plan, coefficients, band_weights,
                          short_part, kb_part);
    }
    std::vector<double> local(total, 0.0);
    for (std::size_t index = 0; index < total; ++index) {
        local[index] = short_part[index] + kb_part[index];
    }
    if (total > 0U) {
        allreduce(context.comm(), local.data(), force_result.data(), total);
    }
    const BoxForceStatus lr_status = context.box_hamiltonian_forces_lr(force_result);
    if (lr_status != BoxForceStatus::OK) {
        return lr_status;
    }
    return context.box_hamiltonian_forces_ewald(alpha, force_result);
}

BoxForceStatus CpuCalculationContext::box_hamiltonian_stress_lr(std::span<double> stress_6) {
    assert(setup_done() && "box_hamiltonian_stress_lr 须在 setup 之后");
    assert(stress_ready_ && "box_hamiltonian_stress_lr 须先 prepare_stress");
    assert(box_cache_ready() && "box_hamiltonian_stress_lr 须先 prepare_box_cache（S1 v_sr）");
    assert(stress_6.size() == 6U && "box_hamiltonian_stress_lr 输出须为 Voigt 6");
    std::fill(stress_6.begin(), stress_6.end(), 0.0);
    const std::size_t ng = ng_local_density_;
    if (ng == 0U) {
        return BoxForceStatus::OK;
    }
    const std::size_t nspecies = box_short_splines_.size();
    if (nspecies < 1U) {
        return BoxForceStatus::OK;
    }
    std::vector<double> g_cart(3U * ng, 0.0);
    std::vector<double> g_squared(ng, 0.0);
    std::vector<double> kinetic(ng, 0.0);
    calc_g_squared_kinetic(map_density_, std::span<const double, 9U>(reciprocal_.data(), 9U),
                           std::span<double>(g_cart.data(), g_cart.size()),
                           std::span<double>(g_squared.data(), g_squared.size()),
                           std::span<double>(kinetic.data(), kinetic.size()));
    std::vector<double> q_row(ng, 0.0);
    for (std::size_t row = 0; row < ng; ++row) {
        q_row[row] = std::sqrt(g_squared[row]);
    }
    std::vector<double> q_unique(q_row);
    std::sort(q_unique.begin(), q_unique.end());
    q_unique.erase(std::unique(q_unique.begin(), q_unique.end()), q_unique.end());
    std::vector<std::size_t> q_index(ng, 0U);
    for (std::size_t row = 0; row < ng; ++row) {
        q_index[row] = static_cast<std::size_t>(
            std::lower_bound(q_unique.begin(), q_unique.end(), q_row[row]) - q_unique.begin());
    }
    const std::span<const Complex> rho =
        std::span<const Complex>(rho_g_.data(), ng_local_density_);
    const double inverse_volume = 1.0 / volume_;
    std::vector<double> radial_fourier(q_unique.size(), 0.0);
    std::vector<double> radial_derivative(q_unique.size(), 0.0);
    std::vector<double> local_derivative(ng, 0.0);
    std::vector<double> long_derivative(ng, 0.0);
    std::vector<Complex> long_form(ng, Complex{});
    std::vector<double> species_stress(6, 0.0);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::span<double> nodes_span = pwproj_grid_radius(kappa);
        const std::span<const double> nodes(nodes_span.data(), nodes_span.size());
        const std::span<double> weights_span = pwproj_grid_weights(kappa);
        const std::span<const double> weights(weights_span.data(), weights_span.size());
        const std::span<double> local_radial = stress_local_radial(kappa);
        const std::span<double> valence = stress_valence_charge(kappa);
        if (valence.size() != 1U || local_radial.size() != nodes.size() ||
            weights.size() != nodes.size()) {
            return BoxForceStatus::BAD_SHAPE;
        }
        const std::span<double> integrand = stress_local_deriv_integrand();
        const std::span<double> radial_scratch = stress_local_radial_derivative();
        const std::span<double> derivative_scratch = stress_local_derivative();
        if (integrand.size() < nodes.size() || radial_scratch.size() < ng ||
            derivative_scratch.size() < ng) {
            return BoxForceStatus::BAD_SHAPE;
        }
        // ① dṽ_loc,κ/dG²（既有径向导数核；含 4π/Ω）
        calc_vloc_derivative(
            g_squared, nodes, weights,
            std::span<const double>(local_radial.data(), local_radial.size()), volume_, valence[0],
            std::span<double>(integrand.data(), nodes.size()),
            std::span<double>(radial_scratch.data(), ng),
            std::span<double>(derivative_scratch.data(), ng));
        for (std::size_t row = 0; row < ng; ++row) {
            local_derivative[row] = derivative_scratch[row];
        }
        // ② dv̂_sr,κ/dG²（同一 8 点 Gauss–Legendre 面板的通用径向样条导数核）与 v̂_sr,κ。
        // U1：v_sr 样条节点 = 均匀 sr 网格（`box_short_nodes_`；`nodes` 仍是 V_loc 的 pwproj 网格）。
        const Buffer<double>& short_node_table = box_short_nodes_.at(kappa);
        const std::span<const double> short_nodes(short_node_table.data(),
                                                  short_node_table.size());
        calc_short_radial_fourier(box_short_splines_[kappa], short_nodes, box_rc_[kappa],
                                  q_unique, radial_fourier);
        radial_fourier_derivative(box_short_splines_[kappa], short_nodes, box_rc_[kappa],
                                  q_unique, radial_derivative);
        const std::span<const Complex> vloc = vloc_form_factor(kappa);
        const std::span<const Complex> structure = stress_structure_factor(kappa);
        if (vloc.size() != ng || structure.size() != ng) {
            return BoxForceStatus::BAD_SHAPE;
        }
        double energy_long = 0.0;
        for (std::size_t row = 0; row < ng; ++row) {
            const std::size_t query_index = q_index[row];
            long_derivative[row] = local_derivative[row] - radial_derivative[query_index] * inverse_volume;
            long_form[row] = vloc[row] - Complex(radial_fourier[query_index] * inverse_volume, 0.0);
            energy_long += std::real(std::conj(rho[row]) * structure[row] * long_form[row]);
        }
        energy_long *= volume_;
        // ρ_g 与结构因子按 G 行分布在各 rank：上式只有本地部分和，须先全局求和再交
        // ``calc_stress_local``（该核把 ``local_energy`` 当**全局标量**只在归约后加一次对角项）。
        if (comm().size() > 1) {
            double energy_global = 0.0;
            allreduce(comm(), &energy_long, &energy_global, 1U);
            energy_long = energy_global;
        }
        // 对角项 −δ·E_lr,κ/Ω 与 canonical ``calc_stress_local`` 同口径：盒 SCF 的 ρ_g 随应变
        // ``1/det F`` 输运（``rho_from_wfc`` 的 1/Ω 归一），E_lr = Ω·Re⟨ρ_g, Ṽ_lr⟩ ∝ 1/det ⟹
        // ∂(1/det) 给 −δ·E_lr/Ω（固定场 FD 实证：输运固定 ρ_g·detF 不变）。
        std::fill(species_stress.begin(), species_stress.end(), 0.0);
        const StressStatus status = calc_stress_local(
            comm(), rho, std::span<const Complex>(structure.data(), structure.size()),
            std::span<const double>(g_cart.data(), g_cart.size()), g_squared, {}, {}, {},
            energy_long, volume_, 0.0, {}, {}, {}, stress_weights(), species_stress,
            std::span<const double>(long_derivative.data(), long_derivative.size()));
        if (status != StressStatus::OK) {
            return BoxForceStatus::BAD_VALUE;
        }
        for (std::size_t component = 0; component < 6U; ++component) {
            stress_6[component] += species_stress[component];
        }
    }
    return BoxForceStatus::OK;
}

namespace {

BoxForceStatus assemble_box_stress(CpuCalculationContext& context, std::size_t ik,
                                   bool kb_spherical, const BoxHpsiLayout& layout,
                                   std::span<const double> band_weights,
                                   std::span<double> short_part, std::span<double> kb_part) {
    std::fill(short_part.begin(), short_part.end(), 0.0);
    std::fill(kb_part.begin(), kb_part.end(), 0.0);
    const std::size_t band_count = band_weights.size();
    if (band_count > context.nband()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (!finite_values(band_weights)) {
        return BoxForceStatus::BAD_VALUE;
    }
    const std::size_t band_total = context.nband();
    const std::size_t ng = context.map_wave(ik).ngmax;
    const std::span<Complex> wfc = context.wfc(ik);
    if (wfc.size() != band_total * ng) {
        return BoxForceStatus::BAD_SHAPE;
    }
    std::vector<double> short_local(6, 0.0);
    std::vector<double> kb_local(6, 0.0);
    double kb_diagonal = 0.0;
    if (band_count > 0U) {
        const std::shared_ptr<BoxDomainPlan> plan = ensure_box_domain_plan(context);
        DenseMatrix coefficients(
            band_count, ng, ng,
            std::span<Complex>(const_cast<Complex*>(wfc.data()), band_count * ng));
        box_domain_stress(context, ik, kb_spherical, layout, plan, coefficients, band_weights,
                          short_local, kb_local, kb_diagonal);
    }
    std::vector<double> local(12, 0.0);
    for (std::size_t index = 0; index < 6U; ++index) {
        local[index] = short_local[index];
        local[6U + index] = kb_local[index];
    }
    std::vector<double> global(12, 0.0);
    if (context.comm().size() == 1) {
        global = local;
    } else {
        allreduce(context.comm(), local.data(), global.data(), local.size());
    }
    for (std::size_t index = 0; index < 6U; ++index) {
        short_part[index] = global[index];
        kb_part[index] = global[6U + index];
    }
    // KB 对角体积项的净标量（全局量）：归约后按一次加（防 P 倍放大）；对角 Voigt 分量 = 0/1/2。
    kb_part[0] += kb_diagonal;
    kb_part[1] += kb_diagonal;
    kb_part[2] += kb_diagonal;
    return BoxForceStatus::OK;
}

} // namespace

BoxForceStatus calc_box_stress_parts(CpuCalculationContext& context, std::size_t ik,
                                     bool kb_spherical, const BoxHpsiLayout& layout,
                                     std::span<const double> band_weights,
                                     std::span<double> stress_6, std::span<double> short_part,
                                     std::span<double> kb_part, std::span<double> long_part) {
    if (stress_6.size() != 6U || short_part.size() != 6U || kb_part.size() != 6U ||
        long_part.size() != 6U || ik >= context.nk()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    const BoxForceStatus status =
        assemble_box_stress(context, ik, kb_spherical, layout, band_weights, short_part, kb_part);
    if (status != BoxForceStatus::OK) {
        return status;
    }
    std::fill(long_part.begin(), long_part.end(), 0.0);
    const BoxForceStatus lr_status = context.box_hamiltonian_stress_lr(long_part);
    if (lr_status != BoxForceStatus::OK) {
        return lr_status;
    }
    for (std::size_t index = 0; index < 6U; ++index) {
        stress_6[index] = short_part[index] + kb_part[index] + long_part[index];
    }
    return BoxForceStatus::OK;
}

BoxForceStatus calc_box_hamiltonian_stress(CpuCalculationContext& context, std::size_t ik,
                                           bool kb_spherical, const BoxHpsiLayout& layout,
                                           std::span<const double> band_weights,
                                           std::span<double> stress_6) {
    if (stress_6.size() != 6U || ik >= context.nk()) {
        return BoxForceStatus::BAD_SHAPE;
    }
    std::vector<double> short_part(6, 0.0);
    std::vector<double> kb_part(6, 0.0);
    const BoxForceStatus status =
        assemble_box_stress(context, ik, kb_spherical, layout, band_weights, short_part, kb_part);
    if (status != BoxForceStatus::OK) {
        return status;
    }
    std::fill(stress_6.begin(), stress_6.end(), 0.0);
    const BoxForceStatus lr_status = context.box_hamiltonian_stress_lr(stress_6);
    if (lr_status != BoxForceStatus::OK) {
        return lr_status;
    }
    for (std::size_t index = 0; index < 6U; ++index) {
        stress_6[index] += short_part[index] + kb_part[index];
    }
    return BoxForceStatus::OK;
}

} // namespace adm
