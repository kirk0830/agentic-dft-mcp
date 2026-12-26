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

BoxForceStatus calc_quadratic_force_contraction(
    std::span<const Complex> projection, std::span<const Complex> projection_gradient,
    std::span<const std::span<const double>> blocks, std::span<const std::size_t> block_offsets,
    std::span<const std::int32_t> atom_of_column, std::span<const double> band_weights,
    double normalization, std::size_t natom, std::span<double> force_result) {
    const std::size_t rank = atom_of_column.size();
    if (blocks.size() + 1U != block_offsets.size() || force_result.size() != 3U * natom) {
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
            projection_gradient.size() != 3U * band_count * rank) {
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
        const Complex* u_band = projection_gradient.data() + band * rank * 3U;
        for (std::size_t column = 0; column < rank; ++column) {
            const Complex& d_value = d_band[column];
            double* target =
                force_result.data() + 3U * static_cast<std::size_t>(atom_of_column[column]);
            for (std::size_t component = 0; component < 3U; ++component) {
                const Complex& u_value = u_band[column * 3U + component];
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
        calc_short_radial_fourier(box_short_splines_[kappa], nodes, box_rc_[kappa], q_unique,
                                  radial_fourier);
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

} // namespace adm
