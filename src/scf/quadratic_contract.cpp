#include "adm/scf/quadratic_contract.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <vector>

#include "adm/parallel/comm_ops.h"

namespace adm {
namespace {

using Complex = std::complex<double>;

bool finite_values(std::span<const double> values) {
    for (const double value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

bool finite_complex(std::span<const Complex> values) {
    for (const Complex& value : values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            return false;
        }
    }
    return true;
}

bool quadratic_shapes_valid(std::span<const Complex> projection,
                            std::span<const std::span<const double>> blocks,
                            std::span<const std::size_t> block_offsets,
                            std::span<const double> band_weights, std::size_t& rank,
                            std::size_t& band_count) {
    if (blocks.size() + 1U != block_offsets.size() || block_offsets[0] != 0U) {
        return false;
    }
    rank = block_offsets.back();
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        if (block_offsets[block + 1U] < block_offsets[block]) {
            return false;
        }
        const std::size_t width = block_offsets[block + 1U] - block_offsets[block];
        if (blocks[block].size() != width * width) {
            return false;
        }
    }
    if (rank == 0U) {
        if (!projection.empty() || !band_weights.empty()) {
            return false;
        }
        band_count = 0U;
        return true;
    }
    if (projection.size() % rank != 0U) {
        return false;
    }
    band_count = projection.size() / rank;
    return band_weights.size() == band_count;
}

} // namespace

BoxForceStatus calc_quadratic_form_value(
    std::span<const Complex> projection, std::span<const std::span<const double>> blocks,
    std::span<const std::size_t> block_offsets, std::span<const double> band_weights,
    double normalization, std::span<double> energy_slot) {
    if (energy_slot.size() != 1U || block_offsets.empty() || !std::isfinite(normalization)) {
        return BoxForceStatus::BAD_SHAPE;
    }
    std::size_t rank = 0U;
    std::size_t band_count = 0U;
    if (!quadratic_shapes_valid(projection, blocks, block_offsets, band_weights, rank,
                                band_count)) {
        return BoxForceStatus::BAD_SHAPE;
    }
    if (!finite_values(band_weights) || !finite_complex(projection)) {
        return BoxForceStatus::BAD_VALUE;
    }
    for (const std::span<const double> block : blocks) {
        if (!finite_values(block)) {
            return BoxForceStatus::BAD_VALUE;
        }
    }
    energy_slot[0] = 0.0;
    if (band_count == 0U || rank == 0U) {
        return BoxForceStatus::OK;
    }
    // 与 calc_quadratic_force_contraction 逐行同序的块乘：band → block → target → source。
    std::vector<Complex> projected(band_count * rank, Complex{});
    for (std::size_t band = 0; band < band_count; ++band) {
        const Complex* band_input = projection.data() + band * rank;
        Complex* band_output = projected.data() + band * rank;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            const std::size_t begin = block_offsets[block];
            const std::size_t width = block_offsets[block + 1U] - begin;
            const double* coupling = blocks[block].data();
            for (std::size_t target = 0; target < width; ++target) {
                const double* row = coupling + target * width;
                Complex total{};
                for (std::size_t source = 0; source < width; ++source) {
                    total += row[source] * band_input[begin + source];
                }
                band_output[begin + target] = total;
            }
        }
    }
    double energy = 0.0;
    for (std::size_t band = 0; band < band_count; ++band) {
        const double weight = band_weights[band];
        if (weight == 0.0) {
            continue;
        }
        const Complex* band_input = projection.data() + band * rank;
        const Complex* band_output = projected.data() + band * rank;
        double band_energy = 0.0;
        for (std::size_t column = 0; column < rank; ++column) {
            band_energy += (std::conj(band_input[column]) * band_output[column]).real();
        }
        energy += weight * band_energy;
    }
    energy_slot[0] = normalization * energy;
    return BoxForceStatus::OK;
}

FormFactorForceStatus calc_field_form_factor(
    const CommunicationDomain& cd, std::span<const double> atom_positions,
    std::span<const double> g_cart, std::span<const Complex> field_g,
    std::span<const Complex> form_factor, double volume, double normalization,
    std::span<double> force_work, std::span<double> force_result, std::span<double> energy_slot) {
    if (energy_slot.size() != 1U || !std::isfinite(normalization)) {
        return FormFactorForceStatus::BAD_VALUE;
    }
    const FormFactorForceStatus force_status = calc_form_factor_force(
        cd, atom_positions, g_cart, field_g, form_factor, volume, force_work, force_result);
    if (force_status != FormFactorForceStatus::OK) {
        return force_status;
    }
    const std::size_t natom = atom_positions.size() / 3U;
    const std::size_t npt = g_cart.size() / 3U;
    for (double& value : force_result) {
        value *= normalization;
    }
    if (natom == 0U || npt == 0U) {
        energy_slot[0] = 0.0;
        return FormFactorForceStatus::OK;
    }
    double local_energy = 0.0;
    for (std::size_t ig = 0; ig < npt; ++ig) {
        const double* g_row = g_cart.data() + ig * 3U;
        double phase_real = 0.0;
        double phase_sine = 0.0;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double* position = atom_positions.data() + atom * 3U;
            const double theta = g_row[0] * position[0] + g_row[1] * position[1] +
                                 g_row[2] * position[2];
            phase_real += std::cos(theta);
            phase_sine -= std::sin(theta);
        }
        const Complex weight = std::conj(field_g[ig]) * form_factor[ig];
        local_energy += (weight * Complex(phase_real, phase_sine)).real();
    }
    local_energy *= -normalization * volume;
    allreduce(cd, &local_energy, energy_slot.data(), 1);
    return FormFactorForceStatus::OK;
}

} // namespace adm
