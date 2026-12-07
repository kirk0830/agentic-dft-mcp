#include "abk/scf/forces.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include "abk/parallel/comm_ops.h"

namespace abk {
namespace {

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

bool finite_complex(std::span<const std::complex<double>> values) {
    for (const std::complex<double> value : values) {
        if (!is_finite(value.real()) || !is_finite(value.imag())) {
            return false;
        }
    }
    return true;
}

//: 输入/scratch 形状与数值的统一校验（各 rank 必须在任何集合通信之前通过）。
FormFactorForceStatus validate_inputs(std::span<const double> atom_positions,
                                      std::span<const double> g_cart,
                                      std::span<const std::complex<double>> field_g,
                                      std::span<const std::complex<double>> form_factor,
                                      double volume, std::span<const double> force_work,
                                      std::span<const double> force_result) {
    if (atom_positions.size() % 3 != 0 || g_cart.size() % 3 != 0) {
        return FormFactorForceStatus::BAD_SHAPE;
    }
    const std::size_t npt = g_cart.size() / 3;
    if (field_g.size() != npt || form_factor.size() != npt ||
        force_work.size() != atom_positions.size() ||
        force_result.size() != atom_positions.size()) {
        return FormFactorForceStatus::BAD_SHAPE;
    }
    if (!is_finite(volume) || !(volume > 0.0)) {
        return FormFactorForceStatus::BAD_VALUE;
    }
    if (!finite_values(atom_positions) || !finite_values(g_cart) || !finite_complex(field_g) ||
        !finite_complex(form_factor)) {
        return FormFactorForceStatus::BAD_VALUE;
    }
    return FormFactorForceStatus::OK;
}

} // namespace

FormFactorForceStatus calc_form_factor_force(const CommunicationDomain& cd,
                                             std::span<const double> atom_positions,
                                             std::span<const double> g_cart,
                                             std::span<const std::complex<double>> field_g,
                                             std::span<const std::complex<double>> form_factor,
                                             double volume, std::span<double> force_work,
                                             std::span<double> force_result) {
    const FormFactorForceStatus valid = validate_inputs(
        atom_positions, g_cart, field_g, form_factor, volume, force_work, force_result);
    if (valid != FormFactorForceStatus::OK) {
        return valid;
    }

    const std::size_t natom = atom_positions.size() / 3;
    const std::size_t npt = g_cart.size() / 3;
    std::fill(force_work.begin(), force_work.end(), 0.0);

    // −Ω Re Σ_G field*·f·(−iG)·e^{−iG·R_a}，逐 G 逐原子 O(1)；Re[weight·(−iG_r)·phase]
    // = G_r·Im[weight·phase]（G=0 时 G_r=0 自然贡献 0）。
    for (std::size_t ig = 0; ig < npt; ++ig) {
        const std::complex<double> weight = -volume * std::conj(field_g[ig]) * form_factor[ig];
        const double* g_row = g_cart.data() + ig * 3;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double* position = atom_positions.data() + atom * 3;
            const double theta =
                g_row[0] * position[0] + g_row[1] * position[1] + g_row[2] * position[2];
            const std::complex<double> phase(std::cos(theta), -std::sin(theta)); // e^{−iG·R_a}
            const double scale = (weight * phase).imag();
            double* target = force_work.data() + atom * 3;
            target[0] += scale * g_row[0];
            target[1] += scale * g_row[1];
            target[2] += scale * g_row[2];
        }
    }

    if (natom > 0) {
        allreduce(cd, force_work.data(), force_result.data(), natom * 3);
    }
    return FormFactorForceStatus::OK;
}

FormFactorForceStatus
calc_force_local(const CommunicationDomain& cd, std::span<const double> atom_positions,
                 std::span<const double> g_cart, std::span<const std::complex<double>> density_g,
                 std::span<const std::complex<double>> vloc_form_factor, double volume,
                 std::span<double> force_work, std::span<double> force_result) {
    return calc_form_factor_force(cd, atom_positions, g_cart, density_g, vloc_form_factor, volume,
                                  force_work, force_result);
}

FormFactorForceStatus
calc_force_nlcc(const CommunicationDomain& cd, std::span<const double> atom_positions,
                std::span<const double> g_cart, std::span<const std::complex<double>> vxc_g,
                std::span<const std::complex<double>> core_form_factor, double volume,
                std::span<double> force_work, std::span<double> force_result) {
    return calc_form_factor_force(cd, atom_positions, g_cart, vxc_g, core_form_factor, volume,
                                  force_work, force_result);
}

} // namespace abk
