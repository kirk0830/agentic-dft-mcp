#include "abk/scf/forces.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include "abk/parallel/comm_ops.h"
#include "abk/scf/kb.h"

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

namespace {

//: 逐 k 列表的形状与数值校验（**任何集合通信之前**完成；各 rank 入参必须一致）。
NonlocalForceStatus validate_nonlocal_inputs(
    std::span<const double> beta_radial, std::span<const int> angular_momenta,
    std::span<const double> projector_coupling, std::span<const double> atom_positions,
    std::span<const double> grid_radius, std::span<const double> grid_weights, double volume,
    std::span<const std::span<const std::complex<double>>> wfc_bands,
    std::span<const std::span<const double>> occupations,
    std::span<const std::span<const double>> g_shifted, std::span<const double> kweights,
    std::span<double> g_norm, std::span<double> unit_vectors, std::span<double> integrand,
    std::span<double> radial_fourier, std::span<double> channel_fourier,
    std::span<std::complex<double>> atom_phase, std::span<std::complex<double>> projectors,
    std::span<double> channel_coupling, std::span<std::complex<double>> projection_local,
    std::span<std::complex<double>> projection, std::span<std::complex<double>> gradient_local,
    std::span<std::complex<double>> gradient, std::span<double> force_result) {
    if (atom_positions.size() % 3 != 0 || force_result.size() != atom_positions.size()) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    const std::size_t nmesh = grid_radius.size();
    const std::size_t number_of_projectors = angular_momenta.size();
    if (grid_weights.size() != nmesh || beta_radial.size() != number_of_projectors * nmesh ||
        projector_coupling.size() != number_of_projectors * number_of_projectors) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    // 同一 l 的多个投影子（H/C/ONCV 赝势的 PP_BETA 就是这种）由共享的 kb_column_rank 正确记账
    // （rank 已含 channel_projectors 因子），本层不再拒绝；只要求各 scratch 按该 rank 预分配。
    const std::size_t nk = g_shifted.size();
    if (wfc_bands.size() != nk || occupations.size() != nk || kweights.size() != nk) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    std::size_t ng_max = 0;
    std::size_t nband_max = 0;
    for (std::size_t ik = 0; ik < nk; ++ik) {
        if (g_shifted[ik].size() % 3 != 0) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
        const std::size_t ng = g_shifted[ik].size() / 3;
        const std::size_t nband = occupations[ik].size();
        if (wfc_bands[ik].size() != nband * ng) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
        ng_max = std::max(ng_max, ng);
        nband_max = std::max(nband_max, nband);
    }
    const std::size_t rank = kb_column_rank(angular_momenta, atom_positions.size() / 3);
    if (g_norm.size() < ng_max || unit_vectors.size() < 3 * ng_max || integrand.size() < nmesh ||
        radial_fourier.size() < number_of_projectors * ng_max ||
        channel_fourier.size() < number_of_projectors * ng_max || atom_phase.size() < ng_max ||
        projectors.size() < ng_max * rank || channel_coupling.size() < rank * rank ||
        projection_local.size() < rank * nband_max || projection.size() < rank * nband_max ||
        gradient_local.size() < 3 * rank * nband_max || gradient.size() < 3 * rank * nband_max) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (!is_finite(volume) || !(volume > 0.0)) {
        return NonlocalForceStatus::BAD_VALUE;
    }
    if (!finite_values(atom_positions) || !finite_values(beta_radial) ||
        !finite_values(projector_coupling) || !finite_values(grid_radius) ||
        !finite_values(grid_weights) || !finite_values(kweights)) {
        return NonlocalForceStatus::BAD_VALUE;
    }
    for (std::size_t ik = 0; ik < nk; ++ik) {
        if (!finite_values(g_shifted[ik]) || !finite_values(occupations[ik]) ||
            !finite_complex(wfc_bands[ik])) {
            return NonlocalForceStatus::BAD_VALUE;
        }
    }
    return NonlocalForceStatus::OK;
}

//: F_a^nl = −(1/Ω)Σ_k w_k Σ_n f_nk Σ_{ij} C_ij Re[conj(u_i)A_j + conj(A_i)u_j] 的二次型。
//: 列序与 calc_kb_factorization 相同（l 升序、m −l..+l、atom、projector），故 C 的 δ_ab 块
//: 在 rank 行上连续 [base, base+channel_projectors)——逐原子累加，绝不会跨原子误耦合。
void accumulate_nonlocal_force(std::span<const int> angular_momenta, std::size_t rank,
                               std::size_t natom, std::size_t nband, double weight,
                               std::span<const double> occupations,
                               std::span<const double> channel_coupling,
                               std::span<const std::complex<double>> projection,
                               std::span<const std::complex<double>> gradient,
                               std::span<double> force_result) {
    int maximum_angular_momentum = -1;
    for (const int value : angular_momenta) {
        maximum_angular_momentum =
            value > maximum_angular_momentum ? value : maximum_angular_momentum;
    }
    std::size_t column = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum_angular_momentum;
         ++angular_momentum) {
        std::size_t channel_projectors = 0;
        for (const int value : angular_momenta) {
            channel_projectors += value == angular_momentum ? 1U : 0U;
        }
        if (channel_projectors == 0) {
            continue;
        }
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            for (std::size_t atom = 0; atom < natom; ++atom) {
                for (std::size_t component = 0; component < 3; ++component) {
                    double quadratic = 0.0;
                    for (std::size_t band = 0; band < nband; ++band) {
                        // 占据 f_nk 只在这里出现**一次**（乘进二次型，不是 f_n²）。
                        const double occupation = occupations[band];
                        if (occupation == 0.0) {
                            continue;
                        }
                        double band_sum = 0.0;
                        for (std::size_t row = 0; row < channel_projectors; ++row) {
                            const std::size_t source = column + row;
                            const std::complex<double>& value_u =
                                gradient[(source * nband + band) * 3 + component];
                            const std::complex<double> value_a = projection[source * nband + band];
                            for (std::size_t other = 0; other < channel_projectors; ++other) {
                                const std::size_t target = column + other;
                                const double coupling = channel_coupling[source * rank + target];
                                if (coupling == 0.0) {
                                    continue;
                                }
                                // conj(u_source)·A_target + conj(A_source)·u_target（两项禁漏）。
                                const std::complex<double> term =
                                    std::conj(value_u) * projection[target * nband + band] +
                                    std::conj(value_a) *
                                        gradient[(target * nband + band) * 3 + component];
                                band_sum += coupling * term.real();
                            }
                        }
                        quadratic += occupation * band_sum;
                    }
                    force_result[atom * 3 + component] -= weight * quadratic;
                }
                column += channel_projectors;
            }
        }
    }
}

} // namespace

NonlocalForceStatus calc_force_nonlocal(
    const CommunicationDomain& cd, std::span<const double> beta_radial,
    std::span<const int> angular_momenta, std::span<const double> projector_coupling,
    std::span<const double> atom_positions, std::span<const double> grid_radius,
    std::span<const double> grid_weights, double volume,
    std::span<const std::span<const std::complex<double>>> wfc_bands,
    std::span<const std::span<const double>> occupations,
    std::span<const std::span<const double>> g_shifted, std::span<const double> kweights,
    std::span<double> g_norm, std::span<double> unit_vectors, std::span<double> integrand,
    std::span<double> radial_fourier, std::span<double> channel_fourier,
    std::span<std::complex<double>> atom_phase, std::span<std::complex<double>> projectors,
    std::span<double> channel_coupling, std::span<std::complex<double>> projection_local,
    std::span<std::complex<double>> projection, std::span<std::complex<double>> gradient_local,
    std::span<std::complex<double>> gradient, std::span<double> force_result) {
    const NonlocalForceStatus valid = validate_nonlocal_inputs(
        beta_radial, angular_momenta, projector_coupling, atom_positions, grid_radius, grid_weights,
        volume, wfc_bands, occupations, g_shifted, kweights, g_norm, unit_vectors, integrand,
        radial_fourier, channel_fourier, atom_phase, projectors, channel_coupling, projection_local,
        projection, gradient_local, gradient, force_result);
    if (valid != NonlocalForceStatus::OK) {
        return valid;
    }

    std::fill(force_result.begin(), force_result.end(), 0.0);
    const std::size_t natom = atom_positions.size() / 3;
    const std::size_t nmesh = grid_radius.size();
    const std::size_t number_of_projectors = angular_momenta.size();
    const std::size_t rank = kb_column_rank(angular_momenta, natom);
    // rank == 0（无投影子）⇒ 本项恒为 0；空 k 列表同理（力已清零）。
    if (rank == 0 || g_shifted.empty()) {
        return NonlocalForceStatus::OK;
    }
    for (std::size_t ik = 0; ik < g_shifted.size(); ++ik) {
        const std::size_t ng = g_shifted[ik].size() / 3;
        const std::size_t nband = occupations[ik].size();
        const std::span<const double> gk = g_shifted[ik];
        const std::span<const std::complex<double>> bands = wfc_bands[ik];

        // ① 复用 calc_kb_factorization 建 P (ng,rank) 与 C (rank,rank)：P 的列就是
        //    side_i^a = β̃·e^{−i(G+k)·R_a}，与 KB 算符（hpsi_kb）同一约定。
        calc_kb_factorization(
            beta_radial, angular_momenta, projector_coupling, atom_positions, gk, grid_radius,
            grid_weights, g_norm.subspan(0, ng), unit_vectors.subspan(0, 3 * ng),
            integrand.subspan(0, nmesh), radial_fourier.subspan(0, number_of_projectors * ng),
            channel_fourier.subspan(0, number_of_projectors * ng), atom_phase.subspan(0, ng),
            projectors.subspan(0, ng * rank), channel_coupling.subspan(0, rank * rank));

        // ② A = Σ_G conj(P)ψ（本地部分和）与 u = i·Σ_G (G+k)conj(P)ψ（本地部分和，三分量）。
        const std::size_t entries = rank * nband;
        std::fill_n(projection_local.data(), entries, std::complex<double>{});
        std::fill_n(gradient_local.data(), 3 * entries, std::complex<double>{});
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const std::complex<double>* row = projectors.data() + ig * rank;
            const double* shifted = gk.data() + ig * 3;
            for (std::size_t source = 0; source < rank; ++source) {
                const std::complex<double> conjugate = std::conj(row[source]);
                for (std::size_t band = 0; band < nband; ++band) {
                    const std::complex<double> coefficient = conjugate * bands[band * ng + ig];
                    projection_local[source * nband + band] += coefficient;
                    std::complex<double>* gradient_entry =
                        gradient_local.data() + (source * nband + band) * 3;
                    gradient_entry[0] += coefficient * shifted[0];
                    gradient_entry[1] += coefficient * shifted[1];
                    gradient_entry[2] += coefficient * shifted[2];
                }
            }
        }
        // u = i·(...)：i 是 ∂e^{−iq·R}/∂R = −i q e^{−iq·R} 的 −i 经 u = ∂A/∂R 的符号链后剩下的
        // 因子（Python: `1j * einsum`），不可漏。
        const std::complex<double> imaginary(0.0, 1.0);
        for (std::size_t index = 0; index < 3 * entries; ++index) {
            gradient_local[index] *= imaginary;
        }

        // ③ A/u 的全 G 求和：G 分在各 rank，缺归约就只看到本地部分和（物理错）。
        allreduce(cd, projection_local.data(), projection.data(), entries);
        allreduce(cd, gradient_local.data(), gradient.data(), 3 * entries);

        // ④ C 二次型（每原子、每分量）+ ⑤ force[a] −= w_k·quad/Ω。A/u 已是全局量，
        //    故这里**不再归约**（否则 P 倍放大）。
        accumulate_nonlocal_force(angular_momenta, rank, natom, nband, kweights[ik] / volume,
                                  occupations[ik], channel_coupling, projection, gradient,
                                  force_result);
    }
    return NonlocalForceStatus::OK;
}

} // namespace abk
