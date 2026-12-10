#include "adm/scf/forces.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"
#include "adm/scf/ewald.h"
#include "adm/scf/kb.h"
#include "adm/scf/potential.h"

namespace adm {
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

namespace {

//: 分组判据只看 outer 长度：≤1 ⇒ 单袋覆盖全部原子（不读标签）；>1 ⇒ 按复制标签分组。
bool in_group(std::size_t species_count, std::span<const std::int32_t> species_index,
              std::size_t atom, std::size_t kappa) noexcept {
    return species_count <= 1 || static_cast<std::size_t>(species_index[atom]) == kappa;
}

std::size_t group_size(std::size_t species_count, std::span<const std::int32_t> species_index,
                       std::size_t species_total, std::size_t kappa) noexcept {
    if (species_count <= 1) {
        return species_total;
    }
    std::size_t count = 0;
    for (std::size_t atom = 0; atom < species_total; ++atom) {
        count += in_group(species_count, species_index, atom, kappa) ? 1U : 0U;
    }
    return count;
}

//: 该组原子的位置连续拷贝（子内核要求 atom_positions 是长度 nsub*3 的连续块）。
std::size_t copy_group_positions(std::span<const double> atom_positions, std::size_t species_count,
                                 std::span<const std::int32_t> species_index, std::size_t kappa,
                                 std::span<double> masked_positions) noexcept {
    const std::size_t species_total = atom_positions.size() / 3;
    std::size_t row = 0;
    for (std::size_t atom = 0; atom < species_total; ++atom) {
        if (!in_group(species_count, species_index, atom, kappa)) {
            continue;
        }
        for (std::size_t component = 0; component < 3; ++component) {
            masked_positions[row * 3 + component] = atom_positions[atom * 3 + component];
        }
        ++row;
    }
    return row;
}

//: 子内核的紧凑输出按组散回全局原子行（局域/NLCC/KB 三项共用；原子行相互独立）。
void scatter_group_rows(std::span<const double> source, std::size_t species_count,
                        std::span<const std::int32_t> species_index, std::size_t kappa,
                        std::span<double> target) noexcept {
    const std::size_t species_total = target.size() / 3;
    std::size_t row = 0;
    for (std::size_t atom = 0; atom < species_total; ++atom) {
        if (!in_group(species_count, species_index, atom, kappa)) {
            continue;
        }
        for (std::size_t component = 0; component < 3; ++component) {
            target[atom * 3 + component] += source[row * 3 + component];
        }
        ++row;
    }
}

//: 逐物种 list 的 outer 长度一致性：0 / 1 / nspecies（1 = 单物种形态，对全部原子生效）。
bool list_length_consistent(std::size_t length, std::size_t nspecies) noexcept {
    return length == 0 || length == 1 || length == nspecies;
}

std::size_t max_list_length(std::size_t current, std::size_t value) noexcept {
    return value > current ? value : current;
}

bool finite_complex_values(std::span<const std::complex<double>> values) {
    return finite_complex(values);
}

//: 实数实空间 slab → 复数暂存（fft_grid_to_g 的输入口径；虚部恒 0）。
void stage_real_slab(std::span<const double> slab,
                     std::span<std::complex<double>> staged) noexcept {
    for (std::size_t index = 0; index < slab.size(); ++index) {
        staged[index] = std::complex<double>(slab[index], 0.0);
    }
}

} // namespace

ForcesStatus calc_forces(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const double, 9> reciprocal_lattice, std::span<const double> cell,
    std::span<const double> atom_positions, std::span<const std::int32_t> species_index,
    double volume, std::span<const double> rho_value_slab, std::span<const double> vxc_slab,
    std::span<const std::span<const std::complex<double>>> vloc_form_factor_species,
    std::span<const std::span<const std::complex<double>>> core_form_factor_species,
    std::span<const std::uint8_t> nlcc_presence_by_species,
    std::span<const std::span<const double>> beta_radial_by_species,
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::span<const double>> projector_coupling_by_species,
    std::span<const std::span<const double>> grid_radius_by_species,
    std::span<const std::span<const double>> grid_weights_by_species, double cutoff_rho_hartree,
    double alpha, std::span<const double> charges,
    std::span<const std::span<const std::complex<double>>> wfc_bands_by_k,
    std::span<const std::span<const double>> occupations_by_k,
    std::span<const std::span<const double>> g_shifted_by_k, std::span<const double> kweights,
    std::span<std::complex<double>> grid_scratch, std::span<std::complex<double>> field_g,
    std::span<double> g_cart, std::span<double> g_squared, std::span<double> kinetic,
    Buffer<std::complex<double>>& slab_work, Buffer<std::complex<double>>& stick_work,
    Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
    const Buffer<fftw_plan>& plans, std::span<double> force_work, std::span<double> component,
    std::span<double> masked_positions, std::span<double> ewald_g_cart,
    std::span<double> ewald_g_squared,
    std::span<std::complex<double>> ewald_charge_structure_factor, std::span<double> kb_g_norm,
    std::span<double> kb_unit_vectors, std::span<double> kb_integrand,
    std::span<double> kb_radial_fourier, std::span<double> kb_channel_fourier,
    std::span<std::complex<double>> kb_atom_phase, std::span<std::complex<double>> kb_projectors,
    std::span<double> kb_channel_coupling, std::span<std::complex<double>> kb_projection_local,
    std::span<std::complex<double>> kb_projection,
    std::span<std::complex<double>> kb_gradient_local, std::span<std::complex<double>> kb_gradient,
    std::span<double> force_result) {
    // ---- 契约校验：全部先于任何集合通信（各 rank 入参必须一致）。----
    if (atom_positions.size() % 3 != 0) {
        return ForcesStatus::BAD_SHAPE;
    }
    const std::size_t natom = atom_positions.size() / 3;
    const std::size_t natom3 = atom_positions.size();
    if (force_result.size() != natom3 || force_work.size() != natom3 ||
        component.size() != natom3 || masked_positions.size() != natom3 || cell.size() != 9 ||
        charges.size() != natom) {
        return ForcesStatus::BAD_SHAPE;
    }
    if (!species_index.empty() && species_index.size() != natom) {
        return ForcesStatus::BAD_SHAPE;
    }
    if (!is_finite(volume) || !(volume > 0.0)) {
        return ForcesStatus::BAD_VALUE;
    }
    // FFT 内核只支持单带单 k；nk == 0 仅是本 rank 无本地系数的退化情形。
    if (map.nk > 1 || map.ng_per_k.size() != map.nk) {
        return ForcesStatus::BAD_SHAPE;
    }
    const std::size_t ngmax = map.ngmax;
    const std::size_t active_rows = map.nk > 0 ? map.ng_per_k[0] : 0;
    const std::size_t field_rows = map.nk * ngmax;
    if (active_rows > ngmax || field_g.size() < field_rows || g_cart.size() < 3 * field_rows ||
        g_squared.size() < field_rows || kinetic.size() < field_rows) {
        return ForcesStatus::BAD_SHAPE;
    }
    const std::size_t slab_count = part.nplane_local * ngrid_x * ngrid_y;
    if (rho_value_slab.size() != slab_count || grid_scratch.size() != slab_count ||
        (!vxc_slab.empty() && vxc_slab.size() != slab_count)) {
        return ForcesStatus::BAD_SHAPE;
    }

    // 逐物种 outer 长度（span-of-spans；0 / 1 / nspecies）。
    const std::size_t n_vloc = vloc_form_factor_species.size();
    const std::size_t n_core = core_form_factor_species.size();
    const std::size_t n_beta = beta_radial_by_species.size();
    if (n_vloc == 0 || (n_beta > 0 && (angular_momenta_by_species.size() != n_beta ||
                                       projector_coupling_by_species.size() != n_beta ||
                                       grid_radius_by_species.size() != n_beta ||
                                       grid_weights_by_species.size() != n_beta))) {
        return ForcesStatus::BAD_SHAPE;
    }
    std::size_t nspecies = 1;
    nspecies = max_list_length(nspecies, n_vloc);
    nspecies = max_list_length(nspecies, n_core);
    nspecies = max_list_length(nspecies, n_beta);
    if (!list_length_consistent(n_vloc, nspecies) || !list_length_consistent(n_core, nspecies) ||
        !list_length_consistent(n_beta, nspecies)) {
        return ForcesStatus::BAD_SHAPE;
    }
    if (nspecies > 1 && species_index.empty()) {
        return ForcesStatus::MISSING_SPECIES_INDEX;
    }
    // 单袋（nspecies == 1）覆盖全部原子：标签不参与契约，仅逐物种形态校验值域。
    if (nspecies > 1) {
        for (const std::int32_t value : species_index) {
            if (value < 0 || static_cast<std::size_t>(value) >= nspecies) {
                return ForcesStatus::BAD_SHAPE;
            }
        }
    }

    // 逐物种形状/数值：form factor 行数须等于本 rank active 行数。
    for (std::size_t kappa = 0; kappa < n_vloc; ++kappa) {
        if (vloc_form_factor_species[kappa].size() != active_rows) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_complex_values(vloc_form_factor_species[kappa])) {
            return ForcesStatus::BAD_VALUE;
        }
    }
    // presence 是 replicated 全局属性：零本地行 rank 的 core 为空，各 rank 须同序进集合通信。
    if (n_core > 0) {
        if (nlcc_presence_by_species.size() != n_core) {
            return ForcesStatus::BAD_SHAPE;
        }
    } else if (!nlcc_presence_by_species.empty()) {
        return ForcesStatus::BAD_SHAPE;
    }
    bool core_present = false;
    for (std::size_t kappa = 0; kappa < n_core; ++kappa) {
        const std::span<const std::complex<double>> core = core_form_factor_species[kappa];
        if (nlcc_presence_by_species[kappa] == 0) {
            if (!core.empty()) {
                return ForcesStatus::BAD_SHAPE; // presence 说无芯却给了芯形状因子
            }
            continue;
        }
        core_present = true; // 全局信号（各 rank 相同）
        if (core.size() != active_rows) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_complex_values(core)) {
            return ForcesStatus::BAD_VALUE;
        }
    }
    if (core_present && vxc_slab.empty()) {
        return ForcesStatus::MISSING_VXC;
    }
    std::size_t max_radial_grid = 0;
    std::size_t max_projectors = 0;
    std::size_t max_rank = 0;
    for (std::size_t kappa = 0; kappa < n_beta; ++kappa) {
        const std::size_t projectors = angular_momenta_by_species[kappa].size();
        const std::size_t radial_grid = grid_radius_by_species[kappa].size();
        if (grid_weights_by_species[kappa].size() != radial_grid ||
            beta_radial_by_species[kappa].size() != projectors * radial_grid ||
            projector_coupling_by_species[kappa].size() != projectors * projectors) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_values(beta_radial_by_species[kappa]) ||
            !finite_values(projector_coupling_by_species[kappa]) ||
            !finite_values(grid_radius_by_species[kappa]) ||
            !finite_values(grid_weights_by_species[kappa])) {
            return ForcesStatus::BAD_VALUE;
        }
        max_radial_grid = std::max(max_radial_grid, radial_grid);
        max_projectors = std::max(max_projectors, projectors);
        max_rank =
            std::max(max_rank, kb_column_rank(angular_momenta_by_species[kappa],
                                              group_size(n_beta, species_index, natom, kappa)));
    }

    // 逐 k 列表（KB）形状与数值。
    const std::size_t number_of_kpoints = g_shifted_by_k.size();
    if (wfc_bands_by_k.size() != number_of_kpoints ||
        occupations_by_k.size() != number_of_kpoints || kweights.size() != number_of_kpoints) {
        return ForcesStatus::BAD_SHAPE;
    }
    std::size_t max_ng = 0;
    std::size_t max_nband = 0;
    for (std::size_t ik = 0; ik < number_of_kpoints; ++ik) {
        if (g_shifted_by_k[ik].size() % 3 != 0) {
            return ForcesStatus::BAD_SHAPE;
        }
        const std::size_t ng = g_shifted_by_k[ik].size() / 3;
        const std::size_t nband = occupations_by_k[ik].size();
        if (wfc_bands_by_k[ik].size() != nband * ng) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_values(g_shifted_by_k[ik]) || !finite_values(occupations_by_k[ik]) ||
            !finite_complex_values(wfc_bands_by_k[ik])) {
            return ForcesStatus::BAD_VALUE;
        }
        max_ng = std::max(max_ng, ng);
        max_nband = std::max(max_nband, nband);
    }
    if (!finite_values(kweights)) {
        return ForcesStatus::BAD_VALUE;
    }

    // KB 的 12 个 scratch 容量（逐物种取最大），同样先于集合通信拒绝。
    if (kb_g_norm.size() < max_ng || kb_unit_vectors.size() < 3 * max_ng ||
        kb_integrand.size() < max_radial_grid ||
        kb_radial_fourier.size() < max_projectors * max_ng ||
        kb_channel_fourier.size() < max_projectors * max_ng || kb_atom_phase.size() < max_ng ||
        kb_projectors.size() < max_ng * max_rank ||
        kb_channel_coupling.size() < max_rank * max_rank ||
        kb_projection_local.size() < max_rank * max_nband ||
        kb_projection.size() < max_rank * max_nband ||
        kb_gradient_local.size() < 3 * max_rank * max_nband ||
        kb_gradient.size() < 3 * max_rank * max_nband) {
        return ForcesStatus::BAD_SHAPE;
    }

    // Ewald scratch 容量（G 球上界 helper）与数值入参。
    const std::size_t ewald_capacity = ewald_g_capacity(cell, cutoff_rho_hartree);
    if (ewald_capacity == 0) {
        return ForcesStatus::BAD_VALUE;
    }
    if (ewald_g_cart.size() < 3 * ewald_capacity || ewald_g_squared.size() < ewald_capacity ||
        ewald_charge_structure_factor.size() < ewald_capacity) {
        return ForcesStatus::BAD_SHAPE;
    }
    if (!finite_values(atom_positions) || !finite_values(cell) || !finite_values(charges) ||
        !finite_values(reciprocal_lattice) || !finite_values(rho_value_slab) ||
        (!vxc_slab.empty() && !finite_values(vxc_slab))) {
        return ForcesStatus::BAD_VALUE;
    }

    // g_cart 取 map 的 signed centered 三元组，与 density_g 同一 T003 行序。
    const std::size_t field_total = map.nk * ngmax;
    calc_g_squared_kinetic(map, reciprocal_lattice, g_cart.first(3 * field_total),
                           g_squared.first(field_total), kinetic.first(field_total));
    const std::span<const double> g_cart_active = g_cart.first(3 * active_rows);
    const std::span<const std::complex<double>> density_vxc_g =
        std::span<const std::complex<double>>(field_g.data(), active_rows);

    std::fill(force_result.begin(), force_result.end(), 0.0);

    // 局域赝势力：rho 是 double 场而 fft_grid_to_g 只收复数场，逐点搬进 caller 的 grid_scratch。
    stage_real_slab(rho_value_slab, grid_scratch);
    fft_grid_to_g(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                  std::span<const std::complex<double>>(grid_scratch.data(), slab_count), field_g,
                  slab_work, stick_work, send_buf, recv_buf, plans);
    for (std::size_t kappa = 0; kappa < n_vloc; ++kappa) {
        const std::size_t rows =
            copy_group_positions(atom_positions, n_vloc, species_index, kappa, masked_positions);
        const FormFactorForceStatus status =
            calc_force_local(cd, std::span<const double>(masked_positions.data(), rows * 3),
                             g_cart_active, density_vxc_g, vloc_form_factor_species[kappa], volume,
                             force_work.first(rows * 3), component.first(rows * 3));
        if (status != FormFactorForceStatus::OK) {
            return ForcesStatus::KERNEL_FAILED;
        }
        scatter_group_rows(std::span<const double>(component.data(), rows * 3), n_vloc,
                           species_index, kappa, force_result);
    }

    // KB 非局域力：每物种自己的 betas/D_ij/径向网格与原子子集，全局带/占据/k 权重透传。
    for (std::size_t kappa = 0; kappa < n_beta; ++kappa) {
        const std::size_t rows =
            copy_group_positions(atom_positions, n_beta, species_index, kappa, masked_positions);
        const NonlocalForceStatus status = calc_force_nonlocal(
            cd, beta_radial_by_species[kappa], angular_momenta_by_species[kappa],
            projector_coupling_by_species[kappa],
            std::span<const double>(masked_positions.data(), rows * 3),
            grid_radius_by_species[kappa], grid_weights_by_species[kappa], volume, wfc_bands_by_k,
            occupations_by_k, g_shifted_by_k, kweights, kb_g_norm, kb_unit_vectors, kb_integrand,
            kb_radial_fourier, kb_channel_fourier, kb_atom_phase, kb_projectors,
            kb_channel_coupling, kb_projection_local, kb_projection, kb_gradient_local, kb_gradient,
            component.first(rows * 3));
        if (status != NonlocalForceStatus::OK) {
            return ForcesStatus::KERNEL_FAILED;
        }
        scatter_group_rows(std::span<const double>(component.data(), rows * 3), n_beta,
                           species_index, kappa, force_result);
    }

    // Ewald 全原子一次，不在物种循环内。
    const EwaldStatus ewald_status =
        calc_force_ewald(cd, cell, atom_positions, charges, cutoff_rho_hartree, alpha, ewald_g_cart,
                         ewald_g_squared, ewald_charge_structure_factor, force_work, component);
    if (ewald_status != EwaldStatus::OK) {
        return ForcesStatus::KERNEL_FAILED;
    }
    for (std::size_t index = 0; index < natom3; ++index) {
        force_result[index] += component[index];
    }

    // NLCC：vxc_g = fft(vxc)，逐物种；无芯物种跳过，整袋无芯则整项跳过。
    if (core_present) {
        stage_real_slab(vxc_slab, grid_scratch);
        fft_grid_to_g(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                      std::span<const std::complex<double>>(grid_scratch.data(), slab_count),
                      field_g, slab_work, stick_work, send_buf, recv_buf, plans);
        for (std::size_t kappa = 0; kappa < n_core; ++kappa) {
            if (nlcc_presence_by_species[kappa] == 0) {
                continue;
            }
            const std::size_t rows = copy_group_positions(atom_positions, n_core, species_index,
                                                          kappa, masked_positions);
            const FormFactorForceStatus status =
                calc_force_nlcc(cd, std::span<const double>(masked_positions.data(), rows * 3),
                                g_cart_active, density_vxc_g, core_form_factor_species[kappa],
                                volume, force_work.first(rows * 3), component.first(rows * 3));
            if (status != FormFactorForceStatus::OK) {
                return ForcesStatus::KERNEL_FAILED;
            }
            scatter_group_rows(std::span<const double>(component.data(), rows * 3), n_core,
                               species_index, kappa, force_result);
        }
    }
    return ForcesStatus::OK;
}

} // namespace adm
