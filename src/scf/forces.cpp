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

//: 分组判据只看 outer 长度：≤1 ⇒ 单袋覆盖全部原子（不读标签）；>1 ⇒ 按复制标签分组。
bool in_group(std::size_t species_count, std::span<const std::int32_t> species_index,
              std::size_t atom, std::size_t kappa) noexcept {
    return species_count <= 1 || static_cast<std::size_t>(species_index[atom]) == kappa;
}

//: 逐 k 列表的形状与数值校验（**任何集合通信之前**完成；各 rank 入参必须一致）。
NonlocalForceStatus validate_nonlocal_inputs(
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::int32_t> species_index,
    std::span<const std::size_t> species_column_offsets, double volume,
    std::span<const std::span<const std::complex<double>>> kb_p,
    std::span<const std::span<const double>> kb_c_blocks,
    std::span<const std::span<const std::complex<double>>> wfc_bands,
    std::span<const std::span<const double>> occupations,
    std::span<const std::span<const double>> g_shifted, std::span<const double> kweights,
    std::span<std::complex<double>> projection_local, std::span<std::complex<double>> projection,
    std::span<std::complex<double>> gradient_local, std::span<std::complex<double>> gradient,
    std::span<double> force_result) {
    if (force_result.size() % 3 != 0) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    const std::size_t natom = force_result.size() / 3;
    const std::size_t nspecies = angular_momenta_by_species.size();
    if (nspecies < 1U || species_column_offsets.size() != nspecies + 1U) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (species_index.size() != 0U && species_index.size() != natom) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (nspecies > 1U && species_index.size() != natom) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (nspecies > 1U) {
        for (const std::int32_t label : species_index) {
            if (label < 0 || static_cast<std::size_t>(label) >= nspecies) {
                return NonlocalForceStatus::BAD_SHAPE;
            }
        }
    }
    if (species_column_offsets[0] != 0U) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    // 物种列偏移须与共享 kb_column_rank 计数严格一致（多物种块 len 是偏移推出依据）。
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        for (const int value : angular_momenta_by_species[kappa]) {
            if (value < 0) {
                return NonlocalForceStatus::BAD_VALUE;
            }
        }
        std::size_t atoms = natom;
        if (nspecies > 1U) {
            atoms = 0U;
            for (std::size_t atom = 0; atom < natom; ++atom) {
                atoms += in_group(nspecies, species_index, atom, kappa) ? 1U : 0U;
            }
        }
        const std::size_t expected = kb_column_rank(angular_momenta_by_species[kappa], atoms);
        if (species_column_offsets[kappa + 1U] < species_column_offsets[kappa] ||
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa] != expected) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
    }
    const std::size_t rank = species_column_offsets[nspecies];
    // 25f-4（ADR-0055 D2）：耦合以逐物种块给出（跨物种块外恒 0 不物化）⇒ 块数 = nspecies、
    // 块 κ 长 = rank_κ²。
    if (kb_c_blocks.size() != nspecies) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t width =
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa];
        if (kb_c_blocks[kappa].size() != width * width) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
    }
    const std::size_t nk = g_shifted.size();
    if (kb_p.size() != nk || wfc_bands.size() != nk || occupations.size() != nk ||
        kweights.size() != nk) {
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
        if (wfc_bands[ik].size() != nband * ng || kb_p[ik].size() != ng * rank) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
        ng_max = std::max(ng_max, ng);
        nband_max = std::max(nband_max, nband);
    }
    if (projection_local.size() < rank * nband_max || projection.size() < rank * nband_max ||
        gradient_local.size() < 3U * rank * nband_max || gradient.size() < 3U * rank * nband_max) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (!is_finite(volume) || !(volume > 0.0)) {
        return NonlocalForceStatus::BAD_VALUE;
    }
    if (!finite_values(kweights)) {
        return NonlocalForceStatus::BAD_VALUE;
    }
    for (std::span<const double> block : kb_c_blocks) {
        if (!finite_values(block)) {
            return NonlocalForceStatus::BAD_VALUE;
        }
    }
    for (std::size_t ik = 0; ik < nk; ++ik) {
        if (!finite_values(g_shifted[ik]) || !finite_values(occupations[ik]) ||
            !finite_complex(wfc_bands[ik]) || !finite_complex(kb_p[ik])) {
            return NonlocalForceStatus::BAD_VALUE;
        }
    }
    return NonlocalForceStatus::OK;
}

//: F_a^nl = −(1/Ω)Σ_k w_k Σ_n f_nk Σ_{ij} C_ij Re[conj(u_i)A_j + conj(A_i)u_j] 的二次型。
//: 列序与 KB 列序 (l,m,atom,projector) 一致；耦合以逐物种块 `kb_c_blocks[κ]` 给出（块对角，
//: 25f-4），故按物种列块偏移循环，
//: 逐原子累加，绝不会跨原子误耦合。
void accumulate_nonlocal_force(std::span<const std::span<const int>> angular_momenta_by_species,
                               std::span<const std::int32_t> species_index,
                               std::span<const std::size_t> species_column_offsets,
                               std::size_t natom, std::size_t nband, double weight,
                               std::span<const double> occupations,
                               std::span<const std::span<const double>> kb_c_blocks,
                               std::span<const std::complex<double>> projection,
                               std::span<const std::complex<double>> gradient,
                               std::span<double> force_result) {
    const std::size_t nspecies = angular_momenta_by_species.size();
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::span<const int> angular_momenta = angular_momenta_by_species[kappa];
        const std::size_t block_start = species_column_offsets[kappa];
        const std::size_t block_stop = species_column_offsets[kappa + 1U];
        if (block_start == block_stop) {
            continue;
        }
        // 25f-4：物种 κ 的耦合块（rank_κ×rank_κ 行主序；列偏移 block_start 后的相对下标）。
        const std::span<const double> coupling_block = kb_c_blocks[kappa];
        const std::size_t block_rank = block_stop - block_start;
        int maximum_angular_momentum = -1;
        for (const int value : angular_momenta) {
            maximum_angular_momentum =
                value > maximum_angular_momentum ? value : maximum_angular_momentum;
        }
        std::size_t column = block_start;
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
                    if (!in_group(nspecies, species_index, atom, kappa)) {
                        continue;
                    }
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
                                const std::complex<double> value_a =
                                    projection[source * nband + band];
                                for (std::size_t other = 0; other < channel_projectors; ++other) {
                                    const std::size_t target = column + other;
                                    const double coupling =
                                        coupling_block[(source - block_start) * block_rank +
                                                       (target - block_start)];
                                    if (coupling == 0.0) {
                                        continue;
                                    }
                                    // conj(u_source)·A_target +
                                    // conj(A_source)·u_target（两项禁漏）。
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
        assert(column == block_stop && "物种列块走查与 species_column_offsets 不一致");
    }
}

} // namespace

NonlocalForceStatus calc_force_nonlocal(
    const CommunicationDomain& cd, std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::int32_t> species_index,
    std::span<const std::size_t> species_column_offsets, double volume,
    std::span<const std::span<const std::complex<double>>> kb_p,
    std::span<const std::span<const double>> kb_c_blocks,
    std::span<const std::span<const std::complex<double>>> wfc_bands,
    std::span<const std::span<const double>> occupations,
    std::span<const std::span<const double>> g_shifted, std::span<const double> kweights,
    std::span<std::complex<double>> projection_local, std::span<std::complex<double>> projection,
    std::span<std::complex<double>> gradient_local, std::span<std::complex<double>> gradient,
    std::span<double> force_result) {
    const NonlocalForceStatus valid = validate_nonlocal_inputs(
        angular_momenta_by_species, species_index, species_column_offsets, volume, kb_p,
        kb_c_blocks, wfc_bands, occupations, g_shifted, kweights, projection_local, projection,
        gradient_local, gradient, force_result);
    if (valid != NonlocalForceStatus::OK) {
        return valid;
    }

    std::fill(force_result.begin(), force_result.end(), 0.0);
    const std::size_t natom = force_result.size() / 3;
    const std::size_t rank = species_column_offsets.back();
    // rank == 0（无投影子）⇒ 本项恒为 0；空 k 列表同理（力已清零）。
    if (rank == 0 || g_shifted.empty()) {
        return NonlocalForceStatus::OK;
    }
    for (std::size_t ik = 0; ik < g_shifted.size(); ++ik) {
        const std::size_t ng = g_shifted[ik].size() / 3;
        const std::size_t nband = occupations[ik].size();
        const std::span<const double> gk = g_shifted[ik];
        const std::span<const std::complex<double>> bands = wfc_bands[ik];
        const std::span<const std::complex<double>> projectors = kb_p[ik];

        // ① A = Σ_G conj(P)ψ（本地部分和）与 u = i·Σ_G (G+k)conj(P)ψ（本地部分和，三分量）。
        //    P 是全局 KB 序 (ng, rank) 行主序（物种列块首尾相接），逐列处理。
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

        // ② A/u 的全 G 求和：G 分在各 rank，缺归约就只看到本地部分和（物理错）。
        allreduce(cd, projection_local.data(), projection.data(), entries);
        allreduce(cd, gradient_local.data(), gradient.data(), 3 * entries);

        // ③ C 二次型（物种循环、per atom）+ ④ force[a] −= w_k·quad/Ω。A/u 已是全局量，
        //    故这里**不再归约**（否则 P 倍放大）。
        accumulate_nonlocal_force(angular_momenta_by_species, species_index, species_column_offsets,
                                  natom, nband, kweights[ik] / volume, occupations[ik], kb_c_blocks,
                                  projection, gradient, force_result);
    }
    return NonlocalForceStatus::OK;
}

NonlocalForceStatus calc_force_nonlocal_box(
    const CommunicationDomain& cd,
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::int32_t> species_index,
    std::span<const std::size_t> species_column_offsets, double volume,
    std::span<const std::span<const double>> kb_c_blocks, std::span<const double> occupations,
    double kweight, std::span<const std::complex<double>> projection,
    std::span<const std::complex<double>> gradient, std::span<double> force_result) {
    // 盒求积的 A/u（W1 integrate_boxes）已是全盒 collective 全局量（allreduce 在 W1 核内，
    // 与 calc_force_nonlocal 的两次 A/u 归约同一模式）；本核不再二次归约。
    static_cast<void>(cd);
    if (force_result.size() % 3 != 0) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    const std::size_t natom = force_result.size() / 3;
    const std::size_t nspecies = angular_momenta_by_species.size();
    if (nspecies < 1U || species_column_offsets.size() != nspecies + 1U) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (species_index.size() != 0U && species_index.size() != natom) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (nspecies > 1U && species_index.size() != natom) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (nspecies > 1U) {
        for (const std::int32_t label : species_index) {
            if (label < 0 || static_cast<std::size_t>(label) >= nspecies) {
                return NonlocalForceStatus::BAD_SHAPE;
            }
        }
    }
    if (species_column_offsets[0] != 0U) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        for (const int value : angular_momenta_by_species[kappa]) {
            if (value < 0) {
                return NonlocalForceStatus::BAD_VALUE;
            }
        }
        std::size_t atoms = natom;
        if (nspecies > 1U) {
            atoms = 0U;
            for (std::size_t atom = 0; atom < natom; ++atom) {
                atoms += in_group(nspecies, species_index, atom, kappa) ? 1U : 0U;
            }
        }
        const std::size_t expected = kb_column_rank(angular_momenta_by_species[kappa], atoms);
        if (species_column_offsets[kappa + 1U] < species_column_offsets[kappa] ||
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa] != expected) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
    }
    const std::size_t rank = species_column_offsets.back();
    if (kb_c_blocks.size() != nspecies) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::size_t width =
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa];
        if (kb_c_blocks[kappa].size() != width * width) {
            return NonlocalForceStatus::BAD_SHAPE;
        }
        if (!finite_values(kb_c_blocks[kappa])) {
            return NonlocalForceStatus::BAD_VALUE;
        }
    }
    const std::size_t nband = occupations.size();
    if (projection.size() != rank * nband || gradient.size() != 3U * rank * nband) {
        return NonlocalForceStatus::BAD_SHAPE;
    }
    if (!is_finite(volume) || !(volume > 0.0) || !is_finite(kweight)) {
        return NonlocalForceStatus::BAD_VALUE;
    }
    if (!finite_values(occupations) || !finite_complex(projection) || !finite_complex(gradient)) {
        return NonlocalForceStatus::BAD_VALUE;
    }
    std::fill(force_result.begin(), force_result.end(), 0.0);
    if (rank == 0U || nband == 0U) {
        return NonlocalForceStatus::OK;
    }
    accumulate_nonlocal_force(angular_momenta_by_species, species_index, species_column_offsets,
                              natom, nband, kweight / volume, occupations, kb_c_blocks, projection,
                              gradient, force_result);
    return NonlocalForceStatus::OK;
}

namespace {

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
    std::span<const std::span<const int>> angular_momenta_by_species,
    std::span<const std::size_t> species_column_offsets,
    std::span<const std::span<const std::complex<double>>> kb_p_by_k,
    std::span<const std::span<const double>> kb_c_blocks, double cutoff_rho_hartree, double alpha,
    std::span<const double> charges,
    std::span<const std::span<const std::complex<double>>> wfc_bands_by_k,
    std::span<const std::span<const double>> occupations_by_k,
    std::span<const std::span<const double>> g_shifted_by_k, std::span<const double> kweights,
    std::span<std::complex<double>> grid_scratch, std::span<std::complex<double>> field_g,
    std::span<double> g_cart, std::span<double> g_squared, std::span<double> kinetic,
    Buffer<std::complex<double>>& slab_work, Buffer<std::complex<double>>& stick_work,
    Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
    const Buffer<fftw_plan>& plans, std::span<char> taken_scratch,
    std::span<std::size_t> locals_scratch, std::span<std::size_t> count_scratch,
    std::span<double> force_work, std::span<double> component, std::span<double> masked_positions,
    std::span<double> ewald_g_cart, std::span<double> ewald_g_squared,
    std::span<std::complex<double>> ewald_charge_structure_factor,
    std::span<std::complex<double>> kb_projection_local,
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

    // 逐物种 outer 长度（span-of-spans；0 / 1 / nspecies）；angular_momenta 是物种清单本体。
    const std::size_t n_vloc = vloc_form_factor_species.size();
    const std::size_t n_core = core_form_factor_species.size();
    const std::size_t n_angular = angular_momenta_by_species.size();
    if (n_vloc == 0 || n_angular == 0) {
        return ForcesStatus::BAD_SHAPE;
    }
    std::size_t nspecies = 1;
    nspecies = max_list_length(nspecies, n_vloc);
    nspecies = max_list_length(nspecies, n_core);
    nspecies = max_list_length(nspecies, n_angular);
    if (!list_length_consistent(n_vloc, nspecies) || !list_length_consistent(n_core, nspecies) ||
        !list_length_consistent(n_angular, nspecies)) {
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

    // KB 物种列块偏移（长 n_kb_species+1，由共享 kb_column_rank 计数推出）。outer 长度 1 是
    // 单袋（覆盖全部原子，标签不参与 KB 分组）；>1 时与 species 标签逐物种分组。
    const std::size_t n_kb_species = n_angular == 1U ? 1U : nspecies;
    if (species_column_offsets.size() != n_kb_species + 1U || species_column_offsets[0] != 0U) {
        return ForcesStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < n_kb_species; ++kappa) {
        for (const int value : angular_momenta_by_species[kappa]) {
            if (value < 0) {
                return ForcesStatus::BAD_VALUE;
            }
        }
        const std::size_t atoms =
            n_kb_species == 1U ? natom : group_size(nspecies, species_index, natom, kappa);
        const std::size_t expected = kb_column_rank(angular_momenta_by_species[kappa], atoms);
        if (species_column_offsets[kappa + 1U] < species_column_offsets[kappa] ||
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa] != expected) {
            return ForcesStatus::BAD_SHAPE;
        }
    }
    const std::size_t kb_rank = species_column_offsets[n_kb_species];
    // 25f-4（ADR-0055 D2）：耦合块 = 逐物种小块（块数 = n_kb_species、块 κ 长 = rank_κ²）。
    if (kb_c_blocks.size() != n_kb_species) {
        return ForcesStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < n_kb_species; ++kappa) {
        const std::size_t width =
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa];
        if (kb_c_blocks[kappa].size() != width * width) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_values(kb_c_blocks[kappa])) {
            return ForcesStatus::BAD_VALUE;
        }
    }

    // 逐 k 列表（KB 全局 P + 波函数/占据/G+k）形状与数值。
    const std::size_t number_of_kpoints = g_shifted_by_k.size();
    if (kb_p_by_k.size() != number_of_kpoints || wfc_bands_by_k.size() != number_of_kpoints ||
        occupations_by_k.size() != number_of_kpoints || kweights.size() != number_of_kpoints) {
        return ForcesStatus::BAD_SHAPE;
    }
    std::size_t max_nband = 0;
    for (std::size_t ik = 0; ik < number_of_kpoints; ++ik) {
        if (g_shifted_by_k[ik].size() % 3 != 0) {
            return ForcesStatus::BAD_SHAPE;
        }
        const std::size_t ng = g_shifted_by_k[ik].size() / 3;
        const std::size_t nband = occupations_by_k[ik].size();
        if (wfc_bands_by_k[ik].size() != nband * ng || kb_p_by_k[ik].size() != ng * kb_rank) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_values(g_shifted_by_k[ik]) || !finite_values(occupations_by_k[ik]) ||
            !finite_complex_values(wfc_bands_by_k[ik]) || !finite_complex_values(kb_p_by_k[ik])) {
            return ForcesStatus::BAD_VALUE;
        }
        max_nband = std::max(max_nband, nband);
    }
    if (!finite_values(kweights)) {
        return ForcesStatus::BAD_VALUE;
    }

    // KB 非局域力 scratch 容量（全局 rank；先于集合通信拒绝）。
    if (kb_projection_local.size() < kb_rank * max_nband ||
        kb_projection.size() < kb_rank * max_nband ||
        kb_gradient_local.size() < 3 * kb_rank * max_nband ||
        kb_gradient.size() < 3 * kb_rank * max_nband) {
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
                  slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch, locals_scratch,
                  count_scratch);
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

    // KB 非局域力：一次调用消费全局驻留 P/C + 物种列块偏移（内核按物种循环），
    // 结果落 component 后累加回 force_result（保持 local → KB 的既有求和序）。
    {
        const NonlocalForceStatus status = calc_force_nonlocal(
            cd, angular_momenta_by_species, species_index, species_column_offsets, volume,
            kb_p_by_k, kb_c_blocks, wfc_bands_by_k, occupations_by_k, g_shifted_by_k, kweights,
            kb_projection_local, kb_projection, kb_gradient_local, kb_gradient, component);
        if (status != NonlocalForceStatus::OK) {
            return ForcesStatus::KERNEL_FAILED;
        }
        for (std::size_t index = 0; index < natom3; ++index) {
            force_result[index] += component[index];
        }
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
                      field_g, slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                      locals_scratch, count_scratch);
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

ForcesStatus
calc_forces_box(const CommunicationDomain& cd, std::span<const double> cell,
                std::span<const double> atom_positions,
                std::span<const std::int32_t> species_index, double volume,
                std::span<const double> charges, std::span<const double> g_cart_density,
                std::span<const std::complex<double>> rho_box_g,
                std::span<const std::complex<double>> vxc_box_g,
                std::span<const std::span<const std::complex<double>>> vloc_form_factor_species,
                std::span<const std::span<const std::complex<double>>> core_form_factor_species,
                std::span<const std::uint8_t> nlcc_presence_by_species,
                std::span<const std::span<const int>> angular_momenta_by_species,
                std::span<const std::size_t> species_column_offsets,
                std::span<const std::span<const double>> kb_c_blocks,
                std::span<const double> occupations, double kweight,
                std::span<const std::complex<double>> kb_projection,
                std::span<const std::complex<double>> kb_gradient, double cutoff_rho_hartree,
                double alpha, std::span<double> force_work, std::span<double> component,
                std::span<double> masked_positions, std::span<double> ewald_g_cart,
                std::span<double> ewald_g_squared,
                std::span<std::complex<double>> ewald_charge_structure_factor,
                std::span<double> force_result) {
    // ---- 契约校验：全部先于任何集合通信（与 calc_forces 同口径）。----
    if (atom_positions.size() % 3 != 0 || g_cart_density.size() % 3 != 0) {
        return ForcesStatus::BAD_SHAPE;
    }
    const std::size_t natom = atom_positions.size() / 3;
    const std::size_t natom3 = atom_positions.size();
    const std::size_t ng = g_cart_density.size() / 3;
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
    if (rho_box_g.size() != ng || (!vxc_box_g.empty() && vxc_box_g.size() != ng)) {
        return ForcesStatus::BAD_SHAPE;
    }
    const std::size_t n_vloc = vloc_form_factor_species.size();
    const std::size_t n_core = core_form_factor_species.size();
    const std::size_t n_angular = angular_momenta_by_species.size();
    if (n_vloc == 0 || n_angular == 0) {
        return ForcesStatus::BAD_SHAPE;
    }
    std::size_t nspecies = 1;
    nspecies = max_list_length(nspecies, n_vloc);
    nspecies = max_list_length(nspecies, n_core);
    nspecies = max_list_length(nspecies, n_angular);
    if (!list_length_consistent(n_vloc, nspecies) || !list_length_consistent(n_core, nspecies) ||
        !list_length_consistent(n_angular, nspecies)) {
        return ForcesStatus::BAD_SHAPE;
    }
    if (nspecies > 1 && species_index.empty()) {
        return ForcesStatus::MISSING_SPECIES_INDEX;
    }
    if (nspecies > 1) {
        for (const std::int32_t value : species_index) {
            if (value < 0 || static_cast<std::size_t>(value) >= nspecies) {
                return ForcesStatus::BAD_SHAPE;
            }
        }
    }
    for (std::size_t kappa = 0; kappa < n_vloc; ++kappa) {
        if (vloc_form_factor_species[kappa].size() != ng) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_complex_values(vloc_form_factor_species[kappa])) {
            return ForcesStatus::BAD_VALUE;
        }
    }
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
                return ForcesStatus::BAD_SHAPE;
            }
            continue;
        }
        core_present = true;
        if (core.size() != ng) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_complex_values(core)) {
            return ForcesStatus::BAD_VALUE;
        }
    }
    if (core_present && vxc_box_g.empty()) {
        return ForcesStatus::MISSING_VXC;
    }
    const std::size_t n_kb_species = n_angular == 1U ? 1U : nspecies;
    if (n_kb_species != n_angular || species_column_offsets.size() != n_kb_species + 1U ||
        species_column_offsets[0] != 0U) {
        return ForcesStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < n_kb_species; ++kappa) {
        for (const int value : angular_momenta_by_species[kappa]) {
            if (value < 0) {
                return ForcesStatus::BAD_VALUE;
            }
        }
        const std::size_t atoms =
            n_kb_species == 1U ? natom : group_size(nspecies, species_index, natom, kappa);
        const std::size_t expected = kb_column_rank(angular_momenta_by_species[kappa], atoms);
        if (species_column_offsets[kappa + 1U] < species_column_offsets[kappa] ||
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa] != expected) {
            return ForcesStatus::BAD_SHAPE;
        }
    }
    const std::size_t kb_rank = species_column_offsets[n_kb_species];
    if (kb_c_blocks.size() != n_kb_species) {
        return ForcesStatus::BAD_SHAPE;
    }
    for (std::size_t kappa = 0; kappa < n_kb_species; ++kappa) {
        const std::size_t width =
            species_column_offsets[kappa + 1U] - species_column_offsets[kappa];
        if (kb_c_blocks[kappa].size() != width * width) {
            return ForcesStatus::BAD_SHAPE;
        }
        if (!finite_values(kb_c_blocks[kappa])) {
            return ForcesStatus::BAD_VALUE;
        }
    }
    const std::size_t nband = occupations.size();
    if (kb_projection.size() != kb_rank * nband ||
        kb_gradient.size() != 3U * kb_rank * nband) {
        return ForcesStatus::BAD_SHAPE;
    }
    const std::size_t ewald_capacity = ewald_g_capacity(cell, cutoff_rho_hartree);
    if (ewald_capacity == 0) {
        return ForcesStatus::BAD_VALUE;
    }
    if (ewald_g_cart.size() < 3 * ewald_capacity ||
        ewald_g_squared.size() < ewald_capacity ||
        ewald_charge_structure_factor.size() < ewald_capacity) {
        return ForcesStatus::BAD_SHAPE;
    }
    if (!finite_values(atom_positions) || !finite_values(cell) || !finite_values(charges) ||
        !finite_values(g_cart_density) || !finite_complex(rho_box_g) ||
        (!vxc_box_g.empty() && !finite_complex(vxc_box_g)) ||
        !finite_values(occupations) || !is_finite(kweight) || !finite_complex(kb_projection) ||
        !finite_complex(kb_gradient)) {
        return ForcesStatus::BAD_VALUE;
    }

    std::fill(force_result.begin(), force_result.end(), 0.0);
    // 局域赝势力（盒 gather 的 ρ(G) 场；calc_force_local 代数零改）。
    for (std::size_t kappa = 0; kappa < n_vloc; ++kappa) {
        const std::size_t rows =
            copy_group_positions(atom_positions, n_vloc, species_index, kappa, masked_positions);
        const FormFactorForceStatus status =
            calc_force_local(cd, std::span<const double>(masked_positions.data(), rows * 3),
                             g_cart_density, rho_box_g, vloc_form_factor_species[kappa], volume,
                             force_work.first(rows * 3), component.first(rows * 3));
        if (status != FormFactorForceStatus::OK) {
            return ForcesStatus::KERNEL_FAILED;
        }
        scatter_group_rows(std::span<const double>(component.data(), rows * 3), n_vloc,
                           species_index, kappa, force_result);
    }
    // KB 非局域盒项（消费盒求积装配的全局 A/u；二次型原样走 accumulate_nonlocal_force）。
    {
        const NonlocalForceStatus status = calc_force_nonlocal_box(
            cd, angular_momenta_by_species, species_index, species_column_offsets, volume,
            kb_c_blocks, occupations, kweight, kb_projection, kb_gradient, component);
        if (status != NonlocalForceStatus::OK) {
            return ForcesStatus::KERNEL_FAILED;
        }
        for (std::size_t index = 0; index < natom3; ++index) {
            force_result[index] += component[index];
        }
    }
    // Ewald 全局项：与 calc_forces 完全相同输入/顺序（分量逐位不变）。
    const EwaldStatus ewald_status =
        calc_force_ewald(cd, cell, atom_positions, charges, cutoff_rho_hartree, alpha, ewald_g_cart,
                         ewald_g_squared, ewald_charge_structure_factor, force_work, component);
    if (ewald_status != EwaldStatus::OK) {
        return ForcesStatus::KERNEL_FAILED;
    }
    for (std::size_t index = 0; index < natom3; ++index) {
        force_result[index] += component[index];
    }
    // NLCC（盒 gather 的 v_xc(G) 场；calc_force_nlcc 代数零改）。
    if (core_present) {
        for (std::size_t kappa = 0; kappa < n_core; ++kappa) {
            if (nlcc_presence_by_species[kappa] == 0) {
                continue;
            }
            const std::size_t rows = copy_group_positions(atom_positions, n_core, species_index,
                                                          kappa, masked_positions);
            const FormFactorForceStatus status =
                calc_force_nlcc(cd, std::span<const double>(masked_positions.data(), rows * 3),
                                g_cart_density, vxc_box_g, core_form_factor_species[kappa],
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
