#pragma once

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <span>
#include <vector>

#include "adm/scf/kb.h"
#include "adm/scf/pwproj.h"

// 测试侧 KB 序投影支持（25d-3a）：**只消费生产数值核 calc_pwproj**（其内部消费
// calc_spherical_harmonic + bessel）。本头只做两件测试侧纯装配：
//   1. 复刻 KB 列序 → pwproj 列序的置换（卡面明确允许「测试侧纯 helper 复刻置换」）；
//   2. 从 golden 的 D_ij 组装 C 的 δ_ab·D_ij 物种块（测试侧夹具；生产 C 由 Python 组装 push）。
// 禁在此重实现投影/SBT/球谐（数值一律来自 calc_pwproj）。
namespace adm_test {

using KbComplex = std::complex<double>;

//: 单物种 KB 投影输入（r·β 原样、l 表、D_ij、径向网格、该物种原子全局下标升序）。
struct KbSpeciesInput {
    std::span<const double> beta_radial;        // nproj·nmesh
    std::span<const int> angular_momenta;       // nproj
    std::span<const double> projector_coupling; // nproj²（Hartree）
    std::span<const double> grid_radius;        // nmesh
    std::span<const double> grid_weights;       // nmesh
    std::vector<std::size_t> atoms;             // 全局原子下标（升序）
};

//: pwproj 通道表（按 (l, ζ) 升序；通道下标 → 原始投影子下标）。
struct KbChannels {
    std::vector<int> angular;
    std::vector<int> radial_index;
    std::vector<std::size_t> projector;
};

inline KbChannels make_kb_channels(std::span<const int> angular_momenta) {
    KbChannels channels;
    int maximum = -1;
    for (const int value : angular_momenta) {
        maximum = value > maximum ? value : maximum;
    }
    for (int angular = 0; angular <= maximum; ++angular) {
        int radial_slot = 0;
        for (std::size_t projector = 0; projector < angular_momenta.size(); ++projector) {
            if (angular_momenta[projector] != angular) {
                continue;
            }
            channels.angular.push_back(angular);
            channels.radial_index.push_back(radial_slot);
            channels.projector.push_back(projector);
            ++radial_slot;
        }
    }
    return channels;
}

//: 测试侧独立构造 KB 列 → pwproj 列的置换表（25f-2 起生产侧消费 Python mapping 供表；
//: 本 helper 是测试侧列序契约 oracle，口径同 kb.h / pwproj.h，与 build_kb_projection 同源）。
inline std::vector<std::size_t> build_kb_columns(std::span<const int> angular_momenta,
                                                 std::span<const std::size_t> atoms,
                                                 std::size_t pwproj_block, std::size_t natom) {
    const KbChannels channels = make_kb_channels(angular_momenta);
    const std::size_t channel_count = channels.angular.size();
    std::vector<std::size_t> channel_offsets(channel_count, 0U);
    std::size_t columns = 0U;
    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        channel_offsets[channel] = columns;
        columns += static_cast<std::size_t>(2 * channels.angular[channel] + 1) * natom;
    }
    std::vector<std::size_t> result;
    std::size_t cursor = 0U;
    while (cursor < channel_count) {
        const int angular = channels.angular[cursor];
        std::size_t group = 0U;
        while (cursor + group < channel_count && channels.angular[cursor + group] == angular) {
            ++group;
        }
        for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
            for (const std::size_t atom : atoms) {
                for (std::size_t projector = 0; projector < group; ++projector) {
                    result.push_back(pwproj_block + channel_offsets[cursor + projector] +
                                     static_cast<std::size_t>(magnetic + angular) * natom + atom);
                }
            }
        }
        cursor += group;
    }
    return result;
}

inline std::vector<std::size_t> build_kb_columns(std::span<const KbSpeciesInput> species,
                                                 std::size_t natom) {
    std::vector<std::size_t> result;
    std::size_t pwproj_block = 0U;
    for (const KbSpeciesInput& input : species) {
        const KbChannels channels = make_kb_channels(input.angular_momenta);
        std::size_t columns = 0U;
        for (const int angular : channels.angular) {
            columns += static_cast<std::size_t>(2 * angular + 1) * natom;
        }
        const std::vector<std::size_t> block =
            build_kb_columns(input.angular_momenta, input.atoms, pwproj_block, natom);
        result.insert(result.end(), block.begin(), block.end());
        pwproj_block += columns;
    }
    return result;
}

struct KbProjection {
    std::vector<KbComplex> projectors; // ng·rank
    std::vector<double> coupling;      // rank²
    std::vector<std::size_t> offsets;  // nspecies+1
    std::size_t rank = 0;
    std::size_t ng = 0;
};

inline std::vector<std::size_t> kb_species_offsets(std::span<const KbSpeciesInput> species) {
    std::vector<std::size_t> offsets(species.size() + 1U, 0U);
    for (std::size_t kappa = 0; kappa < species.size(); ++kappa) {
        offsets[kappa + 1U] = offsets[kappa] + adm::kb_column_rank(species[kappa].angular_momenta,
                                                                   species[kappa].atoms.size());
    }
    return offsets;
}

inline std::vector<double> build_kb_coupling(std::span<const KbSpeciesInput> species) {
    const std::vector<std::size_t> offsets = kb_species_offsets(species);
    const std::size_t rank = offsets.back();
    std::vector<double> coupling(rank * rank, 0.0);
    for (std::size_t kappa = 0; kappa < species.size(); ++kappa) {
        const KbSpeciesInput& input = species[kappa];
        const std::size_t nproj = input.angular_momenta.size();
        if (nproj == 0 || offsets[kappa] == offsets[kappa + 1U]) {
            continue;
        }
        const KbChannels channels = make_kb_channels(input.angular_momenta);
        std::size_t column = offsets[kappa];
        std::size_t cursor = 0;
        while (cursor < channels.angular.size()) {
            const int angular = channels.angular[cursor];
            std::size_t group = 0;
            while (cursor + group < channels.angular.size() &&
                   channels.angular[cursor + group] == angular) {
                ++group;
            }
            for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
                (void)magnetic;
                for (std::size_t atom = 0; atom < input.atoms.size(); ++atom) {
                    (void)atom;
                    for (std::size_t left = 0; left < group; ++left) {
                        const std::size_t left_projector = channels.projector[cursor + left];
                        for (std::size_t right = 0; right < group; ++right) {
                            const std::size_t right_projector = channels.projector[cursor + right];
                            coupling[(column + left) * rank + column + right] =
                                input.projector_coupling[left_projector * nproj + right_projector];
                        }
                    }
                    column += group;
                }
            }
            cursor += group;
        }
        assert(column == offsets[kappa + 1U] && "KB C 块列走查与偏移不一致");
    }
    return coupling;
}

//: 25f-4（ADR-0055 D2）：把全矩阵 C 按物种列偏移切成逐物种 D_κ 块（**测试夹具**；生产块存储
//: 由 CpuCalculationContext 直接持有，经 push_kb_c_block 逐块写入；全矩阵适配器 25e-3b 已删）。
inline std::vector<std::vector<double>> split_kb_blocks(std::span<const double> full_coupling,
                                                        std::span<const std::size_t> offsets) {
    std::vector<std::vector<double>> blocks;
    if (offsets.size() < 2U) {
        return blocks;
    }
    const std::size_t rank = offsets.back();
    blocks.reserve(offsets.size() - 1U);
    for (std::size_t kappa = 0; kappa + 1U < offsets.size(); ++kappa) {
        const std::size_t begin = offsets[kappa];
        const std::size_t width = offsets[kappa + 1U] - begin;
        std::vector<double> block(width * width, 0.0);
        for (std::size_t row = 0; row < width; ++row) {
            for (std::size_t column = 0; column < width; ++column) {
                block[row * width + column] = full_coupling[(begin + row) * rank + begin + column];
            }
        }
        blocks.push_back(std::move(block));
    }
    return blocks;
}

//: 块存储 → span-of-spans 视图（供 kernel 入参；调用方保证块存储存活）。
inline std::vector<std::span<const double>>
kb_block_spans(const std::vector<std::vector<double>>& blocks) {
    std::vector<std::span<const double>> spans;
    spans.reserve(blocks.size());
    for (const std::vector<double>& block : blocks) {
        spans.emplace_back(block);
    }
    return spans;
}

inline KbProjection build_kb_projection(std::span<const KbSpeciesInput> species,
                                        std::span<const double> atom_positions,
                                        std::span<const double> g_shifted) {
    assert(atom_positions.size() % 3 == 0 && g_shifted.size() % 3 == 0);
    const std::size_t ng = g_shifted.size() / 3;
    const std::size_t natom = atom_positions.size() / 3;
    KbProjection result;
    result.ng = ng;
    result.offsets = kb_species_offsets(species);
    result.rank = result.offsets.back();
    result.coupling = build_kb_coupling(species);
    result.projectors.assign(ng * result.rank, KbComplex(0.0, 0.0));
    for (std::size_t kappa = 0; kappa < species.size(); ++kappa) {
        const KbSpeciesInput& input = species[kappa];
        const std::size_t nproj = input.angular_momenta.size();
        const std::size_t nmesh = input.grid_radius.size();
        if (nproj == 0 || ng == 0 || input.atoms.empty()) {
            continue;
        }
        const KbChannels channels = make_kb_channels(input.angular_momenta);
        const std::size_t channels_count = channels.angular.size();
        std::vector<double> radial_table(channels_count * nmesh, 0.0);
        for (std::size_t channel = 0; channel < channels_count; ++channel) {
            const std::size_t projector = channels.projector[channel];
            for (std::size_t index = 0; index < nmesh; ++index) {
                radial_table[channel * nmesh + index] =
                    input.beta_radial[projector * nmesh + index];
            }
        }
        std::size_t columns = 0;
        std::vector<std::size_t> channel_offsets(channels_count, 0);
        for (std::size_t channel = 0; channel < channels_count; ++channel) {
            channel_offsets[channel] = columns;
            columns += static_cast<std::size_t>(2 * channels.angular[channel] + 1) * natom;
        }
        std::vector<double> g_norm(ng, 0.0);
        std::vector<double> unit_vectors(3 * ng, 0.0);
        std::vector<double> integrand(nmesh, 0.0);
        std::vector<double> radial_fourier(ng, 0.0);
        std::vector<double> harmonic(ng, 0.0);
        std::vector<KbComplex> pwproj_output(ng * columns, KbComplex(0.0, 0.0));
        adm::calc_pwproj(radial_table, channels.angular, channels.radial_index, atom_positions,
                         g_shifted, input.grid_radius, input.grid_weights, g_norm, unit_vectors,
                         integrand, radial_fourier, harmonic, pwproj_output);
        std::size_t column = 0;
        std::size_t cursor = 0;
        while (cursor < channels_count) {
            const int angular = channels.angular[cursor];
            std::size_t group = 0;
            while (cursor + group < channels_count && channels.angular[cursor + group] == angular) {
                ++group;
            }
            for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
                for (const std::size_t atom : input.atoms) {
                    for (std::size_t projector = 0; projector < group; ++projector) {
                        const std::size_t source =
                            channel_offsets[cursor + projector] +
                            static_cast<std::size_t>(magnetic + angular) * natom + atom;
                        const std::size_t target = result.offsets[kappa] + column + projector;
                        for (std::size_t ig = 0; ig < ng; ++ig) {
                            result.projectors[ig * result.rank + target] =
                                pwproj_output[ig * columns + source];
                        }
                    }
                    column += group;
                }
            }
            cursor += group;
        }
        assert(column == result.offsets[kappa + 1U] - result.offsets[kappa] &&
               "KB P 块列走查不一致");
    }
    return result;
}

} // namespace adm_test
