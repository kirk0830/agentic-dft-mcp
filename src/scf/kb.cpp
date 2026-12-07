#include "abk/scf/kb.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>

#include "abk/scf/bessel.h"

namespace abk {
namespace {

// (−i)^l 的精确值（ADR-0022 决策 1：不吸收隔壁的相位约定，用本仓库的 (−i)^l）。
// 走整数取模而不是 std::polar(1, −πl/2)：后者在 l 为奇数时留下 ~6e-17 的实部噪声，
// 而解析式要求纯虚/纯实（Python 的 (-1j)**l 也是精确的）。
std::complex<double> channel_phase_factor(int angular_momentum) {
    switch (angular_momentum % 4) {
    case 0:
        return {1.0, 0.0};
    case 1:
        return {0.0, -1.0};
    case 2:
        return {-1.0, 0.0};
    default:
        return {0.0, 1.0};
    }
}

} // namespace

void calc_real_spherical_harmonic(int angular_momentum, int magnetic,
                                  std::span<const double> unit_vectors,
                                  std::span<double> harmonic) {
    assert(unit_vectors.size() % 3 == 0 && "unit_vectors 须为 [ng*3] 行主序");
    const std::size_t ng = unit_vectors.size() / 3;
    assert(harmonic.size() == ng && "harmonic 输出须为 [ng]");

    if (angular_momentum == 0 && magnetic == 0) {
        // Y_00 = 1/√(4π)：各向同性，与方向无关（G+k = 0 的行也取这个值，取向不影响 s 通道）。
        const double value = 1.0 / std::sqrt(4.0 * std::numbers::pi);
        for (std::size_t ig = 0; ig < ng; ++ig) {
            harmonic[ig] = value;
        }
        return;
    }
    if (angular_momentum == 1 && magnetic >= -1 && magnetic <= 1) {
        // comp 映射 {−1 → y, 0 → z, 1 → x}（与 Python `_real_spherical_harmonic` 逐一对应）。
        const int component = magnetic == -1 ? 1 : (magnetic == 0 ? 2 : 0);
        const double value = std::sqrt(3.0 / (4.0 * std::numbers::pi));
        for (std::size_t ig = 0; ig < ng; ++ig) {
            harmonic[ig] = value * unit_vectors[ig * 3 + static_cast<std::size_t>(component)];
        }
        return;
    }
    // l ≥ 2 与越界 m 未实现：高 l 需另立卡（本卡范围只有 s、p 通道）。debug 断言失败；
    // release 下置零以保持"无 NaN/无未初始化读"的确定性行为（不静默给出错误物理）。
    assert(false && "实球谐只实现 l = 0, 1（高 l 需另立任务卡）");
    for (std::size_t ig = 0; ig < ng; ++ig) {
        harmonic[ig] = 0.0;
    }
}

std::size_t kb_column_rank(std::span<const int> angular_momenta, std::size_t natom) {
    // l 升序去重扫描（与列走查同序）：每个 l 的列数是 channel_projectors_l·(2l+1)·natom。
    // 必须乘 channel_projectors_l——列走查为同 l 的每个投影子各铺一列，漏乘会让 rank 小于
    // 实际列数（同 l 多投影子 ⇒ 写越界）。纯计数：两遍扫描、无分配。
    int maximum_angular_momentum = -1;
    for (const int value : angular_momenta) {
        maximum_angular_momentum =
            value > maximum_angular_momentum ? value : maximum_angular_momentum;
    }
    std::size_t rank = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum_angular_momentum;
         ++angular_momentum) {
        std::size_t channel_projectors = 0;
        for (const int value : angular_momenta) {
            channel_projectors += value == angular_momentum ? 1U : 0U;
        }
        rank += channel_projectors * static_cast<std::size_t>(2 * angular_momentum + 1) * natom;
    }
    return rank;
}

void calc_kb_factorization(
    std::span<const double> beta_radial, std::span<const int> angular_momenta,
    std::span<const double> projector_coupling, std::span<const double> atom_positions,
    std::span<const double> g_shifted, std::span<const double> grid_radius,
    std::span<const double> grid_weights, std::span<double> g_norm, std::span<double> unit_vectors,
    std::span<double> integrand, std::span<double> radial_fourier,
    std::span<double> channel_fourier, std::span<std::complex<double>> atom_phase,
    std::span<std::complex<double>> projectors, std::span<double> channel_coupling) {
    assert(g_shifted.size() % 3 == 0 && "g_shifted 须为 [ng*3] 行主序（G+k）");
    assert(atom_positions.size() % 3 == 0 && "atom_positions 须为 [natom*3] 行主序");
    const std::size_t ng = g_shifted.size() / 3;
    const std::size_t natom = atom_positions.size() / 3;
    const std::size_t number_of_projectors = angular_momenta.size();
    const std::size_t nmesh = grid_radius.size();
    assert(grid_weights.size() == nmesh && "grid_weights 须与 grid_radius 同长");
    assert(beta_radial.size() == number_of_projectors * nmesh && "beta_radial 须为 [nproj*nmesh]");
    assert(projector_coupling.size() == number_of_projectors * number_of_projectors &&
           "projector_coupling 须为 [nproj*nproj]");

    // rank = natom·Σ_l channel_projectors_l·(2l+1)：单一共享计数（kb.h::kb_column_rank），
    // 调用方/tests/应力层都用它，防公式漂移（同 l 多投影子时 rank 必须含 channel_projectors）。
    const std::size_t rank = kb_column_rank(angular_momenta, natom);

    assert(g_norm.size() == ng && "g_norm 须为 [ng]");
    assert(unit_vectors.size() == ng * 3 && "unit_vectors 须为 [ng*3]");
    assert(atom_phase.size() == ng && "atom_phase 须为 [ng]");
    assert(integrand.size() == nmesh && "integrand 须为 [nmesh]");
    assert(radial_fourier.size() == number_of_projectors * ng && "radial_fourier 须为 [nproj*ng]");
    assert(channel_fourier.size() == number_of_projectors * ng &&
           "channel_fourier 须为 [nproj*ng]");
    assert(projectors.size() == ng * rank && "projectors 输出须为 [ng*rank]");
    assert(channel_coupling.size() == rank * rank && "channel_coupling 输出须为 [rank*rank]");

    // |G+k| 与单位方向：G+k = 0 的取向无定义，给零向量（除以 1）避免 0/0；该类行对 l ≥ 1
    // 的投影子恒为 0，故单位方向的取值不影响物理。
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double* row = g_shifted.data() + ig * 3;
        const double norm = std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
        g_norm[ig] = norm;
        const double denominator = norm > 0.0 ? norm : 1.0;
        double* unit = unit_vectors.data() + ig * 3;
        unit[0] = row[0] / denominator;
        unit[1] = row[1] / denominator;
        unit[2] = row[2] / denominator;
    }

    // β̃ 的径向部分：∫r²β(r) j_l(qr) dr = Σ_k (r·β)_k·j_l(q·r_k)·r_k·rab_k。
    // 表里已含一个 r（UPF 的 r× 约定），测度再带一个 r ⇒ integrand 有**两个** grid_radius 因子。
    // 逐 q O(1) 的 07 离散求和，禁物化 (ng, nmesh) 稠密 j_l 表。
    const std::span<const double> g_norm_view(g_norm.data(), ng);
    for (std::size_t projector = 0; projector < number_of_projectors; ++projector) {
        const double* table = beta_radial.data() + projector * nmesh;
        for (std::size_t index = 0; index < nmesh; ++index) {
            integrand[index] = table[index] * grid_radius[index] * grid_weights[index];
        }
        calc_radial_bessel_transform(integrand, grid_radius, angular_momenta[projector],
                                     g_norm_view, radial_fourier.subspan(projector * ng, ng));
    }

    // 耦合 C 先整体置零：跨原子 / 跨 m / 跨 l 的元素必须精确为 0（不是靠调用方清零），
    // 下面只填「同原子 + 同 (l, m)」的块。
    for (std::size_t index = 0; index < rank * rank; ++index) {
        channel_coupling[index] = 0.0;
    }

    // 列序 (l, m, atom, projector)：column 是 (l,m,atom,projector) 的行进列号，
    // 顺序固定后逐列可直接与 Python 的 `columns.append` 序对照。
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
        const std::complex<double> channel_phase = channel_phase_factor(angular_momentum);
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            // channel_fourier = 4π·Y_lm(G+k)·β̃(G+k)（实）；(−i)^l 是整通道的常数相位，
            // 留到写 P 列时乘（与 Python 的 4π·phase·harmonic·radial_fourier 等价）。
            for (std::size_t projector = 0; projector < number_of_projectors; ++projector) {
                if (angular_momenta[projector] != angular_momentum) {
                    continue;
                }
                const std::span<double> row = channel_fourier.subspan(projector * ng, ng);
                calc_real_spherical_harmonic(
                    angular_momentum, magnetic,
                    std::span<const double>(unit_vectors.data(), unit_vectors.size()), row);
                const double* radial = radial_fourier.data() + projector * ng;
                for (std::size_t ig = 0; ig < ng; ++ig) {
                    // l ≥ 1 在 G+k = 0 处为 0：j_l(0) = 0 且取向无意义（l = 0 不受影响）。
                    if (angular_momentum > 0 && !(g_norm[ig] > 0.0)) {
                        row[ig] = 0.0;
                        continue;
                    }
                    row[ig] = 4.0 * std::numbers::pi * row[ig] * radial[ig];
                }
            }
            for (std::size_t atom = 0; atom < natom; ++atom) {
                // 逐原子相位 e^{−i(G+k)·R_a}：结构因子只能以**差矢** S(G−G') 的形式出现，
                // 逐原子显式求和自动给出 Σ_a e^{−i(G−G')·R_a}（见头文件的反例说明）。
                const double* position = atom_positions.data() + atom * 3;
                for (std::size_t ig = 0; ig < ng; ++ig) {
                    const double* row = g_shifted.data() + ig * 3;
                    const double argument =
                        -(row[0] * position[0] + row[1] * position[1] + row[2] * position[2]);
                    atom_phase[ig] = std::polar(1.0, argument);
                }
                std::size_t projector_position = 0;
                for (std::size_t projector = 0; projector < number_of_projectors; ++projector) {
                    if (angular_momenta[projector] != angular_momentum) {
                        continue;
                    }
                    const double* fourier = channel_fourier.data() + projector * ng;
                    const std::size_t column_index = column + projector_position;
                    for (std::size_t ig = 0; ig < ng; ++ig) {
                        projectors[ig * rank + column_index] =
                            std::complex<double>(fourier[ig], 0.0) * atom_phase[ig] * channel_phase;
                    }
                    // C 的块：同一原子内、同一 (l, m) 通道的 D_ij（本通道内 projector 的
                    // 局部序与全局序一致，故按位置直接落块）。
                    std::size_t other_position = 0;
                    for (std::size_t other = 0; other < number_of_projectors; ++other) {
                        if (angular_momenta[other] != angular_momentum) {
                            continue;
                        }
                        channel_coupling[column_index * rank + column + other_position] =
                            projector_coupling[projector * number_of_projectors + other];
                        ++other_position;
                    }
                    ++projector_position;
                }
                column += channel_projectors;
            }
        }
    }
    // 列走查铺列数必须恰好等于 kb_column_rank 给出的秩（同 l 多投影子时 rank 漏乘因子会在这里
    // 立刻暴露，而不是把 P/C 写出缓冲）。
    assert(column == rank && "列走查铺列数与 kb_column_rank 不一致");
}

} // namespace abk
