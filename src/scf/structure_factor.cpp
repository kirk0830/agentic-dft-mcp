#include "abk/scf/structure_factor.h"

#include <cassert>
#include <cmath>
#include <cstddef>

namespace abk {

void calc_structure_factor(std::span<const double> g_cart, std::span<const double> atom_positions,
                           std::span<std::complex<double>> structure_factor) {
    assert(g_cart.size() % 3 == 0 && "g_cart 须为 [ng*3] 行主序");
    assert(atom_positions.size() % 3 == 0 && "atom_positions 须为 [natom*3] 行主序");
    const std::size_t ng = g_cart.size() / 3;
    assert(structure_factor.size() == ng && "structure_factor 输出须为 [ng]");

    const std::size_t natom = atom_positions.size() / 3;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double* g_row = g_cart.data() + ig * 3;
        std::complex<double> acc(0.0, 0.0);
        // 内层对原子标量累加：不物化 (ng, natom) 相位矩阵，额外内存 O(1)。
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double* position = atom_positions.data() + atom * 3;
            // e^{−iG·R}：负号是本仓库的相位约定（与 ρ(G) = (1/Ω)∫ρ e^{−iG·r} 一致）。
            const double phase =
                -(g_row[0] * position[0] + g_row[1] * position[1] + g_row[2] * position[2]);
            acc += std::polar(1.0, phase);
        }
        // G=0 行（g_row 全零）自然得到 natom + 0i：每个原子相位恰为 0，无需特判。
        structure_factor[ig] = acc;
    }
}

} // namespace abk
