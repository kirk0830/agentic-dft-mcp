#include "adm/scf/kb.h"

namespace adm {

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

} // namespace adm
