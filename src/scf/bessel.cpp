#include "abk/scf/bessel.h"

#include <cassert>
#include <cmath>
#include <cstddef>

namespace abk {

double calc_spherical_bessel(int angular_momentum, double argument) {
    assert(angular_momentum >= 0 && "球 Bessel 阶数须非负");
    assert(argument >= 0.0 && "球 Bessel 自变量须非负（本仓库只消费 |G|·r）");

    // x == 0 的解析极限：j₀(0) = 1、j_l>0(0) = 0（级数/递推在此都会出 0/0）。
    if (argument == 0.0) {
        return (angular_momentum == 0) ? 1.0 : 0.0;
    }

    if (argument < static_cast<double>(angular_momentum)) {
        // l > x：向上递推的舍入误差会压倒指数小的 j_l，改用全正项幂级数。
        // 首项 x^l/(2l+1)!!：分子分母都用连乘，避免 (2l+1)!! 与 x^l 先各自溢出。
        double summand = 1.0;
        for (int power = 0; power < angular_momentum; ++power) {
            summand *= argument;
        }
        for (int factor_index = 1; factor_index <= 2 * angular_momentum + 1; factor_index += 2) {
            summand /= static_cast<double>(factor_index);
        }

        const double argument_squared = argument * argument;
        double sum = summand;
        // summand_k/summand_{k−1} = −x²/(2k·(2l+2k+1))；x < l 时比值单调减向 0，级数必收敛。
        // 终止条件用 |summand| ≤ 1e-17·|sum| 且 summand 一旦下溢到 0 即停（首项在 x^{l}
        // 极小时会整体 下溢为 0，此时 j_l 已低于可表示范围，直接返回
        // 0）；迭代上限只防御交替和恰好落到 0 上 使相对判据失效的病态点。
        constexpr int MAX_ITERATION = 10000;
        for (int order = 1; order <= MAX_ITERATION && summand != 0.0; ++order) {
            summand *=
                -argument_squared / (2.0 * static_cast<double>(order) *
                                     (2.0 * static_cast<double>(angular_momentum + order) + 1.0));
            sum += summand;
            if (std::abs(summand) <= 1e-17 * std::abs(sum)) {
                break;
            }
        }
        return sum;
    }

    // x ≥ l：向上递推的稳定区。j₀、j₁ 用解析式（x ≥ l ≥ 1 > 0，无 0/0）。
    const double j_zero = std::sin(argument) / argument;
    if (angular_momentum == 0) {
        return j_zero;
    }
    const double j_one = (j_zero - std::cos(argument)) / argument;
    if (angular_momentum == 1) {
        return j_one;
    }
    double previous = j_zero;
    double current = j_one;
    for (int order = 2; order <= angular_momentum; ++order) {
        const double next =
            (2.0 * static_cast<double>(order) - 1.0) / argument * current - previous;
        previous = current;
        current = next;
    }
    return current;
}

void calc_radial_bessel_transform(std::span<const double> integrand,
                                  std::span<const double> grid_radius, int angular_momentum,
                                  std::span<const double> g_norm, std::span<double> transform) {
    assert(integrand.size() == grid_radius.size() && "integrand 与 grid_radius 须同长");
    assert(transform.size() == g_norm.size() && "transform 输出须与 g_norm 同长");

    const std::size_t grid_size = grid_radius.size();
    for (std::size_t norm_index = 0; norm_index < g_norm.size(); ++norm_index) {
        // 内层对径向网格标量累加：不物化 (npt, grid_size) 的 j_l 稠密表，额外内存 O(1)。
        double acc = 0.0;
        for (std::size_t grid_index = 0; grid_index < grid_size; ++grid_index) {
            acc += integrand[grid_index] *
                   calc_spherical_bessel(angular_momentum,
                                         g_norm[norm_index] * grid_radius[grid_index]);
        }
        transform[norm_index] = acc;
    }
}

} // namespace abk
