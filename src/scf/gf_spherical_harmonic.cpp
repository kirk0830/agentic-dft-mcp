#include "adm/scf/gf_spherical_harmonic.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>

namespace adm {
namespace {

// 归一常数 √[(2l+1)/(4π)·(l−|m|)!/(l+|m|)!]·√(2−δ_m0)（ADR-0052 D2）。
// 阶乘比 (l−|m|)!/(l+|m|)! = 1/∏_{d=l−|m|+1}^{l+|m|} d 用连乘累积，禁先算大阶乘（大数溢出）。
double harmonic_norm(int angular_momentum, int magnetic, int order) {
    double ratio = 1.0;
    for (int divisor = angular_momentum - order + 1; divisor <= angular_momentum + order;
         ++divisor) {
        ratio /= static_cast<double>(divisor);
    }
    const double diagonal = magnetic == 0 ? 1.0 : 0.0; // δ_m0：m=0 无额外 √2，m≠0 乘 √2
    return std::sqrt((2.0 * static_cast<double>(angular_momentum) + 1.0) /
                     (4.0 * std::numbers::pi) * ratio * (2.0 - diagonal));
}

// 无 CS 相位的连带勒让德 P_l^{|m|}(cosθ)（ADR-0052 D2，与 Python `_associated_legendre` 同式）。
// P_m^m = (2m−1)!!·sin^mθ 起步，先爬一格得 P_{m+1}^m，再通用三项递推到 l：
//   (l−m)P_l^m = (2l−1)cosθ·P_{l−1}^m − (l+m−1)·P_{l−2}^m
double associated_legendre(int order, int angular_momentum, double cos_theta, double sin_theta) {
    double double_factorial = 1.0;
    for (int factor = 1; factor <= order; ++factor) {
        double_factorial *= static_cast<double>(2 * factor - 1);
    }
    double sine_power = 1.0;
    for (int exponent = 0; exponent < order; ++exponent) {
        sine_power *= sin_theta;
    }
    double previous = double_factorial * sine_power;
    if (angular_momentum == order) {
        return previous;
    }
    double current = (2.0 * static_cast<double>(order) + 1.0) * cos_theta * previous;
    if (angular_momentum == order + 1) {
        return current;
    }
    for (int degree = order + 2; degree <= angular_momentum; ++degree) {
        const double following = ((2.0 * static_cast<double>(degree) - 1.0) * cos_theta * current -
                                  (static_cast<double>(degree + order) - 1.0) * previous) /
                                 static_cast<double>(degree - order);
        previous = current;
        current = following;
    }
    return current;
}

} // namespace

void calc_gf_spherical_harmonic(int angular_momentum, int magnetic,
                                std::span<const double> unit_vectors, std::span<double> harmonic) {
    assert(angular_momentum >= 0 && "l 须非负");
    assert(magnetic >= -angular_momentum && magnetic <= angular_momentum && "|m| 须 ≤ l");
    assert(unit_vectors.size() % 3 == 0 && "unit_vectors 须为 [ng*3] 行主序");
    assert(harmonic.size() == unit_vectors.size() / 3 && "harmonic 输出须为 [ng]");
    // 与 kb.cpp 同例：入库构建面不定义 NDEBUG（CMake 默认 Release 但保留 assert），故非法输入
    // 必被断言拒绝；下面分支只在假想 NDEBUG 构建下显式填 0 保持无 NaN/无未初始化读。
    if (angular_momentum < 0 || magnetic < -angular_momentum || magnetic > angular_momentum ||
        unit_vectors.size() % 3 != 0 || harmonic.size() != unit_vectors.size() / 3) {
        for (double& value : harmonic) {
            value = 0.0;
        }
        return;
    }

    const int order = magnetic < 0 ? -magnetic : magnetic;
    const double norm = harmonic_norm(angular_momentum, magnetic, order);
    const std::size_t ng = harmonic.size();
    for (std::size_t index = 0; index < ng; ++index) {
        const double direction_x = unit_vectors[index * 3];
        const double direction_y = unit_vectors[index * 3 + 1];
        const double direction_z = unit_vectors[index * 3 + 2];
        // 零向量（G+k=0）：取向无定义，l≥1 置零、l=0 取各向同性常数（kb.h:104-106 先例）。
        if (!(direction_x * direction_x + direction_y * direction_y + direction_z * direction_z >
              0.0)) {
            harmonic[index] = angular_momentum == 0 ? norm : 0.0;
            continue;
        }
        const double one_minus_square = 1.0 - direction_z * direction_z;
        const double sin_theta = std::sqrt(one_minus_square > 0.0 ? one_minus_square : 0.0);
        const double azimuthal_angle = std::atan2(direction_y, direction_x);
        const double legendre =
            associated_legendre(order, angular_momentum, direction_z, sin_theta);
        const double azimuthal = magnetic >= 0
                                     ? std::cos(static_cast<double>(order) * azimuthal_angle)
                                     : std::sin(static_cast<double>(order) * azimuthal_angle);
        harmonic[index] = norm * legendre * azimuthal;
    }
}

} // namespace adm
