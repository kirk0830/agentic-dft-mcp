#include "adm/geometry/reciprocal_space_partition_scheme.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace adm {
namespace {

bool is_finite_cell(std::span<const double> lattice) noexcept {
    if (lattice.size() != 9) {
        return false;
    }
    for (const double value : lattice) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

double determinant(const double* cell) noexcept {
    return cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
           cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
           cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
}

// 常数规模缩放行列式：det(A) = scale³·det(A/scale)，scale 为最大绝对元素；
// 归一化后元素不超 1，避免有限晶胞的未缩放中间量溢出成 inf。
bool scaled_determinant(const double* cell, double& normalized_determinant,
                        double& scale) noexcept {
    scale = 0.0;
    for (std::size_t index = 0; index < 9; ++index) {
        scale = std::max(scale, std::abs(cell[index]));
    }
    if (!(scale > 0.0)) {
        return false;
    }
    std::array<double, 9> normalized{};
    for (std::size_t index = 0; index < 9; ++index) {
        normalized[index] = cell[index] / scale;
    }
    normalized_determinant = determinant(normalized.data());
    return std::isfinite(normalized_determinant) && normalized_determinant != 0.0;
}

} // namespace

bool is_inside_cutoff(const ReciprocalSpacePartitionScheme& scheme,
                      const double g_cart[3]) noexcept {
    // |G+k|²/2：g_cart 传入的是 (G+k) 的笛卡尔分量，单位 Hartree（ħ²/2m = 1）。
    const double kinetic =
        0.5 * (g_cart[0] * g_cart[0] + g_cart[1] * g_cart[1] + g_cart[2] * g_cart[2]);
    return kinetic <= scheme.cutoff;
}

bool calc_cell_volume(std::span<const double> lattice, double& volume) noexcept {
    if (!is_finite_cell(lattice)) {
        return false;
    }
    double normalized_determinant = 0.0;
    double scale = 0.0;
    if (!scaled_determinant(lattice.data(), normalized_determinant, scale)) {
        return false;
    }
    // det(A) = 2^(3·e_s)·(m_s³·det(A/s))，scalbn 一次合成指数，避免 s³ 中间量溢出。
    int scale_exponent = 0;
    const double scale_mantissa = std::frexp(scale, &scale_exponent);
    const double scale_cubed = scale_mantissa * scale_mantissa * scale_mantissa;
    const double cell_determinant =
        std::scalbn(normalized_determinant * scale_cubed, 3 * scale_exponent);
    const double cell_volume = std::abs(cell_determinant);
    if (!std::isfinite(cell_volume) || cell_volume == 0.0) {
        return false;
    }
    volume = cell_volume;
    return true;
}

bool calc_reciprocal_lattice(std::span<const double> lattice,
                             std::span<double> reciprocal) noexcept {
    if (reciprocal.size() != 9 || !is_finite_cell(lattice)) {
        return false;
    }
    double normalized_determinant = 0.0;
    double scale = 0.0;
    if (!scaled_determinant(lattice.data(), normalized_determinant, scale)) {
        return false;
    }
    const double* cell = lattice.data();
    std::array<double, 9> normalized{};
    for (std::size_t index = 0; index < 9; ++index) {
        normalized[index] = cell[index] / scale;
    }
    // 伴随矩阵 adj(A/s) = adj(A)/s²；inv(A) = adj(A/s)/(s·det(A/s))。
    std::array<double, 9> adjugate{};
    adjugate[0] = normalized[4] * normalized[8] - normalized[5] * normalized[7];
    adjugate[1] = normalized[2] * normalized[7] - normalized[1] * normalized[8];
    adjugate[2] = normalized[1] * normalized[5] - normalized[2] * normalized[4];
    adjugate[3] = normalized[5] * normalized[6] - normalized[3] * normalized[8];
    adjugate[4] = normalized[0] * normalized[8] - normalized[2] * normalized[6];
    adjugate[5] = normalized[2] * normalized[3] - normalized[0] * normalized[5];
    adjugate[6] = normalized[3] * normalized[7] - normalized[4] * normalized[6];
    adjugate[7] = normalized[1] * normalized[6] - normalized[0] * normalized[7];
    adjugate[8] = normalized[0] * normalized[4] - normalized[1] * normalized[3];
    // s·det(A/s) 以 2 的幂次与尾数表示，避免该乘积溢出或下溢。
    int scale_exponent = 0;
    int determinant_exponent = 0;
    const double scale_mantissa = std::frexp(scale, &scale_exponent);
    const double determinant_mantissa = std::frexp(normalized_determinant, &determinant_exponent);
    const double divisor = scale_mantissa * determinant_mantissa;
    const int divisor_exponent = scale_exponent + determinant_exponent;
    std::array<double, 9> result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            const double inverse =
                std::scalbn(adjugate[column * 3 + row] / divisor, -divisor_exponent);
            result[row * 3 + column] = 2.0 * std::numbers::pi * inverse;
        }
    }
    for (const double value : result) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    for (std::size_t index = 0; index < 9; ++index) {
        reciprocal[index] = result[index];
    }
    return true;
}

} // namespace adm
