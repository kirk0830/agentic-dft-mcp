#include "adm/geometry/real_space_partition_scheme.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace adm {
namespace {

//: 网格点数受 int32 全局索引约束：npt - 1 <= INT32_MAX。
constexpr std::size_t MAX_GRID_POINTS = static_cast<std::size_t>(INT32_MAX) + 1U;
constexpr std::size_t MAX_GRID_HALF = (MAX_GRID_POINTS - 1U) / 4U;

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

// 常数规模缩放行列式判别退化：det(A) = scale³·det(A/scale)，scale 为最大绝对元素；
// 有限晶胞的未缩放中间量溢出成 inf 时不再误判为非有限体积。
bool determinant_is_nonzero(const double* cell) noexcept {
    double scale = 0.0;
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
    const double normalized_determinant = determinant(normalized.data());
    return std::isfinite(normalized_determinant) && normalized_determinant != 0.0;
}

double row_norm(const double* row) noexcept {
    return std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
}

} // namespace

std::size_t npt(const RealSpacePartitionScheme& scheme) noexcept {
    return scheme.ngrid[0] * scheme.ngrid[1] * scheme.ngrid[2];
}

bool calc_padded_grid_shape(std::span<const double> lattice, double cutoff,
                            std::span<std::size_t> ngrid) noexcept {
    if (ngrid.size() != 3 || !is_finite_cell(lattice)) {
        return false;
    }
    if (!std::isfinite(cutoff) || cutoff < 0.0) {
        return false;
    }
    if (!determinant_is_nonzero(lattice.data())) {
        return false;
    }
    const double g_max = std::sqrt(2.0 * cutoff);
    if (!std::isfinite(g_max)) {
        return false;
    }
    std::array<std::size_t, 3> shape{};
    for (std::size_t dim = 0; dim < 3; ++dim) {
        const double norm = row_norm(lattice.data() + dim * 3);
        if (!std::isfinite(norm)) {
            return false;
        }
        const double count = std::ceil(g_max * norm / (2.0 * std::numbers::pi));
        if (!std::isfinite(count) || count < 0.0 || count > static_cast<double>(MAX_GRID_HALF)) {
            return false;
        }
        shape[dim] = 4U * static_cast<std::size_t>(count) + 1U;
    }
    std::size_t product = 1U;
    for (const std::size_t axis_shape : shape) {
        if (axis_shape > MAX_GRID_POINTS / product) {
            return false;
        }
        product *= axis_shape;
    }
    for (std::size_t dim = 0; dim < 3; ++dim) {
        ngrid[dim] = shape[dim];
    }
    return true;
}

} // namespace adm
