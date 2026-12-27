#include "adm/pw/spectral_sum.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace adm {
namespace {

using Complex = std::complex<double>;

// 形状乘积（nbands·ng 等）溢出检查：回绕会让长度校验静默放行。
std::size_t checked_product(std::size_t left, std::size_t right, const char* label) {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::invalid_argument(std::string("spectral_sum: ") + label + " 乘积溢出");
    }
    return left * right;
}

void require_length(std::size_t actual, std::size_t expected, const char* name) {
    if (actual != expected) {
        throw std::invalid_argument(std::string("spectral_sum: ") + name + " 长(" +
                                    std::to_string(actual) + ")须等于 " + std::to_string(expected));
    }
}

} // namespace

void spectral_sum(std::span<const std::complex<double>> coefficients, std::size_t nbands,
                  std::size_t ng, std::span<const double> g_vectors, std::span<const double> points,
                  std::size_t npoints, std::span<std::complex<double>> results) {
    require_length(coefficients.size(), checked_product(nbands, ng, "nbands·ng"), "coefficients");
    require_length(g_vectors.size(), checked_product(ng, 3U, "3·ng"), "g_vectors");
    require_length(points.size(), checked_product(npoints, 3U, "3·npoints"), "points");
    require_length(results.size(), checked_product(nbands, npoints, "nbands·npoints"), "results");
    // 空批（nbands == 0 或 npoints == 0）：results 必为空，no-op。
    if (results.empty()) {
        return;
    }
    // ng == 0：空和 ⇒ 每个输出元素显式写 0+0i（不留未初始化值）。
    if (ng == 0U) {
        std::fill(results.begin(), results.end(), Complex(0.0, 0.0));
        return;
    }
    // 相位块上限 = SPECTRAL_SUM_CHUNK_ELEMENTS 元素（每块 ≤ 2e6 complex128 ≈ 32 MB）；
    // 块划分与线程数无关（每线程只处理自己的块、各持一块临时相位矩阵）。
    const std::size_t chunk_points = std::max<std::size_t>(1U, SPECTRAL_SUM_CHUNK_ELEMENTS / ng);
    const std::size_t chunk_count =
        npoints / chunk_points + (npoints % chunk_points == 0U ? 0U : 1U);

    // 并行维 = 点块；块之间输出槽位互不重叠（无竞争、无跨块归约）。
#pragma omp parallel for schedule(static)
    for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
        const std::size_t begin = chunk * chunk_points;
        const std::size_t stop = std::min(npoints, begin + chunk_points);
        const std::size_t count = stop - begin;
        // 本块相位矩阵（count × ng，行 = 点、列 = G）；出作用域即释（有界临时数组）。
        std::vector<Complex> phase(count * ng);
        for (std::size_t point = 0; point < count; ++point) {
            const double point_x = points[3U * (begin + point)];
            const double point_y = points[3U * (begin + point) + 1U];
            const double point_z = points[3U * (begin + point) + 2U];
            Complex* phase_row = phase.data() + point * ng;
            for (std::size_t g = 0; g < ng; ++g) {
                const double phase_angle = g_vectors[3U * g] * point_x +
                                           g_vectors[3U * g + 1U] * point_y +
                                           g_vectors[3U * g + 2U] * point_z;
                phase_row[g] = std::exp(Complex(0.0, phase_angle));
            }
        }
        // 每点对 G 升序顺序归约（与线程数逐位无关）；写 results[b·npoints + p] 自己的槽位。
        for (std::size_t band = 0; band < nbands; ++band) {
            const Complex* coefficient_row = coefficients.data() + band * ng;
            Complex* result_row = results.data() + band * npoints + begin;
            for (std::size_t point = 0; point < count; ++point) {
                const Complex* phase_row = phase.data() + point * ng;
                Complex sum(0.0, 0.0);
                for (std::size_t g = 0; g < ng; ++g) {
                    sum += coefficient_row[g] * phase_row[g];
                }
                result_row[point] = sum;
            }
        }
    }
}

} // namespace adm
