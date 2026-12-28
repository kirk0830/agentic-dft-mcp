#include "adm/scf/hartree_multipole.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "adm/scf/spherical_harmonic.h"

namespace adm {
namespace {

// 每块近邻对 Y 矩阵的字节预算（有界临时内存，防大点集峰值失控）。
constexpr double kPairBlockBytes = 4.0 * 1024.0 * 1024.0;
constexpr double kTinyDistance = 1e-13;

void require_valid(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

// r_v 上的分段下标：upper_bound − 1 夹紧到 [0, segment_count−1]（d < r_v[0] 时落第 0 段）。
std::size_t segment_of(std::span<const double> r_v, double distance) {
    const auto upper = std::upper_bound(r_v.begin(), r_v.end(), distance);
    if (upper == r_v.begin()) {
        return 0U;
    }
    const std::size_t index = static_cast<std::size_t>(upper - r_v.begin() - 1);
    const std::size_t last = r_v.size() - 2U;
    return index < last ? index : last;
}

} // namespace

void calc_hartree_multipole_sr(std::span<const double> points, std::span<const double> centers,
                               std::span<const std::int64_t> center_table_idx,
                               std::span<const double> r_v, std::span<const double> coeffs,
                               int l_max, double cutoff_radius, double background_constant, std::size_t chunk_size,
                               std::span<double> result) {
    require_valid(l_max >= 0, "l_max 必须 >= 0");
    require_valid(std::isfinite(cutoff_radius) && cutoff_radius > 0.0, "cutoff_radius 必须为有限正数");
    require_valid(std::isfinite(background_constant), "background_constant 必须有限");
    require_valid(chunk_size >= 1U, "chunk_size 必须为正整数");
    require_valid(points.size() % 3U == 0U, "points 长度必须是 3 的整数倍");
    require_valid(centers.size() % 3U == 0U, "centers 长度必须是 3 的整数倍");
    const std::size_t point_count = points.size() / 3U;
    const std::size_t center_count = centers.size() / 3U;
    require_valid(center_table_idx.size() == center_count, "center_table_idx 长度须等于中心数");
    require_valid(result.size() == point_count, "result 长度须等于点数");
    require_valid(r_v.size() >= 2U, "r_v 至少需 2 个节点");
    for (std::size_t i = 0U; i < r_v.size(); ++i) {
        require_valid(std::isfinite(r_v[i]), "r_v 含 NaN/Inf");
        if (i > 0U) {
            require_valid(r_v[i] > r_v[i - 1U], "r_v 必须严格递增");
        }
    }
    const std::size_t segment_count = r_v.size() - 1U;
    const std::size_t side = static_cast<std::size_t>(l_max) + 1U;
    const std::size_t channel_count = side * side;
    const std::size_t table_stride = channel_count * segment_count * 4U;
    require_valid(coeffs.size() % table_stride == 0U,
                  "coeffs 长度须为 (channel_count·(n_rv−1)·4) 的整数倍");
    const std::size_t n_table = coeffs.size() / table_stride;
    require_valid(n_table >= 1U, "coeffs 至少需 1 张表");
    for (std::size_t j = 0U; j < center_count; ++j) {
        const std::int64_t table_value = center_table_idx[j];
        require_valid(table_value >= 0 && static_cast<std::size_t>(table_value) < n_table,
                      "center_table_idx 越出表范围");
    }
    for (const double value : coeffs) {
        require_valid(std::isfinite(value), "coeffs 含 NaN/Inf");
    }

    std::fill(result.begin(), result.end(), background_constant);
    if (point_count == 0U) {
        return;
    }

    const double cutoff_squared = cutoff_radius * cutoff_radius;
    const double budget_pairs = kPairBlockBytes / (8.0 * static_cast<double>(channel_count));
    const std::size_t pair_block =
        budget_pairs >= 1.0 ? static_cast<std::size_t>(budget_pairs) : 1U;

    std::vector<double> units;
    std::vector<double> radii;
    std::vector<std::size_t> point_of;
    std::vector<std::size_t> table_of;
    std::vector<std::size_t> seg_of;
    std::vector<double> harmonic;
    std::vector<double> harmonic_buffer;

    for (std::size_t point_start = 0U; point_start < point_count; point_start += chunk_size) {
        const std::size_t point_stop = std::min(point_start + chunk_size, point_count);
        units.clear();
        radii.clear();
        point_of.clear();
        table_of.clear();
        seg_of.clear();
        for (std::size_t j = 0U; j < center_count; ++j) {
            const std::size_t table = static_cast<std::size_t>(center_table_idx[j]);
            const double center_x = centers[3U * j];
            const double center_y = centers[3U * j + 1U];
            const double center_z = centers[3U * j + 2U];
            for (std::size_t i = point_start; i < point_stop; ++i) {
                const double delta_x = points[3U * i] - center_x;
                const double delta_y = points[3U * i + 1U] - center_y;
                const double delta_z = points[3U * i + 2U] - center_z;
                const double distance_squared = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
                if (!(distance_squared < cutoff_squared)) {
                    continue;
                }
                const double distance = std::sqrt(distance_squared);
                if (distance > 0.0) {
                    units.push_back(delta_x / distance);
                    units.push_back(delta_y / distance);
                    units.push_back(delta_z / distance);
                } else {
                    units.push_back(0.0);
                    units.push_back(0.0);
                    units.push_back(0.0);
                }
                radii.push_back(distance);
                point_of.push_back(i);
                table_of.push_back(table);
                seg_of.push_back(segment_of(r_v, distance));
            }
        }
        const std::size_t n_pairs = radii.size();
        for (std::size_t pair_start = 0U; pair_start < n_pairs; pair_start += pair_block) {
            const std::size_t pair_stop = std::min(pair_start + pair_block, n_pairs);
            const std::size_t m = pair_stop - pair_start;
            harmonic.assign(m * channel_count, 0.0);
            harmonic_buffer.resize(m);
            const std::span<const double> unit_block(units.data() + 3U * pair_start, 3U * m);
            const std::span<double> column_span(harmonic_buffer.data(), m);
            std::size_t channel = 0U;
            for (int l = 0; l <= l_max; ++l) {
                for (int magnetic = -l; magnetic <= l; ++magnetic) {
                    calc_spherical_harmonic(l, magnetic, unit_block, column_span);
                    for (std::size_t row = 0U; row < m; ++row) {
                        harmonic[row * channel_count + channel] = harmonic_buffer[row];
                    }
                    ++channel;
                }
            }
            for (std::size_t row = 0U; row < m; ++row) {
                const std::size_t pair = pair_start + row;
                const std::size_t segment = seg_of[pair];
                const double offset = radii[pair] - r_v[segment];
                const double* base =
                    coeffs.data() + (table_of[pair] * channel_count * segment_count + segment) * 4U;
                const double* harmonic_row = harmonic.data() + row * channel_count;
                double acc = 0.0;
                for (std::size_t channel_index = 0U; channel_index < channel_count; ++channel_index) {
                    const double* quartet = base + channel_index * segment_count * 4U;
                    const double term_value = ((quartet[0] * offset + quartet[1]) * offset + quartet[2]) * offset + quartet[3];
                    acc += term_value * harmonic_row[channel_index];
                }
                result[point_of[pair]] += acc;
            }
        }
    }
}

} // namespace adm
