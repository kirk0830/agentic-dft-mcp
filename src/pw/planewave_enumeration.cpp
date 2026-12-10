#include "adm/pw/planewave_enumeration.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace adm {
namespace {

// 与 Python 参考一致的单精度修正：恰在球面的分量不因舍入被丢掉。
constexpr double SPHERE_TOLERANCE = 1e-12;

// 全局网格下标是 int32（ADR-0035 g_index_glb），故 npt - 1 <= INT32_MAX。
constexpr std::size_t MAX_GRID_POINTS =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U;

// 各轴为正且展平点数不超过 int32 可表示范围；失败不改 npt。
bool grid_point_count(std::span<const std::size_t> ngrid, std::size_t& npt) noexcept {
    if (ngrid.size() != 3) {
        return false;
    }
    std::size_t product = 1U;
    for (const std::size_t axis_shape : ngrid) {
        if (axis_shape == 0U || axis_shape > MAX_GRID_POINTS / product) {
            return false;
        }
        product *= axis_shape;
    }
    npt = product;
    return true;
}

bool is_finite_values(std::span<const double> values) noexcept {
    for (const double value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

// 对齐 numpy rint(fftfreq(size)*size)：偶数网格 Nyquist 取最负 -size/2。
std::int32_t signed_frequency(std::size_t position, std::size_t size) noexcept {
    const std::size_t half = (size - 1U) / 2U;
    if (position <= half) {
        return static_cast<std::int32_t>(position);
    }
    return static_cast<std::int32_t>(static_cast<std::int64_t>(position) -
                                     static_cast<std::int64_t>(size));
}

// 完整网格每轴最大 |signed frequency|：偶数取 size/2（Nyquist），奇数取 (size-1)/2。
std::size_t frequency_bound(std::size_t size) noexcept {
    return size % 2U == 0U ? size / 2U : (size - 1U) / 2U;
}

template <typename Visit>
void visit_grid_points(std::span<const std::size_t> ngrid, Visit&& visit) {
    const std::size_t ngrid_x = ngrid[0];
    const std::size_t ngrid_y = ngrid[1];
    const std::size_t ngrid_z = ngrid[2];
    for (std::size_t column_x = 0; column_x < ngrid_x; ++column_x) {
        for (std::size_t column_y = 0; column_y < ngrid_y; ++column_y) {
            for (std::size_t plane_z = 0; plane_z < ngrid_z; ++plane_z) {
                const std::array<std::int32_t, 3> frequency = {signed_frequency(column_x, ngrid_x),
                                                               signed_frequency(column_y, ngrid_y),
                                                               signed_frequency(plane_z, ngrid_z)};
                const std::size_t flat = (column_x * ngrid_y + column_y) * ngrid_z + plane_z;
                visit(flat, frequency);
            }
        }
    }
}

// 完整网格上判球：g_cart = triples @ reciprocal（reciprocal 行是 b_i），再用 G+k 判据。
bool is_inside_sphere(const std::array<std::int32_t, 3>& frequency, const double* reciprocal,
                      const double* k_cart, double cutoff) noexcept {
    double g_cart_x = 0.0;
    double g_cart_y = 0.0;
    double g_cart_z = 0.0;
    for (std::size_t direction = 0; direction < 3; ++direction) {
        const double factor = static_cast<double>(frequency[direction]);
        g_cart_x += factor * reciprocal[direction * 3 + 0];
        g_cart_y += factor * reciprocal[direction * 3 + 1];
        g_cart_z += factor * reciprocal[direction * 3 + 2];
    }
    const double shifted_x = g_cart_x + k_cart[0];
    const double shifted_y = g_cart_y + k_cart[1];
    const double shifted_z = g_cart_z + k_cart[2];
    const double kinetic =
        0.5 * (shifted_x * shifted_x + shifted_y * shifted_y + shifted_z * shifted_z);
    return kinetic <= cutoff * (1.0 + SPHERE_TOLERANCE);
}

bool touches_frequency_bound(const std::array<std::int32_t, 3>& frequency,
                             const std::array<std::size_t, 3>& bound) noexcept {
    for (std::size_t direction = 0; direction < 3; ++direction) {
        const std::int64_t magnitude = std::abs(static_cast<std::int64_t>(frequency[direction]));
        if (static_cast<std::size_t>(magnitude) >= bound[direction]) {
            return true;
        }
    }
    return false;
}

bool accumulate_checked(std::size_t& total, std::size_t amount) noexcept {
    if (amount > std::numeric_limits<std::size_t>::max() - total) {
        return false;
    }
    total += amount;
    return true;
}

} // namespace

bool calc_grid_miller_triples(std::span<const std::size_t> ngrid,
                              std::span<std::int32_t> triples) noexcept {
    std::size_t npt = 0;
    if (!grid_point_count(ngrid, npt)) {
        return false;
    }
    if (npt > std::numeric_limits<std::size_t>::max() / 3U || triples.size() != 3U * npt) {
        return false;
    }
    visit_grid_points(ngrid,
                      [&triples](std::size_t flat, const std::array<std::int32_t, 3>& frequency) {
                          triples[3U * flat + 0] = frequency[0];
                          triples[3U * flat + 1] = frequency[1];
                          triples[3U * flat + 2] = frequency[2];
                      });
    return true;
}

bool calc_k_sphere_indices(std::span<const double> reciprocal, std::span<const std::size_t> ngrid,
                           double cutoff, std::span<const double> k_cart,
                           std::span<std::int32_t> g_index_glb, std::span<std::int32_t> g_miller,
                           std::span<std::size_t> ng_per_k, std::size_t& ngmax) noexcept {
    std::size_t npt = 0;
    if (!grid_point_count(ngrid, npt)) {
        return false;
    }
    if (reciprocal.size() != 9 || k_cart.size() % 3U != 0U || k_cart.empty()) {
        return false;
    }
    if (!is_finite_values(reciprocal) || !is_finite_values(k_cart) || !std::isfinite(cutoff) ||
        cutoff < 0.0) {
        return false;
    }
    const std::size_t nk = k_cart.size() / 3U;
    if (ng_per_k.size() != nk) {
        return false;
    }
    const std::array<std::size_t, 3> bound = {frequency_bound(ngrid[0]), frequency_bound(ngrid[1]),
                                              frequency_bound(ngrid[2])};

    // 第一遍：只计数并检查空球/触边/容量；任何失败都不写调用者输出。
    std::size_t total = 0;
    std::size_t local_ngmax = 0;
    for (std::size_t ik = 0; ik < nk; ++ik) {
        const double* k_point = k_cart.data() + 3U * ik;
        std::size_t count = 0;
        bool touches = false;
        visit_grid_points(ngrid, [&](std::size_t, const std::array<std::int32_t, 3>& frequency) {
            if (is_inside_sphere(frequency, reciprocal.data(), k_point, cutoff)) {
                ++count;
                touches = touches || touches_frequency_bound(frequency, bound);
            }
        });
        if (count == 0U || touches) {
            return false;
        }
        local_ngmax = count > local_ngmax ? count : local_ngmax;
        if (!accumulate_checked(total, count)) {
            return false;
        }
    }
    if (g_index_glb.size() < total) {
        return false;
    }
    if (total > std::numeric_limits<std::size_t>::max() / 3U || g_miller.size() < 3U * total) {
        return false;
    }

    // 第二遍：布局为每 k 紧凑块（前缀和定位），全局下标随展平序天然严格升序。
    std::size_t offset = 0;
    for (std::size_t ik = 0; ik < nk; ++ik) {
        const double* k_point = k_cart.data() + 3U * ik;
        std::size_t count = 0;
        visit_grid_points(
            ngrid, [&](std::size_t flat, const std::array<std::int32_t, 3>& frequency) {
                if (!is_inside_sphere(frequency, reciprocal.data(), k_point, cutoff)) {
                    return;
                }
                const std::size_t row = offset + count;
                g_index_glb[row] = static_cast<std::int32_t>(flat);
                g_miller[3U * row + 0] = frequency[0];
                g_miller[3U * row + 1] = frequency[1];
                g_miller[3U * row + 2] = frequency[2];
                ++count;
            });
        ng_per_k[ik] = count;
        offset += count;
    }
    ngmax = local_ngmax;
    return true;
}

bool calc_stick_union_table(std::span<const std::int32_t> g_index_glb,
                            std::span<const std::size_t> ng_per_k,
                            std::span<const std::size_t> ngrid,
                            std::span<std::int32_t> stick_columns, std::span<std::size_t> stick_len,
                            std::size_t& ns_union) noexcept {
    std::size_t npt = 0;
    if (!grid_point_count(ngrid, npt)) {
        return false;
    }
    std::size_t total = 0;
    for (const std::size_t count : ng_per_k) {
        if (count > g_index_glb.size() - total) {
            return false;
        }
        total += count;
    }
    const std::size_t ngrid_y = ngrid[1];
    const std::size_t ngrid_z = ngrid[2];
    const std::size_t nstick = ngrid[0] * ngrid_y;

    try {
        // 固定网格规模标记/计数（npt 字节 + 棒表）：每点至多贡献一次，天然按 (棒, iz) 去重。
        std::vector<std::uint8_t> grid_point_marked(npt, 0U);
        std::vector<std::uint8_t> stick_present(nstick, 0U);
        std::vector<std::size_t> stick_count(nstick, 0U);
        std::size_t offset = 0;
        std::size_t union_size = 0;
        for (const std::size_t count : ng_per_k) {
            for (std::size_t ig = 0; ig < count; ++ig) {
                const std::int32_t global_index = g_index_glb[offset + ig];
                if (global_index < 0) {
                    return false;
                }
                const std::size_t index = static_cast<std::size_t>(global_index);
                if (index >= npt) {
                    return false;
                }
                if (grid_point_marked[index] != 0U) {
                    continue;
                }
                grid_point_marked[index] = 1U;
                const std::size_t stick = index / ngrid_z;
                if (stick_present[stick] == 0U) {
                    stick_present[stick] = 1U;
                    ++union_size;
                }
                ++stick_count[stick];
            }
            offset += count;
        }
        if (union_size > std::numeric_limits<std::size_t>::max() / 2U ||
            stick_columns.size() < 2U * union_size || stick_len.size() < union_size) {
            return false;
        }
        std::size_t column = 0;
        for (std::size_t stick = 0; stick < nstick; ++stick) {
            if (stick_present[stick] == 0U) {
                continue;
            }
            stick_columns[2U * column + 0] = static_cast<std::int32_t>(stick / ngrid_y);
            stick_columns[2U * column + 1] = static_cast<std::int32_t>(stick % ngrid_y);
            stick_len[column] = stick_count[stick];
            ++column;
        }
        ns_union = union_size;
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

} // namespace adm
