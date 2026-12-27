#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/pw/box_fft.h"

// 盒几何四表校验/解析（BoxFft 与 BoxSpectral 共用单一校验实现；内部头，不进公共 API）。
// 校验口径（禁静默改尺寸 / 禁隐式转换）：
//   - 四 span 长度自洽：origin/spacing/shape 各 box_count×3，offsets 长 box_count+1；
//   - offsets[0]==0、非递减，且 offsets[b+1]−offsets[b] == prod(shape_b)（前缀和与 shape 一致）；
//   - shape 每项有限、精确正整数（f64 整数语义，≤ INT32_MAX）；spacing 每项有限正数；
//     origin 每项有限；
//   - offset 总数不超过 point_limit（防病态请求触发巨量驻留分配）。
namespace adm::box_detail {

struct ParsedBoxGrid {
    std::size_t box_count = 0;
    std::vector<std::size_t> offsets;     // box_count+1
    std::vector<std::size_t> shapes_flat; // box_count*3
    std::vector<double> origins_flat;     // box_count*3
    std::vector<double> spacings_flat;    // box_count*3
};

inline std::size_t checked_shape_product(std::size_t size_x, std::size_t size_y, std::size_t size_z,
                                         std::size_t limit) {
    if (size_x != 0U && size_y > std::numeric_limits<std::size_t>::max() / size_x) {
        throw std::invalid_argument("box grids: shape 乘积溢出");
    }
    const std::size_t plane = size_x * size_y;
    if (plane != 0U && size_z > std::numeric_limits<std::size_t>::max() / plane) {
        throw std::invalid_argument("box grids: shape 乘积溢出");
    }
    const std::size_t total = plane * size_z;
    if (total > limit) {
        throw std::invalid_argument("box grids: 盒格点总数 " + std::to_string(total) +
                                    " 超出上界 " + std::to_string(limit));
    }
    return total;
}

inline ParsedBoxGrid parse_box_grids(const BoxGridSpec& grids, std::size_t point_limit) {
    if (grids.offsets.empty()) {
        throw std::invalid_argument(
            "box grids: offsets 至少 1 项（box_count+1，box_count 可为 0）");
    }
    const std::size_t box_count = grids.offsets.size() - 1U;
    if (grids.origin.size() != box_count * 3U || grids.spacing.size() != box_count * 3U ||
        grids.shape.size() != box_count * 3U) {
        throw std::invalid_argument(
            "box grids: origin/spacing/shape 长度须各为 box_count·3（box_count=" +
            std::to_string(box_count) + "，实际 " + std::to_string(grids.origin.size()) + "/" +
            std::to_string(grids.spacing.size()) + "/" + std::to_string(grids.shape.size()) + "）");
    }
    ParsedBoxGrid parsed;
    parsed.box_count = box_count;
    parsed.offsets.assign(grids.offsets.begin(), grids.offsets.end());
    parsed.shapes_flat.reserve(box_count * 3U);
    parsed.origins_flat.assign(grids.origin.begin(), grids.origin.end());
    parsed.spacings_flat.assign(grids.spacing.begin(), grids.spacing.end());
    if (parsed.offsets[0] != 0U) {
        throw std::invalid_argument("box grids: offsets[0] 须为 0（前缀和）");
    }
    constexpr double kExactLimit = 9007199254740992.0; // 2^53
    for (std::size_t box = 0; box < box_count; ++box) {
        std::size_t extents[3] = {0U, 0U, 0U};
        for (std::size_t side = 0; side < 3U; ++side) {
            const double input_shape = grids.shape[box * 3U + side];
            if (!std::isfinite(input_shape) || input_shape < 1.0 ||
                input_shape > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
                input_shape >= kExactLimit) {
                throw std::invalid_argument(
                    "box grids: shape 须为精确正整数（f64 整数语义，< 2^53）");
            }
            const double rounded = std::floor(input_shape);
            if (rounded != input_shape) {
                throw std::invalid_argument("box grids: shape 须为精确整数（禁静默改尺寸）");
            }
            extents[side] = static_cast<std::size_t>(rounded);
            parsed.shapes_flat.push_back(extents[side]);
            const double spacing_value = grids.spacing[box * 3U + side];
            const double origin_value = grids.origin[box * 3U + side];
            if (!std::isfinite(spacing_value) || !(spacing_value > 0.0)) {
                throw std::invalid_argument("box grids: spacing 须为有限正数（Bohr）");
            }
            if (!std::isfinite(origin_value)) {
                throw std::invalid_argument("box grids: origin 须为有限数（Bohr）");
            }
        }
        const std::size_t points =
            checked_shape_product(extents[0], extents[1], extents[2], point_limit);
        if (parsed.offsets[box + 1U] < parsed.offsets[box] ||
            parsed.offsets[box + 1U] - parsed.offsets[box] != points) {
            throw std::invalid_argument(
                "box grids: offsets 前缀和须与 prod(shape) 一致（box " + std::to_string(box) +
                "：offset 差 " + std::to_string(parsed.offsets[box + 1U] - parsed.offsets[box]) +
                " vs 点数 " + std::to_string(points) + "）");
        }
    }
    if (parsed.offsets.back() > point_limit) {
        throw std::invalid_argument("box grids: 盒格点总数 " +
                                    std::to_string(parsed.offsets.back()) + " 超出上界 " +
                                    std::to_string(point_limit));
    }
    return parsed;
}

} // namespace adm::box_detail
