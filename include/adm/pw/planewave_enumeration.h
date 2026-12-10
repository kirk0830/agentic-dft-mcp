#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace adm {

// 完整网格 signed Miller 写入 triples[3*flat+axis]，频率序同 numpy rint(fftfreq(n)*n)。
bool calc_grid_miller_triples(std::span<const std::size_t> ngrid,
                              std::span<std::int32_t> triples) noexcept;

// 逐 k 球：0.5·|G+k|² <= cutoff(Hartree)·(1+1e-12)，紧凑块；空球/触边即 false 不发布。
bool calc_k_sphere_indices(std::span<const double> reciprocal, std::span<const std::size_t> ngrid,
                           double cutoff, std::span<const double> k_cart,
                           std::span<std::int32_t> g_index_glb, std::span<std::int32_t> g_miller,
                           std::span<std::size_t> ng_per_k, std::size_t& ngmax) noexcept;

// 并集棒表：stick_columns 按全局棒号 ix*ngrid_y+iy 升序去重，stick_len 为跨 k 去重 iz 数。
bool calc_stick_union_table(std::span<const std::int32_t> g_index_glb,
                            std::span<const std::size_t> ng_per_k,
                            std::span<const std::size_t> ngrid,
                            std::span<std::int32_t> stick_columns, std::span<std::size_t> stick_len,
                            std::size_t& ns_union) noexcept;

} // namespace adm
