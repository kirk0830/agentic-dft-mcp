#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace adm {

// 周期 Hartree 多极 Ewald 短程点值核（ADR-0089 增补 B1 §6；无状态、无全局驻留槽）。
//
// 计算
//     V_SR(x_i) = background_constant + Σ_j Σ_{channel} P_{table(j), channel}(|x_i − c_j|) · y_ch((x_i − c_j)/|x_i − c_j|)
// 其中
//   - 只累加距离 d_j = |x_i − c_j| 严格 < cutoff_radius 的中心项（掩码；外部项由尾部阈值保证可忽略）；
//   - 每个中心 j 经 center_table_idx[j] 选一张表（多极 = 原子归属，n_table = natom；
//     自由原子基线 = 全 0 配 n_table = 1——同一核服务两类短程，机制 G 单实现）；
//   - 通道顺序与 adm::calc_spherical_harmonic 一致：l = 0..l_max 外层、m = −l..l 内层，channel 递增；
//   - P 为三次样条多项式，按降幂 Horner 求值：((c0·offset + c1)·offset + c2)·offset + c3，offset = d − r_v[segment]；
//     coeffs 布局 (n_table, channel_count, n_rv−1, 4)（即 scipy CubicSpline.channel_index 的转置，最后一维为幂次降序）；
//   - background_constant 只在最终结果上加一次（Ewald G=0 背景常数；禁加进径向表，否则按中心数重复累加）。
//
// 单位：points / centers / r_v 为 Bohr，coeffs 为 Ha，background_constant 为 Ha，结果 result 为 Ha。
// r_v 必须严格递增；points 形状 (point_count, 3) 行主序、centers 形状 (center_count, 3) 行主序（连续 span）。
// chunk_size ≥ 1：点分块大小（块内临时缓冲有界，峰值 O(min(chunk_size, pair_block)·channel_count)）。
// 非法输入抛 std::invalid_argument（绑定层转 ValueError）；不读写全局状态；零向量处的球谐
// 由 adm::calc_spherical_harmonic 的零向量口径承担（l ≥ 1 为 0、l = 0 为各向同性常数）。
void calc_hartree_multipole_sr(std::span<const double> points, std::span<const double> centers,
                               std::span<const std::int64_t> center_table_idx,
                               std::span<const double> r_v, std::span<const double> coeffs,
                               int l_max, double cutoff_radius, double background_constant, std::size_t chunk_size,
                               std::span<double> result);

} // namespace adm
