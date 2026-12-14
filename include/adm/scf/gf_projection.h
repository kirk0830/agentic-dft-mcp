#pragma once

#include <complex>
#include <cstddef>
#include <span>

// ADR-0052 D1-D5：通用 ⟨G|f⟩ 原子中心函数平面波投影核的**组装层**（free function）。
// 对应 Python oracle `adm.scf.gf_projection.calc_gf_projection`（wave-14/25a，逐列同序）。
//
// 公式（ADR-0052 D2 唯一权威，沿仓库 e^{−iG·r} FFT 约定）：
//
//   projection[G,(l,ζ,m,a)] = 4π·(−i)^l · y_lm(Ĝ+k) · F_{lζ}(|G+k|) · e^{−i(G+k)·τ_a}
//   F_{lζ}(q) = calc_radial_bessel_transform(radial·r·rab, r, l, q)
//
// `radial_table` 是 UPF 的 **r·f(r)** 文件原样（r× 约定不换算）；被积函数含**两个 r**
// （表自带一个 + 测度再带一个），与 kb.h 的 β̃ 同契约。
//
// 机制 G 消费声明（AGENTS.md 取代闭合规则）：本核**只做组装**，两个数值积木均消费既有实现：
//   - 角向：`calc_gf_spherical_harmonic`（gf_spherical_harmonic.h，25b-1，D2 convention）；
//   - 径向：`calc_radial_bessel_transform`（bessel.h，ADR-0022 离散求和契约，j_l 通用 l）。
// **不重实现**球谐/SBT/径向变换，也不存在 per-caller 专用版本。
//
// 列序（钉死，与 Python oracle 逐列一致）：通道按 (l, ζ) 升序 → m = −l..+l 升序 → atom 升序；
//   column_count = Σ_channels (2l+1)·atom_count（见 `gf_column_count`）。
//   **输入通道须已按 (l, ζ) 升序排好**：核内排序需要堆分配，违反 ADR-0019 零分配；
//   乱序输入显式拒绝（std::invalid_argument），禁静默重排（静默重排会让调用方的列映射错位）。
//
// G+k = 0（取向无定义）：safe-norm 保护，l ≥ 1 列精确为 0、l = 0 正常（kb.h:104-106 先例）。
// 每通道 F 只算一次（全 m/全原子共享）；**禁物化 (ng, grid_size) 稠密 j_l 表**
// （径向变换逐 q O(1) 求和；组装也不物化中间表）。
//
// 内存/并行（ADR-0019/0033）：caller-prealloc 输出 + scratch、**核内零堆分配、无 comm 参数**
//   （per-k 局部量，任意 P 下各 rank 独立算自己的 G+k 球）。
//
// 参数（全部行主序；长度/取值不变量违反即抛 std::invalid_argument）：
//   radial_table      (channel_count, grid_size) 每通道 **r·f(r)**（文件原样，不换算）
//   angular_momenta   (channel_count,) 每通道 l（≥ 0），须升序
//   radial_indices    (channel_count,) 每通道 ζ（同 l 内径向函数编号，≥ 0；Python 的 zeta_index），
//                     同 l 内须升序
//   atom_positions    (atom_count, 3) 离子坐标（Bohr），所有原子共享本通道族
//   g_shifted         (ng, 3) 球内 **G+k**（Bohr⁻¹）——投影自变量，**不是 G**
//   grid_radius       (grid_size,) UPF 径向网格 r（Bohr）
//   grid_weights      (grid_size,) 对应积分权重 rab（Bohr，**不插值**）
//   g_norm            scratch (ng,)         |G+k|（Bohr⁻¹）
//   unit_vectors      scratch (3·ng,)       (G+k)/safe_norm（零向量留原点，角向核按 l 置零）
//   integrand         scratch (grid_size,)  radial_table[c]·grid_radius·grid_weights
//   radial_fourier    scratch (ng,)         当前通道 F_{lζ}(|G+k|)（每通道只算一次）
//   harmonic          scratch (ng,)         当前 (l,m) 的 y_lm(Ĝ+k)
//   projection        输出 (ng, column_count) complex128
//
// 空输入退化：ng == 0 / channel_count == 0 / atom_count == 0 都不崩、不越界（输出长度随之为 0）。

namespace adm {

void calc_gf_projection(std::span<const double> radial_table, std::span<const int> angular_momenta,
                        std::span<const int> radial_indices, std::span<const double> atom_positions,
                        std::span<const double> g_shifted, std::span<const double> grid_radius,
                        std::span<const double> grid_weights, std::span<double> g_norm,
                        std::span<double> unit_vectors, std::span<double> integrand,
                        std::span<double> radial_fourier, std::span<double> harmonic,
                        std::span<std::complex<double>> projection);

// 投影矩阵的列数（**纯计数**，无分配、无热路径开销）：column_count = atom_count·Σ(2l+1)。
//
// 绑定层/测试侧用它预分配 `projection`，避免先算一遍再数（与 kb_column_rank 同一先例）。
// `angular_momenta` 中出现负 l 时抛 std::invalid_argument（禁静默当成 0 列）。
std::size_t gf_column_count(std::span<const int> angular_momenta, std::size_t atom_count);

} // namespace adm
