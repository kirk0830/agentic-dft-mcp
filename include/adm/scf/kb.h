#pragma once

#include <cstddef>
#include <span>

// ADR-0013 分层的 scf 层：Kleinman-Bylander（KB）投影子列序约定与列秩计数。
//
// 25d-3a（ADR-0052 D6 取代闭合）：旧 C++ 分解核与旧 l≤1 实球谐已删除。KB 序投影子 P 的生产路径
// 改为驻留侧 `calc_pwproj`（pwproj.h）+ 列序置换（`context_kb_from_pwproj`，25d-1）；耦合按
// 25f-4（ADR-0055 D2）为 ntyp 个 per-species `D_κ` 块（threads 从 UPF dij + mapping 列序直推，
// 全矩阵不物化；`kb_c()` 仅观测重建）。本头只保留**列序计数**（`kb_column_rank`）这一纯尺寸
// 契约，租给 forces / stress / 绑定层与列序置换共用，防公式漂移。
//
// KB 列序 **（l, m, atom, projector）**：l 取 angular_momenta 的升序去重值；每个 l 内 m 从 −l
// 升到 +l；每个 (l, m) 内先按 atom 再按 projector（projector 按全局索引升序，只取
// `angular_momenta[p] == l` 的那些）。rank = natom·Σ_{l∈唯一值} channel_projectors_l·(2l+1)
// （见 `kb_column_rank`；Si 的 number_of_proj = 2（s + p）→ 每原子 4 列，2 原子 rank = 8；
// 真实 H 的 l = [0, 0, 1] → 每原子 5 列）。
//
// **多物种生产口径（无独立重载，ADR-0033 决策3/5）**：把**逐原子所属物种的投影子通道 l 表
// 平铺**成一个一维 `angular_momenta`（按原子升序），`natom` 传 **1**；于是
//   rank = Σ_a Σ_l channel_projectors_l(a)·(2l+1) = Σ_κ natom_κ·Σ_l(2l+1)_κ。
// 单物种 `natom > 1` 的 `natom·Σ_l …` 是该口径 nspecies==1 的退化（逐位同秩）。多物种 KB
// 列序为物种 κ 块升序、块内 l → m → 该物种原子 → 投影子；列序置换单一权威在 Python
// `AtomicRadialFlattenedMapping.pwproj_column_indices()`（`_atomic_radial_mapping.py:34`，
// 驻留侧消费见 cpu_calculation_context.h 的 `prepare_kb_from_pwproj`）。

namespace adm {

// KB 列序秩（**纯计数**，无分配、无热路径开销）：P 的列数与 C 的阶，
//
//     rank = natom·Σ_{l∈唯一值} channel_projectors_l·(2l+1)
//
// 其中 `channel_projectors_l` 是 `angular_momenta` 里等于 l 的投影子个数（同 l 可以有多套 β，
// 真实 H 的 `l = [0, 0, 1]` 即 2 个 s + 1 个 p → 每原子 5 列）。**公式必须带这个因子**：
// 列走查按 (l, m, atom, projector) 为每个投影子各铺一列，漏乘会让 rank 小于实际列数、把 P/C
// 写出缓冲（ONCV/多投影子赝势才暴露，Si 的 l 各异时该因子恒 1）。
//
// l 扫描与列走查同序（l 升序去重），故 `natom = 0` / 空 `angular_momenta` 退化为 0。
// 多物种生产口径：调用方把逐原子所属物种的通道 l 表平铺、`natom` 传 1，秩即
// Σ_a Σ_l channel_projectors_l(a)·(2l+1) = Σ_κ natom_κ·Σ_l(2l+1)_κ；单物种 `natom > 1`
// 是 nspecies==1 退化（逐位同秩）。
//
// 参数：
//   angular_momenta   (nproj,) 每个投影子的 l（**不是**去重后的 l 列表）
//   natom             原子数
// 返回：
//   列序 (l, m, atom, projector) 的总列数（P 的列数、C 的阶）。
std::size_t kb_column_rank(std::span<const int> angular_momenta, std::size_t natom);

} // namespace adm
