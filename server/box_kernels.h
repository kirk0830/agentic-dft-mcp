#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

// wave-21/W5（ADR-0063 D1/D2，E4 停报闭合）：小盒策略 act 的 server 侧 RPC 核
// （`OP_BOX_VLOC_SR` 0x0214 / `OP_BOX_VLOC_LR` 0x0215 / `OP_BOX_KB_UNIFORM` 0x0216 /
// `OP_BOX_KB_SPHERICAL` 0x0217；op 段语义 = 不经 FETCH/PUSH 场数据平面、直读驻留 context）。
//
// ── 目标与合同（ADR-0063 D1/D2）──────────────────────────────────────────────────
// 四个内置小盒策略叶子（`vloc_sr` / `vloc_lr` / kb `box_uniform` / kb `box_spherical`）的 MPI 轨
// act 在本 server 进程内执行：盒划分 MPI 并行（W1 模式：盒按 rank 连续均衡分派、逐盒计算、
// 结果归约；逐位可复现）+ 一切几何/波函数投影/局域势/球格点/kb 组/pwproj 径向表/通信计划
// 消费驻留 context（act 期零几何 fetch）。**响应 = 叶子结果**（complex128 数组；结果数据非
// 几何，合法小搬运）：
//   · `vloc_sr` / kb 两策略 → `(nband, ng_w(ik))`（全局规范 G 行序 = 串行 `g_shifted` 行序）；
//   · `vloc_lr` → `(npt,)`（C-order 全网格 G 系数 `V_lr(G)`）。
//
// ── 请求（wire 纯追加；不 bump RPC_VERSION）────────────────────────────────────────
//   VLOC_SR      `[ik u32, coefficients complex128 数组]`
//   VLOC_LR      `[ik u32]`（只算势场，不消费 batch 系数）
//   KB_UNIFORM   `[ik u32, coefficients complex128 数组, species_index i32 数组]`
//   KB_SPHERICAL `[ik u32, coefficients complex128 数组, species_index i32 数组]`
// `coefficients` 沿用热点显式输入操作数的既有编码（client `_wave_operand`：P=1 为
// `(nband, ng_local)` 二维数组，P>1 为 rank 序分段的 1-D 整块，服务端 `explicit_input_operand`
// 的 `scatterv` 通用路径）；`species_index` 为 O(natom) int32（`allocate_forces` 的物种聚簇序，
// 沿 forces 请求先例的元数据规模小搬运；禁新驻留槽）。
//
// ── 消费的驻留数据（全部 server 内直读，零几何跨界）──────────────────────────────
//   · E3 盒几何四表（`box_offsets` / `grid_indices` / `quadrature_weights` / `mask`）；
//   · W5 盒通信计划两表（`FIELD_BOX_PLAN_OWNER` / `FIELD_BOX_PLAN_OFFSET` 驻留槽；
//     计划本体由既有 Python `build_box_communication_plan` 单一实现构建，本层只校验/消费）；
//   · E4 球格点两表（`box_spherical_points` / `box_spherical_weights`）；
//   · KB 组（`kb_p(ik)` / 逐物种耦合块 `kb_c_block(kappa)` / `species_column_offsets`）与
//     pwproj 径向表（`pwproj_radial` / `pwproj_grid_radius` / `pwproj_angular_momenta`）；
//   · 势组 `vloc_g()`、几何/波矢 `g_shifted(ik)`、positions、lattice、density/wave 划分与 FFT 计划。
// **禁第二套盒几何/样条/求积/FFT/路由**：复用 W1 `integrate_boxes`、W4 `spectral_sum`、既有
// `fft_g_to_grid`/`fft_grid_to_g`、既有 `exchange_slab_to_box`/`exchange_box_to_slab`、
// `context_g_to_grid`/`context_grid_to_g`、`adm::math::CubicSpline1D`（NOT_A_KNOT）、
// `calc_spherical_harmonic`、`hpsi_kb`（`becp_input` 注入缝；裁决 4 批准直调核）。
//
// ── 数值口径（取代前后对照；详见卡验收记录）───────────────────────────────────────
// 与客户端参考组合（threads 轨 Python 路径）同式：共轭第一参数（投影子实 → 同值）、`1/Ω` 只在
// `hpsi_kb` 的 `P·x/Ω` 乘一次、球格点 ψ 用 W4 核（`exp(+iG·r)`，无 `1/√Ω`）、盒格点 ψ 走既有
// 分布式 FFT 往返。跨 rank 求和（`hpsi_kb` 的 becp 注入列 = 逆空间 `P†ψ`）沿既有 ADR-0041
// 非逐位口径（P>1 ~1e-12）；盒求积归约（`integrate_boxes` 单 owner 盒 + 逐盒固定求和序）与
// 盒贡献归约（`allreduce` 只加零）逐位与 rank 数无关。
//
// ── 状态码（沿用 `server/dispatch_hot.h` 的 0x0100 起可恢复拒绝带）────────────────
//   NOT_READY  缺 SETUP / `PREPARE_*` 组（kb/forces/pwproj/potential/boxes/spherical/box plan）；
//   BAD_REQUEST 阶段 A 边界（非 Γ 点 / 非正交胞）、请求形状/元素数/物种索引不符、球格点表
//               不可整除、盒计划内容不自洽等参数/语义拒绝。
//   结构不符（字段数 / 字段种类 / 数组 dtype）→ `RpcProtocolError`（fail-fast，同 dispatch_hot）。
//   集体判定逐 rank 一致：一切拒绝条件只依赖帧字节 + 各 rank 同值的驻留态/划分表（局部的
//   per-rank 量走 allgather 的集体守卫，与 `explicit_input_operand` 同口径）。只有 rank0 编码
//   回复（其余 rank 的 reply_op/payload 被 service loop 忽略）。
namespace adm {

// 处理 0x0214..0x0217 四个小盒策略 act 原语；其它 op 由调用方前置分流。
void dispatch_box_request(CpuCalculationContext& context, std::uint32_t request_op,
                          std::span<const FieldValue> fields, std::uint32_t& reply_op,
                          std::vector<std::uint8_t>& reply_payload);

} // namespace adm
