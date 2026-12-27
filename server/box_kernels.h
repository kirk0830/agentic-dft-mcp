#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

// wave-22/B6a-1b（ADR-0064 D6.5 B6；ADR-0063 D1/D2）：小盒策略 act 的 server 侧**协议骨架**。
//
// 本头声明一个 free function（免 T011+ 八问）：`dispatch_box_request` 处理四个小盒策略 act op
// （op 常量 0x0214–0x0217 沿用 wave-21/W5 冻结码，**不动**）：
//   VLOC_SR      = `[ik u32, coefficients complex128 数组]`
//   VLOC_LR      = `[ik u32]`（不消费 batch）
//   KB_UNIFORM   = `[ik u32, coefficients complex128 数组, species_index i32 数组]`
//   KB_SPHERICAL = 同 KB_UNIFORM
// 请求/回复 schema 由 `src/rpc/codec.cpp` 与 `python/adm/rpc/ops.py` 冻结（本卡**不改 codec
// schema、不 bump RPC_VERSION**）：回复 = 一个大数组（`BOX_ACT_REPLY`）；`status != 0` 时按既有
// 回复信封回 `[status][message]`（不带结果字段）。
//
// ── 实现分期 ───────────────────────────────────────────────────────────────────────────
// wave-22/B6a-1b 建**入口 + 请求校验 + 状态码 + 回复装配骨架**；数值段分期实装：
//   B6a-2 → KB_UNIFORM / KB_SPHERICAL；B6a-3 → 加密网格 FFT 槽（s≥2，kb 与 vloc 共用）；
//   B6b-1 → VLOC_SR（C3 返回耦合：ψ 上盒 → ×v_sr 盒表 → owned 盒累加 → 全局网格 allreduce
//   → 既有分布式 fft_grid_to_g → 球内行回复）与 VLOC_LR（驻留 vloc_lr_g → C-order 全网格
//   回复；零 FFT、零 ψ 依赖）。B6b-2 → s=1 粗网格下 kb/vloc_sr 的 operand ψ 与驻留 wfc(ik)
//   逐位相同时消费驻留 psinkr 惰性块（`ensure_psinkr`，同核同输入 ⇒ 与自行 iFFT 逐位同；同带
//   两 act 只做一次 iFFT），不相同时显式回退既有自行 iFFT 路径（另计 `box_fft_count`）；
//   s≥2 加密网格不适用（psinkr 是粗网格 slab）。全部几何/计划/物种/缓存表**只读驻留
//   context**（ADR-0063 D2：零几何 fetch、零客户端二次下推），并通过 RPC 计量见证零
//   `FETCH_FIELD`/零几何 `PUSH_FIELD`。
//
// ── 状态码（沿用 `dispatch_hot.h` 的 M2c 冻结带：与内核枚举值域 0..6 不相交）──────────────
//   `0`                            成功（骨架期不产生）
//   `HOT_STATUS_NOT_READY = 0x0100` 驻留就绪态/次序不符（缺 SETUP/PREPARE_*、ik 越界）
//   `HOT_STATUS_BAD_REQUEST = 0x0101` 参数域/形状/尺寸/多带 batch/species_index/KB 列解码不符
//   `BOX_STATUS_NOT_IMPLEMENTED = 0x0102` 校验通过但数值核未实装（骨架期显式 reject；可恢复）
// 结构不符（字段数/字段种类/数组 dtype/负 u32/字节数）→ `RpcProtocolError`（fail-fast），
// 与 `dispatch_hot.cpp` / `dispatch_control.cpp` 同口径；判定只依赖逐字节相同的请求帧，全 rank
// 必然一致。
//
// ── 请求校验（分支闭合表见任务卡自测记录）────────────────────────────────────────────────
//   · **单带 batch**（B5b 按带组合口径）：VLOC_SR / KB_* 的 coefficients 必须是单带
//     （P=1：`(1, ng_w(ik))` 二维；P>1：rank 序分段 1-D 整块，总元素数 = `Σ_r ng_w(ik)`）；
//     多带显式拒绝（`BAD_REQUEST`），尺寸不符同样显式拒绝（尺寸判定经 allgather 全 rank 一致）。
//   · **未就绪**：公共守卫 SETUP + PREPARE_BOXES + PREPARE_BOX_RANK（`plan_guard`）；逐 op 追加
//     消费面就绪位（VLOC_SR → BOX_CACHE；VLOC_LR → BOX_CACHE + POTENTIAL + VLOC_LR；
//     KB_* → FORCES + KB + PWPROJ + KB_PWPROJ + BOX_CACHE；KB_SPHERICAL 另加 BOX_SPHERICAL）。
//     ik 越界归 `NOT_READY`（沿 HPSI/KB_FROM_PWPROJ 先例）。
//   · **集体守卫**（`plan_guard`）：驻留盒→rank 计划（B6a-1a 槽）的 nrank 必须等于当前
//     communicator size、ranges/route 与 boxes 数一致，并用只读消费入口 `owned_box_range` /
//     `box_owner_rank` 直接枚举本 rank owned 盒（**禁第二套计划推导/几何解码**）。
//   · **species_index 解码**（KB_*）：int32 一维、长度 = natom（单物种允许 0 退化）、标签值域
//     `[0, nspecies)`；并与 resident KB 列布局的逐物种原子数交叉核对。
//   · **KB 列解码**（KB_*）：从驻留 `kb_from_pwproj_columns` + `species_column_offsets` +
//     `pwproj_angular_momenta` 解出每 KB 列的 `(species, atom, l, m, ζ)`（C++ 不建第二套列序
//     walk，只解码调用方给的表），校验源列在对应物种块内、原子物种与 `species_index` 相符、
//     每原子列数 = Σ(2l+1)。
//
// ── 回复装配骨架 ─────────────────────────────────────────────────────────────────────────
// `answer_status` 走 `encode_reply`：status != 0 → `[status][message]`，与 codec 的
// `REQUEST_SCHEMA`/`REPLY_SCHEMA` 一致。后续 B6a-2/B6b 在 `dispatch_*` 的数值段返回结果时只需
// 替换末段 `answer_not_implemented` 为 `answer_result(OP_*, {complex128 array}, ...)`。
//
// 本函数在所有 rank 上执行同一份校验与判定（帧体逐 rank 同字节）；集合调用（allgather 尺寸
// 守卫）只在所有 rank 走同一分支处发生，无 rank 分叉（SPMD 铁律，见 `service_loop.cpp`）。
namespace adm {

//: 骨架期显式"数值核未实装"（可恢复语义拒绝；0x0100 起与内核状态枚举值域不相交）。
inline constexpr std::uint32_t BOX_STATUS_NOT_IMPLEMENTED = 0x0102u;

//: wave-39/W6-3b（ADR-0085 A3.3 G-A）：各 rank 局部 G 行结果 → 全局规范行序（`g_index_glb`
//: 升序 = 串行枚举序 = client batch 列序）的完整波函数回复（唯一实现；`box_kernels` 与
//: `point_stencil_rpc` 共用，禁第二份归并）。
std::vector<std::complex<double>> assemble_wave_reply(CpuCalculationContext& context,
                                                      std::size_t ik,
                                                      const std::vector<std::complex<double>>& local_result);

//: 处理四个小盒策略 act op（0x0214–0x0217）；`reply_op` = `reply_op(request_op)`。
void dispatch_box_request(CpuCalculationContext& context, std::uint32_t request_op,
                          std::span<const FieldValue> fields, std::uint32_t& reply_op,
                          std::vector<std::uint8_t>& reply_payload);

} // namespace adm
