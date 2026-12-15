#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/parallel/communication_domain.h"
#include "adm/rpc/codec.h"

// ADR-0041 D3/D4/D7 + M2d 卡：**数据平面**（FETCH_FIELD 0x0301 / PUSH_FIELD 0x0302）。
//
// 本头声明三个 free function（免 T011+ 八问）：
//   · `dispatch_field_request`：两个数据 op 的 dispatch（纯通信 + 驻留视图读写，**零数值**）。
//   · `gather_rank_element_counts`：逐 rank 本地元素数 → rank 序表（allgather，纯通信）。
//   · `scatter_rank_block`：rank 序分段的整块 → 各 rank 本地段（scatterv，纯通信）。
//   · `explicit_input_operand`：热点 op 的**显式 per-rank 操作数**通用路径（P>1 解锁，见下）。
//
// ── 分段约定（M1 §B2 冻结的 ragged ArrayBlock）────────────────────────────────
//   `FETCH_FIELD(field_id u16, ik i32)` 的回复是**一个 ragged 字段**：nrank 项，第 r 项 = rank r 的
//   本地驻留段（`shape = {本地元素数}`，dtype 由场表定）。**rank 序**，**不做归并**（规范全序
//   布局桥归 M3 client）；`P=1` 时恰一项 = 本地全量。
//   `PUSH_FIELD(field_id u16, ik i32, ragged segments)` 的请求是同一形态：第 r 项 = rank r 的本地
//   段。rank0 收全量后**只 bcast 头部**（field_id / ik / 逐 rank 分段元素数），分段体经
//   **scatterv** 下发到各 rank，各 rank 只写自己的驻留视图。
//   〔诚实注：帧体在 M2b 的 service loop 里已被整帧 bcast 到全 rank（协议冻结，本卡不得改）；
//   本文件自身**不再** bcast 全 payload——这正是卡面「禁 bcast 全 payload 使 scatterv 冗余」的
//   落实点，而那份冗余的根因在 loop 层，属 M2b 冻结面。〕
//
// ── 索引槽 `ik`（wire 上只有 field_id + ik 两个字段）─────────────────────────────
//   per-k 场（evals/kinetic/g_shifted/kb_p/wfc/wfc_back/hpsi_apply/hpsi_rotated）：`ik` = k 序号，
//   须 `0 ≤ ik < nk`。
//   **物种索引场**（beta_radial/projector_coupling/grid_radius/grid_weights/vloc_form_factor/
//   core_form_factor/pwproj_radial/pwproj_grid_radius/pwproj_grid_weights/kb_c_block）：这些场按
//   物种（kappa）分块，而 wire 上没有独立索引槽 ⇒ 复用 `ik` 作物种序号，须
//   `0 ≤ ik < nspecies`（卡面「field_id 全覆盖」所需的最小选择，不新增 wire 字段）。
//   其余（非 per-k / 非 per-species）场要求 `ik == -1`（M1 §B 冻结的「-1 = 非 per-k」）。
//   索引越界/取值不符 → **可恢复** `HOT_STATUS_BAD_REQUEST`（0x0101）。
//
// ── 场表（dtype 与驻留访问器）──────────────────────────────────────────────────
//   f64：evals(nband) / kinetic(ng_w) / g_shifted(3·ng_w) / kb_c(kb_rank²，块存储的全矩阵
//        观测/适配器口径，25f-4) / rho_grid(slab) /
//        vxc_grid(slab) / positions(3·natom) / charges(natom) / beta_radial(nproj·nmesh) /
//        projector_coupling(nproj²) / grid_radius(nmesh) / grid_weights(nmesh) /
//        pwproj_radial(nchan_κ·nmesh_κ) / pwproj_grid_radius(nmesh_κ) /
//        pwproj_grid_weights(nmesh_κ) / kb_c_block(rank_κ²，25e-1a 逐物种 Dij 块)
//   c128：kb_p(ng_w·kb_rank) / rho_complex(slab) / rho_g(ng_density) / vh_g / vloc_g /
//        vxc_complex(slab) / vxc_g / potential_grid_field(slab) / wfc(nband·ng_w) /
//        wfc_back / hpsi_apply / hpsi_rotated / vloc_form_factor(ng_density) /
//        core_form_factor(ng_density)
//   元素数**一律取驻留 span 的真实长度**（不在 server 侧重算形状，防表与缓冲漂移）；`slab =
//   nplane_local·nx·ny`、`ng_density = ng_local_density`、`ng_w = map_wave(ik).ngmax` 均为**逐
//   rank** 量（P>1 各 rank 不同，这正是分段回复要按 rank 给的原因）。
//
// ── 状态码（沿用 M2c 冻结带，核状态枚举 0..6 与本文件无关）────────────────────────
//   `0x0100 HOT_STATUS_NOT_READY`：该场的 `prepare_*` 未做（驻留缓冲不存在）。
//   `0x0101 HOT_STATUS_BAD_REQUEST`：索引越界/取值不符、`PUSH_FIELD` 分段长度与本 rank 期望
//     不符。两类都**可恢复**：context 完好、连接继续可用。
//   **结构不符**（未知 field_id、分段项数 ≠ nrank、逐项 dtype/字节数与场表不符）→
//     `RpcProtocolError`（fail-fast → ERROR + ABORT，与 M2b/M2c 同口径）：这些判定只依赖
//     `field_id`/`ik` 与 payload 字节，逐 rank **完全相同** ⇒ 全 rank 决策一致，无半集合死锁。
//   同理，`0x0101` 的分段长度判定也必须逐 rank 一致：故它建立在 `gather_rank_element_counts`
//   （allgather 全 rank 期望）之上，而不是各 rank 只看自己那一项。
//
// ── P>1 显式 per-rank 操作数（M2c 顺延项，本卡解锁；ADR-0041 D3「显式 ndarray ⇒
//    scatter/gather 通用路径」）────────────────────────────────────────────────────
//   热点 op 的 `*_operand` 在 `comm.size() == 1` 时沿用 M2c 冻结语义（显式块的 shape 须逐项
//   等于本地形状；显式**输出**写进临时缓冲后即弃，读回走 FETCH_FIELD）。
//   `comm.size() > 1` 时显式块是**rank 序分段的整块**：`shape = {Σ_r 逐 rank 元素数}`（1-D），
//   第 r 段 = rank r 的本地操作数（C 序），由 `scatterv` 下发；逐 rank 本地形状可以不同
//   （`ng_w(ik)` / `slab` / `ng_density` 都是逐 rank 量）。元素总数与 allgather 期望不符 →
//   可恢复 `0x0101`（决策逐 rank 一致）。显式**输出**操作数在 P>1 时写**驻留默认缓冲**（与其
//   同形 None 路径一致）：void 回复无法承载跨界数据，写临时缓冲只会让结果静默丢失。
namespace adm {

//: 处理 FETCH_FIELD 0x0301 / PUSH_FIELD 0x0302；其它 op 由调用方前置分流。
void dispatch_field_request(CpuCalculationContext& context, std::uint32_t request_op,
                            std::span<const FieldValue> fields, std::uint32_t& reply_op,
                            std::vector<std::uint8_t>& reply_payload);

//: 逐 rank 本地元素数 → rank 序表（`allgather`；P=1 时即 `{local_count}`）。纯通信，零数值。
std::vector<std::int64_t> gather_rank_element_counts(const CommunicationDomain& comm,
                                                     std::int64_t local_count);

//: dtype_code → 每元素字节数（f64=8 / c128=16）；其它 dtype 抛 `RpcProtocolError`
//: （数据平面只承载驻留场的两种 dtype，其余属结构不符）。
std::size_t element_bytes_of(std::uint8_t dtype_code);

//: rank 序分段的整块（`block` 只在 rank0 有效）按 `counts`（元素数）散播，返回本 rank 的段字节
//: （长度 = `local_count · element_bytes_of(dtype_code)`）。`counts.size()` 必须等于 `comm.size()`
//: 且 `counts[rank] == local_count`（调用方已校验；此处违例即内部不变式破坏 → 抛
//: `RpcProtocolError`）。纯通信，零数值。
std::vector<std::uint8_t> scatter_rank_block(const CommunicationDomain& comm,
                                             std::uint8_t dtype_code,
                                             std::span<const std::uint8_t> block,
                                             std::span<const std::int64_t> counts,
                                             std::int64_t local_count);

//: 显式**输入**操作数的通用路径（ADR-0041 D3）。返回本地段的**元素字节**（`local_elements ·
//: element_bytes_of(dtype_code)`）；`std::nullopt` = 可恢复拒绝（`reason` 已填说明，调用方回
//: `HOT_STATUS_BAD_REQUEST`）。
//:   · `comm.size() == 1`：`block.shape` 须逐项等于 `local_shape`（M2c 冻结的严格镜像）。
//:   · `comm.size() > 1`：`block` 须为 1-D 且元素数 = Σ_r 逐 rank 期望（= `local_elements` 的
//:     allgather 之和），按其分段 scatterv 到各 rank。
//: `dtype_code` 不符属**结构不符**（协议错误，fail-fast）。
std::optional<std::vector<std::uint8_t>>
explicit_input_operand(const CpuCalculationContext& context, const ArrayBlock& block,
                       std::uint8_t dtype_code, std::span<const std::uint64_t> local_shape,
                       std::size_t local_elements, std::string_view what, std::string& reason);

} // namespace adm
