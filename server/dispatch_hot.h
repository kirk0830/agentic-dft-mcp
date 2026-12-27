#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

// ADR-0041 D3/D4/D7（Stage M SPMD server 的**热点组 + FETCH_METADATA** dispatch，M2c）。
//
// 本头只声明一个 free function（免 T011+ 八问）：`dispatch_primitive_request` 处理
//   热点 0x0200..0x0208 九个原语（同调 `context_*` 包装，核内归约已建全，**零新增数值/fusion**）
//   数据 0x0300 FETCH_METADATA（15 字段定序，M1 §B2 冻结）
// 数据平面 0x0301 FETCH_FIELD / 0x0302 PUSH_FIELD 归 `server/field_io.h`（M2d）。生命周期/
// 控制组的语义与本文件无关。
//
// ── None 哨兵（F6，`FieldValue.present == false`）→ 驻留默认视图（零跨界）──────────
//   HPSI          psi = wfc(ik) front（nband×ng_w(ik)）；result = hpsi_apply() 前缀同形
//   RHO_FROM_WFC  wfc = wfc(ik) front 的**前 nb_occ 行**（nb_occ = occupation.size()）
//   GRID_TO_G     field_grid = rho_complex()（density slab）；field_g = rho_g()（ng_density）
//   G_TO_GRID     field_g = rho_g()；field_grid = rho_complex()
//   显式 ext 数组 → 借用/临时缓冲通用路径：**输入**复制进临时缓冲后交给核；**输出**写进临时
//   缓冲后即弃（reply 是 void，数据跨界读取归 M2d FETCH_FIELD）。故显式输出操作数不改变任何
//   可观测状态，只为保持与 threads 轨同签名（T4 面）而接受。
//   显式数组的**形状**由驻留态推导（nband/ng_w(ik)/slab/ng_density），不符按语义失败。
//
// ── P>1 的显式 per-rank 操作数：输入经 scatter 通用路径，输出确定性拒绝（M2d 解锁）────
//   `ng_w(ik)` / `slab` / `ng_local_density` 都是**逐 rank** 的量，而单个 client 只能发一份数组。
//   若各 rank 各按本地形状判定，rank0 与 worker 会给出不同结论（worker 的 status 不上 wire），
//   驻留态半边更新 = 静默错。M2d 起按操作数**方向**分流：
//     · **输入**操作数（HPSI psi / RHO_FROM_WFC wfc / GRID_TO_G grid / G_TO_GRID g）→ 通用路径：
//       client 把各 rank 段按 rank 序首尾拼接成 **1-D 整块**，服务端 `allgather` 各 rank 期望
//       元素数 → 校验总数 → `scatterv` 分发到本 rank 临时缓冲（`server/field_io.h` 的
//       `explicit_input_operand`）。判定只依赖共同字节与 allgather 结果 ⇒ 各 rank 必然一致。
//       这套 1-D rank 序分段整块正是 FETCH_FIELD 的回复形状 ⇒ 可往返组合。
//     · **输出**操作数（HPSI result / GRID_TO_G g / G_TO_GRID grid）→ 仍回
//       `HOT_STATUS_BAD_REQUEST`：这些 op 的 reply 是 void，P>1 没有把逐 rank 数据送回 client
//       的通道。消息里导流 None 哨兵（驻留默认视图）+ 随后 FETCH_FIELD 取回。
//   FORCES 的操作数全是全局量（nspecies/natom/nk/nband），不受此限。
//   P=1（含 `mpirun -n 1`）两路径全可用，且**显式数组的镜像语义逐字不变**（M2c 冻结）。
//   None 哨兵路径在 P=1 / P>1 都不变（驻留默认视图，天然 rank 无关）。
//
// ── 状态码分带（禁止与核状态枚举混淆）───────────────────────────────────────────
//   回复信封 `[status][…]`（M1 codec 冻结：status != 0 ⇒ `[status][message]`，无结果字段）。
//   热点 op 的 status ∈
//     · `0`                           成功（结果字段按 M1 §B/T4 tuple 形状给出）
//     · **核状态枚举值**（`DavidsonStatus` / `RayleighRitzStatus` / `ForcesStatus`）原样透传，
//       值域 0..7（`BAD_SHAPE`/`BAD_PARAM`/…/`NOT_CONVERGED`=7；语义见 `include/adm/scf/*.h`）；
//       核结果态（含 NOT_CONVERGED）可携带结果字段（`[status, 字段…]`），错误/拒绝仍为
//       `[status, message]`
//     · **server 语义拒绝带 0x0100 起**（与核枚举值域不相交，client 据此区分"请求被拒"与
//       "核返回失败"）：
//         HOT_STATUS_NOT_READY   = 0x0100  驻留就绪态/次序不符（缺 prepare_*、ik 越界）
//         HOT_STATUS_BAD_REQUEST = 0x0101  参数域/形状/别名不符（nband 与 prepare 不一致、
//                                          tolerance ≤ 0、操作数形状与驻留态不符、输入输出别名）
//   两类都是**可恢复**语义失败：context 完好、连接继续可用（M2b 错误分级不变）。
//   **结构不符**（字段数/字段种类/数组 dtype_code）→ `RpcProtocolError`（fail-fast → ERROR +
//   ABORT， 与 M2b「数组 dtype/形状与 op 契约不符 → 协议错误」同口径的**可编码部分**：dtype
//   决定能否解字节， 故属协议层；由驻留态推导的 shape/元素数属语义层，回 status）。
//
// ── 语义校验镜像清单（逐项锚点 = `bindings/binding_kernels.cpp`，**纯 C++ 重写，禁链入**）──
//   公共：K1 `require_k_point`（eigensolve_ready + kb_ready + ik<nk）:33-40；K2 `wave_count =
//   map_wave(ik).ngmax`:42-44；K3 `slab_count = nplane_local·nx·ny`:46-48；K4 `require_disjoint`
//   （输入/输出不得别名）:50-60。
//   EIGENSOLVE  E1 nband == context.nband():72-75；E2 expansion == expansion_factor():76-80；
//               E3 tolerance > 0:81-83；E4 max_iterations ≥ 1:84-86；E5 converged[nband]:87-88。
//   HPSI        H1 nband ≥ 1:110-112；H2 psi/result 形状 (nband, ng_w):113-116；H3
//   disjoint:117-118。 RR          R1 K1:136；R2 nband == context.nband():137-141。 ACCEPT_WFC  A1
//   require_k_point:189。 RHO_FROM_WFC P1 eigensolve_ready（**不要求 kb_ready**）:199；P2 ik <
//   nk:200-203；
//               P3 occupation 一维且长度 ≥ 1:206-209；P4 nb_occ ≤ nband:210-214；
//               P5 wfc 形状 (nb_occ, ng_w):217-218。
//   POTENTIAL_GRID V1 potential_ready:230。
//   GRID_TO_G   G1 setup_done:239-241（+ 默认路径需 rho_ready）；G2 field_grid 元素数 ==
//   slab:244-245；
//               G3 field_g 元素数 == ng_density:246-247；G4 disjoint:248-249。
//   G_TO_GRID   G5 setup_done:259-261（+ 默认路径需 rho_ready）；G6 field_g == ng_density:265-266；
//               G7 field_grid == slab:267-268；G8 disjoint:269-270。
//   FORCES      F1 setup_done + eigensolve_ready + kb_ready + forces_ready:283-288；
//               F2 angular 物种数 == nspecies:293-299；F3 presence 长度 == nspecies:300-301；
//               F4 species_index 一维、长度 0（单物种）或 natom:302-311；
//               F5 occupations_by_k 外长 == nk、逐 k 占据带数 ≤ nband:316-327；
//               F6 kweights 长度 == nk:328-329；F7 force_result == 3·natom:330-331。
//   FETCH_METADATA 无校验（只读访问器 + 既有 allgather）；`rank_nplane`/`wave_ngmax` 的 MPI 口径 =
//               全局等价量（每 rank 一项，rank 序），P=1 时即本地量。
//
// 本函数在**所有 rank** 上跑同一份判断（帧体逐 rank 同字节 ⇒ 决策确定性一致）；`FETCH_METADATA`
// 的 allgather 是全 rank 集合调用，故它必须（也必然）在每帧的全 rank dispatch 里被调用。
namespace adm {

//: 驻留就绪态/次序不符（可恢复；0x0100 起与核状态枚举值域不相交）。
inline constexpr std::uint32_t HOT_STATUS_NOT_READY = 0x0100u;
//: 参数域/形状/别名不符（可恢复）。
inline constexpr std::uint32_t HOT_STATUS_BAD_REQUEST = 0x0101u;

// 处理热点组 0x0200..0x0208 与 FETCH_METADATA 0x0300；其它 op 由调用方前置分流。
// `reply_op` = `request_op | RPC_REPLY_BIT`；`reply_payload` = `encode_reply` 结果。
void dispatch_primitive_request(CpuCalculationContext& context, std::uint32_t request_op,
                                std::span<const FieldValue> fields, std::uint32_t& reply_op,
                                std::vector<std::uint8_t>& reply_payload);

} // namespace adm
