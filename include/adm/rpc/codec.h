#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adm/rpc/errors.h"
#include "adm/rpc/frame.h"
#include "adm/rpc/ops.h"

// ADR-0041 D2 + 增补 A1（Stage M RPC payload codec）：payload 层走 **msgpack**
// （C++ `msgpack-c` 6.1.0 header-only，编译期 `MSGPACK_NO_BOOST`），库只替代 payload 层；
// 帧 `[u64 len][u32 op]`、op 表、None 哨兵语义、错误协议仍手写。C++ 与 Python 两侧对同一
// wire 字节**逐字节镜像**（golden 语料 + 跨语言 echo + fuzz 门，见 tests/rpc_codec_test.cpp
// 与 tests/python/test_rpc_codec.py）。
//
// ── per-op payload = msgpack array（定序；禁命名 map）──────────────────────────
//   帧 payload 是一个 msgpack **array**，元素按 op 表冻结序排列；接收侧校验元素个数与类型，
//   多余/缺失/错类型/尾随字节 → RpcProtocolError（fail-fast）。命名 map 禁止用于 op payload
//   （序/命名漂移即镜像漂移源）。
//
// ── 字段编码 ────────────────────────────────────────────────────────────────
//   U16/U32/U64/I32 : msgpack 整数（**最小宽度** 编码，两侧同规则 ⇒ 逐字节一致；
//                     codec 只承载 ≤2^63-1 的非负 u64 与 int32 值域）
//   F64             : msgpack float64（标记 0xcb + **big-endian** 8 字节 —— msgpack 规范
//                     是大端；两侧都必须用库自带的浮点适配，禁手写 LE，否则镜像破坏）
//   STRING          : msgpack str（UTF-8）
//   ARRAY           : msgpack ext type 0x01（数组块，见下）
//   OPTIONAL_ARRAY  : msgpack nil（None 哨兵）+ 语义不变（server 用驻留缓冲零跨界），
//                     显式数组走 ext type 0x01
//   RAGGED          : msgpack array，逐项是该数组块 ext（count 由数组长度承载）
//   SEQUENCE        : msgpack array，逐项 `[u32 child_op, bin child_payload]`（wave-17 批量序
//                     列表：child_payload 是该子 op 的完整请求 payload 字节；上层 OP_EXEC_SEQUENCE
//                     只允许热点原语子 op，禁嵌套序列）
//   RESULTS         : msgpack array，逐项 `bin child_reply`（子回复的完整 payload 字节，含自身
//                     status 信封；失败子回复在尾，其后子调用未执行）
//   **两层字节序不同**：msgpack 容器的多字节标量是大端（规范），而数组块 ext **体内部**
//   的 raw 是本仓库约定的小端（逐元素显式转换，两侧各自 astype("<f8")/write_uint64）。
//   另注意 msgpack-c 的 `pack_double` 会把「整数值浮点」压成最小宽度整数，Python msgpack
//   不会 ⇒ C++ 侧 F64 字段必须显式写 0xcb（本实现已如此），否则 volume=512.0 之类字段漂移。
//
// ── 数组块 ext type 0x01 载荷（numpy 薄胶水，仍手写）───────────────────────────
//   `[u8 dtype_code][u8 depth][u8 flags][u8 reserved][u64 shape×depth][raw bytes LE]`
//   dtype_code：0=float64, 1=complex128, 2=int32, 3=int64, 4=uint8, 5=bool；
//   complex128 = interleaved re/im 两个 float64 LE（= 本机 std::complex<double> 布局，
//   static_assert 钉住）；raw 字节**显式小端**（逐元素 LE 转换，禁主机字节序 dump）；
//   flags 恒为 bit0 = C 连续（F-order 视图由调用方 `ascontiguousarray` 物化，双布局行序
//   置换归 M3 布局桥，不在 codec）。ext 载荷长度必须**精确**等于表头 + 元素字节数。
//
// ── 回复 / 错误信封 ─────────────────────────────────────────────────────────
//   回复 payload = msgpack array `[status, 回复 schema 字段…]`（`op = op|RPC_REPLY_BIT`）；
//   status != 0 时改为 `[status, message]`（message 为 msgpack str，不带结果字段）。
//   ERROR 控制帧 payload = `[status, message]`（op 不含回复位，随后关连接）。
//
// ── SCHEMA（请求 / 回复；回复不含 status 前缀）──────────────────────────────────
//   HELLO            req: u32 magic, u32 version, u16 endian      （无回复 op，回 HELLO_ACK）
//   HELLO_ACK        plain: u32 version, u32 nrank, u32 server_flags, str server_version
//   PING             plain: u64 token
//   PONG             plain: u64 token
//   SHUTDOWN         plain: （空）
//   ERROR            special: [status][message]（encode_error / decode_error）
//   INIT             req: u32 n_threads
//   SETUP            req: array lattice, f64 cutoff, array k_cart
//   PREPARE_EIGENSOLVE req: u32 nband, u32 expansion
//   PREPARE_KB       req: array angular_momenta, u32 natom
//   PREPARE_RHO      req: （空）
//   PREPARE_POTENTIAL req: （空）
//   PREPARE_FORCES   req: u32 natom, ragged angular, ragged radial_sizes, array presence,
//                         array species_index, f64 cutoff_rho
//   CLEAN            req: （空）
//   EIGENSOLVE       req: u32 ik, u32 nband, f64 tol, u32 max_iterations, u32 expansion,
//                         u32 max_subspace, f64 residual_tolerance
//                    rep: array converged(bool), u64 niter, array residual_norms(float64)
//   HPSI             req: u32 ik, optional_array psi, optional_array result      rep: 空
//   RAYLEIGH_RITZ    req: u32 ik, u32 nband
//                    rep: array evals, array evals_all, array evecs_all
//   ACCEPT_WFC       req: u32 ik                                                rep: 空
//   RHO_FROM_WFC     req: u32 ik, optional_array wfc, array occupation          rep: 空
//   POTENTIAL_GRID   req: 空                                                    rep: 空
//   GRID_TO_G        req: optional_array field_grid, optional_array field_g     rep: 空
//   G_TO_GRID        req: optional_array field_g, optional_array field_grid     rep: 空
//   FORCES           req: array species_index, ragged angular_by_species, array presence,
//                         ragged occupations_by_k, array kweights, f64 alpha
//                    rep: array force_result
//   FETCH_METADATA   req: 空
//                    rep: u32 ngrid_x, u32 ngrid_y, u32 ngrid_z, f64 volume, u32 nk,
//                         u32 nband, u32 expansion, u32 n_threads, u32 nplane_local,
//                         u64 ng_local_density, u32 natom, u32 nspecies, u32 ready_mask,
//                         array rank_nplane, array wave_ngmax
//   FETCH_FIELD      req: u16 field_id, i32 ik（-1 = 非 per-k）
//                    rep: ragged segments（rank 序分段）
//   PUSH_FIELD       req: u16 field_id, i32 ik, ragged segments                rep: 空
//   EXEC_SEQUENCE    req: sequence [[u32 op, bin payload], …]                  rep: results [bin reply, …]
//   ABORT            **无 schema**：rank0→workers 内部广播（M2），不上 socket。
//
// 形状/语义校验（nband 与 context 一致等）归 M2 dispatch；codec 只校验结构完整性。
namespace adm {

//: 数组块的 msgpack ext type code（增补 A1：msgpack 无原生 numpy 类型 ⇒ 薄胶水）。
inline constexpr std::int8_t EXT_TYPE_ARRAY = 0x01;
//: dtype_code（ADR-0041 D2 / 增补 A1）：0=f64, 1=c128, 2=i32, 3=i64, 4=u8, 5=bool。
inline constexpr std::uint8_t DTYPE_FLOAT64 = 0;
inline constexpr std::uint8_t DTYPE_COMPLEX128 = 1;
inline constexpr std::uint8_t DTYPE_INT32 = 2;
inline constexpr std::uint8_t DTYPE_INT64 = 3;
inline constexpr std::uint8_t DTYPE_UINT8 = 4;
inline constexpr std::uint8_t DTYPE_BOOL = 5;
//: 数组块 ext 载荷的定长表头：`[u8 dtype][u8 depth][u8 flags][u8 reserved]`。
inline constexpr std::size_t ARRAY_HEADER_BYTES = 4;
//: 数组描述符 flags：wire 恒为 bit0 = C 连续（其它位保留，置位即报错）。
inline constexpr std::uint8_t ARRAY_FLAG_CONTIGUOUS = 0x01u;
//: 数组维数上限：超过即拒（fail-fast，防病态 shape 流）。
inline constexpr std::uint8_t MAX_ARRAY_DEPTH = 8;
//: ragged 序列项数上限：项的用途是物种/rank 列表（远小于此），上限防病态 count 触发大分配。
inline constexpr std::uint64_t MAX_RAGGED_ITEMS = 1ull << 16;
//: SEQUENCE/RESULTS 字段项数上限（与 Python `MAX_SEQUENCE_ITEMS` 一致；先校验后分配）。
inline constexpr std::uint64_t MAX_SEQUENCE_ITEMS = 1ull << 16;

//: payload 字段种类（**不上 wire**，只决定编解码动作；per-op 表在 codec.cpp；type-register T014）。
enum class FieldKind : std::uint8_t {
    U16,
    U32,
    U64,
    I32,
    F64,
    STRING,
    ARRAY,
    OPTIONAL_ARRAY,
    RAGGED,
    SEQUENCE,
    RESULTS,
};

//: numpy 数组块的 codec 表示（plain data，type-register T012）。`data` 是**主机序**原始字节
//: （wire 上逐元素 LE；LE 主机两者相同），元素数 = product(shape)，字节数由 dtype 决定。
struct ArrayBlock {
    std::uint8_t dtype_code = DTYPE_FLOAT64;
    std::uint8_t flags = ARRAY_FLAG_CONTIGUOUS;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> data;
};

//: 一个 payload 字段的解码值（plain data，type-register T013）：`kind` 决定哪个成员有效。
//: 整数族写 `integer`（U16/U32/U64 非负，I32 二补码）；`present=false` 表示 None 哨兵。
//: SEQUENCE 用 `codes` + `blobs`（同长并行）；RESULTS 只用 `blobs`（wave-17）。
struct FieldValue {
    FieldKind kind = FieldKind::U32;
    std::int64_t integer = 0;
    double real = 0.0;
    std::string text;
    ArrayBlock array;
    bool present = false;
    std::vector<ArrayBlock> items;
    //: SEQUENCE 字段：逐项子 op 码（与 `blobs` 同长）；其它种类为空。
    std::vector<std::uint32_t> codes;
    //: SEQUENCE 字段（逐项子请求 payload）/ RESULTS 字段（逐项子回复 payload）字节块。
    std::vector<std::vector<std::uint8_t>> blobs;
};

// ---- 单块编解码（公开供 M2 dispatch 与测试复用；= 一个数组块 ext 的 msgpack 字节） --------
void write_array(std::vector<std::uint8_t>& output, const ArrayBlock& block);
ArrayBlock read_array(std::span<const std::uint8_t> bytes, std::size_t& offset);
void write_string(std::vector<std::uint8_t>& output, std::string_view text);
std::string read_string(std::span<const std::uint8_t> bytes, std::size_t& offset);

// ---- per-op payload（未知 op/形状不符/截断/尾随字节一律抛 RpcProtocolError） -------------
std::vector<std::uint8_t> encode_payload(std::uint32_t op, std::span<const FieldValue> fields);
std::vector<FieldValue> decode_payload(std::uint32_t op, std::span<const std::uint8_t> payload);

// ---- SEQUENCE / RESULTS 字段块（wave-17 批量序列；与 Python encode_sequence /
// decode_sequence / encode_sequence_results / decode_sequence_results 逐字节镜像）-----------
// `value.codes` + `value.blobs` 为 SEQUENCE 值（同长并行）；`value.blobs` 为 RESULTS 值。
std::vector<std::uint8_t> encode_sequence(const FieldValue& value);
FieldValue decode_sequence(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> encode_sequence_results(const FieldValue& value);
FieldValue decode_sequence_results(std::span<const std::uint8_t> bytes);

// 回复信封：`op = request_op | RPC_REPLY_BIT`；status != 0 时要求空 fields 且附 message。
std::vector<std::uint8_t> encode_reply(std::uint32_t request_op, std::uint32_t status,
                                       std::span<const FieldValue> fields,
                                       std::string_view message = {});
std::vector<FieldValue> decode_reply(std::uint32_t request_op,
                                     std::span<const std::uint8_t> payload, std::uint32_t& status,
                                     std::string& message);

// ERROR 控制帧：`[status][message]`。
std::vector<std::uint8_t> encode_error(std::uint32_t status, std::string_view message);
std::uint32_t decode_error(std::span<const std::uint8_t> payload, std::string& message);

// ---- 控制帧语义校验（magic/version/endian/server_flags，不符即抛） -----------------------
void check_hello(std::span<const FieldValue> fields);
void check_hello_ack(std::span<const FieldValue> fields);

} // namespace adm
