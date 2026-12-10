#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "adm/rpc/errors.h"

// ADR-0041 D1：帧格式 `[u64 length][u32 op][payload]`，LE **逐字段**显式编解码（禁在 wire 上
// memcpy struct ⇒ 零 padding、可移植）。`length = op(4) + payload 字节数`。本层只处理完整帧
// 字节缓冲与帧前缀校验，不做 socket 读写（归 M2/M3）。payload 内容归 codec（msgpack）。
namespace adm {

//: 帧上限默认 1 GiB（可配）：length 字段超限即拒绝，**先校验后分配**（防 OOM）。
inline constexpr std::uint64_t DEFAULT_MAX_FRAME_BYTES = 1ull << 30;
//: 帧前缀字节数：[u64 length][u32 op]。
inline constexpr std::size_t FRAME_HEAD_BYTES = 12;
//: length 字段的下限：至少容纳 op 本身。
inline constexpr std::uint64_t MIN_FRAME_LENGTH = 4;
//: 流式读取第一步只先看 length 字段的字节数。
inline constexpr std::size_t FRAME_LENGTH_BYTES = 8;

//: 帧头（plain data 记录，type-register T011）：length = op(4) + payload 字节数。
struct FrameHead {
    std::uint64_t length = 0;
    std::uint32_t op = 0;
};

// ---- 逐字段 LE 原语（帧头与数组 ext 胶水共用；写端追加、读端推进 offset） -----------
// 读端遇截断抛 RpcFrameError（边界错误；codec 侧先自校验长度，正常路径不触发）。
void write_uint8(std::vector<std::uint8_t>& output, std::uint8_t value);
void write_uint16(std::vector<std::uint8_t>& output, std::uint16_t value);
void write_uint32(std::vector<std::uint8_t>& output, std::uint32_t value);
void write_uint64(std::vector<std::uint8_t>& output, std::uint64_t value);
void write_float64(std::vector<std::uint8_t>& output, double value);

std::uint8_t read_uint8(std::span<const std::uint8_t> bytes, std::size_t& offset);
std::uint16_t read_uint16(std::span<const std::uint8_t> bytes, std::size_t& offset);
std::uint32_t read_uint32(std::span<const std::uint8_t> bytes, std::size_t& offset);
std::uint64_t read_uint64(std::span<const std::uint8_t> bytes, std::size_t& offset);
double read_float64(std::span<const std::uint8_t> bytes, std::size_t& offset);

// 流式读取第一步：只解 8 字节 length 字段并校验 4 ≤ length ≤ max_frame_bytes。
std::uint64_t read_frame_length(std::span<const std::uint8_t> bytes,
                                std::uint64_t max_frame_bytes = DEFAULT_MAX_FRAME_BYTES);

// 整帧解码：校验前缀与 `bytes.size() == FRAME_LENGTH_BYTES + length`（半帧/尾随字节即报错）。
FrameHead read_frame_head(std::span<const std::uint8_t> bytes,
                          std::uint64_t max_frame_bytes = DEFAULT_MAX_FRAME_BYTES);

// read_frame_head 之后的 payload 视图（不复制）。
std::span<const std::uint8_t> frame_payload(std::span<const std::uint8_t> bytes,
                                            const FrameHead& head);

// 整帧编码：[u64 length][u32 op][payload]（length 超过 max_frame_bytes 即拒）。
std::vector<std::uint8_t> write_frame(std::uint32_t op, std::span<const std::uint8_t> payload,
                                      std::uint64_t max_frame_bytes = DEFAULT_MAX_FRAME_BYTES);

} // namespace adm
