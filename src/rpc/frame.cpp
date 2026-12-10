#include "adm/rpc/frame.h"

#include <bit>
#include <string>

namespace adm {
namespace {

[[noreturn]] void reject(const std::string& reason) {
    throw RpcFrameError(reason);
}

void require_bytes(std::span<const std::uint8_t> bytes, std::size_t offset, std::size_t count) {
    if (offset > bytes.size() || count > bytes.size() - offset) {
        reject("帧字节流截断：读 " + std::to_string(count) + " 字节于偏移 " +
               std::to_string(offset) + "，缓冲仅 " + std::to_string(bytes.size()) + " 字节");
    }
}

} // namespace

void write_uint8(std::vector<std::uint8_t>& output, std::uint8_t value) {
    output.push_back(value);
}

void write_uint16(std::vector<std::uint8_t>& output, std::uint16_t value) {
    output.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    output.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFu));
}

void write_uint32(std::vector<std::uint8_t>& output, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        output.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFu));
    }
}

void write_uint64(std::vector<std::uint8_t>& output, std::uint64_t value) {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        output.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFu));
    }
}

void write_float64(std::vector<std::uint8_t>& output, double value) {
    write_uint64(output, std::bit_cast<std::uint64_t>(value));
}

std::uint8_t read_uint8(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    require_bytes(bytes, offset, 1);
    const std::uint8_t value = bytes[offset];
    ++offset;
    return value;
}

std::uint16_t read_uint16(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    require_bytes(bytes, offset, 2);
    const std::uint16_t value = static_cast<std::uint16_t>(bytes[offset]) |
                                static_cast<std::uint16_t>(bytes[offset + 1] << 8);
    offset += 2;
    return value;
}

std::uint32_t read_uint32(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    require_bytes(bytes, offset, 4);
    std::uint32_t value = 0;
    for (unsigned int index = 0; index < 4; ++index) {
        value |= static_cast<std::uint32_t>(bytes[offset + index]) << (8 * index);
    }
    offset += 4;
    return value;
}

std::uint64_t read_uint64(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    require_bytes(bytes, offset, 8);
    std::uint64_t value = 0;
    for (unsigned int index = 0; index < 8; ++index) {
        value |= static_cast<std::uint64_t>(bytes[offset + index]) << (8 * index);
    }
    offset += 8;
    return value;
}

double read_float64(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    return std::bit_cast<double>(read_uint64(bytes, offset));
}

std::uint64_t read_frame_length(std::span<const std::uint8_t> bytes,
                                std::uint64_t max_frame_bytes) {
    if (bytes.size() < FRAME_LENGTH_BYTES) {
        reject("帧前缀不足 8 字节（length 字段未读全）");
    }
    std::size_t offset = 0;
    const std::uint64_t length = read_uint64(bytes, offset);
    if (length < MIN_FRAME_LENGTH) {
        reject("帧 length = " + std::to_string(length) + " 小于 op 宽度（4）");
    }
    if (length > max_frame_bytes) {
        reject("帧 length = " + std::to_string(length) + " 超过上限 " +
               std::to_string(max_frame_bytes));
    }
    return length;
}

FrameHead read_frame_head(std::span<const std::uint8_t> bytes, std::uint64_t max_frame_bytes) {
    FrameHead head;
    head.length = read_frame_length(bytes, max_frame_bytes);
    if (bytes.size() < FRAME_HEAD_BYTES) {
        reject("帧前缀不足 12 字节（op 字段未读全）");
    }
    std::size_t offset = FRAME_LENGTH_BYTES;
    head.op = read_uint32(bytes, offset);
    if (head.length > bytes.size() || bytes.size() - head.length != FRAME_LENGTH_BYTES) {
        reject("帧长度与缓冲不符（半帧或尾随字节）：length = " + std::to_string(head.length) +
               "，缓冲 " + std::to_string(bytes.size()) + " 字节");
    }
    return head;
}

std::span<const std::uint8_t> frame_payload(std::span<const std::uint8_t> bytes,
                                            const FrameHead& head) {
    if (head.length < MIN_FRAME_LENGTH || head.length > bytes.size() ||
        bytes.size() - head.length != FRAME_LENGTH_BYTES) {
        reject("frame_payload 收到未通过 read_frame_head 校验的缓冲");
    }
    return bytes.subspan(FRAME_HEAD_BYTES, static_cast<std::size_t>(head.length) - 4);
}

std::vector<std::uint8_t> write_frame(std::uint32_t op, std::span<const std::uint8_t> payload,
                                      std::uint64_t max_frame_bytes) {
    const std::uint64_t length = static_cast<std::uint64_t>(payload.size()) + MIN_FRAME_LENGTH;
    if (length > max_frame_bytes) {
        reject("待编码帧 length = " + std::to_string(length) + " 超过上限 " +
               std::to_string(max_frame_bytes));
    }
    std::vector<std::uint8_t> output;
    output.reserve(FRAME_HEAD_BYTES + payload.size());
    write_uint64(output, length);
    write_uint32(output, op);
    output.insert(output.end(), payload.begin(), payload.end());
    return output;
}

} // namespace adm
