#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "adm/rpc/codec.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/frame.h"
#include "adm/rpc/ops.h"

#ifndef ADM_RPC_FRAME_DIR
#error "ADM_RPC_FRAME_DIR 未定义（tests/CMakeLists.txt 应传入 tests/data/rpc_frames）"
#endif

// M1（ADR-0041 D1/D3 + 增补 A1 msgpack）codec 门：
//   G2 镜像：对共享 golden 帧语料做「manifest sha256 真断言 → decode 期望值比对 →
//            re-encode 逐字节比对」；跨语言 echo / 布局桥由 tests/python/test_rpc_codec.py
//            驱动 tests/rpc_frame_echo.cpp 承担（本文件是 C++ 半边）。
//   G3 布局：complex128 interleaved sizeof/alignof + LE 逐字段原语 + ext 头字节。
//   G4 边界：半帧/尾随/超限/未知 op/坏 dtype/坏 flags/坏 depth/截断/巨量 ragged →
//            抛**具体**异常类型（RpcFrameError / RpcProtocolError）且不分配巨量内存。
//   fuzz：随机数组/None/标量往返逐字节稳定。

namespace {

static_assert(sizeof(std::complex<double>) == 16,
              "complex128 wire 约定 = interleaved re/im 两个 float64");
static_assert(alignof(std::complex<double>) == 8);
static_assert(adm::FRAME_HEAD_BYTES == 12);
static_assert(adm::DEFAULT_MAX_FRAME_BYTES == (1ull << 30));
static_assert(adm::RPC_REPLY_BIT == 0x80000000u);
// M1 卡 §B2 错误分类：帧错与协议错必须可区分（M2 dispatch 靠类型决定 ERROR 帧 vs 拆链）。
static_assert(std::is_base_of_v<std::runtime_error, adm::RpcFrameError>);
static_assert(std::is_base_of_v<std::runtime_error, adm::RpcProtocolError>);
static_assert(!std::is_base_of_v<adm::RpcProtocolError, adm::RpcFrameError>);
static_assert(!std::is_base_of_v<adm::RpcFrameError, adm::RpcProtocolError>);

struct ExpectArray {
    std::uint8_t dtype_code = adm::DTYPE_FLOAT64;
    std::vector<std::uint64_t> shape;
    std::vector<double> real_values;
    std::vector<std::int64_t> integer_values;
};

struct ExpectField {
    std::string kind;
    std::int64_t integer = 0;
    double real = 0.0;
    std::string text;
    ExpectArray array;
    std::uint64_t item_count = 0;
    std::vector<ExpectArray> items;
    //: wave-17：SEQUENCE 的逐项子 op 码（与 `blobs` 同长）；RESULTS 留空。
    std::vector<std::uint32_t> codes;
    //: SEQUENCE 的逐项子 payload / RESULTS 的逐项子回复字节块（manifest `blob` 行）。
    std::vector<std::vector<std::uint8_t>> blobs;
};

struct ExpectCase {
    std::string name;
    std::uint32_t op = 0;
    std::string kind;
    std::uint32_t status = 0;
    std::string message;
    std::string file;
    std::string digest;
    std::vector<ExpectField> fields;
};

// ---- 自足 SHA-256（manifest 语料哈希真断言用；不引入新依赖） ----------------------
constexpr std::uint32_t rotate_right(std::uint32_t value, int count) {
    return (value >> count) | (value << (32 - count));
}

std::string digest_text(std::span<const std::uint8_t> bytes) {
    constexpr std::array<std::uint32_t, 64> ROUND_CONSTANTS = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u};
    std::array<std::uint32_t, 8> state{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                       0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::vector<std::uint8_t> message(bytes.begin(), bytes.end());
    const std::uint64_t message_octets = static_cast<std::uint64_t>(message.size());
    message.push_back(0x80u);
    while (message.size() % 64 != 56) {
        message.push_back(0u);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        message.push_back(static_cast<std::uint8_t>((message_octets * 8u) >> shift));
    }
    for (std::size_t base = 0; base < message.size(); base += 64) {
        std::array<std::uint32_t, 64> schedule{};
        for (std::size_t index = 0; index < 16; ++index) {
            const std::size_t at = base + index * 4;
            schedule[index] = (static_cast<std::uint32_t>(message[at]) << 24) |
                              (static_cast<std::uint32_t>(message[at + 1]) << 16) |
                              (static_cast<std::uint32_t>(message[at + 2]) << 8) |
                              static_cast<std::uint32_t>(message[at + 3]);
        }
        for (std::size_t index = 16; index < 64; ++index) {
            const std::uint32_t lower = schedule[index - 15];
            const std::uint32_t upper = schedule[index - 2];
            const std::uint32_t sigma_lower =
                rotate_right(lower, 7) ^ rotate_right(lower, 18) ^ (lower >> 3);
            const std::uint32_t sigma_upper =
                rotate_right(upper, 17) ^ rotate_right(upper, 19) ^ (upper >> 10);
            schedule[index] =
                schedule[index - 16] + sigma_lower + schedule[index - 7] + sigma_upper;
        }
        std::array<std::uint32_t, 8> work = state;
        for (std::size_t step = 0; step < 64; ++step) {
            const std::uint32_t sigma_major =
                rotate_right(work[0], 2) ^ rotate_right(work[0], 13) ^ rotate_right(work[0], 22);
            const std::uint32_t sigma_choice =
                rotate_right(work[4], 6) ^ rotate_right(work[4], 11) ^ rotate_right(work[4], 25);
            const std::uint32_t choice = (work[4] & work[5]) ^ (~work[4] & work[6]);
            const std::uint32_t majority =
                (work[0] & work[1]) ^ (work[0] & work[2]) ^ (work[1] & work[2]);
            const std::uint32_t term_first =
                work[7] + sigma_choice + choice + ROUND_CONSTANTS[step] + schedule[step];
            const std::uint32_t term_second = sigma_major + majority;
            work[7] = work[6];
            work[6] = work[5];
            work[5] = work[4];
            work[4] = work[3] + term_first;
            work[3] = work[2];
            work[2] = work[1];
            work[1] = work[0];
            work[0] = term_first + term_second;
        }
        for (std::size_t index = 0; index < 8; ++index) {
            state[index] += work[index];
        }
    }
    static constexpr char DIGITS[] = "0123456789abcdef";
    std::string text;
    text.reserve(64);
    for (const std::uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            text.push_back(DIGITS[(word >> shift) & 0xFu]);
        }
    }
    return text;
}

// ---- manifest 解析 ---------------------------------------------------------------
std::string strip_leading_spaces(const std::string& text) {
    const std::size_t start = text.find_first_not_of(" \t");
    return start == std::string::npos ? std::string() : text.substr(start);
}

[[noreturn]] void manifest_reject(const std::string& reason) {
    throw std::runtime_error("manifest: " + reason);
}

std::uint8_t dtype_code(const std::string& name) {
    if (name == "float64") {
        return adm::DTYPE_FLOAT64;
    }
    if (name == "complex128") {
        return adm::DTYPE_COMPLEX128;
    }
    if (name == "int32") {
        return adm::DTYPE_INT32;
    }
    if (name == "int64") {
        return adm::DTYPE_INT64;
    }
    if (name == "uint8") {
        return adm::DTYPE_UINT8;
    }
    if (name == "bool") {
        return adm::DTYPE_BOOL;
    }
    manifest_reject("未知 dtype 名 " + name);
}

std::uint64_t shape_count(const std::vector<std::uint64_t>& shape) {
    std::uint64_t count = 1;
    for (const std::uint64_t dim : shape) {
        count *= dim == 0 ? 0 : dim;
    }
    return count;
}

ExpectArray parse_array(std::istringstream& stream) {
    std::string dtype;
    stream >> dtype;
    ExpectArray array;
    array.dtype_code = dtype_code(dtype);
    std::size_t depth = 0;
    stream >> depth;
    array.shape.resize(depth);
    for (std::uint64_t& dim : array.shape) {
        stream >> dim;
    }
    const std::uint64_t count = shape_count(array.shape);
    if (dtype == "complex128") {
        array.real_values.resize(static_cast<std::size_t>(2 * count));
        for (double& value : array.real_values) {
            stream >> value;
        }
    } else if (dtype == "float64") {
        array.real_values.resize(static_cast<std::size_t>(count));
        for (double& value : array.real_values) {
            stream >> value;
        }
    } else {
        array.integer_values.resize(static_cast<std::size_t>(count));
        for (std::int64_t& value : array.integer_values) {
            stream >> value;
        }
    }
    return array;
}

//: 十六进制半字节值（manifest `blob` 行的十六进制解码）。
int nibble_value(char symbol) {
    if (symbol >= '0' && symbol <= '9') {
        return symbol - '0';
    }
    if (symbol >= 'a' && symbol <= 'f') {
        return 10 + (symbol - 'a');
    }
    if (symbol >= 'A' && symbol <= 'F') {
        return 10 + (symbol - 'A');
    }
    manifest_reject(std::string("非法十六进制字符: ") + symbol);
}

//: manifest `blob` 令牌 → 字节块（`-` = 空字节块，与生成器同约定）。
std::vector<std::uint8_t> parse_bytes(const std::string& token) {
    if (token == "-") {
        return {};
    }
    if (token.size() % 2 != 0) {
        manifest_reject("blob 十六进制串长度必须为偶数: " + token);
    }
    std::vector<std::uint8_t> bytes;
    bytes.reserve(token.size() / 2);
    for (std::size_t index = 0; index < token.size(); index += 2) {
        bytes.push_back(static_cast<std::uint8_t>((nibble_value(token[index]) << 4) |
                                                  nibble_value(token[index + 1])));
    }
    return bytes;
}

ExpectField parse_field(std::istringstream& stream) {
    ExpectField field;
    stream >> field.kind;
    if (field.kind == "str") {
        std::string rest;
        std::getline(stream, rest);
        field.text = strip_leading_spaces(rest);
    } else if (field.kind == "array" || field.kind == "optional_array") {
        field.array = parse_array(stream);
    } else if (field.kind == "optional_none") {
        // None 哨兵：无附加字段。
    } else if (field.kind == "ragged" || field.kind == "sequence" || field.kind == "results") {
        stream >> field.item_count;
    } else if (field.kind == "f64") {
        stream >> field.real;
    } else {
        stream >> field.integer;
    }
    return field;
}

std::vector<ExpectCase> parse_manifest(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        manifest_reject("无法打开 " + path);
    }
    std::vector<ExpectCase> cases;
    ExpectCase current;
    bool inside = false;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream stream(line);
        std::string word;
        stream >> word;
        if (word == "version") {
            continue;
        }
        if (word == "case") {
            current = ExpectCase{};
            stream >> current.name;
            inside = true;
            continue;
        }
        if (word == "end") {
            cases.push_back(current);
            inside = false;
            continue;
        }
        if (!inside) {
            manifest_reject("case 之外出现字段行: " + line);
        }
        if (word == "op") {
            std::string text;
            stream >> text;
            current.op = static_cast<std::uint32_t>(std::stoul(text, nullptr, 16));
        } else if (word == "kind") {
            stream >> current.kind;
        } else if (word == "status") {
            stream >> current.status;
        } else if (word == "message") {
            std::string rest;
            std::getline(stream, rest);
            current.message = strip_leading_spaces(rest);
        } else if (word == "file") {
            stream >> current.file;
        } else if (word == "sha256") {
            stream >> current.digest;
        } else if (word == "field") {
            current.fields.push_back(parse_field(stream));
        } else if (word == "item") {
            if (current.fields.empty()) {
                manifest_reject("item 出现在 field 之前");
            }
            current.fields.back().items.push_back(parse_array(stream));
        } else if (word == "blob") {
            // wave-17：blob 只跟随 sequence（<op 十六进制> <payload 十六进制>）或 results。
            if (current.fields.empty()) {
                manifest_reject("blob 出现在 field 之前");
            }
            ExpectField& field = current.fields.back();
            if (field.kind == "sequence") {
                std::string op_token;
                std::string payload_token;
                stream >> op_token >> payload_token;
                field.codes.push_back(
                    static_cast<std::uint32_t>(std::stoul(op_token, nullptr, 16)));
                field.blobs.push_back(parse_bytes(payload_token));
            } else if (field.kind == "results") {
                std::string payload_token;
                stream >> payload_token;
                field.blobs.push_back(parse_bytes(payload_token));
            } else {
                manifest_reject("blob 只能跟随 sequence/results 字段: " + line);
            }
        } else {
            manifest_reject("未识别行: " + line);
        }
    }
    return cases;
}

std::vector<std::uint8_t> read_fixture(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        manifest_reject("无法打开 " + path);
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input),
                                     std::istreambuf_iterator<char>());
}

adm::FieldKind field_kind(const std::string& token) {
    if (token == "u16") {
        return adm::FieldKind::U16;
    }
    if (token == "u32") {
        return adm::FieldKind::U32;
    }
    if (token == "u64") {
        return adm::FieldKind::U64;
    }
    if (token == "i32") {
        return adm::FieldKind::I32;
    }
    if (token == "f64") {
        return adm::FieldKind::F64;
    }
    if (token == "str") {
        return adm::FieldKind::STRING;
    }
    manifest_reject("未知字段种类 " + token);
}

void compare_array(const ExpectArray& expected, const adm::ArrayBlock& actual) {
    ASSERT_EQ(actual.dtype_code, expected.dtype_code);
    ASSERT_EQ(actual.flags, adm::ARRAY_FLAG_CONTIGUOUS);
    ASSERT_EQ(actual.shape, expected.shape);
    const std::span<const std::uint8_t> block_content(actual.data);
    std::size_t offset = 0;
    if (expected.dtype_code == adm::DTYPE_FLOAT64) {
        for (const double value : expected.real_values) {
            EXPECT_EQ(adm::read_float64(block_content, offset), value);
        }
    } else if (expected.dtype_code == adm::DTYPE_COMPLEX128) {
        for (std::size_t index = 0; index + 1 < expected.real_values.size(); index += 2) {
            EXPECT_EQ(adm::read_float64(block_content, offset), expected.real_values[index]);
            EXPECT_EQ(adm::read_float64(block_content, offset), expected.real_values[index + 1]);
        }
    } else if (expected.dtype_code == adm::DTYPE_INT32) {
        for (const std::int64_t value : expected.integer_values) {
            const std::int32_t parsed =
                std::bit_cast<std::int32_t>(adm::read_uint32(block_content, offset));
            EXPECT_EQ(static_cast<std::int64_t>(parsed), value);
        }
    } else if (expected.dtype_code == adm::DTYPE_INT64) {
        for (const std::int64_t value : expected.integer_values) {
            const std::int64_t parsed =
                std::bit_cast<std::int64_t>(adm::read_uint64(block_content, offset));
            EXPECT_EQ(parsed, value);
        }
    } else {
        for (const std::int64_t value : expected.integer_values) {
            EXPECT_EQ(static_cast<std::int64_t>(adm::read_uint8(block_content, offset)), value);
        }
    }
    EXPECT_EQ(offset, block_content.size());
}

void compare_field(const ExpectField& expected, const adm::FieldValue& actual) {
    if (expected.kind == "optional_none") {
        EXPECT_EQ(actual.kind, adm::FieldKind::OPTIONAL_ARRAY);
        EXPECT_FALSE(actual.present);
        return;
    }
    if (expected.kind == "optional_array") {
        EXPECT_EQ(actual.kind, adm::FieldKind::OPTIONAL_ARRAY);
        EXPECT_TRUE(actual.present);
        compare_array(expected.array, actual.array);
        return;
    }
    if (expected.kind == "ragged") {
        EXPECT_EQ(actual.kind, adm::FieldKind::RAGGED);
        ASSERT_EQ(actual.items.size(), expected.items.size());
        EXPECT_EQ(actual.items.size(), expected.item_count);
        for (std::size_t index = 0; index < expected.items.size(); ++index) {
            compare_array(expected.items[index], actual.items[index]);
        }
        return;
    }
    if (expected.kind == "sequence") {
        EXPECT_EQ(actual.kind, adm::FieldKind::SEQUENCE);
        ASSERT_EQ(actual.codes.size(), expected.codes.size());
        ASSERT_EQ(actual.blobs.size(), expected.blobs.size());
        EXPECT_EQ(actual.blobs.size(), expected.item_count);
        for (std::size_t index = 0; index < expected.codes.size(); ++index) {
            EXPECT_EQ(actual.codes[index], expected.codes[index]);
            EXPECT_EQ(actual.blobs[index], expected.blobs[index]);
        }
        return;
    }
    if (expected.kind == "results") {
        EXPECT_EQ(actual.kind, adm::FieldKind::RESULTS);
        ASSERT_EQ(actual.blobs.size(), expected.blobs.size());
        EXPECT_EQ(actual.blobs.size(), expected.item_count);
        for (std::size_t index = 0; index < expected.blobs.size(); ++index) {
            EXPECT_EQ(actual.blobs[index], expected.blobs[index]);
        }
        return;
    }
    if (expected.kind == "array") {
        EXPECT_EQ(actual.kind, adm::FieldKind::ARRAY);
        compare_array(expected.array, actual.array);
        return;
    }
    EXPECT_EQ(actual.kind, field_kind(expected.kind));
    if (expected.kind == "f64") {
        EXPECT_EQ(actual.real, expected.real);
    } else if (expected.kind == "str") {
        EXPECT_EQ(actual.text, expected.text);
    } else {
        EXPECT_EQ(actual.integer, expected.integer);
    }
}

void compare_fields(const std::vector<ExpectField>& expected,
                    const std::vector<adm::FieldValue>& actual) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
        compare_field(expected[index], actual[index]);
    }
}

std::uint32_t frame_op_of(const ExpectCase& entry) {
    if (entry.kind == "reply") {
        return adm::reply_op(entry.op);
    }
    if (entry.kind == "error") {
        return adm::OP_ERROR;
    }
    return entry.op;
}

std::vector<std::uint8_t> payload_copy(std::span<const std::uint8_t> payload) {
    return std::vector<std::uint8_t>(payload.begin(), payload.end());
}

std::size_t dtype_bytes(std::uint8_t code) {
    switch (code) {
    case adm::DTYPE_FLOAT64:
        return 8;
    case adm::DTYPE_COMPLEX128:
        return 16;
    case adm::DTYPE_INT32:
        return 4;
    case adm::DTYPE_INT64:
        return 8;
    default:
        return 1;
    }
}

adm::ArrayBlock random_block(std::mt19937& engine, std::uint32_t trial) {
    static constexpr std::uint8_t CODES[] = {adm::DTYPE_FLOAT64, adm::DTYPE_COMPLEX128,
                                             adm::DTYPE_INT32,   adm::DTYPE_INT64,
                                             adm::DTYPE_UINT8,   adm::DTYPE_BOOL};
    adm::ArrayBlock block;
    block.dtype_code = CODES[trial % 6];
    block.shape.resize(engine() % 4);
    std::uint64_t count = 1;
    for (std::uint64_t& dim : block.shape) {
        dim = engine() % 4;
        count *= dim;
    }
    block.data.resize(static_cast<std::size_t>(count * dtype_bytes(block.dtype_code)));
    for (std::uint8_t& byte : block.data) {
        byte = static_cast<std::uint8_t>(engine() & 0xFFu);
    }
    return block;
}

adm::FieldValue scalar_field(std::int64_t integer) {
    adm::FieldValue value;
    value.kind = adm::FieldKind::U32;
    value.integer = integer;
    return value;
}

//: 手工构造 msgpack ext 对象（仅用于**非法**载荷用例：正常路径走 write_array）。
std::vector<std::uint8_t> as_ext_object(const std::vector<std::uint8_t>& body,
                                        std::int8_t extension_code) {
    std::vector<std::uint8_t> bytes;
    const std::size_t total = body.size();
    if (total == 1) {
        bytes.push_back(0xD4u);
    } else if (total == 2) {
        bytes.push_back(0xD5u);
    } else if (total == 4) {
        bytes.push_back(0xD6u);
    } else if (total == 8) {
        bytes.push_back(0xD7u);
    } else if (total == 16) {
        bytes.push_back(0xD8u);
    } else if (total <= 0xFFu) {
        bytes.push_back(0xC7u);
        bytes.push_back(static_cast<std::uint8_t>(total));
    } else {
        bytes.push_back(0xC8u);
        adm::write_uint16(bytes, static_cast<std::uint16_t>(total));
    }
    bytes.push_back(static_cast<std::uint8_t>(extension_code));
    bytes.insert(bytes.end(), body.begin(), body.end());
    return bytes;
}

//: 数组块描述符（表头 + shape，无 raw）：`[u8 dtype][u8 depth][u8 flags][u8 reserved]`。
std::vector<std::uint8_t> descriptor(std::uint8_t code, std::uint8_t depth, std::uint8_t flags,
                                     std::uint8_t reserved,
                                     const std::vector<std::uint64_t>& shape) {
    std::vector<std::uint8_t> body{code, depth, flags, reserved};
    for (const std::uint64_t dim : shape) {
        adm::write_uint64(body, dim);
    }
    return body;
}

} // namespace

TEST(RpcCodecLayout, LePrimitives) {
    std::vector<std::uint8_t> two;
    adm::write_uint16(two, 0x0102u);
    EXPECT_EQ(two, (std::vector<std::uint8_t>{0x02, 0x01}));

    std::vector<std::uint8_t> four;
    adm::write_uint32(four, 0x01020304u);
    EXPECT_EQ(four, (std::vector<std::uint8_t>{0x04, 0x03, 0x02, 0x01}));

    std::vector<std::uint8_t> eight;
    adm::write_float64(eight, 1.0);
    EXPECT_EQ(eight, (std::vector<std::uint8_t>{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x3F}));

    std::size_t offset = 0;
    EXPECT_EQ(adm::read_uint32(four, offset), 0x01020304u);
    EXPECT_EQ(offset, 4u);
    offset = 0;
    EXPECT_EQ(adm::read_float64(eight, offset), 1.0);
}

TEST(RpcCodecLayout, ComplexWireIsInterleavedLe) {
    // G3：complex128 上 wire = re,im 各一个 LE float64（不是两个独立数组）。
    adm::ArrayBlock block;
    block.dtype_code = adm::DTYPE_COMPLEX128;
    block.shape = {1};
    const std::complex<double> value(1.0, -2.0);
    block.data.resize(sizeof(value));
    std::memcpy(block.data.data(), &value, sizeof(value));

    std::vector<std::uint8_t> bytes;
    adm::write_array(bytes, block);
    // ext 体 = 表头 4 + shape 8 + raw 16 = 28 字节 ⇒ ext8 头（0xc7, len, ext type）。
    constexpr std::size_t BODY_BYTES = adm::ARRAY_HEADER_BYTES + 8u + 16u;
    ASSERT_EQ(bytes.size(), 3u + BODY_BYTES);
    EXPECT_EQ(bytes[0], 0xC7u);
    EXPECT_EQ(bytes[1], static_cast<std::uint8_t>(BODY_BYTES));
    EXPECT_EQ(bytes[2], static_cast<std::uint8_t>(adm::EXT_TYPE_ARRAY));
    std::size_t offset = 3u + adm::ARRAY_HEADER_BYTES + 8u;
    EXPECT_EQ(adm::read_float64(bytes, offset), 1.0);
    EXPECT_EQ(adm::read_float64(bytes, offset), -2.0);
    EXPECT_EQ(offset, bytes.size());

    std::size_t cursor = 0;
    const adm::ArrayBlock decoded = adm::read_array(bytes, cursor);
    ASSERT_EQ(decoded.shape, std::vector<std::uint64_t>{1u});
    EXPECT_EQ(decoded.data, block.data);
}

TEST(RpcCodecLayout, Sha256Works) {
    // 语料哈希断言的可信前提：实现本身对已知向量正确（否则 G2 的 sha256 门是空转）。
    EXPECT_EQ(digest_text(std::span<const std::uint8_t>()),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::uint8_t sample[] = {'a', 'b', 'c'};
    EXPECT_EQ(digest_text(std::span<const std::uint8_t>(sample, 3)),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(RpcCodecGolden, MatchesGoldenFixtures) {
    const std::string directory = ADM_RPC_FRAME_DIR;
    const std::vector<ExpectCase> cases = parse_manifest(directory + "/manifest.txt");
    ASSERT_FALSE(cases.empty());
    for (const ExpectCase& entry : cases) {
        SCOPED_TRACE(entry.name);
        const std::vector<std::uint8_t> bytes = read_fixture(directory + "/" + entry.file);

        // V1 修复：manifest 的 sha256 必须**真断言**（此前只解析不比对）。
        ASSERT_EQ(entry.digest.size(), 64u);
        EXPECT_EQ(digest_text(bytes), entry.digest);

        const adm::FrameHead head = adm::read_frame_head(bytes);
        EXPECT_EQ(head.op, frame_op_of(entry));
        const std::span<const std::uint8_t> payload = adm::frame_payload(bytes, head);
        EXPECT_EQ(head.length, payload.size() + adm::MIN_FRAME_LENGTH);

        std::vector<std::uint8_t> reencoded;
        if (entry.kind == "request") {
            const std::vector<adm::FieldValue> fields = adm::decode_payload(entry.op, payload);
            compare_fields(entry.fields, fields);
            if (entry.op == adm::OP_HELLO) {
                EXPECT_NO_THROW(adm::check_hello(fields));
            } else if (entry.op == adm::OP_HELLO_ACK) {
                EXPECT_NO_THROW(adm::check_hello_ack(fields));
            }
            reencoded = adm::encode_payload(entry.op, fields);
        } else if (entry.kind == "reply") {
            std::uint32_t status = 0;
            std::string message;
            const std::vector<adm::FieldValue> fields =
                adm::decode_reply(entry.op, payload, status, message);
            EXPECT_EQ(status, entry.status);
            EXPECT_EQ(message, entry.message);
            if (status == 0 || !fields.empty()) {
                compare_fields(entry.fields, fields);
            } else {
                EXPECT_TRUE(fields.empty());
            }
            reencoded = adm::encode_reply(entry.op, status, fields, message);
        } else {
            std::string message;
            const std::uint32_t status = adm::decode_error(payload, message);
            EXPECT_EQ(status, entry.status);
            EXPECT_EQ(message, entry.message);
            reencoded = adm::encode_error(status, message);
        }
        EXPECT_EQ(payload_copy(payload), reencoded);
        EXPECT_EQ(adm::write_frame(head.op, reencoded), bytes);
    }
}

TEST(RpcCodecGolden, CoversEveryFixtureOnDisk) {
    // 防语料漂移：目录里的 *.bin 必须全部登记在 manifest（增补 A1 作废旧 raw 语料）。
    const std::filesystem::path directory(ADM_RPC_FRAME_DIR);
    const std::vector<ExpectCase> cases = parse_manifest(directory.string() + "/manifest.txt");
    std::vector<std::string> registered;
    registered.reserve(cases.size());
    for (const ExpectCase& entry : cases) {
        registered.push_back(entry.file);
    }
    const auto files = std::filesystem::directory_iterator(directory);
    for (const auto& entry : files) {
        if (entry.path().extension() != ".bin") {
            continue;
        }
        const std::string name = entry.path().filename().string();
        EXPECT_NE(std::find(registered.begin(), registered.end(), name), registered.end())
            << "孤儿 fixture（未登记在 manifest）: " << name;
    }
}

TEST(RpcCodecErrors, MalformedFrames) {
    std::vector<std::uint8_t> payload;
    adm::write_uint32(payload, 4);
    const std::vector<std::uint8_t> frame = adm::write_frame(adm::OP_INIT, payload);

    const std::vector<std::uint8_t> half(frame.begin(), frame.begin() + 8);
    EXPECT_THROW(adm::read_frame_head(half), adm::RpcFrameError);

    std::vector<std::uint8_t> truncated(frame.begin(), frame.end() - 1);
    EXPECT_THROW(adm::read_frame_head(truncated), adm::RpcFrameError);

    std::vector<std::uint8_t> trailing = frame;
    trailing.push_back(0);
    EXPECT_THROW(adm::read_frame_head(trailing), adm::RpcFrameError);

    const std::vector<std::uint8_t> too_short_length{3, 0, 0, 0, 0, 0, 0, 0};
    EXPECT_THROW(adm::read_frame_length(too_short_length), adm::RpcFrameError);

    // 帧长上限（默认 1 GiB；显式传 4 更小）：两端都要拒。
    const std::vector<std::uint8_t> huge_length{0, 0, 0, 0, 0, 1, 0, 0};
    EXPECT_THROW(adm::read_frame_length(huge_length), adm::RpcFrameError);
    EXPECT_THROW(adm::write_frame(adm::OP_INIT, payload, 4), adm::RpcFrameError);
}

TEST(RpcCodecErrors, BadDescriptors) {
    // 未知 dtype_code。
    std::size_t offset = 0;
    const std::vector<std::uint8_t> bad_dtype =
        as_ext_object(descriptor(9, 1, adm::ARRAY_FLAG_CONTIGUOUS, 0, {0}), adm::EXT_TYPE_ARRAY);
    EXPECT_THROW(adm::read_array(bad_dtype, offset), adm::RpcProtocolError);

    // flags 必须为 bit0（C 连续）；reserved 必须为 0；depth 上限 8。
    const std::vector<std::uint8_t> bad_flags =
        as_ext_object(descriptor(0, 1, 2, 0, {0}), adm::EXT_TYPE_ARRAY);
    const std::vector<std::uint8_t> bad_reserved =
        as_ext_object(descriptor(0, 1, adm::ARRAY_FLAG_CONTIGUOUS, 5, {0}), adm::EXT_TYPE_ARRAY);
    const std::vector<std::uint8_t> bad_depth =
        as_ext_object(descriptor(0, 9, adm::ARRAY_FLAG_CONTIGUOUS, 0, {}), adm::EXT_TYPE_ARRAY);
    for (const std::vector<std::uint8_t>& block : {bad_flags, bad_reserved, bad_depth}) {
        std::size_t cursor = 0;
        EXPECT_THROW(adm::read_array(block, cursor), adm::RpcProtocolError);
    }

    // 未知 ext type（0x02 未登记）。
    const std::vector<std::uint8_t> unknown_ext =
        as_ext_object(descriptor(0, 1, adm::ARRAY_FLAG_CONTIGUOUS, 0, {0}), 0x02);
    std::size_t cursor = 0;
    EXPECT_THROW(adm::read_array(unknown_ext, cursor), adm::RpcProtocolError);

    // shape 截断（声明 depth=2，只给 1 个维度）。
    const std::vector<std::uint8_t> short_shape =
        as_ext_object(descriptor(0, 2, adm::ARRAY_FLAG_CONTIGUOUS, 0, {1}), adm::EXT_TYPE_ARRAY);
    cursor = 0;
    EXPECT_THROW(adm::read_array(short_shape, cursor), adm::RpcProtocolError);

    // 声明 shape[4] f64（32 字节）但 raw 截断：先校验字节数再分配（防 OOM）。
    std::vector<std::uint8_t> short_raw = descriptor(0, 1, adm::ARRAY_FLAG_CONTIGUOUS, 0, {4});
    short_raw.resize(short_raw.size() + 8);
    const std::vector<std::uint8_t> truncated_block = as_ext_object(short_raw, adm::EXT_TYPE_ARRAY);
    cursor = 0;
    EXPECT_THROW(adm::read_array(truncated_block, cursor), adm::RpcProtocolError);

    // shape 乘积溢出 u64：先拒、不预分配。
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
    const std::vector<std::uint8_t> overflow = as_ext_object(
        descriptor(0, 2, adm::ARRAY_FLAG_CONTIGUOUS, 0, {limit, limit}), adm::EXT_TYPE_ARRAY);
    cursor = 0;
    EXPECT_THROW(adm::read_array(overflow, cursor), adm::RpcProtocolError);
}

TEST(RpcCodecErrors, BadPayloadContainers) {
    // 未知 op（0x0999 未登记）。
    const std::vector<std::uint8_t> empty_array{0x90};
    const std::vector<std::uint8_t> bad_op = adm::write_frame(0x0999u, empty_array);
    const adm::FrameHead head = adm::read_frame_head(bad_op);
    EXPECT_THROW(adm::decode_payload(head.op, adm::frame_payload(bad_op, head)),
                 adm::RpcProtocolError);

    // 命名 map 禁用于 op payload（增补 A1：定序 array）。
    const std::vector<std::uint8_t> named_map{0x81, 0xA1, 0x61, 0x01};
    EXPECT_THROW(adm::decode_payload(adm::OP_INIT, named_map), adm::RpcProtocolError);

    // 元素数与 schema 不符（INIT 需要 1 个 u32）。
    const std::vector<std::uint8_t> missing{0x90};
    EXPECT_THROW(adm::decode_payload(adm::OP_INIT, missing), adm::RpcProtocolError);

    // 类型不符（INIT 的 n_threads 给了 str）。
    const std::vector<std::uint8_t> wrong_type{0x91, 0xA1, 0x61};
    EXPECT_THROW(adm::decode_payload(adm::OP_INIT, wrong_type), adm::RpcProtocolError);

    // 截断：合法 payload 砍掉最后一个字节。
    const std::vector<std::uint8_t> trailing_source{0x91, 0x02};
    const std::vector<std::uint8_t> shortened(trailing_source.begin(), trailing_source.end() - 1);
    EXPECT_THROW(adm::decode_payload(adm::OP_INIT, shortened), adm::RpcProtocolError);

    // 尾随字节：status=0 的 HPSI 回复多一个字节。
    const std::vector<std::uint8_t> trailing_reply{0x91, 0x00, 0x07};
    std::uint32_t status = 0;
    std::string message;
    EXPECT_THROW(adm::decode_reply(adm::OP_HPSI, trailing_reply, status, message),
                 adm::RpcProtocolError);

    // 巨量 ragged 项（array32 声明 0xffff0000 项）：解包上限先拒，不分配。
    const std::vector<std::uint8_t> huge_ragged{0x93, 0xCD, 0x00, 0x01, 0x00,
                                                0xDD, 0xFF, 0xFF, 0x00, 0x00};
    EXPECT_THROW(adm::decode_payload(adm::OP_PUSH_FIELD, huge_ragged), adm::RpcProtocolError);

    // 控制帧不使用回复信封。
    EXPECT_THROW(adm::decode_reply(adm::OP_PING, empty_array, status, message),
                 adm::RpcProtocolError);
    EXPECT_THROW(adm::encode_reply(adm::OP_PING, 0, {}), adm::RpcProtocolError);

    // ERROR payload 形状必须是 [status][message] 两元素。
    const std::vector<std::uint8_t> bad_error{0x91, 0x04};
    EXPECT_THROW(adm::decode_error(bad_error, message), adm::RpcProtocolError);
}

TEST(RpcCodecErrors, BadEncodingRequests) {
    EXPECT_THROW(adm::encode_payload(adm::OP_INIT, {}), adm::RpcProtocolError);
    const std::vector<adm::FieldValue> negative{scalar_field(-1)};
    EXPECT_THROW(adm::encode_payload(adm::OP_INIT, negative), adm::RpcProtocolError);
    EXPECT_THROW(adm::encode_payload(adm::reply_op(adm::OP_INIT), negative), adm::RpcProtocolError);
    EXPECT_THROW(adm::encode_reply(adm::OP_HPSI, 0, {}, "unexpected"), adm::RpcProtocolError);
    const std::vector<adm::FieldValue> stray_result{scalar_field(1)};
    EXPECT_THROW(adm::encode_reply(adm::OP_HPSI, 3, stray_result, "boom"), adm::RpcProtocolError);
    EXPECT_THROW(adm::encode_error(0, "boom"), adm::RpcProtocolError);

    // 数组 raw 字节数与 dtype/shape 不符 → 拒（编码侧同一边界）。
    adm::ArrayBlock mismatched;
    mismatched.shape = {4};
    mismatched.data.resize(8);
    adm::FieldValue bad_block;
    bad_block.kind = adm::FieldKind::ARRAY;
    bad_block.array = mismatched;
    EXPECT_THROW(adm::encode_payload(adm::OP_PREPARE_KB,
                                     std::vector<adm::FieldValue>{bad_block, scalar_field(1)}),
                 adm::RpcProtocolError);

    // F-order 视图（flags 非 C 连续）必须由调用方物化后才能上 wire。
    adm::ArrayBlock forder;
    forder.flags = 0x02;
    forder.shape = {2};
    forder.data.resize(16);
    std::vector<std::uint8_t> forder_bytes;
    EXPECT_THROW(adm::write_array(forder_bytes, forder), adm::RpcProtocolError);
}

TEST(RpcCodecErrors, HelloSemantics) {
    adm::FieldValue endian_field = scalar_field(adm::RPC_ENDIAN_MARKER);
    endian_field.kind = adm::FieldKind::U16;
    const std::vector<adm::FieldValue> hello_wrong_magic{
        scalar_field(1), scalar_field(adm::RPC_VERSION), endian_field};
    const std::vector<std::uint8_t> wrong_magic =
        adm::encode_payload(adm::OP_HELLO, hello_wrong_magic);
    EXPECT_THROW(adm::check_hello(adm::decode_payload(adm::OP_HELLO, wrong_magic)),
                 adm::RpcProtocolError);

    std::vector<adm::FieldValue> bad_version(3);
    bad_version[0] = scalar_field(adm::RPC_MAGIC);
    bad_version[1] = scalar_field(adm::RPC_VERSION + 1);
    bad_version[2].kind = adm::FieldKind::U16;
    bad_version[2].integer = adm::RPC_ENDIAN_MARKER;
    EXPECT_THROW(adm::check_hello(bad_version), adm::RpcProtocolError);
    // 旧版本（v2 随 25e-3b 删场退休）同样被严等拒绝（HELLO 无协商）。
    std::vector<adm::FieldValue> old_version = bad_version;
    old_version[1] = scalar_field(adm::RPC_VERSION - 1);
    EXPECT_THROW(adm::check_hello(old_version), adm::RpcProtocolError);

    std::vector<adm::FieldValue> bad_endian(3);
    bad_endian[0] = scalar_field(adm::RPC_MAGIC);
    bad_endian[1] = scalar_field(adm::RPC_VERSION);
    bad_endian[2].kind = adm::FieldKind::U16;
    bad_endian[2].integer = 0x0201;
    EXPECT_THROW(adm::check_hello(bad_endian), adm::RpcProtocolError);

    // HELLO_ACK 四字段冻结序：[version][nrank][server_flags][server_version]。
    std::vector<adm::FieldValue> bad_ack(4);
    bad_ack[0] = scalar_field(adm::RPC_VERSION + 1);
    bad_ack[1] = scalar_field(2);
    bad_ack[2] = scalar_field(adm::SERVER_FLAG_ENDIAN_MARKER);
    bad_ack[3].kind = adm::FieldKind::STRING;
    // 历史 wire fixture 字面量，非生产名（ADR-0043 D1：golden 逐位门硬保留）。
    bad_ack[3].text = "abk-0.1.0";
    EXPECT_THROW(adm::check_hello_ack(bad_ack), adm::RpcProtocolError);

    std::vector<adm::FieldValue> zero_rank = bad_ack;
    zero_rank[0] = scalar_field(adm::RPC_VERSION);
    zero_rank[1] = scalar_field(0);
    EXPECT_THROW(adm::check_hello_ack(zero_rank), adm::RpcProtocolError);

    std::vector<adm::FieldValue> unknown_flag = bad_ack;
    unknown_flag[0] = scalar_field(adm::RPC_VERSION);
    unknown_flag[1] = scalar_field(1);
    unknown_flag[2] = scalar_field(0x2u);
    EXPECT_THROW(adm::check_hello_ack(unknown_flag), adm::RpcProtocolError);

    std::vector<adm::FieldValue> text_version = bad_ack;
    text_version[0] = scalar_field(adm::RPC_VERSION);
    text_version[1] = scalar_field(1);
    text_version[2] = scalar_field(adm::SERVER_FLAG_ENDIAN_MARKER);
    text_version[3].kind = adm::FieldKind::U32;
    text_version[3].text.clear();
    EXPECT_THROW(adm::check_hello_ack(text_version), adm::RpcProtocolError);

    // 三字段（旧 raw 时代形态）不再合法。
    const std::vector<adm::FieldValue> legacy_ack{scalar_field(adm::RPC_VERSION), scalar_field(1),
                                                  scalar_field(adm::SERVER_FLAG_ENDIAN_MARKER)};
    EXPECT_THROW(adm::check_hello_ack(legacy_ack), adm::RpcProtocolError);
}

// ---- wave-17 批量序列（SEQUENCE / RESULTS 字段） ------------------------------------
TEST(RpcCodecSequence, SequenceWireLayoutAndRoundTrip) {
    adm::FieldValue sequence;
    sequence.kind = adm::FieldKind::SEQUENCE;
    sequence.codes = {adm::OP_ACCEPT_WFC, adm::OP_POTENTIAL_GRID};
    sequence.blobs = {{0x91u, 0x00u}, {0x90u}};
    const std::vector<std::uint8_t> encoded = adm::encode_sequence(sequence);
    // 嵌套定序 array：[op(最小宽度), bin payload]；与 Python encode_sequence 逐字节一致。
    const std::vector<std::uint8_t> expected{
        0x92u, 0x92u, 0xCDu, 0x02u, 0x03u, 0xC4u, 0x02u, 0x91u, 0x00u,
        0x92u, 0xCDu, 0x02u, 0x05u, 0xC4u, 0x01u, 0x90u};
    EXPECT_EQ(encoded, expected);

    const adm::FieldValue decoded = adm::decode_sequence(encoded);
    EXPECT_EQ(decoded.kind, adm::FieldKind::SEQUENCE);
    EXPECT_EQ(decoded.codes, sequence.codes);
    EXPECT_EQ(decoded.blobs, sequence.blobs);
    EXPECT_EQ(adm::encode_sequence(decoded), encoded);

    const std::array<adm::FieldValue, 1> fields{sequence};
    const std::vector<std::uint8_t> payload = adm::encode_payload(adm::OP_EXEC_SEQUENCE, fields);
    std::vector<std::uint8_t> expected_payload{0x91u};
    expected_payload.insert(expected_payload.end(), expected.begin(), expected.end());
    EXPECT_EQ(payload, expected_payload);

    const std::vector<adm::FieldValue> decoded_fields =
        adm::decode_payload(adm::OP_EXEC_SEQUENCE, payload);
    ASSERT_EQ(decoded_fields.size(), 1u);
    EXPECT_EQ(decoded_fields[0].kind, adm::FieldKind::SEQUENCE);
    EXPECT_EQ(decoded_fields[0].codes, sequence.codes);
    EXPECT_EQ(decoded_fields[0].blobs, sequence.blobs);
    EXPECT_EQ(adm::encode_payload(adm::OP_EXEC_SEQUENCE, decoded_fields), payload);
}

TEST(RpcCodecSequence, ResultsWireLayoutAndRoundTrip) {
    adm::FieldValue results;
    results.kind = adm::FieldKind::RESULTS;
    results.blobs = {{0x91u, 0x00u}, {0x92u, 0x00u, 0xCDu, 0x02u, 0x00u}};
    const std::vector<std::uint8_t> encoded = adm::encode_sequence_results(results);
    const std::vector<std::uint8_t> expected{0x92u, 0xC4u, 0x02u,      0x91u, 0x00u, 0xC4u,
                                             0x05u, 0x92u, 0x00u, 0xCDu, 0x02u, 0x00u};
    EXPECT_EQ(encoded, expected);

    const adm::FieldValue decoded = adm::decode_sequence_results(encoded);
    EXPECT_EQ(decoded.kind, adm::FieldKind::RESULTS);
    EXPECT_EQ(decoded.blobs, results.blobs);
    EXPECT_EQ(adm::encode_sequence_results(decoded), encoded);

    const std::array<adm::FieldValue, 1> fields{results};
    const std::vector<std::uint8_t> payload = adm::encode_reply(adm::OP_EXEC_SEQUENCE, 0, fields);
    std::uint32_t status = 7;
    std::string message = "stale";
    const std::vector<adm::FieldValue> reply_fields =
        adm::decode_reply(adm::OP_EXEC_SEQUENCE, payload, status, message);
    EXPECT_EQ(status, 0u);
    EXPECT_TRUE(message.empty());
    ASSERT_EQ(reply_fields.size(), 1u);
    EXPECT_EQ(reply_fields[0].kind, adm::FieldKind::RESULTS);
    EXPECT_EQ(reply_fields[0].blobs, results.blobs);
    EXPECT_EQ(adm::encode_reply(adm::OP_EXEC_SEQUENCE, 0, reply_fields), payload);

    // 外层语义拒绝（status >= 0x0100 的带内拒绝，client 才判成拒绝而非核状态）。
    const std::vector<std::uint8_t> refusal =
        adm::encode_reply(adm::OP_EXEC_SEQUENCE, 0x0101u, {}, "只接受热点原语");
    status = 0;
    message.clear();
    EXPECT_TRUE(adm::decode_reply(adm::OP_EXEC_SEQUENCE, refusal, status, message).empty());
    EXPECT_EQ(status, 0x0101u);
    EXPECT_EQ(message, "只接受热点原语");
}

TEST(RpcCodecSequence, RejectsMalformedSequences) {
    adm::FieldValue mismatch;
    mismatch.kind = adm::FieldKind::SEQUENCE;
    mismatch.codes = {adm::OP_ACCEPT_WFC};
    EXPECT_THROW(adm::encode_sequence(mismatch), adm::RpcProtocolError);

    // 项只有 1 个元素（顶层 array(1) → 项 array(1)）。
    const std::vector<std::uint8_t> short_item{0x91u, 0x91u, 0x01u};
    EXPECT_THROW(adm::decode_sequence(short_item), adm::RpcProtocolError);
    // 项 payload 是 msgpack str 而不是 bin。
    const std::vector<std::uint8_t> text_payload{0x91u, 0x92u, 0x01u, 0xA1u, 'x'};
    EXPECT_THROW(adm::decode_sequence(text_payload), adm::RpcProtocolError);
    // 子 op 是负整数（-1）。
    const std::vector<std::uint8_t> negative_op{0x91u, 0x92u, 0xFFu, 0xC4u, 0x00u};
    EXPECT_THROW(adm::decode_sequence(negative_op), adm::RpcProtocolError);
    // 顶层是命名 map（禁 map）。
    const std::vector<std::uint8_t> named_map{0x81u, 0xA1u, 'a', 0x01u};
    EXPECT_THROW(adm::decode_sequence(named_map), adm::RpcProtocolError);
    // RESULTS 项必须是 bin。
    const std::vector<std::uint8_t> text_result{0x91u, 0xA1u, 'x'};
    EXPECT_THROW(adm::decode_sequence_results(text_result), adm::RpcProtocolError);
    // payload 元素数不符（OP_EXEC_SEQUENCE 需要恰好 1 个 SEQUENCE 字段）。
    const std::vector<std::uint8_t> empty_payload{0x90u};
    EXPECT_THROW(adm::decode_payload(adm::OP_EXEC_SEQUENCE, empty_payload),
                 adm::RpcProtocolError);

    // 项数上限：先校验后分配（校验发生在 pack_array 之前）。
    adm::FieldValue over_limit;
    over_limit.kind = adm::FieldKind::SEQUENCE;
    over_limit.codes.assign(static_cast<std::size_t>(adm::MAX_SEQUENCE_ITEMS + 1),
                            adm::OP_ACCEPT_WFC);
    over_limit.blobs.resize(over_limit.codes.size());
    EXPECT_THROW(adm::encode_sequence(over_limit), adm::RpcProtocolError);
    adm::FieldValue over_limit_results;
    over_limit_results.kind = adm::FieldKind::RESULTS;
    over_limit_results.blobs.resize(static_cast<std::size_t>(adm::MAX_SEQUENCE_ITEMS + 1));
    EXPECT_THROW(adm::encode_sequence_results(over_limit_results), adm::RpcProtocolError);
}

TEST(RpcCodecFuzz, RandomArraysRoundTrip) {
    std::mt19937 engine(20261209);
    for (std::uint32_t trial = 0; trial < 300; ++trial) {
        const adm::ArrayBlock block = random_block(engine, trial);
        std::vector<std::uint8_t> payload;
        adm::write_array(payload, block);
        std::size_t offset = 0;
        const adm::ArrayBlock decoded = adm::read_array(payload, offset);
        EXPECT_EQ(offset, payload.size());
        EXPECT_EQ(decoded.dtype_code, block.dtype_code);
        EXPECT_EQ(decoded.shape, block.shape);
        EXPECT_EQ(decoded.data, block.data);
        std::vector<std::uint8_t> reencoded;
        adm::write_array(reencoded, decoded);
        EXPECT_EQ(reencoded, payload);
    }
}

TEST(RpcCodecFuzz, RandomOperandAndScalarRoundTrip) {
    std::mt19937 engine(7);
    for (std::uint32_t trial = 0; trial < 120; ++trial) {
        std::vector<adm::FieldValue> fields(3);
        fields[0] = scalar_field(engine() % 1000);
        const adm::ArrayBlock block = random_block(engine, trial);
        for (int slot = 1; slot <= 2; ++slot) {
            fields[static_cast<std::size_t>(slot)].kind = adm::FieldKind::OPTIONAL_ARRAY;
            fields[static_cast<std::size_t>(slot)].present = (engine() % 2) == 1;
            fields[static_cast<std::size_t>(slot)].array = block;
        }
        const std::vector<std::uint8_t> payload = adm::encode_payload(adm::OP_HPSI, fields);
        const std::vector<adm::FieldValue> decoded = adm::decode_payload(adm::OP_HPSI, payload);
        EXPECT_EQ(adm::encode_payload(adm::OP_HPSI, decoded), payload);
        EXPECT_EQ(decoded[1].present, fields[1].present);
        EXPECT_EQ(decoded[2].present, fields[2].present);
    }
}
