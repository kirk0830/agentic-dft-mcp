#include "adm/rpc/codec.h"

#include <array>
#include <bit>
#include <complex>
#include <cstring>
#include <limits>
#include <msgpack/adaptor/ext.hpp>
#include <msgpack/adaptor/float.hpp>
#include <msgpack/adaptor/int.hpp>
#include <msgpack/adaptor/nil.hpp>
#include <msgpack/adaptor/string.hpp>
#include <msgpack/object.hpp>
#include <msgpack/pack.hpp>
#include <msgpack/unpack.hpp>
#include <string>
#include <type_traits>
#include <vector>

namespace adm {
namespace {

using Kind = FieldKind;

// G3：complex128 在 x86 上是 interleaved re/im 的 16 字节（alignof 8），与 wire 约定一致。
static_assert(sizeof(double) == 8 && alignof(double) == 8);
static_assert(sizeof(std::complex<double>) == 16 && alignof(std::complex<double>) == 8);
static_assert(std::is_trivially_copyable_v<std::complex<double>>);

[[noreturn]] void reject(const std::string& reason) {
    throw RpcProtocolError(reason);
}

std::size_t dtype_size(std::uint8_t code) {
    switch (code) {
    case DTYPE_FLOAT64:
        return 8;
    case DTYPE_COMPLEX128:
        return 16;
    case DTYPE_INT32:
        return 4;
    case DTYPE_INT64:
        return 8;
    case DTYPE_UINT8:
    case DTYPE_BOOL:
        return 1;
    default:
        reject("未知 dtype_code " + std::to_string(code));
    }
}

std::uint64_t checked_product(const std::vector<std::uint64_t>& shape) {
    std::uint64_t product = 1;
    for (const std::uint64_t dim : shape) {
        if (dim == 0) {
            return 0;
        }
        if (product > std::numeric_limits<std::uint64_t>::max() / dim) {
            reject("数组元素数溢出 u64");
        }
        product *= dim;
    }
    return product;
}

std::uint64_t checked_bytes(std::uint64_t count, std::size_t element) {
    if (element == 0 || count > std::numeric_limits<std::uint64_t>::max() / element ||
        count * element > std::numeric_limits<std::size_t>::max()) {
        reject("数组 raw 字节数溢出 size_t");
    }
    return count * element;
}

// ---- msgpack 桥：Stream 直接追加到 std::vector（零中间缓冲）-------------------------
// msgpack 只承载 payload 容器；帧/op/None/错误协议仍在 frame.cpp / 本文件手写（增补 A1）。
struct RpcStream {
    std::vector<std::uint8_t>* output = nullptr;
    void write(const char* data, std::size_t count) {
        const auto* first = reinterpret_cast<const std::uint8_t*>(data);
        output->insert(output->end(), first, first + count);
    }
};

using Packer = msgpack::packer<RpcStream>;

// msgpack-c 6.1.0 的 `pack_float`/`pack_double` 会把**整数值浮点**压成最小宽度整数
// （v1/pack.hpp 里 `d == double(uint64_t(d))` 分支走 `pack_imp_uint64`），而 Python
// msgpack 恒写 0xcb + float64 ⇒ 直接 `packer.pack(double)` 会破坏逐字节镜像
// （golden 门实测：volume=512.0 被压成 `cd 02 00`）。故 F64 字段绕开 adaptor，
// 用 frame.h 的显式 LE 原语自己写 `0xcb` + 8 字节。两侧必须都恒写 float64。
struct Encoder {
    RpcStream stream;
    Packer packer;
    explicit Encoder(std::vector<std::uint8_t>& output) : stream{&output}, packer(stream) {}
};

// 注意两层字节序不同：msgpack **自身**的多字节标量是大端（规范：0xcb 后跟 big-endian
// float64），而数组块 ext **体内部**的 raw 是本仓库约定的小端（卡 §C，见 write_elements）。
void append_float64(Encoder& encoder, double value) {
    const std::uint64_t pattern = std::bit_cast<std::uint64_t>(value);
    std::vector<std::uint8_t>& output = *encoder.stream.output;
    output.push_back(0xCBu); // msgpack float64 标记
    for (int shift = 56; shift >= 0; shift -= 8) {
        output.push_back(static_cast<std::uint8_t>(pattern >> shift));
    }
}

// 解包上限（先校验后分配，防病态 count 触发大分配）：数组只可能是 op 字段表 / ragged /
// 批量序列（≤ MAX_RAGGED_ITEMS / MAX_SEQUENCE_ITEMS 项）；**禁 map**（增补 A1：per-op payload
// 用定序 array）；嵌套深度只需 3（op array → sequence array → item array），留余量 4。
// bin 上限：wave-17 的 SEQUENCE/RESULTS 字段以 msgpack bin 承载逐项子 payload / 子回复字节，
// 与 str/ext 同设 4 GiB（真正的前置约束是帧 cap，默认 1 GiB）；先校验后分配。
// msgpack::unpack_limit 的构造函数非 constexpr（msgpack-c 6.1.0），故在调用点就地构造，
// 不落成命名空间作用域常量（否则触发 RULES §3 的全局/常量命名分歧）。
msgpack::unpack_limit payload_limit() {
    return msgpack::unpack_limit(MAX_RAGGED_ITEMS, 0, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 4);
}

msgpack::object_handle unpack_one(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    if (offset >= bytes.size()) {
        reject("payload 截断：偏移 " + std::to_string(offset) + " 处无可解字节");
    }
    std::size_t cursor = offset;
    try {
        msgpack::object_handle handle =
            msgpack::unpack(reinterpret_cast<const char*>(bytes.data()), bytes.size(), cursor,
                            nullptr, nullptr, payload_limit());
        offset = cursor;
        return handle;
    } catch (const RpcProtocolError&) {
        throw;
    } catch (const std::exception& error) {
        reject(std::string("msgpack 解析失败：") + error.what());
    }
}

const char* describe_type(msgpack::type::object_type type) {
    switch (type) {
    case msgpack::type::NIL:
        return "nil";
    case msgpack::type::FLOAT32:
        return "float32";
    case msgpack::type::FLOAT64:
        return "float64";
    case msgpack::type::STR:
        return "str";
    case msgpack::type::BIN:
        return "bin";
    case msgpack::type::ARRAY:
        return "array";
    case msgpack::type::MAP:
        return "map";
    case msgpack::type::EXT:
        return "ext";
    case msgpack::type::POSITIVE_INTEGER:
        return "positive integer";
    case msgpack::type::NEGATIVE_INTEGER:
        return "negative integer";
    default:
        return "未知类型";
    }
}

// ---- 数组块：主机序 raw ↔ wire 显式小端 ------------------------------------------
void write_elements(std::vector<std::uint8_t>& output, const ArrayBlock& block, std::size_t count) {
    const std::uint8_t* native = block.data.data();
    for (std::size_t index = 0; index < count; ++index) {
        switch (block.dtype_code) {
        case DTYPE_FLOAT64: {
            double value = 0.0;
            std::memcpy(&value, native + index * 8, 8);
            write_float64(output, value);
            break;
        }
        case DTYPE_COMPLEX128: {
            std::complex<double> value;
            std::memcpy(&value, native + index * 16, 16);
            write_float64(output, value.real());
            write_float64(output, value.imag());
            break;
        }
        case DTYPE_INT32: {
            std::int32_t value = 0;
            std::memcpy(&value, native + index * 4, 4);
            write_uint32(output, std::bit_cast<std::uint32_t>(value));
            break;
        }
        case DTYPE_INT64: {
            std::int64_t value = 0;
            std::memcpy(&value, native + index * 8, 8);
            write_uint64(output, std::bit_cast<std::uint64_t>(value));
            break;
        }
        default:
            output.push_back(native[index]);
            break;
        }
    }
}

void read_elements(std::span<const std::uint8_t> body, std::size_t& offset, ArrayBlock& block,
                   std::size_t count) {
    std::uint8_t* native = block.data.data();
    for (std::size_t index = 0; index < count; ++index) {
        switch (block.dtype_code) {
        case DTYPE_FLOAT64: {
            const double value = read_float64(body, offset);
            std::memcpy(native + index * 8, &value, 8);
            break;
        }
        case DTYPE_COMPLEX128: {
            const double real = read_float64(body, offset);
            const double imaginary = read_float64(body, offset);
            const std::complex<double> value(real, imaginary);
            std::memcpy(native + index * 16, &value, 16);
            break;
        }
        case DTYPE_INT32: {
            const std::int32_t value = std::bit_cast<std::int32_t>(read_uint32(body, offset));
            std::memcpy(native + index * 4, &value, 4);
            break;
        }
        case DTYPE_INT64: {
            const std::int64_t value = std::bit_cast<std::int64_t>(read_uint64(body, offset));
            std::memcpy(native + index * 8, &value, 8);
            break;
        }
        default:
            native[index] = read_uint8(body, offset);
            break;
        }
    }
}

void require_block_shape(const ArrayBlock& block) {
    if (block.flags != ARRAY_FLAG_CONTIGUOUS) {
        reject("数组必须 C 连续（flags 只能为 1）");
    }
    if (block.shape.size() > MAX_ARRAY_DEPTH) {
        reject("数组维数超过上限 " + std::to_string(MAX_ARRAY_DEPTH));
    }
}

// ext type 0x01 载荷：[u8 dtype][u8 depth][u8 flags][u8 reserved][u64 shape×depth][raw LE]。
std::vector<std::uint8_t> array_body(const ArrayBlock& block) {
    require_block_shape(block);
    const std::size_t element = dtype_size(block.dtype_code);
    const std::uint64_t count = checked_product(block.shape);
    const std::uint64_t declared_bytes = checked_bytes(count, element);
    if (block.data.size() != declared_bytes) {
        reject("数组 raw 字节数（" + std::to_string(block.data.size()) + "）与 dtype/shape（" +
               std::to_string(declared_bytes) + "）不符");
    }
    std::vector<std::uint8_t> body;
    body.reserve(ARRAY_HEADER_BYTES + 8 * block.shape.size() +
                 static_cast<std::size_t>(declared_bytes));
    write_uint8(body, block.dtype_code);
    write_uint8(body, static_cast<std::uint8_t>(block.shape.size()));
    write_uint8(body, block.flags);
    write_uint8(body, 0);
    for (const std::uint64_t dim : block.shape) {
        write_uint64(body, dim);
    }
    write_elements(body, block, static_cast<std::size_t>(count));
    return body;
}

ArrayBlock parse_array_body(std::span<const std::uint8_t> body) {
    if (body.size() < ARRAY_HEADER_BYTES) {
        reject("数组块 ext 载荷不足 " + std::to_string(ARRAY_HEADER_BYTES) + " 字节表头");
    }
    std::size_t offset = 0;
    ArrayBlock block;
    block.dtype_code = read_uint8(body, offset);
    const std::size_t element = dtype_size(block.dtype_code);
    const std::uint8_t depth = read_uint8(body, offset);
    if (depth > MAX_ARRAY_DEPTH) {
        reject("数组维数 " + std::to_string(depth) + " 超过上限 " +
               std::to_string(MAX_ARRAY_DEPTH));
    }
    block.flags = read_uint8(body, offset);
    require_block_shape(block);
    const std::uint8_t reserved = read_uint8(body, offset);
    if (reserved != 0) {
        reject("数组块描述符 reserved 必须为 0");
    }
    if (body.size() - offset < 8ull * depth) {
        reject("数组块 shape 截断");
    }
    block.shape.resize(depth);
    for (std::uint8_t index = 0; index < depth; ++index) {
        block.shape[index] = read_uint64(body, offset);
    }
    const std::uint64_t count = checked_product(block.shape);
    const std::uint64_t declared_bytes = checked_bytes(count, element);
    // 先按声明算字节数并比对**剩余**载荷（精确相等），通过后才分配（防 OOM）。
    if (body.size() - offset != declared_bytes) {
        reject("数组块 raw 字节数不符：声明 " + std::to_string(declared_bytes) + " 字节，载荷剩 " +
               std::to_string(body.size() - offset));
    }
    block.data.resize(static_cast<std::size_t>(declared_bytes));
    read_elements(body, offset, block, static_cast<std::size_t>(count));
    return block;
}

std::span<const std::uint8_t> ext_body(const msgpack::object& object, const char* what) {
    if (object.type != msgpack::type::EXT) {
        reject(std::string(what) + " 需要 msgpack ext，收到 " + describe_type(object.type));
    }
    if (object.via.ext.type() != EXT_TYPE_ARRAY) {
        reject(std::string(what) + " 的 ext type " +
               std::to_string(static_cast<int>(object.via.ext.type())) + " 未登记");
    }
    return std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(object.via.ext.data()), object.via.ext.size);
}

void write_ext_block(Encoder& encoder, const ArrayBlock& block) {
    const std::vector<std::uint8_t> body = array_body(block);
    if (body.size() > 0xFFFFFFFFu) {
        reject("数组块 ext 载荷超过 msgpack ext32 上限");
    }
    encoder.packer.pack_ext(body.size(), EXT_TYPE_ARRAY);
    encoder.packer.pack_ext_body(reinterpret_cast<const char*>(body.data()),
                                 static_cast<std::uint32_t>(body.size()));
}

void write_text_block(Encoder& encoder, std::string_view text) {
    if (text.size() > 0xFFFFFFFFu) {
        reject("字符串超过 msgpack str32 上限");
    }
    encoder.packer.pack_str(static_cast<std::uint32_t>(text.size()));
    encoder.packer.pack_str_body(text.data(), static_cast<std::uint32_t>(text.size()));
}

ArrayBlock object_array(const msgpack::object& object, const char* what) {
    return parse_array_body(ext_body(object, what));
}

std::string object_string(const msgpack::object& object, const char* what) {
    if (object.type != msgpack::type::STR) {
        reject(std::string(what) + " 需要 msgpack str，收到 " + describe_type(object.type));
    }
    return std::string(object.via.str.ptr, object.via.str.size);
}

// ---- 标量编解码（msgpack 原生整数/浮点/str；最小宽度规则两侧一致 ⇒ 逐字节一致） -------
std::int64_t require_integer_range(std::int64_t value, std::int64_t minimum, std::int64_t maximum,
                                   const char* what) {
    if (value < minimum || value > maximum) {
        reject(std::string(what) + " 超出表示范围（" + std::to_string(value) + "）");
    }
    return value;
}

std::int64_t read_unsigned(const msgpack::object& object, std::uint64_t maximum, const char* what) {
    if (object.type != msgpack::type::POSITIVE_INTEGER) {
        reject(std::string(what) + " 需要非负 msgpack 整数，收到 " + describe_type(object.type));
    }
    if (object.via.u64 > maximum) {
        reject(std::string(what) + " 超出上限 " + std::to_string(maximum));
    }
    return static_cast<std::int64_t>(object.via.u64);
}

std::int64_t read_integer(const msgpack::object& object, std::int64_t minimum, std::int64_t maximum,
                          const char* what) {
    if (object.type == msgpack::type::POSITIVE_INTEGER) {
        if (object.via.u64 > static_cast<std::uint64_t>(maximum)) {
            reject(std::string(what) + " 超出上限 " + std::to_string(maximum));
        }
        return static_cast<std::int64_t>(object.via.u64);
    }
    if (object.type != msgpack::type::NEGATIVE_INTEGER) {
        reject(std::string(what) + " 需要 msgpack 整数，收到 " + describe_type(object.type));
    }
    if (object.via.i64 < minimum) {
        reject(std::string(what) + " 低于下限 " + std::to_string(minimum));
    }
    return object.via.i64;
}

double read_float64_object(const msgpack::object& object, const char* what) {
    if (object.type != msgpack::type::FLOAT64) {
        reject(std::string(what) + " 需要 msgpack float64，收到 " + describe_type(object.type));
    }
    return object.via.f64;
}

// ---- SEQUENCE / RESULTS 字段（wave-17 批量序列；与 Python 序列编解码逐字节镜像）----------
std::vector<std::uint8_t> object_bytes(const msgpack::object& object, const char* what) {
    if (object.type != msgpack::type::BIN) {
        reject(std::string(what) + " 需要 msgpack bin，收到 " + describe_type(object.type));
    }
    if (object.via.bin.size == 0) {
        return {};
    }
    const auto* first = reinterpret_cast<const std::uint8_t*>(object.via.bin.ptr);
    return std::vector<std::uint8_t>(first, first + object.via.bin.size);
}

void write_bytes(Encoder& encoder, const std::vector<std::uint8_t>& value) {
    if (value.size() > 0xFFFFFFFFu) {
        reject("序列字节块超过 msgpack bin32 上限");
    }
    encoder.packer.pack_bin(static_cast<std::uint32_t>(value.size()));
    if (value.empty()) {
        return;
    }
    encoder.packer.pack_bin_body(reinterpret_cast<const char*>(value.data()),
                                 static_cast<std::uint32_t>(value.size()));
}

void write_sequence_field(Encoder& encoder, const FieldValue& value) {
    if (value.codes.size() != value.blobs.size()) {
        reject("SEQUENCE 字段的 op 码与 payload 数量不符");
    }
    if (value.codes.size() > MAX_SEQUENCE_ITEMS) {
        reject("SEQUENCE 项数超过上限 " + std::to_string(MAX_SEQUENCE_ITEMS));
    }
    encoder.packer.pack_array(static_cast<std::uint32_t>(value.codes.size()));
    for (std::size_t index = 0; index < value.codes.size(); ++index) {
        encoder.packer.pack_array(2);
        encoder.packer.pack(static_cast<std::uint32_t>(value.codes[index]));
        write_bytes(encoder, value.blobs[index]);
    }
}

FieldValue read_sequence_field(const msgpack::object& object) {
    if (object.type != msgpack::type::ARRAY) {
        reject(std::string("SEQUENCE 字段需要 msgpack array，收到 ") +
               describe_type(object.type));
    }
    if (object.via.array.size > MAX_SEQUENCE_ITEMS) {
        reject("SEQUENCE 项数超过上限 " + std::to_string(MAX_SEQUENCE_ITEMS));
    }
    FieldValue value;
    value.kind = Kind::SEQUENCE;
    value.codes.reserve(object.via.array.size);
    value.blobs.reserve(object.via.array.size);
    for (std::uint32_t index = 0; index < object.via.array.size; ++index) {
        const msgpack::object& item = object.via.array.ptr[index];
        if (item.type != msgpack::type::ARRAY || item.via.array.size != 2) {
            reject("SEQUENCE 项需要 [op, payload] 两元素 msgpack array");
        }
        const std::int64_t child_op =
            read_unsigned(item.via.array.ptr[0], 0xFFFFFFFFu, "序列子 op");
        value.codes.push_back(static_cast<std::uint32_t>(child_op));
        value.blobs.push_back(object_bytes(item.via.array.ptr[1], "序列子 payload"));
    }
    return value;
}

void write_results_field(Encoder& encoder, const FieldValue& value) {
    if (value.blobs.size() > MAX_SEQUENCE_ITEMS) {
        reject("RESULTS 项数超过上限 " + std::to_string(MAX_SEQUENCE_ITEMS));
    }
    encoder.packer.pack_array(static_cast<std::uint32_t>(value.blobs.size()));
    for (const std::vector<std::uint8_t>& entry : value.blobs) {
        write_bytes(encoder, entry);
    }
}

FieldValue read_results_field(const msgpack::object& object) {
    if (object.type != msgpack::type::ARRAY) {
        reject(std::string("RESULTS 字段需要 msgpack array，收到 ") + describe_type(object.type));
    }
    if (object.via.array.size > MAX_SEQUENCE_ITEMS) {
        reject("RESULTS 项数超过上限 " + std::to_string(MAX_SEQUENCE_ITEMS));
    }
    FieldValue value;
    value.kind = Kind::RESULTS;
    value.blobs.reserve(object.via.array.size);
    for (std::uint32_t index = 0; index < object.via.array.size; ++index) {
        value.blobs.push_back(object_bytes(object.via.array.ptr[index], "RESULTS 项"));
    }
    return value;
}

// ---- per-op 字段编解码 ------------------------------------------------------------
void write_field(Encoder& encoder, Kind kind, const FieldValue& value) {
    switch (kind) {
    case Kind::U16:
        encoder.packer.pack(static_cast<std::uint16_t>(
            require_integer_range(value.integer, 0, 0xFFFF, "u16 字段")));
        break;
    case Kind::U32:
        encoder.packer.pack(static_cast<std::uint32_t>(
            require_integer_range(value.integer, 0, 0xFFFFFFFFll, "u32 字段")));
        break;
    case Kind::U64:
        encoder.packer.pack(static_cast<std::uint64_t>(
            require_integer_range(value.integer, 0, std::numeric_limits<std::int64_t>::max(),
                                  "u64 字段（codec 只承载 ≤2^63-1）")));
        break;
    case Kind::I32:
        encoder.packer.pack(static_cast<std::int32_t>(
            require_integer_range(value.integer, std::numeric_limits<std::int32_t>::min(),
                                  std::numeric_limits<std::int32_t>::max(), "i32 字段")));
        break;
    case Kind::F64:
        append_float64(encoder, value.real);
        break;
    case Kind::STRING:
        write_text_block(encoder, value.text);
        break;
    case Kind::ARRAY:
        write_ext_block(encoder, value.array);
        break;
    case Kind::OPTIONAL_ARRAY:
        if (value.present) {
            write_ext_block(encoder, value.array);
        } else {
            encoder.packer.pack_nil();
        }
        break;
    case Kind::RAGGED:
        if (value.items.size() > MAX_RAGGED_ITEMS) {
            reject("ragged 项数超过上限 " + std::to_string(MAX_RAGGED_ITEMS));
        }
        encoder.packer.pack_array(static_cast<std::uint32_t>(value.items.size()));
        for (const ArrayBlock& item : value.items) {
            write_ext_block(encoder, item);
        }
        break;
    case Kind::SEQUENCE:
        write_sequence_field(encoder, value);
        break;
    case Kind::RESULTS:
        write_results_field(encoder, value);
        break;
    }
}

FieldValue read_field(const msgpack::object& object, Kind kind) {
    FieldValue value;
    value.kind = kind;
    switch (kind) {
    case Kind::U16:
        value.integer = read_unsigned(object, 0xFFFF, "u16 字段");
        break;
    case Kind::U32:
        value.integer = read_unsigned(object, 0xFFFFFFFFu, "u32 字段");
        break;
    case Kind::U64:
        value.integer = read_unsigned(
            object, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
            "u64 字段（codec 只承载 ≤2^63-1）");
        break;
    case Kind::I32:
        value.integer = read_integer(object, std::numeric_limits<std::int32_t>::min(),
                                     std::numeric_limits<std::int32_t>::max(), "i32 字段");
        break;
    case Kind::F64:
        value.real = read_float64_object(object, "f64 字段");
        break;
    case Kind::STRING:
        value.text = object_string(object, "str 字段");
        break;
    case Kind::ARRAY:
        value.array = object_array(object, "array 字段");
        break;
    case Kind::OPTIONAL_ARRAY:
        value.present = object.type != msgpack::type::NIL;
        if (value.present) {
            value.array = object_array(object, "optional_array 字段");
        }
        break;
    case Kind::RAGGED: {
        if (object.type != msgpack::type::ARRAY) {
            reject(std::string("ragged 字段需要 msgpack array，收到 ") +
                   describe_type(object.type));
        }
        if (object.via.array.size > MAX_RAGGED_ITEMS) {
            reject("ragged 项数超过上限 " + std::to_string(MAX_RAGGED_ITEMS));
        }
        value.items.reserve(object.via.array.size);
        for (std::uint32_t index = 0; index < object.via.array.size; ++index) {
            value.items.push_back(object_array(object.via.array.ptr[index], "ragged 项"));
        }
        break;
    }
    case Kind::SEQUENCE:
        return read_sequence_field(object);
    case Kind::RESULTS:
        return read_results_field(object);
    }
    return value;
}

constexpr std::array<Kind, 0> NO_FIELDS{};
constexpr std::array<Kind, 3> HELLO_REQUEST{Kind::U32, Kind::U32, Kind::U16};
constexpr std::array<Kind, 4> HELLO_ACK_FIELDS{Kind::U32, Kind::U32, Kind::U32, Kind::STRING};
constexpr std::array<Kind, 1> PING_FIELDS{Kind::U64};
constexpr std::array<Kind, 1> PONG_FIELDS{Kind::U64};
constexpr std::array<Kind, 1> INIT_REQUEST{Kind::U32};
constexpr std::array<Kind, 3> SETUP_REQUEST{Kind::ARRAY, Kind::F64, Kind::ARRAY};
constexpr std::array<Kind, 2> PREPARE_EIGENSOLVE_REQUEST{Kind::U32, Kind::U32};
constexpr std::array<Kind, 2> PREPARE_KB_REQUEST{Kind::ARRAY, Kind::U32};
constexpr std::array<Kind, 6> PREPARE_FORCES_REQUEST{Kind::U32,   Kind::RAGGED, Kind::RAGGED,
                                                     Kind::ARRAY, Kind::ARRAY,  Kind::F64};
constexpr std::array<Kind, 7> EIGENSOLVE_REQUEST{Kind::U32, Kind::U32, Kind::F64,
                                                 Kind::U32, Kind::U32, Kind::U32, Kind::F64};
constexpr std::array<Kind, 3> EIGENSOLVE_REPLY{Kind::ARRAY, Kind::U64, Kind::ARRAY};
constexpr std::array<Kind, 3> HPSI_REQUEST{Kind::U32, Kind::OPTIONAL_ARRAY, Kind::OPTIONAL_ARRAY};
//: wave-39/W2-B：盒 Hψ 与盒 eigensolve（纯追加，wire 不 bump RPC_VERSION）。
constexpr std::array<Kind, 6> BOX_HPSI_REQUEST{Kind::U32, Kind::OPTIONAL_ARRAY, Kind::U32,
                                               Kind::ARRAY, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 11> BOX_EIGENSOLVE_REQUEST{Kind::U32, Kind::U32, Kind::F64, Kind::U32,
                                                      Kind::U32, Kind::U32, Kind::F64, Kind::U32,
                                                      Kind::ARRAY, Kind::ARRAY, Kind::ARRAY};
//: wave-39/W3-B1：H_box 属主域 10 槽统计（reset_flag u32 → int64 ARRAY[10]）。
constexpr std::array<Kind, 1> BOX_DOMAIN_STATS_REQUEST{Kind::U32};
constexpr std::array<Kind, 1> BOX_DOMAIN_STATS_REPLY{Kind::ARRAY};
//: wave-39/W3-C：盒能量 server 标量归约（尾部纯追加 n_rows u32 + temp_wfc_rows OPTIONAL_ARRAY）。
constexpr std::array<Kind, 8> BOX_ENERGY_REQUEST{
    Kind::U32, Kind::U32, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::U32,
    Kind::OPTIONAL_ARRAY};
constexpr std::array<Kind, 1> BOX_ENERGY_REPLY{Kind::ARRAY};
//: wave-39/W4-2（ADR-0085 D4）：盒自洽力 server 计算（尾部纯追加 n_rows + temp_wfc_rows）。
constexpr std::array<Kind, 9> BOX_FORCES_REQUEST{
    Kind::U32, Kind::U32, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::F64,
    Kind::U32, Kind::OPTIONAL_ARRAY};
constexpr std::array<Kind, 1> BOX_FORCES_REPLY{Kind::ARRAY};
//: wave-39/W5（ADR-0085 D5）：盒应力三成分（尾部纯追加 n_rows + temp_wfc_rows）。
constexpr std::array<Kind, 8> BOX_STRESS_REQUEST{
    Kind::U32, Kind::U32, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::U32,
    Kind::OPTIONAL_ARRAY};
constexpr std::array<Kind, 1> BOX_STRESS_REPLY{Kind::ARRAY};
//: wave-39/W6-3a：G-C 通用二次型收缩（replicated 全量输入）与 G-D 通用形式因子力/能。
constexpr std::array<Kind, 10> QUADRATIC_CONTRACT_REQUEST{
    Kind::U32, Kind::U32, Kind::U32, Kind::F64, Kind::ARRAY,
    Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 1> QUADRATIC_CONTRACT_REPLY{Kind::ARRAY};
constexpr std::array<Kind, 7> FIELD_FORM_FACTOR_REQUEST{
    Kind::U32, Kind::F64, Kind::F64, Kind::ARRAY,
    Kind::ARRAY, Kind::ARRAY, Kind::OPTIONAL_ARRAY};
constexpr std::array<Kind, 1> FIELD_FORM_FACTOR_REPLY{Kind::ARRAY};
//: wave-39/W6-3b（ADR-0085 A3.3 G-A / G-B）：通用点集紧凑 stencil 与径向基表。
constexpr std::array<Kind, 3> POINT_STENCIL_STORE_REQUEST{Kind::U32, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 1> POINT_STENCIL_STORE_REPLY{Kind::U64};
constexpr std::array<Kind, 4> POINT_STENCIL_GATHER_REQUEST{
    Kind::U64, Kind::U32, Kind::U32, Kind::ARRAY};
constexpr std::array<Kind, 1> POINT_STENCIL_GATHER_REPLY{Kind::ARRAY};
constexpr std::array<Kind, 5> POINT_STENCIL_SCATTER_REQUEST{
    Kind::U64, Kind::U32, Kind::U32, Kind::F64, Kind::ARRAY};
constexpr std::array<Kind, 1> POINT_STENCIL_SCATTER_REPLY{Kind::ARRAY};
constexpr std::array<Kind, 9> RADIAL_BASIS_TABLE_REQUEST{
    Kind::U32, Kind::U32, Kind::U32, Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::F64,
    Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 1> RADIAL_BASIS_TABLE_REPLY{Kind::ARRAY};
constexpr std::array<Kind, 2> RAYLEIGH_RITZ_REQUEST{Kind::U32, Kind::U32};
constexpr std::array<Kind, 3> RAYLEIGH_RITZ_REPLY{Kind::ARRAY, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 1> ACCEPT_WFC_REQUEST{Kind::U32};
constexpr std::array<Kind, 3> RHO_FROM_WFC_REQUEST{Kind::U32, Kind::OPTIONAL_ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 2> GRID_TO_G_REQUEST{Kind::OPTIONAL_ARRAY, Kind::OPTIONAL_ARRAY};
constexpr std::array<Kind, 2> G_TO_GRID_REQUEST{Kind::OPTIONAL_ARRAY, Kind::OPTIONAL_ARRAY};
constexpr std::array<Kind, 6> FORCES_REQUEST{Kind::ARRAY,  Kind::RAGGED, Kind::ARRAY,
                                             Kind::RAGGED, Kind::ARRAY,  Kind::F64};
constexpr std::array<Kind, 1> FORCES_REPLY{Kind::ARRAY};
constexpr std::array<Kind, 2> PREPARE_STRESS_REQUEST{Kind::F64, Kind::U32};
//: 25e-1a：pwproj 备料 `[natom, angular ragged, radial_indices ragged, radial_sizes ragged]`；
//: KB 列序置换表备料 `[columns int32 ARRAY]`；KB 序 P 驻留算 `[ik]`。
constexpr std::array<Kind, 4> PREPARE_PWPROJ_REQUEST{Kind::U32, Kind::RAGGED, Kind::RAGGED,
                                                     Kind::RAGGED};
constexpr std::array<Kind, 1> PREPARE_KB_PWPROJ_REQUEST{Kind::ARRAY};
//: wave-18/B1：mask 径向表备料 `[nspecies u32, ragged mask_sizes]`（每项 1 元素 int32）。
constexpr std::array<Kind, 2> PREPARE_MASK_RADIAL_REQUEST{Kind::U32, Kind::RAGGED};
//: wave-21/E3：小盒几何槽备料；wave-22/B5-del 缩 schema 为 `[nbox u32, box_grid_offsets int64
//: array]`（盒自有格点 prod(n_a) 前缀和；旧全局子集几何的 offsets/nimage 两槽随四场退役删去；
//: 不 bump `RPC_VERSION`）。
constexpr std::array<Kind, 2> PREPARE_BOXES_REQUEST{Kind::U32, Kind::ARRAY};
//: wave-21/E4：球格点求积表备料 `[points f64 array, weights f64 array]`（互守 SETUP）。
constexpr std::array<Kind, 2> PREPARE_BOX_SPHERICAL_REQUEST{Kind::ARRAY, Kind::ARRAY};
//: wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表备料
//: `[box_species int32 array, rc_by_species f64 array, spherical_offsets int64 array,
//:   mask_nodes f64 ragged, mask_values f64 ragged, s1_key u64, s2_key u64, eta f64,
//:   beta_support_radii f64 array]`；回复 = 两个 u64
//: 计量（S1 样条构造计数，S2 表重建计数）。wire 纯追加、不 bump `RPC_VERSION`。
//: wave-38/RS-C1a：尾部追加 `beta_support_radii`（逐通道 r_0 = UPF PP_BETA cutoff_radius）。
//: ADR-0085 D4/D8：尾部再追加 `box_points` f64 array（(Σnb,3) 固定盒点）+ `box_refine`
//: u64（显式公度加密整数 s）+ `box_anchor_centers` f64 array（(nbox,3) 球固定锚中心）。
constexpr std::array<Kind, 12> PREPARE_BOX_CACHE_REQUEST{
    Kind::ARRAY, Kind::ARRAY, Kind::ARRAY, Kind::RAGGED, Kind::RAGGED,
    Kind::U64,   Kind::U64,   Kind::F64,   Kind::ARRAY,  Kind::ARRAY,
    Kind::U64,   Kind::ARRAY};
constexpr std::array<Kind, 2> PREPARE_BOX_CACHE_REPLY{Kind::U64, Kind::U64};
//: wave-22/B2b（ADR-0064 D6.4/D6.5）：vloc_lr_g 构建 → `[build_count u64]`；
//: U1 收尾：尾部纯追加 method/参数/local_nodes/local_values ragged（共 11 字段）；
//: psinkr 惰性 ensure `[ik u32, iband u32, wfc_version u64]` → `[ifft_count u64]`。
//: wire 纯追加、不 bump `RPC_VERSION`。
constexpr std::array<Kind, 14> PREPARE_VLOC_LR_REQUEST{
    Kind::U64,    Kind::U32,    Kind::F64,    Kind::F64,   Kind::F64,
    Kind::F64,    Kind::F64,    Kind::U32,    Kind::ARRAY, Kind::RAGGED,
    Kind::RAGGED, Kind::ARRAY,  Kind::RAGGED, Kind::RAGGED};
constexpr std::array<Kind, 1> PREPARE_VLOC_LR_REPLY{Kind::U64};
//: U1 收尾：逐物种 v_sr 径向小表显式读回 `[kappa u32]` →
//: `[nodes f64 ARRAY, values f64 ARRAY, cutoff_radius f64]`。
constexpr std::array<Kind, 1> VLOC_SR_RADIAL_TABLES_REQUEST{Kind::U32};
constexpr std::array<Kind, 3> VLOC_SR_RADIAL_TABLES_REPLY{
    Kind::ARRAY, Kind::ARRAY, Kind::F64};
//: wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 句柄备料。
//: BOX_FFT `[key u64]` → `[plan_build_count u64, plan_bytes u64]`；
//: BOX_SPECTRAL `[kernel_width u32, key u64]` → `[window_build_count u64, window_bytes u64,
//: plan_bytes u64, padded_shapes int64 (nbox,3) ARRAY]`。wire 纯追加、不 bump `RPC_VERSION`。
constexpr std::array<Kind, 1> PREPARE_BOX_FFT_REQUEST{Kind::U64};
constexpr std::array<Kind, 2> PREPARE_BOX_FFT_REPLY{Kind::U64, Kind::U64};
constexpr std::array<Kind, 2> PREPARE_BOX_SPECTRAL_REQUEST{Kind::U32, Kind::U64};
constexpr std::array<Kind, 4> PREPARE_BOX_SPECTRAL_REPLY{Kind::U64, Kind::U64, Kind::U64,
                                                         Kind::ARRAY};
constexpr std::array<Kind, 3> PSINKR_REQUEST{Kind::U32, Kind::U32, Kind::U64};
constexpr std::array<Kind, 1> PSINKR_REPLY{Kind::U64};
//: wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划下推
//: `[nrank u32, nbox u32, positions_key u64, declaration_key u64, owned_ranges int64 array,
//:   route int64 array]` → `[build_count u64]`。wire 纯追加、不 bump `RPC_VERSION`。
constexpr std::array<Kind, 6> PREPARE_BOX_RANK_REQUEST{Kind::U32,   Kind::U32,   Kind::U64,
                                                       Kind::U64,   Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 1> PREPARE_BOX_RANK_REPLY{Kind::U64};
//: wave-18/B1：slab ↔ 小盒交换。两边共享计划字段 `[box_offsets i64, point_owner i32,
//: point_offset i64]`（全局表，逐 rank 同字节）：slab→box 追加 explicit slab 数组，回复逐盒
//: ragged；box→slab 追加逐盒 ragged 场值，回复单个全局 slab 数组。
constexpr std::array<Kind, 4> SLAB_TO_BOX_REQUEST{Kind::ARRAY, Kind::ARRAY, Kind::ARRAY,
                                                  Kind::ARRAY};
constexpr std::array<Kind, 1> SLAB_TO_BOX_REPLY{Kind::RAGGED};
constexpr std::array<Kind, 4> BOX_TO_SLAB_REQUEST{Kind::ARRAY, Kind::ARRAY, Kind::ARRAY,
                                                  Kind::RAGGED};
constexpr std::array<Kind, 1> BOX_TO_SLAB_REPLY{Kind::ARRAY};
constexpr std::array<Kind, 1> KB_FROM_PWPROJ_REQUEST{Kind::U32};
//: wave-21/W5（ADR-0063 D1/D2）：小盒策略 act 的四个 server 核。请求只带 batch 系数（ψ 规模
//: 合法小搬运）与 species_index（O(natom) int32）；回复一个 complex128 ARRAY（叶子结果）。
constexpr std::array<Kind, 2> BOX_VLOC_SR_REQUEST{Kind::U32, Kind::ARRAY};
constexpr std::array<Kind, 1> BOX_VLOC_LR_REQUEST{Kind::U32};
constexpr std::array<Kind, 3> BOX_KB_REQUEST{Kind::U32, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 1> BOX_ACT_REPLY{Kind::ARRAY};
//: 应力七分项：逐 k 两项带 occupation（+非局域的角动量/becp/物种序号），全局五项只带能量标量。
//: 18d（多物种）：④局域/⑦NLCC 与⑤非局域是逐物种项 ⇒ 追加 `kappa`；①②③⑥ 只依赖总密度/逐原子
//: 电荷，payload 不变（单物种位形逐字节同旧帧）。
constexpr std::array<Kind, 2> STRESS_KINETIC_REQUEST{Kind::U32, Kind::ARRAY};
constexpr std::array<Kind, 5> STRESS_NONLOCAL_REQUEST{Kind::U32,    Kind::ARRAY, Kind::ARRAY,
                                                      Kind::ARRAY, Kind::U32};
constexpr std::array<Kind, 1> STRESS_ENERGY_REQUEST{Kind::F64};
constexpr std::array<Kind, 2> STRESS_SPECIES_REQUEST{Kind::F64, Kind::U32};
//: Ewald：`[E_rec, total_charge, 全局 G 球条目数, 全局 pair 条目数]`（本 rank 条目数由
//: server 按 `块切分` 从全局数推出，见 `server/dispatch_hot.cpp`）。
constexpr std::array<Kind, 4> STRESS_EWALD_REQUEST{Kind::F64, Kind::F64, Kind::U64, Kind::U64};
constexpr std::array<Kind, 1> STRESS_REPLY{Kind::ARRAY};
//: 18f：自旋 / GGA 的 XC 应力三项。per-channel 场是显式输入操作数（P>1 = rank 序分段整块，
//: 服务端 scatterv 到本地 slab）：xc_spin = `[E_xc_total, vxc_spin, rho_spin]`（各 2·slab），
//: gga_flux = `[flux, gradient]`（各 3·slab），flux_spin = `[flux, gradient]`（各 6·slab）。
constexpr std::array<Kind, 3> STRESS_XC_SPIN_REQUEST{Kind::F64, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 2> STRESS_GGA_FLUX_REQUEST{Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 2> STRESS_FLUX_SPIN_REQUEST{Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 15> FETCH_METADATA_REPLY{
    Kind::U32, Kind::U32, Kind::U32, Kind::F64, Kind::U32, Kind::U32,   Kind::U32,  Kind::U32,
    Kind::U32, Kind::U64, Kind::U32, Kind::U32, Kind::U32, Kind::ARRAY, Kind::ARRAY};
constexpr std::array<Kind, 2> FETCH_FIELD_REQUEST{Kind::U16, Kind::I32};
constexpr std::array<Kind, 1> FETCH_FIELD_REPLY{Kind::RAGGED};
constexpr std::array<Kind, 3> PUSH_FIELD_REQUEST{Kind::U16, Kind::I32, Kind::RAGGED};
//: wave-17：批量序列请求/回复各 1 个字段（SEQUENCE / RESULTS，见 codec.h 字段编码）。
constexpr std::array<Kind, 1> EXEC_SEQUENCE_REQUEST{Kind::SEQUENCE};
constexpr std::array<Kind, 1> EXEC_SEQUENCE_REPLY{Kind::RESULTS};

struct Schema {
    std::uint32_t op;
    std::span<const Kind> request;
    std::span<const Kind> reply;
};

// ABORT 刻意不在表内（卡 §B2）：rank0→workers 内部广播，不上 socket、无 codec schema。
constexpr Schema SCHEMAS[] = {
    {OP_HELLO, HELLO_REQUEST, NO_FIELDS},
    {OP_HELLO_ACK, HELLO_ACK_FIELDS, NO_FIELDS},
    {OP_PING, PING_FIELDS, NO_FIELDS},
    {OP_PONG, PONG_FIELDS, NO_FIELDS},
    {OP_SHUTDOWN, NO_FIELDS, NO_FIELDS},
    {OP_INIT, INIT_REQUEST, NO_FIELDS},
    {OP_SETUP, SETUP_REQUEST, NO_FIELDS},
    {OP_PREPARE_EIGENSOLVE, PREPARE_EIGENSOLVE_REQUEST, NO_FIELDS},
    {OP_PREPARE_KB, PREPARE_KB_REQUEST, NO_FIELDS},
    {OP_PREPARE_RHO, NO_FIELDS, NO_FIELDS},
    {OP_PREPARE_POTENTIAL, NO_FIELDS, NO_FIELDS},
    {OP_PREPARE_FORCES, PREPARE_FORCES_REQUEST, NO_FIELDS},
    {OP_CLEAN, NO_FIELDS, NO_FIELDS},
    {OP_EIGENSOLVE, EIGENSOLVE_REQUEST, EIGENSOLVE_REPLY},
    {OP_HPSI, HPSI_REQUEST, NO_FIELDS},
    {OP_BOX_HPSI, BOX_HPSI_REQUEST, NO_FIELDS},
    {OP_BOX_EIGENSOLVE, BOX_EIGENSOLVE_REQUEST, EIGENSOLVE_REPLY},
    {OP_BOX_DOMAIN_STATS, BOX_DOMAIN_STATS_REQUEST, BOX_DOMAIN_STATS_REPLY},
    {OP_BOX_ENERGY, BOX_ENERGY_REQUEST, BOX_ENERGY_REPLY},
    {OP_BOX_FORCES, BOX_FORCES_REQUEST, BOX_FORCES_REPLY},
    {OP_BOX_STRESS, BOX_STRESS_REQUEST, BOX_STRESS_REPLY},
    {OP_QUADRATIC_CONTRACT, QUADRATIC_CONTRACT_REQUEST, QUADRATIC_CONTRACT_REPLY},
    {OP_FIELD_FORM_FACTOR, FIELD_FORM_FACTOR_REQUEST, FIELD_FORM_FACTOR_REPLY},
    {OP_POINT_STENCIL_STORE, POINT_STENCIL_STORE_REQUEST, POINT_STENCIL_STORE_REPLY},
    {OP_POINT_STENCIL_GATHER, POINT_STENCIL_GATHER_REQUEST, POINT_STENCIL_GATHER_REPLY},
    {OP_POINT_STENCIL_SCATTER, POINT_STENCIL_SCATTER_REQUEST, POINT_STENCIL_SCATTER_REPLY},
    {OP_RADIAL_BASIS_TABLE, RADIAL_BASIS_TABLE_REQUEST, RADIAL_BASIS_TABLE_REPLY},
    {OP_RAYLEIGH_RITZ, RAYLEIGH_RITZ_REQUEST, RAYLEIGH_RITZ_REPLY},
    {OP_ACCEPT_WFC, ACCEPT_WFC_REQUEST, NO_FIELDS},
    {OP_RHO_FROM_WFC, RHO_FROM_WFC_REQUEST, NO_FIELDS},
    {OP_POTENTIAL_GRID, NO_FIELDS, NO_FIELDS},
    {OP_GRID_TO_G, GRID_TO_G_REQUEST, NO_FIELDS},
    {OP_G_TO_GRID, G_TO_GRID_REQUEST, NO_FIELDS},
    {OP_FORCES, FORCES_REQUEST, FORCES_REPLY},
    {OP_PREPARE_STRESS, PREPARE_STRESS_REQUEST, NO_FIELDS},
    {OP_PREPARE_PWPROJ, PREPARE_PWPROJ_REQUEST, NO_FIELDS},
    {OP_PREPARE_KB_PWPROJ, PREPARE_KB_PWPROJ_REQUEST, NO_FIELDS},
    {OP_PREPARE_MASK_RADIAL, PREPARE_MASK_RADIAL_REQUEST, NO_FIELDS},
    {OP_PREPARE_BOXES, PREPARE_BOXES_REQUEST, NO_FIELDS},
    {OP_PREPARE_BOX_SPHERICAL, PREPARE_BOX_SPHERICAL_REQUEST, NO_FIELDS},
    {OP_PREPARE_BOX_CACHE, PREPARE_BOX_CACHE_REQUEST, PREPARE_BOX_CACHE_REPLY},
    {OP_PREPARE_VLOC_LR, PREPARE_VLOC_LR_REQUEST, PREPARE_VLOC_LR_REPLY},
    {OP_VLOC_SR_TABLES, VLOC_SR_RADIAL_TABLES_REQUEST, VLOC_SR_RADIAL_TABLES_REPLY},
    {OP_PREPARE_BOX_FFT, PREPARE_BOX_FFT_REQUEST, PREPARE_BOX_FFT_REPLY},
    {OP_PREPARE_BOX_SPECTRAL, PREPARE_BOX_SPECTRAL_REQUEST, PREPARE_BOX_SPECTRAL_REPLY},
    {OP_PREPARE_BOX_RANK, PREPARE_BOX_RANK_REQUEST, PREPARE_BOX_RANK_REPLY},
    {OP_PSINKR, PSINKR_REQUEST, PSINKR_REPLY},
    {OP_EXCHANGE_SLAB_TO_BOX, SLAB_TO_BOX_REQUEST, SLAB_TO_BOX_REPLY},
    {OP_EXCHANGE_BOX_TO_SLAB, BOX_TO_SLAB_REQUEST, BOX_TO_SLAB_REPLY},
    {OP_STRESS_KINETIC, STRESS_KINETIC_REQUEST, STRESS_REPLY},
    {OP_STRESS_NONLOCAL, STRESS_NONLOCAL_REQUEST, STRESS_REPLY},
    {OP_STRESS_HARTREE, STRESS_ENERGY_REQUEST, STRESS_REPLY},
    {OP_STRESS_XC, STRESS_ENERGY_REQUEST, STRESS_REPLY},
    {OP_STRESS_LOCAL, STRESS_SPECIES_REQUEST, STRESS_REPLY},
    {OP_STRESS_NLCC, STRESS_SPECIES_REQUEST, STRESS_REPLY},
    {OP_STRESS_EWALD, STRESS_EWALD_REQUEST, STRESS_REPLY},
    {OP_STRESS_XC_SPIN, STRESS_XC_SPIN_REQUEST, STRESS_REPLY},
    {OP_STRESS_GGA_FLUX, STRESS_GGA_FLUX_REQUEST, STRESS_REPLY},
    {OP_STRESS_FLUX_SPIN, STRESS_FLUX_SPIN_REQUEST, STRESS_REPLY},
    {OP_KB_FROM_PWPROJ, KB_FROM_PWPROJ_REQUEST, NO_FIELDS},
    {OP_BOX_VLOC_SR, BOX_VLOC_SR_REQUEST, BOX_ACT_REPLY},
    {OP_BOX_VLOC_LR, BOX_VLOC_LR_REQUEST, BOX_ACT_REPLY},
    {OP_BOX_KB_UNIFORM, BOX_KB_REQUEST, BOX_ACT_REPLY},
    {OP_BOX_KB_SPHERICAL, BOX_KB_REQUEST, BOX_ACT_REPLY},
    {OP_EXEC_SEQUENCE, EXEC_SEQUENCE_REQUEST, EXEC_SEQUENCE_REPLY},
    {OP_FETCH_METADATA, NO_FIELDS, FETCH_METADATA_REPLY},
    {OP_FETCH_FIELD, FETCH_FIELD_REQUEST, FETCH_FIELD_REPLY},
    {OP_PUSH_FIELD, PUSH_FIELD_REQUEST, NO_FIELDS},
};

const Schema* find_schema(std::uint32_t op) {
    for (const Schema& schema : SCHEMAS) {
        if (schema.op == op) {
            return &schema;
        }
    }
    return nullptr;
}

const Schema& require_schema(std::uint32_t op) {
    const Schema* schema = find_schema(op);
    if (schema == nullptr) {
        reject("未知 op 0x" + std::to_string(op));
    }
    return *schema;
}

void write_field_block(Encoder& encoder, std::span<const Kind> schema,
                       std::span<const FieldValue> fields, const char* what) {
    if (fields.size() != schema.size()) {
        reject(std::string(what) + " 字段数不符：schema " + std::to_string(schema.size()) +
               "，收到 " + std::to_string(fields.size()));
    }
    for (std::size_t index = 0; index < schema.size(); ++index) {
        write_field(encoder, schema[index], fields[index]);
    }
}

std::vector<FieldValue> read_fields(std::span<const Kind> schema, const msgpack::object& root,
                                    const char* what) {
    if (root.type != msgpack::type::ARRAY) {
        reject(std::string(what) + " 需要 msgpack array，收到 " + describe_type(root.type));
    }
    if (static_cast<std::size_t>(root.via.array.size) != schema.size()) {
        reject(std::string(what) + " 元素数不符：schema " + std::to_string(schema.size()) +
               "，收到 " + std::to_string(root.via.array.size));
    }
    std::vector<FieldValue> fields;
    fields.reserve(schema.size());
    for (std::size_t index = 0; index < schema.size(); ++index) {
        fields.push_back(read_field(root.via.array.ptr[index], schema[index]));
    }
    return fields;
}

// 解一个完整 msgpack 对象并要求 payload 无尾随字节。
msgpack::object_handle unpack_payload(std::span<const std::uint8_t> payload, const char* what) {
    std::size_t offset = 0;
    msgpack::object_handle handle = unpack_one(payload, offset);
    if (offset != payload.size()) {
        reject(std::string(what) + " 有 " + std::to_string(payload.size() - offset) +
               " 字节尾随数据");
    }
    return handle;
}

void require_uint32(const FieldValue& value, std::uint32_t expected, const char* what) {
    if (value.kind != Kind::U32 || value.integer != static_cast<std::int64_t>(expected)) {
        reject(std::string(what) + " 不符");
    }
}

} // namespace

void write_array(std::vector<std::uint8_t>& output, const ArrayBlock& block) {
    Encoder encoder(output);
    write_ext_block(encoder, block);
}

ArrayBlock read_array(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    const msgpack::object_handle handle = unpack_one(bytes, offset);
    return object_array(handle.get(), "数组块");
}

void write_string(std::vector<std::uint8_t>& output, std::string_view text) {
    Encoder encoder(output);
    write_text_block(encoder, text);
}

std::string read_string(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    const msgpack::object_handle handle = unpack_one(bytes, offset);
    return object_string(handle.get(), "字符串");
}

std::vector<std::uint8_t> encode_sequence(const FieldValue& value) {
    std::vector<std::uint8_t> output;
    Encoder encoder(output);
    write_sequence_field(encoder, value);
    return output;
}

FieldValue decode_sequence(std::span<const std::uint8_t> bytes) {
    const msgpack::object_handle handle = unpack_payload(bytes, "序列");
    return read_sequence_field(handle.get());
}

std::vector<std::uint8_t> encode_sequence_results(const FieldValue& value) {
    std::vector<std::uint8_t> output;
    Encoder encoder(output);
    write_results_field(encoder, value);
    return output;
}

FieldValue decode_sequence_results(std::span<const std::uint8_t> bytes) {
    const msgpack::object_handle handle = unpack_payload(bytes, "序列回复");
    return read_results_field(handle.get());
}

std::vector<std::uint8_t> encode_payload(std::uint32_t op, std::span<const FieldValue> fields) {
    const Schema& schema = require_schema(op);
    if (is_reply_op(op)) {
        reject("encode_payload 只接受请求/控制 op（回复走 encode_reply）");
    }
    std::vector<std::uint8_t> output;
    Encoder encoder(output);
    encoder.packer.pack_array(static_cast<std::uint32_t>(schema.request.size()));
    write_field_block(encoder, schema.request, fields, "payload");
    return output;
}

std::vector<FieldValue> decode_payload(std::uint32_t op, std::span<const std::uint8_t> payload) {
    const Schema& schema = require_schema(op);
    if (is_reply_op(op)) {
        reject("decode_payload 只接受请求/控制 op（回复走 decode_reply）");
    }
    const msgpack::object_handle handle = unpack_payload(payload, "payload");
    return read_fields(schema.request, handle.get(), "payload");
}

std::vector<std::uint8_t> encode_reply(std::uint32_t request_op, std::uint32_t status,
                                       std::span<const FieldValue> fields,
                                       std::string_view message) {
    if (is_reply_op(request_op) || request_op < OP_INIT) {
        reject("encode_reply 只接受生命周期/热点/数据请求 op（控制帧不用回复信封）");
    }
    const Schema& schema = require_schema(request_op);
    std::vector<std::uint8_t> output;
    Encoder encoder(output);
    if (status != 0 && fields.empty()) {
        // 语义拒绝/错误：`[status][message]`（核结果态另有结果字段，不走这一支）。
        encoder.packer.pack_array(2);
        encoder.packer.pack(status);
        write_text_block(encoder, message);
        return output;
    }
    if (!message.empty()) {
        reject("status == 0 或带结果字段的回复不得带 message");
    }
    encoder.packer.pack_array(static_cast<std::uint32_t>(schema.reply.size() + 1));
    encoder.packer.pack(status);
    write_field_block(encoder, schema.reply, fields, "reply");
    return output;
}

std::vector<FieldValue> decode_reply(std::uint32_t request_op,
                                     std::span<const std::uint8_t> payload, std::uint32_t& status,
                                     std::string& message) {
    if (is_reply_op(request_op) || request_op < OP_INIT) {
        reject("decode_reply 只接受生命周期/热点/数据请求 op（控制帧不用回复信封）");
    }
    const Schema& schema = require_schema(request_op);
    const msgpack::object_handle handle = unpack_payload(payload, "回复 payload");
    const msgpack::object& root = handle.get();
    if (root.type != msgpack::type::ARRAY || root.via.array.size == 0) {
        reject("回复 payload 需要非空 msgpack array（首元素 = status）");
    }
    status = static_cast<std::uint32_t>(
        read_unsigned(root.via.array.ptr[0], 0xFFFFFFFFu, "回复 status"));
    message.clear();
    const std::uint32_t width = static_cast<std::uint32_t>(root.via.array.size);
    if (status != 0 && width == 2 &&
        root.via.array.ptr[1].type == msgpack::type::STR) {
        // 错误/拒绝回复：`[status][message]`（无结果字段）。
        message = object_string(root.via.array.ptr[1], "回复 message");
        return {};
    }
    if (width != schema.reply.size() + 1) {
        reject("回复元素数不符：schema " + std::to_string(schema.reply.size()) +
               " + status，收到 " + std::to_string(width));
    }
    std::vector<FieldValue> fields;
    fields.reserve(schema.reply.size());
    for (std::size_t index = 0; index < schema.reply.size(); ++index) {
        fields.push_back(read_field(root.via.array.ptr[index + 1], schema.reply[index]));
    }
    return fields;
}

std::vector<std::uint8_t> encode_error(std::uint32_t status, std::string_view message) {
    if (status == 0) {
        reject("ERROR 控制帧的 status 必须非 0");
    }
    std::vector<std::uint8_t> output;
    Encoder encoder(output);
    encoder.packer.pack_array(2);
    encoder.packer.pack(status);
    write_text_block(encoder, message);
    return output;
}

std::uint32_t decode_error(std::span<const std::uint8_t> payload, std::string& message) {
    const msgpack::object_handle handle = unpack_payload(payload, "ERROR payload");
    const msgpack::object& root = handle.get();
    if (root.type != msgpack::type::ARRAY || root.via.array.size != 2) {
        reject("ERROR payload 必须是 [status][message] 两元素 msgpack array");
    }
    const std::uint32_t status = static_cast<std::uint32_t>(
        read_unsigned(root.via.array.ptr[0], 0xFFFFFFFFu, "ERROR status"));
    message = object_string(root.via.array.ptr[1], "ERROR message");
    return status;
}

void check_hello(std::span<const FieldValue> fields) {
    if (fields.size() != HELLO_REQUEST.size() || fields[0].kind != Kind::U32 ||
        fields[1].kind != Kind::U32 || fields[2].kind != Kind::U16) {
        reject("HELLO payload 形状不符");
    }
    require_uint32(fields[0], RPC_MAGIC, "HELLO magic");
    require_uint32(fields[1], RPC_VERSION, "HELLO protocol_version");
    if (fields[2].integer != RPC_ENDIAN_MARKER) {
        reject("HELLO endian_marker 不符（对端字节序不是 LE）");
    }
}

void check_hello_ack(std::span<const FieldValue> fields) {
    if (fields.size() != HELLO_ACK_FIELDS.size()) {
        reject("HELLO_ACK payload 形状不符");
    }
    require_uint32(fields[0], RPC_VERSION, "HELLO_ACK version");
    if (fields[1].kind != Kind::U32 || fields[1].integer < 1) {
        reject("HELLO_ACK nrank 非法");
    }
    if (fields[2].kind != Kind::U32 ||
        (static_cast<std::uint32_t>(fields[2].integer) & ~SERVER_FLAG_ENDIAN_MARKER) != 0) {
        reject("HELLO_ACK server_flags 含未知位");
    }
    if (fields[3].kind != Kind::STRING) {
        reject("HELLO_ACK server_version 必须是字符串");
    }
}

} // namespace adm
