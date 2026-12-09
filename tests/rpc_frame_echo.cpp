#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "abk/rpc/codec.h"
#include "abk/rpc/frame.h"
#include "abk/rpc/ops.h"

// M1 G2③ 跨语言 echo 载体：读一帧 → decode → re-encode → 写回。
// tests/python/test_rpc_codec.py 用 subprocess 让 Python 编码的帧经此 C++ 往返，
// 再与 Python 重编码逐字节比对（M1 禁 bindings 改动，故走独立 exe + 文件交换）。
namespace {

std::vector<std::uint8_t> read_binary(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("无法打开输入帧: " + path);
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input),
                                     std::istreambuf_iterator<char>());
}

void write_binary(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("无法写入输出帧: " + path);
    }
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
}

std::vector<std::uint8_t> reencode(const std::vector<std::uint8_t>& bytes) {
    const abk::FrameHead head = abk::read_frame_head(bytes);
    const std::span<const std::uint8_t> payload = abk::frame_payload(bytes, head);
    std::vector<std::uint8_t> encoded;
    if (head.op == abk::OP_ERROR) {
        std::string message;
        const std::uint32_t status = abk::decode_error(payload, message);
        encoded = abk::encode_error(status, message);
    } else if (abk::is_reply_op(head.op)) {
        const std::uint32_t request_op = head.op & ~abk::RPC_REPLY_BIT;
        std::uint32_t status = 0;
        std::string message;
        const std::vector<abk::FieldValue> fields =
            abk::decode_reply(request_op, payload, status, message);
        encoded = abk::encode_reply(request_op, status, fields, message);
    } else {
        const std::vector<abk::FieldValue> fields = abk::decode_payload(head.op, payload);
        encoded = abk::encode_payload(head.op, fields);
    }
    return abk::write_frame(head.op, encoded);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: rpc_frame_echo <input-frame> <output-frame>\n";
        return 2;
    }
    try {
        write_binary(argv[2], reencode(read_binary(argv[1])));
    } catch (const std::exception& error) {
        std::cerr << "rpc_frame_echo: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
