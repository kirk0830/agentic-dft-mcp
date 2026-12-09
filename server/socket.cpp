#include "server/socket.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "abk/rpc/errors.h"

namespace abk {
namespace {

//: 错误消息带 errno 文本（边界层诊断；不含任何业务语义）。
std::string system_reason(const std::string& what, int code) {
    return "server socket: " + what + ": " + std::strerror(code);
}

// 失败即关句柄再抛：句柄不逃出本 TU（RAII 精神，无裸泄漏路径）。
[[noreturn]] void abort_and_close(int socket_handle, const std::string& what) {
    const int code = errno;
    ::close(socket_handle);
    throw std::runtime_error(system_reason(what, code));
}

} // namespace

int listen_server_socket(std::string_view socket_path) {
    if (socket_path.empty() || socket_path.size() > SOCKET_PATH_MAX_BYTES) {
        throw std::invalid_argument("server socket: --socket-path 长度须在 1.." +
                                    std::to_string(SOCKET_PATH_MAX_BYTES) +
                                    " 字节（sun_path 108 含结尾 NUL）");
    }
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    // 长度已校验 ⇒ 结尾 NUL 由零初始化提供，无需再写。
    std::memcpy(address.sun_path, socket_path.data(), socket_path.size());

    const int listen_socket = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_socket < 0) {
        throw std::runtime_error(system_reason("AF_UNIX socket 创建失败", errno));
    }
    // 上一次会话崩溃留下的 socket 文件会让 bind 报 EADDRINUSE；路径只在本地且由本进程创建。
    ::unlink(std::string(socket_path).c_str());
    if (::bind(listen_socket, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
        abort_and_close(listen_socket, "bind 失败");
    }
    if (::listen(listen_socket, 1) != 0) {
        abort_and_close(listen_socket, "listen 失败");
    }
    return listen_socket;
}

int accept_server_socket(int listen_socket) {
    for (;;) {
        const int connection = ::accept(listen_socket, nullptr, nullptr);
        if (connection >= 0) {
            return connection;
        }
        if (errno == EINTR) {
            continue;
        }
        throw std::runtime_error(system_reason("accept 失败", errno));
    }
}

bool read_exact(int socket_handle, std::span<std::uint8_t> buffer) {
    std::size_t filled = 0;
    while (filled < buffer.size()) {
        const ssize_t received =
            ::read(socket_handle, buffer.data() + filled, buffer.size() - filled);
        if (received == 0) {
            if (filled == 0) {
                return false; // 首字节前 EOF：干净关闭
            }
            throw RpcFrameError("半帧：对端在读完前关闭（已读 " + std::to_string(filled) + " / " +
                                std::to_string(buffer.size()) + " 字节）");
        }
        if (received < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw RpcFrameError("socket 读取失败：" + std::string(std::strerror(errno)));
        }
        filled += static_cast<std::size_t>(received);
    }
    return true;
}

void write_all(int socket_handle, std::span<const std::uint8_t> buffer) {
    std::size_t written = 0;
    while (written < buffer.size()) {
        const ssize_t wrote =
            ::send(socket_handle, buffer.data() + written, buffer.size() - written, MSG_NOSIGNAL);
        if (wrote < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw RpcFrameError("socket 写入失败：" + std::string(std::strerror(errno)));
        }
        written += static_cast<std::size_t>(wrote);
    }
}

void close_socket(int socket_handle) noexcept {
    if (socket_handle >= 0) {
        ::close(socket_handle);
    }
}

} // namespace abk
