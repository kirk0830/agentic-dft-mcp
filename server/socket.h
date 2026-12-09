#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

// ADR-0041 D1/D6（Stage M 双层 compute-server 的传输层）：Unix domain `SOCK_STREAM` **单连接
// 锁步**，仅 rank0 触。v1 无 pipelining/multiplexing ⇒ 无 request-id，一问一答。socket 路径
// 只落本地文件系统（不暴露网络），WSL2 的 `sun_path` 上限 108 字节（含结尾 NUL）⇒ 可用 107。
//
// 本层只搬字节（listen/accept/read/write/close），帧语义归 `abk::read_frame_*`/`codec`，
// 生命周期归 `service_loop`。失败一律异常（边界层），不在错误码上做分支。
namespace abk {

//: `sockaddr_un::sun_path` 是 108 字节且须留结尾 NUL ⇒ 路径最长 107 字节（WSL2 实测约束）。
inline constexpr std::size_t SOCKET_PATH_MAX_BYTES = 107;

// 建 socket + bind + listen(backlog 1)。路径超限/系统调用失败抛 `std::invalid_argument` /
// `std::runtime_error`。已存在的同路径残留文件会被 unlink（bind 不接受 EADDRINUSE）。
int listen_server_socket(std::string_view socket_path);

// 阻塞接受单连接（EINTR 重试）。失败抛 `std::runtime_error`。
int accept_server_socket(int listen_socket);

// 读满 `buffer`。返回 **false = 对端在首字节前关闭**（干净 EOF，由调用方决定语义）；
// 读了一部分后中断（半帧）或系统错误抛 `RpcFrameError`。
bool read_exact(int socket_handle, std::span<std::uint8_t> buffer);

// 写满 `buffer`（`MSG_NOSIGNAL`：对端已关时返回 EPIPE 而非 SIGPIPE）。失败抛 `RpcFrameError`。
void write_all(int socket_handle, std::span<const std::uint8_t> buffer);

// 关闭句柄（负值忽略）；不抛。
void close_socket(int socket_handle) noexcept;

} // namespace abk
