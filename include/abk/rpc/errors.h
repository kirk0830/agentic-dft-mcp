#pragma once

#include <stdexcept>
#include <string>

// ADR-0041 D1 边界错误（与 `python/abk/rpc/errors.py` 语义一一对应）：
//   RpcFrameError    ↔ FrameError    帧前缀/长度非法、半帧/EOF、尾随字节、超过 frame cap；
//                                     transport（M3）把「半帧/EOF」包成 ConnectionError。
//   RpcProtocolError ↔ ProtocolError 未知 op/ext type/dtype_code、字段数与种类不符、
//                                     msgpack 截断、数组 descriptor 自校验失败。
// 两者**不可混同**：M2 dispatch 靠类型决定「回 ERROR 帧继续」还是「断连」。数值与语义校验
// （如 nband 与 context 不一致）不属本层，归 M2 dispatch；ABORT 是终止信号非异常（M2）。
namespace abk {

//: 帧层故障：缓冲不足/长度非法/半帧/尾随字节/超 cap。
class RpcFrameError : public std::runtime_error {
public:
    explicit RpcFrameError(const std::string& reason)
        : std::runtime_error("rpc frame: " + reason) {}
};

//: 协议层故障：op/schema/payload（msgpack 容器与数组 ext 胶水）不符约定。
class RpcProtocolError : public std::runtime_error {
public:
    explicit RpcProtocolError(const std::string& reason)
        : std::runtime_error("rpc protocol: " + reason) {}
};

} // namespace abk
