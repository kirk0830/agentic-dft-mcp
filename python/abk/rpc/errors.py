"""RPC 边界错误（ADR-0041 D1：帧/协议故障 fail-fast）。

codec 只抛这两类**边界**异常：`FrameError` = 帧前缀/长度/截断问题；`ProtocolError` = op/schema/
字段编码不符。数值与语义校验（如 nband 与 context 不一致）归 M2 dispatch，不在本层。
"""

from __future__ import annotations


class RpcError(Exception):
    """RPC 层错误基类。"""


class FrameError(RpcError):
    """帧前缀/长度非法、半帧、尾随字节、超过 frame cap。"""


class ProtocolError(RpcError):
    """未知 op、字段数/种类不符、数组描述符或 dtype 非法、尾随数据。"""
