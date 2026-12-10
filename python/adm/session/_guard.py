"""面向用户的守卫措辞（三 backend 共用，16c-4c 项2）。

为什么单独一层：C++ 侧的消息与 assert 文案是**内部帧名/内部方法名**（生命周期帧 ``PREPARE_STRESS``、
pybind 断言 ``stress 原语须先 prepare_stress``），而 Python 公开面早就改名为 ``allocate_stress``
（ADR-0042 D3）。C++ 消息本体与数值核一律不动（硬门），故在 Python 边界做**一次性转译**：
调用方看到的永远是 ``allocate_*`` / ``stress_*`` 这一套公开名，内部帧名不外露。

两类消费：
- :func:`guard_message` —— 转译 server 回传的拒绝消息（MPI 轨的 ``RpcStatusError.message``）。
- :func:`require_stress` —— 七分项原语的**前置**守卫（threads 轨用它拦住 C++ pybind assert，
  使 ``prepare_stress`` 这类原文根本没机会出现）。
"""

from __future__ import annotations

#: 内部帧名 / op 名 → 公开原语名。**顺序即优先级**：长键先替换（``PREPARE_STRESS`` 先于
#: ``PREPARE_*``，``STRESS_KINETIC`` 先于 ``STRESS``），否则短键会把长键切碎。
_TOKEN_WORDING: tuple[tuple[str, str], ...] = (
    ("PREPARE_STRESS", "allocate_stress"),
    ("PREPARE_EIGENSOLVE", "allocate_eigensolve"),
    ("PREPARE_FORCES", "allocate_forces"),
    ("PREPARE_POTENTIAL", "allocate_potential"),
    ("PREPARE_RHO", "allocate_rho"),
    ("PREPARE_KB", "allocate_kb"),
    ("PREPARE_*", "allocate_*"),
    ("SETUP", "setup"),
    ("STRESS_KINETIC", "stress_kinetic"),
    ("STRESS_NONLOCAL", "stress_nonlocal"),
    ("STRESS_XC_SPIN", "stress_xc_spin"),
    ("STRESS_GGA_FLUX", "stress_gga_flux"),
    ("STRESS_FLUX_SPIN", "stress_flux_spin"),
    ("STRESS_HARTREE", "stress_hartree"),
    ("STRESS_XC", "stress_xc"),
    ("STRESS_LOCAL", "stress_local"),
    ("STRESS_NLCC", "stress_nlcc"),
    ("STRESS_EWALD", "stress_ewald"),
    ("STRESS", "stress"),
)

#: 未 ``allocate_stress`` 时的统一前置说明（七 op 共用，只换 op 名）。
_NOT_READY = (
    "{name} 须在 setup + allocate_eigensolve / allocate_kb / allocate_forces + "
    "allocate_stress(alpha) 之后调用（应力 staging 未预分配）"
)


def guard_message(message: str, name: str | None = None) -> str:
    """把内部帧名/op 名换成公开原语名。

    ``name``（可选）是当前调用的公开方法名：server 对四个**全局**应力项只回通用令牌 ``STRESS``
    （一个 dispatch 分支服务四个 op），故由调用方补上精确名字，消息才点得准。
    """
    for frame, public in _TOKEN_WORDING:
        replacement = name if (frame == "STRESS" and name) else public
        message = message.replace(frame, replacement)
    return message


def require_stress(ready: bool, name: str) -> None:
    """七分项原语的前置守卫：staging 未预分配 ⇒ RuntimeError（措辞统一，C++ 原文不外露）。"""
    if not ready:
        raise RuntimeError(_NOT_READY.format(name=name))
