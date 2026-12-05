"""abk.validation —— 物理量的**自验证 affordance**（ADR-0021 §2b/§6 元程序起点）。

这里不是计算内核，而是**验证工具**：把"某物理量的解析实现是否与能量泛函一致"变成一次可调用、
config-agnostic 的检查，并把结果组装成**自描述物理 metadata**（物理语义 / 单位 / 数值 /
验证参数 / affordances / handles），使 agent 拿到回传即可判断实现正确性与下一步动作。

当前实现（本卡）：**力**的全 SCF 中心差分验证
:func:`abk.validation.validate_forces_fd` —— 参考构型跑一次 ``abk.scf.run_scf`` 取解析力
（Hellmann-Feynman 四项之和），再逐分量 ±h 扰动位置各跑一次紧 SCF，用总能中心差分给出
``F_a = −dE/dR_a`` 的数值锚点，逐分量比对并给出 pass/fail 与噪声底估计。

**预留**：:func:`abk.validation.validate_stress_fd`（应力 FD 验证，Phase 2：待 C++ 解析应力
七项齐 + 总装 + 绑定）。本卡只留接口与同步预留的 metadata 契约，**不实现**应力差分。力与应力
共享中间量（ρ(G)/S(G)/径向表/q=G+k/Y_lm/vkb/becp/v_xc/ψ/f/ε）到最后一层微分之前，参考构型的
SCF 状态算一次即可供两者使用——这一 sense 记录在 :mod:`abk.validation.force_finite_difference`
的 metadata ``data_reuse`` 与 :mod:`abk.validation.stress_finite_difference` 的文档里。

包结构（ADR-0028 ≤500 代码行/文件，包 ``__init__`` 只重导出）：

==========================  ==========================================================
:mod:`._perturbation`       构型的位置扰动（Cartesian 口径，含 fractional 输入换算）
:mod:`._result`             ``ForceFiniteDifferenceResult`` 结果容器 + metadata schema + affordances
:mod:`._force_finite_difference`  ``validate_forces_fd`` 编排（参考 SCF → 逐分量 FD → 判定）
:mod:`._stress_finite_difference` ``validate_stress_fd`` 预留占位（Phase 2，非实现）
==========================  ==========================================================
"""

from __future__ import annotations

from ._force_finite_difference import (
    DEFAULT_STEP_ANGSTROM,
    DEFAULT_TOLERANCE_EV_PER_ANGSTROM,
    EV_PER_HARTREE_BOHR,
    validate_forces_fd,
)
from ._result import ForceFiniteDifferenceResult
from ._stress_finite_difference import validate_stress_fd

__all__ = [
    "DEFAULT_STEP_ANGSTROM",
    "DEFAULT_TOLERANCE_EV_PER_ANGSTROM",
    "EV_PER_HARTREE_BOHR",
    "ForceFiniteDifferenceResult",
    "validate_forces_fd",
    "validate_stress_fd",
]
