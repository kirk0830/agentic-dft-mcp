"""adm.validation —— 物理量的**自验证 affordance**（ADR-0021 §2b/§6 元程序起点）。

这里不是计算内核，而是**验证工具**：把"某物理量的解析实现是否与能量泛函一致"变成一次可调用、
config-agnostic 的检查，并把结果组装成**自描述物理 metadata**（物理语义 / 单位 / 数值 /
验证参数 / affordances / handles），使 agent 拿到回传即可判断实现正确性与下一步动作。

当前实现：**力**的全 SCF 中心差分验证
:func:`adm.validation.validate_forces_fd` —— 参考构型跑一次 ``adm.scf.run`` 取解析力
（Hellmann-Feynman 四项之和），再逐分量 ±h 扰动位置各跑一次紧 SCF，用总能中心差分给出
``F_a = −dE/dR_a`` 的数值锚点，逐分量比对并给出 pass/fail 与噪声底估计。

**应力**的全 SCF 中心差分验证
:func:`adm.validation.validate_stress_fd` —— 与力同一套 sense：参考 SCF 只跑一次，解析应力经
Session 视图（ρ(G)/ρ(r)/ψ_nk(G)/G+k/径向表）在 :mod:`adm.scf.stress_analytic` 里七项组装；
FD 侧逐 Voigt 分量 ±h 变胞（分数坐标不动）重跑紧 SCF，取总能中心差分。缺省容差 ``1e-3``
Hartree/Bohr³，来源是硬截断 G 球重枚举的壳层跳变（详见该模块文档）。范围 = ``nspin ∈ {1, 2}`` /
``xc ∈ {lda_pz, pbe}`` / NCPP / 任意物种数，且 **NLCC 关闭**（芯密度无 Session 视图）。
紧 SCF 默认口径 ``tol_drho=1e-11``，唯一例外是 **nspin2×pbe**：libxc 7.2.1 的 ``GGA_C_PBE``
在 ζ=0 给上下通道差 ≤1 ulp ⇒ 磁化通道噪声地板 ~2.5e-9，故该组合的默认 ``tol_drho`` 登记为
:data:`NSPIN2_PBE_TOL_DRHO_FLOOR`（1e-8；ADR-0082 D13/D9）。

包结构（ADR-0028 ≤500 代码行/文件，包 ``__init__`` 只重导出）：

===============================  ======================================================
:mod:`._perturbation`            构型的位置扰动（Cartesian 口径，含 fractional 输入换算）
:mod:`._result`                  ``ForceFiniteDifferenceResult`` + force metadata schema
:mod:`._scf_defaults`            两个 FD harness 共享的默认紧 SCF 口径 + 噪声地板
:mod:`._force_finite_difference` ``validate_forces_fd`` 编排（参考 SCF → 逐分量 FD → 判定）
:mod:`._stress_finite_difference` ``validate_stress_fd`` 编排 + ``StressFiniteDifferenceResult``
:mod:`._stress_state_session`     自旋/GGA 解析腿的驻留 Session state 组装 + G 球行对齐
===============================  ======================================================
"""

from __future__ import annotations

from ._force_finite_difference import (
    DEFAULT_STEP_ANGSTROM,
    DEFAULT_TOLERANCE_EV_PER_ANGSTROM,
    EV_PER_HARTREE_BOHR,
    validate_forces_fd,
)
from ._result import ForceFiniteDifferenceResult
from ._scf_defaults import NSPIN2_PBE_TOL_DRHO_FLOOR
from ._stress_finite_difference import (
    DEFAULT_STEP_STRAIN,
    DEFAULT_TOLERANCE_HARTREE_PER_BOHR3,
    EV_PER_HARTREE_PER_BOHR3,
    StressFiniteDifferenceResult,
    validate_stress_fd,
)

__all__ = [
    "DEFAULT_STEP_ANGSTROM",
    "DEFAULT_STEP_STRAIN",
    "DEFAULT_TOLERANCE_EV_PER_ANGSTROM",
    "DEFAULT_TOLERANCE_HARTREE_PER_BOHR3",
    "EV_PER_HARTREE_BOHR",
    "EV_PER_HARTREE_PER_BOHR3",
    "NSPIN2_PBE_TOL_DRHO_FLOOR",
    "ForceFiniteDifferenceResult",
    "StressFiniteDifferenceResult",
    "validate_forces_fd",
    "validate_stress_fd",
]
