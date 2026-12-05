"""应力 FD 验证接口**预留**（Phase 2；本卡不实现，遵循范围门）。

为什么预留而不是现在实现：解析应力要七项齐 + 总装 + 绑定（C++ 侧仍在推进），本卡是
force-focused 的 harness。这里只固定**接口形状**与**数据复用 sense**，避免将来另起一套
与力验证不一致的入口。

预定的接口（Phase 2，待解析应力就绪）：

    validate_stress_fd(config, *, step_angstrom=..., tolerance_hartree_per_bohr3=None,
                       scf_kwargs=None, components=None) -> StressFiniteDifferenceResult

- **量**：应力 ``σ_ij = (1/Ω)∂E/∂ε_ij``（内部 Hartree/Bohr³，附 eV/Å³），与力同源的能量导数。
- **差分**：对参考构型施加 ``±h`` 的应变（对角 ``ε_ii``，非对角按对称张量分量 ``ε_ij``，
  即 ``±h`` 只改 ``(i, j) + (j, i)`` 两个格点元），每次变胞后**重跑紧 SCF**取总能；中心差分
  给出 ``∂E/∂ε_ij``。非对角口径与 ASE 半格约定一致（见 ``tests/python/test_stress.py``）。
- **数据复用**：解析应力与解析力共享参考 SCF 的中间量（ρ(G)/S(G)/径向表/q=G+k/Y_lm/vkb/
  becp/v_xc/ψ/f/ε），分叉只在 ``∂/∂τ = −iG``（力，3 向）与 ``∂/∂ε = −2q_iq_j``（应力，6 向）。
  参考 SCF 应只跑一次供力 + 应力共同取用；**FD 扰动态之间不可共享中间量**。
  力 + 应力的**联合驱动接口（8 组共享表算一次）属未来 C++ co-design 卡**，不在本卡。
- **metadata**：同一 schema（``schema_version`` 升级为 stress 版本），
  ``quantity = "stress"``、单位 ``hartree/bohr^3``、``component`` 标识 Voigt 序与张量分量。
"""

from __future__ import annotations


def validate_stress_fd(config, **kwargs):
    """预留：应力有限差分验证（Phase 2），当前**不实现**（显式非零桩，不返回假结果）。

    Raises
        NotImplementedError: 总是（本卡只做力验证；应力待解析应力七项齐 + 总装 + 绑定）。
    """
    raise NotImplementedError(
        "validate_stress_fd is reserved for Phase 2: analytic stress (seven terms + assembly + "
        "binding) is not yet complete. This card implements force validation only "
        "(validate_forces_fd). The interface and force/stress data-reuse contract are fixed in "
        "abk.validation.stress_finite_difference; FD stress must re-run a tight SCF per strain "
        "perturbation and reuse the single reference SCF state for the analytic value."
    )
