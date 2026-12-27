"""FD harness 的默认紧 SCF 口径：``DEFAULT_SCF_KWARGS`` ＋ nspin2×pbe 噪声地板（ADR-0082 D13/D9）。

只承载常量与解析函数（无编排逻辑）；两个 FD harness（:mod:`._stress_finite_difference` /
:mod:`._force_finite_difference`）共享同一份默认口径——禁止各写一份数字。
"""

from __future__ import annotations

from typing import Any

#: FD 对能量噪声敏感：默认用紧 SCF（差分把能量残差放大 ``1/2h``）。
#: **其他组合（nspin=1 / nspin2×lda_pz）一律 ``tol_drho=1e-11``**；唯一例外是 nspin2×pbe，
#: 见 :data:`NSPIN2_PBE_TOL_DRHO_FLOOR`。
DEFAULT_SCF_KWARGS = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}

#: **nspin2×pbe 的磁化通道噪声地板**（登记地板，ADR-0082 D13 + D9 先例；产品契约变更）。
#:
#: 根因：libxc 7.2.1 的 ``GGA_C_PBE`` 在 ζ=0（闭壳层 ρ_up ≡ ρ_down）给 vrho_up/vrho_down 差
#: ≤1 ulp（5.2.3 逐位相等；7.1.0 起逐自旋通道独立求值；X_PBE 仍逐位相等）⇒ 两通道 H 差 1 ulp
#: ⇒ ``use_symmetry=False``（``validate_stress_fd`` 强制，见
#: :func:`._stress_state_session.reference_options`）的 nspin2×pbe 磁化通道残差不再被跨通道
#: 逐位对称性钉死，实测地板 ~2.5e-9（能量残差 5.4e-9；max|解析−fd| 2.5e-8 仍远低于 1e-3 容差）。
#: ``tol_drho=1e-11`` 在该组合下**不可达**（腿永不判收敛 ⇒ 被逐腿收敛门误标
#: ``leg_not_converged``），故只把这一组合的默认 ``tol_drho`` 放到地板之上（1e-8，4× 裕度）。
#: ``tol_energy`` 不动；其他 ``xc``/``nspin`` 组合保持 ``1e-11``。
NSPIN2_PBE_TOL_DRHO_FLOOR = 1e-8


def default_scf_kwargs(nspin: int, xc: str) -> dict[str, Any]:
    """默认紧 SCF 口径按 ``(nspin, xc)`` 解析：仅 nspin2×pbe 的 ``tol_drho`` 在噪声地板上。

    只有 :func:`._stress_finite_difference.validate_stress_fd` 走这条解析（它强制
    ``use_symmetry=False``，磁化通道不受对称投影保护）；:func:`validate_forces_fd` 的 ``run``
    默认 ``use_symmetry=True``（ζ=0 磁化通道被对称化投影钉在 m≡0），不需要地板，仍用
    :data:`DEFAULT_SCF_KWARGS` 原值。
    """
    if (int(nspin), str(xc)) == (2, "pbe"):
        return {**DEFAULT_SCF_KWARGS, "tol_drho": NSPIN2_PBE_TOL_DRHO_FLOOR}
    return dict(DEFAULT_SCF_KWARGS)
