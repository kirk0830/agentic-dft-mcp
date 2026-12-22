"""NLCC 应力⑦ 的 run 来源守卫（I55c；三处 staging 入口共享单一实现）。

判据源是 facade ``_vxc_state`` 的 run 级记录（``nspin`` 与 ``xc``）：``_record_vxc_meta``
同步写入，仅代际重置/``clean`` 清除；显式 ``push_vxc_grid`` 不清除 run 级记录。无 run 记录
（引擎从未算势、纯显式 push 数据面）放行——agent 自负泛函口径（ADR-0056 §3.2）。
"""

from __future__ import annotations


def _require_nlcc_stress_supported(session: object, what: str = "NLCC 应力") -> None:
    """run 来源守卫：``nspin=2`` / 非 ``lda_pz`` + NLCC 显式拒；无 run 记录放行。

    oracle 应力⑦ 的 ``v_xc(ρ_val+ρ_core)`` 恒 LDA-PZ（``stress_analytic._vxc_in_g`` 约定）。
    """
    from ._stress import _guard_state  # noqa: PLC0415（避开导入环）

    state = _guard_state(session)
    if state is None:
        return
    xc = state.get("xc")
    if int(state.get("nspin", 1)) == 2:
        reason = "nspin=2"
    elif xc is not None and str(xc) != "lda_pz":
        reason = f"xc={xc!r}"
    else:
        return
    raise NotImplementedError(
        f"{what}：{reason} + NLCC 无参考与 FD 背书，显式拒支。"
        "NLCC 应力⑦ v_xc(ρ_val+ρ_core) 恒 LDA-PZ（oracle 约定）；"
        "泛函跟随路线见 future-plans FP-04（未来 ADR）；"
        "力侧 NLCC 走 forces（泛函场）不受影响。"
        "守卫只覆盖引擎 run 来源；纯 push 场景泛函口径由 agent 负责（ADR-0056 §3.2）"
    )
