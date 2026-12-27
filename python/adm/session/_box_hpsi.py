"""共享盒 Hψ 守卫与布局助手（ADR-0085 D2/D7；W2-A 建，W2-B/W2-C 只读 import）。

``prepare_box_operator`` 只消费跨轨通用的会话守卫与描述符，供 threads / MPI / GPU 三轨共用；
``run_threads_*`` 是 threads 轨的薄委托，保证 ``hpsi`` / ``eigensolve`` 内环由同一个 C++ applier
执行（D7 算子唯一性铁律）。
"""

from __future__ import annotations

import numpy as np

from ._psinkr import record_eigensolve_status

_VALID_STRATEGIES = (None, "canonical", "box")
_VALID_KB_STRATEGIES = ("box_uniform", "box_spherical")


def validate_strategy(
    strategy: str | None, kb_strategy: str, *, default_strategy: str
) -> str:
    """校验 ``strategy`` / ``kb_strategy`` 并把 ``None`` 归一为 ``default_strategy``。"""
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"非法 strategy={strategy!r}：仅支持 'canonical'、'box'（或缺省 None）"
        )
    if kb_strategy not in _VALID_KB_STRATEGIES:
        raise ValueError(f"非法 kb_strategy={kb_strategy!r}：仅支持 {_VALID_KB_STRATEGIES}")
    return default_strategy if strategy is None else strategy


def prepare_box_operator(session: object, ik: int, kb_strategy: str) -> tuple[bool, dict]:
    """盒执行体统一守卫 + C++ ``BoxHpsiLayout`` 三表装配（setup 级，零 act 重建）。

    顺序严格照 W1 叶：阶段 A → 球格点（仅 spherical）→ 盒几何 → S2 盒缓存 → ``vloc_lr_g``。
    返回 ``(kb_spherical, {"flat_index", "row_offsets", "row_counts"})``；三表均为
    C 连续 int64 一维数组，由描述符在 init 期预计算。
    """
    from ._boxes import require_boxes, spherical_grid_descriptor  # noqa: PLC0415
    from ._box_cache import require_box_cache  # noqa: PLC0415
    from ._expression_box import _require_stage_a  # noqa: PLC0415
    from ._vloc_lr import require_vloc_lr_g  # noqa: PLC0415

    kb_spherical = kb_strategy == "box_spherical"
    _require_stage_a(session, ik, "vkb", kb_strategy, "strategy='canonical'")
    if kb_spherical:
        spherical_grid_descriptor(session)
    require_boxes(session)
    descriptor = require_box_cache(session)
    require_vloc_lr_g(session, box_consumption=True)
    suffix = "spherical" if kb_spherical else "uniform"
    keys = ("kb_flat_index", f"beta_y_{suffix}_offsets", f"beta_y_{suffix}_rows")
    missing = [key for key in keys if key not in descriptor]
    if missing:
        raise RuntimeError(f"盒 Hψ 描述符缺少必需键 {missing}（须重跑 init_box_cache）")
    layout = {}
    for key, name in zip(keys, ("flat_index", "row_offsets", "row_counts")):
        layout[name] = np.ascontiguousarray(
            np.asarray(descriptor[key], dtype=np.int64).reshape(-1)
        )
    return kb_spherical, layout


def run_threads_box_hpsi(
    session: object,
    ik: int,
    psi: np.ndarray | None,
    result: np.ndarray | None,
    kb_strategy: str,
) -> None:
    """threads 轨 ``hpsi(strategy='box')`` 薄委托（写入驻留 ``hpsi_apply`` 或显式 ``result``）。"""
    kb_spherical, box_layout = prepare_box_operator(session, ik, kb_strategy)
    context = session._open_context()
    context.hpsi(
        ik,
        session.wfc(ik) if psi is None else psi,
        session._writeable("hpsi_apply", ik) if result is None else result,
        strategy="box",
        kb_spherical=kb_spherical,
        box_layout=box_layout,
    )


def run_threads_box_eigensolve(
    session: object,
    ik: int,
    nband: int,
    energy_tolerance: float,
    max_iterations: int,
    expansion_factor: int,
    max_subspace: int,
    *,
    hpsi_ready: bool,
    residual_tolerance: float,
    kb_strategy: str,
) -> tuple[object, np.ndarray, int, np.ndarray]:
    """threads 轨 ``eigensolve(strategy='box')`` 薄委托（与 ``hpsi`` 共用同一 C++ applier）。"""
    del hpsi_ready
    kb_spherical, box_layout = prepare_box_operator(session, ik, kb_strategy)
    context = session._open_context()
    outcome = context.eigensolve(
        ik,
        nband,
        energy_tolerance,
        max_iterations,
        expansion_factor,
        max_subspace,
        float(residual_tolerance),
        strategy="box",
        kb_spherical=kb_spherical,
        box_layout=box_layout,
    )
    record_eigensolve_status(session, ik, outcome[0])
    return outcome


def dispatch_threads_hpsi(
    session: object,
    ik: int,
    psi: np.ndarray | None,
    result: np.ndarray | None,
    custom_contribution: object,
    strategy: str | None,
    kb_strategy: str,
) -> None:
    """threads ``hpsi`` 的 strategy 分派：canonical 逐位不变，box 走共享 C++ 盒 applier。"""
    resolved = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
    if resolved == "box" and (custom_contribution is not None or not session._expression.is_default):
        raise ValueError("strategy='box' 与自定义表达式 / custom_contribution 二选一")
    if strategy == "canonical" and custom_contribution is not None:
        raise ValueError("strategy='canonical' 与 custom_contribution 二选一")
    context = session._open_context()
    if resolved == "box":
        run_threads_box_hpsi(session, ik, psi, result, kb_strategy)
        return
    if strategy is None and (custom_contribution is not None or not session._expression.is_default):
        session._expression_act(ik, psi, result, custom_contribution)
        return
    context.hpsi(
        ik, session.wfc(ik) if psi is None else psi,
        session._writeable("hpsi_apply", ik) if result is None else result)


def dispatch_threads_eigensolve(
    session: object,
    ik: int,
    nband: int,
    energy_tolerance: float,
    max_iterations: int,
    expansion_factor: int,
    max_subspace: int,
    *,
    hpsi_ready: bool,
    residual_tolerance: float,
    strategy: str,
    kb_strategy: str,
) -> tuple[object, np.ndarray, int, np.ndarray]:
    """threads ``eigensolve`` 的 strategy 分派：canonical 逐位不变，box 走共享 C++ 盒 applier。"""
    strategy = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
    if strategy == "box":
        return run_threads_box_eigensolve(
            session, ik, nband, energy_tolerance, max_iterations, expansion_factor, max_subspace,
            hpsi_ready=hpsi_ready, residual_tolerance=float(residual_tolerance),
            kb_strategy=kb_strategy)
    result = session._open_context().eigensolve(
        ik, nband, energy_tolerance, max_iterations, expansion_factor, max_subspace,
        float(residual_tolerance))
    record_eigensolve_status(session, ik, result[0])
    return result
