"""力 FD 验证 harness：``validate_forces_fd``（config-agnostic，自描述 metadata）。

**做什么**：给任意 ``run`` 构型，把"解析力是否是**那个**能量泛函的导数"变成一次检查——

1. 参考构型跑一次 :func:`adm.scf.run`（紧 SCF），解析力取其返回的 ``forces``
   （Hellmann-Feynman 四项之和；``run`` 内部已用收敛的 ρ/ψ 中间量算好，**不重算**）。
2. 逐 ``(原子, 方向)`` 分量把位置平移 ``±step``，各跑一次紧 SCF，取**总能**
   （``σ > 0`` 时取 Mermin 自由能，那才是力对应的变分量）做中心差分
   ``F_a = −(E₊ − E₋)/(2h)``。
3. 逐分量 ``max|analytic − fd|`` 与容差比对给出 pass/fail，并估计噪声底
   （SCF 残余能量 / ``2h`` → 力噪声；供 agent 判断偏差是"实现错"还是"数值噪声"）。
4. 组装 :class:`~adm.validation._result.ForceFiniteDifferenceResult`，``to_metadata()``
   给出 JSON-ready 的自描述物理记录（单位 / 数值 / 验证参数 / affordances / handles）。

**为什么不需 Pulay 项**：平面波基 ``e^{i(G+k)·r}`` 随晶胞而非原子，位置导数只作用在 Hamilton
量上；自洽处波函数密度的隐式弛豫相消（见 :mod:`adm.scf.forces` 模块文档）。

**噪声底与构型的关系（实测，abk-py）**：Γ-only 网格点群闭合、离散泛函平移不变性好，中心差分
（``h = 1e-4 Å``）与解析力吻合到 **~1e-9 eV/Å** 量级（本卡实测最大分量偏差 ~5e-7 eV/Å，与 SCF
自洽残余噪声同量级）；偶数 n 的标准 MP 网格（如 2×2×2）不闭合于立方点群，离散泛函的平移残差
被 ``1/2h`` 放大，个别分量实测偏差可达 **~6e-2 eV/Å**（其余分量 ~1e-5；与 ``tests/python/
test_forces.py`` 记录的"0.44 µHa 残差 / 3.8e-4 Bohr ≈ 1e-1 eV/Å"一致）。故本模块默认容差取
``1e-1 eV/Å``（config-agnostic 的宽松门，覆盖偶数 n MP 网格的离散噪声），紧验证由调用方收紧。

**数据复用 sense（用户 2026-12-06）**：力与应力共享参考 SCF 的中间量（ρ(G)/S(G)/径向表/
q=G+k/Y_lm/vkb/becp/v_xc/ψ/f/ε）到最后一层微分之前；本 harness 的参考 SCF **只跑一次**，
解析力从中直接取用，未来解析应力可在同一状态上并行取用。**FD 扰动不能共享中间量**（每个
扰动态是独立的自洽解），这一边界在 metadata ``data_reuse`` 里显式记录。

**本卡范围**：Python numpy 串行参考（ADR-0030 model B）；不实现应力差分、MPI/GPU backend。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from adm.scf import BOHR_PER_ANGSTROM, run

from ._perturbation import cartesian_positions_angstrom, shift_position
from ._result import EV_PER_HARTREE_BOHR, ForceFiniteDifferenceResult
from ._scf_defaults import DEFAULT_SCF_KWARGS as _SCF_DEFAULTS

#: 中心差分默认步长（Å，任务卡口径 ~1e-4 Å：大到高于舍入噪声、小到高阶项可忽略）。
DEFAULT_STEP_ANGSTROM = 1e-4
#: config-agnostic 默认容差（eV/Å）：覆盖偶数 n MP 网格实测 ~6e-2 的离散噪声，紧验证自行收紧。
DEFAULT_TOLERANCE_EV_PER_ANGSTROM = 1e-1
DEFAULT_TOLERANCE_HARTREE_PER_BOHR = DEFAULT_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR

#: FD 对能量噪声敏感：默认用紧 SCF（差分把能量残差放大 ``1/2h``）。
#: 口径与应力 harness 共享（:mod:`._scf_defaults`）；nspin2×pbe 的噪声地板只对
#: ``validate_stress_fd`` 生效——本 harness 的 ``run`` 默认 ``use_symmetry=True``，ζ=0 磁化
#: 通道被对称化投影钉在 m≡0，无需地板（见 :func:`._scf_defaults.default_scf_kwargs`）。
DEFAULT_SCF_KWARGS = dict(_SCF_DEFAULTS)


def _resolve_components(components, natom):
    """归一化"要检查哪些 (原子, 方向) 分量"；``None`` = 全部分量（完整验证）。"""
    if components is None:
        return tuple((atom, axis) for atom in range(natom) for axis in range(3))
    resolved = tuple((int(atom), int(axis)) for atom, axis in components)
    if not resolved:
        raise ValueError("components must not be empty; pass None to check all components")
    for atom, axis in resolved:
        if not 0 <= atom < natom:
            raise ValueError(f"component atom index {atom} outside [0, {natom})")
        if axis not in (0, 1, 2):
            raise ValueError(f"component axis must be 0, 1 or 2, got {axis}")
    return resolved


def _energy_residual(result):
    """SCF 最后一次迭代的能量变化（Hartree）——能量噪声底的经验估计。"""
    history = np.asarray(result.get("energy_history", []), dtype=np.float64)
    return float(abs(history[-1] - history[-2])) if history.size >= 2 else 0.0


def _sample_component(config, atom, axis, step_angstrom, step_bohr, options, energy_key):
    """单个分量的中心差分力（Hartree/Bohr）+ 两次 SCF 的收敛/噪声摘要。"""
    plus = run(shift_position(config, atom, axis, +step_angstrom), **options)
    minus = run(shift_position(config, atom, axis, -step_angstrom), **options)
    value = -(plus[energy_key] - minus[energy_key]) / (2.0 * step_bohr)
    summary = {
        "converged": bool(plus["converged"]) and bool(minus["converged"]),
        "n_iterations": [int(plus["n_iterations"]), int(minus["n_iterations"])],
        "energy_residual": max(_energy_residual(plus), _energy_residual(minus)),
    }
    return float(value), summary


def _noise_floor(energy_residual, step_bohr):
    """能量残差 → 力噪声底（``1/2h`` 放大），并说明与构型网格的关系。"""
    force_noise = energy_residual / (2.0 * step_bohr)
    return {
        "method": "last SCF energy change of each run, amplified by 1/(2*step)",
        "energy_hartree": float(energy_residual),
        "force_hartree_per_bohr": float(force_noise),
        "force_ev_per_angstrom": float(force_noise * EV_PER_HARTREE_BOHR),
        "interpretation": (
            "这是**自洽残余**噪声底。离散泛函的平移非不变性（尤其偶数 n 的 MP 网格，如 2x2x2）"
            "会给中心差分额外误差：实测最大分量偏差 Gamma-only ~5e-7 eV/angstrom，"
            "2x2x2 个别分量 ~6e-2 eV/angstrom（其余 ~1e-5）。偏差显著高于本噪声底且只集中在"
            "少数分量，通常是离散/对称性破缺而非解析力实现问题"
        ),
    }


def _pp_names(pp_path: str | PathLike[str] | Sequence[str] | Mapping[str, str],
              symbols: Sequence[str]) -> str | list[str]:
    """``pp_path`` 多态 → 赝势文件名（``str`` ⇒ 单名逐位不变；``list`` ⇒ 逐位；``dict`` ⇒ 按
    ``species_symbols`` 首现序，与 ``prepare_input`` 的袋序同一口径）。"""
    if isinstance(pp_path, (str, PathLike)):
        return Path(str(pp_path)).name
    if isinstance(pp_path, Mapping):
        return [Path(str(pp_path[symbol])).name for symbol in dict.fromkeys(symbols)]
    return [Path(str(path)).name for path in pp_path]


def _scf_convergence(options, converged, iterations):
    """验证参数里的 SCF 口径（agent 可据此判断"收敛是否足够"并重跑）。"""
    return {
        "tol_drho": float(options["tol_drho"]),
        "tol_energy": float(options["tol_energy"]),
        "max_iter": int(options["max_iter"]),
        "converged": bool(converged),
        "n_iterations": iterations,
    }


def validate_forces_fd(
    config: Mapping[str, Any],
    *,
    step_angstrom: float = DEFAULT_STEP_ANGSTROM,
    tolerance_hartree_per_bohr: float | None = None,
    scf_kwargs: Mapping[str, Any] | None = None,
    components: Sequence[tuple[int, int]] | None = None,
) -> ForceFiniteDifferenceResult:
    """验证 ``run`` 的解析力与该构型总能的全 SCF 中心差分是否一致（Hartree / Bohr）。

    Args
        config: ``run`` 的输入 dict（Å 输入契约见 :mod:`adm.scf.input`：
            ``cell`` / ``atoms`` / ``kmesh`` / ``cutoff`` / ``xc`` / ``pp_path``）。不焊死体系，
            任意满足 ``run`` 范围的构型都可验证；输入不被修改。
        step_angstrom: 中心差分步长（Å），默认 ``1e-4``。
        tolerance_hartree_per_bohr: pass/fail 容差（Hartree/Bohr）；``None`` = 默认
            ``1e-1 eV/Å``（config-agnostic 宽松门，覆盖偶数 n MP 网格的离散噪声）。
        scf_kwargs: 透传给 ``run`` 的关键字参数（合并到默认紧 SCF 之上）；可用
            ``smearing_sigma`` / ``use_symmetry`` / ``calc_forces`` 注入点等。
        components: 要检查的 ``(atom, axis)`` 序列；``None`` = 全部原子全部方向（完整验证）。
            大体系可只探几个分量以省 SCF 次数（未检查分量在结果里是 NaN / metadata 里是 null）。

    Returns
        :class:`~adm.validation._result.ForceFiniteDifferenceResult`：``analytic_force`` /
        ``finite_difference_force`` / ``deviation``（未检查分量 NaN）+ ``passed`` +
        噪声底 / SCF 收敛 / k 网格 / 对称旗标 + ``to_metadata()``（JSON-ready）。

    Raises
        ValueError: 步长 / 容差非正，或 ``components`` 为空 / 越界。
    """
    step = float(step_angstrom)
    if step <= 0.0:
        raise ValueError(f"step_angstrom must be positive, got {step}")
    tolerance = (
        DEFAULT_TOLERANCE_HARTREE_PER_BOHR
        if tolerance_hartree_per_bohr is None
        else float(tolerance_hartree_per_bohr)
    )
    if tolerance <= 0.0:
        raise ValueError(f"tolerance_hartree_per_bohr must be positive, got {tolerance}")
    options = {**DEFAULT_SCF_KWARGS, **dict(scf_kwargs or {})}
    # σ > 0 时力是 Mermin 自由能 F = E − σS 的导数（见 run 文档），差分必须用同一量。
    energy_key = "free_energy" if float(options.get("smearing_sigma", 0.0)) > 0.0 else "energy"
    step_bohr = step * BOHR_PER_ANGSTROM
    natom = cartesian_positions_angstrom(config).shape[0]
    checked = _resolve_components(components, natom)

    # 参考 SCF 只跑一次：解析力来自它收敛后的中间量（数据复用点，见模块文档）。
    reference = run(config, **options)
    analytic = np.asarray(reference["forces"], dtype=np.float64)
    finite_difference = np.full_like(analytic, np.nan)
    converged = bool(reference["converged"])
    energy_residual = _energy_residual(reference)
    iterations = [int(reference["n_iterations"])]
    for atom, axis in checked:
        value, summary = _sample_component(
            config, atom, axis, step, step_bohr, options, energy_key
        )
        finite_difference[atom, axis] = value
        converged = converged and summary["converged"]
        energy_residual = max(energy_residual, summary["energy_residual"])
        iterations.extend(summary["n_iterations"])

    deviation = np.abs(analytic - finite_difference)
    passed = bool(converged and float(np.nanmax(deviation)) <= tolerance)
    # 读 ``run`` 的真实默认（wave-26 S1 翻转后默认 True）：未显式给旗标时实际走 ir-k 路。
    symmetry_enabled = bool(options.get("use_symmetry", True))
    symbols = tuple(str(symbol) for symbol in config["atoms"]["symbols"])
    pp_names = _pp_names(config["pp_path"], symbols)
    return ForceFiniteDifferenceResult(
        symbols=symbols,
        kmesh=tuple(int(value) for value in np.asarray(config["kmesh"]).reshape(-1)),
        symmetry_enabled=symmetry_enabled,
        pseudopotential=pp_names,
        analytic_force=analytic,
        finite_difference_force=finite_difference,
        deviation=deviation,
        checked_components=checked,
        tolerance_hartree_per_bohr=tolerance,
        step_angstrom=step,
        energy_quantity=energy_key,
        scf_convergence=_scf_convergence(options, converged, iterations),
        noise_floor=_noise_floor(energy_residual, step_bohr),
        passed=passed,
        handles={
            "scf_driver": "adm.scf.driver",
            "force_kernel": "adm.scf.calc_forces",
            "pseudopotential": pp_names,
            "reference_energy_hartree": float(reference[energy_key]),
        },
    )
