"""径向双中心表（`AoTwoCenterTable`，T036）：键控 `(radial_a, radial_b, l)` 的 `S_l(R)/R^l` 样条表。

构建（setup 一次）：由 :class:`adm.ao_basis.AtomicOrbitalBasis` 的 ``radial_grid`` 形态取径向函数
→ 采样到统一网格 ``r_n = n·dr``（覆盖 ``[0, 2·rcut_max]``，即“R > 2·max(rcut) 精确为零”的
上界）→ :func:`adm.ao.radial.calc_radial_fourier` 得 ``F_l(k)`` →
:func:`adm.ao.radial.calc_coupling_values` 得每个 ``(a, b, l, operator)`` 的 ``G_l(R)`` →
三次样条系数（端一阶导为 0，ABACUS 表同口径）。

位置无关：表只依赖径向函数与算符（I6a §3）；原子几何只在装配层消费。每项另有截断半径
``rcut_a + rcut_b``（超界值精确置 0 且求值侧不插值）。表不存裸 ``T_l(R)`` 而存 ``G_l(R)=T_l/R^l``
（味配正则立体谐 ``r^l·y_lm``）：``R→0`` 处 ``G_l`` 光滑（偶函数），样条插值不放大误差。

**单位（ADR-0088 D6）**：``"overlap"`` 无量纲；``"kinetic"`` 单位为 **Ha**（``−½∇²``）。
:func:`adm.ao.radial.calc_coupling_values` 返回原始 ``k²`` 积分（``−∇²``，Ry 数值），
本模块建表处是**全链唯一** Ry→Ha 换算点（显式乘 ``0.5``），下游一律直接消费 Ha 表值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from adm.ao.radial import OPERATOR_KINETIC, OPERATORS, calc_coupling_values, calc_radial_fourier
from adm.ao_basis import AtomicOrbitalBasis

__all__ = ["AoTwoCenterTable", "build_two_center_table", "calc_profile_values"]


@dataclass(frozen=True)
class AoTwoCenterTable:
    """径向双中心表（T036）：网格 + 样条系数 + 键表（纯数据，零领域方法）。

    字段
        ``radial_grid``: (n,) R 均匀网格（Bohr，``r_n = n·step``）。
        ``step``: 网格步长 ``dr``（Bohr）。
        ``operators``: 算子名元组（与 ``splines`` 第一维对齐）。
        ``keys``: ``(radial_a, radial_b, l)`` 元组（``radial_a ≤ radial_b``），与 ``splines`` 第二维对齐。
        ``splines``: (n_operators, n_keys, 4, n−1) 三次样条系数。
        ``entry_cutoffs``: (n_keys,) 每项截断半径 ``rcut_a + rcut_b``（Bohr）。
        ``radial_angular``: 每个径向函数 id 的角动量 ``l``。
        ``radial_rcut``: 每个径向函数 id 的截断半径（Bohr）。
        ``basis_radial_offsets``: 每个入参 basis 的径向函数 id 起点。
        ``index``: ``(radial_a, radial_b, l) → keys 下标`` 反查表。
    """

    radial_grid: np.ndarray
    step: float
    operators: tuple[str, ...]
    keys: tuple[tuple[int, int, int], ...]
    splines: np.ndarray
    entry_cutoffs: np.ndarray
    radial_angular: tuple[int, ...]
    radial_rcut: tuple[float, ...]
    basis_radial_offsets: tuple[int, ...]
    index: dict[tuple[int, int, int], int]


def build_two_center_table(
    bases: tuple[AtomicOrbitalBasis, ...] | list[AtomicOrbitalBasis],
    step: float | None = None,
    operators: tuple[str, ...] = OPERATORS,
) -> AoTwoCenterTable:
    """由若干 AO basis（``radial_grid`` 形态）构建径向双中心表（setup 一次）。

    Args
        bases: 每个物种一个 :class:`AtomicOrbitalBasis`（必须含 ``radial_grid`` 形态）。
        step: 网格步长（Bohr）；``None`` 时取首个 basis 的 ``meta.radial_grid.dr``。
        operators: 要建表的算子名元组（默认重叠 + 动能；``"kinetic"`` 样条直接存 Ha）。

    Returns
        :class:`AoTwoCenterTable`（``"overlap"`` 无量纲、``"kinetic"`` 单位 Ha）。

    Raises
        ValueError: basis 不含 ``radial_grid`` 形态、步长非法或径向函数数为 0。
    """
    basis_list = list(bases)
    if not basis_list:
        raise ValueError("bases must contain at least one AtomicOrbitalBasis")
    radial_angular: list[int] = []
    radial_rcut: list[float] = []
    offsets: list[int] = []
    for basis in basis_list:
        forms = basis.meta.get("forms", [])
        if "radial_grid" not in forms:
            raise ValueError(
                "two-center table needs the radial_grid form of the AO basis "
                f"(got forms={forms!r})"
            )
        offsets.append(len(radial_angular))
        for orbital in basis.meta["orbitals"]:
            radial_angular.append(int(orbital["l"]))
            radial_rcut.append(float(basis.meta["rcut"]))
    if not radial_angular:
        raise ValueError("bases contain no radial function")
    resolved_step = float(step) if step is not None else _first_step(basis_list)
    rmax = 2.0 * max(radial_rcut)
    n_points = int(round(rmax / resolved_step)) + 1
    if n_points < 3:
        raise ValueError(f"grid too coarse: n_points={n_points} for rcut={rmax / 2.0}")
    grid = np.arange(n_points, dtype=np.float64) * resolved_step
    basis_offsets = tuple(offsets)
    samples = _sample_radials(basis_list, basis_offsets, grid)
    fourier = [
        calc_radial_fourier(samples[radial_id], radial_angular[radial_id], resolved_step)
        for radial_id in range(len(radial_angular))
    ]
    keys: list[tuple[int, int, int]] = []
    profiles: list[list[np.ndarray]] = [[] for _ in operators]
    cutoffs: list[float] = []
    for radial_a in range(len(radial_angular)):
        for radial_b in range(radial_a, len(radial_angular)):
            cutoff = radial_rcut[radial_a] + radial_rcut[radial_b]
            first_l = abs(radial_angular[radial_a] - radial_angular[radial_b])
            for angular in range(first_l, radial_angular[radial_a] + radial_angular[radial_b] + 1, 2):
                keys.append((radial_a, radial_b, angular))
                cutoffs.append(cutoff)
                for operator_id, operator in enumerate(operators):
                    values = calc_coupling_values(
                        fourier[radial_a], fourier[radial_b], angular, resolved_step, operator
                    )
                    # 全链唯一 Ry→Ha 换算点：radial.py 的 kinetic 核是 −∇²（Ry），Ha 动能是 −½∇²。
                    if operator == OPERATOR_KINETIC:
                        values = 0.5 * values
                    values = np.where(grid <= cutoff, values, 0.0)
                    profiles[operator_id].append(values)
    splines = np.stack(
        [
            np.stack([_calc_spline_coefficients(grid, values) for values in operator_values])
            for operator_values in profiles
        ]
    )
    index = {key: position for position, key in enumerate(keys)}
    return AoTwoCenterTable(
        radial_grid=grid,
        step=resolved_step,
        operators=tuple(operators),
        keys=tuple(keys),
        splines=splines,
        entry_cutoffs=np.asarray(cutoffs, dtype=np.float64),
        radial_angular=tuple(radial_angular),
        radial_rcut=tuple(radial_rcut),
        basis_radial_offsets=basis_offsets,
        index=index,
    )


def calc_profile_values(table: AoTwoCenterTable, radius: float, operator: str) -> np.ndarray:
    """``table.keys`` 各键在 ``radius`` 处的表值 ``G_l(radius)``（按 ``table.keys`` 顺序）。

    ``radius`` 超过该键截断半径（``rcut_a + rcut_b``）时该键精确为 0（不插值）。

    Args
        table: :class:`AoTwoCenterTable`。
        radius: 原子间距（Bohr，``≥ 0``）。
        operator: 表内算子名（:data:`adm.ao.radial.OPERATOR_OVERLAP` 等）。

    Returns
        (n_keys,) float64。

    Raises
        ValueError: 未知算子名或 ``radius`` 非法。
    """
    operator_id = _operator_position(table, operator)
    distance = float(radius)
    if distance < 0.0 or not np.isfinite(distance):
        raise ValueError(f"radius must be finite and >= 0, got {radius!r}")
    coefficients = table.splines[operator_id]
    if distance >= table.radial_grid[-1]:
        return np.zeros(len(table.keys), dtype=np.float64)
    position = distance / table.step
    interval = min(int(np.floor(position)), table.radial_grid.size - 2)
    local = distance - interval * table.step
    values = (
        ((coefficients[:, 0, interval] * local + coefficients[:, 1, interval]) * local
         + coefficients[:, 2, interval]) * local
        + coefficients[:, 3, interval]
    )
    return np.where(distance <= table.entry_cutoffs, values, 0.0)


def _operator_position(table: AoTwoCenterTable, operator: str) -> int:
    if operator not in table.operators:
        raise ValueError(f"unknown operator {operator!r}; table has {table.operators!r}")
    return table.operators.index(operator)


def _first_step(bases: list[AtomicOrbitalBasis]) -> float:
    grid = bases[0].meta.get("radial_grid")
    if not isinstance(grid, dict) or "dr" not in grid:
        raise ValueError("cannot infer step: first basis has no meta.radial_grid.dr")
    return float(grid["dr"])


def _calc_spline_coefficients(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """三次样条系数 (4, n−1)；端一阶导 0（表值在 R=0 与截断处一阶导为 0 的物理事实）。"""
    return CubicSpline(grid, values, bc_type=((1, 0.0), (1, 0.0))).c


def _sample_radials(
    bases: list[AtomicOrbitalBasis],
    basis_offsets: tuple[int, ...],
    target_grid: np.ndarray,
) -> list[np.ndarray]:
    """把每个 basis 的每条轨道径向函数采样到统一网格（支撑外补 0；网格不齐才样条重采样）。"""
    sampled: list[np.ndarray] = []
    for basis_index, basis in enumerate(bases):
        if len(sampled) != basis_offsets[basis_index]:
            raise ValueError(
                f"basis {basis_index}: radial id offset {basis_offsets[basis_index]} "
                f"!= collected {len(sampled)}"
            )
        source_grid = np.asarray(basis.arrays["r"], dtype=np.float64)
        for orbital_index in range(len(basis.meta["orbitals"])):
            values = np.asarray(basis.arrays[f"radial_chi_{orbital_index}"], dtype=np.float64)
            sampled.append(_resample(values, source_grid, target_grid))
    return sampled


def _resample(values: np.ndarray, source_grid: np.ndarray, target_grid: np.ndarray) -> np.ndarray:
    """把 basis 自带的径向采样映到统一网格：网格对齐时逐点直取，否则三次样条重采样。

    支撑外（``r > source_grid[-1]``）补 0（basis 的径向函数按契约在 rcut 外为 0）；
    左端（源网格从 ``dr`` 起而目标网格从 0 起）按最左端值常数延拓。
    """
    aligned = source_grid.size <= target_grid.size and np.allclose(
        target_grid[: source_grid.size],
        source_grid,
        rtol=0.0,
        atol=1e-12 * max(1.0, float(target_grid[-1])),
    )
    if aligned:
        result = np.zeros(target_grid.size, dtype=np.float64)
        result[: source_grid.size] = values
        return result
    spline = CubicSpline(source_grid, values, extrapolate=False)
    result = np.asarray(spline(target_grid), dtype=np.float64)
    result[target_grid > source_grid[-1]] = 0.0
    result[target_grid < source_grid[0]] = values[0]
    return result
