"""径向双中心表（`AoTwoCenterTable`，T036）：键控 `(radial_a, radial_b, l)` 的 `S_l(R)/R^l` 样条表。

构建（setup 一次）：由 :class:`adm.ao_basis.AtomicOrbitalBasis` 的 ``radial_grid`` 形态取径向函数
→ 采样到统一网格 ``r_n = n·dr``（覆盖 ``[0, max(entry_cutoffs)]``，即“超过截断精确为零”的上界）
→ :func:`adm.ao.radial.calc_radial_fourier` 得 ``F_l(k)`` →
:func:`adm.ao.radial.calc_coupling_values` 得每个 ``(a, b, l, operator)`` 的 ``G_l(R)`` →
三次样条系数（端一阶导为 0，ABACUS 表同口径）。

位置无关：表只依赖径向函数与算符（I6a §3）；原子几何只在装配层消费。每项另有截断半径
``rcut_a + rcut_b``（超界值精确置 0 且求值侧不插值）。表不存裸 ``T_l(R)`` 而存 ``G_l(R)=T_l/R^l``
（味配正则立体谐 ``r^l·y_lm``）：``R→0`` 处 ``G_l`` 光滑（偶函数），样条插值不放大误差。

**单位（ADR-0088 D6）**：``"overlap"`` 与 ``"kb_overlap"`` 无量纲；
``"kinetic"`` 单位为 **Ha**（``−½∇²``）。:func:`adm.ao.radial.calc_coupling_values` 返回原始
``k²`` 积分（``−∇²``，Ry 数值），本模块建表处是**全链唯一** Ry→Ha 换算点（显式乘 ``0.5``），
下游一律直接消费 Ha 表值。

**布局（ADR-0088 D5）**：同族 S/T 表键 ``(radial_a, radial_b, l)`` 满足 ``radial_a ≤ radial_b``；
KB 投影交叉表（:mod:`adm.ao.kb`）键为**有序** ``(left_ao_radial, right_beta_radial, l)``，
不做左右交换，由 ``left_radial_family``/``right_radial_family`` 与右族元数据库区分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from adm.ao.radial import (
    OPERATOR_KINETIC,
    OPERATOR_OVERLAP,
    OPERATORS,
    calc_coupling_values,
    calc_radial_fourier,
)
from adm.ao_basis import AtomicOrbitalBasis

__all__ = [
    "AoTwoCenterTable",
    "build_two_center_table",
    "build_table_from_radials",
    "calc_profile_values",
    "calc_profile_values_batch",
    "calc_profile_derivatives_batch",
]

#: 建表默认径向步长（Bohr，ADR-0088 D8 用户指定）。
DEFAULT_STEP = 0.01
#: 交叉表标签：左族 = AO 径向通道、右族 = UPF KB β 径向通道（有序键）。
FAMILY_AO = "ao"
FAMILY_KB_BETA = "kb_beta"
#: KB 投影重叠算子标签（``p=0`` 重叠核，无量纲，Ha 制下无能量因子）。
OPERATOR_KB_OVERLAP = "kb_overlap"


@dataclass(frozen=True)
class AoTwoCenterTable:
    """径向双中心表（T036）：网格 + 样条系数 + 键表（纯数据，零领域方法）。

    字段
        ``radial_grid``: (n,) R 均匀网格（Bohr，``r_n = n·step``）。
        ``step``: 网格步长 ``dr``（Bohr）。
        ``operators``: 算子名元组（与 ``splines`` 第一维对齐）。
        ``keys``: ``(radial_a, radial_b, l)`` 元组，与 ``splines`` 第二维对齐；
            同族 S/T 表 ``radial_a ≤ radial_b``，交叉 KB 表为有序左右索引。
        ``splines``: (n_operators, n_keys, 4, n−1) 三次样条系数（scipy ``CubicSpline.c`` 序：
            ``c0·dx³ + c1·dx² + c2·dx + c3``）。
        ``entry_cutoffs``: (n_keys,) 每项截断半径 ``rcut_a + rcut_b``（Bohr）。
        ``radial_angular``: 左族每个径向函数 id 的角动量 ``l``。
        ``radial_rcut``: 左族每个径向函数 id 的截断半径（Bohr）。
        ``basis_radial_offsets``: 每个入参 left basis 的径向函数 id 起点。
        ``index``: ``(radial_a, radial_b, l) → keys 下标`` 反查表。
        ``left_radial_family`` / ``right_radial_family``: 左右族标签（默认同为 ``"ao"``，
            旧构造逐位不变；交叉 KB 表取 ``"ao"`` / ``"kb_beta"``）。
        ``right_radial_angular`` / ``right_radial_rcut`` / ``right_basis_offsets``:
            右族可选元数据（默认 ``None``；交叉 KB 表记录 β 通道的 ``l``、截断与逐物种起点）。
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
    left_radial_family: str = FAMILY_AO
    right_radial_family: str = FAMILY_AO
    right_radial_angular: tuple[int, ...] | None = None
    right_radial_rcut: tuple[float, ...] | None = None
    right_basis_offsets: tuple[int, ...] | None = None


def build_two_center_table(
    bases: tuple[AtomicOrbitalBasis, ...] | list[AtomicOrbitalBasis],
    step: float | None = DEFAULT_STEP,
    operators: tuple[str, ...] = OPERATORS,
) -> AoTwoCenterTable:
    """由若干 AO basis（``radial_grid`` 形态）构建径向双中心表（setup 一次）。

    Args
        bases: **物种 basis 列表**（不是原子列表；顺序与 ``blocks.calc_system_layout``
            的 ``atom_basis`` 下标一致），每项必须含 ``radial_grid`` 形态。
        step: 网格步长 ``dr``（Bohr，默认 ``0.01``；``None`` 时取首个 basis 的
            ``meta.radial_grid.dr`` 以向后兼容）。网格长度 ``N = ceil(max_cutoff/dr) + 1``，
            ``r_grid = n·dr`` 均匀且精确覆盖所有键的 ``entry_cutoffs``。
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
    resolved_step = _first_step(basis_list) if step is None else float(step)
    if not np.isfinite(resolved_step) or resolved_step <= 0.0:
        raise ValueError(f"step must be finite and > 0, got {step!r}")
    max_cutoff = max(radial_rcut) + max(radial_rcut)
    n_points = _grid_size(max_cutoff, resolved_step)
    grid = np.arange(n_points, dtype=np.float64) * resolved_step
    samples = _sample_radials(basis_list, tuple(offsets), grid)
    keys: list[tuple[int, int, int]] = []
    for radial_a in range(len(radial_angular)):
        for radial_b in range(radial_a, len(radial_angular)):
            first_l = abs(radial_angular[radial_a] - radial_angular[radial_b])
            for angular in range(first_l, radial_angular[radial_a] + radial_angular[radial_b] + 1, 2):
                keys.append((radial_a, radial_b, angular))
    return build_table_from_radials(
        left_samples=samples,
        left_angular=tuple(radial_angular),
        left_rcut=tuple(radial_rcut),
        right_samples=samples,
        right_angular=tuple(radial_angular),
        right_rcut=tuple(radial_rcut),
        step=resolved_step,
        operators=tuple(operators),
        keys=keys,
        basis_radial_offsets=tuple(offsets),
    )


def build_table_from_radials(
    left_samples: list[np.ndarray],
    left_angular: tuple[int, ...],
    left_rcut: tuple[float, ...],
    right_samples: list[np.ndarray],
    right_angular: tuple[int, ...],
    right_rcut: tuple[float, ...],
    step: float,
    operators: tuple[str, ...],
    keys: list[tuple[int, int, int]],
    basis_radial_offsets: tuple[int, ...],
    *,
    left_radial_family: str = FAMILY_AO,
    right_radial_family: str = FAMILY_AO,
    right_radial_angular: tuple[int, ...] | None = None,
    right_radial_rcut: tuple[float, ...] | None = None,
    right_basis_offsets: tuple[int, ...] | None = None,
) -> AoTwoCenterTable:
    """由左右两族在均匀网格 ``r_n = n·step`` 上的径向样本构建三次样条双中心表（唯一建表核）。

    S/T 同族表与 KB 交叉表共用本函数，避免第二套傅里叶/样条拟合实现。
    ``keys`` 为有序 ``(left_radial, right_radial, l)``；同族调用方给 ``left ≤ right``，
    交叉表调用方按左右族原序给键（禁交换）。

    Returns
        :class:`AoTwoCenterTable`；``"kinetic"`` 样条含唯一一次 ``×0.5``（Ry→Ha），
        ``"overlap"`` 与 ``"kb_overlap"`` 不缩放。
    """
    resolved_step = float(step)
    if not np.isfinite(resolved_step) or resolved_step <= 0.0:
        raise ValueError(f"step must be finite and > 0, got {step!r}")
    if not keys:
        raise ValueError("keys must not be empty")
    if len(left_samples) != len(left_angular) or len(left_samples) != len(left_rcut):
        raise ValueError("left radial metadata length mismatch")
    if len(right_samples) != len(right_angular) or len(right_samples) != len(right_rcut):
        raise ValueError("right radial metadata length mismatch")
    n_points = left_samples[0].size
    if n_points < 3:
        raise ValueError(f"grid too coarse: n_points={n_points}")
    for sample in list(left_samples) + list(right_samples):
        if np.asarray(sample, dtype=np.float64).shape != (n_points,):
            raise ValueError(f"radial sample shape mismatch: expected ({n_points},)")
    max_cutoff = max(left_rcut) + max(right_rcut)
    grid = np.arange(n_points, dtype=np.float64) * resolved_step
    if grid[-1] < max_cutoff - 1e-12 * max(1.0, max_cutoff):
        raise ValueError(
            f"radial grid ends at {grid[-1]} < max entry cutoff {max_cutoff}"
        )
    left_fourier = [
        calc_radial_fourier(np.asarray(sample, dtype=np.float64), int(angular), resolved_step)
        for sample, angular in zip(left_samples, left_angular)
    ]
    right_fourier = (
        left_fourier
        if right_samples is left_samples
        else [
            calc_radial_fourier(np.asarray(sample, dtype=np.float64), int(angular), resolved_step)
            for sample, angular in zip(right_samples, right_angular)
        ]
    )
    profiles: list[list[np.ndarray]] = [[] for _ in operators]
    cutoffs: list[float] = []
    for radial_a, radial_b, angular in keys:
        if not (0 <= radial_a < len(left_fourier) and 0 <= radial_b < len(right_fourier)):
            raise ValueError(f"key {(radial_a, radial_b, angular)} out of radial range")
        cutoff = float(left_rcut[radial_a]) + float(right_rcut[radial_b])
        cutoffs.append(cutoff)
        for operator_id, operator in enumerate(operators):
            # KB 交叉标签复用同一 p=0 重叠核，不另写第二套径向求积。
            radial_operator = OPERATOR_OVERLAP if operator == OPERATOR_KB_OVERLAP else operator
            values = calc_coupling_values(
                left_fourier[radial_a], right_fourier[radial_b], angular, resolved_step, radial_operator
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
        radial_angular=tuple(int(value) for value in left_angular),
        radial_rcut=tuple(float(value) for value in left_rcut),
        basis_radial_offsets=tuple(int(value) for value in basis_radial_offsets),
        index=index,
        left_radial_family=left_radial_family,
        right_radial_family=right_radial_family,
        right_radial_angular=(
            None if right_radial_angular is None else tuple(int(v) for v in right_radial_angular)
        ),
        right_radial_rcut=(
            None if right_radial_rcut is None else tuple(float(v) for v in right_radial_rcut)
        ),
        right_basis_offsets=right_basis_offsets,
    )


def calc_profile_values(
    table: AoTwoCenterTable, radius: float, operator: str
) -> np.ndarray:
    """``table.keys`` 各键在 ``radius`` 处的表值 ``G_l(radius)``（按 ``table.keys`` 顺序）。

    标量入口仅作 :func:`calc_profile_values_batch` 的单元素薄封装（唯一套样条求值代码）。
    ``radius`` 超过该键截断半径（``rcut_a + rcut_b``）时该键精确为 0（不插值）。

    Args
        table: :class:`AoTwoCenterTable`。
        radius: 原子间距（Bohr，``≥ 0``）。
        operator: 表内算子名（``"overlap"`` / ``"kinetic"`` / ``"kb_overlap"``）。

    Returns
        (n_keys,) float64。

    Raises
        ValueError: 未知算子名或 ``radius`` 非法。
    """
    return calc_profile_values_batch(table, np.array([float(radius)]), operator)[0]


def calc_profile_values_batch(
    table: AoTwoCenterTable,
    radii: np.ndarray,
    operator: str,
    key_indices: np.ndarray | None = None,
) -> np.ndarray:
    """批量求值 ``G_l(R)``（同一三次样条多项式；``calc_profile_values`` 的唯一实现）。

    Args
        table: :class:`AoTwoCenterTable`（同族 S/T 或交叉 KB 表）。
        radii: (n_radii,) 距离数组（Bohr，``R ≥ 0`` 且有限）；支持空数组。
        operator: 表内算子名；交叉 KB 表传 ``"kb_overlap"``，行号经
            ``table.index[(left_radial, right_beta, l)]`` 或 ``key_indices`` 选取。
        key_indices: 可选 (n_selected,) 键行下标，仅返回这些键（按给定顺序）。

    Returns
        (n_radii, n_keys) 或 (n_radii, n_selected) float64；``R > entry_cutoffs[key]``
        或 ``R ≥ radial_grid[-1]`` 严格 0.0（与标量入口截断语义逐位一致）。

    Raises
        ValueError: 未知算子、维度非法、``R < 0`` 或含 NaN/Inf、``key_indices`` 越界。
    """
    operator_id = _operator_position(table, operator)
    distance = np.asarray(radii, dtype=np.float64)
    if distance.ndim != 1:
        raise ValueError(f"radii must be 1-D, got shape {distance.shape}")
    if distance.size and (np.any(distance < 0.0) or not np.all(np.isfinite(distance))):
        raise ValueError("radii must be finite and >= 0")
    coefficients, cutoffs = _select_rows(table, operator_id, key_indices)
    n_keys = coefficients.shape[0]
    values = np.zeros((distance.size, n_keys), dtype=np.float64)
    if distance.size == 0 or n_keys == 0:
        return values
    active = distance < table.radial_grid[-1]
    if not np.any(active):
        return values
    active_r = distance[active]
    interval = np.minimum(
        np.floor(active_r / table.step).astype(np.int64), table.radial_grid.size - 2
    )
    local = active_r - interval * table.step
    c0 = coefficients[:, 0, interval].T
    c1 = coefficients[:, 1, interval].T
    c2 = coefficients[:, 2, interval].T
    c3 = coefficients[:, 3, interval].T
    sampled = ((c0 * local[:, np.newaxis] + c1) * local[:, np.newaxis] + c2) * local[:, np.newaxis] + c3
    values[active] = np.where(
        active_r[:, np.newaxis] <= cutoffs[np.newaxis, :], sampled, 0.0
    )
    return values


def calc_profile_derivatives_batch(
    table: AoTwoCenterTable,
    radii: np.ndarray,
    operator: str,
    key_indices: np.ndarray | None = None,
) -> np.ndarray:
    """批量解析导数 ``dG_l/dR``（对同一 ``c0·dx³+c1·dx²+c2·dx+c3`` 样条逐项求导）。

    ``d/dx`` 得 ``3·c0·dx² + 2·c1·dx + c2``（因 ``dx/dR = 1``）；截断外严格 0.0。
    供位置导数/力链消费，禁对查表值做位置有限差分。

    单位
        ``"overlap"`` 与 ``"kb_overlap"``: Bohr⁻¹；``"kinetic"``: Ha/Bohr。

    Args / Returns / Raises
        同 :func:`calc_profile_values_batch`，返回 ``(n_radii, n_keys)`` 或
        ``(n_radii, n_selected)`` 的 ``dG_l/dR``。
    """
    operator_id = _operator_position(table, operator)
    distance = np.asarray(radii, dtype=np.float64)
    if distance.ndim != 1:
        raise ValueError(f"radii must be 1-D, got shape {distance.shape}")
    if distance.size and (np.any(distance < 0.0) or not np.all(np.isfinite(distance))):
        raise ValueError("radii must be finite and >= 0")
    coefficients, cutoffs = _select_rows(table, operator_id, key_indices)
    n_keys = coefficients.shape[0]
    values = np.zeros((distance.size, n_keys), dtype=np.float64)
    if distance.size == 0 or n_keys == 0:
        return values
    active = distance < table.radial_grid[-1]
    if not np.any(active):
        return values
    active_r = distance[active]
    interval = np.minimum(
        np.floor(active_r / table.step).astype(np.int64), table.radial_grid.size - 2
    )
    local = active_r - interval * table.step
    c0 = coefficients[:, 0, interval].T
    c1 = coefficients[:, 1, interval].T
    c2 = coefficients[:, 2, interval].T
    sampled = (3.0 * c0 * local[:, np.newaxis] + 2.0 * c1) * local[:, np.newaxis] + c2
    values[active] = np.where(
        active_r[:, np.newaxis] <= cutoffs[np.newaxis, :], sampled, 0.0
    )
    return values


def _select_rows(
    table: AoTwoCenterTable, operator_id: int, key_indices: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    coefficients = table.splines[operator_id]
    cutoffs = table.entry_cutoffs
    if key_indices is not None:
        selected = np.asarray(key_indices, dtype=np.int64)
        if selected.ndim != 1:
            raise ValueError(f"key_indices must be 1-D, got shape {selected.shape}")
        if selected.size and (selected.min() < 0 or selected.max() >= coefficients.shape[0]):
            raise ValueError("key_indices out of range")
        return coefficients[selected], cutoffs[selected]
    return coefficients, cutoffs


def _grid_size(max_cutoff: float, step: float) -> int:
    """确保 ``r_grid[-1] ≥ max_cutoff`` 且步长**恰为** ``step``（不偷偷调整 ``dr``）。"""
    return max(3, int(np.ceil(max_cutoff / step)) + 1)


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
