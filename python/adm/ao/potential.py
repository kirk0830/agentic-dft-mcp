"""AO 势矩阵元（球求积路线，Python-only）：``<φ_μ|V|φ_ν>`` 的原子球格点求积。

路线依据 ADR-0073（候选 A）：场源＝调用方传入的实空间周期网格场 ``V(r)``（与 PW 参考同 buffer；
本模块**只消费场数组**，不自起 Poisson/vxc 核、不改 session）；每原子一球，球心＝ket 原子心、
半径＝ket 物种 ``rcut``（AO 契约径向函数 rcut 外恒零 ⇒ 球截断精确零误差，ADR-0073 D3）。
球格点/权重复用 :func:`adm.scf.quadrature.build_spherical_grid`（Treutler-M4 简化变体 ×
Lebedev，r² 已乘）；块内积复用 W1 :func:`adm.scf.quadrature.integrate_boxes`（共轭第一参）。

- **场插值上球**：复用 W2 周期均匀网格样条插值原语（:mod:`adm.scf.periodic_grid`，唯一实现、
  不另起插值核）；句柄按场刷新（场每 SCF 迭代变），在本次装配调用内建一次、对同调用各对复用。
  插值地板与选型依据见本卡自测记录（实测 ~1e-7 量级，网格加密按三次样条 h⁴ 收敛）。
- **AO 点求值**：径向＝基组 ``r``/``radial_chi_i`` 的三次样条查值（支撑外精确 0，与
  :mod:`adm.ao.two_center` 的重采样同口径）；角向复用 :func:`adm.ao.angular.calc_solid_harmonic`
  （唯一球谐核，无第二套 Gaunt/球谐/Lebedev）。
- **势块单位**：块 = ``⟨φ_μ|V_array|φ_ν⟩``，与传入场数组单位相同（线性、无隐式换算）。A1 动能
  双中心块是 ``−∇²``（Ry 制）；若场数组取自 PW/session 驻留场（Hartree），合流 ``H_eff=T+V`` 前由
  调用方在边界按 ``1 Ha = 2 Ry`` 换算（本模块不暗中改场值）。
- **球格点生命周期**：:class:`SphericalGridCache` 按“几何（positions/lattice/cutoffs）快照 +
  阶数”键控（沿 A1b 判据：同几何重复求解只建 1 次；几何改一位必重建，不复用旧表），非全局单例。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from adm.ao.angular import LEBEDEV_ORDERS, calc_solid_harmonic
from adm.ao_basis import AtomicOrbitalBasis
from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from adm.scf.quadrature import build_spherical_grid, integrate_boxes

__all__ = [
    "AoSphereGrid",
    "SphericalGridCache",
    "calc_sphere_orders",
    "assemble_potential_blocks",
]

#: 球阶选择规则常数（A2 实测钉死，见卡自测记录）：角度精确度余量（Lebedev 多项式精确次数；
#: 覆盖位移两中心轨道的角向内容 + 场带宽，实测 R≈4 Bohr 双中心对在 order 23 起 <1e-8）。
_ANGULAR_MARGIN = 16
#: 径向 Fejér-1 阶数下界（Treutler 简化变体对本仓平滑势已远超 1e-10）。
_RADIAL_FLOOR = 40


@dataclass(frozen=True)
class AoSphereGrid:
    """原子球求积格点/权重（T039；纯数据描述，零领域方法；点坐标相对球心）。"""

    radius: float
    radial_order: int
    angular_order: int
    points: np.ndarray
    weights: np.ndarray


class SphericalGridCache:
    """球格点表的几何/阶数键控缓存（T040；显式持有、非全局单例；生命周期＝当前键）。

    键 = ``(positions, lattice, cutoffs 的逐位快照, radial_order, angular_order)``（沿 A1b：
    调用时拷贝为不可变字节串，外部就地改数组不会静默复用旧表）；键变即重建并替换，无布尔 stale
    旗标。``build_count`` 记录重建次数（仅计数，无计时）。
    """

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._value: dict[float, AoSphereGrid] | None = None
        self.build_count = 0

    @property
    def key(self) -> tuple | None:
        """当前缓存条目对应的键；尚未构建时为 ``None``。"""
        return self._key

    def get(
        self,
        positions: np.ndarray,
        lattice: np.ndarray | None,
        cutoffs: np.ndarray,
        radial_order: int,
        angular_order: int,
    ) -> dict[float, AoSphereGrid]:
        """按几何/阶数键返回 ``{radius: AoSphereGrid}``；键同复用，键变重建。"""
        coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        radii = np.asarray(cutoffs, dtype=np.float64)
        if radii.shape != (coords.shape[0],):
            raise ValueError(f"cutoffs must be ({coords.shape[0]},), got {radii.shape}")
        if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
            raise ValueError("positions must be finite and cutoffs finite positive")
        radial = _check_order(radial_order, "radial_order")
        angular = _check_order(angular_order, "angular_order")
        key = _sphere_key(coords, lattice, radii, radial, angular)
        if self._key is not None and key == self._key:
            return self._value  # type: ignore[return-value]
        value: dict[float, AoSphereGrid] = {}
        for radius in np.unique(radii):
            points, weights = build_spherical_grid(radial, angular, float(radius))
            value[float(radius)] = AoSphereGrid(
                float(radius), radial, angular, points, weights
            )
        self._key = key
        self._value = value
        self.build_count += 1
        return value


def calc_sphere_orders(
    max_angular_momentum: int, field_g_max: float, cutoff_radius: float
) -> tuple[int, int]:
    """球阶选择规则：由 ``(lmax, G_max, rcut)`` 定 ``(radial_order, angular_order)``。

    依据（A2 实测，见卡自测记录）：势场在球内角度展开的有效阶约为 ``G_max·rcut``，
    两轨道角向乘积次数 ≤ ``2·lmax``，Lebedev order ``q`` 精确到 ``q`` 次 ⇒ 取最小满足
    ``q ≥ 2·lmax + ⌈G_max·rcut⌉ + 16`` 的档（余量含位移两中心轨道角向内容：R≈4 Bohr
    双中心对实测 order 23 起误差 <1e-8）；径向取
    ``max(40, 2·lmax + 20 + ⌈G_max·rcut⌉)``（Treutler 简化变体 + Fejér-1 实测误差 ≪1e-10）。

    Args
        max_angular_momentum: 轨道 ``l`` 上限（≥0 的整数）。
        field_g_max: 场带宽上界 ``G_max = sqrt(2·ecutrho)``（Bohr⁻¹，非负有限数）。
        cutoff_radius: 球半径（ket 物种 ``rcut``，Bohr，正有限数）。

    Returns
        ``(radial_order, angular_order)``：径向点数与 Lebedev order。

    Raises
        ValueError: 参数非法，或所需 Lebedev order 超出支持档表。
    """
    if isinstance(max_angular_momentum, bool) or int(max_angular_momentum) != max_angular_momentum:
        raise ValueError(f"max_angular_momentum must be an integer, got {max_angular_momentum!r}")
    limit = int(max_angular_momentum)
    if limit < 0:
        raise ValueError(f"max_angular_momentum must be >= 0, got {limit}")
    bandwidth = float(field_g_max)
    radius = float(cutoff_radius)
    if not np.isfinite(bandwidth) or bandwidth < 0.0:
        raise ValueError(f"field_g_max must be finite and >= 0, got {field_g_max!r}")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"cutoff_radius must be finite positive, got {cutoff_radius!r}")
    span = int(np.ceil(bandwidth * radius))
    required = 2 * limit + span + _ANGULAR_MARGIN
    angular_order = next((order for order in LEBEDEV_ORDERS if order >= required), None)
    if angular_order is None:
        raise ValueError(
            f"required Lebedev order {required} exceeds max supported {LEBEDEV_ORDERS[-1]}"
        )
    radial_order = max(_RADIAL_FLOOR, 2 * limit + 20 + span)
    return radial_order, angular_order


def assemble_potential_blocks(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    field_grid: np.ndarray,
    cell: np.ndarray,
    sphere_cache: SphericalGridCache,
    radial_order: int,
    angular_order: int,
    quadrature: object | None = None,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """按 ``(I, J, offset)`` 逐对装配势块 ``⟨φ_μ|V|φ_ν⟩``（球心＝ket 原子，半径＝ket rcut）。

    Args
        bases: 物种 basis 列表（``radial_grid`` 形态）。
        atom_basis: (natom,) 每原子 basis 下标。
        positions: (natom, 3) 坐标（Bohr）。
        lattice: (3, 3) 晶格（Bohr）或 ``None``（孤立分子；场仍按 ``cell`` 周期）。
        pairs: :func:`adm.ao.neighbors.build_neighbor_pairs` 的输出。
        field_grid: (nx, ny, nz) 实空间场 ``V(r)``（float64 C 连续；flat 的
            ``values.reshape(grid_shape)`` 为零拷贝视图；本模块不做缓冲拷贝）。
        cell: (3, 3) 场网格晶胞（行＝晶格矢，Bohr；周期体系须与 ``lattice`` 一致）。
        sphere_cache: :class:`SphericalGridCache`（setup 一次建、几何变重建）。
        radial_order, angular_order: 球阶（:func:`calc_sphere_orders` 的产物或显式值）。
        quadrature: W1 ``adm.pw.BoxQuadrature`` 句柄（setup 期建一次反复传；``None``＝本调用内临时建）。

    Returns
        ``{(atom_i, atom_j, offset_tuple): 块 (n_i, n_j)}``（键格式与
        :func:`adm.ao.blocks.assemble_pair_blocks` 一致，可直接经
        :func:`adm.ao.blocks.add_pair_blocks` 与 S/T 块合流）；``|R| ≥ rcut_i+rcut_j`` 的对跳过。

    Raises
        ValueError: 形状/参数非法、``cell`` 与 ``lattice`` 不一致、basis 缺 ``radial_grid`` 形态。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell_matrix = _field_cell(cell, lattice)
    cutoffs = np.asarray(
        [float(bases[int(index)].meta["rcut"]) for index in mapping.tolist()], dtype=np.float64
    )
    sphere_grids = sphere_cache.get(coords, lattice, cutoffs, radial_order, angular_order)
    evaluators, radial_offsets = _radial_evaluators(bases)
    interpolator = build_interpolator(field_grid, np.ascontiguousarray(cell_matrix))
    resolved_quadrature, _comm = _resolve_quadrature(quadrature)
    field_cache: dict[int, np.ndarray] = {}
    ket_cache: dict[int, np.ndarray] = {}
    first, second, offsets = pairs
    blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = offsets[pair_index]
        vector = coords[atom_j] + offset.astype(np.float64) @ cell_matrix - coords[atom_i]
        if float(np.linalg.norm(vector)) >= cutoffs[atom_i] + cutoffs[atom_j]:
            continue
        basis_i, basis_j = int(mapping[atom_i]), int(mapping[atom_j])
        sphere = sphere_grids[cutoffs[atom_j]]
        ket_values = ket_cache.get(atom_j)
        if ket_values is None:
            ket_values = _orbital_values(
                bases[basis_j], evaluators, radial_offsets[basis_j], sphere.points
            )
            ket_cache[atom_j] = ket_values
        field_values = field_cache.get(atom_j)
        if field_values is None:
            field_points = np.ascontiguousarray(sphere.points + coords[atom_j])
            field_values = np.asarray(interpolate_grid(interpolator, field_points))
            field_cache[atom_j] = field_values
        bra_values = _orbital_values(
            bases[basis_i], evaluators, radial_offsets[basis_i], sphere.points + vector
        )
        block = np.zeros((bra_values.shape[0], ket_values.shape[0]), dtype=np.float64)
        for column in range(ket_values.shape[0]):
            weighted = np.ascontiguousarray(field_values * ket_values[column])
            block[:, column] = integrate_boxes(
                resolved_quadrature,
                [sphere.points],
                [sphere.weights],
                [bra_values],
                [weighted],
            )[0]
        blocks[(atom_i, atom_j, tuple(int(value) for value in offset))] = block
    return blocks


def _check_order(order: int, name: str) -> int:
    if isinstance(order, bool) or int(order) != order or int(order) < 1:
        raise ValueError(f"{name} must be a positive integer, got {order!r}")
    return int(order)


def _sphere_key(
    coords: np.ndarray,
    lattice: np.ndarray | None,
    radii: np.ndarray,
    radial_order: int,
    angular_order: int,
) -> tuple:
    if lattice is None:
        lattice_key: tuple | None = None
    else:
        cell = np.asarray(lattice, dtype=np.float64)
        lattice_key = (cell.shape, np.ascontiguousarray(cell).tobytes())
    return (
        (coords.shape, np.ascontiguousarray(coords, dtype=np.float64).tobytes()),
        lattice_key,
        (radii.shape, np.ascontiguousarray(radii, dtype=np.float64).tobytes()),
        radial_order,
        angular_order,
    )


def _field_cell(cell: np.ndarray, lattice: np.ndarray | None) -> np.ndarray:
    matrix = np.asarray(cell, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"cell must be finite (3, 3), got shape {matrix.shape}")
    if lattice is not None:
        reference = np.asarray(lattice, dtype=np.float64)
        if reference.shape != (3, 3) or not np.allclose(reference, matrix, rtol=0.0, atol=1e-12):
            raise ValueError("cell must match lattice for periodic systems")
    return matrix


def _resolve_quadrature(quadrature: object | None) -> tuple[object, object | None]:
    if quadrature is not None:
        return quadrature, None
    import adm  # noqa: PLC0415（_core 是可选扩展：延迟到调用期访问）

    comm = adm.parallel.CommunicationDomain()
    return adm.pw.BoxQuadrature(comm), comm


def _radial_evaluators(
    bases: tuple | list,
) -> tuple[list[tuple[CubicSpline, float, float, float]], list[int]]:
    """每条径向函数一个 ``(样条, 源网格左端, 左端值, 支撑上界)``；返回与 per-basis 偏移。"""
    evaluators: list[tuple[CubicSpline, float, float, float]] = []
    offsets: list[int] = []
    for basis in bases:
        forms = basis.meta.get("forms", [])
        if "radial_grid" not in forms:
            raise ValueError(
                "potential needs the radial_grid form of the AO basis "
                f"(got forms={forms!r})"
            )
        offsets.append(len(evaluators))
        grid = np.asarray(basis.arrays["r"], dtype=np.float64)
        limit = min(float(basis.meta["rcut"]), float(grid[-1]))
        for orbital_index in range(len(basis.meta["orbitals"])):
            values = np.asarray(
                basis.arrays[f"radial_chi_{orbital_index}"], dtype=np.float64
            )
            evaluators.append(
                (CubicSpline(grid, values, extrapolate=False), float(grid[0]),
                 float(values[0]), limit)
            )
    return evaluators, offsets


def _eval_radial(
    evaluator: tuple[CubicSpline, float, float, float], distances: np.ndarray
) -> np.ndarray:
    spline, first_point, first_value, limit = evaluator
    values = np.where(distances > limit, 0.0, spline(distances))
    if first_point > 0.0:
        values = np.where(distances < first_point, first_value, values)
    return np.nan_to_num(np.asarray(values, dtype=np.float64))


def _orbital_values(
    basis: AtomicOrbitalBasis,
    evaluators: list[tuple[CubicSpline, float, float, float]],
    radial_offset: int,
    points: np.ndarray,
) -> np.ndarray:
    """basis 全部 AO 在 ``points`` 的值，形状 ``(n_func, npts)``（行序同系统布局）。"""
    radii = np.linalg.norm(points, axis=1)
    harmonics: dict[int, np.ndarray] = {}
    rows: list[np.ndarray] = []
    for orbital_index, orbital in enumerate(basis.meta["orbitals"]):
        angular = int(orbital["l"])
        harmonic = harmonics.get(angular)
        if harmonic is None:
            solid = calc_solid_harmonic(angular, points)
            if angular > 0:
                with np.errstate(divide="ignore", invalid="ignore"):
                    solid = solid / radii[:, np.newaxis] ** angular
                solid = np.where(radii[:, np.newaxis] > 0.0, solid, 0.0)
            harmonic = solid.T
            harmonics[angular] = harmonic
        radial = _eval_radial(evaluators[radial_offset + orbital_index], radii)
        rows.append(radial[np.newaxis, :] * harmonic)
    return np.ascontiguousarray(np.concatenate(rows, axis=0))
