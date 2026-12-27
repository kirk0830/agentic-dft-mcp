"""AO 共动球格点点集（T044）与周期 Becke-tanh 划分及解析位置导数（纯 Python）。

空间/布局与单位契约（显式入参，无隐含全局状态）：
- ``offsets`` (npts, 3) float64 为各点相对其归属中心原子的笛卡尔偏移 ``u``（Bohr），
  ``base_weights`` (npts,) float64 为基础体积权重 ``w_base``（Bohr³，**已含 r²**，
  由 :func:`adm.scf.quadrature.build_spherical_grid` 产出，消费方严禁再乘 r²），
  ``center_of_point`` (npts,) int64 为归属中心在原胞 ``atom_positions`` 中的序号；
  绝对点 ``r_g = atom_positions[center_of_point[g]] + offsets[g]``（Bohr）。
- ``lattice`` (3, 3) float64 行为晶格矢量 ``a_i``（Bohr）；``positions`` (natom, 3) Bohr。
- 周期 Becke-tanh 划分：枚举镜像中心 ``c_{a,L} = τ_a + L·lattice``（``L`` 在
  ``[-image_shell, image_shell]^3`` 内），对点 ``r_g`` 与每个镜像中心 ``b``：
  ``d_{gb} = |r_g − c_b|``，``r_{bc} = |c_b − c_c|``，
  ``x_{gbc} = (d_{gb} − d_{gc}) / r_{bc}``（``c = b`` 时 0），
  ``f_{gbc} = 0.5·(1 − tanh(s·x_{gbc}))``，``u_{gb} = Π_{c≠b} f_{gbc}``；
  在 log 域用 ``logaddexp`` 与 ``logsumexp`` 归一化（避免连乘下溢到全零）：
  ``w_img[g, b] = u_{gb} / Σ_{b'} u_{gb'}``，按原胞归属原子聚合
  ``p[g, a] = Σ_{b_img 属于 a} w_img[g, b_img]``，故 ``Σ_a p[g, a] = 1``（<1e-14）。
  因 ``p`` 已对全部参与镜像中心求和，它是晶格周期函数；在每原子共动球格点
  ``(A, p)`` 上以 ``w_base · p_A(r)`` 积分周期场，等价于对全空间所有原子镜像球的
  无权重重叠积分按周期折叠求和（常数场积分趋近晶胞体积 Ω）。
- 加权导数 ``D[B, k] = ∂/∂τ_{B,k} [ Σ_{g,a} coeff_weights[g, a] · p[g, a] ]``：
  同一原子 ``B`` 的全部镜像位置 ``τ_B + L`` 随 ``τ_B`` 同步平移，解析链式包含全部
  镜像中心贡献并在原胞 ``B`` 上聚合（符号与镜像移动规则由中心差分 FD 钉死）。
  推导使用 ``∂log f_{gbc}/∂c_b = 2s·(1−f_{gbc})·(E_{gb} + x_{gbc}·V_{bc}) / r_{bc}``
  与 ``∂log f_{gbc}/∂c_c = −2s·(1−f_{gbc})·(E_{gc} + x_{gbc}·V_{bc}) / r_{bc}``，其中
  ``E_{gb} = (r_g − c_b)/d_{gb}``、``V_{bc} = (c_b − c_c)/r_{bc}``；
  按 chunk 分块，内存 ``O(npts·natom)``，不构造四维张量。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from adm.scf.quadrature import build_spherical_grid

__all__ = [
    "AoCoMovingPointSet",
    "build_ao_co_moving_point_set",
    "co_moving_points",
    "calc_becke_partition",
    "calc_becke_partition_weighted_derivative",
]

#: 单块 ``(n_rows, n_img)`` 临时数组元素上限（控制峰值内存，约 2 MiB / 实数组）。
_CHUNK_ELEMENT_BUDGET = 250000


@dataclass(frozen=True)
class AoCoMovingPointSet:
    """多壳刚性共动求积点集元数据（T044；纯数据描述，零领域方法，不含绝对坐标）。"""

    offsets: np.ndarray
    base_weights: np.ndarray
    center_of_point: np.ndarray
    partition: str = "becke"
    partition_param: float = 1.0
    radial_order: int = 45
    angular_order: int = 17
    shell_radii: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )


def build_ao_co_moving_point_set(
    atom_radii: np.ndarray,
    radial_order: int = 45,
    angular_order: int = 17,
    partition: str = "becke",
    partition_param: float = 1.0,
) -> AoCoMovingPointSet:
    """合并各原子共动球格点为单一刚性点集记录（T044）。

    Args:
        atom_radii: (natom,) 每原子球格点外半径（Bohr，有限正数；调用方显式传入，无暗设）。
        radial_order: 径向点数（正整数）。
        angular_order: Lebedev order（正整数，取值由 scipy 支持表决定）。
        partition: 划分函数种类，目前仅 ``"becke"``。
        partition_param: Becke-tanh 缩放 ``s``（有限正数，默认 1.0）。

    Returns:
        :class:`AoCoMovingPointSet`：各壳点按原子序号分段连续，``base_weights`` 已含 r²。

    Raises:
        ValueError: 半径/阶数/参数非法或 ``partition`` 不支持。
    """
    radii = np.asarray(atom_radii, dtype=np.float64)
    if radii.ndim != 1 or radii.size == 0 or not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise ValueError(f"atom_radii must be finite positive (natom,), got {atom_radii!r}")
    radial = _check_positive_int(radial_order, "radial_order")
    angular = _check_positive_int(angular_order, "angular_order")
    if partition != "becke":
        raise ValueError(f"unsupported partition {partition!r}; only 'becke' is implemented")
    scale = float(partition_param)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"partition_param must be finite positive, got {partition_param!r}")

    offsets_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    centers_list: list[np.ndarray] = []
    for atom, radius in enumerate(radii):
        points, weights = build_spherical_grid(radial, angular, float(radius))
        offsets_list.append(points)
        weights_list.append(weights)
        centers_list.append(np.full(points.shape[0], atom, dtype=np.int64))
    return AoCoMovingPointSet(
        offsets=np.ascontiguousarray(np.concatenate(offsets_list, axis=0), dtype=np.float64),
        base_weights=np.ascontiguousarray(np.concatenate(weights_list, axis=0), dtype=np.float64),
        center_of_point=np.ascontiguousarray(np.concatenate(centers_list, axis=0), dtype=np.int64),
        partition=partition,
        partition_param=scale,
        radial_order=radial,
        angular_order=angular,
        shell_radii=np.ascontiguousarray(radii, dtype=np.float64),
    )


def co_moving_points(points_set: AoCoMovingPointSet, atom_positions: np.ndarray) -> np.ndarray:
    """由刚性共动点集与当前原子坐标生成绝对点 ``r_g = τ_{center[g]} + u_g``（Bohr）。

    位置更新只重算绝对坐标，不重建 :func:`build_spherical_grid` 的相对偏移与权重。
    """
    coords = _as_positions(atom_positions, allow_empty=False)
    center = np.asarray(points_set.center_of_point, dtype=np.int64)
    offset = np.asarray(points_set.offsets, dtype=np.float64)
    if center.ndim != 1 or offset.ndim != 2 or offset.shape[1] != 3 or center.shape[0] != offset.shape[0]:
        raise ValueError("inconsistent center_of_point/offsets in point set")
    if center.size and (center.min() < 0 or center.max() >= coords.shape[0]):
        raise ValueError("center_of_point exceeds number of atoms")
    return np.ascontiguousarray(coords[center] + offset, dtype=np.float64)


def calc_becke_partition(
    points: np.ndarray,
    atom_positions: np.ndarray,
    lattice: np.ndarray,
    s: float = 1.0,
    image_shell: int = 2,
    chunk_size: int = 2048,
) -> np.ndarray:
    """周期 Becke-tanh 划分权重 ``p``，形状 ``(npts, natom)`` float64，行和 1（<1e-14）。

    镜像壳 ``image_shell`` 显式传入；须保证加倍壳时 ``max|Δp| < 1e-12``（大球半径可增大）。
    """
    geometry = _partition_geometry(points, atom_positions, lattice, s, image_shell, chunk_size)
    coords, centers, home, natom, r_bc, unit_bc, rows = geometry
    onehot = _home_indicator(home, natom)
    result = np.zeros((coords.shape[0], natom), dtype=np.float64)
    for begin in range(0, coords.shape[0], rows):
        end = min(begin + rows, coords.shape[0])
        weight, _, _ = _chunk_log_weights(
            coords[begin:end], centers, r_bc, unit_bc, s
        )
        result[begin:end] = weight @ onehot
    return result


def calc_becke_partition_weighted_derivative(
    points: np.ndarray,
    coeff_weights: np.ndarray,
    atom_positions: np.ndarray,
    lattice: np.ndarray,
    s: float = 1.0,
    image_shell: int = 2,
    chunk_size: int = 2048,
) -> np.ndarray:
    """加权收缩的解析位置导数 ``D[B, k] = ∂/∂τ_{B,k} Σ_{g,a} coeff_weights[g,a] p[g,a]``。

    Args:
        points: (npts, 3) 求值点（Bohr）。
        coeff_weights: (npts, natom) 每个原胞点与原子的收缩系数（调用方持有的标量场权重）。
        atom_positions: (natom, 3) 原胞原子坐标（Bohr）。
        lattice: (3, 3) 晶格矢量（行，Bohr）。
        s, image_shell, chunk_size: 同 :func:`calc_becke_partition`。

    Returns:
        (natom, 3) float64，单位 Bohr⁻¹（若 ``coeff_weights`` 含能量量纲则为 Ha/Bohr）。

    Raises:
        ValueError: 形状/参数非法或含 NaN/Inf。
    """
    geometry = _partition_geometry(points, atom_positions, lattice, s, image_shell, chunk_size)
    coords, centers, home, natom, r_bc, unit_bc, rows = geometry
    weights = np.asarray(coeff_weights, dtype=np.float64)
    if weights.shape != (coords.shape[0], natom) or not np.all(np.isfinite(weights)):
        raise ValueError(
            f"coeff_weights must be finite ({coords.shape[0]}, {natom}), got {weights.shape}"
        )
    onehot = _home_indicator(home, natom)
    derivative = np.zeros((natom, 3), dtype=np.float64)
    for begin in range(0, coords.shape[0], rows):
        end = min(begin + rows, coords.shape[0])
        chunk_points = coords[begin:end]
        chunk_weights = weights[begin:end]
        weight_img, dist, unit_gb = _chunk_log_weights(
            chunk_points, centers, r_bc, unit_bc, s
        )
        weighted_home = chunk_weights[:, home]
        charge = np.einsum("gb,gb->g", weight_img, weighted_home)
        centered = weight_img * (weighted_home - charge[:, None])
        chunk_derivative = np.zeros((natom, 3), dtype=np.float64)
        for image in range(centers.shape[0]):
            x_val, factor, geom_off = _chunk_pair_terms(dist, image, unit_gb, r_bc, unit_bc, s)
            geom_own = (
                unit_gb[:, image:image + 1, :]
                + x_val[:, :, None] * unit_bc[image][None, :, :]
            )
            geom_own[:, image, :] = 0.0
            own = np.einsum("g,gc,gck->k", centered[:, image], factor, geom_own)
            chunk_derivative[home[image]] += own
            contraction = np.einsum(
                "g,gck->ck", centered[:, image], factor[:, :, None] * geom_off
            )
            contraction[image, :] = 0.0
            chunk_derivative -= onehot.T @ contraction
        derivative += chunk_derivative
    return derivative


def _chunk_log_weights(
    chunk_points: np.ndarray,
    centers: np.ndarray,
    r_bc: np.ndarray,
    unit_bc: np.ndarray,
    s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(w_img, dist, unit_gb)``：归一化镜像权重、点—镜像距离与单位方向。"""
    diff = chunk_points[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    safe_dist = np.where(dist > 0.0, dist, 1.0)
    unit_gb = np.divide(diff, safe_dist[:, :, None])
    unit_gb *= (dist > 0.0)[:, :, None]
    n_images = centers.shape[0]
    log_u = np.empty((chunk_points.shape[0], n_images), dtype=np.float64)
    for image in range(n_images):
        x_val = (dist[:, image:image + 1] - dist) / r_bc[image][None, :]
        log_f = -np.logaddexp(0.0, 2.0 * s * x_val)
        log_u[:, image] = log_f.sum(axis=1) - log_f[:, image]
    log_w = log_u - logsumexp(log_u, axis=1, keepdims=True)
    weight_img = np.exp(log_w)
    weight_img /= weight_img.sum(axis=1, keepdims=True)
    return weight_img, dist, unit_gb


def _chunk_pair_terms(
    dist: np.ndarray,
    image: int,
    unit_gb: np.ndarray,
    r_bc: np.ndarray,
    unit_bc: np.ndarray,
    s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """单镜像 ``b`` 的 ``x_{gbc}``、``2s·(1−f_{gbc})/r_{bc}`` 与 ``E_{gc}+x·V_{bc}``。"""
    x_val = (dist[:, image:image + 1] - dist) / r_bc[image][None, :]
    one_minus_f = np.exp(-np.logaddexp(0.0, -2.0 * s * x_val))
    factor = (2.0 * s * one_minus_f) / r_bc[image][None, :]
    factor[:, image] = 0.0
    geom = unit_gb + x_val[:, :, None] * unit_bc[image][None, :, :]
    geom[:, image, :] = 0.0
    return x_val, factor, geom


def _partition_geometry(
    points: np.ndarray,
    atom_positions: np.ndarray,
    lattice: np.ndarray,
    s: float,
    image_shell: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, int]:
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"points must be finite (npts, 3), got shape {coords.shape}")
    positions = _as_positions(atom_positions, allow_empty=False)
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 0.0:
        raise ValueError(f"lattice must be finite invertible (3, 3), got {lattice!r}")
    scale = float(s)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"s must be finite positive, got {s!r}")
    if isinstance(image_shell, bool) or int(image_shell) != image_shell or int(image_shell) < 0:
        raise ValueError(f"image_shell must be a non-negative integer, got {image_shell!r}")
    if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

    shell = int(image_shell)
    grid = np.stack(
        np.meshgrid(
            np.arange(-shell, shell + 1, dtype=np.int64),
            np.arange(-shell, shell + 1, dtype=np.int64),
            np.arange(-shell, shell + 1, dtype=np.int64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    shifts = grid.astype(np.float64) @ cell
    natom = positions.shape[0]
    centers = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    home = np.tile(np.arange(natom, dtype=np.int64), grid.shape[0])
    delta = centers[:, None, :] - centers[None, :, :]
    raw_r = np.linalg.norm(delta, axis=-1)
    offdiag = ~np.eye(centers.shape[0], dtype=bool)
    safe_r = np.where(offdiag, raw_r, 1.0)
    unit_bc = np.divide(delta, safe_r[:, :, None]) * offdiag[:, :, None]
    rows = max(1, min(int(chunk_size), _CHUNK_ELEMENT_BUDGET // max(centers.shape[0], 1)))
    return coords, centers, home, natom, safe_r, unit_bc, rows


def _home_indicator(home: np.ndarray, natom: int) -> np.ndarray:
    """(n_img, natom) 指示矩阵：镜像中心 → 原胞归属原子。"""
    onehot = np.zeros((home.shape[0], natom), dtype=np.float64)
    onehot[np.arange(home.shape[0]), home] = 1.0
    return onehot


def _as_positions(atom_positions: np.ndarray, *, allow_empty: bool) -> np.ndarray:
    coords = np.atleast_2d(np.asarray(atom_positions, dtype=np.float64))
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"positions must be finite (natom, 3), got shape {coords.shape}")
    if not allow_empty and coords.shape[0] == 0:
        raise ValueError("positions must contain at least one atom")
    return coords


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)
