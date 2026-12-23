"""通用 ⟨G|f⟩ 原子中心函数平面波投影核（GPU/cupy 后端，ADR-0052 D2/D3/D7 + A3）。

本模块是 :mod:`adm.scf.pwproj` 的 **cupy 同契约对应物**（公式与列序以 numpy 参考为权威）：
在 device 上从已驻留的 ``G+k`` 输入直接算出投影矩阵 ``P``，**零 host 参与数值计算**、
**零 G 规模 host↔device 搬运**（ADR-0053 D1；G 规模输入是 cupy 数组时全程留在设备上）。
小表（原子位置 / 径向表 / 网格 / 列序 indices）允许一次性 host→device 下行（ADR-0053 D2）。

    coeff[G, (l,ζ,m,a)] = 4π·(−i)^l · y_lm(Ĝ+k) · F_{lζ}(|G+k|) · e^{−i(G+k)·τ_a}
    F_{lζ}(q) = Σ_i (radial·r·rab)_i · j_l(q·r_i)

``radial`` 是 UPF 的 ``r·f(r)`` 文件原样（r× 约定不换算）。实球谐 convention 唯一权威
= ADR-0052 D2（无 Condon-Shortley、``m>0`` cos / ``m<0`` sin 全正号、``m`` 升序 −l..+l、
正交归一），角向 helper（连带勒让德 / 归一常数）直接复用 :mod:`adm.scf.spherical_harmonic`
的纯表达式（**不复制公式**，两份实现 convention 逐式同构）；零向量（``G+k=0``）处
``l≥1`` 置零、``l=0`` 取各向同性常数。

数值实现（三轨同形，ADR-0052 D7）：

- ``j_l``：``l=0,1`` 沿 numpy 显式式直移；``l≥2`` 按 :file:`include/adm/scf/bessel.h`
  的受控分支重写——``x<l`` 幂级数**固定项数**（``l + SERIES_TERM_MARGIN``）、``x≥l``
  向上递推**固定步数**（``l−1`` 步），分支用 ``cupy.where`` 合并。**无 device while 收敛
  循环、无布尔 mask 动态形状索引**（每一步都是定形 kernel）。
- SBT：按 ``chunk`` 分块 ``(chunk, nmesh)`` 求 ``j_l`` 后 ``@ integrand``——**禁物化
  ``(ng, nmesh)`` 稠密 j_l 表**（8 GB 显存预算，契约沿 ``bessel.h`` chunk=2048）。
- KB 列序：可选 ``column_indices`` 做 **device 列 gather**，其值直接来自 Python
  :class:`adm.session._atomic_radial_mapping.AtomicRadialFlattenedMapping` 的
  ``pwproj_column_indices()``（mapping 是列序单一权威，本模块**不做第二套排序生成器**）。

**不做**：GPU session 接线/槽位记账（25e-2b）、插值前端（留 Python，ADR-0052 A2.1）、
forces/stress 核（25e-2c）、KB 耦合矩阵组装。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

# 公式权威（numpy 参考）：通道 (l,ζ) 校验/排序与角向纯表达式只保留一份实现。
from .pwproj import _sorted_channels
from .spherical_harmonic import _associated_legendre, _real_harmonic_norm

if TYPE_CHECKING:
    import cupy as cp

__all__ = [
    "SBT_CHUNK",
    "calc_pwproj",
    "calc_radial_bessel_transform",
    "calc_real_spherical_harmonic",
    "calc_spherical_bessel",
]

#: SBT 分块行数（契约沿 ``include/adm/scf/bessel.h``；``2048 × nmesh × 8B`` ~16 MB/块）。
SBT_CHUNK = 2048
#: 幂级数固定项数余量：项数 = ``l + SERIES_TERM_MARGIN``（主机按 l 静态算出，无收敛判定）。
#: 实测收敛所需项数（相对 1e-17）≤ 0.8·l + 20 < l + 32（l = 2..150 全域扫描）。
SERIES_TERM_MARGIN = 32


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.pwproj_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def calc_spherical_bessel(angular_momentum: int, x: cp.ndarray | np.ndarray) -> cp.ndarray:
    """球贝塞尔函数 ``j_l(x)``（cupy device 版，契约同 :func:`adm.scf.bessel.calc_spherical_bessel`）。

    Args
        angular_momentum: ``l ≥ 0``。
        x: 无量纲自变量（cupy 数组或会被搬到设备一次的 numpy；**前置条件 x ≥ 0**，
            负值不做镜像补偿，沿 ``bessel.h`` 契约）。

    Returns
        与 ``x`` 同形的设备 float64 数组；``x=0`` 取解析极限（``j₀(0)=1``、``j_l>0(0)=0``）。

    Raises
        ValueError: ``l < 0``。
    """
    if angular_momentum < 0:
        raise ValueError(f"spherical Bessel needs l>=0, got l={angular_momentum}")
    cupy = _import_cupy()
    values = cupy.asarray(x, dtype=cupy.float64)
    if angular_momentum == 0:
        # sin(x)/x = sinc(x/π)，自动在 x=0 取 1（同 numpy 参考）。
        return cupy.sinc(values / cupy.pi)
    if angular_momentum == 1:
        near_zero = cupy.abs(values) < 1e-8
        safe = cupy.where(near_zero, 1.0, values)  # 避免 0/0 的 warning
        result = cupy.sin(safe) / safe**2 - cupy.cos(safe) / safe
        return cupy.where(near_zero, values / 3.0, result)  # j₁(x) ≈ x/3
    return _spherical_bessel_general(cupy, angular_momentum, values)


def _spherical_bessel_general(
    cupy, angular_momentum: int, values: cp.ndarray
) -> cp.ndarray:
    """``l≥2`` 分支调度（``x<l`` 级数 / ``x≥l`` 向上递推 / ``x=0`` 解析极限 0）。

    ``cupy.where`` 一次合并两分支（无布尔 mask 索引 ⇒ 无动态形状/每步同步）；
    级数分支对 ``x=0`` 给出精确 0（首项含 ``x^l``），与 numpy 参考的解析极限一致。
    """
    series_values = _spherical_bessel_series(cupy, angular_momentum, values)
    safe = cupy.where(values > 0.0, values, 1.0)  # 递推分支在 x=0 处被 where 丢弃，仅防 0/0
    recurrence_values = _spherical_bessel_recurrence(cupy, angular_momentum, safe)
    return cupy.where(values < angular_momentum, series_values, recurrence_values)


def _spherical_bessel_series(
    cupy, angular_momentum: int, values: cp.ndarray
) -> cp.ndarray:
    """``x<l`` 区幂级数，**固定项数** ``l + SERIES_TERM_MARGIN``（取代 numpy 的 while 收敛循环）。

    首项 ``x^l/(2l+1)!!`` 连乘，逐项比 ``−x²/(2k(2l+2k+1))``（公式同 ``bessel.py:62-79``）。
    多算的项已低于收敛阈（相对 1e-17）量级，不改变机器精度内的和。
    """
    lead = cupy.ones_like(values)
    for step in range(angular_momentum):
        lead *= values / (2.0 * step + 1.0)
    lead /= 2.0 * angular_momentum + 1.0
    term = lead
    total = lead
    negative_square = -(values * values)
    for index in range(1, angular_momentum + SERIES_TERM_MARGIN + 1):
        denominator = 2.0 * index * (2.0 * angular_momentum + 2.0 * index + 1.0)
        term = term * negative_square / denominator
        total = total + term
    return total


def _spherical_bessel_recurrence(
    cupy, angular_momentum: int, x: cp.ndarray
) -> cp.ndarray:
    """``x≥l`` 区向上递推（固定 ``l−1`` 步：``j_n = (2n−1)/x·j_{n−1} − j_{n−2}``）。"""
    previous = cupy.sin(x) / x
    current = (previous - cupy.cos(x)) / x
    for order in range(2, angular_momentum + 1):
        following = (2.0 * order - 1.0) / x * current - previous
        previous, current = current, following
    return current


def calc_real_spherical_harmonic(
    angular_momentum: int, magnetic: int, unit_vectors: cp.ndarray | np.ndarray
) -> cp.ndarray:
    """实球谐 ``y_lm(r̂)``（cupy device 版，一般 l；convention 权威 = ADR-0052 D2）。

    表达式逐式同构于 :func:`adm.scf.spherical_harmonic.calc_real_spherical_harmonic`；
    连带勒让德与归一常数复用 numpy 参考的纯表达式 helper（同一公式、换 cupy 数组后端）。
    零向量（``G+k=0``，取向无定义）处 ``l≥1`` 置零、``l=0`` 取各向同性常数。

    Args
        angular_momentum: ``l ≥ 0``。
        magnetic: ``m ∈ [−l, l]``。
        unit_vectors: (n, 3) 单位方向（**G+k 方向**；零向量按上述约定处理）。

    Returns
        (n,) 设备 float64 实球谐值。

    Raises
        ValueError: ``l < 0``、``|m| > l`` 或 ``unit_vectors`` 形状非 (n, 3)。
    """
    if angular_momentum < 0 or abs(magnetic) > angular_momentum:
        raise ValueError(
            f"need l>=0 and |m|<=l, got l={angular_momentum}, m={magnetic}"
        )
    cupy = _import_cupy()
    directions = cupy.asarray(unit_vectors, dtype=cupy.float64)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError(f"unit_vectors must be (n, 3), got {directions.shape}")
    cos_theta = directions[:, 2]
    sin_theta = cupy.sqrt(cupy.clip(1.0 - cos_theta**2, 0.0, None))
    phi = cupy.arctan2(directions[:, 1], directions[:, 0])
    order = abs(magnetic)
    legendre = _associated_legendre(order, angular_momentum, cos_theta, sin_theta)
    azimuthal = cupy.cos(order * phi) if magnetic >= 0 else cupy.sin(order * phi)
    values = _real_harmonic_norm(angular_momentum, magnetic, order) * legendre * azimuthal
    if angular_momentum >= 1:
        zero_vector = cupy.all(directions == 0.0, axis=1)
        values = cupy.where(zero_vector, 0.0, values)
    return values


def calc_radial_bessel_transform(
    integrand: cp.ndarray | np.ndarray,
    mesh_r: cp.ndarray | np.ndarray,
    angular_momentum: int,
    g_norm: cp.ndarray | np.ndarray,
    chunk: int = SBT_CHUNK,
) -> cp.ndarray:
    """离散球贝塞尔变换 ``f(q) = Σ_k integrand_k · j_l(q·r_k)``（cupy device 版）。

    契约同 :func:`adm.scf.bessel.calc_radial_bessel_transform`：权重折入 integrand、
    无 ``sqrt(2/π)`` 归一、``chunk`` 分块。峰值中间表 = ``(chunk, nmesh)``；
    **禁物化 (npt, nmesh) 稠密表**（``bessel.h`` 契约）。

    Args
        integrand: (nmesh,) 已含积分权重与 r 因子的被积函数。
        mesh_r: (nmesh,) 径向网格（Bohr）。
        angular_momentum: ``l``。
        g_norm: (npt,) 自变量 ``q``（Bohr⁻¹）。
        chunk: 分块行数（默认 2048；每块只物化 (chunk, nmesh) 的 j_l 表）。

    Returns
        (npt,) 设备 float64。

    Raises
        ValueError: integrand 与 mesh_r 形状不符或 ``chunk < 1``。
    """
    cupy = _import_cupy()
    values = cupy.asarray(g_norm, dtype=cupy.float64)
    radial = cupy.asarray(mesh_r, dtype=cupy.float64)
    source = cupy.asarray(integrand, dtype=cupy.float64)
    if radial.shape != source.shape:
        raise ValueError(f"integrand shape {source.shape} != mesh_r shape {radial.shape}")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    result = cupy.empty(values.shape[0], dtype=cupy.float64)
    for start in range(0, values.shape[0], chunk):
        block = values[start : start + chunk]
        bessel = calc_spherical_bessel(
            angular_momentum, block[:, None] * radial[None, :]
        )  # (chunk, nmesh)：分块中间表
        result[start : start + chunk] = bessel @ source
    return result


def calc_pwproj(
    channels: list[dict],
    atom_positions: cp.ndarray | np.ndarray,
    gk_cart: cp.ndarray | np.ndarray,
    mesh_r: cp.ndarray | np.ndarray,
    mesh_rab: cp.ndarray | np.ndarray,
    column_indices: np.ndarray | None = None,
    *,
    chunk: int = SBT_CHUNK,
) -> cp.ndarray:
    """⟨G+k|f⟩ 投影矩阵 ``P``（cupy device 版，契约同 :func:`adm.scf.pwproj.calc_pwproj`）。

    Args
        channels: list[dict]，每项 ``radial``=(nmesh,) ``r·f(r)`` 文件原样、
            ``angular_momentum``=l、``zeta_index``=ζ（同 l 内编号）；按 (l,ζ) 升序铺列。
        atom_positions: (natom, 3) 离子坐标（Bohr），本物种所有原子共享径向函数族；
            小表，numpy 一次性下行或直接传 cupy 设备数组（零拷贝）。
        gk_cart: (ng, 3) ``G+k``（Bohr⁻¹）；**传 cupy 设备数组**时零搬运
            （传 numpy 会被 ``cupy.asarray`` 搬到设备一次，仅便利/测试用）。
        mesh_r / mesh_rab: (nmesh,) 径向网格与积分权重（Bohr，原样不插值）。
        column_indices: 可选 (ncol,) 整数小表，语义同
            ``AtomicRadialFlattenedMapping.pwproj_column_indices()``（第 j 项 = KB 列 j 的
            pwproj 源列）；给出时输出按该序 device 列 gather（KB 列序），``None`` = pwproj 列序。
            本模块不做第二套列序排序，列序权威是 Python mapping（ADR-0055 D1）。
        chunk: SBT 分块行数（默认 2048）。

    Returns
        (ng, ncol) 设备 complex128，pwproj 列序（给出 ``column_indices`` 时为 KB 列序）。

    Raises
        ValueError: 输入形状不符、径向长度与网格不符、通道缺键或 l/ζ 非法、
            ``column_indices`` 形状/dtype/取值域非法。
    """
    cupy = _import_cupy()
    vectors = cupy.asarray(gk_cart, dtype=cupy.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"gk_cart must be (ng, 3), got {vectors.shape}")
    positions = _positions_device(cupy, atom_positions)
    radial_grid = cupy.asarray(mesh_r, dtype=cupy.float64)
    weights = cupy.asarray(mesh_rab, dtype=cupy.float64)
    if radial_grid.shape != weights.shape:
        raise ValueError(
            f"mesh_r shape {radial_grid.shape} != mesh_rab shape {weights.shape}"
        )

    ordered = _sorted_channels(channels)
    radial_table = _stack_radial_table(ordered, radial_grid.shape)
    norms, unit_vectors = _normalize_vectors(cupy, vectors)
    atom_phases = _atom_phases(cupy, vectors, positions)
    table_device = cupy.asarray(radial_table)  # 径向小表一次性下行

    column_count = sum(2 * l + 1 for l, _, _ in ordered) * atom_phases.shape[1]
    if column_count == 0:
        empty = cupy.zeros((vectors.shape[0], 0), dtype=cupy.complex128)
        return _gather_columns(cupy, empty, column_indices)
    projection = cupy.empty((vectors.shape[0], column_count), dtype=cupy.complex128)
    column = 0
    for index, (angular_momentum, _zeta, _radial) in enumerate(ordered):
        # 被积函数含两个 r：表自带一个 + 测度一个，再加 rab 权重（同 numpy 参考）。
        integrand = table_device[index] * radial_grid * weights
        radial_fourier = calc_radial_bessel_transform(
            integrand, radial_grid, angular_momentum, norms, chunk=chunk
        )
        column = _fill_channel(
            cupy,
            projection,
            column,
            angular_momentum,
            radial_fourier,
            norms,
            unit_vectors,
            atom_phases,
        )
    return _gather_columns(cupy, projection, column_indices)


def _stack_radial_table(
    ordered: list[tuple[int, int, np.ndarray]], grid_shape: tuple[int, ...]
) -> np.ndarray:
    """校验每通道径向表长度 == 网格长度，并堆成 (nchan, nmesh) 小表（host numpy）。"""
    for _l, _zeta, radial in ordered:
        if radial.shape != grid_shape:
            raise ValueError(
                f"radial shape {radial.shape} != mesh_r shape {grid_shape}"
            )
    if not ordered:
        return np.zeros((0, int(np.prod(grid_shape))), dtype=np.float64)
    return np.stack([radial for _l, _zeta, radial in ordered])


def _positions_device(cupy, atom_positions: cp.ndarray | np.ndarray) -> cp.ndarray:
    """原子位置小表 → device (natom, 3)（numpy 一次性下行；已驻留 cupy 数组零拷贝）。"""
    if isinstance(atom_positions, cupy.ndarray):
        positions = atom_positions.astype(cupy.float64, copy=False)
    else:
        positions = cupy.asarray(np.asarray(atom_positions, dtype=np.float64))
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    return positions


def _normalize_vectors(cupy, vectors: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """``|G+k|`` 与 safe-norm 单位方向（零向量方向留 0，不产生 0/0）。"""
    norms = cupy.linalg.norm(vectors, axis=1)
    safe_norm = cupy.where(norms > 0.0, norms, 1.0)
    return norms, vectors / safe_norm[:, None]


def _atom_phases(cupy, vectors: cp.ndarray, positions: cp.ndarray) -> cp.ndarray:
    """逐原子相位 ``e^{−i(G+k)·τ_a}``，返回 (ng, natom) 设备 complex128。"""
    return cupy.exp(-1j * (vectors @ positions.T))


def _fill_channel(
    cupy,
    projection: cp.ndarray,
    column: int,
    angular_momentum: int,
    radial_fourier: cp.ndarray,
    norms: cp.ndarray,
    unit_vectors: cp.ndarray,
    atom_phases: cp.ndarray,
) -> int:
    """铺一个 (l,ζ) 通道的列：``m=−l..+l`` 外层、atom 内层（``pwproj.py:74-83`` device 化）。

    返回下一个空列号。``G+k=0`` 且 ``l≥1`` 的列精确为 0（既有 zero-vector 口径）。
    """
    prefactor = 4.0 * np.pi * (-1j) ** angular_momentum
    positive_norm = norms > 0.0
    width = atom_phases.shape[1]
    for magnetic in range(-angular_momentum, angular_momentum + 1):
        harmonic = calc_real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
        channel_values = prefactor * harmonic * radial_fourier
        if angular_momentum > 0:
            channel_values = cupy.where(positive_norm, channel_values, 0.0)
        projection[:, column : column + width] = channel_values[:, None] * atom_phases
        column += width
    return column


def _gather_columns(
    cupy, projection: cp.ndarray, column_indices: np.ndarray | None
) -> cp.ndarray:
    """KB 列序 device 列 gather（``None`` = 原样 pwproj 列序；indices 为小表）。"""
    if column_indices is None:
        return projection
    if isinstance(column_indices, cupy.ndarray):
        indices = cupy.asnumpy(column_indices)  # 小表（rank 量级），一次性 host 校验
    else:
        indices = np.asarray(column_indices)
    if indices.ndim != 1:
        raise ValueError(f"column_indices must be (ncol,), got {indices.shape}")
    if indices.size and not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"column_indices dtype must be integer, got {indices.dtype}")
    if indices.size and (indices.min() < 0 or indices.max() >= projection.shape[1]):
        raise ValueError(
            f"column_indices out of range [0, {projection.shape[1]}): "
            f"[{indices.min()}, {indices.max()}]"
        )
    return projection[:, cupy.asarray(indices.astype(np.int64, copy=False))]
