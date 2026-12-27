"""G-A 通用任意点集紧凑 Lagrange stencil 与 ``W`` / ``Wᵀ`` 原语（ADR-0085 A3.3 G-A）。

**算符中立**：点集完全由调用方给的笛卡尔坐标决定（不读内置球格点/盒元数据，不写
``spherical_upload_*`` 槽）；紧凑表只驻留 ``(N, 24)`` 一维 Lagrange 权 + ``(N, 3)`` 基格点下标
（字节账 ``24·N·8 + 3·N·8``，不物化 ``512·N`` 平铺大表；恰在节点上的点退化为单权 1）。

**三轨**：threads = C++ ``points_compact_gather`` / ``points_compact_scatter`` ＋既有
``fft_g_to_grid`` / ``fft_grid_to_g``；GPU = device ``sparse_points_gather`` /
``sparse_points_scatter_add`` ＋既有 cuFFT；MPI = server 属主空间分治域核（窄 halo 平面交换，
点值规模小 allreduce，零全网格集合通信；输出仅 ``output_space='g'``）。

**互伴口径**：记 ``W = S ∘ P``（``S`` = 紧凑 gather，``P = fft_g_to_grid = npt·ifftn``）。
无权重内积下 ``W† = P† Sᵀ`` 且 ``P† = npt·Q``（``Q = fft_grid_to_g = fftn/npt``）⇒
``stencil_scatter_points(output_space='g', scale=None)`` 取 ``scale = prod(grid_shape)``，
此时 ``<Wψ, φ>_points == <ψ, W†φ>_G`` 逐位成立（``<a,b> = Σ conj(a)·b``，**无** ``1/npt`` 或
``volume`` 权重）。``scale`` 显式覆盖可返回 ``w_adjoint_box_to_g`` 同口径（省 ``npt`` 因子）。

**生命期 / 数据面（ADR-0056）**：表本体 owner = 本会话注册表（Python dict 小数组，含只读读回
:func:`point_stencil_tables`）＋ MPI 轨 server 端 token 副本（按 token 复用，不重传）；GPU 轨
device 副本随 token 缓存一次。表随 setup/clean 失效（网格形状/晶格校验不符即显式 ``ValueError``）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "build_point_stencil",
    "point_stencil_tables",
    "stencil_gather_points",
    "stencil_scatter_points",
]

#: MCP→session 的插值模式（枚举单维分派；节点精确命中的单权退化属同一 ``lagrange8`` 路径）。
_STENCIL_MODES = ("lagrange8",)
_AXIS_NODES = 8
_WEIGHTS_PER_POINT = 24
_BASES_PER_POINT = 3
_REGISTRY_ATTR = "_point_stencils"
_TOKEN_SERIAL_ATTR = "_point_stencil_serial"
_SPACES = ("g", "grid")


def _owner(session: object) -> object:
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _registry(owner: object) -> dict:
    registry = getattr(owner, _REGISTRY_ATTR, None)
    if registry is None:
        registry = {}
        setattr(owner, _REGISTRY_ATTR, registry)
    return registry


def _grid_shape(session: object) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))  # type: ignore[attr-defined]


def _resolve(session: object, stencil: object) -> dict:
    token = stencil.get("token") if isinstance(stencil, dict) else stencil
    if not isinstance(token, str) or not token:
        raise ValueError("stencil 须为 token 字符串或含 token 的 descriptor dict")
    entry = _registry(_owner(session)).get(token)
    if entry is None:
        raise ValueError(f"未知 stencil token {token!r}（须先 build_point_stencil）")
    if tuple(entry["grid_shape"]) != _grid_shape(session):
        raise ValueError(
            f"stencil token {token!r} 建于网格 {tuple(entry['grid_shape'])}，与当前会话网格 "
            f"{_grid_shape(session)} 不符（setup/clean 后须重建并重发 token）"
        )
    return entry


def _check_space(value: object, name: str) -> str:
    if value not in _SPACES:
        raise ValueError(f"{name} 须为 {_SPACES} 之一，收到 {value!r}")
    return str(value)


def _device_arrays(entry: dict, cupy: Any) -> tuple[Any, Any]:
    if entry.get("weights_dev") is None:
        entry["weights_dev"] = cupy.asarray(entry["weights"], dtype=cupy.float64)
        entry["offsets_dev"] = cupy.asarray(entry["offsets"], dtype=cupy.int64)
    return entry["weights_dev"], entry["offsets_dev"]


def build_point_stencil(
    session: object,
    points: NDArray[np.float64],
    atom_of_point: Sequence[int] | None = None,
    grid_shape: Sequence[int] | None = None,
    cell: NDArray[np.float64] | None = None,
    mode: str = "lagrange8",
) -> dict:
    """任意点集 → 紧凑 Lagrange 8 节点表并驻留（返回小 descriptor dict）。

    ``points`` = ``(npoints, 3)`` 笛卡尔坐标（Bohr，有限值；非有限显式 ``ValueError``）；
    ``grid_shape`` 缺省 = 会话全局网格 ``(ngrid_x, ngrid_y, ngrid_z)``（显式给出须逐轴相等，
    每个轴点数 ≥ 8）；``cell`` 缺省 = 会话晶格 ``lattice()``（(3,3) 行主序，行 = 晶格矢）；
    ``mode`` 只接受 ``"lagrange8"``（节点精确命中自动退化为单权 1，故不维护第二套表格式）；
    ``atom_of_point`` 可选逐点归属元数据（仅记录，不参与数值）。

    返回 descriptor：``token``（会话注册表句柄）、``npoints``、``axis_nodes=8``、
    ``weights_shape=(N,24)``、``offsets_shape=(N,3)``、``resident_bytes = 24·N·8 + 3·N·8``
    （精确紧凑表字节账）、``grid_shape``、``cell``、``mode``、``backend``、``server_token``。
    """
    if mode not in _STENCIL_MODES:
        raise ValueError(f"mode 须为 {_STENCIL_MODES} 之一，收到 {mode!r}")
    owner = _owner(session)
    track = _track(owner)
    coordinates = np.ascontiguousarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(f"points 须为 (npoints, 3) 的二维 float64 数组，收到 {coordinates.shape}")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("points 含非有限坐标（NaN/Inf 不可插值）")
    shape = _grid_shape(session) if grid_shape is None else tuple(int(axis) for axis in grid_shape)
    if tuple(shape) != _grid_shape(session):
        raise ValueError(
            f"grid_shape {tuple(shape)} 须等于会话网格 {_grid_shape(session)}"
            "（W/Wᵀ 在会话网格上定义；换网格请重 setup 或换会话）"
        )
    lattice = (
        np.ascontiguousarray(session.lattice(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
        if cell is None
        else np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
    )
    if not np.all(np.isfinite(lattice)):
        raise ValueError("cell 含非有限分量")

    from adm.binding import build_point_stencil as kernel  # noqa: PLC0415

    weights, offsets = kernel(coordinates, int(shape[0]), int(shape[1]), int(shape[2]), lattice)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    point_count = int(coordinates.shape[0])
    entry: dict = {
        "weights": weights,
        "offsets": offsets,
        "npoints": point_count,
        "grid_shape": tuple(int(axis) for axis in shape),
        "cell": lattice,
        "mode": mode,
        "atom_of_point": None if atom_of_point is None else [int(row) for row in atom_of_point],
        "server_token": None,
        "weights_dev": None,
        "offsets_dev": None,
        "backend": track,
    }
    if atom_of_point is not None and len(entry["atom_of_point"]) != point_count:
        raise ValueError("atom_of_point 长度须等于 npoints")
    if track == "mpi":
        entry["server_token"] = _store_on_server(owner, point_count, weights, offsets)
    elif track == "gpu":
        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        _device_arrays(entry, workspace.cupy)
    serial = int(getattr(owner, _TOKEN_SERIAL_ATTR, 0)) + 1
    setattr(owner, _TOKEN_SERIAL_ATTR, serial)
    token = f"ps{serial}"
    _registry(owner)[token] = entry
    return {
        "token": token,
        "npoints": point_count,
        "axis_nodes": _AXIS_NODES,
        "mode": mode,
        "grid_shape": list(entry["grid_shape"]),
        "weights_shape": [point_count, _WEIGHTS_PER_POINT],
        "offsets_shape": [point_count, _BASES_PER_POINT],
        "resident_bytes": int(
            point_count * (_WEIGHTS_PER_POINT + _BASES_PER_POINT) * 8
        ),
        "layout": "weights (n,24) float64 [Lx(0..7),Ly,Lz] + base_index (n,3) int64 b0；"
        "网格下标 (ix·ny+iy)·nz+iz（C-order，z 最快，周期折回）",
        "backend": track,
        "server_token": entry["server_token"],
        "atom_of_point": entry["atom_of_point"],
    }


def _store_on_server(
    owner: object, point_count: int, weights: NDArray[np.float64], offsets: NDArray[np.int64]
) -> int:
    from adm.rpc import ops  # noqa: PLC0415

    status, reply = owner._open(  # type: ignore[attr-defined]
        ops.OP_POINT_STENCIL_STORE, [int(point_count), weights, offsets]
    )
    if int(status) != 0 or len(reply) != 1:
        raise RuntimeError(f"OP_POINT_STENCIL_STORE 回复异常：status=0x{int(status):04x}")
    return int(np.asarray(reply[0], dtype=np.int64).reshape(-1)[0])


def point_stencil_tables(
    session: object, stencil: object
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """显式读回驻留紧凑表（ADR-0056 数据面）：返回 ``(weights (N,24) f64, base_index (N,3) i64)``。"""
    entry = _resolve(session, stencil)
    return (
        np.array(entry["weights"], dtype=np.float64, copy=True),
        np.array(entry["offsets"], dtype=np.int64, copy=True),
    )


def stencil_gather_points(
    session: object,
    stencil: object,
    batch: NDArray[np.complex128],
    ik: int = 0,
    input_space: str = "g",
) -> NDArray[np.complex128]:
    """点采样 ``ψ_points = W ψ``：返回 ``(nband, npoints)`` complex128 点值。

    ``input_space="g"``：``batch`` = ``(nband, ng_w(ik))`` 球内 G 系数（会话映射行序）→ 既有
    G→网格 FFT（``fft_g_to_grid``，``field_r = Σ_G c_G e^{iG·r}``，无 ``1/√volume``）→ 紧凑
    gather；``input_space="grid"``：``batch`` = ``(nband, nx·ny·nz)`` C-order 实空间网格场直接
    gather（MPI 轨只支持 ``"g"``）。
    """
    space = _check_space(input_space, "input_space")
    entry = _resolve(session, stencil)
    owner = _owner(session)
    track = _track(owner)
    shape = tuple(entry["grid_shape"])
    npt = int(shape[0] * shape[1] * shape[2])
    values = np.ascontiguousarray(batch, dtype=np.complex128)
    if values.ndim != 2:
        raise ValueError(f"batch 须为二维数组，收到 {values.shape}")
    band_count = int(values.shape[0])
    point_count = int(entry["npoints"])
    if track == "mpi":
        if space != "g":
            raise NotImplementedError(
                "MPI 轨 stencil_gather_points 只支持 input_space='g'（'grid' 需全网格输入分布"
                "通路；threads/GPU 轨支持两者）"
            )
        from adm.rpc import ops  # noqa: PLC0415

        status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_POINT_STENCIL_GATHER,
            [
                int(entry["server_token"]),
                int(ik),
                band_count,
                owner._wave_operand(int(ik), values),  # type: ignore[attr-defined]
            ],
        )
        if int(status) != 0 or len(reply) != 1:
            raise RuntimeError(f"OP_POINT_STENCIL_GATHER 回复异常：status=0x{int(status):04x}")
        return np.asarray(reply[0], dtype=np.complex128).reshape(band_count, point_count)
    if track == "gpu":
        from ._gpu.box_spectral_act import _grid_field as gpu_grid_field  # noqa: PLC0415
        from ._gpu.box_spectral_stencil import sparse_points_gather  # noqa: PLC0415

        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        cupy = workspace.cupy
        weights_dev, offsets_dev = _device_arrays(entry, cupy)
        if space == "g":
            grid = gpu_grid_field(owner, workspace, int(ik), values, 1, shape)
        else:
            if int(values.shape[1]) != npt:
                raise ValueError(f"grid 空间 batch 列数须为 prod(grid_shape)={npt}")
            grid = cupy.asarray(values, dtype=cupy.complex128)
        output = sparse_points_gather(cupy, grid, shape, weights_dev, offsets_dev)
        return np.asarray(cupy.asnumpy(output), dtype=np.complex128).reshape(
            band_count, point_count
        )
    from ._box_coupling import _grid_field  # noqa: PLC0415（threads：既有 FFT 原语唯一实现）

    if space == "g":
        grid = np.asarray(_grid_field(session, int(ik), values, 1), dtype=np.complex128)
    else:
        if int(values.shape[1]) != npt:
            raise ValueError(f"grid 空间 batch 列数须为 prod(grid_shape)={npt}")
        grid = values
    from adm.binding import points_compact_gather as kernel  # noqa: PLC0415

    return np.asarray(
        kernel(entry["weights"], entry["offsets"], np.ascontiguousarray(grid), *shape),
        dtype=np.complex128,
    )


def stencil_scatter_points(
    session: object,
    stencil: object,
    point_values: NDArray[np.complex128],
    ik: int = 0,
    output_space: str = "g",
    scale: float | None = None,
) -> NDArray[np.complex128]:
    """回散 ``Wᵀ``：``point_values (nband, npoints)`` → ``output_space="g"`` 返回
    ``scale · Q(scatter(φ))`` 的球内行 ``(nband, ng_w(ik))``（``Q = fft_grid_to_g = fftn/npt``。

    ``scale`` 缺省 = ``prod(grid_shape)`` ⇒ 精确互伴（``<Wψ, φ>_points == <ψ, W†φ>_G``，无权重
    内积）；显式 ``scale=1.0`` 得 ``w_adjoint_box_to_g`` 同口径。``output_space="grid"`` 返回
    新分配网格增量 ``(nband, nx·ny·nz)``（C-order；核内 ``+=`` 累加语义，调用方自行累加）。
    MPI 轨只支持 ``output_space="g"``。
    """
    space = _check_space(output_space, "output_space")
    entry = _resolve(session, stencil)
    owner = _owner(session)
    track = _track(owner)
    shape = tuple(entry["grid_shape"])
    npt = int(shape[0] * shape[1] * shape[2])
    values = np.ascontiguousarray(point_values, dtype=np.complex128)
    if values.ndim != 2:
        raise ValueError(f"point_values 须为二维 (nband, npoints)，收到 {values.shape}")
    band_count = int(values.shape[0])
    point_count = int(entry["npoints"])
    if int(values.shape[1]) != point_count:
        raise ValueError(f"point_values 列数 {int(values.shape[1])} != npoints {point_count}")
    factor = float(npt) if scale is None else float(scale)
    if track == "mpi":
        if space != "g":
            raise NotImplementedError(
                "MPI 轨 stencil_scatter_points 只支持 output_space='g'（'grid' 输出需全网格回传；"
                "threads/GPU 轨支持两者）"
            )
        from adm.rpc import ops  # noqa: PLC0415

        status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_POINT_STENCIL_SCATTER,
            [
                int(entry["server_token"]),
                int(ik),
                band_count,
                factor,
                values.reshape(-1),
            ],
        )
        if int(status) != 0 or len(reply) != 1:
            raise RuntimeError(f"OP_POINT_STENCIL_SCATTER 回复异常：status=0x{int(status):04x}")
        return np.asarray(reply[0], dtype=np.complex128).reshape(band_count, -1)
    if track == "gpu":
        import cupy as cp  # noqa: PLC0415

        from adm.scf.planewave_gpu import fft_grid_to_g as gpu_grid_to_g  # noqa: PLC0415

        from ._gpu.box_spectral_act import _gpu_stencil_rows  # noqa: PLC0415
        from ._gpu.box_spectral_stencil import sparse_points_scatter_add  # noqa: PLC0415

        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        cupy = workspace.cupy
        weights_dev, offsets_dev = _device_arrays(entry, cupy)
        grid = sparse_points_scatter_add(
            cupy, cp.asarray(values, dtype=cp.complex128), shape, weights_dev, offsets_dev
        )
        if space == "grid":
            return np.asarray(cupy.asnumpy(grid), dtype=np.complex128)
        field_g = gpu_grid_to_g(grid, shape) * factor
        rows = cp.asarray(_gpu_stencil_rows(owner, int(ik), 1, shape), dtype=cp.int64)
        return np.asarray(cupy.asnumpy(field_g[:, rows]), dtype=np.complex128)
    from adm.binding import points_compact_scatter as kernel  # noqa: PLC0415

    grid = np.asarray(
        kernel(entry["weights"], entry["offsets"], values, *shape), dtype=np.complex128
    )
    if space == "grid":
        return grid
    from adm.scf.planewave import fft_grid_to_g  # noqa: PLC0415

    from ._box_coupling import _stencil_rows  # noqa: PLC0415（Miller→网格索引唯一实现）

    field_g = np.asarray(fft_grid_to_g(grid, shape), dtype=np.complex128) * factor
    return field_g[:, np.asarray(_stencil_rows(session, int(ik), 1), dtype=np.int64)]
