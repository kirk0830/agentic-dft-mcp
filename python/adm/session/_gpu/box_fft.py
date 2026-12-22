"""GPU 轨盒局域 FFT plan 缓存与 cuFFT 口径（wave-25/G3；ADR-0078 D5/D3）。

**一句话**：``init_box_fft`` 的 GPU 支在 setup 链里**一次**按盒自有格点尺寸预热
``cupy.fft`` 内部 plan 缓存（沿 ``scf/planewave_gpu.py`` 先例，禁第二套 FFT），盒尺寸指纹
不变（纯 origin/spacing 平移）跳过重建；padded/盒批变换统一走 :func:`transform_boxes` /
:func:`transform_padded_batch`（``fftn/npt`` 与 ``npt·ifftn`` 口径，与 numpy 参考只差 cuFFT
浮点舍入）。act（wave-25/G4b）:func:`box_fft_to_g` / :func:`box_fft_g_to_boxes` 直接消费
G3 已驻留 plan 缓存（act 零重建、无新增常驻槽；瞬态仅 caller-owned O(Σnb) 批输出）。plan
工作缓冲是不透明 device 驻留槽（不入 Field 数据面），Python 只留描述符（nbox / shapes /
plan_bytes / plan_build_count / 指纹）。

**失效（D10 无布尔 stale 旗标）**：键 = 盒格点**尺寸**指纹（``_box_fft._shape_fingerprint``，
origin/spacing 不进键）；尺寸/形状变 ⇒ 重建（计数 += nbox）；同键重复 init 跳过（计数不变）；
setup/clean 经 :func:`reset_box_fft_state` 作废。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ..workspace import GpuWorkspace

__all__ = [
    "box_fft_g_to_boxes",
    "box_fft_to_g",
    "prepare_box_fft",
    "reset_box_fft_state",
    "transform_boxes",
    "transform_padded_batch",
]


def reset_box_fft_state(workspace: GpuWorkspace) -> None:
    """setup/clean 作废 BoxFft device plan 缓存状态（plan 工作缓冲随 ``_data`` 复用/清空）。"""
    workspace.box_fft_ready = False
    workspace.box_fft_key = 0
    workspace.box_fft_shapes = []
    workspace.box_fft_build_count = 0
    workspace.box_fft_plan_bytes = 0


def _normalize_shapes(shapes: Sequence[Sequence[int]]) -> list[tuple[int, int, int]]:
    rows = [tuple(int(axis) for axis in row) for row in shapes]
    for row in rows:
        if len(row) != 3 or any(axis < 1 for axis in row):
            raise ValueError(f"box_fft: 盒格点尺寸须为三个正整数，收到 {row}")
    return rows


def _box_points(dims: Sequence[int]) -> int:
    return int(np.prod(np.asarray(dims, dtype=np.int64)))


def transform_boxes(cupy, values, shapes: Sequence[Sequence[int]], *, forward: bool):
    """盒局域批量 FFT（``(..., Σnb)`` → 同形 complex128）：逐盒 ``fftn/nb`` 或 ``nb·ifftn``。

    口径与 :mod:`adm.scf.planewave_gpu` 逐字一致（末维为各盒格点 C-order 展平，前导维独立
    变换，盒内 z 最快）；只在 cuFFT 浮点舍入层与 numpy ``fftn`` 不同（~1e-15 量级）。
    """
    dims_list = _normalize_shapes(shapes)
    array = cupy.asarray(values, dtype=cupy.complex128)
    leading = tuple(int(size) for size in array.shape[:-1])
    total = int(array.shape[-1])
    output = cupy.empty_like(array)
    offset = 0
    axes_base = len(leading)
    for dims in dims_list:
        nb = _box_points(dims)
        block = array[..., offset : offset + nb].reshape(leading + dims)
        axes = (axes_base, axes_base + 1, axes_base + 2)
        if forward:
            transformed = cupy.fft.fftn(block, axes=axes) / float(nb)
        else:
            transformed = cupy.fft.ifftn(block, axes=axes) * float(nb)
        output[..., offset : offset + nb] = transformed.reshape(leading + (nb,))
        offset += nb
    if offset != total:
        raise ValueError(f"box_fft: 盒格点总长 {total} != Σnb {offset}")
    return output


def transform_padded_batch(cupy, values, *, forward: bool):
    """padded 盒批（``(..., npx,npy,npz)``）的 cuFFT 口径（末三维，``fftn/npt`` / ``npt·ifftn``）。"""
    array = cupy.asarray(values, dtype=cupy.complex128)
    npt = float(np.prod(np.asarray(array.shape[-3:], dtype=np.int64)))
    axes = tuple(range(array.ndim - 3, array.ndim))
    if forward:
        return cupy.fft.fftn(array, axes=axes) / npt
    return cupy.fft.ifftn(array, axes=axes) * npt


def prepare_box_fft(
    workspace: GpuWorkspace,
    *,
    shapes: Sequence[Sequence[int]],
    key: int,
) -> tuple[int, int]:
    """按盒格点尺寸建/复用大小指纹缓存（返回 ``(plan_build_count, plan_bytes)``）。

    同键且盒尺寸表未变 ⇒ 直接返回（不重建、计数不增）；否则逐盒按自有尺寸预热
    ``cupy.fft`` 内部 plan 缓存并持一份 plan 工作缓冲（device 驻留，计入 ``vram_bytes``）。
    ``plan_build_count`` 累计每次实际重建 += 盒数（与 CPU ``BoxFft::plan_build_count`` 同口径）。
    """
    dims_list = _normalize_shapes(shapes)
    stored = [tuple(int(axis) for axis in row) for row in workspace.box_fft_shapes]
    rebuild = (
        not bool(workspace.box_fft_ready)
        or int(workspace.box_fft_key) != int(key)
        or stored != dims_list
    )
    if rebuild:
        cupy = workspace.cupy
        plans: list[object] = []
        for dims in dims_list:
            work = cupy.zeros((1, *dims), dtype=cupy.complex128)
            cupy.fft.fftn(work, axes=(-3, -2, -1))  # 预热 cupy.fft 内部 plan 缓存
            plans.append(work)
        workspace._data["box_fft_plan_work"] = plans  # type: ignore[attr-defined]
        workspace.box_fft_shapes = dims_list
        workspace.box_fft_key = int(key)
        workspace.box_fft_plan_bytes = int(sum(int(item.nbytes) for item in plans))
        workspace.box_fft_build_count += len(dims_list)
        workspace.box_fft_ready = True
    return int(workspace.box_fft_build_count), int(workspace.box_fft_plan_bytes)


def _act_operand(
    workspace: GpuWorkspace, values: object, nbands: int, what: str
) -> tuple[np.ndarray, list[tuple[int, int, int]], int]:
    """act 输入守卫：plan 就绪 + 形状须恰为 ``(nbands, Σnb)``（禁静默改尺寸）。

    shapes 只读 G3 已驻留 plan 的尺寸元数据（``workspace.box_fft_shapes``），act 期零几何
    fetch、零 device→host 快照、零 plan 重建。
    """
    if not bool(workspace.box_fft_ready):
        raise RuntimeError(f"{what}: 盒局域 FFT plan 缓存未构建：先调 init_box_fft()")
    shapes = _normalize_shapes(workspace.box_fft_shapes)
    total = sum(_box_points(dims) for dims in shapes)
    bands = int(nbands)
    if bands < 0:
        raise ValueError(f"{what}: nbands 须非负（收到 {bands}）")
    array = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
    if array.ndim != 2 or array.shape != (bands, total):
        raise ValueError(
            f"{what}: values 形状须为 ({bands}, {total})（nbands·Σnb），"
            f"收到 {array.shape}"
        )
    return array, shapes, total


def box_fft_to_g(
    workspace: GpuWorkspace, values: object, nbands: int
) -> NDArray[np.complex128]:
    """GPU 轨盒局域 FFT（正）：盒网格值 ``(nbands, Σnb)`` → 盒 G 系数（逐盒 fftn/nb）。

    消费 G3 ``prepare_box_fft`` 驻留 plan 缓存（cupy.fft 内部 plan，act 零重建）；输出 host
    complex128 副本，瞬态仅 O(Σnb) 批数组（禁 ng×ng）。
    """
    array, shapes, total = _act_operand(workspace, values, nbands, "box_fft_to_g")
    bands = int(array.shape[0])
    if bands == 0 or total == 0:
        return np.zeros((bands, total), dtype=np.complex128)
    cupy = workspace.cupy
    output = transform_boxes(cupy, cupy.asarray(array), shapes, forward=True)
    return np.asarray(cupy.asnumpy(output), dtype=np.complex128)


def box_fft_g_to_boxes(
    workspace: GpuWorkspace, coeff: object, nbands: int
) -> NDArray[np.complex128]:
    """GPU 轨盒局域 FFT（逆）：盒 G 系数 ``(nbands, Σnb)`` → 盒网格值（逐盒 nb·ifftn）。

    与 :func:`box_fft_to_g` 互逆（同一 G3 plan 缓存与 ``transform_boxes`` 口径）。
    """
    array, shapes, total = _act_operand(workspace, coeff, nbands, "box_fft_g_to_boxes")
    bands = int(array.shape[0])
    if bands == 0 or total == 0:
        return np.zeros((bands, total), dtype=np.complex128)
    cupy = workspace.cupy
    output = transform_boxes(cupy, cupy.asarray(array), shapes, forward=False)
    return np.asarray(cupy.asnumpy(output), dtype=np.complex128)
