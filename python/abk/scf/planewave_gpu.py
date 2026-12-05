"""平面波 FFT 的 GPU（cuFFT）后端，与 :mod:`abk.scf.planewave` **逐字同契约**（ADR-0017 step4）。

为什么单独一个模块：``planewave.py`` 是 numpy 参考路径（默认路径，行为逐位不变），GPU 版是
**opt-in 的独立新增**。把两者放在不同模块里，``fft_grid_to_g`` / ``fft_g_to_grid`` 可以继续用
同一组名字——GPU 只是同一物理原语的另一种来源（RULES §3 同意量多法时名字带来源：这里来源就是
模块路径 ``planewave_gpu``），不必把 ``gpu`` 后缀塞进函数名而多出一个下划线。

约定（与 :func:`abk.scf.planewave.fft_grid_to_g` 完全相同，**不得**分叉）：

- ``field_G = fftn(field_r) / npt``，``field_r = npt · ifftn(field_G)``，``npt = prod(grid_shape)``；
- G 空间是**实空间网格上的完整 FFT 网格**（形状 ``grid_shape``，C 序展平）；
- 批量数组末维必须是 ``npt``，前导维（如 ``nbands``）逐维独立变换；
- axes 只覆盖末尾 ``len(grid_shape)`` 个轴，前导维不做变换。

cuFFT 与 numpy 的 pocketfft 只在浮点舍入上不同（约 ``1e-15`` 相对），故 GPU↔numpy 交叉检查
用 ``1e-12`` 量级容差，**不是**逐位相等（见 ``docs/design/python-scf-flow.md`` 的 GPU FFT 段）。

输入输出类型：传入 numpy 数组时内部 host→device→host 后返回 numpy；传入 cupy 数组时
**零拷贝**在设备上完成并返回 cupy 数组（调用方决定数据驻留，ADR-0014 零拷贝意识）。
"""

from __future__ import annotations

import numpy as np


def gpu_available():
    """cupy 可导入且设备与 cuFFT 可用时返回 True（供测试/脚本做 skip 判断）。

    探测内容：cupy 导入、``getDeviceCount() > 0``、在设备上分配一个数组并跑一次
    ``cupy.fft.fftn``（sm 与 wheel 的 CUDA runtime 不匹配时正是这一步失败，故必须实测）。
    """
    try:
        import cupy
    except ImportError:
        return False
    try:
        if cupy.cuda.runtime.getDeviceCount() <= 0:
            return False
        probe = cupy.fft.fftn(cupy.asarray(np.eye(4, dtype=np.complex128)))
        cupy.asnumpy(probe)
    except Exception:  # noqa: BLE001  （设备不可用/驱动不匹配/PTX 不支持：一律按不可用处理）
        return False
    return True


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "abk.scf.planewave_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _transform_scaled(cupy, field, grid_shape, forward):
    """GPU FFT 的公共体：forward=True 做 ``fftn/npt``，否则做 ``npt·ifftn``。"""
    values = cupy.asarray(field)
    shape = values.shape[: values.ndim - 1] + tuple(grid_shape)
    axes = tuple(range(values.ndim - 1, values.ndim - 1 + len(grid_shape)))
    npt = float(np.prod(grid_shape))
    if forward:
        transformed = cupy.fft.fftn(values.reshape(shape), axes=axes).reshape(values.shape) / npt
    else:
        transformed = cupy.fft.ifftn(values.reshape(shape), axes=axes).reshape(values.shape) * npt
    return transformed


def fft_grid_to_g(field_grid, grid_shape):
    """实空间网格场 -> 倒空间系数，``field_G = fftn(field_r)/npt``（GPU/cuFFT）。

    与 :func:`abk.scf.planewave.fft_grid_to_g` 同契约：末维长度 ``prod(grid_shape)``，
    可为 ``(nbands, npt)`` 批量；返回与输入同形状、同后端（numpy→numpy，cupy→cupy）的复数数组。
    """
    cupy = _import_cupy()
    on_device = isinstance(field_grid, cupy.ndarray)
    transformed = _transform_scaled(cupy, field_grid, grid_shape, forward=True)
    return transformed if on_device else cupy.asnumpy(transformed)


def fft_g_to_grid(field_g, grid_shape):
    """倒空间系数 -> 实空间网格场，``field_r = npt·ifftn(field_G)``（GPU/cuFFT）。

    :func:`fft_grid_to_g` 的逆；归一化约定同 numpy 版（无 ``1/√volume``，那是波函数归一化）。
    """
    cupy = _import_cupy()
    on_device = isinstance(field_g, cupy.ndarray)
    transformed = _transform_scaled(cupy, field_g, grid_shape, forward=False)
    return transformed if on_device else cupy.asnumpy(transformed)
