"""平面波 FFT 的 GPU（cuFFT）后端，与 :mod:`adm.scf.planewave` **逐字同契约**（ADR-0017 step4）。

为什么单独一个模块：``planewave.py`` 是 numpy 参考路径（默认路径，行为逐位不变），GPU 版是
**opt-in 的独立新增**。把两者放在不同模块里，``fft_grid_to_g`` / ``fft_g_to_grid`` 可以继续用
同一组名字——GPU 只是同一物理原语的另一种来源（RULES §3 同意量多法时名字带来源：这里来源就是
模块路径 ``planewave_gpu``），不必把 ``gpu`` 后缀塞进函数名而多出一个下划线。

约定（与 :func:`adm.scf.planewave.fft_grid_to_g` 完全相同，**不得**分叉）：

- ``field_G = fftn(field_r) / npt``，``field_r = npt · ifftn(field_G)``，``npt = prod(grid_shape)``；
- G 空间是**实空间网格上的完整 FFT 网格**（形状 ``grid_shape``，C 序展平）；
- 批量数组末维必须是 ``npt``，前导维（如 ``nbands``）逐维独立变换；
- axes 只覆盖末尾 ``len(grid_shape)`` 个轴，前导维不做变换。

cuFFT 与 numpy 的 pocketfft 只在浮点舍入上不同（约 ``1e-15`` 相对），故 GPU↔numpy 交叉检查
用 ``1e-12`` 量级容差，**不是**逐位相等（见 ``docs/design/python-scf-flow.md`` 的 GPU FFT 段）。

输入输出类型：传入 numpy 数组时内部 host→device→host 后返回 numpy；传入 cupy 数组时
**零拷贝**在设备上完成并返回 cupy 数组（调用方决定数据驻留，ADR-0014 零拷贝意识）。

谱求导两核（:func:`calc_grid_gradient` / :func:`calc_grid_divergence`，wave-36/N3b）：**逐式镜像**
:func:`adm.scf.planewave.calc_grid_gradient` / ``calc_grid_divergence``（GGA device 势与应力通量场
共用），复用上面同一对 cuFFT 契约（``fft_grid_to_g`` / ``fft_g_to_grid``），不新造物理。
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
            "adm.scf.planewave_gpu 需要 cupy（GPU 加速为 opt-in）："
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

    与 :func:`adm.scf.planewave.fft_grid_to_g` 同契约：末维长度 ``prod(grid_shape)``，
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


def _check_flat_grid(cupy, field, vectors, grid_shape):
    """展开实空间场并校验 ``g_cart`` 形状（谱求导的两个公共前置条件，镜像 numpy 版）。"""
    values = cupy.asarray(field, dtype=cupy.float64)
    npt = int(np.prod(grid_shape))
    if int(values.shape[-1]) != npt:
        raise ValueError(f"field length {int(values.shape[-1])} does not match grid {tuple(grid_shape)}")
    cart = cupy.asarray(vectors, dtype=cupy.float64)
    if tuple(cart.shape) != (npt, 3):
        raise ValueError(f"g_cart must be ({npt}, 3), got {tuple(cart.shape)}")
    return values, cart


def calc_grid_gradient(field_grid, g_cart, grid_shape):
    """实空间网格场的谱梯度 ``∇f(r) = Σ_G iG·f(G)·e^{iG·r}``（GPU/cuFFT，三笛卡尔分量）。

    **逐式镜像** :func:`adm.scf.planewave.calc_grid_gradient`（同一对 ``fft_grid_to_g`` /
    ``fft_g_to_grid``、同一 ``1j·G_a·f(G)``、对实场取实部）：离散算子与 FFT 约定自洽，禁新造物理。
    传入 cupy 数组时全程留设备（零拷贝，返回 cupy 数组）；传入 numpy 数组时内部 H2D/D2H 后返回
    numpy（与 :func:`fft_grid_to_g` 同口径）。

    Args
        field_grid: 实空间场，末维长 = ``prod(grid_shape)``（(npt,) 或批量为 (..., npt)）。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹，FFT 频率序）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(..., npt, 3)`` float64：分量维在最后。

    Raises
        ValueError: 场的末维与网格不符，或 ``g_cart`` 不是 (npt, 3)。
    """
    cupy = _import_cupy()
    on_device = isinstance(field_grid, cupy.ndarray)
    values, cart = _check_flat_grid(cupy, field_grid, g_cart, grid_shape)
    spectrum = fft_grid_to_g(values, grid_shape)
    gradient = cupy.stack(
        [fft_g_to_grid(1j * cart[:, axis] * spectrum, grid_shape).real for axis in range(3)],
        axis=-1,
    )
    return gradient if on_device else cupy.asnumpy(gradient)


def calc_grid_divergence(field_cart, g_cart, grid_shape):
    """实空间矢量场的谱散度 ``∇·A(r) = Σ_a ∂_a A_a``（GPU/cuFFT；``A`` 分量给在末维）。

    **逐式镜像** :func:`adm.scf.planewave.calc_grid_divergence`：同一离散算子
    ``IFFT(iG·FFT(·))`` 的逐分量求和，故与 ``-∇·(2·vsigma·∇ρ)`` 的隐式泛函导数一致。
    传入 cupy 数组时全程留设备（零拷贝，返回 cupy 数组）；numpy 输入返回 numpy。

    Args
        field_cart: 实空间矢量场，末维 3（(npt, 3)），其前可带批量维。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹）。
        grid_shape: FFT 网格各轴点数。

    Returns
        与 ``field_cart`` 去掉末维同形（float64）。

    Raises
        ValueError: 末维不是 3，或场/``g_cart`` 形状不符。
    """
    cupy = _import_cupy()
    on_device = isinstance(field_cart, cupy.ndarray)
    values = cupy.asarray(field_cart, dtype=cupy.float64)
    if int(values.shape[-1]) != 3:
        raise ValueError(f"field_cart last dimension must be 3, got {tuple(values.shape)}")
    components = cupy.moveaxis(values, -1, 0)  # (3, ..., npt)：逐分量沿末维
    flat, cart = _check_flat_grid(cupy, components, g_cart, grid_shape)
    spectrum = fft_grid_to_g(flat, grid_shape)
    summed = cupy.einsum("a...i,ia->...i", spectrum, cart)  # Σ_a A_a(G)·iG_a
    divergence = fft_g_to_grid(1j * summed, grid_shape).real
    return divergence if on_device else cupy.asnumpy(divergence)
