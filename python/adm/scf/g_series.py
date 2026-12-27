"""通用 G 级数点值原语（算符中立；纯 numpy，零 ``adm._core`` 依赖）。

**一句话**：给定倒空间系数 ``field_g``（任意实/复场）与其倒格矢 ``g_cart``，在任意点集
``points`` 上求傅里叶级数点值

    out_i = prefactor · Σ_{G ∈ g_mask} field_g[G_index] · exp(+1j · (g_cart[G_index] · points[i]))

（``take_real=True`` 返回实部 ``float64``；``False`` 返回 ``complex128``）。``prefactor`` 显式
透传（默认 ``1.0``，**无暗乘** ``Ω`` / ``npt`` / ``1/Ω``）。

本仓驻留系数口径（写死，禁猜）：``vloc_g`` / ``vloc_lr_g`` 是物理系数
``V(G) = (1/Ω)·∫ V(r)·e^{−iG·r} d³r``（含 G = 0 有限项）⇒ 点势求值直接用
``field_g = vloc_lr_g, prefactor = 1.0``：

    V(r_g) = Σ_G V(G)·e^{+iG·r_g} = Re Σ_G V(G)·e^{+iG·r_g}   （V 为实场、G 集闭合）

**硬校准恒等式（测试钉死）**：把小均匀网格上的 ``vloc_g`` scatter 进 ``(n1, n2, n3)`` 复数
网格数组 ``arr``（``arr[G] = V(G)``），则

    eval_g_field_on_points(g_cart_grid, arr.ravel(), grid_points)  ==  np.fft.ifftn(arr·npt).real

逐点最大差 < 1e-11（``npt = n1·n2·n3``；numpy ``ifftn`` 自带 ``1/npt`` 故乘回 ``npt``）。
该恒等式即 ``prefactor = 1.0`` + ``take_real = True`` 的精确语义。

内存预算：按 ``chunk_size`` 对 ``points`` 分块构造 ``exp`` 矩阵乘（避免一次分配巨型
``(n_points, n_G)`` 复矩阵；单块上限 ``chunk_size × n_G``）。分块只切点集 ⇒ 各块结果与
``chunk_size`` 取值无关（逐点独立求和，固定 G 序）。

本模块无 session / 通信 / 文件依赖，``python-pure`` 轨可直接测。
"""

from __future__ import annotations

import numpy as np

__all__ = ["eval_g_field_on_points"]


def _validated_g_field(g_cart: object, field_g: object) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"g_cart 须为 (n_G, 3) float64 数组（Bohr⁻¹），收到形状 {vectors.shape}")
    coefficients = np.asarray(field_g)
    if coefficients.ndim != 1:
        raise ValueError(f"field_g 须为一维数组（与 g_cart 行对齐），收到形状 {coefficients.shape}")
    if coefficients.size != vectors.shape[0]:
        raise ValueError(
            f"field_g 长 {coefficients.size} != g_cart 行数 {vectors.shape[0]}"
        )
    if not np.all(np.isfinite(vectors)):
        raise ValueError("g_cart 含 NaN/Inf（倒格矢须有限）")
    if np.iscomplexobj(coefficients):
        coefficients = coefficients.astype(np.complex128, copy=False)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("field_g 含 NaN/Inf（复系数须有限）")
    else:
        coefficients = coefficients.astype(np.float64, copy=False)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("field_g 含 NaN/Inf（实系数须有限）")
    return vectors, coefficients


def eval_g_field_on_points(
    g_cart: np.ndarray,
    field_g: np.ndarray,
    points: np.ndarray,
    *,
    prefactor: float = 1.0,
    take_real: bool = True,
    chunk_size: int = 512,
    g_mask: np.ndarray | None = None,
) -> np.ndarray:
    """在任意点集上求 G 级数点值 ``prefactor · Σ_G field_g[G]·e^{+iG·x}``（纯 numpy，算符中立）。

    约定（写死）：点值相位为 ``+1j·(g_cart[j] @ points[i])``；``prefactor`` 显式（默认 1.0，
    不暗乘 ``Ω`` / ``npt``）。对本仓 ``vloc_g`` / ``vloc_lr_g``（系数口径
    ``V(G) = (1/Ω)∫V e^{−iG·r}d³r``）直接 ``prefactor = 1.0`` 即得物理点势；与
    ``np.fft.ifftn`` 的精确恒等式见模块 docstring。

    Args:
        g_cart: ``(n_G, 3)`` float64 倒格矢（Bohr⁻¹，笛卡尔）。
        field_g: ``(n_G,)`` 实/复系数（与 ``g_cart`` 行对齐）。
        points: ``(n_points, 3)`` float64 点集（Bohr，笛卡尔）。
        prefactor: 显式标量前因子（默认 ``1.0``）。
        take_real: ``True`` 返回实部（``float64``）；``False`` 返回复值（``complex128``）。
        chunk_size: 点分块大小（正数；块内一次构造 ``(块点数, n_G)`` 相位矩阵）。
        g_mask: 可选 ``(n_G,)`` 布尔掩码（只对选中 G 求和；长度须等于 ``n_G``）。

    Returns:
        ``(n_points,)``，dtype ``float64``（``take_real=True``）或 ``complex128``。

    Raises:
        ValueError: 形状/dtype 非法、``NaN/Inf``、``chunk_size <= 0``、``g_mask`` 长度/类型不符。
    """
    vectors, coefficients = _validated_g_field(g_cart, field_g)
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            f"points 须为 (n_points, 3) float64 数组（Bohr），收到形状 {coordinates.shape}"
        )
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("points 含 NaN/Inf（求值点须有限）")
    if int(chunk_size) != chunk_size or int(chunk_size) <= 0:
        raise ValueError(f"chunk_size 须为正整数，收到 {chunk_size!r}")
    if g_mask is not None:
        mask = np.asarray(g_mask)
        if mask.dtype != np.bool_:
            raise ValueError(f"g_mask 须为布尔数组（np.bool_），收到 dtype {mask.dtype}")
        if mask.ndim != 1 or mask.size != vectors.shape[0]:
            raise ValueError(
                f"g_mask 须为一维布尔数组且长度 == n_G ({vectors.shape[0]})，"
                f"收到形状 {mask.shape}"
            )
        vectors = vectors[mask]
        coefficients = coefficients[mask]
    if vectors.shape[0] == 0 or coordinates.shape[0] == 0:
        dtype = np.float64 if take_real else np.complex128
        return np.zeros(coordinates.shape[0], dtype=dtype)
    scale = float(prefactor)
    if not np.isfinite(scale):
        raise ValueError(f"prefactor 须为有限标量，收到 {prefactor!r}")
    out_dtype = np.float64 if take_real else np.complex128
    total = coordinates.shape[0]
    result = np.empty(total, dtype=out_dtype)
    step = int(chunk_size)
    coefficients = coefficients.astype(np.complex128, copy=False)
    for start in range(0, total, step):
        stop = min(start + step, total)
        block = coordinates[start:stop]
        phase = block @ vectors.T
        values = np.exp(1j * phase) @ coefficients
        result[start:stop] = values.real if take_real else values
    if scale != 1.0:
        result *= scale
    return result
