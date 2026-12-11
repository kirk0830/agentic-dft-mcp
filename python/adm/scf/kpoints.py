"""k 点枚举：**完整 Monkhorst-Pack 网格，不做对称性约化**（numpy 参考实现，ADR-0008）。

约定（本模块与设计文档同步，改动须两边一起改）：

- 网格 ``kmesh = (n1, n2, n3)`` 展开成 ``n1·n2·n3`` 个 k 点，**每个 k 点等权重**
  ``w_k = 1/(n1·n2·n3)``（ADR-0008：不做对称性约化，故没有权重不等/不可约楔形）。
- 采用的移位是 **标准 Monkhorst-Pack** ``k_i = (2m + 1 − n) / (2n)``，``m = 0 … n − 1``
  （含半个网格偏移）：``n`` 为奇数时含 ``Γ``（``m = (n−1)/2`` 给 ``k = 0``），``n`` 为偶数时
  不含 ``Γ``（``k_i = ±1/(2n), ±3/(2n), …``）。**不是** Γ-centered ``(m)/n`` 约定。
- :func:`enumerate_kpoints` 另接受一般移位 ``s = (s1, s2, s3)``（ADR-0042 增补 A1）：
  ``k_i = (2m + 1 − n + s_i)/(2n_i)``。``shift = None``（缺省）或 ``(0, 0, 0)`` **逐位**等于标准 MP；
  ``s_i = 1`` 让该轴网格整体平移 ``1/(2n_i)``（偶数 ``n_i`` 也含 ``Γ``）。
  ``kmesh = (1,1,1)`` 两种约定重合，都退化到单 ``Γ`` 点（既有 Γ-only 路径）。
- ``kmesh`` 是**分数坐标**分量，笛卡尔波矢 ``k = k_frac · reciprocal``（``reciprocal`` 的行是
  倒格基矢 ``b_i``，``b_i·a_j = 2π δ_ij``，见 :func:`adm.scf.planewave.enumerate_planewaves`）。

k 点的物理作用只在**波函数/本征值**上：``⟨G+k|V|G'+k⟩ = V(G−G')`` 与 k 无关（见
:mod:`adm.scf.run_scf`），密度 ``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²`` 里 k 相位在 ``|·|²`` 中消去，
故 FFT 网格仍由 ``ecutrho`` 定、与 k 无关。
"""

from __future__ import annotations

import numpy as np


def _shift_offsets(shift) -> np.ndarray:
    """一般移位 ``s = (s1, s2, s3)`` 的校验与规范化（``None`` ⇒ 零移位）。

    ``s_i`` 直接加在 ``2m + 1 − n_i`` 上：``k_i = (2m + 1 − n_i + s_i)/(2n_i)``（ADR-0042 增补 A1）。
    零移位因此逐位回到标准 MP（浮点加 ``0.0`` 是精确恒等）。

    Raises
        ValueError: ``shift`` 不是三个实数（长度非 3、含非数值或非实数）。
    """
    if shift is None:
        return np.zeros(3, dtype=np.float64)
    try:
        values = np.asarray(shift, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError(f"shift must be three real numbers, got {shift!r}") from error
    if values.size != 3:
        raise ValueError(f"shift must have three entries, got {shift!r}")
    return values


def enumerate_kpoints(kmesh, reciprocal, shift=None):
    """展开完整 Monkhorst-Pack 网格（无对称性约化）。

    Args
        kmesh: (3,) 正整数的网格尺寸 ``(n1, n2, n3)``（各方向 k 点数）。
        reciprocal: (3, 3) 倒格基矢，**行**是 ``b_i``（Bohr⁻¹）。
        shift: 可选 (3,) 一般移位 ``s = (s1, s2, s3)``（无量纲，进公式的 ``s_i/(2n_i)``）：
            ``k_i = (2m + 1 − n_i + s_i)/(2n_i)``。``None``（缺省）与 ``(0, 0, 0)`` 逐位等于标准 MP；
            ``s_i = 1`` 让该轴网格整体平移 ``1/(2n_i)``（偶数 ``n_i`` 也含 ``Γ``）。ADR-0042 增补 A1。

    Returns
        dict，键：

        - ``kmesh``：``(n1, n2, n3)``（int tuple，回显）。
        - ``nk``：k 点数 ``n1·n2·n3``。
        - ``k_fractional``：(nk, 3) 分数坐标，``k_i = (2m + 1 − n_i + s_i)/(2n_i)``（``m = 0 … n_i − 1``）；
          ``shift = None`` 时即标准 MP ``(2m + 1 − n)/(2n)``。
        - ``k_cart``：(nk, 3) 笛卡尔波矢（Bohr⁻¹）= ``k_fractional @ reciprocal``。
        - ``weights``：(nk,) 权重，全等于 ``1/(n1·n2·n3)``，``Σ_k w_k = 1``。

    Raises
        ValueError: ``kmesh`` 不是三个正整数，``reciprocal`` 形状不是 (3, 3)，或 ``shift`` 不是三个实数。
    """
    mesh = np.asarray(kmesh, dtype=np.int64).reshape(-1)
    if mesh.size != 3:
        raise ValueError(f"kmesh must have three entries, got {kmesh!r}")
    if np.any(mesh < 1):
        raise ValueError(f"kmesh entries must be positive integers, got {kmesh!r}")
    vectors = np.asarray(reciprocal, dtype=np.float64)
    if vectors.shape != (3, 3):
        raise ValueError(f"reciprocal must be (3, 3), got {vectors.shape}")
    offsets = _shift_offsets(shift)

    # 一般 MP：k_i = (2m + 1 - n + s_i)/(2n)。用浮点算，s_i = 0 且 n 为奇数时 m=(n-1)/2 给精确的 0.0。
    axes = [
        (2.0 * np.arange(count) + 1.0 - count + offset) / (2.0 * count)
        for count, offset in zip(mesh, offsets)
    ]
    fractional = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    nk = int(fractional.shape[0])
    weights = np.full(nk, 1.0 / float(np.prod(mesh)))
    return {
        "kmesh": tuple(int(value) for value in mesh),
        "nk": nk,
        "k_fractional": fractional,
        "k_cart": fractional @ vectors,
        "weights": weights,
    }
