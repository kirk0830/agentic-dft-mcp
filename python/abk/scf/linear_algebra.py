"""薄线性代数层：广义本征问题 ``H c = S c ε``（numpy 参考实现）。

命名依据 docs/design/scf-algorithms.md：``diagonalize`` 只含内禀语义（原语），
subspace / Rayleigh-Ritz 等调用语境不入名（归 davidson 层）。参考实现直接用 ``numpy.eigh``
（稠密），里程碑 1 的规模（``ng`` ~ 数百）足够；block Davidson 属后续 C++ kernel。
"""

from __future__ import annotations

import numpy as np


def diagonalize(h, s=None):
    """解广义厄米本征问题 ``H c = S c ε``。

    Args
        h: (n, n) 厄米矩阵。
        s: (n, n) 厄米正定重叠矩阵；``None`` 表示正交基（``S = I``）。

    Returns
        ``(evals, evecs)``：``evals`` (n,) 升序本征值；``evecs`` (n, n)，列为本征矢，
        满足 ``evecs† S evecs = I``。

    Raises
        ValueError: 形状不匹配，或 ``S`` 非正定。
    """
    matrix = np.asarray(h)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"h must be square, got {matrix.shape}")
    if s is None:
        return np.linalg.eigh(matrix)

    overlap = np.asarray(s)
    if overlap.shape != matrix.shape:
        raise ValueError(f"s shape {overlap.shape} != h shape {matrix.shape}")
    values, vectors = np.linalg.eigh(overlap)
    if np.any(values <= 0.0):
        raise ValueError("overlap matrix is not positive definite")
    inverse_half = (vectors / np.sqrt(values)) @ vectors.conj().T
    evals, standard_vectors = np.linalg.eigh(inverse_half @ matrix @ inverse_half)
    return evals, inverse_half @ standard_vectors
