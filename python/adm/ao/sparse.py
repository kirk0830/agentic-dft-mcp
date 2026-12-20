"""元素级 CSR（`AoCsrMatrix`，T037）+ 矩阵-向量乘 + `LinearOperator` 回调封装。

ADR-0071 D2：AO 各 `(I,J)` 块尺寸不齐，存**元素级 CSR**（不补齐成块、不建 BSR）；
ADR-0071 D1/D7：矩阵实体**不交 scipy 稀疏容器**，求解器只经
:func:`build_linear_operator` 产出的 ``scipy.sparse.linalg.LinearOperator`` 回调消费
（每次只跨界向量/向量块）。本模块的 matvec 是纯 numpy 的分段归约（无自研迭代器）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator

__all__ = [
    "AoCsrMatrix",
    "build_csr_from_coo",
    "calc_matvec",
    "calc_dense",
    "build_linear_operator",
]


@dataclass(frozen=True)
class AoCsrMatrix:
    """元素级 CSR 稀疏矩阵（T037，纯数据描述，零领域方法）。"""

    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    shape: tuple[int, int]

    @property
    def nnz(self) -> int:
        """非零元个数。"""
        return int(self.data.size)


def build_csr_from_coo(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    shape: tuple[int, int],
) -> AoCsrMatrix:
    """三元组 ``(rows, cols, values)`` → 元素级 CSR（重复项相加、精确零值丢弃）。

    Args
        rows, cols: (nnz,) 行列下标（非负整数）。
        values: (nnz,) 数值（float64 / complex128）。
        shape: (n_rows, n_cols)。

    Returns
        :class:`AoCsrMatrix`。

    Raises
        ValueError: 下标越界或数组长度不符。
    """
    n_rows, n_cols = int(shape[0]), int(shape[1])
    row_array = np.asarray(rows, dtype=np.int64)
    col_array = np.asarray(cols, dtype=np.int64)
    value_array = np.asarray(values)
    if row_array.shape != col_array.shape or row_array.shape != value_array.shape:
        raise ValueError(
            f"rows/cols/values shapes differ: {row_array.shape}, "
            f"{col_array.shape}, {value_array.shape}"
        )
    if row_array.size and (
        row_array.min() < 0 or row_array.max() >= n_rows
        or col_array.min() < 0 or col_array.max() >= n_cols
    ):
        raise ValueError("row/column index out of range")
    nonzero = value_array != 0
    row_array = row_array[nonzero]
    col_array = col_array[nonzero]
    value_array = value_array[nonzero]
    if row_array.size == 0:
        return AoCsrMatrix(
            data=np.zeros(0, dtype=value_array.dtype),
            indices=np.zeros(0, dtype=np.int32),
            indptr=np.zeros(n_rows + 1, dtype=np.int64),
            shape=(n_rows, n_cols),
        )
    order = np.lexsort((col_array, row_array))
    row_array = row_array[order]
    col_array = col_array[order]
    value_array = value_array[order]
    boundary = np.ones(row_array.size, dtype=bool)
    boundary[1:] = (row_array[1:] != row_array[:-1]) | (col_array[1:] != col_array[:-1])
    starts = np.flatnonzero(boundary)
    merged_rows = row_array[starts]
    merged_cols = col_array[starts]
    merged_values = np.add.reduceat(value_array, starts)
    counts = np.bincount(merged_rows, minlength=n_rows)
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return AoCsrMatrix(
        data=np.ascontiguousarray(merged_values),
        indices=np.ascontiguousarray(merged_cols.astype(np.int32)),
        indptr=indptr,
        shape=(n_rows, n_cols),
    )


def calc_matvec(matrix: AoCsrMatrix, vectors: np.ndarray) -> np.ndarray:
    """CSR 矩阵-向量乘（``vectors`` 可为 (n,) 或 (n, k)；分段归约，无 Python 行循环）。

    Args
        matrix: :class:`AoCsrMatrix`。
        vectors: (n,) 或 (n, k) 数值数组（与 ``matrix.data`` 同标量域）。

    Returns
        (n_rows,) 或 (n_rows, k) 数组。

    Raises
        ValueError: ``vectors`` 行数与矩阵形状不符。
    """
    values = np.asarray(vectors)
    single = values.ndim == 1
    if single:
        values = values[:, np.newaxis]
    if values.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"vectors has {values.shape[0]} rows but matrix shape is {matrix.shape}"
        )
    dtype = np.result_type(matrix.data.dtype, values.dtype)
    n_rows = matrix.shape[0]
    if matrix.nnz == 0:
        result = np.zeros((n_rows, values.shape[1]), dtype=dtype)
        return result[:, 0] if single else result
    # 尾补一行 0：``np.add.reduceat`` 的段边界取 ``indptr``（含 == nnz 的越界边界），
    # 补一行后所有边界都合法，空行的返回值再按 ``counts == 0`` 掩成 0。
    padded = np.zeros((matrix.nnz + 1, values.shape[1]), dtype=dtype)
    padded[: matrix.nnz] = matrix.data[:, np.newaxis] * values[matrix.indices]
    reduced = np.add.reduceat(padded, matrix.indptr[:-1], axis=0)
    counts = np.diff(matrix.indptr)
    result = np.where((counts > 0)[:, np.newaxis], reduced, np.zeros(1, dtype=dtype))
    return result[:, 0] if single else result


def calc_dense(matrix: AoCsrMatrix) -> np.ndarray:
    """CSR → 稠密 numpy 数组（仅供小规模 oracle/诊断，非默认路径）。"""
    dense = np.zeros(matrix.shape, dtype=matrix.data.dtype)
    for row in range(matrix.shape[0]):
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        dense[row, matrix.indices[start:stop]] = matrix.data[start:stop]
    return dense


def build_linear_operator(matrix: AoCsrMatrix) -> LinearOperator:
    """把 CSR 包成 ``LinearOperator``（只经回调交给求解器；不交 scipy 稀疏容器）。"""

    def matvec(vector: np.ndarray) -> np.ndarray:
        return calc_matvec(matrix, vector)

    def matmat(block: np.ndarray) -> np.ndarray:
        return calc_matvec(matrix, block)

    return LinearOperator(
        matrix.shape,
        matvec=matvec,
        matmat=matmat,
        dtype=np.dtype(matrix.data.dtype) if matrix.nnz else np.dtype(np.float64),
    )
