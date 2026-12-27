"""AO 广义本征 ``H c = S c ε``：lobpcg 主路 / eigsh 交叉验证 / 稠密 LAPACK oracle + S 奇异分岔。

分发路线（ADR-0071 D1/D3，**不自研迭代器**）：

- 矩阵只经 :class:`scipy.sparse.linalg.LinearOperator` **回调**交给求解器
  （:func:`adm.ao.sparse.build_linear_operator`；不交 scipy 稀疏容器）。
- **lobpcg 主路**：``S`` 正定（最小本征值 ``> floor``）走广义 ``lobpcg(A, X, B=S)``；
  ``S`` 奇异/近奇异走**阈值截断 Löwdin**：``X = V diag(1/√λ [λ > floor]) V†``，解标准问题
  ``(X† H X) y = ε y``（``H`` 仍只经回调消费：``x ↦ X†·h(X x)``），本征矢回代 ``c = X y``。
- **eigsh 交叉验证**：``eigsh(A, k, M=S, which='SA')``（广义关键字是 ``M=``，``B=`` 已移除；
  **把逆算子误当 ``M`` 会静默得到另一问题的谱**，见测试的负例）。只用于 ``S`` 正定情形。
- **稠密 oracle**：``scipy.linalg.eigh(H, S)``（小规模参考，ADR-0071 D3）。

**单位与复数域**（ADR-0088 D6）：输入 ``H`` 与本征值 ``AoEigenPair.eigenvalues``、残差
``residuals`` 均为 **Hartree**（``H = −½∇² + V``），``S`` 无量纲；所有内积与 Löwdin 变换按
共轭转置 ``†`` 定义，支持 ``float64`` 实对称与 ``complex128`` Hermitian（任意 k 点），
正交归一条件为 ``c† S c = I``（标准问题 ``c† c = I``）。

**钉死的阈值与规模**（ADR-0071 D3 要求「阈值与正规模必须在实施卡钉死并有测试」）：

- ``OVERLAP_NULL_FACTOR = 100``：``floor = 100 · n · eps · λ_max(S)``。``λ ≤ floor`` 视为数值零
  （roundoff 级；真实但小的物理本征值如 ``1e-6`` 仍在阈值之上，不被误丢）。
- ``EIGENPAIR_RESIDUAL_TOL = 1e-8``：收敛判读 ``‖H c_i − ε_i S c_i‖ ≤ tol·(1 + |ε_i|)``
  （lobpcg 1.18 无 ``retConv``，未收敛判读由我方做）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh as _dense_eigh
from scipy.sparse.linalg import LinearOperator, eigsh, lobpcg

from adm.ao.sparse import AoCsrMatrix, build_linear_operator, calc_dense

__all__ = [
    "OVERLAP_NULL_FACTOR",
    "EIGENPAIR_RESIDUAL_TOL",
    "EIGENPAIR_MAX_ITER",
    "AoEigenPair",
    "calc_overlap_floor",
    "calc_lowdin_inverse_sqrt",
    "calc_eigenpair_residuals",
    "solve_generalized",
    "solve_dense_generalized",
]

#: S 奇异阈值系数：``floor = OVERLAP_NULL_FACTOR · n · eps · λ_max``（钉死，有测试）。
OVERLAP_NULL_FACTOR = 100.0
#: 收敛判读容差：``‖Hc − εSc‖ ≤ tol·(1 + |ε|)``（钉死，有测试）。
EIGENPAIR_RESIDUAL_TOL = 1e-8
#: lobpcg/eigsh 最大迭代数。
EIGENPAIR_MAX_ITER = 400

#: 求解路由名（``AoEigenPair.route`` 取值）。
ROUTE_DENSE = "dense"
ROUTE_LOBPCG = "lobpcg"
ROUTE_LOBPCG_LOWDIN = "lobpcg-lowdin"
ROUTE_EIGSH = "eigsh"


@dataclass(frozen=True)
class AoEigenPair:
    """一次本征求解的结果记录（T038）：本征值（Ha）+ 本征矢 + 残差/收敛/路由（纯数据）。"""

    eigenvalues: np.ndarray
    coefficients: np.ndarray
    residuals: np.ndarray
    converged: bool
    route: str


def calc_overlap_floor(overlap_eigenvalues: np.ndarray) -> float:
    """钉死的 S 数值零阈值：``OVERLAP_NULL_FACTOR · n · eps · max(λ)``。

    Args
        overlap_eigenvalues: (n,) S 的本征值（任意顺序）。

    Returns
        float：阈值（``λ ≤ floor`` 视为数值零）。

    Raises
        ValueError: 空数组。
    """
    values = np.asarray(overlap_eigenvalues, dtype=np.float64)
    if values.size == 0:
        raise ValueError("overlap_eigenvalues must be non-empty")
    largest = max(float(np.max(values)), 0.0)
    return float(OVERLAP_NULL_FACTOR * values.size * np.finfo(np.float64).eps * largest)


def calc_lowdin_inverse_sqrt(overlap_dense: np.ndarray, floor: float) -> np.ndarray:
    """阈值截断 Löwdin 变换 ``X = V diag(1/√λ [λ > floor] else 0) V†``（厄米正半定）。"""
    basis, scale = _calc_kept_subspace(overlap_dense, floor)
    return (basis * scale) @ basis.conj().T


def _calc_kept_subspace(
    overlap_dense: np.ndarray, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """``S`` 的保留子空间正交基 ``V_keep``（n×r）与缩放 ``1/√λ``（r,）—— 求解只在 r 维子空间里做。

    直接在原 n 维空间用 ``X† H X`` 求最低带会把被丢弃的零方向当成本征值 0（它们确实是
    ``X† H X`` 的零本征值）—— 故 Löwdin 分岔在**保留子空间**里求解，回代 ``c = V_keep·scale·y``。
    按输入 dtype 保复数（``np.result_type(..., np.float64)``），禁强转 ``float64`` 丢虚部。
    """
    dense = np.asarray(overlap_dense)
    values, vectors = np.linalg.eigh(dense.astype(np.result_type(dense.dtype, np.float64), copy=False))
    kept = values > float(floor)
    return vectors[:, kept], 1.0 / np.sqrt(values[kept])


def calc_eigenpair_residuals(
    h_operator: LinearOperator,
    s_operator: LinearOperator,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> np.ndarray:
    """逐带残差范数 ``‖H c_i − ε_i S c_i‖₂``（Ha；``c_i`` 为 ``eigenvectors`` 第 i 列）。

    ``np.linalg.norm`` 对复数残差取模平方和开方，恒为实非负；本征值恒实（Hartree）。
    """
    h_images = h_operator.matmat(eigenvectors)
    s_images = s_operator.matmat(eigenvectors)
    defect = h_images - s_images * np.asarray(eigenvalues, dtype=np.float64)[np.newaxis, :]
    return np.linalg.norm(defect, axis=0)


def solve_generalized(
    h_matrix: AoCsrMatrix,
    s_matrix: AoCsrMatrix,
    n_bands: int,
    method: str = "lobpcg",
    seed: int = 0,
) -> AoEigenPair:
    """解广义本征 ``H c = S c ε`` 的最低 ``n_bands`` 带（S 奇异时走阈值 Löwdin 分岔）。

    Args
        h_matrix, s_matrix: :class:`adm.ao.sparse.AoCsrMatrix`（同形；``H`` 单位 Ha，
            ``S`` 无量纲；支持 ``float64`` 实对称与 ``complex128`` Hermitian）。
        n_bands: 要的本征对数（``1 ≤ n_bands ≤ n``；lobpcg 建议 ``n_bands < n``）。
        method: ``"lobpcg"``（主路）/ ``"eigsh"``（交叉验证，仅 S 正定，支持复数 Hermitian）/
            ``"dense"``（LAPACK oracle）。
        seed: 初始块随机种子（lobpcg；确定可复现）。

    Returns
        :class:`AoEigenPair`（本征值 Ha、升序；列满足 ``c† S c = I``）。

    Raises
        ValueError: 形状/参数非法，或 ``eigsh`` 遇到非正定 S。
    """
    if h_matrix.shape != s_matrix.shape or h_matrix.shape[0] != h_matrix.shape[1]:
        raise ValueError(f"need square same-shape matrices, got {h_matrix.shape}/{s_matrix.shape}")
    size = h_matrix.shape[0]
    if not 1 <= int(n_bands) <= size:
        raise ValueError(f"n_bands must be in [1, {size}], got {n_bands!r}")
    if method == "dense":
        return solve_dense_generalized(calc_dense(h_matrix), calc_dense(s_matrix), n_bands)
    if method not in ("lobpcg", "eigsh"):
        raise ValueError(f"unknown method {method!r}; expected 'lobpcg', 'eigsh' or 'dense'")
    h_operator = build_linear_operator(h_matrix)
    s_operator = build_linear_operator(s_matrix)
    s_dense = calc_dense(s_matrix)
    s_eigenvalues = np.linalg.eigvalsh(s_dense)
    floor = calc_overlap_floor(s_eigenvalues)
    positive = bool(float(s_eigenvalues.min()) > floor)
    if method == "eigsh":
        if not positive:
            raise ValueError("eigsh route needs positive-definite overlap (S 奇异请走 lobpcg 分岔)")
        if int(n_bands) >= size:
            raise ValueError(
                f"eigsh (ARPACK) needs n_bands < n_basis = {size}, got n_bands={n_bands}"
            )
        return _solve_eigsh(h_operator, s_operator, int(n_bands))
    if positive:
        return _solve_lobpcg(h_operator, s_operator, int(n_bands), seed)
    return _solve_lowdin_lobpcg(h_operator, s_operator, s_dense, floor, int(n_bands), seed)


def solve_dense_generalized(
    h_dense: np.ndarray, s_dense: np.ndarray, n_bands: int | None = None
) -> AoEigenPair:
    """稠密 LAPACK oracle：``scipy.linalg.eigh(H, S)``（S 不 PD 时走稠密阈值 Löwdin）。

    Args
        h_dense, s_dense: (n, n) 稠密对称/厄米矩阵（``H`` 单位 Ha，``S`` 无量纲）。
        n_bands: 只取最低若干带（``None`` = 全部）。

    Returns
        :class:`AoEigenPair`（``eigenvalues`` 单位 Ha，``route="dense"``）。
    """
    h_dense = np.asarray(h_dense)
    s_dense = np.asarray(s_dense)
    s_values, s_vectors = np.linalg.eigh(s_dense)
    floor = calc_overlap_floor(s_values)
    if float(s_values.min()) > floor:
        values, vectors = _dense_eigh(h_dense, s_dense)
    else:
        basis, scale = _calc_kept_subspace(s_dense, floor)
        scaled_basis = basis * scale
        values, reduced_vectors = np.linalg.eigh(scaled_basis.conj().T @ h_dense @ scaled_basis)
        vectors = scaled_basis @ reduced_vectors
    h_operator = LinearOperator(h_dense.shape, matvec=lambda x: h_dense @ x)
    s_operator = LinearOperator(s_dense.shape, matvec=lambda x: s_dense @ x)
    if n_bands is not None:
        values = values[: int(n_bands)]
        vectors = vectors[:, : int(n_bands)]
    residuals = calc_eigenpair_residuals(h_operator, s_operator, values, vectors)
    return AoEigenPair(
        eigenvalues=np.asarray(values, dtype=np.float64),
        coefficients=np.asarray(vectors),
        residuals=residuals,
        converged=_calc_converged(values, residuals),
        route=ROUTE_DENSE,
    )


def _solve_lobpcg(
    h_operator: LinearOperator,
    s_operator: LinearOperator,
    n_bands: int,
    seed: int,
) -> AoEigenPair:
    initial = _calc_initial_block(h_operator, n_bands, seed)
    values, vectors = lobpcg(
        h_operator, initial, B=s_operator, largest=False,
        tol=EIGENPAIR_RESIDUAL_TOL, maxiter=EIGENPAIR_MAX_ITER, M=None,
    )
    values, vectors = _sort_eigenpairs(values, vectors)
    residuals = calc_eigenpair_residuals(h_operator, s_operator, values, vectors)
    return AoEigenPair(values, vectors, residuals, _calc_converged(values, residuals), ROUTE_LOBPCG)


def _solve_lowdin_lobpcg(
    h_operator: LinearOperator,
    s_operator: LinearOperator,
    s_dense: np.ndarray,
    floor: float,
    n_bands: int,
    seed: int,
) -> AoEigenPair:
    basis, scale = _calc_kept_subspace(s_dense, floor)
    rank = basis.shape[1]
    if rank < n_bands:
        raise ValueError(
            f"overlap rank {rank} (eigenvalues above floor) is smaller than n_bands {n_bands}"
        )
    reduced_h = LinearOperator(
        (rank, rank),
        matvec=lambda vector: scale * (
            basis.conj().T @ h_operator.matvec(basis @ (scale * vector))
        ),
        dtype=np.result_type(basis.dtype, h_operator.dtype, np.float64),
    )
    initial = _calc_initial_block(reduced_h, n_bands, seed)
    values, reduced_vectors = lobpcg(
        reduced_h, initial, largest=False,
        tol=EIGENPAIR_RESIDUAL_TOL, maxiter=EIGENPAIR_MAX_ITER, M=None,
    )
    reduced_vectors = _normalize_standard(reduced_vectors)
    values, reduced_vectors = _sort_eigenpairs(values, reduced_vectors)
    vectors = basis @ (scale[:, np.newaxis] * reduced_vectors)
    residuals = calc_eigenpair_residuals(h_operator, s_operator, values, vectors)
    return AoEigenPair(
        values, vectors, residuals, _calc_converged(values, residuals), ROUTE_LOBPCG_LOWDIN
    )


def _solve_eigsh(
    h_operator: LinearOperator, s_operator: LinearOperator, n_bands: int
) -> AoEigenPair:
    """ARPACK ``eigsh``：支持实对称与 ``complex128`` Hermitian（``M=S`` 正定）。"""
    values, vectors = eigsh(
        h_operator, k=n_bands, M=s_operator, which="SA",
        tol=EIGENPAIR_RESIDUAL_TOL, maxiter=EIGENPAIR_MAX_ITER,
    )
    values, vectors = _sort_eigenpairs(values, vectors)
    residuals = calc_eigenpair_residuals(h_operator, s_operator, values, vectors)
    return AoEigenPair(values, vectors, residuals, _calc_converged(values, residuals), ROUTE_EIGSH)


def _calc_initial_block(operator: LinearOperator, n_bands: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(int(seed))
    shape = (operator.shape[0], n_bands)
    real = generator.standard_normal(shape)
    if np.issubdtype(np.dtype(operator.dtype), np.complexfloating):
        return real + 1j * generator.standard_normal(shape)
    return real


def _sort_eigenpairs(values: np.ndarray, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(np.asarray(values, dtype=np.float64))
    return np.asarray(values, dtype=np.float64)[order], np.asarray(vectors)[:, order]


def _normalize_standard(vectors: np.ndarray) -> np.ndarray:
    """逐列标准正交归一 ``c† c = 1``（``np.linalg.norm`` 对复数取模，恒为实非负）。"""
    norms = np.linalg.norm(vectors, axis=0)
    return vectors / np.where(norms > 0.0, norms, 1.0)


def _calc_converged(eigenvalues: np.ndarray, residuals: np.ndarray) -> bool:
    scale = 1.0 + np.abs(np.asarray(eigenvalues, dtype=np.float64))
    return bool(np.all(np.asarray(residuals, dtype=np.float64) <= EIGENPAIR_RESIDUAL_TOL * scale))
