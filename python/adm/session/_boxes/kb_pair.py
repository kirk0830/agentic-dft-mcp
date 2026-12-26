"""配对 ``Q†DQ`` 厄米 KB 盒算符的 numpy 组装（threads 轨；W1-B1）。

``Q`` = 带权求积 ``B·w`` + ``flat_index`` gather，``Q†`` = 精确伴随散射 +
逐盒 ``B`` matmul + 乘 ``w``。所有块 ``(rows, f_blocks, weight_blocks)`` 由调用方
（``_kb_uniform_blocks`` / ``_kb_spherical_blocks``）一次构建后直接传入，禁第二份块列表。
GPU / MPI 轨复用本模块的索引置换判据与配对契约，数值后端各自实现。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["apply_box_adjoint", "assemble_bra", "pair_bra_and_field", "scatter_adjoint"]


def assemble_bra(
    descriptor: dict,
    per_band: Sequence[Sequence[NDArray[np.complex128]]],
) -> NDArray[np.complex128]:
    """从逐带逐盒行积分装配纯 bra ``A = flat[flat_index]`` ``(nband, rank)``；禁调 ``kb_p``。"""
    flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    nband = len(per_band)
    bra = np.empty((nband, int(flat_index.size)), dtype=np.complex128)
    for band in range(nband):
        flat = np.concatenate(list(per_band[band]))
        bra[band, :] = flat[flat_index]
    return bra


def scatter_adjoint(
    d_a: NDArray[np.complex128],
    flat_index: NDArray[np.int64],
    total_flat_rows: int,
) -> NDArray[np.complex128]:
    """``T†`` 精确伴随散射：按 ``flat_sum[:, r] = Σ_{c : flat_index[c] == r} d_a[:, c]`` 聚合。

    ``flat_index`` 为 ``[0, total_flat_rows)`` 的置换时（正常原子盒一一对应）用逆置换
    ``inv_perm`` 一次 gather，零循环；否则回退 ``np.add.at`` 保证一对多同样精确。
    """
    index = np.asarray(flat_index, dtype=np.int64)
    if int(index.size) == int(total_flat_rows) and int(np.unique(index).size) == int(
        total_flat_rows
    ):
        return d_a[:, np.argsort(index)]
    # 通用回退：非置换（一对多 / 行未用）时逐列确定性累加，正确性优先。
    flat_sum = np.zeros((int(d_a.shape[0]), int(total_flat_rows)), dtype=np.complex128)
    np.add.at(flat_sum, (slice(None), index), d_a)
    return flat_sum


def apply_box_adjoint(
    flat_sum: NDArray[np.complex128],
    rows: Sequence[int],
    f_blocks: Sequence[NDArray[np.float64]],
    weight_blocks: Sequence[NDArray[np.float64]],
) -> NDArray[np.complex128]:
    """逐盒 ket 场 ``f_p = Σ_r B_{r,p}·w_p·flat_sum[r]``，拼成 ``(nband, Σnpt_box)``。"""
    contribs: list[NDArray[np.complex128]] = []
    row_off = 0
    for box, nrow in enumerate(rows):
        nrow = int(nrow)
        contribs.append(
            (flat_sum[:, row_off : row_off + nrow] @ f_blocks[box])
            * weight_blocks[box][np.newaxis, :]
        )
        row_off += nrow
    return np.ascontiguousarray(np.concatenate(contribs, axis=1), dtype=np.complex128)


def pair_bra_and_field(
    descriptor: dict,
    rows: Sequence[int],
    per_band: Sequence[Sequence[NDArray[np.complex128]]],
    f_blocks: Sequence[NDArray[np.float64]],
    weight_blocks: Sequence[NDArray[np.float64]],
    blocks: Sequence[NDArray[np.float64]],
    offsets: Sequence[int],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], dict[str, object]]:
    """一次算出纯 bra ``A``、配对 ket 盒场 ``box_field`` 与散射元数据（供 Wᵀ 消费）。"""
    from adm.scf.hamiltonian import apply_kb_d_blocks  # noqa: PLC0415（避开导入环）

    bra = assemble_bra(descriptor, per_band)
    d_a = apply_kb_d_blocks(bra, blocks, offsets)
    index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    total_flat_rows = sum(int(entry) for entry in rows)
    is_permutation = (
        int(index.size) == total_flat_rows
        and int(np.unique(index).size) == total_flat_rows
    )
    flat_sum = scatter_adjoint(d_a, index, total_flat_rows)
    box_field = apply_box_adjoint(flat_sum, rows, f_blocks, weight_blocks)
    return bra, box_field, {"flat_index": index, "permutation": is_permutation}
