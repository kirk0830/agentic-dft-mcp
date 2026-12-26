"""去算符语义通用收缩薄封装（ADR-0085 A3.3 G-C / G-D；零新物理公式）。

仅接线既有 C++ 核 / server RPC / cupy device 核：所有 ``normalization`` 显式透传（**缺省 1.0，
不隐式乘 1/Ω 或 −2**），``ncomp`` 支持 1/3/6 等任意正整数；不读 KB/UPF 驻留表。

- G-C：``quadratic_form_value`` / ``quadratic_form_contract`` 消费 ``(nband, rank)`` 投影 ``A``、
  ``(nband, rank, ncomp)`` 导数投影 ``u``、平铺 ``block_data`` + 列偏移 ``block_offsets``
  （长 ``nblocks+1``，首 0 末 rank；第 k 块在 ``block_data`` 中占 ``w_k²`` 个 float64）。
- G-D：``field_form_factor_force`` 消费 ``field_g`` 与逐子集 ``form_factor`` / ``atom_indices``，
  能量按与力精确 FD 配对的 ``E = −normalization·volume·Re Σ_G conj(field_g)·form_factor·
  Σ_{a∈subset} e^{−iG·R_a}`` 返回；MPI 轨 ``field_g`` / ``form_factor`` 为串行密度序全数组，
  由客户端按 rank 本地 G 块拼接下发，threads/GPU 轨 ``g_cart`` 须与 ``field_g`` 同序。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["field_form_factor_force", "quadratic_form_contract", "quadratic_form_value"]


def _owner(session: object) -> tuple[object, str]:
    owner = getattr(session, "_impl", session)
    return owner, str(getattr(owner, "backend", ""))


def _blocks_and_offsets(block_data: np.ndarray, block_offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """边界检查：列偏移首 0、非降，平铺块长等于 Σw_k²。"""
    data = np.ascontiguousarray(block_data, dtype=np.float64).reshape(-1)
    offsets = np.ascontiguousarray(block_offsets, dtype=np.int64).reshape(-1)
    if offsets.size < 2 or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError("block_offsets 须长 nblocks+1、首 0 且非降")
    widths = np.diff(offsets)
    expected = int(np.sum(widths.astype(np.int64) ** 2))
    if data.size != expected:
        raise ValueError(f"block_data 长度 {data.size} 与块宽平方和 {expected} 不符")
    return data, offsets


def _gpu_apply_blocks(projection: Any, block_data: np.ndarray, block_offsets: np.ndarray) -> Any:
    """device 侧逐块 ``D·A``（块数少，逐块 cupy matmul，D2H 零发生）。"""
    import cupy as cp  # noqa: PLC0415

    array = cp.asarray(projection, dtype=cp.complex128)
    result = cp.zeros_like(array)
    cursor = 0
    for begin, end in zip(block_offsets[:-1], block_offsets[1:]):
        width = int(end - begin)
        block = cp.asarray(
            block_data[cursor : cursor + width * width], dtype=cp.float64
        ).reshape(width, width)
        result[:, int(begin):int(end)] = array[:, int(begin):int(end)] @ block
        cursor += width * width
    return result


def quadratic_form_value(
    session: object,
    projection: np.ndarray,
    block_data: np.ndarray,
    block_offsets: np.ndarray,
    band_weights: np.ndarray,
    normalization: float = 1.0,
) -> float:
    """通用二次型能量 ``E = normalization · Σ_n f_n Re(A_n† D A_n)``。

    ``projection`` = ``A`` ``(nband, rank)`` complex128；``block_data`` = 逐块行主序平铺
    float64；``block_offsets`` = 长 ``nblocks+1`` 的列偏移前缀和（首 0 末 rank）；
    ``band_weights`` 长 ``nband``；``normalization`` 显式归一常数（缺省 1.0，不藏常数）。
    """
    from adm.binding import calc_quadratic_form_value as kernel  # noqa: PLC0415

    owner, track = _owner(session)
    data, offsets = _blocks_and_offsets(block_data, block_offsets)
    proj = np.ascontiguousarray(projection, dtype=np.complex128)
    weights = np.ascontiguousarray(band_weights, dtype=np.float64).reshape(-1)
    if proj.ndim != 2 or weights.size != proj.shape[0] or offsets[-1] != proj.shape[1]:
        raise ValueError("projection / band_weights / block_offsets 形状不符")
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415

        status, reply = owner._open(
            ops.OP_QUADRATIC_CONTRACT,
            [
                int(proj.shape[0]), 0, 0, float(normalization), data, offsets,
                np.zeros(0, dtype=np.int64), weights, proj, np.zeros(0, dtype=np.complex128),
            ],
        )
        if int(status) != 0 or len(reply) != 1:
            raise RuntimeError(f"OP_QUADRATIC_CONTRACT 能量回复异常：status=0x{int(status):04x}")
        return float(np.asarray(reply[0], dtype=np.float64)[0])
    if track == "gpu":
        import cupy as cp  # noqa: PLC0415

        projected = _gpu_apply_blocks(proj, data, offsets)
        energy = float(normalization) * cp.sum(
            cp.asarray(weights, dtype=cp.float64) * cp.real(cp.sum(cp.conj(cp.asarray(proj)) * projected, axis=1))
        )
        return float(cp.asnumpy(energy))
    return float(kernel(proj, data, offsets, weights, float(normalization)))


def quadratic_form_contract(
    session: object,
    projection: np.ndarray,
    projection_gradient: np.ndarray,
    block_data: np.ndarray,
    block_offsets: np.ndarray,
    atom_of_column: np.ndarray,
    band_weights: np.ndarray,
    normalization: float = 1.0,
    natom: int | None = None,
    ncomp: int = 3,
) -> np.ndarray:
    """通用二次型导数收缩，输出 ``(natom, ncomp)`` float64。

    公式 ``normalization · Re Σ_n f_n Σ_{c: atom_of_column[c]==a} conj((D A)_{n,c}) · u_{n,c,α}``；
    ``projection_gradient`` = ``u`` ``(nband, rank, ncomp)``；``normalization`` 显式透传
    （含符号/体积因子，缺省 1.0，不隐式乘 −2 或 1/Ω）；``ncomp ≥ 1``。
    """
    from adm.binding import calc_quadratic_force_contraction as kernel  # noqa: PLC0415

    owner, track = _owner(session)
    data, offsets = _blocks_and_offsets(block_data, block_offsets)
    proj = np.ascontiguousarray(projection, dtype=np.complex128)
    grad = np.ascontiguousarray(projection_gradient, dtype=np.complex128)
    columns = np.ascontiguousarray(atom_of_column, dtype=np.int32).reshape(-1)
    weights = np.ascontiguousarray(band_weights, dtype=np.float64).reshape(-1)
    if int(ncomp) < 1:
        raise ValueError("ncomp 须为正整数")
    if proj.ndim != 2 or grad.ndim != 3 or grad.shape != (proj.shape[0], proj.shape[1], int(ncomp)):
        raise ValueError("projection / projection_gradient / ncomp 形状不符")
    if columns.size != proj.shape[1] or weights.size != proj.shape[0] or offsets[-1] != proj.shape[1]:
        raise ValueError("atom_of_column / band_weights / block_offsets 形状不符")
    atom_count = int(natom) if natom is not None else (int(columns.max()) + 1 if columns.size else 0)
    if atom_count <= 0 or np.any(columns < 0) or np.any(columns >= atom_count):
        raise ValueError("atom_of_column 越界或 natom 非法")

    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415

        status, reply = owner._open(
            ops.OP_QUADRATIC_CONTRACT,
            [
                int(proj.shape[0]), atom_count, int(ncomp), float(normalization), data, offsets,
                columns.astype(np.int64), weights, proj, grad,
            ],
        )
        if int(status) != 0 or len(reply) != 1:
            raise RuntimeError(f"OP_QUADRATIC_CONTRACT 导数回复异常：status=0x{int(status):04x}")
        return np.asarray(reply[0], dtype=np.float64).reshape(atom_count, int(ncomp))
    if track == "gpu":
        import cupy as cp  # noqa: PLC0415

        projected = _gpu_apply_blocks(proj, data, offsets)
        weighted = cp.asarray(weights, dtype=cp.float64)[:, None, None] * cp.real(
            cp.conj(projected)[:, :, None] * cp.asarray(grad, dtype=cp.complex128)
        )
        force = cp.zeros((atom_count, int(ncomp)), dtype=cp.float64)
        cp.add.at(force, cp.asarray(columns), float(normalization) * cp.sum(weighted, axis=0))
        return np.asarray(cp.asnumpy(force), dtype=np.float64)
    return np.asarray(
        kernel(proj, grad, data, offsets, columns, weights, float(normalization), atom_count,
               int(ncomp)),
        dtype=np.float64,
    )


def _term_fields(term: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    indices = np.ascontiguousarray(term["atom_indices"], dtype=np.int64).reshape(-1)
    form = np.ascontiguousarray(term["form_factor"], dtype=np.complex128).reshape(-1)
    subset_positions = term.get("subset_positions")
    if subset_positions is not None:
        subset_positions = np.ascontiguousarray(subset_positions, dtype=np.float64).reshape(-1, 3)
    return indices, form, subset_positions


def field_form_factor_force(
    session: object,
    field_g: np.ndarray,
    terms: Sequence[dict[str, Any]],
    natom: int,
    volume: float,
    g_cart: np.ndarray | None = None,
    normalization: float = 1.0,
    positions: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """通用 G 空间形式因子力与能量，返回 ``(force(natom,3), energy)``。

    ``terms`` 每项 ``{"atom_indices": [...], "form_factor": (npt,) complex128,
    "subset_positions": optional (n_sub,3)}``；``subset_positions`` 缺省时优先用显式 ``positions``
    按 ``atom_indices`` 取行，再回退驻留 ``positions``（MPI 下未就绪返回可恢复错误，不崩溃）。
    能量 ``E = −normalization·volume·Re Σ_G conj(field_g)·form_factor·Σ_a e^{−iG·R_a}`` 与
    ``calc_form_factor_force`` 输出力精确配对（``F_a = −∂E/∂R_a`` 按位置导数符号约定）；
    ``normalization`` 显式透传（缺省 1.0，不藏体积/符号因子）。
    """
    from adm.binding import calc_field_form_factor as kernel  # noqa: PLC0415

    owner, track = _owner(session)
    field = np.ascontiguousarray(field_g, dtype=np.complex128).reshape(-1)
    atom_count = int(natom)
    if atom_count <= 0 or float(volume) <= 0.0:
        raise ValueError("natom 须为正且 volume 须为正")
    explicit_positions = None
    if positions is not None:
        raw_positions = np.asarray(positions, dtype=np.float64)
        if raw_positions.size != 3 * atom_count:
            raise ValueError("positions 元素数须为 3*natom")
        explicit_positions = raw_positions.reshape(atom_count, 3)
    force_sum = np.zeros((atom_count, 3), dtype=np.float64)
    energy_sum = 0.0
    if not terms:
        return force_sum, energy_sum

    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415

        packed_field = owner._density_operand(field)
        for term in terms:
            indices, form, subset_positions = _term_fields(term)
            if subset_positions is None and explicit_positions is not None:
                subset_positions = np.ascontiguousarray(explicit_positions[indices], dtype=np.float64)
            if subset_positions is not None and subset_positions.shape[0] != indices.size:
                raise ValueError("subset_positions 行数与 atom_indices 不符")
            status, reply = owner._open(
                ops.OP_FIELD_FORM_FACTOR,
                [
                    atom_count, float(volume), float(normalization), indices,
                    packed_field, owner._density_operand(form),
                    None if subset_positions is None else subset_positions.reshape(-1),
                ],
            )
            if int(status) != 0 or len(reply) != 1:
                raise RuntimeError(f"OP_FIELD_FORM_FACTOR 回复异常：status=0x{int(status):04x}")
            result = np.asarray(reply[0], dtype=np.float64)
            force_sum += result[: 3 * atom_count].reshape(atom_count, 3)
            energy_sum += float(result[3 * atom_count])
        return force_sum, energy_sum

    if g_cart is None:
        raise ValueError("threads/GPU 轨须显式传 g_cart (npt, 3)")
    vectors = np.ascontiguousarray(g_cart, dtype=np.float64).reshape(-1, 3)
    if vectors.shape[0] != field.size:
        raise ValueError("g_cart 行数与 field_g 长度不符")
    resident_positions = (
        explicit_positions
        if explicit_positions is not None
        else np.asarray(session.positions(), dtype=np.float64).reshape(atom_count, 3)
    )
    if track == "gpu":
        import cupy as cp  # noqa: PLC0415
        from adm.scf.forces_gpu import calc_form_factor_force as gpu_kernel  # noqa: PLC0415

        vectors_dev = cp.asarray(vectors, dtype=cp.float64)
        field_dev = cp.asarray(field, dtype=cp.complex128)
        for term in terms:
            indices, form, subset_positions = _term_fields(term)
            if np.any(indices < 0) or np.any(indices >= atom_count):
                raise ValueError("atom_indices 越界")
            sub_pos = (
                cp.asarray(subset_positions, dtype=cp.float64)
                if subset_positions is not None
                else cp.asarray(resident_positions[indices], dtype=cp.float64)
            )
            form_dev = cp.asarray(form, dtype=cp.complex128)
            part = gpu_kernel(sub_pos, vectors_dev, field_dev, form_dev, float(volume))
            force_sum[indices] += float(normalization) * np.asarray(part, dtype=np.float64)
            weight = -float(normalization) * float(volume) * cp.conj(field_dev) * form_dev
            phases = cp.sum(cp.exp(-1j * (vectors_dev @ sub_pos.T)), axis=1)
            energy_sum += float(cp.asnumpy(cp.real(weight @ phases)))
        return force_sum, energy_sum

    for term in terms:
        indices, form, subset_positions = _term_fields(term)
        if np.any(indices < 0) or np.any(indices >= atom_count):
            raise ValueError("atom_indices 越界")
        if form.size != field.size:
            raise ValueError("form_factor 长度与 field_g 不符")
        sub_pos = (
            subset_positions if subset_positions is not None
            else np.ascontiguousarray(resident_positions[indices], dtype=np.float64)
        )
        if sub_pos.shape != (indices.size, 3):
            raise ValueError("subset_positions 形状与 atom_indices 不符")
        part, energy = kernel(sub_pos, vectors, field, form, float(volume), float(normalization))
        force_sum[indices] += np.asarray(part, dtype=np.float64)
        energy_sum += float(energy)
    return force_sum, energy_sum
