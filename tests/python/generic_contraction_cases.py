"""W6-3a 独立 numpy 参考数据与公式（不 import 任何生产核，专供跨轨对拍）。"""

from __future__ import annotations

import numpy as np

__all__ = [
    "G_D_ENERGY_NOTE",
    "make_gc_case",
    "make_gd_case",
    "reference_gc_contract",
    "reference_gc_value",
    "reference_gd_force_energy",
]

G_D_ENERGY_NOTE = (
    "E = -normalization·volume·Re Σ_G conj(field_g)·form_factor·Σ_a exp(-iG·R_a)，"
    "F_a = -∂E/∂R_a 的符号由上述指数相位与 calc_form_factor_force 精确配对"
)


def make_gc_case(ncomp: int = 3) -> dict:
    """非平凡随机构造：跨 2 块（宽 2/3）实对称正定/不定混合，normalization=-0.37。"""
    rng = np.random.default_rng(20261227)
    nband, natom = 3, 2
    offsets = np.array([0, 2, 5], dtype=np.int64)
    columns = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    raw = rng.normal(size=(nband, int(offsets[-1]))) + 1j * rng.normal(
        size=(nband, int(offsets[-1]))
    )
    grad = rng.normal(size=(nband, int(offsets[-1]), ncomp)) + 1j * rng.normal(
        size=(nband, int(offsets[-1]), ncomp)
    )
    weights = rng.uniform(-1.0, 1.0, size=nband)
    blocks = []
    for left, right in zip(offsets[:-1], offsets[1:]):
        width = int(right - left)
        matrix = rng.normal(size=(width, width))
        blocks.append(0.5 * (matrix + matrix.T))
    return {
        "projection": np.ascontiguousarray(raw, dtype=np.complex128),
        "projection_gradient": np.ascontiguousarray(grad, dtype=np.complex128),
        "block_data": np.ascontiguousarray(np.concatenate([b.ravel() for b in blocks]), dtype=np.float64),
        "block_offsets": offsets,
        "atom_of_column": columns,
        "band_weights": np.ascontiguousarray(weights, dtype=np.float64),
        "normalization": -0.37,
        "natom": natom,
        "ncomp": ncomp,
    }


def _dense_blocks(case: dict) -> np.ndarray:
    rank = int(case["block_offsets"][-1])
    dense = np.zeros((rank, rank), dtype=np.float64)
    blocks = case["block_data"].ravel()
    cursor = 0
    for left, right in zip(case["block_offsets"][:-1], case["block_offsets"][1:]):
        width = int(right - left)
        dense[int(left):int(right), int(left):int(right)] = blocks[
            cursor : cursor + width * width
        ].reshape(width, width)
        cursor += width * width
    return dense


def reference_gc_value(case: dict) -> float:
    """E = normalization · Σ_n f_n Re(A_n† D A_n)。"""
    dense = _dense_blocks(case)
    applied = case["projection"] @ dense.T
    return float(
        case["normalization"]
        * np.sum(case["band_weights"] * np.real(np.sum(np.conj(case["projection"]) * applied, axis=1)))
    )


def reference_gc_contract(case: dict) -> np.ndarray:
    """F = normalization · Re Σ_n f_n Σ_{c: atom_of_column[c]==a} conj((D A)_{n,c}) · u_{n,c,α}。"""
    dense = _dense_blocks(case)
    applied = case["projection"] @ dense.T
    nband, rank, ncomp = case["projection_gradient"].shape
    weighted = (
        case["band_weights"][:, None, None]
        * np.real(np.conj(applied)[:, :, None] * case["projection_gradient"]).reshape(nband, rank, ncomp)
    )
    per_column = np.sum(weighted, axis=0)
    force = np.zeros((case["natom"], ncomp), dtype=np.float64)
    np.add.at(force, case["atom_of_column"], per_column)
    return force * case["normalization"]


def make_gd_case() -> dict:
    """非对称 3 原子、2 物种子集映射（atom_indices 覆盖不同全局行）。"""
    rng = np.random.default_rng(20261228)
    natom, npt = 3, 11
    positions = np.array(
        [[0.2, -0.4, 0.7], [-1.1, 0.35, 0.9], [0.55, 1.2, -0.3]], dtype=np.float64
    )
    g_cart = np.ascontiguousarray(rng.normal(size=(npt, 3)) * 1.3, dtype=np.float64)
    field_g = np.ascontiguousarray(
        rng.normal(size=npt) + 1j * rng.normal(size=npt), dtype=np.complex128
    )
    terms = [
        {
            "atom_indices": np.array([0, 2], dtype=np.int64),
            "form_factor": np.ascontiguousarray(
                rng.normal(size=npt) + 1j * rng.normal(size=npt), dtype=np.complex128
            ),
        },
        {
            "atom_indices": np.array([1], dtype=np.int64),
            "form_factor": np.ascontiguousarray(
                rng.normal(size=npt) + 1j * rng.normal(size=npt), dtype=np.complex128
            ),
        },
    ]
    return {
        "positions": positions,
        "g_cart": g_cart,
        "field_g": field_g,
        "terms": terms,
        "natom": natom,
        "volume": 17.3,
        "normalization": 0.71,
    }


def reference_gd_force_energy(
    positions: np.ndarray,
    g_cart: np.ndarray,
    field_g: np.ndarray,
    terms: list[dict],
    volume: float,
    normalization: float,
) -> tuple[np.ndarray, float]:
    """按 ``calc_form_factor_force`` 逐 G 逐原子相位导数写出的独立 numpy 参考。"""
    natom = positions.shape[0]
    force = np.zeros((natom, 3), dtype=np.float64)
    energy = 0.0
    for term in terms:
        indices = np.asarray(term["atom_indices"], dtype=np.int64).reshape(-1)
        sub_pos = positions[indices]
        weight = -normalization * volume * np.conj(field_g) * np.asarray(term["form_factor"])
        phase = np.exp(-1j * (g_cart @ sub_pos.T))
        scale = np.imag(weight[:, None] * phase)
        force[indices] += scale.T @ g_cart
        energy += float(np.real(np.sum(weight[:, None] * phase)))
    return force, energy
