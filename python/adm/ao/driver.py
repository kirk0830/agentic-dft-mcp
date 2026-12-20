"""AO 最小闭环：双中心表 → ``(I,J,R)`` 块 → 元素级 CSR → 本征求解 → 写回 ``AoEigenPair``。

本卡范围＝**装配到求解的最小闭环**（ADR-0071 D1 的显式偏离：矩阵先驻留 Python 侧；接口按
「只经 LinearOperator 回调消费」设计，后续 C++ 侧 AO 驻留容器卡换实现的只有矩阵存储与
matvec 回调，求解侧不改）。不接 PW 表达式体系、不接会话层、不接 MCP。

哈密顿量本卡取 **动能双中心块** ``H = −∇²``（Ry 制，见 :mod:`adm.ao.radial`）；局域势/非局域
投影的 AO 矩阵元不在本卡范围（I6c §4：本仓无 AO V_eff 路径）。经典能量/占据数由调用方在本征值上
另算（占据 kernel 见 :func:`adm.scf.occupation.calc_occ_fermi_entropy`，注意它吃 **Hartree**，
本模块本征值单位是 **Ry**：``1 Ry = ½ Ha``）。
"""

from __future__ import annotations

import numpy as np

from adm.ao.angular import GauntTableCache
from adm.ao.blocks import assemble_pair_blocks, fold_to_k
from adm.ao.neighbors import NeighborTableCache
from adm.ao.solve import AoEigenPair, solve_generalized
from adm.ao.two_center import AoTwoCenterTable, build_two_center_table

__all__ = ["AoSetupCache", "run_minimal_loop"]


class AoSetupCache:
    """AO 最小闭环的 setup 缓存（近邻表几何键控 + Gaunt 表 ``lmax`` 键控）。

    由调用方显式创建并跨多次 :func:`run_minimal_loop` 传入，实现「同几何整轮 SCF 只建一次」；
    不是全局单例，几何/lmax 变化时各自重建。构建次数见 ``neighbors.build_count`` /
    ``gaunt.build_count``。
    """

    def __init__(self) -> None:
        self.neighbors = NeighborTableCache()
        self.gaunt = GauntTableCache()


def run_minimal_loop(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None = None,
    k_point: np.ndarray | None = None,
    n_bands: int | None = None,
    table: AoTwoCenterTable | None = None,
    method: str = "lobpcg",
    seed: int = 0,
    cache: AoSetupCache | None = None,
) -> AoEigenPair:
    """跑通 AO 最小闭环并写回本征对。

    Args
        bases: 物种 basis 列表（:class:`adm.ao_basis.AtomicOrbitalBasis`）。
        atom_basis: (natom,) 每个原子用哪个 basis 的下标。
        positions: (natom, 3) 原子坐标（Bohr）。
        lattice: (3, 3) 晶格矢量（行，Bohr）或 ``None``（孤立分子，只有 Γ 点）。
        k_point: (3,) 笛卡尔 k 点（Bohr⁻¹）或 ``None``（Γ 点）。
        n_bands: 要的本征对数；``None`` = 全部基函数数。
        table: 已建好的 :class:`AoTwoCenterTable`（setup 一次建、反复复用）；``None`` = 现建。
        method: 见 :func:`adm.ao.solve.solve_generalized`（``"lobpcg"`` / ``"eigsh"`` / ``"dense"``）。
        seed: lobpcg 初始块随机种子。
        cache: :class:`AoSetupCache`（setup 一次建、跨迭代/重复求解复用近邻表与 Gaunt 表）；
            ``None`` = 本次调用内临时缓存（单次建一次，不跨调用复用）。

    Returns
        :class:`AoEigenPair`（本征值单位 Ry，升序；本征矢列为 ``cᵀSc = 1``）。

    Raises
        ValueError: 参数非法（由各子步骤显式拒绝）。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    resolved_table = build_two_center_table(bases) if table is None else table
    resolved_cache = AoSetupCache() if cache is None else cache
    angular_limit = max(int(bases[int(index)].meta["lmax"]) for index in set(mapping.tolist()))
    gaunt = resolved_cache.gaunt.get(angular_limit)
    cutoffs = np.asarray(
        [float(bases[int(index)].meta["rcut"]) for index in mapping.tolist()], dtype=np.float64
    )
    pairs = resolved_cache.neighbors.get(coords, lattice, cutoffs)
    blocks = assemble_pair_blocks(bases, mapping, gaunt, resolved_table, coords, lattice, pairs)
    matrices = fold_to_k(blocks, lattice, k_point, bases, mapping)
    size = matrices["kinetic"].shape[0]
    return solve_generalized(
        matrices["kinetic"],
        matrices["overlap"],
        size if n_bands is None else int(n_bands),
        method=method,
        seed=seed,
    )
