"""AO 端到端 driver：最小闭环（动能-only，``run_minimal_loop``）与含势环（``run_potential_loop``）。

``run_minimal_loop``（A1，数值语义**未改**）：双中心表 → ``(I,J,R)`` 块 → 元素级 CSR → 本征求解 →
写回 ``AoEigenPair``。哈密顿量取 **动能双中心块** ``H = −∇²``（Ry 制）。

``run_potential_loop``（wave-23/A3，Python-only 参考档）：把 A2 势块与 A1 的 S/T 表合流成完整
AO 最小闭环并装配 ``run_scf`` 口径的总能量（ADR-0073 D1/D4）：

    D → ρ(r)（:mod:`adm.ao.rho` 辅助网格直评）→ ``fft_grid_to_g`` → ``calc_vhartree``（G=0→0）
      → V_total(r)=FFT⁻¹[vh_g+vloc_g]+vxc(r)（Hartree，既有核）
      → **×2 → Ry**（:data:`adm.ao.energy.HARTREE_TO_RYDBERG`，A2 披露 3 的边界换算）
      → A2 ``assemble_potential_blocks`` → ``add_pair_blocks(T, V)`` → ``fold_to_k`` → CSR → solve
      → 本征对 + 占据（``calc_occ_fermi_entropy``，本征值 Ry→Ha 后进 kernel）
      → D_out → 线性混合迭代至密度残差收敛
      → 总能量 = 带能 − 双计 + E_Ewald（:func:`adm.ao.energy.assemble_energy_terms` 复用
        ``run_scf._energy._calc_energy_terms``：四项 G=0/α_Z/Ewald 配对同源）。

范围与口径（密封卡面）：
- **Γ 点参考档**（``k_point=None``）：ρ(r) 为周期 Γ 密度；k 折叠仍由 ``fold_to_k`` 提供但本入口
  只做 Γ（非 Γ 密度需复 Bloch 系数的 |ψ|²，不在本卡）。
- **单物种局域赝势**（``pseudopotential`` = ``read_upf`` 数据袋）：无 KB 非局域、无 NLCC 芯
  （``rho_core_grid=None`` 即零芯；如需 NLCC 可显式传芯密度）。参考输入与 PW 参考同源：
  ``V_loc(G)`` 走既有 ``calc_vloc``（含 G=0 α_Z）、``vxc`` 默认 ``calc_exc_vxc_lda_pz``、
  ``E_Ewald`` 走既有 ``calc_ewald_energy``（``cutoff_rho = 4·cutoff_hartree``，与 ``run_scf``
  同口径）。
- **球格点生命周期**：``sphere_cache`` 与 ``cache``（近邻表/Gaunt）由调用方显式持有并传入，
  同几何整个 SCF 只建 1 次（A1b/A2 计数判据）；组内不使用键控缓存对象。AO 网格点值在几何固定时
  与迭代无关，循环外预计算一次（:func:`adm.ao.rho.calc_orbital_grid_values`）后在迭代内复用
  （只做 hoist，不跨调用驻留）。
- **数据面（ADR-0056 §9）**：默认参考档非热点计算；ρ/V 缓冲在本次调用内分配、循环内复用、
  随后由返回 dict 交调用方持有（可显式读写，不做宿主↔设备/MPI 搬运）；几何/表的属主是调用方；
  本入口不持全局状态、不改既有 ``run_minimal_loop`` 数值语义。
"""

from __future__ import annotations

import numpy as np

from adm.ao.angular import GauntTableCache
from adm.ao.blocks import add_pair_blocks, assemble_pair_blocks, fold_to_k
from adm.ao.energy import (
    assemble_energy_terms,
    calc_hartree_potential_grid,
    calc_kinetic_energy,
    calc_local_potential_g,
    calc_rydberg_field,
    calc_total_potential_grid,
)
from adm.ao.neighbors import NeighborTableCache
from adm.ao.potential import (
    SphericalGridCache,
    assemble_potential_blocks,
    calc_sphere_orders,
)
from adm.ao.rho import (
    AoDensityMatrix,
    build_density_matrix,
    calc_orbital_grid_values,
    calc_rho_grid,
)
from adm.ao.solve import AoEigenPair, solve_generalized
from adm.ao.sparse import calc_dense
from adm.ao.two_center import AoTwoCenterTable, build_two_center_table
from adm.scf.ewald import calc_ewald_energy
from adm.scf.occupation import calc_occ_fermi_entropy
from adm.scf.planewave import enumerate_planewaves
from adm.scf.potential import calc_exc_vxc_lda_pz

__all__ = ["AoSetupCache", "run_minimal_loop", "run_potential_loop"]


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


def run_potential_loop(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    cutoff_hartree: float,
    pseudopotential: dict,
    n_electrons: float,
    *,
    lattice: np.ndarray | None = None,
    n_bands: int | None = None,
    smearing_sigma: float = 1e-3,
    smearing_method: str = "fermi-dirac",
    mix_factor: float = 0.5,
    max_iter: int = 100,
    tol_drho: float = 1e-9,
    table: AoTwoCenterTable | None = None,
    cache: AoSetupCache | None = None,
    sphere_cache: SphericalGridCache | None = None,
    radial_order: int | None = None,
    angular_order: int | None = None,
    quadrature: object | None = None,
    calc_exc_vxc: object | None = None,
    rho_core_grid: np.ndarray | None = None,
    method: str = "dense",
    seed: int = 0,
) -> dict:
    """含势环的 AO 端到端 SCF（参考档）：D→ρ→V→势块→H_eff→本征对+占据→能量（Hartree）。

    Args
        bases, atom_basis, positions: 同 :func:`run_minimal_loop`。
        cell: (3, 3) 辅助网格晶胞（行 = 晶格矢，Bohr；必填：ρ/V 的周期网格）。
        cutoff_hartree: 波函数截断（Hartree）；FFT 网格由 ``enumerate_planewaves(cell, cutoff)``
            给出（padded 网格），电荷密度截断取 ``4×cutoff``（与 ``run_scf`` 口径一致）。
        pseudopotential: 单物种局域赝势数据袋（``adm.io.read_upf`` 输出；用 ``mesh``/``local``/
            ``header.z_valence``）。``V_loc(G)`` 经既有 :func:`calc_local_potential_g` 计算，
            含 G=0 有限 α_Z。
        n_electrons: 价电子数（占据数之和目标；含自旋简并）。
        lattice: (3, 3) 周期晶格或 ``None``（孤立分子，AO 对只有 offset=0）；给定须等于 ``cell``。
        n_bands: 本征对数（默认全部基函数数）；占据 kernel 需容量 ``2·n_bands > n_electrons``。
        smearing_sigma, smearing_method: 占据 kernel 参数（Hartree；本征值 Ry→Ha 换算后传入）。
        mix_factor: 密度矩阵线性混合系数（``0 < mix <= 1``）。
        max_iter, tol_drho: 迭代上限与密度残差门（``max|ρ(D_out)−ρ(D_in)|``，Bohr⁻³）。
        table, cache, sphere_cache: 调用方持有的 setup-once 缓存（A1/A1b/A2 生命周期）。
        radial_order, angular_order: 球格点阶数；``None`` 时按 :func:`calc_sphere_orders` 规则
            （``G_max=√(2·4·cutoff_hartree)``、各物种 rcut 取最大）现算。
        quadrature: W1 ``BoxQuadrature`` 句柄（A2 透传；``None`` = 装配内临时建）。
        calc_exc_vxc: 实空间 XC 注入点 ``f(ρ) -> (ε_xc, v_xc)``；``None`` = 既有 LDA-PZ 核。
        rho_core_grid: (npt,) NLCC 芯密度或 ``None``（无芯）。
        method: 求解路由（默认 ``"dense"`` 参考档小体系；可给 ``"lobpcg"``/``"eigsh"``）。
        seed: lobpcg 初始块种子。

    Returns
        dict：``eigenpair``（本征值 Ry）、``density``（:class:`AoDensityMatrix`，收敛本征对构造）、
        ``occupations``、``fermi_energy``、``entropy``、``rho_grid``（构造势用的价密度）、
        ``rho_final_grid``（返回本征对的密度）、``rho_g``、``vh_g``、``vloc_g``、``exc_grid``、
        ``vxc_grid``、``v_total_grid``（Hartree）、``potential_blocks``（A2 势块，Ry）、
        ``matrices``（``{"overlap", "hamiltonian"}`` 折叠 CSR，Ry）、``energy_terms``、
        ``total_energy``、``free_energy``、``ewald_energy``、``grid_shape``、``g_cart``、
        ``g2``、``volume``、``converged``、``n_iterations``、``drho``、``charge``。
        所有长数组都是调用方持有的普通 numpy 数组（可显式读写；ADR-0056 数据面）。

    Raises
        ValueError: 参数/形状/单位非法，或球阶超出支持档表。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"positions must be finite (natom, 3), got shape {coords.shape}")
    mapping = np.asarray(atom_basis, dtype=np.int64)
    if mapping.shape != (coords.shape[0],):
        raise ValueError(
            f"atom_basis shape {mapping.shape} != ({coords.shape[0]},) for {coords.shape[0]} atoms"
        )
    cell_matrix = np.asarray(cell, dtype=np.float64)
    if cell_matrix.shape != (3, 3) or not np.all(np.isfinite(cell_matrix)):
        raise ValueError(f"cell must be finite (3, 3), got shape {cell_matrix.shape}")
    resolved_lattice = None if lattice is None else np.asarray(lattice, dtype=np.float64)
    if resolved_lattice is not None:
        if resolved_lattice.shape != (3, 3) or not np.allclose(
            resolved_lattice, cell_matrix, rtol=0.0, atol=1e-12
        ):
            raise ValueError("cell must match lattice for periodic systems")
    cutoff = float(cutoff_hartree)
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError(f"cutoff_hartree must be finite positive, got {cutoff_hartree!r}")
    electrons = float(n_electrons)
    if not np.isfinite(electrons) or electrons <= 0.0:
        raise ValueError(f"n_electrons must be finite positive, got {n_electrons!r}")
    if not np.isfinite(float(smearing_sigma)) or float(smearing_sigma) <= 0.0:
        raise ValueError(f"smearing_sigma must be positive, got {smearing_sigma!r}")
    mixing = float(mix_factor)
    if not 0.0 < mixing <= 1.0:
        raise ValueError(f"mix_factor must be in (0, 1], got {mix_factor!r}")
    iterations_limit = int(max_iter)
    if iterations_limit < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    tolerance = float(tol_drho)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(f"tol_drho must be finite positive, got {tol_drho!r}")

    pws = enumerate_planewaves(cell_matrix, cutoff)
    grid_shape = tuple(int(count) for count in pws["grid_shape"])
    npt = int(pws["npt"])
    g_cart = pws["g_cart"]
    g2 = pws["g2"]
    volume = float(pws["volume"])
    z_valence = float(pseudopotential["header"]["z_valence"])
    vloc_g = calc_local_potential_g(g_cart, coords, pseudopotential, volume)
    ewald_energy = calc_ewald_energy(
        cell_matrix,
        coords,
        np.full(coords.shape[0], z_valence, dtype=np.float64),
        4.0 * cutoff,
    )
    core = (
        np.zeros(npt, dtype=np.float64)
        if rho_core_grid is None
        else np.asarray(rho_core_grid, dtype=np.float64)
    )
    if core.shape != (npt,):
        raise ValueError(f"rho_core_grid shape {core.shape} != grid points {npt}")

    resolved_table = build_two_center_table(bases) if table is None else table
    resolved_cache = AoSetupCache() if cache is None else cache
    resolved_spheres = SphericalGridCache() if sphere_cache is None else sphere_cache
    angular_limit = max(int(bases[int(index)].meta["lmax"]) for index in set(mapping.tolist()))
    gaunt = resolved_cache.gaunt.get(angular_limit)
    cutoffs = np.asarray(
        [float(bases[int(index)].meta["rcut"]) for index in mapping.tolist()], dtype=np.float64
    )
    pairs = resolved_cache.neighbors.get(coords, resolved_lattice, cutoffs)
    table_blocks = assemble_pair_blocks(
        bases, mapping, gaunt, resolved_table, coords, resolved_lattice, pairs
    )
    resolved_radial, resolved_angular = _resolve_sphere_orders(
        angular_limit, cutoffs, cutoff, radial_order, angular_order
    )
    resolved_exc = calc_exc_vxc_lda_pz if calc_exc_vxc is None else calc_exc_vxc
    if not callable(resolved_exc):
        raise ValueError("calc_exc_vxc must be callable")
    orbital_values = calc_orbital_grid_values(
        bases, mapping, coords, resolved_lattice, pairs, grid_shape, cell_matrix
    )

    initial = fold_to_k(
        {"overlap": table_blocks["overlap"], "hamiltonian": table_blocks["kinetic"]},
        resolved_lattice,
        None,
        bases,
        mapping,
    )
    size = initial["overlap"].shape[0]
    resolved_bands = size if n_bands is None else int(n_bands)
    if not 1 <= resolved_bands <= size:
        raise ValueError(f"n_bands must be in [1, {size}], got {resolved_bands!r}")
    eigenpair = solve_generalized(
        initial["hamiltonian"], initial["overlap"], resolved_bands, method=method, seed=seed
    )
    occupations, fermi_energy, entropy = _calc_band_occupations(
        eigenpair.eigenvalues, electrons, smearing_sigma, smearing_method
    )
    density = build_density_matrix(eigenpair, occupations)

    rho_out = None
    drho = np.inf
    n_iterations = 0
    for n_iterations in range(1, iterations_limit + 1):
        rho = calc_rho_grid(
            bases,
            mapping,
            coords,
            resolved_lattice,
            pairs,
            density.matrix,
            grid_shape,
            cell_matrix,
            orbital_values=orbital_values,
        )
        rho_g, vh_g = calc_hartree_potential_grid(rho, g2, grid_shape)
        rho_total = rho + core
        exc_grid, vxc_grid = resolved_exc(rho_total)
        v_total = calc_total_potential_grid(vh_g, vloc_g, vxc_grid, grid_shape)
        field_ry = np.ascontiguousarray(calc_rydberg_field(v_total).reshape(grid_shape))
        potential_blocks = assemble_potential_blocks(
            bases,
            mapping,
            coords,
            resolved_lattice,
            pairs,
            field_ry,
            cell_matrix,
            resolved_spheres,
            resolved_radial,
            resolved_angular,
            quadrature,
        )
        blocks = {
            "overlap": table_blocks["overlap"],
            "hamiltonian": add_pair_blocks(table_blocks["kinetic"], potential_blocks),
        }
        matrices = fold_to_k(blocks, resolved_lattice, None, bases, mapping)
        eigenpair = solve_generalized(
            matrices["hamiltonian"], matrices["overlap"], resolved_bands, method=method, seed=seed
        )
        occupations, fermi_energy, entropy = _calc_band_occupations(
            eigenpair.eigenvalues, electrons, smearing_sigma, smearing_method
        )
        density_out = build_density_matrix(eigenpair, occupations)
        rho_out = calc_rho_grid(
            bases,
            mapping,
            coords,
            resolved_lattice,
            pairs,
            density_out.matrix,
            grid_shape,
            cell_matrix,
            orbital_values=orbital_values,
        )
        drho = float(np.max(np.abs(rho_out - rho)))
        if drho <= tolerance:
            break
        density = AoDensityMatrix(
            (1.0 - mixing) * density.matrix + mixing * density_out.matrix,
            occupations,
            float(np.sum(occupations)),
        )

    # 收敛后再评估一轮（D := D_out，无混合），返回与本征对一致的密度矩阵与能量分项。
    rho = rho_out
    rho_g, vh_g = calc_hartree_potential_grid(rho, g2, grid_shape)
    rho_total = rho + core
    exc_grid, vxc_grid = resolved_exc(rho_total)
    v_total = calc_total_potential_grid(vh_g, vloc_g, vxc_grid, grid_shape)
    field_ry = np.ascontiguousarray(calc_rydberg_field(v_total).reshape(grid_shape))
    potential_blocks = assemble_potential_blocks(
        bases,
        mapping,
        coords,
        resolved_lattice,
        pairs,
        field_ry,
        cell_matrix,
        resolved_spheres,
        resolved_radial,
        resolved_angular,
        quadrature,
    )
    blocks = {
        "overlap": table_blocks["overlap"],
        "hamiltonian": add_pair_blocks(table_blocks["kinetic"], potential_blocks),
    }
    matrices = fold_to_k(blocks, resolved_lattice, None, bases, mapping)
    eigenpair = solve_generalized(
        matrices["hamiltonian"], matrices["overlap"], resolved_bands, method=method, seed=seed
    )
    occupations, fermi_energy, entropy = _calc_band_occupations(
        eigenpair.eigenvalues, electrons, smearing_sigma, smearing_method
    )
    density_final = build_density_matrix(eigenpair, occupations)
    rho_final = calc_rho_grid(
        bases,
        mapping,
        coords,
        resolved_lattice,
        pairs,
        density_final.matrix,
        grid_shape,
        cell_matrix,
        orbital_values=orbital_values,
    )
    drho_final = float(np.max(np.abs(rho_final - rho)))
    kinetic_ry = calc_dense(
        fold_to_k({"kinetic": table_blocks["kinetic"]}, resolved_lattice, None, bases, mapping)[
            "kinetic"
        ]
    )
    kinetic_energy = calc_kinetic_energy(density_final, kinetic_ry)
    band_energy = float(np.sum(occupations * 0.5 * eigenpair.eigenvalues))
    energy_terms, total_energy, free_energy = assemble_energy_terms(
        rho_g,
        vh_g,
        vloc_g,
        rho,
        rho_total,
        exc_grid,
        vxc_grid,
        volume,
        kinetic_energy,
        band_energy,
        ewald_energy,
        entropy=entropy,
        smearing_sigma=smearing_sigma,
    )
    converged = bool(drho <= tolerance and drho_final <= tolerance)
    return {
        "eigenpair": eigenpair,
        "density": density_final,
        "occupations": occupations,
        "fermi_energy": fermi_energy,
        "entropy": entropy,
        "rho_grid": rho,
        "rho_final_grid": rho_final,
        "rho_g": rho_g,
        "vh_g": vh_g,
        "vloc_g": vloc_g,
        "exc_grid": exc_grid,
        "vxc_grid": vxc_grid,
        "v_total_grid": v_total,
        "potential_blocks": potential_blocks,
        "matrices": matrices,
        "energy_terms": energy_terms,
        "total_energy": total_energy,
        "free_energy": free_energy,
        "ewald_energy": ewald_energy,
        "grid_shape": grid_shape,
        "g_cart": g_cart,
        "g2": g2,
        "volume": volume,
        "converged": converged,
        "n_iterations": int(n_iterations),
        "drho": drho_final,
        "charge": float(volume / float(npt) * np.sum(rho_final)),
    }


def _calc_band_occupations(
    eigenvalues: np.ndarray, n_electrons: float, smearing_sigma: float, smearing_method: str
) -> tuple[np.ndarray, float, float]:
    """本征值（Ry）→ Ha 后调既有占据 kernel；返回 ``(occupations, fermi_energy, entropy)``。"""
    hartree = 0.5 * np.asarray(eigenvalues, dtype=np.float64)
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
        hartree, float(n_electrons), float(smearing_sigma), smearing_method
    )
    return np.asarray(occupation, dtype=np.float64).reshape(-1), float(fermi_energy), float(entropy)


def _resolve_sphere_orders(
    max_angular_momentum: int,
    cutoffs: np.ndarray,
    cutoff_hartree: float,
    radial_order: int | None,
    angular_order: int | None,
) -> tuple[int, int]:
    """球阶解析：显式给出则用之；否则按 A2 规则（``G_max=√(2·4·cutoff)``）逐 rcut 取最大。"""
    if radial_order is not None and angular_order is not None:
        return int(radial_order), int(angular_order)
    bandwidth = float(np.sqrt(2.0 * 4.0 * float(cutoff_hartree)))
    candidates = [
        calc_sphere_orders(int(max_angular_momentum), bandwidth, float(radius))
        for radius in np.unique(cutoffs)
    ]
    default_radial = max(order[0] for order in candidates)
    default_angular = max(order[1] for order in candidates)
    return (
        default_radial if radial_order is None else int(radial_order),
        default_angular if angular_order is None else int(angular_order),
    )
