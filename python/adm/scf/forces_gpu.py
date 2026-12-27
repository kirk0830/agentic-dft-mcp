"""Hellmann-Feynman 解析力的 cupy device 核（25e-2c，ADR-0052 增补 A3.5/A3.6/A3.7）。

本模块是 :mod:`adm.scf.forces`（冻结 numpy 参考）的 **cupy device 对应物**，只补导数类/
收缩类新核（**路线 (b)**：消费 25e-2a/b 的 device 驻留 P + F 组径向槽 + 驻留形状因子/密度）：

- **局域 / NLCC form-factor 力**（G2）：:func:`calc_form_factor_force` —— 逐式同构
  ``forces._calc_form_factor_force``（消费驻留 ``vloc_form_factor``/``core_form_factor`` 与
  驻留 ``density_g``/``vxc_g``）。
- **KB 非局域力**（G1/G6）：:func:`calc_nonlocal_force_at_k` —— 消费驻留 ``kb_p(ik)``
  的物种列块（KB 列序，**不重算 β̂ / SBT / 球谐 / 相位**，机制 G 禁重实现）+ 逐物种耦合块
  ``kb_c_block(κ)`` + ``g_shifted(ik)``/``wfc(ik)``；新核只是 ``(G+k)`` 加权梯度收缩
  ``u_i = i Σ_G (G+k)·conj(P)·ψ``（``forces.py:269-271``）。

``density_g``/``vxc_g`` 的 FFT 不在本模块（复用 :mod:`adm.scf.planewave_gpu` 的 cuFFT，
调用方 ``adm.session._gpu.hotops`` 就地算）；Ewald 力项（``forces.calc_force_ewald``）输入输出
均为几何小表（cell/positions/charges），留冻结 numpy 参考（小表段豁免，ADR-0053 D2）。

**l≤1 消费域（A3.6，不扩）**：通道含 ``l ≥ 2`` 即 ``NotImplementedError``（与冻结参考经
``kb._real_spherical_harmonic`` 的拒绝同语义，禁静默算错值）。

**小表豁免**：原子位置/占据数/(l, ζ) 通道元数据为小表（可 host→device 一次性）；G 规模输入
（``coefficients``/``kb_projectors``/``g_cart``/``form_factor``/``field_g``）传 device 数组时
零搬运（numpy 会被 ``cupy.asarray`` 搬一次，仅便利/测试用）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .stress_gpu import require_angular_domain

if TYPE_CHECKING:
    from typing import Sequence

    import cupy as cp

__all__ = ["calc_form_factor_force", "calc_nonlocal_force_at_k", "calc_nonlocal_force_box"]


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.forces_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def calc_form_factor_force(
    atom_positions: np.ndarray,
    g_cart: cp.ndarray | np.ndarray,
    field_g: cp.ndarray | np.ndarray,
    form_factor: cp.ndarray | np.ndarray,
    volume: float,
) -> np.ndarray:
    """``−Ω Re Σ_G field*(G)·f(G)·(−iG)·e^{−iG·R_a}``（G2 device 核；局域力与 NLCC 力共用）。

    逐式同构 :func:`adm.scf.forces._calc_form_factor_force`：把不依赖原子的部分合成权重
    ``w_G = −Ω·conj(field)·f``，再按 ``Σ_G w_G·(−iG_r)·e^{−iG·R_a}`` 做一次 ``(3, npt)@(npt, natom)``
    的 device matmul（禁物化 ``(npt, natom, 3)`` 中间张量）。

    Args
        atom_positions: (natom, 3) 笛卡尔坐标（Bohr；小表）。
        g_cart: (npt, 3) 倒格矢（device 数组零搬运）。
        field_g: (npt,) complex device，``field(G)``（驻留 ``density_g`` 或 ``vxc_g``）。
        form_factor: (npt,) complex device，单原子形状因子（驻留槽）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (natom, 3) float64（Hartree / Bohr，host 小归约量）。

    Raises
        ValueError: 形状不符。
    """
    cupy = _import_cupy()
    positions = (
        atom_positions.astype(cupy.float64, copy=False)
        if isinstance(atom_positions, cupy.ndarray)
        else cupy.asarray(np.asarray(atom_positions, dtype=np.float64))
    )
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    vectors = cupy.asarray(g_cart, dtype=cupy.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"g_cart must be (npt, 3), got {vectors.shape}")
    field = cupy.asarray(field_g, dtype=cupy.complex128)
    factor = cupy.asarray(form_factor, dtype=cupy.complex128)
    if field.shape != (int(vectors.shape[0]),) or factor.shape != field.shape:
        raise ValueError(
            f"field_g {field.shape} / form_factor {factor.shape} do not match "
            f"g_cart ({int(vectors.shape[0])},)"
        )
    weight = -float(volume) * cupy.conj(field) * factor  # (npt,)
    scaled = weight[:, None] * (-1j * vectors)  # (npt, 3)
    phases = cupy.exp(-1j * (vectors @ positions.T))  # (npt, natom)
    force = cupy.real(scaled.T @ phases)  # (3, natom)
    return cupy.asnumpy(force.T)


def calc_nonlocal_force_at_k(
    coefficients: cp.ndarray | np.ndarray,
    kb_projectors: cp.ndarray | np.ndarray,
    coupling: cp.ndarray | np.ndarray,
    g_shifted: cp.ndarray | np.ndarray,
    atom_count: int,
    channel_layout: Sequence[tuple[int, int]],
    occupations: cp.ndarray | np.ndarray,
    k_weight: float,
    volume: float,
) -> np.ndarray:
    """KB 非局域力单 k 单物种项（G1/G6 device 核；消费驻留 P）。

    同 :func:`adm.scf.forces.calc_force_nonlocal` 逐式同构（列序 = KB 列序，故 ``P`` 直接用
    驻留 ``kb_p(ik)`` 的物种列块）：

        A_i = Σ_G conj(P_i)·ψ_n,   u_i^r = i Σ_G (G+k)_r·conj(P_i)·ψ_n,
        F_a -= w_k/Ω · Σ_n f_n Re[ Σ_l Σ_{m,ζ,ζ'} C[ζ,ζ'] (conj(u_ζ)·A_ζ' + conj(A_ζ)·u_ζ') ]

    通道块按 ``channel_layout``（l 升序 → m −l..+l → atom 升序 → projector/ζ 升序）reshape
    成 ``(nband, 2l+1, atom, nrdl, 3)`` 后对 ``(m, ζ)`` 求和得逐原子项（原子归属精确来自
    KB 列序，不做隐式 walk）。

    Args
        coefficients: (nband, ng) device complex，该 k 的占据带系数。
        kb_projectors: (ng, rank_κ) device complex，驻留 ``kb_p(ik)`` 的物种列块。
        coupling: (rank_κ, rank_κ) device float，物种耦合块 ``kb_c_block(κ)``。
        g_shifted: (ng, 3) device float，``G+k``。
        atom_count: 该物种原子数 ``natom_κ``。
        channel_layout: ``((l, nrdl), ...)``（l 升序；物种通道布局）。
        occupations: (nband,) 该 k 占据数 ``f_nk``（未乘 k 权重；小表）。
        k_weight / volume: k 权重与该单 k 口径的 1/Ω。

    Returns
        (atom_count, 3) float64（Hartree / Bohr，host 小归约量）。

    Raises
        ValueError: 形状/布局不自洽。
        NotImplementedError: 含 ``l ≥ 2`` 通道（A3.6 消费域）。
    """
    cupy = _import_cupy()
    coeff = cupy.asarray(coefficients, dtype=cupy.complex128)
    projectors = cupy.asarray(kb_projectors, dtype=cupy.complex128)
    matrix = cupy.asarray(coupling, dtype=cupy.float64)
    vectors = cupy.asarray(g_shifted, dtype=cupy.float64)
    atoms = int(atom_count)
    channels = [(int(level), int(count)) for level, count in channel_layout]
    for level, _count in channels:
        require_angular_domain(level)
    rank = atoms * sum((2 * level + 1) * count for level, count in channels)
    if coeff.ndim != 2:
        raise ValueError(f"coefficients must be (nband, ng), got {coeff.shape}")
    ng = int(coeff.shape[1])
    if projectors.shape != (ng, rank):
        raise ValueError(f"kb_projectors shape {projectors.shape} != (ng, rank) = ({ng}, {rank})")
    if matrix.shape != (rank, rank):
        raise ValueError(f"coupling shape {matrix.shape} != rank² ({rank}, {rank})")
    if vectors.shape != (ng, 3):
        raise ValueError(f"g_shifted shape {vectors.shape} != (ng, 3) = ({ng}, 3)")
    weights = cupy.asarray(occupations, dtype=cupy.float64).reshape(-1)
    if int(weights.size) != int(coeff.shape[0]):
        raise ValueError(f"occupations 长度 {int(weights.size)} != 带数 {int(coeff.shape[0])}")
    conjugated = cupy.conj(projectors)  # (ng, rank)
    projection = coeff @ conjugated  # (nband, rank)
    gradient = cupy.stack(
        [1j * ((coeff * vectors[:, axis]) @ conjugated) for axis in range(3)], axis=2
    )  # (nband, rank, 3)
    target = projection @ matrix.T  # y1[n, c] = Σ_{c'} C[c, c']·proj[n, c']
    partner = cupy.stack(
        [gradient[:, :, axis] @ matrix.T for axis in range(3)], axis=2
    )  # y2[n, c, r] = Σ_{c'} C[c, c']·grad[n, c', r]
    terms = (
        cupy.conj(gradient) * target[:, :, None]
        + cupy.conj(projection)[:, :, None] * partner
    )
    quadratic = cupy.zeros((int(coeff.shape[0]), atoms, 3), dtype=cupy.complex128)
    cursor = 0
    for level, count in channels:
        width = (2 * level + 1) * atoms * count
        quadratic += terms[:, cursor : cursor + width, :].reshape(
            int(coeff.shape[0]), 2 * level + 1, atoms, count, 3
        ).sum(axis=(1, 3))
        cursor += width
    weighted = cupy.real((quadratic * weights[:, None, None]).sum(axis=0))  # (atoms, 3)
    force = -(float(k_weight) / float(volume)) * weighted
    return cupy.asnumpy(force)


def _box_species_inputs(
    projection: cp.ndarray, gradient: cp.ndarray, column_offsets: Sequence[int],
    channels_by_species: Sequence[Sequence[tuple[int, int]]],
    atoms_by_species: Sequence[int], species_index: cp.ndarray | np.ndarray,
    occupations: cp.ndarray | np.ndarray,
) -> tuple[object, object, object, list[list], list[int], int, np.ndarray]:
    """校验并规整 box 二次型入参（形状/布局/物种分组；返回 device 数组 + 小元数据）。"""
    cupy = _import_cupy()
    proj = cupy.asarray(projection, dtype=cupy.complex128)
    grad = cupy.asarray(gradient, dtype=cupy.complex128)
    if proj.ndim != 2:
        raise ValueError(f"projection must be (rank, nband), got {proj.shape}")
    rank, nband = int(proj.shape[0]), int(proj.shape[1])
    if tuple(grad.shape) != (rank, nband, 3):
        raise ValueError(
            f"gradient shape {tuple(grad.shape)} != (rank, nband, 3) = ({rank}, {nband}, 3)"
        )
    species = len(channels_by_species)
    if len(column_offsets) != species + 1 or len(atoms_by_species) != species:
        raise ValueError(
            f"column_offsets({len(column_offsets)}) / atoms_by_species({len(atoms_by_species)}) "
            f"与物种数 {species} 不自洽"
        )
    offsets = [int(value) for value in column_offsets]
    if offsets[0] != 0 or any(offsets[i] > offsets[i + 1] for i in range(species)):
        raise ValueError(f"column_offsets 须从 0 起非降，收到 {offsets}")
    if offsets[-1] != rank:
        raise ValueError(f"column_offsets 末项 {offsets[-1]} != projection 行数 {rank}")
    labels = (
        np.asarray(cupy.asnumpy(species_index))
        if isinstance(species_index, cupy.ndarray)
        else np.asarray(species_index)
    ).reshape(-1)
    natom = int(sum(int(count) for count in atoms_by_species))
    if labels.size == 0 and species == 1:
        labels = np.zeros(natom, dtype=np.int64)
    if int(labels.size) != natom:
        raise ValueError(f"species_index 长度 {int(labels.size)} != natom {natom}")
    weights = cupy.asarray(occupations, dtype=cupy.float64).reshape(-1)
    if int(weights.size) != nband:
        raise ValueError(f"occupations 长度 {int(weights.size)} != 带数 {nband}")
    channels = [list(channels) for channels in channels_by_species]
    return proj, grad, weights, channels, offsets, natom, labels


def _box_channel_quadratic(
    cupy, proj, grad, weights, coupling, channels, begin: int, stop: int, atom_count: int
) -> object:
    """物种列块二次型（逐 ``(l, m, atom)`` 子块；返回 ``(natoms_κ, 3)`` device 累加量）。

    镜像 C++ ``accumulate_nonlocal_force`` 的列走查：每段取耦合块 ``nrdl×nrdl`` 对角子块，算
    ``Re[conj(u_s)·(C A)_s + conj(A_s)·(C u)_s]`` 并乘占据求和（两项禁漏，``forces.cpp:315-326``）；
    ``cursor`` 走查终点须等于列块末（布局对账失败即显式报错）。
    """
    nband = int(weights.size)
    per_atom = cupy.zeros((atom_count, 3), dtype=cupy.float64)
    cursor = begin
    for level, nrdl in channels:
        level, nrdl = int(level), int(nrdl)
        segments = (2 * level + 1) * atom_count
        width = segments * nrdl
        block_a = proj[cursor : cursor + width].reshape(segments, nrdl, nband)
        block_u = grad[cursor : cursor + width].reshape(segments, nrdl, nband, 3)
        local = cursor - begin
        sub = coupling[local : local + width, local : local + width].reshape(
            segments, nrdl, segments, nrdl
        )
        step = cupy.arange(segments)
        diagonal = sub[step, :, step, :]  # (segments, nrdl, nrdl) 逐 (l,m,atom) 子块
        target_a = cupy.matmul(diagonal, block_a)  # (segments, nrdl, nband)
        target_u = cupy.matmul(
            diagonal, block_u.reshape(segments, nrdl, nband * 3)
        ).reshape(segments, nrdl, nband, 3)
        terms = (
            cupy.conj(block_u) * target_a[:, :, :, None]
            + cupy.conj(block_a)[:, :, :, None] * target_u
        )
        quadratic = cupy.sum(cupy.real(terms), axis=1)  # (segments, nband, 3)
        weighted = cupy.sum(quadratic * weights[None, :, None], axis=1)  # (segments, 3)
        per_atom += weighted.reshape(2 * level + 1, atom_count, 3).sum(axis=0)
        cursor += width
    if cursor != stop:
        raise ValueError(f"物种通道走查列数 {cursor} != 列块末 {stop}")
    return per_atom


def calc_nonlocal_force_box(
    projection: cp.ndarray | np.ndarray,
    gradient: cp.ndarray | np.ndarray,
    coupling_blocks: Sequence[cp.ndarray | np.ndarray],
    column_offsets: Sequence[int],
    channels_by_species: Sequence[Sequence[tuple[int, int]]],
    atoms_by_species: Sequence[int],
    species_index: cp.ndarray | np.ndarray,
    occupations: cp.ndarray | np.ndarray,
    k_weight: float,
    volume: float,
) -> np.ndarray:
    """盒 KB 非局域力二次型（G8 device 核；镜像 ``forces.cpp:252-334`` ``accumulate_nonlocal_force``）。

    逐式同构 :func:`adm.scf.forces_gpu.calc_nonlocal_force_at_k` 的**二次型段**，但 A/u 来自盒求积
    （``projection`` ``(rank, nband)`` / ``gradient`` ``(rank, nband, 3)``，源行主序 = KB 列序），
    不再由 ``coeff·P†`` 现场算（**非第二套力核**——canonical 的 ``(G+k)`` 倒空间梯度路代数不同）：

        F_a -= (w_k/Ω) Σ_n f_n Re[ Σ_{lm} Σ_{ij} C_ij (conj(u_i)·A_j + conj(A_i)·u_j) ]

    列块按 ``column_offsets``（``mapping.type_column_offsets``）逐物种走查；物种 ``κ`` 的列块按
    ``channels_by_species[κ] = ((l, nrdl), ...)`` 拆成 ``(2l+1, natom_κ, nrdl)`` 通道段，耦合块
    取各 ``(l, m, atom)`` 的 ``nrdl×nrdl`` 对角子块（镜像 ``forces.cpp:287-330`` 的逐通道走查；
    跨 ``m``/跨原子耦合不读）。盒求积 A/u 已是全局量，本核**不再归约**（``forces.cpp:421-423``）。

    Args:
        projection: ``(rank, nband)`` complex device，盒求积 A（源行主序 = KB 列序）。
        gradient: ``(rank, nband, 3)`` complex device，``u = −∫∇(β·Y)ψ``（三分量）。
        coupling_blocks: 逐物种 ``(rank_κ, rank_κ)`` float device（驻留 ``kb_c_block``）。
        column_offsets: 逐物种 KB 列块偏移前缀和（长 ``nspecies+1``，首 0、末 rank）。
        channels_by_species: 逐物种 ``((l, nrdl), ...)`` 通道布局（``species_channel_layout`` 权威）。
        atoms_by_species: 逐物种原子数 ``natom_κ``（聚簇序，与 ``species_index`` 标签数对账）。
        species_index: ``(natom,)`` 逐原子物种号（空长 = 单物种退化）。
        occupations: ``(nband,)`` 占据数 ``f_nk``（未乘 k 权重；小表）。
        k_weight / volume: k 权重与该单 k 口径的 1/Ω。

    Returns:
        ``(natom, 3)`` float64 host 小归约量（Hartree / Bohr）。

    Raises:
        ValueError: 形状/布局/物种分组不自洽。
    """
    cupy = _import_cupy()
    proj, grad, weights, channels, offsets, natom, labels = _box_species_inputs(
        projection, gradient, column_offsets, channels_by_species, atoms_by_species,
        species_index, occupations,
    )
    if len(coupling_blocks) != len(channels):
        raise ValueError(
            f"coupling_blocks 块数 {len(coupling_blocks)} != 物种数 {len(channels)}"
        )
    if not float(volume) > 0.0:
        raise ValueError(f"volume 必须为正（收到 {volume}）")
    force = cupy.zeros((natom, 3), dtype=cupy.float64)
    nband = int(proj.shape[1])
    if int(proj.shape[0]) == 0 or nband == 0:
        return cupy.asnumpy(force)
    weight = float(k_weight) / float(volume)
    for kappa, species_channels in enumerate(channels):
        begin, stop = offsets[kappa], offsets[kappa + 1]
        block_rank = stop - begin
        atoms = np.flatnonzero(labels == kappa)
        if int(atoms.size) != int(atoms_by_species[kappa]):
            raise ValueError(
                f"物种 {kappa} 的 species_index 标签数 {int(atoms.size)} != "
                f"atoms_by_species {int(atoms_by_species[kappa])}"
            )
        if block_rank == 0:
            continue
        expected = sum(
            (2 * int(level) + 1) * int(atoms.size) * int(nrdl)
            for level, nrdl in species_channels
        )
        if expected != block_rank:
            raise ValueError(f"物种 {kappa} 通道布局秩 {expected} != KB 列块宽 {block_rank}")
        coupling = cupy.asarray(coupling_blocks[kappa], dtype=cupy.float64).reshape(-1)
        if int(coupling.size) != block_rank * block_rank:
            raise ValueError(
                f"物种 {kappa} 耦合块长 {int(coupling.size)} != rank_κ² "
                f"({block_rank * block_rank})"
            )
        per_atom = _box_channel_quadratic(
            cupy, proj, grad, weights, coupling.reshape(block_rank, block_rank),
            species_channels, begin, stop, int(atoms.size),
        )
        force[cupy.asarray(atoms.astype(np.int64, copy=False))] -= weight * per_atom
    return cupy.asnumpy(force)
