"""矩阵自由 ``hpsi``（numpy/CPU 后端，ADR-0023 决策 1/3/5；任务卡 wave-4/01）。

本模块是 :mod:`adm.scf.hamiltonian_gpu` 的 **numpy 同契约对应物**（契约以 cupy 版为权威，
两者对同输入在浮点舍入内逐项一致，见 ``tests/python/test_hpsi.py``）：不组装 ``ng × ng``
稠密哈密顿量，直接把 ``H`` 作用在波函数系数上（``O(ng)`` 存储、逐 G/逐带并行），供 CPU
生产路径（``run`` 矩阵自由本征求解器，wave-4/04）消费。稠密路径（``run`` 的
``_calc_potential_matrix`` / ``_calc_hamiltonian`` + ``eigh``）**只作小 ng 测试 golden**，
PW 生产永不物化 ``ng × ng``（ADR-0023 决策 1）。

稠密契约（验证基准，权威）：``H = diag(kinetic) + V(G_i − G_j) + H_KB``，三项分别作用再相加：

1. **动能**（:func:`hpsi_kinetic`）：G 表象里 ``−∇²/2`` 对角，逐 G 乘 ``kinetic = |G+k|²/2``
   （**Hartree**，RULES §5；不吸收隔壁 Ry 无 1/2 的约定——ADR-0023 决策 5）——无 FFT。
   用 ``|G+k|²`` 而非 ``|G|²`` 是 k 点的全部影响：``basis["kinetic"]`` 由
   :func:`adm.scf.planewave.enumerate_planewaves_at_k` 按 ``k`` 选中并给出。
2. **局域势**（:func:`hpsi_potential`）：``Σ_j V(G_i − G_j)·ψ_j = FFT⁻¹[FFT[ψ]·FFT[V]](G_i)``。
   scatter 球内系数到全网格（**球外必须显式清零**：变分基只有球内分量，残留会被 FFT 当成
   真实分量带回）→ 乘 ``V(r)`` → FFT 回 G → gather 球内。**u_k gauge：k 相位消去**——``V`` 是
   周期函数，``⟨G_i+k|V|G_j+k⟩ = V(G_i−G_j)`` 只依赖差矢，故作用在周期部分上即可（与
   ``density.calc_rho_from_wfc`` 的 scatter/FFT 约定一致）。抗混叠靠 padded 网格
   （``enumerate_planewaves`` 的 ``grid_shape = 4·hmax+1``：``G_i−G_j`` 可达 ``2G_max`` 而网格
   能表示到约 ``2G_max``，故与稠密矩阵元无折叠差异）。
   势的三势分离入口是 :func:`hpsi_vloc_vh_vxc`（vloc/vh/vxc 三独立 buffer，内部 sum 后单次
   G→R→G；ML 注入粒度，ADR-0023 决策 5，不预合并 vtot）。
3. **KB 非局域**（:func:`hpsi_kb`）：矩阵自由 GEMV 三明治

       H_KB = (1/volume)·P·C·P†,     H_KB ψ = (1/volume)·P·(C·(P†ψ))

   ``P†ψ``（becp）与 ``P·x`` 各是一次 GEMV：存储 ``O(ng·rank + rank²)``，**永不出现 ng×ng**。
   ``P``/``C`` 来自 :func:`calc_kb_factorization`（本模块直接复用 cupy 版那份 host numpy 实现，
   不复制公式——两份一旦分叉，矩阵自由 KB 与稠密 KB 就会悄悄不一致）。``1/volume`` 在
   :func:`hpsi_kb` 里乘**一次**，与 ``kb.calc_kb_operator`` 同口径。

单位 Hartree / Bohr（RULES §5）；系数是球内平面波系数（``Σ_G|c_G|² = 1`` 的归一由调用方负责，
本模块只做线性作用）。批量布局 ``(nbands, ng)``（末维 = 球内平面波，G 内层），也接受一维
``(ng,)`` 单带。内存：随 ``nbands`` 增长的大缓冲只有势项的全网格缓冲 ``(nbands, npt)``
（scatter 网格 + FFT 往返临时，``npt`` ~ 网格点数）；三项结果累加进同一输出缓冲（``hpsi`` 里
``+=``），无临时大矩阵，KB 只存 ``O(ng·rank + rank²)``。**不做**迭代对角化（Rayleigh-Ritz /
block Davidson 是 wave-4/02-03）、``run`` 集成（wave-4/04）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

# P/C 分解是 host numpy 代码（cupy 版也在 host 侧算），与 FFT 后端无关：只应有一份实现。
from .hamiltonian_gpu import calc_kb_factorization
from .planewave import fft_g_to_grid, fft_grid_to_g

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "calc_kb_factorization",
    "hpsi",
    "hpsi_kb",
    "hpsi_kb_blocks",
    "hpsi_kinetic",
    "hpsi_potential",
    "hpsi_potential_from_grid",
    "hpsi_potential_grid",
    "hpsi_vloc_vh_vxc",
]


def _as_batch(coefficients):
    """把系数规整成 ``(nbands, ng)`` 二维批，返回 ``(batch, single)``。

    一维输入按单带处理（``single=True``，返回时再 squeeze 回去），这样单带与批量的路径是
    **同一段代码**（不会出现"单带走了另一条分支"的隐性分歧）。
    """
    batch = np.asarray(coefficients)
    if batch.ndim == 1:
        return batch[np.newaxis, :], True
    if batch.ndim != 2:
        raise ValueError(f"coefficients must be (nbands, ng) or (ng,), got {batch.shape}")
    return batch, False


def hpsi_kinetic(coefficients, kinetic):
    """动能项 ``|G+k|²/2 · ψ``（G 表象对角，逐 G 相乘，无 FFT）。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数。
        kinetic: (ng,) ``basis["kinetic"]``（Hartree，含 k 偏移）。

    Returns
        与 ``coefficients`` 同形。
    """
    batch, single = _as_batch(coefficients)
    weights = np.asarray(kinetic, dtype=np.float64)
    if weights.shape != (batch.shape[1],):
        raise ValueError(f"kinetic shape {weights.shape} != ng {batch.shape[1]}")
    result = batch * weights[np.newaxis, :]
    return result[0] if single else result


def hpsi_potential_grid(potential_g, grid_shape):
    """全网格 ``V(G)`` → 实空间 ``V(r) = FFT⁻¹[V(G)]``（:func:`hpsi_potential_from_grid` 的预计算步）。

    逐位等于 :func:`hpsi_potential` 内部那一步 ``fft_g_to_grid(values, shape)``；供同一 act 内
    多个能带复用同一张 ``V(r)``（带不变量外提，不改 FFT/归一约定）。

    Args
        potential_g: (npt,) 全网格 ``V(G)``（Hartree）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。

    Returns
        (npt,) complex128 实空间 ``V(r)``（展平 C-order；与 ``fft_g_to_grid`` 同形）。
    """
    shape = tuple(int(count) for count in grid_shape)
    values = np.asarray(potential_g)
    if values.shape != (int(np.prod(shape)),):
        raise ValueError(f"potential_g shape {values.shape} != grid points {int(np.prod(shape))}")
    return np.asarray(fft_g_to_grid(values, shape))


def hpsi_potential_from_grid(
    coefficients: NDArray[np.complex128],
    potential_grid: NDArray[np.complex128],
    sphere_index: NDArray[np.int32],
    grid_shape: tuple[int, int, int],
    *,
    psi_grid: NDArray[np.complex128] | None = None,
) -> NDArray[np.complex128]:
    """局域势项（已预计算实空间 ``V(r) = potential_grid``）经乘 → FFT 回 G → gather 球内。

    与 :func:`hpsi_potential` 同一核，只把「``V(G)`` → ``V(r)`` 的 FFT」换成调用方预计算值；
    逐位相同（同一 scatter / 乘法 / FFT 序）。``psi_grid`` 可再省去 scatter + 前向 FFT：供同
    act 内已由盒侧建好的 ``refine=1`` ψ 实空间场共享（唯一乘积/FFT 核不变）；未传保持原入口。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数（球外分量不参与，由 scatter 置 0）。
        potential_grid: (npt,) 展平 C-order 实空间 ``V(r)``（由 :func:`hpsi_potential_grid` 得）。
        sphere_index: (ng,) 球内分量在展平网格中的下标（``basis["sphere_index"]``）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。
        psi_grid: 可选 (nbands, npt)（单带可为 (npt,)）complex128 ψ 实空间场
            ``Σ_G ψ_G e^{iG·r}``；给定时跳过 scatter + 前向 FFT。

    Returns
        与 ``coefficients`` 同形。
    """
    batch, single = _as_batch(coefficients)
    shape = tuple(int(count) for count in grid_shape)
    npt = int(np.prod(shape))
    indices = np.asarray(sphere_index)
    if indices.shape != (batch.shape[1],):
        raise ValueError(f"sphere_index shape {indices.shape} != ng {batch.shape[1]}")
    values = np.asarray(potential_grid)
    if values.shape != (npt,):
        raise ValueError(f"potential_grid shape {values.shape} != grid points {npt}")
    precomputed: NDArray[np.complex128] | None = None
    if psi_grid is not None:
        precomputed = np.asarray(psi_grid)
        if single and precomputed.ndim == 1:
            precomputed = precomputed[np.newaxis, :]
        if precomputed.shape != (batch.shape[0], npt):
            raise ValueError(
                f"psi_grid shape {precomputed.shape} != (nbands, grid points) "
                f"{(batch.shape[0], npt)}"
            )
        if precomputed.dtype != np.complex128:
            raise TypeError(f"psi_grid dtype {precomputed.dtype} must be complex128")
    result = _hpsi_potential_product(batch, values, indices, shape, psi_grid=precomputed)
    return result[0] if single else result


def _hpsi_potential_product(
    batch: NDArray[np.complex128],
    potential_grid: NDArray[np.complex128],
    indices: NDArray[np.int32],
    shape: tuple[int, int, int],
    *,
    psi_grid: NDArray[np.complex128] | None = None,
) -> NDArray[np.complex128]:
    """``scatter → FFT → 乘 V(r) → FFT → gather`` 的内核（两入口共用，单一实现）。"""
    npt = int(np.prod(shape))
    if psi_grid is None:
        # scatter：球外分量为 0（变分基只有球内分量，球外必须显式清零，否则 FFT 会把垃圾带回来）
        full_grid = np.zeros((batch.shape[0], npt), dtype=np.complex128)
        full_grid[:, indices] = batch
        periodic = fft_g_to_grid(full_grid, shape)
    else:
        periodic = psi_grid
    product_g = fft_grid_to_g(periodic * potential_grid, shape)
    return product_g[:, indices]


def hpsi_potential(coefficients, potential_g, sphere_index, grid_shape):
    """局域势项（已合并的 ``vloc + vh + vxc``）经 FFT 实空间乘：``V(G_i−G_j)ψ_j``。

    scatter 球内系数到全网格 → ``u(r) = Σ_G ψ_G e^{iG·r}`` → 乘 ``V(r) = FFT⁻¹[potential_g]``
    → FFT 回 G → gather 球内。等价于稠密 ``V(G_i−G_j)@ψ``（**循环**卷积口径与
    ``driver._calc_potential_matrix`` 的 ``mod grid_shape`` 相同；padded 网格保证
    ``|G_i−G_j| ≤ 2G_max`` 不折叠）。k 相位在 V 的作用中消去（V 周期，见模块文档）。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数（球外分量不参与，由 scatter 置 0）。
        potential_g: (npt,) 全网格 ``V(G)``（Hartree；``vloc + vh + vxc`` 之和）。三势分离的
            调用方用 :func:`hpsi_vloc_vh_vxc`。
        sphere_index: (ng,) 球内分量在展平网格中的下标（``basis["sphere_index"]``）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。

    Returns
        与 ``coefficients`` 同形。
    """
    batch, single = _as_batch(coefficients)
    shape = tuple(int(count) for count in grid_shape)
    npt = int(np.prod(shape))
    indices = np.asarray(sphere_index)
    if indices.shape != (batch.shape[1],):
        raise ValueError(f"sphere_index shape {indices.shape} != ng {batch.shape[1]}")
    values = np.asarray(potential_g)
    if values.shape != (npt,):
        raise ValueError(f"potential_g shape {values.shape} != grid points {npt}")
    potential_grid = fft_g_to_grid(values, shape)
    result = _hpsi_potential_product(batch, potential_grid, indices, shape)
    return result[0] if single else result


def hpsi_vloc_vh_vxc(coefficients, vloc_g, vh_g, vxc_g, sphere_index, grid_shape):
    """:func:`hpsi_potential` 的三势分离入口：``vloc``/``vh``/``vxc`` 各给一份 buffer。

    ADR-0023 决策 5 的 ML 注入粒度（预测 XC 修正 = 编辑 vxc buffer；**不预合并 vtot**，
    ``sum_potentials`` 已取消）。三份势在内部先 sum，再 scatter→G→R→乘→R→G→gather **一次**
    （ADR-0023 决策 5「内部先 sum 到 scratch 再单次往返」）：FFT 是线性的，在 G 空间求和与在
    实空间求和给出同一张 ``V(r)``，但少两次正变换，故这里在 G 空间相加。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数。
        vloc_g / vh_g / vxc_g: (npt,) 三份势的 ``V(G)``（Hartree，各为完整展平网格）。
        sphere_index / grid_shape: 同 :func:`hpsi_potential`。

    Returns
        与 ``coefficients`` 同形。
    """
    total = np.add(np.add(np.asarray(vloc_g), np.asarray(vh_g)), np.asarray(vxc_g))
    return hpsi_potential(coefficients, total, sphere_index, grid_shape)


def hpsi_kb(coefficients, kb_projectors, kb_coupling, volume):
    """KB 非局域项（矩阵自由 GEMV）：``(1/volume)·P·(C·(P†ψ))``。

    ``P†ψ`` 与 ``P·x`` 各是一次 GEMV（``(nbands, ng)@(ng, rank)`` / ``(nbands, rank)@(rank, ng)``），
    存储 ``O(ng·rank + rank²)``，**不构造 ng×ng**。与稠密 ``kb_matrix@ψ`` 同物理（逐原子相位
    已在 ``P`` 里，``1/volume`` 与 ``calc_kb_operator`` 相同）。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数。
        kb_projectors: (ng, rank) ``calc_kb_factorization`` 的 ``projectors``。
        kb_coupling: (rank, rank) ``calc_kb_factorization`` 的 ``coupling``。
        volume: 晶胞体积（Bohr³，``1/Ω`` 只在此乘一次）。

    Returns
        与 ``coefficients`` 同形。
    """
    batch, single = _as_batch(coefficients)
    projectors = np.asarray(kb_projectors)
    coupling = np.asarray(kb_coupling)
    if projectors.ndim != 2 or projectors.shape[0] != batch.shape[1]:
        raise ValueError(
            f"kb_projectors shape {projectors.shape} does not match ng {batch.shape[1]}"
        )
    rank = projectors.shape[1]
    if coupling.shape != (rank, rank):
        raise ValueError(f"kb_coupling shape {coupling.shape} != ({rank}, {rank})")
    overlaps = batch @ projectors.conj()  # becp = P†ψ：(nbands, rank)
    projected = overlaps @ coupling.T  # C·becp
    result = (projected @ projectors.T) / float(volume)  # P·x / volume
    return result[0] if single else result


def hpsi_kb_blocks(
    coefficients: np.ndarray,
    kb_projectors: np.ndarray,
    kb_coupling_blocks: Sequence[np.ndarray],
    kb_coupling_offsets: Sequence[int],
    volume: float,
    becp_input: np.ndarray | None = None,
) -> np.ndarray:
    """KB 非局域项（矩阵自由 GEMV，**逐物种 Dij 分块施加**）：``(1/volume)·P·(C·(P†ψ))``。

    25f-4（ADR-0055 D2）块契约的 numpy 落点（与 :func:`adm.scf.hamiltonian_gpu.hpsi_kb` 同契约、
    同算法）：耦合不物化为 rank² 全矩阵，只消费逐物种块 ``D_κ`` + 块列偏移前缀和（跨物种块外
    恒 0 不物化）。分块施加按块做 ``D_κ·becp_κ`` 再按完整 target 序一次 ``P·x/Ω``——单块时与
    :func:`hpsi_kb`（全矩阵）逐位相同；多块时块内累加序相同、跨块相加序不同（数学等价，差在
    末 ulp）。存储 ``O(ng·rank + Σ rank_κ²)``，**不构造 ng×ng**。

    ``becp_input`` 是**注入缝**（wave-18/A3，ADR-0058 D1 Layer 4a；ADR-0060 D9 去布尔路由）：
    becp 显式入参的先例是应力链 :func:`calc_stress_nonlocal`（``hpsi_kb`` 已算过并归一过的 becp
    作为输入，避免重复计算）；盒局域路径（B5-impl 重建）用它把实空间盒投影 ``⟨β_i|ψ⟩``
    塞进既有收缩，``C·becp`` 与 ``P·x/Ω`` 两步一字不改。
    行为由数据存在性单维导出（无布尔旗标）：``None`` = 内部计算 ``P†ψ``（默认路径逐位不变）；
    给出数组 = 注入。非法组合（形状非 ``(nbands, rank)``，单带一维入参除外）显式抛
    ``ValueError``（见 :func:`_as_becp_input`），分支闭合不留未定义支。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数。
        kb_projectors: (ng, rank) ``calc_kb_factorization`` 的 ``projectors``。
        kb_coupling_blocks: 逐物种耦合块序列（每块 ``(rank_κ, rank_κ)`` 或扁平 ``(rank_κ²,)``）。
        kb_coupling_offsets: 块列偏移前缀和（长 nblocks+1，首 0、末 rank、首尾相接）。
        volume: 晶胞体积（Bohr³，``1/Ω`` 只在此乘一次）。
        becp_input: (nbands, rank)（单带入参时也收 (rank,)）已算好的 becp，列序须与
            ``kb_projectors`` 的列序一致（= ``AtomicRadialFlattenedMapping`` 的 KB 规范序）。
            **给定时跳过** ``P†ψ`` 的 GEMV，直接消费注入值；``None``（默认）走原流程逐位不变。

    Returns
        与 ``coefficients`` 同形。
    """
    batch, single = _as_batch(coefficients)
    projectors = np.asarray(kb_projectors)
    if projectors.ndim != 2 or projectors.shape[0] != batch.shape[1]:
        raise ValueError(
            f"kb_projectors shape {projectors.shape} does not match ng {batch.shape[1]}"
        )
    rank = int(projectors.shape[1])
    blocks = [np.asarray(block) for block in kb_coupling_blocks]
    offsets = [int(value) for value in kb_coupling_offsets]
    if len(offsets) != len(blocks) + 1 or not offsets or offsets[0] != 0:
        raise ValueError(
            f"kb_coupling_offsets 须为长 nblocks+1 且自 0 起的偏移表（收到 {offsets}）"
        )
    for index, block in enumerate(blocks):
        width = offsets[index + 1] - offsets[index]
        if width >= 0 and block.shape == (width * width,):
            blocks[index] = block.reshape(width, width)
        if width < 0 or blocks[index].shape != (width, width):
            raise ValueError(
                f"kb_coupling_blocks[{index}] shape {block.shape} != ({width}, {width})"
            )
    if offsets[-1] != rank:
        raise ValueError(f"kb_coupling_offsets 末项 {offsets[-1]} != rank {rank}")
    if becp_input is None:
        overlaps = batch @ projectors.conj()  # becp = P†ψ：(nbands, rank)
    else:
        overlaps = _as_becp_input(becp_input, batch.shape[0], rank)
    projected = apply_kb_d_blocks(overlaps, blocks, offsets)
    result = (projected @ projectors.T) / float(volume)  # P·x / volume
    return result[0] if single else result


def apply_kb_d_blocks(
    overlaps: NDArray[np.complex128],
    kb_coupling_blocks: Sequence[NDArray[np.float64]],
    kb_coupling_offsets: Sequence[int],
) -> NDArray[np.complex128]:
    """逐物种耦合块施加 ``C·becp``（``(nband, rank)``；与 :func:`hpsi_kb_blocks` 同一逐块写入序）。"""
    projected = np.empty_like(overlaps)
    for block, begin, stop in zip(
        kb_coupling_blocks, kb_coupling_offsets[:-1], kb_coupling_offsets[1:]
    ):
        projected[:, begin:stop] = overlaps[:, begin:stop] @ block.T
    return projected


def _as_becp_input(becp_input: np.ndarray, nbands: int, rank: int) -> np.ndarray:
    """注入的 becp 规整成 ``(nbands, rank)``（单带时接受 ``(rank,)``）；形状不符抛 ``ValueError``。"""
    values = np.asarray(becp_input)
    if values.ndim == 1 and nbands == 1:
        values = values[np.newaxis, :]
    if values.shape != (nbands, rank):
        raise ValueError(
            f"becp_input shape {values.shape} != ({nbands}, {rank})（须为已算好的 becp，列序同 kb_projectors）"
        )
    return values


def hpsi(coefficients, basis, potential_g, kb_projectors, kb_coupling, grid_shape, volume):
    """哈密顿量作用 ``Hψ``（矩阵自由，三项之和）。

    ``H = diag(kinetic) + V(G_i−G_j) + H_KB``，三项分别由 :func:`hpsi_kinetic` /
    :func:`hpsi_potential` / :func:`hpsi_kb` 给出，结果**累加进同一输出缓冲**（零临时大矩阵）。
    等价于稠密 ``driver._calc_hamiltonian(...) @ ψ``，差别只在浮点舍入与求和结合律。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数。
        basis: ``enumerate_planewaves_at_k(...)`` 的输出，用到 ``kinetic``（ng）与
            ``sphere_index``（ng）；其他键忽略。
        potential_g: (npt,) 全网格 ``V(G)``（Hartree；``vloc + vh + vxc``）。三势分离的调用方
            用 :func:`hpsi_vloc_vh_vxc` 与 :func:`hpsi_kinetic` / :func:`hpsi_kb` 自行组合。
        kb_projectors / kb_coupling: :func:`calc_kb_factorization` 的两个输出。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。
        volume: 晶胞体积（Bohr³，KB 的 ``1/Ω``）。

    Returns
        与 ``coefficients`` 同形（批量 ``(nbands, ng)``）。
    """
    batch = np.asarray(coefficients)
    # 累加进同一输出缓冲（零临时大矩阵）；实型输入先升到 complex128，否则原地 += 复项会报转换错。
    result = np.asarray(hpsi_kinetic(batch, basis["kinetic"]), dtype=np.complex128)
    result += hpsi_potential(batch, potential_g, basis["sphere_index"], grid_shape)
    result += hpsi_kb(batch, kb_projectors, kb_coupling, volume)
    return result
