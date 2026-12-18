"""矩阵自由 ``hpsi``（numpy/CPU 后端，ADR-0023 决策 1/3/5；任务卡 wave-4/01）。

本模块是 :mod:`adm.scf.hamiltonian_gpu` 的 **numpy 同契约对应物**（契约以 cupy 版为权威，
两者对同输入在浮点舍入内逐项一致，见 ``tests/python/test_hpsi.py``）：不组装 ``ng × ng``
稠密哈密顿量，直接把 ``H`` 作用在波函数系数上（``O(ng)`` 存储、逐 G/逐带并行），供 CPU
生产路径（``run_scf`` 矩阵自由本征求解器，wave-4/04）消费。稠密路径（``run_scf`` 的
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
block Davidson 是 wave-4/02-03）、``run_scf`` 集成（wave-4/04）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

# P/C 分解是 host numpy 代码（cupy 版也在 host 侧算），与 FFT 后端无关：只应有一份实现。
from .hamiltonian_gpu import calc_kb_factorization
from .planewave import fft_g_to_grid, fft_grid_to_g

if TYPE_CHECKING:  # 仅类型标注：atom_box 在模块顶层 import 本模块，顶层反向 import 会成环
    from .atom_box import AtomBox, OperatorDescription

__all__ = [
    "calc_kb_factorization",
    "hpsi",
    "hpsi_kb",
    "hpsi_kb_blocks",
    "hpsi_kb_spherical",
    "hpsi_kb_uniform",
    "hpsi_kinetic",
    "hpsi_potential",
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


def hpsi_potential(coefficients, potential_g, sphere_index, grid_shape):
    """局域势项（已合并的 ``vloc + vh + vxc``）经 FFT 实空间乘：``V(G_i−G_j)ψ_j``。

    scatter 球内系数到全网格 → ``u(r) = Σ_G ψ_G e^{iG·r}`` → 乘 ``V(r) = FFT⁻¹[potential_g]``
    → FFT 回 G → gather 球内。等价于稠密 ``V(G_i−G_j)@ψ``（**循环**卷积口径与
    ``run_scf._calc_potential_matrix`` 的 ``mod grid_shape`` 相同；padded 网格保证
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
    # scatter：球外分量为 0（变分基只有球内分量，球外必须显式清零，否则 FFT 会把垃圾带回来）
    full_grid = np.zeros((batch.shape[0], npt), dtype=np.complex128)
    full_grid[:, indices] = batch
    periodic = fft_g_to_grid(full_grid, shape)
    potential_grid = fft_g_to_grid(values, shape)
    product_g = fft_grid_to_g(periodic * potential_grid, shape)
    result = product_g[:, indices]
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
    作为输入，避免重复计算）；小盒路径（:func:`adm.scf.atom_box.hpsi_with_small_box_vkb`）用它
    把实空间小盒投影 ``⟨β_i|ψ⟩`` 塞进既有收缩，``C·becp`` 与 ``P·x/Ω`` 两步一字不改。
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
    projected = np.empty_like(overlaps)
    for block, begin, stop in zip(blocks, offsets[:-1], offsets[1:]):
        projected[:, begin:stop] = overlaps[:, begin:stop] @ block.T
    result = (projected @ projectors.T) / float(volume)  # P·x / volume
    return result[0] if single else result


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


# -------------------------------------------------------------------- 小盒 KB 路线（wave-21/E4）


def _require_gamma_only(session: object, what: str) -> None:
    """小盒路线阶段 A 边界：限 Γ 点（``nk = 1``）；否则显式拒绝并指路 ``reciprocal`` 策略。"""
    nk = int(getattr(session, "nk", 1))
    if nk != 1:
        raise ValueError(
            f"{what} 限 Γ 点（nk=1；阶段 A 小盒边界）：收到 nk={nk}；"
            "k≠0 请改用 kb 的 strategy='reciprocal'（倒空间路径）"
        )


def _box_channels(knots: object) -> list[int]:
    """pwproj 通道表里出现过的 l > 0 通道（升序；l=0 留倒空间投影子，同 ``hpsi_with_small_box_vkb``）。"""
    return sorted(
        {
            int(angular)
            for per_type in knots.angular_momenta_per_type
            for angular in per_type
            if int(angular) > 0
        }
    )


def _integrate_box_projections(
    values: dict[int, tuple[np.ndarray, ...]],
    psi_boxes: Sequence[np.ndarray],
    points_by_box: Sequence[np.ndarray],
    weights_by_box: Sequence[np.ndarray],
) -> dict[int, np.ndarray]:
    """逐 l 通道小盒投影 ``⟨P|ψ⟩``（W1 盒求积核 ``adm.pw.integrate_boxes``，共轭第一参数）。

    ``values[l][box]`` = ``(n_chan, npts)`` 的实投影子 ``β_{lζ}(r)Y_lm(r̂)``；``psi_boxes[box]``
    = ``(nbands, npts)`` 的复场值。核做 ``Σ conj(f)·g·w``，故 f 取投影子（升到 complex128 与 g
    同标量档，W1 绑定「两表同档」契约）、g 取 ψ；返回 ``{l: (nbands, Σ_box n_chan_box)}``
    （盒升序 → 盒内通道列序，与 :func:`adm.scf.atom_box.calc_beta_values` 一致）。每个
    ``(band, l)`` 一次批量核调用（伪盒 = 每 (盒, 通道) 一项）；``1/Ω`` 不在此处（下游
    :func:`hpsi_kb_blocks` 的 ``P·x/Ω`` 乘一次）。
    """
    import adm  # noqa: PLC0415（_core 可选扩展：延迟到调用期访问）

    quadrature = adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())
    nbands = int(np.shape(psi_boxes[0])[0]) if len(psi_boxes) else 0
    projections: dict[int, np.ndarray] = {}
    for angular, blocks in values.items():
        counts = [int(np.shape(block)[0]) for block in blocks]
        total = int(sum(counts))
        out = np.zeros((nbands, total), dtype=np.complex128)
        if total == 0:
            projections[int(angular)] = out
            continue
        for band in range(nbands):
            f_list: list[np.ndarray] = []
            g_list: list[np.ndarray] = []
            p_list: list[np.ndarray] = []
            w_list: list[np.ndarray] = []
            for block, points, weights, psi in zip(
                blocks, points_by_box, weights_by_box, psi_boxes, strict=True
            ):
                channels = np.asarray(block, dtype=np.float64)
                if channels.ndim == 1:
                    channels = channels[np.newaxis, :]
                row = np.ascontiguousarray(np.asarray(psi[band], dtype=np.complex128))
                for column in range(channels.shape[0]):
                    f_list.append(np.ascontiguousarray(channels[column], dtype=np.complex128))
                    g_list.append(row)
                    p_list.append(points)
                    w_list.append(weights)
            out[band, :] = np.asarray(
                adm.pw.integrate_boxes(quadrature, p_list, w_list, f_list, g_list),
                dtype=np.complex128,
            )
        projections[int(angular)] = out
    return projections


def _box_becp(
    batch: np.ndarray,
    projectors: np.ndarray,
    boxes: Sequence[object],
    species_index: np.ndarray,
    knots: object,
    values: dict[int, tuple[np.ndarray, ...]],
    psi_boxes: Sequence[np.ndarray],
    points_by_box: Sequence[np.ndarray],
    weights_by_box: Sequence[np.ndarray],
) -> np.ndarray:
    """小盒通道投影 → KB 列序 becp（复用 ``_box_becp_in_kb_order`` 的列序换位，禁第二套映射）。"""
    from .atom_box import _box_becp_in_kb_order  # noqa: PLC0415（atom_box 顶层 import 本模块）

    projections = _integrate_box_projections(values, psi_boxes, points_by_box, weights_by_box)
    return _box_becp_in_kb_order(
        batch, np.asarray(projectors), projections, boxes, np.asarray(species_index), knots
    )


def hpsi_kb_uniform(
    coefficients,
    kb_projectors,
    kb_coupling_blocks,
    kb_coupling_offsets,
    volume,
    session,
):
    """KB 非局域项的**小盒均匀格点**策略（``box_uniform``；wave-21/E4，ADR-0062 K2）。

    只替 ``becp = P†ψ``：``l > 0`` 通道由 W1 盒求积核在**驻留盒几何**（E3 ``allocate_boxes`` 槽）
    上积分给出，``l = 0`` 通道仍取倒空间 ``P†ψ``，两路按 mapping 的 KB 列序拼成完整 becp 后经
    :func:`hpsi_kb_blocks` 的 ``becp_input`` 注入缝消费（``C·becp`` 与 ``P·x/Ω`` 一字不改）。

    约定（不允许在此重复/缺失）：

    - 共轭在 W1 核内（第一参数 = 投影子 P，实）；``1/Ω`` 只在下游 :func:`hpsi_kb_blocks` 乘一次。
    - 不施加 Wang mask（β 已由赝势 ``r_cut`` 归零；mask 会改掉 ⟨β|ψ⟩ 本身，见
      :func:`adm.scf.atom_box.hpsi_with_small_box_vkb`）。
    - 格点/权重取驻留 ``box_grid_indices`` / ``box_quadrature_weights``（W3 ``build_box_grids``
      口径：点 = 全局 FFT 格点、权 = ΔV）；投影子 ``β_{lζ}Y_lm`` 由 pwproj 径向表三次样条插值
      （:func:`adm.scf.atom_box.calc_beta_values`，禁第二套样条）；ψ(r) = FFT⁻¹[scatter ψ_G]。
    - 阶段 A 边界：Γ 点 + 正交胞（``session.nk == 1``；正交由 ``_session_grid`` 校验）。
    - 数值口径：与网格一致倒空间参考相对差 ~1e-15（A1 Q6）；与生产倒空间投影子差的是实空间
      取样混叠（真实 Si UPF、Ecut 20 Ry 实测相对 ~2.1e-4，方法性质，禁 over-claim 到 1e-8）。

    Args:
        coefficients: (nbands, ng) 或 (ng,) 球内 G 系数（阶段 A 仅 Γ 点 / 正交胞）。
        kb_projectors: (ng, rank) 倒空间投影子（KB 列序；l=0 列与 ``hpsi_kb_blocks`` 同一数组）。
        kb_coupling_blocks / kb_coupling_offsets: 逐物种 D_κ 块与块列偏移（同 ``hpsi_kb_blocks``）。
        volume: 晶胞体积（Bohr³；``1/Ω`` 只在 ``hpsi_kb_blocks`` 乘一次）。
        session: 会话（需已 ``allocate_boxes`` + ``init_pwproj_tables`` + 驻留 kb 组；threads 轨
            零拷贝消费驻留盒几何，mpi 轨经 ``FETCH_FIELD`` 快照——记账见 ADR-0056 §9）。

    Returns:
        与 ``coefficients`` 同形（批量 ``(nbands, ng)``；一维入参 squeeze 回 ``(ng,)``）的 vkb 贡献。

    Raises:
        RuntimeError: 盒几何槽未就绪 / positions 指纹不符（E3 守卫，指路 ``allocate_boxes``）；
            GPU 轨 declare-unsupported；session 未 ``init_pwproj_tables``。
        ValueError: 非 Γ 点（指路 ``reciprocal``）、非正交胞、投影子列数与 mapping KB 秩不符。
    """
    from adm.session._boxes import require_boxes, resident_boxes  # noqa: PLC0415（避开导入环）
    from adm.session._pwproj import session_mapping, species_meta  # noqa: PLC0415

    from . import atom_box  # noqa: PLC0415（atom_box 顶层 import 本模块）
    from .quadrature import build_box_grids  # noqa: PLC0415

    batch, single = _as_batch(coefficients)
    _require_gamma_only(session, "hpsi_kb_uniform")
    require_boxes(session)
    boxes = resident_boxes(session)
    species_index, _natom, _nspecies = species_meta(session)
    knots = session_mapping(session)
    channels = _box_channels(knots)
    becp = None
    if channels:
        shape, spacing, _lengths = atom_box._session_grid(session)
        field, _ = atom_box._grid_field(batch, session)
        values = atom_box.calc_beta_values(session, boxes, species_index, channels)
        points_by_box, weights_by_box = build_box_grids(boxes, shape, spacing)
        psi_boxes = [field[:, np.asarray(box.grid_indices, dtype=np.int64)] for box in boxes]
        becp = _box_becp(
            batch,
            kb_projectors,
            boxes,
            species_index,
            knots,
            values,
            psi_boxes,
            points_by_box,
            weights_by_box,
        )
    result = hpsi_kb_blocks(
        batch,
        kb_projectors,
        kb_coupling_blocks,
        kb_coupling_offsets,
        float(volume),
        becp_input=becp,
    )
    return result[0] if single else result


#: 谱求和相位矩阵的分块元素上限（chunk × ng；2e6 complex128 ≈ 32 MB，内存预算有界）。
_PHASE_CHUNK_ELEMENTS = 2_000_000


def _spectral_wave_values(
    points: np.ndarray, batch: np.ndarray, g_cart: np.ndarray
) -> np.ndarray:
    """任意点集上的波函数值 ``ψ(r_p)=Σ_G ψ_G e^{i G·r_p}``（u_k gauge 裸和，按点分块限内存）。

    ``g_cart`` = (ng,) 行序的 ``G+k`` 矢量（驻留 ``g_shifted(ik)``）；相位 ``exp(i G·r)`` 与
    :func:`adm.scf.planewave.fft_g_to_grid` 的逆变换约定一致（无 1/√Ω）。返回
    ``(nbands, npoints)`` complex128。
    """
    vectors = np.asarray(g_cart, dtype=np.float64).reshape(-1, 3)
    coefficients = np.asarray(batch, dtype=np.complex128)
    targets = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    chunk = max(1, _PHASE_CHUNK_ELEMENTS // max(1, int(vectors.shape[0])))
    out = np.empty((int(coefficients.shape[0]), int(targets.shape[0])), dtype=np.complex128)
    for start in range(0, int(targets.shape[0]), chunk):
        stop = min(int(targets.shape[0]), start + chunk)
        phase = np.exp(1j * (targets[start:stop] @ vectors.T))
        out[:, start:stop] = coefficients @ phase.T
    return out


def _spherical_beta_values(
    session: object,
    boxes: Sequence[object],
    species: np.ndarray,
    channels: Sequence[int],
    atom_offsets: Sequence[np.ndarray],
    harmonic: object,
) -> dict[int, tuple[np.ndarray, ...]]:
    """球格点上的 ``β_{lζ}(r)·Y_lm(r̂)``（列序 = (ζ 升序, m 升序)，与 ``calc_beta_values`` 一致）。"""
    from .atom_box import _species_splines, _unit_vectors  # noqa: PLC0415

    splines: dict[int, tuple[object, np.ndarray]] = {}
    values: dict[int, list[np.ndarray]] = {int(angular): [] for angular in channels}
    for index, box in enumerate(boxes):
        kappa = int(species[int(box.atom_index)])
        if kappa not in splines:
            splines[kappa] = _species_splines(session, kappa)
        spline, momenta = splines[kappa]
        offsets = np.asarray(atom_offsets[index], dtype=np.float64)
        radii = np.linalg.norm(offsets, axis=1)
        unit = _unit_vectors(offsets, radii)
        tables = spline.evaluate_vector_batch(radii)
        for angular in channels:
            rows = []
            for channel in np.flatnonzero(momenta == angular):
                beta = np.asarray(tables[int(channel)])
                for magnetic in range(-int(angular), int(angular) + 1):
                    rows.append(
                        beta
                        * np.asarray(harmonic(int(angular), magnetic, unit), dtype=np.float64)
                    )
            values[int(angular)].append(
                np.stack(rows, axis=0) if rows else np.empty((0, radii.size), dtype=np.float64)
            )
    return {int(angular): tuple(blocks) for angular, blocks in values.items()}


def hpsi_kb_spherical(
    coefficients,
    kb_projectors,
    kb_coupling_blocks,
    kb_coupling_offsets,
    volume,
    session,
):
    """KB 非局域项的**小盒球格点**策略（``box_spherical``；wave-21/E4，ADR-0062 K2）。

    与 :func:`hpsi_kb_uniform` 同一注入缝与同一 KB 列序换位；差别只有两处：

    1. **求积格点**：逐原子球面格点（``allocate_boxes(..., spherical_radial_order=,
       spherical_angular_order=)`` 在 setup 期用 W3 ``build_spherical_grid`` 一次构建下推驻留；
       Treutler-M4 简化变体径向 × Lebedev 角度，**r² 已在权重里**，点是相对原子中心的偏移）；
    2. **ψ 求值**：球格点不在全局 FFT 网格上 ⇒ 直接谱求和 ``ψ(r)=Σ_G ψ_G e^{iG·r}``（u_k gauge
       无 1/√Ω；与 :func:`adm.scf.planewave.fft_g_to_grid` 同一相位约定，取驻留 ``g_shifted(ik)``
       的 G 矢量）；相位矩阵按**点分块**（每块 ≤ :data:`_PHASE_CHUNK_ELEMENTS` 元素，内存预算
       有界，禁无界临时大数组，ADR-0060 D2）。投影子 ``β_{lζ}(r)Y_lm(r̂)`` 由 pwproj 径向表三次
       样条在球格点半径/方向上求值（``atom_box._species_splines`` +
       :func:`adm.scf.spherical_harmonic.calc_real_spherical_harmonic`，禁第二套样条）。

    数值口径：合成光滑投影子下与倒空间参考相对差 ≤1e-8（A1 Q6 实测 2.6e-16；精度随径向/角度
    阶数收敛）；真实 Si UPF、Ecut 20 Ry 下与生产倒空间投影子相对差 ~2.1e-4（取样混叠，方法
    性质，禁 over-claim）。1D 径向权重和 ~5e-7 系统偏差（A1 Q1）只影响 1D 权重和，3D 积分不受
    影响。

    Args:
        coefficients: (nbands, ng) 或 (ng,) 球内 G 系数（阶段 A 仅 Γ 点 / 正交胞）。
        kb_projectors: (ng, rank) 倒空间投影子（KB 列序）。
        kb_coupling_blocks / kb_coupling_offsets: 逐物种 D_κ 块与块列偏移。
        volume: 晶胞体积（Bohr³；``1/Ω`` 只在 ``hpsi_kb_blocks`` 乘一次）。
        session: 会话（需 ``allocate_boxes`` 带球格点阶数 + ``init_pwproj_tables`` + 驻留 kb 组）。

    Returns:
        与 ``coefficients`` 同形的 vkb 贡献（Hartree）。

    Raises:
        RuntimeError: 盒几何/球格点未 setup（指路 ``allocate_boxes`` 的球格点阶数入参）、
            positions 指纹不符、GPU declare-unsupported。
        ValueError: 非 Γ 点/非正交胞、投影子列数与 mapping KB 秩不符。
    """
    from adm.session._boxes import (  # noqa: PLC0415（避开导入环）
        require_boxes,
        resident_boxes,
        spherical_grid_descriptor,
    )
    from adm.session._pwproj import session_mapping, species_meta  # noqa: PLC0415

    from . import atom_box  # noqa: PLC0415（atom_box 顶层 import 本模块）
    from .spherical_harmonic import calc_real_spherical_harmonic  # noqa: PLC0415

    batch, single = _as_batch(coefficients)
    _require_gamma_only(session, "hpsi_kb_spherical")
    require_boxes(session)
    spherical = spherical_grid_descriptor(session)
    boxes = resident_boxes(session)
    species_index, _natom, _nspecies = species_meta(session)
    knots = session_mapping(session)
    channels = _box_channels(knots)
    becp = None
    if channels:
        shape, _spacing, _lengths = atom_box._session_grid(session)
        offsets_all = np.asarray(session.box_spherical_points(), dtype=np.float64).reshape(-1, 3)
        weights_all = np.asarray(session.box_spherical_weights(), dtype=np.float64).reshape(-1)
        counts = [int(value) for value in spherical["npoint_by_species"]]
        starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        species = np.asarray(species_index, dtype=np.int64).reshape(-1)
        atom_offsets: list[np.ndarray] = []
        atom_points: list[np.ndarray] = []
        atom_weights: list[np.ndarray] = []
        for box in boxes:
            kappa = int(species[int(box.atom_index)])
            block = slice(int(starts[kappa]), int(starts[kappa + 1]))
            offsets = np.ascontiguousarray(offsets_all[block], dtype=np.float64)
            atom_offsets.append(offsets)
            atom_points.append(
                np.ascontiguousarray(offsets + np.asarray(box.center, dtype=np.float64))
            )
            atom_weights.append(np.ascontiguousarray(weights_all[block], dtype=np.float64))
        sizes = [int(point.shape[0]) for point in atom_points]
        cuts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        flat_points = np.ascontiguousarray(np.concatenate(atom_points, axis=0), dtype=np.float64)
        psi_flat = _spectral_wave_values(
            flat_points, np.asarray(batch, dtype=np.complex128), np.asarray(session.g_shifted(0))
        )
        psi_boxes = [
            np.ascontiguousarray(psi_flat[:, int(cuts[index]) : int(cuts[index + 1])])
            for index in range(len(atom_points))
        ]
        values = _spherical_beta_values(
            session, boxes, species, channels, atom_offsets, calc_real_spherical_harmonic
        )
        becp = _box_becp(
            batch,
            kb_projectors,
            boxes,
            species_index,
            knots,
            values,
            psi_boxes,
            atom_points,
            atom_weights,
        )
    result = hpsi_kb_blocks(
        batch,
        kb_projectors,
        kb_coupling_blocks,
        kb_coupling_offsets,
        float(volume),
        becp_input=becp,
    )
    return result[0] if single else result


def hpsi(coefficients, basis, potential_g, kb_projectors, kb_coupling, grid_shape, volume):
    """哈密顿量作用 ``Hψ``（矩阵自由，三项之和）。

    ``H = diag(kinetic) + V(G_i−G_j) + H_KB``，三项分别由 :func:`hpsi_kinetic` /
    :func:`hpsi_potential` / :func:`hpsi_kb` 给出，结果**累加进同一输出缓冲**（零临时大矩阵）。
    等价于稠密 ``run_scf._calc_hamiltonian(...) @ ψ``，差别只在浮点舍入与求和结合律。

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
