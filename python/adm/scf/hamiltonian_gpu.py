"""矩阵自由 ``hpsi``（GPU/cupy 后端，ADR-0017 step5；任务卡 wave-2/21）。

``planewave_gpu.py`` 是 FFT 原语的 GPU 版；本模块是**算符作用**原语的 GPU 版：不组装
``ng × ng`` 稠密哈密顿量，直接把 ``H`` 作用在波函数系数上（``O(ng)`` 存储、逐 G/逐带并行）。
稠密路径（``driver._calc_hamiltonian`` + ``eigh``）仍是默认，本模块是 **opt-in 的独立新增**：
``run`` / ``planewave.py`` / ``kb.py`` 一行都不改，numpy 基线逐位不变。

稠密契约（验证基准，权威）：``H = diag(kinetic) + V(G_i − G_j) + H_KB[i,j]``，其中
``kinetic = |G+k|²/2``（Hartree）、``V`` 是 ``potential_g`` 按 G 差矢索引、``H_KB`` 来自
:func:`adm.scf.kb.calc_kb_operator`。本模块把这三项分别算出来再相加（单项也对得上稠密矩阵）：

1. **动能**（:func:`hpsi_kinetic`）：G 表象里 ``−∇²/2`` 对角，逐 G 相乘——矩阵自由、无 FFT。
2. **势**（:func:`hpsi_potential`）：FFT 实空间乘。即

       Σ_j V(G_i − G_j)·ψ_j  =  FFT⁻¹[ FFT[ψ] · FFT[V] ](G_i)

   推导（padded 网格上的**循环**卷积，与 ``_calc_potential_matrix`` 的 ``mod grid_shape`` 同一口径）：
   把球内系数 scatter 到全网格得 ``ψ_G``（球外 0），``u(r) = Σ_G ψ_G e^{iG·r}``、
   ``V(r) = Σ_G V_G e^{iG·r}``，则 ``(1/npt)Σ_r u(r)V(r)e^{−iG·r} = Σ_{G'} V_{G−G'}ψ_{G'}``
   （指数求和给出 ``npt·δ``，差矢按网格取模）。**k 相位在 V 的作用中消去**：``V`` 是周期函数，
   ``⟨G_i+k|V|G_j+k⟩ = V(G_i−G_j)`` 只依赖差矢，故作用在周期部分 ``u(r)`` 上即可（与
   ``density.calc_rho_from_wfc`` 的 scatter/FFT 约定一致）。抗混叠靠 padded 网格：``G_i−G_j``
   可达 ``2G_max`` 而网格能表示到约 ``2G_max``（``planewave.enumerate_planewaves`` 的
   ``grid_shape = 4·hmax+1``），故与稠密矩阵元无折叠差异。
3. **KB**（:func:`hpsi_kb`）：矩阵自由 GEMV。投影子 ``β̃_i(G+k)e^{−iG·R_a}``（含逐原子相位，
   秩 = ``natom·Σ(2l+1)``）预计算成 ``P``（``ng × rank``），耦合 ``C = δ_ab·D_ij``（``rank²``），则

       H_KB = (1/volume)·P·C·P†,     H_KB ψ = (1/volume)·P·(C·(P†ψ))

   ``P†ψ`` 与 ``P·x`` 各是一次 GEMV：**永不出现 ``ng × ng``**。``P``/``C`` 由
   :func:`calc_kb_factorization` 从 ``betas``/``dij``/``atom_positions`` 预计算，与
   :func:`adm.scf.kb.calc_kb_operator` 同物理（``P·C·P†/volume`` 逐位对得上稠密 KB 矩阵，
   见 ``tests/python/test_gpu_hpsi.py``）。

数据常驻（ADR-0014 零拷贝、ADR-0017 "吃满设备必须常驻"）：输入是 cupy 数组时全部计算在设备上
完成、返回 cupy 数组（**不落盘**）；传入 numpy 数组会被 :func:`cupy.asarray` 搬到设备一次。
基准用「常驻」路径（全部输入预先搬到设备、只对 :func:`hpsi` 计时），便利路径是
:func:`hpsi_numpy`（numpy 进 → numpy 出，含每步传输，仅测试/基准对照用）。

单位：Hartree / Bohr（RULES §5）；系数是球内平面波系数（``Σ_G|c_G|² = 1`` 的归一由调用方负责，
本模块只做线性作用）。批量布局 ``(nbands, ng)``（末维 = 球内平面波），也接受一维 ``(ng,)``
单带。**不做**迭代对角化（Davidson/CG）、``run`` 的 GPU 集成、``eigh``——那是后续卡。
"""

from __future__ import annotations

import numpy as np

from .bessel import calc_radial_bessel_transform
# 实球谐是 KB 物理的一部分，只应有一份实现：复用 kb.py 里那份（不在本模块复制公式，
# 否则两处一旦分叉，矩阵自由 KB 与稠密 KB 就会悄悄不一致）。
from .kb import _real_spherical_harmonic
from .planewave_gpu import fft_g_to_grid, fft_grid_to_g


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.hamiltonian_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _as_batch(cupy, coefficients):
    """把系数规整成 ``(nbands, ng)`` 二维批，返回 ``(batch, single)``。

    一维输入按单带处理（``single=True``，返回时再 squeeze 回去），这样单带与批量的路径是
    **同一段代码**（不会出现"单带走了另一条分支"的隐性分歧）。
    """
    batch = cupy.asarray(coefficients)
    if batch.ndim == 1:
        return batch[cupy.newaxis, :], True
    if batch.ndim != 2:
        raise ValueError(f"coefficients must be (nbands, ng) or (ng,), got {batch.shape}")
    return batch, False


def calc_kb_factorization(betas, dij, atom_positions, gk_cart, mesh_r, mesh_rab):
    """KB 算符的矩阵自由分解 ``H_KB = (1/volume)·P·C·P†``（numpy，host 侧预计算）。

    与 :func:`adm.scf.kb.calc_kb_operator` **同物理**：同一个 ``β̃_i(G+k)``（径向 FT + 实球谐 +
    ``(-i)^l`` 相位）、同一组逐原子相位 ``e^{−iG·R_a}``、同一个 ``D_ij``；只是把"逐原子外积求和"
    改写成"投影子矩阵 × 耦合矩阵"。故 ``(1/volume)·P·C·P†`` 就是那个 ``ng × ng`` 矩阵。

    Args
        betas: ``read_upf(...)["nonlocal"]["beta"]``（每项含 ``radial`` = r·β(r)、
            ``angular_momentum``）。
        dij: ``read_upf(...)["nonlocal"]["dij"]``，(number_of_proj, number_of_proj) Hartree。
        atom_positions: (natom, 3) 离子坐标（Bohr）；所有原子共用本赝势。
        gk_cart: (ng, 3) 球内 ``G + k``（Bohr⁻¹）——投影子的自变量（**不是** ``G``）。
        mesh_r / mesh_rab: (nmesh,) 赝势径向网格与积分权重（Bohr）。

    Returns
        ``(projectors, coupling)``：

        - ``projectors``: (ng, rank) complex128，``P[G, (a, i)] = β̃_i(G+k)·e^{−i(G+k)·R_a}``；
        - ``coupling``: (rank, rank) float64，``C[(a,i),(b,j)] = δ_ab·D_ij``（同 ``l`` 通道内）。

        ``rank = natom·Σ_l(2l+1)``（Si 的 ``number_of_proj = 2`` → 每个原子 4 列，2 原子 → 8 列）。
        ``1/volume`` 只在 :func:`hpsi_kb` 里乘一次（与 ``calc_kb_operator`` 一致），故本函数
        **不需要** volume。

    注意：``C`` 只在同 ``l`` 的投影子之间非零（``calc_kb_operator`` 的循环结构就是按 ``l`` 分组
    求和的，跨 ``l`` 的 ``D_ij`` 项本就不进算符；UPF 的 ``PP_DIJ`` 也按 ``l`` 分块对角）。
    """
    vectors = np.asarray(gk_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"gk_cart must be (ng, 3), got {vectors.shape}")
    if dij is None:
        raise ValueError("dij is None: nonlocal projectors need PP_DIJ")
    coupling_dij = np.asarray(dij, dtype=np.float64)
    number_of_proj = len(betas)
    if coupling_dij.shape != (number_of_proj, number_of_proj):
        raise ValueError(
            f"dij shape {coupling_dij.shape} does not match {number_of_proj} projectors"
        )

    radial = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    g_norm = np.linalg.norm(vectors, axis=1)
    # G + k = 0 的取向无定义；该类分量对 l ≥ 1 的 FT 恒为 0，给零向量避免 0/0。
    safe_norm = np.where(g_norm > 0.0, g_norm, 1.0)
    unit_vectors = vectors / safe_norm[:, None]
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    if positions.shape[0] == 0:
        raise ValueError("atom_positions is empty: V_NL needs at least one atom")
    atom_phases = [np.exp(-1j * (vectors @ position)) for position in positions]

    angular_momenta = [int(data["angular_momentum"]) for data in betas]
    radial_fourier = []
    for data, angular_momentum in zip(betas, angular_momenta):
        table = np.asarray(data["radial"], dtype=np.float64)
        if table.shape != radial.shape:
            raise ValueError(f"beta radial length {table.shape} != mesh {radial.shape}")
        radial_fourier.append(
            calc_radial_bessel_transform(
                table * radial * weights, radial, angular_momentum, g_norm
            )
        )

    # 列序 (l, m, atom, projector)；coupling 用同一列序、按 (atom, projector) 索引填 D_ij。
    columns: list[np.ndarray] = []
    column_keys: list[tuple[int, int, int]] = []
    for angular_momentum in sorted(set(angular_momenta)):
        projectors = [i for i, value in enumerate(angular_momenta) if value == angular_momentum]
        phase = (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            harmonic = _real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            channel_fourier = {}
            for projector in projectors:
                fourier = 4.0 * np.pi * phase * harmonic * radial_fourier[projector]
                if angular_momentum > 0:  # G = 0 处 j_l(0) = 0，取向无意义
                    fourier = np.where(g_norm > 0.0, fourier, 0.0)
                channel_fourier[projector] = fourier
            for atom, atom_phase in enumerate(atom_phases):
                for projector in projectors:
                    columns.append(channel_fourier[projector] * atom_phase)
                    column_keys.append((atom, projector, magnetic))

    projectors_matrix = np.stack(columns, axis=1) if columns else np.zeros((vectors.shape[0], 0))
    rank = projectors_matrix.shape[1]
    coupling = np.zeros((rank, rank), dtype=np.float64)
    # 耦合只在同一原子、同一 (l, m) 通道内的 (i, j) 之间非零：KB 算符是
    # Σ_ij D_ij Σ_m |β_i Y_lm⟩⟨β_j Y_lm|，**ket 与 bra 的 m 必须相同**（跨 m 项不进算符，与
    # calc_kb_operator 的 "for magnetic: for row,column" 循环结构一致；跨 l 的 D_ij 同理不进，
    # UPF 的 PP_DIJ 也按 l 分块对角）。
    for left in range(rank):
        atom_left, projector_left, magnetic_left = column_keys[left]
        for right in range(rank):
            atom_right, projector_right, magnetic_right = column_keys[right]
            if atom_left != atom_right or magnetic_left != magnetic_right:
                continue
            if angular_momenta[projector_left] != angular_momenta[projector_right]:
                continue
            coupling[left, right] = coupling_dij[projector_left, projector_right]
    return projectors_matrix, coupling


def hpsi_kinetic(coefficients, kinetic):
    """动能项 ``|G+k|²/2 · ψ``（G 表象对角，逐 G 相乘，无 FFT）。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数（cupy，或会被搬到设备的 numpy）。
        kinetic: (ng,) ``basis["kinetic"]``（Hartree）。

    Returns
        与 ``coefficients`` 同形（cupy）。
    """
    cupy = _import_cupy()
    batch, single = _as_batch(cupy, coefficients)
    weights = cupy.asarray(kinetic)
    if weights.shape != (batch.shape[1],):
        raise ValueError(f"kinetic shape {weights.shape} != ng {batch.shape[1]}")
    result = batch * weights[cupy.newaxis, :]
    return result[0] if single else result


def hpsi_potential(coefficients, potential_g, sphere_index, grid_shape):
    """局域势项（local + Hartree + XC）经 FFT 实空间乘：``V(G_i−G_j)ψ_j``。

    scatter 球内系数到全网格 → ``u(r) = Σ_G ψ_G e^{iG·r}`` → 乘 ``V(r) = FFT⁻¹[potential_g]``
    → FFT 回 G → gather 球内。等价于稠密 ``V(G_i−G_j)@ψ``（**循环**卷积口径与
    ``driver._calc_potential_matrix`` 的 ``mod grid_shape`` 相同；padded 网格保证
    ``|G_i−G_j| ≤ 2G_max`` 不折叠）。k 相位在 V 的作用中消去（V 周期，见模块文档）。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数（球外分量不参与，由 scatter 置 0）。
        potential_g: (npt,) 全网格 ``V(G)``（Hartree；``vh + vxc + vloc``）。
        sphere_index: (ng,) 球内分量在展平网格中的下标（``basis["sphere_index"]``）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。

    Returns
        与 ``coefficients`` 同形（cupy）。
    """
    cupy = _import_cupy()
    batch, single = _as_batch(cupy, coefficients)
    npt = int(np.prod(grid_shape))
    indices = cupy.asarray(sphere_index)
    if indices.shape != (batch.shape[1],):
        raise ValueError(
            f"sphere_index shape {indices.shape} != ng {batch.shape[1]}"
        )
    # scatter：球外分量为 0（变分基只有球内分量，球外必须显式清零，否则 FFT 会把垃圾带回来）
    full_grid = cupy.zeros((batch.shape[0], npt), dtype=cupy.complex128)
    full_grid[:, indices] = batch
    periodic = fft_g_to_grid(full_grid, grid_shape)
    potential_grid = fft_g_to_grid(cupy.asarray(potential_g), grid_shape)
    product_g = fft_grid_to_g(periodic * potential_grid, grid_shape)
    result = product_g[:, indices]
    return result[0] if single else result


def _as_becp_input(cupy, becp_input, nbands: int, rank: int):
    """注入的 becp 规整成 ``(nbands, rank)``（单带时接受 ``(rank,)``）；形状不符抛 ``ValueError``。

    与 numpy :func:`adm.scf.hamiltonian._as_becp_input` 同契约同文案（数据存在性单维分派，无布尔
    旗标）：``None`` = 内部算 ``P†ψ``；给出数组 = 注入（跳过 ``P†ψ`` GEMV）。
    """
    values = cupy.asarray(becp_input)
    if values.ndim == 1 and nbands == 1:
        values = values[cupy.newaxis, :]
    if values.shape != (nbands, rank):
        raise ValueError(
            f"becp_input shape {values.shape} != ({nbands}, {rank})（须为已算好的 becp，列序同 kb_projectors）"
        )
    return values


def apply_kb_d_blocks_device(
    cupy, overlaps, kb_coupling_blocks, kb_coupling_offsets, rank: int | None = None
):
    """逐物种耦合块施加 ``D·overlaps``（device，矩阵自由；与 numpy ``apply_kb_d_blocks`` 同代数）。

    消费驻留扁平槽 ``rank_κ²`` 行主序块或 ``(rank_κ, rank_κ)`` 视图，按块列偏移前缀和逐块
    ``projected[:, begin:stop] = overlaps[:, begin:stop] @ block.T``；禁物化全 ``rank×rank`` 矩阵。
    """
    blocks = [cupy.asarray(block) for block in kb_coupling_blocks]
    offsets = [int(value) for value in kb_coupling_offsets]
    if len(offsets) != len(blocks) + 1 or not offsets or offsets[0] != 0:
        raise ValueError(
            f"kb_coupling_offsets 须为长 nblocks+1 且自 0 起的偏移表（收到 {offsets}）"
        )
    for index, block in enumerate(blocks):
        width = offsets[index + 1] - offsets[index]
        if width >= 0 and block.shape == (width * width,):
            blocks[index] = block.reshape(width, width)  # 驻留槽扁平存储（rank_κ² 行主序）
        if width < 0 or blocks[index].shape != (width, width):
            raise ValueError(
                f"kb_coupling_blocks[{index}] shape {block.shape} != ({width}, {width})"
            )
    if rank is not None and offsets[-1] != rank:
        raise ValueError(f"kb_coupling_offsets 末项 {offsets[-1]} != rank {rank}")
    projected = cupy.empty_like(overlaps)
    for block, begin, stop in zip(blocks, offsets[:-1], offsets[1:]):
        projected[:, begin:stop] = overlaps[:, begin:stop] @ block.T
    return projected


def hpsi_kb(
    coefficients,
    kb_projectors,
    kb_coupling_blocks,
    kb_coupling_offsets,
    volume,
    becp_input=None,
):
    """KB 非局域项（矩阵自由 GEMV）：``(1/volume)·P·(C·(P†ψ))``，**Dij 分块施加**。

    耦合消费形态沿 25f-4（ADR-0055 D2）span-of-spans 契约的 cupy 落点：``C`` 不物化为 rank²
    全矩阵，只有 ntyp 个逐物种块 ``D_κ``（块列偏移前缀和给出跨块外恒 0 的零项不物化）。

    ``P†ψ`` 与 ``P·x`` 各是一次 GEMV（``(rank, ng)@(ng, nbands)`` / ``(ng, rank)@(rank, nbands)``），
    分块施加按块做 ``D_κ·becp_κ`` 再按完整 target 序一次 ``P·x``；存储是 ``O(ng·rank + Σ rank_κ²)``，
    **不构造 ng×ng**。与稠密 ``kb_matrix@ψ`` 同物理（逐原子相位已在 ``P`` 里，``1/volume`` 与
    ``calc_kb_operator`` 相同）。与 numpy :func:`adm.scf.hamiltonian.hpsi_kb_blocks` 同契约同算法
    （逐块施加序、注入缝、``1/volume`` 只乘一次）。

    ``becp_input`` 是**注入缝**（wave-18/A3 注入缝的 cupy 落点；盒局域路径 G6c 用它把实空间盒
    投影 ``⟨β_i|ψ⟩`` 塞进既有收缩，``C·becp`` 与 ``P·x/Ω`` 两步一字不改）：``None`` = 内部计算
    ``P†ψ``（默认路径不变）；给出（cupy 或 numpy）数组 = 注入，跳过 ``P†ψ`` GEMV。行为由数据存在性
    单维导出（无布尔旗标）；形状非 ``(nbands, rank)``（单带一维入参除外）显式 ``ValueError``。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数。
        kb_projectors: (ng, rank) ``calc_kb_factorization`` 的 ``projectors``。
        kb_coupling_blocks: 逐物种耦合块序列（每块 ``(rank_κ, rank_κ)`` 或扁平 ``(rank_κ²,)``，
            cupy 或 numpy）。
        kb_coupling_offsets: 块列偏移前缀和（长 nblocks+1，首 0、末 rank、首尾相接）。
        volume: 晶胞体积（Bohr³，``1/Ω`` 只在此乘一次）。
        becp_input: (nbands, rank)（单带入参时也收 (rank,)）已算好的 becp，列序须与
            ``kb_projectors`` 的列序一致（= ``AtomicRadialFlattenedMapping`` 的 KB 规范序）。

    Returns
        与 ``coefficients`` 同形（cupy）。

    Raises
        ValueError: 投影子形状不符、块偏移/块长不自洽或 ``becp_input`` 形状不符（禁静默错位）。
    """
    cupy = _import_cupy()
    batch, single = _as_batch(cupy, coefficients)
    projectors = cupy.asarray(kb_projectors)
    if projectors.ndim != 2 or projectors.shape[0] != batch.shape[1]:
        raise ValueError(
            f"kb_projectors shape {projectors.shape} does not match ng {batch.shape[1]}"
        )
    rank = int(projectors.shape[1])
    if becp_input is None:
        overlaps = batch @ projectors.conj()  # P†ψ：(nbands, rank)
    else:
        overlaps = _as_becp_input(cupy, becp_input, int(batch.shape[0]), rank)
    projected = apply_kb_d_blocks_device(
        cupy, overlaps, kb_coupling_blocks, kb_coupling_offsets, rank=rank
    )
    result = (projected @ projectors.T) / float(volume)  # P·x / volume
    return result[0] if single else result


def hpsi(
    coefficients,
    basis,
    potential_g,
    kb_projectors,
    kb_coupling_blocks,
    kb_coupling_offsets,
    grid_shape,
    volume,
):
    """哈密顿量作用 ``Hψ``（矩阵自由，三项之和；数据常驻设备）。

    ``H = diag(kinetic) + V(G_i−G_j) + H_KB``，三项分别由 :func:`hpsi_kinetic` /
    :func:`hpsi_potential` / :func:`hpsi_kb` 给出。等价于稠密
    ``driver._calc_hamiltonian(...) @ ψ``，差别只在浮点舍入与求和结合律（实测相对 ~1e-15，
    见 ``tests/python/test_gpu_hpsi.py``）。

    Args
        coefficients: (nbands, ng) 或 (ng,) 球内系数；cupy 数组时全程留在设备上（零拷贝）。
        basis: ``enumerate_planewaves_at_k(...)`` 的输出，用到 ``kinetic``（ng）与
            ``sphere_index``（ng）；其他键忽略。各值可以是 numpy（会被搬到设备）。
        potential_g: (npt,) 全网格 ``V(G)``（Hartree）。
        kb_projectors: (ng, rank) 投影子矩阵 P。
        kb_coupling_blocks / kb_coupling_offsets: 逐物种耦合块与块列偏移（25f-4 分块契约）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。
        volume: 晶胞体积（Bohr³，KB 的 ``1/Ω``）。

    Returns
        与 ``coefficients`` 同形（cupy；批量 ``(nbands, ng)``）。
    """
    cupy = _import_cupy()
    batch = cupy.asarray(coefficients)  # numpy 进时只搬一次，三项共用
    result = hpsi_kinetic(batch, basis["kinetic"])
    result = result + hpsi_potential(batch, potential_g, basis["sphere_index"], grid_shape)
    result = result + hpsi_kb(
        batch, kb_projectors, kb_coupling_blocks, kb_coupling_offsets, volume
    )
    return result


def hpsi_numpy(
    coefficients,
    basis,
    potential_g,
    kb_projectors,
    kb_coupling_blocks,
    kb_coupling_offsets,
    grid_shape,
    volume,
):
    """:func:`hpsi` 的便利包装：numpy 进 → 设备上算 → numpy 出（每步含传输）。

    只给测试/基准对照用——**真实工作流**应把 ``basis``/``potential_g``/投影子预先搬到设备并用
    :func:`hpsi`（数据常驻；每次调用的 host↔device 传输是纯损失，量级见
    ``docs/design/python-scf-flow.md`` §3.15 的 ``mf(xfer)`` 列）。
    """
    cupy = _import_cupy()
    return cupy.asnumpy(
        hpsi(
            coefficients,
            basis,
            potential_g,
            kb_projectors,
            kb_coupling_blocks,
            kb_coupling_offsets,
            grid_shape,
            volume,
        )
    )
