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
    "calc_vloc_range_separated",
    "hpsi",
    "hpsi_kb",
    "hpsi_kb_blocks",
    "hpsi_kinetic",
    "hpsi_potential",
    "hpsi_vloc_vh_vxc",
    "hpsi_vloc_with_range_separation",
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


def calc_vloc_range_separated(
    vloc_radial: np.ndarray,
    mesh: np.ndarray,
    rc: float,
    positions: np.ndarray,
    g_cart: np.ndarray,
    volume: float,
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
    eta: float = 15.0,
) -> dict[str, object]:
    """范围分离局域势的准备（wave-18/D2）：短程算子 + 长程倒空间表示。

    纯编排，物理与数值全部复用 D1（:mod:`adm.scf.range_separation`）：
    :func:`adm.scf.range_separation.separate_potential_range` 按 Wang mask 把 ``v_loc(r)`` 分成
    短程/长程两部分 → :func:`adm.scf.range_separation.build_vloc_short_operator` 把小盒格点上的
    ``v_loc_short`` 装成 ``OperatorDescription``（``l_channels = [0]``，三次样条插值）→
    :func:`adm.scf.range_separation.calc_vloc_long_g` 给出
    ``V_long(G) = (4π/Ω)·S(G)·∫v_long(r)j₀(|G|r)r²dr``。

    **卡片签名的两处补齐（与 D1 模块文档同款：签名缺口按既有口径补必填入参/内部构造）**：

    1. 卡片签名缺 ``boxes`` 与 ``species_index``：零尾巴合成势是「单物种共享径向表、统一 ``rc``」
       口径，故小盒由 ``positions + rc + mesh 几何`` 内部构造（``build_atom_boxes``，
       ``rc_by_species = [rc]``、物种号全 0），``calc_vloc_long_g`` 的 ``species_index`` 同样传全 0
       （单一共享径向表下不区分物种，仅作形状校验）。调用方交给
       :func:`hpsi_vloc_with_range_separation` 的 ``boxes`` 须用同一
       ``（positions, rc, mesh_shape, mesh_spacing, cell_lengths）`` 构造——否则盒格点数不符，
       ``atom_box_apply`` 的 ``_box_values`` 会报 ``ValueError``。
    2. 卡片注记「``g_cart`` 为 ``(ng, 3)``」「``vloc_long_g`` 为 ``(npt,)`` 全网格（球外补零）」：
       逐值等价硬门要求 ``g_cart`` 是**完整 FFT 网格**的 ``(npt, 3)`` 倒格矢（同
       ``enumerate_planewaves(...)["g_cart"]``），返回的 ``vloc_long_g`` 是 ``(npt,)`` **全网格值**
       （球外分量不清零）。实测（单原子、立方胞 10 Bohr、``v_loc(r) = −exp(−r²)``、``rc = 4``、
       ``η = 15``）：若长程势只保留球内分量并按球外补零，``hpsi`` 相对原始路径的误差在
       ``Ecut = 10/15/20/30 Ry`` 分别是 ``3.1e-4 / 8.4e-5 / 2.3e-5 / 1.1e-6``（破 1e-7 硬门且随
       ``Ecut`` 漂移两个量级）；而完整网格长程势为 ``1.1e-11 / 1.1e-11 / 1.0e-11 / 7.7e-12``
       （不随 ``Ecut`` 漂移）。原因：倒空间矩阵元 ``V(G_i−G_j)`` 的差矢可达 ``2G_max``，落在
       波函数球外，截断会静默丢掉这些矩阵元。

    Args
        vloc_radial: (mesh_count,) 径向局域势 ``v_loc(r)``（Hartree；零尾巴合成势，如
            ``−exp(−r²)``，不接真实 UPF）。
        mesh: (mesh_count,) 径向网格 ``r``（Bohr；严格递增、长度 ≥ 4，见
            :func:`adm.scf.atom_box.build_mask`）。
        rc: 分离半径 ``r_c``（Bohr；小盒半径同取此值，须罩住短程势支撑）。
        positions: (natom, 3) 原子位置（Bohr）。
        g_cart: (npt, 3) 完整 FFT 网格倒格矢（Bohr⁻¹；``npt = prod(mesh_shape)``）。
        volume: 晶胞体积（Bohr³，须为正）。
        mesh_shape: 全局网格形状 ``(nx, ny, nz)``。
        mesh_spacing: 格距 ``(dx, dy, dz)``（Bohr；须满足 ``mesh_spacing·mesh_shape = cell_lengths``）。
        cell_lengths: 晶胞长 ``(Lx, Ly, Lz)``（Bohr，正交胞；阶段 A 边界同 D1）。
        eta: Wang mask ``η = q_c·r_c``（默认 15）。

    Returns
        ``{'vloc_short_op': OperatorDescription, 'vloc_long_g': (npt,) complex128}``：
        短程算子（``l_channels = [0]``、``apply_mask = False``）与长程势的完整网格 ``V_long(G)``。

    Raises
        ValueError: ``g_cart`` 非完整网格 ``(npt, 3)``、``mesh_shape`` 非法、径向表/位置/体积
            非法，或 mesh 与胞长几何不自洽（来自 D1 各函数的既有校验）。
    """
    from .range_separation import (  # noqa: PLC0415（避开 hamiltonian ↔ range_separation 导入环）
        build_vloc_short_operator,
        calc_vloc_long_g,
        separate_potential_range,
    )

    vectors = _full_grid_vectors(g_cart, mesh_shape)
    boxes = _uniform_radius_boxes(positions, rc, mesh_shape, mesh_spacing, cell_lengths)
    sites = np.asarray(positions, dtype=np.float64)
    species = np.zeros(sites.shape[0], dtype=np.int32)
    vloc_short, vloc_long = separate_potential_range(vloc_radial, mesh, rc, eta=eta)
    short_op = build_vloc_short_operator(
        vloc_short, mesh, boxes, mesh_shape, mesh_spacing, cell_lengths
    )
    long_g = calc_vloc_long_g(
        vloc_long, mesh, np.linalg.norm(vectors, axis=1), sites, species, volume, vectors
    )
    return {"vloc_short_op": short_op, "vloc_long_g": long_g}


def hpsi_vloc_with_range_separation(
    wfn_g: np.ndarray,
    vloc_range_sep: dict[str, object],
    boxes: Sequence[AtomBox],
    session: object,
) -> np.ndarray:
    """范围分离局域势作用：消费 :func:`calc_vloc_range_separated` 的输出。

    薄编排，数值路径一字不改地交给 D1 的
    :func:`adm.scf.range_separation.hpsi_vloc_range_separated`：短程走小盒实空间乘
    （``atom_box_apply`` l=0 路径 → ``fft_grid_to_g`` 取球内），长程走倒空间 FFT
    （``hpsi_potential``，即 ``V_long(G_i−G_j)·ψ_j``），两项在 G 表象相加。

    Args
        wfn_g: (nbands, ng) 或 (ng,) 球内 G 系数（阶段 A 仅 Γ 点 / 正交胞）。
        vloc_range_sep: :func:`calc_vloc_range_separated` 的返回 dict，须含键
            ``'vloc_short_op'``（``OperatorDescription``）与 ``'vloc_long_g'``（(npt,) 或 (ng,)）。
        boxes: 小盒列表（``build_atom_boxes`` 输出；须与准备时同一 ``（positions, rc, 几何）``）。
        session: ``adm.session.Session``（阶段 A 仅串行 threads 轨；用途同
            :func:`adm.scf.range_separation.hpsi_vloc_range_separated`）。

    Returns
        与 ``wfn_g`` 同形（批量 ``(nbands, ng)``；一维入参 squeeze 回 ``(ng,)``）的 vloc 贡献
        （Hartree）。

    Raises
        TypeError: ``vloc_range_sep`` 不是 dict。
        ValueError: dict 缺 ``'vloc_short_op'`` / ``'vloc_long_g'`` 键，或 ``wfn_g``/算子/势
            形状非法（来自 D1 的既有校验）。
    """
    if not isinstance(vloc_range_sep, dict):
        raise TypeError(
            f"vloc_range_sep 须为 calc_vloc_range_separated 的返回 dict，收到 {type(vloc_range_sep)}"
        )
    missing = [key for key in ("vloc_short_op", "vloc_long_g") if key not in vloc_range_sep]
    if missing:
        raise ValueError(
            f"vloc_range_sep 缺键 {missing}（须为 calc_vloc_range_separated 的输出）"
        )
    from .range_separation import hpsi_vloc_range_separated  # noqa: PLC0415（导入环同上）

    return hpsi_vloc_range_separated(
        wfn_g, vloc_range_sep["vloc_short_op"], vloc_range_sep["vloc_long_g"], boxes, session
    )


def _full_grid_vectors(g_cart: np.ndarray, mesh_shape: Sequence[int]) -> np.ndarray:
    """``g_cart`` 规整成完整 FFT 网格的 ``(npt, 3)`` 倒格矢；形状不符即 ``ValueError``。

    仅球内 G 的截断表示会丢掉 ``|G_i−G_j| > G_max`` 的势矩阵元（见
    :func:`calc_vloc_range_separated`），故不接受球内切片。
    """
    shape = tuple(int(count) for count in mesh_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError(f"mesh_shape 须为三个正整数，收到 {mesh_shape}")
    npt = int(np.prod(shape))
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.shape != (npt, 3):
        raise ValueError(
            f"g_cart 须为完整 FFT 网格的 (npt, 3) = ({npt}, 3) 倒格矢，收到 {vectors.shape}"
            "（球内截断会丢掉差矢落在球外的势矩阵元，无法与原始路径逐值等价）"
        )
    return vectors


def _uniform_radius_boxes(
    positions: np.ndarray,
    rc: float,
    mesh_shape: Sequence[int],
    mesh_spacing: Sequence[float],
    cell_lengths: Sequence[float],
) -> list[AtomBox]:
    """单物种（统一截断半径 ``rc``）小盒（零尾巴合成势口径；薄包装 ``build_atom_boxes``）。"""
    from .atom_box import build_atom_boxes  # noqa: PLC0415（atom_box 顶层 import 本模块）

    sites = np.asarray(positions, dtype=np.float64)
    if sites.ndim != 2 or sites.shape[1] != 3:
        raise ValueError(f"positions 须为 (natom, 3)，收到 {sites.shape}")
    species = np.zeros(sites.shape[0], dtype=np.int32)
    return build_atom_boxes(
        sites, np.array([float(rc)]), species, mesh_shape, mesh_spacing, cell_lengths
    )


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
