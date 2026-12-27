"""驻留视图填写原语：把既有 ``adm.scf`` 数值写进 T4 驻留视图（ADR-0039 T5a）。

三条契约：① 写驻留视图**零拷贝**、不返回大数组（唯一出参是调用方自备的 caller-owned 缓冲；
写点一律走 ``push_X`` 而非视图原地赋值，MPI 轨才有等价实现）；② 物理公式一律复用既有
``adm.scf`` 实现（ADR-0019 戒重复），本模块只做逐物种装配与布局桥；③ **禁 fusion**：三势各写
各的 staging，assembly 是 ``Session.potential_grid()`` 的独立一步。

命名（ADR-0042 D3/D4）：``init_*`` = 内容初始化（每 setup 一次或每次离子步重调，写驻留）；
``calc_*`` = 每次调用都重算的物理量（势分量逐迭代重算）；``set_*`` = 纯置值。
空间：实空间量用裸名（``rho_grid`` = ρ(r)），倒空间量带 ``_g`` 后缀（``rho_g`` = ρ(G)）。

调用前提（视图存在性由 ``allocate_*`` 决定）：cache/势 staging 需 ``allocate_eigensolve`` /
``allocate_kb`` / ``allocate_potential``；逐物种 ragged 表需 ``allocate_forces``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.density import calc_rho_from_atomic, calc_rho_from_core
from adm.scf.planewave import fft_g_to_grid
from adm.scf.potential import (
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from adm.scf.radial_resample import calc_radial_resample
from adm.scf.driver._potential import _calc_xc_grids
from adm.scf.driver._setup import _is_gga, _resolve_calc_exc_vxc

from ._atomic_radial_mapping import AtomicRadialFlattenedMapping
from ._guard import require_pwproj_a_route, set_pwproj_table_source
from ._layout import (
    _cache_of,
    density_g_rows,
    density_rows,
    gather_rows,
    mesh_point_count,
    scatter_rows,
)
from ._pwproj import remember_mapping, session_mapping, species_meta
from ._stress import _record_vxc_meta

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ._facade import Session


def _g_cart_grid(session: Session) -> NDArray[np.float64]:
    """density G 布局逐点的 ``G`` 矢量，按 numpy C-order 摊平（``(npt, 3)``，Bohr⁻¹）。"""
    cache = _cache_of(session)
    if cache is not None and "g_cart" in cache:
        return cache["g_cart"]
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    return scatter_rows(triples @ reciprocal, density_g_rows(session), mesh_point_count(session))


def _kb_coupling_blocks(
    species_bag: Sequence[dict], mapping: AtomicRadialFlattenedMapping
) -> list[NDArray[np.float64]]:
    """逐物种 KB 耦合块 ``D_κ``（``(rank_κ, rank_κ)``，KB 列序；25f-4 / ADR-0055 D2）。

    直接由 UPF ``dij`` + mapping 列序组装（不算 P、不跑因子分解）：KB 列序
    ``l 升序 → m=−l..+l → atom → projector`` 下，每个 ``(l, m, atom)`` 的投影子子块是
    ``dij`` 里同 ``l`` 的连续 ζ 段（UPF β 原序 = mapping 通道序，构建期已校验），跨 m/跨 l/
    跨原子恒 0。上游驻留 P 的因子分解核是 :func:`adm.scf.hamiltonian.calc_kb_factorization`。
    """
    if len(species_bag) != mapping.ntyp:
        raise ValueError(f"species_bag 物种数 {len(species_bag)} != mapping.ntyp {mapping.ntyp}")
    offsets = mapping.type_column_offsets
    blocks: list[NDArray[np.float64]] = []
    for ityp in range(mapping.ntyp):
        pseudopotential = species_bag[ityp]
        dij = pseudopotential["nonlocal"]["dij"]
        betas = pseudopotential["nonlocal"]["beta"]
        if dij is None:
            raise ValueError("dij is None: nonlocal projectors need PP_DIJ")
        coupling_dij = np.asarray(dij, dtype=np.float64)
        if coupling_dij.shape != (len(betas), len(betas)):
            raise ValueError(f"物种 {ityp} 的 dij 形状 {coupling_dij.shape} != {len(betas)}²")
        momenta = [int(beta["angular_momentum"]) for beta in betas]
        expected_channels, _ = _mapping_channels(mapping, ityp)
        if momenta != expected_channels:
            raise ValueError(f"物种 {ityp} β 通道序 {momenta} != mapping 通道序 {expected_channels}")
        block_rank = int(offsets[ityp + 1]) - int(offsets[ityp])
        block = np.zeros((block_rank, block_rank), dtype=np.float64)
        atoms = int(mapping.atoms_per_type[ityp])
        cursor = 0
        projector = 0
        for angular in mapping.angular_momenta_per_type[ityp]:
            nrdl = int(mapping.radial_counts_per_type[ityp][angular])
            sub = coupling_dij[projector : projector + nrdl, projector : projector + nrdl]
            for _ in range((2 * angular + 1) * atoms):
                block[cursor : cursor + nrdl, cursor : cursor + nrdl] = sub
                cursor += nrdl
            projector += nrdl
        if cursor != block_rank or projector != len(betas):
            raise ValueError(f"物种 {ityp} 耦合块秩 {cursor}/{projector} 与 mapping 不符")
        blocks.append(block)
    return blocks


def _pwproj_track(session: object) -> bool:
    """该轨是否具备 pwproj F 组接口面（threads context / MPI RPC / GPU workspace；25e-2b 三轨）。"""
    owner = getattr(session, "_impl", session)
    return callable(getattr(owner, "allocate_pwproj", None))


def _kb_resident_context(session: Session) -> object | None:
    """驻留侧算 P 的能力判据：**新 op/绑定面存在**即新路径（沿先例，禁 backend 字符串判据）。

    - threads 轨：底层 ``CpuCalculationContext`` 暴露 ``kb_from_pwproj`` → 返回 context；
    - MPI 轨（25e-1b）：客户端实现对象暴露 25e-1a RPC 新 op 面（``kb_from_pwproj`` /
      ``prepare_kb_from_pwproj`` / ``push_kb_c_block``）→ 返回该实现对象（同名方法直调）；
    - GPU 轨（25e-2b）：实现对象暴露 ``_kb_resident_face()``（三接口驻留对象，device 算 P）→
      返回之；三轨（threads / MPI / GPU）均有该面，``None`` 即非法轨（25e-3b 起旧 Python
      算 P 路径已删，调用方遇 ``None`` 直接报错）。
    """
    owner = getattr(session, "_impl", session)
    context = getattr(owner, "_context", None)
    if context is not None and callable(getattr(context, "kb_from_pwproj", None)):
        return context
    if callable(getattr(owner, "kb_from_pwproj", None)):
        return owner
    face = getattr(owner, "_kb_resident_face", None)
    return face() if callable(face) and _pwproj_track(owner) else None


def _init_kb_resident(
    session: Session,
    resident: object,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    vectors: NDArray[np.float64],
    reciprocal: NDArray[np.float64],
) -> None:
    """驻留轨（threads / MPI / GPU）：P 驻留侧就地算（禁 G 规模 push）+ 逐物种 D_κ 小块直推。

    只消费 ``prepare_kb_from_pwproj`` / ``kb_from_pwproj(ik)`` / ``push_kb_c_block`` 三接口
    （threads = C++ context 绑定；MPI = 25e-1a RPC op 面；GPU = ``_GpuKbResident`` 调
    :func:`adm.scf.pwproj_gpu.calc_pwproj`，同形直调；纯投影+列序置换，机制 G 禁重实现）；pwproj 径向小表备料复用 :func:`init_pwproj_tables`（禁第二份）。耦合消费形态
    = ntyp 个 per-species ``D_κ`` 小块（:func:`_kb_coupling_blocks` 从 UPF ``dij`` + mapping
    列序直接备，小表下行合规 ADR-0053 D1），经 25f-4 新 push 面落块存储；**全矩阵不物化**，
    原占位波矢因子分解只取 C 的路径已删。**置换表来源（25f-2）**：``init_pwproj_tables``
    构建的 ``AtomicRadialFlattenedMapping`` 经 ``pwproj_column_indices()`` 小表下行给
    ``prepare_kb_from_pwproj``（C++ 不再自建 walk）。``positions`` 是本函数既有入参——驻留 P
    必须与之一致（旧路径同一物理），故先写驻留位；绑定守卫 ``prepare_forces`` 由调用方
    ``allocate_forces`` 满足（沿既有调用序，禁绕过守卫）。**resample 门**：重采样态
    （``init_pwproj_tables(resample_q_max≠None)``）拒绝被 KB 驻留消费（裁决④ pin A 路线）；
    须显式重建 A 路线表后再调。
    """
    require_pwproj_a_route(session, "init_gplusk_ekin_kb（kb_from_pwproj）")
    session.push_positions(np.asarray(positions, dtype=np.float64))
    init_pwproj_tables(session, species_bag)
    mapping = session_mapping(session)
    resident.prepare_kb_from_pwproj(mapping.pwproj_column_indices())
    for ik in range(int(session.nk)):
        triples = np.asarray(session.map_wave(ik).g_miller_index, dtype=np.float64).reshape(-1, 3)
        session.push_g_shifted(ik, triples @ reciprocal + vectors[ik])
        shifted = np.asarray(session.g_shifted(ik))
        session.push_kinetic(ik, 0.5 * np.einsum("ij,ij->i", shifted, shifted))
        # 驻留原语内部先 pwproj(ik) 再列序置换覆盖写 kb_p(ik)；禁 Python 算 P（ADR-0053 D3）。
        resident.kb_from_pwproj(ik)
    # 25f-4：逐物种 D_κ 小块直推（UPF dij + mapping 列序，不跑分解、不物化全 C）。
    for kappa, block in enumerate(_kb_coupling_blocks(species_bag, mapping)):
        resident.push_kb_c_block(kappa, block.reshape(-1))


def init_gplusk_ekin_kb(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    k_cart: NDArray[np.float64],
) -> None:
    """逐 k 填 ``kinetic = |G+k|²/2``、``g_shifted = G+k``、``kb_p(ik)``、逐物种耦合块 ``D_κ``（写驻留，无返回）。

    写入量（全部与几何/赝势有关，与 ρ 无关）：
      - ``g_shifted(ik)``：``(ng_w(ik), 3)`` float64，倒空间波矢 ``G+k``（Bohr⁻¹）。它是 KB 投影
        子的自变量（**不是** ``G``），也是动能的直接来源。
      - ``kinetic(ik)``：``(ng_w(ik),)`` float64，``|G+k|²/2``（Hartree，ħ²/2m=1）。
      - ``kb_p(ik)``：``(ng_w(ik), kb_rank)`` complex128，KB 投影子矩阵 ``P``（``⟨G+k|β⟩`` 列序
        物种-major）。
      - 耦合块 ``D_κ``（``ntyp`` 个 per-species ``(rank_κ, rank_κ)`` float64，Hartree；KB 列序，
        跨物种块外恒 0 不物化）；观测面是 ``kb_c_block(kappa)``（全矩阵观测 25e-3b 已删）。

    前置：``setup`` + ``allocate_eigensolve`` / ``allocate_kb`` / ``allocate_forces``（视图存在）+
    位置/赝势事实已备。时间尺度：**每 setup 一次**（这些量只依赖几何与赝势，SCF 迭代内不变）。
    先写驻留视图再从视图读回喂 kernel，故下游消费的正是这里填的值（零拷贝；MPI 轨 push 是
    scatterv，语义同）。

    **三轨驻留算 P（25d-2 / 25e-1b / 25e-2b；25e-3b 旧路删除闭合）**：能力判据 = 驻留
    ``kb_from_pwproj`` 接口面存在（:func:`_kb_resident_context`：threads 驻留 context /
    MPI 25e-1a RPC op 面 / GPU device 面）⇒ ``P`` 在驻留侧就地算（小径向表下行 → 驻留算 P →
    列序置换写既有 ``kb_p``），**Python 不算 P 也不 push 全矩阵 P/C**（ADR-0053 D3 / ADR-0055 D3）；
    ``positions`` 入参仍由本函数写入驻留位，供驻留投影用。旧 Python 算 P 路径（参考环旧路）
    随 25e-3b 删除：``_reference.py`` 参考环也消费驻留 P。
    """
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    vectors = np.asarray(k_cart, dtype=np.float64)
    if vectors.shape != (int(session.nk), 3):
        raise ValueError(f"k_cart must be ({int(session.nk)}, 3), got {vectors.shape}")
    resident = _kb_resident_context(session)
    if resident is None:
        raise RuntimeError(
            "init_gplusk_ekin_kb 需要驻留算 P 接口面（kb_from_pwproj / _kb_resident_face）："
            "三轨（threads/MPI/GPU）均有；旧 Python 算 P 路径 25e-3b 已删"
        )
    _init_kb_resident(session, resident, species_bag, species_index, positions, vectors, reciprocal)


def _fill_form_factors(
    session: Session,
    kappa: int,
    pseudopotential: dict,
    g_cart: NDArray[np.float64],
    g_rows: NDArray[np.integer],
) -> None:
    """逐物种**单原子**形状因子与 NLCC 芯形状因子，按 density G 布局行序写入。

    两者都用**单位**结构因子求值（``S_κ`` 留给 :func:`calc_vh_vloc_vxc` 逐物种乘上），
    与 ``run`` 的 ``Σ_κ calc_vloc(S_κ, …)`` 是同一物理量的两项分解。
    """
    npt = int(g_cart.shape[0])
    unit_factor = np.ones(npt, dtype=np.complex128)
    mesh = pseudopotential["mesh"]
    volume = float(session.volume)
    local = calc_vloc(
        g_cart,
        unit_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        float(pseudopotential["header"]["z_valence"]),
    )
    session.push_vloc_form_factor(kappa, gather_rows(local, g_rows))
    # presence=0（该物种无 NLCC）时 C++ 不分配芯形状因子槽（视图长度 0）；仍按 UPF 判据求值，
    # 有芯就写、无槽就跳——两条判据一致时视图长度恰好等于 density 网格点数。
    core = np.zeros(npt, dtype=np.complex128)
    if pseudopotential["nlcc"] is not None:
        core = calc_rho_from_core(
            np.linalg.norm(g_cart, axis=1),
            unit_factor,
            mesh["r"],
            mesh["rab"],
            np.asarray(pseudopotential["nlcc"], dtype=np.float64),
            volume,
        )
    if session.core_form_factor(kappa).size:
        session.push_core_form_factor(kappa, gather_rows(core, g_rows))


def init_kbproj_vloc_core_tables(session: Session, species_bag: Sequence[dict]) -> None:
    """逐物种填 ragged flat 表与形状因子表（setup 期一次，须在 ``allocate_forces`` 之后）。

    写入量（按物种 ``κ`` 索引；本函数无返回，全部落驻留）：

    - ``vloc_form_factor(kappa)``：``(ng_d,)`` complex128，**单位结构因子**的局域赝势形状因子
      ``Ṽ_loc(G)``（Hartree；``S_κ`` 由 :func:`calc_vh_vloc_vxc` 逐物种乘上）；
    - ``core_form_factor(kappa)``：``(ng_d,)`` complex128，NLCC 芯形状因子（``presence=0`` 的物种
      槽长为 **0**——空表即"无芯"，与 C++ 不分配该槽同形）。

    **分轨（25d-3b / 25e-1b / 25e-2b / 25e-3b）**：三轨都只填形状因子（D 组径向四槽 25e-3b
    已删；径向表由 :func:`init_pwproj_tables` 走 pwproj F 组）。

    前置：``allocate_forces``（ragged 槽存在）+ ``allocate_potential``（density G 行序）。时间尺度：
    **每 setup 一次**（只依赖赝势事实与几何）。
    """
    g_rows = density_g_rows(session)
    g_cart = _g_cart_grid(session)
    for kappa, pseudopotential in enumerate(species_bag):
        _fill_form_factors(session, kappa, pseudopotential, g_cart, g_rows)


def _parse_beta_channels(
    pseudopotential: dict, kappa: int
) -> tuple[list[int], list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
    """UPF β 解析序 → ``(l 原序, 逐 β r·β 表, 网格 r, 权重)``（只做形状/非空校验，禁排序/硬门）。

    ``l`` 的顺序校验交给 :class:`AtomicRadialFlattenedMapping` 构建期（25f-1）：本函数保留
    解析器原序（β 按 ``index`` 升序，ζ = 同 l 内出现序），生成参数按连续段取表（见
    :func:`_generation_params`），乱序/不连续重复由 mapping 拒绝（禁静默重排）。
    """
    mesh = pseudopotential["mesh"]
    grid_r = np.asarray(mesh["r"], dtype=np.float64)
    weights = np.asarray(mesh["rab"], dtype=np.float64)
    if grid_r.ndim != 1 or weights.shape != grid_r.shape:
        raise ValueError(f"物种 {kappa} 的 mesh.r/mesh.rab 形状不符：{grid_r.shape}/{weights.shape}")
    momenta_raw: list[int] = []
    radials: list[NDArray[np.float64]] = []
    for beta in pseudopotential["nonlocal"]["beta"]:
        angular = int(beta["angular_momentum"])
        radial = np.asarray(beta["radial"], dtype=np.float64)
        if radial.shape != grid_r.shape:
            raise ValueError(f"物种 {kappa} 的 β 径向表长 {radial.shape} != 网格长 {grid_r.shape}")
        momenta_raw.append(angular)
        radials.append(radial)
    if not radials:
        raise ValueError(f"物种 {kappa} 没有非局域 β 通道，无法备料 pwproj")
    return momenta_raw, radials, grid_r, weights


def _generation_params(
    raw_momenta: Sequence[Sequence[int]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[dict[int, int], ...]]:
    """逐物种 β 原序 → mapping 生成参数 ``(l 列表, {l: nrdl})``（**保序、不排序**）。

    每个物种的 l 列表按**连续段**取（同 l 连续出现的个数进 ``nrdl``）：下降的 l 或同 l 不连续
    重复都会得到非严格升序 l 列表，由 :class:`AtomicRadialFlattenedMapping` 构建期拒绝（承接
    25d-3b 硬门语义：乱序 UPF 禁静默重排）。
    """
    momenta_per_type: list[tuple[int, ...]] = []
    counts_per_type: list[dict[int, int]] = []
    for raw in raw_momenta:
        momenta: list[int] = []
        counts: dict[int, int] = {}
        for angular in raw:
            if momenta and momenta[-1] == angular:
                counts[angular] += 1
            else:
                momenta.append(angular)
                counts[angular] = 1
        momenta_per_type.append(tuple(momenta))
        counts_per_type.append(counts)
    return tuple(momenta_per_type), tuple(counts_per_type)


def _mapping_from_parts(
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    raw_momenta: Sequence[Sequence[int]],
) -> AtomicRadialFlattenedMapping:
    """（物种袋 + species_index + β 原序）→ mapping：唯一构建体（构建期校验由 mapping 本体做）。"""
    index = np.asarray(species_index)
    if index.ndim != 1:
        raise ValueError(f"species_index 须为一维 (natom,)，收到形状 {index.shape}")
    if index.size and not np.issubdtype(index.dtype, np.integer):
        raise ValueError(f"species_index dtype 须为整数，收到 {index.dtype}")
    nspecies = len(species_bag)
    index = index.astype(np.int64, copy=False)
    if index.size and (index.min() < 0 or index.max() >= nspecies):
        raise ValueError(
            f"species_index 取值须落在 [0, {nspecies})，收到 [{index.min()}, {index.max()}]"
        )
    atoms_per_type = np.bincount(index, minlength=nspecies)
    momenta_per_type, counts_per_type = _generation_params(raw_momenta)
    if len(momenta_per_type) != nspecies:
        raise ValueError(f"β 袋物种数 {len(momenta_per_type)} != species_bag 物种数 {nspecies}")
    return AtomicRadialFlattenedMapping(
        tuple(int(value) for value in atoms_per_type),
        momenta_per_type,
        counts_per_type,
        species_index=index,
    )


def _species_mapping(
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
) -> AtomicRadialFlattenedMapping:
    """**轨无关**纯 Python mapping 构建入口：物种袋 β 原序 + ``species_index`` 直接构建。

    不依赖 session / ``allocate_forces`` / ``init_pwproj_tables`` / C++ context，参考环三轨
    （threads / MPI / GPU）与装配层共用同一份；乱序 l、非聚簇 species_index 均由 mapping
    构建期拒绝（``ValueError``，三轨同形）。
    """
    raw_momenta = [
        [int(beta["angular_momentum"]) for beta in pseudopotential["nonlocal"]["beta"]]
        for pseudopotential in species_bag
    ]
    return _mapping_from_parts(species_bag, species_index, raw_momenta)


def _build_mapping(
    session: Session,
    species_bag: Sequence[dict],
    raw_momenta: Sequence[Sequence[int]],
) -> AtomicRadialFlattenedMapping:
    """生成参数 + ``allocate_forces`` 记录的物种聚簇序 → mapping（构建期校验由 mapping 本体做）。"""
    species_index, _, nspecies = species_meta(session)
    if len(species_bag) != int(nspecies):
        raise ValueError(f"species_bag 物种数 {len(species_bag)} != allocate_forces 的 {nspecies}")
    return _mapping_from_parts(species_bag, species_index, raw_momenta)


def _mapping_channels(
    mapping: AtomicRadialFlattenedMapping, ityp: int
) -> tuple[list[int], list[int]]:
    """mapping 通道序 → 单物种 ``(l 表, ζ 表)``：l 升序 → 每 l 的 ``nrdl`` 个 irdl。"""
    momenta: list[int] = []
    radial_indices: list[int] = []
    for angular in mapping.angular_momenta_per_type[ityp]:
        nrdl = int(mapping.radial_counts_per_type[ityp][angular])
        momenta.extend([int(angular)] * nrdl)
        radial_indices.extend(range(nrdl))
    return momenta, radial_indices


def _pwproj_channel_tables(
    radials: Sequence[NDArray[np.float64]],
    grid_r: NDArray[np.float64],
    weights: NDArray[np.float64],
    q_max: float | None,
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
    """逐通道径向表：``q_max=None`` 走 A 路线原样，否则显式 opt-in 25a-i 重采样三元组。

    重采样节点网格须逐通道一致（F 组要求每物种单一 nmesh）；通道顺序由调用方按 mapping 通道序给。
    """
    if q_max is None:
        return list(radials), grid_r, weights
    sampled = [calc_radial_resample(grid_r, radial, float(q_max)) for radial in radials]
    node_r, node_w, _ = sampled[0]
    for other_r, other_w, _ in sampled[1:]:
        if not (np.array_equal(node_r, other_r) and np.array_equal(node_w, other_w)):
            raise ValueError("重采样后逐通道网格不一致（F 组要求每物种单一 nmesh）")
    return [item[2] for item in sampled], node_r, node_w


def _pwproj_slot_matches(
    session: Session,
    natom: int,
    angular: Sequence[NDArray[np.int32]],
    indices: Sequence[NDArray[np.int32]],
    radial_payloads: Sequence[NDArray[np.float64]],
    grid_radius: Sequence[NDArray[np.float64]],
    grid_weights: Sequence[NDArray[np.float64]],
) -> bool:
    """驻留 pwproj F 组是否**逐位等于**本次要写的（布局 + 径向三表内容）——同值跳过判据。

    wave-23/C2（F3a）：``init_pwproj_tables`` 是每离子步链（``init_gplusk_ekin_kb`` →
    ``init_pwproj_tables``）唯一调用点；本判据把「同值重入」变成零 C++ 调用（不重分配、
    不作废下游 S1/S2/vloc_lr/耦合），从而不因 positions 变化连带摧毁与 positions 无关的表。

    **真实输入全集**（任一不符 / 未就绪 ⇒ ``False``，走完整 ``allocate_pwproj`` + 推送路径）：
    ``natom``（列块长）、逐物种通道元数据 ``(l, ζ)``、径向网格点数、径向三表内容
    （``r·f`` 通道串联 / 网格 ``r`` / 权重 ``w``）。读回的都是 O(nspecies·nmesh) 小表
    （threads 零拷贝视图 / mpi replicated 快照），比全量备料+级联作废便宜得多。
    """
    if not bool(getattr(session, "pwproj_ready", False)):
        return False
    try:
        if int(session.pwproj_natom) != int(natom) or int(session.pwproj_nspecies) != len(angular):
            return False
        for kappa in range(len(angular)):
            slots = (
                session.pwproj_angular_momenta(kappa),
                session.pwproj_radial_indices(kappa),
                session.pwproj_radial(kappa),
                session.pwproj_grid_radius(kappa),
                session.pwproj_grid_weights(kappa),
            )
            wanted = (
                angular[kappa], indices[kappa], radial_payloads[kappa],
                grid_radius[kappa], grid_weights[kappa],
            )
            for current, expected in zip(slots, wanted, strict=True):
                target = np.asarray(expected)
                if not np.array_equal(np.asarray(current, dtype=target.dtype), target):
                    return False
    except (IndexError, KeyError, NotImplementedError, RuntimeError, ValueError):
        return False
    return True


def init_pwproj_tables(
    session: Session,
    species_bag: Sequence[dict],
    *,
    resample_q_max: float | None = None,
) -> None:
    """逐物种填 pwproj F 组（setup 期一次；须在 ``allocate_kb`` + ``allocate_forces`` 之后）。

    写入量（按物种 κ，本函数无返回，全部落驻留）：

    - ``pwproj_radial(kappa)``：``(nchan_κ·nmesh_κ,)`` float64，逐通道 ``r·f(r)`` 串联；
      默认 A 路线取 UPF ``PP_BETA`` 原样（r·β + ``mesh.rab`` 权重）；
    - ``pwproj_grid_radius(kappa)`` / ``pwproj_grid_weights(kappa)``：``(nmesh_κ,)`` float64，
      径向网格与求积权重；显式给 ``resample_q_max`` 时改用 25a-i 重采样三元组
      （``q_max = sqrt(2·ecut)+max|k|`` 由调用方按 setup 标量算好并随表声明，禁默认切换）；
    - 通道 (l, ζ) **从 ``AtomicRadialFlattenedMapping`` 派生**（25f-2）：UPF 解析 → 生成参数 →
      mapping 构建（l 升序校验与物种聚簇校验均在 mapping 内，乱序 ``ValueError``）→ 通道序/ζ 由
      ``_mapping_channels`` 取自 mapping；mapping 存 session 层（Python 小元数据，无 C++ 槽）。
    - **表来源状态**（resample 门，裁决④ pin A 路线）：``resample_q_max is None`` ⇒ A 路线；
      否则 ⇒ ``resampled``。threads 的 kb_from_pwproj/forces/stress 消费入口在 ``resampled``
      态明确拒绝，须回 A 路线重建表。

    **同值跳过（wave-23/C2，F3a）**：若驻留 F 组已**逐位等于**本次要写的（布局 + 径向三表
    内容，见 :func:`_pwproj_slot_matches`），本函数**不调** ``allocate_pwproj``、不推送，
    只刷新 session 层 mapping 与表来源状态 ⇒ 不重分配、不作废下游（S1/S2/vloc_lr/耦合）。
    每离子步链（``init_gplusk_ekin_kb``）里 positions 变化不再连带摧毁与 positions 无关的表。

    前置：``setup`` + ``allocate_kb``（``g_shifted`` 由 ``init_gplusk_ekin_kb`` 填）
    + ``allocate_forces``（positions 由 ``set_positions_charges`` 填）。时间尺度：每 setup 一次。
    **P 不在 Python 算、不 push**（ADR-0053 D3）：它由 :meth:`Session.pwproj` 在 C++ 驻留侧
    就地算出并覆盖写 ``pwproj_p(ik)``。
    """
    natom = int(session.forces_natom)
    parsed = [_parse_beta_channels(pseudopotential, kappa)
              for kappa, pseudopotential in enumerate(species_bag)]
    mapping = _build_mapping(session, species_bag, [item[0] for item in parsed])
    angular: list[NDArray[np.int32]] = []
    indices: list[NDArray[np.int32]] = []
    radial_sizes: list[int] = []
    tables: list[tuple[list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]] = []
    for kappa, (raw_momenta, radials, grid_r, weights) in enumerate(parsed):
        momenta, zeta = _mapping_channels(mapping, kappa)
        # mapping 由同一 raw 解析序的连续段构建 ⇒ 通道序与解析序逐位一致（无排序；见 _generation_params）。
        channel_radials, channel_r, channel_w = _pwproj_channel_tables(
            radials, grid_r, weights, resample_q_max
        )
        angular.append(np.asarray(momenta, dtype=np.int32))
        indices.append(np.asarray(zeta, dtype=np.int32))
        radial_sizes.append(int(channel_r.size))
        tables.append((channel_radials, channel_r, channel_w))
    radial_payloads = [np.concatenate(radials) for radials, _, _ in tables]
    same_slot = _pwproj_slot_matches(
        session, natom, angular, indices, radial_payloads,
        [grid_r for _, grid_r, _ in tables], [grid_w for _, _, grid_w in tables],
    )
    if not same_slot:
        session.allocate_pwproj(natom, angular, indices, radial_sizes)
        for kappa, (radials, grid_r, grid_w) in enumerate(tables):
            session.push_pwproj_radial(kappa, radial_payloads[kappa])
            session.push_pwproj_grid_radius(kappa, grid_r)
            session.push_pwproj_grid_weights(kappa, grid_w)
    remember_mapping(session, mapping)
    set_pwproj_table_source(session, resampled=resample_q_max is not None)


def _vloc_from_tables(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    g_cart: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """``V_loc(G) = Σ_κ form_factor_κ(G)·S_κ(G)``（G 空间 C-order，Hartree）。"""
    npt = int(g_cart.shape[0])
    g_rows = density_g_rows(session)
    index = np.asarray(species_index)
    vloc_g = np.zeros(npt, dtype=np.complex128)
    for kappa, _ in enumerate(species_bag):
        factor = calc_structure_factor(
            g_cart, positions, weights=(index == kappa).astype(np.float64)
        )
        vloc_g += scatter_rows(np.asarray(session.vloc_form_factor(kappa)), g_rows, npt) * factor
    return vloc_g


def calc_vh_vloc_vxc(
    session: Session,
    rho_val_grid: NDArray[np.float64],
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None = None,
    *,
    xc: str = "lda_pz",
    spin_index: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """三势分量计算（**每迭代**一次）：写 ``vh_g()``、``vloc_g()``、``vxc_grid()``（三种空间各自口径）。

    写入量与空间（``rho_val_grid`` 是 caller-owned **实空间**价密度 ρ(r)，Bohr⁻³）：

    - ``rho_complex()``：``(npt,)`` complex128，ρ(r) 的复数加宽缓冲（FFT 输入）；
    - ``rho_g()``：``(ng_d,)`` complex128，ρ(G)（**倒空间**，``/npt`` 归一，density 布局行序）；
    - ``vh_g()``：``(ng_d,)`` complex128，Hartree 势 ``V_H(G) = 4πρ_val(G)/G²``（Hartree，``G=0→0``）。
      只用**价**密度（背景中性化）；
    - ``vloc_g()``：``(ng_d,)`` complex128，局域赝势 ``V_loc(G) = Σ_κ Ṽ_κ(G)·S_κ(G)``（Hartree，含
      ``G=0`` 有限分量）；
    - ``vxc_grid()``：``(npt,)`` float64，XC 势 ``v_xc(r)``（Hartree，**实空间**）。

    ``rho_val_grid`` 可以是 ``(npt,)``（``nspin=1``）或 ``(npt, nspin)``（共线自旋，通道末轴）：
    后者 Hartree/局域两项只用**总**密度（ADR-0008：两通道的 H 只差 ``v_xc^σ``），XC 逐通道求值；
    驻留 ``vxc_grid()`` 是单通道槽，故由 ``spin_index`` 选一通道写入（缺省 0），另一通道的值随
    返回值交给调用方持有的缓冲（与 ``Session.vxc_grid`` 的单槽契约一致）。

    NLCC 口径：XC 的输入是 ``ρ_val + ρ_core/nspin``（芯只进 XC、不进 Hartree、不进混合与收敛判据，
    与 ``driver._potential._calc_xc_grids`` 同一口径）；``rho_core_grid`` 为 ``None`` 即无芯。
    ``vloc_g`` 用 :func:`init_kbproj_vloc_core_tables` 摊好的逐物种形状因子乘各自 ``S_κ``
    （故须先调它一次）。``xc`` 决定 XC 注入点（``lda_pz`` → LDA 核、``pbe`` → GGA 核），与
    ``nspin`` 一起由 ``driver._setup._resolve_calc_exc_vxc`` 解析（只读复用，禁另起炉灶）。

    **每迭代重算**（不是一次性初始化）：密度每代变，三势随之变。三势**不**在这里合并成总势：
    ``Session.potential_grid()`` 是独立原语，由编排层组合（禁 fusion，F-RHO）。
    前置：``allocate_potential`` / ``allocate_rho`` + ``init_kbproj_vloc_core_tables`` 已跑过。

    **GPU 轨 device 支（wave-25/G6b＋wave-26/N1＋wave-36/N3b，ADR-0078 D1/D4/D10；ADR-0082 D4）**：
    ``track=="gpu"`` 且 ``xc ∈ {"lda_pz", "pbe"}`` 且密度形状为 ``(npt,)``（``nspin=1``）或
    ``(npt, 2)``（共线自旋）时，
    :func:`adm.session._gpu.potential_act.calc_vh_vloc_vxc_device`
    在 device 上就地装配三势并直写驻留槽（``rho_g`` 直取、``vh_g``/``vloc_g``/``vxc_grid`` 免
    host 装配与 H2D ``push_*``，无 device→host 快照）；``nspin=2`` 的 XC 走自旋分辨 device 核
    （``lda_pz``：:func:`adm.scf.potential_gpu.calc_lda_pz_spin`；``pbe``：device 谱梯度/散度＋
    libxc device 求值的 :func:`adm.scf.potential_gga_gpu.calc_exc_vxc_gga_spin`），Hartree/局域
    仍只消费总密度（ADR-0008）。其余组合（``(npt, 1)`` 2-D 密度等）走下方既有 host 路径（数值
    零改，threads/mpi 路径完全不变）。

    Returns
        ``(rho_total_grid, exc_grid, vxc_grid)``：XC 输入密度 ``ρ_val + ρ_core/nspin``（与
        ``run`` 的能量侧同一口径）、每粒子 ``ε_xc``（``(npt,)``）、XC 势（输入同形：``(npt,)``
        或 ``(npt, nspin)``）。三者都是 caller-owned numpy，不驻留。
    """
    g_rows = density_g_rows(session)
    real_rows = density_rows(session)
    npt = mesh_point_count(session)
    g_cart = _g_cart_grid(session)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    density, nspin = _check_density_channels(rho_val_grid, npt)
    total_density = density if density.ndim == 1 else density.sum(axis=-1)
    session.push_rho_complex(scatter_rows(total_density, real_rows, npt))
    session.grid_to_g(None, None)
    track = str(getattr(getattr(session, "_impl", session), "backend", ""))
    if track == "gpu" and str(xc) in ("lda_pz", "pbe") and (
        (nspin == 1 and density.ndim == 1) or (nspin == 2 and density.ndim == 2)
    ):
        from ._gpu.potential_act import calc_vh_vloc_vxc_device  # noqa: PLC0415

        return calc_vh_vloc_vxc_device(
            session, species_bag, species_index, positions, density,
            rho_core_grid, spin_index, str(xc),
        )
    rho_g = scatter_rows(np.asarray(session.rho_g()), g_rows, npt)
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    session.push_vh_g(gather_rows(calc_vhartree(rho_g, g2), g_rows))
    vloc_g = _vloc_from_tables(session, species_bag, species_index, positions, g_cart)
    session.push_vloc_g(gather_rows(vloc_g, g_rows))
    core = (
        np.zeros(npt, dtype=np.float64)
        if rho_core_grid is None
        else np.asarray(rho_core_grid, dtype=np.float64)
    )
    calc_exc_vxc = _resolve_calc_exc_vxc(None, nspin, str(xc))
    kwargs = {"g_cart": g_cart, "grid_shape": grid_shape} if _is_gga(str(xc)) else {}
    rho_total_grid, exc_grid, vxc_grid = _calc_xc_grids(
        density, core, calc_exc_vxc, **kwargs
    )
    channel = (
        np.asarray(vxc_grid, dtype=np.float64)
        if nspin == 1
        else np.asarray(vxc_grid, dtype=np.float64)[:, int(spin_index or 0)]
    )
    session.push_vxc_grid(scatter_rows(channel, real_rows, npt))
    _record_vxc_meta(session, nspin, spin_index, rho_core_grid=rho_core_grid, xc=str(xc))
    return rho_total_grid, np.asarray(exc_grid, dtype=np.float64), np.asarray(vxc_grid)


def _check_density_channels(
    rho_val_grid, npt: int
) -> tuple[NDArray[np.float64], int]:
    """价密度入参 → ``(density, nspin)``；形状/长度/通道数非法即 ``ValueError``（不静默展平）。"""
    density = np.asarray(rho_val_grid, dtype=np.float64)
    if density.ndim == 2 and density.shape[-1] in (1, 2):
        nspin = int(density.shape[-1])
    elif density.ndim == 1:
        nspin = 1
    else:
        raise ValueError(
            f"rho_val_grid 必须是 (npt,) 或 (npt, nspin∈{{1,2}})，npt={int(npt)}，"
            f"收到 {density.shape}"
        )
    if density.shape[0] != int(npt):
        raise ValueError(
            f"rho_val_grid 长度 {density.shape[0]} != 期望 npt {int(npt)}（形状 {density.shape}）"
        )
    return density, nspin


def _initial_rho_g(
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    g_cart: NDArray[np.float64],
    volume: float,
    want_core: bool,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """逐物种原子赝密度叠加的 ``ρ(G)`` 与（可选）NLCC 芯 ``ρ_core(G)``，G 空间 C-order。"""
    g_norm = np.linalg.norm(g_cart, axis=1)
    index = np.asarray(species_index)
    rho_g = np.zeros(int(g_cart.shape[0]), dtype=np.complex128)
    core_g = np.zeros(int(g_cart.shape[0]), dtype=np.complex128)
    for kappa, pseudopotential in enumerate(species_bag):
        mesh = pseudopotential["mesh"]
        factor = calc_structure_factor(
            g_cart, positions, weights=(index == kappa).astype(np.float64)
        )
        if pseudopotential["rhoatom"] is None:
            raise ValueError(
                "pseudopotential has no PP_RHOATOM section (needed for the initial guess)"
            )
        rho_g += calc_rho_from_atomic(
            g_norm, factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
        )
        if want_core and pseudopotential["nlcc"] is not None:
            core_g += calc_rho_from_core(
                g_norm,
                factor,
                mesh["r"],
                mesh["rab"],
                np.asarray(pseudopotential["nlcc"], dtype=np.float64),
                volume,
            )
    return rho_g, core_g


def init_rho_from_atomic(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None = None,
) -> None:
    """初始猜测价密度写 ``rho_grid()``（实空间 ρ(r)，Bohr⁻³）；给定 ``rho_core_grid`` 时同时填芯密度。

    物理与空间：逐物种把原子赝密度 ``PP_RHOATOM`` 按结构因子叠加得 ``ρ_atom(G)``（**G 空间求和**，
    ``(4π/Ω)∫r²ρ j₀(Gr)dr·S_κ(G)``），**再 iFFT 写回 r**（``ρ(r) = Re[fft_g_to_grid(ρ(G))]``）——
    故最终落在**实空间**驻留 ``rho_grid()``（density 布局行序，非 C-order）。这是 SCF 首代起点
    （superposition of atomic densities），不是自洽密度。

    芯密度只参与 XC（不进 Hartree、混合与收敛判据），驻留视图没有它的槽位，故由调用方持有
    caller-owned 缓冲（与 ``run`` 的 ``rho_core_grid`` 同一角色，实空间 C-order ``(npt,)``）。
    前置：``allocate_rho``；调用后仍须逐 k 调 ``init_wfc`` 播种波函数。
    """
    g_cart = _g_cart_grid(session)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    rho_g, core_g = _initial_rho_g(
        species_bag, species_index, positions, g_cart, float(session.volume),
        rho_core_grid is not None,
    )
    session.push_rho_grid(
        scatter_rows(
            np.real(fft_g_to_grid(rho_g, grid_shape)),
            density_rows(session),
            mesh_point_count(session),
        )
    )
    if rho_core_grid is not None:
        rho_core_grid[:] = np.real(fft_g_to_grid(core_g, grid_shape))


def set_positions_charges(
    session: Session,
    positions: NDArray[np.float64],
    charges: NDArray[np.float64],
) -> None:
    """纯置值（无计算）：写离子位置 ``positions()`` ``(natom, 3)`` Bohr 与逐原子价电荷 ``charges()`` ``(natom,)``。

    电荷是**逐原子价电子数** ``Z_κ``（无量纲；``N_e = Σ_a Z_κ(a)`` 是 SCF 的守恒量，Ewald 与力
    共用同一口径）。两者都是**每离子步可重调**的量（AIMD/结构优化），故用 ``set_`` 而非 ``init_``：
    调用不改变任何势/密度驻留场，也不触发布局重建（几何由 ``setup`` 定，本原语只置原子表）。
    前置：``allocate_forces``（这两个槽属于 forces 组）。
    """
    session.push_positions(np.asarray(positions, dtype=np.float64))
    session.push_charges(np.asarray(charges, dtype=np.float64))


def fill_forces_staging(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
) -> None:
    """力的 D-staging：位置/电荷 + 逐物种 ragged 表 + 形状因子（须在 ``allocate_forces`` 之后）。

    **内部组合入口，不上 MCP tool 面**（ADR-0042 D2：agent 分调 ``set_positions_charges`` +
    ``init_kbproj_vloc_core_tables`` 两步，语义与结果相同）。逐原子电荷 ``Z_κ(a)`` 由物种价电子数按
    ``species_index`` 取（ADR-0033 决策8，与 ``driver._setup._setup_ewald`` 同一口径）；
    ``presence``/``angular``/``occupations_by_k`` 等整数元数据是 ``Session.forces`` 的 caller-owned
    入参，不由本原语填。
    """
    index = np.asarray(species_index)
    z_per_species = np.array(
        [float(pseudopotential["header"]["z_valence"]) for pseudopotential in species_bag]
    )
    set_positions_charges(session, positions, z_per_species[index])
    init_kbproj_vloc_core_tables(session, species_bag)
