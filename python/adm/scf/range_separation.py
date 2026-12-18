"""局域势范围分离算符框架（wave-18/D1，ADR-0058 D1 Layer 4c）。

把局域势 ``v_loc(r)`` 按 Wang mask（PRB 64, 201107(R), 2001）分成**短程**与**长程**两部分：

    v_loc_short(r) = v_loc(r)·m(r),     v_loc_long(r) = v_loc(r)·(1 − m(r))

``m(r)`` 复用 :func:`adm.scf.atom_box.build_mask`（``m(r > r_c) = 0`` 严格成立，故
``v_loc_short + v_loc_long = v_loc`` 逐点恒等）。随之有两条作用路径：

- **短程**：:func:`build_vloc_short_operator` 把小盒格点上的 ``v_loc_short`` 装成
  :class:`adm.scf.atom_box.OperatorDescription`（``l_channels = [0]``），由
  :func:`adm.scf.atom_box.atom_box_apply` 的 l=0 局域乘路径作用（G 系数 → 小盒实空间
  ``V_short·ψ``，球外补零）——径向表到盒格点的插值复用 A2 的
  :func:`adm.scf.atom_box.calc_mask_values`（其内部走 A1 的 :class:`adm.math.spline.CubicSpline1D`）。
- **长程**：:func:`calc_vloc_long_g` 给出 ``V_long(G) = (4π/Ω)·S(G)·∫ v_long(r) j₀(|G|r) r² dr``
  （球贝塞尔变换复用 :func:`adm.scf.bessel.calc_radial_bessel_transform`，结构因子复用
  :func:`adm.scf.potential.calc_structure_factor`）；:func:`hpsi_vloc_range_separated` 把它按
  既有倒空间路径 :func:`adm.scf.hamiltonian.hpsi_potential` 作用（scatter 到全网格 → 实空间乘
  → FFT 回 G → gather 球内）。

**两处分流口径（与卡面签名的差异，依据见各函数 Args）**：

1. 卡面 ``build_vloc_short_operator(vloc_short_radial, mesh, boxes)`` 只给三参，但
   ``AtomBox`` 只存全局展平下标（无法反解网格形状/格距），插值到盒格点必须知道网格几何；
   本模块照 :func:`adm.scf.atom_box.calc_mask_values` 的同名口径追加
   ``mesh_shape / mesh_spacing / cell_lengths`` 三个必填入参（与 wave-18/B1 因
   ``nbox`` 划分无法反解 ``nx/ny`` 而追加 ``mesh_shape`` 同类）。
2. 卡面 ``calc_vloc_long_g`` 只给 ``g_magnitude``（``|G|``）与 ``positions``，但结构因子
   ``S(G) = Σ_a exp(−i G·τ_a)`` 需要三维矢量 ``G``；本模块追加必填入参 ``g_cart``（``(ng, 3)``），
   ``g_magnitude`` 仍按卡面用于 ``j₀`` 径向变换。
3. ``hpsi_vloc_range_separated`` 的长程路走 :func:`adm.scf.hamiltonian.hpsi_potential`
   （倒空间 FFT 实空间乘，即 ``V(G_i − G_j)`` 卷积），**不是**卡面实现步骤 2 写的
   ``vloc_long_g·wfn_g`` 逐元素乘（后者是 G 空间对角截断，不含 ``G_i ≠ G_j`` 的势矩阵元，
   无法满足卡面「与原始 hpsi_vloc 逐值一致」的验收硬门）。``vloc_long_g`` 同时接受
   ``(ng,)``（球内分量，球外视为 0——仅当势的高 G 尾巴可忽略时精确）与 ``(npt,)``
   （全 FFT 网格 ``V(G)``，与 :func:`adm.scf.potential.calc_vloc` 同口径，逐值等价所需）。

单位 Hartree / Bohr（RULES §5）；约定与 :mod:`adm.scf.planewave` 一致：
``V(G) = (1/Ω)∫ V(r)e^{-iG·r}dr``，``V(r) = Σ_G V(G)e^{iG·r}``。阶段 A 边界同
:mod:`adm.scf.atom_box`（正交胞 + Γ 点 + 串行 threads 轨）。
"""

from __future__ import annotations

import numpy as np

from adm.math.spline import CubicSpline1D

from .atom_box import (
    AtomBox,
    OperatorDescription,
    _session_grid,
    atom_box_apply,
    build_mask,
    calc_mask_values,
)
from .bessel import calc_radial_bessel_transform
from .hamiltonian import hpsi_potential
from .planewave import fft_grid_to_g
from .potential import calc_structure_factor

__all__ = [
    "build_vloc_short_operator",
    "calc_vloc_long_g",
    "hpsi_vloc_range_separated",
    "separate_potential_range",
]

#: 径向表的样条边界条件（与 :mod:`adm.scf.atom_box` 同口径：not-a-knot 复现全体三次多项式）。
_SPLINE_BOUNDARY = "not_a_knot"

#: 径向积分的样条加密倍数（与 :func:`adm.scf.atom_box.build_mask` 的归一化求积同口径）。
_QUADRATURE_REFINE = 16

#: 球贝塞尔变换的分块目标元素数（控制 ``(chunk, dense)`` 中间矩阵的内存峰值）。
_CHUNK_ELEMENTS = 2_000_000


def separate_potential_range(
    vloc_radial: np.ndarray,
    mesh: np.ndarray,
    rc: float,
    eta: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """把径向局域势 ``v_loc(r)`` 分离为短程与长程两部分（Wang mask）。

    ``v_loc_short(r) = v_loc(r)·m(r)``、``v_loc_long(r) = v_loc(r)·(1 − m(r))``，其中
    ``m(r)`` 由 :func:`adm.scf.atom_box.build_mask` 给出（``r > rc`` 严格为 0，故
    ``v_loc_short + v_loc_long = v_loc`` 逐点一致）。

    Args:
        vloc_radial: (mesh_count,) 径向局域势 ``v_loc(r)``（Hartree）。
        mesh: (mesh_count,) 径向网格 ``r``（Bohr；严格递增且 > 0，长度 ≥ 4，见
            :func:`adm.scf.atom_box.build_mask`）。
        rc: 分离半径 ``r_c``（Bohr；推荐取赝核半径）。
        eta: Wang mask ``η = q_c·r_c``（默认 15）。

    Returns:
        ``(vloc_short_radial, vloc_long_radial)``：与 ``mesh`` 同长的 float64 数组；
        ``r > rc`` 处短程严格为 0、长程等于 ``v_loc``。

    Raises:
        ValueError: ``vloc_radial`` 与 ``mesh`` 形状不符（或非一维），或 mask 入参非法
            （见 :func:`adm.scf.atom_box.build_mask`）。
    """
    radial = np.asarray(vloc_radial, dtype=np.float64)
    radii = np.asarray(mesh, dtype=np.float64)
    if radial.ndim != 1 or radial.shape != radii.shape:
        raise ValueError(
            f"vloc_radial 须为一维且与 mesh 同长：收到 {radial.shape} 与 {radii.shape}"
        )
    mask = build_mask(float(eta), float(rc), radii)
    return radial * mask, radial * (1.0 - mask)


def build_vloc_short_operator(
    vloc_short_radial: np.ndarray,
    mesh: np.ndarray,
    boxes: list[AtomBox],
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
) -> OperatorDescription:
    """构造短程 vloc 的 :class:`OperatorDescription`（供 ``atom_box_apply`` 的 l=0 路径消费）。

    径向表到盒格点的采样复用 :func:`adm.scf.atom_box.calc_mask_values`（三次样条插值，
    A1/A2 基础设施），``box_values[0]`` 即各盒格点上的 ``v_loc_short(r)``（``r > box.rc``
    的点取 0）。mask 已折进 ``v_loc_short_radial``（:func:`separate_potential_range` 的
    输出），故 ``apply_mask`` 保持 ``False``，不重复乘。

    Args:
        vloc_short_radial: (mesh_count,) 短程径向势（:func:`separate_potential_range` 的输出）。
        mesh: (mesh_count,) 与该表对应的径向网格（Bohr；建议覆盖整个盒半径，否则表外走
            :class:`adm.math.spline.CubicSpline1D` 的线性外推）。
        boxes: 小盒列表（:func:`adm.scf.atom_box.build_atom_boxes` 的输出；**其 ``rc`` 须等于
            分离半径**，因为 ``v_loc_short`` 的支撑是 ``r ≤ rc``，盒必须罩住全部非零区）。
        mesh_shape: 全局网格形状 ``(nx, ny, nz)``。**必需**：``AtomBox`` 只存 C-order 展平
            下标，无法反解网格形状/格距（同 :func:`adm.scf.atom_box.calc_mask_values` 口径）。
        mesh_spacing: 格距 ``(dx, dy, dz)``（Bohr）。
        cell_lengths: 晶胞长 ``(Lx, Ly, Lz)``（Bohr，正交胞假设）。

    Returns:
        :class:`OperatorDescription`：``l_channels = [0]``、
        ``box_values = {0: (逐盒的 (npts,) 数组, ...)}``、``apply_mask = False``。

    Raises:
        ValueError: ``mesh`` 非严格递增/长度 < 4、``vloc_short_radial`` 与 ``mesh`` 长度不符，
            或盒/网格几何非法（见 :func:`adm.scf.atom_box.calc_mask_values`）。
    """
    sampled = calc_mask_values(
        vloc_short_radial, mesh, boxes, mesh_shape, mesh_spacing, cell_lengths
    )
    return OperatorDescription(l_channels=[0], box_values={0: sampled})


def calc_vloc_long_g(
    vloc_long_radial: np.ndarray,
    mesh: np.ndarray,
    g_magnitude: np.ndarray,
    positions: np.ndarray,
    species_index: np.ndarray,
    volume: float,
    g_cart: np.ndarray,
) -> np.ndarray:
    """长程局域势的倒空间表示 ``V_long(G)``（球傅里叶变换 × 结构因子）。

    .. math::

        V_{\\mathrm{long}}(G) = \\frac{4\\pi}{\\Omega} S(G)
            \\int_0^{r_{\\max}} v_{\\mathrm{long}}(r)\\, j_0(|G|r)\\, r^2\\,dr,
        \\qquad S(G) = \\sum_a e^{-i G\\cdot\\tau_a}

    与 :func:`adm.scf.potential.calc_vloc` 同口径（``4π/Ω`` 因子、``S(G)`` 相位符号、
    ``V(G) = (1/Ω)∫V(r)e^{−iGr}dr``）；``G = 0`` 处 ``j₀(0) = 1``、``S(0) = natom``，自然有限。

    径向积分：把 ``vloc_long_radial`` 用 :class:`adm.math.spline.CubicSpline1D` 插值后按
    :data:`_QUADRATURE_REFINE` 倍加密，再以复合梯形求积（含 ``r = 0`` 端点，其被积函数因
    ``r²`` 因子恒 0）得到含积分权重的被积函数，交给
    :func:`adm.scf.bessel.calc_radial_bessel_transform`（``l = 0``）。表外（``r > mesh[-1]``）
    不积分，故调用方须让 ``mesh`` 覆盖 ``v_long`` 的支撑。

    Args:
        vloc_long_radial: (mesh_count,) 长程径向势（:func:`separate_potential_range` 的输出）。
        mesh: (mesh_count,) 径向网格（Bohr；严格递增、长度 ≥ 4）。
        g_magnitude: (ng,) ``|G|``（Bohr⁻¹；``j₀`` 自变量，按卡面语义）。
        positions: (natom, 3) 原子位置（Bohr）。
        species_index: (natom,) 每原子物种号（单一共享径向表下不区分物种，仅作形状/取值校验）。
        volume: 晶胞体积（Bohr³，须为正）。
        g_cart: (ng, 3) 倒格矢（Bohr⁻¹）。**必需**：结构因子 ``S(G) = Σ_a e^{−i G·τ_a}``
            需要三维矢量 ``G``，仅给 ``|G|`` 数学上无法确定相位（卡面签名缺此项）。

    Returns:
        (ng,) complex128 的 ``V_long(G)``。

    Raises:
        ValueError: 形状不符/非有限、``mesh`` 非严格递增或长度 < 4、``volume ≤ 0``、
            ``species_index`` 非整数或含负值。
    """
    radial = np.asarray(vloc_long_radial, dtype=np.float64)
    nodes = np.asarray(mesh, dtype=np.float64)
    if radial.ndim != 1 or radial.shape != nodes.shape:
        raise ValueError(
            f"vloc_long_radial 须为一维且与 mesh 同长：收到 {radial.shape} 与 {nodes.shape}"
        )
    if nodes.size < 4 or not np.all(np.diff(nodes) > 0.0) or float(nodes[0]) <= 0.0:
        raise ValueError("mesh 须严格递增、全为正值且长度 ≥ 4（三次样条求积需要）")
    magnitudes = np.asarray(g_magnitude, dtype=np.float64).reshape(-1)
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.shape != (magnitudes.size, 3):
        raise ValueError(
            f"g_cart 须为 (ng, 3) = ({magnitudes.size}, 3)，收到 {vectors.shape}"
        )
    if not np.all(np.isfinite(magnitudes)) or not np.all(np.isfinite(vectors)):
        raise ValueError("g_magnitude/g_cart 含非有限值")
    if np.any(magnitudes < 0.0):
        raise ValueError("g_magnitude 须非负（|G|）")
    sites = np.asarray(positions, dtype=np.float64)
    if sites.ndim != 2 or sites.shape[1] != 3:
        raise ValueError(f"positions 须为 (natom, 3)，收到 {sites.shape}")
    species = np.asarray(species_index).reshape(-1)
    if species.size != sites.shape[0]:
        raise ValueError(f"species_index 长度 {species.size} != natom {sites.shape[0]}")
    if species.size and (np.any(species < 0) or np.any(species != np.floor(species))):
        raise ValueError("species_index 须为非负整数")
    omega = float(volume)
    if not omega > 0.0:
        raise ValueError(f"volume 须为正（Bohr³），收到 {volume}")

    dense, source = _radial_integrand(radial, nodes)
    chunk = max(1, _CHUNK_ELEMENTS // source.size)
    form_factor = calc_radial_bessel_transform(source, dense, 0, magnitudes, chunk=chunk)
    structure = calc_structure_factor(vectors, sites)
    return (4.0 * np.pi / omega) * form_factor * structure


def hpsi_vloc_range_separated(
    wfn_g: np.ndarray,
    vloc_short_op: OperatorDescription,
    vloc_long_g: np.ndarray,
    boxes: list[AtomBox],
    session: object,
) -> np.ndarray:
    """范围分离的局域势作用：短程走小盒实空间路径，长程走倒空间 FFT 路径。

    数据流（两项都在 G 表象相加）：

    1. **短程**：``atom_box_apply(vloc_short_op, boxes, wfn_g, session)['local_field']``
       给出全局 C-order 实空间场 ``V_short(r)·ψ(r)``（盒外为 0）→
       :func:`adm.scf.planewave.fft_grid_to_g` → 取球内下标
       ``session.map_wave(0).g_index_glb``；
    2. **长程**：把 ``vloc_long_g`` 放到完整 FFT 网格（球内分量 scatter、球外补零；若调用方
       直接给 ``(npt,)`` 全网格势则原样使用）→ 复用
       :func:`adm.scf.hamiltonian.hpsi_potential`（倒空间 FFT 实空间乘，即
       ``V(G_i − G_j)·ψ_j``）→ 球内结果；
    3. 两项相加返回。

    Args:
        wfn_g: (nbands, ng) 或 (ng,) 球内 G 系数（阶段 A 仅 Γ 点 / 正交胞）。
        vloc_short_op: 短程算子（:func:`build_vloc_short_operator` 的输出；须为
            ``l_channels = [0]`` 的局域乘路径）。
        vloc_long_g: (ng,) 球内 ``V_long(G)``（球外视为 0）或 (npt,) 完整 FFT 网格
            ``V_long(G)``（与 :func:`adm.scf.potential.calc_vloc` 同口径）。前者只有在
            ``V_long`` 的高 G 尾巴可忽略时才与原始路径逐值等价，见模块 docstring。
        boxes: 小盒列表（``atom_box_apply`` 的盒序）。
        session: ``adm.session.Session``（阶段 A 仅串行 threads 轨；用到的面同
            :func:`adm.scf.atom_box.atom_box_apply` 加上 :func:`adm.scf.hamiltonian.hpsi_potential`
            的球内下标行序）。

    Returns:
        与 ``wfn_g`` 同形（批量 ``(nbands, ng)``；一维入参 squeeze 回 ``(ng,)``）的
        vloc 贡献（Hartree）。

    Raises:
        ValueError: ``wfn_g`` 维度/球内分量数不符、``vloc_short_op`` 非 ``l_channels=[0]``、
            ``vloc_long_g`` 长度既非 ``ng`` 也非 ``npt``，或 session 网格非法（非正交胞）。
    """
    band = np.asarray(wfn_g)
    if band.ndim == 1:
        batch = band[np.newaxis, :]
        single = True
    elif band.ndim == 2:
        batch, single = band, False
    else:
        raise ValueError(f"wfn_g 须为 (nbands, ng) 或 (ng,)，收到 {band.shape}")
    channels = [int(value) for value in vloc_short_op.l_channels]
    if channels != [0]:
        raise ValueError(f"短程算子须为 l_channels=[0] 的局域乘路径，收到 {channels}")

    shape, _spacing, _lengths = _session_grid(session)
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    if batch.shape[1] != rows.size:
        raise ValueError(f"wfn_g 球内分量数 {batch.shape[1]} != session Γ 球行数 {rows.size}")
    npt = int(np.prod(shape))

    short_field = atom_box_apply(vloc_short_op, boxes, batch, session)["local_field"]
    short_g = fft_grid_to_g(short_field, shape)[:, rows]

    long_values = np.asarray(vloc_long_g)
    if long_values.ndim != 1:
        raise ValueError(f"vloc_long_g 须为一维，收到 {long_values.shape}")
    if long_values.size == rows.size:
        long_full = np.zeros(npt, dtype=np.complex128)
        long_full[rows] = long_values
    elif long_values.size == npt:
        long_full = long_values
    else:
        raise ValueError(
            f"vloc_long_g 长度 {long_values.size} 须等于球内分量数 {rows.size} "
            f"或全网格点数 {npt}"
        )
    long_g = hpsi_potential(batch, long_full, rows, shape)
    result = short_g + long_g
    return result[0] if single else result


def _radial_integrand(
    radial: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """加密积分网格 ``dense`` 与 ``v(r) r² × 梯形权重``（含 ``r = 0`` 端点）。

    样条插值后按 :data:`_QUADRATURE_REFINE` 倍加密（见 :func:`calc_vloc_long_g`）；
    返回 ``(dense, integrand)``，``integrand`` 与 ``dense`` 同长，供
    :func:`adm.scf.bessel.calc_radial_bessel_transform` 消费。
    """
    spline = CubicSpline1D(nodes, radial, boundary=_SPLINE_BOUNDARY)
    dense = np.linspace(0.0, float(nodes[-1]), _QUADRATURE_REFINE * nodes.size)
    values = spline.evaluate(dense)
    steps = np.diff(dense)
    weights = np.zeros_like(dense)
    weights[:-1] += 0.5 * steps
    weights[1:] += 0.5 * steps
    return dense, values * dense * dense * weights
