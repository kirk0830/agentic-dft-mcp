"""AO 局域赝势点值与势矩阵块薄组合（消费 U1 统一 ``vloc_lr`` 链与 AO-P03 统一回积）。

**一句话**：本模块**不另写**范围分离、G 级数求值或矩阵元回积核，只把既有公开原语按
同一 ``v_sr`` / ``method`` 源串起来：

    V_tot(r_g) = V_SR^{real-space}(r_g) + V_LR^{G-series}(r_g)
    V_LR(G) = vloc_lr_g[G]  （U1 统一链驻留表，density 倒空间行序）
    V_SR(r_g) = session.eval_vloc_sr_on_points(r_g)  （吃同一张 ``v_sr`` 径向表）
    H_{μν}(R) = Σ_g w_g · V_tot(r_g) · φ_μ^{(0)}(r_g)* · φ_ν^{(R)}(r_g)

空间 / 布局 / 单位契约（显式，无暗乘）：
- ``points`` (npts, 3) float64 绝对笛卡尔坐标（Bohr）；``point_weights`` (npts,) 为调用方
  显式给出的求积权重（Bohr³，已含 ``r²``，如 ``w_base·p_A``），本组合不暗乘体积或 ``r²``。
- ``vloc_lr_g`` 为 density 倒空间行序（长度 ``n_g = len(rows)``，``rows = density_g_rows``）；
  对齐的真实倒格矢 ``g_cart = scatter_rows(triples @ reciprocal, rows, npt)[rows]``（Bohr⁻¹，
  不含 ``2π``），与 ``vloc_lr_g`` 逐行对齐；``eval_g_field_on_points`` 用
  ``prefactor=1.0``（U1 系数口径 ``V(G)=(1/Ω)∫V e^{−iG·r}d³r``）。
- ``g_cut_bohr_inv`` 显式单位 Bohr⁻¹；``None`` 表示用驻留 ``vloc_lr_g`` 全部行。G=0 行默认
  包含（其值为空间常数，只平移势能零点，对原子位置导数/力零贡献；可用 ``g_cut_bohr_inv``
  截断但不能去掉 G=0 行）。
- 矩阵元块单位 Ha，键 ``(atom_i, atom_j, offset_tuple)``；``fold_to_k`` 折叠约定
  ``M(k) = Σ_R e^{+ik·R} M(R)``（与 ``adm.ao.blocks.fold_to_k`` 同构）。
- 本组合只给电子感受到的局域赝势场/矩阵；**不含**离子-离子 Ewald 项 ``calc_vnn``，不虚报
  总能完备。Ewald 由上层能量 driver 按 ADR-0073 D4 组装。

显式数据面（ADR-0056）：``initialize=False`` 直接消费驻留 ``vloc_lr_g`` 与同源 ``v_sr`` 表，
agent 经 ``push_field`` / ``push_vloc_lr_g`` 改写驻留场后喂回立即生效；``initialize=True``
透传参数给 U1 ``init_vloc_lr_g``，同 key 跳过重算（``build_count`` 不增）。
"""

from __future__ import annotations

import numpy as np

from adm.ao.blocks import fold_to_k
from adm.ao.point_quadrature import integrate_field_matrix_blocks
from adm.scf import eval_g_field_on_points
from adm.session import density_g_rows, init_vloc_lr_g, scatter_rows
from adm.session._vloc_lr import require_vloc_lr_g

__all__ = [
    "eval_vloc_on_points",
    "assemble_vloc_matrix_blocks",
    "assemble_vloc_k_blocks",
]


def _aligned_g_cart(session: object) -> np.ndarray:
    """返回与驻留 ``vloc_lr_g`` 逐行对齐的倒格矢 ``(n_g, 3)``（Bohr⁻¹，无 ``2π``）。

    经公开 ``density_g_rows`` / ``scatter_rows`` 桥把 ``map_density().g_miller_index`` 与
    ``session.reciprocal()`` 摆到 density 倒空间行序，禁止把 C-order 全网格行直接配错 G 矢量。
    """
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    return np.asarray(scatter_rows(triples @ reciprocal, rows, npt)[rows], dtype=np.float64)


def eval_vloc_on_points(
    session: object,
    points: np.ndarray,
    *,
    method: str | None = None,
    beta_er: float = 0.5,
    rmax_sr: float = 20.0,
    tol_sr_boundary: float = 1e-7,
    tol_mask_boundary: float = 1e-3,
    sr_dr: float = 0.02,
    eta: float | None = None,
    mask_rc: float | None = None,
    g_cut_bohr_inv: float | None = None,
    chunk_size: int = 512,
    initialize: bool = True,
    species_bag: object = None,
) -> dict:
    """在任意点集上求总局域赝势 ``V_tot(r_g) = V_SR(r_g) + V_LR(r_g)``（Ha）。

    ``V_SR`` 与 ``V_LR`` 两部分严格来自 U1 同一 ``v_sr`` / ``method`` 源；``method=None``
    走默认 ``"erf"``（ADR-0087 增补 A4，PW 与 AO 默认同为 ``"erf"``；``"mask"`` 保留为显式
    可选值，非盒默认 ``eta=15``、``mask_rc=4`` Bohr 与卡面一致）。``eta`` / ``mask_rc`` 为
    ``None`` 时由 U1 按盒声明/非盒缺省解析（不覆盖盒 S1 参数）；``tol_mask_boundary`` 取 U1
    实测校准默认 ``1e-3`` Ha。

    Args:
        session: 满足 U1 非盒最小前置（或 AO driver 既定前置）的 Session。
        points: (npts, 3) float64 绝对笛卡尔点（Bohr），有限。
        method: ``"mask"`` / ``"erf"`` / ``"erfc"`` / ``None``，透传 U1。
        g_cut_bohr_inv: 长程 ``|G|`` 截断（Bohr⁻¹，显式单位；含 G=0 行）；``None`` 用全行。
        chunk_size: 传给 ``eval_g_field_on_points`` 的点分块大小。
        initialize: ``True`` 调 U1 ``init_vloc_lr_g``（同 key 复用不重建）；``False``
            直接消费已驻留表（供 ``push_field`` 干预后喂回）。
        species_bag: 可选逐物种 UPF 袋，仅 ``initialize=True`` 时透传 U1（非盒最小前置用）。

    Returns:
        ``{"v_total", "v_sr", "v_lr", "g_cut_bohr_inv", "n_g_lr", "method"}``；
        ``v_*`` 为 (npts,) float64 Ha；``g_cut_bohr_inv`` 为 ``float | None``；``n_g_lr`` 为
        实际参与长程级数的 G 行数；``method`` 为 U1 descriptor 的规范方法名。

    Raises:
        ValueError: ``points`` 形状/有限性或 ``g_cut_bohr_inv`` 非法；U1 前置未就绪的
            可恢复错误原样上抛，不吞错、不崩进程。
    """
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"points 须为有限 (n_pts, 3) float64 数组（Bohr），收到形状 {coords.shape}")
    if g_cut_bohr_inv is not None:
        cutoff = float(g_cut_bohr_inv)
        if not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError(f"g_cut_bohr_inv 须为有限正数（Bohr⁻¹），收到 {g_cut_bohr_inv!r}")
    else:
        cutoff = None

    if initialize:
        init_vloc_lr_g(
            session,
            method,
            beta_er=beta_er,
            rmax_sr=rmax_sr,
            tol_sr_boundary=tol_sr_boundary,
            tol_mask_boundary=tol_mask_boundary,
            sr_dr=sr_dr,
            eta=eta,
            mask_rc=mask_rc,
            species_bag=species_bag,
        )
    descriptor = require_vloc_lr_g(session)
    field_g = np.asarray(session.vloc_lr_g(), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    g_cart = _aligned_g_cart(session)
    if g_cart.shape[0] != field_g.size:
        raise ValueError(
            f"vloc_lr_g 行长 {field_g.size} != 对齐倒格矢行数 {g_cart.shape[0]}（G 行映射不一致）"
        )
    if cutoff is not None:
        selected = np.linalg.norm(g_cart, axis=1) <= cutoff
        g_cart, field_g = g_cart[selected], field_g[selected]
    v_sr = np.asarray(session.eval_vloc_sr_on_points(coords), dtype=np.float64)  # type: ignore[attr-defined]
    v_lr = np.asarray(
        eval_g_field_on_points(
            g_cart, field_g, coords, prefactor=1.0, take_real=True, chunk_size=chunk_size
        ),
        dtype=np.float64,
    )
    return {
        "v_total": v_sr + v_lr,
        "v_sr": v_sr,
        "v_lr": v_lr,
        "g_cut_bohr_inv": cutoff,
        "n_g_lr": int(g_cart.shape[0]),
        "method": str(descriptor["method"]),
    }


def assemble_vloc_matrix_blocks(
    session: object,
    points: np.ndarray,
    point_weights: np.ndarray,
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    offsets_R: np.ndarray,
    *,
    block_keys: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    **vloc_kwargs: object,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """组装 AO 局域势实空间矩阵块 ``H_{μν}(R)``（Ha），只调本模块点势 + AO-P03 回积。

    ``points`` 与 ``point_weights`` 同序（Bohr / Bohr³）；``vloc_kwargs`` 透传
    :func:`eval_vloc_on_points`。返回块键 ``(atom_i, atom_j, offset_tuple)``，可直接交
    :func:`adm.ao.blocks.fold_to_k`（需套算符名字典）。
    """
    field = eval_vloc_on_points(session, points, **vloc_kwargs)["v_total"]
    return integrate_field_matrix_blocks(
        field,
        point_weights,
        bases,
        atom_basis,
        positions,
        lattice,
        offsets_R,
        block_keys,
        points=points,
    )


def assemble_vloc_k_blocks(
    session: object,
    k_points: np.ndarray,
    points: np.ndarray,
    point_weights: np.ndarray,
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    offsets_R: np.ndarray,
    *,
    block_keys: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    **vloc_kwargs: object,
) -> dict[tuple[float, ...], object]:
    """多 k 点局域势 CSR 矩阵：一次算 ``V_tot(r_g)``，再逐 k 点 ``fold_to_k``。

    禁止每个 k 点重算 ``vloc_lr`` 或 ``V(r_g)``；返回 ``{k_tuple: AoCsrMatrix}``，键为
    ``(kx, ky, kz)``（Bohr⁻¹），矩阵序同 ``calc_system_layout``。
    """
    blocks = assemble_vloc_matrix_blocks(
        session,
        points,
        point_weights,
        bases,
        atom_basis,
        positions,
        lattice,
        offsets_R,
        block_keys=block_keys,
        **vloc_kwargs,
    )
    wrapped = {"vloc": blocks}
    output: dict[tuple[float, ...], object] = {}
    for k_point in np.asarray(k_points, dtype=np.float64).reshape(-1, 3):
        key = tuple(float(value) for value in k_point)
        output[key] = fold_to_k(wrapped, lattice, k_point, bases, atom_basis)["vloc"]
    return output
