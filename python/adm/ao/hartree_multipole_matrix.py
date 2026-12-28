"""H2 多极 Hartree 紧支撑共动默认点集、矩阵块/多 k 组装与链式能量/力原语（ADR-0089 增补 B1 §4/§7）。

空间 / 布局 / 单位 / 符号约定（本模块公开面唯一权威）：
- 坐标：绝对笛卡尔 Bohr；``positions`` ``(natom,3)``、``points`` ``(npts,3)``；
  ``lattice`` ``(3,3)`` 行晶格矢量 ``a_i``（Bohr），``Ω = |det(lattice)|``（Bohr³），
  倒格矢 ``recip = 2π·inv(lattice).T``（Bohr⁻¹），``G = k @ recip``。
- 点权 ``point_weights`` 单位 Bohr³（已含体积元 ``r²``，消费方不再乘 ``r²``）；
  场 ``V_H`` 单位 Ha；矩阵块 Ha；能量 Ha；链式力 Ha/Bohr。
- 实空间块键 ``(atom_i, atom_j, (R1,R2,R3))``；``fold_to_k`` 相位规范
  ``M(k) = Σ_R e^{+ik·R} M(R)``，``k`` 为笛卡尔 Bohr⁻¹。
- 链式能量—力在**实验室固定积分测度** ``(points, point_weights)`` 下配对：
  ``E_H = 0.5∫ n V_H``，中心差分 ``∂E_H/∂s ≈ (E(s+h)-E(s-h))/(2h)`` 与
  ``F_a = -∂E_H/∂τ_a = -Σ_g W_g V_H(x_g) ∂n(x_g)/∂τ_a`` 符号一致；
  由自伴性 ``0.5(∫ V_H ∂n + ∫ n ∂V_H) = ∫ V_H ∂n``，链式力**不乘 1/2**。
- 精度承诺覆盖矩阵元/能量/力；逐点近核 ``V_H`` 残差可达 ``1e-3–1e-2 Ha``，禁宣传逐点 ``<1e-5 Ha``。
"""

from __future__ import annotations

import numpy as np

from ._hartree_multipole_tables import (
    home_partition,
    read_free_density,
    rho_free_of_r,
)
from .point_quadrature import integrate_field_matrix_blocks
from .blocks import fold_to_k
from adm.scf.quadrature import build_lebedev_grid

PI = 3.14159265358979323846


def _require_positive_int(name: str, value: object) -> int:
    """正整数硬校验（拒 bool 与浮点）。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} 必须为正整数，收到 {value!r}")
    return int(value)


def _validated_geometry(
    positions: object, lattice: object, r0_c: float, r1_c: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """校验原子位置、晶格与过渡窗，返回 ``(positions, lattice, omega)``。"""
    coords = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(lattice, dtype=np.float64)
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or coords.shape[0] < 1
        or not np.all(np.isfinite(coords))
    ):
        raise ValueError("positions 必须为有限 (natom, 3) 数组（Bohr），且 natom >= 1")
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        raise ValueError("lattice 必须为有限 (3, 3) 行晶格矢量数组（Bohr）")
    omega = abs(float(np.linalg.det(cell)))
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError("lattice 奇异或体积 Ω <= 0")
    if not np.isfinite(r0_c) or not np.isfinite(r1_c) or not (0.0 < r0_c < r1_c):
        raise ValueError(f"必须满足 0 < r0_c < r1_c，收到 ({r0_c!r}, {r1_c!r})")
    return np.ascontiguousarray(coords), np.ascontiguousarray(cell), omega


def build_compact_co_moving_quadrature(
    positions: object,
    lattice: object,
    free_mesh_r: object,
    free_rhoatom: object,
    *,
    r0_c: float = 5.5,
    r1_c: float = 7.0,
    radial_order: int = 48,
    angular_order: int = 59,
    L_c: int = 2,
    min_denom_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """紧支撑 W1 单镜像 home 球共动默认点集（B1 §4，纯 Python，不依赖 Session/_core）。

    ``points`` ``(natom·n_r·n_ang, 3)`` Bohr 与 ``point_weights`` ``(N,)`` Bohr³ 按原子顺序
    拼接；点权已含径向体积元 ``r²`` 与紧支撑 W1 划分单 home 中心 ``(b,0)`` 的归一权
    ``p_{(b,0)}``，消费方**不再乘 ``r²``**。紧支撑严格在 ``r1_c`` 外为零（余弦窗 ``c_cut``
    乘自由体密度 ``rho_free``），恒等式 ``∫_cell F = Σ_b ∫ F p_{(b,0)}`` 无尾部截断；
    与 H1 碎片投影共用 :func:`adm.ao._hartree_multipole_tables.home_partition` 与
    :func:`adm.ao._hartree_multipole_tables.read_free_density` / ``rho_free_of_r``（机制 G 单实现）。
    本函数返回裸 ``(points, weights, info)``，它**不是** ``AoCoMovingPointSet`` 对象也不是
    Becke 权，故独立成函数；``(points, weights)`` 可直接喂 :func:`assemble_hartree_multipole_blocks`
    与 :func:`adm.ao.point_quadrature.integrate_field_matrix_blocks`（Hartree 与 ``vloc`` 默认共用）。

    B1 默认档 ``(r0_c, r1_c, radial_order, angular_order) = (5.5, 7.0, 48, 59)`` 在 2 原子 FCC Si
    上实测体积相对误差 ``~4.05e-6``、电子数相对误差 ``~1.02e-5``（默认 ``1e-5`` 电子口径来自
    B1 §4 用户裁决，**不是** ``<1e-6``；如需 ``<1e-6`` 精度请显式传更大 ``radial_order``/
    ``angular_order`` 或更宽过渡窗）；``N_pts ≈ 11.5 万`` 在 AO-P03 默认 400 MB LRU 缓存预算内、
    回积墙钟约 4–5 s（避免 26 万点以上的缓存悬崖）。

    Args:
        positions: ``(natom, 3)`` 绝对笛卡尔原子位置（Bohr）。
        lattice: ``(3, 3)`` 行晶格矢量（Bohr）。
        free_mesh_r / free_rhoatom: UPF 约定自由原子径向网格（Bohr）与 ``4πr²ρ``。
        r0_c / r1_c: 紧支撑余弦窗内/外半径（Bohr，``0 < r0_c < r1_c``）。
        radial_order / angular_order: GL 径向前向阶数 / Lebedev 角向阶数。
        L_c: W1 镜像划分盒半径（由 ``home_partition`` 做外盒几何覆盖自检）。
        min_denom_tol: 划分分母最小值容差，低于此值抛 ``ValueError``。

    Returns:
        ``(points, weights, info)``；``info`` 含 ``n_points``、``sum_weights``、``omega``、
        ``sum_weights_rel_err``、``min_denom``、``L_c``、``r0_c``、``r1_c``、
        ``radial_order``、``angular_order``。
    """
    coords, cell, omega = _validated_geometry(positions, lattice, r0_c, r1_c)
    n_r = _require_positive_int("radial_order", radial_order)
    n_ang = _require_positive_int("angular_order", angular_order)
    box = _require_positive_int("L_c", L_c)
    if not np.isfinite(min_denom_tol) or float(min_denom_tol) <= 0.0:
        raise ValueError(f"min_denom_tol 必须为正有限数，收到 {min_denom_tol!r}")
    free = read_free_density(free_mesh_r, free_rhoatom)

    def rho_free(radii: np.ndarray) -> np.ndarray:
        return rho_free_of_r(free, radii)

    t_nodes, wt = np.polynomial.legendre.leggauss(n_r)
    r_nodes = 0.5 * float(r1_c) * (t_nodes + 1.0)
    w_r_vol = 0.5 * float(r1_c) * wt * r_nodes * r_nodes
    dirs, w_ang = build_lebedev_grid(n_ang)
    if abs(float(w_ang.sum()) - 4.0 * PI) >= 1e-12:
        raise ValueError("Lebedev 角向权重和 != 4π（quadrature 模块契约破坏）")
    rel = (r_nodes[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    local_vol_weights = (w_r_vol[:, None] * w_ang[None, :]).ravel()

    point_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    min_denom = float("inf")
    max_dev = 0.0
    for atom in range(coords.shape[0]):
        points_b = np.ascontiguousarray(coords[atom][None, :] + rel)
        p_home, pinfo = home_partition(
            points_b, coords, cell, float(r0_c), float(r1_c), box, rho_free
        )
        p_b = p_home[:, atom]
        min_denom = min(min_denom, float(pinfo["min_denom"]))
        max_dev = max(max_dev, float(pinfo["sum_p_max_dev"]))
        point_parts.append(points_b)
        weight_parts.append(local_vol_weights * p_b)
    if min_denom < float(min_denom_tol):
        raise ValueError(
            f"W1 划分 min_denom={min_denom:.6g} < min_denom_tol={min_denom_tol:.6g}："
            "请调整 r0_c/r1_c 或 L_c"
        )
    points = np.ascontiguousarray(np.concatenate(point_parts, axis=0))
    weights = np.ascontiguousarray(np.concatenate(weight_parts, axis=0))
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("生成的点权含 NaN/Inf 或负值")
    sum_weights = float(np.sum(weights))
    info = {
        "n_points": int(weights.shape[0]),
        "sum_weights": sum_weights,
        "omega": float(omega),
        "sum_weights_rel_err": (sum_weights - float(omega)) / float(omega),
        "min_denom": min_denom,
        "sum_p_max_dev": max_dev,
        "L_c": box,
        "r0_c": float(r0_c),
        "r1_c": float(r1_c),
        "radial_order": n_r,
        "angular_order": n_ang,
    }
    return points, weights, info


def assemble_hartree_multipole_blocks(
    session: object,
    points: object,
    point_weights: object,
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: object,
    lattice: object,
    offsets_R: np.ndarray,
    *,
    block_keys: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    hermitian_pair: bool = True,
    chunk_size: int = 1024,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """实空间 Hartree 矩阵块 ``H_H(R)``（Ha）：一次点场 + 公开 AO-P03 回积。

    ``points`` ``(npts,3)`` Bohr 与 ``point_weights`` ``(npts,)`` Bohr³ 为**显式必传**
    数据面（B1 §4 默认共用＋显式点集双层契约）：``(points, point_weights)`` 不暗建、
    不暗改，agent 可直接喂 :func:`build_compact_co_moving_quadrature` 的输出或任意自定义点集。
    先薄调 :func:`adm.ao.hartree_multipole.eval_hartree_multipole_on_points` 得 ``v_total``（Ha），
    再薄调公开 :func:`adm.ao.point_quadrature.integrate_field_matrix_blocks`。
    块键 ``(atom_i, atom_j, (R1,R2,R3))``；交 :func:`adm.ao.blocks.fold_to_k` 后相位
    ``M(k)=Σ_R e^{+ik·R}M(R)``。非法 ``points``/``point_weights`` 抛 ``ValueError``。
    """
    from .hartree_multipole import eval_hartree_multipole_on_points  # noqa: PLC0415

    field = eval_hartree_multipole_on_points(session, points, chunk_size=chunk_size)["v_total"]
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
        hermitian_pair=hermitian_pair,
    )


def assemble_hartree_multipole_k_blocks(
    session: object,
    k_points: object,
    points: object,
    point_weights: object,
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: object,
    lattice: object,
    offsets_R: np.ndarray,
    *,
    block_keys: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    hermitian_pair: bool = True,
    chunk_size: int = 1024,
) -> dict[tuple[float, float, float], object]:
    """多 k 点 Hartree CSR 矩阵：只算一次 ``V_H`` 点场与 ``H(R)`` 块，再逐 k ``fold_to_k``。

    禁止按 k 点重算点场或 R 块；返回 ``{k_tuple: AoCsrMatrix}``，键为笛卡尔 ``k``
    （Bohr⁻¹）三元组。``points``/``point_weights`` 语义与
    :func:`assemble_hartree_multipole_blocks` 一致（显式必传）。
    """
    k_array = np.asarray(k_points, dtype=np.float64)
    if k_array.ndim != 2 or k_array.shape[1] != 3 or not np.all(np.isfinite(k_array)):
        raise ValueError("k_points 必须为有限 (n_k, 3) 笛卡尔数组（Bohr⁻¹）")
    blocks = assemble_hartree_multipole_blocks(
        session,
        points,
        point_weights,
        bases,
        atom_basis,
        positions,
        lattice,
        offsets_R,
        block_keys=block_keys,
        hermitian_pair=hermitian_pair,
        chunk_size=chunk_size,
    )
    wrapped = {"hartree": blocks}
    output: dict[tuple[float, float, float], object] = {}
    for k_point in k_array:
        key = tuple(float(value) for value in k_point)
        output[key] = fold_to_k(wrapped, lattice, k_point, bases, atom_basis)["hartree"]
    return output


def calc_hartree_chain_energy(
    point_weights: object, density_values: object, v_h_values: object
) -> float:
    """固定积分测度下的 Hartree 能量 ``E_H = 0.5∫ n V_H``（Ha）。

    三入参均为 ``(npts,)`` 有限数组：``point_weights`` Bohr³、``density_values`` Bohr⁻³、
    ``v_h_values`` Ha。中心差分约定：对密度源参数 ``s``（如原子位置 ``τ_a``）固定
    ``(points, point_weights)`` 取 ``E_H(s±h)``，则 ``∂E_H/∂s ≈ (E_H(s+h)-E_H(s-h))/(2h)``
    与 :func:`calc_hartree_chain_force` 的 ``F_a = -∂E_H/∂τ_a`` 符号配对；无额外 ``1/2``
    由自伴性与 ``∂n/∂τ_a`` 契约承担。
    """
    weights = np.asarray(point_weights, dtype=np.float64)
    density = np.asarray(density_values, dtype=np.float64)
    potential = np.asarray(v_h_values, dtype=np.float64)
    if (
        weights.ndim != 1
        or density.shape != weights.shape
        or potential.shape != weights.shape
        or not np.all(np.isfinite(weights))
        or not np.all(np.isfinite(density))
        or not np.all(np.isfinite(potential))
    ):
        raise ValueError("point_weights / density_values / v_h_values 必须同 shape (npts,) 且有限")
    return 0.5 * float(np.sum(weights * density * potential))


def calc_hartree_chain_force(
    point_weights: object, v_h_values: object, dn_dtau: object
) -> np.ndarray:
    """实验室固定点权下的链式 Hartree 力 ``F_a = -Σ_g W_g V_H(x_g) ∂n(x_g)/∂τ_a``（Ha/Bohr）。

    ``dn_dtau`` ``(npts, natom, 3)`` 为逐原子位置偏导 ``∂n(r_g)/∂τ_a``（Bohr⁻⁴，
    **不是**总空间梯度 ``∇_r n``；仅单原子球或刚体平移时等价，多原子下由调用方用固定
    ``d_blocks`` 扰动 ``positions[a]`` 或解析 ``∂n/∂τ`` 获取）。公式严格
    ``-np.einsum("g,agk->ak", w*v, dn)``，**不乘 1/2**（自伴性
    ``0.5(∫ V_H ∂n + ∫ n ∂V_H) = ∫ V_H ∂n``）。与 :func:`calc_hartree_chain_energy`
    在同一点权下中心差分符号配对。
    """
    weights = np.asarray(point_weights, dtype=np.float64)
    potential = np.asarray(v_h_values, dtype=np.float64)
    derivative = np.asarray(dn_dtau, dtype=np.float64)
    if (
        weights.ndim != 1
        or potential.shape != weights.shape
        or derivative.ndim != 3
        or derivative.shape[0] != weights.shape[0]
        or derivative.shape[2] != 3
        or derivative.shape[1] < 1
        or not np.all(np.isfinite(weights))
        or not np.all(np.isfinite(potential))
        or not np.all(np.isfinite(derivative))
    ):
        raise ValueError(
            "point_weights / v_h_values 须为 (npts,)，dn_dtau 须为 (npts, natom, 3)，且全部有限"
        )
    # 入参布局 (npts, natom, 3) 转置到 einsum 契约 (natom, npts, 3)；无 1/2、负号保留。
    transposed = np.ascontiguousarray(np.transpose(derivative, (1, 0, 2)))
    return -np.einsum("g,agk->ak", weights * potential, transposed)
