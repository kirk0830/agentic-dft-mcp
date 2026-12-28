"""周期 Hartree 多极 Ewald 建表原语与点场原语（H1；ADR-0089 增补 B1 §2/§3/§5/§7）。

**一句话**：``init_hartree_multipole`` 用自由原子密度差 ``δn = n_val − n_free^lat`` 的紧支撑
W1 碎片多极＋自由原子基线（同核 Ewald 分裂），把短程样条表与长程 G 场系数驻留进 session；
``eval_hartree_multipole_on_points`` **只消费驻留表**，在任意点集上产出
``v_total = v_sr + v_lr``（单位 Ha）。

空间 / 布局 / 单位 / 缩放约定（模块唯一权威；建表细则见 :mod:`adm.ao._hartree_multipole_tables`）：
- 坐标绝对笛卡尔 Bohr；``positions`` ``(natom, 3)``；``lattice`` ``(3, 3)`` 行晶格矢量（Bohr）；
  ``Ω = |det(lattice)|``（Bohr³）；``recip = 2π·inv(lattice).T``（行 ``b_j``，``a_i·b_j = 2πδ_ij``）。
- 点场 ``v_*`` ``(npts,)`` float64 Ha；矩阵块单位 Ha；径向权 ``w_r_vol`` 已含 ``r²``。
- 长程点值一律薄调公开 :func:`adm.scf.eval_g_field_on_points`（``prefactor=1.0``、``take_real``）；
  驻留 ``vg_lr`` / ``vg_base`` 已含 ``4π/(Ω G²)``（经 ``calc_vhartree``，G=0 置零）与 Ewald 阻尼
  ``exp(−G²/(4β²))``；G 球 ``g_lr`` / ``g_base`` 不含 ``G = 0``（闭球含 ±G 对称对）。
- 短程核唯一生产路径 = C++ ``adm._core.binding.calc_hartree_multipole_sr``（多极与基线两模式同核）；
  通道序 ``l = 0..l_max`` 外层、``m = −l..l`` 内层；三次样条系数降幂 Horner。
- ``G = 0`` 背景常数 ``c_bg = −π Q_cell/(β² Ω)``：多极 ``c_bg_multipole`` 与基线 ``c_bg_base``
  只在 ``v_sr`` 上加一次（禁加进每中心径向表）。
- 返回分解（写死契约）：``v_sr_multipole`` = C++ 多极短程纯样条求和（**不含 c_bg**）；
  ``v_sr_free`` = C++ 基线短程纯样条求和（**不含 c_bg**）；``v_sr = v_sr_multipole + v_sr_free +
  c_bg_multipole + c_bg_base``；``v_lr = v_lr_multipole + v_lr_free``；``v_total = v_sr + v_lr``。
- **精度承诺边界（如实披露）**：v1 承诺只覆盖矩阵元 / 能量 / 链式力；逐点 ``V_H`` 在近核区残差
  可达 ``1e-3–1e-2 Ha`` 量级（Phase 0 实测 64³ 网格最大点值差 ``8.89e-3 Ha``），
  **禁声称逐点 ``< 1e-5 Ha``**。本原语只给电子密度间的 Hartree 势，不含离子-离子 Ewald
  （交 ``calc_vnn``）。
"""

from __future__ import annotations

import hashlib
import json
import uuid

import numpy as np

from adm.scf.quadrature import build_lebedev_grid

from . import _hartree_multipole_tables as tables

#: 公开方法名（descriptor ``method`` 与 eval 返回值固定口径）。
METHOD = "multipole_ewald_delta_n"
#: 驻留字段名（供 ``inspect_hartree_multipole`` 白名单与 eval 消费对齐）。
FIELD_VSR_COEFFS = "vsr_coeffs"
FIELD_VSR_R_V = "vsr_r_v"
FIELD_FREE_COEFFS = "free_vsr_coeffs"
FIELD_FREE_R_V = "free_vsr_r_v"
FIELD_FREE_TABLE = "free_vsr_table"
FIELD_VG_LR = "vg_lr"
FIELD_G_LR = "g_lr"
FIELD_VG_BASE = "vg_base"
FIELD_G_BASE = "g_base"
FIELD_F_CHANNELS = "f_channels"
FIELD_SR_CENTERS = "sr_centers"
FIELD_FREE_CENTERS = "free_sr_centers"


def _validated_points(points: object) -> np.ndarray:
    coords = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"points 须为 (n_pts, 3) float64 数组（Bohr），收到形状 {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("points 含 NaN/Inf（求值点须有限）")
    return coords


def _require_scalar(name: str, value: object, *, minimum: float, strict: bool) -> float:
    if isinstance(value, bool) or not np.isfinite(float(value)):
        raise ValueError(f"{name} 须为有限实数，收到 {value!r}")
    number = float(value)
    if (strict and number <= minimum) or (not strict and number < minimum):
        raise ValueError(f"{name} 须{'大于' if strict else '不小于'} {minimum}，收到 {value!r}")
    return number


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < minimum:
        raise ValueError(f"{name} 须为 >= {minimum} 的整数，收到 {value!r}")
    return int(value)


def _validated_geometry(
    positions: object, lattice: object, fragment_radii: object, l_max: object, beta: object,
    g_cut_lr: object, g_cut_free_lr: object, n_r: object, angular_order: object, L_c: object,
    L_sr: object, L_free_lat: object, L_sr_free: object, min_denom_tol: object, tail_tol: object,
    base_dr: object, sr_table_r_max: object,
) -> dict:
    coords = np.ascontiguousarray(np.asarray(positions, dtype=np.float64))
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 1:
        raise ValueError(f"positions 须为 (natom>=1, 3) float64 数组（Bohr），收到形状 {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("positions 含 NaN/Inf")
    cell = np.ascontiguousarray(np.asarray(lattice, dtype=np.float64))
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        raise ValueError(f"lattice 须为有限 (3, 3) 行晶格矢量（Bohr），收到形状 {cell.shape}")
    omega = abs(float(np.linalg.det(cell)))
    if not omega > 0.0:
        raise ValueError("lattice 退化（|det| 非正）")
    radii = tuple(fragment_radii) if not isinstance(fragment_radii, (str, bytes)) else ()
    if len(radii) != 2:
        raise ValueError(f"fragment_radii 须为 (r0_c, r1_c) 二元组，收到 {fragment_radii!r}")
    r0_c, r1_c = radii
    r0_c = _require_scalar("fragment_radii[0] (r0_c)", r0_c, minimum=0.0, strict=True)
    r1_c = _require_scalar("fragment_radii[1] (r1_c)", r1_c, minimum=r0_c, strict=True)
    return {
        "positions": coords,
        "lattice": cell,
        "omega": omega,
        "recip": 2.0 * tables.PI * np.linalg.inv(cell).T,
        "positions_digest": hashlib.sha256(coords.tobytes()).hexdigest(),
        "lattice_digest": hashlib.sha256(cell.tobytes()).hexdigest(),
        "r0_c": r0_c,
        "r1_c": r1_c,
        "l_max": _require_int("l_max", l_max, minimum=0),
        "beta": _require_scalar("beta", beta, minimum=0.0, strict=True),
        "g_cut_lr": _require_scalar("g_cut_lr", g_cut_lr, minimum=0.0, strict=True),
        "g_cut_free_lr": _require_scalar("g_cut_free_lr", g_cut_free_lr, minimum=0.0, strict=True),
        "n_r": _require_int("n_r", n_r, minimum=1),
        "angular_order": _require_int("angular_order", angular_order, minimum=1),
        "L_c": _require_int("L_c", L_c, minimum=0),
        "L_sr": _require_int("L_sr", L_sr, minimum=0),
        "L_free_lat": _require_int("L_free_lat", L_free_lat, minimum=0),
        "L_sr_free": _require_int("L_sr_free", L_sr_free, minimum=0),
        "min_denom_tol": _require_scalar("min_denom_tol", min_denom_tol, minimum=0.0, strict=True),
        "tail_tol": _require_scalar("tail_tol", tail_tol, minimum=0.0, strict=True),
        "base_dr": _require_scalar("base_dr", base_dr, minimum=0.0, strict=True),
        "sr_table_r_max": _require_scalar("sr_table_r_max", sr_table_r_max, minimum=0.0, strict=True),
    }


def _basis_digest(bases: object) -> str:
    digest = hashlib.sha256()
    for basis in tuple(bases):
        meta = getattr(basis, "meta", None)
        if isinstance(meta, dict):
            digest.update(repr(sorted((str(k), str(v)) for k, v in meta.items())).encode("utf-8"))
        arrays = getattr(basis, "arrays", None)
        if isinstance(arrays, dict):
            for name in sorted(arrays):
                array = np.ascontiguousarray(np.asarray(arrays[name], dtype=np.float64))
                digest.update(str(name).encode("ascii"))
                digest.update(str(array.shape).encode("ascii"))
                digest.update(array.tobytes())
    return digest.hexdigest()


def _blocks_digest(
    d_blocks: dict, bases: object, atom_basis: object, block_positions: np.ndarray | None
) -> str:
    digest = hashlib.sha256(_basis_digest(bases).encode("ascii"))
    digest.update(np.ascontiguousarray(np.asarray(atom_basis)).tobytes())
    if block_positions is not None:
        digest.update(np.ascontiguousarray(np.asarray(block_positions, dtype=np.float64)).tobytes())
    for key in sorted(d_blocks):
        atom_i, atom_j, offset = key
        array = np.ascontiguousarray(np.asarray(d_blocks[key], dtype=np.float64))
        digest.update(
            repr((int(atom_i), int(atom_j), tuple(int(v) for v in offset))).encode("ascii")
        )
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _density_source(
    density_fn: object, d_blocks: object, bases: object, atom_basis: object, geometry: dict,
    d_blocks_positions: object, source_key: object,
) -> dict:
    """密度源解析：``density_fn`` 与 ``d_blocks`` 恰好给一个；返回 ``density_fn`` + 指纹。"""
    if (density_fn is None) == (d_blocks is None):
        raise ValueError("density_fn 与 d_blocks 必须恰好给一个（两者都缺或都给均非法）")
    if density_fn is not None:
        if not callable(density_fn):
            raise ValueError(f"density_fn 必须可调用（points -> density），收到 {type(density_fn)}")
        if source_key is None:
            digest = {"kind": "callable", "nonce": uuid.uuid4().hex}
        else:
            digest = {"kind": "callable", "source_key": str(source_key)}
        return {"density_fn": density_fn, "digest": digest}

    from adm.ao.point_quadrature import eval_ao_density_on_points

    if bases is None or atom_basis is None:
        raise ValueError("给 d_blocks 时必须同时给 bases 与 atom_basis")
    block_positions = (
        None
        if d_blocks_positions is None
        else np.ascontiguousarray(np.asarray(d_blocks_positions, dtype=np.float64))
    )
    eval_positions = geometry["positions"] if block_positions is None else block_positions

    def evaluate(points: np.ndarray) -> np.ndarray:
        density, _grad = eval_ao_density_on_points(
            d_blocks, bases, atom_basis, eval_positions, points, geometry["lattice"]
        )
        return np.asarray(density, dtype=np.float64)

    digest = {
        "kind": "d_blocks",
        "digest": _blocks_digest(d_blocks, bases, atom_basis, block_positions),
    }
    return {"density_fn": evaluate, "digest": digest}


def _setup_key(geometry: dict, free: dict, source: dict, free_r_src: object) -> str:
    payload = {
        "method": METHOD,
        "positions": geometry["positions_digest"],
        "lattice": geometry["lattice_digest"],
        "free_mesh": free["mesh_digest"],
        "free_rhoatom": free["rhoatom_digest"],
        "fragment_radii": [geometry["r0_c"], geometry["r1_c"]],
        "l_max": geometry["l_max"],
        "beta": geometry["beta"],
        "g_cut_lr": geometry["g_cut_lr"],
        "g_cut_free_lr": geometry["g_cut_free_lr"],
        "n_r": geometry["n_r"],
        "angular_order": geometry["angular_order"],
        "L_c": geometry["L_c"],
        "L_sr": geometry["L_sr"],
        "L_free_lat": geometry["L_free_lat"],
        "L_sr_free": geometry["L_sr_free"],
        "min_denom_tol": geometry["min_denom_tol"],
        "tail_tol": geometry["tail_tol"],
        "base_dr": geometry["base_dr"],
        "sr_table_r_max": geometry["sr_table_r_max"],
        "free_r_src": None if free_r_src is None else float(free_r_src),
        "source": source["digest"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("ascii")).hexdigest()


def _eval_density(density_fn: object, points: np.ndarray) -> np.ndarray:
    values = np.asarray(density_fn(points), dtype=np.float64)
    if values.shape != (points.shape[0],):
        raise ValueError(f"density_fn 必须返回 (npts,) 数组，收到形状 {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("density_fn 返回值含 NaN/Inf")
    return values


def _fragment_channels(
    free: dict, geometry: dict, density_fn: object, r_nodes: np.ndarray, w_r_vol: np.ndarray,
    dirs: np.ndarray, w_ang: np.ndarray, harmonics: np.ndarray, free_fn: object,
) -> tuple[np.ndarray, float, float]:
    """紧支撑 W1 碎片投影：返回 ``(F (natom, n_ch, n_r), min_denom, sum_p_max_dev)``。"""
    coords = geometry["positions"]
    natom = coords.shape[0]
    n_r = r_nodes.size
    n_ch = harmonics.shape[1]
    channels_f = np.empty((natom, n_ch, n_r), dtype=np.float64)
    rel = (r_nodes[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    min_denom = float("inf")
    max_dev = 0.0
    for b in range(natom):
        x_b = coords[b][None, :] + rel
        p_home, info = tables.home_partition(
            x_b, coords, geometry["lattice"], geometry["r0_c"], geometry["r1_c"],
            geometry["L_c"], free_fn,
        )
        min_denom = min(min_denom, float(info["min_denom"]))
        max_dev = max(max_dev, float(info["sum_p_max_dev"]))
        if float(info["min_denom"]) < geometry["min_denom_tol"]:
            raise ValueError(
                f"紧支撑 W1 划分分母最小值 {info['min_denom']:.6g} < min_denom_tol="
                f"{geometry['min_denom_tol']:g}（第 {b} 个原子）：请增大 fragment_radii 或调整 L_c"
            )
        p_b = p_home[:, b]
        n_val = _eval_density(density_fn, x_b)
        n_free = tables.free_lattice_density(
            x_b, coords, geometry["lattice"], geometry["L_free_lat"], free_fn, free["r_eff"]
        )
        projected = (p_b * (n_val - n_free)).reshape(n_r, dirs.shape[0]) * w_ang[None, :]
        channels_f[b] = (projected @ harmonics).T
    return channels_f, min_denom, max_dev


def _build_state(free: dict, geometry: dict, density_fn: object, free_r_src: object) -> dict:
    """构建全部驻留表（唯一生产路径：C++ 短程表 + 公开 G 级数长程系数）。"""
    coords = geometry["positions"]
    cell = geometry["lattice"]
    l_max = geometry["l_max"]
    beta = geometry["beta"]
    natom = coords.shape[0]
    free_fn = lambda radii: tables.rho_free_of_r(free, radii)  # noqa: E731
    nodes, weights = np.polynomial.legendre.leggauss(geometry["n_r"])
    r1_c = geometry["r1_c"]
    r_nodes = 0.5 * r1_c * (nodes + 1.0)
    w_r_vol = 0.5 * r1_c * weights * r_nodes * r_nodes
    dirs, w_ang = build_lebedev_grid(geometry["angular_order"])
    if abs(float(w_ang.sum()) - 4.0 * tables.PI) >= 1e-12:
        raise ValueError("Lebedev 权重和 != 4π（quadrature 模块契约破坏）")
    if float(np.max(np.abs(np.linalg.norm(dirs, axis=1) - 1.0))) >= 1e-12:
        raise ValueError("Lebedev 方向非单位向量（quadrature 模块契约破坏）")
    harmonics = tables.harmonic_matrix(l_max, dirs)
    channels_f, min_denom, max_dev = _fragment_channels(
        free, geometry, density_fn, r_nodes, w_r_vol, dirs, w_ang, harmonics, free_fn
    )
    y00 = 1.0 / np.sqrt(4.0 * tables.PI)
    q_mult = float(np.sum(w_r_vol[None, :] * channels_f[:, 0, :]) / y00)
    c_bg_multipole = -tables.PI * q_mult / (beta * beta * geometry["omega"])
    r_v = np.arange(int(round(geometry["sr_table_r_max"] / tables.SR_DR)) + 1) * tables.SR_DR
    kernel = tables.legendre_core(beta, r_nodes, r_v, l_max)
    vtab = tables.vsr_tables(kernel, channels_f, w_r_vol, l_max)
    envelope = np.max(np.abs(vtab), axis=(0, 2))
    r_cut = tables.tail_radius(envelope, r_v, geometry["tail_tol"])
    if not r_cut < 0.85 * r_v[-1]:
        raise ValueError(
            f"多极短程 r_cut={r_cut:.6g} 超过 0.85·{r_v[-1]:.6g}：请增大 sr_table_r_max"
        )
    vsr_coeffs = tables.pack_spline_coeffs(r_v, vtab)
    g_lr, _k_lr = tables.g_sphere(geometry["recip"], geometry["g_cut_lr"], cell)
    vg_lr = tables.multipole_long_range(g_lr, coords, cell, beta, l_max, channels_f, r_nodes, w_r_vol)
    base = tables.free_short_range(free, beta, free_r_src, geometry["base_dr"])
    q_atom = tables.free_atom_charge(free)
    q_cell_base = q_atom * natom
    c_bg_base = -tables.PI * q_cell_base / (beta * beta * geometry["omega"])
    g_base, _k_base = tables.g_sphere(geometry["recip"], geometry["g_cut_free_lr"], cell)
    vg_base = tables.free_long_range(g_base, coords, cell, beta, free)
    sr_centers, sr_owner = tables.image_centers(coords, cell, geometry["L_sr"])
    free_centers, _free_owner = tables.image_centers(coords, cell, geometry["L_sr_free"])
    arrays = {
        FIELD_F_CHANNELS: channels_f,
        FIELD_VSR_COEFFS: vsr_coeffs,
        FIELD_VSR_R_V: np.ascontiguousarray(r_v),
        # 标量基线短程表预乘 ``1/Y_00 = √(4π)``：C++ 单一核按 ``Σ_ch P_ch·Y_ch`` 求和，
        # 其 l=0 通道因子 ``Y_00`` 恰好把预乘还原成物理径向势 ``V_tab_base(r)``。
        FIELD_FREE_COEFFS: np.ascontiguousarray(base["coeffs"] * tables.Y00_INV),
        FIELD_FREE_R_V: np.ascontiguousarray(base["r_v"]),
        FIELD_FREE_TABLE: np.ascontiguousarray(base["values"]),
        FIELD_VG_LR: np.ascontiguousarray(vg_lr),
        FIELD_G_LR: np.ascontiguousarray(g_lr),
        FIELD_VG_BASE: np.ascontiguousarray(vg_base),
        FIELD_G_BASE: np.ascontiguousarray(g_base),
        FIELD_SR_CENTERS: sr_centers,
        FIELD_FREE_CENTERS: free_centers,
        "sr_table_idx": np.ascontiguousarray(sr_owner.astype(np.int64)),
        "free_sr_table_idx": np.zeros(free_centers.shape[0], dtype=np.int64),
    }
    descriptor = {
        "method": METHOD,
        "l_max": l_max,
        "n_ch": int((l_max + 1) ** 2),
        "n_r": geometry["n_r"],
        "n_rv": int(r_v.size),
        "beta": beta,
        "g_cut_lr": geometry["g_cut_lr"],
        "g_cut_free_lr": geometry["g_cut_free_lr"],
        "r0_c": geometry["r0_c"],
        "r1_c": geometry["r1_c"],
        "r_cut": float(r_cut),
        "r_cut_base": float(base["r_cut"]),
        "c_bg_multipole": float(c_bg_multipole),
        "c_bg_base": float(c_bg_base),
        "c_bg_total": float(c_bg_multipole + c_bg_base),
        "q_multipole": q_mult,
        "q_atom_electrons": q_atom,
        "q_cell_base": q_cell_base,
        "rhoatom_clamped_count": int(free["clamped_count"]),
        "base_cache_hit": bool(base["cache_hit"]),
        "min_denom": min_denom,
        "sum_p_max_dev": max_dev,
        "n_centers": int(sr_centers.shape[0]),
        "n_free_centers": int(free_centers.shape[0]),
        "n_g_lr": int(g_lr.shape[0]),
        "n_g_base": int(g_base.shape[0]),
        "r_v_shape": [int(r_v.size)],
        "free_r_v_shape": [int(base["r_v"].size)],
        "free_vsr_coeff_scale": float(tables.Y00_INV),
        "fragment_radii": [geometry["r0_c"], geometry["r1_c"]],
        "L_c": geometry["L_c"],
        "L_sr": geometry["L_sr"],
        "L_free_lat": geometry["L_free_lat"],
        "L_sr_free": geometry["L_sr_free"],
        "free_r_src": float(base["free_r_src"]),
        "r_eff": float(free["r_eff"]),
        "angular_order": geometry["angular_order"],
        "n_pts_fragment": int(dirs.shape[0] * r_nodes.size),
        "omega": float(geometry["omega"]),
        "natom": int(natom),
    }
    return {"arrays": arrays, "descriptor": descriptor}


def init_hartree_multipole(
    session: object,
    *,
    positions: object,
    lattice: object,
    free_mesh_r: object,
    free_rhoatom: object,
    fragment_radii: object,
    density_fn: object = None,
    d_blocks: object = None,
    bases: object = None,
    atom_basis: object = None,
    d_blocks_positions: object = None,
    l_max: object = 10,
    beta: object = 0.55,
    g_cut_lr: object = 6.5,
    n_r: object = 192,
    angular_order: object = 131,
    L_c: object = 2,
    L_sr: object = 2,
    L_free_lat: object = 2,
    min_denom_tol: object = 1e-6,
    tail_tol: object = 1e-13,
    g_cut_free_lr: object = 4.0,
    L_sr_free: object = 3,
    free_r_src: object = None,
    base_dr: object = 0.002,
    sr_table_r_max: object = tables.SR_TABLE_R_MAX,
    force: object = False,
    source_key: object = None,
) -> dict[str, object]:
    """构建并驻留多极 Ewald 表（H1 主建表原语；干净 Session 自足，无需 setup/allocate）。

    收益 / 单位：返回 descriptor（小元数据：key / build_count / generation / l_max / n_ch / n_r /
    n_rv / beta / g_cut_lr / r0_c / r1_c / r_cut / r_cut_base / c_bg_multipole / c_bg_base /
    r_v_shape 等；大数组驻留、经 :func:`inspect_hartree_multipole` 显式读回）。

    Args:
        session: 承载驻留表的 Session（threads 轨为主支持轨；已关闭/未就绪抛可恢复错误）。
        positions: ``(natom, 3)`` 绝对笛卡尔原子位置（Bohr）。
        lattice: ``(3, 3)`` 行晶格矢量（Bohr）；``Ω = |det(lattice)|``。
        free_mesh_r / free_rhoatom: UPF 径向网格（Bohr，递增）与 ``4πr²ρ`` 自由原子径向密度。
        fragment_radii: **必传** ``(r0_c, r1_c)`` 紧支撑 W1 过渡窗（Bohr；Si 已验证值 ``(4.2, 4.6)``，
            v1 不发布自动初选；过小触发 ``min_denom_tol`` 的 ``ValueError``）。
        density_fn: ``points -> (npts,)`` 密度点值可调用（与 ``d_blocks`` 二选一）。
        d_blocks / bases / atom_basis / d_blocks_positions: 给 ``d_blocks`` 时内部薄调公开
            :func:`adm.ao.eval_ao_density_on_points` 得密度点值。
        l_max / beta / g_cut_lr / n_r / angular_order / L_c / L_sr / L_free_lat /
            min_denom_tol / tail_tol / g_cut_free_lr / L_sr_free / free_r_src / base_dr /
            sr_table_r_max: 显式数值参数（``beta`` Bohr⁻¹，等价 Ewald α = β²）。
        force: ``True`` 允许覆盖外部 ``push_hartree_multipole`` 干预并强制重建。
        source_key: 可调用密度源的显式身份键；``None`` 时每次 ``init`` 都重建（防闭包静默复用），
            相同 ``source_key`` 才跳过重建（``d_blocks`` 走内容哈希自动判同 key）。

    Returns:
        descriptor ``dict``（``copy``；含 ``key`` / ``build_count`` / ``generation`` /
        ``externally_modified``）。

    Raises:
        ValueError: 参数非法 / 密度源二选一违例 / ``min_denom`` 低于容差 / 表尾未衰减到 ``tail_tol``。
        RuntimeError: 外部 push 干预未清除且未传 ``force=True``；session 已关闭。
    """
    from adm.session._hartree_multipole import (  # noqa: PLC0415（避开 session↔ao 导入环）
        hartree_multipole_descriptor,
        peek_hartree_multipole,
        store_hartree_multipole_state,
    )

    geometry = _validated_geometry(
        positions, lattice, fragment_radii, l_max, beta, g_cut_lr, g_cut_free_lr, n_r,
        angular_order, L_c, L_sr, L_free_lat, L_sr_free, min_denom_tol, tail_tol, base_dr,
        sr_table_r_max,
    )
    free = tables.read_free_density(free_mesh_r, free_rhoatom)
    source = _density_source(
        density_fn, d_blocks, bases, atom_basis, geometry, d_blocks_positions, source_key
    )
    key = _setup_key(geometry, free, source, free_r_src)
    existing = peek_hartree_multipole(session)
    if existing is not None and not bool(force):
        if bool(existing["externally_modified"]):
            raise RuntimeError(
                "hartree_multipole 驻留表已被 push_hartree_multipole 显式修改："
                "传 force=True 才允许覆盖 agent 干预"
            )
        if str(existing["descriptor"]["key"]) == key:
            return hartree_multipole_descriptor(session)
    state = _build_state(free, geometry, source["density_fn"], free_r_src)
    store_hartree_multipole_state(session, state, key)
    return hartree_multipole_descriptor(session)


def eval_hartree_multipole_on_points(
    session: object, points: object, *, chunk_size: object = 1024
) -> dict[str, object]:
    """在任意点集上消费驻留表求 ``V_H = V_SR + V_LR``（Ha；不隐式重建、不读全局隐含状态）。

    ``v_sr_multipole`` / ``v_sr_free`` 为 C++ 短程核的纯样条求和（**不含 c_bg 常数**）；
    ``v_sr = v_sr_multipole + v_sr_free + c_bg_multipole + c_bg_base``（c_bg 只加一次）；
    ``v_lr = v_lr_multipole + v_lr_free``（公开 ``eval_g_field_on_points``，``prefactor=1.0``）；
    ``v_total = v_sr + v_lr``（逐位等于两者之和）。G=0 置零规范（零均值势）。

    Args:
        session: 已 ``init_hartree_multipole`` 的 Session。
        points: ``(npts, 3)`` 绝对笛卡尔点（Bohr，有限）。
        chunk_size: 点分块大小（正整数；短程核与 G 级数共用同一分块口径）。

    Returns:
        ``{"v_total", "v_sr", "v_lr", "v_sr_multipole", "v_sr_free", "v_lr_multipole",
        "v_lr_free", "method", "descriptor"}``；``v_*`` 为 ``(npts,)`` float64 Ha。

    Raises:
        ValueError: ``points`` / ``chunk_size`` 非法。
        RuntimeError: 未初始化（或 session 已关闭）。
    """
    from adm import _core  # noqa: PLC0415（避开纯 Python 档顶层硬依赖）
    from adm.scf import eval_g_field_on_points  # noqa: PLC0415
    from adm.session._hartree_multipole import (  # noqa: PLC0415
        hartree_multipole_descriptor,
        require_hartree_multipole,
    )

    store = require_hartree_multipole(session)
    coords = _validated_points(points)
    chunk = _require_int("chunk_size", chunk_size, minimum=1)
    arrays = store["arrays"]
    descriptor = store["descriptor"]
    kernel = _core.binding.calc_hartree_multipole_sr
    v_sr_multipole = kernel(
        coords, arrays[FIELD_SR_CENTERS], arrays["sr_table_idx"], arrays[FIELD_VSR_R_V],
        arrays[FIELD_VSR_COEFFS], int(descriptor["l_max"]), float(descriptor["r_cut"]), 0.0, chunk,
    )
    v_sr_free = kernel(
        coords, arrays[FIELD_FREE_CENTERS], arrays["free_sr_table_idx"], arrays[FIELD_FREE_R_V],
        arrays[FIELD_FREE_COEFFS], 0, float(descriptor["r_cut_base"]), 0.0, chunk,
    )
    v_lr_multipole = np.asarray(
        eval_g_field_on_points(
            arrays[FIELD_G_LR], arrays[FIELD_VG_LR], coords, prefactor=1.0, take_real=True,
            chunk_size=chunk,
        ),
        dtype=np.float64,
    )
    v_lr_free = np.asarray(
        eval_g_field_on_points(
            arrays[FIELD_G_BASE], arrays[FIELD_VG_BASE], coords, prefactor=1.0, take_real=True,
            chunk_size=chunk,
        ),
        dtype=np.float64,
    )
    c_bg = float(descriptor["c_bg_multipole"]) + float(descriptor["c_bg_base"])
    v_sr = v_sr_multipole + v_sr_free + c_bg
    v_lr = v_lr_multipole + v_lr_free
    return {
        "v_total": v_sr + v_lr,
        "v_sr": v_sr,
        "v_lr": v_lr,
        "v_sr_multipole": np.asarray(v_sr_multipole, dtype=np.float64),
        "v_sr_free": np.asarray(v_sr_free, dtype=np.float64),
        "v_lr_multipole": v_lr_multipole,
        "v_lr_free": v_lr_free,
        "method": METHOD,
        "descriptor": hartree_multipole_descriptor(session),
    }


# H2 薄组合与链式能量/力原语（实现在独立模块，避免本文件超 500 代码行）。
from .hartree_multipole_matrix import (  # noqa: E402
    assemble_hartree_multipole_blocks,
    assemble_hartree_multipole_k_blocks,
    build_compact_co_moving_quadrature,
    calc_hartree_chain_energy,
    calc_hartree_chain_force,
)
