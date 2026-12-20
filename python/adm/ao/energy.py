"""AO 势场与能量装配：``ρ→V_H→V_total(r)`` 与 ``run_scf`` 口径能量分项（Hartree 边界显式）。

路线依据 ADR-0073 D1/D2/D4：场源与 PW 参考**同源**——全部势分量复用既有唯一实现
（:func:`adm.scf.planewave.fft_grid_to_g` / :func:`adm.scf.potential.calc_vhartree` /
:func:`adm.scf.potential.calc_vloc` / :func:`adm.scf.run_scf._energy._calc_energy_terms`），
本模块只做**接线与单位边界**，不自起 Poisson/vxc/能量核（机制 G）。

- **ρ→V_H**：``rho_g = fft_grid_to_g(rho, grid_shape)``（``ρ(G)=(1/Ω)∫ρe^{−iG·r}``），
  ``vh_g = calc_vhartree(rho_g, g2)``（``V_H(G)=4πρ(G)/G²``，**G=0→0** 背景中性化）。
- **V_total(r)**：``FFT⁻¹[vh_g + vloc_g] + vxc(r)``（Hartree；vloc 含 G=0 有限 α_Z 分量，
  与 :func:`adm.scf.ewald.calc_ewald_energy` 四项**成对**计入——禁裸 ``−Z/r`` 不补常数）。
- **Hartree→Ry 边界**（A2 披露 3）：PW/session 驻留场与 vxc 是 Hartree，A1 动能双中心块是
  Ry（``−∇²``，``1 Ha = 2 Ry``）。A2 势块 = ``⟨φ_μ|V_array|φ_ν⟩``（场数组单位、无隐式换算），
  故喂 A2 前必须显式 ``field_Ry = HARTREE_TO_RYDBERG · V_total_Ha``（:func:`calc_rydberg_field`），
  合流 ``H_eff = T_Ry + V_Ry`` 后本征值在 Ry；能量侧按 ``½`` 收回 Hartree
  （:func:`calc_kinetic_energy` 与驱动里的本征值 ``/2``）。
- **能量分项**：直接复用 :func:`adm.scf.run_scf._energy._calc_energy_terms`（``run_scf`` 口径单一
  来源）：``E_vloc = Ω Re⟨ρ(G), V_loc(G)⟩``、``E_H = ½Ω Re⟨ρ(G), V_H(G)⟩``（``vdot`` 共轭第一参）、
  ``E_xc = (Ω/npt)Σρ_total·ε_xc``、``E_total = kinetic + vloc + hartree + xc + nonlocal + ewald``
  （加和序是既有数值契约，本模块不改）。

数据面（ADR-0056 §9）：纯函数、无状态；数组由调用方持有并作为参数传入/返回（参考档非热点）；
不做 host↔device / MPI 搬运；无隐式拷贝大数组的默认回路。
"""

from __future__ import annotations

import numpy as np

from adm.ao.rho import AoDensityMatrix
from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g
from adm.scf.potential import calc_structure_factor, calc_vhartree, calc_vloc
from adm.scf.run_scf._energy import _calc_energy_terms

__all__ = [
    "HARTREE_TO_RYDBERG",
    "calc_local_potential_g",
    "calc_hartree_potential_grid",
    "calc_total_potential_grid",
    "calc_rydberg_field",
    "calc_kinetic_energy",
    "assemble_energy_terms",
]

#: ``1 Hartree = 2 Rydberg``（A1 动能 ``−∇²`` 为 Ry 制；A2 势块 = 场数组单位）。边界换算唯一常数。
HARTREE_TO_RYDBERG = 2.0


def calc_local_potential_g(
    g_cart: np.ndarray,
    positions: np.ndarray,
    pseudopotential: dict,
    volume: float,
) -> np.ndarray:
    """局域赝势 ``V_loc(G)``（Hartree，含 G=0 有限 α_Z 分量）：单物种、与 PW 参考同源。

    组合既有唯一核：结构因子 :func:`adm.scf.potential.calc_structure_factor`（单位权重，单物种
    与 ``run_scf`` 的逐物种掩码结构因子逐位一致）+ :func:`adm.scf.potential.calc_vloc`
    （长程 ``−Z/r`` 尾巴 erf 解析扣除；``G=0`` 为短程平均 α_Z，**必须保留**并与 Ewald 成对）。

    Args
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹，FFT 频率序，``enumerate_planewaves(...)["g_cart"]``）。
        positions: (natom, 3) 原子坐标（Bohr）。
        pseudopotential: ``adm.io.read_upf`` 的数据袋（需 ``mesh.r`` / ``mesh.rab`` / ``local`` /
            ``header.z_valence``；单物种参考档）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (npt,) complex128 的 ``V_loc(G)``（Hartree）。

    Raises
        ValueError: 参数形状/取值非法或数据袋缺必要字段。
    """
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not np.all(np.isfinite(vectors)):
        raise ValueError(f"g_cart must be finite (npt, 3), got shape {vectors.shape}")
    coords = np.asarray(positions, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"positions must be finite (natom, 3), got shape {coords.shape}")
    if not isinstance(pseudopotential, dict):
        raise ValueError("pseudopotential must be a read_upf-style dict")
    for key in ("mesh", "local", "header"):
        if key not in pseudopotential:
            raise ValueError(f"pseudopotential is missing required field {key!r}")
    mesh = pseudopotential["mesh"]
    if not isinstance(mesh, dict) or "r" not in mesh or "rab" not in mesh:
        raise ValueError("pseudopotential['mesh'] must carry 'r' and 'rab'")
    cell_volume = float(volume)
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(f"volume must be finite positive, got {volume!r}")
    factor = calc_structure_factor(vectors, coords)
    return calc_vloc(
        vectors,
        factor,
        np.asarray(mesh["r"], dtype=np.float64),
        np.asarray(mesh["rab"], dtype=np.float64),
        np.asarray(pseudopotential["local"], dtype=np.float64),
        cell_volume,
        float(pseudopotential["header"]["z_valence"]),
    )


def calc_hartree_potential_grid(
    rho_grid: np.ndarray, g2: np.ndarray, grid_shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """``ρ(r)→ρ(G)→V_H(G)``：既有 ``fft_grid_to_g`` + ``calc_vhartree``（G=0 置零中性化）。

    Args
        rho_grid: (npt,) 实空间价密度（Bohr⁻³，展平 C 序，同 :mod:`adm.ao.rho` 网格约定）。
        g2: (npt,) ``|G|²``（Bohr⁻²，``enumerate_planewaves(...)["g2"]``）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(rho_g, vh_g)``：均 (npt,) complex128；``rho_g = fftn(rho)/npt``、``vh_g = 4πρ(G)/G²``
        （G=0 分量精确为 0：周期体系背景中性化）。

    Raises
        ValueError: 长度/形状不符。
    """
    shape = _verified_shape(grid_shape)
    npt = int(np.prod(shape))
    density = np.asarray(rho_grid, dtype=np.float64)
    if density.shape != (npt,):
        raise ValueError(f"rho_grid shape {density.shape} != grid points {npt}")
    squared = np.asarray(g2, dtype=np.float64)
    if squared.shape != (npt,):
        raise ValueError(f"g2 shape {squared.shape} != grid points {npt}")
    rho_g = fft_grid_to_g(density, shape)
    return rho_g, calc_vhartree(rho_g, squared)


def calc_total_potential_grid(
    vh_g: np.ndarray,
    vloc_g: np.ndarray,
    vxc_grid: np.ndarray,
    grid_shape: tuple[int, int, int],
) -> np.ndarray:
    """总势实空间值 ``V_total(r) = FFT⁻¹[vh_g + vloc_g] + vxc(r)``（Hartree，float64）。

    与 ``run_scf`` 的三势同源（vh/vloc 在 G 空间、vxc 在实空间）；FFT 线性意味着
    ``FFT⁻¹[vh+vloc]+vxc`` 与 ``FFT⁻¹[vh+vloc+vxc_G]`` 数学等价，本函数按卡面口径走前者。

    Args
        vh_g, vloc_g: (npt,) complex128（Hartree；``vloc_g`` 含 G=0 有限 α_Z）。
        vxc_grid: (npt,) float64 实空间 XC 势（Hartree）。
        grid_shape: FFT 网格各轴点数。

    Returns
        (npt,) float64 的 ``V_total(r)``（Hartree，C 连续）。

    Raises
        ValueError: 长度不符。
    """
    shape = _verified_shape(grid_shape)
    npt = int(np.prod(shape))
    hartree = np.asarray(vh_g)
    local = np.asarray(vloc_g)
    exchange = np.asarray(vxc_grid, dtype=np.float64)
    if hartree.shape != (npt,):
        raise ValueError(f"vh_g shape {hartree.shape} != grid points {npt}")
    if local.shape != (npt,):
        raise ValueError(f"vloc_g shape {local.shape} != grid points {npt}")
    if exchange.shape != (npt,):
        raise ValueError(f"vxc_grid shape {exchange.shape} != grid points {npt}")
    smooth = np.real(fft_g_to_grid(hartree + local, shape))
    return np.ascontiguousarray(smooth + exchange, dtype=np.float64)


def calc_rydberg_field(field_hartree: np.ndarray) -> np.ndarray:
    """Hartree 场 → Ry 场（``×2`` 显式边界换算，A2 披露 3；喂 A2 势块前调用）。"""
    return HARTREE_TO_RYDBERG * np.asarray(field_hartree, dtype=np.float64)


def calc_kinetic_energy(density: AoDensityMatrix | np.ndarray, kinetic_ry: np.ndarray) -> float:
    """AO 动能 ``E_kin = Tr(D T_Ha) = ½ Tr(D T_Ry)``（Hartree；显式 Ry→Ha 边界）。

    Args
        density: :class:`adm.ao.rho.AoDensityMatrix`（或 (n, n) 密度矩阵）。
        kinetic_ry: (n, n) A1 动能双中心块（``−∇²``，Ry）。

    Returns
        float：动能（Hartree）。

    Raises
        ValueError: 形状非方且不匹配。
    """
    matrix = density.matrix if isinstance(density, AoDensityMatrix) else np.asarray(density)
    kinetic = np.asarray(kinetic_ry, dtype=np.float64)
    if kinetic.ndim != 2 or kinetic.shape[0] != kinetic.shape[1] or kinetic.shape != matrix.shape:
        raise ValueError(
            f"kinetic_ry shape {kinetic.shape} must be square and match density {matrix.shape}"
        )
    return 0.5 * float(np.real(np.einsum("mn,nm->", matrix, kinetic)))


def assemble_energy_terms(
    rho_g: np.ndarray,
    vh_g: np.ndarray,
    vloc_g: np.ndarray,
    rho_grid: np.ndarray,
    rho_total_grid: np.ndarray,
    exc_grid: np.ndarray,
    vxc_grid: np.ndarray,
    volume: float,
    kinetic_energy: float,
    band_energy: float,
    ewald_energy: float,
    nonlocal_energy: float = 0.0,
    entropy: float = 0.0,
    smearing_sigma: float = 0.0,
) -> tuple[dict, float, float]:
    """能量分项装配（**直接复用** ``run_scf`` 的 :func:`_calc_energy_terms`，单一来源）。

    返回 ``(energy_terms, total_energy, free_energy)``（Hartree）：``energy_terms`` 键
    ``kinetic/vloc/hartree/xc/nonlocal/ewald/band/rho_vxc``；``E_total`` 加和序 =
    ``kinetic + vloc + hartree + xc + nonlocal + ewald``；``E_H = ½ΩRe⟨ρ(G),V_H(G)⟩``
    （``vdot`` 共轭第一参）、``E_vloc = ΩRe⟨ρ(G),V_loc(G)⟩``（含 G=0 的 ``N_e·V_loc(0)``，
    与 ``ewald_energy`` 四项成对）；``E_xc = (Ω/npt)Σρ_total·ε_xc``、``∫ρ_val·v_xc`` 用价密度。

    Args
        rho_g, vh_g, vloc_g: (npt,) 倒空间系数（Hartree / 电荷）。
        rho_grid: (npt,) 价密度（Bohr⁻³）；``rho_total_grid``: (npt,) XC 输入密度（含芯）。
        exc_grid, vxc_grid: (npt,) 每粒子 ε_xc（Hartree）与 v_xc（Hartree）。
        volume: 晶胞体积（Bohr³）。
        kinetic_energy, band_energy, ewald_energy: 标量（Hartree；AO 侧显式换算后传入）。
        nonlocal_energy: 标量（Hartree；本参考档无 KB，默认 0）。
        entropy, smearing_sigma: Mermin 自由能用的电子熵与温度（Hartree）。

    Returns
        ``(terms, total_energy, free_energy)``（均为 Hartree）。

    Raises
        ValueError: ``rho_grid`` 非一维或体积非正。
    """
    valence = np.asarray(rho_grid, dtype=np.float64)
    if valence.ndim != 1 or valence.size == 0:
        raise ValueError(f"rho_grid must be 1-D non-empty, got shape {valence.shape}")
    cell_volume = float(volume)
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(f"volume must be finite positive, got {volume!r}")
    return _calc_energy_terms(
        rho_g,
        vh_g,
        vloc_g,
        valence,
        rho_total_grid,
        exc_grid,
        vxc_grid,
        cell_volume,
        cell_volume / float(valence.size),
        float(kinetic_energy),
        float(nonlocal_energy),
        float(band_energy),
        float(ewald_energy),
        float(entropy),
        float(smearing_sigma),
    )


def _verified_shape(grid_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    shape = tuple(int(count) for count in grid_shape)
    if len(shape) != 3 or any(count < 1 for count in shape):
        raise ValueError(f"grid_shape must be three positive integers, got {grid_shape!r}")
    return shape  # type: ignore[return-value]
