"""非热点归约：k 求和密度、占据数、能量装配、残差/收敛/混合（ADR-0039 T5a）。

返回值一律是**小量或 caller-owned numpy**（标量 / dict / 调用方自备的累加缓冲），禁 ng×ng 生产
矩阵。能量/收敛/混合公式的唯一实现在 ``abk.scf.run_scf`` 的私函数里（无 public 等价），故本模块
**只读 import** 它们 + 零拷适配器：从驻留视图取 numpy 直接喂，不改 privates 一字，公式逐位同源
（F-SEAM：``run_scf`` 是冻结 oracle，禁改不禁只读 import）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from abk.scf.mixing import mix_rho
from abk.scf.occupation import calc_occ_fermi_entropy
from abk.scf.potential import calc_exc_vxc_lda_pz
from abk.scf.run_scf._convergence import _calc_drho, _check_convergence, _mix_density
from abk.scf.run_scf._eigensolve import EigensolverStrategy
from abk.scf.run_scf._energy import (
    _calc_band_energy,
    _calc_energy_terms,
    _calc_kinetic_energy,
    _calc_nonlocal_energy,
)
from abk.scf.run_scf._occupation import _calc_occupation

from ._layout import density_g_rows, density_rows, gather_rows, mesh_point_count, scatter_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ._facade import Session


def accumulate_rho(
    session: Session,
    occupations_by_k: Sequence[NDArray[np.float64]],
    kweights: NDArray[np.float64],
    rho_grid: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``，累加进 caller-owned 全网格（C-order）。

    单 k 密度由 ``Session.rho_from_wfc`` 求（**覆盖写**驻留 ``rho_grid()``），故每 k 取视图经布局
    桥散射到 C-order 再乘 ``w_k`` 累加；**不得**把驻留 ``rho_grid()`` 本身当累加器。``rho_grid``
    缺省时新建零缓冲（调用方持有返回值），给定则就地累加。

    ``wfc`` 操作数传 ``None``：按 M2c RHO_FROM_WFC 的 None 哨兵口径由实现自己取驻留 ``wfc(ik)``
    前 ``occupation.size`` 行（threads 轨即原切片，逐位同源；MPI 轨零跨界）。
    """
    real_rows = density_rows(session)
    npt = mesh_point_count(session)
    total_density = np.zeros(npt) if rho_grid is None else rho_grid
    for ik in range(int(session.nk)):
        occupation = np.asarray(occupations_by_k[ik], dtype=np.float64)
        session.rho_from_wfc(ik, None, occupation)
        contribution = scatter_rows(np.asarray(session.rho_grid()), real_rows, npt)
        total_density += float(kweights[ik]) * contribution
    return total_density


def calc_occupation_resident(
    session: Session,
    kweights: NDArray[np.float64],
    n_electrons: float,
    sigma: float,
    evals_by_k: Sequence[NDArray[np.float64]] | None = None,
    method: str = "fermi-dirac",
) -> tuple[list[NDArray[np.float64]], list[int], float | None, float]:
    """占据数 / 每 k 带数 / Fermi 能 / 电子熵，复用 ``run_scf._occupation._calc_occupation``。

    该口径自带两条支路：``σ = 0`` 固定整数占据（返 ``fermi_energy=None``、``entropy=0``），
    ``σ > 0`` 走注入的 :func:`abk.scf.occupation.calc_occ_fermi_entropy`（分数占据 + 唯一 μ）。
    ``evals_by_k`` 缺省从驻留 ``evals(ik)`` 零拷取；返回占据是逐 k 一维、带 ``(nk, nbands)``
    未乘 ``w_k``，故 ``Σ_k w_k Σ_n occ = n_electrons``。
    """
    if evals_by_k is None:
        spectra = [session.evals(ik) for ik in range(int(session.nk))]
    else:
        spectra = list(evals_by_k)
    occupation, number_of_bands, fermi_energy, entropy = _calc_occupation(
        spectra,
        float(n_electrons),
        int(np.ceil(float(n_electrons) / 2.0)),
        float(sigma),
        method,
        kweights,
        calc_occ_fermi_entropy,
    )
    return occupation, number_of_bands, fermi_energy, float(entropy)


def _band_energies(
    session: Session,
    occupations_by_k: Sequence[NDArray[np.float64]],
    number_of_bands: Sequence[int],
    kweights: NDArray[np.float64],
) -> tuple[float, float, float]:
    """三项 k-求和能量（动能 / KB 非局域 / 带能），逐位复用 ``run_scf`` 的取用口径。

    ``evecs_all[ik] = wfc(ik).T`` 是免费 F-连续视图（核里按 ``[:, :nband].T`` 取回 ``(nband, ng)``
    的球内系数）；``k_bases`` 只用到 ``kinetic``；KB 数据取驻留 ``kb_p(ik)/kb_c()``。
    """
    nk = int(session.nk)
    evecs_all = [session.wfc(ik).T for ik in range(nk)]
    k_bases = [{"kinetic": session.kinetic(ik)} for ik in range(nk)]
    evals_all = [session.evals(ik) for ik in range(nk)]
    kb_data = [(session.kb_p(ik), session.kb_c()) for ik in range(nk)]
    counts = [int(value) for value in number_of_bands]
    kinetic = _calc_kinetic_energy(k_bases, evecs_all, occupations_by_k, counts, kweights)
    nonlocal_energy = _calc_nonlocal_energy(
        kb_data,
        evecs_all,
        occupations_by_k,
        counts,
        kweights,
        float(session.volume),
        EigensolverStrategy.MATRIX_FREE,
    )
    band = _calc_band_energy(evals_all, occupations_by_k, counts, kweights)
    return float(kinetic), float(nonlocal_energy), float(band)


def assemble_energy(
    session: Session,
    occupations_by_k: Sequence[NDArray[np.float64]],
    kweights: NDArray[np.float64],
    ewald_energy: float,
    entropy: float = 0.0,
    smearing_sigma: float = 0.0,
    rho_val_grid: NDArray[np.float64] | None = None,
    rho_total_grid: NDArray[np.float64] | None = None,
    exc_grid: NDArray[np.float64] | None = None,
    number_of_bands: Sequence[int] | None = None,
) -> dict[str, float]:
    """能量装配：驻留势与密度零拷取出，调 ``run_scf._energy._calc_energy_terms``。

    加和顺序（kinetic + vloc + hartree + xc + nonlocal + ewald）由该 privates 固定，勿重排；
    ``E_xc = ∫ρ_total·ε_xc`` 是 ``ρ_total`` 的泛函、``∫ρ_val·v_xc`` 取价密度。``rho_g()`` 须与
    ``rho_val_grid`` 对应（:func:`abk.session.fill_potential` 顺带把它填好）；``rho_val_grid``
    缺省取驻留 ``rho_grid()``，``rho_total_grid`` 缺省等于价密度（NLCC 关），``exc_grid`` 缺省
    由 ``calc_exc_vxc_lda_pz(ρ_total)`` 给出。

    返回 ``run_scf`` 同名标量 dict：各能量项 + ``energy``（``E_total``）+ ``free_energy``（``F``）。
    """
    npt = mesh_point_count(session)
    real_rows = density_rows(session)
    g_rows = density_g_rows(session)
    if rho_val_grid is None:
        rho_val = gather_rows(np.asarray(session.rho_grid()), real_rows)
    else:
        rho_val = np.asarray(rho_val_grid, dtype=np.float64)
    rho_total = rho_val if rho_total_grid is None else np.asarray(rho_total_grid, dtype=np.float64)
    if exc_grid is None:
        exc_grid = calc_exc_vxc_lda_pz(rho_total)[0]
    if number_of_bands is None:
        counts = [int(np.count_nonzero(values)) for values in occupations_by_k]
    else:
        counts = [int(value) for value in number_of_bands]
    kinetic, nonlocal_energy, band = _band_energies(session, occupations_by_k, counts, kweights)
    terms, total, free = _calc_energy_terms(
        scatter_rows(np.asarray(session.rho_g()), g_rows, npt),
        scatter_rows(np.asarray(session.vh_g()), g_rows, npt),
        scatter_rows(np.asarray(session.vloc_g()), g_rows, npt),
        rho_val,
        rho_total,
        np.asarray(exc_grid, dtype=np.float64),
        scatter_rows(np.asarray(session.vxc_grid()), real_rows, npt),
        float(session.volume),
        float(session.volume) / float(npt),
        kinetic,
        nonlocal_energy,
        band,
        float(ewald_energy),
        float(entropy),
        float(smearing_sigma),
    )
    return {**terms, "energy": float(total), "free_energy": float(free)}


def calc_drho(
    session: Session,
    rho_new: NDArray[np.float64],
    rho_old: NDArray[np.float64],
    number_of_electrons: float,
) -> float:
    """密度残差 ``‖Δρ‖/N_e``（体积归一化，收敛判据量；与 ``run_scf`` 同一公式）。"""
    difference = np.asarray(rho_new, dtype=np.float64) - np.asarray(rho_old, dtype=np.float64)
    cell_volume_per_point = float(session.volume) / float(mesh_point_count(session))
    return _calc_drho(difference, cell_volume_per_point, float(number_of_electrons))


def check_convergence(
    drho: float,
    free_energy: float,
    previous_free_energy: float | None,
    tol_drho: float,
    tol_energy: float,
) -> bool:
    """``drho < tol_drho`` **且** ``|ΔF| < tol_energy``；首步 ``previous_free_energy=None`` ⇒ False。"""
    return bool(
        _check_convergence(drho, free_energy, previous_free_energy, tol_drho, tol_energy)
    )


def mix_step(
    rho_out: NDArray[np.float64],
    rho_in: NDArray[np.float64],
    history: list,
    method: str = "pulay",
    alpha: float = 0.4,
    history_size: int = 8,
) -> tuple[NDArray[np.float64], list]:
    """混合一步：返回 ``(ρ_next, 更新后的历史)``，历史由返回值传递（caller-owned）。

    ``history`` 元素是 ``(rho_out, rho_out − rho_in)`` 的**引用**（与 ``run_scf`` 同一记账），故调用
    方不得就地改写已入历史的数组——每步用新数组。
    """
    difference = np.asarray(rho_out, dtype=np.float64) - np.asarray(rho_in, dtype=np.float64)
    return _mix_density(
        rho_out, rho_in, difference, history, method, alpha, history_size, mix_rho
    )
