"""从 ``run`` 参考解组装解析应力 ``state``（自旋 / GGA 的 FD 闭环参考侧；wave-7/18e）。

**为什么需要本模块**：应力 FD harness 的参考侧从冻结 oracle（``run``，F-SEAM 零改）的
结果逐位同源组装 ``state`` 与 ``energy_terms``——纯 Python 参考层，不碰驻留环、不改 run。
驻留参考环（:func:`adm.session.reference_scf`）现已覆盖 ``nspin ∈ {1, 2}`` ×
``xc ∈ {lda_pz, pbe}``（``_reference.py:97-111``，18f-B=0bf2ce5 交付）。
〔superseded by 18f-B，2026-12-23：旧「驻留参考环物理范围仍是 nspin=1 / lda_pz（自旋/GGA
驻留环归后续卡）」已废。〕

**波函数从哪来**：``run`` 的返回不含本征矢，但其 ``calc_rho`` 是**公开注入点**。
:func:`reference_scf_with_wfc` 把 :func:`adm.scf.density.calc_rho_from_wfc` /
``calc_rho_from_wfc_spin`` 包一层只读捕获（每代每 k 各一次、只留最后一轮），因此本模块**不复制**
任何 SCF 逻辑，也不改 ``run`` 一行。

**口径**：``E_xc`` 与 ``Σ_s∫v_xc^s·ρ_s`` 直接取 ``result["energy_terms"]["xc"]`` /
``["rho_vxc"]``——解析应力的 XC 对角项因此与 run 的能量项**逐位同源**（禁另起炉灶算 XC）。
球内 ``ρ(G)`` / ``G+k`` / 球下标全部由 ``result["pws"]`` 与
:func:`adm.scf.planewave.enumerate_planewaves_at_k` 现推，与 SCF 的球选取同一规则。

``state`` 契约见 :func:`adm.scf.stress_analytic.calc_stress_analytic` 与
:mod:`adm.scf.stress_xc_spin`（增量键 ``xc`` / ``rho_spin_grid`` / ``grid_g_cart`` /
``grid_shape`` / ``xc_energy`` / ``rho_vxc_integral``）。``use_nlcc`` 只支持 ``False``：
``run`` 的返回不含芯密度网格（与 :mod:`adm.validation._stress_finite_difference` 两侧
统一关闭 NLCC 的口径一致）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from adm.io import read_upf

from .density import calc_rho_from_wfc, calc_rho_from_wfc_spin
from .planewave import enumerate_planewaves_at_k, fft_grid_to_g
from .driver import run
from .stress_multispecies import flat_species_tables, species_tables_list


def _capture_calc_rho(nspin, nk):
    """``calc_rho`` 注入包装：记录**最后一轮**逐 k 的网格系数与占据，再转调真核。

    ``run`` 每代按 k 序调用 ``calc_rho`` 恰 ``nk`` 次，故用一个 ``maxlen=nk`` 的滑动窗口
    即可只留最后一代（内存 O(nk·nbands·npt)，不随迭代数增长）；窗口内的顺序就是 k 序。

    Returns
        ``(capture, window)``：``capture`` 可直接作为 ``run(calc_rho=...)``；``window`` 是
        ``(coefficients, occupations)`` 的滑动窗口（跑完即最后一轮的逐 k 列表）。
    """
    kernel = calc_rho_from_wfc if nspin == 1 else calc_rho_from_wfc_spin
    window = deque(maxlen=int(nk))

    def capture(coefficients, occupations, volume, grid_shape):
        window.append((
            np.array(coefficients, dtype=np.complex128),
            np.array(occupations, dtype=np.float64),
        ))
        return kernel(coefficients, occupations, volume, grid_shape)

    return capture, window


def reference_scf_with_wfc(config: Mapping[str, Any], **scf_kwargs) -> tuple:
    """跑一次参考 :func:`adm.scf.run` 并只读捕获最后一轮球内波函数。

    Args
        config: ``run`` 的用户级输入（Å 契约，见 :mod:`adm.scf.input`）。
        **scf_kwargs: 透传 ``run``（``max_iter`` / ``tol_drho`` / ``tol_energy`` /
            ``smearing_sigma`` …）。``use_symmetry`` 必须显式 ``False``（``run`` 默认已翻转为
            ``True``；本模块按全 MP 网格的 k 序捕获波函数，ir-k 约化后的 k 序与之一致不了）。

    Returns
        ``(result, wavefunctions)``：``result`` 是 ``run`` 的返回 dict（**另附只读键**
        ``result["wavefunctions"] = wavefunctions``，供
        :func:`adm.scf.stress_analytic.stress_state_from_reference` 的单一入口转调）；
        ``wavefunctions[ik] = (coefficients, occupations)``，``coefficients`` 是**全网格**系数
        ``(nbands, npt)``（自旋时 ``(nspin, nbands, npt)``），``occupations`` 同前导维。

    Raises
        ValueError: ``use_symmetry`` 为真（k 序与全 MP 网格不符，无法逐 k 对齐）。
        RuntimeError: 捕获到的 k 数与 ``result["kpoints"]`` 不符（注入点被绕过）。
    """
    # 守卫读 ``run`` 的真实默认（wave-26 S1 翻转后默认 True）：缺省（未显式关）同样拒绝，
    # 否则全 MP 网格 k 序捕获会被 ir-k 约化静默打破（退化成 RuntimeError 而非设计 ValueError）。
    if bool(scf_kwargs.get("use_symmetry", True)):
        raise ValueError(
            "reference_scf_with_wfc 只支持 use_symmetry=False（需显式传 False）：波函数按全 MP "
            "网格 k 序捕获，对称约化后的 k 序与之不同"
        )
    nspin = int(config.get("nspin", 1))
    nk = int(np.prod(np.asarray(config["kmesh"], dtype=np.int64).reshape(-1)))
    capture, window = _capture_calc_rho(nspin, nk)
    result = run(dict(config), calc_rho=capture, **scf_kwargs)
    kpoints = result["kpoints"]
    n_kpoints = len(np.asarray(kpoints["weights"]).ravel())
    if len(window) != n_kpoints:
        raise RuntimeError(
            f"captured {len(window)} k-points but run reported "
            f"{n_kpoints}: the calc_rho injection point moved"
        )
    wavefunctions = list(window)
    result["wavefunctions"] = wavefunctions
    return result, wavefunctions


def _k_states(result, pws, wavefunctions, cutoff):
    """逐 k 组 ``k_states``（系数取其**自身** k 球、自旋通道拼到带轴；``k_weight`` 即 k 权重）。

    捕获到的是**全网格**系数（``calc_rho`` 的入参口径，球外为 0），故按该 k 的
    ``basis["sphere_index"]`` 取回球内——``k ≠ 0`` 时它与 Γ 球的 ``pws["sphere_index"]`` 不同
    （球随 k 移动），用错索引会静默取到球外零或别的 G。
    """
    kpoints = result["kpoints"]
    weights = np.asarray(kpoints["weights"], dtype=np.float64).ravel()
    k_cart = np.asarray(kpoints["k_cart"], dtype=np.float64).reshape(weights.size, 3)
    states = []
    for ik, (coefficients, occupations) in enumerate(wavefunctions):
        basis = enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], cutoff, k_cart[ik]
        )
        g_shifted = np.asarray(basis["gk_cart"], dtype=np.float64)
        sphere_coefficients = np.asarray(coefficients)[..., np.asarray(basis["sphere_index"])]
        if sphere_coefficients.shape[-1] != g_shifted.shape[0]:
            raise RuntimeError(
                f"k {ik}: wavefunction sphere {sphere_coefficients.shape[-1]} != "
                f"plane-wave sphere {g_shifted.shape[0]} (inconsistent cutoff/kpoint)"
            )
        states.append({
            "coefficients": sphere_coefficients.reshape(-1, g_shifted.shape[0]),
            "occupation": np.asarray(occupations, dtype=np.float64).reshape(-1),
            "g_shifted": g_shifted,
            "k_weight": float(weights[ik]),
        })
    return states


def stress_state_from_result(result: Mapping[str, Any], wavefunctions, *, use_nlcc=False) -> dict:
    """``run`` 结果 + :func:`reference_scf_with_wfc` 的波函数 → ``calc_stress_analytic`` 的 state。

    单物种回落到扁平键（与 ``stress_state_from_reference`` 逐键同义），多物种给
    ``species``（逐物种表）+ ``species_index``；自旋另给 ``rho_spin_grid``；``xc`` / 全网格谱
    入参 / 参考 SCF 的 XC 标量一并附上（见模块文档的"口径"）。

    Raises
        NotImplementedError: ``use_nlcc=True``（``run`` 返回无芯密度网格）。
        ValueError: 波函数个数与 k 点个数不符。
    """
    if use_nlcc:
        raise NotImplementedError(
            "stress_state_from_result 只支持 use_nlcc=False：run 的返回不含芯密度网格"
            "（rho_core 是 caller-owned 缓冲，参考 SCF 不返回它）"
        )
    config = result["config"]
    pws = result["pws"]
    cutoff = float(config["cutoff_hartree"])
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64).reshape(-1, 3)
    species_index = np.asarray(config["species_index"], dtype=np.int64)
    pseudopotentials = [read_upf(path) for path in config["pp_paths"]]
    tables = species_tables_list(pseudopotentials, use_nlcc=False)
    charges = np.array([tables[index]["valence_charge"] for index in species_index])
    sphere = np.asarray(pws["sphere_index"])
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    total_density = np.asarray(result["rho_grid"], dtype=np.float64)
    rho_g = fft_grid_to_g(total_density, grid_shape)
    state = {
        "cell": cell,
        "positions": positions,
        "charges": charges,
        "cutoff": cutoff,
        "volume": float(pws["volume"]),
        "g_cart": np.asarray(pws["g_cart"][sphere], dtype=np.float64),
        "rho_g": np.asarray(rho_g[sphere], dtype=np.complex128),
        "rho_grid": total_density,
        "k_states": _k_states(result, pws, wavefunctions, cutoff),
        "xc": str(config["xc"]),
        "grid_g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "grid_shape": grid_shape,
        "xc_energy": float(result["energy_terms"]["xc"]),
        "rho_vxc_integral": float(result["energy_terms"]["rho_vxc"]),
    }
    if result.get("rho_spin") is not None:
        state["rho_spin_grid"] = np.asarray(result["rho_spin"], dtype=np.float64)
    if len(tables) == 1:
        state.update(flat_species_tables(pseudopotentials[0], use_nlcc=False))
    else:
        state["species"] = tables
        state["species_index"] = species_index
    return state
