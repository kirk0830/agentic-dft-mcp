"""25e-2d：多物种 GPU 共享应力驱动能力分支验收（热路径零 host 快照 + 驱动切换对照）。

被测：``adm.session._stress_species`` 的 GPU 能力分支（设备核自供 becp/局域/NLCC 能量标量、
快照消解）与旧 host 标量注入路径的等价性；构型/夹具复用 ``test_gpu_stress_species`` 的
``stage``（Si+C 闪锌矿 / H2+Si 三斜，紧收敛参考态）。

两条腿：

1. **不读 G 规模 host 快照**（scope 1/2/3/5）：``stress_terms`` 运行期间 ``wfc``/``kb_p``/
   ``rho_g``/``stress_g_cart``/``stress_vxc_g``/``stress_structure_factor``/``stress_g_squared``
   访问器零调用（GPU 分支全部从驻留 device 场自供）。
2. **驱动切换前后对照**（门 ``1e-12``）：同一 session 上以旧 host 驱动口径（显式 becp /
   参考能量标量 / host NLCC 能量）调同一批 device 原语，与 GPU 能力分支（传 ``None``）逐项
   对照并打印实测 ``max|Δ|``。
"""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from gpu_cases import gpu_only
from test_gpu_stress_species import TERM_NAMES, _impl, stage

from adm.scf.stress_analytic import calc_stress_nlcc_core_energy
from adm.session._stress import (
    _ewald_reciprocal_energy,
    core_radial_tables,
    stress_g_cart_rows,
    stress_terms,
    voigt_to_matrix,
)
from adm.session._stress_species import _local_energies, _species_columns

pytestmark = gpu_only

#: 驱动切换前后（device 核同源；实测 ~1e-15 标量差）容差门（25e-2d 卡面）。
SWITCH_TOL = 1e-12


def test_driver_gpu_branch_avoids_host_g_snapshots(stage) -> None:
    """多物种 GPU 驱动热路径不读 G 规模 host 快照（becp/逐物种局域/NLCC 能量 device 自供）。"""
    session = stage["session"]
    impl = _impl(session)
    names = (
        "wfc",
        "kb_p",
        "rho_g",
        "stress_g_cart",
        "stress_vxc_g",
        "stress_structure_factor",
        "stress_g_squared",
    )
    with ExitStack() as stack:
        spies = {
            name: stack.enter_context(patch.object(impl, name, wraps=getattr(impl, name)))
            for name in names
        }
        terms = stress_terms(
            session,
            stage["occupations"],
            stage["kweights"],
            stage["reference"]["energy_terms"],
            stage["angular"],
            ewald=stage["ewald"],
            use_nlcc=True,
        )
    assert all(spy.call_count == 0 for spy in spies.values()), {
        name: spy.call_count for name, spy in spies.items() if spy.call_count
    }
    assert float(np.max(np.abs(np.asarray(terms.total)))) > 1e-3


def test_driver_device_branch_matches_explicit_host_scalar_feed(stage) -> None:
    """多物种 GPU 能力分支（传 ``None``）与旧 host 标量注入路径对照：``max|Δ| <= 1e-12``。"""
    session = stage["session"]
    impl = _impl(session)
    occupations = stage["occupations"]
    kweights = stage["kweights"]
    energies = stage["reference"]["energy_terms"]
    ewald = stage["ewald"]

    def term(status_6) -> np.ndarray:
        status, stress_6 = status_6
        assert int(status) == 0
        return voigt_to_matrix(stress_6)

    kinetic = np.zeros((3, 3))
    nonlocal_kb = np.zeros((3, 3))
    columns = _species_columns(impl, len(stage["bags"]))
    for ik, occupation in enumerate(occupations):
        weight = float(kweights[ik])
        kinetic += weight * term(impl.stress_kinetic(ik, occupation))
        coefficients = np.asarray(session.wfc(ik), dtype=np.complex128)[: occupation.size]
        projectors = np.asarray(session.kb_p(ik), dtype=np.complex128)
        for kappa, angular in enumerate(stage["angular"]):
            overlap = coefficients @ np.conj(projectors[:, columns[kappa]])
            nonlocal_kb += weight * term(
                impl.stress_nonlocal(
                    int(ik), occupation, [np.asarray(angular, dtype=np.int32)], overlap, kappa
                )
            )
    g_cart = stress_g_cart_rows(session)
    rho_g = np.asarray(session.rho_g(), dtype=np.complex128)
    local_old = np.zeros((3, 3))
    for kappa, energy in enumerate(_local_energies(impl, g_cart, rho_g)):
        local_old += term(impl.stress_local(energy, kappa))
    nlcc_old = np.zeros((3, 3))
    vxc_g = np.asarray(session.stress_vxc_g(), dtype=np.complex128)
    for kappa, bag in enumerate(stage["bags"]):
        core = np.asarray(impl.stress_core_radial(kappa), dtype=np.float64)
        if not np.any(core):
            continue
        tables = core_radial_tables(
            impl.pwproj_grid_radius(kappa), impl.pwproj_grid_weights(kappa), core
        )
        energy = calc_stress_nlcc_core_energy(
            g_cart, vxc_g, np.asarray(impl.stress_structure_factor(kappa)), tables
        )
        nlcc_old += term(impl.stress_nlcc(energy, kappa))
    g_count = int(np.asarray(ewald["g_cart"]).reshape(-1, 3).shape[0])
    pair_count = int(np.asarray(ewald["pair_distances"]).reshape(-1).size)
    old = {
        "kinetic": kinetic,
        "nonlocal_kb": nonlocal_kb,
        "hartree": term(impl.stress_hartree(float(energies["hartree"]))),
        "xc": term(impl.stress_xc(float(energies["xc"]))),
        "local": local_old,
        "ewald": term(
            impl.stress_ewald(
                _ewald_reciprocal_energy(ewald), float(ewald["total_charge"]), g_count, pair_count
            )
        ),
        "nlcc": nlcc_old,
    }
    new = stage["with_nlcc"].terms()
    deviations = {
        name: float(np.max(np.abs(np.asarray(new[name]) - old[name])))
        for name in TERM_NAMES + ("nlcc",)
    }
    assert max(deviations.values()) <= SWITCH_TOL, deviations
    print(f"[25e-2d] 多物种 GPU 驱动切换前后 max|Δ| = {max(deviations.values()):.3e} {deviations}")
