"""I55c：GPU 轨 NLCC 应力⑦ 守卫（``fill_vxc_g`` 入口 / staging 入口）＋非 resident 诚实拒。

覆盖：pbe run+显式 push 后 staging/fill_vxc_g 拒、nspin2 run 后 staging/fill_vxc_g 拒、
GPU 非 resident ``get_or_gather`` 拒（指路 ``fill_vxc_g``）。纯 push 放行由既有
``test_gpu_stress_species_staging.py`` 活路用例零改动覆盖。
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session
from test_gpu_box_borrow import CUTOFF, POSITIONS, _gaussian, _npt, _prepare

from adm.scf.stress_analytic import ewald_reference
from adm.session import calc_vh_vloc_vxc, fill_forces_staging, init_stress_staging
from adm.session._box_borrow import get_or_gather
from adm.session._layout import density_rows, scatter_rows
from adm.session._stress import _stress_device_face, allocate_stress

pytestmark = gpu_only


def _gpu_ready(gpu) -> tuple[dict, np.ndarray]:
    """最小合法 GPU 备料链（复用 ``test_gpu_box_borrow._prepare`` + 真电荷/局域表）。"""
    bag, index = _prepare(gpu)
    fill_forces_staging(gpu, [bag], index, POSITIONS)
    return bag, index


def _ewald(gpu, bag: dict, index: np.ndarray) -> dict:
    charges = np.asarray(gpu.charges(), dtype=np.float64).ravel()
    cell = np.asarray(gpu.lattice(), dtype=np.float64).reshape(3, 3)
    return ewald_reference(cell, POSITIONS, charges, 4.0 * CUTOFF, float(gpu.volume))


def _core(gpu) -> np.ndarray:
    return 0.1 + 0.05 * np.roll(_gaussian(gpu, POSITIONS[1], 1.0, 1.0), 3)


def test_gpu_pbe_run_then_push_rejects_nlcc_fill_vxc_g() -> None:
    """pbe run 后显式 push_vxc_grid 抹 meta.xc，run 级 xc 仍拒（staging + fill_vxc_g 入口）。"""
    with gpu_session() as gpu:
        bag, index = _gpu_ready(gpu)
        density = _gaussian(gpu, POSITIONS[0], 1.2, 2.0)
        core = _core(gpu)
        calc_vh_vloc_vxc(
            gpu, density, [bag], index, POSITIONS, rho_core_grid=core, xc="pbe"
        )
        npt = _npt(gpu)
        gpu.push_vxc_grid(scatter_rows(np.zeros(npt), density_rows(gpu), npt))
        assert gpu._vxc_state["xc"] == "pbe"
        ewald = _ewald(gpu, bag, index)
        allocate_stress(gpu, float(ewald["alpha"]))
        charges = np.asarray(gpu.charges(), dtype=np.float64).ravel()
        with pytest.raises(NotImplementedError, match="pbe"):
            init_stress_staging(
                gpu, bag, POSITIONS, charges, ewald, use_nlcc=True, rho_core_grid=core
            )
        face = _stress_device_face(gpu)
        with pytest.raises(NotImplementedError, match="pbe"):
            face.fill_vxc_g(core, gpu)


def test_gpu_nspin2_run_rejects_nlcc_fill_vxc_g() -> None:
    """nspin=2 run（lda_pz）仍拒（staging + fill_vxc_g 入口）。"""
    with gpu_session() as gpu:
        bag, index = _gpu_ready(gpu)
        density = _gaussian(gpu, POSITIONS[0], 1.2, 2.0)
        spin_density = np.stack((0.6 * density, 0.4 * density), axis=-1)
        core = _core(gpu)
        calc_vh_vloc_vxc(
            gpu,
            spin_density,
            [bag],
            index,
            POSITIONS,
            rho_core_grid=core,
            xc="lda_pz",
            spin_index=0,
        )
        assert gpu._vxc_state["nspin"] == 2
        ewald = _ewald(gpu, bag, index)
        allocate_stress(gpu, float(ewald["alpha"]))
        charges = np.asarray(gpu.charges(), dtype=np.float64).ravel()
        with pytest.raises(NotImplementedError, match="nspin=2"):
            init_stress_staging(
                gpu, bag, POSITIONS, charges, ewald, use_nlcc=True, rho_core_grid=core
            )
        face = _stress_device_face(gpu)
        with pytest.raises(NotImplementedError, match="nspin=2"):
            face.fill_vxc_g(core, gpu)


def test_gpu_non_resident_vxc_borrow_rejects_pointing_to_fill_vxc_g() -> None:
    """GPU 非 resident（rho_core 不同代）get_or_gather 诚实拒并指路 fill_vxc_g。"""
    with gpu_session() as gpu:
        bag, index = _gpu_ready(gpu)
        density = _gaussian(gpu, POSITIONS[0], 1.2, 2.0)
        core = _core(gpu)
        calc_vh_vloc_vxc(
            gpu, density, [bag], index, POSITIONS, rho_core_grid=core, xc="lda_pz"
        )
        other = 0.2 + 0.03 * _gaussian(gpu, POSITIONS[0], 1.0, 1.0)
        with pytest.raises(NotImplementedError, match="fill_vxc_g"):
            get_or_gather(gpu, "vxc", rho_core_grid=other)
