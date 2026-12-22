"""wave-25/G8：GPU box 力分项同代数门（合成隔离：局域 / NLCC / Ewald / KB 盒二次型）。

每档用最小合成会话隔离一项代数（零电荷 ⇒ Ewald 0；零密度 ⇒ 局域 0；零占据 ⇒ KB 0），
两轨同输入（同推密度/场/ψ/耦合块）⇒ **GPU box 力 vs CPU box 力 ≤1e-12**（ADR-0067 D2
跨轨地板，实测打印，禁机器精度宣称）。真实 H₂ 态的地板/FD/计数/守卫见
:mod:`test_gpu_box_forces`。
"""

from __future__ import annotations

import numpy as np
import pytest
from box_force_cases import (
    PP_C,
    PP_H,
    SYNTH_DELTA,
    SYNTH_POSITIONS,
    TOL,
    box_call,
    box_setup,
    empty_occ,
    gaussian,
    kb_only_session,
    pair,
    push_rho,
    same,
    synthetic_session,
)
from gpu_cases import gpu_only

from adm.session import set_positions_charges
from adm.session._forces_box import _kb_box_projection_gradient
from adm.session._gpu.box_forces import kb_box_projection_gradient
from adm.session._layout import density_rows, scatter_rows

pytestmark = gpu_only


def test_gpu_box_local_force_matches_cpu() -> None:
    """局域力（borrow rho_g 场）：GPU box vs CPU box ≤1e-12＋GPU 重复逐位。"""
    cpu, gpu, bag = pair(PP_H)
    try:
        ang_c = synthetic_session(cpu, bag, SYNTH_POSITIONS, presence=0)
        ang_g = synthetic_session(gpu, bag, SYNTH_POSITIONS, presence=0)
        field = gaussian(cpu, SYNTH_POSITIONS + SYNTH_DELTA, 1.2, 2.0)
        for session in (cpu, gpu):
            push_rho(session, field)
            box_setup(session, bag, rc=4.5, refine=1, width=8)
        cpu_force = box_call(cpu, ang_c, 0, empty_occ())
        gpu_force = box_call(gpu, ang_g, 0, empty_occ())
        deviation = same(gpu_force, cpu_force)
        repeat = box_call(gpu, ang_g, 0, empty_occ())
        print(
            f"GPU_G8_LOCAL cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
            f"rel={deviation:.3e} abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
        )
        assert np.all(np.isfinite(gpu_force))
        assert float(np.max(np.abs(cpu_force))) > 1e-6  # 有区分度
        assert deviation <= TOL
        assert repeat.tobytes() == gpu_force.tobytes()
    finally:
        cpu.clean()
        gpu.clean()


def test_gpu_box_nlcc_force_matches_cpu() -> None:
    """NLCC 力（borrow vxc_g 场，rho 零）：GPU box vs CPU box ≤1e-12。"""
    cpu, gpu, bag = pair(PP_C)
    try:
        ang_c = synthetic_session(cpu, bag, SYNTH_POSITIONS, presence=1)
        ang_g = synthetic_session(gpu, bag, SYNTH_POSITIONS, presence=1)
        vxc = gaussian(cpu, SYNTH_POSITIONS + SYNTH_DELTA, 1.2, 1.0)
        for session in (cpu, gpu):
            session.push_vxc_grid(scatter_rows(vxc, density_rows(session), int(vxc.size)))
            box_setup(session, bag, rc=4.5, refine=1, width=8)
        cpu_force = box_call(cpu, ang_c, 1, empty_occ())
        gpu_force = box_call(gpu, ang_g, 1, empty_occ())
        deviation = same(gpu_force, cpu_force)
        print(
            f"GPU_G8_NLCC cpu_max={float(np.max(np.abs(cpu_force))):.6e} rel={deviation:.3e} "
            f"abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
        )
        assert np.all(np.isfinite(gpu_force))
        assert float(np.max(np.abs(cpu_force))) > 1e-6
        assert deviation <= TOL
    finally:
        cpu.clean()
        gpu.clean()


def test_gpu_box_ewald_force_matches_cpu() -> None:
    """Ewald 小表项（vloc 清零、无 KB）：GPU box vs CPU box ≤1e-12（同输入同 alpha 规则）。"""
    cpu, gpu, bag = pair(PP_H)
    try:
        ang_c = synthetic_session(cpu, bag, SYNTH_POSITIONS, presence=0)
        ang_g = synthetic_session(gpu, bag, SYNTH_POSITIONS, presence=0)
        charges = np.ones(int(SYNTH_POSITIONS.shape[0]), dtype=np.float64)
        for session in (cpu, gpu):
            set_positions_charges(session, SYNTH_POSITIONS, charges)  # 恢复电荷 ⇒ Ewald 非零
            vloc = np.asarray(session.vloc_form_factor(0), dtype=np.complex128)
            session.push_vloc_form_factor(0, np.zeros_like(vloc))
            box_setup(session, bag, rc=4.5, refine=1, width=8)
        cpu_force = box_call(cpu, ang_c, 0, empty_occ())
        gpu_force = box_call(gpu, ang_g, 0, empty_occ())
        deviation = same(gpu_force, cpu_force)
        print(
            f"GPU_G8_EWALD cpu_max={float(np.max(np.abs(cpu_force))):.6e} rel={deviation:.3e} "
            f"abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
        )
        assert np.all(np.isfinite(gpu_force))
        assert float(np.max(np.abs(cpu_force))) > 1e-4
        assert deviation <= TOL
    finally:
        cpu.clean()
        gpu.clean()


def test_gpu_box_kb_force_and_projection_match_cpu() -> None:
    """KB 盒求积项：projection/gradient device vs CPU 装配＋box 力 vs CPU ≤1e-12。"""
    cpu, gpu, bag = pair(PP_H)
    try:
        ang_c, occ = kb_only_session(cpu, bag)
        ang_g, _ = kb_only_session(gpu, bag)
        for session in (cpu, gpu):
            box_setup(session, bag, rc=4.5, refine=1, width=8)
        desc_c = cpu.box_cache_descriptor()
        desc_g = gpu.box_cache_descriptor()
        proj_c, grad_c = _kb_box_projection_gradient(cpu, cpu._impl, desc_c, occ[0])
        proj_g, grad_g = kb_box_projection_gradient(gpu._impl, desc_g, occ[0])
        cupy = gpu._impl._open_workspace().cupy
        proj_dev = np.asarray(cupy.asnumpy(proj_g))
        grad_dev = np.asarray(cupy.asnumpy(grad_g))
        proj_gap = same(proj_dev, np.asarray(proj_c))
        grad_gap = same(grad_dev, np.asarray(grad_c))
        cpu_force = box_call(cpu, ang_c, 0, occ)
        gpu_force = box_call(gpu, ang_g, 0, occ)
        force_gap = same(gpu_force, cpu_force)
        print(
            f"GPU_G8_KB proj_rel={proj_gap:.3e} grad_rel={grad_gap:.3e} "
            f"cpu_max={float(np.max(np.abs(cpu_force))):.6e} rel={force_gap:.3e} "
            f"abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
        )
        assert proj_dev.shape == np.asarray(proj_c).shape
        assert grad_dev.shape == np.asarray(grad_c).shape
        assert proj_gap <= TOL and grad_gap <= TOL
        assert np.all(np.isfinite(gpu_force))
        assert float(np.max(np.abs(cpu_force))) > 1e-9
        assert force_gap <= TOL
    finally:
        cpu.clean()
        gpu.clean()
