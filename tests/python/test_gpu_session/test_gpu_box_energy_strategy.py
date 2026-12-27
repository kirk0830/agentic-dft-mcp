"""W3-A（ADR-0085 D3）：GPU ``calc_energy(strategy="box")`` 跨轨一致、零大数组 D2H 与守卫硬门。

环境硬要求：``abk-gpu`` + 可用 CUDA 设备；模块导入即 ``assert gpu_available()``，全文件
0 failed / 0 skipped。
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from adm.scf.planewave_gpu import gpu_available  # noqa: E402

assert gpu_available(), "test_gpu_box_energy_strategy 需要可用 CUDA GPU"

import cupy  # noqa: E402

from adm.io import read_upf  # noqa: E402
from adm.scf.ewald import calc_ewald_energy  # noqa: E402
from adm.session import (  # noqa: E402
    calc_energy,
    init_box_cache,
    init_vloc_lr_g,
    set_positions_charges,
)
from adm.session._box_cache import box_cache_descriptor  # noqa: E402
from adm.session._box_energy import _band_weights  # noqa: E402
from adm.session._gpu.box_kb_act import _kb_box_device  # noqa: E402
from adm.session._gpu.box_vloc_act import _vloc_sr_box_device  # noqa: E402
from adm.session._layout import density_rows, gather_rows, wave_rows  # noqa: E402
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402
from adm.session._vloc_lr import vloc_lr_g_descriptor  # noqa: E402
from test_gpu_box_hpsi import POSITIONS, SHEAR, _build  # noqa: E402

LATTICE = 8.0
DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
SPECIES_INDEX = np.zeros(1, dtype=np.int32)


@pytest.fixture(scope="module")
def upf() -> dict:
    return read_upf(str(DATA))


@contextmanager
def _pair(upf: dict, cell: np.ndarray | None, refine: int, nband: int = 2):
    cpu = gpu = None
    try:
        cpu, _ = _build("threads", upf, cell=cell, refine=refine, nband=nband)
        gpu, _ = _build("gpu", upf, cell=cell, refine=refine, nband=nband)
        yield cpu, gpu
    finally:
        if gpu is not None and not gpu.closed:
            gpu.clean()
        if cpu is not None and not cpu.closed:
            cpu.clean()


def _common_state(upf: dict, cpu, gpu, occ: np.ndarray, nband: int = 2) -> tuple:
    """两轨写同一 ``wfc``/``evals``，并把同一份实空间密度喂入 ``calc_vh_vloc_vxc``。"""
    ng = int(wave_rows(cpu, 0).size)
    rng = np.random.default_rng(71)
    w0 = rng.standard_normal((nband, ng)) + 1j * rng.standard_normal((nband, ng))
    w0 = np.ascontiguousarray(w0 / np.linalg.norm(w0, axis=1, keepdims=True))
    evals = np.linspace(0.31, 0.57, nband)
    for s in (cpu, gpu):
        s.push_wfc(0, w0)
        s.push_evals(0, evals)
    cpu.rho_from_wfc(0, w0[: occ.size], occ)
    rho = gather_rows(np.asarray(cpu.rho_grid()), density_rows(cpu))
    out = None
    for s in (cpu, gpu):
        rt, exc, _vxc = calc_vh_vloc_vxc(s, rho, [upf], SPECIES_INDEX, POSITIONS)
        s.potential_grid()
        out = (rho, rt, exc)
    return w0, *out


def _ewald(cell: np.ndarray | None) -> float:
    lattice = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64)
    return calc_ewald_energy(lattice, POSITIONS, np.array([4.0]), 11.2)


@pytest.mark.parametrize(
    "cell_name,refine,kb_strategy,use_explicit_exc",
    [
        ("ortho", 1, "box_uniform", True),
        ("shear", 1, "box_spherical", True),
        ("ortho", 2, "box_spherical", False),
        ("shear", 2, "box_uniform", False),
    ],
)
def test_gpu_threads_box_energy_cross_track(
    upf: dict, cell_name: str, refine: int, kb_strategy: str, use_explicit_exc: bool
) -> None:
    cell = SHEAR if cell_name == "shear" else None
    with _pair(upf, cell, refine) as (cpu, gpu):
        occ = np.array([2.0, 2.0])
        w0, rho, rt, exc = _common_state(upf, cpu, gpu, occ)
        ewald = _ewald(cell)
        kw = dict(
            rho_val_grid=rho,
            entropy=0.25,
            smearing_sigma=0.015,
            number_of_bands=[2],
            strategy="box",
            kb_strategy=kb_strategy,
        )
        if use_explicit_exc:
            kw |= {"rho_total_grid": rt, "exc_grid": exc}
        cpu_e = calc_energy(cpu, [occ], np.array([1.0]), ewald, **kw)
        gpu_e = calc_energy(gpu, [occ], np.array([1.0]), ewald, **kw)
        assert set(gpu_e) == set(cpu_e) and len(gpu_e) == 10
        rels = {}
        for key in cpu_e:
            assert type(gpu_e[key]) is float and np.isfinite(gpu_e[key])
            rel = abs(gpu_e[key] - cpu_e[key]) / max(abs(cpu_e[key]), 1e-12)
            rels[key] = rel
            assert rel <= 1e-10, f"{cell_name} s={refine} {kb_strategy} {key}: {rel}"
        expected_e = (
            gpu_e["kinetic"] + gpu_e["vloc"] + gpu_e["hartree"]
            + gpu_e["xc"] + gpu_e["nonlocal"] + gpu_e["ewald"]
        )
        assert gpu_e["energy"] == expected_e
        assert gpu_e["free_energy"] == gpu_e["energy"] - 0.015 * 0.25
        # Rayleigh 同源：device 直接对 ψ 内积 <ψ|H_kb_box|ψ> 与 GPU nonlocal、threads Rayleigh 一致
        owner = gpu._impl
        ws = owner._open_workspace()
        desc = box_cache_descriptor(gpu)
        from adm.session._boxes import require_boxes  # noqa: PLC0415
        boxes = require_boxes(gpu)
        psi_dev = ws.array("wfc", 0)[:2]
        h_kb_d = _kb_box_device(owner, ws, 0, psi_dev, kb_strategy == "box_spherical", desc, boxes)
        ek_n = cupy.asnumpy(cupy.real(cupy.sum(psi_dev.conj() * h_kb_d, axis=1)))
        w_eff = _band_weights([occ], np.array([1.0]), [2])
        assert float(np.dot(w_eff, ek_n)) == pytest.approx(gpu_e["nonlocal"], rel=1e-13)
        h_sr_d = _vloc_sr_box_device(owner, ws, 0, psi_dev, desc, boxes)
        es_n = cupy.asnumpy(cupy.real(cupy.sum(psi_dev.conj() * h_sr_d, axis=1)))
        # GPU <ψ|H_sr_box|ψ> 逐带与 threads 同源，加权后对应 E_sr_box
        es_threads = _cpu_es_bands(cpu)
        for a, b in zip(es_n, es_threads):
            assert a == pytest.approx(b, rel=1e-12, abs=1e-12)
        assert float(np.dot(w_eff, es_n)) == pytest.approx(
            float(np.dot(w_eff, es_threads)), rel=1e-12, abs=1e-12
        )
        print(
            f"\n[xtrack] {cell_name} s={refine} {kb_strategy} explicit_exc={use_explicit_exc} "
            f"max_rel={max(rels.values()):.3e} (energy rel={rels['energy']:.3e}, "
            f"nonlocal rel={rels['nonlocal']:.3e})"
        )


def _cpu_es_bands(cpu) -> np.ndarray:
    grid_shape = (int(cpu.ngrid_x), int(cpu.ngrid_y), int(cpu.ngrid_z))
    npt = int(np.prod(grid_shape))
    ps = np.asarray(cpu.wfc(0))[:2]
    from adm.session._expression_box import vloc_sr_box  # noqa: PLC0415
    h_sr = vloc_sr_box(cpu, 0, ps, grid_shape, npt, wave_rows(cpu, 0))
    return np.real(np.sum(ps.conj() * h_sr, axis=1))


@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_gpu_zero_large_d2h_and_no_rebuild(upf: dict, kb_strategy: str, monkeypatch) -> None:
    with _pair(upf, None, 1) as (_cpu, gpu):
        occ = np.array([2.0, 2.0])
        w0, rho, rt, exc = _common_state(upf, _cpu, gpu, occ)
        # 预先跑一次确保惰性 plan 已建，计量稳态连续两次调用
        base_kw = dict(
            strategy="box", kb_strategy=kb_strategy, number_of_bands=[2], rho_val_grid=rho
        )
        ref = calc_energy(gpu, [occ], np.array([1.0]), _ewald(None), **base_kw)
        calls: list[int] = []
        state = {"in_asnumpy": 0}
        orig_asnumpy = cupy.asnumpy
        orig_get = cupy.ndarray.get

        def wrapped_asnumpy(arr, *args, **kwargs):
            state["in_asnumpy"] += 1
            try:
                calls.append(int(arr.nbytes))
                return orig_asnumpy(arr, *args, **kwargs)
            finally:
                state["in_asnumpy"] -= 1

        def wrapped_get(arr, *args, **kwargs):
            if state["in_asnumpy"] == 0:  # asnumpy 内部走的 .get 不重复计数
                calls.append(int(arr.nbytes))
            return orig_get(arr, *args, **kwargs)

        monkeypatch.setattr(cupy, "asnumpy", wrapped_asnumpy)
        try:
            monkeypatch.setattr(cupy.ndarray, "get", wrapped_get)
        except (TypeError, AttributeError):
            pass
        lr_b0 = vloc_lr_g_descriptor(gpu)["build_count"]
        bc_t0 = box_cache_descriptor(gpu)["table_build_count"]
        bc_s0 = box_cache_descriptor(gpu)["spline_build_count"]
        e1 = calc_energy(gpu, [occ], np.array([1.0]), _ewald(None), **base_kw)
        assert len(calls) <= 2, f"D2H 调用次数超限: {calls}"
        monkeypatch.undo()
        e2 = calc_energy(
            gpu, [occ], np.array([1.0]), _ewald(None), exc_grid=exc, rho_total_grid=rt, **base_kw
        )
        assert all(nbytes <= 256 for nbytes in calls), f"单次 D2H 字节超限: {calls}"
        assert sum(calls) <= 512 and calls, calls
        print(f"\n[d2h] {kb_strategy} calls_bytes={calls}")
        for key in e1:
            assert e1[key] == pytest.approx(ref[key], rel=1e-12, abs=1e-12), key
            assert abs(e2[key] - ref[key]) <= 1e-10 * max(1.0, abs(ref[key])), key
        assert vloc_lr_g_descriptor(gpu)["build_count"] == lr_b0
        assert box_cache_descriptor(gpu)["table_build_count"] == bc_t0
        assert box_cache_descriptor(gpu)["spline_build_count"] == bc_s0
        # 与 threads 同源值一致（证明 D2H 只回传标量且未丢项）
        kw_t = dict(strategy="box", kb_strategy=kb_strategy, number_of_bands=[2])
        t1 = calc_energy(_cpu, [occ], np.array([1.0]), _ewald(None), **kw_t)
        for key in t1:
            assert abs(e1[key] - t1[key]) <= 1e-10 * max(1.0, abs(t1[key])), key


def test_gpu_canonical_bitwise_and_guards(upf: dict, monkeypatch) -> None:
    with _pair(upf, None, 1) as (cpu, gpu):
        occ = np.array([2.0, 2.0])
        _w0, rho, rt, exc = _common_state(upf, cpu, gpu, occ)
        ewald = _ewald(None)
        kw = dict(rho_val_grid=rho, rho_total_grid=rt, exc_grid=exc, number_of_bands=[2])
        d1 = calc_energy(gpu, [occ], np.array([1.0]), ewald, **kw)
        d2 = calc_energy(gpu, [occ], np.array([1.0]), ewald, strategy="canonical", **kw)
        assert set(d1) == set(d2)
        for key in d1:
            assert d1[key] == d2[key] and type(d1[key]) is float, key
        # 调用盒能量后再查 canonical 仍逐位不变（盒能量无副作用）
        _b = calc_energy(gpu, [occ], np.array([1.0]), ewald, strategy="box", **kw)
        d3 = calc_energy(gpu, [occ], np.array([1.0]), ewald, **kw)
        for key in d1:
            assert d1[key] == d3[key], key
        with pytest.raises(ValueError, match="bogus"):
            calc_energy(gpu, [occ], np.array([1.0]), ewald, strategy="bogus")
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_energy(gpu, [occ], np.array([1.0]), ewald, strategy="box", kb_strategy="bogus")
        # nspin=2 正例（W6-1：合法 [ispin][ik] 嵌套 + 显式通道波函数/本征值 + (npt,2) 网格）
        npt = int(gpu.ngrid_x * gpu.ngrid_y * gpu.ngrid_z)
        rho_spin = np.full((npt, 2), 1.0 / float(gpu.volume))
        rho_xc2, exc2, vxc2 = calc_vh_vloc_vxc(
            gpu, rho_spin, [upf], SPECIES_INDEX, POSITIONS, spin_index=0
        )
        gpu.potential_grid()
        init_box_cache(gpu, [upf])
        init_vloc_lr_g(gpu, "mask")
        w2 = np.array(gpu.wfc(0))
        ev2 = np.array(gpu.evals(0))
        spin_energy = calc_energy(
            gpu, [[np.array([1.0])], [np.array([1.0])]], np.array([1.0]), ewald,
            strategy="box", nspin=2, rho_val_grid=rho_spin, rho_total_grid=rho_xc2,
            exc_grid=exc2, vxc_grid=vxc2, number_of_bands=[[1], [1]],
            wfc_by_channel=[[w2[:1]], [w2[1:2]]],
            evals_by_channel=[[ev2[:1]], [ev2[1:2]]],
        )
        assert np.isfinite(spin_energy["energy"])
        monkeypatch.setattr(gpu._impl, "use_nlcc", True, raising=False)
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            calc_energy(gpu, [occ], np.array([1.0]), ewald, strategy="box")
        monkeypatch.undo()
    # 缺 vloc_lr_g 与 positions 指纹守卫（GPU 轨口径与 threads 一致）
    with _pair_missing_vloc_lr(upf) as gpu:
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            calc_energy(gpu, [np.array([2.0, 2.0])], np.array([1.0]), ewald, strategy="box")
    with _pair(upf, None, 1) as (_c, gpu2):
        set_positions_charges(gpu2, POSITIONS + np.array([[0.19, 0.0, 0.0]]), np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            calc_energy(gpu2, [occ], np.array([1.0]), ewald, strategy="box")


@contextmanager
def _pair_missing_vloc_lr(upf: dict):
    # _build 的 with_vloc_lr=False 跳过 init_vloc_lr_g，但已建好盒缓存
    gpu, _ = _build("gpu", upf, cell=None, refine=1, nband=2, with_vloc_lr=False)
    try:
        yield gpu
    finally:
        if not gpu.closed:
            gpu.clean()
