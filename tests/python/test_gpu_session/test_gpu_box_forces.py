"""wave-25/G8：GPU 轨 box 力 device 装配（part1-only＋KB 盒二次型＋FD 锚）。

构型（阶段 A：正交胞＋Γ-only＋nspin1＋lda_pz＋单物种）：真实 H₂ 态（20 Bohr 胞、
H.LDA.UPF，两个相距 10.4 Bohr 的 H）供 s 地板 / canonical 逐位 / 同态跨轨 / FD 锚 /
计数见证；合成分项隔离门见 :mod:`test_gpu_box_force_synthetics`，共享夹具见
:mod:`box_force_cases`。

覆盖硬门：
1. **KB 盒求积 s 地板**（ADR-0067 D2，禁机器精度宣称）：box vs canonical 误差 s=1 ≤2e-6、
   s=2 < s=1/2（实测打印）；同态重复逐位。
2. **缺省 canonical 逐位不变**（GPU hotops 路）＋**阶段 A 守卫**保持（非 Γ / 缺盒 / 缺缓存 /
   缺 spectral / 球格点未 setup / positions 变指纹 / 物种聚簇序↔通道表↔presence 对账）。
3. **GPU box 力 vs CPU box 力同态回放 ≤1e-12**（GPU 收敛态推到 threads，整力含局域＋KB＋Ewald）。
4. **FD 锚力**（`validate_forces_fd` 缺省步长 1e-4 Å，0.1 eV/Å 档；沿 `test_box_forces` 先例）。
5. **计量见证（计数法禁计时）**：borrow 命中率（hits/misses/refused；rho 直取零 FFT ——
   `planewave_gpu.fft_grid_to_g` 0 次）／β·Y 球表＋梯度表＋球权**免 host 快照**（host 访问器
   0 次、device 槽直读）／求积 band-chunk 峰值（`box_quadrature_peak_bytes`）／零重建／
   无 G 规模 D2H／`vram_bytes` 记账、禁 `ng×ng`。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

import numpy as np
import pytest
from box_force_cases import (
    ALPHA_SENTINEL,
    CUTOFF,
    EV_PER_HARTREE_BOHR,
    H2_LENGTH,
    H2_POS_BOHR,
    PP_H,
    REAL_BOX_FLOOR,
    SPH_ORDERS,
    SYNTH_POSITIONS,
    TOL,
    angular,
    box_setup,
    empty_occ,
    push_kb_coupling,
    same,
    synthetic_session,
)
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.scf import BOHR_PER_ANGSTROM
from adm.scf.ewald import _select_alpha
from adm.scf.input import prepare_input
from adm.session import (
    init_box_cache,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    reference_scf,
    set_positions_charges,
)
from adm.session._box_borrow import box_borrow_descriptor
from adm.session._box_cache import BoxCacheOps
from adm.session._boxes import BoxOps
from adm.session._gpu.accessors import ViewAccessors
from adm.session._gpu.box_quadrature import box_quadrature_descriptor
from adm.session._staging import fill_forces_staging
from adm.validation import validate_forces_fd

pytestmark = gpu_only


# --------------------------------------------------------------- 真实 H₂ 态：地板 / FD


def _h2_config() -> dict:
    length_ang = H2_LENGTH / BOHR_PER_ANGSTROM
    return {
        "cell": np.diag([length_ang] * 3),
        "atoms": {"symbols": ["H", "H"], "positions": H2_POS_BOHR / BOHR_PER_ANGSTROM},
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF,
        "xc": "lda_pz",
        "pp_path": str(PP_H),
    }


@pytest.fixture(scope="module")
def h2_state() -> dict:
    """真实 H₂ 收敛态（GPU 轨）：状态快照供 box 力/地板/FD/同态回放共用。"""
    bag = read_upf(str(PP_H))
    config = _h2_config()
    session = Session(backend="gpu")
    result = reference_scf(
        session, prepare_input(config), max_iter=100, tol_drho=1e-9, tol_energy=1e-9,
        smearing_sigma=0.02,
    )
    ang = angular(bag)
    occupation = result["occupation"]
    occ_list = occupation if isinstance(occupation, list) else [np.asarray(occupation)]
    charges = np.asarray(session.charges(), dtype=np.float64)
    alpha = _select_alpha(
        float(np.sum(charges)), np.sqrt(2.0 * float(session.forces_cutoff_rho_hartree))
    )
    state = {
        "session": session,
        "config": config,
        "bag": bag,
        "angular": ang,
        "species_index": np.asarray(prepare_input(config)["species_index"], dtype=np.int32),
        "occupations": [np.asarray(item, dtype=np.float64) for item in occ_list],
        "kweights": np.asarray(result["kpoints"]["weights"], dtype=np.float64),
        "alpha": float(alpha),
        "presence": np.array([0], dtype=np.uint8),
        "positions": np.asarray(session.positions(), dtype=np.float64),
        "charges": charges,
        "rho_g": np.asarray(session.rho_g(), dtype=np.complex128),
        "wfc": np.asarray(session.wfc(0), dtype=np.complex128),
        "kb_block": np.asarray(session.kb_c_block(0), dtype=np.float64),
    }
    try:
        yield state
    finally:
        session.clean()


def _h2_forces(state: dict, strategy: str) -> np.ndarray:
    status, forces = state["session"].forces(
        state["species_index"], [state["angular"]], state["presence"],
        state["occupations"], state["kweights"], state["alpha"], strategy=strategy,
    )
    assert status.name == "OK", status
    return np.asarray(forces, dtype=np.float64)


def test_gpu_box_s_floor_canonical_bitwise_and_repeat(h2_state: dict) -> None:
    """s 地板（s=1 ≤2e-6、s=2 < s=1/2）＋缺省 canonical 逐位不变＋同态重复逐位。"""
    session, bag = h2_state["session"], h2_state["bag"]
    canonical = _h2_forces(h2_state, "canonical")
    status, default = session.forces(
        h2_state["species_index"], [h2_state["angular"]], h2_state["presence"],
        h2_state["occupations"], h2_state["kweights"], h2_state["alpha"],
    )
    assert status.name == "OK"
    assert np.asarray(default).tobytes() == canonical.tobytes()
    errors: dict[int, float] = {}
    for refine in (1, 2):
        box_setup(session, bag, rc=4.0, refine=refine, width=8, orders=SPH_ORDERS)
        box = _h2_forces(h2_state, "box")
        error = float(np.max(np.abs(box - canonical)))
        errors[refine] = error
        print(
            f"GPU_G8_S_FLOOR refine={refine} max_diff={error:.3e} Ha/Bohr "
            f"({error * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
        )
        assert 0.0 < error <= REAL_BOX_FLOOR  # s 地板钉死（ADR-0067 D2，禁机器精度）
    assert errors[2] < errors[1] / 2.0
    box_setup(session, bag, rc=4.0, refine=1, width=8, orders=SPH_ORDERS)
    first = _h2_forces(h2_state, "box")
    second = _h2_forces(h2_state, "box")
    assert first.tobytes() == second.tobytes()


def _replay_cpu_box_force(state: dict) -> np.ndarray:
    """把 GPU 收敛态同一批驻留量推到 threads 会话（同几何/同表）→ CPU box 力。"""
    bag = state["bag"]
    ang = state["angular"]
    positions = state["positions"]
    natom = int(positions.shape[0])
    mesh = int(np.asarray(bag["mesh"]["r"]).size)
    cpu = Session(backend="threads")
    try:
        cpu.setup((np.eye(3) * H2_LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
        cpu.allocate_eigensolve(int(state["wfc"].shape[0]), 2)
        cpu.allocate_kb(ang, natom)
        cpu.allocate_rho()
        cpu.allocate_potential()
        cpu.allocate_forces(
            natom, [ang], [mesh], state["presence"], state["species_index"], 4.0 * CUTOFF
        )
        cpu.push_positions(positions)
        set_positions_charges(cpu, positions, state["charges"])
        init_kbproj_vloc_core_tables(cpu, [bag])
        init_pwproj_tables(cpu, [bag])
        cpu.push_wfc(0, state["wfc"])
        cpu.push_rho_g(state["rho_g"])
        push_kb_coupling(cpu, state["kb_block"])
        box_setup(cpu, bag, rc=4.0, refine=1, width=8, orders=SPH_ORDERS)
        status, forces = cpu.forces(
            state["species_index"], [ang], state["presence"], state["occupations"],
            state["kweights"], state["alpha"], strategy="box",
        )
        assert status.name == "OK", status
        return np.asarray(forces, dtype=np.float64)
    finally:
        cpu.clean()


def test_gpu_box_force_matches_cpu_on_identical_state(h2_state: dict) -> None:
    """同态回放：GPU box 力 vs CPU box 力（局域＋KB＋Ewald 全项）≤1e-12。"""
    session, bag = h2_state["session"], h2_state["bag"]
    box_setup(session, bag, rc=4.0, refine=1, width=8, orders=SPH_ORDERS)
    gpu_force = _h2_forces(h2_state, "box")
    cpu_force = _replay_cpu_box_force(h2_state)
    deviation = same(gpu_force, cpu_force)
    print(
        f"GPU_G8_CROSS cpu_max={float(np.max(np.abs(cpu_force))):.6e} rel={deviation:.3e} "
        f"abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert float(np.max(np.abs(cpu_force))) > 1e-6
    assert deviation <= TOL


def test_gpu_box_force_fd_anchor(h2_state: dict) -> None:
    """FD 锚：box 力 vs 全局 FD 力（`validate_forces_fd`，缺省 1e-4 Å 步长 / 0.1 eV/Å 档）。"""
    session, bag = h2_state["session"], h2_state["bag"]
    box_setup(session, bag, rc=4.0, refine=1, width=8, orders=SPH_ORDERS)
    box = _h2_forces(h2_state, "box")
    result = validate_forces_fd(
        h2_state["config"],
        components=[(0, 2)],
        scf_kwargs={"smearing_sigma": 0.02, "use_symmetry": False},
    )
    finite_difference = np.asarray(result.finite_difference_force, dtype=np.float64)
    deviation = float(abs(box[0, 2] - finite_difference[0, 2]))
    print(
        f"GPU_G8_FD box={box[0, 2]:.6e} fd={finite_difference[0, 2]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr ({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang) "
        f"step={result.step_angstrom}"
    )
    assert deviation <= 0.1 / EV_PER_HARTREE_BOHR
    assert result.passed


# --------------------------------------------------------------- 计量见证（计数法）


def test_gpu_box_force_counts_borrow_no_snapshot_band_chunk(h2_state: dict, monkeypatch) -> None:
    """计数见证：borrow 命中/rho 零 FFT／β·Y·梯度表免快照／无 G 规模 D2H／band-chunk／零重建。"""
    import adm.scf.planewave_gpu as planewave_gpu  # noqa: PLC0415
    import cupy  # noqa: PLC0415
    from adm.session._gpu.workspace import GpuWorkspace  # noqa: PLC0415

    session, bag = h2_state["session"], h2_state["bag"]
    box_setup(session, bag, rc=4.0, refine=1, width=8, orders=SPH_ORDERS)
    _h2_forces(h2_state, "box")  # 预热 borrow 槽（同态命中）
    owner = session._impl
    workspace = owner._open_workspace()
    npt = int(workspace.npt)
    ng = int(np.asarray(session.map_wave(0).g_index_glb).size)
    rank = int(np.asarray(session.box_cache_descriptor()["kb_flat_index"]).size)
    borrow_before = box_borrow_descriptor(session)
    cache_before = session.box_cache_descriptor()
    window_before = int(session.box_spectral_descriptor()["window_build_count"])
    slots_before = set(workspace._data)
    vram_before = int(workspace.vram_bytes())
    calls: dict[str, object] = {
        "asnumpy": [], "asarray": [], "slots": [], "host": [], "grid_to_g": 0, "psinkr": 0,
    }

    def _forbid_host(name: str):
        def wrapper(*args, **kwargs):
            del args, kwargs
            calls["host"].append(name)
            raise AssertionError(f"box 力 device 装配不得调 host 快照访问器 {name}")

        return wrapper

    for owner_cls, names in (
        (BoxCacheOps, ("box_beta_y_spherical", "box_beta_y_gradient")),
        (BoxOps, ("box_spherical_weights",)),
        (ViewAccessors, ("rho_g", "wfc", "kb_p", "positions")),
    ):
        for name in names:
            monkeypatch.setattr(owner_cls, name, _forbid_host(name))

    real_array = GpuWorkspace.array
    real_asnumpy = cupy.asnumpy
    real_asarray = cupy.asarray
    real_fft_grid_to_g = planewave_gpu.fft_grid_to_g

    def count_array(self, name, index=None):
        calls["slots"].append(str(name))
        return real_array(self, name, index)

    def count_asnumpy(array, *args, **kwargs):
        calls["asnumpy"].append(int(array.size))
        return real_asnumpy(array, *args, **kwargs)

    def count_asarray(obj, *args, **kwargs):
        if not isinstance(obj, cupy.ndarray):
            calls["asarray"].append(int(np.asarray(obj).size))
        return real_asarray(obj, *args, **kwargs)

    def count_grid_to_g(*args, **kwargs):
        calls["grid_to_g"] += 1
        return real_fft_grid_to_g(*args, **kwargs)

    def forbid_psinkr(self, ik, iband):
        calls["psinkr"] += 1
        raise AssertionError("GPU box 力不得调 psinkr")

    monkeypatch.setattr(GpuWorkspace, "array", count_array)
    monkeypatch.setattr(cupy, "asnumpy", count_asnumpy)
    monkeypatch.setattr(cupy, "asarray", count_asarray)
    monkeypatch.setattr(planewave_gpu, "fft_grid_to_g", count_grid_to_g)
    monkeypatch.setattr(type(owner), "ensure_psinkr", forbid_psinkr)

    box = _h2_forces(h2_state, "box")
    record = {
        key: (list(value) if isinstance(value, list) else value) for key, value in calls.items()
    }
    borrow_after = box_borrow_descriptor(session)
    cache_after = session.box_cache_descriptor()
    descriptor = box_quadrature_descriptor(workspace)
    print(
        f"GPU_G8_COUNTS borrow_before={borrow_before['hits']}/{borrow_before['misses']} "
        f"borrow_after={borrow_after['hits']}/{borrow_after['misses']} "
        f"refused={borrow_after['refused']} slots={sorted(set(record['slots']))} "
        f"asnumpy={sorted(record['asnumpy'])} asarray={sorted(record['asarray'])} "
        f"fft_grid_to_g={record['grid_to_g']} psinkr={record['psinkr']} "
        f"band_chunk={descriptor['band_chunk']} peak={descriptor['peak_transient_bytes']} "
        f"vram={descriptor['vram_bytes']} npt={npt} ng={ng} rank={rank}"
    )
    assert np.all(np.isfinite(box))
    # borrow：device 槽直取、同态命中＋1（无 miss/拒存）；rho 直取零 FFT。
    assert borrow_after["device"] is True
    assert borrow_after["fields"] == ["rho_g"]
    assert borrow_after["hits"] == int(borrow_before["hits"]) + 1
    assert borrow_after["misses"] == int(borrow_before["misses"])
    assert borrow_after["refused"] == 0
    assert record["grid_to_g"] == 0, "rho 借用须零 FFT（免 canonical 再 FFT）"
    assert record["host"] == []
    assert record["psinkr"] == 0
    # β·Y 球表 / ∇β·Y 梯度表 / 球权 device 直取；kb 耦合块直读；无 kb_p 重算。
    slots = set(record["slots"])
    assert {"box_beta_y_spherical", "box_beta_y_gradient", "box_spherical_weights"} <= slots
    assert {"kb_c_block", "wfc", "vloc_form_factor", "g_cart"} <= slots
    assert "kb_p" not in slots
    # 唯一 D2H 是小归约/小表（全部 < npt）；唯一 H2D 是行索引/列选小数组（≤ ng/rank）。
    assert max(record["asnumpy"]) < npt, record["asnumpy"]
    assert max(record["asarray"]) <= max(ng, rank), record["asarray"]
    # 零重建：表/样条/窗计数不变、无新驻留槽、vram 不变。
    for key in ("spline_build_count", "table_build_count", "spherical_table_build_count"):
        assert int(cache_after[key]) == int(cache_before[key]), key
    assert int(session.box_spectral_descriptor()["window_build_count"]) == window_before
    assert set(workspace._data) == slots_before
    assert int(workspace.vram_bytes()) == vram_before
    # 求积 band-chunk 显存峰值记账；禁 ng×ng / npt×npt。
    assert int(descriptor["band_chunk"]) == 8
    assert 0 < int(descriptor["peak_transient_bytes"]) < npt * npt * 16
    assert int(descriptor["vram_bytes"]) < npt * npt * 16


# --------------------------------------------------------------- 守卫与阶段 A


def test_gpu_box_force_guards_and_stage_a() -> None:
    """阶段 A（非 Γ/非正交胞）＋缺盒/缺缓存/缺 spectral/球格点/指纹/布局对账守卫。"""
    bag = read_upf(str(PP_H))
    with gpu_session() as gpu:
        ang = synthetic_session(gpu, bag, SYNTH_POSITIONS, presence=0)
        natom = int(gpu.forces_natom)
        args = (
            np.zeros(natom, dtype=np.int32),
            [ang],
            np.array([0], dtype=np.uint8),
            empty_occ(),
            np.array([1.0]),
            ALPHA_SENTINEL,
        )
        with pytest.raises(ValueError, match="strategy"):
            gpu.forces(*args, strategy="bogus")
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            gpu.forces(*args, strategy="box")
        gpu.allocate_boxes(
            np.array([4.5]), eta=15.0, spherical_radial_order=20, spherical_angular_order=23,
            box_margin=0.0,
        )
        with pytest.raises(RuntimeError, match="init_box_cache"):
            gpu.forces(*args, strategy="box")
        init_box_cache(gpu, [bag])
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            gpu.forces(*args, strategy="box")
        gpu.init_box_spectral(8)
        # 布局对账：species_index 聚簇序 / 通道 l 表 / presence 不符 → 显式 ValueError
        wrong_index = args[0].copy()
        wrong_index[0] = 1
        with pytest.raises(ValueError, match="聚簇序"):
            gpu.forces(wrong_index, *args[1:], strategy="box")
        with pytest.raises(ValueError, match="angular_by_species"):
            gpu.forces(args[0], [ang + 1], *args[2:], strategy="box")
        with pytest.raises(ValueError, match="presence"):
            gpu.forces(args[0], args[1], np.array([1], dtype=np.uint8), *args[3:], strategy="box")
        # positions 变 ⇒ 指纹守卫（禁静默陈旧盒几何）
        set_positions_charges(gpu, SYNTH_POSITIONS + 0.05, np.zeros(natom))
        with pytest.raises(RuntimeError, match="positions"):
            gpu.forces(*args, strategy="box")
    # 球格点未 setup（allocate_boxes 无 spherical 声明）⇒ 显式指路守卫
    with gpu_session() as gpu:
        ang = synthetic_session(gpu, bag, SYNTH_POSITIONS, presence=0)
        gpu.allocate_boxes(np.array([4.5]), eta=15.0, box_margin=0.0)
        init_box_cache(gpu, [bag])
        gpu.init_box_spectral(8)
        with pytest.raises(RuntimeError, match="球格点"):
            gpu.forces(
                np.zeros(2, dtype=np.int32), [ang], np.array([0], dtype=np.uint8),
                empty_occ(), np.array([1.0]), ALPHA_SENTINEL, strategy="box",
            )
    # 非 Γ（nk > 1）：阶段 A 守卫显式 ValueError 指路 canonical
    with gpu_session() as gpu:
        ang = angular(bag)
        k_cart = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        gpu.setup((np.eye(3) * 12.0).ravel(), CUTOFF, k_cart)
        gpu.allocate_eigensolve(1, 2)
        gpu.allocate_kb(ang, 1)
        gpu.allocate_rho()
        gpu.allocate_potential()
        gpu.allocate_forces(
            1, [ang], [int(np.asarray(bag["mesh"]["r"]).size)], np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32), 4.0 * CUTOFF,
        )
        position = np.array([[4.0, 5.0, 5.0]])
        gpu.push_positions(position)
        set_positions_charges(gpu, position, np.zeros(1))
        fill_forces_staging(gpu, [bag], np.zeros(1, dtype=np.int32), position)
        init_pwproj_tables(gpu, [bag])
        gpu.allocate_boxes(
            np.array([4.0]), eta=15.0, spherical_radial_order=20, spherical_angular_order=23,
            box_margin=0.0,
        )
        init_box_cache(gpu, [bag])
        gpu.init_box_spectral(8)
        with pytest.raises(ValueError, match="canonical"):
            gpu.forces(
                np.zeros(1, dtype=np.int32), [ang], np.array([0], dtype=np.uint8),
                [np.zeros(0), np.zeros(0)], np.array([0.5, 0.5]), ALPHA_SENTINEL, strategy="box",
            )
