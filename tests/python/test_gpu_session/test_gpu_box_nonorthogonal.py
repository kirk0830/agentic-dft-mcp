"""W1-A GPU 专项（ADR-0085 D4/D8）：非正交盒几何 + 固定锚 + ∇v_sr 盒点梯度（cupy device 建表）。

覆盖：
1. 非正交胞下 GPU 与 threads C++ 的 ``box_points`` / ``box_grid_weights`` / ``box_short_values`` /
   ``box_short_gradient`` 对拍（同代数容差 ≤1e-12，实测记录）。
2. 球格点表按盒堆叠 + 相对固定锚位移：positions 移动后（不重锚）经 ``init_box_cache`` 重建，
   GPU 仍与 CPU 对拍（含 ``box_beta_y_gradient`` 梯度表）；盒点与球 stencil（固定锚）逐位不变。
3. 超裕度位移：Python 包含守卫在 GPU 轨同样抛含 ``allocate_boxes`` 的 ``RuntimeError``。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.session import Session, init_box_cache, init_pwproj_tables, set_positions_charges

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]], dtype=np.float64)
ORDERS = (6, 7)
TOL = 1e-12


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(session: Session, upf: dict, *, spherical: bool, positions: np.ndarray) -> None:
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup(SHEAR.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, positions.copy(), CHARGES)
    init_pwproj_tables(session, [upf])
    extra: dict[str, object] = {}
    if spherical:
        extra = {
            "spherical_radial_order": ORDERS[0],
            "spherical_angular_order": ORDERS[1],
        }
    session.allocate_boxes(np.array([RC]), eta=ETA, **extra)
    init_box_cache(session, [upf])


def _close(left: object, right: object, name: str) -> None:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape, (name, a.shape, b.shape)
    scale = max(1.0, float(np.max(np.abs(b)))) if b.size else 1.0
    diff = float(np.max(np.abs(a - b))) if b.size else 0.0
    print(f"GPU_NONORTH {name} max_abs={diff:.3e}")
    assert diff <= TOL * scale, f"{name} 容差超限：{diff}"


def test_gpu_nonorthogonal_tables_match_cpu(si_upf: dict) -> None:
    """非正交 shadow：box_points / 权重 / v_sr 盒表 / ∇v_sr 梯度 GPU vs threads C++ ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=False, positions=POSITIONS)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=False, positions=POSITIONS)
            for name in ("box_points", "box_grid_weights", "box_short_values"):
                _close(getattr(gpu, name)(), getattr(cpu, name)(), name)
            gradient = np.asarray(gpu.box_short_gradient(), dtype=np.float64)
            assert gradient.shape == (int(gpu.box_points().shape[0]), 3)
            _close(gradient, cpu.box_short_gradient(), "box_short_gradient")
            descriptor = gpu.box_cache_descriptor()
            assert descriptor["box_points_bytes"] == 8 * 3 * int(
                descriptor["vloc_sr_point_count"]
            )
            assert descriptor["box_short_gradient_bytes"] == descriptor["box_points_bytes"]
    finally:
        cpu.close()


def test_gpu_nonorthogonal_spherical_fixed_anchor_positions(si_upf: dict) -> None:
    """球表按盒堆叠 + 固定锚位移：GPU 与 CPU 对拍，盒点/球 stencil 逐位不变。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True, positions=POSITIONS)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True, positions=POSITIONS)
            for name in (
                "box_beta_y_spherical",
                "box_beta_y_gradient",
                "spherical_upload_weights",
                "spherical_upload_offsets",
            ):
                _close(getattr(gpu, name)(), getattr(cpu, name)(), name)
            points_before = np.asarray(gpu.box_points(), dtype=np.float64).copy()
            stencil_before = np.asarray(gpu.spherical_upload_weights(), dtype=np.float64).copy()
            table_before = np.asarray(gpu.box_beta_y_spherical(), dtype=np.float64).copy()
            moved = POSITIONS + np.array([[0.05, 0.0, 0.0]])
            set_positions_charges(gpu, moved, CHARGES)
            set_positions_charges(cpu, moved, CHARGES)
            init_box_cache(gpu, [si_upf])
            init_box_cache(cpu, [si_upf])
            for name in ("box_beta_y_spherical", "box_beta_y_gradient"):
                _close(getattr(gpu, name)(), getattr(cpu, name)(), f"moved_{name}")
            assert np.array_equal(np.asarray(gpu.box_points()), points_before)
            assert np.array_equal(
                np.asarray(gpu.spherical_upload_weights()), stencil_before
            )
            assert not np.array_equal(
                np.asarray(gpu.box_beta_y_spherical()), table_before
            )
            _close(gpu.box_short_gradient(), cpu.box_short_gradient(), "moved_box_short_gradient")
    finally:
        cpu.close()


def test_gpu_nonorthogonal_over_margin_guard(si_upf: dict) -> None:
    """超裕度位移：GPU 轨经共享包含守卫抛含 ``allocate_boxes`` 的 ``RuntimeError``。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=False, positions=POSITIONS)
        set_positions_charges(gpu, POSITIONS + np.array([[0.6 * LATTICE, 0.0, 0.0]]), CHARGES)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            init_box_cache(gpu, [si_upf])
        set_positions_charges(gpu, POSITIONS.copy(), CHARGES)
        init_box_cache(gpu, [si_upf])
        assert gpu.box_cache_ready is True
