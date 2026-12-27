"""U1 收尾：GPU ``v_sr`` 单轨化（统一 C++ 构建器）+ 三 method + 干净非盒（ADR-0087 A2 / 机制 G）。

覆盖：
  - GPU 盒 ``v_sr`` 节点/值直接消费统一 C++ ``adm::build_short_radial_spline`` 产物
    （``_gpu/box_spline.py`` 旧 ``V_loc·m`` 公式已删除，禁第二套实现）；
  - GPU ``mask`` / ``erf`` / ``erfc`` 三 method 的 ``vloc_lr_g`` 与 threads 跨轨 ≤1e-12；
  - ``erfc`` 别名同 key / 同 ``build_count`` / 逐位一致；
  - ``vloc_sr_radial_tables`` / ``eval_vloc_sr_on_points`` 与 threads / 纯函数逐位一致；
  - 干净非盒 GPU 会话（无盒/无 KB/无 pwproj）三 method 全通。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.io import read_upf  # noqa: E402
from adm.scf import eval_vloc_sr_on_points  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_pwproj_tables,
    set_positions_charges,
)
from resident_blocks_cases import (  # noqa: E402
    CUTOFF,
    ETA,
    LATTICE,
    POSITIONS,
    RC,
    SI_UPF,
    prepare,
    vloc_g_c,
)

pytestmark = gpu_only

TOL = 1e-12


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


def _prepare_gpu(session: object, upf: dict) -> None:
    """GPU 盒路径 setup 链到 vloc_g push（与 test_gpu_box_vloc_act._prepare 同源）。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(angular, POSITIONS.shape[0])
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        POSITIONS.shape[0], [angular], [nmesh], np.array([0], dtype=np.uint8), species, 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0], dtype=np.float64))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA)
    session.init_box_cache([upf])
    session.push_vloc_g(vloc_g_c(session, [upf], POSITIONS, species))


def test_gpu_box_spline_has_no_legacy_vloc_times_mask_formula() -> None:
    """机制 G 静态红线：GPU 侧不保留旧 ``V_loc·m`` 短程样条公式。"""
    source = (REPO_ROOT / "python" / "adm" / "session" / "_gpu" / "box_spline.py").read_text()
    assert "local * mask_at_nodes" not in source
    assert "V_loc·m" not in source.split('"""', 2)[2]
    assert "def build_short_radial_spline" not in source


def test_gpu_three_methods_and_radial_tables_match_threads(si_upf: dict) -> None:
    """GPU 盒路径 mask/erf/erfc 与 threads 跨轨 ≤1e-12；径向表/点值逐位。"""
    cpu = Session()
    try:
        prepare(cpu, [si_upf], POSITIONS, np.zeros(1, dtype=np.int32))
        reference = {}
        points = np.array([[0.7, 0.9, 1.1], [2.3, 3.1, 1.7]], dtype=np.float64)
        for method in ("mask", "erf", "erfc"):
            desc = cpu.init_vloc_lr_g(method, "mask")
            reference[method] = (
                desc,
                np.asarray(cpu.vloc_lr_g(), dtype=np.complex128).copy(),
                cpu.vloc_sr_radial_tables(),
                cpu.eval_vloc_sr_on_points(points),
            )
    finally:
        cpu.close()
    with gpu_session() as gpu:
        _prepare_gpu(gpu, si_upf)
        for method in ("mask", "erf", "erfc"):
            bag = None if method == "mask" else [si_upf]
            desc = gpu.init_vloc_lr_g(method, species_bag=bag)
            got = np.asarray(gpu.vloc_lr_g(), dtype=np.complex128)
            want_desc, want, want_tables, want_points = reference[method]
            worst = float(np.max(np.abs(got - want)))
            print(f"GPU_{method}_VS_THREADS max={worst:.6e}")
            assert desc["method"] == want_desc["method"]
            assert desc["build_count"] == want_desc["build_count"]
            # 跨轨 vloc_g 末位舍入差 ~1e-16 使内容指纹不同；同轨同 key 不重建才是契约
            assert gpu.vloc_lr_g_descriptor()["key"] == desc["key"]
            assert gpu.init_vloc_lr_g(method, species_bag=bag)["build_count"] == desc["build_count"]
            assert worst <= TOL
            tables = gpu.vloc_sr_radial_tables()
            for field in ("nodes", "values"):
                for left, right in zip(tables[field], want_tables[field]):
                    assert np.array_equal(left, right)
            assert np.array_equal(tables["cutoff_radii"], want_tables["cutoff_radii"])
            pure = eval_vloc_sr_on_points(
                points, POSITIONS, np.zeros(1, dtype=np.int64), np.eye(3) * LATTICE,
                tables["values"], tables["nodes"], tables["cutoff_radii"],
            )
            assert np.array_equal(gpu.eval_vloc_sr_on_points(points), pure)
            assert np.array_equal(gpu.eval_vloc_sr_on_points(points), want_points)
        # erfc 别名同 key / 不增 build_count
        erf_desc = gpu.vloc_lr_g_descriptor()
        assert gpu.init_vloc_lr_g("erfc", species_bag=[si_upf])["build_count"] == erf_desc["build_count"]
        assert gpu.init_vloc_lr_g("erfc", species_bag=[si_upf])["key"] == erf_desc["key"]


def _prepare_nobox(session: object, upf: dict) -> None:
    """干净非盒最小前置（无盒/无 KB/无 pwproj）。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_forces(
        POSITIONS.shape[0], [angular], [nmesh], np.array([0], dtype=np.uint8), species, 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0], dtype=np.float64))
    session.allocate_potential()
    session.push_vloc_g(vloc_g_c(session, [upf], POSITIONS, species))


def test_gpu_clean_nobox_three_methods_match_threads(si_upf: dict) -> None:
    """干净非盒 GPU 会话 mask/erf/erfc 全通且与 threads 跨轨 ≤1e-12。"""
    cpu = Session()
    try:
        _prepare_nobox(cpu, si_upf)
        reference = {}
        for method in ("mask", "erf", "erfc"):
            desc = cpu.init_vloc_lr_g(method, species_bag=[si_upf])
            reference[method] = (
                desc,
                np.asarray(cpu.vloc_lr_g(), dtype=np.complex128).copy(),
            )
    finally:
        cpu.close()
    with gpu_session() as gpu:
        _prepare_nobox(gpu, si_upf)
        assert gpu.box_cache_ready is False
        for method in ("mask", "erf", "erfc"):
            desc = gpu.init_vloc_lr_g(method, species_bag=[si_upf])
            got = np.asarray(gpu.vloc_lr_g(), dtype=np.complex128)
            want_desc, want = reference[method]
            worst = float(np.max(np.abs(got - want)))
            print(f"GPU_NOBOX_{method}_VS_THREADS max={worst:.6e}")
            assert desc["method"] == want_desc["method"]
            assert desc["build_count"] == want_desc["build_count"]
            assert worst <= TOL
