"""wave-23/B1：s（盒网格加密档）精度回归（无数值计时断言）。

固定小体系 = B7/I4 Si 60 Ry 口径（正交 2 原子胞、Γ 点、threads 单点；本地
``tests/data/Si.pz-n-nc.UPF``）。断言（全部数值，无计时）：

1. s=2 相对倒空间 canonical 的 ``vloc_sr_lr`` 误差显著小于 s=1（``err_s2 <= err_s1 / 3``）；
2. s=1 误差落在 I4 实测量级带内（1e-7–1e-5），防静默回归；
3. s≥2 的 ``refined_fft_bytes`` 仍标 ``logical_footprint_not_resident_peak``（逻辑足迹，
   非驻留峰值）且 = ``16·s³·npt``；s=1 时为 0；
4. session 描述符 / 盒缓存描述符把 s 标注为**精度旋钮**（代数收敛、永远到不了 1e-14、
   不是速度旋钮）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    set_positions_charges,
)
from resident_blocks_cases import vloc_g_c  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: B7/I4 Si 60 Ry 口径（正交 2 原子胞：a = 10.26 Bohr，每原子体积同 B7）。
A_BOHR = 10.26
LENGTH = A_BOHR / 4.0 ** (1.0 / 3.0)
POSITIONS = np.array([[0.0, 0.0, 0.0], [A_BOHR / 4.0] * 3], dtype=np.float64)
CUTOFF = 30.0  # 60 Ry
ETA = 15.0
#: I4 实测量级带（vloc_sr_lr s=1 rel_err 8.34e-7 同量级；实测钉在带内）。
S1_MIN_REL = 1e-7
#: U1（ADR-0087 A2）：修复版 mask v_sr 幅值 ~3.2 Ha（旧 V_loc·m 远小）⇒ 盒 vs canonical
#: 的 s=1 相对误差基线由 1e-5 带升至实测 1.26e-4（s=2 实测 2.72e-5，仍按 s 收敛 4.6×）。
S1_MAX_REL = 5e-4
#: s=2 相对 s=1 降幅阈值（I4 实测 6.9×；留裕量取 3×，禁设不可达阈值如 1e-14）。
S2_IMPROVEMENT = 3.0


def _build_session(upf: dict, refine: int, nband: int = 2) -> Session:
    """B7/I4 Si 60 Ry 固定小体系 setup 链（boxes + pwproj + vloc_g + box_cache + vloc_lr_g）。"""
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    # 盒半径须严格大于 β 支撑 r_0（= UPF PP_BETA 原生 cutoff_radius）；留 +0.2 Bohr 几何裕量。
    rc = np.array(
        [max(float(beta["cutoff_radius"]) for beta in upf["nonlocal"]["beta"]) + 0.2]
    )
    session = Session()
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.concatenate([angular, angular]), 2)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        2,
        [angular],
        [mesh_size],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        4.0 * CUTOFF,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_pwproj_tables(session, [upf])
    declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine])}
    session.allocate_boxes(rc, eta=ETA, **declarations)
    init_box_cache(session, [upf])
    session.push_vloc_g(vloc_g_c(session, [upf], POSITIONS, np.zeros(2, dtype=np.int32)))
    init_vloc_lr_g(session, "mask")
    return session


def _pure_local_act(session: Session, psi: np.ndarray, mode: str) -> np.ndarray:
    """纯局域势表达式 act（与 bench/I4 的 vloc_sr_lr / vloc_reciprocal 口径一致）。"""
    session.edit_operator_expression("reset")
    if mode == "split":
        session.edit_operator_expression("add", name="sr_leaf", kind="vloc_sr", strategy="box_uniform")
        session.edit_operator_expression("add", name="lr_leaf", kind="vloc_lr", strategy="reciprocal")
    else:
        session.edit_operator_expression("add", name="vloc_leaf", kind="vloc", strategy="reciprocal")
    for name in ("kinetic", "vloc", "vh", "vxc", "kb"):
        session.edit_operator_expression("remove", name=name)
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def _assert_precision_knob(dlabel: dict) -> None:
    """接口面标注：s 是精度旋钮（代数收敛、不可达机器精度、不是速度旋钮）。"""
    assert dlabel["box_refine_precision_knob"] is True
    note = str(dlabel["box_refine_precision_note"])
    assert "精度旋钮" in note and "不是速度旋钮" in note
    assert "代数收敛" in note and "1e-14" in note


def test_s_knob_precision_tier_and_accounting() -> None:
    upf = read_upf(PP_PATH)
    results: dict[int, float] = {}
    for refine in (1, 2):
        session = _build_session(upf, refine)
        try:
            rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
            rng = np.random.default_rng(20261220)
            psi = rng.normal(size=(2, rows.size)) + 1j * rng.normal(size=(2, rows.size))
            psi = np.ascontiguousarray(
                psi / np.linalg.norm(psi, axis=1, keepdims=True), dtype=np.complex128
            )
            computed = _pure_local_act(session, psi, "split")
            reference = _pure_local_act(session, psi, "vloc")
            scale = float(np.max(np.abs(reference)))
            assert scale > 0.0
            relative = float(np.max(np.abs(computed - reference)) / scale)
            print(f"B1_S_KNOB s={refine} rel={relative:.3e} ng={rows.size}")
            boxes = session.boxes_descriptor()
            cache = session.box_cache_descriptor()
            _assert_precision_knob(boxes)
            _assert_precision_knob(cache)
            # 记账纪律：refined_fft_bytes = 16·s³·npt 仅为逻辑足迹，不当作驻留峰值。
            assert cache["refined_fft_bytes_kind"] == "logical_footprint_not_resident_peak"
            mesh_npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
            assert cache["stencil_grid_refine"] == refine
            assert cache["stencil_grid_npt"] == refine**3 * mesh_npt
            expected_bytes = 0 if refine == 1 else 16 * refine**3 * mesh_npt
            assert cache["refined_fft_bytes"] == expected_bytes
            results[refine] = relative
        finally:
            session.close()
    s1, s2 = results[1], results[2]
    assert S1_MIN_REL < s1 < S1_MAX_REL, f"s=1 rel_err={s1:.3e} 超出 I4 量级带"
    assert 0.0 < s2 <= s1 / S2_IMPROVEMENT, f"s=2 rel_err={s2:.3e} 未显著小于 s=1 {s1:.3e}"
    # 地板仍远高于机器精度（禁设 1e-14 之类不可达阈值，也禁宣称机器精度）。
    assert s2 > 1e-12
