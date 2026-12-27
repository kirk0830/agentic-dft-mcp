"""wave-22/B5b：``vloc_sr`` / ``vloc_lr`` 多物种覆盖 + 生命周期（门 3/4，threads 侧）。

1. **多物种**（B5a-sph 披露 6 闭合）：≥2 物种异参（Si rc=2.5 / C rc=1.6，nchan 4/8）球格点
   stencil 表 + ``_psi_spherical`` act 数值（vs W2 ``interpolate_points``）+ vloc_sr/vloc_lr 数值。
2. **生命周期**（门 4）：positions/rc/eta/vloc_g 变更 ⇒ act 显式守卫指路 + 重算；同值写回
   不重算；clean 作废（就绪位清零 + 重建后守卫）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf.planewave import fft_g_to_grid  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_vloc_lr_g,
    set_positions_charges,
)
from adm.session._expression_box import (  # noqa: E402
    _psi_spherical,
    vloc_lr_reciprocal,
    vloc_sr_box,
)
from box_spherical_lagrange_ref import lagrange_gather  # noqa: E402
from box_vloc_cases import (  # noqa: E402
    CUTOFF,
    C_PATH,
    ETA,
    LENGTH,
    POSITIONS,
    PP_PATH,
    RC,
    lr_oracle_multispecies,
    multispecies_problem,
    problem,
    random_psi,
    rel,
    vsr_oracle,
)
from resident_blocks_cases import vloc_g_c  # noqa: E402

#: U1：生产 v_sr 样条 sr_dr=0.02 vs 独立参考 dr=0.01 的插值差量级（实测 2.5e-6 rel）。
SYNTHETIC_REL_TOL = 1e-5


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def c_upf() -> dict:
    return read_upf(C_PATH)


# --------------------------------------------------------------------------- 门 3：多物种


def test_multispecies_spherical_stencil_and_vloc_acts(si_upf: dict, c_upf: dict) -> None:
    """≥2 物种异参：球格点 stencil 表 + ``_psi_spherical`` act（vs W2）+ vloc_sr/vloc_lr 数值。"""
    case = multispecies_problem(si_upf, c_upf)
    try:
        session = case.session
        descriptor = session.box_cache_descriptor()
        boxes = session.boxes_descriptor()
        counts = boxes["spherical_grid"]["npoint_by_species"]
        total = int(sum(counts))
        assert len(counts) == 2 and counts[0] == counts[1]
        assert descriptor["spherical_stencil_point_counts"] == counts
        assert descriptor["spherical_stencil_point_offsets"] == [0, int(counts[0]), total]
        assert descriptor["spherical_stencil_entry_count"] == 24 * total
        assert descriptor["spherical_lagrange_axis_width"] == 8
        assert descriptor["spherical_lagrange_weights_per_point"] == 24
        assert descriptor["spherical_lagrange_base_per_point"] == 3
        psi = random_psi(int(case.rows.size), seed=20261225)
        field_g = np.zeros((2, case.npt), dtype=np.complex128)
        field_g[:, case.rows] = psi
        field_r = np.asarray(fft_g_to_grid(field_g, case.shape), dtype=np.complex128)
        points = np.asarray(session.box_spherical_points(), dtype=np.float64).reshape(-1, 3)
        starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        centers = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        absolute = np.ascontiguousarray(
            np.concatenate(
                [
                    points[starts[int(kappa)] : starts[int(kappa) + 1]] + centers[box][None, :]
                    for box, kappa in enumerate(descriptor["box_species"])
                ],
                axis=0,
            ),
            dtype=np.float64,
        )
        # wave-39/W3I：球格点插值已改为 512 项 8×8×8 局部 7 次 Lagrange（ADR-0085 增补 A2）⇒
        # 对照物 = 测试内独立 Lagrange 参考（旧 W2 三次样条对照作废，插值算子已换）。
        inverse = np.diag([1.0 / 8.0] * 3)
        expected = np.empty((2, absolute.shape[0]), dtype=np.float64)
        for band in range(2):
            expected[band] = np.real(
                lagrange_gather(field_r[band], absolute, case.shape, inverse)
            )
        got_points = _psi_spherical(
            session, getattr(session, "_impl", session), 0, psi, descriptor
        )
        stencil_diff = float(np.max(np.abs(np.real(got_points) - expected)))
        print(f"B5B_MULTISPECIES_SPHERICAL_STENCIL_VS_LAGRANGE {stencil_diff:.3e}")
        assert stencil_diff <= 1e-12
        got_sr = vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        sr_oracle = vsr_oracle(
            session, case.bags, case.rc, case.positions, case.species_index, psi,
            case.shape, case.rows,
        )
        sr_rel = rel(got_sr, sr_oracle)
        print(f"B5B_MULTISPECIES_VLOC_SR_ORACLE_REL {sr_rel:.3e}")
        assert sr_rel <= SYNTHETIC_REL_TOL
        got_lr = vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        lr_oracle = lr_oracle_multispecies(
            session, case.bags, case.positions, case.species_index, case.rc
        )
        lr_diff = float(np.max(np.abs(got_lr - lr_oracle)))
        print(f"B5B_MULTISPECIES_VLOC_LR_ORACLE_MAX_DIFF {lr_diff:.6e}")
        # U1：独立 lr oracle（解析角积分 + 细网格 Simpson）实测 4.9e-9。
        assert lr_diff <= 5e-8
    finally:
        case.session.clean()


# --------------------------------------------------------------------------- 门 4：生命周期


def test_vloc_lifecycle_guards_recompute_and_clean(si_upf: dict) -> None:
    """positions/rc/eta/vloc_g 变更 ⇒ 重算（act 显式守卫）；同值不重算；clean 作废。"""
    case = problem(si_upf, lr=True)
    psi = random_psi(int(case.rows.size), nband=1, seed=20261226)
    try:
        session = case.session
        assert vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows).shape == (
            1, psi.shape[1]
        )
        assert vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows).shape == (
            case.npt,
        )
        assert session.vloc_lr_g_build_count == 1
        # positions 变：两 act 守卫显式报错指路 allocate_boxes（禁陈旧几何消费）。
        moved = POSITIONS + 0.25
        set_positions_charges(session, moved, np.array([4.0]))
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        # 重 allocate_boxes 未 init_box_cache ⇒ 指路 init_box_cache。
        session.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        init_box_cache(session, [si_upf])
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        session.push_vloc_g(vloc_g_c(session, [si_upf], moved, np.zeros(1, dtype=np.int32)))
        second = init_vloc_lr_g(session, "mask")
        assert second["build_count"] == 2  # positions 变 ⇒ 重算
        assert vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows).shape == (
            case.npt,
        )
        assert np.all(np.isfinite(vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)))
        # 同值 vloc_g push ⇒ 不重算；改值 ⇒ 守卫指路 + 重算。
        session.push_vloc_g(np.asarray(session.vloc_g(), dtype=np.complex128).copy())
        assert init_vloc_lr_g(session, "mask")["build_count"] == 2
        session.push_vloc_g(np.asarray(session.vloc_g(), dtype=np.complex128) + 0.01)
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        assert init_vloc_lr_g(session, "mask")["build_count"] == 3
        # rc 声明变 ⇒ S1 key 变 ⇒ 重算；同值写回不重建。
        session.allocate_boxes(np.array([RC + 0.2]), eta=ETA)
        init_box_cache(session, [si_upf])
        assert init_vloc_lr_g(session, "mask")["build_count"] == 4
        session.push_box_short_values(np.asarray(session.box_short_values()).copy())
        assert init_vloc_lr_g(session, "mask")["build_count"] == 4
        # eta 声明变 ⇒ 重算。
        session.allocate_boxes(np.array([RC + 0.2]), eta=ETA + 1.0)
        init_box_cache(session, [si_upf])
        assert init_vloc_lr_g(session, "mask")["build_count"] == 5
        # clean 作废：就绪位清零；重 setup 后几何须重 allocate_boxes（守卫指路）。
        session.clean()
        assert session.vloc_lr_g_ready is False
        session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
    finally:
        case.session.clean()
