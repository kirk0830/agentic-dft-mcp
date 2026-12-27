"""原子小盒几何与 Wang mask（ADR-0058 D1 Layer 1-2，wave-18/A2）验收：mask 构造 / 几何声明。

覆盖（数值对照）：

1. **Wang mask**（文献锚点 PRB 64, 201107(R), 2001）：η = 7.5/10/15/20 的 q 空间抑制量级
   （论文正文给的量级：η=7.5 约 1e-3、η=20 约 1e-8；本文 ∫m d³r = 1 归一化下实测见断言）、
   ``m(r > rc) = 0`` 严格成立、3D 归一化 ``∫m d³r = 1``（独立加密求积判 1e-6）、正/单调。
2. **几何声明**（``build_atom_boxes``）：原子号 / 中心 / 截断半径与非法入参显式拒绝。

〔wave-22/B5-del（ADR-0064 D6.5）：旧「全局 FFT + 盒掩码」数据流验收用例（全局展平下标盒格点、
周期镜像、算符 dispatcher、小盒 vkb 注入）随其退役删去；盒自有格点见 test_box_local_grid.py。〕
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf.atom_box import build_atom_boxes, build_mask  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402

LENGTH = 10.0
CUTOFF = 8.0
RC = 4.0
TAU = np.array([1.3, 2.7, 3.1])

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


# --------------------------------------------------------------------------- 公用夹具


def _planewaves(length=LENGTH, cutoff=CUTOFF):
    return enumerate_planewaves(np.diag([length, length, length]), cutoff)


def _geometry(pw, length=LENGTH):
    """(mesh_shape, mesh_spacing, cell_lengths) 三元组（正交胞 + 网格覆盖整胞）。"""
    shape = tuple(int(v) for v in pw["grid_shape"])
    lengths = (length, length, length)
    spacing = tuple(length / float(count) for count in shape)
    return shape, spacing, lengths


# --------------------------------------------------------------------------- 1. Wang mask


@pytest.mark.parametrize(("eta", "literature"), [(7.5, 1e-3), (20.0, 1e-8)])
def test_mask_reciprocal_suppression_matches_literature(eta, literature):
    """``|m_n(q' > η)|`` 与文献正文量级对照（η=7.5 ~1e-3 → η=20 ~1e-8，因子 10 内一致）。

    本实现归一化约定 ``∫m d³r = 1``（rc=3 ⇒ ``m_n(q'→0) = 0.59``）；实测峰值 5.6e-3（η=7.5）
    与 3.0e-8（η=20），相对 ``m_n(0)`` 为 9.5e-3 与 5.0e-8。η=10/15 的单调下降见下一用例。
    """
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    mask = build_mask(eta, rc, mesh)
    scaled = mesh / rc
    queries = np.linspace(eta * 1.001, eta * 4.0, 401)
    transform = (mask * scaled**2) @ np.sinc(np.outer(queries, scaled) / np.pi).T
    assert 0.1 * literature < float(np.max(np.abs(transform))) < 10.0 * literature
    assert float((mask * scaled**2).sum()) > 0.3  # m_n(q'→0) 量级锚点（0.59）


def test_mask_q_space_suppression_improves_with_eta():
    """η 增大 ⇒ 抑制单调变好（文献 Fig. 1b 的趋势）。"""
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    scaled = mesh / rc
    queries = np.linspace(20.0, 60.0, 401)  # 所有 η 共用的「高频段」（均 ≥ η）
    peaks = []
    for eta in (7.5, 10.0, 15.0, 20.0):
        mask = build_mask(eta, rc, mesh)
        transform = (mask * scaled**2) @ np.sinc(np.outer(queries, scaled) / np.pi).T
        peaks.append(float(np.max(np.abs(transform))))
    assert all(later < earlier for earlier, later in zip(peaks, peaks[1:])), peaks
    assert peaks[-1] < 1e-7


def test_mask_vanishes_beyond_rc_strictly():
    """``r > rc`` 的点**严格**为 0（Wang 的核心要求：格点进出截断球时作用从零连续起步）。"""
    rc, count = 3.0, 200
    mesh = np.concatenate([rc * np.arange(1, count + 1) / count, [3.0001, 4.0, 9.0]])
    mask = build_mask(15.0, rc, mesh)
    assert np.all(mask[mesh > rc] == 0.0)
    assert np.all(mask[mesh <= rc] > 0.0)


def test_mask_three_dimensional_normalization_is_one():
    """``∫ m(r) d³r = 1``（容差 1e-6）：用 20× 加密的独立求积（与 build_mask 内 16× 不同）。"""
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    mask = build_mask(15.0, rc, mesh)
    spline = CubicSpline1D(mesh, mask, boundary="not_a_knot")
    dense = np.linspace(0.0, rc, 40001)
    integral = np.trapezoid(4.0 * np.pi * spline.evaluate(dense) * dense**2, dense)
    assert abs(integral - 1.0) < 1e-6


def test_mask_is_positive_and_monotone_decreasing():
    """mask 形状：正的、单调不增、峰值在原点附近（文献 Fig. 1a 的形态特征）。"""
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    mask = build_mask(15.0, rc, mesh)
    assert np.all(mask > 0.0)
    assert np.all(np.diff(mask) <= 0.0)
    assert int(np.argmax(mask)) == 0
    assert mask[-1] < 1e-4 * mask[0]  # r→rc 处衰减 4 个量级以上


def test_mask_depends_on_rc_only_through_scale():
    """``m(r; rc) = m(r/rc; 1)/rc³``：形状只与 η 有关（文献 Eq. 5 的无量纲化）。

    容差 1e-6 而非 1e-12：``x_i = r_i/rc`` 的浮点舍入差 ~1e-16 经本征问题
    （λ_min/λ_次小 ≈ 8e-8/1.5e-4）放大到 ~8e-8 相对（实测最大绝对差 1.8e-8）。
    """
    count = 200
    mesh = np.arange(1, count + 1) / count
    unit = build_mask(15.0, 1.0, mesh)
    other = build_mask(15.0, 2.5, 2.5 * mesh)
    np.testing.assert_allclose(other * 2.5**3, unit, rtol=0, atol=1e-6)


def _trapz_weights(x: np.ndarray) -> np.ndarray:
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def _normalized_mask_transform(
    spline: CubicSpline1D, rc: float, x_dense: np.ndarray, q_prime: np.ndarray
) -> np.ndarray:
    """归一径向 FT：``4π rc³ ∫ m(rc x) x² sinc(q′x/π) dx``（带积分权重，q′→0 为 1）。"""
    weight = _trapz_weights(x_dense) * x_dense**2 * spline.evaluate(x_dense)
    out = np.empty(q_prime.size, dtype=np.float64)
    for start in range(0, q_prime.size, 64):
        block = q_prime[start : start + 64]
        kernel = np.sinc(np.outer(block, x_dense) / np.pi)
        out[start : start + block.size] = 4.0 * np.pi * rc**3 * (kernel @ weight)
    return out


def test_mask_resolution_sensitivity_reports_no_new_thresholds() -> None:
    """M=200/400/800 公共无量纲网格形状/归一/抑制敏感性（敏感性只报告，不设新阈值）。"""
    eta, rc = 15.0, 3.0
    counts = (200, 400, 800)
    x_common = np.linspace(0.0, 1.0, 4001)
    x_dense = np.linspace(0.0, 1.0, 40001)
    q_prime = np.linspace(eta * 1.001, eta * 4.0, 401)
    shapes: dict[int, np.ndarray] = {}
    transforms: dict[int, np.ndarray] = {}
    for count in counts:
        x_nodes = np.arange(1, count + 1, dtype=np.float64) / float(count)
        mask = build_mask(eta, rc, rc * x_nodes)
        assert np.all(np.isfinite(mask))
        spline = CubicSpline1D(x_nodes, mask, boundary="not_a_knot")
        shapes[count] = spline.evaluate(x_common)
        norm_dev = abs(
            float(_normalized_mask_transform(spline, rc, x_dense, np.array([0.0]))[0]) - 1.0
        )
        # 既有独立加密求积归一门的同口径（每档 M 独立，不用跨 M sum 比较）。
        assert norm_dev < 1e-6
        transforms[count] = _normalized_mask_transform(spline, rc, x_dense, q_prime)
        assert np.all(np.isfinite(shapes[count])) and np.all(np.isfinite(transforms[count]))
        print(
            f"C13_MASK_RES M={count} norm_dev={norm_dev:.3e} "
            f"peak_qgt_eta={np.max(np.abs(transforms[count])):.3e}"
        )
    for first, second in ((200, 400), (200, 800), (400, 800)):
        print(
            f"C13_MASK_PAIR_DIFF M={first},{second} "
            f"shape_max_abs={np.max(np.abs(shapes[first] - shapes[second])):.3e} "
            f"ft_max_abs={np.max(np.abs(transforms[first] - transforms[second])):.3e}"
        )


def test_mask_rejects_invalid_inputs():
    """非法 mesh/rc/eta 立即报 ValueError（不静默产出垃圾）。"""
    mesh = np.linspace(0.1, 3.0, 30)
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, np.array([0.0, 1.0, 2.0, 3.0]))  # r=0 非法
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, mesh[::-1])  # 非递增
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, np.linspace(3.1, 4.0, 60))  # 全在 rc 之外
    with pytest.raises(ValueError):
        build_mask(0.0, 3.0, mesh)  # eta 非正
    with pytest.raises(ValueError):
        build_mask(15.0, -1.0, mesh)  # rc 非正
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, np.linspace(0.1, 3.0, 3))  # 节点 < 4


# --------------------------------------------------------------------------- 2. 小盒几何声明


def test_build_atom_boxes_rejects_inconsistent_geometry():
    """胞长与网格不自洽 / 物种号越界 / 非正 rc 均报 ValueError。"""
    pw = _planewaves()
    shape, spacing, _lengths = _geometry(pw)
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                         (10.0, 10.0, 11.0))  # 胞长 ≠ 网格覆盖长度
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([1]), shape, spacing,
                         (LENGTH,) * 3)  # 物种号越界
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([0.0]), np.array([0]), shape, spacing,
                         (LENGTH,) * 3)  # rc 非正
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                         (LENGTH,) * 2)  # cell_lengths 长度不对


# --------------------------------------------------------------------------- 3. 真 Session 集成


@pytest.fixture(scope="module")
def si_session():
    """立方胞单 Si 原子（正交胞）+ pwproj 驻留表（A 路线原样 UPF 表）。"""
    from adm.io import read_upf
    from adm.session import Session, init_pwproj_tables

    upf = read_upf(PP_PATH)
    session = Session()
    session.setup(np.ravel(np.eye(3) * 12.0), 4.0, np.zeros((1, 3)))
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(np.array([0, 1], dtype=np.int32), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [np.array([0, 1], dtype=np.int32)], [int(np.asarray(upf["mesh"]["r"]).size)],
        np.zeros(1, dtype=np.uint8), np.zeros(1, dtype=np.int32), 16.0,
    )
    session.push_positions(np.array([[6.0, 6.0, 6.0]]))
    init_pwproj_tables(session, [upf])
    try:
        yield session, upf
    finally:
        session.clean()


def test_session_layout_matches_enumerate_planewaves(si_session):
    """``map_wave(0).g_index_glb`` 与 ``sphere_index`` 同口径（盒下标复用哪个都行）。"""
    session, _upf = si_session
    basis = enumerate_planewaves(np.eye(3) * 12.0, 4.0)
    assert np.array_equal(
        np.asarray(session.map_wave(0).g_index_glb), basis["sphere_index"]
    )
    assert (session.ngrid_x, session.ngrid_y, session.ngrid_z) == basis["grid_shape"]
