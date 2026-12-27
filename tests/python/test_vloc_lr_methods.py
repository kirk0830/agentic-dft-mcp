"""U1（ADR-0087 增补 A2）：``vloc_lr_g`` 方法分派（``mask`` 修复版 / ``erf`` / ``erfc`` 别名）硬门。

覆盖卡 §4.3 新增门（threads 轨）：
  - ``method`` 三分值契约：``"erfc"`` 与 ``"erf"`` 指纹相同、``vloc_lr_g`` 逐位相等、第二次
    ``build_count`` 不增；非法 ``method`` / 参数抛 ``ValueError``（可恢复，不崩 server）；
  - ``erf`` 公式：``build_short_radial_spline`` 的 ``v_sr`` 值对解析闭式误差 < 1e-7 Ha；
    边界残余超 ``tol_sr_boundary`` 抛可恢复错误（消息含「增大 rmax_sr / 增大 beta_er」建议）；
  - ``mask`` 修复验证：``V_lr(G) = m̃(|G|)·vloc_g(G)``（球对称低通滤波，G≠0）；
  - ``erf`` 的 ``vloc_lr_g`` vs 独立参考 oracle（``resident_blocks_cases.vloc_lr_oracle``）；
  - 盒消费一致性守卫：盒 S1（mask）与 ``vloc_lr_g``（erf）方法不一致时盒能量显式 ``RuntimeError``，
    对齐后恢复；纯读 ``session.vloc_lr_g()`` 数据面不受影响；
  - ``session.eval_vloc_sr_on_points`` 与纯函数逐位一致；改表喂回 ⇒ 点势按比例变（硬门 3）。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm import _core  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf import vloc_sr_points  # noqa: E402
from adm.session import (  # noqa: E402
    density_g_rows,
    init_vloc_lr_g,
    vloc_lr_g_descriptor,
)
from adm.session._boxes.geometry import mask_radial_table  # noqa: E402
from adm.session._staging import _g_cart_grid  # noqa: E402
from resident_blocks_cases import (  # noqa: E402
    ETA,
    POSITIONS,
    RC,
    SI_UPF,
    dense_session,
    vloc_lr_oracle,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


def _erf_radial(z_valence: float, beta_p: float):
    """合成解析赝势 ``V_loc(r) = −Z·erf(β_p r)/r`` 的径向表 ``(nodes, values, 闭式 v_sr)``。"""
    nodes = np.arange(0, 20001, dtype=np.float64) * 0.002
    values = np.empty_like(nodes)
    for index, radius in enumerate(nodes):
        if radius < 1e-8:
            values[index] = -z_valence * 2.0 * beta_p / math.sqrt(math.pi)
        else:
            values[index] = -z_valence * math.erf(beta_p * radius) / radius
    return nodes, values


def test_erf_vsr_matches_analytic_closed_form_and_boundary_gate() -> None:
    """``method="erf"``：``v_sr = V_loc + Z erf(β_er r)/r`` 对解析闭式 < 1e-7 Ha；边界超门报错。"""
    charge, beta_p, beta_er = 4.0, 0.8, 0.5
    nodes, values = _erf_radial(charge, beta_p)
    result = _core.pw.build_short_radial_spline(
        nodes, values, None, None, "erf", charge, 4.0, 12.0, beta_er, 0.0, 0.02
    )
    sr_nodes = np.asarray(result["nodes"], dtype=np.float64)
    sr_values = np.asarray(result["values"], dtype=np.float64)
    # 节点网格 = 均匀 sr 网格（含 r = 0，步长 0.02，覆盖到 rmax_sr）
    assert sr_nodes[0] == 0.0 and abs(float(np.diff(sr_nodes).min()) - 0.02) <= 1e-12
    assert float(sr_nodes[-1]) >= 12.0
    closed = np.empty_like(sr_nodes)
    for index, radius in enumerate(sr_nodes):
        if radius < 1e-5:
            closed[index] = 2.0 * charge * (beta_er - beta_p) / math.sqrt(math.pi)
        else:
            closed[index] = (
                -charge * math.erf(beta_p * radius) / radius
                + charge * math.erf(beta_er * radius) / radius
            )
    worst = float(np.max(np.abs(sr_values - closed)))
    print(f"ERF_VSR_ANALYTIC_WORST {worst:.6e}")
    assert worst <= 1e-7
    assert float(result["boundary_max"]) < 1e-7
    assert abs(float(result["cutoff_radius"]) - 12.0) <= 1e-12
    # 边界门：rmax_sr 故意设小 ⇒ 残余 |v_sr(2)| = Z(erf(1.6) − erf(1.0))/2 ≈ 0.267 Ha
    with pytest.raises(ValueError, match="rmax_sr"):
        _core.pw.build_short_radial_spline(
            nodes, values, None, None, "erf", charge, 4.0, 2.0, beta_er, 1e-7, 0.02
        )
    # 非法 method / 节点长度不符 ⇒ ValueError（不崩）
    with pytest.raises(ValueError, match="method"):
        _core.pw.build_short_radial_spline(nodes, values, None, None, "bogus")
    with pytest.raises(ValueError):
        _core.pw.build_short_radial_spline(nodes, values[:-3], None, None, "erf")


def test_mask_filter_expectation_and_erf_oracle(si_upf: dict) -> None:
    """``mask``：``V_lr(G) ≈ m̃(|G|)·vloc_g(G)``（G≠0；G=0 走 α_Z 约定不入此门）；``erf`` vs oracle。"""
    session = dense_session(si_upf)
    try:
        rows = np.asarray(density_g_rows(session), dtype=np.int64)
        g_cart = np.asarray(_g_cart_grid(session), dtype=np.float64)
        q_norm = np.linalg.norm(g_cart, axis=1)
        mesh, table = mask_radial_table(ETA, RC)
        mask_spline = CubicSpline1D(mesh, table, "not_a_knot")
        grid = np.linspace(0.0, RC, 40001)
        weights = np.ones(grid.size)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        weights *= float(grid[1] - grid[0]) / 3.0
        mask_values = mask_spline.evaluate(grid)
        m_tilde = np.empty(q_norm.size)
        for index, momentum in enumerate(q_norm):
            argument = momentum * grid
            safe = np.where(argument == 0.0, 1.0, argument)
            sinc = np.where(argument == 0.0, 1.0, np.sin(safe) / safe)
            m_tilde[index] = 4.0 * np.pi * float(
                np.sum(weights * mask_values * grid**2 * sinc)
            )
        init_vloc_lr_g(session, "mask")  # 显式 method="mask"（修复版；与盒 S1 同源复用）
        got = np.zeros(q_norm.size, dtype=np.complex128)
        got[rows] = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
        vloc = np.zeros(q_norm.size, dtype=np.complex128)
        vloc[rows] = np.asarray(session.vloc_g(), dtype=np.complex128)
        nonzero = q_norm > 0.0
        scale = float(np.max(np.abs(vloc[rows])))
        worst = float(np.max(np.abs(got[nonzero] - m_tilde[nonzero] * vloc[nonzero]))) / scale
        print(f"MASK_FILTER_EXPECTATION_REL {worst:.6e}")
        assert worst <= 2e-3
        # erf：vs 独立参考 oracle（解析角积分 + 细网格 Simpson 对 mask；erf 用解析闭式 v_sr）
        descriptor = init_vloc_lr_g(session, "erf", beta_er=0.5, rmax_sr=20.0)
        assert descriptor["method"] == "erf" and descriptor["v_sr_source"] == "unified"
        assert descriptor["max_boundary_v_sr"][0] < 1e-7
        table_got = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
        oracle = vloc_lr_oracle(
            session, si_upf, POSITIONS, RC, ETA, method="erf", beta_er=0.5, rmax_sr=20.0
        )
        diff = float(np.max(np.abs(table_got - oracle[rows])))
        print(f"ERF_VLOC_LR_ORACLE_MAX_DIFF {diff:.6e}")
        assert diff <= 5e-8
    finally:
        session.close()


def test_erfc_alias_bitwise_and_invalid_inputs(si_upf: dict) -> None:
    """``"erfc"`` = ``"erf"`` 别名：同 key、逐位相等、第二次不重算；非法输入 ``ValueError``。"""
    session = dense_session(si_upf)
    try:
        first = init_vloc_lr_g(session, "erf", beta_er=0.6, rmax_sr=18.0)
        reference = np.array(session.vloc_lr_g(), copy=True)
        alias = init_vloc_lr_g(session, "erfc", beta_er=0.6, rmax_sr=18.0)
        assert alias["key"] == first["key"]
        assert alias["method"] == "erf"
        assert alias["requested_method"] == "erfc"
        assert alias["build_count"] == first["build_count"]
        again = init_vloc_lr_g(session, "erf", beta_er=0.6, rmax_sr=18.0)
        assert again["build_count"] == first["build_count"]
        assert np.array_equal(reference, np.asarray(session.vloc_lr_g()))
        # 参数变 ⇒ key 变并重算
        other = init_vloc_lr_g(session, "erf", beta_er=0.9, rmax_sr=18.0)
        assert other["build_count"] == first["build_count"] + 1
        assert other["key"] != first["key"]
        with pytest.raises(ValueError, match="method"):
            init_vloc_lr_g(session, "wang")
        with pytest.raises(ValueError):
            init_vloc_lr_g(session, "erf", beta_er=-1.0)
        with pytest.raises(ValueError):
            init_vloc_lr_g(session, method=7)
        # 边界残余超门（rmax_sr 故意设小）⇒ 可恢复 ValueError（含建议）
        with pytest.raises(ValueError, match="rmax_sr"):
            init_vloc_lr_g(session, "erf", beta_er=0.5, rmax_sr=2.0)
    finally:
        session.close()


def test_box_consumption_guard_rejects_mismatched_method(si_upf: dict) -> None:
    """盒消费守卫：盒 S1(mask) 与 ``vloc_lr_g``(erf) 不一致 ⇒ 盒能量 ``RuntimeError``；纯读不受影响。"""
    from adm.session import calc_energy

    session = dense_session(si_upf)
    try:
        init_vloc_lr_g(session, "mask")  # 与盒 S1 同源（v_sr_source = "box_s1"）
        descriptor = init_vloc_lr_g(session, "erf", beta_er=0.5, rmax_sr=20.0)
        assert descriptor["v_sr_source"] == "unified"
        # 数据面纯读不受影响（ADR-0056：显式读/写回不断档）
        assert np.asarray(session.vloc_lr_g()).size > 0
        assert np.asarray(session.vloc_sr_radial_tables()["values"][0]).size > 0
        occ = np.array([2.0, 2.0])
        with pytest.raises(RuntimeError, match="v_sr_source"):
            calc_energy(session, [occ], np.array([1.0]), -2.837297, strategy="box")
        # 对齐后恢复（mask 与盒 S1 一致）
        aligned = init_vloc_lr_g(session, "mask")
        assert aligned["v_sr_source"] == "box_s1"
        result = calc_energy(session, [occ], np.array([1.0]), -2.837297, strategy="box")
        assert np.isfinite(result["energy"])
        # 非盒读/描述符同样不受 method 混用影响
        assert vloc_lr_g_descriptor(session)["method"] == "mask"
    finally:
        session.close()


def test_session_eval_vloc_sr_points_same_source_and_table_edit(si_upf: dict) -> None:
    """``session.eval_vloc_sr_on_points`` 与纯函数逐位一致；改表喂回 ⇒ 点势按比例变化。"""
    from adm.session._pwproj import species_meta  # noqa: PLC0415

    session = dense_session(si_upf)
    try:
        init_vloc_lr_g(session, "mask")
        tables = session.vloc_sr_radial_tables()
        assert tables["method"] == "mask"
        assert tables["v_sr_source"] == "box_s1"
        points = np.array([[0.0, 0.0, 0.0], [1.3, 2.1, 0.7], [4.6, 4.6, 4.6]])
        from_session = session.eval_vloc_sr_on_points(points)
        species_index, _natom, _count = species_meta(session)
        from_pure = vloc_sr_points.eval_vloc_sr_on_points(
            points,
            np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),
            np.asarray(species_index, dtype=np.int64),
            np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
            tables["values"],
            tables["nodes"],
            tables["cutoff_radii"],
        )
        assert np.array_equal(from_session, from_pure)
        assert np.all(np.isfinite(from_session))
        scaled_tables = [np.asarray(item) * 1.1 for item in tables["values"]]
        scaled = vloc_sr_points.eval_vloc_sr_on_points(
            points,
            np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),
            np.asarray(species_index, dtype=np.int64),
            np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
            scaled_tables,
            tables["nodes"],
            tables["cutoff_radii"],
        )
        assert np.allclose(scaled, 1.1 * from_session, rtol=1e-12, atol=0.0)
    finally:
        session.close()
