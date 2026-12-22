"""wave-21/E4 + wave-22/B5a：小盒叶子接线（kb ``box_uniform``/``box_spherical`` + ``vloc_sr``/``vloc_lr``，threads 轨）。

〔wave-22/B5a（机制 G 两段式第二段）〕：``kb`` 的 ``box_uniform`` threads 数值段按新数据流重建并
重基线；``box_spherical`` threads 轨随后按 **B5a-sph** 重建（球格点 stencil S2 表 + 球格点求积；
详测见 ``test_box_spherical_act.py`` / ``test_box_spherical_stencil.py``，本文件保留 setup 描述符与
守卫段）。``vloc_sr``/``vloc_lr`` 数值段归 B5b（本文件只保留守卫负例）。

覆盖：

1. **kb ``box_uniform`` 数值**：合成光滑投影子（含 l=1 两 ζ 通道，多 ζ 排序）vs 生产倒空间参考
   ≤1e-8；真实 Si UPF 与 ONCV（r[0]=0、l=[0,0,1,1]）按 **s 扫描**重测混叠地板（s=1/2 实测记录，
   不沿用旧 1e-4–2e-3 数字）；``becp`` vs 倒空间 ``P†ψ`` 同口径对照（容差 = 实测混叠地板）。
2. **零重建计量**：act 期 Python ``CubicSpline1D`` 构造 0、S1/S2 构造计数不变、几何解码 0、
   ``psinkr`` 同 ``(ik, band, wfc_version)`` 命中零 iFFT；s≥2 路线走 ``grid_refine``（如实记录）。
3. **球格点 setup 描述符**：``spherical_grid`` 标量声明（阶数/点数/外端半径）与驻留表形状；
   ``box_spherical_points`` / ``weights`` 与 W3 ``build_spherical_grid`` 独立重算逐位一致。
4. **分支闭合表逐支负例**：非 Γ 点 / 非正交胞 → ``ValueError`` 指路非小盒路线；缺盒槽 /
   positions 指纹不符 → ``RuntimeError`` 指路 ``allocate_boxes``；缺盒缓存 → 指路
   ``init_box_cache``；球格点未 setup / 半 setup → 显式报错；GPU 自 wave-25/G6a 起 add 边界
   接受（``BOX_TRACKS`` 含 gpu）；未知轨显式拒绝（禁静默降级）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: I001（与其它 session 测试同一导入顺序：numpy 先于 adm）

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.quadrature import build_spherical_grid  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._expression_box import (  # noqa: E402
    _kb_becp_uniform,
    kb_box_uniform,
    vloc_lr_reciprocal,
    vloc_sr_box,
)
from adm.session._expression_kinds import KIND_REGISTRY  # noqa: E402
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402

LENGTH = 10.0
CUTOFF = 6.0
RC = 4.0
ETA = 15.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
ONCV_PP_PATH = REPO_ROOT / "tests" / "data" / "Si_ONCV_PBE-1.0.upf"
SPHERICAL_ORDERS = (40, 59)
#: 合成光滑投影子门（s=1，倒空间 canonical 对照）。
SYNTHETIC_REL_TOL = 1e-8
#: 真实 UPF 混叠地板门（s=1/2 实测钉死；见卡自测记录）。
ALIASING_S1_REL_TOL = 5e-5
ALIASING_S2_REL_TOL = 2e-6
BECP_S1_REL_TOL = 1e-3
BECP_S2_REL_TOL = 2e-5


def _free_session(upf: dict | None = None, *, kb: bool = False, nband: int = 2) -> Session:
    session = Session()
    cell = np.eye(3) * LENGTH
    angular = (
        [int(item["angular_momentum"]) for item in upf["nonlocal"]["beta"]] if kb else [0]
    )
    session.setup(cell.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.asarray(angular, dtype=np.int32), 1)
    session.allocate_potential()
    if kb:
        session.allocate_rho()
        session.allocate_forces(
            1,
            [np.asarray(angular, dtype=np.int32)],
            [int(np.asarray(upf["mesh"]["r"]).size)],
            np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0 * CUTOFF,
        )
    else:
        session.allocate_forces(
            1, [np.array([0], dtype=np.int32)], [4], np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32), 4.0 * CUTOFF,
        )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    return session


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


def _synthetic_bag(upf: dict) -> dict:
    """合成光滑投影子（l=1 两 ζ 通道，β(r) = e^{-2r²}·r 与 e^{-3r²}·r；r·β 表口径同 UPF）+ D_ij。"""
    mesh_r = np.asarray(upf["mesh"]["r"], dtype=np.float64)
    beta = [
        {"angular_momentum": 1, "radial": mesh_r * np.exp(-2.0 * mesh_r**2) * mesh_r},
        {"angular_momentum": 1, "radial": mesh_r * np.exp(-3.0 * mesh_r**2) * mesh_r},
    ]
    dij = np.array([[0.5, 0.0], [0.0, 0.3]], dtype=np.float64)
    return {**upf, "nonlocal": {"beta": beta, "dij": dij}}


def _random_wavefunctions(ng: int, nband: int = 2, seed: int = 20261219) -> np.ndarray:
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(nband, ng)) + 1j * generator.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


# --------------------------------------------------------------------------- 2. kb 小盒策略


def _kb_problem(
    bag: dict,
    orders: tuple[int, int] | None = SPHERICAL_ORDERS,
    *,
    refine: int | None = None,
    nband: int = 2,
    cache: bool = True,
):
    """真 Session + 驻留 kb 组（P 走 numpy oracle 填位）+ 盒几何 + 盒缓存表（B5a setup 链）。"""
    session = _free_session(bag, kb=True, nband=nband)
    try:
        basis = enumerate_planewaves(np.eye(3) * LENGTH, CUTOFF)
        map_wave = session.map_wave(0)
        triples = np.asarray(map_wave.g_miller_index).reshape(-1, 3)
        g_cart = triples @ np.asarray(basis["reciprocal"], dtype=np.float64)
        session.push_kinetic(0, 0.5 * np.einsum("ij,ij->i", g_cart, g_cart))
        session.push_g_shifted(0, g_cart)
        projectors, coupling = calc_kb_factorization(
            bag["nonlocal"]["beta"],
            bag["nonlocal"]["dij"],
            POSITIONS,
            g_cart,
            bag["mesh"]["r"],
            bag["mesh"]["rab"],
        )
        # 无公开 push_kb_p（kb_p 由驻留算 P 内核写）⇒ 夹具经 context 内部写句柄供数。
        session._impl._context.kb_p(0, writeable=True)[:] = projectors
        session._impl._context.push_kb_c_block(0, np.asarray(coupling, dtype=np.float64).reshape(-1))
        init_pwproj_tables(session, [bag])
        declarations = {} if refine is None else {"box_refine_by_species": np.array([refine])}
        if orders is None:
            session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
        else:
            session.allocate_boxes(
                np.array([RC]), eta=ETA, spherical_radial_order=orders[0],
                spherical_angular_order=orders[1], **declarations,
            )
        if cache:
            init_box_cache(session, [bag])
        rows = np.asarray(map_wave.g_index_glb, dtype=np.int64).reshape(-1)
        blocks, offsets = kb_c_block_layout(session)
        psi = _random_wavefunctions(int(rows.size), nband=nband)
        return SimpleNamespace(
            session=session, basis=basis, rows=rows, psi=psi, projectors=projectors,
            blocks=blocks, offsets=offsets, shape=tuple(int(v) for v in basis["grid_shape"]),
            npt=int(np.prod(basis["grid_shape"])),
        )
    except Exception:
        session.clean()
        raise


def _expression_act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def _kb_box_act(case, strategy: str = "box_uniform") -> np.ndarray:
    session = case.session
    for name in ("vxc", "vh", "vloc", "kb"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="kb_box", kind="kb", strategy=strategy)
    try:
        return _expression_act(session, case.psi)
    finally:
        session.edit_operator_expression("reset")


def _kb_reference(case) -> np.ndarray:
    session = case.session
    kinetic = hpsi_kinetic(case.psi, np.asarray(session.kinetic(0)))
    return np.asarray(kinetic, dtype=np.complex128) + hpsi_kb_blocks(
        case.psi, session.kb_p(0), case.blocks, case.offsets, float(session.volume)
    )


def _relative(values: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(values - reference) / np.linalg.norm(reference))


# --------------------------------------------------------------------------- 3. kb 新数据流数值


def test_kb_box_uniform_matches_reciprocal_on_smooth_projectors(si_upf) -> None:
    """合成光滑投影子（l=1 两 ζ 通道）：``box_uniform`` vs 倒空间 canonical ≤1e-8。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        reference = _kb_reference(case)
        computed = _kb_box_act(case, "box_uniform")
        assert np.max(np.abs(reference)) > 1e-6  # 非平凡（anti-vacuous）
        relative = _relative(computed, reference)
        print(f"KB_BOX_UNIFORM_SYNTHETIC_REL {relative:.3e}")
        assert relative <= SYNTHETIC_REL_TOL
    finally:
        case.session.clean()


def test_kb_box_uniform_s_scan_aliasing_and_becp(si_upf) -> None:
    """真实 Si UPF：s 扫描重测混叠地板（s=1/2）+ becp vs 倒空间 ``P†ψ`` 同口径对照。"""
    floors: list[float] = []
    becp_floors: list[float] = []
    for refine in (None, 2):
        case = _kb_problem(si_upf, orders=None, refine=refine)
        try:
            session = case.session
            desktop = session.box_cache_descriptor()
            route = "grid_gather" if refine is None else "grid_refine"
            computed = _kb_box_act(case, "box_uniform")
            relative = _relative(computed, _kb_reference(case))
            psi_boxes = session.upload_wave_to_boxes(0, case.psi, route=route)
            becp, projectors = _kb_becp_uniform(
                session, 0, psi_boxes, desktop, session.boxes_descriptor(),
                session.box_grid_weights(),
            )
            becp_relative = _relative(becp, case.psi @ projectors.conj())
            print(
                f"KB_BOX_UNIFORM_ALIASING s={desktop['stencil_grid_refine']} "
                f"hpsi_rel={relative:.3e} becp_rel={becp_relative:.3e}"
            )
            floors.append(relative)
            becp_floors.append(becp_relative)
        finally:
            case.session.clean()
    assert 0.0 < floors[0] < ALIASING_S1_REL_TOL
    assert 0.0 < floors[1] < ALIASING_S2_REL_TOL
    assert floors[1] < floors[0] / 10.0  # s=2 加密把混叠地板压下一个量级
    assert 0.0 < becp_floors[0] < BECP_S1_REL_TOL
    assert 0.0 < becp_floors[1] < BECP_S2_REL_TOL
    assert becp_floors[1] < becp_floors[0] / 10.0


def test_kb_box_uniform_handles_zero_first_radial_node() -> None:
    """ONCV（r[0]=0 首点 l'Hôpital + l=[0,0,1,1] 多 ζ）：有限、与倒空间参考混叠量级一致。"""
    bag = read_upf(ONCV_PP_PATH)
    assert float(np.asarray(bag["mesh"]["r"])[0]) == 0.0
    case = _kb_problem(bag, orders=None)
    try:
        reference = _kb_reference(case)
        computed = _kb_box_act(case, "box_uniform")
        assert np.all(np.isfinite(computed))
        relative = _relative(computed, reference)
        print(f"KB_BOX_UNIFORM_ONCV_REL {relative:.3e}")
        assert 0.0 < relative < ALIASING_S1_REL_TOL
    finally:
        case.session.clean()


def test_kb_box_uniform_multi_atom_two_zeta_becp_order(si_upf) -> None:
    """2 原子 × l=1 两 ζ：KB 列序 (l, m, atom, ζ) 与盒行序 (l, ζ, m) 不同，元组权威装配须正确。"""
    bag = _synthetic_bag(si_upf)
    angular = np.array([1, 1], dtype=np.int32)
    sites = np.array([[3.0, 3.0, 3.0], [7.4, 6.1, 4.3]])
    session = Session()
    try:
        session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
        session.allocate_eigensolve(2, 2)
        session.allocate_kb(angular, 2)
        session.allocate_potential()
        session.allocate_rho()
        session.allocate_forces(
            2, [angular], [int(np.asarray(bag["mesh"]["r"]).size)], np.array([0], dtype=np.uint8),
            np.zeros(2, dtype=np.int32), 4.0 * CUTOFF,
        )
        session.push_positions(sites)
        set_positions_charges(session, sites, np.array([4.0, 4.0]))
        basis = enumerate_planewaves(np.eye(3) * LENGTH, CUTOFF)
        map_wave = session.map_wave(0)
        g_cart = np.asarray(map_wave.g_miller_index).reshape(-1, 3) @ np.asarray(
            basis["reciprocal"], dtype=np.float64
        )
        session.push_kinetic(0, 0.5 * np.einsum("ij,ij->i", g_cart, g_cart))
        session.push_g_shifted(0, g_cart)
        projectors, coupling = calc_kb_factorization(
            bag["nonlocal"]["beta"], bag["nonlocal"]["dij"], sites, g_cart,
            bag["mesh"]["r"], bag["mesh"]["rab"],
        )
        # 无公开 push_kb_p（kb_p 由驻留算 P 内核写）⇒ 夹具经 context 内部写句柄供数。
        session._impl._context.kb_p(0, writeable=True)[:] = projectors
        session._impl._context.push_kb_c_block(0, np.asarray(coupling).reshape(-1))
        init_pwproj_tables(session, [bag])
        session.allocate_boxes(np.array([RC / 1.25]), eta=ETA)
        init_box_cache(session, [bag])
        rows = np.asarray(map_wave.g_index_glb, dtype=np.int64).reshape(-1)
        blocks, offsets = kb_c_block_layout(session)
        psi = _random_wavefunctions(int(rows.size))
        reference = np.asarray(
            hpsi_kinetic(psi, np.asarray(session.kinetic(0))), dtype=np.complex128
        ) + hpsi_kb_blocks(psi, session.kb_p(0), blocks, offsets, float(session.volume))
        for name in ("vxc", "vh", "vloc", "kb"):
            session.edit_operator_expression("remove", name=name)
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        computed = _expression_act(session, psi)
        relative = _relative(computed, reference)
        print(f"KB_BOX_UNIFORM_2ATOM_2ZETA_REL {relative:.3e}")
        assert relative <= SYNTHETIC_REL_TOL
    finally:
        session.close()


def test_kb_box_uniform_single_band_squeeze(si_upf) -> None:
    """一维单带入参 squeeze 回 ``(ng,)``，与批量第 0 行一致。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        session = case.session
        batched = kb_box_uniform(
            session, 0, case.psi, case.shape, case.npt, case.rows
        )
        single = kb_box_uniform(
            session, 0, case.psi[0], case.shape, case.npt, case.rows
        )
        assert single.shape == case.psi.shape[1:]
        np.testing.assert_allclose(single, batched[0], rtol=0.0, atol=1e-14)
    finally:
        case.session.clean()


# --------------------------------------------------------------------------- 4. 零重建计量


def test_kb_box_uniform_act_metering_zero_rebuild_and_psinkr(si_upf, monkeypatch) -> None:
    """act 期零样条构造 / 零几何解码 / S1-S2 计数不变 / psinkr 同标签零 iFFT。"""
    import adm.scf.atom_box as atom_box
    import adm.math.spline as spline_mod
    import adm.scf.box_local_grid as local_grid
    import adm.session._boxes.geometry as boxes_geometry

    constructed = {"spline": 0}
    original = spline_mod.CubicSpline1D

    class _CountingSpline(original):
        def __init__(self, *args, **kwargs) -> None:
            constructed["spline"] += 1
            super().__init__(*args, **kwargs)

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("act 期不应调几何解码/几何重建")

    case = _kb_problem(si_upf, orders=None, nband=1)
    try:
        session = case.session
        session.push_wfc(0, case.psi)
        for name in ("vxc", "vh", "vloc", "kb"):
            session.edit_operator_expression("remove", name=name)
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        monkeypatch.setattr(spline_mod, "CubicSpline1D", _CountingSpline)
        monkeypatch.setattr(atom_box, "CubicSpline1D", _CountingSpline)
        monkeypatch.setattr(local_grid, "_local_deltas", _forbidden)
        monkeypatch.setattr(boxes_geometry, "_build_geometry", _forbidden)
        base_spline = session.box_spline_build_count
        base_table = session.box_table_build_count
        out = np.zeros_like(case.psi)
        session.hpsi(0, None, out)
        first = session.psinkr_descriptor()["ifft_count"]
        assert first == 1  # 1 带 × 首次 ensure
        assert session.psinkr_descriptor()["ready"] is True
        for _ in range(2):
            session.hpsi(0, None, out)
        after = session.psinkr_descriptor()["ifft_count"]
        assert after == first  # 同 (ik, band, wfc_version) 重复 ensure 零 iFFT
        assert session.box_spline_build_count == base_spline  # S1 未重建
        assert session.box_table_build_count == base_table  # S2 未重建
        assert constructed["spline"] == 0  # 零 Python 样条构造（零 Python 插值）
        # 势组共享语境：先 ensure 同带（块命中），act 的 ensure 边际零 iFFT。
        session.ensure_psinkr(0, 0)
        session.hpsi(0, None, out)
        assert session.psinkr_descriptor()["ifft_count"] == after
        assert _relative(out, _kb_reference(case)) < ALIASING_S1_REL_TOL
    finally:
        session.edit_operator_expression("reset")
        session.clean()


def test_kb_box_uniform_s2_route_and_offnode_spline_branch(si_upf, monkeypatch) -> None:
    """s=2 节点对齐走 ``grid_refine``；非节点几何走 U3 ``spline``（CubicSpline1D 仍 0）。"""
    import adm.math.spline as spline_mod

    case = _kb_problem(si_upf, orders=None, refine=2)
    try:
        session = case.session
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_refine"] == 2
        assert descriptor["stencil_grid_node_aligned"] is True
        base_spline = session.box_spline_build_count
        base_table = session.box_table_build_count
        computed = _kb_box_act(case, "box_uniform")
        assert _relative(computed, _kb_reference(case)) < ALIASING_S2_REL_TOL
        assert session.box_spline_build_count == base_spline
        assert session.box_table_build_count == base_table
    finally:
        session.clean()
    # 非节点几何（agent 改 origin）：node_aligned=False ⇒ s=1 走 upload_boxes_from_grid。
    shifted = _kb_problem(si_upf, orders=None)
    try:
        session = shifted.session
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) + 0.13)
        init_box_cache(session, [si_upf])
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_node_aligned"] is False
        constructed = {"spline": 0}
        original = spline_mod.CubicSpline1D

        class _CountingSpline(original):
            def __init__(self, *args, **kwargs) -> None:
                constructed["spline"] += 1
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(spline_mod, "CubicSpline1D", _CountingSpline)
        computed = _kb_box_act(shifted, "box_uniform")
        assert np.all(np.isfinite(computed))
        relative = _relative(computed, _kb_reference(shifted))
        print(f"KB_BOX_UNIFORM_OFFNODE_REL {relative:.3e}")
        assert relative < 5e-4  # 实测 1.0e-4（U3 插值 O(h⁴) + 盒求积混叠）
        assert constructed["spline"] == 0
        # 驻留 wfc 语境（batch == wfc）：psinkr 惰性块 + upload_boxes_from_grid（U3 核）同几何。
        for name in ("vxc", "vh", "vloc", "kb"):
            session.edit_operator_expression("remove", name=name)
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        session.push_wfc(0, shifted.psi)
        out = np.zeros_like(shifted.psi)
        session.hpsi(0, None, out)
        session.edit_operator_expression("reset")
        assert _relative(out, _kb_reference(shifted)) < 5e-4
    finally:
        shifted.session.clean()


def test_kb_box_uniform_requires_box_cache_and_spherical_act_runs(si_upf) -> None:
    """缺盒缓存 ⇒ 指路 ``init_box_cache``；球格点 threads act 已重建（B5a-sph，不再阻塞）。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None, cache=False)
    try:
        with pytest.raises(RuntimeError, match="init_box_cache"):
            _kb_box_act(case, "box_uniform")
    finally:
        case.session.clean()
    spherical = _kb_problem(si_upf, orders=SPHERICAL_ORDERS)
    try:
        out = _kb_box_act(spherical, "box_spherical")
        assert np.all(np.isfinite(out))
        assert _relative(out, _kb_reference(spherical)) < 1e-4
    finally:
        spherical.session.clean()



# --------------------------------------------------------------------------- 3. 球格点 setup 描述符


def test_spherical_setup_descriptor_and_tables_match_quadrature_builder(si_upf) -> None:
    """``spherical_grid`` 标量声明 + 驻留表与 W3 ``build_spherical_grid`` 独立重算逐位一致。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=SPHERICAL_ORDERS)
    try:
        descriptor = case.session.boxes_descriptor()
        spherical = descriptor["spherical_grid"]
        assert spherical["radial_order"] == SPHERICAL_ORDERS[0]
        assert spherical["angular_order"] == SPHERICAL_ORDERS[1]
        assert spherical["outer_radius"] == [RC]
        expected_points, expected_weights = build_spherical_grid(
            SPHERICAL_ORDERS[0], SPHERICAL_ORDERS[1], RC
        )
        assert spherical["npoint"] == int(expected_weights.size)
        assert spherical["npoint_by_species"] == [int(expected_weights.size)]
        assert case.session.box_spherical_points().tobytes() == expected_points.tobytes()
        assert case.session.box_spherical_weights().tobytes() == expected_weights.tobytes()
    finally:
        case.session.clean()


def test_spherical_absent_by_default_and_half_setup_rejected(si_upf) -> None:
    """省略阶数 ⇒ ``spherical_grid=None``；只给一个阶数 = 半 setup 显式 ValueError。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        assert case.session.boxes_descriptor()["spherical_grid"] is None
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            case.session.box_spherical_points()
    finally:
        case.session.clean()
    session = _free_session()
    try:
        with pytest.raises(ValueError, match="同时给"):
            session.allocate_boxes(
                np.array([RC]), eta=ETA, spherical_radial_order=20, spherical_angular_order=None
            )
    finally:
        session.clean()


# --------------------------------------------------------------------------- 4. 分支闭合负例


def _stub_session(*, nk: int = 1, lattice: np.ndarray | None = None) -> object:
    return SimpleNamespace(
        nk=nk,
        lattice=lambda: (np.eye(3) * LENGTH if lattice is None else lattice).reshape(-1),
    )


def test_box_kinds_reject_non_gamma_point_pointing_to_reciprocal() -> None:
    """非 Γ 点（nk>1 或 ik≠0）⇒ ``ValueError`` 指路非小盒策略（kb reciprocal / vloc）。"""
    batch = np.zeros((1, 2), dtype=np.complex128)
    for nk, ik in ((2, 0), (1, 1)):
        stub = _stub_session(nk=nk)
        with pytest.raises(ValueError, match="限 Γ 点"):
            vloc_sr_box(stub, ik, batch, (2, 2, 2), 8, np.array([0]))
        with pytest.raises(ValueError, match="限 Γ 点"):
            vloc_lr_reciprocal(stub, ik, batch, (2, 2, 2), 8, np.array([0]))
        with pytest.raises(ValueError, match="reciprocal"):
            KIND_REGISTRY["kb"]["strategies"]["box_uniform"]["act"](
                stub, ik, batch, (2, 2, 2), 8, np.array([0])
            )
        with pytest.raises(ValueError, match="reciprocal"):
            KIND_REGISTRY["kb"]["strategies"]["box_spherical"]["act"](
                stub, ik, batch, (2, 2, 2), 8, np.array([0])
            )


def test_box_kinds_reject_triclinic_cell_pointing_to_reciprocal() -> None:
    """非正交胞 ⇒ ``ValueError`` 指路非小盒策略（阶段 A 边界）。"""
    batch = np.zeros((1, 2), dtype=np.complex128)
    lattice = np.eye(3) * LENGTH
    lattice[0, 1] = 1.5
    stub = _stub_session(nk=1, lattice=lattice)
    with pytest.raises(ValueError, match="限正交胞"):
        vloc_sr_box(stub, 0, batch, (2, 2, 2), 8, np.array([0]))
    with pytest.raises(ValueError, match="限正交胞"):
        vloc_lr_reciprocal(stub, 0, batch, (2, 2, 2), 8, np.array([0]))
    with pytest.raises(ValueError, match="限正交胞"):
        KIND_REGISTRY["kb"]["strategies"]["box_spherical"]["act"](
            stub, 0, batch, (2, 2, 2), 8, np.array([0])
        )


def test_box_strategies_require_box_slot_and_fingerprint(si_upf) -> None:
    """缺盒槽 ⇒ 守卫指路 ``allocate_boxes``；positions 变更 ⇒ 指纹不符报错要求重建。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=SPHERICAL_ORDERS)
    try:
        session = case.session
        session.edit_operator_expression("remove", name="kb")
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        set_positions_charges(session, POSITIONS + 0.25, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            _expression_act(session, case.psi)
    finally:
        case.session.clean()
    session = _free_session()
    try:
        session.edit_operator_expression("remove", name="kb")
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            _expression_act(session, np.zeros((1, int(np.asarray(session.map_wave(0).g_index_glb).size)), dtype=np.complex128))
    finally:
        session.clean()


def test_box_spherical_requires_spherical_setup(si_upf) -> None:
    """球格点未 setup ⇒ ``box_spherical`` act 显式报错指路 ``allocate_boxes`` 的阶数入参。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        session = case.session
        session.edit_operator_expression("remove", name="kb")
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_spherical")
        with pytest.raises(RuntimeError, match="球格点未 setup"):
            _expression_act(session, case.psi)
    finally:
        case.session.clean()


def test_box_strategies_accept_gpu_track_after_g6a() -> None:
    """wave-25/G6a：BOX_TRACKS 加 gpu ⇒ box_* 策略与小盒路线 kind 在 add 边界接受 gpu；
    未知轨仍按 tracks 显式 ValueError（禁静默降级）。"""
    from adm.session._expression_kinds import resolve_strategy_for_track

    for kind, strategy in (
        ("kb", "box_uniform"),
        ("kb", "box_spherical"),
        ("vloc_sr", None),
        ("vloc_lr", None),
    ):
        resolved = resolve_strategy_for_track(kind, strategy, "gpu")
        assert resolved in KIND_REGISTRY[kind]["strategies"]
        with pytest.raises(ValueError, match="不支持当前会话轨"):
            resolve_strategy_for_track(kind, strategy, "quantum")
    assert reveal_tracks("kb", "box_uniform") == ("threads", "mpi", "gpu")


def test_kb_box_uniform_gpu_track_matches_cpu(si_upf) -> None:
    """wave-25/G6c：GPU 轨 kb 小盒 act 半开态拒支已删——真 GPU 数值门 ≤1e-12。

    跨轨数值矩阵（uniform/spherical × s=1/2 × becp/注入缝/计数）在
    ``test_gpu_session/test_gpu_box_kb_act.py``；此处只钉「gpu 轨可跑且与 CPU 同代数」。
    """
    sys.path.insert(0, str(REPO_ROOT / "tests" / "python" / "test_gpu_session"))
    from gpu_cases import gpu_unavailable_reason  # noqa: PLC0415
    from test_gpu_box_kb_act import compare_kb_box_uniform_tracks  # noqa: PLC0415

    problem = gpu_unavailable_reason()
    if problem is not None:
        pytest.skip(problem)
    relative = compare_kb_box_uniform_tracks(si_upf)
    print(f"KB_BOX_UNIFORM_GPU_VS_CPU rel={relative:.3e}")
    assert relative <= 1e-12


def reveal_tracks(kind: str, strategy: str) -> tuple[str, ...]:
    entry = KIND_REGISTRY[kind]["strategies"][strategy]
    return tuple(str(item) for item in entry["tracks"])
