"""wave-22/B5a-sph：``kb`` 的 ``box_spherical`` threads act（球格点 stencil 上盒 + 球格点求积）。

覆盖（卡面硬门 2/3/4）：

1. **数值**：合成光滑场（合成光滑投影子 + 光滑带限 ψ）s=1 全长 hpsi rel ≤1e-8；同例随机 ψ 的
   U3-Hermite 地板如实钉死（**禁 over-claim**：球格点不在网格节点上 ⇒ 插值误差主导）；
   真实 UPF 按 **s 扫描**（s=1/2）重测 hpsi / becp 地板并记录；vs ``box_uniform`` 同物理一致性
   （容差 = 两者地板之和）。
2. **零重建计量**：act 期 Python ``CubicSpline1D`` 构造 0 / 几何解码 0 / S1-S2 计数不变 /
   ``psinkr`` 同 ``(ik, band, wfc_version)`` 零 iFFT（球格点 stencil 稀疏乘的 C++ 侧
   ``CubicSpline3D`` Hermite 表每带每分量一张 = 既有 B4 U3 核行为，如实记录）。
3. **分支闭合**：s=2 过采样网格路线；单带 squeeze；2 原子 × 2 ζ 的盒/物种切片与 KB 列序；
   缺盒缓存 / 球格点未 setup / positions 指纹不符的显式守卫。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: I001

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
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._expression_box import (  # noqa: E402
    _kb_becp_spherical,
    _psi_spherical,
    kb_box_spherical,
)
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from adm.session._layout import wave_rows  # noqa: E402

LENGTH = 10.0
CUTOFF = 6.0
RC = 4.0
ETA = 15.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
ONCV_PP_PATH = REPO_ROOT / "tests" / "data" / "Si_ONCV_PBE-1.0.upf"
SPHERICAL_ORDERS = (40, 59)
#: 合成光滑场门（s=1，全长 hpsi rel）：光滑投影子 + 光滑带限 ψ（实测 7.46e-9）。
SMOOTH_REL_TOL = 1e-8
#: 真实 UPF 球策略 s 扫描地板（实测钉死：hpsi s=1 6.43e-5 / s=2 6.03e-6；
#: becp s=1 1.51e-3 / s=2 9.89e-5；均以 U3-Hermite 插值误差为主，见卡自测记录）。
ALIASING_S1_REL_TOL = 1e-4
ALIASING_S2_REL_TOL = 1e-5
BECP_S1_REL_TOL = 2e-3
BECP_S2_REL_TOL = 2e-4
#: vs ``box_uniform`` 同例差异门（= 两者地板之和；实测 9.54e-5）。
UNIFORM_CONSISTENCY_TOL = 2e-4


def _free_session(upf: dict, *, kb: bool = False, nband: int = 2) -> Session:
    session = Session()
    angular = [int(item["angular_momentum"]) for item in upf["nonlocal"]["beta"]] if kb else [0]
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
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


def _smooth_wavefunctions(case: object, nband: int = 2, seed: int = 7) -> np.ndarray:
    """光滑带限 ψ：只保留 |G| ≤ 0.7 Bohr⁻¹ 的模（基频壳 + G=0；7 模）——「合成光滑场」ψ 侧。"""
    session = case.session
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    g_cart = np.asarray(session.g_shifted(0), dtype=np.float64).reshape(-1, 3)
    keep = np.flatnonzero(np.linalg.norm(g_cart, axis=1) <= 0.7)
    generator = np.random.default_rng(seed)
    values = np.zeros((nband, rows.size), dtype=np.complex128)
    values[:, keep] = generator.normal(size=(nband, keep.size)) + 1j * generator.normal(
        size=(nband, keep.size)
    )
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _kb_problem(
    bag: dict,
    orders: tuple[int, int] | None = SPHERICAL_ORDERS,
    *,
    refine: int | None = None,
    nband: int = 2,
    cache: bool = True,
):
    """真 Session + 驻留 kb 组 + 盒几何 + 盒缓存表（B5a setup 链）。"""
    session = _free_session(bag, kb=True, nband=nband)
    try:
        basis = enumerate_planewaves(np.eye(3) * LENGTH, CUTOFF)
        map_wave = session.map_wave(0)
        triples = np.asarray(map_wave.g_miller_index).reshape(-1, 3)
        g_cart = triples @ np.asarray(basis["reciprocal"], dtype=np.float64)
        session.push_kinetic(0, 0.5 * np.einsum("ij,ij->i", g_cart, g_cart))
        session.push_g_shifted(0, g_cart)
        projectors, coupling = calc_kb_factorization(
            bag["nonlocal"]["beta"], bag["nonlocal"]["dij"], POSITIONS, g_cart,
            bag["mesh"]["r"], bag["mesh"]["rab"],
        )
        # 无公开 push_kb_p（kb_p 由驻留算 P 内核写）⇒ 夹具经 context 内部写句柄供数。
        session._impl._context.kb_p(0, writeable=True)[:] = projectors
        session._impl._context.push_kb_c_block(0, np.asarray(coupling).reshape(-1))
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
            session=session, rows=rows, psi=psi, blocks=blocks, offsets=offsets,
            shape=tuple(int(v) for v in basis["grid_shape"]), npt=int(np.prod(basis["grid_shape"])),
        )
    except Exception:
        session.clean()
        raise


def _kb_reference(case: object, psi: np.ndarray | None = None) -> np.ndarray:
    session = case.session
    values = case.psi if psi is None else psi
    kinetic = hpsi_kinetic(values, np.asarray(session.kinetic(0)))
    return np.asarray(kinetic, dtype=np.complex128) + hpsi_kb_blocks(
        values, session.kb_p(0), case.blocks, case.offsets, float(session.volume)
    )


def _relative(values: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(values - reference) / np.linalg.norm(reference))


def _kb_box_act(case: object, psi: np.ndarray | None = None, strategy: str = "box_spherical"):
    session = case.session
    values = case.psi if psi is None else psi
    for name in ("vxc", "vh", "vloc", "kb"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="kb_box", kind="kb", strategy=strategy)
    try:
        out = np.zeros_like(values)
        session.hpsi(0, values, out)
        return out
    finally:
        session.edit_operator_expression("reset")


def _spherical_becp(case: object, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    session = case.session
    descriptor = session.box_cache_descriptor()
    points = _psi_spherical(
        session, getattr(session, "_impl", session), 0, psi, descriptor
    )
    return _kb_becp_spherical(session, 0, points, descriptor, session.box_spherical_weights())


# --------------------------------------------------------------------------- 数值


def test_kb_box_spherical_smooth_field_matches_reciprocal(si_upf: dict) -> None:
    """合成光滑场（光滑投影子 + 光滑带限 ψ）：``box_spherical`` s=1 全长 hpsi rel ≤1e-8。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=SPHERICAL_ORDERS)
    try:
        smooth = _smooth_wavefunctions(case)
        computed = _kb_box_act(case, smooth)
        relative = _relative(computed, _kb_reference(case, smooth))
        print(f"KB_BOX_SPHERICAL_SMOOTH_REL {relative:.3e}")
        assert np.max(np.abs(_kb_reference(case, smooth))) > 1e-6  # 非平凡
        assert 0.0 < relative <= SMOOTH_REL_TOL
        # 同例随机 ψ：U3-Hermite 插值误差主导（实测 2.20e-7；如实钉死，禁 over-claim ≤1e-8）。
        random_relative = _relative(_kb_box_act(case), _kb_reference(case))
        print(f"KB_BOX_SPHERICAL_SYNTH_RANDOM_REL {random_relative:.3e}")
        assert 0.0 < random_relative < 5e-7
    finally:
        case.session.clean()


def test_kb_box_spherical_s_scan_aliasing_and_becp(si_upf: dict) -> None:
    """真实 Si UPF：s 扫描（s=1/2）重测 hpsi / becp 地板 + ``vs box_uniform`` 同例一致性。"""
    floors: list[float] = []
    becp_floors: list[float] = []
    for refine in (None, 2):
        case = _kb_problem(si_upf, orders=SPHERICAL_ORDERS, refine=refine)
        try:
            session = case.session
            descriptor = session.box_cache_descriptor()
            computed = _kb_box_act(case)
            relative = _relative(computed, _kb_reference(case))
            becp, projectors = _spherical_becp(case, case.psi)
            becp_relative = _relative(becp, case.psi @ projectors.conj())
            uniform = _kb_box_act(case, strategy="box_uniform")
            uniform_gap = _relative(computed, uniform)
            print(
                f"KB_BOX_SPHERICAL_ALIASING s={descriptor['stencil_grid_refine']} "
                f"hpsi_rel={relative:.3e} becp_rel={becp_relative:.3e} "
                f"vs_uniform={uniform_gap:.3e}"
            )
            floors.append(relative)
            becp_floors.append(becp_relative)
            if refine is None:
                assert uniform_gap < UNIFORM_CONSISTENCY_TOL
            else:
                assert uniform_gap < 2 * ALIASING_S2_REL_TOL + 1e-6
        finally:
            case.session.clean()
    assert 0.0 < floors[0] < ALIASING_S1_REL_TOL
    assert 0.0 < floors[1] < ALIASING_S2_REL_TOL
    assert floors[1] < floors[0] / 10.0  # s=2 加密把 U3 插值主导地板压到 ~1/10.7
    assert 0.0 < becp_floors[0] < BECP_S1_REL_TOL
    assert 0.0 < becp_floors[1] < BECP_S2_REL_TOL
    assert becp_floors[1] < becp_floors[0] / 10.0


def test_kb_box_spherical_oncv_zero_first_node() -> None:
    """ONCV（r[0]=0 首点 l'Hôpital + l=[0,0,1,1]）：有限、混叠量级与 Si 一致。"""
    bag = read_upf(ONCV_PP_PATH)
    assert float(np.asarray(bag["mesh"]["r"])[0]) == 0.0
    case = _kb_problem(bag, orders=SPHERICAL_ORDERS)
    try:
        computed = _kb_box_act(case)
        assert np.all(np.isfinite(computed))
        relative = _relative(computed, _kb_reference(case))
        print(f"KB_BOX_SPHERICAL_ONCV_REL {relative:.3e}")
        assert 0.0 < relative < 5e-4
    finally:
        case.session.clean()


def test_kb_box_spherical_multi_atom_two_zeta_becp_order(si_upf: dict) -> None:
    """2 原子 × l=1 两 ζ：逐盒物种球格点切片 + KB 列序 ``(l,m,atom,ζ)`` 装配。"""
    bag = _synthetic_bag(si_upf)
    angular = np.array([1, 1], dtype=np.int32)
    sites = np.array([[3.0, 3.0, 3.0], [7.4, 6.1, 4.3]])
    orders = (16, 17)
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
        session.allocate_boxes(
            np.array([RC / 1.25]), eta=ETA, spherical_radial_order=orders[0],
            spherical_angular_order=orders[1],
        )
        init_box_cache(session, [bag])
        rows = np.asarray(map_wave.g_index_glb, dtype=np.int64).reshape(-1)
        blocks, offsets = kb_c_block_layout(session)
        psi = _random_wavefunctions(int(rows.size))
        case = SimpleNamespace(session=session, rows=rows, psi=psi, blocks=blocks, offsets=offsets)
        computed = _kb_box_act(case)
        relative = _relative(computed, _kb_reference(case))
        becp, projectors = _spherical_becp(case, psi)
        becp_relative = _relative(becp, psi @ projectors.conj())
        descriptor = session.box_cache_descriptor()
        print(
            f"KB_BOX_SPHERICAL_2ATOM_2ZETA rel={relative:.3e} becp_rel={becp_relative:.3e} "
            f"counts={descriptor['spherical_stencil_point_counts']}"
        )
        assert descriptor["spherical_stencil_point_counts"] == [1760, 1760]
        assert relative < 1e-5
        assert 0.0 < becp_relative < 5e-3  # 插值主导；排序错会是 O(1)
    finally:
        session.close()


def test_kb_box_spherical_single_band_squeeze(si_upf: dict) -> None:
    """一维单带入参 squeeze 回 ``(ng,)``，与批量第 0 行一致。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=SPHERICAL_ORDERS)
    try:
        session = case.session
        batched = kb_box_spherical(session, 0, case.psi, case.shape, case.npt, case.rows)
        single = kb_box_spherical(session, 0, case.psi[0], case.shape, case.npt, case.rows)
        assert single.shape == case.psi.shape[1:]
        np.testing.assert_allclose(single, batched[0], rtol=0.0, atol=1e-14)
    finally:
        case.session.clean()


# --------------------------------------------------------------------------- 零重建计量


def test_kb_box_spherical_act_metering_zero_rebuild_and_psinkr(si_upf: dict, monkeypatch) -> None:
    """act 期零 Python 样条构造 / 零几何解码 / S1-S2 计数不变 / psinkr 同标签零 iFFT。"""
    import adm.math.spline as spline_mod
    import adm.scf.atom_box as atom_box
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

    case = _kb_problem(si_upf, orders=SPHERICAL_ORDERS, nband=1)
    try:
        session = case.session
        session.push_wfc(0, case.psi)
        for name in ("vxc", "vh", "vloc", "kb"):
            session.edit_operator_expression("remove", name=name)
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_spherical")
        monkeypatch.setattr(spline_mod, "CubicSpline1D", _CountingSpline)
        monkeypatch.setattr(atom_box, "CubicSpline1D", _CountingSpline)
        monkeypatch.setattr(local_grid, "_local_deltas", _forbidden)
        monkeypatch.setattr(boxes_geometry, "_build_geometry", _forbidden)
        base_spline = session.box_spline_build_count
        base_table = session.box_table_build_count
        out = np.zeros_like(case.psi)
        session.hpsi(0, None, out)
        first = session.psinkr_descriptor()["ifft_count"]
        assert first == 1  # 1 带 × 首次 ensure（psinkr 惰性块路径被消费）
        assert session.psinkr_descriptor()["ready"] is True
        for _ in range(2):
            session.hpsi(0, None, out)
        after = session.psinkr_descriptor()["ifft_count"]
        assert after == first  # 同 (ik, band, wfc_version) 重复 ensure 零 iFFT
        assert session.box_spline_build_count == base_spline  # S1 未重建
        assert session.box_table_build_count == base_table  # S2（含球格点 stencil）未重建
        assert constructed["spline"] == 0  # 零 Python 样条构造（零 Python 插值）
        session.ensure_psinkr(0, 0)
        session.hpsi(0, None, out)
        assert session.psinkr_descriptor()["ifft_count"] == after
        assert _relative(out, _kb_reference(case)) < 2e-4
    finally:
        session.edit_operator_expression("reset")
        session.clean()


def test_kb_box_spherical_s2_route_and_explicit_psi(si_upf: dict, monkeypatch) -> None:
    """s=2 过采样网格路线 + 显式 ψ（batch ≠ 驻留 wfc）不消费 psinkr 块。"""
    import adm.math.spline as spline_mod

    case = _kb_problem(si_upf, orders=SPHERICAL_ORDERS, refine=2)
    try:
        session = case.session
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_refine"] == 2
        assert descriptor["stencil_grid_shape"] == [50, 50, 50]
        constructed = {"spline": 0}
        original = spline_mod.CubicSpline1D

        class _CountingSpline(original):
            def __init__(self, *args, **kwargs) -> None:
                constructed["spline"] += 1
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(spline_mod, "CubicSpline1D", _CountingSpline)
        computed = _kb_box_act(case)
        assert _relative(computed, _kb_reference(case)) < ALIASING_S2_REL_TOL
        assert constructed["spline"] == 0
        # 显式 ψ（驻留 wfc 未写）：走 B4 `_grid_field` + 球格点 stencil 稀疏乘，数值正确。
        assert session.psinkr_descriptor()["ifft_count"] == 0
    finally:
        case.session.clean()


# --------------------------------------------------------------------------- 守卫负例


def test_kb_box_spherical_guards(si_upf: dict) -> None:
    """缺盒缓存 ⇒ 指路 ``init_box_cache``；球格点未 setup ⇒ 指路 ``allocate_boxes``；positions 指纹。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=SPHERICAL_ORDERS, cache=False)
    try:
        with pytest.raises(RuntimeError, match="init_box_cache"):
            _kb_box_act(case)
    finally:
        case.session.clean()
    plain = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        with pytest.raises(RuntimeError, match="球格点未 setup"):
            _kb_box_act(plain)
    finally:
        plain.session.clean()
    moved = _kb_problem(_synthetic_bag(si_upf), orders=SPHERICAL_ORDERS)
    try:
        set_positions_charges(moved.session, POSITIONS + 0.25, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            _kb_box_act(moved)
    finally:
        moved.session.clean()
