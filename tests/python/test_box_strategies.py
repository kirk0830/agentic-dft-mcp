"""wave-21/E4：小盒叶子接线（kb ``box_uniform``/``box_spherical`` + ``vloc_sr``/``vloc_lr``，threads 轨）。

覆盖（数值对照 + 边界闭合 + 复数场全链路）：

1. **范围分离 vloc（取代 wave-18 D1 旧单函数路线）**：表达式 ``kinetic + vloc_sr +
   vloc_lr``（``vloc_sr`` 走驻留盒 mask 的实空间乘、``vloc_lr`` 走既有效力倒空间路径的势组单次
   FFT 往返）与原始倒空间 vloc 路径（``hpsi_potential``）一致（合成光滑高斯势，目标 ≤1e-8，实测
   ~1e-14）；``V_sr + V_lr = V_loc`` 逐点恒等；两项各自非平凡（去一项差可见）。
2. **kb 两条小盒策略**：合成光滑投影子（``β = e^{-2r²} r^l``，l=1/2）下与生产倒空间投影子一致
   （≤1e-8）；真实 Si UPF 下相对差按**取样混叠口径**断言（实测 ~2.1e-4，容差 <5e-4，且随网格
   加密单调下降——方法性质，不 over-claim 到 1e-8）；单带 squeeze。
3. **球格收敛行为**（A1 Q6 口径）：径向/角度阶数增大使与倒空间参考的相对差下降。
4. **分支闭合表逐支负例**：非 Γ 点 / 非正交胞 → ``ValueError`` 指路非小盒路线；缺盒槽 /
   positions 指纹不符 → ``RuntimeError`` 指路 ``allocate_boxes``；球格点未 setup / 半 setup →
   显式报错；GPU 轨在 add 边界按 ``tracks`` 显式拒绝（禁静默降级）。
5. **球格点 setup 描述符**：``spherical_grid`` 标量声明（阶数/点数/外端半径）与驻留表形状；
   ``box_spherical_points`` / ``weights`` 与 W3 ``build_spherical_grid`` 独立重算逐位一致。

**数据面口径**：act 只读驻留槽（threads 零拷贝视图）——不重下推、不重建几何（``build_atom_boxes``
/``build_mask``/``build_spherical_grid`` 计量见 ``test_boxes.py`` 与本节 setup 计数用例）。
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
from adm.scf.hamiltonian import hpsi_kinetic, hpsi_kb_blocks, hpsi_potential  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.potential import calc_structure_factor, calc_vloc  # noqa: E402
from adm.scf.quadrature import build_spherical_grid  # noqa: E402
from adm.session import Session, init_pwproj_tables, set_positions_charges  # noqa: E402
from adm.session._expression_box import vloc_lr_reciprocal, vloc_sr_box  # noqa: E402
from adm.session._expression_kinds import KIND_REGISTRY  # noqa: E402
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from adm.session._layout import density_g_rows  # noqa: E402

LENGTH = 10.0
CUTOFF = 6.0
RC = 4.0
ETA = 15.0
DR = 0.02
RMAX = 7.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
ONCV_PP_PATH = REPO_ROOT / "tests" / "data" / "Si_ONCV_PBE-1.0.upf"
SPHERICAL_ORDERS = (40, 59)
ALIASING_REL_TOL = 5e-4


def _free_session(upf: dict | None = None, *, kb: bool = False) -> Session:
    session = Session()
    cell = np.eye(3) * LENGTH
    angular = (
        [int(item["angular_momentum"]) for item in upf["nonlocal"]["beta"]] if kb else [0]
    )
    session.setup(cell.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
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


@pytest.fixture(scope="module")
def vloc_case():
    """合成高斯局域势（零尾巴）：驻留 vloc_g + 引用 vloc_g/psi；盒几何带 η=15 的驻留 mask。"""
    session = _free_session()
    basis = enumerate_planewaves(np.eye(3) * LENGTH, CUTOFF)
    mesh = np.arange(1, int(round(RMAX / DR)) + 1) * DR
    steps = np.diff(np.concatenate(([0.0], mesh)))
    weights = 0.5 * steps
    weights[:-1] += 0.5 * steps[1:]
    local = -np.exp(-mesh**2)
    volume = float(basis["volume"])
    structure = calc_structure_factor(basis["g_cart"], POSITIONS)
    vloc_full = calc_vloc(basis["g_cart"], structure, mesh, weights, local, volume, 0.0)
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    session.push_vloc_g(np.asarray(vloc_full, dtype=np.complex128)[density_g_rows(session)])
    session.kinetic(0)[:] = np.asarray(basis["kinetic"])[np.asarray(session.map_wave(0).g_index_glb)]
    session.allocate_boxes(np.array([RC]), eta=ETA)
    psi = _random_wavefunctions(int(rows.size))
    try:
        yield SimpleNamespace(
            session=session, basis=basis, psi=psi, rows=rows, vloc_full=vloc_full,
            shape=tuple(int(v) for v in basis["grid_shape"]),
            npt=int(np.prod(basis["grid_shape"])),
        )
    finally:
        session.clean()


def _expression_act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


# --------------------------------------------------------------------------- 1. 范围分离 vloc


def test_vloc_sr_plus_lr_expression_matches_reciprocal_path(vloc_case) -> None:
    """``kinetic + vloc_sr + vloc_lr`` 与原始倒空间 vloc 路径一致（合成参考 ≤1e-8，实测 ~1e-14）。"""
    session = vloc_case.session
    reference = np.asarray(
        hpsi_kinetic(vloc_case.psi, np.asarray(session.kinetic(0))), dtype=np.complex128
    ) + hpsi_potential(vloc_case.psi, vloc_case.vloc_full, vloc_case.rows, vloc_case.shape)
    for name in ("kb", "vxc", "vh", "vloc"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr")
    session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")
    try:
        computed = _expression_act(session, vloc_case.psi)
    finally:
        session.edit_operator_expression("reset")
    assert np.max(np.abs(reference)) > 1e-4  # 非平凡（anti-vacuous）
    np.testing.assert_allclose(computed, reference, rtol=0.0, atol=1e-8)
    assert np.max(np.abs(computed - reference)) < 1e-11  # 实测 ~1e-14（留足余量）


def test_vloc_sr_and_lr_partition_is_exact_and_both_nontrivial(vloc_case) -> None:
    """``V_sr + V_lr = V_loc`` 势口径恒等；``vloc_sr`` 单独一项非平凡（短程有贡献）。"""
    session = vloc_case.session
    shape, npt, rows = vloc_case.shape, vloc_case.npt, vloc_case.rows
    short_only = vloc_sr_box(session, 0, vloc_case.psi, shape, npt, rows)
    long_potential = vloc_lr_reciprocal(session, 0, vloc_case.psi, shape, npt, rows)
    split_total = np.asarray(short_only, dtype=np.complex128) + hpsi_potential(
        vloc_case.psi, long_potential, rows, shape
    )
    reference = hpsi_potential(vloc_case.psi, vloc_case.vloc_full, rows, shape)
    np.testing.assert_allclose(split_total, reference, rtol=0.0, atol=1e-8)
    # 两项各自非平凡：短程贡献与长程补差都可见（任一项缺一项差 > 1e-6）。
    long_only = hpsi_potential(vloc_case.psi, long_potential, rows, shape)
    assert np.max(np.abs(short_only)) > 1e-6
    assert np.max(np.abs(long_only)) > 1e-6
    assert np.max(np.abs(reference - long_only)) > 1e-6
    # 长程补差 = V_loc − 短程（G 空间逐点恒等）：mask 恰好把全局 V_loc 拆成两份。
    vloc_g = np.asarray(
        vloc_case.vloc_full, dtype=np.complex128
    )  # C-order full grid reference
    assert np.max(np.abs((long_potential - vloc_g))) > 1e-6  # 长程确实改了 V_loc
    assert long_potential.shape == (npt,)


def test_vloc_sr_and_lr_are_additive_in_expression(vloc_case) -> None:
    """同一 kind 重复出现 = 该项倍数（加法语义；组合不物化、按项查表）。"""
    session = vloc_case.session
    for name in ("kb", "vxc", "vh", "vloc"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")
    try:
        single = _expression_act(session, vloc_case.psi)
        session.edit_operator_expression("add", name="vloc_lr_2", kind="vloc_lr")
        doubled = _expression_act(session, vloc_case.psi)
        kinetic = hpsi_kinetic(vloc_case.psi, np.asarray(session.kinetic(0)))
        assert np.max(np.abs(single - kinetic)) > 1e-4  # vloc_lr 项真的在作用
        np.testing.assert_allclose(doubled - kinetic, 2.0 * (single - kinetic), rtol=0.0, atol=1e-12)
    finally:
        session.edit_operator_expression("reset")


# --------------------------------------------------------------------------- 2. kb 小盒策略


def _kb_problem(bag: dict, orders: tuple[int, int] | None = SPHERICAL_ORDERS):
    """真 Session + 驻留 kb 组（P 走 numpy oracle 填位）+ 盒几何（可选球格点阶数）。"""
    session = _free_session(bag, kb=True)
    try:
        basis = enumerate_planewaves(np.eye(3) * LENGTH, CUTOFF)
        map_wave = session.map_wave(0)
        triples = np.asarray(map_wave.g_miller_index).reshape(-1, 3)
        g_cart = triples @ np.asarray(basis["reciprocal"], dtype=np.float64)
        session.kinetic(0)[:] = 0.5 * np.einsum("ij,ij->i", g_cart, g_cart)
        session.g_shifted(0)[:] = g_cart
        projectors, coupling = calc_kb_factorization(
            bag["nonlocal"]["beta"],
            bag["nonlocal"]["dij"],
            POSITIONS,
            g_cart,
            bag["mesh"]["r"],
            bag["mesh"]["rab"],
        )
        session.kb_p(0)[:] = projectors
        session._impl._context.push_kb_c_block(0, np.asarray(coupling, dtype=np.float64).reshape(-1))
        init_pwproj_tables(session, [bag])
        if orders is None:
            session.allocate_boxes(np.array([RC]), eta=ETA)
        else:
            session.allocate_boxes(
                np.array([RC]), eta=ETA, spherical_radial_order=orders[0],
                spherical_angular_order=orders[1],
            )
        rows = np.asarray(map_wave.g_index_glb, dtype=np.int64).reshape(-1)
        blocks, offsets = kb_c_block_layout(session)
        psi = _random_wavefunctions(int(rows.size))
        return SimpleNamespace(
            session=session, basis=basis, rows=rows, psi=psi, projectors=projectors,
            blocks=blocks, offsets=offsets, shape=tuple(int(v) for v in basis["grid_shape"]),
            npt=int(np.prod(basis["grid_shape"])),
        )
    except Exception:
        session.clean()
        raise


def _kb_box_act(case, strategy: str) -> np.ndarray:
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


def test_kb_box_uniform_matches_production_reciprocal_on_smooth_projectors(si_upf) -> None:
    """合成光滑投影子：``box_uniform`` vs 生产倒空间参考 ≤1e-8（实测 ~1e-11 量级）。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        reference = _kb_reference(case)
        computed = _kb_box_act(case, "box_uniform")
        assert np.max(np.abs(reference)) > 1e-6  # 非平凡
        assert np.max(np.abs(computed - reference)) < 1e-8
    finally:
        case.session.clean()


def test_kb_box_spherical_matches_reciprocal_and_converges_with_orders(si_upf) -> None:
    """球格路线：与倒空间参考收敛（径向/角度阶数增大 ⇒ 相对差下降；A1 Q6 口径）。"""
    bag = _synthetic_bag(si_upf)
    relative = []
    for orders in ((16, 17), (24, 29), (40, 59)):
        case = _kb_problem(bag, orders=orders)
        try:
            reference = _kb_reference(case)
            computed = _kb_box_act(case, "box_spherical")
            relative.append(
                float(np.linalg.norm(computed - reference) / np.linalg.norm(reference))
            )
        finally:
            case.session.clean()
    assert relative[-1] < 1e-8  # 高阶收敛到 1e-8 内
    assert relative[-1] < relative[0] and relative[1] <= relative[0]


def test_kb_box_spherical_real_upf_aliasing_口径(si_upf) -> None:
    """真实 Si UPF：与生产倒空间参考相对差按取样混叠口径断言（实测 ~2.1e-4，方法性质）。"""
    case = _kb_problem(si_upf, orders=SPHERICAL_ORDERS)
    try:
        reference = _kb_reference(case)
        computed = _kb_box_act(case, "box_spherical")
        relative = float(np.linalg.norm(computed - reference) / np.linalg.norm(reference))
        assert 0.0 < relative < ALIASING_REL_TOL
    finally:
        case.session.clean()


def test_kb_box_uniform_real_upf_aliasing_口径(si_upf) -> None:
    """真实 Si UPF：``box_uniform`` 与生产倒空间参考相对差同为取样混叠量级（<5e-4）。"""
    case = _kb_problem(si_upf, orders=None)
    try:
        reference = _kb_reference(case)
        computed = _kb_box_act(case, "box_uniform")
        relative = float(np.linalg.norm(computed - reference) / np.linalg.norm(reference))
        assert 0.0 < relative < ALIASING_REL_TOL
    finally:
        case.session.clean()


def test_kb_box_handles_zero_first_radial_node() -> None:
    """r[0]=0（ONCV/PseudoDojo 合法网格）：首点 β(0)=f'(0)（l'Hôpital，f=rβ），box 双策略有限正确。"""
    from scipy.interpolate import CubicSpline  # noqa: PLC0415

    from adm.scf.atom_box import _species_splines  # noqa: PLC0415

    bag = read_upf(ONCV_PP_PATH)
    nodes = np.asarray(bag["mesh"]["r"], dtype=np.float64)
    assert nodes[0] == 0.0 and nodes.size >= 4
    case = _kb_problem(bag, orders=SPHERICAL_ORDERS)
    try:
        spline, _ = _species_splines(case.session, 0)
        at_zero = spline.evaluate_vector_batch(np.array([0.0], dtype=np.float64))
        for channel, beta in enumerate(bag["nonlocal"]["beta"]):
            table = np.asarray(beta["radial"], dtype=np.float64)
            expected = float(CubicSpline(nodes, table, bc_type="not-a-knot").derivative()(0.0))
            value = float(np.asarray(at_zero[int(channel)])[0])
            assert np.isfinite(value)
            assert abs(value - expected) < 1e-10
            if int(beta["angular_momentum"]) >= 1:
                # 解析极限 β(0)=0（f~r^{l+1}）；离散 not-a-knot 样条导数留 O(h) 小量（实测 ~1e-4）。
                assert abs(value) < 1e-3
        reference = _kb_reference(case)
        for strategy in ("box_uniform", "box_spherical"):
            computed = _kb_box_act(case, strategy)
            assert np.all(np.isfinite(computed))
            relative = float(np.linalg.norm(computed - reference) / np.linalg.norm(reference))
            assert 0.0 < relative < ALIASING_REL_TOL, (strategy, relative)
    finally:
        case.session.clean()


def test_kb_box_single_band_squeeze(si_upf) -> None:
    """一维单带入参 squeeze 回 ``(ng,)``，与批量第 0 行一致（1e-14）。"""
    case = _kb_problem(_synthetic_bag(si_upf), orders=None)
    try:
        from adm.scf.hamiltonian import hpsi_kb_uniform

        batched = hpsi_kb_uniform(
            case.psi, case.projectors, case.blocks, case.offsets, float(case.session.volume),
            case.session,
        )
        single = hpsi_kb_uniform(
            case.psi[0], case.projectors, case.blocks, case.offsets,
            float(case.session.volume), case.session,
        )
        assert single.shape == case.psi.shape[1:]
        np.testing.assert_allclose(single, batched[0], rtol=0.0, atol=1e-14)
    finally:
        case.session.clean()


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
        with pytest.raises(RuntimeError, match="球格点未 setup"):
            _kb_box_act(case, "box_spherical")
    finally:
        case.session.clean()


def test_box_strategies_declare_unsupported_on_gpu_track() -> None:
    """GPU 轨：box_* 策略与小盒路线 kind 在 add 边界按 tracks 显式拒绝（禁静默降级）。"""

    class _Host:
        backend = "gpu"

    from adm.session._expression_kinds import resolve_strategy_for_track

    for kind, strategy in (
        ("kb", "box_uniform"),
        ("kb", "box_spherical"),
        ("vloc_sr", None),
        ("vloc_lr", None),
    ):
        with pytest.raises(ValueError, match="不支持当前会话轨"):
            resolve_strategy_for_track(kind, strategy, _Host.backend)
    assert reveal_tracks("kb", "box_uniform") == ("threads", "mpi")


def reveal_tracks(kind: str, strategy: str) -> tuple[str, ...]:
    entry = KIND_REGISTRY[kind]["strategies"][strategy]
    return tuple(str(item) for item in entry["tracks"])
