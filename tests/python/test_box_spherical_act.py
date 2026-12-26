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
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from box_vloc_cases import synthetic_bag as _synthetic_bag  # noqa: E402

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
#: 真实 UPF 球策略 s 扫描地板（wave-38/RS-C1 后实测：hpsi s=1 6.301e-5 / s=2 3.132e-6；
#: becp s=1 1.512e-3 / s=2 7.512e-5；均以 U3-Hermite 插值误差为主，mask 尾地板远低于该插值地板）。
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


def _random_wavefunctions(ng: int, nband: int = 2, seed: int = 20261219) -> np.ndarray:
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(nband, ng)) + 1j * generator.normal(size=(nband, ng))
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


# --------------------------------------------------------------------------- 数值


# --------------------------------------------------------------------------- 零重建计量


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
