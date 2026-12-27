"""U1 收尾：显式 ``g_cart`` 列表纯函数 ``V_LR(G)`` 硬门（ADR-0087 A2 / ADR-0056）。

覆盖：
  - 非 session 纯函数自足：``calc_vloc_lr_on_g_list`` 只用显式入参，与驻留 ``vloc_lr_g``
    在同一 G 子集上逐值对拍（多物种按物种筛原子调 ``calc_vloc`` 累加，禁 ``S_total`` 近似）；
  - FCC a=10.2 Bohr 双原子 + 近核多点：``V_SR`` + ``V_LR^{G-list}`` 在 ``g_cut=4.0``
    相对 ``g_cut=18.0`` 收敛参考差 < 1e-6 Ha，并报告自收敛漂移；
  - 改 ``v_sr_tables`` 乘常数立即改变输出（显式数据面自检）；非法输入可恢复。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.io import read_upf  # noqa: E402
from adm.scf import eval_g_field_on_points, eval_vloc_sr_on_points  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    calc_vloc_lr_on_g_list,
    density_g_rows,
    init_vloc_lr_g,
    set_positions_charges,
)
from adm.session._staging import _g_cart_grid  # noqa: E402
from resident_blocks_cases import CUTOFF, SI_UPF, vloc_g_c  # noqa: E402

A_BOHR = 10.2
CELL = np.eye(3) * A_BOHR
POSITIONS = np.array([[0.0, 0.0, 0.0], [A_BOHR / 4.0, A_BOHR / 4.0, A_BOHR / 4.0]])
CHARGES = np.array([4.0, 4.0])
POINTS = np.array(
    [
        [0.08, 0.11, 0.17],  # 近核
        [0.0, 0.0, 0.0],
        [A_BOHR / 4.0, A_BOHR / 4.0, A_BOHR / 4.0],
        [2.3, 1.7, 3.1],
        [5.1, 5.1, 5.1],
        [0.3, 0.2, 0.1],  # 距核 ≈0.37 Bohr 近核点（审计 §5 口径）
    ],
    dtype=np.float64,
)


def _g_list(g_cut: float) -> np.ndarray:
    """闭球 ``|G| ≤ g_cut`` 的简单立方倒格矢列表（含 G=0，Bohr⁻¹，无 2π）。"""
    limit = int(np.ceil(g_cut * A_BOHR / (2.0 * np.pi))) + 1
    values = np.arange(-limit, limit + 1, dtype=np.float64)
    triple = np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(-1, 3)
    vectors = triple * (2.0 * np.pi / A_BOHR)
    return vectors[np.linalg.norm(vectors, axis=1) <= g_cut]


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


def _nobox_erf_session(upf: dict) -> Session:
    """干净非盒会话保留统一 ``erf`` 驻留 ``vloc_lr_g`` 与同源 ``v_sr`` 小表供对拍。

    ``v_sr = V_loc + Z erf(β_er r)/r``（``β_er=0.5, rmax_sr=20``）与审计 §5 的 AO 点值
    收敛口径一致：``g_cut=4`` vs ``18`` 自收敛漂移 < 1e-6 Ha（``V_SR`` 实空间近邻和 +
    ``V_LR`` 小 G 级数，破解裸 ``V_loc(r)`` 的 ``−Z/r`` 实空间发散）。
    """
    session = Session()
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session.setup(CELL.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_forces(
        POSITIONS.shape[0], [angular], [nmesh], np.array([0], dtype=np.uint8), species, 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), CHARGES.copy())
    session.allocate_potential()
    session.push_vloc_g(vloc_g_c(session, [upf], POSITIONS, species))
    init_vloc_lr_g(session, "erf", species_bag=[upf])
    return session


def test_g_list_pure_function_matches_resident_and_converges(si_upf: dict) -> None:
    """纯函数对拍驻留表 + ``g_cut=4`` vs ``18`` 点势收敛 < 1e-6 Ha + 显式数据面。"""
    session = _nobox_erf_session(si_upf)
    try:
        tables = session.vloc_sr_radial_tables()
        upf_meta = [si_upf]
        species_of_atom = np.zeros(POSITIONS.shape[0], dtype=np.int64)
        volume = float(session.volume)
        # 1) 在驻留密度 G 网格子集上与 init_vloc_lr_g 逐值对拍（同一 G 列表、同一 v_sr 表）
        rows = np.asarray(density_g_rows(session), dtype=np.int64)
        grid_g = np.asarray(_g_cart_grid(session), dtype=np.float64)[rows]
        norm = np.linalg.norm(grid_g, axis=1)
        subset = norm <= 4.0
        pure_sub = calc_vloc_lr_on_g_list(
            grid_g[subset], POSITIONS, species_of_atom, upf_meta, tables, volume
        )
        resident_sub = np.asarray(session.vloc_lr_g(), dtype=np.complex128)[subset]
        worst_sub = float(np.max(np.abs(pure_sub - resident_sub)))
        print(f"GLIST_VS_RESIDENT_WORST {worst_sub:.6e}")
        assert worst_sub < 1e-10
        # 2) FCC a=10.2 双原子多点：V_SR + V_LR^{G-list} 的 G 截断自收敛
        vsr = eval_vloc_sr_on_points(
            POINTS, POSITIONS, species_of_atom, CELL,
            tables["values"], tables["nodes"], tables["cutoff_radii"],
        )

        def total_at(g_cut: float) -> np.ndarray:
            g_list = _g_list(g_cut)
            v_lr = calc_vloc_lr_on_g_list(
                g_list, POSITIONS, species_of_atom, upf_meta, tables, volume
            )
            return vsr + np.asarray(
                eval_g_field_on_points(g_list, v_lr, POINTS, prefactor=1.0), dtype=np.float64
            )

        t4 = total_at(4.0)
        t18 = total_at(18.0)
        drift = float(np.max(np.abs(t4 - t18)))
        print(f"GLIST_G4_VS_G18_MAX {drift:.6e}")
        assert drift < 1e-6
        # 3) 与 calc_vloc 在大 G 列表直接级数结果对拍（同 G 集截断精度内）
        #    V_LR(G) + v̂_sr(|G|)/Ω·S(G) == V_loc(G)（逐 G 恒等式，与 g_cut 无关）
        from adm.scf.potential import calc_structure_factor, calc_vloc  # noqa: PLC0415

        g_list = _g_list(8.0)
        v_lr = calc_vloc_lr_on_g_list(
            g_list, POSITIONS, species_of_atom, upf_meta, tables, volume
        )
        structure = calc_structure_factor(g_list, POSITIONS)
        v_loc = calc_vloc(
            g_list, structure, si_upf["mesh"]["r"], si_upf["mesh"]["rab"],
            si_upf["local"], volume, float(si_upf["header"]["z_valence"]),
        )
        from adm import _core  # noqa: PLC0415

        spline = _core.spline.CubicSpline1D(tables["nodes"][0], tables["values"][0], "not_a_knot")
        q_unique = np.unique(np.linalg.norm(g_list, axis=1))
        vhat = _core.pw.calc_short_radial_fourier(
            spline, tables["nodes"][0], float(tables["cutoff_radii"][0]), q_unique
        )
        q_index = np.searchsorted(q_unique, np.linalg.norm(g_list, axis=1))
        identity = float(np.max(np.abs(v_lr + structure * (vhat[q_index] / volume) - v_loc)))
        print(f"GLIST_DECOMPOSITION_IDENTITY {identity:.6e}")
        assert identity < 1e-10
        # 4) 显式数据面：改 v_sr_tables 乘常数立即改变输出
        changed_tables = dict(tables)
        changed_tables["values"] = [item * 1.1 for item in tables["values"]]
        v_lr_changed = calc_vloc_lr_on_g_list(
            g_list, POSITIONS, species_of_atom, upf_meta, changed_tables, volume
        )
        assert np.max(np.abs(v_lr_changed - v_lr)) > 1e-4
        # 5) 非法输入可恢复
        with pytest.raises(ValueError, match="volume"):
            calc_vloc_lr_on_g_list(
                g_list, POSITIONS, species_of_atom, upf_meta, tables, -1.0
            )
    finally:
        session.close()
