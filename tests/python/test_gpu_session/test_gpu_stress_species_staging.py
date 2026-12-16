"""wave-7/18c：多物种应力 **staging 槽位**的 GPU 轨自测（纯备料，不跑 SCF）。

与 ``test_gpu_stress_species.py`` 的分工：那边是**数值**（七项/总装 vs numpy 参考 + 两个陷阱钉）；
这里只测**槽位形状与锚点**——逐物种 ``kappa`` 序 == ``species_index`` 取值域、``kb_p`` 的物种列块
按 ``rank_κ`` 前缀和切、写点形状/越界守卫、``residency_bytes`` 的 device 记账与 ``clean()`` 归零。

不跑 SCF 的理由：槽位形状由 ``allocate_forces`` 的 ``natom_κ``/``nmesh_κ``/列宽决定，与自洽密度无关；
用 3 原子 2 物种（H 2 原子 + Si 1 原子）构型即可钉住"一个物种多原子 + 逐物种列宽不同"。
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import Session, gpu_only
from si_fixtures import PP_PATH, read_upf
from test_scf.conftest import H_PP_PATH

from adm.scf import calc_kb_factorization, calc_structure_factor
from adm.scf.stress_analytic import ewald_reference
from adm.session import init_gplusk_ekin_kb, init_pwproj_tables
from adm.session._reference import _angular_by_species, _flat_angular
from adm.session._staging import _species_mapping
from adm.session._stress import allocate_stress, init_stress_staging, stress_g_cart_rows
from adm.session._stress_species import _species_columns

pytestmark = gpu_only

SHAPE_CELL = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.3, 0.7, 10.0]])
SHAPE_CUTOFF = 20.0


def _shape_case():
    """3 原子 2 物种（H 2 原子 + Si 1 原子）：逐物种宽度不同且一个物种多原子。"""
    fractional = np.array([[0.05, 0.07, 0.09], [0.55, 0.42, 0.31], [0.28, 0.66, 0.75]])
    bags = [read_upf(str(H_PP_PATH)), read_upf(str(PP_PATH))]
    return fractional @ SHAPE_CELL, bags, np.array([0, 0, 1], dtype=np.int32)


def _shape_session(positions, bags, index, k_cart=None):
    """setup + 五组备料（含 forces 的逐物种槽位）但**不**跑 SCF 的 session（纯 staging 形状测）。"""
    session = Session(backend="gpu")
    vectors = np.zeros((1, 3)) if k_cart is None else np.asarray(k_cart, dtype=np.float64)
    session.setup(SHAPE_CELL.ravel(), SHAPE_CUTOFF, vectors)
    angular = _angular_by_species(bags)
    session.allocate_eigensolve(8, 4)
    session.allocate_kb(_flat_angular(_species_mapping(bags, index)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        angular,
        [bag["mesh"]["r"].size for bag in bags],
        np.array([bag["nlcc"] is not None for bag in bags], dtype=np.uint8),
        index,
        4.0 * SHAPE_CUTOFF,
    )
    # 25e-2b：GPU 获 pwproj F 组面；应力/力消费 F 组径向小表（D 径向装填退役）。
    init_pwproj_tables(session, bags)
    return session


def _shape_charges(bags, index) -> np.ndarray:
    return np.array([float(bags[int(kappa)]["header"]["z_valence"]) for kappa in index])


def _shape_ewald(positions, bags, index) -> dict:
    volume = float(abs(np.linalg.det(SHAPE_CELL)))
    return ewald_reference(
        SHAPE_CELL, positions, _shape_charges(bags, index), SHAPE_CUTOFF, volume
    )


def test_kb_column_blocks_are_species_major() -> None:
    """GPU 生产驻留算 P：kb_p 逐物种列块对 host 参考 ≤1e-12；逐物种耦合块逐位一致（25e-3b
    全矩阵适配器/观测已删）；F 组小表计数 + mapping 计数。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        init_gplusk_ekin_kb(session, bags, index, positions, np.zeros((1, 3)))
        q_cart = np.asarray(session.g_shifted(0), dtype=np.float64)
        factors = [
            calc_kb_factorization(
                bag["nonlocal"]["beta"],
                bag["nonlocal"]["dij"],
                positions[index == kappa],
                q_cart,
                np.asarray(bag["mesh"]["r"]),
                np.asarray(bag["mesh"]["rab"]),
            )
            for kappa, bag in enumerate(bags)
        ]
        resident = np.asarray(session.kb_p(0), dtype=np.complex128)
        columns = _species_columns(impl, len(bags))
        for kappa, (projectors, _coupling) in enumerate(factors):
            delta = float(np.max(np.abs(resident[:, columns[kappa]] - projectors)))
            assert delta <= 1e-12, f"物种 {kappa} device P vs host 参考 max|Δ| = {delta:.3e}"
        # 25e-3b：全矩阵观测/适配器已删 ⇒ 逐物种块（公开 kb_c_block）对 oracle 块逐位。
        face = impl._kb_resident_face()
        for kappa, (_, coupling) in enumerate(factors):
            np.testing.assert_array_equal(
                np.asarray(session.kb_c_block(kappa)), coupling
            )
        # 块 push 面 roundtrip：清零 → 回推逐物种块 → 逐位恢复。
        for kappa, (_, coupling) in enumerate(factors):
            face.push_kb_c_block(kappa, np.zeros(coupling.size))
        for kappa in range(len(bags)):
            assert not np.any(np.asarray(session.kb_c_block(kappa)))
        for kappa, (_, coupling) in enumerate(factors):
            face.push_kb_c_block(kappa, np.asarray(coupling).reshape(-1))
        for kappa, (_, coupling) in enumerate(factors):
            np.testing.assert_array_equal(np.asarray(session.kb_c_block(kappa)), coupling)
        ewald = _shape_ewald(positions, bags, index)
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session, bags, positions, _shape_charges(bags, index), ewald, species_index=index
        )
        for kappa, bag in enumerate(bags):
            assert not hasattr(session, "stress_kb_coupling")
            assert not hasattr(impl, "stress_kb_coupling")
            assert int(impl.stress_species_projector_count(kappa)) == len(
                bag["nonlocal"]["beta"]
            )
            assert int(impl.stress_species_radial_size(kappa)) == bag["mesh"]["r"].size
    finally:
        session.clean()


def test_staging_write_shape_and_slot_guards() -> None:
    """写点形状守卫与逐物种槽越界守卫（错槽写入会静默错位，故显式拒）。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        with pytest.raises(RuntimeError, match="allocate_stress"):
            impl.stress_local(0.0, 0)
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        with pytest.raises(ValueError, match="形状"):
            impl.push_stress_local_radial(np.zeros(3), 0)
        with pytest.raises(ValueError, match="形状"):
            impl.push_stress_structure_factor(np.zeros(3), 0)
        with pytest.raises(IndexError, match="物种槽"):
            impl.push_stress_positions(2, np.zeros((1, 3)))
        with pytest.raises(IndexError, match="物种槽"):
            impl.push_stress_valence_charge(2, 4.0)
        with pytest.raises(IndexError, match="物种槽"):
            impl.stress_local_radial(2)
    finally:
        session.clean()


def test_residency_bytes_returns_to_zero_after_clean() -> None:
    """``clean()`` 后驻留归零（staging 是 device 驻留，不是泄漏的 host/device 数组）。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    impl = session._impl
    try:
        before = int(impl.residency_bytes())
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        assert int(impl.residency_bytes()) > before
    finally:
        session.clean()
    assert int(impl.residency_bytes()) == 0


def test_structure_factor_slots_follow_species_subsets() -> None:
    """逐物种 ``S_κ`` 槽：只含本物种原子（``S_κ(0) = natom_κ``），禁混入他物种原子。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        ewald = _shape_ewald(positions, bags, index)
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session, bags, positions, _shape_charges(bags, index), ewald, species_index=index
        )
        g_cart = stress_g_cart_rows(session)
        for kappa in range(len(bags)):
            subset = positions[index == kappa]
            assert np.array_equal(
                np.asarray(impl.stress_structure_factor(kappa)),
                calc_structure_factor(g_cart, subset),
            ), kappa
            assert np.asarray(impl.stress_structure_factor(kappa))[0].real == float(
                subset.shape[0]
            )
            assert np.array_equal(
                np.asarray(impl.stress_positions(kappa)).reshape(-1, 3), subset
            )
    finally:
        session.clean()


def test_staging_device_branch_avoids_host_g_cart_and_vxc() -> None:
    """25e-2d scope 6：GPU staging 的 ``g_cart`` 由 device 槽就地填、``vxc_g`` 走 device cuFFT。

    threads/MPI 分支的 host ``_vxc_in_g`` 与 host ``push_stress_g_cart`` 在 GPU 轨零调用
    （``g_squared`` 仍由共享驱动 host 算后 push —— 不在本卡 scope 6 列举面内）。
    """
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        ewald = _shape_ewald(positions, bags, index)
        allocate_stress(session, float(ewald["alpha"]))
        core = np.zeros(int(impl._layout.npt), dtype=np.float64)
        with (
            patch("adm.session._stress_species._vxc_in_g") as host_vxc,
            patch.object(impl, "push_stress_g_cart", wraps=impl.push_stress_g_cart) as g_cart,
            patch.object(impl, "push_stress_vxc_g", wraps=impl.push_stress_vxc_g) as vxc,
            patch.object(
                impl, "push_stress_g_squared", wraps=impl.push_stress_g_squared
            ) as g_squared,
        ):
            init_stress_staging(
                session,
                bags,
                positions,
                _shape_charges(bags, index),
                ewald,
                use_nlcc=True,
                rho_core_grid=core,
                species_index=index,
            )
        assert host_vxc.call_count == 0, "GPU 轨不得走 host _vxc_in_g"
        assert g_cart.call_count == 0, "GPU 轨 g_cart 由 device 槽 fill_g_cart 就地填"
        assert vxc.call_count == 0, "GPU 轨 vxc_g 由 device cuFFT 填（fill_vxc_g）"
        assert g_squared.call_count == 1
        triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
        old_g_cart = triples @ np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
        assert np.array_equal(np.asarray(impl.stress_g_cart()), old_g_cart)
    finally:
        session.clean()


def test_mcp_pwproj_gpu_multispecies_returns_kb_p_without_reading_coefficients() -> None:
    """真 GPU 多物种（H₂Si，非零 k）：MCP pwproj 回真实 kb_p 句柄/形状/KB 列块，不读系数。

    钉住：实际写入一次、GPU 核仍按物种调用、响应组装零 ``kb_p``/``pwproj_p`` 系数读取、
    句柄可消费且新 P 与既有逐物种对照一致、全视图真实拒绝且不发布假句柄、坏 k 报错不写。
    """
    from adm.mcp import default_registry  # noqa: PLC0415
    from adm.mcp._data import read_field, resident_handles  # noqa: PLC0415
    from adm.mcp._tools_kernel import pwproj as pwproj_tool  # noqa: PLC0415
    from adm.scf.pwproj_gpu import calc_pwproj as calc_pwproj_gpu  # noqa: PLC0415
    from adm.session._gpu.accessors import ViewAccessors  # noqa: PLC0415
    from adm.session._gpu.pwproj import GpuPwprojOps, _write_kb_projection  # noqa: PLC0415

    positions, bags, index = _shape_case()
    k_cart = np.array([[0.11, -0.07, 0.05]], dtype=np.float64)
    session = _shape_session(positions, bags, index, k_cart=k_cart)
    table = default_registry()
    session_id = table.adopt(session)
    try:
        # 只填投影所需 g_shifted/positions（不调 init_gplusk_ekin_kb，避免先写 kb_p）。
        reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
        triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.float64).reshape(-1, 3)
        gk = triples @ reciprocal + k_cart[0]
        session.push_g_shifted(0, gk)
        session.push_positions(positions)
        # 映射已建但多物种不覆盖全 P 列块：发现侧不宣传 pwproj_p，仍宣传 kb_p。
        handles = resident_handles(session, session_id)
        assert "pwproj_p" not in handles and "kb_p" in handles
        before = np.asarray(session.kb_p(0), dtype=np.complex128)
        assert not np.any(before), "kb_p 初始应为零（证明 pwproj tool 实际写入）"
        with (
            patch("adm.scf.pwproj_gpu.calc_pwproj", wraps=calc_pwproj_gpu) as kernel,
            patch(
                "adm.session._gpu.pwproj._write_kb_projection",
                wraps=_write_kb_projection,
            ) as writer,
            patch.object(GpuPwprojOps, "pwproj_p", wraps=GpuPwprojOps.pwproj_p) as read_pwproj_p,
            patch.object(ViewAccessors, "kb_p", wraps=ViewAccessors.kb_p) as read_kb_p,
        ):
            record = pwproj_tool(session_id, ik=0)
        assert "error" not in record, record
        assert writer.call_count == 1, "MCP 原语须只触发一次驻留投影写入"
        assert kernel.call_count == len(bags), "多物种块计算每物种一次真实 GPU 核调用"
        assert read_kb_p.call_count == 0, "响应组装不得读回 kb_p 系数"
        assert read_pwproj_p.call_count == 0, "响应组装不得读回 pwproj_p 系数"
        rows = int(session.map_wave(0).ngmax)
        rank = int(session.kb_rank)
        offsets = [int(value) for value in session.kb_c_block_offsets()]
        assert len(offsets) == len(bags) + 1 and offsets[0] == 0 and offsets[-1] == rank
        assert [offsets[k + 1] - offsets[k] for k in range(len(offsets) - 1)] == [
            int(session._impl.stress_species_kb_rank(kappa)) for kappa in range(len(bags))
        ]
        assert record["handles"] == {"kb_p": f"buf://session/{session_id}/kb_p"}
        assert record["data"] is None
        assert record["format"]["shape"] == [rows, rank]
        assert record["format"]["dtype"] == "complex128"
        assert record["context"]["kpoint"] == 0
        assert record["provenance"]["inputs"] == []
        diagnostics = record["diagnostics"]
        assert diagnostics["ik"] == 0 and diagnostics["ncol"] == rank
        assert diagnostics["shape"] == [rows, rank]
        assert diagnostics["kb_block_offsets"] == offsets
        assert diagnostics["kb_columns_by_species"] == [
            offsets[k + 1] - offsets[k] for k in range(len(offsets) - 1)
        ]
        assert diagnostics["column_order"] == (
            "KB 列序（物种升序→l升序去重→m=-l..+l升序→同物种atom全局升序→irdl/ζ升序）"
        )
        # 全视图真实拒绝 + 句柄不发布假 pwproj_p。
        with pytest.raises(NotImplementedError, match="GPU"):
            session.pwproj_p(0)
        assert "pwproj_p" not in resident_handles(session, session_id)
        # 句柄可消费，且新写入 P 与既有逐物种对照一致。
        resolved, spec = default_registry().resolve_handle(record["handles"]["kb_p"])
        resident = np.asarray(read_field(resolved, spec, 0), dtype=np.complex128)
        assert resident.shape == (rows, rank) and np.any(resident)
        factors = [
            calc_kb_factorization(
                bag["nonlocal"]["beta"],
                bag["nonlocal"]["dij"],
                positions[index == kappa],
                gk,
                np.asarray(bag["mesh"]["r"]),
                np.asarray(bag["mesh"]["rab"]),
            )
            for kappa, bag in enumerate(bags)
        ]
        columns = _species_columns(session._impl, len(bags))
        for kappa, (projectors, _coupling) in enumerate(factors):
            delta = float(np.max(np.abs(resident[:, columns[kappa]] - projectors)))
            assert delta <= 1e-12, f"物种 {kappa} 新返回 P vs 既有对照 max|Δ| = {delta:.3e}"
        # 坏 GPU k 在 MCP 边界报错且不写入。
        snapshot = resident.copy()
        with (
            patch("adm.scf.pwproj_gpu.calc_pwproj", wraps=calc_pwproj_gpu) as bad_kernel,
            patch(
                "adm.session._gpu.pwproj._write_kb_projection",
                wraps=_write_kb_projection,
            ) as bad_writer,
        ):
            bad = pwproj_tool(session_id, ik=99)
        assert "error" in bad and "ValueError" in bad["error"]["message"], bad
        assert bad_writer.call_count == 0 and bad_kernel.call_count == 0
        resolved, spec = default_registry().resolve_handle(record["handles"]["kb_p"])
        after = np.asarray(read_field(resolved, spec, 0), dtype=np.complex128)
        assert np.array_equal(after, snapshot), "坏 k 不得覆盖驻留 kb_p"
    finally:
        table.close(session_id)
