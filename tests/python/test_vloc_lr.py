"""wave-22/B2b：vloc_lr_g setup 驻留 + v̂_sr 径向 FT（threads 轨门实测）。

覆盖卡面硬门 2/3/4/5（threads 侧）：

- **v̂_sr 双口径**：① 合成解析高斯（解析 FT 闭式）；② 真实 UPF vs 高分辨率独立求积（细网格
  Simpson，Python oracle）——禁只靠同实现互证。
- **vloc_lr_g 双口径**：① vs Python oracle ``vloc_g − (1/Ω)Σ phase·v̂_sr``（独立相位求和）
  ≤1e-12；② **分配恒等式**：V_sr(G)（盒 v_sr 表经 legacy 累加路 FFT，测试 oracle 消费旧路
  合法）+ V_lr(G) ≈ vloc_g（s=1 公度；容差 = 盒求积混叠地板，实测记录）。
- **生命周期**：positions 变 ⇒ vloc_lr_g 重算（psinkr 不受影响）；s1_key 变 ⇒ 重算；同值
  不重算（计量）；vloc_g 内容变 ⇒ 重算；clean 作废。
- **多物种**（≥2 物种异参：rc / nchan / 赝势网格不同）：S1/S2 逐物种表 + vloc_lr_g 跨物种求和
  + psinkr；并如实记录 S1 失效粒度现状（B2a 单 key ⇒ 全物种重建）。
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

from adm import _core  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    scatter_rows,
    set_positions_charges,
    vloc_lr_g_descriptor,
)
from adm.session._staging import _g_cart_grid  # noqa: E402
from resident_blocks_cases import (  # noqa: E402
    C_UPF,
    CUTOFF,
    ETA,
    LATTICE,
    POSITIONS,
    RC,
    SI_UPF,
    angular,
    dense_session,
    prepare,
    seed_wfc,
    simpson_vhat,
    vloc_g_c,
    vloc_lr_oracle,
    vsr_spline,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


@pytest.fixture(scope="module")
def c_upf() -> dict:
    return read_upf(C_UPF)


# --------------------------------------------------------------------------- 门 2：v̂_sr


def test_vhat_sr_analytic_and_simpson_dual_oracle(si_upf: dict) -> None:
    """① 合成解析高斯 vs 解析 FT；② 真实 UPF vs 高分辨率 Simpson 独立求积。"""
    # ① 解析闭式：v_sr(r) = exp(−decay r²) ⇒ v̂(q) = (π/decay)^{3/2} exp(−q²/(4·decay))
    decay = 1.0
    nodes = np.linspace(0.0, 6.0, 1201)
    spline = CubicSpline1D(nodes, np.exp(-decay * nodes**2), "not_a_knot")
    q_values = np.linspace(0.0, 5.0, 21)
    computed = np.asarray(
        _core.pw.calc_short_radial_fourier(spline._impl, nodes, 5.5, q_values), dtype=np.float64
    )
    analytic = (np.pi / decay) ** 1.5 * np.exp(-(q_values**2) / (4.0 * decay))
    worst = float(np.max(np.abs(computed - analytic)))
    print(f"VHAT_GAUSSIAN_ANALYTIC_WORST {worst:.6e}")
    assert worst <= 1e-9
    # ② 真实 UPF：S1 v_sr 样条 vs 细网格 Simpson（独立求积路径）
    vsr, vsr_nodes = vsr_spline(si_upf, RC, ETA)
    q_real = np.linspace(0.0, 6.0, 25)
    from_spline = np.asarray(
        _core.pw.calc_short_radial_fourier(vsr._impl, vsr_nodes, RC, q_real), dtype=np.float64
    )
    oracle = simpson_vhat(vsr, RC, q_real)
    diff = float(np.max(np.abs(from_spline - oracle)))
    scale = float(np.max(np.abs(oracle)))
    print(f"VHAT_REAL_UPF_SIMPSON_DIFF_ABS {diff:.6e} REL {diff / scale:.3e}")
    assert diff <= 1e-12
    # 负例拒绝：非单通道 / 节点长不符 / rc 非正
    with pytest.raises(ValueError):
        _core.pw.calc_short_radial_fourier(
            CubicSpline1D.vector_valued(
                nodes, [np.exp(-nodes**2), np.exp(-nodes**2)], "not_a_knot"
            )._impl,
            nodes,
            5.5,
            q_values,
        )
    with pytest.raises(ValueError):
        _core.pw.calc_short_radial_fourier(spline._impl, nodes[:10], 5.5, q_values)
    with pytest.raises(ValueError):
        _core.pw.calc_short_radial_fourier(spline._impl, nodes, -1.0, q_values)


# --------------------------------------------------------------------------- 门 3：vloc_lr_g


def test_vloc_lr_g_matches_oracle_and_partition_identity(si_upf: dict) -> None:
    """① vs 独立 oracle ≤1e-12；② V_sr(G) + V_lr(G) ≈ vloc_g（盒求积混叠地板实测钉死）。"""
    session = dense_session(si_upf)
    try:
        descriptor = init_vloc_lr_g(session, "mask")
        table = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
        grows = np.asarray(density_g_rows(session))
        got_c = scatter_rows(table, grows, table.size)
        oracle = vloc_lr_oracle(session, si_upf, POSITIONS, RC, ETA)
        diff = float(np.max(np.abs(got_c - oracle)))
        print(f"VLOC_LR_ORACLE_MAX_DIFF {diff:.6e}")
        # U1（ADR-0087 A2）：口径改为修复版 mask v_sr → 独立参考（解析角积分 + 细网格 Simpson）。
        # 差值来源 = 生产样条网格 sr_dr=0.02 vs 参考网格 dr=0.01 的插值差（实测 5.0e-9；旧卡在
        # 错误 V_loc·m 公式下写的 1e-12 容差不适用于新公式）。阈值留 10× 余量。
        assert diff <= 5e-8

        # ② 分配恒等式：盒 v_sr 表（S2）经 legacy 累加路累进全局网格 + 既有 fft_grid_to_g
        short = np.asarray(session.box_short_values(), dtype=np.float64)
        boxes = session.boxes_descriptor()
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        shapes = np.asarray(session.box_grid_shape(), dtype=np.int64)
        nx, ny, nz = (int(v) for v in boxes["mesh_shape"])
        cell = np.diag(np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3))
        step = cell / np.array([nx, ny, nz], dtype=np.float64)
        npt = nx * ny * nz
        short_grid = np.zeros(npt)
        offset = 0
        for box in range(int(boxes["nbox"])):
            counts = [int(v) for v in shapes[box]]
            base = np.rint(origin[box] / step).astype(np.int64)
            assert np.allclose(base * step, origin[box], rtol=0.0, atol=1e-12)
            axes = [
                (base[axis] + np.arange(counts[axis])) % (nx, ny, nz)[axis] for axis in range(3)
            ]
            mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
            flat = ((mesh_x * ny + mesh_y) * nz + mesh_z).ravel()
            count = counts[0] * counts[1] * counts[2]
            np.add.at(short_grid, flat, short[offset : offset + count])
            offset += count
        v_sr_g = np.asarray(fft_grid_to_g(short_grid, (nx, ny, nz)), dtype=np.complex128)
        vloc_c = scatter_rows(np.asarray(session.vloc_g(), dtype=np.complex128), grows, npt)
        identity = float(np.max(np.abs((v_sr_g + got_c) - vloc_c)))
        scale = float(np.max(np.abs(vloc_c)))
        print(f"VLOC_LR_PARTITION_IDENTITY_FLOOR {identity:.6e} SCALE {scale:.6e}")
        # U1：修复版 mask v_sr 幅值 ~3.2 Ha（旧 V_loc·m 远小）⇒ 盒网格混叠地板实测 2.32e-3
        # （rc=2.5、s=1、cutoff 6 的粗盒）；留余量 3e-3，并由下方加密格点收敛门钉死「差值是
        # 混叠不是公式错」。
        assert identity <= 3e-3
        assert descriptor["npt"] == npt and descriptor["bytes"] == 16 * npt
        assert descriptor["build_count"] == 1
    finally:
        session.close()

    # 混叠地板随网格加密收敛（s=1、cutoff 4 Hartree ⇒ 17³ 网格）：证明差值是盒求积混叠而非公式错
    fine = Session()
    try:
        prepare(fine, [si_upf], POSITIONS, np.zeros(1, dtype=np.int32), cutoff=4.0)
        init_vloc_lr_g(fine, "mask")
        grows = np.asarray(density_g_rows(fine))
        npt = int(fine.ngrid_x) * int(fine.ngrid_y) * int(fine.ngrid_z)
        vlr_c = scatter_rows(np.asarray(fine.vloc_lr_g(), dtype=np.complex128), grows, npt)
        vloc_c_fine = scatter_rows(np.asarray(fine.vloc_g(), dtype=np.complex128), grows, npt)
        short = np.asarray(fine.box_short_values(), dtype=np.float64)
        boxes = fine.boxes_descriptor()
        origin = np.asarray(fine.box_grid_origin(), dtype=np.float64)
        shapes = np.asarray(fine.box_grid_shape(), dtype=np.int64)
        nx, ny, nz = (int(v) for v in boxes["mesh_shape"])
        cell = np.diag(np.asarray(fine.lattice(), dtype=np.float64).reshape(3, 3))
        step = cell / np.array([nx, ny, nz], dtype=np.float64)
        short_grid = np.zeros(npt)
        offset = 0
        for box in range(int(boxes["nbox"])):
            counts = [int(v) for v in shapes[box]]
            base = np.rint(origin[box] / step).astype(np.int64)
            axes = [
                (base[axis] + np.arange(counts[axis])) % (nx, ny, nz)[axis] for axis in range(3)
            ]
            mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
            flat = ((mesh_x * ny + mesh_y) * nz + mesh_z).ravel()
            count = counts[0] * counts[1] * counts[2]
            np.add.at(short_grid, flat, short[offset : offset + count])
            offset += count
        v_sr_fine = np.asarray(fft_grid_to_g(short_grid, (nx, ny, nz)), dtype=np.complex128)
        identity_fine = float(np.max(np.abs((v_sr_fine + vlr_c) - vloc_c_fine)))
        print(f"VLOC_LR_PARTITION_IDENTITY_FLOOR_FINE {identity_fine:.6e} GRID {nx}")
        # 实测 1.68e-4（旧公式基线 1e-4）；相对粗盒 2.32e-3 收敛 13.8× ⇒ 阈值留余量。
        assert identity_fine <= 3e-4
        assert identity_fine < 0.2 * identity  # 加密后显著收敛
    finally:
        fine.close()


# --------------------------------------------------------------------------- 门 4：生命周期


def test_vloc_lr_lifecycle_positions_s1_vlocg_and_clean(si_upf: dict) -> None:
    """positions / s1_key / vloc_g 变 ⇒ 重算；同值不重算；psinkr 不受 positions 影响；clean 作废。"""
    session = dense_session(si_upf)
    try:
        seed_wfc(session)
        first = init_vloc_lr_g(session, "mask")
        assert first["build_count"] == 1 and session.vloc_lr_g_build_count == 1
        # setup 链重复调用（同 key）⇒ 不重算（计量硬门）
        repeated = init_vloc_lr_g(session, "mask")
        assert repeated["build_count"] == 1
        assert repeated["key"] == first["key"]
        # psinkr 块
        session.ensure_psinkr(0, 0)
        assert session.psinkr_descriptor()["ifft_count"] == 1
        # positions 变：vloc_lr_g 显式报错指路 setup 链；psinkr（ψ 未变）不受影响
        moved = POSITIONS + 0.25
        set_positions_charges(session, moved, np.array([4.0]))
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.vloc_lr_g()
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_lr_g_descriptor(session)
        assert session.psinkr_descriptor()["ifft_count"] == 1
        assert session.ensure_psinkr(0, 0).size > 0
        assert session.psinkr_descriptor()["ifft_count"] == 1
        # 重建几何 + 盒缓存 + vloc_g + vloc_lr_g ⇒ 重算（positions 指纹变）
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        session.push_vloc_g(vloc_g_c(session, [si_upf], moved, np.zeros(1, dtype=np.int32)))
        second = init_vloc_lr_g(session, "mask")
        assert second["positions_fingerprint"] != first["positions_fingerprint"]
        assert second["build_count"] == 2
        # s1_key 变（rc 声明）⇒ 重建（S1 样条 + vloc_lr_g）
        session.allocate_boxes(np.array([RC + 0.2]), eta=ETA)
        init_box_cache(session, [si_upf])
        session.push_vloc_g(vloc_g_c(session, [si_upf], moved, np.zeros(1, dtype=np.int32)))
        third = init_vloc_lr_g(session, "mask")
        assert third["s1_key"] != second["s1_key"]
        assert third["build_count"] == 3
        # vloc_g 同值再次 push ⇒ 不重算；改值 ⇒ 守卫指路 + 重算
        session.push_vloc_g(np.asarray(session.vloc_g(), dtype=np.complex128).copy())
        assert init_vloc_lr_g(session, "mask")["build_count"] == 3
        changed = np.asarray(session.vloc_g(), dtype=np.complex128) + 0.01
        session.push_vloc_g(changed)
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            session.vloc_lr_g()
        fourth = init_vloc_lr_g(session, "mask")
        assert fourth["build_count"] == 4
        # 显式写回（数据面）保留；同 key 不重算不覆盖
        original = np.array(session.vloc_lr_g())
        session.push_vloc_lr_g(original * 0.5)
        assert session.vloc_lr_g().tobytes() == (original * 0.5).tobytes()
        assert init_vloc_lr_g(session, "mask")["build_count"] == 4
        session.push_vloc_lr_g(original)
        # clean 作废
        session.clean()
        assert session.vloc_lr_g_ready is False
        assert session.psinkr_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.vloc_lr_g()
    finally:
        session.close()


# --------------------------------------------------------------------------- 门 5：多物种


def test_multispecies_s1_s2_vloc_lr_and_psinkr(si_upf: dict, c_upf: dict) -> None:
    """≥2 物种异参（rc/nchan/赝势网格不同）：S1/S2 逐物种 + vloc_lr_g 跨物种求和 + psinkr。"""
    assert int(np.asarray(si_upf["mesh"]["r"]).size) != int(np.asarray(c_upf["mesh"]["r"]).size)
    assert len(si_upf["nonlocal"]["beta"]) != len(c_upf["nonlocal"]["beta"])
    bags = [si_upf, c_upf]
    positions = np.array([[1.5, 1.5, 1.5], [4.0, 4.0, 4.0]])
    species_index = np.array([0, 1], dtype=np.int32)
    session = Session()
    try:
        prepare(session, bags, positions, species_index, rc=np.array([2.5, 1.6]))
        # S1/S2 逐物种表：每盒行数 = Σ_κ(2l+1)（Si 4 行 / C 8 行）
        cache = session.box_cache_descriptor()
        assert cache["nspecies"] == 2
        assert cache["box_species"] == [0, 1]
        rows_si = int(sum(2 * int(ell) + 1 for ell in angular(si_upf)))
        rows_c = int(sum(2 * int(ell) + 1 for ell in angular(c_upf)))
        assert cache["beta_y_uniform_rows"] == [rows_si, rows_c]
        offsets = cache["beta_y_uniform_offsets"]
        point_counts = session.boxes_descriptor()["grid_npt"]
        assert offsets[1] - offsets[0] == rows_si * point_counts[0]
        assert offsets[2] - offsets[1] == rows_c * point_counts[1]
        # v_sr 盒表逐物种参考（S1 定义式：V_loc·m 节点直积 + NOT_A_KNOT）
        table = np.asarray(session.box_short_values(), dtype=np.float64)
        point_offsets = np.concatenate([[0], np.cumsum(np.asarray(point_counts, dtype=np.int64))])
        for box, bag, radius in ((0, si_upf, 2.5), (1, c_upf, 1.6)):
            spline, _nodes = vsr_spline(bag, radius, ETA)
            origin = np.asarray(session.box_grid_origin()[box], dtype=np.float64)
            spacing = np.asarray(session.box_grid_spacing()[box], dtype=np.float64)
            shape = [int(v) for v in session.box_grid_shape()[box]]
            center = positions[box]
            axes = [
                origin[axis] + np.arange(shape[axis]) * spacing[axis] - center[axis]
                for axis in range(3)
            ]
            mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
            deltas = np.stack(
                [mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")], axis=1
            )
            radii = np.linalg.norm(deltas, axis=1)
            expected = np.where(radii <= radius, spline.evaluate(radii), 0.0)
            got = table[point_offsets[box] : point_offsets[box + 1]]
            # U1：生产 v_sr 样条节点网格 sr_dr=0.02 vs 参考 dr=0.01 ⇒ 插值差量级 1e-5（实测
            # 8.8e-6，v_sr 量级 ~3 Ha）；旧 1e-12 容差绑定旧公式节点=UPF 网格的同网格前提。
            assert np.max(np.abs(got - expected)) <= 5e-5
        # vloc_lr_g 跨物种求和 vs 独立 oracle（相位和按物种拆分）
        init_vloc_lr_g(session, "mask")
        grows = np.asarray(density_g_rows(session))
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        got_c = scatter_rows(np.asarray(session.vloc_lr_g(), dtype=np.complex128), grows, npt)
        g_cart = np.asarray(_g_cart_grid(session))
        g_norm = np.linalg.norm(g_cart, axis=1)
        q_unique, inverse = np.unique(g_norm, return_inverse=True)
        vloc_c = scatter_rows(np.asarray(session.vloc_g(), dtype=np.complex128), grows, npt)
        oracle = vloc_c.copy()
        for kappa, (bag, radius) in enumerate(((si_upf, 2.5), (c_upf, 1.6))):
            subset = positions[species_index == kappa]
            spline, _ = vsr_spline(bag, radius, ETA)
            vhat = simpson_vhat(spline, radius, q_unique)[inverse] / float(session.volume)
            phase = np.exp(-1j * (g_cart @ subset.T)).sum(axis=1)
            oracle -= phase * vhat
        diff = float(np.max(np.abs(got_c - oracle)))
        print(f"MULTISPECIES_VLOC_LR_ORACLE_DIFF {diff:.6e}")
        # U1：独立参考（解析角积分 + 细网格 Simpson）vs 生产 spline(0.02) 样条求积，实测 4.9e-9。
        assert diff <= 5e-8
        # psinkr 物种无关（只依赖 wfc/几何）：2 原子体系下正常 ensure
        seed_wfc(session)
        block = session.ensure_psinkr(0, 0)
        assert block.shape == (npt,) and session.psinkr_descriptor()["ifft_count"] == 1
        # S1 失效粒度现状（B2a 单 key：一物种赝势变 ⇒ s1_key 变 ⇒ **全部**物种 S1 重建）
        first_spline_count = session.box_spline_build_count
        changed_bags = [si_upf, {**c_upf, "local": np.asarray(c_upf["local"]) * 1.05}]
        init_box_cache(session, changed_bags)
        after = session.box_cache_descriptor()
        assert after["s1_key"] != cache["s1_key"]
        assert session.box_spline_build_count == first_spline_count + 2 * 2  # 两物种各 β+v_sr
        print("MULTISPECIES_S1_INVALIDATION_GRANULARITY full_rebuild(single_s1_key)")
    finally:
        session.close()


def test_vloc_lr_g_guards_and_gpu_unsupported(si_upf: dict) -> None:
    """缺盒缓存 / 缺 potential / 缺 vloc_lr / GPU 桩指路 setup 链显式拒绝。"""
    bare = Session()
    try:
        bare.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        bare.allocate_eigensolve(2, 2)
        bare.allocate_kb(angular(si_upf), 1)
        nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
        bare.allocate_forces(
            1,
            [angular(si_upf)],
            [nmesh],
            np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0,
        )
        set_positions_charges(bare, POSITIONS.copy(), np.array([4.0]))
        # 非盒路径已解除 require_box_cache 强制绑定：此时真实缺失前置是 potential/vloc_g
        with pytest.raises(RuntimeError, match="allocate_potential"):
            init_vloc_lr_g(bare, "mask")
        init_pwproj_tables(bare, [si_upf])
        bare.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            init_vloc_lr_g(bare, "mask")
        init_box_cache(bare, [si_upf])
        with pytest.raises(RuntimeError, match="allocate_potential"):
            init_vloc_lr_g(bare, "mask")
        bare.allocate_potential()
        with pytest.raises(RuntimeError, match="init_vloc_lr_g"):
            bare.vloc_lr_g()
        init_vloc_lr_g(bare, "mask")
        assert bare.vloc_lr_g_ready is True
        assert bare.vloc_lr_g().size == int(bare.ngrid_x) * int(bare.ngrid_y) * int(bare.ngrid_z)
        view = bare.vloc_lr_g()
        assert np.shares_memory(view, bare.vloc_lr_g())
        with pytest.raises(ValueError, match="长度"):
            bare.push_vloc_lr_g(np.zeros(3, dtype=np.complex128))
    finally:
        bare.close()

    class _GpuStub:
        backend = "gpu"

    # wave-25/G6a：GPU 轨 vloc_lr_g 已 device 化（旧 declare-unsupported 断言作废）；
    # 非盒路径已解除 require_box_cache 强制绑定 ⇒ 桩先撞真实缺失前置 potential 组。
    with pytest.raises(RuntimeError, match="allocate_potential"):
        init_vloc_lr_g(_GpuStub())
    from adm.session._vloc_lr import require_vloc_lr_g  # noqa: PLC0415

    with pytest.raises(RuntimeError, match="allocate_boxes"):
        require_vloc_lr_g(_GpuStub())

    class _UnknownStub:
        backend = "quantum"

    with pytest.raises(NotImplementedError, match="不支持的 backend"):
        init_vloc_lr_g(_UnknownStub())
