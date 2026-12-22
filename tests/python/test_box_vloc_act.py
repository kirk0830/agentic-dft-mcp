"""wave-22/B5b：``vloc_sr`` / ``vloc_lr`` threads act 重建 + 势组 psinkr 按带共享（数值/计量门）。

覆盖卡面验收硬门 1–2（threads 侧；生命周期与多物种在 ``test_box_vloc_lifecycle.py``）：

1. **数值**：合成 ``vloc_sr`` box（新路独立 oracle）≤1e-8；真实 Si UPF s 扫描混叠地板
   （全算符组合 vs canonical 倒空间 + 分配恒等式 ``V_sr(G)+V_lr(G)≈vloc_g`` 新路 oracle）；
   ``vloc_lr`` vs 独立 oracle（直接相位和 + Simpson）且 act **零 FFT**；全算符组合
   （kinetic + kb box + vloc_sr box + vloc_lr）vs canonical 倒空间（合成 ≤1e-8 / 真实实测地板）。
2. **零重建 + 共享计量**：act 期 Python ``CubicSpline1D`` 构造 0 / 几何解码 0 / S1-S2 计数不变；
   按带组合下 kb box + vloc_sr 同带边际零 iFFT（整表达 ifft = nband 次，非 2×nband；旧整批
   口径对照 2×nband）；无 box 成员路径行为不变（registry 事实单维分派）。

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
from adm.scf.hamiltonian import hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.session import density_g_rows, init_box_cache, scatter_rows  # noqa: E402
from adm.session._expression_box import (  # noqa: E402
    kb_box_uniform,
    vloc_lr_reciprocal,
    vloc_sr_box,
)
from adm.session._expression_compose import _uses_box_members, compose_hpsi  # noqa: E402
from adm.session._box_coupling import _stencil_rows  # noqa: E402
from box_vloc_cases import (  # noqa: E402
    ETA,
    LENGTH,
    POSITIONS,
    PP_PATH,
    RC,
    act,
    canonical,
    keep_only,
    problem,
    random_psi,
    rel,
    synthetic_bag,
    vsr_oracle,
)
from resident_blocks_cases import vloc_lr_oracle  # noqa: E402

#: 合成光滑场门（s=1）。
SYNTHETIC_REL_TOL = 1e-8
#: 真实 Si UPF s 扫描混叠地板门（本机实测钉死：见卡自测记录）。
FULL_S1_REL_TOL = 1e-4
FULL_S2_REL_TOL = 2e-6
IDENTITY_S1_REL_TOL = 1e-5
IDENTITY_S2_REL_TOL = 2e-7


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


# --------------------------------------------------------------------------- 门 1：数值


def test_vloc_sr_synthetic_matches_new_path_oracle(si_upf: dict) -> None:
    """合成光滑袋：``vloc_sr`` box act vs 新路独立 oracle（numpy scatter-add + fft）≤1e-8。"""
    bag = synthetic_bag(si_upf)
    case = problem(bag, lr=False)
    psi = random_psi(int(case.rows.size))
    try:
        session = case.session
        got = vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        reference = vsr_oracle(
            session, [bag], np.array([RC]), POSITIONS, np.zeros(1, dtype=np.int32),
            psi, case.shape, case.rows,
        )
        relative = rel(got, reference)
        print(f"B5B_VLOC_SR_SYNTH_ORACLE_REL {relative:.3e}")
        assert np.max(np.abs(reference)) > 1e-6
        assert relative <= SYNTHETIC_REL_TOL
        # 单带 1D 入参 squeeze 回 (ng,) 且与批量第 0 行一致。
        single = vloc_sr_box(session, 0, psi[0], case.shape, case.npt, case.rows)
        assert single.shape == psi.shape[1:]
        assert np.max(np.abs(single - got[0])) <= 1e-14
    finally:
        case.session.clean()


def test_vloc_lr_act_matches_oracle_and_zero_fft(si_upf: dict, monkeypatch) -> None:
    """``vloc_lr`` threads act = 驻留 ``vloc_lr_g`` 的 C-order 全网格；vs 独立 oracle；**零 FFT**。"""
    case = problem(si_upf, lr=True)
    psi = random_psi(int(case.rows.size))
    try:
        session = case.session
        got = vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        assert got.shape == (case.npt,)
        grows = np.asarray(density_g_rows(session), dtype=np.int64)
        table = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
        assert got.tobytes() == scatter_rows(table, grows, case.npt).tobytes()
        oracle = vloc_lr_oracle(session, si_upf, POSITIONS, RC, ETA)
        diff = float(np.max(np.abs(got - oracle)))
        print(f"B5B_VLOC_LR_ORACLE_MAX_DIFF {diff:.6e}")
        assert diff <= 1e-12
        # 批量维度无关（势表全网格，与 batch 形状无关）。
        assert vloc_lr_reciprocal(session, 0, psi[0], case.shape, case.npt, case.rows).tobytes() == got.tobytes()
        # act 零 FFT：把两个 FFT 原语换成 raise 后再调，结果不变（无 FFT 调用）。
        import adm.scf.planewave as planewave  # noqa: PLC0415

        def _forbidden(*_args, **_kwargs):
            raise AssertionError("vloc_lr act 不应调 FFT")

        monkeypatch.setattr(planewave, "fft_g_to_grid", _forbidden)
        monkeypatch.setattr(planewave, "fft_grid_to_g", _forbidden)
        again = vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        assert again.tobytes() == got.tobytes()
    finally:
        case.session.clean()


def test_full_expression_vs_canonical_synthetic_and_real(si_upf: dict) -> None:
    """全算符组合（kinetic + kb box + vloc_sr + vloc_lr）vs canonical 倒空间（合成/真实双口径）。"""
    items = [
        ("kb_box", "kb", "box_uniform"),
        ("sr", "vloc_sr", "box_uniform"),
        ("lr", "vloc_lr", "reciprocal"),
    ]
    synthetic = problem(synthetic_bag(si_upf), kb=True, lr=True)
    try:
        session = synthetic.session
        psi = random_psi(int(synthetic.rows.size))
        keep_only(session, items)
        computed = act(session, psi)
        reference = canonical(synthetic, psi)
        relative = rel(computed, reference)
        print(f"B5B_FULL_SYNTH_REL {relative:.3e}")
        assert np.max(np.abs(reference)) > 1e-6
        assert relative <= SYNTHETIC_REL_TOL
    finally:
        synthetic.session.clean()
    floors: list[float] = []
    for refine in (None, 2):
        case = problem(si_upf, kb=True, lr=True, refine=refine)
        try:
            session = case.session
            psi = random_psi(int(case.rows.size), seed=20261221 + int(refine or 0))
            keep_only(session, items)
            computed = act(session, psi)
            relative = rel(computed, canonical(case, psi))
            print(f"B5B_FULL_ALIASING s={int(refine or 1)} rel={relative:.3e}")
            floors.append(relative)
        finally:
            case.session.clean()
    assert 0.0 < floors[0] < FULL_S1_REL_TOL
    assert 0.0 < floors[1] < FULL_S2_REL_TOL
    assert floors[1] < floors[0] / 10.0


def _partition_residual(
    session: object, shape: tuple[int, int, int], npt: int, rows: np.ndarray
) -> tuple[float, float]:
    """``V_sr(G)+V_lr(G)≈vloc_g(G)`` 相对残差与尺度（独立于 canonical 的分配恒等式口径）。"""
    triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
    g0 = int(np.flatnonzero(np.all(triples == 0, axis=1))[0])
    probe = np.zeros((1, int(rows.size)), dtype=np.complex128)
    probe[0, g0] = 1.0
    v_sr_rows = vloc_sr_box(session, 0, probe, shape, npt, rows)[0]
    table = vloc_lr_reciprocal(session, 0, probe, shape, npt, rows)
    grows = np.asarray(density_g_rows(session), dtype=np.int64)
    vloc_rows = scatter_rows(np.asarray(session.vloc_g(), dtype=np.complex128), grows, npt)[rows]
    scale = float(np.max(np.abs(vloc_rows)))
    relative = float(np.max(np.abs(v_sr_rows + table[rows] - vloc_rows)) / scale)
    return relative, scale


def test_eta_scan_single_hpsi_residual_evidence(si_upf: dict) -> None:
    """eta 7.5/15/20 × s=1/2 单次 Hψ 残差证据；canonical/partition 只报告，不设新阈值/单调断言。"""
    items = [
        ("kb_box", "kb", "box_uniform"),
        ("sr", "vloc_sr", "box_uniform"),
        ("lr", "vloc_lr", "reciprocal"),
    ]
    for eta in (7.5, 15.0, 20.0):
        bag = synthetic_bag(si_upf)
        synthetic = problem(bag, lr=False, eta=eta)
        try:
            session = synthetic.session
            psi = random_psi(int(synthetic.rows.size), seed=20261225)
            got = vloc_sr_box(session, 0, psi, synthetic.shape, synthetic.npt, synthetic.rows)
            ref = vsr_oracle(
                session, [bag], np.array([RC]), POSITIONS, np.zeros(1, dtype=np.int32),
                psi, synthetic.shape, synthetic.rows, eta=eta,
            )
            relative = rel(got, ref)
            print(f"C13_ETA_SR_SYNTH_ORACLE eta={eta:g} rel={relative:.3e}")
            assert np.max(np.abs(ref)) > 1e-6
            assert relative <= SYNTHETIC_REL_TOL
        finally:
            synthetic.session.clean()
        for refine in (None, 2):
            case = problem(si_upf, kb=True, lr=True, refine=refine, eta=eta)
            try:
                session = case.session
                psi = random_psi(int(case.rows.size), seed=20261226 + int(refine or 0))
                keep_only(session, items)
                computed = act(session, psi)
                reference = canonical(case, psi)
                assert np.all(np.isfinite(computed)) and np.all(np.isfinite(reference))
                canonical_rel = rel(computed, reference)
                lr_diff = float(
                    np.max(
                        np.abs(
                            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
                            - vloc_lr_oracle(session, si_upf, POSITIONS, RC, eta)
                        )
                    )
                )
                sr_rel = None
                if refine is None:
                    sr_rel = rel(
                        vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows),
                        vsr_oracle(
                            session, [si_upf], np.array([RC]), POSITIONS,
                            np.zeros(1, dtype=np.int32), psi, case.shape, case.rows, eta=eta,
                        ),
                    )
                partition_rel, partition_scale = _partition_residual(
                    session, case.shape, case.npt, case.rows
                )
                sr_text = "n/a" if sr_rel is None else f"{sr_rel:.3e}"
                print(
                    f"C13_ETA_HPSI eta={eta:g} s={int(refine or 1)} "
                    f"canonical_rel={canonical_rel:.3e} partition_rel={partition_rel:.3e} "
                    f"scale={partition_scale:.3e} lr_oracle_max_diff={lr_diff:.3e} "
                    f"sr_oracle_rel={sr_text}"
                )
                assert lr_diff <= 1e-12
                if sr_rel is not None:
                    assert sr_rel <= SYNTHETIC_REL_TOL
            finally:
                case.session.clean()


def test_partition_identity_vs_vloc_g_new_path_oracle(si_upf: dict) -> None:
    """分配恒等式 ``V_sr(G)+V_lr(G)≈vloc_g(G)``（新路：probe=δ_{G,0} 走新 act；s 扫描）。"""
    floors: list[float] = []
    for refine in (None, 2):
        case = problem(si_upf, lr=True, refine=refine)
        try:
            session = case.session
            triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
            g0 = int(np.flatnonzero(np.all(triples == 0, axis=1))[0])
            probe = np.zeros((1, int(case.rows.size)), dtype=np.complex128)
            probe[0, g0] = 1.0
            v_sr_rows = vloc_sr_box(session, 0, probe, case.shape, case.npt, case.rows)[0]
            table = vloc_lr_reciprocal(session, 0, probe, case.shape, case.npt, case.rows)
            grows = np.asarray(density_g_rows(session), dtype=np.int64)
            vloc_rows = scatter_rows(
                np.asarray(session.vloc_g(), dtype=np.complex128), grows, case.npt
            )[case.rows]
            scale = float(np.max(np.abs(vloc_rows)))
            relative = float(np.max(np.abs(v_sr_rows + table[case.rows] - vloc_rows)) / scale)
            print(f"B5B_IDENTITY s={int(refine or 1)} rel={relative:.3e} scale={scale:.3e}")
            floors.append(relative)
        finally:
            case.session.clean()
    assert 0.0 < floors[0] < IDENTITY_S1_REL_TOL
    assert 0.0 < floors[1] < IDENTITY_S2_REL_TOL
    assert floors[1] < floors[0] / 10.0


# --------------------------------------------------------------------------- 门 2：计量 + 共享


def test_per_band_psinkr_sharing_and_zero_rebuild_metering(si_upf: dict, monkeypatch) -> None:
    """按带组合：kb box + vloc_sr 同带边际零 iFFT（整表达 ifft=nband）；act 期零重建。"""
    import adm.math.spline as spline_mod  # noqa: PLC0415
    import adm.scf.atom_box as atom_box  # noqa: PLC0415
    import adm.scf.box_local_grid as local_grid  # noqa: PLC0415
    import adm.session._boxes.geometry as boxes_geometry  # noqa: PLC0415

    constructed = {"spline": 0}
    original = spline_mod.CubicSpline1D

    class _CountingSpline(original):
        def __init__(self, *args, **kwargs) -> None:
            constructed["spline"] += 1
            super().__init__(*args, **kwargs)

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("act 期不应调几何解码/几何重建")

    case = problem(si_upf, nband=2, kb=True, lr=True)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=20261222)
        session.push_wfc(0, psi)
        keep_only(
            session,
            [
                ("kb_box", "kb", "box_uniform"),
                ("sr", "vloc_sr", "box_uniform"),
                ("lr", "vloc_lr", "reciprocal"),
            ],
        )
        import adm.session._expression_box as box_act  # noqa: PLC0415

        rows_seen: list[int] = []
        original_boxes = box_act._psi_boxes_from_psinkr

        def _spy(session, owner, ik, values, aligned, first_band):
            rows_seen.append(int(values.shape[0]))
            return original_boxes(session, owner, ik, values, aligned, first_band)

        monkeypatch.setattr(box_act, "_psi_boxes_from_psinkr", _spy)
        monkeypatch.setattr(spline_mod, "CubicSpline1D", _CountingSpline)
        monkeypatch.setattr(atom_box, "CubicSpline1D", _CountingSpline)
        monkeypatch.setattr(local_grid, "_local_deltas", _forbidden)
        monkeypatch.setattr(boxes_geometry, "_build_geometry", _forbidden)
        base_spline = session.box_spline_build_count
        base_table = session.box_table_build_count
        base_lr = session.vloc_lr_g_build_count
        out = np.zeros_like(psi)
        session.hpsi(0, None, out)
        shared = session.psinkr_descriptor()["ifft_count"]
        print(f"B5B_SHARED_IFFT nband=2 per_band_delta={shared} batch_rows={rows_seen}")
        assert shared == 2  # nband 次（同带 kb box + vloc_sr 共享 psinkr；非 2×nband=4）
        # wave-23/C1（I5b F7）：同 act 同带 ψ 盒点值缓存一次 ⇒ 每带只进一次上盒（kb/vloc_sr 共享），
        # 单带工作缓冲不变（count==1）；旧口径每带两次（kb + vloc_sr 各一次）= 4。
        assert len(rows_seen) == 2 and all(count == 1 for count in rows_seen)
        assert session.psinkr_descriptor()["ready"] is True
        assert constructed["spline"] == 0  # 零 Python 样条构造（零 Python 插值）
        assert session.box_spline_build_count == base_spline  # S1 未重建
        assert session.box_table_build_count == base_table  # S2 未重建
        assert session.vloc_lr_g_build_count == base_lr  # vloc_lr_g 未重建（act 零桩重建）
        # 旧整批口径对照：两 act 各带整批 (2, ng) ⇒ 每 act 2 次 iFFT（合计 2×nband）。
        before = session.psinkr_descriptor()["ifft_count"]
        kb_box_uniform(session, 0, psi, case.shape, case.npt, case.rows)
        vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        batch_style = session.psinkr_descriptor()["ifft_count"] - before
        print(f"B5B_BATCH_STYLE_IFFT nband=2 delta={batch_style}")
        assert batch_style == 4  # 与按带组合的 2 对照（计量事实）
    finally:
        case.session.clean()


def test_single_band_psinkr_same_tag_zero_ifft(si_upf: dict) -> None:
    """nband=1：同 (ik, band, wfc_version) 重复 act 零 iFFT（单块当前带语义）。"""
    case = problem(si_upf, nband=1, kb=True, lr=False)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=1, seed=20261223)
        session.push_wfc(0, psi)
        keep_only(session, [("kb_box", "kb", "box_uniform"), ("sr", "vloc_sr", "box_uniform")])
        out = np.zeros_like(psi)
        session.hpsi(0, None, out)
        first = session.psinkr_descriptor()["ifft_count"]
        assert first == 1
        for _ in range(2):
            session.hpsi(0, None, out)
        assert session.psinkr_descriptor()["ifft_count"] == first
    finally:
        case.session.clean()


def test_box_members_single_dimension_dispatch_and_non_box_path(si_upf: dict) -> None:
    """按带组合条件 = registry 事实（``requires`` 含 ``boxes``）单维分派；无 box 成员走整批路径。"""
    assert _uses_box_members(
        ["kinetic", "kb", "vloc_sr", "vloc_lr"],
        ["reciprocal", "box_uniform", "box_uniform", "reciprocal"],
    ) is True
    assert _uses_box_members(
        ["kinetic", "vloc", "vh", "vxc", "kb"], ["reciprocal"] * 5
    ) is False
    assert _uses_box_members(["vloc_lr"], ["reciprocal"]) is True  # vloc_lr requires boxes
    case = problem(si_upf, kb=True, lr=False)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=20261224)
        computed = compose_hpsi(session, 0, psi, ["kinetic", "vloc"], strategies=["reciprocal"] * 2)
        grows = np.asarray(density_g_rows(session), dtype=np.int64)
        vloc_c = scatter_rows(np.asarray(session.vloc_g(), dtype=np.complex128), grows, case.npt)
        reference = np.asarray(
            hpsi_kinetic(psi, np.asarray(session.kinetic(0)))
            + hpsi_potential(psi, vloc_c, case.rows, case.shape),
            dtype=np.complex128,
        )
        assert rel(computed, reference) <= 1e-12
        assert computed.shape == psi.shape
    finally:
        case.session.clean()


# --------------------------------------------------------------------------- 分支闭合


def test_vloc_branch_closure_rejections(si_upf: dict) -> None:
    """守卫/入参负例：缺缓存、batch 形状、阶段 A（GPU）、``_stencil_rows`` 唯一索引算术。"""
    case = problem(si_upf, lr=False, cache=False)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=1, seed=20261227)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_sr_box(session, 0, psi, case.shape, case.npt, case.rows)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        init_box_cache(session, [si_upf])
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            vloc_lr_reciprocal(session, 0, psi, case.shape, case.npt, case.rows)
        with pytest.raises(ValueError, match="batch"):
            vloc_sr_box(
                session, 0, np.zeros((1, 1, 2), dtype=np.complex128), case.shape, case.npt, case.rows
            )
        with pytest.raises(ValueError, match="batch 列数"):
            vloc_sr_box(session, 0, psi[:, :-1], case.shape, case.npt, case.rows)
        rows = _stencil_rows(session, 0, 1)
        assert rows.tobytes() == np.asarray(case.rows, dtype=np.int64).tobytes()
    finally:
        case.session.clean()

    class _GpuStub:
        backend = "gpu"
        nk = 1

        def lattice(self):
            return (np.eye(3) * LENGTH).reshape(-1)

    batch = np.zeros((1, 2), dtype=np.complex128)
    # wave-25/G6a：BOX_TRACKS 加 gpu 后两条 act 走 GPU 支；桩缺盒几何 / 盒缓存槽 ⇒ G1/G2 的
    # 统一 RuntimeError 指路 setup 链（旧 declare-unsupported 断言已随 GPU 实装作废）。
    for action in (vloc_sr_box, vloc_lr_reciprocal):
        with pytest.raises(RuntimeError, match="allocate_boxes|init_box_cache"):
            action(_GpuStub(), 0, batch, (2, 2, 2), 8, np.array([0], dtype=np.int32))


def test_box_tracks_boundary_after_gpu_unlock() -> None:
    """BOX_TRACKS 加 gpu 后：三轨均支持 vloc_sr/vloc_lr 小盒策略；未知轨/策略仍 add 边界 ValueError。"""
    from adm.session._expression_kinds import (  # noqa: PLC0415
        BOX_TRACKS,
        SESSION_TRACKS,
        resolve_strategy_for_track,
    )

    assert BOX_TRACKS == ("threads", "mpi", "gpu") == SESSION_TRACKS
    for kind, strategy in (
        ("vloc_sr", "box_uniform"),
        ("vloc_lr", "reciprocal"),
        ("kb", "box_uniform"),
        ("kb", "box_spherical"),
    ):
        for track in SESSION_TRACKS:
            assert resolve_strategy_for_track(kind, strategy, track) == strategy
    with pytest.raises(ValueError, match="不支持当前会话轨"):
        resolve_strategy_for_track("vloc_sr", "box_uniform", "quantum")
    with pytest.raises(ValueError, match="不支持 strategy"):
        resolve_strategy_for_track("vloc_lr", "box_uniform", "gpu")

    class _SkewStub:
        backend = "gpu"
        nk = 1

        def lattice(self):
            matrix = np.eye(3) * LENGTH
            matrix[0, 1] = 0.2
            return matrix.reshape(-1)

    batch = np.zeros((1, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="限正交胞"):
        vloc_sr_box(_SkewStub(), 0, batch, (2, 2, 2), 8, np.zeros(1, dtype=np.int32))
