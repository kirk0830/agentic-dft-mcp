"""wave-23/C2：setup 期键与生命周期（I5a F3a–F3d 的「同值仍重建」修正；threads 轨门实测）。

覆盖：
1. **F3a**（``prepare_pwproj`` 同键跳过 + 每离子步链不再连带摧毁 S1）：``init_pwproj_tables``
   在「布局 + 径向三表内容」逐位恒等时零 C++ 调用（不重分配、不作废下游）；S1 样条计数不变。
2. **F3a 失效注入**：布局改一位（径向网格点数 / 通道数）与内容改一位（β 径向值）都必须
   触发重建或显式报错，禁静默用旧 S1/S2。
3. **F3b**：加密网格（s≥2）FFT 槽的键去掉 positions（真实输入 = refine s、setup 网格、
   maps_wave_、划分）：位置移动不重建；s 变更作废/重建。
4. **F3c**：BoxFft plan 键 = 盒格点**尺寸**（origin/spacing 不入键）：纯平移不重建、act 仍逐位
   对齐 numpy oracle；BoxSpectral 保留完整几何键（origin/spacing 是其真实输入）。
5. **F3d**：``allocate_boxes`` 同值短路（声明指纹 + 球格点阶数 + 驻留几何内容指纹）；声明任改
   一位 / agent 直改几何表 ⇒ 完整重建（守卫可解）。
6. **逐位回归**：短路开/关（monkeypatch 关掉 Python 层短路 = 改动前「同值也重建」口径）两条
   链的全部驻留表与计数器逐位一致。
7. **allocate 计数证据**（计数法，禁计时）：setup / 离子步的 C++ 重建次数与声明字节前后对照。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_box_fft,
    init_box_spectral,
    init_gplusk_ekin_kb,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._boxes import residency as boxes_residency  # noqa: E402
from adm.session._box_cache import require_box_cache  # noqa: E402
from adm.session._box_fft import require_box_fft  # noqa: E402
from adm.session._box_spectral import require_box_spectral  # noqa: E402
from adm.session import _staging  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])
MESH = 120

#: 位置平移量（按 s 取档：盒原点吸附到 s 倍加密格点，s 越大吸附格距越小）：
#: ``SHIFT_KEEP_GEOMETRY[s]`` 保持盒吸附原点/尺寸不变；``SHIFT_CHANGE_GEOMETRY[s]`` 改几何。
#: s=1（h≈0.889）：+0.25 几何不变、+0.6 原点/尺寸都变（12³ → 10³）；
#: s=2（h≈0.444）：+0.1 几何不变、+0.25 尺寸变（16³ → 18³）。
SHIFT_KEEP_GEOMETRY = {1: 0.25, 2: 0.1}
SHIFT_CHANGE_GEOMETRY = {1: 0.6, 2: 0.25}


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _ion_step(session: Session, upf: dict, keep: bool, refine: int) -> None:
    """一个离子步的既有链：写位置 → KB/pwproj 备料 → 盒几何 → 盒缓存 → 盒 FFT/NUFFT。"""
    shift = (SHIFT_KEEP_GEOMETRY if keep else SHIFT_CHANGE_GEOMETRY)[refine]
    positions = POSITIONS + shift
    set_positions_charges(session, positions, np.array([4.0]))
    init_gplusk_ekin_kb(
        session, [upf], np.zeros(1, dtype=np.int32), positions, np.zeros((1, 3))
    )
    declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine], np.int64)}
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    init_box_cache(session, [upf])
    init_box_fft(session)
    init_box_spectral(session, 8)


def _chain_session(upf: dict, refine: int = 1) -> Session:
    """完整 setup 链（到 init_box_spectral）：盒几何 + S1/S2 + BoxFft + BoxSpectral 全就绪。"""
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    positions = POSITIONS.copy()
    set_positions_charges(session, positions, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), positions, np.zeros((1, 3)))
    declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine], np.int64)}
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    init_box_cache(session, [upf])
    init_box_fft(session)
    init_box_spectral(session, 8)
    return session


def _counters(session: Session) -> dict[str, int]:
    """C++ 侧单调重建计数（计数法证据的唯一来源；禁计时）。"""
    cache = session.box_cache_descriptor()
    context = session._impl._context
    return {
        "s1_spline": int(cache["spline_build_count"]),
        "s2_table": int(cache["table_build_count"]),
        "box_fft_plan": int(session.box_fft_descriptor()["plan_build_count"]),
        "box_spectral_window": int(session.box_spectral_descriptor()["window_build_count"]),
        "refined_fft": int(context.refined_fft_build_count),
    }


def _bytes_evidence(session: Session) -> dict[str, int]:
    """声明字节（描述符口径；与计数配对给出「次数 / 字节」对照）。"""
    boxes = session.boxes_descriptor()
    fft = session.box_fft_descriptor()
    spectral = session.box_spectral_descriptor()
    context = session._impl._context
    npoint = int(boxes["grid_npoint"])
    nbox = int(boxes["nbox"])
    return {
        "boxes_tables": 8 * (2 * npoint + 9 * nbox),
        "s1_s2_cache": int(session.box_cache_descriptor()["cache_bytes"]),
        "box_fft_plan": int(fft["plan_bytes"]),
        "box_spectral_window": int(spectral["window_bytes"]),
        "box_spectral_plan": int(spectral["plan_bytes"]),
        "refined_fft": int(context.refined_fft_bytes),
    }


def _deltas(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: after[key] - before[key] for key in before}


# --------------------------------------------------------------------------- F3a 同键跳过


def test_pwproj_same_value_chain_skips_cpp_and_preserves_s1(si_upf: dict, monkeypatch) -> None:
    """F3a：每离子步链的 ``init_pwproj_tables`` 同值零调用 ⇒ S1/BoxFft/BoxSpectral 不重建。"""
    session = _chain_session(si_upf)
    try:
        calls = {"allocate_pwproj": 0, "push": 0}
        original_allocate = Session.allocate_pwproj
        original_push = Session.push_pwproj_radial

        def counting_allocate(self, *args, **kwargs):
            calls["allocate_pwproj"] += 1
            return original_allocate(self, *args, **kwargs)

        def counting_push(self, *args, **kwargs):
            calls["push"] += 1
            return original_push(self, *args, **kwargs)

        monkeypatch.setattr(Session, "allocate_pwproj", counting_allocate)
        monkeypatch.setattr(Session, "push_pwproj_radial", counting_push)
        before = _counters(session)
        first = session.box_cache_descriptor()
        # 同 bag 直接重入 init_pwproj_tables：零 C++ 备料调用、零推送、S1/S2 不动。
        init_pwproj_tables(session, [si_upf])
        assert calls == {"allocate_pwproj": 0, "push": 0}
        assert _counters(session) == before
        require_box_cache(session)
        # 离子步（位置 +0.25，盒几何不变）：整链跑过仍不重建 S1 / BoxFft plan / BoxSpectral。
        _ion_step(session, si_upf, True, refine=1)
        assert calls == {"allocate_pwproj": 0, "push": 0}
        moved = _deltas(before, _counters(session))
        assert moved["s1_spline"] == 0  # S1 不因 positions 变化被连带摧毁
        assert moved["s2_table"] == 1  # S2 随 positions（格点声明指纹）失效并重建
        assert moved["box_fft_plan"] == 0  # F3c：纯平移不重建 plan
        assert moved["box_spectral_window"] == 0  # 盒几何（origin/spacing/shape）未变
        after = session.box_cache_descriptor()
        assert after["s1_key"] == first["s1_key"]
        assert after["s2_key"] != first["s2_key"]
        require_box_fft(session)
        require_box_spectral(session)
        require_box_cache(session)
    finally:
        session.close()


def test_cpp_prepare_pwproj_same_layout_keeps_buffers(si_upf: dict) -> None:
    """C++ ``prepare_pwproj`` 同键：不重分配 F 组缓冲（地址不变、内容保留）；下游保守作废。"""
    session = _chain_session(si_upf)
    try:
        radial = session.pwproj_radial(0)
        address = radial.ctypes.data
        snapshot = radial.copy()
        angular = [session.pwproj_angular_momenta(0)]
        indices = [session.pwproj_radial_indices(0)]
        sizes = [int(np.asarray(session.pwproj_grid_radius(0)).size)]
        session.allocate_pwproj(1, angular, indices, sizes)
        same_slot = session.pwproj_radial(0)
        assert same_slot.ctypes.data == address  # 未换缓冲（无重分配）
        assert np.array_equal(same_slot, snapshot)  # 内容保留（未清零）
        assert session.pwproj_ready is True
        # 下游（S1/S2）保守作废：内容由调用方随后重写，C++ 无法判等（显式要求重 init_box_cache）。
        assert session.box_cache_ready is False
        with pytest.raises(RuntimeError, match="init_box_cache"):
            require_box_cache(session)
    finally:
        session.close()


def test_pwproj_key_injection_layout_and_content(si_upf: dict) -> None:
    """F3a 失效注入：布局改一位 / 内容改一位都必须重建或显式报错（禁静默用旧 S1）。"""
    session = _chain_session(si_upf)
    try:
        baseline = session.box_cache_descriptor()
        # (1) 内容改一位（同布局，β 径向值微扰）：init_pwproj_tables 不得跳过 ⇒ 下游作废。
        touched = copy.deepcopy(si_upf)
        radial0 = np.asarray(touched["nonlocal"]["beta"][0]["radial"], dtype=np.float64)
        touched["nonlocal"]["beta"][0]["radial"] = radial0 * (1.0 + 1e-12)
        init_pwproj_tables(session, [touched])
        assert session.box_cache_ready is False
        with pytest.raises(RuntimeError, match="init_box_cache"):
            require_box_cache(session)
        init_box_cache(session, [touched])
        changed = session.box_cache_descriptor()
        assert changed["s1_key"] != baseline["s1_key"]
        assert changed["spline_build_count"] == baseline["spline_build_count"] + 2
        expected_payload = np.concatenate(
            [
                np.asarray(beta["radial"], dtype=np.float64)
                for beta in touched["nonlocal"]["beta"]
            ]
        )
        assert np.array_equal(
            np.asarray(session.pwproj_radial(0), dtype=np.float64), expected_payload
        )
        # (2) 布局改一位（径向网格点数减半）：尺寸不符 ⇒ 重建且新表长 = 通道数·新点数。
        halved = copy.deepcopy(si_upf)
        for field in ("r", "rab"):
            halved["mesh"][field] = np.asarray(halved["mesh"][field])[: MESH // 2].copy()
        halved["local"] = np.asarray(halved["local"], dtype=np.float64)[: MESH // 2].copy()
        for beta in halved["nonlocal"]["beta"]:
            beta["radial"] = np.asarray(beta["radial"])[: MESH // 2].copy()
        init_pwproj_tables(session, [halved])
        channels = int(np.asarray(session.pwproj_angular_momenta(0)).size)
        assert int(np.asarray(session.pwproj_radial(0)).size) == channels * (MESH // 2)
        assert int(np.asarray(session.pwproj_grid_radius(0)).size) == MESH // 2
        assert session.box_cache_ready is False
        init_box_cache(session, [halved])
        assert session.box_cache_descriptor()["s1_key"] != changed["s1_key"]
        # (3) 布局改一位（通道数减一：只留 l=0 通道）⇒ 列块/通道元数据随键重建。
        narrow = copy.deepcopy(si_upf)
        narrow["nonlocal"]["beta"] = [narrow["nonlocal"]["beta"][0]]
        init_pwproj_tables(session, [narrow])
        assert int(np.asarray(session.pwproj_angular_momenta(0)).size) == 1
        assert session.pwproj_columns(0) == 1
        assert session.box_cache_ready is False
    finally:
        session.close()


# --------------------------------------------------------------------------- F3d 同值短路


def test_allocate_boxes_same_value_short_circuit_and_injection(si_upf: dict, monkeypatch) -> None:
    """F3d：同声明重入零 Python 重建 / 零 C++ 级联；声明/几何任一改一位都重建。"""
    session = _chain_session(si_upf)
    try:
        builds = {"count": 0}
        original = boxes_residency._build_geometry

        def counting_build(*args, **kwargs):
            builds["count"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(boxes_residency, "_build_geometry", counting_build)
        before = _counters(session)
        descriptor = session.boxes_descriptor()
        for _ in range(3):
            session.allocate_boxes(np.array([RC]), eta=ETA)
        assert builds["count"] == 0  # 无 Python 全量重建
        assert _counters(session) == before  # 无 C++ 级联（S2/plan/窗口/refined 全保留）
        assert session.box_cache_ready is True
        assert session.box_fft_ready is True
        assert session.box_spectral_ready is True
        assert session.boxes_descriptor()["grid_declaration_fingerprint"] == (
            descriptor["grid_declaration_fingerprint"]
        )
        require_box_cache(session)
        # 失效注入：声明任改一位 ⇒ 必重建（S2 失效后显式要求重 init_box_cache）。
        for kwargs in (
            {"eta": 12.0},
            {"box_margin": 1.25},
            {"box_refine_by_species": np.array([2], dtype=np.int64)},
            {"spherical_radial_order": 6, "spherical_angular_order": 7},
        ):
            eta = float(kwargs.pop("eta", ETA))
            session.allocate_boxes(np.array([RC]), eta=eta, **kwargs)
            assert builds["count"] >= 1
            assert session.box_cache_ready is False
            with pytest.raises(RuntimeError, match="init_box_cache"):
                require_box_cache(session)
            builds["count"] = 0
            init_box_cache(session, [si_upf])
            init_box_fft(session)
            init_box_spectral(session, 8)
        # 球格点声明相同 ⇒ 短路（已在上一步建过 6/7 阶）。
        session.allocate_boxes(
            np.array([RC]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
        )
        assert builds["count"] == 0
        # 位置变一位 ⇒ 声明指纹变 ⇒ 重建；半径改一位 ⇒ 重建。
        set_positions_charges(session, POSITIONS + SHIFT_KEEP_GEOMETRY[1], np.array([4.0]))
        session.allocate_boxes(
            np.array([RC]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
        )
        assert builds["count"] == 1
        builds["count"] = 0
        init_box_cache(session, [si_upf])
        init_box_fft(session)
        init_box_spectral(session, 8)
        session.allocate_boxes(
            np.array([RC + 0.1]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
        )
        assert builds["count"] == 1
        builds["count"] = 0
        init_box_cache(session, [si_upf])
        init_box_fft(session)
        init_box_spectral(session, 8)
        # agent 直改几何表（origin）但声明不变 ⇒ 仍必须重建（否则守卫会指路一个不重建的入口）。
        edited = np.asarray(session.box_grid_origin(), dtype=np.float64) + 0.3
        session.push_box_grid_origin(edited)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            require_box_cache(session)
        session.allocate_boxes(
            np.array([RC + 0.1]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
        )
        assert builds["count"] == 1
        assert not np.allclose(np.asarray(session.box_grid_origin()), edited)
        init_box_cache(session, [si_upf])
        require_box_cache(session)
    finally:
        session.close()


# --------------------------------------------------------------------------- F3c 键核对


def test_box_fft_shape_key_and_explicit_rejections(si_upf: dict) -> None:
    """F3c：plan 键只含盒格点尺寸；origin/spacing 改动不失效，shape 改动显式拒绝/重建。"""
    session = _chain_session(si_upf)
    try:
        assert session.box_fft_ready is True
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64)
        # origin 改值：plan 仍就绪、守卫通过、init 不重建。
        session.push_box_grid_origin(origin + 0.1)
        assert session.box_fft_ready is True
        require_box_fft(session)
        init_box_fft(session)
        assert session.box_fft_descriptor()["plan_build_count"] == 1
        # spacing 改值：BoxFft 仍独立于 spacing（就绪），BoxSpectral 显式拒绝（其真实输入含 spacing）。
        session.push_box_grid_spacing(spacing * 0.999)
        assert session.box_fft_ready is True
        require_box_fft(session)
        assert session.box_spectral_ready is False
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            require_box_spectral(session)
        # C++ 绑定层同样显式拒绝（就绪位签名自校验 → prepare_* 未完成；禁静默用过期窗表）。
        context = session._impl._context
        with pytest.raises(RuntimeError, match="prepare"):
            context.box_spectral_spread(
                np.zeros((1, 1), np.complex128), 1, 1, np.zeros((1, 3), np.float64)
            )
        # shape 改值（offsets 不再一致）：C++ 就绪位签名自校验失效 + Python 守卫显式指路；
        # 重新 init 由几何校验显式 ValueError 拒绝（不静默用旧 plan）。
        shape = np.asarray(session.box_grid_shape(), dtype=np.float64)
        session.push_box_grid_shape(shape + 1.0)
        assert session.box_fft_ready is False
        with pytest.raises(RuntimeError, match="init_box_fft"):
            session.box_fft_descriptor()
        with pytest.raises(ValueError):
            init_box_fft(session)
        with pytest.raises(RuntimeError, match="init_box_fft"):
            session.box_fft_to_g(np.zeros((1, 1), np.complex128), 1)
        # 几何真变（位置 +0.6 ⇒ 尺寸 12³ → 10³）⇒ 键变、重建。
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        init_box_fft(session)
        init_box_spectral(session, 8)
        _ion_step(session, si_upf, False, refine=1)
        assert session.box_fft_descriptor()["plan_build_count"] == 2
        assert session.box_spectral_descriptor()["window_build_count"] == 2
        require_box_fft(session)
        require_box_spectral(session)
        shapes = session.box_fft_descriptor()["shapes"]
        total = int(np.prod(shapes[0]))
        rng = np.random.default_rng(20261220)
        values = rng.normal(size=(1, total)) + 1j * rng.normal(size=(1, total))
        coeff = session.box_fft_to_g(values, 1)
        expected = np.fft.fftn(values[0].reshape(shapes[0])) / total
        assert float(np.max(np.abs(coeff[0] - expected.reshape(-1)))) <= 1e-11
    finally:
        session.close()


def test_refined_fft_slot_key_drops_positions(si_upf: dict) -> None:
    """F3b：s≥2 加密网格 FFT 槽键去掉 positions（+ copy 级联不连带作废）；s 变更重建。"""
    session = _chain_session(si_upf, refine=2)
    try:
        context = session._impl._context
        assert context.refined_fft_ready is True
        assert context.refined_fft_build_count == 1
        slot_bytes = int(context.refined_fft_bytes)
        assert slot_bytes > 0
        # 位置 +0.25（盒几何不变）：整链跑过槽不重建（键里没有 positions）。
        _ion_step(session, si_upf, True, refine=2)
        assert context.refined_fft_ready is True
        assert context.refined_fft_build_count == 1
        assert int(context.refined_fft_bytes) == slot_bytes
        # 直接 prepare_boxes 级联（同 s）：仍不重建。
        session.allocate_boxes(
            np.array([RC]), eta=ETA, box_refine_by_species=np.array([2], dtype=np.int64)
        )
        init_box_cache(session, [si_upf])
        assert context.refined_fft_build_count == 1
        # s 变一位（2 → 1）：槽显式作废（不重建；描述符点数/字节归 0）。
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        assert context.refined_fft_ready is False
        assert int(context.refined_fft_bytes) == 0
        assert context.refined_fft_build_count == 1
        # s 变回 2：键变化 ⇒ 重建（计数 +1）。
        session.allocate_boxes(
            np.array([RC]), eta=ETA, box_refine_by_species=np.array([2], dtype=np.int64)
        )
        init_box_cache(session, [si_upf])
        assert context.refined_fft_ready is True
        assert context.refined_fft_build_count == 2
        assert int(context.refined_fft_bytes) == slot_bytes
    finally:
        session.close()


# --------------------------------------------------------------------------- 逐位回归 + 计数


def _resident_snapshot(session: Session) -> dict[str, bytes]:
    """全部驻留大表逐位快照（tobytes 精确比较）。"""
    return {
        "origin": np.asarray(session.box_grid_origin(), np.float64).tobytes(),
        "spacing": np.asarray(session.box_grid_spacing(), np.float64).tobytes(),
        "shape": np.asarray(session.box_grid_shape(), np.float64).tobytes(),
        "weights": np.asarray(session.box_grid_weights(), np.float64).tobytes(),
        "mask": np.asarray(session.box_grid_mask(), np.float64).tobytes(),
        "beta_y_uniform": np.asarray(session.box_beta_y_uniform(), np.float64).tobytes(),
        "short_values": np.asarray(session.box_short_values(), np.float64).tobytes(),
        "upload_weights": np.asarray(session.box_upload_weights(), np.float64).tobytes(),
        "upload_offsets": np.asarray(session.box_upload_offsets(), np.float64).tobytes(),
        "pwproj_radial": np.asarray(session.pwproj_radial(0), np.float64).tobytes(),
        "pwproj_grid_radius": np.asarray(session.pwproj_grid_radius(0), np.float64).tobytes(),
        "pwproj_grid_weights": np.asarray(session.pwproj_grid_weights(0), np.float64).tobytes(),
        "kb_p0": np.asarray(session.kb_p(0), np.complex128).tobytes(),
    }


def test_bitwise_regression_shortcut_on_vs_off(si_upf: dict, monkeypatch) -> None:
    """短路开/关两条链的全部驻留表逐位相同（改动前「同值也重建」口径 = 关掉 Python 层短路）。"""
    active = _chain_session(si_upf, refine=2)
    disabled = _chain_session(si_upf, refine=2)
    try:
        steps = (True, False, True)
        snapshots: list[dict[str, bytes]] = []
        keys: list[tuple[str, str, int]] = []
        for keep in steps:
            _ion_step(active, si_upf, keep, refine=2)
            snapshots.append(_resident_snapshot(active))
            cache = active.box_cache_descriptor()
            keys.append(
                (
                    str(cache["s1_key"]),
                    str(cache["s2_key"]),
                    int(active.box_fft_descriptor()["shape_fingerprint"]),
                )
            )
        monkeypatch.setattr(boxes_residency, "_declaration_matches", lambda *a, **k: False)
        monkeypatch.setattr(_staging, "_pwproj_slot_matches", lambda *a, **k: False)
        for index, keep in enumerate(steps):
            _ion_step(disabled, si_upf, keep, refine=2)
            left = snapshots[index]
            right = _resident_snapshot(disabled)
            assert set(left) == set(right)
            for name in left:
                assert left[name] == right[name], f"{name} 在第 {index} 步不逐位相同"
            cache = disabled.box_cache_descriptor()
            assert (str(cache["s1_key"]), str(cache["s2_key"])) == keys[index][:2]
            assert int(disabled.box_fft_descriptor()["shape_fingerprint"]) == keys[index][2]
    finally:
        active.close()
        disabled.close()


def test_allocate_count_evidence_per_setup_and_ion_step(si_upf: dict, monkeypatch) -> None:
    """allocate 计数证据（计数法）：setup / 离子步的 C++ 重建次数与声明字节前后对照。

    改动前口径 = monkeypatch 关掉 Python 层短路（``_declaration_matches`` /
    ``_pwproj_slot_matches`` 恒 False ⇒ 同值也整链重建）。F3b/F3c 的 C++ 键修正在改动前
    的逐键次数见卡面记录（改键前：每次位置移动 plan +2 盒、窗表 +1、加密槽 +1）。
    """
    active = _chain_session(si_upf, refine=2)
    disabled = _chain_session(si_upf, refine=2)
    try:
        bytes_evidence = _bytes_evidence(active)
        print(f"C2_COUNT_BYTES {bytes_evidence}")
        before_active = _counters(active)
        _ion_step(active, si_upf, True, refine=2)
        now_active = _deltas(before_active, _counters(active))
        # 同值离子步（盒几何与 pwproj 内容均未变）：只有 S2 必须重建（positions 进其键）。
        assert now_active == {
            "s1_spline": 0,
            "s2_table": 1,
            "box_fft_plan": 0,
            "box_spectral_window": 0,
            "refined_fft": 0,
        }
        # 第二次（短路仍开）：几何真变（s=2 时 16³ → 18³）+ pwproj 内容不变。
        before_active = _counters(active)
        _ion_step(active, si_upf, False, refine=2)
        changed_active = _deltas(before_active, _counters(active))
        assert changed_active["s1_spline"] == 0  # pwproj 内容未变 ⇒ S1 仍不重建
        assert changed_active["s2_table"] == 1
        assert changed_active["box_fft_plan"] == 1  # 尺寸变 ⇒ plan 重建（1 盒）
        assert changed_active["box_spectral_window"] == 1  # 几何变 ⇒ 窗表重建
        assert changed_active["refined_fft"] == 0  # s 不变 ⇒ 加密槽不重建
        # 改动前口径（关掉 Python 层同值短路）：同值离子步也整链重建。
        monkeypatch.setattr(boxes_residency, "_declaration_matches", lambda *a, **k: False)
        monkeypatch.setattr(_staging, "_pwproj_slot_matches", lambda *a, **k: False)
        before_disabled = _counters(disabled)
        _ion_step(disabled, si_upf, True, refine=2)
        now_disabled = _deltas(before_disabled, _counters(disabled))
        print(f"C2_ION_STEP_DELTA_ACTIVE {now_active}")
        print(f"C2_ION_STEP_DELTA_DISABLED {now_disabled}")
        print(f"C2_ION_STEP_GEOM_CHANGE_ACTIVE {changed_active}")
        # 改动前口径下 S1（+2 样条）每次离子步都重建（级联毁 S1 后 S2 重建时连带重建 S1）。
        assert now_disabled["s1_spline"] == 2
        assert now_disabled["s2_table"] == 1
    finally:
        active.close()
        disabled.close()
