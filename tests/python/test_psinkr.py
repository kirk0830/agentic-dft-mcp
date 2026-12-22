"""wave-22/B2b：psinkr 惰性驻留块（threads 轨门实测）。

覆盖卡面硬门 1（threads 侧）+ 数据面/分支闭合：

- **数值容差**：``ensure_psinkr``（C++ FFTW 驻留刷新）vs 直接 ``scatter_rows`` +
  ``fft_g_to_grid``（NumPy 参考路径）按实测容差（ADR-0069 D2 接受末位差异；记录 max_abs/
  相对差）；布局 = density 实空间 slab（与 ``potential_grid_field`` 共格）。显式 push 读回与
  同配置重复逐位。
- **真 context 见证**：miss 调 ``context.ensure_psinkr`` 一次、hit 零次、``commit_psinkr`` 零次；
  默认路径零 Python NumPy FFT/scatter/gather（测试侧代理/禁用钩子）；计数与视图同一驻留缓冲。
- **惰性计量**：同标签重复 ensure **零 iFFT**（``ifft_count`` 不变 + 零拷贝视图同一缓冲）；
  ``init_wfc`` / ``accept_wfc`` / ``push_wfc`` 各触发一次刷新；换带 / 换 k 重算；显式
  ``invalidate_psinkr`` 后重算；clean 后重 setup 与同配置重复逐位。
- **数据面**：``push_psinkr`` 写回保留（同标签 ensure 不覆盖）；标签失配读 = 重算非错误；
  未 ensure / 越界 / 缺 eigensolve / GPU declare-unsupported 显式拒绝。

真 mpirun 1/2/4 见 ``tests/python/test_mpi_session/test_resident_blocks_mpi.py``。
"""

from __future__ import annotations

import gc
import sys
import weakref
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf.planewave import fft_g_to_grid  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    density_rows,
    ensure_psinkr,
    init_box_cache,
    init_pwproj_tables,
    init_wfc,
    invalidate_psinkr,
    psinkr_descriptor,
    scatter_rows,
    set_positions_charges,
    wave_rows,
)
import adm.scf.planewave as _planewave  # noqa: E402
import adm.session._layout as _layout  # noqa: E402

#: C++（FFTW）vs NumPy 参考的实测容差契约（ADR-0069 D2；Si/CUTOFF=1 实测
#: max_abs=1.13e-15、相对差=4.05e-16）。阈值取既有跨轨口径 ≤1e-12，不逐位。
PSINKR_NUMPY_MAX_ABS = 1e-12
PSINKR_NUMPY_MAX_REL = 1e-12
from resident_blocks_cases import (  # noqa: E402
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
    vloc_g_c,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


class _ContextSpy:
    """测试侧 context 代理：见证 ensure 次数、拒绝 commit（生产代码不感知）。"""

    def __init__(self, context: object) -> None:
        self._context = context
        self.ensure_calls: list[tuple[int, int, int]] = []
        self.commit_calls: list[tuple[object, ...]] = []

    def ensure_psinkr(self, ik: int, iband: int, version: int) -> int:
        self.ensure_calls.append((ik, iband, version))
        return int(self._context.ensure_psinkr(ik, iband, version))  # type: ignore[attr-defined]

    def commit_psinkr(self, *args: object) -> int:
        self.commit_calls.append(args)
        raise AssertionError("threads 默认刷新不得调用 Python commit_psinkr（须走 ensure_psinkr）")

    def __getattr__(self, name: str) -> object:
        return getattr(self._context, name)


def _forbidden(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("threads 默认 psinkr 刷新不得调用 Python NumPy FFT/scatter/gather")


def test_psinkr_matches_numpy_tolerance_real_context_metering(
    si_upf: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真 context：C++ ensure miss 一次/hit 零次；零 Python FFT/scatter/gather/commit；容差对照。"""
    session = dense_session(si_upf)
    original_context = session._impl._context  # type: ignore[attr-defined]
    try:
        seed_wfc(session)
        nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
        npt = nx * ny * nz
        shape = (nx, ny, nz)
        # 直接 NumPy 参考（计测段外）：既有 scatter_rows + fft_g_to_grid
        row = np.asarray(session.wfc(0)[0], dtype=np.complex128)
        full_g = scatter_rows(row, np.asarray(wave_rows(session, 0)), npt)
        direct_c = np.asarray(fft_g_to_grid(full_g, shape), dtype=np.complex128)
        # 计量段：禁用 Python FFT/scatter/gather，context 代理拒绝 commit 并计 ensure
        spy = _ContextSpy(original_context)
        session._impl._context = spy  # type: ignore[attr-defined]
        with monkeypatch.context() as patch:
            for module, name in (
                (_planewave, "fft_g_to_grid"),
                (_layout, "scatter_rows"),
                (_layout, "gather_rows"),
                (_layout, "density_rows"),
                (_layout, "wave_rows"),
            ):
                patch.setattr(module, name, _forbidden)
            block = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
            assert block.shape == (npt,)
            assert spy.ensure_calls == [(0, 0, 1)]
            assert spy.commit_calls == []
            assert session.psinkr_descriptor()["ifft_count"] == 1
            # 同标签重复 ensure：零 iFFT、零新 ensure 调用、零拷贝同一驻留缓冲
            again = session.ensure_psinkr(0, 0)
            assert spy.ensure_calls == [(0, 0, 1)]
            assert spy.commit_calls == []
            assert np.shares_memory(block, again)
            assert np.shares_memory(block, np.asarray(original_context.psinkr()))
            assert again.tobytes() == block.tobytes()
            assert session.psinkr_descriptor()["ifft_count"] == 1
        block_c = scatter_rows(block, np.asarray(density_rows(session)), npt)
        diff = np.abs(block_c - direct_c)
        max_abs = float(diff.max())
        ref_scale = float(np.max(np.abs(direct_c)))
        rel = max_abs / ref_scale if ref_scale else max_abs
        assert max_abs <= PSINKR_NUMPY_MAX_ABS, (
            f"psinkr C++ vs NumPy 超容差：max_abs={max_abs:.3e} rel={rel:.3e}"
        )
        assert rel <= PSINKR_NUMPY_MAX_REL, (
            f"psinkr C++ vs NumPy 相对差超容差：max_abs={max_abs:.3e} rel={rel:.3e}"
        )
        descriptor = session.psinkr_descriptor()
        assert descriptor["ready"] is True
        assert (descriptor["ik"], descriptor["iband"], descriptor["wfc_version"]) == (0, 0, 1)
        assert descriptor["grid_shape"] == [nx, ny, nz]
        assert descriptor["npt"] == npt and descriptor["bytes"] == 16 * npt
        assert descriptor["ifft_count"] == 1
        assert session.psinkr().tobytes() == block.tobytes()
    finally:
        session._impl._context = original_context  # type: ignore[attr-defined]
        session.close()


def test_psinkr_refresh_events_band_k_and_invalidate(si_upf: dict) -> None:
    """init_wfc / accept_wfc / push_wfc 各触发一次刷新；换带 / 换 k / invalidate 重算。"""
    session = dense_session(si_upf)
    try:
        init_wfc(session, 0, 2)  # 内部 push_wfc ⇒ version 1
        assert session.ensure_psinkr(0, 0).size > 0
        assert session.psinkr_descriptor()["ifft_count"] == 1
        # 同标签重复 ensure：零 iFFT
        session.ensure_psinkr(0, 0)
        assert session.psinkr_descriptor()["ifft_count"] == 1
        # 换带 ⇒ 重算
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 2
        assert session.psinkr_descriptor()["iband"] == 1
        # init_wfc 再次播种 ⇒ 触发一次刷新
        init_wfc(session, 0, 2)
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 3
        # accept_wfc（奇偶换指针）⇒ 触发一次刷新
        session.accept_wfc(0)
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 4
        # 显式 push_wfc（写回）⇒ 触发一次刷新
        seed_wfc(session)
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 5
        # 显式 invalidate ⇒ 重算
        invalidate_psinkr(session)
        assert session.psinkr_descriptor()["ready"] is False
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 6
    finally:
        session.close()

    # 换 k：2 个 k 的会话，k 切换触发重算（单块当前带，非 per-k 缓存）
    two_k = Session()
    try:
        prepare(
            two_k,
            [si_upf],
            POSITIONS,
            np.zeros(1, dtype=np.int32),
            k_cart=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]),
        )
        assert int(two_k.nk) == 2
        seed_wfc(two_k, 0)
        seed_wfc(two_k, 1)
        two_k.ensure_psinkr(0, 0)
        assert two_k.psinkr_descriptor()["ifft_count"] == 1
        two_k.ensure_psinkr(0, 0)
        assert two_k.psinkr_descriptor()["ifft_count"] == 1
        two_k.ensure_psinkr(1, 0)
        descriptor = two_k.psinkr_descriptor()
        assert descriptor["ifft_count"] == 2 and descriptor["ik"] == 1
        two_k.ensure_psinkr(0, 0)
        assert two_k.psinkr_descriptor()["ifft_count"] == 3
    finally:
        two_k.close()


def test_psinkr_clean_resetup_and_same_config_repeat_bitwise(si_upf: dict) -> None:
    """clean 作废 + 重 setup；同配置重复（同会话重备料与新会话）逐位一致，刷新计数递增。"""
    session = dense_session(si_upf)
    try:
        seed_wfc(session)
        block0 = np.array(session.ensure_psinkr(0, 0), dtype=np.complex128, copy=True)
        assert session.psinkr_descriptor()["ifft_count"] == 1
        session.clean()
        assert session.psinkr_descriptor()["ready"] is False
        assert bool(session.eigensolve_ready) is False
        with pytest.raises(RuntimeError, match="allocate_eigensolve"):
            session.ensure_psinkr(0, 0)
        # 同一会话 clean 后重 setup（同配置）⇒ 逐位复现同一块，并重新计数一次刷新
        prepare(
            session,
            [si_upf],
            POSITIONS,
            np.zeros(1, dtype=np.int32),
        )
        seed_wfc(session)
        block1 = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        assert block1.tobytes() == block0.tobytes()
        assert session.psinkr_descriptor()["ifft_count"] == 2
        assert session.psinkr_descriptor()["ready"] is True
    finally:
        session.close()

    other = dense_session(si_upf)
    try:
        seed_wfc(other)
        block2 = np.asarray(other.ensure_psinkr(0, 0), dtype=np.complex128)
        assert block2.tobytes() == block0.tobytes()
        assert other.psinkr_descriptor()["ifft_count"] == 1
    finally:
        other.close()


def test_psinkr_data_plane_push_stale_recompute_and_guards(si_upf: dict) -> None:
    """显式写回保留；标签失配读 = 重算非错误；未 ensure / 越界 / GPU / 无 eigensolve 显式拒绝。"""
    session = dense_session(si_upf)
    try:
        with pytest.raises(RuntimeError, match="ensure_psinkr"):
            session.psinkr()
        with pytest.raises(RuntimeError, match="ensure_psinkr"):
            session.push_psinkr(np.zeros(1, dtype=np.complex128))
        seed_wfc(session)
        block = np.array(session.ensure_psinkr(0, 0))
        with pytest.raises(ValueError, match="越界"):
            session.ensure_psinkr(0, 5)
        with pytest.raises(ValueError, match="越界"):
            session.ensure_psinkr(3, 0)
        # 写回（threads 零拷贝视图写）⇒ 读回逐位；同标签 ensure 不覆盖写回内容
        written = block * 0.5 + 1e-3
        returned = session.push_psinkr(written)
        assert returned.tobytes() == np.asarray(written, dtype=np.complex128).tobytes()
        assert session.ensure_psinkr(0, 0).tobytes() == written.tobytes()
        assert session.psinkr_descriptor()["ifft_count"] == 1
        with pytest.raises(ValueError, match="长度"):
            session.push_psinkr(np.zeros(3, dtype=np.complex128))
        # 标签失配读（wfc 变）⇒ 重算非错误
        seed_wfc(session)
        refreshed = session.psinkr()
        assert session.psinkr_descriptor()["ifft_count"] == 2
        assert refreshed.tobytes() != written.tobytes()
    finally:
        session.close()

    # 缺 eigensolve 组：ensure / psinkr 显式拒绝
    bare = Session()
    try:
        bare.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        with pytest.raises(RuntimeError, match="allocate_eigensolve"):
            bare.ensure_psinkr(0, 0)
        with pytest.raises(RuntimeError, match="allocate_eigensolve"):
            bare.psinkr()
    finally:
        bare.close()

    class _GpuStub:
        backend = "gpu"

    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        ensure_psinkr(_GpuStub(), 0, 0)
    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        psinkr_descriptor(_GpuStub())
    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        invalidate_psinkr(_GpuStub())

    class _UnknownStub:
        backend = "quantum"

    with pytest.raises(NotImplementedError, match="不支持的 backend"):
        ensure_psinkr(_UnknownStub(), 0, 0)
    with pytest.raises(NotImplementedError, match="不支持的 backend"):
        invalidate_psinkr(_UnknownStub())


_ORTHOGONAL_CELLS = (
    pytest.param(np.eye(3) * LATTICE, id="cubic"),
    pytest.param(np.diag([8.0, 10.0, 14.0]), id="orthogonal"),
)


def _prepare_cell(session: Session, upf: dict, cell: np.ndarray, nband: int = 2) -> None:
    """非立方正交 lattice 复用既有 setup 链（与 resident_blocks_cases.prepare 同序）。"""
    bags = [upf]
    species = np.zeros(1, dtype=np.int32)
    momenta = [angular(upf)]
    nmesh = [int(np.asarray(upf["mesh"]["r"]).size)]
    present = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.setup(cell.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.concatenate(momenta), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(1, momenta, nmesh, present, species, 4.0)
    set_positions_charges(session, POSITIONS.copy(), np.array([float(upf["header"]["z_valence"])]))
    init_pwproj_tables(session, bags)
    session.allocate_boxes(np.full(1, RC), eta=ETA)
    init_box_cache(session, bags)
    session.push_vloc_g(vloc_g_c(session, bags, POSITIONS, species))


def _slab_to_grid(block: np.ndarray, nx: int, ny: int, nz: int) -> np.ndarray:
    """density slab ``[iz][iy][ix]`` flat 槽 → C-order ``(nx,ny,nz)`` 零拷贝只读视图。"""
    return block.reshape(nz, ny, nx).transpose(2, 1, 0)


def _diff_metrics(actual: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    max_abs = float(np.max(np.abs(np.asarray(actual) - np.asarray(reference))))
    scale = float(np.max(np.abs(np.asarray(reference))))
    return max_abs, (max_abs / scale if scale else max_abs)


def _borrow_refs(session: Session) -> tuple[weakref.ReferenceType, weakref.ReferenceType]:
    """当前调用期借视图，返回弱引用以核验退出可回收且不新增 owner。"""
    block = session.ensure_psinkr(0, 1)
    nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
    view = _slab_to_grid(block, nx, ny, nz)
    assert block.flags.owndata is False and view.flags.owndata is False
    return weakref.ref(block), weakref.ref(view)


@pytest.mark.parametrize("cell", _ORTHOGONAL_CELLS)
def test_psinkr_view_layout_numpy_parity_and_density_bridge(
    si_upf: dict, cell: np.ndarray
) -> None:
    """B17：唯一槽 3D 只读视图布局/只读/共享 + NumPy 物理场 + density_rows 桥逐位对照。"""
    session = Session()
    try:
        _prepare_cell(session, si_upf, cell)
        seed_wfc(session)
        nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
        npt = nx * ny * nz
        assert npt <= 32768
        block = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        assert block.shape == (npt,) and block.flags.writeable is False
        view = _slab_to_grid(block, nx, ny, nz)
        assert view.shape == (nx, ny, nz)
        assert view.strides == (16, 16 * nx, 16 * nx * ny)
        assert np.shares_memory(block, view) and view.flags.writeable is False
        assert view.flags.owndata is False
        row = np.asarray(session.wfc(0)[0], dtype=np.complex128)
        wave_grid = np.asarray(
            fft_g_to_grid(scatter_rows(row, np.asarray(wave_rows(session, 0)), npt), (nx, ny, nz)),
            dtype=np.complex128,
        ).reshape(nx, ny, nz)
        max_abs, rel = _diff_metrics(view, wave_grid)
        assert max_abs <= PSINKR_NUMPY_MAX_ABS and rel <= PSINKR_NUMPY_MAX_REL
        rows = np.asarray(density_rows(session), dtype=np.int64)
        inverse = np.argsort(rows)
        assert np.array_equal(rows[inverse], np.arange(npt))
        old_flat = scatter_rows(block, rows, npt)
        view_flat = view.reshape(-1)
        if nx == ny == nz:
            assert np.array_equal(rows, inverse)
            assert old_flat.tobytes() == view_flat.tobytes()
        else:
            assert not np.array_equal(rows, inverse)
            assert old_flat.tobytes() != view_flat.tobytes()
            bridge_abs, _ = _diff_metrics(old_flat, view_flat)
            assert bridge_abs > PSINKR_NUMPY_MAX_ABS
        count = int(session.psinkr_descriptor()["ifft_count"])
        band1 = np.asarray(session.ensure_psinkr(0, 1), dtype=np.complex128)
        assert int(session.psinkr_descriptor()["ifft_count"]) == count + 1
        row1 = np.asarray(session.wfc(0)[1], dtype=np.complex128)
        wave_grid1 = np.asarray(
            fft_g_to_grid(scatter_rows(row1, np.asarray(wave_rows(session, 0)), npt), (nx, ny, nz)),
            dtype=np.complex128,
        ).reshape(nx, ny, nz)
        max_abs1, rel1 = _diff_metrics(_slab_to_grid(band1, nx, ny, nz), wave_grid1)
        assert max_abs1 <= PSINKR_NUMPY_MAX_ABS and rel1 <= PSINKR_NUMPY_MAX_REL
    finally:
        session.close()


def test_psinkr_view_single_band_non_cubic(si_upf: dict) -> None:
    """B17：单带会话（非立方）的只读视图与独立 NumPy 场一致。"""
    session = Session()
    try:
        _prepare_cell(session, si_upf, np.diag([8.0, 10.0, 14.0]), nband=1)
        nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
        npt = nx * ny * nz
        ng = int(session.wave_count(0))
        generator = np.random.default_rng(20261221)
        coeff = (
            generator.normal(size=(1, ng)) + 1j * generator.normal(size=(1, ng))
        ).astype(np.complex128)
        coeff /= np.linalg.norm(coeff, axis=1, keepdims=True)
        session.push_wfc(0, coeff)
        block = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        view = _slab_to_grid(block, nx, ny, nz)
        ref = np.asarray(
            fft_g_to_grid(
                scatter_rows(np.asarray(session.wfc(0)[0], dtype=np.complex128),
                             np.asarray(wave_rows(session, 0)), npt),
                (nx, ny, nz),
            ),
            dtype=np.complex128,
        ).reshape(nx, ny, nz)
        max_abs, rel = _diff_metrics(view, ref)
        assert max_abs <= PSINKR_NUMPY_MAX_ABS and rel <= PSINKR_NUMPY_MAX_REL
        assert session.psinkr_descriptor()["iband"] == 0
    finally:
        session.close()


def test_psinkr_view_push_same_tag_refresh_and_borrow_lifetime(si_upf: dict) -> None:
    """B17：显式 push 写回、视图直显、同标签零刷新、换带/版本/invalidate 刷新与借用寿命。"""
    session = dense_session(si_upf)
    try:
        seed_wfc(session)
        nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
        npt = nx * ny * nz
        block = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        view = _slab_to_grid(block, nx, ny, nz)
        count = int(session.psinkr_descriptor()["ifft_count"])
        written = (
            np.arange(npt, dtype=np.float64) + 1j * np.arange(npt, 0, -1, dtype=np.float64)
        ).astype(np.complex128)
        returned = session.push_psinkr(written)
        assert returned.flags.writeable is False and returned.tobytes() == written.tobytes()
        assert block.tobytes() == written.tobytes()
        assert view[1, 2, 3] == written[3 * nx * ny + 2 * nx + 1]
        again = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        assert int(session.psinkr_descriptor()["ifft_count"]) == count
        assert again.tobytes() == written.tobytes() and np.shares_memory(again, block)
        band1 = np.asarray(session.ensure_psinkr(0, 1), dtype=np.complex128)
        assert int(session.psinkr_descriptor()["ifft_count"]) == count + 1
        assert not np.array_equal(band1, written)
        seed_wfc(session)
        np.asarray(session.ensure_psinkr(0, 1), dtype=np.complex128)
        assert int(session.psinkr_descriptor()["ifft_count"]) == count + 2
        invalidate_psinkr(session)
        assert session.psinkr_descriptor()["ready"] is False
        np.asarray(session.ensure_psinkr(0, 1), dtype=np.complex128)
        assert int(session.psinkr_descriptor()["ifft_count"]) == count + 3
        refs = _borrow_refs(session)
        gc.collect()
        assert refs[0]() is None and refs[1]() is None
    finally:
        session.close()


@pytest.mark.parametrize("cell", _ORTHOGONAL_CELLS)
def test_psinkr_view_product_hpsi_bridge_bitwise_and_numpy_tolerance(
    si_upf: dict, cell: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B17：只读 v 乘 C-order V、唯一 fft_grid_to_g；桥相等逐位 + 独立场 Hψ 容差。"""
    session = Session()
    try:
        _prepare_cell(session, si_upf, cell)
        seed_wfc(session)
        nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
        npt = nx * ny * nz
        block = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        view = _slab_to_grid(block, nx, ny, nz)
        assert view.flags.writeable is False
        vloc_c = scatter_rows(
            np.asarray(session.vloc_g(), dtype=np.complex128), density_g_rows(session), npt
        )
        potential_g = fft_g_to_grid(vloc_c, (nx, ny, nz))
        potential_grid = np.asarray(potential_g, dtype=np.complex128).reshape(nx, ny, nz)
        assert np.shares_memory(potential_grid, potential_g)
        indices = np.asarray(wave_rows(session, 0), dtype=np.int64)
        row = np.asarray(session.wfc(0)[0], dtype=np.complex128)
        direct_grid = np.asarray(
            fft_g_to_grid(scatter_rows(row, indices, npt), (nx, ny, nz)), dtype=np.complex128
        ).reshape(nx, ny, nz)
        hpsi_ref = _planewave.fft_grid_to_g(
            np.multiply(direct_grid, potential_grid, order="C").reshape(-1), (nx, ny, nz)
        )[indices]
        old_grid = scatter_rows(block, density_rows(session), npt).reshape(nx, ny, nz)
        old_hpsi = _planewave.fft_grid_to_g(
            np.multiply(old_grid, potential_grid, order="C").reshape(-1), (nx, ny, nz)
        )[indices]
        calls: list[tuple[int, int, int]] = []
        real_fft = _planewave.fft_grid_to_g

        def _counting_fft(field: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
            calls.append(shape)
            return np.asarray(real_fft(field, shape), dtype=np.complex128)

        with monkeypatch.context() as patch:
            patch.setattr(_planewave, "fft_grid_to_g", _counting_fft)
            patch.setattr(_planewave, "fft_g_to_grid", _forbidden)
            patch.setattr(_layout, "scatter_rows", _forbidden)
            patch.setattr(_layout, "gather_rows", _forbidden)
            product = np.multiply(view, potential_grid, order="C")
            assert product.flags.c_contiguous and product.shape == (nx, ny, nz)
            assert product.dtype == np.complex128 and not np.shares_memory(product, block)
            product_view = product.reshape(-1)
            assert np.shares_memory(product_view, product)
            product_g = np.asarray(
                _planewave.fft_grid_to_g(product_view, (nx, ny, nz)), dtype=np.complex128
            )
            assert len(calls) == 1
        hpsi_new = product_g[indices]
        max_abs, rel = _diff_metrics(hpsi_new, hpsi_ref)
        assert max_abs <= PSINKR_NUMPY_MAX_ABS and rel <= PSINKR_NUMPY_MAX_REL
        if nx == ny == nz:
            assert hpsi_new.tobytes() == old_hpsi.tobytes()
        else:
            assert hpsi_new.tobytes() != old_hpsi.tobytes()
    finally:
        session.close()
