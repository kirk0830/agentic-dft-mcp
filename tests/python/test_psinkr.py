"""wave-22/B2b：psinkr 惰性驻留块（threads 轨门实测）。

覆盖卡面硬门 1（threads 侧）+ 数据面/分支闭合：

- **数值逐位**：``ensure_psinkr`` 结果 vs 直接 ``scatter_rows`` + ``fft_g_to_grid``（numpy
  参考路径）**逐位**；布局 = density 实空间 slab（与 ``potential_grid_field`` 共格）。
- **惰性计量**：同标签重复 ensure **零 iFFT**（``ifft_count`` 不变 + 零拷贝视图同一缓冲）；
  ``init_wfc`` / ``accept_wfc`` / ``push_wfc`` 各触发一次刷新；换带 / 换 k 重算；显式
  ``invalidate_psinkr`` 后重算；描述符字段 ``(ik, iband, wfc_version, grid_shape, bytes)``。
- **数据面**：``push_psinkr`` 写回保留（同标签 ensure 不覆盖）；标签失配读 = 重算非错误；
  未 ensure / 越界 / 缺 eigensolve / GPU declare-unsupported 显式拒绝。

真 mpirun 1/2/4 见 ``tests/python/test_mpi_session/test_resident_blocks_mpi.py``。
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

from adm.io import read_upf  # noqa: E402
from adm.scf.planewave import fft_g_to_grid  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_rows,
    ensure_psinkr,
    init_wfc,
    invalidate_psinkr,
    psinkr_descriptor,
    scatter_rows,
    wave_rows,
)
from resident_blocks_cases import (  # noqa: E402
    CUTOFF,
    LATTICE,
    POSITIONS,
    SI_UPF,
    dense_session,
    prepare,
    seed_wfc,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


def test_psinkr_bitwise_matches_direct_scatter_ifft_and_metering(si_upf: dict) -> None:
    """ensure 结果 vs 直接 scatter+fft_g_to_grid 逐位；同标签零 iFFT；描述符字段齐全。"""
    session = dense_session(si_upf)
    try:
        seed_wfc(session)
        nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
        npt = nx * ny * nz
        shape = (nx, ny, nz)
        block = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        assert block.shape == (npt,)
        # 直接参考：既有 scatter_rows（ng→npt）+ 既有 fft_g_to_grid（numpy 参考路径）
        row = np.asarray(session.wfc(0)[0], dtype=np.complex128)
        full_g = scatter_rows(row, np.asarray(wave_rows(session, 0)), npt)
        direct_c = np.asarray(fft_g_to_grid(full_g, shape), dtype=np.complex128)
        block_c = scatter_rows(block, np.asarray(density_rows(session)), npt)
        assert block_c.tobytes() == direct_c.tobytes(), "psinkr 与直接 scatter+fft_g_to_grid 非逐位"
        descriptor = session.psinkr_descriptor()
        assert descriptor["ready"] is True
        assert (descriptor["ik"], descriptor["iband"], descriptor["wfc_version"]) == (0, 0, 1)
        assert descriptor["grid_shape"] == [nx, ny, nz]
        assert descriptor["npt"] == npt and descriptor["bytes"] == 16 * npt
        assert descriptor["ifft_count"] == 1
        # 零拷贝驻留视图（threads 轨）+ 同标签重复 ensure 零 iFFT
        again = session.ensure_psinkr(0, 0)
        assert np.shares_memory(block, again)
        assert again.tobytes() == block.tobytes()
        assert session.psinkr_descriptor()["ifft_count"] == 1
        assert session.psinkr().tobytes() == block.tobytes()
    finally:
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
