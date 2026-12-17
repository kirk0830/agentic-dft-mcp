"""``Session.wave_count`` 三轨 1:1 委托与越界/负数语义对齐（26r 修复 4）。

钉住三件事：

1. facade ``Session.wave_count`` 只做 ``self._impl.wave_count(ik)`` 委托（无 backend 三分支、
   不越层伸私有件 ``_require_layout`` / ``_layout``）；
2. threads 只拒负下标（``不能为负``），gpu/mpi 统一查 ``0 <= ik < nk``（``越界（nk = …）``）；
3. 三轨数值与既有 ``map_wave(ik).ngmax`` 逐 k 相同（含不等球长多 k）。

threads 用例在 CPU 环境总跑；gpu/mpi 缺设备/二进制/前缀库时显式 skip（不假装通过）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.session import Session  # noqa: E402
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE  # noqa: E402

BACKENDS = ("threads", "gpu", "mpi")
#: 不等球长的两 k（Gamma + 非零移位；与 test_mcp_resident_response 同一构造思想）。
K_CART = np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05]], dtype=np.float64)


def _gpu_skip_reason() -> str | None:
    """GPU 轨不可用原因（缺 cupy/设备/_core 一律 skip）。"""
    from adm.scf.planewave_gpu import gpu_available  # noqa: PLC0415

    if not gpu_available():
        return "cupy 不可导入或无可用的 CUDA 设备 / cuFFT"
    import adm  # noqa: PLC0415

    if getattr(adm, "_core", None) is None:
        return "缺 adm._core 扩展"
    return None


def _mpi_skip_reason() -> str | None:
    """MPI 轨不可用原因（客户端依赖 / server 二进制 / 动态库）。"""
    try:
        from adm.session._mpi import mpirun_path  # noqa: F401, PLC0415  (探 RPC 客户端依赖)
    except ImportError as error:
        return f"MPI 轨客户端不可导入（{error}）"
    binary = Path(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
    if not binary.is_absolute():
        binary = REPO_ROOT / binary
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 二进制动态库不全（需导出 adm-deps 前缀库路径）"
    return None


def _open_backend(backend: str) -> Session:
    if backend == "threads":
        return Session()
    if backend == "gpu":
        reason = _gpu_skip_reason()
        if reason is not None:
            pytest.skip(reason)
        return Session(backend="gpu")
    reason = _mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    return Session(backend="mpi", n_ranks=1, rpc_timeout=120.0)


def test_facade_wave_count_delegates_one_to_one_without_backend_branch() -> None:
    """facade 只调用 ``_impl.wave_count``：假 impl 覆盖三种 backend 仍返回其值、不碰私有件。"""
    calls: list[int] = []

    class _Impl:
        backend = "threads"

        def wave_count(self, ik: int) -> int:
            calls.append(int(ik))
            if int(ik) < 0:
                raise ValueError("impl refused")
            return 41

    session = Session.__new__(Session)
    session._impl = _Impl()
    assert session.wave_count(2) == 41
    assert calls == [2]
    with pytest.raises(ValueError, match="impl refused"):
        session.wave_count(-1)
    assert calls == [2, -1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_wave_count_matches_map_wave_and_impl(backend: str) -> None:
    """三轨 ``facade == impl == map_wave(ik).ngmax`` 逐 k 相同（含不等球长多 k）。"""
    session = _open_backend(backend)
    try:
        session.setup(
            np.asarray(SI_CELL_BOHR, dtype=np.float64).ravel(), SI_CUTOFF_HARTREE, K_CART
        )
        assert int(session.nk) == 2
        counts = [int(session.wave_count(ik)) for ik in range(int(session.nk))]
        assert counts == [int(session._impl.wave_count(ik)) for ik in range(int(session.nk))]
        assert counts == [int(session.map_wave(ik).ngmax) for ik in range(int(session.nk))]
        assert len(set(counts)) > 1, "夹具须有不等球长（否则分不清逐 k 与全局最大值）"
    finally:
        session.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_wave_count_rejects_negative_and_out_of_range_semantics(backend: str) -> None:
    """错误语义三轨对齐：threads 只拒负；gpu/mpi 负值与 nk 一律越界（消息带 nk）。"""
    session = _open_backend(backend)
    try:
        session.setup(
            np.asarray(SI_CELL_BOHR, dtype=np.float64).ravel(), SI_CUTOFF_HARTREE, K_CART
        )
        nk = int(session.nk)
        if backend == "threads":
            with pytest.raises(ValueError) as error:
                session.wave_count(-1)
            assert str(error.value) == "wave_count 的 k 下标 -1 不能为负"
            with pytest.raises(ValueError) as facade_error:
                session.wave_count(nk)
            with pytest.raises(ValueError) as impl_error:
                session._impl.wave_count(nk)
            assert str(facade_error.value) == str(impl_error.value)
        else:
            for bad in (-1, nk):
                expected = f"wave_count 的 k 下标 {bad} 越界（nk = {nk}）"
                with pytest.raises(ValueError) as facade_error:
                    session.wave_count(bad)
                with pytest.raises(ValueError) as impl_error:
                    session._impl.wave_count(bad)
                assert str(facade_error.value) == expected
                assert str(impl_error.value) == expected
    finally:
        session.close()


def test_gpu_wave_count_requires_setup() -> None:
    """GPU 轨未 setup 查容量：``_require_layout`` 的 RuntimeError 语义原样透传。"""
    reason = _gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    session = Session(backend="gpu")
    try:
        with pytest.raises(RuntimeError, match="须先 setup"):
            session.wave_count(0)
    finally:
        session.close()
