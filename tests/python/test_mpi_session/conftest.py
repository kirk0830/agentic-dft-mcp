"""M3a transport/进程生命周期测试夹具（Stage M Python 客户端，纯 socket 零 MPI）。

server 二进制取 `ADM_SERVER_BIN`（默认 `build-server/server/adm_compute_server`，SPMD 构建）；
纯 serial 用例优先用 `ADM_SERVER_BIN_SERIAL` / `build-server-off/server/adm_compute_server`
（MPI OFF 构建）。缺二进制或缺 mpirun 的用例显式 skip，不算通过。

运行前先导出伪根前缀（server 动态链 `libmpi.so.40` 等，见 `docs/env/08-server-build.md` §2）：

    P=$HOME/data/micromamba/envs/adm-deps
    export PATH=$P/bin:$PATH LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread
    export OPAL_PREFIX=$P
    ~/data/micromamba/envs/abk-py/bin/python -m pytest tests/python/test_mpi_session/ -v
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from adm.session._mpi import ServerProcess, mpirun_path  # noqa: E402

#: SPMD（MPI ON）构建，mpirun -n P 用例用。
SERVER_BIN = Path(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
#: serial（MPI OFF）构建，纯 P=1 用例优先用；缺失时退回 SPMD 二进制的 ranks=1 分支。
SERIAL_BIN = Path(
    os.environ.get("ADM_SERVER_BIN_SERIAL", "build-server-off/server/adm_compute_server")
)
MPIRUN = mpirun_path()


def _links_mpi(binary: Path) -> bool:
    """`ldd` 里出现 `mpi` ⇒ SPMD 二进制（borrowed world 读 mpirun 的 rank 数）。"""
    try:
        listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    except OSError:
        return False
    return "mpi" in listing.stdout


def _pick_serial() -> Path | None:
    for candidate in (SERIAL_BIN, SERVER_BIN):
        if candidate.exists():
            return candidate
    return None


SERIAL_SERVER = _pick_serial()
SERVER_SPMD = SERVER_BIN if SERVER_BIN.exists() and _links_mpi(SERVER_BIN) else None

#: 经 subprocess 注入**各 rank** 的环境（ADR-0041 D6：P×blas×fft 配额可在此抬到 M4 矩阵用）。
SERVER_ENV = {"OMPI_MCA_mca_base_component_show_load_errors": "0"}

def spawn_server(ranks: int = 1, **kwargs: object) -> ServerProcess:
    """起一个 server 并完成 READY + HELLO 握手（调用方负责 `close()`）。"""
    binary = SERVER_SPMD if ranks > 1 else SERIAL_SERVER
    if binary is None:
        pytest.skip(f"缺 server 二进制（{SERIAL_BIN} / {SERVER_BIN}）：构建命令见 docs/env/08")
    if ranks > 1 and MPIRUN is None:
        pytest.skip(f"ranks={ranks} 需要 PATH 上的 mpirun")
    extra_env = kwargs.pop("env", None) or {}
    environment = {**SERVER_ENV, **extra_env}
    process = ServerProcess(ranks=ranks, server_binary=binary, env=environment, **kwargs)  # type: ignore[arg-type]
    process.start()
    return process


@pytest.fixture()
def server_factory() -> Iterator[object]:
    """工厂夹具：所有拉起的 server 在用例结束统一 close（含 terminate/kill 升级与目录清理）。"""
    started: list[ServerProcess] = []

    def start(ranks: int = 1, **kwargs: object) -> ServerProcess:
        process = spawn_server(ranks, **kwargs)
        started.append(process)
        return process

    yield start
    for process in started:
        process.close()


@pytest.fixture()
def serial_server(server_factory) -> ServerProcess:
    """serial（P=1）server + 已握手连接。"""
    return server_factory(ranks=1)
