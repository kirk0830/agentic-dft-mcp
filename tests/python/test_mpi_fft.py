"""并行 FFT（mpi4py）自测：分解 + Alltoallv 转置 + 单带 3-pass FFT 对串行 numpy 验证（任务卡 wave-2/22）。

被测：``python/abk/scf/planewave_mpi.py``；验证逻辑住在 ``examples/mpi_fft_validate.py``（真多 rank
断言必须跑在 ``mpiexec`` 下，pytest 进程内无法伪造 rank 拓扑），本模块以 subprocess 调用它。

无 ``mpi4py`` 或找不到 ``mpiexec``/``mpirun`` 时整个模块 skip：**abk-py 环境没有 mpi4py 也没有
mpiexec**，故常规 numpy 套件里这些用例全部跳过、不失败。真跑起来需要 MPI 环境::

    micromamba create -n abk-mpi python=3.12 mpich mpi4py numpy pytest -c conda-forge
    micromamba run -n abk-mpi python -m pytest tests/python/test_mpi_fft.py -q

判据（脚本内部断言，逐项打印实测最大差）：分解覆盖性、转置 round-trip 逐位、单轴 FFT == 串行对应轴、
正向/逆向 3-pass == 串行（相对 1e-12）、G→slab→G round-trip。
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATE_SCRIPT = REPO_ROOT / "examples" / "mpi_fft_validate.py"

#: ``mpiexec``/``mpirun`` 可执行文件（MPICH 装 mpiexec，OpenMPI 两可）。
MPI_LAUNCHER = shutil.which("mpiexec") or shutil.which("mpirun")
#: ``mpi4py`` 是否可导入（只探测存在性，不在 pytest 进程里初始化 MPI）。
MPI4PY_AVAILABLE = importlib.util.find_spec("mpi4py") is not None

pytestmark = pytest.mark.skipif(
    MPI_LAUNCHER is None or not MPI4PY_AVAILABLE,
    reason="无 mpi4py 或 mpiexec/mpirun（并行 FFT 为 opt-in，见任务卡 wave-2/22）",
)


@pytest.mark.parametrize("nrank", [1, 2, 4])
def test_parallel_fft_matches_serial(nrank):
    """``mpiexec -n {1,2,4}`` 跑验证脚本：全部断言通过（脚本内 rank0 打印明细）。"""
    completed = subprocess.run(
        [MPI_LAUNCHER, "-n", str(nrank), sys.executable, str(VALIDATE_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, f"mpiexec -n {nrank} 失败：\n{output}"
    assert "并行 FFT 验证: PASS" in output, output
    assert "FAIL" not in output, output


def test_parallel_fft_reports_bitwise_transpose_and_serial_match():
    """转置 round-trip 在 2 rank 下逐位、并行 FFT 与串行在 1e-12 相对内（防止判据被放宽）。"""
    completed = subprocess.run(
        [MPI_LAUNCHER, "-n", "2", sys.executable, str(VALIDATE_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    # 转置是纯重排：round-trip 必须逐位（脚本对球内列逐位比较）。
    assert "球内列逐位 = True" in output, output
    assert "转置 stick→slab→stick: 逐位 = True" in output, output
    # 并行 vs 串行：脚本内部按 1e-12 相对容差判定，这里确认没有 FAIL 行。
    assert "FAIL" not in output, output
