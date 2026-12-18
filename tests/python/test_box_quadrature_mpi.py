"""盒求积核（wave-21/W1）真 mpirun 逐值一致 + OMP 配额实证（**spawn 子进程，串行分组**）。

本模块会 spawn 子进程（``mpirun -n 1/2/4`` 跑 MPI 构建的 ``box_quadrature_test``，以及带
``OMP_NUM_THREADS`` 的 Python 子进程），故列在 ``tools/run_python_tests.sh`` 的
``subprocess_dirs`` 串行分组里，不进并行阶段。

覆盖：
1. 真 mpirun -n 1/2/4 跑 ``build-mpi/tests/box_quadrature_test``：每 rank 的 gtest 用例通过；
   探针行 ``BOXQ_PROBE``（每 rank 一行、``%.17g`` 精确往返）与 numpy 独立整数参考**逐位**一致
   ⇒ 多 rank 结果 = 串行参考（集合归约后全 rank 可见）。
2. 串行构建的 ``adm.pw.integrate_boxes``（绑定，abk-py）：OMP_NUM_THREADS=1/2/4 下结果逐位一致
   （盒内串行求和序固定）+ OMP 配额生效（4 线程显著快于 1 线程）+ 10⁴ 点×多盒串行耗时冒烟。

缺 MPI 启动器 / 缺 ``build-mpi`` 二进制 / 当前解释器无新绑定（如 abk-mpi 的旧 ``_core``）时
相应用例**显式 skip**，不冒充通过。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
#: MPI 构建的 gtest 二进制（可用 ADM_BOX_QUADRATURE_BIN 覆盖）。
MPI_BINARY = Path(
    os.environ.get(
        "ADM_BOX_QUADRATURE_BIN", str(REPO_ROOT / "build-mpi" / "tests" / "box_quadrature_test")
    )
)
#: 依赖根（cmake/AdmDeps 同一来源；缺省取 adm-deps conda env 前缀）。
DEPS_ROOT = os.environ.get("ADM_DEPS_ROOT") or str(
    Path.home() / "data" / "micromamba" / "envs" / "adm-deps"
)
#: 探针数据集盒数（与 tests/box_quadrature_test.cpp 的 PROBE_BOX_COUNT 同值）。
PROBE_BOX_COUNT = 7


def _mpi_launcher() -> str | None:
    candidate = Path(DEPS_ROOT) / "bin" / "mpirun"
    if candidate.exists():
        return str(candidate)
    return shutil.which("mpirun") or shutil.which("mpiexec")


def _python_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Python 子进程环境：只补 PYTHONPATH（**不**注入依赖根 lib，RULES §7-2 分 shell 纪律）。"""
    env = dict(os.environ)
    python_path = str(REPO_ROOT / "python")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{python_path}{os.pathsep}{existing}" if existing else python_path
    if extra:
        env.update(extra)
    return env


def _mpi_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """mpirun 子进程环境：依赖根 lib/bin 前置（MPI 运行库 + 启动器）。"""
    env = dict(os.environ)
    lib_dir = Path(DEPS_ROOT) / "lib"
    if lib_dir.is_dir():
        current = env.get("LD_LIBRARY_PATH", "")
        if str(lib_dir) not in current.split(os.pathsep):
            env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{current}" if current else str(lib_dir)
        env.setdefault("OPAL_PREFIX", DEPS_ROOT)
    bin_dir = Path(DEPS_ROOT) / "bin"
    if bin_dir.is_dir():
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env.setdefault("OMPI_MCA_mca_base_component_show_load_errors", "0")
    if extra:
        env.update(extra)
    return env


def _probe_expected() -> np.ndarray:
    """探针数据集的 numpy 独立参考（整数算术，精确；与 C++ 同式独立重算）。"""
    results: list[complex] = []
    for box_index in range(PROBE_BOX_COUNT):
        npt = 5 + box_index
        point = np.arange(npt, dtype=np.int64)
        coord_x = (point % 5) - 2
        coord_y = (point % 3) - 1
        coord_z = (point % 7) - 3
        weight = (box_index + 1) * (point + 1)
        # conj(f)·g = (x·(y+1) + y·z) + i(x·z − y·(y+1))，f = x+iy，g = (y+1)+iz。
        real_part = int(np.sum((coord_x * (coord_y + 1) + coord_y * coord_z) * weight))
        imag_part = int(np.sum((coord_x * coord_z - coord_y * (coord_y + 1)) * weight))
        results.append(complex(real_part, imag_part))
    return np.asarray(results, dtype=np.complex128)


def _parse_probe(output: str) -> dict[int, np.ndarray]:
    """解析每 rank 的 ``BOXQ_PROBE`` 行 → {rank: complex128 结果数组}。"""
    parsed: dict[int, np.ndarray] = {}
    pattern = re.compile(r"^BOXQ_PROBE rank=(\d+) nbox=(\d+) result=(.*)$", re.M)
    for match in pattern.finditer(output):
        rank = int(match.group(1))
        assert int(match.group(2)) == PROBE_BOX_COUNT
        tokens = [float(token) for token in match.group(3).split()]
        assert len(tokens) == 2 * PROBE_BOX_COUNT
        values = np.asarray(tokens, dtype=np.float64)
        parsed[rank] = values.view(np.complex128)
    return parsed


@pytest.mark.skipif(
    _mpi_launcher() is None or not MPI_BINARY.exists(),
    reason="缺 MPI 启动器或 MPI 构建的 box_quadrature_test（build-mpi/tests/）",
)
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_ranks_match_serial_reference_bitwise(ranks: int) -> None:
    """``mpirun -n {1,2,4}``：每 rank 用例全过，且每 rank 结果与 numpy 串行参考逐位一致。"""
    launcher = _mpi_launcher()
    assert launcher is not None
    completed = subprocess.run(
        [launcher, "-n", str(ranks), str(MPI_BINARY)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
        env=_mpi_env(),
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, f"mpirun -n {ranks} 失败：\n{output}"
    assert "[  FAILED  ]" not in output, output
    assert output.count("[  PASSED  ]") >= ranks, output
    assert "BOXQ_PROBE" in output, output

    parsed = _parse_probe(output)
    assert set(parsed) == set(range(ranks)), f"每 rank 应各打一行探针：{sorted(parsed)}"
    expected = _probe_expected()
    for rank, values in parsed.items():
        assert values.tobytes() == expected.tobytes(), (
            f"rank {rank} 结果与串行参考不逐位一致：{values} vs {expected}"
        )


#: 绑定计时/汇总脚本（OMP_NUM_THREADS 由子进程 env 注入；结果以 JSON 回传）。
_OMP_SCRIPT = r"""
import json
import sys
import time

import numpy as np

import adm

npt = 10_000
nbox = int(sys.argv[1])
repeats = int(sys.argv[2])

rng = np.random.default_rng(20261218)
points = rng.standard_normal((npt, 3))
weights = rng.random(npt)
f_values = rng.standard_normal(npt) + 1j * rng.standard_normal(npt)
g_values = rng.standard_normal(npt) + 1j * rng.standard_normal(npt)

# 盒间共享同一组驻留数组（热核只读；盒视图取同一数组的 span，O(nbox) 指针搬运、零拷贝）。
point_list = [points] * nbox
weight_list = [weights] * nbox
f_list = [f_values] * nbox
g_list = [g_values] * nbox

quadrature = adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())
# 预热（避免把 OpenMP 线程池/首次绑定开销算进计时）。
adm.pw.integrate_boxes(quadrature, point_list[:4], weight_list[:4], f_list[:4], g_list[:4])

best = None
digest = None
wall_total = 0.0
cpu_total = 0.0
for _ in range(repeats):
    start = time.perf_counter()
    cpu_start = time.process_time()
    results = adm.pw.integrate_boxes(quadrature, point_list, weight_list, f_list, g_list)
    cpu_total += time.process_time() - cpu_start
    elapsed = time.perf_counter() - start
    wall_total += elapsed
    best = elapsed if best is None else min(best, elapsed)
    digest = results.tobytes().hex()

expected = np.sum(np.conj(f_values) * g_values * weights)
assert results.shape == (nbox,) and results.dtype == np.complex128
assert abs(results[0] - expected) < 1e-9 * max(1.0, abs(expected))

print(json.dumps({
    "nbox": nbox,
    "npt": npt,
    "best_seconds": best,
    "cpu_per_wall": cpu_total / wall_total,
    "digest": digest,
}))
"""


def _binding_ready() -> bool:
    try:
        import adm.pw  # noqa: PLC0415
    except ImportError:
        return False
    return hasattr(adm.pw, "integrate_boxes")


def _run_omp_script(nbox: int, repeats: int, threads: int) -> dict:
    """起一个 OMP_NUM_THREADS=threads 的 Python 子进程跑热核计时脚本，回传 JSON。"""
    completed = subprocess.run(
        [sys.executable, "-c", _OMP_SCRIPT, str(nbox), str(repeats)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
        env=_python_env(
            {
                "OMP_NUM_THREADS": str(threads),
                "OPENBLAS_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
            }
        ),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["nbox"] == nbox and payload["npt"] == 10_000
    return payload


@pytest.mark.skipif(not _binding_ready(), reason="当前解释器缺 adm.pw.integrate_boxes 绑定")
def test_serial_benchmark_smoke_budget() -> None:
    """性能冒烟：10⁴ 点 × 256 盒串行耗时预算（OMP_NUM_THREADS=1）。实测 ~2 ms，预算 1 s。"""
    payload = _run_omp_script(256, 3, 1)
    assert payload["cpu_per_wall"] < 1.3, f"OMP_NUM_THREADS=1 应单线程：{payload}"
    assert payload["best_seconds"] < 1.0, f"串行冒烟预算（10⁴ 点×256 盒）超 1 s：{payload}"


@pytest.mark.skipif(not _binding_ready(), reason="当前解释器缺 adm.pw.integrate_boxes 绑定")
def test_omp_thread_count_is_bitwise_invariant_and_uses_quota() -> None:
    """OMP_NUM_THREADS=1/2/4：结果**逐位一致**；4 线程确有并发（cpu/wall 比值实证配额生效）。

    为什么用 cpu/wall 而不是裸耗时比：机器被别的重测试门占用时墙钟抖动大，但进程 CPU 时间
    累计各线程工作量，并发比（cpu 时间 / 墙钟）对负载相对稳健；单线程 ≈ 1、4 线程明显 > 1。
    """
    nbox = 256
    repeats = 3
    timings: dict[int, float] = {}
    ratios: dict[int, float] = {}
    digests: dict[int, str] = {}
    for threads in (1, 2, 4):
        payload = _run_omp_script(nbox, repeats, threads)
        timings[threads] = float(payload["best_seconds"])
        ratios[threads] = float(payload["cpu_per_wall"])
        digests[threads] = str(payload["digest"])
    assert digests[1] == digests[2] == digests[4], "不同 OMP 线程数下结果必须逐位一致"
    assert ratios[1] < 1.3, f"OMP_NUM_THREADS=1 应单线程：ratios={ratios}"
    assert ratios[4] > 1.5, f"OMP_NUM_THREADS=4 未见并发执行（配额未生效？）：ratios={ratios}"
    print(f"box quadrature OMP timings={timings} cpu/wall={ratios}")
