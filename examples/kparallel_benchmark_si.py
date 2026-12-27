"""k 并行（multiprocessing）加速实测脚本：Si 金刚石，全网格 vs ir-k（wave-2/19）。

用法（abk-py 环境）::

    micromamba run -n abk-py python examples/kparallel_benchmark_si.py

对每个 ``n_workers`` 跑一次完整 SCF（收敛判据与测试相同），报告总墙钟时间、迭代数与
每步耗时（`总时间 / n_iterations`）。``kmesh = (3,3,3)`` 全网格 = 27 k；``use_symmetry=True``
时是 ir-k = 4 k。串行基线是 ``n_workers=1``。

注意：k 并行只在稠密策略下建池（``eigensolver=EigensolverStrategy.DENSE``）；默认
``MATRIX_FREE`` 不建池、``n_workers`` 被忽略，本脚本显式传 ``DENSE`` 才是在测 k 并行加速。

注意：串行路径用父进程默认的多线程 BLAS，worker 里把 OpenBLAS 钉到 1 线程（fork 后继承的
线程池会退化，见 ``driver._k_worker_main``），故两者数值只到 ULP 级一致（测试容差 1e-11）。
"""

import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import run  # noqa: E402  (须在 sys.path 修正后导入；纯示例脚本)
from adm.scf.driver import EigensolverStrategy  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0


def si_input(kmesh):
    """Si 金刚石原胞输入（几何用 Å，契约见 adm.scf.input）。"""
    half = LATTICE_ANGSTROM / 2.0
    return {
        "cell": [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": list(kmesh),
        "cutoff": CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


def measure(kmesh, n_workers, use_symmetry=False):
    """跑一次 SCF，返回 (墙钟秒, 迭代数, 是否收敛)。"""
    start = time.perf_counter()
    result = run(
        si_input(kmesh),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        use_symmetry=use_symmetry,
        n_workers=n_workers,
        eigensolver=EigensolverStrategy.DENSE,
    )
    return time.perf_counter() - start, result["n_iterations"], result["converged"]


def main():
    cpu_count = len(os.sched_getaffinity(0))
    print(f"cpu_count(affinity) = {cpu_count}")
    worker_counts = sorted({1, 4, min(12, cpu_count)})
    for label, kmesh, use_symmetry in (
        ("full 3x3x3 (27 k)", (3, 3, 3), False),
        ("ir-k 3x3x3 (use_symmetry=True)", (3, 3, 3), True),
    ):
        print(f"\n=== {label} ===")
        baseline_seconds = None
        for n_workers in worker_counts:
            seconds, iterations, converged = measure(kmesh, n_workers, use_symmetry)
            if baseline_seconds is None:
                baseline_seconds = seconds
            speedup = baseline_seconds / seconds
            print(
                f"n_workers={n_workers:2d}  total {seconds:7.2f} s"
                f"  iters {iterations:3d}  per-iter {seconds / max(iterations, 1):6.3f} s"
                f"  speedup {speedup:5.2f}x  converged {converged}"
            )


if __name__ == "__main__":
    main()
