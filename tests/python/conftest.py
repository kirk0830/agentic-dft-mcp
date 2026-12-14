"""pytest 公共夹具（wave-2/01 pybind11 绑定卡）。

把仓库的 `python/` 放进 sys.path：`adm` 包源码在 `python/adm/`，二进制扩展 `_core` 由 CMake
目标 `_core` 直接构建到同一目录（见 docs/env/06-binding.md）。因此测试不需要 pip install，
也不需要额外设置 PYTHONPATH。

并行（xdist）口径（用户 2026-12-14 裁决：保留并行 + 超订 fail-fast）：
- 依赖环境已统一为**单 OpenBLAS 0.3.26**（abk-py 与 adm-deps 同一 inode；numpy 先 / adm 先
  两种导入序均单映射；默认 12 线程，``OPENBLAS_NUM_THREADS=1`` 时为 1 线程）。
- **保留 xdist 并行**；并行阶段每 worker 默认 1 线程（runner 经 ``ADM_TEST_WORKER_THREADS``
  可调，默认 1），判定口径 ``W × T ≤ ADM_THREAD_BUDGET``（缺省 nproc=12），超限 fail-fast。
- 本文件 ``pytest_configure`` guard 在收集/跑用例前按 ``PYTEST_XDIST_WORKER_COUNT`` ×
  实际线程 env（``resolve_process_blas_threads``）≤ budget 校验；超限抛 ``pytest.UsageError``
  立即非零退出（直接 ``pytest -n`` 也拦得住）。guard **不 import adm / numpy / _core**
  （按文件路径用 ``importlib.util`` 加载纯 stdlib 的 ``python/adm/thread_policy.py``），
  避免 controller 提前建 OpenBLAS 线程池；不改变任何测试语义/fixture。
- 仓库有一族"逐位 golden"测试（`test_session/test_reference/test_bitwise_golden.py`、
  `test_symmetry.test_full_grid_path_unchanged`、
  `test_scf/test_gga_forces.test_nspin1_lda_forces_are_bitwise_unchanged`）用 ``repr``/``==``
  比对能量到最后一比特，而 BLAS 归约序对线程数敏感 ⇒ 把线程钉 1 会让它们在最后 1–2 ulp
  上失败（实测钉线程时 5 条红）。故逐位 golden **仍串行且不钉线程数**（bitwise 模式 /
  runner 的串行阶段不注入线程 env）。

既有实测（本机 12 核 / 19 GB）：不钉线程的 ``-n 12`` 会过度订阅（12 worker × 12 BLAS 线程
= 144 线程抢 12 核）：实测 27 min（比串行 12 min06s 还慢）+ 2 次
``node down: Not properly terminated`` + 连带 3 条重数值测试红（单独串行复跑 3 passed，属资源
竞争 artifact，非回归）。⇒ 并行必须带线程配额（runner 注入三键线程 env + 本 guard 兜底）。
实测数字汇总见 docs/env/05-python.md §7.5，命令见 docs/GUIDE.md §4。
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def _load_thread_policy_guard_module():
    """按文件路径加载纯 stdlib 的 ``thread_policy.py``（不 import ``adm``/numpy/_core）。"""
    policy_path = PYTHON_DIR / "adm" / "thread_policy.py"
    spec = importlib.util.spec_from_file_location("_adm_thread_policy_guard", policy_path)
    if spec is None or spec.loader is None:
        raise pytest.UsageError(f"无法加载线程策略模块：{policy_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_configure(config: pytest.Config) -> None:
    """早期线程超订 fail-fast guard（在收集/跑用例前；不改测试语义/fixture）。"""
    raw_workers = os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")
    try:
        workers = int(raw_workers)
    except (TypeError, ValueError) as error:
        raise pytest.UsageError(
            f"环境变量 PYTEST_XDIST_WORKER_COUNT 非法（收到 {raw_workers!r}），必须为正整数"
        ) from error
    if workers < 1:
        raise pytest.UsageError(
            f"环境变量 PYTEST_XDIST_WORKER_COUNT 非法（收到 {raw_workers!r}），必须为正整数"
        )
    policy = _load_thread_policy_guard_module()
    try:
        policy.assert_no_oversubscription(workers, context="pytest conftest guard")
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
