"""pytest 公共夹具（wave-2/01 pybind11 绑定卡）。

把仓库的 `python/` 放进 sys.path：`abk` 包源码在 `python/abk/`，二进制扩展 `_core` 由 CMake
目标 `_core` 直接构建到同一目录（见 docs/env/06-binding.md）。因此测试不需要 pip install，
也不需要额外设置 PYTHONPATH。

并行（xdist）：本文件**刻意不改线程环境变量**。仓库有一族"逐位 golden"测试
（`test_session/test_reference/test_bitwise_golden.py`、`test_symmetry.test_full_grid_path_unchanged`、
`test_scf/test_gga_forces.test_nspin1_lda_forces_are_bitwise_unchanged`）用 ``repr``/``==``
比对能量到最后一比特，而 BLAS/OMP 线程数会改变归约顺序 ⇒ 把线程钉 1 会让它们在最后 1–2 ulp
上失败（实测 ``-n 12`` + ``OMP_NUM_THREADS=1`` 时 5 条红）。故并行时只加 worker 数，不动线程数。

但本机（12 核 / 19 GB）不钉线程的 ``-n 12`` 会过度订阅（12 worker × 12 BLAS 线程 = 144 线程抢 12 核）：
实测 27 min（比串行 12 min06s 还慢）+ 2 次 ``node down: Not properly terminated`` + 连带 3 条重数值测试红
（单独串行复跑 3 passed，属资源竞争 artifact，非回归）。⇒ 可靠路径是串行 —— 日常快跑
``pytest tests/python -m "not slow"``（185 s）+ 全量门禁串行 ``pytest tests/python``（12 min）；
要并行请用 modest worker 数（如 ``-n 4``），甜点未实测（pending）。实测数字汇总见
docs/env/05-python.md §7.5，命令见 docs/GUIDE.md §4。
"""

import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
