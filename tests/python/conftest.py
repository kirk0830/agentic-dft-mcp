"""pytest 公共夹具（wave-2/01 pybind11 绑定卡）。

把仓库的 `python/` 放进 sys.path：`abk` 包源码在 `python/abk/`，二进制扩展 `_core` 由 CMake
目标 `_core` 直接构建到同一目录（见 docs/env/06-binding.md）。因此测试不需要 pip install，
也不需要额外设置 PYTHONPATH。

并行（xdist）：本文件**刻意不改线程环境变量**。仓库有一族"逐位 golden"测试
（`test_session/test_reference/test_bitwise_golden.py`、`test_symmetry.test_full_grid_path_unchanged`、
`test_scf/test_gga_forces.test_nspin1_lda_forces_are_bitwise_unchanged`）用 ``repr``/``==``
比对能量到最后一比特，而 BLAS/OMP 线程数会改变归约顺序 ⇒ 把线程钉 1 会让它们在最后 1–2 ulp
上失败（实测 ``-n 12`` + ``OMP_NUM_THREADS=1`` 时 5 条红）。故并行只加 worker 数，不动线程数；
`-n 12 --dist loadscope` 的推荐命令见 docs/GUIDE.md §4。
"""

import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
