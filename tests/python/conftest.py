"""pytest 公共夹具（wave-2/01 pybind11 绑定卡）。

把仓库的 `python/` 放进 sys.path：`abk` 包源码在 `python/abk/`，二进制扩展 `_core` 由 CMake
目标 `_core` 直接构建到同一目录（见 docs/env/06-binding.md）。因此测试不需要 pip install，
也不需要额外设置 PYTHONPATH。
"""

import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
