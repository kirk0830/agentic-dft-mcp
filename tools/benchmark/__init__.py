"""16a-7-T6 benchmark harness 包（C++ 驻留 vs Python 参考，threads 轨）。

模块：:mod:`cases`（负载）、:mod:`timing`（相位计时 monkeypatch）、:mod:`matrix`（三配置独立
子进程）、:mod:`report`（汇总 md/JSON）。本 ``__init__`` 只重导出，不承载逻辑。
"""

from __future__ import annotations

from .cases import CASES, DEFAULT_CASE_ORDER, get, names
from .matrix import CONFIGS, DEFAULT_CONFIG_ORDER, run_config, run_matrix
from .timing import compare, install, measure_fft_kernel, run_multistep, run_oracle, run_reference

__all__ = [
    "CASES",
    "CONFIGS",
    "DEFAULT_CASE_ORDER",
    "DEFAULT_CONFIG_ORDER",
    "compare",
    "get",
    "install",
    "measure_fft_kernel",
    "names",
    "run_config",
    "run_matrix",
    "run_multistep",
    "run_oracle",
    "run_reference",
]
