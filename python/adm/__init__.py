"""adm —— agentic-dft-mcp 的 Python 面（ADR-0014：PySCF 样板 + pybind11 共享内存）。

子模块与内核语义目录一一映射（ADR-0014 / ADR-0017）：

    adm.core      ← include/adm/core      T006 Buffer（拥有）与 T007 BufferView（非拥有）
    adm.geometry  ← include/adm/geometry  T001 实空间 / T002 倒空间剖分方案
    adm.parallel  ← include/adm/parallel  T004 通讯域 / T005 FFT 网格划分 / T008 请求句柄
    adm.pw        ← include/adm/pw        T003 每 k 点平面波索引映射
    adm.binding   ← include/adm/binding   T010 驻留 scope + T3 热点核原语（ADR-0039）

跨语言只传 pointer + shape + stride + dtype + lifetime token，不复制数据：C++ 侧分配的内存
即 numpy 数组的内存，改动双向可见（ADR-0014）。

二进制部分只有 `_core` 扩展，由 CMake 目标 `_core` 构建到本目录（源码树内 *.so 已被忽略）：

    cmake -S . -B build-py -DADM_HAS_MPI=OFF -DADM_BUILD_PYTHON=ON -G Ninja
    cmake --build build-py

本模块不含 io（UPF 解析见 python/adm/io），也不含算法 kernel。

`_core` 是**可选**的（ADR-0017 Python-first）：扩展未构建时纯 Python 子模块（如 adm.io）
照常可导入，只有访问 adm.core/geometry/parallel/pw/kernel_name 才报 ImportError。
"""

import sys as _sys

# ADR-0017：扩展是可选加速面，不在包导入期硬依赖，否则未构建 _core 时连 adm.io 都导不进来。
try:
    from . import _core
except ImportError as _import_failure:  # 典型原因：未构建扩展，或与解释器 ABI 不匹配
    _core = None
    _core_import_failure = _import_failure
else:
    _core_import_failure = None

_BUILD_HINT = (
    "cmake -S . -B build-py -DADM_HAS_MPI=OFF -DADM_BUILD_PYTHON=ON -G Ninja && "
    "cmake --build build-py"
)

if _core is not None:
    core = _core.core
    geometry = _core.geometry
    parallel = _core.parallel
    pw = _core.pw
    binding = _core.binding

    # 扩展模块本身叫 adm._core，子模块由 C++ 侧 def_submodule 创建；这里把它们登记进
    # sys.modules，`import adm.core` 才按包语义解析（ADR-0014 的"语义目录映射子模块"）。
    for _submodule_name, _submodule in (
        ("core", core),
        ("geometry", geometry),
        ("parallel", parallel),
        ("pw", pw),
        ("binding", binding),
    ):
        _sys.modules[f"{__name__}.{_submodule_name}"] = _submodule
    del _submodule_name, _submodule

    kernel_name = _core.kernel_name

    __all__ = ["core", "geometry", "parallel", "pw", "binding", "kernel_name"]
else:
    __all__ = []

    def __getattr__(name):
        """扩展缺失时给出可执行的修复提示，而不是含糊的 AttributeError。"""
        if name in ("core", "geometry", "parallel", "pw", "binding", "kernel_name"):
            raise ImportError(
                f"adm.{name} 需要 C++ 扩展 adm._core，但它没有加载成功（{_core_import_failure}）。"
                f"构建方式：{_BUILD_HINT}"
            ) from _core_import_failure
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
