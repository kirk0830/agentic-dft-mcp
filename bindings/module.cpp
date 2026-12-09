#include <pybind11/pybind11.h>
#include <string>

#include "abk/kernel_info.h"

#include "bindings.h"

namespace py = pybind11;

// 扩展模块 `abk._core`（ADR-0014）：Python 面的唯一二进制入口。
// 子模块 abk.core / abk.geometry / abk.parallel / abk.pw 在此创建一次，由 python/abk/__init__.py
// 注册进 sys.modules，从而 `import abk.core` 与内核 src/core 语义一一对应。
PYBIND11_MODULE(_core, scope) {
    scope.doc() = "abacus-kernel 核心类型的零拷贝 Python 绑定（ADR-0014）。";
    scope.attr("kernel_name") = std::string(abk::kernel_name());

    // 子模块对象必须在 C++ 侧持有（def_submodule 返回值即 module_），注册函数按层分开。
    py::module_ core = scope.def_submodule("core", "存储与视图：T006 Buffer / T007 BufferView。");
    py::module_ geometry =
        scope.def_submodule("geometry", "几何剖分方案：T001 实空间 / T002 倒空间截断。");
    py::module_ parallel = scope.def_submodule(
        "parallel", "并行层：T004 通讯域 / T005 FFT 网格划分 / T008 请求句柄。");
    py::module_ pw = scope.def_submodule("pw", "平面波索引映射：T003 每 k 点已枚举索引集。");
    py::module_ binding = scope.def_submodule(
        "binding", "驻留 scope 与热点核原语：T010 CpuCalculationContext（threads 轨）。");

    abk::binding::expose_core(core);
    abk::binding::expose_geometry(geometry);
    abk::binding::expose_parallel(parallel);
    abk::binding::expose_pw(pw);
    abk::binding::expose_binding(binding);
}
