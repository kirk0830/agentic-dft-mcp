#include <pybind11/pybind11.h>
#include <string>

#include "adm/kernel_info.h"

#include "bindings.h"

namespace py = pybind11;

// 扩展模块 `adm._core`（ADR-0014）：Python 面的唯一二进制入口。
// 子模块 adm.core / adm.geometry / adm.parallel / adm.pw 在此创建一次，由 python/adm/__init__.py
// 注册进 sys.modules，从而 `import adm.core` 与内核 src/core 语义一一对应。
PYBIND11_MODULE(_core, scope) {
    scope.doc() = "adm 核心类型的零拷贝 Python 绑定（ADR-0014）。";
    scope.attr("kernel_name") = std::string(adm::kernel_name());

    // 子模块对象必须在 C++ 侧持有（def_submodule 返回值即 module_），注册函数按层分开。
    py::module_ core = scope.def_submodule("core", "存储与视图：T006 Buffer / T007 BufferView。");
    py::module_ geometry =
        scope.def_submodule("geometry", "几何剖分方案：T001 实空间 / T002 倒空间截断。");
    py::module_ parallel = scope.def_submodule(
        "parallel", "并行层：T004 通讯域 / T005 FFT 网格划分 / T008 请求句柄。");
    py::module_ pw = scope.def_submodule("pw", "平面波索引映射：T003 每 k 点已枚举索引集。");
    py::module_ binding = scope.def_submodule(
        "binding", "驻留 scope 与热点核原语：T010 CpuCalculationContext（threads 轨）。");
    // wave-18/A1：三次样条（ADR-0058 D2）。子模块名取 `spline` 而非 `math`：Python 侧已有
    // 同名包 python/adm/math（纯 Python 适配层），登记进 sys.modules 会互相顶替；且本模块
    // 不在 adm/__init__.py 里登记（`adm.math` 属 Python 包，不是 C++ 子模块）。
    py::module_ spline = scope.def_submodule("spline", "三次样条：1D 标量/向量值 + 3D 张量积。");

    adm::binding::expose_core(core);
    adm::binding::expose_geometry(geometry);
    adm::binding::expose_parallel(parallel);
    adm::binding::expose_pw(pw);
    adm::binding::expose_binding(binding);
    adm::binding::expose_math(spline);
    adm::binding::expose_generic(binding);
    adm::binding::expose_hartree_multipole(binding);
}
