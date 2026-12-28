#pragma once

#include <pybind11/pybind11.h>

#include "adm/binding/cpu_calculation_context.h"

// ADR-0014：语义目录 → Python 子模块一一映射（src/<layer>/ ↔ adm.<layer>）。
// 每个 layer 一个注册入口，由 module.cpp 在创建子模块后调用；绑定代码按 layer 分文件，
// 与内核目录同构，避免一个巨型绑定 TU（不引入绑定层的 god object）。
namespace adm::binding {

void expose_core(pybind11::module_& scope);
void expose_geometry(pybind11::module_& scope);
void expose_parallel(pybind11::module_& scope);
void expose_pw(pybind11::module_& scope);
// T4（ADR-0039）：驻留 scope + 9 热点核原语。类定义/生命周期与核方法分两 TU，
// 后者把方法挂到同一 py::class_ 上（避免单文件超长，且与 T2/T3 的实现边界同构）。
void expose_binding(pybind11::module_& scope);
void expose_binding_kernels(pybind11::class_<CpuCalculationContext>& wrapper);
// wave-14/25b-2：通用 ⟨G|f⟩ 投影核（free function，无驻留状态）挂在同一子模块上。
void expose_pwproj(pybind11::module_& scope);
// wave-18/A1：三次样条基础设施（1D + 3D 张量积，ADR-0058 D2）。
void expose_math(pybind11::module_& scope);
// wave-39/W6-3a：去算符语义通用二次型收缩与 G 空间形式因子力/能原语。
void expose_generic(pybind11::module_& scope);
// ADR-0089 增补 B1：Hartree 多极短程求值热点核（free function，无驻留状态）。
void expose_hartree_multipole(pybind11::module_& scope);

} // namespace adm::binding
