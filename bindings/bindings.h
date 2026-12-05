#pragma once

#include <pybind11/pybind11.h>

// ADR-0014：语义目录 → Python 子模块一一映射（src/<layer>/ ↔ abk.<layer>）。
// 每个 layer 一个注册入口，由 module.cpp 在创建子模块后调用；绑定代码按 layer 分文件，
// 与内核目录同构，避免一个巨型绑定 TU（不引入绑定层的 god object）。
namespace abk::binding {

void expose_core(pybind11::module_& scope);
void expose_geometry(pybind11::module_& scope);
void expose_parallel(pybind11::module_& scope);
void expose_pw(pybind11::module_& scope);

} // namespace abk::binding
