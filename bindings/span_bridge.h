#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <span>
#include <string>
#include <vector>

// ADR-0014 零拷贝 mandate 的**输入方向**：numpy 数组 → std::span。
// array_bridge.h 只做 C++→numpy 输出；本文件补上反向，两边都**绝不复制数据**：dtype 精确
// 匹配 + C 连续是硬条件，不合格一律抛 Python 异常（pybind11 的 array_t 自动转换会静默拷贝，
// 那会让"共享内存"契约在热路径上悄悄失守，故本层不用它做入参）。
// 先例：core.cpp:61-63（NDEBUG 下绑定层必须自己判越界）、array_bridge.h:105-106（不静默产
// 空视图）。
namespace adm::binding {

// 元素 dtype 精确匹配 + C 连续（+ 必须是 numpy 数组，list 一律拒绝以免隐式拷贝）。
inline pybind11::array checked_array(const pybind11::handle& object, const pybind11::dtype& element,
                                     const char* name) {
    if (!pybind11::isinstance<pybind11::array>(object)) {
        throw pybind11::type_error(std::string(name) +
                                   " 必须是 numpy 数组（不接受 list，避免隐式拷贝）");
    }
    pybind11::array array = pybind11::reinterpret_borrow<pybind11::array>(object);
    if (!array.dtype().is(element)) {
        throw pybind11::type_error(std::string(name) + " 的 dtype 与契约不符");
    }
    if ((array.flags() & pybind11::array::c_style) == 0) {
        throw pybind11::value_error(std::string(name) + " 必须是 C 连续（零拷贝契约）");
    }
    return array;
}

inline void require_size(std::size_t actual, std::size_t expected, const char* name) {
    if (actual != expected) {
        throw pybind11::value_error(std::string(name) + " 长度必须为 " + std::to_string(expected) +
                                    "，实际 " + std::to_string(actual));
    }
}

// 一维只读输入：严格 dtype + C 连续 + 精确长度。
template <typename T>
std::span<const T> const_flat_span(const pybind11::handle& object, const char* name,
                                   std::size_t expected) {
    pybind11::array array = checked_array(object, pybind11::dtype::of<T>(), name);
    if (array.ndim() != 1) {
        throw pybind11::value_error(std::string(name) + " 必须是一维数组");
    }
    require_size(static_cast<std::size_t>(array.size()), expected, name);
    return {static_cast<const T*>(array.data()), expected};
}

// 一维 caller-out：额外要求可写（覆盖写契约）。
template <typename T>
std::span<T> mutable_flat_span(const pybind11::handle& object, const char* name,
                               std::size_t expected) {
    pybind11::array array = checked_array(object, pybind11::dtype::of<T>(), name);
    if (!array.writeable()) {
        throw pybind11::value_error(std::string(name) + " 必须可写（caller-out 覆盖写）");
    }
    if (array.ndim() != 1) {
        throw pybind11::value_error(std::string(name) + " 必须是一维数组");
    }
    require_size(static_cast<std::size_t>(array.size()), expected, name);
    return {static_cast<T*>(array.mutable_data()), expected};
}

// 二维只读输入：形状必须等于 (rows, cols)；C 连续 ⇒ 逐行紧凑（ld == cols）。
template <typename T>
std::span<const T> const_matrix_span(const pybind11::handle& object, const char* name,
                                     std::size_t rows, std::size_t cols) {
    pybind11::array array = checked_array(object, pybind11::dtype::of<T>(), name);
    const bool matches = array.ndim() == 2 && static_cast<std::size_t>(array.shape(0)) == rows &&
                         static_cast<std::size_t>(array.shape(1)) == cols;
    if (!matches) {
        throw pybind11::value_error(std::string(name) + " 形状必须为 (" + std::to_string(rows) +
                                    ", " + std::to_string(cols) + ")");
    }
    return {static_cast<const T*>(array.data()), rows * cols};
}

// 二维 caller-out：同形 + 可写。
template <typename T>
std::span<T> mutable_matrix_span(const pybind11::handle& object, const char* name, std::size_t rows,
                                 std::size_t cols) {
    pybind11::array array = checked_array(object, pybind11::dtype::of<T>(), name);
    if (!array.writeable()) {
        throw pybind11::value_error(std::string(name) + " 必须可写（caller-out 覆盖写）");
    }
    const bool matches = array.ndim() == 2 && static_cast<std::size_t>(array.shape(0)) == rows &&
                         static_cast<std::size_t>(array.shape(1)) == cols;
    if (!matches) {
        throw pybind11::value_error(std::string(name) + " 形状必须为 (" + std::to_string(rows) +
                                    ", " + std::to_string(cols) + ")");
    }
    return {static_cast<T*>(array.mutable_data()), rows * cols};
}

// ragged 输入的**指针表** marshalling（list[1-D ndarray] → vector<span<const T>>）：
// 只有 O(nk)/O(nspecies) 的指针搬运，无数据拷贝（forces 每离子步一次，非 Davidson 内环）。
// 各数组的生存期由调用方持有的 Python 容器覆盖本次调用。
template <typename T>
std::vector<std::span<const T>> const_flat_spans(const pybind11::handle& sequence,
                                                 const char* name) {
    if (!pybind11::isinstance<pybind11::list>(sequence) &&
        !pybind11::isinstance<pybind11::tuple>(sequence)) {
        throw pybind11::type_error(std::string(name) + " 必须是 list 或 tuple（逐项 numpy 数组）");
    }
    const pybind11::sequence items = pybind11::reinterpret_borrow<pybind11::sequence>(sequence);
    std::vector<std::span<const T>> spans;
    spans.reserve(static_cast<std::size_t>(items.size()));
    for (const pybind11::handle& item : items) {
        pybind11::array array = checked_array(item, pybind11::dtype::of<T>(), name);
        if (array.ndim() != 1) {
            throw pybind11::value_error(std::string(name) + " 的每一项必须是一维数组");
        }
        spans.push_back(
            {static_cast<const T*>(array.data()), static_cast<std::size_t>(array.size())});
    }
    return spans;
}

// caller-out 小数组（绑定层代调用方预置，非热路径小量 marshalling）：构造即清零。
template <typename T>
pybind11::array_t<T> zeroed_array(std::size_t count) {
    pybind11::array_t<T> result(
        std::vector<pybind11::ssize_t>{static_cast<pybind11::ssize_t>(count)});
    T* values = result.mutable_data();
    for (std::size_t index = 0; index < count; ++index) {
        values[index] = T{};
    }
    return result;
}

template <typename T>
pybind11::array_t<T> zeroed_matrix(std::size_t rows, std::size_t cols) {
    pybind11::array_t<T> result(std::vector<pybind11::ssize_t>{
        static_cast<pybind11::ssize_t>(rows), static_cast<pybind11::ssize_t>(cols)});
    T* values = result.mutable_data();
    for (std::size_t index = 0; index < rows * cols; ++index) {
        values[index] = T{};
    }
    return result;
}

// numpy bool 与 C++ bool 的逐字节同构（输入桥接的尺寸前提，先例 array_bridge.h numpy_dtype）。
static_assert(sizeof(bool) == 1, "numpy bool_ 为 1 字节，输入桥按逐字节解释");

} // namespace adm::binding
