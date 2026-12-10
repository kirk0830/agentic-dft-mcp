#include <algorithm>
#include <complex>
#include <cstddef>
#include <optional>
#include <pybind11/stl.h>
#include <span>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/core/buffer_view.h"

#include "array_bridge.h"
#include "bindings.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

// T006 Buffer 的 Python 形态：只暴露存储语义（size / scalar_name / 零拷贝 numpy）。
// 刻意不给 setter、不给多维解释——多维交给 make_view 产出的 numpy 视图（T007 的物化）。
template <typename T>
void expose_buffer(py::module_& scope, const char* class_name, const char* description) {
    using Storage = Buffer<T>;
    py::class_<Storage>(scope, class_name, description)
        .def(py::init<std::size_t>(), py::arg("count") = 0,
             "分配 count 个标量元素（初值为零），尺寸在构造期定死。")
        .def("__len__", [](const Storage& buf) { return buf.size(); })
        .def_property_readonly("size", &Storage::size, "元素个数。")
        .def_property_readonly(
            "dtype", [](const Storage&) { return py::dtype::of<T>(); },
            "numpy dtype（ADR-0014 标量集）。")
        .def_property_readonly(
            "scalar_name", [](const Storage&) { return std::string(Storage::scalar_name()); },
            "标量类型名，供 dtype 分派与排查。")
        .def_property_readonly(
            "numpy", [](py::object self) { return numpy_from_buffer(self.cast<Storage&>(), self); },
            "一维零拷贝 numpy 视图；数组以本 Buffer 对象为 base，存储生命周期与数组绑定。")
        .def("__repr__", [class_name](const Storage& buf) {
            return std::string("<adm.core.") + class_name + " size=" + std::to_string(buf.size()) +
                   ">";
        });
}

// 把 shape/stride（Python 可给 list/tuple）规整为 C++ 侧形态。
// strides 省略时按行主连续推导（复用 buffer_view.h 的 detail::contiguous_stride，不另立规则）。
std::vector<std::size_t> checked_stride(const std::vector<std::size_t>& shape,
                                        const std::optional<std::vector<std::size_t>>& strides) {
    if (strides) {
        if (strides->size() != shape.size()) {
            throw py::value_error("strides 长度必须与 shape 一致");
        }
        return *strides;
    }
    const std::span<const std::size_t> shape_span(shape);
    const auto contiguous = detail::contiguous_stride(shape_span);
    return std::vector<std::size_t>(contiguous.begin(), contiguous.begin() + shape.size());
}

// T007 → numpy 的实际桥接：建视图、做越界校验、再按 ADR-0014 换成 strided 数组。
// 越界视图在 NDEBUG 下会被 detail::build_view 退化成空视图，故必须抢在它之前抛异常，
// 否则用户拿到的是"看似正常但什么都没有"的视图。
template <typename T>
py::array view_array(py::object owner, const std::vector<std::size_t>& shape,
                     const std::vector<std::size_t>& stride, bool read_only) {
    auto& buf = owner.cast<Buffer<T>&>();
    const bool empty = std::find(shape.begin(), shape.end(), std::size_t{0}) != shape.end();
    if (!empty && highest_offset(shape, stride) >= buf.size()) {
        throw py::value_error("视图超出 Buffer 范围");
    }
    const std::span<const std::size_t> shape_span(shape);
    const std::span<const std::size_t> stride_span(stride);
    if (read_only) {
        // 只读路径走 BufferView<const T> 具体化（元素类型加 const），权限落在 numpy writeable 上。
        return numpy_from_view(to_read_only_view(make_view(buf, shape_span, stride_span)), owner,
                               true);
    }
    return numpy_from_view(make_view(buf, shape_span, stride_span), owner, false);
}

void expose_view_bridge(py::module_& scope) {
    // 单一注册、运行期分派标量类型：不用 overload，也不挂 py::keep_alive。
    // pybind11 3.1.0 里 PYBIND11_TRY_NEXT_OVERLOAD 是 (PyObject*)1 的返回值哨兵，
    // process_attributes::postcall 无条件跑，keep_alive<0, N> 会拿它当返回对象解引用
    // （Py_TYPE(1) → SIGSEGV）。lifetime 改由 numpy 的 base 链承担，等价且无此风险。
    scope.def(
        "make_view",
        [](py::object buffer, const std::vector<std::size_t>& shape,
           const std::optional<std::vector<std::size_t>>& strides, bool read_only) -> py::array {
            if (shape.empty() || shape.size() > BUFFER_VIEW_MAX_RANK) {
                throw py::value_error("shape 维数必须在 1 与 BUFFER_VIEW_MAX_RANK 之间");
            }
            const std::vector<std::size_t> stride = checked_stride(shape, strides);
            if (py::isinstance<Buffer<double>>(buffer)) {
                return view_array<double>(buffer, shape, stride, read_only);
            }
            if (py::isinstance<Buffer<std::complex<double>>>(buffer)) {
                return view_array<std::complex<double>>(buffer, shape, stride, read_only);
            }
            throw py::type_error("make_view 的第一个参数必须是 adm.core.BufferFloat64/Complex128");
        },
        py::arg("buffer"), py::arg("shape"), py::arg("strides") = py::none(),
        py::arg("read_only") = false,
        "把 Buffer 解释为给定 shape/stride 的 strided numpy 视图（T007 BufferView "
        "的零拷贝物化）。\n"
        "strides 省略时按行主连续推导，步长单位是**元素**（numpy 侧换算为字节）；\n"
        "read_only=True 时数组 writeable=False。数组以 buffer 对象为 base，存储不会早于数组释放。");
}

} // namespace

void expose_core(py::module_& scope) {
    expose_buffer<double>(scope, "BufferFloat64",
                          "float64 连续存储（T006）。零拷贝 numpy 视图见 numpy 属性。");
    expose_buffer<std::complex<double>>(
        scope, "BufferComplex128", "complex128 连续存储（T006）。零拷贝 numpy 视图见 numpy 属性。");
    expose_view_bridge(scope);
}

} // namespace adm::binding
