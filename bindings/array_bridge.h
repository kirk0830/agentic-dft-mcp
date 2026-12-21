#pragma once

#include <complex>
#include <cstddef>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <span>
#include <type_traits>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/core/buffer_view.h"

// ADR-0014：C++ 存储 ↔ numpy 的零拷贝桥。
// 跨语言只传 pointer + shape + stride + dtype + lifetime token（numpy 数组的 base 对象），
// 绝不复制数据；C++ 侧一处改动在 Python 侧立即可见，反之亦然。
//
// lifetime 策略（ADR-0014「Python view 持有 C++ buffer 须 keep_alive / capsule」）：
//   数组.base = 持有内存的 Python 对象（Buffer 实例，或 keep_alive 串到 Buffer 的视图实例）。
//   numpy 数组析构 → base 引用计数归零 → C++ 对象析构 → 内存释放；顺序由引用计数保证，
//   不依赖 Python 侧的删除顺序。
namespace adm::binding {

// 单一元素的 numpy dtype：double → float64、complex<double> → complex128（ADR-0014 的标量集）。
template <typename T>
pybind11::dtype numpy_dtype() {
    return pybind11::dtype::of<std::remove_const_t<T>>();
}

// Buffer（T006，flat 连续）→ 1 维 numpy 数组，零拷贝。
// owner 必须是对应 Buffer 的 Python 对象；它成为数组的 base，保证内存不与数组一起被回收。
template <typename T>
pybind11::array numpy_from_buffer(Buffer<T>& buf, pybind11::handle owner) {
    using Index = pybind11::ssize_t;
    const pybind11::dtype element_dtype = numpy_dtype<T>();
    const auto count = static_cast<Index>(buf.size());
    std::vector<Index> shape{count};
    std::vector<Index> strides{static_cast<Index>(sizeof(T))};
    pybind11::array result(element_dtype, std::move(shape), std::move(strides), buf.data(), owner);
    if (count == 0) {
        // 空 buffer 的 data() 可能是 nullptr，pybind11 此时不复用外部内存、也不设 base；
        // 统一恢复 numpy 默认可写语义，避免空数组成为唯一的只读特例。
        result.attr("setflags")(true);
    }
    return result;
}

// BufferView（T007，strided）→ 多维 numpy 数组，零拷贝。
// stride 在 C++ 侧以**元素**为单位，这里乘 sizeof(T) 换算成 numpy 要求的字节步长。
// T 可为 const 限定版本（BufferView<const double> 等）：只读语义在 Python 侧落到
// numpy 的 writeable 标志，而不是再造一套视图类型。
template <typename T>
pybind11::array numpy_from_view(const BufferView<T>& vw, pybind11::handle owner, bool read_only) {
    using Index = pybind11::ssize_t;
    const pybind11::dtype element_dtype = numpy_dtype<T>();
    if (vw.rank == 0) {
        return pybind11::array(element_dtype, std::vector<Index>{0});
    }
    std::vector<Index> shape;
    std::vector<Index> strides;
    shape.reserve(vw.rank);
    strides.reserve(vw.rank);
    for (std::size_t dim = 0; dim < vw.rank; ++dim) {
        shape.push_back(static_cast<Index>(vw.shape[dim]));
        strides.push_back(static_cast<Index>(vw.stride[dim] * sizeof(std::remove_const_t<T>)));
    }
    pybind11::array result(element_dtype, std::move(shape), std::move(strides), vw.data, owner);
    if (read_only) {
        // setflags(write=False)：numpy 侧唯一的只读表达方式（不再造一套只读视图类型）。
        result.attr("setflags")(false);
    }
    return result;
}

// 连续表（std::vector，如 T003/T005 的索引与计数表）→ 1 维 numpy 视图，零拷贝。
// 供 plain-data 结构体的属性使用；base 传结构体自身的 Python 对象。
// ADR-0072 D5（视图统一只读）：这些表是驻留固定基础设施（布局映射/rank 划分/盒通信计划），
// 递出一律置只读；其内容只由 C++ 构建/重备料改写，Python 写须走显式原语（当前无写入口）。
template <typename T>
pybind11::array numpy_from_vector(std::vector<T>& values, pybind11::handle owner) {
    using Index = pybind11::ssize_t;
    const auto count = static_cast<Index>(values.size());
    std::vector<Index> shape{count};
    std::vector<Index> strides{static_cast<Index>(sizeof(T))};
    pybind11::array result(pybind11::dtype::of<T>(), std::move(shape), std::move(strides),
                           values.data(), owner);
    result.attr("setflags")(false);
    return result;
}

// 可写视图 → 只读视图（元素类型加 const）。用于按 numpy writeable 语义区分读写权限，
// 同时复用 C++ 侧已显式实例化的 BufferView<const T> 具体化符号。
template <typename T>
BufferView<const T> to_read_only_view(const BufferView<T>& vw) noexcept {
    BufferView<const T> frozen;
    frozen.data = vw.data;
    frozen.rank = vw.rank;
    for (std::size_t dim = 0; dim < BUFFER_VIEW_MAX_RANK; ++dim) {
        frozen.shape[dim] = vw.shape[dim];
        frozen.stride[dim] = vw.stride[dim];
    }
    return frozen;
}

// 视图最高元素偏移（元素为单位）：越界视图是调用方 bug，绑定层抛异常而非静默产空视图
// （NDEBUG 下 detail::build_view 会退化为空视图，绑定层必须在调用前自己判断）。
inline std::size_t highest_offset(const std::vector<std::size_t>& shape,
                                  const std::vector<std::size_t>& stride) noexcept {
    std::size_t reach = 0;
    for (std::size_t dim = 0; dim < shape.size(); ++dim) {
        if (shape[dim] > 0) {
            reach += stride[dim] * (shape[dim] - 1);
        }
    }
    return reach;
}

// plain-data 结构体（T003/T005）的连续表成员 → 零拷贝 numpy 视图属性。
// 刻意不提供整体赋值 setter：替换 std::vector 会让先前导出的 numpy 视图指向已释放内存；
// 表的构造由 setup free function 产出（ADR-0013），递出视图按 ADR-0072 D5 置只读
// （numpy writeable 语义见 :func:`numpy_from_vector`）。
template <typename Record, typename T>
void expose_vector_field(pybind11::class_<Record>& wrapper, const char* name,
                         std::vector<T> Record::*member, const char* description) {
    wrapper.def_property_readonly(
        name,
        [member](pybind11::object self) {
            return numpy_from_vector(self.cast<Record&>().*member, self);
        },
        description);
}

} // namespace adm::binding
