#pragma once

#include <complex>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <vector>

namespace adm {

// ADR-0014 绑定元数据：与 numpy dtype 对应的标量名。
// pybind11 侧真 dtype 由 py::dtype::of<T>() 给出（编译期已知），本函数只用于绑定分派与排查。
template <typename T>
constexpr std::string_view scalar_name() noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return "float64";
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        return "complex128";
    } else {
        // 未登记的标量类型：绑定层必须显式拒绝，不做运行期猜测。
        return "unsupported";
    }
}

// T006（docs/design/type-register.md）：拥有 flat 连续内存的 RAII 资源句柄，纯存储。
// 名字只指称存储、不指称所存物理量（ADR-0009 §3）；shape/stride 不在本类型内——
// 多维解释交给非拥有的 BufferView（T007），二者不聚合（ADR-0013）。
template <typename T>
class Buffer {
public:
    Buffer() noexcept = default;

    // 尺寸在 setup 期定死（type-register Q3：静态尺寸、动态内容），故不提供 resize。
    explicit Buffer(std::size_t count) : storage_(count) {}

    // data() 暴露连续裸指针：Python 侧零拷贝包装（ADR-0014），GPU 后置时换成设备指针。
    T* data() noexcept {
        return storage_.data();
    }
    const T* data() const noexcept {
        return storage_.data();
    }

    std::size_t size() const noexcept {
        return storage_.size();
    }

    static constexpr std::string_view scalar_name() noexcept {
        return adm::scalar_name<T>();
    }

private:
    std::vector<T> storage_;
};

// 具体化符号供 pybind11 绑定与下游 TU 复用（ADR-0014 的标量集：float64 / complex128），
// 抑制各 TU 重复隐式实例化；显式实例化定义在 src/core/buffer.cpp。
extern template class Buffer<double>;
extern template class Buffer<std::complex<double>>;

} // namespace adm
