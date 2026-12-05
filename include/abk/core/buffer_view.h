#pragma once

#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <span>

#include "abk/core/buffer.h"

namespace abk {

// 4 维足够覆盖系数布局 [k][band][spin][G]（wave-0/01 事实）；再多维应先重新审问本体。
inline constexpr std::size_t BUFFER_VIEW_MAX_RANK = 4;

// T007（docs/design/type-register.md）：非拥有 strided 视图，零方法 plain data。
// - stride 以元素为单位（非字节）：pybind11 绑定时乘 sizeof(T) 得字节 stride（ADR-0014）。
// - 不拥有内存、无 RAII 行为；lifetime 必须短于所引用 Buffer，由调用方/绑定层 keep_alive 保证。
// - 负步长与广播步长不支持（本仓库布局全是正步长；Python 侧切片自行展开）。
template <typename T>
struct BufferView {
    T* data = nullptr;
    std::size_t rank = 0;                          // 有效维数；0 视为空视图
    std::size_t shape[BUFFER_VIEW_MAX_RANK] = {};  // 每维元素数
    std::size_t stride[BUFFER_VIEW_MAX_RANK] = {}; // 每维步长（元素为单位）
};

// 具体化符号供绑定层与下游 TU 复用，抑制重复隐式实例化（定义在 src/core/buffer_view.cpp）。
extern template struct BufferView<double>;
extern template struct BufferView<const double>;
extern template struct BufferView<std::complex<double>>;
extern template struct BufferView<const std::complex<double>>;

namespace detail {

// 行主连续步长（末维 1），供只给 shape 的便捷构造使用。
inline std::array<std::size_t, BUFFER_VIEW_MAX_RANK>
contiguous_stride(std::span<const std::size_t> shape) noexcept {
    assert(shape.size() <= BUFFER_VIEW_MAX_RANK);
    std::array<std::size_t, BUFFER_VIEW_MAX_RANK> stride{};
    std::size_t total = 1;
    for (std::size_t dim = shape.size(); dim > 0; --dim) {
        stride[dim - 1] = total;
        total *= shape[dim - 1];
    }
    return stride;
}

// 组装视图并 debug 校验：维数不超上限、shape/stride 等长、最高元素偏移不越过 buffer。
template <typename T>
BufferView<T> build_view(T* data, std::size_t count, std::span<const std::size_t> shape,
                         std::span<const std::size_t> stride) noexcept {
    assert(shape.size() == stride.size());
    BufferView<T> vw;
    vw.data = data;
    vw.rank = shape.size();
    assert(vw.rank <= BUFFER_VIEW_MAX_RANK);
    std::size_t reach = 0; // 最高元素偏移
    for (std::size_t dim = 0; dim < vw.rank; ++dim) {
        vw.shape[dim] = shape[dim];
        vw.stride[dim] = stride[dim];
        if (shape[dim] > 0) {
            reach += stride[dim] * (shape[dim] - 1);
        }
    }
    // 越界视图是调用方 bug（不变量）：debug 下断言；Release（NDEBUG）下退化为空视图，
    // 保证后续访问不会越界读写，而不是把错误静默传播成 UB。
    if (vw.rank != 0 && reach >= count) {
        assert(false && "BufferView 超出 buffer 范围");
        return BufferView<T>{};
    }
    return vw;
}

} // namespace detail

// 元素总数 = 各维形状之积；rank==0 视为空视图（0 元素）。
template <typename T>
std::size_t view_size(const BufferView<T>& vw) noexcept {
    if (vw.rank == 0) {
        return 0;
    }
    std::size_t total = 1;
    for (std::size_t dim = 0; dim < vw.rank; ++dim) {
        total *= vw.shape[dim];
    }
    return total;
}

// 多维 strided 下标访问：offset = Σ stride[i]*index[i]；维数须与 rank 一致（不变量）。
template <typename T, typename... Index>
T& view_at(BufferView<T> vw, Index... index) noexcept {
    assert(sizeof...(Index) == vw.rank);
    std::size_t offset = 0;
    std::size_t dim = 0;
    ((offset += vw.stride[dim++] * static_cast<std::size_t>(index)), ...);
    return vw.data[offset];
}

// 行主连续视图：步长由 shape 派生。
template <typename T>
BufferView<T> make_view(Buffer<T>& buf, std::span<const std::size_t> shape) noexcept {
    const auto stride = detail::contiguous_stride(shape);
    return detail::build_view(buf.data(), buf.size(), shape,
                              std::span<const std::size_t>(stride.data(), shape.size()));
}

template <typename T>
BufferView<const T> make_view(const Buffer<T>& buf, std::span<const std::size_t> shape) noexcept {
    const auto stride = detail::contiguous_stride(shape);
    return detail::build_view(buf.data(), buf.size(), shape,
                              std::span<const std::size_t>(stride.data(), shape.size()));
}

// 显式 strided 视图（如列切片、转置后的逻辑布局）。
template <typename T>
BufferView<T> make_view(Buffer<T>& buf, std::span<const std::size_t> shape,
                        std::span<const std::size_t> stride) noexcept {
    return detail::build_view(buf.data(), buf.size(), shape, stride);
}

template <typename T>
BufferView<const T> make_view(const Buffer<T>& buf, std::span<const std::size_t> shape,
                              std::span<const std::size_t> stride) noexcept {
    return detail::build_view(buf.data(), buf.size(), shape, stride);
}

} // namespace abk
