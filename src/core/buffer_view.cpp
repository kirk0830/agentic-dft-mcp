#include "abk/core/buffer_view.h"

namespace abk {

// 显式实例化：与头文件 extern template 配对，供绑定层（ADR-0014）取到确定的具体化符号。
template struct BufferView<double>;
template struct BufferView<const double>;
template struct BufferView<std::complex<double>>;
template struct BufferView<const std::complex<double>>;

} // namespace abk
