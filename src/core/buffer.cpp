#include "abk/core/buffer.h"

namespace abk {

// 显式实例化：覆盖 ADR-0014 的标量集（float64 / complex128），与头文件 extern template 配对。
template class Buffer<double>;
template class Buffer<std::complex<double>>;

} // namespace abk
