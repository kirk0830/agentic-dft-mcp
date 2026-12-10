#pragma once

#include <string_view>

namespace adm {

// 骨架期标识，唯一用途是让构建产物、测试链路与静态检查在核心类型落地前可被验证。
std::string_view kernel_name() noexcept;

} // namespace adm
