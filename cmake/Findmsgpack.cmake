# Findmsgpack：msgpack-cxx 6.1.0 是**纯头文件**库（docs/env/07-msgpack.md）。
# 刻意不走 deb 自带的 msgpack-cxx CMake config target：它无条件 link `Boost::boost`，
# 而本项目要求 `MSGPACK_NO_BOOST`（WSL 环境无 boost 依赖，禁止为序列化引入新库）。
# 因此只探测头文件目录，导出一个带 INTERFACE_COMPILE_DEFINITIONS 的 imported target。
find_path(msgpack_INCLUDE_DIR NAMES msgpack/pack.hpp)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(msgpack DEFAULT_MSG msgpack_INCLUDE_DIR)

if(msgpack_FOUND AND NOT TARGET msgpack::msgpack)
  add_library(msgpack::msgpack INTERFACE IMPORTED)
  set_target_properties(msgpack::msgpack PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${msgpack_INCLUDE_DIR}"
    INTERFACE_COMPILE_DEFINITIONS MSGPACK_NO_BOOST)
endif()

mark_as_advanced(msgpack_INCLUDE_DIR)
