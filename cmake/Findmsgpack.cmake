# Findmsgpack：msgpack-cxx 6.1.0 是**纯头文件**库（docs/env/07-msgpack.md）。
# 刻意不走 deb 自带的 msgpack-cxx CMake config target：它无条件 link `Boost::boost`，
# 而本项目要求 `MSGPACK_NO_BOOST`（WSL 环境无 boost 依赖，禁止为序列化引入新库）。
# 因此只探测头文件目录，导出一个带 INTERFACE_COMPILE_DEFINITIONS 的 imported target。
#
# ADR-0049 D5 §1：本模块是 **load-bearing 反传染阀门**——不得删、不得改用 msgpack-cxx
#   （走上游 config 会硬链 Boost::boost）；删掉它 find_package(msgpack) 只会响亮失败，
#   不会静默退化成耦合版。
# ADR-0049 D2：只在单一权威根（<root>/usr/include）里找头文件，NO_DEFAULT_PATH。
# ADR-0049 D3：读 version_master.hpp 的 MSGPACK_VERSION_* 宏断言锁文件 pin
#   （header-only 库装错版本编译期不报错、只错行为，断言成本 ~0）。
include(AdmDeps)
adm_deps_require_root()

find_path(msgpack_INCLUDE_DIR NAMES msgpack/pack.hpp
          PATHS ${ADM_DEPS_INCLUDE_DIRS} NO_DEFAULT_PATH)

adm_deps_read_msgpack_version("${msgpack_INCLUDE_DIR}" msgpack_VERSION)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(msgpack
  REQUIRED_VARS msgpack_INCLUDE_DIR
  VERSION_VAR msgpack_VERSION)

if(msgpack_FOUND)
  adm_deps_assert_pin(msgpack_cxx "msgpack-cxx" "${msgpack_VERSION}"
                      "${msgpack_INCLUDE_DIR}/msgpack/version_master.hpp")
endif()

if(msgpack_FOUND AND NOT TARGET msgpack::msgpack)
  add_library(msgpack::msgpack INTERFACE IMPORTED)
  set_target_properties(msgpack::msgpack PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${msgpack_INCLUDE_DIR}"
    INTERFACE_COMPILE_DEFINITIONS MSGPACK_NO_BOOST)
endif()

mark_as_advanced(msgpack_INCLUDE_DIR)
