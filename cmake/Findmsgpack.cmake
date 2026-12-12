# Findmsgpack：msgpack-cxx 6.1.0（conda-forge, TUNA）是**纯头文件**库。
# 刻意不走上游的 CMake config target（conda-forge 的 lib/cmake/msgpack-cxx 无条件
# INTERFACE_LINK_LIBRARIES `Boost::boost` 且 find_dependency(Boost REQUIRED)），
# 本项目要求 `MSGPACK_NO_BOOST`（禁止为序列化引入 boost 依赖）。
# 因此只探测头文件目录，导出一个带 INTERFACE_COMPILE_DEFINITIONS 的 imported target。
#
# ADR-0049 D5 §1：本模块是 **load-bearing 反传染阀门**——不得删、不得改用 msgpack-cxx
#   的上游 config（走上游 config 会硬链 Boost::boost）；根 CMakeLists 用
#   `find_package(msgpack ... MODULE)` 显式钉死 MODULE 模式，让 conda 前缀里的
#   msgpack-cxx-config.cmake 永不参与解析。下面还有一道运行时断言：若 imported target 长出
#   传递链接依赖（config target 传染的特征），configure 直接失败而不是把 Boost 带进链接行。
# ADR-0049 D2：只在单一权威根（conda env 的 <env>/include）里找头文件，NO_DEFAULT_PATH。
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

# D5 阀门断言：本模块导出的 target 只许有 include + 编译宏，出现 INTERFACE_LINK_LIBRARIES
# 即说明解析落在了上游 config（Boost::boost 传染）——响亮失败，不做静默放行。
if(msgpack_FOUND)
  get_target_property(_adm_msgpack_link_interface msgpack::msgpack INTERFACE_LINK_LIBRARIES)
  if(_adm_msgpack_link_interface)
    message(FATAL_ERROR
      "msgpack::msgpack 带上了传递链接依赖：${_adm_msgpack_link_interface}\n"
      "这是 msgpack-cxx 上游 config target（硬链 Boost::boost）的传染特征（ADR-0049 D5 §1/§3）。\n"
      "请确认根 CMakeLists 用 find_package(msgpack ... MODULE)，且自带 Findmsgpack 在\n"
      "CMAKE_MODULE_PATH 上先于任何 config 包。禁为序列化引入 Boost。")
  endif()
endif()

mark_as_advanced(msgpack_INCLUDE_DIR)
