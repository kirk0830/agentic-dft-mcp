# FindLAPACK：（ADR-0051 A1.2）LAPACK **由 OpenBLAS 提供**，不再有独立的 lapack 包。
# 本模块刻意**覆盖 CMake 内置 FindLAPACK**（cmake/ 在 CMAKE_MODULE_PATH 上，模块模式优先）：
#   内置模块用 find_library 走默认搜索路径，会绕过 ADR-0049 D2 的排他闸门，可能解析到系统里的
#   另一套 lapack/openblas。这里把 LAPACK 面收进同一个「单一权威根」：只找权威根里的
#   libopenblas（它内含 netlib LAPACK 符号，NO_LAPACK=0），导出惯用的 LAPACK::LAPACK。
#
# ADR-0049 D2：只在单一权威根（conda env 的 <env>/lib；兼容旧伪根 <root>/usr/lib[...]）里搜，
#   NO_DEFAULT_PATH；根缺失由 cmake/AdmDeps.cmake 直接 FATAL_ERROR。
# ADR-0049 D3/D4 + ADR-0051 A1.4：LAPACK 是 abi 档，但实现族从 netlib 换成 OpenBLAS 会改变
#   特征值求解路径的舍入 ⇒ 命中版本必须在 configure 日志可见（逐位 golden 须核）。
# ADR-0049 D5：imported target 只暴露 location，禁 INTERFACE_LINK_LIBRARIES。
include(AdmDeps)
adm_deps_require_root()

find_library(LAPACK_LIBRARY
  NAMES openblas
  PATH_SUFFIXES openblas-pthread openblas
  PATHS ${ADM_DEPS_LIBRARY_DIRS} NO_DEFAULT_PATH)

# 版本来源与 FindOpenBLAS 同：openblas_config.h 的 OPENBLAS_VERSION 宏（openblas.pc 的
# Version 是模板变量）。
set(LAPACK_VERSION "")
find_path(_adm_lapack_openblas_include
  NAMES openblas_config.h
  PATH_SUFFIXES openblas-pthread openblas x86_64-linux-gnu/openblas-pthread
  PATHS ${ADM_DEPS_INCLUDE_DIRS} NO_DEFAULT_PATH)
if(_adm_lapack_openblas_include AND EXISTS "${_adm_lapack_openblas_include}/openblas_config.h")
  file(STRINGS "${_adm_lapack_openblas_include}/openblas_config.h"
       _adm_lapack_openblas_version_line REGEX "^#define OPENBLAS_VERSION")
  if(_adm_lapack_openblas_version_line MATCHES "([0-9]+\\.[0-9]+\\.[0-9]+)")
    set(LAPACK_VERSION "${CMAKE_MATCH_1}")
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(LAPACK REQUIRED_VARS LAPACK_LIBRARY)

if(LAPACK_FOUND)
  adm_deps_report_abi(lapack "LAPACK（由 OpenBLAS 提供）" "${LAPACK_VERSION}"
                      "${LAPACK_LIBRARY}（版本来源 ${_adm_lapack_openblas_include}/openblas_config.h）")
endif()

if(LAPACK_FOUND AND NOT TARGET LAPACK::LAPACK)
  add_library(LAPACK::LAPACK UNKNOWN IMPORTED)
  set_target_properties(LAPACK::LAPACK PROPERTIES
    IMPORTED_LOCATION "${LAPACK_LIBRARY}")
endif()

mark_as_advanced(LAPACK_LIBRARY _adm_lapack_openblas_include)
