# FindOpenBLAS：Ubuntu 24.04 的 libopenblas-dev 无可移植 CMake config（其配置文件只导出
# 硬编码 /usr 的变量、无 imported target），库落在多架构子目录 openblas-pthread/，
# 故手写查找并导出惯用的 OpenBLAS::OpenBLAS。
#
# ADR-0049 D2：只在单一权威根（<root>/usr/{include,lib/x86_64-linux-gnu,lib}）里搜，
#   NO_DEFAULT_PATH；根缺失由 cmake/AdmDeps.cmake 直接 FATAL_ERROR。
# ADR-0049 D3/D4：OpenBLAS 是 abi 档——版本可放宽但漂移必须在 configure 日志可见
#   （BLAS 实现/指令集选择影响归约序与逐位 golden），版本取自 openblas_config.h 的
#   OPENBLAS_VERSION 宏。
# ADR-0049 D5：imported target 只暴露 location + include，禁 INTERFACE_LINK_LIBRARIES。
include(AdmDeps)
adm_deps_require_root()

find_library(OpenBLAS_LIBRARY
  NAMES openblas
  PATH_SUFFIXES openblas-pthread openblas
  PATHS ${ADM_DEPS_LIBRARY_DIRS} NO_DEFAULT_PATH)

find_path(OpenBLAS_INCLUDE_DIR
  NAMES cblas.h
  PATH_SUFFIXES openblas-pthread openblas x86_64-linux-gnu/openblas-pthread
  PATHS ${ADM_DEPS_INCLUDE_DIRS} NO_DEFAULT_PATH)

# abi 档版本记录：openblas_config.h 的 `#define OPENBLAS_VERSION " OpenBLAS 0.3.26 "`。
set(OpenBLAS_VERSION "")
set(OpenBLAS_VERSION_HEADER "${OpenBLAS_INCLUDE_DIR}/openblas_config.h")
if(OpenBLAS_INCLUDE_DIR AND EXISTS "${OpenBLAS_VERSION_HEADER}")
  file(STRINGS "${OpenBLAS_VERSION_HEADER}" _adm_openblas_version_line
       REGEX "^#define OPENBLAS_VERSION")
  if(_adm_openblas_version_line MATCHES "([0-9]+\\.[0-9]+\\.[0-9]+)")
    set(OpenBLAS_VERSION "${CMAKE_MATCH_1}")
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OpenBLAS
  REQUIRED_VARS OpenBLAS_LIBRARY OpenBLAS_INCLUDE_DIR)

if(OpenBLAS_FOUND)
  adm_deps_report_abi(openblas "OpenBLAS" "${OpenBLAS_VERSION}"
                      "${OpenBLAS_LIBRARY}（版本来源 ${OpenBLAS_VERSION_HEADER}）")
endif()

if(OpenBLAS_FOUND AND NOT TARGET OpenBLAS::OpenBLAS)
  add_library(OpenBLAS::OpenBLAS UNKNOWN IMPORTED)
  set_target_properties(OpenBLAS::OpenBLAS PROPERTIES
    IMPORTED_LOCATION "${OpenBLAS_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${OpenBLAS_INCLUDE_DIR}")
endif()

mark_as_advanced(OpenBLAS_LIBRARY OpenBLAS_INCLUDE_DIR)
