# FindOpenBLAS：Ubuntu 24.04 的 libopenblas-dev 无可移植 CMake config（其配置文件只导出
# 硬编码 /usr 的变量、无 imported target），库落在多架构子目录 openblas-pthread/，
# 故手写查找并导出惯用的 OpenBLAS::OpenBLAS。
find_library(OpenBLAS_LIBRARY
  NAMES openblas
  PATH_SUFFIXES openblas-pthread openblas)

find_path(OpenBLAS_INCLUDE_DIR
  NAMES cblas.h
  PATH_SUFFIXES openblas-pthread openblas x86_64-linux-gnu/openblas-pthread)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OpenBLAS DEFAULT_MSG OpenBLAS_LIBRARY OpenBLAS_INCLUDE_DIR)

if(OpenBLAS_FOUND AND NOT TARGET OpenBLAS::OpenBLAS)
  add_library(OpenBLAS::OpenBLAS UNKNOWN IMPORTED)
  set_target_properties(OpenBLAS::OpenBLAS PROPERTIES
    IMPORTED_LOCATION "${OpenBLAS_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${OpenBLAS_INCLUDE_DIR}")
endif()

mark_as_advanced(OpenBLAS_LIBRARY OpenBLAS_INCLUDE_DIR)
