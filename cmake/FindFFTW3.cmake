# FindFFTW3：Ubuntu 的 libfftw3-dev 只提供 pkg-config 元数据（fftw3.pc），无 CMake config。
# 里程碑 1 只用双精度（RULES §5），故仅导出 FFTW3::fftw3 与线程库 FFTW3::fftw3_threads；
# float / long double 待需要时再补。
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_FFTW3 QUIET fftw3)
endif()

find_path(FFTW3_INCLUDE_DIR NAMES fftw3.h HINTS ${PC_FFTW3_INCLUDE_DIRS})
find_library(FFTW3_LIBRARY NAMES fftw3 HINTS ${PC_FFTW3_LIBRARY_DIRS})
# 线程库（fftw_init_threads / fftw_plan_with_nthreads）是独立库，libfftw3 本身不含这些符号。
find_library(FFTW3_THREADS_LIBRARY NAMES fftw3_threads HINTS ${PC_FFTW3_LIBRARY_DIRS})

include(FindPackageHandleStandardArgs)
# 线程库纳入 required：缺它就让 configure 显式失败，不做静默串行降级（否则线程配置形同虚设）。
find_package_handle_standard_args(FFTW3 DEFAULT_MSG
  FFTW3_LIBRARY FFTW3_THREADS_LIBRARY FFTW3_INCLUDE_DIR)

if(FFTW3_FOUND AND NOT TARGET FFTW3::fftw3)
  add_library(FFTW3::fftw3 UNKNOWN IMPORTED)
  set_target_properties(FFTW3::fftw3 PROPERTIES
    IMPORTED_LOCATION "${FFTW3_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${FFTW3_INCLUDE_DIR}")
endif()

if(FFTW3_FOUND AND NOT TARGET FFTW3::fftw3_threads)
  add_library(FFTW3::fftw3_threads UNKNOWN IMPORTED)
  set_target_properties(FFTW3::fftw3_threads PROPERTIES
    IMPORTED_LOCATION "${FFTW3_THREADS_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${FFTW3_INCLUDE_DIR}")
endif()

mark_as_advanced(FFTW3_INCLUDE_DIR FFTW3_LIBRARY FFTW3_THREADS_LIBRARY)
