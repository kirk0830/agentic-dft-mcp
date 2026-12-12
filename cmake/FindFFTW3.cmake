# FindFFTW3：fftw 3.3.10（conda-forge, TUNA, nompi）提供头文件与 pkg-config 元数据
# （<env>/include/fftw3.h、<env>/lib/pkgconfig/fftw3.pc），本仓库不走其上游 config。
# 里程碑 1 只用双精度（RULES §5），故仅导出 FFTW3::fftw3 与线程库 FFTW3::fftw3_threads；
# float / long double 待需要时再补。
#
# ADR-0049 D2：只在单一权威根（conda env 的 <env>/{include,lib}；兼容旧伪根
#   <root>/usr/{include,lib,lib/x86_64-linux-gnu}）里搜，NO_DEFAULT_PATH；根缺失由
#   cmake/AdmDeps.cmake 直接 FATAL_ERROR。
# ADR-0049 D3/D4：FFTW3 是 abi 档——版本可放宽但漂移必须在 configure 日志可见
#   （FFTW plan/舍入进逐位 golden 族），版本取自权威根里的 fftw3.pc。
# ADR-0049 D5：imported target 只暴露 location + include，禁 INTERFACE_LINK_LIBRARIES。
include(AdmDeps)
adm_deps_require_root()

find_path(FFTW3_INCLUDE_DIR NAMES fftw3.h
          PATHS ${ADM_DEPS_INCLUDE_DIRS} NO_DEFAULT_PATH)
find_library(FFTW3_LIBRARY NAMES fftw3
             PATHS ${ADM_DEPS_LIBRARY_DIRS} NO_DEFAULT_PATH)
# 线程库（fftw_init_threads / fftw_plan_with_nthreads）是独立库，libfftw3 本身不含这些符号。
find_library(FFTW3_THREADS_LIBRARY NAMES fftw3_threads
             PATHS ${ADM_DEPS_LIBRARY_DIRS} NO_DEFAULT_PATH)

adm_deps_read_pc_version(fftw3 FFTW3_VERSION FFTW3_PC_FILE)

include(FindPackageHandleStandardArgs)
# 线程库纳入 required：缺它就让 configure 显式失败，不做静默串行降级（否则线程配置形同虚设）。
find_package_handle_standard_args(FFTW3
  REQUIRED_VARS FFTW3_LIBRARY FFTW3_THREADS_LIBRARY FFTW3_INCLUDE_DIR
  VERSION_VAR FFTW3_VERSION)

if(FFTW3_FOUND)
  adm_deps_report_abi(fftw3 "FFTW3" "${FFTW3_VERSION}"
                      "${FFTW3_LIBRARY}（版本来源 ${FFTW3_PC_FILE}）")
endif()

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

mark_as_advanced(FFTW3_INCLUDE_DIR FFTW3_LIBRARY FFTW3_THREADS_LIBRARY FFTW3_PC_FILE)
