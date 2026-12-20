# ADM_BUILD_BENCH（ADR-0065，wave-22/B9）：C++ 核级微基准可执行文件 microbench。
# **不注册 CTest**（只报告不设门；ADR-0065 D1）——本目录禁止 add_test。
# 依赖既有核库 adm_kernel + OpenMP（仅用于读 omp_get_max_threads 写进报告）；无第三方基准库。
execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  OUTPUT_VARIABLE _adm_bench_commit
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(NOT _adm_bench_commit)
  set(_adm_bench_commit "unknown")
endif()

add_executable(microbench microbench_main.cpp)
target_link_libraries(microbench PRIVATE adm_kernel::adm_kernel OpenMP::OpenMP_CXX)
target_compile_options(microbench PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_compile_definitions(microbench PRIVATE ADM_BENCH_COMMIT="${_adm_bench_commit}")
