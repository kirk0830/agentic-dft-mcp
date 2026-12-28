cmake_minimum_required(VERSION 3.28)
project(adm_kernel VERSION 0.1.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ADR-0049 D7 + 增补 A1（用户 2026-12-12 裁选项 D）：编译面同源——入库构建面 = 本地构建面。
# 默认 Release（-O3，FMA/向量化与发布构建一致），但**不定义 NDEBUG**：assert 保留 ⇒ 8 个冻结
# 内核里仅被 assert 消费的变量/参数/函数不收 unused-* 诊断（全仓 -Werror），冻结内核零改动。
# 禁 cache-only 抑制：默认值与 -DNDEBUG 的移除都写在入库 CMakeLists 里。
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING
      "构建类型（ADR-0049 D7：显式默认 Release）" FORCE)
endif()
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  string(REPLACE "-DNDEBUG" "" _adm_cxx_flags_release "${CMAKE_CXX_FLAGS_RELEASE}")
  string(STRIP "${_adm_cxx_flags_release}" _adm_cxx_flags_release)
  set(CMAKE_CXX_FLAGS_RELEASE "${_adm_cxx_flags_release}" CACHE STRING
      "Release 编译标记（ADR-0049 D7 增补 A1：-O3 且不定义 NDEBUG）" FORCE)
endif()

# ADR-0012：里程碑 1 主路径是 CPU MPI；关闭时退化为 serial 构建。
option(ADM_HAS_MPI "启用 MPI 支持（k 点 / 能带 / 实空间分组）" ON)
# ADR-0014：pybind11 零拷贝绑定到 Python（abk-py 环境）。Python 侧 comm 为 serial/mock，
# 故只能与 ADM_HAS_MPI=OFF 组合；构建说明见 bindings/CMakeLists.txt 与 docs/env/06-binding.md。
option(ADM_BUILD_PYTHON "构建 pybind11 扩展 adm._core" OFF)
# ADR-0041 D6：Stage M 双层 compute server（RPC client ↔ SPMD server）的 C++ 服务端 exe。
# 默认 OFF（不进常规构建）；MPI OFF 构建同样产出 serial server（P=1 平凡分支，免 mpirun）。
option(ADM_BUILD_SERVER "构建 Stage M compute server（server/adm_compute_server）" OFF)
# ADR-0065（wave-22/B9）：C++ 核级微基准可执行文件 microbench（观测资产，不注册 CTest、不进 CI）。
option(ADM_BUILD_BENCH "构建 C++ 微基准可执行文件 microbench（不注册 CTest；ADR-0065）" OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# ADR-0049 D5（反传染纪律，正式条款）：依赖的获取/版本/搜索收敛在 cmake/Find* + 权威根 + 锁文件，
# 不传染进主库逻辑——自带 Find MODULE 抢先于上游 config（msgpack-cxx 硬链 Boost::boost 是反例）；
# 单包获取不解析依赖闭包；imported target 只暴露必需面（禁 INTERFACE_LINK_LIBRARIES）；
# 前缀隔离见 bindings/CMakeLists.txt（ADR-0051 D7：CMAKE_PREFIX_PATH 只放**C++ 专用 deps env**
# 前缀本身；禁把 Python env（abk-py）/系统前缀整段塞入，否则 FFTW/libxc 会解到另一套库）。
#
# ADR-0049 D2（统一搜索闸门）：先过闸门——依赖根缺失即 FATAL_ERROR，忘 module load 不再
# 静默降级到系统版本。四个自带 Find 模块 + FindLAPACK 随后只在权威根下排他搜索。
include(AdmDeps)
adm_deps_require_root()

# 依赖清单见 ADR-0051（conda-forge hybrid 获取）与 ADR-0012（CPU 优先），安装记录见 docs/env/；
# 版本 pin 的唯一权威是 tools/deps-lock.json（ADR-0051 D2），本文件不重复写版本号。
find_package(PkgConfig REQUIRED)
find_package(FFTW3 REQUIRED)
find_package(OpenBLAS REQUIRED)
# ADR-0051 A1.2：LAPACK 由 OpenBLAS 提供（撤独立 lapack 包）；cmake/FindLAPACK.cmake 覆盖内置
# 模块，把 LAPACK 面收进同一权威根并导出 LAPACK::LAPACK。
find_package(LAPACK REQUIRED)
# ADR-0049 D3：libxc 的 API 兼容下界（7.2）是 find_package VERSION 的唯一表达；
# 精确 pin（7.2.1）由 Findlibxc 在 configure 期断言。
find_package(libxc 7.2 REQUIRED)
find_package(Eigen3 REQUIRED)  # 仅作测试 oracle（record 档，不 pin）
find_package(GTest REQUIRED)   # record 档，不 pin
# RULES §6 混合层级：OpenMP = 主机线程层（编译器运行时 libgomp，非新增依赖包）。
# wave-21/W1 盒求积核按 thread_policy 的 OMP_NUM_THREADS 配额开盒间并行。
find_package(OpenMP REQUIRED COMPONENTS CXX)
# ADR-0041 增补 A1：RPC payload codec 走 msgpack（纯头文件，MSGPACK_NO_BOOST）。
# **MODULE 模式是硬要求**（ADR-0049 D5 §1）：conda-forge 的 msgpack-cxx config target 无条件
# INTERFACE_LINK_LIBRARIES Boost::boost + find_dependency(Boost)，让它在解析路径上就等于把
# Boost 传染进链接行。自带 Findmsgpack 抢先，且其内部断言拒绝任何传递链接依赖。
find_package(msgpack 6.1 REQUIRED MODULE)
if(ADM_HAS_MPI)
  # ADR-0049 D3/D4：MPI_CXX_VERSION 是 MPI **标准**版本（如 3.1），不是实现版本；
  # 要记录 OpenMPI 的 4.1.6 需打开实现版本探测（configure 期多一次 try_run，仅 MPI 构建）。
  set(MPI_DETERMINE_LIBRARY_VERSION ON)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()

# 全部 find_package 完成后统一复核依赖命中路径落根（防混血 CMakeCache 绕过 D2 排他搜索）。
adm_deps_assert_paths_in_root()

# ADR-0049 D3/D4：abi 档依赖（LAPACK / OpenMPI）把命中版本记录到 configure 日志——版本可放宽，
# 但漂移必须可见（FFTW plan/舍入与 OpenMPI 归约序进逐位 golden 族）。libxc/msgpack 的 pin
# 断言已在各自 Find 模块内完成，不符即 FATAL_ERROR；LAPACK 的版本记录在
# cmake/FindLAPACK.cmake（实现族 = OpenBLAS，ADR-0051 A1.2/A1.4）。
if(ADM_HAS_MPI)
  set(_adm_openmpi_version "${MPI_CXX_LIBRARY_VERSION_STRING}")
  if(_adm_openmpi_version MATCHES "([0-9]+\\.[0-9]+\\.[0-9]+)")
    set(_adm_openmpi_version "${CMAKE_MATCH_1}")
  else()
    set(_adm_openmpi_version "未知（仅得 MPI 标准版本 ${MPI_CXX_VERSION}）")
  endif()
  adm_deps_report_abi(openmpi "OpenMPI" "${_adm_openmpi_version}" "${MPI_CXX_LIBRARIES}")
endif()

# 目录即语义（RULES §3）：core→存储/视图，geometry→几何剖分方案，parallel→通讯域/划分/通信，
# pw→平面波索引映射与矩阵自由算符作用，fft→FFT 工作缓冲布局与重分布原语。
# wave-1/03 交付 T001–T007 + 通信 free functions；wave-3/01 交付 slab↔stick 转置。
add_library(adm_kernel
  src/kernel_info.cpp
  src/core/buffer.cpp
  src/core/buffer_view.cpp
  src/geometry/real_space_partition_scheme.cpp
  src/geometry/reciprocal_space_partition_scheme.cpp
  src/parallel/communication_domain.cpp
  src/parallel/mpi_request.cpp
  src/parallel/comm_ops.cpp
  src/parallel/fft_grid_rank_partition.cpp
  src/parallel/box_exchange.cpp
  src/pw/planewave_parallel_mapping.cpp
  src/pw/planewave_enumeration.cpp
  src/pw/planewave_layout.cpp
  src/pw/hpsi.cpp
  src/pw/box_quadrature.cpp
  src/pw/box_cache.cpp
  src/pw/box_fft.cpp
  src/pw/box_spectral.cpp
  src/pw/grid_interpolate.cpp
  src/pw/spectral_sum.cpp
  src/fft/fft_transpose.cpp
  src/fft/fft_kernel.cpp
  src/fft/fft_threads.cpp
  src/binding/cpu_calculation_context.cpp
  src/binding/context_kernels.cpp
  src/scf/rho.cpp
  src/scf/potential.cpp
  src/scf/gga.cpp
  src/scf/structure_factor.cpp
  src/scf/bessel.cpp
  src/scf/kb.cpp
  src/scf/spherical_harmonic.cpp
  src/scf/hartree_multipole.cpp
  src/scf/pwproj.cpp
  src/scf/linear_algebra.cpp
  src/scf/dense_matrix.cpp
  src/scf/rayleigh_ritz.cpp
  src/scf/davidson.cpp
  src/scf/matrixfree.cpp
  src/scf/box_hamiltonian.cpp
  src/scf/box_force.cpp
  src/scf/quadratic_contract.cpp
  src/scf/stress.cpp
  src/scf/stress_gga.cpp
  src/scf/stress_gga_spin.cpp
  src/scf/ewald.cpp
  src/scf/forces.cpp
  src/math/cubic_spline.cpp
  src/rpc/frame.cpp
  src/rpc/codec.cpp)
add_library(adm_kernel::adm_kernel ALIAS adm_kernel)
target_include_directories(adm_kernel PUBLIC "${PROJECT_SOURCE_DIR}/include")

# RULES §2：告警策略与 CI 一致（-Wall -Wextra -Wpedantic -Werror）。
# ADR-0049 D7（编译面同源）：入库构建面 = 本地构建面——禁用只在 CMakeCache 里生效的 -Wno-*
# 抑制（BL-release-strict-build「压制警告≠修复」）；遇到 unused-*/mismatched-new-delete 诊断
# 时修代码而非消音。默认已落到 Release（文件头，-O3 且不定义 NDEBUG）：assert 保留使冻结内核
# 中仅被 assert 消费的变量/参数/函数不触发 unused-*；测试探针的 mismatched-new-delete 由
# tests/allocation_probe.cpp 独立 TU 修真（非抑制）。
target_compile_options(adm_kernel PRIVATE -Wall -Wextra -Wpedantic -Werror)

# ADR-0014（可 Python 化）：绑定时本静态库要被链进 Python 扩展（.so），故必须 PIC；
# 纯 C++ 构建不付这份代价。
if(ADM_BUILD_PYTHON)
  set_target_properties(adm_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# ADR-0049 D5 §3：四个自带 imported target 只暴露 location + include（msgpack 另加
# MSGPACK_NO_BOOST 宏），禁 INTERFACE_LINK_LIBRARIES 传递耦合；这里只列内核真正消费的面。
target_link_libraries(adm_kernel PUBLIC
  FFTW3::fftw3
  FFTW3::fftw3_threads
  OpenBLAS::OpenBLAS
  LAPACK::LAPACK
  libxc::libxc
  msgpack::msgpack)

# PRIVATE：-fopenmp 只作用于内核 TU（omp pragma 只在 src/pw/box_quadrature.cpp、
# src/pw/grid_interpolate.cpp 与 src/pw/spectral_sum.cpp 三处热点核）；静态库的链接依赖
# （libgomp）仍随 $<LINK_ONLY> 传给消费者。
target_link_libraries(adm_kernel PRIVATE OpenMP::OpenMP_CXX)

if(ADM_HAS_MPI)
  target_compile_definitions(adm_kernel PUBLIC ADM_HAS_MPI)
  target_link_libraries(adm_kernel PUBLIC MPI::MPI_CXX)
endif()

enable_testing()
add_subdirectory(tests)

if(ADM_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()

if(ADM_BUILD_SERVER)
  add_subdirectory(server)
endif()

if(ADM_BUILD_BENCH)
  add_subdirectory(bench)
endif()
