cmake_minimum_required(VERSION 3.28)
project(abacus_kernel VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ADR-0012：里程碑 1 主路径是 CPU MPI；关闭时退化为 serial 构建。
option(ABK_HAS_MPI "启用 MPI 支持（k 点 / 能带 / 实空间分组）" ON)
# ADR-0014：pybind11 零拷贝绑定到 Python（abk-py 环境）。Python 侧 comm 为 serial/mock，
# 故只能与 ABK_HAS_MPI=OFF 组合；构建说明见 bindings/CMakeLists.txt 与 docs/env/06-binding.md。
option(ABK_BUILD_PYTHON "构建 pybind11 扩展 abk._core" OFF)
# ADR-0041 D6：Stage M 双层 compute server（RPC client ↔ SPMD server）的 C++ 服务端 exe。
# 默认 OFF（不进常规构建）；MPI OFF 构建同样产出 serial server（P=1 平凡分支，免 mpirun）。
option(ABK_BUILD_SERVER "构建 Stage M compute server（server/abk_compute_server）" OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# 依赖清单见 ADR-0006 / ADR-0012，安装记录见 docs/env/。
find_package(PkgConfig REQUIRED)
find_package(FFTW3 REQUIRED)
find_package(OpenBLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(libxc REQUIRED)
find_package(Eigen3 REQUIRED)  # 仅作测试 oracle
find_package(GTest REQUIRED)
# ADR-0041 增补 A1：RPC payload codec 走 msgpack（纯头文件，MSGPACK_NO_BOOST）。
# 用自带 Findmsgpack 而非 deb 的 msgpack-cxx config target（后者硬链 Boost::boost）。
find_package(msgpack REQUIRED)
if(ABK_HAS_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()

# 目录即语义（RULES §3）：core→存储/视图，geometry→几何剖分方案，parallel→通讯域/划分/通信，
# pw→平面波索引映射与矩阵自由算符作用，fft→FFT 工作缓冲布局与重分布原语。
# wave-1/03 交付 T001–T007 + 通信 free functions；wave-3/01 交付 slab↔stick 转置。
add_library(abacus_kernel
  src/kernel_info.cpp
  src/core/buffer.cpp
  src/core/buffer_view.cpp
  src/geometry/real_space_partition_scheme.cpp
  src/geometry/reciprocal_space_partition_scheme.cpp
  src/parallel/communication_domain.cpp
  src/parallel/mpi_request.cpp
  src/parallel/comm_ops.cpp
  src/parallel/fft_grid_rank_partition.cpp
  src/pw/planewave_parallel_mapping.cpp
  src/pw/planewave_enumeration.cpp
  src/pw/planewave_layout.cpp
  src/pw/hpsi.cpp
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
  src/scf/linear_algebra.cpp
  src/scf/dense_matrix.cpp
  src/scf/rayleigh_ritz.cpp
  src/scf/davidson.cpp
  src/scf/matrixfree.cpp
  src/scf/stress.cpp
  src/scf/stress_gga.cpp
  src/scf/stress_gga_spin.cpp
  src/scf/ewald.cpp
  src/scf/forces.cpp
  src/rpc/frame.cpp
  src/rpc/codec.cpp)
add_library(abacus_kernel::abacus_kernel ALIAS abacus_kernel)
target_include_directories(abacus_kernel PUBLIC "${PROJECT_SOURCE_DIR}/include")

# RULES §2：告警策略与 CI 一致。
target_compile_options(abacus_kernel PRIVATE -Wall -Wextra -Wpedantic -Werror)

# ADR-0014（可 Python 化）：绑定时本静态库要被链进 Python 扩展（.so），故必须 PIC；
# 纯 C++ 构建不付这份代价。
if(ABK_BUILD_PYTHON)
  set_target_properties(abacus_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_link_libraries(abacus_kernel PUBLIC
  FFTW3::fftw3
  FFTW3::fftw3_threads
  OpenBLAS::OpenBLAS
  LAPACK::LAPACK
  libxc::libxc
  msgpack::msgpack)

if(ABK_HAS_MPI)
  target_compile_definitions(abacus_kernel PUBLIC ABK_HAS_MPI)
  target_link_libraries(abacus_kernel PUBLIC MPI::MPI_CXX)
endif()

enable_testing()
add_subdirectory(tests)

if(ABK_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()

if(ABK_BUILD_SERVER)
  add_subdirectory(server)
endif()
