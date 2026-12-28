# ADR-0014：Python 面（pybind11 零拷贝绑定）。本目录只做绑定，不含内核语义实现。

# Python 侧 comm 为 serial/mock（ADR-0014），故扩展只从 serial 构建产出：
# MPI 构建下 CommunicationDomain 的默认构造要 MPI_Comm_rank，而 Python 进程没有 MPI_Init。
if(ADM_HAS_MPI)
  message(FATAL_ERROR
    "ADM_BUILD_PYTHON=ON 需要 serial 构建（-DADM_HAS_MPI=OFF）："
    "ADR-0014 规定 Python 侧通讯为 serial/mock，mpi4py 桥接后置。")
endif()

# Python / pybind11 都取自 micromamba 环境 abk-py（docs/env/05-python.md、docs/env/06-binding.md）。
# ADR-0049 D5 §4（前缀隔离，正式条款）：显式只把 pybind11 的 cmake 目录塞进去，不把整个 conda
# 前缀加进 CMAKE_PREFIX_PATH——否则 FFTW/libxc/OpenBLAS 可能被解析到 conda 的另一套库上
# （依赖搜索已由 ADR-0049 D2 闸门排他限定在单一权威根；此处是 Python 侧对应的既有防线）。
if(NOT Python_EXECUTABLE AND DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/bin/python")
  set(Python_EXECUTABLE "$ENV{CONDA_PREFIX}/bin/python" CACHE FILEPATH "Python 解释器（abk-py 环境）")
endif()
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)

if(NOT pybind11_DIR AND DEFINED ENV{CONDA_PREFIX}
   AND EXISTS "$ENV{CONDA_PREFIX}/share/cmake/pybind11")
  set(pybind11_DIR "$ENV{CONDA_PREFIX}/share/cmake/pybind11" CACHE PATH "pybind11 cmake 包目录")
endif()
find_package(pybind11 CONFIG REQUIRED)

# 一个扩展模块、逐 layer 各一个 TU（与 src/<layer>/ 同构）；binding 层拆两 TU：
# 类/生命周期/视图（binding_context.cpp）与 9 原语类方法（binding_kernels.cpp）。
pybind11_add_module(_core
  module.cpp
  core.cpp
  geometry.cpp
  parallel.cpp
  pw.cpp
  binding_context.cpp
  binding_kernels.cpp
  binding_generic.cpp
  math.cpp
  hartree_multipole.cpp)
target_link_libraries(_core PRIVATE adm_kernel::adm_kernel)
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic -Werror)

# 产物直接落到包目录 python/adm/，`import adm` 即可加载（源码树内的 *.so 已被 .gitignore 排除）。
set_target_properties(_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/python/adm")

# pytest 挂在 ctest 下：`ctest` 一并覆盖 Python 侧零拷贝/生命周期回归（RULES §7 测试栈）。
# 口径与 `tools/run_python_tests.sh fast` 对齐（复用其阶段/串行组选择，不在 ctest 语境裸跑全量
# spawn/MPI/GPU 用例）；随后补跑静态的 GPU 面同形测试（在 fast 的串行组内被排除，但无 GPU 依赖），
# 使 ctest 与仓库根双口径都覆盖它。WORKING_DIRECTORY 保证相对路径（build-server/...、
# tests/data/...）与仓库根运行一致。
add_test(NAME python_bindings
         COMMAND bash -c
                 "\"${PROJECT_SOURCE_DIR}/tools/run_python_tests.sh\" fast && \"${Python_EXECUTABLE}\" -m pytest \"${PROJECT_SOURCE_DIR}/tests/python/test_gpu_session/test_gpu_method_surface.py\" -q"
         WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_tests_properties(python_bindings PROPERTIES
  ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/python;ADM_PYTHON=${Python_EXECUTABLE}")
