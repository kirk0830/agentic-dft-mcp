# ADR-0041 D4/D6：Stage M SPMD compute server（client-owned mpirun 拉起的独立 exe）。
# - 链 MPI-ON 主库（bindings 的 MPI-ON FATAL_ERROR 只约束 pybind 扩展，F6 ⇒ 零 bindings 改动）。
# - MPI OFF 构建同样是合法 server（serial 单 rank），供 P=1 集成测试不必走 mpirun。
add_executable(adm_compute_server
  main.cpp
  socket.cpp
  service_loop.cpp
  dispatch_control.cpp
  dispatch_graph.cpp
  dispatch_hot.cpp
  box_kernels.cpp
  box_hpsi_rpc.cpp
  generic_ops_rpc.cpp
  point_stencil_rpc.cpp
  field_io.cpp)
target_link_libraries(adm_compute_server PRIVATE adm_kernel::adm_kernel)
target_include_directories(adm_compute_server PRIVATE "${PROJECT_SOURCE_DIR}")
# RULES §2：告警策略与 CI 一致。
target_compile_options(adm_compute_server PRIVATE -Wall -Wextra -Wpedantic -Werror)
