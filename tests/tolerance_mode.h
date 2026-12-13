#pragma once

// serial / MPI 容差分档（ADR-0050 A1.1②：serial 严格、MPI 放松，禁一刀切）。
//
//   serial 档 = 单进程跑同一个二进制，求和序由代码写死 ⇒ 判据保持严格；**逐位比较仍是 serial
//               档的一种取值**（分档只给 MPI 档开后门，不把逐位语义覆盖掉）。
//   MPI 档   = ctest 的 _mpi2/_mpi4 变体：allreduce 把同一个和拆成不同部分和、按归约树重排相加
//               ⇒ 结果只对到「该量的物理残差量级」，绝对地板必须按量级 × 机器 eps 推导，不能拍。
//
// 档位来源：ctest 的 ENVIRONMENT 注入 ADM_TEST_MPI_MODE=1（tests/CMakeLists.txt 的 _mpi2/_mpi4
// 属性），由 tests/test_main.cpp 在启动时读一次并冻结。ADM_HAS_MPI=OFF 的构建没有 _mpi2/_mpi4
// 变体 ⇒ 档位恒为 serial，行为与分档前一致。
//
// 用法：容差先算成常数再比较，不要在断言里反复调用（每调用一次都做一次开关判定）：
//   const double tol = adm_test::select_tol(1e-13, 1e-11);  // serial 档 1e-13、MPI 档 1e-11
// 需要钉住档位本身时用 mpi_mode()（见 tests/tolerance_mode_test.cpp 的机制自证）。
namespace adm_test {

// 是否处于 MPI（放松）档。
bool mpi_mode();

// 分档常数选择器：serial 档返回 serial_value（严格），MPI 档返回 mpi_value（放松）。
// 两个形参名就是两个档位的语义。跨**构建**差异（如 libxc 由另一份 .so 求值，与 rank 数无关、
// 无归约参与）不属于本机制：那种量两档同值，两个实参写同一个常数。
double select_tol(double serial_value, double mpi_value);

} // namespace adm_test
