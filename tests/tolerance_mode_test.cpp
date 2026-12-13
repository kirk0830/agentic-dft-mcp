#include <cstddef>
#include <gtest/gtest.h>
#include <iostream>

#include "adm/parallel/communication_domain.h"

#include "tolerance_mode.h"

// serial / MPI 容差分档（tests/tolerance_mode.h）的机制自证：档位不是"代码里写了就算"，而是在
// 每个 ctest 变体下与**独立观测**（rank 数）逐一对账。
//
// 期望矩阵（ADM_HAS_MPI=ON 的构建；OFF 的构建只有第 1 行）：
//   <本二进制>            nrank=1 → 档位 serial
//   <本二进制>_mpi2       nrank=2 → 档位 MPI
// 若 tests/CMakeLists.txt 里某个变体漏了 ADM_TEST_MPI_MODE=1（或 test_main.cpp 没读 env），
// 对应的变体立刻红；反过来若把变量误注入 serial 变体，第 1 行也红。
namespace {

TEST(ToleranceModeTest, ModeMatchesRankCountOfThisCtestVariant) {
    const adm::CommunicationDomain cd;
    const bool reduced = cd.size() > 1;
    EXPECT_EQ(adm_test::mpi_mode(), reduced)
        << "nrank=" << cd.size()
        << "（档位与 rank 数不符 ⇒ CMake ENVIRONMENT 注入或 env 读取有漏）";
    // 选择器确实取到不同常数（两个分支同一次调用内可见，不是常量折叠）。
    EXPECT_EQ(adm_test::select_tol(1.0, 2.0), reduced ? 2.0 : 1.0) << "nrank=" << cd.size();
    EXPECT_EQ(adm_test::select_tol(1.0, 2.0) == 1.0, !reduced) << "nrank=" << cd.size();
    // 自证记录：ctest -V 的输出里直接可读（serial 变体打 serial、_mpi2/_mpi4 打 mpi）。
    std::cout << "[tolerance-mode] mode=" << (adm_test::mpi_mode() ? "mpi" : "serial")
              << " nrank=" << cd.size() << std::endl;
}

} // namespace
