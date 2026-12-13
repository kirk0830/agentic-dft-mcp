#include <cstdlib>
#include <gtest/gtest.h>
#include <string>

#ifdef ADM_HAS_MPI
#include <mpi.h>
#endif

#include "tolerance_mode.h"

namespace adm_test {
namespace {

// 档位：main 启动时按 ADM_TEST_MPI_MODE 定值一次，此后只读（无中途变化、无并发写）。
bool g_mpi_mode = false;

// ADM_TEST_MPI_MODE 由 ctest 的 _mpi2/_mpi4 ENVIRONMENT 注入（tests/CMakeLists.txt）；
// 缺省（serial 变体、或 ADM_HAS_MPI=OFF 的构建里根本没有多 rank 变体）= 0。
void initialize_from_environment() {
    const char* value = std::getenv("ADM_TEST_MPI_MODE");
    g_mpi_mode = value != nullptr && std::string(value) == "1";
}

} // namespace

bool mpi_mode() {
    return g_mpi_mode;
}

double select_tol(double serial_value, double mpi_value) {
    return g_mpi_mode ? mpi_value : serial_value;
}

} // namespace adm_test

// 本仓库统一测试入口：MPI 构建下先 MPI_Init（CommunicationDomain 的前置条件），
// 全部用例跑完再 MPI_Finalize（句柄析构必须早于它，故不放在全局对象里）。
int main(int argc, char** argv) {
#ifdef ADM_HAS_MPI
    MPI_Init(&argc, &argv);
#endif
    // 容差分档开关：在跑任何用例前冻结（tests/tolerance_mode.h）。
    adm_test::initialize_from_environment();
    ::testing::InitGoogleTest(&argc, argv);
    const int status = RUN_ALL_TESTS();
#ifdef ADM_HAS_MPI
    MPI_Finalize();
#endif
    return status;
}
