#include <gtest/gtest.h>

#ifdef ABK_HAS_MPI
#include <mpi.h>
#endif

// 本仓库统一测试入口：MPI 构建下先 MPI_Init（CommunicationDomain 的前置条件），
// 全部用例跑完再 MPI_Finalize（句柄析构必须早于它，故不放在全局对象里）。
int main(int argc, char** argv) {
#ifdef ABK_HAS_MPI
    MPI_Init(&argc, &argv);
#endif
    ::testing::InitGoogleTest(&argc, argv);
    const int status = RUN_ALL_TESTS();
#ifdef ABK_HAS_MPI
    MPI_Finalize();
#endif
    return status;
}
