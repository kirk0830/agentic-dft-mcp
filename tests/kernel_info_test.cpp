#include <gtest/gtest.h>

#include "adm/kernel_info.h"

namespace {

TEST(KernelInfoTest, ReportsProjectName) {
    EXPECT_EQ(adm::kernel_name(), "abacus-kernel");
}

} // namespace
