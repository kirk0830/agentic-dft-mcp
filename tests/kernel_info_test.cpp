#include <gtest/gtest.h>

#include "abk/kernel_info.h"

namespace {

TEST(KernelInfoTest, ReportsProjectName) {
    EXPECT_EQ(abk::kernel_name(), "abacus-kernel");
}

} // namespace
