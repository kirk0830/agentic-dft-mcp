// wave-21/E3（ADR-0062 K3）+ wave-22/B1（ADR-0064 D2）：CpuCalculationContext 小盒几何驻留槽
// 生命周期与定尺语义。本文件钉住：prepare_boxes 的槽位定尺/零初始化/整表校验失败保留旧态、
// 盒自有格点五表视图可写可见、以及 setup 重建与 clean 随 release_prepared 作废。
// 〔wave-22/B5-del（ADR-0064 D6.5）：旧全局子集几何四表与旧盒通信计划两表的用例随其退役删去。〕
#include <cstddef>
#include <gtest/gtest.h>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"

namespace {

void setup_context(adm::CpuCalculationContext& context) {
    context.init(1);
    std::vector<double> lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    context.setup(lattice, 1.0, k_cart);
}

TEST(ContextBoxes, PrepareSizesZeroInitialisesAndViewsAreWritable) {
    adm::CpuCalculationContext context;
    setup_context(context);
    ASSERT_FALSE(context.boxes_ready());
    const std::vector<std::size_t> grid_offsets = {0U, 4U, 10U};
    context.prepare_boxes(grid_offsets);
    ASSERT_TRUE(context.boxes_ready());
    EXPECT_EQ(context.boxes_count(), 2U);
    ASSERT_EQ(context.box_grid_offsets().size(), 3U);
    EXPECT_EQ(context.box_grid_offsets()[2], 10U);

    // wave-22/B1：盒自有格点五张表按 nbox*3（origin/spacing/shape）与 Σnb（weights/mask）定尺。
    EXPECT_EQ(context.box_grid_origin().size(), 6U);
    EXPECT_EQ(context.box_grid_spacing().size(), 6U);
    EXPECT_EQ(context.box_grid_shape().size(), 6U);
    ASSERT_EQ(context.box_grid_weights().size(), 10U);
    ASSERT_EQ(context.box_grid_mask().size(), 10U);
    for (const double value : context.box_grid_origin()) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
    context.box_grid_origin()[3] = 1.5;
    context.box_grid_spacing()[0] = 0.25;
    context.box_grid_shape()[5] = 6.0;
    context.box_grid_weights()[9] = 0.125;
    context.box_grid_mask()[7] = 0.75;
    EXPECT_DOUBLE_EQ(context.box_grid_origin()[3], 1.5);
    EXPECT_DOUBLE_EQ(context.box_grid_spacing()[0], 0.25);
    EXPECT_DOUBLE_EQ(context.box_grid_shape()[5], 6.0);
    EXPECT_DOUBLE_EQ(context.box_grid_weights()[9], 0.125);
    EXPECT_DOUBLE_EQ(context.box_grid_mask()[7], 0.75);
}

TEST(ContextBoxes, InvalidOffsetsThrowAndPreserveOldSlot) {
    adm::CpuCalculationContext context;
    setup_context(context);
    const std::vector<std::size_t> good_grid = {0U, 2U, 5U};
    context.prepare_boxes(good_grid);
    context.box_grid_mask()[0] = 7.0;
    ASSERT_TRUE(context.boxes_ready());
    const std::vector<std::size_t> short_grid = {0U};
    EXPECT_THROW(context.prepare_boxes(short_grid), std::invalid_argument);
    const std::vector<std::size_t> grid_nonzero_head = {1U, 2U, 5U};
    EXPECT_THROW(context.prepare_boxes(grid_nonzero_head), std::invalid_argument);
    const std::vector<std::size_t> grid_decreasing = {0U, 5U, 4U};
    EXPECT_THROW(context.prepare_boxes(grid_decreasing), std::invalid_argument);
    // 失败路径保留旧槽位与内容（重入语义干净）。
    EXPECT_TRUE(context.boxes_ready());
    EXPECT_EQ(context.boxes_count(), 2U);
    EXPECT_DOUBLE_EQ(context.box_grid_mask()[0], 7.0);
    EXPECT_EQ(context.box_grid_offsets()[2], 5U);
}

TEST(ContextBoxes, ReprepareReplacesSlotAndSetupCleanInvalidate) {
    adm::CpuCalculationContext context;
    setup_context(context);
    const std::vector<std::size_t> first_grid = {0U, 3U};
    context.prepare_boxes(first_grid);
    context.box_grid_mask()[1] = 0.5;
    const std::vector<std::size_t> second_grid = {0U, 4U, 9U};
    context.prepare_boxes(second_grid);
    EXPECT_EQ(context.boxes_count(), 2U);
    EXPECT_EQ(context.box_grid_mask().size(), 9U);
    EXPECT_DOUBLE_EQ(context.box_grid_mask()[1], 0.0);
    EXPECT_EQ(context.box_grid_shape().size(), 6U);

    // 重 setup：几何变即作废（须重 prepare）；同几何 setup 也走 release_prepared 作废。
    setup_context(context);
    EXPECT_FALSE(context.boxes_ready());
    context.prepare_boxes(second_grid);
    ASSERT_TRUE(context.boxes_ready());

    // clean：槽位随 release_prepared 作废。
    context.clean();
    EXPECT_FALSE(context.boxes_ready());
    EXPECT_EQ(context.boxes_count(), 0U);
}

// wave-21/E4（ADR-0062 K2）：球格点求积表驻留槽（prepare_box_spherical）定尺/校验/作废语义。
TEST(ContextBoxes, SphericalSlotCopyValidatesAndInvalidatesWithSetup) {
    adm::CpuCalculationContext context;
    setup_context(context);
    ASSERT_FALSE(context.box_spherical_ready());
    const std::vector<double> points = {0.0, 0.0, 1.0, 0.0, 0.0, -1.0};
    const std::vector<double> weights = {4.0, 4.0};
    context.prepare_box_spherical(points, weights);
    ASSERT_TRUE(context.box_spherical_ready());
    ASSERT_EQ(context.box_spherical_points().size(), 6U);
    ASSERT_EQ(context.box_spherical_weights().size(), 2U);
    EXPECT_DOUBLE_EQ(context.box_spherical_points()[5], -1.0);
    EXPECT_DOUBLE_EQ(context.box_spherical_weights()[1], 4.0);

    // 非法入参显式拒（points 非 3 的倍数 / 权重长度不符 / 空表）且保留旧槽位。
    const std::vector<double> odd_points = {1.0, 2.0, 3.0, 4.0};
    EXPECT_THROW(context.prepare_box_spherical(odd_points, weights), std::invalid_argument);
    const std::vector<double> short_weights = {1.0};
    EXPECT_THROW(context.prepare_box_spherical(points, short_weights), std::invalid_argument);
    const std::vector<double> empty;
    EXPECT_THROW(context.prepare_box_spherical(empty, empty), std::invalid_argument);
    EXPECT_TRUE(context.box_spherical_ready());
    EXPECT_DOUBLE_EQ(context.box_spherical_weights()[0], 4.0);

    // 重 setup / clean 随 release_prepared 作废（须重下推）。
    setup_context(context);
    EXPECT_FALSE(context.box_spherical_ready());
    context.prepare_box_spherical(points, weights);
    ASSERT_TRUE(context.box_spherical_ready());
    context.clean();
    EXPECT_FALSE(context.box_spherical_ready());
}

}  // namespace
