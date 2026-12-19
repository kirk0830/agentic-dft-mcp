// wave-21/E3（ADR-0062 K3）+ wave-22/B1（ADR-0064 D2）：CpuCalculationContext 小盒几何驻留槽
// 生命周期与定尺语义。本文件钉住：prepare_boxes 的槽位定尺/零初始化/整表校验失败保留旧态、
// legacy 四表 + 盒自有格点五表视图可写可见、以及 setup 重建与 clean 随 release_prepared 作废。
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
    const std::vector<std::size_t> offsets = {0U, 2U, 5U};
    const std::vector<std::size_t> grid_offsets = {0U, 4U, 10U};
    context.prepare_boxes(offsets, grid_offsets, 2U);
    ASSERT_TRUE(context.boxes_ready());
    EXPECT_EQ(context.boxes_count(), 2U);
    ASSERT_EQ(context.box_offsets().size(), 3U);
    EXPECT_EQ(context.box_offsets()[2], 5U);
    ASSERT_EQ(context.box_grid_offsets().size(), 3U);
    EXPECT_EQ(context.box_grid_offsets()[2], 10U);

    std::span<double> grid = context.box_grid_indices();
    std::span<double> weights = context.box_quadrature_weights();
    std::span<double> images = context.box_periodic_images();
    std::span<double> mask = context.box_mask();
    ASSERT_EQ(grid.size(), 5U);
    ASSERT_EQ(weights.size(), 5U);
    ASSERT_EQ(mask.size(), 5U);
    ASSERT_EQ(images.size(), 6U);
    for (const double value : grid) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
    for (std::size_t i = 0; i < 5U; ++i) {
        grid[i] = 10.0 + static_cast<double>(i);
        weights[i] = 0.5;
        mask[i] = 1.0 - 0.1 * static_cast<double>(i);
    }
    for (std::size_t i = 0; i < 6U; ++i) {
        images[i] = static_cast<double>(i) - 2.0;
    }
    EXPECT_DOUBLE_EQ(context.box_grid_indices()[4], 14.0);
    EXPECT_DOUBLE_EQ(context.box_periodic_images()[0], -2.0);
    EXPECT_DOUBLE_EQ(context.box_mask()[2], 0.8);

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
    const std::vector<std::size_t> good = {0U, 1U, 3U};
    const std::vector<std::size_t> good_grid = {0U, 2U, 5U};
    context.prepare_boxes(good, good_grid, 1U);
    context.box_grid_indices()[0] = 7.0;
    ASSERT_TRUE(context.boxes_ready());
    const std::vector<std::size_t> short_offsets = {0U};
    EXPECT_THROW(context.prepare_boxes(short_offsets, good_grid, 0U), std::invalid_argument);
    const std::vector<std::size_t> nonzero_head = {1U, 2U};
    EXPECT_THROW(context.prepare_boxes(nonzero_head, good_grid, 0U), std::invalid_argument);
    const std::vector<std::size_t> decreasing = {0U, 3U, 2U};
    EXPECT_THROW(context.prepare_boxes(decreasing, good_grid, 0U), std::invalid_argument);
    // wave-22/B1：盒自有格点 offsets 校验（长度不符 / 首项非 0 / 递减）同样失败保留旧槽。
    const std::vector<std::size_t> short_grid = {0U, 2U};
    EXPECT_THROW(context.prepare_boxes(good, short_grid, 1U), std::invalid_argument);
    const std::vector<std::size_t> grid_nonzero_head = {1U, 2U, 5U};
    EXPECT_THROW(context.prepare_boxes(good, grid_nonzero_head, 1U), std::invalid_argument);
    const std::vector<std::size_t> grid_decreasing = {0U, 5U, 4U};
    EXPECT_THROW(context.prepare_boxes(good, grid_decreasing, 1U), std::invalid_argument);
    // 失败路径保留旧槽位与内容（重入语义干净）。
    EXPECT_TRUE(context.boxes_ready());
    EXPECT_EQ(context.boxes_count(), 2U);
    EXPECT_DOUBLE_EQ(context.box_grid_indices()[0], 7.0);
    EXPECT_EQ(context.box_grid_offsets()[2], 5U);
}

TEST(ContextBoxes, ReprepareReplacesSlotAndSetupCleanInvalidate) {
    adm::CpuCalculationContext context;
    setup_context(context);
    const std::vector<std::size_t> first = {0U, 2U};
    const std::vector<std::size_t> first_grid = {0U, 3U};
    context.prepare_boxes(first, first_grid, 1U);
    context.box_mask()[0] = 0.25;
    context.box_grid_mask()[1] = 0.5;
    const std::vector<std::size_t> second = {0U, 1U, 4U};
    const std::vector<std::size_t> second_grid = {0U, 4U, 9U};
    context.prepare_boxes(second, second_grid, 0U);
    EXPECT_EQ(context.boxes_count(), 2U);
    EXPECT_EQ(context.box_mask().size(), 4U);
    EXPECT_DOUBLE_EQ(context.box_mask()[0], 0.0);  // 新槽位零初始化
    EXPECT_EQ(context.box_periodic_images().size(), 0U);
    EXPECT_EQ(context.box_grid_mask().size(), 9U);
    EXPECT_DOUBLE_EQ(context.box_grid_mask()[1], 0.0);
    EXPECT_EQ(context.box_grid_shape().size(), 6U);

    // 重 setup：几何变即作废（须重 prepare）；同几何 setup 也走 release_prepared 作废。
    setup_context(context);
    EXPECT_FALSE(context.boxes_ready());
    context.prepare_boxes(second, second_grid, 0U);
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

// wave-21/W5（ADR-0063 D2）：小盒通信计划驻留槽（两张 npoint 表；都 mark 后才就绪；随 setup/clean 作废）。
TEST(ContextBoxes, PlanSlotSizesMarksBothFieldsAndInvalidatesWithSetup) {
    adm::CpuCalculationContext context;
    setup_context(context);
    ASSERT_FALSE(context.box_plan_ready());
    const std::vector<std::size_t> offsets = {0U, 2U, 5U};
    const std::vector<std::size_t> grid_offsets = {0U, 4U, 10U};
    context.prepare_boxes(offsets, grid_offsets, 1U);
    ASSERT_EQ(context.box_plan_owner().size(), 5U);
    ASSERT_EQ(context.box_plan_offset().size(), 5U);
    EXPECT_FALSE(context.box_plan_ready());  // 仅定尺未写入：不就绪
    for (std::size_t point = 0; point < 5U; ++point) {
        context.box_plan_owner()[point] = static_cast<double>(point % 2U);
        context.box_plan_offset()[point] = static_cast<double>(point);
    }
    context.mark_box_plan(false);
    EXPECT_FALSE(context.box_plan_ready());  // 只写了 owner 一张：不就绪
    context.mark_box_plan(true);
    EXPECT_TRUE(context.box_plan_ready());
    EXPECT_DOUBLE_EQ(context.box_plan_offset()[4], 4.0);

    // 重新 prepare_boxes（新几何定尺）重置两表就绪位；setup/clean 同样作废。
    context.prepare_boxes(offsets, grid_offsets, 0U);
    EXPECT_FALSE(context.box_plan_ready());
    context.mark_box_plan(false);
    context.mark_box_plan(true);
    ASSERT_TRUE(context.box_plan_ready());
    setup_context(context);
    EXPECT_FALSE(context.box_plan_ready());
    context.prepare_boxes(offsets, grid_offsets, 0U);
    context.mark_box_plan(false);
    context.mark_box_plan(true);
    ASSERT_TRUE(context.box_plan_ready());
    context.clean();
    EXPECT_FALSE(context.box_plan_ready());
}

}  // namespace
