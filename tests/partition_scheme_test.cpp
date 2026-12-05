#include <gtest/gtest.h>

#include "abk/geometry/real_space_partition_scheme.h"
#include "abk/geometry/reciprocal_space_partition_scheme.h"

namespace {

constexpr double TWO_PI = 6.283185307179586476925286766559;

TEST(RealSpacePartitionSchemeTest, DefaultsAreUniformAndEmpty) {
    const abk::RealSpacePartitionScheme scheme;
    EXPECT_EQ(scheme.method, abk::RealSpacePartitionMethod::UNIFORM);
    EXPECT_EQ(scheme.ngrid[0], 0U);
    EXPECT_EQ(scheme.ngrid[1], 0U);
    EXPECT_EQ(scheme.ngrid[2], 0U);
    EXPECT_EQ(abk::npt(scheme), 0U);
}

TEST(RealSpacePartitionSchemeTest, CountsGridPointsPerAxis) {
    abk::RealSpacePartitionScheme scheme;
    scheme.ngrid[0] = 4;
    scheme.ngrid[1] = 5;
    scheme.ngrid[2] = 6;
    scheme.lattice[0][0] = 10.0; // 立方晶胞，Bohr
    scheme.lattice[1][1] = 10.0;
    scheme.lattice[2][2] = 10.0;

    EXPECT_EQ(abk::npt(scheme), 120U);
}

TEST(ReciprocalSpacePartitionSchemeTest, AppliesKineticCutoff) {
    // 立方晶胞 a = 10 Bohr → |b| = 2π/10；G = (n,0,0) 的动能为 |G|²/2。
    const double cell = 10.0;
    const double b_cart = TWO_PI / cell;
    abk::ReciprocalSpacePartitionScheme scheme;
    for (std::size_t dim = 0; dim < 3; ++dim) {
        scheme.lattice[dim][dim] = cell;
        scheme.reciprocal_lattice[dim][dim] = b_cart;
    }
    scheme.cutoff = 0.5;

    const double gamma[3] = {0.0, 0.0, 0.0};
    EXPECT_TRUE(abk::is_inside_cutoff(scheme, gamma));

    const double g_cart1[3] = {b_cart, 0.0, 0.0}; // |G|²/2 ≈ 0.197 Hartree < 0.5
    EXPECT_TRUE(abk::is_inside_cutoff(scheme, g_cart1));

    const double g_cart2[3] = {2.0 * b_cart, 0.0, 0.0}; // ≈ 0.789 Hartree > 0.5
    EXPECT_FALSE(abk::is_inside_cutoff(scheme, g_cart2));

    // k 偏移使 |G+k| 变大：G=(b,0,0) 配 k=(b,0,0) 与 2b 同量级，越界。
    const double g_shifted[3] = {b_cart + b_cart, 0.0, 0.0};
    EXPECT_FALSE(abk::is_inside_cutoff(scheme, g_shifted));
}

TEST(ReciprocalSpacePartitionSchemeTest, ZeroCutoffAdmitsOnlyGamma) {
    abk::ReciprocalSpacePartitionScheme scheme;
    const double gamma[3] = {0.0, 0.0, 0.0};
    EXPECT_TRUE(abk::is_inside_cutoff(scheme, gamma));

    const double g_half[3] = {0.1, 0.0, 0.0};
    EXPECT_FALSE(abk::is_inside_cutoff(scheme, g_half));
}

} // namespace
