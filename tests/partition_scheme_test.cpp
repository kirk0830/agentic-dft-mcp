#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <sstream>
#include <string>

#include "abk/geometry/real_space_partition_scheme.h"
#include "abk/geometry/reciprocal_space_partition_scheme.h"

namespace {

constexpr double TWO_PI = 6.283185307179586476925286766559;
constexpr double ABS_TOLERANCE = 1e-12;
constexpr double REL_TOLERANCE = 1e-12;

std::array<double, 23> read_geometry_case(const std::string& name) {
    const std::string fgeometry = std::string(ABK_TEST_DATA_DIR) + "/partition_scheme/geometry.txt";
    std::ifstream stream(fgeometry);
    std::string line;
    std::array<double, 23> values{};
    while (std::getline(stream, line)) {
        std::istringstream tokens(line);
        std::string case_name;
        tokens >> case_name;
        if (case_name != name) {
            continue;
        }
        for (double& value : values) {
            tokens >> value;
        }
        return values;
    }
    ADD_FAILURE() << "missing golden case " << name << " in " << fgeometry;
    return values;
}

void expect_close(double actual, double expected) {
    ASSERT_TRUE(std::isfinite(actual));
    ASSERT_TRUE(std::isfinite(expected));
    EXPECT_LE(std::abs(actual - expected), ABS_TOLERANCE + REL_TOLERANCE * std::abs(expected))
        << "actual " << actual << " expected " << expected;
}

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

TEST(CellGeometryTest, MatchesOriginalPythonGolden) {
    const std::array<const char*, 8> case_names = {
        "cubic",       "orthorhombic",    "triclinic",  "si_fcc",
        "left_handed", "row_column_trap", "ceil_edges", "zero_cutoff",
    };
    for (const char* name : case_names) {
        const std::array<double, 23> values = read_geometry_case(name);
        const std::span<const double> lattice(values.data(), 9);

        double volume = 0.0;
        ASSERT_TRUE(abk::calc_cell_volume(lattice, volume)) << name;
        expect_close(volume, values[10]);

        std::array<double, 9> reciprocal{};
        ASSERT_TRUE(abk::calc_reciprocal_lattice(lattice, reciprocal)) << name;
        for (std::size_t index = 0; index < 9; ++index) {
            expect_close(reciprocal[index], values[11 + index]);
        }

        // 物理约定 a_i·b_j = 2π δ_ij：直接对结果做内积，不只靠同公式重算对照。
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t column = 0; column < 3; ++column) {
                double inner_product = 0.0;
                for (std::size_t dim = 0; dim < 3; ++dim) {
                    inner_product += values[row * 3 + dim] * reciprocal[column * 3 + dim];
                }
                const double expected = (row == column) ? TWO_PI : 0.0;
                EXPECT_LE(std::abs(inner_product - expected), ABS_TOLERANCE * TWO_PI) << name;
            }
        }

        std::array<std::size_t, 3> ngrid{};
        ASSERT_TRUE(abk::calc_padded_grid_shape(lattice, values[9], ngrid)) << name;
        for (std::size_t dim = 0; dim < 3; ++dim) {
            EXPECT_EQ(ngrid[dim], static_cast<std::size_t>(values[20 + dim])) << name;
        }
    }
}

TEST(CellGeometryTest, ComputesAnalyticVolumeAndKeepsHandedness) {
    const std::array<double, 9> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::array<double, 9> orthorhombic = {6.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 10.0};
    const std::array<double, 9> triclinic = {4.0, 0.0, 0.0, 0.6, 5.0, 0.0, 0.2, 0.4, 6.5};
    const std::array<double, 9> left_handed = {0.0, 8.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 8.0};

    double volume = 0.0;
    ASSERT_TRUE(abk::calc_cell_volume(cubic, volume));
    EXPECT_DOUBLE_EQ(volume, 512.0);
    ASSERT_TRUE(abk::calc_cell_volume(orthorhombic, volume));
    EXPECT_DOUBLE_EQ(volume, 480.0);
    ASSERT_TRUE(abk::calc_cell_volume(triclinic, volume));
    EXPECT_DOUBLE_EQ(volume, 130.0);
    ASSERT_TRUE(abk::calc_cell_volume(left_handed, volume));
    EXPECT_DOUBLE_EQ(volume, 512.0);

    // 负 determinant 合法：倒格矢保留 det 符号，b 的行不因取 |det| 而整体变号。
    std::array<double, 9> reciprocal{};
    ASSERT_TRUE(abk::calc_reciprocal_lattice(left_handed, reciprocal));
    EXPECT_NEAR(reciprocal[1], TWO_PI / 8.0, ABS_TOLERANCE);
    EXPECT_NEAR(reciprocal[3], TWO_PI / 8.0, ABS_TOLERANCE);
    EXPECT_NEAR(reciprocal[0], 0.0, ABS_TOLERANCE);
    EXPECT_GT(reciprocal[1], 0.0);
    EXPECT_GT(reciprocal[3], 0.0);
}

TEST(CellGeometryTest, DistinguishesRowFromColumnNorms) {
    const std::array<double, 23> values = read_geometry_case("row_column_trap");
    const std::span<const double> lattice(values.data(), 9);
    std::array<std::size_t, 3> ngrid{};
    ASSERT_TRUE(abk::calc_padded_grid_shape(lattice, values[9], ngrid));
    // 行范数 3, √24.25, √38.5 给 5,9,9；转成列范数会得到 9,5,9。
    EXPECT_EQ(ngrid[0], 5U);
    EXPECT_EQ(ngrid[1], 9U);
    EXPECT_EQ(ngrid[2], 9U);
}

TEST(CellGeometryTest, PadsGridFourfoldAndPinsCeilEdges) {
    const std::array<double, 23> cubic = read_geometry_case("cubic");
    std::array<std::size_t, 3> ngrid{};
    ASSERT_TRUE(
        abk::calc_padded_grid_shape(std::span<const double>(cubic.data(), 9), cubic[9], ngrid));
    EXPECT_EQ(ngrid[0], 13U); // 4·3 + 1
    EXPECT_EQ(ngrid[1], 13U);
    EXPECT_EQ(ngrid[2], 13U);

    const std::array<double, 23> ceil_edges = read_geometry_case("ceil_edges");
    ASSERT_TRUE(abk::calc_padded_grid_shape(std::span<const double>(ceil_edges.data(), 9),
                                            ceil_edges[9], ngrid));
    // 比值 3−3e-9 / 3 / 3+3e-9：ceil 后分别 3,3,4。
    EXPECT_EQ(ngrid[0], 13U);
    EXPECT_EQ(ngrid[1], 13U);
    EXPECT_EQ(ngrid[2], 17U);

    const std::array<double, 23> zero_cutoff = read_geometry_case("zero_cutoff");
    ASSERT_TRUE(abk::calc_padded_grid_shape(std::span<const double>(zero_cutoff.data(), 9),
                                            zero_cutoff[9], ngrid));
    EXPECT_EQ(ngrid[0], 1U);
    EXPECT_EQ(ngrid[1], 1U);
    EXPECT_EQ(ngrid[2], 1U);
}

TEST(CellGeometryTest, RejectsInvalidInputWithoutPublishingOutputs) {
    const std::array<double, 9> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    double volume = 1234.5;
    std::array<double, 11> reciprocal_buffer;
    reciprocal_buffer.fill(777.0);
    std::array<std::size_t, 5> ngrid_buffer;
    ngrid_buffer.fill(999U);
    const std::span<double> reciprocal_view = std::span<double>(reciprocal_buffer).subspan(1, 9);
    const std::span<std::size_t> ngrid_view = std::span<std::size_t>(ngrid_buffer).subspan(1, 3);

    const auto expect_untouched = [&]() {
        EXPECT_DOUBLE_EQ(volume, 1234.5);
        for (const double value : reciprocal_buffer) {
            EXPECT_DOUBLE_EQ(value, 777.0);
        }
        for (const std::size_t value : ngrid_buffer) {
            EXPECT_EQ(value, 999U);
        }
    };

    EXPECT_FALSE(abk::calc_cell_volume(std::span<const double>(cubic.data(), 8), volume));
    EXPECT_FALSE(abk::calc_cell_volume(std::span<const double>(cubic.data(), 10), volume));
    EXPECT_FALSE(
        abk::calc_reciprocal_lattice(std::span<const double>(cubic.data(), 8), reciprocal_view));
    EXPECT_FALSE(
        abk::calc_reciprocal_lattice(cubic, std::span<double>(reciprocal_buffer.data(), 8)));
    EXPECT_FALSE(
        abk::calc_reciprocal_lattice(cubic, std::span<double>(reciprocal_buffer.data(), 10)));
    EXPECT_FALSE(
        abk::calc_padded_grid_shape(std::span<const double>(cubic.data(), 8), 1.0, ngrid_view));
    EXPECT_FALSE(
        abk::calc_padded_grid_shape(cubic, 1.0, std::span<std::size_t>(ngrid_buffer.data(), 2)));
    EXPECT_FALSE(
        abk::calc_padded_grid_shape(cubic, 1.0, std::span<std::size_t>(ngrid_buffer.data(), 4)));
    expect_untouched();

    const std::array<double, 9> zeros = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::array<double, 9> singular = {1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    for (const auto* lattice : {&zeros, &singular}) {
        EXPECT_FALSE(abk::calc_cell_volume(*lattice, volume));
        EXPECT_FALSE(abk::calc_reciprocal_lattice(*lattice, reciprocal_view));
        EXPECT_FALSE(abk::calc_padded_grid_shape(*lattice, 1.0, ngrid_view));
    }
    expect_untouched();

    const std::array<double, 2> bad_values = {std::nan(""),
                                              std::numeric_limits<double>::infinity()};
    for (std::size_t index = 0; index < 9; ++index) {
        for (const double bad : bad_values) {
            std::array<double, 9> lattice = cubic;
            lattice[index] = bad;
            EXPECT_FALSE(abk::calc_cell_volume(lattice, volume));
            EXPECT_FALSE(abk::calc_reciprocal_lattice(lattice, reciprocal_view));
            EXPECT_FALSE(abk::calc_padded_grid_shape(lattice, 1.0, ngrid_view));
        }
    }
    expect_untouched();

    for (const double bad : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
        EXPECT_FALSE(abk::calc_padded_grid_shape(cubic, bad, ngrid_view));
    }
    expect_untouched();

    // 真实体积 1e900 不可表示：volume 仍拒绝；但倒格矢 2π·1e-300 有限、可表示，
    // 按「输出全部有限才 true」应接受，故用独立缓冲避免污染上面的哨兵视图。
    const std::array<double, 9> overflow = {1e300, 0.0, 0.0, 0.0, 1e300, 0.0, 0.0, 0.0, 1e300};
    EXPECT_FALSE(abk::calc_cell_volume(overflow, volume));
    std::array<double, 11> overflow_reciprocal;
    overflow_reciprocal.fill(777.0);
    ASSERT_TRUE(abk::calc_reciprocal_lattice(overflow,
                                             std::span<double>(overflow_reciprocal).subspan(1, 9)));
    for (std::size_t dim = 0; dim < 3; ++dim) {
        expect_close(overflow_reciprocal[1U + dim * 4U], TWO_PI * 1e-300);
    }
    EXPECT_DOUBLE_EQ(overflow_reciprocal[0], 777.0);
    EXPECT_DOUBLE_EQ(overflow_reciprocal[10], 777.0);
    expect_untouched();

    const std::array<double, 9> unit = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    EXPECT_FALSE(
        abk::calc_padded_grid_shape(unit, 0.5 * std::pow(TWO_PI * 2000.0, 2.0), ngrid_view));
    EXPECT_FALSE(abk::calc_padded_grid_shape(unit, 1e30, ngrid_view));
    EXPECT_FALSE(abk::calc_padded_grid_shape(unit, std::numeric_limits<double>::max(), ngrid_view));
    expect_untouched();
}

TEST(CellGeometryTest, ScalesDeterminantSoFiniteVolumesSurviveIntermediateOverflow) {
    // diag(1e-155, 1e155, 1e155)：未缩放行列式的 1e155·1e155 中间量溢出为 inf，
    // 但真实体积 1e-155·1e155·1e155 = 1e155 有限，必须接受。
    const std::array<double, 9> extreme = {1e-155, 0.0, 0.0, 0.0, 1e155, 0.0, 0.0, 0.0, 1e155};

    double volume = 0.0;
    ASSERT_TRUE(abk::calc_cell_volume(extreme, volume));
    expect_close(volume, 1e155);

    // 逆晶胞 diag(1e155, 1e-155, 1e-155)，倒格矢 diag(2π·1e155, 2π·1e-155, 2π·1e-155)。
    std::array<double, 9> reciprocal{};
    reciprocal.fill(0.0);
    ASSERT_TRUE(abk::calc_reciprocal_lattice(extreme, reciprocal));
    expect_close(reciprocal[0], TWO_PI * 1e155);
    expect_close(reciprocal[4], TWO_PI * 1e-155);
    expect_close(reciprocal[8], TWO_PI * 1e-155);
    const std::array<std::size_t, 6> off_diagonal = {1U, 2U, 3U, 5U, 6U, 7U};
    for (const std::size_t index : off_diagonal) {
        EXPECT_DOUBLE_EQ(reciprocal[index], 0.0);
    }

    // 同晶胞的网格尺寸取决于行范数平方（1e310 溢出），属 norm 中间量而非行列式；
    // 按「浮点中间量非有限即拒绝」仍为 false，且不改输出。
    std::array<std::size_t, 3> rejected_ngrid = {7U, 7U, 7U};
    EXPECT_FALSE(abk::calc_padded_grid_shape(extreme, 1e-302, rejected_ngrid));
    for (const std::size_t axis_shape : rejected_ngrid) {
        EXPECT_EQ(axis_shape, 7U);
    }

    // 有限行列式但元素量级悬殊的晶胞：网格按原公式 4·ceil(√(2·cutoff)·|a_i|/2π)+1 独立核对。
    // cutoff=1e-212 → √(2·cutoff)=1.41421e-106；a=1e110 轴比值 2250.79→ceil=2251→9005，
    // a=1e-110 轴比值 2.25e-217→ceil=1→5。
    const std::array<double, 9> disparate = {1e110, 0.0, 0.0, 0.0, 1e110, 0.0, 0.0, 0.0, 1e-110};
    ASSERT_TRUE(abk::calc_cell_volume(disparate, volume));
    expect_close(volume, 1e110);
    ASSERT_TRUE(abk::calc_reciprocal_lattice(disparate, reciprocal));
    expect_close(reciprocal[0], TWO_PI * 1e-110);
    expect_close(reciprocal[4], TWO_PI * 1e-110);
    expect_close(reciprocal[8], TWO_PI * 1e110);
    std::array<std::size_t, 3> ngrid{};
    ASSERT_TRUE(abk::calc_padded_grid_shape(disparate, 1e-212, ngrid));
    EXPECT_EQ(ngrid[0], 9005U);
    EXPECT_EQ(ngrid[1], 9005U);
    EXPECT_EQ(ngrid[2], 5U);
}

TEST(CellGeometryTest, ReusesCallerStorageAndLeavesSentinelsAlone) {
    std::array<double, 11> reciprocal_buffer;
    reciprocal_buffer.fill(-3.5);
    std::array<std::size_t, 5> ngrid_buffer;
    ngrid_buffer.fill(42U);
    const std::span<double> reciprocal_view = std::span<double>(reciprocal_buffer).subspan(1, 9);
    const std::span<std::size_t> ngrid_view = std::span<std::size_t>(ngrid_buffer).subspan(1, 3);

    const std::array<double, 9> first = {5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0};
    const std::array<double, 9> second = {3.0, 0.0, 0.0, 4.5, 2.0, 0.0, 1.5, 0.5, 6.0};
    double volume = 0.0;
    for (int repeat = 0; repeat < 2; ++repeat) {
        ASSERT_TRUE(abk::calc_cell_volume(first, volume));
        EXPECT_DOUBLE_EQ(volume, 210.0);
        ASSERT_TRUE(abk::calc_reciprocal_lattice(first, reciprocal_view));
        ASSERT_TRUE(abk::calc_padded_grid_shape(first, 0.5, ngrid_view));
        ASSERT_TRUE(abk::calc_cell_volume(second, volume));
        EXPECT_DOUBLE_EQ(volume, 36.0);
        ASSERT_TRUE(abk::calc_reciprocal_lattice(second, reciprocal_view));
        ASSERT_TRUE(abk::calc_padded_grid_shape(second, 2.0, ngrid_view));
    }
    EXPECT_DOUBLE_EQ(reciprocal_buffer[0], -3.5);
    EXPECT_DOUBLE_EQ(reciprocal_buffer[10], -3.5);
    EXPECT_EQ(ngrid_buffer[0], 42U);
    EXPECT_EQ(ngrid_buffer[4], 42U);
    EXPECT_EQ(first[0], 5.0);
    EXPECT_EQ(second[7], 0.5);
}

} // namespace
