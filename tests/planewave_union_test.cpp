#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "adm/pw/planewave_enumeration.h"

namespace {

constexpr std::int32_t SENTINEL_INDEX = -777;
constexpr std::int32_t SENTINEL_COLUMN = -888;
constexpr std::size_t SENTINEL_COUNT = 999999;

bool read_token(std::ifstream& stream, std::string& token) {
    return static_cast<bool>(stream >> token);
}

bool read_size(std::ifstream& stream, std::size_t& value) {
    long long parsed = 0;
    if (!(stream >> parsed) || parsed < 0) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

bool read_int32(std::ifstream& stream, std::int32_t& value) {
    long long parsed = 0;
    if (!(stream >> parsed)) {
        return false;
    }
    value = static_cast<std::int32_t>(parsed);
    return true;
}

bool read_scalar(std::ifstream& stream, double& value) {
    return static_cast<bool>(stream >> value);
}

bool read_marker(std::ifstream& stream, const char* marker) {
    std::string token;
    return read_token(stream, token) && token == marker;
}

template <typename T>
void expect_all(const std::vector<T>& values, T expected) {
    for (const T value : values) {
        EXPECT_EQ(value, expected);
    }
}

void expect_sphere_unchanged(const std::vector<std::int32_t>& g_index_glb,
                             const std::vector<std::int32_t>& g_miller,
                             const std::vector<std::size_t>& ng_per_k, std::size_t ngmax) {
    expect_all(g_index_glb, SENTINEL_INDEX);
    expect_all(g_miller, SENTINEL_INDEX);
    expect_all(ng_per_k, SENTINEL_COUNT);
    EXPECT_EQ(ngmax, SENTINEL_COUNT);
}

std::size_t grid_point_total(const std::array<std::size_t, 3>& ngrid) {
    return ngrid[0] * ngrid[1] * ngrid[2];
}

// golden 与 Python 参考逐项一致的离散集合门（Triples / Spheres / Union 三表同源）。
TEST(PlanewaveEnumerationTest, MatchesPythonGolden) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/planewave_union/cases.txt";
    std::ifstream stream(path);
    ASSERT_TRUE(stream) << path;

    std::string token;
    std::size_t count = 0;
    ASSERT_TRUE(read_marker(stream, "version"));
    ASSERT_TRUE(read_size(stream, count));
    ASSERT_EQ(count, 1);
    ASSERT_TRUE(read_marker(stream, "cases"));
    std::size_t case_count = 0;
    ASSERT_TRUE(read_size(stream, case_count));
    ASSERT_EQ(case_count, 6);

    for (std::size_t icase = 0; icase < case_count; ++icase) {
        ASSERT_TRUE(read_marker(stream, "case"));
        std::string case_name;
        ASSERT_TRUE(read_token(stream, case_name)) << case_name;

        ASSERT_TRUE(read_marker(stream, "reciprocal"));
        std::vector<double> reciprocal(9, 0.0);
        for (double& value : reciprocal) {
            ASSERT_TRUE(read_scalar(stream, value));
        }
        double cutoff = 0.0;
        ASSERT_TRUE(read_marker(stream, "cutoff"));
        ASSERT_TRUE(read_scalar(stream, cutoff));
        std::array<std::size_t, 3> ngrid = {0, 0, 0};
        ASSERT_TRUE(read_marker(stream, "ngrid"));
        for (std::size_t& axis_size : ngrid) {
            ASSERT_TRUE(read_size(stream, axis_size));
        }
        std::size_t nk = 0;
        ASSERT_TRUE(read_marker(stream, "nk"));
        ASSERT_TRUE(read_size(stream, nk));
        std::vector<double> k_cart(3 * nk, 0.0);
        ASSERT_TRUE(read_marker(stream, "k_cart"));
        for (double& value : k_cart) {
            ASSERT_TRUE(read_scalar(stream, value));
        }
        const std::size_t npt = grid_point_total(ngrid);
        std::vector<std::int32_t> triples_golden(3 * npt, 0);
        ASSERT_TRUE(read_marker(stream, "triples"));
        for (std::int32_t& value : triples_golden) {
            ASSERT_TRUE(read_int32(stream, value));
        }

        std::vector<std::size_t> ng_golden(nk, 0);
        std::vector<std::int32_t> g_index_golden;
        std::vector<std::int32_t> g_miller_golden;
        for (std::size_t ik = 0; ik < nk; ++ik) {
            ASSERT_TRUE(read_marker(stream, "kblock"));
            std::size_t ik_read = 0;
            ASSERT_TRUE(read_size(stream, ik_read));
            ASSERT_EQ(ik_read, ik);
            ASSERT_TRUE(read_size(stream, ng_golden[ik]));
            for (std::size_t ig = 0; ig < ng_golden[ik]; ++ig) {
                ASSERT_TRUE(read_marker(stream, "row"));
                std::int32_t index = 0;
                ASSERT_TRUE(read_int32(stream, index));
                g_index_golden.push_back(index);
                for (std::size_t direction = 0; direction < 3; ++direction) {
                    std::int32_t value = 0;
                    ASSERT_TRUE(read_int32(stream, value));
                    g_miller_golden.push_back(value);
                }
            }
        }
        std::size_t ns_golden = 0;
        ASSERT_TRUE(read_marker(stream, "union"));
        ASSERT_TRUE(read_size(stream, ns_golden));
        std::vector<std::int32_t> columns_golden;
        std::vector<std::size_t> lengths_golden;
        for (std::size_t is = 0; is < ns_golden; ++is) {
            ASSERT_TRUE(read_marker(stream, "stick"));
            std::int32_t column_x = 0;
            std::int32_t column_y = 0;
            std::size_t length = 0;
            ASSERT_TRUE(read_int32(stream, column_x));
            ASSERT_TRUE(read_int32(stream, column_y));
            ASSERT_TRUE(read_size(stream, length));
            columns_golden.push_back(column_x);
            columns_golden.push_back(column_y);
            lengths_golden.push_back(length);
        }

        // 完整网格 triples。
        std::vector<std::int32_t> triples_result(3 * npt, 0);
        ASSERT_TRUE(adm::calc_grid_miller_triples(ngrid, triples_result))
            << case_name << ": triples";
        EXPECT_EQ(triples_result, triples_golden) << case_name;

        // 逐 k 全局球（紧凑块）。
        const std::size_t total_rows = g_index_golden.size();
        std::vector<std::int32_t> g_index_result(total_rows, SENTINEL_INDEX);
        std::vector<std::int32_t> g_miller_result(3 * total_rows, SENTINEL_INDEX);
        std::vector<std::size_t> ng_per_k(nk, SENTINEL_COUNT);
        std::size_t ngmax = SENTINEL_COUNT;
        ASSERT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, cutoff, k_cart, g_index_result,
                                               g_miller_result, ng_per_k, ngmax))
            << case_name << ": sphere";
        EXPECT_EQ(g_index_result, g_index_golden) << case_name;
        EXPECT_EQ(g_miller_result, g_miller_golden) << case_name;
        EXPECT_EQ(ng_per_k, ng_golden) << case_name;
        std::size_t maximum = 0;
        for (const std::size_t value : ng_golden) {
            maximum = value > maximum ? value : maximum;
        }
        EXPECT_EQ(ngmax, maximum) << case_name;

        // 逐 k 不变量：严格升序无重、Miller 与完整网格同点一致。
        std::size_t row = 0;
        for (std::size_t ik = 0; ik < nk; ++ik) {
            for (std::size_t ig = 0; ig < ng_per_k[ik]; ++ig) {
                const std::int32_t index = g_index_result[row + ig];
                if (ig > 0) {
                    EXPECT_LT(g_index_result[row + ig - 1], index) << case_name;
                }
                ASSERT_GE(index, 0);
                ASSERT_LT(static_cast<std::size_t>(index), npt);
                for (std::size_t direction = 0; direction < 3; ++direction) {
                    EXPECT_EQ(g_miller_result[3 * (row + ig) + direction],
                              triples_result[3 * static_cast<std::size_t>(index) + direction])
                        << case_name;
                }
            }
            row += ng_per_k[ik];
        }

        // 并集棒表：按全局棒号升序、长度介于 max_k 该棒计数与 ngrid_z 之间。
        const std::size_t ngrid_y = ngrid[1];
        const std::size_t ngrid_z = ngrid[2];
        const std::size_t stick_capacity = ngrid[0] * ngrid_y;
        std::vector<std::int32_t> columns_result(2 * stick_capacity, SENTINEL_COLUMN);
        std::vector<std::size_t> lengths_result(stick_capacity, SENTINEL_COUNT);
        std::size_t ns_union = SENTINEL_COUNT;
        ASSERT_TRUE(adm::calc_stick_union_table(g_index_golden, ng_golden, ngrid, columns_result,
                                                lengths_result, ns_union))
            << case_name << ": union";
        EXPECT_EQ(ns_union, ns_golden) << case_name;
        for (std::size_t is = 0; is < ns_union; ++is) {
            EXPECT_EQ(columns_result[2 * is + 0], columns_golden[2 * is + 0]) << case_name;
            EXPECT_EQ(columns_result[2 * is + 1], columns_golden[2 * is + 1]) << case_name;
            EXPECT_EQ(lengths_result[is], lengths_golden[is]) << case_name;
        }
        for (std::size_t is = ns_union; is < stick_capacity; ++is) {
            EXPECT_EQ(columns_result[2 * is + 0], SENTINEL_COLUMN);
            EXPECT_EQ(columns_result[2 * is + 1], SENTINEL_COLUMN);
            EXPECT_EQ(lengths_result[is], SENTINEL_COUNT);
        }

        std::map<std::size_t, std::set<std::size_t>> plane_set;
        std::map<std::size_t, std::size_t> worst_count;
        std::size_t offset = 0;
        for (std::size_t ik = 0; ik < nk; ++ik) {
            std::map<std::size_t, std::size_t> k_count;
            for (std::size_t ig = 0; ig < ng_golden[ik]; ++ig) {
                const std::size_t index = static_cast<std::size_t>(g_index_golden[offset + ig]);
                const std::size_t stick_key = index / ngrid_z;
                plane_set[stick_key].insert(index % ngrid_z);
                ++k_count[stick_key];
            }
            for (const auto& [stick_key, value] : k_count) {
                worst_count[stick_key] =
                    value > worst_count[stick_key] ? value : worst_count[stick_key];
            }
            offset += ng_golden[ik];
        }
        EXPECT_EQ(plane_set.size(), ns_union) << case_name;
        std::size_t union_rows = 0;
        std::size_t previous_key = 0;
        for (std::size_t is = 0; is < ns_union; ++is) {
            const std::size_t column_x = static_cast<std::size_t>(columns_result[2 * is + 0]);
            const std::size_t column_y = static_cast<std::size_t>(columns_result[2 * is + 1]);
            EXPECT_LT(column_x, ngrid[0]);
            EXPECT_LT(column_y, ngrid_y);
            const std::size_t stick_key = column_x * ngrid_y + column_y;
            if (is > 0) {
                EXPECT_LT(previous_key, stick_key) << case_name;
            }
            previous_key = stick_key;
            ASSERT_EQ(plane_set.count(stick_key), 1) << case_name;
            EXPECT_EQ(lengths_result[is], plane_set[stick_key].size()) << case_name;
            EXPECT_GE(lengths_result[is], worst_count[stick_key]) << case_name;
            EXPECT_LE(lengths_result[is], ngrid_z) << case_name;
            union_rows += lengths_result[is];
        }
        EXPECT_LE(union_rows, total_rows) << case_name;
        EXPECT_LE(maximum, union_rows) << case_name;
    }
}

// 偶数/奇数轴的 signed frequency：偶数 Nyquist 取最负（numpy fftfreq 序）。
TEST(PlanewaveEnumerationTest, SignedFrequencyFollowsNumpyOrder) {
    const std::array<std::size_t, 3> ngrid = {4, 2, 5};
    std::vector<std::int32_t> triples(3 * 4 * 2 * 5, 0);
    ASSERT_TRUE(adm::calc_grid_miller_triples(ngrid, triples));
    const std::array<std::int32_t, 4> frequency_x = {0, 1, -2, -1};
    const std::array<std::int32_t, 2> frequency_y = {0, -1};
    const std::array<std::int32_t, 5> frequency_z = {0, 1, 2, -2, -1};
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            for (std::size_t k = 0; k < 5; ++k) {
                const std::size_t flat = (i * 2 + j) * 5 + k;
                EXPECT_EQ(triples[3 * flat + 0], frequency_x[i]);
                EXPECT_EQ(triples[3 * flat + 1], frequency_y[j]);
                EXPECT_EQ(triples[3 * flat + 2], frequency_z[k]);
            }
        }
    }
}

// 球面容差：|G+k|²/2 恰比 cutoff 大一个 ulp 量级时仍须入球（Python 的 1e-12 相对容差）。
TEST(PlanewaveEnumerationTest, PinsSphereTolerance) {
    const std::vector<double> reciprocal = {2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    const std::array<std::size_t, 3> ngrid = {5, 5, 5};
    const std::vector<double> k_center = {0.0, 0.0, 0.0};
    const double cutoff = 2.0 / (1.0 + 1e-13);
    std::vector<std::int32_t> g_index_glb(8, SENTINEL_INDEX);
    std::vector<std::int32_t> g_miller(24, SENTINEL_INDEX);
    std::vector<std::size_t> ng_per_k(1, SENTINEL_COUNT);
    std::size_t ngmax = SENTINEL_COUNT;
    ASSERT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, cutoff, k_center, g_index_glb,
                                           g_miller, ng_per_k, ngmax));
    // Γ 点 + 三轴 ±1 共 7 个：|G|²/2 精确为 2.0，仅靠容差进入 cutoff 下方。
    EXPECT_EQ(ng_per_k[0], 7);
    EXPECT_EQ(ngmax, 7);
    EXPECT_EQ(g_index_glb[0], 0);
    EXPECT_EQ(g_index_glb[7], SENTINEL_INDEX);
}

// 失败一律 false 且输出保持哨兵（不发布部分结果）。
TEST(PlanewaveEnumerationTest, RejectsInvalidSphereInputs) {
    const std::array<std::size_t, 3> ngrid = {5, 5, 5};
    const std::vector<double> reciprocal = {0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
    const std::vector<double> k_cart = {0.125, 0.0, 0.0};
    const std::size_t total = 15;
    std::vector<std::int32_t> g_index_glb(total, SENTINEL_INDEX);
    std::vector<std::int32_t> g_miller(3 * total, SENTINEL_INDEX);
    std::vector<std::size_t> ng_per_k(1, SENTINEL_COUNT);
    std::size_t ngmax = SENTINEL_COUNT;
    const auto reset_sphere_outputs = [&]() {
        std::fill(g_index_glb.begin(), g_index_glb.end(), SENTINEL_INDEX);
        std::fill(g_miller.begin(), g_miller.end(), SENTINEL_INDEX);
        std::fill(ng_per_k.begin(), ng_per_k.end(), SENTINEL_COUNT);
        ngmax = SENTINEL_COUNT;
    };

    EXPECT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, k_cart, g_index_glb, g_miller,
                                           ng_per_k, ngmax));
    EXPECT_EQ(ng_per_k[0], total);
    reset_sphere_outputs();

    {
        std::vector<double> short_reciprocal(8, 0.0);
        ngmax = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_k_sphere_indices(short_reciprocal, ngrid, 0.3, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        const std::vector<double> bad_k = {0.125, 0.0};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, bad_k, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        const std::vector<double> no_k;
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, no_k, g_index_glb, g_miller,
                                                ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        std::vector<double> bad_reciprocal = reciprocal;
        bad_reciprocal[4] = std::numeric_limits<double>::infinity();
        EXPECT_FALSE(adm::calc_k_sphere_indices(bad_reciprocal, ngrid, 0.3, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid,
                                                std::numeric_limits<double>::quiet_NaN(), k_cart,
                                                g_index_glb, g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, -0.5, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        const std::vector<double> bad_k = {std::numeric_limits<double>::infinity(), 0.0, 0.0};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, bad_k, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        std::vector<std::size_t> wrong_counts(2, SENTINEL_COUNT);
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, k_cart, g_index_glb,
                                                g_miller, wrong_counts, ngmax));
        expect_all(wrong_counts, SENTINEL_COUNT);
        EXPECT_EQ(ngmax, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> short_index(total - 1, SENTINEL_INDEX);
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, k_cart, short_index,
                                                g_miller, ng_per_k, ngmax));
        expect_all(short_index, SENTINEL_INDEX);
        expect_all(g_miller, SENTINEL_INDEX);
        EXPECT_EQ(ng_per_k[0], SENTINEL_COUNT);
        EXPECT_EQ(ngmax, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> short_miller(3 * total - 1, SENTINEL_INDEX);
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, k_cart, g_index_glb,
                                                short_miller, ng_per_k, ngmax));
        expect_all(g_index_glb, SENTINEL_INDEX);
        expect_all(short_miller, SENTINEL_INDEX);
        EXPECT_EQ(ng_per_k[0], SENTINEL_COUNT);
        EXPECT_EQ(ngmax, SENTINEL_COUNT);
    }
    {
        const std::array<std::size_t, 3> short_grid = {5, 5};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, short_grid, 0.3, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        const std::array<std::size_t, 3> zero_grid = {0, 5, 5};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, zero_grid, 0.3, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        // npt - 1 超 int32：轴大小 > INT32_MAX + 1。
        const std::array<std::size_t, 3> huge_grid = {
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 2, 1, 1};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, huge_grid, 0.3, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        const std::array<std::size_t, 3> product_grid = {100000, 100000, 1};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, product_grid, 0.3, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        // 空球：cutoff = 0 且 k ≠ 0 时没有 |G+k|² = 0 的格点。
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.0, k_cart, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
    {
        // 触边：1×1×1 网格的唯一格点同时是边界；cutoff = 0 时 Γ 点入球但触边被拒。
        const std::array<std::size_t, 3> single_grid = {1, 1, 1};
        const std::vector<double> zero_k = {0.0, 0.0, 0.0};
        std::vector<std::size_t> single_counts(1, SENTINEL_COUNT);
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, single_grid, 0.0, zero_k, g_index_glb,
                                                g_miller, single_counts, ngmax));
        expect_all(single_counts, SENTINEL_COUNT);
        EXPECT_EQ(ngmax, SENTINEL_COUNT);
    }
    {
        // 触边：显式 5×5×5 上 cutoff 大到含 Nyquist 轴点 |h| = 2。
        const std::vector<double> zero_k = {0.0, 0.0, 0.0};
        EXPECT_FALSE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.6, zero_k, g_index_glb,
                                                g_miller, ng_per_k, ngmax));
        expect_sphere_unchanged(g_index_glb, g_miller, ng_per_k, ngmax);
    }
}

TEST(PlanewaveEnumerationTest, RejectsInvalidTriplesInputs) {
    {
        std::vector<std::int32_t> triples(3 * 8, SENTINEL_INDEX);
        const std::array<std::size_t, 3> ngrid = {2, 2, 2};
        EXPECT_TRUE(adm::calc_grid_miller_triples(ngrid, triples));
        std::vector<std::int32_t> short_triples(3 * 8 - 1, SENTINEL_INDEX);
        EXPECT_FALSE(adm::calc_grid_miller_triples(ngrid, short_triples));
        expect_all(short_triples, SENTINEL_INDEX);
        const std::array<std::size_t, 3> zero_grid = {2, 0, 2};
        EXPECT_FALSE(adm::calc_grid_miller_triples(zero_grid, triples));
        const std::array<std::size_t, 2> short_grid = {2, 2};
        EXPECT_FALSE(adm::calc_grid_miller_triples(short_grid, triples));
    }
}

TEST(PlanewaveEnumerationTest, RejectsInvalidUnionInputs) {
    const std::array<std::size_t, 3> ngrid = {2, 2, 2};
    std::vector<std::int32_t> g_index_glb = {0, 1};
    std::vector<std::size_t> ng_per_k = {2};
    std::vector<std::int32_t> stick_columns(2 * 4, SENTINEL_COLUMN);
    std::vector<std::size_t> stick_len(4, SENTINEL_COUNT);
    std::size_t ns_union = SENTINEL_COUNT;
    ASSERT_TRUE(adm::calc_stick_union_table(g_index_glb, ng_per_k, ngrid, stick_columns, stick_len,
                                            ns_union));
    EXPECT_EQ(ns_union, 1);
    EXPECT_EQ(stick_columns[0], 0);
    EXPECT_EQ(stick_columns[1], 0);
    EXPECT_EQ(stick_len[0], 2);
    EXPECT_EQ(stick_columns[2], SENTINEL_COLUMN);
    EXPECT_EQ(stick_len[1], SENTINEL_COUNT);

    {
        const std::array<std::size_t, 3> short_grid = {2, 2};
        ns_union = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_stick_union_table(g_index_glb, ng_per_k, short_grid, stick_columns,
                                                 stick_len, ns_union));
        EXPECT_EQ(ns_union, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> short_index = {0};
        ns_union = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_stick_union_table(short_index, ng_per_k, ngrid, stick_columns,
                                                 stick_len, ns_union));
        EXPECT_EQ(ns_union, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> negative_index = {-1, 1};
        ns_union = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_stick_union_table(negative_index, ng_per_k, ngrid, stick_columns,
                                                 stick_len, ns_union));
        EXPECT_EQ(ns_union, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> out_of_range = {8, 1};
        ns_union = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_stick_union_table(out_of_range, ng_per_k, ngrid, stick_columns,
                                                 stick_len, ns_union));
        EXPECT_EQ(ns_union, SENTINEL_COUNT);
    }
    {
        // 并集有 2 根棒：columns 需 4 项、lengths 需 2 项；分别短缺即拒绝且不发布。
        std::vector<std::int32_t> two_stick_index = {0, 2};
        std::vector<std::size_t> two_stick_counts = {2};
        std::vector<std::int32_t> short_columns(2 * 2 - 1, SENTINEL_COLUMN);
        std::vector<std::size_t> ample_lengths(2, SENTINEL_COUNT);
        ns_union = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_stick_union_table(two_stick_index, two_stick_counts, ngrid,
                                                 short_columns, ample_lengths, ns_union));
        expect_all(short_columns, SENTINEL_COLUMN);
        expect_all(ample_lengths, SENTINEL_COUNT);
        EXPECT_EQ(ns_union, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> two_stick_index = {0, 2};
        std::vector<std::size_t> two_stick_counts = {2};
        std::vector<std::int32_t> ample_columns(2 * 2, SENTINEL_COLUMN);
        std::vector<std::size_t> short_lengths(1, SENTINEL_COUNT);
        ns_union = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_stick_union_table(two_stick_index, two_stick_counts, ngrid,
                                                 ample_columns, short_lengths, ns_union));
        expect_all(ample_columns, SENTINEL_COLUMN);
        expect_all(short_lengths, SENTINEL_COUNT);
        EXPECT_EQ(ns_union, SENTINEL_COUNT);
    }
    {
        std::vector<std::int32_t> no_index;
        std::vector<std::size_t> no_counts;
        EXPECT_TRUE(adm::calc_stick_union_table(no_index, no_counts, ngrid, stick_columns,
                                                stick_len, ns_union));
        EXPECT_EQ(ns_union, 0);
    }
}

// 重复调用：不同 ngrid/cutoff/k 后回到原输入，结果一致且输出视图外尾部哨兵不变。
TEST(PlanewaveEnumerationTest, RepeatedCallsKeepResultsAndTail) {
    const std::vector<double> reciprocal = {0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
    const std::array<std::size_t, 3> ngrid = {5, 5, 5};
    const std::vector<double> k_first = {0.125, 0.0, 0.0};
    const std::vector<double> k_second = {0.0, 0.0, 0.0};
    const std::size_t capacity = 32;
    std::vector<std::int32_t> g_index_glb(capacity, SENTINEL_INDEX);
    std::vector<std::int32_t> g_miller(3 * capacity, SENTINEL_INDEX);
    std::vector<std::size_t> ng_per_k(1, SENTINEL_COUNT);
    std::size_t ngmax = SENTINEL_COUNT;

    ASSERT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, k_first, g_index_glb, g_miller,
                                           ng_per_k, ngmax));
    const std::vector<std::int32_t> first_index = g_index_glb;
    const std::vector<std::int32_t> first_miller = g_miller;
    const std::size_t first_count = ng_per_k[0];
    for (std::size_t i = first_count; i < capacity; ++i) {
        EXPECT_EQ(g_index_glb[i], SENTINEL_INDEX);
        for (std::size_t direction = 0; direction < 3; ++direction) {
            EXPECT_EQ(g_miller[3 * i + direction], SENTINEL_INDEX);
        }
    }

    ASSERT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.4, k_second, g_index_glb, g_miller,
                                           ng_per_k, ngmax));
    EXPECT_EQ(ngmax, ng_per_k[0]);
    EXPECT_GT(ng_per_k[0], first_count);

    ASSERT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, 0.3, k_first, g_index_glb, g_miller,
                                           ng_per_k, ngmax));
    for (std::size_t i = 0; i < first_count; ++i) {
        EXPECT_EQ(g_index_glb[i], first_index[i]);
    }
    for (std::size_t i = 0; i < 3 * first_count; ++i) {
        EXPECT_EQ(g_miller[i], first_miller[i]);
    }
    EXPECT_EQ(ng_per_k[0], first_count);

    std::vector<std::int32_t> triples(3 * 125, SENTINEL_INDEX);
    ASSERT_TRUE(adm::calc_grid_miller_triples(ngrid, triples));
    const std::vector<std::int32_t> triples_first = triples;
    const std::array<std::size_t, 3> other_grid = {4, 2, 5};
    std::vector<std::int32_t> other_triples(3 * 40, SENTINEL_INDEX);
    ASSERT_TRUE(adm::calc_grid_miller_triples(other_grid, other_triples));
    ASSERT_TRUE(adm::calc_grid_miller_triples(ngrid, triples));
    EXPECT_EQ(triples, triples_first);
}

} // namespace
