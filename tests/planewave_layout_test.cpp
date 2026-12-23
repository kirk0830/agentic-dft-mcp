#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"

// ADR-0035 双布局装配：parent_stick / 逐 k 本地四表 / fullmesh 四表，离散索引逐项对 golden。

namespace {

using Int = std::int32_t;

constexpr Int SENTINEL_INDEX = -777;
constexpr std::size_t SENTINEL_COUNT = 999999;
constexpr std::size_t TAIL = 2; // 输出视图在有效行之后的额外哨兵槽位数

bool read_token(std::ifstream& stream, std::string& token) {
    return static_cast<bool>(stream >> token);
}

bool read_marker(std::ifstream& stream, const char* marker) {
    std::string token;
    return read_token(stream, token) && token == marker;
}

bool read_size(std::ifstream& stream, std::size_t& value) {
    long long parsed = 0;
    if (!(stream >> parsed) || parsed < 0) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

bool read_int32(std::ifstream& stream, Int& value) {
    long long parsed = 0;
    if (!(stream >> parsed)) {
        return false;
    }
    value = static_cast<Int>(parsed);
    return true;
}

bool read_int32s(std::ifstream& stream, Int* values, std::size_t count) {
    for (std::size_t index = 0; index < count; ++index) {
        if (!read_int32(stream, values[index])) {
            return false;
        }
    }
    return true;
}

bool read_int32s(std::ifstream& stream, std::vector<Int>& values) {
    return read_int32s(stream, values.data(), values.size());
}

// 读 ng 行 marker <glb> <miller 三元组> [<fft> <grid>]；球块只要前两列。
bool read_rows(std::ifstream& stream, const char* marker, std::size_t ng, bool with_index,
               std::vector<Int>& glb, std::vector<Int>& miller, std::vector<Int>& fft,
               std::vector<Int>& grid) {
    glb.assign(ng, 0);
    miller.assign(3U * ng, 0);
    fft.assign(with_index ? ng : 0U, 0);
    grid.assign(with_index ? ng : 0U, 0);
    for (std::size_t row = 0; row < ng; ++row) {
        if (!read_marker(stream, marker) || !read_int32(stream, glb[row]) ||
            !read_int32s(stream, miller.data() + 3U * row, 3U)) {
            return false;
        }
        if (with_index && (!read_int32(stream, fft[row]) || !read_int32(stream, grid[row]))) {
            return false;
        }
    }
    return true;
}

// 无 allgatherv 原语时用 allgather(计数) + gatherv + bcast 拼出等价集合操作（不新增通信框架）。
std::vector<Int> all_gatherv(const adm::CommunicationDomain& cd, const std::vector<Int>& local) {
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    std::size_t local_count = local.size();
    std::vector<std::size_t> rank_counts(nrank, 0U);
    adm::allgather(cd, &local_count, 1U, rank_counts.data());
    // ADR-0079 P3：gatherv 计数/位移为 int 表（测试辅助一次性重建）。
    std::vector<std::int32_t> counts(nrank, 0);
    std::vector<std::int32_t> starts(nrank, 0);
    std::size_t total = 0U;
    for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
        counts[jrank] = static_cast<std::int32_t>(rank_counts[jrank]);
        starts[jrank] = static_cast<std::int32_t>(total);
        total += rank_counts[jrank];
    }
    const std::size_t joined_capacity = total + 1U;
    std::vector<Int> joined(joined_capacity);
    adm::gatherv(cd, local.data(), local.size(), joined.data(), counts.data(), starts.data(), 0);
    adm::bcast(cd, joined.data(), total, 0);
    joined.resize(total);
    return joined;
}

void expect_tail(const std::vector<Int>& values, std::size_t begin, Int sentinel,
                 const std::string& label) {
    for (std::size_t index = begin; index < values.size(); ++index) {
        EXPECT_EQ(values[index], sentinel) << label << " 尾哨兵被写 index=" << index;
    }
}

// 逐项比对已发布的前 ng_local 行（输出视图容量大于 ng_local，尾哨兵另由 expect_tail 管）。
void expect_rows(std::size_t ng_local, const std::vector<Int>& local_glb,
                 const std::vector<Int>& local_miller, const std::vector<Int>& g_index_fft,
                 const std::vector<Int>& g_index_grid, const std::vector<Int>& golden_glb,
                 const std::vector<Int>& golden_miller, const std::vector<Int>& golden_fft,
                 const std::vector<Int>& golden_grid, const std::string& label) {
    ASSERT_EQ(ng_local, golden_glb.size()) << label << " ng_local";
    for (std::size_t row = 0; row < ng_local; ++row) {
        EXPECT_EQ(local_glb[row], golden_glb[row]) << label << " glb row " << row;
        EXPECT_EQ(g_index_fft[row], golden_fft[row]) << label << " fft row " << row;
        EXPECT_EQ(g_index_grid[row], golden_grid[row]) << label << " grid row " << row;
        for (std::size_t direction = 0; direction < 3U; ++direction) {
            EXPECT_EQ(local_miller[3U * row + direction], golden_miller[3U * row + direction])
                << label << " miller row " << row;
        }
        if (row > 0U) {
            EXPECT_LT(local_glb[row - 1U], local_glb[row]) << label << " glb 非严格升序";
        }
    }
}

//: ADR-0079 D3：C++ 校验函数收 caller-owned owner 计数工作区（测试侧临时分配）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool kernel_valid(const adm::FftGridRankPartition& part, const adm::PlanewaveParallelMapping& map,
                  const std::array<std::size_t, 3>& ngrid) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_kernel_valid(part, map, ngrid[0], ngrid[1], ngrid[2], ns_counted);
}

bool transpose_layout_valid(const adm::PlanewaveParallelMapping& map,
                            const adm::FftGridRankPartition& part,
                            const std::array<std::size_t, 3>& ngrid, std::span<const Int> columns) {
    std::vector<char> taken(ngrid[0] * ngrid[1], 0);
    std::vector<std::size_t> locals(part.ns_local, 0U);
    std::vector<std::size_t> counts(part.nrank, 0U);
    return adm::is_transpose_layout_valid(map, part, ngrid[0], ngrid[1], ngrid[2], columns, taken,
                                          locals, counts);
}

// caller 机械装填 T003（nk=1, ngmax=ng_local）后四校验器须全 true。
void check_filled_mapping(const adm::FftGridRankPartition& part, std::span<const Int> columns,
                          std::size_t ng_local, const std::vector<Int>& local_glb,
                          const std::vector<Int>& local_miller, const std::vector<Int>& g_index_fft,
                          const std::vector<Int>& g_index_grid,
                          const std::array<std::size_t, 3>& ngrid) {
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1U, ng_local);
    map.g_miller_index.assign(local_miller.begin(),
                              local_miller.begin() + static_cast<std::ptrdiff_t>(3U * ng_local));
    map.g_index_glb.assign(local_glb.begin(),
                           local_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_fft.assign(g_index_fft.begin(),
                           g_index_fft.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_grid.assign(g_index_grid.begin(),
                            g_index_grid.begin() + static_cast<std::ptrdiff_t>(ng_local));
    EXPECT_TRUE(adm::is_mapping_valid(map));
    EXPECT_TRUE(adm::mapping_fits_partition(map, part));
    EXPECT_TRUE(transpose_layout_valid(map, part, ngrid, columns));
    if (part.nrank <= ngrid[2]) {
        EXPECT_TRUE(kernel_valid(part, map, ngrid));
    }
}

std::vector<Int> full_stick_columns(std::size_t nstick, std::size_t ngrid_y) {
    std::vector<Int> columns(2U * nstick, 0);
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        columns[2U * istick] = static_cast<Int>(istick / ngrid_y);
        columns[2U * istick + 1U] = static_cast<Int>(istick % ngrid_y);
    }
    return columns;
}

} // namespace

// 主门：每 rank 的 parent_stick / 逐 k 四表 / fullmesh 四表与独立 numpy golden 逐项精确相等。
TEST(PlanewaveLayoutTest, MatchesGolden) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/planewave_layout/cases.txt";
    std::ifstream stream(path);
    ASSERT_TRUE(stream) << path;

    std::size_t version = 0;
    ASSERT_TRUE(read_marker(stream, "version"));
    ASSERT_TRUE(read_size(stream, version));
    ASSERT_EQ(version, 1U);
    std::size_t case_count = 0;
    ASSERT_TRUE(read_marker(stream, "cases"));
    ASSERT_TRUE(read_size(stream, case_count));
    ASSERT_EQ(case_count, 8U);

    const adm::CommunicationDomain cd;
    std::size_t zero_row_count = 0;
    std::size_t zero_stick_count = 0;

    for (std::size_t icase = 0; icase < case_count; ++icase) {
        ASSERT_TRUE(read_marker(stream, "case"));
        std::string case_name;
        ASSERT_TRUE(read_token(stream, case_name)) << case_name;
        std::array<std::size_t, 3> ngrid = {0, 0, 0};
        ASSERT_TRUE(read_marker(stream, "ngrid"));
        for (std::size_t& axis_size : ngrid) {
            ASSERT_TRUE(read_size(stream, axis_size)) << case_name;
        }
        const std::size_t nstick = ngrid[0] * ngrid[1];
        const std::size_t npt = nstick * ngrid[2];

        std::size_t nk = 0;
        ASSERT_TRUE(read_marker(stream, "nk"));
        ASSERT_TRUE(read_size(stream, nk)) << case_name;
        std::vector<std::vector<Int>> sphere_index(nk);
        std::vector<std::vector<Int>> sphere_miller(nk);
        for (std::size_t ik = 0; ik < nk; ++ik) {
            ASSERT_TRUE(read_marker(stream, "kblock"));
            std::size_t ik_read = 0;
            std::size_t ng_k = 0;
            ASSERT_TRUE(read_size(stream, ik_read));
            ASSERT_TRUE(read_size(stream, ng_k));
            ASSERT_EQ(ik_read, ik) << case_name;
            std::vector<Int> fft;
            std::vector<Int> grid;
            ASSERT_TRUE(read_rows(stream, "row", ng_k, false, sphere_index[ik], sphere_miller[ik],
                                  fft, grid))
                << case_name;
            for (std::size_t row = 0; row < ng_k; ++row) {
                ASSERT_GE(sphere_index[ik][row], 0) << case_name;
                ASSERT_LT(static_cast<std::size_t>(sphere_index[ik][row]), npt) << case_name;
                if (row > 0U) {
                    ASSERT_LT(sphere_index[ik][row - 1U], sphere_index[ik][row]) << case_name;
                }
            }
        }

        std::size_t ns_union = 0;
        ASSERT_TRUE(read_marker(stream, "union"));
        ASSERT_TRUE(read_size(stream, ns_union)) << case_name;
        std::vector<Int> columns(2U * ns_union, 0);
        std::vector<std::size_t> union_lengths(ns_union, 0U);
        for (std::size_t istick = 0; istick < ns_union; ++istick) {
            ASSERT_TRUE(read_marker(stream, "stick"));
            ASSERT_TRUE(read_int32(stream, columns[2U * istick])) << case_name;
            ASSERT_TRUE(read_int32(stream, columns[2U * istick + 1U])) << case_name;
            ASSERT_TRUE(read_size(stream, union_lengths[istick])) << case_name;
        }
        std::vector<Int> expected_parent(nstick, 0);
        ASSERT_TRUE(read_marker(stream, "parent"));
        ASSERT_TRUE(read_int32s(stream, expected_parent)) << case_name;

        std::vector<Int> parent_table(nstick, SENTINEL_INDEX);
        ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, parent_table)) << case_name;
        EXPECT_EQ(parent_table, expected_parent) << case_name;
        for (std::size_t istick = 0; istick < ns_union; ++istick) {
            const auto global_stick = static_cast<std::size_t>(columns[2U * istick]) * ngrid[1] +
                                      static_cast<std::size_t>(columns[2U * istick + 1U]);
            EXPECT_EQ(parent_table[global_stick], static_cast<Int>(istick)) << case_name;
        }
        std::size_t union_rows = 0;
        for (const std::size_t length : union_lengths) {
            union_rows += length;
        }

        const std::vector<Int> full_columns = full_stick_columns(nstick, ngrid[1]);
        const std::vector<std::size_t> full_lengths(nstick, ngrid[2]);
        const std::array<std::size_t, 3> rank_counts = {1U, 2U, 4U};
        for (const std::size_t nrank : rank_counts) {
            ASSERT_TRUE(read_marker(stream, "rank"));
            std::size_t nrank_read = 0;
            ASSERT_TRUE(read_size(stream, nrank_read));
            ASSERT_EQ(nrank_read, nrank) << case_name;
            // 用例网格须满足 nrank<=nz，四校验器里的 FFT 内核门才在全部 nrank 下生效。
            ASSERT_LE(nrank, ngrid[2]) << case_name;
            std::vector<Int> wave_owner(ns_union, 0);
            std::vector<Int> density_owner(nstick, 0);
            ASSERT_TRUE(read_marker(stream, "wave_owner"));
            ASSERT_TRUE(read_int32s(stream, wave_owner)) << case_name;
            ASSERT_TRUE(read_marker(stream, "density_owner"));
            ASSERT_TRUE(read_int32s(stream, density_owner)) << case_name;

            std::vector<adm::FftGridRankPartition> wave_parts(nrank);
            std::vector<adm::FftGridRankPartition> density_parts(nrank);
            std::size_t wave_rows_total = 0;
            for (std::size_t irank = 0; irank < nrank; ++irank) {
                wave_parts[irank] =
                    adm::build_fft_partition_balanced(union_lengths, ngrid[2], nrank, irank);
                ASSERT_TRUE(partition_valid(wave_parts[irank])) << case_name;
                EXPECT_EQ(wave_parts[irank].stick_owner, wave_owner) << case_name;
                density_parts[irank] = adm::build_fft_partition_inherit(
                    full_lengths, parent_table, wave_parts[irank], ngrid[2], nrank, irank);
                ASSERT_TRUE(partition_valid(density_parts[irank])) << case_name;
                EXPECT_EQ(density_parts[irank].stick_owner, density_owner) << case_name;
                EXPECT_EQ(density_parts[irank].ns_total, nstick) << case_name;
                EXPECT_EQ(density_parts[irank].ng_local, density_parts[irank].ns_local * ngrid[2])
                    << case_name;
                wave_rows_total += wave_parts[irank].ng_local;
                for (std::size_t istick = 0; istick < nstick; ++istick) {
                    if (parent_table[istick] >= 0) {
                        EXPECT_EQ(density_owner[istick],
                                  wave_owner[static_cast<std::size_t>(parent_table[istick])])
                            << case_name << " present 棒 owner 必须继承";
                    }
                }
            }
            if (union_rows < npt) {
                EXPECT_LT(wave_rows_total, npt) << case_name;
            }

            for (std::size_t irank = 0; irank < nrank; ++irank) {
                const std::string label = case_name + " rank=" + std::to_string(nrank) +
                                          " irank=" + std::to_string(irank);
                ASSERT_TRUE(read_marker(stream, "irank"));
                std::size_t irank_read = 0;
                std::size_t ns_local_expected = 0;
                std::size_t ng_total_expected = 0;
                ASSERT_TRUE(read_size(stream, irank_read));
                ASSERT_TRUE(read_size(stream, ns_local_expected));
                ASSERT_TRUE(read_size(stream, ng_total_expected));
                ASSERT_EQ(irank_read, irank) << label;
                EXPECT_EQ(wave_parts[irank].ns_local, ns_local_expected) << label;
                EXPECT_EQ(wave_parts[irank].ng_local, ng_total_expected) << label;
                if (ns_local_expected == 0U) {
                    ++zero_stick_count;
                }

                for (std::size_t ik = 0; ik < nk; ++ik) {
                    ASSERT_TRUE(read_marker(stream, "klocal"));
                    std::size_t ik_read = 0;
                    std::size_t ng_expected = 0;
                    ASSERT_TRUE(read_size(stream, ik_read));
                    ASSERT_TRUE(read_size(stream, ng_expected));
                    ASSERT_EQ(ik_read, ik) << label;
                    std::vector<Int> golden_glb;
                    std::vector<Int> golden_miller;
                    std::vector<Int> golden_fft;
                    std::vector<Int> golden_grid;
                    ASSERT_TRUE(read_rows(stream, "krow", ng_expected, true, golden_glb,
                                          golden_miller, golden_fft, golden_grid))
                        << label;

                    const std::size_t ng_k = sphere_index[ik].size();
                    std::vector<Int> local_glb(ng_k + TAIL, SENTINEL_INDEX);
                    std::vector<Int> local_miller(3U * ng_k + 3U * TAIL, SENTINEL_INDEX);
                    std::vector<Int> local_fft(ng_k + TAIL, SENTINEL_INDEX);
                    std::vector<Int> local_grid(ng_k + TAIL, SENTINEL_INDEX);
                    std::size_t ng_local = SENTINEL_COUNT;
                    ASSERT_TRUE(adm::calc_k_local_mapping(
                        sphere_index[ik], sphere_miller[ik], columns, wave_parts[irank], ngrid,
                        local_glb, local_miller, local_fft, local_grid, ng_local))
                        << label << " k=" << ik;
                    EXPECT_EQ(ng_local, ng_expected) << label << " k=" << ik;
                    if (ng_local != ng_expected) {
                        continue;
                    }
                    expect_rows(ng_local, local_glb, local_miller, local_fft, local_grid,
                                golden_glb, golden_miller, golden_fft, golden_grid,
                                label + " k=" + std::to_string(ik));
                    expect_tail(local_glb, ng_local, SENTINEL_INDEX, label);
                    expect_tail(local_fft, ng_local, SENTINEL_INDEX, label);
                    expect_tail(local_grid, ng_local, SENTINEL_INDEX, label);
                    for (std::size_t index = 3U * ng_local; index < local_miller.size(); ++index) {
                        EXPECT_EQ(local_miller[index], SENTINEL_INDEX) << label << " miller 尾哨兵";
                    }
                    // 纯 C++ 不变量：local_miller 逐位等于输入对应行；fft 行号 < ns_local。
                    for (std::size_t source = 0; source < ng_local; ++source) {
                        const auto found = std::lower_bound(
                            sphere_index[ik].begin(), sphere_index[ik].end(), local_glb[source]);
                        ASSERT_TRUE(found != sphere_index[ik].end() && *found == local_glb[source])
                            << label << " 本地行不在输入球块";
                        const std::size_t origin =
                            static_cast<std::size_t>(found - sphere_index[ik].begin());
                        for (std::size_t direction = 0; direction < 3U; ++direction) {
                            EXPECT_EQ(local_miller[3U * source + direction],
                                      sphere_miller[ik][3U * origin + direction])
                                << label << " miller 必须等于输入行";
                        }
                        EXPECT_LT(static_cast<std::size_t>(local_fft[source]) / ngrid[2],
                                  wave_parts[irank].ns_local)
                            << label << " g_index_fft/nz 越界";
                    }
                    if (ns_local_expected > 0U && ng_expected == 0U) {
                        ++zero_row_count;
                    }
                    check_filled_mapping(wave_parts[irank], columns, ng_local, local_glb,
                                         local_miller, local_fft, local_grid, ngrid);
                }

                ASSERT_TRUE(read_marker(stream, "fullmesh"));
                std::size_t ng_full_expected = 0;
                ASSERT_TRUE(read_size(stream, ng_full_expected));
                std::vector<Int> golden_glb;
                std::vector<Int> golden_miller;
                std::vector<Int> golden_fft;
                std::vector<Int> golden_grid;
                ASSERT_TRUE(read_rows(stream, "frow", ng_full_expected, true, golden_glb,
                                      golden_miller, golden_fft, golden_grid))
                    << label;
                std::vector<Int> local_glb(npt + TAIL, SENTINEL_INDEX);
                std::vector<Int> local_miller(3U * npt + 3U * TAIL, SENTINEL_INDEX);
                std::vector<Int> local_fft(npt + TAIL, SENTINEL_INDEX);
                std::vector<Int> local_grid(npt + TAIL, SENTINEL_INDEX);
                std::size_t ng_local = SENTINEL_COUNT;
                ASSERT_TRUE(adm::calc_full_grid_mapping(density_parts[irank], ngrid, local_glb,
                                                        local_miller, local_fft, local_grid,
                                                        ng_local))
                    << label;
                EXPECT_EQ(ng_local, ng_full_expected) << label;
                EXPECT_EQ(ng_local, density_parts[irank].ng_local) << label;
                if (ng_local != ng_full_expected) {
                    continue;
                }
                expect_rows(ng_local, local_glb, local_miller, local_fft, local_grid, golden_glb,
                            golden_miller, golden_fft, golden_grid, label + " fullmesh");
                expect_tail(local_glb, ng_local, SENTINEL_INDEX, label);
                expect_tail(local_fft, ng_local, SENTINEL_INDEX, label);
                expect_tail(local_grid, ng_local, SENTINEL_INDEX, label);
                for (std::size_t index = 3U * ng_local; index < local_miller.size(); ++index) {
                    EXPECT_EQ(local_miller[index], SENTINEL_INDEX) << label << " miller 尾哨兵";
                }
                check_filled_mapping(density_parts[irank], full_columns, ng_local, local_glb,
                                     local_miller, local_fft, local_grid, ngrid);
            }

            // MPI 运行时集合门：本 rank 视角的本地行必须无重漏地划分全局集合。
            if (nrank != static_cast<std::size_t>(cd.size())) {
                continue;
            }
            const std::size_t self_rank = static_cast<std::size_t>(cd.rank());
            for (std::size_t ik = 0; ik < nk; ++ik) {
                const std::size_t ng_k = sphere_index[ik].size();
                std::vector<Int> local_glb(ng_k + TAIL, SENTINEL_INDEX);
                std::vector<Int> local_miller(3U * ng_k + 3U * TAIL, SENTINEL_INDEX);
                std::vector<Int> local_fft(ng_k + TAIL, SENTINEL_INDEX);
                std::vector<Int> local_grid(ng_k + TAIL, SENTINEL_INDEX);
                std::size_t ng_local = SENTINEL_COUNT;
                ASSERT_TRUE(adm::calc_k_local_mapping(
                    sphere_index[ik], sphere_miller[ik], columns, wave_parts[self_rank], ngrid,
                    local_glb, local_miller, local_fft, local_grid, ng_local));
                std::size_t total = 0;
                adm::allreduce(cd, &ng_local, &total, 1U);
                EXPECT_EQ(total, ng_k) << case_name << " Σng_local != ng_k k=" << ik;
                std::vector<Int> published(
                    local_glb.begin(), local_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
                std::vector<Int> gathered = all_gatherv(cd, published);
                std::vector<Int> sphere_copy = sphere_index[ik];
                std::sort(gathered.begin(), gathered.end());
                EXPECT_EQ(gathered, sphere_copy) << case_name << " gather 重或漏 k=" << ik;
            }
            std::vector<Int> full_glb(npt + TAIL, SENTINEL_INDEX);
            std::vector<Int> full_miller(3U * npt + 3U * TAIL, SENTINEL_INDEX);
            std::vector<Int> full_fft(npt + TAIL, SENTINEL_INDEX);
            std::vector<Int> full_grid(npt + TAIL, SENTINEL_INDEX);
            std::size_t ng_full = SENTINEL_COUNT;
            ASSERT_TRUE(adm::calc_full_grid_mapping(density_parts[self_rank], ngrid, full_glb,
                                                    full_miller, full_fft, full_grid, ng_full));
            std::size_t total_full = 0;
            adm::allreduce(cd, &ng_full, &total_full, 1U);
            EXPECT_EQ(total_full, npt) << case_name << " Σ fullmesh ng_local != npt";
            std::vector<Int> published_full(
                full_glb.begin(), full_glb.begin() + static_cast<std::ptrdiff_t>(ng_full));
            std::vector<Int> gathered_full = all_gatherv(cd, published_full);
            std::sort(gathered_full.begin(), gathered_full.end());
            std::vector<Int> expect_full(npt, 0);
            for (std::size_t index = 0; index < npt; ++index) {
                expect_full[index] = static_cast<Int>(index);
            }
            EXPECT_EQ(gathered_full, expect_full) << case_name << " fullmesh gather 重或漏";
        }
    }
    EXPECT_GT(zero_row_count, 0U) << "用例集必须含某 rank 有棒而某 k 零行";
    EXPECT_GT(zero_stick_count, 0U) << "用例集必须含零棒 rank";
}

// 反例：全部 false 且输出（含 ng_local）保持哨兵，不发布部分结果。
TEST(PlanewaveLayoutTest, RejectsInvalidInputs) {
    const std::array<std::size_t, 3> ngrid = {2, 2, 2};
    const std::size_t npt = 8;
    const std::size_t nstick = 4;
    const std::vector<Int> columns = {0, 0, 0, 1, 1, 0};
    const std::vector<std::size_t> union_lengths = {2, 2, 2};
    const adm::FftGridRankPartition wave =
        adm::build_fft_partition_balanced(union_lengths, ngrid[2], 2, 0);
    const adm::FftGridRankPartition wave_other =
        adm::build_fft_partition_balanced(union_lengths, ngrid[2], 2, 1);
    ASSERT_TRUE(partition_valid(wave));
    ASSERT_TRUE(partition_valid(wave_other));
    const std::vector<Int> sphere_glb = {0, 1, 2, 3, 4, 5};
    const std::vector<Int> sphere_miller(3U * sphere_glb.size(), 0);
    const std::size_t ng_k = sphere_glb.size();

    const auto fresh = [](std::size_t size) { return std::vector<Int>(size, SENTINEL_INDEX); };
    std::vector<Int> local_glb = fresh(ng_k + TAIL);
    std::vector<Int> local_miller = fresh(3U * ng_k + 3U * TAIL);
    std::vector<Int> local_fft = fresh(ng_k + TAIL);
    std::vector<Int> local_grid = fresh(ng_k + TAIL);

    const auto reset_k = [&]() {
        std::fill(local_glb.begin(), local_glb.end(), SENTINEL_INDEX);
        std::fill(local_miller.begin(), local_miller.end(), SENTINEL_INDEX);
        std::fill(local_fft.begin(), local_fft.end(), SENTINEL_INDEX);
        std::fill(local_grid.begin(), local_grid.end(), SENTINEL_INDEX);
    };
    const auto expect_k_unchanged = [&]() {
        expect_tail(local_glb, 0U, SENTINEL_INDEX, "拒绝后 local_glb");
        expect_tail(local_miller, 0U, SENTINEL_INDEX, "拒绝后 local_miller");
        expect_tail(local_fft, 0U, SENTINEL_INDEX, "拒绝后 g_index_fft");
        expect_tail(local_grid, 0U, SENTINEL_INDEX, "拒绝后 g_index_grid");
    };

    std::size_t ng_local = SENTINEL_COUNT;
    ASSERT_TRUE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          ng_local));
    EXPECT_EQ(ng_local, wave.ng_local);
    EXPECT_EQ(ng_local, 4U);
    EXPECT_EQ(local_glb[0], 0);
    EXPECT_EQ(local_glb[1], 1);
    EXPECT_EQ(local_glb[2], 4);
    EXPECT_EQ(local_glb[3], 5);
    EXPECT_EQ(local_fft[2], 1 * 2 + 0);          // local_row=1 → fft = 1*nz + iz(0)
    EXPECT_EQ(local_grid[2], 0 * 4 + 0 * 2 + 1); // iz*nx*ny + iy*nx + ix = 棒 (1,0)

    // 零行 rank（有棒但该 k 无行）：合法且不写表。
    reset_k();
    ng_local = SENTINEL_COUNT;
    const std::vector<Int> rank1_sphere = {0, 1, 4, 5};
    const std::vector<Int> rank1_miller(3U * rank1_sphere.size(), 0);
    ASSERT_TRUE(adm::calc_k_local_mapping(rank1_sphere, rank1_miller, columns, wave_other, ngrid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          ng_local));
    EXPECT_EQ(ng_local, 0U);
    expect_k_unchanged();

    {
        const std::array<std::size_t, 3> short_grid = {2, 2};
        ng_local = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, short_grid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        const std::array<std::size_t, 3> zero_grid = {2, 0, 2};
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, zero_grid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        expect_k_unchanged();
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        const std::array<std::size_t, 3> huge_grid = {
            static_cast<std::size_t>(std::numeric_limits<Int>::max()) + 2U, 1, 1};
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, huge_grid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        const std::vector<Int> no_index;
        const std::vector<Int> no_miller;
        EXPECT_FALSE(adm::calc_k_local_mapping(no_index, no_miller, columns, wave, ngrid, local_glb,
                                               local_miller, local_fft, local_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        const std::size_t cramped_miller = 3U * ng_k - 1U;
        const std::vector<Int> short_miller(cramped_miller);
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, short_miller, columns, wave, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_columns(columns.begin(), columns.end() - 1);
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, short_columns, wave,
                                               ngrid, local_glb, local_miller, local_fft,
                                               local_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> unsorted = columns;
        std::swap(unsorted[0], unsorted[4]);
        std::swap(unsorted[1], unsorted[5]); // 棒 (0,0) 与 (1,0) 换位 → 全局棒号降序
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, unsorted, wave, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> out_of_range = columns;
        out_of_range[2] = 2; // column_x = 2 >= ngrid_x
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, out_of_range, wave, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> unsorted_index = sphere_glb;
        std::swap(unsorted_index[0], unsorted_index[1]);
        EXPECT_FALSE(adm::calc_k_local_mapping(unsorted_index, sphere_miller, columns, wave, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> out_of_range_index = sphere_glb;
        out_of_range_index[0] = static_cast<Int>(npt);
        EXPECT_FALSE(adm::calc_k_local_mapping(out_of_range_index, sphere_miller, columns, wave,
                                               ngrid, local_glb, local_miller, local_fft,
                                               local_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> negative_index = sphere_glb;
        negative_index[0] = -1;
        EXPECT_FALSE(adm::calc_k_local_mapping(negative_index, sphere_miller, columns, wave, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        // 输入棒不在并集表：棒 3 = (1,1) 不在 columns。
        const std::vector<Int> outside_index = {6};
        const std::vector<Int> outside_miller(3U, 0);
        EXPECT_FALSE(adm::calc_k_local_mapping(outside_index, outside_miller, columns, wave, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
        expect_k_unchanged();
    }
    {
        adm::FftGridRankPartition invalid = wave;
        invalid.nrank = 0;
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, invalid, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        adm::FftGridRankPartition invalid = wave;
        invalid.irank = invalid.nrank;
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, invalid, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        adm::FftGridRankPartition invalid = wave;
        invalid.stick_owner[0] = 2; // owner >= nrank
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, invalid, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        adm::FftGridRankPartition invalid = wave;
        invalid.ns_per_rank[0] += 1; // 计数漂移
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, invalid, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        // 输入与划分不一致：ng_local 上限被压低到低于实际保留行数。
        adm::FftGridRankPartition cramped = wave;
        cramped.ng_per_rank[0] = cramped.ns_local;
        cramped.ng_local = cramped.ns_local;
        ASSERT_TRUE(partition_valid(cramped));
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, cramped, ngrid,
                                               local_glb, local_miller, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_glb = fresh(ng_k - 1U);
        std::vector<Int> short_miller_out = fresh(3U * ng_k);
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                               short_glb, short_miller_out, local_fft, local_grid,
                                               ng_local));
        expect_tail(short_glb, 0U, SENTINEL_INDEX, "容量不足 local_glb");
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_miller_out = fresh(3U * ng_k - 1U);
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                               local_glb, short_miller_out, local_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_fft = fresh(ng_k - 1U);
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                               local_glb, local_miller, short_fft, local_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_grid = fresh(ng_k - 1U);
        EXPECT_FALSE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                               local_glb, local_miller, local_fft, short_grid,
                                               ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }

    // ---- calc_parent_stick_table ----
    std::vector<Int> parent_table(nstick, SENTINEL_INDEX);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, parent_table));
    EXPECT_EQ(parent_table[0], 0);
    EXPECT_EQ(parent_table[1], 1);
    EXPECT_EQ(parent_table[2], 2);
    EXPECT_EQ(parent_table[3], -1);
    {
        std::vector<Int> short_parent = fresh(nstick - 1U);
        EXPECT_FALSE(adm::calc_parent_stick_table(columns, ngrid, short_parent));
        expect_tail(short_parent, 0U, SENTINEL_INDEX, "parent 容量不符");
    }
    // 拒绝路径不得写调用者表：每次先复位哨兵再调用。
    std::fill(parent_table.begin(), parent_table.end(), SENTINEL_INDEX);
    {
        const std::array<std::size_t, 3> zero_grid = {2, 2, 0};
        EXPECT_FALSE(adm::calc_parent_stick_table(columns, zero_grid, parent_table));
        expect_tail(parent_table, 0U, SENTINEL_INDEX, "parent 拒绝后");
    }
    {
        std::vector<Int> unsorted = columns;
        std::swap(unsorted[0], unsorted[4]);
        std::swap(unsorted[1], unsorted[5]); // 全局棒号降序，非法
        EXPECT_FALSE(adm::calc_parent_stick_table(unsorted, ngrid, parent_table));
        expect_tail(parent_table, 0U, SENTINEL_INDEX, "parent 拒绝后");
    }
    {
        std::vector<Int> out_of_range = columns;
        out_of_range[4] = 0;
        out_of_range[5] = 2; // column_y = 2 >= ngrid_y
        EXPECT_FALSE(adm::calc_parent_stick_table(out_of_range, ngrid, parent_table));
        expect_tail(parent_table, 0U, SENTINEL_INDEX, "parent 拒绝后");
    }
    {
        const std::vector<Int> no_columns;
        EXPECT_TRUE(adm::calc_parent_stick_table(no_columns, ngrid, parent_table));
        for (const Int value : parent_table) {
            EXPECT_EQ(value, -1) << "空并集必须全 -1";
        }
    }

    // ---- calc_full_grid_mapping ----
    std::vector<Int> expected_parent(nstick, -1);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, expected_parent));
    const std::vector<std::size_t> full_lengths(nstick, ngrid[2]);
    const adm::FftGridRankPartition density =
        adm::build_fft_partition_inherit(full_lengths, expected_parent, wave, ngrid[2], 2, 0);
    ASSERT_TRUE(partition_valid(density));
    const std::vector<Int> full_columns = full_stick_columns(nstick, ngrid[1]);
    std::vector<Int> full_glb = fresh(npt + TAIL);
    std::vector<Int> full_miller = fresh(3U * npt + 3U * TAIL);
    std::vector<Int> full_fft = fresh(npt + TAIL);
    std::vector<Int> full_grid = fresh(npt + TAIL);
    const auto reset_full = [&]() {
        std::fill(full_glb.begin(), full_glb.end(), SENTINEL_INDEX);
        std::fill(full_miller.begin(), full_miller.end(), SENTINEL_INDEX);
        std::fill(full_fft.begin(), full_fft.end(), SENTINEL_INDEX);
        std::fill(full_grid.begin(), full_grid.end(), SENTINEL_INDEX);
    };
    ng_local = SENTINEL_COUNT;
    ASSERT_TRUE(adm::calc_full_grid_mapping(density, ngrid, full_glb, full_miller, full_fft,
                                            full_grid, ng_local));
    EXPECT_EQ(ng_local, density.ng_local);
    EXPECT_EQ(ng_local, density.ns_local * ngrid[2]);
    EXPECT_EQ(full_glb[0], 0);
    EXPECT_EQ(full_fft[0], 0);
    // 棒 (0,0) 的 iz=1：glb=1、grid=1*nx*ny+0=4、miller z = -1（偶数 Nyquist 取最负）。
    EXPECT_EQ(full_glb[1], 1);
    EXPECT_EQ(full_grid[1], 4);
    EXPECT_EQ(full_miller[5], -1);
    reset_full();
    {
        ng_local = SENTINEL_COUNT;
        EXPECT_FALSE(adm::calc_full_grid_mapping(wave, ngrid, full_glb, full_miller, full_fft,
                                                 full_grid, ng_local));
        expect_tail(full_glb, 0U, SENTINEL_INDEX, "full 拒绝后");
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        adm::FftGridRankPartition wrong_count = density;
        wrong_count.ng_per_rank[0] += 1;
        wrong_count.ng_local += 1;
        ASSERT_TRUE(partition_valid(wrong_count));
        EXPECT_FALSE(adm::calc_full_grid_mapping(wrong_count, ngrid, full_glb, full_miller,
                                                 full_fft, full_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        adm::FftGridRankPartition invalid = density;
        invalid.irank = invalid.nrank;
        EXPECT_FALSE(adm::calc_full_grid_mapping(invalid, ngrid, full_glb, full_miller, full_fft,
                                                 full_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        const std::array<std::size_t, 3> zero_grid = {0, 2, 2};
        EXPECT_FALSE(adm::calc_full_grid_mapping(density, zero_grid, full_glb, full_miller,
                                                 full_fft, full_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        // 容量门按 part.ng_local（= ns_local*nz）判定，非全网格点数。
        const std::size_t short_capacity = density.ng_local - 1U;
        std::vector<Int> short_glb = fresh(short_capacity);
        EXPECT_FALSE(adm::calc_full_grid_mapping(density, ngrid, short_glb, full_miller, full_fft,
                                                 full_grid, ng_local));
        expect_tail(short_glb, 0U, SENTINEL_INDEX, "full 容量不足");
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_miller = fresh(3U * (density.ng_local - 1U));
        EXPECT_FALSE(adm::calc_full_grid_mapping(density, ngrid, full_glb, short_miller, full_fft,
                                                 full_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_fft = fresh(density.ng_local - 1U);
        EXPECT_FALSE(adm::calc_full_grid_mapping(density, ngrid, full_glb, full_miller, short_fft,
                                                 full_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
    {
        std::vector<Int> short_grid = fresh(density.ng_local - 1U);
        EXPECT_FALSE(adm::calc_full_grid_mapping(density, ngrid, full_glb, full_miller, full_fft,
                                                 short_grid, ng_local));
        EXPECT_EQ(ng_local, SENTINEL_COUNT);
    }
}

// 分层钉住：nrank>nz 时装配成功，但装填后 is_fft_kernel_valid 必须 false（nrank<=nz 为 true）。
TEST(PlanewaveLayoutTest, PinsKernelGateAboveZPlanes) {
    const std::array<std::size_t, 3> ngrid = {1, 2, 2};
    const std::vector<Int> columns = {0, 0, 0, 1};
    const std::vector<std::size_t> union_lengths = {2, 1};
    const std::vector<Int> sphere_glb = {0, 1, 2};
    const std::vector<Int> sphere_miller = {0, 0, 0, 0, 0, -1, 0, -1, 0};
    const std::vector<Int> full_columns = full_stick_columns(2, ngrid[1]);
    std::vector<Int> expected_parent(2, -1);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, expected_parent));
    const std::vector<std::size_t> full_lengths(2, ngrid[2]);
    const std::size_t npt = 2U * ngrid[2];

    const std::array<std::size_t, 2> rank_counts = {2U, 4U};
    for (const std::size_t nrank : rank_counts) {
        const std::size_t irank = 0;
        const adm::FftGridRankPartition wave =
            adm::build_fft_partition_balanced(union_lengths, ngrid[2], nrank, irank);
        ASSERT_TRUE(partition_valid(wave));
        std::vector<Int> local_glb(sphere_glb.size() + TAIL, SENTINEL_INDEX);
        std::vector<Int> local_miller(3U * sphere_glb.size() + 3U * TAIL, SENTINEL_INDEX);
        std::vector<Int> local_fft(sphere_glb.size() + TAIL, SENTINEL_INDEX);
        std::vector<Int> local_grid(sphere_glb.size() + TAIL, SENTINEL_INDEX);
        std::size_t ng_local = SENTINEL_COUNT;
        ASSERT_TRUE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                              local_glb, local_miller, local_fft, local_grid,
                                              ng_local))
            << "nrank=" << nrank;
        EXPECT_EQ(ng_local, wave.ng_local) << "nrank=" << nrank;

        const adm::FftGridRankPartition density = adm::build_fft_partition_inherit(
            full_lengths, expected_parent, wave, ngrid[2], nrank, irank);
        ASSERT_TRUE(partition_valid(density));
        std::vector<Int> full_glb(npt + TAIL, SENTINEL_INDEX);
        std::vector<Int> full_miller(3U * npt + 3U * TAIL, SENTINEL_INDEX);
        std::vector<Int> full_fft(npt + TAIL, SENTINEL_INDEX);
        std::vector<Int> full_grid(npt + TAIL, SENTINEL_INDEX);
        std::size_t ng_full = SENTINEL_COUNT;
        ASSERT_TRUE(adm::calc_full_grid_mapping(density, ngrid, full_glb, full_miller, full_fft,
                                                full_grid, ng_full))
            << "nrank=" << nrank;
        EXPECT_EQ(ng_full, density.ng_local) << "nrank=" << nrank;

        adm::PlanewaveParallelMapping map;
        map.nk = 1;
        map.ngmax = ng_full;
        map.ng_per_k.assign(1U, ng_full);
        map.g_miller_index.assign(full_miller.begin(),
                                  full_miller.begin() + static_cast<std::ptrdiff_t>(3U * ng_full));
        map.g_index_glb.assign(full_glb.begin(),
                               full_glb.begin() + static_cast<std::ptrdiff_t>(ng_full));
        map.g_index_fft.assign(full_fft.begin(),
                               full_fft.begin() + static_cast<std::ptrdiff_t>(ng_full));
        map.g_index_grid.assign(full_grid.begin(),
                                full_grid.begin() + static_cast<std::ptrdiff_t>(ng_full));
        EXPECT_TRUE(adm::is_mapping_valid(map)) << "nrank=" << nrank;
        EXPECT_TRUE(adm::mapping_fits_partition(map, density)) << "nrank=" << nrank;
        EXPECT_TRUE(transpose_layout_valid(map, density, ngrid, full_columns)) << "nrank=" << nrank;
        EXPECT_EQ(kernel_valid(density, map, ngrid), nrank <= ngrid[2])
            << "nrank=" << nrank << " nz=" << ngrid[2];
    }
}

// 重复调用：不同 ngrid/k 后回到原输入，结果一致且输出视图外尾哨兵不变。
TEST(PlanewaveLayoutTest, RepeatedCallsKeepTail) {
    const std::array<std::size_t, 3> ngrid = {2, 2, 2};
    const std::vector<Int> columns = {0, 0, 0, 1, 1, 0};
    const std::vector<std::size_t> union_lengths = {2, 2, 2};
    const adm::FftGridRankPartition wave =
        adm::build_fft_partition_balanced(union_lengths, ngrid[2], 2, 0);
    const std::vector<Int> sphere_glb = {0, 1, 2, 3, 4, 5};
    const std::vector<Int> sphere_miller(3U * sphere_glb.size(), 0);
    const std::size_t ng_k = sphere_glb.size();
    std::vector<Int> local_glb(ng_k + TAIL, SENTINEL_INDEX);
    std::vector<Int> local_miller(3U * ng_k + 3U * TAIL, SENTINEL_INDEX);
    std::vector<Int> local_fft(ng_k + TAIL, SENTINEL_INDEX);
    std::vector<Int> local_grid(ng_k + TAIL, SENTINEL_INDEX);
    std::size_t ng_local = SENTINEL_COUNT;

    ASSERT_TRUE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          ng_local));
    EXPECT_EQ(ng_local, wave.ng_local);
    const std::vector<Int> first_glb = local_glb;
    const std::vector<Int> first_fft = local_fft;
    const std::vector<Int> first_grid = local_grid;
    const std::vector<Int> first_miller = local_miller;

    // 换到棒 1 的行（本 rank 零行）：不写表，上一结果原样保留。
    const std::vector<Int> stick1_sphere = {2, 3};
    const std::vector<Int> stick1_miller(3U * stick1_sphere.size(), 0);
    ASSERT_TRUE(adm::calc_k_local_mapping(stick1_sphere, stick1_miller, columns, wave, ngrid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          ng_local));
    EXPECT_EQ(ng_local, 0U);
    EXPECT_EQ(local_glb, first_glb);
    EXPECT_EQ(local_fft, first_fft);
    EXPECT_EQ(local_grid, first_grid);
    EXPECT_EQ(local_miller, first_miller);

    // 换网格大小再回来：结果与首轮一致、尾哨兵不变。
    const std::array<std::size_t, 3> other_grid = {2, 2, 1};
    std::size_t other_local = SENTINEL_COUNT;
    const std::vector<Int> single_sphere = {0};
    const std::vector<Int> single_miller(3U, 0);
    ASSERT_TRUE(adm::calc_k_local_mapping(single_sphere, single_miller, columns, wave, other_grid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          other_local));
    ASSERT_TRUE(adm::calc_k_local_mapping(sphere_glb, sphere_miller, columns, wave, ngrid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          ng_local));
    EXPECT_EQ(ng_local, wave.ng_local);
    EXPECT_EQ(local_glb, first_glb);
    EXPECT_EQ(local_fft, first_fft);
    EXPECT_EQ(local_grid, first_grid);
    EXPECT_EQ(local_miller, first_miller);

    std::vector<Int> parent_table(4, SENTINEL_INDEX);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, parent_table));
    const std::vector<Int> first_parent = parent_table;
    const std::array<std::size_t, 3> other_grid_shape = {2, 2, 3};
    std::vector<Int> other_parent(4, SENTINEL_INDEX);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, other_grid_shape, other_parent));
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, parent_table));
    EXPECT_EQ(parent_table, first_parent);
}
