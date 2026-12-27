#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <fftw3.h>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"

// ADR-0035 两布局 caller 侧 setup 契约：一个共享 slab_work、两个独立 stick_work、两套 plans、
// 一对按密度布局 sizing 的 send/recv；plans 跨 k 复用（换 map 不重建），零棒 rank 槽位与尺寸门。
// 本文件只演示并钉住既有 API 的 caller 用法，不做任何 FFT 数值消费。

namespace {

using Int = std::int32_t;
using Complex = std::complex<double>;

constexpr Int SENTINEL_INDEX = -1;
constexpr std::size_t SENTINEL_TAIL = 1U;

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

bool consume_int32s(std::ifstream& stream, std::size_t count) {
    Int value = 0;
    for (std::size_t index = 0; index < count; ++index) {
        if (!read_int32(stream, value)) {
            return false;
        }
    }
    return true;
}

bool consume_rows(std::ifstream& stream, const char* marker, std::size_t count, std::size_t width) {
    for (std::size_t row = 0; row < count; ++row) {
        if (!read_marker(stream, marker) || !consume_int32s(stream, width)) {
            return false;
        }
    }
    return true;
}

// 6a3 golden 的只读子集：网格维度、逐 k 球块、并集棒表（逐 rank golden 段只消费不比对）。
struct LayoutCase {
    std::string name;
    std::array<std::size_t, 3> ngrid = {0U, 0U, 0U};
    std::vector<std::vector<Int>> sphere_index;
    std::vector<std::vector<Int>> sphere_miller;
    std::vector<Int> columns;
    std::vector<std::size_t> union_lengths;
};

bool read_layout_cases(const std::string& path, std::vector<LayoutCase>& records) {
    std::ifstream stream(path);
    if (!stream) {
        return false;
    }
    std::size_t version = 0;
    std::size_t case_count = 0;
    if (!read_marker(stream, "version") || !read_size(stream, version) || version != 1U) {
        return false;
    }
    if (!read_marker(stream, "cases") || !read_size(stream, case_count)) {
        return false;
    }
    for (std::size_t icase = 0; icase < case_count; ++icase) {
        LayoutCase record;
        if (!read_marker(stream, "case") || !read_token(stream, record.name)) {
            return false;
        }
        if (!read_marker(stream, "ngrid")) {
            return false;
        }
        for (std::size_t& extent : record.ngrid) {
            if (!read_size(stream, extent)) {
                return false;
            }
        }
        const std::size_t nstick = record.ngrid[0] * record.ngrid[1];
        std::size_t nk = 0;
        if (!read_marker(stream, "nk") || !read_size(stream, nk)) {
            return false;
        }
        record.sphere_index.resize(nk);
        record.sphere_miller.resize(nk);
        for (std::size_t ik = 0; ik < nk; ++ik) {
            std::size_t ik_read = 0;
            std::size_t ng_k = 0;
            if (!read_marker(stream, "kblock") || !read_size(stream, ik_read) ||
                !read_size(stream, ng_k) || ik_read != ik) {
                return false;
            }
            record.sphere_index[ik].resize(ng_k);
            record.sphere_miller[ik].resize(3U * ng_k);
            for (std::size_t row = 0; row < ng_k; ++row) {
                if (!read_marker(stream, "row") ||
                    !read_int32(stream, record.sphere_index[ik][row])) {
                    return false;
                }
                for (std::size_t direction = 0; direction < 3U; ++direction) {
                    if (!read_int32(stream, record.sphere_miller[ik][3U * row + direction])) {
                        return false;
                    }
                }
            }
        }
        std::size_t ns_union = 0;
        if (!read_marker(stream, "union") || !read_size(stream, ns_union)) {
            return false;
        }
        record.columns.assign(2U * ns_union, 0);
        record.union_lengths.assign(ns_union, 0U);
        for (std::size_t istick = 0; istick < ns_union; ++istick) {
            if (!read_marker(stream, "stick") || !read_int32(stream, record.columns[2U * istick]) ||
                !read_int32(stream, record.columns[2U * istick + 1U]) ||
                !read_size(stream, record.union_lengths[istick])) {
                return false;
            }
        }
        if (!read_marker(stream, "parent") || !consume_int32s(stream, nstick)) {
            return false;
        }
        for (const std::size_t nrank : {1U, 2U, 4U}) {
            std::size_t nrank_read = 0;
            if (!read_marker(stream, "rank") || !read_size(stream, nrank_read) ||
                nrank_read != nrank) {
                return false;
            }
            if (!read_marker(stream, "wave_owner") || !consume_int32s(stream, ns_union) ||
                !read_marker(stream, "density_owner") || !consume_int32s(stream, nstick)) {
                return false;
            }
            for (std::size_t irank = 0; irank < nrank; ++irank) {
                if (!read_marker(stream, "irank") || !consume_int32s(stream, 3U)) {
                    return false;
                }
                for (std::size_t ik = 0; ik < nk; ++ik) {
                    std::size_t ik_read = 0;
                    std::size_t ng_expected = 0;
                    if (!read_marker(stream, "klocal") || !read_size(stream, ik_read) ||
                        !read_size(stream, ng_expected) || ik_read != ik ||
                        !consume_rows(stream, "krow", ng_expected, 6U)) {
                        return false;
                    }
                }
                std::size_t ng_full = 0;
                if (!read_marker(stream, "fullmesh") || !read_size(stream, ng_full) ||
                    !consume_rows(stream, "frow", ng_full, 6U)) {
                    return false;
                }
            }
        }
        records.push_back(record);
    }
    return true;
}

bool load_layout_cases(std::vector<LayoutCase>& records) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/planewave_layout/cases.txt";
    return read_layout_cases(path, records);
}

const LayoutCase* find_layout_case(const std::vector<LayoutCase>& records, const char* name) {
    for (const LayoutCase& record : records) {
        if (record.name == name) {
            return &record;
        }
    }
    return nullptr;
}

std::vector<Int> full_stick_columns(std::size_t nstick, std::size_t ngrid_y) {
    std::vector<Int> columns(2U * nstick, 0);
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        columns[2U * istick] = static_cast<Int>(istick / ngrid_y);
        columns[2U * istick + 1U] = static_cast<Int>(istick % ngrid_y);
    }
    return columns;
}

//: ADR-0079 D3：C++ 校验函数收 caller-owned owner 计数工作区（测试侧临时分配）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool kernel_valid(const adm::FftGridRankPartition& part, const adm::PlanewaveParallelMapping& map,
                  std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_kernel_valid(part, map, ngrid_x, ngrid_y, ngrid_z, ns_counted);
}

bool transpose_layout_valid(const adm::PlanewaveParallelMapping& map, const LayoutCase& record,
                            const adm::FftGridRankPartition& part, std::size_t ngrid_z,
                            std::span<const Int> columns) {
    std::vector<char> taken(record.ngrid[0] * record.ngrid[1], 0);
    std::vector<std::size_t> locals(part.ns_local, 0U);
    std::vector<std::size_t> counts(part.nrank, 0U);
    return adm::is_transpose_layout_valid(map, part, record.ngrid[0], record.ngrid[1], ngrid_z,
                                          columns, taken, locals, counts);
}

// 两布局划分（波函数 = 并集棒 balanced；密度 = 全网格 inherit），外加 parent_stick 表。
struct LayoutPartitions {
    adm::FftGridRankPartition wave;
    adm::FftGridRankPartition density;
    std::vector<Int> parent_table;
};

bool build_layout_partitions(const LayoutCase& record, std::size_t nrank, std::size_t irank,
                             LayoutPartitions& parts) {
    const std::size_t nstick = record.ngrid[0] * record.ngrid[1];
    parts.parent_table.assign(nstick, -1);
    if (!adm::calc_parent_stick_table(record.columns, record.ngrid, parts.parent_table)) {
        return false;
    }
    parts.wave =
        adm::build_fft_partition_balanced(record.union_lengths, record.ngrid[2], nrank, irank);
    const std::vector<std::size_t> full_lengths(nstick, record.ngrid[2]);
    parts.density = adm::build_fft_partition_inherit(full_lengths, parts.parent_table, parts.wave,
                                                     record.ngrid[2], nrank, irank);
    return partition_valid(parts.wave) && partition_valid(parts.density);
}

adm::PlanewaveParallelMapping make_single_k_mapping(const LayoutCase& record,
                                                    const adm::FftGridRankPartition& part,
                                                    std::size_t ik) {
    const std::size_t ng_k = record.sphere_index[ik].size();
    std::vector<Int> local_glb(ng_k + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_miller(3U * ng_k + 3U * SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_fft(ng_k + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_grid(ng_k + SENTINEL_TAIL, SENTINEL_INDEX);
    std::size_t ng_local = 0;
    EXPECT_TRUE(adm::calc_k_local_mapping(record.sphere_index[ik], record.sphere_miller[ik],
                                          record.columns, part, record.ngrid, local_glb,
                                          local_miller, local_fft, local_grid, ng_local));
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1U, ng_local);
    map.g_miller_index.assign(local_miller.begin(),
                              local_miller.begin() + static_cast<std::ptrdiff_t>(3U * ng_local));
    map.g_index_glb.assign(local_glb.begin(),
                           local_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_fft.assign(local_fft.begin(),
                           local_fft.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_grid.assign(local_grid.begin(),
                            local_grid.begin() + static_cast<std::ptrdiff_t>(ng_local));
    return map;
}

adm::PlanewaveParallelMapping make_density_mapping(const LayoutCase& record,
                                                   const adm::FftGridRankPartition& density) {
    const std::size_t npt = record.ngrid[0] * record.ngrid[1] * record.ngrid[2];
    std::vector<Int> local_glb(npt + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_miller(3U * npt + 3U * SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_fft(npt + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_grid(npt + SENTINEL_TAIL, SENTINEL_INDEX);
    std::size_t ng_local = 0;
    EXPECT_TRUE(adm::calc_full_grid_mapping(density, record.ngrid, local_glb, local_miller,
                                            local_fft, local_grid, ng_local));
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1U, ng_local);
    map.g_miller_index.assign(local_miller.begin(),
                              local_miller.begin() + static_cast<std::ptrdiff_t>(3U * ng_local));
    map.g_index_glb.assign(local_glb.begin(),
                           local_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_fft.assign(local_fft.begin(),
                           local_fft.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_grid.assign(local_grid.begin(),
                            local_grid.begin() + static_cast<std::ptrdiff_t>(ng_local));
    return map;
}

std::size_t count_nonnull_plans(const adm::Buffer<fftw_plan>& plans) {
    std::size_t count = 0;
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        if (plans.data()[slot] != nullptr) {
            ++count;
        }
    }
    return count;
}

// 一个 Buffer 内 4 槽两两互异；两个 Buffer 之间 8 槽也两两互异（null 槽跳过）。
void expect_distinct_plans(const adm::Buffer<fftw_plan>& plans, const std::string& label) {
    for (std::size_t left = 0; left < adm::FFT_PLAN_COUNT; ++left) {
        for (std::size_t right = left + 1U; right < adm::FFT_PLAN_COUNT; ++right) {
            if (plans.data()[left] == nullptr || plans.data()[right] == nullptr) {
                continue;
            }
            EXPECT_NE(plans.data()[left], plans.data()[right])
                << label << " 槽 " << left << " 与 " << right << " 必须是不同 plan";
        }
    }
}

void expect_distinct_between(const adm::Buffer<fftw_plan>& plans_a,
                             const adm::Buffer<fftw_plan>& plans_b, const std::string& label) {
    for (std::size_t slot_a = 0; slot_a < adm::FFT_PLAN_COUNT; ++slot_a) {
        for (std::size_t slot_b = 0; slot_b < adm::FFT_PLAN_COUNT; ++slot_b) {
            if (plans_a.data()[slot_a] == nullptr || plans_b.data()[slot_b] == nullptr) {
                continue;
            }
            EXPECT_NE(plans_a.data()[slot_a], plans_b.data()[slot_b])
                << label << " 两布局 plans 不得共享 plan 句柄";
        }
    }
}

// 方向槽位契约：z 槽 null ⟺ 本 rank 零棒；plane 槽恒非空。
void expect_slot_contract(const adm::Buffer<fftw_plan>& plans, std::size_t ns_local,
                          const std::string& label) {
    const bool sticks_present = ns_local > 0;
    EXPECT_NE(plans.data()[0], nullptr) << label << " 正向平面内槽必须非空";
    EXPECT_NE(plans.data()[2], nullptr) << label << " 逆向平面内槽必须非空";
    EXPECT_EQ(plans.data()[1] != nullptr, sticks_present) << label << " 正向 z 槽";
    EXPECT_EQ(plans.data()[3] != nullptr, sticks_present) << label << " 逆向 z 槽";
}

} // namespace

// 主门：两布局 caller-owned setup 形状（共享 slab、两 stick、两套 plans、一对 scratch）与槽位。
TEST(FftSetupLifecycleTest, PinsTwoLayoutSetupShape) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(load_layout_cases(records)) << "缺少 6a3 golden cases.txt";

    const std::array<const char*, 3> case_names = {"mp_2x2x2", "tiny_gamma", "left_handed"};
    for (const char* wanted : case_names) {
        const LayoutCase* record = find_layout_case(records, wanted);
        ASSERT_NE(record, nullptr) << wanted;
        const std::size_t nrank = static_cast<std::size_t>(cd.size());
        const std::size_t irank = static_cast<std::size_t>(cd.rank());
        ASSERT_LE(nrank, record->ngrid[2]) << wanted << " 每 rank 至少一层 z-slab";

        LayoutPartitions parts;
        ASSERT_TRUE(build_layout_partitions(*record, nrank, irank, parts)) << wanted;
        const std::size_t nstick = record->ngrid[0] * record->ngrid[1];
        const std::size_t stride_z = record->ngrid[2];

        EXPECT_EQ(parts.wave.nrank, nrank) << wanted;
        EXPECT_EQ(parts.wave.irank, irank) << wanted;
        EXPECT_EQ(parts.wave.ns_total, record->union_lengths.size()) << wanted;
        EXPECT_EQ(parts.density.ns_total, nstick) << wanted;
        EXPECT_EQ(parts.density.ng_local, parts.density.ns_local * stride_z) << wanted;
        EXPECT_EQ(parts.wave.nplane_local, parts.density.nplane_local)
            << wanted << " z-slab 计数与 stick 表无关 ⇒ 一个共享 slab_work";
        ASSERT_GT(parts.wave.nplane_local, 0U) << wanted;

        const std::size_t slab_count =
            parts.wave.nplane_local * record->ngrid[0] * record->ngrid[1];
        const std::size_t stick_wave_count = parts.wave.ns_local * stride_z;
        const std::size_t stick_density_count = parts.density.ns_local * stride_z;
        const std::size_t scratch_density =
            adm::fft_transpose_scratch_count(parts.density, stride_z);

        adm::Buffer<Complex> slab_work(slab_count);
        adm::Buffer<Complex> stick_wave(stick_wave_count);
        adm::Buffer<Complex> stick_density(stick_density_count);
        adm::Buffer<Complex> send_buf(scratch_density);
        adm::Buffer<Complex> recv_buf(scratch_density);
        adm::Buffer<fftw_plan> plans_wave(adm::FFT_PLAN_COUNT);
        adm::Buffer<fftw_plan> plans_density(adm::FFT_PLAN_COUNT);

        EXPECT_EQ(slab_work.size(), parts.wave.nplane_local * record->ngrid[0] * record->ngrid[1])
            << wanted;
        EXPECT_EQ(stick_wave.size(), parts.wave.ns_local * stride_z) << wanted;
        EXPECT_EQ(stick_density.size(), parts.density.ns_local * stride_z) << wanted;
        // 一对按密度布局 sizing 的 scratch 同时覆盖两布局（变换入口只要求 >=）。
        EXPECT_GE(send_buf.size(), adm::fft_transpose_scratch_count(parts.wave, stride_z))
            << wanted;
        EXPECT_GE(recv_buf.size(), adm::fft_transpose_scratch_count(parts.wave, stride_z))
            << wanted;
        EXPECT_EQ(send_buf.size(), scratch_density) << wanted;
        EXPECT_EQ(recv_buf.size(), scratch_density) << wanted;

        // 同一 slab_work 喂两布局的 make_fft_plans（地址绑定契约由长度断言守住）。
        adm::make_fft_plans(record->ngrid[0], record->ngrid[1], stride_z, parts.wave.nplane_local,
                            parts.wave.ns_local, slab_work, stick_wave, plans_wave);
        adm::make_fft_plans(record->ngrid[0], record->ngrid[1], stride_z,
                            parts.density.nplane_local, parts.density.ns_local, slab_work,
                            stick_density, plans_density);

        expect_slot_contract(plans_wave, parts.wave.ns_local, std::string(wanted) + " wave");
        expect_slot_contract(plans_density, parts.density.ns_local,
                             std::string(wanted) + " density");
        expect_distinct_plans(plans_wave, std::string(wanted) + " wave");
        expect_distinct_plans(plans_density, std::string(wanted) + " density");
        expect_distinct_between(plans_wave, plans_density, std::string(wanted));
        EXPECT_EQ(count_nonnull_plans(plans_wave), 2U + 2U * (parts.wave.ns_local > 0 ? 1U : 0U))
            << wanted;
        EXPECT_EQ(count_nonnull_plans(plans_density),
                  2U + 2U * (parts.density.ns_local > 0 ? 1U : 0U))
            << wanted;

        // 两个 stick_work 长度不同 ⇒ 独立 Buffer，地址不得相同（零长 Buffer 单独说明）。
        if (stick_wave.size() > 0U && stick_density.size() > 0U) {
            EXPECT_NE(static_cast<const void*>(stick_wave.data()),
                      static_cast<const void*>(stick_density.data()))
                << wanted << " 两布局 stick 长度不同，不能共享缓冲";
        }
        if (parts.wave.ns_local == 0U) {
            EXPECT_EQ(stick_wave.size(), 0U) << wanted;
            EXPECT_GT(scratch_density, 0U)
                << wanted << " 零棒 rank 仍须转置 scratch（ns_total > 0）";
        }

        // 密度全网格 map 在密度布局下过内核门（full_stick_columns 表由测试自带 3 行循环）。
        const std::vector<Int> full_columns = full_stick_columns(nstick, record->ngrid[1]);
        EXPECT_EQ(full_columns.size(), 2U * nstick) << wanted;
        const adm::PlanewaveParallelMapping density_map =
            make_density_mapping(*record, parts.density);
        EXPECT_TRUE(adm::is_mapping_valid(density_map)) << wanted;
        EXPECT_TRUE(adm::mapping_fits_partition(density_map, parts.density)) << wanted;
        EXPECT_TRUE(
            transpose_layout_valid(density_map, *record, parts.density, stride_z, full_columns))
            << wanted;
        EXPECT_TRUE(
            kernel_valid(parts.density, density_map, record->ngrid[0], record->ngrid[1], stride_z))
            << wanted;
        EXPECT_EQ(density_map.ngmax, parts.density.ng_local) << wanted;

        // 零棒 rank 的跨 rank 计数：tiny_gamma 单根并集棒 + P>1 必然出现。
        std::size_t local_zero = parts.wave.ns_local == 0U ? 1U : 0U;
        std::size_t global_zero = 0U;
        adm::allreduce(cd, &local_zero, &global_zero, 1U);
        if (std::string(wanted) == "tiny_gamma" && nrank > 1U) {
            EXPECT_GT(global_zero, 0U) << "tiny_gamma 在 P>1 必须有零棒 rank";
        }
        if (parts.wave.ns_local == 0U) {
            EXPECT_GT(global_zero, 0U);
        }

        adm::destroy_fft_plans(plans_wave);
        adm::destroy_fft_plans(plans_density);
    }
}

// make_fft_plans 同 Buffer 重入（内部先 destroy 旧 plan）不泄漏；destroy 可重复调用（幂等）。
TEST(FftSetupLifecycleTest, PlansRebuildAndDestroyAreIdempotent) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(load_layout_cases(records));
    const LayoutCase* record = find_layout_case(records, "tiny_gamma");
    ASSERT_NE(record, nullptr);
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    ASSERT_LE(nrank, record->ngrid[2]);
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(*record, nrank, irank, parts));

    const std::size_t stride_z = record->ngrid[2];
    adm::Buffer<Complex> slab_work(parts.wave.nplane_local * record->ngrid[0] * record->ngrid[1]);
    adm::Buffer<Complex> stick_wave(parts.wave.ns_local * stride_z);
    adm::Buffer<fftw_plan> plans(adm::FFT_PLAN_COUNT);
    for (int rebuild = 0; rebuild < 2; ++rebuild) {
        adm::make_fft_plans(record->ngrid[0], record->ngrid[1], stride_z, parts.wave.nplane_local,
                            parts.wave.ns_local, slab_work, stick_wave, plans);
        expect_slot_contract(plans, parts.wave.ns_local, "重建 " + std::to_string(rebuild) + " 后");
        expect_distinct_plans(plans, "重建 " + std::to_string(rebuild) + " 后");
    }
    adm::destroy_fft_plans(plans);
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        EXPECT_EQ(plans.data()[slot], nullptr) << "destroy 后槽位必须置空 slot=" << slot;
    }
    adm::destroy_fft_plans(plans); // 幂等：已全空再调一次不得崩
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        EXPECT_EQ(plans.data()[slot], nullptr) << "幂等 destroy slot=" << slot;
    }
    adm::make_fft_plans(record->ngrid[0], record->ngrid[1], stride_z, parts.wave.nplane_local,
                        parts.wave.ns_local, slab_work, stick_wave, plans);
    expect_slot_contract(plans, parts.wave.ns_local, "destroy 后再建");
    adm::destroy_fft_plans(plans);
}

// 跨 k 复用：换 map 不是重建理由（ADR-0035）；每 k 的内核门 true 且槽指针快照不变。
TEST(FftSetupLifecycleTest, ReusesPlansAcrossK) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(load_layout_cases(records));

    const std::array<const char*, 3> case_names = {"mp_2x2x2", "tiny_gamma", "left_handed"};
    for (const char* wanted : case_names) {
        const LayoutCase* record = find_layout_case(records, wanted);
        ASSERT_NE(record, nullptr) << wanted;
        const std::size_t nrank = static_cast<std::size_t>(cd.size());
        const std::size_t irank = static_cast<std::size_t>(cd.rank());
        ASSERT_LE(nrank, record->ngrid[2]) << wanted;
        LayoutPartitions parts;
        ASSERT_TRUE(build_layout_partitions(*record, nrank, irank, parts)) << wanted;

        const std::size_t stride_z = record->ngrid[2];
        adm::Buffer<Complex> slab_work(parts.wave.nplane_local * record->ngrid[0] *
                                       record->ngrid[1]);
        adm::Buffer<Complex> stick_wave(parts.wave.ns_local * stride_z);
        adm::Buffer<fftw_plan> plans_wave(adm::FFT_PLAN_COUNT);
        adm::make_fft_plans(record->ngrid[0], record->ngrid[1], stride_z, parts.wave.nplane_local,
                            parts.wave.ns_local, slab_work, stick_wave, plans_wave);
        std::vector<fftw_plan> plan_snapshot(adm::FFT_PLAN_COUNT, nullptr);
        for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
            plan_snapshot[slot] = plans_wave.data()[slot];
        }

        std::size_t empty_rows = 0;
        const std::size_t nk = record->sphere_index.size();
        ASSERT_GT(nk, 0U) << wanted;
        for (std::size_t ik = 0; ik < nk; ++ik) {
            const adm::PlanewaveParallelMapping map =
                make_single_k_mapping(*record, parts.wave, ik);
            EXPECT_TRUE(adm::is_mapping_valid(map)) << wanted << " k=" << ik;
            EXPECT_TRUE(adm::mapping_fits_partition(map, parts.wave)) << wanted << " k=" << ik;
            EXPECT_TRUE(kernel_valid(parts.wave, map, record->ngrid[0], record->ngrid[1], stride_z))
                << wanted << " k=" << ik;
            EXPECT_LE(map.ngmax, parts.wave.ng_local) << wanted << " k=" << ik;
            if (map.ngmax == 0U) {
                ++empty_rows;
            }
        }
        // 空行 k 的空 map 契约：nk=1、ngmax=0、四表全空仍过内核门（6a0）。
        adm::PlanewaveParallelMapping empty_map;
        empty_map.nk = 1;
        empty_map.ngmax = 0;
        empty_map.ng_per_k.assign(1U, 0U);
        EXPECT_TRUE(adm::is_mapping_valid(empty_map)) << wanted;
        EXPECT_TRUE(
            kernel_valid(parts.wave, empty_map, record->ngrid[0], record->ngrid[1], stride_z))
            << wanted;

        for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
            EXPECT_EQ(plans_wave.data()[slot], plan_snapshot[slot])
                << wanted << " 跨 k 不得重建 plans slot=" << slot;
        }

        std::size_t local_empty = parts.wave.ns_local == 0U ? 1U : empty_rows;
        std::size_t global_empty = 0U;
        adm::allreduce(cd, &local_empty, &global_empty, 1U);
        if (std::string(wanted) == "tiny_gamma" && nrank > 1U) {
            EXPECT_GT(global_empty, 0U) << "tiny_gamma 的零棒 rank 每个 k 都是空行";
        }
        adm::destroy_fft_plans(plans_wave);
    }
}

// 预算表：元素数 × 字节，只钉 caller 预分配的总量公式（不宣称峰值/加速/零分配）。
TEST(FftSetupLifecycleTest, PinsWorkspaceBudget) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(load_layout_cases(records));
    EXPECT_EQ(sizeof(Complex), 16U);

    const std::array<const char*, 3> case_names = {"mp_2x2x2", "tiny_gamma", "left_handed"};
    for (const char* wanted : case_names) {
        const LayoutCase* record = find_layout_case(records, wanted);
        ASSERT_NE(record, nullptr) << wanted;
        const std::size_t nrank = static_cast<std::size_t>(cd.size());
        const std::size_t irank = static_cast<std::size_t>(cd.rank());
        ASSERT_LE(nrank, record->ngrid[2]) << wanted;
        LayoutPartitions parts;
        ASSERT_TRUE(build_layout_partitions(*record, nrank, irank, parts)) << wanted;

        const std::size_t stride_z = record->ngrid[2];
        const std::size_t slab_elements =
            parts.wave.nplane_local * record->ngrid[0] * record->ngrid[1];
        const std::size_t stick_wave_elements = parts.wave.ns_local * stride_z;
        const std::size_t stick_density_elements = parts.density.ns_local * stride_z;
        const std::size_t scratch_density =
            adm::fft_transpose_scratch_count(parts.density, stride_z);
        const std::size_t scratch_wave = adm::fft_transpose_scratch_count(parts.wave, stride_z);

        EXPECT_EQ(parts.wave.nplane_local, parts.density.nplane_local) << wanted;
        EXPECT_GE(parts.density.ns_local, parts.wave.ns_local)
            << wanted << " inherit 继承已有棒，密度布局本地棒数不少于波函数布局";
        EXPECT_GE(scratch_density, scratch_wave) << wanted;
        EXPECT_GT(sizeof(fftw_plan), 0U);
        EXPECT_EQ(slab_elements, parts.wave.nplane_local * record->ngrid[0] * record->ngrid[1])
            << wanted;
        EXPECT_EQ(stick_wave_elements, parts.wave.ns_local * stride_z) << wanted;
        EXPECT_EQ(stick_density_elements, parts.density.ns_local * stride_z) << wanted;

        RecordProperty(std::string(wanted) + "_slab_elements", std::to_string(slab_elements));
        RecordProperty(std::string(wanted) + "_stick_wave_elements",
                       std::to_string(stick_wave_elements));
        RecordProperty(std::string(wanted) + "_stick_density_elements",
                       std::to_string(stick_density_elements));
        RecordProperty(std::string(wanted) + "_scratch_density_elements",
                       std::to_string(scratch_density));
        RecordProperty(std::string(wanted) + "_slab_bytes",
                       std::to_string(slab_elements * sizeof(Complex)));
        RecordProperty(std::string(wanted) + "_stick_wave_bytes",
                       std::to_string(stick_wave_elements * sizeof(Complex)));
        RecordProperty(std::string(wanted) + "_stick_density_bytes",
                       std::to_string(stick_density_elements * sizeof(Complex)));
        RecordProperty(std::string(wanted) + "_plans_bytes",
                       std::to_string(2U * adm::FFT_PLAN_COUNT * sizeof(fftw_plan)));
        RecordProperty(std::string(wanted) + "_scratch_bytes_each",
                       std::to_string(scratch_density * sizeof(Complex)));
        RecordProperty(std::string(wanted) + "_workspace_elements",
                       std::to_string(slab_elements + stick_wave_elements + stick_density_elements +
                                      2U * scratch_density));
    }
}

// 尺寸不符由 make_fft_plans 的前置断言拒绝（单进程 death test 钉；MPI 下 forked 子进程不稳定）。
TEST(FftSetupLifecycleTest, RejectsMismatchedWorkspaceSizes) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "尺寸门 death test 只在单进程钉（MPI 多进程下 forked 子进程不稳定）";
    }
    const std::array<std::size_t, 3> ngrid = {2U, 2U, 4U};
    const std::vector<Int> columns = {0, 0, 1, 1};
    const std::vector<std::size_t> union_lengths = {3U, 2U};
    const std::vector<std::size_t> full_lengths(4U, ngrid[2]);
    std::vector<Int> parent_table(4U, SENTINEL_INDEX);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, parent_table));
    const adm::FftGridRankPartition wave =
        adm::build_fft_partition_balanced(union_lengths, ngrid[2], 1U, 0U);
    const adm::FftGridRankPartition density =
        adm::build_fft_partition_inherit(full_lengths, parent_table, wave, ngrid[2], 1U, 0U);
    ASSERT_EQ(wave.ns_local, 2U);
    ASSERT_EQ(density.ns_local, 4U);
    ASSERT_EQ(wave.nplane_local, ngrid[2]);
    const std::size_t slab_count = wave.nplane_local * ngrid[0] * ngrid[1];
    const std::size_t stick_wave_count = wave.ns_local * ngrid[2];
    const std::size_t stick_density_count = density.ns_local * ngrid[2];

    // 正确尺寸通过（同一对 slab/stick 语义），随后逐项偏离都被断言拒。
    {
        adm::Buffer<Complex> slab(slab_count);
        adm::Buffer<Complex> stick(stick_density_count);
        adm::Buffer<fftw_plan> plans(adm::FFT_PLAN_COUNT);
        adm::make_fft_plans(ngrid[0], ngrid[1], ngrid[2], density.nplane_local, density.ns_local,
                            slab, stick, plans);
        EXPECT_EQ(count_nonnull_plans(plans), 4U);
        adm::destroy_fft_plans(plans);
    }
    // 把 wave 尺寸的 stick_work 喂 density 的 ns_local。
    EXPECT_DEATH(
        {
            adm::Buffer<Complex> slab(slab_count);
            adm::Buffer<Complex> stick(stick_wave_count);
            adm::Buffer<fftw_plan> plans(adm::FFT_PLAN_COUNT);
            adm::make_fft_plans(ngrid[0], ngrid[1], ngrid[2], density.nplane_local,
                                density.ns_local, slab, stick, plans);
        },
        "");
    // slab_work 少一个元素。
    EXPECT_DEATH(
        {
            adm::Buffer<Complex> slab(slab_count - 1);
            adm::Buffer<Complex> stick(stick_density_count);
            adm::Buffer<fftw_plan> plans(adm::FFT_PLAN_COUNT);
            adm::make_fft_plans(ngrid[0], ngrid[1], ngrid[2], density.nplane_local,
                                density.ns_local, slab, stick, plans);
        },
        "");
    // plan 槽位数不等于 FFT_PLAN_COUNT。
    EXPECT_DEATH(
        {
            adm::Buffer<Complex> slab(slab_count);
            adm::Buffer<Complex> stick(stick_density_count);
            adm::Buffer<fftw_plan> plans(adm::FFT_PLAN_COUNT - 1);
            adm::make_fft_plans(ngrid[0], ngrid[1], ngrid[2], density.nplane_local,
                                density.ns_local, slab, stick, plans);
        },
        "");
}
