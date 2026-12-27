#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fftw3.h>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <span>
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

// ADR-0035:60 两布局 FFT 数值消费验证（测试-only，无新生产代码）：波函数并集布局与密度
// fullmesh 布局的往返、解析 DFT oracle、旧 nk=1 golden 交叉、跨布局一致、P1↔P2/P4、
// 密度 balanced↔inherit 等价、零棒/零行 rank 非零本地场。浮点门一律按容差判，不宣称逐位；
// 离散索引与哨兵按精确判。

namespace {

using Int = std::int32_t;
using Complex = std::complex<double>;

constexpr Int SENTINEL_INDEX = -1;
constexpr std::size_t SENTINEL_TAIL = 1U;
constexpr double ANALYTIC_TOL = 1e-12;
constexpr double GOLDEN_TOL = 1e-12;
constexpr double CROSS_TOL = 1e-12;
constexpr double GLOBAL_TOL = 1e-10;
constexpr double NONZERO_FIELD = 1e-3;
constexpr double TWO_PI = 6.283185307179586476925286766559;
constexpr Complex POISON(1234.5, -987.25);

// --- 只读复用 6a3 golden 的布局子集：网格、并集棒表与逐 k 球块 -------------------------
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
        records.push_back(std::move(record));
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

// --- 网格 + 并集棒表的最小输入（解析用例自构，6a3 用例从 golden 取） --------------------
struct DualCase {
    std::array<std::size_t, 3> ngrid = {0U, 0U, 0U};
    std::vector<Int> columns;
    std::vector<std::size_t> lengths;
};

DualCase dual_case_of(const LayoutCase& record) {
    return DualCase{record.ngrid, record.columns, record.union_lengths};
}

DualCase make_synthetic_case() {
    // 4×3×5（nz=5 ≥ P4）：三根并集棒（全局棒号 0、5、10 升序）⇒ wave ≠ density。
    DualCase dual;
    dual.ngrid = {4U, 3U, 5U};
    dual.columns = {0, 0, 1, 2, 3, 1};
    dual.lengths = {5U, 5U, 5U};
    return dual;
}

std::size_t plane_size(const DualCase& dual) {
    return dual.ngrid[0] * dual.ngrid[1];
}

std::size_t npt_total(const DualCase& dual) {
    return plane_size(dual) * dual.ngrid[2];
}

std::size_t column_offset(const DualCase& dual, std::size_t istick) {
    return static_cast<std::size_t>(dual.columns[2U * istick + 1U]) * dual.ngrid[0] +
           static_cast<std::size_t>(dual.columns[2U * istick]);
}

Int signed_frequency(Int grid_index, std::size_t extent) {
    const auto half = static_cast<Int>((extent + 1U) / 2U);
    return grid_index >= half ? grid_index - static_cast<Int>(extent) : grid_index;
}

Int grid_index_of(Int frequency, std::size_t extent) {
    return frequency < 0 ? frequency + static_cast<Int>(extent) : frequency;
}

// 全局同一系数公式（按网格下标给值，各 rank 一致；正/逆变换的解析参考都吃它）。
Complex analytic_coefficient(Int grid_x, Int grid_y, Int grid_z) {
    const double amplitude = 0.7 + 0.05 * static_cast<double>(grid_x) +
                             0.03 * static_cast<double>(grid_y) +
                             0.02 * static_cast<double>(grid_z);
    const double angle = 0.31 * static_cast<double>(grid_x) + 0.53 * static_cast<double>(grid_y) +
                         0.17 * static_cast<double>(grid_z);
    return amplitude * Complex(std::cos(angle), std::sin(angle));
}

Complex fourier_mode(Int frequency_x, Int frequency_y, Int frequency_z, const DualCase& dual,
                     std::size_t grid_x, std::size_t grid_y, std::size_t grid_z) {
    const double phase = TWO_PI * (static_cast<double>(frequency_x) * static_cast<double>(grid_x) /
                                       static_cast<double>(dual.ngrid[0]) +
                                   static_cast<double>(frequency_y) * static_cast<double>(grid_y) /
                                       static_cast<double>(dual.ngrid[1]) +
                                   static_cast<double>(frequency_z) * static_cast<double>(grid_z) /
                                       static_cast<double>(dual.ngrid[2]));
    return Complex(std::cos(phase), std::sin(phase));
}

// 独立解析 Fourier 和（与 FFT 实现无关）：并集棒 × 全部 iz 的 active 集。
Complex wave_field_at(const DualCase& dual, std::size_t grid_z, std::size_t grid_y,
                      std::size_t grid_x) {
    Complex sum{};
    const std::size_t nstick = dual.columns.size() / 2U;
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        const Int frequency_x = dual.columns[2U * istick];
        const Int frequency_y = dual.columns[2U * istick + 1U];
        for (std::size_t grid_pencil = 0; grid_pencil < dual.ngrid[2]; ++grid_pencil) {
            sum += analytic_coefficient(frequency_x, frequency_y, static_cast<Int>(grid_pencil)) *
                   fourier_mode(frequency_x, frequency_y, static_cast<Int>(grid_pencil), dual,
                                grid_x, grid_y, grid_z);
        }
    }
    return sum;
}

// 密度 fullmesh：完整网格全部 G 的解析和（fftn / npt 与 npt·ifftn 的直算参考）。
Complex density_field_at(const DualCase& dual, std::size_t grid_z, std::size_t grid_y,
                         std::size_t grid_x) {
    Complex sum{};
    for (std::size_t frequency_x = 0; frequency_x < dual.ngrid[0]; ++frequency_x) {
        for (std::size_t frequency_y = 0; frequency_y < dual.ngrid[1]; ++frequency_y) {
            for (std::size_t frequency_z = 0; frequency_z < dual.ngrid[2]; ++frequency_z) {
                sum += analytic_coefficient(static_cast<Int>(frequency_x),
                                            static_cast<Int>(frequency_y),
                                            static_cast<Int>(frequency_z)) *
                       fourier_mode(static_cast<Int>(frequency_x), static_cast<Int>(frequency_y),
                                    static_cast<Int>(frequency_z), dual, grid_x, grid_y, grid_z);
            }
        }
    }
    return sum;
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

// --- 两布局划分 + caller-owned 工作区（a4 setup 形状） --------------------------------
struct LayoutPartitions {
    adm::FftGridRankPartition wave;
    adm::FftGridRankPartition density;
    std::vector<Int> parent_table;
};

bool build_layout_partitions(const DualCase& dual, std::size_t nrank, std::size_t irank,
                             LayoutPartitions& parts) {
    const std::size_t nstick = dual.ngrid[0] * dual.ngrid[1];
    parts.parent_table.assign(nstick, SENTINEL_INDEX);
    if (!adm::calc_parent_stick_table(dual.columns, dual.ngrid, parts.parent_table)) {
        return false;
    }
    parts.wave = adm::build_fft_partition_balanced(dual.lengths, dual.ngrid[2], nrank, irank);
    const std::vector<std::size_t> full_lengths(nstick, dual.ngrid[2]);
    parts.density = adm::build_fft_partition_inherit(full_lengths, parts.parent_table, parts.wave,
                                                     dual.ngrid[2], nrank, irank);
    return partition_valid(parts.wave) && partition_valid(parts.density);
}

struct DualWorkspace {
    DualWorkspace(const DualCase& dual, const LayoutPartitions& parts)
        : slab_work(parts.wave.nplane_local * plane_size(dual)),
          stick_wave(parts.wave.ns_local * dual.ngrid[2]),
          stick_density(parts.density.ns_local * dual.ngrid[2]),
          send_buf(adm::fft_transpose_scratch_count(parts.density, dual.ngrid[2])),
          recv_buf(adm::fft_transpose_scratch_count(parts.density, dual.ngrid[2])),
          // ADR-0079 D3：校验工作区 caller-owned、setup 定尺复用（wave/density 两划分槽各一组）。
          validate_taken(plane_size(dual), 0), validate_locals_wave(parts.wave.ns_local, 0U),
          validate_counts_wave(parts.wave.nrank, 0U),
          validate_locals_density(parts.density.ns_local, 0U),
          validate_counts_density(parts.density.nrank, 0U), plans_wave(adm::FFT_PLAN_COUNT),
          plans_density(adm::FFT_PLAN_COUNT) {
        adm::make_fft_plans(dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], parts.wave.nplane_local,
                            parts.wave.ns_local, slab_work, stick_wave, plans_wave);
        adm::make_fft_plans(dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], parts.density.nplane_local,
                            parts.density.ns_local, slab_work, stick_density, plans_density);
    }
    ~DualWorkspace() {
        adm::destroy_fft_plans(plans_wave);
        adm::destroy_fft_plans(plans_density);
    }
    DualWorkspace(const DualWorkspace&) = delete;
    DualWorkspace& operator=(const DualWorkspace&) = delete;
    DualWorkspace(DualWorkspace&&) = delete;
    DualWorkspace& operator=(DualWorkspace&&) = delete;

    adm::Buffer<Complex> slab_work;
    adm::Buffer<Complex> stick_wave;
    adm::Buffer<Complex> stick_density;
    adm::Buffer<Complex> send_buf;
    adm::Buffer<Complex> recv_buf;
    std::vector<char> validate_taken;
    std::vector<std::size_t> validate_locals_wave;
    std::vector<std::size_t> validate_counts_wave;
    std::vector<std::size_t> validate_locals_density;
    std::vector<std::size_t> validate_counts_density;
    adm::Buffer<fftw_plan> plans_wave;
    adm::Buffer<fftw_plan> plans_density;
};

// 波函数并集布局的全行映射（本 rank 本地棒序 × 全部 nz；仅在每根棒长 == nz 的解析用例用）。
adm::PlanewaveParallelMapping make_union_mapping(const DualCase& dual,
                                                 const adm::FftGridRankPartition& part) {
    adm::PlanewaveParallelMapping map;
    const std::size_t row_count = part.ns_local * dual.ngrid[2];
    map.nk = 1;
    map.ngmax = row_count;
    map.ng_per_k.assign(1U, row_count);
    map.g_miller_index.assign(row_count * 3U, 0);
    map.g_index_glb.assign(row_count, 0);
    map.g_index_fft.assign(row_count, 0);
    map.g_index_grid.assign(row_count, 0);
    std::size_t local_row = 0;
    std::size_t row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<Int>(part.irank)) {
            continue;
        }
        const Int frequency_x = dual.columns[2U * istick];
        const Int frequency_y = dual.columns[2U * istick + 1U];
        for (std::size_t iplane = 0; iplane < dual.ngrid[2]; ++iplane) {
            map.g_miller_index[row * 3U + 0U] = signed_frequency(frequency_x, dual.ngrid[0]);
            map.g_miller_index[row * 3U + 1U] = signed_frequency(frequency_y, dual.ngrid[1]);
            map.g_miller_index[row * 3U + 2U] =
                signed_frequency(static_cast<Int>(iplane), dual.ngrid[2]);
            map.g_index_glb[row] = static_cast<Int>(istick * dual.ngrid[2] + iplane);
            map.g_index_fft[row] = static_cast<Int>(local_row * dual.ngrid[2] + iplane);
            map.g_index_grid[row] =
                static_cast<Int>(column_offset(dual, istick) + iplane * plane_size(dual));
            ++row;
        }
        ++local_row;
    }
    return map;
}

bool make_density_mapping(const DualCase& dual, const adm::FftGridRankPartition& part,
                          adm::PlanewaveParallelMapping& map) {
    const std::size_t count = npt_total(dual);
    std::vector<Int> local_glb(count + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_miller(3U * count + 3U * SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_fft(count + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_grid(count + SENTINEL_TAIL, SENTINEL_INDEX);
    std::size_t ng_local = 0;
    if (!adm::calc_full_grid_mapping(part, dual.ngrid, local_glb, local_miller, local_fft,
                                     local_grid, ng_local)) {
        return false;
    }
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
    return true;
}

bool make_single_k_mapping(const LayoutCase& record, const adm::FftGridRankPartition& part,
                           std::size_t ik, adm::PlanewaveParallelMapping& map) {
    const std::size_t ng_k = record.sphere_index[ik].size();
    std::vector<Int> local_glb(ng_k + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_miller(3U * ng_k + 3U * SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_fft(ng_k + SENTINEL_TAIL, SENTINEL_INDEX);
    std::vector<Int> local_grid(ng_k + SENTINEL_TAIL, SENTINEL_INDEX);
    std::size_t ng_local = 0;
    if (!adm::calc_k_local_mapping(record.sphere_index[ik], record.sphere_miller[ik],
                                   record.columns, part, record.ngrid, local_glb, local_miller,
                                   local_fft, local_grid, ng_local)) {
        return false;
    }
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
    return true;
}

void poison(adm::Buffer<Complex>& buffer) {
    std::fill_n(buffer.data(), buffer.size(), POISON);
}

double pseudo_random(std::size_t seed) {
    std::size_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    state ^= state >> 33;
    state *= 0xff51afd7ed558ccdULL;
    state ^= state >> 33;
    return static_cast<double>(state % 2000001ULL) / 1000000.0 - 1.0;
}

void fill_random(std::span<Complex> values, std::size_t seed_base) {
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = Complex(pseudo_random(seed_base + 2U * index),
                                pseudo_random(seed_base + 2U * index + 1U));
    }
}

// 相对判据：max|差| / max(1, max|期望|)；largest 回传绝对最大差（不粉饰成逐位）。
double relative_difference(std::span<const Complex> actual, std::span<const Complex> expect,
                           double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double reference = 1.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        largest = std::max(largest, std::abs(actual[index] - expect[index]));
        reference = std::max(reference, std::abs(expect[index]));
    }
    return largest / reference;
}

void forward_wave(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                  const DualCase& dual, const adm::PlanewaveParallelMapping& map,
                  std::span<const Complex> field_grid, std::span<Complex> field_g,
                  DualWorkspace& work) {
    adm::fft_grid_to_g(cd, part, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], dual.columns,
                       field_grid, field_g, work.slab_work, work.stick_wave, work.send_buf,
                       work.recv_buf, work.plans_wave, work.validate_taken,
                       work.validate_locals_wave, work.validate_counts_wave);
}

void inverse_wave(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                  const DualCase& dual, const adm::PlanewaveParallelMapping& map,
                  std::span<const Complex> field_g, std::span<Complex> field_grid,
                  DualWorkspace& work) {
    adm::fft_g_to_grid(cd, part, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], dual.columns,
                       field_g, field_grid, work.slab_work, work.stick_wave, work.send_buf,
                       work.recv_buf, work.plans_wave, work.validate_taken,
                       work.validate_locals_wave, work.validate_counts_wave);
}

void forward_density(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                     const DualCase& dual, const adm::PlanewaveParallelMapping& map,
                     const std::vector<Int>& full_columns, std::span<const Complex> field_grid,
                     std::span<Complex> field_g, DualWorkspace& work) {
    adm::fft_grid_to_g(cd, part, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], full_columns,
                       field_grid, field_g, work.slab_work, work.stick_density, work.send_buf,
                       work.recv_buf, work.plans_density, work.validate_taken,
                       work.validate_locals_density, work.validate_counts_density);
}

void inverse_density(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                     const DualCase& dual, const adm::PlanewaveParallelMapping& map,
                     const std::vector<Int>& full_columns, std::span<const Complex> field_g,
                     std::span<Complex> field_grid, DualWorkspace& work) {
    adm::fft_g_to_grid(cd, part, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], full_columns,
                       field_g, field_grid, work.slab_work, work.stick_density, work.send_buf,
                       work.recv_buf, work.plans_density, work.validate_taken,
                       work.validate_locals_density, work.validate_counts_density);
}

std::vector<Complex> local_slab_of(const DualCase& dual, const adm::FftGridRankPartition& part) {
    return std::vector<Complex>(part.nplane_local * plane_size(dual), Complex{});
}

// --- 旧 fft_kernel nk=1 golden 读取（只读复用，不新增生成器） ------------------------
struct GoldenRank {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::vector<Complex> slab_in;
    std::vector<Complex> g_out;
    std::vector<Complex> g_in;
    std::vector<Complex> slab_out;
    std::vector<Int> g_index_fft;
    std::vector<Int> g_index_grid;
    std::vector<Int> g_index_glb;
    std::vector<Int> g_miller_index;
};

struct Golden {
    std::string reference;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
    std::vector<Int> owner;
    std::vector<std::size_t> nplane;
    std::vector<GoldenRank> ranks;
};

bool load_golden(const std::string& path, Golden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    std::size_t cursor = 0;
    auto next_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto next_size = [&next_token]() {
        return static_cast<std::size_t>(std::stoull(next_token()));
    };
    auto next_int = [&next_token]() { return static_cast<Int>(std::stol(next_token())); };
    auto next_complex = [&next_token](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = std::strtod(next_token().c_str(), nullptr);
            const double imaginary = std::strtod(next_token().c_str(), nullptr);
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    auto next_int_list = [&next_int](std::size_t count) {
        std::vector<Int> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = next_int();
        }
        return values;
    };
    GoldenRank* current = nullptr;
    try {
        while (cursor < tokens.size()) {
            const std::string key = next_token();
            if (key == "version" || key == "case") {
                next_token();
            } else if (key == "reference") {
                golden.reference = next_token();
            } else if (key == "ngrid") {
                golden.ngrid_x = next_size();
                golden.ngrid_y = next_size();
                golden.ngrid_z = next_size();
            } else if (key == "nrank") {
                golden.nrank = next_size();
            } else if (key == "ns_total") {
                golden.ns_total = next_size();
            } else if (key == "stick_len") {
                for (std::size_t index = 0; index < golden.ns_total; ++index) {
                    golden.stick_len.push_back(next_size());
                }
            } else if (key == "stick_columns") {
                golden.stick_columns = next_int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = next_int_list(golden.ns_total);
            } else if (key == "nplane") {
                for (std::size_t index = 0; index < golden.nrank; ++index) {
                    golden.nplane.push_back(next_size());
                }
            } else if (key == "rank") {
                const std::size_t index = next_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1U));
                current = &golden.ranks[index];
            } else if (key == "npt_loc" || key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = next_size();
                if (key == "npt_loc") {
                    current->npt_loc = count;
                } else {
                    current->ng = count;
                }
            } else if (key == "slab_in" || key == "g_out" || key == "g_in" || key == "slab_out") {
                if (current == nullptr) {
                    return false;
                }
                std::vector<Complex> values = next_complex(next_size());
                if (key == "slab_in") {
                    current->slab_in = std::move(values);
                } else if (key == "g_out") {
                    current->g_out = std::move(values);
                } else if (key == "g_in") {
                    current->g_in = std::move(values);
                } else {
                    current->slab_out = std::move(values);
                }
            } else if (key == "g_index_fft" || key == "g_index_grid" || key == "g_index_glb" ||
                       key == "g_miller_index") {
                if (current == nullptr) {
                    return false;
                }
                std::vector<Int> values = next_int_list(next_size());
                if (key == "g_index_fft") {
                    current->g_index_fft = std::move(values);
                } else if (key == "g_index_grid") {
                    current->g_index_grid = std::move(values);
                } else if (key == "g_index_glb") {
                    current->g_index_glb = std::move(values);
                } else {
                    current->g_miller_index = std::move(values);
                }
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.nrank > 0U && golden.ranks.size() == golden.nrank;
}

adm::PlanewaveParallelMapping golden_mapping(const GoldenRank& rank) {
    adm::PlanewaveParallelMapping map;
    if (rank.ng == 0U) {
        return map;
    }
    map.nk = 1;
    map.ngmax = rank.ng;
    map.ng_per_k.assign(1U, rank.ng);
    map.g_index_fft = rank.g_index_fft;
    map.g_index_grid = rank.g_index_grid;
    map.g_index_glb = rank.g_index_glb;
    map.g_miller_index = rank.g_miller_index;
    return map;
}

// ================================ 测试门 ============================================

// 门 1：两布局往返（poison scratch 不影响、输出尾哨兵不被写、系数闭合）。
TEST(FftDualLayoutTest, RoundTripClosesInBothLayouts) {
    const adm::CommunicationDomain cd;
    const DualCase dual = make_synthetic_case();
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, nrank, irank, parts));
    DualWorkspace work(dual, parts);
    const std::vector<Int> full_columns =
        full_stick_columns(dual.ngrid[0] * dual.ngrid[1], dual.ngrid[1]);

    // 波函数并集布局：随机系数 → slab → 回系数。
    const adm::PlanewaveParallelMapping wave_map = make_union_mapping(dual, parts.wave);
    ASSERT_TRUE(kernel_valid(parts.wave, wave_map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));
    adm::Buffer<Complex> coefficients(wave_map.ngmax);
    fill_random(std::span<Complex>(coefficients.data(), coefficients.size()), 11U);
    std::vector<Complex> slab = local_slab_of(dual, parts.wave);
    poison(work.slab_work);
    poison(work.stick_wave);
    poison(work.send_buf);
    poison(work.recv_buf);
    inverse_wave(cd, parts.wave, dual, wave_map,
                 std::span<const Complex>(coefficients.data(), coefficients.size()),
                 std::span<Complex>(slab.data(), slab.size()), work);
    for (const Complex value : slab) {
        EXPECT_TRUE(std::isfinite(value.real()) && std::isfinite(value.imag()));
    }
    adm::Buffer<Complex> recovered(wave_map.ngmax + SENTINEL_TAIL);
    std::fill_n(recovered.data(), recovered.size(), Complex(777.0, -777.0));
    poison(work.slab_work);
    poison(work.stick_wave);
    poison(work.send_buf);
    poison(work.recv_buf);
    forward_wave(cd, parts.wave, dual, wave_map, std::span<const Complex>(slab.data(), slab.size()),
                 std::span<Complex>(recovered.data(), recovered.size()), work);
    double wave_largest = 0.0;
    const std::size_t local_count = wave_map.ng_per_k.empty() ? 0U : wave_map.ng_per_k[0];
    const double wave_difference = relative_difference(
        std::span<const Complex>(recovered.data(), local_count),
        std::span<const Complex>(coefficients.data(), local_count), wave_largest);
    EXPECT_LE(wave_difference, CROSS_TOL) << "波函数并集布局 G→slab→G 相对差 " << wave_difference
                                          << "（绝对 " << wave_largest << "，P=" << nrank << "）";
    EXPECT_EQ(recovered.data()[local_count], Complex(777.0, -777.0))
        << "波函数并集正变换写了输出尾哨兵";

    // 密度 fullmesh 布局：随机系数（全网格）→ slab → 回系数。
    adm::PlanewaveParallelMapping density_map;
    ASSERT_TRUE(make_density_mapping(dual, parts.density, density_map));
    ASSERT_TRUE(
        kernel_valid(parts.density, density_map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));
    EXPECT_EQ(density_map.ngmax, parts.density.ng_local);
    adm::Buffer<Complex> density_coefficients(density_map.ngmax);
    fill_random(std::span<Complex>(density_coefficients.data(), density_coefficients.size()), 37U);
    std::vector<Complex> density_slab = local_slab_of(dual, parts.density);
    poison(work.slab_work);
    poison(work.stick_density);
    poison(work.send_buf);
    poison(work.recv_buf);
    inverse_density(
        cd, parts.density, dual, density_map, full_columns,
        std::span<const Complex>(density_coefficients.data(), density_coefficients.size()),
        std::span<Complex>(density_slab.data(), density_slab.size()), work);
    adm::Buffer<Complex> density_recovered(density_map.ngmax + SENTINEL_TAIL);
    std::fill_n(density_recovered.data(), density_recovered.size(), Complex(555.0, -555.0));
    poison(work.slab_work);
    poison(work.stick_density);
    poison(work.send_buf);
    poison(work.recv_buf);
    forward_density(cd, parts.density, dual, density_map, full_columns,
                    std::span<const Complex>(density_slab.data(), density_slab.size()),
                    std::span<Complex>(density_recovered.data(), density_recovered.size()), work);
    double density_largest = 0.0;
    const double density_difference = relative_difference(
        std::span<const Complex>(density_recovered.data(), density_map.ngmax),
        std::span<const Complex>(density_coefficients.data(), density_map.ngmax), density_largest);
    EXPECT_LE(density_difference, CROSS_TOL)
        << "密度 fullmesh 布局 G→slab→G 相对差 " << density_difference << "（绝对 "
        << density_largest << "，P=" << nrank << "）";
    EXPECT_EQ(density_recovered.data()[density_map.ngmax], Complex(555.0, -555.0))
        << "密度 fullmesh 正变换写了输出尾哨兵";
}

// 门 2：解析 DFT oracle（波函数并集布局，逐项 isfinite + 容差；非零本地场；全局一致）。
TEST(FftDualLayoutTest, WaveAnalyticFourierOracleMatches) {
    const adm::CommunicationDomain cd;
    const DualCase dual = make_synthetic_case();
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, nrank, irank, parts));
    DualWorkspace work(dual, parts);
    const adm::PlanewaveParallelMapping map = make_union_mapping(dual, parts.wave);
    ASSERT_TRUE(kernel_valid(parts.wave, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));

    adm::Buffer<Complex> coefficients(map.ngmax);
    for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
        coefficients.data()[ig] =
            analytic_coefficient(grid_index_of(map.g_miller_index[ig * 3U + 0U], dual.ngrid[0]),
                                 grid_index_of(map.g_miller_index[ig * 3U + 1U], dual.ngrid[1]),
                                 grid_index_of(map.g_miller_index[ig * 3U + 2U], dual.ngrid[2]));
    }
    std::vector<Complex> slab = local_slab_of(dual, parts.wave);
    poison(work.slab_work);
    poison(work.stick_wave);
    poison(work.send_buf);
    poison(work.recv_buf);
    inverse_wave(cd, parts.wave, dual, map,
                 std::span<const Complex>(coefficients.data(), coefficients.size()),
                 std::span<Complex>(slab.data(), slab.size()), work);

    const std::size_t npt_plane = plane_size(dual);
    double largest_error = 0.0;
    double largest_field = 0.0;
    for (std::size_t iplane = 0; iplane < parts.wave.nplane_local; ++iplane) {
        const std::size_t grid_z = parts.wave.plane_start[parts.wave.irank] + iplane;
        for (std::size_t grid_y = 0; grid_y < dual.ngrid[1]; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < dual.ngrid[0]; ++grid_x) {
                const Complex expect = wave_field_at(dual, grid_z, grid_y, grid_x);
                const std::size_t position = iplane * npt_plane + grid_y * dual.ngrid[0] + grid_x;
                const double error = std::abs(slab[position] - expect);
                EXPECT_TRUE(std::isfinite(error)) << "plane=" << iplane;
                largest_error = std::max(largest_error, error);
                largest_field = std::max(largest_field, std::abs(expect));
            }
        }
    }
    EXPECT_LE(largest_error, ANALYTIC_TOL)
        << "并集布局逆变换 slab vs 解析 Fourier 和绝对差 " << largest_error;
    EXPECT_GT(largest_field, NONZERO_FIELD) << "非零 G 必须给出非零本地实空间场";

    // 正变换回 active 系数（逐项容差 + 尾哨兵）。
    adm::Buffer<Complex> recovered(map.ngmax + SENTINEL_TAIL);
    std::fill_n(recovered.data(), recovered.size(), Complex(321.0, -321.0));
    poison(work.slab_work);
    poison(work.stick_wave);
    poison(work.send_buf);
    poison(work.recv_buf);
    forward_wave(cd, parts.wave, dual, map, std::span<const Complex>(slab.data(), slab.size()),
                 std::span<Complex>(recovered.data(), recovered.size()), work);
    double coefficient_error = 0.0;
    for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
        const double error = std::abs(recovered.data()[ig] - coefficients.data()[ig]);
        EXPECT_TRUE(std::isfinite(error)) << "ig=" << ig;
        coefficient_error = std::max(coefficient_error, error);
    }
    EXPECT_LE(coefficient_error, ANALYTIC_TOL)
        << "并集布局正变换回 active 系数绝对差 " << coefficient_error;
    EXPECT_EQ(recovered.data()[map.ngmax], Complex(321.0, -321.0)) << "正变换写了尾哨兵";

    // P1↔P2/P4：分布 slab 的全局和与串行解析全局和一致（rank 数无关的参考）。
    Complex local_sum{};
    for (const Complex value : slab) {
        local_sum += value;
    }
    Complex global_sum{};
    adm::allreduce(cd, &local_sum, &global_sum, 1U);
    Complex expect_sum{};
    for (std::size_t grid_z = 0; grid_z < dual.ngrid[2]; ++grid_z) {
        for (std::size_t grid_y = 0; grid_y < dual.ngrid[1]; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < dual.ngrid[0]; ++grid_x) {
                expect_sum += wave_field_at(dual, grid_z, grid_y, grid_x);
            }
        }
    }
    EXPECT_LE(std::abs(global_sum - expect_sum), GLOBAL_TOL)
        << "P=" << nrank << " 的全局 slab 和与串行解析和不一致（实测 " << global_sum << " 期望 "
        << expect_sum << "）";
}

// 门 3：密度 fullmesh 解析归一化（完整网格的 fftn/npt 与 npt·ifftn）。
TEST(FftDualLayoutTest, DensityAnalyticFourierOracleMatches) {
    const adm::CommunicationDomain cd;
    const DualCase dual = make_synthetic_case();
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, nrank, irank, parts));
    DualWorkspace work(dual, parts);
    const std::vector<Int> full_columns =
        full_stick_columns(dual.ngrid[0] * dual.ngrid[1], dual.ngrid[1]);
    adm::PlanewaveParallelMapping map;
    ASSERT_TRUE(make_density_mapping(dual, parts.density, map));
    ASSERT_TRUE(kernel_valid(parts.density, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));
    ASSERT_EQ(map.ngmax, parts.density.ng_local);

    adm::Buffer<Complex> coefficients(map.ngmax);
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        const Int grid_x = grid_index_of(map.g_miller_index[row * 3U + 0U], dual.ngrid[0]);
        const Int grid_y = grid_index_of(map.g_miller_index[row * 3U + 1U], dual.ngrid[1]);
        const Int grid_z = grid_index_of(map.g_miller_index[row * 3U + 2U], dual.ngrid[2]);
        coefficients.data()[row] = analytic_coefficient(grid_x, grid_y, grid_z);
        const std::size_t expect_grid = static_cast<std::size_t>(grid_z) * plane_size(dual) +
                                        static_cast<std::size_t>(grid_y) * dual.ngrid[0] +
                                        static_cast<std::size_t>(grid_x);
        EXPECT_EQ(static_cast<std::size_t>(map.g_index_grid[row]), expect_grid)
            << "密度映射 g_index_grid 必须是 x 最快的线性网格位置 row=" << row;
    }
    std::vector<Complex> slab = local_slab_of(dual, parts.density);
    poison(work.slab_work);
    poison(work.stick_density);
    poison(work.send_buf);
    poison(work.recv_buf);
    inverse_density(cd, parts.density, dual, map, full_columns,
                    std::span<const Complex>(coefficients.data(), coefficients.size()),
                    std::span<Complex>(slab.data(), slab.size()), work);
    const std::size_t npt_plane = plane_size(dual);
    double largest_error = 0.0;
    double largest_field = 0.0;
    for (std::size_t iplane = 0; iplane < parts.density.nplane_local; ++iplane) {
        const std::size_t grid_z = parts.density.plane_start[parts.density.irank] + iplane;
        for (std::size_t grid_y = 0; grid_y < dual.ngrid[1]; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < dual.ngrid[0]; ++grid_x) {
                const Complex expect = density_field_at(dual, grid_z, grid_y, grid_x);
                const std::size_t position = iplane * npt_plane + grid_y * dual.ngrid[0] + grid_x;
                const double error = std::abs(slab[position] - expect);
                EXPECT_TRUE(std::isfinite(error)) << "plane=" << iplane;
                largest_error = std::max(largest_error, error);
                largest_field = std::max(largest_field, std::abs(expect));
            }
        }
    }
    EXPECT_LE(largest_error, ANALYTIC_TOL)
        << "密度布局逆变换 slab vs 解析 Fourier 和绝对差 " << largest_error;
    EXPECT_GT(largest_field, NONZERO_FIELD);

    adm::Buffer<Complex> recovered(map.ngmax + SENTINEL_TAIL);
    std::fill_n(recovered.data(), recovered.size(), Complex(111.0, -111.0));
    poison(work.slab_work);
    poison(work.stick_density);
    poison(work.send_buf);
    poison(work.recv_buf);
    forward_density(cd, parts.density, dual, map, full_columns,
                    std::span<const Complex>(slab.data(), slab.size()),
                    std::span<Complex>(recovered.data(), recovered.size()), work);
    double coefficient_error = 0.0;
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        coefficient_error =
            std::max(coefficient_error, std::abs(recovered.data()[row] - coefficients.data()[row]));
    }
    EXPECT_LE(coefficient_error, ANALYTIC_TOL)
        << "密度布局正变换回全网格系数绝对差 " << coefficient_error;
    EXPECT_EQ(recovered.data()[map.ngmax], Complex(111.0, -111.0)) << "正变换写了尾哨兵";
}

// 门 4：nk=1 旧 golden 复用（grid4x3x5，并集单 k 退化为该 k 棒表；不校 g_index_glb）。
TEST(FftDualLayoutTest, ReusesSingleKGoldenNumericValues) {
    const adm::CommunicationDomain cd;
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/fft_kernel/grid4x3x5_p" +
                             std::to_string(cd.size()) + ".txt";
    if (!std::ifstream(path)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的旧 fft_kernel golden：" << path;
    }
    Golden golden;
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));
    DualCase dual;
    dual.ngrid = {golden.ngrid_x, golden.ngrid_y, golden.ngrid_z};
    dual.columns = golden.stick_columns;
    dual.lengths = golden.stick_len;
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, static_cast<std::size_t>(cd.size()),
                                        static_cast<std::size_t>(cd.rank()), parts));
    ASSERT_EQ(parts.wave.stick_owner, golden.owner) << "并集划分与旧 golden 的 owner 不一致";
    ASSERT_EQ(parts.wave.nplane_per_rank, golden.nplane);

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    const adm::PlanewaveParallelMapping map = golden_mapping(expected);
    ASSERT_TRUE(kernel_valid(parts.wave, map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));
    DualWorkspace work(dual, parts);
    ASSERT_EQ(expected.slab_in.size(), parts.wave.nplane_local * plane_size(dual));
    ASSERT_EQ(expected.g_out.size(), parts.wave.ng_local);

    adm::Buffer<Complex> grid_buf(expected.slab_in.size());
    adm::Buffer<Complex> g_buf(parts.wave.ng_local);
    std::copy(expected.slab_in.begin(), expected.slab_in.end(), grid_buf.data());
    forward_wave(cd, parts.wave, dual, map,
                 std::span<const Complex>(grid_buf.data(), grid_buf.size()),
                 std::span<Complex>(g_buf.data(), g_buf.size()), work);
    double forward_largest = 0.0;
    const double forward_difference = relative_difference(
        std::span<const Complex>(g_buf.data(), g_buf.size()),
        std::span<const Complex>(expected.g_out.data(), expected.g_out.size()), forward_largest);
    EXPECT_LE(forward_difference, GOLDEN_TOL)
        << "旧 golden 正向（P=" << cd.size() << "）相对差 " << forward_difference << "（绝对 "
        << forward_largest << "）";

    std::copy(expected.g_in.begin(), expected.g_in.end(), g_buf.data());
    inverse_wave(cd, parts.wave, dual, map, std::span<const Complex>(g_buf.data(), g_buf.size()),
                 std::span<Complex>(grid_buf.data(), grid_buf.size()), work);
    double backward_largest = 0.0;
    const double backward_difference = relative_difference(
        std::span<const Complex>(grid_buf.data(), grid_buf.size()),
        std::span<const Complex>(expected.slab_out.data(), expected.slab_out.size()),
        backward_largest);
    EXPECT_LE(backward_difference, GOLDEN_TOL)
        << "旧 golden 逆向（P=" << cd.size() << "）相对差 " << backward_difference << "（绝对 "
        << backward_largest << "）";
}

// 门 5：跨布局一致（同一 slab 场：wave gather 行 == density 同网格下标值）。
TEST(FftDualLayoutTest, CrossLayoutAgreesOnSameSlab) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(load_layout_cases(records));
    const LayoutCase* record = find_layout_case(records, "mp_2x2x2");
    ASSERT_NE(record, nullptr);
    const DualCase dual = dual_case_of(*record);
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    ASSERT_LE(nrank, dual.ngrid[2]);
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, nrank, irank, parts));
    DualWorkspace work(dual, parts);
    const std::vector<Int> full_columns =
        full_stick_columns(dual.ngrid[0] * dual.ngrid[1], dual.ngrid[1]);

    // 波函数并集布局单 k 映射（该 k 的活跃棒表是并集布局的子集；两布局棒归属不同，
    // 故先各自摊到全局网格表再全归约，才能跨布局比对）。
    adm::PlanewaveParallelMapping wave_map;
    ASSERT_TRUE(make_single_k_mapping(*record, parts.wave, 0U, wave_map));
    adm::PlanewaveParallelMapping density_map;
    ASSERT_TRUE(make_density_mapping(dual, parts.density, density_map));
    ASSERT_TRUE(kernel_valid(parts.wave, wave_map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));
    EXPECT_LE(wave_map.ngmax, parts.wave.ng_local);

    std::vector<Complex> slab = local_slab_of(dual, parts.wave);
    fill_random(std::span<Complex>(slab.data(), slab.size()), 71U);
    adm::Buffer<Complex> wave_g(wave_map.ngmax);
    adm::Buffer<Complex> density_g(density_map.ngmax);
    poison(work.slab_work);
    poison(work.stick_wave);
    poison(work.stick_density);
    poison(work.send_buf);
    poison(work.recv_buf);
    forward_wave(cd, parts.wave, dual, wave_map, std::span<const Complex>(slab.data(), slab.size()),
                 std::span<Complex>(wave_g.data(), wave_g.size()), work);
    forward_density(cd, parts.density, dual, density_map, full_columns,
                    std::span<const Complex>(slab.data(), slab.size()),
                    std::span<Complex>(density_g.data(), density_g.size()), work);

    // 按网格下标对齐（density 覆盖全网格，wave 是其球内子集；非逐位，容差判）。
    // 两布局的棒归属不同，先各自把本地行摊到全局网格表再全归约，才能跨布局比对。
    std::vector<Complex> wave_table(npt_total(dual), Complex{});
    std::vector<Complex> density_table(npt_total(dual), Complex{});
    for (std::size_t row = 0; row < wave_map.ngmax; ++row) {
        wave_table[static_cast<std::size_t>(wave_map.g_index_grid[row])] = wave_g.data()[row];
    }
    for (std::size_t row = 0; row < density_map.ngmax; ++row) {
        density_table[static_cast<std::size_t>(density_map.g_index_grid[row])] =
            density_g.data()[row];
    }
    std::vector<Complex> wave_global(npt_total(dual), Complex{});
    std::vector<Complex> density_global(npt_total(dual), Complex{});
    adm::allreduce(cd, wave_table.data(), wave_global.data(), wave_table.size());
    adm::allreduce(cd, density_table.data(), density_global.data(), density_table.size());
    double largest = 0.0;
    std::size_t checked = 0;
    for (std::size_t row = 0; row < wave_map.ngmax; ++row) {
        const std::size_t grid_position = static_cast<std::size_t>(wave_map.g_index_grid[row]);
        ASSERT_LT(grid_position, density_global.size());
        largest =
            std::max(largest, std::abs(wave_global[grid_position] - density_global[grid_position]));
        ++checked;
    }
    std::size_t global_checked = 0U;
    adm::allreduce(cd, &checked, &global_checked, 1U);
    EXPECT_GT(global_checked, 0U) << "本 k 在全局必须至少有一行可对照";
    EXPECT_LE(largest, CROSS_TOL) << "跨布局同网格下标系数最大绝对差 " << largest << "（P=" << nrank
                                  << "）";
}

// 门 6：密度 balanced↔inherit 数值等价（填补 16a-5 从未实测的缺口）。
TEST(FftDualLayoutTest, DensityBalancedEqualsInherit) {
    const adm::CommunicationDomain cd;
    const DualCase dual = make_synthetic_case();
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, nrank, irank, parts));
    const std::size_t nstick = dual.ngrid[0] * dual.ngrid[1];
    const std::vector<std::size_t> full_lengths(nstick, dual.ngrid[2]);
    const adm::FftGridRankPartition density_balanced =
        adm::build_fft_partition_balanced(full_lengths, dual.ngrid[2], nrank, irank);
    ASSERT_TRUE(partition_valid(density_balanced));
    ASSERT_EQ(density_balanced.nplane_local, parts.density.nplane_local);
    const std::vector<Int> full_columns = full_stick_columns(nstick, dual.ngrid[1]);

    DualWorkspace work(dual, parts);
    adm::Buffer<Complex> stick_balanced(density_balanced.ns_local * dual.ngrid[2]);
    adm::Buffer<fftw_plan> plans_balanced(adm::FFT_PLAN_COUNT);
    adm::make_fft_plans(dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], density_balanced.nplane_local,
                        density_balanced.ns_local, work.slab_work, stick_balanced, plans_balanced);

    adm::PlanewaveParallelMapping map_balanced;
    adm::PlanewaveParallelMapping map_inherit;
    ASSERT_TRUE(make_density_mapping(dual, density_balanced, map_balanced));
    ASSERT_TRUE(make_density_mapping(dual, parts.density, map_inherit));
    ASSERT_EQ(map_balanced.ngmax, map_inherit.ngmax);

    // 正变换：同一 slab 场，两种密度划分的系数按 g_index_grid 对齐后必须一致。
    std::vector<Complex> slab = local_slab_of(dual, parts.density);
    fill_random(std::span<Complex>(slab.data(), slab.size()), 97U);
    adm::Buffer<Complex> g_balanced(map_balanced.ngmax);
    adm::Buffer<Complex> g_inherit(map_inherit.ngmax);
    poison(work.slab_work);
    poison(work.stick_density);
    poison(stick_balanced);
    poison(work.send_buf);
    poison(work.recv_buf);
    // 独立 balanced 划分 ⇒ 校验工作区按它的 ns_local/nrank 定尺（测试侧本地持有）。
    std::vector<std::size_t> balanced_locals(density_balanced.ns_local, 0U);
    std::vector<std::size_t> balanced_counts(density_balanced.nrank, 0U);
    adm::fft_grid_to_g(cd, density_balanced, map_balanced, dual.ngrid[0], dual.ngrid[1],
                       dual.ngrid[2], full_columns,
                       std::span<const Complex>(slab.data(), slab.size()),
                       std::span<Complex>(g_balanced.data(), g_balanced.size()), work.slab_work,
                       stick_balanced, work.send_buf, work.recv_buf, plans_balanced,
                       work.validate_taken, balanced_locals, balanced_counts);
    forward_density(cd, parts.density, dual, map_inherit, full_columns,
                    std::span<const Complex>(slab.data(), slab.size()),
                    std::span<Complex>(g_inherit.data(), g_inherit.size()), work);

    std::vector<Complex> table_balanced(npt_total(dual), Complex{});
    std::vector<Complex> table_inherit(npt_total(dual), Complex{});
    for (std::size_t row = 0; row < map_balanced.ngmax; ++row) {
        table_balanced[static_cast<std::size_t>(map_balanced.g_index_grid[row])] =
            g_balanced.data()[row];
    }
    for (std::size_t row = 0; row < map_inherit.ngmax; ++row) {
        table_inherit[static_cast<std::size_t>(map_inherit.g_index_grid[row])] =
            g_inherit.data()[row];
    }
    std::vector<Complex> reduced_balanced(npt_total(dual), Complex{});
    std::vector<Complex> reduced_inherit(npt_total(dual), Complex{});
    adm::allreduce(cd, table_balanced.data(), reduced_balanced.data(), table_balanced.size());
    adm::allreduce(cd, table_inherit.data(), reduced_inherit.data(), table_inherit.size());
    double largest_forward = 0.0;
    const double forward_difference = relative_difference(
        std::span<const Complex>(reduced_balanced.data(), reduced_balanced.size()),
        std::span<const Complex>(reduced_inherit.data(), reduced_inherit.size()), largest_forward);
    EXPECT_LE(forward_difference, CROSS_TOL)
        << "密度 balanced vs inherit 正变换相对差 " << forward_difference << "（绝对 "
        << largest_forward << "）";

    // 逆变换：同一全局系数函数（按网格位置），两种划分的本地 slab 必须一致。
    for (std::size_t row = 0; row < map_balanced.ngmax; ++row) {
        const std::size_t position = static_cast<std::size_t>(map_balanced.g_index_grid[row]);
        const std::size_t grid_z = position / plane_size(dual);
        const std::size_t grid_y = (position % plane_size(dual)) / dual.ngrid[0];
        const std::size_t grid_x = position % dual.ngrid[0];
        g_balanced.data()[row] = analytic_coefficient(
            static_cast<Int>(grid_x), static_cast<Int>(grid_y), static_cast<Int>(grid_z));
    }
    for (std::size_t row = 0; row < map_inherit.ngmax; ++row) {
        const std::size_t position = static_cast<std::size_t>(map_inherit.g_index_grid[row]);
        const std::size_t grid_z = position / plane_size(dual);
        const std::size_t grid_y = (position % plane_size(dual)) / dual.ngrid[0];
        const std::size_t grid_x = position % dual.ngrid[0];
        g_inherit.data()[row] = analytic_coefficient(
            static_cast<Int>(grid_x), static_cast<Int>(grid_y), static_cast<Int>(grid_z));
    }
    std::vector<Complex> slab_balanced = local_slab_of(dual, density_balanced);
    std::vector<Complex> slab_inherit = local_slab_of(dual, parts.density);
    poison(work.slab_work);
    poison(work.stick_density);
    poison(stick_balanced);
    poison(work.send_buf);
    poison(work.recv_buf);
    adm::fft_g_to_grid(cd, density_balanced, map_balanced, dual.ngrid[0], dual.ngrid[1],
                       dual.ngrid[2], full_columns,
                       std::span<const Complex>(g_balanced.data(), g_balanced.size()),
                       std::span<Complex>(slab_balanced.data(), slab_balanced.size()),
                       work.slab_work, stick_balanced, work.send_buf, work.recv_buf, plans_balanced,
                       work.validate_taken, balanced_locals, balanced_counts);
    inverse_density(cd, parts.density, dual, map_inherit, full_columns,
                    std::span<const Complex>(g_inherit.data(), g_inherit.size()),
                    std::span<Complex>(slab_inherit.data(), slab_inherit.size()), work);
    double largest_inverse = 0.0;
    const double inverse_difference = relative_difference(
        std::span<const Complex>(slab_balanced.data(), slab_balanced.size()),
        std::span<const Complex>(slab_inherit.data(), slab_inherit.size()), largest_inverse);
    EXPECT_LE(inverse_difference, CROSS_TOL)
        << "密度 balanced vs inherit 逆变换相对差 " << inverse_difference << "（绝对 "
        << largest_inverse << "）";
    adm::destroy_fft_plans(plans_balanced);
}

// 门 7：零棒 / 零行 rank 本地实空间场非零（>1e-3）且仍在集合通信内（ADR-0035:40）。
TEST(FftDualLayoutTest, ZeroStickAndEmptyRowRanksKeepNonzeroField) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(load_layout_cases(records));

    // 7a 零棒 rank：tiny_gamma 单根并集棒，P>1 必然出现不持棒的 rank。
    const LayoutCase* small_case = find_layout_case(records, "tiny_gamma");
    ASSERT_NE(small_case, nullptr);
    const DualCase small_dual = dual_case_of(*small_case);
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    ASSERT_LE(nrank, small_dual.ngrid[2]);
    LayoutPartitions small_parts;
    ASSERT_TRUE(build_layout_partitions(small_dual, nrank, irank, small_parts));
    ASSERT_EQ(small_parts.wave.ns_total, 1U);
    adm::PlanewaveParallelMapping small_map;
    ASSERT_TRUE(make_single_k_mapping(*small_case, small_parts.wave, 0U, small_map));
    ASSERT_TRUE(kernel_valid(small_parts.wave, small_map, small_dual.ngrid[0], small_dual.ngrid[1],
                             small_dual.ngrid[2]));
    DualWorkspace small_work(small_dual, small_parts);

    adm::Buffer<Complex> small_coefficients(small_map.ngmax);
    for (std::size_t ig = 0; ig < small_map.ngmax; ++ig) {
        small_coefficients.data()[ig] = analytic_coefficient(
            grid_index_of(small_map.g_miller_index[ig * 3U + 0U], small_dual.ngrid[0]),
            grid_index_of(small_map.g_miller_index[ig * 3U + 1U], small_dual.ngrid[1]),
            grid_index_of(small_map.g_miller_index[ig * 3U + 2U], small_dual.ngrid[2]));
    }
    std::vector<Complex> small_slab = local_slab_of(small_dual, small_parts.wave);
    poison(small_work.slab_work);
    poison(small_work.stick_wave);
    poison(small_work.send_buf);
    poison(small_work.recv_buf);
    inverse_wave(cd, small_parts.wave, small_dual, small_map,
                 std::span<const Complex>(small_coefficients.data(), small_coefficients.size()),
                 std::span<Complex>(small_slab.data(), small_slab.size()), small_work);
    const std::size_t small_zero_stick = small_parts.wave.ns_local == 0U ? 1U : 0U;
    std::size_t small_zero_global = 0U;
    adm::allreduce(cd, &small_zero_stick, &small_zero_global, 1U);
    if (nrank > 1U) {
        EXPECT_GT(small_zero_global, 0U) << "small_gamma 在 P>1 必须有零棒 rank";
    }
    double small_largest = 0.0;
    const std::size_t npt_plane = plane_size(small_dual);
    for (std::size_t iplane = 0; iplane < small_parts.wave.nplane_local; ++iplane) {
        for (std::size_t grid_y = 0; grid_y < small_dual.ngrid[1]; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < small_dual.ngrid[0]; ++grid_x) {
                small_largest = std::max(
                    small_largest,
                    std::abs(
                        small_slab[iplane * npt_plane + grid_y * small_dual.ngrid[0] + grid_x]));
            }
        }
    }
    EXPECT_GT(small_largest, NONZERO_FIELD)
        << "零棒/持有棒的 rank 本地实空间场都必须非零（实测最大 " << small_largest
        << "，ns_local=" << small_parts.wave.ns_local << "）";

    // 7b 零行 k 空 map（ns_local>0 但该 k 无本地行）：nk=1、ngmax=0 合法且仍收非零本地场。
    const LayoutCase* many_k = find_layout_case(records, "mp_2x2x2");
    ASSERT_NE(many_k, nullptr);
    const DualCase multi_k_dual = dual_case_of(*many_k);
    ASSERT_LE(nrank, multi_k_dual.ngrid[2]);
    LayoutPartitions multi_k_parts;
    ASSERT_TRUE(build_layout_partitions(multi_k_dual, nrank, irank, multi_k_parts));
    DualWorkspace multi_k_work(multi_k_dual, multi_k_parts);
    std::size_t local_zero_rows = 0U;
    const std::size_t multi_k_npt_plane = plane_size(multi_k_dual);
    for (std::size_t ik = 0; ik < many_k->sphere_index.size(); ++ik) {
        adm::PlanewaveParallelMapping map;
        ASSERT_TRUE(make_single_k_mapping(*many_k, multi_k_parts.wave, ik, map)) << "k=" << ik;
        EXPECT_TRUE(adm::is_mapping_valid(map)) << "k=" << ik;
        EXPECT_TRUE(kernel_valid(multi_k_parts.wave, map, multi_k_dual.ngrid[0],
                                 multi_k_dual.ngrid[1], multi_k_dual.ngrid[2]))
            << "k=" << ik;
        // 每个 k 都要所有 rank 一起进（集合语义）；零行 rank 本 map 为空、系数零长。
        adm::Buffer<Complex> coefficients(map.ngmax);
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            coefficients.data()[ig] = analytic_coefficient(
                grid_index_of(map.g_miller_index[ig * 3U + 0U], multi_k_dual.ngrid[0]),
                grid_index_of(map.g_miller_index[ig * 3U + 1U], multi_k_dual.ngrid[1]),
                grid_index_of(map.g_miller_index[ig * 3U + 2U], multi_k_dual.ngrid[2]));
        }
        std::vector<Complex> slab = local_slab_of(multi_k_dual, multi_k_parts.wave);
        poison(multi_k_work.slab_work);
        poison(multi_k_work.stick_wave);
        poison(multi_k_work.send_buf);
        poison(multi_k_work.recv_buf);
        inverse_wave(cd, multi_k_parts.wave, multi_k_dual, map,
                     std::span<const Complex>(coefficients.data(), coefficients.size()),
                     std::span<Complex>(slab.data(), slab.size()), multi_k_work);
        double largest = 0.0;
        double analytic_largest = 0.0;
        for (std::size_t iplane = 0; iplane < multi_k_parts.wave.nplane_local; ++iplane) {
            const std::size_t grid_z =
                multi_k_parts.wave.plane_start[multi_k_parts.wave.irank] + iplane;
            for (std::size_t grid_y = 0; grid_y < multi_k_dual.ngrid[1]; ++grid_y) {
                for (std::size_t grid_x = 0; grid_x < multi_k_dual.ngrid[0]; ++grid_x) {
                    Complex expect{};
                    for (std::size_t row = 0; row < many_k->sphere_index[ik].size(); ++row) {
                        const Int miller_x = many_k->sphere_miller[ik][3U * row + 0U];
                        const Int miller_y = many_k->sphere_miller[ik][3U * row + 1U];
                        const Int miller_z = many_k->sphere_miller[ik][3U * row + 2U];
                        expect +=
                            analytic_coefficient(grid_index_of(miller_x, multi_k_dual.ngrid[0]),
                                                 grid_index_of(miller_y, multi_k_dual.ngrid[1]),
                                                 grid_index_of(miller_z, multi_k_dual.ngrid[2])) *
                            fourier_mode(miller_x, miller_y, miller_z, multi_k_dual, grid_x, grid_y,
                                         grid_z);
                    }
                    const std::size_t position =
                        iplane * multi_k_npt_plane + grid_y * multi_k_dual.ngrid[0] + grid_x;
                    EXPECT_TRUE(std::isfinite(slab[position].real()) &&
                                std::isfinite(slab[position].imag()));
                    largest = std::max(largest, std::abs(slab[position]));
                    analytic_largest =
                        std::max(analytic_largest, std::abs(slab[position] - expect));
                }
            }
        }
        EXPECT_LE(analytic_largest, ANALYTIC_TOL)
            << "单 k 逆变换 slab vs 解析 Fourier 和（k=" << ik << "）";
        if (multi_k_parts.wave.ns_local > 0U && map.ngmax == 0U) {
            ++local_zero_rows;
            EXPECT_GT(largest, NONZERO_FIELD)
                << "零行 k=" << ik << " 的 rank 本地场必须非零（实测 " << largest << "）";
        }
    }
    std::size_t global_zero_rows = 0U;
    adm::allreduce(cd, &local_zero_rows, &global_zero_rows, 1U);
    if (nrank > 1U) {
        EXPECT_GT(global_zero_rows, 0U) << "mp_2x2x2 在 P>1 必须有零行 rank";
    } else if (global_zero_rows == 0U) {
        RecordProperty("zero_row_note", "单进程下没有零行 rank，仅验证各 k 空/满 map 合法性");
    }

    // 空 map 契约：nk=1、ngmax=0、无本地棒时逆变换合法（零场，不死锁）。
    adm::PlanewaveParallelMapping empty_map;
    empty_map.nk = 1;
    empty_map.ngmax = 0;
    empty_map.ng_per_k.assign(1U, 0U);
    EXPECT_TRUE(adm::is_mapping_valid(empty_map));
    EXPECT_TRUE(kernel_valid(multi_k_parts.wave, empty_map, multi_k_dual.ngrid[0],
                             multi_k_dual.ngrid[1], multi_k_dual.ngrid[2]));
    std::vector<Complex> empty_slab = local_slab_of(multi_k_dual, multi_k_parts.wave);
    poison(multi_k_work.slab_work);
    poison(multi_k_work.stick_wave);
    poison(multi_k_work.send_buf);
    poison(multi_k_work.recv_buf);
    inverse_wave(cd, multi_k_parts.wave, multi_k_dual, empty_map, std::span<const Complex>(),
                 std::span<Complex>(empty_slab.data(), empty_slab.size()), multi_k_work);
    for (const Complex value : empty_slab) {
        EXPECT_EQ(value, Complex{}) << "空 map 的逆变换必须给出零场";
    }
}

// 门 8：plans 与 ns_local 不匹配（换 part 不重建）→ 断言拒（单进程 death test，仿 a4）。
TEST(FftDualLayoutTest, RejectsPlansFromOtherLayout) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "尺寸门 death test 只在单进程钉（MPI 多 fork 子进程不稳定）";
    }
    const DualCase dual = make_synthetic_case();
    LayoutPartitions parts;
    ASSERT_TRUE(build_layout_partitions(dual, 1U, 0U, parts));
    const std::size_t npt_plane = plane_size(dual);

    // 零棒划分：ns_total==0 ⇒ z plan 必须为 null（与本 rank 持 1 根棒的 wave plans 相反）。
    const adm::FftGridRankPartition empty_part =
        adm::build_fft_partition_balanced({}, dual.ngrid[2], 1U, 0U);
    ASSERT_TRUE(partition_valid(empty_part));
    ASSERT_EQ(empty_part.ns_local, 0U);
    ASSERT_EQ(empty_part.nplane_local, dual.ngrid[2]);
    adm::PlanewaveParallelMapping empty_map;
    empty_map.nk = 1;
    empty_map.ngmax = 0;
    empty_map.ng_per_k.assign(1U, 0U);
    ASSERT_TRUE(kernel_valid(empty_part, empty_map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2]));

    adm::Buffer<Complex> slab_work(empty_part.nplane_local * npt_plane);
    adm::Buffer<Complex> stick_empty(0U);
    adm::Buffer<fftw_plan> plans_empty(adm::FFT_PLAN_COUNT);
    adm::make_fft_plans(dual.ngrid[0], dual.ngrid[1], dual.ngrid[2], empty_part.nplane_local,
                        empty_part.ns_local, slab_work, stick_empty, plans_empty);
    ASSERT_EQ(plans_empty.data()[1], nullptr) << "零棒 rank 的 z plan 必须为 null";

    // 正确用法：同一零棒划分 + 零棒 plans 合法。
    const std::vector<Int> empty_columns;
    adm::Buffer<Complex> field_g(0U);
    adm::Buffer<Complex> field_grid(empty_part.nplane_local * npt_plane);
    std::vector<std::size_t> empty_locals(empty_part.ns_local, 0U);
    std::vector<char> empty_taken(npt_plane, 0);
    std::vector<std::size_t> empty_counts(empty_part.nrank, 0U);
    adm::fft_g_to_grid(cd, empty_part, empty_map, dual.ngrid[0], dual.ngrid[1], dual.ngrid[2],
                       empty_columns, std::span<const Complex>(field_g.data(), field_g.size()),
                       std::span<Complex>(field_grid.data(), field_grid.size()), slab_work,
                       stick_empty, stick_empty, stick_empty, plans_empty, empty_taken,
                       empty_locals, empty_counts);
    // 反例：拿持棒的 wave plans 喂零棒划分 ⇒ 断言拒（plan/ns_local 绑定）。
    DualWorkspace wave_work(dual, parts);
    ASSERT_NE(wave_work.plans_wave.data()[1], nullptr) << "wave plans 的 z 槽必须非空";
    EXPECT_DEATH(
        {
            adm::fft_g_to_grid(cd, empty_part, empty_map, dual.ngrid[0], dual.ngrid[1],
                               dual.ngrid[2], empty_columns,
                               std::span<const Complex>(field_g.data(), field_g.size()),
                               std::span<Complex>(field_grid.data(), field_grid.size()), slab_work,
                               stick_empty, stick_empty, stick_empty, wave_work.plans_wave,
                               empty_taken, empty_locals, empty_counts);
        },
        "");
    adm::destroy_fft_plans(plans_empty);
}

} // namespace
