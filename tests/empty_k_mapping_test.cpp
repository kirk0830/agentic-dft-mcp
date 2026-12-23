#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <span>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/rho.h"

#include "tolerance_mode.h"

// ADR-0035 零本地行：空 G rank 的本地场/rho 非零；active 集合为合成标注，非物理球枚举。

namespace {

using Complex = std::complex<double>;

constexpr std::size_t GRID_X = 3;
constexpr std::size_t GRID_Y = 3;
constexpr std::size_t GRID_Z = 5;
constexpr std::size_t BAND_COUNT = 2; // 至少两带，不得用 nband=0 绕开逐带集合路径
constexpr std::size_t KB_RANK = 2; // 非零投影子秩，不得用 kb_rank=0 绕开 overlap 归约
//: 逆/正 FFT、ρ、hpsi vs 解析 Fourier 和/直接收缩：按参考量级相对化 + floor
//: （这些是本地 elementwise + FFT transpose 重分布，无跨 rank 求和序 ⇒ 两档同值）。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4 最坏）：本地 Fourier 场 1.34e-13、ρ 1.07e-14、
//: 积分电荷 7.11e-15、hpsi 9.16e-16、正变换系数 3.37e-16 ⇒ 选定 1e-12·|ref| + floor 1e-14，
//: |ref| O(1e-1) 时裕度 ≥7×。
constexpr double ANALYTIC_SERIAL_TOL = 1e-12;
constexpr double ANALYTIC_MPI_TOL = 1e-12;
constexpr double ANALYTIC_FLOOR = 1e-14;
//: 全局积分电荷经 allreduce（:453）⇒ 接分档，按 expect_charge 量级相对化 + floor。
constexpr double CHARGE_SERIAL_TOL = 1e-12;
constexpr double CHARGE_MPI_TOL = 1e-11;
constexpr double CHARGE_FLOOR = 1e-14;
constexpr double TWO_PI = 6.283185307179586476925286766559;

constexpr std::int32_t POTENTIAL_MODE_X = 1;
constexpr std::int32_t POTENTIAL_MODE_Y = 1;
constexpr std::int32_t POTENTIAL_MODE_Z = 0;
constexpr double POTENTIAL_BASE = 0.75;
constexpr Complex POTENTIAL_AMPLITUDE(0.35, 0.2);

std::size_t plane_size() {
    return GRID_X * GRID_Y;
}

std::size_t npt_total() {
    return GRID_X * GRID_Y * GRID_Z;
}

double cell_volume() {
    return static_cast<double>(npt_total()); // 合成体积 Ω=45（npt），不是单位长度体积
}

// ADR-0079 D3：布局校验工作区（caller-owned）。测试侧在每张用例的局部持有。
struct ValidateScratch {
    explicit ValidateScratch(const adm::FftGridRankPartition& part)
        : taken(plane_size(), 0), locals(part.ns_local, 0U), counts(part.nrank, 0U) {}
    std::vector<char> taken;
    std::vector<std::size_t> locals;
    std::vector<std::size_t> counts;
};

bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool kernel_valid(const adm::FftGridRankPartition& part, const adm::PlanewaveParallelMapping& map,
                  std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_kernel_valid(part, map, ngrid_x, ngrid_y, ngrid_z, ns_counted);
}

// 规范棒序：全局棒号 ix*ny+iy 严格升序。
std::vector<std::int32_t> full_stick_columns() {
    std::vector<std::int32_t> columns;
    for (std::int32_t column_x = 0; column_x < static_cast<std::int32_t>(GRID_X); ++column_x) {
        for (std::int32_t column_y = 0; column_y < static_cast<std::int32_t>(GRID_Y); ++column_y) {
            columns.push_back(column_x);
            columns.push_back(column_y);
        }
    }
    return columns;
}

std::vector<std::size_t> full_stick_len() {
    return std::vector<std::size_t>(GRID_X * GRID_Y, GRID_Z);
}

std::size_t column_offset(std::size_t column_x, std::size_t column_y) {
    return column_y * GRID_X + column_x;
}

// numpy FFT signed frequency：偶数网格 Nyquist 取最负，奇偶统一按 i >= (n+1)/2 取负。
std::int32_t signed_frequency(std::int32_t grid_index, std::size_t extent) {
    const auto half = static_cast<std::int32_t>((extent + 1) / 2);
    return grid_index >= half ? grid_index - static_cast<std::int32_t>(extent) : grid_index;
}

std::int32_t grid_index_of(std::int32_t frequency, std::size_t extent) {
    return frequency < 0 ? frequency + static_cast<std::int32_t>(extent) : frequency;
}

std::size_t wrapped_difference(std::int32_t coordinate, std::int32_t shift, std::size_t extent) {
    const auto converted = static_cast<std::int32_t>(extent);
    const std::int32_t remainder = (coordinate - shift) % converted;
    return static_cast<std::size_t>(remainder < 0 ? remainder + converted : remainder);
}

bool column_is_active(const adm::FftGridRankPartition& part, std::size_t empty_rank,
                      std::size_t column_x, std::size_t column_y) {
    const std::size_t stick = column_x * GRID_Y + column_y;
    return static_cast<std::size_t>(part.stick_owner[stick]) != empty_rank;
}

// 全局同一系数公式：每个 (band, G) 都有非零幅值，使“其他 rank 的系数非零”成立。
Complex global_coefficient(std::size_t band, std::int32_t grid_x, std::int32_t grid_y,
                           std::int32_t grid_z) {
    const double amplitude = 0.6 + 0.2 * static_cast<double>(band);
    const double angle = 0.7 * static_cast<double>(band) + 0.31 * static_cast<double>(grid_x) +
                         0.53 * static_cast<double>(grid_y) + 0.17 * static_cast<double>(grid_z);
    return amplitude * Complex(std::cos(angle), std::sin(angle));
}

Complex plane_wave(std::int32_t frequency_x, std::int32_t frequency_y, std::int32_t frequency_z,
                   std::size_t grid_x, std::size_t grid_y, std::size_t grid_z) {
    const double phase = TWO_PI * (static_cast<double>(frequency_x) * static_cast<double>(grid_x) /
                                       static_cast<double>(GRID_X) +
                                   static_cast<double>(frequency_y) * static_cast<double>(grid_y) /
                                       static_cast<double>(GRID_Y) +
                                   static_cast<double>(frequency_z) * static_cast<double>(grid_z) /
                                       static_cast<double>(GRID_Z));
    return Complex(std::cos(phase), std::sin(phase));
}

double kinetic_value(std::int32_t grid_x, std::int32_t grid_y, std::int32_t grid_z) {
    const double frequency_x = static_cast<double>(signed_frequency(grid_x, GRID_X));
    const double frequency_y = static_cast<double>(signed_frequency(grid_y, GRID_Y));
    const double frequency_z = static_cast<double>(signed_frequency(grid_z, GRID_Z));
    return 0.5 *
           (frequency_x * frequency_x + frequency_y * frequency_y + frequency_z * frequency_z);
}

Complex projector_value(std::size_t rank_index, std::int32_t grid_x, std::int32_t grid_y,
                        std::int32_t grid_z) {
    const double angle = 0.4 * static_cast<double>(rank_index) + 0.9 * static_cast<double>(grid_x) +
                         1.3 * static_cast<double>(grid_y) + 0.7 * static_cast<double>(grid_z);
    return Complex(std::cos(angle), std::sin(angle));
}

double coupling_value(std::size_t target, std::size_t source) {
    const double table[KB_RANK][KB_RANK] = {{1.5, 0.4}, {0.4, 0.9}};
    return table[target][source];
}

// 空 G rank 用紧凑零行，其余 rank 用其全部本地行（合成 active 集）。
adm::PlanewaveParallelMapping make_single_k_mapping(const adm::FftGridRankPartition& part,
                                                    const std::vector<std::int32_t>& stick_columns,
                                                    std::size_t empty_rank) {
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ng_per_k.assign(1, 0);
    if (part.irank == empty_rank) {
        return map; // nk=1、ngmax=0、四表全空：本 rank 在这个 k 上没有行
    }
    const std::size_t npt_plane = plane_size();
    map.ngmax = part.ng_local;
    map.ng_per_k[0] = part.ng_local;
    map.g_miller_index.resize(part.ng_local * 3, 0);
    map.g_index_glb.resize(part.ng_local, 0);
    map.g_index_fft.resize(part.ng_local, 0);
    map.g_index_grid.resize(part.ng_local, 0);

    std::size_t local_row = 0;
    std::size_t row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        const std::int32_t column_x = stick_columns[istick * adm::STICK_COLUMN_STRIDE];
        const std::int32_t column_y = stick_columns[istick * adm::STICK_COLUMN_STRIDE + 1];
        for (std::int32_t plane_z = 0; plane_z < static_cast<std::int32_t>(GRID_Z); ++plane_z) {
            map.g_miller_index[row * 3 + 0] = signed_frequency(column_x, GRID_X);
            map.g_miller_index[row * 3 + 1] = signed_frequency(column_y, GRID_Y);
            map.g_miller_index[row * 3 + 2] = signed_frequency(plane_z, GRID_Z);
            map.g_index_glb[row] = static_cast<std::int32_t>(
                (column_x * static_cast<std::int32_t>(GRID_Y) + column_y) *
                    static_cast<std::int32_t>(GRID_Z) +
                plane_z);
            map.g_index_fft[row] =
                static_cast<std::int32_t>(local_row * GRID_Z + static_cast<std::size_t>(plane_z));
            map.g_index_grid[row] =
                static_cast<std::int32_t>(column_offset(static_cast<std::size_t>(column_x),
                                                        static_cast<std::size_t>(column_y)) +
                                          static_cast<std::size_t>(plane_z) * npt_plane);
            row += 1;
        }
        local_row += 1;
    }
    return map;
}

adm::PlanewaveParallelMapping make_all_empty_mapping() {
    adm::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 0;
    map.ng_per_k = {0};
    return map;
}

void poison(adm::Buffer<Complex>& buffer) {
    std::fill_n(buffer.data(), buffer.size(), Complex(1234.5, -987.25));
}

void poison(adm::Buffer<double>& buffer) {
    std::fill_n(buffer.data(), buffer.size(), -4242.0);
}

// 独立解析 Fourier 和：u(r) = Σ_{G active} c_G e^{+iG·r}（与 FFT 实现无关的直算参考）。
Complex expect_field(const adm::FftGridRankPartition& part, std::size_t empty_rank,
                     std::size_t band, std::size_t grid_z, std::size_t column_y,
                     std::size_t column_x) {
    Complex sum{};
    for (std::int32_t active_x = 0; active_x < static_cast<std::int32_t>(GRID_X); ++active_x) {
        for (std::int32_t active_y = 0; active_y < static_cast<std::int32_t>(GRID_Y); ++active_y) {
            if (!column_is_active(part, empty_rank, static_cast<std::size_t>(active_x),
                                  static_cast<std::size_t>(active_y))) {
                continue;
            }
            for (std::int32_t active_z = 0; active_z < static_cast<std::int32_t>(GRID_Z);
                 ++active_z) {
                sum += global_coefficient(band, active_x, active_y, active_z) *
                       plane_wave(active_x, active_y, active_z, column_x, column_y, grid_z);
            }
        }
    }
    return sum;
}

double active_coefficient_norm(const adm::FftGridRankPartition& part, std::size_t empty_rank,
                               std::size_t band) {
    double sum = 0.0;
    for (std::int32_t active_x = 0; active_x < static_cast<std::int32_t>(GRID_X); ++active_x) {
        for (std::int32_t active_y = 0; active_y < static_cast<std::int32_t>(GRID_Y); ++active_y) {
            if (!column_is_active(part, empty_rank, static_cast<std::size_t>(active_x),
                                  static_cast<std::size_t>(active_y))) {
                continue;
            }
            for (std::int32_t active_z = 0; active_z < static_cast<std::int32_t>(GRID_Z);
                 ++active_z) {
                sum += std::norm(global_coefficient(band, active_x, active_y, active_z));
            }
        }
    }
    return sum;
}

// 全局 becp = P†ψ（空 G rank 的 P 行为零长，但它仍须进 allreduce；故参考直接按全球 G 求和）。
Complex band_becp(const adm::FftGridRankPartition& part, std::size_t empty_rank, std::size_t band,
                  std::size_t rank_index) {
    Complex sum{};
    for (std::int32_t active_x = 0; active_x < static_cast<std::int32_t>(GRID_X); ++active_x) {
        for (std::int32_t active_y = 0; active_y < static_cast<std::int32_t>(GRID_Y); ++active_y) {
            if (!column_is_active(part, empty_rank, static_cast<std::size_t>(active_x),
                                  static_cast<std::size_t>(active_y))) {
                continue;
            }
            for (std::int32_t active_z = 0; active_z < static_cast<std::int32_t>(GRID_Z);
                 ++active_z) {
                sum += std::conj(projector_value(rank_index, active_x, active_y, active_z)) *
                       global_coefficient(band, active_x, active_y, active_z);
            }
        }
    }
    return sum;
}

Complex band_becp_coupled(const adm::FftGridRankPartition& part, std::size_t empty_rank,
                          std::size_t band, std::size_t target) {
    Complex sum{};
    for (std::size_t source = 0; source < KB_RANK; ++source) {
        sum += coupling_value(target, source) * band_becp(part, empty_rank, band, source);
    }
    return sum;
}

// 直接收缩参考：kinetic·ψ + (v0·ψ_G + v1·ψ_{G-m}) + (1/Ω)·P·C·P†ψ。
Complex expect_hpsi(const adm::FftGridRankPartition& part, std::size_t empty_rank, std::size_t band,
                    std::int32_t grid_x, std::int32_t grid_y, std::int32_t grid_z) {
    const Complex coefficient = global_coefficient(band, grid_x, grid_y, grid_z);
    Complex total = kinetic_value(grid_x, grid_y, grid_z) * coefficient;
    total += POTENTIAL_BASE * coefficient;
    const auto previous_x = wrapped_difference(grid_x, POTENTIAL_MODE_X, GRID_X);
    const auto previous_y = wrapped_difference(grid_y, POTENTIAL_MODE_Y, GRID_Y);
    const auto previous_z = wrapped_difference(grid_z, POTENTIAL_MODE_Z, GRID_Z);
    if (column_is_active(part, empty_rank, previous_x, previous_y)) {
        total +=
            POTENTIAL_AMPLITUDE * global_coefficient(band, static_cast<std::int32_t>(previous_x),
                                                     static_cast<std::int32_t>(previous_y),
                                                     static_cast<std::int32_t>(previous_z));
    }
    Complex kb_sum{};
    for (std::size_t target = 0; target < KB_RANK; ++target) {
        kb_sum += projector_value(target, grid_x, grid_y, grid_z) *
                  band_becp_coupled(part, empty_rank, band, target);
    }
    total += kb_sum * (1.0 / cell_volume());
    return total;
}

void fill_potential_grid(adm::Buffer<Complex>& potential_grid,
                         const adm::FftGridRankPartition& part) {
    const std::size_t npt_plane = plane_size();
    for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
        const std::size_t grid_z = part.plane_start[part.irank] + iplane;
        for (std::size_t column_y = 0; column_y < GRID_Y; ++column_y) {
            for (std::size_t column_x = 0; column_x < GRID_X; ++column_x) {
                const std::size_t position = iplane * npt_plane + column_y * GRID_X + column_x;
                potential_grid.data()[position] =
                    POTENTIAL_BASE +
                    POTENTIAL_AMPLITUDE * plane_wave(POTENTIAL_MODE_X, POTENTIAL_MODE_Y,
                                                     POTENTIAL_MODE_Z, column_x, column_y, grid_z);
            }
        }
    }
}

// 一张单 k map 的完整消费链：FFT 逆/正变换、rho、hpsi（动能+局域势+KB）。
void check_single_k_chain(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                          const std::vector<std::int32_t>& stick_columns, std::size_t empty_rank,
                          adm::Buffer<Complex>& slab_work, adm::Buffer<Complex>& stick_work,
                          adm::Buffer<Complex>& send_buf, adm::Buffer<Complex>& recv_buf,
                          const adm::Buffer<fftw_plan>& plans) {
    const double analytic_tol = adm_test::select_tol(ANALYTIC_SERIAL_TOL, ANALYTIC_MPI_TOL);
    const double charge_tol = adm_test::select_tol(CHARGE_SERIAL_TOL, CHARGE_MPI_TOL);
    const std::size_t npt_plane = plane_size();
    const std::size_t npt_loc = part.nplane_local * npt_plane;
    const adm::PlanewaveParallelMapping map =
        make_single_k_mapping(part, stick_columns, empty_rank);
    ValidateScratch scratch(part);

    EXPECT_TRUE(adm::is_mapping_valid(map));
    EXPECT_TRUE(adm::mapping_fits_partition(map, part));
    EXPECT_TRUE(kernel_valid(part, map, GRID_X, GRID_Y, GRID_Z));
    if (part.irank == empty_rank) {
        EXPECT_GT(part.ns_local, 0U) << "空 G rank 必须持有棒（不是零棒退化）";
        EXPECT_GT(part.ng_local, 0U) << "空 G rank 仍有本地平面波容量";
        EXPECT_EQ(map.nk, 1U);
        EXPECT_EQ(map.ngmax, 0U);
        EXPECT_EQ(map.ng_per_k.size(), 1U);
        EXPECT_EQ(map.ng_per_k.empty() ? 0U : map.ng_per_k[0], 0U);
        EXPECT_TRUE(map.g_miller_index.empty());
        EXPECT_TRUE(map.g_index_glb.empty());
        EXPECT_TRUE(map.g_index_fft.empty());
        EXPECT_TRUE(map.g_index_grid.empty());
    } else {
        EXPECT_EQ(map.ngmax, part.ng_local) << "非空 rank 使用其全部本地行";
    }

    // 本 rank 的系数（全局同一公式）；空 rank 为零长缓冲。
    adm::Buffer<Complex> coefficients(BAND_COUNT * map.ngmax);
    for (std::size_t ib = 0; ib < BAND_COUNT; ++ib) {
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            const std::int32_t grid_x = grid_index_of(map.g_miller_index[ig * 3 + 0], GRID_X);
            const std::int32_t grid_y = grid_index_of(map.g_miller_index[ig * 3 + 1], GRID_Y);
            const std::int32_t grid_z = grid_index_of(map.g_miller_index[ig * 3 + 2], GRID_Z);
            coefficients.data()[ib * map.ngmax + ig] =
                global_coefficient(ib, grid_x, grid_y, grid_z);
        }
    }

    // 逆变换：每个本地 slab 点对独立解析 Fourier 和；脏 scratch 不得影响结果。
    adm::Buffer<Complex> slab(npt_loc);
    double largest_field_difference = 0.0;
    double largest_field_value = 0.0;
    for (std::size_t ib = 0; ib < BAND_COUNT; ++ib) {
        poison(slab_work);
        poison(stick_work);
        poison(send_buf);
        poison(recv_buf);
        std::fill_n(slab.data(), slab.size(), Complex{});
        adm::fft_g_to_grid(
            cd, part, map, GRID_X, GRID_Y, GRID_Z, stick_columns,
            std::span<const Complex>(coefficients.data() + ib * map.ngmax, map.ngmax),
            std::span<Complex>(slab.data(), slab.size()), slab_work, stick_work, send_buf, recv_buf,
            plans, scratch.taken, scratch.locals, scratch.counts);
        double largest = 0.0;
        for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
            const std::size_t grid_z = part.plane_start[part.irank] + iplane;
            for (std::size_t column_y = 0; column_y < GRID_Y; ++column_y) {
                for (std::size_t column_x = 0; column_x < GRID_X; ++column_x) {
                    const Complex expect =
                        expect_field(part, empty_rank, ib, grid_z, column_y, column_x);
                    const std::size_t position = iplane * npt_plane + column_y * GRID_X + column_x;
                    const double error = std::abs(slab.data()[position] - expect);
                    EXPECT_TRUE(std::isfinite(error)) << "band=" << ib << " plane=" << iplane;
                    largest = std::max(largest, error);
                    largest_field_value = std::max(largest_field_value, std::abs(expect));
                }
            }
        }
        EXPECT_LE(largest, analytic_tol * largest_field_value + ANALYTIC_FLOOR)
            << "单 k 逆变换 slab vs 解析 Fourier 和（band=" << ib << "）";
        largest_field_difference = std::max(largest_field_difference, largest);

        // 正变换应返回本 rank 的 active 系数；尾哨兵不得被写。
        adm::Buffer<Complex> recovered(map.ngmax + 1);
        std::fill_n(recovered.data(), recovered.size(), Complex(777.0, -777.0));
        poison(slab_work);
        poison(stick_work);
        poison(send_buf);
        poison(recv_buf);
        adm::fft_grid_to_g(cd, part, map, GRID_X, GRID_Y, GRID_Z, stick_columns,
                           std::span<const Complex>(slab.data(), slab.size()),
                           std::span<Complex>(recovered.data(), recovered.size()), slab_work,
                           stick_work, send_buf, recv_buf, plans, scratch.taken, scratch.locals,
                           scratch.counts);
        double largest_coefficient = 0.0;
        double largest_coefficient_scale = 0.0;
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            const double error =
                std::abs(recovered.data()[ig] - coefficients.data()[ib * map.ngmax + ig]);
            EXPECT_TRUE(std::isfinite(error)) << "band=" << ib << " ig=" << ig;
            largest_coefficient = std::max(largest_coefficient, error);
            largest_coefficient_scale = std::max(
                largest_coefficient_scale, std::abs(coefficients.data()[ib * map.ngmax + ig]));
        }
        EXPECT_LE(largest_coefficient, analytic_tol * largest_coefficient_scale + ANALYTIC_FLOOR)
            << "单 k 正变换回 active 系数（band=" << ib << "）";
        EXPECT_EQ(recovered.data()[map.ngmax], Complex(777.0, -777.0)) << "正变换输出尾哨兵被写";
    }
    EXPECT_GT(largest_field_value, 1e-3)
        << "非零全局系数必须给出非零本地实空间场（空 G rank 也不例外），实测最大差 "
        << largest_field_difference;

    // rho：Σ occ·|u|²/Ω，空 G rank 的本地 rho 仍非零；全局积分电荷等于 Σ occ·Σ|c|²。
    adm::Buffer<double> occupation(BAND_COUNT);
    occupation.data()[0] = 1.0;
    occupation.data()[1] = 0.7;
    adm::Buffer<double> rho(npt_loc);
    poison(rho);
    poison(slab_work);
    poison(stick_work);
    poison(send_buf);
    poison(recv_buf);
    adm::calc_rho_from_wfc(cd, part, map, GRID_X, GRID_Y, GRID_Z, stick_columns,
                           std::span<const Complex>(coefficients.data(), coefficients.size()),
                           std::span<const double>(occupation.data(), occupation.size()),
                           cell_volume(), std::span<double>(rho.data(), rho.size()), slab_work,
                           stick_work, send_buf, recv_buf, plans, scratch.taken, scratch.locals,
                           scratch.counts);
    double largest_rho = 0.0;
    double largest_density = 0.0;
    for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
        const std::size_t grid_z = part.plane_start[part.irank] + iplane;
        for (std::size_t column_y = 0; column_y < GRID_Y; ++column_y) {
            for (std::size_t column_x = 0; column_x < GRID_X; ++column_x) {
                const Complex field_one =
                    expect_field(part, empty_rank, 0, grid_z, column_y, column_x);
                const Complex field_two =
                    expect_field(part, empty_rank, 1, grid_z, column_y, column_x);
                const double expect =
                    (std::norm(field_one) + occupation.data()[1] * std::norm(field_two)) /
                    cell_volume();
                const std::size_t position = iplane * npt_plane + column_y * GRID_X + column_x;
                const double error = std::abs(rho.data()[position] - expect);
                EXPECT_TRUE(std::isfinite(error)) << "plane=" << iplane;
                largest_rho = std::max(largest_rho, error);
                largest_density = std::max(largest_density, std::abs(expect));
            }
        }
    }
    EXPECT_LE(largest_rho, analytic_tol * largest_density + ANALYTIC_FLOOR)
        << "calc_rho_from_wfc vs 解析 Σ occ|u|²/Ω";
    EXPECT_GT(largest_density, 1e-3)
        << "空 G rank 的本地 rho 必须非零（转置收到其他 rank 的非零贡献）";

    double local_charge = 0.0;
    for (std::size_t index = 0; index < rho.size(); ++index) {
        local_charge += rho.data()[index];
    }
    local_charge *= cell_volume() / static_cast<double>(npt_total());
    double global_charge = 0.0;
    adm::allreduce(cd, &local_charge, &global_charge, 1);
    const double expect_charge =
        active_coefficient_norm(part, empty_rank, 0) * occupation.data()[0] +
        active_coefficient_norm(part, empty_rank, 1) * occupation.data()[1];
    EXPECT_LE(std::abs(global_charge - expect_charge),
              charge_tol * std::abs(expect_charge) + CHARGE_FLOOR)
        << "全局积分电荷";

    // hpsi：动能 + 非零局域势 + 非零 KB 秩/耦合的直接收缩参考。
    adm::Buffer<double> kinetic(map.ngmax);
    adm::Buffer<Complex> potential_grid(npt_loc);
    fill_potential_grid(potential_grid, part);
    double largest_potential = 0.0;
    for (std::size_t index = 0; index < potential_grid.size(); ++index) {
        largest_potential = std::max(largest_potential, std::abs(potential_grid.data()[index]));
    }
    EXPECT_GT(largest_potential, 0.1) << "局域势必须非零（禁止用零势绕开势项）";

    adm::Buffer<Complex> kb_projectors(map.ngmax * KB_RANK);
    adm::Buffer<double> kb_coupling(KB_RANK * KB_RANK);
    for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
        const std::int32_t grid_x = grid_index_of(map.g_miller_index[ig * 3 + 0], GRID_X);
        const std::int32_t grid_y = grid_index_of(map.g_miller_index[ig * 3 + 1], GRID_Y);
        const std::int32_t grid_z = grid_index_of(map.g_miller_index[ig * 3 + 2], GRID_Z);
        kinetic.data()[ig] = kinetic_value(grid_x, grid_y, grid_z);
        for (std::size_t rank_index = 0; rank_index < KB_RANK; ++rank_index) {
            kb_projectors.data()[ig * KB_RANK + rank_index] =
                projector_value(rank_index, grid_x, grid_y, grid_z);
        }
    }
    for (std::size_t target = 0; target < KB_RANK; ++target) {
        for (std::size_t source = 0; source < KB_RANK; ++source) {
            kb_coupling.data()[target * KB_RANK + source] = coupling_value(target, source);
        }
    }
    EXPECT_EQ(kb_projectors.size(), map.ngmax * KB_RANK) << "空 G rank 的 projector 表须零长";

    adm::Buffer<Complex> result(BAND_COUNT * map.ngmax);
    poison(result);
    adm::Buffer<Complex> band_potential(map.ngmax + 1);
    std::fill_n(band_potential.data(), band_potential.size(), Complex(333.0, -333.0));
    adm::Buffer<Complex> kb_overlap(KB_RANK + 1);
    std::fill_n(kb_overlap.data(), kb_overlap.size(), Complex(444.0, -444.0));
    adm::Buffer<Complex> kb_projected(KB_RANK + 1);
    std::fill_n(kb_projected.data(), kb_projected.size(), Complex(444.0, -444.0));
    poison(slab_work);
    poison(stick_work);
    poison(send_buf);
    poison(recv_buf);
    const std::span<const double> coupling_span(kb_coupling.data(), kb_coupling.size());
    const std::vector<std::span<const double>> coupling_blocks{coupling_span};
    const std::vector<std::size_t> coupling_offsets{0U, KB_RANK};
    adm::hpsi(cd, part, map, GRID_X, GRID_Y, GRID_Z, stick_columns,
              std::span<const Complex>(coefficients.data(), coefficients.size()), BAND_COUNT,
              std::span<const double>(kinetic.data(), kinetic.size()),
              std::span<const Complex>(potential_grid.data(), potential_grid.size()),
              std::span<const Complex>(kb_projectors.data(), kb_projectors.size()), KB_RANK,
              coupling_blocks, coupling_offsets, cell_volume(),
              std::span<Complex>(result.data(), result.size()), slab_work, stick_work, send_buf,
              recv_buf, plans, scratch.taken, scratch.locals, scratch.counts,
              std::span<Complex>(band_potential.data(), band_potential.size()),
              std::span<Complex>(kb_overlap.data(), kb_overlap.size()),
              std::span<Complex>(kb_projected.data(), kb_projected.size()));

    double largest_hpsi = 0.0;
    double largest_hpsi_scale = 0.0;
    for (std::size_t ib = 0; ib < BAND_COUNT; ++ib) {
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            const std::int32_t grid_x = grid_index_of(map.g_miller_index[ig * 3 + 0], GRID_X);
            const std::int32_t grid_y = grid_index_of(map.g_miller_index[ig * 3 + 1], GRID_Y);
            const std::int32_t grid_z = grid_index_of(map.g_miller_index[ig * 3 + 2], GRID_Z);
            const Complex expect = expect_hpsi(part, empty_rank, ib, grid_x, grid_y, grid_z);
            const double error = std::abs(result.data()[ib * map.ngmax + ig] - expect);
            EXPECT_TRUE(std::isfinite(error)) << "band=" << ib << " ig=" << ig;
            largest_hpsi = std::max(largest_hpsi, error);
            largest_hpsi_scale = std::max(largest_hpsi_scale, std::abs(expect));
        }
    }
    EXPECT_LE(largest_hpsi, analytic_tol * largest_hpsi_scale + ANALYTIC_FLOOR)
        << "hpsi vs 直接收缩参考（动能+局域势+KB）";
    EXPECT_EQ(band_potential.data()[map.ngmax], Complex(333.0, -333.0)) << "势项 scratch 尾哨兵";
    EXPECT_EQ(kb_overlap.data()[KB_RANK], Complex(444.0, -444.0)) << "KB overlap 尾哨兵";
    EXPECT_EQ(kb_projected.data()[KB_RANK], Complex(444.0, -444.0)) << "KB scratch 尾哨兵";
}

// 全 rank 全零输入的退化例；不是“局部场为零”的唯一数学可能。
void check_zero_coefficients(const adm::CommunicationDomain& cd,
                             const adm::FftGridRankPartition& part,
                             const std::vector<std::int32_t>& stick_columns,
                             adm::Buffer<Complex>& slab_work, adm::Buffer<Complex>& stick_work,
                             adm::Buffer<Complex>& send_buf, adm::Buffer<Complex>& recv_buf,
                             const adm::Buffer<fftw_plan>& plans) {
    const adm::PlanewaveParallelMapping map = make_all_empty_mapping();
    ValidateScratch scratch(part);
    EXPECT_TRUE(adm::is_mapping_valid(map));
    EXPECT_TRUE(adm::mapping_fits_partition(map, part));
    EXPECT_TRUE(kernel_valid(part, map, GRID_X, GRID_Y, GRID_Z));

    adm::Buffer<Complex> zero_coefficients(1);
    adm::Buffer<Complex> slab(part.nplane_local * plane_size());
    std::fill_n(slab.data(), slab.size(), Complex(1.0, 1.0));
    poison(slab_work);
    poison(stick_work);
    poison(send_buf);
    poison(recv_buf);
    adm::fft_g_to_grid(cd, part, map, GRID_X, GRID_Y, GRID_Z, stick_columns,
                       std::span<const Complex>(zero_coefficients.data(), 0),
                       std::span<Complex>(slab.data(), slab.size()), slab_work, stick_work,
                       send_buf, recv_buf, plans, scratch.taken, scratch.locals, scratch.counts);
    for (std::size_t index = 0; index < slab.size(); ++index) {
        EXPECT_EQ(slab.data()[index], Complex(0.0, 0.0)) << "全 rank 全零输入下本地场应精确为零";
    }
}

} // namespace

// 主门：P≥2 时某 rank 有棒却零行、其他 rank 系数非零；两种 active 集共用同一 plans/工作区。
TEST(EmptyKMappingTest, EmptyLocalRowsKeepNonzeroGlobalField) {
    // numpy 奇偶 Nyquist 边界：偶数网格 n/2 取最负，奇数网格无 Nyquist。
    EXPECT_EQ(signed_frequency(0, 4), 0);
    EXPECT_EQ(signed_frequency(2, 4), -2);
    EXPECT_EQ(signed_frequency(3, 4), -1);
    EXPECT_EQ(signed_frequency(2, 3), -1);
    EXPECT_EQ(signed_frequency(3, 5), -2);
    EXPECT_EQ(signed_frequency(3, 6), -3);
    const adm::CommunicationDomain cd;
    if (cd.size() > static_cast<int>(GRID_Z)) {
        GTEST_SKIP() << "每 rank 至少一层 z-slab（要求 nrank ≤ nz=" << GRID_Z << "）";
    }
    const std::vector<std::int32_t> stick_columns = full_stick_columns();
    const std::vector<std::size_t> stick_len = full_stick_len();
    const adm::FftGridRankPartition part =
        adm::build_fft_partition_balanced(stick_len, GRID_Z, static_cast<std::size_t>(cd.size()),
                                          static_cast<std::size_t>(cd.rank()));
    ASSERT_TRUE(partition_valid(part));
    ASSERT_GT(part.nplane_local, 0U);
    if (cd.size() > 1) {
        ASSERT_GT(part.ns_local, 0U) << "多 rank 下每个 rank 都必须分到棒（用例前置）";
    }

    // 真实非空 part 上的多 k 全空表：结构/容量合法，但现有单 k FFT 必须拒绝。
    adm::PlanewaveParallelMapping multi_k_empty;
    multi_k_empty.nk = 2;
    multi_k_empty.ngmax = 0;
    multi_k_empty.ng_per_k = {0, 0};
    EXPECT_TRUE(adm::is_mapping_valid(multi_k_empty));
    EXPECT_TRUE(adm::mapping_fits_partition(multi_k_empty, part));
    EXPECT_FALSE(kernel_valid(part, multi_k_empty, GRID_X, GRID_Y, GRID_Z));

    const std::size_t npt_plane = plane_size();
    const std::size_t scratch = std::max(part.ns_total * part.nplane_local, part.ns_local * GRID_Z);
    adm::Buffer<Complex> slab_work(part.nplane_local * npt_plane);
    adm::Buffer<Complex> stick_work(part.ns_local * GRID_Z);
    adm::Buffer<Complex> send_buf(scratch);
    adm::Buffer<Complex> recv_buf(scratch);
    adm::Buffer<fftw_plan> plans(adm::FFT_PLAN_COUNT);
    adm::make_fft_plans(GRID_X, GRID_Y, GRID_Z, part.nplane_local, part.ns_local, slab_work,
                        stick_work, plans);
    std::vector<fftw_plan> plan_snapshot(adm::FFT_PLAN_COUNT);
    std::copy(plans.data(), plans.data() + adm::FFT_PLAN_COUNT, plan_snapshot.begin());

    // 第一张单 k：P=1 没有“其他 rank”，故用全 active 非空参考；P≥2 让 rank 0 空行。
    const std::size_t first_empty = cd.size() > 1 ? 0U : part.nrank;
    check_single_k_chain(cd, part, stick_columns, first_empty, slab_work, stick_work, send_buf,
                         recv_buf, plans);
    // 第二张单 k：不同 active 集（换一个空 G rank），仍共用同一 partition/plans。
    if (cd.size() > 1) {
        check_single_k_chain(cd, part, stick_columns, 1U, slab_work, stick_work, send_buf, recv_buf,
                             plans);
    }
    check_zero_coefficients(cd, part, stick_columns, slab_work, stick_work, send_buf, recv_buf,
                            plans);

    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        EXPECT_EQ(plans.data()[slot], plan_snapshot[slot]) << "跨 k 不得重建 plans，slot=" << slot;
    }
    adm::destroy_fft_plans(plans);
}
