#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fftw3.h>
#include <gtest/gtest.h>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_threads.h"
#include "adm/geometry/real_space_partition_scheme.h"
#include "adm/geometry/reciprocal_space_partition_scheme.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_enumeration.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "allocation_probe.h"

// wave-3/16a-7-T2：绑定层驻留资源 ownership scope（CpuCalculationContext，纯 C++ 无 pybind）。
// 本文件钉住：①setup 装配与独立 free-function 链逐项一致；②经访问器提取的独立参数喂既有
// FFT 核得到与 free-chain 同输入一致的结果（scope 不作聚合 kernel-arg）；③访问器零分配、
// scope 不在核调用上引入额外分配、RAII 无泄漏；④F7 重建判据（cell 变重建 plans、仅 k 变
// 保留 plans）与"setup 不碰 plans 槽位"反例门；⑤move-only/多 session 独立；⑥线程配置时序与
// 禁每 session cleanup_threads；⑦非法输入 assert 拒绝。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 与既有 FFT/两布局测试同一判据（非逐位，吸收求和序舍入）。
constexpr double GOLDEN_TOL = 1e-12;

template <typename Runner>
std::size_t count_allocations(Runner&& runner) {
    AllocationProbe probe;
    runner();
    return probe.count();
}

// --- 几何算例（Si 金刚石 fcc 原胞 + 非 Γ k）---------------------------------------------
struct Geometry {
    std::vector<double> lattice;
    double cutoff = 0.0;
    std::vector<double> k_cart;
};

std::vector<double> diamond_lattice(double cell) {
    const double half = 0.5 * cell;
    return {0.0, half, half, half, 0.0, half, half, half, 0.0};
}

Geometry diamond_geometry(double cell, double cutoff, std::size_t nk_shift) {
    Geometry geometry;
    geometry.lattice = diamond_lattice(cell);
    geometry.cutoff = cutoff;
    const double shift = 0.05; // 非 Γ：Bohr^-1 量级远小于倒格矢模长
    geometry.k_cart = {0.0, 0.0, 0.0};
    for (std::size_t ik = 0; ik < nk_shift; ++ik) {
        geometry.k_cart.push_back(shift);
        geometry.k_cart.push_back(0.5 * shift);
        geometry.k_cart.push_back(0.0);
    }
    return geometry;
}

// --- free-function 参考链（独立构造，不复用 scope 内部 helper）---------------------------
struct FreeChain {
    adm::CommunicationDomain cd;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    double volume = 0.0;
    adm::FftGridRankPartition wave;
    adm::FftGridRankPartition density;
    std::vector<adm::PlanewaveParallelMapping> maps;
    adm::PlanewaveParallelMapping density_map;
    std::vector<Int> wave_columns;
    std::vector<Int> density_columns;
    adm::Buffer<Complex> slab;
    adm::Buffer<Complex> stick_wave;
    adm::Buffer<Complex> stick_density;
    adm::Buffer<Complex> send;
    adm::Buffer<Complex> recv;
    adm::Buffer<double> rho_grid;
    adm::Buffer<Complex> potential;
    adm::Buffer<Complex> rho_g;
    adm::Buffer<fftw_plan> plans_wave;
    adm::Buffer<fftw_plan> plans_density;
    //: ADR-0079 D3：FFT 布局校验工作区（caller-owned；wave/density 两划分槽各一组）。
    std::vector<char> validate_taken;
    std::vector<std::size_t> validate_locals_wave;
    std::vector<std::size_t> validate_counts_wave;
    std::vector<std::size_t> validate_locals_density;
    std::vector<std::size_t> validate_counts_density;

    FreeChain() = default;
    ~FreeChain() {
        adm::destroy_fft_plans(plans_wave);
        adm::destroy_fft_plans(plans_density);
    }
    FreeChain(const FreeChain&) = delete;
    FreeChain& operator=(const FreeChain&) = delete;
};

void fill_full_columns(std::vector<Int>& columns, std::size_t ngrid_x, std::size_t ngrid_y) {
    const std::size_t nstick = ngrid_x * ngrid_y;
    columns.assign(2U * nstick, 0);
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        columns[2U * istick] = static_cast<Int>(istick / ngrid_y);
        columns[2U * istick + 1U] = static_cast<Int>(istick % ngrid_y);
    }
}

adm::PlanewaveParallelMapping reference_single_k(std::span<const Int> g_index_glb,
                                                 std::span<const Int> g_miller,
                                                 std::span<const Int> stick_columns,
                                                 const adm::FftGridRankPartition& part,
                                                 std::span<const std::size_t> ngrid) {
    const std::size_t ng_k = g_index_glb.size();
    std::vector<Int> local_glb(ng_k, 0);
    std::vector<Int> local_miller(3U * ng_k, 0);
    std::vector<Int> local_fft(ng_k, 0);
    std::vector<Int> local_grid(ng_k, 0);
    std::size_t ng_local = 0;
    EXPECT_TRUE(adm::calc_k_local_mapping(g_index_glb, g_miller, stick_columns, part, ngrid,
                                          local_glb, local_miller, local_fft, local_grid,
                                          ng_local));
    adm::PlanewaveParallelMapping map;
    map.nk = 1U;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1U, ng_local);
    map.g_index_glb.assign(local_glb.begin(),
                           local_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_miller_index.assign(local_miller.begin(),
                              local_miller.begin() + static_cast<std::ptrdiff_t>(3U * ng_local));
    map.g_index_fft.assign(local_fft.begin(),
                           local_fft.begin() + static_cast<std::ptrdiff_t>(ng_local));
    map.g_index_grid.assign(local_grid.begin(),
                            local_grid.begin() + static_cast<std::ptrdiff_t>(ng_local));
    return map;
}

// 参考链用**一次性全 k** 枚举（与 scope 的逐 k 路径不同），增强 G1 独立性。
void build_free_chain(const Geometry& geometry, int nthreads, FreeChain& chain) {
    std::array<std::size_t, 3> ngrid = {0U, 0U, 0U};
    ASSERT_TRUE(adm::calc_padded_grid_shape(geometry.lattice, geometry.cutoff, ngrid));
    chain.ngrid_x = ngrid[0];
    chain.ngrid_y = ngrid[1];
    chain.ngrid_z = ngrid[2];

    std::vector<double> reciprocal(9U, 0.0);
    ASSERT_TRUE(adm::calc_reciprocal_lattice(geometry.lattice, reciprocal));
    ASSERT_TRUE(adm::calc_cell_volume(geometry.lattice, chain.volume));

    const std::size_t nk = geometry.k_cart.size() / 3U;
    const std::size_t npt = ngrid[0] * ngrid[1] * ngrid[2];
    const std::size_t nstick = ngrid[0] * ngrid[1];

    std::vector<Int> index_all(nk * npt, -1);
    std::vector<Int> miller_all(3U * nk * npt, -1);
    std::vector<std::size_t> ng_per_k(nk, 0U);
    std::size_t ngmax = 0;
    ASSERT_TRUE(adm::calc_k_sphere_indices(reciprocal, ngrid, geometry.cutoff, geometry.k_cart,
                                           index_all, miller_all, ng_per_k, ngmax));
    std::size_t total = 0;
    for (const std::size_t count : ng_per_k) {
        total += count;
    }
    ASSERT_GT(total, 0U);
    index_all.resize(total);
    miller_all.resize(3U * total);

    std::vector<Int> columns(2U * nstick, 0);
    std::vector<std::size_t> union_lengths(nstick, 0U);
    std::size_t ns_union = 0;
    ASSERT_TRUE(
        adm::calc_stick_union_table(index_all, ng_per_k, ngrid, columns, union_lengths, ns_union));
    columns.resize(2U * ns_union);
    union_lengths.resize(ns_union);
    chain.wave_columns = columns;

    std::vector<Int> parent_stick(nstick, -1);
    ASSERT_TRUE(adm::calc_parent_stick_table(columns, ngrid, parent_stick));

    const std::size_t nrank = static_cast<std::size_t>(chain.cd.size());
    const std::size_t irank = static_cast<std::size_t>(chain.cd.rank());
    ASSERT_LE(nrank, ngrid[2]);
    chain.wave = adm::build_fft_partition_balanced(union_lengths, ngrid[2], nrank, irank);
    const std::vector<std::size_t> full_lengths(nstick, ngrid[2]);
    chain.density = adm::build_fft_partition_inherit(full_lengths, parent_stick, chain.wave,
                                                     ngrid[2], nrank, irank);
    chain.validate_locals_wave.assign(chain.wave.ns_local, 0U);
    chain.validate_counts_wave.assign(chain.wave.nrank, 0U);
    chain.validate_locals_density.assign(chain.density.ns_local, 0U);
    chain.validate_counts_density.assign(chain.density.nrank, 0U);
    chain.validate_taken.assign(chain.ngrid_x * chain.ngrid_y, 0);
    ASSERT_TRUE(adm::is_fft_partition_valid(chain.wave, chain.validate_counts_wave));
    ASSERT_TRUE(adm::is_fft_partition_valid(chain.density, chain.validate_counts_density));

    fill_full_columns(chain.density_columns, ngrid[0], ngrid[1]);

    chain.maps.reserve(nk);
    std::size_t offset = 0;
    for (std::size_t ik = 0; ik < nk; ++ik) {
        const std::size_t ng_k = ng_per_k[ik];
        chain.maps.push_back(
            reference_single_k(std::span<const Int>(index_all.data() + offset, ng_k),
                               std::span<const Int>(miller_all.data() + 3U * offset, 3U * ng_k),
                               columns, chain.wave, ngrid));
        offset += ng_k;
    }

    const std::size_t ng_density = chain.density.ng_local;
    std::vector<Int> density_glb(ng_density, 0);
    std::vector<Int> density_miller(3U * ng_density, 0);
    std::vector<Int> density_fft(ng_density, 0);
    std::vector<Int> density_grid(ng_density, 0);
    std::size_t published = 0;
    ASSERT_TRUE(adm::calc_full_grid_mapping(chain.density, ngrid, density_glb, density_miller,
                                            density_fft, density_grid, published));
    ASSERT_EQ(published, ng_density);
    chain.density_map.nk = 1U;
    chain.density_map.ngmax = published;
    chain.density_map.ng_per_k.assign(1U, published);
    chain.density_map.g_index_glb = std::move(density_glb);
    chain.density_map.g_miller_index = std::move(density_miller);
    chain.density_map.g_index_fft = std::move(density_fft);
    chain.density_map.g_index_grid = std::move(density_grid);

    const std::size_t nplane_local = chain.wave.nplane_local;
    ASSERT_EQ(chain.density.nplane_local, nplane_local);
    const std::size_t slab_count = nplane_local * ngrid[0] * ngrid[1];
    const std::size_t wave_stick = chain.wave.ns_local * ngrid[2];
    const std::size_t density_stick = chain.density.ns_local * ngrid[2];
    const std::size_t scratch = adm::fft_transpose_scratch_count(chain.density, ngrid[2]);

    chain.slab = adm::Buffer<Complex>(slab_count);
    chain.stick_wave = adm::Buffer<Complex>(wave_stick);
    chain.stick_density = adm::Buffer<Complex>(density_stick);
    chain.send = adm::Buffer<Complex>(scratch);
    chain.recv = adm::Buffer<Complex>(scratch);
    chain.rho_grid = adm::Buffer<double>(slab_count);
    chain.potential = adm::Buffer<Complex>(slab_count);
    chain.rho_g = adm::Buffer<Complex>(ng_density);
    chain.plans_wave = adm::Buffer<fftw_plan>(adm::FFT_PLAN_COUNT);
    chain.plans_density = adm::Buffer<fftw_plan>(adm::FFT_PLAN_COUNT);

    adm::init_fft_threads(nthreads);
    adm::make_fft_plans(ngrid[0], ngrid[1], ngrid[2], nplane_local, chain.wave.ns_local, chain.slab,
                        chain.stick_wave, chain.plans_wave);
    adm::make_fft_plans(ngrid[0], ngrid[1], ngrid[2], nplane_local, chain.density.ns_local,
                        chain.slab, chain.stick_density, chain.plans_density);
}

// --- 逐项比较器 -------------------------------------------------------------------------
void expect_partition_equal(const adm::FftGridRankPartition& actual,
                            const adm::FftGridRankPartition& expected, const std::string& label) {
    EXPECT_EQ(actual.ns_total, expected.ns_total) << label;
    EXPECT_EQ(actual.nrank, expected.nrank) << label;
    EXPECT_EQ(actual.irank, expected.irank) << label;
    EXPECT_EQ(actual.ns_local, expected.ns_local) << label;
    EXPECT_EQ(actual.ng_local, expected.ng_local) << label;
    EXPECT_EQ(actual.nplane_local, expected.nplane_local) << label;
    EXPECT_EQ(actual.stick_owner, expected.stick_owner) << label;
    EXPECT_EQ(actual.ns_per_rank, expected.ns_per_rank) << label;
    EXPECT_EQ(actual.ng_per_rank, expected.ng_per_rank) << label;
    EXPECT_EQ(actual.nplane_per_rank, expected.nplane_per_rank) << label;
    EXPECT_EQ(actual.plane_start, expected.plane_start) << label;
    EXPECT_EQ(actual.send_count, expected.send_count) << label;
    EXPECT_EQ(actual.send_start, expected.send_start) << label;
    EXPECT_EQ(actual.recv_count, expected.recv_count) << label;
    EXPECT_EQ(actual.recv_start, expected.recv_start) << label;
}

void expect_mapping_equal(const adm::PlanewaveParallelMapping& actual,
                          const adm::PlanewaveParallelMapping& expected, const std::string& label) {
    EXPECT_EQ(actual.nk, expected.nk) << label;
    EXPECT_EQ(actual.ngmax, expected.ngmax) << label;
    EXPECT_EQ(actual.ng_per_k, expected.ng_per_k) << label;
    EXPECT_EQ(actual.g_miller_index, expected.g_miller_index) << label;
    EXPECT_EQ(actual.g_index_glb, expected.g_index_glb) << label;
    EXPECT_EQ(actual.g_index_fft, expected.g_index_fft) << label;
    EXPECT_EQ(actual.g_index_grid, expected.g_index_grid) << label;
}

void expect_int_span_equal(std::span<const Int> actual, const std::vector<Int>& expected,
                           const std::string& label) {
    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        EXPECT_EQ(actual[index], expected[index]) << label << " index=" << index;
    }
}

void expect_plan_shape_equal(const adm::Buffer<fftw_plan>& actual,
                             const adm::Buffer<fftw_plan>& expected, const std::string& label) {
    ASSERT_EQ(actual.size(), expected.size()) << label;
    EXPECT_EQ(actual.size(), adm::FFT_PLAN_COUNT) << label;
    for (std::size_t slot = 0; slot < actual.size(); ++slot) {
        EXPECT_EQ(actual.data()[slot] != nullptr, expected.data()[slot] != nullptr)
            << label << " slot=" << slot;
    }
}

void expect_chain_matches(adm::CpuCalculationContext& scope, const FreeChain& chain) {
    EXPECT_EQ(scope.ngrid_x(), chain.ngrid_x);
    EXPECT_EQ(scope.ngrid_y(), chain.ngrid_y);
    EXPECT_EQ(scope.ngrid_z(), chain.ngrid_z);
    EXPECT_EQ(scope.volume(), chain.volume);
    EXPECT_EQ(scope.nk(), chain.maps.size());
    EXPECT_EQ(static_cast<std::size_t>(scope.comm().size()),
              static_cast<std::size_t>(chain.cd.size()));

    expect_partition_equal(scope.partition_wave(), chain.wave, "wave");
    expect_partition_equal(scope.partition_density(), chain.density, "density");
    for (std::size_t ik = 0; ik < chain.maps.size(); ++ik) {
        expect_mapping_equal(scope.map_wave(ik), chain.maps[ik], "wave k=" + std::to_string(ik));
    }
    expect_mapping_equal(scope.map_density(), chain.density_map, "density");
    expect_int_span_equal(scope.stick_columns_wave(), chain.wave_columns, "wave columns");
    expect_int_span_equal(scope.stick_columns_density(), chain.density_columns, "density columns");

    expect_plan_shape_equal(scope.plans_wave(), chain.plans_wave, "wave plans");
    expect_plan_shape_equal(scope.plans_density(), chain.plans_density, "density plans");

    EXPECT_EQ(scope.slab_work().size(), chain.slab.size());
    EXPECT_EQ(scope.stick_work_wave().size(), chain.stick_wave.size());
    EXPECT_EQ(scope.stick_work_density().size(), chain.stick_density.size());
    EXPECT_EQ(scope.send_buf().size(), chain.send.size());
    EXPECT_EQ(scope.recv_buf().size(), chain.recv.size());
    EXPECT_EQ(scope.rho_grid().size(), chain.rho_grid.size());
    EXPECT_EQ(scope.potential_grid().size(), chain.potential.size());
    EXPECT_EQ(scope.rho_g().size(), chain.rho_g.size());
    EXPECT_EQ(scope.rho_grid().size(),
              scope.partition_density().nplane_local * scope.ngrid_x() * scope.ngrid_y());
    EXPECT_EQ(scope.rho_g().size(), scope.partition_density().ng_local);
}

// --- 输入场与 FFT 消费 -------------------------------------------------------------------
std::vector<Complex> make_complex_field(std::size_t count, double seed) {
    std::vector<Complex> field(count, Complex(0.0, 0.0));
    for (std::size_t index = 0; index < count; ++index) {
        const double angle = seed + 0.37 * static_cast<double>(index);
        field[index] = Complex(std::sin(angle) * 0.5 + 0.25, std::cos(1.7 * angle) * 0.5 - 0.1);
    }
    return field;
}

void expect_field_near(std::span<const Complex> actual, std::span<const Complex> expected,
                       double tolerance, const std::string& label) {
    ASSERT_EQ(actual.size(), expected.size()) << label;
    double max_error = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        max_error = std::max(max_error, std::abs(actual[index] - expected[index]));
    }
    EXPECT_LE(max_error, tolerance) << label << " maxabs=" << max_error;
}

double max_norm(std::span<const Complex> field) {
    double norm = 0.0;
    for (const Complex value : field) {
        norm = std::max(norm, std::abs(value));
    }
    return norm;
}

// 密度 fullmesh 布局往返：scope 路径与 free-chain 路径逐位比对，且往返回到输入。
// scope 侧直接用**驻留场存储 span**（rho_g / potential_grid）作核参数，证场存储访问器可直接消费。
void expect_density_roundtrip(adm::CpuCalculationContext& scope, FreeChain& chain, double seed) {
    const std::size_t slab_count = scope.slab_work().size();
    ASSERT_EQ(slab_count, chain.slab.size());
    ASSERT_GT(slab_count, 0U);
    ASSERT_EQ(scope.rho_g().size(), chain.rho_g.size());
    ASSERT_EQ(scope.potential_grid().size(), slab_count);
    const std::vector<Complex> field = make_complex_field(slab_count, seed);

    std::span<Complex> scope_g = scope.rho_g();
    adm::fft_grid_to_g(scope.comm(), scope.partition_density(), scope.map_density(),
                       scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                       scope.stick_columns_density(), field, scope_g, scope.slab_work(),
                       scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                       scope.plans_density(), scope.validate_taken_density(),
                       scope.validate_locals_density(), scope.validate_counts_density());
    std::span<Complex> scope_back = scope.potential_grid();
    adm::fft_g_to_grid(scope.comm(), scope.partition_density(), scope.map_density(),
                       scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                       scope.stick_columns_density(), std::span<const Complex>(scope_g), scope_back,
                       scope.slab_work(), scope.stick_work_density(), scope.send_buf(),
                       scope.recv_buf(), scope.plans_density(), scope.validate_taken_density(),
                       scope.validate_locals_density(), scope.validate_counts_density());

    std::vector<Complex> chain_g(chain.rho_g.size(), Complex(0.0, 0.0));
    adm::fft_grid_to_g(chain.cd, chain.density, chain.density_map, chain.ngrid_x, chain.ngrid_y,
                       chain.ngrid_z, chain.density_columns, field, chain_g, chain.slab,
                       chain.stick_density, chain.send, chain.recv, chain.plans_density,
                       chain.validate_taken, chain.validate_locals_density,
                       chain.validate_counts_density);
    std::vector<Complex> chain_back(slab_count, Complex(0.0, 0.0));
    adm::fft_g_to_grid(chain.cd, chain.density, chain.density_map, chain.ngrid_x, chain.ngrid_y,
                       chain.ngrid_z, chain.density_columns, chain_g, chain_back, chain.slab,
                       chain.stick_density, chain.send, chain.recv, chain.plans_density,
                       chain.validate_taken, chain.validate_locals_density,
                       chain.validate_counts_density);

    expect_field_near(scope_g, chain_g, GOLDEN_TOL, "density forward vs free chain");
    expect_field_near(scope_back, chain_back, GOLDEN_TOL, "density backward vs free chain");
    expect_field_near(scope_back, field, GOLDEN_TOL, "density roundtrip identity");
    if (!scope_g.empty()) { // 零棒/零行 rank 本地无系数，空比较是集合路径的合法退化
        EXPECT_GT(max_norm(scope_g), GOLDEN_TOL) << "前向输出非零（否则逐位比较空洞）";
    }
}

// 波函数并集布局逐 k 往返：g→grid→g 还原球内系数，且 scope 与 free-chain 一致。
void expect_wave_roundtrip(adm::CpuCalculationContext& scope, FreeChain& chain, double seed) {
    const std::size_t slab_count = scope.slab_work().size();
    ASSERT_EQ(scope.nk(), chain.maps.size());
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        const adm::PlanewaveParallelMapping& map = scope.map_wave(ik);
        const std::size_t ng = map.ngmax;
        const std::vector<Complex> coeff = make_complex_field(ng, seed + static_cast<double>(ik));
        const std::string label = "wave k=" + std::to_string(ik);

        std::span<Complex> scope_grid = scope.potential_grid(); // 共享 slab 驻留场作实空间工作场
        adm::fft_g_to_grid(scope.comm(), scope.partition_wave(), map, scope.ngrid_x(),
                           scope.ngrid_y(), scope.ngrid_z(), scope.stick_columns_wave(), coeff,
                           scope_grid, scope.slab_work(), scope.stick_work_wave(), scope.send_buf(),
                           scope.recv_buf(), scope.plans_wave(), scope.validate_taken_wave(),
                           scope.validate_locals_wave(), scope.validate_counts_wave());
        std::vector<Complex> scope_back(ng, Complex(0.0, 0.0));
        adm::fft_grid_to_g(scope.comm(), scope.partition_wave(), map, scope.ngrid_x(),
                           scope.ngrid_y(), scope.ngrid_z(), scope.stick_columns_wave(), scope_grid,
                           scope_back, scope.slab_work(), scope.stick_work_wave(), scope.send_buf(),
                           scope.recv_buf(), scope.plans_wave(), scope.validate_taken_wave(),
                           scope.validate_locals_wave(), scope.validate_counts_wave());

        std::vector<Complex> chain_grid(slab_count, Complex(0.0, 0.0));
        adm::fft_g_to_grid(chain.cd, chain.wave, chain.maps[ik], chain.ngrid_x, chain.ngrid_y,
                           chain.ngrid_z, chain.wave_columns, coeff, chain_grid, chain.slab,
                           chain.stick_wave, chain.send, chain.recv, chain.plans_wave,
                           chain.validate_taken, chain.validate_locals_wave,
                           chain.validate_counts_wave);
        std::vector<Complex> chain_back(ng, Complex(0.0, 0.0));
        adm::fft_grid_to_g(chain.cd, chain.wave, chain.maps[ik], chain.ngrid_x, chain.ngrid_y,
                           chain.ngrid_z, chain.wave_columns, chain_grid, chain_back, chain.slab,
                           chain.stick_wave, chain.send, chain.recv, chain.plans_wave,
                           chain.validate_taken, chain.validate_locals_wave,
                           chain.validate_counts_wave);

        expect_field_near(scope_grid, chain_grid, GOLDEN_TOL, label + " grid");
        expect_field_near(scope_back, chain_back, GOLDEN_TOL, label + " back vs chain");
        expect_field_near(scope_back, coeff, GOLDEN_TOL, label + " roundtrip identity");
        if (ng > 0) {
            EXPECT_GT(max_norm(scope_back), GOLDEN_TOL) << label << " 非零（否则比较空洞）";
        }
    }
}

std::vector<fftw_plan> snapshot_plans(const adm::Buffer<fftw_plan>& plans) {
    std::vector<fftw_plan> handles(plans.size(), nullptr);
    for (std::size_t slot = 0; slot < plans.size(); ++slot) {
        handles[slot] = plans.data()[slot];
    }
    return handles;
}

} // namespace

using adm::CpuCalculationContext;

// G1：setup 装配 = 独立 free-function 链（划分/映射/棒表/plans 形状/场存储尺寸逐项一致）。
TEST(CpuCalculationContext, SetupMatchesFreeChain) {
    const Geometry geometry = diamond_geometry(10.2, 5.3, 1U);
    CpuCalculationContext scope;
    scope.init(1);
    scope.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);

    FreeChain chain;
    build_free_chain(geometry, 1, chain);
    expect_chain_matches(scope, chain);
    EXPECT_GT(scope.ngrid_z(), 0U);
    EXPECT_EQ(scope.nk(), 2U);
    EXPECT_EQ(scope.partition_wave().ns_total, chain.wave.ns_total);
    EXPECT_TRUE(adm::is_mapping_valid(scope.map_density()));
    EXPECT_TRUE(adm::mapping_fits_partition(scope.map_density(), scope.partition_density()));
}

// G2：经访问器提取的独立参数喂既有 FFT 核，density/wave 两布局往返与 free-chain 同输入一致。
TEST(CpuCalculationContext, AccessorFftRoundTrip) {
    const Geometry geometry = diamond_geometry(10.2, 5.3, 1U);
    CpuCalculationContext scope;
    scope.init(1);
    scope.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);

    FreeChain chain;
    build_free_chain(geometry, 1, chain);
    expect_density_roundtrip(scope, chain, 0.11);
    expect_wave_roundtrip(scope, chain, 0.29);
}

// G3：访问器零分配；scope 在核调用上不引入额外分配；clean/dtor 释放无泄漏。
TEST(CpuCalculationContext, RaiiZeroHotPathAlloc) {
    const Geometry geometry = diamond_geometry(10.2, 5.3, 1U);

    // 预热：让 libstdc++ 的一次性 lazy 初始化先发生，不污染测量窗口。
    {
        CpuCalculationContext warmup;
        warmup.init(1);
        warmup.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);
    }

    CpuCalculationContext scope;
    scope.init(1);
    scope.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);

    std::size_t accessor_allocations = 0;
    {
        AllocationProbe probe;
        std::size_t checksum = scope.ngrid_x() + scope.ngrid_y() + scope.ngrid_z() + scope.nk();
        checksum += scope.partition_wave().ns_total + scope.partition_density().ns_total;
        for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
            checksum += scope.map_wave(ik).ngmax;
        }
        checksum += scope.map_density().ngmax;
        checksum += scope.stick_columns_wave().size() + scope.stick_columns_density().size();
        checksum += scope.slab_work().size() + scope.stick_work_wave().size();
        checksum += scope.stick_work_density().size() + scope.send_buf().size();
        checksum += scope.recv_buf().size() + scope.plans_wave().size();
        checksum += scope.plans_density().size() + scope.rho_grid().size();
        checksum += scope.potential_grid().size() + scope.rho_g().size();
        checksum += static_cast<std::size_t>(scope.volume());
        (void)checksum;
        accessor_allocations = probe.count();
    }
    EXPECT_EQ(accessor_allocations, 0U) << "访问器必须零分配（只返回引用/span）";
    const std::size_t probe_self = count_allocations([] {
        std::vector<Complex> scratch(64U, Complex(0.0, 0.0));
        (void)scratch;
    });
    EXPECT_EQ(probe_self, 1U) << "分配探针自检失败：operator new 计数未生效";

    FreeChain chain;
    build_free_chain(geometry, 1, chain);
    const std::size_t slab_count = scope.slab_work().size();
    const std::vector<Complex> field = make_complex_field(slab_count, 0.47);
    std::vector<Complex> scope_g(scope.rho_g().size(), Complex(0.0, 0.0));
    std::vector<Complex> chain_g(chain.rho_g.size(), Complex(0.0, 0.0));
    const std::size_t scope_allocations = count_allocations([&] {
        adm::fft_grid_to_g(scope.comm(), scope.partition_density(), scope.map_density(),
                           scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                           scope.stick_columns_density(), field, scope_g, scope.slab_work(),
                           scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                           scope.plans_density(), scope.validate_taken_density(),
                           scope.validate_locals_density(), scope.validate_counts_density());
    });
    const std::size_t chain_allocations = count_allocations([&] {
        adm::fft_grid_to_g(chain.cd, chain.density, chain.density_map, chain.ngrid_x, chain.ngrid_y,
                           chain.ngrid_z, chain.density_columns, field, chain_g, chain.slab,
                           chain.stick_density, chain.send, chain.recv, chain.plans_density,
                           chain.validate_taken, chain.validate_locals_density,
                           chain.validate_counts_density);
    });
    // ADR-0079 起 FFT 核热路径项目侧零分配（游标/计数镜像/校验工作区全驻留）⇒ 两侧均须为 0。
    EXPECT_EQ(scope_allocations, 0U)
        << "scope 路径的 density 正向 FFT 分配了 " << scope_allocations << " 次（ADR-0079 D4）";
    EXPECT_EQ(chain_allocations, 0U)
        << "free-chain 路径的 density 正向 FFT 分配了 " << chain_allocations << " 次";
    EXPECT_EQ(scope_allocations, chain_allocations)
        << "scope 在核调用上引入额外分配：scope=" << scope_allocations
        << " chain=" << chain_allocations;
    expect_field_near(scope_g, chain_g, GOLDEN_TOL, "G3 density forward");

    std::size_t outstanding = 0;
    {
        AllocationProbe probe;
        {
            CpuCalculationContext lifetime;
            lifetime.init(1);
            lifetime.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);
        }
        outstanding = probe.outstanding();
    }
    EXPECT_EQ(outstanding, 0U) << "setup+dtor 后仍有未释放的 operator new 内存（泄漏）";
}

// G4：F7 重建判据——cell 变重建 plans；仅 k 变保留 plans（地址绑定），且 setup 不碰 plans 槽位。
TEST(CpuCalculationContext, F7Rebuild) {
    const Geometry cell_a = diamond_geometry(10.2, 5.3, 1U);

    CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cell_a.lattice, cell_a.cutoff, cell_a.k_cart);
    const std::vector<Int> wave_columns_before(scope.stick_columns_wave().begin(),
                                               scope.stick_columns_wave().end());
    const std::vector<fftw_plan> wave_handles_before = snapshot_plans(scope.plans_wave());
    const std::vector<fftw_plan> density_handles_before = snapshot_plans(scope.plans_density());
    adm::Buffer<Complex>* slab_before = &scope.slab_work();
    const Complex* slab_data_before = scope.slab_work().data();

    // 仅 k 变（nk 2→3，第三点为 Γ 的重复）：球集合/几何不变 ⇒ plans 与工作缓冲必须原地保留。
    Geometry k_only = cell_a;
    k_only.k_cart.insert(k_only.k_cart.end(), cell_a.k_cart.begin(), cell_a.k_cart.begin() + 3);
    // 反向门：把 4 个 plan 槽位写成哨兵，setup 若擅自重建 plans 会在 destroy 阶段崩（或改写槽位）。
    const auto sentinel = reinterpret_cast<fftw_plan>(static_cast<std::uintptr_t>(0x5a5a5a5aU));
    auto* wave_slots = const_cast<fftw_plan*>(scope.plans_wave().data());
    auto* density_slots = const_cast<fftw_plan*>(scope.plans_density().data());
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        wave_slots[slot] = sentinel;
        density_slots[slot] = sentinel;
    }
    scope.setup(k_only.lattice, k_only.cutoff, k_only.k_cart);
    bool sentinels_intact = true;
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        sentinels_intact =
            sentinels_intact && wave_slots[slot] == sentinel && density_slots[slot] == sentinel;
    }
    EXPECT_TRUE(sentinels_intact) << "仅 k 变不得触碰 plans 槽位（禁重建）";
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        wave_slots[slot] = wave_handles_before[slot];
        density_slots[slot] = density_handles_before[slot];
    }
    EXPECT_EQ(scope.nk(), 3U);
    EXPECT_EQ(&scope.slab_work(), slab_before) << "仅 k 变不得替换工作缓冲对象";
    EXPECT_EQ(scope.slab_work().data(), slab_data_before) << "仅 k 变不得移动工作缓冲地址";
    expect_int_span_equal(scope.stick_columns_wave(), wave_columns_before, "k-only wave columns");
    EXPECT_EQ(snapshot_plans(scope.plans_wave()), wave_handles_before);

    FreeChain chain_k;
    build_free_chain(k_only, 1, chain_k);
    expect_chain_matches(scope, chain_k);
    expect_density_roundtrip(scope, chain_k, 0.53);

    // cell 变（grid/ns/缓冲尺寸变）：必须重建 plans —— 用新几何的往返正确性作功能门。
    const Geometry cell_b = diamond_geometry(12.24, 5.3, 1U);
    ASSERT_NE(cell_b.lattice, cell_a.lattice);
    scope.setup(cell_b.lattice, cell_b.cutoff, cell_b.k_cart);
    EXPECT_NE(scope.ngrid_x(), chain_k.ngrid_x) << "cell 变必须改变网格（否则本门前提不成立）";
    EXPECT_NE(scope.ngrid_z(), chain_k.ngrid_z);
    FreeChain chain_b;
    build_free_chain(cell_b, 1, chain_b);
    expect_chain_matches(scope, chain_b);
    expect_density_roundtrip(scope, chain_b, 0.71);
    expect_wave_roundtrip(scope, chain_b, 0.83);
}

// G5：copy 编译期删除、move 转移所有权；两 scope 并存各自 own 资源互不干扰。
TEST(CpuCalculationContext, MoveOnlyMultiSession) {
    static_assert(!std::is_copy_constructible_v<CpuCalculationContext>);
    static_assert(!std::is_copy_assignable_v<CpuCalculationContext>);
    static_assert(std::is_move_constructible_v<CpuCalculationContext>);
    static_assert(std::is_move_assignable_v<CpuCalculationContext>);
    static_assert(std::is_nothrow_move_constructible_v<CpuCalculationContext>);

    const Geometry first = diamond_geometry(10.2, 5.3, 1U);
    const Geometry second = diamond_geometry(8.4, 4.1, 1U);

    FreeChain chain_first;
    build_free_chain(first, 1, chain_first);
    FreeChain chain_second;
    build_free_chain(second, 1, chain_second);

    CpuCalculationContext scope_first;
    scope_first.init(1);
    scope_first.setup(first.lattice, first.cutoff, first.k_cart);
    CpuCalculationContext scope_second;
    scope_second.init(1);
    scope_second.setup(second.lattice, second.cutoff, second.k_cart);

    EXPECT_NE(scope_first.ngrid_x(), scope_second.ngrid_x())
        << "两个 session 必须持不同几何（否则独立性不可观测）";
    EXPECT_NE(static_cast<const void*>(scope_first.slab_work().data()),
              static_cast<const void*>(scope_second.slab_work().data()))
        << "两 scope 不得共享工作缓冲";

    // 交错调用：各自结果仍与自己的 free-chain 一致（FFTW 全局 planner 进程级共享，v1 单一
    // nthreads）。
    expect_density_roundtrip(scope_first, chain_first, 0.17);
    expect_density_roundtrip(scope_second, chain_second, 0.23);

    CpuCalculationContext moved(std::move(scope_first));
    expect_density_roundtrip(moved, chain_first, 0.31);

    CpuCalculationContext target;
    target = std::move(moved);
    expect_density_roundtrip(target, chain_first, 0.37);
}

// G6：init(nthreads) 在 make_fft_plans 之前配置全局 planner；nthreads=1 与串行逐位；
// clean/dtor 不得每 session 调 cleanup_fft_threads（否则后续 session 的线程规划不可用）。
TEST(CpuCalculationContext, ThreadsConfig) {
    const Geometry geometry = diamond_geometry(10.2, 5.3, 1U);

    std::vector<Complex> serial_back;
    {
        CpuCalculationContext scope;
        scope.init(1);
        EXPECT_EQ(fftw_planner_nthreads(), 1) << "init(1) 必须施加于全局 planner";
        scope.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);

        FreeChain chain;
        build_free_chain(geometry, 1, chain);
        const std::size_t slab_count = scope.slab_work().size();
        const std::vector<Complex> coeff = make_complex_field(chain.rho_g.size(), 0.61);
        serial_back.assign(slab_count, Complex(0.0, 0.0));
        adm::fft_g_to_grid(scope.comm(), scope.partition_density(), scope.map_density(),
                           scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                           scope.stick_columns_density(), coeff, serial_back, scope.slab_work(),
                           scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                           scope.plans_density(), scope.validate_taken_density(),
                           scope.validate_locals_density(), scope.validate_counts_density());
        std::vector<Complex> chain_back(slab_count, Complex(0.0, 0.0));
        adm::fft_g_to_grid(chain.cd, chain.density, chain.density_map, chain.ngrid_x, chain.ngrid_y,
                           chain.ngrid_z, chain.density_columns, coeff, chain_back, chain.slab,
                           chain.stick_density, chain.send, chain.recv, chain.plans_density,
                           chain.validate_taken, chain.validate_locals_density,
                           chain.validate_counts_density);
        // nthreads=1 与默认串行规划逐位相同（T1）：maxabs 必须恰为 0。
        double max_error = 0.0;
        for (std::size_t index = 0; index < serial_back.size(); ++index) {
            max_error = std::max(max_error, std::abs(serial_back[index] - chain_back[index]));
        }
        EXPECT_EQ(max_error, 0.0) << "nthreads=1 与串行规划必须逐位相同";
        EXPECT_GT(max_norm(serial_back), 0.0) << "输出非零（否则逐位比较空洞）";
    }

    // 上一 scope 析构后仍可配置并使用多线程 planner ⇒ 证明 clean/dtor 未调 cleanup_fft_threads。
    {
        CpuCalculationContext scope;
        scope.init(3);
        EXPECT_EQ(fftw_planner_nthreads(), 3)
            << "clean/dtor 不得调用 cleanup_fft_threads（T1：仅进程 teardown）";
        scope.setup(geometry.lattice, geometry.cutoff, geometry.k_cart);

        FreeChain chain;
        build_free_chain(geometry, 1, chain);
        const std::vector<Complex> coeff = make_complex_field(scope.rho_g().size(), 0.67);
        std::vector<Complex> multithreaded(scope.slab_work().size(), Complex(0.0, 0.0));
        adm::fft_g_to_grid(scope.comm(), scope.partition_density(), scope.map_density(),
                           scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z(),
                           scope.stick_columns_density(), coeff, multithreaded, scope.slab_work(),
                           scope.stick_work_density(), scope.send_buf(), scope.recv_buf(),
                           scope.plans_density(), scope.validate_taken_density(),
                           scope.validate_locals_density(), scope.validate_counts_density());
        for (const Complex value : multithreaded) {
            EXPECT_TRUE(std::isfinite(value.real()) && std::isfinite(value.imag()));
        }
    }

    adm::init_fft_threads(1); // 复位全局 planner，避免影响同进程后续用例
}

// G7：非法输入 assert 拒绝（death test；MPI 多进程下 forked 子进程不稳定，故单进程钉）。
TEST(CpuCalculationContext, InvalidInputRejected) {
    const adm::CommunicationDomain domain;
    if (domain.size() != 1) {
        GTEST_SKIP() << "非法输入 death test 只在单进程钉（MPI 多进程 forked 子进程不稳定）";
    }
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> gamma = {0.0, 0.0, 0.0};
    const double cutoff = 2.0;

    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(std::span<const double>(cubic).first(8U), cutoff, gamma);
        },
        "");
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(cubic, 0.0, gamma);
        },
        "");
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(cubic, -1.0, gamma);
        },
        "");
    const std::vector<double> short_k = {0.0, 0.0, 0.0, 0.0};
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(cubic, cutoff, short_k);
        },
        "");
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(cubic, cutoff, std::vector<double>{});
        },
        "");
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.init(0);
        },
        "");

    // 空球：k 远大于倒格矢模长 ⇒ 球内无点。
    const std::vector<double> huge_k = {50.0, 0.0, 0.0};
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(cubic, cutoff, huge_k);
        },
        "");

    // 触网格边界：k 把球推到 frequency bound 之外。
    std::vector<double> reciprocal(9U, 0.0);
    ASSERT_TRUE(adm::calc_reciprocal_lattice(cubic, reciprocal));
    const std::vector<double> push_k = {5.0 * reciprocal[0], 5.0 * reciprocal[1],
                                        5.0 * reciprocal[2]};
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(cubic, cutoff, push_k);
        },
        "");

    // 非有限 lattice：几何/倒格矢计算失败。
    std::vector<double> nan_lattice = cubic;
    nan_lattice[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_DEATH(
        {
            CpuCalculationContext scope;
            scope.setup(nan_lattice, cutoff, gamma);
        },
        "");
}
