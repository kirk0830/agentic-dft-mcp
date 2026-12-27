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
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/rho.h"

// 任务卡 wave-3/16a-6a8：ρ(r) 在 a3 生产 wave 并集布局下的消费验证（测试-only）。
// 输入全部由已验收内核独立产出：a3 `calc_k_local_mapping` 建逐 k 本地 map、a4 划分/setup、
// a6 跨布局桥模式；参考 = Python density.py 串行公式（直接 Fourier 和，按 rank 切 slab）的
// 独立重实现。浮点门一律按容差判，不宣称逐位；离散索引与哨兵按精确判。

namespace {

using Int = std::int32_t;
using Complex = std::complex<double>;

constexpr double GOLDEN_TOL = 1e-12;
constexpr double ANALYTIC_TOL = 1e-12;
constexpr double CROSS_TOL = 1e-12;
constexpr double GLOBAL_TOL = 1e-10;
constexpr double NONZERO_RHO = 1e-3;
constexpr double TWO_PI = 6.283185307179586476925286766559;
constexpr Complex POISON(1234.5, -987.25);

// --- 极简 token 读取（a3 cases.txt / 既有 rho golden 都是空白分隔键值流） ---------------------
class Tokens {
public:
    explicit Tokens(const std::string& path) {
        std::ifstream stream(path);
        if (!stream) {
            return;
        }
        words_.assign(std::istream_iterator<std::string>(stream),
                      std::istream_iterator<std::string>());
        valid_ = true;
    }

    bool valid() const noexcept {
        return valid_;
    }
    bool done() const noexcept {
        return cursor_ >= words_.size();
    }
    std::string word() {
        return words_.at(cursor_++);
    }
    const std::string& head() const {
        return words_.at(cursor_);
    }
    std::size_t size() {
        return static_cast<std::size_t>(std::stoull(word()));
    }
    int integer() {
        return std::stoi(word());
    }
    double real() {
        return std::strtod(word().c_str(), nullptr);
    }
    std::vector<std::size_t> size_list(std::size_t count) {
        std::vector<std::size_t> values(count);
        for (std::size_t& value : values) {
            value = size();
        }
        return values;
    }
    std::vector<Int> int_list(std::size_t count) {
        std::vector<Int> values(count);
        for (Int& value : values) {
            value = static_cast<Int>(integer());
        }
        return values;
    }
    std::vector<double> real_list(std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = real();
        }
        return values;
    }
    std::vector<Complex> complex_list(std::size_t count) {
        std::vector<Complex> values(count);
        for (Complex& value : values) {
            const double real_part = real();
            const double imaginary_part = real();
            value = Complex(real_part, imaginary_part);
        }
        return values;
    }
    void advance(std::size_t count) {
        cursor_ += count;
    }

private:
    std::vector<std::string> words_;
    std::size_t cursor_ = 0;
    bool valid_ = false;
};

// --- a3 布局用例：网格 + 逐 k 全局球（flat = numpy C 序 z 最快）+ 并集棒表 --------------------
struct LayoutCase {
    std::string name;
    std::array<std::size_t, 3> ngrid{};
    std::vector<std::vector<Int>> sphere_index;
    std::vector<std::vector<Int>> sphere_miller;
    std::vector<Int> union_columns;
    std::vector<std::size_t> union_lengths;
};

void advance_rows(Tokens& tokens, std::size_t count, std::size_t width) {
    for (std::size_t row = 0; row < count; ++row) {
        tokens.word(); // 行标记（row / krow / frow）
        tokens.advance(width);
    }
}

bool read_layout_cases(std::vector<LayoutCase>& records) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/planewave_layout/cases.txt";
    Tokens tokens(path);
    if (!tokens.valid() || tokens.word() != "version" || tokens.size() != 1) {
        return false;
    }
    if (tokens.word() != "cases") {
        return false;
    }
    const std::size_t case_count = tokens.size();
    for (std::size_t icase = 0; icase < case_count; ++icase) {
        LayoutCase record;
        if (tokens.word() != "case") {
            return false;
        }
        record.name = tokens.word();
        if (tokens.word() != "ngrid") {
            return false;
        }
        for (std::size_t& extent : record.ngrid) {
            extent = tokens.size();
        }
        const std::size_t nstick = record.ngrid[0] * record.ngrid[1];
        if (tokens.word() != "nk") {
            return false;
        }
        const std::size_t nk = tokens.size();
        record.sphere_index.resize(nk);
        record.sphere_miller.resize(nk);
        for (std::size_t ik = 0; ik < nk; ++ik) {
            if (tokens.word() != "kblock") {
                return false;
            }
            tokens.size();
            const std::size_t ng_k = tokens.size();
            record.sphere_index[ik].resize(ng_k);
            record.sphere_miller[ik].resize(3 * ng_k);
            for (std::size_t row = 0; row < ng_k; ++row) {
                if (tokens.word() != "row") {
                    return false;
                }
                record.sphere_index[ik][row] = static_cast<Int>(tokens.integer());
                for (std::size_t direction = 0; direction < 3; ++direction) {
                    record.sphere_miller[ik][3 * row + direction] =
                        static_cast<Int>(tokens.integer());
                }
            }
        }
        if (tokens.word() != "union") {
            return false;
        }
        const std::size_t ns_union = tokens.size();
        record.union_columns.assign(2 * ns_union, 0);
        record.union_lengths.assign(ns_union, 0);
        for (std::size_t istick = 0; istick < ns_union; ++istick) {
            if (tokens.word() != "stick") {
                return false;
            }
            record.union_columns[2 * istick + 0] = static_cast<Int>(tokens.integer());
            record.union_columns[2 * istick + 1] = static_cast<Int>(tokens.integer());
            record.union_lengths[istick] = tokens.size();
        }
        if (tokens.word() != "parent") {
            return false;
        }
        tokens.advance(nstick);
        while (!tokens.done() && tokens.head() == "rank") {
            tokens.word();
            const std::size_t block_ranks = tokens.size();
            for (const char* marker : {"wave_owner", "density_owner"}) {
                if (tokens.word() != marker) {
                    return false;
                }
                tokens.advance(std::string(marker) == "wave_owner" ? ns_union : nstick);
            }
            for (std::size_t inner = 0; inner < block_ranks; ++inner) {
                if (tokens.word() != "irank") {
                    return false;
                }
                tokens.advance(3);
                for (std::size_t ik = 0; ik < nk; ++ik) {
                    if (tokens.word() != "klocal") {
                        return false;
                    }
                    tokens.size();
                    advance_rows(tokens, tokens.size(), 6);
                }
                if (tokens.word() != "fullmesh") {
                    return false;
                }
                advance_rows(tokens, tokens.size(), 6);
            }
        }
        records.push_back(std::move(record));
    }
    return true;
}

const LayoutCase* find_layout_case(const std::vector<LayoutCase>& records, const char* name) {
    for (const LayoutCase& record : records) {
        if (record.name == name) {
            return &record;
        }
    }
    return nullptr;
}

// --- 网格 + 并集棒表的最小输入 ---------------------------------------------------------------
struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
};

Layout layout_of(const LayoutCase& record) {
    Layout layout;
    layout.ngrid_x = record.ngrid[0];
    layout.ngrid_y = record.ngrid[1];
    layout.ngrid_z = record.ngrid[2];
    layout.stick_len = record.union_lengths;
    layout.stick_columns = record.union_columns;
    return layout;
}

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

std::size_t npt_total(const Layout& layout) {
    return plane_size(layout) * layout.ngrid_z;
}

Int signed_frequency(Int index, std::size_t extent) {
    const auto size = static_cast<Int>(extent);
    return index <= size / 2 ? index : index - size;
}

std::vector<Int> full_stick_columns(std::size_t nstick, std::size_t ngrid_y) {
    std::vector<Int> columns(2 * nstick, 0);
    for (std::size_t istick = 0; istick < nstick; ++istick) {
        columns[2 * istick] = static_cast<Int>(istick / ngrid_y);
        columns[2 * istick + 1] = static_cast<Int>(istick % ngrid_y);
    }
    return columns;
}

// --- 解析参考：density.py 串行公式 ψ=Σ_G c_G e^{iG·r}/√volume，ρ=Σ_b occ_b|ψ|² ------------
Complex fourier_mode(Int miller_x, Int miller_y, Int miller_z, const Layout& layout,
                     std::size_t grid_x, std::size_t grid_y, std::size_t grid_z) {
    const double phase = TWO_PI * (static_cast<double>(miller_x) * static_cast<double>(grid_x) /
                                       static_cast<double>(layout.ngrid_x) +
                                   static_cast<double>(miller_y) * static_cast<double>(grid_y) /
                                       static_cast<double>(layout.ngrid_y) +
                                   static_cast<double>(miller_z) * static_cast<double>(grid_z) /
                                       static_cast<double>(layout.ngrid_z));
    return Complex(std::cos(phase), std::sin(phase));
}

//: 全局同一系数公式（按球内行给值，各 rank 一致；参考与生产输入共用）。
Complex band_coefficient(std::size_t band, Int miller_x, Int miller_y, Int miller_z) {
    const double amplitude =
        0.7 + 0.07 * static_cast<double>(band) + 0.05 * static_cast<double>(miller_x) +
        0.03 * static_cast<double>(miller_y) + 0.02 * static_cast<double>(miller_z);
    const double angle = 0.37 * static_cast<double>(band) + 0.31 * static_cast<double>(miller_x) +
                         0.53 * static_cast<double>(miller_y) +
                         0.17 * static_cast<double>(miller_z);
    return amplitude * Complex(std::cos(angle), std::sin(angle));
}

struct Sphere {
    std::vector<Int> flat;   // [ng] 升序（a3 要求严格递增）
    std::vector<Int> miller; // [3*ng]
};

Sphere sphere_of(const LayoutCase& record, std::size_t ik) {
    Sphere sphere;
    sphere.flat = record.sphere_index.at(ik);
    sphere.miller = record.sphere_miller.at(ik);
    return sphere;
}

std::vector<Complex> sphere_values(const Sphere& sphere, std::size_t nband) {
    std::vector<Complex> values(nband * sphere.flat.size(), Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < sphere.flat.size(); ++row) {
            values[band * sphere.flat.size() + row] =
                band_coefficient(band, sphere.miller[3 * row + 0], sphere.miller[3 * row + 1],
                                 sphere.miller[3 * row + 2]);
        }
    }
    return values;
}

// --- 两布局划分 + caller-owned 工作区（a4 setup 形状） --------------------------------------
struct DualParts {
    adm::FftGridRankPartition wave;
    adm::FftGridRankPartition density;
    std::vector<Int> full_columns;
};

//: ADR-0079 D3：C++ 校验函数收 caller-owned owner 计数工作区（测试侧临时分配）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool kernel_valid(const adm::FftGridRankPartition& part, const adm::PlanewaveParallelMapping& map,
                  const Layout& layout) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                    ns_counted);
}

bool build_parts(const Layout& layout, std::size_t nrank, std::size_t irank, DualParts& parts) {
    const std::size_t nstick = layout.ngrid_x * layout.ngrid_y;
    const std::array<std::size_t, 3> ngrid{layout.ngrid_x, layout.ngrid_y, layout.ngrid_z};
    std::vector<Int> parent(nstick, -1);
    if (!adm::calc_parent_stick_table(layout.stick_columns, ngrid, parent)) {
        return false;
    }
    parts.wave = adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z, nrank, irank);
    const std::vector<std::size_t> full_lengths(nstick, layout.ngrid_z);
    parts.density = adm::build_fft_partition_inherit(full_lengths, parent, parts.wave,
                                                     layout.ngrid_z, nrank, irank);
    parts.full_columns = full_stick_columns(nstick, layout.ngrid_y);
    return partition_valid(parts.wave) && partition_valid(parts.density);
}

std::size_t scratch_count(const adm::FftGridRankPartition& part, std::size_t ngrid_z) {
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

struct Workspace {
    Workspace(const Layout& layout, const DualParts& parts)
        : slab_work(parts.wave.nplane_local * plane_size(layout)),
          stick_wave(parts.wave.ns_local * layout.ngrid_z),
          stick_density(parts.density.ns_local * layout.ngrid_z),
          send_buf(std::max(scratch_count(parts.wave, layout.ngrid_z),
                            scratch_count(parts.density, layout.ngrid_z))),
          recv_buf(send_buf.size()),
          // ADR-0079 D3：校验工作区 caller-owned、setup 定尺复用（wave/density 两划分槽各一组）。
          validate_taken(plane_size(layout), 0), validate_locals_wave(parts.wave.ns_local, 0U),
          validate_counts_wave(parts.wave.nrank, 0U),
          validate_locals_density(parts.density.ns_local, 0U),
          validate_counts_density(parts.density.nrank, 0U), plans_wave(adm::FFT_PLAN_COUNT),
          plans_density(adm::FFT_PLAN_COUNT) {
        adm::make_fft_plans(layout.ngrid_x, layout.ngrid_y, layout.ngrid_z, parts.wave.nplane_local,
                            parts.wave.ns_local, slab_work, stick_wave, plans_wave);
        adm::make_fft_plans(layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                            parts.density.nplane_local, parts.density.ns_local, slab_work,
                            stick_density, plans_density);
    }
    ~Workspace() {
        adm::destroy_fft_plans(plans_wave);
        adm::destroy_fft_plans(plans_density);
    }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&&) = delete;
    Workspace& operator=(Workspace&&) = delete;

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

// --- a3 逐 k 本地 map（nk=1）；零本地行退化为 nk=1/ngmax=0 的空 map（ADR-0035 合法）----------
bool make_single_k_mapping(const Sphere& sphere, const Layout& layout,
                           const adm::FftGridRankPartition& part,
                           adm::PlanewaveParallelMapping& map) {
    const std::size_t ng_k = sphere.flat.size();
    std::vector<Int> local_glb(ng_k);
    std::vector<Int> local_miller(3 * ng_k);
    std::vector<Int> local_fft(ng_k);
    std::vector<Int> local_grid(ng_k);
    const std::array<std::size_t, 3> ngrid{layout.ngrid_x, layout.ngrid_y, layout.ngrid_z};
    std::size_t ng_local = 0;
    if (!adm::calc_k_local_mapping(sphere.flat, sphere.miller, layout.stick_columns, part, ngrid,
                                   local_glb, local_miller, local_fft, local_grid, ng_local)) {
        return false;
    }
    map = adm::PlanewaveParallelMapping{};
    map.nk = 1;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1, ng_local);
    if (ng_local == 0) {
        return adm::is_mapping_valid(map);
    }
    const auto local_count = static_cast<std::ptrdiff_t>(ng_local);
    map.g_miller_index.assign(local_miller.begin(), local_miller.begin() + 3 * local_count);
    map.g_index_glb.assign(local_glb.begin(), local_glb.begin() + local_count);
    map.g_index_fft.assign(local_fft.begin(), local_fft.begin() + local_count);
    map.g_index_grid.assign(local_grid.begin(), local_grid.begin() + local_count);
    return adm::is_mapping_valid(map) && kernel_valid(part, map, layout);
}

bool make_density_mapping(const Layout& layout, const adm::FftGridRankPartition& part,
                          adm::PlanewaveParallelMapping& map) {
    const std::size_t count = npt_total(layout);
    std::vector<Int> local_glb(count, -1);
    std::vector<Int> local_miller(3 * count, -1);
    std::vector<Int> local_fft(count, -1);
    std::vector<Int> local_grid(count, -1);
    std::size_t ng_local = 0;
    const std::array<std::size_t, 3> ngrid{layout.ngrid_x, layout.ngrid_y, layout.ngrid_z};
    if (!adm::calc_full_grid_mapping(part, ngrid, local_glb, local_miller, local_fft, local_grid,
                                     ng_local)) {
        return false;
    }
    map = adm::PlanewaveParallelMapping{};
    map.nk = 1;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1, ng_local);
    const auto local_count = static_cast<std::ptrdiff_t>(ng_local);
    map.g_miller_index.assign(local_miller.begin(), local_miller.begin() + 3 * local_count);
    map.g_index_glb.assign(local_glb.begin(), local_glb.begin() + local_count);
    map.g_index_fft.assign(local_fft.begin(), local_fft.begin() + local_count);
    map.g_index_grid.assign(local_grid.begin(), local_grid.begin() + local_count);
    return adm::is_mapping_valid(map) && kernel_valid(part, map, layout);
}

//: 本地行 → 全局球 ordinal（生产 flat 语义 ↔ golden/参考 ordinal 语义的显式 searchsorted 置换）。
std::vector<std::size_t> row_ordinals(const adm::PlanewaveParallelMapping& map,
                                      const Sphere& sphere) {
    std::vector<std::size_t> ordinals(map.ngmax);
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        const auto found =
            std::lower_bound(sphere.flat.begin(), sphere.flat.end(), map.g_index_glb[row]);
        ordinals[row] = static_cast<std::size_t>(found - sphere.flat.begin());
    }
    return ordinals;
}

std::vector<Complex> local_wfc(const adm::PlanewaveParallelMapping& map,
                               const std::vector<std::size_t>& ordinals,
                               const std::vector<Complex>& values, std::size_t ng,
                               std::size_t nband) {
    std::vector<Complex> wfc(nband * map.ngmax, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < map.ngmax; ++row) {
            wfc[band * map.ngmax + row] = values[band * ng + ordinals[row]];
        }
    }
    return wfc;
}

std::vector<Complex> band_values(const std::vector<Complex>& values, std::size_t ng,
                                 std::size_t band) {
    return std::vector<Complex>(values.begin() + static_cast<std::ptrdiff_t>(band * ng),
                                values.begin() + static_cast<std::ptrdiff_t>((band + 1) * ng));
}

//: density.py 串行参考（直接 Fourier 和 → 本 rank 的 z-slab，x 最快 [iz][iy][ix]）。
std::vector<double> reference_slab(const Layout& layout, const Sphere& sphere,
                                   const std::vector<Complex>& values, std::span<const double> occ,
                                   double volume, const adm::FftGridRankPartition& part) {
    const std::size_t ng = sphere.flat.size();
    const std::size_t npt_plane = plane_size(layout);
    const std::size_t plane_base = part.plane_start[part.irank];
    const double inverse_volume = 1.0 / volume;
    std::vector<double> slab(part.nplane_local * npt_plane, 0.0);
    for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
        const std::size_t grid_z = plane_base + iplane;
        for (std::size_t grid_y = 0; grid_y < layout.ngrid_y; ++grid_y) {
            for (std::size_t grid_x = 0; grid_x < layout.ngrid_x; ++grid_x) {
                double rho = 0.0;
                for (std::size_t band = 0; band < occ.size(); ++band) {
                    Complex psi{};
                    for (std::size_t row = 0; row < ng; ++row) {
                        psi += values[band * ng + row] *
                               fourier_mode(sphere.miller[3 * row + 0], sphere.miller[3 * row + 1],
                                            sphere.miller[3 * row + 2], layout, grid_x, grid_y,
                                            grid_z);
                    }
                    rho += occ[band] * std::norm(psi) * inverse_volume;
                }
                slab[iplane * npt_plane + grid_y * layout.ngrid_x + grid_x] = rho;
            }
        }
    }
    return slab;
}

// --- 调用包装（scratch 全部来自 setup） -----------------------------------------------------
void call_rho(const adm::CommunicationDomain& cd, const Layout& layout, const DualParts& parts,
              const adm::PlanewaveParallelMapping& map, std::span<const Complex> wfc,
              std::span<const double> occ, double volume, std::span<double> rho, Workspace& work) {
    adm::calc_rho_from_wfc(
        cd, parts.wave, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z, layout.stick_columns,
        wfc, occ, volume, rho, work.slab_work, work.stick_wave, work.send_buf, work.recv_buf,
        work.plans_wave, work.validate_taken, work.validate_locals_wave, work.validate_counts_wave);
}

void forward_density(const adm::CommunicationDomain& cd, const Layout& layout,
                     const DualParts& parts, const adm::PlanewaveParallelMapping& map,
                     std::span<const Complex> field_grid, std::span<Complex> field_g,
                     Workspace& work) {
    adm::fft_grid_to_g(cd, parts.density, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                       parts.full_columns, field_grid, field_g, work.slab_work, work.stick_density,
                       work.send_buf, work.recv_buf, work.plans_density, work.validate_taken,
                       work.validate_locals_density, work.validate_counts_density);
}

// --- 判据 / 归约 --------------------------------------------------------------------------
void poison(adm::Buffer<Complex>& buffer) {
    std::fill_n(buffer.data(), buffer.size(), POISON);
}

// 相对判据：max|差| / max(1, max|期望|)；largest 回传绝对最大差（不粉饰成逐位）。
double relative_difference(std::span<const double> actual, std::span<const double> expect,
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

double largest_rho(std::span<const double> rho, bool& finite) {
    double largest = 0.0;
    finite = true;
    for (const double value : rho) {
        finite = finite && std::isfinite(value);
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

double integrated_charge(const adm::CommunicationDomain& cd, std::span<const double> rho,
                         double volume, std::size_t npt) {
    double local = 0.0;
    for (const double value : rho) {
        local += value;
    }
    double total = 0.0;
    adm::allreduce(cd, &local, &total, 1);
    return total * volume / static_cast<double>(npt);
}

//: 逐带全局归一（Σ_G|c|²=1，Parseval 保证 Σρ·dV=Σocc），返回每带缩放因子（各 rank 一致）。
std::vector<double> band_scales(const adm::CommunicationDomain& cd, std::span<const Complex> wfc,
                                std::size_t ng, std::size_t nband) {
    std::vector<double> scales(nband, 1.0);
    for (std::size_t band = 0; band < nband; ++band) {
        double local = 0.0;
        for (std::size_t row = 0; row < ng; ++row) {
            local += std::norm(wfc[band * ng + row]);
        }
        double total = 0.0;
        adm::allreduce(cd, &local, &total, 1);
        scales[band] = total > 0.0 ? 1.0 / std::sqrt(total) : 0.0;
    }
    return scales;
}

void scale_bands(std::span<Complex> wfc, std::size_t ng, std::size_t nband,
                 std::span<const double> scales) {
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < ng; ++row) {
            wfc[band * ng + row] *= scales[band];
        }
    }
}

std::vector<Complex> scaled_values(const std::vector<Complex>& values, std::size_t ng,
                                   std::size_t nband, std::span<const double> scales) {
    std::vector<Complex> scaled(values.size(), Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t row = 0; row < ng; ++row) {
            scaled[band * ng + row] = values[band * ng + row] * scales[band];
        }
    }
    return scaled;
}

//: 本地 ρ slab → 全局实空间网格表（全局位置 = iz·nx·ny + iy·nx + ix），allreduce 后各 rank 同表。
std::vector<double> gather_global_rho(const adm::CommunicationDomain& cd, const Layout& layout,
                                      const adm::FftGridRankPartition& part,
                                      std::span<const double> slab) {
    const std::size_t npt_plane = plane_size(layout);
    std::vector<double> local(npt_total(layout), 0.0);
    for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
        const std::size_t grid_z = part.plane_start[part.irank] + iplane;
        for (std::size_t index = 0; index < npt_plane; ++index) {
            local[grid_z * npt_plane + index] = slab[iplane * npt_plane + index];
        }
    }
    std::vector<double> global(local.size(), 0.0);
    adm::allreduce(cd, local.data(), global.data(), local.size());
    return global;
}

// --- 既有 rho golden（只读复用，P=1 文件）用于锚定参考公式 == Python density.py ---------------
struct RhoGoldenRank {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::vector<Int> g_index_fft;
    std::vector<Complex> wfc;
    std::vector<double> rho;
};

struct RhoGolden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::size_t nband = 0;
    double volume = 0.0;
    std::vector<double> occupation;
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
    std::vector<Int> owner;
    std::vector<std::size_t> nplane;
    std::vector<RhoGoldenRank> ranks;
};

bool load_rho_golden(const std::string& path, RhoGolden& golden) {
    Tokens tokens(path);
    if (!tokens.valid()) {
        return false;
    }
    RhoGoldenRank* current = nullptr;
    try {
        while (!tokens.done()) {
            const std::string key = tokens.word();
            if (key == "version" || key == "case" || key == "reference") {
                tokens.word();
            } else if (key == "ngrid") {
                golden.ngrid_x = tokens.size();
                golden.ngrid_y = tokens.size();
                golden.ngrid_z = tokens.size();
            } else if (key == "nrank") {
                golden.nrank = tokens.size();
            } else if (key == "ns_total") {
                golden.ns_total = tokens.size();
            } else if (key == "nband") {
                golden.nband = tokens.size();
            } else if (key == "volume") {
                golden.volume = tokens.real();
            } else if (key == "occupation") {
                golden.occupation = tokens.real_list(golden.nband);
            } else if (key == "stick_len") {
                golden.stick_len = tokens.size_list(golden.ns_total);
            } else if (key == "stick_columns") {
                golden.stick_columns = tokens.int_list(golden.ns_total * 2);
            } else if (key == "owner") {
                golden.owner = tokens.int_list(golden.ns_total);
            } else if (key == "nplane") {
                golden.nplane = tokens.size_list(golden.nrank);
            } else if (key == "rank") {
                const std::size_t index = tokens.size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "npt_loc" || key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = tokens.size();
                if (key == "npt_loc") {
                    current->npt_loc = count;
                } else {
                    current->ng = count;
                }
            } else if (key == "g_index_fft") {
                current->g_index_fft = tokens.int_list(tokens.size());
            } else if (key == "wfc") {
                current->wfc = tokens.complex_list(tokens.size());
            } else if (key == "rho") {
                current->rho = tokens.real_list(tokens.size());
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.nrank > 0 && golden.ranks.size() == golden.nrank;
}

//: 用旧 P=1 基准（Python density.py 产出）钉住本测试的参考公式，再把公式用于 a3 并集布局。
void check_reference_anchor() {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/rho/grid4x3x5_p1.txt";
    RhoGolden golden;
    ASSERT_TRUE(load_rho_golden(path, golden)) << "缺少既有 rho 基准：" << path;
    ASSERT_EQ(golden.nrank, 1U);
    Layout layout;
    layout.ngrid_x = golden.ngrid_x;
    layout.ngrid_y = golden.ngrid_y;
    layout.ngrid_z = golden.ngrid_z;
    layout.stick_len = golden.stick_len;
    layout.stick_columns = golden.stick_columns;
    const adm::FftGridRankPartition part =
        adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z, 1, 0);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_EQ(part.stick_owner, golden.owner);
    ASSERT_EQ(part.nplane_per_rank, golden.nplane);
    const RhoGoldenRank& entry = golden.ranks[0];
    ASSERT_EQ(entry.ng, part.ng_local);

    // golden 的 g_index_fft = local_row*nz + iz；local_row 索引 golden 的球内棒表（P1 全覆盖）。
    const std::size_t ng = entry.ng;
    std::vector<Int> flats(ng, 0);
    std::vector<Int> millers(3 * ng, 0);
    for (std::size_t row = 0; row < ng; ++row) {
        const auto fft_index = static_cast<std::size_t>(entry.g_index_fft[row]);
        const std::size_t local_row = fft_index / layout.ngrid_z;
        const std::size_t iplane = fft_index % layout.ngrid_z;
        const auto column_x = static_cast<std::size_t>(golden.stick_columns[2 * local_row]);
        const auto column_y = static_cast<std::size_t>(golden.stick_columns[2 * local_row + 1]);
        flats[row] =
            static_cast<Int>((column_x * layout.ngrid_y + column_y) * layout.ngrid_z + iplane);
        millers[3 * row + 0] = signed_frequency(static_cast<Int>(column_x), layout.ngrid_x);
        millers[3 * row + 1] = signed_frequency(static_cast<Int>(column_y), layout.ngrid_y);
        millers[3 * row + 2] = signed_frequency(static_cast<Int>(iplane), layout.ngrid_z);
    }
    std::vector<std::size_t> order(ng);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(),
              [&flats](std::size_t lhs, std::size_t rhs) { return flats[lhs] < flats[rhs]; });
    Sphere sphere;
    sphere.flat.resize(ng);
    sphere.miller.assign(3 * ng, 0);
    std::vector<Complex> values(golden.nband * ng, Complex{});
    for (std::size_t position = 0; position < ng; ++position) {
        const std::size_t row = order[position];
        sphere.flat[position] = flats[row];
        for (std::size_t direction = 0; direction < 3; ++direction) {
            sphere.miller[3 * position + direction] = millers[3 * row + direction];
        }
        for (std::size_t band = 0; band < golden.nband; ++band) {
            values[band * ng + position] = entry.wfc[band * ng + row];
        }
    }
    const std::vector<double> reference =
        reference_slab(layout, sphere, values,
                       std::span<const double>(golden.occupation.data(), golden.occupation.size()),
                       golden.volume, part);
    double largest = 0.0;
    const double difference =
        relative_difference(std::span<const double>(reference.data(), reference.size()),
                            std::span<const double>(entry.rho.data(), entry.rho.size()), largest);
    EXPECT_LE(difference, GOLDEN_TOL)
        << "参考公式与 Python density.py 基准（grid4x3x5_p1）不一致，最大绝对差 " << largest;
}

// ================================ 测试门 ====================================================

// 门 1：a3 nk=1 波函数并集布局 ρ(r) 对 density.py 串行参考（按 rank 切 slab）+ 解析 oracle。
TEST(RhoDualLayoutTest, RhoMatchesReferenceInUnionLayout) {
    const adm::CommunicationDomain cd;
    check_reference_anchor();
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));

    for (const auto& wanted : {std::pair<const char*, std::size_t>{"gamma_cubic", 0U},
                               std::pair<const char*, std::size_t>{"sparse_shift", 0U}}) {
        const LayoutCase* record = find_layout_case(records, wanted.first);
        ASSERT_NE(record, nullptr) << wanted.first;
        const Layout layout = layout_of(*record);
        const std::size_t nrank = static_cast<std::size_t>(cd.size());
        DualParts parts;
        ASSERT_TRUE(build_parts(layout, nrank, static_cast<std::size_t>(cd.rank()), parts));
        const Sphere sphere = sphere_of(*record, wanted.second);
        adm::PlanewaveParallelMapping map;
        ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, map)) << wanted.first;

        const std::size_t nband = 3;
        const std::vector<Complex> values = sphere_values(sphere, nband);
        const std::vector<std::size_t> ordinals = row_ordinals(map, sphere);
        const std::vector<Complex> wfc =
            local_wfc(map, ordinals, values, sphere.flat.size(), nband);
        const std::vector<double> occ{2.0, 1.3, 0.0};
        const double volume = 23.5;
        Workspace work(layout, parts);
        const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);
        std::vector<double> rho(npt_loc, 0.0);
        call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
                 std::span<const double>(occ.data(), occ.size()), volume,
                 std::span<double>(rho.data(), rho.size()), work);

        const std::vector<double> expect =
            reference_slab(layout, sphere, values, std::span<const double>(occ.data(), occ.size()),
                           volume, parts.wave);
        double largest = 0.0;
        const double difference =
            relative_difference(std::span<const double>(rho.data(), rho.size()),
                                std::span<const double>(expect.data(), expect.size()), largest);
        EXPECT_LE(difference, GOLDEN_TOL) << wanted.first << "（P=" << nrank
                                          << "）ρ 对 density.py 串行参考最大绝对差 " << largest;
        bool finite = true;
        const double rho_largest =
            largest_rho(std::span<const double>(rho.data(), rho.size()), finite);
        EXPECT_TRUE(finite) << wanted.first;
        EXPECT_GT(rho_largest, NONZERO_RHO)
            << wanted.first << " 本地 ρ 必须非零（实测 " << rho_largest << "）";

        // 全局（跨 rank）和与串行参考全局和一致：P1↔P2/P4 同一物理场。
        double local_total = 0.0;
        for (const double value : rho) {
            local_total += value;
        }
        double local_expect = 0.0;
        for (const double value : expect) {
            local_expect += value;
        }
        double total = 0.0;
        double expect_total = 0.0;
        adm::allreduce(cd, &local_total, &total, 1);
        adm::allreduce(cd, &local_expect, &expect_total, 1);
        EXPECT_LE(std::abs(total - expect_total), GLOBAL_TOL) << wanted.first << " 全局 ρ 和不一致";

        // occ 缩放：occ×2 ⇒ ρ×2。
        const std::vector<double> occ_double{4.0, 2.6, 0.0};
        std::vector<double> rho_double(npt_loc, 0.0);
        call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
                 std::span<const double>(occ_double.data(), occ_double.size()), volume,
                 std::span<double>(rho_double.data(), rho_double.size()), work);
        std::vector<double> scaled(rho.size(), 0.0);
        for (std::size_t index = 0; index < rho.size(); ++index) {
            scaled[index] = 2.0 * rho[index];
        }
        double largest_scale = 0.0;
        EXPECT_LE(relative_difference(std::span<const double>(rho_double.data(), rho_double.size()),
                                      std::span<const double>(scaled.data(), scaled.size()),
                                      largest_scale),
                  ANALYTIC_TOL)
            << wanted.first << " occ 缩放门失败";

        // 多带求和：ρ(nb=3) == ρ(band0)+ρ(band1)，occ=0 带贡献精确 0。
        std::vector<double> accumulated(npt_loc, 0.0);
        for (std::size_t band = 0; band < nband; ++band) {
            const std::vector<Complex> single_values =
                band_values(values, sphere.flat.size(), band);
            const std::vector<Complex> single_wfc =
                local_wfc(map, ordinals, single_values, sphere.flat.size(), 1);
            std::vector<double> single_rho(npt_loc, 0.0);
            const std::vector<double> single_occ{occ[band]};
            call_rho(cd, layout, parts, map,
                     std::span<const Complex>(single_wfc.data(), single_wfc.size()),
                     std::span<const double>(single_occ.data(), single_occ.size()), volume,
                     std::span<double>(single_rho.data(), single_rho.size()), work);
            if (occ[band] == 0.0) {
                for (const double value : single_rho) {
                    EXPECT_EQ(value, 0.0) << wanted.first << " occ=0 带不得贡献";
                }
                continue;
            }
            for (std::size_t index = 0; index < npt_loc; ++index) {
                accumulated[index] += single_rho[index];
            }
        }
        double largest_bands = 0.0;
        EXPECT_LE(
            relative_difference(std::span<const double>(rho.data(), rho.size()),
                                std::span<const double>(accumulated.data(), accumulated.size()),
                                largest_bands),
            ANALYTIC_TOL)
            << wanted.first << " 多带求和不闭合";
    }
}

// 门 2：电荷守恒跨分布并集（全局 allreduce Σρ·dV == Σocc）+ 解析单平面波常密度。
TEST(RhoDualLayoutTest, ChargeConservationAcrossDistributedUnion) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    for (const auto& wanted : {std::pair<const char*, std::size_t>{"gamma_cubic", 0U},
                               std::pair<const char*, std::size_t>{"sparse_shift", 0U},
                               std::pair<const char*, std::size_t>{"tiny_gamma", 0U},
                               std::pair<const char*, std::size_t>{"mp_2x2x2", 0U}}) {
        const LayoutCase* record = find_layout_case(records, wanted.first);
        ASSERT_NE(record, nullptr) << wanted.first;
        const Layout layout = layout_of(*record);
        DualParts parts;
        ASSERT_TRUE(build_parts(layout, nrank, static_cast<std::size_t>(cd.rank()), parts));
        const Sphere sphere = sphere_of(*record, wanted.second);
        adm::PlanewaveParallelMapping map;
        ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, map)) << wanted.first;
        const std::size_t nband = 3;
        const std::vector<Complex> values = sphere_values(sphere, nband);
        const std::vector<std::size_t> ordinals = row_ordinals(map, sphere);
        std::vector<Complex> wfc = local_wfc(map, ordinals, values, sphere.flat.size(), nband);
        const std::vector<double> scales =
            band_scales(cd, std::span<const Complex>(wfc.data(), wfc.size()), map.ngmax, nband);
        scale_bands(std::span<Complex>(wfc.data(), wfc.size()), map.ngmax, nband,
                    std::span<const double>(scales.data(), scales.size()));
        const std::vector<double> occ{2.0, 1.3, 0.0};
        const double volume = 19.0;
        Workspace work(layout, parts);
        const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);
        std::vector<double> rho(npt_loc, 0.0);
        call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
                 std::span<const double>(occ.data(), occ.size()), volume,
                 std::span<double>(rho.data(), rho.size()), work);
        const double integrated = integrated_charge(
            cd, std::span<const double>(rho.data(), rho.size()), volume, npt_total(layout));
        EXPECT_LE(std::abs(integrated - 3.3), ANALYTIC_TOL)
            << wanted.first << "（P=" << nrank << "）Σρ·dV = " << integrated << "，Σocc = 3.3";
    }

    // 解析单平面波（并集布局）：|ψ|² = 1/volume ⇒ ρ = occ/volume 常数。
    const LayoutCase* record = find_layout_case(records, "gamma_cubic");
    ASSERT_NE(record, nullptr);
    const Layout layout = layout_of(*record);
    DualParts parts;
    ASSERT_TRUE(build_parts(layout, nrank, static_cast<std::size_t>(cd.rank()), parts));
    const Sphere sphere = sphere_of(*record, 0U);
    adm::PlanewaveParallelMapping map;
    ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, map));
    const double volume = 8.0;
    const std::vector<double> occ{1.0};
    std::vector<Complex> wfc(map.ngmax, Complex{});
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        if (map.g_miller_index[3 * row + 0] == 0 && map.g_miller_index[3 * row + 1] == 0 &&
            map.g_miller_index[3 * row + 2] == 0) {
            wfc[row] = Complex(1.0, 0.0);
        }
    }
    Workspace work(layout, parts);
    const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);
    std::vector<double> rho(npt_loc, 0.0);
    call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(rho.data(), rho.size()), work);
    for (const double value : rho) {
        EXPECT_LE(std::abs(value - 1.0 / volume), ANALYTIC_TOL) << "单平面波 ρ 必须为 occ/volume";
    }
}

// 门 3：零行 rank（ns_local>0 但该 k ngmax==0）与零棒 rank（ns_local==0）本地 ρ 非零且进集合。
TEST(RhoDualLayoutTest, ZeroRowAndZeroStickRanksKeepNonzeroRho) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));
    const std::size_t nrank = static_cast<std::size_t>(cd.size());

    const auto check_case = [&](const char* name, std::size_t ik, double volume,
                                std::size_t& zero_stick_total, std::size_t& zero_row_total) {
        zero_stick_total = 0;
        zero_row_total = 0;
        const LayoutCase* record = find_layout_case(records, name);
        ASSERT_NE(record, nullptr) << name;
        const Layout layout = layout_of(*record);
        DualParts parts;
        ASSERT_TRUE(build_parts(layout, nrank, static_cast<std::size_t>(cd.rank()), parts));
        const Sphere sphere = sphere_of(*record, ik);
        adm::PlanewaveParallelMapping map;
        ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, map)) << name;
        const std::size_t nband = 2;
        const std::vector<double> occ{1.0, 0.5};
        std::vector<Complex> wfc(nband * map.ngmax, Complex{});
        std::size_t local_gamma = map.ngmax;
        for (std::size_t row = 0; row < map.ngmax; ++row) {
            if (map.g_miller_index[3 * row + 0] == 0 && map.g_miller_index[3 * row + 1] == 0 &&
                map.g_miller_index[3 * row + 2] == 0) {
                local_gamma = row;
            }
        }
        if (local_gamma < map.ngmax) {
            wfc[0 * map.ngmax + local_gamma] = Complex(1.0, 0.0);
            wfc[1 * map.ngmax + local_gamma] = Complex(1.0, 0.0);
        }
        Workspace work(layout, parts);
        const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);
        std::vector<double> rho(npt_loc, 0.0);
        call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
                 std::span<const double>(occ.data(), occ.size()), volume,
                 std::span<double>(rho.data(), rho.size()), work);
        bool finite = true;
        const double rho_largest =
            largest_rho(std::span<const double>(rho.data(), rho.size()), finite);
        EXPECT_TRUE(finite) << name;
        EXPECT_GT(rho_largest, NONZERO_RHO)
            << name << " 零行/零棒 rank 的本地 ρ 必须非零（实测 " << rho_largest
            << "，ns_local=" << parts.wave.ns_local << "，ngmax=" << map.ngmax << "）";
        const double integrated = integrated_charge(
            cd, std::span<const double>(rho.data(), rho.size()), volume, npt_total(layout));
        EXPECT_LE(std::abs(integrated - 1.5), ANALYTIC_TOL)
            << name << " 电荷守恒被零行/零棒 rank 破坏";
        const std::size_t local_zero_stick = parts.wave.ns_local == 0 ? 1U : 0U;
        const std::size_t local_zero_row = (parts.wave.ns_local > 0 && map.ngmax == 0) ? 1U : 0U;
        std::size_t global_zero_stick = 0;
        std::size_t global_zero_row = 0;
        adm::allreduce(cd, &local_zero_stick, &global_zero_stick, 1);
        adm::allreduce(cd, &local_zero_row, &global_zero_row, 1);
        zero_stick_total = global_zero_stick;
        zero_row_total = global_zero_row;
    };

    // 零棒 rank：tiny_gamma 单根并集棒，P>1 必然出现不持棒的 rank。
    std::size_t gamma_zero_stick = 0;
    std::size_t gamma_zero_row = 0;
    check_case("tiny_gamma", 0U, 8.0, gamma_zero_stick, gamma_zero_row);
    if (nrank > 1) {
        EXPECT_GT(gamma_zero_stick, 0U) << "tiny_gamma 在 P>1 必须有零棒 rank";
    } else if (gamma_zero_stick == 0) {
        RecordProperty("zero_stick_note", "单进程下没有零棒 rank，仅验证持棒路径");
    }
    // 零行 rank（ns_local>0 但该 k 无本地行）：sparse_shift ik=1 只有一根棒上的 G=0 行。
    std::size_t sparse_zero_stick = 0;
    std::size_t sparse_zero_row = 0;
    check_case("sparse_shift", 1U, 16.0, sparse_zero_stick, sparse_zero_row);
    if (nrank > 1) {
        EXPECT_GT(sparse_zero_row, 0U) << "sparse_shift ik=1 在 P>1 必须有零行 rank";
    } else if (sparse_zero_row == 0) {
        RecordProperty("zero_row_note", "单进程下没有零行 rank，仅验证满 map 路径");
    }
}

// 门 4：ρ(G) 密度桥（wave 布局产 ρ(r) → gather 全局网格 → density fullmesh 切 slab → 正变换）。
TEST(RhoDualLayoutTest, RhoForwardTransformsInDensityLayout) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));
    const LayoutCase* record = find_layout_case(records, "gamma_cubic");
    ASSERT_NE(record, nullptr);
    const Layout layout = layout_of(*record);
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    DualParts parts;
    ASSERT_TRUE(build_parts(layout, nrank, static_cast<std::size_t>(cd.rank()), parts));
    const Sphere sphere = sphere_of(*record, 0U);
    adm::PlanewaveParallelMapping wave_map;
    ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, wave_map));

    const std::size_t nband = 2;
    const std::vector<Complex> raw_values = sphere_values(sphere, nband);
    const std::vector<std::size_t> ordinals = row_ordinals(wave_map, sphere);
    std::vector<Complex> wfc = local_wfc(wave_map, ordinals, raw_values, sphere.flat.size(), nband);
    const std::vector<double> scales =
        band_scales(cd, std::span<const Complex>(wfc.data(), wfc.size()), wave_map.ngmax, nband);
    scale_bands(std::span<Complex>(wfc.data(), wfc.size()), wave_map.ngmax, nband,
                std::span<const double>(scales.data(), scales.size()));
    const std::vector<Complex> values =
        scaled_values(raw_values, sphere.flat.size(), nband,
                      std::span<const double>(scales.data(), scales.size()));
    const std::vector<double> occ{2.0, 1.0};
    const double volume = 21.0;
    Workspace work(layout, parts);
    const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);
    std::vector<double> rho(npt_loc, 0.0);
    call_rho(cd, layout, parts, wave_map, std::span<const Complex>(wfc.data(), wfc.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(rho.data(), rho.size()), work);

    const std::vector<double> global =
        gather_global_rho(cd, layout, parts.wave, std::span<const double>(rho.data(), rho.size()));
    ASSERT_EQ(global.size(), npt_total(layout));

    // 按 density 布局切本地 slab，并跨布局核对同一网格位置的 ρ(r)（对独立参考，容差判）。
    const std::size_t npt_plane = plane_size(layout);
    std::vector<Complex> density_slab(parts.density.nplane_local * npt_plane, Complex{});
    for (std::size_t iplane = 0; iplane < parts.density.nplane_local; ++iplane) {
        const std::size_t grid_z = parts.density.plane_start[parts.density.irank] + iplane;
        for (std::size_t index = 0; index < npt_plane; ++index) {
            density_slab[iplane * npt_plane + index] =
                Complex(global[grid_z * npt_plane + index], 0.0);
        }
    }
    const std::vector<double> density_expect =
        reference_slab(layout, sphere, values, std::span<const double>(occ.data(), occ.size()),
                       volume, parts.density);
    double largest_cross = 0.0;
    double scale = 1.0;
    for (std::size_t index = 0; index < density_expect.size(); ++index) {
        largest_cross =
            std::max(largest_cross, std::abs(density_slab[index].real() - density_expect[index]));
        scale = std::max(scale, std::abs(density_expect[index]));
    }
    EXPECT_LE(largest_cross / scale, CROSS_TOL)
        << "跨布局（density slab）ρ(r) 与同一网格位置的参考不一致，最大绝对差 " << largest_cross;

    adm::PlanewaveParallelMapping density_map;
    ASSERT_TRUE(make_density_mapping(layout, parts.density, density_map));
    ASSERT_EQ(density_map.ngmax, parts.density.ng_local);
    std::vector<Complex> rho_g(density_map.ngmax, Complex{});
    forward_density(cd, layout, parts, density_map,
                    std::span<const Complex>(density_slab.data(), density_slab.size()),
                    std::span<Complex>(rho_g.data(), rho_g.size()), work);

    // ρ(G=0)·volume == Σocc（电荷守恒交叉）。
    Complex local_zero{};
    for (std::size_t row = 0; row < density_map.ngmax; ++row) {
        if (density_map.g_index_grid[row] == 0) {
            local_zero = rho_g[row];
        }
    }
    Complex zero_g{};
    adm::allreduce(cd, &local_zero, &zero_g, 1);
    const std::size_t npt = npt_total(layout);
    double rho_local_sum = 0.0;
    for (const double value : global) {
        rho_local_sum += value;
    }
    EXPECT_LE(std::abs(zero_g - Complex(rho_local_sum / static_cast<double>(npt), 0.0)), GLOBAL_TOL)
        << "ρ(G=0) 必须等于 Σ_r ρ(r)/npt";
    EXPECT_LE(std::abs(zero_g * volume - Complex(3.0, 0.0)), ANALYTIC_TOL)
        << "ρ(G=0)·volume 必须等于 Σocc = 3.0（实测 " << zero_g * volume << "）";

    // ρ(G) 对独立解析 fftn(ρ(r))/npt 逐行对拍（小网格解析 oracle）。
    double largest_forward = 0.0;
    double reference_scale = 1.0;
    for (std::size_t row = 0; row < density_map.ngmax; ++row) {
        const Int miller_x = density_map.g_miller_index[3 * row + 0];
        const Int miller_y = density_map.g_miller_index[3 * row + 1];
        const Int miller_z = density_map.g_miller_index[3 * row + 2];
        Complex expect{};
        for (std::size_t grid_z = 0; grid_z < layout.ngrid_z; ++grid_z) {
            for (std::size_t grid_y = 0; grid_y < layout.ngrid_y; ++grid_y) {
                for (std::size_t grid_x = 0; grid_x < layout.ngrid_x; ++grid_x) {
                    const std::size_t position =
                        grid_z * npt_plane + grid_y * layout.ngrid_x + grid_x;
                    const Complex mode =
                        fourier_mode(miller_x, miller_y, miller_z, layout, grid_x, grid_y, grid_z);
                    expect += std::conj(mode) * global[position];
                }
            }
        }
        expect /= static_cast<double>(npt);
        largest_forward = std::max(largest_forward, std::abs(rho_g[row] - expect));
        reference_scale = std::max(reference_scale, std::abs(expect));
    }
    EXPECT_LE(largest_forward / reference_scale, ANALYTIC_TOL)
        << "P=" << nrank << " 的 ρ(G) 与解析 fftn(ρ)/npt 不一致，最大绝对差 " << largest_forward;
}

// 门 5：poison scratch 不影响 ρ；rho 尾哨兵不被写；空带集 / 全零占据 → ρ 全零。
TEST(RhoDualLayoutTest, PoisonScratchTailSentinelAndEmptyBands) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));
    const LayoutCase* record = find_layout_case(records, "gamma_cubic");
    ASSERT_NE(record, nullptr);
    const Layout layout = layout_of(*record);
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    DualParts parts;
    ASSERT_TRUE(build_parts(layout, nrank, static_cast<std::size_t>(cd.rank()), parts));
    const Sphere sphere = sphere_of(*record, 0U);
    adm::PlanewaveParallelMapping map;
    ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, map));
    const std::size_t nband = 3;
    const std::vector<Complex> values = sphere_values(sphere, nband);
    const std::vector<std::size_t> ordinals = row_ordinals(map, sphere);
    const std::vector<Complex> wfc = local_wfc(map, ordinals, values, sphere.flat.size(), nband);
    const std::vector<double> occ{2.0, 0.6, 0.4};
    const double volume = 17.0;
    Workspace work(layout, parts);
    const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);

    std::vector<double> clean(npt_loc, 0.0);
    call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(clean.data(), clean.size()), work);

    poison(work.slab_work);
    poison(work.stick_wave);
    poison(work.send_buf);
    poison(work.recv_buf);
    std::vector<double> after_poison(npt_loc, 0.0);
    call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(after_poison.data(), after_poison.size()), work);
    for (std::size_t index = 0; index < npt_loc; ++index) {
        EXPECT_EQ(after_poison[index], clean[index])
            << "poison 过的 scratch 影响了 ρ（同输入同内核须完全覆盖）index=" << index;
    }

    adm::Buffer<double> guarded(npt_loc + 1);
    std::fill_n(guarded.data(), guarded.size(), -42.0);
    call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(guarded.data(), npt_loc), work);
    EXPECT_EQ(guarded.data()[npt_loc], -42.0) << "rho 输出尾哨兵被越界写";

    std::vector<double> empty_rho(npt_loc, 7.0);
    call_rho(cd, layout, parts, map, std::span<const Complex>{}, std::span<const double>{}, volume,
             std::span<double>(empty_rho.data(), empty_rho.size()), work);
    for (const double value : empty_rho) {
        EXPECT_EQ(value, 0.0) << "nb==0 必须给全零 ρ（各 rank 同时不进入集合操作）";
    }

    const std::vector<double> occ_zero(nband, 0.0);
    std::vector<double> zero_rho(npt_loc, 5.0);
    call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
             std::span<const double>(occ_zero.data(), occ_zero.size()), volume,
             std::span<double>(zero_rho.data(), zero_rho.size()), work);
    for (const double value : zero_rho) {
        EXPECT_EQ(value, 0.0) << "occupation 全零必须给全零 ρ";
    }
}

// 门 6：非法输入断言拒（单进程 death test，仿 a6 先例）。
TEST(RhoDualLayoutTest, RejectsInvalidInputs) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "尺寸/契约 death test 只在单进程钉（MPI 多 fork 子进程不稳定）";
    }
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));
    const LayoutCase* record = find_layout_case(records, "gamma_cubic");
    ASSERT_NE(record, nullptr);
    const Layout layout = layout_of(*record);
    DualParts parts;
    ASSERT_TRUE(build_parts(layout, 1U, 0U, parts));
    const Sphere sphere = sphere_of(*record, 0U);
    adm::PlanewaveParallelMapping map;
    ASSERT_TRUE(make_single_k_mapping(sphere, layout, parts.wave, map));
    ASSERT_GT(map.ngmax, 1U);
    const std::size_t nband = 2;
    const std::vector<Complex> wfc(nband * map.ngmax, Complex(0.3, -0.2));
    const std::vector<double> occ{1.0, 1.0};
    Workspace work(layout, parts);
    const std::size_t npt_loc = parts.wave.nplane_local * plane_size(layout);
    std::vector<double> rho(npt_loc, 0.0);

    // occupation 长度与 wfc 的带数不符（wfc 须为 nb·ngmax）。
    const std::vector<double> short_occ{1.0};
    EXPECT_DEATH(call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
                          std::span<const double>(short_occ.data(), short_occ.size()), 10.0,
                          std::span<double>(rho.data(), rho.size()), work),
                 "");

    // map.nk > 1：单 k 约束拒绝。
    adm::PlanewaveParallelMapping multi_k = map;
    multi_k.nk = 2;
    EXPECT_DEATH(call_rho(cd, layout, parts, multi_k,
                          std::span<const Complex>(wfc.data(), wfc.size()),
                          std::span<const double>(occ.data(), occ.size()), 10.0,
                          std::span<double>(rho.data(), rho.size()), work),
                 "");

    // rho 输出尺寸不符。
    EXPECT_DEATH(call_rho(cd, layout, parts, map, std::span<const Complex>(wfc.data(), wfc.size()),
                          std::span<const double>(occ.data(), occ.size()), 10.0,
                          std::span<double>(rho.data(), npt_loc - 1), work),
                 "");

    // slab_work 尺寸不符。
    adm::Buffer<Complex> short_slab(npt_loc - 1);
    EXPECT_DEATH(adm::calc_rho_from_wfc(
                     cd, parts.wave, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                     layout.stick_columns, std::span<const Complex>(wfc.data(), wfc.size()),
                     std::span<const double>(occ.data(), occ.size()), 10.0,
                     std::span<double>(rho.data(), rho.size()), short_slab, work.stick_wave,
                     work.send_buf, work.recv_buf, work.plans_wave, work.validate_taken,
                     work.validate_locals_wave, work.validate_counts_wave),
                 "");
}

} // namespace
