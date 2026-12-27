#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/kb.h"
#include "adm/scf/matrixfree.h"
#include "adm/scf/potential.h"

#include "kb_projection_support.h"

// 任务卡 wave-3/16a-6f：pw 顶层 `hpsi` → `DavidsonApplier` 适配桥。测试-only，输入全部由已验收
// 内核独立产出：a3 本地映射、a5 G+k/kinetic、KB 投影基准 的真实多投影子 P/C、真实
// FFT plans；本征基准 = tools/gen_matrixfree_golden.py 的 numpy 稠密对角化（独立于 C++）。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 本征对照（对 numpy 稠密 golden）：MPI 求和序 + 矩阵自由 vs 稠密路径差。
constexpr double EIGEN_TOL = 1e-10;
//: 近零分量的绝对地板。
constexpr double EIGEN_FLOOR = 1e-12;
//: 本征矢绝对地板：davidson 的停机判据是 |Δε| < 1e-12，能量二阶收敛 ⇒ 矢量精度 ~sqrt(Δε/gap)。
constexpr double PSI_FLOOR = 1e-5;
//: 尾哨兵（越界写判据）。
constexpr Complex POISON(1234.5, -987.25);

// --- 极简 token 读取（与既有 golden 测试同一读法） ------------------------------------------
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
            value = integer();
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

// --- numpy 本征 golden（tools/gen_matrixfree_golden.py）--------------------------------------
struct Golden {
    std::string name;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t ng_global = 0;
    std::size_t nband = 0;
    double volume = 0.0;
    std::array<double, 3> k_cart{};
    double potential_offset = 0.0;
    double potential_amplitude = 0.0;
    std::array<double, 9> cell{};
    std::string projector_source;
    std::vector<Int> sphere_flat;            // [ng] 全局 flat 网格下标（升序）
    std::vector<Int> sphere_miller;          // [3*ng] FFT 频率序有符号整数三元组
    std::vector<std::size_t> psi_init_index; // [nband] 最低 kinetic 的全局球内序号
    std::vector<double> evals;               // [nband]
    std::vector<Complex> psi;                // [nband*ng] 全局球内行序
};

bool load_golden(const std::string& name, Golden& golden) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/matrixfree/" + name + ".txt";
    Tokens tokens(path);
    if (!tokens.valid()) {
        return false;
    }
    golden.name = name;
    try {
        while (!tokens.done()) {
            const std::string key = tokens.word();
            if (key == "version" || key == "case" || key == "reference" ||
                key == "hermitian_error" || key == "cutoff") {
                tokens.word();
            } else if (key == "projector_source") {
                golden.projector_source = tokens.word();
            } else if (key == "ngrid") {
                golden.ngrid_x = tokens.size();
                golden.ngrid_y = tokens.size();
                golden.ngrid_z = tokens.size();
            } else if (key == "ng_global") {
                golden.ng_global = tokens.size();
            } else if (key == "nband") {
                golden.nband = tokens.size();
            } else if (key == "volume") {
                golden.volume = tokens.real();
            } else if (key == "k_cart") {
                for (double& component : golden.k_cart) {
                    component = tokens.real();
                }
            } else if (key == "potential") {
                golden.potential_offset = tokens.real();
                golden.potential_amplitude = tokens.real();
            } else if (key == "cell") {
                for (double& value : golden.cell) {
                    value = tokens.real();
                }
            } else if (key == "sphere_flat") {
                golden.sphere_flat = tokens.int_list(tokens.size());
            } else if (key == "sphere_miller") {
                golden.sphere_miller = tokens.int_list(tokens.size());
            } else if (key == "psi_init_index") {
                golden.psi_init_index = tokens.size_list(tokens.size());
            } else if (key == "evals") {
                golden.evals = tokens.real_list(tokens.size());
            } else if (key == "psi") {
                golden.psi = tokens.complex_list(tokens.size());
            } else {
                std::fprintf(stderr, "matrixfree_test: 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "matrixfree_test: golden 解析异常 %s\n", error.what());
        return false;
    }
    if (golden.sphere_flat.size() != golden.ng_global ||
        golden.sphere_miller.size() != 3 * golden.ng_global ||
        golden.psi_init_index.size() != golden.nband || golden.evals.size() != golden.nband ||
        golden.psi.size() != golden.nband * golden.ng_global) {
        return false;
    }
    return std::is_sorted(golden.sphere_flat.begin(), golden.sphere_flat.end());
}

// --- 既有 KB golden：只取 UPF 派生的旋向表与原子位置（真实多投影子） ------------------------
struct Tables {
    std::size_t number_of_projectors = 0;
    std::size_t natom = 0;
    std::vector<int> angular_momenta;
    std::vector<double> atom_positions;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> beta_radial;
    std::vector<double> projector_coupling;
};

bool load_tables(const std::string& name, Tables& tables) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/kb/" + name + "_p1.txt";
    Tokens tokens(path);
    if (!tokens.valid()) {
        return false;
    }
    try {
        while (!tokens.done()) {
            const std::string key = tokens.word();
            if (key == "version" || key == "case" || key == "reference") {
                tokens.word();
            } else if (key == "nrank") {
                tokens.size();
            } else if (key == "number_of_proj") {
                tables.number_of_projectors = tokens.size();
            } else if (key == "angular_momenta") {
                const std::size_t count = tokens.size();
                tables.angular_momenta.resize(count);
                for (int& value : tables.angular_momenta) {
                    value = tokens.integer();
                }
            } else if (key == "natom") {
                tables.natom = tokens.size();
            } else if (key == "volume" || key == "cutoff") {
                tokens.real();
            } else if (key == "cell") {
                for (std::size_t index = 0; index < 9; ++index) {
                    tokens.real();
                }
            } else if (key == "atom_positions") {
                tables.atom_positions = tokens.real_list(tokens.size());
            } else if (key == "nmesh") {
                tokens.size();
            } else if (key == "grid_radius") {
                tables.grid_radius = tokens.real_list(tokens.size());
            } else if (key == "grid_weights") {
                tables.grid_weights = tokens.real_list(tokens.size());
            } else if (key == "beta_radial") {
                tables.beta_radial = tokens.real_list(tokens.size());
            } else if (key == "projector_coupling") {
                tables.projector_coupling = tokens.real_list(tokens.size());
            } else if (key == "wavevector") {
                tokens.word();
            } else if (key == "k_cart") {
                tokens.advance(3);
            } else if (key == "g_shifted" || key == "dense" || key == "channel_coupling") {
                tokens.advance(tokens.size());
            } else if (key == "projectors") {
                tokens.advance(2 * tokens.size());
            } else if (key == "ng" || key == "rank") {
                tokens.size();
            } else {
                std::fprintf(stderr, "matrixfree_test: KB golden 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "matrixfree_test: KB golden 解析异常 %s\n", error.what());
        return false;
    }
    return !tables.angular_momenta.empty() &&
           tables.grid_radius.size() == tables.grid_weights.size();
}

//: 测试侧独立推 rank = natom·Σ_l channel_projectors_l·(2l+1)（真实多投影子不得坍缩）。
std::size_t expected_rank(const std::vector<int>& angular_momenta, std::size_t natom) {
    int maximum = 0;
    for (const int value : angular_momenta) {
        maximum = std::max(maximum, value);
    }
    std::size_t rank = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        std::size_t projectors = 0;
        for (const int value : angular_momenta) {
            projectors += static_cast<std::size_t>(value == angular_momentum ? 1 : 0);
        }
        rank += natom * projectors * static_cast<std::size_t>(2 * angular_momentum + 1);
    }
    return rank;
}

// --- 布局：网格维度 + 并集棒表（从 golden 球独立重算） --------------------------------------
struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
};

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

bool build_layout(const Golden& golden, Layout& layout) {
    layout.ngrid_x = golden.ngrid_x;
    layout.ngrid_y = golden.ngrid_y;
    layout.ngrid_z = golden.ngrid_z;
    const std::size_t columns = layout.ngrid_x * layout.ngrid_y;
    std::vector<std::size_t> counts(columns, 0);
    for (const Int flat : golden.sphere_flat) {
        const auto index = static_cast<std::size_t>(flat);
        if (index >= columns * layout.ngrid_z) {
            return false;
        }
        counts[(index / layout.ngrid_z) % columns] += 1;
    }
    layout.stick_len.clear();
    layout.stick_columns.clear();
    for (std::size_t column = 0; column < columns; ++column) {
        if (counts[column] == 0) {
            continue;
        }
        layout.stick_len.push_back(counts[column]);
        layout.stick_columns.push_back(static_cast<Int>(column / layout.ngrid_y));
        layout.stick_columns.push_back(static_cast<Int>(column % layout.ngrid_y));
    }
    return !layout.stick_len.empty();
}

std::span<const Int> column_span(const Layout& layout) {
    return {layout.stick_columns.data(), layout.stick_columns.size()};
}

adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

struct Workspace {
    Workspace(const Layout& layout, const adm::FftGridRankPartition& part)
        : slab_work(part.nplane_local * plane_size(layout)),
          stick_work(part.ns_local * layout.ngrid_z),
          send_buf(std::max(part.ns_total * part.nplane_local, part.ns_local * layout.ngrid_z)),
          recv_buf(std::max(part.ns_total * part.nplane_local, part.ns_local * layout.ngrid_z)),
          // ADR-0079 D3：校验工作区 caller-owned、setup 定尺复用（测试侧本地持有）。
          validate_taken(plane_size(layout), 0), validate_locals(part.ns_local, 0U),
          validate_counts(part.nrank, 0U), plans(adm::FFT_PLAN_COUNT) {
        adm::make_fft_plans(layout.ngrid_x, layout.ngrid_y, layout.ngrid_z, part.nplane_local,
                            part.ns_local, slab_work, stick_work, plans);
    }
    ~Workspace() {
        adm::destroy_fft_plans(plans);
    }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&&) = delete;
    Workspace& operator=(Workspace&&) = delete;

    adm::Buffer<Complex> slab_work;
    adm::Buffer<Complex> stick_work;
    adm::Buffer<Complex> send_buf;
    adm::Buffer<Complex> recv_buf;
    std::vector<char> validate_taken;
    std::vector<std::size_t> validate_locals;
    std::vector<std::size_t> validate_counts;
    adm::Buffer<fftw_plan> plans;
};

std::span<const Complex> const_span(const std::vector<Complex>& values) {
    return {values.data(), values.size()};
}

std::span<const double> const_span(const std::vector<double>& values) {
    return {values.data(), values.size()};
}

std::span<Complex> mutable_span(std::vector<Complex>& values) {
    return {values.data(), values.size()};
}

//: 3×3 行主序矩阵求逆（cell 行 = 晶格矢量）；奇异时返回零矩阵。
std::array<double, 9> inverse_matrix(std::span<const double, 9> matrix) {
    const double determinant = matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
                               matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
                               matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
    std::array<double, 9> inverse{};
    if (determinant == 0.0) {
        return inverse;
    }
    const double scale = 1.0 / determinant;
    inverse[0] = (matrix[4] * matrix[8] - matrix[5] * matrix[7]) * scale;
    inverse[1] = (matrix[2] * matrix[7] - matrix[1] * matrix[8]) * scale;
    inverse[2] = (matrix[1] * matrix[5] - matrix[2] * matrix[4]) * scale;
    inverse[3] = (matrix[5] * matrix[6] - matrix[3] * matrix[8]) * scale;
    inverse[4] = (matrix[0] * matrix[8] - matrix[2] * matrix[6]) * scale;
    inverse[5] = (matrix[2] * matrix[3] - matrix[0] * matrix[5]) * scale;
    inverse[6] = (matrix[3] * matrix[7] - matrix[4] * matrix[6]) * scale;
    inverse[7] = (matrix[1] * matrix[6] - matrix[0] * matrix[7]) * scale;
    inverse[8] = (matrix[0] * matrix[4] - matrix[1] * matrix[3]) * scale;
    return inverse;
}

std::array<double, 9> reciprocal_of(const std::array<double, 9>& cell) {
    const std::array<double, 9> inverse = inverse_matrix(std::span<const double, 9>(cell));
    std::array<double, 9> reciprocal{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            reciprocal[row * 3 + column] = 2.0 * std::acos(-1.0) * inverse[column * 3 + row];
        }
    }
    return reciprocal;
}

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

//: a3 逐 k 本地映射（nk=1）；零本地行退化为 nk=1/ngmax=0 的空 map（ADR-0035 合法）。
bool make_local_mapping(const Golden& golden, const Layout& layout,
                        const adm::FftGridRankPartition& part, adm::PlanewaveParallelMapping& map) {
    const std::size_t ng_k = golden.sphere_flat.size();
    std::vector<Int> local_glb(ng_k);
    std::vector<Int> local_miller(3 * ng_k);
    std::vector<Int> local_fft(ng_k);
    std::vector<Int> local_grid(ng_k);
    const std::array<std::size_t, 3> ngrid{layout.ngrid_x, layout.ngrid_y, layout.ngrid_z};
    std::size_t ng_local = 0;
    if (!adm::calc_k_local_mapping(golden.sphere_flat, golden.sphere_miller, layout.stick_columns,
                                   part, ngrid, local_glb, local_miller, local_fft, local_grid,
                                   ng_local)) {
        return false;
    }
    map = adm::PlanewaveParallelMapping{};
    map.nk = 1;
    map.ngmax = ng_local;
    map.ng_per_k.assign(1, ng_local);
    if (ng_local == 0) {
        return adm::is_mapping_valid(map);
    }
    const auto count = static_cast<std::ptrdiff_t>(ng_local);
    map.g_miller_index.assign(local_miller.begin(), local_miller.begin() + 3 * count);
    map.g_index_glb.assign(local_glb.begin(), local_glb.begin() + count);
    map.g_index_fft.assign(local_fft.begin(), local_fft.begin() + count);
    map.g_index_grid.assign(local_grid.begin(), local_grid.begin() + count);
    return adm::is_mapping_valid(map) && kernel_valid(part, map, layout);
}

std::vector<std::size_t> row_ordinals(const adm::PlanewaveParallelMapping& map,
                                      const Golden& golden) {
    std::vector<std::size_t> ordinals(map.ngmax);
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        const auto found = std::lower_bound(golden.sphere_flat.begin(), golden.sphere_flat.end(),
                                            map.g_index_glb[row]);
        ordinals[row] = static_cast<std::size_t>(found - golden.sphere_flat.begin());
    }
    return ordinals;
}

// --- a5：G+k 与 kinetic（非合成，调用已验收内核） --------------------------------------------
void shifted_kinetic(const adm::PlanewaveParallelMapping& map,
                     std::span<const double, 9> reciprocal, std::span<const double> k_cart,
                     std::vector<double>& g_shifted, std::vector<double>& kinetic) {
    const std::size_t count = map.nk * map.ngmax;
    adm::Buffer<double> shifted_buf(3 * count);
    adm::Buffer<double> squared_buf(count);
    adm::Buffer<double> kinetic_buf(count);
    adm::calc_k_shifted_kinetic(map, reciprocal, k_cart,
                                std::span<double>(shifted_buf.data(), shifted_buf.size()),
                                std::span<double>(squared_buf.data(), squared_buf.size()),
                                std::span<double>(kinetic_buf.data(), kinetic_buf.size()));
    g_shifted.assign(shifted_buf.data(), shifted_buf.data() + 3 * count);
    kinetic.assign(kinetic_buf.data(), kinetic_buf.data() + count);
}

// --- 测试侧 KB 序投影支持：只消费生产 calc_pwproj（置换/C 块在 kb_projection_support.h）------
void factorization(const Tables& tables, std::span<const double> atom_positions,
                   std::span<const double> g_shifted, std::vector<Complex>& projectors,
                   std::vector<double>& coupling) {
    const std::size_t natom = atom_positions.size() / 3;
    std::vector<std::size_t> atoms(natom);
    for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
        atoms[atom] = atom;
    }
    const adm_test::KbSpeciesInput input{
        std::span<const double>(tables.beta_radial.data(), tables.beta_radial.size()),
        std::span<const int>(tables.angular_momenta.data(), tables.angular_momenta.size()),
        std::span<const double>(tables.projector_coupling.data(), tables.projector_coupling.size()),
        std::span<const double>(tables.grid_radius.data(), tables.grid_radius.size()),
        std::span<const double>(tables.grid_weights.data(), tables.grid_weights.size()),
        atoms};
    const adm_test::KbProjection result = adm_test::build_kb_projection(
        std::span<const adm_test::KbSpeciesInput>(&input, 1), atom_positions, g_shifted);
    projectors = result.projectors;
    coupling = result.coupling;
}

// --- 一个用例在本 rank 上的完整装配 ---------------------------------------------------------
struct Context {
    Golden golden;
    Tables tables;
    Layout layout;
    adm::FftGridRankPartition part;
    adm::PlanewaveParallelMapping map;
    std::vector<double> kinetic;
    std::vector<double> g_shifted;
    std::vector<Complex> projectors;
    std::vector<double> coupling;
    // 25f-4：kernel 消费逐物种耦合块（此处单物种 ⇒ 单块 = 全矩阵）+ 块列偏移。
    std::vector<std::span<const double>> coupling_blocks;
    std::vector<std::size_t> coupling_offsets;
    std::size_t kb_rank = 0;
    std::vector<Complex> potential;
    std::vector<Complex> band_potential;
    std::vector<Complex> kb_overlap;
    std::vector<Complex> kb_projected;
    std::vector<std::size_t> ordinals;
    std::unique_ptr<Workspace> work;

    std::size_t ng() const noexcept {
        return map.ngmax;
    }
};

//: 解析势 V(r) = v0 + 2·v1·Σ_i cos(2π x_i/n_i)，逐格点（与本仓库 Python golden 的 V(G) 同源）。
void build_potential(const Golden& golden, const adm::FftGridRankPartition& part,
                     std::vector<Complex>& potential) {
    constexpr double full_turn = 6.283185307179586476925286766559;
    const std::size_t ngrid[3] = {golden.ngrid_x, golden.ngrid_y, golden.ngrid_z};
    const std::size_t first_plane = part.plane_start[part.irank];
    potential.assign(part.nplane_local * ngrid[0] * ngrid[1], Complex(0.0, 0.0));
    for (std::size_t plane = 0; plane < part.nplane_local; ++plane) {
        const double term_plane = std::cos(full_turn * static_cast<double>(first_plane + plane) /
                                           static_cast<double>(ngrid[2]));
        for (std::size_t row = 0; row < ngrid[1]; ++row) {
            const double term_row =
                std::cos(full_turn * static_cast<double>(row) / static_cast<double>(ngrid[1]));
            for (std::size_t column = 0; column < ngrid[0]; ++column) {
                const double term_column = std::cos(full_turn * static_cast<double>(column) /
                                                    static_cast<double>(ngrid[0]));
                const double value =
                    golden.potential_offset +
                    2.0 * golden.potential_amplitude * (term_column + term_row + term_plane);
                potential[(plane * ngrid[1] + row) * ngrid[0] + column] = Complex(value, 0.0);
            }
        }
    }
}

bool prepare(const std::string& name, const adm::CommunicationDomain& cd, Context& context) {
    if (!load_golden(name, context.golden)) {
        return false;
    }
    if (!load_tables(context.golden.projector_source, context.tables)) {
        return false;
    }
    if (!build_layout(context.golden, context.layout)) {
        return false;
    }
    context.part = make_partition(context.layout, cd);
    if (!partition_valid(context.part)) {
        return false;
    }
    if (!make_local_mapping(context.golden, context.layout, context.part, context.map)) {
        return false;
    }
    const std::size_t ng = context.map.ngmax;
    const std::array<double, 9> reciprocal = reciprocal_of(context.golden.cell);
    shifted_kinetic(context.map, std::span<const double, 9>(reciprocal),
                    std::span<const double>(context.golden.k_cart.data(), 3), context.g_shifted,
                    context.kinetic);
    context.kb_rank = expected_rank(context.tables.angular_momenta, context.tables.natom);
    factorization(context.tables,
                  std::span<const double>(context.tables.atom_positions.data(),
                                          context.tables.atom_positions.size()),
                  context.g_shifted, context.projectors, context.coupling);
    if (context.projectors.size() != ng * context.kb_rank) {
        return false;
    }
    context.coupling_blocks.clear();
    context.coupling_offsets.clear();
    if (context.kb_rank > 0U) {
        context.coupling_blocks.emplace_back(context.coupling);
        context.coupling_offsets = {0U, context.kb_rank};
    }
    build_potential(context.golden, context.part, context.potential);
    context.band_potential.assign(ng, Complex(0.0, 0.0));
    context.kb_overlap.assign(context.kb_rank, Complex(0.0, 0.0));
    context.kb_projected.assign(context.kb_rank, Complex(0.0, 0.0));
    context.ordinals = row_ordinals(context.map, context.golden);
    context.work = std::make_unique<Workspace>(context.layout, context.part);
    return true;
}

//: 顶层 hpsi 的直接调用（桥的对照）。
void call_direct(const adm::CommunicationDomain& cd, Context& context,
                 std::span<const Complex> coefficients, std::size_t batch,
                 std::span<Complex> result) {
    adm::hpsi(cd, context.part, context.map, context.layout.ngrid_x, context.layout.ngrid_y,
              context.layout.ngrid_z, column_span(context.layout), coefficients, batch,
              const_span(context.kinetic), const_span(context.potential),
              const_span(context.projectors), context.kb_rank, context.coupling_blocks,
              context.coupling_offsets, context.golden.volume, result, context.work->slab_work,
              context.work->stick_work, context.work->send_buf, context.work->recv_buf,
              context.work->plans, context.work->validate_taken, context.work->validate_locals,
              context.work->validate_counts, mutable_span(context.band_potential),
              mutable_span(context.kb_overlap), mutable_span(context.kb_projected));
}

adm::DavidsonApplier make_applier(Context& context, const adm::CommunicationDomain& cd) {
    return adm::make_hpsi_applier(
        cd, context.part, context.map, context.layout.ngrid_x, context.layout.ngrid_y,
        context.layout.ngrid_z, column_span(context.layout), const_span(context.kinetic),
        const_span(context.potential), const_span(context.projectors), context.kb_rank,
        context.coupling_blocks, context.coupling_offsets, context.golden.volume,
        context.work->slab_work, context.work->stick_work, context.work->send_buf,
        context.work->recv_buf, context.work->plans, context.work->validate_taken,
        context.work->validate_locals, context.work->validate_counts,
        mutable_span(context.band_potential), mutable_span(context.kb_overlap),
        mutable_span(context.kb_projected));
}

//: 大块 volatile 栈写入：把 make_hpsi_applier 返回后失效的栈帧覆盖掉，暴露按引用捕获 span。
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void clobber_stack() {
    volatile char scratch[16384];
    for (std::size_t index = 0; index < sizeof(scratch); ++index) {
        scratch[index] = static_cast<char>(0x5A + (index % 7));
    }
}

// --- 相位鲁棒本征矢量对照（同一物理矢量，LAPACK/numpy 相位是自由度） ------------------------
std::vector<Complex> global_phases(const adm::CommunicationDomain& cd,
                                   const adm::DenseMatrix& computed, const Golden& golden,
                                   const std::vector<std::size_t>& ordinals) {
    const std::size_t bands = computed.rows();
    std::vector<Complex> local(bands, Complex(0.0, 0.0));
    std::vector<Complex> global(bands, Complex(0.0, 0.0));
    for (std::size_t band = 0; band < bands; ++band) {
        for (std::size_t column = 0; column < computed.cols(); ++column) {
            const Complex expected = golden.psi[band * golden.ng_global + ordinals[column]];
            local[band] += std::conj(expected) * computed.data()[band * computed.ld() + column];
        }
    }
    adm::allreduce(cd, local.data(), global.data(), bands);
    for (std::size_t band = 0; band < bands; ++band) {
        const double magnitude = std::abs(global[band]);
        global[band] = magnitude > 0.0 ? global[band] / magnitude : Complex(1.0, 0.0);
    }
    return global;
}

//: 从本 rank 的本地行（含全局 ordinal）与全局 golden 计算相位对齐后的最大绝对偏差。
void vector_deviation(const Golden& golden, const std::vector<std::size_t>& ordinals,
                      const adm::DenseMatrix& rotated, std::span<const Complex> phases,
                      double& largest) {
    largest = 0.0;
    for (std::size_t band = 0; band < rotated.rows(); ++band) {
        const Complex scale = std::conj(phases[band]);
        for (std::size_t row = 0; row < rotated.cols(); ++row) {
            const Complex computed = rotated.data()[band * rotated.ld() + row] * scale;
            const Complex expect = golden.psi[band * golden.ng_global + ordinals[row]];
            largest = std::max(largest, std::abs(computed - expect));
        }
    }
}

// --- davidson 的一次完整调用（NCPP：apply_s 空、spsi/spsi_rotated 0×0）-----------------------
struct DavidsonWorkspace {
    DavidsonWorkspace(std::size_t nband, std::size_t ng_local, std::size_t nbase_x)
        : psi(nbase_x, ng_local), hpsi(nbase_x, ng_local), spsi(0, 0), correction(nband, ng_local),
          psi_rotated(nband, ng_local), hpsi_rotated(nband, ng_local), spsi_rotated(0, 0),
          evals(nband), subspace_work(adm::davidson_work_size(nbase_x, nband)),
          real_work(adm::davidson_real_work_size(ng_local, nbase_x, nband)) {}

    adm::DenseMatrix psi;
    adm::DenseMatrix hpsi;
    adm::DenseMatrix spsi;
    adm::DenseMatrix correction;
    adm::DenseMatrix psi_rotated;
    adm::DenseMatrix hpsi_rotated;
    adm::DenseMatrix spsi_rotated;
    std::vector<double> evals;
    std::array<bool, 64> converged{};
    std::array<double, 64> residual_norms{};
    std::vector<Complex> subspace_work;
    std::vector<double> real_work;
    std::size_t niter = 0;
};

//: test-side 初猜（镜像 _calc_initial_guess：最低 kinetic 的 nband 个全局行取单位矢）。
adm::DenseMatrix initial_guess(const Context& context) {
    const std::size_t nband = context.golden.nband;
    adm::DenseMatrix guess(nband, context.ng());
    std::fill_n(guess.data(), nband * context.ng(), Complex(0.0, 0.0));
    for (std::size_t band = 0; band < nband; ++band) {
        const std::size_t target = context.golden.psi_init_index[band];
        for (std::size_t row = 0; row < context.ng(); ++row) {
            if (context.ordinals[row] == target) {
                guess.data()[band * guess.ld() + row] = Complex(1.0, 0.0);
            }
        }
    }
    return guess;
}

} // namespace

// ============================================================================================
// T1：适配器与直接调顶层 hpsi 逐位相等（batch = nband 与 nbase_x；多投影子 H + 非 Γ k）
// ============================================================================================
TEST(MatrixfreeTest, AdapterEquivalence) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"h_cubic", "si_diamond"}) {
        Context context;
        ASSERT_TRUE(prepare(name, cd, context)) << name << " 的 P=" << cd.size() << " 装配失败";
        const std::size_t ng = context.ng();
        const std::size_t nband = context.golden.nband;
        ASSERT_GT(ng, 0U) << name << " 的 P=" << cd.size() << " 无本地行，覆盖不足";
        // 真实多投影子：H l=[0,0,1] 双原子 rank 10；Si l=[0,1] 双原子 rank 8。
        if (std::string(name) == "h_cubic") {
            ASSERT_EQ(context.kb_rank, 10U);
        } else {
            ASSERT_EQ(context.kb_rank, 8U);
        }

        adm::DavidsonApplier applier = make_applier(context, cd);
        clobber_stack(); // span 若按引用捕获，这里之后读到的是失效栈帧

        for (const std::size_t batch : {nband, 2 * nband}) {
            adm::DenseMatrix vectors(batch, ng);
            for (std::size_t index = 0; index < batch * ng; ++index) {
                vectors.data()[index] = Complex(std::cos(0.13 * static_cast<double>(index) + 0.3),
                                                std::sin(0.07 * static_cast<double>(index) + 0.9));
            }
            adm::DenseMatrix applied(batch, ng);
            std::fill_n(applied.data(), batch * ng, POISON);
            applier(vectors, applied);

            std::vector<Complex> direct(batch * ng, Complex(0.0, 0.0));
            call_direct(cd, context, std::span<const Complex>(vectors.data(), batch * ng), batch,
                        mutable_span(direct));
            for (std::size_t index = 0; index < batch * ng; ++index) {
                EXPECT_EQ(applied.data()[index], direct[index])
                    << name << " batch=" << batch << " 元素 " << index
                    << " 适配器与顶层 hpsi 不逐位相等";
            }
        }
        checked += 1;
    }
    EXPECT_EQ(checked, 2);
}

// ============================================================================================
// T2：桥 + 既有 davidson 端到端本征，对独立 numpy 稠密 golden（多投影子 H/Si + 非 Γ k）
// ============================================================================================
TEST(MatrixfreeTest, EndToEndEigensolve) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"h_cubic", "si_diamond"}) {
        Context context;
        ASSERT_TRUE(prepare(name, cd, context)) << name;
        const std::size_t nband = context.golden.nband;
        const std::size_t nbase_x = 2 * nband;
        ASSERT_LT(nbase_x, context.golden.ng_global) << name << "：子空间上限超全 PW 空间";

        adm::DavidsonApplier apply_h = make_applier(context, cd);
        const adm::DavidsonApplier apply_s; // 空 = S = I（NCPP）
        adm::DenseMatrix guess = initial_guess(context);
        DavidsonWorkspace workspace(nband, context.ng(), nbase_x);
        adm::DavidsonStatus status = adm::davidson(
            cd, apply_h, apply_s, guess, nband, const_span(context.kinetic), 1e-12,
            adm::DEFAULT_RESIDUAL_TOLERANCE, 200, 2, 0, workspace.psi, workspace.hpsi,
            workspace.spsi, workspace.correction, workspace.psi_rotated, workspace.hpsi_rotated,
            workspace.spsi_rotated, workspace.evals,
            std::span<bool>(workspace.converged.data(), nband),
            std::span<double>(workspace.residual_norms.data(), nband), workspace.niter,
            workspace.subspace_work, workspace.real_work);
        ASSERT_EQ(status, adm::DavidsonStatus::OK) << name;

        const std::vector<Complex> phases =
            global_phases(cd, workspace.psi_rotated, context.golden, context.ordinals);
        double largest = 0.0;
        vector_deviation(context.golden, context.ordinals, workspace.psi_rotated, phases, largest);
        EXPECT_LE(largest, PSI_FLOOR) << name << " psi 最大绝对差 " << largest;

        char label[256];
        std::snprintf(label, sizeof(label), "%s eigenvalues measured:", name);
        for (std::size_t band = 0; band < nband; ++band) {
            const double difference = std::abs(workspace.evals[band] - context.golden.evals[band]);
            EXPECT_LE(difference, EIGEN_TOL * std::abs(context.golden.evals[band]) + EIGEN_FLOOR)
                << name << " band " << band << " eval=" << workspace.evals[band]
                << " golden=" << context.golden.evals[band] << " diff=" << difference;
            if (cd.size() == 1 || cd.rank() == 0) {
                std::printf("%s band %zu computed %.17g golden %.17g diff %.3e psi_max %.3e\n",
                            label, band, workspace.evals[band], context.golden.evals[band],
                            difference, largest);
            }
        }
        checked += 1;
    }
    EXPECT_EQ(checked, 2);
}

// ============================================================================================
// T3：零本地行 / 零棒 rank 的集合语义（P4 的 tri_sparse 必有零棒 rank），全局 evals 正确
// ============================================================================================
TEST(MatrixfreeTest, ZeroLocalRowRanksEnterCollective) {
    const adm::CommunicationDomain cd;
    Context context;
    ASSERT_TRUE(prepare("tri_sparse", cd, context)) << "tri_sparse 装配失败";
    const std::size_t nband = context.golden.nband;
    const std::size_t nbase_x = 2 * nband;

    std::size_t global_zero_stick = 0;
    std::size_t global_zero_row = 0;
    const std::size_t local_zero_stick = context.part.ns_local == 0 ? 1U : 0U;
    const std::size_t local_zero_row = context.ng() == 0 ? 1U : 0U;
    adm::allreduce(cd, &local_zero_stick, &global_zero_stick, 1);
    adm::allreduce(cd, &local_zero_row, &global_zero_row, 1);
    if (static_cast<std::size_t>(cd.size()) >= 4) {
        EXPECT_GT(global_zero_stick, 0U) << "tri_sparse（3 棒，P4）必须有零棒 rank";
        EXPECT_GT(global_zero_row, 0U) << "tri_sparse（3 棒，P4）必须有零行 rank";
    }

    adm::DavidsonApplier apply_h = make_applier(context, cd);
    const adm::DavidsonApplier apply_s;
    adm::DenseMatrix guess = initial_guess(context);
    DavidsonWorkspace workspace(nband, context.ng(), nbase_x);
    adm::DavidsonStatus status =
        adm::davidson(cd, apply_h, apply_s, guess, nband, const_span(context.kinetic), 1e-12,
                      adm::DEFAULT_RESIDUAL_TOLERANCE, 200, 2, 0, workspace.psi, workspace.hpsi,
                      workspace.spsi, workspace.correction, workspace.psi_rotated,
                      workspace.hpsi_rotated, workspace.spsi_rotated, workspace.evals,
                      std::span<bool>(workspace.converged.data(), nband),
                      std::span<double>(workspace.residual_norms.data(), nband), workspace.niter,
                      workspace.subspace_work, workspace.real_work);
    ASSERT_EQ(status, adm::DavidsonStatus::OK);
    for (std::size_t band = 0; band < nband; ++band) {
        ASSERT_TRUE(std::isfinite(workspace.evals[band]));
        const double difference = std::abs(workspace.evals[band] - context.golden.evals[band]);
        EXPECT_LE(difference, EIGEN_TOL * std::abs(context.golden.evals[band]) + EIGEN_FLOOR)
            << "band " << band << " diff=" << difference;
    }
}

// ============================================================================================
// T4：davidson 迭代中批行数 nband→nbase_x 变化、紧凑；探针仅记录，不改被测逻辑
// ============================================================================================
TEST(MatrixfreeTest, BatchVariationCompact) {
    const adm::CommunicationDomain cd;
    Context context;
    ASSERT_TRUE(prepare("h_cubic", cd, context));
    const std::size_t nband = context.golden.nband;
    const std::size_t nbase_x = 2 * nband;

    adm::DavidsonApplier bridge = make_applier(context, cd);
    std::vector<std::size_t> batches;
    std::size_t largest_batch = 0;
    const adm::DavidsonApplier apply_h = [&](const adm::DenseMatrix& vectors,
                                             adm::DenseMatrix& applied) {
        EXPECT_EQ(applied.rows(), vectors.rows());
        EXPECT_EQ(applied.cols(), vectors.cols());
        EXPECT_EQ(applied.ld(), applied.cols()) << "applied 必须紧凑（ld == cols）";
        batches.push_back(vectors.rows());
        largest_batch = std::max(largest_batch, vectors.rows());
        bridge(vectors, applied);
    };
    const adm::DavidsonApplier apply_s;
    adm::DenseMatrix guess = initial_guess(context);
    DavidsonWorkspace workspace(nband, context.ng(), nbase_x);
    adm::DavidsonStatus status =
        adm::davidson(cd, apply_h, apply_s, guess, nband, const_span(context.kinetic), 1e-12,
                      adm::DEFAULT_RESIDUAL_TOLERANCE, 200, 2, 0, workspace.psi, workspace.hpsi,
                      workspace.spsi, workspace.correction, workspace.psi_rotated,
                      workspace.hpsi_rotated, workspace.spsi_rotated, workspace.evals,
                      std::span<bool>(workspace.converged.data(), nband),
                      std::span<double>(workspace.residual_norms.data(), nband), workspace.niter,
                      workspace.subspace_work, workspace.real_work);
    ASSERT_EQ(status, adm::DavidsonStatus::OK);
    ASSERT_FALSE(batches.empty());
    EXPECT_EQ(batches.front(), nband) << "首次作用在 psi_init 的 nband 行";
    EXPECT_LT(largest_batch, nbase_x + 1) << "批行数不得超过子空间容量";
    for (const std::size_t batch : batches) {
        EXPECT_GT(batch, 0U);
        EXPECT_LE(batch, nband) << "扩增只作用于未收敛方向，不超过 nband";
    }

    // span 大小 = batch·ng 而非固定 nband·ng：逐批（含 batch > nband）与直接 hpsi 逐位比。
    const std::size_t ng = context.ng();
    for (std::size_t batch = 1; batch <= nbase_x; ++batch) {
        adm::DenseMatrix vectors(batch, ng);
        for (std::size_t index = 0; index < batch * ng; ++index) {
            vectors.data()[index] = Complex(std::cos(0.21 * static_cast<double>(index) + 0.4),
                                            std::sin(0.11 * static_cast<double>(index) + 0.2));
        }
        adm::DenseMatrix applied(batch, ng);
        std::fill_n(applied.data(), batch * ng, POISON);
        bridge(vectors, applied);
        std::vector<Complex> direct(batch * ng, Complex(0.0, 0.0));
        call_direct(cd, context, std::span<const Complex>(vectors.data(), batch * ng), batch,
                    mutable_span(direct));
        for (std::size_t index = 0; index < batch * ng; ++index) {
            EXPECT_EQ(applied.data()[index], direct[index])
                << "batch=" << batch << " 的第 " << index << " 元素";
        }
    }
}

// ============================================================================================
// T5：毒化 scratch 尾哨兵（applied / band_potential / kb_overlap / kb_projected 尾不被改写）
// ============================================================================================
TEST(MatrixfreeTest, PoisonScratchTailSentinels) {
    const adm::CommunicationDomain cd;
    Context context;
    ASSERT_TRUE(prepare("h_cubic", cd, context));
    const std::size_t ng = context.ng();
    const std::size_t batch = context.golden.nband;
    ASSERT_GT(ng, 0U);

    std::vector<Complex> band_potential(ng + 2, POISON);
    std::vector<Complex> kb_overlap(context.kb_rank + 2, POISON);
    std::vector<Complex> kb_projected(context.kb_rank + 2, POISON);
    adm::DavidsonApplier applier = adm::make_hpsi_applier(
        cd, context.part, context.map, context.layout.ngrid_x, context.layout.ngrid_y,
        context.layout.ngrid_z, column_span(context.layout), const_span(context.kinetic),
        const_span(context.potential), const_span(context.projectors), context.kb_rank,
        context.coupling_blocks, context.coupling_offsets, context.golden.volume,
        context.work->slab_work, context.work->stick_work, context.work->send_buf,
        context.work->recv_buf, context.work->plans, context.work->validate_taken,
        context.work->validate_locals, context.work->validate_counts,
        std::span<Complex>(band_potential.data(), ng),
        std::span<Complex>(kb_overlap.data(), context.kb_rank),
        std::span<Complex>(kb_projected.data(), context.kb_rank));

    adm::DenseMatrix vectors(batch, ng);
    for (std::size_t index = 0; index < batch * ng; ++index) {
        vectors.data()[index] = Complex(std::cos(0.17 * static_cast<double>(index)),
                                        std::sin(0.23 * static_cast<double>(index)));
    }
    std::vector<Complex> guarded(batch * ng + 2, POISON);
    adm::DenseMatrix applied(batch, ng, ng, std::span<Complex>(guarded.data(), batch * ng));
    applier(vectors, applied);

    EXPECT_EQ(guarded[batch * ng], POISON) << "applied 尾哨兵被越界写";
    EXPECT_EQ(guarded[batch * ng + 1], POISON) << "applied 尾哨兵被越界写";
    EXPECT_EQ(band_potential[ng], POISON) << "band_potential 尾哨兵被越界写";
    EXPECT_EQ(band_potential[ng + 1], POISON);
    EXPECT_EQ(kb_overlap[context.kb_rank], POISON) << "kb_overlap 尾哨兵被越界写";
    EXPECT_EQ(kb_projected[context.kb_rank], POISON) << "kb_projected 尾哨兵被越界写";

    std::vector<Complex> direct(batch * ng, Complex(0.0, 0.0));
    call_direct(cd, context, std::span<const Complex>(vectors.data(), batch * ng), batch,
                mutable_span(direct));
    for (std::size_t index = 0; index < batch * ng; ++index) {
        EXPECT_EQ(guarded[index], direct[index]) << "毒化 scratch 影响了结果，元素 " << index;
    }
}

// ============================================================================================
// T6：空带（nband==0）与空球（ng_local==0）守卫
// ============================================================================================
TEST(MatrixfreeTest, EmptyBandsAndEmptySphere) {
    const adm::CommunicationDomain cd;
    Context context;
    ASSERT_TRUE(prepare("tri_sparse", cd, context));

    adm::DavidsonApplier applier = make_applier(context, cd);
    // nband == 0：各 rank 同时不进入 hpsi 的逐带集合操作（安全返回）。
    adm::DenseMatrix no_bands(0, context.ng());
    adm::DenseMatrix no_output(0, context.ng());
    applier(no_bands, no_output);
    EXPECT_EQ(no_output.rows(), 0U);

    // ng_local == 0 的 rank：空 span 照常进入 hpsi（零本地行但仍参与 allreduce / alltoallv），
    // 所有 rank 必须一起调用同一批行数，故不在本地分支跳过。
    adm::DenseMatrix one_band(1, context.ng());
    for (std::size_t index = 0; index < context.ng(); ++index) {
        one_band.data()[index] = Complex(std::cos(0.3 * static_cast<double>(index)),
                                         std::sin(0.2 * static_cast<double>(index)));
    }
    adm::DenseMatrix one_applied(1, context.ng());
    applier(one_band, one_applied);
    std::vector<Complex> direct(context.ng(), Complex(0.0, 0.0));
    call_direct(cd, context, std::span<const Complex>(one_band.data(), context.ng()), 1,
                mutable_span(direct));
    for (std::size_t index = 0; index < context.ng(); ++index) {
        EXPECT_EQ(one_applied.data()[index], direct[index]);
    }
    SUCCEED();
}
