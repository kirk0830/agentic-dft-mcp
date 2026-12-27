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
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/kb.h"
#include "adm/scf/potential.h"

#include "kb_projection_support.h"

// 任务卡 wave-3/16a-6a7：Hψ / KB 在波函数并集布局下的**消费验证**（测试-only）。
// 输入全部由已验收内核独立产出：a3 `calc_k_local_mapping` 建逐 k 本地 map、a5
// `calc_k_shifted_kinetic` 产 G+k / kinetic、`KB 投影基准` 产 P/C（真实多投影子），
// 再喂 `hpsi_kinetic` / `hpsi_potential` / `hpsi_kb` / `hpsi`。既有 hpsi golden 只读交叉。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 对 Python 参考（`adm.scf.hamiltonian`）的判据：C++ 3-pass FFT 与 pocketfft 的舍入不同。
constexpr double GOLDEN_TOL = 1e-12;
//: 近零分量的绝对地板（对称相消）。
constexpr double GOLDEN_FLOOR = 1e-12;
//: 变异判据：错误式与正确结果的偏差必须占正确结果幅度的显著比例。
constexpr double COLLAPSE_RATIO = 0.1;
//: 行序敏感度用一个不平凡的哨兵。
constexpr Complex POISON(1234.5, -987.25);

// --- 极简 token 读取：golden / 6a3 布局用例都是空白分隔的键值流 --------------------------------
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

// --- 既有 hpsi golden（只读复用；字段语义见 tests/data/hpsi/README.md）------------------------
struct HamiltonianRank {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::size_t kb_rank = 0;
    std::vector<Int> g_index_fft;  // [ng] 本地序（本地棒升序 × iz）
    std::vector<Int> g_index_glb;  // [ng] 球内序号（ordinal，与生产 flat 语义不同）
    std::vector<double> g_shifted; // [3*ng] = G+k
    std::vector<Complex> coefficients;    // [nband*ng]
    std::vector<Complex> potential_grid;  // [npt_loc] V(r) slab
    std::vector<Complex> projectors;      // [ng*kb_rank]
    std::vector<double> channel_coupling; // [kb_rank²]
    std::vector<Complex> out_kinetic;     // [nband*ng]
    std::vector<Complex> out_potential;   // [nband*ng]
    std::vector<Complex> out_kb;          // [nband*ng]
    std::vector<Complex> out_hpsi;        // [nband*ng]
};

struct HamiltonianGolden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::size_t nband = 0;
    std::size_t ng_global = 0;
    double volume = 0.0;
    double k_cart[3] = {0.0, 0.0, 0.0};
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
    std::vector<Int> owner;
    std::vector<std::size_t> nplane;
    std::vector<HamiltonianRank> ranks;
};

std::string hpsi_golden_path(const char* name, std::size_t nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/hpsi/" + name + "_p" + std::to_string(nrank) + ".txt";
}

bool load_hpsi_golden(const std::string& path, HamiltonianGolden& golden) {
    Tokens tokens(path);
    if (!tokens.valid()) {
        return false;
    }
    HamiltonianRank* current = nullptr;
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
            } else if (key == "ng_global") {
                golden.ng_global = tokens.size();
            } else if (key == "volume") {
                golden.volume = tokens.real();
            } else if (key == "k_cart") {
                for (double& component : golden.k_cart) {
                    component = tokens.real();
                }
            } else if (key == "stick_len") {
                golden.stick_len = tokens.size_list(golden.ns_total);
            } else if (key == "stick_columns") {
                golden.stick_columns = tokens.int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = tokens.int_list(golden.ns_total);
            } else if (key == "nplane") {
                golden.nplane = tokens.size_list(golden.nrank);
            } else if (key == "dense" || key == "dense_matrix" || key == "wavefunction") {
                const std::size_t count = tokens.size();
                tokens.advance(key == "dense" ? count : 2 * count);
            } else if (key == "rank") {
                const std::size_t index = tokens.size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "npt_loc" || key == "ng" || key == "kb_rank") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = tokens.size();
                if (key == "npt_loc") {
                    current->npt_loc = count;
                } else if (key == "ng") {
                    current->ng = count;
                } else {
                    current->kb_rank = count;
                }
            } else if (key == "g_index_fft") {
                current->g_index_fft = tokens.int_list(tokens.size());
            } else if (key == "g_index_glb") {
                current->g_index_glb = tokens.int_list(tokens.size());
            } else if (key == "g_shifted") {
                current->g_shifted = tokens.real_list(tokens.size());
            } else if (key == "coefficients") {
                current->coefficients = tokens.complex_list(tokens.size());
            } else if (key == "potential_grid" || key == "potential_vloc" ||
                       key == "potential_vh" || key == "potential_vxc") {
                std::vector<Complex> values = tokens.complex_list(tokens.size());
                if (key == "potential_grid") {
                    current->potential_grid = std::move(values);
                }
            } else if (key == "projectors") {
                current->projectors = tokens.complex_list(tokens.size());
            } else if (key == "channel_coupling") {
                current->channel_coupling = tokens.real_list(tokens.size());
            } else if (key == "out_hpsi") {
                current->out_hpsi = tokens.complex_list(tokens.size());
            } else if (key == "out_kinetic") {
                current->out_kinetic = tokens.complex_list(tokens.size());
            } else if (key == "out_potential") {
                current->out_potential = tokens.complex_list(tokens.size());
            } else if (key == "out_kb") {
                current->out_kb = tokens.complex_list(tokens.size());
            } else {
                std::fprintf(stderr, "hpsi_dual_layout_test: 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "hpsi_dual_layout_test: golden 解析异常 %s\n", error.what());
        return false;
    }
    if (golden.nrank == 0 || golden.ranks.size() != golden.nrank) {
        return false;
    }
    for (const HamiltonianRank& entry : golden.ranks) {
        if (entry.g_index_fft.size() != entry.ng || entry.g_index_glb.size() != entry.ng ||
            entry.g_shifted.size() != entry.ng * 3 ||
            entry.coefficients.size() != golden.nband * entry.ng ||
            entry.potential_grid.size() != entry.npt_loc ||
            entry.channel_coupling.size() != entry.kb_rank * entry.kb_rank ||
            entry.out_kinetic.size() != golden.nband * entry.ng ||
            entry.out_potential.size() != golden.nband * entry.ng ||
            entry.out_kb.size() != golden.nband * entry.ng ||
            entry.out_hpsi.size() != golden.nband * entry.ng) {
            return false;
        }
    }
    return true;
}

// --- 既有 KB golden：只取 UPF 派生的表（真实多投影子），不取其 g_shifted/P/C -------------------
struct ProjectorTables {
    std::size_t number_of_projectors = 0;
    std::size_t natom = 0;
    double volume = 0.0;
    std::array<double, 9> cell{};
    std::vector<int> angular_momenta;
    std::vector<double> atom_positions;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> beta_radial;
    std::vector<double> projector_coupling;
};

std::string kb_golden_path(const char* name) {
    return std::string(ADM_TEST_DATA_DIR) + "/kb/" + name + "_p1.txt";
}

bool load_projector_tables(const std::string& path, ProjectorTables& tables) {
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
            } else if (key == "volume") {
                tables.volume = tokens.real();
            } else if (key == "cutoff") {
                tokens.real();
            } else if (key == "cell") {
                for (double& value : tables.cell) {
                    value = tokens.real();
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
            } else if (key == "g_shifted") {
                const std::size_t count = tokens.size(); // 数值总个数（= 3·ng）
                tokens.advance(count);
            } else if (key == "dense") {
                const std::size_t count = tokens.size(); // 数值总个数（= 2·ng²）
                tokens.advance(count);
            } else if (key == "projectors") {
                const std::size_t count = tokens.size(); // 复数个数（= ng·rank）
                tokens.advance(2 * count);
            } else if (key == "ng" || key == "rank") {
                tokens.size();
            } else if (key == "channel_coupling") {
                const std::size_t count = tokens.size(); // 数值总个数（= rank²）
                tokens.advance(count);
            } else {
                std::fprintf(stderr, "hpsi_dual_layout_test: KB golden 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "hpsi_dual_layout_test: KB golden 解析异常 %s\n", error.what());
        return false;
    }
    return tables.grid_radius.size() == tables.grid_weights.size() &&
           !tables.angular_momenta.empty();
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

// --- 布局：网格维度 + 并集棒表（T005 / a4 同一读法） -----------------------------------------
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

std::span<const Int> column_span(const Layout& layout) {
    return {layout.stick_columns.data(), layout.stick_columns.size()};
}

Int signed_frequency(Int index, std::size_t extent) {
    const auto size = static_cast<Int>(extent);
    return index <= size / 2 ? index : index - size;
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

//: 倒格矢 b_i·a_j = 2π δ_ij ⇒ B = 2π (A⁻¹)ᵀ（与既有 golden 的 g = miller·B + k 一致）。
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

// --- 全局 k 球（从 P=1 golden 的 27/25 行重建：ordinal → flat 全局网格序号） -------------------
struct Sphere {
    std::vector<Int> flat;   // [ng_global] 升序（a3 要求严格递增）
    std::vector<Int> miller; // [3*ng_global]
};

bool reconstruct_sphere(const HamiltonianGolden& serial, const Layout& layout, Sphere& sphere) {
    if (serial.ranks.empty()) {
        return false;
    }
    const HamiltonianRank& entry = serial.ranks.front();
    if (entry.ng != serial.ng_global) {
        return false;
    }
    sphere.flat.assign(serial.ng_global, 0);
    sphere.miller.assign(3 * serial.ng_global, 0);
    for (std::size_t row = 0; row < entry.ng; ++row) {
        const auto ordinal = static_cast<std::size_t>(entry.g_index_glb[row]);
        if (ordinal >= serial.ng_global) {
            return false;
        }
        // golden 的 g_index_fft 是 **本地棒序** × nz + iz（P1 下即并集棒序），
        // 而 a3 要的是全局棒号 ix*ny+iy 的 flat 形式；此处显式换算（卡片要求的置换来源）。
        const Int flat = entry.g_index_fft[row];
        const auto istick = static_cast<std::size_t>(flat) / layout.ngrid_z;
        const auto iplane = static_cast<std::size_t>(flat) % layout.ngrid_z;
        if (istick >= layout.stick_len.size()) {
            return false;
        }
        const auto column_x = static_cast<std::size_t>(layout.stick_columns[2 * istick]);
        const auto column_y = static_cast<std::size_t>(layout.stick_columns[2 * istick + 1]);
        sphere.flat[ordinal] =
            static_cast<Int>((column_x * layout.ngrid_y + column_y) * layout.ngrid_z + iplane);
        sphere.miller[3 * ordinal + 0] =
            signed_frequency(layout.stick_columns[2 * istick], layout.ngrid_x);
        sphere.miller[3 * ordinal + 1] =
            signed_frequency(layout.stick_columns[2 * istick + 1], layout.ngrid_y);
        sphere.miller[3 * ordinal + 2] = signed_frequency(static_cast<Int>(iplane), layout.ngrid_z);
    }
    return std::is_sorted(sphere.flat.begin(), sphere.flat.end());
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

//: a3 逐 k 本地 map（nk=1）；零本地行退化为 nk=1/ngmax=0 的空 map（ADR-0035 合法）。
bool make_local_mapping(const Sphere& sphere, const Layout& layout,
                        const adm::FftGridRankPartition& part, adm::PlanewaveParallelMapping& map) {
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
    // a3 把前 ng_local 项填成本 rank 的行；缓冲按全局球长预分配，只能取前 ng_local 项。
    const auto local_count = static_cast<std::ptrdiff_t>(ng_local);
    map.g_miller_index.assign(local_miller.begin(), local_miller.begin() + 3 * local_count);
    map.g_index_glb.assign(local_glb.begin(), local_glb.begin() + local_count);
    map.g_index_fft.assign(local_fft.begin(), local_fft.begin() + local_count);
    map.g_index_grid.assign(local_grid.begin(), local_grid.begin() + local_count);
    return adm::is_mapping_valid(map) && kernel_valid(part, map, layout);
}

//: 本地行 → 全局球 ordinal（生产 flat 语义 ↔ golden ordinal 语义的显式 searchsorted 置换）。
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

std::vector<std::size_t> ordinal_rows(const HamiltonianRank& entry, std::size_t ng_global) {
    std::vector<std::size_t> rows(ng_global, 0);
    for (std::size_t row = 0; row < entry.ng; ++row) {
        rows[static_cast<std::size_t>(entry.g_index_glb[row])] = row;
    }
    return rows;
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
void factorization(const ProjectorTables& tables, std::span<const double> atom_positions,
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

//: 混合判据 |actual − expect| ≤ rel·|expect| + abs，回传最大绝对差。
double tolerance_ratio(std::span<const Complex> actual, std::span<const Complex> expect,
                       double relative_tolerance, double absolute_tolerance, double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest = std::max(largest, difference);
        const double allowance = relative_tolerance * std::abs(expect[index]) + absolute_tolerance;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

double tolerance_ratio(std::span<const double> actual, std::span<const double> expect,
                       double relative_tolerance, double absolute_tolerance, double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest = std::max(largest, difference);
        const double allowance = relative_tolerance * std::abs(expect[index]) + absolute_tolerance;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

double largest_magnitude(std::span<const Complex> values) {
    double largest = 0.0;
    for (const Complex& value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

double largest_difference(std::span<const Complex> left, std::span<const Complex> right) {
    double largest = 0.0;
    const std::size_t count = std::min(left.size(), right.size());
    for (std::size_t index = 0; index < count; ++index) {
        largest = std::max(largest, std::abs(left[index] - right[index]));
    }
    return left.size() == right.size() ? largest : std::numeric_limits<double>::infinity();
}

void poison(adm::Buffer<Complex>& buffer) {
    for (std::size_t index = 0; index < buffer.size(); ++index) {
        buffer.data()[index] = POISON;
    }
}

// --- 一个用例在本 rank 上的完整装配（既有 golden + a3 map + a5 场 + factorization P/C）--------
struct HamiltonianSetup {
    HamiltonianGolden golden;
    Layout layout;
    adm::FftGridRankPartition part;
    adm::PlanewaveParallelMapping map;
    std::vector<double> g_shifted;
    std::vector<double> kinetic;
    std::vector<Complex> coefficients; // 已按 a3 本地行序重排
    std::vector<Complex> projectors;   // 已按 a3 本地行序（P 行序 == 系数行序）
    std::vector<double> coupling;
    std::vector<std::size_t> ordinals;
    std::vector<std::size_t> golden_rows;
    std::unique_ptr<Workspace> work;
};

bool prepare(const char* name, const adm::CommunicationDomain& cd, HamiltonianSetup& setup) {
    const std::string parallel_path = hpsi_golden_path(name, static_cast<std::size_t>(cd.size()));
    const std::string serial_path = hpsi_golden_path(name, 1);
    if (!load_hpsi_golden(parallel_path, setup.golden)) {
        return false;
    }
    HamiltonianGolden serial;
    if (!load_hpsi_golden(serial_path, serial)) {
        return false;
    }
    if (setup.golden.nrank != static_cast<std::size_t>(cd.size())) {
        return false;
    }
    setup.layout.ngrid_x = setup.golden.ngrid_x;
    setup.layout.ngrid_y = setup.golden.ngrid_y;
    setup.layout.ngrid_z = setup.golden.ngrid_z;
    setup.layout.stick_len = setup.golden.stick_len;
    setup.layout.stick_columns = setup.golden.stick_columns;
    setup.part = make_partition(setup.layout, cd);
    if (!partition_valid(setup.part) || setup.part.stick_owner != setup.golden.owner ||
        setup.part.nplane_per_rank != setup.golden.nplane) {
        return false;
    }
    Sphere sphere;
    if (!reconstruct_sphere(serial, setup.layout, sphere)) {
        return false;
    }
    if (!make_local_mapping(sphere, setup.layout, setup.part, setup.map)) {
        return false;
    }
    const HamiltonianRank& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
    if (setup.map.ngmax != entry.ng) {
        return false;
    }
    ProjectorTables tables;
    if (!load_projector_tables(kb_golden_path("si_diamond"), tables)) {
        return false;
    }
    // 真实 Si 体系的倒格矢来自既有 KB golden 的 cell（同一 fcc 原胞）；a5 以此产 G+k/kinetic。
    const std::array<double, 9> reciprocal = reciprocal_of(tables.cell);
    shifted_kinetic(setup.map, std::span<const double, 9>(reciprocal),
                    std::span<const double>(setup.golden.k_cart, 3), setup.g_shifted,
                    setup.kinetic);
    setup.ordinals = row_ordinals(setup.map, sphere);
    setup.golden_rows = ordinal_rows(entry, setup.golden.ng_global);
    factorization(tables, std::span<const double>(tables.atom_positions), setup.g_shifted,
                  setup.projectors, setup.coupling);

    setup.coefficients.assign(setup.golden.nband * setup.map.ngmax, Complex(0.0, 0.0));
    for (std::size_t ib = 0; ib < setup.golden.nband; ++ib) {
        for (std::size_t row = 0; row < setup.map.ngmax; ++row) {
            const std::size_t golden_row = setup.golden_rows[setup.ordinals[row]];
            setup.coefficients[ib * setup.map.ngmax + row] =
                entry.coefficients[ib * entry.ng + golden_row];
        }
    }
    setup.work = std::make_unique<Workspace>(setup.layout, setup.part);
    return true;
}

// --- 三项与顶层的调用包装（scratch 全部来自 setup） ------------------------------------------
void call_kinetic(const HamiltonianSetup& setup, std::span<const Complex> coefficients,
                  std::size_t nband, std::span<Complex> result) {
    adm::hpsi_kinetic(coefficients, const_span(setup.kinetic), nband, result);
}

void call_potential(const adm::CommunicationDomain& cd, HamiltonianSetup& setup,
                    std::span<const Complex> coefficients, std::span<const Complex> potential,
                    std::size_t nband, std::span<Complex> result,
                    std::span<Complex> band_potential) {
    adm::hpsi_potential(cd, setup.part, setup.map, setup.layout.ngrid_x, setup.layout.ngrid_y,
                        setup.layout.ngrid_z, column_span(setup.layout), coefficients, nband,
                        potential, result, band_potential, setup.work->slab_work,
                        setup.work->stick_work, setup.work->send_buf, setup.work->recv_buf,
                        setup.work->plans, setup.work->validate_taken, setup.work->validate_locals,
                        setup.work->validate_counts);
}

void call_kb(const adm::CommunicationDomain& cd, const HamiltonianSetup& setup,
             std::span<const Complex> coefficients, std::span<const Complex> projectors,
             std::span<const double> coupling, std::size_t kb_rank, std::size_t nband,
             std::span<Complex> result, std::span<Complex> overlap, std::span<Complex> projected) {
    std::vector<std::span<const double>> blocks;
    std::vector<std::size_t> offsets;
    if (kb_rank > 0U) {
        blocks.emplace_back(coupling);
        offsets = {0U, kb_rank};
    }
    adm::hpsi_kb(cd, coefficients, nband, projectors, kb_rank, blocks, offsets, setup.golden.volume,
                 result, overlap, projected);
}

void call_full(const adm::CommunicationDomain& cd, HamiltonianSetup& setup,
               std::span<const Complex> coefficients, std::span<const Complex> potential,
               std::span<const Complex> projectors, std::span<const double> coupling,
               std::size_t kb_rank, std::size_t nband, std::span<Complex> result,
               std::span<Complex> overlap, std::span<Complex> projected,
               std::span<Complex> band_potential) {
    std::vector<std::span<const double>> blocks;
    std::vector<std::size_t> offsets;
    if (kb_rank > 0U) {
        blocks.emplace_back(coupling);
        offsets = {0U, kb_rank};
    }
    adm::hpsi(cd, setup.part, setup.map, setup.layout.ngrid_x, setup.layout.ngrid_y,
              setup.layout.ngrid_z, column_span(setup.layout), coefficients, nband,
              const_span(setup.kinetic), potential, projectors, kb_rank, blocks, offsets,
              setup.golden.volume, result, setup.work->slab_work, setup.work->stick_work,
              setup.work->send_buf, setup.work->recv_buf, setup.work->plans,
              setup.work->validate_taken, setup.work->validate_locals, setup.work->validate_counts,
              band_potential, overlap, projected);
}

//: 把 golden 的本地序数组（golden 行序）重排到 a3 本地行序（按 ordinal 显式置换）。
// values 是 [band][golden 行] 的连续块（width 列/行）；逐 band 施加同一 ordinal 置换。
std::vector<Complex> golden_complex_rows(const HamiltonianSetup& setup,
                                         const std::vector<Complex>& values, std::size_t width) {
    const std::size_t ng = setup.map.ngmax;
    std::vector<Complex> ordered(values.size(), Complex(0.0, 0.0));
    for (std::size_t row = 0; row < ng; ++row) {
        const std::size_t golden_row = setup.golden_rows[setup.ordinals[row]];
        for (std::size_t band = 0; band * ng * width < values.size(); ++band) {
            const std::size_t target = (band * ng + row) * width;
            const std::size_t source = (band * ng + golden_row) * width;
            for (std::size_t column = 0; column < width; ++column) {
                ordered[target + column] = values[source + column];
            }
        }
    }
    return ordered;
}

std::vector<double> golden_shifted_rows(const HamiltonianSetup& setup,
                                        const std::vector<double>& values) {
    const std::size_t ng = setup.map.ngmax;
    std::vector<double> ordered(values.size(), 0.0);
    for (std::size_t row = 0; row < ng; ++row) {
        const std::size_t golden_row = setup.golden_rows[setup.ordinals[row]];
        for (std::size_t component = 0; component < 3; ++component) {
            ordered[3 * row + component] = values[3 * golden_row + component];
        }
    }
    return ordered;
}

// --- 6a3 布局用例的最小读取（零行/零棒 rank 用） ----------------------------------------------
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
                record.sphere_index[ik][row] = tokens.integer();
                for (std::size_t direction = 0; direction < 3; ++direction) {
                    record.sphere_miller[ik][3 * row + direction] = tokens.integer();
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
            record.union_columns[2 * istick + 0] = tokens.integer();
            record.union_columns[2 * istick + 1] = tokens.integer();
            record.union_lengths[istick] = tokens.size();
        }
        if (tokens.word() != "parent") {
            return false;
        }
        tokens.advance(nstick);
        while (!tokens.done() && tokens.head() == "rank") {
            tokens.word();
            const std::size_t block_ranks = tokens.size(); // 该块内 irank 条目数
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

// ============================================================================================
// 硬门 1：a5 kinetic + factorization P/C + 三项/顶层 对既有 hpsi golden（si_k 非零 k、si_gamma）
// ============================================================================================
TEST(HpsiDualLayoutTest, GoldenCrossesA5KineticAndFactorization) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"si_k", "si_gamma"}) {
        HamiltonianSetup setup;
        ASSERT_TRUE(prepare(name, cd, setup)) << name << " 的 P=" << cd.size() << " 装配失败";
        const std::size_t ng = setup.map.ngmax;
        const std::size_t nband = setup.golden.nband;
        const HamiltonianRank& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
        ASSERT_EQ(setup.projectors.size(), ng * entry.kb_rank) << name;
        ASSERT_EQ(entry.kb_rank, 8U) << name << " 金刚石 Si（l=[0,1]）2 原子 ⇒ rank 8";

        // (a) a5 产的 G+k 与 golden 的 g_shifted 逐行一致（ordinal 置换后）。
        const std::vector<double> expect_shifted = golden_shifted_rows(setup, entry.g_shifted);
        double largest_shifted = 0.0;
        ASSERT_EQ(expect_shifted.size(), setup.g_shifted.size());
        for (std::size_t index = 0; index < expect_shifted.size(); ++index) {
            largest_shifted =
                std::max(largest_shifted, std::abs(expect_shifted[index] - setup.g_shifted[index]));
        }
        EXPECT_LE(largest_shifted, GOLDEN_TOL) << name << "：a5 的 G+k 行序/数值不符";

        // (b) kinetic = |G+k|²/2（由 a5 g_shifted 独立重算）。
        double largest_kinetic = 0.0;
        for (std::size_t row = 0; row < ng; ++row) {
            const double* shifted = setup.g_shifted.data() + 3 * row;
            const double half_squared =
                0.5 * (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2]);
            largest_kinetic =
                std::max(largest_kinetic, std::abs(half_squared - setup.kinetic[row]));
        }
        EXPECT_LE(largest_kinetic, GOLDEN_TOL) << name << "：a5 kinetic 不是 |G+k|²/2";

        // (c) P/C 对 golden（P 行序 == map 本地 G 行序 == coefficients 行序）。
        const std::vector<Complex> expect_projectors =
            golden_complex_rows(setup, entry.projectors, entry.kb_rank);
        double largest_p = 0.0;
        EXPECT_LE(tolerance_ratio(setup.projectors, expect_projectors, GOLDEN_TOL, GOLDEN_FLOOR,
                                  largest_p),
                  1.0)
            << name << "：P 行序与系数行序不一致，最大绝对差 " << largest_p;
        double largest_c = 0.0;
        EXPECT_LE(tolerance_ratio(setup.coupling, entry.channel_coupling, GOLDEN_TOL, GOLDEN_FLOOR,
                                  largest_c),
                  1.0)
            << name << "：C 与 golden 不符，最大绝对差 " << largest_c;

        std::vector<Complex> overlap(entry.kb_rank);
        std::vector<Complex> projected(entry.kb_rank);
        std::vector<Complex> band_potential(ng);

        // (d) KB 项单独对 out_kb。
        std::vector<Complex> kb_term(nband * ng, Complex(0.0, 0.0));
        call_kb(cd, setup, const_span(setup.coefficients), const_span(setup.projectors),
                const_span(setup.coupling), entry.kb_rank, nband, mutable_span(kb_term),
                mutable_span(overlap), mutable_span(projected));
        double scale_kb = largest_magnitude(const_span(kb_term));
        EXPECT_GT(scale_kb, 1e-8) << name << "：KB 项近零（不可用 kb_rank=0 避开）";
        EXPECT_TRUE(std::isfinite(scale_kb)) << name;

        // (e) 顶层 Hψ 对 golden（overwrite 到 poison 上）。
        std::vector<Complex> result(nband * ng, POISON);
        call_full(cd, setup, const_span(setup.coefficients), const_span(entry.potential_grid),
                  const_span(setup.projectors), const_span(setup.coupling), entry.kb_rank, nband,
                  mutable_span(result), mutable_span(overlap), mutable_span(projected),
                  mutable_span(band_potential));
        const std::vector<Complex> expect_hpsi = golden_complex_rows(setup, entry.out_hpsi, 1);
        double largest_hpsi = 0.0;
        EXPECT_LE(tolerance_ratio(result, expect_hpsi, GOLDEN_TOL, GOLDEN_FLOOR, largest_hpsi), 1.0)
            << name << "：Hψ 对 golden 最大绝对差 " << largest_hpsi;

        // (e') 三项各自对 golden（同一次调用的输出，逐项定位任何行序/归一化偏差）。
        std::vector<Complex> kinetic_term(nband * ng, Complex(0.0, 0.0));
        call_kinetic(setup, const_span(setup.coefficients), nband, mutable_span(kinetic_term));
        std::vector<Complex> potential_term(nband * ng, Complex(0.0, 0.0));
        call_potential(cd, setup, const_span(setup.coefficients), const_span(entry.potential_grid),
                       nband, mutable_span(potential_term), mutable_span(band_potential));
        double largest_k = 0.0;
        EXPECT_LE(tolerance_ratio(kinetic_term, golden_complex_rows(setup, entry.out_kinetic, 1),
                                  GOLDEN_TOL, GOLDEN_FLOOR, largest_k),
                  1.0)
            << name << "：kinetic 项对 golden 最大绝对差 " << largest_k;
        double largest_v = 0.0;
        EXPECT_LE(tolerance_ratio(potential_term,
                                  golden_complex_rows(setup, entry.out_potential, 1), GOLDEN_TOL,
                                  GOLDEN_FLOOR, largest_v),
                  1.0)
            << name << "：V(r) 项对 golden 最大绝对差 " << largest_v;
        double largest_kb = 0.0;
        EXPECT_LE(tolerance_ratio(kb_term, golden_complex_rows(setup, entry.out_kb, 1), GOLDEN_TOL,
                                  GOLDEN_FLOOR, largest_kb),
                  1.0)
            << name << "：KB 项对 golden 最大绝对差 " << largest_kb;
        // (f) 顶层 == 手动清零 + 三项累加（同一批输入）。
        std::vector<Complex> manual(nband * ng, Complex(0.0, 0.0));
        call_kinetic(setup, const_span(setup.coefficients), nband, mutable_span(manual));
        call_potential(cd, setup, const_span(setup.coefficients), const_span(entry.potential_grid),
                       nband, mutable_span(manual), mutable_span(band_potential));
        call_kb(cd, setup, const_span(setup.coefficients), const_span(setup.projectors),
                const_span(setup.coupling), entry.kb_rank, nband, mutable_span(manual),
                mutable_span(overlap), mutable_span(projected));
        double largest_manual = 0.0;
        EXPECT_LE(tolerance_ratio(result, manual, GOLDEN_TOL, GOLDEN_FLOOR, largest_manual), 1.0)
            << name << "：顶层 hpsi 与手动三项累加不一致，最大绝对差 " << largest_manual;
        checked += 1;
    }
    EXPECT_EQ(checked, 2) << "si_k / si_gamma 两个 nk=1 用例都应对 golden 交叉";
}

// ============================================================================================
// 硬门 2：KB 行序敏感度（P 与 coefficients 同步置换 ⇒ 结果同步置换；只置换其一 ⇒ 结果改变）
// ============================================================================================
TEST(HpsiDualLayoutTest, KbRowOrderSensitivity) {
    const adm::CommunicationDomain cd;
    HamiltonianSetup setup;
    ASSERT_TRUE(prepare("si_k", cd, setup));
    const std::size_t ng = setup.map.ngmax;
    const std::size_t nband = setup.golden.nband;
    const HamiltonianRank& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
    const std::size_t rank = entry.kb_rank;
    ASSERT_GE(ng, 3U);
    std::vector<Complex> overlap(rank);
    std::vector<Complex> projected(rank);
    std::vector<Complex> baseline(nband * ng, Complex(0.0, 0.0));
    call_kb(cd, setup, const_span(setup.coefficients), const_span(setup.projectors),
            const_span(setup.coupling), rank, nband, mutable_span(baseline), mutable_span(overlap),
            mutable_span(projected));
    const double scale = largest_magnitude(const_span(baseline));
    ASSERT_GT(scale, 1e-8);

    // 行置换：本地行 target 取旧行 source = (target + 1) % ng。
    const auto source_of = [ng](std::size_t target) { return (target + 1) % ng; };

    std::vector<Complex> permuted_coefficients(setup.coefficients.size());
    for (std::size_t ib = 0; ib < nband; ++ib) {
        for (std::size_t row = 0; row < ng; ++row) {
            permuted_coefficients[ib * ng + row] = setup.coefficients[ib * ng + source_of(row)];
        }
    }
    std::vector<Complex> permuted_projectors(setup.projectors.size());
    for (std::size_t row = 0; row < ng; ++row) {
        for (std::size_t column = 0; column < rank; ++column) {
            permuted_projectors[row * rank + column] =
                setup.projectors[source_of(row) * rank + column];
        }
    }

    // 同步置换：结果同步置换（容差）。
    std::vector<Complex> synchronous(nband * ng, Complex(0.0, 0.0));
    call_kb(cd, setup, const_span(permuted_coefficients), const_span(permuted_projectors),
            const_span(setup.coupling), rank, nband, mutable_span(synchronous),
            mutable_span(overlap), mutable_span(projected));
    std::vector<Complex> expected(nband * ng, Complex(0.0, 0.0));
    for (std::size_t ib = 0; ib < nband; ++ib) {
        for (std::size_t row = 0; row < ng; ++row) {
            expected[ib * ng + row] = baseline[ib * ng + source_of(row)];
        }
    }
    double largest_symmetric = 0.0;
    EXPECT_LE(tolerance_ratio(synchronous, expected, GOLDEN_TOL, GOLDEN_FLOOR, largest_symmetric),
              1.0)
        << "同步置换 P 与系数后结果未同步置换，最大绝对差 " << largest_symmetric;

    // 只置换 P：caller 行序责任被打破 ⇒ 结果必须显著改变。
    std::vector<Complex> only_projectors(nband * ng, Complex(0.0, 0.0));
    call_kb(cd, setup, const_span(setup.coefficients), const_span(permuted_projectors),
            const_span(setup.coupling), rank, nband, mutable_span(only_projectors),
            mutable_span(overlap), mutable_span(projected));
    EXPECT_GT(largest_difference(only_projectors, baseline), COLLAPSE_RATIO * scale)
        << "只置换 P 而行序敏感度门未失败";

    // 只置换系数：同理必须改变。
    std::vector<Complex> only_coefficients(nband * ng, Complex(0.0, 0.0));
    call_kb(cd, setup, const_span(permuted_coefficients), const_span(setup.projectors),
            const_span(setup.coupling), rank, nband, mutable_span(only_coefficients),
            mutable_span(overlap), mutable_span(projected));
    EXPECT_GT(largest_difference(only_coefficients, baseline), COLLAPSE_RATIO * scale)
        << "只置换系数而行序敏感度门未失败";
}

// ============================================================================================
// 硬门 3：真实多投影子（H l=[0,0,1] 单原子 rank5 / 双原子 rank10；Si l=[0,1] rank8），
//         l>=1 通道在 G+k=0 行 P 列精确 0（不可偷换单投影子）
// ============================================================================================
TEST(HpsiDualLayoutTest, MultiProjectorHardGate) {
    ProjectorTables hydrogen;
    ASSERT_TRUE(load_projector_tables(kb_golden_path("h_multi_projector"), hydrogen));
    ASSERT_EQ(hydrogen.angular_momenta, (std::vector<int>{0, 0, 1}));
    const std::size_t full_rank = expected_rank(hydrogen.angular_momenta, hydrogen.natom);
    EXPECT_EQ(full_rank, 10U) << "H l=[0,0,1] 双原子 ⇒ rank 10（非 3）";

    std::vector<double> g_shifted{0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.4,
                                  0.0, 0.0, 0.0, 0.5, 0.2, 0.2, 0.2};
    std::vector<Complex> projectors;
    std::vector<double> coupling;
    factorization(hydrogen, std::span<const double>(hydrogen.atom_positions), g_shifted, projectors,
                  coupling);
    EXPECT_EQ(projectors.size(), 5U * full_rank);
    EXPECT_EQ(coupling.size(), full_rank * full_rank);

    // 单原子 H：rank 5；G+k=0 行的 l>=1 列精确 0（j_l(0)=0，取向无定义）。
    const std::span<const double> single_atom(hydrogen.atom_positions.data(), 3);
    const std::size_t single_rank = expected_rank(hydrogen.angular_momenta, 1);
    EXPECT_EQ(single_rank, 5U) << "H l=[0,0,1] 单原子 ⇒ rank 5";
    std::vector<Complex> single_projectors;
    std::vector<double> single_coupling;
    factorization(hydrogen, single_atom, g_shifted, single_projectors, single_coupling);
    ASSERT_EQ(single_projectors.size(), 5U * single_rank);
    for (std::size_t column = 2; column < single_rank; ++column) {
        EXPECT_EQ(single_projectors[0 * single_rank + column], Complex(0.0, 0.0))
            << "H 单原子 G+k=0 行的 l>=1 列（第 " << column << "）必须精确 0";
    }
    EXPECT_GT(std::abs(single_projectors[0 * single_rank + 0]) +
                  std::abs(single_projectors[0 * single_rank + 1]),
              0.0)
        << "l=0 通道在 G+k=0 行不得被一并清零";

    // Si 的 P 行序：G+k=0 行的 l>=1 列（2..7）精确 0，l=0 列（0,1）非零。
    const adm::CommunicationDomain cd;
    HamiltonianSetup setup;
    ASSERT_TRUE(prepare("si_gamma", cd, setup));
    const std::size_t ng = setup.map.ngmax;
    const std::size_t rank = setup.golden.ranks[static_cast<std::size_t>(cd.rank())].kb_rank;
    ASSERT_EQ(rank, 8U);
    std::size_t zero_row = ng;
    for (std::size_t row = 0; row < ng; ++row) {
        const double* shifted = setup.g_shifted.data() + 3 * row;
        if (shifted[0] == 0.0 && shifted[1] == 0.0 && shifted[2] == 0.0) {
            zero_row = row;
        }
    }
    if (zero_row < ng) {
        for (std::size_t column = 2; column < rank; ++column) {
            EXPECT_EQ(setup.projectors[zero_row * rank + column], Complex(0.0, 0.0))
                << "Si 的 G+k=0 行 l>=1 列（第 " << column << "）必须精确 0";
        }
        EXPECT_GT(std::abs(setup.projectors[zero_row * rank + 0]) +
                      std::abs(setup.projectors[zero_row * rank + 1]),
                  0.0);
    } else {
        // 若本 rank 不持 G=0 行，则由持它的 rank 断言；P1 下必然覆盖。
        if (cd.size() == 1) {
            GTEST_FAIL() << "P=1 的 Γ 球必须包含 G+k=0 行";
        }
    }
}

// ============================================================================================
// 硬门 4：零行 / 零棒 rank 仍逐带进集合（becp 全归约不死锁）；零 G rank 的 KB 秩非零
// ============================================================================================
TEST(HpsiDualLayoutTest, ZeroRowAndZeroStickRanksEnterCollectiveCalls) {
    const adm::CommunicationDomain cd;
    std::vector<LayoutCase> records;
    ASSERT_TRUE(read_layout_cases(records));
    const LayoutCase* small = find_layout_case(records, "sparse_shift");
    ASSERT_NE(small, nullptr);
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    ASSERT_LE(nrank, small->ngrid[2]);

    Layout layout;
    layout.ngrid_x = small->ngrid[0];
    layout.ngrid_y = small->ngrid[1];
    layout.ngrid_z = small->ngrid[2];
    layout.stick_len = small->union_lengths;
    layout.stick_columns = small->union_columns;
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));

    Sphere sphere;
    sphere.flat = small->sphere_index[0];
    sphere.miller = small->sphere_miller[0];
    adm::PlanewaveParallelMapping map;
    ASSERT_TRUE(make_local_mapping(sphere, layout, part, map));

    std::vector<double> g_shifted(3 * map.ngmax, 0.0);
    std::vector<double> kinetic(map.ngmax, 0.0);
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        for (std::size_t component = 0; component < 3; ++component) {
            g_shifted[3 * row + component] = 0.7 * map.g_miller_index[3 * row + component];
        }
        const double* shifted = g_shifted.data() + 3 * row;
        kinetic[row] =
            0.5 * (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2]);
    }

    const std::size_t kb_rank = 5;
    std::vector<Complex> projectors(map.ngmax * kb_rank, Complex(0.0, 0.0));
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        for (std::size_t column = 0; column < kb_rank; ++column) {
            projectors[row * kb_rank + column] = Complex(std::sin(0.3 * (row + 1) * (column + 1)),
                                                         std::cos(0.2 * (row + 2) * (column + 1)));
        }
    }
    std::vector<double> coupling(kb_rank * kb_rank, 0.0);
    for (std::size_t row = 0; row < kb_rank; ++row) {
        for (std::size_t column = row; column < kb_rank; ++column) {
            const double value = 0.05 / (1 + row + column);
            coupling[row * kb_rank + column] = value;
            coupling[column * kb_rank + row] = value;
        }
    }

    const std::size_t nband = 2;
    std::vector<Complex> coefficients(nband * map.ngmax, Complex(0.0, 0.0));
    for (std::size_t index = 0; index < coefficients.size(); ++index) {
        coefficients[index] = Complex(std::cos(0.11 * (index + 1)), std::sin(0.07 * (index + 2)));
    }

    // 常势 V(r)=c ⇒ 势项 = c·ψ（解析），足以钉集合参与而非数值。
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    std::vector<Complex> potential(npt_loc, Complex(0.25, 0.0));
    std::vector<Complex> result(nband * map.ngmax, Complex(0.0, 0.0));
    std::vector<Complex> overlap(kb_rank);
    std::vector<Complex> projected(kb_rank);
    std::vector<Complex> band_potential(map.ngmax);
    Workspace work(layout, part);
    const std::vector<std::span<const double>> coupling_blocks{const_span(coupling)};
    const std::vector<std::size_t> coupling_offsets{0U, kb_rank};
    adm::hpsi(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z, column_span(layout),
              const_span(coefficients), nband, const_span(kinetic), const_span(potential),
              const_span(projectors), kb_rank, coupling_blocks, coupling_offsets, 17.5,
              mutable_span(result), work.slab_work, work.stick_work, work.send_buf, work.recv_buf,
              work.plans, work.validate_taken, work.validate_locals, work.validate_counts,
              mutable_span(band_potential), mutable_span(overlap), mutable_span(projected));

    for (const Complex& value : result) {
        ASSERT_TRUE(std::isfinite(value.real()) && std::isfinite(value.imag()));
    }

    const std::size_t local_zero_stick = part.ns_local == 0 ? 1U : 0U;
    const std::size_t local_zero_row = (part.ns_local > 0 && map.ngmax == 0) ? 1U : 0U;
    std::size_t global_zero_stick = 0;
    std::size_t global_zero_row = 0;
    adm::allreduce(cd, &local_zero_stick, &global_zero_stick, 1);
    adm::allreduce(cd, &local_zero_row, &global_zero_row, 1);
    if (nrank >= 4) {
        EXPECT_GT(global_zero_stick, 0U) << "sparse_shift（3 棒，P4）必须有零棒 rank";
        EXPECT_GT(global_zero_row, 0U) << "sparse_shift ik=0 必须有零行 rank（ns_local>0, ng=0）";
    }
    // 零 G rank 的 KB 秩非零：kb_rank=5 的归约在所有 rank 一起完成（未死锁即通过）。
    EXPECT_EQ(kb_rank, 5U);
    EXPECT_TRUE(std::isfinite(overlap.front().real()));
}

// ============================================================================================
// 硬门 5：poison scratch 不影响结果；输出尾哨兵不被写；nband==0 安全
// ============================================================================================
TEST(HpsiDualLayoutTest, PoisonScratchTailSentinelAndEmptyBands) {
    const adm::CommunicationDomain cd;
    HamiltonianSetup setup;
    ASSERT_TRUE(prepare("si_gamma", cd, setup));
    const std::size_t ng = setup.map.ngmax;
    const std::size_t nband = setup.golden.nband;
    const HamiltonianRank& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
    const std::size_t rank = entry.kb_rank;
    std::vector<Complex> overlap(rank);
    std::vector<Complex> projected(rank);
    std::vector<Complex> band_potential(ng);

    const auto evaluate = [&](std::span<Complex> output) {
        call_full(cd, setup, const_span(setup.coefficients), const_span(entry.potential_grid),
                  const_span(setup.projectors), const_span(setup.coupling), rank, nband, output,
                  mutable_span(overlap), mutable_span(projected), mutable_span(band_potential));
    };

    std::vector<Complex> clean(nband * ng, Complex(0.0, 0.0));
    evaluate(mutable_span(clean));

    // scratch 全部写成 poison：结果必须逐位不变。
    poison(setup.work->slab_work);
    poison(setup.work->stick_work);
    poison(setup.work->send_buf);
    poison(setup.work->recv_buf);
    std::vector<Complex> after_poison(nband * ng, Complex(0.0, 0.0));
    evaluate(mutable_span(after_poison));
    EXPECT_EQ(largest_difference(after_poison, clean), 0.0)
        << "poison 过的 FFT scratch 影响了结果（应被内核完全覆盖）";

    // 尾哨兵：输出 span 之外不得被写。
    std::vector<Complex> guarded(nband * ng + 2, Complex(-42.0, 7.5));
    const std::span<Complex> body(guarded.data(), nband * ng);
    evaluate(body);
    EXPECT_EQ(guarded[nband * ng], Complex(-42.0, 7.5)) << "输出尾哨兵被越界写";
    EXPECT_EQ(guarded[nband * ng + 1], Complex(-42.0, 7.5)) << "输出尾哨兵被越界写";

    // nband==0：三项与顶层都同时不进入集合操作（各 rank 安全返回）。
    const std::span<Complex> empty_complex{};
    const std::span<double> empty_real{};
    adm::hpsi(cd, setup.part, setup.map, setup.layout.ngrid_x, setup.layout.ngrid_y,
              setup.layout.ngrid_z, column_span(setup.layout), empty_complex, 0, empty_real,
              const_span(entry.potential_grid), empty_complex, 0,
              std::span<const std::span<const double>>{}, std::span<const std::size_t>{},
              setup.golden.volume, empty_complex, setup.work->slab_work, setup.work->stick_work,
              setup.work->send_buf, setup.work->recv_buf, setup.work->plans,
              setup.work->validate_taken, setup.work->validate_locals, setup.work->validate_counts,
              empty_complex, empty_complex, empty_complex);
    adm::hpsi_kinetic(empty_complex, empty_real, 0, empty_complex);
    adm::hpsi_kb(cd, empty_complex, 0, empty_complex, 0, std::span<const std::span<const double>>{},
                 std::span<const std::size_t>{}, setup.golden.volume, empty_complex, empty_complex,
                 empty_complex);
    SUCCEED();
}

// ============================================================================================
// 反例：band_potential scratch < ng ⇒ 断言拒（单进程 death test，仿既有先例）
// ============================================================================================
TEST(HpsiDualLayoutTest, RejectsShortBandScratch) {
    const adm::CommunicationDomain cd;
    HamiltonianSetup setup;
    ASSERT_TRUE(prepare("si_k", cd, setup));
    const std::size_t ng = setup.map.ngmax;
    const HamiltonianRank& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
    ASSERT_GT(ng, 1U);
    std::vector<Complex> result(setup.coefficients.size(), Complex(0.0, 0.0));
    std::vector<Complex> short_scratch(ng - 1);
    EXPECT_DEATH(call_potential(cd, setup, const_span(setup.coefficients),
                                const_span(entry.potential_grid), setup.golden.nband,
                                mutable_span(result), mutable_span(short_scratch)),
                 "");
}

} // namespace
