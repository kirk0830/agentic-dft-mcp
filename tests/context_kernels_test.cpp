#include <algorithm>
#include <array>
#include <atomic>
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
#include <new>
#include <span>
#include <string>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/core/buffer.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/kb.h"
#include "adm/scf/linear_algebra.h"
#include "adm/scf/matrixfree.h"
#include "adm/scf/potential.h"
#include "adm/scf/rayleigh_ritz.h"

#include "allocation_probe.h"
#include "kb_projection_support.h"

// wave-3/16a-7-T3a：本征求解热点栈（davidson/hpsi/RR）绑定到 T2 驻留 scope。
// 本文件钉住：①包装与手工提取访问器直调 free-chain 逐位一致；②端到端 evals/psi 对 Python
// 矩阵自由参考（golden 由 numpy 稠密参考产出）容差；③热路径分配不超 free-chain 基线；
// ④wfc ping-pong 不别名 / 未 OK 不交换 / accept 纯奇偶交换；⑤prepare 守卫；⑥per-k cache
// 行选择正确。**暖启动编排（hpsi→RR→残差判定→accept/eigensolve）在本测试内模拟 Python
// 编排**（T4 才 pybind 暴露原语，故当前只能 C++ 测试侧编排同一流程）。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 对 Python 参考的本征值容差（MPI 求和序 + 矩阵自由 vs 稠密路径差）。
constexpr double EIGEN_TOL = 1e-10;
//: 近零分量的绝对地板。
constexpr double EIGEN_FLOOR = 1e-12;
//: 本征矢绝对地板（davidson 停机判据是 |Δε|，矢量精度 ~ sqrt(Δε/gap)）。
constexpr double PSI_FLOOR = 1e-5;

template <typename Runner>
std::size_t count_allocations(Runner&& runner) {
    AllocationProbe probe;
    runner();
    return probe.count();
}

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
    const std::string& head() {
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
    std::vector<double> real_list(std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = real();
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
    std::vector<std::size_t> size_list(std::size_t count) {
        std::vector<std::size_t> values(count);
        for (std::size_t& value : values) {
            value = size();
        }
        return values;
    }
    std::vector<Complex> complex_list(std::size_t count) {
        std::vector<Complex> values(count);
        for (Complex& value : values) {
            // 逐个取：Complex(real(), real()) 的两个实参求值顺序未指定，会读出
            // real_part/imaginary_part 互换。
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

// --- numpy 本征 golden（tools/gen_matrixfree_golden.py，Python 参考）------------------------
struct Golden {
    std::string name;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t ng_global = 0;
    std::size_t nband = 0;
    double cutoff = 0.0;
    double volume = 0.0;
    std::array<double, 3> k_cart{};
    double potential_offset = 0.0;
    double potential_amplitude = 0.0;
    std::array<double, 9> cell{};
    std::string projector_source;
    std::vector<Int> sphere_flat;   // [ng] 全局 flat 网格下标（升序）
    std::vector<Int> sphere_miller; // [3*ng] 有符号 Miller 三元组
    std::vector<std::size_t> psi_init_index;
    std::vector<double> evals;
    std::vector<Complex> psi; // [nband*ng] 全局球内行序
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
                key == "hermitian_error") {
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
            } else if (key == "cutoff") {
                golden.cutoff = tokens.real();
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
                std::fprintf(stderr, "context_kernels_test: 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "context_kernels_test: golden 解析异常 %s\n", error.what());
        return false;
    }
    return golden.sphere_flat.size() == golden.ng_global &&
           golden.sphere_miller.size() == 3 * golden.ng_global &&
           golden.psi_init_index.size() == golden.nband && golden.evals.size() == golden.nband &&
           golden.psi.size() == golden.nband * golden.ng_global &&
           std::is_sorted(golden.sphere_flat.begin(), golden.sphere_flat.end());
}

// --- 既有 KB golden：UPF 派生的真实多投影子表 ------------------------------------------------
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
                tokens.advance(9);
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
                std::fprintf(stderr, "context_kernels_test: KB golden 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "context_kernels_test: KB golden 解析异常 %s\n", error.what());
        return false;
    }
    return !tables.angular_momenta.empty() &&
           tables.grid_radius.size() == tables.grid_weights.size();
}

//: 测试侧独立推 rank = natom·Σ_l channel_projectors_l·(2l+1)（真名 kb_column_rank 的对照）。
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

// --- 几何 ------------------------------------------------------------------------------------
struct Geometry {
    std::vector<double> lattice;
    double cutoff = 0.0;
    std::vector<double> k_cart;
};

std::span<const double, 9> reciprocal9(const adm::CpuCalculationContext& scope) {
    return std::span<const double, 9>(scope.reciprocal().data(), 9U);
}

std::span<Complex> buffer_span(adm::Buffer<Complex>& buffer) {
    return std::span<Complex>(buffer.data(), buffer.size());
}

adm::DenseMatrix buffer_prefix(adm::Buffer<Complex>& buffer, std::size_t rows, std::size_t cols) {
    return adm::DenseMatrix(rows, cols, cols, std::span<Complex>(buffer.data(), rows * cols));
}

// --- 已建核填 cache（B1 可选原语：T3a 测试侧用它们填 scope cache 验包装消费） -----------------
void fill_kinetic_shifted(adm::CpuCalculationContext& scope, std::span<const double> k_cart) {
    std::vector<double> g_squared;
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        g_squared.assign(scope.kinetic(ik).size(), 0.0);
        adm::calc_k_shifted_kinetic(scope.map_wave(ik), reciprocal9(scope),
                                    k_cart.subspan(3U * ik, 3U), scope.g_shifted(ik), g_squared,
                                    scope.kinetic(ik));
    }
}

void fill_kb_golden(adm::CpuCalculationContext& scope, const Tables& tables) {
    // 生产路径：驻留侧 pwproj 算 P + 列序置换写 kb_p；C 由测试侧 δ_ab·D_ij 块组装填 kb_c。
    const std::size_t natom = tables.natom;
    const std::size_t nmesh = tables.grid_radius.size();
    const std::vector<std::span<const int>> angular_views = {tables.angular_momenta};
    const std::vector<std::size_t> radial_sizes = {nmesh};
    const std::vector<std::uint8_t> presence = {0};
    scope.prepare_forces(natom, angular_views, radial_sizes, presence, {}, 4.0);
    std::copy(tables.atom_positions.begin(), tables.atom_positions.end(),
              scope.positions().begin());

    const adm_test::KbChannels channels = adm_test::make_kb_channels(tables.angular_momenta);
    const std::vector<std::span<const int>> angular_channels = {
        std::span<const int>(channels.angular)};
    const std::vector<std::span<const int>> radial_indices = {
        std::span<const int>(channels.radial_index)};
    scope.prepare_pwproj(natom, angular_channels, radial_indices, radial_sizes);
    std::span<double> pwproj_radial = scope.pwproj_radial(0);
    for (std::size_t channel = 0; channel < channels.angular.size(); ++channel) {
        const std::size_t projector = channels.projector[channel];
        for (std::size_t index = 0; index < nmesh; ++index) {
            pwproj_radial[channel * nmesh + index] = tables.beta_radial[projector * nmesh + index];
        }
    }
    std::copy(tables.grid_radius.begin(), tables.grid_radius.end(),
              scope.pwproj_grid_radius(0).begin());
    std::copy(tables.grid_weights.begin(), tables.grid_weights.end(),
              scope.pwproj_grid_weights(0).begin());
    std::vector<std::size_t> atoms(natom);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        atoms[atom] = atom;
    }
    scope.prepare_kb_from_pwproj(
        adm_test::build_kb_columns(tables.angular_momenta, atoms, 0U, natom));
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        adm::context_kb_from_pwproj(scope, ik);
    }

    const adm_test::KbSpeciesInput input{tables.beta_radial,        tables.angular_momenta,
                                         tables.projector_coupling, tables.grid_radius,
                                         tables.grid_weights,       atoms};
    const std::vector<double> coupling =
        adm_test::build_kb_coupling(std::span<const adm_test::KbSpeciesInput>(&input, 1));
    // 25e-3b：全矩阵适配器已删 ⇒ 单物种块（= 全矩阵）直接走 push_kb_c_block。
    scope.push_kb_c_block(0, coupling);
}

//: 合成 per-k cache（非物理，只为验证包装消费正确行；真生产填充归 Python 原语）。
void fill_synthetic_kb(adm::CpuCalculationContext& scope) {
    const std::size_t rank = scope.kb_rank();
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        std::span<Complex> projectors = scope.kb_p(ik);
        const std::size_t ng = scope.map_wave(ik).ngmax;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            for (std::size_t is = 0; is < rank; ++is) {
                const double phase =
                    0.11 * static_cast<double>(ig) + 0.37 * static_cast<double>(is);
                projectors[ig * rank + is] =
                    Complex(std::cos(phase) + 0.1 * static_cast<double>(ik),
                            std::sin(phase) - 0.05 * static_cast<double>(ik));
            }
        }
        // C 是 k 无关的逐物种块（此处单块 = rank×rank 实对称阵；单一权威存储）。
        std::span<double> coupling = scope.kb_c_block(0);
        for (std::size_t is = 0; is < rank; ++is) {
            for (std::size_t it = 0; it < rank; ++it) {
                coupling[is * rank + it] = is == it ? 0.5 + 0.05 * static_cast<double>(is)
                                                    : 0.01 * std::cos(static_cast<double>(is + it));
            }
        }
    }
}

//: 解析势 V(r) = v0 + 2·v1·Σ_i cos(2π x_i/n_i)（与 matrixfree golden 同源）。
void fill_potential(adm::CpuCalculationContext& scope, double offset, double amplitude) {
    constexpr double FULL_TURN = 6.283185307179586476925286766559;
    const adm::FftGridRankPartition& part = scope.partition_density();
    std::span<Complex> potential = scope.potential_grid();
    const std::size_t ngrid[3] = {scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z()};
    const std::size_t first_plane = part.plane_start[part.irank];
    for (std::size_t plane = 0; plane < part.nplane_local; ++plane) {
        const double term_plane = std::cos(FULL_TURN * static_cast<double>(first_plane + plane) /
                                           static_cast<double>(ngrid[2]));
        for (std::size_t row = 0; row < ngrid[1]; ++row) {
            const double term_row =
                std::cos(FULL_TURN * static_cast<double>(row) / static_cast<double>(ngrid[1]));
            for (std::size_t column = 0; column < ngrid[0]; ++column) {
                const double term_column = std::cos(FULL_TURN * static_cast<double>(column) /
                                                    static_cast<double>(ngrid[0]));
                potential[(plane * ngrid[1] + row) * ngrid[0] + column] =
                    Complex(offset + 2.0 * amplitude * (term_column + term_row + term_plane), 0.0);
            }
        }
    }
}

//: 首代初猜（镜像 _calc_initial_guess：最低 kinetic 的 nband 个本地行取单位矢）。
void write_initial_guess(adm::CpuCalculationContext& scope, std::size_t ik, std::size_t nband) {
    std::span<Complex> front = scope.wfc(ik);
    std::fill_n(front.data(), front.size(), Complex(0.0, 0.0));
    std::span<double> kinetic = scope.kinetic(ik);
    std::vector<std::size_t> order(kinetic.size());
    for (std::size_t ig = 0; ig < order.size(); ++ig) {
        order[ig] = ig;
    }
    const std::size_t ng = kinetic.size();
    std::stable_sort(order.begin(), order.end(), [&kinetic](std::size_t left, std::size_t right) {
        return kinetic[left] < kinetic[right];
    });
    const std::size_t picks = std::min(nband, ng);
    for (std::size_t band = 0; band < picks; ++band) {
        front[band * ng + order[band]] = Complex(1.0, 0.0);
    }
}

//: golden 本征矢 → wfc front（行序经 g_index_glb 映到 golden 全局序）。
std::vector<std::size_t> row_ordinals(const adm::PlanewaveParallelMapping& map,
                                      const Golden& golden) {
    std::vector<std::size_t> ordinals(map.ngmax, 0U);
    for (std::size_t row = 0; row < map.ngmax; ++row) {
        const auto found = std::lower_bound(golden.sphere_flat.begin(), golden.sphere_flat.end(),
                                            map.g_index_glb[row]);
        // 缺行不在这里断言（本函数不能返回 void）；G2 的参照映射对照负责钉死一致性。
        if (found != golden.sphere_flat.end() && *found == map.g_index_glb[row]) {
            ordinals[row] = static_cast<std::size_t>(found - golden.sphere_flat.begin());
        }
    }
    return ordinals;
}

void write_golden_psi(adm::CpuCalculationContext& scope, std::size_t ik, const Golden& golden,
                      const std::vector<std::size_t>& ordinals) {
    std::span<Complex> front = scope.wfc(ik);
    const std::size_t ng = scope.map_wave(ik).ngmax;
    for (std::size_t band = 0; band < golden.nband; ++band) {
        for (std::size_t row = 0; row < ng; ++row) {
            front[band * ng + row] = golden.psi[band * golden.ng_global + ordinals[row]];
        }
    }
}

// --- 子空间小矩阵（caller-owned，nband² 小量） ------------------------------------------------
struct Subspace {
    Subspace(std::size_t nband, std::size_t ng)
        : vcc(nband, nband), hcc(nband, nband), scc(nband, nband), subspace_product(nband, nband),
          evecs_all(nband, nband), evals_all(nband, 0.0),
          work(adm::diagonalize_work_size(nband), Complex(0.0, 0.0)),
          real_work(adm::diagonalize_real_work_size(nband), 0.0) {
        (void)ng;
    }
    adm::DenseMatrix vcc;
    adm::DenseMatrix hcc;
    adm::DenseMatrix scc;
    adm::DenseMatrix subspace_product;
    adm::DenseMatrix evecs_all;
    std::vector<double> evals_all;
    std::vector<Complex> work;
    std::vector<double> real_work;
};

//: 暖启动判据的公共算式：min_band ‖P⁻¹(Hψ − εψ)‖（Python `_calc_rayleigh_ritz_once` 同口径）。
double residual_norm(adm::CpuCalculationContext& scope, std::size_t ik, std::size_t nband,
                     std::span<const Complex> vectors, std::span<const Complex> applied) {
    const std::size_t ng = scope.map_wave(ik).ngmax;
    std::span<const double> evals = scope.evals(ik);
    std::vector<double> preconditioner(ng, 0.0);
    (void)adm::teter_preconditioner(scope.kinetic(ik), preconditioner);
    std::vector<double> local(nband, 0.0);
    std::vector<double> global(nband, 0.0);
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const Complex residual =
                (applied[band * ng + ig] - evals[band] * vectors[band * ng + ig]) /
                preconditioner[ig];
            local[band] += std::norm(residual);
        }
    }
    adm::allreduce(scope.comm(), local.data(), global.data(), nband);
    double smallest = std::numeric_limits<double>::infinity();
    for (std::size_t band = 0; band < nband; ++band) {
        smallest = std::min(smallest, std::sqrt(global[band]));
    }
    return smallest;
}

//: RR 旋转后的候选（wfc_back / hpsi_rotated 驻留缓冲）上的判据值。
double guarded_residual_norm(adm::CpuCalculationContext& scope, std::size_t ik, std::size_t nband) {
    const std::size_t ng = scope.map_wave(ik).ngmax;
    const adm::Buffer<Complex>& rotated_buffer = scope.hpsi_rotated();
    return residual_norm(scope, ik, nband, scope.wfc_back(ik),
                         std::span<const Complex>(rotated_buffer.data(), nband * ng));
}

// --- 相位鲁棒本征矢对照（同一物理矢量，相位是本征求解的自由度） --------------------------------
std::vector<Complex> global_phases(const adm::CommunicationDomain& cd,
                                   std::span<const Complex> computed, std::size_t nband,
                                   std::size_t ng, const Golden& golden,
                                   const std::vector<std::size_t>& ordinals) {
    std::vector<Complex> local(nband, Complex(0.0, 0.0));
    std::vector<Complex> global(nband, Complex(0.0, 0.0));
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t column = 0; column < ng; ++column) {
            const Complex expected = golden.psi[band * golden.ng_global + ordinals[column]];
            local[band] += std::conj(expected) * computed[band * ng + column];
        }
    }
    adm::allreduce(cd, local.data(), global.data(), nband);
    for (std::size_t band = 0; band < nband; ++band) {
        const double magnitude = std::abs(global[band]);
        global[band] = magnitude > 0.0 ? global[band] / magnitude : Complex(1.0, 0.0);
    }
    return global;
}

double psi_deviation(std::span<const Complex> computed, std::size_t nband, std::size_t ng,
                     const Golden& golden, const std::vector<std::size_t>& ordinals,
                     std::span<const Complex> phases) {
    double largest = 0.0;
    for (std::size_t band = 0; band < nband; ++band) {
        const Complex scale = std::conj(phases[band]);
        for (std::size_t row = 0; row < ng; ++row) {
            const Complex value = computed[band * ng + row] * scale;
            const Complex expected = golden.psi[band * golden.ng_global + ordinals[row]];
            largest = std::max(largest, std::abs(value - expected));
        }
    }
    return largest;
}

//: 包装 vs free-chain：手工从访问器提取参数直调 hpsi/davidson（不经过包装）。
struct FreeChain {
    FreeChain(adm::CpuCalculationContext& scope, std::size_t ik)
        : map(scope.map_wave(ik)), ng(map.ngmax), nband(scope.nband()),
          nbase_x(scope.expansion_factor() * scope.nband()) {}

    adm::DavidsonApplier applier(adm::CpuCalculationContext& scope, std::size_t ik) {
        return adm::make_hpsi_applier(
            scope.comm(), scope.partition_wave(), scope.map_wave(ik), scope.ngrid_x(),
            scope.ngrid_y(), scope.ngrid_z(), scope.stick_columns_wave(), scope.kinetic(ik),
            scope.potential_grid(), scope.kb_p(ik), scope.kb_rank(), scope.kb_c_block_views(),
            scope.kb_c_block_offsets(), scope.volume(), scope.slab_work(), scope.stick_work_wave(),
            scope.send_buf(), scope.recv_buf(), scope.plans_wave(), scope.validate_taken_wave(),
            scope.validate_locals_wave(), scope.validate_counts_wave(),
            buffer_span(scope.band_potential()), buffer_span(scope.kb_overlap()),
            buffer_span(scope.kb_projected()));
    }

    void hpsi_direct(adm::CpuCalculationContext& scope, std::size_t ik,
                     std::span<const Complex> coefficients, std::size_t band_count,
                     std::span<Complex> result) {
        adm::hpsi(scope.comm(), scope.partition_wave(), scope.map_wave(ik), scope.ngrid_x(),
                  scope.ngrid_y(), scope.ngrid_z(), scope.stick_columns_wave(), coefficients,
                  band_count, scope.kinetic(ik), scope.potential_grid(), scope.kb_p(ik),
                  scope.kb_rank(), scope.kb_c_block_views(), scope.kb_c_block_offsets(),
                  scope.volume(), result, scope.slab_work(), scope.stick_work_wave(),
                  scope.send_buf(), scope.recv_buf(), scope.plans_wave(),
                  scope.validate_taken_wave(), scope.validate_locals_wave(),
                  scope.validate_counts_wave(), buffer_span(scope.band_potential()),
                  buffer_span(scope.kb_overlap()), buffer_span(scope.kb_projected()));
    }

    const adm::PlanewaveParallelMapping& map;
    std::size_t ng = 0;
    std::size_t nband = 0;
    std::size_t nbase_x = 0;
};

} // namespace

// ============================================================================================
// 合成注入用例（cache 由测试侧用既有核填；生产填充归 Python 原语，见卡）
// ============================================================================================
namespace {

struct SyntheticCase {
    std::vector<double> lattice;
    std::vector<double> k_cart;
    std::vector<int> angular_momenta;
    std::size_t natom = 0;
    double cutoff = 0.0;
    double potential_offset = 0.0;
    double potential_amplitude = 0.0;
};

//: 与 h_cubic golden 同几何（9³ 网格、27 个平面波、非 Γ k），故 3 带子空间远小于全 PW 空间。
SyntheticCase synthetic_case() {
    SyntheticCase scenario;
    scenario.lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    scenario.cutoff = 1.0;
    scenario.k_cart = {0.31, -0.47, 0.23};
    scenario.angular_momenta = {0, 0, 1};
    scenario.natom = 2;
    scenario.potential_offset = 0.25;
    scenario.potential_amplitude = 0.05;
    return scenario;
}

void prepare_scope(adm::CpuCalculationContext& scope, const SyntheticCase& scenario,
                   std::size_t nband, std::size_t expansion_factor) {
    scope.init(1);
    scope.setup(scenario.lattice, scenario.cutoff, scenario.k_cart);
    scope.prepare_eigensolve(nband, expansion_factor);
    scope.prepare_kb(scenario.angular_momenta, scenario.natom);
}

void fill_synthetic_case(adm::CpuCalculationContext& scope, const SyntheticCase& scenario) {
    fill_kinetic_shifted(scope, scenario.k_cart);
    fill_synthetic_kb(scope);
    fill_potential(scope, scenario.potential_offset, scenario.potential_amplitude);
}

void write_pattern(adm::CpuCalculationContext& scope, std::size_t ik, std::size_t nband) {
    std::span<Complex> front = scope.wfc(ik);
    for (std::size_t index = 0; index < nband * scope.map_wave(ik).ngmax; ++index) {
        front[index] = Complex(std::cos(0.13 * static_cast<double>(index) + 0.3),
                               std::sin(0.07 * static_cast<double>(index) + 0.9));
    }
}

struct Comparison {
    std::size_t mismatches = 0;
    double largest = 0.0;
};

//: 逐位对照（mismatches 统计不等元素；largest 记最大绝对差，用于"必须改变"的反向断言）。
Comparison compare_spans(std::span<const Complex> left, std::span<const Complex> right) {
    Comparison comparison;
    if (left.size() != right.size()) {
        comparison.mismatches = left.size() + right.size() + 1;
        comparison.largest = std::numeric_limits<double>::infinity();
        return comparison;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (left[index] != right[index]) {
            ++comparison.mismatches;
        }
        comparison.largest = std::max(comparison.largest, std::abs(left[index] - right[index]));
    }
    return comparison;
}

//: 实数 span 的逐位对照（kinetic/g_shifted 为实数列）。
Comparison compare_reals(std::span<const double> left, std::span<const double> right) {
    Comparison comparison;
    if (left.size() != right.size()) {
        comparison.mismatches = left.size() + right.size() + 1;
        comparison.largest = std::numeric_limits<double>::infinity();
        return comparison;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (left[index] != right[index]) {
            ++comparison.mismatches;
        }
        comparison.largest = std::max(comparison.largest, std::abs(left[index] - right[index]));
    }
    return comparison;
}

void expect_psi_close(std::span<const Complex> computed, std::size_t nband, std::size_t ng,
                      const Golden& golden, const std::vector<std::size_t>& ordinals,
                      const adm::CommunicationDomain& cd, const char* label) {
    const std::vector<Complex> phases = global_phases(cd, computed, nband, ng, golden, ordinals);
    const double largest = psi_deviation(computed, nband, ng, golden, ordinals, phases);
    EXPECT_LE(largest, PSI_FLOOR) << label << " psi 最大绝对偏差 " << largest;
}

} // namespace

// ============================================================================================
// G1：包装 vs 手工自由链（同输入的 davidson / hpsi / rayleigh_ritz 逐位相等）
// ============================================================================================
TEST(ContextKernels, WrapperMatchesFreeChain) {
    const SyntheticCase scenario = synthetic_case();
    constexpr std::size_t NBAND = 3;
    constexpr std::size_t EXPANSION_FACTOR = 2;
    const std::size_t nbase_x = EXPANSION_FACTOR * NBAND;

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    ASSERT_TRUE(scope.eigensolve_ready());
    ASSERT_TRUE(scope.kb_ready());
    EXPECT_EQ(scope.nband(), NBAND);
    EXPECT_EQ(scope.expansion_factor(), EXPANSION_FACTOR);
    EXPECT_EQ(scope.kb_rank(), expected_rank(scenario.angular_momenta, scenario.natom));
    fill_synthetic_case(scope, scenario);

    const std::size_t ik = 0;
    const std::size_t ng = scope.map_wave(ik).ngmax;
    ASSERT_GT(ng, 0U) << "本 rank 无本地行（P=" << scope.comm().size() << "）";
    FreeChain chain(scope, ik);
    ASSERT_EQ(chain.ng, ng);
    ASSERT_EQ(chain.nbase_x, nbase_x);

    // ① davidson：包装（驻留工作区 + ping-pong）vs 自由链（caller 工作区）
    write_initial_guess(scope, ik, NBAND);
    std::array<bool, 8> wrapper_converged{};
    std::array<double, 8> wrapper_residual{};
    std::size_t wrapper_niter = 0;
    const adm::DavidsonStatus wrapper_status = adm::context_eigensolve(
        scope, ik, NBAND, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE, 200, EXPANSION_FACTOR, 0,
        std::span<bool>(wrapper_converged.data(), NBAND),
        std::span<double>(wrapper_residual.data(), NBAND), wrapper_niter);
    ASSERT_EQ(wrapper_status, adm::DavidsonStatus::OK);
    const std::vector<double> wrapper_evals(scope.evals(ik).begin(), scope.evals(ik).end());
    const std::vector<Complex> wrapper_psi(scope.wfc(ik).begin(), scope.wfc(ik).end());

    write_initial_guess(scope, ik, NBAND);
    adm::DenseMatrix psi(nbase_x, ng);
    adm::DenseMatrix hpsi(nbase_x, ng);
    adm::DenseMatrix spsi(0, 0);
    adm::DenseMatrix correction(NBAND, ng);
    adm::DenseMatrix psi_rotated(NBAND, ng);
    adm::DenseMatrix hpsi_rotated(NBAND, ng);
    adm::DenseMatrix spsi_rotated(0, 0);
    std::vector<double> chain_evals(NBAND, 0.0);
    std::array<bool, 8> chain_converged{};
    std::array<double, 8> chain_residual{};
    std::size_t chain_niter = 0;
    std::vector<Complex> chain_davidson_workspace(adm::davidson_work_size(nbase_x, NBAND));
    std::vector<double> chain_real(adm::davidson_real_work_size(ng, nbase_x, NBAND));
    const adm::DenseMatrix psi_init(NBAND, ng, ng, scope.wfc(ik));
    const adm::DavidsonApplier chain_applier = chain.applier(scope, ik);
    const adm::DavidsonApplier chain_overlap;
    ASSERT_EQ(adm::davidson(scope.comm(), chain_applier, chain_overlap, psi_init, NBAND,
                            scope.kinetic(ik), 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE, 200,
                            EXPANSION_FACTOR, 0, psi, hpsi, spsi, correction, psi_rotated,
                            hpsi_rotated, spsi_rotated, chain_evals,
                            std::span<bool>(chain_converged.data(), NBAND),
                            std::span<double>(chain_residual.data(), NBAND), chain_niter,
                            chain_davidson_workspace, chain_real),
              adm::DavidsonStatus::OK);
    EXPECT_EQ(wrapper_niter, chain_niter) << "包装与自由链迭代轮数不同";
    for (std::size_t band = 0; band < NBAND; ++band) {
        EXPECT_EQ(wrapper_converged[band], chain_converged[band]) << "band " << band;
        EXPECT_EQ(wrapper_evals[band], chain_evals[band])
            << "band " << band << " 包装 eval=" << wrapper_evals[band]
            << " 自由链 eval=" << chain_evals[band];
        EXPECT_EQ(wrapper_residual[band], chain_residual[band]) << "band " << band;
    }
    EXPECT_EQ(compare_spans(wrapper_psi, std::span<const Complex>(psi_rotated.data(), NBAND * ng))
                  .mismatches,
              0U)
        << "包装 psi_rotated 与自由链不逐位相等";

    // ② hpsi：包装（驻留 scratch）vs 顶层 hpsi 直调
    std::vector<Complex> coefficients(NBAND * ng, Complex(0.0, 0.0));
    for (std::size_t index = 0; index < coefficients.size(); ++index) {
        coefficients[index] = Complex(std::cos(0.11 * static_cast<double>(index) + 0.2),
                                      std::sin(0.17 * static_cast<double>(index) + 0.4));
    }
    std::vector<Complex> wrapper_hpsi(NBAND * ng, Complex(0.0, 0.0));
    {
        const adm::DenseMatrix psi_borrowed(
            NBAND, ng, ng, std::span<Complex>(coefficients.data(), coefficients.size()));
        adm::DenseMatrix result_borrowed(
            NBAND, ng, ng, std::span<Complex>(wrapper_hpsi.data(), wrapper_hpsi.size()));
        adm::context_hpsi(scope, ik, psi_borrowed, result_borrowed);
    }
    std::vector<Complex> direct_hpsi(NBAND * ng, Complex(0.0, 0.0));
    chain.hpsi_direct(scope, ik, coefficients, NBAND, direct_hpsi);
    EXPECT_EQ(compare_spans(wrapper_hpsi, direct_hpsi).mismatches, 0U)
        << "包装 hpsi 与顶层 hpsi 直调不逐位相等";

    // ③ rayleigh_ritz：包装（front/back 驻留 + hpsi_apply）vs 自由链（caller 矩阵）
    std::copy(coefficients.begin(), coefficients.end(), scope.wfc(ik).begin());
    {
        const adm::DenseMatrix psi_borrowed(NBAND, ng, ng, scope.wfc(ik));
        adm::DenseMatrix applied_borrowed = buffer_prefix(scope.hpsi_apply(), NBAND, ng);
        adm::context_hpsi(scope, ik, psi_borrowed, applied_borrowed);
    }
    Subspace wrapper_subspace(NBAND, ng);
    ASSERT_EQ(adm::context_rayleigh_ritz(scope, ik, NBAND, scope.evals(ik), wrapper_subspace.vcc,
                                         wrapper_subspace.hcc, wrapper_subspace.scc,
                                         wrapper_subspace.subspace_product,
                                         wrapper_subspace.evals_all, wrapper_subspace.evecs_all,
                                         wrapper_subspace.work, wrapper_subspace.real_work),
              adm::RayleighRitzStatus::OK);
    const std::vector<double> wrapper_subspace_evals(scope.evals(ik).begin(),
                                                     scope.evals(ik).end());
    const std::vector<Complex> wrapper_rotated(scope.wfc_back(ik).begin(),
                                               scope.wfc_back(ik).end());
    std::vector<Complex> wrapper_hpsi_rotated(NBAND * ng, Complex(0.0, 0.0));
    std::copy_n(scope.hpsi_rotated().data(), NBAND * ng, wrapper_hpsi_rotated.begin());

    std::vector<Complex> direct_applied(NBAND * ng, Complex(0.0, 0.0));
    chain.hpsi_direct(scope, ik, coefficients, NBAND, direct_applied);
    Subspace chain_subspace(NBAND, ng);
    std::vector<double> chain_subspace_evals(NBAND, 0.0);
    const adm::DenseMatrix direct_psi(NBAND, ng, ng,
                                      std::span<Complex>(coefficients.data(), coefficients.size()));
    const adm::DenseMatrix direct_hpsi_in(
        NBAND, ng, ng, std::span<Complex>(direct_applied.data(), direct_applied.size()));
    adm::DenseMatrix direct_rotated(NBAND, ng);
    adm::DenseMatrix direct_hpsi_rotated(NBAND, ng);
    ASSERT_EQ(adm::rayleigh_ritz(scope.comm(), direct_psi, direct_hpsi_in, adm::DenseMatrix(0, 0),
                                 NBAND, chain_subspace_evals, direct_rotated, direct_hpsi_rotated,
                                 chain_subspace.vcc, chain_subspace.hcc, chain_subspace.scc,
                                 chain_subspace.subspace_product, chain_subspace.evals_all,
                                 chain_subspace.evecs_all, chain_subspace.work,
                                 chain_subspace.real_work),
              adm::RayleighRitzStatus::OK);
    for (std::size_t band = 0; band < NBAND; ++band) {
        EXPECT_EQ(wrapper_subspace_evals[band], chain_subspace_evals[band]) << "RR band " << band;
    }
    EXPECT_EQ(
        compare_spans(wrapper_rotated, std::span<const Complex>(direct_rotated.data(), NBAND * ng))
            .mismatches,
        0U)
        << "包装 RR 的 psi_rotated 与自由链不逐位相等";
    EXPECT_EQ(compare_spans(wrapper_hpsi_rotated,
                            std::span<const Complex>(direct_hpsi_rotated.data(), NBAND * ng))
                  .mismatches,
              0U)
        << "包装 RR 的 hpsi_rotated 与自由链不逐位相等";
    EXPECT_EQ(compare_spans(std::span<const Complex>(wrapper_subspace.vcc.data(), NBAND * NBAND),
                            std::span<const Complex>(chain_subspace.vcc.data(), NBAND * NBAND))
                  .mismatches,
              0U)
        << "包装 RR 的 vcc 与自由链不逐位相等";
}

// ============================================================================================
// G2：端到端对 Python numpy 参考（暖启动 RR 旁路 + 冷启动 davidson 两条 Python 分支）
// ============================================================================================
TEST(ContextKernels, EndToEndVsPython) {
    int checked = 0;
    for (const char* name : {"h_cubic", "si_diamond"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(name, golden)) << name;
        Tables tables;
        ASSERT_TRUE(load_tables(golden.projector_source, tables)) << name;

        const std::vector<double> lattice(golden.cell.begin(), golden.cell.end());
        const std::vector<double> k_cart(golden.k_cart.begin(), golden.k_cart.end());
        adm::CpuCalculationContext scope;
        scope.init(1);
        scope.setup(lattice, golden.cutoff, k_cart);
        ASSERT_EQ(scope.ngrid_x(), golden.ngrid_x) << name;
        ASSERT_EQ(scope.ngrid_y(), golden.ngrid_y) << name;
        ASSERT_EQ(scope.ngrid_z(), golden.ngrid_z) << name;
        ASSERT_EQ(scope.nk(), 1U) << name;
        scope.prepare_eigensolve(golden.nband, 2);
        scope.prepare_kb(tables.angular_momenta, tables.natom);

        const std::size_t ik = 0;
        const std::size_t nband = golden.nband;
        const std::size_t ng = scope.map_wave(ik).ngmax;
        ASSERT_GT(ng, 0U) << name << " 的 P=" << scope.comm().size() << " 无本地行";
        ASSERT_EQ(scope.kb_rank(), expected_rank(tables.angular_momenta, tables.natom)) << name;

        // 参照映射：golden 全局球经 scope 的棒表/划分 ⇒ 本地行须与 scope per-k 表一致。
        std::vector<Int> reference_glb(golden.ng_global);
        std::vector<Int> reference_miller(3 * golden.ng_global);
        std::vector<Int> reference_fft(golden.ng_global);
        std::vector<Int> reference_grid(golden.ng_global);
        std::size_t reference_ng = 0;
        const std::array<std::size_t, 3> ngrid{scope.ngrid_x(), scope.ngrid_y(), scope.ngrid_z()};
        ASSERT_TRUE(adm::calc_k_local_mapping(golden.sphere_flat, golden.sphere_miller,
                                              scope.stick_columns_wave(), scope.partition_wave(),
                                              ngrid, reference_glb, reference_miller, reference_fft,
                                              reference_grid, reference_ng))
            << name;
        ASSERT_EQ(reference_ng, ng) << name << " scope per-k 球与 golden 全局球不一致";
        for (std::size_t row = 0; row < ng; ++row) {
            EXPECT_EQ(reference_glb[row], scope.map_wave(ik).g_index_glb[row])
                << name << " 本地行 " << row;
        }

        fill_kinetic_shifted(scope, k_cart);
        fill_kb_golden(scope, tables);
        fill_potential(scope, golden.potential_offset, golden.potential_amplitude);
        const std::vector<std::size_t> ordinals = row_ordinals(scope.map_wave(ik), golden);

        // A. 暖启动旁路：hpsi → RR → guarded residual（测试侧模拟 Python 编排，T4 才暴露原语）
        write_golden_psi(scope, ik, golden, ordinals);
        {
            const adm::DenseMatrix psi_borrowed(nband, ng, ng, scope.wfc(ik));
            adm::DenseMatrix applied_borrowed = buffer_prefix(scope.hpsi_apply(), nband, ng);
            adm::context_hpsi(scope, ik, psi_borrowed, applied_borrowed);
        }
        Subspace subspace(nband, ng);
        ASSERT_EQ(adm::context_rayleigh_ritz(scope, ik, nband, scope.evals(ik), subspace.vcc,
                                             subspace.hcc, subspace.scc, subspace.subspace_product,
                                             subspace.evals_all, subspace.evecs_all, subspace.work,
                                             subspace.real_work),
                  adm::RayleighRitzStatus::OK)
            << name;
        const double guarded = guarded_residual_norm(scope, ik, nband);
        EXPECT_LT(guarded, 10.0 * adm::RANK_DEFICIENT_NORM)
            << name << " 暖启动旁路判据未触发（guarded=" << guarded << "）";
        adm::context_accept_wfc(scope, ik);
        for (std::size_t band = 0; band < nband; ++band) {
            const double difference = std::abs(scope.evals(ik)[band] - golden.evals[band]);
            EXPECT_LE(difference, EIGEN_TOL * std::abs(golden.evals[band]) + EIGEN_FLOOR)
                << name << " 暖启动 band " << band << " computed=" << scope.evals(ik)[band]
                << " golden=" << golden.evals[band];
        }
        expect_psi_close(scope.wfc(ik), nband, ng, golden, ordinals, scope.comm(), name);

        // B. 冷启动：首代初猜 → block Davidson（Python 的非旁路分支）
        write_initial_guess(scope, ik, nband);
        std::array<bool, 64> converged{};
        std::array<double, 64> residual_norms{};
        std::size_t niter = 0;
        ASSERT_EQ(adm::context_eigensolve(scope, ik, nband, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                          200, 2, golden.ng_global,
                                          std::span<bool>(converged.data(), nband),
                                          std::span<double>(residual_norms.data(), nband), niter),
                  adm::DavidsonStatus::OK)
            << name;
        for (std::size_t band = 0; band < nband; ++band) {
            const double difference = std::abs(scope.evals(ik)[band] - golden.evals[band]);
            EXPECT_LE(difference, EIGEN_TOL * std::abs(golden.evals[band]) + EIGEN_FLOOR)
                << name << " davidson band " << band << " computed=" << scope.evals(ik)[band]
                << " golden=" << golden.evals[band] << " diff=" << difference;
        }
        expect_psi_close(scope.wfc(ik), nband, ng, golden, ordinals, scope.comm(), name);
        checked += 1;
    }
    EXPECT_EQ(checked, 2);
}

// ============================================================================================
// G3：热路径零分配（包装与 free-chain 同口径计数：两侧 applier 都在计数区内构造）
// ============================================================================================
TEST(ContextKernels, ZeroHotPathAlloc) {
    const SyntheticCase scenario = synthetic_case();
    constexpr std::size_t NBAND = 3;
    constexpr std::size_t EXPANSION_FACTOR = 2;
    const std::size_t nbase_x = EXPANSION_FACTOR * NBAND;

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    fill_synthetic_case(scope, scenario);
    const std::size_t ik = 0;
    const std::size_t ng = scope.map_wave(ik).ngmax;
    ASSERT_GT(ng, 0U);

    // 探针自检：一次 std::vector 分配必须被计到，否则计数机制失效。
    EXPECT_EQ(count_allocations([] { std::vector<Complex> scratch(64); }), 1U);

    // prepare 允许一次性分配；整个 scope 生命周期必须无泄漏（不是只销毁 Buffers）。
    std::size_t prepare_allocations = 0;
    std::size_t lifetime_outstanding = 0;
    {
        AllocationProbe probe;
        {
            adm::CpuCalculationContext lifetime;
            lifetime.init(1);
            lifetime.setup(scenario.lattice, scenario.cutoff, scenario.k_cart);
            const std::size_t before = probe.count();
            lifetime.prepare_eigensolve(NBAND, EXPANSION_FACTOR);
            lifetime.prepare_kb(scenario.angular_momenta, scenario.natom);
            prepare_allocations = probe.count() - before;
        }
        lifetime_outstanding = probe.outstanding();
    }
    EXPECT_GT(prepare_allocations, 0U) << "prepare 必须一次性建好驻留缓冲";
    EXPECT_EQ(lifetime_outstanding, 0U) << "scope 析构后仍有未释放分配";

    // 热路径：包装 vs 自由链（两侧工作区都在计数区外）
    write_initial_guess(scope, ik, NBAND);
    std::array<bool, 8> converged{};
    std::array<double, 8> residual_norms{};
    std::size_t niter = 0;
    const std::size_t wrapper_allocations = count_allocations([&] {
        (void)adm::context_eigensolve(scope, ik, NBAND, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                      100, EXPANSION_FACTOR, 0,
                                      std::span<bool>(converged.data(), NBAND),
                                      std::span<double>(residual_norms.data(), NBAND), niter);
    });

    write_initial_guess(scope, ik, NBAND);
    FreeChain chain(scope, ik);
    adm::DenseMatrix psi(nbase_x, ng);
    adm::DenseMatrix hpsi(nbase_x, ng);
    adm::DenseMatrix spsi(0, 0);
    adm::DenseMatrix correction(NBAND, ng);
    adm::DenseMatrix psi_rotated(NBAND, ng);
    adm::DenseMatrix hpsi_rotated(NBAND, ng);
    adm::DenseMatrix spsi_rotated(0, 0);
    std::vector<double> chain_evals(NBAND, 0.0);
    std::array<bool, 8> chain_converged{};
    std::array<double, 8> chain_residual{};
    std::size_t chain_niter = 0;
    std::vector<Complex> chain_davidson_workspace(adm::davidson_work_size(nbase_x, NBAND));
    std::vector<double> chain_real(adm::davidson_real_work_size(ng, nbase_x, NBAND));
    const adm::DenseMatrix psi_init(NBAND, ng, ng, scope.wfc(ik));
    const adm::DavidsonApplier chain_overlap;
    // WHY: applier 构造进计数区内，与包装侧 make_hpsi_applier 同口径（否则基线少算那次构造）。
    const std::size_t chain_allocations = count_allocations([&] {
        const adm::DavidsonApplier chain_applier = chain.applier(scope, ik);
        (void)adm::davidson(scope.comm(), chain_applier, chain_overlap, psi_init, NBAND,
                            scope.kinetic(ik), 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE, 100,
                            EXPANSION_FACTOR, 0, psi, hpsi, spsi, correction, psi_rotated,
                            hpsi_rotated, spsi_rotated, chain_evals,
                            std::span<bool>(chain_converged.data(), NBAND),
                            std::span<double>(chain_residual.data(), NBAND), chain_niter,
                            chain_davidson_workspace, chain_real);
    });
    // 分配额度＝构造 DavidsonApplier 闭包的那一次（21+ 形参超 SBO，两侧同口径）；FFT 校验腿
    // 与逐带 hpsi 自 ADR-0079 起零项目侧分配 ⇒ 两侧计数必须相等且不随带数/迭代数增长。
    EXPECT_EQ(wrapper_allocations, chain_allocations)
        << "包装热路径分配 " << wrapper_allocations << " ≠ free-chain 基线 " << chain_allocations;
    EXPECT_LE(wrapper_allocations, chain_allocations)
        << "包装热路径相对 free-chain 基线出现超额分配：" << wrapper_allocations << " > "
        << chain_allocations;
}

// ============================================================================================
// G4：wfc ping-pong（front/back 不别名、RR/未 OK 不交换、accept 纯奇偶交换）
// ============================================================================================
TEST(ContextKernels, PingPongAliasing) {
    const SyntheticCase scenario = synthetic_case();
    constexpr std::size_t NBAND = 3;
    constexpr std::size_t EXPANSION_FACTOR = 2;

    adm::CpuCalculationContext scope;
    prepare_scope(scope, scenario, NBAND, EXPANSION_FACTOR);
    fill_synthetic_case(scope, scenario);
    const std::size_t ik = 0;
    const std::size_t ng = scope.map_wave(ik).ngmax;
    ASSERT_GT(ng, 0U);

    // ① front/back 互不别名，各为 nband × ng_w(ik)
    EXPECT_NE(scope.wfc(ik).data(), scope.wfc_back(ik).data());
    EXPECT_EQ(scope.wfc(ik).size(), NBAND * ng);
    EXPECT_EQ(scope.wfc_back(ik).size(), NBAND * ng);

    // ② RR 只写 back，front 逐位原样（RR 契约：不做 accept）
    write_initial_guess(scope, ik, NBAND);
    const std::vector<Complex> front_before(scope.wfc(ik).begin(), scope.wfc(ik).end());
    const Complex* const front_pointer = scope.wfc(ik).data();
    const Complex* const back_pointer = scope.wfc_back(ik).data();
    {
        const adm::DenseMatrix psi_borrowed(NBAND, ng, ng, scope.wfc(ik));
        adm::DenseMatrix applied_borrowed = buffer_prefix(scope.hpsi_apply(), NBAND, ng);
        adm::context_hpsi(scope, ik, psi_borrowed, applied_borrowed);
    }
    Subspace subspace(NBAND, ng);
    ASSERT_EQ(adm::context_rayleigh_ritz(scope, ik, NBAND, scope.evals(ik), subspace.vcc,
                                         subspace.hcc, subspace.scc, subspace.subspace_product,
                                         subspace.evals_all, subspace.evecs_all, subspace.work,
                                         subspace.real_work),
              adm::RayleighRitzStatus::OK);
    EXPECT_EQ(scope.wfc(ik).data(), front_pointer) << "RR 不得交换 ping-pong";
    EXPECT_EQ(compare_spans(scope.wfc(ik), front_before).mismatches, 0U) << "RR 不得改写 front";
    const std::vector<Complex> rotated(scope.wfc_back(ik).begin(), scope.wfc_back(ik).end());
    EXPECT_GT(compare_spans(scope.wfc_back(ik), front_before).mismatches, 0U)
        << "RR 应把旋转结果写进 back";

    // ③ accept = 纯奇偶交换（指针互换、零拷贝）
    adm::context_accept_wfc(scope, ik);
    EXPECT_EQ(scope.wfc(ik).data(), back_pointer) << "accept 未把 back 提升为 front";
    EXPECT_EQ(scope.wfc_back(ik).data(), front_pointer) << "accept 未把旧 front 降为 back";
    EXPECT_EQ(compare_spans(scope.wfc(ik), rotated).mismatches, 0U);
    EXPECT_EQ(compare_spans(scope.wfc_back(ik), front_before).mismatches, 0U);

    // ④ eigensolve OK ⇒ 交换且 front 是被接受的本征矢
    write_initial_guess(scope, ik, NBAND);
    std::array<bool, 8> converged{};
    std::array<double, 8> residual_norms{};
    std::size_t niter = 0;
    ASSERT_EQ(adm::context_eigensolve(scope, ik, NBAND, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                      200, EXPANSION_FACTOR, 0,
                                      std::span<bool>(converged.data(), NBAND),
                                      std::span<double>(residual_norms.data(), NBAND), niter),
              adm::DavidsonStatus::OK);
    EXPECT_EQ(scope.wfc(ik).data(), front_pointer) << "OK 后应把 back 提升为 front";
    EXPECT_NE(scope.wfc(ik).data(), scope.wfc_back(ik).data());
    {
        const adm::DenseMatrix psi_borrowed(NBAND, ng, ng, scope.wfc(ik));
        adm::DenseMatrix applied_borrowed = buffer_prefix(scope.hpsi_apply(), NBAND, ng);
        adm::context_hpsi(scope, ik, psi_borrowed, applied_borrowed);
    }
    const double front_residual =
        residual_norm(scope, ik, NBAND, scope.wfc(ik),
                      std::span<const Complex>(scope.hpsi_apply().data(), NBAND * ng));
    EXPECT_LT(front_residual, 1e-4) << "accept 后 front 的残差 " << front_residual;

    // ⑤ 非 OK 不交换（max_iterations = 0 ⇒ BAD_PARAM，且 front 逐位不变）
    const Complex* const accepted_pointer = scope.wfc(ik).data();
    const std::vector<Complex> accepted(scope.wfc(ik).begin(), scope.wfc(ik).end());
    std::array<bool, 8> bad_converged{};
    std::array<double, 8> bad_residual{};
    std::size_t bad_niter = 0;
    EXPECT_EQ(adm::context_eigensolve(scope, ik, NBAND, 1e-12, adm::DEFAULT_RESIDUAL_TOLERANCE, 0,
                                      EXPANSION_FACTOR, 0,
                                      std::span<bool>(bad_converged.data(), NBAND),
                                      std::span<double>(bad_residual.data(), NBAND), bad_niter),
              adm::DavidsonStatus::BAD_PARAM);
    EXPECT_EQ(scope.wfc(ik).data(), accepted_pointer) << "非 OK 不得交换 ping-pong";
    EXPECT_EQ(compare_spans(scope.wfc(ik), accepted).mismatches, 0U);
}

// ============================================================================================
// G5：prepare 守卫（未 setup/未 prepare/ik 越界/F7 重 setup 后 prepare 失效）
// ============================================================================================
TEST(ContextKernels, PrepareGuard) {
    const adm::CommunicationDomain domain;
    if (domain.size() != 1) {
        GTEST_SKIP() << "prepare 守卫 death test 只在单进程钉（MPI 多进程 forked 子进程不稳定）";
    }
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.31, -0.47, 0.23};
    const std::vector<int> angular_momenta = {0, 0, 1};
    constexpr std::size_t NBAND = 2;
    // Buffer<bool> 不可用（std::vector<bool> 无 data()）⇒ converged 只能走 caller out span。
    std::array<bool, 4> converged{};
    std::array<double, 4> residual_norms{};

    // ① 未 prepare（cache/工作区全缺）
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            std::size_t niter = 0;
            (void)adm::context_eigensolve(scope, 0, NBAND, 1e-10, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                          5, 2, 0, std::span<bool>(converged.data(), NBAND),
                                          std::span<double>(residual_norms.data(), NBAND), niter);
        },
        "");
    // ② 只 prepare_eigensolve（KB 分解缺）
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            std::size_t niter = 0;
            (void)adm::context_eigensolve(scope, 0, NBAND, 1e-10, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                          5, 2, 0, std::span<bool>(converged.data(), NBAND),
                                          std::span<double>(residual_norms.data(), NBAND), niter);
        },
        "");
    // ③ 只 prepare_kb（Davidson 工作区缺）
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_kb(angular_momenta, 2);
            std::size_t niter = 0;
            (void)adm::context_eigensolve(scope, 0, NBAND, 1e-10, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                          5, 2, 0, std::span<bool>(converged.data(), NBAND),
                                          std::span<double>(residual_norms.data(), NBAND), niter);
        },
        "");
    // ④ ik 越界（nk == 1）
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_kb(angular_momenta, 2);
            const std::size_t ng = scope.map_wave(0).ngmax;
            std::vector<Complex> coefficients(NBAND * ng, Complex(0.0, 0.0));
            std::vector<Complex> result(NBAND * ng, Complex(0.0, 0.0));
            const adm::DenseMatrix psi_borrowed(
                NBAND, ng, ng, std::span<Complex>(coefficients.data(), coefficients.size()));
            adm::DenseMatrix result_borrowed(NBAND, ng, ng,
                                             std::span<Complex>(result.data(), result.size()));
            adm::context_hpsi(scope, 3, psi_borrowed, result_borrowed);
        },
        "");
    // ⑤ F7：换 k 重 setup ⇒ 旧 prepare 全部失效（尺寸/地址前提变了）
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(cubic, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_kb(angular_momenta, 2);
            std::vector<double> other_k(3U, 0.0);
            other_k[0] = -0.31;
            other_k[1] = 0.47;
            other_k[2] = -0.23;
            scope.setup(cubic, 1.0, other_k);
            std::size_t niter = 0;
            (void)adm::context_eigensolve(scope, 0, NBAND, 1e-10, adm::DEFAULT_RESIDUAL_TOLERANCE,
                                          5, 2, 0, std::span<bool>(converged.data(), NBAND),
                                          std::span<double>(residual_norms.data(), NBAND), niter);
        },
        "");

    // 对照：完整 prepare 后同一调用不触发守卫
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    scope.prepare_eigensolve(NBAND, 2);
    scope.prepare_kb(angular_momenta, 2);
    const std::size_t ng = scope.map_wave(0).ngmax;
    ASSERT_GT(ng, 0U);
    std::vector<Complex> coefficients(NBAND * ng, Complex(0.0, 0.0));
    std::vector<Complex> result(NBAND * ng, Complex(0.0, 0.0));
    const adm::DenseMatrix psi_borrowed(
        NBAND, ng, ng, std::span<Complex>(coefficients.data(), coefficients.size()));
    adm::DenseMatrix result_borrowed(NBAND, ng, ng,
                                     std::span<Complex>(result.data(), result.size()));
    EXPECT_NO_THROW(adm::context_hpsi(scope, 0, psi_borrowed, result_borrowed));
}

// ============================================================================================
// G6：per-k cache 行选择（nk = 2；包装必须用 ik 行；kb_c 单份 k 无关）
// ============================================================================================
TEST(ContextKernels, CacheConsumption) {
    const std::vector<double> cubic = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    // 两个模长相同、方向不同的 k ⇒ 本地行数相同（可逐行对照），行内容不同。
    const std::vector<double> k_cart = {0.31, -0.47, 0.23, -0.23, 0.31, 0.47};
    const std::vector<int> angular_momenta = {0, 0, 1};
    constexpr std::size_t NBAND = 2;
    constexpr std::size_t EXPANSION_FACTOR = 2;

    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(cubic, 1.0, k_cart);
    ASSERT_EQ(scope.nk(), 2U);
    scope.prepare_eigensolve(NBAND, EXPANSION_FACTOR);
    scope.prepare_kb(angular_momenta, 2);
    fill_kinetic_shifted(scope, k_cart);
    fill_synthetic_kb(scope);
    fill_potential(scope, 0.25, 0.05);

    const std::size_t ng_first = scope.map_wave(0).ngmax;
    const std::size_t ng_second = scope.map_wave(1).ngmax;
    ASSERT_GT(ng_first, 0U);
    ASSERT_GT(ng_second, 0U);
    const std::size_t rank = scope.kb_rank();
    EXPECT_EQ(scope.kb_c_block_count(), 1U) << "未 prepare_forces 时耦合为单块";
    EXPECT_EQ(scope.kb_c_block(0).size(), rank * rank) << "C 是 k 无关的单份 rank×rank（单块）";
    EXPECT_EQ(scope.kinetic(0).size(), ng_first);
    EXPECT_EQ(scope.kinetic(1).size(), ng_second);
    EXPECT_EQ(scope.g_shifted(0).size(), 3 * ng_first);
    EXPECT_EQ(scope.kb_p(0).size(), ng_first * rank);
    EXPECT_EQ(scope.kb_p(1).size(), ng_second * rank);
    // WHY: 两 k 模长相同 ⇒ 首 G 矢量 G_0=0 使第 0 元素巧合相等；改查存储非别名 + 整行内容不同。
    EXPECT_NE(scope.kinetic(0).data(), scope.kinetic(1).data()) << "per-k kinetic 行共享存储";
    EXPECT_NE(scope.g_shifted(0).data(), scope.g_shifted(1).data()) << "per-k g_shifted 行共享存储";
    EXPECT_NE(scope.kb_p(0).data(), scope.kb_p(1).data()) << "per-k kb_p 行共享存储";
    if (ng_first == ng_second) {
        EXPECT_GT(compare_reals(scope.kinetic(0), scope.kinetic(1)).mismatches, 0U)
            << "两 k 的 kinetic 行逐位相同";
        EXPECT_GT(compare_reals(scope.g_shifted(0), scope.g_shifted(1)).mismatches, 0U)
            << "两 k 的 g_shifted 行逐位相同";
        EXPECT_GT(compare_spans(scope.kb_p(0), scope.kb_p(1)).mismatches, 0U)
            << "两 k 的 kb_p 行逐位相同";
    }

    // 每个 k 的包装结果 = 该 k 行的直调结果（逐位）
    for (std::size_t ik = 0; ik < 2; ++ik) {
        const std::size_t ng = scope.map_wave(ik).ngmax;
        write_pattern(scope, ik, NBAND);
        std::vector<Complex> wrapper_result(NBAND * ng, Complex(0.0, 0.0));
        {
            const adm::DenseMatrix psi_borrowed(NBAND, ng, ng, scope.wfc(ik));
            adm::DenseMatrix result_borrowed(
                NBAND, ng, ng, std::span<Complex>(wrapper_result.data(), wrapper_result.size()));
            adm::context_hpsi(scope, ik, psi_borrowed, result_borrowed);
        }
        std::vector<Complex> direct_result(NBAND * ng, Complex(0.0, 0.0));
        FreeChain chain(scope, ik);
        chain.hpsi_direct(scope, ik, scope.wfc(ik), NBAND, direct_result);
        EXPECT_EQ(compare_spans(wrapper_result, direct_result).mismatches, 0U)
            << "ik=" << ik << " 包装与同 k 行直调不逐位相等";
    }

    if (ng_first != ng_second) {
        GTEST_SKIP() << "两 k 本地行数不同，跳过取错行对照";
    }
    const std::size_t ng = ng_first;
    write_pattern(scope, 0, NBAND);
    std::vector<Complex> correct(NBAND * ng, Complex(0.0, 0.0));
    FreeChain chain(scope, 0);
    chain.hpsi_direct(scope, 0, scope.wfc(0), NBAND, correct);

    // 取错行：用 k=1 的 kinetic/P 作用于 k=0 的系数 ⇒ 结果必须改变
    std::vector<Complex> wrong_row(NBAND * ng, Complex(0.0, 0.0));
    adm::hpsi(scope.comm(), scope.partition_wave(), scope.map_wave(0), scope.ngrid_x(),
              scope.ngrid_y(), scope.ngrid_z(), scope.stick_columns_wave(), scope.wfc(0), NBAND,
              scope.kinetic(1), scope.potential_grid(), scope.kb_p(1), scope.kb_rank(),
              scope.kb_c_block_views(), scope.kb_c_block_offsets(), scope.volume(), wrong_row,
              scope.slab_work(), scope.stick_work_wave(), scope.send_buf(), scope.recv_buf(),
              scope.plans_wave(), scope.validate_taken_wave(), scope.validate_locals_wave(),
              scope.validate_counts_wave(), buffer_span(scope.band_potential()),
              buffer_span(scope.kb_overlap()), buffer_span(scope.kb_projected()));
    const double wrong_row_difference = compare_spans(correct, wrong_row).largest;
    EXPECT_GT(wrong_row_difference, 1e-6) << "取另一 k 的 cache 行结果不变 ⇒ cache 行未被真正消费";

    // C 被消费：放大逐物种块对角后同一系数结果必须改变
    std::vector<double> scaled_coupling(scope.kb_c_block(0).begin(), scope.kb_c_block(0).end());
    for (std::size_t is = 0; is < rank; ++is) {
        scaled_coupling[is * rank + is] *= 4.0;
    }
    const std::vector<std::span<const double>> scaled_blocks{scaled_coupling};
    const std::vector<std::size_t> scaled_offsets{0U, rank};
    std::vector<Complex> scaled(NBAND * ng, Complex(0.0, 0.0));
    adm::hpsi(scope.comm(), scope.partition_wave(), scope.map_wave(0), scope.ngrid_x(),
              scope.ngrid_y(), scope.ngrid_z(), scope.stick_columns_wave(), scope.wfc(0), NBAND,
              scope.kinetic(0), scope.potential_grid(), scope.kb_p(0), scope.kb_rank(),
              scaled_blocks, scaled_offsets, scope.volume(), scaled, scope.slab_work(),
              scope.stick_work_wave(), scope.send_buf(), scope.recv_buf(), scope.plans_wave(),
              scope.validate_taken_wave(), scope.validate_locals_wave(),
              scope.validate_counts_wave(), buffer_span(scope.band_potential()),
              buffer_span(scope.kb_overlap()), buffer_span(scope.kb_projected()));
    const double coupling_difference = compare_spans(correct, scaled).largest;
    EXPECT_GT(coupling_difference, 1e-6) << "放大 C 对角后结果不变 ⇒ kb_c 未被消费";
}
