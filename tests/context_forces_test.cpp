#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/core/buffer.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/ewald.h"
#include "adm/scf/forces.h"
#include "adm/scf/kb.h"

#include "allocation_probe.h"
#include "kb_projection_support.h"
#include "tolerance_mode.h"

// wave-3/16a-7-T3c：forces 热点装配（calc_forces，58 参）绑定到 T2/T3a/T3b 驻留 scope。本文件钉住：
// ①context_forces 与手工提取同批访问器直调 calc_forces **逐位**一致（包装零新数值）；
// ②端到端对未修改 Python 参考（tests/data/forces_assembly 全网格 golden）容差 + 冻结场中心差分
//   硬门（纯 h² ratio）；③热路径零堆分配（无 applier 豁免 ⇒ 恰等于 free-chain）；
// ④staging 真被消费（取错物种/错 UPF 量/错 k/ρ 扰动反向断言 + 覆盖写 + presence=0 空 core）；
// ⑤prepare/setup 守卫（单进程 death test）；⑥退化集合（空 occupations / 单袋 / 零本地行 rank）。
// **物种循环/mask-scatter/三处归约/Ewald 耦合/两次 FFT 全在核内**；UPF/positions/form factor/
// vxc/ρ_total 全由测试侧按 Python 口径填 staging（真生产填充归 T4/T5）。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 与 golden 的 house-norm 容差（Hartree/Bohr）：allowance = tol·max(1, max|F|)，按力向量量级归一
//: （旧版为裸绝对 1e-11，实测绝对 P=1 ~4e-15，force_total 最大 4.337e1）。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4，全部 golden 判据逐处取最坏）：归一后最大偏差
//:   5.82e-15（serial / mpi2 / mpi4 同；小 |F| 用例）。serial 档求和序写死 ⇒ 选定
//:   1e-12，裕度 1.7e2×。
//: MPI 档须吸收 src/scf/forces.cpp:104 的 allreduce 归约树重排（≤21 double、树深 ≤3，重排残差
//:   ≲ 3·eps·max|F| ≈ 2.9e-14 绝对 ⇒ 归一 ≲ 6.7e-16，与 golden 噪声不可分离）⇒ 选定
//:   1e-11，裕度 1.7e3×。
//: 接卡 A 分档机制（ADR-0050 A1.1②）；三工具链矩阵由 CI 验证，红则按实测回填。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-11;
//: 抗变异/指纹判据相对该量的量级（实测真错都 ≫ 1e-3）。
constexpr double MUTATION_RELATIVE_GAP = 1e-3;
//: 冻结场 FD 的纯 h² 判据与步长。
constexpr double FD_RATIO_LOW = 3.5;
constexpr double FD_RATIO_HIGH = 4.5;
constexpr double FD_STEP_COARSE = 2.0e-3;
constexpr double FD_STEP_TIGHT = 1.0e-3;
constexpr double FD_COARSE_TOL = 1e-2;
constexpr double POISON_SCALAR = 1.0e300;
constexpr Complex POISON_COMPLEX(1.0e300, -1.0e300);
constexpr double SENTINEL = -12345.5;
constexpr double TWO_PI = 6.283185307179586476925286766559;

#ifndef ADM_TEST_DATA_DIR
#define ADM_TEST_DATA_DIR "tests/data"
#endif

const adm::CommunicationDomain& world() {
    static const adm::CommunicationDomain DOMAIN;
    return DOMAIN;
}
// =================================================================================
// golden 数据（同 tests/data/forces_assembly，generator = 未修改的 Python calc_forces）
// =================================================================================
struct SpeciesBlock {
    std::vector<Complex> vloc;
    std::vector<Complex> core; // 空 = 无 NLCC
    std::vector<int> angular;
    std::vector<double> dij;
    std::vector<double> mesh_r;
    std::vector<double> mesh_rab;
    std::vector<double> beta_radial;
};

struct KBlock {
    std::vector<double> gk;
    std::vector<Complex> wfc;
    std::vector<double> occupations;
    double weight = 0.0;
};

struct ForcesCase {
    std::string name;
    std::size_t natom = 0;
    std::size_t nspecies = 0;
    double volume = 0.0;
    double cutoff_kinetic = 0.0;
    double cutoff_rho_hartree = 0.0;
    std::array<double, 9> cell{};
    std::vector<double> positions;
    std::vector<double> charges;
    std::vector<std::int32_t> species_index;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t npt = 0;
    std::vector<std::int64_t> triples;
    std::vector<double> g_cart;
    std::vector<Complex> density_g;
    std::vector<Complex> vxc_g;
    std::vector<double> rho_grid;
    std::vector<double> vxc_grid;
    std::vector<SpeciesBlock> species;
    std::vector<KBlock> kpoints;
    std::vector<double> force_local;
    std::vector<double> force_nonlocal;
    std::vector<double> force_ewald;
    std::vector<double> force_nlcc;
    std::vector<double> force_total;

    std::size_t ng() const {
        return triples.size() / 3;
    }
};

std::vector<double> read_doubles(std::istringstream& stream) {
    std::size_t count = 0;
    stream >> count;
    std::vector<double> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        stream >> values[index];
    }
    return values;
}

std::vector<Complex> read_complex(std::istringstream& stream) {
    const std::vector<double> flat = read_doubles(stream);
    std::vector<Complex> values(flat.size() / 2);
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = Complex(flat[2 * index], flat[2 * index + 1]);
    }
    return values;
}

std::vector<std::int64_t> read_integers(std::istringstream& stream) {
    std::size_t count = 0;
    stream >> count;
    std::vector<std::int64_t> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        stream >> values[index];
    }
    return values;
}

ForcesCase load_case(const std::string& name) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/forces_assembly/" + name + ".txt";
    std::ifstream stream(path);
    EXPECT_TRUE(stream.good()) << "missing golden " << path;
    ForcesCase parsed;
    std::string line;
    std::size_t species_row = 0;
    while (std::getline(stream, line)) {
        std::istringstream tokens(line);
        std::string key;
        tokens >> key;
        if (key.empty()) {
            continue;
        }
        if (key == "case") {
            tokens >> parsed.name;
        } else if (key == "natom") {
            tokens >> parsed.natom;
        } else if (key == "nspecies") {
            tokens >> parsed.nspecies;
        } else if (key == "volume") {
            tokens >> parsed.volume;
        } else if (key == "cutoff_kinetic") {
            tokens >> parsed.cutoff_kinetic;
        } else if (key == "cutoff_rho_hartree") {
            tokens >> parsed.cutoff_rho_hartree;
        } else if (key == "cell") {
            std::size_t count = 0;
            tokens >> count;
            for (std::size_t index = 0; index < 9 && index < count; ++index) {
                tokens >> parsed.cell[index];
            }
        } else if (key == "positions") {
            parsed.positions = read_doubles(tokens);
        } else if (key == "charges") {
            parsed.charges = read_doubles(tokens);
        } else if (key == "species_index") {
            const std::vector<std::int64_t> values = read_integers(tokens);
            parsed.species_index.assign(values.begin(), values.end());
        } else if (key == "grid") {
            tokens >> parsed.ngrid_x >> parsed.ngrid_y >> parsed.ngrid_z;
        } else if (key == "npt") {
            tokens >> parsed.npt;
        } else if (key == "mesh_triples") {
            parsed.triples = read_integers(tokens);
        } else if (key == "g_cart") {
            parsed.g_cart = read_doubles(tokens);
        } else if (key == "density_g") {
            parsed.density_g = read_complex(tokens);
        } else if (key == "vxc_g") {
            parsed.vxc_g = read_complex(tokens);
        } else if (key == "rho_val_grid") {
            parsed.rho_grid = read_doubles(tokens);
        } else if (key == "vxc_grid") {
            parsed.vxc_grid = read_doubles(tokens);
        } else if (key == "species") {
            std::size_t kappa = 0;
            std::size_t projectors = 0;
            std::size_t radial_grid_size = 0;
            tokens >> kappa >> projectors >> radial_grid_size;
            parsed.species.emplace_back();
            species_row = parsed.species.size() - 1;
        } else if (key == "vloc") {
            parsed.species[species_row].vloc = read_complex(tokens);
        } else if (key == "core") {
            parsed.species[species_row].core = read_complex(tokens);
        } else if (key == "angular") {
            const std::vector<std::int64_t> values = read_integers(tokens);
            parsed.species[species_row].angular.assign(values.begin(), values.end());
        } else if (key == "dij") {
            parsed.species[species_row].dij = read_doubles(tokens);
        } else if (key == "mesh_r") {
            parsed.species[species_row].mesh_r = read_doubles(tokens);
        } else if (key == "mesh_rab") {
            parsed.species[species_row].mesh_rab = read_doubles(tokens);
        } else if (key == "beta_radial") {
            parsed.species[species_row].beta_radial = read_doubles(tokens);
        } else if (key == "kpoints") {
            std::size_t count = 0;
            tokens >> count;
        } else if (key == "k") {
            std::size_t ik = 0;
            std::size_t ng = 0;
            std::size_t nband = 0;
            tokens >> ik >> ng >> nband;
            parsed.kpoints.emplace_back();
        } else if (key == "gk") {
            parsed.kpoints.back().gk = read_doubles(tokens);
        } else if (key == "wfc") {
            parsed.kpoints.back().wfc = read_complex(tokens);
        } else if (key == "occupations") {
            parsed.kpoints.back().occupations = read_doubles(tokens);
        } else if (key == "kweight") {
            tokens >> parsed.kpoints.back().weight;
        } else if (key == "force_local") {
            parsed.force_local = read_doubles(tokens);
        } else if (key == "force_nonlocal") {
            parsed.force_nonlocal = read_doubles(tokens);
        } else if (key == "force_ewald") {
            parsed.force_ewald = read_doubles(tokens);
        } else if (key == "force_nlcc") {
            parsed.force_nlcc = read_doubles(tokens);
        } else if (key == "force_total") {
            parsed.force_total = read_doubles(tokens);
        }
    }
    return parsed;
}

// =================================================================================
// 几何 / 行索引工具（signed centered 三元组 ↔ raw 网格下标）
// =================================================================================
std::int64_t grid_index_of_signed(std::int64_t signed_index, std::int64_t count) {
    const std::int64_t grid_index = signed_index % count;
    return grid_index < 0 ? grid_index + count : grid_index;
}

struct GridKey {
    std::int64_t first;
    std::int64_t second;
    std::int64_t third;
    bool operator<(const GridKey& other) const {
        if (first != other.first) {
            return first < other.first;
        }
        if (second != other.second) {
            return second < other.second;
        }
        return third < other.third;
    }
};

GridKey grid_key_of_signed(const ForcesCase& problem, std::int64_t first, std::int64_t second,
                           std::int64_t third) {
    return {grid_index_of_signed(first, static_cast<std::int64_t>(problem.ngrid_x)),
            grid_index_of_signed(second, static_cast<std::int64_t>(problem.ngrid_y)),
            grid_index_of_signed(third, static_cast<std::int64_t>(problem.ngrid_z))};
}

//: n_i = Σ_j cell[i][j]·G_j / 2π（reciprocal = 2π·inv(cell)^T 的逆关系），四舍五入取整。
GridKey grid_key_of_cartesian(const ForcesCase& problem, const double* cartesian) {
    std::int64_t triple[3] = {0, 0, 0};
    for (std::size_t lattice_row = 0; lattice_row < 3; ++lattice_row) {
        double project = 0.0;
        for (std::size_t component = 0; component < 3; ++component) {
            project += problem.cell[lattice_row * 3 + component] * cartesian[component];
        }
        triple[lattice_row] = static_cast<std::int64_t>(std::llround(project / TWO_PI));
    }
    return {grid_index_of_signed(triple[0], static_cast<std::int64_t>(problem.ngrid_x)),
            grid_index_of_signed(triple[1], static_cast<std::int64_t>(problem.ngrid_y)),
            grid_index_of_signed(triple[2], static_cast<std::int64_t>(problem.ngrid_z))};
}

//: golden 未存 k 本身（只存 G+k 行）；按生成器口径给回 k_cart（逐 case 两点验证行数吻合）。
std::vector<double> k_cart_of(const std::string& name) {
    if (name == "h_multiprojector") {
        return {0.0, 0.0, 0.0, 0.21, -0.17, 0.13};
    }
    if (name == "triclinic_multi_atom") {
        return {0.0, 0.0, 0.0, 0.14, 0.19, -0.11};
    }
    return {0.0, 0.0, 0.0};
}

double largest_magnitude(std::span<const double> values) {
    double largest = 0.0;
    for (const double value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

double max_deviation(std::span<const double> actual, std::span<const double> reference) {
    if (actual.size() != reference.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double largest = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        largest = std::max(largest, std::abs(actual[index] - reference[index]));
    }
    return largest;
}

std::vector<double> difference_of(std::span<const double> left, std::span<const double> right) {
    std::vector<double> result(left.size());
    for (std::size_t index = 0; index < left.size(); ++index) {
        result[index] = left[index] - right[index];
    }
    return result;
}

//: scope 的 padded 网格（4·ceil(√(2·cutoff)·|a_i|/2π)+1）与 golden 网格一致的 5 个用例；
//: even_nyquist(12³) / narrow_zero_row(1×1×5) 的网格由生成器强制指定，scope setup 恒产奇数且
//: ≥5 的 padded 网格，故这两例**结构上无法**经 scope 重演（其 Nyquist/零棒语义已由
//: forces_assembly_test 的 free-function 路径覆盖）。
const std::vector<std::string>& replayable_case_names() {
    static const std::vector<std::string> NAMES = {"si_gamma", "h_multiprojector",
                                                   "triclinic_multi_atom", "single_atom_origin",
                                                   "two_species_scatter"};
    return NAMES;
}

//: 测试侧 KB 序投影输入（只做物种-原子分组；数值全部来自生产 calc_pwproj）。
std::vector<adm_test::KbSpeciesInput>
make_problem_species_inputs(const ForcesCase& problem, bool single_species_mode = false) {
    const std::size_t nspecies = single_species_mode ? 1U : problem.species.size();
    std::vector<adm_test::KbSpeciesInput> inputs;
    inputs.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        std::vector<std::size_t> atoms;
        for (std::size_t atom = 0; atom < problem.natom; ++atom) {
            const bool in = nspecies <= 1U || problem.species_index.empty() ||
                            problem.species_index[atom] == static_cast<std::int32_t>(kappa);
            if (in) {
                atoms.push_back(atom);
            }
        }
        const SpeciesBlock& block = problem.species[nspecies <= 1U ? 0U : kappa];
        inputs.push_back(adm_test::KbSpeciesInput{
            std::span<const double>(block.beta_radial.data(), block.beta_radial.size()),
            std::span<const int>(block.angular.data(), block.angular.size()),
            std::span<const double>(block.dij.data(), block.dij.size()),
            std::span<const double>(block.mesh_r.data(), block.mesh_r.size()),
            std::span<const double>(block.mesh_rab.data(), block.mesh_rab.size()),
            std::move(atoms)});
    }
    return inputs;
}

// =================================================================================
// 冻结场总能（FD 北极星）：与 golden 生成器同一相位/系数约定（ψ/ρ/v_xc/form factor 冻结）。
// =================================================================================
double form_factor_energy(const ForcesCase& problem, std::size_t kappa,
                          std::span<const Complex> form, std::span<const Complex> field,
                          std::span<const double> positions) {
    if (form.empty()) {
        return 0.0;
    }
    const std::span<const double> g_cart(problem.g_cart.data(), problem.g_cart.size());
    double sum = 0.0;
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        if (problem.species_index[atom] != static_cast<std::int32_t>(kappa)) {
            continue;
        }
        for (std::size_t ig = 0; ig < problem.ng(); ++ig) {
            const double phase = -(g_cart[ig * 3 + 0] * positions[atom * 3 + 0] +
                                   g_cart[ig * 3 + 1] * positions[atom * 3 + 1] +
                                   g_cart[ig * 3 + 2] * positions[atom * 3 + 2]);
            sum += (std::conj(field[ig]) * form[ig] * Complex(std::cos(phase), std::sin(phase)))
                       .real();
        }
    }
    return problem.volume * sum;
}

double frozen_energy(const ForcesCase& problem, const adm::CommunicationDomain& cd,
                     std::span<const double> positions) {
    double energy = 0.0;
    const std::span<const Complex> density(problem.density_g);
    const std::span<const Complex> vxc(problem.vxc_g);
    for (std::size_t kappa = 0; kappa < problem.species.size(); ++kappa) {
        const SpeciesBlock& block = problem.species[kappa];
        energy += form_factor_energy(problem, kappa, std::span<const Complex>(block.vloc), density,
                                     positions);
        energy += form_factor_energy(problem, kappa, std::span<const Complex>(block.core), vxc,
                                     positions);
    }
    // KB：E = (1/Ω)Σ_k w_k Σ_n f_n A†CA，A = P†ψ（P 由生产 calc_pwproj + 测试侧置换产出）。
    const std::vector<adm_test::KbSpeciesInput> species_inputs =
        make_problem_species_inputs(problem);
    for (const KBlock& kblock : problem.kpoints) {
        const adm_test::KbProjection projection =
            adm_test::build_kb_projection(species_inputs, positions, kblock.gk);
        if (projection.rank == 0U) {
            continue;
        }
        const std::size_t ng_k = kblock.gk.size() / 3;
        const std::size_t nband = kblock.occupations.size();
        double total = 0.0;
        for (std::size_t band = 0; band < nband; ++band) {
            std::vector<Complex> amplitude(projection.rank, Complex{});
            for (std::size_t ig = 0; ig < ng_k; ++ig) {
                for (std::size_t source = 0; source < projection.rank; ++source) {
                    amplitude[source] +=
                        std::conj(projection.projectors[ig * projection.rank + source]) *
                        kblock.wfc[band * ng_k + ig];
                }
            }
            double quadratic = 0.0;
            for (std::size_t source = 0; source < projection.rank; ++source) {
                for (std::size_t target = 0; target < projection.rank; ++target) {
                    quadratic += projection.coupling[source * projection.rank + target] *
                                 (std::conj(amplitude[source]) * amplitude[target]).real();
                }
            }
            total += kblock.occupations[band] * quadratic;
        }
        energy += kblock.weight * total / problem.volume;
    }
    // Ewald：同一 cell / 电荷 / cutoff。
    const std::span<const double> cell(problem.cell.data(), 9);
    const std::size_t g_capacity =
        std::max<std::size_t>(adm::ewald_g_capacity(cell, problem.cutoff_rho_hartree), 1);
    double charge_total = 0.0;
    for (const double charge : problem.charges) {
        charge_total += charge;
    }
    const double g_max = std::sqrt(2.0 * problem.cutoff_rho_hartree);
    double alpha = -1.0;
    EXPECT_EQ(adm::select_ewald_alpha(charge_total, g_max, alpha), adm::EwaldStatus::OK);
    const std::size_t pair_capacity =
        std::max<std::size_t>(adm::ewald_pair_capacity(cell, alpha, problem.natom), 1);
    std::vector<double> ewald_cart(3 * g_capacity);
    std::vector<double> ewald_squared(g_capacity);
    std::vector<Complex> ewald_structure(g_capacity);
    std::vector<double> pair_vectors(3 * pair_capacity);
    std::vector<double> pair_distances(pair_capacity);
    std::vector<double> pair_products(pair_capacity);
    double ewald_energy = 0.0;
    EXPECT_EQ(adm::calc_ewald_energy(
                  cd, cell, positions, problem.charges, problem.cutoff_rho_hartree, alpha,
                  std::span<double>(ewald_cart.data(), ewald_cart.size()),
                  std::span<double>(ewald_squared.data(), ewald_squared.size()),
                  std::span<Complex>(ewald_structure.data(), ewald_structure.size()),
                  std::span<double>(pair_vectors.data(), pair_vectors.size()),
                  std::span<double>(pair_distances.data(), pair_distances.size()),
                  std::span<double>(pair_products.data(), pair_products.size()), ewald_energy),
              adm::EwaldStatus::OK);
    return energy + ewald_energy;
}

std::vector<double> finite_difference_force(const ForcesCase& problem,
                                            const adm::CommunicationDomain& cd,
                                            std::span<const double> positions, double step) {
    std::vector<double> force(problem.natom * 3, 0.0);
    std::vector<double> plus(positions.begin(), positions.end());
    std::vector<double> minus(positions.begin(), positions.end());
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            plus[atom * 3 + coordinate] += step;
            minus[atom * 3 + coordinate] -= step;
            const double energy_plus = frozen_energy(problem, cd, plus);
            const double energy_minus = frozen_energy(problem, cd, minus);
            force[atom * 3 + coordinate] = -(energy_plus - energy_minus) / (2.0 * step);
            plus[atom * 3 + coordinate] -= step;
            minus[atom * 3 + coordinate] += step;
        }
    }
    return force;
}

// =================================================================================
// 驻留 scope fixture：setup + prepare_* + staging 填充（Python 备料口径的测试替身）
// =================================================================================
class Resident {
public:
    explicit Resident(const ForcesCase& problem, bool single_species = false)
        : problem_(problem), single_species_(single_species) {
        build();
    }

    bool valid() const {
        return valid_;
    }

    adm::CpuCalculationContext& scope() {
        return scope_;
    }

    std::span<const std::int32_t> species_labels() const {
        return std::span<const std::int32_t>(species_labels_.data(), species_labels_.size());
    }

    std::span<const std::span<const int>> angular_views() const {
        return std::span<const std::span<const int>>(angular_views_.data(), angular_views_.size());
    }

    std::span<const std::uint8_t> presence() const {
        return std::span<const std::uint8_t>(presence_.data(), presence_.size());
    }

    std::span<const std::span<const double>> occupations() const {
        return std::span<const std::span<const double>>(occupation_views_.data(),
                                                        occupation_views_.size());
    }

    std::span<const double> kweights() const {
        return std::span<const double>(kweights_.data(), kweights_.size());
    }

    std::vector<double> result_buffer(double sentinel) const {
        return std::vector<double>(3U * problem_.natom, sentinel);
    }

    adm::ForcesStatus execute(std::span<double> force_result) {
        return adm::context_forces(scope_, species_labels(), angular_views(), presence(),
                                   occupations(), kweights(), -1.0, force_result);
    }

    //: G1 free-chain：从**同一批访问器**手工提取 58 参直调 calc_forces（不经包装）。
    adm::ForcesStatus execute_free_chain(std::span<double> force_result) {
        constexpr std::size_t MAX_K = 8;
        const std::size_t nk = scope_.nk();
        EXPECT_LE(nk, MAX_K);
        std::array<std::span<const Complex>, MAX_K> wfc_views{};
        std::array<std::span<const double>, MAX_K> shifted_views{};
        for (std::size_t ik = 0; ik < nk; ++ik) {
            const std::size_t ng_w = scope_.map_wave(ik).ngmax;
            const std::size_t occupied = occupation_views_[ik].size();
            wfc_views[ik] = std::span<const Complex>(scope_.wfc(ik).data(), occupied * ng_w);
            shifted_views[ik] = std::span<const double>(scope_.g_shifted(ik).data(), 3U * ng_w);
        }
        const std::span<const double> vxc_slab = scope_.potential_ready()
                                                     ? std::span<const double>(scope_.vxc_grid())
                                                     : std::span<const double>();
        return adm::calc_forces(
            scope_.comm(), scope_.partition_density(), scope_.map_density(), scope_.ngrid_x(),
            scope_.ngrid_y(), scope_.ngrid_z(), scope_.stick_columns_density(),
            std::span<const double, 9>(scope_.reciprocal().data(), 9U), scope_.lattice(),
            scope_.positions(), species_labels(), scope_.volume(), scope_.rho_grid(), vxc_slab,
            scope_.vloc_species_views(), scope_.core_species_views(), presence(), angular_views(),
            scope_.species_column_offsets(), scope_.kb_p_views(), scope_.kb_c_block_views(),
            scope_.forces_cutoff_rho_hartree(), -1.0, scope_.charges(),
            std::span<const std::span<const Complex>>(wfc_views.data(), nk), occupations(),
            std::span<const std::span<const double>>(shifted_views.data(), nk), kweights(),
            scope_.forces_grid_scratch(), scope_.forces_field_g(), scope_.forces_g_cart(),
            scope_.forces_g_squared(), scope_.forces_kinetic(), scope_.slab_work(),
            scope_.stick_work_density(), scope_.send_buf(), scope_.recv_buf(),
            scope_.plans_density(), scope_.validate_taken_density(),
            scope_.validate_locals_density(), scope_.validate_counts_density(), scope_.force_work(),
            scope_.force_component(), scope_.masked_positions(), scope_.ewald_g_cart(),
            scope_.ewald_g_squared(), scope_.ewald_charge_structure_factor(),
            scope_.kb_force_projection_local(), scope_.kb_force_projection(),
            scope_.kb_force_gradient_local(), scope_.kb_force_gradient(), force_result);
    }

    void poison_scratch() {
        const auto poison_real = [](std::span<double> values) {
            std::fill(values.begin(), values.end(), POISON_SCALAR);
        };
        const auto poison_complex = [](std::span<Complex> values) {
            std::fill(values.begin(), values.end(), POISON_COMPLEX);
        };
        poison_complex(scope_.forces_grid_scratch());
        poison_complex(scope_.forces_field_g());
        poison_real(scope_.forces_g_cart());
        poison_real(scope_.forces_g_squared());
        poison_real(scope_.forces_kinetic());
        poison_real(scope_.force_work());
        poison_real(scope_.force_component());
        poison_real(scope_.masked_positions());
        poison_real(scope_.ewald_g_cart());
        poison_real(scope_.ewald_g_squared());
        poison_complex(scope_.ewald_charge_structure_factor());
        poison_complex(scope_.kb_force_projection_local());
        poison_complex(scope_.kb_force_projection());
        poison_complex(scope_.kb_force_gradient_local());
        poison_complex(scope_.kb_force_gradient());
        // ADR-0079 D3：布局校验工作区也注入脏值（校验函数自清自写，结果必须逐位不变）。
        std::fill(scope_.validate_taken_density().begin(), scope_.validate_taken_density().end(),
                  char{7});
        std::fill(scope_.validate_locals_density().begin(), scope_.validate_locals_density().end(),
                  std::size_t{0xDEADBEEFULL});
        std::fill(scope_.validate_counts_density().begin(), scope_.validate_counts_density().end(),
                  std::size_t{0xDEADBEEFULL});
    }

    void refill_staging() {
        fill_staging();
        fill_kb();
    }

    //: G6 退化：逐 k 占据带数清零（wfc 前缀为空 ⇒ KB 分项恒 0）。
    void clear_occupations() {
        for (std::size_t ik = 0; ik < occupation_views_.size(); ++ik) {
            occupation_views_[ik] = std::span<const double>();
        }
    }

    std::size_t natom() const {
        return problem_.natom;
    }

private:
    void build() {
        const std::vector<double> k_cart = k_cart_of(problem_.name);
        if (k_cart.size() != 3U * problem_.kpoints.size()) {
            valid_ = false;
            return;
        }
        scope_.init(1);
        scope_.setup(std::span<const double>(problem_.cell.data(), 9), problem_.cutoff_kinetic,
                     k_cart);
        if (scope_.ngrid_x() != problem_.ngrid_x || scope_.ngrid_y() != problem_.ngrid_y ||
            scope_.ngrid_z() != problem_.ngrid_z || scope_.nk() != problem_.kpoints.size()) {
            valid_ = false;
            return;
        }

        std::size_t max_nband = 1;
        for (std::size_t ik = 0; ik < problem_.kpoints.size(); ++ik) {
            const KBlock& block = problem_.kpoints[ik];
            occupation_views_.emplace_back(block.occupations.data(), block.occupations.size());
            kweights_.push_back(block.weight);
            max_nband = std::max(max_nband, block.occupations.size());
        }
        const std::size_t nspecies = single_species_ ? 1U : problem_.species.size();
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            const SpeciesBlock& block = problem_.species[kappa];
            angular_views_.emplace_back(block.angular.data(), block.angular.size());
            presence_.push_back(block.core.empty() ? std::uint8_t{0} : std::uint8_t{1});
            radial_sizes_.push_back(block.mesh_r.size());
        }
        if (!single_species_) {
            species_labels_ = problem_.species_index;
        }

        // prepare_kb 只用于把 T3a 的 kb_ready 置位（forces 的 KB scratch 独立于 T3a kb_p/kb_c）。
        std::vector<int> angular_per_atom;
        for (std::size_t atom = 0; atom < problem_.natom; ++atom) {
            const std::size_t kappa =
                single_species_ ? 0U : static_cast<std::size_t>(problem_.species_index[atom]);
            const SpeciesBlock& block = problem_.species[kappa];
            angular_per_atom.insert(angular_per_atom.end(), block.angular.begin(),
                                    block.angular.end());
        }
        scope_.prepare_eigensolve(max_nband, 2);
        // 生产口径（_reference.py::_flat_angular）：逐原子角动量平铺 + natom=1 得到全系统列秩。
        scope_.prepare_kb(angular_per_atom, 1);
        scope_.prepare_potential();
        scope_.prepare_forces(
            problem_.natom,
            std::span<const std::span<const int>>(angular_views_.data(), angular_views_.size()),
            std::span<const std::size_t>(radial_sizes_.data(), radial_sizes_.size()), presence(),
            species_labels_, problem_.cutoff_rho_hartree);
        prepare_pwproj_inputs();
        fill_staging();
        fill_kb();
    }

    //: 备料 pwproj 径向 staging + KB 列序置换表（驻留侧算 P 的生产路径）。
    void prepare_pwproj_inputs() {
        species_inputs_ = make_problem_species_inputs(problem_, single_species_);
        const std::size_t nspecies = species_inputs_.size();
        channels_by_species_.clear();
        std::vector<std::vector<int>> angular_channels(nspecies);
        std::vector<std::vector<int>> radial_indices(nspecies);
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            channels_by_species_.push_back(
                adm_test::make_kb_channels(species_inputs_[kappa].angular_momenta));
            angular_channels[kappa] = channels_by_species_.back().angular;
            radial_indices[kappa] = channels_by_species_.back().radial_index;
        }
        std::vector<std::span<const int>> angular_spans;
        std::vector<std::span<const int>> index_spans;
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            angular_spans.emplace_back(angular_channels[kappa]);
            index_spans.emplace_back(radial_indices[kappa]);
        }
        std::vector<std::size_t> radial_sizes;
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            radial_sizes.push_back(species_inputs_[kappa].grid_radius.size());
        }
        scope_.prepare_pwproj(problem_.natom, angular_spans, index_spans, radial_sizes);
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            const adm_test::KbSpeciesInput& input = species_inputs_[kappa];
            const adm_test::KbChannels& channels = channels_by_species_[kappa];
            const std::size_t nmesh = input.grid_radius.size();
            std::span<double> radial = scope_.pwproj_radial(kappa);
            for (std::size_t channel = 0; channel < channels.angular.size(); ++channel) {
                const std::size_t projector = channels.projector[channel];
                for (std::size_t index = 0; index < nmesh; ++index) {
                    radial[channel * nmesh + index] = input.beta_radial[projector * nmesh + index];
                }
            }
            std::copy(input.grid_radius.begin(), input.grid_radius.end(),
                      scope_.pwproj_grid_radius(kappa).begin());
            std::copy(input.grid_weights.begin(), input.grid_weights.end(),
                      scope_.pwproj_grid_weights(kappa).begin());
        }
        scope_.prepare_kb_from_pwproj(adm_test::build_kb_columns(species_inputs_, problem_.natom));
    }

    //: 驻留侧算 P（生产 wrapper）覆盖写 kb_p(ik)，并填 C（测试侧 δ_ab·D_ij 块组装）。
    void fill_kb() {
        for (std::size_t ik = 0; ik < scope_.nk(); ++ik) {
            adm::context_kb_from_pwproj(scope_, ik);
        }
        const std::vector<double> coupling = adm_test::build_kb_coupling(species_inputs_);
        // 25e-3b：全矩阵适配器已删 ⇒ 测试侧按物种列偏移切块、逐块走 push_kb_c_block。
        const std::vector<std::vector<double>> blocks =
            adm_test::split_kb_blocks(coupling, scope_.species_column_offsets());
        for (std::size_t kappa = 0; kappa < blocks.size(); ++kappa) {
            scope_.push_kb_c_block(kappa, blocks[kappa]);
        }
    }

    void fill_staging() {
        std::copy(problem_.positions.begin(), problem_.positions.end(), scope_.positions().begin());
        std::copy(problem_.charges.begin(), problem_.charges.end(), scope_.charges().begin());
        // D 组径向四槽（beta_radial/projector_coupling/grid_radius/grid_weights）在 threads 侧
        // 零读写（25d-3b）：径向表已由 prepare_pwproj 走 F 组，此处删除旧死写。
        // ρ_total / v_xc：Python 侧 staging 角色（一次 numpy 回填，非热点）。
        const adm::FftGridRankPartition& partition = scope_.partition_density();
        const std::size_t planes = scope_.ngrid_x() * scope_.ngrid_y();
        const std::size_t start = partition.plane_start[partition.irank] * planes;
        const std::size_t count = partition.nplane_local * planes;
        std::copy(problem_.rho_grid.begin() + static_cast<std::ptrdiff_t>(start),
                  problem_.rho_grid.begin() + static_cast<std::ptrdiff_t>(start + count),
                  scope_.rho_grid().begin());
        std::copy(problem_.vxc_grid.begin() + static_cast<std::ptrdiff_t>(start),
                  problem_.vxc_grid.begin() + static_cast<std::ptrdiff_t>(start + count),
                  scope_.vxc_grid().begin());

        // 密度 fullmesh 行序：本 rank 行 → golden 全局行（raw 网格下标互查）。
        std::map<GridKey, std::size_t> density_rows;
        for (std::size_t row = 0; row < problem_.ng(); ++row) {
            density_rows[grid_key_of_signed(problem_, problem_.triples[row * 3 + 0],
                                            problem_.triples[row * 3 + 1],
                                            problem_.triples[row * 3 + 2])] = row;
        }
        const adm::PlanewaveParallelMapping& density_map = scope_.map_density();
        const std::size_t ng_density = scope_.ng_local_density();
        if (density_map.ngmax != ng_density || ng_density > problem_.ng()) {
            valid_ = false;
            return;
        }
        density_rows_.assign(ng_density, 0U);
        for (std::size_t row = 0; row < ng_density; ++row) {
            const GridKey key = grid_key_of_signed(
                problem_, density_map.g_miller_index[row * 3 + 0],
                density_map.g_miller_index[row * 3 + 1], density_map.g_miller_index[row * 3 + 2]);
            const auto found = density_rows.find(key);
            if (found == density_rows.end()) {
                valid_ = false;
                return;
            }
            density_rows_[row] = found->second;
        }
        for (std::size_t kappa = 0; kappa < angular_views_.size(); ++kappa) {
            const SpeciesBlock& block = problem_.species[kappa];
            std::span<Complex> vloc = scope_.vloc_form_factor(kappa);
            for (std::size_t row = 0; row < ng_density; ++row) {
                vloc[row] = block.vloc[density_rows_[row]];
            }
            if (!block.core.empty()) {
                std::span<Complex> core = scope_.core_form_factor(kappa);
                for (std::size_t row = 0; row < ng_density; ++row) {
                    core[row] = block.core[density_rows_[row]];
                }
            }
        }

        // 逐 k 球行：本 rank 行 → golden 行（G = gk − k 的整数三元组）。
        const std::vector<double> k_cart = k_cart_of(problem_.name);
        wave_rows_.clear();
        for (std::size_t ik = 0; ik < scope_.nk(); ++ik) {
            const KBlock& block = problem_.kpoints[ik];
            const std::size_t ng_global = block.gk.size() / 3;
            std::map<GridKey, std::size_t> golden_rows;
            for (std::size_t row = 0; row < ng_global; ++row) {
                double cartesian[3] = {0.0, 0.0, 0.0};
                for (std::size_t component = 0; component < 3; ++component) {
                    cartesian[component] =
                        block.gk[row * 3 + component] - k_cart[ik * 3 + component];
                }
                golden_rows[grid_key_of_cartesian(problem_, cartesian)] = row;
            }
            const adm::PlanewaveParallelMapping& map = scope_.map_wave(ik);
            const std::size_t ng_w = map.ngmax;
            std::vector<std::size_t> rows(ng_w, 0U);
            std::span<Complex> wavefunction = scope_.wfc(ik);
            std::fill(wavefunction.begin(), wavefunction.end(), Complex(0.0, 0.0));
            std::span<double> shifted = scope_.g_shifted(ik);
            const std::size_t nband = block.occupations.size();
            for (std::size_t ig = 0; ig < ng_w; ++ig) {
                const GridKey key = grid_key_of_signed(problem_, map.g_miller_index[ig * 3 + 0],
                                                       map.g_miller_index[ig * 3 + 1],
                                                       map.g_miller_index[ig * 3 + 2]);
                const auto found = golden_rows.find(key);
                if (found == golden_rows.end()) {
                    valid_ = false;
                    return;
                }
                rows[ig] = found->second;
                const std::size_t source = found->second;
                for (std::size_t band = 0; band < nband; ++band) {
                    wavefunction[band * ng_w + ig] = block.wfc[band * ng_global + source];
                }
                for (std::size_t component = 0; component < 3; ++component) {
                    shifted[ig * 3 + component] = block.gk[source * 3 + component];
                }
            }
            wave_rows_.push_back(std::move(rows));
        }
    }

    const ForcesCase& problem_;
    bool single_species_ = false;
    bool valid_ = true;
    adm::CpuCalculationContext scope_;
    std::vector<adm_test::KbSpeciesInput> species_inputs_;
    std::vector<adm_test::KbChannels> channels_by_species_;
    std::vector<std::span<const double>> occupation_views_;
    std::vector<double> kweights_;
    std::vector<std::span<const int>> angular_views_;
    std::vector<std::uint8_t> presence_;
    std::vector<std::size_t> radial_sizes_;
    std::vector<std::int32_t> species_labels_;
    std::vector<std::size_t> density_rows_;
    std::vector<std::vector<std::size_t>> wave_rows_;
};

// =================================================================================
// G1：包装 vs 手工 free-chain **逐位**一致（staging/scratch 先 POISON 证消费/覆盖写）
// =================================================================================
TEST(ContextForces, WrapperMatchesFreeChain) {
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const std::string& name : replayable_case_names()) {
        const ForcesCase problem = load_case(name);
        Resident resident(problem);
        ASSERT_TRUE(resident.valid()) << name;

        resident.poison_scratch();
        std::vector<double> wrapped = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(wrapped), adm::ForcesStatus::OK) << name;

        resident.poison_scratch();
        std::vector<double> free_chain = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute_free_chain(free_chain), adm::ForcesStatus::OK) << name;

        std::size_t mismatches = 0;
        for (std::size_t index = 0; index < wrapped.size(); ++index) {
            mismatches += wrapped[index] == free_chain[index] ? 0U : 1U;
        }
        EXPECT_EQ(mismatches, 0U) << name << " 包装与 free-chain 不逐位相等";
        // scratch 被核写（POISON 不残留），且结果不是 POISON 传播出来的垃圾。
        for (const double value : wrapped) {
            EXPECT_TRUE(std::isfinite(value)) << name;
            EXPECT_NE(value, SENTINEL) << name;
        }
        EXPECT_LT(max_deviation(wrapped, problem.force_total),
                  tol * std::max(1.0, largest_magnitude(problem.force_total)))
            << name;
    }
}

// =================================================================================
// G2：端到端对未修改 Python 参考 + 冻结场 FD 硬门（纯 h² ratio）
// =================================================================================
TEST(ContextForces, EndToEndVsPython) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const std::string& name : replayable_case_names()) {
        const ForcesCase problem = load_case(name);
        Resident resident(problem);
        ASSERT_TRUE(resident.valid()) << name;
        std::vector<double> force = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(force), adm::ForcesStatus::OK) << name;
        const double deviation = max_deviation(force, problem.force_total);
        if (cd.rank() == 0) {
            std::cout << "[ context forces ] " << name << "  ranks=" << cd.size()
                      << "  max|F|=" << largest_magnitude(force) << "  max dev=" << deviation
                      << std::endl;
        }
        EXPECT_LT(deviation, tol * std::max(1.0, largest_magnitude(problem.force_total))) << name;
    }
}

TEST(ContextForces, FrozenFieldFiniteDifference) {
    const adm::CommunicationDomain& cd = world();
    for (const std::string name : {"si_gamma", "triclinic_multi_atom"}) {
        const ForcesCase problem = load_case(name);
        Resident resident(problem);
        ASSERT_TRUE(resident.valid()) << name;
        std::vector<double> total = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(total), adm::ForcesStatus::OK) << name;
        const std::vector<double> coarse =
            finite_difference_force(problem, cd, problem.positions, FD_STEP_COARSE);
        const std::vector<double> tight =
            finite_difference_force(problem, cd, problem.positions, FD_STEP_TIGHT);
        const double error_coarse = max_deviation(total, coarse);
        const double error_tight = max_deviation(total, tight);
        const double ratio = error_coarse / error_tight;
        if (cd.rank() == 0) {
            std::cout << "[ context forces fd ] " << name << "  err(h)=" << error_coarse
                      << "  err(h/2)=" << error_tight << "  ratio=" << ratio << std::endl;
        }
        EXPECT_LT(error_coarse, FD_COARSE_TOL) << name;
        EXPECT_GT(ratio, FD_RATIO_LOW) << name;
        EXPECT_LT(ratio, FD_RATIO_HIGH) << name;
    }
}

// =================================================================================
// G3：热路径零堆分配（无 applier 豁免 ⇒ 恰等于 free-chain）+ prepare 一次分配 + 脏值复用
// =================================================================================
TEST(ContextForces, ZeroHotPathAlloc) {
    const ForcesCase problem = load_case("si_gamma");

    // prepare 一次性把 D 组建好（含 staging/scratch/span 表）。
    std::size_t prepare_allocations = 0;
    std::size_t outstanding = 0;
    {
        AllocationProbe probe;
        {
            Resident lifetime(problem);
            ASSERT_TRUE(lifetime.valid());
            prepare_allocations = probe.count();
        }
        outstanding = probe.outstanding();
    }
    EXPECT_GT(prepare_allocations, 0U) << "prepare_forces 必须一次性建好驻留缓冲";
    EXPECT_EQ(outstanding, 0U) << "scope 析构后不得有未释放的驻留分配";

    Resident resident(problem);
    ASSERT_TRUE(resident.valid());
    std::vector<double> warm = resident.result_buffer(SENTINEL);
    ASSERT_EQ(resident.execute(warm), adm::ForcesStatus::OK); // 预热（FFTW/MPI 惰性初始化）
    const std::vector<double> clean = warm;

    std::size_t wrapper_allocations = 0;
    {
        AllocationProbe probe;
        EXPECT_EQ(resident.execute(warm), adm::ForcesStatus::OK);
        wrapper_allocations = probe.count();
    }
    std::size_t free_allocations = 0;
    {
        AllocationProbe probe;
        EXPECT_EQ(resident.execute_free_chain(warm), adm::ForcesStatus::OK);
        free_allocations = probe.count();
    }
    if (world().rank() == 0) {
        std::cout << "[ context forces allocation probe ] wrapper=" << wrapper_allocations
                  << "  free_chain=" << free_allocations << std::endl;
    }
    EXPECT_EQ(wrapper_allocations, 0U)
        << "forces 装配热路径分配 " << wrapper_allocations << " ≠ 0（ADR-0079 D4 全零门）";
    EXPECT_EQ(wrapper_allocations, free_allocations)
        << "包装的驻留 span 表刷新必须零堆分配（与 free-chain 同口径）";

    // 脏 scratch 复用：全填 POISON 后重算，结果与干净运行**逐位**一致。
    resident.poison_scratch();
    ASSERT_EQ(resident.execute(warm), adm::ForcesStatus::OK);
    for (std::size_t index = 0; index < clean.size(); ++index) {
        EXPECT_EQ(warm[index], clean[index]) << "index " << index;
    }
}

// =================================================================================
// G4：staging 真被消费（取错物种/错 UPF 量/错 k/ρ 扰动）+ 覆盖写 + presence=0 空 core
// =================================================================================
TEST(ContextForces, StagingConsumption) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    Resident resident(problem);
    ASSERT_TRUE(resident.valid());
    adm::CpuCalculationContext& scope = resident.scope();

    std::vector<double> baseline = resident.result_buffer(SENTINEL);
    ASSERT_EQ(resident.execute(baseline), adm::ForcesStatus::OK);
    EXPECT_LT(max_deviation(baseline, problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
    const double scale = largest_magnitude(problem.force_total);

    const auto deviation_after = [&](const std::vector<double>& candidate) {
        return max_deviation(candidate, baseline);
    };

    // ① 取错物种 form factor：vloc(0) ↔ vloc(1) 互换 ⇒ 局域力必然变。
    {
        std::vector<Complex> saved0(scope.vloc_form_factor(0).begin(),
                                    scope.vloc_form_factor(0).end());
        std::copy(scope.vloc_form_factor(1).begin(), scope.vloc_form_factor(1).end(),
                  scope.vloc_form_factor(0).begin());
        std::copy(saved0.begin(), saved0.end(), scope.vloc_form_factor(1).begin());
        std::vector<double> mutated = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(mutated), adm::ForcesStatus::OK);
        const double gap = deviation_after(mutated);
        if (cd.rank() == 0) {
            std::cout << "[ staging wrong species ] gap=" << gap << "  scale=" << scale
                      << std::endl;
        }
        EXPECT_GT(gap, MUTATION_RELATIVE_GAP * scale);
        resident.refill_staging();
    }
    // ② 取错耦合矩阵：逐物种耦合块缩放 ⇒ KB 力变（块已是消费输入）。
    {
        for (std::size_t kappa = 0; kappa < scope.kb_c_block_count(); ++kappa) {
            for (double& value : scope.kb_c_block(kappa)) {
                value *= 0.5;
            }
        }
        std::vector<double> mutated = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(mutated), adm::ForcesStatus::OK);
        const double gap = deviation_after(mutated);
        if (cd.rank() == 0) {
            std::cout << "[ staging scaled kb_c ] gap=" << gap << "  scale=" << scale << std::endl;
        }
        EXPECT_GT(gap, MUTATION_RELATIVE_GAP * scale);
        resident.refill_staging();
    }
    // ③ 驻留 kb_p 置零 ⇒ KB 分项消失（P 已是消费输入；生产由 context_kb_from_pwproj 填）。
    {
        for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
            std::fill(scope.kb_p(ik).begin(), scope.kb_p(ik).end(), Complex{});
        }
        std::vector<double> mutated = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(mutated), adm::ForcesStatus::OK);
        EXPECT_GT(deviation_after(mutated), MUTATION_RELATIVE_GAP * scale);
        resident.refill_staging();
    }
    // ④ ρ_total staging 扰动 ⇒ 局域力变（不是从别处偷偷算 ρ）。
    {
        for (double& value : scope.rho_grid()) {
            value *= 1.5;
        }
        std::vector<double> mutated = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(mutated), adm::ForcesStatus::OK);
        const double gap = deviation_after(mutated);
        if (cd.rank() == 0) {
            std::cout << "[ staging perturbed rho ] gap=" << gap << "  scale=" << scale
                      << std::endl;
        }
        EXPECT_GT(gap, MUTATION_RELATIVE_GAP * scale);
        resident.refill_staging();
    }
    // ⑤ force_result 覆盖写：第二调用不残留调用前内容。
    {
        std::vector<double> mutated = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(mutated), adm::ForcesStatus::OK);
        for (const double value : mutated) {
            EXPECT_NE(value, SENTINEL);
        }
    }
    // ⑥ presence=0 的物种 core 视图**空**（核契约）。
    EXPECT_TRUE(scope.core_form_factor(0).empty());
    EXPECT_FALSE(scope.core_form_factor(1).empty());

    // ⑦ 错 k 行：清空第 0 k 的 wfc 前缀（KB 分项对该 k 消失）⇒ 总力变。
    {
        const ForcesCase multiprojector = load_case("h_multiprojector");
        Resident two_k(multiprojector);
        ASSERT_TRUE(two_k.valid());
        std::vector<double> reference = two_k.result_buffer(SENTINEL);
        ASSERT_EQ(two_k.execute(reference), adm::ForcesStatus::OK);
        std::span<Complex> wavefunction = two_k.scope().wfc(0);
        std::fill(wavefunction.begin(), wavefunction.end(), Complex(0.0, 0.0));
        std::vector<double> mutated = two_k.result_buffer(SENTINEL);
        ASSERT_EQ(two_k.execute(mutated), adm::ForcesStatus::OK);
        const double reference_scale = largest_magnitude(reference);
        const double gap = max_deviation(mutated, reference);
        if (cd.rank() == 0) {
            std::cout << "[ staging wrong k rows ] gap=" << gap << "  scale=" << reference_scale
                      << std::endl;
        }
        EXPECT_GT(gap, MUTATION_RELATIVE_GAP * reference_scale);
    }
}

// =================================================================================
// G5：prepare/setup 守卫（death test；MPI 活跃合法 skip 循 T3a/T3b 先例）
// =================================================================================
TEST(ContextForces, PrepareGuard) {
    const adm::CommunicationDomain domain;
    if (domain.size() != 1) {
        GTEST_SKIP() << "prepare 守卫 death test 只在单进程钉（MPI 多进程 forked 子进程不稳定）";
    }
    const std::vector<double> lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.31, -0.47, 0.23};
    const std::vector<int> angular = {0, 0, 1};
    const std::vector<std::span<const int>> angular_views = {angular};
    const std::vector<std::size_t> mesh_sizes = {4};
    const std::vector<std::uint8_t> presence = {0};
    const std::vector<std::int32_t> labels = {0, 0};
    const std::vector<std::uint8_t> presence_values = {0};
    const std::vector<double> occupations = {1.0, 0.5};
    const std::vector<std::span<const double>> occupation_views = {occupations};
    const std::vector<double> weights = {1.0};
    constexpr std::size_t NBAND = 2;

    // ① 未 setup 直接调包装。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            std::vector<double> force(6, 0.0);
            adm::context_forces(scope, labels, angular_views, presence_values, occupation_views,
                                weights, -1.0, force);
        },
        "");
    // ② setup 后未 prepare_forces（eigensolve/kb 已备）。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_kb(angular, 2);
            std::vector<double> force(6, 0.0);
            adm::context_forces(scope, labels, angular_views, presence_values, occupation_views,
                                weights, -1.0, force);
        },
        "");
    // ③ prepare_forces 缺 eigensolve/kb 前置。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 1.0, k_cart);
            scope.prepare_forces(2, angular_views, mesh_sizes, presence, labels, 4.0);
        },
        "");
    // ④ setup 重跑（k 变）令 forces_ready 失效 ⇒ 拒。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_kb(angular, 2);
            scope.prepare_forces(2, angular_views, mesh_sizes, presence, labels, 4.0);
            std::vector<double> other_k(3, 0.0);
            other_k[0] = -0.31;
            other_k[1] = 0.47;
            other_k[2] = -0.23;
            scope.setup(lattice, 1.0, other_k);
            std::vector<double> force(6, 0.0);
            adm::context_forces(scope, labels, angular_views, presence_values, occupation_views,
                                weights, -1.0, force);
        },
        "");
    // ⑤ occupations outer ≠ nk。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_kb(angular, 2);
            scope.prepare_forces(2, angular_views, mesh_sizes, presence, labels, 4.0);
            std::vector<double> force(6, 0.0);
            adm::context_forces(scope, labels, angular_views, presence_values,
                                std::span<const std::span<const double>>(), weights, -1.0, force);
        },
        "");
    // ⑥ force_result 尺寸错。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 1.0, k_cart);
            scope.prepare_eigensolve(NBAND, 2);
            scope.prepare_kb(angular, 2);
            scope.prepare_forces(2, angular_views, mesh_sizes, presence, labels, 4.0);
            std::vector<double> force(5, 0.0);
            adm::context_forces(scope, labels, angular_views, presence_values, occupation_views,
                                weights, -1.0, force);
        },
        "");
}

// =================================================================================
// G6：退化集合（空 occupations / 单袋 list-of-1 / 零本地行 rank）+ 覆盖写
// =================================================================================
TEST(ContextForces, ResidentForcesStep) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);

    // ① 空 occupations（nb_occ=0）：KB 分项恒 0，其余照常。
    {
        const ForcesCase problem = load_case("two_species_scatter");
        Resident resident(problem);
        ASSERT_TRUE(resident.valid());
        resident.clear_occupations();
        std::vector<double> force = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(force), adm::ForcesStatus::OK);
        const std::vector<double> expected =
            difference_of(problem.force_total, problem.force_nonlocal);
        EXPECT_LT(max_deviation(force, expected), tol * std::max(1.0, largest_magnitude(expected)));
        std::vector<double> free_chain = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute_free_chain(free_chain), adm::ForcesStatus::OK);
        EXPECT_EQ(max_deviation(force, free_chain), 0.0);
    }

    // ② 单袋形态（species_index 空、outer 长度 1）覆盖全原子。
    {
        const ForcesCase problem = load_case("si_gamma");
        Resident resident(problem, true);
        ASSERT_TRUE(resident.valid());
        EXPECT_TRUE(resident.species_labels().empty());
        EXPECT_EQ(resident.scope().forces_nspecies(), 1U);
        std::vector<double> force = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(force), adm::ForcesStatus::OK);
        EXPECT_LT(max_deviation(force, problem.force_total),
                  tol * std::max(1.0, largest_magnitude(problem.force_total)));
    }

    // ③ 每用例：零本地行/零本地 k 球行 rank 仍按同一序进入集合通信（结果仍对 Python 参考）。
    for (const std::string& name : replayable_case_names()) {
        const ForcesCase problem = load_case(name);
        Resident resident(problem);
        ASSERT_TRUE(resident.valid()) << name;
        const adm::CpuCalculationContext& scope = resident.scope();
        std::size_t local_zero_density = scope.map_density().ngmax == 0 ? 1U : 0U;
        std::size_t global_zero_density = 0;
        adm::allreduce(cd, &local_zero_density, &global_zero_density, 1);
        std::size_t local_zero_wave = 0U;
        for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
            local_zero_wave += scope.map_wave(ik).ngmax == 0 ? 1U : 0U;
        }
        std::size_t global_zero_wave = 0;
        adm::allreduce(cd, &local_zero_wave, &global_zero_wave, 1);
        if (cd.rank() == 0) {
            std::cout << "[ zero-row ranks ] " << name << "  density=" << global_zero_density << "/"
                      << cd.size() << "  wave_k=" << global_zero_wave << std::endl;
        }
        std::vector<double> force = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(force), adm::ForcesStatus::OK) << name;
        EXPECT_LT(max_deviation(force, problem.force_total),
                  tol * std::max(1.0, largest_magnitude(problem.force_total)))
            << name;

        // 覆盖写 + 重复调用稳定性（scratch/场被复用；第二次结果逐位一致）。
        std::vector<double> again = resident.result_buffer(SENTINEL);
        ASSERT_EQ(resident.execute(again), adm::ForcesStatus::OK) << name;
        EXPECT_EQ(max_deviation(force, again), 0.0) << name;
    }
}

} // namespace
