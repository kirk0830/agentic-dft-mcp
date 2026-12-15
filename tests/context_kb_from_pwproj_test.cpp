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
#include <map>
#include <span>
#include <string>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/kb.h"

#include "allocation_probe.h"
#include "kb_projection_support.h"

// wave-14/25d-1 + 25f-2：KB 序投影子 P 的**驻留侧就地算**（pwproj 输出 → 列序置换 → 既有 kb_p
// 槽）。 本文件钉住： ① 对 Python `hamiltonian_gpu.Python KB 投影基准` 的 P
// **逐列**对照（tests/data/kb 既有
//    golden：Si 真 β natom=2 多 k 含 Γ、H 同 l 多投影子 [0,0,1] natom=2、G+k=0 退化行），
//    判据沿 kb_test 的 1e-12 / 地板 1e-12；
// ② 多物种袋（真实 Si + 真实 H）逐物种块 = 该物种单袋 `Python KB 投影基准` 的列块首尾相接
//    （该 C++ 分解已由 ① 的同一批 golden 钉死在 Python oracle 上），逐列 ≤1e-12；
// ③ 置换表契约**手工钉死**（l → m → 该物种原子 → 投影子；多物种只挑该物种原子、跨块偏移），
//    单物种时是纯置换（源列恰为 0..ncol−1 的一个排列）；25f-2 起置换表由调用方（mapping 投影）
//    提供，C++ 只校验/存储/按表重排（测试侧 oracle 钉住契约列序）；
// ④ G+k=0 行的 l ≥ 1 列精确 0（与参考的精确 0 逐位一致）；空球 / 零秩退化不写不崩；
// ⑤ 备料期校验门（置换表长度 / 值域越界 / 非单射 / 秩不符）与调用守卫（death test）；
// ⑥ wrapper 零堆分配（AllocationProbe）、覆盖写 kb_p、scratch 毒化不影响结果、kb_c 不被触碰。
//
// 数据流（ADR-0053 自查）：小径向表下行 → C++ 在 g_shifted(ik) 驻留侧算 pwproj_p → **纯索引**
// 重排进 kb_p(ik)；本测试不跨边界搬 G 规模数据（golden 是测试侧对照物，非生产路径）。

namespace {

using Complex = std::complex<double>;

//: 对 Python oracle 的判据（沿 tests/kb_test.cpp：相对 1e-12 + 绝对地板 1e-12）。
constexpr double GOLDEN_TOL = 1e-12;
constexpr double GOLDEN_FLOOR = 1e-12;
//: wrapper 覆盖写/scratch 毒化哨兵（远超任何真实量）。
constexpr double POISON_SCALAR = 1.0e300;
constexpr Complex POISON_COMPLEX(1.0e300, -1.0e300);
constexpr Complex SENTINEL_COMPLEX(-12345.5, 6789.25);

#ifndef ADM_TEST_DATA_DIR
#define ADM_TEST_DATA_DIR "tests/data"
#endif

const adm::CommunicationDomain& world() {
    static const adm::CommunicationDomain DOMAIN;
    return DOMAIN;
}

// =================================================================================
// tests/data/kb golden（token 流；格式见 tests/data/kb/README.md）——内容只读，禁改
// =================================================================================
struct GoldenWavevector {
    std::string label;
    std::array<double, 3> k_cart{};
    std::size_t ng = 0;
    std::size_t rank = 0;
    std::vector<double> g_shifted;   // 3·ng
    std::vector<Complex> projectors; // ng·rank
};

struct Golden {
    std::vector<int> angular_momenta;
    std::size_t natom = 0;
    double cutoff = 0.0;
    std::array<double, 9> cell{};
    std::vector<double> atom_positions; // 3·natom
    std::size_t nmesh = 0;
    std::vector<double> grid_radius;        // nmesh
    std::vector<double> grid_weights;       // nmesh
    std::vector<double> beta_radial;        // nproj·nmesh（UPF 的 r·β(r) 原样）
    std::vector<double> projector_coupling; // nproj²
    std::vector<GoldenWavevector> wavevectors;
};

std::string golden_path(const char* name) {
    return std::string(ADM_TEST_DATA_DIR) + "/kb/" + name + "_p1.txt";
}

bool load_golden(const std::string& path, Golden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    std::size_t cursor = 0;
    auto read_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_int = [&read_token]() { return std::stoi(read_token()); };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_double_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = read_double();
        }
        return values;
    };
    auto read_complex_list = [&read_double](std::size_t count) {
        std::vector<Complex> values(count);
        for (Complex& value : values) {
            const double real = read_double();
            const double imaginary = read_double();
            value = Complex(real, imaginary);
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference" || key == "nrank") {
                read_token();
            } else if (key == "number_of_proj") {
                const std::size_t count = read_size();
                golden.angular_momenta.resize(count);
            } else if (key == "angular_momenta") {
                const std::size_t count = read_size();
                golden.angular_momenta.resize(count);
                for (int& value : golden.angular_momenta) {
                    value = read_int();
                }
            } else if (key == "natom") {
                golden.natom = read_size();
            } else if (key == "volume") {
                read_double();
            } else if (key == "cutoff") {
                golden.cutoff = read_double();
            } else if (key == "cell") {
                const std::vector<double> values = read_double_list(9);
                std::copy(values.begin(), values.end(), golden.cell.begin());
            } else if (key == "atom_positions") {
                golden.atom_positions = read_double_list(read_size());
            } else if (key == "nmesh") {
                golden.nmesh = read_size();
            } else if (key == "grid_radius") {
                golden.grid_radius = read_double_list(read_size());
            } else if (key == "grid_weights") {
                golden.grid_weights = read_double_list(read_size());
            } else if (key == "beta_radial") {
                golden.beta_radial = read_double_list(read_size());
            } else if (key == "projector_coupling") {
                golden.projector_coupling = read_double_list(read_size());
            } else if (key == "wavevector") {
                golden.wavevectors.emplace_back();
                golden.wavevectors.back().label = read_token();
            } else if (key == "k_cart") {
                if (golden.wavevectors.empty()) {
                    return false;
                }
                const std::vector<double> values = read_double_list(3);
                std::copy(values.begin(), values.end(), golden.wavevectors.back().k_cart.begin());
            } else if (key == "ng") {
                if (golden.wavevectors.empty()) {
                    return false;
                }
                golden.wavevectors.back().ng = read_size();
            } else if (key == "rank") {
                if (golden.wavevectors.empty()) {
                    return false;
                }
                golden.wavevectors.back().rank = read_size();
            } else if (key == "g_shifted") {
                if (golden.wavevectors.empty()) {
                    return false;
                }
                golden.wavevectors.back().g_shifted = read_double_list(read_size());
            } else if (key == "projectors") {
                if (golden.wavevectors.empty()) {
                    return false;
                }
                golden.wavevectors.back().projectors = read_complex_list(read_size());
            } else if (key == "channel_coupling") {
                read_double_list(read_size());
            } else if (key == "dense") {
                read_complex_list(read_size());
            } else {
                std::fprintf(stderr, "context_kb_from_pwproj_test: 未知键 %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "context_kb_from_pwproj_test: 解析异常 %s\n", error.what());
        return false;
    }
    if (golden.angular_momenta.size() * golden.angular_momenta.size() !=
        golden.projector_coupling.size()) {
        std::fprintf(stderr, "context_kb_from_pwproj_test: %s 的 D_ij 形状不符\n", path.c_str());
        return false;
    }
    const bool consistent =
        golden.atom_positions.size() == 3 * golden.natom &&
        golden.grid_radius.size() == golden.nmesh && golden.grid_weights.size() == golden.nmesh &&
        golden.beta_radial.size() == golden.angular_momenta.size() * golden.nmesh;
    return consistent && !golden.wavevectors.empty();
}

//: 逐通道 ζ（同 l 内 UPF β 的出现序号）——与 Python 备料 `_pwproj_channels` 同规则。
std::vector<int> radial_indices(const std::vector<int>& angular_momenta) {
    std::map<int, int> zeta_by_l;
    std::vector<int> indices(angular_momenta.size(), 0);
    for (std::size_t channel = 0; channel < angular_momenta.size(); ++channel) {
        const int angular_momentum = angular_momenta[channel];
        indices[channel] = zeta_by_l[angular_momentum]++;
    }
    return indices;
}

// =================================================================================
// 驻留 scope 构造（setup → eigensolve → kb → forces → pwproj → kb_from_pwproj 备料）
// =================================================================================
struct SpeciesStaging {
    std::vector<int> angular;
    std::vector<int> indices;
    std::size_t radial_size = 0;
    std::vector<double> radial; // angular.size()·radial_size（r·f 原样）
    std::vector<double> radius;
    std::vector<double> weights;
};

SpeciesStaging species_from_golden(const Golden& golden) {
    SpeciesStaging staging;
    staging.angular = golden.angular_momenta;
    staging.indices = radial_indices(golden.angular_momenta);
    staging.radial_size = golden.nmesh;
    staging.radial = golden.beta_radial;
    staging.radius = golden.grid_radius;
    staging.weights = golden.grid_weights;
    return staging;
}

//: KB 列秩平铺（生产口径：逐原子串接该原子物种的投影子表，natom=1 喂 prepare_kb）。
std::vector<int> flat_angular(const std::vector<SpeciesStaging>& species,
                              const std::vector<std::int32_t>& labels, std::size_t natom) {
    std::vector<int> flat;
    for (std::size_t atom = 0; atom < natom; ++atom) {
        const std::size_t kappa = labels.empty() ? 0U : static_cast<std::size_t>(labels[atom]);
        flat.insert(flat.end(), species[kappa].angular.begin(), species[kappa].angular.end());
    }
    return flat;
}

adm::CpuCalculationContext build_resident(const std::array<double, 9>& cell,
                                          const std::vector<double>& cutoff_and_k,
                                          std::size_t natom,
                                          const std::vector<SpeciesStaging>& species,
                                          const std::vector<std::int32_t>& labels) {
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(std::span<const double>(cell.data(), 9), cutoff_and_k[0],
                std::span<const double>(cutoff_and_k.data() + 1, cutoff_and_k.size() - 1));
    scope.prepare_eigensolve(1, 2);
    const std::vector<int> flat = flat_angular(species, labels, natom);
    scope.prepare_kb(flat, 1);

    std::vector<std::span<const int>> angular_views;
    std::vector<std::size_t> radial_sizes;
    std::vector<std::uint8_t> presence;
    for (const SpeciesStaging& staging : species) {
        angular_views.emplace_back(staging.angular.data(), staging.angular.size());
        radial_sizes.push_back(staging.radial_size);
        presence.push_back(0);
    }
    scope.prepare_forces(natom, angular_views, radial_sizes, presence, labels, 4.0);
    std::vector<std::span<const int>> index_views;
    for (const SpeciesStaging& staging : species) {
        index_views.emplace_back(staging.indices.data(), staging.indices.size());
    }
    scope.prepare_pwproj(natom, angular_views, index_views, radial_sizes);
    return scope;
}

void fill_species_staging(adm::CpuCalculationContext& scope,
                          const std::vector<SpeciesStaging>& species) {
    for (std::size_t kappa = 0; kappa < species.size(); ++kappa) {
        std::copy(species[kappa].radial.begin(), species[kappa].radial.end(),
                  scope.pwproj_radial(kappa).begin());
        std::copy(species[kappa].radius.begin(), species[kappa].radius.end(),
                  scope.pwproj_grid_radius(kappa).begin());
        std::copy(species[kappa].weights.begin(), species[kappa].weights.end(),
                  scope.pwproj_grid_weights(kappa).begin());
    }
}

void fill_positions(adm::CpuCalculationContext& scope, const std::vector<double>& positions) {
    std::copy(positions.begin(), positions.end(), scope.positions().begin());
}

//: 测试侧独立构造 mapping 列序投影表（25f-2 起 C++ 消费现成置换表；空 labels = 单物种）。
std::vector<std::size_t> mapping_columns(const std::vector<SpeciesStaging>& species,
                                         const std::vector<std::int32_t>& labels,
                                         std::size_t natom) {
    std::vector<std::size_t> result;
    std::size_t pwproj_block = 0U;
    for (std::size_t kappa = 0; kappa < species.size(); ++kappa) {
        std::vector<std::size_t> atoms;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const std::size_t label = labels.empty() ? 0U : static_cast<std::size_t>(labels[atom]);
            if (label == kappa) {
                atoms.push_back(atom);
            }
        }
        const std::vector<std::size_t> block =
            adm_test::build_kb_columns(species[kappa].angular, atoms, pwproj_block, natom);
        result.insert(result.end(), block.begin(), block.end());
        const std::vector<int>& angular = species[kappa].angular;
        for (std::size_t channel = 0; channel < angular.size(); ++channel) {
            pwproj_block += static_cast<std::size_t>(2 * angular[channel] + 1) * natom;
        }
    }
    return result;
}

//: golden 行的 G 整数三元组 → 本 rank 本地行映射（G = (G+k) − k；n_i = round(G·a_i/2π)）。
std::vector<std::size_t> golden_row_map(const adm::CpuCalculationContext& scope,
                                        const Golden& golden, const GoldenWavevector& entry,
                                        std::size_t ik, bool& complete) {
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    std::map<std::array<int, 3>, std::size_t> golden_rows;
    for (std::size_t row = 0; row < entry.ng; ++row) {
        std::array<int, 3> triple{};
        for (std::size_t lattice_row = 0; lattice_row < 3; ++lattice_row) {
            double product = 0.0;
            for (std::size_t component = 0; component < 3; ++component) {
                product += (entry.g_shifted[row * 3 + component] - entry.k_cart[component]) *
                           golden.cell[lattice_row * 3 + component];
            }
            triple[lattice_row] = static_cast<int>(std::llround(product / TWO_PI));
        }
        golden_rows[triple] = row;
    }
    const adm::PlanewaveParallelMapping& map = scope.map_wave(ik);
    std::vector<std::size_t> rows(map.ngmax, 0U);
    complete = true;
    for (std::size_t ig = 0; ig < rows.size(); ++ig) {
        const std::array<int, 3> triple{map.g_miller_index[ig * 3], map.g_miller_index[ig * 3 + 1],
                                        map.g_miller_index[ig * 3 + 2]};
        const auto found = golden_rows.find(triple);
        if (found == golden_rows.end()) {
            complete = false;
            return rows;
        }
        rows[ig] = found->second;
    }
    return rows;
}

void fill_shifted_from_golden(adm::CpuCalculationContext& scope, const GoldenWavevector& entry,
                              const std::vector<std::size_t>& rows, std::size_t ik) {
    const std::span<double> shifted = scope.g_shifted(ik);
    for (std::size_t ig = 0; ig < rows.size(); ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            shifted[ig * 3 + component] = entry.g_shifted[rows[ig] * 3 + component];
        }
    }
}

//: 测试侧独立推的 G+k（G 由本 rank 的 Miller 三元组 × 倒格矢给出）。
void fill_shifted_from_mapping(adm::CpuCalculationContext& scope, std::size_t ik,
                               std::span<const double> k_cart) {
    const adm::PlanewaveParallelMapping& map = scope.map_wave(ik);
    const std::span<const double> reciprocal = scope.reciprocal();
    std::span<double> shifted = scope.g_shifted(ik);
    for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            double value = 0.0;
            for (std::size_t lattice_row = 0; lattice_row < 3; ++lattice_row) {
                value += static_cast<double>(map.g_miller_index[ig * 3 + lattice_row]) *
                         reciprocal[lattice_row * 3 + component];
            }
            shifted[ig * 3 + component] = value + k_cart[component];
        }
    }
}

//: 参考分解：生产 `calc_pwproj` + 测试侧列序置换/C 块（kb_projection_support.h）。
std::vector<Complex>
reference_projectors(std::span<const double> beta_radial, std::span<const int> angular_momenta,
                     std::span<const double> projector_coupling, std::span<const double> positions,
                     std::span<const double> g_shifted, std::span<const double> grid_radius,
                     std::span<const double> grid_weights) {
    const std::size_t natom = positions.size() / 3;
    std::vector<std::size_t> atoms(natom);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        atoms[atom] = atom;
    }
    const adm_test::KbSpeciesInput input{beta_radial, angular_momenta, projector_coupling,
                                         grid_radius, grid_weights,    atoms};
    const adm_test::KbProjection result = adm_test::build_kb_projection(
        std::span<const adm_test::KbSpeciesInput>(&input, 1), positions, g_shifted);
    return result.projectors;
}

//: 逐列 |actual−expect| ≤ tol·|expect| + floor；返回最大绝对差（判据比与最大差都留在返回值里）。
double compare_columns(std::span<const Complex> actual, std::size_t columns,
                       const std::vector<Complex>& expect, std::size_t expect_columns,
                       const std::vector<std::size_t>& rows, double& largest) {
    largest = 0.0;
    double worst = 0.0;
    for (std::size_t ig = 0; ig < rows.size(); ++ig) {
        for (std::size_t column = 0; column < columns; ++column) {
            const Complex reference = expect[rows[ig] * expect_columns + column];
            const double difference = std::abs(actual[ig * columns + column] - reference);
            largest = std::max(largest, difference);
            const double allowance = GOLDEN_TOL * std::abs(reference) + GOLDEN_FLOOR;
            worst = std::max(worst, difference / allowance);
        }
    }
    return worst;
}

bool is_permutation(std::span<const std::size_t> mapping, std::size_t size) {
    if (mapping.size() != size) {
        return false;
    }
    std::vector<std::size_t> sorted(mapping.begin(), mapping.end());
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t index = 0; index < size; ++index) {
        if (sorted[index] != index) {
            return false;
        }
    }
    return true;
}

// =================================================================================
// ① 单物种：kb_p 对 Python `Python KB 投影基准` golden 逐列（Si/H/G+k=0）
// =================================================================================
TEST(ContextKbFromPwproj, GoldenSingleSpeciesMatchesPythonOracle) {
    struct Case {
        const char* name;
    };
    const std::vector<Case> case_names{{"si_diamond"}, {"h_multi_projector"}, {"g_shifted_zero"}};
    const adm::CommunicationDomain& cd = world();
    double global_ratio = 0.0;
    double global_largest = 0.0;
    for (const Case& item : case_names) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(item.name), golden)) << item.name;
        const SpeciesStaging staging = species_from_golden(golden);
        for (const GoldenWavevector& entry : golden.wavevectors) {
            std::vector<double> cutoff_and_k{golden.cutoff};
            cutoff_and_k.insert(cutoff_and_k.end(), entry.k_cart.begin(), entry.k_cart.end());
            adm::CpuCalculationContext scope = build_resident(
                golden.cell, cutoff_and_k, golden.natom, std::vector<SpeciesStaging>{staging}, {});
            ASSERT_EQ(scope.nk(), 1U) << item.name;
            ASSERT_EQ(scope.kb_rank(), entry.rank) << item.name << "：" << entry.label;
            ASSERT_EQ(scope.pwproj_column_total(), entry.rank)
                << item.name << "：单物种时 pwproj 列数应等于 KB 列秩";
            fill_positions(scope, golden.atom_positions);
            fill_species_staging(scope, std::vector<SpeciesStaging>{staging});
            bool complete = false;
            const std::vector<std::size_t> rows = golden_row_map(scope, golden, entry, 0, complete);
            ASSERT_TRUE(complete) << item.name << "：本 rank 球内行不是 golden 球的子集";
            fill_shifted_from_golden(scope, entry, rows, 0);

            scope.prepare_kb_from_pwproj(
                mapping_columns(std::vector<SpeciesStaging>{staging}, {}, golden.natom));
            ASSERT_TRUE(scope.kb_from_pwproj_ready());
            ASSERT_TRUE(is_permutation(scope.kb_from_pwproj_columns(), entry.rank))
                << item.name << "：单物种置换表须是 0..ncol−1 的排列";

            adm::context_kb_from_pwproj(scope, 0);
            double largest = 0.0;
            const double ratio = compare_columns(scope.kb_p(0), scope.kb_rank(), entry.projectors,
                                                 entry.rank, rows, largest);
            global_ratio = std::max(global_ratio, ratio);
            global_largest = std::max(global_largest, largest);
            EXPECT_LE(ratio, 1.0) << item.name << "/" << entry.label << "（ng=" << rows.size()
                                  << "，rank=" << entry.rank << "，最大绝对差 " << largest << "）";

            std::size_t local_rows = rows.size();
            std::size_t all_rows = 0;
            adm::allreduce(cd, &local_rows, &all_rows, 1);
            EXPECT_EQ(all_rows, entry.ng) << item.name << "：本 rank 球划分与 golden 全局球不一致";
        }
    }
    std::printf("context_kb_from_pwproj_test: golden 最大绝对差 %.3e，最大判据比 %.3e\n",
                global_largest, global_ratio);
    EXPECT_LE(global_ratio, 1.0);
}

// =================================================================================
// ② 多物种袋（真实 Si + 真实 H）：逐物种块 = 该物种单袋分解的列块首尾相接
// =================================================================================
TEST(ContextKbFromPwproj, MultiSpeciesBagMatchesPerSpeciesBlocks) {
    Golden silicon;
    Golden hydrogen;
    ASSERT_TRUE(load_golden(golden_path("si_diamond"), silicon));
    ASSERT_TRUE(load_golden(golden_path("h_multi_projector"), hydrogen));
    const SpeciesStaging silicon_staging = species_from_golden(silicon);
    const SpeciesStaging h_staging = species_from_golden(hydrogen);

    // 3 原子：0/1 = 物种 0（Si），2 = 物种 1（H）；两 k 点（含 Γ）。
    const std::size_t natom = 3;
    const std::vector<std::int32_t> labels{0, 0, 1};
    const std::array<double, 9> cell{8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart{0.0, 0.0, 0.0, 0.31, -0.47, 0.23};
    const std::size_t nk = k_cart.size() / 3;
    std::vector<double> cutoff_and_k{4.0};
    cutoff_and_k.insert(cutoff_and_k.end(), k_cart.begin(), k_cart.end());

    const std::vector<SpeciesStaging> species{silicon_staging, h_staging};
    adm::CpuCalculationContext scope = build_resident(cell, cutoff_and_k, natom, species, labels);
    ASSERT_EQ(scope.nk(), nk);
    ASSERT_EQ(scope.pwproj_nspecies(), 2U);
    ASSERT_EQ(scope.kb_rank(), 2U * 4U + 1U * 5U) << "Si 2 原子 × 4 + H 1 原子 × 5";
    ASSERT_EQ(scope.pwproj_column_total(), 3U * 4U + 3U * 5U) << "两物种通道族都作用于全部 3 原子";

    // 位置：Si 用其 golden 的两原子位置，H 取一个非对称一般位置（便于抓原子挑选取错）。
    std::vector<double> positions = silicon.atom_positions;
    positions.insert(positions.end(), {1.3, -0.7, 2.1});
    fill_positions(scope, positions);
    fill_species_staging(scope, species);
    scope.prepare_kb_from_pwproj(mapping_columns(species, labels, natom));
    ASSERT_TRUE(scope.kb_from_pwproj_ready());

    const std::size_t silicon_rank = 2U * 4U;
    for (std::size_t ik = 0; ik < nk; ++ik) {
        fill_shifted_from_mapping(scope, ik, std::span<const double>(k_cart.data() + ik * 3, 3));
        // 非 Γ 点强制一行 G+k = 0（l ≥ 1 列须精确 0）。
        if (ik != 0U) {
            std::fill_n(scope.g_shifted(ik).begin(), 3, 0.0);
        }
        const std::vector<double> shifted(scope.g_shifted(ik).begin(), scope.g_shifted(ik).end());
        const std::span<const double> silicon_positions(positions.data(), 6);
        const std::span<const double> h_positions(positions.data() + 6, 3);
        const std::vector<Complex> silicon_block = reference_projectors(
            silicon_staging.radial, silicon_staging.angular, silicon.projector_coupling,
            silicon_positions, shifted, silicon_staging.radius, silicon_staging.weights);
        const std::vector<Complex> h_block =
            reference_projectors(h_staging.radial, h_staging.angular, hydrogen.projector_coupling,
                                 h_positions, shifted, h_staging.radius, h_staging.weights);
        const std::size_t h_rank = scope.kb_rank() - silicon_rank;
        ASSERT_EQ(silicon_block.size(), scope.map_wave(ik).ngmax * silicon_rank);
        ASSERT_EQ(h_block.size(), scope.map_wave(ik).ngmax * h_rank);

        adm::context_kb_from_pwproj(scope, ik);
        const std::size_t ng = scope.map_wave(ik).ngmax;
        double silicon_largest = 0.0;
        double h_largest = 0.0;
        double silicon_worst = 0.0;
        double h_worst = 0.0;
        double reference_largest = 0.0;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            for (std::size_t column = 0; column < silicon_rank; ++column) {
                const Complex expect = silicon_block[ig * silicon_rank + column];
                const double difference =
                    std::abs(scope.kb_p(ik)[ig * scope.kb_rank() + column] - expect);
                silicon_largest = std::max(silicon_largest, difference);
                silicon_worst = std::max(
                    silicon_worst, difference / (GOLDEN_TOL * std::abs(expect) + GOLDEN_FLOOR));
                reference_largest = std::max(reference_largest, std::abs(expect));
            }
            for (std::size_t column = 0; column < h_rank; ++column) {
                const Complex expect = h_block[ig * h_rank + column];
                const double difference =
                    std::abs(scope.kb_p(ik)[ig * scope.kb_rank() + silicon_rank + column] - expect);
                h_largest = std::max(h_largest, difference);
                h_worst =
                    std::max(h_worst, difference / (GOLDEN_TOL * std::abs(expect) + GOLDEN_FLOOR));
                reference_largest = std::max(reference_largest, std::abs(expect));
            }
        }
        EXPECT_LE(silicon_worst, 1.0) << "Si 块 ik=" << ik << " 最大绝对差 " << silicon_largest;
        EXPECT_LE(h_worst, 1.0) << "H 块 ik=" << ik << " 最大绝对差 " << h_largest;
        std::printf("context_kb_from_pwproj_test: 多物种 ik=%zu（ng=%zu）Si 块 %.3e / H 块 %.3e\n",
                    ik, ng, silicon_largest, h_largest);

        // G+k=0 行：参考里精确 0 的列（l ≥ 1 通道）在 kb_p 里必须逐位为 0。
        if (ik != 0U && ng > 0U) {
            std::size_t exact_zero = 0U;
            for (std::size_t column = 0; column < scope.kb_rank(); ++column) {
                const Complex actual = scope.kb_p(ik)[column];
                const bool expect_zero = column < silicon_rank
                                             ? silicon_block[column] == Complex(0.0, 0.0)
                                             : h_block[column - silicon_rank] == Complex(0.0, 0.0);
                if (expect_zero) {
                    ++exact_zero;
                    EXPECT_EQ(actual, Complex(0.0, 0.0))
                        << "G+k=0 行 l≥1 列须精确 0 ik=" << ik << " column=" << column;
                }
            }
            EXPECT_GT(exact_zero, 0U) << "G+k=0 的 l≥1 列必须存在（否则该行没覆盖到退化分支）";
        }
        EXPECT_GT(reference_largest, 0.0);
    }
}

// =================================================================================
// ③ 置换表契约手工钉死（Si 2 原子 + H 1 原子）：l → m → 该物种原子 → 投影子
// =================================================================================
TEST(ContextKbFromPwproj, MappingTableFollowsColumnContract) {
    Golden silicon;
    Golden hydrogen;
    ASSERT_TRUE(load_golden(golden_path("si_diamond"), silicon));
    ASSERT_TRUE(load_golden(golden_path("h_multi_projector"), hydrogen));
    const std::vector<SpeciesStaging> species{species_from_golden(silicon),
                                              species_from_golden(hydrogen)};
    const std::vector<std::int32_t> labels{0, 0, 1};
    const std::array<double, 9> cell{8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> cutoff_and_k{4.0, 0.31, -0.47, 0.23};
    adm::CpuCalculationContext scope = build_resident(cell, cutoff_and_k, 3, species, labels);

    // pwproj 块内列 = 通道起始列 + (m + l)·natom + 原子；H 的 (l=0,ζ=0/1) 与 l=1 通道。
    // Si 块（原子 0/1，l=0 组 1 个投影子、l=1 组 1 个）：l=0 m=0 → atom0/1；l=1 m=−1/0/+1。
    const std::vector<std::size_t> expected_silicon{0, 1, 3, 4, 6, 7, 9, 10};
    // H 块起点 = Si 的 pwproj 列数 12；块内 l=0 组两个投影子（ζ0 先 ζ1）、l=1 一个投影子；
    // 只取原子 2 ⇒ 源列 12+0+2、12+3+2、再 m=−1/0/+1 的 12+6+(m+1)·3+2。
    const std::vector<std::size_t> expected_h{14, 17, 20, 23, 26};
    std::vector<std::size_t> expected(expected_silicon);
    expected.insert(expected.end(), expected_h.begin(), expected_h.end());
    EXPECT_EQ(mapping_columns(species, labels, 3), expected)
        << "测试侧列序 oracle 须与手工钉死契约一致";

    scope.prepare_kb_from_pwproj(expected);

    const std::span<const std::size_t> mapping = scope.kb_from_pwproj_columns();
    ASSERT_EQ(mapping.size(), expected.size());
    for (std::size_t column = 0; column < expected.size(); ++column) {
        EXPECT_EQ(mapping[column], expected[column]) << "KB 列 " << column << " 的源列不符";
    }
    // 同一 KB 列不重复引用同一 pwproj 列（挑原子后仍是单射）。
    std::vector<std::size_t> sorted(mapping.begin(), mapping.end());
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(std::adjacent_find(sorted.begin(), sorted.end()), sorted.end());

    // 单物种（H，2 原子）时是纯置换：H 的 [l=0 ζ0, l=0 ζ1, l=1] 每原子 5 列。
    adm::CpuCalculationContext single = build_resident(
        cell, cutoff_and_k, 2, std::vector<SpeciesStaging>{species_from_golden(hydrogen)}, {});
    single.prepare_kb_from_pwproj(mapping_columns({species_from_golden(hydrogen)}, {}, 2));
    ASSERT_EQ(single.kb_rank(), 10U);
    ASSERT_EQ(single.pwproj_column_total(), 10U);
    ASSERT_TRUE(is_permutation(single.kb_from_pwproj_columns(), 10U));
    // KB 列 0..3 = l=0（m=0）× atom0/atom1 × (ζ0, ζ1)：pwproj 块内 atom0 的 ζ0/ζ1 列相距 3。
    const std::span<const std::size_t> single_mapping = single.kb_from_pwproj_columns();
    const std::vector<std::size_t> expected_siliconngle{0, 2, 1, 3, 4, 5, 6, 7, 8, 9};
    for (std::size_t column = 0; column < expected_siliconngle.size(); ++column) {
        EXPECT_EQ(single_mapping[column], expected_siliconngle[column])
            << "单物种 H 的 KB 列 " << column << " 源列不符";
    }
}

// =================================================================================
// ④ 备料期校验门 + 失败路径不动已备料状态
// =================================================================================
TEST(ContextKbFromPwproj, PrepareValidationGates) {
    Golden silicon;
    ASSERT_TRUE(load_golden(golden_path("si_diamond"), silicon));
    const SpeciesStaging staging = species_from_golden(silicon);
    const std::array<double, 9> cell{8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> cutoff_and_k{4.0, 0.31, -0.47, 0.23};
    adm::CpuCalculationContext scope =
        build_resident(cell, cutoff_and_k, 2, std::vector<SpeciesStaging>{staging}, {});
    const std::vector<std::size_t> columns =
        mapping_columns(std::vector<SpeciesStaging>{staging}, {}, 2);
    scope.prepare_kb_from_pwproj(columns);
    ASSERT_TRUE(scope.kb_from_pwproj_ready());
    const std::vector<std::size_t> reference(scope.kb_from_pwproj_columns().begin(),
                                             scope.kb_from_pwproj_columns().end());

    // 长度不符（短于 kb_rank）。
    EXPECT_THROW(scope.prepare_kb_from_pwproj(
                     std::span<const std::size_t>(columns.data(), columns.size() - 1U)),
                 std::invalid_argument);
    // 长度不符（长于 kb_rank）。
    {
        std::vector<std::size_t> longer(columns);
        longer.push_back(0U);
        EXPECT_THROW(scope.prepare_kb_from_pwproj(longer), std::invalid_argument);
    }
    // 值域越界（>= pwproj_column_total）。
    {
        std::vector<std::size_t> beyond_columns(columns);
        beyond_columns.back() = scope.pwproj_column_total();
        EXPECT_THROW(scope.prepare_kb_from_pwproj(beyond_columns), std::invalid_argument);
    }
    // 非单射（同一 pwproj 列被重复引用）。
    {
        std::vector<std::size_t> duplicated(columns);
        duplicated[1] = duplicated[0];
        EXPECT_THROW(scope.prepare_kb_from_pwproj(duplicated), std::invalid_argument);
    }
    // 秩不符：kb 只备 1 列（l=0 单投影子），pwproj 通道族 l=[0,1] ⇒ 列数 4；置换表长度不符被拒。
    {
        adm::CpuCalculationContext narrow;
        narrow.init(1);
        narrow.setup(std::span<const double>(cell.data(), 9), 4.0,
                     std::span<const double>(cutoff_and_k.data() + 1, 3));
        narrow.prepare_eigensolve(1, 2);
        const std::vector<int> single_channel{0};
        narrow.prepare_kb(single_channel, 1);
        std::vector<std::span<const int>> angular_views{
            std::span<const int>(staging.angular.data(), staging.angular.size())};
        std::vector<std::span<const int>> index_views{
            std::span<const int>(staging.indices.data(), staging.indices.size())};
        std::vector<std::size_t> radial_sizes{staging.radial_size};
        std::vector<std::uint8_t> presence{0};
        narrow.prepare_forces(1, angular_views, radial_sizes, presence, {}, 4.0);
        narrow.prepare_pwproj(1, angular_views, index_views, radial_sizes);
        EXPECT_THROW(narrow.prepare_kb_from_pwproj(columns), std::invalid_argument);
        EXPECT_FALSE(narrow.kb_from_pwproj_ready());
    }

    // 失败路径不动已备料状态（校验先于赋值）。
    ASSERT_TRUE(scope.kb_from_pwproj_ready());
    ASSERT_EQ(scope.kb_from_pwproj_columns().size(), reference.size());
    for (std::size_t index = 0; index < reference.size(); ++index) {
        EXPECT_EQ(scope.kb_from_pwproj_columns()[index], reference[index]);
    }
}

// =================================================================================
// ⑤ 零秩 / 空球退化：不写、不崩
// =================================================================================
TEST(ContextKbFromPwproj, ZeroRankAndEmptySphereDegeneracy) {
    const std::array<double, 9> cell{8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> cutoff_and_k{2.0, 0.0, 0.0, 0.0};
    SpeciesStaging empty_species;
    empty_species.radial_size = 16;
    empty_species.radius.assign(16, 0.1);
    empty_species.weights.assign(16, 0.1);
    adm::CpuCalculationContext scope =
        build_resident(cell, cutoff_and_k, 1, std::vector<SpeciesStaging>{empty_species}, {});
    ASSERT_EQ(scope.kb_rank(), 0U);
    ASSERT_EQ(scope.pwproj_column_total(), 0U);
    ASSERT_EQ(scope.kb_p(0).size(), 0U);
    scope.prepare_kb_from_pwproj(std::span<const std::size_t>());
    ASSERT_TRUE(scope.kb_from_pwproj_ready());
    EXPECT_TRUE(scope.kb_from_pwproj_columns().empty());
    adm::context_kb_from_pwproj(scope, 0); // 零秩：无元素可写，不得崩
    EXPECT_EQ(scope.kb_p(0).size(), 0U);

    // 空球（多 rank 小 z 切分时出现 ng_w(ik) == 0）：不写、不崩。
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        const std::size_t ng = scope.map_wave(ik).ngmax;
        EXPECT_EQ(scope.kb_p(ik).size(), ng * scope.kb_rank());
        adm::context_kb_from_pwproj(scope, ik);
        if (ng == 0U) {
            EXPECT_EQ(scope.kb_p(ik).size(), 0U);
        }
    }
}

// =================================================================================
// ⑥ wrapper 零堆分配 / 覆盖写 / scratch 毒化不影响 / kb_c 不被触碰
// =================================================================================
TEST(ContextKbFromPwproj, WrapperZeroAllocationAndOverwrite) {
    Golden silicon;
    ASSERT_TRUE(load_golden(golden_path("si_diamond"), silicon));
    const SpeciesStaging staging = species_from_golden(silicon);
    const GoldenWavevector& entry = silicon.wavevectors.front();
    std::vector<double> cutoff_and_k{silicon.cutoff};
    cutoff_and_k.insert(cutoff_and_k.end(), entry.k_cart.begin(), entry.k_cart.end());
    adm::CpuCalculationContext scope = build_resident(silicon.cell, cutoff_and_k, silicon.natom,
                                                      std::vector<SpeciesStaging>{staging}, {});
    fill_positions(scope, silicon.atom_positions);
    fill_species_staging(scope, std::vector<SpeciesStaging>{staging});
    bool complete = false;
    const std::vector<std::size_t> rows = golden_row_map(scope, silicon, entry, 0, complete);
    ASSERT_TRUE(complete);
    fill_shifted_from_golden(scope, entry, rows, 0);
    scope.prepare_kb_from_pwproj(
        mapping_columns(std::vector<SpeciesStaging>{staging}, {}, silicon.natom));

    adm::context_kb_from_pwproj(scope, 0);
    const std::vector<Complex> reference(scope.kb_p(0).begin(), scope.kb_p(0).end());

    // 零堆分配：置换表在备料期定尺，wrapper 只借驻留 span。
    {
        AllocationProbe probe;
        adm::context_kb_from_pwproj(scope, 0);
        EXPECT_EQ(probe.count(), 0U) << "context_kb_from_pwproj 不得做堆分配";
    }

    // 覆盖写 + scratch 毒化不影响结果（先写后读）+ kb_c 不被本原语触碰。
    const std::vector<double> coupling_before(scope.kb_c_block(0).begin(),
                                              scope.kb_c_block(0).end());
    std::fill(scope.kb_p(0).begin(), scope.kb_p(0).end(), SENTINEL_COMPLEX);
    std::fill(scope.pwproj_p(0).begin(), scope.pwproj_p(0).end(), SENTINEL_COMPLEX);
    std::fill(scope.pwproj_g_norm().begin(), scope.pwproj_g_norm().end(), POISON_SCALAR);
    std::fill(scope.pwproj_unit_vectors().begin(), scope.pwproj_unit_vectors().end(),
              POISON_SCALAR);
    std::fill(scope.pwproj_integrand().begin(), scope.pwproj_integrand().end(), POISON_SCALAR);
    std::fill(scope.pwproj_radial_fourier().begin(), scope.pwproj_radial_fourier().end(),
              POISON_SCALAR);
    std::fill(scope.pwproj_harmonic().begin(), scope.pwproj_harmonic().end(), POISON_SCALAR);
    std::fill(scope.pwproj_block().begin(), scope.pwproj_block().end(), POISON_COMPLEX);
    adm::context_kb_from_pwproj(scope, 0);
    for (std::size_t index = 0; index < reference.size(); ++index) {
        ASSERT_EQ(scope.kb_p(0)[index], reference[index])
            << "覆盖写/scratch 毒化影响 kb_p index=" << index;
    }
    for (std::size_t index = 0; index < coupling_before.size(); ++index) {
        ASSERT_EQ(scope.kb_c_block(0)[index], coupling_before[index]) << "本原语不得写 kb_c";
    }

    // 幂等：重跑结果逐位不变。
    adm::context_kb_from_pwproj(scope, 0);
    for (std::size_t index = 0; index < reference.size(); ++index) {
        ASSERT_EQ(scope.kb_p(0)[index], reference[index]) << "重跑不幂等 index=" << index;
    }
}

// =================================================================================
// ⑦ 调用守卫（death test；多 rank 合法 skip，循 context_pwproj_test 先例）
// =================================================================================
TEST(ContextKbFromPwproj, CallGuards) {
    const adm::CommunicationDomain domain;
    if (domain.size() != 1) {
        GTEST_SKIP() << "调用守卫 death test 只在单进程钉（MPI 多进程 forked 子进程不稳定）";
    }
    const std::vector<double> lattice{8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart{0.31, -0.47, 0.23};
    const std::vector<int> angular{0, 1};
    const std::vector<int> indices{0, 0};
    const std::vector<std::span<const int>> angular_views{
        std::span<const int>(angular.data(), angular.size())};
    const std::vector<std::span<const int>> index_views{
        std::span<const int>(indices.data(), indices.size())};
    const std::vector<std::size_t> mesh_sizes{8};
    const std::vector<std::uint8_t> presence{0};

    // ① 未 setup 直接调 wrapper。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            adm::context_kb_from_pwproj(scope, 0);
        },
        "");
    // ② 已备料但未 prepare_kb_from_pwproj（置换表缺失）。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_forces(1, angular_views, mesh_sizes, presence, {}, 4.0);
            scope.prepare_pwproj(1, angular_views, index_views, mesh_sizes);
            adm::context_kb_from_pwproj(scope, 0);
        },
        "");
    // ③ prepare_kb_from_pwproj 缺 prepare_pwproj 前置。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_forces(1, angular_views, mesh_sizes, presence, {}, 4.0);
            scope.prepare_kb_from_pwproj(std::span<const std::size_t>());
        },
        "");
    // ④ ik 越界。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_forces(1, angular_views, mesh_sizes, presence, {}, 4.0);
            scope.prepare_pwproj(1, angular_views, index_views, mesh_sizes);
            scope.prepare_kb_from_pwproj(std::vector<std::size_t>{0, 1, 2, 3});
            adm::context_kb_from_pwproj(scope, 1);
        },
        "");
}

} // namespace
