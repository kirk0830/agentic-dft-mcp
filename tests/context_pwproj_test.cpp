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
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/pwproj.h"

// wave-14/25c-1：pwproj 投影核接入驻留架构（CpuCalculationContext F 组 + prepare_pwproj +
// context_pwproj wrapper）。本文件钉住：
// ①wrapper 对 25b-2 golden（Si/H 真实 β natom=2 + 合成 l=2,3 + G+k=0）逐列 ≤1e-12；
// ②wrapper 与手工 free-chain（同一批访问器直调 calc_pwproj）**逐位**一致 + scratch 毒化后
//   仍逐位一致（证明先写后读）+ staging 真被消费（扰动网格权重结果必变）+ 输出覆盖写；
// ③多物种列块 = 各自单物种结果按 kappa 升序首尾相接（逐位）；零通道退化；
// ④备料期通道元数据校验门（乱序 l/ζ、负值、形状不符、natom 不符全拒）；
// ⑤prepare/调用守卫（death test，单进程钉）；⑥空球（ng_w(ik)=0）退化不崩、不写。
//
// 数据流（ADR-0053 自查）：小径向表（Python→C++ staging）下行 → C++ 在 g_shifted(ik) 驻留侧
// 就地算 → pwproj_p 驻留；本测试不跨边界搬 G 规模数据。

namespace {

using Complex = std::complex<double>;

//: golden 判据沿 tests/pwproj_test.cpp 的定档（rtol 1e-12 + floor 1e-14；实测最大差 9.6e-15）。
constexpr double GOLDEN_TOL = 1e-12;
constexpr double GOLDEN_FLOOR = 1e-14;
//: staging 被真消费的判据（扰动网格权重后输出相对变化须超过量级的该比例）。
constexpr double STAGING_RELATIVE_GAP = 1e-3;
//: scratch 毒化/输出哨兵：远超任何真实量，证内核先写后读、wrapper 覆盖写。
constexpr double POISON_SCALAR = 1.0e300;
constexpr Complex POISON_COMPLEX(1.0e300, -1.0e300);
constexpr Complex SENTINEL_COMPLEX(-12345.5, 6789.25);
//: golden 生成器（tools/gen_pwproj_golden.py）的胞/常数——基准文件不含胞，故此处镜像。
constexpr double BOHR_PER_ANGSTROM = 1.8897261246257702;
constexpr double TWO_PI = 6.283185307179586476925286766559;

#ifndef ADM_TEST_DATA_DIR
#define ADM_TEST_DATA_DIR "tests/data"
#endif

//: 通讯域默认构造：MPI 构建借 world，非 MPI 构建 serial 单 rank（T004 先例）。
const adm::CommunicationDomain& world() {
    static const adm::CommunicationDomain DOMAIN;
    return DOMAIN;
}

// =================================================================================
// golden（tests/data/pwproj/projection.txt，token 流顺序解析；格式同 pwproj_test）
// =================================================================================
struct GoldenCase {
    std::string name;
    std::size_t channel_count = 0;
    std::vector<int> angular_momenta;
    std::vector<int> radial_indices;
    std::size_t atom_count = 0;
    std::vector<double> atom_positions; // 3·atom_count
    std::size_t grid_size = 0;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> radial_table; // channel_count·grid_size
    std::size_t ng = 0;
    std::vector<double> g_shifted; // 3·ng
    std::size_t column_count = 0;
    std::vector<Complex> projection; // ng·column_count
};

struct CaseSetup {
    std::string name;
    std::array<double, 9> cell;
    double cutoff = 0.0;
    std::array<double, 3> wavevector{};
};

std::string golden_path() {
    return std::string(ADM_TEST_DATA_DIR) + "/pwproj/projection.txt";
}

bool load_golden(std::vector<GoldenCase>& cases) {
    std::ifstream file(golden_path());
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
    auto next_int = [&next_token]() { return std::stoi(next_token()); };
    auto next_double = [&next_token]() { return std::strtod(next_token().c_str(), nullptr); };
    auto read_double_list = [&next_double](std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = next_double();
        }
        return values;
    };
    auto read_int_list = [&next_int](std::size_t count) {
        std::vector<int> values(count);
        for (int& value : values) {
            value = next_int();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = next_token();
            if (key == "version" || key == "reference") {
                next_token();
            } else if (key == "case") {
                cases.emplace_back();
                cases.back().name = next_token();
            } else if (key == "projection") {
                GoldenCase& current = cases.back();
                const std::size_t count = next_size();
                current.projection.resize(count);
                for (Complex& value : current.projection) {
                    const double real = next_double();
                    const double imaginary = next_double();
                    value = {real, imaginary};
                }
            } else {
                GoldenCase& current = cases.back();
                const std::size_t count = next_size();
                if (key == "channel_count") {
                    current.channel_count = count;
                } else if (key == "angular_momenta") {
                    current.angular_momenta = read_int_list(count);
                } else if (key == "radial_indices") {
                    current.radial_indices = read_int_list(count);
                } else if (key == "atom_count") {
                    current.atom_count = count;
                } else if (key == "atom_positions") {
                    current.atom_positions = read_double_list(count);
                } else if (key == "grid_size") {
                    current.grid_size = count;
                } else if (key == "grid_radius") {
                    current.grid_radius = read_double_list(count);
                } else if (key == "grid_weights") {
                    current.grid_weights = read_double_list(count);
                } else if (key == "radial_table") {
                    current.radial_table = read_double_list(count);
                } else if (key == "ng") {
                    current.ng = count;
                } else if (key == "g_shifted") {
                    current.g_shifted = read_double_list(count);
                } else if (key == "column_count") {
                    current.column_count = count;
                } else {
                    std::fprintf(stderr, "context_pwproj_test: 未知键 %s\n", key.c_str());
                    return false;
                }
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "context_pwproj_test: 解析异常 %s\n", error.what());
        return false;
    }
    for (const GoldenCase& item : cases) {
        const bool consistent = item.angular_momenta.size() == item.channel_count &&
                                item.radial_indices.size() == item.channel_count &&
                                item.atom_positions.size() == 3 * item.atom_count &&
                                item.grid_radius.size() == item.grid_size &&
                                item.grid_weights.size() == item.grid_size &&
                                item.radial_table.size() == item.channel_count * item.grid_size &&
                                item.g_shifted.size() == 3 * item.ng &&
                                item.projection.size() == item.ng * item.column_count;
        if (!consistent) {
            return false;
        }
    }
    return !cases.empty();
}

std::array<double, 9> diamond_cell() {
    // tools/gen_pwproj_golden.py: diamond_cell（a = 5.43 Å 的 fcc 原胞，Bohr）。
    const double half = (5.43 / 2.0) * BOHR_PER_ANGSTROM;
    return {0.0, half, half, half, 0.0, half, half, half, 0.0};
}

std::array<double, 9> cubic_cell() {
    // tools/gen_pwproj_golden.py: cubic_cell（简立方 8 Bohr）。
    return {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
}

const std::vector<CaseSetup>& case_setups() {
    static const std::vector<CaseSetup> SETUPS{
        {"si_diamond", diamond_cell(), 4.0, {0.0, 0.0, 0.0}},
        {"h_multi_projector", cubic_cell(), 4.0, {0.0, 0.0, 0.0}},
        {"gaussian_l23", cubic_cell(), 2.0, {0.0, 0.0, 0.0}},
        {"g_shifted_zero", cubic_cell(), 2.0, {-(TWO_PI / 8.0), 0.0, 0.0}},
    };
    return SETUPS;
}

// =================================================================================
// 驻留 scope 构造（setup → eigensolve → kb → forces → pwproj；staging 由测试代填）
// =================================================================================
struct SpeciesStaging {
    std::vector<int> angular;
    std::vector<int> indices;
    std::size_t radial_size = 0;
};

adm::CpuCalculationContext build_resident(const std::array<double, 9>& cell, double cutoff,
                                          const std::array<double, 3>& wavevector,
                                          std::size_t natom,
                                          const std::vector<SpeciesStaging>& species) {
    adm::CpuCalculationContext scope;
    scope.init(1);
    scope.setup(std::span<const double>(cell.data(), 9), cutoff,
                std::span<const double>(wavevector.data(), 3));
    scope.prepare_eigensolve(1, 2);

    // prepare_kb 只为置位 kb_ready（g_shifted 的球内行数来源）；角度表取首个非空通道族。
    const std::vector<int>* reference = &species.front().angular;
    for (const SpeciesStaging& staging : species) {
        if (!staging.angular.empty()) {
            reference = &staging.angular;
            break;
        }
    }
    std::vector<int> angular_per_atom;
    for (std::size_t atom = 0; atom < natom; ++atom) {
        angular_per_atom.insert(angular_per_atom.end(), reference->begin(), reference->end());
    }
    scope.prepare_kb(angular_per_atom, natom);

    std::vector<std::span<const int>> angular_views;
    std::vector<std::span<const int>> index_views;
    std::vector<std::size_t> radial_sizes;
    std::vector<std::uint8_t> presence;
    for (const SpeciesStaging& staging : species) {
        angular_views.emplace_back(staging.angular.data(), staging.angular.size());
        index_views.emplace_back(staging.indices.data(), staging.indices.size());
        radial_sizes.push_back(staging.radial_size);
        presence.push_back(0);
    }
    std::vector<std::int32_t> species_index;
    if (species.size() > 1U) {
        for (std::size_t atom = 0; atom < natom; ++atom) {
            species_index.push_back(static_cast<std::int32_t>(atom % species.size()));
        }
    }
    scope.prepare_forces(natom, angular_views, radial_sizes, presence, species_index, 4.0);
    scope.prepare_pwproj(natom, angular_views, index_views, radial_sizes);
    return scope;
}

void fill_positions(adm::CpuCalculationContext& scope, std::span<const double> positions) {
    std::copy(positions.begin(), positions.end(), scope.positions().begin());
}

void fill_single_species_staging(adm::CpuCalculationContext& scope, const GoldenCase& golden) {
    std::copy(golden.radial_table.begin(), golden.radial_table.end(),
              scope.pwproj_radial(0).begin());
    std::copy(golden.grid_radius.begin(), golden.grid_radius.end(),
              scope.pwproj_grid_radius(0).begin());
    std::copy(golden.grid_weights.begin(), golden.grid_weights.end(),
              scope.pwproj_grid_weights(0).begin());
}

//: golden 行的 G 整数三元组（G = (G+k) − k；n_i = round(G·a_i / 2π)）→ 本级本地行映射。
std::vector<std::size_t> golden_row_map(const adm::CpuCalculationContext& scope,
                                        const GoldenCase& golden, const CaseSetup& setup,
                                        std::size_t ik, bool& complete) {
    std::map<std::array<int, 3>, std::size_t> golden_rows;
    for (std::size_t row = 0; row < golden.ng; ++row) {
        std::array<int, 3> triple{};
        for (std::size_t lattice_row = 0; lattice_row < 3; ++lattice_row) {
            double product = 0.0;
            for (std::size_t component = 0; component < 3; ++component) {
                product += (golden.g_shifted[row * 3 + component] - setup.wavevector[component]) *
                           setup.cell[lattice_row * 3 + component];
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

void fill_shifted(adm::CpuCalculationContext& scope, const GoldenCase& golden,
                  const std::vector<std::size_t>& rows, std::size_t ik) {
    const std::span<double> shifted = scope.g_shifted(ik);
    for (std::size_t ig = 0; ig < rows.size(); ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            shifted[ig * 3 + component] = golden.g_shifted[rows[ig] * 3 + component];
        }
    }
}

//: 逐列 |actual−expect| ≤ rtol·|expect| + floor；返回最大「偏差/允许偏差」（≤1 即全过）。
double compare_local_rows(std::span<const Complex> actual, std::size_t columns,
                          const GoldenCase& golden, const std::vector<std::size_t>& rows,
                          double& largest) {
    largest = 0.0;
    double worst = 0.0;
    for (std::size_t ig = 0; ig < rows.size(); ++ig) {
        for (std::size_t column = 0; column < columns; ++column) {
            const Complex expect = golden.projection[rows[ig] * golden.column_count + column];
            const double difference = std::abs(actual[ig * columns + column] - expect);
            largest = std::max(largest, difference);
            const double allowance = GOLDEN_TOL * std::abs(expect) + GOLDEN_FLOOR;
            worst = std::max(worst, difference / allowance);
        }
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

std::vector<double> uniform_radius(std::size_t count, double spacing) {
    std::vector<double> radius(count);
    for (std::size_t index = 0; index < count; ++index) {
        radius[index] = spacing * static_cast<double>(index + 1);
    }
    return radius;
}

//: 合成高斯通道的径向表 **r·f(r)**，f = r^l·e^{−αr²}（与 golden 的 gaussian 通道同形）。
std::vector<double> gaussian_radial(const std::vector<double>& radius, int angular_momentum,
                                    double alpha) {
    std::vector<double> radial(radius.size());
    for (std::size_t index = 0; index < radius.size(); ++index) {
        const double distance = radius[index];
        double power = distance;
        for (int factor = 0; factor < angular_momentum; ++factor) {
            power *= distance;
        }
        radial[index] = std::exp(-alpha * distance * distance) * power;
    }
    return radial;
}

const GoldenCase* find_case(const std::vector<GoldenCase>& cases, const std::string& name) {
    for (const GoldenCase& item : cases) {
        if (item.name == name) {
            return &item;
        }
    }
    return nullptr;
}

const CaseSetup* find_setup(const std::string& name) {
    for (const CaseSetup& item : case_setups()) {
        if (item.name == name) {
            return &item;
        }
    }
    return nullptr;
}

// =================================================================================
// ① wrapper 对 golden 逐列交叉（Si/H 真实 β natom=2 + 合成 l=2,3 + G+k=0）
// =================================================================================
TEST(ContextPwproj, WrapperMatchesGoldenAllCases) {
    std::vector<GoldenCase> cases;
    ASSERT_TRUE(load_golden(cases)) << "基准文件缺失或格式错：" << golden_path();
    ASSERT_EQ(cases.size(), 4U);
    const adm::CommunicationDomain& cd = world();
    double global_ratio = 0.0;
    double global_largest = 0.0;
    for (const CaseSetup& setup : case_setups()) {
        const GoldenCase* golden = find_case(cases, setup.name);
        ASSERT_NE(golden, nullptr) << "golden 缺用例 " << setup.name;
        SpeciesStaging staging;
        staging.angular = golden->angular_momenta;
        staging.indices = golden->radial_indices;
        staging.radial_size = golden->grid_size;
        adm::CpuCalculationContext scope = build_resident(setup.cell, setup.cutoff,
                                                          setup.wavevector, golden->atom_count,
                                                          std::vector<SpeciesStaging>{staging});
        ASSERT_EQ(scope.nk(), 1U) << setup.name;
        ASSERT_EQ(scope.pwproj_column_total(), golden->column_count) << setup.name;
        fill_positions(scope, golden->atom_positions);
        fill_single_species_staging(scope, *golden);
        bool complete = false;
        const std::vector<std::size_t> rows = golden_row_map(scope, *golden, setup, 0, complete);
        ASSERT_TRUE(complete) << setup.name << "：本 rank 球内行不是 golden 球的子集";
        ASSERT_EQ(scope.map_wave(0).ngmax, rows.size()) << setup.name;
        fill_shifted(scope, *golden, rows, 0);

        adm::context_pwproj(scope, 0);
        double largest = 0.0;
        const double ratio =
            compare_local_rows(scope.pwproj_p(0), golden->column_count, *golden, rows, largest);
        global_ratio = std::max(global_ratio, ratio);
        global_largest = std::max(global_largest, largest);
        EXPECT_LE(ratio, 1.0) << setup.name << "（ng=" << rows.size()
                              << "，ncol=" << golden->column_count << "，最大绝对差 " << largest
                              << "）";

        // 本 rank 球内行数跨 rank 求和 == golden 全局球（同一射线的枚举/划分未丢/未重）。
        std::size_t local_rows = rows.size();
        std::size_t all_rows = 0;
        adm::allreduce(cd, &local_rows, &all_rows, 1);
        EXPECT_EQ(all_rows, golden->ng) << setup.name << "：本 rank 球划分与 golden 全局球不一致";
    }
    std::printf("context_pwproj_test: golden %zu 用例，最大绝对差 %.3e，最大判据比 %.3e\n",
                case_setups().size(), global_largest, global_ratio);
    EXPECT_LE(global_ratio, 1.0);
}

// =================================================================================
// ② G+k = 0 行：l ≥ 1 列精确 0、l = 0 列有限（沿 kb.h:104-106 先例）
// =================================================================================
TEST(ContextPwproj, ZeroVectorRowsKeepOnlyLZero) {
    std::vector<GoldenCase> cases;
    ASSERT_TRUE(load_golden(cases)) << golden_path();
    const GoldenCase* golden = find_case(cases, "g_shifted_zero");
    ASSERT_NE(golden, nullptr);
    const CaseSetup* setup = find_setup("g_shifted_zero");
    ASSERT_NE(setup, nullptr);
    SpeciesStaging staging;
    staging.angular = golden->angular_momenta;
    staging.indices = golden->radial_indices;
    staging.radial_size = golden->grid_size;
    adm::CpuCalculationContext scope = build_resident(setup->cell, setup->cutoff,
                                                      setup->wavevector, golden->atom_count,
                                                      std::vector<SpeciesStaging>{staging});
    fill_positions(scope, golden->atom_positions);
    fill_single_species_staging(scope, *golden);
    bool complete = false;
    const std::vector<std::size_t> rows = golden_row_map(scope, *golden, *setup, 0, complete);
    ASSERT_TRUE(complete);
    fill_shifted(scope, *golden, rows, 0);
    adm::context_pwproj(scope, 0);

    // 列块起点（通道 (l,ζ) 升序 → m → atom）。
    std::vector<std::size_t> column_begin;
    column_begin.assign(golden->channel_count, 0U);
    std::size_t column = 0;
    for (std::size_t channel = 0; channel < golden->channel_count; ++channel) {
        column_begin[channel] = column;
        column += static_cast<std::size_t>(2 * golden->angular_momenta[channel] + 1) *
                  golden->atom_count;
    }
    ASSERT_EQ(column, golden->column_count);

    std::size_t zero_rows = 0;
    for (std::size_t ig = 0; ig < rows.size(); ++ig) {
        const std::span<const double> shifted = scope.g_shifted(0);
        const double norm = std::sqrt(shifted[ig * 3] * shifted[ig * 3] +
                                      shifted[ig * 3 + 1] * shifted[ig * 3 + 1] +
                                      shifted[ig * 3 + 2] * shifted[ig * 3 + 2]);
        if (norm > 0.0) {
            continue;
        }
        ++zero_rows;
        for (std::size_t channel = 0; channel < golden->channel_count; ++channel) {
            const int angular_momentum = golden->angular_momenta[channel];
            const std::size_t width = static_cast<std::size_t>(2 * angular_momentum + 1) *
                                      golden->atom_count;
            for (std::size_t offset = 0; offset < width; ++offset) {
                const Complex value = scope.pwproj_p(0)[ig * golden->column_count +
                                                        column_begin[channel] + offset];
                if (angular_momentum == 0) {
                    EXPECT_TRUE(std::isfinite(value.real()))
                        << "G+k=0 的 l=0 列须有限 row=" << ig;
                } else {
                    EXPECT_EQ(value, Complex(0.0, 0.0))
                        << "G+k=0 的 l≥1 列须精确 0 row=" << ig << " channel=" << channel;
                }
            }
        }
    }
    std::size_t global_zero_rows = 0;
    adm::allreduce(world(), &zero_rows, &global_zero_rows, 1);
    EXPECT_GT(global_zero_rows, 0U) << "g_shifted_zero 用例必须含 G+k=0 行";
}

// =================================================================================
// ③ wrapper vs 手工 free-chain 逐位一致 + scratch 毒化/输出覆盖写 + staging 真被消费
// =================================================================================
TEST(ContextPwproj, WrapperMatchesFreeChainAndConsumesStaging) {
    std::vector<GoldenCase> cases;
    ASSERT_TRUE(load_golden(cases)) << golden_path();
    const GoldenCase* golden = find_case(cases, "si_diamond");
    ASSERT_NE(golden, nullptr);
    const CaseSetup* setup = find_setup("si_diamond");
    ASSERT_NE(setup, nullptr);
    SpeciesStaging staging;
    staging.angular = golden->angular_momenta;
    staging.indices = golden->radial_indices;
    staging.radial_size = golden->grid_size;
    adm::CpuCalculationContext scope = build_resident(setup->cell, setup->cutoff,
                                                      setup->wavevector, golden->atom_count,
                                                      std::vector<SpeciesStaging>{staging});
    fill_positions(scope, golden->atom_positions);
    fill_single_species_staging(scope, *golden);
    bool complete = false;
    const std::vector<std::size_t> rows = golden_row_map(scope, *golden, *setup, 0, complete);
    ASSERT_TRUE(complete);
    fill_shifted(scope, *golden, rows, 0);

    ASSERT_EQ(scope.pwproj_column_total(), golden->column_count);
    const std::size_t ng = scope.map_wave(0).ngmax;
    ASSERT_EQ(ng, rows.size());

    adm::context_pwproj(scope, 0);
    const std::vector<Complex> reference(scope.pwproj_p(0).begin(), scope.pwproj_p(0).end());

    // 手工 free-chain：同一批访问器直调 calc_pwproj（包装不得引入任何新数值）。
    std::vector<Complex> manual(ng * golden->column_count, Complex(0.0, 0.0));
    std::vector<double> g_norm(ng);
    std::vector<double> unit_vectors(3 * ng);
    std::vector<double> integrand(golden->grid_size);
    std::vector<double> radial_fourier(ng);
    std::vector<double> harmonic(ng);
    adm::calc_pwproj(scope.pwproj_radial(0), scope.pwproj_angular_momenta(0),
                     scope.pwproj_radial_indices(0), scope.positions(), scope.g_shifted(0),
                     scope.pwproj_grid_radius(0), scope.pwproj_grid_weights(0), g_norm,
                     unit_vectors, integrand, radial_fourier, harmonic, manual);
    for (std::size_t index = 0; index < reference.size(); ++index) {
        ASSERT_EQ(reference[index], manual[index]) << "包装与 free-chain 不逐位相等 index=" << index;
    }

    // scratch 全毒化 + 输出哨兵：结果必须逐位不变（内核先写后读、wrapper 覆盖写）。
    std::fill(scope.pwproj_p(0).begin(), scope.pwproj_p(0).end(), SENTINEL_COMPLEX);
    std::fill(scope.pwproj_g_norm().begin(), scope.pwproj_g_norm().end(), POISON_SCALAR);
    std::fill(scope.pwproj_unit_vectors().begin(), scope.pwproj_unit_vectors().end(),
              POISON_SCALAR);
    std::fill(scope.pwproj_integrand().begin(), scope.pwproj_integrand().end(), POISON_SCALAR);
    std::fill(scope.pwproj_radial_fourier().begin(), scope.pwproj_radial_fourier().end(),
              POISON_SCALAR);
    std::fill(scope.pwproj_harmonic().begin(), scope.pwproj_harmonic().end(), POISON_SCALAR);
    std::fill(scope.pwproj_block().begin(), scope.pwproj_block().end(), POISON_COMPLEX);
    adm::context_pwproj(scope, 0);
    for (std::size_t index = 0; index < reference.size(); ++index) {
        ASSERT_EQ(scope.pwproj_p(0)[index], reference[index])
            << "scratch 毒化/输出哨兵影响结果 index=" << index;
    }

    // staging 真被消费：网格权重整体 ×2 ⇒ F 线性放大，输出必须明显变化。
    const double scale = largest_magnitude(scope.pwproj_p(0));
    ASSERT_GT(scale, 0.0);
    for (double& weight : scope.pwproj_grid_weights(0)) {
        weight *= 2.0;
    }
    adm::context_pwproj(scope, 0);
    const std::vector<Complex> perturbed(scope.pwproj_p(0).begin(), scope.pwproj_p(0).end());
    double deviation = 0.0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        deviation = std::max(deviation, std::abs(perturbed[index] - reference[index]));
    }
    EXPECT_GT(deviation, STAGING_RELATIVE_GAP * scale) << "网格权重未被 wrapper 消费";
}

// =================================================================================
// ④ 多物种列块 = 各单物种结果按 kappa 升序首尾相接（逐位）；零通道物种跳过
// =================================================================================
TEST(ContextPwproj, MultiSpeciesBlocksConcatenateSingleSpecies) {
    const std::array<double, 9> cell = cubic_cell();
    const std::array<double, 3> wavevector{0.31, -0.47, 0.23};
    const std::size_t natom = 2;
    const std::vector<double> radius_zero = uniform_radius(150, 0.05);
    const std::vector<double> weights_zero(radius_zero.size(), 0.05);
    const std::vector<double> radial_zero = gaussian_radial(radius_zero, 0, 1.0);
    const std::vector<double> radial_one = gaussian_radial(radius_zero, 1, 0.9);
    const std::vector<double> radius_two = uniform_radius(120, 0.04);
    const std::vector<double> weights_two(radius_two.size(), 0.04);
    const std::vector<double> radial_two = gaussian_radial(radius_two, 2, 0.8);
    const std::vector<double> positions{0.3, -0.2, 0.5, 3.6, 2.9, 4.2};

    SpeciesStaging species_zero;
    species_zero.angular = {0, 1};
    species_zero.indices = {0, 0};
    species_zero.radial_size = radius_zero.size();
    SpeciesStaging species_two;
    species_two.angular = {2};
    species_two.indices = {0};
    species_two.radial_size = radius_two.size();

    // 多物种上下文：块 0 = (l=0,1, nmesh150)，块 1 = (l=2, nmesh120)。
    adm::CpuCalculationContext multi =
        build_resident(cell, 2.0, wavevector, natom,
                       std::vector<SpeciesStaging>{species_zero, species_two});
    ASSERT_EQ(multi.pwproj_nspecies(), 2U);
    ASSERT_EQ(multi.pwproj_columns(0), 8U);  // (1+3)·2
    ASSERT_EQ(multi.pwproj_columns(1), 10U); // 5·2
    ASSERT_EQ(multi.pwproj_column_total(), 18U);
    fill_positions(multi, positions);
    std::copy(radial_zero.begin(), radial_zero.end(), multi.pwproj_radial(0).begin());
    std::copy(radial_one.begin(), radial_one.end(),
              multi.pwproj_radial(0).begin() + static_cast<std::ptrdiff_t>(radial_zero.size()));
    std::copy(radius_zero.begin(), radius_zero.end(), multi.pwproj_grid_radius(0).begin());
    std::copy(weights_zero.begin(), weights_zero.end(), multi.pwproj_grid_weights(0).begin());
    std::copy(radial_two.begin(), radial_two.end(), multi.pwproj_radial(1).begin());
    std::copy(radius_two.begin(), radius_two.end(), multi.pwproj_grid_radius(1).begin());
    std::copy(weights_two.begin(), weights_two.end(), multi.pwproj_grid_weights(1).begin());
    adm::context_pwproj(multi, 0);
    const std::size_t ng = multi.map_wave(0).ngmax;
    ASSERT_GT(ng, 0U);
    const std::vector<Complex> combined(multi.pwproj_p(0).begin(), multi.pwproj_p(0).end());

    // 两个单物种上下文（同一 cell/cutoff/k ⇒ 同一球内行序）。
    adm::CpuCalculationContext single_zero =
        build_resident(cell, 2.0, wavevector, natom, std::vector<SpeciesStaging>{species_zero});
    fill_positions(single_zero, positions);
    std::copy(radial_zero.begin(), radial_zero.end(), single_zero.pwproj_radial(0).begin());
    std::copy(radial_one.begin(), radial_one.end(),
              single_zero.pwproj_radial(0).begin() +
                  static_cast<std::ptrdiff_t>(radial_zero.size()));
    std::copy(radius_zero.begin(), radius_zero.end(), single_zero.pwproj_grid_radius(0).begin());
    std::copy(weights_zero.begin(), weights_zero.end(), single_zero.pwproj_grid_weights(0).begin());
    adm::context_pwproj(single_zero, 0);

    adm::CpuCalculationContext single_two =
        build_resident(cell, 2.0, wavevector, natom, std::vector<SpeciesStaging>{species_two});
    fill_positions(single_two, positions);
    std::copy(radial_two.begin(), radial_two.end(), single_two.pwproj_radial(0).begin());
    std::copy(radius_two.begin(), radius_two.end(), single_two.pwproj_grid_radius(0).begin());
    std::copy(weights_two.begin(), weights_two.end(), single_two.pwproj_grid_weights(0).begin());
    adm::context_pwproj(single_two, 0);

    ASSERT_EQ(single_zero.pwproj_column_total(), 8U);
    ASSERT_EQ(single_two.pwproj_column_total(), 10U);
    for (std::size_t row = 0; row < ng; ++row) {
        for (std::size_t column = 0; column < 8U; ++column) {
            ASSERT_EQ(combined[row * 18U + column], single_zero.pwproj_p(0)[row * 8U + column])
                << "物种 0 列块不逐位相等 row=" << row << " column=" << column;
        }
        for (std::size_t column = 0; column < 10U; ++column) {
            ASSERT_EQ(combined[row * 18U + 8U + column], single_two.pwproj_p(0)[row * 10U + column])
                << "物种 1 列块不逐位相等 row=" << row << " column=" << column;
        }
    }

    // 零通道物种（块长 0）不改变其余块：物种 0 置空后结果与「仅物种 2」逐位相同。
    SpeciesStaging empty_species;
    empty_species.radial_size = radius_zero.size();
    adm::CpuCalculationContext skipped =
        build_resident(cell, 2.0, wavevector, natom,
                       std::vector<SpeciesStaging>{empty_species, species_two});
    ASSERT_EQ(skipped.pwproj_columns(0), 0U);
    ASSERT_EQ(skipped.pwproj_columns(1), 10U);
    ASSERT_EQ(skipped.pwproj_column_total(), 10U);
    fill_positions(skipped, positions);
    std::copy(radial_two.begin(), radial_two.end(), skipped.pwproj_radial(1).begin());
    std::copy(radius_two.begin(), radius_two.end(), skipped.pwproj_grid_radius(1).begin());
    std::copy(weights_two.begin(), weights_two.end(), skipped.pwproj_grid_weights(1).begin());
    adm::context_pwproj(skipped, 0);
    for (std::size_t index = 0; index < single_two.pwproj_p(0).size(); ++index) {
        ASSERT_EQ(skipped.pwproj_p(0)[index], single_two.pwproj_p(0)[index])
            << "零通道物种旁的列块被扰动 index=" << index;
    }
}

// =================================================================================
// ⑤ 零通道 / 空球退化：形状为 0、调用不崩、不写
// =================================================================================
TEST(ContextPwproj, ZeroChannelAndEmptySphereDegeneracy) {
    const std::array<double, 9> cell = cubic_cell();
    const std::array<double, 3> wavevector{0.0, 0.0, 0.0};
    SpeciesStaging empty_species;
    empty_species.radial_size = 32;
    adm::CpuCalculationContext scope = build_resident(cell, 2.0, wavevector, 1,
                                                      std::vector<SpeciesStaging>{empty_species});
    ASSERT_TRUE(scope.pwproj_ready());
    EXPECT_EQ(scope.pwproj_nspecies(), 1U);
    EXPECT_EQ(scope.pwproj_channel_count(0), 0U);
    EXPECT_EQ(scope.pwproj_columns(0), 0U);
    EXPECT_EQ(scope.pwproj_column_total(), 0U);
    EXPECT_EQ(scope.pwproj_radial(0).size(), 0U);
    EXPECT_EQ(scope.pwproj_p(0).size(), 0U);
    fill_positions(scope, std::vector<double>{0.0, 0.0, 0.0});

    // 零通道：无列可写，调用必须直接返回（不崩、不动 scratch）。
    std::fill(scope.pwproj_g_norm().begin(), scope.pwproj_g_norm().end(), POISON_SCALAR);
    adm::context_pwproj(scope, 0);
    EXPECT_EQ(scope.pwproj_g_norm().front(), POISON_SCALAR);

    // 空球（ng_w(ik) == 0，多 rank 小 z 切分时出现）：同样不崩、输出长度 0。
    for (std::size_t ik = 0; ik < scope.nk(); ++ik) {
        const std::size_t ng = scope.map_wave(ik).ngmax;
        if (ng == 0U) {
            EXPECT_EQ(scope.pwproj_p(ik).size(), 0U);
            adm::context_pwproj(scope, ik);
        }
        EXPECT_EQ(scope.pwproj_p(ik).size(), ng * scope.pwproj_column_total());
    }
}

// =================================================================================
// ⑥ 备料期校验门：乱序 l/ζ、负值、形状不符、natom 不符全拒（禁静默）；重入重建
// =================================================================================
TEST(ContextPwproj, PrepareValidationGates) {
    const std::array<double, 9> cell = cubic_cell();
    const std::array<double, 3> wavevector{0.2, 0.1, -0.3};
    SpeciesStaging staging;
    staging.angular = {0, 0, 1};
    staging.indices = {0, 1, 0};
    staging.radial_size = 48;
    adm::CpuCalculationContext scope =
        build_resident(cell, 2.0, wavevector, 2, std::vector<SpeciesStaging>{staging});
    ASSERT_EQ(scope.pwproj_columns(0), (1 + 1 + 3) * 2);

    const std::vector<int> good_angular{0, 0, 1};
    const std::vector<int> good_indices{0, 1, 0};
    const std::vector<std::size_t> good_sizes{48};
    auto prepare = [&scope](std::size_t natom, const std::vector<int>& angular,
                            const std::vector<int>& indices,
                            const std::vector<std::size_t>& radial_sizes) {
        const std::vector<std::span<const int>> angular_views{
            std::span<const int>(angular.data(), angular.size())};
        const std::vector<std::span<const int>> index_views{
            std::span<const int>(indices.data(), indices.size())};
        scope.prepare_pwproj(natom, angular_views, index_views, radial_sizes);
    };

    // 乱序 l（1 在 0 前）/ 乱序 ζ（同 l 内 1 在 0 前）/ 负 l / 负 ζ。
    EXPECT_THROW(prepare(2, {1, 0}, {0, 0}, good_sizes), std::invalid_argument);
    EXPECT_THROW(prepare(2, {0, 0}, {1, 0}, good_sizes), std::invalid_argument);
    EXPECT_THROW(prepare(2, {-1}, {0}, good_sizes), std::invalid_argument);
    EXPECT_THROW(prepare(2, {0}, {-1}, good_sizes), std::invalid_argument);
    // 形状不符：通道数与 ζ 表不同长；径向点数 0；物种数不符。
    EXPECT_THROW(prepare(2, {0, 0}, {0}, good_sizes), std::invalid_argument);
    EXPECT_THROW(prepare(2, good_angular, good_indices, {0}), std::invalid_argument);
    EXPECT_THROW(prepare(2, good_angular, good_indices, {48, 48}), std::invalid_argument);
    // natom 与 positions 槽（prepare_forces）不符。
    EXPECT_THROW(prepare(3, good_angular, good_indices, good_sizes), std::invalid_argument);
    // 空物种表。
    {
        const std::vector<std::span<const int>> no_angular;
        const std::vector<std::span<const int>> no_indices;
        EXPECT_THROW(scope.prepare_pwproj(2, no_angular, no_indices, good_sizes),
                     std::invalid_argument);
    }

    // 失败路径不动驻留缓冲（校验先于分配）：原通道族仍在。
    ASSERT_TRUE(scope.pwproj_ready());
    EXPECT_EQ(scope.pwproj_channel_count(0), 3U);
    EXPECT_EQ(scope.pwproj_columns(0), 10U);

    // 重入：换成单通道族后槽位按新形状重建。
    prepare(2, {0}, {0}, {48});
    EXPECT_EQ(scope.pwproj_channel_count(0), 1U);
    EXPECT_EQ(scope.pwproj_columns(0), 2U);
    EXPECT_EQ(scope.pwproj_column_total(), 2U);
    EXPECT_EQ(scope.pwproj_p(0).size(), 2U * scope.map_wave(0).ngmax);
}

// =================================================================================
// ⑦ prepare/调用守卫（death test；MPI 活跃合法 skip 循 T3a/T3b/T3c 先例）
// =================================================================================
TEST(ContextPwproj, PrepareAndCallGuards) {
    const adm::CommunicationDomain domain;
    if (domain.size() != 1) {
        GTEST_SKIP() << "prepare 守卫 death test 只在单进程钉（MPI 多进程 forked 子进程不稳定）";
    }
    const std::vector<double> lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.31, -0.47, 0.23};
    const std::vector<int> angular = {0, 1};
    const std::vector<int> indices = {0, 0};
    const std::vector<std::span<const int>> angular_views{
        std::span<const int>(angular.data(), angular.size())};
    const std::vector<std::span<const int>> index_views{
        std::span<const int>(indices.data(), indices.size())};
    const std::vector<std::size_t> mesh_sizes = {8};
    const std::vector<std::uint8_t> presence = {0};

    // ① 未 setup 直接调包装。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            adm::context_pwproj(scope, 0);
        },
        "");
    // ② setup 后未 prepare_pwproj。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_forces(1, angular_views, mesh_sizes, presence, {}, 4.0);
            adm::context_pwproj(scope, 0);
        },
        "");
    // ③ prepare_pwproj 缺 prepare_forces 前置（positions 槽未建）。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_pwproj(1, angular_views, index_views, mesh_sizes);
        },
        "");
    // ④ setup 重跑令 pwproj_ready 失效 ⇒ 拒。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_forces(1, angular_views, mesh_sizes, presence, {}, 4.0);
            scope.prepare_pwproj(1, angular_views, index_views, mesh_sizes);
            std::vector<double> other_k(3, 0.0);
            other_k[0] = -0.31;
            other_k[1] = 0.47;
            other_k[2] = -0.23;
            scope.setup(lattice, 2.0, other_k);
            adm::context_pwproj(scope, 0);
        },
        "");
    // ⑤ ik 越界。
    EXPECT_DEATH(
        {
            adm::CpuCalculationContext scope;
            scope.init(1);
            scope.setup(lattice, 2.0, k_cart);
            scope.prepare_eigensolve(1, 2);
            scope.prepare_kb(angular, 1);
            scope.prepare_forces(1, angular_views, mesh_sizes, presence, {}, 4.0);
            scope.prepare_pwproj(1, angular_views, index_views, mesh_sizes);
            adm::context_pwproj(scope, 1);
        },
        "");
}

} // namespace
