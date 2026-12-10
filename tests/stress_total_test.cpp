#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/stress.h"

// 解析应力第六子卡（收官）：七项总装 `calc_stress_total`。
// 硬门：
//  1. C++ 用七个分项内核（各自按 rank 切 G/slab/pair）算出七项，再按 k 权重总装，
//     对 numpy 独立解析总应力 + 对**总能量**的独立前向 FD（固定参考 G 集合只仿射变形）；
//  2. 约定一致性（动能归一化 c 无显式 1/Ω vs 非局域 bare becp 有 1/Ω）由总 FD 钉死：
//     漏项 / 错 k 权重 / 重复计数 / 「动能补 1/Ω」/「非局域去 1/Ω」/ 翻 Ewald 符号
//     的错总应力与总 FD 的差远大于判据；
//  3. 解析锚点：立方对称（对角相等、非对角 0）/ 单原子大胞（非对角 0）/ 迹等式
//     Tr σ_total = (3/Ω)∂E_total/∂lnΩ 对体变 FD 交叉 / 各项单独退化时总=该项；
//  4. 同口径归约：k 权重在逐 k 全局值上乘一次，P = 1/2/4 都等于同一份 golden；
//  5. 守卫与零热路径分配。

namespace {

using Complex = std::complex<double>;

//: 对 numpy 解析基准（逐分项与总装同一套公式）的判据：只差加法顺序。
constexpr double GOLDEN_ANALYTIC_TOL = 1e-12;
//: 对**总能量**独立前向 FD 的判据：h = 1e-4，实测 max|analytic−fd| ≤ 1.3e-9
//: （tests/data/stress_total/README.md），取 1e-6 留三个量级余量（与 stress-01/03 同档）。
constexpr double GOLDEN_FINITE_DIFFERENCE_TOL = 1e-6;
//: 错总应力（漏项/错权重/重复计数/错约定/翻符号）与总 FD 的最小可观测差距。
//: 实测最小 2.1e-2（三斜一般用例的动能 1/Ω 错约定），取 1e-4 留两个量级余量。
constexpr double PINNING_MIN_GAP = 1e-4;
//: 立方/单原子对称锚点（对角相等、非对角 0）：实测非对角 ~1e-18。
constexpr double ANCHOR_TOL = 1e-12;
//: k 权重指纹：未加权 k 和与正确总应力的最小差距（实测 2.2e-2）。
constexpr double REDUCTION_FINGERPRINT = 1e-2;

// --- 热路径零分配探针（ADR-0019：scratch/输出全由调用方给）-------------------------------
std::atomic<std::size_t> allocation_count{0};
std::atomic<bool> tracking_enabled{false};

class AllocationProbe {
public:
    AllocationProbe() {
        allocation_count.store(0, std::memory_order_relaxed);
        tracking_enabled.store(true, std::memory_order_relaxed);
    }
    ~AllocationProbe() {
        tracking_enabled.store(false, std::memory_order_relaxed);
    }
    AllocationProbe(const AllocationProbe&) = delete;
    AllocationProbe& operator=(const AllocationProbe&) = delete;
    std::size_t count() const {
        return allocation_count.load(std::memory_order_relaxed);
    }
};

} // namespace

void* operator new(std::size_t size) {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        allocation_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* memory = std::malloc(size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

namespace {

// --- golden 数据（tools/gen_stress_total_golden.py 生成；全局数组按块切给各 rank）---------
struct KState {
    std::size_t ng = 0;
    std::vector<double> g_shifted;   // (3*ng)
    std::vector<Complex> wfc_bands;  // (nband*ng)
    std::vector<Complex> kb_overlap; // (nband*rank)
    std::vector<double> occupation;  // (nband)
};

struct TotalGolden {
    std::string name;
    bool impose_cubic = false;
    std::size_t nk = 0;
    std::size_t nband = 0;
    std::size_t ng = 0;
    std::size_t nmesh = 0;
    std::size_t natom = 0;
    std::size_t nproj = 0;
    std::size_t rank = 0;
    std::size_t npt = 0;
    double volume = 0.0;
    double cutoff = 0.0;
    double fd_step = 0.0;
    double alpha = 0.0;
    double total_charge = 0.0;
    double charge_squares = 0.0;
    double valence_charge = 0.0;
    std::vector<double> k_weights; // (nk)
    std::vector<std::size_t> k_ng; // (nk)
    std::vector<KState> k_states;  // (nk)
    // 参考 G 球（Hartree / 局域 / NLCC 共用；S(G) 为**单位权重**结构因子）。
    std::vector<double> g_cart;             // (3*ng)
    std::vector<Complex> rho_g;             // (ng)
    std::vector<Complex> structure_factor;  // (ng)
    std::vector<Complex> vxc_g;             // (ng)
    std::vector<double> rho_slab;           // (npt)
    std::vector<double> vxc_slab;           // (npt)
    std::vector<double> grid_radius;        // (nmesh)
    std::vector<double> grid_weights;       // (nmesh)
    std::vector<double> local_radial;       // (nmesh)
    std::vector<double> core_radial;        // (nmesh)
    std::vector<double> beta_radial;        // (nproj*nmesh)
    std::vector<int> angular_momenta;       // (nproj)
    std::vector<double> projector_coupling; // (nproj*nproj)
    std::vector<double> channel_coupling;   // (rank*rank)
    std::vector<double> atom_positions;     // (3*natom)
    // Ewald（独立 G 球 / pair 列表 / α）。
    std::vector<double> ewald_g_cart;             // (3*new)
    std::vector<double> ewald_g_squared;          // (new)
    std::vector<Complex> charge_structure_factor; // (new)
    std::vector<double> pair_vectors;             // (3*npairs)
    std::vector<double> pair_distances;           // (npairs)
    std::vector<double> pair_charge_products;     // (npairs)
    // 能量标量（各分项口径，内核直接消费）。
    double hartree_energy = 0.0;
    double exchange_correlation_energy = 0.0;
    double vxc_rho_integral = 0.0;
    double local_energy = 0.0;
    double nlcc_energy = 0.0;
    double ewald_reciprocal_energy = 0.0;
    // 期望值（numpy 解析；逐分项 + 总装）与错总应力（永久 Pinning）。
    std::vector<std::array<double, 6>> analytic_kinetic;  // (nk)
    std::vector<std::array<double, 6>> analytic_nonlocal; // (nk)
    std::array<double, 6> analytic_hartree{};
    std::array<double, 6> analytic_exchange_correlation{};
    std::array<double, 6> analytic_local{};
    std::array<double, 6> analytic_nlcc{};
    std::array<double, 6> analytic_ewald{};
    std::array<double, 6> analytic_total{};
    std::array<double, 6> fd_total{};
    double trace_fd_total = 0.0;
    std::array<double, 6> missing_ewald{};
    std::array<double, 6> unit_kweight{};
    std::array<double, 6> double_hartree{};
    std::array<double, 6> kinetic_scale_wrong{};
    std::array<double, 6> nonlocal_scale_wrong{};
    std::array<double, 6> ewald_flipped{};
};

class TokenStream {
public:
    explicit TokenStream(const std::vector<std::string>& tokens) : tokens_(tokens) {}
    bool done() const {
        return cursor_ >= tokens_.size();
    }
    std::string next() {
        return tokens_.at(cursor_++);
    }
    std::size_t next_size() {
        return static_cast<std::size_t>(std::stoull(next()));
    }
    double next_double() {
        return std::strtod(next().c_str(), nullptr);
    }
    Complex next_complex() {
        const double real = next_double();
        const double imaginary = next_double();
        return Complex(real, imaginary);
    }

private:
    const std::vector<std::string>& tokens_;
    std::size_t cursor_ = 0;
};

void load_double(TokenStream& input, std::vector<double>& values, std::size_t count) {
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
}

void load_complex(TokenStream& input, std::vector<Complex>& values, std::size_t count) {
    values.resize(count);
    for (Complex& value : values) {
        value = input.next_complex();
    }
}

void load_counted_double(TokenStream& input, std::vector<double>& values) {
    load_double(input, values, input.next_size());
}

void load_counted_complex(TokenStream& input, std::vector<Complex>& values) {
    load_complex(input, values, input.next_size() / 2);
}

void load_six(TokenStream& input, std::array<double, 6>& values) {
    input.next_size(); // 令牌 `6`
    for (double& value : values) {
        value = input.next_double();
    }
}

void load_six_list(TokenStream& input, std::vector<std::array<double, 6>>& values,
                   std::size_t count) {
    // 逐 k 的 (nk, 6) 展平写入（无逐项 `6` 前缀），与 `analytic_hartree 6 ...` 不同。
    values.resize(count);
    for (std::array<double, 6>& entry : values) {
        for (double& value : entry) {
            value = input.next_double();
        }
    }
}

bool load_golden(const std::string& path, TotalGolden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    TokenStream input(tokens);
    while (!input.done()) {
        const std::string key = input.next();
        if (key == "version") {
            input.next_size();
        } else if (key == "case") {
            golden.name = input.next();
        } else if (key == "reference") {
            input.next();
        } else if (key == "impose_cubic") {
            golden.impose_cubic = input.next_size() != 0;
        } else if (key == "nk") {
            golden.nk = input.next_size();
        } else if (key == "nband") {
            golden.nband = input.next_size();
        } else if (key == "ng") {
            golden.ng = input.next_size();
        } else if (key == "nmesh") {
            golden.nmesh = input.next_size();
        } else if (key == "natom") {
            golden.natom = input.next_size();
        } else if (key == "nproj") {
            golden.nproj = input.next_size();
        } else if (key == "rank") {
            golden.rank = input.next_size();
        } else if (key == "npt") {
            golden.npt = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            golden.cutoff = input.next_double();
        } else if (key == "fd_step") {
            golden.fd_step = input.next_double();
        } else if (key == "alpha") {
            golden.alpha = input.next_double();
        } else if (key == "total_charge") {
            golden.total_charge = input.next_double();
        } else if (key == "charge_squares") {
            golden.charge_squares = input.next_double();
        } else if (key == "valence_charge") {
            golden.valence_charge = input.next_double();
        } else if (key == "k_weights") {
            load_counted_double(input, golden.k_weights);
        } else if (key == "k_ng") {
            golden.k_ng.resize(golden.nk);
            for (std::size_t& value : golden.k_ng) {
                value = input.next_size();
            }
            golden.k_states.resize(golden.nk);
            for (std::size_t ik = 0; ik < golden.nk; ++ik) {
                golden.k_states[ik].ng = golden.k_ng[ik];
            }
        } else if (key == "k_g_shifted") {
            for (KState& state : golden.k_states) {
                load_double(input, state.g_shifted, 3 * state.ng);
            }
        } else if (key == "k_wfc_bands") {
            for (KState& state : golden.k_states) {
                load_complex(input, state.wfc_bands, golden.nband * state.ng);
            }
        } else if (key == "k_occupation") {
            for (KState& state : golden.k_states) {
                load_double(input, state.occupation, golden.nband);
            }
        } else if (key == "k_kb_overlap") {
            for (KState& state : golden.k_states) {
                load_complex(input, state.kb_overlap, golden.nband * golden.rank);
            }
        } else if (key == "g_cart") {
            load_double(input, golden.g_cart, 3 * golden.ng);
        } else if (key == "rho_g") {
            load_complex(input, golden.rho_g, golden.ng);
        } else if (key == "structure_factor") {
            load_complex(input, golden.structure_factor, golden.ng);
        } else if (key == "vxc_g") {
            load_complex(input, golden.vxc_g, golden.ng);
        } else if (key == "rho_slab") {
            load_double(input, golden.rho_slab, golden.npt);
        } else if (key == "vxc_slab") {
            load_double(input, golden.vxc_slab, golden.npt);
        } else if (key == "grid_radius") {
            load_double(input, golden.grid_radius, golden.nmesh);
        } else if (key == "grid_weights") {
            load_double(input, golden.grid_weights, golden.nmesh);
        } else if (key == "local_radial") {
            load_double(input, golden.local_radial, golden.nmesh);
        } else if (key == "core_radial") {
            load_double(input, golden.core_radial, golden.nmesh);
        } else if (key == "beta_radial") {
            load_double(input, golden.beta_radial, golden.nproj * golden.nmesh);
        } else if (key == "angular_momenta") {
            golden.angular_momenta.resize(golden.nproj);
            for (int& value : golden.angular_momenta) {
                value = static_cast<int>(input.next_size());
            }
        } else if (key == "projector_coupling") {
            load_double(input, golden.projector_coupling, golden.nproj * golden.nproj);
        } else if (key == "channel_coupling") {
            load_double(input, golden.channel_coupling, golden.rank * golden.rank);
        } else if (key == "atom_positions") {
            load_double(input, golden.atom_positions, 3 * golden.natom);
        } else if (key == "hartree_energy") {
            golden.hartree_energy = input.next_double();
        } else if (key == "exchange_correlation_energy") {
            golden.exchange_correlation_energy = input.next_double();
        } else if (key == "vxc_rho_integral") {
            golden.vxc_rho_integral = input.next_double();
        } else if (key == "local_energy") {
            golden.local_energy = input.next_double();
        } else if (key == "nlcc_energy") {
            golden.nlcc_energy = input.next_double();
        } else if (key == "ewald_reciprocal_energy") {
            golden.ewald_reciprocal_energy = input.next_double();
        } else if (key == "ewald_g_cart") {
            load_counted_double(input, golden.ewald_g_cart);
        } else if (key == "ewald_g_squared") {
            load_counted_double(input, golden.ewald_g_squared);
        } else if (key == "charge_structure_factor") {
            load_counted_complex(input, golden.charge_structure_factor);
        } else if (key == "pair_vectors") {
            load_counted_double(input, golden.pair_vectors);
        } else if (key == "pair_distances") {
            load_counted_double(input, golden.pair_distances);
        } else if (key == "pair_charge_products") {
            load_counted_double(input, golden.pair_charge_products);
        } else if (key == "analytic_kinetic") {
            load_six_list(input, golden.analytic_kinetic, golden.nk);
        } else if (key == "analytic_nonlocal") {
            load_six_list(input, golden.analytic_nonlocal, golden.nk);
        } else if (key == "analytic_hartree") {
            load_six(input, golden.analytic_hartree);
        } else if (key == "analytic_exchange_correlation") {
            load_six(input, golden.analytic_exchange_correlation);
        } else if (key == "analytic_local") {
            load_six(input, golden.analytic_local);
        } else if (key == "analytic_nlcc") {
            load_six(input, golden.analytic_nlcc);
        } else if (key == "analytic_ewald") {
            load_six(input, golden.analytic_ewald);
        } else if (key == "analytic_total") {
            load_six(input, golden.analytic_total);
        } else if (key == "fd_total") {
            load_six(input, golden.fd_total);
        } else if (key == "trace_fd_total") {
            golden.trace_fd_total = input.next_double();
        } else if (key == "analytic_total_missing_ewald") {
            load_six(input, golden.missing_ewald);
        } else if (key == "analytic_total_unit_kweight") {
            load_six(input, golden.unit_kweight);
        } else if (key == "analytic_total_double_hartree") {
            load_six(input, golden.double_hartree);
        } else if (key == "analytic_total_kinetic_scale_wrong") {
            load_six(input, golden.kinetic_scale_wrong);
        } else if (key == "analytic_total_nonlocal_scale_wrong") {
            load_six(input, golden.nonlocal_scale_wrong);
        } else if (key == "analytic_total_ewald_flipped") {
            load_six(input, golden.ewald_flipped);
        } else {
            return false;
        }
    }
    const std::size_t ewald_g_count = golden.ewald_g_cart.size() / 3;
    return golden.k_states.size() == golden.nk && golden.k_weights.size() == golden.nk &&
           golden.k_ng.size() == golden.nk && golden.g_cart.size() == 3 * golden.ng &&
           golden.rho_g.size() == golden.ng && golden.structure_factor.size() == golden.ng &&
           golden.vxc_g.size() == golden.ng && golden.rho_slab.size() == golden.npt &&
           golden.vxc_slab.size() == golden.npt &&
           golden.beta_radial.size() == golden.nproj * golden.nmesh &&
           golden.channel_coupling.size() == golden.rank * golden.rank &&
           golden.atom_positions.size() == 3 * golden.natom &&
           golden.ewald_g_squared.size() == ewald_g_count &&
           golden.charge_structure_factor.size() == ewald_g_count &&
           golden.pair_vectors.size() == 3 * golden.pair_distances.size() &&
           golden.pair_charge_products.size() == golden.pair_distances.size() &&
           golden.analytic_kinetic.size() == golden.nk &&
           golden.analytic_nonlocal.size() == golden.nk && golden.fd_step > 0.0;
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress_total/" + name + ".txt";
}

struct BlockSlice {
    std::size_t start = 0;
    std::size_t stop = 0;
    std::size_t size() const {
        return stop - start;
    }
};

BlockSlice block_slice(std::size_t total, int rank, int nrank) {
    const std::size_t denominator = static_cast<std::size_t>(nrank);
    const std::size_t numerator = static_cast<std::size_t>(rank);
    return BlockSlice{total * numerator / denominator, total * (numerator + 1) / denominator};
}

std::array<double, 6> to_array(std::span<const double> values) {
    std::array<double, 6> result{};
    std::copy(values.begin(), values.begin() + 6, result.begin());
    return result;
}

void expect_close(std::span<const double> actual, const std::array<double, 6>& expected,
                  double tolerance, const std::string& label) {
    for (std::size_t component = 0; component < 6; ++component) {
        const double scale = std::max(1.0, std::abs(expected[component]));
        EXPECT_NEAR(actual[component], expected[component], tolerance * scale)
            << label << " component=" << component;
    }
}

double largest_difference(std::span<const double> first, std::span<const double> second) {
    double difference = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        difference = std::max(difference, std::abs(first[component] - second[component]));
    }
    return difference;
}

double largest_magnitude(std::span<const double> values) {
    double largest = 0.0;
    for (const double value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

//: 本 rank 的 G 行切片（裸 G 球：Hartree / 局域 / NLCC 共用）。
struct LocalSphere {
    std::size_t ng = 0;
    std::vector<double> g_cart;    // (3*ng)
    std::vector<double> g_squared; // (ng)
    std::vector<Complex> rho_g;
    std::vector<Complex> structure_factor;
    std::vector<Complex> vxc_g;
};

LocalSphere slice_sphere(const TotalGolden& golden, const BlockSlice& slice) {
    LocalSphere local;
    local.ng = slice.size();
    local.g_cart.assign(golden.g_cart.begin() + static_cast<std::ptrdiff_t>(slice.start * 3),
                        golden.g_cart.begin() + static_cast<std::ptrdiff_t>(slice.stop * 3));
    local.g_squared.resize(local.ng);
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        const double* row = local.g_cart.data() + ig * 3;
        local.g_squared[ig] = row[0] * row[0] + row[1] * row[1] + row[2] * row[2];
    }
    local.rho_g.assign(golden.rho_g.begin() + static_cast<std::ptrdiff_t>(slice.start),
                       golden.rho_g.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    local.structure_factor.assign(
        golden.structure_factor.begin() + static_cast<std::ptrdiff_t>(slice.start),
        golden.structure_factor.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    local.vxc_g.assign(golden.vxc_g.begin() + static_cast<std::ptrdiff_t>(slice.start),
                       golden.vxc_g.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    return local;
}

//: 本 rank 的 k 点波函数切片（G 行按 rank 切，能带是完整列）。
struct LocalWaves {
    std::size_t ng = 0;
    std::vector<double> g_shifted;  // (3*ng)
    std::vector<Complex> wfc_bands; // (nband*ng)
};

LocalWaves slice_waves(const TotalGolden& golden, const KState& state, const BlockSlice& slice) {
    LocalWaves local;
    local.ng = slice.size();
    local.g_shifted.assign(state.g_shifted.begin() + static_cast<std::ptrdiff_t>(slice.start * 3),
                           state.g_shifted.begin() + static_cast<std::ptrdiff_t>(slice.stop * 3));
    local.wfc_bands.resize(golden.nband * local.ng);
    for (std::size_t band = 0; band < golden.nband; ++band) {
        for (std::size_t row = 0; row < local.ng; ++row) {
            local.wfc_bands[band * local.ng + row] =
                state.wfc_bands[band * state.ng + slice.start + row];
        }
    }
    return local;
}

//: 本 rank 的 Ewald 输入切片：G 球与 pair 列表都按 rank 切（**不复制**，防 P 倍）。
struct LocalEwald {
    std::size_t ng = 0;
    std::size_t npairs = 0;
    std::vector<double> g_cart;
    std::vector<double> g_squared;
    std::vector<Complex> charge_structure_factor;
    std::vector<double> pair_vectors;
    std::vector<double> pair_distances;
    std::vector<double> pair_charge_products;
};

std::size_t ewald_g_count(const TotalGolden& golden) {
    return golden.ewald_g_cart.size() / 3;
}

LocalEwald slice_ewald(const TotalGolden& golden, const BlockSlice& g_slice,
                       const BlockSlice& pair_slice) {
    LocalEwald local;
    local.ng = g_slice.size();
    local.npairs = pair_slice.size();
    local.g_cart.assign(
        golden.ewald_g_cart.begin() + static_cast<std::ptrdiff_t>(g_slice.start * 3),
        golden.ewald_g_cart.begin() + static_cast<std::ptrdiff_t>(g_slice.stop * 3));
    local.g_squared.assign(
        golden.ewald_g_squared.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
        golden.ewald_g_squared.begin() + static_cast<std::ptrdiff_t>(g_slice.stop));
    local.charge_structure_factor.assign(
        golden.charge_structure_factor.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
        golden.charge_structure_factor.begin() + static_cast<std::ptrdiff_t>(g_slice.stop));
    local.pair_vectors.assign(
        golden.pair_vectors.begin() + static_cast<std::ptrdiff_t>(pair_slice.start * 3),
        golden.pair_vectors.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop * 3));
    local.pair_distances.assign(
        golden.pair_distances.begin() + static_cast<std::ptrdiff_t>(pair_slice.start),
        golden.pair_distances.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop));
    local.pair_charge_products.assign(
        golden.pair_charge_products.begin() + static_cast<std::ptrdiff_t>(pair_slice.start),
        golden.pair_charge_products.begin() + static_cast<std::ptrdiff_t>(pair_slice.stop));
    return local;
}

//: 七项 + 总装的全部结果（C++ 侧）。scratch 在 assemble 内部一次性分配（不在热路径探针内）。
struct Assembled {
    std::vector<std::array<double, 6>> kinetic;  // (nk)
    std::vector<std::array<double, 6>> nonlocal; // (nk)
    std::array<double, 6> hartree{};
    std::array<double, 6> exchange_correlation{};
    std::array<double, 6> local{};
    std::array<double, 6> nlcc{};
    std::array<double, 6> ewald{};
    std::array<double, 6> total{};
};

std::array<double, 6> call_kinetic(const adm::CommunicationDomain& cd,
                                   std::span<const double> occupation, const LocalWaves& local,
                                   double volume, std::vector<double>& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5; // 尾哨兵：内核只写 [0,6)
    EXPECT_EQ(adm::calc_stress_kinetic(cd, occupation, local.wfc_bands, local.g_shifted, volume,
                                       scratch, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_nonlocal(const adm::CommunicationDomain& cd, const TotalGolden& golden,
                                    const KState& state, const LocalWaves& local) {
    const std::size_t ng = std::max(local.ng, std::size_t{1});
    const std::size_t nmesh = std::max(golden.nmesh, std::size_t{1});
    const std::size_t nproj = std::max(golden.nproj, std::size_t{1});
    const std::size_t rank = std::max(golden.rank, std::size_t{1});
    const std::size_t nband = std::max(golden.nband, std::size_t{1});
    std::vector<double> g_norm(ng, 0.0);
    std::vector<double> unit_vectors(3 * ng, 0.0);
    std::vector<double> integrand(nmesh, 0.0);
    std::vector<double> radial_fourier(nproj * ng, 0.0);
    std::vector<double> radial_derivative(nproj * ng, 0.0);
    std::vector<double> harmonic(ng, 0.0);
    std::vector<Complex> atom_phase(ng, Complex(0.0, 0.0));
    std::vector<Complex> projector_derivative(ng * rank, Complex(0.0, 0.0));
    std::vector<Complex> kb_derivative_local(nband * rank, Complex(0.0, 0.0));
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_nonlocal(
                  cd, state.occupation, local.wfc_bands, state.kb_overlap, golden.beta_radial,
                  golden.angular_momenta, golden.channel_coupling, golden.atom_positions,
                  local.g_shifted, golden.grid_radius, golden.grid_weights, golden.volume, g_norm,
                  unit_vectors, integrand, radial_fourier, radial_derivative, harmonic, atom_phase,
                  projector_derivative, kb_derivative_local, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_hartree(const adm::CommunicationDomain& cd, const TotalGolden& golden,
                                   const LocalSphere& local, std::vector<double>& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_hartree(cd, local.rho_g, local.g_cart, golden.hartree_energy,
                                       golden.volume, scratch, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_exchange_correlation(const adm::CommunicationDomain& cd,
                                                const TotalGolden& golden,
                                                const BlockSlice& slab_slice) {
    const std::span<const double> rho(golden.rho_slab.data() + slab_slice.start, slab_slice.size());
    const std::span<const double> vxc(golden.vxc_slab.data() + slab_slice.start, slab_slice.size());
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_xc(cd, golden.exchange_correlation_energy, vxc, rho, golden.volume,
                                  golden.npt, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_local(const adm::CommunicationDomain& cd, const TotalGolden& golden,
                                 const LocalSphere& local) {
    const std::size_t ng = std::max(local.ng, std::size_t{1});
    const std::size_t nmesh = std::max(golden.nmesh, std::size_t{1});
    std::vector<double> derivative_integrand(nmesh, 0.0);
    std::vector<double> radial_derivative(ng, 0.0);
    std::vector<double> derivative(ng, 0.0);
    std::vector<double> weights(ng, 0.0);
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_local(cd, local.rho_g, local.structure_factor, local.g_cart,
                                     local.g_squared, golden.grid_radius, golden.grid_weights,
                                     golden.local_radial, golden.local_energy, golden.volume,
                                     golden.valence_charge, derivative_integrand, radial_derivative,
                                     derivative, weights, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_nlcc(const adm::CommunicationDomain& cd, const TotalGolden& golden,
                                const LocalSphere& local) {
    const std::size_t ng = std::max(local.ng, std::size_t{1});
    const std::size_t nmesh = std::max(golden.nmesh, std::size_t{1});
    std::vector<double> derivative_integrand(nmesh, 0.0);
    std::vector<double> radial_derivative(ng, 0.0);
    std::vector<double> core_derivative(ng, 0.0);
    std::vector<double> weights(ng, 0.0);
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_nlcc(cd, local.vxc_g, local.structure_factor, local.g_cart,
                                    local.g_squared, golden.grid_radius, golden.grid_weights,
                                    golden.core_radial, golden.nlcc_energy, golden.volume,
                                    derivative_integrand, radial_derivative, core_derivative,
                                    weights, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_ewald(const adm::CommunicationDomain& cd, const TotalGolden& golden,
                                 const LocalEwald& local) {
    const std::size_t needed = std::max({local.ng, local.npairs, std::size_t{1}});
    std::vector<double> scratch(needed, 0.0);
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_ewald(cd, local.charge_structure_factor, local.g_cart,
                                     local.g_squared, golden.alpha, golden.ewald_reciprocal_energy,
                                     golden.total_charge, golden.volume, local.pair_vectors,
                                     local.pair_distances, local.pair_charge_products, scratch,
                                     std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    return to_array(std::span<const double>(output.data(), 6));
}

//: 完整总装：七个分项内核逐 k / 全局调用一次，再 `calc_stress_total` 按 k 权重求和。
Assembled assemble(const adm::CommunicationDomain& cd, const TotalGolden& golden) {
    Assembled assembled;
    assembled.kinetic.resize(golden.nk);
    assembled.nonlocal.resize(golden.nk);
    std::vector<double> kinetic_by_k(6 * golden.nk, 0.0);
    std::vector<double> nonlocal_by_k(6 * golden.nk, 0.0);
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        const KState& state = golden.k_states[ik];
        const BlockSlice slice = block_slice(state.ng, cd.rank(), cd.size());
        const LocalWaves waves = slice_waves(golden, state, slice);
        std::vector<double> kinetic_scratch(std::max(slice.size(), std::size_t{1}), 0.0);
        assembled.kinetic[ik] =
            call_kinetic(cd, state.occupation, waves, golden.volume, kinetic_scratch);
        assembled.nonlocal[ik] = call_nonlocal(cd, golden, state, waves);
        std::copy(assembled.kinetic[ik].begin(), assembled.kinetic[ik].end(),
                  kinetic_by_k.begin() + static_cast<std::ptrdiff_t>(6 * ik));
        std::copy(assembled.nonlocal[ik].begin(), assembled.nonlocal[ik].end(),
                  nonlocal_by_k.begin() + static_cast<std::ptrdiff_t>(6 * ik));
    }
    const BlockSlice sphere_slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalSphere sphere = slice_sphere(golden, sphere_slice);
    std::vector<double> hartree_scratch(std::max(sphere_slice.size(), std::size_t{1}), 0.0);
    assembled.hartree = call_hartree(cd, golden, sphere, hartree_scratch);
    assembled.exchange_correlation =
        call_exchange_correlation(cd, golden, block_slice(golden.npt, cd.rank(), cd.size()));
    assembled.local = call_local(cd, golden, sphere);
    assembled.nlcc = call_nlcc(cd, golden, sphere);
    const std::size_t ewald_ng = ewald_g_count(golden);
    const std::size_t pairs = golden.pair_distances.size();
    assembled.ewald = call_ewald(cd, golden,
                                 slice_ewald(golden, block_slice(ewald_ng, cd.rank(), cd.size()),
                                             block_slice(pairs, cd.rank(), cd.size())));
    std::array<double, 7> output{};
    output[6] = 42.5;
    EXPECT_EQ(adm::calc_stress_total(golden.volume, golden.k_weights, kinetic_by_k, nonlocal_by_k,
                                     assembled.hartree, assembled.exchange_correlation,
                                     assembled.local, assembled.nlcc, assembled.ewald,
                                     std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    assembled.total = to_array(std::span<const double>(output.data(), 6));
    return assembled;
}

// =====================================================================================
// 硬门 1：C++ 七项总装 对 numpy 解析总应力 + 对**总能量**的独立前向 FD
// =====================================================================================
class StressTotalGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(StressTotalGoldenTest, MatchesAnalyticAndIndependentTotalFiniteDifference) {
    const adm::CommunicationDomain cd;
    TotalGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    const Assembled assembled = assemble(cd, golden);

    // ① 逐分项（同一参考态下的 C++ 输出）对 numpy 解析值：证明总装输入口径与各分项卡一致。
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        expect_close(assembled.kinetic[ik], golden.analytic_kinetic[ik], GOLDEN_ANALYTIC_TOL,
                     "kinetic k=" + std::to_string(ik));
        expect_close(assembled.nonlocal[ik], golden.analytic_nonlocal[ik], GOLDEN_ANALYTIC_TOL,
                     "nonlocal k=" + std::to_string(ik));
    }
    expect_close(assembled.hartree, golden.analytic_hartree, GOLDEN_ANALYTIC_TOL, "hartree");
    expect_close(assembled.exchange_correlation, golden.analytic_exchange_correlation,
                 GOLDEN_ANALYTIC_TOL, "exchange_correlation");
    expect_close(assembled.local, golden.analytic_local, GOLDEN_ANALYTIC_TOL, "local");
    expect_close(assembled.nlcc, golden.analytic_nlcc, GOLDEN_ANALYTIC_TOL, "nlcc");
    expect_close(assembled.ewald, golden.analytic_ewald, GOLDEN_ANALYTIC_TOL, "ewald");

    // ② 总装 = Σ_k w_k(kin+nl) + 五个全局项（numpy 解析）。
    expect_close(assembled.total, golden.analytic_total, GOLDEN_ANALYTIC_TOL, "total-analytic");

    // ③ 关键硬门：总装 = 总能量 E_total(ε) 的独立 FD（约定一致性由此外部钉死）。
    expect_close(assembled.total, golden.fd_total, GOLDEN_FINITE_DIFFERENCE_TOL, "total-fd");

    // ④ 迹等式：Tr σ_total = (3/Ω)·∂E_total/∂lnΩ（体变 FD 交叉；P = −Tr/3）。
    const double trace = assembled.total[0] + assembled.total[1] + assembled.total[2];
    const double trace_scale = std::max(1.0, std::abs(golden.trace_fd_total));
    EXPECT_NEAR(trace, golden.trace_fd_total, GOLDEN_FINITE_DIFFERENCE_TOL * trace_scale)
        << "迹 != 体变 FD：Tr σ = (3/Ω)∂E/∂lnΩ 被破坏";
}

INSTANTIATE_TEST_SUITE_P(StressTotalCases, StressTotalGoldenTest,
                         ::testing::Values("triclinic_general", "cubic_symmetric",
                                           "single_atom_large"));

// =====================================================================================
// 硬门 2：约定一致性 / 计数 / 权重 / 符号 —— 错总应力被总 FD 永久否决
// =====================================================================================
class StressTotalPinningTest : public ::testing::Test {
protected:
    void SetUp() override {
        const adm::CommunicationDomain cd;
        ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
        (void)cd;
    }
    TotalGolden golden;

    // 每个 Pinning 测试都先确认「正确七项之和」落在总 FD 容差内：这样任一测试都能独立抓到
    // 总装本身被改坏（漏项/错权重/重复计数/错约定/翻符号），而不只验证构造出的错变体。
    void expect_fd_close(const Assembled& assembled) const {
        EXPECT_LT(largest_difference(assembled.total, golden.fd_total),
                  GOLDEN_FINITE_DIFFERENCE_TOL * std::max(1.0, largest_magnitude(golden.fd_total)))
            << "正确的七项之和必须落在总 FD 容差内（约定一致）";
    }
};

TEST_F(StressTotalPinningTest, MissingEwaldTermIsRejectedByTotalFiniteDifference) {
    const adm::CommunicationDomain cd;
    const Assembled assembled = assemble(cd, golden);
    std::array<double, 6> wrong{};
    for (std::size_t component = 0; component < 6; ++component) {
        wrong[component] = assembled.total[component] - assembled.ewald[component];
    }
    expect_fd_close(assembled);
    EXPECT_GT(largest_difference(wrong, golden.fd_total), PINNING_MIN_GAP)
        << "漏 Ewald 的错总应力未被总 FD 否决";
    EXPECT_GT(largest_difference(golden.missing_ewald, golden.fd_total), PINNING_MIN_GAP);
}

TEST_F(StressTotalPinningTest, UnitKWeightIsRejectedByTotalFiniteDifference) {
    const adm::CommunicationDomain cd;
    const Assembled assembled = assemble(cd, golden);
    std::array<double, 6> wrong = assembled.hartree;
    for (std::size_t component = 0; component < 6; ++component) {
        wrong[component] += assembled.exchange_correlation[component] + assembled.local[component] +
                            assembled.nlcc[component] + assembled.ewald[component];
    }
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        for (std::size_t component = 0; component < 6; ++component) {
            // 错 k 权重：不乘 w_k（逐 k 直接相加）。
            wrong[component] +=
                assembled.kinetic[ik][component] + assembled.nonlocal[ik][component];
        }
    }
    expect_fd_close(assembled);
    EXPECT_GT(largest_difference(wrong, golden.fd_total), PINNING_MIN_GAP)
        << "未乘 k 权重的错总应力未被总 FD 否决";
    EXPECT_GT(largest_difference(golden.unit_kweight, golden.fd_total), PINNING_MIN_GAP);
}

TEST_F(StressTotalPinningTest, DuplicateHartreeIsRejectedByTotalFiniteDifference) {
    const adm::CommunicationDomain cd;
    const Assembled assembled = assemble(cd, golden);
    std::array<double, 6> wrong{};
    for (std::size_t component = 0; component < 6; ++component) {
        wrong[component] = assembled.total[component] + assembled.hartree[component];
    }
    expect_fd_close(assembled);
    EXPECT_GT(largest_difference(wrong, golden.fd_total), PINNING_MIN_GAP)
        << "重复计数（Hartree 加两次）未被总 FD 否决";
    EXPECT_GT(largest_difference(golden.double_hartree, golden.fd_total), PINNING_MIN_GAP);
}

TEST_F(StressTotalPinningTest, ConventionMismatchIsRejectedByTotalFiniteDifference) {
    const adm::CommunicationDomain cd;
    const Assembled assembled = assemble(cd, golden);
    // 正确的七项之和必须落在总 FD 容差内（约定一致）。
    expect_fd_close(assembled);
    std::array<double, 6> kinetic_sum{};
    std::array<double, 6> nonlocal_sum{};
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        for (std::size_t component = 0; component < 6; ++component) {
            kinetic_sum[component] += golden.k_weights[ik] * assembled.kinetic[ik][component];
            nonlocal_sum[component] += golden.k_weights[ik] * assembled.nonlocal[ik][component];
        }
    }
    // 错约定 A：把动能按「也应带 1/Ω」统一 ⇒ 多乘 1/Ω。
    std::array<double, 6> kinetic_wrong{};
    // 错约定 B：把非局域按「不该多除 Ω」统一 ⇒ 去掉 1/Ω。
    std::array<double, 6> nonlocal_wrong{};
    for (std::size_t component = 0; component < 6; ++component) {
        kinetic_wrong[component] =
            assembled.total[component] + (1.0 / golden.volume - 1.0) * kinetic_sum[component];
        nonlocal_wrong[component] =
            assembled.total[component] + (golden.volume - 1.0) * nonlocal_sum[component];
    }
    EXPECT_GT(largest_difference(kinetic_wrong, golden.fd_total), PINNING_MIN_GAP)
        << "「动能补 1/Ω」的错约定未被总 FD 否决";
    EXPECT_GT(largest_difference(nonlocal_wrong, golden.fd_total), PINNING_MIN_GAP)
        << "「非局域去 1/Ω」的错约定未被总 FD 否决";
    EXPECT_GT(largest_difference(golden.kinetic_scale_wrong, golden.fd_total), PINNING_MIN_GAP);
    EXPECT_GT(largest_difference(golden.nonlocal_scale_wrong, golden.fd_total), PINNING_MIN_GAP);
}

TEST_F(StressTotalPinningTest, FlippedEwaldSignIsRejectedByTotalFiniteDifference) {
    const adm::CommunicationDomain cd;
    const Assembled assembled = assemble(cd, golden);
    std::array<double, 6> wrong{};
    for (std::size_t component = 0; component < 6; ++component) {
        wrong[component] = assembled.total[component] - 2.0 * assembled.ewald[component];
    }
    expect_fd_close(assembled);
    EXPECT_GT(largest_difference(wrong, golden.fd_total), PINNING_MIN_GAP)
        << "翻 Ewald 符号的错总应力未被总 FD 否决";
    EXPECT_GT(largest_difference(golden.ewald_flipped, golden.fd_total), PINNING_MIN_GAP);
}

// =====================================================================================
// 硬门 3：解析锚点（立方对称 / 单原子大胞 / 迹等式）与「各项单独退化」
// =====================================================================================
class StressTotalAnchorTest : public ::testing::TestWithParam<const char*> {};

TEST_P(StressTotalAnchorTest, CubicLikeSymmetryHasEqualDiagonalAndZeroOffDiagonal) {
    const adm::CommunicationDomain cd;
    TotalGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
    ASSERT_TRUE(golden.impose_cubic) << "锚点用例须立方对称";
    const Assembled assembled = assemble(cd, golden);
    const double scale = std::max({1.0, std::abs(assembled.total[0]), std::abs(assembled.total[1]),
                                   std::abs(assembled.total[2])});
    EXPECT_NEAR(assembled.total[0], assembled.total[1], ANCHOR_TOL * scale) << name;
    EXPECT_NEAR(assembled.total[0], assembled.total[2], ANCHOR_TOL * scale) << name;
    for (std::size_t component = 3; component < 6; ++component) {
        EXPECT_NEAR(assembled.total[component], 0.0, ANCHOR_TOL * scale)
            << name << " 非对角分量 " << component;
    }
}

INSTANTIATE_TEST_SUITE_P(StressTotalSymmetricCases, StressTotalAnchorTest,
                         ::testing::Values("cubic_symmetric", "single_atom_large"));

TEST(StressTotalDegenerateTest, TotalEqualsTheOnlyNonzeroTerm) {
    // 七项各自「单独退化」：只给一项非零时总装必须逐位等于该项。
    const std::array<double, 6> value{0.11, -0.23, 0.37, 0.41, -0.53, 0.67};
    const std::array<double, 6> zero{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> weights{0.5, 0.25};
    std::vector<double> kinetic(12, 0.0);
    std::vector<double> nonlocal(12, 0.0);
    const std::vector<double> zero12(12, 0.0);
    for (std::size_t component = 0; component < 6; ++component) {
        kinetic[component] = value[component];
        kinetic[6 + component] = 2.0 * value[component];
        nonlocal[component] = value[component];
        nonlocal[6 + component] = 2.0 * value[component];
    }
    const auto total_of =
        [&](std::span<const double> kinetic_input, std::span<const double> nonlocal_input,
            std::span<const double> hartree, std::span<const double> exchange_correlation,
            std::span<const double> local, std::span<const double> nlcc,
            std::span<const double> ewald) {
            std::array<double, 7> output{};
            output[6] = 42.5;
            EXPECT_EQ(adm::calc_stress_total(1.0, weights, kinetic_input, nonlocal_input, hartree,
                                             exchange_correlation, local, nlcc, ewald,
                                             std::span<double>(output.data(), 6)),
                      adm::StressStatus::OK);
            EXPECT_DOUBLE_EQ(output[6], 42.5);
            return to_array(std::span<const double>(output.data(), 6));
        };
    // 0.5·value + 0.25·(2·value) = value（每项各一次）。
    EXPECT_TRUE(total_of(kinetic, zero12, zero, zero, zero, zero, zero) == value) << "kinetic";
    EXPECT_TRUE(total_of(zero12, nonlocal, zero, zero, zero, zero, zero) == value) << "nonlocal";
    EXPECT_TRUE(total_of(zero12, zero12, value, zero, zero, zero, zero) == value) << "hartree";
    EXPECT_TRUE(total_of(zero12, zero12, zero, value, zero, zero, zero) == value) << "xc";
    EXPECT_TRUE(total_of(zero12, zero12, zero, zero, value, zero, zero) == value) << "local";
    EXPECT_TRUE(total_of(zero12, zero12, zero, zero, zero, value, zero) == value) << "nlcc";
    EXPECT_TRUE(total_of(zero12, zero12, zero, zero, zero, zero, value) == value) << "ewald";
    // 全零输入 ⇒ 全零输出（含 nk = 0 的合法退化）。
    const std::vector<double> no_weights;
    EXPECT_TRUE(total_of(zero12, zero12, zero, zero, zero, zero, zero) == zero);
    std::array<double, 7> output{};
    EXPECT_EQ(adm::calc_stress_total(1.0, no_weights, std::span<const double>{},
                                     std::span<const double>{}, zero, zero, zero, zero, zero,
                                     std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_TRUE(to_array(std::span<const double>(output.data(), 6)) == zero);
}

// =====================================================================================
// 硬门 4：同口径归约（k 权重在逐 k 全局值上乘一次；P = 1/2/4 同一 golden）
// =====================================================================================
TEST(StressTotalReductionTest, WeightedKSumUsesGlobalPerKValues) {
    const adm::CommunicationDomain cd;
    TotalGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const Assembled assembled = assemble(cd, golden);
    // 逐 k 内核已做全局 allreduce：总装结果在 P = 1/2/4 都必须等于同一份 numpy 解析总应力。
    expect_close(assembled.total, golden.analytic_total, GOLDEN_ANALYTIC_TOL, "total-analytic");
    // 指纹：k 权重必须在逐 k 全局值上乘一次（未加权 k 和与正确值差 ~2e-2）。
    std::array<double, 6> unweighted{};
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        for (std::size_t component = 0; component < 6; ++component) {
            unweighted[component] +=
                assembled.kinetic[ik][component] + assembled.nonlocal[ik][component];
        }
    }
    for (std::size_t component = 0; component < 6; ++component) {
        unweighted[component] +=
            assembled.hartree[component] + assembled.exchange_correlation[component] +
            assembled.local[component] + assembled.nlcc[component] + assembled.ewald[component];
    }
    const double scale = std::max(largest_magnitude(assembled.total), 1e-12);
    EXPECT_GT(largest_difference(unweighted, assembled.total), REDUCTION_FINGERPRINT * scale)
        << "未加权 k 和与正确总应力几乎相同：该算例抓不到 k 权重错误";
    // 每个 rank 上的总装结果逐位一致（若本层多做了 allreduce 会在 P≥2 放大 P 倍，
    // 从而不等于 numpy 全局解析值——ctest 的 MPI-2 与手动 mpirun -n4 覆盖此路径）。
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_TRUE(std::isfinite(assembled.total[component]));
    }
}

// =====================================================================================
// 硬门 5：守卫（形状 / 数值 / 输出不动）与零热路径分配
// =====================================================================================
TEST(StressTotalGuardTest, ShapeAndValueGuardsLeaveOutputUntouched) {
    const std::vector<double> weights{0.5, 0.5};
    std::vector<double> kinetic(12, 0.1);
    std::vector<double> nonlocal(12, 0.2);
    const std::array<double, 6> six{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    std::array<double, 7> output{};
    output[6] = 42.5;
    const auto invoke = [&](double volume, std::span<const double> weight_span,
                            std::span<const double> kinetic_span,
                            std::span<const double> nonlocal_span, std::span<const double> one) {
        return adm::calc_stress_total(volume, weight_span, kinetic_span, nonlocal_span, one, one,
                                      one, one, one, std::span<double>(output.data(), 6));
    };
    const std::array<double, 5> five{};
    // 形状错：stress_6 不是 6。
    EXPECT_EQ(adm::calc_stress_total(1.0, weights, kinetic, nonlocal, six, six, six, six, six,
                                     std::span<double>(output.data(), 5)),
              adm::StressStatus::BAD_SHAPE);
    // 形状错：全局项不是 6。
    EXPECT_EQ(invoke(1.0, weights, kinetic, nonlocal, five), adm::StressStatus::BAD_SHAPE);
    // 形状错：逐 k 数组长度 != 6·nk。
    EXPECT_EQ(invoke(1.0, weights, std::span<const double>(kinetic.data(), 6), nonlocal, six),
              adm::StressStatus::BAD_SHAPE);
    // 数值错：Ω 非正 / 非有限。
    EXPECT_EQ(invoke(0.0, weights, kinetic, nonlocal, six), adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(invoke(-8.0, weights, kinetic, nonlocal, six), adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(invoke(std::numeric_limits<double>::quiet_NaN(), weights, kinetic, nonlocal, six),
              adm::StressStatus::BAD_VALUE);
    // 数值错：k 权重负 / 非有限。
    const std::vector<double> negative_weights{0.5, -0.5};
    EXPECT_EQ(invoke(1.0, negative_weights, kinetic, nonlocal, six), adm::StressStatus::BAD_VALUE);
    const std::vector<double> nan_weights{0.5, std::numeric_limits<double>::quiet_NaN()};
    EXPECT_EQ(invoke(1.0, nan_weights, kinetic, nonlocal, six), adm::StressStatus::BAD_VALUE);
    // 数值错：贡献非有限。
    std::vector<double> dirty_kinetic = kinetic;
    dirty_kinetic[3] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(invoke(1.0, weights, dirty_kinetic, nonlocal, six), adm::StressStatus::BAD_VALUE);
    // 以上错误都不得写输出（不用零桩假装成功）。
    EXPECT_DOUBLE_EQ(output[6], 42.5);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(output[component], 0.0);
    }
}

TEST(StressTotalMemoryTest, ZeroAllocationAndOverwriteOnly) {
    // nk 很大也不分配：本层只读 nk·6 的输入 + 6 个栈上标量，**没有 ng×ng**（看不到 ng）。
    constexpr std::size_t NK = 1024;
    std::vector<double> weights(NK, 1.0 / static_cast<double>(NK));
    std::vector<double> kinetic(6 * NK, 0.01);
    std::vector<double> nonlocal(6 * NK, 0.02);
    const std::array<double, 6> six{0.1, -0.2, 0.3, 0.4, -0.5, 0.6};
    std::array<double, 8> output{};
    output[6] = 42.5;
    output[7] = -7.5;
    {
        const AllocationProbe probe;
        EXPECT_EQ(adm::calc_stress_total(8.0, weights, kinetic, nonlocal, six, six, six, six, six,
                                         std::span<double>(output.data(), 6)),
                  adm::StressStatus::OK);
        EXPECT_EQ(probe.count(), 0U) << "calc_stress_total 热路径发生了堆分配";
    }
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "只写 [0,6)";
    EXPECT_DOUBLE_EQ(output[7], -7.5) << "只写 [0,6)";
    // 逐位等于 Σ_k w_k(0.01+0.02) + 5·six。
    for (std::size_t component = 0; component < 6; ++component) {
        const double expected = 0.03 + 5.0 * six[component];
        EXPECT_NEAR(output[component], expected, GOLDEN_ANALYTIC_TOL * std::max(1.0, expected));
    }
}

} // namespace
