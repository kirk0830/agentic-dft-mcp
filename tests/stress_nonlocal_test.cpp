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
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/kb.h"
#include "adm/scf/stress.h"

// 解析应力第五子卡：Kleinman-Bylander 非局域赝势项（report ⑤）+ ∂β̃/∂ε 导数核 + 投影子重叠
// q_ab = P†P（后者只作钉死 report 陷阱的操作数）。硬门：
//  1. 径向导数核 R_p'(|q|) 对单点网格闭式锚点与多点中心差分；
//  2. ∂P/∂ε 逐列对 calc_kb_factorization 的**独立**中心差分（同时钉死相位应变不变）；
//  3. 组装对 Python 独立前向 FD（tools/gen_stress_nonlocal_golden.py；固定 G 集合，只仿射变形）；
//  4. 退化算例在测试侧完全独立重建 P/C/能量并 FD（含 G+k=0 行与 report ⑤ 的 q 项）；
//  5. 通量符号 / 错系数 / report ⑤ 的 −ε_nk·q_ab 项由 golden 的 FD 与三个错值永久钉死；
//  6. q_ab = P†P 的闭式锚点、厄米性、golden 对照；立方对称；同口径归约；守卫；
//     零热路径分配、scratch 复用与流式（不物化 dbecp 全张量、不构造 ng×ng）。

namespace {

using Complex = std::complex<double>;

//: 对 Python 解析基准（numpy 独立转写同一公式）的判据：只差求和顺序，纯相对。
constexpr double GOLDEN_ANALYTIC_TOL = 1e-12;
//: 对 Python 有限差分基准的判据：h = 1e-3 固定 G 集合，实测最大偏差 1.6e-7（见数据目录 README），
//: 取 1e-5 留两个量级余量。
constexpr double GOLDEN_CENTRAL_TOL = 1e-5;
//: 解析锚点（单点网格闭式 / G+k=0 约定 / 对称性）判据。
constexpr double ANCHOR_TOL = 1e-12;
//: q_ab 闭式锚点判据（离散和 vs 连续积分）。
constexpr double OVERLAP_ANCHOR_TOL = 1e-10;
//: ∂P/∂ε 对独立中心差分的相对判据（实测 ~1e-9）。
constexpr double PROJECTOR_FD_TOL = 1e-5;
//: 退化算例里 dbecp 由测试侧中心差分给出，恒等式 σ = σ_diag + 2/Ω²·flux 的判据相应放宽到
//: 1e-8（实测最大偏差 1.1e-10，与 FD 步长 h = 1e-4 的截断误差同量级）。
constexpr double DERIVATIVE_FD_TOL = 1e-8;
//: 符号/错系数钉死的最小可观测差距（实测：翻转 ≥7.1e-3，错系数 ≥3.6e-3）。
constexpr double SIGN_PINNING_MIN_GAP = 1e-3;
//: report ⑤ 的 q 项钉死差距（实测 ≥26，量级由 ng·rank 决定）。
constexpr double TRAP_PINNING_MIN_GAP = 1e-2;
//: 归约抗变异指纹（缺 allreduce 时 P>1 只看本地部分和）。
constexpr double REDUCTION_FINGERPRINT = 1e-2;
//: 脏 scratch 的哨兵量级（具名常量，避免裸字面量）。
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
//: 库仑因子 4π（e² = 1，Hartree）。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;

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

//: 球 Bessel j₀/j₁ 与 j₁' 的独立闭式（测试侧，不调被测 bessel，避免同源）。
double j_zero(double argument) {
    if (argument == 0.0) {
        return 1.0;
    }
    return std::sin(argument) / argument;
}

double j_one(double argument) {
    if (argument == 0.0) {
        return 0.0;
    }
    return std::sin(argument) / (argument * argument) - std::cos(argument) / argument;
}

double j_one_prime(double argument) {
    if (argument == 0.0) {
        return 1.0 / 3.0;
    }
    return j_zero(argument) - 2.0 * j_one(argument) / argument;
}

//: l = 1 实球谐的归一系数 √(3/4π)。
double p_harmonic_prefactor() {
    return std::sqrt(3.0 / (4.0 * std::numbers::pi));
}

//: (−i)^l 的精确值（测试侧独立实现；与 kb.h / stress.h 的相位约定同一语义）。
Complex channel_phase(int angular_momentum) {
    switch (angular_momentum % 4) {
    case 0:
        return {1.0, 0.0};
    case 1:
        return {0.0, -1.0};
    case 2:
        return {-1.0, 0.0};
    default:
        return {0.0, 1.0};
    }
}

double norm3(const double* row) {
    return std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
}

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

// --- golden 数据（tools/gen_stress_nonlocal_golden.py 生成；全局 G 行按块切给各 rank）-------
struct NonlocalGolden {
    std::string name;
    bool impose_cubic = false;
    std::size_t ng = 0;
    std::size_t nbare = 0;
    std::size_t nmesh = 0;
    std::size_t nproj = 0;
    std::size_t rank = 0;
    std::size_t nband = 0;
    std::size_t natom = 0;
    double volume = 0.0;
    double central_step = 0.0;
    double cutoff = 0.0;
    std::vector<int> angular_momenta;       // (nproj,)
    std::vector<double> grid_radius;        // (nmesh,)
    std::vector<double> grid_weights;       // (nmesh,)
    std::vector<double> beta_radial;        // (nproj*nmesh,)
    std::vector<double> projector_coupling; // (nproj*nproj,)
    std::vector<double> channel_coupling;   // (rank*rank,)
    std::vector<double> atom_positions;     // (3*natom,)
    std::vector<double> g_shifted;          // (3*ng,)
    std::vector<double> reference_g_cart;   // (3*nbare,)
    std::vector<double> occupation;         // (nband,)
    std::vector<Complex> wfc_bands;         // (nband*ng,)
    std::vector<Complex> kb_overlap;        // (nband*rank,)
    std::vector<Complex> projector_overlap; // (rank*rank, bare G 集上的 P†P)
    std::array<double, 6> analytic{};
    std::array<double, 6> analytic_flipped{};
    std::array<double, 6> analytic_doubled{};
    std::array<double, 6> analytic_overlap{};
    std::array<double, 6> overlap_shift{};
    std::array<double, 6> central{};
    double trace_central = 0.0;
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

void load_counted_complex(TokenStream& input, std::vector<Complex>& values) {
    const std::size_t count = input.next_size();
    values.resize(count / 2);
    for (Complex& value : values) {
        value = input.next_complex();
    }
}

void load_fixed_vector(TokenStream& input, std::vector<double>& values, std::size_t count) {
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
}

void load_fixed_int(TokenStream& input, std::vector<int>& values, std::size_t count) {
    values.resize(count);
    for (int& value : values) {
        value = static_cast<int>(input.next_size());
    }
}

void load_six(TokenStream& input, std::array<double, 6>& values) {
    input.next_size(); // 令牌 `6`
    for (double& value : values) {
        value = input.next_double();
    }
}

bool load_golden(const std::string& path, NonlocalGolden& golden) {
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
        } else if (key == "ng") {
            golden.ng = input.next_size();
        } else if (key == "nbare") {
            golden.nbare = input.next_size();
        } else if (key == "nmesh") {
            golden.nmesh = input.next_size();
        } else if (key == "nproj") {
            golden.nproj = input.next_size();
        } else if (key == "rank") {
            golden.rank = input.next_size();
        } else if (key == "nband") {
            golden.nband = input.next_size();
        } else if (key == "natom") {
            golden.natom = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            golden.cutoff = input.next_double();
        } else if (key == "fd_step") {
            golden.central_step = input.next_double();
        } else if (key == "angular_momenta") {
            load_fixed_int(input, golden.angular_momenta, golden.nproj);
        } else if (key == "grid_radius") {
            load_fixed_vector(input, golden.grid_radius, golden.nmesh);
        } else if (key == "grid_weights") {
            load_fixed_vector(input, golden.grid_weights, golden.nmesh);
        } else if (key == "beta_radial") {
            load_fixed_vector(input, golden.beta_radial, golden.nproj * golden.nmesh);
        } else if (key == "projector_coupling") {
            load_fixed_vector(input, golden.projector_coupling, golden.nproj * golden.nproj);
        } else if (key == "channel_coupling") {
            load_fixed_vector(input, golden.channel_coupling, golden.rank * golden.rank);
        } else if (key == "atom_positions") {
            load_fixed_vector(input, golden.atom_positions, 3 * golden.natom);
        } else if (key == "g_shifted") {
            load_fixed_vector(input, golden.g_shifted, 3 * golden.ng);
        } else if (key == "reference_g_cart") {
            load_fixed_vector(input, golden.reference_g_cart, 3 * golden.nbare);
        } else if (key == "wfc_bands") {
            load_counted_complex(input, golden.wfc_bands);
        } else if (key == "occupation") {
            load_fixed_vector(input, golden.occupation, golden.nband);
        } else if (key == "kb_overlap") {
            load_counted_complex(input, golden.kb_overlap);
        } else if (key == "projector_overlap") {
            load_counted_complex(input, golden.projector_overlap);
        } else if (key == "analytic") {
            load_six(input, golden.analytic);
        } else if (key == "analytic_flipped") {
            load_six(input, golden.analytic_flipped);
        } else if (key == "analytic_doubled") {
            load_six(input, golden.analytic_doubled);
        } else if (key == "analytic_overlap") {
            load_six(input, golden.analytic_overlap);
        } else if (key == "overlap_shift") {
            load_six(input, golden.overlap_shift);
        } else if (key == "fd_nonlocal") {
            load_six(input, golden.central);
        } else if (key == "trace_fd_nonlocal") {
            golden.trace_central = input.next_double();
        } else {
            return false;
        }
    }
    return golden.g_shifted.size() == golden.ng * 3 &&
           golden.reference_g_cart.size() == golden.nbare * 3 &&
           golden.wfc_bands.size() == golden.nband * golden.ng &&
           golden.kb_overlap.size() == golden.nband * golden.rank &&
           golden.projector_overlap.size() == golden.rank * golden.rank &&
           golden.channel_coupling.size() == golden.rank * golden.rank &&
           golden.atom_positions.size() == 3 * golden.natom &&
           golden.beta_radial.size() == golden.nproj * golden.nmesh && golden.central_step > 0.0;
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress_nonlocal/" + name + ".txt";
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

//: 本 rank 的 G 侧局部输入（G+k 行与波函数列）；becp/C/径向网格/原子位置是复制或全局量
//: （becp 是 hpsi_kb 已归约的输出，按契约**不切**）。
struct LocalWaves {
    std::size_t ng = 0;
    std::vector<double> g_shifted;
    std::vector<Complex> wfc_bands;
};

LocalWaves slice_waves(const NonlocalGolden& golden, const BlockSlice& slice) {
    LocalWaves local;
    local.ng = slice.size();
    local.g_shifted.resize(local.ng * 3);
    local.wfc_bands.resize(golden.nband * local.ng);
    for (std::size_t row = 0; row < local.ng; ++row) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            local.g_shifted[row * 3 + coordinate] =
                golden.g_shifted[(slice.start + row) * 3 + coordinate];
        }
        for (std::size_t band = 0; band < golden.nband; ++band) {
            local.wfc_bands[band * local.ng + row] =
                golden.wfc_bands[band * golden.ng + slice.start + row];
        }
    }
    return local;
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

//: 解析应力核的 scratch 集合（调用方预分配；热路径零分配）。
struct NonlocalScratch {
    std::vector<double> g_norm;                // ng
    std::vector<double> unit_vectors;          // 3*ng
    std::vector<double> integrand;             // nmesh
    std::vector<double> radial_fourier;        // nproj*ng
    std::vector<double> radial_derivative;     // nproj*ng
    std::vector<double> harmonic;              // ng
    std::vector<Complex> atom_phase;           // ng
    std::vector<Complex> projector_derivative; // ng*rank
    std::vector<Complex> kb_derivative_local;  // nband*rank（本 rank 的 dbecp 部分和）
};

NonlocalScratch make_scratch(const NonlocalGolden& golden, std::size_t ng_local, double fill) {
    const std::size_t ng = std::max(ng_local, std::size_t{1});
    const std::size_t nmesh = std::max(golden.nmesh, std::size_t{1});
    const std::size_t nproj = std::max(golden.nproj, std::size_t{1});
    const std::size_t rank = std::max(golden.rank, std::size_t{1});
    const std::size_t nband = std::max(golden.nband, std::size_t{1});
    NonlocalScratch scratch;
    scratch.g_norm.assign(ng, fill);
    scratch.unit_vectors.assign(3 * ng, fill);
    scratch.integrand.assign(nmesh, fill);
    scratch.radial_fourier.assign(nproj * ng, fill);
    scratch.radial_derivative.assign(nproj * ng, fill);
    scratch.harmonic.assign(ng, fill);
    scratch.atom_phase.assign(ng, Complex(fill, fill));
    scratch.projector_derivative.assign(ng * rank, Complex(fill, fill));
    scratch.kb_derivative_local.assign(nband * rank, Complex(fill, fill));
    return scratch;
}

adm::StressStatus invoke_nonlocal(const adm::CommunicationDomain& cd, const NonlocalGolden& golden,
                                  const LocalWaves& local, NonlocalScratch& scratch,
                                  std::span<double> stress_6) {
    return adm::calc_stress_nonlocal(
        cd, golden.occupation, local.wfc_bands, golden.kb_overlap, golden.beta_radial,
        golden.angular_momenta, golden.channel_coupling, golden.atom_positions, local.g_shifted,
        golden.grid_radius, golden.grid_weights, golden.volume, scratch.g_norm,
        scratch.unit_vectors, scratch.integrand, scratch.radial_fourier, scratch.radial_derivative,
        scratch.harmonic, scratch.atom_phase, scratch.projector_derivative,
        scratch.kb_derivative_local, stress_6);
}

std::array<double, 6> call_nonlocal(const adm::CommunicationDomain& cd,
                                    const NonlocalGolden& golden, const LocalWaves& local,
                                    NonlocalScratch& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5; // 尾哨兵：内核只写 [0,6)
    EXPECT_EQ(invoke_nonlocal(cd, golden, local, scratch, std::span<double>(output.data(), 6)),
              adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

//: calc_kb_factorization 的 scratch（FD 对照用；与 kb.h 同一组七个缓冲区 + 两个输出）。
struct FactorizationScratch {
    std::vector<double> g_norm;
    std::vector<double> unit_vectors;
    std::vector<double> integrand;
    std::vector<double> radial_fourier;
    std::vector<double> channel_fourier;
    std::vector<Complex> atom_phase;
    std::vector<Complex> projectors;
    std::vector<double> channel_coupling;
};

FactorizationScratch make_factorization_scratch(std::size_t ng, std::size_t nmesh,
                                                std::size_t nproj, std::size_t rank) {
    FactorizationScratch scratch;
    scratch.g_norm.assign(ng, 0.0);
    scratch.unit_vectors.assign(3 * ng, 0.0);
    scratch.integrand.assign(nmesh, 0.0);
    scratch.radial_fourier.assign(nproj * ng, 0.0);
    scratch.channel_fourier.assign(nproj * ng, 0.0);
    scratch.atom_phase.assign(ng, Complex(0.0, 0.0));
    scratch.projectors.assign(ng * rank, Complex(0.0, 0.0));
    scratch.channel_coupling.assign(rank * rank, 0.0);
    return scratch;
}

void call_factorization(const NonlocalGolden& golden, std::span<const double> g_shifted,
                        std::span<const double> atom_positions, FactorizationScratch& scratch) {
    adm::calc_kb_factorization(
        golden.beta_radial, golden.angular_momenta, golden.projector_coupling, atom_positions,
        g_shifted, golden.grid_radius, golden.grid_weights, scratch.g_norm, scratch.unit_vectors,
        scratch.integrand, scratch.radial_fourier, scratch.channel_fourier, scratch.atom_phase,
        scratch.projectors, scratch.channel_coupling);
}

// --- 应变矩阵工具（FD 口径与 stress-01..04 相同）------------------------------------------
double matrix_determinant(const std::array<double, 9>& matrix) {
    return matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
           matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
           matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
}

std::array<double, 9> invert_matrix(const std::array<double, 9>& matrix) {
    const double determinant = matrix_determinant(matrix);
    std::array<double, 9> inverse{};
    inverse[0] = (matrix[4] * matrix[8] - matrix[5] * matrix[7]) / determinant;
    inverse[1] = (matrix[2] * matrix[7] - matrix[1] * matrix[8]) / determinant;
    inverse[2] = (matrix[1] * matrix[5] - matrix[2] * matrix[4]) / determinant;
    inverse[3] = (matrix[5] * matrix[6] - matrix[3] * matrix[8]) / determinant;
    inverse[4] = (matrix[0] * matrix[8] - matrix[2] * matrix[6]) / determinant;
    inverse[5] = (matrix[2] * matrix[3] - matrix[0] * matrix[5]) / determinant;
    inverse[6] = (matrix[3] * matrix[7] - matrix[4] * matrix[6]) / determinant;
    inverse[7] = (matrix[1] * matrix[6] - matrix[0] * matrix[7]) / determinant;
    inverse[8] = (matrix[0] * matrix[4] - matrix[1] * matrix[3]) / determinant;
    return inverse;
}

//: 只改一个张量分量：F = 1 + entry·|rows⟩⟨columns|（∂P/∂ε_ij 的定义口径）。
std::array<double, 9> entry_factor(std::size_t rows, std::size_t columns, double entry) {
    std::array<double, 9> factor{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    factor[rows * 3 + columns] += entry;
    return factor;
}

//: 对称应变：ε_rows,columns = ε_columns,rows = entry（另一半不独立）。
std::array<double, 9> symmetric_factor(std::size_t rows, std::size_t columns, double entry) {
    std::array<double, 9> factor = entry_factor(rows, columns, entry);
    if (rows != columns) {
        factor[columns * 3 + rows] += entry;
    }
    return factor;
}

//: 倒格矢的仿射变形 q(ε) = (1+ε)^{-T}q（行主序；q_i 的应变导数原语是 −q_iq_j）。
std::vector<double> deform_vectors(std::span<const double> vectors,
                                   const std::array<double, 9>& factor) {
    const std::size_t ng = vectors.size() / 3;
    const std::array<double, 9> inverse = invert_matrix(factor);
    std::vector<double> deformed(vectors.size(), 0.0);
    for (std::size_t row = 0; row < ng; ++row) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            double value = 0.0;
            for (std::size_t other = 0; other < 3; ++other) {
                // (F^{-T}q)_a = Σ_o (F^{-1})_{oa}·q_o：单分量应变下 F 不对称，转置不可省。
                value += inverse[other * 3 + coordinate] * vectors[row * 3 + other];
            }
            deformed[row * 3 + coordinate] = value;
        }
    }
    return deformed;
}

//: 原子位置的仿射变形 R(ε) = (1+ε)R（分数坐标固定 ⇒ q·R 应变不变）。
std::vector<double> deform_positions(std::span<const double> positions,
                                     const std::array<double, 9>& factor) {
    const std::size_t natom = positions.size() / 3;
    std::vector<double> deformed(positions.size(), 0.0);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            double value = 0.0;
            for (std::size_t other = 0; other < 3; ++other) {
                // (F R)_c = Σ_o F_{co}·R_o（单分量应变下 F 不对称，转置不可省）。
                value += positions[atom * 3 + other] * factor[coordinate * 3 + other];
            }
            deformed[atom * 3 + coordinate] = value;
        }
    }
    return deformed;
}

// =====================================================================================
// 硬门 1：径向导数核 R_p'(|q|) 的闭式锚点与中心差分
// =====================================================================================
TEST(KbRadialDerivativeTest, SinglePointGridMatchesClosedForm) {
    // 单点径向网格：R_p(q) = (rβ)·r·rab·j_l(q r) 与 R_p'(q) 都有精确闭式（j₀/j₁' 见上）。
    const std::array<double, 1> radius{1.7};
    const std::array<double, 1> weights{0.8};
    const std::array<double, 2> beta_radial{0.9, 0.45}; // l=0 与 l=1 的 r·β
    const std::array<int, 2> angular_momenta{0, 1};
    const std::array<double, 4> g_norm{0.0, 0.35, 1.2, 2.7};
    std::array<double, 2 * 4> radial{};
    std::array<double, 2 * 4> derivative{};
    std::array<double, 1> integrand{};

    adm::calc_kb_radial_derivative(beta_radial, angular_momenta, radius, weights, g_norm, integrand,
                                   std::span<double>(radial.data(), radial.size()),
                                   std::span<double>(derivative.data(), derivative.size()));
    const double measure = 1.7 * 0.8;
    for (std::size_t ig = 0; ig < g_norm.size(); ++ig) {
        const double argument = g_norm[ig] * 1.7;
        const double expected_zero = 0.9 * measure * j_zero(argument);
        const double expected_zero_derivative = -0.9 * measure * 1.7 * j_one(argument);
        const double expected_one = 0.45 * measure * j_one(argument);
        const double expected_one_derivative =
            g_norm[ig] > 0.0 ? 0.45 * measure * 1.7 * j_one_prime(argument) : 0.0;
        EXPECT_NEAR(radial[ig], expected_zero, ANCHOR_TOL * std::max(1.0, std::abs(expected_zero)))
            << "R_0 锚点 |q|=" << g_norm[ig];
        EXPECT_NEAR(derivative[ig], expected_zero_derivative,
                    ANCHOR_TOL * std::max(1.0, std::abs(expected_zero_derivative)))
            << "R_0' 锚点 |q|=" << g_norm[ig];
        EXPECT_NEAR(radial[4 + ig], expected_one,
                    ANCHOR_TOL * std::max(1.0, std::abs(expected_one)))
            << "R_1 锚点 |q|=" << g_norm[ig];
        EXPECT_NEAR(derivative[4 + ig], expected_one_derivative,
                    ANCHOR_TOL * std::max(1.0, std::abs(expected_one_derivative)))
            << "R_1' 锚点 |q|=" << g_norm[ig];
    }
    EXPECT_DOUBLE_EQ(derivative[0], 0.0) << "R_0'(0) = 0（j₁(0) = 0）";
}

TEST(KbRadialDerivativeTest, DerivativeMatchesCentralDifference) {
    // 多点网格上 R_p'(q) vs R_p(q) 的中心差分（两条代码路径互相钉死）。
    const std::array<double, 4> radius{0.6, 1.4, 2.7, 4.5};
    const std::array<double, 4> weights{0.4, 0.9, 1.8, 3.2};
    std::array<double, 2 * 4> beta_radial{};
    for (std::size_t index = 0; index < radius.size(); ++index) {
        beta_radial[index] = 0.5 * std::exp(-radius[index] * radius[index]) + 0.02;
        beta_radial[4 + index] = radius[index] * std::exp(-0.5 * radius[index]);
    }
    const std::array<int, 2> angular_momenta{0, 1};
    constexpr double STEP = 1e-5;
    for (const double center_norm : {0.4, 1.1, 2.3}) {
        const std::array<double, 1> center{center_norm};
        const std::array<double, 1> plus{center_norm + STEP};
        const std::array<double, 1> minus{center_norm - STEP};
        std::array<double, 2> radial{};
        std::array<double, 2> derivative{};
        std::array<double, 2> unused{};
        std::array<double, 2> radial_plus{};
        std::array<double, 2> radial_minus{};
        std::array<double, 4> integrand{};
        adm::calc_kb_radial_derivative(beta_radial, angular_momenta, radius, weights, center,
                                       integrand, std::span<double>(radial.data(), 2),
                                       std::span<double>(derivative.data(), 2));
        adm::calc_kb_radial_derivative(beta_radial, angular_momenta, radius, weights, plus,
                                       integrand, std::span<double>(radial_plus.data(), 2),
                                       std::span<double>(unused.data(), 2));
        adm::calc_kb_radial_derivative(beta_radial, angular_momenta, radius, weights, minus,
                                       integrand, std::span<double>(radial_minus.data(), 2),
                                       std::span<double>(unused.data(), 2));
        for (std::size_t projector = 0; projector < 2; ++projector) {
            const double expected =
                (radial_plus[projector] - radial_minus[projector]) / (2.0 * STEP);
            EXPECT_NEAR(derivative[projector], expected,
                        PROJECTOR_FD_TOL * std::max(1.0, std::abs(expected)))
                << "R'" << projector << " vs 中心差分 |q|=" << center_norm;
        }
    }
}

TEST(KbRadialDerivativeTest, GaussianBetaMatchesContinuousTransform) {
    // β(r) = N·e^{−αr²}（(rβ)(r) = N·r·e^{−αr²}）：
    // R_0(q) = ∫ (rβ)·r·j₀(qr) dr = N·√π/(4α^{3/2})·e^{−q²/(4α)}（α = 1）。
    // 离散化为 h = 1e-4 的矩形和（f(0) = 0、上端 e^{−64} 可忽略），判据 1e-6 相对。
    constexpr double STEP = 1e-4;
    constexpr std::size_t COUNT = 80001;
    constexpr double ALPHA = 1.0;
    constexpr double AMPLITUDE = 1.7;
    std::vector<double> radius(COUNT);
    std::vector<double> weights(COUNT, STEP);
    std::vector<double> beta_radial(COUNT);
    for (std::size_t index = 0; index < COUNT; ++index) {
        radius[index] = STEP * static_cast<double>(index);
        beta_radial[index] =
            AMPLITUDE * radius[index] * std::exp(-ALPHA * radius[index] * radius[index]);
    }
    const std::array<int, 1> angular_momenta{0};
    const std::array<double, 4> g_norm{0.0, 0.5, 1.5, 3.0};
    std::array<double, 4> radial{};
    std::array<double, 4> derivative{};
    std::vector<double> integrand(COUNT);
    adm::calc_kb_radial_derivative(beta_radial, angular_momenta, radius, weights, g_norm, integrand,
                                   std::span<double>(radial.data(), 4),
                                   std::span<double>(derivative.data(), 4));
    const double gaussian_norm =
        AMPLITUDE * std::sqrt(std::numbers::pi) / (4.0 * ALPHA * std::sqrt(ALPHA));
    for (std::size_t index = 0; index < g_norm.size(); ++index) {
        const double expected =
            gaussian_norm * std::exp(-g_norm[index] * g_norm[index] / (4.0 * ALPHA));
        EXPECT_NEAR(radial[index], expected, 1e-6 * std::max(1.0, std::abs(expected)))
            << "Gaussian β̃ 闭式 |q|=" << g_norm[index];
        // R_0' = −(q/(2α))·R_0（高斯变换的自相似性）。
        const double expected_derivative = -0.5 * g_norm[index] / ALPHA * expected;
        EXPECT_NEAR(derivative[index], expected_derivative,
                    1e-6 * std::max(1.0, std::abs(expected_derivative)))
            << "Gaussian β̃' 闭式 |q|=" << g_norm[index];
    }
}

// =====================================================================================
// 硬门 2：∂P/∂ε 逐列对 calc_kb_factorization 的独立中心差分
// =====================================================================================
TEST(KbProjectorDerivativeTest, MatchesFiniteDifferenceOfFactorization) {
    const adm::CommunicationDomain cd;
    NonlocalGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWaves local = slice_waves(golden, slice);
    const std::size_t ng = local.ng;
    if (ng == 0) {
        return; // 本 rank 无 G：P 为空，无 FD 对象。
    }

    FactorizationScratch scratch =
        make_factorization_scratch(ng, golden.nmesh, golden.nproj, golden.rank);
    call_factorization(golden, local.g_shifted, golden.atom_positions, scratch);
    // C 的块结构（只同原子 + 同 (l,m)）与 golden 逐位一致：FD 用的 D 与应力用的 C 同源。
    for (std::size_t index = 0; index < golden.rank * golden.rank; ++index) {
        const double expected = golden.channel_coupling[index];
        EXPECT_NEAR(scratch.channel_coupling[index], expected,
                    GOLDEN_ANALYTIC_TOL * std::max(1.0, std::abs(expected)))
            << "C 块结构 index=" << index;
    }

    // ∂P 的输入：本 rank 的 |G+k| / 单位方向（与 stress 同式，但由测试独立算）。
    std::vector<double> g_norm(ng, 0.0);
    std::vector<double> unit_vectors(3 * ng, 0.0);
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double norm = norm3(local.g_shifted.data() + ig * 3);
        g_norm[ig] = norm;
        const double denominator = norm > 0.0 ? norm : 1.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            unit_vectors[ig * 3 + coordinate] = local.g_shifted[ig * 3 + coordinate] / denominator;
        }
    }
    std::vector<double> integrand(golden.nmesh, 0.0);
    std::vector<double> radial_fourier(golden.nproj * ng, 0.0);
    std::vector<double> radial_derivative(golden.nproj * ng, 0.0);
    adm::calc_kb_radial_derivative(golden.beta_radial, golden.angular_momenta, golden.grid_radius,
                                   golden.grid_weights, g_norm, integrand, radial_fourier,
                                   radial_derivative);
    std::vector<double> harmonic(ng, 0.0);
    std::vector<Complex> atom_phase(ng, Complex(0.0, 0.0));
    std::vector<Complex> derivative(ng * golden.rank, Complex(0.0, 0.0));

    constexpr double STEP = 5e-5;
    const auto maximum_magnitude = [](std::span<const Complex> values) {
        double maximum = 0.0;
        for (const Complex value : values) {
            maximum = std::max(maximum, std::abs(value));
        }
        return maximum;
    };
    const double reference_scale = maximum_magnitude(scratch.projectors);
    ASSERT_GT(reference_scale, 0.0);

    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = adm::STRAIN_COMPONENTS[component][0];
        const std::size_t columns = adm::STRAIN_COMPONENTS[component][1];
        adm::calc_kb_projector_derivative(
            golden.angular_momenta, golden.atom_positions, local.g_shifted, g_norm, unit_vectors,
            radial_fourier, radial_derivative, rows, columns, harmonic, atom_phase, derivative);

        // 单分量应变：q 与 R 同时仿射变形（相位 q·R 应变不变），P 只经由函数形式变化。
        const std::vector<double> plus_vectors =
            deform_vectors(local.g_shifted, entry_factor(rows, columns, STEP));
        const std::vector<double> minus_vectors =
            deform_vectors(local.g_shifted, entry_factor(rows, columns, -STEP));
        const std::vector<double> plus_positions =
            deform_positions(golden.atom_positions, entry_factor(rows, columns, STEP));
        const std::vector<double> minus_positions =
            deform_positions(golden.atom_positions, entry_factor(rows, columns, -STEP));
        FactorizationScratch plus_scratch =
            make_factorization_scratch(ng, golden.nmesh, golden.nproj, golden.rank);
        FactorizationScratch minus_scratch =
            make_factorization_scratch(ng, golden.nmesh, golden.nproj, golden.rank);
        call_factorization(golden, plus_vectors, plus_positions, plus_scratch);
        call_factorization(golden, minus_vectors, minus_positions, minus_scratch);

        double maximum_error = 0.0;
        for (std::size_t index = 0; index < ng * golden.rank; ++index) {
            const Complex finite_difference =
                (plus_scratch.projectors[index] - minus_scratch.projectors[index]) / (2.0 * STEP);
            maximum_error =
                std::max(maximum_error, std::abs(derivative[index] - finite_difference));
        }
        EXPECT_LT(maximum_error, PROJECTOR_FD_TOL * reference_scale)
            << "∂P/∂ε 分量 " << component << " 与独立 FD 不符（相位应变不变假设被破坏？）";
    }
}

TEST(KbProjectorDerivativeTest, ZeroShiftedVectorHasZeroDerivative) {
    // G+k = 0 行：q(ε) 恒为 0 ⇒ 该行所有列的 ∂P 精确为 0（l = 0 的径向项也乘 q_iq_j = 0）。
    const std::array<double, 6> g_shifted{0.0, 0.0, 0.0, 0.7, 0.2, -0.1};
    const std::array<double, 6> unit_vectors{0.0,          0.0,          0.0,
                                             0.7 / 0.7348, 0.2 / 0.7348, -0.1 / 0.7348};
    const std::array<double, 2> g_norm{0.0, 0.7348};
    const std::array<double, 1> radius{1.1};
    const std::array<double, 1> weights{0.9};
    const std::array<double, 2> beta_radial{0.8, 0.3};
    const std::array<int, 2> angular_momenta{0, 1};
    const std::array<double, 3> position{0.0, 0.0, 0.0};
    std::array<double, 2 * 2> radial_fourier{};
    std::array<double, 2 * 2> radial_derivative{};
    std::array<double, 1> integrand{};
    adm::calc_kb_radial_derivative(beta_radial, angular_momenta, radius, weights, g_norm, integrand,
                                   std::span<double>(radial_fourier.data(), 4),
                                   std::span<double>(radial_derivative.data(), 4));
    std::array<double, 2> harmonic{};
    std::array<Complex, 2> atom_phase{};
    constexpr std::size_t RANK = 4; // 1 原子 × (1 + 3)
    std::array<Complex, 2 * RANK> derivative{};
    bool sensitive = false;
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = adm::STRAIN_COMPONENTS[component][0];
        const std::size_t columns = adm::STRAIN_COMPONENTS[component][1];
        adm::calc_kb_projector_derivative(angular_momenta, position, g_shifted, g_norm,
                                          unit_vectors,
                                          std::span<const double>(radial_fourier.data(), 4),
                                          std::span<const double>(radial_derivative.data(), 4),
                                          rows, columns, harmonic, atom_phase, derivative);
        // 第 0 行 = G+k = 0：所有列、所有应变分量的 ∂P 都必须精确为 0。
        for (std::size_t column = 0; column < RANK; ++column) {
            EXPECT_DOUBLE_EQ(derivative[column].real(), 0.0)
                << "G+k=0 行 ∂P 必须为 0，component=" << component << " column=" << column;
            EXPECT_DOUBLE_EQ(derivative[column].imag(), 0.0);
        }
        // 第 1 行（|G+k| > 0）确有非零值：证明上面的零不是「整体没算」。
        for (std::size_t column = 0; column < RANK; ++column) {
            sensitive = sensitive || derivative[RANK + column] != Complex(0.0, 0.0);
        }
    }
    EXPECT_TRUE(sensitive) << "非零 |G+k| 行的 ∂P 全为 0：上面 G+k=0 的零断言失去意义";
}

// =====================================================================================
// 硬门 3：q_ab = P†P 的闭式锚点 / golden 对照 / 厄米
// =====================================================================================
TEST(KbProjectorOverlapTest, SingleProjectorMatchesClosedForm) {
    // 单点径向网格 + 单原子原点：P_0(q) = √(4π)·(rβ)·r·rab·j₀(qr) ⇒ q_00 = Σ_G |P_0|²。
    const std::array<double, 9> g_shifted{0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0};
    const std::array<double, 3> g_norm{0.0, 1.0, 2.0};
    const std::array<double, 3> position{0.0, 0.0, 0.0};
    NonlocalGolden synthetic;
    synthetic.angular_momenta = {0};
    synthetic.beta_radial = {0.6};
    synthetic.projector_coupling = {1.0};
    synthetic.grid_radius = {1.3};
    synthetic.grid_weights = {0.7};
    synthetic.atom_positions = {0.0, 0.0, 0.0};
    FactorizationScratch scratch = make_factorization_scratch(3, 1, 1, 1);
    call_factorization(synthetic, std::span<const double>(g_shifted.data(), 9), position, scratch);
    std::array<Complex, 1> overlap{};
    adm::calc_kb_projector_overlap(scratch.projectors, 1, overlap);
    const double measure = 1.3 * 0.7;
    double expected = 0.0;
    for (const double norm : g_norm) {
        const double value = std::sqrt(4.0 * std::numbers::pi) * 0.6 * measure * j_zero(norm * 1.3);
        expected += value * value;
    }
    EXPECT_NEAR(overlap[0].real(), expected, OVERLAP_ANCHOR_TOL * std::max(1.0, expected))
        << "q_00 = Σ_G |P_0|² 闭式";
    EXPECT_DOUBLE_EQ(overlap[0].imag(), 0.0);
    EXPECT_GT(overlap[0].real(), 0.0);
}

TEST(KbProjectorOverlapTest, MatchesGoldenAndIsHermitian) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"si_triclinic_general", "si_cubic_symmetric"}) {
        NonlocalGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        const BlockSlice slice = block_slice(golden.nbare, cd.rank(), cd.size());
        std::vector<double> local_reference(3 * slice.size(), 0.0);
        for (std::size_t row = 0; row < slice.size(); ++row) {
            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                local_reference[row * 3 + coordinate] =
                    golden.reference_g_cart[(slice.start + row) * 3 + coordinate];
            }
        }
        FactorizationScratch scratch =
            make_factorization_scratch(slice.size(), golden.nmesh, golden.nproj, golden.rank);
        call_factorization(golden, local_reference, golden.atom_positions, scratch);
        std::vector<Complex> local_overlap(golden.rank * golden.rank, Complex(0.0, 0.0));
        adm::calc_kb_projector_overlap(scratch.projectors, golden.rank, local_overlap);
        std::vector<Complex> global_overlap(golden.rank * golden.rank, Complex(0.0, 0.0));
        adm::allreduce(cd, local_overlap.data(), global_overlap.data(), local_overlap.size());
        for (std::size_t index = 0; index < global_overlap.size(); ++index) {
            const Complex expected = golden.projector_overlap[index];
            EXPECT_NEAR(global_overlap[index].real(), expected.real(),
                        OVERLAP_ANCHOR_TOL * std::max(1.0, std::abs(expected)))
                << name << " q_ab 实部 index=" << index;
            EXPECT_NEAR(global_overlap[index].imag(), expected.imag(),
                        OVERLAP_ANCHOR_TOL * std::max(1.0, std::abs(expected)))
                << name << " q_ab 虚部 index=" << index;
        }
        for (std::size_t rows = 0; rows < golden.rank; ++rows) {
            for (std::size_t columns = 0; columns < golden.rank; ++columns) {
                const Complex value = global_overlap[rows * golden.rank + columns];
                const Complex transposed = global_overlap[columns * golden.rank + rows];
                const double scale = std::max(1.0, std::abs(value));
                EXPECT_NEAR(value.real(), transposed.real(), ANCHOR_TOL * scale)
                    << name << " q_ab 非厄米（实部）rows=" << rows << " columns=" << columns;
                EXPECT_NEAR(value.imag(), -transposed.imag(), ANCHOR_TOL * scale)
                    << name << " q_ab 非厄米（虚部）rows=" << rows << " columns=" << columns;
            }
        }
    }
}

TEST(KbProjectorOverlapTest, EmptyRankDegenerates) {
    adm::calc_kb_projector_overlap(std::span<const Complex>{}, 0, std::span<Complex>{});
    std::array<Complex, 1> unused{Complex(3.0, 4.0)};
    EXPECT_DOUBLE_EQ(unused[0].real(), 3.0) << "rank = 0 合法退化，不写输出";
}

// =====================================================================================
// 硬门 4：golden 解析值与 Python 独立前向 FD
// =====================================================================================
class KbGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(KbGoldenTest, MatchesAnalyticAndFiniteDifference) {
    const adm::CommunicationDomain cd;
    NonlocalGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWaves local = slice_waves(golden, slice);
    NonlocalScratch scratch = make_scratch(golden, local.ng, 0.0);
    const std::array<double, 6> stress = call_nonlocal(cd, golden, local, scratch);

    for (const double value : stress) {
        EXPECT_TRUE(std::isfinite(value)) << "G+k=0 未遮蔽 / 除零会得到非有限值";
    }
    expect_close(stress, golden.analytic, GOLDEN_ANALYTIC_TOL, name + "/analytic");
    expect_close(stress, golden.central, GOLDEN_CENTRAL_TOL, name + "/fd");
    const double trace = stress[0] + stress[1] + stress[2];
    EXPECT_NEAR(trace, golden.trace_central, GOLDEN_CENTRAL_TOL) << name << "：Tr σ^nl vs 体变 FD";
}

INSTANTIATE_TEST_SUITE_P(Golden, KbGoldenTest,
                         ::testing::Values("si_cubic_symmetric", "si_triclinic_general",
                                           "si_small_cell_strong_flux", "h_multi_projector"));

TEST(KbCubicSymmetryTest, DiagonalEqualAndOffDiagonalZero) {
    const adm::CommunicationDomain cd;
    NonlocalGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_cubic_symmetric"), golden));
    ASSERT_TRUE(golden.impose_cubic);
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWaves local = slice_waves(golden, slice);
    NonlocalScratch scratch = make_scratch(golden, local.ng, 0.0);
    const std::array<double, 6> stress = call_nonlocal(cd, golden, local, scratch);
    const double scale = std::max(1.0, std::abs(stress[0]));
    EXPECT_NEAR(stress[0], stress[1], ANCHOR_TOL * scale) << "σ_xx = σ_yy";
    EXPECT_NEAR(stress[0], stress[2], ANCHOR_TOL * scale) << "σ_xx = σ_zz";
    EXPECT_NEAR(stress[3], 0.0, ANCHOR_TOL * scale) << "立方对称 σ_yz = 0";
    EXPECT_NEAR(stress[4], 0.0, ANCHOR_TOL * scale) << "立方对称 σ_xz = 0";
    EXPECT_NEAR(stress[5], 0.0, ANCHOR_TOL * scale) << "立方对称 σ_xy = 0";
}

// =====================================================================================
// 硬门 5：通量符号 / 错系数 / report ⑤ 的 q 项永久钉死
// =====================================================================================
namespace {

double maximum_gap(std::span<const double> actual, const std::array<double, 6>& reference) {
    double gap = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        gap = std::max(gap, std::abs(actual[component] - reference[component]));
    }
    return gap;
}

} // namespace

TEST(KbSignPinningTest, FlippedAndDoubledFluxDisagreeWithFiniteDifference) {
    // golden 的 analytic 用推导符号与系数 2/Ω²；analytic_flipped 把通量取反、
    // analytic_doubled 把系数写成 4/Ω²（重复 2 的经典错误）。两者都必须被 FD 否决。
    for (const char* name :
         {"si_cubic_symmetric", "si_triclinic_general", "si_small_cell_strong_flux"}) {
        NonlocalGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        const double correct = maximum_gap(golden.analytic, golden.central);
        const double flipped = maximum_gap(golden.analytic_flipped, golden.central);
        const double doubled = maximum_gap(golden.analytic_doubled, golden.central);
        EXPECT_LT(correct, GOLDEN_CENTRAL_TOL) << name << "：推导符号/系数与 FD 不符";
        EXPECT_GT(flipped, SIGN_PINNING_MIN_GAP) << name << "：翻转通量符号后仍贴近 FD";
        EXPECT_GT(doubled, SIGN_PINNING_MIN_GAP) << name << "：错系数（4/Ω²）后仍贴近 FD";
        EXPECT_GT(flipped, 1.0e4 * correct) << name << "：符号钉死余量不足";
        EXPECT_GT(doubled, 1.0e4 * correct) << name << "：系数钉死余量不足";
    }
}

TEST(KbTrapPinningTest, ReportOverlapTermIsRejectedByFiniteDifference) {
    // report ⑤ 的 (D − ε_nk·q_ab) 项：把 −2/Ω²·Σ_n f_nk·ε_nk·Σ_ab q_ab·Re[conj(dbecp_a)becp_b]
    // 加进解析值（golden 的 analytic_overlap / overlap_shift）。NCPP 的固定系数能量导数没有它，
    // 故含该项值的 FD 差距必须显著大于判据；正确值（不含 q）必须贴近 FD。
    for (const char* name :
         {"si_cubic_symmetric", "si_triclinic_general", "si_small_cell_strong_flux"}) {
        NonlocalGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        const double with_overlap = maximum_gap(golden.analytic_overlap, golden.central);
        const double without_overlap = maximum_gap(golden.analytic, golden.central);
        EXPECT_GT(with_overlap, TRAP_PINNING_MIN_GAP)
            << name << "：加上 report 的 q 项后仍贴近 FD，陷阱未被钉死";
        EXPECT_LT(without_overlap, GOLDEN_CENTRAL_TOL) << name << "：不含 q 的推导值与 FD 不符";
        double shift = 0.0;
        for (const double value : golden.overlap_shift) {
            shift = std::max(shift, std::abs(value));
        }
        EXPECT_GT(shift, TRAP_PINNING_MIN_GAP) << name << "：q 项量级过小，钉死没有说服力";
        // 陷阱就是那一项：analytic_overlap − analytic = −overlap_shift。
        double relation = 0.0;
        for (std::size_t component = 0; component < 6; ++component) {
            relation = std::max(relation, std::abs(golden.analytic_overlap[component] -
                                                   golden.analytic[component] +
                                                   golden.overlap_shift[component]));
        }
        EXPECT_LT(relation, GOLDEN_ANALYTIC_TOL * (1.0 + shift))
            << name << "：陷阱项与 overlap_shift 不自洽（符号/归一化错）";
    }
}

// =====================================================================================
// 硬门 6：测试侧完全独立的能量重建 + FD（不依赖 golden，也不调被测导数核）
// =====================================================================================
namespace {

struct SyntheticSystem {
    std::vector<int> angular_momenta;
    std::vector<double> projector_coupling; // (nproj,nproj) D
    std::vector<double> beta_radial;        // (nproj*nmesh) r·β
    std::vector<double> radius;
    std::vector<double> weights;
    std::vector<double> positions; // (3*natom)
    double volume = 1.0;
};

std::size_t synthetic_rank(const SyntheticSystem& system) {
    const std::size_t natom = system.positions.size() / 3;
    int maximum = -1;
    for (const int value : system.angular_momenta) {
        maximum = std::max(maximum, value);
    }
    std::size_t rank = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        std::size_t count = 0;
        for (const int value : system.angular_momenta) {
            count += value == angular_momentum ? 1U : 0U;
        }
        // 同 l 多投影子时每个投影子各占一列：(2l+1) 必须乘上 channel_projectors（漏乘 ⇒ 越界）。
        rank += count * static_cast<std::size_t>(2 * angular_momentum + 1) * natom;
    }
    return rank;
}

//: 测试侧独立重建 C（只同原子 + 同 (l,m) 的 D_ij；跨 l 的 D 项被丢弃——与 kb.h 同一规则）。
std::vector<double> synthetic_coupling(const SyntheticSystem& system) {
    const std::size_t natom = system.positions.size() / 3;
    const std::size_t nproj = system.angular_momenta.size();
    const std::size_t rank = synthetic_rank(system);
    std::vector<double> coupling(rank * rank, 0.0);
    int maximum = -1;
    for (const int value : system.angular_momenta) {
        maximum = std::max(maximum, value);
    }
    std::size_t column = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        std::size_t channel = 0;
        for (const int value : system.angular_momenta) {
            channel += value == angular_momentum ? 1U : 0U;
        }
        if (channel == 0) {
            continue;
        }
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            for (std::size_t atom = 0; atom < natom; ++atom) {
                std::size_t first = 0;
                for (std::size_t left = 0; left < nproj; ++left) {
                    if (system.angular_momenta[left] != angular_momentum) {
                        continue;
                    }
                    std::size_t second = 0;
                    for (std::size_t right = 0; right < nproj; ++right) {
                        if (system.angular_momenta[right] != angular_momentum) {
                            continue;
                        }
                        coupling[(column + first) * rank + column + second] =
                            system.projector_coupling[left * nproj + right];
                        ++second;
                    }
                    ++first;
                }
                column += channel;
            }
        }
    }
    return coupling;
}

//: 测试侧独立重建 P（闭式 j₀/j₁ + 实球谐 + 相位），列序与 kb.h 一致。
std::vector<Complex> synthetic_projectors(const SyntheticSystem& system,
                                          const std::vector<double>& vectors,
                                          const std::vector<double>& positions) {
    const std::size_t ng = vectors.size() / 3;
    const std::size_t natom = positions.size() / 3;
    const std::size_t nproj = system.angular_momenta.size();
    const std::size_t nmesh = system.radius.size();
    const std::size_t rank = synthetic_rank(system);
    std::vector<Complex> projectors(ng * rank, Complex(0.0, 0.0));
    std::vector<double> radial(nproj * ng, 0.0);
    for (std::size_t projector = 0; projector < nproj; ++projector) {
        const int angular_momentum = system.angular_momenta[projector];
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const double norm = norm3(vectors.data() + ig * 3);
            double total = 0.0;
            for (std::size_t index = 0; index < nmesh; ++index) {
                const double argument = norm * system.radius[index];
                const double basis = angular_momentum == 0 ? j_zero(argument) : j_one(argument);
                total += system.beta_radial[projector * nmesh + index] * system.radius[index] *
                         system.weights[index] * basis;
            }
            radial[projector * ng + ig] = total;
        }
    }
    int maximum = -1;
    for (const int value : system.angular_momenta) {
        maximum = std::max(maximum, value);
    }
    const double p_prefactor = p_harmonic_prefactor();
    std::size_t column = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        std::size_t channel = 0;
        for (const int value : system.angular_momenta) {
            channel += value == angular_momentum ? 1U : 0U;
        }
        if (channel == 0) {
            continue;
        }
        const Complex phase = channel_phase(angular_momentum);
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            const std::size_t component = magnetic == -1 ? 1U : (magnetic == 0 ? 2U : 0U);
            for (std::size_t atom = 0; atom < natom; ++atom) {
                const double* position = positions.data() + atom * 3;
                for (std::size_t projector = 0; projector < nproj; ++projector) {
                    if (system.angular_momenta[projector] != angular_momentum) {
                        continue;
                    }
                    for (std::size_t ig = 0; ig < ng; ++ig) {
                        const double* row = vectors.data() + ig * 3;
                        const double norm = norm3(row);
                        const double denominator = norm > 0.0 ? norm : 1.0;
                        const double harmonic = angular_momentum == 0
                                                    ? 1.0 / std::sqrt(4.0 * std::numbers::pi)
                                                    : p_prefactor * row[component] / denominator;
                        const double value =
                            (angular_momentum > 0 && !(norm > 0.0))
                                ? 0.0
                                : COULOMB_FACTOR * harmonic * radial[projector * ng + ig];
                        const double argument =
                            -(row[0] * position[0] + row[1] * position[1] + row[2] * position[2]);
                        projectors[ig * rank + column] =
                            Complex(value, 0.0) * std::polar(1.0, argument) * phase;
                    }
                    ++column;
                }
            }
        }
    }
    return projectors;
}

std::vector<Complex> synthetic_becp(const std::vector<Complex>& projectors,
                                    const std::vector<Complex>& coefficients, std::size_t nband,
                                    std::size_t rank) {
    const std::size_t ng = projectors.size() / rank;
    std::vector<Complex> becp(nband * rank, Complex(0.0, 0.0));
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const Complex coefficient = coefficients[band * ng + ig];
            for (std::size_t column = 0; column < rank; ++column) {
                becp[band * rank + column] +=
                    std::conj(projectors[ig * rank + column]) * coefficient;
            }
        }
    }
    return becp;
}

//: E(ε) = (1/(Ω₀·det))·Σ_n f_n·becp†C·becp（P 在变形后的 q / R 上重建）。
double synthetic_energy(const SyntheticSystem& system, const std::vector<double>& coupling,
                        const std::vector<Complex>& coefficients, std::size_t nband,
                        const std::vector<double>& occupation, const std::vector<double>& vectors,
                        const std::array<double, 9>& factor) {
    const std::size_t rank = synthetic_rank(system);
    const std::vector<double> strained_vectors = deform_vectors(vectors, factor);
    const std::vector<double> strained_positions = deform_positions(system.positions, factor);
    const std::vector<Complex> projectors =
        synthetic_projectors(system, strained_vectors, strained_positions);
    const std::vector<Complex> becp = synthetic_becp(projectors, coefficients, nband, rank);
    double energy = 0.0;
    for (std::size_t band = 0; band < nband; ++band) {
        double band_energy = 0.0;
        for (std::size_t row = 0; row < rank; ++row) {
            for (std::size_t column = 0; column < rank; ++column) {
                band_energy +=
                    coupling[row * rank + column] *
                    std::real(std::conj(becp[band * rank + row]) * becp[band * rank + column]);
            }
        }
        energy += occupation[band] * band_energy;
    }
    return energy / (system.volume * matrix_determinant(factor));
}

SyntheticSystem make_synthetic_system() {
    SyntheticSystem system;
    // 本仓库 KB 的列序契约是 (l, m, atom, projector)，rank = natom·Σ_l
    // channel_projectors_l·(2l+1)。 本合成算例只用 l = [0, 1]（各一个投影子，rank 4）；同 l
    // 多投影子由 golden 的 h_multi_projector 用例覆盖（真实 H 的 l = [0, 0, 1]，rank 5/原子）。
    system.angular_momenta = {0, 1};
    system.projector_coupling = {1.3, 0.21, 0.21, -0.8};
    system.radius = {0.6, 1.4, 2.7, 4.5};
    system.weights = {0.4, 0.9, 1.8, 3.2};
    const std::size_t nmesh = system.radius.size();
    system.beta_radial.assign(2 * nmesh, 0.0);
    for (std::size_t index = 0; index < nmesh; ++index) {
        const double radius = system.radius[index];
        system.beta_radial[index] = 0.5 * std::exp(-radius * radius) + 0.02;
        system.beta_radial[nmesh + index] = 0.4 * radius * std::exp(-0.5 * radius * radius);
    }
    system.positions = {0.0, 0.0, 0.0, 1.1, 0.7, -0.6};
    system.volume = 5.5;
    return system;
}

} // namespace

TEST(KbDegenerateFiniteDifferenceTest, AssemblyMatchesIndependentEnergyDerivative) {
    // 小算例（含 G+k = 0、s/p 混合、两原子相位、跨投影子 D_ij）：能量在测试侧用闭式 j 与手写
    // 实球谐完全重建，与内核的 6 个分量做中心差分对照。核里任何漏项/错系数（含 report ⑤ 的
    // q 项、通量符号、重复 2）都会在这里被 FD 否决。
    const adm::CommunicationDomain cd;
    SyntheticSystem system = make_synthetic_system();
    const std::size_t nproj = system.angular_momenta.size();
    const std::size_t rank = synthetic_rank(system);
    constexpr std::size_t NBAND = 2;
    constexpr std::size_t NG = 6;
    const std::array<double, 3 * NG> vectors{0.0, 0.0,  0.0, 0.7, 0.2, -0.1, -0.5, 1.0,  0.4,
                                             0.3, -0.6, 1.2, 1.1, 0.5, -0.8, -0.9, -0.3, 0.25};
    const std::vector<double> g_shifted(vectors.begin(), vectors.end());
    const std::vector<double> coupling = synthetic_coupling(system);
    const std::array<Complex, 2 * NG> wave_values{
        Complex(0.6, -0.3),   Complex(0.1, 0.4),   Complex(-0.2, 0.15),  Complex(0.05, -0.11),
        Complex(-0.31, 0.22), Complex(0.17, 0.09), Complex(0.02, 0.21),  Complex(-0.4, 0.0),
        Complex(0.3, -0.12),  Complex(0.11, 0.06), Complex(-0.25, 0.18), Complex(0.07, -0.14)};
    const std::vector<Complex> waves(wave_values.begin(), wave_values.end());
    const std::array<double, NBAND> occupation{0.9, 0.35};
    const std::vector<double> occupations(occupation.begin(), occupation.end());

    // ① 测试侧 P/C 与库的重建逐位一致（保证下面 FD 的 P 就是内核的 P）。
    const std::vector<Complex> reference_projectors =
        synthetic_projectors(system, g_shifted, system.positions);
    NonlocalGolden layout;
    layout.occupation = occupations;
    layout.beta_radial = system.beta_radial;
    layout.angular_momenta = system.angular_momenta;
    layout.projector_coupling = system.projector_coupling;
    layout.channel_coupling = coupling;
    layout.atom_positions = system.positions;
    layout.grid_radius = system.radius;
    layout.grid_weights = system.weights;
    layout.volume = system.volume;
    layout.nmesh = system.radius.size();
    layout.nproj = nproj;
    layout.rank = rank;
    layout.nband = NBAND;
    FactorizationScratch check_scratch = make_factorization_scratch(NG, layout.nmesh, nproj, rank);
    call_factorization(layout, g_shifted, system.positions, check_scratch);
    for (std::size_t index = 0; index < NG * rank; ++index) {
        const Complex expected = reference_projectors[index];
        EXPECT_NEAR(check_scratch.projectors[index].real(), expected.real(),
                    ANCHOR_TOL * std::max(1.0, std::abs(expected)))
            << "测试侧 P 与 calc_kb_factorization 不一致 index=" << index;
        EXPECT_NEAR(check_scratch.projectors[index].imag(), expected.imag(),
                    ANCHOR_TOL * std::max(1.0, std::abs(expected)))
            << "测试侧 P 与 calc_kb_factorization 不一致 index=" << index;
    }
    for (std::size_t index = 0; index < rank * rank; ++index) {
        EXPECT_NEAR(check_scratch.channel_coupling[index], coupling[index],
                    ANCHOR_TOL * std::max(1.0, std::abs(coupling[index])))
            << "测试侧 C 与 calc_kb_factorization 不一致 index=" << index;
    }

    // ② 本 rank 的 G 切片（becp 是全局契约，不切）。
    const BlockSlice slice = block_slice(NG, cd.rank(), cd.size());
    std::vector<double> local_vectors(slice.size() * 3, 0.0);
    std::vector<Complex> local_waves(NBAND * slice.size(), Complex(0.0, 0.0));
    for (std::size_t row = 0; row < slice.size(); ++row) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            local_vectors[row * 3 + coordinate] = g_shifted[(slice.start + row) * 3 + coordinate];
        }
        for (std::size_t band = 0; band < NBAND; ++band) {
            local_waves[band * slice.size() + row] = waves[band * NG + slice.start + row];
        }
    }
    const std::vector<Complex> kb_overlap =
        synthetic_becp(reference_projectors, waves, NBAND, rank);
    layout.kb_overlap = kb_overlap;
    NonlocalScratch scratch = make_scratch(layout, slice.size(), 0.0);
    LocalWaves local;
    local.ng = slice.size();
    local.g_shifted = local_vectors;
    local.wfc_bands = local_waves;
    const std::array<double, 6> stress = call_nonlocal(cd, layout, local, scratch);

    // ③ 能量中心差分（对称应变 / 半入口径：ε_ij = ε_ji = strain/2，除以 2·strain）。
    constexpr double CENTRAL_STEP = 1e-4;
    const std::array<double, 9> identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::array<double, 6> finite_difference{};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = adm::STRAIN_COMPONENTS[component][0];
        const std::size_t columns = adm::STRAIN_COMPONENTS[component][1];
        const double entry = rows == columns ? CENTRAL_STEP : 0.5 * CENTRAL_STEP;
        const double plus = synthetic_energy(system, coupling, waves, NBAND, occupations, g_shifted,
                                             symmetric_factor(rows, columns, entry));
        const double minus = synthetic_energy(system, coupling, waves, NBAND, occupations,
                                              g_shifted, symmetric_factor(rows, columns, -entry));
        finite_difference[component] = (plus - minus) / (2.0 * CENTRAL_STEP * system.volume);
        EXPECT_NEAR(stress[component], finite_difference[component],
                    GOLDEN_CENTRAL_TOL * std::max(1.0, std::abs(finite_difference[component])))
            << "退化 FD 分量 " << component;
    }

    // ④ 同一算例的错值：翻转通量 / 加 report 的 q 项（dbecp 用单分量中心差分，不动解析核）。
    const double energy =
        synthetic_energy(system, coupling, waves, NBAND, occupations, g_shifted, identity);
    const double inverse_square_volume = 1.0 / (system.volume * system.volume);
    // q_ab = Σ_G conj(P_a)·P_b（同一 G 集；陷阱只作归一化对照）。
    std::vector<Complex> projector_overlap(rank * rank, Complex(0.0, 0.0));
    for (std::size_t row = 0; row < rank; ++row) {
        for (std::size_t column = 0; column < rank; ++column) {
            double real_part = 0.0;
            double imaginary_part = 0.0;
            for (std::size_t ig = 0; ig < NG; ++ig) {
                const Complex left = std::conj(reference_projectors[ig * rank + row]);
                const Complex right = reference_projectors[ig * rank + column];
                real_part += left.real() * right.real() - left.imag() * right.imag();
                imaginary_part += left.real() * right.imag() + left.imag() * right.real();
            }
            projector_overlap[row * rank + column] = Complex(real_part, imaginary_part);
        }
    }
    std::array<double, 6> flipped{};
    std::array<double, 6> with_overlap{};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = adm::STRAIN_COMPONENTS[component][0];
        const std::size_t columns = adm::STRAIN_COMPONENTS[component][1];
        constexpr double STEP = 1e-4;
        const std::vector<Complex> plus_becp = synthetic_becp(
            synthetic_projectors(
                system, deform_vectors(g_shifted, entry_factor(rows, columns, STEP)),
                deform_positions(system.positions, entry_factor(rows, columns, STEP))),
            waves, NBAND, rank);
        const std::vector<Complex> minus_becp = synthetic_becp(
            synthetic_projectors(
                system, deform_vectors(g_shifted, entry_factor(rows, columns, -STEP)),
                deform_positions(system.positions, entry_factor(rows, columns, -STEP))),
            waves, NBAND, rank);
        std::vector<Complex> derivative(NBAND * rank, Complex(0.0, 0.0));
        for (std::size_t index = 0; index < derivative.size(); ++index) {
            derivative[index] = (plus_becp[index] - minus_becp[index]) / (2.0 * STEP);
        }
        // 带权 ε_nk = ½·Σ_G|c|²|q|² / Σ_G|c|²（与 report ⑤ 的 q 项同一归一化）。
        std::array<double, NBAND> eigenvalue{0.0, 0.0};
        for (std::size_t band = 0; band < NBAND; ++band) {
            double weighted_square = 0.0;
            double normalization = 0.0;
            for (std::size_t ig = 0; ig < NG; ++ig) {
                const double weight = std::norm(waves[band * NG + ig]);
                weighted_square += weight * (g_shifted[ig * 3 + 0] * g_shifted[ig * 3 + 0] +
                                             g_shifted[ig * 3 + 1] * g_shifted[ig * 3 + 1] +
                                             g_shifted[ig * 3 + 2] * g_shifted[ig * 3 + 2]);
                normalization += weight;
            }
            eigenvalue[band] = 0.5 * weighted_square / normalization;
        }
        double flux = 0.0;
        double trap = 0.0;
        for (std::size_t band = 0; band < NBAND; ++band) {
            for (std::size_t row = 0; row < rank; ++row) {
                for (std::size_t column = 0; column < rank; ++column) {
                    const Complex dbecp = derivative[band * rank + row];
                    const Complex becp = kb_overlap[band * rank + column];
                    const double product = std::real(std::conj(dbecp) * becp);
                    flux += occupation[band] * coupling[row * rank + column] * product;
                    trap += occupation[band] * eigenvalue[band] *
                            projector_overlap[row * rank + column].real() * product;
                }
            }
        }
        const double diagonal = rows == columns ? -energy / system.volume : 0.0;
        const double flux_term = 2.0 * inverse_square_volume * flux;
        flipped[component] = diagonal - flux_term;
        with_overlap[component] = stress[component] - 2.0 * inverse_square_volume * trap;
        EXPECT_NEAR(stress[component], diagonal + flux_term,
                    DERIVATIVE_FD_TOL * std::max(1.0, std::abs(stress[component])))
            << "σ = 对角 + 2/Ω²·通量 的恒等式分量 " << component;
    }
    EXPECT_GT(maximum_gap(flipped, finite_difference), SIGN_PINNING_MIN_GAP)
        << "翻转通量后仍贴近独立 FD：符号未被本算例钉死";
    EXPECT_GT(maximum_gap(with_overlap, finite_difference), TRAP_PINNING_MIN_GAP)
        << "加上 report 的 q 项后仍贴近独立 FD：q 项系数未被钉死为 0";
}

// =====================================================================================
// 硬门 7：归约抗变异（同口径：本地部分和也必须加同一个对角项）
// =====================================================================================
TEST(KbReductionTest, GlobalReductionIsObservable) {
    const adm::CommunicationDomain cd;
    NonlocalGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWaves local = slice_waves(golden, slice);
    NonlocalScratch scratch = make_scratch(golden, local.ng, 0.0);
    const std::array<double, 6> global = call_nonlocal(cd, golden, local, scratch);
    if (cd.size() == 1 || local.ng == 0 || local.ng == golden.ng) {
        return; // P = 1 / 本 rank 无 G / 本地即全局：没有区分度。
    }

    // 本地部分和（只用本 rank 的 G 行，**不做** dbecp 的 allreduce），但对角项用与内核完全相同
    // 的全局 becp 口径加一次——否则「缺 allreduce」会被「对角项也没加」掩盖。
    // 另：把本地通量独立 allreduce 成正确全局值，直接钉住两种归约陷阱——
    // 缺 allreduce（global = 本地 + 对角）与 P 倍放大（先归约 dbecp 再收缩，global = P×通量 +
    // 对角）。
    std::vector<double> g_norm(local.ng, 0.0);
    std::vector<double> unit_vectors(3 * local.ng, 0.0);
    for (std::size_t ig = 0; ig < local.ng; ++ig) {
        const double norm = norm3(local.g_shifted.data() + ig * 3);
        g_norm[ig] = norm;
        const double denominator = norm > 0.0 ? norm : 1.0;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            unit_vectors[ig * 3 + coordinate] = local.g_shifted[ig * 3 + coordinate] / denominator;
        }
    }
    std::vector<double> integrand(golden.nmesh, 0.0);
    std::vector<double> radial_fourier(golden.nproj * local.ng, 0.0);
    std::vector<double> radial_derivative(golden.nproj * local.ng, 0.0);
    adm::calc_kb_radial_derivative(golden.beta_radial, golden.angular_momenta, golden.grid_radius,
                                   golden.grid_weights, g_norm, integrand, radial_fourier,
                                   radial_derivative);
    std::vector<double> harmonic(local.ng, 0.0);
    std::vector<Complex> atom_phase(local.ng, Complex(0.0, 0.0));
    std::vector<Complex> derivative(local.ng * golden.rank, Complex(0.0, 0.0));

    double weighted_energy = 0.0;
    for (std::size_t band = 0; band < golden.nband; ++band) {
        const double occupation = golden.occupation[band];
        if (occupation == 0.0) {
            continue;
        }
        double band_energy = 0.0;
        for (std::size_t row = 0; row < golden.rank; ++row) {
            for (std::size_t column = 0; column < golden.rank; ++column) {
                band_energy += golden.channel_coupling[row * golden.rank + column] *
                               std::real(std::conj(golden.kb_overlap[band * golden.rank + row]) *
                                         golden.kb_overlap[band * golden.rank + column]);
            }
        }
        weighted_energy += occupation * band_energy;
    }

    // 纯本地通量部分和（尚未加对角），逐分量留存，随后独立 allreduce 成正确全局通量。
    std::array<double, 6> local_flux{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> local_only{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t rows = adm::STRAIN_COMPONENTS[component][0];
        const std::size_t columns = adm::STRAIN_COMPONENTS[component][1];
        adm::calc_kb_projector_derivative(
            golden.angular_momenta, golden.atom_positions, local.g_shifted, g_norm, unit_vectors,
            radial_fourier, radial_derivative, rows, columns, harmonic, atom_phase, derivative);
        std::vector<Complex> local_derivative(golden.nband * golden.rank, Complex(0.0, 0.0));
        for (std::size_t ig = 0; ig < local.ng; ++ig) {
            for (std::size_t column = 0; column < golden.rank; ++column) {
                const Complex conjugate = std::conj(derivative[ig * golden.rank + column]);
                for (std::size_t band = 0; band < golden.nband; ++band) {
                    local_derivative[band * golden.rank + column] +=
                        conjugate * local.wfc_bands[band * local.ng + ig];
                }
            }
        }
        double flux = 0.0;
        for (std::size_t band = 0; band < golden.nband; ++band) {
            const double occupation = golden.occupation[band];
            if (occupation == 0.0) {
                continue;
            }
            double band_flux = 0.0;
            for (std::size_t row = 0; row < golden.rank; ++row) {
                for (std::size_t column = 0; column < golden.rank; ++column) {
                    band_flux += golden.channel_coupling[row * golden.rank + column] *
                                 std::real(std::conj(local_derivative[band * golden.rank + row]) *
                                           golden.kb_overlap[band * golden.rank + column]);
                }
            }
            flux += occupation * band_flux;
        }
        local_flux[component] = 2.0 * flux / (golden.volume * golden.volume);
        local_only[component] = local_flux[component];
    }
    for (std::size_t component = 0; component < 3; ++component) {
        local_only[component] += -weighted_energy / (golden.volume * golden.volume);
    }

    // 测试侧独立重建「正确全局应力」：把纯本地通量 allreduce 成全局和（而非信内核内部归约），
    // 对角项只加一次。缺 allreduce 时 global = local_flux + 对角 ≠ correct_global（P≥2）；
    // P 倍放大陷阱（先 allreduce dbecp 再收缩）时 global = P×通量 + 对角 ≠ correct_global，
    // 差 (P−1)×通量。两者均被此断言直接抓住。
    std::array<double, 6> global_flux{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    adm::allreduce(cd, local_flux.data(), global_flux.data(), 6);
    std::array<double, 6> correct_global = global_flux;
    for (std::size_t component = 0; component < 3; ++component) {
        correct_global[component] += -weighted_energy / (golden.volume * golden.volume);
    }

    double scale = 0.0;
    double difference = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        scale = std::max(scale, std::abs(global[component]));
        difference = std::max(difference, std::abs(global[component] - local_only[component]));
    }
    EXPECT_GT(difference, REDUCTION_FINGERPRINT * std::max(scale, 1e-12))
        << "本地部分和与全局值几乎相同：该分布下抓不到缺 allreduce";
    // 双归约陷阱指纹：global 必须等于独立 allreduce(local_flux) 重建的正确全局值 + 对角。
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_NEAR(global[component], correct_global[component],
                    GOLDEN_ANALYTIC_TOL * std::max(1.0, std::abs(correct_global[component])))
            << "全局应力 ≠ 独立 allreduce 本地通量 + 对角（缺 allreduce 或 P 倍放大），分量 "
            << component;
    }
}

// =====================================================================================
// 硬门 8：空输入 / 形状守卫 / 非法值
// =====================================================================================
TEST(KbGuardTest, EmptyAndBadInputs) {
    const adm::CommunicationDomain cd;
    std::array<double, 6> stress{};
    const std::array<double, 1> radius{1.0};
    const std::array<double, 1> weights{0.5};
    const std::array<double, 1> beta_radial{0.3};
    const std::array<int, 1> angular_momenta{0};
    const std::array<double, 3> position{0.0, 0.0, 0.0};
    const std::array<double, 1> coupling{1.0};
    const std::array<double, 1> occupation{1.0};
    const std::array<double, 3> g_shifted{0.5, 0.0, 0.0};
    const std::array<Complex, 1> kb_overlap{Complex(0.4, -0.2)};
    const std::array<Complex, 1> wfc_bands{Complex(0.7, 0.1)};
    NonlocalScratch scratch;
    scratch.g_norm.assign(1, 0.0);
    scratch.unit_vectors.assign(3, 0.0);
    scratch.integrand.assign(1, 0.0);
    scratch.radial_fourier.assign(1, 0.0);
    scratch.radial_derivative.assign(1, 0.0);
    scratch.harmonic.assign(1, 0.0);
    scratch.atom_phase.assign(1, Complex(0.0, 0.0));
    scratch.projector_derivative.assign(1, Complex(0.0, 0.0));
    scratch.kb_derivative_local.assign(1, Complex(0.0, 0.0));
    const auto invoke = [&](std::span<const double> occupations, std::span<const Complex> waves,
                            std::span<const Complex> overlap, std::span<const double> coefficients,
                            std::span<const double> radii, std::span<const double> mesh_weights,
                            double volume, std::span<const double> vectors,
                            std::span<double> output) {
        return adm::calc_stress_nonlocal(
            cd, occupations, waves, overlap, beta_radial, angular_momenta, coefficients, position,
            vectors, radii, mesh_weights, volume, scratch.g_norm, scratch.unit_vectors,
            scratch.integrand, scratch.radial_fourier, scratch.radial_derivative, scratch.harmonic,
            scratch.atom_phase, scratch.projector_derivative, scratch.kb_derivative_local, output);
    };

    // 空 G 集（本地无 G）：合法退化，只剩对角项 −δ·G_k/Ω²。
    ASSERT_EQ(invoke(occupation, std::span<const Complex>{}, kb_overlap, coupling, radius, weights,
                     2.0, std::span<const double>{}, std::span<double>(stress.data(), 6)),
              adm::StressStatus::OK);
    const double expected_diagonal = -std::norm(kb_overlap[0]) * coupling[0] / 4.0;
    for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(stress[component], expected_diagonal, ANCHOR_TOL * std::abs(expected_diagonal));
    }
    for (std::size_t component = 3; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(stress[component], 0.0);
    }

    // 空能带：合法退化，全 0。
    ASSERT_EQ(invoke(std::span<const double>{}, std::span<const Complex>{},
                     std::span<const Complex>{}, coupling, radius, weights, 2.0, g_shifted,
                     std::span<double>(stress.data(), 6)),
              adm::StressStatus::OK);
    for (const double value : stress) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }

    // 形状守卫：任何一处不符都是 BAD_SHAPE（且发生在集合通信之前）。
    const std::array<double, 4> bad_vectors{1.0, 0.0, 0.0, 0.0};
    EXPECT_EQ(invoke(occupation, wfc_bands, kb_overlap, coupling, radius, weights, 2.0, bad_vectors,
                     std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(invoke(occupation, std::span<const Complex>{}, kb_overlap, coupling, radius, weights,
                     2.0, g_shifted, std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(invoke(occupation, wfc_bands, kb_overlap, std::span<const double>{}, radius, weights,
                     2.0, g_shifted, std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(invoke(occupation, wfc_bands, kb_overlap, coupling, std::span<const double>{},
                     std::span<const double>{}, 2.0, g_shifted,
                     std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(invoke(occupation, wfc_bands, kb_overlap, coupling, radius, weights, 2.0, g_shifted,
                     std::span<double>(stress.data(), 5)),
              adm::StressStatus::BAD_SHAPE);

    // 非法值：体积非正 / 占据数非有限 / C 非有限。
    EXPECT_EQ(invoke(occupation, wfc_bands, kb_overlap, coupling, radius, weights, -1.0, g_shifted,
                     std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_VALUE);
    const std::array<double, 1> bad_occupation{std::numeric_limits<double>::quiet_NaN()};
    EXPECT_EQ(invoke(bad_occupation, wfc_bands, kb_overlap, coupling, radius, weights, 2.0,
                     g_shifted, std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_VALUE);
    const std::array<double, 1> bad_coupling{std::numeric_limits<double>::infinity()};
    EXPECT_EQ(invoke(occupation, wfc_bands, kb_overlap, bad_coupling, radius, weights, 2.0,
                     g_shifted, std::span<double>(stress.data(), 6)),
              adm::StressStatus::BAD_VALUE);
}

// =====================================================================================
// 硬门 9：零热路径分配 / scratch 复用 / 流式（不物化 dbecp 与 ng×ng）
// =====================================================================================
TEST(KbMemoryTest, ZeroAllocationAndScratchReuse) {
    const adm::CommunicationDomain cd;
    NonlocalGolden golden;
    ASSERT_TRUE(load_golden(golden_path("si_triclinic_general"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWaves local = slice_waves(golden, slice);
    NonlocalScratch scratch = make_scratch(golden, local.ng, 0.0);
    std::array<double, 7> output{};

    std::size_t allocations = 0;
    std::size_t allocation_status = 0;
    {
        AllocationProbe probe;
        allocation_status = static_cast<std::size_t>(adm::calc_stress_nonlocal(
            cd, golden.occupation, local.wfc_bands, golden.kb_overlap, golden.beta_radial,
            golden.angular_momenta, golden.channel_coupling, golden.atom_positions, local.g_shifted,
            golden.grid_radius, golden.grid_weights, golden.volume, scratch.g_norm,
            scratch.unit_vectors, scratch.integrand, scratch.radial_fourier,
            scratch.radial_derivative, scratch.harmonic, scratch.atom_phase,
            scratch.projector_derivative, scratch.kb_derivative_local,
            std::span<double>(output.data(), 6)));
        allocations = probe.count();
    }
    EXPECT_EQ(allocation_status, static_cast<std::size_t>(adm::StressStatus::OK));
    EXPECT_EQ(allocations, 0U)
        << "内核不得分配内存（scratch/输出由调用方复用，禁 ng×ng、禁物化 dbecp 全张量）";

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核不读旧内容）。
    NonlocalScratch fresh = make_scratch(golden, local.ng, 0.0);
    NonlocalScratch dirty = make_scratch(golden, local.ng, DIRTY_SCRATCH_VALUE);
    const std::array<double, 6> reference = call_nonlocal(cd, golden, local, fresh);
    const std::array<double, 6> reused = call_nonlocal(cd, golden, local, dirty);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(reference[component], reused[component])
            << "scratch 旧内容被读入 component=" << component;
    }

    // 越界写探针：每块 scratch 的有效长度之后放哨兵，内核结束后哨兵必须原样。
    NonlocalScratch guarded = make_scratch(golden, local.ng, 0.0);
    constexpr double SENTINEL = -12345.5;
    const auto append_guards = [&](std::vector<double>& values) {
        values.resize(values.size() + 4, SENTINEL);
    };
    const auto append_complex_guards = [&](std::vector<Complex>& values) {
        values.resize(values.size() + 4, Complex(SENTINEL, SENTINEL));
    };
    const std::size_t used_g_norm = guarded.g_norm.size();
    const std::size_t used_unit = guarded.unit_vectors.size();
    const std::size_t used_integrand = guarded.integrand.size();
    const std::size_t used_radial = guarded.radial_fourier.size();
    const std::size_t used_derivative = guarded.radial_derivative.size();
    const std::size_t used_harmonic = guarded.harmonic.size();
    const std::size_t used_phase = guarded.atom_phase.size();
    const std::size_t used_projector = guarded.projector_derivative.size();
    const std::size_t used_local = guarded.kb_derivative_local.size();
    append_guards(guarded.g_norm);
    append_guards(guarded.unit_vectors);
    append_guards(guarded.integrand);
    append_guards(guarded.radial_fourier);
    append_guards(guarded.radial_derivative);
    append_guards(guarded.harmonic);
    append_complex_guards(guarded.atom_phase);
    append_complex_guards(guarded.projector_derivative);
    append_complex_guards(guarded.kb_derivative_local);
    std::array<double, 7> guarded_output{};
    guarded_output[6] = 42.5;
    ASSERT_EQ(
        invoke_nonlocal(cd, golden, local, guarded, std::span<double>(guarded_output.data(), 6)),
        adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(guarded_output[6], 42.5);
    const auto check_double_tail = [&](const std::vector<double>& values, std::size_t used,
                                       const char* label) {
        for (std::size_t index = used; index < values.size(); ++index) {
            EXPECT_DOUBLE_EQ(values[index], SENTINEL) << label << " 越界写 index=" << index;
        }
    };
    const auto check_complex_tail = [&](const std::vector<Complex>& values, std::size_t used,
                                        const char* label) {
        for (std::size_t index = used; index < values.size(); ++index) {
            EXPECT_DOUBLE_EQ(values[index].real(), SENTINEL) << label << " 越界写 index=" << index;
            EXPECT_DOUBLE_EQ(values[index].imag(), SENTINEL) << label << " 越界写 index=" << index;
        }
    };
    check_double_tail(guarded.g_norm, used_g_norm, "g_norm");
    check_double_tail(guarded.unit_vectors, used_unit, "unit_vectors");
    check_double_tail(guarded.integrand, used_integrand, "integrand");
    check_double_tail(guarded.radial_fourier, used_radial, "radial_fourier");
    check_double_tail(guarded.radial_derivative, used_derivative, "radial_derivative");
    check_double_tail(guarded.harmonic, used_harmonic, "harmonic");
    check_complex_tail(guarded.atom_phase, used_phase, "atom_phase");
    check_complex_tail(guarded.projector_derivative, used_projector, "projector_derivative");
    check_complex_tail(guarded.kb_derivative_local, used_local, "kb_derivative_local");
    EXPECT_EQ(guarded.g_norm.size(), used_g_norm + 4);
}

TEST(KbMemoryTest, StreamingLargeSphereDoesNotMaterializeDerivative) {
    // 大 G 球（ng = 20000）+ rank = 12 + 2 带：若内核物化 (6, nb, ng, rank) 或 ng×ng，
    // 必然触发一次 ~20 MB / ~6 GB 的堆分配 → 零分配探针与 finite 结果同时否决。
    const adm::CommunicationDomain cd;
    constexpr std::size_t NG = 20000;
    constexpr std::size_t NATOM = 3;
    constexpr std::size_t NPROJ = 2;
    constexpr std::size_t RANK = NATOM * 4;
    constexpr std::size_t NBAND = 2;
    const std::array<int, NPROJ> angular_momenta{0, 1};
    const std::array<double, 2> radius{0.8, 2.2};
    const std::array<double, 2> weights{0.5, 1.1};
    const std::array<double, 2 * 2> beta_radial{0.4, 0.12, 0.25, 0.08};
    std::vector<double> g_shifted(NG * 3);
    for (std::size_t row = 0; row < NG; ++row) {
        g_shifted[row * 3 + 0] = 0.11 * static_cast<double>(row % 17) + 0.05;
        g_shifted[row * 3 + 1] = 0.07 * static_cast<double>(row % 13) - 0.3;
        g_shifted[row * 3 + 2] = 0.13 * static_cast<double>(row % 11) - 0.6;
    }
    std::vector<double> positions(3 * NATOM, 0.0);
    for (std::size_t atom = 0; atom < NATOM; ++atom) {
        positions[atom * 3 + 0] = 0.7 * static_cast<double>(atom);
        positions[atom * 3 + 1] = -0.4 * static_cast<double>(atom);
        positions[atom * 3 + 2] = 0.2 * static_cast<double>(atom);
    }
    std::vector<double> coupling(RANK * RANK, 0.0);
    for (std::size_t row = 0; row < RANK; ++row) {
        for (std::size_t column = 0; column < RANK; ++column) {
            coupling[row * RANK + column] = 0.1 * static_cast<double>((row + column) % 5) - 0.2;
        }
    }
    std::vector<Complex> waves(NBAND * NG);
    for (std::size_t index = 0; index < waves.size(); ++index) {
        waves[index] = Complex(0.01 * static_cast<double>(index % 7) - 0.03,
                               0.02 * static_cast<double>(index % 5) - 0.04);
    }
    std::vector<Complex> kb_overlap(NBAND * RANK);
    for (std::size_t index = 0; index < kb_overlap.size(); ++index) {
        kb_overlap[index] = Complex(0.2 * static_cast<double>(index % 3) - 0.2,
                                    -0.1 * static_cast<double>(index % 4) + 0.15);
    }
    const std::array<double, NBAND> occupation{1.0, 0.4};
    NonlocalGolden layout;
    layout.occupation.assign(occupation.begin(), occupation.end());
    layout.kb_overlap = kb_overlap;
    layout.beta_radial.assign(beta_radial.begin(), beta_radial.end());
    layout.angular_momenta.assign(angular_momenta.begin(), angular_momenta.end());
    layout.channel_coupling = coupling;
    layout.atom_positions = positions;
    layout.grid_radius.assign(radius.begin(), radius.end());
    layout.grid_weights.assign(weights.begin(), weights.end());
    layout.volume = 100.0;
    layout.nmesh = radius.size();
    layout.nproj = NPROJ;
    layout.rank = RANK;
    layout.nband = NBAND;
    NonlocalScratch scratch = make_scratch(layout, NG, 0.0);
    LocalWaves local;
    local.ng = NG;
    local.g_shifted = g_shifted;
    local.wfc_bands = waves;
    std::array<double, 6> stress{};
    std::size_t allocations = 0;
    std::size_t allocation_status = 0;
    {
        AllocationProbe probe;
        allocation_status = static_cast<std::size_t>(
            invoke_nonlocal(cd, layout, local, scratch, std::span<double>(stress.data(), 6)));
        allocations = probe.count();
    }
    EXPECT_EQ(allocation_status, static_cast<std::size_t>(adm::StressStatus::OK));
    EXPECT_EQ(allocations, 0U)
        << "大球算例出现堆分配：可能物化了 (6, nb, ng, rank) 的 dbecp 或 ng×ng";
    for (const double value : stress) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

} // namespace
