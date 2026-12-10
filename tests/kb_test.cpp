#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <new>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/scf/kb.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python `calc_kb_factorization` 的判据（参考的 numpy 成对求和/BLAS 与本实现的顺序求和不同，
//: 非逐位）；P 的量级 O(1..10)，故配一个同量级的绝对地板吸收零元素（G+k=0 的 l≥1 列）。
constexpr double GOLDEN_TOL = 1e-12;
constexpr double GOLDEN_FLOOR = 1e-12;
//: 合成网格上「β̃ 两个 r + 4π(−i)^l」的判据：差 07 与 std::sph_bessel 两套 j_l 实现
//: （~1e-14 相对），漏掉一个 r 或 4π 因子是 O(1) 差异。
constexpr double SYNTHETIC_TOL = 1e-11;
//: 抗秩坍缩的判据：错误式（β̃·S(G)）与稠密 KB 的偏差**必须**占密集矩阵量级的显著比例。
constexpr double COLLAPSE_RATIO = 0.1;

// --- 热路径零分配的旁证（ADR-0019：scratch 全由调用方给，内核不分配）-----------------------
// 替换全局 operator new/delete 只做计数（分配本身仍走 malloc/free）。探针窗口内分配次数为 0
// 同时证明「没有物化 ng×ng」（那至少需要一次按 ng² 大小的分配）。
std::atomic<std::size_t> allocation_count{0};
std::atomic<bool> tracking_enabled{false};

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

// --- golden 数据（tools/gen_kb_golden.py 生成，%.17g 落盘）----------------------------------
// 参考是 Python `adm.scf.hamiltonian_gpu.calc_kb_factorization`（矩阵自由 P/C），
// 稠密条目另附 `adm.scf.kb.calc_kb_operator` 的 (ng, ng) 矩阵（**已含 1/Ω**）。
struct GoldenWavevector {
    std::string label;
    double k_cart[3] = {0.0, 0.0, 0.0};
    std::size_t ng = 0;
    std::size_t rank = 0;
    std::vector<double> g_shifted;        // [3*ng] = G+k
    std::vector<Complex> projectors;      // [ng*rank]
    std::vector<double> channel_coupling; // [rank*rank]
    std::vector<Complex> dense;           // [ng*ng]（可为空：仅小 ng 的用例有）
};

struct Golden {
    std::size_t nrank = 0;
    std::size_t number_of_projectors = 0;
    std::vector<int> angular_momenta; // [number_of_projectors]
    std::size_t natom = 0;
    double volume = 0.0;
    double cutoff = 0.0;
    double cell[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<double> atom_positions; // [3*natom]
    std::size_t nmesh = 0;
    std::vector<double> grid_radius;        // [nmesh]
    std::vector<double> grid_weights;       // [nmesh]
    std::vector<double> beta_radial;        // [number_of_projectors*nmesh]，UPF 的 r·β(r)
    std::vector<double> projector_coupling; // [number_of_projectors²]，D_ij（Hartree）
    std::vector<GoldenWavevector> wavevectors;
};

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/kb/" + name + "_p" + std::to_string(nrank) + ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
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
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    auto read_complex_list = [&read_double](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = read_double();
            const double imaginary = read_double();
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "number_of_proj") { // 基准文件的键（见 tests/data/kb/README.md）
                golden.number_of_projectors = read_size();
            } else if (key == "angular_momenta") {
                const std::size_t count = read_size();
                golden.angular_momenta.resize(count);
                for (std::size_t index = 0; index < count; ++index) {
                    golden.angular_momenta[index] = read_int();
                }
            } else if (key == "natom") {
                golden.natom = read_size();
            } else if (key == "volume") {
                golden.volume = read_double();
            } else if (key == "cutoff") {
                golden.cutoff = read_double();
            } else if (key == "cell") {
                const std::vector<double> values = read_double_list(9);
                std::copy(values.begin(), values.end(), golden.cell);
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
                std::copy(values.begin(), values.end(), golden.wavevectors.back().k_cart);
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
                if (golden.wavevectors.empty()) {
                    return false;
                }
                golden.wavevectors.back().channel_coupling = read_double_list(read_size());
            } else if (key == "dense") {
                if (golden.wavevectors.empty()) {
                    return false;
                }
                golden.wavevectors.back().dense = read_complex_list(read_size());
            } else {
                std::fprintf(stderr, "kb_test: 基准文件出现未知键 %s（token %zu）\n", key.c_str(),
                             cursor);
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "kb_test: 基准文件解析异常 %s（token %zu）\n", error.what(), cursor);
        return false;
    }
    if (golden.nrank == 0) {
        return false;
    }
    if (golden.angular_momenta.size() != golden.number_of_projectors) {
        return false;
    }
    if (golden.atom_positions.size() != golden.natom * 3) {
        return false;
    }
    if (golden.grid_radius.size() != golden.nmesh || golden.grid_weights.size() != golden.nmesh) {
        return false;
    }
    if (golden.beta_radial.size() != golden.number_of_projectors * golden.nmesh ||
        golden.projector_coupling.size() !=
            golden.number_of_projectors * golden.number_of_projectors) {
        return false;
    }
    for (const GoldenWavevector& entry : golden.wavevectors) {
        if (entry.g_shifted.size() != entry.ng * 3) {
            return false;
        }
        if (entry.projectors.size() != entry.ng * entry.rank ||
            entry.channel_coupling.size() != entry.rank * entry.rank) {
            return false;
        }
        if (!entry.dense.empty() && entry.dense.size() != entry.ng * entry.ng) {
            return false;
        }
    }
    return true;
}

//: 测试侧独立推 rank = natom·Σ_l channel_projectors_l·(2l+1)（不复用内核的推导）。
//: channel_projectors_l 是 angular_momenta 里等于 l 的投影子个数：同 l 多投影子（真实 H 的
//: l = [0, 0, 1]）时每个投影子各占列，(2l+1) 必须乘上它。
std::size_t expected_rank(const Golden& golden) {
    int maximum = -1;
    for (const int value : golden.angular_momenta) {
        maximum = std::max(maximum, value);
    }
    std::size_t rank = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        std::size_t projectors = 0;
        for (const int value : golden.angular_momenta) {
            projectors += static_cast<std::size_t>(value == angular_momentum ? 1 : 0);
        }
        rank += projectors * static_cast<std::size_t>(2 * angular_momentum + 1) * golden.natom;
    }
    return rank;
}

//: 列序 (l, m, atom, projector) 的键（测试侧独立重排，用于结构断言）。
struct ColumnKey {
    int angular_momentum = 0;
    int magnetic = 0;
    std::size_t atom = 0;
    std::size_t projector = 0;
};

std::vector<ColumnKey> column_keys(const Golden& golden) {
    std::vector<ColumnKey> keys;
    int maximum = -1;
    for (const int value : golden.angular_momenta) {
        maximum = std::max(maximum, value);
    }
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            for (std::size_t atom = 0; atom < golden.natom; ++atom) {
                for (std::size_t projector = 0; projector < golden.number_of_projectors;
                     ++projector) {
                    if (golden.angular_momenta[projector] != angular_momentum) {
                        continue;
                    }
                    keys.push_back(ColumnKey{angular_momentum, magnetic, atom, projector});
                }
            }
        }
    }
    return keys;
}

// --- 被测内核的一次调用（七条 scratch 全部由调用方预分配，ADR-0019）-------------------------
struct Scratch {
    adm::Buffer<double> g_norm;
    adm::Buffer<double> unit_vectors;
    adm::Buffer<double> integrand;
    adm::Buffer<double> radial_fourier;
    adm::Buffer<double> channel_fourier;
    adm::Buffer<Complex> atom_phase;

    Scratch(std::size_t ng, std::size_t number_of_projectors, std::size_t nmesh)
        : g_norm(ng), unit_vectors(ng * 3), integrand(nmesh),
          radial_fourier(number_of_projectors * ng), channel_fourier(number_of_projectors * ng),
          atom_phase(ng) {}

    std::span<double> norm_span() {
        return {g_norm.data(), g_norm.size()};
    }
    std::span<double> unit_span() {
        return {unit_vectors.data(), unit_vectors.size()};
    }
    std::span<double> integrand_span() {
        return {integrand.data(), integrand.size()};
    }
    std::span<double> radial_span() {
        return {radial_fourier.data(), radial_fourier.size()};
    }
    std::span<double> channel_span() {
        return {channel_fourier.data(), channel_fourier.size()};
    }
    std::span<Complex> phase_span() {
        return {atom_phase.data(), atom_phase.size()};
    }
};

void factorization_call(const Golden& golden, std::span<const double> g_shifted, Scratch& scratch,
                        std::span<Complex> projectors, std::span<double> channel_coupling) {
    adm::calc_kb_factorization(
        std::span<const double>(golden.beta_radial.data(), golden.beta_radial.size()),
        std::span<const int>(golden.angular_momenta.data(), golden.angular_momenta.size()),
        std::span<const double>(golden.projector_coupling.data(), golden.projector_coupling.size()),
        std::span<const double>(golden.atom_positions.data(), golden.atom_positions.size()),
        g_shifted, std::span<const double>(golden.grid_radius.data(), golden.grid_radius.size()),
        std::span<const double>(golden.grid_weights.data(), golden.grid_weights.size()),
        scratch.norm_span(), scratch.unit_span(), scratch.integrand_span(), scratch.radial_span(),
        scratch.channel_span(), scratch.phase_span(), projectors, channel_coupling);
}

//: 混合判据 |actual − expect| ≤ relative_tolerance·|expect| + absolute_tolerance，
//: 返回「实际偏差 / 允许偏差」的最大值（≤ 1 即全过），并回传最大绝对差。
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

//: 展开 (1/Ω)·P·C·P†（**只在本测试里物化 ng×ng**；内核永远不产它）。
std::vector<Complex> expand_dense(const Golden& golden, const std::vector<Complex>& projectors,
                                  const std::vector<double>& channel_coupling, std::size_t ng,
                                  std::size_t rank) {
    std::vector<Complex> dense(ng * ng, Complex(0.0, 0.0));
    for (std::size_t row = 0; row < ng; ++row) {
        for (std::size_t column = 0; column < ng; ++column) {
            Complex accumulator(0.0, 0.0);
            for (std::size_t left = 0; left < rank; ++left) {
                const Complex left_value = projectors[row * rank + left];
                if (left_value == Complex(0.0, 0.0)) {
                    continue;
                }
                Complex inner(0.0, 0.0);
                for (std::size_t right = 0; right < rank; ++right) {
                    const double coupling = channel_coupling[left * rank + right];
                    if (coupling == 0.0) {
                        continue;
                    }
                    const Complex right_value = projectors[column * rank + right];
                    inner += std::conj(right_value) * coupling;
                }
                accumulator += left_value * inner;
            }
            dense[row * ng + column] = accumulator / golden.volume;
        }
    }
    return dense;
}

constexpr const char* CASES[] = {
    "si_diamond",     "si_diamond_dense",  "single_at_origin",       "triclinic_general",
    "g_shifted_zero", "h_multi_projector", "h_multi_projector_dense"};

// --- 硬门 1：P/C == Python calc_kb_factorization（golden P=1/2/4，真实 Si UPF）--------------
// 每个进程都验证全部用例：内核是纯 per-k 局部函数（无通信），结果不得依赖本进程的 rank 身份。
TEST(KbTest, MatchesPythonFactorization) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Golden golden;
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue;
        }
        ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
        ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));
        const std::size_t rank = expected_rank(golden);
        for (const GoldenWavevector& entry : golden.wavevectors) {
            ASSERT_EQ(entry.rank, rank) << name << " 的 rank 与 natom·Σ(2l+1) 不符";
            Scratch scratch(entry.ng, golden.number_of_projectors, golden.nmesh);
            adm::Buffer<Complex> projectors(entry.ng * rank);
            adm::Buffer<double> coupling(rank * rank);
            factorization_call(
                golden, std::span<const double>(entry.g_shifted.data(), entry.g_shifted.size()),
                scratch, std::span<Complex>(projectors.data(), projectors.size()),
                std::span<double>(coupling.data(), coupling.size()));
            double largest = 0.0;
            const double ratio = tolerance_ratio(
                std::span<const Complex>(projectors.data(), projectors.size()),
                std::span<const Complex>(entry.projectors.data(), entry.projectors.size()),
                GOLDEN_TOL, GOLDEN_FLOOR, largest);
            EXPECT_LE(ratio, 1.0) << name << "/" << entry.label << "（P=" << cd.size()
                                  << "）P 最大绝对差 " << largest;
            const double coupling_ratio =
                tolerance_ratio(std::span<const double>(coupling.data(), coupling.size()),
                                std::span<const double>(entry.channel_coupling.data(),
                                                        entry.channel_coupling.size()),
                                GOLDEN_TOL, 0.0, largest);
            EXPECT_LE(coupling_ratio, 1.0) << name << "/" << entry.label << "（P=" << cd.size()
                                           << "）C 最大绝对差 " << largest;
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 2：rank == natom·Σ_l(2l+1)，且耦合只在「同原子 + 同 (l, m)」通道内非零 ------------
TEST(KbTest, RankAndCouplingBlockStructure) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Golden golden;
        if (!load_golden(golden_path(name, cd.size()), golden)) {
            continue;
        }
        const std::size_t rank = expected_rank(golden);
        // 每原子列数 = Σ_l channel_projectors_l·(2l+1)：Si 的 l = [0, 1] 各一个投影子 → 4；
        // 真实 H 的 l = [0, 0, 1] → 2·1 + 1·3 = 5（同 l 多投影子必须把 channel_projectors 乘进去，
        // 否则 rank 少算、P/C 越界写）。这里按具体通道数独立复核，不依赖 expected_rank 的通用求和。
        const std::size_t channel_projectors_zero = static_cast<std::size_t>(
            std::count(golden.angular_momenta.begin(), golden.angular_momenta.end(), 0));
        const std::size_t channel_projectors_one = static_cast<std::size_t>(
            std::count(golden.angular_momenta.begin(), golden.angular_momenta.end(), 1));
        ASSERT_EQ(channel_projectors_zero + channel_projectors_one, golden.angular_momenta.size())
            << name << "：本测试的钉死只覆盖 l = 0, 1";
        EXPECT_EQ(rank, golden.natom * (channel_projectors_zero + 3 * channel_projectors_one))
            << name;
        for (const GoldenWavevector& entry : golden.wavevectors) {
            EXPECT_EQ(entry.rank, rank) << name;
            Scratch scratch(entry.ng, golden.number_of_projectors, golden.nmesh);
            adm::Buffer<Complex> projectors(entry.ng * rank);
            adm::Buffer<double> coupling(rank * rank);
            factorization_call(
                golden, std::span<const double>(entry.g_shifted.data(), entry.g_shifted.size()),
                scratch, std::span<Complex>(projectors.data(), projectors.size()),
                std::span<double>(coupling.data(), coupling.size()));
            // C 的块结构：跨原子 / 跨 m / 跨 l 必须**精确**为 0，通道内则逐位等于 D_ij
            // （内核只是搬运 golden 的同名输入，故这里用逐位相等的判据）。
            const std::vector<ColumnKey> keys = column_keys(golden);
            for (std::size_t left = 0; left < rank; ++left) {
                for (std::size_t right = 0; right < rank; ++right) {
                    const bool same_channel =
                        keys[left].atom == keys[right].atom &&
                        keys[left].magnetic == keys[right].magnetic &&
                        keys[left].angular_momentum == keys[right].angular_momentum;
                    const double expect =
                        same_channel ? golden.projector_coupling[keys[left].projector *
                                                                     golden.number_of_projectors +
                                                                 keys[right].projector]
                                     : 0.0;
                    EXPECT_DOUBLE_EQ(coupling.data()[left * rank + right], expect)
                        << name << "/" << entry.label << " C(" << left << "," << right
                        << ") 未按「同原子 + 同 (l,m)」分块";
                }
            }
        }
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件";
    }
}

// --- 硬门 3：列序 (l, m, atom, projector) + 实球谐 comp 映射 {−1→y, 0→z, 1→x} ----------------
// 只看内核输出 P 自身的**列间关系**，不依赖 golden 的数值：
//   (a) 同 (l, m, projector) 而原子不同的两列，比值必须是 e^{−i(G+k)·(R_b−R_a)}（逐原子相位）；
//   (b) 同 (l=1, 原子, projector) 的 m=−1/0/1 三列，比值必须是 u_y : u_z : u_x（comp 映射）。
TEST(KbTest, ColumnOrderPhaseAndMagneticMapping) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("triclinic_general", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_GE(golden.natom, 2U);
    const GoldenWavevector& entry = golden.wavevectors.front();
    const std::size_t rank = expected_rank(golden);
    Scratch scratch(entry.ng, golden.number_of_projectors, golden.nmesh);
    adm::Buffer<Complex> projectors(entry.ng * rank);
    adm::Buffer<double> coupling(rank * rank);
    factorization_call(golden,
                       std::span<const double>(entry.g_shifted.data(), entry.g_shifted.size()),
                       scratch, std::span<Complex>(projectors.data(), projectors.size()),
                       std::span<double>(coupling.data(), coupling.size()));
    const std::vector<ColumnKey> keys = column_keys(golden);

    // (a) 逐原子相位：列 (l=0, m=0, atom=a, projector=0) 与 atom=0 的比值。
    std::size_t single_atom_column = keys.size();
    std::size_t other_atom_column = keys.size();
    for (std::size_t column = 0; column < keys.size(); ++column) {
        if (keys[column].angular_momentum == 0 && keys[column].atom == 0) {
            single_atom_column = column;
        }
        if (keys[column].angular_momentum == 0 && keys[column].atom == 1) {
            other_atom_column = column;
        }
    }
    ASSERT_LT(single_atom_column, keys.size());
    ASSERT_LT(other_atom_column, keys.size());
    std::size_t phase_rows = 0;
    for (std::size_t ig = 0; ig < entry.ng; ++ig) {
        const Complex reference = projectors.data()[ig * rank + single_atom_column];
        if (std::abs(reference) < 1e-8) {
            continue;
        }
        phase_rows += 1;
        const Complex ratio = projectors.data()[ig * rank + other_atom_column] / reference;
        const double* g_row = entry.g_shifted.data() + ig * 3;
        double argument = 0.0;
        for (std::size_t component = 0; component < 3; ++component) {
            argument -= g_row[component] *
                        (golden.atom_positions[3 + component] - golden.atom_positions[component]);
        }
        // 同位相 e^{−i g·(R1−R0)}：若列序把原子次序搞错，比值会变成它的共轭（O(1) 实部差）。
        EXPECT_LE(std::abs(ratio - std::polar(1.0, argument)), GOLDEN_TOL) << "ig=" << ig;
    }
    EXPECT_GT(phase_rows, 0U);

    // (b) l=1 的 comp 映射与 m 升序：取 u_y 显著的行，比较 m=0/m=−1 与 m=1/m=−1 的比值。
    std::size_t minus_one_column = keys.size();
    std::size_t zero_column = keys.size();
    std::size_t positive_column = keys.size();
    for (std::size_t column = 0; column < keys.size(); ++column) {
        if (keys[column].angular_momentum != 1 || keys[column].atom != 0) {
            continue;
        }
        if (keys[column].magnetic == -1) {
            minus_one_column = column;
        } else if (keys[column].magnetic == 0) {
            zero_column = column;
        } else {
            positive_column = column;
        }
    }
    ASSERT_LT(positive_column, keys.size());
    std::size_t mapping_rows = 0;
    for (std::size_t ig = 0; ig < entry.ng; ++ig) {
        const Complex reference = projectors.data()[ig * rank + minus_one_column];
        if (std::abs(reference) < 1e-8) {
            continue;
        }
        const double* g_row = entry.g_shifted.data() + ig * 3;
        const double norm =
            std::sqrt(g_row[0] * g_row[0] + g_row[1] * g_row[1] + g_row[2] * g_row[2]);
        if (norm == 0.0) {
            continue;
        }
        const double unit_y = g_row[1] / norm;
        if (std::abs(unit_y) < 0.2) {
            continue; // 比值 u_y/u_y = 1 的分母太小时噪声放大，跳过
        }
        mapping_rows += 1;
        // m = −1 对应 y，m = 0 对应 z，m = 1 对应 x（comp 映射 {−1→1, 0→2, 1→0}）。
        const double expect_zero = g_row[2] / g_row[1];
        const double expect_positive = g_row[0] / g_row[1];
        EXPECT_LE(std::abs(projectors.data()[ig * rank + zero_column] / reference - expect_zero),
                  1e-12)
            << "ig=" << ig << "（m=0 应 ∝ z）";
        EXPECT_LE(
            std::abs(projectors.data()[ig * rank + positive_column] / reference - expect_positive),
            1e-12)
            << "ig=" << ig << "（m=1 应 ∝ x）";
    }
    EXPECT_GT(mapping_rows, 3U);
}

// --- 硬门 4：矩阵自由 == 稠密（测试侧小 ng 展开）；且与错误式 β̃·S(G) 展开明显不同 -----------
TEST(KbTest, MatrixFreeEqualsDense) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("si_diamond_dense", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_GE(golden.natom, 2U) << "抗秩坍缩需要多原子";
    const GoldenWavevector& entry = golden.wavevectors.front();
    ASSERT_FALSE(entry.dense.empty()) << "该用例应带稠密 KB 对照";
    const std::size_t rank = expected_rank(golden);
    Scratch scratch(entry.ng, golden.number_of_projectors, golden.nmesh);
    adm::Buffer<Complex> projectors(entry.ng * rank);
    adm::Buffer<double> coupling(rank * rank);
    factorization_call(golden,
                       std::span<const double>(entry.g_shifted.data(), entry.g_shifted.size()),
                       scratch, std::span<Complex>(projectors.data(), projectors.size()),
                       std::span<double>(coupling.data(), coupling.size()));

    const std::vector<Complex> matrix_free = expand_dense(
        golden, std::vector<Complex>(projectors.data(), projectors.data() + rank * entry.ng),
        std::vector<double>(coupling.data(), coupling.data() + rank * rank), entry.ng, rank);
    double largest = 0.0;
    const double ratio =
        tolerance_ratio(std::span<const Complex>(matrix_free.data(), matrix_free.size()),
                        std::span<const Complex>(entry.dense.data(), entry.dense.size()),
                        GOLDEN_TOL, GOLDEN_FLOOR, largest);
    EXPECT_LE(ratio, 1.0) << "P·C·P†/Ω（矩阵自由展开）应逐点等于稠密 calc_kb_operator，最大绝对差 "
                          << largest;

    // 错误式（秩坍缩）：把 P 的逐原子相位换成结构因子 S(G)（= 丢失 R_a 依赖），
    // 即 P_wrong[G,(a,i)] = β̃_i(G)·S(G)。它在单原子时与原式等价，只有多原子能暴露。
    const std::vector<ColumnKey> keys = column_keys(golden);
    std::vector<Complex> collapsed =
        std::vector<Complex>(projectors.data(), projectors.data() + rank * entry.ng);
    for (std::size_t ig = 0; ig < entry.ng; ++ig) {
        const double* g_row = entry.g_shifted.data() + ig * 3;
        Complex structure(0.0, 0.0);
        for (std::size_t atom = 0; atom < golden.natom; ++atom) {
            double argument = 0.0;
            for (std::size_t component = 0; component < 3; ++component) {
                argument -= g_row[component] * golden.atom_positions[atom * 3 + component];
            }
            structure += std::polar(1.0, argument);
        }
        for (std::size_t column = 0; column < rank; ++column) {
            // P = β̃·e^{−i g·R_a} ⇒ P·S·e^{+i g·R_a} = β̃·S（与原子无关 ⇒ 两原子列相同）。
            const std::size_t atom = keys[column].atom;
            double argument = 0.0;
            for (std::size_t component = 0; component < 3; ++component) {
                argument += g_row[component] * golden.atom_positions[atom * 3 + component];
            }
            collapsed[ig * rank + column] *= structure * std::polar(1.0, argument);
        }
    }
    const std::vector<Complex> collapsed_matrix = expand_dense(
        golden, collapsed, std::vector<double>(coupling.data(), coupling.data() + rank * rank),
        entry.ng, rank);
    double scale = 0.0;
    double collapsed_difference = 0.0;
    for (std::size_t index = 0; index < entry.dense.size(); ++index) {
        scale = std::max(scale, std::abs(entry.dense[index]));
        collapsed_difference =
            std::max(collapsed_difference, std::abs(collapsed_matrix[index] - entry.dense[index]));
    }
    EXPECT_GT(collapsed_difference, COLLAPSE_RATIO * scale)
        << "错误式 β̃·S(G) 的展开与稠密 KB 相差太小 ⇒ 抗秩坍缩断言失效（差 " << collapsed_difference
        << " vs 量级 " << scale << "）";

    // P 的列独立性：同 (l, m, projector) 的两个原子列不得平行（坍缩的直接特征）。
    for (std::size_t left = 0; left < rank; ++left) {
        for (std::size_t right = left + 1; right < rank; ++right) {
            if (keys[left].atom == keys[right].atom ||
                keys[left].magnetic != keys[right].magnetic ||
                keys[left].angular_momentum != keys[right].angular_momentum) {
                continue;
            }
            Complex overlap(0.0, 0.0);
            double left_norm = 0.0;
            double right_norm = 0.0;
            for (std::size_t ig = 0; ig < entry.ng; ++ig) {
                const Complex left_value = projectors.data()[ig * rank + left];
                const Complex right_value = projectors.data()[ig * rank + right];
                overlap += std::conj(left_value) * right_value;
                left_norm += std::norm(left_value);
                right_norm += std::norm(right_value);
            }
            ASSERT_GT(left_norm, 0.0);
            ASSERT_GT(right_norm, 0.0);
            EXPECT_LT(std::norm(overlap), (1.0 - 1e-6) * left_norm * right_norm)
                << "列 " << left << " 与 " << right << " 平行（投影子秩坍缩）";
        }
    }
}

// --- 硬门 5：实球谐解析（l=0 常数；l=1 的 √(3/4π)·(y, z, x) 与 comp 映射）------------------
TEST(KbTest, RealSphericalHarmonicAnalytic) {
    // 刻意选三个单分量方向 + 一个一般方向：单分量方向把 comp 映射钉死。
    const std::vector<double> unit_vectors{0.0, 1.0,   0.0, // y
                                           0.0, 0.0,   1.0, // z
                                           1.0, 0.0,   0.0, // x
                                           0.6, -0.48, 0.64};
    const std::size_t ng = unit_vectors.size() / 3;
    std::vector<double> harmonic(ng);
    const double constant = 1.0 / std::sqrt(4.0 * std::numbers::pi);
    const double prefactor = std::sqrt(3.0 / (4.0 * std::numbers::pi));

    adm::calc_real_spherical_harmonic(0, 0, std::span<const double>(unit_vectors),
                                      std::span<double>(harmonic));
    for (std::size_t ig = 0; ig < ng; ++ig) {
        EXPECT_DOUBLE_EQ(harmonic[ig], constant) << "ig=" << ig;
    }
    const int components[3] = {1, 2, 0}; // m = −1 → y, 0 → z, 1 → x
    for (int magnetic = -1; magnetic <= 1; ++magnetic) {
        adm::calc_real_spherical_harmonic(1, magnetic, std::span<const double>(unit_vectors),
                                          std::span<double>(harmonic));
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const double expect = prefactor * unit_vectors[ig * 3 + components[magnetic + 1]];
            EXPECT_DOUBLE_EQ(harmonic[ig], expect)
                << "m=" << magnetic << " ig=" << ig << "（comp 映射 −1→y, 0→z, 1→x）";
        }
    }
    // 归一化常数：∫Y_00 dΩ 与 ∫Y_1m² dΩ 的解析值由常数本身保证；这里独立复核
    // 「l=0 常数的平方 × 4π = 1」与「l=1 前因子² × 4π/3 = 1」（prefactor = √(3/4π)）。
    EXPECT_NEAR(constant * constant * 4.0 * std::numbers::pi, 1.0, 1e-15);
    EXPECT_NEAR(prefactor * prefactor * 4.0 * std::numbers::pi / 3.0, 1.0, 1e-15);
}

// --- 硬门 6：β̃ 的**两个 r**（UPF 表已含 r×，测度再带 r）+ 4π(−i)^l -------------------------
// 单原子在原点（相位 ≡ 1）、单投影子：P 列必须逐点等于测试侧独立求和
//   P[G] = 4π(−i)^l Y_lm(q̂) Σ_k (r·β)_k j_l(q·r_k) r_k rab_k
// 漏掉测度里的那个 r（只乘一次）或漏掉 4π / (−i)^l 都会与这里差 O(1)。
TEST(KbTest, RadialBetaUsesTwoRadiusPowers) {
    Golden golden;
    golden.number_of_projectors = 1;
    golden.natom = 1;
    golden.volume = 125.0;
    golden.atom_positions = {0.0, 0.0, 0.0};
    golden.nmesh = 400;
    golden.grid_radius.resize(golden.nmesh);
    golden.grid_weights.resize(golden.nmesh);
    golden.beta_radial.resize(golden.nmesh);
    golden.projector_coupling = {0.75};
    const double step = 8.0 / static_cast<double>(golden.nmesh);
    for (std::size_t index = 0; index < golden.nmesh; ++index) {
        const double radius = step * static_cast<double>(index + 1);
        golden.grid_radius[index] = radius;
        golden.grid_weights[index] = step;
        const double decay = std::exp(-radius);
        golden.beta_radial[index] = radius * decay; // 表 = r·β(r)，β = e^{−r}
    }
    // 一般方向 + 单分量方向（把 comp 映射再钉一次）；|q| 覆盖 0.3..3 Bohr⁻¹。
    const std::vector<double> g_shifted{0.3, 0.4, 0.5, 0.0, 0.7,  0.0, 0.9, 0.0,
                                        0.0, 0.0, 0.0, 1.7, -1.3, 0.8, 0.4};
    const std::size_t ng = g_shifted.size() / 3;

    for (const int angular_momentum : {0, 1}) {
        golden.angular_momenta = {angular_momentum};
        // rank = natom·Σ(2l+1) = 2l+1：单个投影子也会展开成 2l+1 个 m 通道（列序 m 升序）。
        const std::size_t rank = static_cast<std::size_t>(2 * angular_momentum + 1);
        GoldenWavevector entry;
        entry.label = "synthetic";
        entry.ng = ng;
        entry.rank = rank;
        entry.g_shifted = g_shifted;
        golden.wavevectors.clear();
        golden.wavevectors.push_back(entry);
        Scratch scratch(ng, 1, golden.nmesh);
        adm::Buffer<Complex> projectors(ng * rank);
        adm::Buffer<double> coupling(rank * rank);
        factorization_call(golden, std::span<const double>(g_shifted.data(), g_shifted.size()),
                           scratch, std::span<Complex>(projectors.data(), projectors.size()),
                           std::span<double>(coupling.data(), coupling.size()));
        // C = δ_ab·D_ij 在本原子本通道内 = D_00 = 0.75（对角）。
        for (std::size_t index = 0; index < rank * rank; ++index) {
            EXPECT_DOUBLE_EQ(coupling.data()[index], index % (rank + 1) == 0 ? 0.75 : 0.0);
        }

        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            const std::size_t column = static_cast<std::size_t>(magnetic + angular_momentum);
            for (std::size_t ig = 0; ig < ng; ++ig) {
                const double* g_row = g_shifted.data() + ig * 3;
                const double g_norm =
                    std::sqrt(g_row[0] * g_row[0] + g_row[1] * g_row[1] + g_row[2] * g_row[2]);
                double radial_fourier = 0.0;
                for (std::size_t index = 0; index < golden.nmesh; ++index) {
                    const double radius = golden.grid_radius[index];
                    radial_fourier += golden.beta_radial[index] *
                                      std::sph_bessel(angular_momentum, g_norm * radius) * radius *
                                      golden.grid_weights[index];
                }
                double harmonic = 1.0 / std::sqrt(4.0 * std::numbers::pi);
                if (angular_momentum == 1) {
                    const int components[3] = {1, 2, 0};
                    harmonic = std::sqrt(3.0 / (4.0 * std::numbers::pi)) *
                               (g_row[components[magnetic + 1]] / g_norm);
                }
                const Complex phase =
                    angular_momentum == 0 ? Complex(1.0, 0.0) : Complex(0.0, -1.0); // (−i)^l
                const Complex expect = 4.0 * std::numbers::pi * phase * harmonic * radial_fourier;
                EXPECT_LE(std::abs(projectors.data()[ig * rank + column] - expect),
                          SYNTHETIC_TOL * std::abs(expect) + 1e-14)
                    << "l=" << angular_momentum << " m=" << magnetic << " ig=" << ig;
            }
        }
        // 4π(−i) 在 l=1 时是纯虚相位：l=1 的 P 列实部必须远小于模（抓漏掉 (−i)^l 或符号错）。
        if (angular_momentum == 1) {
            for (std::size_t ig = 0; ig < ng; ++ig) {
                const Complex value = projectors.data()[ig * rank];
                EXPECT_LT(std::abs(value.real()), 1e-14 + 1e-12 * std::abs(value))
                    << "l=1 的 P 列应是纯虚（4π(−i)^l），ig=" << ig;
            }
        }
    }
}

// --- 硬门 7：投影子自变量是 **G+k（g_shifted）**，不是 G -----------------------------------
TEST(KbTest, ShiftedWavevectorIsNotBareG) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("si_diamond", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    // 取非零 k 的条目（k_general）。
    const GoldenWavevector* general = nullptr;
    for (const GoldenWavevector& entry : golden.wavevectors) {
        const double magnitude =
            std::sqrt(entry.k_cart[0] * entry.k_cart[0] + entry.k_cart[1] * entry.k_cart[1] +
                      entry.k_cart[2] * entry.k_cart[2]);
        if (magnitude > 1e-6) {
            general = &entry;
        }
    }
    ASSERT_NE(general, nullptr) << "缺少非零 k 的基准条目";
    const std::size_t rank = expected_rank(golden);
    Scratch scratch(general->ng, golden.number_of_projectors, golden.nmesh);
    adm::Buffer<Complex> projectors(general->ng * rank);
    adm::Buffer<double> coupling(rank * rank);
    factorization_call(
        golden, std::span<const double>(general->g_shifted.data(), general->g_shifted.size()),
        scratch, std::span<Complex>(projectors.data(), projectors.size()),
        std::span<double>(coupling.data(), coupling.size()));
    double largest = 0.0;
    EXPECT_LE(tolerance_ratio(
                  std::span<const Complex>(projectors.data(), projectors.size()),
                  std::span<const Complex>(general->projectors.data(), general->projectors.size()),
                  GOLDEN_TOL, GOLDEN_FLOOR, largest),
              1.0)
        << "以 G+k 为自变量时应对上 golden，最大绝对差 " << largest;

    // 变异：喂 G = (G+k) − k（同一行集合、错的自变量）。投影子必须明显偏离 golden。
    std::vector<double> unshifted_g(general->g_shifted);
    for (std::size_t ig = 0; ig < general->ng; ++ig) {
        for (std::size_t component = 0; component < 3; ++component) {
            unshifted_g[ig * 3 + component] -= general->k_cart[component];
        }
    }
    adm::Buffer<Complex> mutated(general->ng * rank);
    factorization_call(golden, std::span<const double>(unshifted_g.data(), unshifted_g.size()),
                       scratch, std::span<Complex>(mutated.data(), mutated.size()),
                       std::span<double>(coupling.data(), coupling.size()));
    double scale = 0.0;
    double deviation = 0.0;
    for (std::size_t index = 0; index < general->projectors.size(); ++index) {
        scale = std::max(scale, std::abs(general->projectors[index]));
        deviation =
            std::max(deviation, std::abs(mutated.data()[index] - general->projectors[index]));
    }
    EXPECT_GT(deviation, COLLAPSE_RATIO * scale)
        << "用 G 代替 G+k 时投影子几乎不变 ⇒ 该断言抓不到自变量错误（差 " << deviation
        << " vs 量级 " << scale << "）";
}

// --- 硬门 8：G+k = 0 的行，l ≥ 1 的 P 列精确为 0、l = 0 列非零 ------------------------------
TEST(KbTest, ZeroShiftedRowsDropHigherChannels) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("g_shifted_zero", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const GoldenWavevector& entry = golden.wavevectors.front();
    const std::size_t rank = expected_rank(golden);
    const std::vector<ColumnKey> keys = column_keys(golden);
    Scratch scratch(entry.ng, golden.number_of_projectors, golden.nmesh);
    adm::Buffer<Complex> projectors(entry.ng * rank);
    adm::Buffer<double> coupling(rank * rank);
    factorization_call(golden,
                       std::span<const double>(entry.g_shifted.data(), entry.g_shifted.size()),
                       scratch, std::span<Complex>(projectors.data(), projectors.size()),
                       std::span<double>(coupling.data(), coupling.size()));
    std::size_t zero_rows = 0;
    for (std::size_t ig = 0; ig < entry.ng; ++ig) {
        const double* g_row = entry.g_shifted.data() + ig * 3;
        const double norm =
            std::sqrt(g_row[0] * g_row[0] + g_row[1] * g_row[1] + g_row[2] * g_row[2]);
        if (norm != 0.0) {
            continue;
        }
        zero_rows += 1;
        for (std::size_t column = 0; column < rank; ++column) {
            const Complex value = projectors.data()[ig * rank + column];
            if (keys[column].angular_momentum > 0) {
                EXPECT_EQ(value, Complex(0.0, 0.0))
                    << "ig=" << ig << " 列 " << column << "（l≥1 在 G+k=0 处必须为 0）";
            } else {
                EXPECT_GT(std::abs(value), 1e-8)
                    << "ig=" << ig << " 列 " << column << "（l=0 在 G+k=0 处不应为 0）";
            }
        }
    }
    EXPECT_EQ(zero_rows, 1U) << "该用例球内应恰含一个 G+k = 0";
}

// --- 硬门 10：同 l 多投影子（真实 H 的 l = [0, 0, 1]）的列秩 + 越界哨兵 ---------------------
// 缺陷形态：rank = natom·Σ_{l 唯一}(2l+1) **漏乘 channel_projectors_l**。真实 H 每原子有 2 个 s
// 投影子 + 1 个 p ⇒ 列走查铺 5 列/原子，错公式只给 4 列/原子（少 1 列/原子，且每行 stride 偏小）
// ⇒ P/C 缓冲越界写。本测试钉住：
//   (a) golden 的 rank（Python 实际铺列数）== 5/原子，且每原子确有 2 个 l=0 投影子；
//   (b) C 的 l = 0 块是 2×2 的 D_ij（两个同 l 投影子按全局序成列，D_00/D_11 不串位）；
//   (c) 用漏乘的 stride 重放同一批列：末行最后两列落到按错值分配的缓冲之外（哨兵被抓），
//       且重排后的 P 与 golden 明显不同 ⇒ 抗变异（把 rank 改回漏乘必然被抓住）。
TEST(KbTest, MultiProjectorRankGuardAndNoOverflow) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("h_multi_projector", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const std::size_t rank = expected_rank(golden);
    // (a) 真实 H 的 l = [0, 0, 1]：每原子 2·(2·0+1) + 1·(2·1+1) = 5 列。
    ASSERT_EQ(golden.angular_momenta, (std::vector<int>{0, 0, 1}))
        << "该用例应使用真实 H.LDA.UPF（l = [0, 0, 1]）";
    EXPECT_EQ(rank, golden.natom * 5U);
    for (const GoldenWavevector& entry : golden.wavevectors) {
        EXPECT_EQ(entry.rank, rank)
            << "Python 的列数应与 natom·Σ_l channel_projectors_l·(2l+1) 一致";
    }
    const GoldenWavevector& entry = golden.wavevectors.front();
    const std::size_t ng = entry.ng;
    Scratch scratch(ng, golden.number_of_projectors, golden.nmesh);
    adm::Buffer<Complex> projectors(ng * rank);
    adm::Buffer<double> coupling(rank * rank);
    factorization_call(golden,
                       std::span<const double>(entry.g_shifted.data(), entry.g_shifted.size()),
                       scratch, std::span<Complex>(projectors.data(), projectors.size()),
                       std::span<double>(coupling.data(), coupling.size()));
    double largest = 0.0;
    EXPECT_LE(
        tolerance_ratio(std::span<const Complex>(projectors.data(), projectors.size()),
                        std::span<const Complex>(entry.projectors.data(), entry.projectors.size()),
                        GOLDEN_TOL, GOLDEN_FLOOR, largest),
        1.0)
        << "同 l 多投影子的 P 应对上 Python，最大绝对差 " << largest;
    std::printf("kb_test: h_multi_projector rank=%zu ng=%zu  P vs Python 最大绝对差 %.3e\n", rank,
                ng, largest);

    // (b) C 的 l = 0 块：同原子两个 l=0 投影子对应的列，C 必须是 D_00 / D_11（不同值、不串位），
    //     交叉项 D_01 = 0（H 的 PP_DIJ 对角）。
    const std::vector<ColumnKey> keys = column_keys(golden);
    ASSERT_EQ(keys.size(), rank);
    std::size_t first_zero_column = rank;
    std::size_t second_zero_column = rank;
    for (std::size_t column = 0; column < rank; ++column) {
        if (keys[column].atom != 0 || keys[column].angular_momentum != 0) {
            continue;
        }
        if (keys[column].projector == 0) {
            first_zero_column = column;
        } else if (keys[column].projector == 1) {
            second_zero_column = column;
        }
    }
    ASSERT_LT(first_zero_column, rank);
    ASSERT_LT(second_zero_column, rank);
    const std::size_t nproj = golden.number_of_projectors;
    EXPECT_DOUBLE_EQ(coupling.data()[first_zero_column * rank + first_zero_column],
                     golden.projector_coupling[0 * nproj + 0]);
    EXPECT_DOUBLE_EQ(coupling.data()[second_zero_column * rank + second_zero_column],
                     golden.projector_coupling[1 * nproj + 1]);
    EXPECT_NE(golden.projector_coupling[0 * nproj + 0], golden.projector_coupling[1 * nproj + 1])
        << "H 的两个 l=0 投影子的 D_ii 必须不同，否则该断言抓不到投影子串位";
    EXPECT_DOUBLE_EQ(coupling.data()[first_zero_column * rank + second_zero_column], 0.0);
    EXPECT_DOUBLE_EQ(coupling.data()[second_zero_column * rank + first_zero_column], 0.0);

    // (c) 抗变异：按漏乘公式的 stride 重放真列。错值每原子 4 列（漏乘 ⇒ 只有唯一 l 的 (2l+1)
    // 之和）。
    const std::size_t buggy_rank = golden.natom * 4U;
    ASSERT_LT(buggy_rank, rank) << "该用例必须能暴露「漏乘 channel_projectors」的少算";
    constexpr std::size_t GUARD = 8;
    const Complex sentinel(1234.5, -987.5);
    std::vector<Complex> replayed(ng * buggy_rank + GUARD, sentinel);
    std::size_t last_written = 0;
    bool wrote = false;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        for (std::size_t column = 0; column < rank; ++column) {
            const std::size_t index = ig * buggy_rank + column;
            replayed[index] = entry.projectors[ig * rank + column]; // 列序与内核一致
            last_written = index;
            wrote = true;
        }
    }
    ASSERT_TRUE(wrote);
    // 错 stride 下真列写到了 ng·buggy_rank 之外 ⇒ 按错值分配的缓冲会被写穿（这就是原缺陷的越界）。
    const std::size_t overflow = (last_written + 1) - ng * buggy_rank;
    EXPECT_EQ(overflow, rank - buggy_rank)
        << "漏乘的 rank 每行少 " << (rank - buggy_rank) << " 列，末行必然越界同样多";
    std::size_t guard_touched = 0;
    for (std::size_t index = ng * buggy_rank; index < replayed.size(); ++index) {
        guard_touched += replayed[index] == sentinel ? 0U : 1U;
    }
    EXPECT_EQ(guard_touched, overflow) << "错 stride 必须踩到缓冲末尾的哨兵（越界可观测）";
    // 且重排后的 P 与 golden 明显不同：错 stride 把第 ig 行的末列与第 ig+1 行的首列混叠。
    double scale = 0.0;
    double deviation = 0.0;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        for (std::size_t column = 0; column < rank; ++column) {
            const Complex expect = entry.projectors[ig * rank + column];
            scale = std::max(scale, std::abs(expect));
            deviation = std::max(deviation, std::abs(replayed[ig * buggy_rank + column] - expect));
        }
    }
    EXPECT_GT(deviation, COLLAPSE_RATIO * scale)
        << "错 stride 重排后仍与 golden 接近 ⇒ 抗变异断言失效（差 " << deviation << " vs 量级 "
        << scale << "）";
}

// --- 硬门 9：无通信本地独立 + scratch 复用逐位 + 哨兵 + 零分配（禁 ng×ng）+ 空输入退化 ------
TEST(KbTest, LocalDeterministicAndMemoryBounded) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("triclinic_general", cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const GoldenWavevector& entry = golden.wavevectors.front();
    const std::size_t rank = expected_rank(golden);
    const std::span<const double> g_shifted(entry.g_shifted.data(), entry.g_shifted.size());

    Scratch scratch(entry.ng, golden.number_of_projectors, golden.nmesh);
    adm::Buffer<Complex> first(entry.ng * rank);
    adm::Buffer<double> first_coupling(rank * rank);
    factorization_call(golden, g_shifted, scratch, std::span<Complex>(first.data(), first.size()),
                       std::span<double>(first_coupling.data(), first_coupling.size()));

    adm::Buffer<Complex> second(entry.ng * rank);
    adm::Buffer<double> second_coupling(rank * rank);
    std::size_t allocations = 0;
    {
        // 七条 scratch 与两个输出全由调用方给 ⇒ 内核调用期间不得有任何堆分配
        // （物化 ng×ng 的稠密 H_KB 至少需要一次 ng² 大小的分配）。
        AllocationProbe probe;
        factorization_call(golden, g_shifted, scratch,
                           std::span<Complex>(second.data(), second.size()),
                           std::span<double>(second_coupling.data(), second_coupling.size()));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不应分配内存（scratch/输出由调用方复用，禁 ng×ng）";
    for (std::size_t index = 0; index < entry.ng * rank; ++index) {
        EXPECT_EQ(first.data()[index], second.data()[index]) << "index=" << index;
    }
    for (std::size_t index = 0; index < rank * rank; ++index) {
        EXPECT_EQ(first_coupling.data()[index], second_coupling.data()[index]) << "index=" << index;
    }

    // 只写 [0, ng*rank) 与 [0, rank*rank)：多给一个元素，末尾哨兵必须原样保留。
    adm::Buffer<Complex> padded(entry.ng * rank + 1);
    adm::Buffer<double> padded_coupling(rank * rank + 1);
    padded.data()[entry.ng * rank] = Complex(123.5, -678.5);
    padded_coupling.data()[rank * rank] = 42.5;
    factorization_call(golden, g_shifted, scratch,
                       std::span<Complex>(padded.data(), entry.ng * rank),
                       std::span<double>(padded_coupling.data(), rank * rank));
    EXPECT_EQ(padded.data()[entry.ng * rank], Complex(123.5, -678.5));
    EXPECT_DOUBLE_EQ(padded_coupling.data()[rank * rank], 42.5);

    // 空输入退化：ng == 0 / number_of_projectors == 0 / natom == 0 都不崩、不越界写。
    {
        Scratch empty(0, golden.number_of_projectors, golden.nmesh);
        adm::Buffer<Complex> none(0);
        adm::Buffer<double> coupling(rank * rank);
        factorization_call(golden, std::span<const double>{}, empty,
                           std::span<Complex>(none.data(), 0),
                           std::span<double>(coupling.data(), coupling.size()));
        // C 只依赖原子与投影子（不依赖 G 集合）：空 G 集合下仍须按 δ_ab·D_ij 落块。
        // （此处只验证「不崩、不越界、无 NaN」——分块正确性由 RankAndCouplingBlockStructure 覆盖。）
        for (std::size_t index = 0; index < rank * rank; ++index) {
            EXPECT_TRUE(std::isfinite(coupling.data()[index])) << "index=" << index;
        }
        for (std::size_t index = 0; index < rank * rank; ++index) {
            if (index % (rank + 1) == 0) {
                continue; // 对角块内的 D_ii 可以非零（C 与 G 集合无关）
            }
            EXPECT_DOUBLE_EQ(coupling.data()[index], 0.0) << "index=" << index;
        }
    }
    {
        Golden no_projector = golden;
        no_projector.number_of_projectors = 0;
        no_projector.angular_momenta.clear();
        no_projector.beta_radial.clear();
        no_projector.projector_coupling.clear();
        Scratch empty(3, 0, golden.nmesh);
        const std::vector<double> vectors(9, 0.1);
        adm::Buffer<Complex> none(0);
        adm::Buffer<double> coupling(0);
        factorization_call(no_projector, std::span<const double>(vectors.data(), vectors.size()),
                           empty, std::span<Complex>(none.data(), 0),
                           std::span<double>(coupling.data(), 0));
    }
    {
        Golden no_atom = golden;
        no_atom.natom = 0;
        no_atom.atom_positions.clear();
        Scratch empty(3, golden.number_of_projectors, golden.nmesh);
        const std::vector<double> vectors(9, 0.1);
        adm::Buffer<Complex> none(0);
        adm::Buffer<double> coupling(0);
        factorization_call(no_atom, std::span<const double>(vectors.data(), vectors.size()), empty,
                           std::span<Complex>(none.data(), 0),
                           std::span<double>(coupling.data(), 0));
    }
}

// --- 无通信的旁证：基准文件内容与 rank 数无关（各 rank 独立建自己 k 球的 P/C）---------------
TEST(KbTest, GoldenIsRankIndependent) {
    const adm::CommunicationDomain cd;
    if (cd.size() == 1) {
        GTEST_SKIP() << "单 rank 下没有可对照的另一份基准文件";
    }
    Golden single;
    Golden multiple;
    const std::string single_path = golden_path("si_diamond", 1);
    const std::string multiple_path = golden_path("si_diamond", cd.size());
    ASSERT_TRUE(load_golden(single_path, single)) << "基准文件缺失：" << single_path;
    ASSERT_TRUE(load_golden(multiple_path, multiple)) << "基准文件缺失：" << multiple_path;
    ASSERT_EQ(single.wavevectors.size(), multiple.wavevectors.size());
    for (std::size_t index = 0; index < single.wavevectors.size(); ++index) {
        EXPECT_EQ(single.wavevectors[index].projectors, multiple.wavevectors[index].projectors);
        EXPECT_EQ(single.wavevectors[index].channel_coupling,
                  multiple.wavevectors[index].channel_coupling);
        EXPECT_EQ(single.wavevectors[index].g_shifted, multiple.wavevectors[index].g_shifted);
    }
    EXPECT_EQ(single.beta_radial, multiple.beta_radial);
}

} // namespace
