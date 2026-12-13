#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/hpsi.h"
#include "adm/scf/forces.h"
#include "adm/scf/kb.h"

#include "allocation_probe.h"
#include "tolerance_mode.h"

// C++ KB 非局域力（wave-3/16a-4）：镜像 Python `adm.scf.forces.calc_force_nonlocal`
// （解析相位导数 A/u 二次型，复用 calc_kb_factorization 的 P/C）。硬门：
//  1. force_nonlocal 对 golden（Python 值，生成时已用冻结场中心差分交叉校验）；
//  2. **冻结场 FD 自洽（北极星）**：力 vs 测试侧 (1/Ω)Σ_k w_k Σ_n f_nk·becp†C·becp 的
//     中心差分（ψ/f 冻结，P 随 R 变），纯 h² ratio ≈ 4；钉死相位导数 / u 的 i / (G+k) /
//     两项二次型 / f_nk 只乘一次 / 1/Ω / w_k；
//  3. 投影子一致性：内核的 P 逐位等于 calc_kb_factorization 的输出，A = P†ψ 逐带等于
//     hpsi_kb 的 becp（同一约定）；u = i·Σ(G+k)conj(P)ψ 全 G 球逐元素对照（q 取 G+k 而非 G
//     只能在这里钉死：C 对角时 u 的 δq = −k 项在力上恰好对消），且不同原子的 A 不同
//     （禁 S(G)S*(G') 的秩 1 坍缩）；
//  4. 抗变异（实质化）：u 漏 i / conj 错 / f_nk² / 漏 1/Ω / 漏第二项 / 漏 w_k / 跨原子 D_ij /
//     秩 1 坍缩 / 漏 allreduce → 显著偏离；
//  5. G+k = 0 行 l ≥ 1 的 P 列精确 0（继承 kb.h）；
//  6. 守卫 / 退化（形状/非有限 → 状态码；空 k / 空 G / 单原子不崩且有限）；
//  7. 零热路径分配 + scratch 复用脏值逐位 + 尾部哨兵 + 禁 ng×ng（大 ng 探针）。
//
// golden 用例：Si 金刚石（Γ+一般 k、分数占据）/ **真实全 H.LDA（l = 0,0,1，同一 l 两个投影子，
// 每原子 rank 5）** / 三斜三原子 / 单原子原点 / G+k=0 行（见 tests/data/kb_force/README.md）。
// 同 l 多投影子由共享 `kb_column_rank`（含 channel_projectors 因子）正确记账，守卫用例钉死其被
// **接受**，另有多投影子 C 块的 2×2 D_ij 检查。

namespace {

using Complex = std::complex<double>;

// 力 vs golden（绝对，Hartree/Bohr）：真实 Si/H/三斜实测偏离 ~1e-16，容差取卡片硬门的 1e-11，
// 比底噪宽约 4 个数量级，同时任何 O(1e-6) 以上的真错都会立刻报警。
constexpr double GOLDEN_FORCE_TOL = 1e-11;
// 抗变异 / 缺归约 / u 取 G 的判据全部是**相对量**（偏离 / 该用例力或 u 的量级），
// 与用例的绝对力量级无关。实测真错项的相对偏离都 ≫ 1e-3（见两处测试的实测记录）。
constexpr double MUTATION_RELATIVE_GAP = 1e-3;
constexpr double REDUCTION_RELATIVE_GAP = 1e-3;
constexpr double GRADIENT_RELATIVE_GAP = 1e-3;
// 「同一个量的两条独立求值路径」判据（内核 A vs hpsi_kb 的 becp、内核 u vs 测试侧重构、
// 测试侧代数重建内核力、以及代数恒等变异的零偏离）：按被判定量量级归一
// （allowance = tol·max(1, |参考量|)，与 potential_grid_test 的 house norm 同形），
// 并接 serial/MPI 分档（ADR-0050 A1.1②）：
//   serial 档两条路径的求和序都在同一进程里写死 ⇒ 只剩舍入；
//   MPI 档还要吸收 allreduce 归约树重排带来的部分和差异。
// 实测（GCC 14，单线程 BLAS）：|ΔA|/max|A| = 0（P=1/2/4 全 0，max|A| = 8.13）、
// |Δu|/max|u| = 0 / 6.2e-16 / 1.1e-15（P=1/2/4，max|u| = 11.8）、
// 重建与恒等变异的 |ΔF| ≤ 6.9e-17（max|F| = 0.13~0.23）。选档留 1e2~1e3 倍裕度。
constexpr double CROSS_PATH_SERIAL_TOL = 1e-13;
constexpr double CROSS_PATH_MPI_TOL = 1e-11;
// 冻结场 FD 的纯 h² 判据（步长减半偏差应≈降为 1/4）与两个绝对上界。
constexpr double FINITE_DIFFERENCE_RATIO_LOW = 3.5;
constexpr double FINITE_DIFFERENCE_RATIO_HIGH = 4.5;
constexpr double FINITE_DIFFERENCE_COARSE_TOL = 1e-3;
constexpr double FINITE_DIFFERENCE_TIGHT_TOL = 1e-9;
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
constexpr double SENTINEL = -12345.5;
// --- golden（tools/gen_kb_force_golden.py 生成；文件自带全部输入）---------------------------
struct KEntry {
    std::string label;
    std::size_t ng = 0;
    std::size_t nband = 0;
    std::vector<double> occupations;
    std::vector<double> g_shifted;
    std::vector<Complex> wfc_bands;
};

struct KbForceGolden {
    std::string name;
    std::size_t nproj = 0;
    std::size_t nmesh = 0;
    std::size_t natom = 0;
    std::size_t nk = 0;
    std::size_t rank = 0;
    double volume = 0.0;
    std::vector<int> angular_momenta;
    std::vector<double> grid_radius;
    std::vector<double> grid_weights;
    std::vector<double> beta_radial;
    std::vector<double> projector_coupling;
    std::vector<double> atom_positions;
    std::vector<double> kweights;
    std::vector<double> k_cart;
    std::vector<KEntry> entries;
    std::vector<double> force_nonlocal;
    std::vector<double> force_nonlocal_finite_difference;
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

private:
    const std::vector<std::string>& tokens_;
    std::size_t cursor_ = 0;
};

void load_vector(TokenStream& input, std::vector<double>& values) {
    const std::size_t count = input.next_size();
    values.resize(count);
    for (double& value : values) {
        value = input.next_double();
    }
}

void load_int_vector(TokenStream& input, std::vector<int>& values) {
    const std::size_t count = input.next_size();
    values.resize(count);
    for (int& value : values) {
        value = static_cast<int>(input.next_size());
    }
}

//: complex 以交错的 `re im` 落盘；token 计数是 double 个数（2·size）。
void load_complex_vector(TokenStream& input, std::vector<Complex>& values) {
    const std::size_t count = input.next_size();
    values.resize(count / 2);
    for (Complex& value : values) {
        const double real_part = input.next_double();
        const double imaginary_part = input.next_double();
        value = Complex(real_part, imaginary_part);
    }
}

bool load_golden(const std::string& path, KbForceGolden& golden) {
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
        } else if (key == "nproj") {
            golden.nproj = input.next_size();
        } else if (key == "nmesh") {
            golden.nmesh = input.next_size();
        } else if (key == "natom") {
            golden.natom = input.next_size();
        } else if (key == "nk") {
            golden.nk = input.next_size();
        } else if (key == "rank") {
            golden.rank = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "angular_momenta") {
            load_int_vector(input, golden.angular_momenta);
        } else if (key == "grid_radius") {
            load_vector(input, golden.grid_radius);
        } else if (key == "grid_weights") {
            load_vector(input, golden.grid_weights);
        } else if (key == "beta_radial") {
            load_vector(input, golden.beta_radial);
        } else if (key == "projector_coupling") {
            load_vector(input, golden.projector_coupling);
        } else if (key == "atom_positions") {
            load_vector(input, golden.atom_positions);
        } else if (key == "kweights") {
            load_vector(input, golden.kweights);
        } else if (key == "k_cart") {
            load_vector(input, golden.k_cart);
        } else if (key == "wavevector") {
            KEntry entry;
            entry.label = input.next();
            golden.entries.push_back(entry);
        } else if (key == "ng") {
            golden.entries.back().ng = input.next_size();
        } else if (key == "nband") {
            golden.entries.back().nband = input.next_size();
        } else if (key == "occupations") {
            load_vector(input, golden.entries.back().occupations);
        } else if (key == "g_shifted") {
            load_vector(input, golden.entries.back().g_shifted);
        } else if (key == "wfc_bands") {
            load_complex_vector(input, golden.entries.back().wfc_bands);
        } else if (key == "force_nonlocal") {
            load_vector(input, golden.force_nonlocal);
        } else if (key == "force_nonlocal_finite_difference") {
            load_vector(input, golden.force_nonlocal_finite_difference);
        } else {
            return false;
        }
    }
    const std::size_t fields = golden.natom * 3;
    if (golden.entries.size() != golden.nk || golden.kweights.size() != golden.nk ||
        golden.k_cart.size() != 3 * golden.nk || golden.atom_positions.size() != fields ||
        golden.force_nonlocal.size() != fields ||
        golden.force_nonlocal_finite_difference.size() != fields ||
        golden.grid_radius.size() != golden.nmesh || golden.grid_weights.size() != golden.nmesh ||
        golden.beta_radial.size() != golden.nproj * golden.nmesh ||
        golden.projector_coupling.size() != golden.nproj * golden.nproj ||
        golden.angular_momenta.size() != golden.nproj) {
        return false;
    }
    for (const KEntry& entry : golden.entries) {
        if (entry.occupations.size() != entry.nband || entry.g_shifted.size() != 3 * entry.ng ||
            entry.wfc_bands.size() != entry.nband * entry.ng) {
            return false;
        }
    }
    return true;
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/kb_force/" + name + ".txt";
}

// --- 列序 (l, m, atom, projector) 的走查工具（与 calc_kb_factorization 同序）---------------
struct ColumnLayout {
    std::vector<std::size_t> atom_of_column;
    std::vector<std::size_t> projector_of_column; // 全局投影子下标（同 (l, atom) 内的局部序）
    std::vector<int> angular_momentum_of_column;
    std::vector<int> magnetic_of_column;
};

int maximum_angular_momentum(const std::vector<int>& angular_momenta) {
    int maximum = -1;
    for (const int value : angular_momenta) {
        maximum = value > maximum ? value : maximum;
    }
    return maximum;
}

std::size_t channel_projectors(const std::vector<int>& angular_momenta, int angular_momentum) {
    std::size_t count = 0;
    for (const int value : angular_momenta) {
        count += value == angular_momentum ? 1U : 0U;
    }
    return count;
}

ColumnLayout build_layout(const std::vector<int>& angular_momenta, std::size_t natom) {
    ColumnLayout layout;
    const int maximum = maximum_angular_momentum(angular_momenta);
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        const std::size_t projectors = channel_projectors(angular_momenta, angular_momentum);
        if (projectors == 0) {
            continue;
        }
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            for (std::size_t atom = 0; atom < natom; ++atom) {
                for (std::size_t projector = 0; projector < projectors; ++projector) {
                    std::size_t global = 0;
                    std::size_t projector_counter = 0;
                    for (std::size_t index = 0; index < angular_momenta.size(); ++index) {
                        if (angular_momenta[index] == angular_momentum) {
                            if (projector_counter == projector) {
                                global = index;
                                break;
                            }
                            ++projector_counter;
                        }
                    }
                    layout.atom_of_column.push_back(atom);
                    layout.projector_of_column.push_back(global);
                    layout.angular_momentum_of_column.push_back(angular_momentum);
                    layout.magnetic_of_column.push_back(magnetic);
                }
            }
        }
    }
    return layout;
}

// --- 本 rank 的 G 侧局部输入（G+k 行与波函数列按 block_slice 切；占据/kweights/位置是全局量）---
struct LocalKb {
    std::vector<std::vector<double>> g_shifted;
    std::vector<std::vector<Complex>> wfc_bands;
    std::vector<std::span<const double>> g_shifted_spans;
    std::vector<std::span<const double>> occupation_spans;
    std::vector<std::span<const Complex>> wfc_spans;
    std::size_t max_ng = 0;
    std::size_t max_nband = 0;
};

std::size_t slice_start(std::size_t total, std::size_t rank, std::size_t size) {
    return total * rank / size;
}

LocalKb make_local(const KbForceGolden& golden, const adm::CommunicationDomain& cd) {
    LocalKb local;
    const std::size_t rank = static_cast<std::size_t>(cd.rank());
    const std::size_t size = static_cast<std::size_t>(cd.size());
    local.g_shifted.resize(golden.nk);
    local.wfc_bands.resize(golden.nk);
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        const KEntry& entry = golden.entries[ik];
        const std::size_t start = slice_start(entry.ng, rank, size);
        const std::size_t count = slice_start(entry.ng, rank + 1, size) - start;
        local.g_shifted[ik].assign(entry.g_shifted.begin() + static_cast<std::ptrdiff_t>(3 * start),
                                   entry.g_shifted.begin() +
                                       static_cast<std::ptrdiff_t>(3 * (start + count)));
        local.wfc_bands[ik].resize(entry.nband * count);
        for (std::size_t band = 0; band < entry.nband; ++band) {
            for (std::size_t ig = 0; ig < count; ++ig) {
                local.wfc_bands[ik][band * count + ig] =
                    entry.wfc_bands[band * entry.ng + start + ig];
            }
        }
        local.max_ng = std::max(local.max_ng, count);
        local.max_nband = std::max(local.max_nband, entry.nband);
    }
    local.g_shifted_spans.reserve(golden.nk);
    local.occupation_spans.reserve(golden.nk);
    local.wfc_spans.reserve(golden.nk);
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        local.g_shifted_spans.emplace_back(local.g_shifted[ik]);
        local.occupation_spans.emplace_back(golden.entries[ik].occupations);
        local.wfc_spans.emplace_back(local.wfc_bands[ik]);
    }
    return local;
}

//: 调用方预分配、跨 k 复用的全部 scratch（含 calc_kb_factorization 的同名缓冲）。
struct KbScratch {
    std::vector<double> g_norm;
    std::vector<double> unit_vectors;
    std::vector<double> integrand;
    std::vector<double> radial_fourier;
    std::vector<double> channel_fourier;
    std::vector<Complex> atom_phase;
    std::vector<Complex> projectors;
    std::vector<double> channel_coupling;
    std::vector<Complex> projection_local;
    std::vector<Complex> projection;
    std::vector<Complex> gradient_local;
    std::vector<Complex> gradient;

    void resize(const KbForceGolden& golden, const LocalKb& local, double fill = 0.0) {
        const Complex complex_fill(fill, fill);
        g_norm.assign(local.max_ng, fill);
        unit_vectors.assign(3 * local.max_ng, fill);
        integrand.assign(golden.nmesh, fill);
        radial_fourier.assign(golden.nproj * local.max_ng, fill);
        channel_fourier.assign(golden.nproj * local.max_ng, fill);
        atom_phase.assign(local.max_ng, complex_fill);
        projectors.assign(local.max_ng * golden.rank, complex_fill);
        channel_coupling.assign(golden.rank * golden.rank, fill);
        projection_local.assign(golden.rank * local.max_nband, complex_fill);
        projection.assign(golden.rank * local.max_nband, complex_fill);
        gradient_local.assign(3 * golden.rank * local.max_nband, complex_fill);
        gradient.assign(3 * golden.rank * local.max_nband, complex_fill);
    }
};

adm::NonlocalForceStatus call_kernel(const adm::CommunicationDomain& cd,
                                     const KbForceGolden& golden, const LocalKb& local,
                                     std::span<const double> atom_positions, KbScratch& scratch,
                                     std::span<double> force_result) {
    return adm::calc_force_nonlocal(
        cd, golden.beta_radial, golden.angular_momenta, golden.projector_coupling, atom_positions,
        golden.grid_radius, golden.grid_weights, golden.volume, local.wfc_spans,
        local.occupation_spans, local.g_shifted_spans, golden.kweights, scratch.g_norm,
        scratch.unit_vectors, scratch.integrand, scratch.radial_fourier, scratch.channel_fourier,
        scratch.atom_phase, scratch.projectors, scratch.channel_coupling, scratch.projection_local,
        scratch.projection, scratch.gradient_local, scratch.gradient, force_result);
}

double max_component(const std::vector<double>& values) {
    double maximum = 0.0;
    for (const double value : values) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

double max_difference(const std::vector<double>& left, const std::vector<double>& right) {
    double maximum = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        maximum = std::max(maximum, std::abs(left[index] - right[index]));
    }
    return maximum;
}

// --- 临时诊断（ADR-0050 A1.8③）：根因查明后必须移除 -----------------------------------------
// 为什么：GCC 15/resolute 面上 kb_force 的 O(1) 错值本机复现不了（卡 23k-e §7.2 F1-F6：
// 本机逐位相等、CI 侧 |ref| 本身就不同 ⇒ 分歧在输入侧），只能靠「CI 指纹 vs 本机指纹」同口径
// 对账，判断分歧落在 **golden 加载 / factorization / kernel** 哪一段。
//
// 门控：仅当环境变量 ADM_TEST_DIAG_FINGERPRINT 非空时打印，默认静默 ⇒ 本机门与既有 CI 档
// （noble 三档、三轨）的输出逐字不变。该 env 只由 ci.yml 的 GCC 15 观察档注入。
//
// checksum 刻意用「逐元素绝对值求和 + 逐元素实部求和 + 逐元素虚部求和」的**固定求和序**：
// 跨机可对账的前提是同一个确定的标量，禁哈希（容器/随机序不可比）。
struct ComplexChecksum {
    double magnitude_sum = 0.0;
    double real_sum = 0.0;
    double imaginary_sum = 0.0;
};

ComplexChecksum complex_checksum(std::span<const Complex> values) {
    ComplexChecksum checksum;
    for (const Complex& value : values) {
        checksum.magnitude_sum += std::abs(value);
        checksum.real_sum += value.real();
        checksum.imaginary_sum += value.imag();
    }
    return checksum;
}

bool fingerprint_enabled() {
    const char* value = std::getenv("ADM_TEST_DIAG_FINGERPRINT");
    return value != nullptr && value[0] != '\0';
}

// 打印该结构实例的输入侧指纹（含 kernel 落盘的 gradient）。full_ng 口径与 (b2) 一致：
// factorization 在全 G 球上重建一次 P（纯局部计算，不做归约），故各 rank 打印的 P 指纹应相同，
// 而 gradient 指纹按 rank 分块不同 ⇒ 两者一起看即可区分「全局输入不同」与「本 rank 分块不同」。
void print_input_fingerprint(const adm::CommunicationDomain& cd, const KbForceGolden& golden,
                             std::size_t ik, const KbScratch& scratch) {
    if (!fingerprint_enabled()) {
        return;
    }
    const KEntry& entry = golden.entries[ik];
    const std::size_t full_ng = entry.g_shifted.size() / 3;
    std::vector<Complex> full_projectors(full_ng * golden.rank, Complex(0.0, 0.0));
    std::vector<double> full_coupling(golden.rank * golden.rank, 0.0);
    {
        std::vector<double> full_g_norm(full_ng, 0.0);
        std::vector<double> full_unit(3 * full_ng, 0.0);
        std::vector<double> full_integrand(golden.nmesh, 0.0);
        std::vector<double> full_radial(golden.nproj * full_ng, 0.0);
        std::vector<double> full_channel(golden.nproj * full_ng, 0.0);
        std::vector<Complex> full_phase(full_ng, Complex(0.0, 0.0));
        adm::calc_kb_factorization(golden.beta_radial, golden.angular_momenta,
                                   golden.projector_coupling, golden.atom_positions,
                                   entry.g_shifted, golden.grid_radius, golden.grid_weights,
                                   full_g_norm, full_unit, full_integrand, full_radial,
                                   full_channel, full_phase, full_projectors, full_coupling);
    }
    const ComplexChecksum projector_checksum = complex_checksum(full_projectors);
    const ComplexChecksum wfc_checksum = complex_checksum(entry.wfc_bands);
    const ComplexChecksum gradient_checksum = complex_checksum(scratch.gradient);

    const std::streamsize previous_precision = std::cout.precision(17);
    std::cout << "[fingerprint] case=" << golden.name << " proc=" << cd.rank() << "/" << cd.size()
              << " golden.rank=" << golden.rank << " entry.nband=" << entry.nband
              << " full_ng=" << full_ng << " golden.nmesh=" << golden.nmesh
              << " golden.nproj=" << golden.nproj << " k_cart=(" << golden.k_cart[3 * ik] << ","
              << golden.k_cart[3 * ik + 1] << "," << golden.k_cart[3 * ik + 2] << ")"
              << " projectors=|z|" << projector_checksum.magnitude_sum
              << " re=" << projector_checksum.real_sum << " im=" << projector_checksum.imaginary_sum
              << " wfc=|z|" << wfc_checksum.magnitude_sum << " re=" << wfc_checksum.real_sum
              << " im=" << wfc_checksum.imaginary_sum << " gradient=|z|"
              << gradient_checksum.magnitude_sum << " re=" << gradient_checksum.real_sum
              << " im=" << gradient_checksum.imaginary_sum << std::endl;
    std::cout.precision(previous_precision);
}

// --- 测试侧独立能量：E_nl = Σ_k w_k Σ_n f_nk·(1/Ω)·becp†C·becp（P 由 calc_kb_factorization 建，
//     ψ/f 冻结，只有 P 的相位随 positions 变）----------------------------------------------
double frozen_energy(const adm::CommunicationDomain& cd, const KbForceGolden& golden,
                     const LocalKb& local, const std::vector<double>& positions,
                     KbScratch& scratch) {
    double total = 0.0;
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        const std::size_t ng = local.g_shifted[ik].size() / 3;
        const std::size_t nband = golden.entries[ik].nband;
        adm::calc_kb_factorization(
            golden.beta_radial, golden.angular_momenta, golden.projector_coupling, positions,
            local.g_shifted[ik], golden.grid_radius, golden.grid_weights,
            std::span<double>(scratch.g_norm.data(), ng),
            std::span<double>(scratch.unit_vectors.data(), 3 * ng),
            std::span<double>(scratch.integrand.data(), golden.nmesh),
            std::span<double>(scratch.radial_fourier.data(), golden.nproj * ng),
            std::span<double>(scratch.channel_fourier.data(), golden.nproj * ng),
            std::span<Complex>(scratch.atom_phase.data(), ng),
            std::span<Complex>(scratch.projectors.data(), ng * golden.rank),
            std::span<double>(scratch.channel_coupling.data(), golden.rank * golden.rank));
        const std::size_t entries = golden.rank * nband;
        std::fill_n(scratch.projection_local.data(), entries, Complex(0.0, 0.0));
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const Complex* row = scratch.projectors.data() + ig * golden.rank;
            for (std::size_t source = 0; source < golden.rank; ++source) {
                const Complex conjugate = std::conj(row[source]);
                for (std::size_t band = 0; band < nband; ++band) {
                    scratch.projection_local[source * nband + band] +=
                        conjugate * local.wfc_bands[ik][band * ng + ig];
                }
            }
        }
        adm::allreduce(cd, scratch.projection_local.data(), scratch.projection.data(), entries);
        double weighted = 0.0;
        for (std::size_t band = 0; band < nband; ++band) {
            const double occupation = golden.entries[ik].occupations[band];
            if (occupation == 0.0) {
                continue;
            }
            double band_energy = 0.0;
            for (std::size_t row = 0; row < golden.rank; ++row) {
                for (std::size_t column = 0; column < golden.rank; ++column) {
                    band_energy += scratch.channel_coupling[row * golden.rank + column] *
                                   std::real(std::conj(scratch.projection[row * nband + band]) *
                                             scratch.projection[column * nband + band]);
                }
            }
            weighted += occupation * band_energy;
        }
        total += golden.kweights[ik] * weighted;
    }
    return total / golden.volume;
}

std::vector<double> frozen_finite_difference(const adm::CommunicationDomain& cd,
                                             const KbForceGolden& golden, const LocalKb& local,
                                             const std::vector<double>& positions,
                                             KbScratch& scratch, double step) {
    std::vector<double> fd(golden.natom * 3, 0.0);
    for (std::size_t atom = 0; atom < golden.natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            std::vector<double> plus = positions;
            std::vector<double> minus = positions;
            plus[atom * 3 + coordinate] += step;
            minus[atom * 3 + coordinate] -= step;
            fd[atom * 3 + coordinate] = -(frozen_energy(cd, golden, local, plus, scratch) -
                                          frozen_energy(cd, golden, local, minus, scratch)) /
                                        (2.0 * step);
        }
    }
    return fd;
}

std::vector<double> kernel_force(const adm::CommunicationDomain& cd, const KbForceGolden& golden,
                                 const LocalKb& local, KbScratch& scratch) {
    std::vector<double> force(golden.natom * 3, 0.0);
    EXPECT_EQ(call_kernel(cd, golden, local, golden.atom_positions, scratch, force),
              adm::NonlocalForceStatus::OK)
        << golden.name;
    return force;
}

// --- 硬门 1：对 golden（P = 1/2/4 块切分）---------------------------------------------------
class KbForceGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(KbForceGoldenTest, MatchesPythonForceNonlocal) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    const LocalKb local = make_local(golden, cd);
    KbScratch scratch;
    scratch.resize(golden, local);

    const std::vector<double> force = kernel_force(cd, golden, local, scratch);
    EXPECT_NEAR(max_difference(force, golden.force_nonlocal), 0.0, GOLDEN_FORCE_TOL)
        << name << "：calc_force_nonlocal vs golden";
    for (const double value : force) {
        EXPECT_TRUE(std::isfinite(value)) << name;
    }
    EXPECT_GT(max_component(golden.force_nonlocal), 1e-3)
        << name << "：golden 力量级过小，硬门无分辨力";
}

INSTANTIATE_TEST_SUITE_P(Golden, KbForceGoldenTest,
                         ::testing::Values("si_diamond", "h_multi_projector",
                                           "triclinic_multi_atom", "single_atom_origin",
                                           "g_shifted_zero"));

// --- 硬门 2：冻结场 FD 自洽（北极星：纯 h² ratio ≈ 4）---------------------------------------
class KbForceFiniteDifferenceTest : public ::testing::TestWithParam<const char*> {};

TEST_P(KbForceFiniteDifferenceTest, MatchesFrozenEnergyWithQuadraticScaling) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
    const LocalKb local = make_local(golden, cd);
    KbScratch scratch;
    scratch.resize(golden, local);
    const std::vector<double> force = kernel_force(cd, golden, local, scratch);

    const double coarse = max_difference(
        force, frozen_finite_difference(cd, golden, local, golden.atom_positions, scratch, 1e-3));
    const double half = max_difference(
        force, frozen_finite_difference(cd, golden, local, golden.atom_positions, scratch, 5e-4));
    const double tight = max_difference(
        force, frozen_finite_difference(cd, golden, local, golden.atom_positions, scratch, 1e-5));
    const double ratio = coarse / half;
    // 中心差分的截断误差 ~ h²：步长减半，偏差应≈降为 1/4（纯 h² ratio≈4，窗口 3.5–4.5）。
    EXPECT_GT(ratio, FINITE_DIFFERENCE_RATIO_LOW)
        << name << " FD ratio 太小（非 h²）：实测 " << ratio;
    EXPECT_LT(ratio, FINITE_DIFFERENCE_RATIO_HIGH)
        << name << " FD ratio 太大（非 h²）：实测 " << ratio;
    EXPECT_LT(coarse, FINITE_DIFFERENCE_COARSE_TOL) << name << "：h=1e-3 偏差过大；实测 " << coarse;
    // h=1e-5 时截断误差已被舍入底噪盖住：实测 ≤3.2e-11，取 1e-9 作其上界（~30 倍余量），
    // 而 O(1) 的相位/符号/漏项错远在此界之上。
    EXPECT_LT(tight, FINITE_DIFFERENCE_TIGHT_TOL)
        << name << "：h=1e-5 绝对偏差应远小于容差；实测 " << tight;

    // 与生成器落盘的 FD 证据一致（跨语言交叉校验，同一 h = 1e-5）。
    EXPECT_LT(max_difference(
                  frozen_finite_difference(cd, golden, local, golden.atom_positions, scratch, 1e-5),
                  golden.force_nonlocal_finite_difference),
              1e-9)
        << name;
}

INSTANTIATE_TEST_SUITE_P(FiniteDifference, KbForceFiniteDifferenceTest,
                         ::testing::Values("si_diamond", "h_multi_projector",
                                           "triclinic_multi_atom", "single_atom_origin",
                                           "g_shifted_zero"));

// --- 硬门 3：投影子 / A 与既有内核逐位一致（禁秩 1 坍缩）------------------------------------
TEST(KbForceProjectorConsistencyTest, ProjectorsMatchFactorizationAndBecp) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_multi_atom"), golden));
    LocalKb local = make_local(golden, cd);
    KbScratch scratch;
    scratch.resize(golden, local);
    const std::vector<double> force = kernel_force(cd, golden, local, scratch);
    ASSERT_EQ(force.size(), golden.natom * 3);
    // 临时诊断（ADR-0050 A1.8③）：根因查明后必须移除——env 门控打印输入指纹（默认不打印）。
    print_input_fingerprint(cd, golden, 0, scratch);

    const KEntry& entry = golden.entries[0];
    const std::size_t ng = local.g_shifted[0].size() / 3;
    const std::size_t nband = entry.nband;

    // (a) 内核消费的 P 逐位等于 calc_kb_factorization 在同样位置上的输出（同一列序）。
    std::vector<Complex> reference(ng * golden.rank, Complex(0.0, 0.0));
    std::vector<double> reference_coupling(golden.rank * golden.rank, 0.0);
    std::vector<double> g_norm(ng, 0.0);
    std::vector<double> unit_vectors(3 * ng, 0.0);
    std::vector<double> integrand(golden.nmesh, 0.0);
    std::vector<double> radial_fourier(golden.nproj * ng, 0.0);
    std::vector<double> channel_fourier(golden.nproj * ng, 0.0);
    std::vector<Complex> atom_phase(ng, Complex(0.0, 0.0));
    adm::calc_kb_factorization(golden.beta_radial, golden.angular_momenta,
                               golden.projector_coupling, golden.atom_positions, local.g_shifted[0],
                               golden.grid_radius, golden.grid_weights, g_norm, unit_vectors,
                               integrand, radial_fourier, channel_fourier, atom_phase, reference,
                               reference_coupling);
    for (std::size_t index = 0; index < ng * golden.rank; ++index) {
        EXPECT_EQ(scratch.projectors[index], reference[index])
            << "内核 P 与 calc_kb_factorization 不一致 index=" << index;
    }
    for (std::size_t index = 0; index < golden.rank * golden.rank; ++index) {
        EXPECT_EQ(scratch.channel_coupling[index], reference_coupling[index]) << index;
    }

    // (b) A = P†ψ 逐带等于 hpsi_kb 的 becp（becp 是全 G 归约后的全局量，逐带一次调用）。
    std::vector<Complex> kb_result(ng, Complex(0.0, 0.0));
    std::vector<Complex> kb_overlap(golden.rank, Complex(0.0, 0.0));
    std::vector<Complex> kb_projected(golden.rank, Complex(0.0, 0.0));
    // 判据按 |A| 量级归一 + 分档：A 是跨 rank 全归约后的全局量，MPI 档须吸收归约序（见常量注释）。
    const double overlap_tol = adm_test::select_tol(CROSS_PATH_SERIAL_TOL, CROSS_PATH_MPI_TOL);
    for (std::size_t band = 0; band < nband; ++band) {
        std::fill(kb_result.begin(), kb_result.end(), Complex(0.0, 0.0));
        std::span<const Complex> coefficients(local.wfc_bands[0].data() + band * ng, ng);
        adm::hpsi_kb(
            cd, coefficients, 1,
            std::span<const Complex>(scratch.projectors.data(), ng * golden.rank), golden.rank,
            std::span<const double>(scratch.channel_coupling.data(), golden.rank * golden.rank),
            golden.volume, kb_result, kb_overlap, kb_projected);
        for (std::size_t column = 0; column < golden.rank; ++column) {
            const Complex reference_value = scratch.projection[column * nband + band];
            EXPECT_LT(std::abs(kb_overlap[column] - reference_value),
                      overlap_tol * std::max(1.0, std::abs(reference_value)))
                << "A 与 hpsi_kb 的 becp 不一致 band=" << band << " column=" << column;
        }
    }

    // (b2) u = i·Σ_G (G+k)·conj(P)ψ 的**逐元素**对照（全 G 球独立重建）。(G+k) 与 G 的差别在
    //      A 上不可见、在力上也可能对消（C 对角时 Re[conj(i·δq·A)A + conj(A)·i·δq·A] ≡ 0），
    //      故这里直接在 u 上钉死 q = G+k（而不是 G）。
    const std::size_t full_ng = entry.g_shifted.size() / 3; // P=1 时等于 ng，P≥2 时更大
    std::vector<Complex> full_projectors(full_ng * golden.rank, Complex(0.0, 0.0));
    std::vector<double> full_coupling(golden.rank * golden.rank, 0.0);
    {
        std::vector<double> full_g_norm(full_ng, 0.0);
        std::vector<double> full_unit(3 * full_ng, 0.0);
        std::vector<double> full_integrand(golden.nmesh, 0.0);
        std::vector<double> full_radial(golden.nproj * full_ng, 0.0);
        std::vector<double> full_channel(golden.nproj * full_ng, 0.0);
        std::vector<Complex> full_phase(full_ng, Complex(0.0, 0.0));
        adm::calc_kb_factorization(golden.beta_radial, golden.angular_momenta,
                                   golden.projector_coupling, golden.atom_positions,
                                   entry.g_shifted, golden.grid_radius, golden.grid_weights,
                                   full_g_norm, full_unit, full_integrand, full_radial,
                                   full_channel, full_phase, full_projectors, full_coupling);
    }
    std::vector<Complex> reference_u(3 * golden.rank * nband, Complex(0.0, 0.0));
    std::vector<Complex> reference_u_with_g(3 * golden.rank * nband, Complex(0.0, 0.0));
    for (std::size_t ig = 0; ig < full_ng; ++ig) {
        const double* shifted = entry.g_shifted.data() + ig * 3;
        for (std::size_t column = 0; column < golden.rank; ++column) {
            const Complex conjugate = std::conj(full_projectors[ig * golden.rank + column]);
            for (std::size_t band = 0; band < nband; ++band) {
                const Complex coefficient = conjugate * entry.wfc_bands[band * full_ng + ig];
                for (std::size_t component = 0; component < 3; ++component) {
                    reference_u[(column * nband + band) * 3 + component] +=
                        coefficient * shifted[component];
                    reference_u_with_g[(column * nband + band) * 3 + component] +=
                        coefficient * (shifted[component] - golden.k_cart[0 * 3 + component]);
                }
            }
        }
    }
    const Complex imaginary(0.0, 1.0);
    for (std::size_t index = 0; index < 3 * golden.rank * nband; ++index) {
        reference_u[index] *= imaginary;
        reference_u_with_g[index] *= imaginary;
    }
    double u_gap = 0.0;
    double u_scale = 0.0;
    // u 的量级 O(10)（本用例 max|u| = 11.8）：旧判据 1e-12 绝对 = 8e-14 相对，
    // 跨 rank 归约下不可达 ⇒ 改按 |u| 量级归一 + 分档（同 A 的判据）。
    const double gradient_tol = adm_test::select_tol(CROSS_PATH_SERIAL_TOL, CROSS_PATH_MPI_TOL);
    for (std::size_t index = 0; index < 3 * golden.rank * nband; ++index) {
        EXPECT_LT(std::abs(reference_u[index] - scratch.gradient[index]),
                  gradient_tol * std::max(1.0, std::abs(reference_u[index])))
            << "u 与 i·Σ(G+k)conj(P)ψ 不一致 index=" << index;
        u_gap = std::max(u_gap, std::abs(reference_u_with_g[index] - scratch.gradient[index]));
        u_scale = std::max(u_scale, std::abs(reference_u[index]));
    }
    // q 取 G 而非 G+k 只在 u 上可见（力级因 C 对角而恰好对消，见抗变异测试的恒等断言），
    // 故这里按 u 的量级做相对判据：本用例实测 u_gap=3.33、max|u|=11.8（比值 0.28），
    // 1e-3 的相对界（≈0.012）是该偏离的 1/282，仍稳稳抓住 q 取错的 O(1) 偏离。
    EXPECT_GT(u_gap, GRADIENT_RELATIVE_GAP * std::max(u_scale, 1e-12))
        << "u 用 G 与用 G+k 差别过小，抓不到 q 取错（该用例 k ≠ 0）；实测 u_gap=" << u_gap
        << " u_scale=" << u_scale;

    // (c) 禁秩 1 坍缩：同一投影子不同原子的 A 必须不同（S(G)S*(G') 坍缩会让它们相等）。
    const ColumnLayout layout = build_layout(golden.angular_momenta, golden.natom);
    double gap = 0.0;
    for (std::size_t first = 0; first < golden.rank; ++first) {
        for (std::size_t second = 0; second < golden.rank; ++second) {
            if (layout.atom_of_column[first] == 0 && layout.atom_of_column[second] != 0 &&
                layout.projector_of_column[first] == layout.projector_of_column[second]) {
                for (std::size_t band = 0; band < nband; ++band) {
                    gap = std::max(gap, std::abs(scratch.projection[first * nband + band] -
                                                 scratch.projection[second * nband + band]));
                }
            }
        }
    }
    EXPECT_GT(gap, 1e-3) << "不同原子的投影系数几乎相同 ⇒ 疑似秩 1 坍缩（S(G)S*(G')）";
}

// --- 硬门 3b：同一 l 的多投影子 C 块（真实 H.LDA l = 0,0,1 ⇒ l=0 通道 2×2 D_ij）------------
TEST(KbForceMultiProjectorTest, SameChannelCouplingBlockIsTwoByTwo) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("h_multi_projector"), golden));
    // 两个 s + 一个 p ⇒ 每原子 2·1 + 1·3 = 5 列（rank 必须含 channel_projectors 因子）。
    ASSERT_EQ(golden.rank, golden.natom * 5U);
    const LocalKb local = make_local(golden, cd);
    KbScratch scratch;
    scratch.resize(golden, local);
    const std::vector<double> force = kernel_force(cd, golden, local, scratch);
    EXPECT_TRUE(std::isfinite(max_component(force)));

    const ColumnLayout layout = build_layout(golden.angular_momenta, golden.natom);
    ASSERT_EQ(layout.atom_of_column.size(), golden.rank);
    const std::size_t rank = golden.rank;
    const auto channel_coupling = [&](std::size_t left, std::size_t right) {
        return scratch.channel_coupling[left * rank + right];
    };

    // C = δ_ab·D_ij（同原子 + 同 (l, m) 通道），逐元素对照 PP_DIJ；跨原子/跨通道显式 0。
    std::size_t expected_nonzero = 0;
    std::size_t actual_nonzero = 0;
    for (std::size_t left = 0; left < rank; ++left) {
        for (std::size_t right = 0; right < rank; ++right) {
            const bool same_atom = layout.atom_of_column[left] == layout.atom_of_column[right];
            const bool same_channel =
                layout.angular_momentum_of_column[left] ==
                    layout.angular_momentum_of_column[right] &&
                layout.magnetic_of_column[left] == layout.magnetic_of_column[right];
            const double expected =
                same_atom && same_channel
                    ? golden.projector_coupling[layout.projector_of_column[left] * golden.nproj +
                                                layout.projector_of_column[right]]
                    : 0.0;
            EXPECT_EQ(channel_coupling(left, right), expected)
                << "C 块与 PP_DIJ 不一致 left=" << left << " right=" << right;
            expected_nonzero += expected != 0.0 ? 1U : 0U;
            actual_nonzero += channel_coupling(left, right) != 0.0 ? 1U : 0U;
        }
    }
    // H 的 PP_DIJ 是 diag（2s、2s′、2p）：每原子 l=0 两对角 + l=1 三个 m 各一列 ⇒ 5 项。
    // 若同 l 的第二套 β 被丢掉（旧截断赝势）或列被复制，非零数会变成 natom·4。
    EXPECT_EQ(actual_nonzero, expected_nonzero);
    EXPECT_EQ(actual_nonzero, golden.natom * 5U);

    // l = 0 通道在原子 0 内恰好 2 列，且两个 s 投影子的对角耦合**不同**（第二套 β 真进了 C）。
    std::vector<std::size_t> s_columns;
    std::size_t other_atom_s_column = rank;
    for (std::size_t column = 0; column < rank; ++column) {
        if (layout.angular_momentum_of_column[column] != 0) {
            continue;
        }
        if (layout.atom_of_column[column] == 0) {
            s_columns.push_back(column);
        } else if (other_atom_s_column == rank) {
            other_atom_s_column = column;
        }
    }
    ASSERT_EQ(s_columns.size(), 2U) << "l = 0 通道每原子应有两个投影子";
    EXPECT_GT(std::abs(channel_coupling(s_columns[0], s_columns[0]) -
                       channel_coupling(s_columns[1], s_columns[1])),
              1e-3)
        << "两个 s 投影子的 D_ii 相同 ⇒ 疑似只保留了一套 β";
    EXPECT_EQ(channel_coupling(s_columns[0], s_columns[1]), 0.0)
        << "H 的 PP_DIJ 同通道 off-diagonal 为 0";
    ASSERT_LT(other_atom_s_column, rank);
    EXPECT_EQ(channel_coupling(s_columns[0], other_atom_s_column), 0.0)
        << "C 不得有跨原子耦合（δ_ab）";
}

// --- 硬门 4：抗变异（严格代数重建 + 错项必须显著偏离）---------------------------------------
// 说明：`GRADIENT_USES_G`（u 用 G）**在力级代数恒等**——δu = −i·k·A，C 对角时
// Re[conj(δu)A + conj(A)δu] = 2·Re[i·k|A|²] ≡ 0，故力级变异无法分辨它；这一项由上面的
// u 逐元素对照（u_gap，q = G+k）钉死，并在本测试的循环里显式断言其"力级同值"的恒等（非漏测）。
enum class AlgebraVariant {
    CORRECT,
    NO_MINUS_I,          // u 漏 i 因子
    GRADIENT_USES_G,     // u 用 G 而非 G+k
    DROP_CONJ_U,         // 第一项漏 conj(u)
    OCCUPATION_SQUARED,  // f_nk 乘成 f_n²
    MISSING_VOLUME,      // 漏 1/Ω
    MISSING_SECOND_TERM, // 漏 conj(A)u
    MISSING_KWEIGHT,     // 漏 w_k
    CROSS_ATOM_COUPLING, // D_ij 跨原子误耦合（忽略 C 的 δ_ab）
    RANK_ONE_COLLAPSE,   // S(G)S*(G') 秩 1 坍缩
    NO_REDUCE,           // 漏 allreduce（P ≥ 2 指纹）
};

//: 把 P 就地换成秩 1 坍缩形式 P[G,(a,i)] = β̃_i(G)·S(G)（S = Σ_a e^{−i q·R_a}）。
void collapse_projectors(const KbForceGolden& golden, const LocalKb& local, std::size_t ik,
                         std::span<Complex> projectors) {
    const std::size_t ng = local.g_shifted[ik].size() / 3;
    const std::vector<double>& g_shifted = local.g_shifted[ik];
    std::vector<Complex> beta(golden.nproj, Complex(0.0, 0.0));
    const int maximum = maximum_angular_momentum(golden.angular_momenta);
    std::size_t column = 0;
    for (int angular_momentum = 0; angular_momentum <= maximum; ++angular_momentum) {
        const std::size_t size = channel_projectors(golden.angular_momenta, angular_momentum);
        if (size == 0) {
            continue;
        }
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            const std::size_t first_atom_column = column;
            for (std::size_t ig = 0; ig < ng; ++ig) {
                const double* shifted = g_shifted.data() + ig * 3;
                Complex structure(0.0, 0.0);
                for (std::size_t atom = 0; atom < golden.natom; ++atom) {
                    const double* position = golden.atom_positions.data() + atom * 3;
                    const double theta = shifted[0] * position[0] + shifted[1] * position[1] +
                                         shifted[2] * position[2];
                    structure += Complex(std::cos(theta), -std::sin(theta));
                }
                const double* first_position = golden.atom_positions.data();
                const double first_theta = shifted[0] * first_position[0] +
                                           shifted[1] * first_position[1] +
                                           shifted[2] * first_position[2];
                const Complex counter_phase(std::cos(first_theta), std::sin(first_theta));
                for (std::size_t local_index = 0; local_index < size; ++local_index) {
                    beta[local_index] =
                        projectors[ig * golden.rank + first_atom_column + local_index] *
                        counter_phase * structure;
                }
                for (std::size_t atom = 0; atom < golden.natom; ++atom) {
                    for (std::size_t local_index = 0; local_index < size; ++local_index) {
                        projectors[ig * golden.rank + first_atom_column + atom * size +
                                   local_index] = beta[local_index];
                    }
                }
            }
            column += size * golden.natom;
        }
    }
}

//: 测试侧独立重建力（同一数学，开关式植入错项）。
std::vector<double> build_algebra(const adm::CommunicationDomain& cd, const KbForceGolden& golden,
                                  const LocalKb& local, AlgebraVariant variant) {
    std::vector<double> force(golden.natom * 3, 0.0);
    const ColumnLayout layout = build_layout(golden.angular_momenta, golden.natom);
    const std::size_t rank = golden.rank;
    for (std::size_t ik = 0; ik < golden.nk; ++ik) {
        const std::size_t ng = local.g_shifted[ik].size() / 3;
        const std::size_t nband = golden.entries[ik].nband;
        std::vector<double> g_norm(ng, 0.0);
        std::vector<double> unit_vectors(3 * ng, 0.0);
        std::vector<double> integrand(golden.nmesh, 0.0);
        std::vector<double> radial_fourier(golden.nproj * ng, 0.0);
        std::vector<double> channel_fourier(golden.nproj * ng, 0.0);
        std::vector<Complex> atom_phase(ng, Complex(0.0, 0.0));
        std::vector<Complex> projectors(ng * rank, Complex(0.0, 0.0));
        std::vector<double> channel_coupling(rank * rank, 0.0);
        adm::calc_kb_factorization(golden.beta_radial, golden.angular_momenta,
                                   golden.projector_coupling, golden.atom_positions,
                                   local.g_shifted[ik], golden.grid_radius, golden.grid_weights,
                                   g_norm, unit_vectors, integrand, radial_fourier, channel_fourier,
                                   atom_phase, projectors, channel_coupling);
        if (variant == AlgebraVariant::RANK_ONE_COLLAPSE) {
            collapse_projectors(golden, local, ik, projectors);
        }
        std::vector<Complex> projection(rank * nband, Complex(0.0, 0.0));
        std::vector<Complex> gradient(3 * rank * nband, Complex(0.0, 0.0));
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const Complex* row = projectors.data() + ig * rank;
            const double* shifted = local.g_shifted[ik].data() + ig * 3;
            // 变异 GRADIENT_USES_G：把 q = G+k 换成 G = q − k。
            double wavevector[3] = {shifted[0], shifted[1], shifted[2]};
            if (variant == AlgebraVariant::GRADIENT_USES_G) {
                for (std::size_t component = 0; component < 3; ++component) {
                    wavevector[component] -= golden.k_cart[ik * 3 + component];
                }
            }
            for (std::size_t source = 0; source < rank; ++source) {
                const Complex conjugate = std::conj(row[source]);
                for (std::size_t band = 0; band < nband; ++band) {
                    const Complex coefficient = conjugate * local.wfc_bands[ik][band * ng + ig];
                    projection[source * nband + band] += coefficient;
                    for (std::size_t component = 0; component < 3; ++component) {
                        gradient[(source * nband + band) * 3 + component] +=
                            coefficient * wavevector[component];
                    }
                }
            }
        }
        std::vector<Complex> global_projection(rank * nband, Complex(0.0, 0.0));
        std::vector<Complex> global_gradient(3 * rank * nband, Complex(0.0, 0.0));
        if (variant == AlgebraVariant::NO_REDUCE) {
            global_projection = projection;
            global_gradient = gradient;
        } else {
            adm::allreduce(cd, projection.data(), global_projection.data(), rank * nband);
            adm::allreduce(cd, gradient.data(), global_gradient.data(), 3 * rank * nband);
        }
        if (variant != AlgebraVariant::NO_MINUS_I) {
            const Complex imaginary(0.0, 1.0);
            for (std::size_t index = 0; index < 3 * rank * nband; ++index) {
                global_gradient[index] *= imaginary;
            }
        }
        const double unit_weight =
            variant == AlgebraVariant::MISSING_KWEIGHT ? 1.0 : golden.kweights[ik];
        const double weight =
            variant == AlgebraVariant::MISSING_VOLUME ? unit_weight : unit_weight / golden.volume;
        for (std::size_t atom = 0; atom < golden.natom; ++atom) {
            for (std::size_t component = 0; component < 3; ++component) {
                double quadratic = 0.0;
                for (std::size_t band = 0; band < nband; ++band) {
                    double occupation = golden.entries[ik].occupations[band];
                    if (occupation == 0.0) {
                        continue;
                    }
                    if (variant == AlgebraVariant::OCCUPATION_SQUARED) {
                        occupation *= occupation;
                    }
                    double band_sum = 0.0;
                    for (std::size_t source = 0; source < rank; ++source) {
                        for (std::size_t target = 0; target < rank; ++target) {
                            double coupling = 0.0;
                            if (variant == AlgebraVariant::CROSS_ATOM_COUPLING) {
                                coupling =
                                    golden.projector_coupling[layout.projector_of_column[source] *
                                                                  golden.nproj +
                                                              layout.projector_of_column[target]];
                            } else {
                                if (layout.atom_of_column[source] != atom ||
                                    layout.atom_of_column[target] != atom) {
                                    continue;
                                }
                                coupling = channel_coupling[source * rank + target];
                            }
                            if (coupling == 0.0) {
                                continue;
                            }
                            const Complex value_u =
                                global_gradient[(source * nband + band) * 3 + component];
                            const Complex value_a = global_projection[source * nband + band];
                            const Complex other_u =
                                global_gradient[(target * nband + band) * 3 + component];
                            const Complex other_a = global_projection[target * nband + band];
                            Complex term =
                                (variant == AlgebraVariant::DROP_CONJ_U ? value_u
                                                                        : std::conj(value_u)) *
                                other_a;
                            if (variant != AlgebraVariant::MISSING_SECOND_TERM) {
                                term += std::conj(value_a) * other_u;
                            }
                            band_sum += coupling * term.real();
                        }
                    }
                    quadratic += occupation * band_sum;
                }
                force[atom * 3 + component] -= weight * quadratic;
            }
        }
    }
    return force;
}

TEST(KbForceMutationTest, WrongTermsDeviateSignificantly) {
    const adm::CommunicationDomain cd;
    // 抗变异主用例取强信号用例（si/三斜）；H 的最大力仅 ~2e-2，其全 H（rank 5/atom）正确性
    // 由 golden / 冻结场 FD / 多投影子 C 块的硬门覆盖，不在弱信号上做相对变异判据。
    for (const char* name : {"si_diamond", "triclinic_multi_atom"}) {
        KbForceGolden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << name;
        const LocalKb local = make_local(golden, cd);
        KbScratch scratch;
        scratch.resize(golden, local);
        const std::vector<double> kernel = kernel_force(cd, golden, local, scratch);
        // 临时诊断（ADR-0050 A1.8③）：根因查明后必须移除——env 门控打印输入指纹（默认不打印）。
        print_input_fingerprint(cd, golden, 0, scratch);

        const std::vector<double> rebuilt =
            build_algebra(cd, golden, local, AlgebraVariant::CORRECT);
        // 测试侧代数 vs 内核：两侧都是 O(|F|) 项的和，只差相加顺序 ⇒ 按 |F| 量级归一 + 分档。
        const double path_tol = adm_test::select_tol(CROSS_PATH_SERIAL_TOL, CROSS_PATH_MPI_TOL);
        EXPECT_LT(max_difference(rebuilt, kernel), path_tol * std::max(1.0, max_component(kernel)))
            << name << "：测试侧代数未能重建内核力";

        bool unit_weights = true;
        for (const double weight : golden.kweights) {
            unit_weights = unit_weights && weight == 1.0;
        }
        // 力级判据的相对基准：本用例的 |F| 量级（真错项偏离与之同量级，远高于 1e-3 界）。
        const double force_scale = std::max(max_component(kernel), 1e-12);
        for (const AlgebraVariant variant :
             {AlgebraVariant::NO_MINUS_I, AlgebraVariant::GRADIENT_USES_G,
              AlgebraVariant::DROP_CONJ_U, AlgebraVariant::OCCUPATION_SQUARED,
              AlgebraVariant::MISSING_VOLUME, AlgebraVariant::MISSING_SECOND_TERM,
              AlgebraVariant::MISSING_KWEIGHT, AlgebraVariant::CROSS_ATOM_COUPLING,
              AlgebraVariant::RANK_ONE_COLLAPSE}) {
            const double gap = max_difference(build_algebra(cd, golden, local, variant), kernel);
            if (variant == AlgebraVariant::GRADIENT_USES_G) {
                // q 取 G 的 δu = −i·k·A，与 C 对角块组合时
                // Re[conj(δu)A + conj(A)δu] = 2·Re[i·k|A|²] ≡ 0 ⇒ 力级**代数恒等**（不是漏测）。
                // 其检测由上面的 u 逐元素对照（u_gap，q = G+k）承担；此处只断言该恒等确实成立。
                EXPECT_LT(gap, MUTATION_RELATIVE_GAP * force_scale)
                    << name << "：u 用 G 在力级应与正确式同值（C 对角代数恒等）；实测 " << gap;
                continue;
            }
            if (variant == AlgebraVariant::MISSING_KWEIGHT && unit_weights) {
                // 全是单位权重时"漏 w_k"在代数上恒等于正确式（不是漏洞，是该用例的退化）：
                // 允许的偏离只剩两条求和路径的舍入 ⇒ 同一 CROSS_PATH 判据（按 |F| 量级归一）。
                EXPECT_LT(gap, path_tol * std::max(1.0, force_scale))
                    << name << "：单位权重下漏 w_k 应不可分辨";
                continue;
            }
            EXPECT_GT(gap, MUTATION_RELATIVE_GAP * force_scale)
                << name << "：变异不可分辨 variant=" << static_cast<int>(variant) << "；实测 "
                << gap << " force_scale=" << force_scale;
        }

        // 漏 allreduce：P=1 时本地即全局；P≥2 时本地部分力必须显著不同于全局力。
        const std::vector<double> local_only =
            build_algebra(cd, golden, local, AlgebraVariant::NO_REDUCE);
        const double local_gap = max_difference(local_only, kernel);
        if (cd.size() > 1) {
            // P≥2 实测：本地部分力与全局力的偏离 ≈ 0.6–1.4·force_scale（缺归约则 O(1) 失真），
            // 远高于 1e-3 的相对界。
            EXPECT_GT(local_gap, REDUCTION_RELATIVE_GAP * force_scale)
                << name << "：本地部分力与全局力几乎相同，抓不到缺 allreduce；实测 " << local_gap
                << " force_scale=" << force_scale;
        } else {
            // P=1：本地部分和即全局值，允许的偏离只剩两条求和路径的舍入（同一 CROSS_PATH 判据）。
            EXPECT_LT(local_gap, path_tol * std::max(1.0, force_scale))
                << name << "：P=1 时本地即全局";
        }
    }
}

// --- 硬门 5：G+k = 0 行 l ≥ 1 的 P 列精确 0（继承 kb.h）-------------------------------------
TEST(KbForceZeroShiftedTest, HigherChannelsVanishingAtZeroWavevector) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("g_shifted_zero"), golden));
    const LocalKb local = make_local(golden, cd);
    KbScratch scratch;
    scratch.resize(golden, local);
    const std::vector<double> force = kernel_force(cd, golden, local, scratch);

    const std::size_t ng = local.g_shifted[0].size() / 3;
    const ColumnLayout layout = build_layout(golden.angular_momenta, golden.natom);
    std::size_t zero_rows = 0;
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double* row = local.g_shifted[0].data() + ig * 3;
        if (row[0] != 0.0 || row[1] != 0.0 || row[2] != 0.0) {
            continue;
        }
        ++zero_rows;
        for (std::size_t column = 0; column < golden.rank; ++column) {
            const Complex value = scratch.projectors[ig * golden.rank + column];
            if (layout.angular_momentum_of_column[column] >= 1) {
                EXPECT_DOUBLE_EQ(value.real(), 0.0) << "l ≥ 1 在 G+k=0 行必须精确 0";
                EXPECT_DOUBLE_EQ(value.imag(), 0.0) << "l ≥ 1 在 G+k=0 行必须精确 0";
            }
        }
    }
    EXPECT_TRUE(std::isfinite(max_component(force)));
    // 零行只落在某个 rank 的分块里：跨 rank 统计后再断言。
    double local_zero = static_cast<double>(zero_rows);
    double global_zero = 0.0;
    adm::allreduce(cd, &local_zero, &global_zero, 1);
    EXPECT_GT(global_zero, 0.0) << "该用例应含 G+k = 0 行";
}

// --- 硬门 6：守卫 / 退化 --------------------------------------------------------------------
TEST(KbForceGuardTest, RejectsBadShapesAndValues) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("single_atom_origin"), golden));
    const LocalKb local = make_local(golden, cd);
    KbScratch scratch;
    scratch.resize(golden, local);
    std::vector<double> force(golden.natom * 3, 0.0);

    const auto status = [&](std::span<const double> positions, std::span<const double> beta,
                            std::span<const double> coupling, double volume,
                            std::span<const std::span<const Complex>> wfc,
                            std::span<const std::span<const double>> occupations,
                            std::span<const std::span<const double>> shifted,
                            std::span<const double> weights, std::span<double> result) {
        return adm::calc_force_nonlocal(
            cd, beta, golden.angular_momenta, coupling, positions, golden.grid_radius,
            golden.grid_weights, volume, wfc, occupations, shifted, weights, scratch.g_norm,
            scratch.unit_vectors, scratch.integrand, scratch.radial_fourier,
            scratch.channel_fourier, scratch.atom_phase, scratch.projectors,
            scratch.channel_coupling, scratch.projection_local, scratch.projection,
            scratch.gradient_local, scratch.gradient, result);
    };
    const auto valid_call = [&](std::span<double> result) {
        return status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                      golden.volume, local.wfc_spans, local.occupation_spans, local.g_shifted_spans,
                      golden.kweights, result);
    };
    EXPECT_EQ(valid_call(force), adm::NonlocalForceStatus::OK);

    // 形状：positions 非 3 倍数 / 输出长度不符 / dij 形状 / beta 网格 / per-k 长度不一致 /
    //        wfc 与 occupations 不匹配 / scratch 太短。
    EXPECT_EQ(status(std::span<const double>(golden.atom_positions.data(), 2), golden.beta_radial,
                     golden.projector_coupling, golden.volume, local.wfc_spans,
                     local.occupation_spans, local.g_shifted_spans, golden.kweights, force),
              adm::NonlocalForceStatus::BAD_SHAPE);
    EXPECT_EQ(valid_call(std::span<double>(force.data(), 2)), adm::NonlocalForceStatus::BAD_SHAPE);
    EXPECT_EQ(status(golden.atom_positions, golden.beta_radial,
                     std::span<const double>(golden.projector_coupling.data(), 2), golden.volume,
                     local.wfc_spans, local.occupation_spans, local.g_shifted_spans,
                     golden.kweights, force),
              adm::NonlocalForceStatus::BAD_SHAPE);
    EXPECT_EQ(status(golden.atom_positions,
                     std::span<const double>(golden.beta_radial.data(), golden.nmesh * 2 - 1),
                     golden.projector_coupling, golden.volume, local.wfc_spans,
                     local.occupation_spans, local.g_shifted_spans, golden.kweights, force),
              adm::NonlocalForceStatus::BAD_SHAPE);
    EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                     golden.volume, local.wfc_spans,
                     std::span<const std::span<const double>>(local.occupation_spans.data(), 0),
                     local.g_shifted_spans, golden.kweights, force),
              adm::NonlocalForceStatus::BAD_SHAPE);
    {
        // wfc 与 occupations 的 nband 不自洽（wfc 少一行）。
        std::vector<std::vector<Complex>> shortened = local.wfc_bands;
        shortened[0].resize(shortened[0].size() - local.g_shifted[0].size() / 3);
        std::vector<std::span<const Complex>> shortened_spans;
        for (const std::vector<Complex>& values : shortened) {
            shortened_spans.emplace_back(values);
        }
        EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                         golden.volume, shortened_spans, local.occupation_spans,
                         local.g_shifted_spans, golden.kweights, force),
                  adm::NonlocalForceStatus::BAD_SHAPE);
    }
    {
        // scratch 太短（P 缓冲不满 ng·rank）。
        std::vector<Complex> short_projectors(golden.rank, Complex(0.0, 0.0));
        const adm::NonlocalForceStatus shortened = adm::calc_force_nonlocal(
            cd, golden.beta_radial, golden.angular_momenta, golden.projector_coupling,
            golden.atom_positions, golden.grid_radius, golden.grid_weights, golden.volume,
            local.wfc_spans, local.occupation_spans, local.g_shifted_spans, golden.kweights,
            scratch.g_norm, scratch.unit_vectors, scratch.integrand, scratch.radial_fourier,
            scratch.channel_fourier, scratch.atom_phase, short_projectors, scratch.channel_coupling,
            scratch.projection_local, scratch.projection, scratch.gradient_local, scratch.gradient,
            force);
        EXPECT_EQ(shortened, adm::NonlocalForceStatus::BAD_SHAPE);
    }

    // 数值非法：体积 / 位置 / g_shifted / wfc / occupations / kweights。
    EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling, 0.0,
                     local.wfc_spans, local.occupation_spans, local.g_shifted_spans,
                     golden.kweights, force),
              adm::NonlocalForceStatus::BAD_VALUE);
    EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                     std::numeric_limits<double>::quiet_NaN(), local.wfc_spans,
                     local.occupation_spans, local.g_shifted_spans, golden.kweights, force),
              adm::NonlocalForceStatus::BAD_VALUE);
    std::vector<double> invalid_positions = golden.atom_positions;
    invalid_positions[1] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(status(invalid_positions, golden.beta_radial, golden.projector_coupling,
                     golden.volume, local.wfc_spans, local.occupation_spans, local.g_shifted_spans,
                     golden.kweights, force),
              adm::NonlocalForceStatus::BAD_VALUE);
    std::vector<double> invalid_kweights = golden.kweights;
    invalid_kweights[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                     golden.volume, local.wfc_spans, local.occupation_spans, local.g_shifted_spans,
                     invalid_kweights, force),
              adm::NonlocalForceStatus::BAD_VALUE);
    {
        std::vector<std::vector<double>> invalid_shifted = local.g_shifted;
        invalid_shifted[0][2] = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::span<const double>> invalid_spans;
        for (const std::vector<double>& values : invalid_shifted) {
            invalid_spans.emplace_back(values);
        }
        EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                         golden.volume, local.wfc_spans, local.occupation_spans, invalid_spans,
                         golden.kweights, force),
                  adm::NonlocalForceStatus::BAD_VALUE);
    }
    {
        std::vector<std::vector<Complex>> invalid_bands = local.wfc_bands;
        invalid_bands[0][1] = Complex(std::numeric_limits<double>::quiet_NaN(), 0.0);
        std::vector<std::span<const Complex>> invalid_spans;
        for (const std::vector<Complex>& values : invalid_bands) {
            invalid_spans.emplace_back(values);
        }
        EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                         golden.volume, invalid_spans, local.occupation_spans,
                         local.g_shifted_spans, golden.kweights, force),
                  adm::NonlocalForceStatus::BAD_VALUE);
    }
    {
        std::vector<std::vector<double>> invalid_occupations = {golden.entries[0].occupations};
        invalid_occupations[0][0] = std::numeric_limits<double>::infinity();
        std::vector<std::span<const double>> invalid_spans;
        for (const std::vector<double>& values : invalid_occupations) {
            invalid_spans.emplace_back(values);
        }
        EXPECT_EQ(status(golden.atom_positions, golden.beta_radial, golden.projector_coupling,
                         golden.volume, local.wfc_spans, invalid_spans, local.g_shifted_spans,
                         golden.kweights, force),
                  adm::NonlocalForceStatus::BAD_VALUE);
    }
    {
        // 同一 l 的多个投影子（真实 H.LDA 的 PP_BETA = l(0,0,1)）：rank 由共享 kb_column_rank
        // 按 channel_projectors 记账（每原子 5 列），故内核必须**接受**而不是拒绝。
        KbForceGolden hydrogen;
        ASSERT_TRUE(load_golden(golden_path("h_multi_projector"), hydrogen));
        const LocalKb hydrogen_local = make_local(hydrogen, cd);
        KbScratch hydrogen_scratch;
        hydrogen_scratch.resize(hydrogen, hydrogen_local);
        std::vector<double> hydrogen_force(hydrogen.natom * 3, 0.0);
        EXPECT_EQ(call_kernel(cd, hydrogen, hydrogen_local, hydrogen.atom_positions,
                              hydrogen_scratch, hydrogen_force),
                  adm::NonlocalForceStatus::OK)
            << "同一 l 的多个投影子（全 H l=[0,0,1]）必须被接受";
        EXPECT_GT(max_component(hydrogen_force), 1e-3) << "全 H 力不应退化为 0";
    }
}

TEST(KbForceDegenerateTest, EmptyKListEmptySphereAndSingletonStayFinite) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path("single_atom_origin"), golden));

    // 空 k 列表：力精确 0。
    {
        std::vector<std::span<const Complex>> empty_wfc;
        std::vector<std::span<const double>> empty_scalar;
        std::vector<double> empty_weights;
        std::vector<double> force(golden.natom * 3, 1.0);
        KbScratch scratch;
        scratch.resize(golden, LocalKb{});
        EXPECT_EQ(adm::calc_force_nonlocal(
                      cd, golden.beta_radial, golden.angular_momenta, golden.projector_coupling,
                      golden.atom_positions, golden.grid_radius, golden.grid_weights, golden.volume,
                      empty_wfc, empty_scalar, empty_scalar, empty_weights, scratch.g_norm,
                      scratch.unit_vectors, scratch.integrand, scratch.radial_fourier,
                      scratch.channel_fourier, scratch.atom_phase, scratch.projectors,
                      scratch.channel_coupling, scratch.projection_local, scratch.projection,
                      scratch.gradient_local, scratch.gradient, force),
                  adm::NonlocalForceStatus::OK);
        for (const double value : force) {
            EXPECT_DOUBLE_EQ(value, 0.0) << "空 k 列表 ⇒ 力 0";
        }
    }

    // 空 G+k 球（ng = 0，nband > 0）：合法退化，力精确 0 且有限。
    {
        const std::size_t nband = golden.entries[0].nband;
        std::vector<double> empty_g_shifted;
        std::vector<Complex> empty_bands; // ng = 0 ⇒ (nband, 0) 是空块
        std::vector<std::span<const Complex>> wfc = {std::span<const Complex>(empty_bands)};
        std::vector<std::span<const double>> occupations = {
            std::span<const double>(golden.entries[0].occupations)};
        std::vector<std::span<const double>> shifted = {std::span<const double>(empty_g_shifted)};
        std::vector<double> weights = {1.0};
        std::vector<double> force(golden.natom * 3, 1.0);
        KbScratch scratch;
        LocalKb local;
        local.max_ng = 0;
        local.max_nband = nband;
        scratch.resize(golden, local);
        EXPECT_EQ(adm::calc_force_nonlocal(
                      cd, golden.beta_radial, golden.angular_momenta, golden.projector_coupling,
                      golden.atom_positions, golden.grid_radius, golden.grid_weights, golden.volume,
                      wfc, occupations, shifted, weights, scratch.g_norm, scratch.unit_vectors,
                      scratch.integrand, scratch.radial_fourier, scratch.channel_fourier,
                      scratch.atom_phase, scratch.projectors, scratch.channel_coupling,
                      scratch.projection_local, scratch.projection, scratch.gradient_local,
                      scratch.gradient, force),
                  adm::NonlocalForceStatus::OK);
        for (const double value : force) {
            EXPECT_TRUE(std::isfinite(value));
            EXPECT_DOUBLE_EQ(value, 0.0) << "空 G 球 ⇒ 力 0";
        }
    }
}

// --- 硬门 7：零热路径分配 + scratch 复用 + 尾部哨兵 + 禁 ng×ng -------------------------------
// 双参数：triclinic（各异 l，rank 12）与 h_multi_projector（同 l 多投影子，rank 10）——
// 后者按 rank 预分配 P/C/A/u 时若 rank 漏乘 channel_projectors 会立刻踩尾部哨兵。
class KbForceScratchTest : public ::testing::TestWithParam<const char*> {};

TEST_P(KbForceScratchTest, ZeroAllocationScratchReuseAndTailSentinels) {
    const adm::CommunicationDomain cd;
    KbForceGolden golden;
    ASSERT_TRUE(load_golden(golden_path(GetParam()), golden)) << GetParam();
    const LocalKb local = make_local(golden, cd);
    const std::size_t fields = golden.natom * 3;
    constexpr std::size_t TAIL = 7;

    KbScratch scratch;
    scratch.resize(golden, local);
    const std::size_t max_ng = local.max_ng;
    const std::size_t max_nband = local.max_nband;
    // 带尾部哨兵：内核只允许写逻辑长度内的元素（span 长度即契约）。
    scratch.g_norm.resize(max_ng + TAIL, SENTINEL);
    scratch.unit_vectors.resize(3 * max_ng + TAIL, SENTINEL);
    scratch.integrand.resize(golden.nmesh + TAIL, SENTINEL);
    scratch.radial_fourier.resize(golden.nproj * max_ng + TAIL, SENTINEL);
    scratch.channel_fourier.resize(golden.nproj * max_ng + TAIL, SENTINEL);
    scratch.atom_phase.resize(max_ng + TAIL, Complex(SENTINEL, SENTINEL));
    scratch.projectors.resize(max_ng * golden.rank + TAIL, Complex(SENTINEL, SENTINEL));
    scratch.channel_coupling.resize(golden.rank * golden.rank + TAIL, SENTINEL);
    scratch.projection_local.resize(golden.rank * max_nband + TAIL, Complex(SENTINEL, SENTINEL));
    scratch.projection.resize(golden.rank * max_nband + TAIL, Complex(SENTINEL, SENTINEL));
    scratch.gradient_local.resize(3 * golden.rank * max_nband + TAIL, Complex(SENTINEL, SENTINEL));
    scratch.gradient.resize(3 * golden.rank * max_nband + TAIL, Complex(SENTINEL, SENTINEL));
    std::vector<double> force(fields + TAIL, SENTINEL);

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        const adm::NonlocalForceStatus status = adm::calc_force_nonlocal(
            cd, golden.beta_radial, golden.angular_momenta, golden.projector_coupling,
            golden.atom_positions, golden.grid_radius, golden.grid_weights, golden.volume,
            local.wfc_spans, local.occupation_spans, local.g_shifted_spans, golden.kweights,
            std::span<double>(scratch.g_norm.data(), max_ng),
            std::span<double>(scratch.unit_vectors.data(), 3 * max_ng),
            std::span<double>(scratch.integrand.data(), golden.nmesh),
            std::span<double>(scratch.radial_fourier.data(), golden.nproj * max_ng),
            std::span<double>(scratch.channel_fourier.data(), golden.nproj * max_ng),
            std::span<Complex>(scratch.atom_phase.data(), max_ng),
            std::span<Complex>(scratch.projectors.data(), max_ng * golden.rank),
            std::span<double>(scratch.channel_coupling.data(), golden.rank * golden.rank),
            std::span<Complex>(scratch.projection_local.data(), golden.rank * max_nband),
            std::span<Complex>(scratch.projection.data(), golden.rank * max_nband),
            std::span<Complex>(scratch.gradient_local.data(), 3 * golden.rank * max_nband),
            std::span<Complex>(scratch.gradient.data(), 3 * golden.rank * max_nband),
            std::span<double>(force.data(), fields));
        allocations = probe.count();
        EXPECT_EQ(status, adm::NonlocalForceStatus::OK);
    }
    EXPECT_EQ(allocations, 0U) << "内核不分配内存（O(ng·rank + rank·nband)）";
    EXPECT_NEAR(max_difference(std::vector<double>(force.begin(), force.begin() + fields),
                               golden.force_nonlocal),
                0.0, GOLDEN_FORCE_TOL);

    // 尾部哨兵：逻辑长度之外保持原值。
    const auto tail_double = [&](const std::vector<double>& values, std::size_t logical) {
        for (std::size_t index = logical; index < values.size(); ++index) {
            EXPECT_EQ(values[index], SENTINEL) << "double scratch 越界写 index=" << index;
        }
    };
    const auto tail_complex = [&](const std::vector<Complex>& values, std::size_t logical) {
        for (std::size_t index = logical; index < values.size(); ++index) {
            EXPECT_EQ(values[index], Complex(SENTINEL, SENTINEL))
                << "complex scratch 越界写 index=" << index;
        }
    };
    tail_double(scratch.g_norm, max_ng);
    tail_double(scratch.unit_vectors, 3 * max_ng);
    tail_double(scratch.integrand, golden.nmesh);
    tail_double(scratch.radial_fourier, golden.nproj * max_ng);
    tail_double(scratch.channel_fourier, golden.nproj * max_ng);
    tail_complex(scratch.atom_phase, max_ng);
    tail_complex(scratch.projectors, max_ng * golden.rank);
    tail_double(scratch.channel_coupling, golden.rank * golden.rank);
    tail_complex(scratch.projection, golden.rank * max_nband);
    tail_complex(scratch.gradient, 3 * golden.rank * max_nband);
    tail_double(force, fields);

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同。
    KbScratch fresh;
    fresh.resize(golden, local, 0.0);
    KbScratch dirty;
    dirty.resize(golden, local, DIRTY_SCRATCH_VALUE);
    std::vector<double> fresh_force(fields, 0.0);
    std::vector<double> dirty_force(fields, DIRTY_SCRATCH_VALUE);
    ASSERT_EQ(call_kernel(cd, golden, local, golden.atom_positions, fresh, fresh_force),
              adm::NonlocalForceStatus::OK);
    ASSERT_EQ(call_kernel(cd, golden, local, golden.atom_positions, dirty, dirty_force),
              adm::NonlocalForceStatus::OK);
    for (std::size_t index = 0; index < fields; ++index) {
        EXPECT_EQ(fresh_force[index], dirty_force[index]) << "scratch 旧内容被读入 index=" << index;
    }
}

INSTANTIATE_TEST_SUITE_P(Scratch, KbForceScratchTest,
                         ::testing::Values("triclinic_multi_atom", "h_multi_projector"));

TEST(KbForceMemoryTest, LargeSphereDoesNotMaterializeDenseMatrices) {
    const adm::CommunicationDomain cd;
    // ng = 20000、rank = 12、nband = 2：物化 ng×ng 需 ~6.4 GB，物化 (ng,rank,3) 也只是 O(ng·rank)。
    constexpr std::size_t NG = 20000;
    constexpr std::size_t NMESH = 4;
    const std::size_t natom = 3;
    std::vector<int> angular_momenta = {0, 1};
    std::vector<double> beta_radial(2 * NMESH, 0.1);
    std::vector<double> projector_coupling = {0.9, 0.1, 0.1, 0.7};
    std::vector<double> grid_radius = {0.5, 1.0, 1.5, 2.0};
    std::vector<double> grid_weights = {0.5, 0.5, 0.5, 0.5};
    std::vector<double> atom_positions(3 * natom, 0.0);
    atom_positions[3] = 1.7;
    atom_positions[7] = 2.3;
    std::vector<double> g_shifted(3 * NG, 0.0);
    for (std::size_t ig = 0; ig < NG; ++ig) {
        g_shifted[3 * ig] = 0.01 * static_cast<double>(ig % 37) - 0.18;
        g_shifted[3 * ig + 1] = 0.01 * static_cast<double>(ig % 23) - 0.11;
        g_shifted[3 * ig + 2] = 0.5;
    }
    std::vector<double> occupations = {2.0, 1.0};
    std::vector<Complex> wfc(2 * NG, Complex(0.0, 0.0));
    for (std::size_t ig = 0; ig < NG; ++ig) {
        wfc[ig] = Complex(0.001 * static_cast<double>(ig % 11), 0.001);
        wfc[NG + ig] = Complex(-0.001, 0.0005 * static_cast<double>(ig % 7));
    }
    std::vector<std::span<const Complex>> wfc_spans = {std::span<const Complex>(wfc)};
    std::vector<std::span<const double>> occupation_spans = {std::span<const double>(occupations)};
    std::vector<std::span<const double>> shifted_spans = {std::span<const double>(g_shifted)};
    std::vector<double> kweights = {1.0};
    const std::size_t rank = natom * 4;

    std::vector<double> g_norm(NG, 0.0);
    std::vector<double> unit_vectors(3 * NG, 0.0);
    std::vector<double> integrand(NMESH, 0.0);
    std::vector<double> radial_fourier(2 * NG, 0.0);
    std::vector<double> channel_fourier(2 * NG, 0.0);
    std::vector<Complex> atom_phase(NG, Complex(0.0, 0.0));
    std::vector<Complex> projectors(NG * rank, Complex(0.0, 0.0));
    std::vector<double> channel_coupling(rank * rank, 0.0);
    std::vector<Complex> projection_local(rank * 2, Complex(0.0, 0.0));
    std::vector<Complex> projection(rank * 2, Complex(0.0, 0.0));
    std::vector<Complex> gradient_local(3 * rank * 2, Complex(0.0, 0.0));
    std::vector<Complex> gradient(3 * rank * 2, Complex(0.0, 0.0));
    std::vector<double> force(3 * natom, 0.0);

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        EXPECT_EQ(adm::calc_force_nonlocal(
                      cd, beta_radial, angular_momenta, projector_coupling, atom_positions,
                      grid_radius, grid_weights, 64.0, wfc_spans, occupation_spans, shifted_spans,
                      kweights, g_norm, unit_vectors, integrand, radial_fourier, channel_fourier,
                      atom_phase, projectors, channel_coupling, projection_local, projection,
                      gradient_local, gradient, force),
                  adm::NonlocalForceStatus::OK);
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "大 ng 球必须流式（禁 ng×ng / (ng,rank,3) 稠密表）";
    for (const double value : force) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

} // namespace
