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
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/stress.h"

#include "allocation_probe.h"
#include "tolerance_mode.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 解析基准（numpy 独立转写）的相对/绝对判据（只差求和顺序的舍入）。
constexpr double GOLDEN_ANALYTIC_TOL = 1e-12;
//: 对 Python 有限差分基准的判据：h = 1e-3 固定 G 集合，实测最大偏差 ~1.5e-7
//: （见 tests/data/stress/README.md 的测量表），取 1e-6 留一个量级余量。
constexpr double GOLDEN_CENTRAL_TOL = 1e-6;
//: 解析锚点 / 迹恒等式的 house-norm 判据（allowance = tol·max(1, |参考量级|)）：旧版是裸
//: ANCHOR_TOL=1e-12 与迹 1e-10；改 house norm 并接 serial/MPI 分档（src/scf/stress.cpp 三处
//: allreduce 归约树重排，ADR-0050 A1.1②）。近零非对角沿用同一绝对底，禁当对消量相对化。
//: 本机 GCC14 实测（scope 10 判据逐处取最坏）：归一后最大偏差 8.33e-16
//:   （serial 8.33e-16 / _mpi2 3.33e-16 / _mpi4 2.67e-16，出现在立方对称对角相等）。
//: serial 档求和序写死 ⇒ 选定 1e-12，裕度 1.2e3×；MPI 档须吸收归约树重排（本机 2/4 rank
//:   未放大，跨 rank 项数/树深变化仍留档）⇒ 选定 1e-11，裕度 1.2e4×。
//: 三工具链矩阵由 CI 验证，红则按实测回填。
constexpr double ANCHOR_SERIAL_TOL = 1e-12;
constexpr double ANCHOR_MPI_TOL = 1e-11;
//: 归约抗变异指纹：本地部分和与全局值的差必须显著（缺 allreduce 时 P=2 只看本地）。
constexpr double REDUCTION_FINGERPRINT = 1e-2;
//: 脏 scratch 的哨兵量级（具名常量，避免字面量被命名 lint 误读成缩写段）。
constexpr double DIRTY_SCRATCH_VALUE = 1e300;
// --- golden 数据（tools/gen_stress_golden.py 生成；全局数组，按块切给各 rank）-----------------
struct Golden {
    std::string name;
    bool impose_cubic = false;
    std::size_t nband = 0;
    std::size_t ng = 0;
    std::size_t npt = 0;
    double volume = 0.0;
    double cutoff = 0.0;
    double central_step = 0.0;
    std::array<double, 3> kpoint{0.0, 0.0, 0.0};
    std::vector<double> g_cart;     // (ng,3) G，行主序
    std::vector<Complex> psi;       // (nband,ng) 行主序
    std::vector<double> occupation; // (nband,)
    std::vector<Complex> rho_g;     // (ng,)
    std::vector<double> rho_slab;   // (npt,)
    std::vector<double> vxc_slab;   // (npt,)
    double exc_energy = 0.0;
    double hartree_energy = 0.0;
    double vxc_rho_integral = 0.0;
    std::array<double, 6> analytic_kinetic{};
    std::array<double, 6> central_kinetic{};
    std::array<double, 6> analytic_hartree{};
    std::array<double, 6> central_hartree{};
    std::array<double, 6> analytic_xc{};
    std::array<double, 6> central_xc{};
    double trace_central_kinetic = 0.0;
    double trace_central_hartree = 0.0;
    double trace_central_xc = 0.0;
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

bool load_golden(const std::string& path, Golden& golden) {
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
        } else if (key == "nband") {
            golden.nband = input.next_size();
        } else if (key == "ng") {
            golden.ng = input.next_size();
        } else if (key == "npt") {
            golden.npt = input.next_size();
        } else if (key == "volume") {
            golden.volume = input.next_double();
        } else if (key == "cutoff") {
            golden.cutoff = input.next_double();
        } else if (key == "fd_step") {
            golden.central_step = input.next_double();
        } else if (key == "kpoint") {
            const std::size_t count = input.next_size();
            for (std::size_t index = 0; index < count; ++index) {
                golden.kpoint[index] = input.next_double();
            }
        } else if (key == "g_cart") {
            const std::size_t count = input.next_size();
            golden.g_cart.resize(count);
            for (double& value : golden.g_cart) {
                value = input.next_double();
            }
        } else if (key == "psi") {
            const std::size_t count = input.next_size(); // 复数的实/虚展开长度（= 2·nb·ng）
            golden.psi.resize(count / 2);
            for (Complex& value : golden.psi) {
                value = input.next_complex();
            }
        } else if (key == "occupation") {
            const std::size_t count = input.next_size();
            golden.occupation.resize(count);
            for (double& value : golden.occupation) {
                value = input.next_double();
            }
        } else if (key == "rho_g") {
            const std::size_t count = input.next_size(); // 同 psi：实/虚展开长度（= 2·ng）
            golden.rho_g.resize(count / 2);
            for (Complex& value : golden.rho_g) {
                value = input.next_complex();
            }
        } else if (key == "rho_slab") {
            const std::size_t count = input.next_size();
            golden.rho_slab.resize(count);
            for (double& value : golden.rho_slab) {
                value = input.next_double();
            }
        } else if (key == "vxc_slab") {
            const std::size_t count = input.next_size();
            golden.vxc_slab.resize(count);
            for (double& value : golden.vxc_slab) {
                value = input.next_double();
            }
        } else if (key == "exc_energy") {
            golden.exc_energy = input.next_double();
        } else if (key == "hartree_energy") {
            golden.hartree_energy = input.next_double();
        } else if (key == "vxc_rho_integral") {
            golden.vxc_rho_integral = input.next_double();
        } else if (key == "fd_kinetic") {
            input.next_size();
            for (double& value : golden.central_kinetic) {
                value = input.next_double();
            }
        } else if (key == "analytic_kinetic") {
            input.next_size();
            for (double& value : golden.analytic_kinetic) {
                value = input.next_double();
            }
        } else if (key == "fd_hartree") {
            input.next_size();
            for (double& value : golden.central_hartree) {
                value = input.next_double();
            }
        } else if (key == "analytic_hartree") {
            input.next_size();
            for (double& value : golden.analytic_hartree) {
                value = input.next_double();
            }
        } else if (key == "fd_xc") {
            input.next_size();
            for (double& value : golden.central_xc) {
                value = input.next_double();
            }
        } else if (key == "analytic_xc") {
            input.next_size();
            for (double& value : golden.analytic_xc) {
                value = input.next_double();
            }
        } else if (key == "trace_fd_kinetic") {
            golden.trace_central_kinetic = input.next_double();
        } else if (key == "trace_fd_hartree") {
            golden.trace_central_hartree = input.next_double();
        } else if (key == "trace_fd_xc") {
            golden.trace_central_xc = input.next_double();
        } else {
            return false;
        }
    }
    return golden.ng * 3 == golden.g_cart.size() && golden.nband * golden.ng == golden.psi.size() &&
           golden.npt == golden.rho_slab.size() && golden.npt == golden.vxc_slab.size();
}

std::string golden_path(const std::string& name) {
    return std::string(ADM_TEST_DATA_DIR) + "/stress/" + name + ".txt";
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

//: 本 rank 的 G 侧局部输入（G 行、G+k 行、psi 列、rho_G）。
struct LocalWavefunctions {
    std::size_t ng = 0;
    std::vector<double> g_cart;
    std::vector<double> g_shifted;
    std::vector<Complex> psi;
    std::vector<Complex> rho_g;
};

LocalWavefunctions slice_wavefunctions(const Golden& golden, const BlockSlice& slice) {
    const std::size_t ng = slice.size();
    LocalWavefunctions local;
    local.ng = ng;
    local.g_cart.resize(ng * 3);
    local.g_shifted.resize(ng * 3);
    local.psi.resize(golden.nband * ng);
    local.rho_g.resize(ng);
    for (std::size_t row = 0; row < ng; ++row) {
        const std::size_t global = slice.start + row;
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            local.g_cart[row * 3 + coordinate] = golden.g_cart[global * 3 + coordinate];
            local.g_shifted[row * 3 + coordinate] =
                golden.g_cart[global * 3 + coordinate] + golden.kpoint[coordinate];
        }
        local.rho_g[row] = golden.rho_g[global];
        for (std::size_t band = 0; band < golden.nband; ++band) {
            local.psi[band * ng + row] = golden.psi[band * golden.ng + global];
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

std::array<double, 6> call_kinetic(const adm::CommunicationDomain& cd, const Golden& golden,
                                   const LocalWavefunctions& local, std::vector<double>& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5; // 尾部哨兵：内核只写 [0,6)
    const adm::StressStatus status = adm::calc_stress_kinetic(
        cd, golden.occupation, local.psi, local.g_shifted, golden.volume,
        std::span<double>(scratch.data(), scratch.size()), std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_hartree(const adm::CommunicationDomain& cd, const Golden& golden,
                                   const LocalWavefunctions& local, std::vector<double>& scratch) {
    std::array<double, 7> output{};
    output[6] = 42.5;
    const adm::StressStatus status = adm::calc_stress_hartree(
        cd, local.rho_g, local.g_cart, golden.hartree_energy, golden.volume,
        std::span<double>(scratch.data(), scratch.size()), std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

std::array<double, 6> call_xc(const adm::CommunicationDomain& cd, const Golden& golden,
                              const BlockSlice& slab_slice) {
    const std::span<const double> vxc(golden.vxc_slab.data() + slab_slice.start, slab_slice.size());
    const std::span<const double> rho(golden.rho_slab.data() + slab_slice.start, slab_slice.size());
    std::array<double, 7> output{};
    output[6] = 42.5;
    const adm::StressStatus status =
        adm::calc_stress_xc(cd, golden.exc_energy, vxc, rho, golden.volume, golden.npt,
                            std::span<double>(output.data(), 6));
    EXPECT_EQ(status, adm::StressStatus::OK);
    EXPECT_DOUBLE_EQ(output[6], 42.5) << "stress_6 只写 6 个分量";
    return to_array(std::span<const double>(output.data(), 6));
}

// --- 硬门 1：逐分项对 Python FD + numpy 解析基准 ---------------------------------------------
class StressGoldenTest : public ::testing::TestWithParam<const char*> {};

TEST_P(StressGoldenTest, MatchesAnalyticAndFiniteDifference) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string name = GetParam();
    ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失或格式错：" << name;
    ASSERT_EQ(golden.nband, golden.occupation.size());

    const BlockSlice wave_slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWavefunctions local = slice_wavefunctions(golden, wave_slice);
    const BlockSlice slab_slice = block_slice(golden.npt, cd.rank(), cd.size());
    std::vector<double> scratch(std::max(local.ng, std::size_t{1}));

    const std::array<double, 6> kinetic = call_kinetic(cd, golden, local, scratch);
    expect_close(kinetic, golden.analytic_kinetic, GOLDEN_ANALYTIC_TOL, "kinetic/analytic");
    expect_close(kinetic, golden.central_kinetic, GOLDEN_CENTRAL_TOL, "kinetic/fd");

    const std::array<double, 6> hartree = call_hartree(cd, golden, local, scratch);
    expect_close(hartree, golden.analytic_hartree, GOLDEN_ANALYTIC_TOL, "hartree/analytic");
    expect_close(hartree, golden.central_hartree, GOLDEN_CENTRAL_TOL, "hartree/fd");

    const std::array<double, 6> xc = call_xc(cd, golden, slab_slice);
    expect_close(xc, golden.analytic_xc, GOLDEN_ANALYTIC_TOL, "xc/analytic");
    expect_close(xc, golden.central_xc, GOLDEN_CENTRAL_TOL, "xc/fd");
}

INSTANTIATE_TEST_SUITE_P(Golden, StressGoldenTest,
                         ::testing::Values("cubic_random", "cubic_symmetric", "triclinic_general"));

// --- 硬门 2：迹等式（解析锚点 d）-------------------------------------------------------------
TEST(StressTraceTest, TraceIdentitiesAndVolumeScaling) {
    const adm::CommunicationDomain cd;
    for (const char* name : {"cubic_random", "cubic_symmetric", "triclinic_general"}) {
        Golden golden;
        ASSERT_TRUE(load_golden(golden_path(name), golden)) << "基准文件缺失：" << name;
        const BlockSlice wave_slice = block_slice(golden.ng, cd.rank(), cd.size());
        const LocalWavefunctions local = slice_wavefunctions(golden, wave_slice);
        const BlockSlice slab_slice = block_slice(golden.npt, cd.rank(), cd.size());
        std::vector<double> scratch(std::max(local.ng, std::size_t{1}));

        const std::array<double, 6> kinetic = call_kinetic(cd, golden, local, scratch);
        const std::array<double, 6> hartree = call_hartree(cd, golden, local, scratch);
        const std::array<double, 6> xc = call_xc(cd, golden, slab_slice);

        // Tr σ^har = −E_H/Ω（P_H = +E_H/(3Ω) > 0）。
        const double hartree_trace = hartree[0] + hartree[1] + hartree[2];
        EXPECT_NEAR(hartree_trace, -golden.hartree_energy / golden.volume, 1e-11)
            << name << "：Tr σ^har = −E_H/Ω";
        EXPECT_GT(golden.hartree_energy, 0.0) << "E_H 必须为正（本测试的 rho 非平凡）";

        // Tr σ^xc = 3(E_xc − ∫v_xcρ)/Ω（公式的对角组合，非 ∫ρv 单独）。
        const double xc_trace = xc[0] + xc[1] + xc[2];
        const double expected_xc =
            3.0 * (golden.exc_energy - golden.vxc_rho_integral) / golden.volume;
        EXPECT_NEAR(xc_trace, expected_xc, 1e-11) << name << "：Tr σ^xc";
        EXPECT_EQ(xc[3], 0.0);
        EXPECT_EQ(xc[4], 0.0);
        EXPECT_EQ(xc[5], 0.0);

        // 体变 FD 交叉：Tr σ = (1/Ω)∂E/∂lnΩ（对角平均的迹与六分量迹独立）。
        EXPECT_NEAR(kinetic[0] + kinetic[1] + kinetic[2], golden.trace_central_kinetic,
                    GOLDEN_CENTRAL_TOL)
            << name << "：Tr σ^kin vs 体变 FD";
        EXPECT_NEAR(hartree_trace, golden.trace_central_hartree, GOLDEN_CENTRAL_TOL)
            << name << "：Tr σ^har vs 体变 FD";
        EXPECT_NEAR(xc_trace, golden.trace_central_xc, GOLDEN_CENTRAL_TOL)
            << name << "：Tr σ^xc vs 体变 FD";
    }
}

// --- 硬门 3：立方对称锚点（report 验证策略 c）------------------------------------------------
TEST(StressAnchorTest, CubicSymmetry) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("cubic_symmetric"), golden));
    ASSERT_TRUE(golden.impose_cubic);
    const BlockSlice wave_slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWavefunctions local = slice_wavefunctions(golden, wave_slice);
    const BlockSlice slab_slice = block_slice(golden.npt, cd.rank(), cd.size());
    std::vector<double> scratch(std::max(local.ng, std::size_t{1}));

    const double tol = adm_test::select_tol(ANCHOR_SERIAL_TOL, ANCHOR_MPI_TOL);
    for (const std::array<double, 6>& values :
         {call_kinetic(cd, golden, local, scratch), call_hartree(cd, golden, local, scratch),
          call_xc(cd, golden, slab_slice)}) {
        // scale 按对角分量量级归一；近零非对角沿用同一绝对底语义，禁当对消量相对化。
        const double scale =
            std::max({1.0, std::abs(values[0]), std::abs(values[1]), std::abs(values[2])});
        EXPECT_NEAR(values[0], values[1], tol * scale);
        EXPECT_NEAR(values[0], values[2], tol * scale);
        EXPECT_NEAR(values[3], 0.0, tol * scale) << "立方对称：σ_yz = 0";
        EXPECT_NEAR(values[4], 0.0, tol * scale) << "立方对称：σ_xz = 0";
        EXPECT_NEAR(values[5], 0.0, tol * scale) << "立方对称：σ_xy = 0";
    }
}

// --- 硬门 4：原语（Voigt 序 + Σw + 空输入）--------------------------------------------------
TEST(StrainCouplingPrimitiveTest, VoigtOrderAndWeightSum) {
    std::array<double, 6> coupling{};
    const std::array<double, 3> direction{2.0, 3.0, 5.0};
    const std::array<double, 1> weight{1.0};
    const double weight_sum =
        adm::calc_strain_coupling_6(std::span<const double>(weight.data(), weight.size()),
                                    std::span<const double>(direction.data(), direction.size()),
                                    std::span<double>(coupling.data(), coupling.size()));
    EXPECT_DOUBLE_EQ(weight_sum, 1.0);
    EXPECT_DOUBLE_EQ(coupling[0], 4.0);
    EXPECT_DOUBLE_EQ(coupling[1], 9.0);
    EXPECT_DOUBLE_EQ(coupling[2], 25.0);
    EXPECT_DOUBLE_EQ(coupling[3], 15.0) << "yz";
    EXPECT_DOUBLE_EQ(coupling[4], 10.0) << "xz";
    EXPECT_DOUBLE_EQ(coupling[5], 6.0) << "xy";

    // 两个权重的叠加 + 零权重跳过（方向是 NaN 也不能污染结果）。
    const std::array<double, 2> weights{2.0, 0.0};
    const std::array<double, 6> directions{1.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
                                           0.0, 0.0};
    const double sum =
        adm::calc_strain_coupling_6(std::span<const double>(weights.data(), weights.size()),
                                    std::span<const double>(directions.data(), directions.size()),
                                    std::span<double>(coupling.data(), coupling.size()));
    EXPECT_DOUBLE_EQ(sum, 2.0);
    EXPECT_DOUBLE_EQ(coupling[0], 2.0);
    for (std::size_t component = 1; component < 6; ++component) {
        EXPECT_DOUBLE_EQ(coupling[component], 0.0);
    }

    // 空输入：全 0、返回 0。
    const double empty_sum =
        adm::calc_strain_coupling_6(std::span<const double>{}, std::span<const double>{},
                                    std::span<double>(coupling.data(), coupling.size()));
    EXPECT_DOUBLE_EQ(empty_sum, 0.0);
    for (const double value : coupling) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
}

// --- 硬门 5：解析锚点 a/b（均匀电子气 + 单原子/立方对称的最小集）----------------------------
TEST(StressAnchorTest, UniformElectronGasExchangeOnly) {
    const adm::CommunicationDomain cd;
    const double density = 0.8;                             // Bohr⁻³（均匀气）
    const double volume = 512.0;                            // Bohr³
    const std::size_t npt = 64;                             // 全局网格点数
    const double exchange_prefactor = -0.73855876638202234; // -(3/4)(3/π)^{1/3}

    const double density_root = std::cbrt(density);
    const double exc = exchange_prefactor * density_root;
    const double vxc = (4.0 / 3.0) * exc;
    const double exc_energy = volume * density * exc;
    const BlockSlice slab_slice = block_slice(npt, cd.rank(), cd.size());
    const std::vector<double> rho_full(npt, density);
    const std::vector<double> vxc_full(npt, vxc);
    const std::span<const double> rho_slab(rho_full.data() + slab_slice.start, slab_slice.size());
    const std::span<const double> vxc_slab(vxc_full.data() + slab_slice.start, slab_slice.size());

    std::array<double, 6> output{};
    const adm::StressStatus status =
        adm::calc_stress_xc(cd, exc_energy, vxc_slab, rho_slab, volume, npt,
                            std::span<double>(output.data(), output.size()));
    ASSERT_EQ(status, adm::StressStatus::OK);
    // σ_ii = −(1/3)·c·n^{4/3}（均匀气交换能的解析对角；非对角精确 0）。
    const double expected = -(1.0 / 3.0) * exchange_prefactor * density * density_root; // n^{4/3}
    const double tol = adm_test::select_tol(ANCHOR_SERIAL_TOL, ANCHOR_MPI_TOL);
    const double scale = std::max(1.0, std::abs(expected));
    for (std::size_t index = 0; index < 3; ++index) {
        EXPECT_NEAR(output[index], expected, tol * scale) << "均匀气对角 " << index;
    }
    for (std::size_t index = 3; index < 6; ++index) {
        EXPECT_DOUBLE_EQ(output[index], 0.0);
    }
}

TEST(StressAnchorTest, SymmetricKineticAndHartreeMinimalSet) {
    const adm::CommunicationDomain cd;
    const double volume = 64.0;
    // 六个 q = ±e_i（k=0）：Σ_G q_iq_j = 2δ_ij，非对角精确 0。
    const std::array<double, 18> directions{1.0, 0.0,  0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                            0.0, -1.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0, -1.0};
    const std::size_t ng = 6;
    const BlockSlice slice = block_slice(ng, cd.rank(), cd.size());

    // 动能：单带 f=2，|c|²=1/6 均匀 ⇒ Σw q_iq_j = 2/3·δ_ij，σ = −(1/Ω)·(2/3)δ_ij。
    std::vector<Complex> psi_local(slice.size(), Complex(1.0 / std::sqrt(6.0), 0.0));
    std::vector<double> q_local(slice.size() * 3);
    std::copy(directions.begin() + static_cast<std::ptrdiff_t>(slice.start * 3),
              directions.begin() + static_cast<std::ptrdiff_t>(slice.stop * 3), q_local.begin());
    const std::array<double, 1> occupation{2.0};
    std::vector<double> scratch(std::max(slice.size(), std::size_t{1}));
    std::array<double, 6> kinetic{};
    ASSERT_EQ(adm::calc_stress_kinetic(cd, occupation, psi_local, q_local, volume, scratch,
                                       std::span<double>(kinetic.data(), kinetic.size())),
              adm::StressStatus::OK);
    const double tol = adm_test::select_tol(ANCHOR_SERIAL_TOL, ANCHOR_MPI_TOL);
    const double kinetic_diagonal = -(2.0 / 3.0) / volume;
    const double kinetic_scale = std::max(1.0, std::abs(kinetic_diagonal));
    for (std::size_t index = 0; index < 3; ++index) {
        EXPECT_NEAR(kinetic[index], kinetic_diagonal, tol * kinetic_scale);
    }
    for (std::size_t index = 3; index < 6; ++index) {
        EXPECT_NEAR(kinetic[index], 0.0, tol * kinetic_scale);
    }

    // Hartree：G=±e_i 上 ρ=1，另加一个 G=0 的 ρ=7（必须被跳过）。
    // E_H = 2πΩ·6；权重 4π/G⁴ = 4π；耦合对角 = 4π·2；σ_ii = −E_H/Ω + 8π = −4π。
    const std::array<double, 21> g_full{0.0, 0.0, 0.0,  1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0,
                                        0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0,  0.0, 0.0, -1.0};
    const std::array<Complex, 7> rho_full{Complex(7.0, 0.0), Complex(1.0, 0.0), Complex(1.0, 0.0),
                                          Complex(1.0, 0.0), Complex(1.0, 0.0), Complex(1.0, 0.0),
                                          Complex(1.0, 0.0)};
    const BlockSlice g_slice = block_slice(7, cd.rank(), cd.size());
    std::vector<double> g_local(g_slice.size() * 3);
    std::copy(g_full.begin() + static_cast<std::ptrdiff_t>(g_slice.start * 3),
              g_full.begin() + static_cast<std::ptrdiff_t>(g_slice.stop * 3), g_local.begin());
    std::vector<Complex> rho_local(g_slice.size());
    std::copy(rho_full.begin() + static_cast<std::ptrdiff_t>(g_slice.start),
              rho_full.begin() + static_cast<std::ptrdiff_t>(g_slice.stop), rho_local.begin());
    std::vector<double> hartree_scratch(std::max(g_slice.size(), std::size_t{1}));
    const double hartree_energy = 2.0 * std::numbers::pi * volume * 6.0;
    std::array<double, 6> hartree{};
    ASSERT_EQ(adm::calc_stress_hartree(cd, rho_local, g_local, hartree_energy, volume,
                                       hartree_scratch,
                                       std::span<double>(hartree.data(), hartree.size())),
              adm::StressStatus::OK);
    const double hartree_diagonal = -4.0 * std::numbers::pi;
    const double scale = std::max(1.0, std::abs(hartree_diagonal));
    for (std::size_t index = 0; index < 3; ++index) {
        EXPECT_NEAR(hartree[index], hartree_diagonal, tol * scale);
    }
    for (std::size_t index = 3; index < 6; ++index) {
        EXPECT_NEAR(hartree[index], 0.0, tol * scale);
    }
    const double trace_expected = -hartree_energy / volume;
    const double trace_scale = std::max(1.0, std::abs(trace_expected));
    EXPECT_NEAR(hartree[0] + hartree[1] + hartree[2], trace_expected, tol * trace_scale);
}

// --- 硬门 6：G=0 精确跳过（漏跳会发散/污染）--------------------------------------------------
TEST(StressReductionTest, HartreeSkipsZeroVector) {
    const adm::CommunicationDomain cd;
    const double volume = 100.0;
    const std::array<double, 12> g_full{0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.5};
    const std::array<Complex, 4> rho_full{Complex(5.0, 0.0), Complex(0.4, -0.3), Complex(-0.2, 0.8),
                                          Complex(0.1, 0.5)};
    // E_H 由 G≠0 分量算得（G=0 不进入）。
    double expected_energy = 0.0;
    for (std::size_t index = 1; index < 4; ++index) {
        const double g2 = 1.5 * 1.5;
        expected_energy += std::norm(rho_full[index]) / g2;
    }
    expected_energy *= 2.0 * std::numbers::pi * volume;

    const BlockSlice slice = block_slice(4, cd.rank(), cd.size());
    std::vector<double> g_local(slice.size() * 3);
    std::copy(g_full.begin() + static_cast<std::ptrdiff_t>(slice.start * 3),
              g_full.begin() + static_cast<std::ptrdiff_t>(slice.stop * 3), g_local.begin());
    std::vector<Complex> rho_local(rho_full.begin() + static_cast<std::ptrdiff_t>(slice.start),
                                   rho_full.begin() + static_cast<std::ptrdiff_t>(slice.stop));
    std::vector<double> scratch(std::max(slice.size(), std::size_t{1}));
    std::array<double, 6> stress{};
    ASSERT_EQ(adm::calc_stress_hartree(cd, rho_local, g_local, expected_energy, volume, scratch,
                                       std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::OK);
    for (const double value : stress) {
        EXPECT_TRUE(std::isfinite(value)) << "G=0 未跳过会发散";
    }
    const double tol = adm_test::select_tol(ANCHOR_SERIAL_TOL, ANCHOR_MPI_TOL);
    const double trace_expected = -expected_energy / volume;
    const double trace_scale = std::max(1.0, std::abs(trace_expected));
    EXPECT_NEAR(stress[0] + stress[1] + stress[2], trace_expected, tol * trace_scale);
}

// --- 硬门 7：归约抗变异（缺 allreduce：P=2 只看本地部分和，P=1 看 0）--------------------------
TEST(StressReductionTest, GlobalReductionIsObservable) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("cubic_random"), golden));
    const BlockSlice slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWavefunctions local = slice_wavefunctions(golden, slice);
    std::vector<double> scratch(std::max(local.ng, std::size_t{1}));
    const std::array<double, 6> global = call_kinetic(cd, golden, local, scratch);

    // 本地部分和（只用本 rank 的 G 行）：缺 allreduce 时这就是内核返回的东西。
    std::array<double, 6> local_only{};
    for (std::size_t band = 0; band < golden.nband; ++band) {
        const double occupation = golden.occupation[band];
        for (std::size_t row = 0; row < local.ng; ++row) {
            const Complex coefficient = local.psi[band * local.ng + row];
            const double weight = occupation * std::norm(coefficient);
            const double* q_vector = local.g_shifted.data() + row * 3;
            local_only[0] += weight * q_vector[0] * q_vector[0];
            local_only[1] += weight * q_vector[1] * q_vector[1];
            local_only[2] += weight * q_vector[2] * q_vector[2];
            local_only[3] += weight * q_vector[1] * q_vector[2];
            local_only[4] += weight * q_vector[0] * q_vector[2];
            local_only[5] += weight * q_vector[0] * q_vector[1];
        }
    }
    for (double& value : local_only) {
        value *= -1.0 / golden.volume;
    }

    // 两秩以上时，本地部分和必须显著不等于全局值（缺 allreduce 的直接指纹）。
    if (cd.size() == 1 || local.ng == 0 || local.ng == golden.ng) {
        return; // P=1 或本 rank 无 G：本地即全局，无区分度。
    }
    double scale = 0.0;
    double difference = 0.0;
    for (std::size_t component = 0; component < 6; ++component) {
        scale = std::max(scale, std::abs(global[component]));
        difference = std::max(difference, std::abs(global[component] - local_only[component]));
    }
    EXPECT_GT(difference, REDUCTION_FINGERPRINT * std::max(scale, 1e-12))
        << "本地部分和与全局值几乎相同：本例在该分布下抓不到缺 allreduce";
}

// --- 硬门 8：空输入 / 形状守卫 / 非法值（ADR-0027 禁则 5）------------------------------------
TEST(StressGuardTest, EmptyAndBadInputs) {
    const adm::CommunicationDomain cd;
    std::array<double, 6> stress{};
    std::vector<double> scratch(4, 0.0);

    EXPECT_EQ(adm::calc_stress_kinetic(cd, std::span<const double>{}, std::span<const Complex>{},
                                       std::span<const double>{}, 8.0, std::span<double>{},
                                       std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::OK);
    for (const double value : stress) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }

    const std::array<double, 2> occupation{1.0, 2.0};
    std::vector<Complex> psi(3, Complex(1.0, 0.0)); // 不是 nband 的整数倍
    EXPECT_EQ(adm::calc_stress_kinetic(cd, occupation, psi, std::span<const double>{}, 8.0, scratch,
                                       std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);

    EXPECT_EQ(adm::calc_stress_kinetic(cd, occupation, psi, std::span<const double>{}, -1.0,
                                       scratch, std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_VALUE); // 体积先于形状校验（数值入参非法）

    const std::array<double, 4> bad_g{1.0, 0.0, 0.0, 0.0}; // 不是 3 的整数倍
    EXPECT_EQ(adm::calc_stress_hartree(cd, std::span<const Complex>{}, bad_g, 0.0, 8.0,
                                       std::span<double>{},
                                       std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);

    EXPECT_EQ(adm::calc_stress_hartree(cd, std::span<const Complex>{}, std::span<const double>{},
                                       0.0, -1.0, std::span<double>(scratch.data(), 0),
                                       std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_VALUE);

    const std::array<double, 2> rho_slab{1.0, 0.5};
    std::array<double, 3> vxc_slab{1.0, 2.0, 3.0};
    EXPECT_EQ(adm::calc_stress_xc(cd, 0.0, vxc_slab, rho_slab, 8.0, 2,
                                  std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_stress_xc(cd, 0.0, std::span<const double>(rho_slab.data(), 2),
                                  std::span<const double>(rho_slab.data(), 2), 8.0, 0,
                                  std::span<double>(stress.data(), stress.size())),
              adm::StressStatus::BAD_VALUE);
    EXPECT_EQ(adm::calc_stress_xc(cd, 0.0, std::span<const double>(rho_slab.data(), 2),
                                  std::span<const double>(rho_slab.data(), 2), 8.0, 2,
                                  std::span<double>(stress.data(), 5)),
              adm::StressStatus::BAD_SHAPE);
}

// --- 硬门 9：零热路径分配 + scratch 复用逐位 + 禁 ng×ng --------------------------------------
TEST(StressMemoryTest, ZeroAllocationAndScratchReuse) {
    const adm::CommunicationDomain cd;
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path("triclinic_general"), golden));
    const BlockSlice wave_slice = block_slice(golden.ng, cd.rank(), cd.size());
    const LocalWavefunctions local = slice_wavefunctions(golden, wave_slice);
    const BlockSlice slab_slice = block_slice(golden.npt, cd.rank(), cd.size());
    std::vector<double> scratch(std::max(local.ng, std::size_t{1}));
    std::array<double, 7> output{};

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        adm::calc_stress_kinetic(cd, golden.occupation, local.psi, local.g_shifted, golden.volume,
                                 scratch, std::span<double>(output.data(), 6));
        adm::calc_stress_hartree(cd, local.rho_g, local.g_cart, golden.hartree_energy,
                                 golden.volume, scratch, std::span<double>(output.data(), 6));
        adm::calc_stress_xc(
            cd, golden.exc_energy,
            std::span<const double>(golden.vxc_slab.data() + slab_slice.start, slab_slice.size()),
            std::span<const double>(golden.rho_slab.data() + slab_slice.start, slab_slice.size()),
            golden.volume, golden.npt, std::span<double>(output.data(), 6));
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "内核不分配内存（scratch/输出由调用方复用，禁 ng×ng）";

    // scratch 复用：灌脏值后必须与新鲜 scratch 逐位相同（内核不读旧内容）。
    std::vector<double> fresh(std::max(local.ng, std::size_t{1}), 0.0);
    std::vector<double> dirty(fresh.size(), DIRTY_SCRATCH_VALUE);
    const std::array<double, 6> reference = call_hartree(cd, golden, local, fresh);
    const std::array<double, 6> reused = call_hartree(cd, golden, local, dirty);
    for (std::size_t component = 0; component < 6; ++component) {
        EXPECT_EQ(reference[component], reused[component])
            << "scratch 旧内容被读入 component=" << component;
    }
}

} // namespace
