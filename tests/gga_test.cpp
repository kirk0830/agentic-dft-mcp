#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/gga.h"
#include "adm/scf/potential.h"

// BL-gga-02 的四道门（对应 Python `adm.scf.potential.calc_exc_vxc_gga_libxc`）：
//   1. 谱算子解析锚点：∇ρ / ∇·A 对本网格上精确的三角场（常系数）逐点吻合；
//   2. 同源 elementwise：`calc_exc_vxc_gga` 对 Python ctypes libxc（同一 libxc.so.15 7.2.1）
//      生成的 exc/vrho/vsigma golden（逐点求值，只允许末位差）；
//   3. 端到端同源：∇ρ → σ → libxc → 通量 → 散度 → 组装 整条管线对 Python
//      `calc_exc_vxc_gga_libxc` 的 exc/vxc golden（FFTW vs pocketfft，1e-12）；
//   4. FD 硬门：v_xc = δE_xc/δρ 的中心差分对解析 vrho − ∇·(2·vsigma·∇ρ)（离散自洽 ⇒ ~1e-10），
//      错漏散度项或因子 2 时误差 ~1e-3（见 Python 侧 test_potential_gga 的证据断言）。
//
// 布局：全 FFT 网格（nx·ny 根满长 stick），rank 只切 z-slab，故 golden 的 [iz][iy][ix] 展平
// 数组按 `plane_start[irank]·nx·ny` 切片即各 rank 的 slab，文件内容与 rank 数无关。

namespace {

using Complex = std::complex<double>;

//: 端到端 golden 判据（FFTW vs numpy pocketfft 的舍入，非逐位；同 rho_test）。
constexpr double PIPELINE_TOL = 1e-12;
//: 逐格点 elementwise 内核判据（同一 libxc 输入，逐点求值）。判据形态是 house norm
//: ``max|Δ|/max(1, max|expect|)``。**跨构建账（ADR-0050 A1.2 / ADR-0051 D5）**：C++ 侧 libxc 是
//: 源码构建、Python 侧 golden 由另一份构建生成 ⇒「同一 libxc.so.15 ⇒ 逐位相同（1e-15）」的
//: 前提对跨构建不成立。本机两端同一个 7.2.1 二进制实测逐位相同（rel = 0）；GGA 的 PBE 相关项
//: 含 σ/ρ 的有理+对数链与密度
//: 导数对消，跨构建预算按 ~数十 ulp 的放大算 ⇒ 取 1e-12（≈4500 ulp），仍比漏项/错系数的
//: O(1e-2..1e0) 偏离小 10 个数量级以上。**两档同值**：跨构建不是归约序，不走 select_tol 分档。
constexpr double ELEMENTWISE_TOL = 1e-12;
//: 解析锚点（网格上精确的三角场，谱导数为精确值）。
constexpr double ANALYTIC_TOL = 1e-12;
//: FD 硬门：解析 v_xc 与 δE/δρ 的绝对差（离散自洽，实测 ~1e-10）。
constexpr double FD_TOL = 1e-8;
constexpr double FD_STEP = 1e-5;
//: 真空判据，与 calc_exc_vxc_gga / calc_vxc_gga 的掩码逐字一致。
constexpr double OCCUPIED_THRESHOLD = 1e-14;
constexpr double PI = 3.14159265358979323846;

// --- 布局：全网格（stick 按全局棒号 ix*ngrid_y+iy 升序，长度均为 ngrid_z）-----------------
struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;
    std::vector<std::int32_t> stick_columns;
    std::vector<std::vector<std::size_t>> planes;
};

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

Layout make_full_layout(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    Layout layout;
    layout.ngrid_x = ngrid_x;
    layout.ngrid_y = ngrid_y;
    layout.ngrid_z = ngrid_z;
    std::vector<std::size_t> full(ngrid_z);
    for (std::size_t iplane = 0; iplane < ngrid_z; ++iplane) {
        full[iplane] = iplane;
    }
    for (std::int32_t column_x = 0; column_x < static_cast<std::int32_t>(ngrid_x); ++column_x) {
        for (std::int32_t column_y = 0; column_y < static_cast<std::int32_t>(ngrid_y); ++column_y) {
            layout.stick_columns.push_back(column_x);
            layout.stick_columns.push_back(column_y);
            layout.stick_len.push_back(ngrid_z);
            layout.planes.push_back(full);
        }
    }
    return layout;
}

adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

//: ADR-0079 D3：C++ 校验函数收 caller-owned owner 计数工作区（测试侧临时分配）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

// 本地系数行序 = 本 rank 持棒顺序（stick 内 iplane 连续），与 fft_grid_to_g 的 G 行同口径。
adm::PlanewaveParallelMapping make_mapping(const Layout& layout,
                                           const adm::FftGridRankPartition& part) {
    adm::PlanewaveParallelMapping map;
    if (part.ng_local == 0) {
        return map;
    }
    map.nk = 1;
    map.ngmax = part.ng_local;
    map.ng_per_k.assign(1, part.ng_local);
    map.g_miller_index.resize(part.ng_local * 3, 0);
    map.g_index_glb.resize(part.ng_local, 0);
    map.g_index_fft.resize(part.ng_local, 0);
    map.g_index_grid.resize(part.ng_local, 0);

    std::size_t local_row = 0;
    std::size_t global_ordinal = 0;
    std::size_t row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        const std::vector<std::size_t>& planes = layout.planes[istick];
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            global_ordinal += planes.size();
            continue;
        }
        const std::int32_t column_x = layout.stick_columns[istick * 2];
        const std::int32_t column_y = layout.stick_columns[istick * 2 + 1];
        for (const std::size_t iplane : planes) {
            map.g_miller_index[row * 3 + 0] = column_x;
            map.g_miller_index[row * 3 + 1] = column_y;
            map.g_miller_index[row * 3 + 2] = static_cast<std::int32_t>(iplane);
            map.g_index_glb[row] = static_cast<std::int32_t>(global_ordinal);
            map.g_index_fft[row] = static_cast<std::int32_t>(local_row * layout.ngrid_z + iplane);
            // g_index_grid = 列偏移 + iplane·nx·ny（x 最快，转置层的布局校验读它）。
            map.g_index_grid[row] = static_cast<std::int32_t>(
                static_cast<std::size_t>(column_y) * layout.ngrid_x +
                static_cast<std::size_t>(column_x) + iplane * plane_size(layout));
            row += 1;
            global_ordinal += 1;
        }
        local_row += 1;
    }
    return map;
}

// : 调用方 setup 期一次性装配：工作缓冲 + 转置 scratch + plan 缓存（ADR-0019 的用法示范）。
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

// 一次管线调用的全部 caller 预分配输出与 scratch（ADR-0019：热路径零堆分配）。
struct Fields {
    explicit Fields(std::size_t npt_loc)
        : gradient_x(npt_loc), gradient_y(npt_loc), gradient_z(npt_loc), sigma(npt_loc),
          exc(npt_loc), rho_derivative(npt_loc), sigma_derivative(npt_loc), flux_x(npt_loc),
          flux_y(npt_loc), flux_z(npt_loc), divergence(npt_loc), vxc(npt_loc),
          grid_scratch(npt_loc) {}

    std::vector<double> gradient_x;
    std::vector<double> gradient_y;
    std::vector<double> gradient_z;
    std::vector<double> sigma;
    std::vector<double> exc;
    std::vector<double> rho_derivative;
    std::vector<double> sigma_derivative;
    std::vector<double> flux_x;
    std::vector<double> flux_y;
    std::vector<double> flux_z;
    std::vector<double> divergence;
    std::vector<double> vxc;
    std::vector<Complex> rho_g;
    std::vector<Complex> component_g;
    std::vector<Complex> grid_scratch;
};

std::span<double> span_of(std::vector<double>& values) {
    return {values.data(), values.size()};
}

std::span<const double> const_span_of(const std::vector<double>& values) {
    return {values.data(), values.size()};
}

std::span<Complex> span_of(std::vector<Complex>& values) {
    return {values.data(), values.size()};
}

std::int32_t fft_frequency(std::int32_t index, std::size_t ngrid) {
    return index <= static_cast<std::int32_t>(ngrid / 2) ? index
                                                         : index - static_cast<std::int32_t>(ngrid);
}

// 倒格矢 g_cart[nk*ngmax*3]（Bohr⁻¹）：map 里的 Miller 指标是**无符号 FFT 下标**，
// 需过 fft_frequency 折成 (−ngrid/2, ngrid/2] 再乘倒格基本矢（与 Python g_cart 同口径）。
std::vector<double> make_g_cart(const Layout& layout, const adm::PlanewaveParallelMapping& map,
                                const std::vector<double>& reciprocal) {
    const std::size_t ngrid[3] = {layout.ngrid_x, layout.ngrid_y, layout.ngrid_z};
    std::vector<double> g_cart(map.nk * map.ngmax * 3, 0.0);
    for (std::size_t ig = 0; ig < map.nk * map.ngmax; ++ig) {
        double frequency[3] = {0.0, 0.0, 0.0};
        for (std::size_t component = 0; component < 3; ++component) {
            frequency[component] = static_cast<double>(
                fft_frequency(map.g_miller_index[ig * 3 + component], ngrid[component]));
        }
        for (std::size_t component = 0; component < 3; ++component) {
            double value = 0.0;
            for (std::size_t base = 0; base < 3; ++base) {
                value += frequency[base] * reciprocal[base * 3 + component];
            }
            g_cart[ig * 3 + component] = value;
        }
    }
    return g_cart;
}

struct Coordinates {
    double coordinate_x = 0.0;
    double coordinate_y = 0.0;
    double coordinate_z = 0.0;
};

// 解析锚点用的三角包装：本文件的三角调用都以 `... ;` 收尾，命名 lint 的声明提取会把
// `cosine_of(argument);` 误判成函数声明（段 'cos' 未登记），包装后声明名是长全称词。
double cosine_of(double argument) {
    return std::cos(argument);
}

double sine_of(double argument) {
    return std::sin(argument);
}

Coordinates coordinates_at(const Layout& layout, const adm::FftGridRankPartition& part,
                           std::size_t local_index) {
    const std::size_t plane = local_index / plane_size(layout);
    const std::size_t offset = local_index % plane_size(layout);
    const std::size_t grid_y = offset / layout.ngrid_x;
    const std::size_t grid_x = offset % layout.ngrid_x;
    const std::size_t grid_z = part.plane_start[part.irank] + plane;
    Coordinates at;
    at.coordinate_x = 2.0 * PI * static_cast<double>(grid_x) / static_cast<double>(layout.ngrid_x);
    at.coordinate_y = 2.0 * PI * static_cast<double>(grid_y) / static_cast<double>(layout.ngrid_y);
    at.coordinate_z = 2.0 * PI * static_cast<double>(grid_z) / static_cast<double>(layout.ngrid_z);
    return at;
}

// --- 管线各段（与 Python calc_exc_vxc_gga_libxc 的步骤一一对应）------------------------
void call_gradient(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                   const adm::PlanewaveParallelMapping& map, const Layout& layout,
                   const std::vector<double>& g_cart, std::span<const double> rho_slab,
                   Fields& fields, Workspace& work) {
    const std::size_t coefficient_count = map.nk * map.ngmax;
    fields.rho_g.assign(coefficient_count, Complex(0.0, 0.0));
    fields.component_g.assign(coefficient_count, Complex(0.0, 0.0));
    adm::calc_rho_gradient(
        cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
        std::span<const std::int32_t>(layout.stick_columns.data(), layout.stick_columns.size()),
        g_cart, rho_slab, span_of(fields.gradient_x), span_of(fields.gradient_y),
        span_of(fields.gradient_z), span_of(fields.rho_g), span_of(fields.component_g),
        span_of(fields.grid_scratch), work.slab_work, work.stick_work, work.send_buf, work.recv_buf,
        work.plans, work.validate_taken, work.validate_locals, work.validate_counts);
}

void evaluate_pipeline(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                       const adm::PlanewaveParallelMapping& map, const Layout& layout,
                       const std::vector<double>& g_cart, std::span<const double> rho_slab,
                       Fields& fields, Workspace& work) {
    call_gradient(cd, part, map, layout, g_cart, rho_slab, fields, work);
    adm::calc_gga_sigma(span_of(fields.gradient_x), span_of(fields.gradient_y),
                        span_of(fields.gradient_z), span_of(fields.sigma));
    adm::calc_exc_vxc_gga(rho_slab, const_span_of(fields.sigma), span_of(fields.exc),
                          span_of(fields.rho_derivative), span_of(fields.sigma_derivative));
    adm::calc_gga_flux(const_span_of(fields.sigma_derivative), const_span_of(fields.gradient_x),
                       const_span_of(fields.gradient_y), const_span_of(fields.gradient_z),
                       span_of(fields.flux_x), span_of(fields.flux_y), span_of(fields.flux_z));
    adm::calc_field_divergence(
        cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
        std::span<const std::int32_t>(layout.stick_columns.data(), layout.stick_columns.size()),
        g_cart, const_span_of(fields.flux_x), const_span_of(fields.flux_y),
        const_span_of(fields.flux_z), span_of(fields.divergence), span_of(fields.rho_g),
        span_of(fields.component_g), span_of(fields.grid_scratch), work.slab_work, work.stick_work,
        work.send_buf, work.recv_buf, work.plans, work.validate_taken, work.validate_locals,
        work.validate_counts);
    adm::calc_vxc_gga(rho_slab, const_span_of(fields.rho_derivative),
                      const_span_of(fields.divergence), span_of(fields.vxc));
}

// --- golden（tools/gen_xc_gga_golden.py 生成，见 tests/data/xc_gga/README.md）----------
struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t npt = 0;
    std::vector<double> reciprocal;
    std::vector<double> rho;
    std::vector<double> exc;
    std::vector<double> vxc;
    std::vector<double> sigma;
    std::vector<double> rho_derivative;
    std::vector<double> sigma_derivative;
};

std::string golden_path(const char* name) {
    return std::string(ADM_TEST_DATA_DIR) + "/xc_gga/" + name + ".txt";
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
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_doubles = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "ngrid") {
                golden.ngrid_x = read_size();
                golden.ngrid_y = read_size();
                golden.ngrid_z = read_size();
            } else if (key == "reciprocal") {
                golden.reciprocal = read_doubles(9);
            } else if (key == "npt") {
                golden.npt = read_size();
            } else if (key == "rho") {
                golden.rho = read_doubles(read_size());
            } else if (key == "exc") {
                golden.exc = read_doubles(read_size());
            } else if (key == "vxc") {
                golden.vxc = read_doubles(read_size());
            } else if (key == "sigma") {
                golden.sigma = read_doubles(read_size());
            } else if (key == "vrho") {
                golden.rho_derivative = read_doubles(read_size());
            } else if (key == "vsigma") {
                golden.sigma_derivative = read_doubles(read_size());
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.rho.size() == golden.npt && golden.npt > 0;
}

double relative_difference(std::span<const double> actual, std::span<const double> expect,
                           double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double reference = 1.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        largest = std::max(largest, std::abs(actual[index] - expect[index]));
        reference = std::max(reference, std::abs(expect[index]));
    }
    return largest / reference;
}

// 端到端 golden：从全局 [iz][iy][ix] 密度取本 rank 的 z-slab，跑整条管线比 exc/vxc。
void check_pipeline_golden(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name);
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.exc.size(), golden.npt);
    ASSERT_EQ(golden.vxc.size(), golden.npt);
    ASSERT_EQ(golden.reciprocal.size(), 9);

    const Layout layout = make_full_layout(golden.ngrid_x, golden.ngrid_y, golden.ngrid_z);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_EQ(layout.ngrid_x * layout.ngrid_y * layout.ngrid_z, golden.npt);

    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> g_cart = make_g_cart(layout, map, golden.reciprocal);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const std::size_t offset = part.plane_start[part.irank] * plane_size(layout);
    ASSERT_EQ(offset + npt_loc <= golden.npt, true);

    Workspace work(layout, part);
    Fields fields(npt_loc);
    const std::span<const double> rho_slab(golden.rho.data() + offset, npt_loc);
    evaluate_pipeline(cd, part, map, layout, g_cart, rho_slab, fields, work);

    double largest_exc = 0.0;
    double largest_vxc = 0.0;
    const double exc_difference = relative_difference(
        span_of(fields.exc), std::span<const double>(golden.exc.data() + offset, npt_loc),
        largest_exc);
    const double vxc_difference = relative_difference(
        span_of(fields.vxc), std::span<const double>(golden.vxc.data() + offset, npt_loc),
        largest_vxc);
    EXPECT_LE(exc_difference, PIPELINE_TOL) << name << "（P=" << cd.size() << "）exc 最大绝对差 "
                                            << largest_exc << "，相对 " << exc_difference;
    EXPECT_LE(vxc_difference, PIPELINE_TOL) << name << "（P=" << cd.size() << "）vxc 最大绝对差 "
                                            << largest_vxc << "，相对 " << vxc_difference;
}

// --- 门 1：谱算子解析锚点 --------------------------------------------------------------
TEST(GgaTest, GradientMatchesAnalyticCosine) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_full_layout(5, 5, 5);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> reciprocal{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const std::vector<double> g_cart = make_g_cart(layout, map, reciprocal);

    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);
    Fields fields(npt_loc);
    std::vector<double> rho(npt_loc, 0.0);
    for (std::size_t index = 0; index < npt_loc; ++index) {
        const double coordinate_x = coordinates_at(layout, part, index).coordinate_x;
        rho[index] = 1.0 + 0.4 * cosine_of(coordinate_x);
    }
    call_gradient(cd, part, map, layout, g_cart, const_span_of(rho), fields, work);

    double largest = 0.0;
    for (std::size_t index = 0; index < npt_loc; ++index) {
        const double coordinate_x = coordinates_at(layout, part, index).coordinate_x;
        const double expect_x = -0.4 * sine_of(coordinate_x);
        largest = std::max(largest, std::abs(fields.gradient_x[index] - expect_x));
        largest = std::max(largest, std::abs(fields.gradient_y[index]));
        largest = std::max(largest, std::abs(fields.gradient_z[index]));
    }
    EXPECT_LE(largest, ANALYTIC_TOL) << "∇ρ 对解析余弦的最大绝对差 " << largest;
}

TEST(GgaTest, DivergenceMatchesAnalyticField) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_full_layout(5, 5, 5);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> reciprocal{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const std::vector<double> g_cart = make_g_cart(layout, map, reciprocal);

    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);
    Fields fields(npt_loc);
    for (std::size_t index = 0; index < npt_loc; ++index) {
        const Coordinates at = coordinates_at(layout, part, index);
        // ∇·A = ∂_x(0.7cos(y+z)) + ∂_y(1.3sin(y)) + ∂_z(−0.9cos(2z)) = 1.3cos(y) + 1.8sin(2z)
        const double phase_y_plus_z = at.coordinate_y + at.coordinate_z;
        const double phase_y = at.coordinate_y;
        const double phase_two_z = 2.0 * at.coordinate_z;
        fields.flux_x[index] = 0.7 * cosine_of(phase_y_plus_z);
        fields.flux_y[index] = 1.3 * sine_of(phase_y);
        fields.flux_z[index] = -0.9 * cosine_of(phase_two_z);
    }
    auto divergence_of = [&](Fields& target) {
        adm::calc_field_divergence(
            cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
            std::span<const std::int32_t>(layout.stick_columns.data(), layout.stick_columns.size()),
            g_cart, const_span_of(target.flux_x), const_span_of(target.flux_y),
            const_span_of(target.flux_z), span_of(target.divergence), span_of(target.rho_g),
            span_of(target.component_g), span_of(target.grid_scratch), work.slab_work,
            work.stick_work, work.send_buf, work.recv_buf, work.plans, work.validate_taken,
            work.validate_locals, work.validate_counts);
    };
    fields.rho_g.assign(map.nk * map.ngmax, Complex(0.0, 0.0));
    fields.component_g.assign(map.nk * map.ngmax, Complex(0.0, 0.0));
    divergence_of(fields);

    double largest = 0.0;
    for (std::size_t index = 0; index < npt_loc; ++index) {
        const Coordinates at = coordinates_at(layout, part, index);
        const double phase_y = at.coordinate_y;
        const double phase_two_z = 2.0 * at.coordinate_z;
        const double expect = 1.3 * cosine_of(phase_y) + 1.8 * sine_of(phase_two_z);
        largest = std::max(largest, std::abs(fields.divergence[index] - expect));
    }
    EXPECT_LE(largest, ANALYTIC_TOL) << "∇·A 对解析场的最大绝对差 " << largest;

    // 常数场：G=0 分量的 iG=0，散度必须恒 0（不是"很小"）。
    std::fill(fields.flux_x.begin(), fields.flux_x.end(), 1.1);
    std::fill(fields.flux_y.begin(), fields.flux_y.end(), -2.2);
    std::fill(fields.flux_z.begin(), fields.flux_z.end(), 3.3);
    divergence_of(fields);
    double largest_constant = 0.0;
    for (std::size_t index = 0; index < npt_loc; ++index) {
        largest_constant = std::max(largest_constant, std::abs(fields.divergence[index]));
    }
    EXPECT_LE(largest_constant, ANALYTIC_TOL) << "常数场的散度应消失，实测 " << largest_constant;
}

// --- 门 2：elementwise 同源（C++ libxc ↔ Python ctypes libxc，同一 libxc.so.15）----------
TEST(GgaTest, ElementwiseKernelMatchesPythonGolden) {
    Golden golden;
    const std::string path = golden_path("pbe_elementwise");
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const std::size_t npt_count = golden.rho.size();
    ASSERT_EQ(golden.sigma.size(), npt_count);
    ASSERT_EQ(golden.exc.size(), npt_count);
    ASSERT_EQ(golden.rho_derivative.size(), npt_count);
    ASSERT_EQ(golden.sigma_derivative.size(), npt_count);

    std::vector<double> exc(npt_count, 0.0);
    std::vector<double> rho_derivative(npt_count, 0.0);
    std::vector<double> sigma_derivative(npt_count, 0.0);
    adm::calc_exc_vxc_gga(const_span_of(golden.rho), const_span_of(golden.sigma), span_of(exc),
                          span_of(rho_derivative), span_of(sigma_derivative));

    double largest_exc = 0.0;
    double largest_rho_derivative = 0.0;
    double largest_sigma_derivative = 0.0;
    EXPECT_LE(relative_difference(span_of(exc), const_span_of(golden.exc), largest_exc),
              ELEMENTWISE_TOL)
        << "exc 最大绝对差 " << largest_exc;
    EXPECT_LE(relative_difference(span_of(rho_derivative), const_span_of(golden.rho_derivative),
                                  largest_rho_derivative),
              ELEMENTWISE_TOL)
        << "vrho 最大绝对差 " << largest_rho_derivative;
    EXPECT_LE(relative_difference(span_of(sigma_derivative), const_span_of(golden.sigma_derivative),
                                  largest_sigma_derivative),
              ELEMENTWISE_TOL)
        << "vsigma 最大绝对差 " << largest_sigma_derivative;

    // 真空点（ρ ≤ 1e-14，golden 里放的是 0 / 1e-300 / 1e-15）三者都必须**精确** 0：掩码只此
    // 一处（1.1e-14、2e-14 在阈值之上，属占据侧边界，照常求值）。
    std::size_t vacuum_count = 0;
    for (std::size_t index = 0; index < npt_count; ++index) {
        if (!(golden.rho[index] > OCCUPIED_THRESHOLD)) {
            vacuum_count += 1;
            EXPECT_EQ(exc[index], 0.0) << "index=" << index;
            EXPECT_EQ(rho_derivative[index], 0.0) << "index=" << index;
            EXPECT_EQ(sigma_derivative[index], 0.0) << "index=" << index;
            EXPECT_EQ(golden.exc[index], 0.0) << "index=" << index;
        }
    }
    EXPECT_GT(vacuum_count, 0) << "golden 里应有真空点（含 1e-300 与 1.1e-14 两个边界）";

    // 分块调用与整数组调用逐位一致：块偏移不改变任何点的求值（逐点 elementwise）。
    std::vector<double> exc_split(npt_count, 0.0);
    std::vector<double> rho_derivative_split(npt_count, 0.0);
    std::vector<double> sigma_derivative_split(npt_count, 0.0);
    const std::size_t half = npt_count / 2;
    const std::size_t chunk = 37;
    for (std::size_t start = 0; start < npt_count; start += chunk) {
        const std::size_t count = std::min(chunk, npt_count - start);
        adm::calc_exc_vxc_gga(std::span<const double>(golden.rho.data() + start, count),
                              std::span<const double>(golden.sigma.data() + start, count),
                              std::span<double>(exc_split.data() + start, count),
                              std::span<double>(rho_derivative_split.data() + start, count),
                              std::span<double>(sigma_derivative_split.data() + start, count));
    }
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < npt_count; ++index) {
        if (exc_split[index] != exc[index] ||
            rho_derivative_split[index] != rho_derivative[index] ||
            sigma_derivative_split[index] != sigma_derivative[index]) {
            mismatches += 1;
        }
    }
    EXPECT_EQ(mismatches, 0) << "分块（chunk=" << chunk << "，半长 " << half
                             << "）与整数组调用的结果不一致";
}

// --- 门 3：端到端同源（∇ρ→σ→libxc→通量→散度→组装）--------------------------------------
TEST(GgaTest, PipelineMatchesPythonGolden) {
    const adm::CommunicationDomain cd;
    check_pipeline_golden("pbe_cubic5", cd);
}

TEST(GgaTest, VacuumMaskZeroesPipelineFields) {
    const adm::CommunicationDomain cd;
    check_pipeline_golden("pbe_cubic5_vacuum", cd);

    // 该 golden 的密度在真空点取 1e-15（<1e-14）：exc/vxc 必须精确 0，哪怕是谱散度把邻域
    // 通量抹到真空点上（这就是 vsigma 先掩码再求通量的理由）。
    Golden golden;
    const std::string path = golden_path("pbe_cubic5_vacuum");
    ASSERT_TRUE(load_golden(path, golden)) << path;
    const Layout layout = make_full_layout(golden.ngrid_x, golden.ngrid_y, golden.ngrid_z);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> g_cart = make_g_cart(layout, map, golden.reciprocal);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const std::size_t offset = part.plane_start[part.irank] * plane_size(layout);
    Workspace work(layout, part);
    Fields fields(npt_loc);
    evaluate_pipeline(cd, part, map, layout, g_cart,
                      std::span<const double>(golden.rho.data() + offset, npt_loc), fields, work);

    std::size_t vacuum_count = 0;
    for (std::size_t index = 0; index < npt_loc; ++index) {
        if (!(golden.rho[offset + index] > OCCUPIED_THRESHOLD)) {
            vacuum_count += 1;
            EXPECT_EQ(fields.exc[index], 0.0) << "exc index=" << index;
            EXPECT_EQ(fields.vxc[index], 0.0) << "vxc index=" << index;
            EXPECT_EQ(fields.sigma_derivative[index], 0.0) << "vsigma index=" << index;
        }
    }
    // 真空点按 z-slab 落在少数 rank 上：全局计数才有意义（不能用单 rank 的断言）。
    double local_vacuum = static_cast<double>(vacuum_count);
    double total_vacuum = 0.0;
    adm::allreduce(cd, &local_vacuum, &total_vacuum, 1);
    EXPECT_GT(total_vacuum, 0.0);
}

// --- 门 4：FD 硬门 v_xc = δE_xc/δρ（中心差分，P 个 rank 各钉自己 slab 的点）-------------
TEST(GgaTest, FiniteDifferenceMatchesPotential) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("pbe_cubic5");
    ASSERT_TRUE(load_golden(path, golden)) << path;

    const Layout layout = make_full_layout(golden.ngrid_x, golden.ngrid_y, golden.ngrid_z);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> g_cart = make_g_cart(layout, map, golden.reciprocal);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const std::size_t offset = part.plane_start[part.irank] * plane_size(layout);
    // 立方胞边长 2π（倒格基本矢 = 单位阵）⇒ volume = (2π)³。
    const double integration_weight = 8.0 * PI * PI * PI / static_cast<double>(golden.npt);

    Workspace work(layout, part);
    Fields fields(npt_loc);
    const std::vector<double> base_rho(golden.rho.begin() + static_cast<std::ptrdiff_t>(offset),
                                       golden.rho.begin() +
                                           static_cast<std::ptrdiff_t>(offset + npt_loc));
    std::vector<double> perturbed(npt_loc, 0.0);
    auto energy_of = [&](std::span<const double> rho_slab) {
        evaluate_pipeline(cd, part, map, layout, g_cart, rho_slab, fields, work);
        double local = 0.0;
        for (std::size_t index = 0; index < npt_loc; ++index) {
            local += rho_slab[index] * fields.exc[index];
        }
        local *= integration_weight;
        double total = 0.0;
        adm::allreduce(cd, &local, &total, 1);
        return total;
    };

    // 解析势取**未扰动**密度的一次求值（energy_of 会覆盖 fields，故先存一份）。
    energy_of(const_span_of(base_rho));
    const std::vector<double> analytic_vxc = fields.vxc;

    // 每个 rank 都走完整的全局扰动循环（集合调用次数必须各 rank 一致），只在自己 slab 内的
    // 格点上置 h。
    double largest = 0.0;
    double analytic_scale = 0.0;
    for (std::size_t point = 0; point < golden.npt; ++point) {
        const bool owned = point >= offset && point < offset + npt_loc;
        perturbed = base_rho;
        if (owned) {
            perturbed[point - offset] += FD_STEP;
        }
        const double energy_plus = energy_of(const_span_of(perturbed));
        if (owned) {
            perturbed[point - offset] -= 2.0 * FD_STEP;
        }
        const double energy_minus = energy_of(const_span_of(perturbed));
        if (!owned) {
            continue;
        }
        // 解析 v_xc 需要占据点；只有占据点才有非零势。
        ASSERT_TRUE(base_rho[point - offset] > OCCUPIED_THRESHOLD) << "point=" << point;
        // 能量 E = w·Σρ·ε（w 为格点权重）的中心差分；解析 v_xc 是 Σ 侧导数，故除回 w。
        const double finite_difference =
            (energy_plus - energy_minus) / (2.0 * FD_STEP * integration_weight);
        largest = std::max(largest, std::abs(finite_difference - analytic_vxc[point - offset]));
        analytic_scale = std::max(analytic_scale, std::abs(analytic_vxc[point - offset]));
    }
    EXPECT_LE(largest, FD_TOL) << "FD δE/δρ 与解析 v_xc 的最大绝对差 " << largest
                               << "（max|vxc|=" << analytic_scale << "，h=" << FD_STEP << "）";
}

// --- elementwise 锚点：σ 的标量收缩、通量的因子 2、组装与真空掩码 -------------------------
TEST(GgaTest, ElementwiseAssemblyAnchors) {
    const std::vector<double> gradient_x{1.0, 2.0};
    const std::vector<double> gradient_y{3.0, 4.0};
    const std::vector<double> gradient_z{0.0, -1.0};
    std::vector<double> sigma(2, 0.0);
    adm::calc_gga_sigma(const_span_of(gradient_x), const_span_of(gradient_y),
                        const_span_of(gradient_z), span_of(sigma));
    EXPECT_DOUBLE_EQ(sigma[0], 10.0); // 1² + 3² + 0²
    EXPECT_DOUBLE_EQ(sigma[1], 21.0); // 2² + 4² + 1²

    const std::vector<double> sigma_derivative{2.0, -3.0};
    std::vector<double> flux_x(2, 0.0);
    std::vector<double> flux_y(2, 0.0);
    std::vector<double> flux_z(2, 0.0);
    adm::calc_gga_flux(const_span_of(sigma_derivative), const_span_of(gradient_x),
                       const_span_of(gradient_y), const_span_of(gradient_z), span_of(flux_x),
                       span_of(flux_y), span_of(flux_z));
    EXPECT_DOUBLE_EQ(flux_x[0], 4.0);  // 2·2·1
    EXPECT_DOUBLE_EQ(flux_y[0], 12.0); // 2·2·3
    EXPECT_DOUBLE_EQ(flux_z[0], 0.0);
    EXPECT_DOUBLE_EQ(flux_x[1], -12.0);
    EXPECT_DOUBLE_EQ(flux_y[1], -24.0);
    EXPECT_DOUBLE_EQ(flux_z[1], 6.0); // 2·(−3)·(−1)

    // 真空掩码：ρ ≤ 1e-14（含 NaN）→ vxc 精确 0，即便 vrho/散度非零；ρ = 1.1e-14 在阈值之上
    // ⇒ 占据，照常取 vrho − 散度。
    const std::vector<double> rho{1.0,   1e-15,   0.0,
                                  1e-14, 1.1e-14, std::numeric_limits<double>::quiet_NaN()};
    const std::vector<double> rho_derivative{-0.5, -0.5, -0.5, -0.5, -0.5, -0.5};
    const std::vector<double> divergence{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    std::vector<double> vxc(6, 0.0);
    adm::calc_vxc_gga(const_span_of(rho), const_span_of(rho_derivative), const_span_of(divergence),
                      span_of(vxc));
    EXPECT_DOUBLE_EQ(vxc[0], -0.6);
    EXPECT_DOUBLE_EQ(vxc[4], -1.0);
    for (std::size_t index = 1; index < 4; ++index) {
        EXPECT_EQ(vxc[index], 0.0) << "index=" << index;
    }
    EXPECT_EQ(vxc[5], 0.0) << "NaN 密度必须按真空处理";
}

} // namespace
