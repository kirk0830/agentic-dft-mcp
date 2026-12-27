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
#include <stdexcept>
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

// BL-spin-02（GGA PBE nspin=2 能量 + 上下势）的四道门：
//   1. elementwise 解析锚点：σ[3] 的交错三分量、交叉通量的系数（2 与 1）、vxc 的总密度掩码；
//   2. elementwise 同源：`calc_exc_vxc_gga(2, ...)` 对 Python ctypes libxc（同一 libxc.so.15）
//      生成的 exc/vrho_up/vrho_down/vsigma golden（逐点求值，只允许末位差）；
//   3. 端到端同源：每自旋 ∇ρ → σ[3] → libxc nspin=2 → 交叉通量 → 每自旋散度 → v_up/v_down
//      对 Python `calc_exc_vxc_gga_spin_libxc` 的 golden（FFTW vs pocketfft，1e-12）；
//   4. **2-channel FD 硬门**：δE_xc/δρ_up 与 δE_xc/δρ_down 各自独立中心差分对解析 v_up/v_down
//      （离散自洽 ⇒ ~1e-9）；漏交叉项/错系数 2/漏散度/上下势交换的反证偏差 ≥1e4 倍容差。
//
// 布局：全 FFT 网格（nx·ny 根满长 stick），rank 只切 z-slab；golden 的 [iz][iy][ix] 展平数组
// 按 `plane_start[irank]·nx·ny` 切片即各 rank 的 slab，文件内容与 rank 数无关。自旋与 σ 通道
// 均为**每格点交错**（rho[point*nspin+channel]、sigma[point*3+component]）。

namespace {

using Complex = std::complex<double>;

//: 端到端 golden 判据（FFTW vs numpy pocketfft 的舍入，非逐位）。
constexpr double PIPELINE_TOL = 1e-12;
//: 逐格点 elementwise 内核判据（同一 libxc 输入，逐点求值）。判据形态是 house norm
//: ``max|Δ|/max(1, max|expect|)``。**跨构建账（ADR-0050 A1.2 / ADR-0051 D5）**：C++ 侧 libxc 是
//: 源码构建、Python 侧 golden 由另一份构建生成 ⇒「同一 libxc.so.15 ⇒ 逐位相同（1e-15）」的
//: 前提对跨构建不成立。本机两端同一个 7.2.1 二进制实测逐位相同（rel = 0）；GGA 的 PBE 相关项
//: 含 σ/ρ 的有理+对数链与密度
//: 导数对消，跨构建预算按 ~数十 ulp 的放大算 ⇒ 取 1e-12（≈4500 ulp），仍比漏项/错系数的
//: O(1e-2..1e0) 偏离小 10 个数量级以上。**两档同值**：跨构建不是归约序，不走 select_tol 分档。
constexpr double ELEMENTWISE_TOL = 1e-12;
//: ζ=0 退化判据：nspin=1 与 nspin=2 是 libxc 内**不同求值路径**。本机实测绝对差 <= 2.2e-16；
//: 两侧路径的舍入跨构建各自漂移 ⇒ 取 1e-12（实测值 ~4500 倍余量）。
constexpr double ZETA_ZERO_TOL = 1e-12;
//: 2-channel FD 硬门：解析势与 δE/δρ 的绝对差（实测 ~1e-9）。
constexpr double FD_TOL = 1e-8;
constexpr double FD_STEP = 1e-5;
//: 真空判据，与 calc_exc_vxc_gga(nspin) / calc_vxc_gga_spin 的掩码逐字一致。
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

// 调用方 setup 期一次性装配：工作缓冲 + 转置 scratch + plan 缓存（ADR-0019）。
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
        : gradient_up_x(npt_loc), gradient_up_y(npt_loc), gradient_up_z(npt_loc),
          gradient_down_x(npt_loc), gradient_down_y(npt_loc), gradient_down_z(npt_loc),
          sigma(3 * npt_loc), sigma_derivative(3 * npt_loc), exc(npt_loc),
          rho_derivative(2 * npt_loc), flux_up_x(npt_loc), flux_up_y(npt_loc), flux_up_z(npt_loc),
          flux_down_x(npt_loc), flux_down_y(npt_loc), flux_down_z(npt_loc), divergence_up(npt_loc),
          divergence_down(npt_loc), divergence(2 * npt_loc), vxc(2 * npt_loc),
          rho_interleaved(2 * npt_loc), grid_scratch(npt_loc) {}

    std::vector<double> gradient_up_x;
    std::vector<double> gradient_up_y;
    std::vector<double> gradient_up_z;
    std::vector<double> gradient_down_x;
    std::vector<double> gradient_down_y;
    std::vector<double> gradient_down_z;
    std::vector<double> sigma;
    std::vector<double> sigma_derivative;
    std::vector<double> exc;
    std::vector<double> rho_derivative;
    std::vector<double> flux_up_x;
    std::vector<double> flux_up_y;
    std::vector<double> flux_up_z;
    std::vector<double> flux_down_x;
    std::vector<double> flux_down_y;
    std::vector<double> flux_down_z;
    std::vector<double> divergence_up;
    std::vector<double> divergence_down;
    std::vector<double> divergence;
    std::vector<double> vxc;
    std::vector<double> rho_interleaved;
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

// --- 管线各段（与 Python calc_exc_vxc_gga_spin_libxc 的步骤一一对应）--------------------
void call_gradient(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                   const adm::PlanewaveParallelMapping& map, const Layout& layout,
                   const std::vector<double>& g_cart, std::span<const double> rho_slab,
                   std::span<double> gradient_x, std::span<double> gradient_y,
                   std::span<double> gradient_z, Fields& fields, Workspace& work) {
    const std::size_t coefficient_count = map.nk * map.ngmax;
    fields.rho_g.assign(coefficient_count, Complex(0.0, 0.0));
    fields.component_g.assign(coefficient_count, Complex(0.0, 0.0));
    adm::calc_rho_gradient(
        cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
        std::span<const std::int32_t>(layout.stick_columns.data(), layout.stick_columns.size()),
        g_cart, rho_slab, gradient_x, gradient_y, gradient_z, span_of(fields.rho_g),
        span_of(fields.component_g), span_of(fields.grid_scratch), work.slab_work, work.stick_work,
        work.send_buf, work.recv_buf, work.plans, work.validate_taken, work.validate_locals,
        work.validate_counts);
}

void call_divergence(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                     const adm::PlanewaveParallelMapping& map, const Layout& layout,
                     const std::vector<double>& g_cart, std::span<const double> field_x,
                     std::span<const double> field_y, std::span<const double> field_z,
                     std::span<double> divergence, Fields& fields, Workspace& work) {
    const std::size_t coefficient_count = map.nk * map.ngmax;
    fields.rho_g.assign(coefficient_count, Complex(0.0, 0.0));
    fields.component_g.assign(coefficient_count, Complex(0.0, 0.0));
    adm::calc_field_divergence(
        cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
        std::span<const std::int32_t>(layout.stick_columns.data(), layout.stick_columns.size()),
        g_cart, field_x, field_y, field_z, divergence, span_of(fields.rho_g),
        span_of(fields.component_g), span_of(fields.grid_scratch), work.slab_work, work.stick_work,
        work.send_buf, work.recv_buf, work.plans, work.validate_taken, work.validate_locals,
        work.validate_counts);
}

void evaluate_pipeline(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
                       const adm::PlanewaveParallelMapping& map, const Layout& layout,
                       const std::vector<double>& g_cart, std::span<const double> rho_up,
                       std::span<const double> rho_down, Fields& fields, Workspace& work) {
    const std::size_t point_count = fields.exc.size();
    call_gradient(cd, part, map, layout, g_cart, rho_up, span_of(fields.gradient_up_x),
                  span_of(fields.gradient_up_y), span_of(fields.gradient_up_z), fields, work);
    call_gradient(cd, part, map, layout, g_cart, rho_down, span_of(fields.gradient_down_x),
                  span_of(fields.gradient_down_y), span_of(fields.gradient_down_z), fields, work);
    // 谱算子按通道各调一次（单通道连续数组）；libxc/组装用每格点交错的 rho[point*2+channel]。
    for (std::size_t point = 0; point < point_count; ++point) {
        fields.rho_interleaved[point * 2 + 0] = rho_up[point];
        fields.rho_interleaved[point * 2 + 1] = rho_down[point];
    }
    adm::calc_gga_sigma_spin(
        const_span_of(fields.gradient_up_x), const_span_of(fields.gradient_up_y),
        const_span_of(fields.gradient_up_z), const_span_of(fields.gradient_down_x),
        const_span_of(fields.gradient_down_y), const_span_of(fields.gradient_down_z),
        span_of(fields.sigma));
    adm::calc_exc_vxc_gga(2, const_span_of(fields.rho_interleaved), const_span_of(fields.sigma),
                          span_of(fields.exc), span_of(fields.rho_derivative),
                          span_of(fields.sigma_derivative));
    adm::calc_gga_flux_spin(
        const_span_of(fields.sigma_derivative), const_span_of(fields.gradient_up_x),
        const_span_of(fields.gradient_up_y), const_span_of(fields.gradient_up_z),
        const_span_of(fields.gradient_down_x), const_span_of(fields.gradient_down_y),
        const_span_of(fields.gradient_down_z), span_of(fields.flux_up_x), span_of(fields.flux_up_y),
        span_of(fields.flux_up_z), span_of(fields.flux_down_x), span_of(fields.flux_down_y),
        span_of(fields.flux_down_z));
    call_divergence(cd, part, map, layout, g_cart, const_span_of(fields.flux_up_x),
                    const_span_of(fields.flux_up_y), const_span_of(fields.flux_up_z),
                    span_of(fields.divergence_up), fields, work);
    call_divergence(cd, part, map, layout, g_cart, const_span_of(fields.flux_down_x),
                    const_span_of(fields.flux_down_y), const_span_of(fields.flux_down_z),
                    span_of(fields.divergence_down), fields, work);
    for (std::size_t point = 0; point < point_count; ++point) {
        fields.divergence[point * 2 + 0] = fields.divergence_up[point];
        fields.divergence[point * 2 + 1] = fields.divergence_down[point];
    }
    adm::calc_vxc_gga_spin(const_span_of(fields.rho_interleaved),
                           const_span_of(fields.rho_derivative), const_span_of(fields.divergence),
                           span_of(fields.vxc));
}

// --- golden（tools/gen_xc_gga_spin_golden.py 生成）-------------------------------------
struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t npt = 0;
    std::vector<double> reciprocal;
    std::vector<double> rho_up;
    std::vector<double> rho_down;
    std::vector<double> sigma;
    std::vector<double> exc;
    std::vector<double> vxc_up;
    std::vector<double> vxc_down;
    std::vector<double> rho_derivative_up;
    std::vector<double> rho_derivative_down;
    std::vector<double> vsigma;
};

std::string golden_path(const char* name) {
    return std::string(ADM_TEST_DATA_DIR) + "/xc_gga_spin/" + name + ".txt";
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
            } else if (key == "rho_up") {
                golden.rho_up = read_doubles(read_size());
            } else if (key == "rho_down") {
                golden.rho_down = read_doubles(read_size());
            } else if (key == "sigma") {
                golden.sigma = read_doubles(read_size());
            } else if (key == "exc") {
                golden.exc = read_doubles(read_size());
            } else if (key == "vxc_up") {
                golden.vxc_up = read_doubles(read_size());
            } else if (key == "vxc_down") {
                golden.vxc_down = read_doubles(read_size());
            } else if (key == "vrho_up") {
                golden.rho_derivative_up = read_doubles(read_size());
            } else if (key == "vrho_down") {
                golden.rho_derivative_down = read_doubles(read_size());
            } else if (key == "vsigma") {
                golden.vsigma = read_doubles(read_size());
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.npt > 0 && golden.rho_up.size() == golden.npt &&
           golden.rho_down.size() == golden.npt && golden.exc.size() == golden.npt;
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

// 交错打包：golden 的 rho_up/rho_down 分列 → [point*nspin+channel]（libxc 通道契约）。
std::vector<double> interleave_density(const Golden& golden) {
    std::vector<double> rho(golden.npt * 2, 0.0);
    for (std::size_t point = 0; point < golden.npt; ++point) {
        rho[point * 2 + 0] = golden.rho_up[point];
        rho[point * 2 + 1] = golden.rho_down[point];
    }
    return rho;
}

// 端到端 golden：从全局 [iz][iy][ix] 密度取本 rank 的 z-slab，跑整条管线比 exc/v_up/v_down。
void check_pipeline_golden(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name);
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.exc.size(), golden.npt);
    ASSERT_EQ(golden.vxc_up.size(), golden.npt);
    ASSERT_EQ(golden.vxc_down.size(), golden.npt);
    ASSERT_EQ(golden.reciprocal.size(), 9);

    const Layout layout = make_full_layout(golden.ngrid_x, golden.ngrid_y, golden.ngrid_z);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_EQ(layout.ngrid_x * layout.ngrid_y * layout.ngrid_z, golden.npt);

    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> g_cart = make_g_cart(layout, map, golden.reciprocal);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const std::size_t offset = part.plane_start[part.irank] * plane_size(layout);
    ASSERT_LE(offset + npt_loc, golden.npt);

    Workspace work(layout, part);
    Fields fields(npt_loc);
    const std::span<const double> up_slab(golden.rho_up.data() + offset, npt_loc);
    const std::span<const double> down_slab(golden.rho_down.data() + offset, npt_loc);
    evaluate_pipeline(cd, part, map, layout, g_cart, up_slab, down_slab, fields, work);

    std::vector<double> vxc_up(npt_loc, 0.0);
    std::vector<double> vxc_down(npt_loc, 0.0);
    for (std::size_t index = 0; index < npt_loc; ++index) {
        vxc_up[index] = fields.vxc[index * 2 + 0];
        vxc_down[index] = fields.vxc[index * 2 + 1];
    }
    double largest_exc = 0.0;
    double largest_up = 0.0;
    double largest_down = 0.0;
    const double exc_difference = relative_difference(
        span_of(fields.exc), std::span<const double>(golden.exc.data() + offset, npt_loc),
        largest_exc);
    const double up_difference = relative_difference(
        span_of(vxc_up), std::span<const double>(golden.vxc_up.data() + offset, npt_loc),
        largest_up);
    const double down_difference = relative_difference(
        span_of(vxc_down), std::span<const double>(golden.vxc_down.data() + offset, npt_loc),
        largest_down);
    EXPECT_LE(exc_difference, PIPELINE_TOL) << name << "（P=" << cd.size() << "）exc 最大绝对差 "
                                            << largest_exc << "，相对 " << exc_difference;
    EXPECT_LE(up_difference, PIPELINE_TOL) << name << "（P=" << cd.size() << "）v_up 最大绝对差 "
                                           << largest_up << "，相对 " << up_difference;
    EXPECT_LE(down_difference, PIPELINE_TOL)
        << name << "（P=" << cd.size() << "）v_down 最大绝对差 " << largest_down << "，相对 "
        << down_difference;
}

// --- 门 1：elementwise 解析锚点 ---------------------------------------------------------
TEST(GgaSpinTest, ElementwiseAssemblyAnchors) {
    // 两个格点、上下通道与交叉项都非零（含负的 σ_ud）。
    const std::vector<double> up_x{1.0, 2.0};
    const std::vector<double> up_y{3.0, 4.0};
    const std::vector<double> up_z{0.0, -1.0};
    const std::vector<double> down_x{-1.0, 0.5};
    const std::vector<double> down_y{1.0, -2.0};
    const std::vector<double> down_z{2.0, 1.0};
    std::vector<double> sigma(6, 0.0);
    adm::calc_gga_sigma_spin(const_span_of(up_x), const_span_of(up_y), const_span_of(up_z),
                             const_span_of(down_x), const_span_of(down_y), const_span_of(down_z),
                             span_of(sigma));
    EXPECT_DOUBLE_EQ(sigma[0], 10.0); // 1² + 3² + 0²
    EXPECT_DOUBLE_EQ(sigma[1], 2.0);  // 1·(−1) + 3·1 + 0·2
    EXPECT_DOUBLE_EQ(sigma[2], 6.0);  // 1 + 1 + 4
    EXPECT_DOUBLE_EQ(sigma[3], 21.0); // 2² + 4² + 1
    EXPECT_DOUBLE_EQ(sigma[4], -8.0); // 2·0.5 + 4·(−2) + (−1)·1
    EXPECT_DOUBLE_EQ(sigma[5], 5.25); // 0.25 + 4 + 1

    // 交叉通量：A_up = 2·sigma_derivative_up_up·∇ρ_up + sigma_derivative_up_down·∇ρ_down（系数 2 与
    // 1）。
    const std::vector<double> sigma_derivative{2.0, -3.0, 0.5, 1.0, 0.25, -2.0};
    std::vector<double> flux_up_x(2, 0.0);
    std::vector<double> flux_up_y(2, 0.0);
    std::vector<double> flux_up_z(2, 0.0);
    std::vector<double> flux_down_x(2, 0.0);
    std::vector<double> flux_down_y(2, 0.0);
    std::vector<double> flux_down_z(2, 0.0);
    adm::calc_gga_flux_spin(const_span_of(sigma_derivative), const_span_of(up_x),
                            const_span_of(up_y), const_span_of(up_z), const_span_of(down_x),
                            const_span_of(down_y), const_span_of(down_z), span_of(flux_up_x),
                            span_of(flux_up_y), span_of(flux_up_z), span_of(flux_down_x),
                            span_of(flux_down_y), span_of(flux_down_z));
    EXPECT_DOUBLE_EQ(flux_up_x[0], 7.0);     // 2·2·1 + (−3)·(−1)
    EXPECT_DOUBLE_EQ(flux_up_y[0], 9.0);     // 2·2·3 + (−3)·1
    EXPECT_DOUBLE_EQ(flux_up_z[0], -6.0);    // 0 + (−3)·2
    EXPECT_DOUBLE_EQ(flux_down_x[0], -4.0);  // (−3)·1 + 2·0.5·(−1)
    EXPECT_DOUBLE_EQ(flux_down_y[0], -8.0);  // (−3)·3 + 2·0.5·1
    EXPECT_DOUBLE_EQ(flux_down_z[0], 2.0);   // 0 + 2·0.5·2
    EXPECT_DOUBLE_EQ(flux_up_x[1], 4.125);   // 2·1·2 + 0.25·0.5
    EXPECT_DOUBLE_EQ(flux_up_y[1], 7.5);     // 2·1·4 + 0.25·(−2)
    EXPECT_DOUBLE_EQ(flux_up_z[1], -1.75);   // 2·1·(−1) + 0.25·1
    EXPECT_DOUBLE_EQ(flux_down_x[1], -1.5);  // 0.25·2 + 2·(−2)·0.5
    EXPECT_DOUBLE_EQ(flux_down_y[1], 9.0);   // 0.25·4 + 2·(−2)·(−2)
    EXPECT_DOUBLE_EQ(flux_down_z[1], -4.25); // 0.25·(−1) + 2·(−2)·1

    // 总密度掩码：单通道低于阈值但总和高于 ⇒ 照算；NaN 总密度 ⇒ 与真空同路取 0。
    const std::vector<double> rho{1.0,
                                  0.5,
                                  0.0,
                                  0.6,
                                  1e-15,
                                  0.6,
                                  2e-14,
                                  0.0,
                                  1e-14,
                                  0.0,
                                  std::numeric_limits<double>::quiet_NaN(),
                                  1.0};
    const std::vector<double> rho_derivative{-0.5, -0.4, -0.3, -0.2, -0.1, -0.6,
                                             -0.7, -0.8, -0.9, -1.0, -1.1, -1.2};
    const std::vector<double> divergence{0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                                         0.7, 0.8, 0.9, 1.0, 1.1, 1.2};
    std::vector<double> vxc(12, 0.0);
    adm::calc_vxc_gga_spin(const_span_of(rho), const_span_of(rho_derivative),
                           const_span_of(divergence), span_of(vxc));
    EXPECT_DOUBLE_EQ(vxc[0], -0.6); // 占据：−0.5 − 0.1
    EXPECT_DOUBLE_EQ(vxc[1], -0.6); // 占据：−0.4 − 0.2
    EXPECT_DOUBLE_EQ(vxc[2], -0.6); // 下通道 0.6 占住该点（总密度判据）
    EXPECT_DOUBLE_EQ(vxc[3], -0.6);
    EXPECT_DOUBLE_EQ(vxc[4], -0.6); // up=1e-15 但总密度 0.6 > 1e-14 ⇒ 照算
    EXPECT_DOUBLE_EQ(vxc[5], -1.2); // 下通道 rho_derivative − divergence = −0.6 − 0.6
    EXPECT_DOUBLE_EQ(vxc[6], -1.4); // 2e-14 > 1e-14 ⇒ 占据
    EXPECT_DOUBLE_EQ(vxc[7], -1.6);
    EXPECT_EQ(vxc[8], 0.0); // 1e-14 不满足严格 >，真空
    EXPECT_EQ(vxc[9], 0.0);
    EXPECT_EQ(vxc[10], 0.0); // NaN 总密度按真空处理
    EXPECT_EQ(vxc[11], 0.0);

    // 空 slab：point_count = 0 时三个 elementwise 核不做任何事（也不越界）。
    std::vector<double> empty;
    adm::calc_gga_sigma_spin(const_span_of(empty), const_span_of(empty), const_span_of(empty),
                             const_span_of(empty), const_span_of(empty), const_span_of(empty),
                             span_of(empty));
    adm::calc_gga_flux_spin(const_span_of(empty), const_span_of(empty), const_span_of(empty),
                            const_span_of(empty), const_span_of(empty), const_span_of(empty),
                            const_span_of(empty), span_of(empty), span_of(empty), span_of(empty),
                            span_of(empty), span_of(empty), span_of(empty));
    adm::calc_vxc_gga_spin(const_span_of(empty), const_span_of(empty), const_span_of(empty),
                           span_of(empty));
    EXPECT_TRUE(empty.empty());
}

// --- 门 2：elementwise 同源（C++ libxc ↔ Python ctypes libxc，同一 libxc.so.15）----------
TEST(GgaSpinTest, ElementwiseKernelMatchesPythonGolden) {
    Golden golden;
    const std::string path = golden_path("pbe_spin_elementwise");
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    const std::size_t npt_count = golden.npt;
    ASSERT_EQ(golden.sigma.size(), 3 * npt_count);
    ASSERT_EQ(golden.rho_derivative_up.size(), npt_count);
    ASSERT_EQ(golden.rho_derivative_down.size(), npt_count);
    ASSERT_EQ(golden.vsigma.size(), 3 * npt_count);

    const std::vector<double> rho = interleave_density(golden);
    std::vector<double> exc(npt_count, 0.0);
    std::vector<double> rho_derivative(2 * npt_count, 0.0);
    std::vector<double> sigma_derivative(3 * npt_count, 0.0);
    adm::calc_exc_vxc_gga(2, const_span_of(rho), const_span_of(golden.sigma), span_of(exc),
                          span_of(rho_derivative), span_of(sigma_derivative));

    std::vector<double> rho_derivative_up(npt_count, 0.0);
    std::vector<double> rho_derivative_down(npt_count, 0.0);
    for (std::size_t point = 0; point < npt_count; ++point) {
        rho_derivative_up[point] = rho_derivative[point * 2 + 0];
        rho_derivative_down[point] = rho_derivative[point * 2 + 1];
    }
    double largest = 0.0;
    EXPECT_LE(relative_difference(span_of(exc), const_span_of(golden.exc), largest),
              ELEMENTWISE_TOL)
        << "exc 最大绝对差 " << largest;
    EXPECT_LE(relative_difference(span_of(rho_derivative_up),
                                  const_span_of(golden.rho_derivative_up), largest),
              ELEMENTWISE_TOL)
        << "rho_derivative_up 最大绝对差 " << largest;
    EXPECT_LE(relative_difference(span_of(rho_derivative_down),
                                  const_span_of(golden.rho_derivative_down), largest),
              ELEMENTWISE_TOL)
        << "rho_derivative_down 最大绝对差 " << largest;
    EXPECT_LE(relative_difference(span_of(sigma_derivative), const_span_of(golden.vsigma), largest),
              ELEMENTWISE_TOL)
        << "vsigma 最大绝对差 " << largest;

    // 真空锚点（golden 的 [3]=0/0、[9]=1e-300/0、[21]=1e-15/1e-15）：exc/rho_derivative/vsigma 精确
    // 0。 [55]=1.1e-14/0、[99]=2e-14/0 在阈值之上属占据侧，必须非零。
    for (const std::size_t index : {3U, 9U, 21U}) {
        EXPECT_EQ(exc[index], 0.0) << "index=" << index;
        EXPECT_EQ(rho_derivative[index * 2 + 0], 0.0) << "index=" << index;
        EXPECT_EQ(rho_derivative[index * 2 + 1], 0.0) << "index=" << index;
        for (std::size_t component = 0; component < 3; ++component) {
            EXPECT_EQ(sigma_derivative[index * 3 + component], 0.0) << "index=" << index;
        }
        EXPECT_EQ(golden.exc[index], 0.0) << "index=" << index;
    }
    for (const std::size_t index : {55U, 99U}) {
        EXPECT_GT(golden.rho_up[index] + golden.rho_down[index], OCCUPIED_THRESHOLD);
        EXPECT_NE(exc[index], 0.0) << "index=" << index;
        EXPECT_TRUE(std::isfinite(exc[index])) << "index=" << index;
    }

    // 单通道低于阈值但总密度高于：占据，两通道的 rho_derivative/vsigma 都有限（不是每自旋掩码）。
    const std::vector<double> mixed_rho{1e-15, 0.6, 0.6, 1e-15};
    const std::vector<double> mixed_sigma{0.4, 0.1, 0.3, 0.4, 0.1, 0.3};
    std::vector<double> mixed_exc(2, 0.0);
    std::vector<double> mixed_rho_derivative(4, 0.0);
    std::vector<double> mixed_vsigma(6, 0.0);
    adm::calc_exc_vxc_gga(2, const_span_of(mixed_rho), const_span_of(mixed_sigma),
                          span_of(mixed_exc), span_of(mixed_rho_derivative), span_of(mixed_vsigma));
    EXPECT_NE(mixed_exc[0], 0.0);
    EXPECT_NE(mixed_exc[1], 0.0);
    for (const double value : mixed_rho_derivative) {
        EXPECT_TRUE(std::isfinite(value));
    }

    // 分块调用与整数组调用逐位一致（块偏移不改变任何点的求值；libxc 只做逐点运算）。
    std::vector<double> exc_split(npt_count, 0.0);
    std::vector<double> rho_derivative_split(2 * npt_count, 0.0);
    std::vector<double> sigma_derivative_split(3 * npt_count, 0.0);
    const std::size_t chunk = 37;
    for (std::size_t start = 0; start < npt_count; start += chunk) {
        const std::size_t count = std::min(chunk, npt_count - start);
        adm::calc_exc_vxc_gga(
            2, std::span<const double>(rho.data() + start * 2, count * 2),
            std::span<const double>(golden.sigma.data() + start * 3, count * 3),
            std::span<double>(exc_split.data() + start, count),
            std::span<double>(rho_derivative_split.data() + start * 2, count * 2),
            std::span<double>(sigma_derivative_split.data() + start * 3, count * 3));
    }
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < npt_count; ++index) {
        mismatches += exc_split[index] != exc[index] ? 1 : 0;
        for (std::size_t channel = 0; channel < 2; ++channel) {
            mismatches +=
                rho_derivative_split[index * 2 + channel] != rho_derivative[index * 2 + channel]
                    ? 1
                    : 0;
        }
        for (std::size_t component = 0; component < 3; ++component) {
            mismatches += sigma_derivative_split[index * 3 + component] !=
                                  sigma_derivative[index * 3 + component]
                              ? 1
                              : 0;
        }
    }
    EXPECT_EQ(mismatches, 0) << "分块（chunk=" << chunk << "）与整数组调用的结果不一致";

    // nspin=1 重载与非自旋重载逐位一致（同一求值路径，块边界也相同）。
    std::vector<double> sigma_up_up(npt_count, 0.0);
    for (std::size_t point = 0; point < npt_count; ++point) {
        sigma_up_up[point] = golden.sigma[point * 3 + 0];
    }
    std::vector<double> plain_exc(npt_count, 0.0);
    std::vector<double> plain_rho_derivative(npt_count, 0.0);
    std::vector<double> plain_vsigma(npt_count, 0.0);
    std::vector<double> spin_exc(npt_count, 0.0);
    std::vector<double> spin_rho_derivative(npt_count, 0.0);
    std::vector<double> spin_vsigma(npt_count, 0.0);
    adm::calc_exc_vxc_gga(const_span_of(golden.rho_up), const_span_of(sigma_up_up),
                          span_of(plain_exc), span_of(plain_rho_derivative), span_of(plain_vsigma));
    adm::calc_exc_vxc_gga(1, const_span_of(golden.rho_up), const_span_of(sigma_up_up),
                          span_of(spin_exc), span_of(spin_rho_derivative), span_of(spin_vsigma));
    std::size_t identity_mismatches = 0;
    for (std::size_t index = 0; index < npt_count; ++index) {
        identity_mismatches += plain_exc[index] != spin_exc[index] ? 1 : 0;
        identity_mismatches += plain_rho_derivative[index] != spin_rho_derivative[index] ? 1 : 0;
        identity_mismatches += plain_vsigma[index] != spin_vsigma[index] ? 1 : 0;
    }
    EXPECT_EQ(identity_mismatches, 0) << "nspin=1 重载必须与非自旋重载逐位一致";
}

// --- ζ=0 退化与校验（无 FFT，纯 libxc 契约）--------------------------------------------
TEST(GgaSpinTest, ZetaZeroReducesToUnpolarized) {
    // ρ_up = ρ_down = ρ/2、σ_uu = σ_ud = σ_dd = σ/4 ⇒ 与非极化 GGA 的 exc/rho_derivative 一致。
    for (const double density : {0.3, 0.8, 2.0}) {
        for (const double sigma : {0.0, 0.3, 2.0}) {
            const std::vector<double> spin_rho{density / 2.0, density / 2.0};
            const std::vector<double> spin_sigma{sigma / 4.0, sigma / 4.0, sigma / 4.0};
            std::vector<double> spin_exc(1, 0.0);
            std::vector<double> spin_rho_derivative(2, 0.0);
            std::vector<double> spin_vsigma(3, 0.0);
            adm::calc_exc_vxc_gga(2, const_span_of(spin_rho), const_span_of(spin_sigma),
                                  span_of(spin_exc), span_of(spin_rho_derivative),
                                  span_of(spin_vsigma));
            std::vector<double> plain_exc(1, 0.0);
            std::vector<double> plain_rho_derivative(1, 0.0);
            std::vector<double> plain_vsigma(1, 0.0);
            const std::vector<double> plain_rho{density};
            const std::vector<double> plain_sigma{sigma};
            adm::calc_exc_vxc_gga(const_span_of(plain_rho), const_span_of(plain_sigma),
                                  span_of(plain_exc), span_of(plain_rho_derivative),
                                  span_of(plain_vsigma));
            EXPECT_NEAR(spin_exc[0], plain_exc[0], ZETA_ZERO_TOL)
                << "ρ=" << density << " σ=" << sigma;
            EXPECT_NEAR(spin_rho_derivative[0], plain_rho_derivative[0], ZETA_ZERO_TOL)
                << "ρ=" << density << " σ=" << sigma;
            EXPECT_NEAR(spin_rho_derivative[1], plain_rho_derivative[0], ZETA_ZERO_TOL)
                << "ρ=" << density << " σ=" << sigma;
        }
    }
}

TEST(GgaSpinTest, ValidationThrowsWithoutAbort) {
    const std::vector<double> rho{0.8, 0.4};
    const std::vector<double> sigma{0.1, 0.0, 0.2};
    std::vector<double> exc(1, 0.0);
    std::vector<double> rho_derivative(2, 0.0);
    std::vector<double> vsigma(3, 0.0);
    // nspin ∉ {1, 2}：libxc 会 assert 中止进程，必须在 init 之前拒绝。
    EXPECT_THROW(adm::calc_exc_vxc_gga(3, const_span_of(rho), const_span_of(sigma), span_of(exc),
                                       span_of(rho_derivative), span_of(vsigma)),
                 std::invalid_argument);
    EXPECT_THROW(adm::calc_exc_vxc_gga(0, const_span_of(rho), const_span_of(sigma), span_of(exc),
                                       span_of(rho_derivative), span_of(vsigma)),
                 std::invalid_argument);
    // 尺寸不符（nspin=2 配 1 通道 rho、或 σ 只有 1 分量）。
    std::vector<double> short_rho(1, 0.8);
    std::vector<double> short_sigma(1, 0.1);
    EXPECT_THROW(adm::calc_exc_vxc_gga(2, const_span_of(short_rho), const_span_of(sigma),
                                       span_of(exc), span_of(rho_derivative), span_of(vsigma)),
                 std::invalid_argument);
    EXPECT_THROW(adm::calc_exc_vxc_gga(2, const_span_of(rho), const_span_of(short_sigma),
                                       span_of(exc), span_of(rho_derivative), span_of(vsigma)),
                 std::invalid_argument);
    // 空 slab 合法（不抛、不越界）。
    std::vector<double> empty;
    EXPECT_NO_THROW(adm::calc_exc_vxc_gga(2, const_span_of(empty), const_span_of(empty),
                                          span_of(empty), span_of(empty), span_of(empty)));

    // 尺寸**自洽**的非法 nspin：数组长度按契约公式给足（rho/vrho = nspin·npt、
    // sigma/vsigma = sigma_channels·npt、exc = npt），尺寸校验放行 ⇒ 唯一拦截点是
    // xc_func_init 之前的 nspin 白名单。移除白名单后 libxc init 会对 nspin ∉ {1,2}
    // assert 中止进程（exit 134），故本用例以「不 abort + 抛 invalid_argument」独立钉住
    // 白名单的必要性（上面的旧用例尺寸不符，先被尺寸校验拦下，无法区分白名单是否还在）。
    constexpr std::size_t CONSISTENT_POINTS = 4;
    for (const int invalid_nspin : {3, 0, 4}) {
        const std::size_t channels = static_cast<std::size_t>(invalid_nspin);
        const std::size_t sigma_channels = channels * (channels + 1) / 2;
        std::vector<double> consistent_rho(channels * CONSISTENT_POINTS, 0.2);
        std::vector<double> consistent_sigma(sigma_channels * CONSISTENT_POINTS, 0.1);
        std::vector<double> consistent_exc(CONSISTENT_POINTS, 0.0);
        std::vector<double> consistent_rho_derivative(channels * CONSISTENT_POINTS, 0.0);
        std::vector<double> consistent_vsigma(sigma_channels * CONSISTENT_POINTS, 0.0);
        EXPECT_THROW(adm::calc_exc_vxc_gga(invalid_nspin, const_span_of(consistent_rho),
                                           const_span_of(consistent_sigma), span_of(consistent_exc),
                                           span_of(consistent_rho_derivative),
                                           span_of(consistent_vsigma)),
                     std::invalid_argument)
            << "尺寸自洽的非法 nspin=" << invalid_nspin << " 必须在 init 前拒绝";
    }
    // nspin=-1 同样由白名单拒绝（尺寸无法「自洽」：nspin·npt 在 size_t 下溢出，白名单
    // 先于尺寸校验命中）。
    EXPECT_THROW(adm::calc_exc_vxc_gga(-1, const_span_of(rho), const_span_of(sigma), span_of(exc),
                                       span_of(rho_derivative), span_of(vsigma)),
                 std::invalid_argument);
}

// --- 门 3：端到端同源（每自旋 ∇ρ → σ[3] → libxc nspin=2 → 交叉通量 → 每自旋散度）--------
TEST(GgaSpinTest, PipelineMatchesPythonGolden) {
    const adm::CommunicationDomain cd;
    check_pipeline_golden("pbe_spin_cubic5", cd);
}

TEST(GgaSpinTest, VacuumMaskZeroesSpinPipelineFields) {
    const adm::CommunicationDomain cd;
    check_pipeline_golden("pbe_spin_cubic5_vacuum", cd);

    // golden 的真空点两通道都是 1e-15（总密度 2e-15 < 1e-14）：exc 与两个通道的 vxc 精确 0。
    Golden golden;
    const std::string path = golden_path("pbe_spin_cubic5_vacuum");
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
                      std::span<const double>(golden.rho_up.data() + offset, npt_loc),
                      std::span<const double>(golden.rho_down.data() + offset, npt_loc), fields,
                      work);

    std::size_t vacuum_count = 0;
    for (std::size_t index = 0; index < npt_loc; ++index) {
        const double total = golden.rho_up[offset + index] + golden.rho_down[offset + index];
        if (!(total > OCCUPIED_THRESHOLD)) {
            vacuum_count += 1;
            EXPECT_EQ(fields.exc[index], 0.0) << "exc index=" << index;
            EXPECT_EQ(fields.vxc[index * 2 + 0], 0.0) << "v_up index=" << index;
            EXPECT_EQ(fields.vxc[index * 2 + 1], 0.0) << "v_down index=" << index;
        }
    }
    // 真空点按 z-slab 落在少数 rank 上：全局计数才有意义（不能用单 rank 的断言）。
    double local_vacuum = static_cast<double>(vacuum_count);
    double total_vacuum = 0.0;
    adm::allreduce(cd, &local_vacuum, &total_vacuum, 1);
    EXPECT_GT(total_vacuum, 0.0);
}

// --- 门 4：2-channel FD 硬门（P 个 rank 各钉自己 slab 的格点，两通道独立扰动）-------------
TEST(GgaSpinTest, TwoChannelFiniteDifferenceMatchesPotential) {
    const adm::CommunicationDomain cd;
    Golden golden;
    const std::string path = golden_path("pbe_spin_cubic5");
    ASSERT_TRUE(load_golden(path, golden)) << path;

    const Layout layout = make_full_layout(golden.ngrid_x, golden.ngrid_y, golden.ngrid_z);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::vector<double> g_cart = make_g_cart(layout, map, golden.reciprocal);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const std::size_t offset = part.plane_start[part.irank] * plane_size(layout);
    // 立方胞边长 2π（倒格基本矢 = 单位阵）⇒ volume = (2π)³。
    const double integration_weight = 8.0 * PI * PI * PI / static_cast<double>(golden.npt);

    const std::vector<double> base_up(golden.rho_up.begin() + static_cast<std::ptrdiff_t>(offset),
                                      golden.rho_up.begin() +
                                          static_cast<std::ptrdiff_t>(offset + npt_loc));
    const std::vector<double> base_down(
        golden.rho_down.begin() + static_cast<std::ptrdiff_t>(offset),
        golden.rho_down.begin() + static_cast<std::ptrdiff_t>(offset + npt_loc));
    Workspace work(layout, part);
    Fields fields(npt_loc);
    std::vector<double> perturbed_up(npt_loc, 0.0);
    std::vector<double> perturbed_down(npt_loc, 0.0);
    auto energy_of = [&](std::span<const double> rho_up, std::span<const double> rho_down) {
        evaluate_pipeline(cd, part, map, layout, g_cart, rho_up, rho_down, fields, work);
        double local = 0.0;
        for (std::size_t point = 0; point < npt_loc; ++point) {
            local += (rho_up[point] + rho_down[point]) * fields.exc[point];
        }
        local *= integration_weight;
        double total = 0.0;
        adm::allreduce(cd, &local, &total, 1);
        return total;
    };

    // 解析势取**未扰动**密度的一次求值（energy_of 会覆盖 fields，故先存一份）。
    energy_of(const_span_of(base_up), const_span_of(base_down));
    const std::vector<double> analytic_vxc = fields.vxc;

    // 每个 rank 都走完整的全局扰动循环（集合调用次数各 rank 一致），只在自己 slab 内的
    // 格点上置 h；两个自旋通道**各自独立**扰动（这是 nspin=2 独有的硬门）。
    double largest = 0.0;
    double analytic_scale = 0.0;
    std::size_t checked = 0;
    for (std::size_t point = 0; point < golden.npt; ++point) {
        const bool owned = point >= offset && point < offset + npt_loc;
        for (std::size_t channel = 0; channel < 2; ++channel) {
            perturbed_up = base_up;
            perturbed_down = base_down;
            std::vector<double>& target = channel == 0 ? perturbed_up : perturbed_down;
            if (owned) {
                target[point - offset] += FD_STEP;
            }
            const double energy_plus =
                energy_of(const_span_of(perturbed_up), const_span_of(perturbed_down));
            if (owned) {
                target[point - offset] -= 2.0 * FD_STEP;
            }
            const double energy_minus =
                energy_of(const_span_of(perturbed_up), const_span_of(perturbed_down));
            if (!owned) {
                continue;
            }
            const double rho_total = base_up[point - offset] + base_down[point - offset];
            ASSERT_GT(rho_total, OCCUPIED_THRESHOLD) << "point=" << point;
            const double finite_difference =
                (energy_plus - energy_minus) / (2.0 * FD_STEP * integration_weight);
            const double analytic = analytic_vxc[(point - offset) * 2 + channel];
            largest = std::max(largest, std::abs(finite_difference - analytic));
            analytic_scale = std::max(analytic_scale, std::abs(analytic));
            checked += 1;
        }
    }
    EXPECT_GT(checked, 0);
    EXPECT_LE(largest, FD_TOL) << "FD δE/δρ_σ 与解析 v_σ 的最大绝对差 " << largest
                               << "（max|v|=" << analytic_scale << "，h=" << FD_STEP << "，检查 "
                               << checked << " 个 (点,通道)）";

    // 反证量级：漏散度 / 漏交叉项 / 错系数 2 / 上下势交换，四条偏差都必须远大于 FD 容差。
    const double scale_bound = 1e4 * FD_TOL * std::max(1.0, analytic_scale);
    double missing_divergence = 0.0;
    for (std::size_t index = 0; index < npt_loc * 2; ++index) {
        missing_divergence = std::max(missing_divergence,
                                      std::abs(fields.rho_derivative[index] - analytic_vxc[index]));
    }
    // 漏交叉项：A_up 只留 2·sigma_derivative_up_up·∇ρ_up（丢掉 sigma_derivative_up_down·∇ρ_down）。
    std::vector<double> crossless_flux_up_x(npt_loc, 0.0);
    std::vector<double> crossless_flux_up_y(npt_loc, 0.0);
    std::vector<double> crossless_flux_up_z(npt_loc, 0.0);
    std::vector<double> flux_up_half_x(npt_loc, 0.0);
    std::vector<double> flux_up_half_y(npt_loc, 0.0);
    std::vector<double> flux_up_half_z(npt_loc, 0.0);
    for (std::size_t point = 0; point < npt_loc; ++point) {
        const double sigma_derivative_up_up = fields.sigma_derivative[point * 3 + 0];
        const double sigma_derivative_up_down = fields.sigma_derivative[point * 3 + 1];
        crossless_flux_up_x[point] = 2.0 * sigma_derivative_up_up * fields.gradient_up_x[point];
        crossless_flux_up_y[point] = 2.0 * sigma_derivative_up_up * fields.gradient_up_y[point];
        crossless_flux_up_z[point] = 2.0 * sigma_derivative_up_up * fields.gradient_up_z[point];
        flux_up_half_x[point] = sigma_derivative_up_up * fields.gradient_up_x[point] +
                                sigma_derivative_up_down * fields.gradient_down_x[point];
        flux_up_half_y[point] = sigma_derivative_up_up * fields.gradient_up_y[point] +
                                sigma_derivative_up_down * fields.gradient_down_y[point];
        flux_up_half_z[point] = sigma_derivative_up_up * fields.gradient_up_z[point] +
                                sigma_derivative_up_down * fields.gradient_down_z[point];
    }
    std::vector<double> divergence_no_cross(npt_loc, 0.0);
    call_divergence(cd, part, map, layout, g_cart, const_span_of(crossless_flux_up_x),
                    const_span_of(crossless_flux_up_y), const_span_of(crossless_flux_up_z),
                    span_of(divergence_no_cross), fields, work);
    double missing_cross = 0.0;
    for (std::size_t point = 0; point < npt_loc; ++point) {
        missing_cross = std::max(
            missing_cross, std::abs(divergence_no_cross[point] - fields.divergence_up[point]));
    }
    std::vector<double> divergence_half(npt_loc, 0.0);
    call_divergence(cd, part, map, layout, g_cart, const_span_of(flux_up_half_x),
                    const_span_of(flux_up_half_y), const_span_of(flux_up_half_z),
                    span_of(divergence_half), fields, work);
    double wrong_coefficient = 0.0;
    for (std::size_t point = 0; point < npt_loc; ++point) {
        wrong_coefficient = std::max(
            wrong_coefficient, std::abs(divergence_half[point] - fields.divergence_up[point]));
    }
    double swapped = 0.0;
    for (std::size_t point = 0; point < npt_loc; ++point) {
        swapped =
            std::max(swapped, std::abs(fields.vxc[point * 2 + 0] - fields.vxc[point * 2 + 1]));
    }
    // 跨 rank 取最大（反证量级与 rank 无关，但列全更稳）。
    double counters[4] = {missing_divergence, missing_cross, wrong_coefficient, swapped};
    for (double& value : counters) {
        double total = 0.0;
        adm::allreduce(cd, &value, &total, 1);
        value = total;
    }
    const char* names[4] = {"漏散度", "漏交叉项", "错系数 2", "上下势交换"};
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_GT(counters[index], scale_bound)
            << names[index] << " 的反证偏差 " << counters[index] << " 未超过 " << scale_bound;
    }
}

} // namespace
