#include "adm/pw/box_spectral.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/math/cubic_spline.h"
#include "adm/pw/grid_interpolate.h"

#include "box_grid_parse.h"

// wave-22/B3：盒自有格点 KB-NUFFT（type-2 spread + type-1 伴随 gather）。
//
// 数学（单盒 b 的 padded 网格 M = max(2·n, 2w)，过采样 σ=2；KB 窗半宽 K=w/2+3/2）：
//   目标 f_b(m) = Σ_g c_g exp(+i G_g·(o_b + m·h_b))（m = 盒内 C-order 索引）。
//   1) 相位重标（把盒索引居中到 signed m' = m − n//2，使 |m'|/M ≤ 1/(2σ)）：
//      o'_b = o_b + (n//2)·h_b；x_g = G_g ⊙ h_b ⊙ M / (2π)（频率网格指标，mod M）。
//   2) G 空间 spreading：d[k] = Σ_g c_g e^{iG_g·o'_b} φ(k_x−x_gx) φ(k_y−x_gy) φ(k_z−x_gz)
//      （k 取模 M 环绕；φ 为 KB 窗，查 setup 一次的表）；
//   3) padded 盒 IFFT（复用 `adm/pw/box_fft.h`，`fft_g_to_box` = Σ_k d_k e^{+2πi k·m/M}）；
//   4) 去卷积：f_b(m) = g_b[(m−n//2) mod M] / (Φ(m'_x/M_x) Φ(m'_y/M_y) Φ(m'_z/M_z))，
//      Φ(ω) = ∫_{-K}^{K} I₀(β√(1−(v/K)²)) e^{2πivω} dv（解析 sinh/sin 式）。
//   type-1 伴随（标准复内积 ⟨u,v⟩=Σ conj(u)v 的精确转置）：
//      U[p] = v_b[m] / Φ（仅盒点，其余 0，置于 signed m' 位置）；U_hat = FFT_un(U)
//      = npt·fft_box_to_g(U)；c_g = e^{−iG_g·o'_b} · npt · Σ_k w(k,x_g)·U_hat[k]。
//
// 并行维：spread = 盒×带（每 (盒,带) 独占输出槽）；gather = 带（盒贡献按盒升序串行累加，
// 保证逐位与线程数无关；不产生跨任务共享累加）。每任务权重计算顺序固定 ⇒ 逐位确定性。
namespace adm {

using Complex = std::complex<double>;

namespace {

constexpr double PI_VALUE = 3.141592653589793238462643383279502884;
constexpr double TWO_PI_VALUE = 2.0 * PI_VALUE;

std::size_t checked_double_to_size(std::size_t value, std::size_t limit, const char* what) {
    if (value > limit) {
        throw std::invalid_argument(std::string("box_spectral: ") + what + " 超出上界 " +
                                    std::to_string(limit));
    }
    return value * 2U;
}

//: 连续 Fourier 变换 Φ(ω) = ∫_{-K}^{K} I₀(β√(1−(v/K)²)) e^{2πivω} dv（解析式，数值稳定）。
double kb_fourier(double omega, double half_width, double beta) {
    const double lambda = TWO_PI_VALUE * half_width * omega;
    const double argument = beta * beta - lambda * lambda;
    if (std::abs(argument) < 1e-8) {
        const double square = argument * argument;
        return 2.0 * half_width *
               (1.0 + argument / 6.0 + square / 120.0 + square * argument / 5040.0);
    }
    if (argument > 0.0) {
        const double root_value = std::sqrt(argument);
        return 2.0 * half_width * std::sinh(root_value) / root_value;
    }
    const double root_value = std::sqrt(-argument);
    return 2.0 * half_width * std::sin(root_value) / root_value;
}

struct StencilScratch {
    std::vector<std::size_t> index_x;
    std::vector<std::size_t> index_y;
    std::vector<std::size_t> index_z;
    std::vector<double> weight_x;
    std::vector<double> weight_y;
    std::vector<double> weight_z;
    std::size_t count_x = 0;
    std::size_t count_y = 0;
    std::size_t count_z = 0;
    explicit StencilScratch(std::size_t maximum_count)
        : index_x(maximum_count), index_y(maximum_count), index_z(maximum_count),
          weight_x(maximum_count), weight_y(maximum_count), weight_z(maximum_count) {}
};

} // namespace

struct BoxSpectral::Detail {
    struct BoxData {
        std::vector<double> deconv;            // (nb,) 1/(Φ_x Φ_y Φ_z)
        std::vector<std::size_t> padded_index; // (nb,) signed (m−shift) mod M 的 padded 线性下标
        double shifted_origin[3] = {0.0, 0.0, 0.0};
    };

    std::size_t nboxes = 0;
    std::size_t kernel_width = 0;
    double half_width = 0.0; // K
    double beta = 0.0;
    double table_step = 0.0;
    std::size_t table_points = BOX_SPECTRAL_WINDOW_POINTS;
    std::vector<double> window_table;            // (N+1,)
    std::vector<std::size_t> offsets;            // box_count+1
    std::vector<std::size_t> shapes_flat;        // box_count*3
    std::vector<double> origins_flat;            // box_count*3
    std::vector<double> spacings_flat;           // box_count*3
    std::vector<std::size_t> padded_shapes_flat; // box_count*3
    std::vector<std::size_t> padded_offsets;     // box_count+1
    std::vector<double> padded_shape_f64;        // box_count*3 (BoxFft::BoxGridSpec span)
    std::vector<BoxData> boxes;
    std::unique_ptr<BoxFft> padded_fft;
    std::size_t workers = 1;
    std::size_t max_padded_points = 0;
    std::vector<Buffer<Complex>> scratch_a;
    std::vector<Buffer<Complex>> scratch_b;
    std::uint64_t window_build_count = 0U;
    std::uint64_t window_bytes = 0U;
    std::uint64_t plan_bytes = 0U;

    BoxGridSpec padded_geometry() const {
        BoxGridSpec geometry;
        geometry.origin = std::span<const double>(origins_flat.data(), origins_flat.size());
        geometry.spacing = std::span<const double>(spacings_flat.data(), spacings_flat.size());
        geometry.shape = std::span<const double>(padded_shape_f64.data(), padded_shape_f64.size());
        geometry.offsets =
            std::span<const std::size_t>(padded_offsets.data(), padded_offsets.size());
        return geometry;
    }
};

BoxSpectral::BoxSpectral(const CommunicationDomain& cd) noexcept : cd_(cd) {}
BoxSpectral::~BoxSpectral() = default;
BoxSpectral::BoxSpectral(BoxSpectral&&) noexcept = default;
BoxSpectral& BoxSpectral::operator=(BoxSpectral&&) noexcept = default;

BoxSpectral::Detail& BoxSpectral::require_detail() const {
    if (!detail_) {
        throw std::invalid_argument("box_spectral: 须先 BoxSpectral::prepare 才能使用核");
    }
    return *detail_;
}

const CommunicationDomain& BoxSpectral::domain() const noexcept {
    return cd_.get();
}

std::size_t BoxSpectral::kernel_width() const noexcept {
    return detail_ ? detail_->kernel_width : 0U;
}

std::size_t BoxSpectral::worker_count() const noexcept {
    return detail_ ? detail_->workers : 1U;
}

std::uint64_t BoxSpectral::window_build_count() const noexcept {
    return detail_ ? detail_->window_build_count : 0U;
}

std::uint64_t BoxSpectral::window_bytes() const noexcept {
    return detail_ ? detail_->window_bytes : 0U;
}

std::uint64_t BoxSpectral::plan_bytes() const noexcept {
    return detail_ ? detail_->plan_bytes : 0U;
}

std::span<const std::size_t> BoxSpectral::padded_shapes() const noexcept {
    if (!detail_) {
        return std::span<const std::size_t>();
    }
    return std::span<const std::size_t>(detail_->padded_shapes_flat.data(),
                                        detail_->padded_shapes_flat.size());
}

std::size_t BoxSpectral::box_count() const noexcept {
    return detail_ ? detail_->nboxes : 0U;
}

void BoxSpectral::prepare(const BoxGridSpec& grids, std::size_t kernel_width) {
    if (kernel_width < 1U || kernel_width > BOX_SPECTRAL_WIDTH_LIMIT) {
        throw std::invalid_argument("box_spectral: kernel_width 须在 [1, " +
                                    std::to_string(BOX_SPECTRAL_WIDTH_LIMIT) + "]（收到 " +
                                    std::to_string(kernel_width) + "）");
    }
    const box_detail::ParsedBoxGrid parsed =
        box_detail::parse_box_grids(grids, BOX_SPECTRAL_POINT_LIMIT);
    const bool same = detail_ && detail_->nboxes == parsed.box_count &&
                      detail_->kernel_width == kernel_width && detail_->offsets == parsed.offsets &&
                      detail_->shapes_flat == parsed.shapes_flat &&
                      detail_->origins_flat == parsed.origins_flat &&
                      detail_->spacings_flat == parsed.spacings_flat;
    if (same) {
        return; // 同值重 prepare 不重建
    }

    auto fresh = std::make_unique<Detail>();
    fresh->nboxes = parsed.box_count;
    fresh->kernel_width = kernel_width;
    fresh->offsets = parsed.offsets;
    fresh->shapes_flat = parsed.shapes_flat;
    fresh->origins_flat = parsed.origins_flat;
    fresh->spacings_flat = parsed.spacings_flat;
    fresh->half_width = 0.5 * static_cast<double>(kernel_width) + 1.5;
    const double oversampling = 2.0;
    fresh->beta = PI_VALUE * fresh->half_width * (2.0 - 1.0 / oversampling);
    fresh->table_points = BOX_SPECTRAL_WINDOW_POINTS;
    fresh->table_step = 2.0 * fresh->half_width / static_cast<double>(fresh->table_points);
    fresh->window_table.resize(fresh->table_points + 1U);
    for (std::size_t index = 0; index <= fresh->table_points; ++index) {
        const double value = -fresh->half_width + static_cast<double>(index) * fresh->table_step;
        const double ratio = value / fresh->half_width;
        double profile = 1.0 - ratio * ratio;
        if (profile < 0.0) {
            profile = 0.0;
        }
        fresh->window_table[index] = std::cyl_bessel_i(0.0, fresh->beta * std::sqrt(profile));
    }

    fresh->padded_shapes_flat.reserve(parsed.box_count * 3U);
    fresh->padded_shape_f64.reserve(parsed.box_count * 3U);
    fresh->padded_offsets.assign(parsed.box_count + 1U, 0U);
    for (std::size_t box = 0; box < parsed.box_count; ++box) {
        std::size_t padded_extents[3] = {0U, 0U, 0U};
        for (std::size_t side = 0; side < 3U; ++side) {
            const std::size_t side_extent = parsed.shapes_flat[box * 3U + side];
            const std::size_t doubled = checked_double_to_size(
                side_extent, BOX_SPECTRAL_POINT_LIMIT / 2U, "padded 轴尺寸 2·n");
            const std::size_t minimum_padded = 2U * kernel_width;
            const std::size_t padded = std::max(doubled, minimum_padded);
            if (padded == 0U ||
                padded > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("box_spectral: padded 轴尺寸越界");
            }
            padded_extents[side] = padded;
            fresh->padded_shapes_flat.push_back(padded);
            fresh->padded_shape_f64.push_back(static_cast<double>(padded));
        }
        const std::size_t padded_points = box_detail::checked_shape_product(
            padded_extents[0], padded_extents[1], padded_extents[2], BOX_SPECTRAL_POINT_LIMIT);
        fresh->padded_offsets[box + 1U] = fresh->padded_offsets[box] + padded_points;
    }

    fresh->boxes.resize(parsed.box_count);
    for (std::size_t box = 0; box < parsed.box_count; ++box) {
        Detail::BoxData& data = fresh->boxes[box];
        const std::size_t size_x = parsed.shapes_flat[box * 3U];
        const std::size_t size_y = parsed.shapes_flat[box * 3U + 1U];
        const std::size_t size_z = parsed.shapes_flat[box * 3U + 2U];
        const std::size_t padded_x = fresh->padded_shapes_flat[box * 3U];
        const std::size_t padded_y = fresh->padded_shapes_flat[box * 3U + 1U];
        const std::size_t padded_z = fresh->padded_shapes_flat[box * 3U + 2U];
        const std::size_t shift_x = size_x / 2U;
        const std::size_t shift_y = size_y / 2U;
        const std::size_t shift_z = size_z / 2U;
        for (std::size_t side = 0; side < 3U; ++side) {
            data.shifted_origin[side] =
                parsed.origins_flat[box * 3U + side] +
                static_cast<double>(parsed.shapes_flat[box * 3U + side] / 2U) *
                    parsed.spacings_flat[box * 3U + side];
        }
        const std::size_t nb = size_x * size_y * size_z;
        data.deconv.resize(nb);
        data.padded_index.resize(nb);
        for (std::size_t index_x = 0; index_x < size_x; ++index_x) {
            const auto signed_x = static_cast<long long>(index_x) - static_cast<long long>(shift_x);
            const double factor_x =
                kb_fourier(static_cast<double>(signed_x) / static_cast<double>(padded_x),
                           fresh->half_width, fresh->beta);
            const std::size_t wrapped_x = static_cast<std::size_t>(
                ((signed_x % static_cast<long long>(padded_x)) + static_cast<long long>(padded_x)) %
                static_cast<long long>(padded_x));
            for (std::size_t index_y = 0; index_y < size_y; ++index_y) {
                const auto signed_y =
                    static_cast<long long>(index_y) - static_cast<long long>(shift_y);
                const double factor_y =
                    kb_fourier(static_cast<double>(signed_y) / static_cast<double>(padded_y),
                               fresh->half_width, fresh->beta);
                const std::size_t wrapped_y =
                    static_cast<std::size_t>(((signed_y % static_cast<long long>(padded_y)) +
                                              static_cast<long long>(padded_y)) %
                                             static_cast<long long>(padded_y));
                for (std::size_t index_z = 0; index_z < size_z; ++index_z) {
                    const auto signed_z =
                        static_cast<long long>(index_z) - static_cast<long long>(shift_z);
                    const double factor_z =
                        kb_fourier(static_cast<double>(signed_z) / static_cast<double>(padded_z),
                                   fresh->half_width, fresh->beta);
                    const std::size_t wrapped_z =
                        static_cast<std::size_t>(((signed_z % static_cast<long long>(padded_z)) +
                                                  static_cast<long long>(padded_z)) %
                                                 static_cast<long long>(padded_z));
                    const double product = factor_x * factor_y * factor_z;
                    if (!std::isfinite(product) || product == 0.0) {
                        throw std::invalid_argument(
                            "box_spectral: 去卷积因子退化（kernel_width/padded 几何不合法）");
                    }
                    const std::size_t point = (index_x * size_y + index_y) * size_z + index_z;
                    data.deconv[point] = 1.0 / product;
                    data.padded_index[point] =
                        (wrapped_x * padded_y + wrapped_y) * padded_z + wrapped_z;
                }
            }
        }
    }

    const BoxGridSpec padded_geometry = fresh->padded_geometry();
    auto padded_fft = std::make_unique<BoxFft>(cd_.get());
    padded_fft->prepare(padded_geometry);
    fresh->workers = padded_fft->worker_count();
    fresh->max_padded_points = fresh->padded_offsets.back();
    fresh->scratch_a.reserve(fresh->workers);
    fresh->scratch_b.reserve(fresh->workers);
    for (std::size_t worker = 0; worker < fresh->workers; ++worker) {
        fresh->scratch_a.emplace_back(fresh->max_padded_points);
        fresh->scratch_b.emplace_back(fresh->max_padded_points);
    }
    fresh->plan_bytes = padded_fft->plan_bytes();
    fresh->padded_fft = std::move(padded_fft);

    std::uint64_t bytes = static_cast<std::uint64_t>(fresh->table_points + 1U) * sizeof(double);
    for (const Detail::BoxData& data : fresh->boxes) {
        bytes +=
            static_cast<std::uint64_t>(data.deconv.size()) * (sizeof(double) + sizeof(std::size_t));
    }
    bytes += static_cast<std::uint64_t>(fresh->workers) * 2U *
             static_cast<std::uint64_t>(fresh->max_padded_points) * sizeof(Complex);
    fresh->window_bytes = bytes;
    const std::uint64_t previous = detail_ ? detail_->window_build_count : 0U;
    fresh->window_build_count = previous + 1U;
    detail_ = std::move(fresh);
}

namespace {

void check_grids_match(const BoxSpectral::Detail& detail, const BoxGridSpec& grids) {
    if (grids.offsets.size() != detail.offsets.size() ||
        grids.shape.size() != detail.shapes_flat.size() ||
        grids.origin.size() != detail.nboxes * 3U || grids.spacing.size() != detail.nboxes * 3U) {
        throw std::invalid_argument(
            "box_spectral: grids 与已 prepare 的盒几何表长度不符（须先以相同几何 prepare）");
    }
    for (std::size_t index = 0; index < detail.offsets.size(); ++index) {
        if (grids.offsets[index] != detail.offsets[index]) {
            throw std::invalid_argument(
                "box_spectral: offsets 与已 prepare 的几何不符（禁静默重建）");
        }
    }
    for (std::size_t index = 0; index < detail.shapes_flat.size(); ++index) {
        if (grids.shape[index] != static_cast<double>(detail.shapes_flat[index])) {
            throw std::invalid_argument(
                "box_spectral: shape 与已 prepare 的几何不符（禁静默重建）");
        }
    }
    for (std::size_t index = 0; index < detail.origins_flat.size(); ++index) {
        if (grids.origin[index] != detail.origins_flat[index] ||
            grids.spacing[index] != detail.spacings_flat[index]) {
            throw std::invalid_argument(
                "box_spectral: origin/spacing 与已 prepare 的几何不符（禁静默重建）");
        }
    }
}

std::size_t checked_product(std::size_t left, std::size_t right, const char* what) {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::invalid_argument(std::string("box_spectral: ") + what + " 乘积溢出");
    }
    return left * right;
}

double window_weight(double offset, double half_width, const std::vector<double>& table,
                     double step, std::size_t table_points) {
    if (std::abs(offset) > half_width + 1e-9) {
        return 0.0;
    }
    const double clamped = std::clamp(offset, -half_width, half_width);
    const double coordinate = (clamped + half_width) / step;
    std::int64_t index = static_cast<std::int64_t>(std::floor(coordinate));
    if (index < 1) {
        index = 1;
    }
    if (index > static_cast<std::int64_t>(table_points) - 2) {
        index = static_cast<std::int64_t>(table_points) - 2;
    }
    const double fraction = coordinate - static_cast<double>(index);
    const double first_value = table[static_cast<std::size_t>(index - 1)];
    const double second_value = table[static_cast<std::size_t>(index)];
    const double third_value = table[static_cast<std::size_t>(index + 1)];
    const double fourth_value = table[static_cast<std::size_t>(index + 2)];
    const double weight_minus_one = -fraction * (fraction - 1.0) * (fraction - 2.0) / 6.0;
    const double weight_zero = (fraction + 1.0) * (fraction - 1.0) * (fraction - 2.0) / 2.0;
    const double weight_one = -(fraction + 1.0) * fraction * (fraction - 2.0) / 2.0;
    const double weight_two = (fraction + 1.0) * fraction * (fraction - 1.0) / 6.0;
    return weight_minus_one * first_value + weight_zero * second_value + weight_one * third_value +
           weight_two * fourth_value;
}

std::size_t fill_side_stencil(double x_mod, std::size_t modulus, double half_width, double beta,
                              const std::vector<double>& table, double step,
                              std::size_t table_points, std::size_t* indices, double* weights,
                              std::size_t maximum_count) {
    const long long first_integer = static_cast<long long>(std::floor(x_mod - half_width - 1e-9));
    const long long last_integer = static_cast<long long>(std::ceil(x_mod + half_width + 1e-9));
    std::size_t count = 0U;
    for (long long k = first_integer; k <= last_integer; ++k) {
        const double offset = static_cast<double>(k) - x_mod;
        const double weight = window_weight(offset, half_width, table, step, table_points);
        if (weight == 0.0) {
            continue;
        }
        if (count >= maximum_count) {
            throw std::invalid_argument(
                "box_spectral: 内部 stencil 容量不足（kernel_width 越界？）");
        }
        long long wrapped = k % static_cast<long long>(modulus);
        if (wrapped < 0) {
            wrapped += static_cast<long long>(modulus);
        }
        indices[count] = static_cast<std::size_t>(wrapped);
        weights[count] = weight;
        ++count;
    }
    (void)beta;
    return count;
}

double reduce_frequency(double frequency, std::size_t modulus) {
    double value = std::fmod(frequency, static_cast<double>(modulus));
    if (value < 0.0) {
        value += static_cast<double>(modulus);
    }
    return value;
}

} // namespace

void spread_g_to_boxes(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const Complex> coefficients, std::size_t nbands, std::size_t ng,
                       std::span<const double> g_vectors, std::span<Complex> values) {
    BoxSpectral::Detail& detail = box_spectral.require_detail();
    check_grids_match(detail, grids);
    const std::size_t total_points = detail.offsets.back();
    const std::size_t expected_bands = checked_product(nbands, ng, "nbands·ng");
    if (coefficients.size() != expected_bands ||
        g_vectors.size() != checked_product(ng, 3U, "3·ng") ||
        values.size() != checked_product(nbands, total_points, "nbands·Σnb")) {
        throw std::invalid_argument(
            "box_spectral: spread 的 coefficients/g_vectors/values 长度不符（须为 nbands·ng / "
            "3·ng / nbands·Σnb）");
    }
    if (nbands == 0U || detail.nboxes == 0U) {
        return;
    }
    if (ng == 0U) {
        std::fill(values.begin(), values.end(), Complex(0.0, 0.0));
        return;
    }
    const std::size_t total_tasks = checked_product(detail.nboxes, nbands, "box_count·nbands");
    const BoxGridSpec padded_geometry = detail.padded_geometry();
    const std::size_t maximum_count =
        2U * static_cast<std::size_t>(std::ceil(detail.half_width)) + 8U;
    const double invalid_value = std::numeric_limits<double>::quiet_NaN();
    if (omp_get_max_threads() > static_cast<int>(detail.workers)) {
        throw std::invalid_argument(
            "box_spectral: act 期 OMP 最大线程数超过 prepare 期 worker 副本数"
            "（OMP_NUM_THREADS 在 prepare 后被调大）；请重新 prepare（禁静默重建）");
    }
#pragma omp parallel
    {
        const std::size_t worker = static_cast<std::size_t>(omp_get_thread_num());
        StencilScratch scratch(maximum_count);
        Buffer<Complex>& grid_a = detail.scratch_a[worker];
        Buffer<Complex>& grid_b = detail.scratch_b[worker];
#pragma omp for schedule(static)
        for (std::int64_t work = 0; work < static_cast<std::int64_t>(total_tasks); ++work) {
            const std::size_t work_index = static_cast<std::size_t>(work);
            const std::size_t box = work_index / nbands;
            const std::size_t band = work_index % nbands;
            const std::size_t offset = detail.offsets[box];
            const std::size_t count = detail.offsets[box + 1U] - offset;
            const std::size_t padded_nb =
                detail.padded_offsets[box + 1U] - detail.padded_offsets[box];
            Complex* const padded_coeff = grid_a.data();
            Complex* const padded_values = grid_b.data();
            std::fill_n(padded_coeff, padded_nb, Complex(0.0, 0.0));
            const std::size_t padded_x = detail.padded_shapes_flat[box * 3U];
            const std::size_t padded_y = detail.padded_shapes_flat[box * 3U + 1U];
            const std::size_t padded_z = detail.padded_shapes_flat[box * 3U + 2U];
            const double spacing_x = detail.spacings_flat[box * 3U];
            const double spacing_y = detail.spacings_flat[box * 3U + 1U];
            const double spacing_z = detail.spacings_flat[box * 3U + 2U];
            const double origin_x = detail.boxes[box].shifted_origin[0];
            const double origin_y = detail.boxes[box].shifted_origin[1];
            const double origin_z = detail.boxes[box].shifted_origin[2];
            const double padded_x_scale = static_cast<double>(padded_x) * spacing_x / TWO_PI_VALUE;
            const double padded_y_scale = static_cast<double>(padded_y) * spacing_y / TWO_PI_VALUE;
            const double padded_z_scale = static_cast<double>(padded_z) * spacing_z / TWO_PI_VALUE;
            bool bad = false;
            for (std::size_t g = 0; g < ng; ++g) {
                const double g_x = g_vectors[3U * g];
                const double g_y = g_vectors[3U * g + 1U];
                const double g_z = g_vectors[3U * g + 2U];
                if (!std::isfinite(g_x) || !std::isfinite(g_y) || !std::isfinite(g_z)) {
                    bad = true;
                    break;
                }
                const Complex coefficient = coefficients[band * ng + g];
                const double angle = g_x * origin_x + g_y * origin_y + g_z * origin_z;
                const Complex phase(std::cos(angle), std::sin(angle));
                const double x_mod = reduce_frequency(g_x * padded_x_scale, padded_x);
                const double y_mod = reduce_frequency(g_y * padded_y_scale, padded_y);
                const double z_mod = reduce_frequency(g_z * padded_z_scale, padded_z);
                scratch.count_x = fill_side_stencil(x_mod, padded_x, detail.half_width, detail.beta,
                                                    detail.window_table, detail.table_step,
                                                    detail.table_points, scratch.index_x.data(),
                                                    scratch.weight_x.data(), maximum_count);
                scratch.count_y = fill_side_stencil(y_mod, padded_y, detail.half_width, detail.beta,
                                                    detail.window_table, detail.table_step,
                                                    detail.table_points, scratch.index_y.data(),
                                                    scratch.weight_y.data(), maximum_count);
                scratch.count_z = fill_side_stencil(z_mod, padded_z, detail.half_width, detail.beta,
                                                    detail.window_table, detail.table_step,
                                                    detail.table_points, scratch.index_z.data(),
                                                    scratch.weight_z.data(), maximum_count);
                const Complex scaled = coefficient * phase;
                for (std::size_t index_x = 0; index_x < scratch.count_x; ++index_x) {
                    const double weight_x = scratch.weight_x[index_x];
                    const std::size_t flat_x = scratch.index_x[index_x] * padded_y;
                    for (std::size_t index_y = 0; index_y < scratch.count_y; ++index_y) {
                        const double weight_x_y = weight_x * scratch.weight_y[index_y];
                        const std::size_t flat_x_y = (flat_x + scratch.index_y[index_y]) * padded_z;
                        for (std::size_t index_z = 0; index_z < scratch.count_z; ++index_z) {
                            padded_coeff[flat_x_y + scratch.index_z[index_z]] +=
                                scaled * (weight_x_y * scratch.weight_z[index_z]);
                        }
                    }
                }
            }
            if (bad) {
                for (std::size_t point = 0; point < count; ++point) {
                    values[band * total_points + offset + point] =
                        Complex(invalid_value, invalid_value);
                }
                continue;
            }
            fft_g_to_box(*detail.padded_fft, padded_geometry, box,
                         std::span<const Complex>(padded_coeff, padded_nb),
                         std::span<Complex>(padded_values, padded_nb), worker);
            const BoxSpectral::Detail::BoxData& data = detail.boxes[box];
            for (std::size_t point = 0; point < count; ++point) {
                values[band * total_points + offset + point] =
                    padded_values[data.padded_index[point]] * data.deconv[point];
            }
        }
    }
}

namespace {

// gather 单一内部实现（gather_boxes_to_g 与 gather_boxes_moments 共用；ADR-0027:55 DRY）。
// box_moments 为空 = 无矩（数据存在性单维分派，无布尔旗标 RULES:99-102）；非空时逐盒写
// M[b,k,g,d] = i·g_d·contrib_b（contrib_b 为盒 b 对该 G 系数的贡献；禁跨盒累加后乘 iG）。
void gather_boxes_core(BoxSpectral::Detail& detail, const BoxGridSpec& grids,
                            std::span<const Complex> values, std::size_t nbands, std::size_t ng,
                            std::span<const double> g_vectors, std::span<Complex> coefficients,
                            std::span<Complex> box_moments) {
    check_grids_match(detail, grids);
    const std::size_t total_points = detail.offsets.back();
    const std::size_t expected_bands = checked_product(nbands, ng, "nbands·ng");
    if (values.size() != checked_product(nbands, total_points, "nbands·Σnb") ||
        g_vectors.size() != checked_product(ng, 3U, "3·ng") ||
        coefficients.size() != expected_bands) {
        throw std::invalid_argument(
            "box_spectral: gather 的 values/g_vectors/coefficients 长度不符（须为 nbands·Σnb / "
            "3·ng / nbands·ng）");
    }
    const std::size_t expected_moments = checked_product(
        checked_product(detail.nboxes, expected_bands, "nbox·nbands·ng"), 3U, "3·nbox·nbands·ng");
    if (!box_moments.empty() && box_moments.size() != expected_moments) {
        throw std::invalid_argument(
            "box_spectral: gather 的 box_moments 长度不符（须为 nbox·nbands·ng·3）");
    }
    if (nbands == 0U || detail.nboxes == 0U || ng == 0U) {
        return; // 空批/空 G 表 no-op（gather 输出长 0）
    }
    const bool with_moments = !box_moments.empty();
    if (with_moments) {
        std::fill(box_moments.begin(), box_moments.end(), Complex(0.0, 0.0));
    }
    const std::size_t moment_band_stride = 3U * ng;
    const std::size_t moment_box_stride = nbands * moment_band_stride;
    const std::vector<std::size_t>& offsets = detail.offsets;
    const BoxGridSpec padded_geometry = detail.padded_geometry();
    const std::size_t maximum_count =
        2U * static_cast<std::size_t>(std::ceil(detail.half_width)) + 8U;
    const double invalid_value = std::numeric_limits<double>::quiet_NaN();
    if (omp_get_max_threads() > static_cast<int>(detail.workers)) {
        throw std::invalid_argument(
            "box_spectral: act 期 OMP 最大线程数超过 prepare 期 worker 副本数"
            "（OMP_NUM_THREADS 在 prepare 后被调大）；请重新 prepare（禁静默重建）");
    }
#pragma omp parallel
    {
        const std::size_t worker = static_cast<std::size_t>(omp_get_thread_num());
        StencilScratch scratch(maximum_count);
        Buffer<Complex>& grid_a = detail.scratch_a[worker];
        Buffer<Complex>& grid_b = detail.scratch_b[worker];
#pragma omp for schedule(static)
        for (std::int64_t band_index = 0; band_index < static_cast<std::int64_t>(nbands);
             ++band_index) {
            const std::size_t band = static_cast<std::size_t>(band_index);
            Complex* const row = coefficients.data() + band * ng;
            std::fill_n(row, ng, Complex(0.0, 0.0));
            for (std::size_t box = 0; box < detail.nboxes; ++box) {
                const std::size_t offset = offsets[box];
                const std::size_t count = offsets[box + 1U] - offset;
                const std::size_t padded_nb =
                    detail.padded_offsets[box + 1U] - detail.padded_offsets[box];
                Complex* const padded_values = grid_a.data();
                Complex* const padded_coeff = grid_b.data();
                std::fill_n(padded_values, padded_nb, Complex(0.0, 0.0));
                const BoxSpectral::Detail::BoxData& data = detail.boxes[box];
                for (std::size_t point = 0; point < count; ++point) {
                    padded_values[data.padded_index[point]] =
                        values[band * total_points + offset + point] * data.deconv[point];
                }
                fft_box_to_g(*detail.padded_fft, padded_geometry, box,
                             std::span<const Complex>(padded_values, padded_nb),
                             std::span<Complex>(padded_coeff, padded_nb), worker);
                const std::size_t padded_x = detail.padded_shapes_flat[box * 3U];
                const std::size_t padded_y = detail.padded_shapes_flat[box * 3U + 1U];
                const std::size_t padded_z = detail.padded_shapes_flat[box * 3U + 2U];
                const double spacing_x = detail.spacings_flat[box * 3U];
                const double spacing_y = detail.spacings_flat[box * 3U + 1U];
                const double spacing_z = detail.spacings_flat[box * 3U + 2U];
                const double origin_x = data.shifted_origin[0];
                const double origin_y = data.shifted_origin[1];
                const double origin_z = data.shifted_origin[2];
                const double padded_x_scale =
                    static_cast<double>(padded_x) * spacing_x / TWO_PI_VALUE;
                const double padded_y_scale =
                    static_cast<double>(padded_y) * spacing_y / TWO_PI_VALUE;
                const double padded_z_scale =
                    static_cast<double>(padded_z) * spacing_z / TWO_PI_VALUE;
                const double normalizer = static_cast<double>(padded_nb); // npt = M_x·M_y·M_z
                Complex* const moment_row =
                    with_moments ? box_moments.data() + box * moment_box_stride +
                                       band * moment_band_stride
                                 : nullptr;
                for (std::size_t g = 0; g < ng; ++g) {
                    const double g_x = g_vectors[3U * g];
                    const double g_y = g_vectors[3U * g + 1U];
                    const double g_z = g_vectors[3U * g + 2U];
                    if (!std::isfinite(g_x) || !std::isfinite(g_y) || !std::isfinite(g_z)) {
                        row[g] = Complex(invalid_value, invalid_value);
                        if (with_moments) {
                            moment_row[3U * g] = Complex(invalid_value, invalid_value);
                            moment_row[3U * g + 1U] = Complex(invalid_value, invalid_value);
                            moment_row[3U * g + 2U] = Complex(invalid_value, invalid_value);
                        }
                        continue;
                    }
                    const double angle = g_x * origin_x + g_y * origin_y + g_z * origin_z;
                    const Complex conjugate_phase(std::cos(angle), -std::sin(angle));
                    const double x_mod = reduce_frequency(g_x * padded_x_scale, padded_x);
                    const double y_mod = reduce_frequency(g_y * padded_y_scale, padded_y);
                    const double z_mod = reduce_frequency(g_z * padded_z_scale, padded_z);
                    scratch.count_x = fill_side_stencil(
                        x_mod, padded_x, detail.half_width, detail.beta, detail.window_table,
                        detail.table_step, detail.table_points, scratch.index_x.data(),
                        scratch.weight_x.data(), maximum_count);
                    scratch.count_y = fill_side_stencil(
                        y_mod, padded_y, detail.half_width, detail.beta, detail.window_table,
                        detail.table_step, detail.table_points, scratch.index_y.data(),
                        scratch.weight_y.data(), maximum_count);
                    scratch.count_z = fill_side_stencil(
                        z_mod, padded_z, detail.half_width, detail.beta, detail.window_table,
                        detail.table_step, detail.table_points, scratch.index_z.data(),
                        scratch.weight_z.data(), maximum_count);
                    Complex sum(0.0, 0.0);
                    for (std::size_t index_x = 0; index_x < scratch.count_x; ++index_x) {
                        const double weight_x = scratch.weight_x[index_x];
                        const std::size_t flat_x = scratch.index_x[index_x] * padded_y;
                        for (std::size_t index_y = 0; index_y < scratch.count_y; ++index_y) {
                            const double weight_x_y = weight_x * scratch.weight_y[index_y];
                            const std::size_t flat_x_y =
                                (flat_x + scratch.index_y[index_y]) * padded_z;
                            for (std::size_t index_z = 0; index_z < scratch.count_z; ++index_z) {
                                sum += padded_coeff[flat_x_y + scratch.index_z[index_z]] *
                                       (weight_x_y * scratch.weight_z[index_z]);
                            }
                        }
                    }
                    const Complex contribution = (sum * normalizer) * conjugate_phase;
                    row[g] += contribution;
                    if (with_moments) {
                        moment_row[3U * g] += Complex(0.0, g_x) * contribution;
                        moment_row[3U * g + 1U] += Complex(0.0, g_y) * contribution;
                        moment_row[3U * g + 2U] += Complex(0.0, g_z) * contribution;
                    }
                }
            }
        }
    }
}

} // namespace

void gather_boxes_to_g(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const Complex> values, std::size_t nbands, std::size_t ng,
                       std::span<const double> g_vectors, std::span<Complex> coefficients) {
    BoxSpectral::Detail& detail = box_spectral.require_detail();
    gather_boxes_core(detail, grids, values, nbands, ng, g_vectors, coefficients,
                           std::span<Complex>());
}

void gather_boxes_moments(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                              std::span<const Complex> values, std::size_t nbands, std::size_t ng,
                              std::span<const double> g_vectors, std::span<Complex> coefficients,
                              std::span<Complex> box_moments) {
    BoxSpectral::Detail& detail = box_spectral.require_detail();
    gather_boxes_core(detail, grids, values, nbands, ng, g_vectors, coefficients,
                           box_moments);
}

// ---- wave-22/B4（ADR-0064 D6.2/D6.5）：耦合原语（上盒 W + 其真离散伴随 Wᵀ）------------
namespace {

// stencil 布局/长度/偏移越界校验（upload/accumulate 共用；唯一校验实现）。
struct StencilLayout {
    std::size_t box_count = 0U;
    std::size_t total_points = 0U;
    std::size_t size_x = 0U;
    std::size_t size_y = 0U;
    std::size_t size_z = 0U;
    std::size_t grid_points = 0U;
    std::size_t padded_x = 0U;
    std::size_t padded_y = 0U;
    std::size_t padded_z = 0U;
    std::size_t padded_points = 0U;
};

// 布局校验主体（stencil 网格形状 + 目标点数 + 权/偏移表长度与偏移越界；三个上盒入口共用）。
StencilLayout build_stencil_layout(std::size_t point_count, std::span<const std::size_t> grid_shape,
                                   std::span<const double> stencil_weights,
                                   std::span<const std::int64_t> stencil_offsets) {
    if (grid_shape.size() != 3U) {
        throw std::invalid_argument("box_coupling: grid_shape 须为 (nx, ny, nz) 三维（收到 " +
                                    std::to_string(grid_shape.size()) + " 项）");
    }
    StencilLayout layout;
    layout.total_points = point_count;
    layout.size_x = grid_shape[0];
    layout.size_y = grid_shape[1];
    layout.size_z = grid_shape[2];
    if (layout.size_x < 3U || layout.size_y < 3U || layout.size_z < 3U) {
        throw std::invalid_argument(
            "box_coupling: stencil 网格每轴须 ≥ 3（pad+wrap 后 4 节点 = NOT_A_KNOT 下限）");
    }
    layout.grid_points =
        box_detail::checked_shape_product(layout.size_x, layout.size_y, layout.size_z,
                                          BOX_SPECTRAL_POINT_LIMIT);
    layout.padded_x = layout.size_x + 1U;
    layout.padded_y = layout.size_y + 1U;
    layout.padded_z = layout.size_z + 1U;
    layout.padded_points =
        box_detail::checked_shape_product(layout.padded_x, layout.padded_y, layout.padded_z,
                                          BOX_SPECTRAL_POINT_LIMIT);
    const std::size_t entries = checked_product(64U, layout.total_points, "64·Σnb");
    if (stencil_weights.size() != entries || stencil_offsets.size() != entries) {
        throw std::invalid_argument(
            "box_coupling: stencil_weights/offsets 长须为 64·Σnb（期望 " +
            std::to_string(entries) + "，收到 " + std::to_string(stencil_weights.size()) + "/" +
            std::to_string(stencil_offsets.size()) + "）");
    }
    for (const std::int64_t offset : stencil_offsets) {
        if (offset < 0 || static_cast<std::size_t>(offset) >= layout.padded_points) {
            throw std::invalid_argument(
                "box_coupling: stencil 节点偏移越界（须落在 pad+wrap 表 C-order 内）");
        }
    }
    return layout;
}

// 盒几何（BoxGridSpec）导出的目标点数 + 布局校验（盒自有格点上盒/累加两入口共用）。
StencilLayout parse_stencil_layout(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                                   std::span<const double> stencil_weights,
                                   std::span<const std::int64_t> stencil_offsets) {
    const box_detail::ParsedBoxGrid parsed =
        box_detail::parse_box_grids(grids, BOX_SPECTRAL_POINT_LIMIT);
    StencilLayout layout = build_stencil_layout(
        parsed.offsets.empty() ? 0U : parsed.offsets.back(), grid_shape, stencil_weights,
        stencil_offsets);
    layout.box_count = parsed.box_count;
    return layout;
}

// 均匀节点表 k/n（k = 0..n；与 W2/build_interpolation_stencil 同一节点表）。
std::vector<double> calc_uniform_nodes(std::size_t grid_points) {
    std::vector<double> nodes(grid_points + 1);
    const double scale = static_cast<double>(grid_points);
    for (std::size_t node = 0; node <= grid_points; ++node) {
        nodes[node] = static_cast<double>(node) / scale;
    }
    return nodes;
}

// 网格场某分量 → pad+wrap 表（每轴端点为节点 0 的副本；与 W2 padded_grid 同口径）。
void fill_padded_component(std::span<const std::complex<double>> grid_row, bool imaginary,
                           std::size_t size_x, std::size_t size_y, std::size_t size_z,
                           std::span<double> padded) {
    const std::size_t padded_y = size_y + 1U;
    const std::size_t padded_z = size_z + 1U;
    for (std::size_t index_x = 0; index_x <= size_x; ++index_x) {
        const std::size_t source_x = index_x == size_x ? 0U : index_x;
        for (std::size_t index_y = 0; index_y <= size_y; ++index_y) {
            const std::size_t source_y = index_y == size_y ? 0U : index_y;
            const std::complex<double>* const source_row =
                grid_row.data() + (source_x * size_y + source_y) * size_z;
            double* const target_row = padded.data() + (index_x * padded_y + index_y) * padded_z;
            for (std::size_t index_z = 0; index_z <= size_z; ++index_z) {
                const std::size_t source_z = index_z == size_z ? 0U : index_z;
                target_row[index_z] =
                    imaginary ? source_row[source_z].imag() : source_row[source_z].real();
            }
        }
    }
}

// 均匀节点表上的 stencil 网格样条因子（唯一构造：三轴 calc_uniform_nodes + NOT_A_KNOT 分解）。
SplineGridFactor build_uniform_spline_factor(std::size_t size_x, std::size_t size_y,
                                             std::size_t size_z) {
    const std::vector<double> nodes_x = calc_uniform_nodes(size_x);
    const std::vector<double> nodes_y = calc_uniform_nodes(size_y);
    const std::vector<double> nodes_z = calc_uniform_nodes(size_z);
    return SplineGridFactor(nodes_x, nodes_y, nodes_z, SplineBoundary::NOT_A_KNOT);
}

// 上盒 stencil 稀疏乘核（`upload_boxes_from_grid` 与 `upload_points_from_grid` 的唯一实现）：
// 网格场 (nbands, prod(grid_shape)) → 目标点值 (nbands, point_count)。消费口径见
// grid_interpolate.h：value[p] = Σ_k weights[p·64+k]·table[k%8][offsets[p·64+k]]（k 升序）；
// 网格场每带每分量建一张 Hermite 表（CubicSpline3D 唯一实现，NOT_A_KNOT）；三轴节点导数
// 算子分解取自 ψ 无关 spline_factor（每线只回代，禁每带/每分量重分解）。调用方已完成
// 尺寸/偏移校验（禁第二套校验）。
void upload_stencil_values(const StencilLayout& layout, std::span<const double> stencil_weights,
                           std::span<const std::int64_t> stencil_offsets,
                           const SplineGridFactor& spline_factor,
                           std::span<const std::complex<double>> grid_values, std::size_t nbands,
                           std::span<std::complex<double>> point_values) {
    if (nbands == 0U || layout.total_points == 0U) {
        return;
    }
    if (spline_factor.ngrid_x() != layout.size_x + 1U ||
        spline_factor.ngrid_y() != layout.size_y + 1U ||
        spline_factor.ngrid_z() != layout.size_z + 1U ||
        spline_factor.boundary() != SplineBoundary::NOT_A_KNOT) {
        throw std::invalid_argument(
            "upload_stencil_values: spline_factor 网格形状/边界与 stencil 布局不符"
            "（须 NOT_A_KNOT 且每轴 size+1 节点）");
    }
    std::vector<double> padded(layout.padded_points, 0.0);
    std::vector<double> real_values(layout.total_points, 0.0);
    std::vector<double> imaginary_values(layout.total_points, 0.0);
    for (std::size_t band = 0; band < nbands; ++band) {
        const std::span<const std::complex<double>> grid_row =
            grid_values.subspan(band * layout.grid_points, layout.grid_points);
        for (std::size_t component = 0; component < 2U; ++component) {
            const bool imaginary = component == 1U;
            fill_padded_component(grid_row, imaginary, layout.size_x, layout.size_y, layout.size_z,
                                  std::span<double>(padded));
            const CubicSpline3D spline(spline_factor, padded);
            std::array<std::span<const double>, 8U> tables;
            for (std::size_t table = 0; table < 8U; ++table) {
                tables[table] = spline.hermite_table(table);
            }
            std::vector<double>& target_values = imaginary ? imaginary_values : real_values;
#pragma omp parallel for schedule(static)
            for (std::int64_t point_index = 0;
                 point_index < static_cast<std::int64_t>(layout.total_points); ++point_index) {
                const std::size_t point = static_cast<std::size_t>(point_index);
                const double* const weights = stencil_weights.data() + 64U * point;
                const std::int64_t* const offsets = stencil_offsets.data() + 64U * point;
                double total = 0.0;
                for (std::size_t entry = 0; entry < 64U; ++entry) {
                    total += tables[entry % 8U][static_cast<std::size_t>(offsets[entry])] *
                             weights[entry];
                }
                target_values[point] = total;
            }
        }
        for (std::size_t point = 0; point < layout.total_points; ++point) {
            point_values[band * layout.total_points + point] =
                std::complex<double>(real_values[point], imaginary_values[point]);
        }
    }
}

// 快路径等价性守卫：零权项与 ±Inf/NaN 盒值相乘在完整链中会产生 NaN（0·Inf），
// 非有限输入回退完整伴随链以保持逐位语义。
bool values_are_finite(std::span<const std::complex<double>> values) {
    for (const std::complex<double>& value : values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            return false;
        }
    }
    return true;
}

// 上盒入口共用：布局解析 + 尺寸校验（无因子/带因子重载的唯一实现）。
StencilLayout parse_boxes_upload(const BoxGridSpec& grids,
                                 std::span<const std::size_t> grid_shape,
                                 std::span<const double> stencil_weights,
                                 std::span<const std::int64_t> stencil_offsets,
                                 std::span<const std::complex<double>> grid_values,
                                 std::size_t nbands,
                                 std::span<std::complex<double>> box_values) {
    const StencilLayout layout =
        parse_stencil_layout(grids, grid_shape, stencil_weights, stencil_offsets);
    const std::size_t expected_grid =
        checked_product(nbands, layout.grid_points, "nbands·grid_points");
    const std::size_t expected_box =
        checked_product(nbands, layout.total_points, "nbands·Σnb");
    if (grid_values.size() != expected_grid || box_values.size() != expected_box) {
        throw std::invalid_argument(
            "upload_boxes_from_grid: grid_values/box_values 长度不符（须为 nbands·prod(grid_shape) / "
            "nbands·Σnb）");
    }
    return layout;
}

StencilLayout parse_points_upload(std::span<const std::size_t> grid_shape, std::size_t point_count,
                                  std::span<const double> stencil_weights,
                                  std::span<const std::int64_t> stencil_offsets,
                                  std::span<const std::complex<double>> grid_values,
                                  std::size_t nbands,
                                  std::span<std::complex<double>> point_values) {
    const StencilLayout layout =
        build_stencil_layout(point_count, grid_shape, stencil_weights, stencil_offsets);
    const std::size_t expected_grid =
        checked_product(nbands, layout.grid_points, "nbands·grid_points");
    const std::size_t expected_points =
        checked_product(nbands, layout.total_points, "nbands·point_count");
    if (grid_values.size() != expected_grid || point_values.size() != expected_points) {
        throw std::invalid_argument(
            "upload_points_from_grid: grid_values/point_values 长度不符（须为 nbands·prod(grid_shape) "
            "/ nbands·point_count）");
    }
    return layout;
}

} // namespace

// wave-22/B4-opt：节点选择阵判定（从 stencil 布局表读出 setup 派生的数据事实；单维分派，
// 不新增布尔旗标形参 D10）。条件：每点恰一个权重 == 1.0 且落在 table_index 0 值表
// （entry % 8 == 0），其余 63 项全零。返回每点选中项下标 (0..63)；非选择阵返回空。
// wave-23/H47（H7）：**单一实现移至调用方真实周期**——C++ 上下文的 `prepare_box_cache`（随
// S2 表同批驻留，每离子步一次）与 oracle 自由函数路（`bindings/pw.cpp`）各自调用一次后把
// 结果作为显式入参传给 `accumulate_boxes_to_grid`（禁核内重扫/双路）。
std::vector<std::uint8_t> detect_selection_entries(std::size_t total_points,
                                                   std::span<const double> stencil_weights) {
    std::vector<std::uint8_t> selected(total_points, 0U);
    for (std::size_t point = 0; point < total_points; ++point) {
        const double* const weights = stencil_weights.data() + 64U * point;
        std::size_t chosen = 64U;
        for (std::size_t entry = 0; entry < 64U; ++entry) {
            const double weight = weights[entry];
            if (weight == 1.0) {
                if (entry % 8U != 0U || chosen != 64U) {
                    return {};
                }
                chosen = entry;
            } else if (weight != 0.0) {
                return {};
            }
        }
        if (chosen == 64U) {
            return {};
        }
        selected[point] = static_cast<std::uint8_t>(chosen);
    }
    return selected;
}

SplineGridFactor build_stencil_spline_factor(std::span<const std::size_t> grid_shape) {
    if (grid_shape.size() != 3U) {
        throw std::invalid_argument(
            "build_stencil_spline_factor: grid_shape 须为三轴点数（收到 " +
            std::to_string(grid_shape.size()) + " 项）");
    }
    return build_uniform_spline_factor(grid_shape[0], grid_shape[1], grid_shape[2]);
}

void upload_boxes_from_grid(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                            std::span<const double> stencil_weights,
                            std::span<const std::int64_t> stencil_offsets,
                            const SplineGridFactor& spline_factor,
                            std::span<const std::complex<double>> grid_values, std::size_t nbands,
                            std::span<std::complex<double>> box_values) {
    const StencilLayout layout =
        parse_boxes_upload(grids, grid_shape, stencil_weights, stencil_offsets, grid_values, nbands,
                           box_values);
    upload_stencil_values(layout, stencil_weights, stencil_offsets, spline_factor, grid_values,
                          nbands, box_values);
}

void upload_boxes_from_grid(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                            std::span<const double> stencil_weights,
                            std::span<const std::int64_t> stencil_offsets,
                            std::span<const std::complex<double>> grid_values, std::size_t nbands,
                            std::span<std::complex<double>> box_values) {
    const StencilLayout layout =
        parse_boxes_upload(grids, grid_shape, stencil_weights, stencil_offsets, grid_values, nbands,
                           box_values);
    if (nbands == 0U || layout.total_points == 0U) {
        return;
    }
    const SplineGridFactor spline_factor =
        build_uniform_spline_factor(layout.size_x, layout.size_y, layout.size_z);
    upload_stencil_values(layout, stencil_weights, stencil_offsets, spline_factor, grid_values,
                          nbands, box_values);
}

void upload_points_from_grid(std::span<const std::size_t> grid_shape, std::size_t point_count,
                             std::span<const double> stencil_weights,
                             std::span<const std::int64_t> stencil_offsets,
                             const SplineGridFactor& spline_factor,
                             std::span<const std::complex<double>> grid_values, std::size_t nbands,
                             std::span<std::complex<double>> point_values) {
    const StencilLayout layout =
        parse_points_upload(grid_shape, point_count, stencil_weights, stencil_offsets, grid_values,
                            nbands, point_values);
    upload_stencil_values(layout, stencil_weights, stencil_offsets, spline_factor, grid_values,
                          nbands, point_values);
}

void upload_points_from_grid(std::span<const std::size_t> grid_shape, std::size_t point_count,
                             std::span<const double> stencil_weights,
                             std::span<const std::int64_t> stencil_offsets,
                             std::span<const std::complex<double>> grid_values, std::size_t nbands,
                             std::span<std::complex<double>> point_values) {
    const StencilLayout layout =
        parse_points_upload(grid_shape, point_count, stencil_weights, stencil_offsets, grid_values,
                            nbands, point_values);
    if (nbands == 0U || layout.total_points == 0U) {
        return;
    }
    const SplineGridFactor spline_factor =
        build_uniform_spline_factor(layout.size_x, layout.size_y, layout.size_z);
    upload_stencil_values(layout, stencil_weights, stencil_offsets, spline_factor, grid_values,
                          nbands, point_values);
}

namespace {

// 判定表契约校验（显式入参；空 = 无快路径）：长度须等于点数，每项须是 table_index 0 的
// 选择项（`entry % 8 == 0` 且 `< 64`；越界项会让 fast path 的 flat 索引越表）。
void validate_selection_entries(std::span<const std::uint8_t> selection_entries,
                                std::size_t total_points) {
    if (selection_entries.empty()) {
        return;
    }
    if (selection_entries.size() != total_points) {
        throw std::invalid_argument(
            "accumulate_boxes_to_grid: selection_entries 长度须等于 Σnb（空表示无快路径）");
    }
    for (const std::uint8_t entry : selection_entries) {
        const std::size_t selected = static_cast<std::size_t>(entry);
        if (selected >= 64U || (selected % 8U) != 0U) {
            throw std::invalid_argument(
                "accumulate_boxes_to_grid: selection_entries 含非法项（须为 table_index 0 "
                "选择项 0/8/…/56）");
        }
    }
}

// 公共伴随累加体：按点线性序 `[0, total_points)` 遍历（与盒升序逐盒遍历等价，见
// `accumulate_points_to_grid` 契约），选阵快路径与完整 8 表链逐位同原实现。
void accumulate_points_body(const StencilLayout& layout,
                                    std::span<const std::uint8_t> selection_entries,
                                    std::span<const double> stencil_weights,
                                    std::span<const std::int64_t> stencil_offsets,
                                    std::span<const std::complex<double>> box_values,
                                    std::size_t nbands,
                                    std::span<std::complex<double>> grid_values) {
    if (nbands == 0U || layout.total_points == 0U) {
        return;
    }
    // 选择阵快路径（wave-22/B4-opt；H47/H7 起判定表由调用方在其真实周期预计算传入）：
    // 选择阵下 Eᵀ 只写 table 0 值表梯度，Dᵀ 对仅值表梯度退化为节点恒等（其余 7 表梯度全零 ⇒
    // tridiagonal 伴随项为零），Pᵀ 折叠回 C-order 网格——跳过 8 表×2 分量伴随链，与完整链逐位
    // 相等（同 Eᵀ 点序 + 同 Pᵀ pad+wrap 折叠序）。finite 守卫依赖每带 ψ 内容 ⇒ 保留 per 调用。
    if (!selection_entries.empty() && values_are_finite(box_values)) {
        std::vector<double> padded(layout.padded_points, 0.0);
        for (std::size_t band = 0; band < nbands; ++band) {
            const std::span<const std::complex<double>> box_row =
                box_values.subspan(band * layout.total_points, layout.total_points);
            const std::span<std::complex<double>> grid_row =
                grid_values.subspan(band * layout.grid_points, layout.grid_points);
            for (std::size_t component = 0; component < 2U; ++component) {
                const bool imaginary = component == 1U;
                std::fill(padded.begin(), padded.end(), 0.0);
                for (std::size_t point = 0; point < layout.total_points; ++point) {
                    const std::size_t entry = selection_entries[point];
                    const std::size_t flat = 64U * point + entry;
                    const std::size_t offset = static_cast<std::size_t>(stencil_offsets[flat]);
                    const double value = imaginary ? box_row[point].imag() : box_row[point].real();
                    padded[offset] += stencil_weights[flat] * value;
                }
                // Pᵀ：与完整链同一 pad+wrap 嵌套循环与累加序（端点折叠受限逐位一致）。
                for (std::size_t index_x = 0; index_x <= layout.size_x; ++index_x) {
                    const std::size_t grid_x = index_x % layout.size_x;
                    for (std::size_t index_y = 0; index_y <= layout.size_y; ++index_y) {
                        const std::size_t grid_y = index_y % layout.size_y;
                        const std::size_t padded_row =
                            (index_x * layout.padded_y + index_y) * layout.padded_z;
                        const std::size_t grid_row_offset =
                            (grid_x * layout.size_y + grid_y) * layout.size_z;
                        for (std::size_t index_z = 0; index_z <= layout.size_z; ++index_z) {
                            const double contribution = padded[padded_row + index_z];
                            const std::size_t target = grid_row_offset + (index_z % layout.size_z);
                            if (imaginary) {
                                grid_row[target] =
                                    std::complex<double>(grid_row[target].real(),
                                                         grid_row[target].imag() + contribution);
                            } else {
                                grid_row[target] =
                                    std::complex<double>(grid_row[target].real() + contribution,
                                                         grid_row[target].imag());
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    const std::vector<double> nodes_x = calc_uniform_nodes(layout.size_x);
    const std::vector<double> nodes_y = calc_uniform_nodes(layout.size_y);
    const std::vector<double> nodes_z = calc_uniform_nodes(layout.size_z);
    std::vector<double> padded_first(layout.padded_points, 0.0);
    std::vector<double> padded_second(layout.padded_points, 0.0);
    for (std::size_t band = 0; band < nbands; ++band) {
        const std::span<const std::complex<double>> box_row =
            box_values.subspan(band * layout.total_points, layout.total_points);
        const std::span<std::complex<double>> grid_row =
            grid_values.subspan(band * layout.grid_points, layout.grid_points);
        for (std::size_t component = 0; component < 2U; ++component) {
            const bool imaginary = component == 1U;
            for (std::size_t table = 0; table < 8U; ++table) {
                std::fill(padded_first.begin(), padded_first.end(), 0.0);
                // Eᵀ：stencil 转置 scatter 到第 table 张 Hermite 表梯度（盒/点升序固定求和序）。
                for (std::size_t point = 0; point < layout.total_points; ++point) {
                    const double* const weights = stencil_weights.data() + 64U * point;
                    const std::int64_t* const offsets = stencil_offsets.data() + 64U * point;
                    const double value =
                        imaginary ? box_row[point].imag() : box_row[point].real();
                    for (std::size_t slot = 0; slot < 8U; ++slot) {
                        const std::size_t entry = slot * 8U + table;
                        padded_first[static_cast<std::size_t>(offsets[entry])] +=
                            weights[entry] * value;
                    }
                }
                // Dᵀ：与 CubicSpline3D 构造顺序对偶的节点导数算子转置组合。
                std::span<double> current(padded_first);
                std::span<double> other(padded_second);
                const auto apply_direction = [&](std::size_t direction) {
                    apply_derivative_adjoint(nodes_x, nodes_y, nodes_z,
                                             SplineBoundary::NOT_A_KNOT, direction, current,
                                             other);
                    std::swap(current, other);
                };
                switch (table) {
                    case 0U:
                        break;
                    case 1U:
                        apply_direction(0U);
                        break;
                    case 2U:
                        apply_direction(1U);
                        break;
                    case 3U:
                        apply_direction(1U);
                        apply_direction(0U);
                        break;
                    case 4U:
                        apply_direction(2U);
                        break;
                    case 5U:
                        apply_direction(2U);
                        apply_direction(0U);
                        break;
                    case 6U:
                        apply_direction(2U);
                        apply_direction(1U);
                        break;
                    default:
                        apply_direction(1U);
                        apply_direction(2U);
                        apply_direction(0U);
                        break;
                }
                // Pᵀ：pad+wrap 端点折叠累加进全局 C-order 网格（+= 语义）。
                for (std::size_t index_x = 0; index_x <= layout.size_x; ++index_x) {
                    const std::size_t grid_x = index_x % layout.size_x;
                    for (std::size_t index_y = 0; index_y <= layout.size_y; ++index_y) {
                        const std::size_t grid_y = index_y % layout.size_y;
                        const std::size_t padded_row =
                            (index_x * layout.padded_y + index_y) * layout.padded_z;
                        const std::size_t grid_row_offset =
                            (grid_x * layout.size_y + grid_y) * layout.size_z;
                        for (std::size_t index_z = 0; index_z <= layout.size_z; ++index_z) {
                            const double contribution = current[padded_row + index_z];
                            const std::size_t target =
                                grid_row_offset + (index_z % layout.size_z);
                            if (imaginary) {
                                grid_row[target] = std::complex<double>(
                                    grid_row[target].real(),
                                    grid_row[target].imag() + contribution);
                            } else {
                                grid_row[target] = std::complex<double>(
                                    grid_row[target].real() + contribution,
                                    grid_row[target].imag());
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

void accumulate_points_to_grid(std::size_t point_count, std::span<const std::size_t> grid_shape,
                               std::span<const double> stencil_weights,
                               std::span<const std::int64_t> stencil_offsets,
                               std::span<const std::uint8_t> selection_entries,
                               std::span<const std::complex<double>> point_values,
                               std::size_t nbands, std::span<std::complex<double>> grid_values) {
    const StencilLayout layout =
        build_stencil_layout(point_count, grid_shape, stencil_weights, stencil_offsets);
    const std::size_t expected_box =
        checked_product(nbands, layout.total_points, "nbands·point_count");
    const std::size_t expected_grid =
        checked_product(nbands, layout.grid_points, "nbands·grid_points");
    if (point_values.size() != expected_box || grid_values.size() != expected_grid) {
        throw std::invalid_argument(
            "accumulate_points_to_grid: point_values/grid_values 长度不符（须为 nbands·point_count / "
            "nbands·prod(grid_shape)）");
    }
    validate_selection_entries(selection_entries, layout.total_points);
    accumulate_points_body(layout, selection_entries, stencil_weights, stencil_offsets,
                                   point_values, nbands, grid_values);
}

void accumulate_boxes_to_grid(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                              std::span<const double> stencil_weights,
                              std::span<const std::int64_t> stencil_offsets,
                              std::span<const std::uint8_t> selection_entries,
                              std::span<const std::complex<double>> box_values,
                              std::size_t nbands, std::span<std::complex<double>> grid_values) {
    const StencilLayout layout =
        parse_stencil_layout(grids, grid_shape, stencil_weights, stencil_offsets);
    const std::size_t expected_box =
        checked_product(nbands, layout.total_points, "nbands·Σnb");
    const std::size_t expected_grid =
        checked_product(nbands, layout.grid_points, "nbands·grid_points");
    if (box_values.size() != expected_box || grid_values.size() != expected_grid) {
        throw std::invalid_argument(
            "accumulate_boxes_to_grid: box_values/grid_values 长度不符（须为 nbands·Σnb / "
            "nbands·prod(grid_shape)）");
    }
    validate_selection_entries(selection_entries, layout.total_points);
    accumulate_points_body(layout, selection_entries, stencil_weights, stencil_offsets,
                                   box_values, nbands, grid_values);
}

// wave-39/W3I（ADR-0085 增补 A2）：紧凑张量积点集 gather / 精确转置 scatter 的共享校验与展开。
namespace {

std::int64_t periodic_index(std::int64_t value, std::int64_t count) {
    std::int64_t result = value % count;
    if (result < 0) {
        result += count;
    }
    return result;
}

void validate_compact_points(std::span<const double> lagrange_weights,
                             std::span<const std::int64_t> base_index,
                             std::span<const std::int64_t> z_local_slots, std::size_t point_count,
                             std::size_t size_x, std::size_t size_y, std::size_t size_z,
                             std::size_t nbands, const char* label) {
    if (size_x == 0U || size_y == 0U || size_z == 0U) {
        throw std::invalid_argument(std::string(label) + ": 网格轴长须 ≥ 1");
    }
    if (lagrange_weights.size() != checked_product(point_count, SPHERICAL_WEIGHTS, label) ||
        base_index.size() != checked_product(point_count, SPHERICAL_BASES, label)) {
        throw std::invalid_argument(std::string(label) + ": 紧凑表长须为 24·S 权 / 3·S 基下标");
    }
    if (!z_local_slots.empty() &&
        z_local_slots.size() != checked_product(point_count, SPHERICAL_NODES, label)) {
        throw std::invalid_argument(std::string(label) + ": z_local_slots 长须为 8·S");
    }
    for (std::size_t point = 0; point < point_count; ++point) {
        const std::size_t cursor = point * SPHERICAL_BASES;
        if (base_index[cursor] < 0 || base_index[cursor] >= static_cast<std::int64_t>(size_x) ||
            base_index[cursor + 1U] < 0 || base_index[cursor + 1U] >= static_cast<std::int64_t>(size_y) ||
            base_index[cursor + 2U] < 0) {
            throw std::invalid_argument(std::string(label) + ": 基格点下标越界");
        }
    }
    if (!z_local_slots.empty()) {
        for (const std::int64_t slot : z_local_slots) {
            if (slot < 0 || slot >= static_cast<std::int64_t>(size_z)) {
                throw std::invalid_argument(std::string(label) + ": 本地 z 槽号越界");
            }
        }
    }
    (void)nbands;
}

std::size_t compact_point_index(std::int64_t index_x, std::int64_t index_y, std::int64_t index_z,
                               std::int64_t count_x, std::int64_t count_y, std::int64_t count_z,
                               bool use_slots) {
    if (use_slots) {
        return static_cast<std::size_t>(index_z) * static_cast<std::size_t>(count_y * count_x) +
               static_cast<std::size_t>(index_y) * static_cast<std::size_t>(count_x) +
               static_cast<std::size_t>(index_x);
    }
    return (static_cast<std::size_t>(index_x) * static_cast<std::size_t>(count_y) +
            static_cast<std::size_t>(index_y)) * static_cast<std::size_t>(count_z) +
           static_cast<std::size_t>(index_z);
}

} // namespace

void points_compact_gather(std::span<const double> lagrange_weights,
                           std::span<const std::int64_t> base_index,
                           std::span<const std::int64_t> z_local_slots,
                           std::size_t point_count, std::size_t size_x, std::size_t size_y,
                           std::size_t size_z,
                           std::span<const std::complex<double>> grid_values,
                           std::size_t nbands, std::span<std::complex<double>> point_values) {
    validate_compact_points(lagrange_weights, base_index, z_local_slots, point_count, size_x, size_y, size_z, nbands,
                            "points_compact_gather");
    const std::size_t grid_points = checked_product(size_x, checked_product(size_y, size_z, "size_y·nz"), "grid_points");
    if (point_values.size() != checked_product(nbands, point_count, "nbands·point_count")) {
        throw std::invalid_argument("points_compact_gather: point_values 长须等于 nbands·S");
    }
    if (grid_values.size() != checked_product(nbands, grid_points, "nbands·grid_points")) {
        throw std::invalid_argument("points_compact_gather: grid_values 长须等于 nbands·grid_points");
    }
    if (nbands == 0U || point_count == 0U) {
        return;
    }
    const std::int64_t count_x = static_cast<std::int64_t>(size_x);
    const std::int64_t count_y = static_cast<std::int64_t>(size_y);
    const std::int64_t count_z = static_cast<std::int64_t>(size_z);
    const bool use_slots = !z_local_slots.empty();
    // 每条带独占自己的输入/输出槽 ⇒ 逐位与线程数无关；带内按 p、a、b、c 升序固定累加序。
#pragma omp parallel for schedule(static)
    for (std::size_t band = 0; band < nbands; ++band) {
        const std::complex<double>* grid_band = grid_values.data() + band * grid_points;
        std::complex<double>* point_band = point_values.data() + band * point_count;
        for (std::size_t point = 0; point < point_count; ++point) {
            const double* weight_x = lagrange_weights.data() + point * SPHERICAL_WEIGHTS;
            const double* weight_y = weight_x + SPHERICAL_NODES;
            const double* weight_z = weight_x + 2U * SPHERICAL_NODES;
            const std::int64_t base_x = base_index[point * SPHERICAL_BASES];
            const std::int64_t base_y = base_index[point * SPHERICAL_BASES + 1U];
            const std::int64_t base_z = base_index[point * SPHERICAL_BASES + 2U];
            const std::int64_t* slots = use_slots
                ? z_local_slots.data() + point * SPHERICAL_NODES : nullptr;
            std::complex<double> total{};
            for (std::size_t node_x = 0; node_x < SPHERICAL_NODES; ++node_x) {
                const std::int64_t index_x = periodic_index(
                    base_x + static_cast<std::int64_t>(node_x) - 3, count_x);
                for (std::size_t node_y = 0; node_y < SPHERICAL_NODES; ++node_y) {
                    const std::int64_t index_y = periodic_index(
                        base_y + static_cast<std::int64_t>(node_y) - 3, count_y);
                    const double product_pair = weight_x[node_x] * weight_y[node_y];
                    for (std::size_t node_z = 0; node_z < SPHERICAL_NODES; ++node_z) {
                        const double weight = product_pair * weight_z[node_z];
                        const std::int64_t index_z = use_slots
                            ? slots[node_z]
                            : periodic_index(base_z + static_cast<std::int64_t>(node_z) - 3, count_z);
                        total += weight * grid_band[compact_point_index(
                                                index_x, index_y, index_z, count_x, count_y, count_z, use_slots)];
                    }
                }
            }
            point_band[point] = total;
        }
    }
}

void points_compact_scatter(std::span<const double> lagrange_weights,
                            std::span<const std::int64_t> base_index,
                            std::span<const std::int64_t> z_local_slots,
                            std::size_t point_count, std::size_t size_x, std::size_t size_y,
                            std::size_t size_z,
                            std::span<const std::complex<double>> point_values,
                            std::size_t nbands, std::span<std::complex<double>> grid_values) {
    validate_compact_points(lagrange_weights, base_index, z_local_slots, point_count, size_x, size_y, size_z, nbands,
                            "points_compact_scatter");
    const std::size_t grid_points = checked_product(size_x, checked_product(size_y, size_z, "size_y·nz"), "grid_points");
    if (point_values.size() != checked_product(nbands, point_count, "nbands·point_count")) {
        throw std::invalid_argument("points_compact_scatter: point_values 长须等于 nbands·S");
    }
    if (grid_values.size() != checked_product(nbands, grid_points, "nbands·grid_points")) {
        throw std::invalid_argument("points_compact_scatter: grid_values 长须等于 nbands·grid_points");
    }
    if (nbands == 0U || point_count == 0U) {
        return;
    }
    const std::int64_t count_x = static_cast<std::int64_t>(size_x);
    const std::int64_t count_y = static_cast<std::int64_t>(size_y);
    const std::int64_t count_z = static_cast<std::int64_t>(size_z);
    const bool use_slots = !z_local_slots.empty();
#pragma omp parallel for schedule(static)
    for (std::size_t band = 0; band < nbands; ++band) {
        const std::complex<double>* point_band = point_values.data() + band * point_count;
        std::complex<double>* grid_band = grid_values.data() + band * grid_points;
        for (std::size_t point = 0; point < point_count; ++point) {
            const double value_scale = point_band[point].real();
            const double value_imaginary = point_band[point].imag();
            const double* weight_x = lagrange_weights.data() + point * SPHERICAL_WEIGHTS;
            const double* weight_y = weight_x + SPHERICAL_NODES;
            const double* weight_z = weight_x + 2U * SPHERICAL_NODES;
            const std::int64_t base_x = base_index[point * SPHERICAL_BASES];
            const std::int64_t base_y = base_index[point * SPHERICAL_BASES + 1U];
            const std::int64_t base_z = base_index[point * SPHERICAL_BASES + 2U];
            const std::int64_t* slots = use_slots
                ? z_local_slots.data() + point * SPHERICAL_NODES : nullptr;
            for (std::size_t node_x = 0; node_x < SPHERICAL_NODES; ++node_x) {
                const std::int64_t index_x = periodic_index(
                    base_x + static_cast<std::int64_t>(node_x) - 3, count_x);
                for (std::size_t node_y = 0; node_y < SPHERICAL_NODES; ++node_y) {
                    const std::int64_t index_y = periodic_index(
                        base_y + static_cast<std::int64_t>(node_y) - 3, count_y);
                    const double product_pair = weight_x[node_x] * weight_y[node_y];
                    for (std::size_t node_z = 0; node_z < SPHERICAL_NODES; ++node_z) {
                        const double weight = product_pair * weight_z[node_z];
                        const std::int64_t index_z = use_slots
                            ? slots[node_z]
                            : periodic_index(base_z + static_cast<std::int64_t>(node_z) - 3, count_z);
                        std::complex<double>& target = grid_band[compact_point_index(
                                                         index_x, index_y, index_z, count_x, count_y, count_z, use_slots)];
                        target.real(target.real() + weight * value_scale);
                        target.imag(target.imag() + weight * value_imaginary);
                    }
                }
            }
        }
    }
}

} // namespace adm
