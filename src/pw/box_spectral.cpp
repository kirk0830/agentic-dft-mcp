#include "adm/pw/box_spectral.h"

#include <algorithm>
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

void gather_boxes_to_g(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const Complex> values, std::size_t nbands, std::size_t ng,
                       std::span<const double> g_vectors, std::span<Complex> coefficients) {
    BoxSpectral::Detail& detail = box_spectral.require_detail();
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
    if (nbands == 0U || detail.nboxes == 0U || ng == 0U) {
        return; // 空批/空 G 表 no-op（gather 输出长 0）
    }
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
                for (std::size_t g = 0; g < ng; ++g) {
                    const double g_x = g_vectors[3U * g];
                    const double g_y = g_vectors[3U * g + 1U];
                    const double g_z = g_vectors[3U * g + 2U];
                    if (!std::isfinite(g_x) || !std::isfinite(g_y) || !std::isfinite(g_z)) {
                        row[g] = Complex(invalid_value, invalid_value);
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
                    row[g] += (sum * normalizer) * conjugate_phase;
                }
            }
        }
    }
}

} // namespace adm
