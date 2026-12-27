// adm C++ 核级微基准（ADR-0065，wave-22/B9）：观测工具，只报告不设门。
//
// 边界（ADR-0065 D1/D4/D6/D7）：
//   - 不是验收门：不注册 CTest、不进 CI、无计时断言；会话级基准 P1/B7 仍是性能验收真相。
//   - 只消费既有 C++ 核入口（ADR-0065 D3 白名单）；禁第二套核实现、禁改生产代码、
//     禁针对基准尺寸的分支/特判。
//   - 线程档经 OMP_NUM_THREADS env（核不接受线程数形参）；本工具自身只读 omp_get_max_threads()
//     写入报告，不调用 omp_set_num_threads。禁 >=8 线程档（由 tools/run_microbench.sh 约束）。
//   - 计量口径：确定性 RNG（固定 seed）输入 -> setup 单独计时 -> 预热 1 次 -> N 次计时取
//     中位数与 min（N 由 --repeats 配置，缺省 7）-> 结果数值 digest（变即该 case 基准失效）。
//   - 报告 JSON：{profile:{cpu,compiler,fftw,threads,commit,date}, cases:[...], slopes:[...]}。
//   - natom 扫描（ADR-0064 D7.1 实证需求）：盒求积（integrate_boxes 多行）vs hpsi_kb GEMV
//     （ng ∝ natom），natom ∈ {2,8,32,64}；log-log 斜率拟合为报告项非门。
//   - vloc G 空间逐点乘：当前无 C++ 入口（Python 侧逐点乘）-> 停报记录，禁自建核（见任务卡）。
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "adm/pw/box_fft.h"
#include "adm/pw/box_quadrature.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/grid_interpolate.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/spectral_sum.h"
#include "adm/parallel/communication_domain.h"

#ifndef ADM_BENCH_COMMIT
#define ADM_BENCH_COMMIT "unknown"
#endif

namespace adm_bench {

using namespace adm;

using Complex = std::complex<double>;

//: 纯数据记录：单个 case 的计时与数值 digest。
struct CaseRecord {
    std::string kernel;
    std::string case_name;
    std::string size_label;
    int threads = 1;
    std::size_t repeats = 7;
    double setup_millis = 0.0;
    double median_millis = 0.0;
    double smallest_millis = 0.0;
    double per_element_nanoseconds = 0.0;
    std::string digest;
    std::string notes;
};

//: log-log 斜率拟合记录（natom 扫描；报告项非门）。
struct SlopeRecord {
    std::string series;
    std::string kernel;
    double slope = 0.0;
    std::vector<std::size_t> natom_points;
    std::vector<double> median_millis;
    std::string notes;
};

struct ProfileRecord {
    std::string cpu;
    std::string compiler;
    std::string fft_library;
    int threads = 1;
    std::string commit;
    std::string timestamp;
};

struct Measurement {
    double median_millis = 0.0;
    double smallest_millis = 0.0;
};

// ---- 确定性随机流（splitmix64；跨运行逐位一致，不依赖库分布实现） ----
class RandomStream {
public:
    explicit RandomStream(std::uint64_t seed) noexcept : state_(seed) {}

    std::uint64_t next_integer() noexcept {
        state_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t value = state_;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

    //: 均匀 [-1, 1) 实数。
    double next_unit() noexcept {
        const std::uint64_t mantissa = next_integer() >> 11;
        return static_cast<double>(mantissa) * 0x1.0p-53 * 2.0 - 1.0;
    }

private:
    std::uint64_t state_ = 0;
};

void fill_double(std::span<double> values, RandomStream& stream) {
    for (double& value : values) {
        value = stream.next_unit();
    }
}

void fill_complex(std::span<Complex> values, RandomStream& stream) {
    for (Complex& value : values) {
        value = Complex(stream.next_unit(), stream.next_unit());
    }
}

// ---- digest（FNV-1a 64 位，折叠 IEEE-754 位模式；逐位与线程无关） ----
constexpr std::uint64_t FNV_OFFSET_BASIS = 14695981039346656037ULL;
constexpr std::uint64_t FNV_PRIME = 1099511628211ULL;

std::uint64_t mix_digest_word(std::uint64_t accumulator, std::uint64_t word) noexcept {
    accumulator ^= word;
    return accumulator * FNV_PRIME;
}

std::uint64_t digest_double_values(std::span<const double> values, std::uint64_t seed) {
    std::uint64_t accumulator = seed;
    for (double value : values) {
        std::uint64_t binary_word = 0;
        std::memcpy(&binary_word, &value, sizeof(binary_word));
        accumulator = mix_digest_word(accumulator, binary_word);
    }
    return accumulator;
}

std::uint64_t digest_complex_values(std::span<const Complex> values, std::uint64_t seed) {
    std::uint64_t accumulator = seed;
    for (const Complex& value : values) {
        std::uint64_t real_word = 0;
        std::uint64_t imaginary_word = 0;
        const double real_part = value.real();
        const double imaginary_part = value.imag();
        std::memcpy(&real_word, &real_part, sizeof(real_word));
        std::memcpy(&imaginary_word, &imaginary_part, sizeof(imaginary_word));
        accumulator = mix_digest_word(accumulator, real_word);
        accumulator = mix_digest_word(accumulator, imaginary_word);
    }
    return accumulator;
}

std::string format_digest(std::uint64_t digest) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(digest));
    return std::string(text);
}

// ---- 计时（setup 单独计时；act 预热 1 次 + repeats 次取中位数与 min） ----
template <typename Function>
double measure_setup(Function&& body) {
    const auto start = std::chrono::steady_clock::now();
    body();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

template <typename Function>
Measurement measure_repeats(Function&& body, std::size_t repeats) {
    body();
    std::vector<double> samples;
    samples.reserve(repeats);
    for (std::size_t index = 0; index < repeats; ++index) {
        const auto start = std::chrono::steady_clock::now();
        body();
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());
    const std::size_t count = samples.size();
    const double median = (count % 2 == 1)
                              ? samples[count / 2]
                              : 0.5 * (samples[count / 2 - 1] + samples[count / 2]);
    return Measurement{median, samples.front()};
}

double per_element_nanoseconds(double median_millis, double elements) {
    if (elements <= 0.0) {
        return 0.0;
    }
    return median_millis * 1.0e6 / elements;
}

void append_case(std::vector<CaseRecord>& records, CaseRecord record, int threads,
                 std::size_t repeats, double elements) {
    record.threads = threads;
    record.repeats = repeats;
    record.per_element_nanoseconds =
        per_element_nanoseconds(record.median_millis, elements);
    records.push_back(std::move(record));
}

// ---- 盒几何四表（BoxGridSpec 借用视图的后备存储） ----
struct GridGeometry {
    std::vector<double> origin;
    std::vector<double> spacing;
    std::vector<double> shape;
    std::vector<std::size_t> offsets;

    BoxGridSpec spec() const {
        return BoxGridSpec{std::span<const double>(origin.data(), origin.size()),
                           std::span<const double>(spacing.data(), spacing.size()),
                           std::span<const double>(shape.data(), shape.size()),
                           std::span<const std::size_t>(offsets.data(), offsets.size())};
    }
};

GridGeometry make_box_geometry(std::size_t box_count, std::size_t side) {
    GridGeometry geometry;
    geometry.origin.assign(box_count * 3, 0.0);
    geometry.spacing.assign(box_count * 3, 0.3);
    geometry.shape.assign(box_count * 3, static_cast<double>(side));
    const std::size_t box_points = side * side * side;
    geometry.offsets.assign(box_count + 1, 0);
    for (std::size_t box = 0; box < box_count; ++box) {
        geometry.offsets[box + 1] = geometry.offsets[box] + box_points;
    }
    return geometry;
}

// ---- 核分派（D10：枚举单维分派，禁布尔旗标路由） ----
enum class KernelKind {
    HpsiKb,
    IntegrateBoxes,
    InterpolationStencil,
    BoxFft,
    BoxSpectral,
    SpectralSum,
    NatomSweep,
};

struct KernelEntry {
    const char* name;
    KernelKind kind;
};

constexpr std::array<KernelEntry, 7> KERNEL_ENTRIES{{
    {"hpsi_kb", KernelKind::HpsiKb},
    {"integrate_boxes", KernelKind::IntegrateBoxes},
    {"interpolation_stencil", KernelKind::InterpolationStencil},
    {"box_fft", KernelKind::BoxFft},
    {"box_spectral", KernelKind::BoxSpectral},
    {"spectral_sum", KernelKind::SpectralSum},
    {"natom_sweep", KernelKind::NatomSweep},
}};

// ---- hpsi_kb（倒空间 kb GEMV，标度对照基准；串行域） ----
void run_hpsi_kb(std::vector<CaseRecord>& records, std::size_t repeats, int threads) {
    CommunicationDomain cd;
    struct KbSpec {
        std::size_t ng;
        std::size_t nbands;
        std::size_t kb_rank;
    };
    const std::vector<KbSpec> specs = {{256, 4, 8}, {1024, 8, 16}};
    for (const KbSpec& spec : specs) {
        const std::size_t ng = spec.ng;
        const std::size_t nbands = spec.nbands;
        const std::size_t kb_rank = spec.kb_rank;
        RandomStream stream(101);
        std::vector<Complex> coefficients(nbands * ng);
        std::vector<Complex> projectors(ng * kb_rank);
        std::vector<double> block(kb_rank * kb_rank);
        std::vector<Complex> result(nbands * ng);
        std::vector<Complex> overlap(kb_rank);
        std::vector<Complex> projected(kb_rank);
        fill_complex(coefficients, stream);
        fill_complex(projectors, stream);
        fill_double(block, stream);
        const std::array<std::span<const double>, 1> blocks{
            std::span<const double>(block.data(), block.size())};
        const std::array<std::size_t, 2> offsets = {0, kb_rank};
        const double volume = 64.0;
        auto body = [&]() {
            hpsi_kb(cd, coefficients, nbands, projectors, kb_rank, blocks, offsets, volume, result,
                    overlap, projected);
        };
        const Measurement measurement = measure_repeats(body, repeats);
        CaseRecord record;
        record.kernel = "hpsi_kb";
        record.case_name = "gemv";
        record.size_label = "ng=" + std::to_string(ng) + ",nbands=" + std::to_string(nbands) +
                            ",kb_rank=" + std::to_string(kb_rank);
        record.median_millis = measurement.median_millis;
        record.smallest_millis = measurement.smallest_millis;
        record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(result.data(), result.size()), FNV_OFFSET_BASIS));
        record.notes = "serial domain; elements=nbands*ng*kb_rank (GEMV terms)";
        append_case(records, std::move(record), threads, repeats,
                    static_cast<double>(nbands * ng * kb_rank));
    }
}

// ---- integrate_boxes（W1 单行档 + B4 多行档） ----
void run_integrate_boxes(std::vector<CaseRecord>& records, std::size_t repeats, int threads) {
    CommunicationDomain cd;
    BoxQuadrature quadrature(cd);
    struct IntegrateSpec {
        std::size_t box_count;
        std::size_t npt;
        std::size_t rows;
    };
    const std::vector<IntegrateSpec> specs = {
        {8, 1024, 1}, {32, 2048, 1}, {8, 1024, 4}, {32, 2048, 8}};
    for (const IntegrateSpec& spec : specs) {
        const std::size_t box_count = spec.box_count;
        const std::size_t npt = spec.npt;
        const std::size_t rows = spec.rows;
        RandomStream stream(102);
        std::vector<double> points(3 * npt);
        std::vector<double> weights(npt);
        std::vector<Complex> f_values(rows * npt);
        std::vector<Complex> g_values(npt);
        fill_double(points, stream);
        fill_double(weights, stream);
        fill_complex(f_values, stream);
        fill_complex(g_values, stream);
        const BoxQuadratureView<Complex> view{
            std::span<const double>(points.data(), points.size()),
            std::span<const double>(weights.data(), weights.size()),
            std::span<const Complex>(f_values.data(), f_values.size()),
            std::span<const Complex>(g_values.data(), g_values.size())};
        std::vector<BoxQuadratureView<Complex>> boxes(box_count, view);
        std::vector<Complex> results(box_count * rows);
        auto body = [&]() {
            integrate_boxes<Complex>(
                quadrature,
                std::span<const BoxQuadratureView<Complex>>(boxes.data(), boxes.size()),
                std::span<Complex>(results.data(), results.size()));
        };
        const Measurement measurement = measure_repeats(body, repeats);
        CaseRecord record;
        record.kernel = "integrate_boxes";
        record.case_name = (rows == 1) ? "single_row" : "multi_row";
        record.size_label = "box_count=" + std::to_string(box_count) + ",npt=" + std::to_string(npt) +
                            ",rows=" + std::to_string(rows);
        record.median_millis = measurement.median_millis;
        record.smallest_millis = measurement.smallest_millis;
        record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(results.data(), results.size()), FNV_OFFSET_BASIS));
        record.notes = "complex128; elements=box_count*rows*npt";
        append_case(records, std::move(record), threads, repeats,
                    static_cast<double>(box_count * rows * npt));
    }
}

// ---- build_interpolation_stencil（setup 计时）+ stencil 稀疏乘（act 计时） ----
// act 消费既有 C++ 入口 upload_points_from_grid（box_spectral.h 的 U3 核：Hermite 表构建 +
// 64 项稀疏乘）；禁自建第二套稀疏乘核。
void run_interpolation_stencil(std::vector<CaseRecord>& records, std::size_t repeats, int threads) {
    struct StencilSpec {
        std::size_t side;
        std::size_t npoints;
        std::size_t nbands;
    };
    const std::vector<StencilSpec> specs = {{16, 512, 2}, {24, 2048, 2}};
    const std::array<double, 9> cell = {6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0};
    for (const StencilSpec& spec : specs) {
        const std::size_t side = spec.side;
        const std::size_t npoints = spec.npoints;
        const std::size_t nbands = spec.nbands;
        RandomStream stream(103);
        std::vector<double> points(3 * npoints);
        for (std::size_t point = 0; point < npoints; ++point) {
            for (std::size_t direction = 0; direction < 3; ++direction) {
                const std::size_t node = stream.next_integer() % side;
                points[3 * point + direction] = 6.0 * static_cast<double>(node) /
                                           static_cast<double>(side);
            }
        }
        std::vector<double> weights(npoints * 64, 0.0);
        std::vector<std::int64_t> offsets(npoints * 64, 0);
        const double setup_millis = measure_setup([&]() {
            build_interpolation_stencil(
                std::span<const double>(points.data(), points.size()), npoints, side, side, side,
                std::span<const double>(cell.data(), cell.size()),
                std::span<double>(weights.data(), weights.size()),
                std::span<std::int64_t>(offsets.data(), offsets.size()));
        });
        const std::size_t grid_points = side * side * side;
        std::vector<Complex> grid_values(nbands * grid_points);
        std::vector<Complex> point_values(nbands * npoints);
        fill_complex(grid_values, stream);
        const std::array<std::size_t, 3> grid_shape = {side, side, side};
        auto body = [&]() {
            upload_points_from_grid(
                std::span<const std::size_t>(grid_shape.data(), grid_shape.size()), npoints,
                std::span<const double>(weights.data(), weights.size()),
                std::span<const std::int64_t>(offsets.data(), offsets.size()), grid_values, nbands,
                point_values);
        };
        const Measurement measurement = measure_repeats(body, repeats);
        CaseRecord record;
        record.kernel = "interpolation_stencil";
        record.case_name = "stencil_upload";
        record.size_label = "grid=" + std::to_string(side) + "x" + std::to_string(side) + "x" +
                            std::to_string(side) + ",npoints=" + std::to_string(npoints) +
                            ",nbands=" + std::to_string(nbands);
        record.setup_millis = setup_millis;
        record.median_millis = measurement.median_millis;
        record.smallest_millis = measurement.smallest_millis;
        record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(point_values.data(), point_values.size()), FNV_OFFSET_BASIS));
        record.notes = "setup=build_interpolation_stencil; act=upload_points_from_grid "
                       "(U3 existing entry); elements=nbands*npoints*64";
        append_case(records, std::move(record), threads, repeats,
                    static_cast<double>(nbands * npoints * 64));
    }
}

// ---- box_fft（B3：fft_boxes_to_g / fft_g_to_boxes；5-smooth + 素数对照） ----
void run_box_fft(std::vector<CaseRecord>& records, std::size_t repeats, int threads) {
    CommunicationDomain cd;
    struct FftSpec {
        std::size_t box_count;
        std::size_t side;
        std::size_t nbands;
        const char* label;
    };
    const std::vector<FftSpec> specs = {
        {4, 12, 2, "5smooth_12"}, {4, 18, 2, "5smooth_18"}, {4, 13, 2, "prime_13"}};
    for (const FftSpec& spec : specs) {
        const std::size_t box_count = spec.box_count;
        const std::size_t side = spec.side;
        const std::size_t nbands = spec.nbands;
        GridGeometry geometry = make_box_geometry(box_count, side);
        BoxGridSpec grids = geometry.spec();
        BoxFft box_fft(cd);
        const double setup_millis = measure_setup([&]() { box_fft.prepare(grids); });
        const std::size_t total_points = geometry.offsets.back();
        RandomStream stream(104);
        std::vector<Complex> values(nbands * total_points);
        std::vector<Complex> coeff(nbands * total_points);
        fill_complex(values, stream);
        fill_complex(coeff, stream);
        const std::string size_label = "box_count=" + std::to_string(box_count) + ",shape=" +
                                       std::to_string(side) + "x" + std::to_string(side) + "x" +
                                       std::to_string(side) +
                                       ",nbands=" + std::to_string(nbands);
        auto to_g_body = [&]() {
            fft_boxes_to_g<Complex>(box_fft, grids, values, nbands, coeff);
        };
        const Measurement to_g_measurement = measure_repeats(to_g_body, repeats);
        CaseRecord to_g_record;
        to_g_record.kernel = "box_fft";
        to_g_record.case_name = std::string("fft_boxes_to_g_") + spec.label;
        to_g_record.size_label = size_label;
        to_g_record.setup_millis = setup_millis;
        to_g_record.median_millis = to_g_measurement.median_millis;
        to_g_record.smallest_millis = to_g_measurement.smallest_millis;
        to_g_record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(coeff.data(), coeff.size()), FNV_OFFSET_BASIS));
        to_g_record.notes = "setup=BoxFft::prepare (shared with fft_g_to_boxes); "
                            "elements=nbands*sum_nb";
        append_case(records, std::move(to_g_record), threads, repeats,
                    static_cast<double>(nbands * total_points));
        auto g_to_boxes_body = [&]() {
            fft_g_to_boxes<Complex>(box_fft, grids, coeff, nbands, values);
        };
        const Measurement g_to_boxes_measurement = measure_repeats(g_to_boxes_body, repeats);
        CaseRecord g_record;
        g_record.kernel = "box_fft";
        g_record.case_name = std::string("fft_g_to_boxes_") + spec.label;
        g_record.size_label = size_label;
        g_record.setup_millis = setup_millis;
        g_record.median_millis = g_to_boxes_measurement.median_millis;
        g_record.smallest_millis = g_to_boxes_measurement.smallest_millis;
        g_record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(values.data(), values.size()), FNV_OFFSET_BASIS));
        g_record.notes = "setup=BoxFft::prepare (shared with fft_boxes_to_g); "
                         "elements=nbands*sum_nb";
        append_case(records, std::move(g_record), threads, repeats,
                    static_cast<double>(nbands * total_points));
    }
}

// ---- box_spectral（B3：spread_g_to_boxes / gather_boxes_to_g；w=8 与 w=12 两档） ----
void run_box_spectral(std::vector<CaseRecord>& records, std::size_t repeats, int threads) {
    CommunicationDomain cd;
    struct SpectralSpec {
        std::size_t width;
        std::size_t ng;
        std::size_t nbands;
    };
    const std::vector<SpectralSpec> specs = {
        {8, 256, 4}, {8, 512, 4}, {12, 256, 4}, {12, 512, 4}};
    GridGeometry geometry = make_box_geometry(2, 12);
    BoxGridSpec grids = geometry.spec();
    const std::size_t total_points = geometry.offsets.back();
    for (const SpectralSpec& spec : specs) {
        const std::size_t width = spec.width;
        const std::size_t ng = spec.ng;
        const std::size_t nbands = spec.nbands;
        BoxSpectral spectral(cd);
        const double setup_millis = measure_setup([&]() { spectral.prepare(grids, width); });
        RandomStream stream(105);
        std::vector<Complex> coefficients(nbands * ng);
        std::vector<Complex> gathered_coefficients(nbands * ng);
        std::vector<double> g_vectors(ng * 3);
        std::vector<Complex> values(nbands * total_points);
        fill_complex(coefficients, stream);
        fill_double(g_vectors, stream);
        fill_complex(values, stream);
        const std::string size_label = "box_count=2,shape=12x12x12,nbands=" + std::to_string(nbands) +
                                       ",ng=" + std::to_string(ng) +
                                       ",w=" + std::to_string(width);
        auto spread_body = [&]() {
            spread_g_to_boxes(spectral, grids, coefficients, nbands, ng, g_vectors, values);
        };
        const Measurement spread_measurement = measure_repeats(spread_body, repeats);
        CaseRecord spread_record;
        spread_record.kernel = "box_spectral";
        spread_record.case_name = "spread_g_to_boxes_w" + std::to_string(width);
        spread_record.size_label = size_label;
        spread_record.setup_millis = setup_millis;
        spread_record.median_millis = spread_measurement.median_millis;
        spread_record.smallest_millis = spread_measurement.smallest_millis;
        spread_record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(values.data(), values.size()), FNV_OFFSET_BASIS));
        spread_record.notes = "setup=BoxSpectral::prepare (shared with gather); "
                              "elements=nbands*ng (G terms)";
        append_case(records, std::move(spread_record), threads, repeats,
                    static_cast<double>(nbands * ng));
        auto gather_body = [&]() {
            gather_boxes_to_g(spectral, grids, values, nbands, ng, g_vectors, gathered_coefficients);
        };
        const Measurement gather_measurement = measure_repeats(gather_body, repeats);
        CaseRecord gather_record;
        gather_record.kernel = "box_spectral";
        gather_record.case_name = "gather_boxes_to_g_w" + std::to_string(width);
        gather_record.size_label = size_label;
        gather_record.setup_millis = setup_millis;
        gather_record.median_millis = gather_measurement.median_millis;
        gather_record.smallest_millis = gather_measurement.smallest_millis;
        gather_record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(gathered_coefficients.data(), gathered_coefficients.size()),
            FNV_OFFSET_BASIS));
        gather_record.notes = "setup=BoxSpectral::prepare (shared with spread); "
                              "elements=nbands*ng (G terms)";
        append_case(records, std::move(gather_record), threads, repeats,
                    static_cast<double>(nbands * ng));
    }
}

// ---- spectral_sum（W4 oracle，标度下界参照） ----
void run_spectral_sum(std::vector<CaseRecord>& records, std::size_t repeats, int threads) {
    struct SumSpec {
        std::size_t nbands;
        std::size_t ng;
        std::size_t npoints;
    };
    const std::vector<SumSpec> specs = {{4, 128, 256}, {4, 512, 1024}};
    for (const SumSpec& spec : specs) {
        const std::size_t nbands = spec.nbands;
        const std::size_t ng = spec.ng;
        const std::size_t npoints = spec.npoints;
        RandomStream stream(106);
        std::vector<Complex> coefficients(nbands * ng);
        std::vector<double> g_vectors(ng * 3);
        std::vector<double> points(npoints * 3);
        std::vector<Complex> results(nbands * npoints);
        fill_complex(coefficients, stream);
        fill_double(g_vectors, stream);
        fill_double(points, stream);
        auto body = [&]() {
            spectral_sum(coefficients, nbands, ng, g_vectors, points, npoints, results);
        };
        const Measurement measurement = measure_repeats(body, repeats);
        CaseRecord record;
        record.kernel = "spectral_sum";
        record.case_name = "oracle";
        record.size_label = "nbands=" + std::to_string(nbands) + ",ng=" + std::to_string(ng) +
                            ",npoints=" + std::to_string(npoints);
        record.median_millis = measurement.median_millis;
        record.smallest_millis = measurement.smallest_millis;
        record.digest = format_digest(digest_complex_values(
            std::span<const Complex>(results.data(), results.size()), FNV_OFFSET_BASIS));
        record.notes = "local kernel; elements=nbands*npoints*ng (phase terms)";
        append_case(records, std::move(record), threads, repeats,
                    static_cast<double>(nbands * npoints * ng));
    }
}

SlopeRecord fit_log_log_slope(const std::string& series, const std::string& kernel,
                              const std::vector<std::size_t>& atoms,
                              const std::vector<double>& medians) {
    double sum_log_atom = 0.0;
    double sum_log_time = 0.0;
    double sum_log_atom_squared = 0.0;
    double sum_log_product = 0.0;
    const double count = static_cast<double>(atoms.size());
    for (std::size_t index = 0; index < atoms.size(); ++index) {
        const double log_atom = std::log(static_cast<double>(atoms[index]));
        const double log_time = std::log(std::max(medians[index], 1.0e-12));
        sum_log_atom += log_atom;
        sum_log_time += log_time;
        sum_log_atom_squared += log_atom * log_atom;
        sum_log_product += log_atom * log_time;
    }
    const double denominator = count * sum_log_atom_squared - sum_log_atom * sum_log_atom;
    SlopeRecord slope_record;
    slope_record.series = series;
    slope_record.kernel = kernel;
    slope_record.slope =
        (denominator != 0.0)
            ? (count * sum_log_product - sum_log_atom * sum_log_time) / denominator
            : 0.0;
    slope_record.natom_points = atoms;
    slope_record.median_millis = medians;
    slope_record.notes =
        "log-log least squares on median_ms; expected box=1, reciprocal=2 "
        "(report only, not gate)";
    return slope_record;
}

// ---- natom 扫描（ADR-0064 D7.1）：盒求积多行 vs hpsi_kb GEMV，natom ∈ {2,8,32,64} ----
void run_natom_sweep(std::vector<CaseRecord>& records, std::vector<SlopeRecord>& slopes,
                     std::size_t repeats, int threads) {
    CommunicationDomain cd;
    const std::vector<std::size_t> atoms = {2, 8, 32, 64};
    const std::size_t npt = 2048;
    const std::size_t rows = 8;
    const std::size_t nbands = 4;
    const std::size_t channels_per_atom = 4;
    const std::size_t ng_per_atom = 64;
    std::vector<double> box_medians;
    std::vector<double> kb_medians;
    for (const std::size_t natom : atoms) {
        {
            const std::size_t box_count = natom;
            BoxQuadrature quadrature(cd);
            RandomStream stream(107);
            std::vector<double> points(3 * npt);
            std::vector<double> weights(npt);
            std::vector<Complex> f_values(rows * npt);
            std::vector<Complex> g_values(npt);
            fill_double(points, stream);
            fill_double(weights, stream);
            fill_complex(f_values, stream);
            fill_complex(g_values, stream);
            const BoxQuadratureView<Complex> view{
                std::span<const double>(points.data(), points.size()),
                std::span<const double>(weights.data(), weights.size()),
                std::span<const Complex>(f_values.data(), f_values.size()),
                std::span<const Complex>(g_values.data(), g_values.size())};
            std::vector<BoxQuadratureView<Complex>> boxes(box_count, view);
            std::vector<Complex> results(box_count * rows);
            auto body = [&]() {
                integrate_boxes<Complex>(
                    quadrature,
                    std::span<const BoxQuadratureView<Complex>>(boxes.data(), boxes.size()),
                    std::span<Complex>(results.data(), results.size()));
            };
            const Measurement measurement = measure_repeats(body, repeats);
            box_medians.push_back(measurement.median_millis);
            CaseRecord record;
            record.kernel = "natom_sweep_box";
            record.case_name = "natom_scan";
            record.size_label = "natom=" + std::to_string(natom) +
                                ",box_count=" + std::to_string(box_count) +
                                ",npt=" + std::to_string(npt) +
                                ",rows=" + std::to_string(rows);
            record.median_millis = measurement.median_millis;
            record.smallest_millis = measurement.smallest_millis;
            record.digest = format_digest(digest_complex_values(
                std::span<const Complex>(results.data(), results.size()), FNV_OFFSET_BASIS));
            record.notes = "series=box; npt/rows fixed, box_count=natom; "
                           "elements=box_count*rows*npt; slope in report.slopes";
            append_case(records, std::move(record), threads, repeats,
                        static_cast<double>(box_count * rows * npt));
        }
        {
            const std::size_t ng = ng_per_atom * natom;
            const std::size_t kb_rank = channels_per_atom * natom;
            RandomStream stream(108);
            std::vector<Complex> coefficients(nbands * ng);
            std::vector<Complex> projectors(ng * kb_rank);
            std::vector<double> block(kb_rank * kb_rank);
            std::vector<Complex> result(nbands * ng);
            std::vector<Complex> overlap(kb_rank);
            std::vector<Complex> projected(kb_rank);
            fill_complex(coefficients, stream);
            fill_complex(projectors, stream);
            fill_double(block, stream);
            const std::array<std::span<const double>, 1> blocks{
                std::span<const double>(block.data(), block.size())};
            const std::array<std::size_t, 2> offsets = {0, kb_rank};
            const double volume = 64.0;
            auto body = [&]() {
                hpsi_kb(cd, coefficients, nbands, projectors, kb_rank, blocks, offsets, volume,
                        result, overlap, projected);
            };
            const Measurement measurement = measure_repeats(body, repeats);
            kb_medians.push_back(measurement.median_millis);
            CaseRecord record;
            record.kernel = "natom_sweep_kb";
            record.case_name = "natom_scan";
            record.size_label = "natom=" + std::to_string(natom) +
                                ",ng=" + std::to_string(ng) +
                                ",kb_rank=" + std::to_string(kb_rank) +
                                ",nbands=" + std::to_string(nbands);
            record.median_millis = measurement.median_millis;
            record.smallest_millis = measurement.smallest_millis;
            record.digest = format_digest(digest_complex_values(
                std::span<const Complex>(result.data(), result.size()), FNV_OFFSET_BASIS));
            record.notes = "series=kb; nbands fixed, ng=64*natom, kb_rank=4*natom; "
                           "elements=nbands*ng*kb_rank; slope in report.slopes";
            append_case(records, std::move(record), threads, repeats,
                        static_cast<double>(nbands * ng * kb_rank));
        }
    }
    slopes.push_back(fit_log_log_slope("box_quadrature", "natom_sweep_box", atoms, box_medians));
    slopes.push_back(fit_log_log_slope("kb_reciprocal", "natom_sweep_kb", atoms, kb_medians));
}

void run_kernel(KernelKind kind, std::vector<CaseRecord>& records,
                std::vector<SlopeRecord>& slopes, std::size_t repeats, int threads) {
    switch (kind) {
    case KernelKind::HpsiKb:
        run_hpsi_kb(records, repeats, threads);
        break;
    case KernelKind::IntegrateBoxes:
        run_integrate_boxes(records, repeats, threads);
        break;
    case KernelKind::InterpolationStencil:
        run_interpolation_stencil(records, repeats, threads);
        break;
    case KernelKind::BoxFft:
        run_box_fft(records, repeats, threads);
        break;
    case KernelKind::BoxSpectral:
        run_box_spectral(records, repeats, threads);
        break;
    case KernelKind::SpectralSum:
        run_spectral_sum(records, repeats, threads);
        break;
    case KernelKind::NatomSweep:
        run_natom_sweep(records, slopes, repeats, threads);
        break;
    }
}

// ---- 环境元数据 ----
std::string read_cpu_model() {
    std::ifstream file("/proc/cpuinfo");
    std::string line;
    while (std::getline(file, line)) {
        if (line.rfind("model name", 0) == 0) {
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string model = line.substr(colon + 1);
                const std::size_t first = model.find_first_not_of(" \t");
                if (first != std::string::npos) {
                    model.erase(0, first);
                }
                return model;
            }
        }
    }
    return "unknown";
}

std::string current_timestamp() {
    const std::time_t epoch_time = std::time(nullptr);
    std::tm time_parts{};
    gmtime_r(&epoch_time, &time_parts);
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &time_parts);
    return std::string(text);
}

ProfileRecord make_profile(int threads) {
    ProfileRecord profile;
    profile.cpu = read_cpu_model();
    profile.compiler = std::string(__VERSION__);
    profile.fft_library = std::string(fftw_version);
    profile.threads = threads;
    profile.commit = ADM_BENCH_COMMIT;
    profile.timestamp = current_timestamp();
    return profile;
}

// ---- JSON 输出（无第三方依赖） ----
void write_report_string(std::ostream& report_stream, const std::string& text) {
    report_stream << '"';
    for (const char character : text) {
        switch (character) {
        case '"':
            report_stream << "\\\"";
            break;
        case '\\':
            report_stream << "\\\\";
            break;
        case '\n':
            report_stream << "\\n";
            break;
        case '\r':
            report_stream << "\\r";
            break;
        case '\t':
            report_stream << "\\t";
            break;
        default: {
            const unsigned char byte = static_cast<unsigned char>(character);
            if (byte < 0x20) {
                char escape[8];
                std::snprintf(escape, sizeof(escape), "\\u%04x", byte);
                report_stream << escape;
            } else {
                report_stream << character;
            }
            break;
        }
        }
    }
    report_stream << '"';
}

void write_report_file(const std::string& path, const ProfileRecord& profile,
                       const std::vector<CaseRecord>& records,
                       const std::vector<SlopeRecord>& slopes) {
    std::ofstream report_stream(path);
    if (!report_stream) {
        throw std::runtime_error("无法写入报告文件：" + path);
    }
    report_stream << std::fixed << std::setprecision(6);
    report_stream << "{\n";
    report_stream << "  \"profile\": {\n";
    report_stream << "    \"cpu\": ";
    write_report_string(report_stream, profile.cpu);
    report_stream << ",\n    \"compiler\": ";
    write_report_string(report_stream, profile.compiler);
    report_stream << ",\n    \"fftw\": ";
    write_report_string(report_stream, profile.fft_library);
    report_stream << ",\n    \"threads\": " << profile.threads;
    report_stream << ",\n    \"commit\": ";
    write_report_string(report_stream, profile.commit);
    report_stream << ",\n    \"date\": ";
    write_report_string(report_stream, profile.timestamp);
    report_stream << "\n  },\n";
    report_stream << "  \"cases\": [\n";
    for (std::size_t index = 0; index < records.size(); ++index) {
        const CaseRecord& record = records[index];
        report_stream << "    {\"kernel\": ";
        write_report_string(report_stream, record.kernel);
        report_stream << ", \"case\": ";
        write_report_string(report_stream, record.case_name);
        report_stream << ", \"size\": ";
        write_report_string(report_stream, record.size_label);
        report_stream << ", \"threads\": " << record.threads;
        report_stream << ", \"repeats\": " << record.repeats;
        report_stream << ", \"setup_ms\": " << record.setup_millis;
        report_stream << ", \"median_ms\": " << record.median_millis;
        report_stream << ", \"min_ms\": " << record.smallest_millis;
        report_stream << ", \"per_element_ns\": " << record.per_element_nanoseconds;
        report_stream << ", \"digest\": ";
        write_report_string(report_stream, record.digest);
        report_stream << ", \"notes\": ";
        write_report_string(report_stream, record.notes);
        report_stream << "}";
        if (index + 1 < records.size()) {
            report_stream << ",";
        }
        report_stream << "\n";
    }
    report_stream << "  ],\n";
    report_stream << "  \"slopes\": [\n";
    for (std::size_t index = 0; index < slopes.size(); ++index) {
        const SlopeRecord& slope = slopes[index];
        report_stream << "    {\"series\": ";
        write_report_string(report_stream, slope.series);
        report_stream << ", \"kernel\": ";
        write_report_string(report_stream, slope.kernel);
        report_stream << ", \"slope\": " << slope.slope;
        report_stream << ", \"points\": [";
        for (std::size_t point = 0; point < slope.natom_points.size(); ++point) {
            if (point != 0) {
                report_stream << ", ";
            }
            report_stream << "{\"natom\": " << slope.natom_points[point]
                << ", \"median_ms\": " << slope.median_millis[point] << "}";
        }
        report_stream << "], \"notes\": ";
        write_report_string(report_stream, slope.notes);
        report_stream << "}";
        if (index + 1 < slopes.size()) {
            report_stream << ",";
        }
        report_stream << "\n";
    }
    report_stream << "  ]\n";
    report_stream << "}\n";
}

// ---- 稳定格式计时表（stdout） ----
void print_table(const std::vector<CaseRecord>& records) {
    std::cout << "kernel\tcase\tsize\tthreads\trepeats\tsetup_ms\tmedian_ms\tmin_ms\t"
                 "per_element_ns\tdigest\tnotes\n";
    std::cout << std::fixed << std::setprecision(6);
    for (const CaseRecord& record : records) {
        std::cout << record.kernel << '\t' << record.case_name << '\t' << record.size_label << '\t'
                  << record.threads << '\t' << record.repeats << '\t' << record.setup_millis
                  << '\t' << record.median_millis << '\t' << record.smallest_millis << '\t'
                  << record.per_element_nanoseconds << '\t' << record.digest << '\t'
                  << record.notes << '\n';
    }
}

const KernelEntry* find_kernel(const std::string& name) {
    for (const KernelEntry& entry : KERNEL_ENTRIES) {
        if (name == entry.name) {
            return &entry;
        }
    }
    return nullptr;
}

struct CommandOptions {
    std::vector<KernelKind> kinds;
    std::string report_path;
    std::size_t repeats = 7;
    bool list_only = false;
};

void print_usage(std::ostream& report_stream) {
    report_stream << "用法: microbench [--all | --kernel <name>] [--json <path>] [--repeats N] [--list]\n"
        << "内核名: ";
    for (const KernelEntry& entry : KERNEL_ENTRIES) {
        report_stream << entry.name << ' ';
    }
    report_stream << "\n";
}

void insert_kind(CommandOptions& options, KernelKind kind) {
    if (std::find(options.kinds.begin(), options.kinds.end(), kind) == options.kinds.end()) {
        options.kinds.push_back(kind);
    }
}

// 返回 0 = 正常继续，1 = 已打印帮助（退出 0），2 = 用法错误（退出 2）。
int parse_options(int argc, char** argv, CommandOptions& options) {
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--list") {
            options.list_only = true;
        } else if (argument == "--all") {
            for (const KernelEntry& entry : KERNEL_ENTRIES) {
                insert_kind(options, entry.kind);
            }
        } else if (argument == "--kernel") {
            if (index + 1 >= argc) {
                std::cerr << "错误：--kernel 需要内核名\n";
                return 2;
            }
            const KernelEntry* entry = find_kernel(argv[index + 1]);
            if (entry == nullptr) {
                std::cerr << "错误：未知内核名：" << argv[index + 1] << "\n";
                return 2;
            }
            insert_kind(options, entry->kind);
            ++index;
        } else if (argument == "--json") {
            if (index + 1 >= argc) {
                std::cerr << "错误：--json 需要输出路径\n";
                return 2;
            }
            options.report_path = argv[index + 1];
            ++index;
        } else if (argument == "--repeats") {
            if (index + 1 >= argc) {
                std::cerr << "错误：--repeats 需要正整数\n";
                return 2;
            }
            try {
                const unsigned long parsed = std::stoul(argv[index + 1]);
                if (parsed == 0) {
                    std::cerr << "错误：--repeats 必须 >= 1\n";
                    return 2;
                }
                options.repeats = static_cast<std::size_t>(parsed);
            } catch (const std::exception&) {
                std::cerr << "错误：--repeats 不是有效整数：" << argv[index + 1] << "\n";
                return 2;
            }
            ++index;
        } else if (argument == "--help" || argument == "-h") {
            print_usage(std::cout);
            return 1;
        } else {
            std::cerr << "错误：未知参数：" << argument << "\n";
            return 2;
        }
    }
    if (options.list_only) {
        return 0;
    }
    if (options.kinds.empty()) {
        std::cerr << "错误：须指定 --kernel <name>、--all 或 --list\n";
        return 2;
    }
    return 0;
}

} // namespace adm_bench

int main(int argc, char** argv) {
    using namespace adm_bench;
    CommandOptions options;
    const int parse_status = parse_options(argc, argv, options);
    if (parse_status == 1) {
        return 0;
    }
    if (parse_status != 0) {
        print_usage(std::cerr);
        return 2;
    }
    if (options.list_only) {
        for (const KernelEntry& entry : KERNEL_ENTRIES) {
            std::cout << entry.name << '\n';
        }
        return 0;
    }
    try {
        const int threads = omp_get_max_threads();
        std::vector<CaseRecord> records;
        std::vector<SlopeRecord> slopes;
        for (const KernelKind kind : options.kinds) {
            run_kernel(kind, records, slopes, options.repeats, threads);
        }
        const ProfileRecord profile = make_profile(threads);
        std::cout << "profile: cpu=" << profile.cpu << "; compiler=" << profile.compiler
                  << "; fftw=" << profile.fft_library << "; threads=" << profile.threads
                  << "; commit=" << profile.commit << "; date=" << profile.timestamp << "\n";
        print_table(records);
        if (!options.report_path.empty()) {
            write_report_file(options.report_path, profile, records, slopes);
            std::cout << "report: " << options.report_path << "\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "错误：" << error.what() << "\n";
        return 1;
    }
    return 0;
}
