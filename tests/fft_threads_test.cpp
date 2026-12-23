#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fftw3.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iterator>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_threads.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

// wave-3/16a-7-T1：FFTW threads 使能（init_fft_threads / cleanup_fft_threads）只配置 FFTW 的
// 全局 planner，既有 3-pass FFT 核（make_fft_plans / fft_grid_to_g / fft_g_to_grid）零改动。
// 本文件钉三件事：① nthreads=1 与默认串行规划**逐位**相同（零 golden churn 的代数依据）；
// ② nthreads>1 的数值差在既有 GOLDEN_TOL 量级内；③ planner 配置确实施加于**其后**创建的 plan
// （用 fftw_planner_nthreads 与 FFTW 的 work-loop 回调两路观测，防"参数被忽略"的回退）。

namespace {

using Complex = std::complex<double>;

//: 与 fft_kernel_test 同一判据（FFTW 内部求和序的舍入，非逐位）。
constexpr double GOLDEN_TOL = 1e-12;
//: 多线程门用的线程数（本机 12 核；4 足以让 FFTW 把批量变换切给多个 work item）。
constexpr int THREAD_COUNT = 4;

//: 一个 FFT 网格算例：维度 + 圆柱球内集合的半径（与 fft_kernel_test 同一构造方式）。
struct Case {
    std::size_t ngrid_x;
    std::size_t ngrid_y;
    std::size_t ngrid_z;
    std::int32_t radius;
};

std::vector<Case> fft_cases() {
    // 覆盖：小网格、本案 3-pass slab/stick 代表尺寸、偶数维度（含 Nyquist 落在偶数轴上）。
    return {{6U, 6U, 4U, 2}, {8U, 8U, 6U, 3}, {5U, 7U, 4U, 2}};
}

// --- 布局：网格维度 + 球内 stick 集合（stick 按全局棒号 ix·ngrid_y+iy 升序） -------------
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

std::size_t column_offset(const Layout& layout, std::size_t istick) {
    const auto column_x = static_cast<std::size_t>(layout.stick_columns[istick * 2]);
    const auto column_y = static_cast<std::size_t>(layout.stick_columns[istick * 2 + 1]);
    return column_y * layout.ngrid_x + column_x;
}

Layout make_cylinder_layout(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                            std::int32_t radius) {
    Layout layout;
    layout.ngrid_x = ngrid_x;
    layout.ngrid_y = ngrid_y;
    layout.ngrid_z = ngrid_z;
    const auto center_x = static_cast<std::int32_t>(ngrid_x / 2);
    const auto center_y = static_cast<std::int32_t>(ngrid_y / 2);
    for (std::int32_t column_x = 0; column_x < static_cast<std::int32_t>(ngrid_x); ++column_x) {
        for (std::int32_t column_y = 0; column_y < static_cast<std::int32_t>(ngrid_y); ++column_y) {
            if (std::abs(column_x - center_x) + std::abs(column_y - center_y) > radius) {
                continue;
            }
            layout.stick_columns.push_back(column_x);
            layout.stick_columns.push_back(column_y);
            layout.stick_len.push_back(ngrid_z);
            std::vector<std::size_t> full(ngrid_z);
            for (std::size_t iplane = 0; iplane < ngrid_z; ++iplane) {
                full[iplane] = iplane;
            }
            layout.planes.push_back(full);
        }
    }
    return layout;
}

Layout make_layout(const Case& item) {
    return make_cylinder_layout(item.ngrid_x, item.ngrid_y, item.ngrid_z, item.radius);
}

adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

std::size_t scratch_count(const adm::FftGridRankPartition& part, std::size_t ngrid_z) {
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

// --- T003 映射：本 rank 球内系数的 g_index_fft（stick 位置），与 fft_kernel_test 同构造 --
adm::PlanewaveParallelMapping make_mapping(const Layout& layout,
                                           const adm::FftGridRankPartition& part) {
    adm::PlanewaveParallelMapping map;
    if (part.ng_local == 0) {
        return map;
    }
    const std::size_t npt_plane = plane_size(layout);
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
            map.g_index_grid[row] =
                static_cast<std::int32_t>(column_offset(layout, istick) + iplane * npt_plane);
            row += 1;
            global_ordinal += 1;
        }
        local_row += 1;
    }
    return map;
}

// --- setup 期一次性装配：工作缓冲 + 转置 scratch + plan 缓存（plan 绑定缓冲地址） --------
struct Workspace {
    Workspace(const Layout& layout, const adm::FftGridRankPartition& part)
        : slab_work(part.nplane_local * plane_size(layout)),
          stick_work(part.ns_local * layout.ngrid_z), send_buf(scratch_count(part, layout.ngrid_z)),
          recv_buf(scratch_count(part, layout.ngrid_z)),
          // ADR-0079 D3：布局校验工作区 caller-owned、setup 定尺复用。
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

void forward(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
             const adm::PlanewaveParallelMapping& map, const Layout& layout,
             std::span<const Complex> field_grid, std::span<Complex> field_g, Workspace& work) {
    adm::fft_grid_to_g(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                       layout.stick_columns, field_grid, field_g, work.slab_work, work.stick_work,
                       work.send_buf, work.recv_buf, work.plans, work.validate_taken,
                       work.validate_locals, work.validate_counts);
}

void inverse(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
             const adm::PlanewaveParallelMapping& map, const Layout& layout,
             std::span<const Complex> field_g, std::span<Complex> field_grid, Workspace& work) {
    adm::fft_g_to_grid(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                       layout.stick_columns, field_g, field_grid, work.slab_work, work.stick_work,
                       work.send_buf, work.recv_buf, work.plans, work.validate_taken,
                       work.validate_locals, work.validate_counts);
}

// 确定性伪随机（测试只需可复现）。
double pseudo_random(std::size_t seed) {
    std::size_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    state ^= state >> 33;
    state *= 0xff51afd7ed558ccdULL;
    state ^= state >> 33;
    return static_cast<double>(state % 2000001ULL) / 1000000.0 - 1.0;
}

void fill_random(std::span<Complex> values, std::size_t seed_base) {
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] =
            Complex(pseudo_random(seed_base + 2 * index), pseudo_random(seed_base + 2 * index + 1));
    }
}

// 数值写进 xml 时保留全精度（std::to_string 只有 6 位，会把 1e-17 量级差显示成 0.000000）。
std::string format_double(double value) {
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

// 逐位判据：返回 real 或 imag 不完全相同的元素个数（0 即 maxabs=0 的逐位相同）。
std::size_t count_bitwise_difference(std::span<const Complex> actual,
                                     std::span<const Complex> expect) {
    if (actual.size() != expect.size()) {
        return std::max(actual.size(), expect.size());
    }
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (actual[index].real() != expect[index].real() ||
            actual[index].imag() != expect[index].imag()) {
            mismatches += 1;
        }
    }
    return mismatches;
}

// 容差判据：max|差| / max(1, max|期望|)；largest 回传绝对最大差（写进断言消息，不粉饰）。
double relative_difference(std::span<const Complex> actual, std::span<const Complex> expect,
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

// FFTW 执行期 work-loop 的探针：把并行 loop 换成**串行**跑完所有 work item 并记账。
// 线程数由全局 planner 决定，只有真正按多线程规划的 plan 才会调到这里（nthreads=1 的 plan 不调），
// 故它是"配置是否生效"的直测观测量（fftw_planner_nthreads 只看配置，这里看实际执行路径）。
struct ThreadLoopProbe {
    int calls = 0;
    int max_work_items = 0;
};

void serial_work_loop(void* (*work)(char*), char* jobdata, std::size_t element_size, int work_items,
                      void* data) {
    auto& probe = *static_cast<ThreadLoopProbe*>(data);
    probe.calls += 1;
    probe.max_work_items = std::max(probe.max_work_items, work_items);
    for (int item = 0; item < work_items; ++item) {
        (void)work(jobdata + static_cast<std::size_t>(item) * element_size);
    }
}

// --- 冻结 FFT golden 数据的零 churn 摘要（T6） -----------------------------------------
// 下面的摘要常量 = tests/data/fft_kernel/*（仅 golden 数据文件集，含 README）的 FNV-1a 64 指纹。
// 任何"悄悄改动冻结 golden"都会改这里，从而必须先改测试常量并在任务卡里说明理由。
// ADR-0061（并行 FFT 路线退休删除）：原生成器脚本已移入仓外隔离区，
// golden 冻结为历史参考、不再可再生（可再生性丧失为用户接受代价）；因此本门只钉冻结 golden
// 数据本身，不再涵盖生成器，也不 over-claim 再生能力。
// 基线重算记录：2026-12-18（R5 卡，ADR-0061）——digest 文件集去掉已隔离的生成器脚本，
// golden 数据文件零改动；原值 913097654598904472（含生成器文件集）留注备查。
constexpr std::uint64_t GOLDEN_DIGEST = 15410262445153409697ULL;
constexpr std::uint64_t FNV_OFFSET_BASIS = 14695981039346656037ULL;
constexpr std::uint64_t FNV_PRIME = 1099511628211ULL;

std::uint64_t update_digest(std::uint64_t digest, std::string::const_iterator begin,
                            std::string::const_iterator last) {
    for (auto cursor = begin; cursor != last; ++cursor) {
        digest ^= static_cast<unsigned char>(*cursor);
        digest *= FNV_PRIME;
    }
    return digest;
}

std::string read_whole_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::string();
    }
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

} // namespace

// T1（核心逐位门）：nthreads=1 的规划与默认串行规划必须**逐位**相同——这是"threads 使能不引入
// 任何数值差"的代数依据，也是既有 golden 在默认（串行）配置下零 churn 的前提。
TEST(FftThreadsTest, SerialBitwiseIdentical) {
    const adm::CommunicationDomain cd;
    for (const Case& item : fft_cases()) {
        const Layout layout = make_layout(item);
        const adm::FftGridRankPartition part = make_partition(layout, cd);
        const adm::PlanewaveParallelMapping map = make_mapping(layout, part);

        std::vector<Complex> field_grid(part.nplane_local * plane_size(layout));
        fill_random(field_grid, 11U + item.ngrid_x * 7U + item.ngrid_y);
        std::vector<Complex> serial_g(part.ng_local);
        std::vector<Complex> threaded_g(part.ng_local);
        std::vector<Complex> serial_grid(field_grid.size());
        std::vector<Complex> threaded_grid(field_grid.size());

        // 参考：完全不动全局 planner（默认串行）。
        {
            Workspace work(layout, part);
            forward(cd, part, map, layout, field_grid, serial_g, work);
            inverse(cd, part, map, layout, serial_g, serial_grid, work);
        }
        // 对照：nthreads=1（配置线程支持但线程数=串行）。
        adm::init_fft_threads(1);
        {
            Workspace work(layout, part);
            forward(cd, part, map, layout, field_grid, threaded_g, work);
            inverse(cd, part, map, layout, threaded_g, threaded_grid, work);
        }
        EXPECT_EQ(fftw_planner_nthreads(), 1);
        EXPECT_EQ(count_bitwise_difference(threaded_g, serial_g), 0U)
            << "正向在 nthreads=1 下与串行不逐位（网格 " << item.ngrid_x << "x" << item.ngrid_y
            << "x" << item.ngrid_z << "）";
        EXPECT_EQ(count_bitwise_difference(threaded_grid, serial_grid), 0U)
            << "逆向在 nthreads=1 下与串行不逐位（网格 " << item.ngrid_x << "x" << item.ngrid_y
            << "x" << item.ngrid_z << "）";
    }
}

// T2（容差门）：nthreads>1 只允许 FFTW 内部求和序带来的舍入差（实测应 ~1e-16 量级，
// GOLDEN_TOL=1e-12 有数量级余量）。同时钉住全局 planner 确实收到 nthreads（防参数被忽略的回退）。
TEST(FftThreadsTest, MultiThreadWithinTolerance) {
    const adm::CommunicationDomain cd;
    for (const Case& item : fft_cases()) {
        const Layout layout = make_layout(item);
        const adm::FftGridRankPartition part = make_partition(layout, cd);
        const adm::PlanewaveParallelMapping map = make_mapping(layout, part);

        std::vector<Complex> field_grid(part.nplane_local * plane_size(layout));
        fill_random(field_grid, 23U + item.ngrid_z * 5U);
        std::vector<Complex> serial_g(part.ng_local);
        std::vector<Complex> threaded_g(part.ng_local);

        {
            Workspace work(layout, part);
            forward(cd, part, map, layout, field_grid, serial_g, work);
        }
        adm::init_fft_threads(THREAD_COUNT);
        EXPECT_EQ(fftw_planner_nthreads(), THREAD_COUNT) << "全局 planner 未收到请求的线程数";
        {
            Workspace work(layout, part);
            forward(cd, part, map, layout, field_grid, threaded_g, work);
        }

        double largest = 0.0;
        const double deviation = relative_difference(threaded_g, serial_g, largest);
        const std::string prefix = "grid_" + std::to_string(item.ngrid_x) + "x" +
                                   std::to_string(item.ngrid_y) + "x" +
                                   std::to_string(item.ngrid_z);
        RecordProperty(prefix + "_max_abs_dev", format_double(largest));
        RecordProperty(prefix + "_max_rel_dev", format_double(deviation));
        RecordProperty(prefix + "_bitwise_mismatches",
                       std::to_string(count_bitwise_difference(threaded_g, serial_g)));
        RecordProperty(prefix + "_planner_nthreads", std::to_string(fftw_planner_nthreads()));
        EXPECT_LE(deviation, GOLDEN_TOL) << "nthreads=" << THREAD_COUNT << " 的数值差超容差（网格 "
                                         << prefix << "，maxabs=" << largest << "）";
    }
}

// T3（配置时序门）：init_fft_threads 只影响**其后**创建的 plan。
//  - 既有 plan（nthreads=1 时建）在重配成 4 之后重跑，结果逐位不变（地址绑定的 plan
//  不受重配影响）；
//  - 重配后新建的 plan 数值在容差内，且执行期确实走多线程 work-loop（探针 calls>0、items>1），
//    而旧 plan 的执行路径仍是单 work item（探针不被调用）。
TEST(FftThreadsTest, PlannerConfigBeforePlan) {
    const adm::CommunicationDomain cd;
    const Case item{6U, 6U, 4U, 2};
    const Layout layout = make_layout(item);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);

    std::vector<Complex> field_grid(part.nplane_local * plane_size(layout));
    fill_random(field_grid, 37U);
    std::vector<Complex> first_g(part.ng_local);
    std::vector<Complex> rerun_g(part.ng_local);
    std::vector<Complex> fresh_g(part.ng_local);

    adm::init_fft_threads(1);
    EXPECT_EQ(fftw_planner_nthreads(), 1);
    Workspace old_work(layout, part);
    forward(cd, part, map, layout, field_grid, first_g, old_work);

    // 重配全局 planner：只对之后创建的 plan 生效。
    adm::init_fft_threads(THREAD_COUNT);
    EXPECT_EQ(fftw_planner_nthreads(), THREAD_COUNT);

    // FFTW 的 work-loop 回调是**进程级全局**状态且没有"恢复默认"的公开 API：本用例装上去之后，
    // 同一进程里后续用例执行多线程 plan 时仍会调到这里。若探针放栈上，测试返回后回调就指向已销毁
    // 的栈帧（悬垂指针），后续用例写探针即栈内存破坏——-O3 下实测会让 CleanupAfterDestroy 抛
    // std::bad_alloc（-O0 侥幸不炸）。故探针取静态生存期，每次进本用例先清零。
    static ThreadLoopProbe probe;
    probe = ThreadLoopProbe{};
    fftw_threads_set_callback(serial_work_loop, &probe);

    forward(cd, part, map, layout, field_grid, rerun_g, old_work);
    EXPECT_EQ(count_bitwise_difference(rerun_g, first_g), 0U)
        << "重配线程数后旧 plan 的结果变了（plan 与地址绑定的契约被破坏）";
    EXPECT_EQ(probe.calls, 0) << "nthreads=1 时建的 plan 不应走多线程 work-loop";

    Workspace fresh_work(layout, part);
    forward(cd, part, map, layout, field_grid, fresh_g, fresh_work);
    EXPECT_GT(probe.calls, 0) << "重配后新建的 plan 没有走多线程 work-loop（配置未生效）";
    EXPECT_GT(probe.max_work_items, 1) << "多线程 work-loop 只分了 1 个 work item（等于串行）";

    double largest = 0.0;
    EXPECT_LE(relative_difference(fresh_g, first_g, largest), GOLDEN_TOL);
    RecordProperty("reconfigured_max_abs_dev", format_double(largest));
    RecordProperty("thread_loop_calls", std::to_string(probe.calls));
    RecordProperty("thread_loop_max_work_items", std::to_string(probe.max_work_items));
}

// T4（入参护栏）：nthreads<1 由 assert 拒绝（单进程 death test；MPI 多进程下 forked
// 子进程不稳定）。
TEST(FftThreadsTest, InvalidNthreadsRejected) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "入参门 death test 只在单进程钉（MPI 多进程下 forked 子进程不稳定）";
    }
    EXPECT_DEATH(adm::init_fft_threads(0), "");
    EXPECT_DEATH(adm::init_fft_threads(-3), "");
}

// T5（生命周期门）：进程 teardown 语义 = 所有 plan 已 destroy_fft_plans 之后才
// cleanup_fft_threads。 本用例只钉"此时 cleanup 不崩、不触发 FFTW 内部状态错乱"；cleanup 之后再
// init 的契约未定义，故意不测。
TEST(FftThreadsTest, CleanupAfterDestroy) {
    const adm::CommunicationDomain cd;
    const Case item{6U, 6U, 4U, 2};
    const Layout layout = make_layout(item);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);

    adm::init_fft_threads(2);
    {
        std::vector<Complex> field_grid(part.nplane_local * plane_size(layout));
        fill_random(field_grid, 41U);
        std::vector<Complex> field_g(part.ng_local);
        Workspace work(layout, part);
        forward(cd, part, map, layout, field_grid, field_g, work);
    } // plans 在此销毁：cleanup 之前必须已无 plan
    adm::cleanup_fft_threads();
    SUCCEED(); // 走到这里即"destroy 后 cleanup"未崩溃
}

// T6（零 churn 门）：冻结 FFT golden 数据逐字节不变（ADR-0061：生成器已隔离，golden 不可再生，
// 本门只保护冻结数据本身，不放宽容差）。
TEST(FftThreadsTest, ExistingGoldenZeroChurn) {
    const std::filesystem::path golden_path =
        std::filesystem::path(ADM_TEST_DATA_DIR) / "fft_kernel";
    ASSERT_TRUE(std::filesystem::is_directory(golden_path)) << golden_path;
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(golden_path)) {
        if (entry.is_regular_file()) {
            files.push_back(entry.path());
        }
    }
    ASSERT_FALSE(files.empty());
    std::sort(files.begin(), files.end());

    std::uint64_t digest = FNV_OFFSET_BASIS;
    for (const std::filesystem::path& path : files) {
        const std::string name = path.filename().string();
        ASSERT_FALSE(name.empty()) << path;
        digest = update_digest(digest, name.begin(), name.end());
        const std::string content = read_whole_file(path);
        ASSERT_FALSE(content.empty()) << "读不到 " << path;
        digest = update_digest(digest, content.begin(), content.end());
    }
    RecordProperty("file_count", std::to_string(files.size()));
    RecordProperty("golden_digest", std::to_string(digest));
    EXPECT_EQ(digest, GOLDEN_DIGEST)
        << "冻结的 tests/data/fft_kernel/* golden 数据被改动（ADR-0061：零 churn）";
}
