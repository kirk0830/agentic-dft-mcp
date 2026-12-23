#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 参考的判据（FFTW vs pocketfft 的舍入，非逐位）。
constexpr double GOLDEN_TOL = 1e-12;
//: 解析参考（单平面波 / 常量场 / delta）与 round-trip 的判据。
constexpr double ANALYTIC_TOL = 1e-12;

// --- 布局：网格维度 + 球内 stick 集合（stick 按全局棒号 ix*ngrid_y+iy 升序） -----------
struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;      // [istick] 球内平面波数（负载均衡输入）
    std::vector<std::int32_t> stick_columns; // [2*istick] = ix, [2*istick+1] = iy
    std::vector<std::vector<std::size_t>> planes; // [istick] 球内 iz（升序；解析用例用）
};

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

std::size_t column_offset(const Layout& layout, std::size_t istick) {
    const auto column_x = static_cast<std::size_t>(layout.stick_columns[istick * 2]);
    const auto column_y = static_cast<std::size_t>(layout.stick_columns[istick * 2 + 1]);
    return column_y * layout.ngrid_x + column_x;
}

// 圆柱形球内集合：|ix-中心| + |iy-中心| <= radius，且该列的全部 iz 都在球内。
// 只用于解析用例（球内集合的形状不重要，重要的是"我挑的那几个 G 一定在球内"）。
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

adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

std::size_t scratch_count(const adm::FftGridRankPartition& part, std::size_t ngrid_z) {
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

// --- T003 映射：本 rank 的球内 G（局部系数序 = g_index_fft 升序，与 Python ig2isz 同序）--
adm::PlanewaveParallelMapping make_mapping(const Layout& layout,
                                           const adm::FftGridRankPartition& part) {
    adm::PlanewaveParallelMapping map;
    if (part.ng_local == 0) {
        return map; // 无本地系数：T003 的空映射（nk == 0），内核接受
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

// 某 Miller 指标在本地系数序里的下标；不在球内则返回 map.ng_per_k[0]（越界哨兵）。
std::size_t miller_position(const adm::PlanewaveParallelMapping& map, std::int32_t miller_x,
                            std::int32_t miller_y, std::int32_t miller_z) {
    if (map.nk == 0) {
        return 0;
    }
    for (std::size_t ig = 0; ig < map.ng_per_k[0]; ++ig) {
        if (map.g_miller_index[ig * 3 + 0] == miller_x &&
            map.g_miller_index[ig * 3 + 1] == miller_y &&
            map.g_miller_index[ig * 3 + 2] == miller_z) {
            return ig;
        }
    }
    return map.ng_per_k[0];
}

// --- 调用方 setup 期一次性装配：工作缓冲 + 转置 scratch + plan 缓存（ADR-0019 的用法示范）--
struct Workspace {
    Workspace(const Layout& layout, const adm::FftGridRankPartition& part)
        : slab_work(part.nplane_local * plane_size(layout)),
          stick_work(part.ns_local * layout.ngrid_z), send_buf(scratch_count(part, layout.ngrid_z)),
          recv_buf(scratch_count(part, layout.ngrid_z)),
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

// 测试侧校验包装（ADR-0079 D3：C++ 校验函数收 caller-owned 工作区）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool kernel_valid(const adm::FftGridRankPartition& part, const adm::PlanewaveParallelMapping& map,
                  std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_kernel_valid(part, map, ngrid_x, ngrid_y, ngrid_z, ns_counted);
}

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

// 相对判据：max|差| / max(1, max|期望|)；largest 回传绝对最大差（写进断言消息，不粉饰）。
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

// 确定性的伪随机（测试只需可复现，不要求统计性质）。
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

// --- 对 Python 参考的基准数据（golden） ----------------------------------------------
struct GoldenRank {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::vector<Complex> slab_in;
    std::vector<Complex> g_out;
    std::vector<Complex> g_in;
    std::vector<Complex> slab_out;
    std::vector<std::int32_t> g_index_fft;
    std::vector<std::int32_t> g_index_grid;
    std::vector<std::int32_t> g_index_glb;
    std::vector<std::int32_t> g_miller_index;
};

struct Golden {
    std::string reference; // "mpi"（wave-2/22 并行参考）或 "serial"（串行 numpy，单轴用例）
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::vector<std::size_t> stick_len;
    std::vector<std::int32_t> stick_columns;
    std::vector<std::int32_t> owner;
    std::vector<std::size_t> nplane;
    std::vector<GoldenRank> ranks;
};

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
    auto read_int = [&read_token]() { return static_cast<std::int32_t>(std::stol(read_token())); };
    auto read_complex = [&read_token](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = std::strtod(read_token().c_str(), nullptr);
            const double imaginary = std::strtod(read_token().c_str(), nullptr);
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    auto read_int_list = [&read_int](std::size_t count) {
        std::vector<std::int32_t> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_int();
        }
        return values;
    };
    GoldenRank* current = nullptr;
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case") {
                read_token();
            } else if (key == "reference") {
                golden.reference = read_token();
            } else if (key == "ngrid") {
                golden.ngrid_x = read_size();
                golden.ngrid_y = read_size();
                golden.ngrid_z = read_size();
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "ns_total") {
                golden.ns_total = read_size();
            } else if (key == "stick_len") {
                for (std::size_t index = 0; index < golden.ns_total; ++index) {
                    golden.stick_len.push_back(read_size());
                }
            } else if (key == "stick_columns") {
                golden.stick_columns = read_int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = read_int_list(golden.ns_total);
            } else if (key == "nplane") {
                for (std::size_t index = 0; index < golden.nrank; ++index) {
                    golden.nplane.push_back(read_size());
                }
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "npt_loc" || key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = read_size();
                if (key == "npt_loc") {
                    current->npt_loc = count;
                } else {
                    current->ng = count;
                }
            } else if (key == "slab_in" || key == "g_out" || key == "g_in" || key == "slab_out") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = read_size();
                std::vector<Complex> values = read_complex(count);
                if (key == "slab_in") {
                    current->slab_in = std::move(values);
                } else if (key == "g_out") {
                    current->g_out = std::move(values);
                } else if (key == "g_in") {
                    current->g_in = std::move(values);
                } else {
                    current->slab_out = std::move(values);
                }
            } else if (key == "g_index_fft" || key == "g_index_grid" || key == "g_index_glb" ||
                       key == "g_miller_index") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = read_size();
                std::vector<std::int32_t> values = read_int_list(count);
                if (key == "g_index_fft") {
                    current->g_index_fft = std::move(values);
                } else if (key == "g_index_grid") {
                    current->g_index_grid = std::move(values);
                } else if (key == "g_index_glb") {
                    current->g_index_glb = std::move(values);
                } else {
                    current->g_miller_index = std::move(values);
                }
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.nrank > 0 && golden.ranks.size() == golden.nrank;
}

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/fft_kernel/" + name + "_p" + std::to_string(nrank) +
           ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

Layout layout_of(const Golden& golden) {
    Layout layout;
    layout.ngrid_x = golden.ngrid_x;
    layout.ngrid_y = golden.ngrid_y;
    layout.ngrid_z = golden.ngrid_z;
    layout.stick_len = golden.stick_len;
    layout.stick_columns = golden.stick_columns;
    return layout;
}

// 用基准里的 T003 索引表装配映射（局部系数序即 Python 的 ig2isz 序）。
adm::PlanewaveParallelMapping mapping_of(const GoldenRank& rank) {
    adm::PlanewaveParallelMapping map;
    if (rank.ng == 0) {
        return map;
    }
    map.nk = 1;
    map.ngmax = rank.ng;
    map.ng_per_k.assign(1, rank.ng);
    map.g_index_fft = rank.g_index_fft;
    map.g_index_grid = rank.g_index_grid;
    map.g_index_glb = rank.g_index_glb;
    map.g_miller_index = rank.g_miller_index;
    return map;
}

// --- 硬门 1：C++ 3-pass FFT == Python 参考（并行 wave-2/22 或串行 numpy 单轴） -------
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));
    ASSERT_FALSE(golden.reference.empty()) << "基准文件缺少 reference 标记";

    const Layout layout = layout_of(golden);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    // 同一划分：C++ 的贪心均衡与 Python 参考逐项一致。
    ASSERT_EQ(part.stick_owner, golden.owner) << name << " 划分与 Python 参考不一致";
    ASSERT_EQ(part.nplane_per_rank, golden.nplane) << name << " z-slab 切段与 Python 参考不一致";

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    ASSERT_EQ(expected.slab_in.size(), part.nplane_local * plane_size(layout));
    ASSERT_EQ(expected.slab_out.size(), part.nplane_local * plane_size(layout));
    ASSERT_EQ(expected.g_out.size(), part.ng_local);
    ASSERT_EQ(expected.g_in.size(), part.ng_local);
    ASSERT_EQ(expected.g_index_fft.size(), part.ng_local);

    const adm::PlanewaveParallelMapping map = mapping_of(expected);
    ASSERT_TRUE(adm::is_mapping_valid(map));
    ASSERT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    Workspace work(layout, part);
    adm::Buffer<Complex> grid_buf(expected.slab_in.size());
    adm::Buffer<Complex> g_buf(part.ng_local);

    // 正向：slab → G（含 /npt 归一化）。
    std::copy(expected.slab_in.begin(), expected.slab_in.end(), grid_buf.data());
    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_buf.data(), g_buf.size()), work);
    double forward_largest = 0.0;
    const double forward_difference = relative_difference(
        std::span<const Complex>(g_buf.data(), g_buf.size()),
        std::span<const Complex>(expected.g_out.data(), expected.g_out.size()), forward_largest);
    EXPECT_LE(forward_difference, GOLDEN_TOL)
        << name << "（参考：" << golden.reference << "，P=" << cd.size() << "）正向最大绝对差 "
        << forward_largest << "，相对 " << forward_difference;

    // 逆向：G → slab（三次 FFTW_BACKWARD，不再乘 npt）。
    std::copy(expected.g_in.begin(), expected.g_in.end(), g_buf.data());
    inverse(cd, part, map, layout, std::span<const Complex>(g_buf.data(), g_buf.size()),
            std::span<Complex>(grid_buf.data(), grid_buf.size()), work);
    double backward_largest = 0.0;
    const double backward_difference = relative_difference(
        std::span<const Complex>(grid_buf.data(), grid_buf.size()),
        std::span<const Complex>(expected.slab_out.data(), expected.slab_out.size()),
        backward_largest);
    EXPECT_LE(backward_difference, GOLDEN_TOL)
        << name << "（参考：" << golden.reference << "，P=" << cd.size() << "）逆向最大绝对差 "
        << backward_largest << "，相对 " << backward_difference;
}

TEST(FftKernelTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"grid4x3x5", "zero_stick", "si_tiny", "axis_x", "axis_y", "axis_z"}) {
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue; // 该 case 没有这个 rank 数的基准（不是每个 case 都生成了全部 rank 数）
        }
        check_golden_case(name, cd);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// 退化守护：零棒 rank 必须进集合操作（否则死锁），且其输出合法为空。
TEST(FftKernelTest, ZeroStickRankStaysInCollective) {
    const adm::CommunicationDomain cd;
    if (cd.size() <= 2) {
        GTEST_SKIP() << "至少 3 个 rank 才可能有人一根球内棒都分不到（当前 " << cd.size() << "）";
    }
    Layout layout = make_cylinder_layout(3, 3, 4, 0);
    layout.stick_columns = {0, 2, 1, 1}; // 两根球内棒（按全局棒号升序：2 < 4）
    layout.stick_len = {2, 3};
    layout.planes = {{1, 3}, {0, 1, 3}};
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_LT(part.ns_total, part.nrank) << "本用例要求棒数少于 rank 数";

    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ASSERT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    Workspace work(layout, part);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    adm::Buffer<Complex> grid_buf(npt_loc);
    adm::Buffer<Complex> g_buf(part.ng_local);

    fill_random(std::span<Complex>(grid_buf.data(), grid_buf.size()), 101);
    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_buf.data(), g_buf.size()), work); // 能返回即证明没死锁
    fill_random(std::span<Complex>(g_buf.data(), g_buf.size()), 211);
    inverse(cd, part, map, layout, std::span<const Complex>(g_buf.data(), g_buf.size()),
            std::span<Complex>(grid_buf.data(), grid_buf.size()), work);

    // 第二次正向必须**所有 rank 一起进**（零棒 rank 也是集合成员）——这正是本用例的主旨，
    // 故这里的调用点不允许按 ns_local 分支，比较与断言才按分支做。
    adm::Buffer<Complex> g_back(part.ng_local);
    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_back.data(), g_back.size()), work);

    if (part.ns_local == 0) {
        EXPECT_EQ(part.ng_local, 0U) << "零棒 rank 不应有本地系数";
        EXPECT_EQ(map.nk, 0U) << "零棒 rank 用 T003 空映射";
        EXPECT_EQ(g_back.size(), 0U) << "零棒 rank 无系数可回读";
        // 零棒 rank 上唯一还动的是平面内 (x,y) 变换（本 rank 自己的 z 层）——必须仍是有限值。
        for (std::size_t index = 0; index < grid_buf.size(); ++index) {
            EXPECT_TRUE(std::isfinite(grid_buf.data()[index].real()));
            EXPECT_TRUE(std::isfinite(grid_buf.data()[index].imag()));
        }
    } else {
        // 有棒的 rank：G→slab→G 在球内闭合（球外是基组约定丢掉的）。
        double largest = 0.0;
        const double difference =
            relative_difference(std::span<const Complex>(g_back.data(), g_back.size()),
                                std::span<const Complex>(g_buf.data(), g_buf.size()), largest);
        EXPECT_LE(difference, ANALYTIC_TOL)
            << "G→slab→G round-trip 相对差 " << difference << "（绝对 " << largest << "）";
    }
}

// --- 硬门 2：解析参考（不依赖 Python，直接钉住归一化与索引序） -----------------------
// 正向：场 = e^{+2πi(gx·ix/nx + gy·iy/ny + gz·iz/nz)} → 球内系数在 G=g 处为 1、其余为 0。
// 这一条同时钉住 /npt 归一化、三个轴的 stride/batch 与 slab 的 x 最快索引序。
TEST(FftKernelTest, ForwardSinglePlaneWavePicksOneCoefficient) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(6, 5, 4, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ASSERT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));

    const std::size_t npt_plane = plane_size(layout);
    const auto miller_x = static_cast<std::int32_t>(layout.ngrid_x / 2 + 1);
    const auto miller_y = static_cast<std::int32_t>(layout.ngrid_y / 2);
    const auto miller_z = static_cast<std::int32_t>(layout.ngrid_z / 2);
    const std::size_t target = miller_position(map, miller_x, miller_y, miller_z);
    // 该 G 全局存在（在球内），但只属于唯一的 stick owner；其他 rank 的正向结果必须全 0。
    const bool holds_target = map.nk == 1 && target < map.ng_per_k[0];

    Workspace work(layout, part);
    adm::Buffer<Complex> grid_buf(part.nplane_local * npt_plane);
    adm::Buffer<Complex> g_buf(part.ng_local);

    constexpr double TWO_PI = 6.283185307179586476925286766559;
    for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
        const std::size_t grid_z = part.plane_start[part.irank] + iplane;
        for (std::size_t column_y = 0; column_y < layout.ngrid_y; ++column_y) {
            for (std::size_t column_x = 0; column_x < layout.ngrid_x; ++column_x) {
                const double phase =
                    TWO_PI * (static_cast<double>(miller_x) * static_cast<double>(column_x) /
                                  static_cast<double>(layout.ngrid_x) +
                              static_cast<double>(miller_y) * static_cast<double>(column_y) /
                                  static_cast<double>(layout.ngrid_y) +
                              static_cast<double>(miller_z) * static_cast<double>(grid_z) /
                                  static_cast<double>(layout.ngrid_z));
                const std::size_t position =
                    iplane * npt_plane + column_y * layout.ngrid_x + column_x;
                grid_buf.data()[position] = Complex(std::cos(phase), std::sin(phase));
            }
        }
    }

    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_buf.data(), g_buf.size()), work);

    // 该 G 只属于唯一的 stick owner：owner 上该系数为 1，其余 rank 的（自己那几条棒的）系数必须全
    // 0。 所有 rank 都必须进上面的集合调用，故此处不按 nk 分支提前返回。
    const std::size_t local_count = map.ng_per_k.empty() ? 0 : map.ng_per_k[0];
    for (std::size_t ig = 0; ig < local_count; ++ig) {
        const Complex expect = (ig == target) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
        EXPECT_LE(std::abs(g_buf.data()[ig] - expect), ANALYTIC_TOL)
            << "ig=" << ig << " 实测 " << g_buf.data()[ig] << " 期望 " << expect
            << "（holds_target=" << holds_target << "）";
    }
}

// 逆向：只在 G=g 放一个系数 → 全场恰为 e^{+2πi g·r}（无任何额外缩放 = 不乘 npt）。
TEST(FftKernelTest, InverseSingleCoefficientGivesPlaneWave) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(6, 5, 4, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ASSERT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    const std::size_t npt_plane = plane_size(layout);
    Workspace work(layout, part);
    adm::Buffer<Complex> grid_buf(part.nplane_local * npt_plane);
    adm::Buffer<Complex> g_buf(part.ng_local);

    const auto miller_x = static_cast<std::int32_t>(layout.ngrid_x / 2);
    const auto miller_y = static_cast<std::int32_t>(layout.ngrid_y / 2 + 1);
    const auto miller_z = static_cast<std::int32_t>(layout.ngrid_z / 2 + 1);
    const std::size_t target = miller_position(map, miller_x, miller_y, miller_z);

    const std::size_t local_count = map.ng_per_k.empty() ? 0 : map.ng_per_k[0];
    std::fill_n(g_buf.data(), g_buf.size(), Complex(0.0, 0.0));
    if (target < local_count) {
        g_buf.data()[target] = Complex(1.0, 0.0);
    }
    inverse(cd, part, map, layout, std::span<const Complex>(g_buf.data(), g_buf.size()),
            std::span<Complex>(grid_buf.data(), grid_buf.size()), work);

    // 全局只有一个非零系数（其余 rank 传全 0），球外恒 0 ⇒ 每个 rank 的 slab 都恰是这一个模式：
    // 这正需要转置的集合语义成立（系数所属 rank 的棒要送达所有 rank 的 z 层），故判据对所有
    // rank 都是“整场等于 e^{2πi g·r}”，不做任何按 rank 的分支。
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    for (std::size_t iplane = 0; iplane < part.nplane_local; ++iplane) {
        const std::size_t grid_z = part.plane_start[part.irank] + iplane;
        for (std::size_t column_y = 0; column_y < layout.ngrid_y; ++column_y) {
            for (std::size_t column_x = 0; column_x < layout.ngrid_x; ++column_x) {
                const std::size_t position =
                    iplane * npt_plane + column_y * layout.ngrid_x + column_x;
                const double phase =
                    TWO_PI * (static_cast<double>(miller_x) * static_cast<double>(column_x) /
                                  static_cast<double>(layout.ngrid_x) +
                              static_cast<double>(miller_y) * static_cast<double>(column_y) /
                                  static_cast<double>(layout.ngrid_y) +
                              static_cast<double>(miller_z) * static_cast<double>(grid_z) /
                                  static_cast<double>(layout.ngrid_z));
                const Complex expect(std::cos(phase), std::sin(phase));
                EXPECT_LE(std::abs(grid_buf.data()[position] - expect), ANALYTIC_TOL)
                    << "position=" << position << " 实测 " << grid_buf.data()[position] << " 期望 "
                    << expect;
            }
        }
    }
}

// 归一化契约：常量场 1 → 只有 G=0 为 1（正向除以 npt）；G=0 处系数 1 → 全场为 1（逆向不乘 npt）。
TEST(FftKernelTest, NormalizationMatchesContract) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(4, 3, 5, 3); // 半径 3 ⇒ 球内含 (0,0) 棒（G=0）
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ASSERT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);
    adm::Buffer<Complex> grid_buf(npt_loc);
    adm::Buffer<Complex> g_buf(part.ng_local);

    const std::size_t local_count = map.ng_per_k.empty() ? 0 : map.ng_per_k[0];
    const std::size_t zero_position = miller_position(map, 0, 0, 0);
    const bool holds_zero = zero_position < local_count;

    // 常量场 1 只有 G=0 一个非零系数 ⇒ 每个 rank 的本地系数要么全 0、要么在 G=0 处为 1。
    // 该判据对“不持有中心棒的 rank”同样成立（正 0），故不必跳过——集合调用必须所有 rank 都进。
    std::fill_n(grid_buf.data(), grid_buf.size(), Complex(1.0, 0.0));
    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_buf.data(), g_buf.size()), work);
    for (std::size_t ig = 0; ig < local_count; ++ig) {
        const Complex expect = (ig == zero_position) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
        EXPECT_LE(std::abs(g_buf.data()[ig] - expect), ANALYTIC_TOL)
            << "ig=" << ig << "（常量场，holds_zero=" << holds_zero << "）实测 "
            << g_buf.data()[ig];
    }

    // 只在 G=0 放一个系数（其他 rank 传全 0）⇒ npt·ifftn 全场为 1：每个 rank 的所有格点都判。
    std::fill_n(g_buf.data(), g_buf.size(), Complex(0.0, 0.0));
    if (holds_zero) {
        g_buf.data()[zero_position] = Complex(1.0, 0.0);
    }
    inverse(cd, part, map, layout, std::span<const Complex>(g_buf.data(), g_buf.size()),
            std::span<Complex>(grid_buf.data(), grid_buf.size()), work);
    for (std::size_t index = 0; index < grid_buf.size(); ++index) {
        EXPECT_LE(std::abs(grid_buf.data()[index] - Complex(1.0, 0.0)), ANALYTIC_TOL)
            << "index=" << index << "（G=0 单一系数）实测 " << grid_buf.data()[index];
    }
}

// --- 硬门 3：round-trip（G 空间闭合；slab→G→slab 在球内支撑下闭合） ------------------
TEST(FftKernelTest, RoundTripClosesInGSpace) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(5, 4, 6, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ASSERT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);
    adm::Buffer<Complex> grid_buf(npt_loc);
    adm::Buffer<Complex> g_buf(part.ng_local);
    adm::Buffer<Complex> g_back(part.ng_local);

    fill_random(std::span<Complex>(g_buf.data(), g_buf.size()), 17);
    inverse(cd, part, map, layout, std::span<const Complex>(g_buf.data(), g_buf.size()),
            std::span<Complex>(grid_buf.data(), grid_buf.size()), work);
    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_back.data(), g_back.size()), work);
    double largest = 0.0;
    const double difference =
        relative_difference(std::span<const Complex>(g_back.data(), g_back.size()),
                            std::span<const Complex>(g_buf.data(), g_buf.size()), largest);
    EXPECT_LE(difference, ANALYTIC_TOL)
        << "G→slab→G 相对差 " << difference << "（绝对 " << largest << "）";

    // slab→G→slab：起点取球内数据生成的场（球带限），round-trip 才闭合。
    adm::Buffer<Complex> grid_back(npt_loc);
    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_buf.data(), g_buf.size()), work);
    inverse(cd, part, map, layout, std::span<const Complex>(g_buf.data(), g_buf.size()),
            std::span<Complex>(grid_back.data(), grid_back.size()), work);
    double slab_largest = 0.0;
    const double slab_difference = relative_difference(
        std::span<const Complex>(grid_back.data(), grid_back.size()),
        std::span<const Complex>(grid_buf.data(), grid_buf.size()), slab_largest);
    EXPECT_LE(slab_difference, ANALYTIC_TOL)
        << "slab→G→slab（带限场）相对差 " << slab_difference << "（绝对 " << slab_largest << "）";
}

// --- 硬门 4：plan/scratch 跨调用复用（ADR-0019：热路径零每次 plan 创建/大数组分配） ----
TEST(FftKernelTest, PlansAndScratchAreReusedAcrossCalls) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(5, 4, 6, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);

    // plan 槽位在建宏之后全部非空（除零棒 rank 的 z 方向），且地址在多次调用后不变。
    std::vector<fftw_plan> plans_before(adm::FFT_PLAN_COUNT);
    std::copy(work.plans.data(), work.plans.data() + adm::FFT_PLAN_COUNT, plans_before.begin());
    const Complex* slab_address = work.slab_work.data();
    const Complex* stick_address = work.stick_work.data();
    EXPECT_EQ(plans_before[0] != nullptr, true);
    EXPECT_EQ(plans_before[1] != nullptr, part.ns_local > 0);
    EXPECT_EQ(plans_before[2] != nullptr, true);
    EXPECT_EQ(plans_before[3] != nullptr, part.ns_local > 0);

    adm::Buffer<Complex> grid_buf(npt_loc);
    adm::Buffer<Complex> g_buf(part.ng_local);
    adm::Buffer<Complex> g_first(part.ng_local);
    adm::Buffer<Complex> g_repeat(part.ng_local);
    fill_random(std::span<Complex>(grid_buf.data(), grid_buf.size()), 31);

    forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
            std::span<Complex>(g_first.data(), g_first.size()), work);
    for (int repeat = 0; repeat < 3; ++repeat) {
        forward(cd, part, map, layout, std::span<const Complex>(grid_buf.data(), grid_buf.size()),
                std::span<Complex>(g_repeat.data(), g_repeat.size()), work);
        for (std::size_t ig = 0; ig < part.ng_local; ++ig) {
            // 用 EXPECT 而非 ASSERT：集合调用之间的提前返回会让其他 rank 卡在 alltoallv。
            EXPECT_EQ(g_repeat.data()[ig], g_first.data()[ig])
                << "重复调用必须逐位相同（plan/scratch 复用不得改变结果）ig=" << ig;
        }
    }

    // 句柄与工作缓冲地址都没变 ⇒ 热路径没有重建 plan、没有重新分配大数组。
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        EXPECT_EQ(work.plans.data()[slot], plans_before[slot]) << "slot=" << slot;
    }
    EXPECT_EQ(work.slab_work.data(), slab_address);
    EXPECT_EQ(work.stick_work.data(), stick_address);

    // 显式释放后槽位归空；重建不泄漏（重复 make_fft_plans 会先释放旧 plan）。
    adm::destroy_fft_plans(work.plans);
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        EXPECT_EQ(work.plans.data()[slot], nullptr) << "slot=" << slot;
    }
    adm::make_fft_plans(layout.ngrid_x, layout.ngrid_y, layout.ngrid_z, part.nplane_local,
                        part.ns_local, work.slab_work, work.stick_work, work.plans);
    EXPECT_NE(work.plans.data()[0], nullptr);
}

// --- 契约校验：单带单 k、nz ≥ rank 数、空映射只出现在无本地系数的 rank ----------------
TEST(FftKernelTest, ValidatesKernelLayout) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(4, 3, 5, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);

    EXPECT_TRUE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    // nk > 1：本卡单带单 k（批量 k 归后续卡）。
    if (part.ng_local > 0) {
        adm::PlanewaveParallelMapping multi_k = map;
        multi_k.nk = 2;
        multi_k.ngmax = part.ng_local;
        multi_k.ng_per_k.assign(2, 0);
        multi_k.g_miller_index.assign(part.ng_local * 2 * 3, 0);
        multi_k.g_index_glb.assign(part.ng_local * 2, 0);
        multi_k.g_index_fft.assign(part.ng_local * 2, 0);
        multi_k.g_index_grid.assign(part.ng_local * 2, 0);
        EXPECT_TRUE(adm::is_mapping_valid(multi_k));
        EXPECT_FALSE(kernel_valid(part, multi_k, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z));
    }
    // 每 rank 至少一个 z 平面：nz < rank 数必须被拒（同 Python 参考的前置条件）。
    if (cd.size() > 3) {
        EXPECT_FALSE(kernel_valid(part, map, layout.ngrid_x, layout.ngrid_y, 3));
    }
    // 零网格维度。
    EXPECT_FALSE(kernel_valid(part, map, 0, layout.ngrid_y, layout.ngrid_z));
    // 有本地系数却给了空映射。
    if (part.ng_local > 0) {
        EXPECT_FALSE(kernel_valid(part, adm::PlanewaveParallelMapping{}, layout.ngrid_x,
                                  layout.ngrid_y, layout.ngrid_z));
    }
}

} // namespace
