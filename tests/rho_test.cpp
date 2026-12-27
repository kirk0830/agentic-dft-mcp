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
#include "adm/scf/rho.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python calc_rho_from_wfc 参考的判据（FFTW vs pocketfft 的舍入，非逐位）。
constexpr double GOLDEN_TOL = 1e-12;
//: 解析参考（单平面波 |ψ|²=1/volume）与归一化的判据。
constexpr double ANALYTIC_TOL = 1e-12;

// --- 布局：网格维度 + 球内 stick 集合（stick 按全局棒号 ix*ngrid_y+iy 升序） -----------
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

adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

std::size_t scratch_count(const adm::FftGridRankPartition& part, std::size_t ngrid_z) {
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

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

bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

void call_rho(const adm::CommunicationDomain& cd, const adm::FftGridRankPartition& part,
              const adm::PlanewaveParallelMapping& map, const Layout& layout,
              std::span<const Complex> wfc, std::span<const double> occ, double volume,
              std::span<double> rho, Workspace& work) {
    adm::calc_rho_from_wfc(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                           layout.stick_columns, wfc, occ, volume, rho, work.slab_work,
                           work.stick_work, work.send_buf, work.recv_buf, work.plans,
                           work.validate_taken, work.validate_locals, work.validate_counts);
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

// --- 对 Python 参考的基准数据（golden，tools/gen_rho_golden.py 生成）-----------------
struct GoldenRank {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::vector<std::int32_t> g_index_fft;
    std::vector<Complex> wfc;
    std::vector<double> rho;
};

struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::size_t nband = 0;
    double volume = 0.0;
    std::vector<double> occupation;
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
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_complex = [&read_double](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = read_double();
            const double imaginary = read_double();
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
    auto read_size_list = [&read_size](std::size_t count) {
        std::vector<std::size_t> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_size();
        }
        return values;
    };
    auto read_double_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
        }
        return values;
    };
    GoldenRank* current = nullptr;
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case" || key == "reference") {
                read_token();
            } else if (key == "ngrid") {
                golden.ngrid_x = read_size();
                golden.ngrid_y = read_size();
                golden.ngrid_z = read_size();
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "ns_total") {
                golden.ns_total = read_size();
            } else if (key == "nband") {
                golden.nband = read_size();
            } else if (key == "volume") {
                golden.volume = read_double();
            } else if (key == "occupation") {
                golden.occupation = read_double_list(golden.nband);
            } else if (key == "stick_len") {
                golden.stick_len = read_size_list(golden.ns_total);
            } else if (key == "stick_columns") {
                golden.stick_columns = read_int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = read_int_list(golden.ns_total);
            } else if (key == "nplane") {
                golden.nplane = read_size_list(golden.nrank);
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
            } else if (key == "g_index_fft") {
                if (current == nullptr) {
                    return false;
                }
                current->g_index_fft = read_int_list(read_size());
            } else if (key == "wfc") {
                if (current == nullptr) {
                    return false;
                }
                current->wfc = read_complex(read_size());
            } else if (key == "rho") {
                if (current == nullptr) {
                    return false;
                }
                current->rho = read_double_list(read_size());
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
    return std::string(ADM_TEST_DATA_DIR) + "/rho/" + name + "_p" + std::to_string(nrank) + ".txt";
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

adm::PlanewaveParallelMapping
mapping_of(const GoldenRank& rank, const adm::FftGridRankPartition& part, const Layout& layout) {
    adm::PlanewaveParallelMapping map;
    if (rank.ng == 0) {
        return map; // 零棒 rank：T003 空映射（nk == 0）
    }
    map.nk = 1;
    map.ngmax = rank.ng;
    map.ng_per_k.assign(1, rank.ng);
    map.g_index_fft = rank.g_index_fft;
    map.g_index_glb.assign(rank.ng, 0);
    map.g_miller_index.assign(rank.ng * 3, 0);
    // g_index_grid 从 g_index_fft + 棒归属重建（转置层的布局校验要用；rho 算法本身只读
    // g_index_fft）。
    const std::size_t npt_plane = plane_size(layout);
    std::vector<std::size_t> locals;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] == static_cast<std::int32_t>(part.irank)) {
            locals.push_back(istick);
        }
    }
    map.g_index_grid.assign(rank.ng, 0);
    for (std::size_t ig = 0; ig < rank.ng; ++ig) {
        const auto fft_index = static_cast<std::size_t>(rank.g_index_fft[ig]);
        const std::size_t local_row = fft_index / layout.ngrid_z;
        const std::size_t iplane = fft_index % layout.ngrid_z;
        map.g_index_grid[ig] = static_cast<std::int32_t>(column_offset(layout, locals[local_row]) +
                                                         iplane * npt_plane);
    }
    return map;
}

// --- 硬门 1：C++ calc_rho_from_wfc == Python calc_rho_from_wfc（serial_rho golden） -----
void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    const std::string path = golden_path(name, cd.size());
    ASSERT_TRUE(load_golden(path, golden)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const Layout layout = layout_of(golden);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_EQ(part.stick_owner, golden.owner) << name << " 划分与 Python 参考不一致";
    ASSERT_EQ(part.nplane_per_rank, golden.nplane) << name << " z-slab 切段与 Python 参考不一致";

    const GoldenRank& expected = golden.ranks[static_cast<std::size_t>(cd.rank())];
    ASSERT_EQ(expected.npt_loc, part.nplane_local * plane_size(layout));
    ASSERT_EQ(expected.ng, part.ng_local);
    ASSERT_EQ(expected.wfc.size(), golden.nband * part.ng_local);
    ASSERT_EQ(expected.rho.size(), expected.npt_loc);

    const adm::PlanewaveParallelMapping map = mapping_of(expected, part, layout);
    Workspace work(layout, part);
    adm::Buffer<Complex> wfc_buf(expected.wfc.size());
    adm::Buffer<double> rho_buf(expected.npt_loc);
    std::copy(expected.wfc.begin(), expected.wfc.end(), wfc_buf.data());

    call_rho(cd, part, map, layout, std::span<const Complex>(wfc_buf.data(), wfc_buf.size()),
             std::span<const double>(golden.occupation.data(), golden.occupation.size()),
             golden.volume, std::span<double>(rho_buf.data(), rho_buf.size()), work);

    double largest = 0.0;
    const double difference = relative_difference(
        std::span<const double>(rho_buf.data(), rho_buf.size()),
        std::span<const double>(expected.rho.data(), expected.rho.size()), largest);
    EXPECT_LE(difference, GOLDEN_TOL) << name << "（P=" << cd.size() << "，nband=" << golden.nband
                                      << "）rho 最大绝对差 " << largest << "，相对 " << difference;

    // 非负：密度由 |ψ|² 加权和组成，物理上恒 ≥ 0。
    for (std::size_t index = 0; index < rho_buf.size(); ++index) {
        EXPECT_GE(rho_buf.data()[index], 0.0) << "index=" << index;
    }
}

TEST(RhoTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"grid4x3x5", "zero_stick", "si_tiny"}) {
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue;
        }
        check_golden_case(name, cd);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 2：归一化 Σ_r ρ·dV == Σ_i f_i（跨 rank 求和；dV = volume/npt）----------------
TEST(RhoTest, NormalizationSumRhoEqualsSumOccupation) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(5, 4, 6, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::size_t npt = layout.ngrid_x * layout.ngrid_y * layout.ngrid_z;
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const double volume = 33.0;
    const std::vector<double> occ{1.7, 0.9};
    Workspace work(layout, part);
    adm::Buffer<Complex> wfc_buf(occ.size() * map.ngmax);
    adm::Buffer<double> rho_buf(npt_loc);
    fill_random(std::span<Complex>(wfc_buf.data(), wfc_buf.size()), 53);

    // 逐带把系数归一到 Σ_G|c_G|²=1（Parseval：∫|ψ|²dr=Σ_G|c_G|²），故 ∫ρ dr = Σ_i occ_i。
    // 全局和需跨 rank allreduce（各 rank 只持有本地那几条棒上的系数）。
    std::vector<double> local_sum(occ.size(), 0.0);
    for (std::size_t ib = 0; ib < occ.size(); ++ib) {
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            local_sum[ib] += std::norm(wfc_buf.data()[ib * map.ngmax + ig]);
        }
    }
    std::vector<double> global_sum(occ.size(), 0.0);
    adm::allreduce(cd, local_sum.data(), global_sum.data(), occ.size());
    for (std::size_t ib = 0; ib < occ.size(); ++ib) {
        const double scale = 1.0 / std::sqrt(global_sum[ib]);
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            wfc_buf.data()[ib * map.ngmax + ig] *= scale;
        }
    }

    call_rho(cd, part, map, layout, std::span<const Complex>(wfc_buf.data(), wfc_buf.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(rho_buf.data(), rho_buf.size()), work);

    double local = 0.0;
    for (std::size_t index = 0; index < rho_buf.size(); ++index) {
        local += rho_buf.data()[index];
    }
    const double point_volume = volume / static_cast<double>(npt);
    double total = 0.0;
    adm::allreduce(cd, &local, &total, 1);
    const double integrated = total * point_volume;
    const double sum_occ = 1.7 + 0.9;
    EXPECT_LE(std::abs(integrated - sum_occ), ANALYTIC_TOL)
        << "Σρ·dV = " << integrated << "，Σf = " << sum_occ << "（P=" << cd.size() << "）";
}

// --- 硬门 3：解析单平面波 |ψ|² = 1/volume（钉住 ψ 的 √volume 因子与常数幅度）----------
TEST(RhoTest, SinglePlaneWaveGivesConstantDensity) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(6, 5, 4, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const double volume = 8.0;
    const std::vector<double> occ{1.0};
    const auto miller_x = static_cast<std::int32_t>(layout.ngrid_x / 2 + 1);
    const auto miller_y = static_cast<std::int32_t>(layout.ngrid_y / 2);
    const auto miller_z = static_cast<std::int32_t>(layout.ngrid_z / 2);
    const std::size_t target = miller_position(map, miller_x, miller_y, miller_z);
    const std::size_t local_count = map.ng_per_k.empty() ? 0 : map.ng_per_k[0];

    Workspace work(layout, part);
    adm::Buffer<Complex> wfc_buf(map.ngmax);
    adm::Buffer<double> rho_buf(npt_loc);
    std::fill_n(wfc_buf.data(), wfc_buf.size(), Complex(0.0, 0.0));
    if (target < local_count) {
        wfc_buf.data()[target] = Complex(1.0, 0.0); // 只在一个 G 放单位系数
    }

    call_rho(cd, part, map, layout, std::span<const Complex>(wfc_buf.data(), wfc_buf.size()),
             std::span<const double>(occ.data(), occ.size()), volume,
             std::span<double>(rho_buf.data(), rho_buf.size()), work);

    // 全场恰是单个平面波 e^{2πi g·r}（幅度 1）⇒ ρ = occ·|e|^{2}/volume = 1/volume 常数。
    const double expect = 1.0 / volume;
    for (std::size_t index = 0; index < rho_buf.size(); ++index) {
        EXPECT_LE(std::abs(rho_buf.data()[index] - expect), ANALYTIC_TOL)
            << "index=" << index << " 实测 " << rho_buf.data()[index] << " 期望 " << expect;
    }
}

// --- 硬门 4：占据 0 的带不贡献（同 wfc 下 2 带 occ=(f,0) == 1 带 occ=(f)）-------------
TEST(RhoTest, ZeroOccupationBandContributesNothing) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(5, 4, 6, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    const double volume = 20.0;
    Workspace work(layout, part);

    adm::Buffer<Complex> wfc_two(2 * map.ngmax);
    fill_random(std::span<Complex>(wfc_two.data(), wfc_two.size()), 71);
    const std::vector<double> occ_two{1.4, 0.0};
    adm::Buffer<double> rho_two(npt_loc);
    call_rho(cd, part, map, layout, std::span<const Complex>(wfc_two.data(), wfc_two.size()),
             std::span<const double>(occ_two.data(), occ_two.size()), volume,
             std::span<double>(rho_two.data(), rho_two.size()), work);

    // 单带：只取第 0 带系数，occ = 1.4。
    adm::Buffer<Complex> wfc_one(map.ngmax);
    std::copy_n(wfc_two.data(), map.ngmax, wfc_one.data());
    const std::vector<double> occ_one{1.4};
    adm::Buffer<double> rho_one(npt_loc);
    call_rho(cd, part, map, layout, std::span<const Complex>(wfc_one.data(), wfc_one.size()),
             std::span<const double>(occ_one.data(), occ_one.size()), volume,
             std::span<double>(rho_one.data(), rho_one.size()), work);

    double largest = 0.0;
    const double difference =
        relative_difference(std::span<const double>(rho_two.data(), rho_two.size()),
                            std::span<const double>(rho_one.data(), rho_one.size()), largest);
    EXPECT_LE(difference, ANALYTIC_TOL)
        << "占据 0 的带不应贡献，相对差 " << difference << "（绝对 " << largest << "）";
}

// --- 硬门 5：空占据集（nb=0）→ ρ 恒 0，且各 rank 一致地不进任何集合操作 ---------------
TEST(RhoTest, EmptyBandSetGivesZeroDensity) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(4, 3, 5, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);
    adm::Buffer<double> rho_buf(npt_loc);
    std::fill_n(rho_buf.data(), rho_buf.size(), 123.0); // 预填非零，验证被清零

    call_rho(cd, part, map, layout, std::span<const Complex>{}, std::span<const double>{}, 10.0,
             std::span<double>(rho_buf.data(), rho_buf.size()), work);
    for (std::size_t index = 0; index < rho_buf.size(); ++index) {
        EXPECT_EQ(rho_buf.data()[index], 0.0) << "index=" << index;
    }
}

// --- 硬门 6：plan/scratch 跨带、跨调用复用（ADR-0019：热路径零每次 plan 重/大分配）---
TEST(RhoTest, PlansAndScratchAreReusedAcrossBandsAndCalls) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_cylinder_layout(5, 4, 6, 1);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    const std::size_t npt_loc = part.nplane_local * plane_size(layout);
    Workspace work(layout, part);

    std::vector<fftw_plan> plans_before(adm::FFT_PLAN_COUNT);
    std::copy(work.plans.data(), work.plans.data() + adm::FFT_PLAN_COUNT, plans_before.begin());
    const Complex* slab_address = work.slab_work.data();
    const Complex* stick_address = work.stick_work.data();

    const std::vector<double> occ{1.1, 0.8, 0.3}; // 3 带：逐带复用 plan/scratch
    adm::Buffer<Complex> wfc_buf(occ.size() * map.ngmax);
    fill_random(std::span<Complex>(wfc_buf.data(), wfc_buf.size()), 91);
    adm::Buffer<double> rho_first(npt_loc);
    adm::Buffer<double> rho_repeat(npt_loc);

    call_rho(cd, part, map, layout, std::span<const Complex>(wfc_buf.data(), wfc_buf.size()),
             std::span<const double>(occ.data(), occ.size()), 30.0,
             std::span<double>(rho_first.data(), rho_first.size()), work);
    for (int repeat = 0; repeat < 3; ++repeat) {
        call_rho(cd, part, map, layout, std::span<const Complex>(wfc_buf.data(), wfc_buf.size()),
                 std::span<const double>(occ.data(), occ.size()), 30.0,
                 std::span<double>(rho_repeat.data(), rho_repeat.size()), work);
        for (std::size_t index = 0; index < rho_repeat.size(); ++index) {
            EXPECT_EQ(rho_repeat.data()[index], rho_first.data()[index])
                << "重复调用必须逐位相同（plan/scratch 复用不得改变结果）index=" << index;
        }
    }

    // 句柄与工作缓冲地址都没变 ⇒ 热路径没有重建 plan、没有重新分配大数组。
    for (std::size_t slot = 0; slot < adm::FFT_PLAN_COUNT; ++slot) {
        EXPECT_EQ(work.plans.data()[slot], plans_before[slot]) << "slot=" << slot;
    }
    EXPECT_EQ(work.slab_work.data(), slab_address);
    EXPECT_EQ(work.stick_work.data(), stick_address);
}

} // namespace
