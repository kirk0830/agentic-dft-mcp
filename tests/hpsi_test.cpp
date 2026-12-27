#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "allocation_probe.h"

namespace {

using Complex = std::complex<double>;

//: 对 Python 参考（`adm.scf.hamiltonian`）的判据：C++ 3-pass FFT 与 pocketfft 的舍入不同，非逐位。
constexpr double GOLDEN_TOL = 1e-12;
//: 同上的绝对地板：某些分量的 golden 值接近 0（对称相消），纯相对判据会被放得没有意义。
constexpr double GOLDEN_FLOOR = 1e-12;
//: 解析用例（常势 = 动能整体平移）的判据：只差 FFT 往返的舍入。
constexpr double ANALYTIC_TOL = 1e-12;
//: 线性性（分项相加 vs 合并相加）判据。
constexpr double LINEARITY_TOL = 1e-12;
//: 抗退化判据：错误式与正确结果的偏差**必须**占正确结果幅度的显著比例。
constexpr double COLLAPSE_RATIO = 0.1;

// --- golden 数据（tools/gen_hpsi_golden.py 生成，%.17g 落盘；格式见 tests/data/hpsi/README.md）--
// 参考是 Python `adm.scf.hamiltonian`（wave-4/01 已验收）：`hpsi` 与三个分项 `hpsi_kinetic` /
// `hpsi_potential` / `hpsi_kb`。势按实空间 V(r) slab 给出（C++ 接口口径），另附 G 表象三势分开的
// 三份 V(r) 以钉「三势求和」。稠密 H（仅 dense_small）与全局波函数在用例级。
struct GoldenRank {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::size_t kb_rank = 0;
    std::vector<std::int32_t> g_index_fft; // [ng]
    std::vector<std::int32_t> g_index_glb; // [ng] 本 rank 每行在全局球内的序号
    std::vector<double> g_shifted;        // [3*ng] = G+k（测试侧据此独立重算 |G+k|²/2）
    std::vector<Complex> coefficients;    // [nband*ng]
    std::vector<Complex> potential_grid;  // [npt_loc]
    std::vector<Complex> potential_vloc;  // [npt_loc]
    std::vector<Complex> potential_vh;    // [npt_loc]
    std::vector<Complex> potential_vxc;   // [npt_loc]
    std::vector<Complex> projectors;      // [ng*kb_rank]
    std::vector<double> channel_coupling; // [kb_rank²]
    std::vector<Complex> out_kinetic;     // [nband*ng]
    std::vector<Complex> out_potential;   // [nband*ng]
    std::vector<Complex> out_kb;          // [nband*ng]
    std::vector<Complex> out_hpsi;        // [nband*ng]
};

struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::size_t nband = 0;
    std::size_t ng_global = 0;
    double volume = 0.0;
    double k_cart[3] = {0.0, 0.0, 0.0};
    std::size_t dense_size = 0;
    std::vector<std::size_t> stick_len;      // [ns_total]
    std::vector<std::int32_t> stick_columns; // [ns_total*2]
    std::vector<std::int32_t> owner;         // [ns_total]
    std::vector<std::size_t> nplane;         // [nrank]
    std::vector<Complex> dense_matrix;       // [ng_global²]（仅 dense_small）
    std::vector<Complex> wavefunction;       // [nband*ng_global]（仅 dense_small，球内序）
    std::vector<GoldenRank> ranks;
};

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/hpsi/" + name + "_p" + std::to_string(nrank) + ".txt";
}

bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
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
    auto read_int = [&read_token]() { return static_cast<std::int32_t>(std::stol(read_token())); };
    auto read_double = [&read_token]() { return std::strtod(read_token().c_str(), nullptr); };
    auto read_double_list = [&read_double](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = read_double();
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
    auto read_complex_list = [&read_double](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = read_double();
            const double imaginary = read_double();
            values[index] = Complex(real, imaginary);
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
            } else if (key == "ng_global") {
                golden.ng_global = read_size();
            } else if (key == "volume") {
                golden.volume = read_double();
            } else if (key == "k_cart") {
                const std::vector<double> values = read_double_list(3);
                std::copy(values.begin(), values.end(), golden.k_cart);
            } else if (key == "stick_len") {
                golden.stick_len = read_size_list(golden.ns_total);
            } else if (key == "stick_columns") {
                golden.stick_columns = read_int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = read_int_list(golden.ns_total);
            } else if (key == "nplane") {
                golden.nplane = read_size_list(golden.nrank);
            } else if (key == "dense") {
                golden.dense_size = read_size();
            } else if (key == "dense_matrix") {
                golden.dense_matrix = read_complex_list(read_size());
            } else if (key == "wavefunction") {
                golden.wavefunction = read_complex_list(read_size());
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "npt_loc" || key == "ng" || key == "kb_rank") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = read_size();
                if (key == "npt_loc") {
                    current->npt_loc = count;
                } else if (key == "ng") {
                    current->ng = count;
                } else {
                    current->kb_rank = count;
                }
            } else if (key == "g_index_fft") {
                if (current == nullptr) {
                    return false;
                }
                current->g_index_fft = read_int_list(read_size());
            } else if (key == "g_index_glb") {
                if (current == nullptr) {
                    return false;
                }
                current->g_index_glb = read_int_list(read_size());
            } else if (key == "g_shifted") {
                if (current == nullptr) {
                    return false;
                }
                current->g_shifted = read_double_list(read_size());
            } else if (key == "coefficients") {
                if (current == nullptr) {
                    return false;
                }
                current->coefficients = read_complex_list(read_size());
            } else if (key == "potential_grid") {
                if (current == nullptr) {
                    return false;
                }
                current->potential_grid = read_complex_list(read_size());
            } else if (key == "potential_vloc") {
                if (current == nullptr) {
                    return false;
                }
                current->potential_vloc = read_complex_list(read_size());
            } else if (key == "potential_vh") {
                if (current == nullptr) {
                    return false;
                }
                current->potential_vh = read_complex_list(read_size());
            } else if (key == "potential_vxc") {
                if (current == nullptr) {
                    return false;
                }
                current->potential_vxc = read_complex_list(read_size());
            } else if (key == "projectors") {
                if (current == nullptr) {
                    return false;
                }
                current->projectors = read_complex_list(read_size());
            } else if (key == "channel_coupling") {
                if (current == nullptr) {
                    return false;
                }
                current->channel_coupling = read_double_list(read_size());
            } else if (key == "out_kinetic") {
                if (current == nullptr) {
                    return false;
                }
                current->out_kinetic = read_complex_list(read_size());
            } else if (key == "out_potential") {
                if (current == nullptr) {
                    return false;
                }
                current->out_potential = read_complex_list(read_size());
            } else if (key == "out_kb") {
                if (current == nullptr) {
                    return false;
                }
                current->out_kb = read_complex_list(read_size());
            } else if (key == "out_hpsi") {
                if (current == nullptr) {
                    return false;
                }
                current->out_hpsi = read_complex_list(read_size());
            } else {
                std::fprintf(stderr, "hpsi_test: 基准文件出现未知键 %s（token %zu）\n", key.c_str(),
                             cursor);
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "hpsi_test: 基准文件解析异常 %s（token %zu）\n", error.what(), cursor);
        return false;
    }
    if (golden.nrank == 0 || golden.ranks.size() != golden.nrank) {
        return false;
    }
    if (golden.stick_len.size() != golden.ns_total ||
        golden.stick_columns.size() != golden.ns_total * adm::STICK_COLUMN_STRIDE ||
        golden.owner.size() != golden.ns_total || golden.nplane.size() != golden.nrank) {
        return false;
    }
    if (!golden.dense_matrix.empty() &&
        golden.dense_matrix.size() != golden.ng_global * golden.ng_global) {
        return false;
    }
    for (const GoldenRank& entry : golden.ranks) {
        if (entry.g_index_fft.size() != entry.ng || entry.g_index_glb.size() != entry.ng ||
            entry.g_shifted.size() != entry.ng * 3 ||
            entry.coefficients.size() != golden.nband * entry.ng ||
            entry.potential_grid.size() != entry.npt_loc ||
            entry.projectors.size() != entry.ng * entry.kb_rank ||
            entry.channel_coupling.size() != entry.kb_rank * entry.kb_rank ||
            entry.out_hpsi.size() != golden.nband * entry.ng) {
            return false;
        }
    }
    return !golden.wavefunction.empty()
               ? golden.wavefunction.size() == golden.nband * golden.ng_global
               : true;
}

// --- 布局：网格维度 + 球内 stick 表（与 T005 的输入同一读法）----------------------------------
struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;
    std::vector<std::int32_t> stick_columns;
};

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

std::size_t column_offset(const Layout& layout, std::size_t istick) {
    const auto column_x = static_cast<std::size_t>(layout.stick_columns[istick * 2]);
    const auto column_y = static_cast<std::size_t>(layout.stick_columns[istick * 2 + 1]);
    return column_y * layout.ngrid_x + column_x;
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

adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.stick_len, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

std::size_t scratch_count(const adm::FftGridRankPartition& part, std::size_t ngrid_z) {
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

adm::PlanewaveParallelMapping
mapping_of(const GoldenRank& rank, const adm::FftGridRankPartition& part, const Layout& layout) {
    adm::PlanewaveParallelMapping map;
    if (rank.ng == 0) {
        return map; // 零本地系数 rank：T003 空映射（nk == 0）
    }
    map.nk = 1;
    map.ngmax = rank.ng;
    map.ng_per_k.assign(1, rank.ng);
    map.g_index_fft = rank.g_index_fft;
    map.g_index_glb = rank.g_index_glb;
    map.g_miller_index.assign(rank.ng * 3, 0);
    // g_index_grid 从 g_index_fft + 棒归属重建（转置层的布局一致性断言要用；hpsi 本身只读
    // g_index_fft / ng）。
    const std::size_t npt_plane = plane_size(layout);
    std::vector<std::size_t> locals;
    locals.reserve(part.ns_local);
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

// --- 调用方 setup 期一次性装配：slab/stick 工作缓冲 + 转置 scratch + plan 缓存（ADR-0019）------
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

// --- 一个用例在本 rank 上的全部输入 + 装配好的 scratch --------------------------------------
struct Case {
    Golden golden;
    Layout layout;
    adm::FftGridRankPartition part;
    adm::PlanewaveParallelMapping map;
    const GoldenRank* entry = nullptr;
    std::vector<double> kinetic;         // |G+k|²/2（测试侧从 g_shifted 独立重算）
    std::vector<Complex> band_potential; // 单带势项 scratch（≥ ng，逐带复用）
    std::unique_ptr<Workspace> work;
};

//: 载入 golden 并按本 rank 装配；文件缺失（如 P=3）返回 false ⇒ 调用方跳过而不误报。
bool load_case(const char* name, const adm::CommunicationDomain& cd, Case& test_case) {
    const std::string path = golden_path(name, cd.size());
    if (!golden_exists(path)) {
        return false;
    }
    if (!load_golden(path, test_case.golden)) {
        std::fprintf(stderr, "hpsi_test: 基准文件格式错 %s\n", path.c_str());
        return false;
    }
    if (test_case.golden.nrank != static_cast<std::size_t>(cd.size())) {
        std::fprintf(stderr, "hpsi_test: 基准文件 rank 数不符 %s\n", path.c_str());
        return false;
    }
    test_case.layout = layout_of(test_case.golden);
    test_case.part = make_partition(test_case.layout, cd);
    test_case.entry = &test_case.golden.ranks[static_cast<std::size_t>(cd.rank())];
    test_case.map = mapping_of(*test_case.entry, test_case.part, test_case.layout);
    // 动能对角由测试侧独立重算（|G+k|²/2，Hartree）：若内核/调用方对 1/2 或 k 偏移理解不同，
    // 分项对照立刻暴露，而不是被 golden 里的 kinetic 掩盖。
    test_case.kinetic.assign(test_case.entry->ng, 0.0);
    for (std::size_t ig = 0; ig < test_case.entry->ng; ++ig) {
        const double* row = test_case.entry->g_shifted.data() + ig * 3;
        test_case.kinetic[ig] = 0.5 * (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
    }
    test_case.band_potential.assign(test_case.entry->ng, Complex(0.0, 0.0));
    test_case.work = std::make_unique<Workspace>(test_case.layout, test_case.part);
    return true;
}

std::span<const Complex> const_span(const std::vector<Complex>& values) {
    return {values.data(), values.size()};
}

std::span<const double> const_span(const std::vector<double>& values) {
    return {values.data(), values.size()};
}

std::span<Complex> mutable_span(std::vector<Complex>& values) {
    return {values.data(), values.size()};
}

std::span<const std::int32_t> stick_span(const Layout& layout) {
    return {layout.stick_columns.data(), layout.stick_columns.size()};
}

std::span<Complex> buffer_span(adm::Buffer<Complex>& buffer) {
    return {buffer.data(), buffer.size()};
}

//: ADR-0079 D3：C++ 校验函数收 caller-owned owner 计数工作区（测试侧临时分配）。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

// --- 三个 helper 与薄 sum 驱动的薄包装（scratch 由调用方给；nband 显式传入以便测退化路径）-----
void call_kinetic(std::span<const Complex> coefficients, std::span<const double> kinetic,
                  std::size_t nband, std::span<Complex> result) {
    adm::hpsi_kinetic(coefficients, kinetic, nband, result);
}

void call_potential(const adm::CommunicationDomain& cd, Case& test_case,
                    std::span<const Complex> coefficients, std::span<const Complex> potential_grid,
                    std::size_t nband, std::span<Complex> result) {
    adm::hpsi_potential(
        cd, test_case.part, test_case.map, test_case.layout.ngrid_x, test_case.layout.ngrid_y,
        test_case.layout.ngrid_z, stick_span(test_case.layout), coefficients, nband, potential_grid,
        result, mutable_span(test_case.band_potential), test_case.work->slab_work,
        test_case.work->stick_work, test_case.work->send_buf, test_case.work->recv_buf,
        test_case.work->plans, test_case.work->validate_taken, test_case.work->validate_locals,
        test_case.work->validate_counts);
}

//: 测试侧全矩阵耦合 → kernel 所需的单块视图 + 块偏移（25f-4：kernel 消费逐物种块）。
//: 栈上存储（零堆分配）⇒ 不破坏 hot-path 零分配硬门。
void single_kb_blocks(std::span<const double> channel_coupling, std::size_t kb_rank,
                      std::array<std::span<const double>, 1>& block_storage,
                      std::array<std::size_t, 2>& offset_storage,
                      std::span<const std::span<const double>>& blocks,
                      std::span<const std::size_t>& offsets) {
    if (kb_rank == 0U) {
        blocks = std::span<const std::span<const double>>{};
        offsets = std::span<const std::size_t>{};
        return;
    }
    block_storage[0] = channel_coupling;
    offset_storage = {0U, kb_rank};
    blocks = block_storage;
    offsets = offset_storage;
}

void call_kb_with_becp(const adm::CommunicationDomain& cd, const Case& test_case,
                       std::span<const Complex> coefficients, std::span<const Complex> projectors,
                       std::span<const double> channel_coupling, std::size_t nband,
                       std::span<Complex> result, std::span<Complex> kb_overlap,
                       std::span<Complex> kb_projected, std::span<const Complex> becp_input) {
    std::array<std::span<const double>, 1> block_storage{};
    std::array<std::size_t, 2> offset_storage{};
    std::span<const std::span<const double>> blocks;
    std::span<const std::size_t> offsets;
    single_kb_blocks(channel_coupling, test_case.entry->kb_rank, block_storage, offset_storage,
                     blocks, offsets);
    adm::hpsi_kb(cd, coefficients, nband, projectors, test_case.entry->kb_rank, blocks, offsets,
                 test_case.golden.volume, result, kb_overlap, kb_projected, becp_input);
}

void call_kb(const adm::CommunicationDomain& cd, const Case& test_case,
             std::span<const Complex> coefficients, std::span<const Complex> projectors,
             std::span<const double> channel_coupling, std::size_t nband, std::span<Complex> result,
             std::span<Complex> kb_overlap, std::span<Complex> kb_projected) {
    call_kb_with_becp(cd, test_case, coefficients, projectors, channel_coupling, nband, result,
                      kb_overlap, kb_projected, std::span<const Complex>{});
}

void call_hpsi(const adm::CommunicationDomain& cd, Case& test_case,
               std::span<const Complex> coefficients, std::span<const double> kinetic,
               std::span<const Complex> potential_grid, std::span<const Complex> projectors,
               std::span<const double> channel_coupling, std::size_t nband,
               std::span<Complex> result, std::span<Complex> kb_overlap,
               std::span<Complex> kb_projected) {
    std::array<std::span<const double>, 1> block_storage{};
    std::array<std::size_t, 2> offset_storage{};
    std::span<const std::span<const double>> blocks;
    std::span<const std::size_t> offsets;
    single_kb_blocks(channel_coupling, test_case.entry->kb_rank, block_storage, offset_storage,
                     blocks, offsets);
    adm::hpsi(cd, test_case.part, test_case.map, test_case.layout.ngrid_x, test_case.layout.ngrid_y,
              test_case.layout.ngrid_z, stick_span(test_case.layout), coefficients, nband, kinetic,
              potential_grid, projectors, test_case.entry->kb_rank, blocks, offsets,
              test_case.golden.volume, result, test_case.work->slab_work,
              test_case.work->stick_work, test_case.work->send_buf, test_case.work->recv_buf,
              test_case.work->plans, test_case.work->validate_taken,
              test_case.work->validate_locals, test_case.work->validate_counts,
              mutable_span(test_case.band_potential), kb_overlap, kb_projected);
}

//: 无 KB 的 Hψ（kb_rank == 0）：用于解析钉与退化路径，不依赖 golden 的投影子。
void call_hpsi_without_kb(const adm::CommunicationDomain& cd, Case& test_case,
                          std::span<const Complex> coefficients, std::span<const double> kinetic,
                          std::span<const Complex> potential_grid, std::size_t nband,
                          std::span<Complex> result) {
    adm::hpsi(cd, test_case.part, test_case.map, test_case.layout.ngrid_x, test_case.layout.ngrid_y,
              test_case.layout.ngrid_z, stick_span(test_case.layout), coefficients, nband, kinetic,
              potential_grid, std::span<const Complex>{}, /*kb_rank=*/0,
              std::span<const std::span<const double>>{}, std::span<const std::size_t>{},
              test_case.golden.volume, result, test_case.work->slab_work,
              test_case.work->stick_work, test_case.work->send_buf, test_case.work->recv_buf,
              test_case.work->plans, test_case.work->validate_taken,
              test_case.work->validate_locals, test_case.work->validate_counts,
              mutable_span(test_case.band_potential), std::span<Complex>{}, std::span<Complex>{});
}

//: 混合判据 |actual − expect| ≤ relative_tolerance·|expect| + absolute_tolerance，
//: 返回「实际偏差 / 允许偏差」的最大值（≤ 1 即全过），并回传最大绝对差。
double tolerance_ratio(std::span<const Complex> actual, std::span<const Complex> expect,
                       double relative_tolerance, double absolute_tolerance, double& largest) {
    largest = 0.0;
    if (actual.size() != expect.size()) {
        largest = std::numeric_limits<double>::infinity();
        return largest;
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double difference = std::abs(actual[index] - expect[index]);
        largest = std::max(largest, difference);
        const double allowance = relative_tolerance * std::abs(expect[index]) + absolute_tolerance;
        worst = std::max(worst, difference / allowance);
    }
    return worst;
}

double largest_magnitude(std::span<const Complex> values) {
    double largest = 0.0;
    for (const Complex& value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

void fill_sentinel(std::span<Complex> values, Complex sentinel) {
    for (Complex& value : values) {
        value = sentinel;
    }
}

bool all_finite(std::span<const Complex> values) {
    for (const Complex& value : values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            return false;
        }
    }
    return true;
}

constexpr const char* CASES[] = {"si_gamma", "si_k", "si_cubic_k", "triclinic_k", "dense_small"};

// --- 硬门 1：Hψ == Python `hpsi`（golden P=1/2/4；总势 + 三个分项在同一份数据上）-------------
// 每个进程只验证自己那一份本地行（黄金数据是逐 rank 的），故 P=1/2/4 下都成立。
TEST(HpsiTest, MatchesPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const GoldenRank& entry = *test_case.entry;
        ASSERT_EQ(entry.ng, test_case.part.ng_local) << name << " 本地系数行数与 T005 不符";
        ASSERT_EQ(entry.npt_loc, test_case.part.nplane_local * plane_size(test_case.layout))
            << name << " 本地格点数与 T005 不符";

        std::vector<Complex> result(entry.coefficients.size(), Complex(7.5, -3.25)); // 覆盖语义
        std::vector<Complex> kb_overlap(entry.kb_rank);
        std::vector<Complex> kb_projected(entry.kb_rank);
        call_hpsi(cd, test_case, const_span(entry.coefficients), const_span(test_case.kinetic),
                  const_span(entry.potential_grid), const_span(entry.projectors),
                  const_span(entry.channel_coupling), test_case.golden.nband, mutable_span(result),
                  mutable_span(kb_overlap), mutable_span(kb_projected));

        double largest = 0.0;
        const double ratio = tolerance_ratio(mutable_span(result), const_span(entry.out_hpsi),
                                             GOLDEN_TOL, GOLDEN_FLOOR, largest);
        EXPECT_LE(ratio, 1.0) << name << "（P=" << cd.size() << "，rank=" << cd.rank()
                              << "，nband=" << test_case.golden.nband << "）Hψ 最大绝对差 "
                              << largest << "，相对量级 "
                              << largest_magnitude(const_span(entry.out_hpsi));
        // 参考差的实测值（验收报告要引用）：落一行到 stdout，便于核对量级是否只在舍入水平。
        std::printf("hpsi_test: %-11s P=%d rank=%d  Hψ vs Python 最大绝对差 %.3e（量级 %.3e）\n",
                    name, cd.size(), cd.rank(), largest,
                    largest_magnitude(const_span(entry.out_hpsi)));
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（覆盖 P=1/2/4）";
    }
}

// --- 硬门 2：三个分项分别 == Python `hpsi_kinetic`/`hpsi_potential`/`hpsi_kb`，且和 == 总和 ---
TEST(HpsiTest, TermsMatchPythonReference) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        const GoldenRank& entry = *test_case.entry;
        const std::size_t total = entry.coefficients.size();
        double largest = 0.0;

        std::vector<Complex> kinetic_result(total);
        call_kinetic(const_span(entry.coefficients), const_span(test_case.kinetic),
                     test_case.golden.nband, mutable_span(kinetic_result));
        EXPECT_LE(tolerance_ratio(mutable_span(kinetic_result), const_span(entry.out_kinetic),
                                  GOLDEN_TOL, GOLDEN_FLOOR, largest),
                  1.0)
            << name << "/kinetic 最大绝对差 " << largest;

        std::vector<Complex> potential_result(total);
        call_potential(cd, test_case, const_span(entry.coefficients),
                       const_span(entry.potential_grid), test_case.golden.nband,
                       mutable_span(potential_result));
        EXPECT_LE(tolerance_ratio(mutable_span(potential_result), const_span(entry.out_potential),
                                  GOLDEN_TOL, GOLDEN_FLOOR, largest),
                  1.0)
            << name << "/potential 最大绝对差 " << largest;

        std::vector<Complex> kb_result(total);
        std::vector<Complex> kb_overlap(entry.kb_rank);
        std::vector<Complex> kb_projected(entry.kb_rank);
        call_kb(cd, test_case, const_span(entry.coefficients), const_span(entry.projectors),
                const_span(entry.channel_coupling), test_case.golden.nband, mutable_span(kb_result),
                mutable_span(kb_overlap), mutable_span(kb_projected));
        EXPECT_LE(tolerance_ratio(mutable_span(kb_result), const_span(entry.out_kb), GOLDEN_TOL,
                                  GOLDEN_FLOOR, largest),
                  1.0)
            << name << "/kb 最大绝对差 " << largest;

        // Python 的 `hpsi` 是同一缓冲上按 kinetic → potential → kb 累加，故三者之和必须复现总和
        // （同序累加 ⇒ 舍入路径一致；这里仍用 1e-12 判据，避免依赖结合律）。
        std::vector<Complex> sum(total);
        for (std::size_t index = 0; index < total; ++index) {
            sum[index] = kinetic_result[index] + potential_result[index] + kb_result[index];
        }
        EXPECT_LE(tolerance_ratio(mutable_span(sum), const_span(entry.out_hpsi), GOLDEN_TOL,
                                  GOLDEN_FLOOR, largest),
                  1.0)
            << name << "/分项和 vs 总和 最大绝对差 " << largest;
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件";
    }
}

// --- 硬门 2b：KB 注入缝（becp_input 数据存在性单维分派，ADR-0060 D9）—— 默认路径回归 + 注入等价 + 非法组合拒绝 ---
// 列序契约：becp_input 的列序 = kb_projectors 的列序（AtomicRadialFlattenedMapping 的 KB 序），
// 内核只按列位置消费、不重排；列序/数值的端到端对照由 Python 集成测试钉住。
TEST(HpsiTest, KbBecpInjectionSeam) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("si_k", cd, test_case)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_k 基准文件";
    }
    const GoldenRank& entry = *test_case.entry;
    const std::size_t nband = test_case.golden.nband;
    const std::size_t kb_rank = entry.kb_rank;
    const std::size_t ng = entry.ng;
    ASSERT_GT(nband, 0U);
    ASSERT_GT(kb_rank, 0U);
    ASSERT_GT(ng, 0U);

    // 逐带跑默认路径收集：kb_overlap 是逐带复用的 scratch ⇒ 每带的全局 becp 只能逐带取。
    std::vector<Complex> default_result(nband * ng, Complex(0.0, 0.0));
    std::vector<Complex> default_becp(nband * kb_rank, Complex(0.0, 0.0));
    std::vector<Complex> band_result(ng);
    std::vector<Complex> band_overlap(kb_rank);
    std::vector<Complex> band_projected(kb_rank);
    for (std::size_t ib = 0; ib < nband; ++ib) {
        std::fill(band_result.begin(), band_result.end(), Complex(0.0, 0.0));
        call_kb(cd, test_case, std::span<const Complex>(entry.coefficients.data() + ib * ng, ng),
                const_span(entry.projectors), const_span(entry.channel_coupling), 1,
                mutable_span(band_result), mutable_span(band_overlap),
                mutable_span(band_projected));
        std::copy(band_result.begin(), band_result.end(), default_result.begin() + ib * ng);
        std::copy(band_overlap.begin(), band_overlap.end(), default_becp.begin() + ib * kb_rank);
    }
    double largest = 0.0;
    EXPECT_LE(tolerance_ratio(mutable_span(default_result), const_span(entry.out_kb), GOLDEN_TOL,
                              GOLDEN_FLOOR, largest),
              1.0)
        << "逐带默认路径应与 golden out_kb 一致，最大绝对差 " << largest;

    std::vector<Complex> overlap(kb_rank);
    std::vector<Complex> projected(kb_rank);

    // (a) 空 becp_input = 内部计算原路径（默认路径逐带 golden 已由上段验证逐位一致）；D10：
    //     非空但尺寸不符的非法组合必须显式拒绝（std::invalid_argument，release 也生效）。
    {
        std::vector<Complex> rejected_result(nband * ng, Complex(0.0, 0.0));
        std::vector<Complex> short_input(nband * kb_rank - 1U, Complex(1.0, 0.0));
        EXPECT_THROW(call_kb_with_becp(cd, test_case, const_span(entry.coefficients),
                                       const_span(entry.projectors),
                                       const_span(entry.channel_coupling), nband,
                                       mutable_span(rejected_result), mutable_span(overlap),
                                       mutable_span(projected), const_span(short_input)),
                     std::invalid_argument);
        std::vector<Complex> long_input(nband * kb_rank + 1U, Complex(1.0, 0.0));
        EXPECT_THROW(call_kb_with_becp(cd, test_case, const_span(entry.coefficients),
                                       const_span(entry.projectors),
                                       const_span(entry.channel_coupling), nband,
                                       mutable_span(rejected_result), mutable_span(overlap),
                                       mutable_span(projected), const_span(long_input)),
                     std::invalid_argument);
    }

    // (b) 注入默认路径的全局 becp（非空 = 注入）⇒ 结果与默认路径一致（C·becp / P·x 不变）。
    std::vector<Complex> injected_default(nband * ng, Complex(0.0, 0.0));
    call_kb_with_becp(cd, test_case, const_span(entry.coefficients), const_span(entry.projectors),
                      const_span(entry.channel_coupling), nband, mutable_span(injected_default),
                      mutable_span(overlap), mutable_span(projected), const_span(default_becp));
    largest = 0.0;
    EXPECT_LE(tolerance_ratio(mutable_span(injected_default), const_span(default_result),
                              GOLDEN_TOL, GOLDEN_FLOOR, largest),
              1.0)
        << "注入全局 becp 应与默认路径一致（最大绝对差 " << largest << "）";
    // kb_overlap 的输出语义（全归约后 becp）不变：注入路径结束时仍持末带 becp。
    for (std::size_t column = 0; column < kb_rank; ++column) {
        EXPECT_EQ(overlap[column], default_becp[(nband - 1U) * kb_rank + column])
            << "注入路径的 kb_overlap 应等于注入的末带 becp，column=" << column;
    }

    // (c) 注入与 P†ψ 无关的合成 becp ⇒ 必须按 (1/Ω)·P·(C·becp_input) 直接重算。
    std::vector<Complex> synthetic_becp(nband * kb_rank);
    for (std::size_t ib = 0; ib < nband; ++ib) {
        for (std::size_t column = 0; column < kb_rank; ++column) {
            const std::size_t flat = ib * kb_rank + column;
            synthetic_becp[flat] = Complex(std::sin(0.37 * static_cast<double>(flat + 1U)),
                                           std::cos(0.53 * static_cast<double>(flat + 1U)));
        }
    }
    std::vector<Complex> injected_result(nband * ng, Complex(0.0, 0.0));
    call_kb_with_becp(cd, test_case, const_span(entry.coefficients), const_span(entry.projectors),
                      const_span(entry.channel_coupling), nband, mutable_span(injected_result),
                      mutable_span(overlap), mutable_span(projected), const_span(synthetic_becp));
    const double inverse_volume = 1.0 / test_case.golden.volume;
    std::vector<Complex> expected(nband * ng, Complex(0.0, 0.0));
    for (std::size_t ib = 0; ib < nband; ++ib) {
        const Complex* becp = synthetic_becp.data() + ib * kb_rank;
        std::vector<Complex> coupled(kb_rank, Complex(0.0, 0.0));
        for (std::size_t target = 0; target < kb_rank; ++target) {
            Complex sum(0.0, 0.0);
            for (std::size_t source = 0; source < kb_rank; ++source) {
                sum += entry.channel_coupling[target * kb_rank + source] * becp[source];
            }
            coupled[target] = sum;
        }
        for (std::size_t ig = 0; ig < ng; ++ig) {
            Complex sum(0.0, 0.0);
            const Complex* projector_row = entry.projectors.data() + ig * kb_rank;
            for (std::size_t target = 0; target < kb_rank; ++target) {
                sum += projector_row[target] * coupled[target];
            }
            expected[ib * ng + ig] = sum * inverse_volume;
        }
    }
    largest = 0.0;
    EXPECT_LE(tolerance_ratio(mutable_span(injected_result), const_span(expected), GOLDEN_TOL,
                              GOLDEN_FLOOR, largest),
              1.0)
        << "注入 becp 路径应等于 (1/Ω)·P·(C·becp_input)，最大绝对差 " << largest;

    // 抗变异钉：把注入 becp 翻 2 倍 ⇒ 结果精确翻 2 倍（若内核忽视 becp_input 仍算 P†ψ，两次会
    // 得到同一结果）；同时结果必须显著偏离默认路径。
    std::vector<Complex> doubled_becp(synthetic_becp);
    for (Complex& value : doubled_becp) {
        value *= 2.0;
    }
    std::vector<Complex> doubled_result(nband * ng, Complex(0.0, 0.0));
    call_kb_with_becp(cd, test_case, const_span(entry.coefficients), const_span(entry.projectors),
                      const_span(entry.channel_coupling), nband, mutable_span(doubled_result),
                      mutable_span(overlap), mutable_span(projected), const_span(doubled_becp));
    std::vector<Complex> doubled_expected(injected_result.size());
    for (std::size_t index = 0; index < injected_result.size(); ++index) {
        doubled_expected[index] = 2.0 * injected_result[index];
    }
    largest = 0.0;
    EXPECT_LE(tolerance_ratio(mutable_span(doubled_result), const_span(doubled_expected),
                              GOLDEN_TOL, GOLDEN_FLOOR, largest),
              1.0)
        << "注入 becp 翻 2 倍应让结果翻 2 倍（最大绝对差 " << largest << "）";
    double deviation_from_default = 0.0;
    for (std::size_t index = 0; index < nband * ng; ++index) {
        deviation_from_default = std::max(deviation_from_default,
                                          std::abs(injected_result[index] - default_result[index]));
    }
    EXPECT_GT(deviation_from_default,
              COLLAPSE_RATIO * std::max(1.0, largest_magnitude(mutable_span(expected))))
        << "合成 becp 的结果与默认路径几乎相同 ⇒ 判据抓不到「忽视 becp_input」的变异";
}

// --- 硬门 3：动能自变量是 **|G+k|²/2**（Hartree），不是 |G+k|²、也不是 |G|² --------------------
TEST(HpsiTest, KineticUsesHalfSquaredShiftedWavevector) {
    const adm::CommunicationDomain cd;
    Case test_case;
    const std::string path = golden_path("si_k", cd.size());
    if (!golden_exists(path)) {
        GTEST_SKIP() << "缺少 " << path;
    }
    ASSERT_TRUE(load_case("si_k", cd, test_case)) << "基准文件缺失或格式错：" << path;
    const GoldenRank& entry = *test_case.entry;
    const std::size_t total = entry.coefficients.size();

    std::vector<Complex> corrected(total);
    call_kinetic(const_span(entry.coefficients), const_span(test_case.kinetic),
                 test_case.golden.nband, mutable_span(corrected));
    double largest = 0.0;
    EXPECT_LE(tolerance_ratio(mutable_span(corrected), const_span(entry.out_kinetic), GOLDEN_TOL,
                              GOLDEN_FLOOR, largest),
              1.0)
        << "|G+k|²/2 应逐点对上 golden，最大绝对差 " << largest;

    // 变异：漏掉 1/2（|G+k|²）或漏掉 k 偏移（|G|²）都必须显著偏离 golden。
    std::vector<double> without_half(test_case.kinetic);
    for (double& value : without_half) {
        value *= 2.0;
    }
    std::vector<Complex> mutated(total);
    call_kinetic(const_span(entry.coefficients), const_span(without_half), test_case.golden.nband,
                 mutable_span(mutated));
    const double scale = largest_magnitude(const_span(entry.out_kinetic));
    double deviation = 0.0;
    for (std::size_t index = 0; index < total; ++index) {
        deviation = std::max(deviation, std::abs(mutated[index] - entry.out_kinetic[index]));
    }
    EXPECT_GT(deviation, COLLAPSE_RATIO * scale)
        << "kinetic 漏乘 1/2 时几无变化 ⇒ 该断言抓不到单位错（差 " << deviation << " vs 量级 "
        << scale << "）";

    std::vector<double> without_shift(entry.ng, 0.0);
    for (std::size_t ig = 0; ig < entry.ng; ++ig) {
        const double* row = entry.g_shifted.data() + ig * 3;
        double unshifted[3] = {row[0], row[1], row[2]};
        for (std::size_t component = 0; component < 3; ++component) {
            unshifted[component] -= test_case.golden.k_cart[component];
        }
        without_shift[ig] = 0.5 * (unshifted[0] * unshifted[0] + unshifted[1] * unshifted[1] +
                                   unshifted[2] * unshifted[2]);
    }
    call_kinetic(const_span(entry.coefficients),
                 std::span<const double>(without_shift.data(), without_shift.size()),
                 test_case.golden.nband, mutable_span(mutated));
    deviation = 0.0;
    for (std::size_t index = 0; index < total; ++index) {
        deviation = std::max(deviation, std::abs(mutated[index] - entry.out_kinetic[index]));
    }
    EXPECT_GT(deviation, COLLAPSE_RATIO * scale)
        << "kinetic 用 |G|² 代替 |G+k|²/2 时几无变化 ⇒ 该断言抓不到 k 偏移漏项（差 " << deviation
        << " vs 量级 " << scale << "）";
}

// --- 硬门 4：矩阵自由 == 稠密 H（**只在小 ng 用例的测试侧展开 ng×ng**）---------------------
TEST(HpsiTest, MatrixFreeEqualsDenseHamiltonian) {
    const adm::CommunicationDomain cd;
    Case test_case;
    const std::string path = golden_path("dense_small", cd.size());
    if (!golden_exists(path)) {
        GTEST_SKIP() << "缺少 " << path;
    }
    ASSERT_TRUE(load_case("dense_small", cd, test_case)) << "基准文件缺失或格式错：" << path;
    ASSERT_EQ(test_case.golden.dense_size, test_case.golden.ng_global * test_case.golden.ng_global)
        << "该用例应带稠密 H 对照";
    ASSERT_EQ(test_case.golden.wavefunction.size(),
              test_case.golden.nband * test_case.golden.ng_global);
    const GoldenRank& entry = *test_case.entry;

    std::vector<Complex> result(entry.coefficients.size());
    std::vector<Complex> kb_overlap(entry.kb_rank);
    std::vector<Complex> kb_projected(entry.kb_rank);
    call_hpsi(cd, test_case, const_span(entry.coefficients), const_span(test_case.kinetic),
              const_span(entry.potential_grid), const_span(entry.projectors),
              const_span(entry.channel_coupling), test_case.golden.nband, mutable_span(result),
              mutable_span(kb_overlap), mutable_span(kb_projected));

    // 测试侧物化 dense @ ψ（ng×ng 只在这里出现），再按 g_index_glb 取本 rank 的行。
    const std::size_t ng = test_case.golden.ng_global;
    double largest = 0.0;
    for (std::size_t ib = 0; ib < test_case.golden.nband; ++ib) {
        std::vector<Complex> dense_action(ng, Complex(0.0, 0.0));
        for (std::size_t row = 0; row < ng; ++row) {
            Complex accumulator(0.0, 0.0);
            for (std::size_t column = 0; column < ng; ++column) {
                accumulator += test_case.golden.dense_matrix[row * ng + column] *
                               test_case.golden.wavefunction[ib * ng + column];
            }
            dense_action[row] = accumulator;
        }
        for (std::size_t ig = 0; ig < entry.ng; ++ig) {
            const auto global_row = static_cast<std::size_t>(entry.g_index_glb[ig]);
            largest =
                std::max(largest, std::abs(result[ib * entry.ng + ig] - dense_action[global_row]));
        }
    }
    // 稠密 H 由 calc_kb_operator（含 1/Ω）+ diag(kinetic) + V(G_i−G_j) 组成：三相全通。
    EXPECT_LE(largest, GOLDEN_TOL * std::max(1.0, largest_magnitude(mutable_span(result))))
        << "矩阵自由 Hψ 与稠密 H@ψ 的最大绝对差 " << largest << "（P=" << cd.size() << "）";
}

// --- 硬门 5：常势平移动能（解析 = 钉 FFT 往返归一化与逐格点乘）------------------------------
// V(r) ≡ c ⇒ V(G_i−G_j) = c·δ_ij（球心 padded，差矢不折叠）⇒ Hψ = (kinetic + c)·ψ。
// 若势项漏乘/多乘 npt 或乘了两次，结果立刻偏离解析式。
TEST(HpsiTest, ConstantPotentialShiftsKinetic) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("si_k", cd, test_case)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_k 基准文件";
    }
    const GoldenRank& entry = *test_case.entry;
    const double constant = 0.375;
    std::vector<Complex> constant_grid(entry.npt_loc, Complex(constant, 0.0));
    std::vector<Complex> result(entry.coefficients.size());

    call_hpsi_without_kb(cd, test_case, const_span(entry.coefficients),
                         const_span(test_case.kinetic),
                         std::span<const Complex>(constant_grid.data(), constant_grid.size()),
                         test_case.golden.nband, mutable_span(result));

    double largest = 0.0;
    double scale = 1.0;
    for (std::size_t ib = 0; ib < test_case.golden.nband; ++ib) {
        for (std::size_t ig = 0; ig < entry.ng; ++ig) {
            const double diagonal = test_case.kinetic[ig] + constant;
            const Complex expect = entry.coefficients[ib * entry.ng + ig] * diagonal;
            const std::size_t index = ib * entry.ng + ig;
            largest = std::max(largest, std::abs(result[index] - expect));
            scale = std::max(scale, std::abs(expect));
        }
    }
    EXPECT_LE(largest, ANALYTIC_TOL * scale)
        << "常势下 Hψ 应等于 (kinetic + c)·ψ，最大绝对差 " << largest << "（量级 " << scale << "）";
}

// --- 硬门 6：三势求和（vloc + vh + vxc）线性等价；漏任一势都会被判据抓住 --------------------
TEST(HpsiTest, PotentialTermsSumLinearly) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("si_k", cd, test_case)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_k 基准文件";
    }
    const GoldenRank& entry = *test_case.entry;
    const std::size_t total = entry.coefficients.size();

    // (a) 生成侧一致性：三份 V(r) 逐点相加 == 合并 V(r)（fft_g_to_grid 线性）。
    double sum_difference = 0.0;
    double sum_scale = 1.0;
    for (std::size_t index = 0; index < entry.npt_loc; ++index) {
        const Complex sum =
            entry.potential_vloc[index] + entry.potential_vh[index] + entry.potential_vxc[index];
        sum_difference = std::max(sum_difference, std::abs(sum - entry.potential_grid[index]));
        sum_scale = std::max(sum_scale, std::abs(entry.potential_grid[index]));
    }
    EXPECT_LE(sum_difference, ANALYTIC_TOL * sum_scale)
        << "三份 V(r) 之和与合并 V(r) 不符（差 " << sum_difference << "，量级 " << sum_scale
        << "）";

    // (b) 算符线性：V(r) = V1 + V2 + V3 ⇒ H_V ψ = Σ_i H_{Vi} ψ（各自一次势项调用再相加）。
    std::vector<Complex> combined(total);
    call_potential(cd, test_case, const_span(entry.coefficients), const_span(entry.potential_grid),
                   test_case.golden.nband, mutable_span(combined));
    std::vector<Complex> summed(total, Complex(0.0, 0.0));
    double smallest_weight = std::numeric_limits<double>::infinity();
    for (const std::vector<Complex>* term :
         {&entry.potential_vloc, &entry.potential_vh, &entry.potential_vxc}) {
        std::vector<Complex> single(total);
        call_potential(cd, test_case, const_span(entry.coefficients), const_span(*term),
                       test_case.golden.nband, mutable_span(single));
        const double weight = largest_magnitude(mutable_span(single));
        smallest_weight = std::min(smallest_weight, weight);
        for (std::size_t index = 0; index < total; ++index) {
            summed[index] += single[index];
        }
    }
    double largest = 0.0;
    EXPECT_LE(tolerance_ratio(mutable_span(summed), mutable_span(combined), LINEARITY_TOL,
                              GOLDEN_FLOOR, largest),
              1.0)
        << "三势分项相加与合并势的结果应线性一致，最大绝对差 " << largest;

    // 每一项都必须有可测的权重，否则「漏一项」的变异无法被上面的判据抓住。
    const double combined_scale = largest_magnitude(mutable_span(combined));
    EXPECT_GT(smallest_weight, 1e-6 * combined_scale)
        << "最小的那一项势贡献 " << smallest_weight << " 相对总量级 " << combined_scale
        << " 太小 ⇒ 三势求和判据对该项不敏感";
}

//: 脏 scratch 的哨兵量级（写成具名常量：字面量 `1e300` 会被命名 lint 误读成缩写段 `e300`）。
constexpr double SENTINEL_MAGNITUDE = 1e300;

// --- 硬门 7：scratch 复用逐位（脏 scratch 不影响结果）+ 哨兵不越界 + plan 绑定不变 ------------
TEST(HpsiTest, ScratchReuseIsBitwiseAndSentinelSafe) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("triclinic_k", cd, test_case)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 triclinic_k 基准文件";
    }
    const GoldenRank& entry = *test_case.entry;
    const std::size_t total = entry.coefficients.size();

    auto apply_hpsi = [&](std::span<Complex> result, std::span<Complex> kb_overlap,
                          std::span<Complex> kb_projected) {
        call_hpsi(cd, test_case, const_span(entry.coefficients), const_span(test_case.kinetic),
                  const_span(entry.potential_grid), const_span(entry.projectors),
                  const_span(entry.channel_coupling), test_case.golden.nband, result, kb_overlap,
                  kb_projected);
    };

    std::vector<Complex> first(total);
    std::vector<Complex> first_overlap(entry.kb_rank);
    std::vector<Complex> first_projected(entry.kb_rank);
    apply_hpsi(mutable_span(first), mutable_span(first_overlap), mutable_span(first_projected));

    // 脏 scratch：把 FFT 工作缓冲与 KB scratch 全填成大哨兵，再跑一次必须**逐位**相同
    // （ADR-0019：scratch 只被内核写、不依赖初值；wave-3/02 的 scatter 前会清零 stick 列）。
    const Complex sentinel(SENTINEL_MAGNITUDE, -SENTINEL_MAGNITUDE);
    fill_sentinel(buffer_span(test_case.work->slab_work), sentinel);
    fill_sentinel(buffer_span(test_case.work->stick_work), sentinel);
    fill_sentinel(buffer_span(test_case.work->send_buf), sentinel);
    fill_sentinel(buffer_span(test_case.work->recv_buf), sentinel);
    fill_sentinel(mutable_span(test_case.band_potential), sentinel);
    std::vector<Complex> second(total);
    std::vector<Complex> second_overlap(entry.kb_rank, sentinel);
    std::vector<Complex> second_projected(entry.kb_rank, sentinel);
    apply_hpsi(mutable_span(second), mutable_span(second_overlap), mutable_span(second_projected));

    ASSERT_TRUE(all_finite(mutable_span(second))) << "结果出现 NaN/Inf ⇒ 有未初始化量被读入";
    for (std::size_t index = 0; index < total; ++index) {
        EXPECT_EQ(first[index], second[index]) << "index=" << index << "（脏 scratch 改变了结果）";
    }

    // 哨兵：KB 的两个 rank 长 scratch 只写 [0, rank)，多给一个元素必须原样保留。
    std::vector<Complex> padded_overlap(entry.kb_rank + 1, sentinel);
    std::vector<Complex> padded_projected(entry.kb_rank + 1, sentinel);
    apply_hpsi(mutable_span(second), std::span<Complex>(padded_overlap.data(), entry.kb_rank),
               std::span<Complex>(padded_projected.data(), entry.kb_rank));
    EXPECT_EQ(padded_overlap[entry.kb_rank], sentinel);
    EXPECT_EQ(padded_projected[entry.kb_rank], sentinel);

    // plan 绑定的是 slab_work/stick_work 的地址：整轮调用前后地址不得变化（否则 plan 失效）。
    const Complex* slab_address = test_case.work->slab_work.data();
    const Complex* stick_address = test_case.work->stick_work.data();
    apply_hpsi(mutable_span(second), mutable_span(second_overlap), mutable_span(second_projected));
    EXPECT_EQ(test_case.work->slab_work.data(), slab_address);
    EXPECT_EQ(test_case.work->stick_work.data(), stick_address);
    for (std::size_t index = 0; index < total; ++index) {
        EXPECT_EQ(first[index], second[index]) << "index=" << index << "（重复调用不逐位可复现）";
    }
}

// --- 硬门 8：热路径零分配 + 禁 ng×ng（最大单次分配 < 一张 ng×ng 复数矩阵）--------------------
TEST(HpsiTest, NoHotPathAllocationNorDenseMaterialization) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("si_k", cd, test_case)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_k 基准文件";
    }
    const GoldenRank& entry = *test_case.entry;
    const std::size_t total = entry.coefficients.size();
    std::vector<Complex> result(total);
    std::vector<Complex> kb_overlap(entry.kb_rank);
    std::vector<Complex> kb_projected(entry.kb_rank);

    // 两个无 FFT 的算符：调用期间**一次分配都不许有**（scratch/输出全由调用方给）。KB 的 becp
    // 归约是通信（MPI 走自己的 malloc，不经 operator new），不构成热路径分配。
    {
        AllocationProbe probe;
        call_kinetic(const_span(entry.coefficients), const_span(test_case.kinetic),
                     test_case.golden.nband, mutable_span(result));
        EXPECT_EQ(probe.count(), 0U) << "hpsi_kinetic 不应分配内存";
    }
    {
        AllocationProbe probe;
        call_kb(cd, test_case, const_span(entry.coefficients), const_span(entry.projectors),
                const_span(entry.channel_coupling), test_case.golden.nband, mutable_span(result),
                mutable_span(kb_overlap), mutable_span(kb_projected));
        EXPECT_EQ(probe.count(), 0U) << "hpsi_kb 不应分配内存";
    }
    // 势项走 wave-3/02 的分布 FFT：ADR-0079（T005 int 镜像 + per-stick cursor 表 + 校验腿
    // caller-owned 工作区）落地后，逐带热路径（含调试校验）**零项目侧分配** ⇒ 直接钉零次；
    // 同时保留「最大单次分配 < 一张 ng×ng 复数矩阵」的物化检查（ADR-0023）。
    std::size_t allocations = 0;
    std::size_t bytes = 0;
    std::size_t largest = 0;
    {
        AllocationProbe probe;
        call_hpsi(cd, test_case, const_span(entry.coefficients), const_span(test_case.kinetic),
                  const_span(entry.potential_grid), const_span(entry.projectors),
                  const_span(entry.channel_coupling), test_case.golden.nband, mutable_span(result),
                  mutable_span(kb_overlap), mutable_span(kb_projected));
        allocations = probe.count();
        bytes = probe.bytes();
        largest = probe.largest();
    }
    const std::size_t dense_bytes = entry.ng * entry.ng * sizeof(Complex);
    EXPECT_EQ(allocations, 0U) << "Hψ 热路径分配了 " << allocations << " 次（" << bytes
                               << " 字节）⇒ ADR-0079 D4 全零门破";
    EXPECT_LT(largest, dense_bytes)
        << "出现了 " << largest << " 字节的单次分配（一张本地 ng×ng 复数矩阵是 " << dense_bytes
        << " 字节）⇒ 疑似物化稠密 H（ADR-0023）";
    EXPECT_LT(bytes, 8 * dense_bytes + 4096)
        << "整轮 Hψ 分配了 " << bytes << " 字节（" << allocations << " 次），远超 ng×ng 矩阵量级 "
        << dense_bytes;
}

// --- 硬门 9：空输入 / 零本地系数 / 无投影子 的退化路径安全 -----------------------------------
TEST(HpsiTest, EmptyInputsAreSafe) {
    const adm::CommunicationDomain cd;
    Case test_case;
    if (!load_case("si_gamma", cd, test_case)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_gamma 基准文件";
    }
    const GoldenRank& entry = *test_case.entry;

    // nband == 0：各 rank 同时不进集合操作（逐带集合语义的安全退出），不崩、不分配。
    {
        std::size_t allocations = 0;
        {
            AllocationProbe probe;
            adm::hpsi(cd, test_case.part, test_case.map, test_case.layout.ngrid_x,
                      test_case.layout.ngrid_y, test_case.layout.ngrid_z,
                      stick_span(test_case.layout), std::span<const Complex>{},
                      /*nband=*/0, std::span<const double>{}, std::span<const Complex>{},
                      std::span<const Complex>{}, /*kb_rank=*/0,
                      std::span<const std::span<const double>>{}, std::span<const std::size_t>{},
                      test_case.golden.volume, std::span<Complex>{}, test_case.work->slab_work,
                      test_case.work->stick_work, test_case.work->send_buf,
                      test_case.work->recv_buf, test_case.work->plans,
                      test_case.work->validate_taken, test_case.work->validate_locals,
                      test_case.work->validate_counts, std::span<Complex>{}, std::span<Complex>{},
                      std::span<Complex>{});
            allocations = probe.count();
        }
        EXPECT_EQ(allocations, 0U) << "nband == 0 时不应分配内存";
    }
    // 单带 + 无投影子（kb_rank == 0）：KB 项是 no-op，结果必须等于动能 + 势项。
    {
        const std::size_t ng = entry.ng;
        std::vector<Complex> coefficients(entry.coefficients.begin(),
                                          entry.coefficients.begin() + ng);
        std::vector<Complex> result(ng);
        std::vector<Complex> kinetic_result(ng);
        std::vector<Complex> potential_result(ng);
        call_hpsi_without_kb(cd, test_case,
                             std::span<const Complex>(coefficients.data(), coefficients.size()),
                             const_span(test_case.kinetic), const_span(entry.potential_grid), 1,
                             mutable_span(result));
        adm::hpsi_kinetic(std::span<const Complex>(coefficients.data(), coefficients.size()),
                          const_span(test_case.kinetic), 1, mutable_span(kinetic_result));
        call_potential(cd, test_case,
                       std::span<const Complex>(coefficients.data(), coefficients.size()),
                       const_span(entry.potential_grid), 1, mutable_span(potential_result));
        double largest = 0.0;
        for (std::size_t index = 0; index < ng; ++index) {
            largest = std::max(
                largest, std::abs(result[index] - kinetic_result[index] - potential_result[index]));
        }
        EXPECT_LE(largest, GOLDEN_TOL)
            << "kb_rank == 0 时 Hψ 应只含动能 + 势项，最大绝对差 " << largest;
    }
    // 注入缝退化：kb_rank == 0 时空 becp_input 是安全 no-op（不改 result）；非空输入属非法组合
    // （尺寸须等于 nband·kb_rank = 0），必须显式拒绝。
    {
        std::vector<Complex> result(entry.coefficients.begin(),
                                    entry.coefficients.begin() + entry.ng);
        const Complex before = result[0];
        adm::hpsi_kb(cd, std::span<const Complex>(entry.coefficients.data(), entry.ng), 1,
                     std::span<const Complex>{}, /*kb_rank=*/0,
                     std::span<const std::span<const double>>{}, std::span<const std::size_t>{},
                     test_case.golden.volume, mutable_span(result), std::span<Complex>{},
                     std::span<Complex>{}, std::span<const Complex>{});
        EXPECT_EQ(result[0], before) << "kb_rank == 0 时空 becp_input 应是 no-op（不改 result）";
        const std::vector<Complex> unexpected_input{Complex(1.0, 0.0)};
        EXPECT_THROW(
            adm::hpsi_kb(cd, std::span<const Complex>(entry.coefficients.data(), entry.ng), 1,
                         std::span<const Complex>{}, /*kb_rank=*/0,
                         std::span<const std::span<const double>>{},
                         std::span<const std::size_t>{}, test_case.golden.volume,
                         mutable_span(result), std::span<Complex>{}, std::span<Complex>{},
                         const_span(unexpected_input)),
            std::invalid_argument);
    }
    // hpsi 的覆盖语义：result 预先填成非零哨兵，结果仍是确定的 Hψ（调用方不必记得清零）。
    {
        const std::size_t total = entry.coefficients.size();
        std::vector<Complex> prefilled(total, Complex(123.5, -678.5));
        std::vector<Complex> clean(total);
        std::vector<Complex> kb_overlap(entry.kb_rank);
        std::vector<Complex> kb_projected(entry.kb_rank);
        call_hpsi(cd, test_case, const_span(entry.coefficients), const_span(test_case.kinetic),
                  const_span(entry.potential_grid), const_span(entry.projectors),
                  const_span(entry.channel_coupling), test_case.golden.nband,
                  mutable_span(prefilled), mutable_span(kb_overlap), mutable_span(kb_projected));
        call_hpsi(cd, test_case, const_span(entry.coefficients), const_span(test_case.kinetic),
                  const_span(entry.potential_grid), const_span(entry.projectors),
                  const_span(entry.channel_coupling), test_case.golden.nband, mutable_span(clean),
                  mutable_span(kb_overlap), mutable_span(kb_projected));
        double largest = 0.0;
        for (std::size_t index = 0; index < total; ++index) {
            largest = std::max(largest, std::abs(prefilled[index] - clean[index]));
        }
        EXPECT_EQ(largest, 0.0) << "hpsi 是覆盖语义（overwrite），不得受 result 初值影响";
    }
}

// --- 硬门 10：分布 FFT 消费正确（P>1 的本地行 == P=1 串行 golden 的对应行）-------------------
TEST(HpsiTest, DistributedRunsAgreeWithSerialGolden) {
    const adm::CommunicationDomain cd;
    if (cd.size() == 1) {
        GTEST_SKIP() << "单 rank 下没有可对照的另一份基准文件";
    }
    Case parallel;
    Case serial;
    if (!load_case("si_k", cd, parallel)) {
        GTEST_SKIP() << "缺少 P=" << cd.size() << " 的 si_k 基准文件";
    }
    ASSERT_TRUE(load_case("si_k", adm::CommunicationDomain{}, serial))
        << "缺少 P=1 的 si_k 基准文件（分布结果要按 g_index_glb 对到串行行）";
    const GoldenRank& entry = *parallel.entry;
    const GoldenRank& serial_entry = *serial.entry;

    // 串行文件的行序同样是"本地棒升序 × iz"，故按 g_index_glb 建行号反查表。
    std::vector<std::size_t> position(parallel.golden.ng_global, serial_entry.ng);
    for (std::size_t row = 0; row < serial_entry.ng; ++row) {
        position[static_cast<std::size_t>(serial_entry.g_index_glb[row])] = row;
    }

    std::vector<Complex> result(entry.coefficients.size());
    std::vector<Complex> kb_overlap(entry.kb_rank);
    std::vector<Complex> kb_projected(entry.kb_rank);
    call_hpsi(cd, parallel, const_span(entry.coefficients), const_span(parallel.kinetic),
              const_span(entry.potential_grid), const_span(entry.projectors),
              const_span(entry.channel_coupling), parallel.golden.nband, mutable_span(result),
              mutable_span(kb_overlap), mutable_span(kb_projected));

    double largest = 0.0;
    double scale = 1.0;
    for (std::size_t ib = 0; ib < parallel.golden.nband; ++ib) {
        for (std::size_t ig = 0; ig < entry.ng; ++ig) {
            const std::size_t global_row = static_cast<std::size_t>(entry.g_index_glb[ig]);
            ASSERT_LT(global_row, parallel.golden.ng_global);
            const std::size_t serial_row = position[global_row];
            ASSERT_LT(serial_row, serial_entry.ng);
            const Complex expect = serial_entry.out_hpsi[ib * serial_entry.ng + serial_row];
            largest = std::max(largest, std::abs(result[ib * entry.ng + ig] - expect));
            scale = std::max(scale, std::abs(expect));
        }
    }
    EXPECT_LE(largest, GOLDEN_TOL * scale)
        << "P=" << cd.size() << " 的本地 Hψ 行与 P=1 串行 golden 的最大绝对差 " << largest
        << "（量级 " << scale << "）⇒ 分布 FFT 的 scatter/gather 或归一化不一致";
}

// --- 结构：golden 的划分与 T005 的构建器一致（其余用例的判据以此为前提）-----------------------
TEST(HpsiTest, GoldenPartitionMatchesKernelBuilders) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : CASES) {
        Case test_case;
        if (!load_case(name, cd, test_case)) {
            continue;
        }
        EXPECT_TRUE(partition_valid(test_case.part)) << name;
        EXPECT_EQ(test_case.part.stick_owner, test_case.golden.owner)
            << name << " 棒归属与 Python 参考不一致";
        EXPECT_EQ(test_case.part.nplane_per_rank, test_case.golden.nplane)
            << name << " z-slab 切段与 Python 参考不一致";
        EXPECT_EQ(test_case.part.ns_total, test_case.golden.ns_total) << name;
        EXPECT_EQ(test_case.part.ng_local, test_case.entry->ng) << name;
        // 输出/系数缓冲区自洽：(nband, ng) 行主序。
        EXPECT_EQ(test_case.entry->coefficients.size(),
                  test_case.golden.nband * test_case.part.ng_local)
            << name;
        EXPECT_EQ(test_case.entry->out_kinetic.size(), test_case.entry->coefficients.size())
            << name;
        EXPECT_EQ(test_case.entry->out_potential.size(), test_case.entry->coefficients.size())
            << name;
        EXPECT_EQ(test_case.entry->out_kb.size(), test_case.entry->coefficients.size()) << name;
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件";
    }
}

} // namespace
