#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fftw3.h>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <memory>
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
#include "adm/pw/planewave_layout.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/potential.h"

// 任务卡 wave-3/16a-6e：势组装 FFT-sum 核（三势独立输入 → V(r)）的对照验证。
// golden = tools/gen_potential_grid_golden.py 的串行 Python 参考
// (`_assemble_potential` → V(G) → `fft_g_to_grid` → V(r))，三势输入同值落盘、C++ 侧同值回调，
// 从而隔离「组装」本身（三势各自已在 potential_test/vloc_test/xc_test 验收）。

namespace {

using Complex = std::complex<double>;
using Int = std::int32_t;

//: 对 Python 参考的判据：C++ 3-pass FFT 与 numpy pocketfft 的舍入不同 + 求和序差。
constexpr double GOLDEN_TOL = 1e-12;
//: G=0 恒等式（上游已钉 vh[0]=0，此处只剩 FFT 求和序舍入）。
constexpr double G0_TOL = 1e-13;
//: 真空判据与上游 XC 核一致（rho <= 1e-14 ⇒ vxc 精确 0）。
constexpr double VACUUM_RHO = 1e-14;
constexpr Complex POISON(1234.5, -987.25);

// --- 极简 token 读取（既有 golden 都是空白分隔键值流）-----------------------------------------
class Tokens {
public:
    explicit Tokens(const std::string& path) {
        std::ifstream stream(path);
        if (!stream) {
            return;
        }
        words_.assign(std::istream_iterator<std::string>(stream),
                      std::istream_iterator<std::string>());
        valid_ = true;
    }

    bool valid() const noexcept {
        return valid_;
    }
    bool done() const noexcept {
        return cursor_ >= words_.size();
    }
    std::string word() {
        return words_.at(cursor_++);
    }
    std::size_t size() {
        return static_cast<std::size_t>(std::stoull(word()));
    }
    int integer() {
        return std::stoi(word());
    }
    double real() {
        return std::strtod(word().c_str(), nullptr);
    }
    std::vector<std::size_t> size_list(std::size_t count) {
        std::vector<std::size_t> values(count);
        for (std::size_t& value : values) {
            value = size();
        }
        return values;
    }
    std::vector<Int> int_list(std::size_t count) {
        std::vector<Int> values(count);
        for (Int& value : values) {
            value = static_cast<Int>(integer());
        }
        return values;
    }
    std::vector<double> real_list(std::size_t count) {
        std::vector<double> values(count);
        for (double& value : values) {
            value = real();
        }
        return values;
    }
    std::vector<Complex> complex_list(std::size_t count) {
        std::vector<Complex> values(count);
        for (Complex& value : values) {
            const double real_part = real();
            const double imaginary_part = real();
            value = Complex(real_part, imaginary_part);
        }
        return values;
    }

private:
    std::vector<std::string> words_;
    std::size_t cursor_ = 0;
    bool valid_ = false;
};

struct RankGolden {
    std::size_t npt_loc = 0;
    std::size_t ng = 0;
    std::vector<Int> g_index_fft;
    std::vector<Int> g_index_grid;
    std::vector<Int> g_index_glb;
    std::vector<Int> g_miller_index;
    std::vector<Complex> vh_g;
    std::vector<Complex> vloc_g;
    std::vector<double> vxc_grid;
    std::vector<double> rho_grid;
    std::vector<Complex> vxc_only;
    std::vector<Complex> potential_g;
    std::vector<Complex> potential_grid;
};

struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
    std::vector<Int> owner;
    std::vector<std::size_t> nplane;
    std::vector<RankGolden> ranks;
};

bool load_golden(const std::string& path, Golden& golden) {
    Tokens tokens(path);
    if (!tokens.valid()) {
        return false;
    }
    RankGolden* current = nullptr;
    try {
        while (!tokens.done()) {
            const std::string key = tokens.word();
            if (key == "version" || key == "case" || key == "reference") {
                tokens.word();
            } else if (key == "ngrid") {
                golden.ngrid_x = tokens.size();
                golden.ngrid_y = tokens.size();
                golden.ngrid_z = tokens.size();
            } else if (key == "nrank") {
                golden.nrank = tokens.size();
            } else if (key == "ns_total") {
                golden.ns_total = tokens.size();
            } else if (key == "volume") {
                tokens.real();
            } else if (key == "stick_len") {
                golden.stick_len = tokens.size_list(golden.ns_total);
            } else if (key == "stick_columns") {
                golden.stick_columns = tokens.int_list(golden.ns_total * adm::STICK_COLUMN_STRIDE);
            } else if (key == "owner") {
                golden.owner = tokens.int_list(golden.ns_total);
            } else if (key == "nplane") {
                golden.nplane = tokens.size_list(golden.nrank);
            } else if (key == "rank") {
                const std::size_t index = tokens.size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "npt_loc" || key == "ng") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = tokens.size();
                (key == "npt_loc" ? current->npt_loc : current->ng) = count;
            } else if (key == "g_index_fft") {
                current->g_index_fft = tokens.int_list(tokens.size());
            } else if (key == "g_index_grid") {
                current->g_index_grid = tokens.int_list(tokens.size());
            } else if (key == "g_index_glb") {
                current->g_index_glb = tokens.int_list(tokens.size());
            } else if (key == "g_miller_index") {
                current->g_miller_index = tokens.int_list(tokens.size());
            } else if (key == "vh_g") {
                current->vh_g = tokens.complex_list(tokens.size());
            } else if (key == "vloc_g") {
                current->vloc_g = tokens.complex_list(tokens.size());
            } else if (key == "vxc_grid") {
                current->vxc_grid = tokens.real_list(tokens.size());
            } else if (key == "rho_grid") {
                current->rho_grid = tokens.real_list(tokens.size());
            } else if (key == "vxc_only") {
                current->vxc_only = tokens.complex_list(tokens.size());
            } else if (key == "potential_g") {
                current->potential_g = tokens.complex_list(tokens.size());
            } else if (key == "potential_grid") {
                current->potential_grid = tokens.complex_list(tokens.size());
            } else {
                std::fprintf(stderr, "potential_grid_test: 未知 key %s\n", key.c_str());
                return false;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "potential_grid_test: golden 解析异常 %s\n", error.what());
        return false;
    }
    if (golden.nrank == 0 || golden.ranks.size() != golden.nrank) {
        return false;
    }
    for (const RankGolden& entry : golden.ranks) {
        if (entry.g_index_fft.size() != entry.ng || entry.g_index_grid.size() != entry.ng ||
            entry.g_index_glb.size() != entry.ng || entry.g_miller_index.size() != 3 * entry.ng ||
            entry.vh_g.size() != entry.ng || entry.vloc_g.size() != entry.ng ||
            entry.vxc_only.size() != entry.ng || entry.potential_g.size() != entry.ng ||
            entry.vxc_grid.size() != entry.npt_loc || entry.rho_grid.size() != entry.npt_loc ||
            entry.potential_grid.size() != entry.npt_loc) {
            return false;
        }
    }
    return true;
}

struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;
    std::vector<Int> stick_columns;
};

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

struct Workspace {
    Workspace(const Layout& layout, const adm::FftGridRankPartition& part)
        : slab_work(part.nplane_local * plane_size(layout)),
          stick_work(part.ns_local * layout.ngrid_z),
          send_buf(adm::fft_transpose_scratch_count(part, layout.ngrid_z)),
          recv_buf(adm::fft_transpose_scratch_count(part, layout.ngrid_z)),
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

// ADR-0079 D3：C++ 校验函数收 caller-owned 工作区；测试侧临时分配。
bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool kernel_valid(const adm::FftGridRankPartition& part, const adm::PlanewaveParallelMapping& map,
                  std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_kernel_valid(part, map, ngrid_x, ngrid_y, ngrid_z, ns_counted);
}

//: 密度 fullmesh 布局 + T003 映射 + FFT plans 的 setup（按本 rank 构建并与 golden 对表）。
struct Case {
    Golden golden;
    Layout layout;
    adm::FftGridRankPartition part;
    adm::PlanewaveParallelMapping map;
    std::unique_ptr<Workspace> work;
};

std::string golden_path(const char* name, std::size_t nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/potential_grid/" + name + "_p" +
           std::to_string(nrank) + ".txt";
}

bool prepare(const char* name, const adm::CommunicationDomain& cd, Case& setup) {
    if (!load_golden(golden_path(name, static_cast<std::size_t>(cd.size())), setup.golden)) {
        return false;
    }
    const Golden& golden = setup.golden;
    if (golden.nrank != static_cast<std::size_t>(cd.size())) {
        return false;
    }
    setup.layout.ngrid_x = golden.ngrid_x;
    setup.layout.ngrid_y = golden.ngrid_y;
    setup.layout.ngrid_z = golden.ngrid_z;
    setup.layout.stick_len = golden.stick_len;
    setup.layout.stick_columns = golden.stick_columns;
    setup.part = adm::build_fft_partition_balanced(
        setup.layout.stick_len, setup.layout.ngrid_z, golden.nrank,
        static_cast<std::size_t>(cd.rank()));
    if (!partition_valid(setup.part) || setup.part.stick_owner != golden.owner ||
        setup.part.nplane_per_rank != golden.nplane) {
        return false;
    }
    const RankGolden& entry = golden.ranks[static_cast<std::size_t>(cd.rank())];
    if (entry.npt_loc != setup.part.nplane_local * plane_size(setup.layout) ||
        entry.ng != setup.part.ng_local) {
        return false;
    }
    std::vector<Int> local_glb(entry.ng);
    std::vector<Int> local_miller(3 * entry.ng);
    std::vector<Int> local_fft(entry.ng);
    std::vector<Int> local_grid(entry.ng);
    const std::array<std::size_t, 3> ngrid{setup.layout.ngrid_x, setup.layout.ngrid_y,
                                           setup.layout.ngrid_z};
    std::size_t ng_local = 0;
    if (!adm::calc_full_grid_mapping(setup.part, ngrid, local_glb, local_miller, local_fft,
                                     local_grid, ng_local) ||
        ng_local != entry.ng || local_glb != entry.g_index_glb || local_miller != entry.g_miller_index ||
        local_fft != entry.g_index_fft || local_grid != entry.g_index_grid) {
        return false;
    }
    setup.map = adm::PlanewaveParallelMapping{};
    setup.map.nk = 1;
    setup.map.ngmax = ng_local;
    setup.map.ng_per_k.assign(1, ng_local);
    if (ng_local > 0) {
        setup.map.g_miller_index = local_miller;
        setup.map.g_index_glb = local_glb;
        setup.map.g_index_fft = local_fft;
        setup.map.g_index_grid = local_grid;
    }
    if (!kernel_valid(setup.part, setup.map, setup.layout.ngrid_x, setup.layout.ngrid_y,
                      setup.layout.ngrid_z)) {
        return false;
    }
    setup.work = std::make_unique<Workspace>(setup.layout, setup.part);
    return true;
}

void call_assembler(const adm::CommunicationDomain& cd, Case& setup,
                    std::span<const Complex> vh_g, std::span<const double> vxc_grid,
                    std::span<const Complex> vloc_g, std::span<Complex> potential_grid,
                    std::span<Complex> vxc_complex, std::span<Complex> vxc_g) {
    adm::calc_potential_grid(cd, setup.part, setup.map, setup.layout.ngrid_x, setup.layout.ngrid_y,
                             setup.layout.ngrid_z, setup.layout.stick_columns, vh_g, vxc_grid,
                             vloc_g, potential_grid, vxc_complex, vxc_g, setup.work->slab_work,
                             setup.work->stick_work, setup.work->send_buf, setup.work->recv_buf,
                             setup.work->plans, setup.work->validate_taken,
                             setup.work->validate_locals, setup.work->validate_counts);
}

//: 复数场相对判据：max|差| / max(1, max|期望|)；largest 回传绝对最大差（不粉饰成逐位）。
double complex_difference(std::span<const Complex> actual, std::span<const Complex> expect,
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

bool all_finite(std::span<const Complex> values) {
    for (const Complex value : values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            return false;
        }
    }
    return true;
}

// ================================ 测试门 ====================================================

// 门 1：组装 V(r) 对独立 Python golden（三势独立输入 → V(G) → V(r)），含中间 V(G) 对照。
TEST(PotentialGridTest, AssembleMatchesGolden) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    for (const char* name : {"si_diamond", "h_cubic"}) {
        Case setup;
        ASSERT_TRUE(prepare(name, cd, setup)) << name << "（P=" << nrank << "）";
        const RankGolden& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
        std::vector<Complex> potential_grid(entry.npt_loc, Complex{});
        std::vector<Complex> vxc_complex(entry.npt_loc, Complex{});
        std::vector<Complex> vxc_g(entry.ng, Complex{});
        call_assembler(cd, setup, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
                       std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
                       std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
                       std::span<Complex>(potential_grid.data(), potential_grid.size()),
                       std::span<Complex>(vxc_complex.data(), vxc_complex.size()),
                       std::span<Complex>(vxc_g.data(), vxc_g.size()));

        EXPECT_TRUE(all_finite(std::span<const Complex>(potential_grid.data(), potential_grid.size())))
            << name;
        double largest_grid = 0.0;
        const double grid_difference = complex_difference(
            std::span<const Complex>(potential_grid.data(), potential_grid.size()),
            std::span<const Complex>(entry.potential_grid.data(), entry.potential_grid.size()),
            largest_grid);
        EXPECT_LE(grid_difference, GOLDEN_TOL)
            << name << "（P=" << nrank << "）V(r) 对 golden 相对差 " << grid_difference
            << "，最大绝对差 " << largest_grid;
        double largest_g = 0.0;
        const double g_difference = complex_difference(
            std::span<const Complex>(vxc_g.data(), vxc_g.size()),
            std::span<const Complex>(entry.potential_g.data(), entry.potential_g.size()),
            largest_g);
        EXPECT_LE(g_difference, GOLDEN_TOL)
            << name << "（P=" << nrank << "）V(G) 对 golden 相对差 " << g_difference
            << "，最大绝对差 " << largest_g;
        // 只用合法方式记录实测值（便于卡片归档）。
        char grid_text[32] = {};
        char space_text[32] = {};
        std::snprintf(grid_text, sizeof(grid_text), "%.3e", grid_difference);
        std::snprintf(space_text, sizeof(space_text), "%.3e", g_difference);
        RecordProperty(std::string(name) + "_vr_rel", std::string(grid_text));
        RecordProperty(std::string(name) + "_vg_rel", std::string(space_text));
    }
}

// 门 3：零棒/零行 rank 的集合语义（棒数 < rank 数 → 有 rank 一根棒都没有，ng==0），
// 两次 FFT alltoallv 所有 rank 一起进、无死锁，全局 V(r) 仍对 golden。
TEST(PotentialGridTest, ZeroStickZeroRowRanks) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    for (const char* name : {"sparse_grid", "si_diamond"}) {
        Case setup;
        ASSERT_TRUE(prepare(name, cd, setup)) << name << "（P=" << nrank << "）";
        const RankGolden& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
        const std::size_t local_zero = entry.ng == 0 ? 1U : 0U;
        std::size_t global_zero = 0;
        adm::allreduce(cd, &local_zero, &global_zero, 1);
        if (nrank > setup.golden.ns_total) {
            EXPECT_GT(global_zero, 0U)
                << name << "（P=" << nrank << "）棒数 " << setup.golden.ns_total
                << " < rank 数，必须有零棒/零行 rank";
        }

        std::vector<Complex> potential_grid(entry.npt_loc, Complex{});
        std::vector<Complex> vxc_complex(entry.npt_loc, Complex{});
        std::vector<Complex> vxc_g(entry.ng, Complex{});
        call_assembler(cd, setup, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
                       std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
                       std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
                       std::span<Complex>(potential_grid.data(), potential_grid.size()),
                       std::span<Complex>(vxc_complex.data(), vxc_complex.size()),
                       std::span<Complex>(vxc_g.data(), vxc_g.size()));
        double largest = 0.0;
        const double difference = complex_difference(
            std::span<const Complex>(potential_grid.data(), potential_grid.size()),
            std::span<const Complex>(entry.potential_grid.data(), entry.potential_grid.size()),
            largest);
        EXPECT_LE(difference, GOLDEN_TOL)
            << name << "（P=" << nrank << "）零棒/零行 rank 的 V(r) 与 golden 不一致（最大绝对差 "
            << largest << "）";
        if (entry.ng == 0) {
            // 零棒 rank 仍收到其它 rank 的棒经转置送来的贡献：V(r) 必须非零且有限。
            EXPECT_TRUE(
                all_finite(std::span<const Complex>(potential_grid.data(), potential_grid.size())));
            double magnitude = 0.0;
            for (const Complex value : potential_grid) {
                magnitude = std::max(magnitude, std::abs(value));
            }
            EXPECT_GT(magnitude, 0.0) << "零棒 rank 的 V(r) 不应全零（集合通信必须到达）";
        }
    }
}

// 门 4：G=0 与真空（vh[0]=0 ⇒ V(G)[0]=vxc(G)[0]+vloc(G)[0]；真空 vxc 贡献精确 0）。
TEST(PotentialGridTest, G0AndVacuum) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    std::size_t global_vacuum = 0;
    for (const char* name : {"si_diamond", "h_cubic"}) {
        Case setup;
        ASSERT_TRUE(prepare(name, cd, setup)) << name << "（P=" << nrank << "）";
        const RankGolden& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
        std::vector<Complex> potential_grid(entry.npt_loc, Complex{});
        std::vector<Complex> vxc_complex(entry.npt_loc, Complex{});
        std::vector<Complex> vxc_g(entry.ng, Complex{});
        call_assembler(cd, setup, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
                       std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
                       std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
                       std::span<Complex>(potential_grid.data(), potential_grid.size()),
                       std::span<Complex>(vxc_complex.data(), vxc_complex.size()),
                       std::span<Complex>(vxc_g.data(), vxc_g.size()));

        // 真空：ρ <= 1e-14 的格点 vxc 精确 0（上游 XC 核掩码），该点 vxc 贡献为 0。
        std::size_t local_vacuum = 0;
        for (std::size_t index = 0; index < entry.npt_loc; ++index) {
            if (entry.rho_grid[index] <= VACUUM_RHO) {
                ++local_vacuum;
                EXPECT_EQ(entry.vxc_grid[index], 0.0)
                    << name << " 真空格点 " << index << " 的 vxc_grid 必须精确 0";
            }
        }
        std::size_t local_count = local_vacuum;
        std::size_t global_count = 0;
        adm::allreduce(cd, &local_count, &global_count, 1);
        global_vacuum += global_count;

        // G=0：vh[0] 精确 0（calc_vhartree 中性化），vloc[0] 有限常数保留。
        for (std::size_t row = 0; row < entry.ng; ++row) {
            if (entry.g_index_glb[row] != 0) {
                continue;
            }
            EXPECT_EQ(entry.vh_g[row], Complex(0.0, 0.0)) << name << " vh(G=0) 必须精确为 0";
            EXPECT_TRUE(std::isfinite(entry.vloc_g[row].real())) << name;
            EXPECT_NE(entry.vloc_g[row], Complex(0.0, 0.0)) << name << " vloc(G=0) 必须有限非零";
            // V(G)[0] = vh[0] + vxc(G)[0] + vloc[0] = vxc_only[0] + vloc[0]。
            const Complex expect = entry.vxc_only[row] + entry.vloc_g[row];
            EXPECT_LE(std::abs(vxc_g[row] - expect), G0_TOL)
                << name << "（P=" << nrank << "）V(G=0)=" << vxc_g[row] << " 期望 " << expect;
        }
    }
    EXPECT_GT(global_vacuum, 0U) << "用例必须含真空格点（否则 T4 的真空锚点无意义）";
}

// 门 5：毒化 scratch 尾哨兵不被越界写；毒化过的 scratch 不影响结果（同输入覆盖）。
TEST(PotentialGridTest, PoisonScratchTail) {
    const adm::CommunicationDomain cd;
    Case setup;
    ASSERT_TRUE(prepare("h_cubic", cd, setup));
    const RankGolden& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];

    // 干净运行作为基准。
    std::vector<Complex> clean_grid(entry.npt_loc, Complex{});
    std::vector<Complex> clean_complex(entry.npt_loc, Complex{});
    std::vector<Complex> clean_g(entry.ng, Complex{});
    call_assembler(cd, setup, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
                   std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
                   std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
                   std::span<Complex>(clean_grid.data(), clean_grid.size()),
                   std::span<Complex>(clean_complex.data(), clean_complex.size()),
                   std::span<Complex>(clean_g.data(), clean_g.size()));

    // 毒化 scratch 初值，再跑一次：输出必须与干净运行完全一致（scratch 全被覆盖）。
    std::fill(clean_complex.begin(), clean_complex.end(), POISON);
    std::fill(clean_g.begin(), clean_g.end(), POISON);
    std::fill_n(setup.work->slab_work.data(), setup.work->slab_work.size(), POISON);
    std::fill_n(setup.work->stick_work.data(), setup.work->stick_work.size(), POISON);
    std::vector<Complex> after_grid(entry.npt_loc, Complex{});
    call_assembler(cd, setup, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
                   std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
                   std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
                   std::span<Complex>(after_grid.data(), after_grid.size()),
                   std::span<Complex>(clean_complex.data(), clean_complex.size()),
                   std::span<Complex>(clean_g.data(), clean_g.size()));
    for (std::size_t index = 0; index < entry.npt_loc; ++index) {
        EXPECT_EQ(after_grid[index], clean_grid[index])
            << "毒化 scratch 影响了 V(r)（同输入同内核须完全覆盖）index=" << index;
    }

    // 尾哨兵：三个输出/scratch 只写契约长度。
    adm::Buffer<Complex> guarded_grid(entry.npt_loc + 1);
    adm::Buffer<Complex> guarded_complex(entry.npt_loc + 1);
    adm::Buffer<Complex> guarded_g(entry.ng + 1);
    std::fill_n(guarded_grid.data(), guarded_grid.size(), POISON);
    std::fill_n(guarded_complex.data(), guarded_complex.size(), POISON);
    std::fill_n(guarded_g.data(), guarded_g.size(), POISON);
    adm::calc_potential_grid(
        cd, setup.part, setup.map, setup.layout.ngrid_x, setup.layout.ngrid_y, setup.layout.ngrid_z,
        setup.layout.stick_columns, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
        std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
        std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
        std::span<Complex>(guarded_grid.data(), entry.npt_loc),
        std::span<Complex>(guarded_complex.data(), entry.npt_loc),
        std::span<Complex>(guarded_g.data(), entry.ng), setup.work->slab_work,
        setup.work->stick_work, setup.work->send_buf, setup.work->recv_buf, setup.work->plans,
        setup.work->validate_taken, setup.work->validate_locals, setup.work->validate_counts);
    EXPECT_EQ(guarded_grid.data()[entry.npt_loc], POISON) << "potential_grid 尾哨兵被越界写";
    EXPECT_EQ(guarded_complex.data()[entry.npt_loc], POISON) << "vxc_complex 尾哨兵被越界写";
    EXPECT_EQ(guarded_g.data()[entry.ng], POISON) << "vxc_g 尾哨兵被越界写";

    // FFT scratch 的长度在 make_fft_plans 里被精确断言（slab = nplane_local·nx·ny、
    // stick = ns_local·nz），故工作缓冲**不可能**多带尾哨兵；这里毒化整块 scratch 再跑，
    // 结果仍与干净运行逐位一致，证明内核只覆盖契约范围内的全部元素（无残留读取）。
}

// 门 6：空本地球（ng==0）的退化输入安全（空 elementwise 循环 + FFT 集合照常进）。
// 注：npt_loc==0 在合法 T005 划分下不可达（要求每 rank 至少一个 z 平面），故只覆盖 ng==0。
TEST(PotentialGridTest, EmptySlab) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    Case setup;
    ASSERT_TRUE(prepare("sparse_grid", cd, setup)) << "（P=" << nrank << "）";
    const RankGolden& entry = setup.golden.ranks[static_cast<std::size_t>(cd.rank())];
    EXPECT_GT(entry.npt_loc, 0U) << "合法划分保证每 rank 至少一个 z 平面（npt_loc > 0）";

    std::vector<Complex> potential_grid(entry.npt_loc, Complex{});
    std::vector<Complex> vxc_complex(entry.npt_loc, Complex{});
    std::vector<Complex> vxc_g(entry.ng, Complex{});
    // 空球 rank（ng==0）传空输入：elementwise 循环空转，两次 FFT 仍各 rank 一起进。
    call_assembler(cd, setup, std::span<const Complex>(entry.vh_g.data(), entry.vh_g.size()),
                   std::span<const double>(entry.vxc_grid.data(), entry.vxc_grid.size()),
                   std::span<const Complex>(entry.vloc_g.data(), entry.vloc_g.size()),
                   std::span<Complex>(potential_grid.data(), potential_grid.size()),
                   std::span<Complex>(vxc_complex.data(), vxc_complex.size()),
                   std::span<Complex>(vxc_g.data(), vxc_g.size()));
    EXPECT_TRUE(all_finite(std::span<const Complex>(potential_grid.data(), potential_grid.size())));
    double largest = 0.0;
    EXPECT_LE(complex_difference(
                  std::span<const Complex>(potential_grid.data(), potential_grid.size()),
                  std::span<const Complex>(entry.potential_grid.data(), entry.potential_grid.size()),
                  largest),
              GOLDEN_TOL)
        << "空球 rank 的 V(r) 与 golden 不一致（最大绝对差 " << largest << "）";
}

} // namespace
