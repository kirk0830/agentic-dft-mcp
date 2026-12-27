#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/scf/ewald.h"
#include "adm/scf/forces.h"
#include "adm/scf/kb.h"

#include "allocation_probe.h"
#include "kb_projection_support.h"
#include "tolerance_mode.h"

// C++ 总 Hellmann-Feynman 力装配（wave-3/16a-5）：镜像 Python `adm.scf.forces.calc_forces`，
// Heavy（内部两次正向 FFT）。硬门：
//  1. 与 Python 参考（**完整 FFT 网格**、同一装配序 local→KB→Ewald→nlcc；
//     tools/gen_forces_assembly_golden.py 直接调用未修改的 Python `calc_forces`）对照：Si /
//     **真实全 H.LDA（l=[0,0,1]，每原子 rank 5）** / 三斜三原子 / 单原子原点 / 合成 2 物种
//     scatter / 偶数网格 Nyquist / 1×1×5 零本地 G 行，P = 1/2/4。
//  2. 分项分解（公共 API 可观测）：把某一分项的 form factor 清零 / 清空 / charges 清零后，
//     "全量 − 缺项" 必须等于该分项的 Python 值 —— "漏一项 / Ewald 逐物种放大 / 归一化错" 的
//     实质指纹。
//  3. 冻结场 FD 北极星：C++ 总力 vs 冻结场 E_total 中心差分，纯 h² ratio ∈ [3.5, 4.5]。
//  4. 抗变异（相对 1e-3×scale）：unsigned 三元组 / **正 Nyquist 约定（偶数网格）** /
//     **球内截断**（全网格行才与参考一致）/ 物种 mask 串位 / Ewald 放大 nspecies /
//     单物种 list-of-1 误当 species-0。
//  5. 多投影子 rank（共享 kb_column_rank=5/原子）、NLCC presence（复制的逐物种标志，
//     区分"无芯物种"与"本 rank 零本地 G 行"；后者仍须进同一批集合通信）、KB 球行逐 k
//     跨 rank 无重复无遗漏分片（零本地 KB 行 rank 同样进归约）。
//  6. 守卫 / 退化：缺 species_index、有芯缺 vxc、形状/数值错 → 状态码；空 k 不崩。
//  7. 零热路径分配（差分探针：装配 vs 两次直接 FFT）+ scratch 脏值复用逐位一致 +
//     输出/场缓冲尾部哨兵 + 划分不变量（Σ ng0 = npt，不按 rank 复制）+ 真实 T003 padding
//     （ngmax > ng_per_k[0]，只写/只读 active 行）。
//
// G 序：golden 行序 = Python 展平序（末轴最快）；本 rank 行序由 T005 划分决定，两侧按
// **raw 网格下标**互查（golden↔local 重排无歧义），g_miller_index 存 signed centered 三元组
// （偶数网格 Nyquist 取负），g_cart 的符号约定由 golden 力比对把关。

namespace {

using Complex = std::complex<double>;

//: 与 golden 的 house-norm 容差（Hartree/Bohr）：allowance = tol·max(1, max|F|)，按被判定力
//: 的量级归一（旧版是裸绝对 1e-11，跨求和序/平台对 O(10) 力不够稳）。旧版绝对实测
//: P=1 ~4e-15、P=4 ~2e-14；force_total 最大 4.337e1。
//: 本机 GCC14 实测（serial + _mpi2/_mpi4，全部 golden 判据逐处取最坏）：归一后最大偏差
//:   5.88e-15（serial 5.88e-15 / mpi2 5.88e-15 / mpi4 5.88e-15，出现在小 |F| 用例）。
//: serial 档求和序写死 ⇒ 选定 1e-12，裕度 1.7e2×。
//: MPI 档须吸收 src/scf/forces.cpp:104 的 allreduce 归约树重排：≤21 个 double、树深 ≤3，
//:   重排残差 ≲ 3·eps·max|F| ≈ 2.9e-14（绝对）⇒ 归一 ≲ 6.7e-16，叠在 golden 噪声上
//:   不可分离（实测 MPI 与 serial 同为 5.88e-15）⇒ 选定 1e-11，裕度 1.7e3×。
//: 接卡 A 分档机制（ADR-0050 A1.1②）；三工具链矩阵由 CI 验证，红则按实测回填。
constexpr double GOLDEN_SERIAL_TOL = 1e-12;
constexpr double GOLDEN_MPI_TOL = 1e-11;
//: 抗变异/指纹判据一律相对该量的量级（实测真错都 ≫ 1e-3）。
constexpr double MUTATION_RELATIVE_GAP = 1e-3;
//: 冻结场 FD 的纯 h² 判据与上界。
constexpr double FD_RATIO_LOW = 3.5;
constexpr double FD_RATIO_HIGH = 4.5;
constexpr double FD_STEP_COARSE = 2.0e-3;
constexpr double FD_STEP_TIGHT = 1.0e-3;
constexpr double FD_COARSE_TOL = 1e-2;
constexpr double DIRTY_SCRATCH_VALUE = 1.0e300;
constexpr double SENTINEL = -12345.5;

#ifndef ADM_TEST_DATA_DIR
#define ADM_TEST_DATA_DIR "tests/data"
#endif

const adm::CommunicationDomain& world() {
    static const adm::CommunicationDomain DOMAIN;
    return DOMAIN;
}

double largest_magnitude(std::span<const double> values) {
    double largest = 0.0;
    for (const double value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

//: max |actual − reference|（等长；不等长返回无穷）。
double max_deviation(std::span<const double> actual, std::span<const double> reference) {
    if (actual.size() != reference.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double largest = 0.0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        largest = std::max(largest, std::abs(actual[index] - reference[index]));
    }
    return largest;
}

std::vector<double> difference_of(std::span<const double> left, std::span<const double> right) {
    std::vector<double> result(left.size());
    for (std::size_t index = 0; index < left.size(); ++index) {
        result[index] = left[index] - right[index];
    }
    return result;
}
// =================================================================================
// golden 数据（generator 自带全部输入 + Python 分项/总力）
// =================================================================================
struct SpeciesBlock {
    std::vector<Complex> vloc;
    std::vector<Complex> core; // 空 = 无 NLCC（sentinel）
    std::vector<int> angular;
    std::vector<double> dij;
    std::vector<double> mesh_r;
    std::vector<double> mesh_rab;
    std::vector<double> beta_radial;
};

struct KBlock {
    std::vector<double> gk;
    std::vector<Complex> wfc;
    std::vector<double> occupations;
    double weight = 0.0;
};

struct ForcesCase {
    std::string name;
    std::size_t natom = 0;
    std::size_t nspecies = 0;
    double volume = 0.0;
    double cutoff_kinetic = 0.0;
    double cutoff_rho_hartree = 0.0;
    std::array<double, 9> cell{};
    std::vector<double> positions;
    std::vector<double> charges;
    std::vector<std::int32_t> species_index;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t npt = 0;
    std::vector<std::int64_t> triples;
    std::vector<double> g_cart;
    std::vector<Complex> density_g;
    std::vector<Complex> vxc_g;
    std::vector<double> rho_grid;
    std::vector<double> vxc_grid;
    std::vector<SpeciesBlock> species;
    std::vector<KBlock> kpoints;
    std::vector<double> force_local;
    std::vector<double> force_nonlocal;
    std::vector<double> force_ewald;
    std::vector<double> force_nlcc;
    std::vector<double> force_total;

    std::size_t ng() const {
        return triples.size() / 3;
    }
};

std::vector<double> read_doubles(std::istringstream& stream) {
    std::size_t count = 0;
    stream >> count;
    std::vector<double> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        stream >> values[index];
    }
    return values;
}

std::vector<Complex> read_complex(std::istringstream& stream) {
    const std::vector<double> flat = read_doubles(stream);
    std::vector<Complex> values(flat.size() / 2);
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = Complex(flat[2 * index], flat[2 * index + 1]);
    }
    return values;
}

std::vector<std::int64_t> read_integers(std::istringstream& stream) {
    std::size_t count = 0;
    stream >> count;
    std::vector<std::int64_t> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        stream >> values[index];
    }
    return values;
}

ForcesCase load_case(const std::string& name) {
    const std::string path = std::string(ADM_TEST_DATA_DIR) + "/forces_assembly/" + name + ".txt";
    std::ifstream stream(path);
    EXPECT_TRUE(stream.good()) << "missing golden " << path;
    ForcesCase parsed;
    std::string line;
    std::size_t species_row = 0;
    while (std::getline(stream, line)) {
        std::istringstream tokens(line);
        std::string key;
        tokens >> key;
        if (key.empty()) {
            continue;
        }
        if (key == "case") {
            tokens >> parsed.name;
        } else if (key == "natom") {
            tokens >> parsed.natom;
        } else if (key == "nspecies") {
            tokens >> parsed.nspecies;
        } else if (key == "volume") {
            tokens >> parsed.volume;
        } else if (key == "cutoff_kinetic") {
            tokens >> parsed.cutoff_kinetic;
        } else if (key == "cutoff_rho_hartree") {
            tokens >> parsed.cutoff_rho_hartree;
        } else if (key == "cell") {
            std::size_t count = 0;
            tokens >> count;
            for (std::size_t index = 0; index < 9 && index < count; ++index) {
                tokens >> parsed.cell[index];
            }
        } else if (key == "positions") {
            parsed.positions = read_doubles(tokens);
        } else if (key == "charges") {
            parsed.charges = read_doubles(tokens);
        } else if (key == "species_index") {
            const std::vector<std::int64_t> values = read_integers(tokens);
            parsed.species_index.assign(values.begin(), values.end());
        } else if (key == "grid") {
            tokens >> parsed.ngrid_x >> parsed.ngrid_y >> parsed.ngrid_z;
        } else if (key == "npt") {
            tokens >> parsed.npt;
        } else if (key == "mesh_triples") {
            parsed.triples = read_integers(tokens);
        } else if (key == "g_cart") {
            parsed.g_cart = read_doubles(tokens);
        } else if (key == "density_g") {
            parsed.density_g = read_complex(tokens);
        } else if (key == "vxc_g") {
            parsed.vxc_g = read_complex(tokens);
        } else if (key == "rho_val_grid") {
            parsed.rho_grid = read_doubles(tokens);
        } else if (key == "vxc_grid") {
            parsed.vxc_grid = read_doubles(tokens);
        } else if (key == "species") {
            std::size_t kappa = 0;
            std::size_t projectors = 0;
            std::size_t radial_grid_size = 0;
            tokens >> kappa >> projectors >> radial_grid_size;
            parsed.species.emplace_back();
            species_row = parsed.species.size() - 1;
        } else if (key == "vloc") {
            parsed.species[species_row].vloc = read_complex(tokens);
        } else if (key == "core") {
            parsed.species[species_row].core = read_complex(tokens);
        } else if (key == "angular") {
            const std::vector<std::int64_t> values = read_integers(tokens);
            parsed.species[species_row].angular.assign(values.begin(), values.end());
        } else if (key == "dij") {
            parsed.species[species_row].dij = read_doubles(tokens);
        } else if (key == "mesh_r") {
            parsed.species[species_row].mesh_r = read_doubles(tokens);
        } else if (key == "mesh_rab") {
            parsed.species[species_row].mesh_rab = read_doubles(tokens);
        } else if (key == "beta_radial") {
            parsed.species[species_row].beta_radial = read_doubles(tokens);
        } else if (key == "kpoints") {
            std::size_t count = 0;
            tokens >> count;
        } else if (key == "k") {
            std::size_t ik = 0;
            std::size_t ng = 0;
            std::size_t nband = 0;
            tokens >> ik >> ng >> nband;
            parsed.kpoints.emplace_back();
        } else if (key == "gk") {
            parsed.kpoints.back().gk = read_doubles(tokens);
        } else if (key == "wfc") {
            parsed.kpoints.back().wfc = read_complex(tokens);
        } else if (key == "occupations") {
            parsed.kpoints.back().occupations = read_doubles(tokens);
        } else if (key == "kweight") {
            tokens >> parsed.kpoints.back().weight;
        } else if (key == "force_local") {
            parsed.force_local = read_doubles(tokens);
        } else if (key == "force_nonlocal") {
            parsed.force_nonlocal = read_doubles(tokens);
        } else if (key == "force_ewald") {
            parsed.force_ewald = read_doubles(tokens);
        } else if (key == "force_nlcc") {
            parsed.force_nlcc = read_doubles(tokens);
        } else if (key == "force_total") {
            parsed.force_total = read_doubles(tokens);
        }
    }
    return parsed;
}

// =================================================================================
// 几何 / 划分 / T003 map（调用方 setup 的测试侧装配）
// =================================================================================
struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::vector<std::size_t> stick_len;
    std::vector<std::int32_t> stick_columns; // (ix, iy) 对，全局棒号升序
};

std::array<double, 9> reciprocal_of(const std::array<double, 9>& cell) {
    const auto at = [&cell](std::size_t row, std::size_t column) { return cell[row * 3 + column]; };
    const double determinant = at(0, 0) * (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1)) -
                               at(0, 1) * (at(1, 0) * at(2, 2) - at(1, 2) * at(2, 0)) +
                               at(0, 2) * (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0));
    const double scale = 1.0 / determinant;
    std::array<double, 9> inverse{};
    inverse[0] = (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1)) * scale;
    inverse[1] = (at(0, 2) * at(2, 1) - at(0, 1) * at(2, 2)) * scale;
    inverse[2] = (at(0, 1) * at(1, 2) - at(0, 2) * at(1, 1)) * scale;
    inverse[3] = (at(1, 2) * at(2, 0) - at(1, 0) * at(2, 2)) * scale;
    inverse[4] = (at(0, 0) * at(2, 2) - at(0, 2) * at(2, 0)) * scale;
    inverse[5] = (at(0, 2) * at(1, 0) - at(0, 0) * at(1, 2)) * scale;
    inverse[6] = (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0)) * scale;
    inverse[7] = (at(0, 1) * at(2, 0) - at(0, 0) * at(2, 1)) * scale;
    inverse[8] = (at(0, 0) * at(1, 1) - at(0, 1) * at(1, 0)) * scale;
    std::array<double, 9> reciprocal{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            reciprocal[row * 3 + column] = 2.0 * std::numbers::pi * inverse[column * 3 + row];
        }
    }
    return reciprocal;
}

std::int64_t grid_index_of_signed(std::int64_t signed_index, std::int64_t count) {
    const std::int64_t grid_index = signed_index % count;
    return grid_index < 0 ? grid_index + count : grid_index;
}

//: 连续无重叠分片的左端点（KB G 行按 rank 切：Σ count = ng；重复 ⇒ overlap/gradient 各 ×P，
//: 二次型力 ×P²）。
std::size_t slice_start(std::size_t total, std::size_t rank, std::size_t size) {
    return total * rank / size;
}

//: **全部** nx·ny 根棒（不只球内列），每根长 nz；表序 = 全局棒号 ix·ny+iy 严格升序。
Layout make_layout(const ForcesCase& problem) {
    Layout layout;
    layout.ngrid_x = problem.ngrid_x;
    layout.ngrid_y = problem.ngrid_y;
    layout.ngrid_z = problem.ngrid_z;
    for (std::size_t column_x = 0; column_x < layout.ngrid_x; ++column_x) {
        for (std::size_t column_y = 0; column_y < layout.ngrid_y; ++column_y) {
            layout.stick_columns.push_back(static_cast<std::int32_t>(column_x));
            layout.stick_columns.push_back(static_cast<std::int32_t>(column_y));
            layout.stick_len.push_back(layout.ngrid_z);
        }
    }
    return layout;
}

//: slab 单平面内线性偏移（x 最快 ⇒ iy*ngrid_x + ix）；与 fft 转置层同一公式。
std::size_t column_offset(const Layout& layout, std::size_t istick) {
    const auto column_x = static_cast<std::size_t>(layout.stick_columns[istick * 2]);
    const auto column_y = static_cast<std::size_t>(layout.stick_columns[istick * 2 + 1]);
    return column_y * layout.ngrid_x + column_x;
}

//: 带符号 FFT 频率下标；**偶数网格 Nyquist 取负**（numpy fftfreq 约定）。
std::int64_t signed_frequency(std::int64_t grid_index, std::int64_t count) {
    return grid_index <= (count - 1) / 2 ? grid_index : grid_index - count;
}

//: 抗变异：偶数网格把 Nyquist（n/2）留在正侧（与 numpy 参考错位一格）。
std::int64_t positive_nyquist_frequency(std::int64_t grid_index, std::int64_t count) {
    return grid_index <= count / 2 ? grid_index : grid_index - count;
}

struct TripleKey {
    std::int64_t first;
    std::int64_t second;
    std::int64_t third;
    bool operator<(const TripleKey& other) const {
        if (first != other.first) {
            return first < other.first;
        }
        if (second != other.second) {
            return second < other.second;
        }
        return third < other.third;
    }
};

struct Options {
    bool zero_vloc = false;
    bool zero_core = false;
    bool empty_beta = false;
    bool zero_charges = false;
    bool unsigned_triples = false;
    bool positive_nyquist = false;
    bool sphere_rows_only = false;
    bool no_kpoints = false;
    bool empty_vxc_slab = false;
    std::size_t field_scratch_padding = 0;
    //: 真实 T003 padding：尾部 map_padding 根本地行仍留在 map 里但不算 active（ngmax > ng0）。
    std::size_t map_padding = 0;
    //: 对照：把同样多的尾部行从 map 中删掉（ngmax == ng0），active 行完全相同。
    bool map_drop_padding = false;
    //: 抗回归：把整球 G 行压到 rank 0，使其余 rank 的 KB 本地行为零。
    bool kb_rows_one_rank = false;
    //: 负面对照（旧 fixture 的错）：整球复制到每个 rank ⇒ overlap/gradient 各 ×P、力 ×P²。
    bool kb_rows_replicated = false;
    double volume_scale = 1.0;
    int force_result_shortfall = 0;
    int force_buffer_padding = 0;
    std::vector<std::int32_t> species_override; // 空 = golden
    std::vector<std::size_t> vloc_species;      // 空 = 恒等（每物种自己的 vloc）
    std::vector<std::size_t> core_species; // 空 = 恒等；长度 1 = core 单袋（覆盖全原子）
    std::vector<std::size_t> kb_species; // 空 = 恒等；长度 1 = KB 单袋（覆盖全原子）
    bool empty_species_index = false;    // species_index 完全不给
    bool clear_core_outer = false;       // core outer 与 presence 都为空 = 全无芯
    int presence_shortfall = 0;          // presence 尾部截断（长度不符反例）
    bool presence_zero = false;          // presence 全 0 但 core 非空（矛盾反例）
    bool nonfinite_volume = false;
    bool nonfinite_rho_slab = false;
};

//: 调用方 setup：布局 + 划分 + T003 map + FFT plan/工作缓冲 + 全部 scratch + 重排输入。
class Assembly {
public:
    Assembly(const ForcesCase& problem, const adm::CommunicationDomain& cd, const Options& options)
        : problem_(problem), cd_(cd), options_(options), layout_(make_layout(problem)),
          partition_(adm::build_fft_partition_balanced(layout_.stick_len, layout_.ngrid_z,
                                                       static_cast<std::size_t>(cd.size()),
                                                       static_cast<std::size_t>(cd.rank()))),
          reciprocal_(reciprocal_of(problem.cell)), work_(layout_, partition_) {
        build_standard_inputs();
        build_mapping();
        active_rows_ = map_.nk > 0 ? map_.ng_per_k[0] : 0;
        field_rows_ = map_.nk * map_.ngmax;
        build_reordered_inputs();
        build_kb_inputs();
        build_slabs();
        build_scratch();
    }

    adm::ForcesStatus execute() {
        const std::size_t natom3 = problem_.natom * 3;
        const std::size_t delivered =
            natom3 - static_cast<std::size_t>(options_.force_result_shortfall);
        return adm::calc_forces(
            cd_, partition_, map_, layout_.ngrid_x, layout_.ngrid_y, layout_.ngrid_z,
            layout_.stick_columns, std::span<const double, 9>(reciprocal_.data(), 9),
            std::span<const double>(problem_.cell.data(), 9),
            std::span<const double>(positions_.data(), positions_.size()), species_spans_, volume_,
            std::span<const double>(rho_slab_.data(), rho_slab_.size()),
            std::span<const double>(vxc_slab_.data(), vxc_slab_.size()), vloc_spans_, core_spans_,
            std::span<const std::uint8_t>(presence_.data(), presence_.size()), angular_spans_,
            std::span<const std::size_t>(kb_offsets_.data(), kb_offsets_.size()), kb_p_spans_,
            std::span<const std::span<const double>>(kb_block_spans_.data(),
                                                     kb_block_spans_.size()),
            problem_.cutoff_rho_hartree, -1.0,
            std::span<const double>(charges_.data(), charges_.size()), wfc_spans_,
            occupation_spans_, gk_spans_,
            std::span<const double>(kweights_.data(), kweights_.size()),
            std::span<Complex>(grid_scratch_.data(), grid_scratch_.size()),
            std::span<Complex>(field_g_.data(), field_g_.size()),
            std::span<double>(g_cart_.data(), g_cart_.size()),
            std::span<double>(g_squared_.data(), g_squared_.size()),
            std::span<double>(kinetic_.data(), kinetic_.size()), work_.slab_work, work_.stick_work,
            work_.send_buf, work_.recv_buf, work_.plans, validate_taken_, validate_locals_,
            validate_counts_, std::span<double>(force_work_.data(), force_work_.size()),
            std::span<double>(component_.data(), component_.size()),
            std::span<double>(masked_.data(), masked_.size()),
            std::span<double>(ewald_g_cart_.data(), ewald_g_cart_.size()),
            std::span<double>(ewald_g_squared_.data(), ewald_g_squared_.size()),
            std::span<Complex>(ewald_csf_.data(), ewald_csf_.size()),
            std::span<Complex>(kb_projection_local_.data(), kb_projection_local_.size()),
            std::span<Complex>(kb_projection_.data(), kb_projection_.size()),
            std::span<Complex>(kb_gradient_local_.data(), kb_gradient_local_.size()),
            std::span<Complex>(kb_gradient_.data(), kb_gradient_.size()),
            std::span<double>(force_result_.data(), delivered));
    }

    //: 只做产品路径里的两次正向 FFT（差分分配探针的基准；不含四力 scatter）。
    void execute_fft_pair() {
        const std::size_t slab_count = partition_.nplane_local * layout_.ngrid_x * layout_.ngrid_y;
        const auto execute_one = [&](std::span<const double> slab) {
            for (std::size_t index = 0; index < slab.size(); ++index) {
                grid_scratch_[index] = Complex(slab[index], 0.0);
            }
            adm::fft_grid_to_g(cd_, partition_, map_, layout_.ngrid_x, layout_.ngrid_y,
                               layout_.ngrid_z, layout_.stick_columns,
                               std::span<const Complex>(grid_scratch_.data(), slab_count), field_g_,
                               work_.slab_work, work_.stick_work, work_.send_buf, work_.recv_buf,
                               work_.plans, validate_taken_, validate_locals_, validate_counts_);
        };
        execute_one(std::span<const double>(rho_slab_.data(), rho_slab_.size()));
        bool core_present = false;
        for (const std::uint8_t flag : presence_) {
            core_present = core_present || flag != 0;
        }
        if (core_present) {
            execute_one(std::span<const double>(vxc_slab_.data(), vxc_slab_.size()));
        }
    }

    std::span<const double> forces() const {
        return std::span<const double>(force_result_.data(), problem_.natom * 3);
    }
    std::vector<double>& force_result() {
        return force_result_;
    }
    std::span<const double> g_cart_scratch() const {
        return std::span<const double>(g_cart_.data(), g_cart_.size());
    }
    //: 本 rank 行 → golden 全局行（Python 展平序）。
    std::vector<std::size_t> golden_row_of_local() const {
        return local_to_golden();
    }
    std::vector<Complex>& field_g() {
        return field_g_;
    }
    const adm::PlanewaveParallelMapping& mapping() const {
        return map_;
    }
    const adm::FftGridRankPartition& partition() const {
        return partition_;
    }
    const std::vector<std::int32_t>& layout_columns() const {
        return layout_.stick_columns;
    }
    std::size_t active_rows() const {
        return active_rows_;
    }
    //: 本 rank 逐 k 的 KB G 行分片（start,count）与本地重排后的 gk/wfc 视图。
    const std::vector<std::size_t>& kb_slice_start() const {
        return kb_start_;
    }
    const std::vector<std::size_t>& kb_slice_count() const {
        return kb_count_;
    }
    const std::vector<double>& kb_local_vectors(std::size_t ik) const {
        return gk_[ik];
    }
    const std::vector<Complex>& kb_local_wfc(std::size_t ik) const {
        return wfc_[ik];
    }

    //: scratch 脏值注入（复用逐位门）。
    void poison_scratch() {
        for (Complex& entry : field_g_) {
            entry = Complex(DIRTY_SCRATCH_VALUE, -DIRTY_SCRATCH_VALUE);
        }
        for (auto* array : {&g_cart_, &g_squared_, &kinetic_, &force_work_, &component_, &masked_,
                            &ewald_g_cart_, &ewald_g_squared_}) {
            std::fill(array->begin(), array->end(), DIRTY_SCRATCH_VALUE);
        }
        for (auto* array : {&ewald_csf_, &kb_projection_local_, &kb_projection_,
                            &kb_gradient_local_, &kb_gradient_}) {
            std::fill(array->begin(), array->end(),
                      Complex(DIRTY_SCRATCH_VALUE, DIRTY_SCRATCH_VALUE));
        }
        // ADR-0079 D3：布局校验工作区（taken/locals/counts）同样注入脏值——校验函数自清后
        // 消费，故脏值不得改变结果（逐位门由本函数调用方断言）。
        std::fill(validate_taken_.begin(), validate_taken_.end(), char{7});
        std::fill(validate_locals_.begin(), validate_locals_.end(), std::size_t{0xDEADBEEFULL});
        std::fill(validate_counts_.begin(), validate_counts_.end(), std::size_t{0xDEADBEEFULL});
    }

private:
    struct Workspace {
        Workspace(const Layout& layout, const adm::FftGridRankPartition& part)
            : slab_work(part.nplane_local * layout.ngrid_x * layout.ngrid_y),
              stick_work(part.ns_local * layout.ngrid_z),
              send_buf(adm::fft_transpose_scratch_count(part, layout.ngrid_z)),
              recv_buf(adm::fft_transpose_scratch_count(part, layout.ngrid_z)),
              plans(adm::FFT_PLAN_COUNT) {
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
        adm::Buffer<fftw_plan> plans;
    };

    void build_standard_inputs() {
        volume_ = options_.volume_scale * problem_.volume;
        if (options_.nonfinite_volume) {
            volume_ = std::numeric_limits<double>::quiet_NaN();
        }
        positions_ = problem_.positions;
        charges_ = problem_.charges;
        if (options_.zero_charges) {
            std::fill(charges_.begin(), charges_.end(), 0.0);
        }
        species_ =
            options_.species_override.empty() ? problem_.species_index : options_.species_override;
        if (options_.empty_species_index) {
            species_.clear();
        }
        if (!options_.no_kpoints) {
            for (const KBlock& block : problem_.kpoints) {
                kweights_.push_back(block.weight);
            }
        }
    }

    //: 全网格行（每根本地棒 × nz 个平面）；`sphere_rows_only` 仅用于抗截断反例。
    void build_mapping() {
        struct Row {
            std::size_t istick;
            std::size_t local_stick;
            std::size_t iplane;
            std::int64_t grid_x;
            std::int64_t grid_y;
            std::int64_t signed_x;
            std::int64_t signed_y;
            std::int64_t signed_z;
        };
        std::vector<Row> rows;
        std::size_t local_stick = 0;
        const std::int64_t count_x = static_cast<std::int64_t>(layout_.ngrid_x);
        const std::int64_t count_y = static_cast<std::int64_t>(layout_.ngrid_y);
        const std::int64_t count_z = static_cast<std::int64_t>(layout_.ngrid_z);
        for (std::size_t istick = 0; istick < partition_.ns_total; ++istick) {
            if (partition_.stick_owner[istick] != static_cast<std::int32_t>(partition_.irank)) {
                continue;
            }
            const std::int64_t grid_x = layout_.stick_columns[istick * 2];
            const std::int64_t grid_y = layout_.stick_columns[istick * 2 + 1];
            const std::int64_t signed_x = signed_frequency(grid_x, count_x);
            const std::int64_t signed_y = signed_frequency(grid_y, count_y);
            for (std::size_t iplane = 0; iplane < layout_.ngrid_z; ++iplane) {
                const std::int64_t signed_z =
                    signed_frequency(static_cast<std::int64_t>(iplane), count_z);
                if (options_.sphere_rows_only) {
                    const std::int64_t miller[3] = {signed_x, signed_y, signed_z};
                    double cart[3] = {0.0, 0.0, 0.0};
                    for (std::size_t component = 0; component < 3; ++component) {
                        cart[component] =
                            static_cast<double>(miller[0]) * reciprocal_[component] +
                            static_cast<double>(miller[1]) * reciprocal_[3 + component] +
                            static_cast<double>(miller[2]) * reciprocal_[6 + component];
                    }
                    const double kinetic =
                        0.5 * (cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2]);
                    if (kinetic > problem_.cutoff_kinetic * (1.0 + 1e-12)) {
                        continue;
                    }
                }
                rows.push_back(
                    {istick, local_stick, iplane, grid_x, grid_y, signed_x, signed_y, signed_z});
            }
            ++local_stick;
        }
        if (rows.empty()) {
            map_.nk = 0;
            map_.ngmax = 0;
            return;
        }
        const std::size_t npt_plane = layout_.ngrid_x * layout_.ngrid_y;
        // 真实 T003 padding：ngmax 可到 part.ng_local，active（ng_per_k[0]）只取前若干行。
        const std::size_t capacity = rows.size();
        const std::size_t inactive =
            std::min(options_.map_padding, capacity > 2 ? capacity - 2 : 0);
        const std::size_t active = capacity - inactive;
        map_.nk = 1;
        map_.ngmax = options_.map_drop_padding ? active : capacity;
        map_.ng_per_k.assign(1, active);
        map_.g_miller_index.assign(map_.ngmax * 3, 0);
        map_.g_index_glb.assign(map_.ngmax, 0);
        map_.g_index_fft.assign(map_.ngmax, 0);
        map_.g_index_grid.assign(map_.ngmax, 0);
        // padding 行给非法哨兵：任何分项误读 padding 行都会明显偏离（不会被 FFT 写入）。
        for (std::size_t row = active; row < map_.ngmax; ++row) {
            map_.g_miller_index[row * 3 + 0] = 1000000;
            map_.g_miller_index[row * 3 + 1] = -1000000;
            map_.g_miller_index[row * 3 + 2] = 1000000;
            map_.g_index_glb[row] = -1;
            map_.g_index_fft[row] = std::numeric_limits<std::int32_t>::max();
            map_.g_index_grid[row] = -1;
        }
        for (std::size_t row = 0; row < active; ++row) {
            const Row& entry = rows[row];
            const std::int64_t positive_x = positive_nyquist_frequency(entry.grid_x, count_x);
            const std::int64_t positive_y = positive_nyquist_frequency(entry.grid_y, count_y);
            const std::int64_t positive_z =
                positive_nyquist_frequency(static_cast<std::int64_t>(entry.iplane), count_z);
            // signed centered（偶数网格 Nyquist 取负）；unsigned / 正 Nyquist 是抗变异指纹。
            const auto miller_x = options_.unsigned_triples
                                      ? entry.grid_x
                                      : (options_.positive_nyquist ? positive_x : entry.signed_x);
            const auto miller_y = options_.unsigned_triples
                                      ? entry.grid_y
                                      : (options_.positive_nyquist ? positive_y : entry.signed_y);
            const auto miller_z = options_.unsigned_triples
                                      ? static_cast<std::int64_t>(entry.iplane)
                                      : (options_.positive_nyquist ? positive_z : entry.signed_z);
            map_.g_miller_index[row * 3 + 0] = static_cast<std::int32_t>(miller_x);
            map_.g_miller_index[row * 3 + 1] = static_cast<std::int32_t>(miller_y);
            map_.g_miller_index[row * 3 + 2] = static_cast<std::int32_t>(miller_z);
            map_.g_index_glb[row] =
                static_cast<std::int32_t>((entry.grid_x * count_y + entry.grid_y) * count_z +
                                          static_cast<std::int64_t>(entry.iplane));
            map_.g_index_fft[row] =
                static_cast<std::int32_t>(entry.local_stick * layout_.ngrid_z + entry.iplane);
            map_.g_index_grid[row] = static_cast<std::int32_t>(
                column_offset(layout_, entry.istick) + entry.iplane * npt_plane);
        }
    }

    //: golden 全局行序（Python 展平序）↔ 本 rank 行序：按 **raw 网格下标** 互查。
    std::vector<std::size_t> local_to_golden() const {
        std::map<TripleKey, std::size_t> golden_rows;
        for (std::size_t ig = 0; ig < problem_.ng(); ++ig) {
            golden_rows[{grid_index_of_signed(problem_.triples[ig * 3 + 0],
                                              static_cast<std::int64_t>(problem_.ngrid_x)),
                         grid_index_of_signed(problem_.triples[ig * 3 + 1],
                                              static_cast<std::int64_t>(problem_.ngrid_y)),
                         grid_index_of_signed(problem_.triples[ig * 3 + 2],
                                              static_cast<std::int64_t>(problem_.ngrid_z))}] = ig;
        }
        std::vector<std::size_t> mapping(active_rows_, problem_.ng());
        for (std::size_t row = 0; row < active_rows_; ++row) {
            const TripleKey key{grid_index_of_signed(map_.g_miller_index[row * 3 + 0],
                                                     static_cast<std::int64_t>(problem_.ngrid_x)),
                                grid_index_of_signed(map_.g_miller_index[row * 3 + 1],
                                                     static_cast<std::int64_t>(problem_.ngrid_y)),
                                grid_index_of_signed(map_.g_miller_index[row * 3 + 2],
                                                     static_cast<std::int64_t>(problem_.ngrid_z))};
            const auto found = golden_rows.find(key);
            if (found != golden_rows.end()) {
                mapping[row] = found->second;
            }
        }
        return mapping;
    }

    void build_reordered_inputs() {
        const std::vector<std::size_t> rows = local_to_golden();
        auto reorder = [&rows](const std::vector<Complex>& global) {
            std::vector<Complex> local(rows.size());
            for (std::size_t row = 0; row < rows.size(); ++row) {
                local[row] = global[rows[row]];
            }
            return local;
        };
        const std::size_t vloc_count =
            options_.vloc_species.empty() ? problem_.species.size() : options_.vloc_species.size();
        for (std::size_t index = 0; index < vloc_count; ++index) {
            const std::size_t source =
                options_.vloc_species.empty() ? index : options_.vloc_species[index];
            vloc_.push_back(reorder(problem_.species[source].vloc));
            if (options_.zero_vloc) {
                std::fill(vloc_.back().begin(), vloc_.back().end(), Complex{});
            }
        }
        if (!options_.clear_core_outer) {
            const std::size_t core_count = options_.core_species.empty()
                                               ? problem_.species.size()
                                               : options_.core_species.size();
            for (std::size_t index = 0; index < core_count; ++index) {
                const std::size_t source =
                    options_.core_species.empty() ? index : options_.core_species[index];
                const SpeciesBlock& block = problem_.species[source];
                core_.push_back(block.core.empty() ? std::vector<Complex>{} : reorder(block.core));
                presence_.push_back(block.core.empty() ? std::uint8_t{0} : std::uint8_t{1});
                if (options_.zero_core && !core_.back().empty()) {
                    std::fill(core_.back().begin(), core_.back().end(), Complex{});
                }
            }
            if (options_.presence_zero) {
                std::fill(presence_.begin(), presence_.end(), std::uint8_t{0});
            }
            if (options_.presence_shortfall > 0) {
                const std::size_t shortfall = std::min(
                    presence_.size(), static_cast<std::size_t>(options_.presence_shortfall));
                presence_.resize(presence_.size() - shortfall);
            }
        }
        if (!options_.empty_beta) {
            const std::size_t kb_count =
                options_.kb_species.empty() ? problem_.species.size() : options_.kb_species.size();
            for (std::size_t index = 0; index < kb_count; ++index) {
                const std::size_t source =
                    options_.kb_species.empty() ? index : options_.kb_species[index];
                const SpeciesBlock& block = problem_.species[source];
                angular_.push_back(block.angular);
                dij_.push_back(block.dij);
                radius_.push_back(block.mesh_r);
                weights_.push_back(block.mesh_rab);
                beta_.push_back(block.beta_radial);
            }
        } else {
            // 外层长度 = nspecies 的空内层（每物种 "无投影子"）⇒ KB 分项恒 0。
            angular_.resize(problem_.species.size());
            dij_.resize(problem_.species.size());
            radius_.resize(problem_.species.size());
            weights_.resize(problem_.species.size());
            beta_.resize(problem_.species.size());
        }
        if (!options_.no_kpoints) {
            const std::size_t rank = static_cast<std::size_t>(cd_.rank());
            const std::size_t size = static_cast<std::size_t>(cd_.size());
            for (const KBlock& block : problem_.kpoints) {
                const std::size_t ng = block.gk.size() / 3;
                const std::size_t nband = block.occupations.size();
                // KB 核把 overlap/gradient 全归约 ⇒ 每 rank 只能持有一段互不重叠的 G 行。
                std::size_t start = 0;
                std::size_t count = 0;
                if (options_.kb_rows_replicated) {
                    start = 0;
                    count = ng;
                } else if (options_.kb_rows_one_rank) {
                    start = rank == 0 ? 0 : ng;
                    count = rank == 0 ? ng : 0;
                } else {
                    start = slice_start(ng, rank, size);
                    count = slice_start(ng, rank + 1, size) - start;
                }
                gk_.emplace_back(block.gk.begin() + static_cast<std::ptrdiff_t>(3 * start),
                                 block.gk.begin() +
                                     static_cast<std::ptrdiff_t>(3 * (start + count)));
                std::vector<Complex> bands(nband * count);
                for (std::size_t band = 0; band < nband; ++band) {
                    for (std::size_t ig = 0; ig < count; ++ig) {
                        bands[band * count + ig] = block.wfc[band * ng + start + ig];
                    }
                }
                wfc_.push_back(std::move(bands));
                occupation_.push_back(block.occupations); // 占据/k 权重是全局量，各 rank 复制
                kb_start_.push_back(start);
                kb_count_.push_back(count);
            }
        }
        build_span_views();
    }

    void build_span_views() {
        for (const auto& entry : vloc_) {
            vloc_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : core_) {
            core_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : beta_) {
            beta_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : angular_) {
            angular_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : dij_) {
            coupling_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : radius_) {
            radius_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : weights_) {
            weights_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : wfc_) {
            wfc_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : occupation_) {
            occupation_spans_.emplace_back(entry.data(), entry.size());
        }
        for (const auto& entry : gk_) {
            gk_spans_.emplace_back(entry.data(), entry.size());
        }
        species_spans_ = std::span<const std::int32_t>(species_.data(), species_.size());
    }

    void build_slabs() {
        const std::size_t npt_plane = layout_.ngrid_x * layout_.ngrid_y;
        const std::size_t start = partition_.plane_start[partition_.irank] * npt_plane;
        const std::size_t count = partition_.nplane_local * npt_plane;
        rho_slab_.assign(problem_.rho_grid.begin() + static_cast<std::ptrdiff_t>(start),
                         problem_.rho_grid.begin() + static_cast<std::ptrdiff_t>(start + count));
        if (options_.empty_vxc_slab) {
            vxc_slab_.clear();
        } else {
            vxc_slab_.assign(problem_.vxc_grid.begin() + static_cast<std::ptrdiff_t>(start),
                             problem_.vxc_grid.begin() +
                                 static_cast<std::ptrdiff_t>(start + count));
        }
        if (options_.nonfinite_rho_slab && !rho_slab_.empty()) {
            rho_slab_.front() = std::numeric_limits<double>::quiet_NaN();
        }
    }

    std::size_t max_kb_rank() const {
        std::size_t rank = 0;
        for (std::size_t index = 0; index < beta_.size(); ++index) {
            const std::size_t count =
                beta_.size() <= 1
                    ? problem_.natom
                    : static_cast<std::size_t>(std::count(species_.begin(), species_.end(),
                                                          static_cast<std::int32_t>(index)));
            rank =
                std::max(rank, adm::kb_column_rank(std::span<const int>(angular_[index]), count));
        }
        return rank;
    }

    void build_kb_inputs() {
        const std::size_t kb_count = angular_.size();
        kb_species_.clear();
        kb_species_.reserve(kb_count);
        for (std::size_t kappa = 0; kappa < kb_count; ++kappa) {
            std::vector<std::size_t> atoms;
            for (std::size_t atom = 0; atom < problem_.natom; ++atom) {
                const bool in =
                    kb_count <= 1U ||
                    (!species_.empty() && species_[atom] == static_cast<std::int32_t>(kappa));
                if (in) {
                    atoms.push_back(atom);
                }
            }
            kb_species_.push_back(adm_test::KbSpeciesInput{
                std::span<const double>(beta_[kappa].data(), beta_[kappa].size()),
                std::span<const int>(angular_[kappa].data(), angular_[kappa].size()),
                std::span<const double>(dij_[kappa].data(), dij_[kappa].size()),
                std::span<const double>(radius_[kappa].data(), radius_[kappa].size()),
                std::span<const double>(weights_[kappa].data(), weights_[kappa].size()),
                std::move(atoms)});
        }
        kb_offsets_ = adm_test::kb_species_offsets(kb_species_);
        kb_c_ = adm_test::build_kb_coupling(kb_species_);
        // 25f-4：kernel 消费逐物种耦合块（测试侧按偏移切块；全 C 只为夹具构造）。
        kb_blocks_ = adm_test::split_kb_blocks(kb_c_, kb_offsets_);
        kb_block_spans_ = adm_test::kb_block_spans(kb_blocks_);
        kb_p_.clear();
        kb_p_.reserve(gk_.size());
        kb_p_spans_.clear();
        for (std::size_t ik = 0; ik < gk_.size(); ++ik) {
            kb_p_.push_back(
                adm_test::build_kb_projection(kb_species_, positions_, gk_[ik]).projectors);
        }
        for (std::size_t ik = 0; ik < kb_p_.size(); ++ik) {
            kb_p_spans_.emplace_back(kb_p_[ik]);
        }
    }

    void build_scratch() {
        // ADR-0079 D3：布局校验工作区（caller-owned、setup 定尺复用）。
        validate_taken_.assign(layout_.ngrid_x * layout_.ngrid_y, 0);
        validate_locals_.assign(partition_.ns_local, 0U);
        validate_counts_.assign(partition_.nrank, 0U);
        grid_scratch_.assign(partition_.nplane_local * layout_.ngrid_x * layout_.ngrid_y,
                             Complex{});
        field_g_.assign(field_rows_ + options_.field_scratch_padding, Complex(SENTINEL, -SENTINEL));
        g_cart_.assign(3 * field_rows_, 0.0);
        g_squared_.assign(field_rows_, 0.0);
        kinetic_.assign(field_rows_, 0.0);
        force_work_.assign(problem_.natom * 3, 0.0);
        component_.assign(problem_.natom * 3, 0.0);
        masked_.assign(problem_.natom * 3, 0.0);
        force_result_.assign(
            problem_.natom * 3 + static_cast<std::size_t>(options_.force_buffer_padding), SENTINEL);

        const std::size_t ewald_capacity = std::max<std::size_t>(
            adm::ewald_g_capacity(std::span<const double>(problem_.cell.data(), 9),
                                  problem_.cutoff_rho_hartree),
            1);
        ewald_g_cart_.assign(3 * ewald_capacity, 0.0);
        ewald_g_squared_.assign(ewald_capacity, 0.0);
        ewald_csf_.assign(ewald_capacity, Complex{});

        std::size_t max_nband = 1;
        for (const KBlock& block : problem_.kpoints) {
            max_nband = std::max(max_nband, block.occupations.size());
        }
        const std::size_t rank = kb_offsets_.back();
        kb_projection_local_.assign(std::max<std::size_t>(rank * max_nband, 1), Complex{});
        kb_projection_.assign(std::max<std::size_t>(rank * max_nband, 1), Complex{});
        kb_gradient_local_.assign(std::max<std::size_t>(3 * rank * max_nband, 1), Complex{});
        kb_gradient_.assign(std::max<std::size_t>(3 * rank * max_nband, 1), Complex{});
    }

    const ForcesCase& problem_;
    const adm::CommunicationDomain& cd_;
    Options options_;
    Layout layout_;
    adm::FftGridRankPartition partition_;
    std::array<double, 9> reciprocal_;
    Workspace work_;
    std::vector<char> validate_taken_;
    std::vector<std::size_t> validate_locals_;
    std::vector<std::size_t> validate_counts_;
    adm::PlanewaveParallelMapping map_;
    std::size_t active_rows_ = 0;
    std::size_t field_rows_ = 0;
    double volume_ = 0.0;

    std::vector<double> positions_;
    std::vector<double> charges_;
    std::vector<std::int32_t> species_;
    std::span<const std::int32_t> species_spans_;
    std::vector<double> kweights_;

    std::vector<std::vector<Complex>> vloc_;
    std::vector<std::vector<Complex>> core_;
    std::vector<std::uint8_t> presence_;
    std::vector<std::vector<int>> angular_;
    std::vector<std::vector<double>> dij_;
    std::vector<std::vector<double>> radius_;
    std::vector<std::vector<double>> weights_;
    std::vector<std::vector<double>> beta_;
    std::vector<std::vector<double>> gk_;
    std::vector<std::vector<Complex>> wfc_;
    std::vector<std::vector<double>> occupation_;
    std::vector<std::size_t> kb_start_;
    std::vector<std::size_t> kb_count_;

    std::vector<std::span<const Complex>> vloc_spans_;
    std::vector<std::span<const Complex>> core_spans_;
    std::vector<std::span<const double>> beta_spans_;
    std::vector<std::span<const int>> angular_spans_;
    std::vector<std::span<const double>> coupling_spans_;
    std::vector<std::span<const double>> radius_spans_;
    std::vector<std::span<const double>> weights_spans_;
    std::vector<std::span<const Complex>> wfc_spans_;
    std::vector<std::span<const double>> occupation_spans_;
    std::vector<std::span<const double>> gk_spans_;

    std::vector<double> rho_slab_;
    std::vector<double> vxc_slab_;
    std::vector<Complex> grid_scratch_;
    std::vector<Complex> field_g_;
    std::vector<double> g_cart_;
    std::vector<double> g_squared_;
    std::vector<double> kinetic_;
    std::vector<double> force_work_;
    std::vector<double> component_;
    std::vector<double> masked_;
    std::vector<double> force_result_;
    std::vector<double> ewald_g_cart_;
    std::vector<double> ewald_g_squared_;
    std::vector<Complex> ewald_csf_;
    std::vector<adm_test::KbSpeciesInput> kb_species_;
    std::vector<std::vector<Complex>> kb_p_;
    std::vector<std::span<const Complex>> kb_p_spans_;
    std::vector<double> kb_c_;
    std::vector<std::vector<double>> kb_blocks_;
    std::vector<std::span<const double>> kb_block_spans_;
    std::vector<std::size_t> kb_offsets_;
    std::vector<Complex> kb_projection_local_;
    std::vector<Complex> kb_projection_;
    std::vector<Complex> kb_gradient_local_;
    std::vector<Complex> kb_gradient_;
};

std::vector<double> execute_case(const ForcesCase& problem, const adm::CommunicationDomain& cd,
                                 const Options& options) {
    Assembly assembly(problem, cd, options);
    EXPECT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    return assembly.force_result();
}

// =================================================================================
// 冻结场总能（FD 北极星）：E_loc + E_nlcc + E_nl + E_ewald，ψ/ρ/v_xc/form factor 冻结。
// 与 Python 参考同一相位约定（负相位 e^{−iG·R}）；各项系数与力分项同源。
// =================================================================================
double form_factor_energy(const ForcesCase& problem, std::size_t kappa,
                          std::span<const Complex> form, std::span<const Complex> field,
                          std::span<const double> positions) {
    if (form.empty()) {
        return 0.0;
    }
    const std::span<const double> g_cart(problem.g_cart.data(), problem.g_cart.size());
    double sum = 0.0;
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        if (problem.species_index[atom] != static_cast<std::int32_t>(kappa)) {
            continue;
        }
        for (std::size_t ig = 0; ig < problem.ng(); ++ig) {
            const double phase = -(g_cart[ig * 3 + 0] * positions[atom * 3 + 0] +
                                   g_cart[ig * 3 + 1] * positions[atom * 3 + 1] +
                                   g_cart[ig * 3 + 2] * positions[atom * 3 + 2]);
            const Complex structure(std::cos(phase), std::sin(phase));
            sum += (std::conj(field[ig]) * form[ig] * structure).real();
        }
    }
    return problem.volume * sum;
}

//: 测试侧 KB 序投影输入（数值全部来自生产 calc_pwproj；本文件只做物种-原子分组）。
std::vector<adm_test::KbSpeciesInput> problem_kb_species(const ForcesCase& problem) {
    std::vector<adm_test::KbSpeciesInput> inputs;
    inputs.reserve(problem.species.size());
    for (std::size_t kappa = 0; kappa < problem.species.size(); ++kappa) {
        std::vector<std::size_t> atoms;
        for (std::size_t atom = 0; atom < problem.natom; ++atom) {
            const bool in = problem.species.size() <= 1U || problem.species_index.empty() ||
                            problem.species_index[atom] == static_cast<std::int32_t>(kappa);
            if (in) {
                atoms.push_back(atom);
            }
        }
        const SpeciesBlock& block = problem.species[kappa];
        inputs.push_back(adm_test::KbSpeciesInput{
            std::span<const double>(block.beta_radial.data(), block.beta_radial.size()),
            std::span<const int>(block.angular.data(), block.angular.size()),
            std::span<const double>(block.dij.data(), block.dij.size()),
            std::span<const double>(block.mesh_r.data(), block.mesh_r.size()),
            std::span<const double>(block.mesh_rab.data(), block.mesh_rab.size()),
            std::move(atoms)});
    }
    return inputs;
}

double frozen_energy(const ForcesCase& problem, const adm::CommunicationDomain& cd,
                     std::span<const double> positions) {
    double energy = 0.0;
    const std::span<const Complex> density(problem.density_g);
    const std::span<const Complex> vxc(problem.vxc_g);
    for (std::size_t kappa = 0; kappa < problem.species.size(); ++kappa) {
        const SpeciesBlock& block = problem.species[kappa];
        energy += form_factor_energy(problem, kappa, std::span<const Complex>(block.vloc), density,
                                     positions);
        energy += form_factor_energy(problem, kappa, std::span<const Complex>(block.core), vxc,
                                     positions);
    }
    // KB：E = (1/Ω)Σ_k w_k Σ_n f_n A†CA，A = P†ψ（P 来自生产 calc_pwproj + 测试侧置换，随 R 变）。
    const std::vector<adm_test::KbSpeciesInput> species_inputs = problem_kb_species(problem);
    for (const KBlock& kblock : problem.kpoints) {
        const adm_test::KbProjection projection =
            adm_test::build_kb_projection(species_inputs, positions, kblock.gk);
        if (projection.rank == 0U) {
            continue;
        }
        const std::size_t ng_k = kblock.gk.size() / 3;
        const std::size_t nband = kblock.occupations.size();
        double total = 0.0;
        for (std::size_t band = 0; band < nband; ++band) {
            std::vector<Complex> amplitude(projection.rank, Complex{});
            for (std::size_t ig = 0; ig < ng_k; ++ig) {
                for (std::size_t source = 0; source < projection.rank; ++source) {
                    amplitude[source] +=
                        std::conj(projection.projectors[ig * projection.rank + source]) *
                        kblock.wfc[band * ng_k + ig];
                }
            }
            double quadratic = 0.0;
            for (std::size_t source = 0; source < projection.rank; ++source) {
                for (std::size_t target = 0; target < projection.rank; ++target) {
                    quadratic += projection.coupling[source * projection.rank + target] *
                                 (std::conj(amplitude[source]) * amplitude[target]).real();
                }
            }
            total += kblock.occupations[band] * quadratic;
        }
        energy += kblock.weight * total / problem.volume;
    }
    // Ewald：同一 cell / 电荷 / cutoff（α 与力侧同一自动规则）。
    const std::span<const double> cell(problem.cell.data(), 9);
    const std::size_t g_capacity =
        std::max<std::size_t>(adm::ewald_g_capacity(cell, problem.cutoff_rho_hartree), 1);
    double charge_total = 0.0;
    for (const double charge : problem.charges) {
        charge_total += charge;
    }
    const double g_max = std::sqrt(2.0 * problem.cutoff_rho_hartree);
    double alpha = -1.0;
    EXPECT_EQ(adm::select_ewald_alpha(charge_total, g_max, alpha), adm::EwaldStatus::OK);
    const std::size_t pair_capacity =
        std::max<std::size_t>(adm::ewald_pair_capacity(cell, alpha, problem.natom), 1);
    std::vector<double> ewald_cart(3 * g_capacity), ewald_squared(g_capacity);
    std::vector<Complex> ewald_structure(g_capacity);
    std::vector<double> pair_vectors(3 * pair_capacity), pair_distances(pair_capacity);
    std::vector<double> pair_products(pair_capacity);
    double ewald_energy = 0.0;
    EXPECT_EQ(adm::calc_ewald_energy(
                  cd, cell, positions, problem.charges, problem.cutoff_rho_hartree, alpha,
                  std::span<double>(ewald_cart.data(), ewald_cart.size()),
                  std::span<double>(ewald_squared.data(), ewald_squared.size()),
                  std::span<Complex>(ewald_structure.data(), ewald_structure.size()),
                  std::span<double>(pair_vectors.data(), pair_vectors.size()),
                  std::span<double>(pair_distances.data(), pair_distances.size()),
                  std::span<double>(pair_products.data(), pair_products.size()), ewald_energy),
              adm::EwaldStatus::OK);
    return energy + ewald_energy;
}

std::vector<double> finite_difference_force(const ForcesCase& problem,
                                            const adm::CommunicationDomain& cd,
                                            std::span<const double> positions, double step) {
    std::vector<double> force(problem.natom * 3, 0.0);
    std::vector<double> plus(positions.begin(), positions.end());
    std::vector<double> minus(positions.begin(), positions.end());
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
            plus[atom * 3 + coordinate] += step;
            minus[atom * 3 + coordinate] -= step;
            const double energy_plus = frozen_energy(problem, cd, plus);
            const double energy_minus = frozen_energy(problem, cd, minus);
            force[atom * 3 + coordinate] = -(energy_plus - energy_minus) / (2.0 * step);
            plus[atom * 3 + coordinate] -= step;
            minus[atom * 3 + coordinate] += step;
        }
    }
    return force;
}

//: 按原子置换重排一个 golden 用例（坐标/电荷/标签一起换；G 空间输入与原子序无关）。
ForcesCase permuted_atoms(const ForcesCase& source, std::span<const std::size_t> permutation) {
    ForcesCase result = source;
    for (std::size_t atom = 0; atom < source.natom; ++atom) {
        const std::size_t from = permutation[atom];
        for (std::size_t component = 0; component < 3; ++component) {
            result.positions[atom * 3 + component] = source.positions[from * 3 + component];
        }
        result.charges[atom] = source.charges[from];
        result.species_index[atom] = source.species_index[from];
    }
    return result;
}

//: 逐原子最大 |F|（判断某分项是否作用到该原子）。
std::vector<double> largest_by_atom(std::span<const double> force, std::size_t natom) {
    std::vector<double> largest(natom, 0.0);
    for (std::size_t atom = 0; atom < natom; ++atom) {
        for (std::size_t component = 0; component < 3; ++component) {
            largest[atom] = std::max(largest[atom], std::abs(force[atom * 3 + component]));
        }
    }
    return largest;
}

const std::vector<std::string>& case_names() {
    static const std::vector<std::string> NAMES = {
        "si_gamma",           "h_multiprojector",    "triclinic_multi_atom",
        "single_atom_origin", "two_species_scatter", "even_nyquist",
        "narrow_zero_row"};
    return NAMES;
}

} // namespace

// =================================================================================
// 1. golden 总力（P=1/2/4）
// =================================================================================
TEST(ForcesAssembly, GoldenTotalForce) {
    const adm::CommunicationDomain& cd = world();
    // house norm + serial/MPI 分档（卡 A 机制）：先算常数再比较，禁断言内反复选档。
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const std::string& name : case_names()) {
        const ForcesCase problem = load_case(name);
        Assembly assembly(problem, cd, Options{});
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK) << name;
        const std::vector<double> total = assembly.force_result();
        const double deviation = max_deviation(total, problem.force_total);
        const double scale = std::max(1.0, largest_magnitude(problem.force_total));
        if (cd.rank() == 0) {
            std::cout << "[ golden total ] " << name << "  ranks=" << cd.size()
                      << "  max|F|=" << largest_magnitude(total) << "  max dev=" << deviation
                      << std::endl;
        }
        EXPECT_LT(deviation, tol * scale) << name;
    }
}

// =================================================================================
// 2. 分项分解：全量 − 缺项 == 该分项的 Python 值
// =================================================================================
TEST(ForcesAssembly, GoldenComponentDecomposition) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const std::string& name : case_names()) {
        const ForcesCase problem = load_case(name);
        Assembly full(problem, cd, Options{});
        ASSERT_EQ(full.execute(), adm::ForcesStatus::OK) << name;
        const std::vector<double> total = full.force_result();

        Options no_local;
        no_local.zero_vloc = true;
        Options no_nlcc;
        no_nlcc.zero_core = true;
        Options no_kb;
        no_kb.empty_beta = true;
        Options no_ewald;
        no_ewald.zero_charges = true;
        const std::vector<double> without_local = execute_case(problem, cd, no_local);
        const std::vector<double> without_nlcc = execute_case(problem, cd, no_nlcc);
        const std::vector<double> without_kb = execute_case(problem, cd, no_kb);
        const std::vector<double> without_ewald = execute_case(problem, cd, no_ewald);

        const double local_error =
            max_deviation(difference_of(total, without_local), problem.force_local);
        const double nlcc_error =
            max_deviation(difference_of(total, without_nlcc), problem.force_nlcc);
        const double kb_error =
            max_deviation(difference_of(total, without_kb), problem.force_nonlocal);
        const double ewald_error =
            max_deviation(difference_of(total, without_ewald), problem.force_ewald);
        if (cd.rank() == 0) {
            std::cout << "[ components ] " << name << "  local=" << local_error
                      << "  nonlocal=" << kb_error << "  ewald=" << ewald_error
                      << "  nlcc=" << nlcc_error << std::endl;
        }
        // 每个分项按自身 golden 向量的量级归一（house norm），再乘分档常数。
        EXPECT_LT(local_error, tol * std::max(1.0, largest_magnitude(problem.force_local))) << name;
        EXPECT_LT(nlcc_error, tol * std::max(1.0, largest_magnitude(problem.force_nlcc))) << name;
        EXPECT_LT(kb_error, tol * std::max(1.0, largest_magnitude(problem.force_nonlocal))) << name;
        EXPECT_LT(ewald_error, tol * std::max(1.0, largest_magnitude(problem.force_ewald))) << name;
    }
}

// =================================================================================
// 3. 冻结场 FD 北极星（纯 h² ratio ≈ 4）
// =================================================================================
TEST(ForcesAssembly, FrozenFieldFiniteDifference) {
    const adm::CommunicationDomain& cd = world();
    for (const std::string name : {"si_gamma", "triclinic_multi_atom"}) {
        const ForcesCase problem = load_case(name);
        Assembly assembly(problem, cd, Options{});
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK) << name;
        const std::vector<double> total = assembly.force_result();
        const std::vector<double> coarse =
            finite_difference_force(problem, cd, problem.positions, FD_STEP_COARSE);
        const std::vector<double> tight =
            finite_difference_force(problem, cd, problem.positions, FD_STEP_TIGHT);
        const double error_coarse = max_deviation(total, coarse);
        const double error_tight = max_deviation(total, tight);
        const double ratio = error_coarse / error_tight;
        if (cd.rank() == 0) {
            std::cout << "[ fd ] " << name << "  err(h)=" << error_coarse
                      << "  err(h/2)=" << error_tight << "  ratio=" << ratio << std::endl;
        }
        EXPECT_LT(error_coarse, FD_COARSE_TOL) << name;
        EXPECT_GT(ratio, FD_RATIO_LOW) << name;
        EXPECT_LT(ratio, FD_RATIO_HIGH) << name;
    }
}

// =================================================================================
// 4. 抗变异指纹（相对 1e-3×scale）
// =================================================================================
TEST(ForcesAssembly, SignedCenteredTriplesRequired) {
    const adm::CommunicationDomain& cd = world();
    const ForcesCase problem = load_case("si_gamma");
    Options options;
    options.unsigned_triples = true;
    Assembly assembly(problem, cd, options);
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    const double deviation = max_deviation(assembly.force_result(), problem.force_total);
    const double scale = largest_magnitude(problem.force_total);
    if (cd.rank() == 0) {
        std::cout << "[ mutation unsigned triples ] dev=" << deviation << "  scale=" << scale
                  << std::endl;
    }
    EXPECT_GT(deviation, MUTATION_RELATIVE_GAP * scale);
}

TEST(ForcesAssembly, PositiveNyquistConventionDetected) {
    // 偶数网格：n/2 必须取负（numpy fftfreq）。Nyquist 行的力对该行符号不保证可辨，
    // 故用**产品实际产出的 g_cart** 逐行对照 golden（正约定在 Nyquist 行差 2|G|）。
    const adm::CommunicationDomain& cd = world();
    const ForcesCase problem = load_case("even_nyquist");
    const auto gauge_gap = [&problem](const Assembly& assembly) {
        const std::vector<std::size_t> rows = assembly.golden_row_of_local();
        double gap = 0.0;
        for (std::size_t row = 0; row < rows.size(); ++row) {
            for (std::size_t component = 0; component < 3; ++component) {
                gap = std::max(gap, std::abs(assembly.g_cart_scratch()[row * 3 + component] -
                                             problem.g_cart[rows[row] * 3 + component]));
            }
        }
        return gap;
    };
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    Assembly correct(problem, cd, Options{});
    ASSERT_EQ(correct.execute(), adm::ForcesStatus::OK);
    // g_cart 按自身量级归一（house norm）：g_cart 由整数 Miller 指数×倒格矢确定，
    // 不是力，但同属按量级归一的相对判据（旧版裸 1e-13 绝对）。
    EXPECT_LT(gauge_gap(correct), tol * std::max(1.0, largest_magnitude(problem.g_cart)));

    Options options;
    options.positive_nyquist = true;
    Assembly mutated(problem, cd, options);
    ASSERT_EQ(mutated.execute(), adm::ForcesStatus::OK);
    const double deviation = gauge_gap(mutated);
    const double scale = largest_magnitude(problem.g_cart);
    if (cd.rank() == 0) {
        std::cout << "[ mutation positive nyquist ] g_cart gap=" << deviation << "  scale=" << scale
                  << std::endl;
    }
    EXPECT_GT(deviation, MUTATION_RELATIVE_GAP * scale);
}

TEST(ForcesAssembly, FullMeshRowsRequiredNotSphereTruncation) {
    // 反例只在 P=1 合法：球内行可能整根棒缺失，P>1 会出现 map.nk=0 且 ng_local>0 的非法组合。
    const adm::CommunicationDomain& cd = world();
    if (cd.size() != 1) {
        GTEST_SKIP() << "sphere-truncated negative control only valid at P=1";
    }
    const ForcesCase problem = load_case("si_gamma");
    Options options;
    options.sphere_rows_only = true;
    Assembly assembly(problem, cd, options);
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    const double deviation = max_deviation(assembly.force_result(), problem.force_total);
    const double scale = largest_magnitude(problem.force_total);
    if (cd.rank() == 0) {
        std::cout << "[ mutation sphere truncation ] dev=" << deviation << "  scale=" << scale
                  << "  rows=" << assembly.active_rows() << "/" << problem.ng() << std::endl;
    }
    EXPECT_GT(deviation, MUTATION_RELATIVE_GAP * scale);
}

TEST(ForcesAssembly, SpeciesMaskCrossTalkFingerprint) {
    const adm::CommunicationDomain& cd = world();
    const ForcesCase problem = load_case("two_species_scatter");
    Options options;
    options.species_override.assign(problem.natom, 0);
    Assembly assembly(problem, cd, options);
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    const double deviation = max_deviation(assembly.force_result(), problem.force_total);
    const double scale = largest_magnitude(problem.force_total);
    if (cd.rank() == 0) {
        std::cout << "[ mutation mask cross-talk ] dev=" << deviation << "  scale=" << scale
                  << std::endl;
    }
    EXPECT_GT(deviation, MUTATION_RELATIVE_GAP * scale);
}

TEST(ForcesAssembly, EwaldForceCalledOncePerAtom) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    Assembly assembly(problem, cd, Options{});
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    const std::vector<double> total = assembly.force_result();
    Options no_ewald;
    no_ewald.zero_charges = true;
    const std::vector<double> ewald = difference_of(total, execute_case(problem, cd, no_ewald));
    const double deviation = max_deviation(ewald, problem.force_ewald);
    // 若 Ewald 被逐物种放大，会多出 (nspecies−1)× 的力。
    std::vector<double> scaled(problem.force_ewald.size());
    for (std::size_t index = 0; index < scaled.size(); ++index) {
        scaled[index] = problem.force_ewald[index] * static_cast<double>(problem.nspecies);
    }
    const double scaled_deviation = max_deviation(ewald, scaled);
    const double scale = largest_magnitude(problem.force_ewald);
    if (cd.rank() == 0) {
        std::cout << "[ ewald once ] dev=" << deviation
                  << "  dev_from_nspecies_scaled=" << scaled_deviation << "  scale=" << scale
                  << std::endl;
    }
    EXPECT_LT(deviation, tol * std::max(1.0, largest_magnitude(problem.force_ewald)));
    EXPECT_GT(scaled_deviation, MUTATION_RELATIVE_GAP * scale);
}

TEST(ForcesAssembly, SingleSpeciesListOfOneAppliesToAllAtoms) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    // 形态 A：vloc outer 长度 1 ⇒ 一个覆盖全原子的组（不是 "species 0"）。
    Options single;
    single.vloc_species = {0};
    // 形态 B：逐物种两份都是同一 form factor ⇒ 与 A 等价（分组落到同一批原子）。
    Options replicated;
    replicated.vloc_species = {0, 0};
    const std::vector<double> single_force = execute_case(problem, cd, single);
    const std::vector<double> replicated_force = execute_case(problem, cd, replicated);
    // 对照：form factor 全零 ⇒ 局域分项消失，"不同原子拿到不同 form factor" 会偏离此对照。
    Options zero;
    zero.vloc_species = {0};
    zero.zero_vloc = true;
    const std::vector<double> zero_force = execute_case(problem, cd, zero);

    const double equivalence = max_deviation(replicated_force, single_force);
    const double localization = max_deviation(single_force, zero_force);
    const double scale = largest_magnitude(problem.force_total);
    if (cd.rank() == 0) {
        std::cout << "[ list-of-1 ] |replicated-single|=" << equivalence
                  << "  |single-zero|=" << localization << "  scale=" << scale << std::endl;
    }
    EXPECT_LT(equivalence, tol * std::max(1.0, largest_magnitude(problem.force_total)));
    EXPECT_GT(localization, MUTATION_RELATIVE_GAP * scale);
}

TEST(ForcesAssembly, FullMeshLayoutAndFieldScratch) {
    // 全网格划分：Σ ng0 = npt（不按 rank 复制），每 rank ng0 = ns_local·nz（或 0）；
    // 场 scratch 尾部哨兵证明只写 [nk][ngmax] 行；转置 scratch 公式自洽。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const std::string name : {"si_gamma", "even_nyquist", "narrow_zero_row"}) {
        const ForcesCase problem = load_case(name);
        Options options;
        options.field_scratch_padding = 3;
        Options padded;
        padded.map_padding = 2; // 真实 T003 padding
        Options control = padded;
        control.map_drop_padding = true; // 同样 active 行、无 padding 的对照
        Assembly assembly(problem, cd, options);
        Assembly with_padding(problem, cd, padded);
        Assembly trimmed(problem, cd, control);
        const Layout expected_layout = make_layout(problem);
        EXPECT_EQ(assembly.layout_columns().size(), 2 * problem.ngrid_x * problem.ngrid_y) << name;
        EXPECT_EQ(assembly.layout_columns(), expected_layout.stick_columns) << name;
        EXPECT_EQ(assembly.mapping().nk, assembly.active_rows() > 0 ? 1U : 0U) << name;
        if (assembly.active_rows() > 0) {
            EXPECT_EQ(assembly.mapping().ngmax, assembly.active_rows()) << name;
            EXPECT_EQ(assembly.active_rows(), assembly.partition().ns_local * problem.ngrid_z)
                << name;
        } else {
            EXPECT_EQ(assembly.mapping().ngmax, 0U) << name;
        }
        if (assembly.active_rows() > 2) {
            // ngmax == part.ng_local，active 少 2 行：这才是真实 T003 padding。
            EXPECT_EQ(with_padding.mapping().ngmax, assembly.active_rows()) << name;
            EXPECT_EQ(with_padding.mapping().ng_per_k[0], assembly.active_rows() - 2) << name;
            EXPECT_EQ(trimmed.mapping().ngmax, with_padding.mapping().ng_per_k[0]) << name;
        }
        const std::size_t local_rows = assembly.active_rows();
        std::size_t global_rows = 0;
        adm::allreduce(cd, &local_rows, &global_rows, 1);
        EXPECT_EQ(global_rows, problem.ng()) << name;
        EXPECT_EQ(std::max(assembly.partition().ns_total * assembly.partition().nplane_local,
                           assembly.partition().ns_local * problem.ngrid_z),
                  adm::fft_transpose_scratch_count(assembly.partition(), problem.ngrid_z))
            << name;
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK) << name;
        ASSERT_EQ(with_padding.execute(), adm::ForcesStatus::OK) << name;
        ASSERT_EQ(trimmed.execute(), adm::ForcesStatus::OK) << name;
        EXPECT_LT(max_deviation(assembly.force_result(), problem.force_total),
                  tol * std::max(1.0, largest_magnitude(problem.force_total)))
            << name;
        // padding 行（含非法三元组/棒位置哨兵）不参与任何分项：与删掉同批行的对照逐位一致。
        EXPECT_EQ(max_deviation(with_padding.force_result(), trimmed.force_result()), 0.0) << name;
        for (const double value : with_padding.force_result()) {
            EXPECT_TRUE(std::isfinite(value)) << name;
        }
        // 场缓冲区尾部（padding 与 scratch padding 哨兵）必须原样保留：只写 active 行。
        for (std::size_t index = with_padding.active_rows(); index < with_padding.field_g().size();
             ++index) {
            EXPECT_EQ(with_padding.field_g()[index], Complex(SENTINEL, -SENTINEL)) << name;
        }
        for (std::size_t index = 0; index < with_padding.active_rows(); ++index) {
            EXPECT_NE(with_padding.field_g()[index], Complex(SENTINEL, -SENTINEL)) << name;
        }
        for (std::size_t index = local_rows; index < assembly.field_g().size(); ++index) {
            EXPECT_EQ(assembly.field_g()[index], Complex(SENTINEL, -SENTINEL)) << name;
        }
    }
}

TEST(ForcesAssembly, ZeroLocalRowRanksEnterCollectives) {
    // nx·ny < nrank ≤ nz：零本地 G 行 rank 仍须按同一顺序进入 NLCC 的 allreduce（否则死锁）。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("narrow_zero_row");
    Assembly assembly(problem, cd, Options{});
    const std::size_t local_zero = assembly.active_rows() == 0 ? 1U : 0U;
    std::size_t zero_ranks = 0;
    adm::allreduce(cd, &local_zero, &zero_ranks, 1);
    const std::size_t owners =
        std::min<std::size_t>(assembly.partition().ns_total, static_cast<std::size_t>(cd.size()));
    EXPECT_EQ(zero_ranks, static_cast<std::size_t>(cd.size()) - owners);
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    EXPECT_LT(max_deviation(assembly.force_result(), problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
}

TEST(ForcesAssembly, KbSphereRowsPartitionedWithoutDuplication) {
    // KB 核全归约 overlap/gradient：逐 k 的 G 行必须跨 rank 无重复无遗漏，否则各 ×P、力 ×P²。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const std::size_t size = static_cast<std::size_t>(cd.size());
    for (const std::string& name : case_names()) {
        const ForcesCase problem = load_case(name);
        Assembly assembly(problem, cd, Options{});
        ASSERT_EQ(assembly.kb_slice_count().size(), problem.kpoints.size()) << name;
        std::vector<std::size_t> gathered_start(size);
        std::vector<std::size_t> gathered_count(size);
        for (std::size_t ik = 0; ik < problem.kpoints.size(); ++ik) {
            const std::size_t ng = problem.kpoints[ik].gk.size() / 3;
            const std::size_t nband = problem.kpoints[ik].occupations.size();
            const std::size_t start = assembly.kb_slice_start()[ik];
            const std::size_t count = assembly.kb_slice_count()[ik];
            EXPECT_EQ(assembly.kb_local_vectors(ik).size(), 3 * count) << name;
            EXPECT_EQ(assembly.kb_local_wfc(ik).size(), nband * count) << name;
            EXPECT_LE(start + count, ng) << name;
            adm::allgather(cd, &start, 1, gathered_start.data());
            adm::allgather(cd, &count, 1, gathered_count.data());
            std::size_t covered = 0;
            for (std::size_t rank = 0; rank < size; ++rank) {
                EXPECT_EQ(gathered_start[rank], slice_start(ng, rank, size)) << name;
                if (rank + 1 < size) {
                    EXPECT_EQ(gathered_start[rank + 1], gathered_start[rank] + gathered_count[rank])
                        << name;
                }
                covered += gathered_count[rank];
            }
            EXPECT_EQ(covered, ng) << name;
            // 本地行内容与每带 wfc 行必须同序来自全局第 start+ig 行。
            for (std::size_t ig = 0; ig < count; ++ig) {
                for (std::size_t component = 0; component < 3; ++component) {
                    EXPECT_EQ(assembly.kb_local_vectors(ik)[ig * 3 + component],
                              problem.kpoints[ik].gk[(start + ig) * 3 + component])
                        << name;
                }
                for (std::size_t band = 0; band < nband; ++band) {
                    EXPECT_EQ(assembly.kb_local_wfc(ik)[band * count + ig],
                              problem.kpoints[ik].wfc[band * ng + start + ig])
                        << name;
                }
            }
        }
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK) << name;
        EXPECT_LT(max_deviation(assembly.force_result(), problem.force_total),
                  tol * std::max(1.0, largest_magnitude(problem.force_total)))
            << name;
    }
}

TEST(ForcesAssembly, ZeroLocalKbRowRanksEnterCollectives) {
    // 零本地 KB G 行 rank 仍须进同一批 allreduce（少进即挂死，跳过即漏项）。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    for (const std::string name : {"si_gamma", "h_multiprojector", "narrow_zero_row"}) {
        const ForcesCase problem = load_case(name);
        Options options;
        options.kb_rows_one_rank = true;
        Assembly assembly(problem, cd, options);
        std::size_t holders = 0;
        for (const std::size_t count : assembly.kb_slice_count()) {
            if (count > 0) {
                holders = 1;
            }
        }
        std::size_t global_holders = 0;
        adm::allreduce(cd, &holders, &global_holders, 1);
        EXPECT_EQ(global_holders, 1U) << name;
        if (cd.rank() != 0) {
            for (std::size_t ik = 0; ik < assembly.kb_slice_count().size(); ++ik) {
                EXPECT_EQ(assembly.kb_slice_count()[ik], 0U) << name;
                EXPECT_TRUE(assembly.kb_local_vectors(ik).empty()) << name;
            }
        }
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK) << name;
        EXPECT_LT(max_deviation(assembly.force_result(), problem.force_total),
                  tol * std::max(1.0, largest_magnitude(problem.force_total)))
            << name;
    }
}

TEST(ForcesAssembly, ReplicatedKbSphereRowsDetected) {
    // 负面对照：整球复制到每 rank（本卡修复前的夹具）必须被覆盖门与力门同时抓住。
    const adm::CommunicationDomain& cd = world();
    if (cd.size() == 1) {
        GTEST_SKIP() << "duplication is invisible at P=1";
    }
    const ForcesCase problem = load_case("si_gamma");
    Options options;
    options.kb_rows_replicated = true;
    Assembly assembly(problem, cd, options);
    ASSERT_EQ(assembly.kb_slice_count().size(), 1U);
    std::size_t local = assembly.kb_slice_count()[0];
    std::size_t covered = 0;
    adm::allreduce(cd, &local, &covered, 1);
    EXPECT_EQ(covered, static_cast<std::size_t>(cd.size()) * (problem.kpoints[0].gk.size() / 3));
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    const double deviation = max_deviation(assembly.force_result(), problem.force_total);
    const double scale = largest_magnitude(problem.force_total);
    if (cd.rank() == 0) {
        std::cout << "[ mutation replicated kb sphere ] dev=" << deviation << "  scale=" << scale
                  << std::endl;
    }
    EXPECT_GT(deviation, MUTATION_RELATIVE_GAP * scale);
}

// =================================================================================
// 5. 多投影子 NCPP（每原子 rank 5）+ NLCC presence
// =================================================================================
TEST(ForcesAssembly, MultiProjectorRankAndNlccSentinel) {
    const ForcesCase problem = load_case("h_multiprojector");
    const SpeciesBlock& block = problem.species.at(0);
    std::size_t s_channels = 0;
    for (const int angular : block.angular) {
        s_channels += angular == 0 ? 1U : 0U;
    }
    EXPECT_EQ(block.angular.size(), 3U);
    EXPECT_EQ(s_channels, 2U);
    // l = [0, 0, 1] ⇒ 每原子 (2·1 + 1·3) = 5 列（同 l 多投影子是 NCPP 常态）。
    EXPECT_EQ(adm::kb_column_rank(std::span<const int>(block.angular), problem.natom),
              5 * problem.natom);
    // 无 NLCC 的物种：golden core 为空，presence 记为 0（整袋无芯 ⇒ 跳过 NLCC 与 vxc FFT），
    // 而 total 仍与 Python 一致。
    EXPECT_TRUE(block.core.empty());
    EXPECT_EQ(largest_magnitude(problem.force_nlcc), 0.0);
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    Assembly assembly(problem, cd, Options{});
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    EXPECT_LT(max_deviation(assembly.force_result(), problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
}

// =================================================================================
// 6. 守卫 / 退化
// =================================================================================
TEST(ForcesAssembly, ContractGuards) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    // 逐物种 list（nspecies = 2）但空 species_index ⇒ MISSING_SPECIES_INDEX。
    {
        ForcesCase stripped = load_case("two_species_scatter");
        stripped.species_index.clear();
        Assembly assembly(stripped, cd, Options{});
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::MISSING_SPECIES_INDEX);
    }
    // 有 core 却给空 vxc slab ⇒ MISSING_VXC（不静默丢 NLCC 分项）。
    {
        ForcesCase problem = load_case("two_species_scatter");
        Options options;
        options.empty_vxc_slab = true;
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::MISSING_VXC);
    }
    // 输出 buffer 长度错 ⇒ BAD_SHAPE。
    {
        ForcesCase problem = load_case("two_species_scatter");
        Options options;
        options.force_result_shortfall = 1;
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_SHAPE);
    }
    // 非正体积 ⇒ BAD_VALUE。
    {
        ForcesCase problem = load_case("two_species_scatter");
        Options options;
        options.volume_scale = 0.0;
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_VALUE);
    }
    // 空 k 列表：KB 分项为 0，其余照常（合法退化、不崩、有限）。
    {
        ForcesCase problem = load_case("two_species_scatter");
        Options options;
        options.no_kpoints = true;
        Assembly assembly(problem, cd, options);
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
        const std::vector<double> force = assembly.force_result();
        const std::vector<double> expected =
            difference_of(problem.force_total, problem.force_nonlocal);
        EXPECT_LT(max_deviation(force, expected), tol * std::max(1.0, largest_magnitude(expected)));
        for (const double value : force) {
            EXPECT_TRUE(std::isfinite(value));
        }
    }
}

// =================================================================================
// 7. 装配层无新增分配 + scratch 脏值复用逐位一致 + 输出尾部哨兵
// =================================================================================
TEST(ForcesAssembly, NoAddedAllocationAndScratchReuse) {
    const adm::CommunicationDomain& cd = world();
    const ForcesCase problem = load_case("si_gamma");
    Options options;
    options.force_buffer_padding = 4; // 尾部哨兵
    Assembly assembly(problem, cd, options);
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK); // 预热（FFTW/MPI 首次惰性初始化）
    const std::vector<double> clean(assembly.forces().begin(), assembly.forces().end());

    adm::ForcesStatus status = adm::ForcesStatus::OK;
    std::size_t assembly_allocations = 0;
    {
        AllocationProbe probe;
        status = assembly.execute();
        assembly_allocations = probe.count();
    }
    EXPECT_EQ(status, adm::ForcesStatus::OK);
    // 对比基线＝同两次 fft_grid_to_g。
    std::size_t fft_allocations = 0;
    {
        AllocationProbe probe;
        assembly.execute_fft_pair();
        fft_allocations = probe.count();
    }
    if (cd.rank() == 0) {
        std::cout << "[ allocation probe ] assembly=" << assembly_allocations
                  << "  two_fft=" << fft_allocations << std::endl;
    }
    EXPECT_EQ(assembly_allocations, fft_allocations);
    // ADR-0079 D4 全零门：T005 int 镜像＋per-stick cursor＋校验腿 scratch 落地后，装配链与
    // 两次 FFT 的项目侧分配**绝对值为 0**（不再只是"装配不新增"；覆盖范围＝项目侧 operator new，
    // 不含 MPI/FFTW 内部）。
    EXPECT_EQ(assembly_allocations, 0U);
    EXPECT_EQ(fft_allocations, 0U);

    // 输出缓冲区尾部哨兵：内核只写 natom*3 行。
    for (std::size_t index = problem.natom * 3; index < assembly.force_result().size(); ++index) {
        EXPECT_EQ(assembly.force_result()[index], SENTINEL) << "tail " << index;
    }

    // 脏 scratch 复用：全部填 1e300 后重算，结果与干净运行**逐位**一致。
    assembly.poison_scratch();
    ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
    for (std::size_t index = 0; index < clean.size(); ++index) {
        EXPECT_EQ(assembly.force_result()[index], clean[index]) << "index " << index;
    }
    EXPECT_EQ(assembly.field_g().size(), assembly.mapping().nk * assembly.mapping().ngmax);
}

// =================================================================================
// 8. 归一化边界：单袋 = 全原子（标签无关）、逐分项单袋、非连续 scatter、presence 守卫
// =================================================================================
TEST(ForcesAssembly, SingleBagIgnoresSpeciesLabels) {
    // 回归：全部逐物种 list 外层长度 1 ⇒ 单袋覆盖全原子，标签值不参与契约（Python 同）。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("si_gamma");
    Options zero_labels;
    zero_labels.species_override.assign(problem.natom, 0);
    Options nonzero_labels;
    nonzero_labels.species_override.assign(problem.natom, 1);
    Options arbitrary_labels;
    arbitrary_labels.species_override = {3, -2};
    Options empty_labels;
    empty_labels.empty_species_index = true;

    Assembly zero(problem, cd, zero_labels);
    ASSERT_EQ(zero.execute(), adm::ForcesStatus::OK);
    for (const Options* options : {&nonzero_labels, &arbitrary_labels, &empty_labels}) {
        Assembly assembly(problem, cd, *options);
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
        EXPECT_EQ(max_deviation(assembly.force_result(), zero.force_result()), 0.0);
    }
    EXPECT_LT(max_deviation(zero.force_result(), problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
}

TEST(ForcesAssembly, CoreSingletonBagAppliesToAllAtoms) {
    // core 单袋（outer 长度 1）== 同数据逐物种复刻；若误当 "species 0" 只有一个原子受力。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    Options singleton;
    singleton.core_species = {1};
    Options replica;
    replica.core_species = {1, 1};
    Options no_core;
    no_core.clear_core_outer = true;

    Assembly reference(problem, cd, Options{});
    Assembly single(problem, cd, singleton);
    Assembly replicated(problem, cd, replica);
    Assembly absent(problem, cd, no_core);
    ASSERT_EQ(reference.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(single.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(replicated.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(absent.execute(), adm::ForcesStatus::OK);
    EXPECT_LT(max_deviation(reference.force_result(), problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
    // 整袋无芯 = golden total − golden NLCC（该例 species 0 本就无芯）。
    const std::vector<double> golden_without_core =
        difference_of(problem.force_total, problem.force_nlcc);
    EXPECT_LT(max_deviation(absent.force_result(), golden_without_core),
              tol * std::max(1.0, largest_magnitude(golden_without_core)));
    EXPECT_LT(max_deviation(single.force_result(), replicated.force_result()),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
    const std::vector<double> delta =
        difference_of(replicated.force_result(), absent.force_result());
    const std::vector<double> per_atom = largest_by_atom(delta, problem.natom);
    const double scale = largest_magnitude(problem.force_total);
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        EXPECT_GT(per_atom[atom], MUTATION_RELATIVE_GAP * scale) << "atom " << atom;
    }
}

TEST(ForcesAssembly, KbSingletonBagAppliesToAllAtoms) {
    // KB 单袋（outer 长度 1）== 同数据逐物种复刻（重复投影子/网格逐组一致 ⇒ 加法等价）。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    Options singleton;
    singleton.kb_species = {1};
    Options replica;
    replica.kb_species = {1, 1};
    Options no_kb;
    no_kb.empty_beta = true;

    Assembly reference(problem, cd, Options{});
    Assembly single(problem, cd, singleton);
    Assembly replicated(problem, cd, replica);
    Assembly absent(problem, cd, no_kb);
    ASSERT_EQ(reference.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(single.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(replicated.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(absent.execute(), adm::ForcesStatus::OK);
    EXPECT_LT(max_deviation(reference.force_result(), problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
    EXPECT_LT(max_deviation(single.force_result(), replicated.force_result()),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
    const std::vector<double> delta =
        difference_of(replicated.force_result(), absent.force_result());
    const std::vector<double> per_atom = largest_by_atom(delta, problem.natom);
    const double scale = largest_magnitude(problem.force_total);
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        EXPECT_GT(per_atom[atom], MUTATION_RELATIVE_GAP * scale) << "atom " << atom;
    }
}

TEST(ForcesAssembly, NoncontiguousSpeciesScatterViaPermutation) {
    // 置换后 species 组 [1,0,1] 不连续；力按置换映射回去必须一致（scatter 不依赖连续块）。
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    const std::array<std::size_t, 3> permutation = {1, 0, 2};
    const ForcesCase shuffled = permuted_atoms(problem, std::span<const std::size_t>(permutation));
    ASSERT_EQ(shuffled.species_index[0], 1);
    ASSERT_EQ(shuffled.species_index[1], 0);
    ASSERT_EQ(shuffled.species_index[2], 1);
    Assembly reference(problem, cd, Options{});
    Assembly permuted(shuffled, cd, Options{});
    ASSERT_EQ(reference.execute(), adm::ForcesStatus::OK);
    ASSERT_EQ(permuted.execute(), adm::ForcesStatus::OK);
    EXPECT_LT(max_deviation(reference.force_result(), problem.force_total),
              tol * std::max(1.0, largest_magnitude(problem.force_total)));
    double gap = 0.0;
    for (std::size_t atom = 0; atom < problem.natom; ++atom) {
        for (std::size_t component = 0; component < 3; ++component) {
            gap = std::max(gap, std::abs(permuted.forces()[atom * 3 + component] -
                                         reference.forces()[permutation[atom] * 3 + component]));
        }
    }
    if (cd.rank() == 0) {
        std::cout << "[ noncontiguous scatter ] gap=" << gap << std::endl;
    }
    EXPECT_LT(gap, tol * std::max(1.0, largest_magnitude(problem.force_total)));
}

TEST(ForcesAssembly, NormalizationBoundaryGuards) {
    const adm::CommunicationDomain& cd = world();
    const double tol = adm_test::select_tol(GOLDEN_SERIAL_TOL, GOLDEN_MPI_TOL);
    const ForcesCase problem = load_case("two_species_scatter");
    {
        Options options;
        options.presence_shortfall = 1; // presence 与 core 外层长度不符
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_SHAPE);
    }
    {
        Options options;
        options.presence_zero = true; // presence 说无芯却给非空 core
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_SHAPE);
    }
    {
        Options options;
        options.empty_vxc_slab = true; // 有芯缺 vxc：不静默丢 NLCC 分项
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::MISSING_VXC);
    }
    {
        Options options;
        options.nonfinite_volume = true;
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_VALUE);
    }
    {
        Options options;
        options.nonfinite_rho_slab = true;
        Assembly assembly(problem, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_VALUE);
    }
    {
        Options options;
        options.clear_core_outer = true; // 外层全无芯 = 合法退化（跳过 NLCC 与 vxc FFT）
        Assembly assembly(problem, cd, options);
        ASSERT_EQ(assembly.execute(), adm::ForcesStatus::OK);
        const std::vector<double> expected_no_nlcc =
            difference_of(problem.force_total, problem.force_nlcc);
        EXPECT_LT(max_deviation(assembly.force_result(), expected_no_nlcc),
                  tol * std::max(1.0, largest_magnitude(expected_no_nlcc)));
    }
    {
        // 单袋形态标签被忽略，但给出 species_index 时长度仍须 natom（shape 约束保留）。
        const ForcesCase single = load_case("si_gamma");
        Options options;
        options.species_override.assign(single.natom - 1, 1);
        Assembly assembly(single, cd, options);
        EXPECT_EQ(assembly.execute(), adm::ForcesStatus::BAD_SHAPE);
    }
}
