#include "adm/scf/potential.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <xc.h>
// libxc 7.x：泛函 id 宏（XC_LDA_X / XC_GGA_X_PBE 等）只在 xc_funcs.h，xc.h 不再顺带包含它
// （5.x 时 xc.h 自行 include 了 xc_funcs.h）。
#include <xc_funcs.h>

#include "adm/scf/bessel.h"

namespace adm {

namespace {

// 库仑因子 4π（e²=1、Hartree 原子单位）：vh = 4πρ/|G|²。与 Python 逐字一致。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;

// LDA 相关的真空判据：与 Python 逐字一致（occupied = rho > 1e-14），避免 rs → ∞。
constexpr double OCCUPIED_RHO_THRESHOLD = 1e-14;

// Perdew-Zunger (1981) 对 Ceperley-Alder 均匀电子气相关能的参数化（Hartree，e²=1）。
// 数值精确复制 `python/adm/scf/potential.py` 顶部常量；Python 侧是本内核的契约权威。
constexpr double PZ_A = 0.0311;
constexpr double PZ_B = -0.048;
constexpr double PZ_C = 0.0020;
constexpr double PZ_D = -0.0116;
constexpr double PZ_BETA1 = 1.0529;
constexpr double PZ_BETA2 = 0.3334;
constexpr double PZ_GAMMA = -0.1423;

// 交换常数 -(3/4)(3/π)^{1/3}（Hartree，e²=1）：ε_x = 该常数 · ρ^{1/3}。
// 数值 = -0.75·(3/π)^{1/3}（用 %.17g 离线求得，与 Python 的同一闭式只差最后一位舍入），
// 在此写成 constexpr 字面量以免逐格点重复求值；golden 对照（1e-12）会钉住它的正确性。
constexpr double EXCHANGE_PREFACTOR = -0.73855876638202234;

// libxc 求值块大小：每块 2×2 个 double 栈缓冲（4×256×8 = 8 KiB），内核因此**不做堆分配**
// （ADR-0019）。只影响 libxc 的调用次数，逐点结果与一整段调用逐位相同（libxc 的 LDA 求值
// 逐点独立，无跨点状态）。
constexpr std::size_t LIBXC_BLOCK_POINTS = 256;

// 自旋通道数的上限（共线 1/2；非共线 nspin=4 属 ADR-0008 预留，不在本内核）。它只决定
// 栈缓冲的大小：交错的 rho/vrho 块因此是 2·LIBXC_BLOCK_POINTS 个 double。
constexpr std::size_t LIBXC_SPIN_CHANNELS_MAX = 2;

// GGA 的 σ 分量数上限（nspin=2 的上三角 uu/ud/dd 是 3；nspin=1 只用 1）。它只决定栈缓冲的
// 大小：交错的 sigma/vsigma 块是 3·LIBXC_BLOCK_POINTS 个 double。
constexpr std::size_t LIBXC_SIGMA_CHANNELS_MAX = 3;

// 交给 libxc 的密度阈值：**0.0 = 关掉 libxc 自己的掩码**。照抄 1e-14 不行——实测 libxc 的
// LDA_X 把阈值作用在自旋缩放后的密度（ρ/2）上，会让 ρ ∈ (1e-14, 2e-14] 的交换能被打成 0
// 而相关能照算（~1.6e-5 假差）。真空语义只由本内核的 OCCUPIED_RHO_THRESHOLD 掩码定义。
constexpr double LIBXC_DENSITY_THRESHOLD = 0.0;

// 交给 libxc 的 σ 阈值：同样 0.0（σ 的语义只由本仓库的掩码/通量约定定义）。
constexpr double LIBXC_SIGMA_THRESHOLD = 0.0;

std::runtime_error functional_init_failure(int functional, int status) {
    return std::runtime_error("xc_func_init(id=" + std::to_string(functional) +
                              ") 失败（libxc 状态 " + std::to_string(status) + "）");
}

} // namespace

void calc_g_squared_kinetic(const PlanewaveParallelMapping& map,
                            std::span<const double, 9> reciprocal_lattice, std::span<double> g_cart,
                            std::span<double> g_squared, std::span<double> kinetic) {
    const std::size_t entry_count = map.nk * map.ngmax;
    assert(g_cart.size() == entry_count * 3 && "g_cart 须为 [nk*ngmax*3]");
    assert(g_squared.size() == entry_count && "g_squared 须为 [nk*ngmax]");
    assert(kinetic.size() == entry_count && "kinetic 须为 [nk*ngmax]");
    assert(map.g_miller_index.size() == entry_count * 3 && "Miller 指标表须覆盖 [nk*ngmax*3]");
    assert(map.ng_per_k.size() == map.nk && "每 k 计数须与 nk 一致");

    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const std::size_t row = pw_row_offset(map, ik);
        const std::size_t ng = map.ng_per_k[ik];
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            const std::size_t position = row + ig;
            double* cart = g_cart.data() + position * 3;
            if (ig >= ng) {
                // 尾部 padding 不携带物理量：显式置零，避免把上层残留值当成有效 G。
                cart[0] = 0.0;
                cart[1] = 0.0;
                cart[2] = 0.0;
                g_squared[position] = 0.0;
                kinetic[position] = 0.0;
                continue;
            }
            const std::int32_t* miller = map.g_miller_index.data() + position * 3;
            // g_cart[a] = Σ_i M_i · b_i[a]：reciprocal_lattice 行主序，第 i 行是 b_i。
            for (std::size_t component = 0; component < 3; ++component) {
                cart[component] =
                    static_cast<double>(miller[0]) * reciprocal_lattice[component] +
                    static_cast<double>(miller[1]) * reciprocal_lattice[3 + component] +
                    static_cast<double>(miller[2]) * reciprocal_lattice[6 + component];
            }
            const double squared = cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2];
            g_squared[position] = squared;
            kinetic[position] = 0.5 * squared;
        }
    }
}

void calc_k_shifted_kinetic(const PlanewaveParallelMapping& map,
                            std::span<const double, 9> reciprocal_lattice,
                            std::span<const double> k_cart, std::span<double> g_shifted,
                            std::span<double> g_squared, std::span<double> kinetic) {
    const std::size_t entry_count = map.nk * map.ngmax;
    assert(g_shifted.size() == entry_count * 3 && "g_shifted 须为 [nk*ngmax*3]");
    assert(g_squared.size() == entry_count && "g_squared 须为 [nk*ngmax]");
    assert(kinetic.size() == entry_count && "kinetic 须为 [nk*ngmax]");
    assert(map.g_miller_index.size() == entry_count * 3 && "Miller 指标表须覆盖 [nk*ngmax*3]");
    assert(map.ng_per_k.size() == map.nk && "每 k 计数须与 nk 一致");
    assert(k_cart.size() == map.nk * 3 && "k_cart 须为 [nk*3]");

    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const std::size_t row = pw_row_offset(map, ik);
        const std::size_t ng = map.ng_per_k[ik];
        const double* k_vector = k_cart.data() + ik * 3;
        for (std::size_t ig = 0; ig < map.ngmax; ++ig) {
            const std::size_t position = row + ig;
            double* shifted = g_shifted.data() + position * 3;
            if (ig >= ng) {
                // 尾部 padding 不携带物理量：显式置零（与 calc_g_squared_kinetic 同约定）。
                shifted[0] = 0.0;
                shifted[1] = 0.0;
                shifted[2] = 0.0;
                g_squared[position] = 0.0;
                kinetic[position] = 0.0;
                continue;
            }
            const std::int32_t* miller = map.g_miller_index.data() + position * 3;
            // (G+k)[a] = Σ_i M_i · b_i[a] + k[a]：reciprocal_lattice 行主序，第 i 行是 b_i。
            for (std::size_t component = 0; component < 3; ++component) {
                shifted[component] =
                    static_cast<double>(miller[0]) * reciprocal_lattice[component] +
                    static_cast<double>(miller[1]) * reciprocal_lattice[3 + component] +
                    static_cast<double>(miller[2]) * reciprocal_lattice[6 + component] +
                    k_vector[component];
            }
            const double squared =
                shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2];
            g_squared[position] = squared;
            kinetic[position] = 0.5 * squared;
        }
    }
}

void calc_vhartree(std::span<const std::complex<double>> rho_g, std::span<const double> g_squared,
                   std::span<std::complex<double>> vh_g) {
    assert(g_squared.size() == rho_g.size() && "g_squared 须与 rho_g 同长");
    assert(vh_g.size() == rho_g.size() && "vh_g 输出须与 rho_g 同长");

    for (std::size_t ig = 0; ig < rho_g.size(); ++ig) {
        // 判据与 Python 逐字一致（g2 > 0）：G=0（及任何非正模方）取 0，即库仑项的中性化。
        if (g_squared[ig] > 0.0) {
            vh_g[ig] = (COULOMB_FACTOR * rho_g[ig]) / g_squared[ig];
        } else {
            vh_g[ig] = std::complex<double>(0.0, 0.0);
        }
    }
}

void calc_exc_vxc_pz(std::span<const double> rho_slab, std::span<double> exc_slab,
                     std::span<double> vxc_slab) {
    assert(exc_slab.size() == rho_slab.size() && "exc_slab 输出须与 rho_slab 同长");
    assert(vxc_slab.size() == rho_slab.size() && "vxc_slab 输出须与 rho_slab 同长");

    for (std::size_t index = 0; index < rho_slab.size(); ++index) {
        const double rho = rho_slab[index];
        // 真空判据与 Python 逐字一致（occupied = rho > 1e-14）：rs → ∞ 无定义，两场取 0。
        // 写成 !(rho > 阈值) 而非 rho <= 阈值，使 NaN 也与 Python 同路（取 0）。
        if (!(rho > OCCUPIED_RHO_THRESHOLD)) {
            exc_slab[index] = 0.0;
            vxc_slab[index] = 0.0;
            continue;
        }

        const double rs = std::cbrt(3.0 / (COULOMB_FACTOR * rho)); // (3/(4πρ))^{1/3}，Bohr
        const double density_root = std::cbrt(rho);                // ρ^{1/3}
        const double exchange_energy = EXCHANGE_PREFACTOR * density_root;
        const double exchange_potential = (4.0 / 3.0) * exchange_energy;

        double correlation_energy = 0.0;
        double correlation_potential = 0.0;
        // 分支判据与 Python 逐字一致（low = rs < 1，其余走 rs >= 1 闭式）。
        if (rs < 1.0) {
            const double rs_logarithm = std::log(rs);
            correlation_energy = PZ_A * rs_logarithm + PZ_B + PZ_C * rs * rs_logarithm + PZ_D * rs;
            // v_c = ε_c - (rs/3)dε_c/drs 的等价闭式（与 Python 同一表达式）。
            correlation_potential = PZ_A * rs_logarithm + (PZ_B - PZ_A / 3.0) +
                                    (2.0 / 3.0) * PZ_C * rs * rs_logarithm +
                                    (2.0 * PZ_D - PZ_C) / 3.0 * rs;
        } else {
            const double rs_root = std::sqrt(rs);
            const double denominator = 1.0 + PZ_BETA1 * rs_root + PZ_BETA2 * rs;
            correlation_energy = PZ_GAMMA / denominator;
            const double numerator =
                1.0 + (7.0 / 6.0) * PZ_BETA1 * rs_root + (4.0 / 3.0) * PZ_BETA2 * rs;
            correlation_potential = correlation_energy * numerator / denominator;
        }

        // 调用方按 E_xc = ∫ρ ε_xc 积分（不是 ∫ρ v_xc）：本内核只产场。
        exc_slab[index] = exchange_energy + correlation_energy;
        vxc_slab[index] = exchange_potential + correlation_potential;
    }
}

void calc_exc_vxc_libxc(std::span<const double> rho_slab, std::span<double> exc_slab,
                        std::span<double> vxc_slab) {
    assert(exc_slab.size() == rho_slab.size() && "exc_slab 输出须与 rho_slab 同长");
    assert(vxc_slab.size() == rho_slab.size() && "vxc_slab 输出须与 rho_slab 同长");

    // xc_func 生命周期 = 每次调用 init/end 一对（首卡取简单正确；缓存须线程/MPI 安全，后置）。
    // 句柄是栈上 plain data，init 失败属环境/安装错误 → 抛出，不静默产出零场。
    xc_func_type exchange_functional{};
    const int exchange_status = xc_func_init(&exchange_functional, XC_LDA_X, XC_UNPOLARIZED);
    if (exchange_status != 0) {
        throw functional_init_failure(XC_LDA_X, exchange_status);
    }
    xc_func_type correlation_functional{};
    const int correlation_status =
        xc_func_init(&correlation_functional, XC_LDA_C_PZ, XC_UNPOLARIZED);
    if (correlation_status != 0) {
        xc_func_end(&exchange_functional);
        throw functional_init_failure(XC_LDA_C_PZ, correlation_status);
    }
    xc_func_set_dens_threshold(&exchange_functional, LIBXC_DENSITY_THRESHOLD);
    xc_func_set_dens_threshold(&correlation_functional, LIBXC_DENSITY_THRESHOLD);

    std::array<double, LIBXC_BLOCK_POINTS> exchange_energy{};
    std::array<double, LIBXC_BLOCK_POINTS> exchange_potential{};
    std::array<double, LIBXC_BLOCK_POINTS> correlation_energy{};
    std::array<double, LIBXC_BLOCK_POINTS> correlation_potential{};
    const std::size_t point_count = rho_slab.size();

    for (std::size_t begin = 0; begin < point_count; begin += LIBXC_BLOCK_POINTS) {
        const std::size_t block = std::min(LIBXC_BLOCK_POINTS, point_count - begin);
        const double* density = rho_slab.data() + begin;
        // 两个泛函各一次：x + c 的求和顺序在下面固定（exc = εx + εc、vxc = vx + vc）。
        xc_lda_exc_vxc(&exchange_functional, block, density, exchange_energy.data(),
                       exchange_potential.data());
        xc_lda_exc_vxc(&correlation_functional, block, density, correlation_energy.data(),
                       correlation_potential.data());
        for (std::size_t offset = 0; offset < block; ++offset) {
            // 掩码与 calc_exc_vxc_pz 逐字一致（!(ρ > 1e-14)）：真空取 0，NaN 也同路取 0。
            if (!(density[offset] > OCCUPIED_RHO_THRESHOLD)) {
                exc_slab[begin + offset] = 0.0;
                vxc_slab[begin + offset] = 0.0;
                continue;
            }
            exc_slab[begin + offset] = exchange_energy[offset] + correlation_energy[offset];
            vxc_slab[begin + offset] = exchange_potential[offset] + correlation_potential[offset];
        }
    }

    xc_func_end(&exchange_functional);
    xc_func_end(&correlation_functional);
}

void calc_exc_vxc_spin(int nspin, std::span<const double> rho_slab, std::span<double> exc_slab,
                       std::span<double> rho_derivative_slab) {
    // 运行期 nspin 校验必须在 xc_func_init **之前**：libxc 对 nspin ∉ {1,2} 直接 assert 中止
    // 进程（本地 5.2.3 实测 exit 134），不是可恢复错误（BL-gga-01 的已知限制在此修复）。
    if (nspin != XC_UNPOLARIZED && nspin != XC_POLARIZED) {
        throw std::invalid_argument(
            "calc_exc_vxc_spin: nspin 只支持 XC_UNPOLARIZED(1) / XC_POLARIZED(2)，收到 " +
            std::to_string(nspin));
    }
    // 尺寸同样在 init 之前校验：nspin=2 配 np 长的数组会让 libxc 越界读写（不是 abort，是 UB）。
    const std::size_t channel_count = static_cast<std::size_t>(nspin);
    const std::size_t point_count = exc_slab.size();
    if (rho_slab.size() != channel_count * point_count ||
        rho_derivative_slab.size() != rho_slab.size()) {
        throw std::invalid_argument(
            "calc_exc_vxc_spin: 要求 rho/vrho 长为 nspin·npt、exc 长为 npt；收到 nspin=" +
            std::to_string(nspin) + "、rho=" + std::to_string(rho_slab.size()) + "、exc=" +
            std::to_string(point_count) + "、vrho=" + std::to_string(rho_derivative_slab.size()));
    }

    // xc_func 生命周期 = 每次调用 init/end 一对（同 calc_exc_vxc_libxc 的首卡方案）。
    xc_func_type exchange_functional{};
    const int exchange_status = xc_func_init(&exchange_functional, XC_LDA_X, nspin);
    if (exchange_status != 0) {
        throw functional_init_failure(XC_LDA_X, exchange_status);
    }
    xc_func_type correlation_functional{};
    const int correlation_status = xc_func_init(&correlation_functional, XC_LDA_C_PZ, nspin);
    if (correlation_status != 0) {
        xc_func_end(&exchange_functional);
        throw functional_init_failure(XC_LDA_C_PZ, correlation_status);
    }
    // 防御 libxc 的维度契约漂移：init 已接受 nspin，但数组维度仍以 libxc 自己声明为准。
    if (exchange_functional.nspin != nspin || correlation_functional.nspin != nspin ||
        exchange_functional.dim.rho != nspin || correlation_functional.dim.rho != nspin) {
        xc_func_end(&exchange_functional);
        xc_func_end(&correlation_functional);
        throw std::runtime_error(
            "libxc 声明的 nspin / dim.rho 与请求的 nspin=" + std::to_string(nspin) + " 不一致");
    }
    xc_func_set_dens_threshold(&exchange_functional, LIBXC_DENSITY_THRESHOLD);
    xc_func_set_dens_threshold(&correlation_functional, LIBXC_DENSITY_THRESHOLD);

    // 交错布局：rho[point*nspin + channel]，vrho 同；zk 每格点一个（按总密度归一）。
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> exchange_energy{};
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> exchange_derivative{};
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> correlation_energy{};
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> correlation_derivative{};

    for (std::size_t begin = 0; begin < point_count; begin += LIBXC_BLOCK_POINTS) {
        const std::size_t block = std::min(LIBXC_BLOCK_POINTS, point_count - begin);
        const double* density = rho_slab.data() + begin * channel_count;
        // x + c 各一次；求和顺序固定（exc = εx + εc、vrho = vx + vc），与非极化内核一致。
        xc_lda_exc_vxc(&exchange_functional, block, density, exchange_energy.data(),
                       exchange_derivative.data());
        xc_lda_exc_vxc(&correlation_functional, block, density, correlation_energy.data(),
                       correlation_derivative.data());
        for (std::size_t offset = 0; offset < block; ++offset) {
            double total_density = 0.0;
            for (std::size_t channel = 0; channel < channel_count; ++channel) {
                total_density += density[offset * channel_count + channel];
            }
            // 真空判据用**总密度**（与非极化 ρ > 1e-14 在 nspin=1 时逐字一致）：掩码区内所有
            // 通道的势都置 0。libxc 的 dens_threshold 已关掉，真空语义只留这一处。
            if (!(total_density > OCCUPIED_RHO_THRESHOLD)) {
                exc_slab[begin + offset] = 0.0;
                for (std::size_t channel = 0; channel < channel_count; ++channel) {
                    rho_derivative_slab[(begin + offset) * channel_count + channel] = 0.0;
                }
                continue;
            }
            exc_slab[begin + offset] = exchange_energy[offset] + correlation_energy[offset];
            for (std::size_t channel = 0; channel < channel_count; ++channel) {
                const std::size_t interleaved = offset * channel_count + channel;
                rho_derivative_slab[(begin + offset) * channel_count + channel] =
                    exchange_derivative[interleaved] + correlation_derivative[interleaved];
            }
        }
    }

    xc_func_end(&exchange_functional);
    xc_func_end(&correlation_functional);
}

void calc_exc_vxc_gga(std::span<const double> rho_slab, std::span<const double> sigma_slab,
                      std::span<double> exc_slab, std::span<double> rho_derivative_slab,
                      std::span<double> sigma_derivative_slab) {
    assert(sigma_slab.size() == rho_slab.size() && "sigma_slab 须与 rho_slab 同长");
    assert(exc_slab.size() == rho_slab.size() && "exc_slab 输出须与 rho_slab 同长");
    assert(rho_derivative_slab.size() == rho_slab.size() &&
           "rho_derivative_slab 输出须与 rho_slab 同长");
    assert(sigma_derivative_slab.size() == rho_slab.size() &&
           "sigma_derivative_slab 输出须与 rho_slab 同长");

    xc_func_type exchange_functional{};
    const int exchange_status = xc_func_init(&exchange_functional, XC_GGA_X_PBE, XC_UNPOLARIZED);
    if (exchange_status != 0) {
        throw functional_init_failure(XC_GGA_X_PBE, exchange_status);
    }
    xc_func_type correlation_functional{};
    const int correlation_status =
        xc_func_init(&correlation_functional, XC_GGA_C_PBE, XC_UNPOLARIZED);
    if (correlation_status != 0) {
        xc_func_end(&exchange_functional);
        throw functional_init_failure(XC_GGA_C_PBE, correlation_status);
    }
    // 两个函数的密度/σ 掩码都关掉：真空语义只由本内核的 OCCUPIED_RHO_THRESHOLD 定义。
    xc_func_set_dens_threshold(&exchange_functional, LIBXC_DENSITY_THRESHOLD);
    xc_func_set_dens_threshold(&correlation_functional, LIBXC_DENSITY_THRESHOLD);
    xc_func_set_sigma_threshold(&exchange_functional, LIBXC_SIGMA_THRESHOLD);
    xc_func_set_sigma_threshold(&correlation_functional, LIBXC_SIGMA_THRESHOLD);

    std::array<double, LIBXC_BLOCK_POINTS> exchange_energy{};
    std::array<double, LIBXC_BLOCK_POINTS> exchange_vrho{};
    std::array<double, LIBXC_BLOCK_POINTS> exchange_vsigma{};
    std::array<double, LIBXC_BLOCK_POINTS> correlation_energy{};
    std::array<double, LIBXC_BLOCK_POINTS> correlation_vrho{};
    std::array<double, LIBXC_BLOCK_POINTS> correlation_vsigma{};
    const std::size_t point_count = rho_slab.size();

    for (std::size_t begin = 0; begin < point_count; begin += LIBXC_BLOCK_POINTS) {
        const std::size_t block = std::min(LIBXC_BLOCK_POINTS, point_count - begin);
        const double* density = rho_slab.data() + begin;
        const double* sigma = sigma_slab.data() + begin;
        // x + c 各一次；求和顺序固定（exc = εx + εc、vrho = vx + vc、vsigma = σx + σc）。
        xc_gga_exc_vxc(&exchange_functional, block, density, sigma, exchange_energy.data(),
                       exchange_vrho.data(), exchange_vsigma.data());
        xc_gga_exc_vxc(&correlation_functional, block, density, sigma, correlation_energy.data(),
                       correlation_vrho.data(), correlation_vsigma.data());
        for (std::size_t offset = 0; offset < block; ++offset) {
            // 掩码与 calc_exc_vxc_pz / calc_exc_vxc_libxc 逐字一致（!(ρ > 1e-14)）。
            if (!(density[offset] > OCCUPIED_RHO_THRESHOLD)) {
                exc_slab[begin + offset] = 0.0;
                rho_derivative_slab[begin + offset] = 0.0;
                sigma_derivative_slab[begin + offset] = 0.0;
                continue;
            }
            exc_slab[begin + offset] = exchange_energy[offset] + correlation_energy[offset];
            rho_derivative_slab[begin + offset] = exchange_vrho[offset] + correlation_vrho[offset];
            sigma_derivative_slab[begin + offset] =
                exchange_vsigma[offset] + correlation_vsigma[offset];
        }
    }

    xc_func_end(&exchange_functional);
    xc_func_end(&correlation_functional);
}

void calc_exc_vxc_gga(int nspin, std::span<const double> rho_slab,
                      std::span<const double> sigma_slab, std::span<double> exc_slab,
                      std::span<double> rho_derivative_slab,
                      std::span<double> sigma_derivative_slab) {
    // 运行期校验必须在 xc_func_init **之前**（libxc 对 nspin ∉ {1,2} 直接 assert 中止进程，
    // nspin=2 配 np 长数组则越界读写）；与 calc_exc_vxc_spin 同一策略。
    if (nspin != XC_UNPOLARIZED && nspin != XC_POLARIZED) {
        throw std::invalid_argument(
            "calc_exc_vxc_gga(nspin): nspin 只支持 XC_UNPOLARIZED(1) / XC_POLARIZED(2)，收到 " +
            std::to_string(nspin));
    }
    const std::size_t channel_count = static_cast<std::size_t>(nspin);
    // σ 的上三角分量数：nspin·(nspin+1)/2（1 / 3）。
    const std::size_t sigma_channel_count = channel_count * (channel_count + 1) / 2;
    const std::size_t point_count = exc_slab.size();
    if (rho_slab.size() != channel_count * point_count ||
        rho_derivative_slab.size() != rho_slab.size() ||
        sigma_slab.size() != sigma_channel_count * point_count ||
        sigma_derivative_slab.size() != sigma_slab.size()) {
        throw std::invalid_argument(
            "calc_exc_vxc_gga(nspin): 要求 rho/vrho 长为 nspin·npt、sigma/vsigma 长为 "
            "sigma_channels·npt、exc 长为 npt；收到 nspin=" +
            std::to_string(nspin) + "、rho=" + std::to_string(rho_slab.size()) + "、sigma=" +
            std::to_string(sigma_slab.size()) + "、exc=" + std::to_string(point_count) +
            "、vrho=" + std::to_string(rho_derivative_slab.size()) +
            "、vsigma=" + std::to_string(sigma_derivative_slab.size()));
    }

    xc_func_type exchange_functional{};
    const int exchange_status = xc_func_init(&exchange_functional, XC_GGA_X_PBE, nspin);
    if (exchange_status != 0) {
        throw functional_init_failure(XC_GGA_X_PBE, exchange_status);
    }
    xc_func_type correlation_functional{};
    const int correlation_status = xc_func_init(&correlation_functional, XC_GGA_C_PBE, nspin);
    if (correlation_status != 0) {
        xc_func_end(&exchange_functional);
        throw functional_init_failure(XC_GGA_C_PBE, correlation_status);
    }
    // 防御 libxc 的维度契约漂移：σ 的分量数由 libxc 自己声明的 dim.sigma 决定。
    if (exchange_functional.nspin != nspin || correlation_functional.nspin != nspin ||
        exchange_functional.dim.rho != nspin || correlation_functional.dim.rho != nspin ||
        exchange_functional.dim.sigma != static_cast<int>(sigma_channel_count) ||
        correlation_functional.dim.sigma != static_cast<int>(sigma_channel_count)) {
        xc_func_end(&exchange_functional);
        xc_func_end(&correlation_functional);
        throw std::runtime_error("libxc 声明的 nspin / dim.rho / dim.sigma 与请求的 nspin=" +
                                 std::to_string(nspin) + " 不一致");
    }
    xc_func_set_dens_threshold(&exchange_functional, LIBXC_DENSITY_THRESHOLD);
    xc_func_set_dens_threshold(&correlation_functional, LIBXC_DENSITY_THRESHOLD);
    xc_func_set_sigma_threshold(&exchange_functional, LIBXC_SIGMA_THRESHOLD);
    xc_func_set_sigma_threshold(&correlation_functional, LIBXC_SIGMA_THRESHOLD);

    // 交错布局：rho[point*nspin + channel]，sigma/vsigma[point*sigma_channels + component]；
    // zk 每格点一个（按总密度归一）。块缓冲是栈数组（ADR-0019：内核不做堆分配）。
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> exchange_energy{};
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> exchange_vrho{};
    std::array<double, LIBXC_SIGMA_CHANNELS_MAX * LIBXC_BLOCK_POINTS> exchange_vsigma{};
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> correlation_energy{};
    std::array<double, LIBXC_SPIN_CHANNELS_MAX * LIBXC_BLOCK_POINTS> correlation_vrho{};
    std::array<double, LIBXC_SIGMA_CHANNELS_MAX * LIBXC_BLOCK_POINTS> correlation_vsigma{};

    for (std::size_t begin = 0; begin < point_count; begin += LIBXC_BLOCK_POINTS) {
        const std::size_t block = std::min(LIBXC_BLOCK_POINTS, point_count - begin);
        const double* density = rho_slab.data() + begin * channel_count;
        const double* sigma = sigma_slab.data() + begin * sigma_channel_count;
        // x + c 各一次；求和顺序固定（exc = εx + εc、vrho = vx + vc、vsigma = σx + σc）。
        xc_gga_exc_vxc(&exchange_functional, block, density, sigma, exchange_energy.data(),
                       exchange_vrho.data(), exchange_vsigma.data());
        xc_gga_exc_vxc(&correlation_functional, block, density, sigma, correlation_energy.data(),
                       correlation_vrho.data(), correlation_vsigma.data());
        for (std::size_t offset = 0; offset < block; ++offset) {
            double total_density = 0.0;
            for (std::size_t channel = 0; channel < channel_count; ++channel) {
                total_density += density[offset * channel_count + channel];
            }
            // 真空判据用**总密度**（nspin=1 时与非极化版逐字一致）：掩码区内 exc 与所有通道的
            // vrho/vsigma 都置 0。libxc 的 dens/sigma 阈值已关掉，真空语义只留这一处。
            const bool occupied = total_density > OCCUPIED_RHO_THRESHOLD;
            exc_slab[begin + offset] =
                occupied ? exchange_energy[offset] + correlation_energy[offset] : 0.0;
            for (std::size_t channel = 0; channel < channel_count; ++channel) {
                const std::size_t interleaved = offset * channel_count + channel;
                rho_derivative_slab[(begin + offset) * channel_count + channel] =
                    occupied ? exchange_vrho[interleaved] + correlation_vrho[interleaved] : 0.0;
            }
            for (std::size_t component = 0; component < sigma_channel_count; ++component) {
                const std::size_t interleaved = offset * sigma_channel_count + component;
                sigma_derivative_slab[(begin + offset) * sigma_channel_count + component] =
                    occupied ? exchange_vsigma[interleaved] + correlation_vsigma[interleaved] : 0.0;
            }
        }
    }

    xc_func_end(&exchange_functional);
    xc_func_end(&correlation_functional);
}

void calc_vloc(std::span<const double> g_squared,
               std::span<const std::complex<double>> structure_factor,
               std::span<const double> grid_radius, std::span<const double> grid_weights,
               std::span<const double> local_radial, double volume, double valence_charge,
               std::span<double> radial_sum, std::span<double> form_factor,
               std::span<double> short_range, std::span<double> integrand,
               std::span<std::complex<double>> vloc_g) {
    const std::size_t grid_size = grid_radius.size();
    assert(grid_weights.size() == grid_size && "grid_weights 须与 grid_radius 同长");
    assert(local_radial.size() == grid_size && "local_radial 须与 grid_radius 同长");
    assert(short_range.size() == grid_size && "short_range scratch 须为 [nmesh]");
    assert(integrand.size() == grid_size && "integrand scratch 须为 [nmesh]");
    const std::size_t local_count = g_squared.size();
    assert(structure_factor.size() == local_count && "structure_factor 须与 g_squared 同长");
    assert(radial_sum.size() == local_count && "radial_sum scratch 须为 [ng]");
    assert(form_factor.size() == local_count && "form_factor scratch 须为 [ng]");
    assert(vloc_g.size() == local_count && "vloc_g 输出须与 g_squared 同长");

    // ① 短程化 r·V + Z·erf(r)（erf 的自变量是**裸 r**，Bohr；参数 1 是数值技巧，见头注释），
    //    同时把 integrand = short_range·r·rab 折好（径向变换只做 Σ integrand·j₀，不再乘权重），
    //    并顺带累加 G=0 的 α_Z = Σ r·(r·V + Z)·rab（**不含 erf**：那一项在 G=0 分支精确对消）。
    double zero_wavevector_average = 0.0;
    for (std::size_t index = 0; index < grid_size; ++index) {
        const double radius = grid_radius[index];
        const double weighted_local = radius * local_radial[index]; // r·V_loc(r)
        const double short_range_factor = std::erf(radius); // erf(裸 r)：短程化用的纯数值技巧
        short_range[index] = weighted_local + valence_charge * short_range_factor;
        integrand[index] = short_range[index] * radius * grid_weights[index];
        zero_wavevector_average += radius * (weighted_local + valence_charge) * grid_weights[index];
    }

    // ② g_norm = √|G|²（form_factor 缓冲先当工作区用，随后被 ③ 的 form factor 覆盖），
    //    再交给 07 的 l=0 径向变换：I(G) = Σ_k integrand_k·j₀(G·r_k)，逐 q O(1) 无稠密表。
    for (std::size_t index = 0; index < local_count; ++index) {
        form_factor[index] = std::sqrt(g_squared[index]);
    }
    calc_radial_bessel_transform(integrand, grid_radius, 0, form_factor, radial_sum);

    // ③ 加回解析尾：Z·erf(r)/r 的傅里叶变换是 Z·exp(−G²/4)/G²；G=0 取 α_Z（有限）。
    //    （Python 写 g_norm²，本实现直接用 g_squared，二者只差一次开方/平方的舍入。）
    for (std::size_t index = 0; index < local_count; ++index) {
        const double squared = g_squared[index];
        if (squared > 0.0) {
            form_factor[index] =
                radial_sum[index] - valence_charge * std::exp(-0.25 * squared) / squared;
        } else {
            form_factor[index] = zero_wavevector_average;
        }
    }

    // ④ 组装：V_loc(G) = (4π/Ω)·form_factor(G)·S(G)（S 是**单位权重**结构因子，非电荷权重）。
    const double prefactor = COULOMB_FACTOR / volume;
    for (std::size_t index = 0; index < local_count; ++index) {
        vloc_g[index] = (prefactor * form_factor[index]) * structure_factor[index];
    }
}

void calc_potential_grid(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const std::complex<double>> vh_g, std::span<const double> vxc_grid,
    std::span<const std::complex<double>> vloc_g, std::span<std::complex<double>> potential_grid,
    std::span<std::complex<double>> vxc_complex, std::span<std::complex<double>> vxc_g,
    Buffer<std::complex<double>>& slab_work, Buffer<std::complex<double>>& stick_work,
    Buffer<std::complex<double>>& send_buf, Buffer<std::complex<double>>& recv_buf,
    const Buffer<fftw_plan>& plans, std::span<char> taken_scratch,
    std::span<std::size_t> locals_scratch, std::span<std::size_t> count_scratch) {
    // 形状守卫（尺寸不符是 caller 程序错误；本头字段核同约定，void 无错误通道）。
    const std::size_t npt_loc = potential_grid.size();
    const std::size_t ng = vxc_g.size();
    assert(vxc_grid.size() == npt_loc && "vxc_grid 须与 potential_grid 同长 [npt_loc]");
    assert(vxc_complex.size() == npt_loc && "vxc_complex scratch 须为 [npt_loc]");
    assert(vh_g.size() == ng && "vh_g 须与 vxc_g 同长 [ng]");
    assert(vloc_g.size() == ng && "vloc_g 须与 vxc_g 同长 [ng]");
    assert(ng == map.nk * map.ngmax && "vxc_g 须为密度本地 G 数 [nk*ngmax]（不许超出契约长度）");

    // ① 实值 vxc(r) → 复数场（fft_grid_to_g 的输入口径；虚部恒 0）。
    for (std::size_t index = 0; index < npt_loc; ++index) {
        vxc_complex[index] = std::complex<double>(vxc_grid[index], 0.0);
    }

    // ② 正 FFT：vxc_g = fftn(vxc(r))/npt（G 空间）。
    fft_grid_to_g(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                  std::span<const std::complex<double>>(vxc_complex.data(), vxc_complex.size()),
                  vxc_g, slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch,
                  locals_scratch, count_scratch);

    // ③ G 空间三势求和，原位写回 vxc_g（→ V(G)，省一块 scratch）。求和序左结合
    //    (vh + vxc) + vloc，与 Python `vh_g + fft_grid_to_g(vxc) + vloc_g` 的求值结合一致。
    //    G=0 由上游钉死（vh[0]=0、vloc[0] 有限），本核不另做特殊处理。
    for (std::size_t index = 0; index < ng; ++index) {
        vxc_g[index] = (vh_g[index] + vxc_g[index]) + vloc_g[index];
    }

    // ④ 逆 FFT → V(r) = npt·ifftn(V(G))（与第一步共享同一组 plan/scratch，顺序使用）。
    fft_g_to_grid(cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
                  std::span<const std::complex<double>>(vxc_g.data(), vxc_g.size()), potential_grid,
                  slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch, locals_scratch,
                  count_scratch);
}

} // namespace adm
