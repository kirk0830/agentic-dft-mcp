#include "adm/scf/gf_projection.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>

#include "adm/scf/bessel.h"
#include "adm/scf/gf_spherical_harmonic.h"

namespace adm {
namespace {

constexpr double FOUR_PI = 4.0 * std::numbers::pi;

// (−i)^l 的精确取值（4 周期查表；避免 std::polar 引入三角函数舍入，l 只会是小整数）。
std::complex<double> minus_i_power(int exponent) {
    switch (((exponent % 4) + 4) % 4) {
    case 0:
        return {1.0, 0.0};
    case 1:
        return {0.0, -1.0};
    case 2:
        return {-1.0, 0.0};
    default:
        return {0.0, 1.0};
    }
}

// 校验用：消息只在失败路径构造（热路径成功时零堆分配，ADR-0019）。
void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(std::string("calc_gf_projection: ") + message);
    }
}

// 形状/取值/列序的前置校验。入库构建面不定义 NDEBUG（assert 保留），但绑定层与 Python 入口
// 可能面对任意输入，故这里显式拒绝而不是只靠 assert（卡面硬门：禁静默 stub）。
void validate_inputs(std::span<const double> radial_table, std::span<const int> angular_momenta,
                     std::span<const int> radial_indices, std::span<const double> atom_positions,
                     std::span<const double> g_shifted, std::span<const double> grid_radius,
                     std::span<const double> grid_weights, std::span<double> g_norm,
                     std::span<double> unit_vectors, std::span<double> integrand,
                     std::span<double> radial_fourier, std::span<double> harmonic,
                     std::span<std::complex<double>> projection) {
    require(g_shifted.size() % 3 == 0, "g_shifted 须为 [ng*3] 行主序");
    require(atom_positions.size() % 3 == 0, "atom_positions 须为 [atom_count*3] 行主序");
    require(angular_momenta.size() == radial_indices.size(),
            "angular_momenta 与 radial_indices 须同长（每通道一条元数据）");
    require(grid_radius.size() == grid_weights.size(), "grid_radius 与 grid_weights 须同长");

    const std::size_t ng = g_shifted.size() / 3;
    const std::size_t atom_count = atom_positions.size() / 3;
    const std::size_t channel_count = angular_momenta.size();
    const std::size_t grid_size = grid_radius.size();
    require(radial_table.size() == channel_count * grid_size,
            "radial_table 须为 [channel_count*grid_size] 行主序（每通道一张 r·f(r)）");
    require(g_norm.size() == ng && unit_vectors.size() == 3 * ng && radial_fourier.size() == ng &&
                harmonic.size() == ng,
            "g_norm/radial_fourier/harmonic 须长 ng、unit_vectors 须长 3*ng（scratch 契约）");
    require(integrand.size() == grid_size, "integrand 须长 grid_size（scratch 契约）");
    const std::size_t column_count = gf_column_count(angular_momenta, atom_count);
    require(projection.size() == ng * column_count,
            "projection 须为 (ng, column_count) 的连续缓冲");

    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        require(angular_momenta[channel] >= 0 && radial_indices[channel] >= 0,
                "angular_momenta 与 radial_indices 须非负");
        if (channel == 0) {
            continue;
        }
        const int previous_l = angular_momenta[channel - 1];
        const int previous_index = radial_indices[channel - 1];
        const bool ascending =
            angular_momenta[channel] > previous_l ||
            (angular_momenta[channel] == previous_l && radial_indices[channel] >= previous_index);
        require(ascending, "通道须按 (l, ζ) 升序（核内零分配，不重排乱序输入）");
    }
}

} // namespace

std::size_t gf_column_count(std::span<const int> angular_momenta, std::size_t atom_count) {
    std::size_t column_count = 0;
    for (const int angular_momentum : angular_momenta) {
        if (angular_momentum < 0) {
            throw std::invalid_argument("gf_column_count: angular_momenta 须非负");
        }
        column_count += static_cast<std::size_t>(2 * angular_momentum + 1) * atom_count;
    }
    return column_count;
}

void calc_gf_projection(std::span<const double> radial_table, std::span<const int> angular_momenta,
                        std::span<const int> radial_indices, std::span<const double> atom_positions,
                        std::span<const double> g_shifted, std::span<const double> grid_radius,
                        std::span<const double> grid_weights, std::span<double> g_norm,
                        std::span<double> unit_vectors, std::span<double> integrand,
                        std::span<double> radial_fourier, std::span<double> harmonic,
                        std::span<std::complex<double>> projection) {
    validate_inputs(radial_table, angular_momenta, radial_indices, atom_positions, g_shifted,
                    grid_radius, grid_weights, g_norm, unit_vectors, integrand, radial_fourier,
                    harmonic, projection);

    const std::size_t ng = g_shifted.size() / 3;
    const std::size_t atom_count = atom_positions.size() / 3;
    const std::size_t channel_count = angular_momenta.size();
    const std::size_t grid_size = grid_radius.size();
    const std::size_t column_count = gf_column_count(angular_momenta, atom_count);

    // |G+k| 与单位方向：零向量不归一化（方向留 (0,0,0)、不产生 0/0），
    // 角向核按 l ≥ 1 把它置零、l = 0 取各向同性常数（kb.h:104-106 先例）。
    for (std::size_t index = 0; index < ng; ++index) {
        const double vector_x = g_shifted[index * 3];
        const double vector_y = g_shifted[index * 3 + 1];
        const double vector_z = g_shifted[index * 3 + 2];
        const double norm =
            std::sqrt(vector_x * vector_x + vector_y * vector_y + vector_z * vector_z);
        g_norm[index] = norm;
        // 逐分量**直接除法**（不是乘 1/norm）：乘倒数的舍入会让轴对齐方向偏离精确的 1.0，
        // 使 sinθ = √(1−z²) 变成 ~1e-8 而非 0（H 用例实测暴露），柱上分量假非零。
        if (norm > 0.0) {
            unit_vectors[index * 3] = vector_x / norm;
            unit_vectors[index * 3 + 1] = vector_y / norm;
            unit_vectors[index * 3 + 2] = vector_z / norm;
        } else {
            unit_vectors[index * 3] = 0.0;
            unit_vectors[index * 3 + 1] = 0.0;
            unit_vectors[index * 3 + 2] = 0.0;
        }
    }

    std::size_t column = 0;
    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        const int angular_momentum = angular_momenta[channel];
        // 被积函数含**两个 r**：UPF 表存 r·f(r)（一个），∫r²f j_l dr 的测度再带一个，加 rab 权重。
        const double* radial = radial_table.data() + channel * grid_size;
        for (std::size_t grid_index = 0; grid_index < grid_size; ++grid_index) {
            integrand[grid_index] =
                radial[grid_index] * grid_radius[grid_index] * grid_weights[grid_index];
        }
        calc_radial_bessel_transform(integrand, grid_radius, angular_momentum, g_norm,
                                     radial_fourier);
        // 每通道 F 只算一次：下面全 m / 全原子共享同一张 radial_fourier。
        const std::complex<double> prefactor = FOUR_PI * minus_i_power(angular_momentum);
        for (int magnetic = -angular_momentum; magnetic <= angular_momentum; ++magnetic) {
            calc_gf_spherical_harmonic(angular_momentum, magnetic, unit_vectors, harmonic);
            for (std::size_t atom = 0; atom < atom_count; ++atom) {
                const double position_x = atom_positions[atom * 3];
                const double position_y = atom_positions[atom * 3 + 1];
                const double position_z = atom_positions[atom * 3 + 2];
                // 逐原子相位 e^{−i(G+k)·τ_a}（**负**相位，与库内 e^{−iG·r} 约定一致）。
                // m 在 atom 外层（列序要求），故相位按 (atom, m) 重算；比缓存整张
                // (ng, atom_count) 相位表省内存，也比按 atom 外层重算球谐便宜。
                for (std::size_t index = 0; index < ng; ++index) {
                    std::complex<double> value{0.0, 0.0};
                    // G+k = 0 且 l ≥ 1：取向无定义，列精确为 0（kb.h:104-106 先例）。
                    if (angular_momentum == 0 || g_norm[index] > 0.0) {
                        const double angle = g_shifted[index * 3] * position_x +
                                             g_shifted[index * 3 + 1] * position_y +
                                             g_shifted[index * 3 + 2] * position_z;
                        const std::complex<double> phase(std::cos(angle), -std::sin(angle));
                        const double amplitude = harmonic[index] * radial_fourier[index];
                        value = prefactor * amplitude * phase;
                    }
                    projection[index * column_count + column] = value;
                }
                ++column;
            }
        }
    }
}

} // namespace adm
