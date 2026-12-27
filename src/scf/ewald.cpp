#include "adm/scf/ewald.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>

#include "adm/parallel/comm_ops.h"
#include "adm/scf/structure_factor.h"

namespace adm {
namespace {

//: 库仑因子 4π（e² = 1、Hartree；与 scf/stress.cpp 同一约定）。
constexpr double COULOMB_FACTOR = 4.0 * std::numbers::pi;
//: α 选取规则（镜像 Python `_select_alpha`）。
constexpr double ALPHA_INITIAL = 2.90;
constexpr double ALPHA_STEP = 0.10;
constexpr double ALPHA_MINIMUM = 0.10;
constexpr double ERROR_TOLERANCE = 1e-7;
//: 实空间截断 r_max = 4/√α（erfc(4) ≈ 1.5e-8 已足够小）。
constexpr double RADIUS_FACTOR = 4.0;
//: r → 0 只出现在 R = 0 且 a = b，即被排除的自能项。
constexpr double DISTANCE_FLOOR = 1e-12;
//: 球面判据的浮点容差（恰在球面的分量不应因舍入被丢掉）。
constexpr double SPHERE_TOLERANCE = 1e-12;

bool is_finite(double value) {
    return std::isfinite(value);
}

bool is_positive_finite(double value) {
    return std::isfinite(value) && value > 0.0;
}

double row_norm(const double* row) {
    return std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
}

//: 倒格基矢行 b = 2π·A^{-T}（行主序 [9]）与体积 Ω = |det A|；退化/非有限返回 false。
bool build_reciprocal(std::span<const double> cell, std::array<double, 9>& reciprocal,
                      double& volume) {
    if (cell.size() != 9) {
        return false;
    }
    const double determinant = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                               cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                               cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
    if (!is_finite(determinant) || !(std::abs(determinant) > 0.0)) {
        return false;
    }
    std::array<double, 9> inverse{};
    inverse[0] = (cell[4] * cell[8] - cell[5] * cell[7]) / determinant;
    inverse[1] = (cell[2] * cell[7] - cell[1] * cell[8]) / determinant;
    inverse[2] = (cell[1] * cell[5] - cell[2] * cell[4]) / determinant;
    inverse[3] = (cell[5] * cell[6] - cell[3] * cell[8]) / determinant;
    inverse[4] = (cell[0] * cell[8] - cell[2] * cell[6]) / determinant;
    inverse[5] = (cell[2] * cell[3] - cell[0] * cell[5]) / determinant;
    inverse[6] = (cell[3] * cell[7] - cell[4] * cell[6]) / determinant;
    inverse[7] = (cell[1] * cell[6] - cell[0] * cell[7]) / determinant;
    inverse[8] = (cell[0] * cell[4] - cell[1] * cell[3]) / determinant;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            reciprocal[row * 3 + column] = 2.0 * std::numbers::pi * inverse[column * 3 + row];
        }
    }
    volume = std::abs(determinant);
    return is_positive_finite(volume);
}

std::array<int, 3> g_half_widths(std::span<const double> cell, double g_max) {
    std::array<int, 3> half_width{};
    for (std::size_t row = 0; row < 3; ++row) {
        half_width[row] = static_cast<int>(
            std::ceil(g_max * row_norm(cell.data() + row * 3) / (2.0 * std::numbers::pi)));
    }
    return half_width;
}

std::array<int, 3> pair_widths(const std::array<double, 9>& reciprocal, double alpha) {
    const double radius_max = RADIUS_FACTOR / std::sqrt(alpha);
    std::array<int, 3> width{};
    for (std::size_t row = 0; row < 3; ++row) {
        width[row] = static_cast<int>(std::ceil(radius_max * row_norm(reciprocal.data() + row * 3) /
                                                (2.0 * std::numbers::pi)));
    }
    return width;
}

std::size_t count_triples(const std::array<int, 3>& half_width) {
    std::size_t count = 1;
    for (const int width : half_width) {
        count *= static_cast<std::size_t>(2 * width + 1);
    }
    return count;
}

//: 块切分：第 rank 个 rank 拿全局索引 [total·rank/size, total·(rank+1)/size)（不复制）。
void block_bounds(std::size_t total, int rank, int nrank, std::size_t& start, std::size_t& stop) {
    const std::size_t numerator = static_cast<std::size_t>(rank);
    const std::size_t denominator = static_cast<std::size_t>(nrank);
    start = total * numerator / denominator;
    stop = total * (numerator + 1) / denominator;
}

bool finite_values(std::span<const double> values) {
    for (const double value : values) {
        if (!is_finite(value)) {
            return false;
        }
    }
    return true;
}

//: 倒格矢分量：g_cart = Σ_d triple_d·reciprocal[d]（triple 为整数三元组）。
void write_g_vector(const std::array<int, 3>& triple, const std::array<double, 9>& reciprocal,
                    double* g_row) {
    for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
        g_row[coordinate] = static_cast<double>(triple[0]) * reciprocal[coordinate] +
                            static_cast<double>(triple[1]) * reciprocal[3 + coordinate] +
                            static_cast<double>(triple[2]) * reciprocal[6 + coordinate];
    }
}

double squared_norm(const double* g_row) {
    return g_row[0] * g_row[0] + g_row[1] * g_row[1] + g_row[2] * g_row[2];
}

//: G 块枚举：两遍（count → fill），只写本 rank 的全局索引块；无通信、零分配。
EwaldStatus enumerate_g_block(const CommunicationDomain& cd, std::span<const double> cell,
                              std::span<const double> atom_positions,
                              std::span<const double> charges,
                              const std::array<double, 9>& reciprocal, double g_max,
                              std::span<double> g_cart, std::span<double> g_squared,
                              std::span<std::complex<double>> charge_structure_factor,
                              std::size_t& local_count) {
    const std::array<int, 3> half_width = g_half_widths(cell, g_max);
    const double limit = g_max * (1.0 + SPHERE_TOLERANCE);
    const double threshold = limit * limit;
    std::array<double, 3> g_row{};
    const auto is_inside = [&](const std::array<int, 3>& triple) {
        write_g_vector(triple, reciprocal, g_row.data());
        return squared_norm(g_row.data()) <= threshold;
    };

    std::size_t total_count = 0;
    for (int offset_i = -half_width[0]; offset_i <= half_width[0]; ++offset_i) {
        for (int offset_j = -half_width[1]; offset_j <= half_width[1]; ++offset_j) {
            for (int offset_k = -half_width[2]; offset_k <= half_width[2]; ++offset_k) {
                total_count += is_inside({offset_i, offset_j, offset_k}) ? 1U : 0U;
            }
        }
    }
    std::size_t local_start = 0;
    std::size_t local_stop = 0;
    block_bounds(total_count, cd.rank(), cd.size(), local_start, local_stop);
    if (local_stop - local_start > g_cart.size() / 3) {
        return EwaldStatus::BAD_SHAPE;
    }

    std::size_t global_index = 0;
    std::size_t local_index = 0;
    for (int offset_i = -half_width[0]; offset_i <= half_width[0]; ++offset_i) {
        for (int offset_j = -half_width[1]; offset_j <= half_width[1]; ++offset_j) {
            for (int offset_k = -half_width[2]; offset_k <= half_width[2]; ++offset_k) {
                if (!is_inside({offset_i, offset_j, offset_k})) {
                    continue;
                }
                if (global_index >= local_start && global_index < local_stop) {
                    double* target = g_cart.data() + local_index * 3;
                    target[0] = g_row[0];
                    target[1] = g_row[1];
                    target[2] = g_row[2];
                    g_squared[local_index] = squared_norm(g_row.data());
                    ++local_index;
                }
                ++global_index;
            }
        }
    }
    local_count = local_index;
    if (local_count > 0) {
        // 电荷权重结构因子（负相位；|S_Z|² 与 Python 正相位约定相同）。
        calc_structure_factor(g_cart.first(local_count * 3), atom_positions,
                              charge_structure_factor.first(local_count), charges);
    }
    return EwaldStatus::OK;
}

//: pair 块枚举：两遍（count → fill），只写本 rank 的全局索引块；无通信、零分配。
EwaldStatus enumerate_pair_block(const CommunicationDomain& cd, std::span<const double> cell,
                                 std::span<const double> atom_positions,
                                 std::span<const double> charges,
                                 const std::array<double, 9>& reciprocal, double alpha,
                                 std::span<double> pair_vectors, std::span<double> pair_distances,
                                 std::span<double> pair_charge_products, std::size_t& local_count) {
    const std::array<int, 3> width = pair_widths(reciprocal, alpha);
    const double radius_max = RADIUS_FACTOR / std::sqrt(alpha);
    const std::size_t natom = atom_positions.size() / 3;
    std::array<double, 3> translation{};
    std::array<double, 3> delta{};
    const auto keep = [&](double distance) {
        return distance > DISTANCE_FLOOR && distance <= radius_max;
    };

    std::size_t total_count = 0;
    for (int offset_i = -width[0]; offset_i <= width[0]; ++offset_i) {
        for (int offset_j = -width[1]; offset_j <= width[1]; ++offset_j) {
            for (int offset_k = -width[2]; offset_k <= width[2]; ++offset_k) {
                for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                    translation[coordinate] = static_cast<double>(offset_i) * cell[coordinate] +
                                              static_cast<double>(offset_j) * cell[3 + coordinate] +
                                              static_cast<double>(offset_k) * cell[6 + coordinate];
                }
                for (std::size_t atom_i = 0; atom_i < natom; ++atom_i) {
                    for (std::size_t atom_j = 0; atom_j < natom; ++atom_j) {
                        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                            delta[coordinate] = translation[coordinate] +
                                                atom_positions[atom_i * 3 + coordinate] -
                                                atom_positions[atom_j * 3 + coordinate];
                        }
                        total_count += keep(std::sqrt(squared_norm(delta.data()))) ? 1U : 0U;
                    }
                }
            }
        }
    }
    std::size_t local_start = 0;
    std::size_t local_stop = 0;
    block_bounds(total_count, cd.rank(), cd.size(), local_start, local_stop);
    if (local_stop - local_start > pair_vectors.size() / 3) {
        return EwaldStatus::BAD_SHAPE;
    }

    std::size_t global_index = 0;
    std::size_t local_index = 0;
    for (int offset_i = -width[0]; offset_i <= width[0]; ++offset_i) {
        for (int offset_j = -width[1]; offset_j <= width[1]; ++offset_j) {
            for (int offset_k = -width[2]; offset_k <= width[2]; ++offset_k) {
                for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                    translation[coordinate] = static_cast<double>(offset_i) * cell[coordinate] +
                                              static_cast<double>(offset_j) * cell[3 + coordinate] +
                                              static_cast<double>(offset_k) * cell[6 + coordinate];
                }
                for (std::size_t atom_i = 0; atom_i < natom; ++atom_i) {
                    for (std::size_t atom_j = 0; atom_j < natom; ++atom_j) {
                        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                            delta[coordinate] = translation[coordinate] +
                                                atom_positions[atom_i * 3 + coordinate] -
                                                atom_positions[atom_j * 3 + coordinate];
                        }
                        const double distance = std::sqrt(squared_norm(delta.data()));
                        if (!keep(distance)) {
                            continue;
                        }
                        if (global_index >= local_start && global_index < local_stop) {
                            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                                pair_vectors[local_index * 3 + coordinate] = delta[coordinate];
                            }
                            pair_distances[local_index] = distance;
                            pair_charge_products[local_index] = charges[atom_i] * charges[atom_j];
                            ++local_index;
                        }
                        ++global_index;
                    }
                }
            }
        }
    }
    local_count = local_index;
    return EwaldStatus::OK;
}

//: 输入/scratch 形状与数值的统一校验（各 rank 必须在任何集合通信之前通过）。
EwaldStatus
validate_energy_inputs(std::span<const double> cell, std::span<const double> atom_positions,
                       std::span<const double> charges, double cutoff_rho_hartree, double alpha,
                       std::span<const double> g_cart, std::span<const double> g_squared,
                       std::span<std::complex<double>> charge_structure_factor,
                       std::span<const double> pair_vectors, std::span<const double> pair_distances,
                       std::span<const double> pair_charge_products) {
    if (cell.size() != 9 || atom_positions.size() % 3 != 0 ||
        charges.size() != atom_positions.size() / 3 || g_cart.size() % 3 != 0 ||
        g_squared.size() != g_cart.size() / 3 ||
        charge_structure_factor.size() != g_squared.size() || pair_vectors.size() % 3 != 0 ||
        pair_distances.size() != pair_vectors.size() / 3 ||
        pair_charge_products.size() != pair_distances.size()) {
        return EwaldStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(cutoff_rho_hartree) || !finite_values(atom_positions) ||
        !finite_values(charges)) {
        return EwaldStatus::BAD_VALUE;
    }
    // alpha ≤ 0 或 NaN ⇒ 自动搜索；显式 alpha 必须是正有限值（+∞ 拒绝）。
    if (alpha > 0.0 && !is_finite(alpha)) {
        return EwaldStatus::BAD_VALUE;
    }
    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume)) {
        return EwaldStatus::BAD_VALUE;
    }
    return EwaldStatus::OK;
}

//: 力内核的输入/scratch 校验（无 pair 列表：实空间力自建流式循环）。形状先于集合通信。
EwaldStatus
validate_force_inputs(std::span<const double> cell, std::span<const double> atom_positions,
                      std::span<const double> charges, double cutoff_rho_hartree, double alpha,
                      std::span<const double> g_cart, std::span<const double> g_squared,
                      std::span<std::complex<double>> charge_structure_factor,
                      std::span<const double> force_work, std::span<const double> force_result) {
    if (cell.size() != 9 || atom_positions.size() % 3 != 0 ||
        charges.size() != atom_positions.size() / 3 || g_cart.size() % 3 != 0 ||
        g_squared.size() != g_cart.size() / 3 ||
        charge_structure_factor.size() != g_squared.size() ||
        force_work.size() != atom_positions.size() ||
        force_result.size() != atom_positions.size()) {
        return EwaldStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(cutoff_rho_hartree) || !finite_values(atom_positions) ||
        !finite_values(charges)) {
        return EwaldStatus::BAD_VALUE;
    }
    if (alpha > 0.0 && !is_finite(alpha)) {
        return EwaldStatus::BAD_VALUE;
    }
    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume)) {
        return EwaldStatus::BAD_VALUE;
    }
    return EwaldStatus::OK;
}

} // namespace

EwaldStatus select_ewald_alpha(double charge_total, double g_max, double& alpha_result) {
    if (!is_finite(charge_total) || !is_positive_finite(g_max)) {
        return EwaldStatus::BAD_VALUE;
    }
    double alpha = ALPHA_INITIAL;
    while (true) {
        // 浮点累减会让最后一步 0.20−0.10 落到 0.0999…<0.10：把边界档钳回字面值再评估。
        if (alpha < ALPHA_MINIMUM) {
            alpha = ALPHA_MINIMUM;
        }
        const double tail = std::erfc(g_max / (2.0 * std::sqrt(alpha)));
        const double error =
            2.0 * charge_total * charge_total * std::sqrt(2.0 * alpha / std::numbers::pi) * tail;
        if (error < ERROR_TOLERANCE) {
            alpha_result = alpha;
            return EwaldStatus::OK;
        }
        if (alpha == ALPHA_MINIMUM) {
            return EwaldStatus::ALPHA_NOT_FOUND;
        }
        alpha -= ALPHA_STEP;
    }
}

std::size_t ewald_g_capacity(std::span<const double> cell, double cutoff_rho_hartree) {
    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume) || !is_positive_finite(cutoff_rho_hartree)) {
        return 0;
    }
    return count_triples(g_half_widths(cell, std::sqrt(2.0 * cutoff_rho_hartree)));
}

std::size_t ewald_pair_capacity(std::span<const double> cell, double alpha, std::size_t natom) {
    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume) || !is_positive_finite(alpha) || natom == 0) {
        return 0;
    }
    return count_triples(pair_widths(reciprocal, alpha)) * natom * natom;
}

EwaldStatus enumerate_ewald_g(const CommunicationDomain& cd, std::span<const double> cell,
                              std::span<const double> atom_positions,
                              std::span<const double> charges, double cutoff_rho_hartree,
                              std::span<double> g_cart, std::span<double> g_squared,
                              std::span<std::complex<double>> charge_structure_factor,
                              std::size_t& local_count) {
    if (cell.size() != 9 || atom_positions.size() % 3 != 0 ||
        charges.size() != atom_positions.size() / 3 || g_cart.size() % 3 != 0 ||
        g_squared.size() != g_cart.size() / 3 ||
        charge_structure_factor.size() != g_squared.size()) {
        return EwaldStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(cutoff_rho_hartree) || !finite_values(atom_positions) ||
        !finite_values(charges)) {
        return EwaldStatus::BAD_VALUE;
    }
    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume)) {
        return EwaldStatus::BAD_VALUE;
    }
    const double g_max = std::sqrt(2.0 * cutoff_rho_hartree);
    return enumerate_g_block(cd, cell, atom_positions, charges, reciprocal, g_max, g_cart,
                             g_squared, charge_structure_factor, local_count);
}

EwaldStatus enumerate_ewald_pairs(const CommunicationDomain& cd, std::span<const double> cell,
                                  std::span<const double> atom_positions,
                                  std::span<const double> charges, double alpha,
                                  std::span<double> pair_vectors, std::span<double> pair_distances,
                                  std::span<double> pair_charge_products,
                                  std::size_t& local_count) {
    if (cell.size() != 9 || atom_positions.size() % 3 != 0 ||
        charges.size() != atom_positions.size() / 3 || pair_vectors.size() % 3 != 0 ||
        pair_distances.size() != pair_vectors.size() / 3 ||
        pair_charge_products.size() != pair_distances.size()) {
        return EwaldStatus::BAD_SHAPE;
    }
    if (!is_positive_finite(alpha) || !finite_values(atom_positions) || !finite_values(charges)) {
        return EwaldStatus::BAD_VALUE;
    }
    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume)) {
        return EwaldStatus::BAD_VALUE;
    }
    return enumerate_pair_block(cd, cell, atom_positions, charges, reciprocal, alpha, pair_vectors,
                                pair_distances, pair_charge_products, local_count);
}

EwaldStatus calc_ewald_energy(const CommunicationDomain& cd, std::span<const double> cell,
                              std::span<const double> atom_positions,
                              std::span<const double> charges, double cutoff_rho_hartree,
                              double alpha, std::span<double> g_cart, std::span<double> g_squared,
                              std::span<std::complex<double>> charge_structure_factor,
                              std::span<double> pair_vectors, std::span<double> pair_distances,
                              std::span<double> pair_charge_products, double& energy_result) {
    const EwaldStatus valid = validate_energy_inputs(
        cell, atom_positions, charges, cutoff_rho_hartree, alpha, g_cart, g_squared,
        charge_structure_factor, pair_vectors, pair_distances, pair_charge_products);
    if (valid != EwaldStatus::OK) {
        return valid;
    }

    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume)) {
        return EwaldStatus::BAD_VALUE;
    }
    double charge_total = 0.0;
    double charge_squares = 0.0;
    for (const double charge : charges) {
        charge_total += charge;
        charge_squares += charge * charge;
    }
    const double g_max = std::sqrt(2.0 * cutoff_rho_hartree);
    double splitting = alpha;
    if (!(splitting > 0.0)) {
        const EwaldStatus selected = select_ewald_alpha(charge_total, g_max, splitting);
        if (selected != EwaldStatus::OK) {
            return selected;
        }
    }

    std::size_t g_count = 0;
    EwaldStatus status = enumerate_g_block(cd, cell, atom_positions, charges, reciprocal, g_max,
                                           g_cart, g_squared, charge_structure_factor, g_count);
    if (status != EwaldStatus::OK) {
        return status;
    }
    std::size_t pair_count = 0;
    status = enumerate_pair_block(cd, cell, atom_positions, charges, reciprocal, splitting,
                                  pair_vectors, pair_distances, pair_charge_products, pair_count);
    if (status != EwaldStatus::OK) {
        return status;
    }

    const double inverse_volume = 1.0 / volume;
    const double reciprocal_factor = COULOMB_FACTOR * inverse_volume;
    double local_sum = 0.0;
    for (std::size_t ig = 0; ig < g_count; ++ig) {
        const double squared = g_squared[ig];
        if (!(squared > 0.0)) {
            continue; // G = 0 的 1/G² 发散由背景项接管。
        }
        local_sum += reciprocal_factor * std::norm(charge_structure_factor[ig]) *
                     std::exp(-0.25 * squared / splitting) / squared;
    }
    const double root_alpha = std::sqrt(splitting);
    for (std::size_t pair_index = 0; pair_index < pair_count; ++pair_index) {
        const double distance = pair_distances[pair_index];
        local_sum += pair_charge_products[pair_index] * std::erfc(root_alpha * distance) / distance;
    }
    double global_sum = 0.0;
    allreduce(cd, &local_sum, &global_sum, 1);

    const double background = reciprocal_factor * charge_total * charge_total / (4.0 * splitting);
    const double self_energy = 2.0 * std::sqrt(splitting / std::numbers::pi) * charge_squares;
    energy_result = 0.5 * (global_sum - background - self_energy);
    return EwaldStatus::OK;
}

EwaldStatus calc_force_ewald(const CommunicationDomain& cd, std::span<const double> cell,
                             std::span<const double> atom_positions,
                             std::span<const double> charges, double cutoff_rho_hartree,
                             double alpha, std::span<double> g_cart, std::span<double> g_squared,
                             std::span<std::complex<double>> charge_structure_factor,
                             std::span<double> force_work, std::span<double> force_result) {
    const EwaldStatus valid =
        validate_force_inputs(cell, atom_positions, charges, cutoff_rho_hartree, alpha, g_cart,
                              g_squared, charge_structure_factor, force_work, force_result);
    if (valid != EwaldStatus::OK) {
        return valid;
    }

    std::array<double, 9> reciprocal{};
    double volume = 0.0;
    if (!build_reciprocal(cell, reciprocal, volume)) {
        return EwaldStatus::BAD_VALUE;
    }
    const std::size_t natom = atom_positions.size() / 3;
    double charge_total = 0.0;
    for (const double charge : charges) {
        charge_total += charge;
    }
    const double g_max = std::sqrt(2.0 * cutoff_rho_hartree);
    double splitting = alpha;
    if (!(splitting > 0.0)) {
        const EwaldStatus selected = select_ewald_alpha(charge_total, g_max, splitting);
        if (selected != EwaldStatus::OK) {
            return selected;
        }
    }

    std::fill(force_work.begin(), force_work.end(), 0.0);

    // ---- 倒空间：∂Σ_G/∂τ_a（负相位 S_Z' + (−iG)e^{−iG·τ_a}；与能量侧同一 G 球）。
    std::size_t g_count = 0;
    EwaldStatus status = enumerate_g_block(cd, cell, atom_positions, charges, reciprocal, g_max,
                                           g_cart, g_squared, charge_structure_factor, g_count);
    if (status != EwaldStatus::OK) {
        return status;
    }
    const double reciprocal_factor = COULOMB_FACTOR / volume;
    for (std::size_t ig = 0; ig < g_count; ++ig) {
        const double squared = g_squared[ig];
        if (!(squared > 0.0)) {
            continue; // G = 0：−iG = 0 且 1/G² 发散，物理上由背景项接管。
        }
        const double damping = std::exp(-0.25 * squared / splitting) / squared;
        const std::complex<double> conjugate = std::conj(charge_structure_factor[ig]);
        const double* g_row = g_cart.data() + ig * 3;
        for (std::size_t atom = 0; atom < natom; ++atom) {
            const double* position = atom_positions.data() + atom * 3;
            const double theta =
                g_row[0] * position[0] + g_row[1] * position[1] + g_row[2] * position[2];
            const std::complex<double> phase(std::cos(theta), -std::sin(theta)); // e^{−iG·τ_a}
            const double imaginary = (conjugate * phase).imag();
            const double scale = 2.0 * charges[atom] * damping * reciprocal_factor * imaginary;
            double* target = force_work.data() + atom * 3;
            target[0] += scale * g_row[0];
            target[1] += scale * g_row[1];
            target[2] += scale * g_row[2];
        }
    }

    // ---- 实空间：∂Σ_R/∂τ_a（自建 (translation,a,b) 流式循环，按 translation 块切分）。
    const std::array<int, 3> width = pair_widths(reciprocal, splitting);
    const std::size_t translation_total = count_triples(width);
    std::size_t local_start = 0;
    std::size_t local_stop = 0;
    block_bounds(translation_total, cd.rank(), cd.size(), local_start, local_stop);
    const double radius_max = RADIUS_FACTOR / std::sqrt(splitting);
    const double root_alpha = std::sqrt(splitting);
    const double gaussian_factor = 2.0 * root_alpha / std::sqrt(std::numbers::pi);
    std::array<double, 3> translation{};
    std::array<double, 3> separation{};
    std::size_t translation_index = 0;
    for (int offset_i = -width[0]; offset_i <= width[0]; ++offset_i) {
        for (int offset_j = -width[1]; offset_j <= width[1]; ++offset_j) {
            for (int offset_k = -width[2]; offset_k <= width[2]; ++offset_k) {
                const bool owned =
                    translation_index >= local_start && translation_index < local_stop;
                ++translation_index;
                if (!owned) {
                    continue;
                }
                for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                    translation[coordinate] = static_cast<double>(offset_i) * cell[coordinate] +
                                              static_cast<double>(offset_j) * cell[3 + coordinate] +
                                              static_cast<double>(offset_k) * cell[6 + coordinate];
                }
                for (std::size_t atom_i = 0; atom_i < natom; ++atom_i) {
                    for (std::size_t atom_j = 0; atom_j < natom; ++atom_j) {
                        double squared_distance = 0.0;
                        for (std::size_t coordinate = 0; coordinate < 3; ++coordinate) {
                            separation[coordinate] = translation[coordinate] +
                                                     atom_positions[atom_i * 3 + coordinate] -
                                                     atom_positions[atom_j * 3 + coordinate];
                            squared_distance += separation[coordinate] * separation[coordinate];
                        }
                        const double distance = std::sqrt(squared_distance);
                        if (!(distance > DISTANCE_FLOOR && distance <= radius_max)) {
                            continue;
                        }
                        // f'(r) 两项（均负）：−erfc(√α r)/r² − (2√α/√π)e^{−α r²}/r。
                        const double derivative =
                            -std::erfc(root_alpha * distance) / (distance * distance) -
                            gaussian_factor * std::exp(-splitting * squared_distance) / distance;
                        const double weight =
                            2.0 * charges[atom_i] * charges[atom_j] * derivative / distance;
                        double* target = force_work.data() + atom_i * 3;
                        target[0] += weight * separation[0];
                        target[1] += weight * separation[1];
                        target[2] += weight * separation[2];
                    }
                }
            }
        }
    }

    // ---- 一次归约（natom*3 个 double），再取 F = −½·全局力。
    allreduce(cd, force_work.data(), force_result.data(), natom * 3);
    for (double& component : force_result) {
        component *= -0.5;
    }
    return EwaldStatus::OK;
}

} // namespace adm
