#include "adm/pw/grid_interpolate.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace adm {
namespace {

// 支持的标量档（ADR-0056 §2 口径：float64 / complex128；其余类型不隐式转换）。
template <typename Scalar>
constexpr bool SUPPORTED_SCALAR =
    std::is_same_v<Scalar, double> || std::is_same_v<Scalar, std::complex<double>>;

// 每轴点数下限：pad+wrap 后每轴节点数 = n + 1，而 CubicSpline3D 的 NOT_A_KNOT 要求 ≥ 4 节点
// ⇒ n ≥ 3。低于此值显式拒绝（而不是让样条在 pad 之后抛出与用户入参脱节的错误）。
constexpr std::size_t MIN_AXIS_POINTS = 3U;

void require_node_count(std::size_t point_count, const char* label) {
    if (point_count < MIN_AXIS_POINTS) {
        throw std::invalid_argument(std::string("PeriodicGridInterpolator: ") + label +
                                    "轴点数须 ≥ " + std::to_string(MIN_AXIS_POINTS) +
                                    "（pad+wrap 后 4 节点 = NOT_A_KNOT 边界条件下限），收到 " +
                                    std::to_string(point_count));
    }
}

// 网格（或 pad 后网格）总点数，带溢出检查（乘积不得回绕）。
std::size_t checked_product(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    const std::size_t limit = std::numeric_limits<std::size_t>::max();
    if (ngrid_x != 0U && ngrid_y > limit / ngrid_x) {
        throw std::invalid_argument("PeriodicGridInterpolator: 网格尺寸乘积溢出");
    }
    const std::size_t first_two = ngrid_x * ngrid_y;
    if (ngrid_z != 0U && first_two > limit / ngrid_z) {
        throw std::invalid_argument("PeriodicGridInterpolator: 网格尺寸乘积溢出");
    }
    return first_two * ngrid_z;
}

// 轴数 + 每轴点数 + values 长的一致性校验（两构造共用的入参门）。
void require_grid_shape(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                        std::size_t value_count) {
    require_node_count(ngrid_x, "x ");
    require_node_count(ngrid_y, "y ");
    require_node_count(ngrid_z, "z ");
    const std::size_t total = checked_product(ngrid_x, ngrid_y, ngrid_z);
    if (value_count != total) {
        throw std::invalid_argument("PeriodicGridInterpolator: values 长(" +
                                    std::to_string(value_count) + ")须等于 nx·ny·nz(" +
                                    std::to_string(total) + " = " + std::to_string(ngrid_x) + "·" +
                                    std::to_string(ngrid_y) + "·" + std::to_string(ngrid_z) +
                                    "；分布网格/局部 slab 不属于本核输入契约)");
    }
}

// cell 校验 + cell⁻¹：行向量约定（行 = 晶格矢 a_1/a_2/a_3），r = frac·cell ⇒ frac = r·cell⁻¹。
// 返回逆矩阵 9 个分量行主序：(M⁻¹)[j·3 + i] 配 frac_i = Σ_j r_j · (M⁻¹)[j·3 + i]。
std::array<double, 9> invert_cell(std::span<const double> cell) {
    if (cell.size() != 9U) {
        throw std::invalid_argument("PeriodicGridInterpolator: cell 须为 9 个分量（3×3 行主序，"
                                    "行 = 晶格矢），收到 " +
                                    std::to_string(cell.size()));
    }
    for (std::size_t entry = 0; entry < 9U; ++entry) {
        if (!std::isfinite(cell[entry])) {
            throw std::invalid_argument("PeriodicGridInterpolator: cell 含非有限分量（下标 " +
                                        std::to_string(entry) + "）");
        }
    }
    // 行主序：三行分别为 a_1 / a_2 / a_3（first/second/third = 晶格矢 1/2/3）。
    const double first_x = cell[0];
    const double first_y = cell[1];
    const double first_z = cell[2];
    const double second_x = cell[3];
    const double second_y = cell[4];
    const double second_z = cell[5];
    const double third_x = cell[6];
    const double third_y = cell[7];
    const double third_z = cell[8];
    const double determinant = first_x * (second_y * third_z - second_z * third_y) -
                               first_y * (second_x * third_z - second_z * third_x) +
                               first_z * (second_x * third_y - second_y * third_x);
    if (determinant == 0.0) {
        throw std::invalid_argument("PeriodicGridInterpolator: cell 奇异（det = 0），无法求逆");
    }
    const double scale = 1.0 / determinant;
    return {scale * (second_y * third_z - second_z * third_y),
            scale * (first_z * third_y - first_y * third_z),
            scale * (first_y * second_z - first_z * second_y),
            scale * (second_z * third_x - second_x * third_z),
            scale * (first_x * third_z - first_z * third_x),
            scale * (first_z * second_x - first_x * second_z),
            scale * (second_x * third_y - second_y * third_x),
            scale * (first_y * third_x - first_x * third_y),
            scale * (first_x * second_y - first_y * second_x)};
}

// pad+wrap 后的节点表与值表：每轴 n+1 个等距节点（k/n，k = 0..n）+ 端点值复制（f = 1 的
// 节点值 = f = 0 的节点值）⇒ CubicSpline3D 在 [0,1] 上的值严格周期（A1 报告 Q7 等效机制）。
struct PaddedGrid {
    std::vector<double> nodes_x;
    std::vector<double> nodes_y;
    std::vector<double> nodes_z;
    //: (nx+1, ny+1, nz+1) C-order 展平（z 最快）。
    std::vector<double> values;
};

// 等距节点 0, 1/n, ..., 1（k/n 而非累加，端点恰为 1.0；严格递增由 CubicSpline3D 复核）。
std::vector<double> uniform_nodes(std::size_t point_count) {
    std::vector<double> nodes(point_count + 1);
    const double scale = static_cast<double>(point_count);
    for (std::size_t node = 0; node <= point_count; ++node) {
        nodes[node] = static_cast<double>(node) / scale;
    }
    return nodes;
}

PaddedGrid padded_grid(std::span<const double> values, std::size_t ngrid_x, std::size_t ngrid_y,
                       std::size_t ngrid_z) {
    PaddedGrid padded;
    padded.nodes_x = uniform_nodes(ngrid_x);
    padded.nodes_y = uniform_nodes(ngrid_y);
    padded.nodes_z = uniform_nodes(ngrid_z);
    const std::size_t padded_x = ngrid_x + 1U;
    const std::size_t padded_y = ngrid_y + 1U;
    const std::size_t padded_z = ngrid_z + 1U;
    padded.values.resize(checked_product(padded_x, padded_y, padded_z));
    for (std::size_t index_x = 0; index_x < padded_x; ++index_x) {
        // 端点 index = n 回卷到 0（复制 f = 0 的节点值）。
        const std::size_t source_x = index_x == ngrid_x ? 0U : index_x;
        for (std::size_t index_y = 0; index_y < padded_y; ++index_y) {
            const std::size_t source_y = index_y == ngrid_y ? 0U : index_y;
            for (std::size_t index_z = 0; index_z < padded_z; ++index_z) {
                const std::size_t source_z = index_z == ngrid_z ? 0U : index_z;
                padded.values[(index_x * padded_y + index_y) * padded_z + index_z] =
                    values[(source_x * ngrid_y + source_y) * ngrid_z + source_z];
            }
        }
    }
    return padded;
}

// 一张分量的周期样条（固定 NOT_A_KNOT：见头文件「周期边界」——对光滑周期函数端点区间与内部
// 同阶，NATURAL 会在缝两侧退化到 O(h²)）。
CubicSpline3D build_component(const PaddedGrid& padded) {
    return CubicSpline3D(padded.nodes_x, padded.nodes_y, padded.nodes_z, padded.values,
                         SplineBoundary::NOT_A_KNOT);
}

// 近节点分数的确定性吸附（wave-22/B4）：节点复现（s=1 公度盒点恰在网格节点）时，Cartesian→
// fraction 往返的末位舍入会让 fraction 偏离节点 k/n ~1e-16，使 stencil 出现 ~1e-16 级伪导数权
// （破坏「s=1 stencil 权 = 节点选择、累加 = 逐位精确 scatter-add」契约）。若 fraction·n 距最近
// 整数 ≤ 16·eps·n（节点单位），吸附到该节点（节点 n 与 0 周期等价，规约回 [0,1)）。误差界：
// 值误差 ≤ (16·eps·n)·|dg/dfrac| ~ O(1e-13)，远低于 stencil-vs-W2 1e-12 门；非有限 fraction
// 不吸附（NaN/±∞ 语义原样传播给 Hermite 基）。
double round_fraction_to_node(double fraction, std::size_t grid_points) {
    if (!std::isfinite(fraction)) {
        return fraction;
    }
    const double extent = static_cast<double>(grid_points);
    const double scaled = fraction * extent;
    const double nearest = std::round(scaled);
    const double tolerance = 16.0 * std::numeric_limits<double>::epsilon() * extent;
    if (std::abs(scaled - nearest) <= tolerance) {
        double snapped = nearest / extent;
        if (snapped >= 1.0 || snapped < 0.0) {
            snapped -= std::floor(snapped);
        }
        return snapped;
    }
    return fraction;
}

// r（Cartesian Bohr）→ 分数坐标 frac = r·cell⁻¹ 规约 [0,1)（值周期；缝处导数不连续见头文件）。
// inverse 是 M⁻¹ 行主序（M = cell，行 = 晶格矢）：frac_i = Σ_j r_j · inverse[j·3 + i]。
std::array<double, 3> fractional_coordinates(std::span<const double> inverse, double cart_x,
                                             double cart_y, double cart_z) noexcept {
    double fraction_x = cart_x * inverse[0] + cart_y * inverse[3] + cart_z * inverse[6];
    double fraction_y = cart_x * inverse[1] + cart_y * inverse[4] + cart_z * inverse[7];
    double fraction_z = cart_x * inverse[2] + cart_y * inverse[5] + cart_z * inverse[8];
    // 规约 [0,1)：frac − floor(frac)（−0.0 无害；非有限坐标按浮点语义传播 NaN）。
    fraction_x -= std::floor(fraction_x);
    fraction_y -= std::floor(fraction_y);
    fraction_z -= std::floor(fraction_z);
    return {fraction_x, fraction_y, fraction_z};
}

} // namespace

PeriodicGridInterpolator::PeriodicGridInterpolator(std::span<const double> values,
                                                   std::size_t ngrid_x, std::size_t ngrid_y,
                                                   std::size_t ngrid_z,
                                                   std::span<const double> cell) {
    build(values, std::span<const double>(), ngrid_x, ngrid_y, ngrid_z, cell);
}

PeriodicGridInterpolator::PeriodicGridInterpolator(std::span<const std::complex<double>> values,
                                                   std::size_t ngrid_x, std::size_t ngrid_y,
                                                   std::size_t ngrid_z,
                                                   std::span<const double> cell) {
    // 先校验尺寸再拆分（错误路径不按错尺寸分配）。
    require_grid_shape(ngrid_x, ngrid_y, ngrid_z, values.size());
    std::vector<double> real_values(values.size());
    std::vector<double> imaginary_values(values.size());
    for (std::size_t element = 0; element < values.size(); ++element) {
        real_values[element] = values[element].real();
        imaginary_values[element] = values[element].imag();
    }
    build(real_values, imaginary_values, ngrid_x, ngrid_y, ngrid_z, cell);
}

void PeriodicGridInterpolator::build(std::span<const double> real_values,
                                     std::span<const double> imaginary_values, std::size_t ngrid_x,
                                     std::size_t ngrid_y, std::size_t ngrid_z,
                                     std::span<const double> cell) {
    require_grid_shape(ngrid_x, ngrid_y, ngrid_z, real_values.size());
    if (!imaginary_values.empty() && imaginary_values.size() != real_values.size()) {
        throw std::invalid_argument("PeriodicGridInterpolator: 虚部长(" +
                                    std::to_string(imaginary_values.size()) + ")须等于实部长(" +
                                    std::to_string(real_values.size()) + ")");
    }
    // cell⁻¹ 先算：奇异胞在分配任何表之前就拒绝。
    cell_inverse_ = invert_cell(cell);
    ngrid_x_ = ngrid_x;
    ngrid_y_ = ngrid_y;
    ngrid_z_ = ngrid_z;
    components_.reserve(imaginary_values.empty() ? 1U : 2U);
    components_.push_back(build_component(padded_grid(real_values, ngrid_x, ngrid_y, ngrid_z)));
    if (!imaginary_values.empty()) {
        // 复场：虚部单独建一张表（实/虚分别插值，见文件头「复数场」）。
        components_.push_back(
            build_component(padded_grid(imaginary_values, ngrid_x, ngrid_y, ngrid_z)));
    }
}

const CubicSpline3D& PeriodicGridInterpolator::component(std::size_t index) const {
    if (index >= components_.size()) {
        throw std::out_of_range("PeriodicGridInterpolator::component: 分量下标 " +
                                std::to_string(index) + " 越界（分量数 " +
                                std::to_string(components_.size()) + "）");
    }
    return components_[index];
}

template <typename Scalar>
void interpolate_points(const PeriodicGridInterpolator& interpolator,
                        std::span<const double> points, std::span<Scalar> results) {
    static_assert(SUPPORTED_SCALAR<Scalar>, "interpolate_points 仅支持 float64 与 complex128");
    const std::size_t point_count = results.size();
    if (points.size() != 3U * point_count) {
        throw std::invalid_argument("interpolate_points: points 长(" +
                                    std::to_string(points.size()) + ")须等于 3·目标点数(" +
                                    std::to_string(3U * point_count) + ")");
    }
    constexpr bool COMPLEX_SCALAR = std::is_same_v<Scalar, std::complex<double>>;
    if constexpr (COMPLEX_SCALAR) {
        if (interpolator.component_count() != 2U) {
            throw std::invalid_argument(
                "interpolate_points: 输出标量档 complex128 须配复场句柄（component_count = 2），"
                "实际 " +
                std::to_string(interpolator.component_count()));
        }
    } else {
        if (interpolator.component_count() != 1U) {
            throw std::invalid_argument(
                "interpolate_points: 输出标量档 float64 须配实场句柄（component_count = 1），"
                "实际 " +
                std::to_string(interpolator.component_count()));
        }
    }
    const std::span<const double> inverse = interpolator.cell_inverse();
    const CubicSpline3D& real_spline = interpolator.component(0U);
    // 每点独立纯函数（只读表 + 写自己的槽位）⇒ 结果与线程数无关；线程数由 OMP_NUM_THREADS
    // 决定，核内不设线程数（ADR-0060 D10：禁线程数形参 / 布尔旗标）。
    if constexpr (COMPLEX_SCALAR) {
        const CubicSpline3D& imaginary_spline = interpolator.component(1U);
#pragma omp parallel for schedule(static)
        for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
            const std::array<double, 3> fraction = fractional_coordinates(
                inverse, points[3U * point_index], points[3U * point_index + 1U],
                points[3U * point_index + 2U]);
            const double real_part = real_spline.evaluate(fraction[0], fraction[1], fraction[2]);
            const double imaginary_part =
                imaginary_spline.evaluate(fraction[0], fraction[1], fraction[2]);
            results[point_index] = Scalar(real_part, imaginary_part);
        }
        return;
    }
#pragma omp parallel for schedule(static)
    for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
        const std::array<double, 3> fraction =
            fractional_coordinates(inverse, points[3U * point_index], points[3U * point_index + 1U],
                                   points[3U * point_index + 2U]);
        results[point_index] = real_spline.evaluate(fraction[0], fraction[1], fraction[2]);
    }
}

template void interpolate_points<double>(const PeriodicGridInterpolator&, std::span<const double>,
                                         std::span<double>);
template void interpolate_points<std::complex<double>>(const PeriodicGridInterpolator&,
                                                       std::span<const double>,
                                                       std::span<std::complex<double>>);

// wave-22/B2a：几何量插值 stencil（W2 Hermite 数学扩展；与 evaluate 共享 calc_hermite_basis）。
void build_interpolation_stencil(std::span<const double> points, std::size_t npoints,
                                 std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                                 std::span<const double> cell, std::span<double> weights,
                                 std::span<std::int64_t> offsets) {
    //: 每点 stencil 项数 = 2×2×2 节点 × 2×2×2 Hermite 表（与 CubicSpline3D 的 64 项求值同构）。
    constexpr std::size_t STENCIL_ENTRY_COUNT = 64U;
    if (points.size() != 3U * npoints) {
        throw std::invalid_argument("build_interpolation_stencil: points 长(" +
                                    std::to_string(points.size()) + ")须等于 3·目标点数(" +
                                    std::to_string(3U * npoints) + ")");
    }
    if (weights.size() != STENCIL_ENTRY_COUNT * npoints) {
        throw std::invalid_argument("build_interpolation_stencil: weights 长(" +
                                    std::to_string(weights.size()) + ")须等于 64·目标点数(" +
                                    std::to_string(STENCIL_ENTRY_COUNT * npoints) + ")");
    }
    if (offsets.size() != STENCIL_ENTRY_COUNT * npoints) {
        throw std::invalid_argument("build_interpolation_stencil: offsets 长(" +
                                    std::to_string(offsets.size()) + ")须等于 64·目标点数(" +
                                    std::to_string(STENCIL_ENTRY_COUNT * npoints) + ")");
    }
    require_node_count(ngrid_x, "x ");
    require_node_count(ngrid_y, "y ");
    require_node_count(ngrid_z, "z ");
    const std::size_t padded_x = ngrid_x + 1U;
    const std::size_t padded_y = ngrid_y + 1U;
    const std::size_t padded_z = ngrid_z + 1U;
    // pad+wrap 表的总点数（只做溢出检查；偏移索引空间即该表 C-order）。
    (void)checked_product(padded_x, padded_y, padded_z);
    const std::array<double, 9> inverse = invert_cell(cell);
    if (npoints == 0U) {
        return;
    }
    // 均匀节点表 k/extent_count（k = 0..extent_count），与 W2 pad+wrap 表同一节点表。
    const std::vector<double> nodes_x = uniform_nodes(ngrid_x);
    const std::vector<double> nodes_y = uniform_nodes(ngrid_y);
    const std::vector<double> nodes_z = uniform_nodes(ngrid_z);
#pragma omp parallel for schedule(static)
    for (std::size_t point_index = 0; point_index < npoints; ++point_index) {
        const std::array<double, 3> fraction = fractional_coordinates(
            inverse, points[3U * point_index], points[3U * point_index + 1U],
            points[3U * point_index + 2U]);
        // 共享 Hermite 基（唯一实现）：与 CubicSpline3D::evaluate 同一函数；近节点分数先吸附
        // 到节点（节点复现，s=1 选择阵）——见 round_fraction_to_node。
        const HermiteBasis basis_x =
            calc_hermite_basis(nodes_x, round_fraction_to_node(fraction[0], ngrid_x));
        const HermiteBasis basis_y =
            calc_hermite_basis(nodes_y, round_fraction_to_node(fraction[1], ngrid_y));
        const HermiteBasis basis_z =
            calc_hermite_basis(nodes_z, round_fraction_to_node(fraction[2], ngrid_z));
        std::size_t cursor = STENCIL_ENTRY_COUNT * point_index;
        // 列序：节点 slot（slot_x·2+slot_y)·2+slot_z → 表索引 table_index = dx + 2·dy + 4·dz
        // 按 0..7 升序铺列（消费侧 k = node_slot·8 + table_index，table_index = k % 8）。
        for (std::size_t slot_x = 0U; slot_x < 2U; ++slot_x) {
            for (std::size_t slot_y = 0U; slot_y < 2U; ++slot_y) {
                for (std::size_t slot_z = 0U; slot_z < 2U; ++slot_z) {
                    const std::int64_t node_offset = static_cast<std::int64_t>(
                        (basis_x.node[slot_x] * padded_y + basis_y.node[slot_y]) * padded_z +
                        basis_z.node[slot_z]);
                    for (std::size_t table_index = 0U; table_index < 8U; ++table_index) {
                        const std::size_t deriv_x = table_index & 1U;
                        const std::size_t deriv_y = (table_index >> 1U) & 1U;
                        const std::size_t deriv_z = (table_index >> 2U) & 1U;
                        // 乘序与 CubicSpline3D::evaluate 一致：(wx·wy)·wz。
                        const double weight_x = basis_x.weight[slot_x][deriv_x];
                        const double weight_y = weight_x * basis_y.weight[slot_y][deriv_y];
                        const double weight = weight_y * basis_z.weight[slot_z][deriv_z];
                        weights[cursor] = weight;
                        offsets[cursor] = node_offset;
                        ++cursor;
                    }
                }
            }
        }
    }
}

// wave-39/W3I（ADR-0085 增补 A2）：球格点 8×8×8=512 局部 7 次 Lagrange 的紧凑张量积驻留表
// （每点 24 个一维权 + 3 个基格点下标；512 项展开由 points_compact_gather/scatter 现场完成）。
void build_spherical_lagrange_stencil(std::span<const double> points, std::size_t npoints,
                                      std::size_t ngrid_x, std::size_t ngrid_y,
                                      std::size_t ngrid_z, std::span<const double> cell,
                                      std::span<double> weights, std::span<std::int64_t> offsets) {
    constexpr std::size_t NODE_COUNT = SPHERICAL_NODES;
    //: 节点位移 s_a = a − 3（a = 0..7 ⇒ −3..+4）。
    constexpr double NODE_BASE = 3.0;
    constexpr std::size_t MIN_AXIS_NODES = NODE_COUNT;
    if (points.size() != SPHERICAL_BASES * npoints) {
        throw std::invalid_argument("build_spherical_lagrange_stencil: points 长(" +
                                    std::to_string(points.size()) + ")须等于 3·目标点数(" +
                                    std::to_string(SPHERICAL_BASES * npoints) + ")");
    }
    if (weights.size() != SPHERICAL_WEIGHTS * npoints) {
        throw std::invalid_argument("build_spherical_lagrange_stencil: weights 长(" +
                                    std::to_string(weights.size()) + ")须等于 24·目标点数(" +
                                    std::to_string(SPHERICAL_WEIGHTS * npoints) + ")");
    }
    if (offsets.size() != SPHERICAL_BASES * npoints) {
        throw std::invalid_argument("build_spherical_lagrange_stencil: offsets 长(" +
                                    std::to_string(offsets.size()) + ")须等于 3·目标点数(" +
                                    std::to_string(SPHERICAL_BASES * npoints) + ")");
    }
    const auto require_extent = [](std::size_t extent_count, const char* label) {
        if (extent_count < MIN_AXIS_NODES) {
            throw std::invalid_argument(
                std::string("build_spherical_lagrange_stencil: ") + label + "轴点数须 ≥ " +
                std::to_string(MIN_AXIS_NODES) + "（8 节点位移 −3..+4 需模 extent_count 互不相同），收到 " +
                std::to_string(extent_count));
        }
    };
    require_extent(ngrid_x, "x ");
    require_extent(ngrid_y, "y ");
    require_extent(ngrid_z, "z ");
    (void)checked_product(ngrid_x, ngrid_y, ngrid_z);
    const std::array<double, 9> inverse = invert_cell(cell);
    if (npoints == 0U) {
        return;
    }
    // 1D Lagrange 常量分母 denom[j] = Π_{m≠j} (node_j − node_m)（double 精确小整数）。
    std::array<double, NODE_COUNT> denom{};
    for (std::size_t node = 0; node < NODE_COUNT; ++node) {
        double product = 1.0;
        for (std::size_t other = 0; other < NODE_COUNT; ++other) {
            if (other != node) {
                product *= static_cast<double>(node) - static_cast<double>(other);
            }
        }
        denom[node] = product;
    }
    const double epsilon = std::numeric_limits<double>::epsilon();
    // 单轴基格点与局部参数（吸附判据见头文件；非有限坐标 → u 非有限以传播 NaN，不做越界转换）。
    const auto fraction_base = [epsilon](double fraction, std::size_t extent_count, std::int64_t& base,
                                     double& local) {
        const double snapped = round_fraction_to_node(fraction, extent_count);
        const double extent = static_cast<double>(extent_count);
        const double scaled = snapped * extent;
        const std::int64_t node_count = static_cast<std::int64_t>(extent_count);
        if (!std::isfinite(scaled)) {
            base = 0;
            local = scaled;
            return;
        }
        const double nearest = std::round(scaled);
        if (std::abs(scaled - nearest) <= 32.0 * epsilon * extent) {
            std::int64_t wrapped = static_cast<std::int64_t>(nearest) % node_count;
            if (wrapped < 0) {
                wrapped += node_count;
            }
            base = wrapped;
            local = 0.0;
            return;
        }
        std::int64_t floored = static_cast<std::int64_t>(std::floor(scaled));
        if (floored > node_count - 1) {
            floored = node_count - 1;
        }
        if (floored < 0) {
            floored = 0;
        }
        base = floored;
        local = scaled - static_cast<double>(floored);
    };
#pragma omp parallel for schedule(static)
    for (std::size_t point_index = 0; point_index < npoints; ++point_index) {
        const std::array<double, 3> fraction = fractional_coordinates(
            inverse, points[3U * point_index], points[3U * point_index + 1U],
            points[3U * point_index + 2U]);
        std::int64_t base_x = 0;
        std::int64_t base_y = 0;
        std::int64_t base_z = 0;
        double local_x = 0.0;
        double local_y = 0.0;
        double local_z = 0.0;
        fraction_base(fraction[0], ngrid_x, base_x, local_x);
        fraction_base(fraction[1], ngrid_y, base_y, local_y);
        fraction_base(fraction[2], ngrid_z, base_z, local_z);
        std::array<double, NODE_COUNT> weight_x{};
        std::array<double, NODE_COUNT> weight_y{};
        std::array<double, NODE_COUNT> weight_z{};
        for (std::size_t node = 0; node < NODE_COUNT; ++node) {
            double numerator_x = 1.0;
            double numerator_y = 1.0;
            double numerator_z = 1.0;
            for (std::size_t other = 0; other < NODE_COUNT; ++other) {
                if (other != node) {
                    const double shift = static_cast<double>(other) - NODE_BASE;
                    numerator_x *= local_x - shift;
                    numerator_y *= local_y - shift;
                    numerator_z *= local_z - shift;
                }
            }
            weight_x[node] = numerator_x / denom[node];
            weight_y[node] = numerator_y / denom[node];
            weight_z[node] = numerator_z / denom[node];
        }
        const std::size_t weight_cursor = SPHERICAL_WEIGHTS * point_index;
        const std::size_t base_cursor = SPHERICAL_BASES * point_index;
        for (std::size_t node = 0; node < NODE_COUNT; ++node) {
            weights[weight_cursor + node] = weight_x[node];
            weights[weight_cursor + NODE_COUNT + node] = weight_y[node];
            weights[weight_cursor + 2U * NODE_COUNT + node] = weight_z[node];
        }
        offsets[base_cursor] = base_x;
        offsets[base_cursor + 1U] = base_y;
        offsets[base_cursor + 2U] = base_z;
    }
}

} // namespace adm
