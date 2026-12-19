#include "adm/math/cubic_spline.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// LAPACK 的唯一入口点（本 TU）：原型不进公开头（同 linear_algebra.cpp 的约定）。`asm` 标签让
// 声明处写合规名、链接期仍绑到 gfortran 的 `dgtsv_`（尾下划线在 RULES §3 不是合法标识符
// 形态）；形参不写名字——Fortran 的 n/nrhs/dl/d/du/b/ldb/info 不在本库命名规范内。
//
// 为什么用 dgtsv 而不是自写 Thomas：三对角矩阵在 not-a-knot 消元后不再对角占优（间距悬殊时
// |superdiagonal| 可接近 |diagonal|），dgtsv 带部分主元，稳定性由 LAPACK 保证（ADR-0058 D2）。
extern "C" {
void dgtsv(const int*, const int*, double*, double*, double*, double*, const int*,
           int*) asm("dgtsv_");
}

namespace adm {
namespace {

// 三对角求解的复用缓冲（3D 每条线都要解一次，避免逐线堆分配）。尺寸 = node_count − 2。
struct TridiagonalWorkspace {
    std::vector<double> subdiagonal;
    std::vector<double> diagonal;
    std::vector<double> superdiagonal;
    std::vector<double> rhs;

    explicit TridiagonalWorkspace(std::size_t size)
        : subdiagonal(size, 0.0), diagonal(size, 0.0), superdiagonal(size, 0.0), rhs(size, 0.0) {}
};

// 节点合法性：严格递增 + 节点数下限（NOT_A_KNOT 需第二/倒数第二节点各自存在 ⇒ ≥ 4）。
void validate_nodes(std::span<const double> nodes, SplineBoundary boundary, const char* label) {
    if (nodes.size() < 2) {
        throw std::invalid_argument(std::string(label) + ": 节点数须 ≥ 2，收到 " +
                                    std::to_string(nodes.size()));
    }
    if (boundary == SplineBoundary::NOT_A_KNOT && nodes.size() < 4) {
        throw std::invalid_argument(std::string(label) + ": NOT_A_KNOT 边界条件须 ≥ 4 节点，收到 " +
                                    std::to_string(nodes.size()));
    }
    for (std::size_t node = 0; node + 1 < nodes.size(); ++node) {
        if (!(nodes[node] < nodes[node + 1])) {
            throw std::invalid_argument(std::string(label) + ": 节点须严格递增（下标 " +
                                        std::to_string(node) + " 处不再是）");
        }
    }
}

// 三对角系统装配（不含右端；未知量 m_1..m_{n−2} 的下标 j ↔ 节点 j+1）。
// 方程（节点 i，i = 1..n−2）：h_{i−1} m_{i−1} + 2(h_{i−1}+h_i) m_i + h_i m_{i+1} = r_i。
// NATURAL：m_0 = m_{n−1} = 0（首末行的端点项直接消失）。
// NOT_A_KNOT：x_1 处三阶导连续 ⇒ m_0 = ((h_0+h_1)·m_1 − h_0·m_2)/h_1，代进首行消去 m_0；
// 末端对称（x_{n−2} 处三阶导连续，消去 m_{n−1}）。
// `subdiagonal`/`diagonal`/`superdiagonal` 长 unknown_count = node_count − 2；三对角存储按
// LAPACK 约定：subdiagonal[i] = A[i+1][i]，superdiagonal[i] = A[i][i+1]。
void fill_line_matrix(std::span<const double> nodes, SplineBoundary boundary, double* subdiagonal,
                      double* diagonal, double* superdiagonal) {
    const std::size_t node_count = nodes.size();
    const std::size_t unknown_count = node_count - 2;
    for (std::size_t row = 0; row < unknown_count; ++row) {
        const std::size_t node = row + 1;
        const double spacing_before_node = nodes[node] - nodes[node - 1];
        const double spacing_next = nodes[node + 1] - nodes[node];
        subdiagonal[row] = spacing_next;
        diagonal[row] = 2.0 * (spacing_before_node + spacing_next);
        superdiagonal[row] = spacing_next;
    }
    if (boundary == SplineBoundary::NOT_A_KNOT) {
        assert(unknown_count >= 2 && "NOT_A_KNOT 须 ≥ 4 节点（构造入口已校验）");
        // 首行（节点 1）：消去 m_0 ⇒ 对角与上对角改写；下对角不动（那是 A[1][0] = 节点 2 的
        // 方程里 m_1 的系数 h_1，与 m_0 的消元无关）。
        const double spacing_zero = nodes[1] - nodes[0];
        const double spacing_one = nodes[2] - nodes[1];
        diagonal[0] = 2.0 * (spacing_zero + spacing_one) +
                      spacing_zero * (spacing_zero + spacing_one) / spacing_one;
        superdiagonal[0] = spacing_one - spacing_zero * spacing_zero / spacing_one;
        // 末行（节点 n−2）：消去 m_{n−1} ⇒ 对角与下对角（下标 unknown_count−2）改写；
        // 上对角本就越界（最后一个未知量没有更大的邻居）。
        const double spacing_last = nodes[node_count - 1] - nodes[node_count - 2];
        const double spacing_before = nodes[node_count - 2] - nodes[node_count - 3];
        diagonal[unknown_count - 1] = 2.0 * (spacing_before + spacing_last) +
                                      spacing_last * (spacing_before + spacing_last) /
                                          spacing_before;
        superdiagonal[unknown_count - 1] = 0.0;
        subdiagonal[unknown_count - 2] = spacing_before - spacing_last * spacing_last /
                                                                  spacing_before;
    }
}

// 求一条线的第二导数 moments（长 node_count）。未知量 m_1..m_{n−2}：矩阵只依赖 nodes 与边界
// 条件；n == 2（仅 NATURAL 可达）退化为直线、二阶导恒 0。
void solve_line_moments(std::span<const double> nodes, SplineBoundary boundary,
                        const double* values, double* moments, TridiagonalWorkspace& work) {
    const std::size_t node_count = nodes.size();
    assert(node_count >= 2 && "节点数须 ≥ 2（构造入口已校验）");
    if (node_count == 2) {
        moments[0] = 0.0;
        moments[1] = 0.0;
        return;
    }
    const std::size_t unknown_count = node_count - 2;
    assert(work.diagonal.size() == unknown_count && "工作区须按 node_count − 2 预分配");
    fill_line_matrix(nodes, boundary, work.subdiagonal.data(), work.diagonal.data(),
                     work.superdiagonal.data());
    for (std::size_t row = 0; row < unknown_count; ++row) {
        const std::size_t node = row + 1;
        const double spacing_before_node = nodes[node] - nodes[node - 1];
        const double spacing_next = nodes[node + 1] - nodes[node];
        work.rhs[row] = 6.0 * ((values[node + 1] - values[node]) / spacing_next -
                               (values[node] - values[node - 1]) / spacing_before_node);
    }
    const int system_size = static_cast<int>(unknown_count);
    const int rhs_count = 1;
    int solve_status = 0;
    dgtsv(&system_size, &rhs_count, work.subdiagonal.data(), work.diagonal.data(),
          work.superdiagonal.data(), work.rhs.data(), &system_size, &solve_status);
    if (solve_status != 0) {
        // 节点已校验严格递增 ⇒ 奇异只可能来自数值退化；抛异常而不是静默产出垃圾系数。
        throw std::runtime_error(
            "cubic_spline: dgtsv 求解失败（info=" + std::to_string(solve_status) + "）");
    }
    for (std::size_t row = 0; row < unknown_count; ++row) {
        moments[row + 1] = work.rhs[row];
    }
    if (boundary == SplineBoundary::NATURAL) {
        moments[0] = 0.0;
        moments[node_count - 1] = 0.0;
        return;
    }
    const double spacing_zero = nodes[1] - nodes[0];
    const double spacing_one = nodes[2] - nodes[1];
    moments[0] =
        ((spacing_zero + spacing_one) * moments[1] - spacing_zero * moments[2]) / spacing_one;
    const double spacing_last = nodes[node_count - 1] - nodes[node_count - 2];
    const double spacing_before = nodes[node_count - 2] - nodes[node_count - 3];
    moments[node_count - 1] = ((spacing_before + spacing_last) * moments[node_count - 2] -
                               spacing_last * moments[node_count - 3]) /
                              spacing_before;
}

// 由节点值 + 第二导数求节点一阶导：首 n−1 个用所在区间的左端公式，末节点用最后区间的右端
// 对称式（同一条三次多项式，故与内部连续）。derivatives 不得与 values 别名（原位会踩到末步
// 要读的 values[n−2]）。
void calc_line_derivatives(std::span<const double> nodes, const double* values,
                           const double* moments, double* derivatives) {
    const std::size_t node_count = nodes.size();
    for (std::size_t node = 0; node + 1 < node_count; ++node) {
        const double spacing = nodes[node + 1] - nodes[node];
        derivatives[node] = (values[node + 1] - values[node]) / spacing -
                            spacing * (2.0 * moments[node] + moments[node + 1]) / 6.0;
    }
    const std::size_t last = node_count - 1;
    const double spacing = nodes[last] - nodes[last - 1];
    derivatives[last] = (values[last] - values[last - 1]) / spacing +
                        spacing * (moments[last - 1] + 2.0 * moments[last]) / 6.0;
}

// 3D 数据表沿某一方向的**所有线**做节点求导：input 与 output 同形（(nx,ny,nz) C-order）。
void apply_direction_derivatives(std::span<const double> nodes, SplineBoundary boundary,
                                 std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                                 int direction, std::span<const double> input,
                                 std::span<double> output) {
    const std::size_t node_count = nodes.size();
    const std::size_t stride_x = ngrid_y * ngrid_z;
    std::vector<double> values_line(node_count, 0.0);
    std::vector<double> derivative_line(node_count, 0.0);
    std::vector<double> moments_line(node_count, 0.0);
    TridiagonalWorkspace work(node_count > 2 ? node_count - 2 : 0);
    // 一条线：input[start + k·stride] → output[start + k·stride]（k = 0..node_count−1）。
    const auto differentiate = [&](std::size_t start, std::size_t stride) {
        for (std::size_t node = 0; node < node_count; ++node) {
            values_line[node] = input[start + node * stride];
        }
        solve_line_moments(nodes, boundary, values_line.data(), moments_line.data(), work);
        calc_line_derivatives(nodes, values_line.data(), moments_line.data(),
                              derivative_line.data());
        for (std::size_t node = 0; node < node_count; ++node) {
            output[start + node * stride] = derivative_line[node];
        }
    };
    if (direction == 0) { // 沿 x：线跨 stride_x，线数 ny·nz
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
                differentiate(index_y * ngrid_z + index_z, stride_x);
            }
        }
        return;
    }
    if (direction == 1) { // 沿 y：线跨 nz，线数 nx·nz
        for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
            for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
                differentiate(index_x * stride_x + index_z, ngrid_z);
            }
        }
        return;
    }
    for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) { // 沿 z：线连续，线数 nx·ny
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            differentiate((index_x * ngrid_y + index_y) * ngrid_z, 1);
        }
    }
}

// 单轴导数算子单线的精确离散伴随（apply_derivative_adjoint 的线内核）：
//   d_i = (v_{i+1}−v_i)/h_i − h_i(2m_i+m_{i+1})/6（i < n−1）、d_{n−1} = (v_{n−1}−v_{n−2})/h_{n−2} +
//   h_{n−2}(m_{n−2}+2m_{n−1})/6，m_u = M⁻¹·B·v（NOT_A_KNOT 另有 m_0/m_{n−1} 的线性端项）⇒ 转置 =
//   直接项伴随 + 端项系数伴随 + M^T 转置求解（dgtsv 换下/上对角）+ B^T 伴随。与正向求解共用
//   fill_line_matrix（唯一三对角装配）。
void transpose_line(std::span<const double> nodes, SplineBoundary boundary, const double* input,
                    double* output, std::size_t start, std::size_t stride,
                    std::vector<double>& gradient_line, std::vector<double>& output_line,
                    std::vector<double>& moments_line, std::vector<double>& unknown_line,
                    TridiagonalWorkspace& work, std::atomic<int>& failure) {
    const std::size_t node_count = nodes.size();
    for (std::size_t node_index = 0; node_index < node_count; ++node_index) {
        gradient_line[node_index] = input[start + node_index * stride];
        output_line[node_index] = 0.0;
    }
    // 直接项：d_i 对 v_i / v_{i+1} 的系数（含末节点对称式）。
    for (std::size_t i = 0; i + 1 < node_count; ++i) {
        const double spacing = nodes[i + 1] - nodes[i];
        output_line[i] -= gradient_line[i] / spacing;
        output_line[i + 1] += gradient_line[i] / spacing;
    }
    {
        const std::size_t last = node_count - 1;
        const double spacing = nodes[last] - nodes[last - 1];
        output_line[last - 1] -= gradient_line[last] / spacing;
        output_line[last] += gradient_line[last] / spacing;
    }
    const std::size_t unknown_count = node_count > 2 ? node_count - 2 : 0;
    if (unknown_count > 0) {
        // d 对 moments 的系数。
        std::fill(moments_line.begin(), moments_line.begin() + node_count, 0.0);
        for (std::size_t i = 0; i + 1 < node_count; ++i) {
            const double spacing = nodes[i + 1] - nodes[i];
            moments_line[i] += gradient_line[i] * (-2.0 * spacing / 6.0);
            moments_line[i + 1] += gradient_line[i] * (-spacing / 6.0);
        }
        {
            const std::size_t last = node_count - 1;
            const double spacing = nodes[last] - nodes[last - 1];
            moments_line[last - 1] += gradient_line[last] * (spacing / 6.0);
            moments_line[last] += gradient_line[last] * (2.0 * spacing / 6.0);
        }
        for (std::size_t j = 0; j < unknown_count; ++j) {
            unknown_line[j] = moments_line[j + 1];
        }
        if (boundary == SplineBoundary::NOT_A_KNOT) {
            const double spacing_zero = nodes[1] - nodes[0];
            const double spacing_one = nodes[2] - nodes[1];
            unknown_line[0] +=
                moments_line[0] * ((spacing_zero + spacing_one) / spacing_one);
            unknown_line[1] += moments_line[0] * (-spacing_zero / spacing_one);
            const double spacing_last = nodes[node_count - 1] - nodes[node_count - 2];
            const double spacing_before = nodes[node_count - 2] - nodes[node_count - 3];
            unknown_line[unknown_count - 1] +=
                moments_line[node_count - 1] *
                ((spacing_before + spacing_last) / spacing_before);
            unknown_line[unknown_count - 2] +=
                moments_line[node_count - 1] * (-spacing_last / spacing_before);
        }
        // 转置求解 M^T x = unknown_line：交换下/上对角再调 dgtsv。
        fill_line_matrix(nodes, boundary, work.subdiagonal.data(), work.diagonal.data(),
                         work.superdiagonal.data());
        for (std::size_t j = 0; j < unknown_count; ++j) {
            std::swap(work.subdiagonal[j], work.superdiagonal[j]);
            work.rhs[j] = unknown_line[j];
        }
        const int system_size = static_cast<int>(unknown_count);
        const int rhs_count = 1;
        int solve_status = 0;
        dgtsv(&system_size, &rhs_count, work.subdiagonal.data(), work.diagonal.data(),
              work.superdiagonal.data(), work.rhs.data(), &system_size, &solve_status);
        if (solve_status != 0) {
            failure.store(1);
            return;
        }
        // 右端 rhs 对 v 的伴随（rhs_row = 6[(v_{node+1}−v_node)/h_next − (v_node−v_{node−1})/h_prev]）。
        for (std::size_t row = 0; row < unknown_count; ++row) {
            const std::size_t node = row + 1;
            const double spacing_before = nodes[node] - nodes[node - 1];
            const double spacing_next = nodes[node + 1] - nodes[node];
            const double scaled = 6.0 * work.rhs[row];
            output_line[node - 1] += scaled / spacing_before;
            output_line[node] -= scaled * (1.0 / spacing_next + 1.0 / spacing_before);
            output_line[node + 1] += scaled / spacing_next;
        }
    }
    for (std::size_t node_index = 0; node_index < node_count; ++node_index) {
        output[start + node_index * stride] = output_line[node_index];
    }
}

// 定位 x_new 所在区间下标（nodes[i] ≤ x_new ≤ nodes[i+1]）；越界时夹到端点区间（外推另算）。
std::size_t locate_interval(std::span<const double> nodes, double x_new) {
    const auto iterator = std::upper_bound(nodes.begin(), nodes.end(), x_new);
    const std::size_t first_greater = static_cast<std::size_t>(iterator - nodes.begin());
    const std::size_t interval = first_greater == 0 ? 0 : first_greater - 1;
    return std::min(interval, nodes.size() - 2);
}

} // namespace

void apply_derivative_adjoint(std::span<const double> nodes_x, std::span<const double> nodes_y,
                              std::span<const double> nodes_z, SplineBoundary boundary,
                              std::size_t direction, std::span<const double> input,
                              std::span<double> output) {
    validate_nodes(nodes_x, boundary, "apply_derivative_adjoint x");
    validate_nodes(nodes_y, boundary, "apply_derivative_adjoint y");
    validate_nodes(nodes_z, boundary, "apply_derivative_adjoint z");
    if (direction > 2U) {
        throw std::invalid_argument("apply_derivative_adjoint: direction 须为 0/1/2（x/y/z），收到 " +
                                    std::to_string(direction));
    }
    const std::size_t ngrid_x = nodes_x.size();
    const std::size_t ngrid_y = nodes_y.size();
    const std::size_t ngrid_z = nodes_z.size();
    const std::size_t limit = std::numeric_limits<std::size_t>::max();
    if (ngrid_y != 0U && ngrid_x > limit / ngrid_y) {
        throw std::invalid_argument("apply_derivative_adjoint: 网格尺寸乘积溢出");
    }
    const std::size_t first_two = ngrid_x * ngrid_y;
    if (ngrid_z != 0U && first_two > limit / ngrid_z) {
        throw std::invalid_argument("apply_derivative_adjoint: 网格尺寸乘积溢出");
    }
    const std::size_t total = first_two * ngrid_z;
    if (input.size() != total || output.size() != total) {
        throw std::invalid_argument("apply_derivative_adjoint: input/output 长须等于 nx·ny·nz");
    }
    const std::span<const double> nodes =
        direction == 0U ? nodes_x : (direction == 1U ? nodes_y : nodes_z);
    const std::size_t node_count = nodes.size();
    const std::size_t line_count = total / node_count;
    const std::size_t stride_x = ngrid_y * ngrid_z;
    const auto line_mapping = [&](std::size_t line, std::size_t& start, std::size_t& stride) {
        if (direction == 0U) {
            start = line;
            stride = stride_x;
        } else if (direction == 1U) {
            const std::size_t index_x = line / ngrid_z;
            const std::size_t index_z = line % ngrid_z;
            start = index_x * stride_x + index_z;
            stride = ngrid_z;
        } else {
            start = line * ngrid_z;
            stride = 1U;
        }
    };
    std::atomic<int> failure{0};
    // 各线独立（每线写自己的 output 槽）⇒ 结果与线程数逐位无关。
#pragma omp parallel
    {
        std::vector<double> gradient_line(node_count, 0.0);
        std::vector<double> output_line(node_count, 0.0);
        std::vector<double> moments_line(node_count, 0.0);
        std::vector<double> unknown_line(node_count > 2 ? node_count - 2 : 1, 0.0);
        TridiagonalWorkspace work(node_count > 2 ? node_count - 2 : 0);
#pragma omp for schedule(static)
        for (std::int64_t line_index = 0;
             line_index < static_cast<std::int64_t>(line_count); ++line_index) {
            std::size_t start = 0U;
            std::size_t stride = 0U;
            line_mapping(static_cast<std::size_t>(line_index), start, stride);
            transpose_line(nodes, boundary, input.data(), output.data(), start, stride,
                           gradient_line, output_line, moments_line, unknown_line, work, failure);
        }
    }
    if (failure.load() != 0) {
        throw std::runtime_error("apply_derivative_adjoint: dgtsv 求解失败（节点退化）");
    }
}

// 单轴 Hermite 基（唯一实现；见头文件）：区间内三次 Hermite 基，区间外端点一阶导线性外推。
HermiteBasis calc_hermite_basis(std::span<const double> nodes, double query) {
    HermiteBasis weights;
    const std::size_t last = nodes.size() - 1;
    if (query < nodes.front() || query > nodes.back()) {
        const bool below = query < nodes.front();
        const std::size_t node = below ? 0U : last;
        weights.node[0] = node;
        weights.node[1] = node;
        weights.weight[0][0] = 1.0;
        weights.weight[0][1] = query - nodes[node];
        return weights;
    }
    const std::size_t node_first = locate_interval(nodes, query);
    const std::size_t node_second = node_first + 1;
    const double spacing = nodes[node_second] - nodes[node_first];
    const double delta = (query - nodes[node_first]) / spacing;
    const double delta2 = delta * delta;
    const double delta3 = delta2 * delta;
    weights.node[0] = node_first;
    weights.node[1] = node_second;
    weights.weight[0][0] = 2.0 * delta3 - 3.0 * delta2 + 1.0;
    weights.weight[1][0] = -2.0 * delta3 + 3.0 * delta2;
    weights.weight[0][1] = (delta3 - 2.0 * delta2 + delta) * spacing;
    weights.weight[1][1] = (delta3 - delta2) * spacing;
    return weights;
}

CubicSpline1D::CubicSpline1D(std::span<const double> nodes, std::span<const double> values,
                             SplineBoundary boundary) {
    const std::array<std::span<const double>, 1> channels{values};
    build(nodes, channels, boundary);
}

CubicSpline1D CubicSpline1D::vector_valued(std::span<const double> nodes,
                                           std::span<const std::span<const double>> channels,
                                           SplineBoundary boundary) {
    CubicSpline1D result;
    result.build(nodes, channels, boundary);
    return result;
}

void CubicSpline1D::build(std::span<const double> nodes,
                          std::span<const std::span<const double>> channels,
                          SplineBoundary boundary) {
    validate_nodes(nodes, boundary, "CubicSpline1D");
    if (channels.empty()) {
        throw std::invalid_argument("CubicSpline1D: 至少需要一个通道");
    }
    for (const std::span<const double>& channel : channels) {
        if (channel.size() != nodes.size()) {
            throw std::invalid_argument("CubicSpline1D: 通道长度(" +
                                        std::to_string(channel.size()) + ")须等于节点数(" +
                                        std::to_string(nodes.size()) + ")");
        }
    }
    nodes_.assign(nodes.begin(), nodes.end());
    boundary_ = boundary;
    channel_count_ = channels.size();
    const std::size_t interval_count = nodes.size() - 1;
    const std::size_t coefficient_count = channel_count_ * interval_count;
    constant_.assign(coefficient_count, 0.0);
    linear_.assign(coefficient_count, 0.0);
    quadratic_.assign(coefficient_count, 0.0);
    cubic_.assign(coefficient_count, 0.0);
    slope_first_.assign(channel_count_, 0.0);
    slope_last_.assign(channel_count_, 0.0);
    TridiagonalWorkspace work(nodes.size() > 2 ? nodes.size() - 2 : 0);
    std::vector<double> moments(nodes.size(), 0.0);
    for (std::size_t channel = 0; channel < channel_count_; ++channel) {
        const std::span<const double> values = channels[channel];
        solve_line_moments(nodes, boundary, values.data(), moments.data(), work);
        const std::size_t base = channel * interval_count;
        for (std::size_t interval = 0; interval < interval_count; ++interval) {
            const double spacing = nodes[interval + 1] - nodes[interval];
            const double delta = values[interval + 1] - values[interval];
            constant_[base + interval] = values[interval];
            linear_[base + interval] =
                delta / spacing - spacing * (2.0 * moments[interval] + moments[interval + 1]) / 6.0;
            quadratic_[base + interval] = 0.5 * moments[interval];
            cubic_[base + interval] = (moments[interval + 1] - moments[interval]) / (6.0 * spacing);
        }
        // 端点一阶导 = 端点所在区间多项式的导数（与 moments 公式同值，用系数避免再查一次）。
        const std::size_t last_interval = interval_count - 1;
        slope_first_[channel] = linear_[base];
        const double spacing_last = nodes.back() - nodes[nodes.size() - 2];
        slope_last_[channel] = linear_[base + last_interval] +
                               spacing_last * (2.0 * quadratic_[base + last_interval] +
                                               3.0 * spacing_last * cubic_[base + last_interval]);
    }
}

double CubicSpline1D::evaluate_channel(std::size_t channel, double x_new) const {
    const std::size_t interval_count = nodes_.size() - 1;
    const std::size_t base = channel * interval_count;
    if (x_new < nodes_.front()) {
        return constant_[base] + slope_first_[channel] * (x_new - nodes_.front());
    }
    if (x_new > nodes_.back()) {
        const std::size_t last = interval_count - 1;
        const double spacing = nodes_.back() - nodes_[nodes_.size() - 2];
        const std::size_t offset = base + last;
        const double value_last =
            constant_[offset] +
            spacing * (linear_[offset] + spacing * (quadratic_[offset] + spacing * cubic_[offset]));
        return value_last + slope_last_[channel] * (x_new - nodes_.back());
    }
    const std::size_t interval = locate_interval(nodes_, x_new);
    const double delta = x_new - nodes_[interval];
    const std::size_t offset = base + interval;
    return constant_[offset] +
           delta * (linear_[offset] + delta * (quadratic_[offset] + delta * cubic_[offset]));
}

double CubicSpline1D::evaluate(double x_new) const {
    if (channel_count_ != 1) {
        throw std::invalid_argument(
            "CubicSpline1D::evaluate: 多通道实例没有单一标量值（用 evaluate_vector_batch）");
    }
    return evaluate_channel(0, x_new);
}

void CubicSpline1D::evaluate_batch(std::span<const double> x_new,
                                   std::span<double> values_new) const {
    if (values_new.size() != x_new.size()) {
        throw std::invalid_argument("CubicSpline1D::evaluate_batch: 输出长(" +
                                    std::to_string(values_new.size()) + ")须等于自变量长(" +
                                    std::to_string(x_new.size()) + ")");
    }
    if (channel_count_ != 1) {
        throw std::invalid_argument(
            "CubicSpline1D::evaluate_batch: 多通道实例请用 evaluate_vector_batch");
    }
    for (std::size_t point = 0; point < x_new.size(); ++point) {
        values_new[point] = evaluate_channel(0, x_new[point]);
    }
}

void CubicSpline1D::evaluate_vector_batch(std::span<const double> x_new,
                                          std::span<std::span<double>> channels_dst) const {
    if (channels_dst.size() != channel_count_) {
        throw std::invalid_argument("CubicSpline1D::evaluate_vector_batch: 输出通道数(" +
                                    std::to_string(channels_dst.size()) + ")须等于通道数(" +
                                    std::to_string(channel_count_) + ")");
    }
    for (std::size_t channel = 0; channel < channel_count_; ++channel) {
        if (channels_dst[channel].size() != x_new.size()) {
            throw std::invalid_argument("CubicSpline1D::evaluate_vector_batch: 通道 " +
                                        std::to_string(channel) + " 的输出长须等于自变量长(" +
                                        std::to_string(x_new.size()) + ")");
        }
        for (std::size_t point = 0; point < x_new.size(); ++point) {
            channels_dst[channel][point] = evaluate_channel(channel, x_new[point]);
        }
    }
}

CubicSpline3D::CubicSpline3D(std::span<const double> nodes_x, std::span<const double> nodes_y,
                             std::span<const double> nodes_z, std::span<const double> values,
                             SplineBoundary boundary) {
    validate_nodes(nodes_x, boundary, "CubicSpline3D x");
    validate_nodes(nodes_y, boundary, "CubicSpline3D y");
    validate_nodes(nodes_z, boundary, "CubicSpline3D z");
    ngrid_x_ = nodes_x.size();
    ngrid_y_ = nodes_y.size();
    ngrid_z_ = nodes_z.size();
    const std::size_t total = ngrid_x_ * ngrid_y_ * ngrid_z_;
    if (values.size() != total) {
        throw std::invalid_argument("CubicSpline3D: values 长(" + std::to_string(values.size()) +
                                    ")须等于 nx·ny·nz(" + std::to_string(total) + ")");
    }
    nodes_x_.assign(nodes_x.begin(), nodes_x.end());
    nodes_y_.assign(nodes_y.begin(), nodes_y.end());
    nodes_z_.assign(nodes_z.begin(), nodes_z.end());
    for (std::vector<double>& table : tables_) {
        table.assign(total, 0.0);
    }
    std::copy(values.begin(), values.end(), tables_[0].begin());
    // 8 张 Hermite 数据表：沿各轴求一次节点导即得（混合偏导沿不同轴求导，故可交换）。
    apply_direction_derivatives(nodes_x, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 0, tables_[0],
                                tables_[1]);
    apply_direction_derivatives(nodes_y, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 1, tables_[0],
                                tables_[2]);
    apply_direction_derivatives(nodes_z, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 2, tables_[0],
                                tables_[4]);
    apply_direction_derivatives(nodes_y, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 1, tables_[1],
                                tables_[3]);
    apply_direction_derivatives(nodes_z, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 2, tables_[1],
                                tables_[5]);
    apply_direction_derivatives(nodes_z, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 2, tables_[2],
                                tables_[6]);
    apply_direction_derivatives(nodes_x, boundary, ngrid_x_, ngrid_y_, ngrid_z_, 0, tables_[6],
                                tables_[7]);
}

std::span<const double> CubicSpline3D::hermite_table(std::size_t index) const {
    if (index >= HERMITE_TABLE_COUNT) {
        throw std::out_of_range("CubicSpline3D::hermite_table: 表下标 " + std::to_string(index) +
                                " 越界（表张数 " + std::to_string(HERMITE_TABLE_COUNT) + "）");
    }
    return std::span<const double>(tables_[index].data(), tables_[index].size());
}

double CubicSpline3D::evaluate(double x_new, double y_new, double z_new) const {
    const HermiteBasis weights_x = calc_hermite_basis(nodes_x_, x_new);
    const HermiteBasis weights_y = calc_hermite_basis(nodes_y_, y_new);
    const HermiteBasis weights_z = calc_hermite_basis(nodes_z_, z_new);
    double total = 0.0;
    // 2×2×2 节点 × 2×2×2 偏导表 = 64 项；与网格规模无关（见头文件"表示与稳定性"）。
    for (std::size_t slot_x = 0; slot_x < 2; ++slot_x) {
        for (std::size_t slot_y = 0; slot_y < 2; ++slot_y) {
            for (std::size_t slot_z = 0; slot_z < 2; ++slot_z) {
                const std::size_t offset =
                    (weights_x.node[slot_x] * ngrid_y_ + weights_y.node[slot_y]) * ngrid_z_ +
                    weights_z.node[slot_z];
                for (std::size_t deriv_x = 0; deriv_x < 2; ++deriv_x) {
                    const double weight_x = weights_x.weight[slot_x][deriv_x];
                    for (std::size_t deriv_y = 0; deriv_y < 2; ++deriv_y) {
                        const double weight_y = weight_x * weights_y.weight[slot_y][deriv_y];
                        for (std::size_t deriv_z = 0; deriv_z < 2; ++deriv_z) {
                            const double weight = weight_y * weights_z.weight[slot_z][deriv_z];
                            const std::size_t table_index = deriv_x + 2 * deriv_y + 4 * deriv_z;
                            total += tables_[table_index][offset] * weight;
                        }
                    }
                }
            }
        }
    }
    return total;
}

void CubicSpline3D::evaluate_batch(std::span<const double> x_new, std::span<const double> y_new,
                                   std::span<const double> z_new,
                                   std::span<double> values_new) const {
    if (y_new.size() != x_new.size() || z_new.size() != x_new.size() ||
        values_new.size() != x_new.size()) {
        throw std::invalid_argument(
            "CubicSpline3D::evaluate_batch: 三个自变量与输出须同长（收到 " +
            std::to_string(x_new.size()) + " / " + std::to_string(y_new.size()) + " / " +
            std::to_string(z_new.size()) + " / " + std::to_string(values_new.size()) + "）");
    }
    for (std::size_t point = 0; point < x_new.size(); ++point) {
        values_new[point] = evaluate(x_new[point], y_new[point], z_new[point]);
    }
}

} // namespace adm
