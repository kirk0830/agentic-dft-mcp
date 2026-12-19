#include "adm/pw/box_quadrature.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "adm/parallel/comm_ops.h"

namespace adm {
namespace {

// 支持的标量档（ADR-0056 §2 口径：float64 / complex128；其余类型不隐式转换）。
template <typename Scalar>
constexpr bool SUPPORTED_SCALAR =
    std::is_same_v<Scalar, double> || std::is_same_v<Scalar, std::complex<double>>;

// 单盒加权内积（多行 f）：固定行序/点序串行求和——结果与线程数 / rank 数无关的确定性来源。
// 单行档（rows = 1）与 wave-21/W1 既有表达式/求和序逐字一致（逐位不变）。
template <typename Scalar>
void weighted_pair_sums(const BoxQuadratureView<Scalar>& view,
                        std::span<Scalar> result_rows) noexcept {
    const std::size_t npt = view.weights.size();
    for (std::size_t row = 0; row < result_rows.size(); ++row) {
        Scalar total{};
        const Scalar* f_row = view.f_values.data();
        if (row > 0U) {
            f_row += row * npt;
        }
        for (std::size_t point_index = 0; point_index < npt; ++point_index) {
            if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
                total += std::conj(f_row[point_index]) * view.g_values[point_index] *
                         view.weights[point_index];
            } else {
                total += f_row[point_index] * view.g_values[point_index] *
                         view.weights[point_index];
            }
        }
        result_rows[row] = total;
    }
}

// 盒间并行（OpenMP 运行时按 OMP_NUM_THREADS 取线程数，核内不设线程数）；盒内串行 ⇒ 逐位可复现。
template <typename Scalar>
void calc_box_range(std::span<const BoxQuadratureView<Scalar>> boxes,
                    const std::vector<std::size_t>& row_offsets, std::size_t begin, std::size_t stop,
                    std::span<Scalar> results) {
#pragma omp parallel for schedule(static)
    for (std::size_t box_index = begin; box_index < stop; ++box_index) {
        const std::size_t offset = row_offsets[box_index];
        const std::size_t rows = row_offsets[box_index + 1U] - offset;
        weighted_pair_sums(boxes[box_index],
                           std::span<Scalar>(results.data() + offset, rows));
    }
}

// 连续均衡切段：rank 0..rem-1 各多一个盒（box_count < nrank 时后面的 rank 为空区间）。
void owned_range(std::size_t box_count, std::size_t rank, std::size_t nrank, std::size_t& begin,
                 std::size_t& stop) noexcept {
    const std::size_t base = box_count / nrank;
    const std::size_t remainder = box_count % nrank;
    begin = rank * base + std::min(rank, remainder);
    stop = begin + base + (rank < remainder ? 1U : 0U);
}

// 局部输入校验 + 行偏移前缀和（行数由 f_values 数据形状导出：npt > 0 时 rows = 长/npt ≥ 1；
// npt == 0 时 f_values 须空且按 1 行给 0 结果）。写局部 error 而不立即抛——MPI 多 rank 须先过
// 集体守卫再全 rank 一致抛，否则单 rank 抛异常会让对端挂在集合通信上。
template <typename Scalar>
void fill_row_offsets(std::span<const BoxQuadratureView<Scalar>> boxes,
                      std::vector<std::size_t>& row_offsets, std::string& error) {
    row_offsets.assign(boxes.size() + 1U, 0U);
    for (std::size_t box_index = 0; box_index < boxes.size(); ++box_index) {
        const BoxQuadratureView<Scalar>& view = boxes[box_index];
        const std::size_t npt = view.weights.size();
        if (view.g_values.size() != npt) {
            error = "integrate_boxes 第 " + std::to_string(box_index) + " 盒：g_values 长 " +
                    std::to_string(view.g_values.size()) + " != weights 长 " + std::to_string(npt);
            return;
        }
        if (view.points.size() != 3U * npt) {
            error = "integrate_boxes 第 " + std::to_string(box_index) + " 盒：points 长 " +
                    std::to_string(view.points.size()) +
                    " != 3 * 点数（点数 = " + std::to_string(npt) + "）";
            return;
        }
        std::size_t rows = 1U;
        if (npt == 0U) {
            if (!view.f_values.empty()) {
                error = "integrate_boxes 第 " + std::to_string(box_index) + " 盒：0 点盒的 "
                        "f_values 须为空（收到 " + std::to_string(view.f_values.size()) + "）";
                return;
            }
        } else {
            if (view.f_values.size() < npt || view.f_values.size() % npt != 0U) {
                error = "integrate_boxes 第 " + std::to_string(box_index) + " 盒：f_values 长 " +
                        std::to_string(view.f_values.size()) + " 须为点数 " +
                        std::to_string(npt) + " 的正整数倍（行数由数据形状导出）";
                return;
            }
            rows = view.f_values.size() / npt;
        }
        row_offsets[box_index + 1U] = row_offsets[box_index] + rows;
    }
}

// 集体输入守卫：全 rank 无条件参与（任何局部错误都在此处才抛），返回一致判定结果。
// 发送三项：盒数 / 局部非法标志 / results 长（批量行档须各 rank 一致）。
void guard_inputs(const CommunicationDomain& cd, std::size_t box_count, std::size_t result_size,
                  const std::string& error, std::string& rejection) {
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t guard_send[3] = {box_count, error.empty() ? 0U : 1U, result_size};
    std::vector<std::size_t> guard_recv(3U * nrank, 0U);
    allgather(cd, guard_send, 3U, guard_recv.data());
    const std::size_t shared_box_count = guard_recv[0];
    const std::size_t shared_result_size = guard_recv[2];
    bool any_invalid = false;
    bool shape_matches = true;
    for (std::size_t rank = 0; rank < nrank; ++rank) {
        if (guard_recv[3U * rank] != shared_box_count ||
            guard_recv[3U * rank + 2U] != shared_result_size) {
            shape_matches = false;
        }
        if (guard_recv[3U * rank + 1U] != 0U) {
            any_invalid = true;
        }
    }
    if (any_invalid) {
        rejection = error.empty() ? "integrate_boxes：另一个 rank 的输入非法（集合调用要求各 "
                                    "rank 的输入合法）"
                                  : error;
        return;
    }
    if (!shape_matches) {
        rejection = "integrate_boxes：各 rank 的盒数与 results 长必须一致（集合调用的公共输入）";
    }
}

} // namespace

template <typename Scalar>
void integrate_boxes(const BoxQuadrature& quadrature,
                     std::span<const BoxQuadratureView<Scalar>> boxes, std::span<Scalar> results) {
    static_assert(SUPPORTED_SCALAR<Scalar>, "integrate_boxes 仅支持 float64 与 complex128");
    const CommunicationDomain& cd = quadrature.domain();
    std::string local_error;
    std::vector<std::size_t> row_offsets;
    fill_row_offsets(boxes, row_offsets, local_error);
    if (local_error.empty() && results.size() != row_offsets.back()) {
        local_error = "integrate_boxes：results 长 " + std::to_string(results.size()) +
                      " != Σ 逐盒行数 " + std::to_string(row_offsets.back()) +
                      "（单行档每盒 1 行 ⇒ 等于盒数 " + std::to_string(boxes.size()) + "）";
    }

    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    if (nrank == 1U) {
        if (!local_error.empty()) {
            throw std::invalid_argument(local_error);
        }
        calc_box_range(boxes, row_offsets, 0U, boxes.size(), results);
        return;
    }

    std::string rejection;
    guard_inputs(cd, boxes.size(), results.size(), local_error, rejection);
    if (!rejection.empty()) {
        throw std::invalid_argument(rejection);
    }
    if (boxes.empty()) {
        return;
    }

    std::size_t begin = 0U;
    std::size_t stop = 0U;
    owned_range(boxes.size(), static_cast<std::size_t>(cd.rank()), nrank, begin, stop);
    std::vector<Scalar> contribution(results.size(), Scalar{});
    calc_box_range(boxes, row_offsets, begin, stop, std::span<Scalar>(contribution));
    allreduce(cd, contribution.data(), results.data(), contribution.size());
}

template void integrate_boxes<double>(const BoxQuadrature&,
                                      std::span<const BoxQuadratureView<double>>,
                                      std::span<double>);
template void
integrate_boxes<std::complex<double>>(const BoxQuadrature&,
                                      std::span<const BoxQuadratureView<std::complex<double>>>,
                                      std::span<std::complex<double>>);

} // namespace adm
