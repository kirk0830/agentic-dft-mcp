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

// 单盒加权内积：固定点序串行求和——结果与线程数 / rank 数无关的确定性来源。
template <typename Scalar>
Scalar weighted_pair_sum(const BoxQuadratureView<Scalar>& view) noexcept {
    Scalar total{};
    for (std::size_t point_index = 0; point_index < view.weights.size(); ++point_index) {
        if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
            total += std::conj(view.f_values[point_index]) * view.g_values[point_index] *
                     view.weights[point_index];
        } else {
            total +=
                view.f_values[point_index] * view.g_values[point_index] * view.weights[point_index];
        }
    }
    return total;
}

// 盒间并行（OpenMP 运行时按 OMP_NUM_THREADS 取线程数，核内不设线程数）；盒内串行 ⇒ 逐位可复现。
template <typename Scalar>
void calc_box_range(std::span<const BoxQuadratureView<Scalar>> boxes, std::size_t begin,
                    std::size_t stop, std::span<Scalar> results) {
#pragma omp parallel for schedule(static)
    for (std::size_t box_index = begin; box_index < stop; ++box_index) {
        results[box_index] = weighted_pair_sum(boxes[box_index]);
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

// 局部输入校验：写局部 error 而不立即抛——MPI 多 rank 须先过集体守卫再全 rank 一致抛，
// 否则单 rank 抛异常会让对端挂在集合通信上。
template <typename Scalar>
void validate_boxes(std::span<const BoxQuadratureView<Scalar>> boxes, std::string& error) {
    for (std::size_t box_index = 0; box_index < boxes.size(); ++box_index) {
        const BoxQuadratureView<Scalar>& view = boxes[box_index];
        const std::size_t npt = view.weights.size();
        if (view.f_values.size() != npt) {
            error = "integrate_boxes 第 " + std::to_string(box_index) + " 盒：f_values 长 " +
                    std::to_string(view.f_values.size()) + " != weights 长 " + std::to_string(npt);
            return;
        }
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
    }
}

// 集体输入守卫：全 rank 无条件参与（任何局部错误都在此处才抛），返回一致判定结果。
void guard_inputs(const CommunicationDomain& cd, std::size_t box_count, const std::string& error,
                  std::string& rejection) {
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t guard_send[2] = {box_count, error.empty() ? 0U : 1U};
    std::vector<std::size_t> guard_recv(2U * nrank, 0U);
    allgather(cd, guard_send, 2U, guard_recv.data());
    const std::size_t shared_box_count = guard_recv[0];
    bool any_invalid = false;
    bool count_matches = true;
    for (std::size_t rank = 0; rank < nrank; ++rank) {
        if (guard_recv[2U * rank] != shared_box_count) {
            count_matches = false;
        }
        if (guard_recv[2U * rank + 1U] != 0U) {
            any_invalid = true;
        }
    }
    if (any_invalid) {
        rejection = error.empty() ? "integrate_boxes：另一个 rank 的输入非法（集合调用要求各 "
                                    "rank 的输入合法）"
                                  : error;
        return;
    }
    if (!count_matches) {
        rejection = "integrate_boxes：各 rank 的盒数必须一致（集合调用的公共输入）";
    }
}

} // namespace

template <typename Scalar>
void integrate_boxes(const BoxQuadrature& quadrature,
                     std::span<const BoxQuadratureView<Scalar>> boxes, std::span<Scalar> results) {
    static_assert(SUPPORTED_SCALAR<Scalar>, "integrate_boxes 仅支持 float64 与 complex128");
    const CommunicationDomain& cd = quadrature.domain();
    std::string local_error;
    if (results.size() != boxes.size()) {
        local_error = "integrate_boxes：results 长 " + std::to_string(results.size()) +
                      " != 盒数 " + std::to_string(boxes.size());
    } else {
        validate_boxes(boxes, local_error);
    }

    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    if (nrank == 1U) {
        if (!local_error.empty()) {
            throw std::invalid_argument(local_error);
        }
        calc_box_range(boxes, 0U, boxes.size(), results);
        return;
    }

    std::string rejection;
    guard_inputs(cd, boxes.size(), local_error, rejection);
    if (!rejection.empty()) {
        throw std::invalid_argument(rejection);
    }
    if (boxes.empty()) {
        return;
    }

    std::size_t begin = 0U;
    std::size_t stop = 0U;
    owned_range(boxes.size(), static_cast<std::size_t>(cd.rank()), nrank, begin, stop);
    std::vector<Scalar> contribution(boxes.size(), Scalar{});
    calc_box_range(boxes, begin, stop, std::span<Scalar>(contribution));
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
