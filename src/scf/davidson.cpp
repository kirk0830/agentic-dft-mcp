#include "adm/scf/davidson.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include "adm/parallel/comm_ops.h"
#include "adm/scf/linear_algebra.h"
#include "adm/scf/rayleigh_ritz.h"

// 迭代体与 Python 参考 `adm.scf.davidson` 逐句对应（见头文件「迭代 9 步」）。两个「只能用
// 缓存」的地方各留一条注释：残差**不重调** apply_h（决策 4），重启**不重调** apply_h。
//
// 每轮的借用视图（DenseMatrix 的引用模式，零分配）：
//   - psi/hpsi/spsi 的 (nstart, ng_local) 行块：父矩阵末维就是 ng_local，天然紧凑；
//   - 子空间方阵（hcc/scc/product/evecs_all）与 vcc：借用 scratch 的**前 nstart²/nstart·nband
//     个元素、ld = nstart/nband**（内容是 scratch，布局不必跨轮稳定；RR 要求紧凑）。

namespace adm {
namespace {

using Complex = std::complex<double>;

bool is_empty(const DenseMatrix& matrix) noexcept {
    return matrix.rows() == 0 && matrix.cols() == 0;
}

bool is_compact(const DenseMatrix& matrix) noexcept {
    return matrix.ld() == matrix.cols();
}

bool matches(const DenseMatrix& matrix, std::size_t rows, std::size_t cols) noexcept {
    return matrix.rows() == rows && matrix.cols() == cols && is_compact(matrix);
}

// 零分配借用视图（裁决 c）：从更大缓冲的首元素起，紧凑形状 (rows, cols)。
DenseMatrix borrow(Complex* data, std::size_t rows, std::size_t cols) noexcept {
    return DenseMatrix(rows, cols, cols, std::span<Complex>(data, rows * cols));
}

DavidsonStatus to_davidson_status(RayleighRitzStatus status) noexcept {
    switch (status) {
    case RayleighRitzStatus::OK:
        return DavidsonStatus::OK;
    case RayleighRitzStatus::BAD_SHAPE:
        return DavidsonStatus::BAD_SHAPE;
    case RayleighRitzStatus::NOT_IMPLEMENTED:
        return DavidsonStatus::NOT_IMPLEMENTED;
    case RayleighRitzStatus::NOT_POSITIVE_DEFINITE:
        return DavidsonStatus::NOT_POSITIVE_DEFINITE;
    case RayleighRitzStatus::SOLVER_FAILED:
        return DavidsonStatus::SOLVER_FAILED;
    }
    return DavidsonStatus::SOLVER_FAILED; // 不可达：枚举已穷举。
}

// 紧凑矩阵的一行（含 padding 时按 ld 走，调用方已保证紧凑，这里统一走 ld 免得分叉）。
Complex* row_of(DenseMatrix& matrix, std::size_t row) noexcept {
    return matrix.data() + row * matrix.ld();
}

// gemm 的状态也并进同一张码表（3/12 的 S≠I 路径要用它把 Sψ 旋转，失败须原样上报）。
DavidsonStatus to_davidson_status(GemmStatus status) noexcept {
    switch (status) {
    case GemmStatus::OK:
        return DavidsonStatus::OK;
    case GemmStatus::BAD_SHAPE:
        return DavidsonStatus::BAD_SHAPE;
    case GemmStatus::NOT_IMPLEMENTED:
        return DavidsonStatus::NOT_IMPLEMENTED;
    }
    return DavidsonStatus::SOLVER_FAILED; // 不可达：枚举已穷举。
}

} // namespace

std::size_t davidson_work_size(std::size_t nbase_x, std::size_t nband) {
    const std::size_t square = nbase_x * nbase_x;
    // hcc + scc + subspace_product + evecs_all（各 nbase_x²）+ vcc（nbase_x·nband）+ LAPACK work。
    return 4 * square + nbase_x * nband + diagonalize_work_size(nbase_x);
}

std::size_t davidson_real_work_size(std::size_t ng_local, std::size_t nbase_x, std::size_t nband) {
    // Teter 因子（ng_local）+ 上一轮 ε + 残差范数 send/recv（各 nband，真残差范数与预条件
    // 方向范数分时复用）+ RR 全谱 ε（nbase_x）+ LAPACK real work。前四块顺序固定。
    return ng_local + 3 * nband + nbase_x + diagonalize_real_work_size(nbase_x);
}

DavidsonStatus teter_preconditioner(std::span<const double> kinetic,
                                    std::span<double> preconditioner) {
    if (kinetic.size() != preconditioner.size()) {
        return DavidsonStatus::BAD_SHAPE;
    }
    for (std::size_t ig = 0; ig < kinetic.size(); ++ig) {
        const double energy = kinetic[ig];
        // P = 1 + x + sqrt(1 + (x−1)²)：x 是 Hartree 动能（RULES §5），x=0 时 P=2（球内
        // G=0 项的分母不会是 0）。
        preconditioner[ig] = 1.0 + energy + std::sqrt(1.0 + (energy - 1.0) * (energy - 1.0));
    }
    return DavidsonStatus::OK;
}

DavidsonStatus davidson(const CommunicationDomain& cd, const DavidsonApplier& apply_h,
                        const DavidsonApplier& apply_s, const DenseMatrix& psi_init,
                        std::size_t nband, std::span<const double> kinetic, double energy_tolerance,
                        double residual_tolerance, std::size_t max_iterations,
                        std::size_t expansion_factor, std::size_t max_subspace, DenseMatrix& psi,
                        DenseMatrix& hpsi, DenseMatrix& spsi, DenseMatrix& correction,
                        DenseMatrix& psi_rotated, DenseMatrix& hpsi_rotated,
                        DenseMatrix& spsi_rotated, std::span<double> evals,
                        std::span<bool> converged, std::span<double> residual_norms,
                        std::size_t& niter, std::span<std::complex<double>> subspace_work,
                        std::span<double> real_work) {
    // ① 参数与形状护栏：全部在动工作区之前返回（不用零桩假装成功）。顺序按「参数 → 输入 →
    //    输出/工作区」，与 RR 的守卫同构。
    if (nband < 1 || max_iterations < 1 || expansion_factor < 2 || !(energy_tolerance > 0.0) ||
        !(residual_tolerance > 0.0)) {
        return DavidsonStatus::BAD_PARAM;
    }
    if (expansion_factor > static_cast<std::size_t>(-1) / nband) {
        return DavidsonStatus::BAD_PARAM; // nbase_x = expansion_factor·nband 会溢出（不回绕）
    }
    const std::size_t nbase_x = expansion_factor * nband;
    if (max_subspace != 0 && nbase_x >= max_subspace) {
        return DavidsonStatus::BAD_PARAM;
    }
    if (!apply_h) {
        return DavidsonStatus::BAD_PARAM;
    }
    const bool with_overlap = static_cast<bool>(apply_s);

    // ng_local == 0（本 rank 无球内 G 列）是**合法**的分布形态（T003），不是形状错误：
    // 形状一致性由「各矩阵列数 == kinetic 长度」保证。
    if (psi_init.rows() != nband || !is_compact(psi_init)) {
        return DavidsonStatus::BAD_SHAPE;
    }
    const std::size_t ng_local = psi_init.cols();
    if (kinetic.size() != ng_local) {
        return DavidsonStatus::BAD_SHAPE;
    }
    if (!matches(psi, nbase_x, ng_local) || !matches(hpsi, nbase_x, ng_local) ||
        !matches(correction, nband, ng_local) || !matches(psi_rotated, nband, ng_local) ||
        !matches(hpsi_rotated, nband, ng_local)) {
        return DavidsonStatus::BAD_SHAPE;
    }
    if (with_overlap) {
        if (!matches(spsi, nbase_x, ng_local) || !matches(spsi_rotated, nband, ng_local)) {
            return DavidsonStatus::BAD_SHAPE;
        }
    } else if (!is_empty(spsi) || !is_empty(spsi_rotated)) {
        return DavidsonStatus::BAD_SHAPE;
    }
    if (evals.size() != nband || converged.size() != nband || residual_norms.size() != nband) {
        return DavidsonStatus::BAD_SHAPE;
    }

    // ② 工作区切片：子空间尺度（裁决 b）与逐 rank 标量各自一块（布局是本层实现细节）。
    Complex* const subspace_scratch = subspace_work.data();
    const std::size_t square = nbase_x * nbase_x;
    Complex* const hcc_data = subspace_scratch;
    Complex* const scc_data = hcc_data + square;
    Complex* const product_data = scc_data + square;
    Complex* const evecs_data = product_data + square;
    Complex* const vcc_data = evecs_data + square;
    const std::span<Complex> lapack_work = subspace_work.subspan(4 * square + nbase_x * nband);

    double* const real_scratch = real_work.data();
    double* const preconditioner = real_scratch;
    double* const previous_evals = preconditioner + ng_local;
    double* const norm_send = previous_evals + nband;
    double* const norm_recv = norm_send + nband;
    double* const evals_all = norm_recv + nband;
    const std::span<double> real_lapack = real_work.subspan(ng_local + 3 * nband + nbase_x);

    // ③ Teter 因子只算一次（逐元本地，无通信）：每轮残差都除同一组因子。
    if (teter_preconditioner(kinetic, std::span<double>(preconditioner, ng_local)) !=
        DavidsonStatus::OK) {
        return DavidsonStatus::BAD_SHAPE;
    }

    // ④ 起始：psi[0:nband) ← 猜测，hpsi[0:nband) ← Hψ（**唯一**对猜测调算符的地方）。
    std::copy_n(psi_init.data(), nband * ng_local, psi.data());
    {
        const DenseMatrix vectors = borrow(psi.data(), nband, ng_local);
        DenseMatrix applied = borrow(hpsi.data(), nband, ng_local);
        apply_h(vectors, applied);
    }
    if (with_overlap) {
        const DenseMatrix vectors = borrow(psi.data(), nband, ng_local);
        DenseMatrix applied = borrow(spsi.data(), nband, ng_local);
        apply_s(vectors, applied);
    }

    std::size_t nstart = nband;
    std::size_t unconverged_count = nband;
    bool previous_evals_valid = false; // 首轮无 prev ⇒ |Δε| 门视为过（ADR-0083 D13）
    niter = 0;

    for (std::size_t iteration = 1; iteration <= max_iterations; ++iteration) {
        // ⑤ 每轮子空间对角化：hcc/scc 的**唯一**组装点（决策 7：本层不维护第二份增量矩阵）。
        const DenseMatrix subspace = borrow(psi.data(), nstart, ng_local);
        const DenseMatrix applied_subspace = borrow(hpsi.data(), nstart, ng_local);
        const DenseMatrix overlap_subspace =
            with_overlap ? borrow(spsi.data(), nstart, ng_local) : DenseMatrix(0, 0);
        DenseMatrix rotation = borrow(vcc_data, nstart, nband);
        DenseMatrix hcc = borrow(hcc_data, nstart, nstart);
        DenseMatrix scc = borrow(scc_data, nstart, nstart);
        DenseMatrix product = borrow(product_data, nstart, nstart);
        DenseMatrix evecs = borrow(evecs_data, nstart, nstart);
        DavidsonStatus status = to_davidson_status(
            rayleigh_ritz(cd, subspace, applied_subspace, overlap_subspace, nband, evals,
                          psi_rotated, hpsi_rotated, rotation, hcc, scc, product,
                          std::span<double>(evals_all, nstart), evecs, lapack_work, real_lapack));
        niter = iteration;
        if (status != DavidsonStatus::OK) {
            return status;
        }

        // ⑥ 残差 r = (H − εS)ψ_Ritz **由缓存的 Ritz 旋转结果得到**（决策 4：绝不重调
        //    apply_h）。S ≠ I 时先把 Sψ 做同一旋转（vccᵀ·spsi，transpose 非 conj）——残差判据
        //    要覆盖全部带，故旋转在收敛判定**之前**做。
        if (with_overlap) {
            DenseMatrix spsi_rotated_matrix = borrow(spsi_rotated.data(), nband, ng_local);
            status = to_davidson_status(gemm(Transpose::TRANSPOSE, Transpose::NONE,
                                             Complex(1.0, 0.0), rotation, overlap_subspace,
                                             Complex(0.0, 0.0), spsi_rotated_matrix));
            if (status != DavidsonStatus::OK) {
                return status;
            }
        }
        // ⑦ 逐带残差双门（ADR-0083 D1/D13）。真残差全局范数：本地平方和 → allreduce（≤ nband
        //    个 double，scratch 现成）→ sqrt 进输出；**首轮只接受残差 ~0**（
        //    FIRST_ROUND_EXACT_NORM，精确本征基）判收敛——不是 < residual_tolerance（tolR 是
        //    抓粗差假收敛安全网、非精度门；warm-start 猜首轮不收敛，|Δε| 门自第二轮驱动精度）。
        for (std::size_t band = 0; band < nband; ++band) {
            const Complex* const applied_row = row_of(hpsi_rotated, band);
            const Complex* const overlap_row =
                row_of(with_overlap ? spsi_rotated : psi_rotated, band);
            const double energy = evals[band];
            double local_sum = 0.0;
            for (std::size_t ig = 0; ig < ng_local; ++ig) {
                local_sum += std::norm(applied_row[ig] - energy * overlap_row[ig]);
            }
            norm_send[band] = local_sum;
        }
        allreduce(cd, norm_send, norm_recv, nband);
        unconverged_count = 0;
        for (std::size_t band = 0; band < nband; ++band) {
            residual_norms[band] = std::sqrt(norm_recv[band]);
            const bool residual_done = previous_evals_valid
                                           ? residual_norms[band] < residual_tolerance
                                           : residual_norms[band] < FIRST_ROUND_EXACT_NORM;
            const bool delta_done = !previous_evals_valid ||
                                    std::abs(evals[band] - previous_evals[band]) < energy_tolerance;
            const bool done = residual_done && delta_done;
            converged[band] = done;
            if (!done) {
                ++unconverged_count;
            }
            previous_evals[band] = evals[band];
        }
        previous_evals_valid = true;
        if (unconverged_count == 0 || iteration == max_iterations) {
            break;
        }

        std::size_t target = 0;
        for (std::size_t band = 0; band < nband; ++band) {
            if (converged[band]) {
                continue;
            }
            const Complex* const applied_row = row_of(hpsi_rotated, band);
            const Complex* const overlap_row =
                row_of(with_overlap ? spsi_rotated : psi_rotated, band);
            Complex* const destination = row_of(correction, target);
            const double energy = evals[band];
            for (std::size_t ig = 0; ig < ng_local; ++ig) {
                destination[ig] = applied_row[ig] - energy * overlap_row[ig];
            }
            ++target;
        }

        // ⑧ Teter 预条件（x = kinetic，Hartree）+ 全局 Euclidean 范数：本地平方和 →
        //    allreduce → 各 rank 用**全局**范数归一本地行（裁决 d；缺归约则 P>1 当场分叉）。
        for (std::size_t band = 0; band < unconverged_count; ++band) {
            Complex* const row = row_of(correction, band);
            double local_sum = 0.0;
            for (std::size_t ig = 0; ig < ng_local; ++ig) {
                const Complex value = row[ig] / preconditioner[ig];
                row[ig] = value; // 原地写回预条件后的方向（归一在归约之后）
                local_sum += std::norm(value);
            }
            norm_send[band] = local_sum;
        }
        allreduce(cd, norm_send, norm_recv, unconverged_count);
        for (std::size_t band = 0; band < unconverged_count; ++band) {
            const double norm = std::sqrt(norm_recv[band]);
            if (!(norm >= RANK_DEFICIENT_NORM)) {
                return DavidsonStatus::RANK_DEFICIENT; // 决策 6 护栏：不静默给错误物理
            }
            Complex* const row = row_of(correction, band);
            const double inverse = 1.0 / norm;
            for (std::size_t ig = 0; ig < ng_local; ++ig) {
                row[ig] *= inverse;
            }
        }

        // ⑨ 重启：子空间放不下这一轮的新方向时塌缩回 nband 行（**缓存复用**，不重调
        //    apply_h）。塌缩后 nstart + unconverged_count ≤ 2·nband ≤ nbase_x 必成立。
        if (nstart + unconverged_count > nbase_x) {
            std::copy_n(psi_rotated.data(), nband * ng_local, psi.data());
            std::copy_n(hpsi_rotated.data(), nband * ng_local, hpsi.data());
            if (with_overlap) {
                std::copy_n(spsi_rotated.data(), nband * ng_local, spsi.data());
            }
            nstart = nband;
        }

        // ⑩ 追加（增量 notconv 个，非固定加倍）并**只对新方向**调算符。
        std::copy_n(correction.data(), unconverged_count * ng_local,
                    psi.data() + nstart * ng_local);
        {
            const DenseMatrix vectors =
                borrow(psi.data() + nstart * ng_local, unconverged_count, ng_local);
            DenseMatrix applied =
                borrow(hpsi.data() + nstart * ng_local, unconverged_count, ng_local);
            apply_h(vectors, applied);
        }
        if (with_overlap) {
            const DenseMatrix vectors =
                borrow(psi.data() + nstart * ng_local, unconverged_count, ng_local);
            DenseMatrix applied =
                borrow(spsi.data() + nstart * ng_local, unconverged_count, ng_local);
            apply_s(vectors, applied);
        }
        nstart += unconverged_count;
    }
    return unconverged_count == 0 ? DavidsonStatus::OK : DavidsonStatus::NOT_CONVERGED;
}

} // namespace adm
