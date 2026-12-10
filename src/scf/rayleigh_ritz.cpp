#include "adm/scf/rayleigh_ritz.h"

#include <complex>
#include <cstddef>
#include <span>

#include "adm/parallel/comm_ops.h"
#include "adm/scf/linear_algebra.h"

// 三步的实现顺序与 Python 参考 `adm.scf.rayleigh_ritz`
// 逐句对应（见头文件的裁决 (b)/(c)/(d)）：
//   gemm 收缩（本地部分和）→ allreduce → 逐元共轭 → 厄米对称化 →
//   diagonalize → 取最低 nband → 旋转（transpose 非 conj）。
//
// 三个「顺序不可换」的地方，代码里各留一条注释：
//   ① 归约**在**对称化之前（对称化要的厄米共轭项来自别的 rank 的 G
//   行）；
//   ② 逐元共轭**在**对称化之前（否则对称化的是 hcc† 而非 hcc，
//   得到的是一张转置过的矩阵）；
//   ③ 旋转用 `TRANSPOSE` 而**不是** `CONJUGATE_TRANSPOSE`（后者破坏
//   `vcc† scc vcc = I`）。

namespace adm {
namespace {

using Complex = std::complex<double>;

// 空矩阵（0×0）是 NCPP 的「无 spsi」信号（头文件参数表）：DenseMatrix
// 的空句柄恒成立，故 `DenseMatrix spsi(0, 0)` 就是 Python 的 `spsi=None`。
bool is_empty(const DenseMatrix& matrix) noexcept {
    return matrix.rows() == 0 && matrix.cols() == 0;
}

// 紧凑行主序（ld == cols）：hcc/scc/evecs_all 要被平铺成 `span(data(), n*n)` 喂给
// diagonalize（3/11 的 span 核心没有 stride 概念），故这里不接受 padding。
bool is_compact(const DenseMatrix& matrix) noexcept {
    return matrix.ld() == matrix.cols();
}

bool matches(const DenseMatrix& matrix, std::size_t rows, std::size_t cols) noexcept {
    return matrix.rows() == rows && matrix.cols() == cols && is_compact(matrix);
}

// 逐元共轭（原地）：gemm 给的是 `psi·applied†`，而物理要的 hcc/scc
// 是它的**逐元共轭**（头文件裁决 (b) 的等式）。镜像 Python 的
// `subspace.conj() @ applied.T` 这一步。
void conjugate_in_place(DenseMatrix& matrix) noexcept {
    Complex* element = matrix.data();
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            element[row * matrix.ld() + column] = std::conj(element[row * matrix.ld() + column]);
        }
    }
}

// 厄米对称化 `0.5·(x + x†)`（原地）：gemm 的舍入使 hcc/scc
// 只在机器精度内厄米，而 `diagonalize` 走 LAPACK `uplo='U'`
// **只读上三角**——不对称化会让「结果取决于半个矩阵」（真非厄米噪声
// 被静默丢掉一半，物理错）。只走一遍上三角、成对写回：每对 (i,j)/(j,i)
// 先读后写，故原地安全。
void hermitian_symmetrize(DenseMatrix& matrix) noexcept {
    Complex* element = matrix.data();
    const std::size_t leading = matrix.ld();
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = row; column < matrix.cols(); ++column) {
            const Complex value =
                (element[row * leading + column] + std::conj(element[column * leading + row])) /
                2.0;
            element[row * leading + column] = value;
            element[column * leading + row] = std::conj(value);
        }
    }
}

RayleighRitzStatus to_rayleigh_ritz_status(GemmStatus status) noexcept {
    switch (status) {
    case GemmStatus::OK:
        return RayleighRitzStatus::OK;
    case GemmStatus::BAD_SHAPE:
        return RayleighRitzStatus::BAD_SHAPE;
    case GemmStatus::NOT_IMPLEMENTED:
        return RayleighRitzStatus::NOT_IMPLEMENTED;
    }
    return RayleighRitzStatus::BAD_SHAPE; // 不可达：枚举已穷举。
}

RayleighRitzStatus to_rayleigh_ritz_status(DiagonalizeStatus status) noexcept {
    switch (status) {
    case DiagonalizeStatus::OK:
        return RayleighRitzStatus::OK;
    case DiagonalizeStatus::BAD_SHAPE:
        return RayleighRitzStatus::BAD_SHAPE;
    case DiagonalizeStatus::NOT_POSITIVE_DEFINITE:
        return RayleighRitzStatus::NOT_POSITIVE_DEFINITE;
    case DiagonalizeStatus::SOLVER_FAILED:
        return RayleighRitzStatus::SOLVER_FAILED;
    }
    return RayleighRitzStatus::SOLVER_FAILED; // 不可达：枚举已穷举。
}

// 一张子空间矩阵（hcc 或 scc）的完整组装：本地 gemm → 跨 rank 归约 →
// 逐元共轭 → 厄米对称化。三个「顺序不可换」中的前两个就落在这里，
// 故只写一遍、hcc/scc 共用（差别只在右操作数）。
RayleighRitzStatus assemble_subspace_matrix(const CommunicationDomain& cd, const DenseMatrix& psi,
                                            const DenseMatrix& applied, DenseMatrix& product,
                                            DenseMatrix& contraction) noexcept {
    const RayleighRitzStatus gemm_status =
        to_rayleigh_ritz_status(gemm(Transpose::NONE, Transpose::CONJUGATE_TRANSPOSE,
                                     Complex(1.0, 0.0), psi, applied, Complex(0.0, 0.0), product));
    if (gemm_status != RayleighRitzStatus::OK) {
        return gemm_status;
    }
    // ① 归约在对称化之前：G 按 T003 分布，本地 gemm 只是部分和；
    // 对称化需要的厄米共轭项来自
    //    别 rank 的 G 行，本地算不出来。（归约与逐元共轭可交换，
    //    见头文件裁决 (c)。）
    const std::size_t entries = psi.rows() * psi.rows();
    allreduce(cd, product.data(), contraction.data(), entries);
    // ② 共轭在对称化之前：先拿到 hcc/scc 本身，再对其求 0.5·(x + x†)。
    conjugate_in_place(contraction);
    hermitian_symmetrize(contraction);
    return RayleighRitzStatus::OK;
}

} // namespace

RayleighRitzStatus rayleigh_ritz(const CommunicationDomain& cd, const DenseMatrix& psi,
                                 const DenseMatrix& hpsi, const DenseMatrix& spsi,
                                 std::size_t nband, std::span<double> evals,
                                 DenseMatrix& psi_rotated, DenseMatrix& hpsi_rotated,
                                 DenseMatrix& vcc, DenseMatrix& hcc, DenseMatrix& scc,
                                 DenseMatrix& subspace_product, std::span<double> evals_all,
                                 DenseMatrix& evecs_all, std::span<std::complex<double>> work,
                                 std::span<double> real_work) {
    const std::size_t nstart = psi.rows();
    const std::size_t ng_local = psi.cols();

    // ① 守卫。`nband` 守卫在**最前面**：非法请求不烧一次 ng 长度收缩、
    // 更不做任何通信
    //    （Python 参考同一顺序）。形状按「输入 → 输出 →
    //    工作区」逐组比对。
    if (nband < 1 || nband > nstart || !is_compact(psi)) {
        return RayleighRitzStatus::BAD_SHAPE;
    }
    if (!matches(hpsi, nstart, ng_local)) {
        return RayleighRitzStatus::BAD_SHAPE;
    }
    const bool identity_overlap = is_empty(spsi);
    if (!identity_overlap && !matches(spsi, nstart, ng_local)) {
        return RayleighRitzStatus::BAD_SHAPE;
    }
    if (evals.size() != nband || !matches(psi_rotated, nband, ng_local) ||
        !matches(hpsi_rotated, nband, ng_local) || !matches(vcc, nstart, nband)) {
        return RayleighRitzStatus::BAD_SHAPE;
    }
    if (!matches(hcc, nstart, nstart) || !matches(scc, nstart, nstart) ||
        !matches(subspace_product, nstart, nstart)) {
        return RayleighRitzStatus::BAD_SHAPE;
    }
    if (evals_all.size() != nstart || !matches(evecs_all, nstart, nstart)) {
        return RayleighRitzStatus::BAD_SHAPE;
    }
    // work/real_work 的长度契约由 3/11
    // 的尺寸函数给出（不足是调用方的程序错误，那边的 debug
    // 断言负责）——这里不重复判定，免得同一约束在两处漂移。

    // ② 子空间投影：hcc = ψ†Hψ、scc = ψ†Sψ（收缩维 = 全全局 ng_local；NCPP
    // 时 spsi ≡ psi）。
    RayleighRitzStatus status = assemble_subspace_matrix(cd, psi, hpsi, subspace_product, hcc);
    if (status != RayleighRitzStatus::OK) {
        return status;
    }
    status =
        assemble_subspace_matrix(cd, psi, identity_overlap ? psi : spsi, subspace_product, scc);
    if (status != RayleighRitzStatus::OK) {
        return status;
    }

    // ③ 广义本征 hcc·c = ε·scc·c（复用 3/11：span 核心，
    // 不重写本征算法）。紧凑矩阵的 data()
    //    就是 nstart² 的平铺，正好是它的 span 契约。升序、Hartree、evecs_all†
    //    scc evecs_all = I。
    const std::span<const Complex> hamiltonian(hcc.data(), nstart * nstart);
    const std::span<const Complex> overlap(scc.data(), nstart * nstart);
    const std::span<Complex> evecs(evecs_all.data(), nstart * nstart);
    status = to_rayleigh_ritz_status(
        diagonalize(hamiltonian, overlap, evals_all, evecs, work, real_work));
    if (status != RayleighRitzStatus::OK) {
        return status;
    }

    // ④ 取**最低 nband**：evals 是升序前 nband；vcc 从 evecs_all 的列 j < nband
    // 提取（跨步行 →
    //    紧凑列）。丢弃尾部即扩增子空间的余谱（nstart == nband 时全取）。
    for (std::size_t band = 0; band < nband; ++band) {
        evals[band] = evals_all[band];
        for (std::size_t row = 0; row < nstart; ++row) {
            vcc.data()[row * nband + band] = evecs_all.data()[row * nstart + band];
        }
    }

    // ⑤ 旋转 psi_rotated = vccᵀ·psi（**transpose 非 conj**）：op(vcc) 是 (nband,
    // nstart)，收缩维
    //    nstart 在各 rank replicated、输出 nband×ng_local 留在本地 ⇒
    //    **无通信**。hpsi_rotated 是同一旋转下的 Hψ（Davidson 残差缓存）。
    //    用共轭转置会得到 Σ_i conj(vcc[i,k])·psi[i]，既不是本征矢展开，
    //    也破坏 vcc† scc vcc = I（正确性判据见测试）。
    status = to_rayleigh_ritz_status(gemm(Transpose::TRANSPOSE, Transpose::NONE, Complex(1.0, 0.0),
                                          vcc, psi, Complex(0.0, 0.0), psi_rotated));
    if (status != RayleighRitzStatus::OK) {
        return status;
    }
    return to_rayleigh_ritz_status(gemm(Transpose::TRANSPOSE, Transpose::NONE, Complex(1.0, 0.0),
                                        vcc, hpsi, Complex(0.0, 0.0), hpsi_rotated));
}

} // namespace adm
