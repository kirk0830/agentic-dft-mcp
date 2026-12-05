#include "abk/scf/linear_algebra.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <complex>
#include <cstddef>
#include <span>

// LAPACK 的唯一入口点（本库首个 LAPACK 调用）：原型集中在这里，**不进公开头**
// （ADR-0027 禁则 6：公开头只暴露本层概念；调用方不需要知道背后是 LAPACK）。
//
// 两个 `asm` 标签把「C++ 里可读的名字」与「Fortran 符号」解耦：LAPACK 的符号名固定为
// `zheev_`/`zhegv_`（尾下划线 = gfortran 的隐式下划线），而尾下划线在 RULES §3 里是私有成员的
// 形式、不合法标识符形态；asm 标签让声明处写合规名、链接期仍绑到 Fortran 符号，不必为此加
// 命名豁免（docs/design/naming-exemptions.md 目前为空表）。形参不写名字：Fortran 的 `jobz`/
// `uplo`/`ldb`/`info` 这类短名不在本库命名规范内，而声明处的形参名对调用方无意义。
//
// `std::complex<double>` 与 Fortran `COMPLEX*16` 的二进制兼容是标准保证的
// （`reinterpret_cast<double(&)[2]>(z)` 且实部在前），故直接传指针；下面 static_assert 兜底。
extern "C" {
void zheev(const char*, const char*, const int*, std::complex<double>*, const int*, double*,
           std::complex<double>*, const int*, double*, int*) asm("zheev_");
void zhegv(const int*, const char*, const char*, const int*, std::complex<double>*, const int*,
           std::complex<double>*, const int*, double*, std::complex<double>*, const int*, double*,
           int*) asm("zhegv_");
}

namespace abk {
namespace {

static_assert(sizeof(std::complex<double>) == 2 * sizeof(double),
              "LAPACK COMPLEX*16 与 std::complex<double> 须二进制兼容");

// LAPACK 文档给的长度下限（zheev 与 zhegv 相同）：lwork >= max(1, 2n−1)、rwork >= max(1, 3n−2)。
std::size_t lapack_work_bound(std::size_t dimension) {
    return dimension == 0 ? 1 : 2 * dimension - 1;
}

std::size_t lapack_real_work_bound(std::size_t dimension) {
    return dimension == 0 ? 1 : 3 * dimension - 2;
}

// 把厄米输入的一**上三角**拷进工作矩阵（LAPACK 的列主序），其余清零。
//
// 转置是必须的：调用方给的是**行主序** `hamiltonian[i*dimension + j]`（ADR-0013 契约），LAPACK
// 读的是**列主序**的同一对 (i, j)（元素在 `matrix[i + j*lda]`）。少了这一步，「行主序的上三角」
// 会被 LAPACK 当成「列主序的下三角」，而这一半恰是本函数清零的部分 ⇒ 内核会拿一个只剩对角线
// 的矩阵去对角化（谱被平移的假结果，实测过）。
//
// 清零严格下三角有两个作用：① 让「只读上三角」这件事在内存里是确定的（不把调用方的下三角
// 垃圾带进 LAPACK，也不会让 valgrind 报未初始化读）；② 让「读错三角」（把 uplo 改成 'L'）
// 立刻变成可观测的错误——那时 LAPACK 看到的是全零严格下三角，谱会明显错。
// 对角元虚部按 LAPACK 约定置 0：厄米矩阵的对角元必为实数，留一个非零虚部只会让人误以为它在用。
void copy_upper_triangle(std::span<const std::complex<double>> source,
                         std::span<std::complex<double>> target, std::size_t dimension) {
    std::fill(target.begin(), target.end(), std::complex<double>(0.0, 0.0));
    for (std::size_t row = 0; row < dimension; ++row) {
        for (std::size_t column = row; column < dimension; ++column) {
            const std::complex<double> entry = source[row * dimension + column];
            target[row + column * dimension] =
                row == column ? std::complex<double>(entry.real(), 0.0) : entry;
        }
    }
}

} // namespace

std::size_t diagonalize_work_size(std::size_t dimension) {
    // H 的副本 + S 的副本 + LAPACK WORK（zhegv 就地销毁 A/B，故必须有这两份副本）。
    return 2 * dimension * dimension + lapack_work_bound(dimension);
}

std::size_t diagonalize_real_work_size(std::size_t dimension) {
    return lapack_real_work_bound(dimension);
}

DiagonalizeStatus diagonalize(std::span<const std::complex<double>> hamiltonian,
                              std::span<const std::complex<double>> overlap,
                              std::span<double> evals, std::span<std::complex<double>> evecs,
                              std::span<std::complex<double>> work, std::span<double> real_work) {
    const std::size_t dimension = evals.size();
    const bool with_overlap = !overlap.empty();
    const std::size_t matrix_size = dimension * dimension;
    if (hamiltonian.size() != matrix_size || evecs.size() != matrix_size ||
        (with_overlap && overlap.size() != matrix_size)) {
        return DiagonalizeStatus::BAD_SHAPE;
    }
    if (dimension == 0) {
        return DiagonalizeStatus::OK;
    }
    assert(dimension <= static_cast<std::size_t>(INT_MAX) &&
           "维数超出 LAPACK 的 32 位整型参数范围");
    assert(work.size() >= diagonalize_work_size(dimension) &&
           "work 长度须 >= diagonalize_work_size(dimension)");
    assert(real_work.size() >= diagonalize_real_work_size(dimension) &&
           "real_work 长度须 >= diagonalize_real_work_size(dimension)");

    // 工作区切片：两块 n² 副本在前，LAPACK WORK 在后（布局是实现细节，尺寸由 helper 给）。
    std::span<std::complex<double>> matrix = work.first(matrix_size);
    std::span<std::complex<double>> overlap_matrix = work.subspan(matrix_size, matrix_size);
    std::span<std::complex<double>> lapack_work = work.subspan(2 * matrix_size);
    assert(lapack_work.size() <= static_cast<std::size_t>(INT_MAX) &&
           "LAPACK WORK 长度超过 32 位整型参数范围");

    const int dim = static_cast<int>(dimension);
    const int leading_dimension = dim;
    const int lapack_work_length = static_cast<int>(lapack_work.size());
    int diagnostic = 0;

    copy_upper_triangle(hamiltonian, matrix, dimension);
    if (with_overlap) {
        copy_upper_triangle(overlap, overlap_matrix, dimension);
        const int itype = 1; // 1 ⇒ A x = λ B x（非 A B x = λ x，也不是 B A x = λ x）
        zhegv(&itype, "V", "U", &dim, matrix.data(), &leading_dimension, overlap_matrix.data(),
              &leading_dimension, evals.data(), lapack_work.data(), &lapack_work_length,
              real_work.data(), &diagnostic);
        // LAPACK 的广义约定：diagnostic > n 表示 B 的前 (diagnostic − n) 阶主子式非正定 ⇒ S 不是
        // 正定阵。
        if (diagnostic > dim) {
            return DiagonalizeStatus::NOT_POSITIVE_DEFINITE;
        }
        if (diagnostic != 0) {
            return DiagonalizeStatus::SOLVER_FAILED;
        }
    } else {
        zheev("V", "U", &dim, matrix.data(), &leading_dimension, evals.data(), lapack_work.data(),
              &lapack_work_length, real_work.data(), &diagnostic);
        if (diagnostic != 0) {
            return DiagonalizeStatus::SOLVER_FAILED;
        }
    }

    // LAPACK 把本征矢按**列**放在 matrix 里（column-major），本库对外是行主序的「列矢」：
    // evecs[i*n + j] = matrix[i + j*n]。
    for (std::size_t j = 0; j < dimension; ++j) {
        for (std::size_t i = 0; i < dimension; ++i) {
            evecs[i * dimension + j] = matrix[i + j * dimension];
        }
    }
    return DiagonalizeStatus::OK;
}

} // namespace abk
