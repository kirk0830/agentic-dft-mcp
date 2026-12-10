#include "adm/scf/dense_matrix.h"

#include <cassert>
#include <cblas.h>
#include <climits>
#include <complex>
#include <cstddef>
#include <span>

namespace adm {
namespace {

static_assert(sizeof(std::complex<double>) == 2 * sizeof(double) &&
                  alignof(std::complex<double>) == alignof(double),
              "cblas 的 COMPLEX*16 与 std::complex<double> 须二进制兼容（实部在前）");

// 行主序 buffer 的可达元素数下限：元素 (i, j) 在 `i*ld + j`，故最后一行最后一个元素是
// `(rows-1)*ld + (cols-1)`。
[[maybe_unused]] std::size_t reach(std::size_t rows, std::size_t cols,
                                   std::size_t leading_dimension) {
    if (rows == 0 || cols == 0) {
        return 0;
    }
    return (rows - 1) * leading_dimension + cols;
}

CBLAS_TRANSPOSE to_cblas(Transpose operation) {
    switch (operation) {
    case Transpose::NONE:
        return CblasNoTrans;
    case Transpose::TRANSPOSE:
        return CblasTrans;
    case Transpose::CONJUGATE_TRANSPOSE:
        return CblasConjTrans;
    }
    return CblasNoTrans; // 不可达：枚举已穷举（保底让编译器不告警）。
}

// `product = beta·product`（k == 0 的退化 gemm；只在有效区缩放，padding 不动）。
void scale_product(std::complex<double> beta, DenseMatrix& product) {
    std::complex<double>* element = product.data();
    for (std::size_t row = 0; row < product.rows(); ++row) {
        for (std::size_t column = 0; column < product.cols(); ++column) {
            element[row * product.ld() + column] *= beta;
        }
    }
}

} // namespace

DenseMatrix::DenseMatrix(std::size_t rows, std::size_t cols) : DenseMatrix(rows, cols, cols) {}

DenseMatrix::DenseMatrix(std::size_t rows, std::size_t cols, std::size_t leading_dimension)
    : storage_(rows * leading_dimension), rows_(rows), cols_(cols),
      leading_dimension_(leading_dimension) {}

DenseMatrix::DenseMatrix(std::size_t rows, std::size_t cols, std::size_t leading_dimension,
                         std::span<std::complex<double>> borrowed)
    : borrowed_(borrowed), rows_(rows), cols_(cols), leading_dimension_(leading_dimension) {
    // 引用模式只做「外部存储够不够」的 debug 断言：不足是调用方构造错误（同 BufferView 的
    // 越界断言），不是数据错误；Release 下不静默修正（数据在外，本类型无从修正）。
    assert(borrowed.size() >= reach(rows, cols, leading_dimension) &&
           "引用模式的 span 须覆盖 (rows-1)*ld + cols 个元素");
}

std::size_t DenseMatrix::rows() const noexcept {
    return rows_;
}

std::size_t DenseMatrix::cols() const noexcept {
    return cols_;
}

std::size_t DenseMatrix::ld() const noexcept {
    return leading_dimension_;
}

std::complex<double>* DenseMatrix::data() noexcept {
    return holds_storage() ? storage_.data() : borrowed_.data();
}

const std::complex<double>* DenseMatrix::data() const noexcept {
    return holds_storage() ? storage_.data() : borrowed_.data();
}

BufferView<std::complex<double>> DenseMatrix::view() noexcept {
    if (rows_ == 0 || cols_ == 0) {
        // 空矩阵的视图是空视图（rank 0）：`build_view` 的越界判据在 0 元素上没有意义，
        // 这里显式给出空视图，免得空矩阵的 view() 在 debug 下撞断言。
        return BufferView<std::complex<double>>{};
    }
    const std::size_t shape[2] = {rows_, cols_};
    const std::size_t stride[2] = {leading_dimension_, 1};
    return detail::build_view(data(), capacity(), shape, stride);
}

BufferView<const std::complex<double>> DenseMatrix::view() const noexcept {
    if (rows_ == 0 || cols_ == 0) {
        return BufferView<const std::complex<double>>{};
    }
    const std::size_t shape[2] = {rows_, cols_};
    const std::size_t stride[2] = {leading_dimension_, 1};
    return detail::build_view<const std::complex<double>>(data(), capacity(), shape, stride);
}

const BlacsHandle* DenseMatrix::blacs() const noexcept {
    return blacs_;
}

void DenseMatrix::attach_blacs(const BlacsHandle* handle) noexcept {
    blacs_ = handle;
}

bool DenseMatrix::holds_storage() const noexcept {
    // 拥有模式由构造决定；空矩阵（0×0）两种模式都空，此时 data() 恒 nullptr，无歧义。
    return storage_.size() != 0;
}

std::size_t DenseMatrix::capacity() const noexcept {
    return holds_storage() ? storage_.size() : borrowed_.size();
}

GemmStatus gemm(Transpose trans_left, Transpose trans_right, std::complex<double> alpha,
                const DenseMatrix& left, const DenseMatrix& right, std::complex<double> beta,
                DenseMatrix& product) {
    // ① 分派：分布式路径整体未实现（step4），故先如实报「未实现」，不对 2D 块循环做半套
    //    形状校验——那会让人误以为分布式已被支持（ADR-0027 禁则 5 的零桩禁则）。
    if (left.blacs() != nullptr || right.blacs() != nullptr || product.blacs() != nullptr) {
        return GemmStatus::NOT_IMPLEMENTED;
    }

    // ② 形状/布局守卫（串行路径；BLAS 自己不报错，守卫必须在 free function 边界）。
    const std::size_t left_rows = trans_left == Transpose::NONE ? left.rows() : left.cols();
    const std::size_t inner = trans_left == Transpose::NONE ? left.cols() : left.rows();
    const std::size_t inner_right = trans_right == Transpose::NONE ? right.rows() : right.cols();
    const std::size_t right_cols = trans_right == Transpose::NONE ? right.cols() : right.rows();
    if (left.ld() < left.cols() || right.ld() < right.cols() || product.ld() < product.cols() ||
        inner != inner_right || product.rows() != left_rows || product.cols() != right_cols) {
        return GemmStatus::BAD_SHAPE;
    }

    // ③ 退化情形（见头文件）：空积是合法 no-op；k == 0 时按定义只剩 beta·product。
    if (left_rows == 0 || right_cols == 0) {
        return GemmStatus::OK;
    }
    if (inner == 0) {
        scale_product(beta, product);
        return GemmStatus::OK;
    }

    assert(left_rows <= static_cast<std::size_t>(INT_MAX) &&
           inner <= static_cast<std::size_t>(INT_MAX) &&
           right_cols <= static_cast<std::size_t>(INT_MAX) &&
           "维数超出 cblas 的 32 位整型参数范围");
    assert(left.ld() <= static_cast<std::size_t>(INT_MAX) &&
           right.ld() <= static_cast<std::size_t>(INT_MAX) &&
           product.ld() <= static_cast<std::size_t>(INT_MAX) &&
           "前导维超出 cblas 的 32 位整型参数范围");

    const int rows = static_cast<int>(left_rows);
    const int shared = static_cast<int>(inner);
    const int columns = static_cast<int>(right_cols);
    const int left_ld = static_cast<int>(left.ld());
    const int right_ld = static_cast<int>(right.ld());
    const int product_ld = static_cast<int>(product.ld());

    // serial host 路径：行主序复数 gemm，trans 由 BLAS 在缓冲上解释（不转置拷贝、无工作区、
    // 零堆分配）。OpenBLAS 支持 `CblasRowMajor` + `CblasConjTrans`（两操作数皆实测）。
    cblas_zgemm(CblasRowMajor, to_cblas(trans_left), to_cblas(trans_right), rows, columns, shared,
                &alpha, left.data(), left_ld, right.data(), right_ld, &beta, product.data(),
                product_ld);
    return GemmStatus::OK;
}

} // namespace adm
