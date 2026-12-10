#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "adm/core/buffer.h"
#include "adm/core/buffer_view.h"

// ADR-0029（用户 2026-12-05 确认设计）/ T009（docs/design/type-register.md）：
// scf 层的**稠密矩阵资源 handle**（`DenseMatrix`）+ **gemm free function**。
// 本文件是 C++ 本征求解栈的容器基础（wave-3/12），供 Rayleigh-Ritz（wave-3/13）收缩
// nstart×nstart 子空间矩阵；**永不物化 ng×ng**（ADR-0023 决策 1/7，禁 ng×ng 由调用方与
// 本层注释共同约束，gemm 本身是通用稠密乘）。
//
// 为什么是「薄资源 handle + linalg free function」而不是「矩阵类带 matmul/diagonalize 方法」
// （ADR-0009 / ADR-0029 裁决 1，ADR-0007）：
//   - DenseMatrix 只持**资源**（storage + layout + 可选 BLACS 分布句柄）与**资源访问器**；
//     领域算法（gemm / diagonalize）是 free function 取 handle。资源行为 ≠ 领域行为：
//     T004 CommunicationDomain / T006 Buffer 同构于此，而被 ADR-0013 否掉的是 ScfState 式
//     「无关物理量聚合 + 领域方法」的 god object。
//   - 「一个矩阵的 storage + layout + 可选分布句柄」是真构成一个矩阵资源的 cohesive 组合，
//     不是「分布函数记录」那类无关量聚合。
//
// 布局（ADR-0013 单一规范索引序；host **行主序**，与 hpsi / diagonalize 的 span 契约同一套）：
//   元素 (i, j) 在 `data()[i*ld + j]`，`0 ≤ i < rows`、`0 ≤ j < cols`、`ld ≥ cols`。
//   `ld > cols` 是**合法的 padding**（列切片/父矩阵子块），padding 内容不属矩阵值、任何算法
//   都不得读写它。serial host 只有这一种序；分布式 ScaLAPACK 的列主序 2D 块循环是
//   regime-inherent（step4 实现时在同接口下显式区分，ADR-0029 裁决 4），本卡不涉。
//
// 单位（RULES §5 原子单位）：DenseMatrix 只是复数矩阵资源，量纲由所存物理量决定（如 hcc/scc
// 的元素是 Hartree）；本层不解释物理量，也不在名字里夹带物理量（本类型只指称稠密矩阵）。
//
// 并行（ADR-0027 禁则 6 / ADR-0030）：里程碑 1 是 **serial host** —— 子空间尺度矩阵各 rank
// replicated，名 rank 串行算即得相同结果，**无 MPI、无 comm 参数**。分布式 BLACS/ScaLAPACK
// 路径是 step4（ADR-0019 戒过早 HPC）：本卡只留 `blacs()` 字段与**分派结构**，不实现。
//
// 内存生命周期（ADR-0019 第一原则）：gemm 在每次 Davidson 迭代里被调用，属热路径，故
// serial gemm **不做任何堆分配**（直接调 `cblas_zgemm`，无需工作区；trans 在行主序缓冲上原地
// 由 BLAS 解释，不做转置拷贝）。DenseMatrix 的拥有模式在**构造期**分配一次，之后跨迭代复用。

namespace adm {

// step4 预留：BLACS 2D 块循环分布句柄（BLACS context 联 T004 CommunicationDomain + 9 元
// descriptor + 全局/本地形状）。本卡**只留类型占位与指针字段**，不含任何字段与算法
// （ScaLAPACK 实现是 step4，ADR-0019）：存在性即语义——矩阵带句柄 ⇒ 分布式路径；不带 ⇒
// serial host BLAS/LAPACK。真实 descriptor 落地时在本类型上填内容，调用方不因本卡写法返工。
struct BlacsHandle {};

// T009：稠密矩阵资源 handle。两种存储模式（构造期定，之后不变）：
//   - **拥有模式**：内部持 `Buffer<std::complex<double>>`，RAII 释放；容量 `rows*ld`。
//   - **引用模式**（非拥有，零拷贝 ADR-0014）：包裹外部 `std::span`，不释放；须覆盖
//     `(rows-1)*ld + cols` 个元素（允许是从更大缓冲里切出的子块）。
// 名字只指称稠密矩阵资源，不指称物理量；未来 NAO 原子基路线的稀疏矩阵是另立的
// `SparseMatrix`（dense/sparse 自此区分），本类型不预设稀疏字段。
class DenseMatrix {
public:
    // 拥有模式，紧凑行主序（ld = cols）。
    explicit DenseMatrix(std::size_t rows, std::size_t cols);

    // 拥有模式，显式前导维（`leading_dimension >= cols`；padding 不初始化，调用方/算法不读它）。
    DenseMatrix(std::size_t rows, std::size_t cols, std::size_t leading_dimension);

    // 引用模式：包裹外部存储，不拥有、不复制、不释放（零拷贝）。
    DenseMatrix(std::size_t rows, std::size_t cols, std::size_t leading_dimension,
                std::span<std::complex<double>> borrowed);

    // 复制被禁止：矩阵资源的隐式深拷贝是隐藏的 O(rows·ld) 成本（ADR-0019）；需要副本时
    // 调用方显式建新 handle 再拷元素。移动是 O(1) 的句柄转移（拥有模式下 Buffer 的缓冲指针
    // 随 vector 一起转移，故 data() 仍指向同一块存储）。
    DenseMatrix(const DenseMatrix&) = delete;
    DenseMatrix& operator=(const DenseMatrix&) = delete;
    DenseMatrix(DenseMatrix&&) noexcept = default;
    DenseMatrix& operator=(DenseMatrix&&) noexcept = default;
    ~DenseMatrix() = default;

    // --- 资源访问器（无领域算法：矩阵乘、对角化都是 free function，ADR-0009）-------------
    std::size_t rows() const noexcept;
    std::size_t cols() const noexcept;
    //: 前导维（行主序步长，元素为单位）。元素 (i, j) = `data()[i*ld() + j]`。
    std::size_t ld() const noexcept;

    std::complex<double>* data() noexcept;
    const std::complex<double>* data() const noexcept;

    //: 非拥有 strided 视图（T007）：shape {rows, cols}、stride {ld, 1}。`ld > cols` 时视图
    //: 不是连续的，故 `view_size(view()) == rows*cols` 而行间有 padding 跳跃。
    BufferView<std::complex<double>> view() noexcept;
    BufferView<const std::complex<double>> view() const noexcept;

    //: BLACS 分布句柄（step4；本卡恒 `nullptr` = serial host）。
    const BlacsHandle* blacs() const noexcept;

    //: 挂/解分布句柄（资源记账，非领域算法）。本卡没有 ScaLAPACK 实现，故唯一的合法效果是
    //: 让 gemm 走「分布式 = 未实现」分支并**明确报错**（ADR-0027 禁则 5，不静默零桩）。
    //: 句柄本身不归 DenseMatrix 所有（由 T004 分布域/调用方持有）。
    void attach_blacs(const BlacsHandle* handle) noexcept;

private:
    bool holds_storage() const noexcept;
    //: 可达元素数（拥有模式 = 分配的容量；引用模式 = 外部 span 长度）。
    std::size_t capacity() const noexcept;

    Buffer<std::complex<double>> storage_;
    std::span<std::complex<double>> borrowed_;
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::size_t leading_dimension_ = 0;
    const BlacsHandle* blacs_ = nullptr;
};

// gemm 的转置约定，与 cblas 的 `CBLAS_TRANSPOSE` 一一对应（业内通用名，不自造语义）：
//   NONE                ⇒ op(X) = X      （cblas `CblasNoTrans`）
//   TRANSPOSE           ⇒ op(X) = Xᵀ     （cblas `CblasTrans`）
//   CONJUGATE_TRANSPOSE ⇒ op(X) = X†     （cblas `CblasConjTrans`；RR 的 hcc 收缩用它）
enum class Transpose {
    NONE = 0,
    TRANSPOSE = 1,
    CONJUGATE_TRANSPOSE = 2,
};

// gemm 的返回状态（ADR-0027 禁则 5：内核返回状态、不 abort，终止决策留最外层）。
// 出错时 `product` 的内容**未定义但不被改写**（守卫在计算前返回）。
enum class GemmStatus {
    OK = 0,
    //: 形状/布局守卫失败：`ld < cols`（非法前导维），或 op(A) 的列数与 op(B) 的行数不等，
    //: 或 `product` 的形状不是 op(A)·op(B) 的形状。属调用方的数据错误（不是程序 bug），
    //: 故报状态码而非断言。
    BAD_SHAPE = 1,
    //: 任一操作数带 BLACS 句柄 ⇒ 需要 ScaLAPACK `pzgemm`，那是 step4 的实现（ADR-0019）。
    //: 本卡明确返回「未实现」，**不写零桩假装成功**（"没算"与"算出零"必须可区分）。
    NOT_IMPLEMENTED = 2,
};

// `product ← alpha·op(left)·op(right) + beta·product`（复数、行主序，BLAS `gemm` 语义）。
//
// 形状与布局：op(left) 是 m×k、op(right) 是 k×n、product 是 m×n（三者 ld 各自独立，允许
// padding）。`trans` 只改**解释**，不改存储：不转置拷贝、不额外分配（ADR-0019）。
// 名字里的 left/right/product 即 BLAS 的 A/B/C：`gemm(NONE, NONE, 1, a, b, 0, c)` 就是
// `c = a·b`，调用方不必敲 pzgemm 的 m/n/k/ia/ja/desca… 19–30 参数（ADR-0029 裁决 2 的便利性）。
//
// 分派（ADR-0029 裁决 2）：查操作数的 `blacs()` —— **无（里程碑 1）→ serial host
// `cblas_zgemm`（`CblasRowMajor`，OpenBLAS 已链）**；**有 → ScaLAPACK 路径（step4），本卡返回
// `NOT_IMPLEMENTED`**。分派在 free function 里，不在 handle 上（ADR-0009）。
//
// 退化情形：`m == 0` 或 `n == 0` 是合法 no-op（不调 BLAS）；`k == 0` 时按定义
// `product = beta·product`（无内积项）。两者都在 BLAS 之外拦下——OpenBLAS 的行主序包装对
// 零维不给 quick-return（实测会报参数错误并留下未缩放的结果）。
//
// 热路径（ADR-0019）：serial 路径**零堆分配**、无工作区、无 static/thread_local 缓存。
GemmStatus gemm(Transpose trans_left, Transpose trans_right, std::complex<double> alpha,
                const DenseMatrix& left, const DenseMatrix& right, std::complex<double> beta,
                DenseMatrix& product);

} // namespace adm
