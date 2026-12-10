#pragma once

#include <complex>
#include <cstddef>
#include <span>

// ADR-0013 分层的 scf 层**薄线性代数原语**：广义厄米本征问题 `H c = ε S c`。
// 镜像 Python `adm.scf.linear_algebra.diagonalize`（ADR-0017：先 Python 验证再下沉）。
//
// 定位（ADR-0023 决策 1/7）：后端无关的**子空间尺度**原语——PW 的 Rayleigh-Ritz 每次 Davidson
// 迭代喂的是 nstart×nstart（nstart = 数十），未来 NAO 路线喂 nao×nao；**永不碰 ng×ng**（PW 生产
// 不物化稠密 H，禁 ng×ng），也不碰 FFT / G 维。名字只含内禀语义：subspace / Rayleigh-Ritz 是
// 调用者语境（归 davidson 层），不入名（ADR-0023 决策 7 / RULES §3 命名纪律）。
//
// 为什么走 LAPACK 而不自己写（ADR-0023 决策 1、ADR-0007 薄层）：本原语是全库**第一个** LAPACK
// 调用，只做「拷贝 + 调一个例程 + 拷回」，本征算法本身一行不重写。广义路径取 LAPACK `zhegv`
// （ITYPE=1，直接解 `H c = ε S c`，内部 Cholesky 化简），**不**镜像 Python 的显式 `S^{-1/2}` 两次
// `eigh` 路径：`S^{-1/2}` 把条件数平方后再乘回，病态 S 上精度更差，且需要 3 块 n² scratch 与
// 两次本征分解；`zhegv` 一次调用即得 S-正交归一的本征矢（LAPACK 契约 `Z† B Z = I`），并把
// 「S 是否正定」变成 Cholesky 的免费副产物（见下方状态码）。两条路径都对 Python 参考 ~1e-12
// （tools/gen_diagonalize_golden.py 的 golden 逐 ε 对照 + 相位无关判据）。
//
// 单位（RULES §5 原子单位）：h / s 为无量纲矩阵元（h 的元素是 Hartree），evals 为 **Hartree**
// （子空间本征值即轨道能 ε）。
//
// 布局（与 hpsi / rho 同一套行主序契约，ADR-0013）：
//   h       n·n 复数，`[i*n + j]` = 第 i 行第 j 列；厄米。
//   s       n·n 复数，厄米**正定**重叠矩阵；**空 span（`s.empty()`）= 正交基 S = I**。
//   evals   n 个 double，**升序**（LAPACK 的固有顺序，调用方直接当 ε_1 ≤ … ≤ ε_n 用）。
//   evecs   n·n 复数，行主序，**列 j = 第 j 个本征矢**：`evecs[i*n + j]` 是本征矢 c_j 的第 i 个
//           分量（镜像 Python `evecs[:, j]`）；满足 `evecs† S evecs = I`（S-正交归一，
//           **不是** `evecs† evecs = I`——只有 S = I 时两者才重合）。
//   n       由 `evals.size()` 给出（单一来源：多一个 n 参数就会自相矛盾，且没有任何调用方需要
//           一个与 evals 长度不同的 n）。
//
// S = I 的唯一写法是**空 s span**（ADR-0020 阶段 2 锁定）：不给「传单位阵」的第二种写法。
// 理由（ADR-0023 决策 4 的相位一致性告诫）：广义路径与标准路径的本征矢相位/舍入不同，内核
// 不该去嗅探「这个 S 看起来像 I 吗」——调用方最清楚自己有没有重叠算符，说清楚比让内核猜干净。
// 广义路径下 S 非正定**必须**报错而不是静默给出另一组谱（Python 参考 `ValueError` 同一语义）。
//
// 厄米性只读**上三角**（LAPACK `uplo='U'` 约定，与 numpy `eigh` 同一条约定）：严格下三角的
// 分量**不读**，对角元虚部按 LAPACK 约定视为 0。故调用方可以只填一半，也可以两半都填满
// （厄米输入两半一致，结果相同）；本内核不复用该约定做「对称化」——把上下三角平均成对称矩阵
// 会把真实的非厄米噪声变成输入，是物理错，不做。
//
// 并行（ADR-0027 禁则 6）：**无 MPI、无 comm 参数**——nstart×nstart 小矩阵在各 rank replicated、
// 名 rank 串行调用即得相同 evals/evecs；scf-algorithms.md free-function 表里 diagonalize 的
// comm 列「2D 块循环域」是 step4 的分布式本征钩子（ScaLAPACK/ELPA），不在本层（ADR-0019 戒过早
// HPC）。故编译期即保证无通信：MPI ON/OFF 两种构建的代码路径完全相同。
//
// 内存生命周期（ADR-0019 第一原则）：diagonalize 会被 Rayleigh-Ritz 在**每次 Davidson 迭代**里
// 调用，属热路径，故 LAPACK 的 work / real_work 与 h、s 的副本**全部由调用方预分配、跨调用
// 复用**：本函数不做任何堆分配（无每次调用的 `lwork=-1` query-then-malloc），也不留
// static / thread_local 工作区缓存（那会把状态藏在全局态里，ADR-0027 禁则 3）。

namespace adm {

// 返回状态（ADR-0027 禁则 5：内核返回状态、不 abort，终止决策留最外层）。
// 出错时 evals / evecs 的内容**未定义**——不用写零桩假装成功（"没算"与"算出零"必须可区分）。
enum class DiagonalizeStatus {
    OK = 0,
    //: 形状守卫失败：hamiltonian.size() != n·n，或 overlap 非空但长度 != n·n，或 evecs 长度 !=
    //: n·n。
    BAD_SHAPE = 1,
    //: overlap 非正定（zhegv 内部 Cholesky 在主元 i 处失败，LAPACK info = n+i）。
    NOT_POSITIVE_DEFINITE = 2,
    //: LAPACK 迭代未收敛，或其报告了非法参数（info != 0 的其余情形：属本内核的 bug）。
    SOLVER_FAILED = 3,
};

// 复数工作区所需长度（元素个数）：够 n 维广义厄米本征用。
// 内容 = [H 的副本 n·n][S 的副本 n·n][LAPACK WORK]，内部布局是内核的实现细节，
// 调用方只需按本函数给的尺寸分配一个 `std::vector<std::complex<double>>` 并反复传入。
std::size_t diagonalize_work_size(std::size_t dimension);

// 实数工作区所需长度（元素个数）：LAPACK 的实值 scratch（三对角化用）。
std::size_t diagonalize_real_work_size(std::size_t dimension);

// 解广义厄米本征问题 `H c = ε S c`（S 为空 span 时退化为标准问题 `H c = ε c`）。
//
// 参数：见文件头「布局」；`work` / `real_work` 的长度契约由上面两个尺寸函数给出
// （**不足是调用方的程序错误**，debug 断言；不是数据错误，故不进状态码）。
// `n == 0`（空问题）直接返回 OK，不调 LAPACK。
//
// 输出语义：evals / evecs **被整体覆盖**（不是累加），升序，Hartree，S-正交归一。
DiagonalizeStatus diagonalize(std::span<const std::complex<double>> hamiltonian,
                              std::span<const std::complex<double>> overlap,
                              std::span<double> evals, std::span<std::complex<double>> evecs,
                              std::span<std::complex<double>> work, std::span<double> real_work);

} // namespace adm
