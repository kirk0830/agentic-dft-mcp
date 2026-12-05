#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "abk/parallel/communication_domain.h"
#include "abk/scf/dense_matrix.h"

// ADR-0013 分层的 scf 层**子空间对角化原语**：一次 Rayleigh-Ritz
// （组装 hcc/scc → 广义本征 → 旋转）。镜像 Python 的
// `abk.scf.rayleigh_ritz.rayleigh_ritz`（wave-4/02 已验收；
// ADR-0017：先 Python 验证再下沉）。
//
// 输入是子空间矢量 `psi` (nstart, ng_local) 与**调用方算好的**
// `hpsi` = Hψ（同一形状）。本原语**不调 hpsi**（`abk/pw/hpsi.h`）：
// Rayleigh-Ritz 是纯子空间代数，Hψ 由 Davidson / SCF 驱动给。
//
// 三步（数学钉死，逐步对比 Python 的同名三步）：
//
//   ① 子空间投影（GEMM 的收缩维是 **ng_local**，结果只有 nstart×nstart）
//        hcc[i,j] = Σ_G conj(psi[i,G])·hpsi[j,G]   （`psi.conj() @ hpsi.T`）
//        scc[i,j] = Σ_G conj(psi[i,G])·spsi[j,G]   （`psi.conj() @ spsi.T`）
//      然后**厄米对称化** 0.5·(x + x†)。
//   ② 广义本征 hcc·c = ε·scc·c（复用 3/11 `diagonalize`，
//      **不重写本征算法**），取最低 nband。
//   ③ 旋转 psi_rotated = vccᵀ·psi、hpsi_rotated = vccᵀ·hpsi
//      （**transpose 非 conj**）。
//
// ── 接口先行裁决（ADR-0020 阶段 2，逐条给理由）──────────
//
// **(a) 矩阵参数用 `DenseMatrix` 引用，标量/向量工作区用 span。**
// RR 的每一步都要把矩阵喂给 `gemm`（3/12 取 `DenseMatrix`），若这里收
// span 就得在**热路径**里构造借用句柄，多一层适配，且把「形状 + 前导
// 维」这对不变量散成 4 个 size_t 参数（少填或填错一个就是静默错）。
// `DenseMatrix` 是 scf 层已裁决的稠密矩阵词汇（ADR-0029），借用模式零
// 拷贝（ADR-0014）。`evals`/`evals_all`/`work`/`real_work` 是向量，与
// 3/11 `diagonalize` 的 span 契约一致，不套矩阵壳。
//
// **(b) hcc/scc 的 gemm 表述 =**
// **`gemm(NONE, CONJUGATE_TRANSPOSE, 1, psi, applied, 0, product)`。**
// 收缩维 ng_local 必须是 gemm 的内维 k ⇒ 两个操作数都得按
// (nstart, ng_local) 进去，只有「右操作数共轭转置」满足：
// op(right) = applied† 是 (ng_local, nstart)，product = psi·applied† 是
// (nstart, nstart)。而 `hcc = conj(psi·hpsi†)`（逐元共轭，不转置），因为
// `conj(Σ_G psi[i,G]·conj(hpsi[j,G])) = Σ_G conj(psi[i,G])·hpsi[j,G]`，
// 正是要的物理量。**禁 `trans_left = CONJUGATE_TRANSPOSE`**：那给
// psi†·applied = (ng_local, ng_local) = ng×ng 物化（ADR-0023 决策 1 禁）。
//
// **(c) allreduce 落点 = gemm 之后、共轭/对称化之前。**
// G 按 T003 分布在各 rank（同一 k 球的 G 行切到各 rank，不是逐 rank
// 独立 k 球），故本地 gemm 只给**部分和**：
// `allreduce(cd, product(nstart²) → hcc(nstart²))`（`complex<double>`，
// count = nstart²），之后各 rank 拿到**全局** hcc/scc（replicated，
// diagonalize 因此无需通信）。归约放在共轭之前等价于之后（`conj` 是
// 逐元精确符号翻转，与求和可交换；先归约可少一遍对 send 缓冲的写），
// 且必须**先归约后对称化**：对称化是 0.5·(x + x†)，x 若只是本地部分
// 和，其厄米共轭项来自**别的 rank 的 G 行**，本地算不出来。
// **缺归约的指纹**（3/10 KB `becp` 同款）：P=2 错、P=1 对。
//
// **(d) vcc 从 evecs_all 取列。** `diagonalize` 的输出是行主序
// `evecs_all[i*nstart + j]`（列 j = 第 j 个本征矢，3/11 契约），故第 j
// 列的 nstart 个分量是**跨步**的；`vcc` 是紧凑 (nstart, nband)，提取是
// `vcc[i*nband + j] = evecs_all[i*nstart + j]`（j < nband）。取的是
// **最低 nband**（evals_all 已升序，Hartree），`nstart > nband` 即
// Davidson 的扩增子空间，`nstart == nband` 即重启/一次子空间对角化。
//
// **(e) 状态码 = 本层自有枚举**（不是传播
// `GemmStatus`/`DiagonalizeStatus`）。理由：调用方（Davidson/SCF 驱动）
// 要按**语义**分派（数据错误 vs scc 非正定 vs 求解器失败），而两个被
// 复用层的枚举各自只覆盖一半；把 `GemmStatus::BAD_SHAPE` 与
// `DiagonalizeStatus::NOT_POSITIVE_DEFINITE` 塞进同一个枚举前缀又会让
// 「谁的 BAD_SHAPE」变含糊。故 RR 有自己的枚举，与两个下游 1:1 映射
// （`NOT_IMPLEMENTED` 只在 step4 的 ScaLAPACK 路径才会出现，如实透传
// 不折叠成 BAD_SHAPE）。
//
// **(f) 紧凑行主序是所有矩阵参数的前置条件**（`ld == cols`）。
// hcc/scc/evecs_all 要被平铺成 `span(data(), n*n)` 喂给 `diagonalize`
// （它没有 stride 概念）；若允许 `ld > cols`，那条 span 会把 padding
// 当矩阵元。子空间尺度矩阵（nstart 数十）的 padding 也换不来性能，故
// 统一要求紧凑、违反即 `BAD_SHAPE`。
//
// 单位（RULES §5 原子单位）：psi/hpsi/spsi 无量纲；hcc/scc 的元素是
// Hartree / 无量纲；`evals` 是 **Hartree**（子空间本征值即轨道能 ε，
// 升序），且恰好是 Rayleigh 商 `diag(psi_rotated† hpsi_rotated)`。
//
// 并行（ADR-0027 禁则 6 / ADR-0030）：**唯一通信是 hcc/scc 的两次
// allreduce**（G 分布在各 rank）。diagonalize 与旋转都无通信：
// nstart×nstart 在 shell 尺度 replicated，旋转收缩维是 nstart（同样
// replicated），输出列**留在本地**（各 rank 只写自己的 ng_local 列）。
// 集合语义：`cd` 域内所有 rank 必须一起调用，`nstart`/`nband` 必须
// 一致；`ng_local` 各 rank 可以不同（这正是分布的意义），甚至可以
// 为 0（该 rank 无球内 G，仍然照常参与两次归约）。
//
// 内存生命周期（ADR-0019 第一原则 / ADR-0023 决策 1）：RR 在**每次
// Davidson 迭代**里被调用，属热路径，故全部工作区由调用方预分配、跨
// 迭代复用，**本函数零 new/malloc**（gemm 的 serial 路径与 diagonalize
// 的 caller-prealloc 工作区都是零分配，3/11/3/12 已验）。空间复杂度
// 只有 **O(nstart² + nband·ng_local)**：hcc/scc/product/evecs_all 各
// nstart²、evals_all nstart、vcc nstart·nband、两个旋转结果
// nband·ng_local。**永不物化 ng×ng**（ADR-0023 决策 1：PW 生产禁
// `nG×nG`），也不碰 FFT。
//
// 命中不了热路径的「整块缓存下来」写法（把 hcc/scc/evecs_all 做成函数
// 内 static/thread_local）被否：那会把状态藏进全局态（ADR-0027 禁则
// 3），且 nstart 一变就要重新分配。

namespace abk {

// 返回状态（ADR-0027 禁则 5：内核返回状态、不 abort，终止决策留最外
// 层）。出错时输出参数的内容**未定义但不被改写**，因为守卫在计算前就
// 返回了（不用写零桩假装成功）。
enum class RayleighRitzStatus {
    OK = 0,
    //: 形状守卫失败：`psi`/`hpsi`/`spsi`/输出/工作区的形状或前导维与
    //: 契约不符，或 `nband` 不在 `1..nstart`（非法请求在 gemm 之前就
    //: 返回，不烧一次收缩）。属调用方的数据错误（不是程序 bug），故
    //: 报状态码而非断言。
    BAD_SHAPE = 1,
    //: 某操作数带 BLACS 句柄 ⇒ 需要 ScaLAPACK `pzgemm`（step4，
    //: ADR-0019）。透传 gemm 的「未实现」，不折叠成 BAD_SHAPE（"没算"
    //: 与"算错"必须可区分）。
    NOT_IMPLEMENTED = 2,
    //: `scc` 非正定（LAPACK `zhegv` 内部 Cholesky 失败）。**必须**如实
    //: 报错而不是静默给另一组谱（Python 参考同一语义）。
    NOT_POSITIVE_DEFINITE = 3,
    //: LAPACK 迭代未收敛或报告了非法参数（属本内核的 bug，1:1 透传
    //: 3/11 `SOLVER_FAILED`）。
    SOLVER_FAILED = 4,
};

// 一次 Rayleigh-Ritz 子空间对角化（Hψ/Sψ 由调用方给，不调 hpsi）。
//
// 参数（行主序、紧凑；下标 `[i*ncols + j]`）：
//   cd                池内通讯域（T004）：hcc/scc 的求和全归约走它；
//                     `size() == 1` 时退化为平凡拷贝。
//   psi               (nstart, ng_local) 子空间矢量（行 = 矢量，末维 =
//                     **本 rank** 球内平面波 G）。
//   hpsi              (nstart, ng_local) = Hψ（**调用方**算好；不调 hpsi）。
//   spsi              (nstart, ng_local) = Sψ；**空矩阵（0×0）即 NCPP 的
//                     S = I**，此时按 `spsi ≡ psi` 处理（不复制、不分
//                     配，Python 的 `spsi=None` 同一语义）。USPP/NAO 的
//                     S ≠ I 走此参数（接口位已留，本层不实现算符）。
//   nband             目标能带数，`1 ≤ nband ≤ nstart`（`nband > nstart`
//                     是无解的扩增请求）。
//   evals             **输出** (nband,)：升序子空间本征值（Hartree）=
//                     Rayleigh 商对角。
//   psi_rotated       **输出** (nband, ng_local)：旋转后子空间（NCPP 下
//                     `psi_rotated† psi_rotated = I`）。
//   hpsi_rotated      **输出** (nband, ng_local)：同一旋转下的 Hψ
//                     （Davidson 残差缓存，免额外 hpsi）。
//   vcc               **输出** (nstart, nband)：子空间本征矢 / 旋转矩阵
//                     （`vcc† scc vcc = I`）。
//   hcc               **输出兼工作区** (nstart, nstart)：组装出的子空间
//                     哈密顿量 ψ†Hψ（返回 OK 后内容即本次结果，仅便于
//                     调试；不属输出契约——下次调用会覆盖它）。
//   scc               **输出兼工作区** (nstart, nstart)：子空间重叠
//                     ψ†Sψ（同上；NCPP 下 ≈ ψ†ψ）。
//   subspace_product  工作区 (nstart, nstart)：gemm 的本地部分和 +
//                     allreduce 的 send 缓冲，逐次复用（内容无意义）。
//   evals_all         工作区 (nstart,)：`diagonalize` 的全谱输出（丢掉
//                     的尾部即扩增子空间的余谱）。
//   evecs_all         工作区 (nstart, nstart)：`diagonalize` 的全谱本征
//                     矢（列矢），`vcc` 从它取列。
//   work              工作区 (≥ `diagonalize_work_size(nstart)`)：LAPACK
//                     复数 scratch，尺寸契约见 3/11（**不足是调用方的
//                     程序错误**，debug 断言）。
//   real_work         工作区 (≥ `diagonalize_real_work_size(nstart)`)：
//                     LAPACK 实值 scratch。
//
// 返回值：`OK` 时四个输出全部被整体覆盖（不是累加）。其余状态见
// `RayleighRitzStatus`。
RayleighRitzStatus rayleigh_ritz(const CommunicationDomain& cd, const DenseMatrix& psi,
                                 const DenseMatrix& hpsi, const DenseMatrix& spsi,
                                 std::size_t nband, std::span<double> evals,
                                 DenseMatrix& psi_rotated, DenseMatrix& hpsi_rotated,
                                 DenseMatrix& vcc, DenseMatrix& hcc, DenseMatrix& scc,
                                 DenseMatrix& subspace_product, std::span<double> evals_all,
                                 DenseMatrix& evecs_all, std::span<std::complex<double>> work,
                                 std::span<double> real_work);

} // namespace abk
