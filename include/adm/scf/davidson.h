#pragma once

#include <complex>
#include <cstddef>
#include <functional>
#include <span>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/dense_matrix.h"

// ADR-0013 分层的 scf 层：**block Davidson 迭代本征求解器**（矩阵自由，镜像 Python
// `adm.scf.davidson.davidson`，wave-4/03 已验收；ADR-0023 决策 1/4/6/7）。
//
// 只经调用方回调 `apply_h`（Hψ）推进子空间，每轮复用 3/13 `rayleigh_ritz` 做子空间对角化，
// **永不物化 ng×ng**（ADR-0023 决策 1）。变体按 ADR-0023 决策 4 钉死：新方向只做 **Euclidean
// 归一化、不做 S-正交**，保留 `scc`，每轮解广义本征 `hcc·c = ε·scc·c`（NCPP 下 scc ≈ I 仍走
// 广义路径，USPP 的 S ≠ I 不改架构）。
//
// 迭代 9 步（与 Python 参考逐句对应；数学钉死）：起始 Hψ → RR → 残差
// `r = hpsi_Ritz − ε·spsi_Ritz`（**由缓存的 Ritz 旋转结果得，绝不重调 apply_h**，决策 4）→
// 逐带**残差双门**收敛 `‖r‖ < residual_tolerance` 且 `|Δε| < energy_tolerance`（ADR-0083
// D1/D13：|Δε| 门自第二轮起；**首轮只接受残差 ~0** `‖r‖ < FIRST_ROUND_EXACT_NORM`＝精确本征基，
// 不是 `< residual_tolerance`；‖r‖ 全局范数走 allreduce）→ Teter 预条件
// `r ← r/P(x)` → Euclidean 归一（**全局 ‖r‖**：本地平方和 → allreduce → 全局范数，G 按 T003
// 分布在各 rank）→ 只对新方向调 apply_h → 子空间触顶则塌缩回 nband 行（缓存复用）→ 回到 RR。
// 扩增**按未收敛带数增量**（非固定加倍，决策 4）。达 max_iterations 仍有带未收敛 ⇒ 返回
// `NOT_CONVERGED` 并如实给出逐带收敛位与残差范数（ADR-0083 D3）。
//
// ── 接口先行裁决（ADR-0020 阶段 2，逐条给理由）──────────────────────────
//
// **(a) `apply_h`/`apply_s` 是 `std::function` 回调，写调用方给的输出句柄。**
// 形态 `void(const DenseMatrix& vectors, DenseMatrix& applied)`：调用方**循环外构造一次**
// （捕获 basis/potential、或测试里的稠密算符），每次调用只做算符作用、**不分配**（输出句柄是
// 预分配工作区的借用视图）。选 `std::function` 而非模板 callable：模板要把算法体搬进头文件，
// 而本仓库的 free function 在 `.cpp`（RR/diagonalize 同构）；`std::function` 的调用本身不分配，
// 捕获较小的闭包走 SBO，构造一次后热路径零开销。**回调没有错误通道**（输出形状由本层持有，
// 调用方无从写错形）；算符内部的数据错误归调用方契约，`apply_h` 的下游（如 hpsi 的 KB
// allreduce）在同一通讯域内自行处理。
//
// **(b) 工作区由调用方预分配，两块打包 scratch 交给调用方「按尺寸函数分配、不解释布局」。**
// `psi`/`hpsi`/`spsi`（nbase_x 行）与 `correction`/输出（nband 行）是具名矩阵；子空间尺度的
// RR 工作区（hcc/scc/subspace_product/evecs_all/vcc + LAPACK work）与「逐 rank 标量」工作区
// （Teter 因子、上一轮 ε、残差范数 send/recv、RR 的全谱 ε、LAPACK real work）**各打包成一块**
// scratch，尺寸由 `davidson_work_size` / `davidson_real_work_size` 给出——镜像 3/11
// `diagonalize_work_size` 的既有裁决（"内容/布局是实现细节，调用方只按尺寸分配"）。理由：
// Davidson 的工作区随 nstart（nband→nbase_x）变化，逐参数摊开会有 30 个形参；打包后 22 个。
//
// **(c) 变 nstart 的工作区管理 = 借用 DenseMatrix 视图（零分配）。**
// nstart 每轮变（nband→nbase_x），而 RR 要求所有矩阵参数**紧凑**（`ld == cols`，3/13 裁决 f）。
// 故每轮从预分配缓冲里借用视图：`(nstart, ng_local)` 的行块天然紧凑（父矩阵的末维就是
// ng_local）；`(nstart, nstart)` 的方块借用**缓冲前 nstart² 个元素、ld = nstart**（内容是
// scratch，布局无需跨轮次稳定）。**禁每轮 owning 构造**（那是热路径分配，ADR-0019）。
//
// **(d) 残差范数的 allreduce 落点 = 预条件之后、归一之前；一块 double scratch。**
// `‖r‖²` 是**全全局 ng** 的量（G 分布 T003）：本地平方和 → `allreduce(cd, double)` → 各 rank
// 用**全局**范数归一**本地行**。缺这条归约的指纹（3/10 KB becp / 3/13 hcc 同款）：P=2 错、
// P=1 对——每个 rank 只按自己的局部范数归一，各 rank 的子空间矢量当场分叉，RR 的 hcc/scc
// 组装随即自相矛盾。归约在预条件之后（预条件逐元、无通信），故只归约一次、一次 nband 个数。
//
// **(e) 状态码 = 本层自有枚举**（`DavidsonStatus`），RR 的错误**逐条映射、不折叠**（"没实现"
// 与"算错"必须可区分）；自有 `BAD_PARAM`（参数非法）、`RANK_DEFICIENT`（扩增方向范数
// < 1e-12，决策 6 护栏：不静默给错误物理）与 `NOT_CONVERGED`（达 max_iterations 仍有带未收敛，
// ADR-0083 D3：如实暴露、不是致命错误；输出仍是末轮最佳估计）。出错时输出内容未定义、但不写
// 零桩假装成功；`converged` **如实**反映末轮。
//
// **(f) 收敛判据 = 逐带残差双门**（ADR-0083 D1/D13，修订 ADR-0023 决策 4）：逐带收敛 iff
// `‖(H−εS)ψ_Ritz‖ < residual_tolerance` **且** `|Δε| < energy_tolerance`；**首轮只接受残差 ~0**
// （`‖r‖ < FIRST_ROUND_EXACT_NORM`，精确本征基猜测残差 ~0 ⇒ 首轮收敛；warm-start 猜残差 ~8e-6
// **不**首轮收敛，进迭代后精度由 |Δε| 门自第二轮驱动；`residual_tolerance` 是抓粗差假收敛的安全网
// 而非精度门），|Δε| 门自第二轮起（首轮无 prev 视为过）。真残差由缓存
// Ritz 旋转结果得（零额外 apply_h，决策 4），其**全局**范数每轮走一次 `allreduce`（≤ nband 个
// double，scratch 现成）；`evals` 由 RR 给出且已跨 rank 一致，故 Δε 各 rank 相同、无需通信。
//
// 单位（RULES §5 原子单位）：`kinetic` = |G+k|²/2 **Hartree**（Teter 用；**不是** Ry 的
// |G+k|²）；`evals` Hartree 升序；psi/hpsi 无量纲。
//
// 内存（ADR-0019/0023 决策 6）：复杂度 O(nbase_x·ng_local + nbase_x²)，**永不 ng×ng**；无
// static/thread_local（ADR-0027 禁则 3），迭代量全部是局部值或显式入参。

namespace adm {

//: 逐带能量变化阈值默认值（Hartree）：|Δε| < energy_tolerance（自第二轮起）。
inline constexpr double DEFAULT_ENERGY_TOLERANCE = 1e-10;
//: 逐带真残差范数阈值默认值（Hartree）：‖(H−εS)ψ_Ritz‖ < residual_tolerance（ADR-0083
//: D1/D10 = 可达档 1e-5：冻结非正交变体在近简并体系的残差停滞地板 ~2e-6，1e-6 低于地板；
//: 与 Python 参考 `adm.scf.davidson.DEFAULT_RESIDUAL_TOLERANCE` 逐字同值）。
inline constexpr double DEFAULT_RESIDUAL_TOLERANCE = 1e-5;
//: 迭代上限默认值（防不收敛时静默转圈）。
inline constexpr std::size_t DEFAULT_MAX_ITERATIONS = 100;
//: 子空间上限倍数默认值：nbase_x = expansion_factor·nband（ndim=2，ADR-0023 决策 4）。
inline constexpr std::size_t DEFAULT_EXPANSION_FACTOR = 2;
//: 扩增方向的 Euclidean 范数下限：低于它说明残差已线性相关于子空间（秩亏，决策 6 护栏）。
inline constexpr double RANK_DEFICIENT_NORM = 1e-12;
//: 首轮判收敛的残差档（Hartree，ADR-0083 D13）：首轮只接受**残差 ~0**（精确本征基猜测）判收敛，
//: 与 `RANK_DEFICIENT_NORM` 同档；**不是** `DEFAULT_RESIDUAL_TOLERANCE`（后者是抓粗差假收敛的
//: 安全网、非精度门，且 |Δε| 门自第二轮驱动精度）。
inline constexpr double FIRST_ROUND_EXACT_NORM = RANK_DEFICIENT_NORM;

// apply_h / apply_s 的调用形态（裁决 a）：`applied` 是调用方给的预分配输出句柄。
// 空 `std::function` 表示"没有这个算符"（`apply_s` 空 = S = I，Python 的 `apply_s=None`）。
using DavidsonApplier = std::function<void(const DenseMatrix& vectors, DenseMatrix& applied)>;

// 返回状态（ADR-0027 禁则 5：内核返回状态、不 abort，终止决策留最外层）。
enum class DavidsonStatus {
    OK = 0,
    //: 形状/布局守卫失败：`psi_init`/`kinetic`/工作区/输出的形状或前导维与契约不符
    //: （紧凑行主序 `ld == cols`）。属调用方的数据错误，故报状态码而非断言。
    BAD_SHAPE = 1,
    //: 参数非法：`nband < 1`、`expansion_factor < 2`（ndim=2）、`max_iterations < 1`、
    //: `energy_tolerance ≤ 0`（含 NaN）、或 `nbase_x ≥ max_subspace`（子空间超全 PW 空间）。
    BAD_PARAM = 2,
    //: 扩增方向 Euclidean 范数 < 1e-12：残差线性相关于子空间（决策 6 护栏）。**必须**报错而
    //: 不是静默继续——那会给出错误的物理。
    RANK_DEFICIENT = 3,
    //: 传播 3/13 的同名状态：某操作数带 BLACS 句柄 ⇒ 需要 ScaLAPACK（step4）。
    NOT_IMPLEMENTED = 4,
    //: 传播 3/13 的同名状态：`scc` 非正定（zhegv 内部 Cholesky 失败），如实报错。
    NOT_POSITIVE_DEFINITE = 5,
    //: 传播 3/13 的同名状态：LAPACK 迭代未收敛或报告非法参数（属内核 bug）。
    SOLVER_FAILED = 6,
    //: 达 max_iterations 仍有带未收敛（ADR-0083 D3）：如实暴露、不是致命错误；`evals`/
    //: `psi_rotated`/`hpsi_rotated` 是末轮最佳估计，`converged` 与 `residual_norms` 如实。
    NOT_CONVERGED = 7,
};

// 子空间尺度工作区所需长度（**复数元素个数**，`std::complex<double>`）：布局是实现细节，
// 调用方只需按本函数给的尺寸分配一块 scratch 并反复传入。需要它的原因见裁决 (b)。
std::size_t davidson_work_size(std::size_t nbase_x, std::size_t nband);

// 逐 rank 标量工作区所需长度（**double 元素个数**）：Teter 因子（ng_local）+ 上一轮 ε
// （nband）+ 残差范数 send/recv（各 nband）+ RR 全谱 ε（nbase_x）+ LAPACK real work。
std::size_t davidson_real_work_size(std::size_t ng_local, std::size_t nbase_x, std::size_t nband);

// 经典 Teter 对角预条件因子 `P(x) = 1 + x + sqrt(1 + (x−1)²)`，`x = kinetic` = |G+k|²/2
// **Hartree**（RULES §5；**不吸收** Ry 的 |G+k|²，两者在小 x 处差 ~2 倍）。逐元本地、无通信。
// 预条件只影响收敛**速率**（RR 变分最优，谱与预条件无关），公式本身由测试的解析钉把关。
// `kinetic` 与 `preconditioner` 长度不同 ⇒ BAD_SHAPE；两者皆空（该 rank 无球内 G）⇒ OK。
DavidsonStatus teter_preconditioner(std::span<const double> kinetic,
                                    std::span<double> preconditioner);

// 对 `apply_h` 给出的哈密顿量求最低 `nband` 个本征对（Hartree），矩阵自由、子空间迭代。
//
// 参数（全部行主序、紧凑；下标 `[i*ncols + j]`）：
//   cd               池内通讯域（T004）：残差范数的求和全归约走它；`size() == 1` 时退化。
//   apply_h          `(batch, ng_local) → 同形` 的算符作用（裁决 a）。**只对初始猜测与新方向
//                    调用**（残差/重启绝不重调，决策 4）。
//   apply_s          可选 `Sψ`；**空 `std::function` 即 NCPP 的 S = I**（此时 `spsi` 与
//                    `spsi_rotated` 必须是 0×0 空矩阵，不分配）。USPP 的 S ≠ I 算符实装不在
//                    本层范围（接口位）。
//   psi_init         (nband, ng_local) 起始猜测；**不要求**本征矢或正交。
//   nband            目标能带数，`≥ 1`。（全局 `ng < nband` 的护栏归调用方：分布下本层只见
//                    ng_local，判不出全局球大小；全局上限用 `max_subspace`。）
//   kinetic          (ng_local,) 本 rank 球内 |G+k|²/2（Hartree，Teter 用）。
//   energy_tolerance 逐带能量变化阈值（Hartree），`> 0`；|Δε| 门自第二轮起。
//   residual_tolerance 逐带真残差范数阈值（Hartree），`> 0`；残差门自第二轮起（首轮只接受残差 ~0，
//                     见 `FIRST_ROUND_EXACT_NORM`；ADR-0083 D1/D10/D13）。
//   max_iterations   迭代上限，`≥ 1`；达到即返回当前最佳估计（未全收敛 ⇒ NOT_CONVERGED）。
//   expansion_factor 子空间上限倍数（`nbase_x = expansion_factor·nband`），`≥ 2`（重启后仍
//                    要留出追加 nband 个新方向的空间）。
//   max_subspace     可选护栏 `nG_total`（全 PW 空间维）；`nbase_x ≥ max_subspace` 报
//                    BAD_PARAM。**传 0 表示调用方不检查**。
//
// 工作区（caller-prealloc，跨迭代复用，本函数零 new/malloc）：
//   psi              (nbase_x, ng_local) 子空间矢量（行数只增不减；重启原地覆盖前 nband 行）。
//   hpsi             (nbase_x, ng_local) 同一子空间的 Hψ。
//   spsi             (nbase_x, ng_local) 或 0×0（= S = I）Sψ。
//   correction       (nband, ng_local) 残差 → 预条件 → 归一后的新方向（逐轮复用）。
//   spsi_rotated     (nband, ng_local) 或 0×0：同一旋转下的 Sψ（S≠I 时残差要用它）。
//   subspace_work    `davidson_work_size(nbase_x, nband)` 个复数元素的 scratch。
//   real_work        `davidson_real_work_size(ng_local, nbase_x, nband)` 个 double 的 scratch。
//   尺寸不足是**调用方的程序错误**（同 3/11 的 work/real_work 契约），不进状态码。
//
// 输出（caller-prealloc，OK 时被整体覆盖）：
//   psi_rotated      (nband, ng_local) 末轮 RR 的 Ritz 矢量（RR 直接写它，零拷贝）。
//   hpsi_rotated     (nband, ng_local) 同一旋转下的 Hψ（缓存，下游残差/力直接用）。
//   evals            (nband,) 升序本征值（Hartree）。
//   converged        (nband,) 逐带双门收敛（末轮如实值；首轮只接受残差 ~0；ADR-0083 D1/D13）。
//   residual_norms   (nband,) 末轮逐带真残差范数（全局 ‖(H−εS)ψ_Ritz‖，诊断用；ADR-0083 D3/D5）。
//   niter            实际迭代轮数（`1 ≤ niter ≤ max_iterations`）。
//
// 返回状态：`OK` = 全部带收敛；`NOT_CONVERGED` = 达 max_iterations 仍有带未收敛（输出仍是末轮
// 最佳估计，`converged`/`residual_norms` 如实）；其余非 OK = 失败（输出内容未定义）。
//
// 集合语义（ADR-0027 禁则 6）：`cd` 域内所有 rank 必须一起调用；`nband`/`psi_init` 行数/
// 参数必须一致；`ng_local` 各 rank 可以不同（这正是分布的意义），甚至可以为 0（该 rank 无
// 球内 G，仍照常参与残差范数归约与 RR 的归约）。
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
                        std::span<double> real_work);

} // namespace adm
