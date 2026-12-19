#pragma once

#include <complex>
#include <cstddef>
#include <span>

// wave-21/W4（ADR-0063 D3、ADR-0060 D2/D10/D11）：「任意点集波函数取值」热点核。
//
// 数学契约：
//   ψ_b(r_p) = Σ_{g=0}^{ng−1} c_{b,g} · exp(+i G_g·r_p)
//   - coefficients (nbands, ng) complex128 C-order（G 行序 = 调用方给定，核不重排）；
//   - g_vectors (ng, 3) float64：**G+k 笛卡尔矢量（Bohr⁻¹）**——调用方从驻留 g_shifted(ik)
//     取视图；k 点信息已含在矢量里，核不感知 k、不做任何 G 重排；
//   - points (n, 3) float64（Bohr，笛卡尔坐标）；
//   - results (nbands, n) complex128，**调用方分配**；布局 result[b·n + p]。
//   - 相位约定：exp(+i G·r)，**无 1/√Ω**——与 planewave.fft_g_to_grid 的逆变换一致
//     （旧 Python 分块相位和同口径；归一化属算符层，本核不带）。
//   - 分支闭合/边界（D10）：nbands = 0 或 n = 0 ⇒ 合法空批（results 长 0，no-op）；
//     ng = 0（系数与 G 表皆空）⇒ **空和 = 0+0i，显式写满输出**（不留未初始化值）；
//     各 span 长与声明维度乘积不符 ⇒ 抛 std::invalid_argument（显式拒绝）；坐标 / G 矢量 /
//     系数含 NaN/±∞ 时按浮点语义传播（对应输出为 NaN，不抛异常、不做未定义行为）。
//
// 分块内存预算（禁无界临时大数组，ADR-0060 D2）：
//   - 相位矩阵按**点块**切分，块元素上限常量 SPECTRAL_SUM_CHUNK_ELEMENTS = 2e6 complex128
//     （≈ 32 MB），沿旧 Python 分块相位和的口径；块划分只依赖 (ng, npoints)，与线程数无关；
//     相位块在核内**即时分配即释**（不跨调用缓存）。
//   - 并行时每线程各自持有自己的相位块 ⇒ 峰值临时内存 = 活跃线程数 × 单块（单块 ≤ 32 MB；
//     活跃线程数由 OMP env 配额决定）；若 ng 本身超过该上限，块退化为 1 点（相位行 = ng 元素，
//     是单点求和的最小需要）。
//
// 环境自适应（单入口，ADR-0060 D2/D10；禁 omp/mpi 双函数、禁线程数形参、禁布尔旗标）：
//   - **本核是本地核：无 MPI 通信**。输入契约就是「一份完整本地 coefficients + G 表 + 点集」，
//     没有分布系数 / 分布 G 行形参 ⇒ 分布 G 行（MPI 轨）在类型层面不可表达（server 侧集成
//     归后续 W5，用既有布局原语取回 ψ_G 行属合法小结果搬运），不存在静默走错的分支；
//     MPI 构建下各 rank 独立调用、无集合语义、不挂死。
//   - 主机线程：OpenMP 运行时读 OMP_NUM_THREADS（thread_policy.py / runner 的配额出口）。
//     核内不调用 omp_set_num_threads、**不接受线程数形参**（禁第二套线程机制，ADR-0056 §9）。
//   - 结果确定性：并行维 = 点块（OMP）；**每个输出元素由一个线程按固定 G 升序顺序归约**
//     （逐 G 求相位 + 顺序累加）⇒ 结果与线程数逐位无关（任意线程数逐位可复现）。
//
// 数据面合同（ADR-0056 §9）：
//   - 目的分类：默认热点计算（ADR-0063 D3 用户裁决「需要下沉」：复杂可并行数学下沉 C++）。
//   - 数据与所有权：coefficients / g_vectors / points 由调用方**借用**（span 只读、零拷贝，
//     核不拷贝不重排）；results 由调用方分配（Python 绑定层代分配新数组）；相位块临时数组
//     核内分配即释。**无句柄、无 setup 下推、不缓存任何输入**（纯求值原语，相位表不驻留）。
//   - 搬运合同：无 host↔device 搬运；无 MPI 通信；每次调用只读借用 + 写调用方缓冲。
//     调用方禁每 act 重建大数组（g_vectors 取驻留 g_shifted(ik) 的视图）。
//   - 访问与寿命：span 仅本调用期间有效；核不保留任何输入引用。
//   - 复用与取代：消费 span_bridge（绑定零拷贝入参）+ thread_policy（OMP env 唯一线程出口）
//     + zeroed_matrix（绑定出参）；**取代**旧 Python 分块相位和（hamiltonian.py，机制 G 三件套：
//     旧实现已删、hpsi_kb_spherical 改接本核）；禁第二套校验/线程/相位逻辑。
//
// ADR-0010 审问结论（本核不创建任何新类型；free function + 核内临时 vector 缓冲）：
//   1. 对象还是描述：都不是——free function 纯求值；临时相位块是核内 std::vector 局部量，
//      随块作用域释放，不构成跨调用对象。
//   2. 可数还是单例：不适用（无实例）。
//   3. 静态还是动态：无状态（只读输入、写调用方输出），可并发调用。
//   4. 携带数据否：不携带（无成员、无缓存）。
//   5. 管理内存否：仅一块作用域内临时缓冲（RAII vector，无裸指针，D11）。
//   6. 连续规整/GPU：输入输出皆 C 连续（调用方契约）；GPU 轨后置另裁（不在本卡范围）。
//   7. 是否划分：否（本地整场；分布系数行积分归 W5）。
//   8. 构成性：维度由显式 (nbands, ng, npoints) 声明（D10：不用布尔旗标选分支）。
namespace adm {

//: 相位矩阵**单块**元素上限（complex128 计数；2e6 ≈ 32 MB）；峰值临时内存 = 活跃线程数 × 单块
//: （每线程各持自己的相位块，见文件头「分块内存预算」；活跃线程数由 OMP env 配额决定）。
//: 〔wave-21/W5 勘误：原注释「并行时按线程数分摊，峰值 ≤ 此值」与文件头峰值公式矛盾，已改
//: 为与文件头一致（只改注释，核行为不变）。〕
inline constexpr std::size_t SPECTRAL_SUM_CHUNK_ELEMENTS = 2'000'000;

// 任意点集波函数取值（free function）：见文件头「数学契约」。
// 维度必须显式声明（空批语义依赖它）：
//   coefficients.size() == nbands·ng；g_vectors.size() == 3·ng；
//   points.size() == 3·npoints；results.size() == nbands·npoints。
// 任一不符抛 std::invalid_argument（绑定层另做形状/dtype/连续性校验）。
// 空批：nbands == 0 或 npoints == 0 ⇒ no-op（results 必为空）；ng == 0 ⇒ results 全写 0+0i。
// 环境自适应：主机线程按 OMP_NUM_THREADS（无线程数形参）；无 MPI 通信；逐位与线程数无关。
void spectral_sum(std::span<const std::complex<double>> coefficients, std::size_t nbands,
                  std::size_t ng, std::span<const double> g_vectors, std::span<const double> points,
                  std::size_t npoints, std::span<std::complex<double>> results);

} // namespace adm
