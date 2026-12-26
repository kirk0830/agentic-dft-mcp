#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "adm/math/cubic_spline.h"

// wave-21/W2（ADR-0060 D2/D3/D10/D11）：「均匀周期 3D 网格值 → 任意目标点」批量插值热点核。
//
// 数学契约（禁第二套样条——消费既有 CubicSpline3D 的 Hermite 8 表张量积，ADR-0060 D6 追认）：
//   - 网格约定：values 是 (nx, ny, nz) C-order 展平（z 最快），节点位于分数坐标
//     f_i = k/n_i（k = 0..n_i−1）；cell 是 3×3 行向量晶格矢（行 = a_i，Bohr，planewave.py:6
//     约定），分数坐标 frac = r·cell⁻¹（行向量），规约 frac − floor(frac) ∈ [0,1)。
//   - 周期边界（A1 报告 Q7 验证的等效机制）：每轴 pad+wrap —— 节点表追加端点 f = 1 并**复制**
//     f = 0 的节点值 ⇒ 跨缝**函数值严格周期**（缝两侧的值连续）。
//     CubicSpline3D 只有 NATURAL / NOT_A_KNOT 两种边界条件（无周期条件，区间外线性外推），
//     故本核固定用 NOT_A_KNOT：它等于 scipy `CubicSpline` 默认与 `RegularGridInterpolator(
//     method='cubic')` 的张量积口径，对光滑周期函数在端点区间也保持与内部同阶的精度
//     （tests/python/test_bindings_pw.py 与 scipy 逐点对照到 1e-10，实测 ≈ 3e-15）；NATURAL
//     会把缝两端的二阶导钉成 0，对周期函数在边界区间退化成 O(h²)（本核不提供该选项）。
//   - **缝处导数不连续**（本核已知性质，文档明示）：周期只作用在值上，两端的单侧一阶导各自
//     逼近、一般相差 O(h³)（n = 16 的 cos 型场实测跳变 ≈ 1.3e-1，见
//     tests/grid_interpolate_test.cpp）。值插值用途精度可忽略；**需要导数连续的调用方不得用
//     本核**（导数场请另走解析/谱路线）。
//   - 复数场（ADR-0060 D2 硬约束 6：ψ 插值用途必须可达）：values 为 complex128 时**实部与
//     虚部分别建一张 CubicSpline3D**（CubicSpline3D 是实标量样条，三次样条插值对场值线性
//     ⇒ 逐分量插值再合成与整场插值等价），求值期分别求值再合成 complex128。
//   - 非正交胞：分数坐标法（只依赖 cell⁻¹，不看胞形状）对三斜胞数学成立；奇异胞（det = 0）
//     与非有限 cell 分量显式拒绝。
//   - 归一化：本核不带 1/Ω 等因子（属算符层，W3/E4 接线时处理）。
//
// 环境自适应（单入口，ADR-0060 D2/D10；禁 omp/mpi 双函数、禁布尔旗标、禁 method='auto'）：
//   - **本核是本地核：无 MPI 通信**。输入契约就是「一份完整本地 3D 网格值 + 目标点集」，
//     没有 slab / 分布网格形参 ⇒ 分布网格（MPI slab）插值在类型层面不可表达（集成分片/
//     收集原语归 W3/E4，用既有布局原语处理），不存在静默走错的分支。MPI 构建下各 rank 独立
//     调用、无集合语义、不挂死。
//   - 主机线程：OpenMP 运行时读 OMP_NUM_THREADS（thread_policy.py / runner 的配额出口）。
//     核内不调用 omp_set_num_threads、**不接受线程数形参**（禁第二套线程机制，ADR-0056 §9）。
//   - 结果确定性：每点求值是独立纯函数（只读样条系数表、写 results[point] 自己的槽位），
//     故结果与线程数 / 调用次数无关（任意线程数逐位可复现）。
//   - 构建/求值分离：构造期一次建样条（O(N) setup），求值期由 free function 反复调用（A1
//     报告 Q9 口径；建表 vs 求值耗时在 tests/grid_interpolate_test.cpp 打印实测，比值随
//     OMP 线程数变，故不做计时门）。
//
// 数据面合同（ADR-0056 §9）：
//   - 目的分类：默认热点计算（ADR-0060 D2 落实 2：复杂可并行数学下沉 C++）。
//   - 数据与所有权：values / cell 在**构造期**一次性下推；句柄内部由 CubicSpline3D 的系数表
//     **拥有**（含复场的实/虚两份拷贝，构造期 O(N) 一次性搬运，不是每 act 往返）；目标点
//     points 由调用方借用（span，只读、不拷贝）；输出 results 由调用方分配（Python 绑定层
//     代分配新数组）。句柄只持自己的表与 cell⁻¹（无裸指针，RAII；D11）。
//   - 搬运合同：无 host↔device 搬运；无 MPI 通信；构造后每次求值只读本进程数组 + 写调用方
//     缓冲。调用方禁每 act 重建句柄（setup 期一次下推、反复求值）。
//   - 访问与寿命：span 只在本调用期间有效（核不缓存任何 span）；句柄拥有的表随句柄生命周期
//     存活，**不承诺跨 clean/重 setup 存活**；换网格 / 换 values 须重建句柄；构造后调用方
//     改动原 values 数组不影响句柄（已拥有表）。
//   - 复用与取代：消费 CubicSpline3D（唯一样条实现）、span_bridge/checked_array、
//     thread_policy（OMP env）——禁第二套样条 / 校验 / 线程机制。插值的旧 Python 实现
//     （隔离区 interpolation.py）已随 ADR-0060 D2 废弃；本核是其在 PW 热路径上的重写。
//
// ADR-0010 审问结论（新类型登记由编排者补登 type-register）：
//   `PeriodicGridInterpolator`
//   1. 对象还是描述：资源句柄（构建/求值分离——构造期建样条一次、free function 求值多次）。
//   2. 可数还是单例：可数（每份网格场一个；多份可并存）。
//   3. 静态/动态/生命周期：动态；构造即建表，句柄活多久表活多久；构造后不可变（const 求值
//      可并发调用）。
//   4. 携带数据否：携带**表**（CubicSpline3D 系数表，实场 1 张 / 复场 2 张）与网格元数据
//      （nx/ny/nz、cell⁻¹、分量数）；不携带目标点 / 输出 / 物理语义。
//   5. 管理内存否：是——拥有自己的系数表与元数据（D11：拥有用容器/值语义，无裸指针）。
//   6. 连续规整/GPU：系数表连续（CubicSpline3D 内部 std::vector；本核不导出表视图）；GPU 轨
//      后置另裁（不在本卡范围）。
//   7. 是否划分：否（本地整网格；分布网格插值集成归 W3/E4）。
//   8. 构成性：分量数（1 = 实场；2 = 复场 [实部, 虚部]）由 values 标量档在构造重载处导出
//      （D10：类型/数据存在性单维分派，无布尔旗标）；cell⁻¹ 与网格尺寸同一次构造绑定。
namespace adm {

// 周期均匀网格场的插值句柄（构建/求值分离；领域行为是 free function interpolate_points）。
//
// 构造期：把 (nx, ny, nz) 节点值 pad+wrap 成每轴 nx+1 个节点的表，各分量建一张
// CubicSpline3D（固定 NOT_A_KNOT），并求出 cell⁻¹。之后求值只读这些表。
// 构造期显式拒绝（std::invalid_argument）：每轴点数 < 3（pad 后 4 节点 = NOT_A_KNOT 的下限）/
// values 长 ≠ nx·ny·nz / 网格尺寸乘积溢出 / cell 非 9 分量 / cell 含非有限分量 /
// det cell = 0（奇异）。零拷贝与 dtype 校验属绑定层（span_bridge）。
class PeriodicGridInterpolator {
public:
    // 实场构造：values 为 (nx, ny, nz) C-order 展平（z 最快）；cell 为 9 个分量行主序
    // （行 = 晶格矢 a_1/a_2/a_3，Bohr）。建成 1 张样条（分量数 = 1）。
    PeriodicGridInterpolator(std::span<const double> values, std::size_t ngrid_x,
                             std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<const double> cell);
    // 复场构造：values 为 (nx, ny, nz) C-order 展平的 complex128（实部/虚部交错）；建成 2 张
    // 样条（[实部, 虚部]，分量数 = 2）。实/虚部分别插值（见文件头「复数场」）。
    PeriodicGridInterpolator(std::span<const std::complex<double>> values, std::size_t ngrid_x,
                             std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<const double> cell);

    std::size_t ngrid_x() const noexcept {
        return ngrid_x_;
    }
    std::size_t ngrid_y() const noexcept {
        return ngrid_y_;
    }
    std::size_t ngrid_z() const noexcept {
        return ngrid_z_;
    }
    //: 分量数：1 = 实场（仅实部表）；2 = 复场（[实部, 虚部]）。由 values 标量档导出。
    std::size_t component_count() const noexcept {
        return components_.size();
    }
    // 第 index 张分量样条（0 = 实部，1 = 虚部）；越界抛 std::out_of_range。返回的引用借用句柄
    // 内部表，随句柄生命周期有效。
    const CubicSpline3D& component(std::size_t index) const;

    //: cell⁻¹ 的 9 个分量（行主序）：frac_i = Σ_j r_j · cell_inverse()[j·3 + i]（Bohr）。
    std::span<const double> cell_inverse() const noexcept {
        return cell_inverse_;
    }

private:
    // 两构造共用的校验 + 建表（real_values 为 (nx,ny,nz) 展平的实部节点值；imaginary_values
    // 非空 = 复场虚部，空 = 实场 ⇒ 1 分量）。
    void build(std::span<const double> real_values, std::span<const double> imaginary_values,
               std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
               std::span<const double> cell);

    std::size_t ngrid_x_ = 0;
    std::size_t ngrid_y_ = 0;
    std::size_t ngrid_z_ = 0;
    //: cell⁻¹（行主序 3×3；见 cell_inverse()）。
    std::array<double, 9> cell_inverse_{};
    //: 分量样条（实场 1 张、复场 2 张 = [实部, 虚部]）：分量数 = 数据存在性（D10）。
    std::vector<CubicSpline3D> components_;
};

// 批量插值（free function）：results[point] = 该 target 点处的场值。
//   - points：目标点集，**(n, 3) C-order 平铺的笛卡尔坐标**（Bohr，3n 长，只读借用）；
//   - results：输出，长 n（调用方分配；实场走 Scalar = double、复场走 complex128）；
//   - 内部按分数坐标 frac = r·cell⁻¹ 规约 [0,1) 后查表（周期边界见文件头）。
//
// Scalar ∈ {double, complex128}（其余类型未实例化，链接期报错）；标量档与句柄分量数必须匹配
// （Scalar = double ⇔ component_count() == 1；complex128 ⇔ == 2），不匹配抛
// std::invalid_argument（D10 分支闭合，显式拒绝）。points 长 ≠ 3·results.size() 同样抛
// std::invalid_argument。n == 0 是合法空批（no-op）。
//
// 环境自适应（单入口）：主机线程按 OMP_NUM_THREADS（thread_policy 配额出口，无线程数形参）；
// 无 MPI 通信（本地核）；每点独立纯函数 ⇒ 结果与线程数逐位无关。坐标含 NaN/±∞ 时按浮点
// 语义传播出 NaN（不抛异常，不做未定义行为）。
template <typename Scalar>
void interpolate_points(const PeriodicGridInterpolator& interpolator,
                        std::span<const double> points, std::span<Scalar> results);

extern template void interpolate_points<double>(const PeriodicGridInterpolator&,
                                                std::span<const double>, std::span<double>);
extern template void interpolate_points<std::complex<double>>(const PeriodicGridInterpolator&,
                                                              std::span<const double>,
                                                              std::span<std::complex<double>>);

// ---- wave-22/B2a（ADR-0064 D6.5）：几何量插值 stencil（W2 Hermite 数学扩展，唯一实现）----
// 目标点集 → 每点 64 个 Hermite 权 + 64 个节点偏移（**几何量：与场值无关**，setup 期一次）。
// 与 W2 的 `PeriodicGridInterpolator` / `interpolate_points` 共享同一 Hermite 基
// （`CubicSpline3D::evaluate` 与 `calc_axis_hermite_basis` 单一实现）；同一随机场的
// 「stencil 稀疏乘」与「W2 evaluate」逐点逐位一致（见下「消费口径」）。W2 句柄与
// `interpolate_grid` tool 的原契约一字不动（本函数是独立 free function）。
//
// 参数约定（与 W2 同口径）：
//   - points：目标点集，(npoints, 3) 平铺笛卡尔坐标（Bohr，只读借用）；分数坐标
//     frac = r·cell⁻¹ 规约 [0,1)（行向量晶格矢约定，同 W2 文件头）；
//   - ngrid_x/y/z：全局网格每轴点数（每轴 ≥ 3；pad+wrap 后 4 节点 = NOT_A_KNOT 下限）；
//   - cell：9 分量 3×3 行主序（行 = 晶格矢，Bohr；奇异/非有限/非 9 分量显式拒绝）；
//   - weights：(npoints, 64) f64 调用方分配；offsets：(npoints, 64) int64 调用方分配。
//
// 列序（k = 0..63）：k = node_slot·8 + table_index，
//   node_slot = (slot_x·2 + slot_y)·2 + slot_z（slot ∈ {0,1} 为沿该轴的相邻节点），
//   table_index = deriv_x + 2·deriv_y + 4·deriv_z（与 `CubicSpline3D` 的 Hermite 表索引同口径；
//   每个 node_slot 内按 table_index = 0..7 升序铺 8 列 ⇒ table_index(k) = k % 8）；
//   weights[p·64 + k] = wx[slot_x][deriv_x]·wy[slot_y][deriv_y]·wz[slot_z][deriv_z]（乘序同
//   evaluate：(wx·wy)·wz）；offsets[p·64 + k] = 节点 (node_x, node_y, node_z) 在 **W2 pad+wrap 表**
//   （每轴 ngrid_axis+1 个节点；端点节点 k = ngrid_axis 是 k = 0 的 wrap 副本）上的 C-order 偏移
//   (node_x·(ngrid_y+1) + node_y)·(ngrid_z+1) + node_z。
//
// 节点复现（wave-22/B4）：Cartesian→分数坐标往返的末位舍入会让恰在节点上的目标点偏离节点
// ~1e-16（伪导数权破坏选择阵）；本函数对距节点 ≤ 16·eps·ngrid_axis（节点单位）的分数做确定性
// 吸附到该节点（节点 ngrid_axis 与 0 周期等价，规约回 [0,1)）。吸附只影响节点邻域 ~1e-16，
// 不改变一般目标点的 Hermite 插值数学（与 CubicSpline3D::evaluate 的差 ≤ 1e-15·O(1)）。
//
// 消费口径（setup 驻留后再 act 期反复稀疏乘）：
//   value[p] = Σ_{k=0}^{63} weights[p·64 + k] · table[k % 8][offsets[p·64 + k]]
//   其中 table[t] 是 `CubicSpline3D::hermite_table(t)`（同网格场的 Hermite 表；W2 句柄内部建的
//   就是这 8 张表；table_index = k % 8 即上面列序）。**k 升序累积** + `table[]·weight` 乘序与
//   `CubicSpline3D::evaluate` 一致（每项权重逐位相同，仅求和序按表索引升序重排 ⇒ 与 W2
//   evaluate 的差 ≤ 浮点重结合量；实测 ≤ 1e-15，硬门 ≤ 1e-12）。
//
// 为什么偏移是 pad+wrap 表偏移而非未 pad 全局网格偏移：W2 的缝两侧导数表不同（见头文件
// 「缝处导数不连续」），未 pad 偏移会把端点节点 ngrid_axis 并入节点 0 而取错导数表（实测
// 值误差可达 O(h)·跳变 ~1e-2）；故偏移指称 pad+wrap 表里的实际节点（wrap 端点 = 节点
// ngrid_axis 的副本，即周期 wrap 的落点）。
//
// 环境自适应（单入口）：本地核（无 MPI 通信）；主机线程按 OMP_NUM_THREADS（无线程数形参）；
// 每点独立纯函数 ⇒ 结果与线程数逐位无关；入参只读借用、输出由调用方分配（本函数零输出分配）。
// 显式拒绝（std::invalid_argument）：points 长 ≠ 3·npoints / weights|offsets 长 ≠ 64·npoints /
// 每轴点数 < 3 / 网格尺寸乘积溢出 / cell 非 9 分量或奇异或含非有限分量。
// 非有限目标坐标按 W2 语义传播 NaN（不抛异常、不做未定义行为）；npoints == 0 是合法空批。
void build_interpolation_stencil(std::span<const double> points, std::size_t npoints,
                                 std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                                 std::span<const double> cell, std::span<double> weights,
                                 std::span<std::int64_t> offsets);

// ---- wave-39/W3I（ADR-0085 增补 A2）：球格点紧支撑插值的**紧凑张量积驻留表**----
// 驻留表不展开 512 项：每点 24 个一维 Lagrange 权 `[Lx(0..7), Ly(0..7), Lz(0..7)]`
// （`weights[p·24 + ...]`）+ 3 个基格点整数下标 `[b0_x, b0_y, b0_z]`（`offsets[p·3 + ...]`，
// 已 mod ngrid_axis 折回 [0, ngrid_axis)）。内核按固定 a,b,c 升序（c 最快）、
// `(Lx[a]·Ly[b])·Lz[c]` 乘序现场展开 8×8×8 = 512 项，节点位移 `a/b/c − 3`，
// 邻点下标 `(b0 + j − 3 + ngrid_axis) % ngrid_axis`（规范未 padded 网格）。
// L_j(u) = Π_{m≠j} (u − (m−3)) / Π_{m≠j} (j−m)（分子乘积按 m 升序累乘后除以常量分母）。
// 基格点与局部参数（与旧 Hermite 链同一 `round_fraction_to_node` 吸附语义，一字不改复用）：
//   q_a = round_fraction_to_node(frac_a, ngrid_a)，scaled = q_a·ngrid_a；
//   若 |scaled − round(scaled)| ≤ 32·eps·ngrid_a ⇒ b0_a = round(scaled) mod ngrid_a、u_a = 0
//   （节点精确复现：恰在节点时该点权重退化为单 1.0）；否则 b0_a = min(floor(scaled), n−1)、
//   u_a = scaled − b0_a ∈ (0,1)。
// 消费口径（纯稀疏，W / Wᵀ 精确互伴，见 `adm/pw/box_spectral.h` 的 points_compact_gather /
//   points_compact_scatter）：内核现场展开与首版 flat-512 表逐位同一累加序。
// 网格轴点数下限 8（节点位移 −3..+4 共 8 个整数格点需模 ngrid_axis 互不相同），低于 8 抛
// std::invalid_argument。points 长 ≠ 3·npoints / weights 长 ≠ 24·npoints /
// offsets 长 ≠ 3·npoints / cell 非 9 分量或奇异或含非有限分量同样显式拒绝。
// npoints == 0 是合法空批（no-op）。每点独立纯函数 ⇒ 结果与线程数逐位无关。
// 非有限目标坐标按浮点语义传播 NaN（u 非有限 ⇒ 该轴权重 NaN；不抛异常、不越界转换）。
inline constexpr std::size_t SPHERICAL_NODES = 8U;
inline constexpr std::size_t SPHERICAL_WEIGHTS = 24U;
inline constexpr std::size_t SPHERICAL_BASES = 3U;

void build_spherical_lagrange_stencil(std::span<const double> points, std::size_t npoints,
                                      std::size_t ngrid_x, std::size_t ngrid_y,
                                      std::size_t ngrid_z, std::span<const double> cell,
                                      std::span<double> weights, std::span<std::int64_t> offsets);

} // namespace adm
