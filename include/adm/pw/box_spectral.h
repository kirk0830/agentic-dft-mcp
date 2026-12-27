#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_fft.h"

// wave-22/B3（ADR-0064 D6.3/D6.5，设计问 2.2 U5 / 问 2.3）：盒自有格点谱变换核
// （可分离 Kaiser–Bessel 窗 NUFFT，本地核，无 MPI 通信）。
//
// **数学契约**：
//   - 目标：盒自有格点值 `ψ_b(r_p) = Σ_{g=0}^{ng−1} c_{b,g}·exp(+i G_g·r_p)`
//     （`r_p = origin_b + (i·hx, j·hy, k·hz)`，盒内 C-order z 最快；相位约定与 W4
//     `adm/pw/spectral_sum.h` 逐字一致，无 1/√Ω）。
//   - `spread_g_to_boxes`（type-2）：全局 G 系数 (nband, ng) → 盒自有格点值 (nband, Σnb)。
//     算法 = G 空间可分离 KB 窗 spreading（每 G 展开到 padded 频率网格）→ 盒 IFFT
//     （复用 `adm/pw/box_fft.h` 的 batch/single 盒 FFT，**无第二套 FFT**）→ 实空间去卷积。
//   - `gather_boxes_to_g`（type-1 伴随）：盒值 → G 系数，是 `spread_g_to_boxes` 的**离散伴随**
//     （标准复内积 ⟨u,v⟩ = Σ conj(u)·v 下的精确转置：去卷积 → 工作前向盒 FFT → 窗收集 +
//     共轭相位），故 |⟨spread(c), v⟩ − ⟨c, gather(v)⟩| 达机器精度（验收实测钉死）。
//   - 公度/非公度格点均支持（G 矢量任意：核数学不假设公度；**非公度声明接口属后续卡**，
//     本卡只建核能力）。`g_vectors` 是 (ng,3) 驻留 `g_shifted(ik)` 借用视图。
//
// **KB 窗 / padding 契约（实测精度表，禁 over-claim）**：
//   - `kernel_width` w 声明给定（整数，≥1）；KB 窗支撑半宽 `K = w/2 + 3/2`（即支撑宽
//     w+3 网格单位；I₀ 阶 0），参数 `β = π·K·(2 − 1/σ)`，过采样 `σ = 2`：
//     per-axis padded 形状 `M_a = max(2·n_a, 2·w)`（**每轴 padded ≥ 2w** 硬保证）。
//   - 窗值表（`BOX_SPECTRAL_WINDOW_POINTS = 16384` 点，setup 一次）与每盒每轴去卷积
//     表（解析 `Φ(ω) = ∫_{-K}^{K} I₀(β√(1−(v/K)²)) e^{2πivω} dv`）由句柄拥有（setup 一次，
//     禁每 act 重建）；`window_build_count` 单调计量。
//   - 精度表（**W4 spectral_sum oracle / C++ gtest 实测，本机 2026-12-19**；相对误差口径
//     `max|f_approx−f_ref| / max(1, max|f_ref|)`，随机系数 ng=40–80、G 达 0.9–0.95 Nyquist；
//     公度 + 非公度两组）：
//       w=4  ≈ 1.2e-5（最坏；约 ~1e-5 量级）; w=6 ≈ 1.8e-7 ;
//       w=8  ≈ ≤2.0e-9（验收硬门 ≤1e-8）; w=12 ≈ ≤2.1e-14（验收硬门 ≤1e-12）
//     标准 KB NUFFT 理论表（w=4→~1e-3、6→~1e-6、8→~1e-8、12→~1e-12）为量级参考；本卡实测
//     值不高于该表（禁 over-claim；实测数字可复现于任务卡与测试输出）。
//
// **环境自适应（单入口）**：OMP 并行维 = 盒 × 带（`OMP_NUM_THREADS` / thread_policy 出口；
// 核内不调用 `omp_set_num_threads`、不接受线程数形参）；每 (盒,带) 独立计算、每系数固定 k
// 求和序 ⇒ **逐位与线程数 / rank 数无关**。
//   - 空批（nbands==0 或 nbox==0）no-op；ng==0：spread 输出显式写 0+0i（空和 = 0）。
//   - 尺寸/几何不符：`std::invalid_argument`；非有限 G 矢量：spread 该带输出 NaN、gather 该
//     系数 NaN（按浮点语义传播，不抛异常、不做越界下标转换）。
//
// **数据面合同（ADR-0056 §9）**：
//   - 目的分类：默认热点计算；窗/去卷积表与 plan 构建 = setup 一次性既定例外。
//   - 数据与所有权：coefficients / g_vectors 借用（span 只读）；values/coefficients 输出由
//     调用方分配（核不分配大数组）；窗值表/去卷积表/padded FFT plan 唯一 owner = 句柄
//     （`Buffer<complex>`/`std::vector`，无裸指针，D11）；**句柄为不透明 C++ 对象，不进 Field
//     数据面**，Python 描述符只留标量元数据（nbox / kernel_width / padded shapes / bytes）。
//   - 搬运合同：setup 一次下推；act 期零几何 fetch、零窗表/plan 重建；无 host↔device 搬运、
//     无 MPI 通信（MPI 构建下内部 padded `BoxFft` 构造期取本 rank 单例域；盒划分 MPI 并行 =
//     server 编排层 B6 接线）。
//   - 访问与寿命：span 仅本调用期间有效；几何/w 变更须显式 `prepare`（act 时与已 prepare
//     不符 ⇒ `std::invalid_argument`，禁静默重建）；setup/clean 作废由宿主 context 就绪位承担。
//   - 复用与取代：消费 `adm/pw/box_fft.h`（唯一 FFT + plan 缓存，padded 网格同式）、
//     `CommunicationDomain`、B1 四表；**无第二套 FFT / 窗函数 / plan 缓存**。
//
// **ADR-0010 审问摘要**（完整记录见任务卡）：
//   - `BoxSpectral`：RAII 资源句柄（Integrator 式例外，D11）；每 context 一个；setup prepare
//     一次、几何/w 失效随槽作废；不持物理场；仅拥有窗表/去卷积表 + padded FFT plan 缓存；
//     不透明对象不进数据面。
namespace adm {

//: kernel_width 声明的防御上界（padded 网格 ≥ 2w；防病态请求触发巨量驻留分配）。
inline constexpr std::size_t BOX_SPECTRAL_WIDTH_LIMIT = 64;
//: 盒格点总数上界（与 BoxFft 同口径）。
inline constexpr std::size_t BOX_SPECTRAL_POINT_LIMIT = BOX_FFT_POINT_LIMIT;
//: KB 窗值表点数（1D，覆盖 [-K,K]；cubic Lagrange 查表误差 ≤ ~1e-14 相对峰值）。
inline constexpr std::size_t BOX_SPECTRAL_WINDOW_POINTS = 16384;

//: RAII 句柄：持通讯域引用 + padded 盒 FFT plan 缓存 + KB 窗/去卷积表（setup 一次；
//: 几何/w 指纹失效随槽作废；不持物理场、无领域方法）。
class BoxSpectral {
public:
    //: MPI 构建且 cd.size()>1 时，prepare 期内部 padded BoxFft 构造经 split_comm 取本 rank
    //: 单例域（集合操作：各 rank 须按同序 prepare）。
    explicit BoxSpectral(const CommunicationDomain& cd) noexcept;
    ~BoxSpectral();
    BoxSpectral(const BoxSpectral&) = delete;
    BoxSpectral& operator=(const BoxSpectral&) = delete;
    BoxSpectral(BoxSpectral&&) noexcept;
    BoxSpectral& operator=(BoxSpectral&&) noexcept;

    //: setup 一次：按 grids × kernel_width 建 KB 窗值表、每盒去卷积/索引表与 padded 盒 FFT
    //: plan 缓存。同值重 prepare 不重建（window_build_count 不变）；几何/w 变更重建（计数 +1）。
    //: 非法输入抛 `std::invalid_argument`（失败路径保留旧缓存，禁静默重建）。
    void prepare(const BoxGridSpec& grids, std::size_t kernel_width);

    const CommunicationDomain& domain() const noexcept;
    std::size_t kernel_width() const noexcept;
    std::size_t worker_count() const noexcept;
    std::uint64_t window_build_count() const noexcept;
    //: 窗值表 + 去卷积/索引表 + per-worker spread/gather 暂存字节数（不含 padded plan 缓存）。
    std::uint64_t window_bytes() const noexcept;
    //: padded 盒 FFT plan 缓存字节数（委托内部 BoxFft）。
    std::uint64_t plan_bytes() const noexcept;
    //: 每盒 padded 形状 (nbox*3,) 展平视图（每轴 ≥ 2w；setup 声明产物，描述符用）。
    std::span<const std::size_t> padded_shapes() const noexcept;
    std::size_t box_count() const noexcept;

    struct Detail;

private:
    std::unique_ptr<Detail> detail_;
    std::reference_wrapper<const CommunicationDomain> cd_;

    Detail& require_detail() const;

    friend void spread_g_to_boxes(const BoxSpectral&, const BoxGridSpec&,
                                  std::span<const std::complex<double>>, std::size_t, std::size_t,
                                  std::span<const double>, std::span<std::complex<double>>);
    friend void gather_boxes_to_g(const BoxSpectral&, const BoxGridSpec&,
                                  std::span<const std::complex<double>>, std::size_t, std::size_t,
                                  std::span<const double>, std::span<std::complex<double>>);
    friend void gather_boxes_moments(const BoxSpectral&, const BoxGridSpec&,
                                         std::span<const std::complex<double>>, std::size_t,
                                         std::size_t, std::span<const double>,
                                         std::span<std::complex<double>>,
                                         std::span<std::complex<double>>);
};

//: type-2 NUFFT：全局 G 系数 (nbands, ng) → 盒自有格点值 (nbands, Σnb)。
//: coefficients 形状 (nbands, ng) complex128；g_vectors (ng,3) float64（G+k，Bohr⁻¹，借用）；
//: values (nbands, Σnb) complex128 调用方分配（盒内 C-order z 最快，盒升序串联）。
void spread_g_to_boxes(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const std::complex<double>> coefficients, std::size_t nbands,
                       std::size_t ng, std::span<const double> g_vectors,
                       std::span<std::complex<double>> values);

//: type-1 NUFFT（spread 的离散伴随）：盒值 (nbands, Σnb) → G 系数 (nbands, ng)。
//: **C2 备选**（低占有率/非公度返回耦合）：每带盒 FFT + KB 窗收集，成本 κ ≈ 1.55·n_box ×
//: 全局 FFT 量级（w=8；静态推导，未实测；设计问 4.2）——**不是必胜路线**，禁在验收/文档宣称
//: 「盒 FFT 必胜」；生产缺省返回耦合是 C3（accumulate_boxes_to_grid + 一次全局 FFT）。
void gather_boxes_to_g(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const std::complex<double>> values, std::size_t nbands,
                       std::size_t ng, std::span<const double> g_vectors,
                       std::span<std::complex<double>> coefficients);

//: type-1 NUFFT 的 G 加权逐盒矩变体（ADR-0077 D3-a）。
//: **无默认生产消费者**：力/应力加速路线均 part1-only（只喂既有代数的场，不消费矩）；
//: 保留为 agent 显式方法开发/未来 box 离散变分原语（用户 2026-12-22 裁决，ADR-0077 D3(a)，
//: ADR-0056 双层契约：默认零搬运 + 显式数据访问/方法开发能力保留）。
//: **与 gather_boxes_to_g 共享同一内部实现**（参数化变体，ADR-0027:55 DRY；空 box_moments
//: = 无矩，单维数据存在性分派，无布尔旗标 RULES:99-102）⇒ coefficients 与 gather 逐位相同。
//: box_moments 形状 **(nbox, nbands, ng, 3)** complex128（C-order，调用方分配/持有）：
//:   M[b,k,g,d] = i·g_d·contrib_b，contrib_b = (sum·normalizer)·conj_phase
//:   （conj_phase = e^{−iG·origin_b}，cpp:671 / :641 口径）。
//: **必须逐盒分辨**（R_a 只移动盒 a；跨盒累加后乘 iG 是平凡量，不可用）。
//: 矩 gather 属 NUFFT 侧，与 stencil 加密 s 无关；采样点移动导数不得走 s=1 选择阵快路径
//: （须表 1–7 的 WᵀDᵀ 非表 0 支）。iG 权放大高 G 误差 |G|max 倍（KB w 档精度表见 h:41-42；
//: 实测记录，禁 over-claim）。空批 no-op；尺寸/几何不符 `std::invalid_argument`。
void gather_boxes_moments(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                              std::span<const std::complex<double>> values, std::size_t nbands,
                              std::size_t ng, std::span<const double> g_vectors,
                              std::span<std::complex<double>> coefficients,
                              std::span<std::complex<double>> box_moments);

// ---- wave-22/B4（ADR-0064 D6.2/D6.5）：耦合原语（上盒 W + 其真离散伴随 Wᵀ）------------
// 上盒算子链 W = E ∘ D ∘ P：
//   P 全局 (nx,ny,nz) → W2 pad+wrap 表 (nx+1,ny+1,nz+1)（端点复制）；
//   D 8 张 Hermite 表（value 表 + 7 张偏导表；CubicSpline3D NOT_A_KNOT 唯一实现）；
//   E stencil 稀疏求值（每盒点 64 项：weights[p·64+k]·table[k%8][offsets[p·64+k]]，k 升序）。
// `grid_shape` = stencil 建在其上的网格形状（每轴 ≥ 3）：s=1 公度 = 全局网格；s≥2 公度 =
// s 倍过采样网格 (s·nx, s·ny, s·nz)（B1/B2a 声明口径）。offsets = W2 pad+wrap 表 C-order 偏移
// （B2a 验收裁决 1），长度 64·Σnb；weights 同形，盒升序 / 点序同 `box_grid_*`。
//
// 上盒稀疏乘（U3 核：网格场 → 盒自有格点值）：对每带网格场建 Hermite 表（复用 CubicSpline3D，
// 唯一 Hermite 表构建），再做 64 项稀疏乘；消费 B2a 驻留 stencil（setup 一次，禁 act 期重建）。
// grid_values (nbands, prod(grid_shape)) complex128 只读借用；box_values (nbands, Σnb)
// complex128 调用方分配。s=1 公度（B1 origin snap ⇒ 盒点在全局网格节点上，stencil 为节点选择）
// = 逐位节点取值；s≥2 公度 = 过采样网格上的节点取值；一般（非节点）目标点 = 三次样条插值
// （误差 O(h⁴)，~2.2e-7 级随机场地板，设计问 2.2）。空批（nbands=0 或 nbox=0）no-op；长度/
// 几何/offsets 越界 `std::invalid_argument`（本地核，无 MPI 通信）。
// stencil 网格（grid_shape 三轴点数）上 CubicSpline3D NOT_A_KNOT 的 ψ 无关样条因子：三轴均匀
// 节点 k/n（k = 0..n）与每轴三对角分解（SplineGridFactor）。setup 一次构造，传入下列重载
// 复用（与无因子重载同一节点表/同一分解，禁第二套节点/因子构造）；网格形状或几何变更由调用
// 方既有失效链重建。grid_shape 长度须为 3，否则 std::invalid_argument。
SplineGridFactor build_stencil_spline_factor(std::span<const std::size_t> grid_shape);

void upload_boxes_from_grid(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                            std::span<const double> stencil_weights,
                            std::span<const std::int64_t> stencil_offsets,
                            std::span<const std::complex<double>> grid_values, std::size_t nbands,
                            std::span<std::complex<double>> box_values);
// 带 ψ 无关样条因子重载：消去每带每分量 CubicSpline3D 构造里的节点表重算与三对角重分解；
// spline_factor 网格形状/边界须与 layout（= grid_shape）一致，否则 std::invalid_argument。
void upload_boxes_from_grid(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                            std::span<const double> stencil_weights,
                            std::span<const std::int64_t> stencil_offsets,
                            const SplineGridFactor& spline_factor,
                            std::span<const std::complex<double>> grid_values, std::size_t nbands,
                            std::span<std::complex<double>> box_values);

// 通用 U3 上盒稀疏乘（显式目标点数 `point_count`）：网格场 (nbands, prod(grid_shape))
// complex128 → 目标点值 (nbands, point_count) complex128。**与 `upload_boxes_from_grid` 同一核**
// （单一实现；消费口径完全相同：weights[p·64+k]·table[k%8][offsets[p·64+k]]，k 升序；Hermite
// 表 = CubicSpline3D NOT_A_KNOT，每带每分量一张）——差别只在目标点数由调用方显式给出，不由
// `BoxGridSpec` 导出。用途：目标点集不是盒自有格点（wave-22/B5a-sph 球格点 stencil 表：点数 =
// Σ_b npoint_sph_{κ(b)}，与 Σnb 不同）。stencil 网格形状仍是 s 倍过采样网格（
// build_interpolation_stencil 口径；B5a-sph = refine·全局网格）。权重/偏移/输出由调用方持有
// （借用 span）；偏移须落在 pad+wrap 表内。空批（nbands==0 或 point_count==0）no-op；
// 长度/形状/偏移越界 `std::invalid_argument`（本地核，无 MPI 通信）。
void upload_points_from_grid(std::span<const std::size_t> grid_shape, std::size_t point_count,
                             std::span<const double> stencil_weights,
                             std::span<const std::int64_t> stencil_offsets,
                             std::span<const std::complex<double>> grid_values, std::size_t nbands,
                             std::span<std::complex<double>> point_values);
// 带 ψ 无关样条因子重载（同 `upload_boxes_from_grid` 因子重载；与无因子重载同一核）。
void upload_points_from_grid(std::span<const std::size_t> grid_shape, std::size_t point_count,
                             std::span<const double> stencil_weights,
                             std::span<const std::int64_t> stencil_offsets,
                             const SplineGridFactor& spline_factor,
                             std::span<const std::complex<double>> grid_values, std::size_t nbands,
                             std::span<std::complex<double>> point_values);

// 节点选择阵判定（wave-22/B4-opt；wave-23/H47（H7）起**公开单一实现**，由调用方在其真实
// 周期（stencil 表代际 = 既有 box_key）一次调用、把判定表显式传入 `accumulate_boxes_to_grid`）：
// 从 stencil 布局表读出 setup 派生的数据事实（每点恰一个权重 == 1.0 且落在 table_index 0 值表
// （`entry % 8 == 0`），其余 63 项全零；单维分派、无布尔旗标形参）。命中返回每点选中项下标
// (0..63)；非选择阵返回空。结果与同一 `stencil_weights` 绑定（调用方保证传入核的判定表与权重
// 同表；核不重扫）。
std::vector<std::uint8_t> detect_selection_entries(std::size_t total_points,
                                                   std::span<const double> stencil_weights);

// 返回耦合（C3，ADR-0064 D6.2 用户选定）：上盒算子链的**真离散伴随** Wᵀ = Pᵀ ∘ Dᵀ ∘ Eᵀ ——
//   Eᵀ stencil 转置 scatter（8 张 Hermite 表梯度）→ Dᵀ Hermite 表构建的伴随（沿轴节点导数
//   算子的精确转置，含 NOT_A_KNOT 边界与 pad 端点；与 CubicSpline3D 共享同一三对角系统装配）
//   → Pᵀ 周期 wrap 折叠累加进全局 C-order 网格。
// 由构造满足 ⟨W g, f⟩_box = ⟨g, Wᵀ f⟩_grid（随机复 g/f 实测 ≤1e-12），故 Wᵀ diag(v) W 按构造
// Hermite（SCF 稳定性）。s=1 公度 stencil = 节点选择 ⇒ 累加 = **逐位精确 scatter-add**；
// s≥2/一般点 = 伴随插值（误差与上盒 U3 同阶 O(h⁴)）。
// **选择阵快路径（wave-22/B4-opt；wave-23/H47（H7）改收预计算判定为显式入参）**：判定表
// `selection_entries` 由调用方经 `detect_selection_entries` 在其真实周期一次算好传入（**单一
// detect 实现，核内不重扫、禁双路**）；空表 = 无快路径（走完整伴随链）。非空时长度须等于
// Σnb、每项须为 table_index 0 的选择项（`entry % 8 == 0` 且 `< 64`），否则
// `std::invalid_argument`。命中则跳过 derivative 表 tridiagonal 伴随求解，只做 Eᵀ(table 0)
// scatter + Pᵀ折叠，**与完整伴随链逐位相等**；非选择阵（含非有限盒值——finite 守卫依赖每带
// ψ 内容，保留 per 调用）走原完整伴随链，行为逐位不变。
// 参数：stencil_weights/offsets 同 upload；selection_entries 为预计算判定表（空 = 无快路径）；
// box_values (nbands, Σnb) complex128；grid_values (nbands, prod(grid_shape)) complex128
// **调用方分配/持有**（消费既有 Buffer，不拥有网格），**累加（+=）语义**。返回全局 G 的最后
// 一步由调用方消费既有 fft_grid_to_g / context_grid_to_g（禁第二套 FFT）。多带行批量；OMP
// 并行维 = 带（每带独占输入/输出槽，逐位与线程数无关）。空批 no-op；非法入参
// `std::invalid_argument`。
void accumulate_boxes_to_grid(const BoxGridSpec& grids, std::span<const std::size_t> grid_shape,
                              std::span<const double> stencil_weights,
                              std::span<const std::int64_t> stencil_offsets,
                              std::span<const std::uint8_t> selection_entries,
                              std::span<const std::complex<double>> box_values,
                              std::size_t nbands, std::span<std::complex<double>> grid_values);

// 显式点数版伴随累加（球格点 S = spherical_stencil_points 与均匀盒点 Σnb 共用同一 C++ 核；
// 语义与 `accumulate_boxes_to_grid` 完全一致：按点线性序 Eᵀ scatter → Dᵀ → Pᵀ 折叠 += 进
// 调用方分配的 grid_values，selection_entries 空走完整 8 表链）。point_values 长 nbands·point_count。
void accumulate_points_to_grid(std::size_t point_count, std::span<const std::size_t> grid_shape,
                               std::span<const double> stencil_weights,
                               std::span<const std::int64_t> stencil_offsets,
                               std::span<const std::uint8_t> selection_entries,
                               std::span<const std::complex<double>> point_values,
                               std::size_t nbands, std::span<std::complex<double>> grid_values);

// ---- wave-39/W3I（ADR-0085 增补 A2）：紧凑张量积点集 gather / 精确转置 scatter（唯一共享实现）----
//
// 球格点紧支撑插值链（每点 24 个一维 Lagrange 权 + 3 个基格点下标，现场展开 8×8×8 = 512 项，
// 见 `adm/pw/grid_interpolate.h` 的 `build_spherical_lagrange_stencil`）的纯数值核；**不再建任何
// 样条表/导数表/padded 缓冲或 512 展开表**，不做 FFT、不做通信（纯本进程数组核）。
// 共享给 `CpuCalculationContext::upload_grid_to_spherical` / `accumulate_spherical_to_grid` 与
// 域核 spherical 路径（机制 G：单一实现）。
//
// 驻留表：`lagrange_weights[p·24 + 0..7] = Lx`、`+8..15 = Ly`、`+16..23 = Lz`，`base_index[p·3 + 0..2] = b0`。
// 内核按 a=0..7, b=0..7, c=0..7（c 最快）现场展开：
//   ix = wrap(b0_x + a − 3, size_x)、iy = wrap(b0_y + b − 3, size_y)、iz = wrap(b0_z + c − 3, nzs)
//   weight = (Lx[a]·Ly[b])·Lz[c]（与首版 flat-512 逐位同一累加序）
// 若 `z_local_slots` 非空（长 `8·point_count`，域核紧凑平面槽缓冲），第 c 个邻点的 z 槽号取
// `z_local_slots[p·8 + c]`，网格线性下标 = `slot·(size_y·size_x) + iy·size_x + ix`；否则取全 z 网格
// 规范 C-order 下标 `(ix·size_y + iy)·size_z + iz`。
//   gather（正变换 W，**覆盖写** `point_values`）：`point_values[band·point_count + p] = Σ weight·grid[...]`
//   scatter（转置 Wᵀ，**`+=` 累加**进 `grid_values`）：`grid_values[...] += weight·point_values[band·point_count + p]`
// 环境自适应（单入口）：OMP 并行维 = band（`OMP_NUM_THREADS`；核内不设线程数、无线程数形参）；
// 空批（nbands==0 或 point_count==0）no-op（scatter 不改网格）；尺寸不符/索引越界
// `std::invalid_argument`。入参只读借用、输出由调用方分配（不建任何临时大矩阵）。
void points_compact_gather(std::span<const double> lagrange_weights,
                           std::span<const std::int64_t> base_index,
                           std::span<const std::int64_t> z_local_slots,
                           std::size_t point_count, std::size_t size_x, std::size_t size_y,
                           std::size_t size_z,
                           std::span<const std::complex<double>> grid_values,
                           std::size_t nbands, std::span<std::complex<double>> point_values);

void points_compact_scatter(std::span<const double> lagrange_weights,
                            std::span<const std::int64_t> base_index,
                            std::span<const std::int64_t> z_local_slots,
                            std::size_t point_count, std::size_t size_x, std::size_t size_y,
                            std::size_t size_z,
                            std::span<const std::complex<double>> point_values,
                            std::size_t nbands, std::span<std::complex<double>> grid_values);

} // namespace adm
