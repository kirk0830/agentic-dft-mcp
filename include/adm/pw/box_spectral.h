#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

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
};

//: type-2 NUFFT：全局 G 系数 (nbands, ng) → 盒自有格点值 (nbands, Σnb)。
//: coefficients 形状 (nbands, ng) complex128；g_vectors (ng,3) float64（G+k，Bohr⁻¹，借用）；
//: values (nbands, Σnb) complex128 调用方分配（盒内 C-order z 最快，盒升序串联）。
void spread_g_to_boxes(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const std::complex<double>> coefficients, std::size_t nbands,
                       std::size_t ng, std::span<const double> g_vectors,
                       std::span<std::complex<double>> values);

//: type-1 NUFFT（spread 的离散伴随）：盒值 (nbands, Σnb) → G 系数 (nbands, ng)。
void gather_boxes_to_g(const BoxSpectral& box_spectral, const BoxGridSpec& grids,
                       std::span<const std::complex<double>> values, std::size_t nbands,
                       std::size_t ng, std::span<const double> g_vectors,
                       std::span<std::complex<double>> coefficients);

} // namespace adm
