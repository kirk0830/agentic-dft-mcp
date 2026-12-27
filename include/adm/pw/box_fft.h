#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "adm/parallel/communication_domain.h"

// wave-22/B3（ADR-0064 D2/D6.3/D6.5）：盒自有格点 3D 批量 FFT 热点核（本地核，无 MPI 通信）。
//
// **数学契约**（单入口，环境自适应）：
//   - `values` / `coeff` 形状 (nband, Σnb)，逐盒独立 3D FFT，盒内 **C-order（z 最快）**；
//     盒几何来自 `BoxGridSpec` 四表（origin/spacing/shape/offsets 借用 B1 驻留视图）。
//   - 归一化沿 `python/adm/scf/planewave.py` 口径：`to_g = fftn/nb`、`g_to_boxes = nb·ifftn`
//     （逐盒互逆，nb = prod(n_a) = offsets[b+1]−offsets[b]）。
//   - 模板 Scalar ∈ {double（实空间场实标量）, std::complex<double>}：FFT 的倒空间系数恒为
//     complex128（`std::span<std::complex<double>> coeff`）；`Scalar=double` 的 `fft_g_to_boxes`
//     输出实部。其余类型未实例化（链接期报错）。〔卡面原签名两 span 同 `Scalar`；实数
//     fftn 的输出为复数，同类型 span 无法表达，故 coeff 固定 complex128——见卡内停报披露。〕
//   - **核接受任意 n_a**（declared dims 即实际 dims，禁静默改尺寸，D10）：FFT 友好化是
//     B1 setup 声明（`box_local_grid.calc_box_grid_shape` 5-smooth）的职责，核不猜测。
//     素数轴惩罚：FFTW 对 41³ 等素数尺寸代价显著高于 5-smooth（P1 实测 41³ vs 45³ 慢 2.4×）——
//     文档明示，不当门。
//   - OMP 并行维 = 盒 × 带（`OMP_NUM_THREADS`，thread_policy 配额出口；核内不调用
//     `omp_set_num_threads`、不接受线程数形参）；每输出元素由一个任务独占写、每 (盒,带)
//     FFT 独立进行 ⇒ **逐位与线程数 / rank 数无关**。act 期若 OMP 最大线程数被调大超过
//     prepare 期 worker 副本数 ⇒ 显式 `std::invalid_argument`（须重新 prepare，禁静默重建）。
//   - 空批（nbands == 0 或 nbox == 0）no-op；任何 span 尺寸不符 / 几何非法（非整数正 shape /
//     前缀和不一致 / shifts 溢出）抛 `std::invalid_argument`（本地纯校验，全 rank 一致）。
//
// **复用**：唯一 FFT 机器 = 既有 `adm/fft/fft_kernel.h`（`make_fft_plans` / `destroy_fft_plans`
// / `fft_grid_to_g` / `fft_g_to_grid`）；本模块只做批量化、每盒 plan 缓存与盒循环，**无第二套
// FFT 实现**。`BoxFft` 为 Integrator 式 RAII 句柄（ADR-0060 D11：持通讯域引用 + plan 缓存；
// 不持用户数据、无领域方法）。
//
// **数据面合同（ADR-0056 §9）**：
//   - 目的分类：默认热点计算（本地核）；plan 缓存构建 = setup 一次性既定例外。
//   - 所有与所有权：values/coeff 由调用方**借用**（span 只读/可写，核不拷贝不重排）；plan
//     缓存与 per-worker 工作缓冲唯一 owner = 本句柄（`Buffer<complex>`，无裸指针，D11）；
//     Python 描述符只留标量元数据（nbox / plan_bytes / build count）；句柄本身不进 Field 数据面。
//   - 搬运合同：无 host↔device 搬运、无 MPI 通信（内部若在 MPI 构建下由多 rank 通讯域构造，
//     构造时经 `split_comm` 取得本 rank 单例域——集合操作，须各 rank 同序构造；热路径零通信）；
//     单盒单带 FFT 只读写调用方缓冲 + 自有 work 缓冲。
//   - 访问与寿命：span 仅本调用期间有效；几何/指纹变化须显式重新 `prepare`（禁静默重建：
//     act 时几何与已 prepare 不符 ⇒ `std::invalid_argument`）；setup/clean 作废由宿主 context
//     就绪位承担（B3 驻留侧 `CpuCalculationContext`）。
//   - 复用与取代：消费 `fft_kernel.h`、`FftGridRankPartition`、`PlanewaveParallelMapping`、
//     `CommunicationDomain`、B1 四表（span 借用）；禁第二套 FFT/plan 缓存。
//
// **ADR-0010 审问摘要**（完整记录见任务卡）：
//   - `BoxGridSpec`：描述（非对象）；可数（每盒一项，顺序 = boxes）；随调用瞬时；携带几何标量
//     span（origin/spacing/shape/offsets）；不管理内存；连续规整（驻留 f64 表零拷贝）；非划分；
//     四表同盒同序一起消费故绑定。
//   - `BoxFft`：RAII 资源句柄（Integrator 式例外，D11）；每 context 一个；setup prepare 一次、
//     几何失效随槽作废；不持物理场；仅拥有 plan/工作缓冲；不透明对象不进数据面。
//
// **规模上界**：单盒格点数 / 盒格点总数受 `BOX_FFT_POINT_LIMIT` 约束（防病态请求触发巨量
// 驻留分配；物理网格远小于此）；超限 `std::invalid_argument`。
namespace adm {

//: 盒格点总数上界（防病态请求触发巨量驻留分配；B1 `BOX_GEOMETRY_LIMIT` 同量级）。
inline constexpr std::size_t BOX_FFT_POINT_LIMIT = 1u << 27;

//: 盒自有格点几何四表（plain data record：四个只读 span 借用 B1 驻留表；零领域方法；不拥有内存）。
struct BoxGridSpec {
    //: (nbox,3) Bohr，B1 `box_grid_origin` 驻留视图（FFT 核只做几何合法性/一致性校验，不读入
    //: 相位——相位属谱核 `BoxSpectral`）。
    std::span<const double> origin;
    //: (nbox,3) Bohr，B1 `box_grid_spacing` 驻留视图（须有限正数）。
    std::span<const double> spacing;
    //: (nbox,3) f64 精确整数（E3/B1 口径），每轴 ≥ 1。
    std::span<const double> shape;
    //: (nbox+1,) B1 `box_grid_offsets` 前缀和（prod(n_a) 累积；首项 0、非递减）。
    std::span<const std::size_t> offsets;
};

// Integrator 式 RAII 句柄（D11 批准形态）：持通讯域引用 + 每盒 FFT plan 缓存（setup 一次）。
// 不持数据、无领域方法；plan/工作缓冲为不透明 C++ 对象，不进 Field 数据面。
class BoxFft {
public:
    //: 持通讯域引用（被引用域须活过本句柄：Python 绑定 keep_alive 保活）。
    //: MPI 构建且 `cd.size() > 1` 时构造期经 `split_comm` 取本 rank 单例域（集合操作：各 rank
    //: 须按同序构造）；非 MPI / 单 rank 构建零通信。
    explicit BoxFft(const CommunicationDomain& cd) noexcept;
    ~BoxFft();
    BoxFft(const BoxFft&) = delete;
    BoxFft& operator=(const BoxFft&) = delete;
    BoxFft(BoxFft&&) noexcept;
    BoxFft& operator=(BoxFft&&) noexcept;

    //: 每盒 FFT plan 缓存（setup 一次）。同值重 prepare 不重建（plan_build_count 不变）；
    //: 几何（shape/offsets）变更 ⇒ 释放旧 plan 并重建（计数 + 盒数）。非法几何抛
    //: `std::invalid_argument`（失败路径保留旧缓存，禁静默重建）。
    void prepare(const BoxGridSpec& grids);

    const CommunicationDomain& domain() const noexcept;

    //: 缓存工作缓冲的 worker 副本数（= prepare 期 OMP 最大线程数，≥1）。
    std::size_t worker_count() const noexcept;
    //: 累计 plan 缓存构建计数（每次实际重建 += nbox；单调累计，不随 setup/clean 归零由宿主
    //: context 维护；本句柄计数从 0 起）。
    std::uint64_t plan_build_count() const noexcept;
    //: plan 缓存与工作缓冲字节数（f64/complex128 工作缓冲 + plan 指针槽；不含 FFTW 内部
    //: plan 结构，opaque）。
    std::uint64_t plan_bytes() const noexcept;
    //: 已 prepare 的盒数（nbox）。
    std::size_t box_count() const noexcept;

    //: 不透明 pimpl（定义只在 src/pw/box_fft.cpp；不进公共 ABI/数据面）。
    struct Detail;

private:
    std::unique_ptr<Detail> detail_;
    std::reference_wrapper<const CommunicationDomain> cd_;
    //: MPI 多 rank 构建下本 rank 的单例域（本地核零 MPI 通信所需；非 MPI 构建恒空）。
    std::optional<CommunicationDomain> serial_domain_;

    const CommunicationDomain& local_domain() const noexcept;
    Detail& require_detail() const;

    friend void fft_box_to_g(const BoxFft&, const BoxGridSpec&, std::size_t,
                             std::span<const std::complex<double>>, std::span<std::complex<double>>,
                             std::size_t);
    friend void fft_g_to_box(const BoxFft&, const BoxGridSpec&, std::size_t,
                             std::span<const std::complex<double>>, std::span<std::complex<double>>,
                             std::size_t);
    template <typename Scalar>
    friend void fft_boxes_to_g(const BoxFft&, const BoxGridSpec&, std::span<const Scalar>,
                               std::size_t, std::span<std::complex<double>>);
    template <typename Scalar>
    friend void fft_g_to_boxes(const BoxFft&, const BoxGridSpec&,
                               std::span<const std::complex<double>>, std::size_t,
                               std::span<Scalar>);
};

//: 批量盒 FFT：实空间盒格点值 → 倒空间系数（逐盒 fftn/nb，盒内 C-order z 最快）。
//: Scalar ∈ {double, std::complex<double>}；coeff 恒 complex128，形状 (nbands, Σnb)。
template <typename Scalar>
void fft_boxes_to_g(const BoxFft& box_fft, const BoxGridSpec& grids, std::span<const Scalar> values,
                    std::size_t nbands, std::span<std::complex<double>> coeff);

//: 批量盒 FFT 逆变换：倒空间系数 → 实空间盒格点值（逐盒 nb·ifftn，fft_boxes_to_g 的逆）。
//: coeff 恒 complex128；Scalar ∈ {double（取实部）, std::complex<double>}，形状 (nbands, Σnb)。
template <typename Scalar>
void fft_g_to_boxes(const BoxFft& box_fft, const BoxGridSpec& grids,
                    std::span<const std::complex<double>> coeff, std::size_t nbands,
                    std::span<Scalar> values);

extern template void fft_boxes_to_g<double>(const BoxFft&, const BoxGridSpec&,
                                            std::span<const double>, std::size_t,
                                            std::span<std::complex<double>>);
extern template void fft_boxes_to_g<std::complex<double>>(const BoxFft&, const BoxGridSpec&,
                                                          std::span<const std::complex<double>>,
                                                          std::size_t,
                                                          std::span<std::complex<double>>);
extern template void fft_g_to_boxes<double>(const BoxFft&, const BoxGridSpec&,
                                            std::span<const std::complex<double>>, std::size_t,
                                            std::span<double>);
extern template void fft_g_to_boxes<std::complex<double>>(const BoxFft&, const BoxGridSpec&,
                                                          std::span<const std::complex<double>>,
                                                          std::size_t,
                                                          std::span<std::complex<double>>);

//: 单盒单带变换（不启动 OMP；`worker` 选 worker 副本，调用方并发任务须各用不同 worker）。
//: 供 `fft_boxes_to_g`/`fft_g_to_boxes` 的批循环与 `BoxSpectral` 复用（单一 FFT 实现）：
//: 校验盒下标/worker/span 长度与该盒几何与已 prepare 一致（不符 `std::invalid_argument`）。
void fft_box_to_g(const BoxFft& box_fft, const BoxGridSpec& grids, std::size_t box,
                  std::span<const std::complex<double>> values,
                  std::span<std::complex<double>> coeff, std::size_t worker);
void fft_g_to_box(const BoxFft& box_fft, const BoxGridSpec& grids, std::size_t box,
                  std::span<const std::complex<double>> coeff,
                  std::span<std::complex<double>> values, std::size_t worker);

} // namespace adm
