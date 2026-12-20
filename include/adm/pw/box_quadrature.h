#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "adm/parallel/communication_domain.h"

// wave-21/W1（ADR-0060 D2/D3/D10/D11）：格点无关的批量加权内积热点核。
//
// 数学契约（A1 报告实测事实；格点构造归 W3 setup，核内不建任何格点）：
//   results[box] = Σ_point conj(f_values)·g_values·weights     （**共轭第一参数**）
//   标量仅 float64（double）与 complex128（std::complex<double>）两档；权重恒为 float64。
//   归一化因子（1/Ω 等）不在本核（属算符层，W3/E4 接线时处理）。
//   **混合档**（wave-23/H1 B 路线）：bra 侧 f 为 float64、ket 侧 g 为 complex128——核直读
//   实 f（β·Y 驻留实表 view），不再要求调用方先把 f complex 化。conj(实数) = 实数恒等 ⇒
//   有限 g 值域与单档逐位一致；分歧点：单档 (f+0i)·g 的复乘引入 0·Im(g) 项（IEEE 0·Inf = NaN），
//   混合档 f·g 是实标量乘，g 含 ±Inf/NaN 元素时两者如实不同（数值边界钉在测试，不静默改语义）。
//
// 环境自适应（单入口，ADR-0060 D2；禁 omp/mpi 双函数、禁布尔旗标、禁 method='auto'）：
//   - 编译开关 + 运行时 rank 数决定行为：
//       * 串行构建（ADM_HAS_MPI off）或 cd.size() == 1：平凡串行（本 rank 算全部盒）；
//       * MPI 构建且 cd.size() > 1：盒按通讯域连续均衡分区（每盒唯一 owner rank），结果经
//         comm_ops::allreduce 标量归约 ⇒ **每个 rank 得到全部盒的结果**（语义对齐
//         box_exchange「每 rank 得全部盒」）。
//   - 主机线程：OpenMP 运行时读 OMP_NUM_THREADS（thread_policy.py / runner 的配额出口）。
//     核内不调用 omp_set_num_threads、也不接受线程数形参（禁第二套线程机制，ADR-0056 §9）。
//   - 结果确定性：每盒的逐点求和序由代码固定（盒间并行、盒内串行），故结果在任意线程数 /
//     rank 数下逐位一致（MPI 归约里每盒只有一个 rank 贡献非零，其余 rank 贡献 +0）。
//
// 数据面合同（ADR-0056 §9）：
//   - 目的分类：默认热点计算（复杂可并行数学下沉 C++，ADR-0060 D2）。
//   - 数据与所有权：points/weights 是 setup 期一次性下推的驻留表（W3/E3 allocate_boxes 统一
//     owner）；f/g 由调用方传入（驻留侧借用视图）；本核**只消费 span 不拥有**；输出标量表
//     results 由调用方（Python 绑定代）分配。核内零堆分配（仅 MPI 多 rank 的守卫/贡献小表）。
//   - 搬运合同：核内无 host↔device 搬运；MPI 只传**标量**——1 次 O(P) 值的集体输入守卫
//     allgather（各 rank 的盒数 + 本地输入是否非法）+ 1 次 O(nbox) 标量 allreduce；点/权重/
//     f/g 一律不上通信面。调用方禁每 act 重建格点（setup 期一次下推、反复消费）。
//   - 访问与寿命：span 只在本调用期间有效；调用返回后重备料/换槽/clean 使旧 span 失效（本核
//     不缓存任何 span）。句柄持 const CommunicationDomain& 引用：被引用域必须活过句柄
//     （Python 绑定侧 keep_alive 保活）；**不承诺跨 clean/重 setup 存活**。
//   - 复用与取代：消费 comm_ops::allreduce/allgather、CommunicationDomain、span_bridge/
//     checked_array、thread_policy（OMP env）——禁第二套通信/校验/线程机制。
//   - 权威与反目标：ADR-0060 D2/D3/D10/D11；ADR-0056；RULES §3/§4。禁格点构造策略分支入核、
//     禁 fusion、禁布尔旗标路由、禁裸指针。
namespace adm {

// 每盒求积视图（plain data record：四个只读观察 span，零领域方法；RULES §4）。
// ADR-0010 审问：描述性记录而非对象；随调用瞬时存在；不拥有内存；不做划分；四量同盒同点序
// 一起消费故绑定。
// 标量档由两个类型参数表达（bra 侧 FValue / ket 侧 GValue）：FValue == GValue 即 wave-21/W1
// 单档（float64 或 complex128，逐位不变）；FValue = double + GValue = complex<double> 即
// wave-23/H1 的**实 f × 复 g 混合档**（β·Y 驻留实表直读，不再要求调用方先 complex 化 f）。
template <typename FValue, typename GValue = FValue>
struct BoxQuadratureView {
    //: (npt, 3) C 序平铺的笛卡尔点坐标（Bohr）。核只按点数校验一致性、不读坐标：
    //: 加权内积与坐标无关（格点无关契约），坐标留在驻留侧供 W3 算子层消费。
    std::span<const double> points;
    //: (npt,) 求积权重（实数，含 Jacobian/体积元；w=1 退化为无权内积）。
    std::span<const double> weights;
    //: 共轭（bra）侧场值：单行档 = (npt,~)；批量行档 = (rows×npt,)（行主序，行数由数据形状
    //: 导出：rows = f_values.size()/npt ≥ 1；npt == 0 时 f_values 须空且 rows = 1，贡献 0）。
    //: 行数不设布尔旗标/额外形参（D10 数据形状单维分派）。
    std::span<const FValue> f_values;
    //: (npt,) 不共轭（ket）侧场值（始终单行：kb 投影的 ket = ψ）。
    std::span<const GValue> g_values;
};

// 求积结果标量：f/g 两档皆实 ⇒ float64；否则 complex128（实 f × 复 g 的乘积是复数）。
template <typename FValue, typename GValue>
using BoxQuadratureResult =
    std::conditional_t<std::is_same_v<FValue, double> && std::is_same_v<GValue, double>, double,
                       std::complex<double>>;

// Integrator 式资源句柄（ADR-0060 D11 用户批准：通讯域不作形参来回传，以对象存引用；
// free-function-first 的句柄式例外——领域行为是 free function integrate_boxes）。
// ADR-0010 审问：RAII 句柄（只持上下文引用；不拥有域、不携带数据、不做划分、无领域方法）；
// 可数（每次集合调用一个）；生命周期 = 调用方保证域活过句柄；不管理内存。
class BoxQuadrature {
public:
    explicit BoxQuadrature(const CommunicationDomain& cd) noexcept : cd_(cd) {}

    const CommunicationDomain& domain() const noexcept {
        return cd_;
    }

private:
    const CommunicationDomain& cd_;
};

// 单入口批量加权内积：results 按盒序串联的每盒行块 = Σ_point conj(f_row)·g·w。
// FValue/GValue ∈ {double, complex128} 各档（其余类型未实例化，链接期报错）；实例化档位 =
// (double, double) / (complex128, complex128) / 混合 (double, complex128)（wave-23/H1）。
// **单行档契约不变**（wave-21/W1）：每盒 f_values 长 = npt（rows = 1）⇒ results[box] 逐位不变。
// **批量行档**（wave-22/B4，W1 多行 f 扩展）：每盒 f_values 为 (rows_b×npt,) 行主序，rows_b ≥ 1
// 由数据形状导出（npt == 0 的盒须 f_values 空、按 1 行给 0）；results 长 = Σ_b rows_b，盒 b 的
// 第 row 行结果写在 results[offset_b + row]（offset 前缀和由同一数据形状导出；单一求积实现）。
// 集体调用契约（MPI 多 rank）：所有 rank 必须同时调用，且各 rank 传入**相同的盒数 / results
// 长**与逐盒同序点集（盒按索引分区，故盒序/盒数与同盒数据须跨 rank 一致）。输入非法（盒数
// 不符 / results 与 Σ rows_b 不符 / 任一 rank 的 span 尺寸不符 / points 非 3 倍点数）时
// **全 rank 一致抛 std::invalid_argument**（集体守卫，不让对端挂在集合通信上）；单 rank 下本
// rank 直接抛。
// 例外：「部分 rank 调用、部分 rank 不调用」或「各 rank 给同一盒传不同数据」是调用方违约，
// 本核不可本地检测（与 hpsi.cpp 的 becp 注入缝同一类集体前置条件）。
template <typename FValue, typename GValue = FValue>
void integrate_boxes(const BoxQuadrature& quadrature,
                     std::span<const BoxQuadratureView<FValue, GValue>> boxes,
                     std::span<BoxQuadratureResult<FValue, GValue>> results);

extern template void integrate_boxes<double>(const BoxQuadrature&,
                                             std::span<const BoxQuadratureView<double>>,
                                             std::span<double>);
extern template void
integrate_boxes<std::complex<double>>(const BoxQuadrature&,
                                      std::span<const BoxQuadratureView<std::complex<double>>>,
                                      std::span<std::complex<double>>);
// wave-23/H1（B 路线）：real-f × complex-g 混合档（f = β·Y 实驻留表 view，g = ψ complex128）。
extern template void integrate_boxes<double, std::complex<double>>(
    const BoxQuadrature&, std::span<const BoxQuadratureView<double, std::complex<double>>>,
    std::span<BoxQuadratureResult<double, std::complex<double>>>);

} // namespace adm
