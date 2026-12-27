#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

// 通用三次样条基础设施（ADR-0058 D2）：1D 标量/向量值 + 3D 张量积，供后续模块（原子小盒
// 径向函数求值、高精度小盒 3D 插值）复用。单列 adm::math 域：不依赖 pw/scf 的任何不变量，
// 只是「给定节点值与节点，求插值函数」这一件事。
//
// 表示与稳定性：
//   - 1D：经典「节点第二导数」表示——未知量 m_1..m_{n−2} 的三对角系统交 LAPACK `dgttrf`/
//     `dgttrs`（含部分主元）求解，区间内三次多项式系数 (a, b, c, d) 预计算，逐点求值 =
//     O(log n) 定位 + 3 次乘加；批量求值 1000 点在 1 ms 内。
//   - 3D：张量积用**同一条 1D 样条的 Hermite 张量表示**——8 张节点数据表（函数值、3 个一阶
//     偏导、3 个混合二阶偏导、三阶混合偏导）。它与「沿三轴逐次做 1D 样条收缩」是同一个函数
//     （张量积三次样条由节点 Hermite 数据唯一确定），但逐点求值只要 2×2×2 节点 × 8 表
//     = O(1)、**与网格规模无关**（逐次收缩是 O(nx·ny) 每点，32³ 网格即会超 5 ms 预算）。
//
// 边界条件 `SplineBoundary`（默认 NATURAL）：
//   - NATURAL      两端节点二阶导 = 0；等于 scipy `CubicSpline(bc_type='natural')`。
//   - NOT_A_KNOT   三阶导在第二 / 倒数第二节点连续；等于 scipy `CubicSpline` 的默认与
//                  `RegularGridInterpolator(method='cubic')`（后者内部用 not-a-knot B 样条）。
//   **两种边界条件的插值函数差 O(h²)，不是舍入级**：与 scipy 默认口径对照时须显式传
//   NOT_A_KNOT，别指望默认值凑上。
//
// 外推：自变量越出节点区间 [nodes[0], nodes[n−1]] 时用**端点一阶导线性外推**（3D 逐轴同样
// 处理 ⇒ 张量积中该轴换成线性延拓）。不抛异常；要求严格定义域的调用方自行校验。
namespace adm {

// 三次样条的端点条件（见文件头"边界条件"节）。
enum class SplineBoundary {
    NATURAL = 0,
    NOT_A_KNOT = 1,
};

// 单轴 Hermite 基（**唯一实现**；wave-22/B2a）：给定节点表与查询点，给出相邻两节点的下标与
// 2×2 权重——weight[slot][0] 配节点函数值、weight[slot][1] 配节点一阶导。
// CubicSpline3D::evaluate 与插值 stencil 构建（adm/pw/grid_interpolate.h 的
// build_interpolation_stencil）共用本函数 ⇒ 禁第二套 Hermite 基。
//   - 区间内：三次 Hermite 基（h00/h01 配值、h10·h/h11·h 配一阶导，t 归一化到 [0,1]）；
//   - 区间外：端点一阶导线性外推 ⇒ node[0] = node[1] = 端点、weight[0][0] = 1、
//     weight[0][1] = query − nodes[node]（与 CubicSpline3D 外推语义一致）；
//   - query 非有限：NaN 走区间 0 并在权重里传播 NaN（upper_bound 比较为 false）；
//     ±∞ 落外推支（与 CubicSpline3D 逐位同语义，不做未定义行为）。
struct HermiteBasis {
    std::size_t node[2] = {0U, 0U};
    double weight[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
};
HermiteBasis calc_hermite_basis(std::span<const double> nodes, double query);

// 3D 单轴节点导数算子（CubicSpline3D 的 Hermite 表构建 `apply_direction_derivatives`）的
// **精确离散伴随**（wave-22/B4；与 CubicSpline3D 构造共享同一三对角系统装配，禁第二套样条）。
// 输入 `input`（(nx,ny,nz) C-order，nx/ny/nz = 各轴节点数）与输出 `output` 同形：
//   ⟨apply_direction_derivatives(input, direction), g⟩ = ⟨input, output⟩   （output = Aᵀ g）
// 其中 direction ∈ {0,1,2} = x/y/z；`boundary` 与 CubicSpline3D 同义（NOT_A_KNOT 含首末行
// 消元项与 m_0/m_{n−1} 依赖的伴随）。算法 = 单线「值→节点导」线性映射的精确转置（直接项 +
// 三对角系统转置求解 dgtsv + 右端装配伴随）。`nodes_*` 须严格递增且与 boundary 下限相容。
// 环境自适应（单入口）：主机线程按 OMP_NUM_THREADS（无线程数形参）；各线独立 ⇒ 结果与线程数
// 逐位无关。显式拒绝（std::invalid_argument）：节点非法 / direction ∉ {0,1,2} / 尺寸不符 /
// 乘积溢出。
void apply_derivative_adjoint(std::span<const double> nodes_x, std::span<const double> nodes_y,
                              std::span<const double> nodes_z, SplineBoundary boundary,
                              std::size_t direction, std::span<const double> input,
                              std::span<double> output);

// 3D 张量积样条节点导数算子的 ψ 无关基础设施（ADR-0056 §11 固定基础设施）：三轴节点 +
// 每轴三对角系统（未知量 = 节点第二导数 m_1..m_{n−2}）的 LU 分解（LAPACK dgttrf，含部分
// 主元，ADR-0058 D2）。只依赖节点表与边界条件（= 网格形状），与场值/能带/分量/act 无关：
// 构造一次后供任意多次 CubicSpline3D 构造复用（每线只回代 dgttrs，随 ψ 变右端），禁每线/
// 每带/每 act 重分解。不变量与未传因子的 CubicSpline3D 构造（内部按同参构造因子）数值逐位
// 一致（dgtsv = dgttrf + dgttrs，实测逐位相同）。
class SplineGridFactor {
public:
    // nodes 须严格递增且长度下限同 CubicSpline1D（每轴 ≥ 2；NOT_A_KNOT 每轴 ≥ 4）。
    // 抛 std::invalid_argument：节点非法 / 节点数不足；dgttrf 分解失败抛 std::runtime_error。
    SplineGridFactor(std::span<const double> nodes_x, std::span<const double> nodes_y,
                     std::span<const double> nodes_z,
                     SplineBoundary boundary = SplineBoundary::NATURAL);
    ~SplineGridFactor();
    SplineGridFactor(SplineGridFactor&&) noexcept;
    SplineGridFactor& operator=(SplineGridFactor&&) noexcept;
    SplineGridFactor(const SplineGridFactor&) = delete;
    SplineGridFactor& operator=(const SplineGridFactor&) = delete;

    SplineBoundary boundary() const noexcept;
    std::size_t ngrid_x() const noexcept;
    std::size_t ngrid_y() const noexcept;
    std::size_t ngrid_z() const noexcept;

    //: cpp 内部实现（三轴 LU 分解数组与节点副本）；公共头只见前向声明，非公共契约。
    struct Detail;

private:
    friend class CubicSpline3D;
    std::unique_ptr<Detail> detail_;
};

// 1D 三次样条：C² 分段三次多项式，标量值或多通道向量值共用同一节点网格。
//
// 多通道（vector_valued）共用节点：三对角矩阵只依赖节点与边界条件，通道之间只差右端。
// 实现上逐通道求解（通道数少且属 setup 期，不做 nrhs>1 的批量右端优化）。
// 构造后对象只读（系数表不可变），故 const 求值可并发（本类无全局/静态状态）。
class CubicSpline1D {
public:
    // nodes 须严格递增且长度 ≥ 2（NOT_A_KNOT 还要求 ≥ 4：第二/倒数第二节点须各自存在，
    // 该边界条件在这两个节点上定义）；values 与 nodes 同长。
    // 抛 std::invalid_argument：长度不符 / 节点非严格递增 / 节点数不足。
    CubicSpline1D(std::span<const double> nodes, std::span<const double> values,
                  SplineBoundary boundary = SplineBoundary::NATURAL);

    // 单通道求值（多通道实例上调用属调用方 bug：抛 std::invalid_argument）。
    double evaluate(double x_new) const;
    // 批量求值：values_new 长须等于 x_new 长（不等抛 std::invalid_argument）。
    void evaluate_batch(std::span<const double> x_new, std::span<double> values_new) const;
    // 单通道一阶导（多通道实例上调用同 evaluate 的拒绝；区间外为端点斜率线性外推）。
    double evaluate_derivative(double x_new) const;
    // 批量一阶导：derivatives_new 长须等于 x_new 长（不等抛 std::invalid_argument）。
    void evaluate_derivative_batch(std::span<const double> x_new,
                                   std::span<double> derivatives_new) const;

    // 向量值工厂：channels[i] 为第 i 通道的函数值（各与 nodes 同长、至少 1 个通道）。
    static CubicSpline1D vector_valued(std::span<const double> nodes,
                                       std::span<const std::span<const double>> channels,
                                       SplineBoundary boundary = SplineBoundary::NATURAL);
    // 逐通道批量求值：channels_dst 长须等于通道数，每项与 x_new 同长（否则抛
    // std::invalid_argument）。写入调用方预分配的 span，本层不分配。
    void evaluate_vector_batch(std::span<const double> x_new,
                               std::span<std::span<double>> channels_dst) const;
    // 逐通道批量一阶导（与 evaluate_vector_batch 同形同拒绝；区间外端点斜率）。
    void evaluate_vector_derivatives(std::span<const double> x_new,
                                           std::span<std::span<double>> channels_dst) const;

    std::size_t node_count() const noexcept {
        return nodes_.size();
    }
    std::size_t channel_count() const noexcept {
        return channel_count_;
    }
    SplineBoundary boundary() const noexcept {
        return boundary_;
    }

private:
    //: 供 vector_valued 工厂先造空对象再 build（公开 API 不暴露默认构造：空样条不可求值）。
    CubicSpline1D() = default;
    // 两个工厂共用的铺表逻辑（节点/边界/各通道求解 + 系数与端点斜率落表）。
    void build(std::span<const double> nodes, std::span<const std::span<const double>> channels,
               SplineBoundary boundary);
    // 第 channel 通道在 x_new 处的值（含区间外线性外推）。
    double evaluate_channel(std::size_t channel, double x_new) const;
    // 第 channel 通道在 x_new 处的一阶导（含区间外端点斜率外推）。
    double evaluate_channel_derivative(std::size_t channel, double x_new) const;

    std::vector<double> nodes_;
    //: 区间多项式系数（局部坐标 t = x_new − nodes[i]）：S = ((cubic·t + quadratic)·t + linear)·t +
    //: constant。 布局 channel-major：下标 channel·(n−1) + interval（n−1 = 区间数）。
    std::vector<double> constant_;
    std::vector<double> linear_;
    std::vector<double> quadratic_;
    std::vector<double> cubic_;
    //: 首/末节点一阶导（每通道一个），线性外推的斜率。
    std::vector<double> slope_first_;
    std::vector<double> slope_last_;
    std::size_t channel_count_ = 1;
    SplineBoundary boundary_ = SplineBoundary::NATURAL;
};

// 3D 张量积三次样条：三轴各自 1D 样条（同一 SplineBoundary）的张量积。
// values 是 (nx, ny, nz) C-order 展平（z 最快）；三轴节点须严格递增。
class CubicSpline3D {
public:
    // 节点数下限同 CubicSpline1D（每轴 ≥ 2；NOT_A_KNOT 每轴 ≥ 4）；values.size() 须等于
    // nx·ny·nz。抛 std::invalid_argument（长度/递增/节点数不满足）。
    CubicSpline3D(std::span<const double> nodes_x, std::span<const double> nodes_y,
                  std::span<const double> nodes_z, std::span<const double> values,
                  SplineBoundary boundary = SplineBoundary::NATURAL);
    // 复用已分解的节点导数算子（同三轴节点/同边界的 SplineGridFactor；消去每轴重分解）。
    // factor 与 values 形状不符抛 std::invalid_argument。
    CubicSpline3D(const SplineGridFactor& factor, std::span<const double> values);

    // 单点求值（区间外逐轴线性外推）。
    double evaluate(double x_new, double y_new, double z_new) const;
    // 批量求值：四个 span 须同长（否则抛 std::invalid_argument）。
    void evaluate_batch(std::span<const double> x_new, std::span<const double> y_new,
                        std::span<const double> z_new, std::span<double> values_new) const;
    //: Hermite 节点数据表张数（2×2×2 偏导组合；表索引 = bit0 ∂/∂x + 2·bit1 ∂/∂y + 4·bit2 ∂/∂z）。
    static constexpr std::size_t HERMITE_TABLE_COUNT = 8U;
    // 第 index 张 Hermite 节点数据表（(nx,ny,nz) C-order 展平，z 最快；只读借用句柄内部表，
    // 寿命随句柄）。index ≥ 8 抛 std::out_of_range。W2 evaluate 与 setup 期 stencil 稀疏乘
    // （build_interpolation_stencil，见 adm/pw/grid_interpolate.h）消费同一批表。
    std::span<const double> hermite_table(std::size_t index) const;

    std::size_t ngrid_x() const noexcept {
        return ngrid_x_;
    }
    std::size_t ngrid_y() const noexcept {
        return ngrid_y_;
    }
    std::size_t ngrid_z() const noexcept {
        return ngrid_z_;
    }

private:
    //: 两构造入口共用的铺表逻辑（节点/边界取自因子；8 张 Hermite 表只做回代）。
    void build(const SplineGridFactor& factor, std::span<const double> values);

    std::vector<double> nodes_x_;
    std::vector<double> nodes_y_;
    std::vector<double> nodes_z_;
    //: 8 张 Hermite 节点数据表，索引 = bit0(∂/∂x) + 2·bit1(∂/∂y) + 4·bit2(∂/∂z)；
    //: 每张按 (nx, ny, nz) C-order 展平。混合偏导可交换（各表沿不同轴求导得来）。
    std::vector<double> tables_[8];
    std::size_t ngrid_x_ = 0;
    std::size_t ngrid_y_ = 0;
    std::size_t ngrid_z_ = 0;
};

} // namespace adm
