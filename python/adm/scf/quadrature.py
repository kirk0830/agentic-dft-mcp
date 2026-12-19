"""实空间求积格点构造 + 批量加权内积原语（setup 期 Python + W1 C++ 热点核接线）。

本模块有两块：

1. **setup 期格点/权重构造（Python，非热点，ADR-0056 §3.1 既定例外）**：

   - :func:`build_box_grids` —— 均匀盒格点：**消费既有** :class:`adm.scf.atom_box.AtomBox` /
     :func:`adm.scf.atom_box.build_atom_boxes`（不重算盒几何；只把 ``grid_indices`` 按全局
     C-order 约定解成笛卡尔坐标，权重取盒自带的 ``quadrature_weights`` = ΔV = dx·dy·dz）。
   - :func:`build_radial_grid` —— Treutler-M4 **简化变体**径向格点 + Fejér-1 径向权重：
     映射 ``r(x) = (1/ln2)·(1+x)^α·ln(2/(1−x))``（α = 0.6，x ∈ (−1, 1)），内端钉死
     ``r(x=−1)=0``、只对外端解 ``r(x_R)=outer_radius``（二分）；节点为 Gauss-Chebyshev 第一类
     零点 ``cos((2i−1)π/2n)``，权重为 **Fejér 第一求积**（对次数 ≤ order−1 的多项式精确——
     **不是** order 阶）。**径向权重不含 r²**：``r²`` 在组合层（:func:`build_spherical_grid`）
     乘入（外部直接消费 :func:`build_radial_grid` 的调用方须自己乘 r²）。
   - :func:`build_lebedev_grid` —— Lebedev 角度格点（``scipy.integrate.lebedev_rule(order)``）：
     order → 点数映射由 scipy 决定；权重满足 Σw = 4π；(3, m) 布局在此转成 (m, 3)。
   - :func:`build_spherical_grid` —— 球面合成格点：``points = r_i·r̂_j``、
     ``weights = (r²·w_r)_i ⊗ w_ang_j``（r² 在此乘，整球一次覆盖）。

2. **原语接线（单入口，消费 W1 绑定）**：:func:`integrate_boxes` 把调用方持有的逐盒点/权重表
   与 f/g 场值交给 ``adm.pw.integrate_boxes``（格点无关热点核），返回逐盒标量
   ``⟨f|g⟩ = Σ conj(f)·g·w``（**共轭第一参数**）。归一化因子（1/Ω 等）属算符层，本原语不含；
   复数场（complex128）与实场（float64）全链路可达。

**格点/权重口径与已知偏差（诚实声明）**：

- 1D 径向权重和 ``Σ w_r`` 与 ``outer_radius`` 有 ~5e-7 量级的系统偏差（实测 order=50 时
  R=3/4/6 分别约 −5.0e-7 / −5.7e-7 / −6.5e-7）：α = 0.6 < 1 使 ``dr/dx`` 在 x = −1 可积发散，
  Fejér 规则在该端点的截断误差是 O(n⁻¹) 量级。3D 积分（含 r² 体积元）不受此影响（实测相对
  误差 ≤ 1e-15）。
- 完整 Treutler-Ahlrichs 方案由 R_small / R_big 两端条件同时定 ξ 与区间端点；本实现固定
  ξ = 1/ln2、内端 r = 0，是文献公式的**单边界简化变体**，不是完整 M4 调参流程。
- :func:`build_lebedev_grid` 的 order 合法性由 scipy 判定（不支持时抛 ``NotImplementedError``）；
  可用 order 表见 scipy 文档（3..131 的 32 个档）。

**数据面合同（ADR-0056 §9，本卡自包含）**：

- 目的分类：默认热点计算（求值） + 既定例外（setup 格点构造在 Python，兜底记账）。
- 数据与所有权：点/权重表由调用方（Python setup 原语）分配并持有；W1 ``BoxQuadrature`` 句柄只
  持 ``CommunicationDomain`` 引用（O(1) 引用包装，不拷贝任何表），核只借用 span；f/g 由调用方
  传入（驻留侧借用视图）；输出标量数组由绑定层代分配新数组。
- 搬运合同：Python→C++ 只在构造期/调用期按引用视图传递（无隐式拷贝）；求值期零大数组往返
  （只读借用 + 写调用方缓冲）；**禁每次调用重建格点表**——本模块的 setup 函数由调用方
  （E3 ``allocate_boxes`` 统一 owner 前的过渡约定）在 setup 期调用一次，之后把返回表反复传进
  :func:`integrate_boxes`；E3 接线后切换为消费驻留槽。
- 访问与寿命：span 只在本调用期间有效（核不缓存）；``BoxQuadrature`` 句柄不承诺跨 clean/重
  setup 存活；换网格须重建表；GPU 轨不在本卡范围；MPI 沿 W1 集合语义（全体 rank 同序调用，
  各 rank 得全部盒结果）。
- 复用与取代：消费 :func:`adm.scf.atom_box.build_atom_boxes` / ``AtomBox``、
  ``adm.pw.integrate_boxes``（唯一求积热点核）、``adm.parallel.CommunicationDomain``；禁第二套
  盒几何/求积核/校验。

**500 行门预案（ADR-0028 §1）**：本模块按当前规模代码行远低于 500；若后续增长超限，拆成
``adm/scf/quadrature/`` 包（``radial.py`` / ``angular.py`` / ``boxes.py`` / ``integrate.py``），
由纯重导出 ``__init__.py`` 保持公开 API 不变。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.integrate import lebedev_rule

from .atom_box import AtomBox

__all__ = [
    "build_box_grids",
    "build_lebedev_grid",
    "build_radial_grid",
    "build_spherical_grid",
    "integrate_boxes",
]

#: Treutler-M4 简化变体的映射参数 α（A1 报告 Q1 实测事实：常用 α=0.6）。
_TREUTLER_ALPHA = 0.6
#: ξ = 1/ln2（Treutler-M4 简化变体的固定尺度；内端钉死 r=0）。
_XI = 1.0 / float(np.log(2.0))
#: 二分求外端 y_R 的迭代上限（机器精度收敛远早于此）。
_BISECTION_STEPS = 200


def _treutler_radius(y_coord: np.ndarray | float) -> np.ndarray | float:
    """Treutler 映射 r(y) = ξ·(2−y)^α·ln(2/y)（y = 1 − x ∈ (0, 2)）。"""
    return _XI * np.power(2.0 - y_coord, _TREUTLER_ALPHA) * np.log(2.0 / y_coord)


def _treutler_drdx(y_coord: np.ndarray | float) -> np.ndarray | float:
    """dr/dx（x = 1 − y）：ξ·[α(2−y)^(α−1)·ln(2/y) + (2−y)^α/y]（A1 Q1 解析式）。"""
    return _XI * (
        _TREUTLER_ALPHA * np.power(2.0 - y_coord, _TREUTLER_ALPHA - 1.0) * np.log(2.0 / y_coord)
        + np.power(2.0 - y_coord, _TREUTLER_ALPHA) / y_coord
    )


def _solve_outer_y(outer_radius: float) -> float:
    """解外端 y_R：r(y_R) = outer_radius（内端 r=0 已钉死；r(y) 随 y 单调递减）。"""
    low = 1.0
    while float(_treutler_radius(low)) < outer_radius:
        low *= 0.5
        if low < 1e-300:
            raise ValueError(f"outer_radius={outer_radius} 超出 Treutler 映射可解范围")
    high = 2.0
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if float(_treutler_radius(middle)) > outer_radius:
            low = middle
        else:
            high = middle
        if high - low <= 1e-16 * max(1.0, high):
            break
    return 0.5 * (low + high)


def _fejer_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Fejér 第一求积：Gauss-Chebyshev 第一类零点节点 + 对次数 ≤ order−1 精确的权重。"""
    theta = (2.0 * np.arange(1, order + 1, dtype=np.float64) - 1.0) * np.pi / (2.0 * order)
    nodes = np.cos(theta)
    weights = np.empty(order, dtype=np.float64)
    orders = np.arange(1, order // 2 + 1, dtype=np.float64)
    for index in range(order):
        cosine_sum = float(np.sum(np.cos(2.0 * orders * theta[index]) / (4.0 * orders**2 - 1.0)))
        weights[index] = (2.0 / order) * (1.0 - 2.0 * cosine_sum)
    return nodes, weights


def build_radial_grid(order: int, outer_radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Treutler-M4 简化变体径向格点 + Fejér-1 权重（**不含 r²**）。

    映射 ``r(x) = (1/ln2)·(1+x)^α·ln(2/(1−x))``（α = 0.6）：内端钉死 ``r(−1) = 0``，只对
    ``r(x_R) = outer_radius`` 做二分求外端。节点取 Gauss-Chebyshev 第一类零点（区间 [−1, x_R]
    上按 Chebyshev 分布），权重取 Fejér 第一求积并乘 Jacobian ``(2−y_R)/2 · dr/dx``（y_R = 1−x_R）。

    Args:
        order: 径向点数（正整数；至少 1）。
        outer_radius: 外端半径 R（Bohr；有限正数）。

    Returns:
        ``(radii, radial_weights)``：两个一维 float64 数组（长 order，radii 升序、C 连续）。
        权重含 Jacobian 与 Fejér 权重，**不含 r² 体积元**（组合层乘，见
        :func:`build_spherical_grid`）；单位 Bohr / 无量纲（乘 r² 后为 Bohr³）。

    Raises:
        ValueError: ``order`` 非正整数，或 ``outer_radius`` 非有限正数。

    Note:
        1D 权重和 ``Σ w_r`` 对 ``outer_radius`` 有 ~5e-7 量级的系统偏差（α < 1 时 dr/dx 在
        内端可积发散；Fejér 端点截断误差 O(n⁻¹)）。含 r² 的 3D 积分不受影响。Fejér-1 对
        次数 ≤ order−1 的多项式精确（**不是** order 阶）。
    """
    if isinstance(order, bool) or int(order) != order or int(order) < 1:
        raise ValueError(f"order 须为正整数，收到 {order!r}")
    radius = float(outer_radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"outer_radius 须为有限正数（Bohr），收到 {outer_radius!r}")
    size = int(order)
    outer_y = _solve_outer_y(radius)
    nodes, weights_fejer = _fejer_rule(size)
    order_ascending = np.argsort(nodes)
    nodes = nodes[order_ascending]
    weights_fejer = weights_fejer[order_ascending]
    scale = (2.0 - outer_y) / 2.0
    y_nodes = 2.0 - scale * (nodes + 1.0)
    radii = np.ascontiguousarray(_treutler_radius(y_nodes), dtype=np.float64)
    weights = np.ascontiguousarray(
        scale * weights_fejer * _treutler_drdx(y_nodes), dtype=np.float64
    )
    return radii, weights


def build_lebedev_grid(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Lebedev 角度格点（``scipy.integrate.lebedev_rule``）。

    球面单位方向与权重：``(points, weights)``，其中 points 为 (m, 3) float64（每行单位向量，
    C 连续）、weights 为 (m,) float64 且 Σw = 4π。scipy 返回的是 (3, m) 布局，本函数转成
    (m, 3)（列优先的 x/y/z 三行 → 逐点三列）。

    Args:
        order: Lebedev order（正整数；支持表由 scipy 决定——3..131 的 32 个档）。

    Returns:
        ``(points, weights)``：``points`` (m, 3) 单位方向、``weights`` (m,) 球面权重（立体角
        元 dΩ，Σw = 4π）。

    Raises:
        ValueError: ``order`` 非正整数。
        NotImplementedError: scipy 不支持该 order（透传 scipy 的显式拒绝，不静默取邻近档）。
    """
    if isinstance(order, bool) or int(order) != order or int(order) < 1:
        raise ValueError(f"order 须为正整数，收到 {order!r}")
    unit_points, weights = lebedev_rule(int(order))
    points = np.ascontiguousarray(np.asarray(unit_points, dtype=np.float64).T)
    return points, np.ascontiguousarray(np.asarray(weights, dtype=np.float64))


def build_spherical_grid(
    radial_order: int, angular_order: int, outer_radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """整球求积格点：径向（Treutler-M4 简化变体 + Fejér-1）× 角度（Lebedev），r² 在此乘。

    ``points[i·m + j] = r_i · r̂_j``、``weights[i·m + j] = (r_i² · w_r_i) · w_ang_j``
    （径向在外、角度在内，均 C 连续）。**r² 在组合层乘入**（:func:`build_radial_grid` 的权重
    不含 r²，契约见该函数）。

    Args:
        radial_order: 径向点数。
        angular_order: Lebedev order（order → 角度点数由 scipy 决定）。
        outer_radius: 外端半径 R（Bohr）。

    Returns:
        ``(points, weights)``：points (radial_order·m, 3) 笛卡尔坐标（Bohr）、weights
        (radial_order·m,) 求积权重（Bohr³，含 r² 体积元）。

    口径声明（诚实，沿 :func:`build_radial_grid` 实测事实）：径向是 Treutler-M4 **简化
    变体**（ξ = 1/ln2、α = 0.6、内端钉 r = 0，只对 r(x_R) = outer_radius 二分求外端，不是
    完整 M4 调参流程）；Fejér-1 权重对次数 ≤ order−1 的多项式精确（**不是** order 阶）；
    **r² 在组合层乘入**（:func:`build_radial_grid` 的权重不含 r²）；1D 径向权重和与
    ``outer_radius`` 有 ~5e-7 量级系统偏差（α < 1 端点可积发散；含 r² 的 3D 积分不受
    影响）。

    Raises:
        ValueError / NotImplementedError: 同 :func:`build_radial_grid` /
            :func:`build_lebedev_grid`。
    """
    radii, radial_weights = build_radial_grid(radial_order, outer_radius)
    directions, angular_weights = build_lebedev_grid(angular_order)
    radial_volume = radial_weights * radii**2
    points = np.ascontiguousarray(
        (radii[:, np.newaxis, np.newaxis] * directions[np.newaxis, :, :]).reshape(-1, 3),
        dtype=np.float64,
    )
    weights = np.ascontiguousarray(
        np.outer(radial_volume, angular_weights).reshape(-1), dtype=np.float64
    )
    return points, weights


def build_box_grids(
    boxes: Sequence[AtomBox],
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """均匀盒格点表：消费既有 :class:`AtomBox`，输出逐盒 (points, weights) 列表。

    **不重算盒几何**：哪些格点属于哪个原子、周期镜像与权重全部取自
    :func:`adm.scf.atom_box.build_atom_boxes` 的 :class:`AtomBox`（``grid_indices`` /
    ``quadrature_weights``）。本函数只做坐标解码：全局 C-order 展平下标
    ``(ix·ny + iy)·nz + iz`` → 笛卡尔坐标 ``(ix·dx, iy·dy, iz·dz)``（Bohr，与
    :func:`adm.scf.atom_box.calc_box_radii` 同一网格约定）。坐标是晶格原点的绝对坐标，
    不是相对原子中心的位移（原子中心位移/距离请用既有 ``calc_box_radii``）。

    Args:
        boxes: :func:`adm.scf.atom_box.build_atom_boxes` 的输出（顺序即返回列表顺序）。
        mesh_shape: 全局网格形状 ``(nx, ny, nz)``（正整数）。
        mesh_spacing: 格距 ``(dx, dy, dz)``（Bohr；有限正数）。

    Returns:
        ``(points_by_box, weights_by_box)``：两个等长列表；第 a 项分别是 (npts_a, 3) float64
        C 连续点坐标与 (npts_a,) float64 权重（= 盒自带的 ΔV = dx·dy·dz）。空盒给 (0, 3) /
        (0,) 数组；空 ``boxes`` 给空列表。

    Raises:
        TypeError: ``boxes`` 含非 :class:`AtomBox` 项。
        ValueError: 网格形状/格距非法，或盒的 ``grid_indices`` 越界/与权重长度不符。
    """
    shape = tuple(int(value) for value in mesh_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError(f"mesh_shape 须为三个正整数，收到 {mesh_shape!r}")
    spacing = np.asarray(mesh_spacing, dtype=np.float64).reshape(-1)
    if spacing.size != 3 or not np.all(np.isfinite(spacing)) or not np.all(spacing > 0.0):
        raise ValueError(f"mesh_spacing 须为三个有限正数（Bohr），收到 {mesh_spacing!r}")
    nx, ny, nz = shape
    nx_ny = ny * nz
    total = nx * ny * nz
    points_by_box: list[np.ndarray] = []
    weights_by_box: list[np.ndarray] = []
    for box in boxes:
        if not isinstance(box, AtomBox):
            raise TypeError(
                f"boxes 的每一项必须是 AtomBox（build_atom_boxes 的输出），收到 {type(box).__name__}"
            )
        indices = np.asarray(box.grid_indices, dtype=np.int64).reshape(-1)
        weights = np.asarray(box.quadrature_weights, dtype=np.float64).reshape(-1)
        if weights.size != indices.size:
            raise ValueError(
                f"盒 {box.atom_index} 的 quadrature_weights 长度 {weights.size} != "
                f"grid_indices 长度 {indices.size}"
            )
        if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= total):
            raise ValueError(f"盒 {box.atom_index} 的 grid_indices 越界（网格 npt={total}）")
        index_x = indices // nx_ny
        index_y = (indices // nz) % ny
        index_z = indices % nz
        points = np.stack(
            [index_x * spacing[0], index_y * spacing[1], index_z * spacing[2]], axis=1
        ).astype(np.float64, copy=False)
        points_by_box.append(np.ascontiguousarray(points, dtype=np.float64))
        weights_by_box.append(np.ascontiguousarray(weights, dtype=np.float64))
    return points_by_box, weights_by_box


def integrate_boxes(
    quadrature: object,
    points: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    f_values: Sequence[np.ndarray],
    g_values: Sequence[np.ndarray],
) -> np.ndarray:
    """格点无关的批量加权内积原语（W1 核的 Python free-function 接线；wave-22/B4 批量行档）。

    ``results[box] = Σ_point conj(f_row)·g_values·weights``（**共轭第一参数**）；格点/权重表由
    调用方持有并传入（本函数不重建、不复制，直接按借用视图交给 ``adm.pw.integrate_boxes``）。
    **归一化因子（1/Ω 等）不在本原语**（属算符层，调用方按需要自行乘除）。复数场
    （complex128）与实场（float64）全链路可达；f/g 两表须同档（binding 校验）。

    批量行档（W1 多行 f 扩展，wave-22/B4）：``f_values`` 每项可为 ``(npt,)``（单行档）或
    ``(rows, npt)``（多带/多通道行，行主序；行数由数据形状导出，无布尔旗标）。单行档返回
    ``(nbox,)``（既有契约逐位不变）；任一项为二维时返回 ``list[ndarray]``，第 b 项形状
    ``(rows_b,)``（逐盒行数可不同，如多物种 kb 通道数）——单一求积实现（C++ 核内多行）。

    Args:
        quadrature: ``adm.pw.BoxQuadrature`` 句柄（setup 期用 ``adm.parallel.CommunicationDomain``
            构造一次、求值期复用；句柄只持通讯域引用，不携带表数据）。
        points: 逐盒 (npt, 3) float64 C 连续点坐标列表（与 weights 同盒数同点序；核只校验点数，
            不读坐标——坐标留给算符层）。
        weights: 逐盒 (npt,) float64 求积权重列表（含 Jacobian/体积元；w=1 退化为无权内积）。
        f_values: 逐盒 (npt,) 或 (rows, npt) float64/complex128（共轭侧 / bra；批量行档）。
        g_values: 逐盒 (npt,) float64 或 complex128（ket；与 f_values 同标量档；始终单行）。

    Returns:
        单行档：``(nbox,)`` 新分配数组（float64 或 complex128；既有契约）；批量行档：
        ``list[ndarray]``（每盒 ``(rows_b,)``）。与环境 rank 数无关（MPI 轨各 rank 得全部盒
        结果，W1 契约）。

    Raises:
        ValueError / TypeError: 尺寸/盒数/点数不符、dtype 不符、非 C 连续、句柄类型不符等，
            由 W1 核与绑定层显式拒绝（本函数不做第二套校验）。

    Note:
        数据面：求值期只借用 span + 写绑定分配的输出数组，零大数组往返；调用方禁每调用重建
        点/权重表（setup 期一次下放、反复消费）。单入口环境自适应（串行/MPI 域、OMP 线程配额）
        全在 W1 核内，本原语无方法分支、无布尔旗标。
    """
    import adm  # noqa: PLC0415（_core 是可选扩展：延迟到调用期访问）

    return adm.pw.integrate_boxes(quadrature, points, weights, f_values, g_values)
