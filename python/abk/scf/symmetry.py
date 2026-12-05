"""对称性约化：spglib 出空间群操作，**我们**做 ir-k 折叠与显式 G 空间密度/力的对称化（ADR-0018）。

四件事，四段职责，全部 free function + 独立数组参数（ADR-0009，无 god object）：

1. :func:`calc_symmetry_ops` —— 空间群操作**由 spglib 探测**（``spglib.get_symmetry``）。
   不手写探测：容差/非简并平移/磁体系的数值陷阱太多（ADR-0018 决策）。
2. :func:`calc_ir_kpoints` —— **我们做**不可约 k 折叠：完整 Monkhorst-Pack 网格的每个 k 映射到
   群轨道代表，权重 = 轨道大小 / 网格点数（``Σ w = 1``）。可与 ``spglib.get_ir_reciprocal_mesh``
   交叉核对（不是我们实现的一部分，只在测试里用）。
3. :func:`calc_symmetrized_rho_g` —— **我们做**显式**倒空间**密度对称化，含**非简并平移相位**
   （金刚石 Fd-3m 有 glide/diamond 平移，不是纯旋转平均）。**这是修偶数网格对称破缺的那一步**
   （wave-2/15/17 finding：理想位残力 6e-2 eV/Å，见 docs/design/symmetry-reduction.md）。
4. :func:`calc_symmetrized_forces` —— **我们做**把 Hellmann-Feynman 力**投到空间群不变子空间**。
   这不是"修结果"：k 求和是**协变**的（``F(R^{-T}k) = M_R F(k)``，力是矢量），所以
   "轨道代表 × 轨道大小"的加权和**不等于**全网格的轨道和——后者按构造是群不变的
   （``Σ_{g} M_g F = 0``），前者不是。ir-k 路径必须补这一步投影（与 QE ``symforce`` 同一必要性），
   否则理想位会给出 3.5 eV/Å 的假力（wave-2/18 实测，见 docs/design/symmetry-reduction.md）。

约定（全模块一致，与 :mod:`abk.scf.planewave` 的 ``cell`` / ``reciprocal`` 约定相同）：

- ``cell`` 的行是实空间晶格矢量 ``a_i``（Bohr，内部单位），分数坐标 ``f`` 满足 ``r = f @ cell``；
  倒格矢 ``b_i·a_j = 2πδ_ij``，``G = h @ reciprocal``（``h`` 整数三元组）。
- 空间群操作作用在**分数坐标的列向量**上：``f' = R f + τ``，``R`` 整数 3×3、``τ`` 分数。
  这是 spglib ``spg_get_symmetry`` 的约定（rotations / translations 原样使用，不转置）。
- 倒格矢与 k 点都是对偶（协变）矢量，在同一操作下按 ``h' = R^{-T} h`` 变换——等价表述是
  ``G·r = 2π h·f`` 在 ``f' = R f + τ`` 下保持形式不变（``h·τ`` 只是相位）。**转置/求逆弄反是
  本模块最容易犯的错**（对称化会静默给出"看起来对称但不是那个密度"的结果），故
  :func:`calc_symmetrized_rho_g` 用不需要求逆的等价写法，并在 docs/design/symmetry-reduction.md
  里写了推导；正确性由 ``tests/python/test_symmetry.py`` 的"原子赝密度不变 + 幂等 + 群不变 +
  3×3×3 ir == full-grid"四条独立断言钉住。

时间反演（ADR-0018：非磁 ``npol = 1`` 开、磁/自旋极化关）：``k ↔ −k``。它在**折叠**里是真约化
（轨道变大、k 数再减半），在**密度**上却是恒等操作（标量密度在时间反演下不变：没有自旋的
实空间密度不带 k 信息），故 :func:`calc_symmetrized_rho_g` 只用几何操作，不把时间反演算进平均
（算进去也不改变结果，只是把每个操作数两遍）。
"""

from __future__ import annotations

import numpy as np

from .kpoints import enumerate_kpoints

#: 判定"k 映射后仍在同一网格上"的相对容差（分数坐标）。网格分量是精确的 ``(2m−n−1)/(2n)``，
#: 故这里只需吸收浮点乘加的舍入，不需要放宽到物理容差（物理容差是 spglib 的 ``symprec``）。
MESH_TOL = 1e-8


def calc_symmetry_ops(cell, positions, symbols, symprec=1e-5, time_reversal=True):
    """用 spglib 探测空间群操作，返回旋转 + 平移（分数）+ 时间反演标志。

    spglib 是**可选依赖**（只有对称约化路径需要它，参见 ``abk.ase`` 对 ASE 的处理）：
    本模块顶层不 import，缺包时在这里给出国内镜像的安装提示。

    Args
        cell: (3, 3) float，行是实空间晶格矢量（Bohr）。
        positions: (natom, 3) float，**笛卡尔**原子坐标（Bohr，与 ``cell`` 同单位）。
        symbols: 长度 natom 的元素符号；spglib 只用它区分物种（相等性分区），故内部换算成
            首次出现顺序的稠密编号，不引入元素周期表。
        symprec: spglib 的对称性容差，**单位同 ``cell``**（本流程是 Bohr）。ADR-0018 要求沿用
            spglib 的默认数值（``1e-5``）；注意默认值 1e-5 Bohr = 5.3e-6 Å，比 1e-5 Å 更严。
            暴露它只为调试（理想金刚石/均匀应变胞都远在容差内）。
        time_reversal: 时间反演（``k ↔ −k``）是否参与折叠。非磁 ``npol = 1`` 为 ``True``
            （ADR-0018）；自旋极化解时间反演时需要 ``False``（本参考流程不做自旋，见范围限制）。

    Returns
        dict，键：

        - ``rotations``：(nops, 3, 3) int，分数坐标旋转 ``R``（``f' = R f + τ``）。
        - ``translations``：(nops, 3) float，分数坐标平移 ``τ``（``f' = R f + τ``）。
        - ``time_reversal``：bool，回显时间反演开关。
        - ``symprec``：float，回显探测容差（长度单位同 ``cell``）。:func:`calc_symmetrized_forces`
          用它当原子置换的匹配容差，避免两个容差各自为政（同样一张胞，探测用一种、匹配用另一种
          才是隐藏的坑）。
        - ``number`` / ``international``：空间群编号与国际记号（溯源自检用：金刚石应为
          ``227`` / ``Fd-3m``；它们不是折叠或对称化的输入，只是给文档/测试/日志的元数据）。

    Raises
        ValueError: 形状/长度不自洽、``symprec`` 非正、或 spglib 探测失败（结构退化）。
        ImportError: 环境里没有 spglib（附国内镜像安装提示）。
    """
    try:
        import spglib
    except ImportError as failure:  # pragma: no cover - 只有缺包的环境才会走到
        raise ImportError(
            "对称性约化需要 spglib，但它没有安装。安装方式（国内镜像）：\n"
            "  micromamba install -n abk-py -c "
            "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge spglib"
        ) from failure

    lattice = np.asarray(cell, dtype=np.float64)
    if lattice.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {lattice.shape}")
    if abs(np.linalg.det(lattice)) <= 0.0:
        raise ValueError("cell is degenerate (zero volume)")
    cartesian = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    labels = list(symbols)
    if len(labels) != cartesian.shape[0]:
        raise ValueError(
            f"{len(labels)} symbols vs {cartesian.shape[0]} atom positions"
        )
    if not labels:
        raise ValueError("no atoms: symmetry operations are undefined for an empty cell")
    tolerance = float(symprec)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(f"symprec must be a positive length, got {symprec!r}")

    # spglib 的 cell 元组是 (lattice[行=a_i], positions[**分数**], numbers)。分数坐标由
    # r = f @ cell 反解（f = r @ inv(cell)）；位置与容差同单位，故无需任何单位换算。
    fractional = cartesian @ np.linalg.inv(lattice)
    numbers = {symbol: index + 1 for index, symbol in enumerate(dict.fromkeys(labels))}
    cell_tuple = (lattice, fractional, [numbers[symbol] for symbol in labels])

    # get_symmetry 与 get_symmetry_dataset 各一次：前者给操作（折叠/对称化的输入），后者只给
    # 空间群记号（回归自检用）。dataset 缺失（spglib 判定不出）时两者都不可用，按失败报错。
    dataset = spglib.get_symmetry_dataset(cell_tuple, symprec=tolerance)
    symmetry = spglib.get_symmetry(cell_tuple, symprec=tolerance)
    if dataset is None or symmetry is None:
        raise ValueError(
            f"spglib could not determine the space group (symprec={tolerance!r}): "
            "the geometry is degenerate or inconsistent"
        )
    rotations = np.asarray(symmetry["rotations"], dtype=np.int64)
    translations = np.asarray(symmetry["translations"], dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"spglib returned rotations of shape {rotations.shape}")
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError(f"spglib returned translations of shape {translations.shape}")
    # spglib ≥ 2.5 的 get_symmetry_dataset 是属性接口（旧版是 dict 接口，dict 访问在新版会发
    # DeprecationWarning）；两种都读一次，只为拿空间群记号，不参与折叠/对称化。
    number = getattr(dataset, "number", None)
    international = getattr(dataset, "international", None)
    if number is None or international is None:  # pragma: no cover - 仅旧版 spglib
        number, international = dataset["number"], dataset["international"]
    return {
        "rotations": rotations,
        "translations": translations,
        "time_reversal": bool(time_reversal),
        "symprec": tolerance,
        "number": int(number),
        "international": str(international),
    }


def _calc_dual_rotation(rotation):
    """分数坐标旋转 ``R``（``f' = R f + τ``）对应的**对偶**矩阵 ``R^{-T}``（``h' = R^{-T} h``）。

    ``R`` 是晶格点群元素，整数且 ``det = ±1``，故 ``R^{-1}`` 也整数：浮点求逆后取整是安全的，
    且 ``tests/python/test_symmetry.py`` 会断言取整前后逐元相同（否则折叠索引会静默错位）。
    """
    inverse = np.linalg.inv(np.asarray(rotation, dtype=np.float64))
    return np.rint(inverse).astype(np.int64).T


def _calc_mesh_index(k_fractional, mesh, k_min, tol=MESH_TOL):
    """把 (…, 3) 的分数坐标换算成网格下标 ``m``（``kf = (2m + 1 − n)/(2n)``）。

    返回 ``(index, inside)``：``index`` 是 (…,) 的展平下标（未越界时有效），``inside`` 标记该点
    是否落在网格上（容差 ``tol``）。网格分量是精确的有理数，所以换算只需要吸收 ``R^{-T}``
    整数乘加的浮点舍入。
    """
    fractional = np.asarray(k_fractional, dtype=np.float64)
    sizes = np.asarray(mesh, dtype=np.int64)
    origin = np.asarray(k_min, dtype=np.float64)
    offsets = np.rint((fractional - origin) * sizes).astype(np.int64)
    wrapped = np.mod(offsets, sizes)
    residual = np.abs(offsets / sizes + origin - fractional)
    inside = np.all(residual < float(tol), axis=-1)
    index = np.ravel_multi_index(wrapped.T, tuple(int(size) for size in sizes))
    return index, inside


def _calc_orbit_representatives(permutations, nk_full):
    """并查集把若干置换的连通分量并成轨道，返回每个网格点的轨道代表下标（取轨道内最小值）。"""
    parent = np.arange(nk_full, dtype=np.int64)

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for permutation in permutations:
        for source, target in enumerate(permutation):
            first, second = find(source), find(int(target))
            if first != second:
                # 合并方向固定（小根为大根之父）→ 代表与操作顺序无关，结果可复现。
                parent[max(first, second)] = min(first, second)
    return np.array([find(node) for node in range(nk_full)], dtype=np.int64)


def calc_ir_kpoints(kmesh, reciprocal, symmetry_ops, tol=MESH_TOL):
    """把完整 Monkhorst-Pack 网格折叠成不可约 k（ir-k）集合，并给权重（``Σ w = 1``）。

    折叠规则：k 与它的像 ``R^{-T}k``（**对偶**变换，即 ``k·a_j`` 的分数分量乘 ``R^{-1}`` 的转置）
    在模一个倒格矢后等价；时间反演再补 ``k ↔ −k``。轨道大小 / 网格点数就是该代表点的权重
    （``Σ_ir w_ir·|轨道| = 1``）。

    **网格闭合性（偶数网格的关键）**：网格是"标准 MP 移位" ``(2m−n−1)/(2n)`` 的陪集，只在
    ``R^{-T}`` 把该陪集映回自身时才闭合成轨道。奇数 ``n`` 下金刚石的 48 个操作全部闭合；
    **偶数 ``n`` 只有 12 个**（``R^{-T}(1,1,1)` 的分量奇偶性变了 → 像落到另一个陪集，例如
    2×2×2 的 ``(±1/4,±1/4,±1/4)`` 会映到 ``(1/2,1/2,1/2)`` 那类点）。这正是 wave-2/15/17 记录
    的"偶数网格不闭合于 fcc 点群"，也是理想位残力 6e-2 eV/Å 的来源。本函数**只保留闭合的
    操作**去折叠（其余操作折叠出的轨道会跨出网格，不能用来加权），返回的 ``n_ops_used`` 记录
    实际用了几个。**密度对称化不受这个限制**：:func:`calc_symmetrized_rho_g` 用 spglib 的
    **全部**操作把密度投到对称子空间，偶数网格的破缺就由那一步修掉（见 docs/design/symmetry-reduction.md）。

    Args
        kmesh: (3,) 正整数网格尺寸（与 :func:`abk.scf.kpoints.enumerate_kpoints` 同一约定）。
        reciprocal: (3, 3) 倒格基矢，行是 ``b_i``（Bohr⁻¹，只用于给 ``k_cart``）。
        symmetry_ops: :func:`calc_symmetry_ops` 的输出（``rotations`` / ``translations`` /
            ``time_reversal``）。
        tol: 网格闭合性判定的容差（默认 :data:`MESH_TOL`）。

    Returns
        dict，键：

        - ``kmesh``：``(n1, n2, n3)``（回显）。
        - ``nk``：**ir-k 数**（= 实际要算的 k 点数；``kmesh == (1,1,1)`` 时为 1 且权重 1）。
        - ``nk_full``：完整网格点数 ``n1·n2·n3``（k 数降倍数 = ``nk_full / nk``）。
        - ``k_fractional`` / ``k_cart``：(nk, 3) ir-k 的分数/笛卡尔坐标。
        - ``weights``：(nk,)，``Σ w = 1``，等于该轨道的 ``orbit_sizes / nk_full``。
        - ``orbit_sizes``：(nk,) int，各代表点的轨道大小（含时间反演带来的 −k 成员）。
        - ``mapping``：(nk_full,) int，完整网格每个 k 落到哪个 ir-k（``mapping[i]`` 是下标）。
        - ``n_ops_used``：int，实际参与折叠的操作数（含时间反演；偶数网格 < 全群是正常现象）。

    Raises
        ValueError: ``symmetry_ops`` 缺键/形状不对，或 ``kmesh`` 非法（由
            :func:`enumerate_kpoints` 报），或没有任何操作把网格映到自身（不可能，恒等操作总是合法）。
    """
    full = enumerate_kpoints(kmesh, reciprocal)
    k_fractional = full["k_fractional"]
    mesh = np.asarray(full["kmesh"], dtype=np.int64)
    nk_full = int(full["nk"])

    for key in ("rotations", "translations"):
        if key not in symmetry_ops:
            raise ValueError(f"symmetry_ops is missing {key!r}")
    rotations = np.asarray(symmetry_ops["rotations"], dtype=np.int64)
    translations = np.asarray(symmetry_ops["translations"], dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations must be (nops, 3, 3), got {rotations.shape}")
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError(f"translations must be (nops, 3), got {translations.shape}")

    # 网格下标的换算基准：kf = (2m + 1 − n)/(2n) ⇒ m 的起点是 −(n−1)/(2n)。
    k_min = -(mesh - 1.0) / (2.0 * mesh)
    permutations = []
    for rotation in rotations:
        dual = _calc_dual_rotation(rotation)
        image = k_fractional @ dual.T  # 行向量写法：h' = R^{-T} h ⇔ 每行乘 dual 的转置
        index, inside = _calc_mesh_index(image, mesh, k_min, tol)
        if not np.all(inside):
            continue  # 该操作把网格搬到另一个陪集（偶数网格常见）→ 折叠时不可用
        permutations.append(index)
    if symmetry_ops.get("time_reversal", False):
        image = -k_fractional
        index, inside = _calc_mesh_index(image, mesh, k_min, tol)
        if not np.all(inside):
            raise ValueError(
                "time reversal maps the Monkhorst-Pack mesh outside itself; "
                f"kmesh={tuple(int(v) for v in mesh)} is not a supported closed grid"
            )
        permutations.append(index)
    if not permutations:
        raise ValueError("no symmetry operation maps the k mesh onto itself")

    representatives = _calc_orbit_representatives(permutations, nk_full)
    unique, counts = np.unique(representatives, return_counts=True)
    # 代表点按完整网格下标升序排列（``np.unique`` 已排序），权重 = 轨道大小 / 网格点数。
    ir_index = unique
    weights = counts.astype(np.float64) / float(nk_full)
    mapping = np.searchsorted(ir_index, representatives)
    return {
        "kmesh": full["kmesh"],
        "nk": int(ir_index.size),
        "nk_full": nk_full,
        "k_fractional": k_fractional[ir_index],
        "k_cart": np.asarray(full["k_cart"])[ir_index],
        "weights": weights,
        "orbit_sizes": counts.astype(np.int64),
        "mapping": mapping.astype(np.int64),
        "n_ops_used": int(len(permutations)),
    }


def calc_symmetrized_rho_g(rho_g, symmetry_ops, integer_triples, grid_shape):
    """**显式倒空间密度对称化**：把 ``ρ(G)`` 投到空间群的对称子空间（含非简并平移相位）。

    做法是对**群平均**做傅里叶变换。群平均 ``ρ_sym(r) = (1/N)Σ_g ρ(R_g r + τ_g)`` 按构造
    满足 ``ρ_sym(R_h r + τ_h) = ρ_sym(r)``（群元素重排），代换 ``u = R_g r + τ_g`` 后
    （``|det R_g| = 1``，体积元不变）::

        ρ_sym(G) = (1/N) Σ_g e^{−iG·τ_g} ρ(R_g^T G)                       (★)

    ``R_g^T`` 来自 ``G·R_g^{-1}u = (R_g^{-T}G)·u``——**这就是"非简并平移相位"的坑**：
    相位里的平移 ``τ_g`` 必须配 ``R_g^T``（等价写法：``e^{+i(R_g^{-T}G)·τ_g}`` 配
    ``R_g^{-T}G``），把 ``e^{−iG·τ_g}`` 直接配 ``R_g^{-1}G`` 会算成"看起来对称但错位"的密度。
    金刚石 Fd-3m 的 glide 平移 ``τ = (1/4,1/4,1/4)`` 让这一步不可省：纯旋转平均修不好偶数
    网格的残力（ADR-0018 备选方案里已否定"仅折叠不对称化"）。

    (★) 在 FFT 网格上是**整数三元组**的事：``G = h @ reciprocal``、``G·τ = 2π h·τ``（``τ`` 是分数
    平移），``R^T h`` 仍是整数三元组（旋转把倒格映到自身），于是"取 ``ρ`` 在对偶像处"= 按
    ``h'`` 重新索引展平的 FFT 网格。**没有混叠代价**：``ρ`` 的支撑在 ``|G| ≤ 2G_max``（两个
    ``|G+k| ≤ G_max`` 的波函数之积），而 padded 网格能表示到 ``2G_max``
    （见 :func:`abk.scf.planewave.enumerate_planewaves`），且点群操作保 ``|G|``
    （``|R^T G| = |G|``），所以网格**球内**的像永远落在网格能表示的范围里。网格的四角
    （盒内但球外）本就是零填充：那里 ``ρ`` 与 ``ρ∘R^T`` 都恰为 0，故"像超出可表示范围 ⇒ 该项
    按 0 累加"是**精确**处理而不是截断近似（否则四角会被绕回球内，破坏 ``P² = P``）。

    性质（``tests/python/test_symmetry.py`` 逐条断言）：

    - **幂等**：``sym(sym(ρ)) == sym(ρ)``（群平均是投影算子：``P² = P``）。
    - **群不变**：对任意操作 ``(R, τ)``，``e^{−iG·τ}·sym(ρ)(R^T G) == sym(ρ)(G)``。
    - **保厄米性**：``sym(ρ)(−G) == conj(sym(ρ)(G))``（实空间密度仍为实）。
    - **已知对称量为不动点**：原子赝密度叠加（:func:`abk.scf.density.calc_rho_from_atomic`）
      本来就是群不变的，故 ``sym`` 返回它本身（到 ``1e-12``）。

    Args
        rho_g: (npt,) complex，展平 FFT 网格上的 ``ρ(G)``（:func:`abk.scf.planewave.fft_grid_to_g`
            的约定；``ρ(G) = (1/Ω)∫ρ(r)e^{−iG·r}dr``）。
        symmetry_ops: :func:`calc_symmetry_ops` 的输出；只用 ``rotations`` / ``translations``
            （时间反演在标量密度上是恒等，见模块 docstring）。
        integer_triples: (npt, 3) int，``pws["integer_triples"]``（FFT 频率序，与展平网格一一对应）。
        grid_shape: ``pws["grid_shape"]``。

    Returns
        (npt,) complex128：对称化后的 ``ρ_sym(G)``，``Σ_G`` 不变意味着电荷与 ``G = 0`` 分量不变
        （``G = 0`` 项的相位恒为 1、像仍是 ``G = 0``，故 ``ρ(0)`` 不变——浮点上只差群平均
        那一层舍入，实测 1 ulp）。

    Raises
        ValueError: 形状不匹配，或 ``symmetry_ops`` 里没有操作。
    """
    density = np.asarray(rho_g, dtype=np.complex128)
    if density.ndim != 1:
        raise ValueError(f"rho_g must be a flat (npt,) array, got shape {density.shape}")
    triples = np.asarray(integer_triples, dtype=np.int64)
    if triples.ndim != 2 or triples.shape != (density.size, 3):
        raise ValueError(
            f"integer_triples {triples.shape} does not match rho_g ({density.size}, 3)"
        )
    shape = tuple(int(size) for size in np.asarray(grid_shape).reshape(-1))
    if int(np.prod(shape)) != density.size:
        raise ValueError(
            f"grid_shape {shape} has {int(np.prod(shape))} points but rho_g has {density.size}"
        )
    rotations = np.asarray(symmetry_ops["rotations"], dtype=np.int64)
    translations = np.asarray(symmetry_ops["translations"], dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations must be (nops, 3, 3), got {rotations.shape}")
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError(f"translations must be (nops, 3), got {translations.shape}")
    if rotations.shape[0] == 0:
        raise ValueError("no symmetry operations: the group average is undefined")

    accumulated = np.zeros_like(density)
    # 网格可表示的频率索引范围（padded 网格全为奇数，故对称区间 ±half）。密度带限于
    # |G| ≤ 2G_max（两个 |G+k| ≤ G_max 的波函数之积），其像 |R^T G| = |G| 同样带限；因此
    # **像落在可表示范围之外 ⇒ 那个 G 也在物理支撑之外 ⇒ ρ 恰为 0**，按 0 累加是精确的，
    # 不是截断近似（这也是 padded 网格外圈只作零填充的含义）。
    half = np.abs(triples).max(axis=0)
    for rotation, translation in zip(rotations, translations):
        # h' = R^T h（(★) 的形式），分数相位 = 2π h·τ（不需要 cell：分数坐标里 G·τ 就是它）。
        mapped = triples @ rotation
        representable = np.all(np.abs(mapped) <= half, axis=1)
        index = np.ravel_multi_index(np.mod(mapped, shape).T, shape)
        phase = np.exp(-2j * np.pi * (triples @ translation))
        accumulated += phase * np.where(representable, density[index], 0.0)
    return accumulated / float(rotations.shape[0])


def _calc_cartesian_rotation(cell, rotation):
    """分数坐标旋转 ``R``（``f' = R f + τ``）对应的**笛卡尔**旋转矩阵 ``M``。

    ``r = cell.T f``（``cell`` 的行是 ``a_i``）⇒ ``r' = cell.T R f = (cell.T R cell^{-T}) r``，
    即 ``M = A^T R A^{-T}``（``A = cell``）。对晶格点群元素 ``M`` 正交（``R`` 保度规
    ``A A^T``），所以力的变换只需 ``M^T``，不必求逆。转置/求逆弄反会给出"旋转了但轴错了"的力
    ——与 :func:`calc_symmetrized_rho_g` 里的 ``R^T``/``R^{-T}`` 是同一类错误，故单独成函数。
    """
    lattice = np.asarray(cell, dtype=np.float64)
    return lattice.T @ np.asarray(rotation, dtype=np.float64) @ np.linalg.inv(lattice.T)


def _calc_atom_permutation(fractional, cell, rotation, translation, tol):
    """操作 ``g`` 下的原子置换：返回 ``image``，``image[a]`` 是 ``f'_a = R f_a + τ`` 落在哪个原子。

    用"最近原子、再验距离"而不是"逐分量比分数坐标"：分数坐标的差值要乘 ``cell`` 才是长度，
    否则斜胞里 0.1 的分数偏差对应多少 Bohr 完全看取向。距离用笛卡尔算（``Δf @ cell``），
    与 ``symprec`` 同一单位。
    """
    image = np.mod(fractional @ rotation.T + translation, 1.0)
    difference = image[:, None, :] - fractional[None, :, :]
    # 最小像约定：分数差折到 (−1/2, 1/2]，避免 0.999 ↔ 0.001 被判成相距一整格。
    difference = np.mod(difference + 0.5, 1.0) - 0.5
    distance = np.linalg.norm(difference @ np.asarray(cell, dtype=np.float64), axis=-1)
    nearest = np.argmin(distance, axis=1)
    mismatch = distance[np.arange(nearest.size), nearest].max()
    if mismatch > tol:
        raise ValueError(
            "symmetry operation does not map the atom set onto itself "
            f"(worst mismatch {mismatch:.3e} > tol {tol:.3e}); the operations and the "
            "geometry are inconsistent"
        )
    return nearest


def calc_symmetrized_forces(forces, cell, positions, symmetry_ops, tol=None):
    """把 Hellmann-Feynman 力**投到空间群的不变子空间**（ir-k 路径必需，见下）。

    为什么 ir-k 非补这一步不可：总共价能量是 ``E = Σ_k w_k E(k)``，而力是**矢量**。对
    ``k' = R^{-T}k``，对称性给的是**协变**关系 ``F(k') = M_R F(k)``（``M_R`` 见
    :func:`_calc_cartesian_rotation`，原子还会被置换），于是全网格的轨道和
    ``Σ_{k∈orbit} F(k) = Σ_g M_g F(k_代表)`` 一般**不等于** ``|orbit|·F(k_代表)``——它恰好是
    "把代表点的力再群平均一遍"。用权重 ``w_ir = |orbit|/nk`` 直接求和（标量能量、密度都正确）
    会把每个轨道里的这一层群平均丢掉，于是理想位上本该相消到 1e-4 的 27 个 k 贡献，被换成了
    单个代表点的完整大小。wave-2/18 实测（Si 金刚石 3×3×3，理想位）：非局域力逐 k 大小
    4.2–5.5 eV/Å，全网格加权和 1.2e-4 eV/Å，而 ir 加权和 3.5 eV/Å——那 3.5 全在非不变通道里，
    投影后回到 1e-17。这不是"修结果"，是 k 求和的协变性（QE 的 ``symforce`` 是同一件事）。

    投影（群平均的标准形式，把每个原子上的力换成等价原子的力旋转回来后取平均）::

        F_a ← (1/N) Σ_g M_g^T F_{g(a)}                                    (★★)

    ``g(a)`` 是 ``g`` 把原子 ``a`` 映到的原子（见 :func:`_calc_atom_permutation`）。
    (★★) 是不变子空间上的**正交投影**：幂等、保持力的"对称部分"，并把任何非不变分量清零
    （所以理想位给出严格 0，而不是 6e-2 ~ 1e-3 的离散残差）。对**畸变**几何它同样是**精确**的
    ——前提是操作取自当前几何（spglib 会据 ``symprec`` 自动降群）；此时残差只剩 k 网格的
    求积误差（wave-2/18 实测：Si 沿 z 位移 0.02/0.05 Å 时，ir+投影与全网格差 5.8e-4 / 4.8e-4
    eV/Å，与 NLCC 的 aliasing 量级一致）。

    只对**总力**做，不碰能量/力 kernel 的公式（ADR-0018 范围），也不动应力
    （``abk.scf.stress`` 走变胞重跑，本参考流程不约化）。

    Args
        forces: (natom, 3) float，``abk.scf.forces.calc_forces`` 的总力（Hartree/Bohr）。
        cell: (3, 3) float，行是 ``a_i``（Bohr，与 ``calc_symmetry_ops`` 同一张胞）。
        positions: (natom, 3) float，**笛卡尔**坐标（Bohr）。
        symmetry_ops: :func:`calc_symmetry_ops` 的输出（用 ``rotations`` / ``translations``，
            以及探测容差 ``symprec``；时间反演作用在力上是恒等，不参与）。
        tol: 原子置换的匹配容差（长度同 ``cell``）。``None``（默认）取 ``10 · symprec``：
            操作本就是"在 symprec 内"被探测出来的，同一容差量级即可，不需要第二个可调参数。

    Returns
        (natom, 3) float：投影后的力（群不变；``Σ_a F_a`` 与输入的守恒性一致——输入总和为 0
        时输出也严格为 0，因为 ``Σ_a M_g^T F_{g(a)}`` 只是把总和的项重排并整体旋转）。

    Raises
        ValueError: 形状不匹配、``positions`` 原子数与 ``forces`` 不同、``symmetry_ops`` 为空、
            或操作不能把原子集合映到自身（几何与操作不一致）。
    """
    cartesian_forces = np.asarray(forces, dtype=np.float64)
    if cartesian_forces.ndim != 2 or cartesian_forces.shape[1] != 3:
        raise ValueError(f"forces must be (natom, 3), got {cartesian_forces.shape}")
    lattice = np.asarray(cell, dtype=np.float64)
    if lattice.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {lattice.shape}")
    cartesian_positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    natom = cartesian_positions.shape[0]
    if cartesian_forces.shape[0] != natom:
        raise ValueError(
            f"forces has {cartesian_forces.shape[0]} atoms but positions has {natom}"
        )
    rotations = np.asarray(symmetry_ops["rotations"], dtype=np.int64)
    translations = np.asarray(symmetry_ops["translations"], dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations must be (nops, 3, 3), got {rotations.shape}")
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError(f"translations must be (nops, 3), got {translations.shape}")
    if rotations.shape[0] == 0:
        raise ValueError("no symmetry operations: the group average is undefined")
    if tol is None:
        # 兜底 1e-4：直接手搓 symmetry_ops（不经 calc_symmetry_ops）时没有 symprec 可继承。
        tol = 10.0 * float(symmetry_ops.get("symprec", 1e-5))

    fractional = cartesian_positions @ np.linalg.inv(lattice)
    accumulated = np.zeros_like(cartesian_forces)
    for rotation, translation in zip(rotations, translations):
        cartesian_rotation = _calc_cartesian_rotation(lattice, rotation)
        image = _calc_atom_permutation(
            fractional, lattice, rotation, translation, tol
        )
        # 行向量写法：(M^T F)^T = F^T M，故"旋转 F_{g(a)}"= F_{g(a)} @ M。
        accumulated += cartesian_forces[image] @ cartesian_rotation
    return accumulated / float(rotations.shape[0])
