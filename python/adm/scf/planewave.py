"""平面波枚举、实↔倒空间 FFT、动能算符（numpy 参考实现，ADR-0017 step2/3）。

本模块是 SCF 流程的**参考实现**：直白 numpy、无并行、无 CUDA、可独立测试。约定全模块一致
（内部单位 Hartree / Bohr，RULES §5）：

- ``cell`` 的行是实空间晶格矢量 ``a_i``（Bohr），体积 ``volume = |det cell|``；
  倒格矢 ``G = h1 b1 + h2 b2 + h3 b3``，``b_i·a_j = 2π δ_ij``（故 ``reciprocal`` 的行是 ``b_i``）。
- 波函数 ``ψ(r) = (1/√volume) Σ_G ψ_G e^{iG·r}``，归一化 ``Σ_G |ψ_G|² = 1``。
- 密度 ``ρ(G) = (1/volume) ∫ρ(r) e^{-iG·r} dr``；故 Hartree 势 ``vh(G) = 4π ρ(G)/|G|²``
  （见 :func:`adm.scf.potential.calc_vhartree`）。
- 离散 FFT 的归一化因子**只**出现在 :func:`fft_grid_to_g` / :func:`fft_g_to_grid` 两处，且二者
  互为逆（round-trip 恒等）：``field_G = fftn(field_r)/npt``、``field_r = npt·ifftn(field_G)``。

G 空间数组是**实空间网格上的完整 FFT 网格**（形状 ``grid_shape``，C 序展平），球外分量恒为 0；
只有球内分量构成变分基（``sphere_index``），因此对角化规模由 ``ng`` 而非 ``npt`` 决定。

k 点（ADR-0008 全 MP，wave-2/14）：:func:`enumerate_planewaves` 只建 **Γ 球与 FFT 网格**
（网格与 k 无关，密度/势的 G 差矢都在它上面索引）；每个 k 的球由
:func:`enumerate_planewaves_at_k` 在同一网格上按 ``|G+k|²/2 ≤ cutoff`` 重新选取，故 ``ng`` 随
``k`` 变，``kmesh = (1,1,1)`` 时逐位退回 Γ 球。
"""

from __future__ import annotations

import numpy as np


def enumerate_planewaves(cell, cutoff_hartree):
    """枚举 Gamma 点的平面波球与配套 FFT 网格。

    Args
        cell: (3, 3) float，行是实空间晶格矢量（Bohr）。
        cutoff_hartree: 动能截断（**Hartree**，即 ``|G|²/2 ≤ cutoff_hartree``）。

    Returns
        dict，键：

        - ``cell`` / ``volume`` / ``reciprocal``：晶胞、体积、倒格矢（行 ``b_i``，Bohr⁻¹）。
        - ``grid_shape``：FFT 网格各轴点数（奇数；抗混叠的 padded 网格，见下文）。
        - ``npt`` / ``ng``：网格点数 / 球内平面波数。
        - ``integer_triples``：(npt, 3) int，各网格点的 ``(h1, h2, h3)``。
        - ``g_cart`` / ``g2`` / ``kinetic``：(npt,) 的 ``G``、``|G|²``、``|G|²/2``（Hartree）。
        - ``inside``：(npt,) bool，球内掩码（球外分量必须保持为 0）。
        - ``sphere_index``：(ng,) int，球内分量在展平网格中的下标。
        - ``sphere_triples``：(ng, 3) int，球内分量的整数三元组。

    网格点数取 ``2·h_grid+1`` 且 ``h_grid = 2·hmax``，``hmax_i = ceil(Gmax·|a_i|/(2π))``。这个
    **加倍的（padded）网格**是抗混叠的必要条件：球内任意两点的差 ``G_i - G_j`` 可达 ``2Gmax``，
    只有网格能表示到 ``2Gmax`` 时，``V(G_i - G_j)`` 才不含混叠（否则矩阵元被折叠到低频，
    破坏晶体对称性、退化并让 SCF 不收敛）。球在 ``-G`` 下封闭，故密度等实场可无失真往返 FFT。
    """
    cell_rows = np.asarray(cell, dtype=np.float64)
    if cell_rows.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got shape {cell_rows.shape}")
    volume = float(abs(np.linalg.det(cell_rows)))
    if volume <= 0.0:
        raise ValueError("cell is degenerate (zero volume)")
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell_rows).T

    g_max = np.sqrt(2.0 * cutoff_hartree)
    half = np.ceil(g_max * np.linalg.norm(cell_rows, axis=1) / (2.0 * np.pi)).astype(int)
    grid_shape = tuple(int(4 * count + 1) for count in half)

    # 整数三元组必须按 FFT 的频率序（0, 1, …, hmax, -hmax, …, -1）排列，这样展平下标才与
    # np.fft 的输出/输入位置一致（否则负 G 会错位，矩阵元与 FFT 约定不自洽）。
    axes = [np.rint(np.fft.fftfreq(count) * count).astype(int) for count in grid_shape]
    triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    g_cart = triples @ reciprocal
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    kinetic = 0.5 * g2
    # 浮点容差：恰在球面的分量不应因舍入被丢掉。
    inside = kinetic <= cutoff_hartree * (1.0 + 1e-12)
    sphere_index = np.flatnonzero(inside)

    return {
        "cell": cell_rows,
        "volume": volume,
        "reciprocal": reciprocal,
        "grid_shape": grid_shape,
        "npt": int(triples.shape[0]),
        "ng": int(sphere_index.size),
        "integer_triples": triples,
        "g_cart": g_cart,
        "g2": g2,
        "kinetic": kinetic,
        "inside": inside,
        "sphere_index": sphere_index,
        "sphere_triples": triples[sphere_index],
    }


def enumerate_planewaves_at_k(integer_triples, g_cart, cutoff_hartree, kpoint):
    """给定 k 点，选出 ``|G + k|²/2 ≤ cutoff`` 的平面波球（与 Γ 球同一套做法）。

    球的选择在**完整 FFT 网格**上做（``g_cart`` 是 :func:`enumerate_planewaves` 给出的整网格
    倒格矢，按 FFT 频率序展平），故返回的 ``sphere_index`` 直接就是展平网格下标，与
    ``pws["sphere_index"]`` 同一索引空间；两者仅在 ``k = 0`` 时逐位相同。

    ``k ≠ 0`` 时球**不再**对 ``G → −G`` 封闭（波函数是复数，无需该性质；密度的实性由
    ``Σ_k w_k`` 与 ``−k`` 点配对保证，见 :func:`adm.scf.kpoints.enumerate_kpoints`）。

    Args
        integer_triples: (npt, 3) int，``pws["integer_triples"]``（FFT 频率序）。
        g_cart: (npt, 3)，``pws["g_cart"]``（Bohr⁻¹）。
        cutoff_hartree: 动能截断（**Hartree**）。
        kpoint: (3,) 笛卡尔波矢（Bohr⁻¹）；``k = 0`` 复现 Γ 球。

    Returns
        dict，键：``kpoint`` / ``ng`` / ``sphere_index`` / ``sphere_triples`` /
        ``gk_cart``（球内 ``G + k``，**KB 投影子的自变量**）/ ``gk2`` / ``kinetic``。

    Raises
        ValueError: 球为空，或球触到 FFT 网格边界（说明网格撑不住该 k 的基组，会把基组
            悄悄截断——宁可报错也不返回被裁剪的球）。
    """
    triples = np.asarray(integer_triples)
    vectors = np.asarray(g_cart, dtype=np.float64)
    k_vector = np.asarray(kpoint, dtype=np.float64).reshape(3)
    shifted = vectors + k_vector
    gk2 = np.einsum("ij,ij->i", shifted, shifted)
    kinetic = 0.5 * gk2
    # 浮点容差：恰在球面的分量不应因舍入被丢掉（与 Γ 球同一判据）。
    inside = kinetic <= float(cutoff_hartree) * (1.0 + 1e-12)
    sphere_index = np.flatnonzero(inside)
    if sphere_index.size == 0:
        raise ValueError(f"empty plane-wave sphere at k={k_vector.tolist()} (cutoff too small)")
    # 网格裁剪保护：网格最大频率索引是 abs(triples).max(axis=0)；球若触边说明 |G+k| 超出
    # 网格能表示的范围，基组被静默截断，必须报错而不是给出错答案。
    bound = np.abs(triples).max(axis=0)
    if np.any(np.abs(triples[sphere_index]).max(axis=0) >= bound):
        raise ValueError(
            f"plane-wave sphere at k={k_vector.tolist()} touches the FFT grid boundary "
            f"{bound.tolist()}: the padded grid is too small for this k point"
        )
    return {
        "kpoint": k_vector,
        "ng": int(sphere_index.size),
        "sphere_index": sphere_index,
        "sphere_triples": triples[sphere_index],
        "gk_cart": shifted[sphere_index],
        "gk2": gk2[sphere_index],
        "kinetic": kinetic[sphere_index],
    }


def fft_grid_to_g(field_grid, grid_shape):
    """实空间网格场 -> 倒空间系数，``field_G = fftn(field_r)/npt``。

    Args
        field_grid: 展平网格数组，末维长度 = ``prod(grid_shape)``；可为 (nbands, npt) 批量。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。

    Returns
        与 ``field_grid`` 同形状的复数数组，归一化使 ``ρ_G`` 与连续傅里叶系数一致
        （``ρ(G) = (1/volume)∫ρ(r)e^{-iG·r}dr``）。
    """
    values = np.asarray(field_grid)
    shape = values.shape[: values.ndim - 1] + tuple(grid_shape)
    axes = tuple(range(values.ndim - 1, values.ndim - 1 + len(grid_shape)))
    npt = float(np.prod(grid_shape))
    return np.fft.fftn(values.reshape(shape), axes=axes).reshape(values.shape) / npt


def fft_g_to_grid(field_g, grid_shape):
    """倒空间系数 -> 实空间网格场，``field_r = Σ_G field_G e^{iG·r} = npt·ifftn(field_G)``。

    :func:`fft_grid_to_g` 的逆（无 ``1/√volume``：那是波函数归一化，由调用方处理）。
    """
    values = np.asarray(field_g)
    shape = values.shape[: values.ndim - 1] + tuple(grid_shape)
    axes = tuple(range(values.ndim - 1, values.ndim - 1 + len(grid_shape)))
    npt = float(np.prod(grid_shape))
    return np.fft.ifftn(values.reshape(shape), axes=axes).reshape(values.shape) * npt


def calc_kinetic(wfc_g, kinetic):
    """动能算符作用：在 G 表象中 ``-∇²/2`` 是对角的 ``|G|²/2``（Hartree）。

    Args
        wfc_g: 波函数/场在展平 FFT 网格上的系数，(nbands, npt) 或 (npt,)。
        kinetic: ``enumerate_planewaves(...)["kinetic"]``，(npt,)。

    Returns
        ``kinetic * wfc_g``（同形状）。球外分量的动能不能截断，调用方须保证其为 0。
    """
    return np.asarray(kinetic) * np.asarray(wfc_g)


def _check_flat_grid(field, vectors, grid_shape):
    """展开实空间场并校验 ``g_cart`` 形状（谱求导的两个公共前置条件）。"""
    values = np.asarray(field, dtype=np.float64)
    npt = int(np.prod(grid_shape))
    if values.shape[-1] != npt:
        raise ValueError(f"field length {values.shape[-1]} does not match grid {tuple(grid_shape)}")
    cart = np.asarray(vectors, dtype=np.float64)
    if cart.shape != (npt, 3):
        raise ValueError(f"g_cart must be ({npt}, 3), got {cart.shape}")
    return values, cart


def calc_grid_gradient(field_grid, g_cart, grid_shape):
    """实空间网格场的谱梯度 ``∇f(r) = Σ_G iG·f(G)·e^{iG·r}``（三笛卡尔分量）。

    复用的算子就是 :func:`fft_grid_to_g` / :func:`fft_g_to_grid` 这一对逆变换，故离散梯度
    与 FFT 约定自洽：``f(G) = (1/npt)Σ_r f(r)e^{-iG·r}`` ⇒ ``iG·f(G)`` 的逆变换恰是 ``∂_a f``。
    对实场输出取实部（虚部是另一分量的舍入伴侣，``f(-G) = f(G)*`` 保证其为 0 到舍入）。

    Args
        field_grid: 实空间场，末维长 = ``prod(grid_shape)``（(npt,) 或批量为 (..., npt)）。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹，FFT 频率序，``enumerate_planewaves(...)["g_cart"]``）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(..., npt, 3)`` float64：分量维在最后。

    Raises
        ValueError: 场的末维与网格不符，或 ``g_cart`` 不是 (npt, 3)。
    """
    values, cart = _check_flat_grid(field_grid, g_cart, grid_shape)
    spectrum = fft_grid_to_g(values, grid_shape)
    return np.stack(
        [fft_g_to_grid(1j * cart[:, a] * spectrum, grid_shape).real for a in range(3)], axis=-1
    )


def calc_grid_divergence(field_cart, g_cart, grid_shape):
    """实空间矢量场的谱散度 ``∇·A(r) = Σ_a ∂_a A_a``（``A`` 三笛卡尔分量给在末维）。

    与 :func:`calc_grid_gradient` 同一算子（``IFFT(iG·FFT(·))``）；它是**同一离散算子**的
    逐分量求和，故与 ``-∇·(2·vsigma·∇ρ)`` 的隐式泛函导数一致（见
    :func:`adm.scf.potential.calc_exc_vxc_gga_libxc` 与 FD 硬门测试）。

    Args
        field_cart: 实空间矢量场，末维 3（(npt, 3)），其前可带批量维（如 (3, npt) 的 3 分量
            分批布局同样合法，只要末两维是 ``(3, npt)``）。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹，FFT 频率序）。
        grid_shape: FFT 网格各轴点数。

    Returns
        与 ``field_cart`` 去掉末维同形（float64）。

    Raises
        ValueError: 末维不是 3，或场/``g_cart`` 形状不符。
    """
    values = np.asarray(field_cart, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError(f"field_cart last dimension must be 3, got {values.shape}")
    components = np.moveaxis(values, -1, 0)  # (3, ..., npt)：逐分量沿末维
    flat, cart = _check_flat_grid(components, g_cart, grid_shape)
    spectrum = fft_grid_to_g(flat, grid_shape)
    summed = np.einsum("a...i,ia->...i", spectrum, cart)  # Σ_a A_a(G)·iG_a（iG 含在 cart 的 i 里）
    return fft_g_to_grid(1j * summed, grid_shape).real
