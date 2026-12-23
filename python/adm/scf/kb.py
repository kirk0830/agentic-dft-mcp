"""Kleinman-Bylander 非局域赝势算符（numpy 参考实现，ADR-0017 step2/3）。

模块名 ``kb``（Kleinman-Bylander）：``nonlocal`` 是 Python 关键字，不能作模块名；语义目录
对应设计文档的 ``src/pp/kb``。

消费 ``adm.io.read_upf`` 的输出：``nonlocal.beta[i].radial`` 是文件里的 ``r·β(r)``（r× 约定，
不换算），``nonlocal.dij`` 是 **Hartree**（I/O 边界已由 Ry /2）。

公式（docs/design/upf-parser.md §10.2）：

    V_NL = Σ_{ij} D_ij Σ_m |β_i Y_{l_i m}⟩ ⟨β_i Y_{l_i m}|
    β 的 FT:  β̃(q) = 4π (-i)^l Y_lm(q̂) ∫ r²·β(r)·j_l(qr) dr
              ∫ r²β j_l dr = Σ_k (r·β)_k · j_l(q·r_k) · r_k · rab_k   # 表含一个 r
    ⟨G|β⟩ = (1/√volume) e^{-iG·R} β̃(G)，  ⟨β|G'⟩ = (1/√volume) e^{iG'·R} (-1)^l β̃(G')

因此多原子（``natom`` 个、同一赝势）的矩阵元是**逐原子**求和::

    ⟨G|V_NL|G'⟩ = (1/Ω) Σ_ij D_ij β̃_i(G) β̃_j*(G') S(G−G')
    S(G−G') = Σ_a e^{−i(G−G')·R_a}          # 相位差矢，**不是** S(G)S*(G')

实现等价于显式逐原子：``side = β̃·e^{−iG·R_a}``，``Σ_a outer(side, conj(side))``。写成
``β̃(G)S(G)·[β̃(G')S(G')]^*``（= ``S(G)S*(G')``）会多出 ``a≠b`` 的跨原子干涉项，并把 ``natom``
个独立投影子坍缩成同一方向（秩从 ``natom·Σ_l(2l+1)`` 掉到 ``Σ_l(2l+1)``）；单原子
（``R = 0``、``S ≡ 1``）时两式等价，故只有 ``natom ≥ 2`` 才能暴露差异。

对 ``m`` 显式求和（不做对称性约化）：l=1 的 3 个实球谐分量都进算符，因此 ``number_of_proj = 2``
的 Si 赝势展开成 4 个通道（``natom = 2`` 时算符秩 = 8）。``D`` 只在同 ``(l, m)`` 通道间耦合。

**核单-κ 形**：本函数只接受一套 β/D（所有原子共享同一赝势）；多物种由驱动层逐物种调用、
按物种-major 累加（已交付，ADR-0033 决策3；``nspecies==1`` 由构造逐位退化）。
"""

from __future__ import annotations

import numpy as np

from .bessel import calc_radial_bessel_transform


def _real_spherical_harmonic(angular_momentum, magnetic, unit_vectors):
    """实球谐 ``Y_lm(r̂)``（正交归一，``∫Y²dΩ = 1``），只覆盖 l = 0, 1。

    l=1 取 ``(m=-1, 0, 1) = (y, z, x)``：完整 m 求和在立方对称下与具体基选取无关。
    """
    if angular_momentum == 0 and magnetic == 0:
        return np.full(unit_vectors.shape[0], 1.0 / np.sqrt(4.0 * np.pi))
    if angular_momentum == 1 and magnetic in (-1, 0, 1):
        component = {-1: 1, 0: 2, 1: 0}[magnetic]
        return np.sqrt(3.0 / (4.0 * np.pi)) * unit_vectors[:, component]
    raise NotImplementedError(
        f"real spherical harmonic not implemented for l={angular_momentum}, m={magnetic}"
    )


def calc_kb_operator(betas, dij, atom_positions, g_cart, mesh_r, mesh_rab, volume):
    """在给定平面波球内构造 ``V_NL`` 的矩阵（Hartree）。

    Args
        betas: ``read_upf(...)["nonlocal"]["beta"]``（每项含 ``radial`` = r·β(r)、
            ``angular_momentum``；列表顺序与 ``dij`` 一致）。
        dij: ``read_upf(...)["nonlocal"]["dij"]``，(number_of_proj, number_of_proj) Hartree。
        atom_positions: (natom, 3) 离子坐标（Bohr）；所有原子共用本赝势。
        g_cart: (ng, 3) 球内倒格矢（Bohr⁻¹）。
        mesh_r / mesh_rab: (nmesh,) 赝势径向网格与积分权重（Bohr）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (ng, ng) complex128 的 ``H_nl[i, j] = ⟨G_i|V_NL|G_j⟩``（厄米）。

    能量由调用方按 ``E_nl = Σ_band f·ψ† H_nl ψ`` 取，与 ``H_nl`` 严格一致（不重算投影重叠）。
    """
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"g_cart must be (ng, 3), got {vectors.shape}")
    if dij is None:
        raise ValueError("dij is None: nonlocal projectors need PP_DIJ")
    coupling = np.asarray(dij, dtype=np.float64)
    number_of_proj = len(betas)
    if coupling.shape != (number_of_proj, number_of_proj):
        raise ValueError(f"dij shape {coupling.shape} does not match {number_of_proj} projectors")

    radial = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    g_norm = np.linalg.norm(vectors, axis=1)
    # G = 0 的取向无定义；该类分量对 l ≥ 1 的 FT 恒为 0，给零向量避免 0/0。
    safe_norm = np.where(g_norm > 0.0, g_norm, 1.0)
    unit_vectors = vectors / safe_norm[:, None]
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    if positions.shape[0] == 0:
        raise ValueError("atom_positions is empty: V_NL needs at least one atom")
    # 每个原子的相位 e^{-iG·R_a}：结构因子必须以**差矢** G-G' 的形式进入（见模块 docstring），
    # 逐原子显式求和即可让 Σ_a e^{-iG·R_a}e^{+iG'·R_a} = S(G-G') 自动成立。
    atom_phases = [np.exp(-1j * (vectors @ position)) for position in positions]

    angular_momenta = [int(data["angular_momentum"]) for data in betas]
    # ∫ r²β(r) j_l(qr) dr —— 表里已含一个 r，测度再带一个 r（r× 约定）
    radial_fourier = []
    for data, angular_momentum in zip(betas, angular_momenta):
        table = np.asarray(data["radial"], dtype=np.float64)
        if table.shape != radial.shape:
            raise ValueError(f"beta radial length {table.shape} != mesh {radial.shape}")
        radial_fourier.append(
            calc_radial_bessel_transform(
                table * radial * weights, radial, angular_momentum, g_norm
            )
        )

    operator = np.zeros((vectors.shape[0], vectors.shape[0]), dtype=np.complex128)
    for angular_momentum in sorted(set(angular_momenta)):
        projectors = [i for i, value in enumerate(angular_momenta) if value == angular_momentum]
        phase = (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            harmonic = _real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            channel_fourier = {}
            for projector in projectors:
                fourier = 4.0 * np.pi * phase * harmonic * radial_fourier[projector]
                if angular_momentum > 0:  # G = 0 处 j_l(0) = 0，取向无意义
                    fourier = np.where(g_norm > 0.0, fourier, 0.0)
                channel_fourier[projector] = fourier
            for atom_phase in atom_phases:
                # ⟨β|G'⟩ = (-1)^l β̃(G') e^{+iG'·R} 恒等于 conj(β̃(G')e^{-iG'·R})（β̃ 的 (-i)^l
                # 与 conj 给出的 (+i)^l 正好差 (-1)^l），故 ket 侧就是 bra 侧的复共轭：
                # Σ_a outer(side, conj(side)) 逐原子累加即得 S(G-G') = Σ_a e^{-i(G-G')·R_a}。
                sides = {
                    projector: channel_fourier[projector] * atom_phase
                    for projector in projectors
                }
                for row in projectors:
                    for column in projectors:
                        if coupling[row, column] == 0.0:
                            continue
                        operator += coupling[row, column] * np.outer(
                            sides[row], np.conj(sides[column])
                        )
    return operator / volume
