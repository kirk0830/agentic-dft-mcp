"""通用 ⟨G|f⟩ 原子中心函数平面波投影核（Python 参考/oracle，ADR-0052 D2/D3/D4）。

单物种径向函数族 × 实球谐 × 逐原子结构因子相位：沿仓库 e^{−iG·r} FFT 约定，

    coeff[G, (l,ζ,m,a)] = 4π·(−i)^l · y_lm(Ĝ+k) · F_{lζ}(|G+k|) · e^{−i(G+k)·τ_a}
    F_{lζ}(q) = calc_radial_bessel_transform(radial·r·rab, r, l, q)

``radial`` 是 UPF 的 ``r·f(r)`` 文件原样（r× 约定不换算）；被积函数含**两个 r**
（表自带一个、测度再带一个），与 ``kb.py`` 完全同契约。**列序（钉死）**：
通道按 ``(l, ζ)`` 升序 → ``m=−l..+l`` 升序 → atom 升序；
``ncol = Σ_channels (2l+1)·natom``。``G+k=0`` 的 l≥1 系数置零、l=0 正常。

每通道 F 表只算一次（全 m/全原子共享），``chunk`` 分块禁物化 (ng,nmesh)。
多物种拼接不在本卡（25c staging 层做 species-major hstack）。本模块是 C++/MCP
实现的对拍基准，不消费它、不改 kb.py。
"""

from __future__ import annotations

import numpy as np

from .bessel import calc_radial_bessel_transform
from .spherical_harmonic import calc_real_spherical_harmonic


def calc_gf_projection(
    channels: list[dict],
    atom_positions: np.ndarray,
    gk_cart: np.ndarray,
    mesh_r: np.ndarray,
    mesh_rab: np.ndarray,
) -> np.ndarray:
    """单物种 ⟨G+k|f⟩ 投影系数（列序见模块 docstring）。

    Args
        channels: list[dict]，每项 ``radial``=(nmesh,) ``r·f(r)`` 文件原样、
            ``angular_momentum``=l、``zeta_index``=ζ（同 l 内编号）；按 (l,ζ) 排序后铺列。
        atom_positions: (natom, 3) 离子坐标（Bohr），本物种所有原子共享径向函数族。
        gk_cart: (ng, 3) ``G+k``（Bohr⁻¹），投影自变量（**不是** G）。
        mesh_r / mesh_rab: (nmesh,) UPF 径向网格与积分权重（Bohr，原样不插值）。

    Returns
        (ng, ncol) complex128，``ncol = Σ_channels (2l+1)·natom``。

    Raises
        ValueError: 输入形状不符、径向长度与网格不符、通道缺键或 l/ζ 非法。
    """
    vectors = np.asarray(gk_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"gk_cart must be (ng, 3), got {vectors.shape}")
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    radial_grid = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    if radial_grid.shape != weights.shape:
        raise ValueError(
            f"mesh_r shape {radial_grid.shape} != mesh_rab shape {weights.shape}"
        )

    ordered = _sorted_channels(channels)
    norms = np.linalg.norm(vectors, axis=1)
    # G+k=0 的取向无定义；给零向量避免 0/0（l≥1 列随后显式置零，l=0 各向同性不受影响）。
    safe_norm = np.where(norms > 0.0, norms, 1.0)
    unit_vectors = vectors / safe_norm[:, None]
    atom_phases = [np.exp(-1j * (vectors @ position)) for position in positions]

    columns: list[np.ndarray] = []
    for angular_momentum, zeta_index, radial in ordered:
        integrand = radial * radial_grid * weights  # 两个 r：表自带一个 + 测度一个
        radial_fourier = calc_radial_bessel_transform(
            integrand, radial_grid, angular_momentum, norms
        )
        prefactor = 4.0 * np.pi * (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            harmonic = calc_real_spherical_harmonic(
                angular_momentum, magnetic, unit_vectors
            )
            channel = prefactor * harmonic * radial_fourier
            if angular_momentum > 0:
                channel = np.where(norms > 0.0, channel, 0.0)
            for atom_phase in atom_phases:
                columns.append(channel * atom_phase)
    if not columns:
        return np.zeros((vectors.shape[0], 0), dtype=np.complex128)
    return np.column_stack(columns)


def _sorted_channels(channels: list[dict]) -> list[tuple[int, int, np.ndarray]]:
    """校验并排序通道为 ``(l, ζ, radial)``（按 (l,ζ) 升序，radial 为 float64）。"""
    parsed: list[tuple[int, int, np.ndarray]] = []
    for channel in channels:
        angular_momentum = int(channel["angular_momentum"])
        zeta_index = int(channel["zeta_index"])
        if angular_momentum < 0 or zeta_index < 0:
            raise ValueError(
                f"angular_momentum and zeta_index must be >=0, got "
                f"({angular_momentum}, {zeta_index})"
            )
        radial = np.asarray(channel["radial"], dtype=np.float64)
        parsed.append((angular_momentum, zeta_index, radial))
    return sorted(parsed, key=lambda item: (item[0], item[1]))
