"""W6-4（ADR-0085 A3.5.1）非内置原子中心算子仿写门：共享夹具、解析参考与积木装配。

**选定的非内置算符**（既非内置 ``vloc`` 也非内置 ``vkb``）：「高斯掩码原子中心投影-二次型短程项 +
Yukawa 形式因子长程项」``O_custom``。定义（原子 ``a``，点集 ``{p}``，求积权 ``w_p``）：

- 点集与基：``r_p`` 固定锚点（两原子各 4³ 立方点云，``|u_p| ≤ r_c``），
  ``χ_{a,c}(r_p) = f_c(|r_p − R_a|)·Y_00``，``f_c(r) = e^{−α_c r²}·(1 − (r/r_c)²)³``（``r ≤ r_c``，
  否则严格 0），``c ∈ {0, 1}``。
- 投影：``A_{n, 2a+c} = Σ_p w_p χ_{a,c}(r_p)·ψ_n(r_p)``（``ψ_p = Wψ`` 由 G-A 给出）。
- 短程能量与力（G-C）：``E_sr = c_sr·Σ_n f_n Re(A_n† D A_n)``，``D = blockdiag(D_0, D_1)`` 实对称
  2×2 块，``c_sr = 1/Ω``；``F_sr = −∂E_sr/∂R_a = c_f·Re Σ_n f_n Σ_{j∈a} conj((DA)_{n,j})·u_{n,j}``，
  其中 ``u_{n,j,α} = ∂A_{n,j}/∂R_{a(j),α}``（链式法则 ``∂/∂R_a = −∇_r``），``c_f = −2 c_sr``。
- 长程能量与力（G-D）：``E_lr = c_lr·Ω·Re Σ_G conj(ρ_bg(G))·ĝ(G)·Σ_a e^{−iG·R_a}``，
  ``ĝ(G) = 4π/(|G|² + κ²)``、``ρ_bg(G) = e^{−|G|²/(4β)}``，``c_lr = 0.25/Ω``；``F_lr = −∂E_lr/∂R_a``。
  **实测符号口径（机制 C 上报项）**：``field_form_factor_force`` 返回的力是
  ``−∂(+norm·E_can)/∂R``（``E_can = Ω Re Σ conj(field)·form·Σ e^{−iGR}``），而它返回的能量是
  ``−norm·Ω Re Σ ...``（即 ``−norm·E_can``）——工具实际满足 ``F_tool = +∂E_tool/∂R``，与工具
  docstring 的 ``F = −∂E/∂R`` 差一个整体负号。本测试取 ``normalization = +c_lr``，把自定义算符的
  长程能定义为 ``E_lr = −E_tool = c_lr·E_can``、长程力定义为 ``F_lr = F_tool``，二者严格
  ``F_lr = −∂E_lr/∂R`` 配对并可 FD 对拍（不修改生产代码，差异已回传编排者裁决）。

会话建立与全部数值调用只经公开入口：``adm.mcp.default_registry`` / ``adm.mcp.get_session`` /
``adm.mcp._tools_*`` 的 ``@wired`` 工具函数；零 ``adm.session._*`` 私有导入、零 ``session._impl``。
"""

from __future__ import annotations


import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np


from adm.mcp import default_registry, get_session  # noqa: E402
from adm.mcp._tools_generic_ops import (  # noqa: E402
    field_form_factor_force,
    quadratic_form_contract,
    quadratic_form_value,
)
from adm.mcp._tools_grid import integrate_boxes  # noqa: E402
from adm.mcp._tools_point_stencil import (  # noqa: E402
    build_point_stencil,
    point_stencil_tables,
    radial_basis_table,
    stencil_gather_points,
    stencil_scatter_points,
)
from adm.session import wave_rows  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
CELL = np.diag([6.0, 6.0, 6.0])
CUTOFF = 3.0
K_CART = np.zeros((1, 3), dtype=np.float64)
VOLUME = float(np.linalg.det(CELL))
RC = 2.2
ALPHA = (0.35, 1.10)
NODE_MAX = 3.2
NODE_COUNT = 641
POSITIONS = np.array([[2.2, 2.6, 3.0], [3.7, 3.3, 2.9]], dtype=np.float64)
NATOM = 2
NBAND = 3
BAND_WEIGHTS = np.array([2.0, 1.3, 0.4], dtype=np.float64)
D_BLOCKS = (
    np.array([[0.90, -0.35], [-0.35, 0.55]], dtype=np.float64),
    np.array([[-0.60, 0.42], [0.42, -0.80]], dtype=np.float64),
)
BLOCK_OFFSETS = np.array([0, 2, 4], dtype=np.int64)
ATOM_OF_COLUMN = np.array([0, 0, 1, 1], dtype=np.int32)
NORMALIZATION_SR = 1.0 / VOLUME
FORCE_NORMALIZATION_SR = -2.0 * NORMALIZATION_SR
LONG_KAPPA = 1.2
LONG_BETA = 1.5
NORMALIZATION_LR = 0.25 / VOLUME
POINT_CUBE = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64)
#: 第二组参数（证明不是只对某组内置/固定参数硬编码）：更小截断 + 不同 α + 不同 D 块与带权。
RC_ALT = 1.9
ALPHA_ALT = (0.60, 0.25)
D_BLOCKS_ALT = (
    np.array([[0.40, 0.55], [0.55, -0.30]], dtype=np.float64),
    np.array([[1.10, -0.20], [-0.20, 0.65]], dtype=np.float64),
)
BAND_WEIGHTS_ALT = np.array([1.1, 0.7, 1.9], dtype=np.float64)


# --------------------------------------------------------------------------- 几何与解析函数


def point_cloud(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每原子一个 4³ 立方点云（``|u| ≤ RC``）；返回 ``(points, atom_of_point, weights)``。"""
    offsets = np.stack(
        np.meshgrid(POINT_CUBE, POINT_CUBE, POINT_CUBE, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    assert float(np.min(np.linalg.norm(offsets, axis=1))) >= 0.3
    points = np.concatenate([offsets + positions[atom] for atom in range(NATOM)], axis=0)
    atom_of_point = np.repeat(np.arange(NATOM, dtype=np.int64), offsets.shape[0])
    weights = np.full(
        points.shape[0], (4.0 * np.pi / 3.0) * RC**3 / float(NATOM * offsets.shape[0])
    )
    return points, atom_of_point, weights


def radial_table(nodes: np.ndarray, angles: tuple[float, float], cutoff: float) -> np.ndarray:
    """G-B 输入（纯数据）：``(2, nnodes)`` 逐通道径向值；``r ≥ cutoff`` 严格 0。"""
    radius = np.asarray(nodes, dtype=np.float64)
    inside = radius <= cutoff
    scaled = np.clip(radius / cutoff, 0.0, 1.0)
    mask = (1.0 - scaled * scaled) ** 3
    return np.stack(
        [np.where(inside, np.exp(-angle * radius * radius) * mask, 0.0) for angle in angles], axis=0
    )


def radial_analytic(
    radius: np.ndarray, angles: tuple[float, float], cutoff: float
) -> tuple[np.ndarray, np.ndarray]:
    """独立解析 ``f_c(r)`` 与 ``df_c/dr``（(2, n)；``r ≥ cutoff`` 严格 0）。"""
    radius = np.asarray(radius, dtype=np.float64)
    inside = radius <= cutoff
    scaled = radius * radius / (cutoff * cutoff)
    unit = 1.0 - scaled
    values = []
    slopes = []
    for angle in angles:
        gaussian = np.exp(-angle * radius * radius)
        values.append(np.where(inside, gaussian * unit**3, 0.0))
        slopes.append(
            np.where(
                inside,
                gaussian * (-2.0 * angle * radius * unit**3 - 6.0 * radius * unit**2 / cutoff**2),
                0.0,
            )
        )
    return np.stack(values, axis=0), np.stack(slopes, axis=0)


def angular_y00() -> float:
    return 1.0 / np.sqrt(4.0 * np.pi)


def reciprocal_matrix() -> np.ndarray:
    """倒格基矢 ``B = 2π (A⁻¹)ᵀ``（``a_i · b_j = 2πδ_ij``）。"""
    return 2.0 * np.pi * np.linalg.inv(CELL).T


def g_cart_grid(shape: tuple[int, int, int]) -> np.ndarray:
    """C-order FFT 网格的 ``G`` 矢量 ``(npt, 3)``（Miller 三元组取 FFT 有符号约定）。"""
    axes = []
    for size in shape:
        index = np.arange(int(size))
        half = int(size) // 2
        axes.append(np.where(index <= half, index, index - int(size)))
    triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.ascontiguousarray(triples.astype(np.float64) @ reciprocal_matrix(), dtype=np.float64)


def long_range_fields(g_cart: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """独立解析 ``ρ_bg(G) = e^{−|G|²/(4β)}`` 与 ``ĝ(G) = 4π/(|G|² + κ²)``。"""
    squared = np.einsum("ij,ij->i", g_cart, g_cart)
    field = np.exp(-squared / (4.0 * LONG_BETA)).astype(np.complex128)
    form = (4.0 * np.pi / (squared + LONG_KAPPA**2)).astype(np.complex128)
    return field, form


def dense_blocks(blocks: tuple[np.ndarray, ...], offsets: np.ndarray) -> np.ndarray:
    """逐块平铺 → 稠密对称 ``D``（纯参考用）。"""
    rank = int(offsets[-1])
    dense = np.zeros((rank, rank), dtype=np.float64)
    for atom, block in enumerate(blocks):
        left, right = int(offsets[atom]), int(offsets[atom + 1])
        dense[left:right, left:right] = block
    return dense


# --------------------------------------------------------------------------- 独立参考（纯 numpy）


def reference_projection(
    points: np.ndarray,
    positions: np.ndarray,
    weights: np.ndarray,
    psi_points: np.ndarray,
    *,
    angles: tuple[float, float],
    cutoff: float,
) -> np.ndarray:
    """解析投影 ``A_{n,j}``（(nband, 2·natom)）：``Σ_p w_p f_c(|r_p−R_a|)·Y_00·ψ_n(p)``。"""
    band_count = psi_points.shape[0]
    projection = np.zeros((band_count, 2 * NATOM), dtype=np.complex128)
    for atom in range(NATOM):
        offsets = points - positions[atom]
        radius = np.linalg.norm(offsets, axis=1)
        values, _ = radial_analytic(radius, angles, cutoff)
        for channel in range(2):
            chi = values[channel] * angular_y00()
            projection[:, 2 * atom + channel] = (psi_points @ (weights * chi))
    return projection


def reference_gradient_projection(
    points: np.ndarray,
    positions: np.ndarray,
    weights: np.ndarray,
    psi_points: np.ndarray,
    *,
    angles: tuple[float, float],
    cutoff: float,
) -> np.ndarray:
    """解析导数投影 ``u_{n,j,α} = ∂A_{n,j}/∂R_{a,α}``（``∂/∂R = −∇_r``）。"""
    rank = 2 * NATOM
    gradient = np.zeros((psi_points.shape[0], rank, 3), dtype=np.complex128)
    for atom in range(NATOM):
        offsets = points - positions[atom]
        radius = np.linalg.norm(offsets, axis=1)
        _, slopes = radial_analytic(radius, angles, cutoff)
        safe = np.where(radius > 0.0, radius, 1.0)
        unit = offsets / safe[:, None]
        for channel in range(2):
            # ∂/∂R_{a,α} f_c(r) = f_c'(r)·(−û_α)
            derivative = -(slopes[channel] * angular_y00())[:, None] * unit
            for component in range(3):
                gradient[:, 2 * atom + channel, component] = psi_points @ (
                    weights * derivative[:, component]
                )
    return gradient


def reference_sr(
    projection: np.ndarray,
    gradient: np.ndarray,
    *,
    blocks: tuple[np.ndarray, ...],
    band_weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """解析 ``E_sr`` 与 ``F_sr = −∂E_sr/∂R``（直接按 ``D`` 块求和）。"""
    dense = dense_blocks(blocks, BLOCK_OFFSETS)
    applied = projection @ dense.T
    energy = NORMALIZATION_SR * float(
        np.sum(band_weights * np.real(np.sum(np.conj(projection) * applied, axis=1)))
    )
    nband, rank, ncomp = gradient.shape
    weighted = band_weights[:, None, None] * np.real(
        np.conj(applied)[:, :, None] * gradient
    ).reshape(nband, rank, ncomp)
    per_column = np.sum(weighted, axis=0)
    force = np.zeros((NATOM, ncomp), dtype=np.float64)
    np.add.at(force, ATOM_OF_COLUMN, per_column)
    return energy, force * FORCE_NORMALIZATION_SR


def reference_lr(
    positions: np.ndarray, g_cart: np.ndarray
) -> tuple[float, np.ndarray]:
    """解析 ``E_lr`` 与 ``F_lr = −∂E_lr/∂R``（逐 G 求和）。"""
    field, form = long_range_fields(g_cart)
    weight = np.conj(field) * form
    phase = np.exp(-1j * (g_cart @ positions.T))
    energy = NORMALIZATION_LR * VOLUME * float(np.real(np.sum(weight[:, None] * phase)))
    force = np.zeros((NATOM, 3), dtype=np.float64)
    for atom in range(NATOM):
        # F_a = −∂E_lr/∂R_a = −c_lr·Ω·Re Σ_G conj(ρ_bg)·ĝ·(−iG)·e^{−iG·R_a}
        force[atom] = -NORMALIZATION_LR * VOLUME * np.real(
            np.sum(weight[:, None] * (-1j * g_cart) * phase[:, atom, None], axis=0)
        )
    return energy, force


# --------------------------------------------------------------------------- 会话与积木装配


def _payload(payload: object) -> np.ndarray:
    """复数载荷（``{"real":…,"imag":…}``）或实数嵌套列表 → numpy。"""
    if isinstance(payload, dict) and "real" in payload:
        return np.asarray(payload["real"], dtype=np.float64) + 1j * np.asarray(
            payload["imag"], dtype=np.float64
        )
    array = np.asarray(payload)
    return array if array.dtype.kind == "c" else array.astype(np.float64)


@contextmanager
def track_session(backend: str, ranks: int = 1) -> Iterator[str]:
    """按轨打开一个 session 并只做公开 ``setup``；退出时关闭。"""
    table = default_registry()
    options: dict[str, object] = {}
    if backend == "mpi":
        serial = os.environ.get("ADM_SERVER_BIN_SERIAL")
        binary = serial if (ranks == 1 and serial and Path(serial).exists()) else os.environ["ADM_SERVER_BIN"]
        options = {"n_ranks": int(ranks), "server_binary": binary}
    session_id = table.open(backend, **options)
    try:
        table.get(session_id).setup(CELL.ravel(), CUTOFF, K_CART)
        yield session_id
    finally:
        table.close(session_id)


def grid_shape(session_id: str) -> tuple[int, int, int]:
    session = get_session(session_id)
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _wave_rows_count() -> int:
    session_id = default_registry().open("threads")
    try:
        session = default_registry().get(session_id)
        session.setup(CELL.ravel(), CUTOFF, K_CART)
        return int(np.asarray(wave_rows(session, 0)).reshape(-1).size)
    finally:
        default_registry().close(session_id)


_WAVE_SEED: np.ndarray | None = None


def wave_seed() -> np.ndarray:
    """归一化随机 ``ψ_G``（(nband, ng_w)，Γ 点；三轨同一份输入）。"""
    global _WAVE_SEED
    if _WAVE_SEED is None:
        generator = np.random.default_rng(20261227)
        rows = _wave_rows_count()
        psi = generator.normal(size=(NBAND, rows)) + 1j * generator.normal(size=(NBAND, rows))
        _WAVE_SEED = np.ascontiguousarray(
            psi / np.linalg.norm(psi, axis=1, keepdims=True), dtype=np.complex128
        )
    return _WAVE_SEED


def gather_points(
    session_id: str, points: np.ndarray, atom_of_point: np.ndarray, psi_g: np.ndarray
) -> tuple[str, np.ndarray]:
    """G-A：建 stencil + ``W`` 点采样，返回 ``(token, ψ_p)``。"""
    descriptor = build_point_stencil(
        session_id, points=points, atom_of_point=atom_of_point.tolist()
    )
    assert "error" not in descriptor, descriptor.get("error")
    token = str(descriptor["data"]["stencil"]["token"])
    gathered = stencil_gather_points(
        session_id, stencil=token, batch=psi_g, ik=0, input_space="g"
    )
    assert "error" not in gathered, gathered.get("error")
    return token, _payload(gathered["data"]["point_values"])


def basis_tables(
    session_id: str,
    points: np.ndarray,
    positions: np.ndarray,
    *,
    angles: tuple[float, float],
    cutoff: float,
    quantity: str,
) -> list[np.ndarray]:
    """G-B：逐原子基表（``values`` (2, npt) / ``gradient`` (6, npt)）。"""
    nodes = np.linspace(0.0, NODE_MAX, NODE_COUNT)
    table_values = radial_table(nodes, angles, cutoff)
    tables = []
    for atom in range(NATOM):
        record = radial_basis_table(
            session_id,
            radial_nodes=nodes,
            radial_values=table_values,
            channel_angular=[0, 0],
            cutoff_radius=cutoff,
            quantity=quantity,
            offsets=points - positions[atom],
        )
        assert "error" not in record, record.get("error")
        tables.append(np.asarray(record["data"]["table"], dtype=np.float64))
    return tables


def assemble_projection(
    value_tables: list[np.ndarray], weights: np.ndarray, psi_points: np.ndarray
) -> np.ndarray:
    """client 装配 ``A_{n,2a+c} = Σ_p w_p χ_{a,c}(p)·ψ_n(p)``。"""
    projection = np.zeros((psi_points.shape[0], 2 * NATOM), dtype=np.complex128)
    for atom, table in enumerate(value_tables):
        block = (table * weights[None, :]) @ psi_points.T
        projection[:, 2 * atom : 2 * atom + 2] = block.T
    return projection


def assemble_gradient(
    gradient_tables: list[np.ndarray], weights: np.ndarray, psi_points: np.ndarray
) -> np.ndarray:
    """client 装配 ``u_{n,2a+c,α} = −Σ_p w_p (∇_r χ)_α(p)·ψ_n(p)``（链式法则取负）。"""
    gradient = np.zeros((psi_points.shape[0], 2 * NATOM, 3), dtype=np.complex128)
    for atom, table in enumerate(gradient_tables):
        for channel in range(2):
            for component in range(3):
                row = 3 * channel + component
                gradient[:, 2 * atom + channel, component] = -(
                    psi_points @ (weights * table[row])
                )
    return gradient


def run_custom_operator(
    session_id: str,
    positions: np.ndarray,
    psi_g: np.ndarray,
    *,
    angles: tuple[float, float] = ALPHA,
    cutoff: float = RC,
    blocks: tuple[np.ndarray, ...] = D_BLOCKS,
    band_weights: np.ndarray = BAND_WEIGHTS,
) -> dict:
    """完整自定义算符链：G-A → G-B → 装配 A/u → G-C 短程 + G-D 长程。"""
    points, atom_of_point, weights = point_cloud(positions)
    token, psi_points = gather_points(session_id, points, atom_of_point, psi_g)
    value_tables = basis_tables(
        session_id, points, positions, angles=angles, cutoff=cutoff, quantity="values"
    )
    gradient_tables = basis_tables(
        session_id, points, positions, angles=angles, cutoff=cutoff, quantity="gradient"
    )
    projection = assemble_projection(value_tables, weights, psi_points)
    gradient = assemble_gradient(gradient_tables, weights, psi_points)
    block_data = np.concatenate([block.ravel() for block in blocks]).astype(np.float64)
    value_record = quadratic_form_value(
        session_id,
        projection=projection,
        block_data=block_data,
        block_offsets=BLOCK_OFFSETS.tolist(),
        band_weights=band_weights,
        normalization=NORMALIZATION_SR,
    )
    assert "error" not in value_record, value_record.get("error")
    contract_record = quadratic_form_contract(
        session_id,
        projection=projection,
        projection_gradient=gradient,
        block_data=block_data,
        block_offsets=BLOCK_OFFSETS.tolist(),
        atom_of_column=ATOM_OF_COLUMN.tolist(),
        band_weights=band_weights,
        normalization=FORCE_NORMALIZATION_SR,
        natom=NATOM,
        ncomp=3,
    )
    assert "error" not in contract_record, contract_record.get("error")
    g_cart = g_cart_grid(grid_shape(session_id))
    field, form = long_range_fields(g_cart)
    long_record = field_form_factor_force(
        session_id,
        field_g=field,
        terms=[
            {
                "atom_indices": list(range(NATOM)),
                "form_factor": form,
                "subset_positions": positions.tolist(),
            }
        ],
        natom=NATOM,
        volume=VOLUME,
        g_cart=g_cart,
        normalization=NORMALIZATION_LR,
        positions=positions,
    )
    assert "error" not in long_record, long_record.get("error")
    return {
        "token": token,
        "points": points,
        "weights": weights,
        "psi_points": psi_points,
        "projection": projection,
        "gradient": gradient,
        "energy_sr": float(value_record["data"]["energy"]),
        "force_sr": np.asarray(contract_record["data"]["force"], dtype=np.float64),
        # G-D 返回 −norm·E_can（工具能量口径）⇒ 自定义算子长程能 E_lr = −E_tool（见模块 docstring）
        "energy_lr": -float(long_record["data"]["energy"]),
        "force_lr": np.asarray(long_record["data"]["force"], dtype=np.float64),
        "g_cart": g_cart,
    }


def total_energy_at(
    session_id: str,
    points: np.ndarray,
    weights: np.ndarray,
    positions: np.ndarray,
    psi_g: np.ndarray,
    psi_points: np.ndarray,
    *,
    angles: tuple[float, float] = ALPHA,
    cutoff: float = RC,
    blocks: tuple[np.ndarray, ...] = D_BLOCKS,
    band_weights: np.ndarray = BAND_WEIGHTS,
) -> float:
    """离散总能量 ``E_sr(R) + E_lr(R)``（点集固定锚；只重算 ``u_p = r_p − R_a`` 处表值与相位）。"""
    assert points.shape[1] == 3 and psi_points.shape[1] == points.shape[0]
    value_tables = basis_tables(
        session_id, points, positions, angles=angles, cutoff=cutoff, quantity="values"
    )
    projection = assemble_projection(value_tables, weights, psi_points)
    block_data = np.concatenate([block.ravel() for block in blocks]).astype(np.float64)
    sr_record = quadratic_form_value(
        session_id,
        projection=projection,
        block_data=block_data,
        block_offsets=BLOCK_OFFSETS.tolist(),
        band_weights=band_weights,
        normalization=NORMALIZATION_SR,
    )
    assert "error" not in sr_record, sr_record.get("error")
    g_cart = g_cart_grid(grid_shape(session_id))
    field, form = long_range_fields(g_cart)
    lr_record = field_form_factor_force(
        session_id,
        field_g=field,
        terms=[
            {
                "atom_indices": list(range(NATOM)),
                "form_factor": form,
                "subset_positions": positions.tolist(),
            }
        ],
        natom=NATOM,
        volume=VOLUME,
        g_cart=g_cart,
        normalization=NORMALIZATION_LR,
        positions=positions,
    )
    assert "error" not in lr_record, lr_record.get("error")
    return float(sr_record["data"]["energy"]) - float(lr_record["data"]["energy"])


def mpi_skip_reason() -> str | None:
    binary = os.environ.get("ADM_SERVER_BIN")
    if not binary:
        return "MPI 轨需要 ADM_SERVER_BIN（纯 $D MPI 环境）"
    if not Path(binary).exists():
        return f"缺 server 二进制 {binary}"
    try:
        import msgpack  # noqa: F401
    except ImportError:
        return "MPI 轨需要 msgpack"
    return None


def gpu_skip_reason() -> str | None:
    try:
        from adm.scf.planewave_gpu import gpu_available  # noqa: PLC0415
    except ImportError:
        return "cupy 未安装"
    return None if gpu_available() else "cupy / CUDA 设备 / cuFFT 不可用"


