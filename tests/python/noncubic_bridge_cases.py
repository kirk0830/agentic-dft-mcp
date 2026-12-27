"""wave-23/C15 非立方布局桥回归共享夹具（唯一命名模块，防 sibling conftest 裸名碰撞）。

只提供测试夹具与独立 NumPy 差度量：正交对照格（立方 9³ / 非立方 diag(8,10,14)→9×13×17）、
会话 setup 链、canonical C-order→slab 写向 oracle 与几何索引独立算术；不是业务代码。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    density_rows,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    scatter_rows,
    set_positions_charges,
)
from resident_blocks_cases import (  # noqa: E402
    CUTOFF,
    ETA,
    POSITIONS,
    RC,
    SI_UPF,
    angular,
    vloc_g_c,
)

CELLS = (
    pytest.param(np.eye(3) * 8.0, id="cubic"),
    pytest.param(np.diag([8.0, 10.0, 14.0]), id="orthogonal"),
)

#: 与既有跨轨口径一致的独立参考容差（ADR-0069 D2；不任意放宽）。
REF_MAX_ABS = 1e-12
REF_MAX_REL = 1e-12


def prepare_cell(session: Session, upf: dict, cell: np.ndarray) -> None:
    """非立方正交 lattice 复用既有 setup 链（含 form factor / kinetic / kb 备料）。"""
    bags = [upf]
    species = np.zeros(1, dtype=np.int32)
    momenta = [angular(upf)]
    nmesh = [int(np.asarray(upf["mesh"]["r"]).size)]
    present = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.setup(np.asarray(cell, dtype=np.float64).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.concatenate(momenta), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(1, momenta, nmesh, present, species, 4.0)
    set_positions_charges(
        session, POSITIONS.copy(), np.array([float(upf["header"]["z_valence"])])
    )
    init_pwproj_tables(session, bags)
    init_kbproj_vloc_core_tables(session, bags)
    init_gplusk_ekin_kb(session, bags, species, POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(np.full(1, RC), eta=ETA)
    init_box_cache(session, bags)
    session.push_vloc_g(vloc_g_c(session, bags, POSITIONS, species))


def diff_metrics(actual: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """返回 ``(max_abs, max_rel)``（相对差按参考峰值归一；参考全零时退化绝对值）。"""
    difference = np.asarray(actual) - np.asarray(reference)
    max_abs = float(np.max(np.abs(difference)))
    scale = float(np.max(np.abs(np.asarray(reference))))
    return max_abs, (max_abs / scale if scale else max_abs)


def assert_ref(actual: np.ndarray, reference: np.ndarray, what: str) -> None:
    """硬门：对独立 NumPy 参考 max_abs/rel ≤ 1e-12（沿 ADR-0069 D2/D6）。"""
    max_abs, rel = diff_metrics(actual, reference)
    print(f"C15_METRIC {what} max_abs={max_abs:.3e} rel={rel:.3e}")
    assert max_abs <= REF_MAX_ABS and rel <= REF_MAX_REL, (
        f"{what} 偏离独立 NumPy 参考：max_abs={max_abs:.3e} rel={rel:.3e}"
    )


def is_involution(rows: np.ndarray, npt: int) -> bool:
    """``rows`` 是否自逆（对合）：立方格成立、非立方不成立。"""
    inverse = np.argsort(rows)
    return bool(np.array_equal(rows, inverse)) and bool(
        np.array_equal(rows[inverse], np.arange(npt))
    )


def seed_wfc(session: Session, ng: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    coefficients = (
        generator.normal(size=(2, ng)) + 1j * generator.normal(size=(2, ng))
    ).astype(np.complex128)
    coefficients /= np.linalg.norm(coefficients, axis=1, keepdims=True)
    session.push_wfc(0, coefficients)
    return coefficients


def positive_field(npt: int, amplitude: float = 0.25) -> np.ndarray:
    """确定性 C-order 实空间场（正值，喂 LDA-PZ XC 安全）：与网格点一一对应、非对称。"""
    index = np.arange(npt, dtype=np.float64)
    return 1.0 + amplitude * np.sin(2.0 * np.pi * index / max(npt, 1)) + 0.1 * np.cos(index)


def resident_rows_grid(session: Session) -> tuple[np.ndarray, np.ndarray, int, tuple[int, int, int]]:
    nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
    return (
        np.asarray(density_rows(session), dtype=np.int64),
        np.asarray(density_g_rows(session), dtype=np.int64),
        nx * ny * nz,
        (nx, ny, nz),
    )


def push_density(session: Session, values: np.ndarray, rows: np.ndarray, npt: int) -> None:
    """测试 oracle：canonical C-order→slab 写向（scatter）写驻留 ``rho_grid()``。"""
    session.push_rho_grid(scatter_rows(values, rows, npt))


def reference_index_map(session: Session) -> np.ndarray:
    """独立参考：B1 origin/spacing 公度整数算术 → stencil 网格 C-order 节点下标。"""
    refine = int(session.box_cache_descriptor()["stencil_grid_refine"])
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    shapes = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
    shapes = shapes.reshape(-1, 3)
    mesh = np.array([session.ngrid_x, session.ngrid_y, session.ngrid_z], dtype=np.int64)
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    global_spacing = np.diag(lattice) / mesh
    chunks: list[np.ndarray] = []
    for box in range(origin.shape[0]):
        axes = []
        for axis in range(3):
            coords = origin[box, axis] + np.arange(int(shapes[box, axis])) * spacing[box, axis]
            scaled = coords * float(refine) / global_spacing[axis]
            axes.append(np.rint(scaled).astype(np.int64) % (refine * mesh[axis]))
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        flat = (grid_x * (refine * mesh[1]) + grid_y) * (refine * mesh[2]) + grid_z
        chunks.append(flat.reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
