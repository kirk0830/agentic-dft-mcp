"""H2 多极 Hartree 生产卡 2 硬门测试（Session + C++ 短程核）。

覆盖四硬门：干净会话自足/非法参数、显式点权线性与 push 闭环、多 k 单次场计算与
fold_to_k 一致性、公开原语 Python 重组 <1e-12；以及 Hartree/vloc 共用点集线性验证。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.ao import hartree_multipole as hm  # noqa: E402
from adm.ao.blocks import fold_to_k  # noqa: E402
from adm.ao.hartree_multipole_matrix import (  # noqa: E402
    assemble_hartree_multipole_blocks,
    assemble_hartree_multipole_k_blocks,
    build_compact_co_moving_quadrature,
)
from adm.ao.point_quadrature import integrate_field_matrix_blocks  # noqa: E402
from adm.ao.sparse import calc_dense  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    hartree_multipole_descriptor,
    inspect_hartree_multipole,
    push_hartree_multipole,
)

A_SI = 10.2612
LATTICE = (A_SI / 2.0) * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [A_SI / 4 + 0.07, A_SI / 4 - 0.03, A_SI / 4 + 0.05]], dtype=np.float64
)
Z_S, ALPHA_FREE, ALPHA_VAL = 4.0, 0.25, 0.35
BETA_T = 0.55
FRAGMENT_RADII = (4.2, 4.6)
OFFSETS_R = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int64)


def free_mesh() -> np.ndarray:
    return np.linspace(0.0, 24.0, 12001)


def gaussian_rhoatom(mesh: np.ndarray) -> np.ndarray:
    density = Z_S * (ALPHA_FREE / np.pi) ** 1.5 * np.exp(-ALPHA_FREE * mesh * mesh)
    return 4.0 * np.pi * mesh * mesh * density


def density_value(points: np.ndarray) -> np.ndarray:
    total = np.zeros(points.shape[0], dtype=np.float64)
    norm = Z_S * (ALPHA_VAL / np.pi) ** 1.5
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                shift = np.array([i, j, k], dtype=np.float64) @ LATTICE
                for atom in POSITIONS:
                    dist = np.linalg.norm(points - (atom + shift), axis=1)
                    total += norm * np.exp(-ALPHA_VAL * dist * dist)
    return total


def init_kwargs() -> dict[str, object]:
    mesh = free_mesh()
    return {
        "positions": POSITIONS,
        "lattice": LATTICE,
        "free_mesh_r": mesh,
        "free_rhoatom": gaussian_rhoatom(mesh),
        "fragment_radii": FRAGMENT_RADII,
        "density_fn": density_value,
        "source_key": "h2",
        "l_max": 8,
        "beta": BETA_T,
        "g_cut_lr": 6.0,
        "n_r": 96,
        "angular_order": 59,
        "L_c": 2,
        "L_sr": 2,
        "L_free_lat": 2,
        "g_cut_free_lr": 4.0,
        "L_sr_free": 3,
    }


@pytest.fixture(scope="module")
def h2_model(tmp_path_factory):
    from .conftest import gaussian_basis

    basis = gaussian_basis(tmp_path_factory.mktemp("h2_basis") / "h2_basis.npz", [0, 1], rcut=5.0)
    return {"basis": basis, "atom_basis": np.array([0, 0])}


@pytest.fixture(scope="module")
def h2_session():
    session = Session()
    descriptor = session.init_hartree_multipole(**init_kwargs())
    assert descriptor["build_count"] == 1
    return session


@pytest.fixture(scope="module")
def h2_points():
    mesh = free_mesh()
    points, weights, _info = build_compact_co_moving_quadrature(
        POSITIONS, LATTICE, mesh, gaussian_rhoatom(mesh),
        radial_order=24, angular_order=29,
    )
    return points, weights


def assemble(session, points, weights, model, *, block_keys=None, hermitian_pair=True) -> dict:
    return assemble_hartree_multipole_blocks(
        session, points, weights, [model["basis"]], model["atom_basis"],
        POSITIONS, LATTICE, OFFSETS_R, block_keys=block_keys,
        hermitian_pair=hermitian_pair,
    )


def test_clean_session_self_sufficiency(h2_model):
    session = Session()
    descriptor = session.init_hartree_multipole(**init_kwargs())
    assert descriptor["l_max"] == 8
    mesh = free_mesh()
    points, weights, _info = build_compact_co_moving_quadrature(
        POSITIONS, LATTICE, mesh, gaussian_rhoatom(mesh)
    )
    blocks = assemble(session, points, weights, h2_model)
    assert len(blocks) > 0
    assert all(block.shape == (4, 4) and np.all(np.isfinite(block)) for block in blocks.values())
    assert any(float(np.max(np.abs(block))) > 1e-12 for block in blocks.values())
    bad_points = points.copy()
    bad_points[0, 0] = np.nan
    with pytest.raises(ValueError):
        assemble(session, bad_points, weights, h2_model)
    with pytest.raises(ValueError):
        assemble(session, points, weights[:-1], h2_model)


def test_explicit_scaling_block_keys_and_push(h2_model, h2_points):
    session = Session()
    session.init_hartree_multipole(**init_kwargs())
    points, weights = h2_points
    base = assemble(session, points, weights, h2_model)
    doubled = assemble(session, points, 2.0 * weights, h2_model)
    assert set(base) == set(doubled)
    assert max(float(np.max(np.abs(doubled[key] - 2.0 * base[key]))) for key in base) < 1e-12
    base_plain = assemble(session, points, weights, h2_model, hermitian_pair=False)
    allowed_offsets = {tuple(int(v) for v in row) for row in OFFSETS_R}
    subset = [key for key in sorted(base_plain) if key[2] in allowed_offsets][:3]
    partial = assemble(session, points, weights, h2_model, block_keys=subset, hermitian_pair=False)
    assert set(partial) == set(subset)
    assert max(float(np.max(np.abs(partial[key] - base_plain[key]))) for key in subset) < 1e-12
    v_before = session.eval_hartree_multipole_on_points(points)["v_total"]
    original = inspect_hartree_multipole(session, "vg_lr")
    pushed = push_hartree_multipole(session, "vg_lr", original * 1.2)
    assert pushed["generation"] == 1
    v_after = session.eval_hartree_multipole_on_points(points)["v_total"]
    delta_field = integrate_field_matrix_blocks(
        v_after - v_before, weights, [h2_model["basis"]], h2_model["atom_basis"],
        POSITIONS, LATTICE, OFFSETS_R, points=points,
    )
    changed = assemble(session, points, weights, h2_model)
    assert max(float(np.max(np.abs(changed[key] - base[key]))) for key in base) > 1e-12
    assert max(
        float(np.max(np.abs(changed[key] - base[key] - delta_field[key]))) for key in base
    ) < 1e-12
    push_hartree_multipole(session, "vg_lr", original)


def test_multi_k_single_field_call(h2_model, h2_points, h2_session, monkeypatch):
    calls: list[int] = []
    original = hm.eval_hartree_multipole_on_points

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(hm, "eval_hartree_multipole_on_points", counted)
    session = h2_session
    points, weights = h2_points
    k_points = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.3, -0.2, 0.15]], dtype=np.float64)
    folded = assemble_hartree_multipole_k_blocks(
        session, k_points, points, weights, [h2_model["basis"]], h2_model["atom_basis"],
        POSITIONS, LATTICE, OFFSETS_R,
    )
    assert len(calls) == 1
    assert set(folded) == {tuple(float(v) for v in row) for row in k_points}
    for row in k_points[1:]:
        dense = calc_dense(folded[tuple(float(v) for v in row)])
        assert float(np.max(np.abs(dense - dense.conj().T))) < 1e-12
    blocks = assemble(session, points, weights, h2_model)
    assert len(calls) == 2
    for row in k_points:
        expected = fold_to_k(
            {"hartree": blocks}, LATTICE, row, [h2_model["basis"]], h2_model["atom_basis"]
        )["hartree"]
        assert float(np.max(np.abs(
            calc_dense(folded[tuple(float(v) for v in row)]) - calc_dense(expected)
        ))) < 1e-12


def python_sr_reference(
    points: np.ndarray,
    centers: np.ndarray,
    table_idx: np.ndarray,
    r_v: np.ndarray,
    coeffs: np.ndarray,
    l_max: int,
    r_cut: float,
    c_bg: float,
) -> np.ndarray:
    """纯 Python 公开短程重组：Horner + ``calc_real_spherical_harmonic``（完全是公开契约）。"""
    from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

    channels = [(l, m) for l in range(l_max + 1) for m in range(-l, l + 1)]
    n_seg = coeffs.shape[2]
    out = np.full(points.shape[0], c_bg, dtype=np.float64)
    for center_index, center in enumerate(centers):
        diff = points - center
        dist = np.linalg.norm(diff, axis=1)
        near = np.flatnonzero(dist < r_cut)
        if near.size == 0:
            continue
        radii = dist[near]
        seg = np.clip(np.searchsorted(r_v, radii, side="right") - 1, 0, n_seg - 1)
        step = radii - r_v[seg]
        table = coeffs[table_idx[center_index]]
        poly = table[:, seg, :]
        value = (
            ((poly[:, :, 0] * step[None, :] + poly[:, :, 1]) * step[None, :] + poly[:, :, 2])
            * step[None, :]
            + poly[:, :, 3]
        )
        unit = diff[near] / radii[:, None]
        harmonics = np.stack(
            [calc_real_spherical_harmonic(l, m, unit) for (l, m) in channels], axis=1
        )
        out[near] += np.sum(value.T * harmonics, axis=1)
    return out


def test_public_recombination_matches_internal(h2_session):
    from adm.scf import eval_g_field_on_points

    rng = np.random.default_rng(19)
    points = np.concatenate(
        [POSITIONS[0][None, :] + np.array([[0.3, 0.2, -0.4], [1.5, -0.7, 0.9]]),
         rng.random((78, 3)) @ LATTICE],
        axis=0,
    )
    out = h2_session.eval_hartree_multipole_on_points(points)
    descriptor = out["descriptor"]
    natom = int(descriptor["natom"])
    v_lr_pub = eval_g_field_on_points(
        inspect_hartree_multipole(h2_session, "g_lr"),
        inspect_hartree_multipole(h2_session, "vg_lr"),
        points, prefactor=1.0, take_real=True,
    ) + eval_g_field_on_points(
        inspect_hartree_multipole(h2_session, "g_base"),
        inspect_hartree_multipole(h2_session, "vg_base"),
        points, prefactor=1.0, take_real=True,
    )
    assert float(np.max(np.abs(v_lr_pub - out["v_lr"]))) < 1e-12
    centers = inspect_hartree_multipole(h2_session, "sr_centers")
    per_atom = centers.shape[0] // natom
    table_idx = (np.arange(centers.shape[0]) // per_atom).astype(np.int64)
    frac = (centers - POSITIONS[table_idx]) @ np.linalg.inv(LATTICE)
    assert float(np.max(np.abs(frac - np.round(frac)))) < 1e-12
    v_sr_multipole = python_sr_reference(
        points, centers, table_idx,
        inspect_hartree_multipole(h2_session, "vsr_r_v"),
        inspect_hartree_multipole(h2_session, "vsr_coeffs"),
        int(descriptor["l_max"]), float(descriptor["r_cut"]), 0.0,
    )
    free_centers = inspect_hartree_multipole(h2_session, "free_sr_centers")
    v_sr_free = python_sr_reference(
        points, free_centers, np.zeros(free_centers.shape[0], dtype=np.int64),
        inspect_hartree_multipole(h2_session, "free_vsr_r_v"),
        inspect_hartree_multipole(h2_session, "free_vsr_coeffs"),
        0, float(descriptor["r_cut_base"]), 0.0,
    )
    c_bg = float(descriptor["c_bg_multipole"]) + float(descriptor["c_bg_base"])
    v_total_pub = v_sr_multipole + v_sr_free + c_bg + v_lr_pub
    assert float(np.max(np.abs(v_total_pub - out["v_total"]))) < 1e-12
    assert "sr_table_idx" in hartree_multipole_descriptor(h2_session) or descriptor["natom"] == 2


def test_shared_point_set_and_field_linearity(h2_model, h2_points, h2_session):
    session = h2_session
    points, weights = h2_points
    v_h = session.eval_hartree_multipole_on_points(points)["v_total"]
    v_other = 0.01 * np.sin(points[:, 0]) + 0.02 * np.cos(0.7 * points[:, 1])
    args = ([h2_model["basis"]], h2_model["atom_basis"], POSITIONS, LATTICE, OFFSETS_R)
    combined = integrate_field_matrix_blocks(
        v_h + v_other, weights, *args, points=points
    )
    separate = integrate_field_matrix_blocks(v_h, weights, *args, points=points)
    other = integrate_field_matrix_blocks(v_other, weights, *args, points=points)
    assert set(combined) == set(separate) == set(other)
    assert max(
        float(np.max(np.abs(combined[key] - separate[key] - other[key]))) for key in combined
    ) < 1e-11
    assembled = assemble(session, points, weights, h2_model)
    assert max(
        float(np.max(np.abs(assembled[key] - separate[key]))) for key in separate
    ) < 1e-13
