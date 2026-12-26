"""W1-B1（ADR-0085 D11）：threads 轨配对 ``Q†DQ`` 厄米 KB 盒算符 D2 主门。

覆盖 ``box_uniform`` / ``box_spherical`` × ``s=1`` / ``s=2`` × 正交 / 非正交晶胞：

1. Hermiticity ``|〈φ|Hψ〉 − conj(〈ψ|Hφ〉)| / max(1, |〈φ|Hψ〉|) ≤ 1e-12``；
2. 双线性配对 ``|〈φ|Hψ〉 − (1/Ω)·Σ_c conj(A_φ[c])·dA_ψ[c]| / max(1, |〈φ|Hψ〉|) ≤ 1e-11``，
   其中 ``A_φ`` 在测试侧独立用 ``_kb_*_blocks`` + ``_psi_*`` + ``_kb_integrate`` + ``kb_flat_index``
   装配，``dA_ψ`` 用 ``kb_c_block_layout`` 逐块循环算，不调用被测 ``kb_pair`` 内部封装；
3. 1D ``batch`` 返回 1D ``(ng_w,)`` 且有限非零；``use_nlcc=True`` 与非 Γ 拒例。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_gplusk_ekin_kb,
    set_positions_charges,
)
from adm.session._boxes import require_boxes  # noqa: E402
from adm.session._expression_box import (  # noqa: E402
    _kb_integrate,
    _kb_spherical_blocks,
    _kb_uniform_blocks,
    _psi_boxes,
    _psi_spherical,
    kb_box_spherical,
    kb_box_uniform,
)
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from adm.session._layout import wave_rows  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])
SPHERICAL_ORDERS = (6, 7)
LEAVES = {"box_uniform": kb_box_uniform, "box_spherical": kb_box_spherical}


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _session(upf: dict, *, cell: np.ndarray, refine: int) -> Session:
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup(cell.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine])}
    session.allocate_boxes(
        np.array([RC]), eta=ETA, spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1], **declarations,
    )
    init_box_cache(session, [upf])
    return session


def _points(
    session: Session, values: np.ndarray, descriptor: dict, strategy: str
) -> np.ndarray:
    owner = getattr(session, "_impl", session)
    if strategy == "box_uniform":
        return _psi_boxes(session, owner, 0, values, descriptor)
    return _psi_spherical(session, owner, 0, values, descriptor)


def _bra(
    session: Session, values: np.ndarray, descriptor: dict, strategy: str
) -> np.ndarray:
    """测试侧独立 bra 装配：纯 ``_kb_*_blocks`` + ``_kb_integrate`` + ``kb_flat_index`` gather。"""
    points = _points(session, values, descriptor, strategy)
    if strategy == "box_uniform":
        boxes = require_boxes(session)
        weights = np.asarray(session.box_grid_weights(), dtype=np.float64).reshape(-1)
        _rows, counts, f_blocks, weight_blocks = _kb_uniform_blocks(
            session, descriptor, boxes, weights
        )
    else:
        weights = np.asarray(session.box_spherical_weights(), dtype=np.float64).reshape(-1)
        _rows, counts, f_blocks, weight_blocks = _kb_spherical_blocks(
            session, descriptor, weights
        )
    per_band = _kb_integrate(session, points, counts, f_blocks, weight_blocks)
    flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    return np.stack([np.concatenate(list(chunks))[flat_index] for chunks in per_band])


def _apply_d_blocks(
    bra: np.ndarray, blocks: list[np.ndarray], offsets: list[int]
) -> np.ndarray:
    """测试侧逐块 D 施加（不调用被测 ``kb_pair`` / ``apply_kb_d_blocks``）。"""
    d_a = np.empty_like(bra)
    for block, begin, stop in zip(blocks, offsets[:-1], offsets[1:]):
        width = stop - begin
        d_a[:, begin:stop] = bra[:, begin:stop] @ np.asarray(block).reshape(width, width).T
    return d_a


def _canonical(session: Session, psi: np.ndarray) -> np.ndarray:
    blocks, offsets = kb_c_block_layout(session)
    rank = int(offsets[-1])
    dense = np.zeros((rank, rank), dtype=np.float64)
    for kappa, block in enumerate(blocks):
        width = offsets[kappa + 1] - offsets[kappa]
        dense[offsets[kappa] : offsets[kappa + 1], offsets[kappa] : offsets[kappa + 1]] = (
        np.asarray(block).reshape(width, width)
    )
    return np.asarray(hpsi_kb(psi, session.kb_p(0), dense, float(session.volume)))


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("refine", [1, 2])
@pytest.mark.parametrize("cell_name", ["orthogonal", "nonorthogonal"])
def test_kb_box_hermiticity_and_bilinear_pairing(
    si_upf: dict, strategy: str, refine: int, cell_name: str
) -> None:
    cell = np.eye(3) * LATTICE if cell_name == "orthogonal" else SHEAR
    session = _session(si_upf, cell=cell, refine=refine)
    try:
        descriptor = session.box_cache_descriptor()
        ng = int(wave_rows(session, 0).size)
        rng = np.random.default_rng(20261226 + refine + (0 if cell_name == "orthogonal" else 7))
        phi = rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng))
        psi = rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng))
        leaf = LEAVES[strategy]
        out_psi = leaf(session, 0, psi, (2, 2, 2), 8, np.array([0]))
        out_phi = leaf(session, 0, phi, (2, 2, 2), 8, np.array([0]))
        assert out_psi.shape == psi.shape and np.all(np.isfinite(out_psi))
        assert np.linalg.norm(out_psi) > 0.0
        inner = np.vdot(phi, out_psi)
        herm = abs(inner - np.vdot(psi, out_phi).conjugate()) / max(1.0, abs(inner))
        a_phi = _bra(session, phi, descriptor, strategy)
        a_psi = _bra(session, psi, descriptor, strategy)
        blocks, offsets = kb_c_block_layout(session)
        d_a = _apply_d_blocks(a_psi, blocks, offsets)
        pairing = abs(inner - np.vdot(a_phi, d_a) / float(session.volume)) / max(1.0, abs(inner))
        assert herm <= 1e-12, f"Hermiticity {herm} > 1e-12"
        assert pairing <= 1e-11, f"bilinear pairing {pairing} > 1e-11"
        canonical = _canonical(session, psi)
        rel = float(np.linalg.norm(out_psi - canonical) / np.linalg.norm(canonical))
        if strategy == "box_uniform":
            assert rel < 0.5, f"uniform 索引错位可疑：canonical 相对差 {rel}"
    finally:
        session.close()


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
def test_kb_box_single_band_and_stage_a_guards(si_upf: dict, strategy: str) -> None:
    session = _session(si_upf, cell=np.eye(3) * LATTICE, refine=1)
    try:
        ng = int(wave_rows(session, 0).size)
        psi = np.ones(ng, dtype=np.complex128) + 0.3j
        out = LEAVES[strategy](session, 0, psi, (2, 2, 2), 8, np.array([0]))
        assert out.ndim == 1 and out.shape == (ng,)
        assert np.all(np.isfinite(out)) and np.linalg.norm(out) > 0.0
    finally:
        session.close()
    stub = SimpleNamespace(nk=1, lattice=lambda: (np.eye(3) * LATTICE).ravel(), use_nlcc=True)
    with pytest.raises(NotImplementedError, match="use_nlcc"):
        LEAVES[strategy](stub, 0, np.zeros((1, 2), dtype=np.complex128), (2, 2, 2), 8, np.array([0]))
    stub_nk = SimpleNamespace(nk=2, lattice=lambda: (np.eye(3) * LATTICE).ravel())
    with pytest.raises(ValueError, match="限 Γ 点"):
        LEAVES[strategy](stub_nk, 1, np.zeros((1, 2), dtype=np.complex128), (2, 2, 2), 8, np.array([0]))
