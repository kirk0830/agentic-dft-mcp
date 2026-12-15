"""G3 多 k + 多物种端到端门：Si 2×2×2 MP（非 Γ）+ SiC（异核 ragged）对 oracle；KB 秩护栏。

多 k 路径钉住：非 Γ k 的 ``G+k``/动能/权重全链一致（``Σ_k w_k`` 不漏权重 ⇒ 电荷 = 8 而不是 8·nk），
逐 k 谱与占据按 k 轴列表返回。多物种路径钉住：Si/C 两赝势的逐物种块（形状因子 / KB 列块 /
ragged 表）与 ``run_scf`` 同一装配。KB 秩护栏覆盖单原子多投影子 H.LDA（rank 5）与 SiC（rank 12）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.io import read_upf
from adm.scf import BOHR_PER_ANGSTROM
from adm.session import Session
from adm.session._reference import _flat_angular
from adm.session._staging import _species_mapping
from test_scf.conftest import PP_PATH, diamond_cell

from .conftest import (
    C_PP_PATH,
    H_CELL_ANGSTROM,
    H_CUTOFF_HARTREE,
    H_PP_PATH,
    MULTIK_EXPECTED_NK,
    ORACLE_TOL,
    SIC_CUTOFF_HARTREE,
    SIC_EXPECTED_ELECTRONS,
    SIC_LATTICE_ANGSTROM,
    THREADING_FORCES_ATOL,
    assert_matches_oracle,
    per_k_values,
)


def test_multik_matches_oracle(multik_reference, multik_oracle) -> None:
    # forces 与 Γ-only 用点同因同险（两次独立 SCF 的导出量噪声），逐量覆盖见 THREADING_FORCES_ATOL。
    assert_matches_oracle(
        multik_reference, multik_oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    assert multik_reference["kpoints"]["nk"] == MULTIK_EXPECTED_NK
    assert len(per_k_values(multik_reference["evals"])) == MULTIK_EXPECTED_NK
    assert len(per_k_values(multik_reference["occupation"])) == MULTIK_EXPECTED_NK


def test_multik_kpoints_include_non_gamma(multik_reference) -> None:
    """2×2×2 MP 至少有一个 k 偏离 Γ（否则多 k 路径没被真正覆盖）。"""
    k_cart = np.asarray(multik_reference["kpoints"]["k_cart"], dtype=np.float64)
    norms = np.linalg.norm(k_cart, axis=1)
    assert k_cart.shape[0] == MULTIK_EXPECTED_NK
    assert norms.max() > 1e-3


def test_multik_charge_is_weighted_once(multik_reference) -> None:
    """漏 ``w_k`` 的经典症状：电荷变成 ``N_e·nk``。这里必须精确等于价电子数。"""
    assert multik_reference["n_electrons"] == pytest.approx(8.0, abs=1e-12)
    assert multik_reference["charge"] == pytest.approx(8.0, abs=1e-8)


def test_sic_multispecies_matches_oracle(sic_reference, sic_oracle) -> None:
    # forces 同因同险逐量覆盖（见 THREADING_FORCES_ATOL）；显式 atol=ORACLE_TOL 的其余量不动。
    assert_matches_oracle(
        sic_reference,
        sic_oracle,
        atol=ORACLE_TOL,
        atol_overrides={"forces": THREADING_FORCES_ATOL},
    )
    assert sic_reference["n_electrons"] == pytest.approx(SIC_EXPECTED_ELECTRONS, abs=1e-12)
    assert sic_reference["charge"] == pytest.approx(SIC_EXPECTED_ELECTRONS, abs=1e-8)


def test_sic_flat_angular_covers_all_projector_columns() -> None:
    """SiC：Si 4 列 + C 8 列 = 12；``natom_kb=1`` 的平铺规则给出全系统列秩。"""
    silicon = read_upf(PP_PATH)
    carbon = read_upf(C_PP_PATH)
    mapping = _species_mapping([silicon, carbon], np.array([0, 1], dtype=np.int32))
    flat = _flat_angular(mapping)
    assert flat.tolist() == [0, 1, 0, 0, 1, 1]
    expected_rank = int(sum(2 * int(moment) + 1 for moment in flat))
    assert expected_rank == 12

    session = Session()
    try:
        cell = diamond_cell(SIC_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
        session.setup(cell.ravel(), SIC_CUTOFF_HARTREE, np.zeros((1, 3), dtype=np.float64))
        session.allocate_eigensolve(4, 2)
        session.allocate_kb(flat, 1)
        assert session.kb_rank == expected_rank
    finally:
        session.clean()


def test_h_single_atom_multiprojector_kb_rank() -> None:
    """H.LDA 的 ``[0, 0, 1]``（两 s + 一 p）⇒ rank 5（多投影子 NCPP 护栏）。"""
    hydrogen = read_upf(H_PP_PATH)
    flat = _flat_angular(_species_mapping([hydrogen], np.array([0], dtype=np.int32)))
    assert flat.tolist() == [0, 0, 1]
    expected_rank = int(sum(2 * int(moment) + 1 for moment in flat))
    assert expected_rank == 5

    session = Session()
    try:
        cell = np.eye(3) * H_CELL_ANGSTROM * BOHR_PER_ANGSTROM
        session.setup(cell.ravel(), H_CUTOFF_HARTREE, np.zeros((1, 3), dtype=np.float64))
        session.allocate_eigensolve(2, 2)
        session.allocate_kb(flat, 1)
        assert session.kb_rank == expected_rank
    finally:
        session.clean()
