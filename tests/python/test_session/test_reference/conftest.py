"""T5b 参考 SCF 环测试包共享夹具 / oracle 对照 helper（G2-G5）。

本文件只承载：体系输入构造（Si Γ / Si 2×2×2 / SiC / σ>0）、``run_scf`` oracle 与
``reference_scf`` 的 package-scope 结果、以及"收敛量对 oracle"的统一断言 helper。断言本体在
各 test 模块。

为什么 package scope：每个 SCF 结果都是秒级计算，同一份结果被多个模块消费；oracle 与参考环
各自只跑一次。``reference_scf`` 消耗调用方 session，故夹具在 ``run_reference`` 里 ``clean()``
（生命周期归夹具）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import run_scf  # noqa: E402
from abk.scf.input import prepare_input  # noqa: E402
from abk.session import Session, reference_scf  # noqa: E402
from test_scf.conftest import (  # noqa: E402  (Si 体系常量 / 输入构造)
    DATA_DIR,
    H_CELL_ANGSTROM,
    H_CUTOFF_HARTREE,
    H_PP_PATH,
    PP_PATH,
    si_input,
    diamond_cell,
)

#: 参考环对 oracle 的收敛量容差（能量/力/电荷/密度/本征值/占据）。
ORACLE_TOL = 1e-8
#: 常规 SCF 收敛门（与 ``run_scf`` 缺省一致）。
SCF_KWARGS = {"max_iter": 200, "tol_drho": 1e-8, "tol_energy": 1e-8}

#: zincblende SiC（异核多物种：ΣZ = 4 + 4 = 8，偶电子闭壳层）。
C_PP_PATH = DATA_DIR / "C.LDA.UPF"
SIC_LATTICE_ANGSTROM = 4.36
SIC_CUTOFF_HARTREE = 20.0
SIC_SCF_KWARGS = {"max_iter": 300, "tol_drho": 1e-10, "tol_energy": 1e-10}
SIC_EXPECTED_ELECTRONS = 8.0

#: 温度展宽（Hartree）：wave-2/10 实测让 Si Γ-only 自洽收敛（Mermin F = E − σS）。
SMEARING_SIGMA = 0.02

#: Si 2×2×2 MP 的非 Γ k 网格（权重均匀 1/8）。
MULTIK_KPOINTS = (2, 2, 2)
MULTIK_EXPECTED_NK = 8

def sic_input() -> dict:
    """SiC 输入 dict（Si/C 两赝势、20 Ha、zincblende 理想位）。"""
    cell = diamond_cell(SIC_LATTICE_ANGSTROM)
    atoms = {
        "symbols": ["Si", "C"],
        "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        "fractional": True,
    }
    return si_input(
        cutoff=SIC_CUTOFF_HARTREE,
        pp_path=[str(PP_PATH), str(C_PP_PATH)],
        cell=cell,
        atoms=atoms,
    )


def multik_input() -> dict:
    """Si 金刚石 2×2×2 MP 网格输入（非 Γ：8 个 k 点，等权重）。"""
    return si_input(kmesh=list(MULTIK_KPOINTS))


def per_k_values(values) -> list[np.ndarray]:
    """把 ``run_scf`` 的 ``evals``/``occupation`` 规整成"逐 k 一维数组"的 list。"""
    if isinstance(values, (list, tuple)):
        return [np.asarray(item, dtype=np.float64) for item in values]
    return [np.asarray(values, dtype=np.float64)]


def assert_matches_oracle(reference: dict, oracle: dict, *, atol: float = ORACLE_TOL) -> None:
    """收敛量逐项对照（迭代数可异；比能量/自由能/熵/μ/力/密度/电荷/逐 k 谱与占据）。"""
    assert reference["converged"] is True
    assert oracle["converged"] is True
    assert reference["energy"] == pytest.approx(oracle["energy"], abs=atol)
    assert reference["free_energy"] == pytest.approx(oracle["free_energy"], abs=atol)
    assert reference["entropy"] == pytest.approx(oracle["entropy"], abs=atol)
    if oracle["fermi_energy"] is None:
        assert reference["fermi_energy"] is None
    else:
        assert reference["fermi_energy"] == pytest.approx(oracle["fermi_energy"], abs=atol)
    assert np.allclose(reference["forces"], oracle["forces"], atol=atol, rtol=0.0)
    assert np.allclose(reference["rho_grid"], oracle["rho_grid"], atol=atol, rtol=0.0)
    assert reference["n_electrons"] == pytest.approx(oracle["n_electrons"], abs=1e-12)
    # 电荷中性：∫ρ = ΣZ（参考环的 charge 由 caller-owned 密度现算）。
    assert reference["charge"] == pytest.approx(reference["n_electrons"], abs=1e-8)
    reference_spectra = per_k_values(reference["evals"])
    oracle_spectra = per_k_values(oracle["evals"])
    assert len(reference_spectra) == len(oracle_spectra)
    for reference_band, oracle_band in zip(reference_spectra, oracle_spectra):
        assert np.allclose(reference_band, oracle_band, atol=atol, rtol=0.0)
    reference_occupations = per_k_values(reference["occupation"])
    oracle_occupations = per_k_values(oracle["occupation"])
    assert len(reference_occupations) == len(oracle_occupations)
    for reference_occupation, oracle_occupation in zip(reference_occupations, oracle_occupations):
        assert np.allclose(reference_occupation, oracle_occupation, atol=atol, rtol=0.0)


def run_reference(data: dict, **kwargs) -> dict:
    """新建 session 跑一次参考环，跑完 ``clean()``（返回值是 caller-owned plain dict）。"""
    session = Session()
    try:
        return reference_scf(session, prepare_input(data), **kwargs)
    finally:
        session.clean()


@pytest.fixture(scope="package")
def si_oracle() -> dict:
    """Si 金刚石 Γ-only 的 ``run_scf`` oracle。"""
    return run_scf(si_input(), **SCF_KWARGS)


@pytest.fixture(scope="package")
def si_reference() -> dict:
    """Si 金刚石 Γ-only 的参考环结果。"""
    return run_reference(si_input(), **SCF_KWARGS)


@pytest.fixture(scope="package")
def multik_oracle() -> dict:
    return run_scf(multik_input(), **SCF_KWARGS)


@pytest.fixture(scope="package")
def multik_reference() -> dict:
    return run_reference(multik_input(), **SCF_KWARGS)


@pytest.fixture(scope="package")
def sic_oracle() -> dict:
    return run_scf(sic_input(), **SIC_SCF_KWARGS)


@pytest.fixture(scope="package")
def sic_reference() -> dict:
    return run_reference(sic_input(), **SIC_SCF_KWARGS)


@pytest.fixture(scope="package")
def sigma_oracle() -> dict:
    return run_scf(si_input(), **SCF_KWARGS, smearing_sigma=SMEARING_SIGMA)


@pytest.fixture(scope="package")
def sigma_reference() -> dict:
    return run_reference(si_input(), **SCF_KWARGS, smearing_sigma=SMEARING_SIGMA)
