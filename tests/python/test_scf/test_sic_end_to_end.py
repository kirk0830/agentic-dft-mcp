"""SiC（zincblende）异核端到端硬门（任务卡 backlog/MS-12，ADR-0033 决策10）。

多物种 Python 面已由 H+Si（MS-11）证明；本卡把 **C.LDA.UPF**（ONCVPSP，LDA/NC/NLCC）加入
赝势集，用 **SiC 共价/极性键** 再加一类键合置信。SiC 价电子 ΣZ = 4(Si) + 4(C) = **8（偶）**
⇒ ``nspin=1`` 闭壳层（``energy == free_energy``，无需 smearing；区别 H+Si 奇电子 ``nspin=2``）。

独立锚点：

- 电荷中性：``charge == n_electrons == 8``；
- **ΣF≈0**：平移不变 ⇒ ``|Σ_a F_a| < 1e-6`` Hartree/Bohr（跨物种 Ewald 决策9 + KB + 局域装配一致）；
- **力 FD**：``validate_forces_fd`` 在位移构型上 ``h²`` 标度（σ=0 用 ``energy``）；
- **metadata names**：``pseudopotential == [Si.pz-n-nc.UPF, C.LDA.UPF]``（``list``/``dict`` 两态）；
- **抗变异**：错 ``species_index`` / 漏 Ewald → 力 FD fail。

截断依赖（理想位离散 ΣF 残差随共用截断下降，实测）：16 Ha→3.6e-7、20 Ha→3.5e-7、
24 Ha→7.6e-8、30 Ha→2.5e-9。取 **20 Ha**（余量 > 3×，仿 MS-11 成本量级）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_sic_end_to_end.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    calc_forces,
    calc_force_ewald,
    run_scf,
)
from adm.validation import (  # noqa: E402
    EV_PER_HARTREE_BOHR,
    ForceFiniteDifferenceResult,
    validate_forces_fd,
)
from adm.validation._force_finite_difference import _pp_names  # noqa: E402

from .conftest import PP_PATH, diamond_cell, si_input  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
C_PP_PATH = DATA_DIR / "C.LDA.UPF"

#: zincblende SiC 实验晶格常数（Å）。
SIC_LATTICE_ANGSTROM = 4.36
#: 异核共用截断（同时收敛 Si 与 C）；理想位 ΣF 实测 3.5e-7 < 1e-6（见模块 docstring 截断依赖）。
CUTOFF_HARTREE = 20.0
#: 紧 SCF：力差分把能量残差放大 1/2h。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 力 FD 两档步长（h 与 h/2）；位移量取带 x 分量，保力非零。
COARSE_STEP_ANGSTROM = 2e-2
FINE_STEP_ANGSTROM = 1e-2
#: 位移构型的原子位移（Å），仿 MS-11。
DISPLACEMENT_ANGSTROM = 0.05
#: 力 FD 容差（MS-11 同值；实测 ~3.4e-4 eV/Å）。
FORCE_TOLERANCE_EV_PER_ANGSTROM = 1e-2

_PP_LIST = [str(PP_PATH), str(C_PP_PATH)]
_PP_DICT = {"Si": str(PP_PATH), "C": str(C_PP_PATH)}
_CELL = diamond_cell(SIC_LATTICE_ANGSTROM)
_FRACTIONAL = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
_IDEAL_POSITIONS = np.array(_FRACTIONAL) @ _CELL


def _sic_input(pp_path: Any, positions: np.ndarray | None = None) -> dict:
    """SiC 输入 dict（``nspin=1`` + 20 Ha）；``positions=None`` 用分数坐标理想位。"""
    if positions is None:
        atoms = {"symbols": ["Si", "C"], "positions": _FRACTIONAL, "fractional": True}
    else:
        atoms = {"symbols": ["Si", "C"], "positions": np.asarray(positions).tolist()}
    return si_input(cutoff=CUTOFF_HARTREE, pp_path=pp_path, cell=_CELL, atoms=atoms)


def _displaced_positions() -> np.ndarray:
    """C 沿 x 位移 ``0.05 Å``（破位使力非零，与既有力 FD 构型同法）。"""
    positions = _IDEAL_POSITIONS.copy()
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    return positions


def _drop_ewald_forces(*args: Any, **kwargs: Any) -> np.ndarray:
    """抗变异：漏掉 Ewald 项（跨物种对丢失）。"""
    full = calc_forces(*args, **kwargs)
    return full - calc_force_ewald(args[0], args[1], args[-2], args[-1])


def _swap_species_index(*args: Any, **kwargs: Any) -> np.ndarray:
    """抗变异：错 species_index（Si 用 C 的形状因子、C 用 Si 的）。"""
    kwargs["species_index"] = np.asarray(kwargs["species_index"])[::-1].copy()
    return calc_forces(*args, **kwargs)


@pytest.fixture(scope="module")
def sic_scf() -> dict:
    return run_scf(_sic_input(_PP_LIST), **TIGHT_SCF)


@pytest.fixture(scope="module")
def sic_dict_scf() -> dict:
    return run_scf(_sic_input(_PP_DICT), **TIGHT_SCF)


@pytest.fixture(scope="module")
def shifted_config() -> dict:
    return _sic_input(_PP_LIST, _displaced_positions())


@pytest.fixture(scope="module")
def force_coarse(shifted_config: dict) -> ForceFiniteDifferenceResult:
    return validate_forces_fd(
        shifted_config,
        step_angstrom=COARSE_STEP_ANGSTROM,
        scf_kwargs=TIGHT_SCF,
        components=[(0, 0), (1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )


@pytest.fixture(scope="module")
def force_fine(shifted_config: dict) -> ForceFiniteDifferenceResult:
    return validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs=TIGHT_SCF,
        components=[(0, 0), (1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )


@pytest.mark.slow
def test_sic_scf_converges(sic_scf: dict) -> None:
    """异核 SCF 收敛、电荷中性、结果有限；ΣZ=8 偶 ⇒ ``nspin=1`` 闭壳层。"""
    result = sic_scf
    assert result["converged"] is True
    assert result["n_electrons"] == pytest.approx(8.0, abs=1e-12)
    assert result["charge"] == pytest.approx(8.0, abs=1e-8)
    assert np.isfinite(result["energy"]) and np.isfinite(result["free_energy"])
    assert result["energy"] == pytest.approx(result["free_energy"], abs=1e-12)
    assert np.all(np.isfinite(result["forces"]))
    assert np.all(np.isfinite(np.asarray(result["evals"])))
    assert result["rho_spin"] is None


@pytest.mark.slow
def test_sic_dict_pp_path_matches_list(sic_scf: dict, sic_dict_scf: dict) -> None:
    """``pp_path`` 多态：``dict`` 按符号映射与 ``list`` 逐位等价（能量/电荷/力一致）。"""
    assert sic_dict_scf["converged"] is True
    assert sic_dict_scf["charge"] == pytest.approx(sic_scf["charge"], abs=1e-10)
    assert sic_dict_scf["energy"] == pytest.approx(sic_scf["energy"], abs=1e-10)
    assert np.allclose(sic_dict_scf["forces"], sic_scf["forces"], atol=1e-8)


@pytest.mark.slow
def test_sic_net_force(sic_scf: dict) -> None:
    """**平移不变硬门**：``|Σ_a F_a| < 1e-6`` Hartree/Bohr（跨物种 Ewald 全局耦合决策9）。"""
    total = sic_scf["forces"].sum(axis=0)
    assert np.abs(total).max() < 1e-6, total


def test_c_pseudopotential_parses() -> None:
    """``read_upf`` 解析 C.LDA.UPF：z_valence=4.0 / functional LDA / NC / NLCC=T（与 Phase A 事实一致）。"""
    pseudopotential = read_upf(C_PP_PATH)
    header = pseudopotential["header"]
    assert header["element"] == "C"
    assert header["z_valence"] == pytest.approx(4.0, abs=1e-12)
    assert header["functional"] == "LDA"
    assert header["pseudo_type"] == "NC"
    assert header["core_correction"] is True
    assert header["relativistic"] == "scalar"


@pytest.mark.slow
def test_force_fd_ratio(force_coarse: ForceFiniteDifferenceResult,
                        force_fine: ForceFiniteDifferenceResult) -> None:
    """力 FD 通过且 ``h²`` 标度：实测 ``max dev`` 比 ~3.36（0.02 Å vs 0.01 Å；细步受 ~7e-7 噪声底抬高）。"""
    for result in (force_coarse, force_fine):
        assert result.passed is True
        assert result.scf_convergence["converged"] is True
        assert result.energy_quantity == "energy"
        assert result.max_abs_deviation_ev_per_angstrom < FORCE_TOLERANCE_EV_PER_ANGSTROM
    ratio = (
        force_coarse.max_abs_deviation_hartree_per_bohr
        / force_fine.max_abs_deviation_hartree_per_bohr
    )
    assert 3.0 < ratio < 5.0, ratio


@pytest.mark.slow
def test_force_metadata_names(force_fine: ForceFiniteDifferenceResult) -> None:
    """自描述 metadata 的 pseudopotential 对多物种是 names list（不是 ``str(list)`` garble）。"""
    metadata = force_fine.to_metadata()
    assert metadata["system"]["symbols"] == ["Si", "C"]
    assert metadata["system"]["pseudopotential"] == [PP_PATH.name, C_PP_PATH.name]
    assert isinstance(metadata["system"]["pseudopotential"], list)
    assert metadata["handles"]["pseudopotential"] == [PP_PATH.name, C_PP_PATH.name]
    json.dumps(metadata, allow_nan=False)


def test_pp_names_polymorphic() -> None:
    """``_pp_names`` 三态：str 逐位单名、list 逐位、dict 按 ``species_symbols`` 首现序。"""
    assert _pp_names(str(C_PP_PATH), ["C"]) == C_PP_PATH.name
    assert _pp_names(_PP_LIST, ["Si", "C"]) == [PP_PATH.name, C_PP_PATH.name]
    swapped = {"C": str(C_PP_PATH), "Si": str(PP_PATH)}
    assert _pp_names(swapped, ["Si", "C"]) == [PP_PATH.name, C_PP_PATH.name]


def test_ewald_loop_differs() -> None:
    """抗变异（决策9）：逐物种子集 Ewald loop 丢掉跨物种对，力与全局一次调用显著不同。"""
    positions_bohr = _displaced_positions() * BOHR_PER_ANGSTROM
    cell_bohr = _CELL * BOHR_PER_ANGSTROM
    charges = np.array([4.0, 4.0])
    global_force = calc_force_ewald(cell_bohr, positions_bohr, charges, 4.0 * CUTOFF_HARTREE)
    loop_force = np.zeros_like(global_force)
    for kappa in range(2):
        mask = np.arange(2) == kappa
        loop_force[mask] = calc_force_ewald(
            cell_bohr, positions_bohr[mask], charges[mask], 4.0 * CUTOFF_HARTREE
        )
    assert np.abs(global_force.sum(axis=0)).max() < 1e-12
    assert np.abs(global_force - loop_force).max() > 1e-3


@pytest.mark.slow
def test_ewald_drop_fails(shifted_config: dict) -> None:
    """抗变异：解析力漏 Ewald 项 → 力 FD 必须 fail（偏差 ~2.3 eV/Å）。"""
    result = validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs={**TIGHT_SCF, "calc_forces": _drop_ewald_forces},
        components=[(1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )
    assert result.passed is False
    assert result.max_abs_deviation_ev_per_angstrom > 0.1


@pytest.mark.slow
def test_swapped_index_fails(shifted_config: dict) -> None:
    """抗变异：错 species_index → 形状因子 scatter 到错原子，力 FD 必须 fail。"""
    result = validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs={**TIGHT_SCF, "calc_forces": _swap_species_index},
        components=[(1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )
    assert result.passed is False
    assert result.max_abs_deviation_ev_per_angstrom > 0.1
