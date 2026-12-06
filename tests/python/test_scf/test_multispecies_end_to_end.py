"""多物种（H+Si）端到端硬门（任务卡 backlog/MS-11，ADR-0033 决策10/A19）。

守卫移除后 ``run_scf`` 首次跑通异核 H+Si，并用**独立锚点**证明物理正确：

- 电荷中性：``charge == n_electrons == ΣZ = 1 + 4 = 5``；
- **ΣF≈0**：平移不变 ⇒ ``|Σ_a F_a| < 1e-6`` Hartree/Bohr（跨物种 Ewald 全局耦合〔决策9〕+ KB +
  局域装配一致性的强积分检验）；
- **力 FD**：``validate_forces_fd`` 在位移构型上纯 ``h²`` 标度（h 与 h/2 的 max dev 比 ≈4）；
- **应力 FD**：``calc_stress`` 的 h 收敛（1e-3 vs 5e-4）+ 静水压 ``−Tr(σ)/3`` vs 体积缩放
  ``−dE/dV``（异核无立方对称锚点，跳过）。

**裁决（诚实记录）**：H+Si 价电子 ΣZ = 5（奇）⇒ ``nspin=1`` 的闭壳层校验在
``_check_occupied_bands`` 直接拒绝（既有语义，``test_spin_magnetization`` 钉住），故本卡用
``nspin=2`` + ``smearing_sigma > 0``（Mermin free energy；harness / ``calc_stress`` 自动取
``free_energy``）。截断取 20 Ha：异核共用截断须同时收敛 H（参考 12）与 Si（参考 8），且 20 Ha
下理想位的离散 ΣF 残差实测 ~6.05e-7 < 1e-6（12 Ha 时 ~1.9e-6、16 Ha 时 ~1.4e-6，均为 FFT/基组
平移残差，见 MS-11 报告）。

成本：力 FD 10 次 SCF + 应力 FD 24 次 SCF + 锚点/变异探针 ~10 次；module-scope fixture 各算一次，
勿与 pytest 全门并发跑。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_multispecies_end_to_end.py
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    calc_forces,
    calc_force_ewald,
    calc_stress,
    run_scf,
)
from abk.validation import (  # noqa: E402
    EV_PER_HARTREE_BOHR,
    ForceFiniteDifferenceResult,
    validate_forces_fd,
)
from abk.validation._force_finite_difference import _pp_names  # noqa: E402

from .conftest import (  # noqa: E402
    H_PP_PATH,
    PP_PATH,
    SI_LATTICE_ANGSTROM,
    diamond_cell,
    si_input,
)
from .test_input_contract import hsi_input  # noqa: E402

#: 异核共用截断：同时收敛 H（参考 12 Ha）与 Si（参考 8 Ha），且理想位离散 ΣF < 1e-6。
CUTOFF_HARTREE = 20.0
#: 奇数电子（5）的开壳层 SCF 需分数占据（Mermin free energy）。
SMEARING_SIGMA = 0.02
#: 紧 SCF：力/应力差分把能量残差放大 1/2h。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 力 FD 的两档步长（h 与 h/2）；位移量取带 x 分量，保力非零。
COARSE_STEP_ANGSTROM = 2e-2
FINE_STEP_ANGSTROM = 1e-2
#: 位移构型的原子位移（Å），仿 ``test_fd_harness.diamond_positions_angstrom``。
DISPLACEMENT_ANGSTROM = 0.05
#: 力 FD 容差（比 harness 的 config-agnostic 默认更紧：实测 ~6.6e-4 eV/Å）。
FORCE_TOLERANCE_EV_PER_ANGSTROM = 1e-2
STRAIN_STEP = 1e-3
FINE_STRAIN_STEP = 5e-4
PRESSURE_STEP = 1e-3

_PP_PATH = [str(H_PP_PATH), str(PP_PATH)]
_CELL = diamond_cell(SI_LATTICE_ANGSTROM)
_FRACTIONAL = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
_IDEAL_POSITIONS = _FRACTIONAL @ _CELL


def _hsi_config(pp_path: Any, positions: np.ndarray | None = None) -> dict:
    """H+Si 输入 dict（``nspin=2`` + 20 Ha）；``positions=None`` 用分数坐标理想位。"""
    if positions is None:
        return hsi_input(pp_path=pp_path, cutoff=CUTOFF_HARTREE, nspin=2)
    return si_input(
        cutoff=CUTOFF_HARTREE,
        nspin=2,
        pp_path=pp_path,
        atoms={"symbols": ["H", "Si"], "positions": np.asarray(positions).tolist()},
    )


def _displaced_positions() -> np.ndarray:
    """Si 沿 x 位移 ``0.05 Å``（破位使力非零，与既有力 FD 构型同法）。"""
    positions = _IDEAL_POSITIONS.copy()
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    return positions


def _hsi_scf_options() -> dict[str, Any]:
    return {**TIGHT_SCF, "smearing_sigma": SMEARING_SIGMA}


def _calc_hsi_stress(strain_step: float) -> np.ndarray:
    """H+Si 理想位在给定应变步长的 FD 应力（Hartree/Bohr³）。"""
    return calc_stress(
        _CELL,
        _IDEAL_POSITIONS,
        ["H", "Si"],
        kmesh=[1, 1, 1],
        cutoff=CUTOFF_HARTREE,
        xc="lda_pz",
        pp_path=_PP_PATH,
        strain_step=strain_step,
        scf_options=_hsi_scf_options(),
        input_options={"nspin": 2},
    )


def _calc_eos_pressure() -> float:
    """独立锚点：体积缩放两点差分的 ``P = −dE/dV``（Hartree/Bohr³，取 free_energy）。"""
    volume = float(abs(np.linalg.det(_CELL))) * BOHR_PER_ANGSTROM**3
    energies = []
    for sign in (1.0, -1.0):
        scale = 1.0 + sign * PRESSURE_STEP
        result = run_scf(
            si_input(
                cutoff=CUTOFF_HARTREE,
                nspin=2,
                pp_path=_PP_PATH,
                cell=_CELL * scale,
                atoms={
                    "symbols": ["H", "Si"],
                    "positions": (_IDEAL_POSITIONS * scale).tolist(),
                },
            ),
            **_hsi_scf_options(),
        )
        assert result["converged"]
        energies.append(float(result["free_energy"]))
    return -(energies[0] - energies[1]) / (2.0 * PRESSURE_STEP * 3.0 * volume)


def _drop_ewald_forces(*args: Any, **kwargs: Any) -> np.ndarray:
    """抗变异：漏掉 Ewald 项（等于逐物种子集 loop 丢掉跨物种对）。"""
    full = calc_forces(*args, **kwargs)
    return full - calc_force_ewald(args[0], args[1], args[-2], args[-1])


def _swap_species_index(*args: Any, **kwargs: Any) -> np.ndarray:
    """抗变异：错 species_index（H 用 Si 的形状因子、Si 用 H 的）。"""
    kwargs["species_index"] = np.asarray(kwargs["species_index"])[::-1].copy()
    return calc_forces(*args, **kwargs)


@pytest.fixture(scope="module")
def hsi_scf() -> dict:
    return run_scf(_hsi_config(_PP_PATH), **_hsi_scf_options())


@pytest.fixture(scope="module")
def shifted_config() -> dict:
    return _hsi_config(_PP_PATH, _displaced_positions())


@pytest.fixture(scope="module")
def force_coarse(shifted_config: dict) -> ForceFiniteDifferenceResult:
    return validate_forces_fd(
        shifted_config,
        step_angstrom=COARSE_STEP_ANGSTROM,
        scf_kwargs={"smearing_sigma": SMEARING_SIGMA},
        components=[(0, 0), (1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )


@pytest.fixture(scope="module")
def force_fine(shifted_config: dict) -> ForceFiniteDifferenceResult:
    return validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs={"smearing_sigma": SMEARING_SIGMA},
        components=[(0, 0), (1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )


@pytest.fixture(scope="module")
def stress_coarse() -> np.ndarray:
    return _calc_hsi_stress(STRAIN_STEP)


@pytest.fixture(scope="module")
def stress_fine() -> np.ndarray:
    return _calc_hsi_stress(FINE_STRAIN_STEP)


@pytest.fixture(scope="module")
def eos_pressure() -> float:
    return _calc_eos_pressure()


def test_hsi_scf_converges(hsi_scf: dict) -> None:
    """异核 SCF 收敛、电荷中性、结果有限（守卫移除后的首次端到端真 SCF）。"""
    result = hsi_scf
    assert result["converged"] is True
    assert result["n_electrons"] == pytest.approx(5.0, abs=1e-12)
    assert result["charge"] == pytest.approx(5.0, abs=1e-8)
    assert np.isfinite(result["energy"]) and np.isfinite(result["free_energy"])
    assert np.all(np.isfinite(result["forces"]))
    assert np.all(np.isfinite(np.asarray(result["evals"])))
    # nspin=2（奇数电子走开壳层）：通道密度在、无播种时磁矩自洽为 0。
    assert result["rho_spin"] is not None and result["rho_spin"].shape[-1] == 2
    assert result["total_moment"] == pytest.approx(0.0, abs=1e-8)


def test_hsi_net_force(hsi_scf: dict) -> None:
    """**平移不变硬门**：``|Σ_a F_a| < 1e-6`` Hartree/Bohr（跨物种 Ewald 全局耦合决策9）。"""
    total = hsi_scf["forces"].sum(axis=0)
    assert np.abs(total).max() < 1e-6, total


def test_force_fd_ratio(force_coarse: ForceFiniteDifferenceResult,
                        force_fine: ForceFiniteDifferenceResult) -> None:
    """力 FD 通过且纯 ``h²`` 标度：h 与 h/2 的 max dev 比 ≈4（0.02 Å vs 0.01 Å）。"""
    for result in (force_coarse, force_fine):
        assert result.passed is True
        assert result.scf_convergence["converged"] is True
        assert result.energy_quantity == "free_energy"
        assert result.max_abs_deviation_ev_per_angstrom < FORCE_TOLERANCE_EV_PER_ANGSTROM
    ratio = (
        force_coarse.max_abs_deviation_hartree_per_bohr
        / force_fine.max_abs_deviation_hartree_per_bohr
    )
    assert 3.2 < ratio < 4.8, ratio


def test_force_metadata_names(force_fine: ForceFiniteDifferenceResult) -> None:
    """自描述 metadata 的 pseudopotential 对多物种是 names list（不是 ``str(list)`` garble）。"""
    metadata = force_fine.to_metadata()
    assert metadata["system"]["symbols"] == ["H", "Si"]
    assert metadata["system"]["pseudopotential"] == [H_PP_PATH.name, PP_PATH.name]
    assert isinstance(metadata["system"]["pseudopotential"], list)
    assert metadata["handles"]["pseudopotential"] == [H_PP_PATH.name, PP_PATH.name]
    json.dumps(metadata, allow_nan=False)


def test_pp_names_polymorphic() -> None:
    """``_pp_names`` 三态：str 逐位单名、list 逐位、dict 按 ``species_symbols`` 首现序。"""
    assert _pp_names(str(PP_PATH), ["Si"]) == PP_PATH.name
    assert _pp_names(_PP_PATH, ["H", "Si"]) == [H_PP_PATH.name, PP_PATH.name]
    swapped = {"Si": str(PP_PATH), "H": str(H_PP_PATH)}
    assert _pp_names(swapped, ["H", "Si"]) == [H_PP_PATH.name, PP_PATH.name]


def test_stress_h_convergence(stress_coarse: np.ndarray, stress_fine: np.ndarray) -> None:
    """应力对称、有限、非零，且 h = 1e-3 与 5e-4 的六分量一致。"""
    for stress in (stress_coarse, stress_fine):
        assert stress.shape == (3, 3)
        assert np.array_equal(stress, stress.T)
        assert np.all(np.isfinite(stress))
        assert np.abs(stress).max() > 1e-4
    assert np.abs(stress_coarse - stress_fine).max() < 1e-7


def test_stress_hydrostatic_eos(stress_coarse: np.ndarray, eos_pressure: float) -> None:
    """**独立锚点**：``−Tr(σ)/3`` 必须等于体积缩放两点差分 ``P = −dE/dV``（异核无立方锚点）。"""
    hydrostatic = -float(np.trace(stress_coarse)) / 3.0
    assert hydrostatic == pytest.approx(eos_pressure, abs=1e-8)


def test_ewald_loop_differs() -> None:
    """抗变异（决策9）：逐物种子集 Ewald loop 丢掉跨物种对，力与全局一次调用显著不同。"""
    positions_bohr = _displaced_positions() * BOHR_PER_ANGSTROM
    cell_bohr = _CELL * BOHR_PER_ANGSTROM
    charges = np.array([1.0, 4.0])
    global_force = calc_force_ewald(cell_bohr, positions_bohr, charges, 4.0 * CUTOFF_HARTREE)
    loop_force = np.zeros_like(global_force)
    for kappa in range(2):
        mask = np.arange(2) == kappa
        loop_force[mask] = calc_force_ewald(
            cell_bohr, positions_bohr[mask], charges[mask], 4.0 * CUTOFF_HARTREE
        )
    assert np.abs(global_force.sum(axis=0)).max() < 1e-12
    assert np.abs(global_force - loop_force).max() > 1e-3


def test_ewald_drop_fails(shifted_config: dict) -> None:
    """抗变异：解析力漏 Ewald 项 → 力 FD 必须 fail（偏差 ~0.3 eV/Å）。"""
    result = validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs={"smearing_sigma": SMEARING_SIGMA, "calc_forces": _drop_ewald_forces},
        components=[(1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )
    assert result.passed is False
    assert result.max_abs_deviation_ev_per_angstrom > 0.1


def test_swapped_index_fails(shifted_config: dict) -> None:
    """抗变异：错 species_index → 形状因子 scatter 到错原子，力 FD 必须 fail。"""
    result = validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs={"smearing_sigma": SMEARING_SIGMA, "calc_forces": _swap_species_index},
        components=[(1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )
    assert result.passed is False
    assert result.max_abs_deviation_ev_per_angstrom > 0.1


def test_nspecies1_single_runs() -> None:
    """守卫只影响多物种：``nspecies==1`` 在移除后仍正常跑通（逐位门见 test_pp_species_bag）。"""
    result = run_scf(si_input(), max_iter=200)
    assert result["converged"] is True
    assert result["n_electrons"] == pytest.approx(8.0, abs=1e-12)
    assert result["charge"] == pytest.approx(8.0, abs=1e-8)
    assert np.all(np.isfinite(result["forces"]))
