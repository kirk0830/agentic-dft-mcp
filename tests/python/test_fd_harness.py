"""力 FD 验证 harness 自测（任务卡 backlog/BL-fd-validation-harness）。

被测：``adm.validation.validate_forces_fd`` / ``ForceFiniteDifferenceResult.to_metadata``。
应力侧 ``validate_stress_fd`` 的冒烟 / metadata 覆盖在 ``tests/python/test_stress_analytic.py``
（16c-4a 解锁），本文件不再持有"Phase 2 占位"范围门。

期望值来源：全 SCF 总能中心差分是独立于解析推导的数值锚点（物理同 ``tests/python/test_forces.py``；
本文件**不动**该文件的 26 个既有测试）。本文件测的是"harness 是否正确地把这一对照包装成
config-agnostic + 自描述 metadata 的 affordance"：

- 多构型跑通（Γ-only / 2×2×2 MP / 压缩胞 / 单原子立方胞 / 分数坐标输入）并记录 max deviation；
- metadata schema 完整、单位正确、JSON 可序列化、affordances 有意义（golden 断言）；
- 锚点：理想位置力≈0、平移不变、单原子立方胞对称零力；
- 探针（抗变异）：解析力漏项 / 步长过大 / 容差过紧 / 未收敛 / stress 占位误用都能被抓到。

实测记录（abk-py，本卡，``h = 1e-4 Å``）：
  Γ-only 位移金刚石，全 6 分量：max|analytic−fd| ≈ 5.1e-7 eV/Å（与 SCF 自洽残余噪声同量级）
  Γ-only 压缩胞（5.0 Å）全 6 分量：≈ 1.5e-6 eV/Å
  2×2×2 MP 位移金刚石：分量 (0,0) ≈ 6.1e-2 eV/Å（离散泛函平移残差被 1/2h 放大），
      (1,0)/(1,1) ≈ 1e-5 eV/Å（既有 test_forces.py 记录同一事实）
  单原子 Si 立方胞 Γ：≈ 1.9e-8 eV/Å（解析力严格为零）
  压缩胞 5.0 Å 的 SCF 迭代数更多（~69），说明 harness 对任意构型工作而非焊死 5.43 Å。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import BOHR_PER_ANGSTROM, calc_force_ewald, calc_forces  # noqa: E402
from adm.validation import (  # noqa: E402
    EV_PER_HARTREE_BOHR,
    EV_PER_HARTREE_PER_BOHR3,
    ForceFiniteDifferenceResult,
    validate_forces_fd,
)

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0
DISPLACEMENT_ANGSTROM = 0.05


def ev_per_angstrom_to_hartree_per_bohr(value):
    """把可读的 eV/Å 容差换成内部 Hartree/Bohr。"""
    return value / EV_PER_HARTREE_BOHR


def diamond_cell_angstrom(lattice=LATTICE_ANGSTROM):
    half = lattice / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])


def diamond_positions_angstrom(lattice=LATTICE_ANGSTROM, displacement=DISPLACEMENT_ANGSTROM):
    cell = diamond_cell_angstrom(lattice)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    positions[1, 0] += displacement
    return positions


def make_config(cell, positions, kmesh=(1, 1, 1), symbols=("Si", "Si"), fractional=False):
    return {
        "cell": np.asarray(cell, dtype=np.float64),
        "atoms": {
            "symbols": list(symbols),
            "positions": np.asarray(positions, dtype=np.float64).reshape(-1, 3),
            "fractional": fractional,
        },
        "kmesh": list(kmesh),
        "cutoff": CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


def diamond_config(kmesh=(1, 1, 1), lattice=LATTICE_ANGSTROM):
    return make_config(
        diamond_cell_angstrom(lattice), diamond_positions_angstrom(lattice), kmesh=kmesh
    )


# ---- 多构型 harness 结果（module scope：SCF 昂贵，同一构型只验证一次） ---------------------


#: 全网格对照腿：本文件旧实测/golden 都按全网格采集（wave-26 S1 默认翻转后 run 默认走 ir-k）。
FULL_GRID_SCF = {"use_symmetry": False}


@pytest.fixture(scope="module")
def gamma_full_result():
    """Γ-only 位移金刚石：完整 6 分量，紧容差 1e-5 eV/Å（显式全网格腿）。"""
    return validate_forces_fd(
        diamond_config((1, 1, 1)),
        tolerance_hartree_per_bohr=ev_per_angstrom_to_hartree_per_bohr(1e-5),
        scf_kwargs=FULL_GRID_SCF,
    )


@pytest.fixture(scope="module")
def mp_result():
    """2×2×2 MP 位移金刚石：探 3 个分量（含已知离散噪声最大的 (0,0)），默认容差。"""
    return validate_forces_fd(
        diamond_config((2, 2, 2)),
        components=[(0, 0), (1, 0), (1, 1)],
        scf_kwargs=FULL_GRID_SCF,
    )


@pytest.fixture(scope="module")
def compressed_cell_result():
    """不同胞：压缩金刚石（5.0 Å）Γ-only 完整 6 分量。"""
    return validate_forces_fd(
        diamond_config((1, 1, 1), lattice=5.0),
        tolerance_hartree_per_bohr=ev_per_angstrom_to_hartree_per_bohr(1e-5),
        scf_kwargs=FULL_GRID_SCF,
    )


@pytest.fixture(scope="module")
def single_atom_result():
    """不同体系：单原子 Si 立方胞（对称零力），Γ-only 全 3 分量。"""
    config = make_config(
        np.eye(3) * 5.0, [[0.0, 0.0, 0.0]], symbols=("Si",)
    )
    return validate_forces_fd(
        config,
        tolerance_hartree_per_bohr=ev_per_angstrom_to_hartree_per_bohr(1e-5),
        scf_kwargs=FULL_GRID_SCF,
    )


@pytest.fixture(scope="module")
def gamma_component_result():
    """Γ-only 位移金刚石只查 (1,0)：metadata golden / 容差探针 / 平移锚点共用（省 SCF）。"""
    return validate_forces_fd(
        diamond_config((1, 1, 1)), components=[(1, 0)], scf_kwargs=FULL_GRID_SCF
    )


# ---- 多构型跑通 + 实测 max deviation ------------------------------------------------------


@pytest.mark.slow
def test_gamma_only_full_validation_passes(gamma_full_result):
    """Γ-only：全部 6 分量与解析力吻合到 1e-5 eV/Å，pass 且已收敛。"""
    result = gamma_full_result
    assert isinstance(result, ForceFiniteDifferenceResult)
    assert result.passed and result.scf_convergence["converged"]
    assert result.checked_components == tuple((atom, axis) for atom in range(2) for axis in range(3))
    assert result.analytic_force.shape == result.finite_difference_force.shape == (2, 3)
    assert np.all(np.isfinite(result.analytic_force))
    assert np.all(np.isfinite(result.finite_difference_force))
    # 实测 ~5.1e-7 eV/Å（见模块 docstring）；与 SCF 噪声底同量级。
    assert result.max_abs_deviation_ev_per_angstrom < 1e-5
    assert result.noise_floor["force_ev_per_angstrom"] < 1e-5
    assert result.energy_quantity == "energy"
    assert result.kmesh == (1, 1, 1)
    assert result.symmetry_enabled is False


@pytest.mark.slow
def test_mp_mesh_passes_with_default_tolerance_and_reports_discreteness(mp_result):
    """2×2×2 MP：默认容差 pass；离散噪声集中在 (0,0)，远高于 SCF 自洽噪声底。"""
    result = mp_result
    assert result.passed and result.scf_convergence["converged"]
    assert result.kmesh == (2, 2, 2)
    deviation = result.deviation * EV_PER_HARTREE_BOHR
    # 实测 (0,0) ≈ 6.1e-2、(1,0)/(1,1) ≈ 1e-5 eV/Å（离散泛函平移残差被 1/2h 放大）。
    assert deviation[0, 0] > 1e-3
    assert deviation[1, 0] < 1e-3 and deviation[1, 1] < 1e-3
    assert result.max_abs_deviation_ev_per_angstrom < 1e-1
    # 自洽噪声底（~1e-6 eV/Å）比离散误差小两个量级：metadata 能区分两者。
    assert result.noise_floor["force_ev_per_angstrom"] < 1e-4 < result.max_abs_deviation_ev_per_angstrom
    # 未检查分量显式是 NaN（不是伪造的零值）。
    assert np.isnan(result.deviation[0, 1]) and np.isnan(result.finite_difference_force[0, 2])


@pytest.mark.slow
def test_different_cell_passes(compressed_cell_result):
    """不同胞（压缩 5.0 Å）：config-agnostic，全 6 分量仍与解析力一致。"""
    result = compressed_cell_result
    assert result.passed and result.scf_convergence["converged"]
    assert result.max_abs_deviation_ev_per_angstrom < 1e-5
    # 压缩胞更难收敛（实测 ~69 次迭代），证明 harness 未焊死某组构型参数。
    assert result.scf_convergence["n_iterations"][0] > 40


@pytest.mark.slow
def test_single_atom_cubic_cell_force_vanishes(single_atom_result):
    """不同体系（单原子立方胞）：对称性给严格零力，解析力与 FD 都 ≈ 0。"""
    result = single_atom_result
    assert result.passed
    assert np.abs(result.analytic_force * EV_PER_HARTREE_BOHR).max() < 1e-10
    assert result.max_abs_deviation_ev_per_angstrom < 1e-5


@pytest.mark.slow
def test_fractional_input_is_supported():
    """config-agnostic：``atoms.fractional=True``（分数坐标）与笛卡尔输入等价。"""
    cell = diamond_cell_angstrom()
    fractional = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    fractional[1, 0] += DISPLACEMENT_ANGSTROM / LATTICE_ANGSTROM
    config = make_config(cell, fractional, symbols=("Si", "Si"), fractional=True)
    result = validate_forces_fd(
        config,
        components=[(1, 0)],
        tolerance_hartree_per_bohr=ev_per_angstrom_to_hartree_per_bohr(1e-5),
        scf_kwargs=FULL_GRID_SCF,
    )
    assert result.passed
    assert result.max_abs_deviation_ev_per_angstrom < 1e-5


# ---- 锚点（继承 test_forces.py 的物理） ---------------------------------------------------


@pytest.mark.slow
def test_ideal_positions_analytic_force_vanishes():
    """理想金刚石 Γ-only（点群闭合）：解析力 < 1e-3 eV/Å（离散残差），FD 给出同量级导数。"""
    cell = diamond_cell_angstrom()
    ideal = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    config = make_config(cell, ideal)
    result = validate_forces_fd(
        config,
        components=[(1, 0)],
        tolerance_hartree_per_bohr=ev_per_angstrom_to_hartree_per_bohr(1e-3),
        scf_kwargs=FULL_GRID_SCF,
    )
    assert result.passed
    assert np.abs(result.analytic_force * EV_PER_HARTREE_BOHR).max() < 1e-3


@pytest.mark.slow
def test_force_is_translation_invariant(gamma_component_result):
    """整体刚性平移不改变力：平移后的构型给出同一份解析力（同一 config 口径再验一次）。

    实测差 ~2.3e-5 Hartree/Bohr（≈1.2e-3 eV/Å，相对 1.46 eV/Å 的力是 1e-3 量级）：这是离散
    泛函在 FFT 网格上的平移残差（既有 ``test_translation_invariance_of_discrete_energy`` 钉住
    能量侧的同一事实），不是解析力公式错误——故锚点容差取 5e-3 eV/Å。
    """
    positions = diamond_positions_angstrom()
    shifted = positions + np.array([0.0137, -0.0211, 0.0089])
    translated = validate_forces_fd(
        make_config(diamond_cell_angstrom(), shifted),
        components=[(1, 0)],
        scf_kwargs=FULL_GRID_SCF,
    )
    np.testing.assert_allclose(
        translated.analytic_force,
        gamma_component_result.analytic_force,
        atol=ev_per_angstrom_to_hartree_per_bohr(5e-3),
        rtol=0.0,
        err_msg="analytic forces must be invariant under rigid translation (discrete residual)",
    )


def test_default_symmetry_flag_matches_the_driver_default():
    """不传 ``use_symmetry`` 时 harness 记录 ``run`` 的真实默认（wave-26 S1 起 True）。

    快速回归钉：未收敛也行（只查 metadata 旗标与 affordance，不查 pass）。
    """
    result = validate_forces_fd(
        diamond_config((1, 1, 1)), components=[(1, 0)], scf_kwargs={"max_iter": 1}
    )
    assert result.symmetry_enabled is True
    metadata = result.to_metadata()
    assert metadata["system"]["symmetry_enabled"] is True
    actions = [entry["action"] for entry in metadata["affordances"]]
    assert "account_for_symmetry_projection" in actions


@pytest.mark.slow
def test_symmetry_projection_is_reported_in_metadata():
    """``use_symmetry=True``：metadata 记录对称旗标，并给出"投影 vs 未投影 FD"的 affordance。"""
    cell = diamond_cell_angstrom()
    ideal = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    result = validate_forces_fd(
        make_config(cell, ideal),
        components=[(1, 0)],
        scf_kwargs={"use_symmetry": True},
    )
    metadata = result.to_metadata()
    assert metadata["system"]["symmetry_enabled"] is True
    actions = [entry["action"] for entry in metadata["affordances"]]
    assert "account_for_symmetry_projection" in actions
    # 理想位的离散残差 (~8e-4 eV/Å) 低于默认宽松门。
    assert result.passed


# ---- 自描述 metadata（golden：结构 / 字段 / 单位 / JSON / affordances） --------------------


def test_metadata_schema_golden(gamma_component_result):
    """固定构型 → metadata 结构/字段/单位/JSON/affordances 的 golden 断言（非数值弱化）。"""
    result = gamma_component_result
    metadata = result.to_metadata()
    assert set(metadata) == {
        "schema_version",
        "quantity",
        "symbol",
        "definition",
        "units",
        "system",
        "values",
        "verification",
        "affordances",
        "data_reuse",
        "handles",
    }
    assert metadata["schema_version"] == "adm.validation.force-finite-difference/v1"
    assert metadata["quantity"] == "force"
    assert metadata["units"] == {
        "force": "hartree/bohr",
        "force_secondary": "ev/angstrom",
        "energy": "hartree",
    }
    assert metadata["system"]["symbols"] == ["Si", "Si"]
    assert metadata["system"]["natom"] == 2
    assert metadata["system"]["kmesh"] == [1, 1, 1]
    assert metadata["system"]["pseudopotential"] == PP_PATH.name

    values = metadata["values"]
    for key in ("analytic_force", "finite_difference_force", "abs_deviation"):
        assert values[key]["units"] == "hartree/bohr"
        assert values[key]["shape"] == [2, 3]
    # 未检查的分量必须显式 null（"无值" ≠ "算出零"），检查过的分量是浮点。
    assert values["finite_difference_force"]["data"][0][0] is None
    assert values["abs_deviation"]["data"][0][0] is None
    assert isinstance(values["analytic_force"]["data"][1][0], float)
    assert values["analytic_force"]["data"][1][0] == pytest.approx(
        float(result.analytic_force[1, 0])
    )
    assert values["max_abs_deviation"]["hartree_per_bohr"] == pytest.approx(
        result.max_abs_deviation_hartree_per_bohr
    )

    verification = metadata["verification"]
    assert verification["method"] == "central finite difference of the total SCF energy"
    assert verification["energy_quantity"] == "energy"
    assert verification["step_angstrom"] == 1e-4
    assert verification["step_bohr"] == pytest.approx(1e-4 * BOHR_PER_ANGSTROM)
    assert verification["tolerance"]["ev_per_angstrom"] == pytest.approx(1e-1)  # 默认宽松门
    assert verification["tolerance"]["hartree_per_bohr"] == pytest.approx(
        ev_per_angstrom_to_hartree_per_bohr(1e-1)
    )
    assert verification["checked_components"] == [[1, 0]]
    # 数据复用 sense 的可核对形式：1 次参考 SCF + 每个分量 2 次扰动 SCF。
    assert verification["scf_runs"] == 1 + 2 * len(verification["checked_components"])
    assert verification["passed"] is True
    for key in ("tol_drho", "tol_energy", "max_iter", "converged", "n_iterations"):
        assert key in verification["scf_convergence"]
    for key in ("method", "energy_hartree", "force_hartree_per_bohr",
                "force_ev_per_angstrom", "interpretation"):
        assert key in verification["noise_floor"]

    affordances = metadata["affordances"]
    assert isinstance(affordances, list) and len(affordances) >= 4
    for entry in affordances:
        assert set(entry) == {"action", "rationale"}
        assert isinstance(entry["action"], str) and entry["action"]
        assert isinstance(entry["rationale"], str) and entry["rationale"]
    actions = {entry["action"] for entry in affordances}
    assert {"use_analytic_forces", "inspect_per_component_deviation",
            "compare_with_noise_floor", "validate_stress_fd"} <= actions

    assert set(metadata["data_reuse"]) == {
        "reference_scf", "perturbed_scf", "force_stress_sharing"
    }
    assert metadata["handles"]["force_kernel"] == "adm.scf.calc_forces"
    assert metadata["handles"]["scf_driver"] == "adm.scf.driver"

    # MCP-ready：严格 JSON（allow_nan=False 会拒绝 NaN/Infinity），且往返无损。
    serialized = json.dumps(metadata, allow_nan=False)
    assert json.loads(serialized)["verification"]["passed"] is True


@pytest.mark.slow
def test_failure_metadata_offers_repair_affordances(gamma_component_result):
    """把容差收紧到实测偏差以下：pass/fail 翻转，affordances 给出"不要信任解析力"的指引。"""
    tighter = gamma_component_result.max_abs_deviation_hartree_per_bohr / 10.0
    probe = validate_forces_fd(
        diamond_config((1, 1, 1)),
        components=[(1, 0)],
        tolerance_hartree_per_bohr=tighter,
        scf_kwargs=FULL_GRID_SCF,
    )
    assert probe.passed is False
    metadata = probe.to_metadata()
    assert metadata["verification"]["passed"] is False
    assert metadata["affordances"][0]["action"] == "do_not_trust_analytic_forces"


@pytest.mark.slow
def test_energy_quantity_follows_smearing():
    """``smearing_sigma > 0``：力是 Mermin 自由能 F 的导数，metadata 必须记 ``free_energy``。"""
    result = validate_forces_fd(
        diamond_config((1, 1, 1)),
        components=[(1, 0)],
        scf_kwargs={"smearing_sigma": 0.02, "max_iter": 20, "use_symmetry": False},
    )
    assert result.energy_quantity == "free_energy"
    metadata = result.to_metadata()
    assert metadata["verification"]["energy_quantity"] == "free_energy"
    # 只跑 20 次迭代必然未收敛：harness 不把未收敛结果判为 pass。
    assert result.scf_convergence["converged"] is False
    assert result.passed is False


# ---- 探针（抗变异） ----------------------------------------------------------------------


def _forces_without_ewald(*args, **kwargs):
    """注入点探针：故意漏掉 Ewald 项（解析力错），FD 仍来自真能量。"""
    full = calc_forces(*args, **kwargs)
    cell, positions, charges, cutoff = args[0], args[1], args[-2], args[-1]
    return full - calc_force_ewald(cell, positions, charges, cutoff)


@pytest.mark.slow
def test_missing_force_term_is_detected():
    """解析力漏一项（Ewald ~1.2 eV/Å）→ harness 必须 pass=False 且偏差显著。"""
    result = validate_forces_fd(
        diamond_config((1, 1, 1)),
        components=[(1, 0)],
        scf_kwargs={"calc_forces": _forces_without_ewald, "use_symmetry": False},
    )
    assert result.passed is False
    assert result.max_abs_deviation_ev_per_angstrom > 0.1
    assert result.to_metadata()["affordances"][0]["action"] == "do_not_trust_analytic_forces"


@pytest.mark.slow
def test_excessively_large_step_is_flagged():
    """步长过大（0.2 Å）引入高阶项误差 → 紧容差下 pass=False。"""
    result = validate_forces_fd(
        diamond_config((1, 1, 1)),
        components=[(1, 0)],
        step_angstrom=0.2,
        tolerance_hartree_per_bohr=ev_per_angstrom_to_hartree_per_bohr(1e-3),
        scf_kwargs=FULL_GRID_SCF,
    )
    assert result.passed is False
    assert result.max_abs_deviation_ev_per_angstrom > 1e-3
    assert result.step_angstrom == 0.2


def test_invalid_arguments_are_rejected():
    """输入边界：非正步长/容差、空或越界的 components 立即报错（不静默落默认）。"""
    config = diamond_config((1, 1, 1))
    with pytest.raises(ValueError):
        validate_forces_fd(config, step_angstrom=0.0)
    with pytest.raises(ValueError):
        validate_forces_fd(config, tolerance_hartree_per_bohr=-1.0)
    with pytest.raises(ValueError):
        validate_forces_fd(config, components=[])
    with pytest.raises(ValueError):
        validate_forces_fd(config, components=[(7, 0)])


def test_stress_unit_conversion_matches_ase():
    """单位换算钉死：1 Hartree/Bohr³ ≈ 183.6 eV/Å³（乘 ``BOHR_PER_ANGSTROM³``，非除）。

    ``BOHR_PER_ANGSTROM`` 是"每 Å 的 Bohr 数"，故 Bohr³ = Å³ / ``BOHR_PER_ANGSTROM³``；
    除以它会把因子反成 4.03（≈1/45），metadata 里的 eV/Å³ 次要单位随之错 45 倍。
    """
    from adm.ase import STRESS_TO_EV_PER_ANGSTROM3

    assert EV_PER_HARTREE_PER_BOHR3 == pytest.approx(183.63, rel=1e-3)
    assert EV_PER_HARTREE_PER_BOHR3 == pytest.approx(STRESS_TO_EV_PER_ANGSTROM3, rel=1e-12)
