"""wave-10/21a-fix：应力 FD harness 的逐腿收敛门（不收敛腿的 FD 标无效，禁当物理偏差报告）。

**被测**：``python/adm/validation/_stress_finite_difference.py`` 的收敛门——
``_sample_component`` 逐腿检查 SCF ``converged``（任一腿不收敛 ⇒ 该分量 FD 置 NaN），
``validate_stress_fd`` 的 ``verification.verdict`` 两态区分、``verification.components``
逐腿证据、无效分量排除出 worst 统计、全无效抛 ``RuntimeError``。

**期望值来源**

1. **两态区分（快，替身 SCF）**：monkeypatch ``_sample_component`` 直接给「腿收敛/不收敛」
   + FD 值，只测收敛门的编排语义（不依赖 SCF 数值）；解析侧仍走真实参考 SCF。
2. **真实病态构型（slow）**：Si₂ 金刚石 Γ-only、``nspin=2``、``ζ=0``（绝缘体）、LDA +
   Mermin 展宽 ``σ=0.02`` Ha——应变腿的杂隙 ≈ 3.9σ，占据被推到带簇上，SCF 混相极限环
   **不收敛**（21a 根因卡实测：comp2 两腿 300 代 drho 卡 3e-3）。**σ 须 ≪ 带隙**，否则 FD
   腿振荡（``.qoder/docs/tasks/backlog/BL-stress-spin-smear-fd.md``）。
3. **健康回归（slow）**：同构型 ``σ=0.005`` Ha（≪ 带隙）全闭合 ⇒ ``verdict="ok"``。

**为什么 20 Ha**：与 21a 根因实验同截断（``chunkB-legs`` 脚本口径），偏差量级可对账。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import adm  # noqa: E402
from adm.scf import libxc  # noqa: E402
from adm.validation import _stress_finite_difference as harness  # noqa: E402
from adm.validation import validate_stress_fd  # noqa: E402
from adm.validation._scf_defaults import (  # noqa: E402
    DEFAULT_SCF_KWARGS,
    NSPIN2_PBE_TOL_DRHO_FLOOR,
    default_scf_kwargs,
)

#: ``validate_stress_fd`` 内部起 ``Session``，缺扩展时 ``ThreadsSession`` 构造即抛 ImportError
#: （python-pure CI 层不构建 C++）⇒ 整文件挂模块级 skip（同 ``gpu_cases`` 的 ``adm._core`` 探针口径）。
_HAS_CORE = getattr(adm, "_core", None) is not None

pytestmark = pytest.mark.skipif(
    not _HAS_CORE,
    reason="缺 C++ 扩展 adm._core（validate_stress_fd 需要 Session；python-pure 层不构建扩展）",
)

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：端到端用例跳过
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
PBE_PP_PATH = DATA_DIR / "Si_ONCV_PBE-1.0.upf"

LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 20.0
STRAIN_STEP = 1e-3
#: validate_stress_fd 只支持显式 use_symmetry=False（参考环全 MP 网格 k 序；wave-26 S1 翻转默认后）。
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11, "use_symmetry": False}
#: 21a 根因实验的紧 SCF 口径（``σ`` 由各用例给；``use_symmetry=False`` 才能按 k 序捕获波函数）。
ZETA0_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11,
             "use_nlcc": False, "use_symmetry": False}


def _diamond_config(nspin=1):
    """金刚石理想位（两原子都坐落反演中心 ⇒ 解析力恒为 0，应力即几何全导数）。"""
    half = LATTICE_ANGSTROM / 2.0
    config = {
        "cell": np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]),
        "atoms": {"symbols": ["Si", "Si"],
                  "positions": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    if nspin == 2:
        config["nspin"] = 2
        config["initial_magnetization"] = [0.0, 0.0]
    return config


def _leg(sign, converged, n_iterations=12, drho=1e-12):
    return {"sign": float(sign), "converged": bool(converged),
            "n_iterations": int(n_iterations), "drho": float(drho),
            "energy_residual": 1e-13}


def _fake_sampler(values, converged):
    """替身 ``_sample_component``：按下标给「腿是否收敛」与 FD 值（只测收敛门编排）。"""
    def sampler(config, geometry, index, step, options, energy_key):
        ok = bool(converged[index])
        legs = [_leg(+1.0, ok), _leg(-1.0, ok)]
        return (float(values[index]) if ok else float("nan")), {
            "converged": ok,
            "legs": legs,
            "n_iterations": [leg["n_iterations"] for leg in legs],
            "energy_residual": 1e-13,
        }
    return sampler


# ------------------------------------------------------------- 两态区分（替身 SCF，快）
def test_validate_stress_fd_rejects_missing_use_symmetry():
    """守卫读 ``run`` 真实默认（wave-26 S1 起 True）：缺 ``use_symmetry=False`` 显式旗标即拒绝。

    参考环（reference_scf）只有全 MP 网格路径，FD 腿（run）默认已走 ir-k；不显式关会让两条腿
    不同 k 集（静默错配）。守卫在任何 SCF 之前报 ValueError。
    """
    with pytest.raises(ValueError, match="use_symmetry"):
        validate_stress_fd(
            _diamond_config(), step_strain=STRAIN_STEP, components=(0,)
        )


def test_default_tol_drho_noise_floor_only_for_nspin2_pbe(monkeypatch):
    """F2 产品契约（ADR-0082 D13/D9）：默认 ``tol_drho`` 仅 nspin2×pbe 放到噪声地板 1e-8。

    地板根因 = libxc 7.2.1 ``GGA_C_PBE`` 在 ζ=0 给上下通道 ≤1 ulp 不对称 ⇒ 磁化通道残差地板
    ~2.5e-9（``tol_drho=1e-11`` 在该组合下不可达）。其他 ``(nspin, xc)`` 组合保持 1e-11，
    ``tol_energy`` 不变，调用方显式 ``scf_kwargs`` 仍逐键覆盖默认。
    """
    assert DEFAULT_SCF_KWARGS["tol_drho"] == 1e-11
    assert NSPIN2_PBE_TOL_DRHO_FLOOR == 1e-8
    for nspin, xc in ((1, "lda_pz"), (1, "pbe"), (2, "lda_pz")):
        assert default_scf_kwargs(nspin, xc)["tol_drho"] == 1e-11
    resolved = default_scf_kwargs(2, "pbe")
    assert resolved["tol_drho"] == NSPIN2_PBE_TOL_DRHO_FLOOR
    assert resolved["tol_energy"] == DEFAULT_SCF_KWARGS["tol_energy"]

    # 接线：validate_stress_fd 确实把该解析结果喂给 SCF 关键字（替身采样器回传 options）。
    captured: dict = {}

    def sampler(config, geometry, index, step, options, energy_key):
        captured.clear()
        captured.update(options)
        return 0.0, {"converged": True, "legs": [_leg(+1.0, True), _leg(-1.0, True)],
                     "n_iterations": [1, 1], "energy_residual": 1e-13}

    monkeypatch.setattr(harness, "_sample_component", sampler)
    config = _diamond_config(nspin=2)
    config["xc"] = "pbe"
    config["pp_path"] = str(PBE_PP_PATH)
    result = validate_stress_fd(
        config, step_strain=STRAIN_STEP,
        scf_kwargs={"max_iter": 1, "use_symmetry": False}, components=(0,),
    )
    assert captured["tol_drho"] == NSPIN2_PBE_TOL_DRHO_FLOOR
    metadata = result.to_metadata()
    assert metadata["verification"]["scf_convergence"]["tol_drho"] == (
        NSPIN2_PBE_TOL_DRHO_FLOOR)
    # 显式 scf_kwargs 覆盖默认（给什么用什么，地板不是强制的）。
    validate_stress_fd(
        config, step_strain=STRAIN_STEP,
        scf_kwargs={"max_iter": 1, "use_symmetry": False, "tol_drho": 1e-10}, components=(0,),
    )
    assert captured["tol_drho"] == 1e-10


def test_leg_not_converged_invalidates_component_and_skips_worst(monkeypatch):
    """不收敛腿 ⇒ 该分量 FD=None、status=leg_not_converged，且**不入** worst 统计。

    同一次运行里 comp0 收敛但超差、comp2 不收敛：verdict 必须报收敛失败（不是物理超差），
    worst 只反映 comp0 的有效偏差。
    """
    monkeypatch.setattr(harness, "_sample_component",
                        _fake_sampler({0: 0.0, 2: 0.0}, {0: True, 2: False}))
    result = validate_stress_fd(
        _diamond_config(), step_strain=STRAIN_STEP, tolerance_hartree_per_bohr3=1e-9,
        scf_kwargs=dict(TIGHT_SCF), components=(0, 2),
    )
    assert not result.passed
    assert result.verdict == harness.STATUS_LEG_NOT_CONVERGED
    assert result.invalid_components == (2,)
    # 无效分量：FD 显式无效态（NaN）+ 证据齐全（n_iterations / drho）。
    assert np.isnan(result.finite_difference_stress[2, 2])
    record = result.component_status[2]
    assert record["status"] == harness.STATUS_LEG_NOT_CONVERGED
    assert record["fd_stress"] is None and record["abs_deviation"] is None
    for leg in record["legs"]:
        assert leg["converged"] is False
        assert leg["n_iterations"] > 0 and leg["drho"] is not None
    # 有效分量自身超差：状态照实记录，但总 verdict 仍归因于收敛失败。
    assert result.component_status[0]["status"] == harness.STATUS_TOLERANCE_EXCEEDED
    expected_worst = abs(float(result.analytic_stress[0, 0]))
    assert expected_worst > 1e-6  # 构型确有可测应力（对照有区分度）
    worst = result.max_abs_deviation_hartree_per_bohr3
    assert np.isfinite(worst) and worst == pytest.approx(expected_worst, rel=1e-12)
    # metadata 是 JSON-ready 的，且两态 + 证据 + 指路可供性都在。
    metadata = json.loads(json.dumps(result.to_metadata()))
    verification = metadata["verification"]
    assert verification["verdict"] == "leg_not_converged"
    assert verification["verdict_meaning"]
    assert verification["invalid_components"] == [2]
    assert metadata["values"]["finite_difference_stress"][2][2] is None
    assert metadata["values"]["abs_deviation"][2][2] is None
    assert metadata["values"]["max_abs_deviation"]["hartree_per_bohr3"] == pytest.approx(
        expected_worst, rel=1e-12)
    # wave-10/21b：nspin=1/LDA 走驻留密度行批次，metadata 显式标口径（可区分重枚举旧口径）。
    assert metadata["system"]["g_sphere_source"] == harness.G_SPHERE_RESIDENT
    assert metadata["system"]["g_sphere_meaning"]
    actions = [entry["action"] for entry in metadata["affordances"]]
    assert "fix_scf_convergence_before_judging_stress" in actions
    assert "reduce_smearing_sigma_below_band_gap" in actions


def test_converged_but_over_tolerance_reports_tolerance_exceeded(monkeypatch):
    """腿都收敛、偏差真超容差 ⇒ verdict=tolerance_exceeded（与收敛失败两态可区分）。"""
    monkeypatch.setattr(harness, "_sample_component", _fake_sampler({0: 0.0}, {0: True}))
    result = validate_stress_fd(
        _diamond_config(), step_strain=STRAIN_STEP, tolerance_hartree_per_bohr3=1e-6,
        scf_kwargs=dict(TIGHT_SCF), components=(0,),
    )
    assert not result.passed
    assert result.verdict == harness.STATUS_TOLERANCE_EXCEEDED
    assert result.invalid_components == ()
    assert result.component_status[0]["status"] == harness.STATUS_TOLERANCE_EXCEEDED
    assert np.isfinite(result.finite_difference_stress[0, 0])
    metadata = json.loads(json.dumps(result.to_metadata()))
    assert metadata["verification"]["verdict"] == "tolerance_exceeded"
    assert metadata["verification"]["invalid_components"] == []
    actions = [entry["action"] for entry in metadata["affordances"]]
    assert actions[0] == "do_not_trust_analytic_stress"
    assert "reduce_smearing_sigma_below_band_gap" not in actions


def test_all_components_unconverged_raises_with_smearing_advice(monkeypatch):
    """全分量无效 ⇒ 无可信偏差可报告：显式 RuntimeError，并给 σ ≪ 带隙 的指路。"""
    monkeypatch.setattr(harness, "_sample_component", _fake_sampler({2: 0.0}, {2: False}))
    with pytest.raises(RuntimeError, match="smearing_sigma"):
        validate_stress_fd(_diamond_config(), step_strain=STRAIN_STEP,
                           scf_kwargs=dict(TIGHT_SCF), components=(2,))


# ----------------------------------------------------------------- 健康构型回归（真实 SCF）
def test_healthy_no_smearing_component_is_valid_and_passes():
    """无展宽健康构型：逐腿收敛、FD 有效、worst 入统计、verdict=ok（真实 SCF，单分量）。"""
    result = validate_stress_fd(
        _diamond_config(), step_strain=STRAIN_STEP, scf_kwargs=dict(TIGHT_SCF),
        components=(0,),
    )
    assert result.passed, f"max|analytic-fd| = {result.max_abs_deviation_hartree_per_bohr3:.3e}"
    assert result.verdict == harness.STATUS_OK
    assert result.invalid_components == ()
    record = result.component_status[0]
    assert record["status"] == harness.STATUS_OK
    assert all(leg["converged"] for leg in record["legs"])
    assert np.isfinite(result.finite_difference_stress[0, 0])
    assert 0.0 < result.max_abs_deviation_hartree_per_bohr3 <= 1e-3
    metadata = result.to_metadata()
    assert metadata["verification"]["verdict"] == "ok"
    assert metadata["affordances"][0]["action"] == "use_analytic_stress"


# ------------------------------------------------- 真实病态构型：ζ=0 绝缘体 + 大 σ（slow）
@pytest.mark.slow
@pytest.mark.timeout(1800)
@needs_libxc
def test_zeta0_insulator_with_large_smearing_marks_shear_component_invalid():
    """Si₂ ζ=0 + ``σ=0.02`` Ha：comp2 两腿不收敛 ⇒ FD 无效、verdict=leg_not_converged。

    根因（21a）：杂隙 ≈ 3.9σ，占据 0.90/0.15，应变腿间混相极限环；该分量的 3.76e-3 是
    振荡幅度**不是**物理偏差——收敛门必须把它排除出 worst，而不是当偏差报告。
    """
    config = _diamond_config(nspin=2)
    result = validate_stress_fd(
        config, step_strain=STRAIN_STEP, scf_kwargs=dict(ZETA0_SCF, smearing_sigma=0.02),
        components=(0, 2),
    )
    assert not result.passed
    assert result.verdict == harness.STATUS_LEG_NOT_CONVERGED
    assert result.invalid_components == (2,)
    assert np.isnan(result.finite_difference_stress[2, 2])
    record = result.component_status[2]
    assert record["status"] == harness.STATUS_LEG_NOT_CONVERGED
    assert record["fd_stress"] is None and record["abs_deviation"] is None
    assert all(leg["converged"] is False for leg in record["legs"])
    assert all(leg["drho"] is not None and leg["drho"] > 1e-8 for leg in record["legs"])
    # comp0（体变）在此构型仍收敛：worst 只统计它，不含 comp2 的垃圾数字。
    assert result.component_status[0]["status"] == harness.STATUS_OK
    worst = result.max_abs_deviation_hartree_per_bohr3
    assert np.isfinite(worst) and worst < 1e-3
    print(f"[zeta0 sigma=0.02] comp0 deviation = {worst:.3e}, comp2 腿 drho = "
          f"{[leg['drho'] for leg in record['legs']]}")


@pytest.mark.slow
@pytest.mark.timeout(1800)
@needs_libxc
def test_zeta0_insulator_with_small_smearing_closes_all_components():
    """同构型 ``σ=0.005`` Ha（≪ 带隙）：全部腿收敛、偏差闭合，verdict=ok。

    ``tol_drho=1e-9``（不是 1e-11）：该构型在 1e-11 下腿会停在 drho~1e-10 撞 ``max_iter``
    ——**严格收敛门如实标无效**（残差 >> tol 的定义未满足），这里用与精度相称的 tol 让腿真正
    收敛，从而检验"健康构型不被门误杀"这一面（偏差实测 ~1e-7 档，远低于 1e-3 门）。
    """
    config = _diamond_config(nspin=2)
    options = dict(ZETA0_SCF, smearing_sigma=0.005, tol_drho=1e-9)
    result = validate_stress_fd(
        config, step_strain=STRAIN_STEP, scf_kwargs=options, components=(0, 1, 2),
    )
    assert result.verdict == harness.STATUS_OK
    assert result.invalid_components == ()
    assert result.passed, f"max|analytic-fd| = {result.max_abs_deviation_hartree_per_bohr3:.3e}"
    assert all(result.component_status[index]["status"] == harness.STATUS_OK
               for index in (0, 1, 2))
    print(f"[zeta0 sigma=0.005] max|analytic-fd| = "
          f"{result.max_abs_deviation_hartree_per_bohr3:.3e}")
