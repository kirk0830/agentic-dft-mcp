"""自旋 / GGA / 多物种的解析应力全 SCF 闭环（slow）。

原 ``tests/python/test_stress_spin_gga.py`` 的"全 SCF 闭环"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参数化 / 参考数据一字未改）。期望值来源与共享常量 / helper 见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga/test_closed_loop.py -m slow
"""

import numpy as np
import pytest

from adm.io import read_upf
from adm.scf.stress_analytic import calc_stress_analytic, stress_state_from_reference
from adm.scf.stress_multispecies import species_tables_list
from adm.scf.stress_run import reference_scf_with_wfc
from adm.validation import validate_stress_fd

from .conftest import (
    ALL_COMPONENTS,
    FLAT_TABLES,
    GGA_CUTOFF_HARTREE,
    GGA_SCF,
    GOLDEN_TOL,
    LDA_H_PP,
    LDA_SI_PP,
    LOOP_TOL,
    PBE_SI_PP,
    SI_LATTICE_ANGSTROM,
    SPIN_LDA_SCF,
    STRAIN_STEP,
    needs_libxc,
)


# ------------------------------------------------------------------------ 全 SCF 闭环
def _diamond_cell(length_angstrom):
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def _si_pbe_config(nspin=1):
    config = {
        "cell": _diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {"symbols": ["Si", "Si"],
                  "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": GGA_CUTOFF_HARTREE,
        "xc": "pbe",
        "pp_path": str(PBE_SI_PP),
    }
    if nspin == 2:
        config["nspin"] = 2
        config["initial_magnetization"] = [0.0, 0.0]
    return config


def _spin_lda_config():
    """H+Si 金刚石位（5 个价电子 ⇒ 开壳层，需 Mermin 分数占据；与 18a 偶数电子构型互补）。"""
    return {
        "cell": _diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {"symbols": ["H", "Si"],
                  "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": GGA_CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": [str(LDA_H_PP), str(LDA_SI_PP)],
        "nspin": 2,
    }


LOOP_CASES = {
    "spin_lda_h_si": (_spin_lda_config(), SPIN_LDA_SCF),
    "gga_nspin1_si": (_si_pbe_config(1), GGA_SCF),
    "gga_nspin2_si": (_si_pbe_config(2), GGA_SCF),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(LOOP_CASES), ids=sorted(LOOP_CASES))
@needs_libxc
def test_validate_stress_fd_closed_loop_for_spin_and_gga(name):
    """解析 vs 全 SCF 中心差分 ≤ ``1e-3``（六分量全查），且闭环能分辨 GGA 通量量级。

    自旋 LDA 的 ``energy_key`` 是 Mermin 自由能（``smearing_sigma > 0``），GGA 是总能。
    """
    config, options = LOOP_CASES[name]
    result = validate_stress_fd(config, step_strain=STRAIN_STEP,
                                components=ALL_COMPONENTS, scf_kwargs=options)
    deviation = result.max_abs_deviation_hartree_per_bohr3
    print(f"[closed-loop] {name}: max|analytic-fd| = {deviation:.3e} Hartree/Bohr^3")
    assert result.passed, f"{name}: max|analytic-fd| = {deviation:.3e} >= {LOOP_TOL:.1e}"
    assert deviation <= LOOP_TOL
    assert deviation > 0.0  # 两条腿枚举的 G 球不同（截断工程偏差，非公式误差）
    expected_key = "free_energy" if options.get("smearing_sigma") else "energy"
    assert result.energy_quantity == expected_key
    metadata = result.to_metadata()
    assert metadata["system"]["spin_polarised"] is (config.get("nspin", 1) == 2)
    assert metadata["system"]["xc_functional"] == config["xc"]
    assert metadata["verification"]["scf_convergence"]["nspin"] == config.get("nspin", 1)
    assert metadata["handles"]["reference_scf"] == "adm.session.reference_scf"
    assert metadata["system"]["g_sphere_source"] == "resident_density_rows"


@pytest.mark.slow
@needs_libxc
@pytest.mark.parametrize("name", ["gga_nspin1_si", "gga_nspin2_si"],
                         ids=["gga_nspin1_si", "gga_nspin2_si"])
def test_closed_loop_resolves_the_gga_flux_term(name):
    """闭环偏差比通量项小两个量级以上：去掉通量后偏差放大到通量量级（通量被 FD 钉死）。"""
    config, options = LOOP_CASES[name]
    result, _ = reference_scf_with_wfc(config, **options)
    stress = calc_stress_analytic(stress_state_from_reference(None, result, use_nlcc=False))
    assert np.max(np.abs(stress.xc_flux)) > 1e-5  # 通量项确实非零（不是"两边都为零"的空断言）
    closed = validate_stress_fd(config, step_strain=STRAIN_STEP,
                                components=ALL_COMPONENTS, scf_kwargs=options)
    finite_difference = closed.finite_difference_stress
    with_flux = np.max(np.abs(stress.total - finite_difference))
    without_flux = np.max(np.abs(stress.total - stress.xc_flux - finite_difference))
    assert with_flux <= LOOP_TOL
    print(f"[flux pinned] {name}: with flux {with_flux:.3e} / without flux {without_flux:.3e}")
    assert without_flux > 100.0 * with_flux
    # 缺的正是通量项：去掉通量后的偏差回到 |xc_flux| 的量级（不是恰好抵掉）。
    assert without_flux >= 0.5 * float(np.max(np.abs(stress.xc_flux)))


def _split_species(state, count=2):
    """把单物种扁平 state 拆成 ``count`` 个物种的表示（同一份赝势，逐原子一物种）。"""
    tables = species_tables_list([read_upf(str(PBE_SI_PP))], use_nlcc=False)
    split = {key: value for key, value in state.items() if key not in FLAT_TABLES}
    split["species"] = [dict(bag) for bag in tables * count]
    split["species_index"] = np.arange(state["positions"].shape[0]) % count
    return split


@pytest.mark.slow
@needs_libxc
def test_multispecies_gga_closed_loop():
    """多物种 × GGA：逐物种循环与 GGA 项正交（直积）；本地同构建拆分不变性哨兵 + FD 闭环保真。

    ``tests/data`` 只有一份 PBE 赝势（``Si_ONCV_PBE-1.0.upf``），故"多物种"取同一赝势的两物种表示
    （每个原子一物种）：④⑤⑦ 走逐物种循环，③ 走 GGA 对角+通量，两者无共享状态。若逐物种循环
    误用总结构因子 / 总 ``E_loc`` / 全原子 KB，拆物种后的总装必然偏离单物种值。

    拆分不变性的诚实口径：这里是**本地同构建拆分不变性哨兵**——同核不同物种循环分组
    （单物种扁平 state vs ``_split_species`` 拆逐原子一物种）并非代数恒等，分组噪声在同机
    同 libxc 构建下确定性，但**非跨机逐位声明**（旧 docstring「逐位不变」无跨机证据，已勘误）。
    本机实测 ``max|single.total - multiple.total| = 7.264e-18``（见下方 print，@slow 不进三轨），
    纯绝对 ``GOLDEN_TOL = 1e-12`` 判据保留，裕度 ≫3×（ADR-0050 A1.1① 不适用：本地哨兵非对消量）。
    """
    config = _si_pbe_config(1)
    result, _ = reference_scf_with_wfc(config, **GGA_SCF)
    flat = stress_state_from_reference(None, result, use_nlcc=False)
    split = _split_species(flat)
    single = calc_stress_analytic(flat)
    multiple = calc_stress_analytic(split)
    assert np.max(np.abs(single.total - multiple.total)) < GOLDEN_TOL
    for name in ("xc", "local", "nonlocal_kb", "nlcc"):
        assert not np.any(np.abs(getattr(multiple, name) - getattr(single, name)) > GOLDEN_TOL), name
    assert np.max(np.abs(multiple.xc_flux)) > 1e-5
    closed = validate_stress_fd(config, step_strain=STRAIN_STEP,
                                components=ALL_COMPONENTS, scf_kwargs=GGA_SCF)
    assert closed.passed
    deviation = float(np.nanmax(np.abs(multiple.total - closed.finite_difference_stress)))
    print(f"[multispecies gga] max|single-split| = "
          f"{np.max(np.abs(single.total - multiple.total)):.3e}, "
          f"max|analytic-fd| = {deviation:.3e} Hartree/Bohr^3")
    assert deviation <= LOOP_TOL
