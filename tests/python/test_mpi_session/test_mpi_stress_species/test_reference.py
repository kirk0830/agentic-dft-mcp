"""解析应力多物种 MPI 轨：腿 1/2/3（逐项 / 总装对照、归约指纹、G=0 对角与 ⑦）。

原 ``tests/python/test_mpi_session/test_mpi_stress_species.py`` 的腿 1/2/3 段（ADR-0028 §3
包化拆分，纯搬移：断言 / 容差 / 参数化 / 参考数据一字未改）。期望值来源与共享常量 / helper /
module-scope 夹具（``zincblende`` / ``h2si``）见包级 :mod:`conftest`。

运行（先导出伪根前缀，见 ``conftest.py`` 模块文档）：
    P=$HOME/data/micromamba/envs/adm-deps
    PATH=$P/bin:$PATH \\
    LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread \\
    OPAL_PREFIX=$P micromamba run -n abk-py python -m pytest \\
        tests/python/test_mpi_session/test_mpi_stress_species/test_reference.py
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf.stress_analytic import voigt

from .conftest import (
    ALL_RANKS,
    CASE_FIXTURES,
    FINGERPRINT_FLOOR,
    FINGERPRINT_RTOL,
    TERM_FLOOR,
    TERM_NAMES,
    TERM_RTOL,
    TOTAL_FLOOR,
    TOTAL_RTOL,
    TRAP_TOL,
    _tolerance,
)


# --------------------------------------------------- 腿 1：逐项 / 总装 vs 同批次 numpy 参考
@pytest.mark.parametrize("case_name", CASE_FIXTURES)
@pytest.mark.parametrize("ranks", ALL_RANKS)
@pytest.mark.parametrize("name", TERM_NAMES)
def test_term_matches_reference_on_identical_rows(request, case_name, ranks, name) -> None:
    """七项逐分量（Voigt 6）：同一批驻留行的 G/ρ/wfc 下，逐物种 RPC 原语必须复现 numpy 参考。"""
    case = request.getfixturevalue(case_name)[ranks]
    mine = voigt(np.asarray(case["terms"][name], dtype=np.float64))
    expected = voigt(np.asarray(case["expected_terms"][name], dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-6, f"{name}: 参考项恒为零 ⇒ 本对照没有区分度"
    deviation = float(np.max(np.abs(mine - expected)))
    tolerance = _tolerance(expected, TERM_RTOL[ranks], TERM_FLOOR)
    assert deviation < tolerance, (
        f"P={ranks} {case_name} {name}: |binding - reference| = {deviation:.3e} >= {tolerance:.3e}"
    )


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
@pytest.mark.parametrize("ranks", ALL_RANKS)
def test_total_matches_reference_total(request, case_name, ranks) -> None:
    """总装（含 ⑦）：七项之和逐分量一致（k 权重两侧各乘一次、逐物种三项各累加一次）。"""
    case = request.getfixturevalue(case_name)[ranks]
    mine = voigt(np.asarray(case["total"], dtype=np.float64))
    expected = voigt(np.asarray(case["expected_total"], dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-3, "参考总装恒为零 ⇒ 本对照没有区分度"
    deviation = float(np.max(np.abs(mine - expected)))
    tolerance = _tolerance(expected, TOTAL_RTOL[ranks], TOTAL_FLOOR)
    assert deviation < tolerance, (
        f"P={ranks} {case_name} total: |binding - reference| = {deviation:.3e} >= {tolerance:.3e}"
    )


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
@pytest.mark.parametrize("name", TERM_NAMES + ("nlcc",))
def test_term_matrices_are_symmetric(request, case_name, name) -> None:
    """``voigt_to_matrix`` 逐项给出对称 ``(3, 3)``（Voigt 6 是唯一真值，镜像不是独立分量）。"""
    case = request.getfixturevalue(case_name)[1]
    matrix = np.asarray(case["terms"].get(name, case["nlcc"]), dtype=np.float64)
    assert np.array_equal(matrix, matrix.T), name


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
@pytest.mark.parametrize("ranks", ALL_RANKS)
def test_production_entry_equals_term_assembly(request, case_name, ranks) -> None:
    """``calc_stress`` 是 ``stress_terms`` 的薄封装 ⇒ 同一 session 下两者必须逐位相同。"""
    case = request.getfixturevalue(case_name)[ranks]
    assert np.array_equal(case["production"], case["total"]), (
        f"P={ranks} {case_name}: calc_stress 与 stress_terms().total 不一致"
    )


# ------------------------------------------------------ 腿 2：归约指纹（P=2/4 vs P=1）
@pytest.mark.parametrize("case_name", CASE_FIXTURES)
@pytest.mark.parametrize("ranks", (2, 4))
def test_cross_rank_fingerprint_matches_single_rank(request, case_name, ranks) -> None:
    """逐 rank 部分和 → 全局 6 分量的归约不得引入偏差：P=2/4 vs P=1 的**装配增量** ≤ ``1e-12``。

    P>1 的 SCF 解本身与 P=1 差一点（Davidson 跨进程，``mpi_scf_cases`` 记录 ~1.2e-13 本征值差），
    那份差异在进应力核之前就存在，属**输入**差而非装配差。故本腿不比对"总装差"，而比对
    ``(装配差) - (参考差)``：两侧参考吃的是各自 session 的驻留行，把输入差原样带出来，
    减掉它剩下的才是归约/逐物种累加自身的误差（实测 ≤ 1e-13）。``input_gap`` 本身按 16c-4c
    先例的跨进程余量上限 ``1e-9`` 兜住，防止输入差悄悄膨胀成"用容差掩盖装配错"。
    """
    cases = request.getfixturevalue(case_name)
    mine = voigt(np.asarray(cases[ranks]["total"], dtype=np.float64))
    baseline = voigt(np.asarray(cases[1]["total"], dtype=np.float64))
    mine_reference = voigt(np.asarray(cases[ranks]["expected_total"], dtype=np.float64))
    base_reference = voigt(np.asarray(cases[1]["expected_total"], dtype=np.float64))
    assert float(np.max(np.abs(baseline))) > 1e-3, "P=1 总装恒为零 ⇒ 本对照没有区分度"
    input_gap = float(np.max(np.abs(mine_reference - base_reference)))
    assembly_gap = float(np.max(np.abs((mine - baseline) - (mine_reference - base_reference))))
    assert input_gap < 1e-9, (
        f"P={ranks} {case_name}: 跨进程 SCF 输入差 {input_gap:.3e} 超出 16c-4c 先例的 1e-9 余量"
    )
    tolerance = _tolerance(baseline, FINGERPRINT_RTOL[ranks], FINGERPRINT_FLOOR)
    assert assembly_gap < tolerance, (
        f"P={ranks} {case_name} vs P=1: 装配增量 = {assembly_gap:.3e} >= {tolerance:.3e}"
        f"（总装差 {float(np.max(np.abs(mine - baseline))):.3e}，输入差 {input_gap:.3e}）"
    )


# ------------------------------ 腿 3：G=0 对角（逐物种 E_loc,κ）与 ⑦ 跳过无芯物种
@pytest.mark.parametrize("case_name", CASE_FIXTURES)
def test_local_energy_decomposition_sums_to_scf_vloc(request, case_name) -> None:
    """``Σ_κ E_loc,κ`` 必须回到 SCF 的 ``energies["vloc"]``（逐物种分解没错位的判据）。"""
    case = request.getfixturevalue(case_name)[1]
    expected_slots = len(set(case["case"]["species_index"]))
    assert case["slots"] == expected_slots
    assert case["local_sum_error"] < 1e-12, (
        f"{case_name}: |Σ_κ E_loc,κ - vloc| = {case['local_sum_error']:.3e}"
    )


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
def test_local_diagonal_uses_per_species_energy(request, case_name) -> None:
    """G=0 对角陷阱：每物种都喂**总** ``E_loc`` 会让对角被放大 ``nspecies`` 倍。

    (a) 错值与正确装配差 ≥ ``1e-3``（有区分度）；(b) 正确装配与参考差在 house norm 判据内；
    (c) 差异只在**对角**（通量部分与 ``E_loc`` 无关）。
    """
    case = request.getfixturevalue(case_name)[1]
    correct = np.asarray(case["terms"]["local"], dtype=np.float64)
    expected = voigt(np.asarray(case["expected_terms"]["local"], dtype=np.float64))
    assert float(np.max(np.abs(voigt(correct) - expected))) < _tolerance(
        expected, TERM_RTOL[1], TERM_FLOOR
    )
    assert float(np.max(np.abs(case["wrong_local"] - correct))) > TRAP_TOL
    off_diagonal = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(off_diagonal, False)
    assert np.array_equal(case["wrong_local"][off_diagonal], correct[off_diagonal])


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
def test_nlcc_matches_reference_and_spares_coreless_species(request, case_name) -> None:
    """⑦ 逐物种：无 ``PP_NLCC`` 的物种贡献 0 且被跳过；有芯物种的贡献复现参考（house norm 判据）。"""
    case = request.getfixturevalue(case_name)[1]
    mine = voigt(np.asarray(case["nlcc"], dtype=np.float64))
    expected = voigt(np.asarray(case["expected_nlcc"], dtype=np.float64))
    assert float(np.max(np.abs(expected))) > 1e-6, "参考 ⑦ 恒为零 ⇒ 本对照没有区分度"
    deviation = float(np.max(np.abs(mine - expected)))
    tolerance = _tolerance(expected, TERM_RTOL[1], TERM_FLOOR)
    assert deviation < tolerance, (
        f"{case_name} ⑦: |binding - reference| = {deviation:.3e} >= {tolerance:.3e}"
    )
