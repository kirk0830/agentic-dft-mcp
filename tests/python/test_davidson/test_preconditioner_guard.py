"""Teter 预条件 + 广义 S≠I 通路 + 入参/秩亏护栏。

原 ``tests/python/test_davidson.py`` 的"Teter 预条件 / 广义 S ≠ I 通路 / 护栏"三段
（ADR-0028 §3 包化拆分，纯搬移：断言 / 容差 / 参数化 / skip 条件一字未改）。共享夹具与
小工具见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson/test_preconditioner_guard.py
"""

import numpy as np
import pytest

from .conftest import (
    ENERGY_TOLERANCE,
    MAX_ITERATIONS,
    NBANDS,
    TOL_DENSE,
    TOL_RESIDUAL,
    _closure,
    _orthonormal_subspace,
    _relative_error,
    _spd_overlap,
    davidson_module,
)

# --------------------------------------------------------------------------- Teter 预条件


def test_teter_preconditioner_matches_hartree_analytic(si_case):
    """Teter 解析钉：``P(x) = 1 + x + sqrt(1 + (x−1)²)``，``x = kinetic``（**Hartree** ``|G+k|²/2``）。

    - 与测试侧独立公式逐元素一致；
    - ``kinetic == 0.5·gk2``（Hartree，不吸收隔壁 Ry 约定）；
    - 非零 k 的 ``kinetic`` 与 Γ 的 ``|G|²/2`` 实质不同（k 偏移不是零）；
    - 若误用 Ry（``x = |G+k|²``，漏 1/2），``P`` 在球内大幅偏离（>50%）⇒ 解析钉抓得到。
    """
    for case in si_case["cases"]:
        basis = case["basis"]
        kinetic = basis["kinetic"]
        x = np.asarray(kinetic, dtype=np.float64)
        expected = 1.0 + x + np.sqrt(1.0 + (x - 1.0) ** 2)
        actual = davidson_module.teter_preconditioner(kinetic)
        assert actual.shape == kinetic.shape
        assert _relative_error(actual, expected) < 1e-15
        # Hartree 单位：kinetic = |G+k|²/2
        assert _relative_error(kinetic, 0.5 * basis["gk2"]) < 1e-14
        # Ry 误用（漏 1/2）在球内是实质差别，不是舍入
        ry_variant = 1.0 + 2.0 * x + np.sqrt(1.0 + (2.0 * x - 1.0) ** 2)
        assert np.max(np.abs(ry_variant / actual - 1.0)) > 0.5
    # k≠0 与 Γ 的动能确实不同（同一 G 分量上还差 |k|²/2 + G·k 项）
    nonzero_case = si_case["cases"][1]
    nonzero_basis = nonzero_case["basis"]
    gamma_equivalent = 0.5 * np.asarray(si_case["pws"]["g2"])[nonzero_basis["sphere_index"]]
    assert np.max(np.abs(nonzero_basis["kinetic"] - gamma_equivalent)) > 1e-2


def test_preconditioner_only_affects_rate_not_spectrum(monkeypatch, si_case):
    """预条件只影响收敛速率：换成 Ry 版 ``P(2x)`` 后本征值仍 == 稠密 golden。

    （RR 变分最优保证谱与预条件无关；这条把"预条件写错不应静默改谱"钉住，公式本身由解析钉管。）
    """
    case = si_case["cases"][0]
    basis = case["basis"]
    reference = np.linalg.eigh(case["dense_h"])[0]
    hartree_style = davidson_module.teter_preconditioner  # 先取原函数：替身内部要调它

    def ry_style(kinetic):
        return hartree_style(2.0 * np.asarray(kinetic))  # Ry 约定（漏 1/2）

    monkeypatch.setattr(davidson_module, "teter_preconditioner", ry_style)
    evals, _, _, niter, converged = davidson_module.davidson(
        _closure(case["dense_h"]),
        _orthonormal_subspace(basis["ng"], NBANDS, 20250727),
        NBANDS,
        basis["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()
    assert np.all(converged)
    assert niter < MAX_ITERATIONS
    assert _relative_error(evals, reference[:NBANDS]) < TOL_DENSE


# --------------------------------------------------------------------------- 广义 S ≠ I 通路


def test_generalized_apply_s_reaches_dense_generalized_spectrum(si_case):
    """``apply_s`` 提供的 ``S ≠ I``：解广义本征、残差含 ``Sψ``、Ritz 矢量 S-正交归一。

    ``apply_s`` 只是接口位（USPP 的 ``S ≠ I`` 算符不在本卡范围），故用合成 SPD 重叠把通路钉住：
    ``spsi_Ritz`` 必须来自**同一旋转**（缓存），否则残差错、收敛到错的谱。
    """
    case = si_case["cases"][0]
    dense_h = case["dense_h"]
    basis = case["basis"]
    ng = basis["ng"]
    overlap = _spd_overlap(ng, 20250728)
    chol = np.linalg.cholesky(overlap)
    inverse = np.linalg.inv(chol)
    reference = np.linalg.eigh(inverse @ dense_h @ inverse.conj().T)[0]
    calls = []

    def apply_s(vectors):
        calls.append(tuple(vectors.shape))
        return vectors @ overlap.T

    evals, psi, hpsi, niter, converged = davidson_module.davidson(
        _closure(dense_h),
        _orthonormal_subspace(ng, NBANDS, 20250729),
        NBANDS,
        basis["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
        apply_s=apply_s,
    )
    assert np.all(converged)
    assert niter < MAX_ITERATIONS
    assert len(calls) == niter  # 与 apply_h 同步：只对初始猜测与新方向调
    assert _relative_error(evals, reference[:NBANDS]) < TOL_DENSE
    # 与"当 S = I"的谱实质不同（scc 没有被硬编码成 I）
    assert np.max(np.abs(evals - np.linalg.eigh(dense_h)[0][:NBANDS])) > 1e-2
    # psi† S psi = I（广义本征的归一化约定）与本征方程残差 (H − εS)ψ
    spsi = psi @ overlap.T
    assert _relative_error(psi.conj() @ spsi.T, np.eye(NBANDS)) < 1e-10
    residual = hpsi - evals[:, None] * spsi
    assert np.max(np.abs(residual)) < TOL_RESIDUAL


# --------------------------------------------------------------------------- 护栏


def test_rejects_bad_arguments(si_case):
    """形状/参数/子空间上限非法尽早 ``ValueError``（不静默给出错误物理）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    dense_h = case["dense_h"]
    psi_init = _orthonormal_subspace(ng, NBANDS, 20250730)
    closure = _closure(dense_h)
    kinetic = basis["kinetic"]

    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init[0], NBANDS, kinetic)  # 一维猜测
    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init[:-1], NBANDS, kinetic)  # 行数 != nband
    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init, 0, kinetic)  # nband 非法
    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init, NBANDS, kinetic[:-1])  # kinetic 长度不符
    with pytest.raises(ValueError):  # ng < nband：平面波球装不下这么多带
        davidson_module.davidson(lambda v: v, _orthonormal_subspace(3, 4, 1), 4, np.ones(3))
    with pytest.raises(ValueError):  # 子空间上限倍数必须 >= 2（ndim=2）
        davidson_module.davidson(
            closure, psi_init, NBANDS, kinetic, expansion_factor=1, max_iterations=2
        )
    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init, NBANDS, kinetic, max_iterations=0)
    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init, NBANDS, kinetic, energy_tolerance=0.0)
    with pytest.raises(ValueError):  # nbase_x >= 全 PW 空间维（决策 6 护栏）
        davidson_module.davidson(
            closure, psi_init, NBANDS, kinetic, max_subspace=2 * NBANDS
        )


def test_rank_deficiency_raises(si_case):
    """扩增方向 Euclidean 范数 ``< 1e-12`` ⇒ ``ValueError``（决策 6：不静默给错误物理）。

    两种退化输入都被拦下：① 零算符（残差恒为零）；② 猜测**恰是**精确本征基（``Hψ = εψ``
    ⇒ 残差恒为零，即量子力学意义上的"已经解完"，但首轮按规则仍全部记为未收敛，
    故由秩亏护栏报错而不是静默跳过）。
    """
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    zero_operator = lambda vectors: np.zeros_like(vectors)
    with pytest.raises(ValueError):
        davidson_module.davidson(
            zero_operator,
            _orthonormal_subspace(ng, NBANDS, 20250731),
            NBANDS,
            basis["kinetic"],
            max_iterations=5,
        )
    _, evecs = np.linalg.eigh(case["dense_h"])
    exact = np.ascontiguousarray(evecs[:, :NBANDS].T)
    with pytest.raises(ValueError):
        davidson_module.davidson(
            _closure(case["dense_h"]), exact, NBANDS, basis["kinetic"], max_iterations=5
        )


