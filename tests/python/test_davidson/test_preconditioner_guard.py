"""Teter 预条件 + 广义 S≠I 通路 + 入参/秩亏护栏。

原 ``tests/python/test_davidson.py`` 的"Teter 预条件 / 广义 S ≠ I 通路 / 护栏"三段
（ADR-0028 §3 包化拆分，纯搬移：断言 / 容差 / 参数化 / skip 条件一字未改）。共享夹具与
小工具见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson/test_preconditioner_guard.py
"""

import numpy as np
import pytest

from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE, FIRST_ROUND_EXACT_NORM

from .conftest import (
    ENERGY_TOLERANCE,
    MAX_ITERATIONS,
    NBANDS,
    TOL_DENSE,
    TOL_RESIDUAL,
    _apply_dense,
    _closure,
    _orthonormal_subspace,
    _relative_error,
    _spd_overlap,
    davidson_module,
)

#: warm-start 猜（上一代波函数）的典型逐带真残差档（Hartree）：≪ ``DEFAULT_RESIDUAL_TOLERANCE``
#: （1e-5）而 ≫ ``FIRST_ROUND_EXACT_NORM``（1e-12，精确本征基）——ADR-0083 D13 的判别窗口。
WARM_START_TARGET_RESIDUAL = 8e-6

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
    evals, _, _, niter, converged, _residual_norms = davidson_module.davidson(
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

    evals, psi, hpsi, niter, converged, residual_norms = davidson_module.davidson(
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
    assert np.allclose(
        residual_norms, np.sqrt(np.sum(np.abs(residual) ** 2, axis=1)), rtol=1e-12, atol=1e-15
    )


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
    with pytest.raises(ValueError):
        davidson_module.davidson(closure, psi_init, NBANDS, kinetic, residual_tolerance=0.0)
    with pytest.raises(ValueError):  # nbase_x >= 全 PW 空间维（决策 6 护栏）
        davidson_module.davidson(
            closure, psi_init, NBANDS, kinetic, max_subspace=2 * NBANDS
        )


def test_rank_deficiency_raises(si_case):
    """秩亏护栏语义（ADR-0083 D13）：残差 ~0 的退化输入判收敛；仅真正扩增时触发护栏。

    - ① 零算符（残差恒为零）与②猜测恰是精确本征基（``Hψ = εψ`` ⇒ 残差 ~0 < 首轮精确档）：
      首轮即判该带收敛（不再撞秩亏护栏），``niter == 1`` 且 ``residual_norms < tolR``；
    - ③ 真秩亏：残差未过门（~1.4e-4 ≫ tolR=1e-5）但预条件扩增方向范数 < 1e-12（动能极大）⇒
      ``ValueError``（决策 6 护栏不静默给错误物理）。
    """
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    zero_operator = lambda vectors: np.zeros_like(vectors)
    evals, _psi, _hpsi, niter, converged, residual_norms = davidson_module.davidson(
        zero_operator,
        _orthonormal_subspace(ng, NBANDS, 20250731),
        NBANDS,
        basis["kinetic"],
        max_iterations=5,
    )
    assert niter == 1
    assert np.all(converged)
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert np.all(evals == 0.0)

    _, evecs = np.linalg.eigh(case["dense_h"])
    exact = np.ascontiguousarray(evecs[:, :NBANDS].T)
    evals, _psi, _hpsi, niter, converged, residual_norms = davidson_module.davidson(
        _closure(case["dense_h"]), exact, NBANDS, basis["kinetic"], max_iterations=5
    )
    assert niter == 1
    assert np.all(converged)
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    reference = np.linalg.eigh(case["dense_h"])[0]
    assert _relative_error(evals, reference[:NBANDS]) < 1e-12

    # ③ 真秩亏：残差未过门但预条件后方向范数 < 1e-12 ⇒ ValueError。
    weight = 1e-8  # 最后一个分量 sqrt(weight) = 1e-4 ⇒ 残差 ~1.4e-4 ≫ tolR（1e-5）
    degenerate_guess = np.zeros((1, 4), dtype=np.complex128)
    degenerate_guess[0, 0] = np.sqrt(1.0 - weight)
    degenerate_guess[0, 3] = np.sqrt(weight)
    diagonal_h = np.diag([0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        davidson_module.davidson(
            _closure(diagonal_h),
            degenerate_guess,
            1,
            np.full(4, 1e12),
            max_iterations=5,
        )


def test_exact_eigenbasis_first_round_converges(si_case):
    """精确本征基猜测：首轮残差 ~0（< 首轮精确档）即判收敛（|Δε| 门首轮无 prev 视为过，D13）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    reference, evecs = np.linalg.eigh(case["dense_h"])
    exact = np.ascontiguousarray(evecs[:, :NBANDS].T)
    evals, _psi, _hpsi, niter, converged, residual_norms = davidson_module.davidson(
        _closure(case["dense_h"]),
        exact,
        NBANDS,
        basis["kinetic"],
        energy_tolerance=1e-10,
        max_iterations=MAX_ITERATIONS,
    )
    assert niter == 1
    assert np.all(converged)
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert _relative_error(evals, reference[:NBANDS]) < 1e-12


def test_residual_gate_is_independent_of_energy_delta(si_case):
    """残差门是独立有效判据：把 |Δε| 门放到恒过（1.0）仍由残差门决定收敛精度与轮数。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    reference = np.linalg.eigh(case["dense_h"])[0]
    loose = davidson_module.davidson(
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250732),
        NBANDS,
        basis["kinetic"],
        energy_tolerance=1.0,
        residual_tolerance=1e-6,
        max_iterations=MAX_ITERATIONS,
    )
    tight = davidson_module.davidson(
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250732),
        NBANDS,
        basis["kinetic"],
        energy_tolerance=1.0,
        residual_tolerance=1e-9,
        max_iterations=MAX_ITERATIONS,
    )
    assert np.all(loose[4]) and np.all(tight[4])
    assert np.all(loose[5] < 1e-6) and np.all(tight[5] < 1e-9)
    assert loose[3] < tight[3]
    assert _relative_error(tight[0], reference[:NBANDS]) < 1e-10
    # 达 max_iterations 仍有带未收敛 ⇒ 收敛位如实全 False（调用方据此判 NOT_CONVERGED）
    capped = davidson_module.davidson(
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250733),
        NBANDS,
        basis["kinetic"],
        max_iterations=1,
    )
    assert capped[3] == 1
    assert not np.any(capped[4])
    assert np.all(capped[5] > DEFAULT_RESIDUAL_TOLERANCE)


def test_warm_start_guess_does_not_converge_in_one_lazy_round(si_case):
    """warm-start 猜首轮**不**判收敛：精度由 ``|Δε|`` 门自第二轮驱动（ADR-0083 D13）。

    构造上一代波函数式猜测＝精确本征基 + 受控小扰动，逐带真残差标定到
    :data:`WARM_START_TARGET_RESIDUAL`（~8e-6：≪ ``DEFAULT_RESIDUAL_TOLERANCE``＝1e-5，
    但 ≫ ``FIRST_ROUND_EXACT_NORM``＝1e-12）。旧 D4 语义（首轮残差 < tolR 即收敛）会让它
    **1 轮 lazy 收敛**（固定在本征值后验误差 ~‖r‖²/gap、波函数角误差 ~‖r‖/gap 的猜测上）；
    D13 要求首轮只接受残差 ~0 ⇒ 必须进迭代（``niter >= 2``）并由 |Δε| 门把本征对精度恢复。
    """
    case = si_case["cases"][0]
    dense_h = case["dense_h"]
    basis = case["basis"]
    reference, evecs = np.linalg.eigh(dense_h)
    exact = np.ascontiguousarray(evecs[:, :NBANDS].T)
    rng = np.random.default_rng(20261225)
    direction = rng.normal(size=exact.shape) + 1j * rng.normal(size=exact.shape)
    direction /= np.sqrt(np.sum(np.abs(direction) ** 2, axis=1))[:, None]

    def guess_and_residuals(alpha):
        """受扰猜测（行归一）+ 测试侧独立的逐带真残差 ``‖Hψ − ⟨ψ|Hψ⟩ψ‖``。"""
        guess = exact + alpha * direction
        guess = guess / np.sqrt(np.sum(np.abs(guess) ** 2, axis=1))[:, None]
        applied = _apply_dense(dense_h, guess)
        quotient = np.real(np.sum(guess.conj() * applied, axis=1))
        return guess, np.sqrt(np.sum(np.abs(applied - quotient[:, None] * guess) ** 2, axis=1))

    # 残差对小扰动是 α 的一阶量：先在 α=1e-5 标定，再线性定到目标残差档。
    _, probe = guess_and_residuals(1e-5)
    guess, residuals = guess_and_residuals(1e-5 * WARM_START_TARGET_RESIDUAL / float(np.max(probe)))
    assert np.all(residuals > 1e3 * FIRST_ROUND_EXACT_NORM)  # 首轮精确档之外
    assert np.all(residuals < DEFAULT_RESIDUAL_TOLERANCE)  # 但在残差安全网之内（lazy 风险区）

    evals, _psi, _hpsi, niter, converged, residual_norms = davidson_module.davidson(
        _closure(dense_h), guess, NBANDS, basis["kinetic"], max_iterations=MAX_ITERATIONS
    )
    assert niter >= 2  # D13：warm-start 猜首轮不判收敛（旧 D4 下 niter == 1）
    assert niter < MAX_ITERATIONS
    assert np.all(converged)
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert _relative_error(evals, reference[:NBANDS]) < 1e-10


