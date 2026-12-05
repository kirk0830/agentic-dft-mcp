"""Rayleigh-Ritz numpy CPU 硬门：稠密 golden / 旋转不变量 / 厄米对称化 / 广义 S≠I / hpsi 组合 / 入参守卫。

原 ``tests/python/test_rayleigh_ritz.py`` 的"稠密 golden 硬门 / 旋转不变量 / 厄米对称化探针 /
广义 S ≠ I / 与 wave-4/01 hpsi 组合 / 入参守卫"各段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参数化 / fixture 数据一字未改）。共享夹具与小工具见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_rayleigh_ritz/test_dense_golden.py
"""

import numpy as np
import pytest

from abk.scf import hamiltonian as hn
from abk.scf.linear_algebra import diagonalize

from .conftest import (
    NBANDS,
    TOL_DENSE,
    TOL_IDENTITY,
    _apply_dense,
    _generalized_eigh_reference,
    _orthonormal_subspace,
    _relative_error,
    _spd_overlap,
    rr,
)

# --------------------------------------------------------------------------- 稠密 golden 硬门


def test_full_subspace_matches_dense_eigh(any_case):
    """``nstart = ng`` + ``psi = I`` + ``hpsi = Hᵀ`` ⇒ ``hcc = H``、``scc = I`` ⇒ evals = eigh(H)。

    这是最锐利的钉：子空间退化成整个世界（酉矩阵旋转不改变谱），任何约定错误（收缩维、转置、
    取最高而非最低、旋转 conj）都会让本征值偏离稠密 ``eigh``。``nband`` 取满谱与截断各一次。
    """
    for case in any_case["cases"]:
        basis = case["basis"]
        ng = basis["ng"]
        dense_h = case["dense_h"]
        assert np.max(np.abs(dense_h - dense_h.conj().T)) < 1e-12 * np.max(np.abs(dense_h))
        reference = np.linalg.eigh(dense_h)[0]
        subspace = np.eye(ng, dtype=np.complex128)
        applied = np.ascontiguousarray(dense_h.T)
        for nband in (NBANDS, ng):
            evals, psi_rotated, hpsi_rotated, vcc = rr.rayleigh_ritz(subspace, applied, nband)
            assert evals.shape == (nband,)
            assert psi_rotated.shape == hpsi_rotated.shape == (nband, ng)
            assert vcc.shape == (ng, nband)
            assert evals.dtype == np.float64
            assert psi_rotated.dtype == hpsi_rotated.dtype == np.complex128
            assert _relative_error(evals, reference[:nband]) < TOL_DENSE
            # 满谱时本征值必须**升序**（取最高 nband 的变异实现会在这里翻车）
            assert np.all(np.diff(evals) >= -1e-12)


def test_exact_subspace_reproduces_dense_eigenvalues(any_case):
    """子空间 = 稠密最低 ``nstart`` 本征矢 ⇒ Ritz 值 == 真本征值（子空间包含不变量）。"""
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        reference, evecs = np.linalg.eigh(dense_h)
        nstart = 12
        assert nstart < ng
        subspace = np.ascontiguousarray(evecs[:, :nstart].T)
        applied = _apply_dense(dense_h, subspace)
        evals, _, _, _ = rr.rayleigh_ritz(subspace, applied, nstart)
        assert _relative_error(evals, reference[:nstart]) < TOL_DENSE


def test_variational_upper_bound_random_subspace(any_case):
    """变分原理：随机正交子空间的 Ritz 值 **≥** 真本征值（``nstart < ng``），且严格大于最小者。

    抗变异：任何"低估"（例如把 ``hcc`` 的厄米化写成减号、或旋转/求解错位）都会破上界。
    """
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        reference = np.linalg.eigh(dense_h)[0]
        nstart = 6
        subspace = _orthonormal_subspace(ng, nstart, 20250701)
        applied = _apply_dense(dense_h, subspace)
        evals, _, _, _ = rr.rayleigh_ritz(subspace, applied, nstart)
        scale = float(np.max(np.abs(reference[:nstart])))
        assert np.all(evals >= reference[:nstart] - TOL_DENSE * scale)
        # 随机 6 维子空间不可能正好包含最低 6 个本征矢：最大 Ritz 值必须明显高于真值
        assert evals[-1] - reference[nstart - 1] > 1e-3 * scale


def test_subspace_basis_invariance(any_case):
    """子空间**基底无关**：``psi → R·psi``（R 可逆）、``hpsi → R·hpsi`` 时谱不变。

    抗变异：把 ``hcc`` 写成 ``psi†ψ``（漏 H）、或用 ``vcc`` 而非 ``vccᵀ`` 旋转都会破坏此不变性。
    """
    case = any_case["cases"][-1]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    nstart, nband = 7, 4
    subspace = _orthonormal_subspace(ng, nstart, 20250702)
    applied = _apply_dense(dense_h, subspace)
    rng = np.random.default_rng(20250703)
    rotation = np.eye(nstart) + 0.2 * (
        rng.normal(size=(nstart, nstart)) + 1j * rng.normal(size=(nstart, nstart))
    )
    evals = rr.rayleigh_ritz(subspace, applied, nband)[0]
    evals_rotated = rr.rayleigh_ritz(rotation @ subspace, rotation @ applied, nband)[0]
    assert _relative_error(evals_rotated, evals) < TOL_DENSE


# --------------------------------------------------------------------------- 旋转不变量


def test_rotation_orthonormal_rayleigh_quotient_and_hpsi(any_case):
    """旋转三条恒等式（同一批数组内部）：正交归一、Rayleigh 商、``hpsi_rotated = H·psi_rotated``。

    - ``psi_rotated† psi_rotated = vcc† scc vcc = I``（NCPP 下 scc = ψ†ψ = I）；
    - ``evals = diag(psi_rotated† hpsi_rotated)``（Rayleigh 商，Hartree）；
    - ``hpsi_rotated`` 必须是**同一旋转下的 Hψ**：即等于 ``H·psi_rotated``（旋转与线性算符可交换）。
      抗变异：旋转用 ``vcc.conj().T`` 时正交归一与 Rayleigh 商同时破。
    """
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        nstart, nband = 9, 5
        subspace = _orthonormal_subspace(ng, nstart, 20250704)
        applied = _apply_dense(dense_h, subspace)
        evals, psi_rotated, hpsi_rotated, vcc = rr.rayleigh_ritz(subspace, applied, nband)
        gram = psi_rotated.conj() @ psi_rotated.T
        assert _relative_error(gram, np.eye(nband)) < TOL_IDENTITY
        quotient = np.diag(psi_rotated.conj() @ hpsi_rotated.T)
        assert _relative_error(quotient, evals) < TOL_IDENTITY
        assert np.max(np.abs(quotient.imag)) < TOL_IDENTITY * np.max(np.abs(evals))
        # vcc 自身在本征方程下必须是酉的（scc ≈ I 的 NCPP 情形）
        assert _relative_error(vcc.conj().T @ vcc, np.eye(nband)) < TOL_IDENTITY
        assert _relative_error(vcc.T @ applied, hpsi_rotated) < TOL_IDENTITY
        assert _relative_error(hpsi_rotated, _apply_dense(dense_h, psi_rotated)) < TOL_DENSE


def test_rotation_is_eigenbasis_of_dense_hamiltonian(any_case):
    """满谱且 ``psi = I`` 时 ``psi_rotated`` 的每一行都是稠密 ``H`` 的本征矢（本征方程残差）。

    逐列比本征矢在**简并子空间**里没有意义（任意基都合法，Γ 点价带就是简并的），故这里钉
    本征方程残差 ``H·v − ε·v``，并在谱有间隙（``ε_{nband} − ε_{nband−1}`` 明显）时再比两子空间的
    相交矩阵奇异值（全 1 ⇒ 子空间相同）。这一条抓"旋转用 ``vcc.conj().T``"与"取最高 nband"。
    """
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        reference, evecs = np.linalg.eigh(dense_h)
        evals, psi_rotated, _, _ = rr.rayleigh_ritz(
            np.eye(ng, dtype=np.complex128), np.ascontiguousarray(dense_h.T), NBANDS
        )
        assert _relative_error(evals, reference[:NBANDS]) < TOL_DENSE
        residual = _apply_dense(dense_h, psi_rotated) - evals[:, None] * psi_rotated
        assert np.max(np.abs(residual)) < TOL_DENSE * np.max(np.abs(psi_rotated))
        scale = float(np.max(np.abs(reference[:NBANDS])))
        if reference[NBANDS] - reference[NBANDS - 1] > 1e-6 * scale:
            intersect = evecs[:, :NBANDS].conj().T @ psi_rotated.T
            singular = np.linalg.svd(intersect, compute_uv=False)
            assert np.max(np.abs(singular - 1.0)) < 1e-8


# --------------------------------------------------------------------------- 厄米对称化探针


def test_subspace_matrices_are_hermitized(monkeypatch):
    """``hcc``/``scc`` 必须先厄米对称化再交给 ``diagonalize``（非对称输入被显式对称化）。

    构造：行正交归一的 ``psi`` 加上刻意非厄米的原始乘积（``spsi = Tᵀ·psi``、``hpsi = Aᵀ·psi``
    ⇒ 原始 ``scc = T``、``hcc = A``）。断言 ``diagonalize`` 收到的是 ``0.5(T+T†)`` / ``0.5(A+A†)``
    （逐元素），且原始矩阵的非厄米度确实可观（否则本用例无鉴别力）。

    抗变异：漏厄米对称化时 ``eigh`` 只读一个三角，非对称部分被静默丢弃——本用例直接抓这个。
    """
    ng = 40
    nstart = 4
    subspace = _orthonormal_subspace(ng, nstart, 20250705)
    rng = np.random.default_rng(20250706)
    target_h = rng.normal(size=(nstart, nstart)) + 1j * rng.normal(size=(nstart, nstart))
    raw = rng.normal(size=(nstart, nstart)) + 1j * rng.normal(size=(nstart, nstart))
    # 厄米部分正定（scc 必须正定）+ 保留可观的反厄米部分（否则"漏对称化"也会碰巧通过）
    target_s = 6.0 * np.eye(nstart) + 0.1 * (raw + raw.conj().T) + 0.2 * (raw - raw.conj().T)
    applied = target_h.T @ subspace
    overlap_applied = target_s.T @ subspace
    recorded = {}

    def spy(hcc, scc=None):
        recorded["hcc"] = np.array(hcc)
        recorded["scc"] = np.array(scc)
        return diagonalize(hcc, scc)

    monkeypatch.setattr(rr, "diagonalize", spy)
    rr.rayleigh_ritz(subspace, applied, nstart, overlap_applied)
    monkeypatch.undo()

    # 前提：原始乘积确实非厄米（否则"漏对称化"也会通过）
    assert np.max(np.abs(target_h - target_h.conj().T)) > 1e-2
    assert np.max(np.abs(target_s - target_s.conj().T)) > 1e-2
    assert _relative_error(recorded["hcc"], 0.5 * (target_h + target_h.conj().T)) < 1e-13
    assert _relative_error(recorded["scc"], 0.5 * (target_s + target_s.conj().T)) < 1e-13
    # 对称化后必须精确厄米（diagonalize 的前置条件）
    assert np.max(np.abs(recorded["hcc"] - recorded["hcc"].conj().T)) < 1e-15
    assert np.max(np.abs(recorded["scc"] - recorded["scc"].conj().T)) < 1e-15


# --------------------------------------------------------------------------- 广义 S ≠ I


def test_generalized_overlap_matches_dense_generalized(any_case):
    """``spsi`` 非平凡（合成 SPD 重叠）时解的是广义本征 ``hcc·c = ε·scc·c``。

    参考用 Cholesky 化简（与 ``diagonalize`` 的 inverse-half 是**两条不同的**化简路线）；
    另验 ``vcc† scc vcc = I``（S-正交归一，ADR-0023 决策 4：保留 scc、不预先 S-正交化基）。
    """
    case = any_case["cases"][-1]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    nstart, nband = 10, 6
    subspace = _orthonormal_subspace(ng, nstart, 20250707)
    applied = _apply_dense(dense_h, subspace)
    overlap = _spd_overlap(ng, 20250708)
    overlap_applied = subspace @ overlap.T  # spsi = S·psi（行 = 矢量）
    evals, psi_rotated, hpsi_rotated, vcc = rr.rayleigh_ritz(
        subspace, applied, nband, overlap_applied
    )
    hcc = subspace.conj() @ dense_h @ subspace.T
    scc = subspace.conj() @ overlap @ subspace.T
    reference = _generalized_eigh_reference(hcc, scc)[0]
    assert _relative_error(evals, reference[:nband]) < TOL_DENSE
    assert _relative_error(vcc.conj().T @ scc @ vcc, np.eye(nband)) < TOL_IDENTITY
    # S-内积下旋转后仍正交归一：psi_rotated† S psi_rotated = I
    assert _relative_error(psi_rotated.conj() @ overlap @ psi_rotated.T, np.eye(nband)) < (
        TOL_IDENTITY
    )
    quotient = np.diag(psi_rotated.conj() @ hpsi_rotated.T)
    assert _relative_error(quotient, evals) < TOL_IDENTITY


def test_overlap_matrix_is_not_hardcoded_identity(any_case):
    """``scc`` 不是硬编码 I：同一个非平凡重叠下广义谱与"当 S=I"的谱必须**实质不同**。

    抗变异：``scc = I``（忽略 spsi）的实现在这里与广义参考差 O(1)，必被抓。
    """
    case = any_case["cases"][0]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    nstart = 8
    subspace = _orthonormal_subspace(ng, nstart, 20250709)
    applied = _apply_dense(dense_h, subspace)
    overlap = _spd_overlap(ng, 20250710)
    hcc = subspace.conj() @ dense_h @ subspace.T
    scc = subspace.conj() @ overlap @ subspace.T
    generalized = _generalized_eigh_reference(hcc, scc)[0]
    standard = np.linalg.eigh(hcc)[0]
    scale = float(np.max(np.abs(generalized)))
    assert np.max(np.abs(generalized - standard)) > 1e-2 * scale
    evals = rr.rayleigh_ritz(subspace, applied, nstart, subspace @ overlap.T)[0]
    assert _relative_error(evals, generalized) < TOL_DENSE
    assert _relative_error(evals, standard) > 1e-2


def test_spsi_default_equals_psi(any_case):
    """NCPP 默认 ``spsi=None`` == 显式传 ``spsi=psi``（S = I 不复制子空间，但结果逐项一致）。"""
    case = any_case["cases"][0]
    dense_h = case["dense_h"]
    subspace = _orthonormal_subspace(case["basis"]["ng"], 6, 20250711)
    applied = _apply_dense(dense_h, subspace)
    default = rr.rayleigh_ritz(subspace, applied, 4)
    explicit = rr.rayleigh_ritz(subspace, applied, 4, subspace)
    for actual, expected in zip(default, explicit):
        assert _relative_error(actual, expected) < 1e-14


# --------------------------------------------------------------------------- 与 wave-4/01 hpsi 组合


def test_consumes_wave4_hpsi(any_case):
    """与 wave-4/01 组合：``hpsi = hamiltonian.hpsi(psi)``（矩阵自由）→ RR 本征值 == 稠密 golden。

    ``psi`` 取稠密最低 ``nstart`` 本征矢（子空间精确包含不变量），故 RR 必须复现稠密最低
    ``nband`` 本征值——这条同时验了"RR 消费 hpsi 的输出布局"（行 = 矢量、G 内层）与 FFT/KB
    路径给出的 ``Hψ`` 方向正确（转置反了就会得到完全不同的谱）。
    """
    for case in any_case["cases"]:
        basis = case["basis"]
        ng = basis["ng"]
        reference, evecs = np.linalg.eigh(case["dense_h"])
        nstart = 10
        assert nstart < ng
        subspace = np.ascontiguousarray(evecs[:, :nstart].T)
        applied = hn.hpsi(
            subspace,
            basis,
            any_case["potential_g"],
            case["projectors"],
            case["coupling"],
            any_case["grid_shape"],
            any_case["volume"],
        )
        assert applied.shape == subspace.shape
        evals, psi_rotated, hpsi_rotated, _ = rr.rayleigh_ritz(subspace, applied, NBANDS)
        assert _relative_error(evals, reference[:NBANDS]) < TOL_DENSE
        assert _relative_error(psi_rotated.conj() @ psi_rotated.T, np.eye(NBANDS)) < 1e-10
        assert _relative_error(hpsi_rotated, _apply_dense(case["dense_h"], psi_rotated)) < 1e-10


def test_nband_equals_nstart_is_one_shot_diagonalization(any_case):
    """``nstart == nband``（Davidson 起始/重启的一次子空间对角化）与 ``nstart > nband`` 都成立。"""
    case = any_case["cases"][0]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    reference = np.linalg.eigh(dense_h)[0]
    nstart = 10
    subspace = _orthonormal_subspace(ng, nstart, 20250712)
    applied = _apply_dense(dense_h, subspace)
    evals_all, psi_all, hpsi_all, vcc_all = rr.rayleigh_ritz(subspace, applied, nstart)
    assert evals_all.shape == (nstart,) and vcc_all.shape == (nstart, nstart)
    assert psi_all.shape == hpsi_all.shape == (nstart, ng)
    # 变分上界（子空间维 nstart 的 Ritz 值不低估真值）
    assert np.all(evals_all >= reference[:nstart] - TOL_DENSE * np.max(np.abs(reference[:nstart])))
    # 扩增子空间取最低子集：与"只取最低 nband"的调用逐项一致（前缀性质，ADR-0023 决策 4）
    for nband in (1, 3, NBANDS):
        evals, psi_sub, hpsi_sub, vcc = rr.rayleigh_ritz(subspace, applied, nband)
        assert _relative_error(evals, evals_all[:nband]) < TOL_DENSE
        assert _relative_error(vcc, vcc_all[:, :nband]) < TOL_DENSE
        assert _relative_error(psi_sub, psi_all[:nband]) < TOL_DENSE
        assert _relative_error(hpsi_sub, hpsi_all[:nband]) < TOL_DENSE
        assert _relative_error(psi_sub.conj() @ psi_sub.T, np.eye(nband)) < TOL_IDENTITY


# --------------------------------------------------------------------------- 入参守卫


def test_rejects_bad_arguments(si_case):
    """形状/``nband`` 非法尽早报错（不静默广播出错误物理；``nband > nstart`` 无解）。"""
    ng = si_case["cases"][0]["basis"]["ng"]
    subspace = _orthonormal_subspace(ng, 5, 20250713)
    applied = np.zeros_like(subspace)
    with pytest.raises(ValueError):
        rr.rayleigh_ritz(subspace[0], applied, 2)  # 一维矢量：子空间形状必须显式
    with pytest.raises(ValueError):
        rr.rayleigh_ritz(subspace, applied[:-1], 2)  # hpsi 少一行
    with pytest.raises(ValueError):
        rr.rayleigh_ritz(subspace, applied, 2, subspace[:-1])  # spsi 形状不匹配
    with pytest.raises(ValueError):
        rr.rayleigh_ritz(subspace, applied, 6)  # nband > nstart
    with pytest.raises(ValueError):
        rr.rayleigh_ritz(subspace, applied, 0)
    with pytest.raises(ValueError):
        rr.rayleigh_ritz(subspace, applied, 2.5)
