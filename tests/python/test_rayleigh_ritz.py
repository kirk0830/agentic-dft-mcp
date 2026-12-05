"""Rayleigh-Ritz 子空间对角化自测（任务卡 wave-4/02，ADR-0023 决策 4/7）。

被测：``python/abk/scf/rayleigh_ritz.py``（numpy 主路径）与
``python/abk/scf/rayleigh_ritz_gpu.py``（cupy 镜像，无设备时 skip）。

正确性判据（任务卡硬门）：

- **RR == 稠密 eigh golden**：小 ng 测试侧组装稠密 ``H = diag(kinetic) + V(G−G′) + H_KB``（
  ``run_scf._calc_hamiltonian``，只作 golden），取 ``nstart = ng``、``psi = I``、
  ``hpsi = Hᵀ`` ⇒ ``hcc = H``、``scc = I`` ⇒ RR 本征值 == ``numpy.linalg.eigh(H)`` 最低 ``nband``；
- **变分上界**：``nstart < ng`` 的随机正交子空间 Ritz 值 ≥ 稠密真本征值；
- **旋转不变量**：``psi_rotated† psi_rotated = I``、``evals = Rayleigh 商``、
  ``hpsi_rotated = H·psi_rotated``（旋转与线性算符可交换）；
- **广义 S ≠ I**：非平凡 SPD 重叠（``spsi`` 参数）对稠密广义本征（Cholesky 参考，独立于
  ``diagonalize`` 的 inverse-half 路线）；
- **禁 ng×ng**：分配/收缩探针 + ``diagonalize`` 入参抓取，``hcc``/``scc`` 最大单块 = nstart²；
- **抗变异**（临时改源码后还原，均被抓）：GEMM 收缩 padding 而非 ng / 漏厄米对称化 /
  旋转用 ``vcc.conj().T`` / 取最高而非最低 nband / ``scc`` 硬编码 I / ``nband > nstart`` 未守卫。

稠密路径只是**测试侧 golden**（ADR-0023 决策 1：PW 生产永不物化 ng×ng）；被测模块本身只碰
``nstart × nstart`` 子空间矩阵与 ``O(nband·ng)`` 旋转结果。
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import hamiltonian as hn  # noqa: E402
from abk.scf.density import calc_rho_from_atomic  # noqa: E402
from abk.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from abk.scf.kb import calc_kb_operator  # noqa: E402
from abk.scf.kpoints import enumerate_kpoints  # noqa: E402
from abk.scf.linear_algebra import diagonalize  # noqa: E402
from abk.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from abk.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from abk.scf.run_scf import _calc_hamiltonian  # noqa: E402

#: 模块对象（``abk.scf.rayleigh_ritz`` 这个名字在包里已被同名 free function 覆盖，
#: 故用 importlib 取模块本体：它是被测对象，也是"抓 diagonalize 入参/拦截 numpy 分配"的挂载点。
rr = importlib.import_module("abk.scf.rayleigh_ritz")

#: 与 ``test_hpsi.py`` / ``test_gpu_hpsi.py`` 同一套 Si 参考体系。
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0
#: 硬门容差：RR 本征值 vs 稠密 eigh（实测 ~1e-13；容差吸收 GEMM 舍入与求和结合律）。
TOL_DENSE = 1e-10
#: 旋转/正交归一/Rayleigh 商（同一批数组内部的恒等式，只在舍入上失败）。
TOL_IDENTITY = 1e-12
#: numpy ↔ cupy 交叉（cuSOLVER 与 LAPACK 只在舍入上不同）。
TOL_CUPY = 1e-10
#: 能带数（子空间维 nstart 分别取 = NBANDS 与 > NBANDS 两种）。
NBANDS = 8


# --------------------------------------------------------------------------- 稠密 golden
# 以下稠密组装只作**测试侧 golden**（PW 生产禁 ng×ng，ADR-0023 决策 1）。


def _diamond_cell(length_angstrom):
    """金刚石 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def _potential_g(pws, pseudopotential, positions):
    """一步 SCF 的总势 ``V(G) = v_h + v_xc + v_loc``（原子赝密度做试探密度，不迭代）。"""
    grid_shape = tuple(pws["grid_shape"])
    mesh = pseudopotential["mesh"]
    volume = pws["volume"]
    structure_factor = calc_structure_factor(pws["g_cart"], positions)
    z_valence = float(pseudopotential["header"]["z_valence"])
    vloc_g = calc_vloc(
        pws["g_cart"],
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        z_valence,
    )
    rho_g = calc_rho_from_atomic(
        np.linalg.norm(pws["g_cart"], axis=1),
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["rhoatom"],
        volume,
    )
    rho_grid = np.real(fft_g_to_grid(rho_g, grid_shape))
    vh_g = calc_vhartree(rho_g, pws["g2"])
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_grid)
    return vh_g + fft_grid_to_g(vxc_grid, grid_shape) + vloc_g


def _build_case(cell, positions, k_vectors, pseudopotential):
    """一个体系的完整对照包：平面波球 + 稠密 golden H（逐 k）+ KB 的 P/C。"""
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    potential_g = _potential_g(pws, pseudopotential, positions)
    cases = []
    for k_vector in k_vectors:
        basis = enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], CUTOFF_HARTREE, k_vector
        )
        dense_kb = calc_kb_operator(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
            volume,
        )
        projectors, coupling = hn.calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
        )
        cases.append(
            {
                "kpoint": np.asarray(k_vector, dtype=np.float64),
                "basis": basis,
                "projectors": projectors,
                "coupling": coupling,
                "dense_h": _calc_hamiltonian(basis, dense_kb, potential_g, grid_shape),
            }
        )
    return {
        "pws": pws,
        "grid_shape": grid_shape,
        "volume": volume,
        "potential_g": potential_g,
        "cases": cases,
    }


@pytest.fixture(scope="module")
def pseudopotential():
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def si_case(pseudopotential):
    """Si 金刚石：Γ 与 k≠0（2×2×2 MP 的第 0、3 个 k）。"""
    cell = _diamond_cell(LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    kpoints = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    return _build_case(cell, positions, [np.zeros(3), kpoints["k_cart"][3]], pseudopotential)


@pytest.fixture(scope="module")
def triclinic_case(pseudopotential):
    """三斜晶胞 + 一般位置原子 + 非零 k（低对称：挡住"只有高对称点才碰巧对"的实现）。"""
    cell = np.array([[3.4, 0.0, 0.0], [0.9, 3.1, 0.0], [0.55, 0.7, 3.3]]) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.31, 0.17, 0.43]]) @ cell
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    kpoints = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    return _build_case(
        cell, positions, [np.zeros(3), kpoints["k_cart"][0], kpoints["k_cart"][3]], pseudopotential
    )


@pytest.fixture(params=["si_case", "triclinic_case"])
def any_case(request):
    """两套体系（高对称 Γ/k≠0 + 三斜一般位置）跑同一组契约钉。"""
    return request.getfixturevalue(request.param)


# --------------------------------------------------------------------------- 小工具


def _relative_error(actual, expected):
    """最大绝对差 / 期望的最大幅值（期望全零时退化为绝对差）。"""
    scale = float(np.max(np.abs(np.asarray(expected))))
    gap = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    return gap / scale if scale > 0.0 else gap


def _align_phase(reference, target):
    """逐带（逐行）把 ``target`` 的相位对齐到 ``reference``，返回对齐后的副本。

    本征矢（以及由它旋转出的 ``psi_rotated``/``hpsi_rotated``）的**相位是本征问题的规范
    自由度**：物理态相同，但不同 eigensolver 的约定不同（实测 cuSOLVER ``heevd`` 与
    LAPACK ``heevd`` 对本用例给出逐元素**整体反号**的本征矢）。故跨后端逐元素比较前必须先消掉
    这个自由度，否则测的是相位约定而不是算符/旋转是否正确。本征值与范数相位无关，不需要对齐。

    相位取每行内积 ``phase_band = <reference_band | target_band> / |<reference_band | target_band>|``
    （:func:`numpy.vdot` 已对第一个参数取共轭），对齐为 ``target_band·conj(phase_band)``。
    """
    reference = np.asarray(reference)
    aligned = np.array(np.asarray(target), dtype=np.complex128, copy=True)
    for band in range(reference.shape[0]):
        overlap = np.vdot(reference[band], aligned[band])
        magnitude = abs(overlap)
        if magnitude > 0.0:
            aligned[band] = aligned[band] * np.conj(overlap / magnitude)
    return aligned


def _orthonormal_subspace(ng, nstart, seed):
    """行正交归一的随机子空间 (nstart, ng)：``psi.conj() @ psi.T = I``。"""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(ng, nstart)) + 1j * rng.normal(size=(ng, nstart))
    q, _ = np.linalg.qr(raw)
    return q.conj().T


def _apply_dense(dense_h, vectors):
    """稠密算符作用：``hpsi[i] = H·vectors[i]``（行 = 矢量，与本仓库 hpsi 布局一致）。"""
    return vectors @ np.asarray(dense_h).T


def _spd_overlap(ng, seed, strength=0.6):
    """合成厄米正定重叠 ``S ⪰ I``（伪 USPP/NAO 的 S≠I 通路；真算符不在本卡范围）。"""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(ng, ng)) + 1j * rng.normal(size=(ng, ng))
    kernel = raw @ raw.conj().T / ng
    kernel = kernel / np.max(np.abs(np.linalg.eigvalsh(kernel)))
    return np.eye(ng) + strength * kernel


def _generalized_eigh_reference(hcc, scc):
    """``hcc·c = ε·scc·c`` 的独立参考（Cholesky 化简，**不经** ``linear_algebra.diagonalize``）。"""
    chol = np.linalg.cholesky(scc)
    inverse = np.linalg.inv(chol)
    return np.linalg.eigh(inverse @ hcc @ inverse.conj().T)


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


# --------------------------------------------------------------------------- 禁 ng×ng


class _RecordingNumpy:
    """代理 ``numpy``：记录本模块分配的 buffer 形状与收缩操作的操作数形状。

    覆盖 ``zeros/empty/ones/full/asarray/stack``（分配）与 ``outer/einsum/matmul/dot/tensordot``
    （收缩）。局限：``ndarray.__matmul__``（``@``）在 C 层执行、不可拦截，故本探针与
    "抓 ``diagonalize`` 入参形状"的断言互补。
    """

    def __init__(self, module):
        self._module = module
        self.shapes = []
        self.contractions = []

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _record(self, shape):
        self.shapes.append(tuple(shape))

    def zeros(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.zeros(shape, *args, **kwargs)

    def empty(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.empty(shape, *args, **kwargs)

    def ones(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.ones(shape, *args, **kwargs)

    def full(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.full(shape, *args, **kwargs)

    def asarray(self, values, *args, **kwargs):
        self._record(np.shape(values))
        return self._module.asarray(values, *args, **kwargs)

    def stack(self, arrays, *args, **kwargs):
        result = self._module.stack(arrays, *args, **kwargs)
        self._record(np.shape(result))
        return result

    def _contraction(self, operands, compute):
        self.contractions.append(tuple(operands))
        result = compute()
        self._record(np.shape(result))
        return result

    def outer(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.outer(left, right, *args, **kwargs),
        )

    def einsum(self, subscripts, *operands, **kwargs):
        return self._contraction(
            (subscripts,) + tuple(np.shape(item) for item in operands),
            lambda: self._module.einsum(subscripts, *operands, **kwargs),
        )

    def matmul(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.matmul(left, right, *args, **kwargs),
        )

    def dot(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.dot(left, right, *args, **kwargs),
        )

    def tensordot(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.tensordot(left, right, *args, **kwargs),
        )


def test_never_materializes_ng_square(any_case, monkeypatch):
    """禁 ng×ng：全部分配 ``O(nstart·ng)``，``hcc``/``scc`` 只有 ``nstart²``（ADR-0023 决策 1）。"""
    real_diagonalize = diagonalize
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        nstart, nband = 6, 4
        subspace = _orthonormal_subspace(ng, nstart, 20250714)
        applied = _apply_dense(dense_h, subspace)
        probe = _RecordingNumpy(np)
        recorded = {}

        def spy(hcc, scc=None, _recorded=recorded):
            _recorded["hcc"] = np.shape(hcc)
            _recorded["scc"] = np.shape(scc)
            return real_diagonalize(hcc, scc)

        monkeypatch.setattr(rr, "np", probe)
        monkeypatch.setattr(rr, "diagonalize", spy)
        evals, psi_rotated, _, vcc = rr.rayleigh_ritz(subspace, applied, nband)
        monkeypatch.undo()

        assert evals.shape == (nband,) and vcc.shape == (nstart, nband)
        assert recorded["hcc"] == (nstart, nstart)
        assert recorded["scc"] == (nstart, nstart)
        shapes = [shape for shape in probe.shapes if shape]
        assert (ng, ng) not in shapes
        assert (ng, ng, 3) not in shapes
        for contraction in probe.contractions:
            assert (ng, ng) not in contraction
        # 最大单块 = 子空间输入/旋转结果 O(nstart·ng)，远小于 ng²
        assert max(int(np.prod(shape)) for shape in shapes) <= nstart * ng
        assert nstart * ng < ng * ng


# --------------------------------------------------------------------------- cupy 交叉


def _cupy_backend():
    """cupy 版被测对象；无 cupy / 设备不可用时 skip（abk-py 环境没有 cupy）。"""
    cupy = pytest.importorskip("cupy")
    from abk.scf import planewave_gpu, rayleigh_ritz_gpu

    if not planewave_gpu.gpu_available():
        pytest.skip("cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）")
    return cupy, rayleigh_ritz_gpu


@pytest.mark.parametrize("nstart,nband", [(NBANDS, NBANDS), (12, 5), (6, 3)])
def test_matches_cupy_backend(si_case, nstart, nband):
    """同输入（同一份 ``psi``/``hpsi``）下 numpy RR == cupy RR（~1e-10，含 ``nstart > nband``）。

    本征值相位无关，严格逐元素比较；``psi_rotated``/``hpsi_rotated`` 的**逐带相位**是规范自由度
    （cuSOLVER 与 LAPACK 的本征矢相位约定可以不同），故先按带对齐相位再逐元素比较。
    """
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    case = si_case["cases"][1]
    ng = case["basis"]["ng"]
    subspace = _orthonormal_subspace(ng, nstart, 20250715)
    applied = _apply_dense(case["dense_h"], subspace)
    ours = rr.rayleigh_ritz(subspace, applied, nband)
    theirs = rayleigh_ritz_gpu.rayleigh_ritz(
        cupy.asarray(subspace), cupy.asarray(applied), nband
    )
    assert _relative_error(cupy.asnumpy(theirs[0]), ours[0]) < TOL_CUPY
    theirs_psi_rotated = _align_phase(ours[1], cupy.asnumpy(theirs[1]))
    assert _relative_error(theirs_psi_rotated, ours[1]) < TOL_CUPY
    theirs_hpsi_rotated = _align_phase(ours[2], cupy.asnumpy(theirs[2]))
    assert _relative_error(theirs_hpsi_rotated, ours[2]) < TOL_CUPY
    # vcc 的列相位两端可以不同：按列对齐后比较（谱与旋转后子空间才是契约量）
    for column in range(nband):
        overlap = np.vdot(ours[3][:, column], cupy.asnumpy(theirs[3])[:, column])
        assert abs(abs(overlap) - 1.0) < 1e-8


def test_matches_cupy_backend_generalized(si_case):
    """广义 ``spsi`` 非平凡时的 numpy ↔ cupy 交叉（``scc ≠ I`` 两端同契约）。"""
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    nstart, nband = 9, 4
    subspace = _orthonormal_subspace(ng, nstart, 20250716)
    applied = _apply_dense(case["dense_h"], subspace)
    overlap_applied = subspace @ _spd_overlap(ng, 20250717).T
    ours = rr.rayleigh_ritz(subspace, applied, nband, overlap_applied)
    theirs = rayleigh_ritz_gpu.rayleigh_ritz(
        cupy.asarray(subspace), cupy.asarray(applied), nband, cupy.asarray(overlap_applied)
    )
    assert _relative_error(cupy.asnumpy(theirs[0]), ours[0]) < TOL_CUPY
    # 逐带相位是规范自由度：对齐后再比 ``psi_rotated``（广义谱与 evals 保持严格比较）
    theirs_psi_rotated = _align_phase(ours[1], cupy.asnumpy(theirs[1]))
    assert _relative_error(theirs_psi_rotated, ours[1]) < TOL_CUPY


def test_cupy_rejects_bad_arguments(si_case):
    """cupy 版守卫与 numpy 版同契约（``nband > nstart`` 报 ValueError）。"""
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    ng = si_case["cases"][0]["basis"]["ng"]
    subspace = cupy.asarray(_orthonormal_subspace(ng, 4, 20250718))
    with pytest.raises(ValueError):
        rayleigh_ritz_gpu.rayleigh_ritz(subspace, subspace, 5)


def test_gpu_never_materializes_ng_square(si_case, monkeypatch):
    """GPU 侧禁 ng×ng：设备上最大单块是 ``O(nstart·ng)``（输入搬运/旋转结果），不是 ``ng²``。

    ``@``（``ndarray.__matmul__``）仍在 C 层不可拦截，故与 numpy 侧探针一样靠"记录分配形状 +
    审查源码"互补；被审视的那 4 行（``hcc``/``scc`` 组装与旋转）两端逐字相同。
    """
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    case = si_case["cases"][1]
    ng = case["basis"]["ng"]
    nstart, nband = 6, 4
    subspace = _orthonormal_subspace(ng, nstart, 20250719)
    applied = _apply_dense(case["dense_h"], subspace)
    shapes = []
    real_asarray = cupy.asarray
    real_zeros = cupy.zeros

    def spy_asarray(values, *args, **kwargs):
        result = real_asarray(values, *args, **kwargs)
        shapes.append(tuple(result.shape))
        return result

    def spy_zeros(shape, *args, **kwargs):
        shapes.append(tuple(shape))
        return real_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(cupy, "asarray", spy_asarray)
    monkeypatch.setattr(cupy, "zeros", spy_zeros)
    evals, psi_rotated, hpsi_rotated, vcc = rayleigh_ritz_gpu.rayleigh_ritz(
        subspace, applied, nband
    )
    monkeypatch.undo()

    assert (ng, ng) not in shapes
    assert max(int(np.prod(shape)) for shape in shapes) <= nstart * ng
    for item in (evals, psi_rotated, hpsi_rotated, vcc):
        assert isinstance(item, cupy.ndarray)  # 数据常驻设备（不隐式落盘）
    assert psi_rotated.shape == hpsi_rotated.shape == (nband, ng)
