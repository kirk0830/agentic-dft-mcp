"""Rayleigh-Ritz 子空间对角化自测包级夹具（ADR-0028 §3：原 ``tests/python/test_rayleigh_ritz.py`` 包化）。

被测：``python/adm/scf/rayleigh_ritz.py``（numpy 主路径）与
``python/adm/scf/rayleigh_ritz_gpu.py``（cupy 镜像，无设备时 skip）。

本文件只承载**共享夹具与体系常量/小工具**（Si 金刚石 ``si_case``、三斜 ``triclinic_case``、
二者参数化的 ``any_case``，以及 ``nstart × nstart`` 子空间用的相对误差/正交子空间/稠密作用/
合成 SPD 重叠/Cholesky 广义本征参考等 helper），scope 与原单文件一致（module scope）。
测试本体见 :mod:`test_dense_golden`（numpy CPU 硬门）、:mod:`test_forbid_ng_square`（禁 ng×ng 探针）与
:mod:`test_cupy_cross`（cupy 交叉）。不在本文件承载任何测试断言。

稠密路径只是**测试侧 golden**（ADR-0023 决策 1：PW 生产永不物化 ng×ng）；被测模块本身只碰
``nstart × nstart`` 子空间矩阵与 ``O(nband·ng)`` 旋转结果。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_rayleigh_ritz
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import hamiltonian as hn  # noqa: E402
from adm.scf.density import calc_rho_from_atomic  # noqa: E402
from adm.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from adm.scf.kb import calc_kb_operator  # noqa: E402
from adm.scf.kpoints import enumerate_kpoints  # noqa: E402
from adm.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from adm.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from adm.scf.run_scf import _calc_hamiltonian  # noqa: E402

#: 模块对象（``adm.scf.rayleigh_ritz`` 这个名字在包里已被同名 free function 覆盖，
#: 故用 importlib 取模块本体：它是被测对象，也是"抓 diagonalize 入参/拦截 numpy 分配"的挂载点。
rr = importlib.import_module("adm.scf.rayleigh_ritz")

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
