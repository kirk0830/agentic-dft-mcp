"""block Davidson 迭代本征求解器自测包级夹具（ADR-0028 §3：原 ``tests/python/test_davidson.py`` 包化）。

被测：``python/adm/scf/davidson.py``（numpy 主路径）与 ``python/adm/scf/davidson_gpu.py``
（cupy 镜像，无设备时 skip）；每轮子空间对角化消费 ``adm.scf.rayleigh_ritz``（不重写），
``Hψ`` 由测试侧闭包给出（生产里是 ``hamiltonian.hpsi``）。

本文件只承载**共享夹具与体系常量/小工具**（Si 金刚石 ``si_case``、三斜 ``triclinic_case``、
二者参数化的 ``any_case``，以及稠密 golden 组装 / 相对误差 / 正交子空间 / 稠密作用 /
近乎已解子空间 / 探针 / 交叉 Gram / 合成 SPD 重叠 / Cholesky 广义本征参考等 helper），
scope 与原单文件一致（module scope）。测试本体见 :mod:`test_iteration`（稠密 golden + 迭代不变量）、
:mod:`test_preconditioner_guard`（Teter 预条件 + 广义 S≠I + 护栏）、
:mod:`test_forbid_ng_square`（禁 ng×ng / 工作区）与 :mod:`test_cupy_cross`（cupy 交叉）。
不在本文件承载任何测试断言。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson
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
from adm.scf.driver import _calc_hamiltonian  # noqa: E402

#: 模块对象（``adm.scf.davidson`` 这个名字在包里已被同名 free function 覆盖，故用 importlib
#: 取模块本体：它是被测对象，也是"抓 RR/diagonalize 入参、拦截 numpy 分配"的挂载点）。
davidson_module = importlib.import_module("adm.scf.davidson")
rayleigh_ritz_module = importlib.import_module("adm.scf.rayleigh_ritz")

#: 与 ``test_hpsi.py`` / ``test_rayleigh_ritz.py`` 同一套 Si 参考体系。
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0
#: 逐带收敛阈值（Hartree）：1e-10 ⇒ 本征值对稠密 eigh ~1e-9（实测 ≤1e-10）。
ENERGY_TOLERANCE = 1e-10
#: 迭代上限（放宽到远大于实测轮数，让"niter < max"这条判据有鉴别力）。
MAX_ITERATIONS = 150
#: 能带数（子空间上限 nbase_x = 2·NBANDS，ndim=2）。
NBANDS = 8
#: 本征值 vs 稠密 eigh（相对）。
TOL_DENSE = 1e-9
#: 本征方程残差 ``‖Hψ − εψ‖``（绝对，Hartree）。``|Δε| ~ 1e-10`` 对应残差 ~1e-6 量级。
TOL_RESIDUAL = 1e-5
#: 同一批数组内部恒等式（正交归一、hpsi 缓存一致）。
TOL_IDENTITY = 1e-10
#: numpy ↔ cupy 交叉（两端 RR/FFT 只在舍入上不同）。
TOL_CUPY = 1e-8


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


def _orthonormal_subspace(ng, nstart, seed):
    """行正交归一的随机猜测 ``(nstart, ng)``：``psi.conj() @ psi.T = I``。"""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(ng, nstart)) + 1j * rng.normal(size=(ng, nstart))
    q, _ = np.linalg.qr(raw)
    return q.conj().T


def _apply_dense(dense_h, vectors):
    """稠密算符作用：``hpsi[i] = H·vectors[i]``（行 = 矢量，与本仓库 hpsi 布局一致）。"""
    return vectors @ np.asarray(dense_h).T


def _nearly_solved_subspace(dense_h, nband, seed, perturbation=1e-8):
    """``nband-1`` 个近乎精确的最低本征矢（加 1e-8 扰动）+ 1 个随机矢量。

    用于把"未收敛带数"压到 1：只剩下被替换的那一带没解出来。扰动让这些带的残差非零（~1e-8）：
    D13 下首轮不判收敛（首轮只接受残差 ~0，ADR-0083 D13），第 2 轮起它们残差 < tolR 且 |Δε| 小
    ⇒ 收敛，只剩被替换那一带未收敛。
    """
    ng = dense_h.shape[0]
    _, evecs = np.linalg.eigh(dense_h)
    rng = np.random.default_rng(seed)
    init = np.ascontiguousarray(evecs[:, : nband - 1].T)
    init = init + perturbation * (
        rng.normal(size=init.shape) + 1j * rng.normal(size=init.shape)
    )
    extra = rng.normal(size=(1, ng)) + 1j * rng.normal(size=(1, ng))
    return np.vstack([init, extra / np.sqrt(np.sum(np.abs(extra) ** 2))])


def _probed_run(monkeypatch, apply_h, psi_init, nband, kinetic, **kwargs):
    """跑一次 davidson，并在**不改被测逻辑**的前提下记录每一步的入参。

    探针：包装 ``apply_h``（记录批形状 + 入参行 Gram，用于"只对新方向调算符"与"新方向只
    Euclidean 归一"）、包装模块级 ``rayleigh_ritz``（记录子空间维 / 每轮 evals / 每轮子空间快照，
    后者用来在测试侧重建"新方向 vs 已有子空间"的交叉 Gram）与 ``rayleigh_ritz.diagonalize``
    （记录 ``scc`` 偏离单位阵的幅度 ⇒ 广义本征路径）。

    Returns
        ``(result, record)``，``record`` 的键：
        ``apply``（apply_h 入参形状）、``norms``（入参逐行 Euclidean 范数）、
        ``gram``（入参行 Gram 的非对角最大幅值）、``growth``（每轮子空间维）、
        ``subspace``（每轮子空间快照 ``(nstart, ng)``）、``evals``（每轮 evals 副本）、
        ``scc``（每轮 ``scc`` 偏离 I 的幅度）。
    """
    record = {
        "apply": [],
        "norms": [],
        "gram": [],
        "growth": [],
        "subspace": [],
        "evals": [],
        "scc": [],
    }
    real_rayleigh_ritz = davidson_module.rayleigh_ritz
    real_diagonalize = rayleigh_ritz_module.diagonalize

    def applying(vectors):
        record["apply"].append(tuple(vectors.shape))
        row_norms = np.sqrt(np.sum(np.abs(vectors) ** 2, axis=1))
        record["norms"].append(np.asarray(row_norms))
        gram = vectors.conj() @ vectors.T
        diagonal = np.diag(np.diag(gram))
        record["gram"].append(float(np.max(np.abs(gram - diagonal))) if len(vectors) > 1 else 0.0)
        return apply_h(vectors)

    def spy_rayleigh_ritz(psi, hpsi, nband_local, spsi=None):
        record["growth"].append(int(psi.shape[0]))
        record["subspace"].append(np.array(psi))  # 快照（探针用，nstart·ng）
        evals, psi_Ritz, hpsi_Ritz, vcc = real_rayleigh_ritz(psi, hpsi, nband_local, spsi)
        record["evals"].append(np.array(evals))
        return evals, psi_Ritz, hpsi_Ritz, vcc

    def spy_diagonalize(hcc, scc=None):
        if scc is not None:
            record["scc"].append(float(np.max(np.abs(np.asarray(scc) - np.eye(scc.shape[0])))))
        return real_diagonalize(hcc, scc)

    monkeypatch.setattr(davidson_module, "rayleigh_ritz", spy_rayleigh_ritz)
    monkeypatch.setattr(rayleigh_ritz_module, "diagonalize", spy_diagonalize)
    result = davidson_module.davidson(applying, psi_init, nband, kinetic, **kwargs)
    monkeypatch.undo()
    return result, record


def _closure(dense_h):
    """稠密 golden 算符闭包（生产里换成 ``hamiltonian.hpsi`` 的调用方闭包）。"""
    return lambda vectors: _apply_dense(dense_h, vectors)


def _augmentation_cross_gram(record, nband):
    """测试侧重建**新方向 vs 已有子空间**的交叉 Gram 幅值（逐轮）。

    子空间按"上一轮维数（重启时塌缩为 ``nband``）+ 本轮 ``apply_h`` 行数"增长，故第 ``k`` 轮
    子空间里 ``[start:]`` 就是上一轮追加的新方向、``[:start]`` 是它当时面对的子空间。
    只有 ``start > nband``（子空间里还有更早一轮留下的方向、本轮未重启）时才有鉴别力：
    只做 Euclidean 归一的实现给出的交叉 Gram 显著非零；做了 Gram-Schmidt/正交化的实现在这里归零。
    """
    crosses = []
    for index in range(1, len(record["growth"])):
        start = record["growth"][index] - record["apply"][index][0]
        if start <= nband:
            continue
        snapshot = record["subspace"][index]
        appended, existing = snapshot[start:], snapshot[:start]
        crosses.append(float(np.max(np.abs(appended @ existing.conj().T))))
    return crosses


def _spd_overlap(ng, seed, strength=0.4):
    """合成厄米正定重叠 ``S ⪰ I``（伪 USPP/NAO 的 $S \\neq I$ 通路；真算符不在本卡范围）。"""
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


