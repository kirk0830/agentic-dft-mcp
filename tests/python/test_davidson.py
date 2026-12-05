"""block Davidson 迭代本征求解器自测（任务卡 wave-4/03，ADR-0023 决策 4/6）。

被测：``python/abk/scf/davidson.py``（numpy 主路径）与 ``python/abk/scf/davidson_gpu.py``
（cupy 镜像，无设备时 skip）；每轮子空间对角化消费 ``abk.scf.rayleigh_ritz``（不重写），
``Hψ`` 由测试侧闭包给出（生产里是 ``hamiltonian.hpsi``）。

正确性判据（任务卡硬门）：

- **Davidson == 稠密 eigh golden**：小 ``ng`` 测试侧组装稠密 ``H = diag(kinetic) + V(G−G′) + H_KB``
  （``run_scf._calc_hamiltonian``，只作 golden），随机正交 ``psi_init``，``nband < ng``；
  ``energy_tolerance = 1e-10`` ⇒ 最低 ``nband`` 本征值对稠密 ~1e-9（Si Γ/k≠0 + 三斜 + 非零 k）；
- **收敛本征矢**：``‖Hψ − εψ‖`` 小、``hpsi`` 缓存 = ``H·ψ``、与稠密本征子空间重叠奇异值 ~1；
- **逐带 ``|Δε|`` 收敛**：``converged``/``niter`` 必须与"最后一轮逐带能量差 < 阈值"逐带一致
  （**不是**残差范数判据）；
- **缓存残差免额外 apply_h**：``apply_h`` 调用次数 == RR 轮数，首轮 ``nband`` 行、其后只给新方向；
- **增量 notconv 扩增（非固定加倍）**：子空间每轮增长 = 未收敛带数（探针：单带未收敛时只补 1 行）；
- **不正交广义**：新方向只 Euclidean 归一（``apply_h`` 入参行范数 ~1 且 Gram 非对角显著 ≠ 0，
  即没有 S-正交/GS），RR 始终收到非平凡 ``scc``（广义本征路径）；
- **重启复用**：子空间触顶后塌缩回 ``nband``（``growth`` 出现下降）且**不额外** ``apply_h``；
- **Teter Hartree 解析钉**：``P(x) = 1 + x + sqrt(1 + (x−1)²)`` 以 ``x = kinetic = |G+k|²/2``
  （**Hartree**，非 Ry ``|G+k|²``）；预条件只改速率不改谱（换成 Ry 版仍收敛到同一谱）；
- **广义 ``apply_s`` 通路**：合成 SPD 重叠下解 ``hcc·c = ε·scc·c``，对稠密广义谱 ~1e-9；
- **numpy == cupy**（同 ``apply_h``/``psi_init``/``nband``/``kinetic``/阈值，~1e-8）；
- **护栏**：``ng < nband`` / 形状不符 / 参数非法 / ``nbase_x ≥ max_subspace`` / 扩增方向范数
  ``< 1e-12`` 秩亏 → ``ValueError``；
- **禁 ng×ng**：分配探针断言无 ``(ng, ng)``，最大单块 = ``nbase_x·ng`` 且**整轮只分配一次**
  （工作区跨迭代复用），子空间矩阵 ≤ ``nbase_x²``。

稠密路径只是**测试侧 golden**（ADR-0023 决策 1：PW 生产永不物化 ng×ng）。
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

#: 模块对象（``abk.scf.davidson`` 这个名字在包里已被同名 free function 覆盖，故用 importlib
#: 取模块本体：它是被测对象，也是"抓 RR/diagonalize 入参、拦截 numpy 分配"的挂载点）。
davidson_module = importlib.import_module("abk.scf.davidson")
rayleigh_ritz_module = importlib.import_module("abk.scf.rayleigh_ritz")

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

    用于把"未收敛带数"压到 1：只剩下被替换的那一带没解出来。扰动的作用是让残差非零
    （**精确**本征基的残差恰为零，会被秩亏护栏拦下——见 ``test_rank_deficiency_raises``）。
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


# --------------------------------------------------------------------------- 稠密 golden 硬门


def test_matches_dense_eigh(any_case):
    """最低 ``nband`` 本征值 == 稠密 ``eigh``（``ethr=1e-10`` ⇒ ~1e-9；Si Γ/k≠0 + 三斜 + 非零 k）。"""
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        basis = case["basis"]
        ng = basis["ng"]
        reference = np.linalg.eigh(dense_h)[0]
        psi_init = _orthonormal_subspace(ng, NBANDS, 20250720)
        evals, psi, hpsi, niter, converged = davidson_module.davidson(
            _closure(dense_h),
            psi_init,
            NBANDS,
            basis["kinetic"],
            energy_tolerance=ENERGY_TOLERANCE,
            max_iterations=MAX_ITERATIONS,
        )
        assert evals.shape == (NBANDS,) and evals.dtype == np.float64
        assert psi.shape == hpsi.shape == (NBANDS, ng)
        assert psi.dtype == hpsi.dtype == np.complex128
        assert converged.shape == (NBANDS,) and converged.dtype == np.bool_
        assert np.all(converged)
        assert 1 <= niter < MAX_ITERATIONS
        assert np.all(np.diff(evals) >= -1e-12)  # 升序（取最低而非最高 nband）
        assert _relative_error(evals, reference[:NBANDS]) < TOL_DENSE


def test_converged_eigenvectors_residual_and_subspace(any_case):
    """收敛矢量：``‖Hψ − εψ‖`` 小、``hpsi`` 缓存 = ``H·ψ``、与稠密本征子空间重叠 ~1。"""
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        reference, evecs = np.linalg.eigh(dense_h)
        evals, psi, hpsi, _, converged = davidson_module.davidson(
            _closure(dense_h),
            _orthonormal_subspace(ng, NBANDS, 20250721),
            NBANDS,
            case["basis"]["kinetic"],
            energy_tolerance=ENERGY_TOLERANCE,
            max_iterations=MAX_ITERATIONS,
        )
        assert np.all(converged)
        assert np.max(np.abs(hpsi - _apply_dense(dense_h, psi))) < TOL_IDENTITY * np.max(
            np.abs(hpsi)
        )
        residual = hpsi - evals[:, None] * psi
        assert np.max(np.abs(residual)) < TOL_RESIDUAL
        # 子空间重叠：谱有间隙时 psi 张成的子空间与稠密最低 nband 本征子空间相同
        scale = float(np.max(np.abs(reference[:NBANDS])))
        if reference[NBANDS] - reference[NBANDS - 1] > 1e-6 * scale:
            overlap = evecs[:, :NBANDS].conj().T @ psi.T
            singular = np.linalg.svd(overlap, compute_uv=False)
            assert np.max(np.abs(singular - 1.0)) < 1e-6
        # NCPP 下收敛 Ritz 矢量两两正交归一（RR 的 vccᵀ 旋转保证）
        assert _relative_error(psi.conj() @ psi.T, np.eye(NBANDS)) < TOL_IDENTITY


def test_convergence_is_per_band_energy_delta(monkeypatch, si_case):
    """收敛判据 = **逐带** ``|Δε| < energy_tolerance``（不是残差范数）：``converged``/``niter`` 钉死。

    探针记录每轮 evals，测试侧独立算最后一轮的逐带 ``|Δε|``：``converged`` 必须逐带相同。
    另验未收敛带数随迭代下降（首轮全未收敛、末轮只剩个位数，逐带的 ``|Δε|`` 从上到下大幅衰减）
    与 ``niter`` 的一致：这三条一起把"用残差范数当判据"的实现排除（那种实现的轮数与掩码
    不会与逐带能量差对齐）。
    """
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    result, record = _probed_run(
        monkeypatch,
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250722),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    evals, _, _, niter, converged = result
    sequence = record["evals"]
    assert niter == len(sequence)
    deltas = np.abs(sequence[-1] - sequence[-2])
    assert np.array_equal(converged, deltas < ENERGY_TOLERANCE)
    assert np.all(converged)
    assert niter < MAX_ITERATIONS
    added = [shape[0] for shape in record["apply"][1:]]
    assert added[0] == NBANDS  # 首轮无 prev ⇒ 全未收敛
    assert min(added) <= 2  # 收敛到只剩一两带
    assert np.mean(added[len(added) // 2 :]) < np.mean(added[: len(added) // 2])
    # 逐带能量差逐轮衰减（收敛的实质定义，不是残差范数）
    first = np.abs(sequence[1] - sequence[0])
    assert np.all(deltas < first)


def test_cached_ritz_residual_avoids_extra_apply_h(monkeypatch, any_case):
    """残差由缓存 ``hpsi_Ritz`` 得到：``apply_h`` 调用次数 == RR 轮数（残差/重启不重调算符）。"""
    for case in any_case["cases"]:
        ng = case["basis"]["ng"]
        result, record = _probed_run(
            monkeypatch,
            _closure(case["dense_h"]),
            _orthonormal_subspace(ng, NBANDS, 20250723),
            NBANDS,
            case["basis"]["kinetic"],
            energy_tolerance=ENERGY_TOLERANCE,
            max_iterations=MAX_ITERATIONS,
        )
        _, _, _, niter, _ = result
        assert len(record["apply"]) == len(record["growth"]) == niter
        # 首轮给 psi_init 的 nband 行，其后只给新方向（未收敛带子集）
        assert record["apply"][0] == (NBANDS, ng)
        assert all(shape[1] == ng and shape[0] <= NBANDS for shape in record["apply"][1:])
        # 每轮维数 = 上一轮维数（或重启塌缩后的 nband）+ 本轮新增行数
        growth = record["growth"]
        added = [shape[0] for shape in record["apply"][1:]]
        for index, count in enumerate(added, start=1):
            assert growth[index] - count in (growth[index - 1], NBANDS)


def test_incremental_augmentation_follows_unconverged_count(monkeypatch, si_case):
    """子空间按**未收敛带数**增量扩增（非固定每轮加倍）：单带未收敛时只补 1 行。

    构造：``nband-1`` 个近乎精确的本征矢 + 1 个随机矢量 ⇒ 第 2 轮起只有那一带未收敛。
    固定加倍变异会每轮都补 ``nband`` 行，``min(rows) == 1`` 与 ``sum(rows) < nband·(niter-1)``
    同时失败。
    """
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    psi_init = _nearly_solved_subspace(case["dense_h"], NBANDS, 20250724)
    result, record = _probed_run(
        monkeypatch,
        _closure(case["dense_h"]),
        psi_init,
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    _, _, _, niter, converged = result
    assert np.all(converged)
    added = [shape[0] for shape in record["apply"][1:]]
    assert min(added) == 1
    assert max(added) <= NBANDS
    assert sum(added) < NBANDS * (niter - 1)
    # 子空间增长 = 未收敛带数：每轮维数 ≤ nbase_x = 2·nband
    assert max(record["growth"]) <= 2 * NBANDS


def test_new_directions_are_euclidean_normalized_only(monkeypatch, si_case):
    """不正交 + 广义本征：新方向只 Euclidean 归一（无 S-正交/GS），RR 始终收到非平凡 ``scc``。

    三条互补探针：① 送进 ``apply_h`` 的每一行 Euclidean 范数 = 1（只归一，不按 S-内积归一）；
    ② 新方向与**已有子空间**的交叉 Gram 显著非零（做了 Gram-Schmidt/S-正交化会归零）；
    ③ RR 每轮拿到非平凡 ``scc``（广义本征路径，未退化成"正交基 + 标准本征"）。
    """
    case = si_case["cases"][0]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    # 用"近乎已解 + 一带未收敛"的猜测：子空间会连续几轮增长而不重启，才能观察到
    # "新方向落在已有子空间张成的方向之外（不正交）"这件事。
    result, record = _probed_run(
        monkeypatch,
        _closure(dense_h),
        _nearly_solved_subspace(dense_h, NBANDS, 20250725),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    assert np.all(result[4])
    # ① 只 Euclidean 归一：新方向范数严格 1（首轮是猜测本身，带 1e-8 扰动，故放宽）
    assert np.max(np.abs(record["norms"][0] - 1.0)) < 1e-6
    for row_norms in record["norms"][1:]:
        assert np.max(np.abs(row_norms - 1.0)) < 1e-12
    # ② 新方向**不**与已有子空间正交化：交叉 Gram 必须**每一轮**都显著非零。
    #    本场景固定种子下的实测标定：只 Euclidean 归一 min≈0.27 / median≈0.32；
    #    若把新方向对已有子空间做 Gram-Schmidt（正交化），交叉 Gram 会掉到 1e-2 以下甚至 1e-7。
    crosses = _augmentation_cross_gram(record, NBANDS)
    assert crosses, "场景没有'子空间含更早一轮方向'的轮次，探针无鉴别力"
    assert float(np.min(crosses)) > 1e-2
    assert float(np.median(crosses)) > 1e-1
    # ③ 每轮都走广义本征（scc 非平凡，未被硬编码成 I；无 S-正交则 scc ≠ I）
    assert len(record["scc"]) == len(record["growth"])
    assert max(record["scc"]) > 1e-3


def test_restart_collapses_to_ritz_without_extra_apply_h(monkeypatch, si_case):
    """子空间触顶（``nbase_x = 2·nband``）后塌缩回 ``nband``：维数出现下降且不额外调 ``apply_h``。"""
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    result, record = _probed_run(
        monkeypatch,
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250726),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    growth = record["growth"]
    assert max(growth) <= 2 * NBANDS
    drops = [index for index in range(1, len(growth)) if growth[index] < growth[index - 1]]
    assert drops, "未发生重启：nband=8 的随机猜测不可能一路不触顶"
    # 重启后先塌缩回 nband 再追加（不会直接跳到 > nband 而不经过 nband + notconv）
    assert all(growth[index] >= NBANDS for index in range(len(growth)))
    # 重启复用缓存：apply_h 次数仍 == RR 轮数，塌缩本身不重算 Hψ
    assert len(record["apply"]) == len(growth)
    assert np.all(result[4])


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


# --------------------------------------------------------------------------- 禁 ng×ng / 工作区


class _RecordingNumpy:
    """代理 ``numpy``：记录本模块分配的 buffer 形状与收缩操作的操作数形状。

    覆盖 ``zeros/empty/ones/full/asarray/stack``（分配）与 ``outer/einsum/matmul/dot/tensordot``
    （收缩）。局限：``ndarray.__matmul__``（``@``）在 C 层执行、不可拦截，故与"抓
    ``diagonalize`` 入参形状"的断言互补（与分析源码一起构成禁 ng×ng 的证据）。
    """

    def __init__(self, module):
        self._module = module
        self.shapes = []
        self.contractions = []

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _record(self, shape):
        self.shapes.append((int(shape),) if np.isscalar(shape) else tuple(shape))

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


def test_never_materializes_ng_square(monkeypatch, si_case):
    """禁 ng×ng：最大单块 = ``nbase_x·ng``，``hcc``/``scc`` ≤ ``nbase_x²``，且无 ``(ng, ng)``。"""
    case = si_case["cases"][0]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    nbase_x = 2 * NBANDS
    probe = _RecordingNumpy(np)
    subspace_sizes = []
    real_diagonalize = rayleigh_ritz_module.diagonalize

    def spy_diagonalize(hcc, scc=None):
        subspace_sizes.append(tuple(np.shape(hcc)))
        return real_diagonalize(hcc, scc)

    monkeypatch.setattr(davidson_module, "np", probe)
    monkeypatch.setattr(rayleigh_ritz_module, "diagonalize", spy_diagonalize)
    evals, psi, hpsi, niter, _ = davidson_module.davidson(
        _closure(dense_h),
        _orthonormal_subspace(ng, NBANDS, 20250732),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()

    assert niter > 1
    shapes = [shape for shape in probe.shapes if shape]
    assert (ng, ng) not in shapes
    assert (ng, ng, 3) not in shapes
    for contraction in probe.contractions:
        assert (ng, ng) not in contraction
    sizes = [int(np.prod(shape)) for shape in shapes]
    assert max(sizes) <= nbase_x * ng
    assert nbase_x * ng < ng * ng  # 子空间块严格小于稠密块
    # 子空间矩阵（RR 组装的 hcc/scc）只有 nstart² ≤ nbase_x²
    assert subspace_sizes
    for shape in subspace_sizes:
        assert shape[0] == shape[1]
        assert shape[0] <= nbase_x
    assert psi.shape == hpsi.shape == (NBANDS, ng)


def test_workspace_is_allocated_once(monkeypatch, si_case):
    """工作区预分配跨迭代复用：``nbase_x·ng`` 级 buffer 整个调用只分配 2 次（与 niter 无关）。

    ADR-0019/0023 决策 6：热路径零每次大 malloc。``psi``/``hpsi`` 各一份，残差缓冲只有
    ``nband·ng``（< ``nbase_x·ng``）；若实现每轮 new 一个子空间块，计数会随 niter 增长。
    """
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    nbase_x = 2 * NBANDS
    probe = _RecordingNumpy(np)
    monkeypatch.setattr(davidson_module, "np", probe)
    _, _, _, niter, _ = davidson_module.davidson(
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250733),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()
    sizes = [int(np.prod(shape)) for shape in probe.shapes if shape]
    large = [size for size in sizes if size >= nbase_x * ng]
    assert niter > 2
    assert large == [nbase_x * ng, nbase_x * ng]
    assert max(sizes) == nbase_x * ng


# --------------------------------------------------------------------------- cupy 交叉


def _gpu_backend():
    """cupy 版被测对象；无 cupy / 设备不可用时 skip（abk-py 环境没有 cupy）。"""
    cupy = pytest.importorskip("cupy")
    from abk.scf import planewave_gpu

    if not planewave_gpu.gpu_available():
        pytest.skip("cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）")
    return (
        cupy,
        importlib.import_module("abk.scf.davidson_gpu"),
        importlib.import_module("abk.scf.hamiltonian_gpu"),
    )


def test_matches_cupy_backend(si_case):
    """同输入（同一份矩阵自由 ``hpsi``、猜测、``kinetic``、阈值）下 numpy == cupy（~1e-8）。"""
    cupy, davidson_gpu, hamiltonian_gpu = _gpu_backend()
    case = si_case["cases"][1]
    basis = case["basis"]
    ng = basis["ng"]
    potential = cupy.asarray(si_case["potential_g"])
    projectors = cupy.asarray(case["projectors"])
    coupling = cupy.asarray(case["coupling"])
    psi_init = _orthonormal_subspace(ng, NBANDS, 20250734)
    kwargs = {"energy_tolerance": ENERGY_TOLERANCE, "max_iterations": MAX_ITERATIONS}
    ours = davidson_module.davidson(
        lambda vectors: hn.hpsi(
            vectors,
            basis,
            si_case["potential_g"],
            case["projectors"],
            case["coupling"],
            si_case["grid_shape"],
            si_case["volume"],
        ),
        psi_init,
        NBANDS,
        basis["kinetic"],
        **kwargs,
    )
    theirs = davidson_gpu.davidson(
        lambda vectors: hamiltonian_gpu.hpsi(
            vectors,
            basis,
            potential,
            projectors,
            coupling,
            si_case["grid_shape"],
            si_case["volume"],
        ),
        cupy.asarray(psi_init),
        NBANDS,
        cupy.asarray(basis["kinetic"]),
        **kwargs,
    )
    evals_gpu, psi_gpu, hpsi_gpu, niter_gpu, converged_gpu = theirs
    assert isinstance(evals_gpu, cupy.ndarray) and isinstance(psi_gpu, cupy.ndarray)
    assert psi_gpu.shape == hpsi_gpu.shape == (NBANDS, ng)
    assert bool(cupy.all(converged_gpu))
    assert _relative_error(cupy.asnumpy(evals_gpu), ours[0]) < TOL_CUPY
    assert 1 <= niter_gpu < MAX_ITERATIONS
    # 本征矢的相位两端可以不同：按带比 |⟨ψ|ψ⟩| = 1（子空间/本征方程一致才是契约量）
    psi_host = cupy.asnumpy(psi_gpu)
    for band in range(NBANDS):
        assert abs(abs(np.vdot(ours[1][band], psi_host[band])) - 1.0) < 1e-6
    residual = cupy.asnumpy(hpsi_gpu) - cupy.asnumpy(evals_gpu)[:, None] * psi_host
    assert np.max(np.abs(residual)) < TOL_RESIDUAL


def test_cupy_rejects_bad_arguments(si_case):
    """cupy 版守卫与 numpy 版同契约。"""
    cupy, davidson_gpu, _ = _gpu_backend()
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    psi_init = cupy.asarray(_orthonormal_subspace(ng, NBANDS, 20250735))
    kinetic = cupy.asarray(basis["kinetic"])
    closure = lambda vectors: vectors  # 守卫在首次 apply_h 之前就会触发
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, 0, kinetic)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init[:-1], NBANDS, kinetic)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, NBANDS, kinetic, expansion_factor=1)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, NBANDS, kinetic, max_subspace=2 * NBANDS)
    with pytest.raises(ValueError):  # 零算符 ⇒ 残差恒零 ⇒ 秩亏
        davidson_gpu.davidson(
            lambda vectors: cupy.zeros_like(vectors),
            psi_init,
            NBANDS,
            kinetic,
            max_iterations=5,
        )


def test_gpu_never_materializes_ng_square(si_case, monkeypatch):
    """GPU 侧禁 ng×ng：设备上最大单块是 ``nbase_x·ng``（子空间工作区），不是 ``ng²``。"""
    cupy, davidson_gpu, _ = _gpu_backend()
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    nbase_x = 2 * NBANDS
    shapes = []
    real_asarray = cupy.asarray
    real_zeros = cupy.zeros

    def spy_asarray(values, *args, **kwargs):
        result = real_asarray(values, *args, **kwargs)
        shapes.append(tuple(result.shape))
        return result

    def spy_zeros(shape, *args, **kwargs):
        shapes.append((int(shape),) if np.isscalar(shape) else tuple(shape))
        return real_zeros(shape, *args, **kwargs)

    # 设备侧的输入与稠密算符先建好：探针只应看到 davidson 自己的分配。
    dense_operator = real_asarray(np.ascontiguousarray(case["dense_h"].T))
    psi_init = real_asarray(_orthonormal_subspace(ng, NBANDS, 20250736))
    kinetic = real_asarray(case["basis"]["kinetic"])

    monkeypatch.setattr(cupy, "asarray", spy_asarray)
    monkeypatch.setattr(cupy, "zeros", spy_zeros)
    evals, psi, hpsi, niter, converged = davidson_gpu.davidson(
        lambda vectors: vectors @ dense_operator,  # 设备上的稠密算符（只为不依赖第二套 GPU hpsi）
        psi_init,
        NBANDS,
        kinetic,
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()
    assert bool(cupy.all(converged))
    assert niter > 1
    assert (ng, ng) not in shapes
    assert max(int(np.prod(shape)) for shape in shapes) <= nbase_x * ng
    for item in (evals, psi, hpsi):
        assert isinstance(item, cupy.ndarray)  # 数据常驻设备（不隐式落盘）
