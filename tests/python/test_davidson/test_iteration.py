"""稠密 golden 硬门 + 迭代不变量：本征值对稠密 eigh、收敛矢量/逐带能量差、残差缓存、增量扩增、
只 Euclidean 归一、重启复用。

原 ``tests/python/test_davidson.py`` 的"稠密 golden 硬门"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参数化 / fixture 数据一字未改）。共享夹具与小工具见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson/test_iteration.py
"""

import numpy as np

from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE

from .conftest import (
    ENERGY_TOLERANCE,
    MAX_ITERATIONS,
    NBANDS,
    TOL_DENSE,
    TOL_IDENTITY,
    TOL_RESIDUAL,
    _apply_dense,
    _augmentation_cross_gram,
    _closure,
    _nearly_solved_subspace,
    _orthonormal_subspace,
    _probed_run,
    _relative_error,
    davidson_module,
)

# --------------------------------------------------------------------------- 稠密 golden 硬门


def test_matches_dense_eigh(any_case):
    """最低 ``nband`` 本征值 == 稠密 ``eigh``（``ethr=1e-10`` ⇒ ~1e-9；Si Γ/k≠0 + 三斜 + 非零 k）。"""
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        basis = case["basis"]
        ng = basis["ng"]
        reference = np.linalg.eigh(dense_h)[0]
        psi_init = _orthonormal_subspace(ng, NBANDS, 20250720)
        evals, psi, hpsi, niter, converged, residual_norms = davidson_module.davidson(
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
        assert residual_norms.shape == (NBANDS,) and residual_norms.dtype == np.float64
        assert np.all(converged)
        assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
        assert 1 <= niter < MAX_ITERATIONS
        assert np.all(np.diff(evals) >= -1e-12)  # 升序（取最低而非最高 nband）
        assert _relative_error(evals, reference[:NBANDS]) < TOL_DENSE


def test_converged_eigenvectors_residual_and_subspace(any_case):
    """收敛矢量：``‖Hψ − εψ‖`` 小、``hpsi`` 缓存 = ``H·ψ``、与稠密本征子空间重叠 ~1。"""
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        reference, evecs = np.linalg.eigh(dense_h)
        evals, psi, hpsi, _, converged, residual_norms = davidson_module.davidson(
            _closure(dense_h),
            _orthonormal_subspace(ng, NBANDS, 20250721),
            NBANDS,
            case["basis"]["kinetic"],
            energy_tolerance=ENERGY_TOLERANCE,
            max_iterations=MAX_ITERATIONS,
        )
        assert np.all(converged)
        independent_residual = hpsi - evals[:, None] * psi
        independent_norms = np.sqrt(np.sum(np.abs(independent_residual) ** 2, axis=1))
        assert np.allclose(residual_norms, independent_norms, rtol=1e-12, atol=1e-15)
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


def test_convergence_is_residual_and_energy_double_gate(monkeypatch, si_case):
    """收敛判据 = **逐带残差双门**（ADR-0083 D1/D13，取代 |Δε|-only 专测）：``converged``/``niter`` 钉死。

    探针记录每轮 evals；测试侧独立重建末轮真残差 ``‖Hψ_Ritz − εψ_Ritz‖`` 与逐带 ``|Δε|``：
    ``converged`` 必须逐带等于 ``(residual_norms < DEFAULT_RESIDUAL_TOLERANCE) & (|Δε| < energy_tolerance)`` 且
    ``residual_norms`` 等于独立重算的残差范数。另验未收敛带数随迭代下降、``niter`` 与 RR 轮数
    一致。**首轮只接受残差 ~0（D13，精确本征基）**、第二轮起才用 ``residual_tolerance`` 安全网 +
    |Δε| 精度门：本探针的随机猜测首轮残差 O(1) ⇒ 首轮全未收敛（轨迹锚点）。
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
    evals, psi, hpsi, niter, converged, residual_norms = result
    sequence = record["evals"]
    assert niter == len(sequence)
    deltas = np.abs(sequence[-1] - sequence[-2])
    independent = np.sqrt(np.sum(np.abs(hpsi - evals[:, None] * psi) ** 2, axis=1))
    assert np.allclose(residual_norms, independent, rtol=1e-12, atol=1e-15)
    expected = (independent < DEFAULT_RESIDUAL_TOLERANCE) & (deltas < ENERGY_TOLERANCE)
    assert np.array_equal(converged, expected)
    assert np.all(converged)
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert niter < MAX_ITERATIONS
    added = [shape[0] for shape in record["apply"][1:]]
    assert added[0] == NBANDS  # 随机猜测首轮残差 O(1) ⇒ 首轮全未收敛（D13）
    assert min(added) <= 2  # 收敛到只剩一两带
    assert np.mean(added[len(added) // 2 :]) < np.mean(added[: len(added) // 2])
    # 逐带能量差逐轮衰减（|Δε| 门保留，与残差门并联）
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
        _, _, _, niter, _, _ = result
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
    _, _, _, niter, converged, _ = result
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
    assert np.all(result[5] < DEFAULT_RESIDUAL_TOLERANCE)


