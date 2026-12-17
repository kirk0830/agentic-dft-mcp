"""16c-4c（第三棒）：MPI 轨解析应力的端到端对照（``calc_stress`` → 七项 ``OP_STRESS_*`` + 归约）。

被测对象是**同一份** Python 编排（``python/adm/session/_stress.py``）在 MPI 后端下跑通：
12 张 staging 表经 push RPC 推入（密度球表按 density 行序归并、Ewald 六表按块前缀推送）、
七个热点原语走 ``OP_STRESS_*``、k 循环与七项求和在客户端。数值核 ``src/scf/stress*.cpp`` 三棒
**零改**，其 golden 钉死仍在 ctest；本文件只钉「MPI 轨装配 + 归约不改变结果」。

**期望值口径**（与 ``tests/python/test_session/test_stress_binding.py`` 同一套对照，只换后端）：

1. **同批次 numpy 参考**（每 rank 各一份）：把**本站合并后的驻留量**原样喂
   :func:`adm.scf.stress_analytic.calc_stress_analytic`——逐项与总装都对照 ``TERM_TOL``/``TOTAL_TOL``。
   G 集合必须是**驻留密度行序**那一批（``ng_local_density``，本体系 9261 行）：参考的缺省行为
   是按 cutoff 重枚举球（本体系 515 行），与核实际求和的集合不同，直接相减得到的是"截断差"
   而不是实现差。参考侧自身已被钉住（numpy 参考 ↔ golden ``1e-12``、golden 解析 ↔ FD ``1e-6``，
   见 ``tests/python/test_stress_analytic.py``；数值核 ↔ golden 在 ctest），故这里的容差是
   **两个各自已被钉住的实现之间**的一致性余量。
2. **归约指纹**（P=2/4）：逐 rank 部分和 → 全局 6 分量的归约不得改变结果 ⇒ P=2/4 的总装必须与
   P=1 的总装一致。这一腿**不能**要求逐位：跨进程的 SCF 收敛量差来自 Davidson 迭代
   （``mpi_scf_cases`` 模块文档记录的 ~1.2e-13 本征值差），差异在进应力核之前就已存在。

实测（Si 金刚石 Γ-only 紧收敛）：P=1 逐项偏差 ≤ 2.7e-14 / 总装 2.6e-14；P=2 逐项 ≤ 3.8e-15 /
总装 3.7e-15；P=4 逐项 ≤ 1.9e-14 / 总装 1.8e-14；跨 rank（P=2、P=4 vs P=1）总装 2.5e-14 / 8.4e-15。
逐项最大偏差一律落在 ``nonlocal_kb``（七项里唯一的非对角大项）。
``1e-9`` 是给 eigensolve 跨进程差异的余量，不是给装配留余量。

范围：``nspin=1`` / LDA(``lda_pz``) / NCPP **单物种**（``stress.h`` 假设）；NLCC 项不开
（``use_nlcc=False``，与参考 SCF 的 XC 输入密度一致 ⇒ ⑦ 恒为零矩阵）。

运行（先导出伪根前缀，见 ``conftest.py`` 模块文档）：
    P=$HOME/data/micromamba/envs/adm-deps
    PATH=$P/bin:$PATH \\
    LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread \\
    OPAL_PREFIX=$P micromamba run -n abk-py python -m pytest \\
        tests/python/test_mpi_session/test_mpi_stress.py
"""

from __future__ import annotations

import numpy as np
import pytest

from mpi_scf_cases import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_NBAND,
    mpi_session,
    prepare_si_session,
    read_upf,
    si_input,
)

from adm.scf.input import prepare_input
from adm.scf.stress_analytic import calc_stress_analytic, ewald_reference
from adm.session import (
    Session,
    allocate_stress,
    calc_stress,
    init_stress_staging,
    reference_scf,
    stress_terms,
)
from adm.session._layout import density_rows, mesh_point_count, scatter_rows
from adm.session._mpi.transport import RpcStatusError

#: 参考 SCF 的收敛门（与 ``test_stress_binding.py`` 同一档：应力是能量二阶量）。
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 逐项 / 总装 vs 同批次 numpy 参考；跨 rank 归约指纹。实测均 ~1e-14（见模块文档）。
TERM_TOL = 1e-9
TOTAL_TOL = 1e-9
#: 六项（NLCC 另验；``use_nlcc=False`` 时该项恒为零矩阵）。
TERM_NAMES = ("kinetic", "hartree", "xc", "local", "nonlocal_kb", "ewald")


def _occupations(reference: dict) -> list[np.ndarray]:
    """``reference["occupation"]``：单 k 是一维数组（``run_scf`` 契约），统一成 per-k list。"""
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def _reference_state(session: Session, upf: dict, ewald: dict, occupations, kweights) -> dict:
    """同批次输入的 ``calc_stress_analytic`` state（口径镜像 ``test_stress_binding.py``）。

    本文件独立重算（不 import 兄弟测试模块的私有 helper）：一切输入都取**本站合并后的驻留
    视图**，故 MPI 侧的部分和归约、块前缀推送、density 行序归并若有偏差，会直接体现为偏差。
    """
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    g_cart = triples @ np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    return {
        "volume": float(session.volume),
        "cutoff": SI_CUTOFF_HARTREE,
        "g_cart": g_cart,
        "rho_g": np.asarray(session.rho_g()).copy(),
        "rho_grid": scatter_rows(
            np.asarray(session.rho_grid()), density_rows(session), mesh_point_count(session)
        ),
        "positions": np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),
        "charges": np.asarray(session.charges(), dtype=np.float64).ravel(),
        "grid_radius": np.asarray(upf["mesh"]["r"], dtype=np.float64),
        "grid_weights": np.asarray(upf["mesh"]["rab"], dtype=np.float64),
        "local_radial": np.asarray(upf["local"], dtype=np.float64),
        "valence_charge": float(upf["header"]["z_valence"]),
        "beta_radial": np.stack(
            [np.asarray(beta["radial"], dtype=np.float64) for beta in upf["nonlocal"]["beta"]]
        ),
        "angular_momenta": np.array(
            [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]]
        ),
        "projector_coupling": np.asarray(upf["nonlocal"]["dij"], dtype=np.float64),
        "k_states": [
            {
                "coefficients": np.asarray(session.wfc(ik), dtype=np.complex128).copy(),
                "occupation": occupations[ik],
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64).copy(),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(len(occupations))
        ],
        "ewald": ewald,
    }


def _stress_case(ranks: int) -> dict:
    """``ranks`` 个 rank 上跑一遍紧收敛 SCF + 应力备料；产出被测三项与参考（caller-owned 副本）。"""
    upf = read_upf(PP_PATH)
    with mpi_session(ranks) as session:
        reference = reference_scf(
            session, prepare_input(si_input()), use_nlcc=False, **TIGHT_SCF
        )
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(cell, positions, charges, SI_CUTOFF_HARTREE, float(session.volume))
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(session, upf, positions, charges, ewald)
        occupations = _occupations(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        energies = reference["energy_terms"]
        analytic = stress_terms(
            session, occupations, kweights, energies, [SI_ANGULAR], ewald=ewald
        )
        production = calc_stress(
            session, occupations, kweights, energies, [SI_ANGULAR], ewald=ewald
        )
        expected = calc_stress_analytic(
            _reference_state(session, upf, ewald, occupations, kweights)
        )
        return {
            "ranks": ranks,
            "terms": {name: np.asarray(analytic.terms()[name]).copy() for name in TERM_NAMES},
            "nlcc": np.asarray(analytic.nlcc).copy(),
            "total": np.asarray(analytic.total).copy(),
            "production": np.asarray(production).copy(),
            "expected_terms": {
                name: np.asarray(expected.terms()[name]).copy() for name in TERM_NAMES
            },
            "expected_nlcc": np.asarray(expected.nlcc).copy(),
            "expected_total": np.asarray(expected.total).copy(),
            "energy": float(reference["energy"]),
        }


@pytest.fixture(scope="module")
def case_p1() -> dict:
    """P=1（单进程 MPI 轨）的应力案例。"""
    return _stress_case(1)


@pytest.fixture(scope="module")
def case_p2() -> dict:
    """P=2 的应力案例（缺二进制/缺 mpirun 时显式 skip）。"""
    return _stress_case(2)


@pytest.fixture(scope="module")
def case_p4() -> dict:
    """P=4 的应力案例。"""
    return _stress_case(4)


CASE_FIXTURES = ("case_p1", "case_p2", "case_p4")


# --------------------------------------------------- 腿 1：逐项 / 总装 vs 同批次参考
@pytest.mark.parametrize("case_name", CASE_FIXTURES)
@pytest.mark.parametrize("name", TERM_NAMES)
def test_term_matches_reference_on_identical_rows(request, case_name, name) -> None:
    """七项逐分量：同一批驻留行的 G/ρ/wfc 下，七个 RPC 原语必须复现 numpy 参考（``1e-9``）。"""
    case = request.getfixturevalue(case_name)
    mine = case["terms"][name]
    expected = case["expected_terms"][name]
    scale = max(float(np.max(np.abs(expected))), 1.0)
    deviation = float(np.max(np.abs(mine - expected)))
    assert float(np.max(np.abs(expected))) > 1e-6, f"{name}: 参考项恒为零 ⇒ 本对照没有区分度"
    assert deviation < TERM_TOL * scale, (
        f"P={case['ranks']} {name}: |binding - reference| = {deviation:.3e}"
    )


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
def test_total_matches_reference_total(request, case_name) -> None:
    """总装：七项之和与同批次参考总装一致（k 权重在两侧各乘一次、全局项各加一次）。"""
    case = request.getfixturevalue(case_name)
    mine, expected = case["total"], case["expected_total"]
    deviation = float(np.max(np.abs(mine - expected)))
    assert float(np.max(np.abs(expected))) > 1e-3, "参考总装恒为零 ⇒ 本对照没有区分度"
    assert deviation < TOTAL_TOL, (
        f"P={case['ranks']} total: |binding - reference| = {deviation:.3e}"
    )


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
def test_production_entry_equals_term_assembly(request, case_name) -> None:
    """``calc_stress`` 是 ``stress_terms`` 的薄封装 ⇒ 同一 session 下两者必须逐位相同。"""
    case = request.getfixturevalue(case_name)
    assert np.array_equal(case["production"], case["total"]), (
        f"P={case['ranks']}: calc_stress 与 stress_terms().total 不一致"
    )


@pytest.mark.parametrize("case_name", CASE_FIXTURES)
def test_nlcc_term_stays_zero_without_core_density(request, case_name) -> None:
    """``use_nlcc=False``（与参考 SCF 的 XC 输入密度一致）⇒ ⑦ 恒为零矩阵，两侧都不许有残值。"""
    case = request.getfixturevalue(case_name)
    assert not np.any(case["nlcc"]), f"P={case['ranks']}: ⑦ 有残值"
    assert not np.any(case["expected_nlcc"]), f"P={case['ranks']}: 参考 ⑦ 有残值"


# ------------------------------------------------------ 腿 2：归约指纹（P=2/4 vs P=1）
@pytest.mark.parametrize("case_name", ("case_p2", "case_p4"))
def test_reduction_fingerprint_matches_single_rank(request, case_name, case_p1) -> None:
    """逐 rank 部分和 → 全局 6 分量的归约不改变结果：P=2/4 总装 vs P=1 总装 ``1e-9``。

    不放宽到逐位：跨进程 SCF 收敛量已有 ~1.2e-13 的本征值差（Davidson 迭代），那部分差异在
    进应力核之前就存在，与本卡的归约无关。
    """
    case = request.getfixturevalue(case_name)
    mine, single = case["total"], case_p1["total"]
    deviation = float(np.max(np.abs(mine - single)))
    assert float(np.max(np.abs(single))) > 1e-3, "P=1 总装恒为零 ⇒ 本对照没有区分度"
    assert deviation < TOTAL_TOL, (
        f"P={case['ranks']} vs P=1: max|total 差| = {deviation:.3e}"
    )
    # 同一份 Python 编排在 P=1 上已与参考对齐（腿 1），故 P>1 对齐 P=1 即对齐参考。
    reference_deviation = float(np.max(np.abs(single - case_p1["expected_total"])))
    assert reference_deviation < TOTAL_TOL


# ---------------------------------------------------------------- 就绪守卫（未 allocate_stress）
def test_stress_primitives_require_allocate_stress() -> None:
    """未 ``allocate_stress`` 就调应力面 ⇒ 报错且消息点明缺的前置（不许静默用未分配 scratch）。

    两个层次都钉住（16c-4c 措辞统一）：
    - Python 生产入口 ``calc_stress`` 自己的守卫（消息含 ``allocate_stress``）；
    - 七个 ``OP_STRESS_*`` 原语的 server 就绪守卫（``RpcStatusError``，消息经
      ``adm.session._guard.guard_message`` 转译成公开名：``stress_kinetic`` 等 + ``allocate_stress``，
      四个全局项共用的通用令牌 ``STRESS`` 也换成各自的公开名）；
    - ``allocate_stress`` 自身失败时，C++ 帧名 ``PREPARE_STRESS`` 同样被改写为
      面向用户的 ``allocate_stress``（服务端消息本体不动）。
    """
    with mpi_session(1) as session:
        prepare_si_session(session)
        impl = session._impl
        assert impl.stress_ready is False
        assert impl.stress_alpha == 0.0

        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(cell, positions, charges, SI_CUTOFF_HARTREE, float(session.volume))
        with pytest.raises(RuntimeError, match="allocate_stress"):
            calc_stress(
                session,
                [np.zeros(SI_NBAND, dtype=np.float64)],
                np.ones(1),
                {"hartree": 0.0, "xc": 0.0, "vloc": 0.0},
                [SI_ANGULAR],
                ewald=ewald,
            )
        with pytest.raises(RpcStatusError, match="stress_kinetic.*allocate_stress"):
            impl.stress_kinetic(0, np.zeros(SI_NBAND, dtype=np.float64))
        with pytest.raises(RpcStatusError, match="stress_ewald.*allocate_stress"):
            impl.stress_ewald(0.0, 8.0, 0, 0)
        # 四个全局项共用 server 的通用令牌 STRESS ⇒ 客户端须补上各自的公开名。
        with pytest.raises(RpcStatusError, match="stress_hartree.*allocate_stress"):
            impl.stress_hartree(0.0)
        with pytest.raises(RpcStatusError, match="stress_xc.*allocate_stress"):
            impl.stress_xc(0.0)
        # α 必须为正的有限值：C++ 说 PREPARE_STRESS，MPI 客户端改写成 allocate_stress。
        with pytest.raises(RpcStatusError, match="allocate_stress"):
            impl.allocate_stress(0.0)
