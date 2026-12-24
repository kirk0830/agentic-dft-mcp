"""wave-7/18d：解析应力多物种 **MPI 轨**（wire 逐物种槽位 + server 逐物种 staging + 客户端逐物种组装）。

**被测**

1. ``python/adm/session/_stress_species.py`` 的同一份驱动层编排在 **MPI 后端**下跑通：逐物种槽位经
   ``PUSH_FIELD`` 下发（``S_κ``/``V_loc,κ``/``ρ_c,κ``/``positions_κ``/``Z_κ``/``D_κ``，wire 索引槽 =
   物种序号），④⑤⑦ 三个 ``OP_STRESS_*`` 原语逐物种调核（payload 带 ``kappa``），① 动能只调一次。
2. C++ server 侧的逐物种 staging 与守卫：``PREPARE_STRESS`` 收 ``nspecies`` 并与 ``PREPARE_FORCES``
   的物种数比对；``STRESS_LOCAL``/``STRESS_NLCC``/``STRESS_NONLOCAL`` 的 ``kappa`` 越界可恢复拒绝。
3. 逐物种槽位语义（形状 + 值落点 + 跨物种隔离）：``stress_species_*`` 标量面与 ``stress_*`` 读写面。

**期望值来源（三条腿，互不引用被测装配的数值）**

- **同批次 numpy 参考**：``calc_stress_analytic`` 的多物种分支（``state["species"]`` = 逐物种袋），
  喂**同一批驻留行**的 ``g_cart``/``rho_g``/``wfc``/``g_shifted``。判据 = ``FLOOR + RTOL[P]·max|参考|``
  （house norm，按 P 分档；定档见常量注释）。
- **参考侧自身已被两条腿钉住**：``tests/python/test_stress_multispecies.py`` 断言「18a 实现 ↔ golden
  ``analytic_*``」``1e-12`` 且「golden ``analytic_*`` ↔ golden ``fd_*``」``1e-6``；C++ 数值核 ↔ golden
  由 ctest 的 ``stress_local_test``/``stress_nonlocal_test``/``stress_nlcc_test`` 钉。故这里的
  判据是**两个各自已被钉住的实现**之间的一致性余量，不是自证（FD 腿归 18a）。
- **跨 rank 指纹**（P=2/4 vs P=1）：逐 rank 部分和 → 全局 6 分量的归约不得引入偏差。这一腿不能
  要求"总装逐位"：跨进程 SCF 收敛量差来自 Davidson 迭代（``mpi_scf_cases`` 模块文档记录 ~1.2e-13
  本征值差），差异在进应力核之前就存在。故断言的量是 ``(装配差) - (两侧参考差)`` ≤ ``FLOOR + RTOL[P]·max|P=1 参考|``，
  并按 16c-4c 先例把输入差兜在 ``1e-9`` 以内（本机实测输入差最坏 h2si P=2 ``7.1e-12``、
  装配增量最坏 c_si P=4 ``1.05e-13``；见 ``FINGERPRINT_RTOL`` 的定档注释）。

**两个构型（与 18a/18b 同族，覆盖不同物种形貌）**

- ``c_si_zincblende``：Si + C 闪锌矿（两物种**都有** ``PP_NLCC``，每物种 1 原子，立方对称）。
- ``h2si_triclinic``：H + H + Si 三斜（``species_index = [0, 0, 1]`` ⇒ 物种 0 有 2 原子，钉住
  "物种内多原子 + 逐物种结构因子求和"；H **无** ``PP_NLCC`` ⇒ 钉住"⑦ 跳过无芯物种"；全部原子在
  一般位置 ⇒ 钉住逐物种 KB 相位真的只用**本物种**原子子集）。

范围：``nspin=1`` / LDA(``lda_pz``) / NCPP / 任意物种数；client 侧零 MPI（ADR-0041 F-RUNTIME）。

包结构（ADR-0028 §3：``test_mpi_stress_species.py`` → ``test_mpi_stress_species/`` 包，pytest
发现不变）：本文件 = 包级 conftest，只承载**共享常量 / helper 与 module-scope 夹具**
（``zincblende`` / ``h2si``，scope 与原单文件一致）；测试本体见 :mod:`test_reference`
（腿 1/2/3：逐项 / 总装对照、归约指纹、G=0 对角与 ⑦）与 :mod:`test_species_slots`
（腿 4：逐物种槽位语义与 wire 守卫）。不在本文件承载任何测试断言。

运行（先导出伪根前缀，见 ``conftest.py`` 模块文档）：
    P=$HOME/data/micromamba/envs/adm-deps
    PATH=$P/bin:$PATH \\
    LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread \\
    OPAL_PREFIX=$P micromamba run -n abk-py python -m pytest \\
        tests/python/test_mpi_session/test_mpi_stress_species
"""

from __future__ import annotations

import numpy as np
import pytest
from mpi_scf_cases import (
    REPO_ROOT,
    mpi_session,
)

from test_scf.conftest import H_PP_PATH, diamond_cell
from test_session.si_fixtures import PP_PATH, read_upf

from adm.scf import (
    BOHR_PER_ANGSTROM,
    calc_exc_vxc_lda_pz,
    calc_rho_from_core,
    calc_structure_factor,
    fft_g_to_grid,
    fft_grid_to_g,
    prepare_input,
)
from adm.scf.stress_analytic import calc_stress_analytic, ewald_reference
from adm.scf.stress_multispecies import species_tables_list
from adm.session import (
    Session,
    allocate_stress,
    calc_stress,
    init_stress_staging,
    reference_scf,
    stress_terms,
)
from adm.session._layout import (
    density_g_rows,
    density_rows,
    gather_rows,
    mesh_point_count,
    scatter_rows,
)
from adm.session._reference import _angular_by_species
from adm.session._stress import stress_g_cart_rows, voigt_to_matrix
from adm.session._stress_species import _local_energies

#: 参考 SCF 的收敛门（与 ``test_stress_binding_species.py`` 同一档：应力是能量二阶量）。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 逐项 / 总装 vs 同批次 numpy 参考的判据：``FLOOR + RTOL[ranks]·max|参考|``（house norm，
#: ADR-0050 A1.1①②；C++ 侧 ``stress_total_test.cpp:870-873`` 的 ``TOL·scale`` 同一形态）。
#:
#: 为什么不是纯绝对 1e-12（旧形态 = 18d 验收线）：七项是**对消主导**量——``xc`` 项 = 均匀网格上
#: ``v_xc·ρ`` 体积分再除以体积，中间量 O(1)、结果 O(1e-3)～O(1e-2)；绝对 1e-12 对 ``1e-2`` 量级
#: 等价于要求相对 1e-10，而本机实测相对差已到 ``1.5e-11``（c_si 的 ``xc``/总装，P=1）⇒ 余量仅
#: 十余倍，跨机（另一套 BLAS 派发 / libxc 构建）的求和序残差即可越过。
#:
#: 为什么按 P 分档（ADR-0050 A1.1②「serial 严格 / MPI 放松」）：P=1 的求和序在单进程内确定，
#: P≥2 的每一项都要过 ``allreduce`` 归约树（归约树形状随 P 变，且跨进程）⇒ 同一判据一刀切只能
#: 取最松或最紧。
#:
#: 定档（本机 adm-deps OpenMPI 4.1.6 + adm-deps libxc 5.2.3，2 构型 × P∈{1,2,4} 实测；见
#: CHANGELOG wave-12/23k-b）：逐项/总装最坏相对差 P=1 ``1.5e-11``（c_si 的 xc 与总装）、
#: P=2 ``8.0e-12``、P=4 ``3.5e-14``。取 ``TERM_RTOL[1] = 1e-10``（对 P=1 最坏偏差的判据界
#: 有 **16×** 裕度）、``TERM_RTOL[2] = TERM_RTOL[4] = 1e-9``（对 P=2 最坏 **143×**）——
#: 余量最大的 P=4 之所以与 P=2 同档，是因为归约树差异随 P 单调增大而非随实测抖动走。
#: ``FLOOR`` 保留 ``1e-12``：小量项（``nlcc`` ``O(1e-3)``、对称禁戒分量）的差是机器噪声驱动
#: （实测 ``≤2.4e-17``），用相对项会把它们放到 ``1e-15`` 的地板上——那是不可达的绝对地板。
TERM_FLOOR = 1e-12
TERM_RTOL = {1: 1e-10, 2: 1e-9, 4: 1e-9}
#: 总装判据与逐项同形态（总装是七项之和，量级 ``O(1e-2)``；实测最坏相对差同 ``TERM_RTOL`` 的档）。
TOTAL_FLOOR = 1e-12
TOTAL_RTOL = {1: 1e-10, 2: 1e-9, 4: 1e-9}
#: 跨 rank 归约指纹（P=2/4 vs P=1）：比的是**扣掉输入差之后**的装配增量（见对应用例 docstring）。
#: P=2 实测 ``5.6e-12``（相对 P=1 总装量级）、P=4 ``1.2e-11`` ⇒ 取 ``1e-10``/``1e-9``（38×/93×）。
FINGERPRINT_FLOOR = 1e-12
FINGERPRINT_RTOL = {2: 1e-10, 4: 1e-9}
#: G=0 对角放大错值的最小可区分差（实测 ~1e-2，见 ``test_local_diagonal_uses_per_species_energy``）。
TRAP_TOL = 1e-3
#: 六项（⑦ 单独一节）。
TERM_NAMES = ("kinetic", "hartree", "xc", "local", "nonlocal_kb", "ewald")
#: 验收门覆盖的 rank 数。
ALL_RANKS = (1, 2, 4)

C_PP_PATH = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"

#: 两个多物种构型：``cell``/``fractional`` 为 Bohr 与分数坐标（``pp_paths`` 序 = 物种号序）。
CASES = (
    {
        "name": "c_si_zincblende",
        "cell": diamond_cell(4.36) * BOHR_PER_ANGSTROM,
        "fractional": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
        "symbols": ["Si", "C"],
        "pp_paths": (PP_PATH, C_PP_PATH),
        "cutoff": 20.0,
        "species_index": [0, 1],
        "coreless": [],
    },
    {
        "name": "h2si_triclinic",
        "cell": np.array([[6.0, 0.0, 0.0], [0.9, 6.8, 0.0], [0.3, 0.6, 7.5]]),
        "fractional": np.array(
            [[0.05, 0.08, 0.06], [0.62, 0.44, 0.30], [0.30, 0.72, 0.74]]
        ),
        "symbols": ["H", "H", "Si"],
        "pp_paths": (H_PP_PATH, PP_PATH),
        "cutoff": 20.0,
        "species_index": [0, 0, 1],
        "coreless": [0],
    },
)


# --------------------------------------------------------------------------- 共享 helper
def _tolerance(reference, rtol: float, floor: float) -> float:
    """``floor + rtol·max|reference|``（house norm；定档见常量注释）。"""
    scale = float(np.max(np.abs(np.asarray(reference, dtype=np.float64))))
    return floor + rtol * scale


def _occupations(reference: dict) -> list[np.ndarray]:
    """``reference["occupation"]``：单 k 是一维数组（``run`` 契约），统一成 per-k list。"""
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def _grid_shape(session: Session) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _scatter_vectors(values: np.ndarray, rows: np.ndarray, npt: int) -> np.ndarray:
    """密度行序的 ``(ng, 3)`` 张量 → C-order 全网格（``scatter_rows`` 只管一列，逐列铺）。"""
    return np.stack(
        [scatter_rows(values[:, axis], rows, npt) for axis in range(values.shape[1])], axis=1
    )


def _core_density_grid(session: Session, bags, index, positions, volume) -> np.ndarray:
    """``Σ_κ ρ_c,κ(r)``（C-order 全网格，Bohr⁻³）：逐物种 ``calc_rho_from_core`` + iFFT 相加。

    G 取**驻留 C-order 全网格**（``density_g_rows`` 把行序铺回），不依赖网格枚举规则与 session
    一致——网格错位会静默算错芯密度。MPI 轨的驻留视图已是归并后的串行口径，故本 helper 与
    threads 轨同式。
    """
    rows = density_g_rows(session)
    npt = mesh_point_count(session)
    if np.unique(rows).size != npt:
        raise AssertionError("density 倒空间布局不是 fullmesh：本 helper 的 C-order 桥不适用")
    g_cart = _scatter_vectors(stress_g_cart_rows(session), rows, npt)
    g_norm = np.linalg.norm(g_cart, axis=1)
    shape = _grid_shape(session)
    total = np.zeros(npt)
    for kappa, bag in enumerate(bags):
        if bag["nlcc"] is None:
            continue
        total += np.real(
            fft_g_to_grid(
                calc_rho_from_core(
                    g_norm,
                    calc_structure_factor(
                        g_cart, np.asarray(positions)[np.asarray(index) == kappa]
                    ),
                    np.asarray(bag["mesh"]["r"], dtype=np.float64),
                    np.asarray(bag["mesh"]["rab"], dtype=np.float64),
                    np.asarray(bag["nlcc"], dtype=np.float64),
                    float(volume),
                ),
                shape,
            )
        )
    return total


def _vxc_rows(session: Session, core_grid: np.ndarray) -> np.ndarray:
    """纯 ``v_xc(G)``（密度行序）：``ρ_total = ρ_val + ρ_core`` 的 PZ 势一次 FFT（独立重算）。"""
    valence = gather_rows(
        np.asarray(session.rho_grid()), density_rows(session)
    )
    _, vxc_grid = calc_exc_vxc_lda_pz(valence + np.asarray(core_grid, dtype=np.float64))
    spectrum = np.asarray(fft_grid_to_g(vxc_grid, _grid_shape(session)), dtype=np.complex128)
    return spectrum[density_g_rows(session)]


def _reference_state(session, bags, ewald, occupations, kweights, case, vxc_g) -> dict:
    """同批次输入的 ``calc_stress_analytic`` 多物种 state（``species`` 袋 + ``species_index``）。"""
    return {
        "volume": float(session.volume),
        "cutoff": float(case["cutoff"]),
        "g_cart": stress_g_cart_rows(session),
        "rho_g": np.asarray(session.rho_g(), dtype=np.complex128).copy(),
        "rho_grid": np.asarray(
            gather_rows(np.asarray(session.rho_grid()), density_rows(session)),
            dtype=np.float64,
        ),
        "positions": np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),
        "charges": np.asarray(session.charges(), dtype=np.float64).ravel(),
        "species_index": np.asarray(case["species_index"], dtype=np.int64),
        "species": species_tables_list(bags, use_nlcc=True),
        "vxc_g": vxc_g,
        "ewald": ewald,
        "k_states": [
            {
                "coefficients": np.asarray(session.wfc(ik), dtype=np.complex128).copy(),
                "occupation": occupations[ik],
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64).copy(),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(len(occupations))
        ],
    }


def _case_input(case: dict) -> dict:
    return {
        "cell": np.asarray(case["cell"], dtype=np.float64) / BOHR_PER_ANGSTROM,
        "atoms": {
            "symbols": list(case["symbols"]),
            "positions": np.asarray(case["fractional"], dtype=np.float64).tolist(),
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": float(case["cutoff"]),
        "xc": "lda_pz",
        "pp_path": [str(path) for path in case["pp_paths"]],
    }


# --------------------------------------------------------------- 腿 1/2 夹具（真 SCF，P=1/2/4）
def _species_case(ranks: int, case: dict) -> dict:
    """``ranks`` 个 rank 上跑一遍多物种紧收敛 SCF + 应力备料；产出全部对照量（caller-owned 副本）。"""
    config = prepare_input(_case_input(case))
    assert list(np.asarray(config["species_index"], dtype=np.int64)) == case["species_index"]
    bags = [read_upf(str(path)) for path in case["pp_paths"]]
    with mpi_session(ranks) as session:
        reference = reference_scf(session, config, use_nlcc=False, **TIGHT_SCF)
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        index = np.asarray(config["species_index"], dtype=np.int32)
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(
            cell, positions, charges, float(case["cutoff"]), float(session.volume)
        )
        core_grid = _core_density_grid(session, bags, index, positions, session.volume)
        vxc_g = _vxc_rows(session, core_grid)
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session,
            bags,
            positions,
            charges,
            ewald,
            use_nlcc=True,
            rho_core_grid=core_grid,
            species_index=index,
        )
        occupations = _occupations(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        energies = reference["energy_terms"]
        angular = _angular_by_species(bags)
        terms = stress_terms(session, occupations, kweights, energies, angular, ewald=ewald)
        with_nlcc = stress_terms(
            session, occupations, kweights, energies, angular, ewald=ewald, use_nlcc=True
        )
        production = calc_stress(
            session, occupations, kweights, energies, angular, ewald=ewald, use_nlcc=True
        )
        expected = calc_stress_analytic(
            _reference_state(session, bags, ewald, occupations, kweights, case, vxc_g)
        )
        impl = session._impl
        slots = int(impl.stress_nspecies)
        local_energies = _local_energies(
            impl, stress_g_cart_rows(session), np.asarray(session.rho_g(), dtype=np.complex128)
        )
        local_sum_error = abs(sum(local_energies) - float(energies["vloc"]))
        # 错值变体：每个物种都喂**总** E_loc（G=0 对角被物种数放大），核与装配路径不变。
        wrong_local = np.zeros((3, 3))
        for kappa in range(slots):
            _status, stress_6 = impl.stress_local(float(energies["vloc"]), kappa)
            wrong_local += voigt_to_matrix(stress_6)
        return {
            "ranks": ranks,
            "case": case,
            "slots": slots,
            "terms": {name: np.asarray(terms.terms()[name]).copy() for name in TERM_NAMES},
            "nlcc": np.asarray(with_nlcc.nlcc).copy(),
            "total": np.asarray(with_nlcc.total).copy(),
            "production": np.asarray(production).copy(),
            "expected_terms": {
                name: np.asarray(expected.terms()[name]).copy() for name in TERM_NAMES
            },
            "expected_nlcc": np.asarray(expected.nlcc).copy(),
            "expected_total": np.asarray(expected.total).copy(),
            "local_sum_error": local_sum_error,
            "wrong_local": wrong_local,
        }


@pytest.fixture(scope="module")
def zincblende() -> dict[int, dict]:
    """``c_si_zincblende``（Si + C，双物种都有 NLCC）的 P=1/2/4 三份案例。"""
    return {ranks: _species_case(ranks, CASES[0]) for ranks in ALL_RANKS}


@pytest.fixture(scope="module")
def h2si() -> dict[int, dict]:
    """``h2si_triclinic``（H + H + Si，一个物种两原子 + 一个无芯物种）的 P=1/2/4 三份案例。"""
    return {ranks: _species_case(ranks, CASES[1]) for ranks in ALL_RANKS}


CASE_FIXTURES = ("zincblende", "h2si")
