"""T5b 参考 SCF 环测试包共享夹具 / oracle 对照 helper（G2-G5）。

本文件只承载：体系输入构造（Si Γ / Si 2×2×2 / SiC / σ>0）、``run`` oracle 与
``reference_scf`` 的 package-scope 结果、以及"收敛量对 oracle"的统一断言 helper。断言本体在
各 test 模块。

为什么 package scope：每个 SCF 结果都是秒级计算，同一份结果被多个模块消费；oracle 与参考环
各自只跑一次。``reference_scf`` 消耗调用方 session，故夹具在 ``run_reference`` 里 ``clean()``
（生命周期归夹具）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import run  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.session import Session, reference_scf  # noqa: E402
from test_scf.conftest import (  # noqa: E402  (Si 体系常量 / 输入构造)
    DATA_DIR,
    H_CELL_ANGSTROM,
    H_CUTOFF_HARTREE,
    H_PP_PATH,
    PP_PATH,
    si_input,
    diamond_cell,
)

#: 参考环对 oracle 的收敛量判据 = ``ORACLE_TOL + ORACLE_RTOL·|oracle|``（house norm，ADR-0050 A1.1①）。
#:
#: 为什么不是单一绝对界（ADR-0050 A1.1①「对消主导量用相对容差」）：参考环（C++ 驻留会话）与
#: ``run``（纯 Python）是**两次独立的 SCF**，各自只保证收敛到 ``SCF_KWARGS`` 的收敛门内
#: （``tol_drho``/``tol_energy`` = ``1e-8``）⇒ 两者之差天然是**收敛残差的量级**，与能量/密度绝对值
#: 一同被对消放大。旧判据把 ``1e-8`` 当绝对界，恰与收敛门同量级（余量 1×），跨编译器求和序一变
#: （CI noble GCC 13.3 + 另一份 libxc）就红（实测 ``-0.4693626985231363`` vs ``-0.469362716493079``
#: = ``1.8e-8`` = 1.8× 收敛门）。故：
#:
#: * ``ORACLE_TOL``（绝对底）兜「小量 / 对称禁戒分量」——那些量的差由机器噪声而非量级决定；
#: * ``ORACLE_RTOL``（相对项）兜「对消主导、量级 O(1) 以上」的量——差随量级放大。
#:
#: 定档（A1.7② 实测定档；本机 abk-py + adm-deps libxc 5.2.3、7 个构型逐量实测，见 CHANGELOG
#: wave-12/23k-b）：本机最坏绝对偏差 ``4.7e-9``（spin LDA 能量）/ 最坏相对偏差 ``8.8e-8``；
#: 量级到 ``1.02e1``（SiC 能量）；CI 最坏单量 ``1.8e-8``（spin LDA 能量 ``|oracle| = 0.469``
#: ⇒ 相对 ``3.8e-8`` = 1.8× 收敛门）。故取 ``ORACLE_RTOL = 1e-6``：
#:
#: * 该量的判据界 = ``1e-8 + 4.7e-7 = 4.8e-7`` ⇒ 对 CI 最坏有 **26×** 裕度、对本机最坏有 **100×**；
#: * 量级 ``1e1`` 的能量的界 ``1e-5``（相对 ``1e-6``）仍比真实实现差异（漏项/错系数 ``1e-3`` 档）
#:   小三个量级，故不掩盖任何公式错；
#: * ``ORACLE_TOL`` 保持 ``1e-8``（= 1× 收敛门）：小量（``|oracle| ≲ 1e-2``）与对称禁戒分量的差
#:   由机器噪声而非量级决定，用它们自己的地板，不随大幅值量的相对项一起被放大。
ORACLE_TOL = 1e-8
ORACLE_RTOL = 1e-6
#: threading 族 forces 的逐量绝对底。对齐 mpi 族 ``MPI_FORCES_ATOL`` 的 6e-8 档，但**属不同族**
#: （mpi 用点走 mpi 自己的常数，禁跨族 import）。
#: A1.7② 实测定档：CI PR#18 threading 轨（job 150971031780）实测 forces |mine−oracle|
#: = 1.262e-8，现界 ``ORACLE_TOL + ORACLE_RTOL·|oracle|``（最差点 |oracle| 小 ⇒ ≈1e-8）
#: ⇒ 选定 6e-8 → 裕度 **4.69×**（≥3×）。同因：两次独立 SCF 各收敛 1e-8，力是导出量，
#: 差可达数倍收敛门（与 mpi 轨实测同值同因）。只经 ``atol_overrides`` 作用于 forces，
#: 全局 ORACLE_TOL 与其他量（含 n_electrons/charge 物理不变量）不变。
THREADING_FORCES_ATOL = 6e-8
#: 常规 SCF 收敛门（与 ``run`` 缺省一致）。
SCF_KWARGS = {"max_iter": 200, "tol_drho": 1e-8, "tol_energy": 1e-8}


#: zincblende SiC（异核多物种：ΣZ = 4 + 4 = 8，偶电子闭壳层）。
C_PP_PATH = DATA_DIR / "C.LDA.UPF"
SIC_LATTICE_ANGSTROM = 4.36
SIC_CUTOFF_HARTREE = 20.0
SIC_SCF_KWARGS = {"max_iter": 300, "tol_drho": 1e-10, "tol_energy": 1e-10}
SIC_EXPECTED_ELECTRONS = 8.0

#: 温度展宽（Hartree）：wave-2/10 实测让 Si Γ-only 自洽收敛（Mermin F = E − σS）。
SMEARING_SIGMA = 0.02

#: Si 2×2×2 MP 的非 Γ k 网格（权重均匀 1/8）。
MULTIK_KPOINTS = (2, 2, 2)
MULTIK_EXPECTED_NK = 8

def sic_input() -> dict:
    """SiC 输入 dict（Si/C 两赝势、20 Ha、zincblende 理想位）。"""
    cell = diamond_cell(SIC_LATTICE_ANGSTROM)
    atoms = {
        "symbols": ["Si", "C"],
        "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        "fractional": True,
    }
    return si_input(
        cutoff=SIC_CUTOFF_HARTREE,
        pp_path=[str(PP_PATH), str(C_PP_PATH)],
        cell=cell,
        atoms=atoms,
    )


def multik_input() -> dict:
    """Si 金刚石 2×2×2 MP 网格输入（非 Γ：8 个 k 点，等权重）。"""
    return si_input(kmesh=list(MULTIK_KPOINTS))


def per_k_values(values) -> list[np.ndarray]:
    """把 ``run`` 的 ``evals``/``occupation`` 规整成"逐 k 一维数组"的 list。"""
    if isinstance(values, (list, tuple)):
        return [np.asarray(item, dtype=np.float64) for item in values]
    return [np.asarray(values, dtype=np.float64)]


def assert_close(mine, oracle, *, atol: float = ORACLE_TOL, rtol: float = ORACLE_RTOL,
                 label: str = "value") -> None:
    """``|mine − oracle| ≤ atol + rtol·|oracle|``（标量 / 数组同一判据，house norm）。

    相对项按 **oracle 的量级** 归一（不是两侧最大值），故 ``oracle`` 是判据的锚——调用方须把
    「独立期望值」放 ``oracle`` 位。形状不一致直接报错（不是更宽的容差能掩盖的差异）。
    """
    mine = np.asarray(mine, dtype=np.float64)
    oracle = np.asarray(oracle, dtype=np.float64)
    if mine.shape != oracle.shape:
        raise AssertionError(f"{label}: 形状不一致 {mine.shape} != {oracle.shape}")
    difference = np.abs(mine - oracle)
    bound = atol + rtol * np.abs(oracle)
    if difference.size == 0 or not np.any(difference > bound):
        return
    index = np.unravel_index(int(np.argmax(difference - bound)), difference.shape)
    raise AssertionError(
        f"{label}: |mine-oracle| = {float(difference[index]):.3e} > "
        f"{atol:.1e} + {rtol:.1e}·|oracle| = {float(bound[index]):.3e}"
        f"（最坏点 {index}，oracle = {float(oracle[index]):.17g}）"
    )


def assert_matches_oracle(reference: dict, oracle: dict, *, atol: float = ORACLE_TOL,
                          rtol: float = ORACLE_RTOL,
                          atol_overrides: dict[str, float] | None = None) -> None:
    """收敛量逐项对照（迭代数可异；比能量/自由能/熵/μ/力/密度/电荷/逐 k 谱与占据）。

    判据统一走 :func:`assert_close`（``atol + rtol·|oracle|``）——**单一口子**，禁在各用例里散改。
    ``atol_overrides`` 允许**按量**抬高绝对底（逐量覆盖，默认空 = 行为逐字不变）；只作用于走
    :func:`assert_close` 的对消量，不触碰 ``n_electrons``/``charge`` 的物理不变量纯绝对判据。
    ``n_electrons`` 与 ``charge`` 是**物理不变量**（``∫ρ = ΣZ``，两侧用同一批解析价电荷），实测差
    ``≤ 2.7e-15``，不是对消主导量，故保持绝对判据不放宽（ADR-0050 A1.1① 只针对对消残差）。
    """
    overrides = atol_overrides or {}
    assert reference["converged"] is True
    assert oracle["converged"] is True
    for key in ("energy", "free_energy", "entropy"):
        assert_close(reference[key], oracle[key], atol=overrides.get(key, atol), rtol=rtol,
                     label=key)
    if oracle["fermi_energy"] is None:
        assert reference["fermi_energy"] is None
    else:
        assert_close(reference["fermi_energy"], oracle["fermi_energy"],
                     atol=overrides.get("fermi_energy", atol), rtol=rtol, label="fermi_energy")
    for key in ("forces", "rho_grid"):
        assert_close(reference[key], oracle[key], atol=overrides.get(key, atol), rtol=rtol,
                     label=key)
    assert reference["n_electrons"] == pytest.approx(oracle["n_electrons"], abs=1e-12)
    # 电荷中性：∫ρ = ΣZ（参考环的 charge 由 caller-owned 密度现算）。
    assert reference["charge"] == pytest.approx(reference["n_electrons"], abs=1e-8)
    reference_spectra = per_k_values(reference["evals"])
    oracle_spectra = per_k_values(oracle["evals"])
    assert len(reference_spectra) == len(oracle_spectra)
    for ik, (reference_band, oracle_band) in enumerate(zip(reference_spectra, oracle_spectra)):
        assert_close(reference_band, oracle_band, atol=overrides.get("evals", atol), rtol=rtol,
                     label=f"evals[{ik}]")
    reference_occupations = per_k_values(reference["occupation"])
    oracle_occupations = per_k_values(oracle["occupation"])
    assert len(reference_occupations) == len(oracle_occupations)
    for ik, (reference_occupation, oracle_occupation) in enumerate(
        zip(reference_occupations, oracle_occupations)
    ):
        assert_close(reference_occupation, oracle_occupation,
                     atol=overrides.get("occupation", atol), rtol=rtol,
                     label=f"occupation[{ik}]")


def run_reference(data: dict, **kwargs) -> dict:
    """新建 session 跑一次参考环，跑完 ``clean()``（返回值是 caller-owned plain dict）。

    两侧**一律走缺省残差门**（``DEFAULT_RESIDUAL_TOLERANCE`` = 1e-5 Ha，ADR-0083 D10）：
    ADR-0083 D13 后精度由 |Δε| 门（缺省 1e-10）自第二轮驱动，warm-start 猜首轮不判收敛 ⇒ 缺省
    tolR=1e-5 即保住跨轨/精度门（实测两轨差仍在 ``ORACLE_TOL``/forces ``6e-8`` 内），故**不再**
    需要 per-fixture 紧残差注入（统一缺省；DB-C1-R 的 1e-10 注入随 D13 撤销）。
    """
    session = Session()
    try:
        return reference_scf(session, prepare_input(data), **kwargs)
    finally:
        session.clean()


#: ``run`` oracle 一律显式 ``use_symmetry=False``：``reference_scf``（Session 驻留链）没有对称
#: 约化路径，按全 MP 网格 k 序；wave-26 S1 翻转 driver 默认后，不显式关会让 oracle 走 ir-k
#: 与参考环形状/轨迹不一致（Γ-only 也差 ~2.6e-8 > ORACLE_TOL）。
ORACLE_RUN_KWARGS = {"use_symmetry": False}


@pytest.fixture(scope="package")
def si_oracle() -> dict:
    """Si 金刚石 Γ-only 的 ``run`` oracle（全网格，显式关对称）。"""
    return run(si_input(), **SCF_KWARGS, **ORACLE_RUN_KWARGS)


@pytest.fixture(scope="package")
def si_reference() -> dict:
    """Si 金刚石 Γ-only 的参考环结果。"""
    return run_reference(si_input(), **SCF_KWARGS)


@pytest.fixture(scope="package")
def multik_oracle() -> dict:
    return run(multik_input(), **SCF_KWARGS, **ORACLE_RUN_KWARGS)


@pytest.fixture(scope="package")
def multik_reference() -> dict:
    return run_reference(multik_input(), **SCF_KWARGS)


@pytest.fixture(scope="package")
def sic_oracle() -> dict:
    return run(sic_input(), **SIC_SCF_KWARGS, **ORACLE_RUN_KWARGS)


@pytest.fixture(scope="package")
def sic_reference() -> dict:
    return run_reference(sic_input(), **SIC_SCF_KWARGS)


@pytest.fixture(scope="package")
def sigma_oracle() -> dict:
    return run(si_input(), **SCF_KWARGS, smearing_sigma=SMEARING_SIGMA, **ORACLE_RUN_KWARGS)


@pytest.fixture(scope="package")
def sigma_reference() -> dict:
    return run_reference(si_input(), **SCF_KWARGS, smearing_sigma=SMEARING_SIGMA)
