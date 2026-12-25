"""G2 扩展：驻留参考环对 oracle 的自旋走线（``nspin=2`` × ``xc ∈ {lda_pz, pbe}``）。

三个构型各钉一组收敛量（能量 / 自由能 / 熵 / μ / 力 / 密度 / 逐 k 谱与占据），判据见
``conftest.assert_close``（``atol 1e-8 + rtol 1e-6·|oracle|``，ADR-0050 A1.1①）：

- ``spin_lda_h``：H 原子立方盒、``nspin=2`` + Mermin 展宽（``σ = 0.02``）+ 初始磁矩播种 1 μ_B
  ——开壳层单电子，真磁（``ζ ≠ 0``，不受 ζ=0 对称化影响的物理；ADR-0082 D14），磁矩自洽涌现
  （``m ≈ 0.92``），同时走通"播种破对称 → 双流混合"；
- ``gga1_si``：Si 金刚石 PBE（``nspin=1``）——GGA 势（谱梯度/散度）+ GGA 能量项；
- ``gga2_si``：Si 金刚石 PBE + ``nspin=2``（固定整数占据）——自旋 GGA 的逐通道势与 ``Σ_σ``
  能量；偶数价电子、无播种 ⇒ 两通道对称（``m = 0``），核路径仍逐通道走一遍。

自旋/GGA 的 SCF 比 LDA 非磁更敏感，故 GGA 构型用 ``tol = 1e-10`` 的紧收敛（两种实现都收敛到
同一不动点附近后，``atol 1e-8`` 档的对照才有意义）；**例外**= ``gga2`` oracle 的
``tol_drho`` 取 1e-8 地板（libxc 7.2.1 的 ζ=0 通道 1 ulp 不对称使无对称路径 m 通道有
~2.5e-9 噪声地板，见 ``GGA2_ORACLE_KWARGS`` 注释；对照判据未动）。自旋 LDA 构型跑的是常规 ``SCF_KWARGS``
（``tol = 1e-8``）：两次独立 SCF 的差天然是**收敛残差的量级**，故判据不能停在 ``1e-8`` 绝对界上
（CI 实测 ``1.8e-8`` = 1.8× 收敛门），必须带按量级归一的相对项——见 ``conftest.ORACLE_RTOL``
的定档注释。``stress_fields``（收敛态应力取数面）是自旋/GGA 的**附加**诊断键，只在受支持的物理上出现。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf import run
from adm.scf.input import prepare_input
from adm.session import Session, reference_scf
from test_scf.conftest import (
    DATA_DIR,
    H_CUTOFF_HARTREE,
    H_PP_PATH,
    h_input,
    si_input,
)

from .conftest import (
    SCF_KWARGS,
    THREADING_FORCES_ATOL,
    assert_close,
    assert_matches_oracle,
)

#: tests/data 只带一份 PBE 赝势（ONCV）；多物种×GGA 在 MCP 矩阵里用它代表两个物种。
PBE_PP_PATH = str(DATA_DIR / "Si_ONCV_PBE-1.0.upf")
#: GGA 的紧 SCF：两种实现都收得更深，收敛量对照才能在 1e-8 内（实测 ~1e-10）。
GGA_SCF_KWARGS = {"max_iter": 400, "tol_drho": 1e-10, "tol_energy": 1e-10}
#: ``gga2``（Si PBE nspin=2、``use_symmetry=False``）oracle 的 ``tol_drho`` 地板
#: （libxc 7.2.1 升级 N3a 实测登记，D9 地板先例同形）：libxc 7.2.1 的 ``GGA_C_PBE`` 对
#: ζ=0（ρ_up ≡ ρ_down）给 vrho_up/vrho_down 差 ≤1 ulp（实测 1.1e-16；交换 ``GGA_X_PBE``
#: 仍严格逐位对称）。5.2.3 曾两通道逐位相等 ⇒ m 恒 0；7.1.0 起逐自旋通道求值让两通道的
#: H 差 1 ulp ⇒ Davidson 的收敛轨迹分叉、密度噪声不再跨通道抵消 ⇒ **无对称**路径的
#: ``drho_m`` 残差地板 ~2.5e-9（迭代 68 实测最低；tol_drho ≤ 1e-9 永不收敛）。故 oracle
#: 的 ``tol_drho`` 取 1e-8（= ``run`` 默认收敛门），``tol_energy`` 仍 1e-10；
#: **对照判据 ORACLE_TOL / ORACLE_RTOL 一字未动**——该设置下 oracle 48 迭代收敛（线程配额
#: 单线程门内），与参考环能量差实测 5.4e-9、``rho_spin`` 最坏差 2.82e-8（界 8.7e-8，
#: 裕度 3.25×）、全部收敛量对照过。参考环（resident 路径）与 ``use_symmetry=True`` 的
#: 默认路径不受此地板约束（仍能收 1e-10）。
#: 〔N3a3 勘误注（ADR-0082 D14，2026-12-24）：ζ=0 精确自旋对称化生效后，该 oracle 两通道逐位
#: 对称、``drho_m ≡ 0``，收敛已远好于本门；本地板常量按 N3a 批准**保留**（未放宽/未收紧）。〕
GGA2_ORACLE_DRHO_FLOOR = 1e-8
GGA2_ORACLE_KWARGS = {**GGA_SCF_KWARGS, "tol_drho": GGA2_ORACLE_DRHO_FLOOR}
#: ``spin_lda_h`` oracle 的**迭代预算**登记（N3a3 显式常量＋根因注，D9 同形）。**不是容差地板**：
#: H 原子 nspin2×lda_pz＋σ=0.02（真磁，ζ≠0）的 SCF 尾在 libxc 7.2.1 下收敛更慢，且对 BLAS
#: 线程数敏感——同一 ``tol_drho=tol_energy=1e-8`` 门下实测收敛代数：1/2/4/6/12 线程
#: = 108/91/148/122/**232**（12 线程＝threading 轨不注线程 env 的默认，超过 base 预算
#: ``SCF_KWARGS["max_iter"]=200`` ⇒ oracle 以 ``converged=False`` 被判红）。残差仍单调指数衰减
#: 到收敛门以下（无噪声平台，最小 3.5e-9；1 线程 5.2e-10）⇒ **不放宽任何收敛/对照判据**
#: （``tol_drho``/``tol_energy`` 与 ``ORACLE_TOL``/``ORACLE_RTOL`` 一字未动），只把 oracle 的
#: 迭代预算抬到 400（对最坏实测 232 有 1.72× 裕度；未收敛仍显式红，不静默通过）。
SPIN_LDA_ORACLE_MAX_ITER = 400
SPIN_LDA_ORACLE_KWARGS = {**SCF_KWARGS, "max_iter": SPIN_LDA_ORACLE_MAX_ITER}
#: H 的开壳层展宽（Hartree）：单电子需分数占据（Mermin 自由能）。
SPIN_SMEARING_SIGMA = 0.02
#: 自旋磁矩 absolute 底（A1.7② 实测定档，仅本量；``test_oracle_match`` 的 m≈0 是对称禁戒量，禁动）。
#: CI PR#18 threading 轨（job 150971031780）实测 total_moment |mine−oracle| = 1.009e-7
#: （0.9208666182 vs 0.9208665173），现界 abs=1e-7 ⇒ 选定 4e-7 → 裕度 **3.96×**（≥3×）。
#: 同因：展宽自旋两次独立 SCF 的导出量差可达数倍收敛门；rho_spin 的 6e-8（23k-g）不动。
TOTAL_MOMENT_ATOL = 4e-7


def spin_lda_h_input() -> dict:
    """H 立方盒的共线自旋输入（1 μ_B 播种破对称，展宽 0.02 Ha）。"""
    return h_input(nspin=2, uks=True, initial_magnetization=[1.0])


def gga_si_input(nspin: int = 1) -> dict:
    """Si 金刚石 + PBE 赝势（``nspin=1`` 非磁 / ``nspin=2`` 共线自旋、固定整数占据）。"""
    if nspin == 1:
        return si_input(pp_path=PBE_PP_PATH, xc="pbe")
    return si_input(pp_path=PBE_PP_PATH, xc="pbe", nspin=2, uks=True)


def _run_reference(data: dict, **kwargs) -> dict:
    session = Session()
    try:
        return reference_scf(session, prepare_input(data), **kwargs)
    finally:
        session.clean()


def _assert_spin_contract(reference: dict, oracle: dict, *, expect_moment: bool) -> None:
    """自旋返回契约：``rho_spin`` 双通道、``total_moment`` 同号同量级、附加应力取数面。"""
    assert reference["rho_spin"] is not None
    assert np.asarray(reference["rho_spin"]).shape[-1] == 2
    # rho_spin 是 smearing 分数占据下两次独立 SCF 的导出量：分数占据/自旋通道的噪声
    # 高于收敛门，且最差点 |oracle| 很小 ⇒ 全局 ORACLE_TOL=1e-8 的绝对底不可达。
    # 实测 1.634e-8（CI threading job 150937874329）/ 1.8e-8（ADR A1.7④）取大者
    # → 本量 atol 选定 6e-8 → 裕度 3.33×（≥3×，A1.7②）；ORACLE_TOL 全局不变。
    assert_close(reference["rho_spin"], oracle["rho_spin"], atol=6e-8, label="rho_spin")
    # 总密度 = 两通道之和（返回契约：``rho_grid`` 始终是总价密度）。
    assert np.allclose(
        np.asarray(reference["rho_spin"]).sum(axis=-1),
        reference["rho_grid"],
        atol=1e-12,
        rtol=0.0,
    )
    assert reference["total_moment"] == pytest.approx(
        oracle["total_moment"], abs=TOTAL_MOMENT_ATOL
    )
    if expect_moment:
        assert abs(reference["total_moment"]) > 0.1
    fields = reference["stress_fields"]
    assert fields["nspin"] == 2
    assert fields["rho_spin_grid"].shape == np.asarray(reference["rho_spin"]).shape
    assert fields["vxc_spin"].shape[-1] == 2
    assert len(fields["wfc"]) == 2
    assert fields["grid_g_cart"].shape[1] == 3


@pytest.fixture(scope="module")
def spin_lda_oracle() -> dict:
    # 显式全网格（与 reference_scf 同 k 集；wave-26 S1 翻转 driver 默认后须显式关对称）。
    return run(
        spin_lda_h_input(), **SPIN_LDA_ORACLE_KWARGS, smearing_sigma=SPIN_SMEARING_SIGMA,
        use_symmetry=False
    )


@pytest.fixture(scope="module")
def spin_lda_reference() -> dict:
    # 迭代预算与 oracle 同口径（SPIN_LDA_ORACLE_KWARGS，见该常量注释）：本体系 SCF 尾慢且线程敏感。
    return _run_reference(
        spin_lda_h_input(), **SPIN_LDA_ORACLE_KWARGS, smearing_sigma=SPIN_SMEARING_SIGMA
    )


@pytest.fixture(scope="module")
def gga1_oracle() -> dict:
    return run(gga_si_input(), **GGA_SCF_KWARGS, use_symmetry=False)


@pytest.fixture(scope="module")
def gga1_reference() -> dict:
    return _run_reference(gga_si_input(), **GGA_SCF_KWARGS)


@pytest.fixture(scope="module")
def gga2_oracle() -> dict:
    return run(gga_si_input(2), **GGA2_ORACLE_KWARGS, use_symmetry=False)


@pytest.fixture(scope="module")
def gga2_reference() -> dict:
    return _run_reference(gga_si_input(2), **GGA_SCF_KWARGS)


def test_spin_lda_smearing_matches_oracle(spin_lda_reference, spin_lda_oracle) -> None:
    """自旋 LDA + 展宽 + 磁矩播种：收敛量按 ``assert_close`` 判据（含 rtol 项），磁矩自洽涌现。"""
    # forces 与 Γ-only 用点同因同险（两次独立 SCF 的导出量噪声），逐量覆盖见 THREADING_FORCES_ATOL。
    assert_matches_oracle(
        spin_lda_reference, spin_lda_oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    _assert_spin_contract(spin_lda_reference, spin_lda_oracle, expect_moment=True)


def test_gga_nspin1_matches_oracle(gga1_reference, gga1_oracle) -> None:
    """GGA（PBE）非磁：谱梯度/散度进 XC，收敛量按 ``assert_close`` 判据；无自旋键（``rho_spin=None``）。"""
    # forces 同因同险逐量覆盖（见 THREADING_FORCES_ATOL），非 forces 量不动。
    assert_matches_oracle(
        gga1_reference, gga1_oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    assert gga1_reference["rho_spin"] is None
    assert gga1_reference["stress_fields"]["nspin"] == 1
    assert gga1_reference["stress_fields"]["rho_spin_grid"] is None
    assert gga1_reference["stress_fields"]["xc"] == "pbe"


def test_gga_nspin2_matches_oracle(gga2_reference, gga2_oracle) -> None:
    """自旋 GGA：逐通道 XC 势 + ``Σ_σ`` 能量项，收敛量按 ``assert_close`` 判据（对称解，m = 0）。"""
    # forces 同因同险逐量覆盖（见 THREADING_FORCES_ATOL），非 forces 量不动。
    assert_matches_oracle(
        gga2_reference, gga2_oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    _assert_spin_contract(gga2_reference, gga2_oracle, expect_moment=False)
    assert gga2_reference["stress_fields"]["xc"] == "pbe"


# --------------------------------------------------- 25f-4a：低对称自旋力回归钉（非零力）
def spin_h2_stretched_input() -> dict:
    """拉伸 H2（FM 播种 [1, 1]）：低对称 + 真自旋极化 + 非零力（25f-4a 回归钉）。"""
    length = 8.0
    return {
        "cell": [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        "atoms": {
            "symbols": ["H", "H"],
            "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
            "fractional": False,
        },
        "kmesh": [1, 1, 1],
        "cutoff": H_CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(H_PP_PATH),
        "nspin": 2,
        "initial_magnetization": [1.0, 1.0],
    }


@pytest.fixture(scope="module")
def spin_h2_oracle() -> dict:
    return run(
        spin_h2_stretched_input(), **SCF_KWARGS, smearing_sigma=0.005, use_symmetry=False
    )


@pytest.fixture(scope="module")
def spin_h2_reference() -> dict:
    return _run_reference(spin_h2_stretched_input(), **SCF_KWARGS, smearing_sigma=0.005)


def test_spin_low_symmetry_forces_match_oracle(spin_h2_reference, spin_h2_oracle) -> None:
    """25f-4a：低对称自旋构型（非零 KB 力）forces 对 oracle 容差对照。"""
    assert_close(
        np.asarray(spin_h2_reference["forces"], dtype=np.float64),
        np.asarray(spin_h2_oracle["forces"], dtype=np.float64),
        atol=THREADING_FORCES_ATOL,
        label="forces",
    )
    assert float(np.max(np.abs(np.asarray(spin_h2_oracle["forces"])))) > 1e-4, (
        "低对称构型力须非零（否则无区分度）"
    )
