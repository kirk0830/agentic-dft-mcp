"""GGA（PBE）进 ``run`` 生产流（BL-spin-08；ADR-0031/0032 决策4/6，ADR-0008，ADR-0020）。

被测（**驱动层接线**，kernel 本体零改：``potential.py`` / ``_potential.py`` / ``_energy.py`` /
``forces.py`` 一字未动）：

- ``adm.scf.input``：``SUPPORTED_XC`` 开放 ``"pbe"``（默认仍 ``"lda_pz"``）。
- ``driver._setup``：``_resolve_calc_exc_vxc`` 的 ``xc`` × ``nspin`` 二维解析（LDA/GGA ×
  非极化/极化四格）、``_is_gga``（注入点参数形状）、``_validate_pseudopotential`` 的
  ``xc``-aware 泛函门（pp-data.md：赝势生成泛函须与 XC 同族）。
- ``driver._driver``：GGA 时把 ``g_cart``/``grid_shape`` **成对**转发给 ``_calc_xc_grids``
  （05 的成对校验已就绪），LDA 时都不传（既有轨迹逐位不变）；能量/势/力装配沿用 06b/07 的
  形状泛化表达式。

期望值来源（不是实现自证）：

- **GGA 内核口径**（nspin=1 接线）：``energy_terms["xc"]`` 必须**逐位**等于用
  ``calc_exc_vxc_gga_libxc`` 在返回密度上重算的 ``Ω/npt·Σ ρ·ε_xc``（同一 kernel、同一
  g_cart/grid_shape；若驱动错用 LDA 核/漏传梯度参数，重算值差 O(1e-2)）。实测 dif = 0.0。
- **自洽恒等式** ``E = Σf·ε − E_H − ∫ρ_val·v_xc + E_xc + E_Ewald``：只有 H 里的 ``v_xc``
  与能量里的 ``v_xc`` 是同一个 GGA 场（含散度项）时才成立（实测 |gap| ≤ 5e-9 Ha；
  若 GGA 势漏散度项，这条 O(1 Ha) 破缺）。
- **ζ=0 端到端退化硬门**：``xc="pbe", nspin=2``（零初始磁矩）== ``xc="pbe", nspin=1``。
  两条 GGA 路径（``calc_exc_vxc_gga_spin_libxc`` / ``calc_exc_vxc_gga_libxc``）的差别只在
  libxc 极化/非极化求值路径（kernel 级实测 4.4e-16；libxc 7.2.1 复测 exc/vrho ≤2.8e-17）
  + Davidson 逐带收敛判据的放大。
  实测（``tol_drho=tol_energy=1e-10``，见 ``_SCF_TOL``）：DENSE/3 Ha 为机器精度
  （|ΔE| = 1.8e-15、Δρ = 3.1e-16），MATRIX_FREE/8 Ha 为 |ΔE| = 4.6e-11、Δρ = 2.5e-10、
  |Δε| = 7.6e-12。容差取 ``1e-8``/``1e-7``（留 ≥200 倍余量，仍比任何错通道/漏 Σ_σ 的
  O(1e-2) 小 6 个量级）。
- **播种不钉假磁矩**：Si 是非磁体系，``initial_magnetization=[0.5, 0.5]`` 只给起点，自洽解
  必须弛豫回 ``ζ ≈ 0``（实测 |moment| ≤ 1.6e-15），能量回到非磁 GGA 解（实测 ΔE = 4.3e-11）。
- 力经 07 装配（BL-spin-07 的通道平均/拼接在 GGA 的 ``vxc (npt,nspin)`` 上同形）：形状
  ``(natom, 3)``、有限，理想金刚石位置残力 ~1e-12 eV/Å（GGA 力 FD 硬门是 BL-spin-09，
  本卡只钉"经 07 零改可用"）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_gga_driver.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    BOHR_PER_ANGSTROM,
    EigensolverStrategy,
    HARTREE_TO_EV,
    calc_exc_vxc_gga_libxc,
    calc_exc_vxc_gga_spin_libxc,
    calc_exc_vxc_lda_pz,
    calc_exc_vxc_lda_spin,
    libxc,
    prepare_input,
    run,
)
from adm.scf.driver import _resolve_calc_exc_vxc  # noqa: E402
from adm.scf.driver._setup import _is_gga  # noqa: E402  (新步骤函数未进包命名空间)

from .conftest import DATA_DIR, PP_PATH, si_input  # noqa: E402  (包级共享常量/体系 helper)

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：GGA 端到端用例跳过，纯解析/门校验用例仍跑
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: PBE 赝势（core_correction=F 无 NLCC）：与 ``xc="pbe"`` 物理匹配（docs/design/pp-data.md）。
PBE_PP_PATH = DATA_DIR / "Si_ONCV_PBE-1.0.upf"
#: golden 小截断（``ng = 65``，稠密 ``eigh`` 廉价）。
GOLDEN_CUTOFF_HARTREE = 3.0
#: 生产策略（矩阵自由）的截断：``ng = 283``，Davidson 暖启动轨迹更接近生产。
PRODUCTION_CUTOFF_HARTREE = 8.0
#: ζ=0 退化硬门的 SCF 收敛阈值（比默认 1e-8 深两个量级：把 Davidson 残差放大压到容差以下）。
_SCF_TOL = 1e-10
#: ζ=0 退化容差（实测见模块 docstring：DENSE 机器精度 / MATRIX_FREE |ΔE| = 4.6e-11、Δρ = 2.5e-10）。
TOL_ZETA0_ENERGY = 1e-8
TOL_ZETA0_DENSITY = 1e-7
TOL_ZETA0_SPECTRUM = 1e-8
#: **通道对称地板**（绝对，Hartree；libxc 7.2.1 升级 N3a 实测登记，D9 地板先例同形）：
#: ζ=0（ρ_up ≡ ρ_down）时 libxc 7.2.1 的 ``GGA_C_PBE`` 给 vrho_up/vrho_down 差 ≤1 ulp
#: （实测 1.1e-16；交换 ``GGA_X_PBE`` 仍**严格逐位**对称、σ 势亦逐位对称）。5.2.3 两通道
#: 逐位相等，7.1.0 起逐自旋通道求值 ⇒ 相关项端点留末位差。地板取 1e-15（实测 9× 余量），
#: 仍比任何错通道/错掩码的 O(1e-2..1e0) 小 13 个数量级。
#: 〔N3a3 注（ADR-0082 D14）：ζ=0 精确对称化之后，核返回的两通道势已逐位相等（差 0 ≤ 地板）；
#: 本地板按 N3a 批准**保留**不变（未回退/未收紧）。〕
ZETA0_CHANNEL_POTENTIAL_FLOOR = 1e-15
#: 同一 1 ulp 势差经 Davidson 放大到**谱**的幅度地板（绝对，Hartree）：实测 DENSE 2.7e-15 /
#: MATRIX_FREE 1.8e-15（N3a 7.2.1 实测；5.2.3 两通道谱逐位相同）。地板取 1e-13（~37×）。
#: 〔N3a3 注：ζ=0 势对称化后两通道哈密顿量逐位相同 ⇒ 谱差同步缩到 0；地板按批准保留。〕
ZETA0_CHANNEL_SPECTRUM_FLOOR = 1e-13
#: GGA 力经 07 的容差（eV/Å）：理想金刚石位置残力实测 ~1e-12（ζ=0 与播种解一致到 4e-12）。
TOL_FORCE_EV_PER_ANGSTROM = 1e-4
#: XC 能量 vs 同核重算的相对项（house norm ``abs + XC_RTOL·|reference|``，卡 B ``assert_close``
#: 同形；复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py + libxc 实测 ``dif = 0.0``（模块 docstring 记录）@ |xc| O(1) ⇒
#: 选定 1e-10，裕度 ≫3×；原绝对底 1e-12 保留作小量地板；ζ=0 硬门等物理判据不动。
XC_RTOL = 1e-10
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM


def si_pbe_input(**overrides):
    """Si 金刚石 + PBE 赝势输入 dict（``xc="pbe"``；契约见 :mod:`adm.scf.input`）。"""
    data = {"xc": "pbe", "pp_path": str(PBE_PP_PATH)}
    data.update(overrides)
    return si_input(**data)


# --------------------------------------------------------------------- xc 注入点二维解析


def test_xc_resolution_is_two_dimensional_and_gga_pair_is_flagged():
    """``None`` 缺省值按 ``xc`` × ``nspin`` 四格解析；GGA 参数形状由 ``_is_gga`` 单点判定。"""
    assert _resolve_calc_exc_vxc(None, 1, "lda_pz") is calc_exc_vxc_lda_pz
    assert _resolve_calc_exc_vxc(None, 2, "lda_pz") is calc_exc_vxc_lda_spin
    assert _resolve_calc_exc_vxc(None, 1, "pbe") is calc_exc_vxc_gga_libxc
    assert _resolve_calc_exc_vxc(None, 2, "pbe") is calc_exc_vxc_gga_spin_libxc
    # 显式注入原样透传（不因 xc 覆盖用户的 callable）。
    custom = lambda rho, g_cart, grid_shape: (rho, rho)  # noqa: E731  (测试替身)
    assert _resolve_calc_exc_vxc(custom, 2, "pbe") is custom

    assert _is_gga("pbe") is True
    assert _is_gga("lda_pz") is False


# --------------------------------------------------------------- 输入白名单 + 泛函门（xc-aware）


def test_pbe_is_accepted_and_the_functional_gate_requires_matching_pseudopotential():
    """``xc="pbe"`` 进白名单；PBE↔LDA 赝势失配（两个方向）在 setup 边界拒绝，不跑 SCF。"""
    assert prepare_input(si_pbe_input())["xc"] == "pbe"
    assert prepare_input(si_input())["xc"] == "lda_pz"  # 默认仍是 LDA

    with pytest.raises(ValueError, match="does not match"):
        run(si_pbe_input(pp_path=str(PP_PATH)))  # PBE XC + LDA 赝势
    with pytest.raises(ValueError, match="does not match"):
        run(si_input(pp_path=str(PBE_PP_PATH)))  # LDA XC + PBE 赝势


# ------------------------------------------------------------- nspin=1 GGA 接线 + 内核口径


@needs_libxc
def test_nspin1_gga_scf_converges_and_uses_the_gga_kernel():
    """``xc="pbe", nspin=1`` 端到端收敛：E_xc 等于 GGA 核重算值，自洽恒等式成立，且区别于 LDA。"""
    result = run(si_pbe_input(cutoff=PRODUCTION_CUTOFF_HARTREE), max_iter=400)
    terms = result["energy_terms"]
    pws = result["pws"]

    assert result["converged"] is True
    assert result["charge"] == pytest.approx(result["n_electrons"], rel=1e-10)
    assert result["drho_history"][-1] < 1e-8  # tol_drho

    # 内核口径（同 kernel、同 g_cart/grid_shape 重算，无 NLCC ⇒ ρ_xc = ρ_val）：实测 dif = 0.0。
    exc, vxc = calc_exc_vxc_gga_libxc(
        result["rho_grid"], pws["g_cart"], tuple(pws["grid_shape"])
    )
    recomputed_xc = (pws["volume"] / pws["npt"]) * np.sum(result["rho_grid"] * exc)
    assert terms["xc"] == pytest.approx(recomputed_xc, rel=XC_RTOL, abs=1e-12)
    assert terms["xc"] < 0.0 and np.all(np.isfinite(vxc))

    # 自洽恒等式：H 里的 v_xc（含 GGA 散度项）与能量里的 v_xc 必须是同一个场（实测 |gap| ≤ 5e-9）。
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(result["energy"], abs=1e-6)

    # 能量量级与"GGA ≠ LDA"：实测 8 Ha / Γ 下 E_PBE = −7.24918 Ha（LDA 为 −9.05282 Ha）。
    assert -9.0 < result["energy"] < -6.0
    lda = run(si_input(cutoff=PRODUCTION_CUTOFF_HARTREE), max_iter=400)
    assert lda["converged"] is True
    assert result["energy"] - lda["energy"] > 1e-3  # 实测 +1.80 Ha


# --------------------------------------------------------------------- ζ=0 端到端退化硬门


@pytest.mark.parametrize(
    "eigensolver,cutoff",
    [(EigensolverStrategy.DENSE, GOLDEN_CUTOFF_HARTREE),
     (EigensolverStrategy.MATRIX_FREE, PRODUCTION_CUTOFF_HARTREE)],
)
@needs_libxc
def test_zeta0_gga_spin_degenerates_to_nspin1(eigensolver, cutoff):
    """``xc="pbe", nspin=2``（零初始磁矩）退化 ``nspin=1``：能量/密度/电荷/谱/占据一致。

    两条 GGA 路径（极化 ``calc_exc_vxc_gga_spin_libxc`` vs 非极化 ``calc_exc_vxc_gga_libxc``）
    在 ζ=0 的差别只有 libxc 求值路径与 Davidson 残差（kernel 级 4.4e-16，见 BL-spin-02）；
    degeneracy 自动补偿（每通道占据 1 ⇒ 总占据仍 2），故两通道谱逐位相同。
    """
    reference = run(
        si_pbe_input(cutoff=cutoff), max_iter=400, tol_drho=_SCF_TOL, tol_energy=_SCF_TOL,
        eigensolver=eigensolver,
    )
    spin = run(
        si_pbe_input(cutoff=cutoff, nspin=2, initial_magnetization=[0.0, 0.0]), max_iter=400,
        tol_drho=_SCF_TOL, tol_energy=_SCF_TOL, eigensolver=eigensolver,
    )

    assert spin["converged"] is True and reference["converged"] is True
    assert spin["energy"] == pytest.approx(reference["energy"], rel=0.0, abs=TOL_ZETA0_ENERGY)
    assert spin["free_energy"] == pytest.approx(
        reference["free_energy"], rel=0.0, abs=TOL_ZETA0_ENERGY
    )
    assert spin["entropy"] == reference["entropy"] == 0.0
    assert spin["fermi_energy"] is None and reference["fermi_energy"] is None
    assert float(np.max(np.abs(spin["rho_grid"] - reference["rho_grid"]))) < TOL_ZETA0_DENSITY
    assert spin["charge"] - reference["charge"] == pytest.approx(0.0, abs=1e-10)
    assert spin["charge"] == pytest.approx(spin["n_electrons"], rel=1e-10)

    # ρ_up ≡ ρ_down（ζ=0 逐位）；总密度是通道和；总磁矩恰为 0。
    assert np.array_equal(spin["rho_spin"][..., 0], spin["rho_spin"][..., 1])
    assert np.array_equal(spin["rho_spin"].sum(axis=-1), spin["rho_grid"])
    assert spin["total_moment"] == 0.0
    # ζ=0 的上下势对称（GGA 核在 ρ_up ≡ ρ_down 上对称，BL-spin-02）：libxc 7.2.1 的交换项仍
    # 逐位对称，相关项留 ≤1 ulp 末位差 ⇒ 判据走登记地板（见 ZETA0_CHANNEL_POTENTIAL_FLOOR）；
    # N3a3 ζ=0 对称化（ADR-0082 D14）后核返回两通道势逐位相等（差 0），地板按批准保留。
    _, vxc_spin = calc_exc_vxc_gga_spin_libxc(
        spin["rho_spin"], spin["pws"]["g_cart"], tuple(spin["pws"]["grid_shape"])
    )
    assert float(np.max(np.abs(vxc_spin[..., 0] - vxc_spin[..., 1]))) <= (
        ZETA0_CHANNEL_POTENTIAL_FLOOR
    )

    # 谱/占据逐通道退化（占据乘回 degeneracy ×2 后与 nspin=1 一致）。
    assert len(spin["evals"]) == len(spin["occupation"]) == 2
    # 两通道谱：1 ulp 势差经 Davidson 放大到 ≤3e-15（5.2.3 逐位相同）⇒ 走登记地板。
    assert float(np.max(np.abs(spin["evals"][0] - spin["evals"][1]))) <= (
        ZETA0_CHANNEL_SPECTRUM_FLOOR
    )
    for ispin in range(2):
        assert float(np.max(np.abs(spin["evals"][ispin] - reference["evals"]))) < (
            TOL_ZETA0_SPECTRUM
        )
        assert np.allclose(2.0 * spin["occupation"][ispin], reference["occupation"], atol=1e-10)

    # GGA 力经 07 装配（BL-spin-07 的通道装配在 (npt,nspin) vxc 上同形）：
    # 形状 (natom,3)、有限、ζ=0 时退化到 nspin=1 的力。
    assert spin["forces"].shape == reference["forces"].shape == (2, 3)
    assert np.all(np.isfinite(spin["forces"]))
    assert np.max(np.abs(spin["forces"] - reference["forces"])) * EV_PER_HARTREE_BOHR < (
        TOL_FORCE_EV_PER_ANGSTROM
    )


# --------------------------------------------------------- GGA 自旋播种：非磁弛豫 + 力可用


@pytest.mark.slow
@pytest.mark.parametrize(
    "eigensolver,cutoff",
    [(EigensolverStrategy.DENSE, GOLDEN_CUTOFF_HARTREE),
     (EigensolverStrategy.MATRIX_FREE, PRODUCTION_CUTOFF_HARTREE)],
)
@needs_libxc
def test_seeded_gga_spin_relaxes_to_the_nonmagnetic_solution(eigensolver, cutoff):
    """Si（非磁）GGA 自旋播种后弛豫回 ζ≈0：种子只给起点，不钉假磁矩；力经 07 有限且为 0。"""
    seeded = run(
        si_pbe_input(cutoff=cutoff, nspin=2, initial_magnetization=[0.5, 0.5]), max_iter=400,
        eigensolver=eigensolver,
    )
    plain = run(si_pbe_input(cutoff=cutoff), max_iter=400, eigensolver=eigensolver)

    assert seeded["converged"] is True and plain["converged"] is True
    assert abs(seeded["total_moment"]) < 1e-8  # 实测 ≤ 1.6e-15
    assert seeded["energy"] == pytest.approx(plain["energy"], rel=0.0, abs=1e-6)  # 实测 4.3e-11
    assert seeded["charge"] == pytest.approx(seeded["n_electrons"], rel=1e-10)
    # GGA 力（09 才做 FD 硬门；本卡只钉"经 07 零改可用"）：理想位置残力 ≈ 0。
    assert seeded["forces"].shape == (2, 3)
    assert np.all(np.isfinite(seeded["forces"]))
    assert np.max(np.abs(seeded["forces"])) * EV_PER_HARTREE_BOHR < TOL_FORCE_EV_PER_ANGSTROM
