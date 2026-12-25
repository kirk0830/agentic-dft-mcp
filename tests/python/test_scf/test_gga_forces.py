"""GGA（PBE）自旋解析力有限差分硬门（BL-spin-09；ADR-0032 决策6，ADR-0008，ADR-0016）。

**纯验证卡：产品代码零改**。被测链路：

- ``adm.scf.forces.calc_forces`` 的 19 位置参 + keyword-only ``species_index`` 签名与四项实现
  不变；GGA 的 ``v_xc = v_ρ − ∇·A`` 与
  LDA 自旋势同形 ``(npt, nspin)``，故 BL-spin-07 的装配（局域项喂**总价密度**、``v_xc`` 只进
  NLCC 芯力取**通道平均**、KB 力逐 k **拼接两通道带/占据**）对 GGA **形状泛化**，无一行改动。
- ``Si_ONCV_PBE-1.0.upf`` 的 ``core_correction=F``（**无 NLCC**）⇒ GGA 力 = 局域（总价密度）
  + KB（拼接）+ Ewald（纯离子）；``v_xc`` **不进力**、``core_form_factor`` 恒为 ``None``。
  GGA 与 LDA 力的差别只经自洽密度，不经力公式。**GGA + NLCC 芯力**（``∫v_xc ∂ρ_core/∂R``）
  需要 PBE 族带 NLCC 的赝势（现数据中不存在）⇒ 独立未来项，本卡不验。

期望值来源（**独立物理锚点**，非实现自证）：

1. **Si 位移金刚石 PBE 全 SCF 力 FD**（``validate_forces_fd``，Γ-only，8 Ha，紧 SCF
   ``tol_drho = tol_energy = 1e-10``）：``nspin=2`` 播种 ``[0.5, 0.5]`` 破对称起步，自洽弛豫回
   非磁（moment ≈ 0），但走完整自旋装配；解析力 vs 总能中心差分实测 ``max|ΔF| = 6.3e-9 eV/Å``。
   若局域项只喂单通道（力减半 ~0.73 eV/Å）或 KB 漏拼接一通道，这一门立即失败。
   **注意**：播种自旋 + ``MATRIX_FREE`` 在个别 ±h 扰动态上磁矩混合会停滞（drho ~1e-6，
   800 迭代不收敛）——这是 09 探针实测的**收敛路径**问题，与本卡无关；故自旋 FD 用
   ``DENSE`` 本征求解（12–17 迭代收敛），仍走同一条 GGA 自旋装配与能量口径。
2. **nspin=1 GGA 力 FD**（同构型、默认矩阵自由求解器）：实测 ``max|ΔF| = 2.6e-5 eV/Å``
   （GGA 谱梯度把离散噪声放到比 LDA 更高的档）。
3. **ζ=0 GGA 力退化硬门**：``xc="pbe", nspin=2``（零初始磁矩）与 ``xc="pbe", nspin=1``
   的力逐分量一致。两条 GGA 路径（极化/非极化 libxc）在 ζ=0 的差别只有求值路径与 Davidson
   残差（08 实测 kernel 级 4.4e-16），实测 ``max|ΔF| = 1.7e-8 eV/Å``（容差 1e-4）。
4. **nspin=1 LDA 力逐位回归**：默认 ``xc="lda_pz"`` 位移构型在 wave-26 S1 起走默认对称约化
   （``use_symmetry=True``：Γ-only 也做密度对称化 + 力投影，轨迹改变量级 ~2.6e-8 Ha），
   「默认 ir」与显式 ``use_symmetry=False`` 的全网格 07 基线两套都 ``np.array_equal`` 逐位钉住。
5. **无 NLCC ⇒ 芯力项空**：PBE 赝势 ``nlcc is None``；装配 spy 断言 ``core_form_factor`` 与
   ``v_xc`` 都是 ``None``（v_xc 改值不影响力），Ewald 输入 nspin=1/2 逐位相同。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_gga_forces.py
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    EigensolverStrategy,
    calc_force_local,
    calc_force_nonlocal,
    calc_forces,
    calc_vloc,
    enumerate_planewaves,
    fft_grid_to_g,
    libxc,
    run,
)
from adm.scf.driver._forces import _calc_hellmann_feynman_forces  # noqa: E402
from adm.validation import EV_PER_HARTREE_BOHR, validate_forces_fd  # noqa: E402

from .conftest import DATA_DIR, PP_PATH, SI_LATTICE_ANGSTROM, diamond_cell  # noqa: E402

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：libxc 端到端用例跳过
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: PBE 赝势（``core_correction=F``，无 NLCC）：与 ``xc="pbe"`` 物理匹配（docs/design/pp-data.md）。
PBE_PP_PATH = DATA_DIR / "Si_ONCV_PBE-1.0.upf"
#: 位移金刚石的参照位移（Å）：打破对称让力非零（与 test_spin_forces.py / test_forces.py 同口径）。
DISPLACEMENT_ANGSTROM = 0.05
#: GGA 生产截断（Ha）：08 实测 8 Ha / Γ-only 收敛（``ng = 283``）。
GGA_CUTOFF_HARTREE = 8.0
#: 紧 SCF（差分把能量残差放大 ``1/2h``）：GGA 收敛慢，08 用 400 迭代（实测 ~70 步到 1e-10）。
GGA_SCF = {"max_iter": 400, "tol_drho": 1e-10, "tol_energy": 1e-10}
#: 播种自旋 + MATRIX_FREE 的个别扰动态会停滞在 drho ~1e-6（探针实测）；稠密求解 12–17 步收敛。
GGA_SCF_DENSE = {**GGA_SCF, "eigensolver": EigensolverStrategy.DENSE}
#: 装配层合成体系的小截断（Ha）：只验证"参数是否按自旋口径组装"，不跑 SCF。
ASSEMBLY_CUTOFF_HARTREE = 3.0
#: 自旋 GGA 力 FD 容差（eV/Å）：实测 6.3e-9（DENSE / tol 1e-10），留 >100 倍余量。
SPIN_FD_TOLERANCE = 1e-6
#: nspin=1 GGA 力 FD 容差（eV/Å）：实测 2.6e-5（GGA 谱梯度离散噪声档），留 ~40 倍余量。
NSPIN1_FD_TOLERANCE = 1e-3
#: ζ=0 GGA 力退化容差（eV/Å）：实测 1.7e-8（libxc 极化/非极化路径 + Davidson 残差）。
ZETA0_FORCE_TOLERANCE = 1e-4
#: 分项锚的合成带数量（与 07 的装配测试同口径）。
SYNTHETIC_BANDS = 2
#: nspin=1 LDA 力逐位回归基线（07 accepted，2026-12-06）。
#: **基线变更记录**：2026-12-15 单 OpenBLAS 0.3.26 环境统一后重录（旧混血 0.3.34 值仅留记录：
#: energy/free_energy -9.051478967206902、xc -4.461327026996654、charge 7.999999999999996、
#: forces 末位 ulp 略异；ewald -8.3983654834873 不变）。跨构建 bitwise 不承诺。
#: 2026-12-23 wave-26 S1 默认翻转：默认 ``use_symmetry=True`` 的 Γ-only 也走密度对称化 + 力投影
#: （位移构型力投影到子群不变子空间，横向分量 ~1e-19、总和严格 0；iter 23 vs 全网格 38），
#: 故重钉为新默认轨迹；旧全网格基线原样保留在下一常量作显式 ``use_symmetry=False`` 对照腿。
#: 2026-12-25（ADR-0083 D1/D10/D13 Davidson 判据改残差双门＋首轮只接受残差 ~0；DB-C1-R2）：
#: **判据行为变更**（非 seam/几何回归）⇒ ``run()`` 的 SCF 轨迹变（默认 23 代不变、全网格
#: 37 → 38 代），两基线重录：能量漂 ≤2.9e-12（远在 SCF 收敛门 1e-10 内），力漂 ~1.2e-12，
#: ewald 不变；``use_symmetry=False`` 全网格旧值原样保留于 git 历史。
#: 2026-12-25（ADR-0083 D8/D11 run() 集成 QE ethr 自适应阈值调度；DB-C3 S3）：
#: 调度下限取 :data:`adm.scf.schedule.SCF_SCHEDULE_FLOOR` = 5e-12 Ha（避开冻结 Davidson
#: 秩亏护栏并保 GPU 精度，见该常量注释）⇒ 两基线随轨迹重录：默认 23 → 21 代、energy →
#: -9.051478967010873、force x 分量漂 ~3.4e-11；全网格 38 → 45 代、energy →
#: -9.051478967105442。ewald 逐位不变；``xc``/``charge``/``forces`` 随密度轨迹重录。
LDA_GOLDEN = {
    "energy": -9.051478967010873,
    "free_energy": -9.051478967010873,
    "ewald": -8.3983654834873,
    "xc": -4.461327026780813,
    "charge": 7.999999999999998,
    "forces": [
        [0.028360379112777768, 3.765855543933416e-19, -3.765326148341382e-19],
        [-0.028360379112777764, -3.765061450545365e-19, 3.765061450545365e-19],
    ],
}
#: 显式 ``use_symmetry=False`` 全网格 07 基线（wave-2/07 accepted，2026-12-15/2026-12-25 重录）。
LDA_GOLDEN_FULL_GRID = {
    "energy": -9.051478967105442,
    "free_energy": -9.051478967105442,
    "ewald": -8.3983654834873,
    "xc": -4.461327026968496,
    "charge": 7.999999999999998,
    "forces": [
        [0.028375672141656674, 9.731601630740608e-07, 9.732317244338267e-07],
        [-0.02834508593441152, 3.6076802319161065e-06, 3.6077589448239235e-06],
    ],
}


def _si_displaced_config(xc="pbe", nspin=1, seeded=None, cutoff=GGA_CUTOFF_HARTREE):
    """位移金刚石（原子 1 沿 x +0.05 Å），Cartesian Å 输入（``validate_forces_fd`` 口径）。"""
    cell = diamond_cell(SI_LATTICE_ANGSTROM)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    config = {
        "cell": cell,
        "atoms": {"symbols": ["Si", "Si"], "positions": positions, "fractional": False},
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": xc,
        "pp_path": str(PBE_PP_PATH if xc == "pbe" else PP_PATH),
    }
    if nspin == 2:
        config["nspin"] = 2
        config["initial_magnetization"] = [0.0, 0.0] if seeded is None else list(seeded)
    return config


# --------------------------------------------------------------- 无 NLCC（PBE 芯力项为空）


def test_pbe_pseudopotential_has_no_core_correction():
    """``Si_ONCV_PBE-1.0.upf`` 无 NLCC：GGA 力不含芯力项，``v_xc`` 不进力（独立未来项）。"""
    pseudopotential = read_upf(PBE_PP_PATH)
    assert pseudopotential["nlcc"] is None
    assert pseudopotential["header"]["core_correction"] in (False, "F", 0)


@pytest.fixture(scope="module")
def pbe_assembly_system():
    """装配测试公共量：PBE 赝势、小 FFT 球、位移几何、单原子局域形状因子（无芯形状因子）。"""
    pseudopotential = read_upf(PBE_PP_PATH)
    mesh = pseudopotential["mesh"]
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    pws = enumerate_planewaves(cell, ASSEMBLY_CUTOFF_HARTREE)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    positions[1, 0] += DISPLACEMENT_ANGSTROM * BOHR_PER_ANGSTROM
    unit = np.ones(pws["npt"], dtype=np.complex128)
    z_valence = float(pseudopotential["header"]["z_valence"])
    return {
        "pseudopotential": pseudopotential,
        "mesh": mesh,
        "cell": cell,
        "pws": pws,
        "positions": positions,
        "volume": pws["volume"],
        "g_norm": np.linalg.norm(pws["g_cart"], axis=1),
        "z_valence": z_valence,
        "vloc_form_factor": calc_vloc(
            pws["g_cart"], unit, mesh["r"], mesh["rab"], pseudopotential["local"],
            pws["volume"], z_valence,
        ),
    }


def _synthetic_band_channels(npt, nspin):
    """两通道带（各 k 一份）+ 占据 + ``_occupied_bands`` 计数（与 07 装配测试同构）。"""
    rng = np.random.default_rng(20261209)
    if nspin == 1:
        bands = rng.normal(size=(npt, SYNTHETIC_BANDS)) + 1j * rng.normal(
            size=(npt, SYNTHETIC_BANDS)
        )
        return [bands], [np.array([2.0, 2.0])], [SYNTHETIC_BANDS]
    up = rng.normal(size=(npt, SYNTHETIC_BANDS)) + 1j * rng.normal(size=(npt, SYNTHETIC_BANDS))
    down = rng.normal(size=(npt, 3)) + 1j * rng.normal(size=(npt, 3))
    return (
        [[up], [down]],
        [[np.array([1.0, 1.0])], [np.array([1.0, 0.5, 0.25])]],
        [[SYNTHETIC_BANDS], [SYNTHETIC_BANDS]],
    )


def _capture_forces(system, nspin, rho, vxc):
    """调 ``_calc_hellmann_feynman_forces``（``calc_forces`` 换成捕获器），返回 19 个位置实参。

    ``species_index`` 是 keyword-only（MS-08a：20 参契约），故在 kwargs 里断言；位置实参仍 19 个
    （fd harness 的 ``args[-2]/args[-1]`` 仍取 charges/cutoff）。
    """
    captured = []

    def spy(*args, **kwargs):
        captured.append((args, kwargs))
        return np.zeros((system["positions"].shape[0], 3))

    pws = system["pws"]
    evecs_all, occupations, counts = _synthetic_band_channels(pws["npt"], nspin)
    _calc_hellmann_feynman_forces(
        {
            "cell": system["cell"],
            "cutoff_hartree": ASSEMBLY_CUTOFF_HARTREE,
            "species_index": np.zeros(system["positions"].shape[0], dtype=np.int64),
        },
        system["positions"], system["volume"], pws, pws["grid_shape"], rho, vxc,
        [system["pseudopotential"]], system["g_norm"],
        True,  # use_nlcc=True，但 PBE 赝势 has_nlcc=False ⇒ 芯力项必须为空
        evecs_all, occupations, counts,
        [{"gk_cart": pws["g_cart"]}], {"weights": np.array([1.0])},
        np.full(system["positions"].shape[0], system["z_valence"]), spy,
        nspin=nspin,
    )
    assert len(captured) == 1
    args, keyword_arguments = captured[0]
    assert len(args) == 19
    assert set(keyword_arguments) == {"species_index"}
    assert np.array_equal(
        keyword_arguments["species_index"], np.zeros(system["positions"].shape[0], dtype=np.int64)
    )
    return args


def test_force_assembly_omits_the_core_force_when_the_pseudopotential_has_no_nlcc(
    pbe_assembly_system,
):
    """无 NLCC：``core_form_factor`` 处处 ``None``、``v_xc`` 不进力，其余装配同 07。"""
    system = pbe_assembly_system
    npt = system["pws"]["npt"]
    spin_density = np.stack([np.linspace(0.2, 0.5, npt), np.linspace(0.1, 0.4, npt)], axis=-1)
    spin_vxc = np.stack([np.linspace(0.5, 0.9, npt), np.linspace(0.3, 0.7, npt)], axis=-1)

    args = _capture_forces(system, 2, spin_density, spin_vxc)
    assert args[6] is None  # v_xc 不进力（无 NLCC ⇒ 力与 XC 势无关）
    assert args[8] == [None]  # 无芯形状因子（逐物种 list 的 None 项）⇒ 芯力分项跳过
    assert np.array_equal(args[5], spin_density.sum(axis=-1))  # 局域项：总价密度
    assert args[13][0].shape == (4, npt)  # KB：逐 k 拼接两通道带
    assert np.array_equal(args[14][0], [1.0, 1.0, 1.0, 0.5])

    single = _capture_forces(system, 1, spin_density.sum(axis=-1), spin_vxc.mean(axis=-1))
    # 自旋无关项（v_loc 形状因子 / Ewald 的 cell+charges+截断）逐位相同。
    assert np.array_equal(single[0], args[0])
    assert np.array_equal(single[7][0], args[7][0])
    assert np.array_equal(single[17], args[17])
    assert single[18] == args[18] == 4.0 * ASSEMBLY_CUTOFF_HARTREE
    assert single[6] is None and single[8] == [None]
    # 改一个 ``v_xc`` 值，组装的 19 参里没有任何力输入变化（芯力项确实为空）。
    shifted = _capture_forces(system, 2, spin_density, spin_vxc + 10.0)
    assert shifted[6] is None
    assert np.array_equal(shifted[5], args[5]) and np.array_equal(shifted[7][0], args[7][0])


def test_gamma_only_kernels_are_unchanged_by_the_nlcc_gate(pbe_assembly_system):
    """契约护栏：19 位置参 + kw-only ``species_index``；有芯形状因子却缺 ``v_xc`` 时拒绝。"""
    system = pbe_assembly_system
    assert len(inspect.signature(calc_forces).parameters) == 20
    pws, positions = system["pws"], system["positions"]
    rho = np.full(pws["npt"], 0.3)
    with pytest.raises(ValueError, match="vxc_grid is required"):
        calc_forces(
            system["cell"], positions, system["volume"], pws["g_cart"], pws["grid_shape"],
            rho, None, system["vloc_form_factor"], np.ones(pws["npt"], dtype=complex),
            system["pseudopotential"]["nonlocal"]["beta"],
            system["pseudopotential"]["nonlocal"]["dij"],
            system["mesh"]["r"], system["mesh"]["rab"],
            [np.ones((1, pws["npt"]), dtype=complex)], [np.array([2.0])],
            [pws["g_cart"]], np.array([1.0]),
            np.full(positions.shape[0], system["z_valence"]), 12.0,
        )


# --------------------------------------------------------------- ζ=0 GGA 分项锚（无 NLCC）


@pytest.fixture(scope="module")
def gga_zeta0_state():
    """``xc="pbe", nspin=2`` 零初始磁矩的收敛态（DENSE，实测与 nspin=1 一致到 1e-8 eV/Å）。"""
    result = run(
        _si_displaced_config(nspin=2, seeded=[0.0, 0.0]), **GGA_SCF_DENSE
    )
    assert result["converged"] is True and result["total_moment"] == 0.0
    return result


@needs_libxc
def test_zeta0_gga_local_force_is_linear_in_the_converged_density(gga_zeta0_state):
    """局域项对价密度线性：``F(ρ_total) == 2·F(ρ_up)`` 逐位（ζ=0 时 ``ρ_up = ρ_total/2``）。"""
    state = gga_zeta0_state
    pseudopotential = read_upf(PBE_PP_PATH)
    mesh = pseudopotential["mesh"]
    pws = state["pws"]
    volume = pws["volume"]
    z_valence = float(pseudopotential["header"]["z_valence"])
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ (
        diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    )
    positions[1, 0] += DISPLACEMENT_ANGSTROM * BOHR_PER_ANGSTROM
    unit = np.ones(pws["npt"], dtype=np.complex128)
    vloc_form_factor = calc_vloc(
        pws["g_cart"], unit, mesh["r"], mesh["rab"], pseudopotential["local"], volume,
        z_valence,
    )
    total_density = state["rho_grid"]
    half_density = state["rho_spin"][..., 0]
    assert np.array_equal(half_density, total_density / 2.0)
    local_total = calc_force_local(
        positions, pws["g_cart"], fft_grid_to_g(total_density, pws["grid_shape"]),
        vloc_form_factor, volume,
    )
    local_half = calc_force_local(
        positions, pws["g_cart"], fft_grid_to_g(half_density, pws["grid_shape"]),
        vloc_form_factor, volume,
    )
    assert np.array_equal(local_total, 2.0 * local_half)


def test_zeta0_gga_kb_force_is_linear_in_the_per_channel_band_sum(pbe_assembly_system):
    """KB 力对 ``Σ_σ Σ_n f⟨ψ|V|ψ⟩`` 线性：拼接两通道 vs 单份带×2 到求和顺序舍入。"""
    system = pbe_assembly_system
    pws = system["pws"]
    rng = np.random.default_rng(31)
    bands = [rng.normal(size=(2, pws["npt"])) + 1j * rng.normal(size=(2, pws["npt"]))]
    concatenated = calc_force_nonlocal(
        system["pseudopotential"]["nonlocal"]["beta"],
        system["pseudopotential"]["nonlocal"]["dij"],
        system["positions"], system["mesh"]["r"], system["mesh"]["rab"], system["volume"],
        [np.concatenate([bands[0], bands[0]], axis=0)],
        [np.array([1.0, 1.0, 1.0, 1.0])],
        [pws["g_cart"]], np.array([1.0]),
    )
    single = calc_force_nonlocal(
        system["pseudopotential"]["nonlocal"]["beta"],
        system["pseudopotential"]["nonlocal"]["dij"],
        system["positions"], system["mesh"]["r"], system["mesh"]["rab"], system["volume"],
        bands, [np.array([2.0, 2.0])], [pws["g_cart"]], np.array([1.0]),
    )
    np.testing.assert_allclose(
        concatenated, single, rtol=0.0, atol=1e-12,
        err_msg="KB force must be linear in the per-channel band sum (Σ_σ)",
    )


# --------------------------------------------------------------- ζ=0 GGA 力退化硬门


@pytest.mark.slow
@pytest.mark.parametrize(
    "eigensolver",
    [EigensolverStrategy.DENSE, EigensolverStrategy.MATRIX_FREE],
)
@needs_libxc
def test_zeta0_gga_spin_forces_degenerate_to_nspin1(eigensolver):
    """``xc="pbe", nspin=2``（零初始磁矩）力逐分量退化 ``nspin=1``（实测 1.7e-8 eV/Å）。"""
    options = {**GGA_SCF, "eigensolver": eigensolver}
    reference = run(_si_displaced_config(nspin=1), **options)
    spin = run(_si_displaced_config(nspin=2, seeded=[0.0, 0.0]), **options)

    assert reference["converged"] is True and spin["converged"] is True
    assert spin["energy"] == pytest.approx(reference["energy"], rel=0.0, abs=1e-8)
    assert np.array_equal(spin["rho_spin"][..., 0], spin["rho_spin"][..., 1])
    assert spin["forces"].shape == reference["forces"].shape == (2, 3)
    assert np.max(np.abs(spin["forces"] - reference["forces"])) * EV_PER_HARTREE_BOHR < (
        ZETA0_FORCE_TOLERANCE
    )
    # 力是物理非零的（位移构型），ζ=0 门不是"两边都为零"的空断言。
    assert abs(reference["forces"][0, 0] * EV_PER_HARTREE_BOHR) > 1.0


# --------------------------------------------------------------- 全 SCF 力 FD 硬门


@pytest.mark.slow
@needs_libxc
def test_seeded_gga_spin_forces_match_full_scf_finite_difference():
    """Si 播种破对称 + nspin=2 GGA：解析力 vs 总能中心差分（实测 6.3e-9 eV/Å）。"""
    result = validate_forces_fd(
        _si_displaced_config(nspin=2, seeded=[0.5, 0.5]),
        # 全网格对照腿：钉的是 GGA 自旋力装配的 FD 硬门（S1 翻转 driver 默认后 harness 默认
        # 走 ir-k + 力投影，投影 vs 未投影 FD 差 ~3e-4 eV/Å，会淹没 1e-6 装配门）。
        scf_kwargs={**GGA_SCF_DENSE, "use_symmetry": False},
        components=[(1, 0), (1, 1)],
    )
    assert result.passed and result.scf_convergence["converged"]
    assert result.energy_quantity == "energy"  # σ = 0（偶电子固定占据）
    assert result.analytic_force.shape == (2, 3)
    assert result.max_abs_deviation_ev_per_angstrom < SPIN_FD_TOLERANCE
    analytic = result.analytic_force * EV_PER_HARTREE_BOHR
    # 位移沿 x：F_x ≈ ±1.46 eV/Å、横向 ~1e-6、总力 ≈ 0（物理量级，非零力伪实现的对照）。
    assert analytic[0, 0] > 1.0 and analytic[1, 0] < -1.0
    assert np.abs(analytic[:, 1:]).max() < 1e-3
    assert np.abs(analytic.sum(axis=0)).max() < 5e-3
    # 局域项单通道口径 / KB 漏拼接会让力减半（~0.73 eV/Å），远高于本容差。
    assert result.max_abs_deviation_ev_per_angstrom < 0.1 * abs(analytic[0, 0])


@pytest.mark.slow
@needs_libxc
def test_nspin1_gga_forces_match_full_scf_finite_difference():
    """nspin=1 GGA（默认矩阵自由）：同构型解析力 vs 总能中心差分（实测 2.6e-5 eV/Å）。"""
    result = validate_forces_fd(
        _si_displaced_config(nspin=1),
        scf_kwargs=GGA_SCF,
        components=[(1, 0), (1, 1)],
    )
    assert result.passed and result.scf_convergence["converged"]
    assert result.energy_quantity == "energy"
    assert result.max_abs_deviation_ev_per_angstrom < NSPIN1_FD_TOLERANCE
    analytic = result.analytic_force * EV_PER_HARTREE_BOHR
    assert analytic[0, 0] > 1.0 and analytic[1, 0] < -1.0
    assert np.abs(analytic[:, 1:]).max() < 1e-3
    assert np.abs(analytic.sum(axis=0)).max() < 5e-3


# --------------------------------------------------------------- nspin=1 LDA 力逐位回归


@needs_libxc
@pytest.mark.bitwise
def test_nspin1_lda_forces_are_bitwise_unchanged():
    """默认 ``xc="lda_pz"`` 位移构型：forces/能量/Ewald 逐位等于重钉的 S1 默认基线；
    另显式 ``use_symmetry=False`` 逐位复现 07 全网格基线（对照腿，无对称化）。"""
    result = run(_si_displaced_config(xc="lda_pz"), **GGA_SCF)
    assert result["converged"] is True
    assert set(result["kpoints"]) == {
        "kmesh", "nk", "nk_full", "k_fractional", "k_cart", "weights",
        "orbit_sizes", "mapping", "n_ops_used",
    }
    assert result["energy"] == LDA_GOLDEN["energy"]
    assert result["free_energy"] == LDA_GOLDEN["free_energy"]
    assert result["energy_terms"]["ewald"] == LDA_GOLDEN["ewald"]
    assert result["energy_terms"]["xc"] == LDA_GOLDEN["xc"]
    assert result["charge"] == LDA_GOLDEN["charge"]
    assert np.array_equal(result["forces"], np.array(LDA_GOLDEN["forces"]))
    assert result["rho_spin"] is None and result["total_moment"] == 0.0

    full_grid = run(_si_displaced_config(xc="lda_pz"), use_symmetry=False, **GGA_SCF)
    assert full_grid["converged"] is True
    assert set(full_grid["kpoints"]) == {"kmesh", "nk", "k_fractional", "k_cart", "weights"}
    assert full_grid["energy"] == LDA_GOLDEN_FULL_GRID["energy"]
    assert full_grid["free_energy"] == LDA_GOLDEN_FULL_GRID["free_energy"]
    assert full_grid["energy_terms"]["ewald"] == LDA_GOLDEN_FULL_GRID["ewald"]
    assert full_grid["energy_terms"]["xc"] == LDA_GOLDEN_FULL_GRID["xc"]
    assert full_grid["charge"] == LDA_GOLDEN_FULL_GRID["charge"]
    assert np.array_equal(full_grid["forces"], np.array(LDA_GOLDEN_FULL_GRID["forces"]))
