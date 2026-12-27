"""LDA 自旋解析力（BL-spin-07；ADR-0032 决策6，ADR-0008，ADR-0016）。

被测（**驱动/装配层**——``adm.scf.forces`` 的 19 位置参 + keyword-only ``species_index``
``calc_forces`` 与四项实现**零改**）：

- ``driver._forces``：``_assemble_force_bands``（逐 k 拼接两通道带/占据）与
  ``_calc_hellmann_feynman_forces`` 的自旋装配——局域/Ewald 项喂**总价密度**（``v_loc`` 自旋
  无关，ADR-0008）、``v_xc`` 只进 NLCC 芯力取**通道平均** ``(v↑+v↓)/2``（芯密度按
  ``ρ_total^σ = ρ_val^σ + ρ_core/2`` 分通道进 XC）、KB 力逐 k **拼接两通道带 + 占据**（占据含
  ``degeneracy = 2/nspin``，拼接自动 ``Σ_σ``）。
- 端到端：``run(nspin=2)`` 的 ``forces`` 从 06 的 ``None`` 变成 ``(natom, 3)``；ζ=0 力退化
  到 ``nspin=1`` 的门槛在 :mod:`test_spin_driver` 的 ζ=0 用例里（两种本征策略）。

期望值来源（**独立物理锚点**，不是实现自证）：

1. **NLCC 通道平均的冻结场差分**：``E_core(R) = Σ_σ Ω Re⟨v_xc^σ|ρ_core(S(R))/2⟩
   = Ω Re⟨(v↑+v↓)/2|ρ_core(S(R))⟩``（``v_xc`` 冻结）。用**真** libxc 自旋势（``v↑ ≠ v↓``，
   实测 ``max|v↑−v↓| ≈ 4.3e-2``）做中心差分：解析力偏差实测 ``1.7e-8 eV/Å``（容差 1e-5）。
   用 ``v↑`` 单独替代平均会让力偏 ``0.114 eV/Å``、用 ``ρ_core/2``（双除 ``nspin``）会减半——
   两条错误口径都被这个锚点排除。
2. **Si seeded 全 SCF 力 FD**（``validate_forces_fd``，位移金刚石 Γ-only）：播种
   ``[0.5, 0.5]`` 破对称起步，自洽解回到非磁极小（06b 的物理，``moment ≈ 0``），但仍走完整
   自旋装配路径；解析力 vs 总能中心差分实测 ``max|ΔF| ≈ 1.4e-7 eV/Å``。若局域项只喂单通道
   （力减半 ~0.73 eV/Å）或 KB 漏拼接一通道（减半 ~0.73 eV/Å），这一门立即失败。
3. **H 单原子全极化**（``σ = 0.005`` ⇒ FD 对 **``free_energy``**，moment ≈ 1）：单原子在周期
   盒中的**平移不变性**要求力严格为零；实测解析力 ``~4e-10 eV/Å``、FD 偏差 ``6.7e-10 eV/Å``。
   它钉住"自旋力不会凭空产生假力"，也验证 σ > 0 时 FD 的能量口径。
4. **拉伸 H2 真极化 + 非零力**（H-H 2.5 Å / 8 Å 盒 / 12 Ha / FM 播种 ``[1, 1]``）：自洽解
   ``moment = 2.0000``（两个原子各 ≈1 μ_B），F_x = ``±0.1534 eV/Å``；解析力 vs **自由能**中心
   差分实测 ``max|ΔF| ≈ 2.8e-6 eV/Å``。这是唯一同时满足"真自旋极化 + 非零力"的端到端锚点
   （Si 的 LDA 基态非磁，H 单原子力由平移不变性为零）。
5. **ζ=0 分项退化**：``ρ_up = ρ_down = ρ/2`` 时 ``calc_force_local(总密度) == calc_force_local(ρ)``
   **逐位**、``calc_force_nlcc(平均) == calc_force_nlcc(单通道)`` **逐位**、
   ``calc_force_nonlocal(拼接带, 占据 1) == calc_force_nonlocal(单份带, 占据 2)`` 到求和顺序
   舍入（实测 ~1e-16 Ha/Bohr）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_spin_forces.py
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
    calc_exc_vxc_lda_spin,
    calc_force_local,
    calc_force_nlcc,
    calc_force_nonlocal,
    calc_forces,
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_structure_factor,
    calc_vloc,
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
    libxc,
    run,
)
from adm.scf.driver._forces import (  # noqa: E402  (私有装配步骤未进包命名空间)
    _assemble_force_bands,
    _calc_hellmann_feynman_forces,
)
from adm.validation import EV_PER_HARTREE_BOHR, validate_forces_fd  # noqa: E402

from .conftest import (  # noqa: E402  (包级共享体系 helper)
    H_CUTOFF_HARTREE,
    H_PP_PATH,
    PP_PATH,
    SI_LATTICE_ANGSTROM,
    diamond_cell,
    h_input,
)

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：libxc 相关的端到端用例跳过，合成数组用例仍跑
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: 位移金刚石的参照位移（Å）：打破对称让力非零（与 tests/python/test_forces.py 同口径）。
DISPLACEMENT_ANGSTROM = 0.05
#: 装配层合成体系的小截断（Ha）：只用于"参数是否按自旋口径组装"，不涉 SCF。
ASSEMBLY_CUTOFF_HARTREE = 3.0
#: 紧 SCF（差分把能量残差放大 1/2h，与 validation harness 的默认值一致）。
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 分项冻结场差分容差（eV/Å）：实测 ~1e-8，留三个量级余量（test_forces.py 同档 1e-5）。
TERM_FD_TOLERANCE = 1e-5
#: 全 SCF 力 FD 容差（eV/Å）：实测 1.4e-7（Si seeded）/ 6.7e-10（H）/ 2.8e-6（H2）。
TOTAL_FD_TOLERANCE = 1e-5
#: H 真磁/拉伸 H2 的展宽（Ha）：远小于交换劈裂，占据近似整数（06b 实测 0.02 会掉磁矩）。
H_SMEARING_SIGMA = 0.005
#: 拉伸 H2 构型：键长 2.5 Å 让 LDA 解离成两个 ≈1 μ_B 的 H（FM 播种破对称）。
H2_BOND_ANGSTROM = 2.5
H2_CELL_ANGSTROM = 8.0


def _si_displaced_config(**overrides):
    """位移金刚石（原子 1 沿 x +0.05 Å），Cartesian Å 输入（``validate_forces_fd`` 口径）。"""
    cell = diamond_cell(SI_LATTICE_ANGSTROM)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    config = {
        "cell": cell,
        "atoms": {"symbols": ["Si", "Si"], "positions": positions, "fractional": False},
        "kmesh": [1, 1, 1],
        "cutoff": 8.0,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    config.update(overrides)
    return config


def _h2_config(cutoff=H_CUTOFF_HARTREE):
    """拉伸 H2（FM 播种）：两个 H 的 1s 态在 2.5 Å 处解离成各 ≈1 μ_B 的自旋极化原子。"""
    length = H2_CELL_ANGSTROM
    return {
        "cell": [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        "atoms": {
            "symbols": ["H", "H"],
            "positions": [[0.0, 0.0, 0.0], [H2_BOND_ANGSTROM, 0.0, 0.0]],
            "fractional": False,
        },
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(H_PP_PATH),
        "nspin": 2,
        "initial_magnetization": [1.0, 1.0],
    }


# --------------------------------------------------------------- 装配层（合成数组，无 SCF）


@pytest.fixture(scope="module")
def assembly_system():
    """装配测试的公共量：Si 赝势、小 FFT 球、位移几何、单原子局域/芯形状因子。"""
    pseudopotential = read_upf(PP_PATH)
    mesh = pseudopotential["mesh"]
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    pws = enumerate_planewaves(cell, ASSEMBLY_CUTOFF_HARTREE)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    positions[1, 0] += DISPLACEMENT_ANGSTROM * BOHR_PER_ANGSTROM
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    unit = np.ones(pws["npt"], dtype=np.complex128)
    z_valence = float(pseudopotential["header"]["z_valence"])
    return {
        "pseudopotential": pseudopotential,
        "mesh": mesh,
        "cell": cell,
        "pws": pws,
        "positions": positions,
        "g_norm": g_norm,
        "volume": pws["volume"],
        "z_valence": z_valence,
        "vloc_form_factor": calc_vloc(
            pws["g_cart"], unit, mesh["r"], mesh["rab"], pseudopotential["local"],
            pws["volume"], z_valence,
        ),
        "core_form_factor": calc_rho_from_core(
            g_norm, unit, mesh["r"], mesh["rab"], pseudopotential["nlcc"], pws["volume"],
        ),
    }


def _synthetic_band_channels(system, nspin):
    """两通道带（各 k 一份，通道带数不同）+ 占据 + ``(_occupied_bands`` 的计数）。"""
    rng = np.random.default_rng(20261207)
    ng = system["pws"]["npt"]
    channels = [
        rng.normal(size=(ng, count)) + 1j * rng.normal(size=(ng, count))
        for count in ((2,) if nspin == 1 else (2, 3))
    ]
    occupations = [np.array([2.0, 2.0])] if nspin == 1 else [
        np.array([1.0, 1.0]), np.array([1.0, 0.5, 0.25])
    ]
    if nspin == 1:
        return [channels[0]], occupations, [2]
    # 通道 down 的前缀带数 2：第 3 列是展宽余量（不参与）。
    return [[channels[0]], [channels[1]]], [[occupations[0]], [occupations[1]]], [[2], [2]]


def _capture_forces(system, nspin, rho, vxc, evecs_all, occupations, counts):
    """调 ``_calc_hellmann_feynman_forces``（``calc_forces`` 换成捕获器），返回 19 个位置实参。

    ``species_index`` 是 keyword-only（MS-08a：20 参契约，fd harness 的 ``args[-2]/args[-1]``
    探针必须仍落在 charges/cutoff 上），故断言它在 kwargs 而位置实参仍是 19 个。
    """
    captured = []

    def spy(*args, **kwargs):
        captured.append((args, kwargs))
        return np.zeros((system["positions"].shape[0], 3))

    pws = system["pws"]
    _calc_hellmann_feynman_forces(
        {
            "cell": system["cell"],
            "cutoff_hartree": ASSEMBLY_CUTOFF_HARTREE,
            "species_index": np.zeros(system["positions"].shape[0], dtype=np.int64),
        },
        system["positions"], system["volume"], pws, pws["grid_shape"], rho, vxc,
        [system["pseudopotential"]], system["g_norm"], True, evecs_all, occupations, counts,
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


def test_force_kernel_signature_stays_at_nineteen_positional_parameters():
    """契约护栏：``calc_forces`` 19 个位置参数 + keyword-only ``species_index``（kernel 零改）。"""
    parameters = list(inspect.signature(calc_forces).parameters.values())
    assert len(parameters) == 20
    assert parameters[5].name == "rho_val_grid" and parameters[6].name == "vxc_grid"
    assert parameters[13].name == "wfc_bands" and parameters[14].name == "occupations"
    assert parameters[19].name == "species_index"
    assert parameters[19].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters[19].default is None


def test_assemble_force_bands_keeps_single_channel_and_concatenates_spin():
    """``nspin=1`` 逐字保留既有前缀带口径；自旋时逐 k 把两通道带/占据拼到同一份矩阵。"""
    ng = 7
    rng = np.random.default_rng(11)
    up = rng.normal(size=(ng, 2)) + 1j * rng.normal(size=(ng, 2))
    down = rng.normal(size=(ng, 3)) + 1j * rng.normal(size=(ng, 3))

    single_bands, single_occupations = _assemble_force_bands(
        [up], [np.array([2.0, 2.0])], [2], [{"ng": ng}], 1
    )
    assert np.array_equal(single_bands[0], up.T)
    assert np.array_equal(single_occupations[0], [2.0, 2.0])

    bands, occupations = _assemble_force_bands(
        [[up], [down]],
        [[np.array([1.0, 1.0])], [np.array([1.0, 0.5, 0.25])]],
        [[2], [2]],
        [{"ng": ng}],
        2,
    )
    assert bands[0].shape == (4, ng)
    assert np.array_equal(bands[0][:2], up[:, :2].T)  # 通道 up 的前缀带在前
    assert np.array_equal(bands[0][2:], down[:, :2].T)  # 通道 down 紧随（第 3 列未占据）
    assert np.array_equal(occupations[0], [1.0, 1.0, 1.0, 0.5])


def test_force_assembly_feeds_total_density_mean_vxc_and_concatenated_bands(assembly_system):
    """自旋装配口径：局域项总价密度、NLCC 通道平均 ``v_xc``、KB 逐 k 拼接带/占据、Ewald 不变。"""
    system = assembly_system
    npt = system["pws"]["npt"]
    spin_density = np.stack([np.linspace(0.2, 0.5, npt), np.linspace(0.1, 0.4, npt)], axis=-1)
    vxc_spin = np.stack([np.linspace(0.5, 0.9, npt), np.linspace(0.3, 0.7, npt)], axis=-1)
    evecs_all, occupations, counts = _synthetic_band_channels(system, 2)

    args = _capture_forces(system, 2, spin_density, vxc_spin, evecs_all, occupations, counts)
    density, vxc, bands, band_occupations = args[5], args[6], args[13], args[14]

    assert np.array_equal(density, spin_density.sum(axis=-1))  # 局域项：ρ_up + ρ_down
    assert not np.array_equal(density, spin_density[:, 0])  # 单通道口径会被这个门抓住
    assert np.array_equal(vxc, vxc_spin.mean(axis=-1))  # NLCC 芯力：(v↑ + v↓)/2
    assert not np.array_equal(vxc, vxc_spin[:, 0])
    assert bands[0].shape == (4, npt)
    assert np.array_equal(bands[0][:2], evecs_all[0][0][:, :2].T)
    assert np.array_equal(bands[0][2:], evecs_all[1][0][:, :2].T)
    assert np.array_equal(band_occupations[0], [1.0, 1.0, 1.0, 0.5])
    assert args[18] == 4.0 * ASSEMBLY_CUTOFF_HARTREE  # cutoff_rho = 4 × cutoff（与 nspin 无关）

    single_args = _capture_forces(
        system, 1, spin_density.sum(axis=-1), vxc_spin.mean(axis=-1),
        [evecs_all[0][0]], [np.array([2.0, 2.0])], [2],
    )
    # 自旋无关项（Ewald 的 cell/charges/cutoff）逐位相同：装配不改变离子-离子口径。
    assert np.array_equal(single_args[0], args[0])
    assert np.array_equal(single_args[17], args[17])
    assert single_args[18] == args[18]
    assert np.array_equal(single_args[5], args[5])  # nspin=1 仍是同一个总密度
    assert np.array_equal(single_args[6], args[6])  # 通道平均 == 单通道 v_xc
    # v_loc 与 ρ_core 的单原子形状因子自旋无关（逐物种 list，本系统 nspecies==1）；
    # 芯密度进芯力的是**整份**、不额外除 nspin。
    assert np.array_equal(single_args[7][0], args[7][0])
    assert np.array_equal(single_args[8][0], args[8][0])


def test_zeta0_force_terms_degenerate_to_the_single_channel_assembly(assembly_system):
    """ζ=0 分项退化：总密度/平均 ``v_xc``/拼接带给出与单通道同一份四项力。"""
    system = assembly_system
    rng = np.random.default_rng(5)
    npt = system["pws"]["npt"]
    grid_shape = system["pws"]["grid_shape"]
    half_density = np.abs(rng.normal(size=npt)) + 0.1
    total_density = half_density + half_density  # ζ=0：两次均分逐位还原总密度
    assert np.array_equal(total_density, 2.0 * half_density)

    total_g = fft_grid_to_g(total_density, grid_shape)
    half_g = fft_grid_to_g(half_density, grid_shape)
    local_spin = calc_force_local(
        system["positions"], system["pws"]["g_cart"], total_g,
        system["vloc_form_factor"], system["volume"],
    )
    local_single = calc_force_local(
        system["positions"], system["pws"]["g_cart"], half_g,
        system["vloc_form_factor"], system["volume"],
    )
    assert np.array_equal(local_spin, 2.0 * local_single)  # 局域项对密度线性

    vxc = np.abs(rng.normal(size=npt)) + 0.5
    vxc_mean = np.stack([vxc, vxc], axis=-1).mean(axis=-1)
    assert np.array_equal(vxc_mean, vxc)  # (v + v)/2 逐位还原 v
    nlcc_spin = calc_force_nlcc(
        system["positions"], system["pws"]["g_cart"],
        fft_grid_to_g(vxc_mean, grid_shape), system["core_form_factor"], system["volume"],
    )
    nlcc_single = calc_force_nlcc(
        system["positions"], system["pws"]["g_cart"],
        fft_grid_to_g(vxc, grid_shape), system["core_form_factor"], system["volume"],
    )
    assert np.array_equal(nlcc_spin, nlcc_single)  # 平均吸收 1/2、芯密度不额外除 nspin

    bands = [rng.normal(size=(2, npt)) + 1j * rng.normal(size=(2, npt))]
    nonlocal_spin = calc_force_nonlocal(
        system["pseudopotential"]["nonlocal"]["beta"],
        system["pseudopotential"]["nonlocal"]["dij"],
        system["positions"], system["mesh"]["r"], system["mesh"]["rab"], system["volume"],
        [np.concatenate([bands[0], bands[0]], axis=0)], [np.array([1.0, 1.0, 1.0, 1.0])],
        [system["pws"]["g_cart"]], np.array([1.0]),
    )
    nonlocal_single = calc_force_nonlocal(
        system["pseudopotential"]["nonlocal"]["beta"],
        system["pseudopotential"]["nonlocal"]["dij"],
        system["positions"], system["mesh"]["r"], system["mesh"]["rab"], system["volume"],
        bands, [np.array([2.0, 2.0])], [system["pws"]["g_cart"]], np.array([1.0]),
    )
    # 拼接只改求和顺序（通道 0 的 2 个带 + 通道 1 的 2 个带 vs 单份带 × 2）。
    np.testing.assert_allclose(
        nonlocal_spin, nonlocal_single, rtol=0.0, atol=1e-12,
        err_msg="KB force must be linear in the per-channel band sum (Σ_σ)",
    )


@needs_libxc
def test_nlcc_core_force_uses_the_mean_spin_vxc_frozen_field(assembly_system):
    """NLCC 芯力 ``δE_xc/δρ_core = (v↑+v↓)/2``：真自旋势的冻结场中心差分钉住 1/2 因子。"""
    system = assembly_system
    mesh = system["mesh"]
    pws = system["pws"]
    positions = system["positions"]
    structure_factor = calc_structure_factor(pws["g_cart"], positions)
    rho_atomic_g = calc_rho_from_atomic(
        system["g_norm"], structure_factor, mesh["r"], mesh["rab"],
        system["pseudopotential"]["rhoatom"], system["volume"],
    )
    core_g = calc_rho_from_core(
        system["g_norm"], structure_factor, mesh["r"], mesh["rab"],
        system["pseudopotential"]["nlcc"], system["volume"],
    )
    rho_grid = np.real(fft_g_to_grid(rho_atomic_g, pws["grid_shape"]))
    core_grid = np.real(fft_g_to_grid(core_g, pws["grid_shape"]))
    # 人为 60/40 自旋劈裂（总价密度不变）：v↑ ≠ v↓，才能区分平均与单通道口径。
    spin_density = np.stack([0.6 * rho_grid, 0.4 * rho_grid], axis=-1)
    _, vxc_spin = calc_exc_vxc_lda_spin(spin_density + (core_grid / 2.0)[:, None])
    assert np.max(np.abs(vxc_spin[:, 0] - vxc_spin[:, 1])) > 1e-3
    vxc_mean_g = fft_grid_to_g(vxc_spin.mean(axis=-1), pws["grid_shape"])
    analytic = calc_force_nlcc(
        positions, pws["g_cart"], vxc_mean_g, system["core_form_factor"], system["volume"]
    )

    def core_energy(pos):
        shifted_g = calc_rho_from_core(
            system["g_norm"], calc_structure_factor(pws["g_cart"], pos), mesh["r"],
            mesh["rab"], system["pseudopotential"]["nlcc"], system["volume"],
        )
        return system["volume"] * np.real(np.vdot(vxc_mean_g, shifted_g))

    step = 1e-4 * BOHR_PER_ANGSTROM
    for atom in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            plus[atom, axis] += step
            minus = positions.copy()
            minus[atom, axis] -= step
            fd = -(core_energy(plus) - core_energy(minus)) / (2.0 * step)
            np.testing.assert_allclose(
                analytic[atom, axis] * EV_PER_HARTREE_BOHR, fd * EV_PER_HARTREE_BOHR,
                rtol=0.0, atol=TERM_FD_TOLERANCE,
                err_msg=f"NLCC mean-vxc force mismatch at atom {atom} axis {axis}",
            )

    # 反例探针：单通道 v↑ 与"再除 nspin"都显著偏离这个锚点。
    vxc_up = calc_force_nlcc(
        positions, pws["g_cart"], fft_grid_to_g(vxc_spin[:, 0], pws["grid_shape"]),
        system["core_form_factor"], system["volume"],
    )
    assert np.max(np.abs(vxc_up - analytic)) * EV_PER_HARTREE_BOHR > 1e-3
    double_division = calc_force_nlcc(
        positions, pws["g_cart"], vxc_mean_g, system["core_form_factor"] / 2.0,
        system["volume"],
    )
    assert np.max(np.abs(double_division - analytic)) * EV_PER_HARTREE_BOHR > 1e-3


# --------------------------------------------------------------- 端到端：全 SCF 力 FD


@pytest.mark.slow
@needs_libxc
def test_si_seeded_spin_forces_match_full_scf_finite_difference():
    """Si 播种破对称 + nspin=2：解析力 vs 总能中心差分（实测 1.4e-7 eV/Å）。"""
    # FD 力用 h=1e-4 Å，能量残差被放大 1/(2h_bohr) ≈ 1.36e5 eV/Å per Ha：
    # 1e-8 Ha 噪声上限 ~1.4e-3 eV/Å 已远超 TOTAL_FD_TOLERANCE=1e-5，故 1e-6/1e-8 不够。
    # 单 OpenBLAS 0.3.26 栈下 TIGHT_SCF 的 1e-11 在 200 步内不收敛（5 次 SCF 有 1 次
    # converged=False）；1e-10 实测 61–95 步全部收敛，最大 FD 偏差 5.06e-7 eV/Å < 1e-5。
    # 只放宽本测试的 scf_kwargs（保留 max_iter=200）；TIGHT_SCF 本体与其他测试不动。
    result = validate_forces_fd(
        _si_displaced_config(nspin=2, initial_magnetization=[0.5, 0.5]),
        # 全网格对照腿：钉的是自旋力装配的 FD 硬门（S1 翻转 driver 默认后 harness 默认走
        # ir-k + 力投影，投影 vs 未投影 FD 差 ~8e-4 eV/Å，会淹没 1e-5 装配门）。
        scf_kwargs={
            **TIGHT_SCF, "tol_drho": 1e-10, "tol_energy": 1e-10, "use_symmetry": False
        },
        components=[(1, 0), (1, 1)],
    )
    assert result.passed and result.scf_convergence["converged"]
    assert result.analytic_force.shape == (2, 3)
    assert result.max_abs_deviation_ev_per_angstrom < TOTAL_FD_TOLERANCE
    analytic = result.analytic_force * EV_PER_HARTREE_BOHR
    # 位移沿 x：F_x ≈ ±1.46 eV/Å、横向 ~1.9e-4、总力 ≈ 0（物理量级，非零力伪实现的对照）。
    assert analytic[0, 0] > 1.0 and analytic[1, 0] < -1.0
    assert np.abs(analytic[:, 1:]).max() < 1e-3
    assert np.abs(analytic.sum(axis=0)).max() < 5e-3
    finite = result.finite_difference_force * EV_PER_HARTREE_BOHR
    assert np.all(np.isfinite(finite[1, [0, 1]]))
    # 若局域项只吃单通道密度或 KB 漏拼接一通道，力会减半（~0.73 eV/Å）——远高于本容差。
    assert result.max_abs_deviation_ev_per_angstrom < 0.1 * abs(analytic[0, 0])


@pytest.mark.slow
@needs_libxc
def test_hydrogen_full_polarization_forces_vanish_by_translation_invariance():
    """H 单原子全极化（σ = 0.005 ⇒ 对 free_energy FD）：周期盒平移不变 ⇒ 力严格为零。"""
    config = h_input(
        nspin=2,
        initial_magnetization=1.0,
        atoms={"symbols": ["H"], "positions": [[0.05, 0.0, 0.0]], "fractional": False},
    )
    result = validate_forces_fd(
        config,
        scf_kwargs={**TIGHT_SCF, "smearing_sigma": H_SMEARING_SIGMA},
        components=[(0, 0), (0, 1)],
    )
    assert result.passed and result.scf_convergence["converged"]
    assert result.energy_quantity == "free_energy"
    assert result.max_abs_deviation_ev_per_angstrom < TOTAL_FD_TOLERANCE
    assert np.abs(result.analytic_force * EV_PER_HARTREE_BOHR).max() < 1e-8
    finite = result.finite_difference_force * EV_PER_HARTREE_BOHR
    assert np.abs(finite[0, [0, 1]]).max() < 1e-8


@pytest.fixture(scope="module")
def hydrogen_molecule_spin_state():
    """拉伸 H2 的 FM 自洽解：moment ≈ 2、非零 F_x（真自旋极化 + 非零力）。"""
    result = run(
        _h2_config(), smearing_sigma=H_SMEARING_SIGMA, **TIGHT_SCF
    )
    assert result["converged"]
    assert result["total_moment"] == pytest.approx(2.0, abs=1e-3)
    assert result["charge"] == pytest.approx(2.0, abs=1e-9)
    assert np.array_equal(result["rho_spin"].sum(axis=-1), result["rho_grid"])
    assert np.abs(result["forces"] * EV_PER_HARTREE_BOHR).max() > 0.1
    return result


@pytest.mark.slow
@needs_libxc
def test_stretched_h2_spin_polarized_forces_match_free_energy_finite_difference(
    hydrogen_molecule_spin_state,
):
    """真自旋极化端到端锚点：H2（moment 2）解析力 vs 自由能中心差分（实测 2.8e-6 eV/Å）。"""
    result = validate_forces_fd(
        _h2_config(),
        scf_kwargs={**TIGHT_SCF, "smearing_sigma": H_SMEARING_SIGMA},
        components=[(0, 0)],
    )
    assert result.passed and result.scf_convergence["converged"]
    assert result.energy_quantity == "free_energy"
    assert result.max_abs_deviation_ev_per_angstrom < TOTAL_FD_TOLERANCE
    # 同一构型/参数下 SCF 确定性：harness 的解析力就是上面磁态的力（逐位）。
    assert np.array_equal(result.analytic_force, hydrogen_molecule_spin_state["forces"])
    analytic = result.analytic_force * EV_PER_HARTREE_BOHR
    assert abs(analytic[0, 0]) > 0.1
    assert np.abs(analytic[:, 1:]).max() < 1e-8
    # 磁矩为零的参照态（同几何）给另一个力（~0.44 eV/Å）：这条门不是"非磁力的复述"。
    nonmagnetic = run(
        {**_h2_config(), "initial_magnetization": [1.0, -1.0]},
        smearing_sigma=H_SMEARING_SIGMA, max_iter=200, tol_drho=1e-11, tol_energy=1e-11,
    )
    assert nonmagnetic["converged"]
    assert abs(nonmagnetic["total_moment"]) < 1e-3
    assert abs(nonmagnetic["forces"][0, 0] * EV_PER_HARTREE_BOHR - analytic[0, 0]) > 0.1
