"""生成解析应力三项（动能/Hartree/XC）的 **Python 有限差分 + 解析** 双基准。

被测实现：``include/adm/scf/stress.h`` 的
  - ``calc_stress_kinetic`` / ``calc_stress_hartree`` / ``calc_stress_xc``；
  - ``calc_strain_coupling_6``（Voigt 6 应变通量原语）。

为什么不用 ``python/adm/scf/stress.py`` 的总应力：它把七项（含局域/KB/Ewald/NLCC）的 12 次
SCF 揉在一个总能量里，**无法逐分项**；而本卡只实现三项，总应力也还不可比。任务卡允许
「对 Python stress.py 或独立 FD」，故这里对每一项写**独立的前向有限差分**（numpy），严格按
``stress.py`` 的同一差分定义：

    σ_ij = [E(+h) − E(−h)] / (2 h Ω₀),   ε_ij = ε_ji = h/2（i≠j 半格对称扰动，ASE 口径）

且与解析式**严格同源**：固定参考胞的 {f_nk, ψ(G), ρ(G), ρ(r), v_xc(r)} 与 G 集合，只让
``G(ε) = (1+ε)^{-T}G``、``Ω(ε) = Ω₀·det(1+ε)``、``ρ(ε) = ρ/det(1+ε)``（S_e = Ωρ 应变不变量）
仿射变形。三项能量（Hartree，e2 = 1）：

    E_kin(ε) = Σ_n f_n · ½ · Σ_G |c_nG|² · |q(ε)|²,              q = G + k
    E_H(ε)   = 2πΩ(ε) · Σ_{G≠0} |ρ(ε)|² / |G(ε)|²
    E_xc(ε)  = Ω(ε)/npt · Σ_r ε_xc(ρ_r/det) · (ρ_r/det)          ε_xc 用 Python PZ 参考

步长 h = 1e-3（任务卡：硬截断重枚举时 1e-3 受壳层跳变污染，故建议 1e-2；本生成器
**保持参考 G 集合**不重枚举，能量对应变光滑，1e-3 的中心差分截断误差远小于 1e-4）。另存**体变**迹 FD `(E(hI)−E(−hI))/(2hΩ₀)` 做独立交叉。

输出 ``tests/data/stress/<case>.txt``（``%.17g``，纯 token 流，可精确回读）。数据文件含
**全局**数组；C++ 测试按 ``[ng·rank/nrank, ng·(rank+1)/nrank)`` 块切分给各 rank（见
``tests/data/stress/README.md``），故一份文件服务 P = 1/2/4。无需 mpi4py（abk-py 环境）。

用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k  # noqa: E402
from adm.scf.potential import calc_exc_vxc_lda_pz  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress"

#: 与 Python ``stress.py`` 的 Voigt 序一致：xx/yy/zz/yz/xz/xy（上三角）。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: 固定随机种子（可复现；生成器是串行 numpy，与 rank 数无关）。
SEED = 20261206

#: 差分步长（无量纲应变）。
FD_STEP = 1e-3


def cubic_cell():
    """简单立方 8 Bohr：G 球对立方点群封闭 ⇒ 各向同性权重给对角相等、非对角为零。"""
    return 8.0 * np.eye(3)


def triclinic_cell():
    """非对称三斜 cell（抓 G 仿射变形与 k≠0 的转置约定）。"""
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def strain_tensor(component, strain):
    """对称应变张量（**ASE 数值应力同一约定**）：i≠j 时每边写 strain/2（总扰动 = strain）。

    ``python/adm/scf/stress.py`` 非对角**现亦半格** ``ε_ij = ε_ji = h/2`` 除 ``2h``
    （BL-stress-py-voigt-fix 已修原全格 2× bug），与本函数、ASE ``calculate_numerical_stress``
    的 ``±0.5·eps`` 每边除 ``2·eps``、C++ 解析应力**同口径**。本卡公式（唯一原语
    ∂|G+k|²/∂ε_ij = −2q_iq_j）是**矩阵元导数**，FD 用 ASE 半边约定严格同源。
    """
    rows, columns = component
    tensor = np.zeros((3, 3))
    if rows == columns:
        tensor[rows, columns] = strain
    else:
        tensor[rows, columns] = tensor[columns, rows] = 0.5 * strain
    return tensor


def deform(vectors, deformation):
    """倒格矢/波矢的仿射变形：q(ε) = (1+ε)^{-T}·q（行向量写法 q @ inv(F).T）。"""
    return np.asarray(vectors) @ np.linalg.inv(deformation).T


def kinetic_energy(coefficients, occupation, q_vectors):
    """E_kin = Σ_n f_n · ½ · Σ_G |c_nG|² |q|²（Hartree；ħ²/2m = 1）。"""
    weights = occupation[:, None] * np.abs(coefficients) ** 2
    q_squared = np.einsum("gi,gi->g", q_vectors, q_vectors)
    return 0.5 * np.einsum("ng,g->", weights, q_squared)


def hartree_energy(rho_g, g_vectors, volume):
    """E_H = 2πΩ Σ_{G≠0} |ρ|²/G²（Hartree，e2 = 1）。"""
    g2 = np.einsum("gi,gi->g", g_vectors, g_vectors)
    nonzero = g2 > 0.0
    return 2.0 * np.pi * volume * np.sum(np.abs(rho_g[nonzero]) ** 2 / g2[nonzero])


def xc_energy(rho_slab, volume):
    """E_xc = Ω/npt Σ_r ε_xc(ρ)ρ（Hartree）；ε_xc 取 Python PZ 参考。"""
    exc, _ = calc_exc_vxc_lda_pz(rho_slab)
    return volume / rho_slab.size * np.sum(exc * rho_slab)


def voigt(matrix):
    """3×3 对称矩阵 → Voigt 6（xx/yy/zz/yz/xz/xy）。"""
    return np.array([matrix[i, j] for i, j in STRAIN_COMPONENTS])


def term_energies(reference, rho_slab, factor):
    """给定应变因子 F，返回三项能量（Kinetic, Hartree, XC）——FD 的唯一能量入口。"""
    volume = reference["volume"]
    det = float(np.linalg.det(factor))
    strained_volume = volume * det
    q_strained = deform(reference["q_vectors"], factor)
    g_strained = deform(reference["g_vectors"], factor)
    return np.array(
        [
            kinetic_energy(reference["coefficients"], reference["occupation"], q_strained),
            hartree_energy(reference["rho_g"] / det, g_strained, strained_volume),
            xc_energy(rho_slab / det, strained_volume),
        ]
    )


def finite_difference_stress(reference, rho_slab):
    """六分量 FD 应力 + 体变迹 FD（每项各一条）。"""
    volume = reference["volume"]
    component_stress = np.zeros((3, 6))
    trace_stress = np.zeros(3)
    for component_index, component in enumerate(STRAIN_COMPONENTS):
        plus = term_energies(reference, rho_slab, np.eye(3) + strain_tensor(component, FD_STEP))
        minus = term_energies(reference, rho_slab, np.eye(3) + strain_tensor(component, -FD_STEP))
        component_stress[:, component_index] = (plus - minus) / (2.0 * FD_STEP * volume)
    plus = term_energies(reference, rho_slab, np.eye(3) + FD_STEP * np.eye(3))
    minus = term_energies(reference, rho_slab, np.eye(3) - FD_STEP * np.eye(3))
    trace_stress[:] = (plus - minus) / (2.0 * FD_STEP * volume)
    return component_stress, trace_stress


def analytic_stress(reference, rho_slab):
    """三项解析应力（numpy 独立转写，不调 C++）。返回 (kinetic, hartree, xc) 3×3。"""
    volume = reference["volume"]
    weights = reference["occupation"][:, None] * np.abs(reference["coefficients"]) ** 2
    q_vectors = reference["q_vectors"]
    kinetic = -np.einsum("ng,gi,gj->ij", weights, q_vectors, q_vectors) / volume

    g_vectors = reference["g_vectors"]
    g2 = np.einsum("gi,gi->g", g_vectors, g_vectors)
    nonzero = g2 > 0.0
    hartree_weights = 4.0 * np.pi * np.abs(reference["rho_g"][nonzero]) ** 2 / g2[nonzero] ** 2
    hartree = np.einsum(
        "g,gi,gj->ij", hartree_weights, g_vectors[nonzero], g_vectors[nonzero]
    ) - np.eye(3) * hartree_energy(reference["rho_g"], g_vectors, volume) / volume

    _, vxc = calc_exc_vxc_lda_pz(rho_slab)
    integral = volume / rho_slab.size * np.sum(vxc * rho_slab)
    xc = np.eye(3) * (xc_energy(rho_slab, volume) - integral) / volume
    return kinetic, hartree, xc


def make_reference(case, pws, kpoint, rho_slab, rng):
    """构造一个 case 的固定参考态（G 集合 / 系数 / 密度 / 体积）。"""
    sphere = np.asarray(
        enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], case["cutoff"], kpoint
        )["sphere_index"],
        dtype=np.int64,
    )
    g_vectors = np.asarray(pws["g_cart"][sphere], dtype=np.float64)
    ng = g_vectors.shape[0]
    nband = 4
    if case["symmetric"]:
        coefficients = np.full((nband, ng), 1.0 / np.sqrt(ng), dtype=np.complex128)
        rho_g = 0.1 / (1.0 + np.einsum("gi,gi->g", g_vectors, g_vectors)) + 0j
    else:
        coefficients = rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))
        coefficients /= np.sqrt(np.sum(np.abs(coefficients) ** 2, axis=1, keepdims=True))
        rho_g = 0.02 * (rng.normal(size=ng) + 1j * rng.normal(size=ng))
    return {
        "g_vectors": g_vectors,
        "q_vectors": g_vectors + np.asarray(kpoint, dtype=np.float64),
        "coefficients": coefficients,
        "occupation": np.array([2.0, 2.0, 1.0, 0.0]),
        "rho_g": rho_g,
        "volume": float(pws["volume"]),
    }


def density_slab(npt):
    """平滑正密度场（0.75…1.25，rs < 1 落在 PZ 对数支，FD 导数光滑）。"""
    side = int(round(npt ** (1.0 / 3.0)))
    axis = 2.0 * np.pi * np.arange(side) / side
    wave = np.cos(axis)[:, None, None] * np.cos(axis)[None, :, None] * np.cos(axis)[None, None, :]
    return 1.0 + 0.25 * wave.ravel()


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def write_case(name, case, pws, kpoint, rho_slab, rng):
    reference = make_reference(case, pws, kpoint, rho_slab, rng)
    analytic = analytic_stress(reference, rho_slab)
    fd_stress, trace_stress = finite_difference_stress(reference, rho_slab)
    volume = reference["volume"]
    _, vxc = calc_exc_vxc_lda_pz(rho_slab)
    integral = volume / rho_slab.size * np.sum(vxc * rho_slab)
    lines = [
        "version 1",
        f"case {name}",
        "reference python_stress_term_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"nband {reference['occupation'].size}",
        f"ng {reference['g_vectors'].shape[0]}",
        f"npt {rho_slab.size}",
        f"volume {volume:.17g}",
        f"cutoff {case['cutoff']:.17g}",
        f"fd_step {FD_STEP:.17g}",
        "kpoint 3 " + format_double(kpoint),
        "g_cart " + str(reference["g_vectors"].size) + " "
        + format_double(reference["g_vectors"]),
        "psi " + str(2 * reference["coefficients"].size) + " "
        + format_complex(reference["coefficients"]),
        "occupation " + str(reference["occupation"].size) + " "
        + format_double(reference["occupation"]),
        "rho_g " + str(2 * reference["rho_g"].size) + " " + format_complex(reference["rho_g"]),
        "rho_slab " + str(rho_slab.size) + " " + format_double(rho_slab),
        "vxc_slab " + str(vxc.size) + " " + format_double(vxc),
        f"exc_energy {xc_energy(rho_slab, volume):.17g}",
        f"hartree_energy {hartree_energy(reference['rho_g'], reference['g_vectors'], volume):.17g}",
        f"vxc_rho_integral {integral:.17g}",
        "analytic_kinetic 6 " + format_double(voigt(analytic[0])),
        "fd_kinetic 6 " + format_double(fd_stress[0]),
        "analytic_hartree 6 " + format_double(voigt(analytic[1])),
        "fd_hartree 6 " + format_double(fd_stress[1]),
        "analytic_xc 6 " + format_double(voigt(analytic[2])),
        "fd_xc 6 " + format_double(fd_stress[2]),
        f"trace_fd_kinetic {trace_stress[0]:.17g}",
        f"trace_fd_hartree {trace_stress[1]:.17g}",
        f"trace_fd_xc {trace_stress[2]:.17g}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    for label, term in (("kinetic", 0), ("hartree", 1), ("xc", 2)):
        difference = fd_stress[term] - voigt(analytic[term])
        print(f"  {label}: max|analytic-fd| = {np.max(np.abs(difference)):.3e}")


def main():
    rho_slab = density_slab(512)
    cases = [
        {
            "name": "cubic_random",
            "cell": cubic_cell(),
            "cutoff": 6.0,
            "kpoint": np.zeros(3),
            "symmetric": False,
        },
        {
            "name": "cubic_symmetric",
            "cell": cubic_cell(),
            "cutoff": 6.0,
            "kpoint": np.zeros(3),
            "symmetric": True,
        },
        {
            "name": "triclinic_general",
            "cell": triclinic_cell(),
            "cutoff": 4.0,
            "kpoint": np.array([0.31, -0.47, 0.23]),
            "symmetric": False,
        },
    ]
    for case in cases:
        pws = enumerate_planewaves(case["cell"], case["cutoff"])
        rng = np.random.default_rng(SEED)
        write_case(case["name"], case, pws, case["kpoint"], rho_slab, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
