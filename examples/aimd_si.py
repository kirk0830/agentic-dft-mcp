"""AIMD 端到端冒烟测试（任务卡 wave-2/17；ADR-0016 定位 = ASE 计算器跑 AIMD）。

做两件事，都只用公有接口（``adm.ase.Calculator`` + ``ase.md``），不改任何能量/力 kernel：

1. **k 网格对称评估**：理想金刚石位（``a = 5.43 Å``）上的各原子残力 ``max|F|`` 与静水压
   ``p = −Tr(σ)/3``，对比 Γ-only / 2×2×2 标准 MP / 3×3×3 标准 MP。理想位上真力为零，
   残力纯粹是 **k 网格不闭合于点群** 的求积误差（见 docs/design/aimd-smoke-test.md §1）。
2. **NVE / NVT 冒烟测试**：``ase.md.verlet.VelocityVerlet``（NVE）或
   ``ase.md.langevin.Langevin``（NVT）驱动同一个计算器，1 fs 步长，检查总能量守恒、
   总动量守恒（质心无伪漂移）、温度量级、力有限。

用法（``abk-py`` 环境，需 ase）::

    MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba \\
        run -n abk-py python examples/aimd_si.py                  # 网格表 + NVE 25 步
    ... python examples/aimd_si.py --nvt                          # 换 NVT（Langevin）
    ... python examples/aimd_si.py --kmesh 1,1,1 --steps 25       # 换网格 / 步数
    ... python examples/aimd_si.py --with-pressure                # 网格表附静水压（12×SCF/点）

每次力评估 = **一次** SCF（ASE 的 MD 不回算旧构型），成本随 k 点数线性增长：
Γ-only ≈ 0.7 s / 步、2×2×2 ≈ 1.4 s / 步、3×3×3 ≈ 3.1 s / 步（本机 @ ``abk-py``）。

**推荐网格 3×3×3**：静水压 −0.7 GPa（近收敛）+ 残力 6.8e−4 eV/Å（对称破缺小）；
Γ-only 便宜但欠结合（p ≈ +39 GPa）；偶数 2×2×2 标准 MP **不含 Γ** 且不闭合于 fcc 点群，
残力 6.2e−2 eV/Å（下表），不适合做 AIMD。详见 docs/design/aimd-smoke-test.md。

**对称约化（默认 ``use_symmetry=True``）**：脚本不传 ``use_symmetry``，经
:class:`adm.ase.Calculator` 走 ``run`` 默认对称约化——理想金刚石位上 3×3×3 网格折叠为 4 个
ir-k（相对 27 k 约 6.75×）。MD 每步几何变，对称操作按当前几何逐步重新探测（点群一般降阶，
最坏只剩时间反演配对 ⇒ 14 k，约 1.9×），并对解析力做投影；网格评估表里的 ``nk`` 列报当前
几何实际计算的 ir-k 数。需要全网格对照时在 ``SCF_OPTIONS`` 显式给 ``use_symmetry=False``。
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from ase import Atoms, units  # noqa: E402
from ase.md.langevin import Langevin  # noqa: E402
from ase.md.verlet import VelocityVerlet  # noqa: E402
from ase.md.velocitydistribution import thermalize_momenta  # noqa: E402

from adm.ase import Calculator  # noqa: E402

#: 实验金刚石晶格常数（Å）；理想位残力对照用，不做结构优化。
SI_LATTICE_ANGSTROM = 5.43
#: 平面波截断能（Hartree，内部单位；与 tests/ 里其它 Si 用例一致）。
CUTOFF_HARTREE = 8.0
#: 单物种赝势（模守恒 NC，PZ-LDA）。
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: SCF 收敛阈值（Hartree / 无量纲密度残差）：比单点测试略松，仍远小于 1 fs 步的能量误差。
SCF_OPTIONS = {"tol_drho": 1e-6, "tol_energy": 1e-6}
#: Hartree/Bohr³ → eV/Å³（= 160.21766208）；应力→压力的换算因子（RULES §5：只在边界换算）。
EV_PER_ANGSTROM3_TO_GPA = 160.21766208


def build_si_diamond(lattice=SI_LATTICE_ANGSTROM):
    """2 原子 Si 金刚石原胞（Å 几何，ASE ``Atoms``；面心立方原胞 + 0.25 分数位移）。"""
    half = 0.5 * float(lattice)
    return Atoms(
        "Si2",
        scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        cell=[[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        pbc=True,
    )


def make_calculator(kmesh, cutoff=CUTOFF_HARTREE, pp_path=PP_PATH):
    """按 k 网格尺寸建 ``adm.ase.Calculator``（``kmesh`` 是完整 MP 网格；默认自动 ir-k 约化）。"""
    return Calculator(
        cutoff=cutoff,
        pp_path=str(pp_path),
        kmesh=tuple(int(value) for value in kmesh),
        scf_options=SCF_OPTIONS,
    )


def internal_temperature(atoms):
    """相对运动温度（自由度 ``3N − 3``，已扣整体平动）。

    ASE 的 ``atoms.get_temperature()`` 对**全周期**体系用 ``3N`` 个自由度（不扣整体平动，
    见 ``Atoms.get_number_of_degrees_of_freedom``）；我们把总动量置零后整体平动没有能量，
    用 ``3N`` 会把温度低估 2 倍（2 原子体系：``3N = 6`` vs 实际 ``3``）。故本脚本按
    ``3N − 3`` 定义温度，与初速缩放、`"300 K"` 的说法保持一致。
    """
    degrees_of_freedom = 3 * (len(atoms) - 1)
    return 2.0 * atoms.get_kinetic_energy() / (degrees_of_freedom * units.kB)


def initialize_momenta(atoms, temperature_k, seed):
    """Maxwell-Boltzmann 初速 → 总动量为零 → 精确缩放到目标温度（可复现）。

    只动速度、不动位置/势面：零总动量保证质心无初始漂移，精确温度让"温度量级"断言有意义。
    温度按 :func:`internal_temperature`（``3N − 3`` 自由度）定义。
    """
    thermalize_momenta(atoms, temperature_K=temperature_k, rng=np.random.default_rng(seed))
    momenta = atoms.get_momenta()
    atoms.set_momenta(momenta - momenta.mean(axis=0))
    temperature_now = internal_temperature(atoms)
    if temperature_now > 0.0:
        atoms.set_momenta(atoms.get_momenta() * np.sqrt(temperature_k / temperature_now))


def evaluate_kmesh(kmesh, with_pressure=False, cutoff=CUTOFF_HARTREE, pp_path=PP_PATH):
    """理想金刚石位上跑一次 E/F（可选应力）→ 残力、静水压、耗时。

    Returns
    dict：``kmesh`` / ``nk``（实际 ir-k 数，来自 SCF 返回的 ``kpoints["nk"]``）/ ``energy_ev`` /
    ``force_max`` / ``pressure_gpa``（未算应力时为 ``None``）/ ``seconds`` / ``scf_iterations``。
    """
    atoms = build_si_diamond()
    calculator = make_calculator(kmesh, cutoff=cutoff, pp_path=pp_path)
    atoms.calc = calculator
    start = time.perf_counter()
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    elapsed = time.perf_counter() - start
    pressure = None
    if with_pressure:
        stress = atoms.get_stress()  # Voigt [xx, yy, zz, yz, xz, xy]，eV/Å³
        pressure = -float(stress[0] + stress[1] + stress[2]) / 3.0 * EV_PER_ANGSTROM3_TO_GPA
    return {
        "kmesh": tuple(int(value) for value in kmesh),
        # 默认对称约化下实际计算的是 ir-k（3×3×3 → 4 k），不是完整网格点数。
        "nk": int(calculator.scf_result["kpoints"]["nk"]),
        "energy_ev": float(energy),
        "force_max": float(np.abs(forces).max()),
        "pressure_gpa": pressure,
        "seconds": elapsed,
    }


def run_md(atoms, steps, timestep_fs, nvt_temperature_k=None, friction=0.02, seed=2024):
    """跑 ``steps`` 步 MD 并逐步骤记录能量/温度/残力/动量/质心（NVT 由 ``nvt_temperature_k`` 选）。

    Returns
    list[dict]：每步一条 ``step`` / ``potential_energy`` / ``kinetic_energy`` /
    ``total_energy`` / ``temperature`` / ``force_max`` / ``momentum_max`` / ``com_shift``。
    """
    if nvt_temperature_k is None:
        dynamics = VelocityVerlet(atoms, timestep=timestep_fs * units.fs)
    else:
        # fixcm=False + 手动零动量：ASE ≥ 3.28 起 fixcm=True 会扭曲小体系的 NVT 采样。
        dynamics = Langevin(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=nvt_temperature_k,
            friction=friction,
            fixcm=False,
            rng=np.random.default_rng(seed),
        )
    com_initial = atoms.get_center_of_mass()
    trajectory = []
    for step in range(1, steps + 1):
        dynamics.run(1)
        potential_energy = atoms.get_potential_energy()
        kinetic_energy = atoms.get_kinetic_energy()
        forces = atoms.get_forces()  # 复用上一步 MD 结果的缓存，不触发额外 SCF
        trajectory.append(
            {
                "step": step,
                "potential_energy": potential_energy,
                "kinetic_energy": kinetic_energy,
                "total_energy": potential_energy + kinetic_energy,
                "temperature": internal_temperature(atoms),
                "force_max": float(np.abs(forces).max()),
                "momentum_max": float(np.abs(atoms.get_momenta().sum(axis=0)).max()),
                "com_shift": float(np.abs(atoms.get_center_of_mass() - com_initial).max()),
            }
        )
    return trajectory


def summarize_trajectory(trajectory):
    """把逐步记录压成守恒量摘要（dict）：总能量漂移、温度范围、动量/质心漂移上界。"""
    total_energy = np.array([row["total_energy"] for row in trajectory])
    temperatures = np.array([row["temperature"] for row in trajectory])
    return {
        "steps": len(trajectory),
        "total_energy_spread_ev": float(total_energy.max() - total_energy.min()),
        "total_energy_spread_per_atom_ev": float((total_energy.max() - total_energy.min()) / 2.0),
        "total_energy_drift_ev": float(total_energy[-1] - total_energy[0]),
        "temperature_mean_k": float(temperatures.mean()),
        "temperature_min_k": float(temperatures.min()),
        "temperature_max_k": float(temperatures.max()),
        "momentum_max": float(max(row["momentum_max"] for row in trajectory)),
        "com_shift_max_angstrom": float(max(row["com_shift"] for row in trajectory)),
        "force_max_ev_per_angstrom": float(max(row["force_max"] for row in trajectory)),
    }


def print_kmesh_table(rows):
    """打印 k 网格评估表（残力 / 静水压 / 耗时）。"""
    print("\n== k 网格评估（理想金刚石位 a = 5.43 Å，截断 8 Ha）==")
    header = f"{'kmesh':>10} {'nk':>4} {'E [eV]':>15} {'max|F| [eV/Å]':>15} " f"{'p [GPa]':>10} {'t [s]':>8}"
    print(header)
    for row in rows:
        label = "x".join(str(value) for value in row["kmesh"])
        pressure = "n/a" if row["pressure_gpa"] is None else f"{row['pressure_gpa']:10.4f}"
        print(
            f"{label:>10} {row['nk']:>4} {row['energy_ev']:15.8f} {row['force_max']:15.3e} "
            f"{pressure:>10} {row['seconds']:8.2f}"
        )


def print_trajectory(trajectory):
    """逐步骤打印能量/温度/残力/动量/质心。"""
    print(
        f"{'step':>4} {'E_pot [eV]':>15} {'E_kin [eV]':>12} {'E_tot [eV]':>15} "
        f"{'T [K]':>9} {'max|F| [eV/Å]':>14} {'|P_tot|':>10} {'|ΔR_cm| [Å]':>12}"
    )
    for row in trajectory:
        print(
            f"{row['step']:>4} {row['potential_energy']:15.8f} {row['kinetic_energy']:12.6f} "
            f"{row['total_energy']:15.8f} {row['temperature']:9.2f} {row['force_max']:14.3e} "
            f"{row['momentum_max']:10.2e} {row['com_shift']:12.2e}"
        )


def print_summary(prefix, summary):
    """打印守恒量摘要。"""
    print(f"\n== {prefix} 摘要 ==")
    print(
        f"steps={summary['steps']}  E_tot 漂移={summary['total_energy_drift_ev']:.3e} eV  "
        f"极差={summary['total_energy_spread_ev']:.3e} eV "
        f"({summary['total_energy_spread_per_atom_ev']:.3e} eV/原子)"
    )
    print(
        f"T = {summary['temperature_min_k']:.1f} … {summary['temperature_max_k']:.1f} K "
        f"(均值 {summary['temperature_mean_k']:.1f} K)；"
        f"max|F| = {summary['force_max_ev_per_angstrom']:.3e} eV/Å"
    )
    print(
        f"总动量上界 = {summary['momentum_max']:.2e}（amu·Å/fs）；"
        f"质心漂移上界 = {summary['com_shift_max_angstrom']:.2e} Å"
    )


def parse_arguments(argv=None):
    """命令行参数（默认 = 本机实测那组配置）。"""
    parser = argparse.ArgumentParser(description="adm ASE 计算器 AIMD 冒烟测试（Si 金刚石 2 原子）")
    parser.add_argument("--kmesh", default="3,3,3", help="完整 MP 网格，如 3,3,3（默认）或 1,1,1")
    parser.add_argument("--steps", type=int, default=25, help="MD 步数（默认 25）")
    parser.add_argument("--timestep-fs", type=float, default=1.0, help="时间步长 [fs]（默认 1.0）")
    parser.add_argument("--temperature", type=float, default=300.0, help="初始温度 [K]（默认 300）")
    parser.add_argument("--nvt", action="store_true", help="用 Langevin 恒温器（NVT）代替 NVE")
    parser.add_argument("--friction", type=float, default=0.02, help="Langevin 摩擦 [fs⁻¹]（默认 0.02）")
    parser.add_argument("--seed", type=int, default=2024, help="初速 / 恒温器随机种子")
    parser.add_argument("--with-pressure", action="store_true", help="网格评估表附静水压（12×SCF/点）")
    parser.add_argument("--skip-kmesh-table", action="store_true", help="跳过 k 网格评估（省 ~5 s）")
    return parser.parse_args(argv)


def main(argv=None):
    """跑 k 网格评估 + 一段 MD，打印实测轨迹与守恒摘要。"""
    arguments = parse_arguments(argv)
    kmesh = tuple(int(value) for value in arguments.kmesh.split(","))

    if not arguments.skip_kmesh_table:
        meshes = [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
        rows = [evaluate_kmesh(mesh, with_pressure=arguments.with_pressure) for mesh in meshes]
        print_kmesh_table(rows)

    atoms = build_si_diamond()
    atoms.calc = make_calculator(kmesh)
    initialize_momenta(atoms, arguments.temperature, arguments.seed)
    mode = "NVT (Langevin)" if arguments.nvt else "NVE (velocity Verlet)"
    print(
        f"\n== {mode}：kmesh={kmesh}，步长 {arguments.timestep_fs} fs，{arguments.steps} 步，"
        f"T0={internal_temperature(atoms):.1f} K =="
    )
    start = time.perf_counter()
    trajectory = run_md(
        atoms,
        steps=arguments.steps,
        timestep_fs=arguments.timestep_fs,
        nvt_temperature_k=arguments.temperature if arguments.nvt else None,
        friction=arguments.friction,
        seed=arguments.seed,
    )
    elapsed = time.perf_counter() - start
    print_trajectory(trajectory)
    print_summary(mode, summarize_trajectory(trajectory))
    print(f"耗时 {elapsed:.1f} s（{(elapsed / arguments.steps):.2f} s/步，每步 1 次 SCF）")
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)  # Langevin fixcm 弃用提示（已固定 False）
    sys.exit(main())
