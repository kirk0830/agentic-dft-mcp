"""AIMD 集成自测（任务卡 wave-2/17）：ASE MD 驱动 ``adm.ase.Calculator`` 的短跑回归。

长跑（20–30 步、每步 1 次 SCF 数秒）**不进常规套件**，只在 ``examples/aimd_si.py``
（可复现脚本）与 ``docs/design/aimd-smoke-test.md``（实测记录）里。这里只钉住"集成能跑通"
这一层，用 Γ-only + **3 步**（≈ 3 s）：

1. ASE ``VelocityVerlet`` 能连续驱动计算器：位置真的变了、力/能量有限、无异常；
2. **每步恰好 1 次 SCF**（``calculate`` 调用数 = 步数 + 1，首步求初力）——防止 ASE 重复
   求值把长跑拖成两倍慢；
3. 总动量守恒（质心无伪漂移）：零初速总动量下，``|Σ p|`` 与 ``|Δr_cm|`` 都极小；
4. NVE 总能量 ``E_kin + E_pot`` 守恒到 ``~1e-3 eV`` 量级（1 fs 步长）；
5. 理想金刚石位残力小（Γ-only 网格对称、无奇偶破缺）：``max|F| < 1e-3 eV/Å``。

运行（abk-py 环境，需 ase）：
    micromamba run -n abk-py python -m pytest tests/python/test_aimd.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

pytest.importorskip("ase", reason="AIMD 集成测试需要 ASE（micromamba install -n abk-py ... ase）")

from ase import Atoms, units  # noqa: E402
from ase.md.velocitydistribution import thermalize_momenta  # noqa: E402
from ase.md.verlet import VelocityVerlet  # noqa: E402

from adm.ase import Calculator  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 5.43  # Å
CUTOFF = 8.0  # Hartree
TEMPERATURE_K = 300.0
TIMESTEP_FS = 1.0
STEPS = 3  # 短跑：Γ-only ≈ 0.7 s/SCF，整个模块 ≈ 3 s


class CountingCalculator(Calculator):
    """记录 ``calculate`` 调用次数的计算器（断言"每步 1 次 SCF"，不改变数值行为）。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calculate_calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=None):
        self.calculate_calls += 1
        super().calculate(atoms, properties, system_changes)


def si_atoms():
    """Si 金刚石 2 原子原胞（Å 几何）。"""
    half = LATTICE / 2.0
    return Atoms(
        "Si2",
        scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        cell=[[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        pbc=True,
    )


def internal_temperature(atoms):
    """相对运动温度（``3N − 3`` 自由度；ASE 对全周期体系用 ``3N``，会把温度低估 2 倍）。"""
    return 2.0 * atoms.get_kinetic_energy() / (3 * (len(atoms) - 1) * units.kB)


def initialize_momenta(atoms, temperature_k=TEMPERATURE_K, seed=2024):
    """MB 初速 → 总动量为零 → 精确缩放到 ``temperature_k``（可复现、零质心漂移）。"""
    thermalize_momenta(atoms, temperature_K=temperature_k, rng=np.random.default_rng(seed))
    momenta = atoms.get_momenta()
    atoms.set_momenta(momenta - momenta.mean(axis=0))
    atoms.set_momenta(atoms.get_momenta() * np.sqrt(temperature_k / internal_temperature(atoms)))


@pytest.fixture(scope="module")
def nve_run():
    """跑一次 3 步 NVE 并回传轨迹（模块内各测试共享，避免重复付 SCF 成本）。"""
    atoms = si_atoms()
    calculator = CountingCalculator(
        cutoff=CUTOFF, pp_path=PP_PATH, scf_options={"tol_drho": 1e-6, "tol_energy": 1e-6}
    )
    atoms.calc = calculator
    initialize_momenta(atoms)
    initial_temperature = internal_temperature(atoms)
    initial_positions = atoms.get_positions().copy()
    com_initial = atoms.get_center_of_mass()

    dynamics = VelocityVerlet(atoms, timestep=TIMESTEP_FS * units.fs)
    trajectory = []
    for _ in range(STEPS):
        dynamics.run(1)
        potential_energy = atoms.get_potential_energy()
        kinetic_energy = atoms.get_kinetic_energy()
        trajectory.append(
            {
                "potential_energy": potential_energy,
                "total_energy": potential_energy + kinetic_energy,
                "temperature": internal_temperature(atoms),
                "force_max": float(np.abs(atoms.get_forces()).max()),
                "momentum_sum_max": float(np.abs(atoms.get_momenta().sum(axis=0)).max()),
                "com_shift": float(np.abs(atoms.get_center_of_mass() - com_initial).max()),
            }
        )
    return {
        "atoms": atoms,
        "calculator": calculator,
        "initial_temperature": initial_temperature,
        "positions": atoms.get_positions(),
        "position_shift": float(np.abs(atoms.get_positions() - initial_positions).max()),
        "trajectory": trajectory,
    }


def test_md_drives_calculator_once_per_step(nve_run):
    """MD 跑通：位置真的动了，且每步只付 1 次 SCF（首步求初力 → 步数 + 1）。"""
    assert nve_run["position_shift"] > 0.0
    assert nve_run["calculator"].calculate_calls == STEPS + 1
    for record in nve_run["trajectory"]:
        assert np.isfinite(record["potential_energy"])
        assert record["potential_energy"] < 0.0  # 束缚态
        assert np.isfinite(record["force_max"])
        assert record["force_max"] < 10.0  # eV/Å：有限且与 ~300 K 热运动量级相符


def test_nve_total_energy_conserved(nve_run):
    """NVE 总能量守恒（1 fs、~300 K、Γ-only）：极差在 ~1e-3 eV 量级。"""
    total = np.array([record["total_energy"] for record in nve_run["trajectory"]])
    assert np.isfinite(total).all()
    assert total.max() - total.min() < 5e-3  # eV（实测 ~1e-4，留 50× 余量）
    assert abs(total[-1] - total[0]) < 5e-3


def test_center_of_mass_does_not_drift(nve_run):
    """零初总动量下没有伪漂移：总动量与质心位移都极小（残力不为零只会给 O(1e-4) 的量）。"""
    assert np.max([record["momentum_sum_max"] for record in nve_run["trajectory"]]) < 1e-2
    assert np.max([record["com_shift"] for record in nve_run["trajectory"]]) < 1e-3


def test_temperature_starts_at_target(nve_run):
    """初速按目标温度精确缩放；跑几步后温度仍在 ~300 K 量级（2 原子体系涨落很大，只查量级）。"""
    assert nve_run["initial_temperature"] == pytest.approx(TEMPERATURE_K, rel=1e-9)
    temperatures = [record["temperature"] for record in nve_run["trajectory"]]
    assert 1.0 < temperatures[0] < 1000.0


def test_ideal_site_residual_force_is_small():
    """理想金刚石位（Γ-only 含 Γ、闭合于点群）残力小：单点 SCF 的力应 ≪ 1e-3 eV/Å。

    对照：2×2×2 **标准 MP 移位网格**不含 Γ、不闭合于 fcc 点群，残力 ~6e-2 eV/Å
    （wave-2/15 finding，实测见 docs/design/aimd-smoke-test.md §1；该网格跑一次要 ~1.4 s，
    故不在此断言，只在脚本/文档里记录）。
    """
    atoms = si_atoms()
    atoms.calc = Calculator(cutoff=CUTOFF, pp_path=PP_PATH)
    forces = atoms.get_forces()
    assert np.isfinite(forces).all()
    assert np.abs(forces).max() < 1e-3
