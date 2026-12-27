"""ASE Calculator（任务卡 wave-2/03 §4、wave-2/15、wave-2/16）：把参考 SCF 包成 ASE 接口。

范围（最小可用，ADR-0016 的 E/F/stress 齐）：
- ``energy`` / ``forces``：单点能与 Hellmann-Feynman 解析力（:func:`adm.scf.run`），
  单位 Hartree / Hartree·Bohr⁻¹ → eV / eV·Å⁻¹ 的换算只在 I/O 边界做一次（RULES §5）。
- ``stress``：应变导数应力（:func:`adm.scf.stress.calc_stress`，**有限差分**，每次 6 个应变
  分量 × ±h = **12 次** SCF）。返回 ASE 的 **Voigt 6-矢量 ``[xx, yy, zz, yz, xz, xy]``**，
  单位 **eV/Å³**；符号遵循 ASE 约定（拉伸为正，``pressure = -trace(stress)/3``，与内核一致，
  不做翻转）。只有 ``properties`` 里请求 ``stress`` 时才付这 12 次 SCF 的代价。

这不是性能路径，只用于把参考 SCF 塞进 ASE 工作流（能量曲线、结构扫描、NPT/变胞脚本）。

用法::

    from ase import Atoms
    from adm.ase import Calculator

    atoms = Atoms("Si2", scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
                  cell=[[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]], pbc=True)
    atoms.calc = Calculator(cutoff=8.0, pp_path="tests/data/Si.pz-n-nc.UPF")
    print(atoms.get_potential_energy())  # eV
    print(atoms.get_forces())            # eV / Å
    print(atoms.get_stress())            # eV / Å³，Voigt [xx, yy, zz, yz, xz, xy]

输入几何一律按 Å 交给 :func:`adm.scf.run`（换算 Bohr 在 ``prepare_input`` 里做）。
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import numpy as np

try:  # ASE 是可选依赖（只有本模块需要），缺失时给可执行的安装提示
    from ase import Atoms
    from ase.calculators.calculator import Calculator as AseCalculator
except ImportError as _ase_import_failure:  # pragma: no cover - 环境缺 ASE 才会走到
    raise ImportError(
        "adm.ase 需要 ASE，但它没有安装。安装方式（国内镜像）：\n"
        "  micromamba install -n abk-py -c "
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge ase"
    ) from _ase_import_failure

from .scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV, run
from .scf.stress import DEFAULT_STRAIN_STEP, calc_stress

#: Hartree/Bohr → eV/Å：力的 I/O 边界换算因子（能量因子 × 每 Å 的 Bohr 数）。
FORCE_TO_EV_PER_ANGSTROM = HARTREE_TO_EV * BOHR_PER_ANGSTROM

#: Hartree/Bohr³ → eV/Å³：应力的 I/O 边界换算因子（能量因子 ÷ 每 Bohr³ 的 Å³ 数）。
STRESS_TO_EV_PER_ANGSTROM3 = HARTREE_TO_EV * BOHR_PER_ANGSTROM**3

#: ASE Voigt 序 ``[xx, yy, zz, yz, xz, xy]`` 在 (3, 3) 行主序展平后的下标。
VOIGT_FLAT_INDEX = (0, 4, 8, 5, 2, 1)


def full_to_voigt_stress(stress):
    """(3, 3) 应力矩阵 → ASE Voigt 6-矢量 ``[xx, yy, zz, yz, xz, xy]``。

    与 ``ase.stress.full_3x3_to_voigt_6_stress`` 逐位一致：对角元直取，非对角元取对称对的
    平均（`calc_stress` 的输出本来就对称，平均只是把契约对齐 ASE）。对称矩阵的 ``yz/xz/xy``
    就是对称分量的张量元 `σ_ij`（不是工程剪应变意义下的 2 倍）。
    """
    matrix = np.asarray(stress, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"stress must be (3, 3), got {matrix.shape}")
    symmetric = 0.5 * (matrix + matrix.T)
    return symmetric.reshape(-1)[list(VOIGT_FLAT_INDEX)]


class Calculator(AseCalculator):
    """单点能 / 力 / 应力 ASE 计算器：几何 Å → ``run`` → 能量 eV、力 eV/Å、应力 eV/Å³。

    Args
        cutoff: 平面波截断能（Hartree，内部单位；不做 Ry 换算）。
        pp_path: 赝势 UPF 路径，多态（ADR-0033 决策1）：``str`` ⇒ 单物种，
            ``list[str]`` / ``{symbol: path}`` ⇒ 多物种；原样透传，不做 ``str`` 强转。
        xc: 泛函名，参考流程只支持 ``"lda_pz"``。
        kmesh: 完整 Monkhorst-Pack 网格尺寸 ``(n1, n2, n3)``；默认经 :func:`adm.scf.run` 的
            对称约化（``use_symmetry=True``，wave-26 S1）折叠为 ir-k；可在 ``scf_options`` 显式
            传 ``use_symmetry=False`` 保留全网格。``[1, 1, 1]`` 即 Gamma only（默认）。k 点越多，
            应力的 12 次 SCF 越慢（线性于 k 点数）。
        scf_options: 透传给 :func:`adm.scf.run` 的关键字（如 ``max_iter`` / ``tol_drho`` /
            ``use_symmetry``）。
        strain_step: 应力的中心差分应变步长（无量纲，默认 ``1e-3``）。
        calc_stress_kernel: 应力计算的可替换 callable（注入点，ADR-0017 step3）。契约：
            ``(cell, atom_positions, symbols, kmesh, cutoff, xc, pp_path,
            strain_step=..., scf_options=..., input_options=...) -> (3, 3)``，
            单位 Hartree/Bohr³；默认 :func:`adm.scf.stress.calc_stress`（存在
            ``self.calc_stress`` 上）。
        input_options: 追加并入 ``run`` 输入 dict 的可选键（自旋键 ``nspin`` /
            ``uks`` / ``npol`` / ``initial_magnetization`` 等，契约见 :mod:`adm.scf.input`）。
            ``None``/空 ⇒ 输入 dict 与既有 6 键逐位相同，也不向应力注入点传该参数。

    Attributes
        scf_result: 最近一次 ``calculate`` 的完整 ``run`` 返回 dict（能量各项、迭代史等）。
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        cutoff: float,
        pp_path: str | os.PathLike[str] | Sequence[str] | dict[str, str],
        xc: str = "lda_pz",
        kmesh: Sequence[int] = (1, 1, 1),
        scf_options: dict[str, object] | None = None,
        strain_step: float = DEFAULT_STRAIN_STEP,
        calc_stress_kernel: Callable[..., np.ndarray] | None = None,
        input_options: dict[str, object] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.cutoff = float(cutoff)
        self.pp_path = pp_path
        self.xc = str(xc)
        self.kmesh = tuple(int(value) for value in kmesh)
        self.scf_options = dict(scf_options or {})
        self.strain_step = float(strain_step)
        self.calc_stress = calc_stress if calc_stress_kernel is None else calc_stress_kernel
        self.input_options = dict(input_options or {})
        self.scf_result = None

    def build_input(self, atoms: Atoms) -> dict[str, object]:
        """把 ASE ``Atoms`` 转成 ``run`` 的输入 dict（几何保持 Å，可选键并入）。"""
        cell = np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3)
        fpsp = self.pp_path
        data: dict[str, object] = {
            "cell": cell,
            "atoms": {
                "symbols": list(atoms.get_chemical_symbols()),
                "positions": np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1, 3),
            },
            "kmesh": list(self.kmesh),
            "cutoff": self.cutoff,
            "xc": self.xc,
            "pp_path": fpsp,
        }
        data.update(self.input_options)
        return data

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] | None = None,
    ) -> None:
        """跑一次参考 SCF 并把结果写进 ``self.results``（能量 eV、力 eV/Å、应力 eV/Å³）。

        ``stress`` 只在 ``properties`` 里请求时计算（它要额外 12 次 SCF）。
        """
        super().calculate(atoms, properties, system_changes)
        data = self.build_input(self.atoms)
        self.scf_result = run(data, **self.scf_options)
        energy = self.scf_result["energy"] * HARTREE_TO_EV
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        # 只有 Hartree/Bohr → eV/Å 的换算，不做任何几何/势面改动（RULES §5）。
        self.results["forces"] = self.scf_result["forces"] * FORCE_TO_EV_PER_ANGSTROM
        if "stress" in properties:
            # 空可选键时不传该参数：既有注入核（不含 input_options 形参）继续原样工作。
            extra = {"input_options": self.input_options} if self.input_options else {}
            stress = self.calc_stress(
                data["cell"],
                data["atoms"]["positions"],
                data["atoms"]["symbols"],
                kmesh=self.kmesh,
                cutoff=self.cutoff,
                xc=self.xc,
                pp_path=self.pp_path,
                strain_step=self.strain_step,
                scf_options=self.scf_options,
                **extra,
            )
            # Hartree/Bohr³ → eV/Å³ 的边界换算；符号沿用内核（= ASE 约定，拉伸为正）。
            self.results["stress"] = full_to_voigt_stress(stress) * STRESS_TO_EV_PER_ANGSTROM3
