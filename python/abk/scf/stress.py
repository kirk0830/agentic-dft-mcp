"""应力张量（有限差分应变导数，wave-2/16；ADR-0016 的 E/F/stress 计算器收尾）。

**应力不是原子位移的导数**。应变 `ε`（晶格 `F = I + ε`，分数坐标不变、笛卡尔随胞仿射变形）
改变的不只是原子间距离：还有晶胞体积 `∂Ω/∂ε` 与**平面波基组随应变胞重枚举**（`G` 球在变形
胞的倒格矢上重新选取）。后者的能量依赖是 Pulay 型的截断项，无法从 :mod:`abk.scf.forces` 的
Hellmann-Feynman 力类推。因此本模块用**有限差分**（定义上正确、自动含全部 Pulay 项、规模有界）：

    σ_ij = (1/Ω) ∂E/∂ε_ij ≈ [E(+h) − E(−h)] / (2 h Ω)

- 六个独立应变分量按 **ASE Voigt 序** `xx, yy, zz, yz, xz, xy`。对 `i ≠ j` 取**半格对称
  扰动** `ε_ij = ε_ji = h/2`（ASE ``calculate_numerical_stress`` 的 ``±0.5·eps`` 每边）；
  此时沿对称方向的导数 `dE/dh = ∂E/∂ε_ij + ∂E/∂ε_ji`，半格使两个矩阵元各贡献 `h/2`，
  故 `[E(+h) − E(−h)]/(2h)` 就是**矩阵元导数** `∂E/∂ε_ij`（ASE Voigt 6-矢量的
  `yz/xz/xy` 分量，也是 C++ 解析应力 `calc_strain_coupling_6` 的口径，不含工程剪切的 2 倍）。
  对角分量 `ε_ii = h` 只有一格（`∂E/∂ε_ii` 直接就是对称方向导数）。6 次中心差分共 **12 次**
  `run_scf`。
- 每次变形都用**同一 cutoff** 重跑 :func:`abk.scf.run_scf`（`G` 球随应变胞重新枚举 →
  自动含基组不完备/Pulay 应力），**能量 kernel 一行不改**。
- 单位：内部 **Hartree / Bohr³**（RULES §5）。`eV/Å³` 的换算与 ASE 的 6-矢量打包只在
  :class:`abk.ase.Calculator` 边界做（`HARTREE_TO_EV × BOHR_PER_ANGSTROM³`）。

**符号约定（与 ASE 一致，务必核对再接线）**：`σ = (1/Ω)∂E/∂ε` 是**拉伸为正**的应力，
静水压 `P = −Tr(σ)/3`（`Tr(σ)/3 = (1/Ω)∂E/∂V`）。ASE 侧 `pressure = −trace(stress)/3`
（`ase.md.nose_hoover_chain` / `ase.md.nptberendsen` 均如此），所以**本模块的 `(3, 3)`
不解符号翻转，只按 Voigt 序展平并换单位**。Γ-only 的理想 Si（欠结合，`P > 0`）因此给
**负**的对角元（`σ_xx ≈ −38.7 GPa`），与 `−Tr(σ)/3 ≈ +38.7 GPa` 一致。

**独立验证锚点**（不是自证，`tests/python/test_stress.py`）：

- **静水压 vs E(V)**：`−Tr(σ)/3` 必须等于同一配置下由体积缩放两点差分得到的
  `P = −dE/dV`；Γ-only / 8 Ha / `σ = 0` / NLCC 开 / `a = 5.43 Å` 实测 `+38.74 GPa`，
  与 wave-2/13 记录并复现于 `docs/design/python-scf-flow.md` §7.1.2 的 Γ-only EOS 压力
  `P ≈ +40 GPa` 在 `~GPa` 内一致（后者的粗扫描间隔与 8 Ha 基组解释了 `~4%` 的差）。
- **h 收敛**：`h = 1e-3` 与 `5e-4` 的六分量差 `< 1e-8 Hartree/Bohr³`（远在混叠噪声底以上
  的差分精度内，见 §3.10 的噪声底讨论）。`h` 太小会让两点能量差落到自洽/混叠噪声里，
  `1e-3` 是本配置的稳妥量级。
- **立方对称**：理想金刚石的三个对角元相等、非对角元 `~8e-8 Hartree/Bohr³`（`~2e-3 GPa`，
  离散泛函残差，与力卡片记录的同源）、随 `h` 稳定。非对角元是**真张量分量**（半格口径，
  与 C++ 解析应力和 ASE 一致）。

**成本**：一次 `calc_stress` = 12 次 SCF。k 点随 `kmesh` 线性变慢（例如 `2×2×2` 约 12 倍于
Γ-only 的单次 SCF），生产用 ASE 时按需（只有请求 `stress` 才付这份代价，见 `abk.ase`）。

**范围**：只做有限差分参考实现。解析应力（动能/局域/非局域/Ewald/NLCC 各对应变导数 +
Pulay 项的解析组装）留给 C++ 内核/后续任务卡，不做 GGA/自旋/对称约化。
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import numpy as np

from .input import BOHR_PER_ANGSTROM
from .run_scf import run_scf

#: 六个独立应变分量，**ASE Voigt 序** ``xx, yy, zz, yz, xz, xy``（上三角）。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: 默认差分步长（无量纲应变）。`1e-3` 是本配置下"截断误差 ≪ 自洽/混叠噪声"的稳妥点。
DEFAULT_STRAIN_STEP = 1e-3

#: 有限差分负责的输入键：``input_options`` 不得覆盖（否则变形几何/截断被篡改）。
_GEOMETRY_KEYS = frozenset({"cell", "atoms", "kmesh", "cutoff", "xc", "pp_path"})


def calc_strain_tensor(component, strain):
    """把 ``(分量, 步长)`` 展开成对称应变张量 ``ε``（无量纲，`(3, 3)`）。

    Args
        component: 二元组，**上三角**下标（`0 <= i <= j <= 2`），与
            ``STRAIN_COMPONENTS`` 的 Voigt 序对应。
        strain: 该分量的应变值（无量纲，即 Voigt 6-矢量的分量值）。`i ≠ j` 时**半格**写入
            `ε_ij = ε_ji = strain/2`（ASE ``±0.5·eps`` 每边，与 C++ 解析应力的矩阵元导数
            口径一致）；`i == j` 时只有一格 `ε_ii = strain`。

    Returns
        (3, 3) float64，对称。

    Raises
        ValueError: 分量不是上三角下标，或应变不是有限标量。
    """
    index = tuple(component)
    if len(index) != 2 or any(value not in (0, 1, 2) for value in index):
        raise ValueError(f"component must be two indices in 0..2, got {component!r}")
    if index[1] < index[0]:
        raise ValueError(
            f"component must be upper triangular (i <= j) for the Voigt order, got {component!r}"
        )
    value = float(strain)
    if not np.isfinite(value):
        raise ValueError(f"strain must be finite, got {value!r}")
    tensor = np.zeros((3, 3), dtype=np.float64)
    # 非对角半格：ε_ij = ε_ji = strain/2 ⇒ dE/dh 沿对称方向 = ∂E/∂ε_ij（矩阵元导数，
    # 与除 2hΩ 配平；ASE/C++ 同一口径）。对角单格 ε_ii = strain。
    entry = value if index[0] == index[1] else 0.5 * value
    tensor[index] = entry
    tensor[index[::-1]] = entry
    return tensor


def calc_strained_geometry(cell, atom_positions, component, strain):
    """按应变张量仿射变形晶胞与原子坐标（分数坐标不变），返回变形后的几何。

    ``F = I + ε``；行向量约定下 ``cell' = cell·Fᵀ``、``positions' = positions·Fᵀ``，
    等价于"分数坐标不动、笛卡尔坐标随胞变形"（`r' = F·r`）。

    Args
        cell: (3, 3) 晶格矢量（行，任意长度单位——本函数只做几何变换，不做换算）。
        atom_positions: (natom, 3) 笛卡尔坐标（与 ``cell`` 同一单位）。
        component: 应变分量（见 :func:`calc_strain_tensor`）。
        strain: 该分量的应变值（无量纲）。

    Returns
        ``(cell_strained, positions_strained)``，形状/单位与输入相同。

    Raises
        ValueError: 形状不合法（见 :func:`calc_strain_tensor`）。
    """
    cell_rows = np.asarray(cell, dtype=np.float64)
    if cell_rows.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {cell_rows.shape}")
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    deformation = np.eye(3) + calc_strain_tensor(component, strain)
    return cell_rows @ deformation.T, positions @ deformation.T


def calc_stress(
    cell: np.ndarray,
    atom_positions: np.ndarray,
    symbols: Sequence[str],
    kmesh: Sequence[int],
    cutoff: float,
    xc: str,
    pp_path: str | os.PathLike[str] | Sequence[str] | dict[str, str],
    strain_step: float = DEFAULT_STRAIN_STEP,
    scf_options: dict[str, object] | None = None,
    run_scf_kernel: Callable[..., dict] = run_scf,
    input_options: dict[str, object] | None = None,
) -> np.ndarray:
    """有限差分应变导数应力 ``σ_ij = (1/Ω) ∂E/∂ε_ij``（**Hartree / Bohr³**，拉伸为正）。

    六个 Voigt 分量各做一次中心差分：变形晶胞（分数坐标不变）后用**同一 cutoff** 重跑
    ``run_scf``（`G` 球随应变胞重新枚举 → 含 Pulay/基组截断应力），

        σ_ij = [E(+h) − E(−h)] / (2 h Ω₀)，   Ω₀ = |det cell|（参考胞体积）

    其中应变分量**半格对称展开**：`i ≠ j` 时 `ε_ij = ε_ji = ±h/2`（`∂E/∂ε_ij` 即矩阵元
    导数，ASE Voigt 序 `yz/xz/xy` 的真张量分量），`i == j` 时 `ε_ii = ±h`。因此上式对
    全部六个分量都给出 `σ_ij`（不是非对角的 2 倍）。

    取 ``run_scf`` 的 ``free_energy``（Mermin 变分量）：``σ = 0`` 时它与 ``energy`` 逐位相同，
    ``σ > 0`` 时与 :mod:`abk.scf.forces` 的力同一个量（力也是 `F` 的位置导数）。

    Args
        cell: (3, 3) 晶格矢量（**Å**，行；与 ``run_scf`` 的输入契约一致）。
        atom_positions: (natom, 3) 笛卡尔坐标（Å）。变形时按 ``F = I + ε`` 仿射跟随，
            分数坐标保持不变（即"整体均匀变形"，不是原子弛豫）。
        symbols: 原子符号列表（与 `positions` 等长；多物种就填全列表，物种元数据由
            ``prepare_input`` 从 ``pp_path`` 与符号序派生，本层物种无关）。
        kmesh: 完整 Monkhorst-Pack 网格 ``[n1, n2, n3]``（无对称约化）。
        cutoff: 平面波截断（Hartree）。**12 次变形共用同一 cutoff**（Pulay 项的来源）。
        xc: 泛函名（参考流程只支持 ``"lda_pz"``）。
        pp_path: 赝势 UPF 路径，多态（ADR-0033 决策1）：``str`` ⇒ 单物种，
            ``list[str]`` / ``{symbol: path}`` ⇒ 多物种。原样透传给 ``run_scf``。
        strain_step: 差分步长 `h`（无量纲，默认 ``1e-3``）。非对角分量的对称扰动总量为
            `h`（每格 `h/2`），故 `h` 与六个分量的 Voigt 值同一量纲。
        scf_options: 透传给 ``run_scf_kernel`` 的关键字（如 ``max_iter`` / ``tol_drho``）。
        run_scf_kernel: 注入点——替换 SCF 驱动（ADR-0017 step3：签名即契约），只要接受
            ``run_scf`` 的输入 dict 并返回含 ``free_energy`` / ``converged`` 的 dict。
        input_options: 追加并入 ``run_scf`` 输入 dict 的可选键（如自旋键 ``nspin`` /
            ``uks`` / ``npol`` / ``initial_magnetization``，契约见 :mod:`abk.scf.input`）。
            ``None`` ⇒ 输入 dict 与既有 6 键逐位相同；不得覆盖有限差分负责的几何键
            （``cell`` / ``atoms`` / ``kmesh`` / ``cutoff`` / ``xc`` / ``pp_path``）。

    Returns
        (3, 3) float64 对称矩阵，Hartree / Bohr³。正的本征值 = 拉伸（ASE 约定）。

    Raises
        ValueError: 形状不合法、体积为零、``strain_step <= 0``，或 12 次变形中任意一次
            SCF 未收敛（未收敛的密度/波函数给的不是自洽能量，差值没有物理意义）。
    """
    cell_rows = np.asarray(cell, dtype=np.float64)
    if cell_rows.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {cell_rows.shape}")
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    step = float(strain_step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"strain_step must be positive, got {strain_step!r}")
    volume = float(abs(np.linalg.det(cell_rows))) * BOHR_PER_ANGSTROM**3
    if volume <= 0.0:
        raise ValueError("cell is degenerate (zero volume)")

    symbols_list = list(symbols)
    options = dict(scf_options or {})
    extra_keys = dict(input_options or {})
    if _GEOMETRY_KEYS & extra_keys.keys():
        raise ValueError(
            f"input_options must not override the strain-derivative keys {sorted(_GEOMETRY_KEYS)}, "
            f"got {sorted(_GEOMETRY_KEYS & extra_keys.keys())}"
        )
    stress = np.zeros((3, 3), dtype=np.float64)
    for component in STRAIN_COMPONENTS:
        energies = []
        for sign in (1.0, -1.0):
            strained = calc_strained_geometry(cell_rows, positions, component, sign * step)
            result = run_scf_kernel(
                {
                    "cell": strained[0],
                    "atoms": {"symbols": symbols_list, "positions": strained[1]},
                    "kmesh": list(kmesh),
                    "cutoff": cutoff,
                    "xc": xc,
                    "pp_path": pp_path,
                    **extra_keys,
                },
                **options,
            )
            if not result["converged"]:
                raise ValueError(
                    f"strain component {component} at {sign * step:+.1e}: SCF did not converge "
                    f"(n_iterations={result['n_iterations']}), stress is only defined at the "
                    "self-consistent solution"
                )
            energies.append(float(result["free_energy"]))
        value = (energies[0] - energies[1]) / (2.0 * step * volume)
        stress[component] = value
        stress[component[::-1]] = value
    return 0.5 * (stress + stress.T)
