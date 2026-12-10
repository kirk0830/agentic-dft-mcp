"""应力 FD 验证 harness：``validate_stress_fd``（config-agnostic，自描述 metadata）。

**做什么**：给任意 ``run_scf`` 构型，把"解析应力是否是**那个**能量泛函的应变导数"变成一次检查——

1. **参考 SCF 只跑一次**：``nspin=1`` + ``lda_pz`` 时经 ``reference_scf`` 在 Session 原语面收敛后，
   解析应力经 :func:`adm.scf.stress_analytic.stress_state_from_reference` 从**视图**取数
   （ρ(G)/ρ(r)/ψ_nk(G)/G+k/径向表）；**自旋 / GGA** 时参考侧改由
   :func:`adm.scf.stress_run_scf.reference_scf_with_wfc` 跑冻结 oracle ``run_scf``（F-SEAM 零改），
   并在其公开注入点 ``calc_rho`` 上捕获最后一轮球内波函数，再由**同一** ``stress_state_from_reference``
   组 state（驻留环的物理范围仍是 ``nspin=1`` / ``lda_pz``，自旋/GGA 驻留是后续卡）。两条路径都
   只跑一次参考 SCF，再七项组装。这就是"力与应力共享同一份参考态直到最后一层微分才分叉"
   （``∂/∂τ = −iG`` vs ``∂/∂ε = −2q_iq_j``）的数据复用点。自旋/GGA 的 ``E_xc`` 与
   ``Σ_s∫v_xc^s·ρ_s`` 直接取参考 SCF 的 ``energy_terms["xc"]`` / ``["rho_vxc"]``（与能量项同源）。
2. **FD 侧不可共享**：每个 Voigt 分量 ``±h`` 是独立的自洽解——``cell' = cell·Fᵀ``、
   ``positions' = positions·Fᵀ``（分数坐标不动，见
   :func:`adm.scf.stress.calc_strained_geometry`）后**重跑紧 SCF** 取总能
   （``σ > 0`` 时取 Mermin 自由能），中心差分 ``σ_ij = [E(+h) − E(−h)]/(2hΩ₀)``。
   重跑 SCF 会**重枚举 G 球**，故 FD 含完整基组截断应力，解析侧固定参考球靠通量项近似——
   两者之差就是下面的容差来源。
3. 逐分量 ``max|analytic − fd|`` 与容差比对给出 pass/fail。

**容差为什么是 1e-3 Hartree/Bohr³（不是 1e-6）**：与解析式**同源**的 numpy FD（固定参考 G
集合，只仿射变形 ``G(ε)/Ω(ε)/ρ→ρ/det``）与解析应力吻合到 **2.6e-16**（golden 数据，
``tests/data/stress_total/``），C++ 侧同口径实测 ``≤1.3e-9``（BL-stress-analytic-06 记录）。
但真 SCF 的 FD 每步**重新枚举硬截断 G 球**：落在 ``|G+k|²/2 = E_cut`` 附近的分量进出基组会
让能量在 ``h`` 尺度上跳变（BL report :28-31 的工程偏差，非公式错）。解析侧的固定参考球只能用
通量项近似这部分跳变，差值与 ``E_cut`` 的收敛程度同量级。故本 harness 的 config-agnostic 缺省
容差取 ``1e-3`` Hartree/Bohr³（≈0.4 GPa）；erf 平滑截断是 v0.1.0 后的 follow-up，届时可收紧。

**本卡范围（如实记录）**：``nspin ∈ {1, 2}``（共线自旋 LSDA/PBE）+ ``xc ∈ {lda_pz, pbe}`` + NCPP，
**任意物种数**（局域/KB 非局域/NLCC 三项由驱动层逐物种调核累加，见
:mod:`adm.scf.stress_multispecies`；动能/Hartree/XC/Ewald 本就只依赖总密度或逐原子电荷）。
自旋与 GGA 的 XC 组装见 :mod:`adm.scf.stress_xc_spin`（per-channel 对角 + GGA 通量/交叉通道通量）。
**NLCC 默认关闭**：芯密度 ``ρ_c`` 没有 Session 视图（``init_rho_from_atomic`` 填的是 caller-owned
缓冲、参考 SCF 不返回它），解析侧 ⑦ 无输入，故参考 SCF 与 FD 两侧统一 ``use_nlcc=False``；
NLCC 应力式只在 golden 数据上钉死（标实验性）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from adm.scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV, run_scf
from adm.scf.input import prepare_input
from adm.scf.stress import STRAIN_COMPONENTS, calc_strained_geometry
from adm.scf.stress_analytic import (
    calc_stress_analytic,
    stress_state_from_reference,
    voigt,
)
from adm.scf.stress_run_scf import reference_scf_with_wfc
from adm.session import Session, reference_scf

from ._perturbation import cartesian_positions_angstrom

#: 中心差分默认步长（**无量纲应变**；与 ``adm.scf.stress.calc_stress`` 同口径）。
DEFAULT_STEP_STRAIN = 1e-3
#: config-agnostic 缺省容差（Hartree/Bohr³）：硬截断 G 球重枚举的壳层跳变量级（见模块文档）。
DEFAULT_TOLERANCE_HARTREE_PER_BOHR3 = 1e-3
#: 1 Hartree/Bohr³ → eV/Å³（只为可读性附带；内部一律 Hartree / Bohr）。
#: ``BOHR_PER_ANGSTROM`` 是"每 Å 的 Bohr 数"（1.8897），故 1 Bohr³ = ``(1/BOHR_PER_ANGSTROM)³`` Å³，
#: 换算须**乘** ``BOHR_PER_ANGSTROM**3``：27.2114 eV × 1.8897³ ≈ 183.63 eV/Å³。
#: 与 :data:`adm.ase.STRESS_TO_EV_PER_ANGSTROM3` 同口径（同一乘式）。
EV_PER_HARTREE_PER_BOHR3 = HARTREE_TO_EV * BOHR_PER_ANGSTROM**3
#: FD 对能量噪声敏感：默认用紧 SCF（差分把能量残差放大 ``1/2h``）。
DEFAULT_SCF_KWARGS = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}

SCHEMA_VERSION = "adm.validation.stress-finite-difference/v1"
QUANTITY = "stress"
SYMBOL = "sigma_ij = +(1/Omega) dE/deps_ij"
DEFINITION = (
    "解析应力（动能 + Hartree + XC + 局域 + KB 非局域 + Ewald 六项；NLCC 本 harness 关闭）与全 "
    "SCF 总能的应变中心差分导数比对；XC 项含自旋（per-channel 对角）与 GGA（对角 + 通量）变体；"
    "拉伸为正，非对角为矩阵元导数（ASE 半格口径）"
)
STRESS_UNITS = "hartree/bohr^3"
STRESS_DISPLAY_UNITS = "ev/angstrom^3"

#: 数据复用 sense（用户 2026-12-06）：参考态算一次，扰动态不可共享。
DATA_REUSE = {
    "reference_scf": (
        "解析应力取自**唯一一次**参考 SCF 收敛后的取数面（nspin=1 + LDA 走 Session 视图的 "
        "rho(G)/rho(r)/psi_nk(G)/q=G+k/径向表；自旋/GGA 走 run_scf 结果 + calc_rho 注入点捕获的"
        "球内波函数），harness 不重算这些量；与解析力共享同一份参考态"
    ),
    "perturbed_scf": (
        "每个应变分量的 +/- 扰动都是独立自洽解：中间量不可跨扰动共享，故 FD 代价 "
        "= 2 * 检查分量数 次 SCF（六个分量 12 次）"
    ),
    "basis_truncation": (
        "FD 扰动重枚举硬截断 G 球（含完整基组截断应力），解析侧固定参考球只用通量项近似其"
        "壳层跳变；故缺省容差 1e-3 Hartree/Bohr^3，erf 平滑截断为 v0.1.0 follow-up"
    ),
}


def _voigt_to_matrix(values):
    """Voigt 6 → 对称 ``(3, 3)``（``voigt`` 的逆；非对角两格同值）。"""
    matrix = np.zeros((3, 3))
    for value, (row, column) in zip(np.asarray(values, dtype=np.float64), STRAIN_COMPONENTS):
        matrix[row, column] = matrix[column, row] = value
    return matrix


def _json_matrix(matrix, mask=None):
    """``(3, 3)`` 浮点矩阵 → 嵌套列表（未检查分量 / NaN → ``None``）。"""
    values = np.asarray(matrix, dtype=np.float64)
    payload = []
    for row in range(values.shape[0]):
        line = []
        for column in range(values.shape[1]):
            value = float(values[row, column])
            unchecked = mask is not None and not mask[row, column]
            line.append(None if (unchecked or math.isnan(value)) else value)
        payload.append(line)
    return payload


def _resolve_components(components, available):
    """归一化"要检查哪些 Voigt 分量"；``None`` = 全部六个（完整验证）。"""
    if components is None:
        return tuple(range(len(available)))
    resolved = tuple(int(index) for index in components)
    if not resolved:
        raise ValueError("components must not be empty; pass None to check all components")
    for index in resolved:
        if not 0 <= index < len(available):
            raise ValueError(f"component index {index} outside [0, {len(available)})")
    return resolved


def _energy_residual(result):
    """SCF 最后一次迭代的能量变化（Hartree）——能量噪声底的经验估计。"""
    history = np.asarray(result.get("energy_history", []), dtype=np.float64)
    return float(abs(history[-1] - history[-2])) if history.size >= 2 else 0.0


@dataclass(frozen=True)
class StressFiniteDifferenceResult:
    """一次应力 FD 验证的自描述结果（内部 Hartree / Bohr³；metadata 附 eV/Å³ 换算）。

    ``analytic_stress`` / ``finite_difference_stress`` / ``deviation`` 是 ``(3, 3)`` 对称矩阵
    （未检查分量为 NaN）。``to_metadata()`` 是 MCP-ready 的 JSON 字典，**结果容器不承担 I/O**
    （ADR-0027 禁则 4：数值件不写文件）。
    """

    symbols: tuple
    kmesh: tuple
    pseudopotential: str | list[str]
    analytic_stress: np.ndarray
    finite_difference_stress: np.ndarray
    deviation: np.ndarray
    checked_components: tuple
    tolerance_hartree_per_bohr3: float
    step_strain: float
    energy_quantity: str
    scf_convergence: Mapping[str, Any]
    noise_floor: Mapping[str, Any]
    passed: bool
    spin_polarised: bool = False
    xc_functional: str = "lda_pz"
    handles: Mapping[str, Any] = field(default_factory=dict)

    @property
    def pressure_analytic_hartree_per_bohr3(self):
        """静水压 ``P = −Tr(σ)/3``（解析侧；Hartree/Bohr³）。"""
        return float(-np.trace(self.analytic_stress) / 3.0)

    def _checked_mask(self):
        mask = np.zeros((3, 3), dtype=bool)
        for index in self.checked_components:
            row, column = STRAIN_COMPONENTS[index]
            mask[row, column] = mask[column, row] = True
        return mask

    @property
    def max_abs_deviation_hartree_per_bohr3(self):
        """已检查分量的最大绝对偏差（Hartree/Bohr³）；无检查分量时为 NaN。"""
        masked = np.where(self._checked_mask(), self.deviation, np.nan)
        return float(np.nanmax(masked)) if np.any(np.isfinite(masked)) else float("nan")

    def voigt(self, name="analytic"):
        """``"analytic"`` / ``"finite_difference"`` / ``"deviation"`` 的 Voigt 6。"""
        return voigt(getattr(self, f"{name}_stress"))

    def to_metadata(self):
        """自描述物理 metadata（JSON 可序列化；``json.dumps`` 直接可用，MCP-ready）。"""
        mask = self._checked_mask()
        deviation = self.max_abs_deviation_hartree_per_bohr3
        return {
            "schema_version": SCHEMA_VERSION,
            "quantity": QUANTITY,
            "symbol": SYMBOL,
            "definition": DEFINITION,
            "units": {
                "stress": STRESS_UNITS,
                "stress_secondary": STRESS_DISPLAY_UNITS,
            },
            "system": {
                "symbols": list(self.symbols),
                "kmesh": list(self.kmesh),
                "pseudopotential": self.pseudopotential,
                "spin_polarised": bool(self.spin_polarised),
                "xc_functional": self.xc_functional,
                "nlcc_included": False,
            },
            "values": {
                "voigt_order": [list(component) for component in STRAIN_COMPONENTS],
                "analytic_stress": _json_matrix(self.analytic_stress),
                "finite_difference_stress": _json_matrix(self.finite_difference_stress, mask),
                "abs_deviation": _json_matrix(self.deviation, mask),
                "pressure_analytic": {
                    "hartree_per_bohr3": self.pressure_analytic_hartree_per_bohr3,
                    "ev_per_angstrom3": (
                        self.pressure_analytic_hartree_per_bohr3 * EV_PER_HARTREE_PER_BOHR3
                    ),
                },
                "max_abs_deviation": {
                    "hartree_per_bohr3": None if math.isnan(deviation) else deviation,
                    "ev_per_angstrom3": (
                        None if math.isnan(deviation) else deviation * EV_PER_HARTREE_PER_BOHR3
                    ),
                },
            },
            "verification": {
                "method": "central finite difference of the total SCF energy w.r.t. strain",
                "energy_quantity": self.energy_quantity,
                "step_strain": float(self.step_strain),
                "tolerance": {
                    "hartree_per_bohr3": float(self.tolerance_hartree_per_bohr3),
                    "ev_per_angstrom3": (
                        float(self.tolerance_hartree_per_bohr3) * EV_PER_HARTREE_PER_BOHR3
                    ),
                },
                "checked_components": [
                    {"voigt_index": int(index), "tensor": list(STRAIN_COMPONENTS[index])}
                    for index in self.checked_components
                ],
                "scf_runs": len(self.scf_convergence.get("n_iterations", [])),
                "noise_floor": dict(self.noise_floor),
                "scf_convergence": dict(self.scf_convergence),
                "passed": bool(self.passed),
            },
            "affordances": _build_affordances(self.passed),
            "data_reuse": dict(DATA_REUSE),
            "handles": dict(self.handles),
        }


def _build_affordances(passed):
    """把"拿到这份验证结果能做什么"显式回传（ADR-0021 §2b 可供性）。"""
    if passed:
        verdict = {
            "action": "use_analytic_stress",
            "rationale": (
                "解析应力与全 SCF 能量应变导数在给定容差内一致：可用于变胞弛豫 / 状态方程 / "
                "作为 C++ 应力内核的参考值"
            ),
        }
    else:
        verdict = {
            "action": "do_not_trust_analytic_stress",
            "rationale": (
                "解析应力与能量应变导数不一致：先看 values.abs_deviation 的逐分量分布（整列偏移 "
                "⇒ 漏项或符号错；只对角偏移 ⇒ 体变项/归一化口径错），不要用它驱动变胞"
            ),
        }
    return [
        verdict,
        {
            "action": "inspect_per_component_deviation",
            "rationale": (
                "abs_deviation[i][j] 指出哪个应变分量不一致；全对角同号偏移对应 -δE/Ω 类项，"
                "只有非对角偏移对应剪切通量项"
            ),
        },
        {
            "action": "tighten_cutoff_before_tightening_tolerance",
            "rationale": (
                "偏差若接近 hard-truncation 壳层跳变量级（1e-3 Hartree/Bohr^3），提高 cutoff 会"
                "让它变小；提高 cutoff 后仍不变才是解析实现问题"
            ),
        },
        {
            "action": "tune_step_and_scf",
            "rationale": (
                "应变步长过大引入高阶项截断误差、过小被能量残差淹没；scf_convergence 记录本次的 "
                "tol_drho / tol_energy，可据此重跑（FD 把能量残差放大 1/(2h)）"
            ),
        },
    ]


def _scf_convergence(options, converged, iterations, nspin, xc):
    """验证参数里的 SCF 口径（agent 可据此判断"收敛是否足够"并重跑）。"""
    return {
        "tol_drho": float(options["tol_drho"]),
        "tol_energy": float(options["tol_energy"]),
        "max_iter": int(options["max_iter"]),
        "nspin": int(nspin),
        "xc": str(xc),
        "use_nlcc": bool(options.get("use_nlcc", False)),
        "converged": bool(converged),
        "n_iterations": iterations,
    }


def _noise_floor(energy_residual, step, volume_bohr3):
    """能量残差 → 应力噪声底（``1/(2hΩ)`` 放大），并说明与截断的关系。"""
    stress_noise = energy_residual / (2.0 * step * volume_bohr3)
    return {
        "method": "last SCF energy change of each run, amplified by 1/(2*step*volume)",
        "energy_hartree": float(energy_residual),
        "stress_hartree_per_bohr3": float(stress_noise),
        "interpretation": (
            "这是**自洽残余**噪声底。硬截断 G 球重枚举的壳层跳变是另一个（通常更大）来源："
            "偏差异量级地高于本噪声底时，先提高 cutoff 再判定解析实现是否有问题"
        ),
    }


def _sample_component(config, geometry, index, step, options, energy_key):
    """单个 Voigt 分量的中心差分应力（Hartree/Bohr³）+ 两次 SCF 的收敛/噪声摘要。"""
    cell, positions = geometry
    total = []
    iterations = []
    residual = 0.0
    converged = True
    for sign in (+1.0, -1.0):
        strained_cell, strained_positions = calc_strained_geometry(
            cell, positions, STRAIN_COMPONENTS[index], sign * step
        )
        result = run_scf(
            {
                **config,
                "cell": strained_cell,
                "atoms": {
                    **config["atoms"],
                    "positions": strained_positions,
                    "fractional": False,
                },
            },
            **options,
        )
        total.append(float(result[energy_key]))
        iterations.append(int(result["n_iterations"]))
        residual = max(residual, _energy_residual(result))
        converged = converged and bool(result["converged"])
    volume = float(abs(np.linalg.det(np.asarray(cell, dtype=np.float64)))) * BOHR_PER_ANGSTROM**3
    value = (total[0] - total[1]) / (2.0 * step * volume)
    return float(value), {"converged": converged, "n_iterations": iterations,
                          "energy_residual": residual}


def _pp_names(pp_path, symbols):
    """``pp_path`` 多态 → 赝势文件名（与 ``validate_forces_fd`` 同一口径）。"""
    if isinstance(pp_path, (str, PathLike)):
        return Path(str(pp_path)).name
    if isinstance(pp_path, Mapping):
        return [Path(str(pp_path[symbol])).name for symbol in dict.fromkeys(symbols)]
    return [Path(str(path)).name for path in pp_path]


def validate_stress_fd(
    config: Mapping[str, Any],
    *,
    step_strain: float = DEFAULT_STEP_STRAIN,
    tolerance_hartree_per_bohr3: float | None = None,
    scf_kwargs: Mapping[str, Any] | None = None,
    components: Sequence[int] | None = None,
) -> StressFiniteDifferenceResult:
    """验证解析应力与该构型总能的应变中心差分是否一致（Hartree / Bohr³，拉伸为正）。

    Args
        config: ``run_scf`` 的输入 dict（Å 输入契约见 :mod:`adm.scf.input`：
            ``cell`` / ``atoms`` / ``kmesh`` / ``cutoff`` / ``xc`` / ``pp_path`` /
            ``nspin``（可选，缺省 1））。不焊死体系；输入不被修改。范围 = 解析应力的范围
            （``nspin ∈ {1, 2}`` / ``xc ∈ {lda_pz, pbe}`` / NCPP，**任意物种数**）。
        step_strain: 中心差分步长（**无量纲**应变），默认 ``1e-3``；非对角按半格对称展开
            （``ε_ij = ε_ji = h/2``），与 :func:`adm.scf.stress.calc_stress` 同口径。
        tolerance_hartree_per_bohr3: pass/fail 容差（Hartree/Bohr³）；``None`` = 缺省 ``1e-3``
            （硬截断壳层跳变量级，见模块文档）。
        scf_kwargs: 透传给 SCF 的关键字（合并到默认紧 SCF 之上）。``use_nlcc`` 必须是 ``False``
            （解析侧没有芯密度视图，两侧必须同一口径）；``smearing_sigma`` 决定取总能还是
            Mermin 自由能（自旋直接给 ``nspin=2`` 时通常配 ``smearing_sigma`` + ``smearing_method``，
            否则固定占据可能不自洽）；``use_symmetry`` 必须为 ``False``（自旋/GGA 分支按全 MP 网格
            的 k 序捕获波函数）。
        components: 要检查的 Voigt 下标序列（``0..5`` = ``xx/yy/zz/yz/xz/xy``）；``None`` =
            全部六个（12 次 SCF）。大体系可只探对角分量以省 SCF 次数（未检查分量为 NaN）。

    Returns
        :class:`StressFiniteDifferenceResult`：``analytic_stress`` /
        ``finite_difference_stress`` / ``deviation``（未检查分量 NaN）+ ``passed`` + 压力 /
        噪声底 / SCF 收敛 + ``to_metadata()``（JSON-ready）。

    Raises
        ValueError: 步长 / 容差非正，或 ``components`` 为空 / 越界；``use_symmetry=True``。
        NotImplementedError: ``scf_kwargs`` 要求 ``use_nlcc=True``（解析侧无芯密度视图）。
    """
    step = float(step_strain)
    if step <= 0.0:
        raise ValueError(f"step_strain must be positive, got {step}")
    tolerance = (
        DEFAULT_TOLERANCE_HARTREE_PER_BOHR3
        if tolerance_hartree_per_bohr3 is None
        else float(tolerance_hartree_per_bohr3)
    )
    if tolerance <= 0.0:
        raise ValueError(f"tolerance_hartree_per_bohr3 must be positive, got {tolerance}")
    options = {**DEFAULT_SCF_KWARGS, "use_nlcc": False, **dict(scf_kwargs or {})}
    if options["use_nlcc"]:
        raise NotImplementedError(
            "validate_stress_fd 只支持 use_nlcc=False：芯密度 rho_core 没有 Session 视图，"
            "解析侧 NLCC 项无输入（该式仅在 golden 数据上钉死，标实验性）"
        )
    energy_key = "free_energy" if float(options.get("smearing_sigma", 0.0)) > 0.0 else "energy"
    checked = _resolve_components(components, STRAIN_COMPONENTS)
    cell_angstrom = np.asarray(config["cell"], dtype=np.float64)
    positions_angstrom = cartesian_positions_angstrom(config)
    volume_bohr3 = float(abs(np.linalg.det(cell_angstrom))) * BOHR_PER_ANGSTROM**3
    nspin = int(config.get("nspin", 1))
    xc = str(config.get("xc", "lda_pz"))

    # 解析侧：参考 SCF 只跑一次（与力共享同一份参考态）。
    if nspin == 1 and xc == "lda_pz":
        # 驻留视图路径（nspin=1 + LDA，逐位不变）：Session + reference_scf。
        session = Session()
        try:
            reference = reference_scf(session, prepare_input(config), **options)
            state = stress_state_from_reference(session, reference, use_nlcc=False)
            analytic = calc_stress_analytic(state).total
        finally:
            session.clean()
        reference_driver = "adm.session.reference_scf"
    else:
        # 自旋 / GGA：驻留环（reference_scf）仍限 nspin=1 / lda_pz，改由冻结 oracle run_scf +
        # calc_rho 注入点捕获的球内波函数组 state。此处 ``session`` 传 None：该分支的取数面
        # 全在 reference 上（波函数/逐通道密度/全网格 G 由 result 提供），不读驻留视图。
        reference, _ = reference_scf_with_wfc(config, **options)
        state = stress_state_from_reference(None, reference, use_nlcc=False)
        analytic = calc_stress_analytic(state).total
        reference_driver = "adm.scf.run_scf"

    finite_difference = np.full((3, 3), np.nan)
    converged = bool(reference["converged"])
    energy_residual = _energy_residual(reference)
    iterations = [int(reference["n_iterations"])]
    for index in checked:
        value, summary = _sample_component(
            config, (cell_angstrom, positions_angstrom), index, step, options, energy_key
        )
        row, column = STRAIN_COMPONENTS[index]
        finite_difference[row, column] = finite_difference[column, row] = value
        converged = converged and summary["converged"]
        energy_residual = max(energy_residual, summary["energy_residual"])
        iterations.extend(summary["n_iterations"])

    deviation = np.abs(analytic - finite_difference)
    mask = np.zeros((3, 3), dtype=bool)
    for index in checked:
        row, column = STRAIN_COMPONENTS[index]
        mask[row, column] = mask[column, row] = True
    worst = float(np.nanmax(np.where(mask, deviation, np.nan)))
    symbols = tuple(str(symbol) for symbol in config["atoms"]["symbols"])
    pp_names = _pp_names(config["pp_path"], symbols)
    return StressFiniteDifferenceResult(
        symbols=symbols,
        kmesh=tuple(int(value) for value in np.asarray(config["kmesh"]).reshape(-1)),
        pseudopotential=pp_names,
        analytic_stress=analytic,
        finite_difference_stress=finite_difference,
        deviation=deviation,
        checked_components=checked,
        tolerance_hartree_per_bohr3=tolerance,
        step_strain=step,
        energy_quantity=energy_key,
        scf_convergence=_scf_convergence(options, converged, iterations, nspin, xc),
        noise_floor=_noise_floor(energy_residual, step, volume_bohr3),
        passed=bool(converged and worst <= tolerance),
        spin_polarised=bool(nspin == 2),
        xc_functional=xc,
        handles={
            "scf_driver": "adm.scf.run_scf",
            "stress_kernel": "adm.scf.stress_analytic.calc_stress_analytic",
            "pseudopotential": pp_names,
            "reference_energy_hartree": float(reference[energy_key]),
            "reference_scf": reference_driver,
        },
    )
