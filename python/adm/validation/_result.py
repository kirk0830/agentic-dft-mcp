"""力 FD 验证的结果容器 + **自描述物理 metadata** schema（ADR-0021 §2b 首个实例化）。

容器的唯一职责是"把一次验证回传成自包含的物理记录"：物理语义（quantity / 符号 / 定义）、
单位（RULES §5：内部 Hartree / Bohr，附 eV/Å 换算）、数值（解析力 / FD 力 / 逐分量偏差 /
pass-fail）、验证参数（步长 / 容差 / 噪声底 / SCF 收敛 / k 网格 / 对称）与 affordances
（agent 据 "pass 与否 + 每分量偏差 + 噪声底" 决定下一步）。**禁止裸数组无元数据**。

schema 版本 ``adm.validation.force-finite-difference/v1`` 是**最小可用实例**：字段命名留出
FP-01 泛化空间（``quantity`` 可直接换成 ``stress``，``values`` 段按物理量伸缩），不焊死具体体系。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from adm.scf.input import BOHR_PER_ANGSTROM, HARTREE_TO_EV

#: 1 Hartree/Bohr = 27.2114 eV / (1/1.8897 Å) —— 只为可读性附带的换算，内部一律 Hartree / Bohr。
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM

SCHEMA_VERSION = "adm.validation.force-finite-difference/v1"
QUANTITY = "force"
SYMBOL = "F_a = -dE/dR_a"
DEFINITION = (
    "Hellmann-Feynman 解析力（局域 + KB 非局域 + Ewald + NLCC 四项之和）与全 SCF 总能的"
    "中心差分导数比对；平面波基随晶胞不随原子，故无 Pulay 项"
)
FORCE_UNITS = "hartree/bohr"
FORCE_DISPLAY_UNITS = "ev/angstrom"
ENERGY_UNITS = "hartree"

#: 数据复用 sense（用户 2026-12-06）：力/应力共享参考 SCF 中间量，扰动态不可共享。
DATA_REUSE = {
    "reference_scf": (
        "解析力取自**唯一一次**参考 run 收敛后的中间量（rho(G)/S(G)/径向表/q=G+k/Y_lm/"
        "vkb/becp/v_xc/psi/f/eps），harness 不重算这些量"
    ),
    "perturbed_scf": (
        "每个 (原子, 方向) 的 +/- 扰动都是独立自洽解：中间量不可跨扰动共享，故 FD 代价 "
        "= 1 + 2 * 检查分量数 次 SCF"
    ),
    "force_stress_sharing": (
        "力与应力的导数共享到最后一层微分之前（d/dtau 的 -iG 与 d/deps 的 -2qiqj 才分叉）；"
        "Phase 2 的 validate_stress_fd 可在同一份参考 SCF 状态上取解析应力，不重复 SCF"
    ),
}


def _finite_float(value):
    """JSON 友好的浮点：NaN → None（未检查的分量在 metadata 里显式是"无值"而非 0）。"""
    number = float(value)
    return None if math.isnan(number) else number


def _json_matrix(array):
    """``(natom, 3)`` 浮点矩阵 → 嵌套列表（NaN → None）。"""
    return [[_finite_float(value) for value in row] for row in np.asarray(array, dtype=np.float64)]


def _array_payload(array, units):
    """带单位的数组 payload（数值 + 单位 + 形状自描述，agent 无需外部状态即可解释）。"""
    values = np.asarray(array, dtype=np.float64)
    return {"units": units, "shape": list(values.shape), "data": _json_matrix(values)}


def _build_affordances(passed, symmetry_enabled):
    """把"拿到这份验证结果能做什么"显式回传（ADR-0021 §2b 可供性）。

    affordances 是**物理工作流知识**（不是硬编码 SCF 流程）：pass 时解析力可用于几何优化 /
    AIMD；fail 时下一步是定位是哪个分量的偏差、是收敛不足 / 步长不当 / 解析项缺失。
    """
    if passed:
        verdict = {
            "action": "use_analytic_forces",
            "rationale": (
                "解析力与全 SCF 能量导数在给定容差内一致：可用于结构弛豫步、AIMD 积分或作为"
                "C++ 力内核的参考值"
            ),
        }
    else:
        verdict = {
            "action": "do_not_trust_analytic_forces",
            "rationale": (
                "解析力与能量导数不一致：先看 values.abs_deviation 的逐分量分布（整列偏移 ⇒ "
                "漏了某个力项；单点噪声 ⇒ 收敛/步长问题），不要用它驱动动力学"
            ),
        }
    affordances = [
        verdict,
        {
            "action": "inspect_per_component_deviation",
            "rationale": (
                "abs_deviation[a, x] 指出哪些原子/方向不一致；系统性偏移对应漏项或符号错误，"
                "随机散布对应有限差分噪声"
            ),
        },
        {
            "action": "compare_with_noise_floor",
            "rationale": (
                "verification.noise_floor 给出 SCF 残余能量放大到力的估计：偏差远高于它才是实现"
                "问题，落在同一量级则先收紧 SCF / 调整步长"
            ),
        },
        {
            "action": "tune_step_and_scf",
            "rationale": (
                "步长过大引入高阶项截断误差、过小被舍入噪声淹没；scf_convergence 记录本次所用的"
                "tol_drho / tol_energy，可据此重跑"
            ),
        },
        {
            "action": "validate_stress_fd",
            "rationale": (
                "应力验证接口已预留（Phase 2，当前 raise NotImplementedError）；力与应力共享参考"
                "SCF 的中间量，届时同一份 reference 状态可复用（见 data_reuse）"
            ),
        },
    ]
    if symmetry_enabled:
        affordances.append(
            {
                "action": "account_for_symmetry_projection",
                "rationale": (
                    "use_symmetry=True（默认）时解析力已投到空间群不变子空间，而 FD 是未投影的"
                    "完整能量导数，两者可在投影误差内不同；严格验证请显式传 use_symmetry=False "
                    "或放宽容差"
                ),
            }
        )
    return affordances


@dataclass(frozen=True)
class ForceFiniteDifferenceResult:
    """一次力 FD 验证的自描述结果（内部数值 Hartree / Bohr；metadata 附 eV/Å 换算）。

    数组一律 ``(natom, 3)``：``analytic_force`` / ``finite_difference_force`` / ``deviation``
    （未检查分量为 NaN）。``to_metadata()`` 是 MCP-ready 的 JSON 字典，**结果容器本身不承担
    I/O**（ADR-0027 禁则 4：数值件不写文件）。
    """

    symbols: tuple
    kmesh: tuple
    symmetry_enabled: bool
    pseudopotential: str | list[str]
    analytic_force: np.ndarray
    finite_difference_force: np.ndarray
    deviation: np.ndarray
    checked_components: tuple
    tolerance_hartree_per_bohr: float
    step_angstrom: float
    energy_quantity: str
    scf_convergence: Mapping[str, Any]
    noise_floor: Mapping[str, Any]
    passed: bool
    handles: Mapping[str, Any] = field(default_factory=dict)

    @property
    def natom(self):
        return int(self.analytic_force.shape[0])

    @property
    def max_abs_deviation_hartree_per_bohr(self):
        """所有已检查分量的最大绝对偏差（Hartree / Bohr）；无检查分量时为 NaN。"""
        return float(np.nanmax(self.deviation)) if self.deviation.size else float("nan")

    @property
    def max_abs_deviation_ev_per_angstrom(self):
        return self.max_abs_deviation_hartree_per_bohr * EV_PER_HARTREE_BOHR

    def to_metadata(self):
        """自描述物理 metadata（JSON 可序列化；``json.dumps`` 直接可用，MCP-ready）。"""
        return {
            "schema_version": SCHEMA_VERSION,
            "quantity": QUANTITY,
            "symbol": SYMBOL,
            "definition": DEFINITION,
            "units": {
                "force": FORCE_UNITS,
                "force_secondary": FORCE_DISPLAY_UNITS,
                "energy": ENERGY_UNITS,
            },
            "system": {
                "symbols": list(self.symbols),
                "natom": self.natom,
                "kmesh": list(self.kmesh),
                "symmetry_enabled": bool(self.symmetry_enabled),
                "pseudopotential": self.pseudopotential,
            },
            "values": {
                "analytic_force": _array_payload(self.analytic_force, FORCE_UNITS),
                "finite_difference_force": _array_payload(
                    self.finite_difference_force, FORCE_UNITS
                ),
                "abs_deviation": _array_payload(self.deviation, FORCE_UNITS),
                "max_abs_deviation": {
                    "hartree_per_bohr": _finite_float(
                        self.max_abs_deviation_hartree_per_bohr
                    ),
                    "ev_per_angstrom": _finite_float(
                        self.max_abs_deviation_ev_per_angstrom
                    ),
                },
            },
            "verification": {
                "method": "central finite difference of the total SCF energy",
                "energy_quantity": self.energy_quantity,
                "step_angstrom": float(self.step_angstrom),
                "step_bohr": float(self.step_angstrom * BOHR_PER_ANGSTROM),
                "tolerance": {
                    "hartree_per_bohr": float(self.tolerance_hartree_per_bohr),
                    "ev_per_angstrom": float(
                        self.tolerance_hartree_per_bohr * EV_PER_HARTREE_BOHR
                    ),
                },
                "checked_components": [list(component) for component in self.checked_components],
                "scf_runs": len(self.scf_convergence.get("n_iterations", [])),
                "noise_floor": dict(self.noise_floor),
                "scf_convergence": dict(self.scf_convergence),
                "passed": bool(self.passed),
            },
            "affordances": _build_affordances(self.passed, self.symmetry_enabled),
            "data_reuse": dict(DATA_REUSE),
            "handles": dict(self.handles),
        }
