"""wave-13/24d：Ewald 截断接口契约回归——**位移几何**下 caller alpha 必须对齐能量侧（ADR-0030 A2）。

**为什么需要这个文件**：既有全部参照都在对称平衡几何（Si 金刚石理想位）上比力，而力在那里按点群
对称恒为 ~1e-16 ⇒ **任何 alpha 约定错误都不可见**（盲区由来）。本文件把第二原子沿 x 平移 0.05 Å
（与 ``test_fd_harness.diamond_config`` / RSI demo ③ 同一口径），令 KB + Ewald 力项非零（|F| ~2.8e-2
Ha/Bohr），才有信号照出「caller 侧把 NCPP 的 4× 又乘了一次」的双重套用缺陷：错误约定下
caller alpha = 2.9，而 C++ 力核仍按 ``g_max=√(2·cutoff_rho)=8`` 截断 ⇒ 落进 (2.9, 8) 坏对，
Ewald 力带 **2.0187e-3** Ha/Bohr 截断误差。

**被测契约（ADR-0030 A2.3.2）**：caller 侧 alpha = ``_select_alpha(ΣZ, √(2·cutoff_ρ))``，与
``adm.scf.ewald`` 能量侧 ``g_max=√(2·cutoff_ρ)`` 同一参数对；Si 体系 ⇒ **(α, g_max) = (0.8, 8)**。
NCPP 的 4×（密度截断 = 4·波函数截断）**只在输入制备层施加一次**（``4·cutoff_hartree``），下游
convention-agnostic。

**判据为什么是"差分之差"**：``session.forces`` 返回**总** Hellmann-Feynman 力（局域 + 非局域 +
Ewald + NLCC），而能量侧自洽核 ``calc_force_ewald`` 只给 Ewald 分项——两者绝对值不可直接比。
但 Ewald 之外的分项与 ``alpha`` 无关（同一收敛态上逐位相同），故两条轨各自的 Ewald 分项对
「坏对 2.9 ⟷ 约定对 0.8」的**差分**可直接逐分量对拍。这同时是一条**回归哨兵**：若有人把
caller alpha 改回 2.9，生产力的差分塌成 0 而能量侧仍是 2.0187e-3 ⇒ 立刻红。

**容差定档（ADR-0050 A1.7②：实测 → 选定 → 裕度）**：本机 abk-gpu 实测差分残差
**5.372806e-16** Ha/Bohr（threads 与 mpi 各一次；C++ 力核 vs numpy 力核同一参数对，仅求和序异）；
跨轨（gpu/threads 两次独立 SCF）**4.783449e-15**、mpi/threads **5.119700e-15**。故选定
``CONVENTION_TOL = 1e-12``：对差分残差裕度 **~1.9e3×**、对跨轨差裕度 **~2.1e2×**（均 ≫3×），
同时比坏对信号 2.0187e-3 小 9 个数量级 ⇒ 不掩盖任何约定错。

mpi 腿不在本文件（卡 §4 标"可选"）：本目录随 ``tools/run_python_tests.sh`` 的并行阶段一起跑，
在测试里 spawn compute server 会破坏 runner 的「subprocess 目录串行」分层；mpi 轨的位移几何力
已由 ``test_mcp/test_mcp_server_fd_self_correct.py`` 的三轨参数化覆盖。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 test_session/conftest.py 的数值契约说明)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_scf",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm import _core  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.scf.ewald import _select_alpha  # noqa: E402  (能量侧分裂参数规则，唯一来源)
from adm.scf.forces import calc_force_ewald  # noqa: E402  (能量侧自洽的 Ewald 力核)
from adm.scf.input import prepare_input  # noqa: E402
from adm.session import Session, reference_scf  # noqa: E402
from adm.session._reference import _angular_by_species  # noqa: E402
from test_scf.conftest import SI_LATTICE_ANGSTROM, diamond_cell, si_input  # noqa: E402

#: 第二原子沿 x 的位移（Å）：与 FD demo / harness 同一口径，令力非零（对称位力恒 ~1e-16）。
DISPLACEMENT_ANGSTROM = 0.05
#: 紧 SCF（与 FD demo 同一收敛数字：差分/力比较前提是收敛态）。
TIGHT = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 旧坏对的 alpha（caller 侧双重套用 NCPP 4× 的结果）：本文件只把它当**反例**，不是修向
#: （ADR-0030 A2.3 已定修向 = 对齐能量侧 0.8，弃反向）。
ALPHA_LEGACY = 2.9
#: MCP ``forces`` tool 缺省 alpha（``_tools_kernel.py:366``）：0.0 = **自动哨兵**，非物理分裂参数。
#: threads/mpi 的 C++ 力核按 ``!(splitting > 0.0)`` 自动选规则值（Si ⇒ 0.8）；gpu 须同语义
#: （ADR-0030 A2.6 缺省跨轨一致合法）。
DEFAULT_ALPHA_SENTINEL = 0.0
#: 机器精度门（Hartree/Bohr）：实测差分残差 5.372806e-16 / 跨轨差 5.119700e-15 → 选定 1e-12
#: → 裕度 ~1.9e3× / ~2.1e2×（见模块 docstring 定档）。
CONVENTION_TOL = 1e-12
#: 哨兵地板（Hartree/Bohr）：坏对与约定对的力差实测 2.0187e-3，地板取 1e-6 ⇒ 裕度 ~2e3×；
#: 若力差跌到地板以下，说明本用例已退化成恒真（对称几何 / 位移丢失 / alpha 未进力核）。
LEGACY_GAP_FLOOR = 1e-6


def _displaced_prepared() -> dict:
    """Si Γ-only 归一化 config（Bohr/Hartree），第二原子沿 x 平移 ``DISPLACEMENT_ANGSTROM``。"""
    raw = si_input()
    cell = diamond_cell(float(SI_LATTICE_ANGSTROM))
    positions = np.asarray([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64) @ cell
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    raw["atoms"] = {
        "symbols": ["Si", "Si"],
        "positions": positions.tolist(),
        "fractional": False,
    }
    return prepare_input(raw)


def _species_and_charges(config: dict) -> tuple[list[dict], np.ndarray]:
    """逐物种 UPF 记录 + 逐原子价电荷（单物种 Si ⇒ 全原子同 Z）。"""
    species = [read_upf(path) for path in config["pp_paths"]]
    charges = [
        float(species[int(index)]["header"]["z_valence"]) for index in config["species_index"]
    ]
    return species, np.asarray(charges, dtype=np.float64)


def _energy_side_alpha(config: dict, charges: np.ndarray) -> tuple[float, float]:
    """能量侧同一参数对 ``(α, cutoff_ρ)``：NCPP 4× 只在输入制备层施加一次（``4·cutoff_hartree``）。"""
    cutoff_rho = 4.0 * float(config["cutoff_hartree"])
    return float(_select_alpha(float(charges.sum()), np.sqrt(2.0 * cutoff_rho))), cutoff_rho


def _force_arguments(config: dict, result: dict) -> tuple:
    """``session.forces`` 的备料（单物种 Si、Γ-only ⇒ 逐 k 占据只有一组）。"""
    species, _charges = _species_and_charges(config)
    presence = np.array(
        [1 if pseudopotential["nlcc"] is not None else 0 for pseudopotential in species],
        dtype=np.uint8,
    )
    return (
        np.asarray(config["species_index"], dtype=np.int32),
        _angular_by_species(species),
        presence,
        [np.asarray(result["occupation"], dtype=np.float64)],
        np.asarray(result["kpoints"]["weights"], dtype=np.float64),
    )


def _forces(session: Session, arguments: tuple, alpha: float) -> np.ndarray:
    """调一次 ``session.forces``（``alpha`` 显式给，非 ``None``）。"""
    status, forces = session.forces(*arguments, float(alpha))
    assert status == _core.binding.ForcesStatus.OK, f"session.forces 失败：{status}"
    return np.asarray(forces, dtype=np.float64)


@pytest.fixture(scope="module")
def displaced() -> dict:
    """位移几何上跑**一次** threads 参考 SCF（生产路径）；返回力与后续比较所需的备料。"""
    config = _displaced_prepared()
    species, charges = _species_and_charges(config)
    alpha, cutoff_rho = _energy_side_alpha(config, charges)
    session = Session()
    try:
        result = reference_scf(session, dict(config), **TIGHT)
        assert result["converged"] is True, "位移几何 SCF 未收敛：力比较前提不成立"
        arguments = _force_arguments(config, result)
        # 同一收敛态上再调三次：约定对（应逐位复现生产力）、旧坏对（C++ 不校验 caller alpha）、
        # 缺省哨兵（C++ 自动选规则值，A2.6；gpu 腿另起独立 session 对拍）。
        convention = _forces(session, arguments, alpha)
        legacy = _forces(session, arguments, ALPHA_LEGACY)
        sentinel = _forces(session, arguments, DEFAULT_ALPHA_SENTINEL)
    finally:
        session.clean()
    return {
        "config": config,
        "arguments": arguments,
        "alpha": alpha,
        "cutoff_rho": cutoff_rho,
        "charges": charges,
        "positions": np.asarray(config["atom_positions"], dtype=np.float64),
        "production": np.asarray(result["forces"], dtype=np.float64),
        "convention": convention,
        "legacy": legacy,
        "sentinel": sentinel,
    }


def test_threads_forces_follow_energy_side_alpha_convention(displaced: dict) -> None:
    """threads 轨：生产力 = 能量侧 (0.8, 8) 的力（逐位），Ewald 分项差分机器精度重合。"""
    cell = np.asarray(displaced["config"]["cell"], dtype=np.float64)
    positions, charges = displaced["positions"], displaced["charges"]
    cutoff_rho, alpha = displaced["cutoff_rho"], displaced["alpha"]
    ewald_convention = calc_force_ewald(cell, positions, charges, cutoff_rho, alpha)
    ewald_legacy = calc_force_ewald(cell, positions, charges, cutoff_rho, ALPHA_LEGACY)
    residual = float(
        np.abs(
            (displaced["production"] - displaced["legacy"])
            - (ewald_convention - ewald_legacy)
        ).max()
    )
    print(f"[threads] alpha={alpha:.16g} cutoff_rho={cutoff_rho} 差分残差={residual:.3e}")
    assert np.array_equal(displaced["production"], displaced["convention"]), (
        "生产 alpha 与能量侧规则 _select_alpha(ΣZ, √(2·cutoff_ρ)) 不一致"
    )
    assert residual <= CONVENTION_TOL, (
        f"[threads] Ewald 分项差分残差 {residual:.3e} > {CONVENTION_TOL:.1e}"
        f"（alpha={alpha}，cutoff_rho={cutoff_rho}）"
    )


def test_legacy_alpha_pair_is_distinguishable(displaced: dict) -> None:
    """哨兵：坏对 (2.9, g_max=8) 与约定对 (0.8, 8) 的力差 ≫ 门（证明本用例真能抓双重套 4×）。"""
    gap = float(np.abs(displaced["production"] - displaced["legacy"]).max())
    print(f"[threads] 坏对 vs 约定对 max|ΔF|={gap:.3e}（地板 {LEGACY_GAP_FLOOR:.0e}）")
    assert gap >= LEGACY_GAP_FLOOR, (
        f"坏对与约定对的力差仅 {gap:.3e} < {LEGACY_GAP_FLOOR:.0e}"
        "：用例已退化成恒真（对称几何？位移丢失？alpha 未进力核？）"
    )


def test_gpu_forces_match_threads_and_reject_legacy_alpha(displaced: dict) -> None:
    """gpu 腿：同位移几何的生产力与 threads 重合，且旧坏 alpha 被校验拒绝（不静默混用）。"""
    from gpu_cases import gpu_unavailable_reason

    reason = gpu_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)
    session = Session(backend="gpu", n_threads=1)
    try:
        result = reference_scf(session, dict(displaced["config"]), **TIGHT)
        assert result["converged"] is True, "gpu 轨 SCF 未收敛"
        convention = _forces(session, displaced["arguments"], displaced["alpha"])
        with pytest.raises(ValueError):
            session.forces(*displaced["arguments"], ALPHA_LEGACY)
    finally:
        session.clean()
    gpu_forces = np.asarray(result["forces"], dtype=np.float64)
    difference = float(np.abs(gpu_forces - displaced["production"]).max())
    print(f"[gpu vs threads] max|ΔF|={difference:.3e}")
    assert np.array_equal(gpu_forces, convention), "gpu 生产 alpha 与能量侧规则不一致"
    assert difference <= CONVENTION_TOL, (
        f"[gpu] 对 threads 的力差 {difference:.3e} > {CONVENTION_TOL:.1e}"
    )


def test_default_alpha_sentinel_threads_matches_explicit(displaced: dict) -> None:
    """缺省 0.0 = 自动哨兵，跨轨一致合法（A2.6）：threads 腿与显式约定 0.8 逐位相同。"""
    assert np.array_equal(displaced["sentinel"], displaced["convention"]), (
        "[threads] MCP 缺省 alpha=0.0 未触发 C++ 自动选（应与显式约定 alpha 逐位相同）"
    )


def test_default_alpha_sentinel_gpu_matches_explicit(displaced: dict) -> None:
    """缺省 0.0 = 自动哨兵，跨轨一致合法（A2.6）：gpu 腿与显式约定 0.8 逐位相同。"""
    from gpu_cases import gpu_unavailable_reason

    reason = gpu_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)
    session = Session(backend="gpu", n_threads=1)
    try:
        result = reference_scf(session, dict(displaced["config"]), **TIGHT)
        assert result["converged"] is True, "gpu 轨 SCF 未收敛"
        convention = _forces(session, displaced["arguments"], displaced["alpha"])
        sentinel = _forces(session, displaced["arguments"], DEFAULT_ALPHA_SENTINEL)
    finally:
        session.clean()
    assert np.array_equal(sentinel, convention), (
        "[gpu] MCP 缺省 alpha=0.0 未解析为自动哨兵（应与显式约定 alpha 逐位相同）"
    )
