"""相位计时 harness（移植 ``/tmp/abk-scf-profiling-2026-12-08/instrument.py``，16a-7-T6）。

计时**全经运行时 monkeypatch**：Python 参考路径包 ``abk.scf`` 步骤函数，C++ 驻留路径包
``abk.session`` 的 facade 方法 / ``_reference`` 命名空间原语。生产文件（C++ 核 / binding /
``_threads`` / ``_layout`` / ``_staging`` / ``_reduce`` / ``_warmstart`` / ``_reference`` /
``run_scf``）**零改动**。

本模块只提供单次测量的原语：计时包装、相位快照、内存峰值、正确性对照、多步复用、FFT 核微基准。
warm-up / 中位数 / 极差 / 配置矩阵由 :mod:`matrix` 与 :mod:`report` 负责。
"""

from __future__ import annotations

import importlib
import resource
import time
from typing import Any, Callable

import numpy as np

#: 相位累加器：label → [累计秒, 调用次数]。
ACC: dict[str, list[float]] = {}

#: 当前安装路径的 label 前缀（``py:`` / ``res:``）：两路径共用若干同名步骤，前缀防串账。
_PREFIX = ""


def reset() -> None:
    """清空相位累加器（每次单跑前调用）。"""
    ACC.clear()


def _record(label: str, seconds: float) -> None:
    slot = ACC.get(label)
    if slot is None:
        ACC[label] = [seconds, 1]
    else:
        slot[0] += seconds
        slot[1] += 1


def _timed(label: str, function: Callable) -> Callable:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            _record(label, time.perf_counter() - start)

    wrapper.__wrapped__ = function  # type: ignore[attr-defined]
    return wrapper


def _patch(owner: Any, name: str, label: str) -> bool:
    """把 ``owner.name`` 换成计时包装；已在包装时只换 label 不叠包裹。"""
    if not hasattr(owner, name):
        return False
    current = getattr(owner, name)
    original = getattr(current, "__wrapped__", current)
    setattr(owner, name, _timed(_PREFIX + label, original))
    return True


def _patch_many(modules: list[Any], name: str, label: str) -> int:
    return sum(1 for module in modules if _patch(module, name, label))


# ---- Python 参考路径（abk.scf.run_scf 相位 + 子相位 + FFT 总账）-------------------------
_PY_MODULES = {
    "io": "abk.io",
    "input": "abk.scf.input",
    "driver": "abk.scf.run_scf._driver",
    "matrixfree": "abk.scf.run_scf._matrixfree",
    "eigensolve": "abk.scf.run_scf._eigensolve",
    "dense": "abk.scf.run_scf._dense",
    "sdensity": "abk.scf.run_scf._density",
    "spotential": "abk.scf.run_scf._potential",
    "senergy": "abk.scf.run_scf._energy",
    "soccupation": "abk.scf.run_scf._occupation",
    "ssetup": "abk.scf.run_scf._setup",
    "sforces": "abk.scf.run_scf._forces",
    "sconv": "abk.scf.run_scf._convergence",
    "davidson": "abk.scf.davidson",
    "density": "abk.scf.density",
    "forces": "abk.scf.forces",
    "hamiltonian": "abk.scf.hamiltonian",
    "kb": "abk.scf.kb",
    "occupation": "abk.scf.occupation",
    "planewave": "abk.scf.planewave",
    "potential": "abk.scf.potential",
    "rayleigh_ritz": "abk.scf.rayleigh_ritz",
    "linear_algebra": "abk.scf.linear_algebra",
    "mixing": "abk.scf.mixing",
}


def _install_python() -> int:
    modules = {key: importlib.import_module(name) for key, name in _PY_MODULES.items()}
    all_modules = list(modules.values())
    count = 0
    # setup（一次性）
    count += _patch_many([modules["input"], modules["driver"]], "prepare_input", "setup:prepare_input")
    count += _patch_many([modules["io"], modules["driver"]], "read_upf", "setup:read_upf")
    for name in (
        "_setup_geometry",
        "_setup_kpoints",
        "_setup_k_bases",
        "_setup_kb_data",
        "_setup_ewald",
        "_setup_initial_rho",
        "_setup_core_density",
        "_check_occupied_bands",
        "_calc_number_of_bands",
    ):
        count += _patch_many([modules["driver"], modules["ssetup"]], name, "setup:" + name)
    count += _patch_many(
        [modules["kb"], modules["ssetup"]], "calc_kb_operator", "setup:calc_kb_operator"
    )
    count += _patch_many(
        [modules["hamiltonian"], modules["ssetup"]], "calc_kb_factorization", "setup:calc_kb_factorization"
    )
    # 每迭代顶层相位（互不重叠）
    count += _patch_many(
        [modules["driver"], modules["spotential"]], "_calc_hartree_potential", "potential:hartree"
    )
    count += _patch_many([modules["driver"], modules["spotential"]], "_calc_xc_grids", "potential:xc")
    count += _patch_many(
        [modules["driver"], modules["spotential"]], "_assemble_potential", "potential:assemble"
    )
    count += _patch_many(
        [modules["driver"], modules["eigensolve"]], "_solve_eigenvalues", "eigensolve:total"
    )
    count += _patch_many(
        [modules["driver"], modules["soccupation"]], "_calc_occupation", "occupation:total"
    )
    count += _patch_many(
        [modules["driver"], modules["sdensity"]], "_calc_rho_from_bands", "density:total"
    )
    count += _patch_many(
        [modules["driver"], modules["senergy"]], "_calc_energy_terms", "energy:total"
    )
    count += _patch_many(
        [modules["driver"], modules["sconv"]], "_calc_spin_drho", "convergence:drho"
    )
    count += _patch_many(
        [modules["driver"], modules["sconv"]], "_mix_density", "convergence:mixing"
    )
    count += _patch_many(
        [modules["sforces"], modules["driver"]], "_calc_hellmann_feynman_forces", "forces:total"
    )
    count += _patch_many([modules["forces"]], "calc_forces", "forces:calc_forces")
    # 子相位（嵌套）
    count += _patch_many([modules["matrixfree"]], "hpsi", "sub:hpsi")
    count += _patch_many([modules["hamiltonian"]], "hpsi_kinetic", "sub:hpsi_kinetic")
    count += _patch_many([modules["hamiltonian"]], "hpsi_potential", "sub:hpsi_potential")
    count += _patch_many([modules["hamiltonian"]], "hpsi_kb", "sub:hpsi_kb")
    count += _patch_many(
        [modules["matrixfree"], modules["davidson"]], "rayleigh_ritz", "sub:rayleigh_ritz"
    )
    count += _patch_many([modules["matrixfree"]], "_calc_rayleigh_ritz_once", "sub:rr_warmstart")
    count += _patch_many(
        [modules["matrixfree"], modules["driver"], modules["eigensolve"]],
        "_solve_matrixfree_all",
        "sub:solve_all",
    )
    count += _patch_many([modules["davidson"], modules["driver"]], "davidson", "sub:davidson")
    count += _patch_many(
        [modules["density"], modules["ssetup"], modules["sdensity"], modules["driver"]],
        "calc_rho_from_wfc",
        "sub:calc_rho_from_wfc",
    )
    count += _patch_many(
        [modules["potential"], modules["driver"], modules["spotential"]],
        "calc_vhartree",
        "sub:calc_vhartree",
    )
    count += _patch_many(
        [modules["potential"], modules["driver"]], "calc_exc_vxc_lda_pz", "sub:calc_exc_vxc"
    )
    count += _patch_many([modules["mixing"], modules["driver"], modules["sconv"]], "mix_rho", "sub:mix_rho")
    count += _patch_many(
        [modules["linear_algebra"], modules["rayleigh_ritz"], modules["ssetup"]],
        "diagonalize",
        "sub:diagonalize",
    )
    count += _patch_many(
        [modules["occupation"], modules["driver"]], "calc_occ_fermi_entropy", "sub:calc_occ_fermi"
    )
    count += _patch_many([modules["davidson"]], "teter_preconditioner", "sub:teter_precond")
    # FFT 总账（含 numpy pocketfft）
    count += _patch_many(all_modules, "fft_g_to_grid", "sub:fft_G_to_R")
    count += _patch_many(all_modules, "fft_grid_to_g", "sub:fft_R_to_G")
    import numpy.fft as numpy_fft

    _patch(numpy_fft, "fftn", "sub:npfftn")
    _patch(numpy_fft, "ifftn", "sub:npifftn")
    return count


# ---- C++ 驻留路径（Session facade 方法 + _reference 原语）------------------------------
def _install_resident() -> int:
    from abk.session import _reference, _threads

    count = 0
    for name, label in (
        ("_stage", "stage:total"),
        ("fill_potential", "potential:staging"),
        ("calc_occupation_resident", "occupation:total"),
        ("accumulate_rho", "density:total"),
        ("assemble_energy", "energy:total"),
        ("calc_drho", "convergence:drho"),
        ("check_convergence", "convergence:check"),
        ("mix_step", "convergence:mixing"),
        ("_calc_forces", "forces:total"),
        ("solve_warm", "eigensolve:total"),
    ):
        count += _patch(_reference, name, label)
    for name, label in (
        ("setup", "session:setup"),
        ("prepare_eigensolve", "session:prepare_eigensolve"),
        ("prepare_kb", "session:prepare_kb"),
        ("prepare_rho", "session:prepare_rho"),
        ("prepare_potential", "session:prepare_potential"),
        ("prepare_forces", "session:prepare_forces"),
        ("potential_grid", "potential:assembly"),
        ("eigensolve", "sub:eigensolve"),
        ("hpsi", "sub:hpsi"),
        ("rayleigh_ritz", "sub:rayleigh_ritz"),
        ("accept_wfc", "sub:accept_wfc"),
        ("rho_from_wfc", "sub:rho_from_wfc"),
        ("grid_to_g", "sub:fft_R_to_G"),
        ("g_to_grid", "sub:fft_G_to_R"),
        ("forces", "sub:forces"),
    ):
        count += 1 if _patch(_threads.Session, name, label) else 0
    return count


def install() -> dict[str, int]:
    """安装两路径的计时包装（幂等：重复调用只重设 label，不叠包裹）。"""
    global _PREFIX
    _PREFIX = "py:"
    try:
        python_count = _install_python()
    finally:
        _PREFIX = "res:"
    try:
        resident_count = _install_resident()
    finally:
        _PREFIX = ""
    return {"python": python_count, "resident": resident_count}


def snapshot() -> dict[str, dict[str, float | int]]:
    """相位快照：label → {seconds, calls}。"""
    return {label: {"seconds": float(t), "calls": int(n)} for label, (t, n) in ACC.items()}


def mem_peak_mib() -> float:
    """进程峰值 RSS（MiB，Linux ``ru_maxrss`` 单位 KiB）。"""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# ---- 单跑测量 --------------------------------------------------------------------------
def run_oracle(data: dict, scf_kwargs: dict) -> tuple[dict, dict]:
    """跑一次 ``run_scf``（Python numpy oracle），返回 (summary, result)。"""
    from abk.scf import run_scf

    reset()
    start = time.perf_counter()
    result = run_scf(data, **scf_kwargs)
    wall = time.perf_counter() - start
    summary = {
        "path": "python",
        "wall_seconds": float(wall),
        "phases": snapshot(),
        "iterations": int(result["n_iterations"]),
        "converged": bool(result["converged"]),
        "energy": float(result["energy"]),
        "mem_peak_mib": mem_peak_mib(),
    }
    return summary, result


def run_reference(config: dict, scf_kwargs: dict, n_threads: int) -> tuple[dict, dict]:
    """跑一次 ``reference_scf``（C++ 驻留 path），返回 (summary, result)。"""
    from abk.session import Session, reference_scf

    init_start = time.perf_counter()
    session = Session(n_threads=int(n_threads))
    init_wall = time.perf_counter() - init_start
    try:
        reset()
        start = time.perf_counter()
        result = reference_scf(session, config, **scf_kwargs)
        wall = time.perf_counter() - start
        phases = snapshot()
    finally:
        session.clean()
    summary = {
        "path": "resident",
        "wall_seconds": float(wall),
        "session_init_seconds": float(init_wall),
        "phases": phases,
        "iterations": int(result["n_iterations"]),
        "converged": bool(result["converged"]),
        "energy": float(result["energy"]),
        "mem_peak_mib": mem_peak_mib(),
    }
    return summary, result


def _flat_spectra(values: Any) -> list[np.ndarray]:
    if isinstance(values, (list, tuple)):
        return [np.asarray(item, dtype=np.float64) for item in values]
    return [np.asarray(values, dtype=np.float64)]


def compare(oracle: dict, reference: dict, *, atol: float = 1e-8) -> dict:
    """收敛量对照（T5b 口径）：能量/自由能/熵/μ/力/密度/电荷/逐 k 谱与占据。"""
    deviations = {
        "energy": abs(float(reference["energy"]) - float(oracle["energy"])),
        "free_energy": abs(float(reference["free_energy"]) - float(oracle["free_energy"])),
        "entropy": abs(float(reference["entropy"]) - float(oracle["entropy"])),
        "forces": float(np.max(np.abs(np.asarray(reference["forces"]) - np.asarray(oracle["forces"])))),
        "rho_grid": float(
            np.max(np.abs(np.asarray(reference["rho_grid"]) - np.asarray(oracle["rho_grid"])))
        ),
        "charge": abs(float(reference["charge"]) - float(oracle["charge"])),
        "evals": 0.0,
        "occupation": 0.0,
    }
    if oracle["fermi_energy"] is not None:
        deviations["fermi_energy"] = abs(
            float(reference["fermi_energy"]) - float(oracle["fermi_energy"])
        )
    for ref_band, ref_oracle in zip(_flat_spectra(reference["evals"]), _flat_spectra(oracle["evals"])):
        deviations["evals"] = max(
            deviations["evals"], float(np.max(np.abs(ref_band - ref_oracle)))
        )
    for ref_occ, ref_oracle in zip(
        _flat_spectra(reference["occupation"]), _flat_spectra(oracle["occupation"])
    ):
        deviations["occupation"] = max(
            deviations["occupation"], float(np.max(np.abs(ref_occ - ref_oracle)))
        )
    worst = max(deviations.values())
    return {
        "atol": float(atol),
        "worst": float(worst),
        "pass": bool(worst <= atol),
        "deviations": {key: float(value) for key, value in deviations.items()},
    }


def run_multistep(
    config: dict, scf_kwargs: dict, n_threads: int, loops: int = 3
) -> dict:
    """同 session 连续多步 SCF：第 1 步含 staging，后续步复用 staging（setup 摊销 + 暖启动）。

    做法：正常跑一次 ``reference_scf`` 并用包装捕获 ``_stage`` 的返回；随后把
    ``_reference._stage`` 临时替换为"返回缓存 staged"的桩，再跑 ``loops-1`` 次——同一 session
    的驻留 staging/波函数跨步复用，**不改生产**。每步的 rho 起点都是首步 staged 的初始密度
    （``mix_step`` 每步新建数组，不改写它）。
    """
    from abk.session import Session
    from abk.session import _reference

    session = Session(n_threads=int(n_threads))
    original_stage = _reference._stage
    captured: dict[str, dict] = {}
    steps: list[dict] = []
    try:
        def capture(*args: Any, **kwargs: Any) -> dict:
            staged = original_stage(*args, **kwargs)
            captured["staged"] = staged
            return staged

        _reference._stage = capture
        for index in range(loops):
            reset()
            start = time.perf_counter()
            result = _reference.reference_scf(session, config, **scf_kwargs)
            wall = time.perf_counter() - start
            steps.append(
                {
                    "loop": index + 1,
                    "wall_seconds": float(wall),
                    "phases": snapshot(),
                    "iterations": int(result["n_iterations"]),
                    "includes_staging": index == 0,
                    "energy": float(result["energy"]),
                }
            )
            if index == 0:
                staged = captured["staged"]

                def cached(*_args: Any, **_kwargs: Any) -> dict:
                    return staged

                _reference._stage = cached
    finally:
        _reference._stage = original_stage
        session.clean()
    first = steps[0]["wall_seconds"]
    steady = [step["wall_seconds"] for step in steps[1:]]
    return {
        "loops": int(loops),
        "steps": steps,
        "staging_wall_seconds": float(steps[0]["wall_seconds"] - (steady[0] if steady else 0.0)),
        "steady_median_seconds": float(np.median(steady)) if steady else None,
        "amortized_ratio": float(np.median(steady) / first) if steady and first else None,
    }


def measure_fft_kernel(config: dict, n_threads: int) -> dict:
    """FFT 核微基准：同网格上 C++ 驻留 FFTW vs numpy pocketfft（同线程配置子进程内测）。"""
    from abk.scf.kpoints import enumerate_kpoints
    from abk.scf.planewave import (
        enumerate_planewaves,
        fft_g_to_grid,
        fft_grid_to_g,
    )
    from abk.session import Session

    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    kpoints = enumerate_kpoints(config["kmesh"], pws["reciprocal"])
    session = Session(n_threads=int(n_threads))
    try:
        session.setup(
            np.asarray(config["cell"], dtype=np.float64).ravel(),
            float(config["cutoff_hartree"]),
            np.asarray(kpoints["k_cart"], dtype=np.float64),
        )
        session.prepare_rho()
        session.prepare_potential()
        rho_complex = session.rho_complex()
        rho_g = session.rho_g()
        rho_complex[:] = 1.0
        rho_g[:] = 1.0
        npt = int(np.asarray(rho_complex).size)
        grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        numpy_grid = np.ones(npt, dtype=np.complex128)
        reps = max(5, min(20, 400000 // max(npt, 1)))

        def _bench(function: Callable[[], Any]) -> float:
            function()
            start = time.perf_counter()
            for _ in range(reps):
                function()
            return (time.perf_counter() - start) / reps * 1e3

        result = {
            "npt": npt,
            "grid_shape": list(grid_shape),
            "threads": int(n_threads),
            "reps": int(reps),
            "resident_g_to_grid_ms": _bench(lambda: session.g_to_grid(rho_g, rho_complex)),
            "resident_grid_to_g_ms": _bench(lambda: session.grid_to_g(rho_complex, rho_g)),
            "numpy_ifftn_ms": _bench(lambda: fft_g_to_grid(numpy_grid, grid_shape)),
            "numpy_fftn_ms": _bench(lambda: fft_grid_to_g(numpy_grid, grid_shape)),
        }
    finally:
        session.clean()
    result["kernel_speedup_R_to_G"] = (
        result["numpy_fftn_ms"] / result["resident_grid_to_g_ms"]
        if result["resident_grid_to_g_ms"]
        else None
    )
    result["kernel_speedup_G_to_R"] = (
        result["numpy_ifftn_ms"] / result["resident_g_to_grid_ms"]
        if result["resident_g_to_grid_ms"]
        else None
    )
    return result
