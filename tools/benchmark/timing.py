"""相位计时 harness（移植自历史路径 ``/tmp/abk-scf-profiling-2026-12-08/instrument.py``，16a-7-T6）。

计时**全经运行时 monkeypatch**：Python 参考路径包 ``adm.scf`` 步骤函数，C++ 驻留路径包
``adm.session`` 的 facade 方法 / ``_reference`` 命名空间原语。生产文件（C++ 核 / binding /
``_threads`` / ``_layout`` / ``_staging`` / ``_reduce`` / ``_warmstart`` / ``_reference`` /
``run``）**零改动**。

本模块只提供单次测量的原语：计时包装、相位快照、内存峰值、正确性对照、多步复用。
两轨的 Session 构造/收尾与 FFT 核微基准在 :mod:`tools.benchmark.lane_runtime`（拆分后原样重导出，
故 ``timing.session_options`` / ``timing.measure_fft_kernel`` 等旧调用点不变）；
warm-up / 中位数 / 极差 / 配置矩阵由 :mod:`matrix` 与 :mod:`report` 负责。
"""

from __future__ import annotations

import importlib
import resource
import time
from typing import Any, Callable

import numpy as np

from tools.benchmark.lane_runtime import close_session, measure_fft_kernel, session_options  # noqa: F401  (重导出)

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


# ---- Python 参考路径（adm.scf.driver 相位 + 子相位 + FFT 总账）-------------------------
_PY_MODULES = {
    "io": "adm.io",
    "input": "adm.scf.input",
    "driver": "adm.scf.driver._driver",
    "matrixfree": "adm.scf.driver._matrixfree",
    "eigensolve": "adm.scf.driver._eigensolve",
    "dense": "adm.scf.driver._dense",
    "sdensity": "adm.scf.driver._density",
    "spotential": "adm.scf.driver._potential",
    "senergy": "adm.scf.driver._energy",
    "soccupation": "adm.scf.driver._occupation",
    "ssetup": "adm.scf.driver._setup",
    "sforces": "adm.scf.driver._forces",
    "sconv": "adm.scf.driver._convergence",
    "davidson": "adm.scf.davidson",
    "density": "adm.scf.density",
    "forces": "adm.scf.forces",
    "hamiltonian": "adm.scf.hamiltonian",
    "kb": "adm.scf.kb",
    "occupation": "adm.scf.occupation",
    "planewave": "adm.scf.planewave",
    "potential": "adm.scf.potential",
    "rayleigh_ritz": "adm.scf.rayleigh_ritz",
    "linear_algebra": "adm.scf.linear_algebra",
    "mixing": "adm.scf.mixing",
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
    from adm.session import _reference, _threads

    count = 0
    for name, label in (
        ("_stage", "stage:total"),
        ("calc_vh_vloc_vxc", "potential:staging"),
        ("calc_occupation", "occupation:total"),
        ("accumulate_rho", "density:total"),
        ("calc_energy", "energy:total"),
        ("calc_drho", "convergence:drho"),
        ("check_rho_e_conv", "convergence:check"),
        ("mix_rho", "convergence:mixing"),
        ("_calc_forces", "forces:total"),
        ("solve_warm", "eigensolve:total"),
    ):
        count += _patch(_reference, name, label)
    for name, label in (
        ("setup", "session:setup"),
        ("allocate_eigensolve", "session:allocate_eigensolve"),
        ("allocate_kb", "session:allocate_kb"),
        ("allocate_rho", "session:allocate_rho"),
        ("allocate_potential", "session:allocate_potential"),
        ("allocate_forces", "session:allocate_forces"),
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
    """跑一次 ``run``（Python numpy oracle），返回 (summary, result)。

    oracle 与 :func:`run_reference`（``reference_scf``，全 MP 网格 k 序、无对称路径）对拍，
    故显式 ``use_symmetry=False``（wave-26 S1 翻转 driver 默认后不关会让 oracle 走 ir-k，
    轨迹/力与参考环差 ~1e-5）；负载 ``scf_kwargs`` 如显式给旗标则以其为准。
    """
    from adm.scf import run

    options = {"use_symmetry": False, **dict(scf_kwargs)}
    reset()
    start = time.perf_counter()
    result = run(data, **options)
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


def run_reference(
    config: dict,
    scf_kwargs: dict,
    n_threads: int,
    *,
    ranks: int | None = None,
    env: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    """跑一次 ``reference_scf``（C++ 驻留 path），返回 (summary, result)。

    ``ranks`` 给了走 MPI 轨（``Session(backend="mpi", n_ranks=P, env=...)``），否则 threads 轨
    （``Session(n_threads=...)``，T6 口径逐位不变）。MPI 轨的 ``session_init_seconds`` 含
    ``mpirun`` 拉起 + HELLO 握手（每 (负载, 配置) 一次，故计时口径里单独列出、不计入 SCF 墙钟）。
    """
    from adm.session import Session, reference_scf

    init_start = time.perf_counter()
    session = Session(**session_options(n_threads, ranks, env))
    init_wall = time.perf_counter() - init_start
    try:
        reset()
        start = time.perf_counter()
        result = reference_scf(session, config, **scf_kwargs)
        wall = time.perf_counter() - start
        phases = snapshot()
    finally:
        close_session(session)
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


def density_l2(oracle: dict, reference: dict) -> dict:
    """同口径 L2 指标（ADR-0041 D8 / T6 §「后续方法论建议」2）：体积加权 ‖Δρ‖₂ / N_e。

    归一与 ``_calc_drho`` 逐字同源（``sqrt(V/npt · Σ(Δρ)²) / N_e``），故它才是与 ``tol_drho``
    可比的残差尺度；``compare`` 的 ``rho_grid`` / ``forces`` 是**逐点 max-norm 绝对差**，两者不是
    一把尺子（T6 D_sup222 的归一错配教训）。max-norm 力差单列，不下判据。
    """
    pws = oracle["pws"]
    volume = float(pws["volume"])
    npt = int(pws["npt"])
    electrons = float(oracle["n_electrons"])
    delta_rho = np.asarray(reference["rho_grid"], dtype=np.float64) - np.asarray(
        oracle["rho_grid"], dtype=np.float64
    )
    l2 = float(np.sqrt(volume / npt * float(np.sum(delta_rho**2))) / electrons) if electrons else None
    return {
        "l2_drho": l2,
        "maxabs_drho": float(np.max(np.abs(delta_rho))) if delta_rho.size else 0.0,
        "maxabs_forces": float(
            np.max(np.abs(np.asarray(reference["forces"]) - np.asarray(oracle["forces"])))
        ),
        "volume_bohr3": volume,
        "npt": npt,
        "n_electrons": electrons,
    }


def run_multistep(
    config: dict,
    scf_kwargs: dict,
    n_threads: int,
    loops: int = 3,
    *,
    ranks: int | None = None,
    env: dict[str, str] | None = None,
) -> dict:
    """同 session 连续多步 SCF：第 1 步含 staging，后续步复用 staging（setup 摊销 + 暖启动）。

    做法：正常跑一次 ``reference_scf`` 并用包装捕获 ``_stage`` 的返回；随后把
    ``_reference._stage`` 临时替换为"返回缓存 staged"的桩，再跑 ``loops-1`` 次——同一 session
    的驻留 staging/波函数跨步复用，**不改生产**。每步的 rho 起点都是首步 staged 的初始密度
    （``mix_rho`` 每步新建数组，不改写它）。

    ``ranks`` 给了走 MPI 轨（同一 server session 跨步复用驻留态）；MPI 口径的墙钟额外含每步的
    RPC 往返 + gather/scatter 数据面开销，与 threads 轨**不同口径**，两轨数字不互比。
    """
    from adm.session import Session
    from adm.session import _reference

    session = Session(**session_options(n_threads, ranks, env))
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
        close_session(session)
    first = steps[0]["wall_seconds"]
    steady = [step["wall_seconds"] for step in steps[1:]]
    return {
        "loops": int(loops),
        "steps": steps,
        "staging_wall_seconds": float(steps[0]["wall_seconds"] - (steady[0] if steady else 0.0)),
        "steady_median_seconds": float(np.median(steady)) if steady else None,
        "amortized_ratio": float(np.median(steady) / first) if steady and first else None,
    }
