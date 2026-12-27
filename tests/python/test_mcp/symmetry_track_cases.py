"""SI-3 三轨（threads / MPI / GPU）产品面对称性数值门与生命周期计数门的共享 helper（唯一命名）。

本模块不是测试模块（不匹配 ``test_*.py``），被两个 SI-3 门模块共用：

- ``test_mcp_server_symmetry_three_track.py`` —— D11-a/D11-b 数值门（布局桥 + ``symmetrize_rho_g``
  A 基三通道路 + ``symmetrize_forces`` 对 threads 容差对照）；
- ``test_mcp_server_symmetry_lifecycle_gate.py`` —— D11-c 生命周期计数门（``@cached_prep``
  探测/折叠命中、每代恰一次群平均、setup 一次跨 SCF 步驻留）。

**轨道口径**（ADR-0081 D11 ＋ ADR-0042 A1 三轨同形）：``threads``（基准）、``mpi``（真 mpirun
1/2/4，Stage M RPC 客户端零 MPI）、``gpu``（cupy device 驻留）。不可用轨道**显式 skip**
（缺二进制 / 缺 mpirun / 缺 cupy），绝不假装通过。

**产品面调用方式**：直接调 ``adm.mcp._tools_symmetry`` 的产品函数（不经 fastmcp 传输层）——
同一产品函数在三轨会话上跑；这样本模块在 abk-gpu（无 fastmcp）也能跑 GPU 真轨。会话构造与
MCP ``init_session`` 同选项（``open_session(backend, **options)``），性能/生命周期与产品面同源。

**期望值来源（不是实现自证）**：数值门的参照值是 **threads 轨同一产品面调用的输出**（三轨对
同一输入的容差对照，house norm ``atol=ORACLE_TOL, rtol=ORACLE_RTOL``）；布局桥的 C-order 权威
是 ``enumerate_planewaves`` 的 ``integer_triples``。计数门全部是**调用计数**（禁计时断言，
ADR-0065/0075 D6）。

导入顺序即数值契约：``numpy`` 必须先于 ``adm`` 载入（见 ``mcp_cases`` docstring）。
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: I001  （必须先于 adm；见模块 docstring）

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mpi_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.mcp import _tools_symmetry as symmetry_tools  # noqa: E402
from adm.mcp._prep_cache import clear_prep_cache  # noqa: E402
from adm.mcp._registry import close_session, default_registry, open_session  # noqa: E402
from adm.mcp._values import prep_book, reset, resolve_array  # noqa: E402
from adm.mcp._wiring import materialise  # noqa: E402
from adm.scf import enumerate_planewaves, fft_g_to_grid, fft_grid_to_g  # noqa: E402
from adm.scf import symmetry as symmetry_primitive  # noqa: E402
from adm.scf.davidson import (  # noqa: E402
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.driver._convergence import _calc_spin_drho  # noqa: E402
from adm.scf.driver._density import (  # noqa: E402
    _split_density_by_magnetization,
    _split_total_and_magnetization,
)
from adm.scf.driver._setup import DEFAULT_NBAND_SMEARING_FACTOR  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.symmetry import calc_symmetrized_rho_g  # noqa: E402
from adm.session import _reference as reference_loop  # noqa: E402
from adm.session import _reference_spin as reference_spin  # noqa: E402
from adm.session import (  # noqa: E402
    check_rho_e_conv,
    density_g_rows,
    density_g_triples,
    gather_rows,
    mix_rho,
)
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE, SI_POSITIONS_BOHR  # noqa: E402
from test_scf.conftest import si_input as scf_si_input  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

# ---- 几何与物理常量 -------------------------------------------------------------------

#: 立方 Si 金刚石（Bohr，内部单位）——AFM nspin=2 ir-k 全链（与 SI-2 慢门同一体系）。
CUBIC_CELL = np.asarray(SI_CELL_BOHR, dtype=np.float64)
CUBIC_POSITIONS = np.asarray(SI_POSITIONS_BOHR, dtype=np.float64)
SYMBOLS: list[str] = ["Si", "Si"]
CUTOFF_HARTREE = float(SI_CUTOFF_HARTREE)

#: 沿 z 拉伸 1.2 的四方胞：padded FFT 网格 (25,25,21)（**非立方**）——布局桥「禁假设行序」的
#: 判别条件（立方网格上轴转置是隐形的）；空间群 I4_1/amd（16 op）。
TETRA_STRETCH_Z = 1.2
TETRA_CELL = CUBIC_CELL * np.array([1.0, 1.0, TETRA_STRETCH_Z], dtype=np.float64)
TETRA_POSITIONS = CUBIC_POSITIONS * np.array([1.0, 1.0, TETRA_STRETCH_Z], dtype=np.float64)
#: 非立方网格的独立期望（``enumerate_planewaves`` 口径；见 ``band_limited_fields``）。
TETRA_GRID_SHAPE = (25, 25, 21)

#: Γ-only k（数值门不需要 SCF：对称化只吃 G 空间驻留/客户端数组）。
GAMMA_K = np.zeros((1, 3), dtype=np.float64)
#: AFM 共线种子（μ_B）：四方胞磁群 141.558（16 op、8 θ=1）／立方胞 227.130（48 op、24 θ=1）。
AFM_SEED = [0.5, -0.5]
#: 1 Ha/Bohr → eV/Å（与 ``test_session`` 力门同一换算）。
HA_BOHR_TO_EV_ANGSTROM = 27.211386245988 / 0.529177210903
#: 理想位原始假力（(natom,3) Hartree/Bohr；非零 ⇒ 「投影前有区分度」）。
ARTIFACT_FORCES = np.array(
    [[-1.62500119, -1.62500119, -3.5057844], [1.62493664, 1.62493664, 3.50571746]],
    dtype=np.float64,
)

#: 三轨（threads 为基准；MPI 真 mpirun 1/2/4）。
TRACKS: tuple[str, ...] = ("threads", "mpi-1", "mpi-2", "mpi-4", "gpu")
#: 非参照轨（对 threads 容差对照的轨）。
OTHER_TRACKS: tuple[str, ...] = ("mpi-1", "mpi-2", "mpi-4", "gpu")

#: AFM 全链的紧 SCF 口径（与 SI-2 慢门同参）。
TIGHT = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-12}
#: 链的 ir-k 网格（3×3×3 ⇒ 立方 Si 4 ir-k / 27 全网格；AFM 磁群 5 ir-k）。
CHAIN_KMESH = [3, 3, 3]


def parse_track(label: str) -> tuple[str, int | None]:
    """轨道标签 → ``(backend, ranks)``（``"mpi-2"`` ⇒ ``("mpi", 2)``）。"""
    if label in ("threads", "gpu"):
        return label, None
    backend, _, ranks = str(label).partition("-")
    return backend, int(ranks)


def skip_reason(label: str) -> str | None:
    """该轨道本机不可用的原因（``None`` = 可用）；缺依赖/缺二进制一律显式 skip。"""
    backend, ranks = parse_track(label)
    if backend == "threads":
        return None
    if backend == "gpu":
        from gpu_cases import gpu_unavailable_reason  # noqa: PLC0415

        return gpu_unavailable_reason()
    try:
        from adm.session._mpi import mpirun_path  # noqa: PLC0415,F401  (RPC 客户端依赖可导入)
    except ImportError as error:  # pragma: no cover - 依赖缺失路径
        return f"MPI 轨客户端不可导入（{error}）"
    from mpi_scf_cases import server_problem  # noqa: PLC0415

    return server_problem(int(ranks or 1))


@contextlib.contextmanager
def opened_track(label: str) -> Iterator[tuple[str, object]]:
    """按轨道标签开一个已登记的会话（与 MCP ``init_session`` 同构造选项），出块 close。

    缺依赖/缺二进制的轨道在此**显式 skip**（调用方拿不到会话即不算通过）。
    """
    reason = skip_reason(label)
    if reason is not None:
        pytest.skip(reason)
    backend, ranks = parse_track(label)
    options: dict[str, object] = {"n_threads": 1}
    if backend != "threads":
        options.update(
            {
                "n_ranks": ranks,
                "rpc_timeout": 120.0,
                "server_binary": None,
                "env": None,
                "meter_server": False,
            }
        )
    session_id = open_session(backend, **options)
    try:
        yield session_id, default_registry().get(session_id)
    finally:
        close_session(session_id)


def close_all_tracks() -> None:
    """收尾：注销并关闭登记表里的全部会话（MPI server 进程 / GPU 显存一并释放）。"""
    table = default_registry()
    for session_id in table.session_ids():
        table.close(session_id)


def reset_books() -> None:
    """清空 caller-owned 槽表与 prep 缓存（计数门要求冷缓存起算）。"""
    clear_prep_cache()
    reset()


# ---- 会话备料与输入构造 ---------------------------------------------------------------


def prepare_symmetry_session(
    session: object, cell: NDArray[np.float64], positions: NDArray[np.float64]
) -> None:
    """对称性 tool 的最小就绪面：setup ＋ eigensolve/kb/rho/forces 分配 ＋ positions/charges。"""
    session.setup(np.asarray(cell, dtype=np.float64).ravel(), CUTOFF_HARTREE, GAMMA_K)
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(np.array([0, 1], dtype=np.int32), 1)
    session.allocate_rho()
    session.allocate_forces(
        2,
        [np.array([0, 1], dtype=np.int32)],
        [1],
        np.array([0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        4.0 * CUTOFF_HARTREE,
    )
    session.push_positions(np.asarray(positions, dtype=np.float64))
    session.push_charges(np.full(2, 4.0))


def band_limited_fields(seed: int = 20241224) -> dict:
    """四方胞上的带限随机 ``(ρ_total, m)`` 对（球掩模到物理支撑；群平均幂等/判据的输入）。"""
    pws = enumerate_planewaves(TETRA_CELL, CUTOFF_HARTREE)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    npt = int(pws["npt"])
    support = np.asarray(pws["kinetic"], dtype=np.float64) <= 2.0 * CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    generator = np.random.default_rng(seed)
    count = int(support.sum())
    total = np.zeros(npt, dtype=np.complex128)
    moment = np.zeros(npt, dtype=np.complex128)
    total[support] = generator.standard_normal(count) + 1j * generator.standard_normal(count)
    moment[support] = generator.standard_normal(count) + 1j * generator.standard_normal(count)
    return {
        "pws": pws,
        "grid_shape": grid_shape,
        "npt": npt,
        "total": total,
        "moment": moment,
        "pair": np.stack([total, moment], axis=-1),
    }


def _ops_record(
    cell: NDArray[np.float64],
    positions: NDArray[np.float64],
    magnetization: list[float] | None = None,
) -> dict:
    """产品面 ``calc_symmetry_ops``（磁群分支由种子磁矩触发）；失败即断言。"""
    extra = {} if magnetization is None else {"magnetization": magnetization}
    record = symmetry_tools.calc_symmetry_ops(
        cell=np.asarray(cell).tolist(), positions=np.asarray(positions).tolist(),
        symbols=SYMBOLS, **extra,
    )
    assert "error" not in record, record.get("error")
    return record


def _slot(handle: object, session_id: str) -> NDArray[np.generic]:
    """把 tool 回的 caller-owned 槽句柄解析成数组（值平面，与 backend 无关）。"""
    return np.asarray(resolve_array(handle, session_id))


# ---- D11-a / D11-b：三轨数值门测量 ---------------------------------------------------


def _symmetrize(
    session_id: str, ops_handle: str, rho_g: object, *, write_back: bool
) -> tuple[dict, NDArray[np.complex128]]:
    """产品面 ``symmetrize_rho_g`` 一次 + 立刻取回 ``rho_g_sym`` 槽（同名槽会被后续调用覆盖）。"""
    record = symmetry_tools.symmetrize_rho_g(
        session_id=session_id, symmetry_ops=ops_handle, rho_g=rho_g, write_back=write_back
    )
    assert "error" not in record, record.get("error")
    slot = np.asarray(_slot(record["handles"]["rho_g_sym"], session_id), dtype=np.complex128)
    return record, slot


def _measure_densities(
    session_id: str,
    session: object,
    state: dict,
    scalar_handle: str,
    magnetic_handle: str,
) -> dict:
    """标量 / A 基 (total, m) / 灰群 / 驻留往返四路 ``symmetrize_rho_g`` 测量。"""
    scalar, scalar_slot = _symmetrize(
        session_id, scalar_handle, state["total"], write_back=False
    )
    pair, pair_slot = _symmetrize(session_id, magnetic_handle, state["pair"], write_back=False)
    grey, grey_slot = _symmetrize(
        session_id, scalar_handle, state["pair"], write_back=False
    )
    rows = density_g_rows(session)
    session.push_rho_g(gather_rows(state["total"], rows))
    resident, resident_slot = _symmetrize(
        session_id, scalar_handle, None, write_back=True
    )
    return {
        "scalar": scalar_slot,
        "scalar_record": scalar,
        "pair": pair_slot,
        "pair_record": pair,
        "grey": grey_slot,
        "grey_record": grey,
        "resident": resident_slot,
        "resident_record": resident,
        # threads 的 ``rho_g()`` 是驻留零拷贝只读 alias：会话 close 后即失效 ⇒ 必须拷贝出来。
        "resident_back": np.array(session.rho_g(), dtype=np.complex128, copy=True),
        "resident_expected_back": gather_rows(scalar_slot, rows),
    }


def _measure_forces(session_id: str, magnetic_record: dict) -> dict:
    """产品面 ``symmetrize_forces``（磁群 op 集）：理想位假力投影 + 写回槽往返。"""
    record = symmetry_tools.symmetrize_forces(
        session_id=session_id,
        symmetry_ops=str(magnetic_record["handles"]["artifact"]),
        forces=ARTIFACT_FORCES.tolist(),
        write_back=True,
    )
    assert "error" not in record, record.get("error")
    projected = np.asarray(record["data"]["forces"], dtype=np.float64)
    slot = np.asarray(resolve_array(record["handles"]["forces_sym"], session_id), dtype=np.float64)
    return {
        "forces_record": record,
        "forces": projected,
        "forces_slot": slot,
        "raw_force_eV": float(np.abs(ARTIFACT_FORCES).max()) * HA_BOHR_TO_EV_ANGSTROM,
    }


def _character_sign_gap(
    state: dict, magnetic_record: dict, triples: NDArray[np.int64],
    moment_sym: NDArray[np.complex128],
) -> float:
    """m 通道 vs「误按 total 对称化 m」之差（逐通道 character 生效的区分度；非零才有意义）。"""
    ops = {
        key: np.asarray(magnetic_record["data"][key])
        for key in ("rotations", "translations", "time_reversal")
    }
    wrong = calc_symmetrized_rho_g(state["moment"], ops, triples, state["grid_shape"])
    return float(np.abs(wrong - moment_sym).max())


def collect_numeric_gate(label: str) -> dict:
    """一个轨道上的产品面对称性数值门测量（布局桥 + 三通道路 + 驻留往返 + 力投影）。"""
    state = band_limited_fields()
    scalar_ops = _ops_record(TETRA_CELL, TETRA_POSITIONS)
    magnetic_ops = _ops_record(TETRA_CELL, TETRA_POSITIONS, magnetization=AFM_SEED)
    with opened_track(label) as (session_id, session):
        prepare_symmetry_session(session, TETRA_CELL, TETRA_POSITIONS)
        measured: dict = {
            "grid_shape": (
                int(session.ngrid_x),
                int(session.ngrid_y),
                int(session.ngrid_z),
            ),
            "npt": int(state["npt"]),
            "triples": density_g_triples(session),
            "rows": np.asarray(density_g_rows(session), dtype=np.int64),
            "scalar_ops": scalar_ops,
            "magnetic_ops": magnetic_ops,
        }
        measured.update(
            _measure_densities(
                session_id,
                session,
                state,
                str(scalar_ops["handles"]["artifact"]),
                str(magnetic_ops["handles"]["artifact"]),
            )
        )
        measured.update(_measure_forces(session_id, magnetic_ops))
        measured["character_sign_gap"] = _character_sign_gap(
            state, magnetic_ops, measured["triples"], measured["pair"][:, 1]
        )
        return measured


# ---- D11-c：生命周期计数门（计数法，禁计时断言） --------------------------------------


def install_counters(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """三个原语调用计数器：ops 探测 / ir-k 折叠 / 群平均核（零重算与每代恰一次的机械证据）。"""
    counts = {"probe": 0, "fold": 0, "group_average": 0}
    probe = symmetry_tools.symmetry_ops_primitive
    fold = symmetry_tools.ir_kpoints_primitive
    group_average = symmetry_primitive._calc_group_average

    def counted_probe(*args: object, **kwargs: object) -> object:
        counts["probe"] += 1
        return probe(*args, **kwargs)

    def counted_fold(*args: object, **kwargs: object) -> object:
        counts["fold"] += 1
        return fold(*args, **kwargs)

    def counted_group_average(*args: object, **kwargs: object) -> object:
        counts["group_average"] += 1
        return group_average(*args, **kwargs)

    monkeypatch.setattr(symmetry_tools, "symmetry_ops_primitive", counted_probe)
    monkeypatch.setattr(symmetry_tools, "ir_kpoints_primitive", counted_fold)
    monkeypatch.setattr(symmetry_primitive, "_calc_group_average", counted_group_average)
    return counts


def probe_ops(
    cell: NDArray[np.float64], positions: NDArray[np.float64], *, seed: bool = False
) -> dict:
    """产品面 ``calc_symmetry_ops``（``seed=True`` 喂 AFM 共线种子走磁群分支）。"""
    return _ops_record(cell, positions, magnetization=AFM_SEED if seed else None)


def fold_ir(cell: NDArray[np.float64], ops_handle: str) -> dict:
    """产品面 ``calc_ir_kpoints``（3×3×3 → ir-k 9 键 dict；ops 句柄来自 ``probe_ops``）。"""
    record = symmetry_tools.calc_ir_kpoints(
        kmesh=CHAIN_KMESH,
        cell=np.asarray(cell).tolist(),
        symmetry_ops=str(ops_handle),
    )
    assert "error" not in record, record.get("error")
    return record


def probe_and_fold(
    cell: NDArray[np.float64], positions: NDArray[np.float64], *, seed: bool
) -> dict:
    """产品面 ``calc_symmetry_ops`` → ``calc_ir_kpoints`` 两步（备料一次）。"""
    ops_record = probe_ops(cell, positions, seed=seed)
    ir_record = fold_ir(cell, str(ops_record["handles"]["artifact"]))
    return {
        "ops": ops_record,
        "ir": ir_record,
        "ir_kpoints": prep_book().get(str(ir_record["handles"]["artifact"])),
    }


def _stage_config(session: object, config: dict) -> dict:
    """备料一次（与参考环同源；``make_mp_kmesh`` 已在调用方置为 product ir-k dict）。"""
    return reference_loop._stage(
        session,
        config,
        energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
        residual_tolerance=DEFAULT_RESIDUAL_TOLERANCE,
        max_eigen_iterations=DEFAULT_MAX_ITERATIONS,
        expansion_factor=DEFAULT_EXPANSION_FACTOR,
        use_nlcc=True,
        smearing_sigma=0.0,
        smearing_method="fermi-dirac",
        nband=None,
        nband_smearing_factor=DEFAULT_NBAND_SMEARING_FACTOR,
    )


def _spin_generation(
    session: object,
    session_id: str,
    staged: dict,
    grid_shape: tuple[int, ...],
    ops_handle: str,
    rho_grid: NDArray[np.float64],
    state: dict,
    ctx: dict,
) -> NDArray[np.float64]:
    """一代 nspin=2 SCF：两通道求解 → **(ρ_total, m) 过产品面 symmetrize_rho_g 一次** → 混合。"""
    generation = reference_spin._run_generation_spin(session, staged, rho_grid, state["wfc_start"])
    total_new, moment_new = _split_total_and_magnetization(generation["rho_new"])
    total_in, moment_in = _split_total_and_magnetization(rho_grid)
    pair = np.stack(
        [fft_grid_to_g(total_new, grid_shape), fft_grid_to_g(moment_new, grid_shape)], axis=-1
    )
    pair_handle = materialise(session_id, "rho_pair_g", pair)
    record = symmetry_tools.symmetrize_rho_g(
        session_id=session_id, symmetry_ops=ops_handle, rho_g=pair_handle, write_back=False
    )
    assert "error" not in record, record.get("error")
    state["symmetry_calls"] += 1
    slot = np.asarray(
        resolve_array(record["handles"]["rho_g_sym"], session_id), dtype=np.complex128
    )
    total_sym = np.real(fft_g_to_grid(slot[:, 0], grid_shape))
    moment_sym = np.real(fft_g_to_grid(slot[:, 1], grid_shape))
    drho = _calc_spin_drho(
        total_sym - total_in, moment_sym - moment_in, ctx["volume_per_point"], ctx["n_electrons"]
    )
    free_energy = float(generation["terms"]["free_energy"])
    state["converged"] = check_rho_e_conv(
        drho, free_energy, state["previous_free"], float(TIGHT["tol_drho"]),
        float(TIGHT["tol_energy"]),
    )
    state["previous_free"] = free_energy
    state["generation"] = generation
    if state["converged"]:
        return rho_grid
    total_next, state["history"] = mix_rho(total_sym, total_in, state["history"], "pulay", 0.4, 8)
    moment_next, state["history_spin"] = mix_rho(
        moment_sym, moment_in, state["history_spin"], "pulay", 0.4, 8
    )
    state["wfc_start"] = generation["wfc"]
    return _split_density_by_magnetization(total_next, moment_next, 2)


def _run_spin_loop(session: object, session_id: str, config: dict, ops_handle: str) -> dict:
    """nspin=2 磁群 ir-k 逐代环（每代恰一次产品面 ``symmetrize_rho_g``；无融合）。"""
    staged = _stage_config(session, config)
    grid_shape = tuple(int(value) for value in staged["pws"]["grid_shape"])
    ctx = {
        "volume_per_point": float(session.volume) / float(staged["pws"]["npt"]),
        "n_electrons": float(staged["number_of_electrons"]),
    }
    state: dict = {
        "history": [],
        "history_spin": [],
        "previous_free": None,
        "wfc_start": None,
        "generation": {},
        "converged": False,
        "iterations": 0,
        "symmetry_calls": 0,
    }
    rho_grid = np.asarray(staged["rho_grid"], dtype=np.float64)
    for iteration in range(1, int(TIGHT["max_iter"]) + 1):
        state["iterations"] = iteration
        rho_grid = _spin_generation(
            session, session_id, staged, grid_shape, ops_handle, rho_grid, state, ctx
        )
        if state["converged"]:
            break
    raw_forces = reference_loop._calc_forces(session, staged, state["generation"])
    charge = float(
        ctx["volume_per_point"] * np.sum(np.asarray(rho_grid, dtype=np.float64).sum(axis=-1))
    )
    return {
        "energy": float(state["generation"]["terms"]["energy"]),
        "free_energy": float(state["generation"]["terms"]["free_energy"]),
        "charge": charge,
        "converged": bool(state["converged"]),
        "iterations": int(state["iterations"]),
        "symmetry_calls": int(state["symmetry_calls"]),
        "raw_forces": np.asarray(raw_forces, dtype=np.float64),
    }


def run_afm_chain(label: str, monkeypatch: pytest.MonkeyPatch) -> dict:
    """产品面 nspin=2 磁群 ir-k 全链在某轨道会话上跑完（SI-2 慢门同一物理链）。

    链内**只**经产品面 tool 调对称性：``calc_symmetry_ops(magnetization)`` → ``calc_ir_kpoints``
    → 每代 ``symmetrize_rho_g``(A 基 (total,m)) → 收敛后 ``symmetrize_forces``；装配腿复用
    Session facade 的 nspin=2 原语（与 ``reference_scf`` 同一产品 Session 面，SI-2 已登记偏离）。

    计数门：链首清 prep 缓存 ⇒ 返回的 ``counts``（ops 探测 / ir-k 折叠 / 群平均核）与
    ``symmetry_calls`` 自洽；「跨 SCF 步再取同几何」由调用方在链后再调 tool 验命中。
    """
    reset_books()
    counts = install_counters(monkeypatch)
    config = prepare_input(
        scf_si_input(kmesh=CHAIN_KMESH, nspin=2, initial_magnetization=AFM_SEED)
    )
    folded = probe_and_fold(CUBIC_CELL, CUBIC_POSITIONS, seed=True)
    ops_handle = str(folded["ops"]["handles"]["artifact"])
    ir_kpoints = folded["ir_kpoints"]
    with opened_track(label) as (session_id, session):
        monkeypatch.setattr(
            reference_loop, "make_mp_kmesh", lambda cell, kmesh: (ir_kpoints, None)
        )
        loop = _run_spin_loop(session, session_id, config, ops_handle)
        force_record = symmetry_tools.symmetrize_forces(
            session_id=session_id,
            symmetry_ops=ops_handle,
            forces=np.asarray(loop.pop("raw_forces")).tolist(),
            write_back=True,
        )
    assert "error" not in force_record, force_record.get("error")
    raw_max = float(force_record["diagnostics"]["max_abs_in"])
    return {
        **loop,
        "forces": np.asarray(force_record["data"]["forces"], dtype=np.float64),
        "forces_record": force_record,
        "raw_force_eV": raw_max * HA_BOHR_TO_EV_ANGSTROM,
        "counts": counts,
        "ops_record": folded["ops"],
        "ir_record": folded["ir"],
        "ir_kpoints": ir_kpoints,
        "chain_config": config,
    }
