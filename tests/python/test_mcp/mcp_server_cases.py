"""16c-3 MCP server 端到端测试的共享 helper（唯一命名，避免 sibling 裸名碰撞）。

本模块**不是**测试模块（不匹配 ``test_*.py``）：它承载两个测试模块共用的一次性基础设施——

- :class:`Bridge` —— in-process MCP client 的同步薄适配（``await bridge.call("setup", …)``）；
- :func:`prepared_input` / :func:`wire` —— Si 金刚石 Γ-only 输入的两种口径（归一化 Bohr/Hartree
  与"上帧前 JSON 友好化"，因为 ``si_input`` 的 ``cell`` 是 ndarray）；
- :func:`open_agent_scf` —— 任务卡 16c-3 的核心：**agent 即引擎**（F-ORCH）的逐轮原语 SCF 全走
  ``tools/call``（禁在测试里拼 ``adm.session`` 的 SCF 组合）；
- :func:`threads_energy` / :func:`gpu_skip_reason` / :func:`mpi_skip_reason` —— 冒烟用例的对照
  基准与库条件判定（缺依赖显式 skip，绝不假装通过）。

导入顺序：``numpy`` 先于 ``adm``（与本目录其它模块同一理由，见 ``mcp_cases`` docstring）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
_EXTRA_PATHS = (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
)
for _extra in _EXTRA_PATHS:
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.scf.davidson import DEFAULT_ENERGY_TOLERANCE  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.schedule import SCF_SCHEDULE_FLOOR  # noqa: E402
from adm.session import reference_scf  # noqa: E402
from fastmcp import Client  # noqa: E402
from test_scf.conftest import si_input  # noqa: E402
from test_session.test_reference.conftest import ORACLE_TOL, SCF_KWARGS  # noqa: E402

__all__ = [
    "SAME_COMPOSITION_TOL",
    "SCF_KWARGS",
    "TOL",
    "Bridge",
    "close_all_sessions",
    "gpu_skip_reason",
    "mpi_skip_reason",
    "open_agent_scf",
    "payload",
    "prepared_input",
    "raw_input",
    "threads_energy",
    "wire",
]

#: 收敛量容差（与 ``test_session/test_reference`` 的 oracle 门同一口径）。
TOL = ORACLE_TOL
#: 逐代能量/Δρ 轨迹的"同一组合"容差（与 ``test_primitive_independence`` 同值）。
SAME_COMPOSITION_TOL = 1e-8


def payload(result: object) -> dict:
    """``CallToolResult`` → tool 返回的 metadata dict（注册口径是 text JSON，非结构化输出）。"""
    assert not getattr(result, "is_error", False), f"tool 报错：{result!r}"
    blocks = [
        block.text for block in getattr(result, "content", ()) if getattr(block, "type", "") == "text"
    ]
    if blocks:
        return json.loads("".join(blocks))
    structured = getattr(result, "structured_content", None)
    assert isinstance(structured, dict), f"tool 返回既无 text 也无 structured：{result!r}"
    return structured


class Bridge:
    """一次 in-process 会话里的 tool 调用适配（帧与 stdio 同形，无子进程/无 socket）。"""

    def __init__(self, client: Client) -> None:
        self._client = client
        self._descriptions: dict[str, str] = {}

    async def call(self, name: str, **arguments: object) -> dict:
        return payload(await self._client.call_tool(name, arguments))

    async def listing(self) -> list[object]:
        """``tools/list``（顺带缓存 description，供清单类断言不重复发请求）。"""
        tools = await self._client.list_tools()
        self._descriptions = {tool.name: tool.description or "" for tool in tools}
        return tools

    def describe(self, name: str) -> str:
        assert self._descriptions, "先 await bridge.listing()"
        return self._descriptions[name]


def prepared_input() -> dict:
    """Si 金刚石 Γ-only 的归一化输入（Bohr/Hartree；与 reference_scf oracle 同一份）。"""
    return prepare_input(si_input())


def raw_input() -> dict:
    """Si 金刚石 Γ-only 的**原始**输入（Å 契约；skill 类 tool 的内部再 ``prepare_input``）。"""
    return si_input()


def wire(value: object) -> object:
    """Python/numpy 值 → MCP 帧能编码的 JSON 值（``si_input`` 的 ``cell`` 是 ndarray）。"""
    if isinstance(value, dict):
        return {str(key): wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def close_all_sessions() -> None:
    """收尾：释放进程级注册表里的全部会话 + 清两张槽表（module 作用域夹具的 teardown）。"""
    from adm.mcp import _tools_numeric
    from adm.mcp._registry import default_registry
    from adm.mcp._values import reset

    table = default_registry()
    for session_id in table.session_ids():
        table.close(session_id)
        _tools_numeric.reset_mix_history(session_id)
    reset()


async def open_agent_scf(
    config: dict,
    *,
    use_nlcc: bool = True,
    scf_kwargs: dict | None = None,
    backend: str = "threads",
    session_args: dict | None = None,
    mix_method: str = "pulay",
    mix_alpha: float = 0.4,
    mix_history_size: int = 8,
) -> dict:
    """经 MCP 逐轮编排跑一次 Si Γ SCF，返回收敛量与中途元数据（**不** close：供数据平面用例）。

    每一步都是独立 ``tools/call``（禁 fusion，F-RHO/F-MIX）：备料 → setup → 六组 allocate →
    三组 init + 波函数 → 每轮（三势 → ``potential_grid`` → ``solve_warm``（``energy_tolerance=ethr``）
    → 占据 → ρ 累加 → 能量 → Δρ → ``calc_density_residual_energy`` → ``get_davidson_conv_thr``
    → 收敛判定 → 混合）→ ``push_field`` 写回驻留 ρ → ``forces``。大数组全程只传 ``buf://`` 句柄。
    自适应本征阈值（ADR-0083 D8/D11）：``ethr_prev`` 是编排循环局部值（首轮锚值 =
    ``DEFAULT_ENERGY_TOLERANCE``，与 ``reference_scf`` 同一调度）；每代 ``dr2`` → QE ``ethr`` 律。

    Args
        config: ``prepare_input`` 的归一化输入（Bohr / Hartree）。
        use_nlcc: XC 输入是否含 NLCC 芯密度。``True``（缺省）= 手上有芯句柄就喂给
            ``calc_vh_vloc_vxc`` / ``calc_energy``（与 ``reference_scf`` 缺省同口径）；
            ``False`` = 应力 FD harness 的口径（解析侧没有芯密度视图，两侧必须同一物理）。
        scf_kwargs: ``max_iter`` / ``tol_drho`` / ``tol_energy`` 覆盖（缺省用 ``SCF_KWARGS``）；
            应力对照需要 ``reference_scf`` 的紧口径（``1e-11``）才能逐位比较解析值。
        backend: ``init_session`` 后端（缺省 ``"threads"``；缺省值逐字保持旧行为）。
        session_args: 后端专属 ``init_session`` 入参覆盖（缺省 ``{"n_threads": 1}`` 逐字旧行为）；
            MPI 轨传 ``{"n_ranks": 1, "rpc_timeout": 120.0}``（client 零 MPI）。
        mix_method: 混合方法（缺省 ``"pulay"`` 逐字旧行为）；``"linear"`` 走线性混合。
        mix_alpha: 线性混合系数 / Pulay 降级系数（缺省 ``0.4`` 逐字旧行为）。
        mix_history_size: Pulay 历史长度（缺省 ``8`` 逐字旧行为）。
    """
    from adm.mcp.server import build_server

    options = dict(SCF_KWARGS if scf_kwargs is None else scf_kwargs)
    server = build_server()
    async with Client(server) as client:
        bridge = Bridge(client)
        await bridge.listing()

        cell = np.asarray(config["cell"], dtype=np.float64)
        positions = np.asarray(config["atom_positions"], dtype=np.float64)
        species_index = np.asarray(config["species_index"], dtype=np.int32)
        cutoff = float(config["cutoff_hartree"])
        divisions = [int(value) for value in config["kmesh"]]

        # ---- 备料（无会话；大产物只回 buf://prep/... 句柄） ----
        upf = await bridge.call("read_upf", path=str(config["pp_paths"][0]))
        upf_reference = str(upf["handles"]["artifact"])
        species = upf["diagnostics"]
        kmesh = await bridge.call("make_mp_kmesh", cell=cell.tolist(), divisions=divisions)
        k_cart = kmesh["data"]["k_cart"]
        kweights = kmesh["data"]["weights"]
        await bridge.call(
            "generate_gbas_k", cell=cell.tolist(), cutoff_hartree=cutoff, k_cart=k_cart
        )
        charges = [float(species["z_valence"])] * int(positions.shape[0])
        n_electrons = float(sum(charges))
        plan = await bridge.call("estimate_nbands", number_of_electrons=n_electrons)
        nband = int(plan["data"]["nband"])
        vnn = await bridge.call(
            "calc_vnn",
            cell=cell.tolist(),
            atom_positions=positions.tolist(),
            charges=charges,
            cutoff_rho_hartree=4.0 * cutoff,
        )
        ewald = float(vnn["data"])
        angular_per_species = [[int(value) for value in species["angular_momenta"]]]
        angular = [int(value) for value in species["angular_momenta"]] * int(positions.shape[0])
        presence = [1 if species["has_nlcc"] else 0]

        # ---- 会话：setup + 六组分配 ----
        opened = await bridge.call(
            "init_session", backend=backend, **(session_args or {"n_threads": 1})
        )
        session_id = str(opened["context"]["session_id"])
        await bridge.call(
            "setup",
            session_id=session_id,
            lattice=cell.ravel().tolist(),
            cutoff=cutoff,
            k_cart=k_cart,
        )
        await bridge.call(
            "allocate_eigensolve", session_id=session_id, nband=nband, expansion_factor=2
        )
        # 多物种惯例：逐原子角动量串起来、natom=1（秩 = 全部投影子列数和）。
        await bridge.call("allocate_kb", session_id=session_id, angular_momenta=angular, natom=1)
        await bridge.call("allocate_rho", session_id=session_id)
        await bridge.call("allocate_potential", session_id=session_id)
        await bridge.call(
            "allocate_forces",
            session_id=session_id,
            natom=int(positions.shape[0]),
            angular_by_species=angular_per_species,
            radial_sizes=[int(species["mesh_size"])],
            presence=presence,
            species_index=species_index.tolist(),
            cutoff_rho_hartree=4.0 * cutoff,
        )

        # ---- 三组 init（位置/电荷 → KB 表/形状因子 → G+k 动能/KB 列 → 原子 ρ 初猜 → 波函数） ----
        await bridge.call(
            "set_positions_charges",
            session_id=session_id,
            positions=positions.tolist(),
            charges=charges,
        )
        await bridge.call(
            "init_kbproj_vloc_core_tables", session_id=session_id, pseudopotential=upf_reference
        )
        await bridge.call(
            "init_gplusk_ekin_kb",
            session_id=session_id,
            pseudopotential=upf_reference,
            species_index=species_index.tolist(),
            positions=positions.tolist(),
            k_cart=k_cart,
        )
        atomic = await bridge.call(
            "init_rho_from_atomic",
            session_id=session_id,
            pseudopotential=upf_reference,
            species_index=species_index.tolist(),
            positions=positions.tolist(),
        )
        rho_in = str(atomic["handles"]["rho_in"])
        core = atomic["handles"].get("rho_core_grid") if use_nlcc else None
        rho_core = None if core is None else str(core)
        nk = max(1, len(k_cart))
        for ik in range(nk):
            await bridge.call("init_wfc", session_id=session_id, ik=ik, nband=nband)

        # ---- 逐轮：每条都是独立 tool ----
        previous_free_energy: float | None = None
        energy_history: list[float] = []
        drho_history: list[float] = []
        ethr_history: list[float] = []
        dr2_history: list[float] = []
        ethr_prev = float(DEFAULT_ENERGY_TOLERANCE)
        converged = False
        terms: dict = {}
        evaluation: dict = {}
        occupations: dict = {}
        occupation_reference = ""
        rho_out = ""
        for _iteration in range(1, int(options["max_iter"]) + 1):
            await bridge.call(
                "calc_vh_vloc_vxc",
                session_id=session_id,
                rho_val_grid=rho_in,
                pseudopotential=upf_reference,
                species_index=species_index.tolist(),
                positions=positions.tolist(),
                rho_core_grid=rho_core,
            )
            await bridge.call("potential_grid", session_id=session_id)
            ethr_history.append(ethr_prev)
            evaluation = await bridge.call(
                "solve_warm",
                session_id=session_id,
                ik=0,
                nband=nband,
                energy_tolerance=ethr_prev,
            )
            occupations = await bridge.call(
                "calc_occupation",
                session_id=session_id,
                kweights=kweights,
                n_electrons=n_electrons,
                sigma=0.0,
                evals_by_k=[evaluation["data"]["evals"]],
                method="fermi-dirac",
            )
            occupation_reference = str(occupations["handles"]["occupation"])
            accumulated = await bridge.call(
                "accumulate_rho",
                session_id=session_id,
                occupations_by_k=occupation_reference,
                kweights=kweights,
            )
            rho_out = str(accumulated["handles"]["rho_out"])
            terms = await bridge.call(
                "calc_energy",
                session_id=session_id,
                occupations_by_k=occupation_reference,
                kweights=kweights,
                ewald_energy=ewald,
                entropy=float(occupations["data"]["entropy"]),
                smearing_sigma=0.0,
                rho_val_grid=rho_in,
                rho_core_grid=rho_core,
                number_of_bands=occupations["data"]["number_of_bands"],
            )
            free_energy = float(terms["data"]["free_energy"])
            residual = await bridge.call(
                "calc_drho",
                session_id=session_id,
                rho_new=rho_out,
                rho_old=rho_in,
                number_of_electrons=n_electrons,
            )
            drho = float(residual["data"]["drho"])
            drho_history.append(drho)
            energy_history.append(float(terms["data"]["energy"]))
            residual_energy = await bridge.call(
                "calc_density_residual_energy",
                session_id=session_id,
                rho_out=rho_out,
                rho_in=rho_in,
            )
            dr2_history.append(float(residual_energy["data"]["dr2"]))
            threshold = await bridge.call(
                "get_davidson_conv_thr",
                ethr_prev=ethr_prev,
                dr2_energy=float(residual_energy["data"]["dr2"]),
                n_electrons=n_electrons,
                floor=SCF_SCHEDULE_FLOOR,
            )
            ethr_prev = float(threshold["data"]["ethr_next"])
            verdict = await bridge.call(
                "check_rho_e_conv",
                drho=drho,
                free_energy=free_energy,
                previous_free_energy=previous_free_energy,
                tol_drho=float(options["tol_drho"]),
                tol_energy=float(options["tol_energy"]),
            )
            previous_free_energy = free_energy
            converged = bool(verdict["data"]["converged"])
            if converged:
                break
            mixed = await bridge.call(
                "mix_rho",
                session_id=session_id,
                rho_out=rho_out,
                rho_in=rho_in,
                method=mix_method,
                alpha=mix_alpha,
                history_size=mix_history_size,
            )
            rho_in = str(mixed["handles"]["rho_in"])

        # ---- 收敛后：写回驻留 ρ（力的前置）→ 力 ----
        await bridge.call("push_field", session_id=session_id, field="rho_grid", data=rho_out)
        forces = await bridge.call(
            "forces",
            session_id=session_id,
            species_index=species_index.tolist(),
            angular_by_species=angular_per_species,
            presence=presence,
            occupations_by_k=occupation_reference,
            kweights=kweights,
        )
        return {
            "session_id": session_id,
            "nband": nband,
            "nk": nk,
            "n_electrons": n_electrons,
            "ewald_energy": ewald,
            "converged": converged,
            "n_iterations": len(drho_history),
            "energy": float(terms["data"]["energy"]),
            "free_energy": float(terms["data"]["free_energy"]),
            "entropy": float(occupations["data"]["entropy"]),
            "evals": [float(value) for value in evaluation["data"]["evals"]],
            "occupation": [float(value) for value in occupations["data"]["occupations"][0]],
            "occupation_reference": occupation_reference,
            "forces": np.asarray(forces["data"]["forces"], dtype=np.float64),
            "forces_status": str(forces["diagnostics"].get("status", "")),
            "energy_history": energy_history,
            "drho_history": drho_history,
            "ethr_history": ethr_history,
            "dr2_history": dr2_history,
            # 后续 tool（如 calc_stress）需要的备料/会话槽句柄与标量（agent 手里本来就有的东西）。
            "upf_reference": upf_reference,
            "positions": positions.tolist(),
            "charges": charges,
            "kweights": [float(value) for value in kweights],
            "angular_by_species": angular_per_species,
            "energy_terms": dict(terms["data"]),
            "use_nlcc": bool(use_nlcc),
        }


def threads_energy() -> float:
    """threads 轨参考环的能量（GPU 冒烟的对照基准；模块级缓存避免重复跑参考环）。"""
    cached = globals().get("_THREADS_ENERGY")
    if cached is None:
        from adm.session import Session

        session = Session()
        try:
            cached = float(reference_scf(session, prepared_input(), **SCF_KWARGS)["energy"])
        finally:
            session.clean()
        globals()["_THREADS_ENERGY"] = cached
    return cached


def gpu_skip_reason() -> str | None:
    """GPU 轨不可用的原因（``None`` = 可用）；缺 cupy/设备/``_core`` 一律显式 skip。"""
    from gpu_cases import GPU_SKIP_REASON

    return GPU_SKIP_REASON


def mpi_skip_reason() -> str | None:
    """MPI 轨冒烟的库条件：客户端依赖可导入 + 二进制在 + mpirun 在 + ``ldd`` 无缺失库。"""
    try:
        from adm.session._mpi import mpirun_path
    except ImportError as error:  # RPC 客户端依赖（msgpack）只在装了的 env 里可用
        return f"MPI 轨客户端不可导入（{error}）：用装了 RPC 依赖的环境跑本用例"

    binary = Path(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
    if not binary.is_absolute():
        binary = REPO_ROOT / binary
    if not binary.exists():
        return f"缺 server 二进制 {binary}（构建见 docs/env/08-server-build.md）"
    if mpirun_path() is None:
        return "PATH 上没有 mpirun"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return (
            "server 二进制动态库不全：MPI 拉起侧需先导出前缀库路径"
            "（LD_LIBRARY_PATH / OPAL_PREFIX，见 docs/env/08-server-build.md §2）"
        )
    return None
