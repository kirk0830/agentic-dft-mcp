"""wave-8/19d 发布门：``calc_symmetry_ops`` + ``symmetrize_rho_g`` 经 MCP 的**三轨**实测。

**被测的两条 tool**

1. ``calc_symmetry_ops``（无会话、备料族）：Si 金刚石 → 227 / Fd-3m / 48 操作，大产物回
   ``buf://prep/`` 句柄；spglib 缺失时回 ``error.code = missing_dependency`` 的同构 metadata
   （五要素键齐全、不抛裸异常）。
2. ``symmetrize_rho_g``（会话、非热点数值族）：读驻留 ``rho_g`` → 逐通道群平均 → 经布局桥
   （``density_g_rows`` 的 Miller 三元组）写回驻留 ``rho_g``，另回 ``rho_g_sym`` 会话槽句柄；
   诊断带 ``max|Δρ(G)|``、``G = 0`` 电荷不变、``write_back`` 标签。

**期望值来源（不是实现自证）**

- **oracle 口径**：``adm.scf.driver._symmetry._symmetrize_density`` 在 SCF 内部走
  ``rho_grid → fft_grid_to_g → calc_symmetrized_rho_g(..., pws["integer_triples"], grid_shape)``。
  本测试做两层对照：(a) 用同一组公开函数、同一 ``pws`` 三元组独立重算（**不走会话布局桥**），
  与 MCP 路径逐元素对照；(b) 直接**只读调用** oracle 的 ``_symmetrize_density``，在实空间口径
  对照。两层都取 ``≤ 1e-12``（同一核 + 同一输入 ⇒ 实测 0.0 / ~1e-14 FFT 往返噪声）。
- **``G = 0`` 电荷守恒**：群平均保 ``Σ_G``，故 ``ρ(0)``（∝ 电子数）只能差群平均那一层舍入。
- **幂等**：群平均是投影（``P² = P``）。对**已写回驻留**的密度再对称化一次，``max|Δρ| ≤ 1e-12``
  ——这是"写回的是投影不动点"的直接证据，不是拿三轨各自的重算噪声当物理。
- **继续 SCF 不破坏**：写回后从收敛态（skill 的 ``rho_in`` 槽 + 已 staging 的波函数/KB 表）继续
  一步原语 SCF（三势 → ``potential_grid`` → ``solve_warm`` → 占据 → ρ 累加 → 能量 → Δρ → 收敛
  判定），``drho ≤ tol_drho`` 且自由能对首跑收敛值 ``≤ tol_energy``。注意生产语义：下一次
  ``calc_vh_vloc_vxc`` 会用它的 ``rho_val_grid`` 覆盖驻留 ``rho_g``（``_staging.py`` 文档化），
  故本腿钉的是"新写入口没把会话状态机弄坏 + 收敛态仍是 SCF 映射的不动点"，不是 warmed-start 的
  能量下降（``run``/``reference_scf`` 每次从原子初猜重新 staging）。

**Si 构型为何禁用 NLCC**：``Si.pz-n-nc.UPF`` 带 NLCC 芯密度，而芯网格是 ``reference_scf`` 的
caller-owned 缓冲、不经 MCP 句柄回传；继续 SCF 要与首跑同一物理，两侧统一 ``use_nlcc=False``
（本门只测对称化，不测 NLCC）。

**三轨**：threads（零拷贝 numpy 视图）/ gpu（cupy device 槽）/ mpi（RPC 快照，client 零 MPI）；
缺依赖/缺二进制的轨显式 skip，绝不假装通过。

运行（abk-gpu + MCP SDK + GPU/MPI 环境）：

    python -m pytest tests/python/test_mcp/test_mcp_server_symmetry.py -q
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
pytest.importorskip("spglib", reason="对称化路径需要 spglib（可选依赖，缺包显式跳过）")

from adm.mcp._prep_cache import clear_prep_cache  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._tools_symmetry import calc_symmetry_ops as symmetry_ops_tool  # noqa: E402
from adm.mcp._tools_symmetry import symmetrize_rho_g as symmetrize_tool  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import (  # noqa: E402
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
    enumerate_planewaves,
    fft_g_to_grid,
)
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.schedule import SCF_SCHEDULE_FLOOR  # noqa: E402
from adm.scf.driver._symmetry import _symmetrize_density  # noqa: E402  (oracle，只读参照)
from adm.session import density_g_rows, density_g_triples, gather_rows, scatter_rows  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    SCF_KWARGS,
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    raw_input,
    wire,
)
from si_fixtures import (  # noqa: E402
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_K_CART,
    SI_POSITIONS_BOHR,
)
from test_session.test_reference.conftest import assert_close  # noqa: E402  (卡 B 助手，禁另造)


pytestmark = pytest.mark.usefixtures("enable_all_groups")

BACKENDS = ("threads", "gpu", "mpi")
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 自己拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}

#: MCP 路径 vs oracle 的逐元素判据 = ``ORACLE_TOL + ORACLE_RTOL·|oracle|``（house norm，
#: 卡 B ``assert_close`` 单一口子；同一核 + 同一输入，三轨只差 FFT/归约序）。
ORACLE_TOL = 1e-12
#: 相对项复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值（跨构建 house norm 已定档，禁重复校准；与 rank 无关，
#: 三轨同值，不接 MPI 分档）。A1.7② 实测定档：本机 abk-gpu 三轨实测 G 空间 ``max|mcp-oracle| = 0.0``、
#: 实空间口径 ``6.939e-17 ~ 1.110e-16``（量级 O(1e-1)）⇒ 选定界 ``1e-12 + 1e-10·|oracle|``，
#: 裕度 ≥1e6×（≥3×）。跨构建差异只补这一档，不放宽物理不变量（``CHARGE_TOL`` 保持纯绝对）。
ORACLE_RTOL = 1e-10
#: 群平均是投影算子 ⇒ 已对称输入再对称化只差舍入。
IDEMPOTENT_TOL = 1e-12
#: 本门 skill 的 SCF 收敛门：``tol_drho`` 取 1e-9（比 SCF_KWARGS 的 1e-8 严一档）——ADR-0083 D11
#: schedule 下限 5e-12 下，首跑停在 1e-8 门边时"继续一步"可能落在 1.8e-8 量级（Pulay 末步）；
#: 收紧首跑使收敛态成为真正的不动点，同时保留 ``continued drho ≤ tol_drho`` 原断言不放松。
SYMMETRY_SKILL_KWARGS = {**SCF_KWARGS, "tol_drho": 1e-9}
#: ``G = 0`` 电荷守恒（只差群平均那一层舍入）。
CHARGE_TOL = 1e-12

#: 金刚石 Fd-3m 的原胞阶（与 test_symmetry.py 的独立推导一致：192/4 = 48）。
DIAMOND_OPERATIONS = 48
DIAMOND_GROUP = (227, "Fd-3m")

#: 错误 metadata 的五要素键（成功/失败同构；ADR-0042 D5）。
METADATA_FIVE = ("physical_description", "format", "units", "context", "diagnostics")


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例起止清 prep 缓存与句柄表（prod 缓存跨用例会抹掉缺包/重探测用例的区分度）。"""
    clear_prep_cache()
    yield
    close_all_sessions()
    clear_prep_cache()


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _ops_from_record(record: dict) -> dict:
    """``calc_symmetry_ops`` 回传 → ``{"rotations", "translations"}``（内联小数组）。"""
    assert "error" not in record, record.get("error")
    return {
        "rotations": np.asarray(record["data"]["rotations"], dtype=np.int64),
        "translations": np.asarray(record["data"]["translations"], dtype=np.float64),
    }


async def _continue_from_converged(
    bridge: Bridge, session_id: str, report: dict, config: dict, artifact: str
) -> dict:
    """写回之后从收敛态继续**一步**原语 SCF（全部经独立 tool 调用，禁在测试里拼组合原语）。"""
    positions = np.asarray(config["atom_positions"], dtype=np.float64).tolist()
    species_index = np.asarray(config["species_index"], dtype=np.int32).tolist()
    kweights = [1.0]  # Si Γ-only（config 的 kmesh 是 [1, 1, 1]）
    rho_in = str(report["handles"]["rho_in"])
    n_electrons = float(report["data"]["n_electrons"])
    ewald = float(report["data"]["energy_terms"]["ewald"])
    status = await bridge.call("session_status", session_id=session_id)
    nband = int(status["scalars"]["nband"])

    await bridge.call(
        "calc_vh_vloc_vxc",
        session_id=session_id,
        rho_val_grid=rho_in,
        pseudopotential=artifact,
        species_index=species_index,
        positions=positions,
    )
    await bridge.call("potential_grid", session_id=session_id)
    # 收敛态固定点判据须与 oracle 的调度阈值一致（ADR-0083 D11：reference_scf 末代 ethr 降到
    # SCF_SCHEDULE_FLOOR）；用缺省 1e-10 会让"继续一步"与本征容差失配、不再是不动点。
    evaluation = await bridge.call(
        "solve_warm",
        session_id=session_id,
        ik=0,
        nband=nband,
        energy_tolerance=SCF_SCHEDULE_FLOOR,
    )
    assert "error" not in evaluation, evaluation.get("error")
    occupation = await bridge.call(
        "calc_occupation",
        session_id=session_id,
        kweights=kweights,
        n_electrons=n_electrons,
        sigma=0.0,
        evals_by_k=[evaluation["data"]["evals"]],
        method="fermi-dirac",
    )
    reference = str(occupation["handles"]["occupation"])
    accumulated = await bridge.call(
        "accumulate_rho", session_id=session_id, occupations_by_k=reference, kweights=kweights
    )
    terms = await bridge.call(
        "calc_energy",
        session_id=session_id,
        occupations_by_k=reference,
        kweights=kweights,
        ewald_energy=ewald,
        entropy=float(occupation["data"]["entropy"]),
        smearing_sigma=0.0,
        rho_val_grid=rho_in,
        number_of_bands=occupation["data"]["number_of_bands"],
    )
    assert "error" not in terms, terms.get("error")
    residual = await bridge.call(
        "calc_drho",
        session_id=session_id,
        rho_new=str(accumulated["handles"]["rho_out"]),
        rho_old=rho_in,
        number_of_electrons=n_electrons,
    )
    drho = float(residual["data"]["drho"])
    free_energy = float(terms["data"]["free_energy"])
    verdict = await bridge.call(
        "check_rho_e_conv",
        drho=drho,
        free_energy=free_energy,
        previous_free_energy=float(report["data"]["free_energy"]),
        tol_drho=float(SCF_KWARGS["tol_drho"]),
        tol_energy=float(SCF_KWARGS["tol_energy"]),
    )
    return {
        "drho": drho,
        "free_energy": free_energy,
        "energy": float(terms["data"]["energy"]),
        "converged": bool(verdict["data"]["converged"]),
    }


async def _measure(backend: str) -> dict:
    """一格一轨：skill SCF → 驻留 ρ(G) → ``calc_symmetry_ops`` → 写回 → 幂等 → 继续 SCF。"""
    raw = raw_input()
    config = prepare_input(raw)
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32).tolist()
    pws = enumerate_planewaves(cell, float(config["cutoff_hartree"]))
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    npt = int(pws["npt"])

    async with Client(build_server()) as client:
        bridge = Bridge(client)
        names = {tool.name for tool in await bridge.listing()}
        opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        try:
            # 1) 收敛态：skill 把密度/波函数/势 staging 一次性铺好（与 reference_scf 同一环）。
            report = await bridge.call(
                "run_to_convergence",
                session_id=session_id,
                config=wire(raw),
                use_nlcc=False,
                **SYMMETRY_SKILL_KWARGS,
            )
            assert "error" not in report, report.get("error")
            assert report["data"]["converged"] is True, (
                f"{backend}: SCF 未收敛（{report['data']['n_iterations']} 代）——本门前提不成立"
            )
            upf = await bridge.call("read_upf", path=str(config["pp_paths"][0]))
            artifact = str(upf["handles"]["artifact"])

            # 2) 一次三势调用把收敛价密度写进**驻留** rho_g（生产路径：_staging 内部 grid_to_g）。
            await bridge.call(
                "calc_vh_vloc_vxc",
                session_id=session_id,
                rho_val_grid=str(report["handles"]["rho_in"]),
                pseudopotential=artifact,
                species_index=species_index,
                positions=positions.tolist(),
            )
            session = default_registry().get(session_id)
            rows = np.asarray(density_g_rows(session), dtype=np.int64)
            resident = np.asarray(session.rho_g(), dtype=np.complex128).copy()
            density_c = scatter_rows(resident, rows, npt)
            triples = density_g_triples(session)

            # 3) 备料期空间群探测（Si 金刚石非平凡：48 个操作）
            ops_record = await bridge.call(
                "calc_symmetry_ops",
                cell=cell.tolist(),
                positions=positions.tolist(),
                symbols=["Si", "Si"],
            )
            ops = _ops_from_record(ops_record)
            artifact_ops = str(ops_record["handles"]["artifact"])

            # 4) 会话内群平均 + 写回驻留 rho_g
            record = await bridge.call(
                "symmetrize_rho_g",
                session_id=session_id,
                symmetry_ops=artifact_ops,
                write_back=True,
            )
            assert "error" not in record, record.get("error")
            symmetrized = np.asarray(
                resolve_array(record["handles"]["rho_g_sym"], session_id), dtype=np.complex128
            )
            resident_after = np.asarray(session.rho_g(), dtype=np.complex128).copy()

            # 5) 幂等：对**已写回**的驻留密度再对称化（write_back=False，不扰动驻留）
            again = await bridge.call(
                "symmetrize_rho_g",
                session_id=session_id,
                symmetry_ops=artifact_ops,
                write_back=False,
            )
            assert "error" not in again, again.get("error")
            again_sym = np.asarray(
                resolve_array(again["handles"]["rho_g_sym"], session_id), dtype=np.complex128
            )

            # 6) 写回后继续一步 SCF（收敛态的不动点性 + 会话状态机完好）
            continued = await _continue_from_converged(bridge, session_id, report, config, artifact)
        finally:
            await bridge.call("close", session_id=session_id)

    return {
        "backend": backend,
        "names": names,
        "grid_shape": grid_shape,
        "npt": npt,
        "artifact_ops": artifact_ops,
        "ops": ops,
        "ops_diagnostics": dict(ops_record["diagnostics"]),
        "ops_data": dict(ops_record["data"]),
        "record": record,
        "diagnostics": dict(record["diagnostics"]),
        "triples": triples,
        "density_c": density_c,
        "symmetrized": symmetrized,
        "resident_after": resident_after,
        "rows": rows,
        "again": dict(again["diagnostics"]),
        "again_sym": again_sym,
        "scf": dict(report["data"]),
        "continued": continued,
    }


@pytest.mark.parametrize("backend", BACKENDS)
def test_symmetrize_rho_g_matches_oracle_on_all_tracks(backend: str) -> None:
    """三轨：写回的对称密度 == oracle 内部对称化口径（house norm）+ 诊断/幂等/继续 SCF。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = asyncio.run(_measure(backend))
    diagnostics = measured["diagnostics"]
    pws = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    triples = np.asarray(pws["integer_triples"], dtype=np.int64)

    assert {"calc_symmetry_ops", "symmetrize_rho_g"} <= measured["names"], (
        f"{backend}: tools/list 缺对称性 tool"
    )
    # 布局桥：驻留行序的三元组必须逐位等于 C-order 展平网格的权威三元组。
    assert np.array_equal(measured["triples"], triples), (
        f"{backend}: density_g_triples 与 C-order 三元组不一致（群平均会搬到错误的 G）"
    )
    assert measured["grid_shape"] == tuple(int(v) for v in pws["grid_shape"])
    assert measured["npt"] == int(pws["npt"])

    # 空间群探测（Si 金刚石非平凡 + 溯源自检量）
    ops = measured["ops"]
    ops_diagnostics = measured["ops_diagnostics"]
    assert ops["rotations"].shape == (DIAMOND_OPERATIONS, 3, 3)
    assert (int(ops_diagnostics["number"]), str(ops_diagnostics["international"])) == DIAMOND_GROUP
    assert int(ops_diagnostics["n_operations"]) == DIAMOND_OPERATIONS
    # D2 契约同步：time_reversal 是逐 op 数组（非磁全 True），tool 面回传数组 + 计数。
    assert int(ops_diagnostics["n_time_reversal"]) == DIAMOND_OPERATIONS
    assert measured["ops_data"]["time_reversal"] == [True] * DIAMOND_OPERATIONS
    assert measured["artifact_ops"].startswith("buf://prep/")

    # oracle：同一组公开函数 + 同一 pws 三元组独立重算（不经会话布局桥）
    oracle = calc_symmetrized_rho_g(
        measured["density_c"], ops, triples, tuple(int(v) for v in pws["grid_shape"])
    )
    deviation = float(np.max(np.abs(measured["symmetrized"] - oracle)))
    print(
        f"[{backend}] max|mcp-oracle| = {deviation:.3e} "
        f"max|Δρ| = {float(diagnostics['max_delta_rho_g']):.3e} "
        f"Δcharge = {float(diagnostics['charge_delta']):.3e} "
        f"idem = {float(measured['again']['max_delta_rho_g']):.3e} "
        f"drho = {measured['continued']['drho']:.3e}"
    )
    # 卡 B 助手只判实量：复数数组逐实/虚部各走一次 house norm，保留虚部区分度（不静默丢虚部）。
    assert_close(measured["symmetrized"].real, oracle.real, atol=ORACLE_TOL, rtol=ORACLE_RTOL,
                 label=f"{backend}: mcp-oracle rho(G) real")
    assert_close(measured["symmetrized"].imag, oracle.imag, atol=ORACLE_TOL, rtol=ORACLE_RTOL,
                 label=f"{backend}: mcp-oracle rho(G) imag")

    # 更直接的 oracle 引用：``run`` 内部的实空间对称化（只读调用，禁改 oracle）。
    # 它内部就是 ``ρ(r) → fft_grid_to_g → calc_symmetrized_rho_g(..., pws 三元组) → fft_g_to_grid``
    # 的实部；两条路径在实空间对照只余 FFT 往返噪声。
    rho_grid = np.real(fft_g_to_grid(measured["density_c"], pws["grid_shape"]))
    oracle_grid = np.asarray(
        _symmetrize_density(rho_grid, ops, triples, tuple(int(v) for v in pws["grid_shape"]))
    )
    mcp_grid = np.real(fft_g_to_grid(measured["symmetrized"], pws["grid_shape"]))
    grid_deviation = float(np.max(np.abs(mcp_grid - oracle_grid)))
    print(f"[{backend}] max|mcp-oracle-rho(r)| = {grid_deviation:.3e}")
    assert_close(mcp_grid, oracle_grid, atol=ORACLE_TOL, rtol=ORACLE_RTOL,
                 label=f"{backend}: mcp-oracle rho(r)")

    # 诊断断言：通道/操作数/改变量/G=0 电荷守恒/write_back 标签
    assert int(diagnostics["channels"]) == 1
    assert int(diagnostics["n_operations"]) == DIAMOND_OPERATIONS
    assert str(diagnostics["source"]).startswith("resident rho_g")
    assert float(diagnostics["max_delta_rho_g"]) > 0.0, (
        "已收敛密度对群平均恒等 ⇒ 本门没有区分度"
    )
    assert abs(float(diagnostics["charge_before"])) > 0.0
    assert abs(float(diagnostics["charge_delta"])) <= CHARGE_TOL
    assert abs(float(diagnostics["zero_imag_after"]) - float(diagnostics["zero_imag_before"])) <= (
        CHARGE_TOL
    )
    assert str(diagnostics["write_back"]).startswith("resident rho_g")
    assert int(diagnostics["written_elements"]) == measured["npt"]

    # 写回路径：读回驻留 rho_g 经布局桥 == 返回的 rho_g_sym 会话槽（逐位）
    roundtrip = scatter_rows(measured["resident_after"], measured["rows"], measured["npt"])
    assert np.array_equal(roundtrip, measured["symmetrized"]), (
        f"{backend}: 写回驻留 rho_g 与回传 rho_g_sym 槽不一致（布局桥往返有损）"
    )

    # 幂等：已写回驻留的密度再对称化 = 投影不动点
    again = float(measured["again"]["max_delta_rho_g"])
    assert str(measured["again"]["write_back"]) == "disabled by caller"
    assert again <= IDEMPOTENT_TOL, f"{backend}: P²ρ ≠ Pρ（max|Δρ| = {again:.3e}）"
    assert np.max(np.abs(measured["again_sym"] - measured["symmetrized"])) <= IDEMPOTENT_TOL

    # 继续 SCF：收敛态仍是 SCF 映射的不动点，写回没有破坏会话状态机
    continued = measured["continued"]
    assert continued["converged"] is True, (
        f"{backend}: 写回后继续一步未判收敛（drho = {continued['drho']:.3e}）"
    )
    assert continued["drho"] <= float(SCF_KWARGS["tol_drho"])
    assert abs(continued["free_energy"] - float(measured["scf"]["free_energy"])) <= float(
        SCF_KWARGS["tol_energy"]
    )
    assert abs(continued["energy"] - float(measured["scf"]["energy"])) <= float(
        SCF_KWARGS["tol_energy"]
    )


def test_nspin2_total_m_basis_write_back_and_m_handle() -> None:
    """A (ρ_total, m) 对角基（SI-2/D4）：nspin=2 两通道逐 character；total 写驻留、m 回 caller-owned 槽。

    旧口径「多通道结果只回 rho_g_sym 不写驻留」已被 A 基取代：channel 0 (total) 写回驻留 ``rho_g``
    （经 density G 行序布局桥），channel 1 (m) 由 caller-owned 槽 ``rho_m_sym`` 句柄回传；
    nspin=1 标量路（``test_symmetrize_rho_g_matches_oracle_on_all_tracks``）逐位不变。
    """
    pws = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    npt = int(pws["npt"])
    support = np.asarray(pws["kinetic"], dtype=np.float64) <= 2.0 * SI_CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    rng = np.random.default_rng(1927)
    total = np.zeros(npt, dtype=np.complex128)
    moment = np.zeros(npt, dtype=np.complex128)
    count = int(support.sum())
    total[support] = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    moment[support] = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    two_channel = np.stack([total, moment], axis=-1)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            assert "error" not in opened, opened.get("error")
            session_id = str(opened["context"]["session_id"])
            try:
                await bridge.call(
                    "setup",
                    session_id=session_id,
                    lattice=SI_CELL_BOHR.ravel().tolist(),
                    cutoff=float(SI_CUTOFF_HARTREE),
                    k_cart=SI_K_CART.tolist(),
                )
                await bridge.call("allocate_rho", session_id=session_id)
                # 磁群 ops 由 SI-1 D3 种子磁矩入参给出（AFM [0.5, -0.5] → 227.130，θ 半对半）
                ops_record = await bridge.call(
                    "calc_symmetry_ops",
                    cell=SI_CELL_BOHR.tolist(),
                    positions=SI_POSITIONS_BOHR.tolist(),
                    symbols=["Si", "Si"],
                    magnetization=[0.5, -0.5],
                )
                ops = _ops_from_record(ops_record)
                ops["time_reversal"] = np.asarray(ops_record["data"]["time_reversal"], dtype=bool)
                ops_handle = str(ops_record["handles"]["artifact"])
                session = default_registry().get(session_id)
                before = np.asarray(session.rho_g(), dtype=np.complex128).copy()
                multichannel = symmetrize_tool(
                    session_id=session_id,
                    symmetry_ops=ops_handle,
                    rho_g=two_channel,
                    write_back=True,
                )
                after_multichannel = np.asarray(session.rho_g(), dtype=np.complex128).copy()
                # 槽名同名覆盖：必须在下一次对称化（disabled）之前解析多通道结果与 m 槽。
                slot = np.asarray(
                    resolve_array(multichannel["handles"]["rho_g_sym"], session_id),
                    dtype=np.complex128,
                )
                moment_slot = np.asarray(
                    resolve_array(multichannel["handles"]["rho_m_sym"], session_id),
                    dtype=np.complex128,
                )
                disabled = symmetrize_tool(
                    session_id=session_id,
                    symmetry_ops=ops_handle,
                    rho_g=two_channel,
                    write_back=False,
                )
                after_disabled = np.asarray(session.rho_g(), dtype=np.complex128).copy()
                return {
                    "multichannel": multichannel,
                    "disabled": disabled,
                    "ops": ops,
                    "before": before,
                    "after_multichannel": after_multichannel,
                    "after_disabled": after_disabled,
                    "slot": slot,
                    "moment_slot": moment_slot,
                    "resident_rows": np.asarray(density_g_rows(session), dtype=np.int64),
                    "npt": int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z),
                }
            finally:
                await bridge.call("close", session_id=session_id)

    measured = asyncio.run(scenario())
    multichannel = measured["multichannel"]
    disabled = measured["disabled"]
    assert "error" not in multichannel, multichannel.get("error")
    assert "error" not in disabled, disabled.get("error")
    assert measured["npt"] == npt
    diagnostics = multichannel["diagnostics"]
    # A (ρ_total, m) 对角基：chars/total,m；total 写驻留、m 回 caller-owned 槽
    assert int(diagnostics["channels"]) == 2
    assert diagnostics["characters"] == ["total", "magnetization"]
    assert "(ρ_total, m)" in str(diagnostics["basis"])
    assert str(diagnostics["write_back"]).startswith("resident rho_g ← channel 0 (total)")
    assert "rho_m_sym" in str(diagnostics["write_back"])
    assert int(diagnostics["written_elements"]) == npt
    assert diagnostics["grey_group"] is False
    assert str(diagnostics["source"]).startswith("caller-owned C-order")
    assert disabled["diagnostics"]["write_back"] == "disabled by caller"

    # 逐通道 character：total == calc_symmetrized_rho_g（逐位）；m == calc_symmetrized_magnetization_g（逐位）
    slot = measured["slot"]
    assert slot.shape == (npt, 2)
    triples = np.asarray(pws["integer_triples"], dtype=np.int64)
    reference_total = calc_symmetrized_rho_g(total, measured["ops"], triples, grid_shape)
    reference_moment = calc_symmetrized_magnetization_g(
        moment, measured["ops"], triples, grid_shape
    )
    assert np.array_equal(slot[:, 0], reference_total), "total 通道与 calc_symmetrized_rho_g 逐位不一致"
    assert np.array_equal(slot[:, 1], reference_moment), (
        "m 通道与 calc_symmetrized_magnetization_g 逐位不一致（磁群下 m 漏 (−1)^θ 是缺陷）"
    )
    assert np.array_equal(measured["moment_slot"], slot[:, 1])
    # m 通道在磁群（θ 半对半）下被投影（非恒等），G=0 净磁矩被压到 0。
    zero = int(np.flatnonzero(np.all(triples == 0, axis=1))[0])
    assert abs(slot[zero, 1]) <= 1e-12 * np.abs(slot[:, 1]).max()

    # 写回驻留 rho_g = total 通道经布局桥的逆；write_back=False 时驻留逐位不变
    resident_bridge = gather_rows(slot[:, 0], measured["resident_rows"])
    assert np.array_equal(measured["after_multichannel"], resident_bridge), (
        "驻留 rho_g 写回值与 total 通道（布局桥往返）不一致"
    )
    assert not np.array_equal(measured["before"], measured["after_multichannel"]), (
        "写回后驻留 rho_g 应被 total 通道更新"
    )
    assert np.array_equal(measured["after_multichannel"], measured["after_disabled"]), (
        "write_back=False 不应写驻留 rho_g"
    )
    # metadata 自描述：A 基 + 逐通道 character + 灰群 m→0 + ir-k 非逐位口径
    fmt = multichannel["format"]
    assert "(ρ_total, m)" in fmt["basis"] and "非" in fmt["basis"]
    assert "(−1)^θ" in fmt["characters"] and "灰群" in fmt["characters"]
    assert "灰群" in fmt["grey_group_m_zero"] and "m_sym ≡ 0" in fmt["grey_group_m_zero"]
    assert "非逐位" in fmt["trajectory_note"]
    actions = [entry["action"] for entry in multichannel["affordances"]]
    assert actions[0] == "calc_symmetry_ops"


def test_calc_symmetry_ops_missing_spglib_returns_missing_dependency(monkeypatch) -> None:
    """spglib 缺失：``error.code = missing_dependency`` 的同构 metadata（不 raise 裸异常）。"""
    # ``sys.modules['spglib'] = None`` ⇒ 函数内 ``import spglib`` 抛 ImportError（与"没装"同一路径）。
    monkeypatch.setitem(sys.modules, "spglib", None)
    record = symmetry_ops_tool(
        cell=SI_CELL_BOHR.tolist(),
        positions=SI_POSITIONS_BOHR.tolist(),
        symbols=["Si", "Si"],
    )
    assert record["error"]["code"] == "missing_dependency"
    assert "spglib" in record["error"]["message"]
    for key in METADATA_FIVE:
        assert key in record, f"错误 metadata 缺五要素键 {key!r}"
    assert record["context"]["backend"] == ""
    assert record["handles"] == {}
    assert record["data"] is None
    assert record["provenance"]["tool"] == "calc_symmetry_ops"
    assert isinstance(record["affordances"], list)
