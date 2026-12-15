"""MPI 轨测量（Stage M M4，ADR-0041 D8）：P=1 逐位钉门 + 通信成本 microbench。

两件互补的测量，都只**消费**生产原语与 T6 harness（零生产改动）：

- :func:`p1_pin`：MPI P=1 vs threads-matched 的逐位钉。非 Davidson 路径（staging / 势组装 / FFT /
  ``hpsi`` / ``rho_from_wfc`` 的整场快照）要求 ``maxabs == 0``；Davidson 单发 ``evals`` 跨进程差
  按 M3b 门 5 勘误钉 ``≤ 1e-10``（实测 ~1e-13，BLAS 实例 ulp 差非公式差，每侧 run-to-run 确定）；
  全链收敛量按 ``compare(atol=CHAIN_ATOL=6e-8)`` 判据（A1.7② 实测定档，见 :data:`CHAIN_ATOL`）。
- :func:`comm_probe`：per-op 延迟（控制帧 / 小场 / 大场）、每迭代 gather/scatter 字节、RPC 时间占比、
  socket 吞吐。字节与耗时计数由本模块对 transport 实例做**只读插桩**得到（不改 ``_mpi`` 生产）。

两轨口径差异（诚实标注，不互比）：MPI 轨每次视图访问都是一次 ``FETCH_FIELD`` 归并，每次 ``push_X``
都是一次 ``PUSH_FIELD`` 下发；threads 轨这两者都是零拷贝视图操作。故 MPI 的"每次原语多贵"包含
socket 往返与数据面搬运，而 threads 不包含。

用法（父进程串行起子进程，env 由复现命令注入）：:

    python -m tools.benchmark.mpi_measure --mode p1-pin --case A_Gamma --out .../p1_pin.jsonl
    python -m tools.benchmark.mpi_measure --mode comm --case A_Gamma --ranks 1,2,4 \\
        --out .../comm.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np  # noqa: I001  (必须先于 adm：逐位对照与 BLAS 归约序相关)

from adm.scf.input import prepare_input  # noqa: E402  (numpy 已载入，见上行)
from adm.thread_policy import resolve_cpu_budget  # noqa: E402

from tools.benchmark import cases, matrix, timing  # noqa: E402

#: 场快照访问器：名 → (facade 方法名, 调用参数)。覆盖四种归并口径 + 波函数球 + staging 表。
FIELD_SPECS: dict[str, tuple[str, tuple[Any, ...]]] = {
    "rho_grid": ("rho_grid", ()),
    "rho_complex": ("rho_complex", ()),
    "rho_g": ("rho_g", ()),
    "vxc_grid": ("vxc_grid", ()),
    "potential_grid_field": ("potential_grid_field", ()),
    "vh_g": ("vh_g", ()),
    "vloc_g": ("vloc_g", ()),
    "vxc_g": ("vxc_g", ()),
    "wfc": ("wfc", (0,)),
    "hpsi_apply": ("hpsi_apply", (0,)),
    "kinetic": ("kinetic", (0,)),
    "g_shifted": ("g_shifted", (0,)),
    "kb_p": ("kb_p", (0,)),
    "kb_c": ("kb_c", ()),
    "beta_radial": ("beta_radial", (0,)),
    "projector_coupling": ("projector_coupling", (0,)),
    "grid_radius": ("grid_radius", (0,)),
    "grid_weights": ("grid_weights", (0,)),
    "vloc_form_factor": ("vloc_form_factor", (0,)),
    "core_form_factor": ("core_form_factor", (0,)),
    "positions": ("positions", ()),
    "charges": ("charges", ()),
    # 25e-1b：pwproj F 组径向三场（两轨 stage_full 均备 pwproj 表；同源逐位）。
    "pwproj_radial": ("pwproj_radial", (0,)),
    "pwproj_grid_radius": ("pwproj_grid_radius", (0,)),
    "pwproj_grid_weights": ("pwproj_grid_weights", (0,)),
}

#: mpi 配置名 → ranks（per-rank BLAS 配额从 :data:`matrix.CONFIGS` 取，P×blas×fft ≤ 12）。
LANES: dict[int, str] = {1: "mpi_p1", 2: "mpi_p2", 4: "mpi_p4"}

#: P1 全链 ``compare`` 绝对底（A1.7② 实测定档）。能量/力等导出量差 = 数倍 SCF 收敛门，1e-8
#: 绝对底结构性偏薄。实测 1.262/1.277/1.280e-8（forces）+ 1.771264168670683e-8（chain worst：
#: energy 1.337e-8 / forces 1.262e-8），CI main b09ccb5 job 150950341037 → 选定 6e-8 →
#: 裕度 3.39×（对 chain worst）/ 4.69×（对 forces worst）；与 23k-g spin 逐量 6e-8 同档。
#: 仅本调用覆盖：``timing.compare`` 默认值与 matrix.py 两调用方不变；逐位哨兵
#: （``bitwise_worst==0`` / ``davidson_evals_maxabs<=1e-10``）不变。
CHAIN_ATOL = 6e-8


def lane_env(ranks: int) -> dict[str, str]:
    """某 rank 数的 per-rank 配额（BLAS 线程经 ``MpiSession(env=...)`` 注入各 rank）。

    配置矩阵按 12 核主机标定；较小主机（如 CI 4 核 runner）按 ``resolve_cpu_budget()``
    封顶 per-rank BLAS 线程数（``max(1, min(config_blas, budget // ranks))``），三键 env
    同步，避免 strict 模式下配置超预算。``matrix.CONFIGS`` 本体不改。
    """
    ranks_value = int(ranks)
    config = matrix.CONFIGS[LANES[ranks_value]]
    env = dict(matrix.rank_env(config) or {})
    budget = resolve_cpu_budget()
    capped = max(1, min(int(config["blas"]), budget // ranks_value))
    return {key: str(capped) for key in env}


def stage_kwargs(scf_kwargs: dict) -> dict:
    """``_reference._stage`` 的关键字（默认值一律取生产 ``_reference`` 的常量，防漂移）。"""
    from adm.session import _reference

    return {
        "energy_tolerance": _reference.DEFAULT_ENERGY_TOLERANCE,
        "max_eigen_iterations": _reference.DEFAULT_MAX_ITERATIONS,
        "expansion_factor": _reference.DEFAULT_EXPANSION_FACTOR,
        "use_nlcc": bool(scf_kwargs.get("use_nlcc", True)),
        "smearing_sigma": float(scf_kwargs.get("smearing_sigma", 0.0)),
        "smearing_method": str(scf_kwargs.get("smearing_method", "fermi-dirac")),
        "nband": scf_kwargs.get("nband"),
        "nband_smearing_factor": _reference.DEFAULT_NBAND_SMEARING_FACTOR,
    }


def stage_full(session: Any, config: dict, scf_kwargs: dict) -> dict:
    """整段备料（生产 ``_reference._stage``，非测试夹具重造）：setup + prepare + 静态填表 + 初值。"""
    from adm.session import _reference

    return _reference._stage(session, config, **stage_kwargs(scf_kwargs))


def fill_radial_tables(session: Any, staged: dict) -> None:
    """两轨显式装满 D 组径向四槽（25d-3b 方案 A；25e-1b MPI 装填退役后仍保留）。

    threads 与 MPI 生产 staging 已不填这四场（径向表改走 pwproj F 组；D 槽保留至 25e-3 删除）；
    跨轨逐位钉门在快照前用保留的装填函数在两轨写入同一份 UPF 源数据，传输覆盖不减、断言不弱化。
    """
    from adm.session._staging import _fill_radial_tables

    for kappa, pseudopotential in enumerate(staged["species"]):
        _fill_radial_tables(session, kappa, pseudopotential)


def field_snapshots(session: Any) -> dict[str, np.ndarray]:
    """按 :data:`FIELD_SPECS` 取一批**客户端副本**（MPI 轨每项一次 FETCH_FIELD 归并）。"""
    return {
        name: np.array(getattr(session, method)(*args), copy=True)
        for name, (method, args) in FIELD_SPECS.items()
    }


def maxabs(actual: Any, expected: Any) -> float:
    """逐点 max-norm 差（形状不同直接报错：逐位对照不接受广播）。"""
    left, right = np.asarray(actual), np.asarray(expected)
    if left.shape != right.shape:
        raise ValueError(f"形状不一致：{left.shape} != {right.shape}")
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def exercise(session: Any, staged: dict) -> dict[str, np.ndarray]:
    """跑一遍**非 Davidson** 原语序列（势组装 → FFT 双向 → 逐 k ``hpsi`` → ``rho_from_wfc``）。

    顺序对齐生产 ``_reference._run_generation`` 的前半段，只把本征求解换成**单发** ``hpsi``
    （无迭代 ⇒ 无跨进程 ulp 漂移），这样 "P=1 逐位" 才有意义；Davidson 边界由
    :func:`davidson_evals` 单测。返回整场快照供两轨逐位对照。
    """
    from adm.session import _reference, calc_vh_vloc_vxc

    calc_vh_vloc_vxc(
        session,
        staged["rho_grid"],
        staged["species"],
        staged["species_index"],
        staged["positions"],
        staged["rho_core_grid"],
    )
    session.potential_grid()
    session.grid_to_g()
    session.g_to_grid()
    for ik in range(int(session.nk)):
        session.hpsi(ik)
    occupations = [np.full(int(staged["nband"]), 2.0) for _ in range(int(session.nk))]
    _reference.accumulate_rho(session, occupations, staged["kweights"])
    return field_snapshots(session)


def davidson_evals(session: Any, staged: dict) -> dict:
    """单发 Davidson（``eigensolve``）：返回逐带 ``evals`` 与核状态（跨进程差的上界判据）。"""
    ng = int(session.map_wave(0).ngmax)
    status, converged, niter = session.eigensolve(
        0,
        int(staged["nband"]),
        float(staged["energy_tolerance"]),
        int(staged["max_eigen_iterations"]),
        int(staged["expansion_factor"]),
        ng,
    )
    return {
        "evals": np.array(session.evals(0), copy=True),
        "status": int(status),
        "converged": bool(np.all(converged)),
        "niter": int(niter),
    }


def p1_pin(case_name: str = "A_Gamma", ranks: int = 1) -> dict:
    """MPI P=1 vs threads-matched 的逐位钉门（三件事：逐位快照 / Davidson 边界 / 全链收敛量）。"""
    from adm.session import Session

    spec = cases.get(case_name)
    config = prepare_input(spec["data"])
    kwargs = spec["scf_kwargs"]
    env = lane_env(ranks)
    threads = Session(**timing.session_options(1))
    mpi = Session(**timing.session_options(1, ranks, env))
    try:
        staged_threads = stage_full(threads, config, kwargs)
        staged_mpi = stage_full(mpi, config, kwargs)
        fill_radial_tables(threads, staged_threads)
        fill_radial_tables(mpi, staged_mpi)
        snap_threads = exercise(threads, staged_threads)
        snap_mpi = exercise(mpi, staged_mpi)
        bitwise = {name: maxabs(snap_mpi[name], snap_threads[name]) for name in FIELD_SPECS}
        evals_threads = davidson_evals(threads, staged_threads)
        evals_mpi = davidson_evals(mpi, staged_mpi)
        davidson = maxabs(evals_mpi["evals"], evals_threads["evals"])
    finally:
        timing.close_session(threads)
        timing.close_session(mpi)
    oracle_summary, oracle_result = timing.run_oracle(spec["data"], kwargs)
    reference_summary, reference_result = timing.run_reference(
        config, kwargs, 1, ranks=ranks, env=env
    )
    return {
        "case": case_name,
        "ranks": int(ranks),
        "rank_env": env,
        "bitwise": bitwise,
        "bitwise_worst": float(max(bitwise.values())),
        "davidson_evals_maxabs": davidson,
        "davidson": {
            "threads": {key: value for key, value in evals_threads.items() if key != "evals"},
            "mpi": {key: value for key, value in evals_mpi.items() if key != "evals"},
        },
        "chain": {
            "correctness": timing.compare(oracle_result, reference_result, atol=CHAIN_ATOL),
            "l2": timing.density_l2(oracle_result, reference_result),
            "iterations": [int(oracle_summary["iterations"]), int(reference_summary["iterations"])],
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def instrument(transport: Any) -> dict:
    """对 transport 实例插桩（只读计数）：帧数 / 收发字节 / RPC 耗时 / 按 op 分组。

    ``request`` 是唯一的收发入口（``send_frame`` / ``recv_frame`` 由它调用），故实例属性替换后
    ``self.send_frame`` 解析到包装体，字节计数与 op 归属无需改生产代码。帧头按 wire 规范
    ``[u64 len][u32 op]`` 计 12 字节（``payload`` 是帧体，不含帧头）。
    """
    header = 12
    stats: dict[str, Any] = {"frames": 0, "sent_bytes": 0, "recv_bytes": 0, "rpc_seconds": 0.0, "by_op": {}}
    original_send = transport.send_frame
    original_recv = transport.recv_frame
    original_request = transport.request
    pending = {"op": 0}

    def bucket(op: int) -> dict:
        return stats["by_op"].setdefault(
            f"0x{int(op):04x}", {"frames": 0, "seconds": 0.0, "sent_bytes": 0, "recv_bytes": 0}
        )

    def send_frame(op: int, payload: bytes) -> None:
        pending["op"] = int(op)
        stats["sent_bytes"] += len(payload) + header
        bucket(op)["sent_bytes"] += len(payload) + header
        return original_send(op, payload)

    def recv_frame() -> Any:
        reply_op, payload = original_recv()
        stats["recv_bytes"] += len(payload) + header
        bucket(pending["op"])["recv_bytes"] += len(payload) + header
        return reply_op, payload

    def request(op: int, fields: Any = ()) -> Any:
        start = time.perf_counter()
        try:
            return original_request(op, fields)
        finally:
            elapsed = time.perf_counter() - start
            stats["rpc_seconds"] += elapsed
            stats["frames"] += 1
            bucket(op)["frames"] += 1
            bucket(op)["seconds"] += elapsed

    transport.send_frame = send_frame
    transport.recv_frame = recv_frame
    transport.request = request
    return stats


def _median_call(function: Callable[[], Any], reps: int) -> float:
    """单次调用墙钟中位数（秒）：入口一次预热后取 ``reps`` 次。"""
    function()
    samples = []
    for _ in range(int(reps)):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def comm_probe(case_name: str, ranks: int, reps: int = 11) -> dict:
    """通信成本：per-op 延迟 / 每迭代 gather-scatter 字节 / 数据面占比 / socket 吞吐。

    三个尺度的 fetch 与一次完整"代"（``_reference._run_generation``，与生产同一函数）配对：
    ``kinetic``（波函数球 float64）/ ``wfc``（带×球 complex）/ ``rho_complex``（全网格 complex）。
    """
    from adm.scf.kpoints import enumerate_kpoints
    from adm.scf.planewave import enumerate_planewaves
    from adm.session import Session
    from adm.session import _reference

    spec = cases.get(case_name)
    config = prepare_input(spec["data"])
    kwargs = spec["scf_kwargs"]
    env = lane_env(ranks)
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    kpoints = enumerate_kpoints(config["kmesh"], pws["reciprocal"])
    session = Session(**timing.session_options(1, ranks, env))
    try:
        session.setup(
            np.asarray(config["cell"], dtype=np.float64).ravel(),
            float(config["cutoff_hartree"]),
            np.asarray(kpoints["k_cart"], dtype=np.float64),
        )
        session.allocate_rho()
        session.allocate_potential()
        transport = session._impl._process.transport
        staged = stage_full(session, config, kwargs)
        sizes = {
            "kinetic": int(np.asarray(session.kinetic(0)).size * 8),
            "wfc": int(np.asarray(session.wfc(0)).size * 16),
            "grid": int(np.asarray(session.rho_complex()).size * 16),
        }
        ping = _median_call(lambda: transport.ping(0), reps)
        kinetic = _median_call(lambda: session.kinetic(0), reps)
        wfc = _median_call(lambda: session.wfc(0), reps)
        grid = _median_call(lambda: session.rho_complex(), reps)
        # 第一代从 staged 初值起要跑完整 Davidson（比后续代贵得多）；先不计时跑一代把驻留
        # 波函数推进到"已进化"状态，再插桩测**第二代**——那才是 SCF 主循环里的典型一代。
        start = time.perf_counter()
        _reference._run_generation(session, staged, staged["rho_grid"])
        first_wall = time.perf_counter() - start
        stats = instrument(transport)
        start = time.perf_counter()
        _reference._run_generation(session, staged, staged["rho_grid"])
        generation_wall = time.perf_counter() - start
        fetch = stats["by_op"].get("0x0301", {"frames": 0, "seconds": 0.0, "sent_bytes": 0, "recv_bytes": 0})
        push = stats["by_op"].get("0x0302", {"frames": 0, "seconds": 0.0, "sent_bytes": 0, "recv_bytes": 0})
        hot = sum(
            entry["frames"]
            for op, entry in stats["by_op"].items()
            if 0x0200 <= int(op, 16) <= 0x02FF
        )
        data_seconds = float(fetch["seconds"] + push["seconds"])
        data_bytes = int(fetch["recv_bytes"] + push["sent_bytes"])
        throughput = sizes["grid"] / max(grid, 1e-12) / 2**20
        transfer_seconds = data_bytes / max(throughput, 1e-12) / 2**20
        result = {
            "case": case_name,
            "ranks": int(ranks),
            "rank_env": env,
            "npt": int(np.asarray(session.rho_complex()).size),
            "reps": int(reps),
            "latency": {
                "ping_ms": 1e3 * ping,
                "fetch_kinetic_ms": 1e3 * kinetic,
                "fetch_wfc_ms": 1e3 * wfc,
                "fetch_grid_ms": 1e3 * grid,
                "sizes_bytes": sizes,
            },
            "throughput_mib_s": {
                "kinetic": sizes["kinetic"] / max(kinetic, 1e-12) / 2**20,
                "wfc": sizes["wfc"] / max(wfc, 1e-12) / 2**20,
                "grid": throughput,
            },
            "iteration": {
                "wall_seconds": float(generation_wall),
                "first_generation_seconds": float(first_wall),
                "frames": int(stats["frames"]),
                "hot_frames": int(hot),
                "fetch_frames": int(fetch["frames"]),
                "fetch_bytes": int(fetch["recv_bytes"]),
                "fetch_mib": float(fetch["recv_bytes"] / 2**20),
                "push_frames": int(push["frames"]),
                "push_bytes": int(push["sent_bytes"]),
                "data_bytes": data_bytes,
                "data_plane_seconds": data_seconds,
                "data_plane_share": float(data_seconds / generation_wall) if generation_wall else None,
                "transfer_estimate_seconds": float(transfer_seconds),
                "transfer_estimate_share": (
                    float(transfer_seconds / generation_wall) if generation_wall else None
                ),
                "rpc_seconds": float(stats["rpc_seconds"]),
                "rpc_share": float(stats["rpc_seconds"] / generation_wall) if generation_wall else None,
                "sent_bytes": int(stats["sent_bytes"]),
                "recv_bytes": int(stats["recv_bytes"]),
                "total_mib": float((stats["sent_bytes"] + stats["recv_bytes"]) / 2**20),
            },
            "by_op": {op: dict(entry) for op, entry in stats["by_op"].items()},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    finally:
        timing.close_session(session)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage M M4 MPI 轨测量（P1 钉门 / 通信成本）")
    parser.add_argument("--mode", choices=("p1-pin", "comm"), required=True)
    parser.add_argument("--case", default="A_Gamma", help="负载名（缺省 A_Gamma）")
    parser.add_argument("--ranks", default="1", help="comm 模式：逗号分隔 rank 数（缺省 1）")
    parser.add_argument("--reps", type=int, default=11, help="comm 模式：延迟重复次数")
    parser.add_argument("--out", required=True, help="JSONL 输出路径")
    args = parser.parse_args(argv)

    records: list[dict] = []
    if args.mode == "p1-pin":
        records.append(p1_pin(args.case, 1))
    else:
        for token in args.ranks.split(","):
            if token.strip():
                records.append(comm_probe(args.case, int(token), args.reps))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            print(json.dumps(record, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
