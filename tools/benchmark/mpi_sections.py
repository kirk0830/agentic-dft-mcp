"""Stage M M4 报告的**表格渲染**：每节一个 builder，返回 markdown 行列表。

与 :mod:`tools.benchmark.mpi_report` 的分工：本模块只管"记录 → GFM 表"，不做数据整形以外的
判断；环境与复现来源两节在 :mod:`tools.benchmark.mpi_provenance`（拆分后本模块仍提供其所需的
``table`` / ``num`` / ``ordered_values`` / ``LANE_LABELS``）。
"""

from __future__ import annotations

from typing import Any

#: 报告里的 lane 说明（配置名 → 人读标签）。
LANE_LABELS: dict[str, str] = {
    "matched": "threads BLAS=12/FFTW=1（同会话对照）",
    "mpi_p1": "MPI P=1（每 rank BLAS=12/FFTW=1）",
    "mpi_p2": "MPI P=2（每 rank BLAS=6/FFTW=1）",
    "mpi_p4": "MPI P=4（每 rank BLAS=3/FFTW=1）",
}


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """GFM 表（首行表头 + 分隔行）；列数不齐用空串补齐。"""
    width = len(header)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * width) + "|"]
    for row in rows:
        padded = list(row) + [""] * (width - len(row))
        lines.append("| " + " | ".join(padded[:width]) + " |")
    return lines


def ms(seconds: float | None) -> str:
    return "n/a" if seconds is None else f"{1e3 * float(seconds):.1f}"


def num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def sci(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.3e}"


def ordered_values(records: list[dict], key: str) -> list[str]:
    """按出现序去重（报告里的负载/配置列顺序跟着 JSONL，不另排序）。"""
    order: list[str] = []
    for record in records:
        value = record[key]
        if value not in order:
            order.append(value)
    return order


def by_lane(records: list[dict]) -> dict[tuple[str, str], dict]:
    """(case, config) → 记录。"""
    return {(record["case"], record["config"]): record for record in records}


def tight_gate_lines(records: list[dict]) -> list[str]:
    rows = []
    for record in records:
        gate = record.get("tight_gate")
        if not gate:
            continue
        rows.append(
            [
                record["case"],
                f"`{record['config']}`",
                sci(gate["correctness"]["worst"]),
                "PASS" if gate["correctness"]["pass"] else "**FAIL**",
                sci(gate["l2"]["l2_drho"]),
                sci(gate["l2"]["maxabs_forces"]),
                f"{gate['iterations'][0]}/{gate['iterations'][1]}",
            ]
        )
    if not rows:
        return []
    return (
        [
            "## 正确性门（主门，**不放宽**）：紧 tol `tol_drho = tol_energy = 1e-12`、`max_iter = 400`",
            "",
            "判据仍是 `compare(atol=1e-8)`（能量/自由能/熵/力/密度 max-norm/电荷/逐 k 谱与占据全量）。"
            "`‖Δρ‖₂/N_e` 是与 `tol_drho` **同口径**的残差尺度（体积加权 L2 除以电子数）；"
            "力差列是 max-norm 绝对差，单列作信息、不作判据（T6 D_sup222 归一错配教训）。",
            "",
        ]
        + table(
            ["负载", "配置", "worst", "判定", "‖Δρ‖₂/N_e", "max ΔF（绝对值）", "迭代 oracle/驻留"],
            rows,
        )
        + [""]
    )


def standard_gate_lines(records: list[dict]) -> list[str]:
    rows = []
    for record in records:
        correctness = record["correctness"]
        rows.append(
            [
                record["case"],
                f"`{record['config']}`",
                sci(correctness["worst"]),
                "PASS" if correctness["pass"] else "**FAIL**",
                sci(record["l2"]["l2_drho"]),
                sci(record["l2"]["maxabs_forces"]),
                f"{record['oracle']['iterations'][0]}/{record['resident']['iterations'][0]}",
            ]
        )
    return (
        [
            "### 标准 tol 计时口径的正确性（cases 容差原样，**未为计时放宽任何判据**）",
            "",
            "计时跑的是 `cases` 的标准容差（`tol_drho = tol_energy = 1e-8`）。该口径下的 FAIL "
            "一律原样保留并按下文诚实定性，不改判据；真正的判据表是上面的紧 tol 主门。",
            "",
        ]
        + table(
            ["负载", "配置", "worst", "判定", "‖Δρ‖₂/N_e", "max ΔF（绝对值）", "迭代 oracle/驻留"],
            rows,
        )
        + [""]
    )


def p1_lines(pins: list[dict], records: list[dict] | None = None) -> list[str]:
    """P=1 逐位钉：逐案列出 22 个渲染字段的 maxabs、Davidson 单发边界、全链收敛量。

    三条判据的**判定逐字给出**（不放宽）：逐位要求 0；Davidson 上界 1e-10；全链 1e-8。
    超界或 FAIL 的条目不会被吞掉——若同案同配置有紧 tol 主门记录，就一并引用（``records``）。
    """
    if not pins:
        return []
    gate_index = {(record["case"], record["config"]): record.get("tight_gate") for record in records or []}
    lines = [
        "## P=1 逐位钉（codec / 归并 / FFT / staging / hpsi / 势 强不变量）",
        "",
        "同一份 Python 非热点数值 + 同一原语序列，threads 轨 vs `mpi_p1` 轨：非 Davidson 路径的"
        "**整场快照**要求逐位相同（`maxabs == 0`）；Davidson 单发 `evals` 跨进程差按 M3b 门 5 "
        "勘误钉 `≤ 1e-10`（server 自带一份 BLAS/LAPACK 实例，迭代求解归约末位 ulp 固有差，"
        "每侧 run-to-run 确定；收敛量判据仍是 1e-8）。**判定逐条给出**：超界/FAIL 原样保留，"
        "不改门（该案是否另立判据属用户裁决）。",
        "",
    ]
    for pin in pins:
        bitwise = pin["bitwise"]
        worst = max(bitwise.items(), key=lambda item: item[1])
        non_davidson_ok = all(value == 0.0 for value in bitwise.values())
        rows = [[name, sci(value)] for name, value in bitwise.items()]
        davidson = float(pin["davidson_evals_maxabs"])
        davidson_verdict = (
            "PASS（≤1e-10）"
            if davidson <= 1e-10
            else f"**超界 {davidson / 1e-10:.2f}×（如实列出，门不放宽）**"
        )
        chain = pin["chain"]["correctness"]
        chain_note = ""
        gate = gate_index.get((pin["case"], f"mpi_p{pin['ranks']}"))
        if not chain["pass"] and gate:
            chain_note = (
                f"；该案在标准 tol 下是停止点差（同案 threads 轨同样 FAIL），"
                f"同配置紧 tol 主门 worst {sci(gate['correctness']['worst'])} "
                f"{'PASS' if gate['correctness']['pass'] else 'FAIL'}"
            )
        lines += [
            f"### 负载 `{pin['case']}`（ranks={pin['ranks']}）",
            "",
            f"- 逐位快照（{len(bitwise)} 个渲染字段）：最差项 `{worst[0]}` = {sci(worst[1])}"
            f"（要求 0）⇒ {'PASS（全为 0）' if non_davidson_ok else '**非零，FAIL**'}",
            f"- Davidson 单发 `evals` 跨进程最大差：{sci(davidson)}（上界 1e-10）⇒ {davidson_verdict}；"
            f"两侧 niter = {pin['davidson']['mpi']['niter']}（MPI）/ "
            f"{pin['davidson']['threads']['niter']}（threads）",
            f"- 全链 `compare(atol=1e-8)` worst = {sci(chain['worst'])}"
            f"（{'PASS' if chain['pass'] else '**FAIL**'}）；"
            f"`‖Δρ‖₂/N_e` = {sci(pin['chain']['l2']['l2_drho'])}；"
            f"迭代 {pin['chain']['iterations'][0]}/{pin['chain']['iterations'][1]}"
            f"{chain_note}",
            "",
        ]
        lines += table(["渲染字段", "maxabs（MPI P=1 vs threads）"], rows) + [""]
    return lines


def headline_lines(records: list[dict]) -> list[str]:
    lanes = ordered_values(records, "config")
    baseline = "matched" if "matched" in lanes else lanes[0]
    index = by_lane(records)
    rows = []
    for case in ordered_values(records, "case"):
        matched = index.get((case, baseline))
        for config in lanes:
            record = index.get((case, config))
            if record is None:
                continue
            oracle = record["oracle"]["wall_median"]
            resident = record["resident"]["wall_median"]
            versus_matched = (
                matched["resident"]["wall_median"] / resident
                if matched and matched["resident"]["wall_median"] and resident
                else None
            )
            rows.append(
                [
                    case,
                    f"`{config}`",
                    f"{ms(oracle)} [{ms(record['oracle']['wall_max'] - record['oracle']['wall_min'])}]",
                    f"{ms(resident)} [{ms(record['resident']['wall_max'] - record['resident']['wall_min'])}]",
                    num(record["speedup"], 2) + "x",
                    num(versus_matched, 2) + "x",
                    f"{record['oracle']['iterations'][0]}/{record['resident']['iterations'][0]}",
                    num(record["mem_peak_mib"], 0),
                ]
            )
    return (
        [
            "## 头条：到收敛总墙钟（中位数 [极差]，ms）",
            "",
            "加速 = 两路径各自总墙钟之比（两路径迭代数可异，故不做每迭代归一比较）；"
            "`vs threads-matched` 用同一批次里 threads 轨 `matched`（BLAS=12/FFTW=1）的驻留墙钟作分子。"
            "**MPI 的墙钟含客户端与服务端之间的 socket 往返与快照搬运**（threads 轨不含）。"
            "`迭代 py/cpp` 两列不同即两路径停在不同收敛点，该行的加速比**不可作等量比较**"
            "（本批次确有此类行，照原样列出，不挑选不掩饰）。"
            "oracle 在每种配置的独立子进程内跑，故其墙钟随该配置的 BLAS 线程配额略有差异"
            "（同一配置内两条路径才严格同环境）。",
            "",
        ]
        + table(
            [
                "负载",
                "配置",
                "oracle ms [极差]",
                "驻留 ms [极差]",
                "vs oracle",
                "vs threads-matched",
                "迭代 py/cpp",
                "峰值 MiB",
            ],
            rows,
        )
        + [""]
    )


def scaling_lines(records: list[dict]) -> list[str]:
    index = by_lane(records)
    lanes = [lane for lane in ("mpi_p1", "mpi_p2", "mpi_p4") if any(key[1] == lane for key in index)]
    if len(lanes) < 2:
        return []
    rows = []
    mixed: list[str] = []
    for case in ordered_values(records, "case"):
        base = index.get((case, "mpi_p1"))
        if base is None:
            continue
        base_wall = base["resident"]["wall_median"]
        row = [case]
        for lane in ("mpi_p1", "mpi_p2", "mpi_p4"):
            record = index.get((case, lane))
            row.append("—" if record is None else ms(record["resident"]["wall_median"]))
        for lane in ("mpi_p1", "mpi_p2", "mpi_p4"):
            record = index.get((case, lane))
            row.append(
                "—"
                if record is None or not base_wall
                else num(base_wall / record["resident"]["wall_median"], 2) + "x"
            )
        iterations = [
            "—" if index.get((case, lane)) is None
            else str(index[(case, lane)]["resident"]["iterations"][0])
            for lane in ("mpi_p1", "mpi_p2", "mpi_p4")
        ]
        distinct = {value for value in iterations if value != "—"}
        if len(distinct) > 1:
            # 停止点不同 → 比值含停止点差异，打标提醒按此打折阅读
            mixed.append(case)
            row = [row[0]] + [*row[1:4], *(cell + " †" for cell in row[4:])]
        rows.append(row + [" / ".join(iterations)])
    return (
        [
            "## 跨 rank 扩展（`mpi_p1` 为基准）",
            "",
            "**只报同一节点内的实测比值**：单节点 12 核、P×BLAS×FFTW ≤ 12 的配额下，跨进程扩展"
            "受核数与内存带宽限制，小案出现负收益是预期结果之一，本表不做及格线判定、不做多节点声称。"
            "**末列并列各 rank 的驻留收敛迭代数**：数值不同即停在不同收敛点，该行比值含停止点差异，"
            "不可读作纯并行加速；此类行已在比值列打 `†`，须按此打折阅读。",
            "",
        ]
        + table(
            [
                "负载",
                "P=1 ms",
                "P=2 ms",
                "P=4 ms",
                "vs P=1 (P=1)",
                "vs P=1 (P=2)",
                "vs P=1 (P=4)",
                "迭代 P=1/P=2/P=4",
            ],
            rows,
        )
        + (
            [
                "",
                "`†` = 该行各 rank 的收敛迭代数不同（迭代数见末列），比值含停止点差异，"
                "不可当作纯并行加速；本批次落在此类的是："
                + "、".join(f"`{case}`" for case in mixed)
                + "。",
            ]
            if mixed
            else []
        )
        + [""]
    )


def kernel_lines(records: list[dict]) -> list[str]:
    rows = []
    for record in records:
        kernel = record["fft_kernel"]
        if kernel.get("lane") != "mpi":
            continue
        rows.append(
            [
                record["case"],
                f"`{record['config']}`",
                str(kernel["npt"]),
                num(kernel["resident_g_to_grid_ms"]),
                num(kernel.get("resident_g_to_grid_none_ms")),
                num(kernel["resident_grid_to_g_ms"]),
                num(kernel.get("resident_grid_to_g_none_ms")),
                num(kernel["numpy_ifftn_ms"]),
            ]
        )
    if not rows:
        return []
    return (
        [
            "## FFT 核微基准（MPI 口径：含 RPC 往返与快照归并）",
            "",
            "两列 `None 哨兵` 是**只发/收必要那一份**的口径（服务端驻留默认缓冲，不重发输入场）；"
            "无该列的列是 harness 原样的显式操作数调用（输入场要下发 + 输出场要 gather）。"
            "MPI 数字与 threads 的 0.06 ms 级 FFT 核**不可比**：前者是「一次原语往返」，后者是"
            "「一次核调用」。`numpy` 列是本地 pocketfft 参考（同网格），只用于标定传输成本量级。",
            "",
        ]
        + table(
            ["负载", "配置", "npt", "G→R ms", "G→R ms（None）", "R→G ms", "R→G ms（None）", "numpy ms"],
            rows,
        )
        + [""]
    )


def _size_range(comm: list[dict], field: str) -> str:
    """该档字段的字节区间（KiB 计；≥1 MiB 时上界换 MiB），全部取自实测 ``sizes_bytes``。"""
    values = sorted(
        float(item["latency"]["sizes_bytes"][field]) / 1024.0
        for item in comm
        if (item.get("latency") or {}).get("sizes_bytes", {}).get(field)
    )
    if not values:
        return "—"
    low, high = values[0], values[-1]
    if high >= 1024.0:
        return f"{num(low / 1024.0, 2)}–{num(high / 1024.0, 2)} MiB"
    return f"{num(low)}–{num(high)} KiB"


def comm_lines(comm: list[dict]) -> list[str]:
    if not comm:
        return []
    rows = []
    for record in comm:
        iteration = record["iteration"]
        rows.append(
            [
                record["case"],
                str(record["ranks"]),
                num(record["latency"]["ping_ms"], 3),
                f"{num(record['latency']['fetch_kinetic_ms'], 3)} / "
                f"{num(record['latency']['fetch_wfc_ms'], 2)} / "
                f"{num(record['latency']['fetch_grid_ms'], 2)}",
                num(record["throughput_mib_s"]["grid"], 1),
                num(iteration["fetch_mib"], 2),
                num(iteration["push_bytes"] / 2**20, 2),
                num(iteration["wall_seconds"], 3),
                num(iteration["data_plane_seconds"], 3),
                num(100.0 * iteration["data_plane_share"], 1) + "%",
                num(100.0 * iteration["rpc_share"], 1) + "%",
            ]
        )
    return (
        [
            "## 通信成本 microbench（锁步 RPC + 快照数据面）",
            "",
            "`ping` 是控制帧往返（零负载）＝socket 往返地板；`fetch` 三档是同一 RPC 下的 "
            "`FETCH_FIELD` + msgpack 编解码 + 归并落本地数组（本批次实测 kinetic "
            f"{_size_range(comm, 'kinetic')} / wfc {_size_range(comm, 'wfc')} / "
            f"grid {_size_range(comm, 'grid')}）；吞吐 = 字节 / 中位耗时。"
            "`gather/scatter` 是**一次完整 SCF 代**（生产 `_reference._run_generation`，先跑一代把"
            "波函数推进到已进化态，再插桩测第二代）内的 FETCH/PUSH 字节与占比；"
            "`数据面占比` = FETCH+PUSH 的 RPC 等待时间 / 该代墙钟（服务端 gatherv 与序列化都在"
            "这段等待里，故它已含服务端一侧的通信开销）；`RPC 占比` = **全部** RPC 等待时间 / 该代墙钟"
            "（含控制帧，故 ≥ 数据面占比）。个别条目 `RPC 占比` 略超 100%（如 SiC/P=1 的 100.4%）："
            "分子由插桩的 `perf_counter` 累计、分母是外层墙钟，两者含各自的计时噪声与 syscall 抖动，"
            "此处照原样列出、不修正。",
            "",
        ]
        + table(
            [
                "负载",
                "ranks",
                "ping ms",
                "fetch ms（kinetic/wfc/grid）",
                "吞吐 MiB/s",
                "gather MiB/代",
                "scatter MiB/代",
                "代墙钟 s",
                "数据面 s",
                "数据面占比",
                "RPC 占比",
            ],
            rows,
        )
        + [""]
    )


def reuse_lines(records: list[dict]) -> list[str]:
    rows = []
    for record in records:
        reuse = record.get("reuse")
        if not reuse:
            continue
        rows.append(
            [
                record["case"],
                f"`{record['config']}`",
                num(reuse["steps"][0]["wall_seconds"], 3),
                " / ".join(num(step["wall_seconds"], 3) for step in reuse["steps"][1:]),
                " / ".join(str(step["iterations"]) for step in reuse["steps"]),
                num(reuse["amortized_ratio"], 3),
            ]
        )
    if not rows:
        return []
    return (
        [
            "## 轻量多步复用（同 server session：第 1 步含 staging，后续复用 staging + 暖启动）",
            "",
            "同一几何连续跑 3 次 SCF；暖启动收益被「几何不变」放大，真实 AIMD 每步几何变化会削弱它。"
            "MPI 轨的每步墙钟额外含 RPC 往返与快照搬运。",
            "",
        ]
        + table(["负载", "配置", "step1 s", "后续步 s", "各步迭代数", "后续/首步"], rows)
        + [""]
    )
