"""Stage M M4 报告**开篇的诚实结论**：从实测记录算出，不预设任何加速及格线。

只做数据整形：比率、区间与百分比全部来自 :mod:`tools.benchmark.matrix`（计时）与
:mod:`tools.benchmark.mpi_measure`（通信成本）的 JSONL，本模块不引入任何新的物理量或阈值判定。
放在报告最前面的理由（ADR-0041 D8 诚实 caveat）：MPI 轨在单节点是**负收益**，若把它埋在末尾，
读者会先看到门表 PASS 而误读为"MPI 更快"。
"""

from __future__ import annotations

from tools.benchmark.mpi_sections import sci


def span(values: list[float | None], digits: int = 2) -> str | None:
    """区间字符串 ``low–high``（无有效值时返回 ``None``，调用方决定省略整句）。"""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return f"{min(clean):.{digits}f}–{max(clean):.{digits}f}"


def verdict_lines(records: list[dict], comm: list[dict]) -> list[str]:
    """诚实结论三条：负收益实测、根因（每原语 RPC + 快照搬运）、不预设及格线。"""
    index = {(record["case"], record["config"]): record for record in records}
    mpi_records = [record for record in records if record.get("ranks") is not None]
    if not mpi_records:
        return []
    threads_records = [record for record in records if record.get("ranks") is None]
    lanes = [record["config"] for record in threads_records]
    baseline = "matched" if "matched" in lanes else (lanes[0] if lanes else None)

    entries: list[dict] = []
    versus_matched: list[float | None] = []
    for record in mpi_records:
        matched = index.get((record["case"], baseline)) if baseline else None
        resident = record["resident"]["wall_median"]
        ratio = (
            matched["resident"]["wall_median"] / resident
            if matched and matched["resident"]["wall_median"] and resident
            else None
        )
        versus_matched.append(ratio)
        entries.append(
            {
                "label": f"`{record['case']}`/`{record['config']}`",
                "speedup": record["speedup"],
                "vs_matched": ratio,
                "iters": (
                    int(record["oracle"]["iterations"][0]),
                    int(record["resident"]["iterations"][0]),
                ),
            }
        )
    slower = [entry for entry in entries if entry["speedup"] is not None and entry["speedup"] < 1.0]
    not_slower = [
        entry for entry in entries if entry["speedup"] is not None and entry["speedup"] >= 1.0
    ]
    exceptions = "、".join(
        f"{entry['label']}**{entry['speedup']:.2f}×**（oracle {entry['iters'][0]} 迭代 vs 驻留 "
        f"{entry['iters'][1]} 迭代 —— 停止点不同，该行不可作等量比较）"
        for entry in not_slower
    )
    mpi_span = span([record["speedup"] for record in mpi_records])
    matched_span = span(versus_matched)
    threads_span = span([record["speedup"] for record in threads_records])

    ping_span = span([(item.get("latency") or {}).get("ping_ms") for item in comm], 3)
    grid_ms_span = span([(item.get("latency") or {}).get("fetch_grid_ms") for item in comm], 2)
    grid_mib_span = span([(item.get("throughput_mib_s") or {}).get("grid") for item in comm], 1)
    rpc_share_span = span(
        [100.0 * (item.get("iteration") or {}).get("rpc_share") for item in comm
         if (item.get("iteration") or {}).get("rpc_share")],
        1,
    )
    grid_mib_size_span = span(
        [((item.get("latency") or {}).get("sizes_bytes") or {}).get("grid", 0) / 2**20 or None
         for item in comm],
        2,
    )

    lines = [
        "## 诚实结论（先读这一节）",
        "",
        f"1. **单节点 MPI 在本机多数条目是负收益，如实列出**：{len(mpi_records)} 个 MPI (负载, 配置) "
        f"的到收敛总墙钟是 Python numpy oracle 的 **{mpi_span}×**（`<1` 即比纯 oracle 更慢），"
        f"其中 **{len(slower)}/{len(entries)} 条 <1**"
        + (f"；唯一例外 {exceptions}" if exceptions else "")
        + f"。相对同批 threads 轨 `{baseline}`（BLAS=12/FFTW=1）驻留墙钟为 **{matched_span}×**"
        f"（`<1` = 比同机 threads 慢）；同批 threads 轨自身为 oracle 的 {threads_span}×。"
        "逐行数字见后面的头条表，本句不另设阈值。",
    ]
    if ping_span is not None:
        lines.append(
            f"2. **根因是「每原语一次锁步 socket 往返 + 快照搬运」，不是并行度不足**：通信 microbench "
            f"实测控制帧 `ping` 往返 {ping_span} ms；{grid_mib_size_span} MiB 的网格复场 `fetch` "
            f"{grid_ms_span} ms（≈{grid_mib_span} MiB/s，延迟主导而非带宽主导）；"
            f"一次完整 SCF 代里 RPC 等待占该代墙钟 {rpc_share_span}%。P=1 没有任何并行收益却必须付"
            "这笔固定开销，P=2/4 的并行收益抵不过它——这正是本卡禁止预设加速及格线、禁止多节点声称的原因。"
        )
    lines.append(
        "3. **本报告不预设加速及格线、不做多节点外推**：MPI 路线的价值在**架构**（agent 逐轮编排的"
        "原语同形、`Session(backend=\"mpi\")` 与 threads 轨同一套原语、以及多节点扩展潜力），不在本机"
        "单节点速度。被门钉住的是**数值一致性**——紧 tol 主门（判据 `compare(atol=1e-8)`，不放宽）"
        "+ P=1 逐位钉，见下面各节；计时与正确性在本报告中始终分开呈现。"
    )
    lines.append("")
    return lines


def _fail_note(record: dict) -> str:
    """FAIL 条目后附**同配置紧 tol 门**的实测（证明不是 P>1 的系统性数值缺陷）。"""
    gate = record.get("tight_gate")
    if not gate:
        return ""
    verdict = "PASS" if gate["correctness"]["pass"] else "FAIL"
    return f"，同配置紧 tol worst {sci(gate['correctness']['worst'])} {verdict}"


def _fail_label(record: dict) -> str:
    return (
        f"`{record['case']}` / `{record['config']}`"
        f"（worst {sci(record['correctness']['worst'])}{_fail_note(record)}）"
    )


def _classify_failures(records: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """标准 tol 的 FAIL 分三类（全部按实测归类，不预设门槛）：

    ① 停止点差：同一负载的 threads 轨也 FAIL（两路径各自停在自己的收敛判据上，与 backend 无关）；
    ② 边际收敛：只有该配置超门，且同配置紧 tol 主门 PASS（收紧容差即消失）；
    ③ 其余（无紧门复核 / 紧门也 FAIL）：原样列出，留给裁决，不在此定性。
    """
    threads_fail = {
        record["case"]
        for record in records
        if record.get("ranks") is None and not record["correctness"]["pass"]
    }
    shared: list[str] = []
    marginal: list[str] = []
    other: list[str] = []
    for record in records:
        if record["correctness"]["pass"]:
            continue
        gate = record.get("tight_gate")
        if record["case"] in threads_fail:
            shared.append(_fail_label(record))
        elif gate is not None and gate["correctness"]["pass"]:
            marginal.append(_fail_label(record))
        else:
            other.append(_fail_label(record))
    return shared, marginal, other


def caveat_lines(
    records: list[dict], comm: list[dict], pins: list[dict] | None = None
) -> list[str]:
    shared, marginal, other = _classify_failures(records)
    shares = [
        (
            record["case"],
            record["ranks"],
            record["iteration"]["data_plane_share"],
            (record["iteration"]["fetch_bytes"] + record["iteration"]["push_bytes"]) / 2**20,
        )
        for record in comm
        if record["iteration"].get("data_plane_share") is not None
    ]
    worst_share = max(shares, key=lambda item: item[2]) if shares else None
    lines = ["## 诚实 caveat", ""]
    lines.append(
        "1. **单节点 12 核 WSL2**：MPI 的收益只可能来自跨进程并行；本报告不预设加速及格线，"
        "负收益（如小案 setup/通信占比高）照实列出，也不做多节点外推。实测负收益的量级见文首"
        "「诚实结论」与头条表。"
    )
    lines.append(
        "2. **两轨口径不同，不互比绝对值**：MPI 的每次视图访问/写点都是一次 socket 往返 + "
        "快照搬运（gather/scatter），threads 轨是零拷贝视图；头条的 `vs threads-matched` 比的"
        "是「两套完整 SCF 的墙钟」，不是原语级可比量。"
    )
    if worst_share is not None:
        lines.append(
            f"3. **数据面不是免费的**：实测最高数据面占比 {100.0 * worst_share[2]:.1f}%"
            f"（`{worst_share[0]}`，P={worst_share[1]}；该代 FETCH+PUSH 共 {worst_share[3]:.2f} MiB）"
            "——rank 数上去后热点核变快，固定的每代 gather/scatter 占比随之上升。按 ADR-0041 "
            "F5/D7，若后续实测确认数据面主导，是否优化（如小 C++ 暖残差归约核）属**用户裁决**，"
            "本卡不擅自优化。"
        )
    else:
        lines.append("3. **数据面成本**：见通信 microbench 表；本卡不做优化。")
    if shared or marginal or other:
        parts = ["4. **标准 tol 的 FAIL 原样保留（不为计时放宽判据）**："]
        if shared:
            parts.append(
                "① **停止点差** —— " + "、".join(shared)
                + "；**同一负载的 threads 轨也 FAIL**，说明成因是「两路径各自停在自己的收敛判据上」"
                "（迭代数可差很多），而 `tol_drho = 1e-8` 是混合残差口径、并不约束 max-norm 密度差，"
                "故障与 MPI 无关。"
            )
        if marginal:
            parts.append(
                "② **边际收敛** —— " + "、".join(marginal)
                + "；只有该配置超门（其余配置同案 PASS），且**同配置紧 tol 主门 PASS**，"
                "收紧容差即消失，属停止点边际而非数值缺陷。"
            )
        if other:
            parts.append("③ **其余（无紧门复核或紧门也 FAIL，不定性）** —— " + "、".join(other) + "。")
        parts.append(
            "本报告不为计时放宽任何判据：上面的紧 tol 主门（`compare(atol=1e-8)`）才是正确性判据表。"
        )
        lines.append("".join(parts))
    else:
        lines.append("4. **标准 tol 无 FAIL**：本批次所有 (负载, 配置) 的 `compare(atol=1e-8)` 均 PASS。")
    lines.append(
        "5. **P>1 不可逐位**：C++ 分布核的 FFT 舍入与 allreduce 序带来 ~1e-12 级差异（既有 MPI "
        "golden 同量级）；逐位只在 P=1 成立，P2/4 由紧 tol 主门与同口径 L2 兜底。"
    )
    lines.append(
        "6. **FFTW/BLAS 过订阅对照**：本报告的 MPI 配置严格 P×BLAS×FFTW ≤ 12；T6 已实测"
        "线程过订阅（FFTW 12 线程 × 12 核）反向劣化 0.15–0.20×，故 MPI 轨不再重复该扫描。"
    )
    lines.append(
        "7. **可选配置 `mpi_p4_fft2` 未实现（如实说明）**：卡面把它列为可选，但 per-rank FFTW "
        "线程数在 facade 入口只有 `INIT n_threads` 一条通道，而 `_facade.py` 的 mpi 分支（M3b "
        "冻结面、不在本卡允许文件内）不透传 `n_threads`，故经钉扎入口只能得到每 rank FFTW=1。"
        "要开它需另立卡放开 facade 转发，本卡不改冻结面。"
    )
    lines.append(
        "8. **快照 stale-after-mutation**：MPI 轨视图是快照，`push_X` 之后才反映最新驻留态；"
        "本报告的墙钟因此包含「先取后推」的往返（threads 轨不存在这一往返）。"
    )
    over = [pin for pin in (pins or []) if float(pin["davidson_evals_maxabs"]) > 1e-10]
    if over:
        detail = "、".join(
            f"`{pin['case']}`（{sci(pin['davidson_evals_maxabs'])}，"
            f"{float(pin['davidson_evals_maxabs']) / 1e-10:.2f}× 上界；两侧 niter "
            f"{pin['davidson']['mpi']['niter']} vs {pin['davidson']['threads']['niter']}）"
            for pin in over
        )
        lines.append(
            "9. **P=1 逐位钉的两处边界如实列出**：非 Davidson 的整场快照在所有负载上都逐位为 0；"
            f"但 Davidson 单发 `evals` 有超 1e-10 上界的条目——{detail}。"
            "成因是两侧迭代轨迹不完全同序（niter 不同）+ server 自带 BLAS/LAPACK 实例的末位 ulp 差；"
            "该案的全链在标准 tol 下本身就是停止点差（同案 threads 轨同样 FAIL，紧 tol 门 1e-9 量级"
            " PASS，见正确性门表与 P=1 节括注）。**门不放宽**：本报告把该条记为超界，"
            "是否为 16 原子超胞这类高条件数案另立 Davidson 判据属**用户裁决**。"
        )
    lines.append("")
    return lines
