"""报告渲染层：md 表格 / 相位分解 / FFT 核 / 多步复用 / (a)-(d) 接地（16a-7-T6）。"""

from __future__ import annotations

from typing import Any

from .summary import RES_GROUPS, record_lookup


def fmt(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "—"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_markdown(summary: dict) -> str:
    env = summary["environment"]
    parts: list[str] = []
    parts.append("# 16a-7-T6：C++ 驻留 vs Python 参考 实测加速 benchmark（threads 轨）\n")
    parts.append(
        "> 诚实口径：本文件只列**实测**墙钟与相位分解。不预设加速、不设及格线；"
        "modest 或某相位更慢一律如实列出。被测负载均为 nspin=1 / lda_pz / 无对称 / threads-only。\n"
    )
    parts.append("## 环境与可复现性\n")
    parts.append(
        table(
            ["项", "值"],
            [
                ["测量时间", " ~ ".join(env["date_range"])],
                ["主机 / 平台", f"{env['host']} / {env['platform']}"],
                ["CPU / 内存", f"{env['cpu_count']} 核 / {env['memory_gib']} GiB"],
                ["Python / numpy", f"{env['python']} / {env['numpy']}"],
                ["BLAS", env["blas"]],
                ["FFTW", env["fftw"]],
                ["git sha", f"`{env['git_sha']}`"],
                ["仓库", f"`{env['repo']}`"],
            ],
        )
    )
    parts.append(
        "\n复现命令（``PYTHONPATH`` 含 ``python/`` 与仓库根；每配置独立子进程，"
        "``OPENBLAS_NUM_THREADS`` 在 numpy import 前由父进程注入）：\n"
        "```bash\n"
        "python tools/benchmark/matrix.py --mode run-matrix --reps 3 \\\n"
        "    --out /tmp/adm-benchmark-t6/records.jsonl\n"
        "python -m tools.benchmark.report \\\n"
        "    --input /tmp/adm-benchmark-t6/records.jsonl --outdir .qoder/benchmarks\n"
        "```\n"
        "三配置矩阵：`serial`（BLAS=1/FFTW=1）、`matched`（BLAS=12/FFTW=1）、"
        "`fftw2/4/6/12`（BLAS=12 + FFTW 线程扫描）。每配置 warm-up 1 次 + 计时 3 次取中位数、报极差。"
    )

    parts.append("\n## 正确性门（两路径同算，容差 1e-8）\n")
    rows = []
    for case in summary["cases"]:
        entry = summary["correctness"][case]
        rows.append([case, f"{entry['worst']:.3e}", "PASS" if entry["pass"] else "FAIL"])
    parts.append(table(["负载", "收敛量最大偏差", "结果"], rows))

    parts.append("\n## 头条：到收敛总墙钟（中位数 [极差]）\n")
    rows = []
    for case in summary["cases"]:
        for config in summary["configs"]:
            record = record_lookup(summary, case, config)
            if record is None:
                continue
            oracle = record["oracle"]
            resident = record["resident"]
            rows.append(
                [
                    case,
                    f"{config} (BLAS {record['blas_threads']}/FFTW {record['fft_threads']})",
                    f"{1e3 * oracle['wall_median']:.1f} "
                    f"[{1e3 * (oracle['wall_max'] - oracle['wall_min']):.1f}]",
                    f"{1e3 * resident['wall_median']:.1f} "
                    f"[{1e3 * (resident['wall_max'] - resident['wall_min']):.1f}]",
                    f"{record['speedup']:.2f}x" if record["speedup"] else "—",
                    f"{int(round(oracle['iterations_median']))}/"
                    f"{int(round(resident['iterations_median']))}",
                    f"{record['mem_peak_mib']:.0f}",
                ]
            )
    parts.append(
        table(
            ["负载", "配置", "oracle ms [极差]", "驻留 ms [极差]", "加速", "迭代 py/cpp",
             "进程峰值 MiB"],
            rows,
        )
    )
    parts.append(
        "\n注：两路径迭代数可异（暖启动判据/数值路径不同），故加速 = 各自总墙钟之比，"
        "相位比较用「每迭代毫秒」而非总量。"
    )

    parts.append("\n## 相位分解（matched：BLAS=12 + FFTW=1，每迭代毫秒 / 占该路径墙钟）\n")
    for case in summary["cases"]:
        record = record_lookup(summary, case, "matched")
        if record is None:
            continue
        oracle = record["oracle"]
        resident = record["resident"]
        parts.append(
            f"\n### {case}（nk={record['system']['nk']}, npt={record['system']['npt']}, "
            f"ng={record['system']['ng']}, natom={record['system']['natom']}）\n"
        )
        rows = []
        for group in RES_GROUPS:
            oracle_seconds = oracle["groups"].get(group, 0.0)
            resident_seconds = resident["groups"].get(group, 0.0)
            oracle_per_iter = oracle_seconds / max(oracle["iterations_median"], 1)
            resident_per_iter = resident_seconds / max(resident["iterations_median"], 1)
            rows.append(
                [
                    group,
                    f"{1e3 * oracle_per_iter:.2f}",
                    pct(oracle_seconds, oracle["wall_median"]),
                    f"{1e3 * resident_per_iter:.2f}",
                    pct(resident_seconds, resident["wall_median"]),
                ]
            )
        oracle_cover = sum(oracle["groups"].values())
        resident_cover = sum(resident["groups"].values())
        rows.append(
            [
                "**合计覆盖**",
                f"{1e3 * oracle_cover / max(oracle['iterations_median'], 1):.2f}",
                pct(oracle_cover, oracle["wall_median"]),
                f"{1e3 * resident_cover / max(resident['iterations_median'], 1):.2f}",
                pct(resident_cover, resident["wall_median"]),
            ]
        )
        parts.append(table(["相位", "Python ms/iter", "Python %", "C++ ms/iter", "C++ %"], rows))
        sub_rows = []
        for name in ("hpsi", "hpsi_potential", "rayleigh_ritz", "fft_G_to_R", "fft_R_to_G"):
            python_sub = oracle["subs"].get(name)
            if python_sub and python_sub["calls"]:
                sub_rows.append(
                    [f"Python sub:{name}", f"{python_sub['ms_per_call']:.3f}",
                     str(python_sub["calls"])]
                )
        for name, label in (
            ("hpsi", "sub:hpsi"),
            ("eigensolve", "sub:eigensolve"),
            ("rayleigh_ritz", "sub:rayleigh_ritz"),
            ("fft_G_to_R", "sub:fft_G_to_R"),
            ("fft_R_to_G", "sub:fft_R_to_G"),
            ("rho_from_wfc", "sub:rho_from_wfc"),
        ):
            resident_sub = resident["subs"].get(name)
            if resident_sub and resident_sub["calls"]:
                sub_rows.append(
                    [f"C++ {label}", f"{resident_sub['ms_per_call']:.3f}",
                     str(resident_sub["calls"])]
                )
        parts.append("\n" + table(["子相位（调用级）", "ms/call", "calls"], sub_rows))

    parts.append("\n## FFT 核微基准（同网格，C++ FFTW vs numpy pocketfft）\n")
    rows = []
    for case in summary["cases"]:
        for config in summary["configs"]:
            record = record_lookup(summary, case, config)
            if record is None:
                continue
            kernel = record["fft_kernel"]
            rows.append(
                [
                    case,
                    f"{record['blas_threads']}/{record['fft_threads']}",
                    f"{kernel['resident_grid_to_g_ms']:.3f}",
                    f"{kernel['numpy_fftn_ms']:.3f}",
                    fmt(kernel["kernel_speedup_R_to_G"]) + "x",
                    f"{kernel['resident_g_to_grid_ms']:.3f}",
                    f"{kernel['numpy_ifftn_ms']:.3f}",
                    fmt(kernel["kernel_speedup_G_to_R"]) + "x",
                ]
            )
    parts.append(
        table(
            ["负载", "BLAS/FFTW", "C++ R→G ms", "numpy fftn ms", "核加速", "C++ G→R ms",
             "numpy ifftn ms", "核加速"],
            rows,
        )
    )

    parts.append("\n## FFTW 线程扫描（驻留路径墙钟中位数，ms）\n")
    rows = []
    for case in summary["cases"]:
        row = [case]
        for config in ("matched", "fftw2", "fftw4", "fftw6", "fftw12"):
            record = record_lookup(summary, case, config)
            row.append(f"{1e3 * record['resident']['wall_median']:.1f}" if record else "—")
        oracle = record_lookup(summary, case, "matched")
        row.append(f"{1e3 * oracle['oracle']['wall_median']:.1f}" if oracle else "—")
        rows.append(row)
    parts.append(
        table(["负载", "FFTW=1", "FFTW=2", "FFTW=4", "FFTW=6", "FFTW=12",
               "Python oracle (BLAS=12)"], rows)
    )

    parts.append("\n## 轻量多步复用（同 session：第 1 步含 staging，后续复用 staging + 暖启动）\n")
    rows = []
    for case in summary["cases"]:
        for config in summary["configs"]:
            record = record_lookup(summary, case, config)
            if record is None or not record.get("reuse"):
                continue
            reuse = record["reuse"]
            steps = reuse["steps"]
            rows.append(
                [
                    case,
                    config,
                    f"{1e3 * steps[0]['wall_seconds']:.1f}",
                    " / ".join(f"{1e3 * step['wall_seconds']:.1f}" for step in steps[1:]),
                    " / ".join(str(step["iterations"]) for step in steps),
                    fmt(reuse["amortized_ratio"], 3),
                ]
            )
    if rows:
        parts.append(
            table(["负载", "配置", "step1 含 staging ms", "后续步 ms", "各步迭代数",
                   "后续/首步 比"], rows)
        )
        parts.append(
            "\n注：多步复用用**同一几何**连续跑 3 次 SCF（冻结原语 + 缓存 staged），"
            "暖启动收益被同一几何放大；真实 AIMD 每步几何变化会削弱该收益。"
        )

    parts.append("\n## (a)-(d) 实测接地\n")
    parts.append(render_grounding(summary))
    parts.append(
        "\n## 诚实 caveat\n"
        "- 本报告是 threads 轨实测；MPI 轨（Stage M4）未测。\n"
        "- C++ FFT 线程经进程级 FFTW planner；同进程多 Session 共享首个 session 的线程配置。\n"
        "- Python FFT = numpy pocketfft 恒串行；BLAS = OpenBLAS（线程数见配置表）。\n"
        "- 相位计时用运行时 monkeypatch 包装（生产零 diff），包装开销每调用 ~µs 量级；"
        "头条墙钟为整段 ``run_scf`` / ``reference_scf`` 的外部计时。\n"
        "- 驻留路径的 staging（``calc_vh_vloc_vxc`` 等）、能量/占据/混合等非热点数值仍在 Python"
        "（ADR-0038 增补），其包级相位计入上表。\n"
        "- 单机、单次会话测量；未做跨机/跨版本外推。\n"
    )
    return "\n".join(parts)


def render_grounding(summary: dict) -> str:
    """(a)-(d) 接地段落：只用实测数字，敢报 modest/更慢。"""
    lines: list[str] = []
    # (a) FFTW 线程增益（matched → fftw12，BLAS 固定 12）
    lines.append("### (a) 驻留工作区 + FFTW 线程增益\n")
    rows = []
    for case in summary["cases"]:
        matched = record_lookup(summary, case, "matched")
        threaded = record_lookup(summary, case, "fftw12")
        if matched is None or threaded is None:
            continue
        wall_gain = (
            matched["resident"]["wall_median"] / threaded["resident"]["wall_median"]
            if threaded["resident"]["wall_median"]
            else None
        )
        kernel_gain = (
            matched["fft_kernel"]["resident_grid_to_g_ms"]
            / threaded["fft_kernel"]["resident_grid_to_g_ms"]
            if threaded["fft_kernel"]["resident_grid_to_g_ms"]
            else None
        )
        rows.append(
            [
                case,
                fmt(wall_gain) + "x",
                f"{matched['fft_kernel']['resident_grid_to_g_ms']:.3f}",
                f"{threaded['fft_kernel']['resident_grid_to_g_ms']:.3f}",
                fmt(kernel_gain) + "x",
            ]
        )
    lines.append(
        table(["负载", "SCF 墙钟 FFTW 1→12 增益", "核 R→G ms (1)", "核 R→G ms (12)",
               "核增益"], rows)
    )
    lines.append(
        "\n判读：工作区驻留（T2/T3）已免逐调用分配/搬运；FFTW 线程增益是**驻留路径独有**的"
        "额外并行来源，与 BLAS 线程叠加。若某案 1→12 收益有限，说明该案 FFT 占比或线程扩展性"
        "有限——按实测列，不外推。\n"
    )

    # (b) hpsi_potential 塌缩：Python 每 hpsi_potential 调用 vs C++ 整个 hpsi 调用
    lines.append("### (b) per-hpsi 冗余势 FFT 已消（hpsi_potential 占比塌缩）\n")
    rows = []
    for case in summary["cases"]:
        record = record_lookup(summary, case, "matched")
        if record is None:
            continue
        python_pot = record["oracle"]["subs"].get("hpsi_potential", {})
        python_hpsi = record["oracle"]["subs"].get("hpsi", {})
        resident_hpsi = record["resident"]["subs"].get("hpsi", {})
        rows.append(
            [
                case,
                f"{python_pot.get('ms_per_call', 0):.3f}",
                f"{python_hpsi.get('ms_per_call', 0):.3f}",
                f"{resident_hpsi.get('ms_per_call', 0):.3f}",
                str(python_pot.get("calls", 0)),
                str(resident_hpsi.get("calls", 0)),
            ]
        )
    lines.append(
        table(["负载", "Python hpsi_potential ms/call", "Python hpsi ms/call",
               "C++ hpsi ms/call", "Python 调用数", "C++ 调用数"], rows)
    )
    lines.append(
        "\n判读：Python 每次 ``hpsi`` 内有一次独立 ``hpsi_potential``（含批量 FFT），"
        "C++ 的 ``hpsi`` 是单次整算符调用、势 FFT 由驻留工作区/V(r) 缓存消掉冗余；"
        "表中 ms/call 的差距是“每 hpsi 冗余势 FFT”的直接实测证据（非画像外推）。\n"
    )

    # (c) 逐 k 固定开销（C_333）
    lines.append("### (c) 逐 k 求解固定开销（C_333，27 k）\n")
    record = record_lookup(summary, "C_333", "matched")
    if record is not None:
        nk = max(int(record["system"]["nk"]), 1)
        rows = []
        for path in ("oracle", "resident"):
            eigensolve = record[path]["groups"].get("eigensolve", 0.0)
            per_k_iter = eigensolve / max(record[path]["iterations_median"] * nk, 1)
            rows.append(
                [
                    path,
                    f"{1e3 * per_k_iter:.3f}",
                    f"{1e3 * eigensolve / max(record[path]['iterations_median'], 1):.2f}",
                ]
            )
        lines.append(table(["路径", "eigensolve ms/(k·iter)", "eigensolve ms/iter"], rows))
        lines.append(
            "\n判读：``solve_warm`` 逐 k 调用（C++ 无跨 k 批量 Davidson/RR，ADR-0038 (c) 缺口）；"
            "该列是逐 k 固定开销量级，跨 k 批量能否摊薄须后续卡实测，本报告不预设收益。\n"
        )

    # (d) setup 占比 + forces + 摊销
    lines.append("### (d) setup 占比 / forces / 多步摊销\n")
    rows = []
    for case in summary["cases"]:
        record = record_lookup(summary, case, "matched")
        if record is None:
            continue
        oracle = record["oracle"]
        resident = record["resident"]
        reuse_first = None
        reuse_steady = None
        if record.get("reuse"):
            reuse_first = record["reuse"]["steps"][0]["wall_seconds"]
            reuse_steady = record["reuse"]["steady_median_seconds"]
        rows.append(
            [
                case,
                pct(oracle["groups"].get("setup", 0.0), oracle["wall_median"]),
                pct(resident["groups"].get("setup", 0.0), resident["wall_median"]),
                f"{1e3 * oracle['groups'].get('forces', 0.0):.1f}",
                f"{1e3 * resident['groups'].get('forces', 0.0):.1f}",
                fmt(reuse_first / reuse_steady) + "x" if reuse_first and reuse_steady else "—",
            ]
        )
    lines.append(
        table(["负载", "Python setup 占比", "C++ setup 占比", "Python forces ms",
               "C++ forces ms", "复用后 首步/稳态"], rows)
    )
    lines.append(
        "\n判读：setup 在**两路径都仍由 Python 装配**（T3 裁决非热点留 Python）；"
        "C++ 驻留路径的 setup 是 ``_stage``（读 UPF + enumerate + prepare_* + 静态填表），"
        "并非 C++ setup 核；是否下沉须新 profiling 证据，本报告不擅自结论。"
        "forces 已绑 C++ 核（T3c），其 ms 列是实测；多步复用表的“首步/稳态”比量化 "
        "staging 摊销 + 同几何暖启动（几何不变时偏乐观）。\n"
    )
    return "\n".join(lines)
