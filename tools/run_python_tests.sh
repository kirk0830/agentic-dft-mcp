#!/usr/bin/env bash
# 分阶段 Python 测试 runner —— 本地门 / CI 三轨 / 子代理共用同一入口（ADR-0050 D5）。
#
# 为什么要有这个脚本：环境（依赖根 PATH/LD_LIBRARY_PATH/OPAL_PREFIX、compute server 二进制、
# 可选 GPU 的 NV 库/CUDA_PATH）与「哪些用例能并行」是两件反复被试错的事。当前环境与线程口径：
#   * 依赖环境已统一为**单 OpenBLAS 0.3.26**（abk-py 与 adm-deps 同一 inode；numpy 先 / adm 先
#     两种导入序均单映射；默认 12 线程，OPENBLAS_NUM_THREADS=1 时为 1 线程）；
#   * **不要** export OMP_NUM_THREADS / OPENBLAS_NUM_THREADS=1 到全局 —— 会改 BLAS 归约顺序，
#     让逐位 golden 在最后 1-2 ulp 上红（实测钉 1 线程 ⇒ 5 条红）；
#   * 逐位 golden（`-m bitwise`：R1 纯 numpy 对称性基线 / R2 会话终态 sha256 / R3 LDA 力基线）
#     必须**串行**且不钉线程数（可复现性来自「不并行 + 不改归约序」）；
#   * 并行策略（已裁决：保留并行 + 超订 fail-fast）：`fast` 与 `gate` 阶段 1 继续用 xdist；
#     每 worker 默认 1 线程（ADM_TEST_WORKER_THREADS，默认 1）；配额口径
#     W × T ≤ ADM_THREAD_BUDGET（缺省 nproc=12，与 adm.thread_policy.resolve_cpu_budget 同语义）；
#     W × T > B 时在启动 pytest 前打印错误并 exit 2；通过后仅为该次 pytest 调用注入
#     OPENBLAS_NUM_THREADS / OMP_NUM_THREADS / MKL_NUM_THREADS=T（不污染其它阶段/模式）。
#     workers<=1（含 0 = 串行）或 xdist 不可用时保持串行、不注入线程 env。
#   * 直接 `pytest -n` 未钉线程同样被 tests/python/conftest.py 的 pytest_configure guard 拦截
#     （PYTEST_XDIST_WORKER_COUNT × 实际线程 env > budget ⇒ UsageError 快速失败）。
# 本脚本不全局 export 线程数环境变量；默认 jobs 不变（fast 12 / gate 4，可由 env 覆盖并受 fail-fast
# 约束）；bitwise 与 subprocess 目录/文件（MPI / GPU / MCP 会 spawn 子进程）一律串行。
#
# 模式：
#   fast       纯测试全并行（`-m "not slow and not bitwise"`，排除 subprocess 目录）——日常快跑
#   gate       可靠全量：纯测试并行（含 slow）+ bitwise 串行 + subprocess 目录串行
#   bitwise    只跑逐位 golden（串行、不钉线程数）
#   threading  _core 线程轨（test_bindings_* / test_session / test_mcp，`-m "not slow and not bitwise"`）
#   libxc      libxc 数值面（test_scf/ + test_stress_spin_gga/，`-m "not slow and not bitwise"`）
#   mpi        Stage M MPI 会话轨（test_mpi_session/，`-m "not slow"`；串行 spawn server/mpirun）
#
# 环境变量（都有可用默认）：
#   ADM_PYTHON            解释器（默认：$HOME/data/micromamba/envs/abk-py/bin/python，缺则 python3；
#                         指向 abk-gpu 的解释器时自动补 NV 库与 CUDA_PATH）
#   ADM_DEPS_ROOT         依赖根（默认 ~/data/micromamba/envs/adm-deps，conda 扁平前缀；
#                         未设时优先用该 conda env；不存在只警告，纯 Python 面照跑）
#   ADM_TEST_JOBS_FAST    fast 并行 worker 数（默认 12；设 0/1 = 串行）
#   ADM_TEST_JOBS_GATE    gate 纯测试阶段 worker 数（默认 4；设 0 = 串行，最可靠）
#   ADM_TEST_WORKER_THREADS  并行阶段每个 xdist worker 的线程数（默认 1；正整数）
#   ADM_THREAD_BUDGET     并行 CPU 预算（缺省 nproc；正整数；与 thread_policy.resolve_cpu_budget
#                         同语义；并行阶段要求 W × T ≤ B，超限 fail-fast exit 2）
#   ADM_THREAD_STRICT     严格线程配额开关（默认 1：ServerProcess 显式线程 env 超预算时
#                         ValueError；显式设 0 可退回 warning；不覆盖已有非空值）
#   ADM_SERVER_BIN / ADM_SERVER_BIN_SERIAL   compute server 二进制（未设且 build-server*/
#                         存在时自动导出；缺失的用例由 conftest 显式 skip，不算通过）
#
# 用法：tools/run_python_tests.sh <mode> [额外 pytest 参数...]
# 例：  tools/run_python_tests.sh fast
#       ADM_PYTHON=$HOME/data/micromamba/envs/abk-gpu/bin/python tools/run_python_tests.sh bitwise
#       ADM_THREAD_BUDGET=8 ADM_TEST_JOBS_FAST=8 tools/run_python_tests.sh fast -k test_smoke
#       tools/run_python_tests.sh gate -k test_session
# CI 三轨（ADR-0050 D2/D3）：CI 先把 deps 落成 conda env `adm-deps`（tools/setup_deps_env.sh），
# 再 `ADM_PYTHON=python3 tools/run_python_tests.sh threading|libxc|mpi`；本脚本从 ADM_DEPS_ROOT
# 统一导出 PATH/LD_LIBRARY_PATH/PKG_CONFIG_PATH/OPAL_PREFIX/ADM_SERVER_BIN，CI 与本地门同源。
set -euo pipefail

# 严格模式默认开：ServerProcess 显式线程 env 超预算时 ValueError（用户显式设 0 可关闭；不覆盖已有非空值）。
export ADM_THREAD_STRICT="${ADM_THREAD_STRICT:-1}"

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}" >&2
}

mode="${1:-}"
if [ -z "$mode" ]; then
    usage
    exit 2
fi
shift
case "$mode" in
    fast | gate | bitwise | threading | libxc | mpi) ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "未知模式：$mode" >&2
        usage
        exit 2
        ;;
esac

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# ---------------------------------------------------------------------------
# 解释器
# ---------------------------------------------------------------------------
py="${ADM_PYTHON:-}"
if [ -z "$py" ]; then
    if [ -x "$HOME/data/micromamba/envs/abk-py/bin/python" ]; then
        py="$HOME/data/micromamba/envs/abk-py/bin/python"
    else
        py="python3"
    fi
fi
command -v "$py" >/dev/null 2>&1 || {
    echo "错误：找不到 Python 解释器：$py（用 ADM_PYTHON 指定）" >&2
    exit 1
}

# ---------------------------------------------------------------------------
# 依赖根（ADR-0049 D2 的 configure 闸门与 server 动态库都靠它；纯 Python 面可缺）。
# ADR-0051 D1/D7：默认根 = 专用 deps env 前缀（conda 扁平布局 <env>/{bin,include,lib}）。
# ---------------------------------------------------------------------------
deps_root="${ADM_DEPS_ROOT:-}"
if [ -z "$deps_root" ]; then
    if [ -d "$HOME/data/micromamba/envs/adm-deps/include" ]; then
        deps_root="$HOME/data/micromamba/envs/adm-deps"
    fi
fi
if [ -n "$deps_root" ] && [ -d "$deps_root/include" ] && [ -d "$deps_root/lib" ]; then
    deps_prefix="$deps_root"
    deps_libdirs="$deps_prefix/lib"
else
    deps_prefix=""
    deps_libdirs=""
fi
if [ -n "$deps_prefix" ]; then
    export ADM_DEPS_ROOT="$deps_root"
    export PATH="$deps_prefix/bin:$PATH"
    export LD_LIBRARY_PATH="$deps_libdirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # conda 扁平前缀的 .pc 都在 <env>/lib/pkgconfig（D3 版本断言的同一来源）；子代理/CI 若
    # 在同一 shell 里续做 configure，PKG_CONFIG_PATH 与依赖根保持同源。
    if [ -d "$deps_prefix/lib/pkgconfig" ]; then
        export PKG_CONFIG_PATH="$deps_prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    fi
    # conda 的 OpenMPI 二进制与 deb 一样硬编码系统路径，OPAL_PREFIX 指向实际前缀；
    # conda 的 mpicxx wrapper 默认找 conda 交叉编译器，指向系统 gcc/g++（仅在未显式指定时）。
    export OPAL_PREFIX="$deps_prefix"
    export OMPI_CC="${OMPI_CC:-gcc}"
    export OMPI_CXX="${OMPI_CXX:-g++}"
else
    echo "--- 警告：依赖根 ${deps_root:-$HOME/data/micromamba/envs/adm-deps} 缺 include/+lib/；跳过依赖环境（需依赖的用例会 skip 或失败）" >&2
fi

# ---------------------------------------------------------------------------
# GPU（仅当解释器落在 abk-gpu 时；GPU 轨 local-only，ADR-0050 D1）
# ---------------------------------------------------------------------------
if [[ "$py" == *abk-gpu* ]]; then
    nv_site="$(dirname "$(dirname "$py")")/lib/python3.12/site-packages/nvidia"
    if [ -d "$nv_site" ]; then
        nv_libs="$(find "$nv_site" -maxdepth 2 -name lib -type d | tr '\n' ':')"
        export LD_LIBRARY_PATH="${nv_libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if [ -d "$HOME/data/cuda12-pyroot" ]; then
        export CUDA_PATH="$HOME/data/cuda12-pyroot"
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$CUDA_PATH/lib64"
    fi
fi

# ---------------------------------------------------------------------------
# compute server 二进制（MPI / MCP 子进程用例；默认路径与 conftest 一致）
# ---------------------------------------------------------------------------
if [ -z "${ADM_SERVER_BIN:-}" ] && [ -x "$repo_root/build-server/server/adm_compute_server" ]; then
    export ADM_SERVER_BIN="$repo_root/build-server/server/adm_compute_server"
fi
if [ -z "${ADM_SERVER_BIN_SERIAL:-}" ] &&
    [ -x "$repo_root/build-server-off/server/adm_compute_server" ]; then
    export ADM_SERVER_BIN_SERIAL="$repo_root/build-server-off/server/adm_compute_server"
fi

# ---------------------------------------------------------------------------
# 并行参数与线程配额（xdist 缺失或 workers<=1 退回串行；仅并行阶段校验并注入线程 env）
# ---------------------------------------------------------------------------
have_xdist=0
if "$py" -c 'import xdist' >/dev/null 2>&1; then
    have_xdist=1
fi

# 可选依赖 cupy：缺时 gate 阶段 3 对 GPU-only 目标（四个顶层 GPU 文件 + test_cupy_cross）显式声明跳过（不吞其它非零）。
# 只查模块存在（find_spec 不导入，返回 0=存在 / 3=确定缺失）；其它非零为探测异常，原码传播。
have_cupy=0
cupy_probe_rc=0
"$py" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("cupy") is not None else 3)' ||
    cupy_probe_rc=$?
if [ "$cupy_probe_rc" -eq 0 ]; then
    have_cupy=1
elif [ "$cupy_probe_rc" -ne 3 ]; then
    echo "错误：cupy 探测异常（退出码 $cupy_probe_rc），不当作缺依赖；原码传播" >&2
    exit "$cupy_probe_rc"
fi

trim_ws() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

is_positive_int() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

# prepare_parallel_phase <workers>：设置 parallel_jobs_args 与 thread_env_args（仅并行阶段）。
# workers 须为非负整数（0/1 或 xdist 缺失 = 串行：不注入线程 env，保持现状）。
# 并行阶段：T=ADM_TEST_WORKER_THREADS（默认 1）、B=ADM_THREAD_BUDGET（缺省 nproc）；
# W × T > B ⇒ 打印错误并 exit 2（尚未启动 pytest，fail-fast）。
parallel_jobs_args=()
thread_env_args=()
prepare_parallel_phase() {
    local workers
    workers="$(trim_ws "$1")"
    parallel_jobs_args=()
    thread_env_args=()
    if ! [[ "$workers" =~ ^[0-9]+$ ]]; then
        echo "错误：并行 worker 数必须是非负整数（收到 $1）；ADM_TEST_JOBS_FAST/GATE 须为非负整数" >&2
        exit 2
    fi
    if [ "$have_xdist" -ne 1 ] || [ "$workers" -le 1 ]; then
        return 0
    fi

    local threads budget_raw budget total
    threads="$(trim_ws "${ADM_TEST_WORKER_THREADS:-1}")"
    if [ -z "$threads" ]; then
        threads=1
    fi
    if ! is_positive_int "$threads"; then
        echo "错误：ADM_TEST_WORKER_THREADS 必须是正整数（收到 ${ADM_TEST_WORKER_THREADS:-}）" >&2
        exit 2
    fi

    budget_raw="$(trim_ws "${ADM_THREAD_BUDGET:-}")"
    if [ -z "$budget_raw" ]; then
        budget="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
        budget="$(trim_ws "$budget")"
    else
        budget="$budget_raw"
    fi
    if ! is_positive_int "$budget"; then
        echo "错误：ADM_THREAD_BUDGET 必须是正整数（收到 ${ADM_THREAD_BUDGET:-}）" >&2
        exit 2
    fi

    total=$((workers * threads))
    if [ "$total" -gt "$budget" ]; then
        echo "错误：并行线程超订（oversubscription，fail-fast）：workers=$workers × threads_per_worker=$threads = total=$total > budget=$budget" >&2
        echo "  修复建议：降低 worker 数（ADM_TEST_JOBS_FAST/GATE 或 pytest -n）、调低 ADM_TEST_WORKER_THREADS（默认 1），或提高 ADM_THREAD_BUDGET；未启动 pytest。" >&2
        exit 2
    fi
    echo "=== 并行线程配额：workers=$workers × $threads = $total ≤ budget=$budget"
    parallel_jobs_args=(-n "$workers" --dist loadscope)
    thread_env_args=(env OPENBLAS_NUM_THREADS="$threads" OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads")
}

#: 会 spawn 子进程（MPI server / GPU / MCP）或占用单卡 GPU 的目录/文件：并行阶段排除，
#: gate 阶段串行单跑。顶层 GPU 文件与 test_gpu_session/ 同理——cupy 环境里多 worker 会抢
#: 同一块 RTX 5060，故一并钉在串行阶段；abk-py 无 cupy 时 GPU-only 目标（四个顶层 GPU 文件 +
#: test_davidson/test_cupy_cross.py）在阶段 3 显式声明跳过（缺可选依赖 cupy），其余目标照常严格跑
#: （真 GPU 覆盖在 abk-gpu 轨；cupy 交叉门自 25f-4 曾因未纳入而潜伏红，见 CX-C1）。
#: test_box_quadrature_mpi.py（wave-21/W1）spawn `mpirun -n 1/2/4` 跑 C++ MPI 构建的
#: box_quadrature_test 与带 OMP_NUM_THREADS 的 Python 子进程，故进串行组。
subprocess_dirs=(
    tests/python/test_mpi_session
    tests/python/test_box_quadrature_mpi.py
    tests/python/test_boxes_mpi.py
    tests/python/test_box_rank_mpi.py
    tests/python/test_box_strategies_mpi.py
    tests/python/test_box_kb_mpi.py
    tests/python/test_box_hpsi_mpi.py
    tests/python/test_box_domain_mpi.py
    tests/python/test_box_energy_mpi.py
    tests/python/test_box_vloc_mpi.py
    tests/python/test_box_fft_mpi.py
    tests/python/test_point_stencil_mpi.py
    tests/python/test_gpu_session
    tests/python/test_mcp
    tests/python/test_gpu_fft.py
    tests/python/test_gpu_hpsi.py
    tests/python/test_gpu_pwproj.py
    tests/python/test_gpu_forces_stress.py
    tests/python/test_davidson/test_cupy_cross.py
)
ignore_args=()
for target in "${subprocess_dirs[@]}"; do
    ignore_args+=("--ignore=$target")
done

pytest_run() {
    echo "--- [$mode] pytest $*"
    "$py" -m pytest "$@"
}

pytest_run_quota() {
    # 仅 fast / gate 阶段 1 使用；thread_env_args 为空时等价 pytest_run（串行，不注入）。
    echo "--- [$mode] pytest $*"
    "${thread_env_args[@]}" "$py" -m pytest "$@"
}

echo "=== adm runner：mode=$mode  python=$py  deps_root=${ADM_DEPS_ROOT:-<无>}"
echo "=== server: ${ADM_SERVER_BIN:-<无>} / ${ADM_SERVER_BIN_SERIAL:-<无>}"
echo "=== xdist=$have_xdist（并行阶段注入线程配额；逐位 golden/串行阶段不注入）"

case "$mode" in
    fast)
        prepare_parallel_phase "${ADM_TEST_JOBS_FAST:-12}"
        pytest_run_quota tests/python -m "not slow and not bitwise" \
            "${ignore_args[@]}" "${parallel_jobs_args[@]}" "$@"
        ;;
    gate)
        # 阶段 1：纯测试全量（含 slow）并行（带线程配额）；逐位 golden 与 subprocess 目录留给后面串行。
        prepare_parallel_phase "${ADM_TEST_JOBS_GATE:-4}"
        pytest_run_quota tests/python -m "not bitwise" "${ignore_args[@]}" \
            "${parallel_jobs_args[@]}" "$@"
        # 阶段 2：逐位 golden 串行、不钉线程数（可复现性来自「不并行 + 不改归约序」）。
        pytest_run tests/python -m bitwise "${ignore_args[@]}" "$@"
        # 阶段 3：subprocess 目录/文件逐个串行（超订风险最高的一层）。
        for target in "${subprocess_dirs[@]}"; do
            # 仅现存普通文件才可声明跳过；目标缺失时照常交给 pytest（错路径 exit4 传播）。
            if [ "$have_cupy" -ne 1 ] && [ -f "$target" ]; then
                case "$target" in
                    tests/python/test_gpu_fft.py | tests/python/test_gpu_hpsi.py | \
                        tests/python/test_gpu_pwproj.py | tests/python/test_gpu_forces_stress.py | \
                        tests/python/test_davidson/test_cupy_cross.py)
                        echo "--- [$mode] 显式跳过 GPU-only 目标：$target（缺可选依赖 cupy；真 GPU 覆盖在 abk-gpu 轨）"
                        continue
                        ;;
                esac
            fi
            pytest_run "$target" "$@"
        done
        ;;
    bitwise)
        pytest_run tests/python -m bitwise "${ignore_args[@]}" "$@"
        ;;
    threading)
        pytest_run tests/python/test_bindings_core.py \
            tests/python/test_bindings_geometry.py \
            tests/python/test_bindings_package.py \
            tests/python/test_bindings_parallel.py \
            tests/python/test_bindings_pw.py \
            tests/python/test_bindings_spectral_sum.py \
            tests/python/test_session \
            tests/python/test_mcp \
            -m "not slow and not bitwise" "$@"
        ;;
    libxc)
        pytest_run tests/python/test_scf \
            tests/python/test_stress_spin_gga \
            -m "not slow and not bitwise" "$@"
        ;;
    mpi)
        pytest_run tests/python/test_mpi_session -m "not slow" "$@"
        ;;
esac

echo "=== [$mode] 全部阶段通过"
