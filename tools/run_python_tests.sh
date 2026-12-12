#!/usr/bin/env bash
# 分阶段 Python 测试 runner —— 本地门 / CI 三轨 / 子代理共用同一入口（ADR-0050 D5）。
#
# 为什么要有这个脚本：环境（依赖根 PATH/LD_LIBRARY_PATH/OPAL_PREFIX、compute server 二进制、
# 可选 GPU 的 NV 库/CUDA_PATH）与「哪些用例能并行」是两件反复被试错的事。conftest.py 已记录：
#   * **不要** export OMP_NUM_THREADS / OPENBLAS_NUM_THREADS=1 —— 会改 BLAS 归约顺序，让逐位
#     golden 在最后 1-2 ulp 上红（实测 -n12 + OMP=1 ⇒ 5 条红）；
#   * 逐位 golden（`-m bitwise`：R1 纯 numpy 对称性基线 / R2 会话终态 sha256 / R3 LDA 力基线）
#     必须**串行**且不钉线程数；
#   * 本机 12 核 / 19 GB 下 `-n 12` 不钉线程 = 12 worker × 12 BLAS 线程抢 12 核 ⇒ 27 min +
#     node down + 假红；可靠路径是串行（全量 12 min）或克制的 worker 数。
# 本脚本因此：**从不**写线程数环境变量；并行阶段 worker 数克制（可覆盖）；bitwise 与
# subprocess 目录（MPI / GPU / MCP 会 spawn 子进程）一律串行。
#
# 模式：
#   fast       纯测试全并行（`-m "not slow and not bitwise"`，排除 subprocess 目录）——日常快跑
#   gate       可靠全量：纯测试并行（含 slow）+ bitwise 串行 + subprocess 目录串行
#   bitwise    只跑逐位 golden（串行、不钉线程数）
#   threading  _core 线程轨（test_bindings_* / test_session / test_mcp，`-m "not slow and not bitwise"`）
#   libxc      libxc 数值面（test_scf/ + test_stress_spin_gga.py，`-m "not slow and not bitwise"`）
#   mpi        Stage M MPI 会话轨（test_mpi_session/，`-m "not slow"`；串行 spawn server/mpirun）
#
# 环境变量（都有可用默认）：
#   ADM_PYTHON            解释器（默认：$HOME/data/micromamba/envs/abk-py/bin/python，缺则 python3；
#                         指向 abk-gpu 的解释器时自动补 NV 库与 CUDA_PATH）
#   ADM_DEPS_ROOT         依赖根（默认 ~/data/micromamba/envs/adm-deps，conda 扁平前缀；
#                         旧伪根 ~/soft/abk-deps/usr 仍识别；不存在只警告，纯 Python 面照跑）
#   ADM_TEST_JOBS_FAST    fast 并行 worker 数（默认 12）
#   ADM_TEST_JOBS_GATE    gate 纯测试阶段 worker 数（默认 4；设 0 = 串行，最可靠）
#   ADM_SERVER_BIN / ADM_SERVER_BIN_SERIAL   compute server 二进制（未设且 build-server*/
#                         存在时自动导出；缺失的用例由 conftest 显式 skip，不算通过）
#
# 用法：tools/run_python_tests.sh <mode> [额外 pytest 参数...]
# 例：  tools/run_python_tests.sh fast
#       ADM_PYTHON=$HOME/data/micromamba/envs/abk-gpu/bin/python tools/run_python_tests.sh bitwise
#       tools/run_python_tests.sh gate -k test_session
# CI 三轨（ADR-0050 D2/D3）：CI 先把 deps 落成 conda env `adm-deps`（tools/setup_deps_env.sh），
# 再 `ADM_PYTHON=python3 tools/run_python_tests.sh threading|libxc|mpi`；本脚本从 ADM_DEPS_ROOT
# 统一导出 PATH/LD_LIBRARY_PATH/PKG_CONFIG_PATH/OPAL_PREFIX/ADM_SERVER_BIN，CI 与本地门同源。
set -euo pipefail

usage() {
    sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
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
# ADR-0051 D1/D7：默认根 = 专用 deps env 前缀（conda 扁平布局 <env>/{bin,include,lib}）；
# 旧 deb 伪根 <root>/usr 仍识别（过渡期共存，不再由任何脚本生成）。
# ---------------------------------------------------------------------------
deps_root="${ADM_DEPS_ROOT:-}"
if [ -z "$deps_root" ]; then
    if [ -d "$HOME/data/micromamba/envs/adm-deps/include" ]; then
        deps_root="$HOME/data/micromamba/envs/adm-deps"
    else
        deps_root="$HOME/soft/abk-deps"
    fi
fi
if [ -d "$deps_root/usr" ]; then
    deps_prefix="$deps_root/usr"
    deps_libdirs="$deps_prefix/lib/x86_64-linux-gnu:$deps_prefix/lib"
elif [ -d "$deps_root/include" ] && [ -d "$deps_root/lib" ]; then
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
    echo "--- 警告：依赖根 $deps_root 既无 usr/ 也无 include/+lib/；跳过依赖环境（需依赖的用例会 skip 或失败）" >&2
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
# 并行参数（xdist 缺失就退回串行；**永不**设置线程数环境变量）
# ---------------------------------------------------------------------------
have_xdist=0
if "$py" -c 'import xdist' >/dev/null 2>&1; then
    have_xdist=1
fi

# parallel_args <workers>：把 worker 数翻译成 pytest 参数（0/非正数 = 串行）
parallel_args() {
    local workers="$1"
    if [ "$have_xdist" -eq 1 ] && [ "$workers" -gt 1 ] 2>/dev/null; then
        printf '%s\n' "-n" "$workers" "--dist" "loadscope"
    fi
}

#: 会 spawn 子进程（MPI server / GPU / MCP）的目录：并行阶段排除，gate 阶段串行单跑。
subprocess_dirs=(tests/python/test_mpi_session tests/python/test_gpu_session tests/python/test_mcp)
ignore_args=()
for dir in "${subprocess_dirs[@]}"; do
    ignore_args+=("--ignore=$dir")
done

pytest_run() {
    echo "--- [$mode] pytest $*"
    "$py" -m pytest "$@"
}

echo "=== adm runner：mode=$mode  python=$py  deps_root=${ADM_DEPS_ROOT:-<无>}"
echo "=== server: ${ADM_SERVER_BIN:-<无>} / ${ADM_SERVER_BIN_SERIAL:-<无>}"
echo "=== xdist=$have_xdist（线程数环境变量不设置：conftest 教训）"

case "$mode" in
    fast)
        mapfile -t jobs_args < <(parallel_args "${ADM_TEST_JOBS_FAST:-12}")
        pytest_run tests/python -m "not slow and not bitwise" \
            "${ignore_args[@]}" "${jobs_args[@]}" "$@"
        ;;
    gate)
        # 阶段 1：纯测试全量（含 slow）并行；逐位 golden 与 subprocess 目录留给后面串行。
        mapfile -t jobs_args < <(parallel_args "${ADM_TEST_JOBS_GATE:-4}")
        pytest_run tests/python -m "not bitwise" "${ignore_args[@]}" "${jobs_args[@]}" "$@"
        # 阶段 2：逐位 golden 串行、不钉线程数（可复现性来自「不并行 + 不改归约序」）。
        pytest_run tests/python -m bitwise "${ignore_args[@]}" "$@"
        # 阶段 3：subprocess 目录逐个串行（超订风险最高的一层）。
        for dir in "${subprocess_dirs[@]}"; do
            pytest_run "$dir" "$@"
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
            tests/python/test_session \
            tests/python/test_mcp \
            -m "not slow and not bitwise" "$@"
        ;;
    libxc)
        pytest_run tests/python/test_scf \
            tests/python/test_stress_spin_gga.py \
            -m "not slow and not bitwise" "$@"
        ;;
    mpi)
        pytest_run tests/python/test_mpi_session -m "not slow" "$@"
        ;;
esac

echo "=== [$mode] 全部阶段通过"
