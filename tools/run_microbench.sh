#!/usr/bin/env bash
# adm C++ 微基准一条命令入口（ADR-0065 D2/D4/D5，wave-22/B9）。
#
# 流程：module load adm -> 构建 bench target（build-mpiOFF）-> OMP_NUM_THREADS=1/4 各跑一遍
#       -> 写 bench/reports/<date>-omp<N>.json（reports 不入库）-> 若 baseline 存在则对照
#       （只报告不设门：退化 >20% 仅告警，退出码 0；--strict 才非零，不在此调用）。
# 边界：本脚本不跑 ctest/pytest（微基准不是验收门）；禁 >=8 线程档（WSL2 悬崖，ADR-0065 D4）；
#       OMP 线程档只经 env 传入，不改核契约。
#
# 环境变量（可选）：
#   ADM_MICROBENCH_REPEATS  每 case 重复次数（缺省 7，工具缺省）
#   ADM_MICROBENCH_BUILD    构建目录（缺省 <repo>/build-mpiOFF）
#   ADM_MICROBENCH_KERNEL   仅跑指定内核名（透传 --kernel；缺省 --all）
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if command -v module >/dev/null 2>&1; then
    module load adm
fi

build_dir="${ADM_MICROBENCH_BUILD:-$repo_root/build-mpiOFF}"
report_dir="$repo_root/bench/reports"
baseline_path="$repo_root/bench/baseline/microbench-baseline.json"
date_tag="$(date +%F)"
repeats="${ADM_MICROBENCH_REPEATS:-7}"
kernel_args=(--all)
if [ -n "${ADM_MICROBENCH_KERNEL:-}" ]; then
    kernel_args=(--kernel "$ADM_MICROBENCH_KERNEL")
fi

# 依赖根（构建与运行都需 FFTW/OpenMP 动态库；沿 tools/run_python_tests.sh 的同源口径）。
deps_root="${ADM_DEPS_ROOT:-$HOME/data/micromamba/envs/adm-deps}"
if [ -d "$deps_root/lib" ]; then
    export LD_LIBRARY_PATH="$deps_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "=== 配置并构建 microbench（build_dir=$build_dir，ADM_BUILD_BENCH=ON）"
cmake -S "$repo_root" -B "$build_dir" -DADM_BUILD_BENCH=ON
cmake --build "$build_dir" --target microbench -j "$(nproc)"

mkdir -p "$report_dir"
reports=()
for tier in 1 4; do
    report_path="$report_dir/${date_tag}-omp${tier}.json"
    echo "=== 运行 microbench：OMP_NUM_THREADS=$tier repeats=$repeats -> $report_path"
    OMP_NUM_THREADS="$tier" OPENBLAS_NUM_THREADS="$tier" MKL_NUM_THREADS="$tier" \
        "$build_dir/bench/microbench" "${kernel_args[@]}" --repeats "$repeats" \
        --json "$report_path"
    reports+=("$report_path")
done

if [ -f "$baseline_path" ]; then
    echo "=== 对照入库 baseline：$baseline_path"
    python3 "$repo_root/tools/microbench_compare.py" "${reports[@]}" --baseline "$baseline_path" || true
else
    echo "=== 尚无入库 baseline（$baseline_path）；跳过对照。"
fi

echo "=== 完成：报告写入 $report_dir"
