#!/usr/bin/env bash
# 〔superseded by ADR-0051 D5，2026-12-17〕本脚本为 apt 时代旧入口，零活跃调用方。
# 替代：tools/setup_deps_env.sh（C++ 依赖）+ tools/setup_python_env.sh（Python 环境）。
# 保留供考古，禁止在新流程中 source/执行。
# 安装 adm 里程碑 1 的 CPU 依赖（ADR-0006 / ADR-0012）。
# 幂等：已安装的包跳过；不装 CUDA、不装驱动、不触碰任何国外源。
# 用法：sudo tools/install_env.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "需要 root 权限：sudo tools/install_env.sh" >&2
    exit 1
fi

packages=(
    cmake
    ninja-build
    libfftw3-dev
    libopenblas-dev
    liblapack-dev
    libopenmpi-dev
    libxc-dev
    libgtest-dev
    libeigen3-dev
    clang-format
    clang-tidy
)

# 镜像核对：只允许国内镜像（AGENTS 环境硬约束）。
if ! grep -rqs 'mirrors.ustc.edu.cn\|mirrors.aliyun.com\|mirrors.tuna.tsinghua.edu.cn' \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.sources 2>/dev/null; then
    echo "未检测到国内 apt 镜像，请先按 docs/env/01-mirrors.md 配置" >&2
    exit 1
fi

apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"

echo "--- 版本核对 ---"
dpkg-query -W -f='${Package} ${Version}\n' "${packages[@]}"
echo "--- 工具可用性 ---"
cmake --version | head -1
ninja --version
clang-format --version
clang-tidy --version | head -1
mpirun --version 2>/dev/null | head -1 || ompi_info --version | head -1
