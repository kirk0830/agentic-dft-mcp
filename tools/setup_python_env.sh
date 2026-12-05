#!/usr/bin/env bash
# 创建 abacus-kernel 的 Python 测试环境 abk-py（RULES §7 / ADR-0014 / ADR-0006）。
# 幂等：环境已存在时只做增量同步，不删除、不重建已有的环境。
# 全部用户空间完成（无 root），channel 锁定国内镜像（TUNA conda-forge）。
# 用法：tools/setup_python_env.sh
set -euo pipefail

env_name=abk-py
channel_url=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_file=${repo_root}/tools/environment.yml
mirror_regex='mirrors\.(tuna\.tsinghua\.edu\.cn|ustc\.edu\.cn|aliyun\.com)|mirrors\.cloud\.tencent\.com'

# 镜像核对：只允许国内镜像（AGENTS 环境硬约束 / ADR-0006）。
if ! printf '%s' "${channel_url}" | grep -Eq "${mirror_regex}"; then
    echo "channel 不是国内镜像：${channel_url}" >&2
    exit 1
fi

# 加载 micromamba：优先 Lmod module，其次已在 PATH，最后回落到已知安装前缀。
if ! command -v micromamba >/dev/null 2>&1; then
    if type module >/dev/null 2>&1; then
        module load micromamba/2.10.0
    fi
fi
if ! command -v micromamba >/dev/null 2>&1; then
    fallback_bin=${HOME}/soft/micromamba/2.10.0/bin
    if [ -x "${fallback_bin}/micromamba" ]; then
        export PATH=${fallback_bin}:${PATH}
        export MAMBA_ROOT_PREFIX=${HOME}/data/micromamba
    fi
fi
if ! command -v micromamba >/dev/null 2>&1; then
    echo "找不到 micromamba：先 module load micromamba/2.10.0" >&2
    exit 1
fi

echo "micromamba: $(micromamba --version)  根前缀: ${MAMBA_ROOT_PREFIX:-未设置}"
echo "channel:    ${channel_url}"

# 解析环境元数据；解析失败说明 channel 不可达或镜像缺包，直接失败而不静默退化。
if micromamba env list 2>/dev/null | grep -Eq "(^|[[:space:]])${env_name}([[:space:]]|$)"; then
    echo "环境 ${env_name} 已存在，增量同步 tools/environment.yml"
    micromamba install -y -n "${env_name}" -f "${env_file}" \
        --override-channels -c "${channel_url}"
else
    echo "创建环境 ${env_name}"
    micromamba create -y -n "${env_name}" -f "${env_file}" \
        --override-channels -c "${channel_url}"
fi

echo "--- 包版本 ---"
micromamba list -n "${env_name}"

echo "--- 自测：import / pytest / 插件 ---"
micromamba run -n "${env_name}" python -c \
    "import numpy, pytest, pybind11; print('numpy', numpy.__version__); \
print('pytest', pytest.__version__); print('pybind11', pybind11.__version__)"
micromamba run -n "${env_name}" pytest --version
micromamba run -n "${env_name}" python -m pytest -n auto -q "${repo_root}/tests/python"

echo "--- 激活方式（当前 shell） ---"
echo 'eval "$(micromamba shell hook --shell bash)" && micromamba activate '"${env_name}"
