#!/usr/bin/env bash
# 建立 adm 的 C++ 专用依赖 env `adm-deps`（ADR-0051 hybrid 依赖获取：conda-forge TUNA
# 预编译 + libxc 5.2.3 源码纯 C 构建 + LAPACK 由 OpenBLAS 提供）。
#
# 幂等：conda 闭包按 tools/conda-lock.yml 的 sha256 记号跳过；libxc 按源码 SHA256+构建标记
# 跳过。只在用户空间完成（无 root），channel 锁定国内镜像（ADR-0006）。
# 不删除、不重建已存在的 env：锁文件变了而 env 已存在时走增量 install，冲突时显式报错。
#
# 用法：tools/setup_deps_env.sh
#
# 产物（env 前缀 = ${MAMBA_ROOT_PREFIX:-$HOME/data/micromamba}/envs/adm-deps）：
#   <env>/{include,lib,lib/pkgconfig}  —— conda-forge: FFTW/OpenBLAS(+LAPACK)/OpenMPI/
#                                          Eigen3/GTest/msgpack-cxx；源码构建: libxc 5.2.3
#   ~/soft/modulefiles/adm/0.1.0.lua   —— `module load adm` 激活该前缀（ADR-0049 D2 闸门）
set -euo pipefail

env_name=adm-deps
platform=linux-64
channel_url=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
lockfile=${repo_root}/tools/conda-lock.yml
env_file=${repo_root}/tools/deps-environment.yml
lock_json=${repo_root}/tools/deps-lock.json
mirror_regex='mirrors\.(tuna\.tsinghua\.edu\.cn|ustc\.edu\.cn|aliyun\.com)|mirrors\.cloud\.tencent\.com'

# libxc 源码构建参数（与 tools/deps-lock.json 的 pins.libxc.source 同步；本文件负责取用，
# 版本断言在 configure 期由 cmake/Findlibxc.cmake 读 .pc 执行，ADR-0049 D3）。
libxc_version=5.2.3
libxc_sha256=38b60ed552b46367175b370e1ad5409fcf45c49b71ed13706a65b485f06a5417
libxc_mirror_base=https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/universe/libx/libxc
libxc_url=${libxc_mirror_base}/libxc_${libxc_version}.orig.tar.gz

# 工具前缀只提供构建工具（cmake/ninja），不是依赖来源；依赖只从上面的 conda env / libxc 源码来。
build_tool_prefix=${ADM_BUILD_TOOL_PREFIX:-$HOME/soft/abk-deps/usr}

# 镜像核对：只允许国内镜像（AGENTS 环境硬约束 / ADR-0006）。
if ! printf '%s' "${channel_url}" | grep -Eq "${mirror_regex}"; then
    echo "channel 不是国内镜像：${channel_url}" >&2
    exit 1
fi
if ! printf '%s' "${libxc_url}" | grep -Eq "${mirror_regex}"; then
    echo "libxc 源不是国内镜像：${libxc_url}" >&2
    exit 1
fi

# 加载 micromamba：优先已在 PATH，其次 Lmod module，最后回落到已知安装前缀。
if ! command -v micromamba >/dev/null 2>&1; then
    if type module >/dev/null 2>&1; then
        module load micromamba/2.10.0
    fi
fi
if ! command -v micromamba >/dev/null 2>&1; then
    fallback_bin=${HOME}/soft/micromamba/2.10.0/bin
    if [ -x "${fallback_bin}/micromamba" ]; then
        export PATH=${fallback_bin}:${PATH}
    fi
fi
if ! command -v micromamba >/dev/null 2>&1; then
    echo "找不到 micromamba：先 module load micromamba/2.10.0" >&2
    exit 1
fi
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/data/micromamba}
env_root=${MAMBA_ROOT_PREFIX}/envs/${env_name}

# 构建工具：cmake / ninja 由工具前缀提供（conda env 只放依赖，保持锁定纯净）。
if [ -d "${build_tool_prefix}/bin" ]; then
    export PATH=${build_tool_prefix}/bin:${PATH}
    # 工具前缀里的 cmake 需要它自己的 libarchive 等运行库（无 root 解包的伪根布局）。
    export LD_LIBRARY_PATH="${build_tool_prefix}/lib/x86_64-linux-gnu:${build_tool_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
command -v cmake >/dev/null 2>&1 || {
    echo "找不到 cmake：设 ADM_BUILD_TOOL_PREFIX 指向含 cmake 的工具前缀（当前 ${build_tool_prefix}）" >&2
    exit 1
}

[ -f "${lockfile}" ] || {
    echo "锁文件缺失：${lockfile}（ADR-0051 D2：repo-tracked conda-lock）" >&2
    exit 1
}

echo "micromamba: $(micromamba --version)  根前缀: ${MAMBA_ROOT_PREFIX}"
echo "channel:    ${channel_url}"
echo "env:        ${env_root}"
echo "lock:       ${lockfile}"

# ---------------------------------------------------------------------------
# 1) conda 闭包：认锁不认候选（版本+build+sha256 全在 conda-lock.yml）
# ---------------------------------------------------------------------------
lock_sha=$(sha256sum "${lockfile}" | cut -d' ' -f1)
conda_marker=${env_root}/conda-meta/adm-deps-conda-lock.sha256
if [ -f "${conda_marker}" ] && [ "$(cat "${conda_marker}")" = "${lock_sha}" ]; then
    echo "--- conda 闭包已与锁文件一致（${lock_sha:0:12}），跳过"
else
    if [ -d "${env_root}/conda-meta" ]; then
        echo "--- 环境 ${env_name} 已存在，按锁文件增量 install"
        micromamba install -y -n "${env_name}" -f "${lockfile}" \
            --platform "${platform}" --no-rc
    else
        echo "--- 创建环境 ${env_name}"
        micromamba create -y -n "${env_name}" -f "${lockfile}" \
            --platform "${platform}" --no-rc
    fi
    mkdir -p "${env_root}/conda-meta"
    printf '%s\n' "${lock_sha}" > "${conda_marker}"
fi

# ---------------------------------------------------------------------------
# 2) libxc 5.2.3 源码纯 C 构建（ADR-0051 A1.1；不取 conda python 绑定、不跳 6.x）
# ---------------------------------------------------------------------------
libxc_marker=${env_root}/conda-meta/adm-deps-libxc.sha256
libxc_marker_content="libxc-${libxc_version}|${libxc_sha256}|cmake-Release-shared-noxhost"
if [ -f "${env_root}/lib/libxc.so.9" ] && [ -f "${libxc_marker}" ] &&
    [ "$(cat "${libxc_marker}")" = "${libxc_marker_content}" ]; then
    echo "--- libxc ${libxc_version} 已按源码构建并安装（$(cat "${libxc_marker}")），跳过"
else
    download_dir=${HOME}/scratch/download-libxc-${libxc_version}
    build_dir=${HOME}/scratch/build-libxc-${libxc_version}
    tarball=${download_dir}/libxc_${libxc_version}.orig.tar.gz
    mkdir -p "${download_dir}"
    if [ ! -f "${tarball}" ]; then
        echo "--- 下载 libxc ${libxc_version}（TUNA ubuntu pool）"
        curl -fL --retry 3 --connect-timeout 30 \
            --output "${tarball}.part" "${libxc_url}"
        mv "${tarball}.part" "${tarball}"
    fi
    echo "--- 校验 SHA256"
    printf '%s  %s\n' "${libxc_sha256}" "${tarball}" | sha256sum -c -

    rm -rf "${build_dir}"
    mkdir -p "${build_dir}"
    tar -xzf "${tarball}" -C "${build_dir}" --strip-components=1

    echo "--- 构建 libxc ${libxc_version}（纯 C，安装进 ${env_root}）"
    # ENABLE_XHOST=OFF：与发行版构建的通用指令集一致，避免 -march=native 引入逐位漂移。
    # 禁用 Python/Fortran 绑定：本仓库只需要 C 库 + C 头（ADR-0051 A1.1）。
    cmake -S "${build_dir}" -B "${build_dir}/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON \
        -DBUILD_TESTING=OFF \
        -DENABLE_FORTRAN=OFF \
        -DENABLE_PYTHON=OFF \
        -DENABLE_XHOST=OFF \
        -DCMAKE_INSTALL_PREFIX="${env_root}" \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_INSTALL_INCLUDEDIR=include
    cmake --build "${build_dir}/build" -j "$(getconf _NPROCESSORS_ONLN)"
    cmake --install "${build_dir}/build"

    [ -f "${env_root}/lib/libxc.so.9" ] || {
        echo "libxc 安装后缺 libxc.so.9：${env_root}/lib" >&2
        exit 1
    }
    [ -f "${env_root}/lib/pkgconfig/libxc.pc" ] || {
        echo "libxc 安装后缺 pkgconfig/libxc.pc：${env_root}/lib/pkgconfig" >&2
        exit 1
    }
    printf '%s\n' "${libxc_marker_content}" > "${libxc_marker}"
    rm -rf "${build_dir}" "${download_dir}"
fi

# ---------------------------------------------------------------------------
# 3) modulefile（`module load adm` 激活同一前缀；ADR-0049 D2 闸门的运行时契约）
# ---------------------------------------------------------------------------
module_dir=${HOME}/soft/modulefiles/adm
if [ -d "${module_dir}" ] || mkdir -p "${module_dir}" 2>/dev/null; then
    cp "${repo_root}/tools/modulefiles/adm/0.1.0.lua" "${module_dir}/0.1.0.lua"
    echo "--- modulefile 已安装：${module_dir}/0.1.0.lua"
else
    echo "--- 警告：无法写入 ${module_dir}；module load adm 不可用（可用 -DADM_DEPS_ROOT 直传）" >&2
fi

# ---------------------------------------------------------------------------
# 4) 汇总：锁文件的 pin 表 + 实际命中版本（configure 期断言读同一份 pin）
# ---------------------------------------------------------------------------
echo "--- 依赖 pin 表（tools/deps-lock.json）---"
python3 - "${lock_json}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    lock = json.load(fh)
print("schema:", lock.get("schema"))
for key, pin in lock["pins"].items():
    print("  %-11s %-6s %-28s %s" % (key, pin.get("tier", ""), pin.get("package", ""), pin.get("version", "")))
PY
echo "--- 实际命中 ---"
echo "libxc:      $(cat "${env_root}/lib/pkgconfig/libxc.pc" | grep '^Version:' | tr -d '\r')"
for lib in libfftw3.so.3 libopenblas.so.0 libmpi.so.40 libxc.so.9; do
    printf '%-13s %s\n' "${lib}:" "$(readlink -f "${env_root}/lib/${lib}" 2>/dev/null || echo 缺失)"
done
python3 - "${env_root}" <<'PY'
import sys
from pathlib import Path
env = Path(sys.argv[1])
hpp = env / "include/msgpack/version_master.hpp"
if hpp.is_file():
    vals = {}
    for line in hpp.read_text(encoding="utf-8").splitlines():
        for part in ("MAJOR", "MINOR", "REVISION"):
            key = "MSGPACK_VERSION_" + part
            if line.startswith("#define " + key):
                vals[part] = line.split()[-1]
    print("msgpack-cxx:  %s" % ".".join(vals.get(p, "?") for p in ("MAJOR", "MINOR", "REVISION")))
PY

# 锁文件 pin 与源码构建参数必须同源（防两处手改漂移）。
python3 - "${lock_json}" "${libxc_sha256}" "${libxc_version}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    src = json.load(fh)["pins"]["libxc"]["source"]
if src["sha256"] != sys.argv[2] or src["filename"] != "libxc_%s.orig.tar.gz" % sys.argv[3]:
    sys.exit("tools/deps-lock.json 与 tools/setup_deps_env.sh 的 libxc 源不一致，禁继续（ADR-0051 D2 单一权威）")
print("--- 锁文件与安装器 libxc 源一致")
PY

echo "--- 激活方式（当前 shell）---"
echo "module load adm    # 或 eval \"\$(micromamba shell hook --shell bash)\" && micromamba activate ${env_name}"
echo "--- 清理 micromamba 缓存（RULES：安装后清理 flat repodata）---"
micromamba clean --all -y >/dev/null
