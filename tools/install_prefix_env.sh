#!/usr/bin/env bash
# 把 abacus-kernel 里程碑 1 的 CPU 依赖安装到用户前缀（无 root），并安装 Lmod modulefile。
# 依据：ADR-0006（国内镜像）、ADR-0012（CPU 优先，不装 CUDA）、docs/env/04-modulefile.md。
#
# 设计要点：
#   * 不依赖 root：只用 apt-get download + dpkg-deb -x，不写 /usr。
#   * 前缀是"伪根"布局（<root>/usr/...），与 deb 内路径一致，故 .pc 只需把
#     /usr 前缀改写为 <root>/usr，无需 PKG_CONFIG_SYSROOT_DIR。
#   * 幂等：已下载且校验通过的 deb 不再下载；前缀已解包则跳过解包；
#     符号链接与 .pc 改写每次都重做（成本可忽略）。
#
# 用法：tools/install_prefix_env.sh [--force-extract]
set -euo pipefail

ROOT="${ABK_DEPS_ROOT:-$HOME/soft/abk-deps}"
CACHE="$ROOT/.cache/debs"
MODULE_DIR="${MODULEPATH_FIRST:-$HOME/soft/modulefiles}/abk"
MODULE_VERSION="0.1.0"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_modulefile="$script_dir/modulefiles/abk/$MODULE_VERSION.lua"

force_extract=0
[ "${1:-}" = "--force-extract" ] && force_extract=1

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

if [ "$(id -u)" -eq 0 ]; then
    echo "本脚本面向无 root 的用户前缀安装；持有 root 时请用 tools/install_env.sh" >&2
    exit 1
fi

# 镜像核对：只允许国内镜像（AGENTS 环境硬约束）。
if ! grep -rqs 'mirrors.ustc.edu.cn\|mirrors.aliyun.com\|mirrors.tuna.tsinghua.edu.cn' \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.sources 2>/dev/null; then
    echo "未检测到国内 apt 镜像，请先按 docs/env/01-mirrors.md 配置" >&2
    exit 1
fi

mkdir -p "$CACHE"

# 1) 计算需要下载的包闭包。--print-uris 只列出本机缺失/需升级的包，
#    因此系统已有的库（libc、libstdc++ 等）不会被拉进前缀。
echo "--- 解析依赖闭包（apt-get install --print-uris）"
uri_file="$CACHE/uris.txt"
apt-get install -y --no-install-recommends --print-uris "${packages[@]}" 2>/dev/null |
    grep "^'" > "$uri_file"
if ! grep -qv 'mirrors.ustc.edu.cn\|mirrors.aliyun.com\|mirrors.tuna.tsinghua.edu.cn' "$uri_file"; then
    echo "--- 全部 $(wc -l < "$uri_file") 个 deb 来自国内镜像"
else
    echo "存在非国内镜像的下载链接，拒绝继续" >&2
    exit 1
fi

# 2) 下载并校验（MD5Sum 由 apt 元数据给出）
echo "--- 下载缺失的 deb 到 $CACHE"
while read -r line; do
    url="$(echo "$line" | awk '{print $1}' | tr -d "'")"
    name="$(basename "$url")"
    md5="$(echo "$line" | awk '{print $4}' | sed 's/^MD5Sum://')"
    if [ -f "$CACHE/$name" ] && [ "$(md5sum "$CACHE/$name" | awk '{print $1}')" = "$md5" ]; then
        continue
    fi
    curl -sSL --fail --retry 3 -o "$CACHE/$name.part" "$url"
    mv "$CACHE/$name.part" "$CACHE/$name"
done < "$uri_file"

fail=0
while read -r line; do
    name="$(echo "$line" | awk '{print $1}' | tr -d "'" | xargs basename)"
    md5="$(echo "$line" | awk '{print $4}' | sed 's/^MD5Sum://')"
    [ "$(md5sum "$CACHE/$name" | awk '{print $1}')" = "$md5" ] || { echo "校验失败: $name" >&2; fail=1; }
done < "$uri_file"
[ "$fail" -eq 0 ] || exit 1

# 3) 解包到伪根前缀
if [ ! -d "$ROOT/usr" ] || [ "$force_extract" -eq 1 ]; then
    echo "--- 解包到 $ROOT"
    while read -r line; do
        name="$(echo "$line" | awk '{print $1}' | tr -d "'" | xargs basename)"
        dpkg-deb -x "$CACHE/$name" "$ROOT"
    done < "$uri_file"
else
    echo "--- 前缀已解包，跳过（--force-extract 可重做）"
fi

# 4) 补 deb 的 postinst 才会生成的 alternatives 符号链接（dpkg-deb -x 不执行脚本）
libdir="$ROOT/usr/lib/x86_64-linux-gnu"
ln -sfn openblas-pthread/libopenblas.so    "$libdir/libopenblas.so"
ln -sfn openblas-pthread/libopenblas.so.0  "$libdir/libopenblas.so.0"
ln -sfn openblas-pthread/libblas.so.3      "$libdir/libblas.so.3"
ln -sfn openblas-pthread/liblapack.so.3    "$libdir/liblapack.so.3"
ln -sfn openblas-pthread/libblas.so.3      "$libdir/libblas.so"
ln -sfn openblas-pthread/liblapack.so.3    "$libdir/liblapack.so"
for tool in mpicc mpicxx mpiCC mpic++ mpifort mpif77 mpif90 mpiexec mpirun; do
    [ -e "$ROOT/usr/bin/$tool" ] || ln -s "$tool.openmpi" "$ROOT/usr/bin/$tool"
done

# 5) 把 .pc 里的 /usr 前缀改写为实际前缀（这些 .pc 由本前缀独占，改写无副作用）
echo "--- 改写 pkg-config 前缀"
python3 - "$ROOT" <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
prefix = str(root / "usr")
pattern = re.compile(r'(^|[=:\s])/usr(/|\s|$)')

for pc in (root / "usr").rglob("*.pc"):
    lines = pc.read_text().splitlines(keepends=True)
    out = []
    for line in lines:
        if line.startswith(("Description:", "URL:")):
            out.append(line)
        else:
            out.append(pattern.sub(lambda m: m.group(1) + prefix + m.group(2), line))
    text = "".join(out)
    if text != "".join(lines):
        pc.write_text(text)
PY

# 6) 安装 modulefile（仓库内副本为源）
echo "--- 安装 modulefile 到 $MODULE_DIR/$MODULE_VERSION.lua"
mkdir -p "$MODULE_DIR"
cp "$repo_modulefile" "$MODULE_DIR/$MODULE_VERSION.lua"

echo "--- 完成。验证："
echo "    module load abk && cmake --version && mpirun --version"
