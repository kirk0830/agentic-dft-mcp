#!/usr/bin/env bash
# 把 adm 的 CPU 依赖安装到用户前缀（无 root），并安装 Lmod modulefile。
# 依据：ADR-0049 D1/D4/D6/D9（锁文件驱动获取 + 分层 pin + 镜像豁免）、ADR-0006（国内镜像）、
#       ADR-0012（CPU 优先）、docs/env/04-modulefile.md。
#
# 设计要点：
#   * 不依赖 root：只用 curl（直连镜像 pool）/ apt-get download + dpkg-deb -x，不写 /usr。
#   * 获取只认 tools/deps-lock.json：精确版本 + SHA256 + pool 路径，**不认 apt 候选**。
#     镜像漂移不影响已缓存 artifact；缓存里 SHA256 对得上就直接复用（冻结 artifact）。
#   * 前缀是"伪根"布局（<root>/usr/...），与 deb 内路径一致，故 .pc 只需把
#     /usr 前缀改写为 <root>/usr，无需 PKG_CONFIG_SYSROOT_DIR。
#   * 幂等：逐包判定——deb 内文件全部已落地则跳过解包（新增/升级包能解包）；
#     缓存命中（SHA256 与锁文件一致）则跳过下载；符号链接与 .pc 改写每次都重做（成本可忽略）。
#   * 镜像豁免（ADR-0049 D6）：ADM_ALLOW_ANY_MIRROR=1 时 apt 源核对只警告不拦（runner 口径）；
#     默认 OFF，本机仍强制国内镜像（ADR-0006）。
#
# 用法：tools/install_prefix_env.sh [--force-extract]
# 环境变量：ADM_DEPS_ROOT（前缀根，默认 ~/soft/abk-deps）、ADM_DEPS_LOCK（锁文件路径）、
#           ADM_ALLOW_ANY_MIRROR=1（runner 镜像豁免，默认关）、MODULEPATH_FIRST（modulefile 落点）
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ADM_DEPS_ROOT:-$HOME/soft/abk-deps}"
CACHE="$ROOT/.cache/debs"
EXTRACT_STATE="$ROOT/.cache/extracted"
APT_LISTS="$ROOT/.cache/apt-lists"
APT_ARCHIVES="$ROOT/.cache/apt-archives"
LOCK="${ADM_DEPS_LOCK:-$script_dir/deps-lock.json}"
MODULE_DIR="${MODULEPATH_FIRST:-$HOME/soft/modulefiles}/adm"
MODULE_VERSION="0.1.0"
repo_modulefile="$script_dir/modulefiles/adm/$MODULE_VERSION.lua"

force_extract=0
[ "${1:-}" = "--force-extract" ] && force_extract=1

die() {
    echo "错误：$*" >&2
    exit 1
}

if [ "$(id -u)" -eq 0 ]; then
    echo "本脚本面向无 root 的用户前缀安装；持有 root 时请用 tools/install_env.sh" >&2
    exit 1
fi

[ -f "$LOCK" ] || die "依赖锁文件缺失：$LOCK（repo-tracked，见 ADR-0049 D9）"

# ---------------------------------------------------------------------------
# 镜像策略（ADR-0006 / ADR-0049 D6）
# ---------------------------------------------------------------------------
mirror_regex='mirrors\.ustc\.edu\.cn|mirrors\.tuna\.tsinghua\.edu\.cn|mirrors\.aliyun\.com'
allow_any_mirror="${ADM_ALLOW_ANY_MIRROR:-0}"

require_domestic_apt_mirrors() {
    if grep -rqsE "$mirror_regex" \
        /etc/apt/sources.list /etc/apt/sources.list.d/*.sources 2>/dev/null; then
        return 0
    fi
    if [ "$allow_any_mirror" = "1" ]; then
        echo "警告：apt 源中未检测到国内镜像；ADM_ALLOW_ANY_MIRROR=1 显式豁免（runner 口径，ADR-0049 D6）" >&2
        return 0
    fi
    echo "未检测到国内 apt 镜像，请先按 docs/env/01-mirrors.md 配置；runner 环境可用 ADM_ALLOW_ANY_MIRROR=1 显式豁免" >&2
    return 1
}
require_domestic_apt_mirrors || exit 1

# ---------------------------------------------------------------------------
# 读锁文件（python3 解析；脚本其余部分保持纯 bash）
# ---------------------------------------------------------------------------
command -v python3 >/dev/null 2>&1 || die "需要 python3 解析锁文件"

lock_lines_text="$(python3 - "$LOCK" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    lock = json.load(fh)
if lock.get("schema") != "adm-deps-lock/1":
    sys.exit("不认识的锁文件 schema: %r" % (lock.get("schema"),))

base = lock["baseline"]
print("BASELINE\t%s\t%s\t%s" % (base["release"], base["release_version"], base["architecture"]))
for mirror in lock["mirrors"]["preferred"]:
    print("MIRROR\t%s" % mirror)
for art in lock["artifacts"]:
    if art["type"] != "deb" or not art.get("active", True):
        continue
    print("\t".join([
        "DEB", art["name"], art["version"], art["architecture"],
        art["kind"], art["tier"], art["filename"], art["pool_path"],
        str(art["size"]), art["sha256"],
    ]))
PY
)" || die "锁文件解析失败：$LOCK"
mapfile -t lock_lines <<<"$lock_lines_text"

baseline_arch=""
baseline_release=""
mirrors=()
deb_name=()
deb_version=()
deb_arch=()
deb_kind=()
deb_tier=()
deb_file=()
deb_pool=()
deb_size=()
deb_sha=()
for line in "${lock_lines[@]}"; do
    IFS=$'\t' read -r -a f <<<"$line"
    case "${f[0]:-}" in
        BASELINE)
            baseline_release="${f[1]}"
            baseline_arch="${f[3]}"
            ;;
        MIRROR)
            mirrors+=("${f[1]}")
            ;;
        DEB)
            deb_name+=("${f[1]}")
            deb_version+=("${f[2]}")
            deb_arch+=("${f[3]}")
            deb_kind+=("${f[4]}")
            deb_tier+=("${f[5]}")
            deb_file+=("${f[6]}")
            deb_pool+=("${f[7]}")
            deb_size+=("${f[8]}")
            deb_sha+=("${f[9]}")
            ;;
        *)
            die "无法解析锁文件行：$line"
            ;;
    esac
done

[ "${#deb_name[@]}" -gt 0 ] || die "锁文件没有任何 active deb 条目：$LOCK"
[ "${#mirrors[@]}" -gt 0 ] || die "锁文件没有可用镜像：$LOCK"

host_arch="$(dpkg --print-architecture)"
[ "$host_arch" = "$baseline_arch" ] ||
    die "架构不匹配：锁文件为 $baseline_arch，本机为 $host_arch"

if [ -r /etc/os-release ]; then
    codename="$(awk -F= '/^VERSION_CODENAME=/{gsub(/"/, "", $2); print $2}' /etc/os-release)"
    if [ -n "$codename" ] && [ "$codename" != "$baseline_release" ]; then
        die "发行版不匹配：锁文件为 $baseline_release，本机为 $codename（锁文件基线见 ADR-0049 D9）"
    fi
fi

# 下载 URL 只允许国内镜像；豁免变量仅放宽核对（runner 口径），不改清单。
for mirror in "${mirrors[@]}"; do
    if ! printf '%s' "$mirror" | grep -qE "$mirror_regex"; then
        if [ "$allow_any_mirror" = "1" ]; then
            echo "警告：锁文件镜像不在国内白名单，ADM_ALLOW_ANY_MIRROR=1 豁免：$mirror" >&2
        else
            die "锁文件镜像不在国内白名单（ADR-0006）：$mirror"
        fi
    fi
done

mkdir -p "$CACHE" "$EXTRACT_STATE"

# ---------------------------------------------------------------------------
# apt 元数据（仅 apt-get download 兜底需要；直连 pool URL 不依赖索引）
# ---------------------------------------------------------------------------
if [ "$(id -u)" -eq 0 ]; then
    apt_opts=()
else
    apt_opts=(
        -o "Dir::State::Lists=$APT_LISTS"
        -o "Dir::Cache=$APT_ARCHIVES"
        -o "Dir::Cache::archives=$APT_ARCHIVES/archives"
    )
fi

refresh_apt_metadata() {
    echo "--- 刷新 apt 元数据（供 apt-get download 兜底；锁文件直连获取不依赖索引）"
    if [ "$(id -u)" -eq 0 ]; then
        apt-get update || echo "警告：apt-get update 失败；继续走锁文件直连获取" >&2
        return 0
    fi
    mkdir -p "$APT_LISTS/partial" "$APT_ARCHIVES/archives/partial"
    if apt-get "${apt_opts[@]}" -o Acquire::Languages=none update >/dev/null 2>&1; then
        echo "--- apt 元数据就绪（用户级 $APT_LISTS）"
    else
        echo "警告：用户级 apt 索引刷新失败；继续走锁文件直连获取（apt-get download 兜底不可用）" >&2
    fi
}

# ---------------------------------------------------------------------------
# 缓存：canonical 文件名 = 锁文件 filename；旧缓存可能带 URL 编码（%2b/%7e），按 SHA256 认领
# ---------------------------------------------------------------------------
declare -A cached_sha=()
cache_index_built=0

index_cache() {
    [ "$cache_index_built" -eq 1 ] && return 0
    shopt -s nullglob
    local f sha
    for f in "$CACHE"/*.deb; do
        sha="$(sha256sum "$f" | awk '{print $1}')"
        cached_sha["$sha"]="$f"
    done
    shopt -u nullglob
    cache_index_built=1
}

# 返回 0 = 缓存命中（必要时把 URL 编码文件名改名为锁文件文件名）
cache_usable() {
    local filename="$1" sha="$2"
    local deb="$CACHE/$filename"
    if [ -f "$deb" ] && [ "$(sha256sum "$deb" | awk '{print $1}')" = "$sha" ]; then
        return 0
    fi
    index_cache
    if [ -n "${cached_sha[$sha]:-}" ]; then
        mv -f "${cached_sha[$sha]}" "$deb"
        cached_sha["$sha"]="$deb"
        return 0
    fi
    return 1
}

fetch_from_mirrors() {
    local name="$1" version="$2" filename="$3" pool="$4" sha="$5"
    local mirror url
    for mirror in "${mirrors[@]}"; do
        url="$mirror/$pool"
        echo "--- $name $version: 获取 $url"
        if curl -fsSL --retry 2 --connect-timeout 20 --max-time 600 \
            -o "$CACHE/$filename.part" "$url"; then
            if [ "$(sha256sum "$CACHE/$filename.part" | awk '{print $1}')" = "$sha" ]; then
                mv -f "$CACHE/$filename.part" "$CACHE/$filename"
                return 0
            fi
            echo "SHA256 与锁文件不符，丢弃：$url" >&2
            rm -f "$CACHE/$filename.part"
        else
            rm -f "$CACHE/$filename.part"
        fi
    done
    return 1
}

# 兜底：apt-get download 精确版本（仍需锁文件 SHA256 校验，绝不回退候选）
fetch_via_apt() {
    local name="$1" version="$2" filename="$3" sha="$4"
    local tmpdir f
    tmpdir="$(mktemp -d "$CACHE/.apt-download.XXXXXX")"
    if ( cd "$tmpdir" && apt-get "${apt_opts[@]}" download "$name=$version" >/dev/null 2>&1 ); then
        shopt -s nullglob
        for f in "$tmpdir"/*.deb; do
            if [ "$(sha256sum "$f" | awk '{print $1}')" = "$sha" ]; then
                mv -f "$f" "$CACHE/$filename"
                shopt -u nullglob
                rm -rf "$tmpdir"
                return 0
            fi
        done
        shopt -u nullglob
    fi
    rm -rf "$tmpdir"
    return 1
}

unavailable_guidance() {
    local name="$1" version="$2" filename="$3"
    cat >&2 <<EOF
错误：无法获取锁文件钉扎的 $name $version（所有国内镜像直连与 apt 兜底均失败）。
禁静默回退 apt 候选版本（ADR-0049 D1/D9 的唯一获取契约）。可选路径：
  1) 该版本可能已被镜像 prune：显式更新 $LOCK 到镜像现存版本，经评审后再跑；
  2) libxc 可由 ADR-0049 D10 源码构建（wave-12/23d）替代 deb；
  3) 或按 ADR-0006 vendored+checksum 口径把 artifact 放到 $CACHE/$filename。
EOF
}

# ---------------------------------------------------------------------------
# 解包：逐包落地判定（与旧 header_only 分支对称；伪根已存在也能解新包/升级包）
# ---------------------------------------------------------------------------
deb_paths=()

package_extracted() {
    local deb="$1" path
    deb_paths=()
    # tar -t 逐行列成员（保留含空格的文件名；dpkg-deb -c 的定宽列会截断空格名）
    mapfile -t deb_paths < <(dpkg-deb --fsys-tarfile "$deb" | tar -tf - | grep -v '/$')
    for path in "${deb_paths[@]}"; do
        [ -e "$ROOT/${path#./}" ] || [ -L "$ROOT/${path#./}" ] || return 1
    done
    return 0
}

extract_package() {
    local name="$1" version="$2" filename="$3" sha="$4"
    local deb="$CACHE/$filename"
    local marker="$EXTRACT_STATE/$filename.sha256"
    if [ "$force_extract" -eq 0 ]; then
        if [ -f "$marker" ] && [ "$(cat "$marker")" != "$sha" ]; then
            : # 锁文件换了 artifact：必须重解包
        elif package_extracted "$deb"; then
            echo "--- $name $version: 已落地（逐包判定），跳过解包"
            printf '%s\n' "$sha" >"$marker"
            return 0
        fi
    fi
    echo "--- $name $version: 解包到 $ROOT"
    dpkg-deb -x "$deb" "$ROOT"
    printf '%s\n' "$sha" >"$marker"
}

# ---------------------------------------------------------------------------
# 主流程：按锁文件逐条 fetch → 校验 → 解包
# ---------------------------------------------------------------------------
echo "--- 锁文件：$LOCK（${#deb_name[@]} 个 deb，基线 $baseline_release/$baseline_arch）"

need_fetch=0
for i in "${!deb_name[@]}"; do
    if ! cache_usable "${deb_file[$i]}" "${deb_sha[$i]}"; then
        need_fetch=1
        break
    fi
done
if [ "$need_fetch" -eq 1 ]; then
    refresh_apt_metadata
fi

fetched=0
reused=0
for i in "${!deb_name[@]}"; do
    name="${deb_name[$i]}"
    version="${deb_version[$i]}"
    filename="${deb_file[$i]}"
    pool="${deb_pool[$i]}"
    sha="${deb_sha[$i]}"
    size="${deb_size[$i]}"

    if cache_usable "$filename" "$sha"; then
        echo "--- $name $version: 缓存命中（SHA256 与锁文件一致），跳过下载"
        reused=$((reused + 1))
    else
        echo "--- $name $version: 拉取（${size} B，锁文件钉扎版本，tier=${deb_tier[$i]}）"
        fetch_from_mirrors "$name" "$version" "$filename" "$pool" "$sha" ||
            fetch_via_apt "$name" "$version" "$filename" "$sha" ||
            { unavailable_guidance "$name" "$version" "$filename"; exit 1; }
        fetched=$((fetched + 1))
    fi

    extract_package "$name" "$version" "$filename" "$sha"
done
echo "--- 下载 $fetched 个，缓存复用 $reused 个（共 ${#deb_name[@]} 个锁文件条目）"

# 补 deb 的 postinst 才会生成的 alternatives 符号链接（dpkg-deb -x 不执行脚本）
libdir="$ROOT/usr/lib/x86_64-linux-gnu"
mkdir -p "$ROOT/usr/bin" "$libdir"
ln -sfn openblas-pthread/libopenblas.so "$libdir/libopenblas.so"
ln -sfn openblas-pthread/libopenblas.so.0 "$libdir/libopenblas.so.0"
ln -sfn openblas-pthread/libblas.so.3 "$libdir/libblas.so.3"
ln -sfn openblas-pthread/liblapack.so.3 "$libdir/liblapack.so.3"
ln -sfn openblas-pthread/libblas.so.3 "$libdir/libblas.so"
ln -sfn openblas-pthread/liblapack.so.3 "$libdir/liblapack.so"
for tool in mpicc mpicxx mpiCC mpic++ mpifort mpif77 mpif90 mpiexec mpirun; do
    [ -e "$ROOT/usr/bin/$tool" ] || [ -L "$ROOT/usr/bin/$tool" ] ||
        ln -s "$tool.openmpi" "$ROOT/usr/bin/$tool"
done

# 把 .pc 里的 /usr 前缀改写为实际前缀（这些 .pc 由本前缀独占，改写无副作用）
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

# 安装 modulefile（仓库内副本为源）
echo "--- 安装 modulefile 到 $MODULE_DIR/$MODULE_VERSION.lua"
mkdir -p "$MODULE_DIR"
cp "$repo_modulefile" "$MODULE_DIR/$MODULE_VERSION.lua"

# 锁文件 pin 表（审计用）
echo "--- 锁文件 pin 表："
python3 - "$LOCK" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    lock = json.load(fh)
for key, pin in lock["pins"].items():
    print("    %-14s %-8s %-22s %s" % (key, pin["tier"], pin["deb"], pin["version"]))
PY

echo "--- 完成。验证："
echo "    module load adm && cmake --version && mpirun --version"
