"""deps 锁文件契约自测（ADR-0051 D2/D4；ADR-0049 D1/D4/D9 的机型延续）。

被测：``tools/deps-lock.json``（schema 2，hybrid 依赖获取的唯一 pin 表）与
``tools/conda-lock.yml``（conda 闭包的精确版本+build+SHA256）。断言**内部一致性**与安装脚本
依赖的字段契约（不联网、不建 env、不构建）：

- schema / installer / conda 环境名与平台固定；
- conda channel 仍是国内镜像（ADR-0006）；libxc 源是用户一次性授权的 gitlab 国际源
  （ADR-0082 D8：7.x 源码 tarball 无国内镜像，GB-A2/GB-P1 证）；
- 每个 pin 条目的 tier 合法、带 package/version/abi_version；pin 档只允许 libxc/msgpack；
- libxc 源码条目带 64 位 SHA256 + 授权 gitlab archive URL + 纯 C/CPU 构建参数（无 XHOST）；
- LAPACK 由 OpenBLAS 提供（版本与 openblas pin 一致，ADR-0051 A1.2）；
- ``pins`` 的 conda 包版本与 ``tools/conda-lock.yml`` 里同名包版本+sha256 一致（防两处漂移）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = REPO_ROOT / "tools" / "deps-lock.json"
CONDA_LOCK_PATH = REPO_ROOT / "tools" / "conda-lock.yml"
CONDA_ENV_PATH = REPO_ROOT / "tools" / "deps-environment.yml"
SETUP_SCRIPT = REPO_ROOT / "tools" / "setup_deps_env.sh"
DOMESTIC_CONDA = re.compile(
    r"^https://mirrors\.(?:ustc\.edu\.cn|tuna\.tsinghua\.edu\.cn|aliyun\.com)/anaconda/cloud/conda-forge$"
)
#: 用户 2026-12-24 一次性授权的 libxc 源码源（ADR-0082 D8：7.x tarball 无国内镜像；SHA256 钉死）。
AUTHORIZED_LIBXC_SOURCE = re.compile(
    r"^https://gitlab\.com/libxc/libxc/-/archive/7\.2\.1/libxc-7\.2\.1\.tar\.gz$"
)
DIGEST = re.compile(r"^[0-9a-f]{64}$")
TIERS = frozenset({"pin", "abi", "record", "source"})


def _load_lock():
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def _conda_lock_packages():
    """从 conda-lock.yml 抓 ``name/version/sha256``（不引入 PyYAML：缩进状态机足够）。"""
    packages = {}
    name = version = sha256 = None

    def flush():
        if name and version:
            packages[name] = {"version": version, "sha256": sha256}

    for line in CONDA_LOCK_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- name: "):
            flush()
            name, version, sha256 = stripped[len("- name: ") :], None, None
        elif name and stripped.startswith("version: ") and version is None:
            version = stripped[len("version: ") :].strip("'\"")
        elif name and stripped.startswith("sha256: ") and sha256 is None:
            sha256 = stripped[len("sha256: ") :].strip("'\"")
    flush()
    return packages


def test_lock_declares_schema_installer_and_conda_env():
    lock = _load_lock()
    assert lock["schema"] == "adm-deps-lock/2"
    assert lock["installer"] == "tools/setup_deps_env.sh"
    conda = lock["conda"]
    assert conda["env_name"] == "adm-deps"
    assert conda["platform"] == "linux-64"
    assert DOMESTIC_CONDA.match(conda["channel"]), conda["channel"]
    for key in ("environment", "lockfile"):
        assert (REPO_ROOT / conda[key]).is_file(), key
    assert SETUP_SCRIPT.is_file(), "installer 脚本必须存在"


def test_pin_entries_are_complete_and_tiered():
    pins = _load_lock()["pins"]
    assert pins, "锁文件必须给出 pin 表"
    for symbol, pin in pins.items():
        assert pin["tier"] in TIERS, symbol
        for field in ("package", "version"):
            assert pin[field], (symbol, field)
        if pin["tier"] == "abi":
            assert pin.get("abi_version") or pin.get("soname"), symbol
    # pin 档 = 版本强耦合的最小集合（D4）：只允许 libxc 与 msgpack。
    assert {s for s, p in pins.items() if p["tier"] == "pin"} == {"libxc", "msgpack_cxx"}
    assert pins["libxc"]["version"] == "7.2.1"
    assert pins["libxc"]["soname"] == "libxc.so.15"
    assert pins["libxc"]["version_assert"] == "7.2."
    assert pins["msgpack_cxx"]["version"] == "6.1.0"


def test_libxc_source_entry_is_authorized_and_pure_c():
    pins = _load_lock()["pins"]
    source = pins["libxc"]["source"]
    assert AUTHORIZED_LIBXC_SOURCE.match(source["url"]), source["url"]
    assert source["filename"] == "libxc-7.2.1.tar.gz", source["filename"]
    assert DIGEST.match(source["sha256"]), source["sha256"]
    assert source["size"] > 0
    build = source["build"]
    for flag in ("BUILD_SHARED_LIBS=ON", "ENABLE_PYTHON=OFF", "ENABLE_FORTRAN=OFF", "ENABLE_CUDA=OFF"):
        assert flag in build, flag
    # 7.x 已移除 ENABLE_XHOST（GB-P1 Q3.1）：构建参数里还留着 -DENABLE_XHOST 说明没跟上 7.x。
    assert "-DENABLE_XHOST" not in build, build
    assert "libxc.so.15" in source["installs"], source["installs"]


def test_lapack_is_provided_by_openblas():
    pins = _load_lock()["pins"]
    assert pins["openblas"]["provides_lapack"] is True
    assert pins["lapack"]["version"] == pins["openblas"]["version"], "LAPACK/OpenBLAS 版本必须同源"
    assert "openblas" in pins["lapack"]["package"], pins["lapack"]["package"]


def test_conda_pins_match_conda_lock():
    pins = _load_lock()["pins"]
    conda_packages = _conda_lock_packages()
    for symbol, pin in pins.items():
        if "source" in pin or symbol == "lapack":
            continue
        package = pin["package"]
        assert package in conda_packages, (symbol, package)
        assert conda_packages[package]["version"] == pin["version"], symbol
        assert DIGEST.match(conda_packages[package]["sha256"] or ""), symbol
        assert pin["build"], symbol


def test_conda_lock_urls_are_domestic():
    for line in CONDA_LOCK_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("url: "):
            url = stripped[len("url: ") :]
            assert DOMESTIC_CONDA.match(url.rsplit("/", 2)[0]), url


def test_python_section_keeps_single_authority():
    python = _load_lock()["python"]
    assert python["authoritative_env"] == "abk-py"
    assert python["gpu_track_env"] == "abk-gpu"
    assert (REPO_ROOT / python["spec"]).is_file(), python["spec"]
