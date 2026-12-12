"""deps 锁文件契约自测（ADR-0049 D1/D4/D9；任务卡 wave-12/23c 获取契约层）。

被测：``tools/deps-lock.json`` —— 依赖获取的唯一权威清单。断言锁文件**内部一致性**与
安装脚本依赖的字段契约（不联网、不读伪根、不构建）：

- schema / 基线发行版与架构固定，installer 指向本仓库脚本；
- 每个 active deb 条目带精确版本 + 64 位十六进制 SHA256 + 国内镜像 pool 路径 + 合法 tier；
- 镜像清单非空且全部是国内镜像（ADR-0006）；
- ``pins`` 表与对应 deb 条目版本一致（防两处漂移）；
- libxc 源码构建条目已留 schema 但尚未激活（wave-12/23d 才切）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parents[2] / "tools" / "deps-lock.json"
DOMESTIC_MIRROR = re.compile(
    r"^https://mirrors\.(?:ustc\.edu\.cn|tuna\.tsinghua\.edu\.cn|aliyun\.com)/ubuntu$"
)
DIGEST = re.compile(r"^[0-9a-f]{64}$")
TIERS = frozenset({"pin", "abi", "record", "tool", "transitive"})


def _load_lock():
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def _active_debs(lock):
    return {
        artifact["name"]: artifact
        for artifact in lock["artifacts"]
        if artifact["type"] == "deb" and artifact.get("active", True)
    }


def test_lock_declares_schema_and_baseline():
    lock = _load_lock()
    assert lock["schema"] == "adm-deps-lock/1"
    assert lock["installer"] == "tools/install_prefix_env.sh"
    assert lock["baseline"]["distro"] == "ubuntu"
    assert lock["baseline"]["release"] == "noble"
    assert lock["baseline"]["architecture"] == "amd64"


def test_mirrors_are_domestic_only():
    mirrors = _load_lock()["mirrors"]["preferred"]
    assert mirrors, "锁文件必须至少给出一个国内镜像"
    assert all(DOMESTIC_MIRROR.match(mirror) for mirror in mirrors), mirrors


def test_every_deb_entry_is_exact_and_verifiable():
    debs = _active_debs(_load_lock())
    assert debs, "锁文件必须包含 active deb 条目"
    for name, artifact in debs.items():
        assert artifact["version"], name
        assert DIGEST.match(artifact["sha256"]), name
        assert artifact["tier"] in TIERS, name
        assert artifact["kind"] in {"direct", "transitive"}, name
        assert artifact["filename"].endswith(".deb"), name
        assert artifact["pool_path"].startswith("pool/"), name
        assert artifact["pool_path"].endswith("/" + artifact["filename"]), name
        assert artifact["size"] > 0, name


def test_pin_table_matches_deb_entries():
    lock = _load_lock()
    debs = _active_debs(lock)
    for symbol, pin in lock["pins"].items():
        assert pin["tier"] in TIERS, symbol
        assert debs[pin["deb"]]["version"] == pin["version"], symbol


def test_pinned_dependencies_are_marked_pin():
    pins = _load_lock()["pins"]
    for symbol in ("libxc", "msgpack_cxx"):
        assert pins[symbol]["tier"] == "pin", symbol


def test_libxc_source_entry_is_reserved_not_active():
    lock = _load_lock()
    sources = {
        artifact["name"]: artifact
        for artifact in lock["artifacts"]
        if artifact["type"] == "source"
    }
    libxc = sources["libxc"]
    assert libxc["active"] is False
    assert "23d" in libxc["reserved_for"]
    assert "23d" in lock["pins"]["libxc"]["source_build"]
