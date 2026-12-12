"""wave-11/22b：mod 包 IO + 结构表 npy 序列化（纯 Python，不依赖 ``adm._core``）。

钉四件事：

1. **表 npy round-trip 数值逐位**（float64 / complex128 两种 dtype；dtype/shape/字节全等 +
   manifest ``sha256`` 指纹一致）。
2. **完整性门**：表文件被替换/损坏时 sha256 不符显式 ``ModFormatError``；缺包/缺表显式 error。
3. **包 IO 隔离**：默认根 = ``~/.adm/mods``（用户 home，不在仓库内）；测试写入 ``tmp_path``；
   mod 名拒绝路径越界。
4. **list 枚举**：有效 mod 回摘要，manifest 损坏的条目回显式 error（不静默跳过、不影响其余）。
另：表 dtype 不在 float64/complex128 时序列化显式拒绝（D3 载体契约）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adm.session._expression import OperatorExpression
from adm.session._mod import (
    MANIFEST_FILENAME,
    ModFormatError,
    list_mod_packages,
    mod_dir,
    mods_root,
    read_mod_package,
    table_fingerprint,
    write_mod_package,
)
from mod_cases import OUTPUT, build_expression, complex_table, float_table

REPO_ROOT = Path(__file__).resolve().parents[3]
MOD_NAME = "my-xc-corrections"


def test_npy_round_trip_is_bitwise(tmp_path: Path) -> None:
    expression = build_expression()
    manifest = write_mod_package(expression, name=MOD_NAME, root=tmp_path, provenance="unit-test")
    loaded, tables, directory = read_mod_package(MOD_NAME, root=tmp_path)

    assert directory == tmp_path / MOD_NAME
    assert loaded == manifest
    assert set(tables) == {"diag", "diag_c"}
    assert tables["diag"].dtype == np.float64
    assert tables["diag_c"].dtype == np.complex128
    assert tables["diag"].tobytes() == float_table().tobytes()
    assert tables["diag_c"].tobytes() == complex_table().tobytes()

    by_name = {ref["name"]: ref for ref in manifest["tables"]}
    for name, array in tables.items():
        assert by_name[name]["sha256"] == table_fingerprint(array)
        assert list(array.shape) == by_name[name]["shape"]
        assert (directory / by_name[name]["file"]).is_file()


def test_tampered_table_bytes_are_rejected(tmp_path: Path) -> None:
    write_mod_package(build_expression(), name=MOD_NAME, root=tmp_path)
    table_path = tmp_path / MOD_NAME / "tables" / "item-006.npy"
    array = np.load(table_path, allow_pickle=False)
    array[0] += 1.0
    np.save(table_path, array)
    with pytest.raises(ModFormatError, match="sha256"):
        read_mod_package(MOD_NAME, root=tmp_path)


def test_missing_package_and_manifest_are_explicit(tmp_path: Path) -> None:
    with pytest.raises(ModFormatError, match=MANIFEST_FILENAME):
        read_mod_package("does-not-exist", root=tmp_path)

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / MANIFEST_FILENAME).write_text('{"schema_version": 99}', encoding="utf-8")
    with pytest.raises(ModFormatError, match="自动迁移"):
        read_mod_package("broken", root=tmp_path)


def test_package_io_stays_out_of_repo(tmp_path: Path) -> None:
    root = mods_root()
    assert root == Path.home() / ".adm" / "mods"
    assert not root.is_relative_to(REPO_ROOT)
    assert mod_dir(MOD_NAME) == root / MOD_NAME

    write_mod_package(build_expression(), name=MOD_NAME, root=tmp_path)
    created = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    assert all(part.parts and part.parts[0] == MOD_NAME for part in created)
    assert not (REPO_ROOT / ".adm").exists()


@pytest.mark.parametrize("name", ["", "  ", ".", "..", "../evil", "a/b", "/abs", "a\\b"])
def test_invalid_mod_names_are_rejected(name: str) -> None:
    with pytest.raises(ModFormatError, match="非法 mod 名"):
        mod_dir(name, root=Path("/tmp"))


def test_list_reports_valid_and_broken_mods(tmp_path: Path) -> None:
    assert list_mod_packages(tmp_path) == []
    write_mod_package(build_expression(), name=MOD_NAME, root=tmp_path, provenance="unit-test")

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / MANIFEST_FILENAME).write_text('{"schema_version": 99}', encoding="utf-8")

    entries = {entry["name"]: entry for entry in list_mod_packages(tmp_path)}
    assert entries[MOD_NAME]["items"] == len(build_expression().describe()["items"])
    assert entries[MOD_NAME]["tables"] == 2
    assert entries[MOD_NAME]["provenance"] == "unit-test"
    assert "error" in entries["broken"]


def test_table_dtype_outside_persistent_contract_is_rejected(tmp_path: Path) -> None:
    expression = OperatorExpression()
    expression.add(
        "diag32",
        "custom",
        contract={"inputs": ["psi"], "structure": "g_diagonal", "output": dict(OUTPUT)},
        table=np.arange(4, dtype=np.float32),
    )
    with pytest.raises(ModFormatError, match="float64"):
        write_mod_package(expression, name="bad-dtype", root=tmp_path)
