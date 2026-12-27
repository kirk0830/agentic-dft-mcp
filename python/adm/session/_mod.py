"""admmod 数据层：mod 包格式 + manifest schema + 表达式/结构表序列化（ADR-0048 D3/D4/D6/D7）。

**一个 mod = 一个目录**（用户级 ``~/.adm/mods/<name>/``，不进仓库）：

    <mod>/
      manifest.json    schema_version + mod 元信息 + items 声明 + table 引用 + code 引用
      tables/*.npy     结构对角表数值（npy 是**持久载体**；bulk 句柄 session 级非持久，禁用）
      code/*.py        自定义项 client 侧 apply 代码（server 永不持有/执行，D4；本层不复制不执行）

**free function 纪律**（ADR-0009）：本模块只放数据序列化/包 IO 的 free function，
**不往 :class:`~adm.session._expression.OperatorExpression` 上堆方法**（ADR-0046 D2 的 class
例外仅限表达式语法对象本体）。表达式序列化复用只读 :meth:`OperatorExpression.describe` 的
现成 JSON 形；声明重建走 ``OperatorExpression.add`` 的同一语义，因而契约校验
（``parse_custom_contract``：``inputs∈CUSTOM_OPERANDS``、``output`` 与 ``Hψ`` 兼容、
``structure``/表声明）**原样复用**，不另造边界。

**纯 Python 声明层**（D7）：不 import ``adm._core``；manifest/表达式重建/表 npy 均可在无扩展
环境（CI python-pure）运行。表 push/act 的 backend 差异归 22c 三轨实现。

**版本**：``schema_version`` 固定 :data:`MOD_SCHEMA_VERSION`；不符显式
:class:`ModFormatError` 指路，**v1 不做自动迁移**（D6）。

**指纹**：表达式声明指纹 = 既有的
:func:`~adm.session._expression_custom.signature_of`（项名/kind/structure/inputs/output/表
shape+dtype），用于加载时校验声明保真；表数值指纹 = 数组字节的 sha256（跨会话逐位校验）。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ._expression import BUILTIN_KINDS, OperatorExpression
from ._expression_custom import CUSTOM_KIND, signature_of

__all__ = [
    "CODE_DIRNAME",
    "MANIFEST_FILENAME",
    "MOD_SCHEMA_VERSION",
    "ModFormatError",
    "TABLES_DIRNAME",
    "encode_table",
    "expression_to_manifest",
    "list_mod_packages",
    "mod_dir",
    "mods_root",
    "read_mod_package",
    "rebuild_expression",
    "table_fingerprint",
    "table_relative_path",
    "validate_manifest",
    "write_mod_package",
]

#: manifest 格式版本（D6：v1 只读当前版本，不自动迁移）。
MOD_SCHEMA_VERSION = 1
#: 目录内 manifest 文件名。
MANIFEST_FILENAME = "manifest.json"
#: 结构表子目录名（npy 持久载体）。
TABLES_DIRNAME = "tables"
#: 自定义项 client 代码子目录名（server 只记引用，不持有/执行）。
CODE_DIRNAME = "code"
#: 表 npy 允许的 dtype（D3：一维 float64/complex128）。
TABLE_DTYPES = ("float64", "complex128")

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ModFormatError(ValueError):
    """mod 包 / manifest 违约（版本不符、缺字段、指纹不匹配、路径越界、IO 失败）。

    ``code`` 供 MCP 层同构 error metadata（与 ``ContractViolation`` 并列；契约本身仍由
    ``_expression_custom`` 抛 ``contract_violation``，本类只管包格式/schema/完整性）。
    """

    code = "mod_format_error"


# --------------------------------------------------------------------------------------
# 路径与命名（用户 home 隔离，D2/D6）
# --------------------------------------------------------------------------------------


def mods_root() -> Path:
    """用户级 mod 根目录 ``~/.adm/mods``（只解析路径，不创建、不触仓库）。"""
    return Path.home() / ".adm" / "mods"


def mod_dir(name: str, root: Path | str | None = None) -> Path:
    """mod 名 → 包目录（``root`` 缺省 :func:`mods_root`；名字做防越界校验）。"""
    base = Path(root).expanduser() if root is not None else mods_root()
    return base / _mod_name(name)


def table_relative_path(order: int) -> str:
    """项序 → manifest 内的表相对路径（``tables/item-<order>.npy``；按序命名避免重名冲突）。"""
    return f"{TABLES_DIRNAME}/item-{int(order):03d}.npy"


def table_fingerprint(values: object) -> str:
    """表数值指纹：C 连续字节的 sha256（跨会话逐位完整性门）。"""
    array = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _mod_name(name: object) -> str:
    key = str(name).strip()
    if not key or key in {".", ".."} or not _SAFE_NAME.match(key):
        raise ModFormatError(
            f"非法 mod 名 {name!r}：只允许字母/数字开头、字符集 [A-Za-z0-9._-]"
            "（拒绝路径分隔符/空名/`.`/`..`，防越出 ~/.adm/mods）"
        )
    return key


def _inside(base: Path, relative: str) -> Path:
    """相对路径 → 解析后必须仍在 ``base`` 内（防 manifest 里 ``../`` 逃逸）。"""
    path = (base / relative).resolve()
    root = base.resolve()
    if path != root and root not in path.parents:
        raise ModFormatError(
            f"manifest 路径 {relative!r} 越出 mod 包 {base}：只允许包内相对路径"
        )
    return path


# --------------------------------------------------------------------------------------
# 序列化：表达式声明 → manifest（describe() 现成 JSON 形 + 表引用 + signature_of）
# --------------------------------------------------------------------------------------


def expression_to_manifest(
    expression: OperatorExpression,
    *,
    name: str,
    version: str = "0.1.0",
    provenance: str = "",
    created: str | None = None,
    code_refs: Sequence[Mapping[str, object]] = (),
) -> dict[str, Any]:
    """当前表达式 + 结构表声明 → manifest（**不写盘**；写盘见 :func:`write_mod_package`）。

    每项声明照 :meth:`OperatorExpression.describe` 的 JSON 形（name/kind/五要素/operands/
    act/structure），自定义项另带可重放的 ``contract``（``parse_custom_contract`` 的入参形；
    ``table`` 句柄是会话态，不进 manifest，改由顶层 ``tables`` 的文件引用承载）。
    """
    key = _mod_name(name)
    items, tables = _declarations_of(expression)
    if not items:
        raise ModFormatError(
            "空表达式不能存为 mod：一个 mod 至少要有一项算符声明（D3：项数 flexible，1 或多）"
        )
    signature = _jsonable(signature_of(expression.describe()["items"]))
    manifest = {
        "schema_version": MOD_SCHEMA_VERSION,
        "mod": {
            "name": key,
            "version": str(version),
            "provenance": str(provenance),
            "created": created or _timestamp(),
        },
        "items": items,
        "tables": tables,
        "code": [_code_ref(ref) for ref in code_refs],
        "expression_signature": signature,
    }
    return validate_manifest(manifest)


def _declarations_of(
    expression: OperatorExpression,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """表达式 → (items 声明, 表引用)；结构与表按项序一一对应。"""
    table_values = {str(record["name"]): array for record, array in expression.structured_entries()}
    items: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    for order, record in enumerate(expression.describe()["items"]):
        item = _item_to_json(record)
        contract = record.get("contract")
        if contract is not None:
            item["contract"] = _contract_to_json(contract, item)
        if item["name"] in table_values:
            array = encode_table(item["name"], table_values[item["name"]])
            tables.append(
                {
                    "name": item["name"],
                    "file": table_relative_path(order),
                    "shape": [int(size) for size in array.shape],
                    "dtype": array.dtype.name,
                    "sha256": table_fingerprint(array),
                }
            )
        items.append(item)
    return items, tables


def _item_to_json(record: Mapping[str, object]) -> dict[str, Any]:
    """单项契约记录 → JSON 声明（去掉 ``order`` 会话序与表数组，项序由列表顺序承载）。

    内置项带 ``strategy`` / ``canonical`` / ``strategies`` 词表（E2 声明维）；自定义项无 strategy 维。
    """
    item: dict[str, Any] = {
        "name": str(record["name"]),
        "kind": str(record["kind"]),
        "quantity": str(record["quantity"]),
        "symbol": str(record["symbol"]),
        "physical_description": str(record["physical_description"]),
        "units": str(record["units"]),
        "format": _jsonable(record["format"]),
        "operands": [str(operand) for operand in record["operands"]],
        "act": str(record["act"]),
        "structure": str(record.get("structure") or ""),
    }
    if "strategy" in record:
        item["strategy"] = str(record["strategy"])
        item["canonical"] = str(record["canonical"])
        item["strategies"] = [str(name) for name in record["strategies"]]  # type: ignore[union-attr]
    return item


def _contract_to_json(
    contract: Mapping[str, object], item: Mapping[str, object]
) -> dict[str, Any]:
    """项记录里的 ``contract`` → ``parse_custom_contract`` 可重放入参（丢弃会话级 table 句柄）。

    ``quantity`` / ``symbol`` / ``physical_description`` 在项记录顶层，``contract`` 里可能缺省；
    从项记录回填，保证重建后五要素 metadata **逐字一致**（缺省会按项名重新派生）。
    """
    output = contract.get("output")
    if not isinstance(output, Mapping):
        raise ModFormatError(f"项契约缺 output 声明：{dict(contract)!r}")
    declared: dict[str, Any] = {
        "inputs": [str(operand) for operand in contract.get("inputs", ())],
        "output": {key: _jsonable(output[key]) for key in ("shape", "dtype", "units", "layout")},
    }
    for key in ("structure", "quantity", "symbol", "physical_description"):
        value = contract.get(key)
        if value in (None, ""):
            value = item.get(key)
        if value not in (None, ""):
            declared[key] = _jsonable(value)
    return declared


def _code_ref(ref: Mapping[str, object]) -> dict[str, Any]:
    """code 引用条目（只存路径 + 契约 + provenance；本层不复制、不执行代码，D4）。"""
    if not isinstance(ref, Mapping):
        raise ModFormatError(f"code 引用必须是对象：{ref!r}")
    file = str(ref.get("file") or "").strip()
    parts = Path(file).parts
    if not file or Path(file).is_absolute() or ".." in parts:
        raise ModFormatError(
            f"code 引用 file={file!r} 必须是 mod 包内相对路径（如 {CODE_DIRNAME}/x.py）；"
            "server 只记引用，不复制/不执行代码"
        )
    contract = ref.get("contract")
    return {
        "file": file,
        "contract": _jsonable(contract) if isinstance(contract, Mapping) else {},
        "provenance": str(ref.get("provenance") or ""),
    }


def _jsonable(value: object) -> Any:
    """numpy 标量/元组 → JSON 可写形（表数组本体不进 manifest，只进 npy 与指纹）。"""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------
# 结构表 npy 序列化（一维 float64/complex128）
# --------------------------------------------------------------------------------------


def encode_table(name: str, values: object) -> np.ndarray:
    """表 → 可持久 ndarray（校验一维非空 + dtype ∈ :data:`TABLE_DTYPES`，不静默转换）。"""
    array = np.asarray(values)
    if array.ndim != 1 or int(array.size) < 1:
        raise ModFormatError(
            f"mod 表 {name!r} 必须是一维非空数组（table(G) 长度 = ng_w(ik)），"
            f"收到 shape={tuple(array.shape)}"
        )
    if array.dtype.name not in TABLE_DTYPES:
        raise ModFormatError(
            f"mod 表 {name!r} 的 dtype={array.dtype.name!r} 不在 {TABLE_DTYPES}："
            "npy 持久载体只收 float64（对角算符）/ complex128"
        )
    return np.ascontiguousarray(array)


# --------------------------------------------------------------------------------------
# manifest 校验（schema_version / 字段 / 表引用 / code 引用；契约由重建时复用校验）
# --------------------------------------------------------------------------------------


def validate_manifest(manifest: object) -> dict[str, Any]:
    """manifest schema 校验；返回其 dict 视图。违约一律 :class:`ModFormatError`。"""
    if not isinstance(manifest, Mapping):
        raise ModFormatError("manifest 必须是 JSON 对象")
    version = manifest.get("schema_version")
    if version != MOD_SCHEMA_VERSION:
        raise ModFormatError(
            f"manifest schema_version={version!r} 与运行时 {MOD_SCHEMA_VERSION} 不符："
            "v1 只读当前版本、不做自动迁移（ADR-0048 D6）；请用生成该 mod 的版本加载或重存"
        )
    _validate_mod_meta(manifest.get("mod"))
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise ModFormatError("manifest.items 必须是非空列表（mod 至少要有一项算符声明）")
    structured = _validate_items(items)
    _validate_tables(manifest.get("tables"), structured)
    _validate_code(manifest.get("code"))
    if not isinstance(manifest.get("expression_signature"), list):
        raise ModFormatError("manifest.expression_signature 缺失或不是列表（声明保真指纹）")
    return dict(manifest)


def _validate_mod_meta(meta: object) -> None:
    if not isinstance(meta, Mapping):
        raise ModFormatError("manifest.mod 必须是对象（name/version/provenance/created）")
    _mod_name(meta.get("name"))
    for key in ("version", "provenance", "created"):
        if not isinstance(meta.get(key), str):
            raise ModFormatError(f"manifest.mod.{key} 必须是字符串")


def _validate_items(items: list) -> set[str]:
    """校验项声明；返回声明了 ``structure`` 的项名集合（须有对应表引用）。"""
    names: set[str] = set()
    structured: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ModFormatError(f"manifest.items[{index}] 必须是对象")
        name = str(item.get("name") or "").strip()
        kind = str(item.get("kind") or "").strip()
        if not name:
            raise ModFormatError(f"manifest.items[{index}] 缺 name")
        if name in names:
            raise ModFormatError(f"manifest 项名 {name!r} 重复（表达式项名唯一）")
        if kind != CUSTOM_KIND and kind not in BUILTIN_KINDS:
            raise ModFormatError(
                f"manifest 项 {name!r} 的 kind={kind!r} 未知："
                f"内置 {', '.join(BUILTIN_KINDS)} 或 {CUSTOM_KIND!r}"
            )
        names.add(name)
        if kind == CUSTOM_KIND:
            contract = item.get("contract")
            if not isinstance(contract, Mapping):
                raise ModFormatError(
                    f"manifest 自定义项 {name!r} 缺 contract 声明（inputs/output；重建时复用 "
                    "parse_custom_contract 校验）"
                )
        if str(item.get("structure") or ""):
            structured.add(name)
    return structured


def _validate_tables(tables: object, structured: set[str]) -> None:
    if not isinstance(tables, list):
        raise ModFormatError("manifest.tables 必须是列表")
    refs: set[str] = set()
    for index, ref in enumerate(tables):
        if not isinstance(ref, Mapping):
            raise ModFormatError(f"manifest.tables[{index}] 必须是对象")
        name = str(ref.get("name") or "")
        file = str(ref.get("file") or "")
        dtype = str(ref.get("dtype") or "")
        shape = ref.get("shape")
        if name not in structured:
            raise ModFormatError(
                f"manifest.tables[{index}] 指向非结构项 {name!r}（只有 structure 项持有表）"
            )
        if name in refs:
            raise ModFormatError(f"manifest 表引用 {name!r} 重复")
        if (
            not file.startswith(f"{TABLES_DIRNAME}/")
            or not file.endswith(".npy")
            or Path(file).is_absolute()
            or ".." in Path(file).parts
        ):
            raise ModFormatError(
                f"manifest 表 {name!r} 的 file={file!r} 必须是 {TABLES_DIRNAME}/*.npy 相对路径"
            )
        if dtype not in TABLE_DTYPES:
            raise ModFormatError(f"manifest 表 {name!r} 的 dtype={dtype!r} 不在 {TABLE_DTYPES}")
        if (
            not isinstance(shape, list)
            or len(shape) != 1
            or not all(isinstance(size, int) and size > 0 for size in shape)
        ):
            raise ModFormatError(f"manifest 表 {name!r} 的 shape 必须是单元素正整数列表")
        if not _SHA256.match(str(ref.get("sha256") or "")):
            raise ModFormatError(f"manifest 表 {name!r} 的 sha256 必须是 64 位小写十六进制")
        refs.add(name)
    missing = structured - refs
    if missing:
        raise ModFormatError(
            f"结构项缺表引用：{', '.join(sorted(missing))}（npy 是结构表持久载体）"
        )


def _validate_code(code: object) -> None:
    if not isinstance(code, list):
        raise ModFormatError("manifest.code 必须是列表")
    for index, ref in enumerate(code):
        if not isinstance(ref, Mapping) or not str(ref.get("file") or ""):
            raise ModFormatError(f"manifest.code[{index}] 必须是带 file 的对象")


# --------------------------------------------------------------------------------------
# 重建：manifest + 表数组 → OperatorExpression（add + contract 同语义，契约校验复用）
# --------------------------------------------------------------------------------------


def rebuild_expression(
    manifest: object,
    tables: Mapping[str, np.ndarray],
) -> OperatorExpression:
    """manifest + 表数组 → 表达式（逐项 ``add``；自定义项契约经 ``parse_custom_contract`` 校验）。

    重建后**逐字比对**声明与表引用、重算 ``signature_of`` 指纹：manifest 被手改/漂移即显式
    :class:`ModFormatError`，不静默接受与声明不符的 mod。
    """
    manifest = validate_manifest(manifest)
    expression = OperatorExpression(items=[])
    for item in manifest["items"]:
        name = str(item["name"])
        kind = str(item["kind"])
        if kind != CUSTOM_KIND:
            expression.add(name, kind, strategy=item.get("strategy"))
            continue
        contract = dict(item["contract"])
        if str(item.get("structure") or ""):
            array = tables.get(name)
            if array is None:
                raise ModFormatError(f"结构项 {name!r} 缺表数组（manifest 有引用、包内未读到）")
            expression.add(name, kind, contract=contract, table=array)
        else:
            expression.add(name, kind, contract=contract)
    _verify_declaration(manifest, expression)
    return expression


def _verify_declaration(manifest: Mapping[str, Any], expression: OperatorExpression) -> None:
    items, tables = _declarations_of(expression)
    if items != manifest["items"]:
        raise ModFormatError(
            "重建后的项声明与 manifest 不一致（manifest 被手改或与当前表达式词汇不符）："
            "拒绝静默加载，请用 save 重新导出 mod"
        )
    if tables != manifest["tables"]:
        raise ModFormatError(
            "重建后的结构表引用（shape/dtype/sha256）与 manifest 不一致："
            "manifest 手改或表文件被替换"
        )
    signature = _jsonable(signature_of(expression.describe()["items"]))
    if signature != manifest.get("expression_signature"):
        raise ModFormatError("重建后的表达式指纹与 manifest.expression_signature 不一致")


# --------------------------------------------------------------------------------------
# mod 包 IO（~/.adm/mods/<name>/；隔离用户 home，不污染仓库）
# --------------------------------------------------------------------------------------


def write_mod_package(
    expression: OperatorExpression,
    *,
    name: str,
    root: Path | str | None = None,
    version: str = "0.1.0",
    provenance: str = "",
    created: str | None = None,
    code_refs: Sequence[Mapping[str, object]] = (),
) -> dict[str, Any]:
    """表达式 + 结构表 → mod 包（``manifest.json`` + ``tables/*.npy``）；返回 manifest。

    ``code_refs`` 只写进 manifest 的 code 引用（file/contract/provenance），**不复制代码文件**
    （复制归 22c save_mod，守 D4 server 不持有/不执行代码）。
    """
    directory = mod_dir(name, root)
    manifest = expression_to_manifest(
        expression,
        name=name,
        version=version,
        provenance=provenance,
        created=created,
        code_refs=code_refs,
    )
    arrays = {str(record["name"]): array for record, array in expression.structured_entries()}
    _write_package(directory, manifest, arrays)
    return manifest


def _write_package(
    directory: Path, manifest: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / TABLES_DIRNAME).mkdir(exist_ok=True)
        for ref in manifest["tables"]:
            name = str(ref["name"])
            array = arrays.get(name)
            if array is None:
                raise ModFormatError(f"结构项 {name!r} 缺表数组（无法写 npy 载体）")
            np.save(_inside(directory, str(ref["file"])), encode_table(name, array))
        manifest_path = directory / MANIFEST_FILENAME
        text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False)
        manifest_path.write_text(text + "\n", encoding="utf-8")
    except OSError as error:
        raise ModFormatError(f"写 mod 包 {directory} 失败：{error}") from error


def read_mod_package(
    name: str, root: Path | str | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray], Path]:
    """读 mod 包 → (manifest, 表数组映射, 包目录)；schema/表指纹不符显式 error。"""
    directory = mod_dir(name, root)
    manifest = _read_manifest(directory)
    tables: dict[str, np.ndarray] = {}
    for ref in manifest["tables"]:
        table_path = _inside(directory, str(ref["file"]))
        if not table_path.is_file():
            raise ModFormatError(
                f"mod {directory.name!r} 缺表文件 {ref['file']}（npy 是结构表持久载体）"
            )
        try:
            array = np.load(table_path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ModFormatError(f"读表 {table_path} 失败：{error}") from error
        _check_table(ref, array)
        tables[str(ref["name"])] = array
    return manifest, tables, directory


def _read_manifest(directory: Path) -> dict[str, Any]:
    manifest_path = directory / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ModFormatError(
            f"{directory} 不是 mod 包：缺 {MANIFEST_FILENAME}（目录不存在或未 save）"
        )
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModFormatError(f"读 {manifest_path} 失败：{error}") from error
    return validate_manifest(data)


def _check_table(ref: Mapping[str, Any], array: object) -> None:
    name = ref["name"]
    if not isinstance(array, np.ndarray) or array.ndim != 1:
        raise ModFormatError(f"表 {name!r} 必须是 npy 一维数组")
    if array.dtype.name != ref["dtype"]:
        raise ModFormatError(
            f"表 {name!r} dtype={array.dtype.name!r} 与 manifest {ref['dtype']!r} 不符"
        )
    if [int(size) for size in array.shape] != [int(size) for size in ref["shape"]]:
        raise ModFormatError(
            f"表 {name!r} shape={list(array.shape)} 与 manifest {ref['shape']} 不符"
        )
    if table_fingerprint(array) != ref["sha256"]:
        raise ModFormatError(
            f"表 {name!r} 的 sha256 与 manifest 不符：表文件被替换/损坏（逐位完整性门）"
        )


def list_mod_packages(root: Path | str | None = None) -> list[dict[str, Any]]:
    """列可用 mod 包摘要（name/version/provenance/项数/表数/code 数）。

    单个 mod 的 manifest 损坏不影响其余项：该条回 ``{"name": <目录名>, "error": <原因>}``
    （显式错误，不静默跳过；list 只是枚举，不加载表/不重建表达式）。
    """
    base = Path(root).expanduser() if root is not None else mods_root()
    if not base.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir() or not (child / MANIFEST_FILENAME).is_file():
            continue
        try:
            manifest = _read_manifest(child)
        except ModFormatError as error:
            entries.append({"name": child.name, "error": str(error)})
            continue
        meta = manifest["mod"]
        entries.append(
            {
                "name": str(meta["name"]),
                "version": str(meta["version"]),
                "provenance": str(meta["provenance"]),
                "items": len(manifest["items"]),
                "tables": len(manifest["tables"]),
                "code": len(manifest["code"]),
            }
        )
    return entries
