"""MCP tool 族：admmod 持久化（3 个）——``save_mod`` / ``load_mod`` / ``list_mods``。

RSI 固化累积环的 persist/reload 两段（ADR-0048 D5/D8）：measure → modify → validate →
**persist** → **reload** → measure。三个 tool 都是**薄包装**（ADR-0042 D2）：包格式、manifest
schema、表 npy 序列化与校验全在 :mod:`adm.session._mod`（22b 数据层），本文件只做入参数解析、
mod 目录文件管理（code 复制）与 metadata 打包。

三条硬口径：

1. **server 不执行 mod 代码**（ADR-0048 D4）：``save_mod`` 只把 client 给的代码文件**复制**进
   ``<mod>/code/``（Q2 自包含裁决：文件管理非执行）；``load_mod`` 把 code 引用**回给** client
   重挂（重挂机制是后续卡），从不读取/导入/求值。
2. **契约校验复用 22b**（D6）：``load_mod`` 先 ``read_mod_package``（schema_version/表指纹）再
   ``rebuild_expression``（声明逐字比对 + ``parse_custom_contract`` 契约），全部通过后才动
   session 表达式；违约由 :class:`adm.session._mod.ModFormatError` /
   :class:`adm.session._expression_custom.ContractViolation` 自带 ``code``，``wired`` 边界翻成
   同构 error metadata。
3. **三轨同形**（D7）：表达式重建在 Python 抽象层（``edit_operator_expression`` 同一语义），
   表数组直接驻留 ``OperatorExpression._tables``（threads pybind11 / mpi RPC / gpu cupy 各轨的
   act 自己取用），mod 层不碰绑定差异；声明层不 import ``adm._core``。
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from adm.session import _mod
from adm.session._expression_custom import CUSTOM_KIND
from adm.session._mod import CODE_DIRNAME, ModFormatError

from ._registry import default_registry
from ._wiring import global_meta, tool_meta, wired

__all__ = ["list_mods", "load_mod", "save_mod"]


def _root_of(root: object) -> str | None:
    """tool 入参的 mod 根目录（缺省/空串 = ``~/.adm/mods``）。"""
    if root is None or str(root).strip() == "":
        return None
    return str(root)


def _stage_code_refs(
    directory: Path, code_refs: Sequence[Mapping[str, object]] | None
) -> list[dict[str, object]]:
    """client 代码引用 → 复制进 ``<mod>/code/`` 并返回 manifest 形引用（**不读不执行代码**）。

    每个引用至少给 ``path``（client 侧代码文件路径）；``contract`` / ``provenance`` 原样记进
    manifest。目标名取源文件 basename（同 mod 内重名即显式报错，不静默改名）。
    """
    if code_refs in (None, (), []):
        return []
    if isinstance(code_refs, Mapping) or isinstance(code_refs, (str, bytes)):
        raise ModFormatError(
            "code_refs 必须是引用列表（每项 {path, contract?, provenance?}）："
            "单个引用也要包成单元素列表"
        )
    staged: list[dict[str, object]] = []
    used: set[str] = set()
    for index, ref in enumerate(code_refs):
        if not isinstance(ref, Mapping):
            raise ModFormatError(f"code_refs[{index}] 必须是对象（path/contract/provenance）")
        source = str(ref.get("path") or ref.get("file") or "").strip()
        if not source:
            raise ModFormatError(
                f"code_refs[{index}] 缺 path（client 侧代码文件路径，如 ~/harness/my_xc.py）"
            )
        origin = Path(source).expanduser()
        if not origin.is_file():
            raise ModFormatError(
                f"code_refs[{index}].path={source!r} 不存在或不是文件：code 引用只复制文件进 "
                f"{CODE_DIRNAME}/（server 不执行）"
            )
        target = f"{CODE_DIRNAME}/{origin.name}"
        if target in used:
            raise ModFormatError(
                f"code 引用目标名重复：{target!r}（同一 mod 的 code/ 需要唯一文件名，"
                "请重命名再存）"
            )
        used.add(target)
        code_dir = directory / CODE_DIRNAME
        try:
            code_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, directory / target)
        except OSError as error:
            raise ModFormatError(f"复制 code 文件 {origin} → {directory / target} 失败：{error}") from error
        contract = ref.get("contract")
        staged.append(
            {
                "file": target,
                "contract": dict(contract) if isinstance(contract, Mapping) else {},
                "provenance": str(ref.get("provenance") or ""),
                "source": str(origin.resolve()),
            }
        )
    return staged


def _items_by_name(view: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    items = view.get("items") or []
    return {str(item["name"]): item for item in items}  # type: ignore[index]


#: ``load_mod`` 的两种加载语义（D3 裁决：RSI 自由选粒度）。
MODES = ("replace", "append")


def _mode_of(mode: object) -> str:
    """``mode`` 入参 → 规范小写值；缺省 = ``replace``，越界即显式报错。"""
    resolved = str("replace" if mode is None else mode).strip().lower()
    if resolved not in MODES:
        raise ValueError(
            f"load_mod 的 mode={mode!r} 非法：只支持 'replace'（缺省；把当前表达式整体换成该 mod 的"
            "项集，全量快照语义）或 'append'（把 mod 的项并进当前表达式，按名去重幂等）"
        )
    return resolved


def _add_item(
    session: object,
    item: Mapping[str, object],
    tables: Mapping[str, object],
) -> dict[str, object]:
    """单项 add（``edit_operator_expression`` 同语义；表经 ``table`` 驻留表达式槽）。"""
    kind = str(item["kind"])
    contract = dict(item["contract"]) if kind == CUSTOM_KIND else None  # type: ignore[arg-type]
    table = (
        tables.get(str(item["name"]))
        if kind == CUSTOM_KIND and str(item.get("structure") or "")
        else None
    )
    strategy = None if kind == CUSTOM_KIND else item.get("strategy")
    return session.edit_operator_expression(  # type: ignore[attr-defined]
        "add", name=str(item["name"]), kind=kind, contract=contract, table=table,
        strategy=strategy,
    )


def _replace_expression(
    session: object,
    manifest: Mapping[str, object],
    tables: Mapping[str, object],
) -> tuple[dict[str, object], int, int]:
    """``mode='replace'``：reset + 逐项 add，再删去不在 mod 里的项（全量快照语义）。"""
    view = session.edit_operator_expression("reset")  # type: ignore[attr-defined]
    wanted = [dict(item) for item in manifest["items"]]  # type: ignore[index]
    keep = {str(item["name"]) for item in wanted}
    for item in wanted:
        name = str(item["name"])
        kind = str(item["kind"])
        existing = _items_by_name(view).get(name)
        if existing is not None:
            if (
                str(existing["kind"]) == kind
                and kind != CUSTOM_KIND
                and str(existing.get("strategy") or "") == str(item.get("strategy") or "")
            ):
                continue  # reset 已给出同一内置声明（项名+kind+strategy 相同即逐字相同）
            view = session.edit_operator_expression("remove", name=name)  # type: ignore[attr-defined]
        view = _add_item(session, item, tables)
    for name in [name for name in _items_by_name(view) if name not in keep]:
        view = session.edit_operator_expression("remove", name=name)  # type: ignore[attr-defined]
    return view, len(wanted), 0


def _append_expression(
    session: object,
    manifest: Mapping[str, object],
    tables: Mapping[str, object],
) -> tuple[dict[str, object], int, int]:
    """``mode='append'``：把 mod 的项并进**当前**表达式（不 reset、不删项，按名去重幂等）。

    去重口径：当前表达式已有 ``name``+``kind`` 相同的项 ⇒ 跳过（重复 load 项数不变）；同名但
    kind 不同 ⇒ 显式报错（append 不覆盖已有项，请先 remove 或改用 ``mode='replace'``）。
    冲突在任何 add 之前一次扫出，故失败时当前表达式不动。
    """
    view = session.expression_view()  # type: ignore[attr-defined]
    existing = _items_by_name(view)
    conflicts = [
        f"{name}（当前 {str(existing[name]['kind'])} / mod {str(item['kind'])}）"
        for item in manifest["items"]  # type: ignore[index]
        for name in (str(item["name"]),)
        if name in existing and str(existing[name]["kind"]) != str(item["kind"])
    ]
    if conflicts:
        raise ValueError(
            "append 冲突：当前表达式已有同名项但 kind 不同——" + "；".join(conflicts)
            + "。append 只并新项、不覆盖已有项：请先 op='remove' 该名，或改用 mode='replace'"
        )
    added = skipped = 0
    for item in manifest["items"]:  # type: ignore[index]
        name = str(item["name"])
        if name in existing:
            skipped += 1
            continue
        view = _add_item(session, item, tables)
        existing = _items_by_name(view)
        added += 1
    return view, added, skipped


def _apply_expression(
    session: object,
    manifest: Mapping[str, object],
    tables: Mapping[str, object],
    mode: str = "replace",
) -> tuple[dict[str, object], int, int]:
    """manifest 声明 → session 表达式（``edit_operator_expression`` 同语义逐项重建）。

    先 ``rebuild_expression`` 做一次**全量**校验（manifest schema / 契约 / 声明与表指纹），
    通过后才动 session——校验失败时 session 表达式原地不动。表数组经 ``table`` 入参驻留
    ``OperatorExpression._tables``（各轨 act 自取，mod 不碰绑定差异）。``mode='append'`` 只并
    新项进当前表达式（不 reset、不删项），``'replace'`` 才整体替换。返回
    ``(视图, 新增项数, 跳过项数)``。
    """
    _mod.rebuild_expression(manifest, tables)  # 契约/指纹全验（不触 session，不执行代码）
    if mode == "append":
        return _append_expression(session, manifest, tables)
    return _replace_expression(session, manifest, tables)


@wired
def save_mod(
    session_id: str,
    name: str,
    code_refs: list[dict] | None = None,
    version: str = "0.1.0",
    provenance: str = "",
    root: str | None = None,
) -> dict:
    """把**当前会话的算符表达式声明 + 结构对角表**导出成一个 mod 包（ADR-0048 D3/D5，RSI persist 段）。

    包格式（``<root>/<name>/``，缺省 root = ``~/.adm/mods``，用户级不进仓库）::

        manifest.json    schema_version + mod 元信息 + items 声明 + table 引用 + code 引用
        tables/*.npy     结构对角表数值（一维 float64/complex128；npy 是持久载体）
        code/*.py        自定义项的 client 代码副本（自包含；server 永不执行，D4）

    ``name`` 是 mod 名（``[A-Za-z0-9._-]``，字母/数字开头）；同目录重名 = 覆盖式重存（v1 语义）。
    ``code_refs`` 是 client 代码引用列表，每项 ``{path, contract?, provenance?}``：``path`` 指向
    client 侧代码文件，**复制**进 ``<mod>/code/<basename>``（Q2 自包含）；``contract`` /
    ``provenance`` 原样记进 manifest 供 ``load_mod`` 回给 client 重挂。没有自定义代码时省略。

    存什么：表达式的**项声明**（项名/kind/五要素/操作数/act/结构声明）与结构项的表数值；
    **不存**驻留场、不存 bulk 句柄（会话级非持久）。项数与内容组织是 RSI 写作自由（D3）——
    一个 mod 可以只装一项，也可以是一个主题算符集合。

    返回 ``data``：``name`` / ``directory`` / ``mod`` 元信息 / ``items`` 项名 / ``tables``
    表引用（file/shape/dtype/sha256）/ ``code`` 副本 / ``expression_signature`` 保真指纹。
    """
    session = default_registry().get(session_id)
    expression = getattr(getattr(session, "_impl", session), "_expression")
    directory = _mod.mod_dir(name, _root_of(root))
    staged = _stage_code_refs(directory, code_refs)
    manifest = _mod.write_mod_package(
        expression,
        name=name,
        root=_root_of(root),
        version=str(version),
        provenance=str(provenance),
        code_refs=staged,
    )
    view = session.expression_view()
    values = {
        "name": manifest["mod"]["name"],
        "directory": str(directory),
        "schema_version": manifest["schema_version"],
        "mod": manifest["mod"],
        "items": [str(item["name"]) for item in manifest["items"]],
        "tables": [
            {
                "name": str(ref["name"]),
                "file": str(ref["file"]),
                "shape": list(ref["shape"]),
                "dtype": str(ref["dtype"]),
                "sha256": str(ref["sha256"]),
            }
            for ref in manifest["tables"]
        ],
        "code": [
            {"file": str(ref["file"]), "source": str(ref.get("source") or "")} for ref in staged
        ],
        "expression_signature": manifest["expression_signature"],
    }
    return tool_meta(
        "save_mod",
        save_mod,
        session,
        session_id,
        quantity="mod_package",
        units="",
        values=values,
        actions=("load_mod", "edit_operator_expression"),
        diagnostics={
            "expression_is_default": bool(view["is_default"]),
            "act_path": str(view["act_path"]),
            "code_copied": len(staged),
            "code_executed": False,
        },
    )


@wired
def load_mod(
    session_id: str, name: str, mode: str = "replace", root: str | None = None
) -> dict:
    """读一个 mod 包，**重建当前会话的算符表达式 + 结构表**，并把 code 引用回给 client（ADR-0048 D5）。

    语义：``read_mod_package``（schema_version 不符 / 表 shape·dtype·sha256 不符即显式 error）→
    ``rebuild_expression``（声明逐字比对 + ``parse_custom_contract`` 契约校验）→ 通过后按 ``mode``
    作用到当前会话表达式（``edit_operator_expression`` 的 add/remove 同一语义），结构表数组驻留
    会话表达式槽（threads/mpi/gpu 三轨同形：各轨 act 自己取表）。

    ``mode``（两种加载语义，粒度是 RSI 的写作自由）：

    - ``"replace"``（**缺省**）：当前表达式**整体换成**该 mod 的项集（reset 后逐项 add，再删去
      mod 里没有的项）——适合"全量快照"式 mod。
    - ``"append"``：把 mod 的项**并进当前表达式**（不 reset、不删任何现有项），已有的
      ``name``+``kind`` 相同项**按名去重跳过**（重复 load 项数不变，幂等组合）；同名但 kind
      不同即显式报错（append 不覆盖，请先 remove 或改 replace）。适合"主题子集"式 mod：
      当前工作表达式 + mod 的一组补充算符，组合出新表达式。

    契约违约（未知操作数 / output 与 Hψ 不兼容 / 表长度不符）一律同构 error metadata
    （``error.code = "contract_violation"``；包格式/schema 违约是 ``"mod_format_error"``；
    非法 ``mode`` 是 ``"primitive_error"``）——**校验失败不改动**当前表达式（append 的同名冲突
    也在任何 add 之前一次扫出）。

    **server 不执行 mod 代码**（D4）：``data.code_refs`` 只回 ``{file, path, contract,
    provenance, executed: false}``，代码文件在 client 侧由 client 自己重挂（两轮环注册）。
    """
    mode = _mode_of(mode)
    session = default_registry().get(session_id)
    manifest, tables, directory = _mod.read_mod_package(name, _root_of(root))
    view, added, skipped = _apply_expression(session, manifest, tables, mode)
    code_refs = [
        {
            "file": str(ref["file"]),
            "path": str(_mod._inside(directory, str(ref["file"]))),
            "contract": ref["contract"],
            "provenance": str(ref.get("provenance") or ""),
            "executed": False,
        }
        for ref in manifest["code"]
    ]
    values = {
        "mode": mode,
        "mod": manifest["mod"],
        "directory": str(directory),
        "items": [str(item["name"]) for item in manifest["items"]],
        "tables": [
            {
                "name": str(ref["name"]),
                "file": str(ref["file"]),
                "shape": list(ref["shape"]),
                "dtype": str(ref["dtype"]),
                "sha256": str(ref["sha256"]),
            }
            for ref in manifest["tables"]
        ],
        "code_refs": code_refs,
        "expression": view,
    }
    return tool_meta(
        "load_mod",
        load_mod,
        session,
        session_id,
        quantity="mod_package",
        units="",
        values=values,
        actions=("edit_operator_expression", "hpsi", "session_status"),
        diagnostics={
            "mode": mode,
            "items_added": added,
            "items_skipped": skipped,
            "expression_is_default": bool(view["is_default"]),
            "act_path": str(view["act_path"]),
            "tables_restored": len(tables),
            "code_refs": len(code_refs),
            "code_executed": False,
        },
    )


@wired
def list_mods(root: str | None = None) -> dict:
    """列出可用 mod 包摘要（``name`` / ``version`` / ``provenance`` / 项数 / 表数 / code 数）。

    只枚举 ``<root>/<name>/manifest.json``（缺省 root = ``~/.adm/mods``），**不加载表、不重建
    表达式、不执行代码**。单个 mod 的 manifest 损坏不连坐：该条回 ``{"name": <目录名>,
    "error": <原因>}``（显式报错，不静默跳过）。
    """
    resolved = _root_of(root)
    entries = _mod.list_mod_packages(resolved)
    values = {
        "root": str(_mod.mods_root() if resolved is None else Path(resolved).expanduser()),
        "mods": entries,
        "count": len(entries),
    }
    return global_meta(
        "list_mods",
        list_mods,
        quantity="mod_packages",
        units="",
        values=values,
        actions=("load_mod", "save_mod"),
    )
