"""client 侧 mod 代码重挂：``mod/code/*.py`` → 贡献 callable → 两轮环贡献（ADR-0048 D4/D5；wave-11/22d）。

**代码永不进 server**（ADR-0048 D4 / ADR-0046 D4）：``load_mod`` 只回 code 引用
（``file`` / ``path`` / ``contract`` / ``provenance``，``executed=False``）；本模块在 **client
进程**把那些文件当 Python 模块加载、抽出贡献 callable、按契约校验，再给 agent 一个
"phase 1 的 awaiting 块 → ``custom_contribution`` 入参"的换算助手。server 侧**零改动**：
两轮协议（wave-9/20c）本来就是既有面——phase 1 导出操作数、phase 2 收贡献，本模块只补 client
这一半（零新 wire op / 零 C++ / 零 tool 面变化）。

**三步编排（本模块不替你发 MCP 调用——F-ORCH：agent 即引擎）**::

    refs = load_mod(...)["data"]["code_refs"]          # server 只回引用，不执行代码
    registry = load_code_refs(refs)                    # 本模块：加载 + 契约校验（client 进程）
    awaiting = hpsi(session_id=..., ik=ik)             # phase 1（agent 自己调）
    contributions = compute_contributions(            # 本模块：用注册的 callable 算贡献
        registry, awaiting["diagnostics"]["custom_act"]
    )
    hpsi(                                              # phase 2（agent 自己交，可换载荷形态）
        session_id=..., ik=ik,
        custom_contribution=contribution_payload(contributions, transport="shm"),
    )

**代码暴露约定**（接口契约固定；callable 内部怎么算是 RSI 自由，插件 API 类比）：每个
``code/*.py`` 文件实现**一个**表达式项，暴露两个模块级名字——

- ``TERM: str``：该代码对应的表达式项名（``edit_operator_expression`` 里那个 ``name``；
  一个文件一项，多项 mod 就给多个 code 文件）；
- ``contribute(operands: Mapping[str, np.ndarray]) -> np.ndarray``：贡献 callable
  （loader 校验它能只用一个位置参数调用）。
  ``operands`` 的键 = 契约 ``inputs`` 声明且 phase 1 导出的操作数名，值是**本进程自持**的
  numpy 副本（``psi`` = ``(nband, ng_w(ik))`` complex128，其余按
  ``adm.session._expression_custom.CUSTOM_OPERANDS`` 的 shape/dtype）；返回值必须是
  ``(nband, ng_w(ik))`` 的 **complex128** ndarray（与 ``hpsi`` 输出同布局——贡献直接累加进
  Hψ，server 侧**不静默转换** dtype）。

其余模块级名字（辅助函数/常量/import）随意，加载器只读 ``TERM`` 与 ``contribute``。

**加载 = 执行**：代码以 client 进程权限运行（与 agent 自己写代码同级信任，不需沙箱）；
server 永远看不到这份代码（D4，沙箱后置另议）。

**错误同构**（client 侧就地报错，不污染 session 表达式/pending）：文件缺失/不能 import 是
:class:`adm.session._mod.ModFormatError`（``code="mod_format_error"``，``mod`` 包/代码文件完整性），
约定缺失/契约漂移/输出 dtype·shape 违约是
:class:`adm.session._expression_custom.ContractViolation`（``code="contract_violation"``，与
server 注册/act 边界同一组 code）。两类都在动 ``hpsi`` 之前抛出，表达式与 pending 原样保留。
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from adm import bulk_transport

from ._expression_custom import (
    AWAITING,
    CUSTOM_OUTPUT_DTYPE,
    ContractViolation,
    parse_custom_contract,
)
from ._mod import ModFormatError

__all__ = [
    "CONTRIBUTE_NAME",
    "TERM_NAME",
    "compute_contributions",
    "contribution_payload",
    "load_code_refs",
]

#: 约定：贡献 callable 的模块级名字（约定本身见模块 docstring）。
CONTRIBUTE_NAME = "contribute"
#: 约定：代码对应的表达式项名的模块级名字。
TERM_NAME = "TERM"

#: 约定缺失时统一指向 docstring（不在这里重述，避免两处规范漂移）。
_CONVENTION = (
    f"mod 代码约定 = 模块级 {TERM_NAME}（表达式项名，非空 str）+ "
    f"{CONTRIBUTE_NAME}(operands)->ndarray（(nband, ng_w(ik)) complex128）；"
    "完整约定见 adm.session._mod_client 模块 docstring"
)

#: 贡献载荷编码器（``contribution_payload`` 的 transport 入参 → 编码函数）。
_ENCODERS = {
    "shm": bulk_transport.import_payload,
    "inline": lambda array: {"real": array.real.tolist(), "imag": array.imag.tolist()},
}


def _refs_of(code_refs: object) -> tuple[Mapping[str, object], ...]:
    """引用列表的形状校验（单个引用也要包成列表；空 = 该 mod 无自定义代码）。"""
    if code_refs is None:
        return ()
    if isinstance(code_refs, (Mapping, str, bytes)):
        raise ModFormatError(
            "code_refs 必须是引用列表（每项 {path, contract, provenance}）："
            "load_mod 回传的 data.code_refs 就是列表；单个引用也要包成单元素列表"
        )
    refs = tuple(code_refs)  # type: ignore[arg-type]
    for index, ref in enumerate(refs):
        if not isinstance(ref, Mapping):
            raise ModFormatError(
                f"code_refs[{index}] 必须是对象（path / contract / provenance）：收到 "
                f"{type(ref).__name__}"
            )
    return refs  # type: ignore[return-value]


def load_code_refs(code_refs: Sequence[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    """``load_mod`` 回的 code 引用 → ``{项名: 代码条目}`` 注册表（client 进程加载 + 契约校验）。

    每个引用至少给 ``path``（``load_mod`` 回的绝对路径；缺省回退到包内相对 ``file``）；
    ``contract``（save 时登记的项契约：``inputs`` / ``output``）经
    :func:`~adm.session._expression_custom.parse_custom_contract` 校验——与 server 注册边界
    同一份规则（唯一来源），故 client 侧口径不会漂移。

    条目字段：``term`` / ``file``（解析后绝对路径）/ ``contribute``（callable）/ ``contract``
    （归一的 ``inputs``+``output``）/ ``inputs`` / ``output`` / ``provenance`` / ``module``
    （加载出的模块对象，供 agent 复核）。同一项名出现两次即违约（一项一个代码文件）。
    """
    registry: dict[str, dict[str, object]] = {}
    for index, ref in enumerate(_refs_of(code_refs)):
        path = _path_of(ref, index)
        contract = _contract_of(ref, path)
        module = _import_module(path)
        term = _term_of(module, path)
        if term in registry:
            raise ContractViolation(
                f"code 引用的项名 {term!r} 重复（{registry[term]['file']} 与 {path}）："
                "一项一个代码文件；多个文件实现同一项会互相覆盖，不静默取后者"
            )
        registry[term] = {
            "term": term,
            "file": str(path),
            "contribute": _contribute_of(module, path),
            "contract": contract,
            "inputs": tuple(contract["inputs"]),
            "output": dict(contract["output"]),
            "provenance": str(ref.get("provenance") or ""),
            "module": module,
        }
    return registry


def compute_contributions(
    registry: Mapping[str, Mapping[str, object]],
    awaiting: Mapping[str, object],
    *,
    only: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """phase 1 的 awaiting 块 → ``{项名: 贡献}``（用注册的 client 代码算）。

    ``awaiting`` 可以是 ``hpsi`` 回传的整条 metadata（自动取 ``diagnostics.custom_act``），
    也可以是那个块本身；块 ``status`` 必须是 ``"awaiting_custom_contribution"``（已 applied 或
    结构快路径块没有待算的 client 贡献）。操作数按块里的 transport 描述符取：shm → 零拷贝
    attach 后**拷成本进程自持副本**再 detach（callable 可以放心持有/派生），socket → 直接收。
    贡献做完即校验 dtype（必须 complex128，不静默转换）与 shape（有 ``psi`` 操作数时按它定
    ``(nband, ng_w(ik))``；否则只要求二维，权威 shape 仍由 server 的 act 边界把关）。

    ``only``（可选）：只算这些项——给 agent 留"部分项用加载代码、其余项自己手算"的编排缝；
    缺省 = awaiting 块里**每一项**都要有代码（缺即显式违约，不静默漏项——phase 2 缺项会被
    server 拒）。
    """
    block = _awaiting_block(awaiting)
    items = [dict(item) for item in block.get("items") or ()]  # type: ignore[union-attr]
    if not items:
        raise ContractViolation(
            "awaiting 块里没有任何自定义项：表达式没有 kind='custom' 且无 structure 的项"
            "（结构快路径项 server 侧单轮执行，不需要 client 贡献）"
        )
    wanted = None if only is None else {str(name) for name in only}
    contributions: dict[str, np.ndarray] = {}
    for item in items:
        name = str(item["name"])
        if wanted is not None and name not in wanted:
            continue
        entry = registry.get(name)
        if entry is None:
            raise ContractViolation(
                f"项 {name!r} 没有加载到 client 代码（已注册：{sorted(registry)}）："
                "先用 load_code_refs(load_mod 回的 data.code_refs) 注册；或按 only= 只算有代码的"
                "项、其余项自己算好后一并提交（custom_contribution 必须覆盖每个自定义项）"
            )
        _check_contract_pair(name, entry, item)
        contributions[name] = _evaluate(name, entry, item)
    if not contributions:
        raise ContractViolation(
            f"only={sorted(wanted or ())} 在 awaiting 块的项 "
            f"{[str(item['name']) for item in items]} 里一个都没命中"
        )
    return contributions


def contribution_payload(
    contributions: Mapping[str, np.ndarray], *, transport: str = "shm"
) -> dict[str, object]:
    """``{项名: 贡献}`` → ``hpsi(custom_contribution=...)`` 入参（``shm`` 载荷 / ``inline`` 内联）。

    ``shm``（缺省，大数组）走 :func:`adm.bulk_transport.import_payload`（段名 + shape/dtype，
    server 拷出后立即 unlink）；``inline`` 是 ``{real, imag}`` 嵌套列表（小数组/调试用）。
    两种载荷在 server 侧走同一条契约校验与累加路径，数值逐位一致（20c 门已钉）。
    """
    mode = str(transport).strip().lower()
    encoder = _ENCODERS.get(mode)
    if encoder is None:
        raise ValueError(
            f"contribution_payload 的 transport={transport!r} 非法：只支持 {sorted(_ENCODERS)}"
            "（shm = bulk transport 段 + shape/dtype；inline = {real, imag} 嵌套列表）"
        )
    return {
        str(name): encoder(np.ascontiguousarray(np.asarray(value)))
        for name, value in contributions.items()
    }


# --------------------------------------------------------------------------------------
# 代码引用 → 模块（文件存在性 / 契约 / 约定；本层不碰 session）
# --------------------------------------------------------------------------------------


def _path_of(ref: Mapping[str, object], index: int) -> Path:
    """引用 → 代码文件路径（``path`` 优先，回退包内相对 ``file``；必须已存在）。"""
    raw = str(ref.get("path") or ref.get("file") or "").strip()
    if not raw:
        raise ModFormatError(
            f"code_refs[{index}] 缺 path：用 load_mod 回传的引用（{{file, path, contract, "
            "provenance, executed}}），其中 path 是代码文件的绝对路径"
        )
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ModFormatError(
            f"code_refs[{index}].path={raw!r} 不存在或不是文件：client 侧加载需要能读到该文件"
            "（mod/code/ 里的副本由 load_mod 回传；外部原路径不在才是常态）"
        )
    return path.resolve()


def _contract_of(ref: Mapping[str, object], path: Path) -> dict[str, object]:
    """引用里的契约 → 归一 ``{inputs, output}``（复用 server 注册边界的同一份校验）。"""
    declared = ref.get("contract")
    if not isinstance(declared, Mapping):
        raise ContractViolation(
            f"code 引用 {path.name} 缺 contract 声明（inputs / output，与 save_mod 时登记的"
            "同一份契约）：没有契约就无法把 callable 对上表达式项的操作数与输出布局"
        )
    structure = str(declared.get("structure") or "").strip()
    if structure:
        raise ContractViolation(
            f"code 引用 {path.name} 的契约声明了 structure={structure!r}：结构项是**数据不是"
            "代码**（server 侧单轮执行 table(G)·ψ），不需要 client 代码——去掉 structure 才是"
            "两轮 client 环的项"
        )
    record = parse_custom_contract(f"<{path.name}>", declared)
    return {"inputs": list(record["operands"]), "output": dict(record["contract"]["output"])}


def _import_module(path: Path) -> ModuleType:
    """按路径 import 一个 mod 代码文件（模块名按路径散列，重复加载即重新执行）。"""
    name = f"adm_mod_{hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ModFormatError(f"{path} 不能作为 Python 模块加载（不是 .py 文件？）")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # 语法错/导入错/模块级异常都在这里暴露（client 进程，server 无关）
        sys.modules.pop(name, None)
        raise ModFormatError(
            f"加载 mod 代码 {path} 失败（{type(error).__name__}: {error}）：代码在 client 进程"
            "执行，server 从未见到它；修好该文件后重跑 load_code_refs"
        ) from error
    return module


def _term_of(module: ModuleType, path: Path) -> str:
    """约定 ①：模块级 ``TERM`` = 该代码实现的表达式项名。"""
    term = getattr(module, TERM_NAME, None)
    if not isinstance(term, str) or not term.strip():
        raise ContractViolation(
            f"{path} 的模块级 {TERM_NAME} 缺失或不是非空 str（{term!r}）：{_CONVENTION}"
        )
    return term.strip()


def _contribute_of(module: ModuleType, path: Path) -> Any:
    """约定 ②：模块级 ``contribute(operands)`` callable（存在 + 可调用 + 签名能收一个位置参数）。"""
    worker = getattr(module, CONTRIBUTE_NAME, None)
    if not callable(worker):
        raise ContractViolation(f"{path} 的模块级 {CONTRIBUTE_NAME} 缺失或不可调用：{_CONVENTION}")
    _check_signature(worker, path)
    return worker


def _check_signature(worker: Any, path: Path) -> None:
    """签名面：``contribute`` 必须能**只用一个位置参数**调用（即 ``operands``）。"""
    try:
        signature = inspect.signature(worker)
    except (TypeError, ValueError):  # 内建/签名被装饰器挡掉：调用期自然暴露，这里不误判
        return
    try:
        signature.bind({})
    except TypeError as error:
        raise ContractViolation(
            f"{path} 的模块级 {CONTRIBUTE_NAME} 签名不匹配约定（{error}）："
            "必须能只用一个位置参数调用（operands: Mapping[str, ndarray]），"
            f"见 {CONTRIBUTE_NAME}(operands) 约定"
        ) from error


# --------------------------------------------------------------------------------------
# awaiting 块 + 操作数 → 贡献（client 进程算，server 侧只收结果）
# --------------------------------------------------------------------------------------


def _awaiting_block(awaiting: Mapping[str, object]) -> Mapping[str, object]:
    """接受整条 ``hpsi`` metadata 或块本身；只认 phase 1 的 awaiting 态。"""
    block: Mapping[str, object] = awaiting
    if "items" not in block:
        diagnostics = block.get("diagnostics")
        nested = diagnostics.get("custom_act") if isinstance(diagnostics, Mapping) else None
        if isinstance(nested, Mapping):
            block = nested
    if "items" not in block:
        raise ContractViolation(
            "compute_contributions 需要 phase 1 的 awaiting 块：传 hpsi 回传的整条 metadata"
            "（取 diagnostics.custom_act）或那个块本身（含 status/items/operands）"
        )
    status = str(block.get("status") or "")
    if status != AWAITING:
        raise ContractViolation(
            f"hpsi 回传块 status={status!r}，不是 {AWAITING!r}：phase 2 已提交（无待算贡献），"
            "或表达式只有结构快路径项（structure 是数据，server 侧单轮执行）——"
            "要 client 贡献就重做一次不带 custom_contribution 的 hpsi(ik=...)"
        )
    return block


def _check_contract_pair(
    name: str, entry: Mapping[str, object], item: Mapping[str, object]
) -> None:
    """代码契约 vs 表达式契约：inputs 必须逐字相同（否则代码算的操作数不是这一项的）。"""
    declared = tuple(str(operand) for operand in (item.get("contract") or {}).get("inputs", ()))
    inputs = tuple(str(operand) for operand in entry.get("inputs") or ())
    if inputs != declared:
        raise ContractViolation(
            f"项 {name!r}：代码契约 inputs={list(inputs)} 与表达式契约 inputs={list(declared)} "
            f"不一致（代码文件 {entry.get('file')}）：mod 里的代码契约与当前表达式项不是同一个，"
            "重存该 mod 或按表达式契约重写代码"
        )
    output = (item.get("contract") or {}).get("output") or {}
    dtype = str(output.get("dtype") or "")
    if dtype != CUSTOM_OUTPUT_DTYPE:
        raise ContractViolation(
            f"项 {name!r} 的表达式契约 output.dtype={dtype!r}，两轮贡献必须是 "
            f"{CUSTOM_OUTPUT_DTYPE!r}（贡献直接累加进 Hψ）"
        )


def _evaluate(
    name: str, entry: Mapping[str, object], item: Mapping[str, object]
) -> np.ndarray:
    """单项：取操作数 → 调 callable → 输出 dtype/shape 校验。"""
    operands = _operands_of(name, entry, item)
    worker = entry["contribute"]
    try:
        result = worker(operands)  # type: ignore[operator]
    except Exception as error:
        error.add_note(
            f"↑ 来自 mod 代码 {entry.get('file')} 的 {CONTRIBUTE_NAME}()：在 client 进程执行"
            "（server 不知道这份代码，修它在 client 侧）"
        )
        raise
    return _check_output(name, result, operands.get("psi"))


def _operands_of(
    name: str, entry: Mapping[str, object], item: Mapping[str, object]
) -> dict[str, np.ndarray]:
    """按**代码契约**读 awaiting 块里的操作数描述符 → 本进程自持 numpy 副本。"""
    descriptors = item.get("operands")
    exported = descriptors if isinstance(descriptors, Mapping) else {}
    operands: dict[str, np.ndarray] = {}
    for operand in (str(value) for value in entry.get("inputs") or ()):
        descriptor = exported.get(operand)
        if not isinstance(descriptor, Mapping):
            raise ContractViolation(
                f"phase 1 没有导出项 {name!r} 的操作数 {operand!r}（块里只有 "
                f"{sorted(str(key) for key in exported)}）：契约 inputs 与导出不一致，"
                "重做 phase 1 或检查表达式项契约"
            )
        operands[operand] = _operand_array(descriptor)
    return operands


def _operand_array(descriptor: Mapping[str, object]) -> np.ndarray:
    """transport 描述符 → numpy 副本（shm 零拷贝 attach 后拷出自持 + detach；socket 直收）。"""
    kind = str(descriptor.get("kind") or "")
    if kind == bulk_transport.KIND_SHM:
        segment = descriptor.get("name")
        view = bulk_transport.attach_export(
            segment, descriptor.get("shape") or (), descriptor.get("dtype")
        )
        try:
            return np.array(view, copy=True)
        finally:
            bulk_transport.detach(segment)
    if kind == bulk_transport.KIND_SOCKET:
        return np.asarray(
            bulk_transport.recv_export(descriptor.get("endpoint"), descriptor.get("token"))
        )
    raise bulk_transport.TransportError(
        bulk_transport.BAD_KIND,
        f"awaiting 块里的操作数描述符 kind={kind!r} 不认识：只支持 "
        f"{bulk_transport.KIND_SHM} / {bulk_transport.KIND_SOCKET}",
    )


def _check_output(name: str, value: object, psi: np.ndarray | None) -> np.ndarray:
    """贡献输出校验（dtype 不静默转换；shape 有 psi 就按 ``(nband, ng_w(ik))`` 定）。"""
    array = np.asarray(value)
    if array.dtype != np.dtype(CUSTOM_OUTPUT_DTYPE):
        raise ContractViolation(
            f"项 {name!r} 的 {CONTRIBUTE_NAME}() 回了 dtype={array.dtype.name!r}，契约要求 "
            f"{CUSTOM_OUTPUT_DTYPE!r}（不静默转换）：在代码里 astype(np.complex128)"
        )
    if psi is None:
        if array.ndim != 2:
            raise ContractViolation(
                f"项 {name!r} 的贡献 shape={tuple(array.shape)} 不是二维：契约 output.shape = "
                "(nband, ng_w(ik))（该代码未声明 psi 操作数，只能做维度检查；权威 shape 由 "
                "server 的 act 边界把关）"
            )
    else:
        expected = tuple(int(size) for size in psi.shape)
        if tuple(array.shape) != expected:
            raise ContractViolation(
                f"项 {name!r} 的贡献 shape={tuple(array.shape)}，契约要求 {list(expected)}"
                "（= ψ 的 (nband, ng_w(ik))，行序与 hpsi 输出相同）"
            )
    return np.ascontiguousarray(array)
