"""数据平面原语：``inspect_field`` / ``push_field`` / ``session_status``（ADR-0042 D2/D9）。

**控制平面 / 数据平面分离**（schema §1）是本模块的存在理由：大数组（``wfc`` ng×nb、``rho``
网格、势矩阵）**绝不走 JSON**，agent 在 tool 之间传 ``buf://session/<id>/<field>`` 句柄；本层
只回自描述 metadata（+ 小数组内联）。故每个原语返回的是 dict（不是数组），失败也回 dict
（``error`` 段 + affordance 提示）——agent 不必为"查错"写另一条分支。

三条口径：

- ``inspect_field`` / ``push_field`` 是 30 视图 + 20 写入口的**折叠入口**（ADR-0042 D2：field 名
  参数化），参数域 = :data:`adm.mcp._fields.FIELDS`（单一权威 registry）。
- ``session_status`` 是 21 标量 + 就绪位 + 诊断的折叠入口（含 GPU 显存 ``residency_bytes``、
  MPI ``n_ranks``）。
- **驻留字节账**（:func:`resident_bytes`）在 Python 侧算（零 C++ 改动）：threads = registry 驱动
  逐场实测 ``nbytes``；gpu = device 侧既有真值；mpi = registry 形状规则估算（客户端不取数，
  禁止把内存诊断变成一次数据平面传输）。

本模块不写 SCF 循环（F-ORCH：编排是 agent 的事），也不 import mcp/pydantic。

**bulk transport（ADR-0046 D3）**：``inspect_field`` 的 ``transport`` 入参把任意尺寸场回传
**transport 描述符**（shm 段名或 socket endpoint+token，``data=None``），``push_field`` 的 ``data``
载荷接受 shm 引用 ``{"shm": …}`` 或 socket 模式 ``{"socket": true}``；两者都经
:mod:`adm.bulk_transport`（backend 无关：export 在 ``read_field`` 之上，import 在 ``write_field``
之上——GPU 走既有 D2H 快照、MPI 走既有归并口径）。缺省 ``transport=None`` 逐位保持原行为。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import bulk_transport
from ._fields import (
    FIELDS,
    GROUPS,
    GPU,
    KPOINT,
    MPI,
    SPECIES,
    THREADS,
    FieldSpec,
    Sizing,
    array_of,
    element_count,
    exposed_fields,
    itemsize_of,
    reachable,
)
from ._metadata import (
    SCHEMA_VERSION,
    VIEW_SEMANTICS,
    build_metadata,
    error_metadata,
    hint_entries,
)
from ._performance import meter_for
from ._registry import (
    BAD_HANDLE,
    GROUP_NOT_READY,
    INTERNAL_FIELD,
    MISSING_INDEX,
    NO_READER,
    READ_ONLY_FIELD,
    SESSION_CLOSED,
    UNKNOWN_FIELD,
    UNKNOWN_SESSION,
    UNREACHABLE_FIELD,
    RegistryError,
    default_registry,
    make_handle,
    require_index,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._registry import SessionRegistry

#: 组 → 就绪位属性名（facade 的 6 个就绪位；``setup`` 组即 ``setup_done``）。
READY_ATTR: dict[str, str] = {
    "setup": "setup_done",
    "eigensolve": "eigensolve_ready",
    "kb": "kb_ready",
    "rho": "rho_ready",
    "potential": "potential_ready",
    "forces": "forces_ready",
    "stress": "stress_ready",
    "pwproj": "pwproj_ready",
}

#: ``session_status`` 的 21 个标量（schema §3；顺序即报告的阅读顺序）。
SCALAR_NAMES = (
    "n_threads",
    "closed",
    "ngrid_x",
    "ngrid_y",
    "ngrid_z",
    "volume",
    "nk",
    "nband",
    "expansion_factor",
    "kb_rank",
    "nplane_local",
    "ng_local_density",
    "setup_done",
    "eigensolve_ready",
    "kb_ready",
    "rho_ready",
    "potential_ready",
    "forces_ready",
    "forces_natom",
    "forces_nspecies",
    "forces_cutoff_rho_hartree",
)

#: 解析错误 → 提示用 affordance（agent 读完就知道"下一步该调什么"）。
ERROR_AFFORDANCES: dict[str, tuple[str, ...]] = {
    UNKNOWN_SESSION: ("list_sessions", "open_session", "setup"),
    UNKNOWN_FIELD: ("inspect_field", "session_status"),
    INTERNAL_FIELD: ("inspect_field", "session_status"),
    UNREACHABLE_FIELD: ("inspect_field", "session_status"),
    MISSING_INDEX: ("inspect_field", "session_status"),
    GROUP_NOT_READY: ("session_status",),
    NO_READER: ("inspect_field", "session_status"),
    READ_ONLY_FIELD: ("inspect_field", "session_status"),
    SESSION_CLOSED: ("setup", "open_session"),
    BAD_HANDLE: ("inspect_field", "list_sessions"),
}


def group_action(group: str) -> str:
    """组 → 分配它的 facade 入口名（``setup`` 组即 ``setup``，其余是 ``allocate_<组>``）。"""
    return "setup" if group == "setup" else f"allocate_{group}"


def require_group(session: object, spec: FieldSpec) -> None:
    """该场所属 allocate 组须已就绪；未分配即报错并点名"先调哪个入口"。"""
    if group_ready(session, spec.group):
        return
    raise RegistryError(
        GROUP_NOT_READY,
        f"{spec.name!r} 属 {spec.group} 组但尚未分配：先调 {group_action(spec.group)}"
        "（必要时先 setup；就绪位可用 session_status 查）",
    )



def impl_of(session: object) -> object:
    """facade → 其 backend 实现对象（``_facade.py`` 是逐方法 1:1 委托的薄壳）。

    已传实现对象时原样返回。只用于取 backend 专属 affordance（GPU 的 device 真值字节数），
    不参与任何数值路径。
    """
    return getattr(session, "_impl", session)


def group_ready(session: object, group: str) -> bool:
    """该 allocate 组是否已就绪（未 setup / 已 clean / 该轨无此组时一律 False）。"""
    try:
        return bool(getattr(session, READY_ATTR[group], False))
    except NotImplementedError:
        # 无该组的轨：就绪位探测视为未就绪，不抛异常。
        return False


def field_indices(session: object, spec: FieldSpec) -> tuple[int | None, ...]:
    """该场在本 session 上要遍历的索引槽（无索引 ⇒ ``(None,)``）。"""
    if spec.index == KPOINT:
        return tuple(range(int(session.nk)))
    if spec.index == SPECIES:
        return tuple(range(int(session.forces_nspecies)))
    return (None,)


def reader_of(session: object, spec: FieldSpec) -> object:
    """该场公开 reader（不可调用报 ``NO_READER``）。"""
    reader = getattr(session, spec.name, None)
    if not callable(reader):
        raise RegistryError(NO_READER, f"{spec.name!r} 没有公开访问器，不经数据平面取数：{spec.hint}")
    return reader


def read_field(session: object, spec: FieldSpec, index: int | None) -> NDArray[np.generic]:
    """按索引槽取该场当前值（不复制：三轨差异——threads 视图 / mpi 快照 / gpu 副本）。

    无公开访问器的场（``potential_g``：三轨都只在内部槽）报 ``NO_READER``，不静默返回 None。
    """
    reader = reader_of(session, spec)
    return np.asarray(reader(index) if index is not None else reader())


def writer_of(session: object, spec: FieldSpec) -> object:
    """该场的 ``push_<field>`` 写入口；只读场报 ``READ_ONLY_FIELD``（不静默丢弃）。"""
    writer = getattr(session, "push_" + spec.name, None)
    if not callable(writer):
        raise RegistryError(
            READ_ONLY_FIELD,
            f"{spec.name!r} 只由内核写（无 push_ 入口）：可写场见 registry 的 pushable 标记",
        )
    return writer


def write_field(
    session: object, spec: FieldSpec, index: int | None, values: object
) -> NDArray[np.generic]:
    """按索引槽写驻留（经既有 ``push_<field>`` 写入口；只读场报 ``READ_ONLY_FIELD``）。"""
    writer = writer_of(session, spec)
    array = array_of(values, spec)
    return np.asarray(writer(index, array) if index is not None else writer(array))


def resident_bytes(session: object) -> int:
    """驻留缓冲字节账（**byte**；不是物理量，是内存/显存预算诊断）。

    口径按 backend：threads = registry 驱动逐场实测 ``nbytes``（含逐 k/逐物种槽；clean 后 0）；
    gpu = device 侧既有真值（``GpuSession.residency_bytes``）；mpi = registry 形状规则估算
    （layout 尺寸场精确；逐物种 ragged 径向表尺寸只在 server 侧、本层不取数 ⇒ **下界**）。
    """
    backend = str(getattr(session, "backend", ""))
    if backend == GPU:
        return int(impl_of(session).residency_bytes())
    if backend == MPI:
        return estimate_bytes(session)
    if backend == THREADS:
        return measure_bytes(session)
    raise ValueError(f"未知 backend {backend!r}：byte 账只覆盖 threads/mpi/gpu")


def measure_bytes(session: object) -> int:
    """threads 轨：逐已就绪组的已暴露场累加 ``nbytes``（视图零拷贝，测量近乎免费）。"""
    if bool(getattr(session, "closed", False)):
        return 0
    total = 0
    for spec in exposed_fields():
        if not reachable(spec, THREADS) or not group_ready(session, spec.group):
            continue
        for index in field_indices(session, spec):
            total += int(read_field(session, spec, index).nbytes)
    return total


def estimate_bytes(session: object) -> int:
    """mpi 轨：按 registry 形状规则 + 客户端已知标量估算（不做数据平面取数）。"""
    if not group_ready(session, "setup"):
        return 0
    sizing = _sizing_of(session)
    total = 0
    for spec in exposed_fields():
        if not reachable(spec, MPI) or not group_ready(session, spec.group):
            continue
        elements = sum(element_count(spec, sizing, index) for index in field_indices(session, spec))
        total += int(elements) * itemsize_of(spec)
    return total


def _sizing_of(session: object) -> Sizing:
    """从公开标量拼估算上下文（逐 k 球容量取既有布局的标量球长；不做 RPC 取数）。"""
    return Sizing(
        npt=int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z),
        nband=int(session.nband),
        kb_rank=int(session.kb_rank),
        natom=int(session.forces_natom),
        nspecies=int(session.forces_nspecies),
        ng_w=tuple(int(session.wave_count(ik)) for ik in range(int(session.nk))),
    )


DEFAULT_RESULT_FIELDS: frozenset[str] = frozenset(
    {"hpsi_apply", "wfc", "rho_grid", "potential_grid_field", "rho_g", "rho_complex"}
)

NO_PUBLIC_READER_FIELDS: frozenset[str] = frozenset({"potential_g"})

_GRID_RESULT_FIELDS: frozenset[str] = frozenset(
    {"rho_grid", "potential_grid_field", "rho_g", "rho_complex"}
)
_WAVE_RESULT_FIELDS: frozenset[str] = frozenset({"wfc", "hpsi_apply"})


def exact_shape(session: object, name: str, index: int | None = None) -> tuple[int, ...]:
    """覆盖场的精确驻留形状（不读数据、不估算 ragged）。"""
    if name in _WAVE_RESULT_FIELDS:
        if index is None:
            raise ValueError(f"{name!r} 是逐 k 场：exact_shape 需要 k 索引")
        bands = int(session.nband)
        if bands <= 0:
            raise ValueError(
                f"{name!r} 的已分配带维 nband={bands} 不可用（须先 allocate_eigensolve）"
            )
        return (bands, int(session.wave_count(int(index))))
    if name in _GRID_RESULT_FIELDS:
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        if npt <= 0:
            raise ValueError(f"{name!r} 的网格尺寸 npt={npt} 不可用（须先 setup）")
        return (npt,)
    if name == "pwproj_p":
        if index is None:
            raise ValueError("'pwproj_p' 是逐 k 场：exact_shape 需要 k 索引")
        if not group_ready(session, "pwproj"):
            raise ValueError("'pwproj_p' 所属 pwproj 组尚未备料（须先 allocate_pwproj）")
        return (int(session.wave_count(int(index))), int(session.pwproj_column_total))
    if name == "kb_p":
        if index is None:
            raise ValueError("'kb_p' 是逐 k 场：exact_shape 需要 k 索引")
        if not group_ready(session, "kb"):
            raise ValueError("'kb_p' 所属 kb 组尚未备料（须先 allocate_kb）")
        return (int(session.wave_count(int(index))), int(session.kb_rank))
    raise LookupError(f"exact_shape 不覆盖场 {name!r}（仅覆盖默认结果与投影记录）")


def _failure(
    error: RegistryError, *, field: str, tool: str, session_id: str | None, session: object | None
) -> dict:
    """解析错误 → 错误 metadata（backend 已知时一并带上，便于 agent 判定轨不可达）。"""
    backend = "" if session is None else str(getattr(session, "backend", ""))
    spec = FIELDS.get(str(field))
    affordances = ERROR_AFFORDANCES.get(error.code, ("inspect_field",))
    if error.code == GROUP_NOT_READY and spec is not None:
        affordances = (group_action(spec.group),) + affordances
    return error_metadata(
        quantity=str(field),
        code=error.code,
        message=error.message,
        tool=tool,
        session_id=session_id,
        backend=backend,
        spec=spec,
        affordances=affordances,
    )


def _transport_failure(
    error: bulk_transport.TransportError,
    *,
    field: str,
    tool: str,
    session_id: str | None,
    session: object | None,
    spec: FieldSpec | None = None,
) -> dict:
    """bulk transport 失败 → 错误 metadata（``error.code`` 取 transport 的显式分类，禁静默降级）。

    ``affordances`` 指路两条：``session_status``（诊断里的 ``transport`` 能力表）与本次 tool
    本身（重试/换传输方式）。
    """
    backend = "" if session is None else str(getattr(session, "backend", ""))
    return error_metadata(
        quantity=str(field),
        code=error.code,
        message=error.message,
        tool=tool,
        session_id=session_id,
        backend=backend,
        spec=spec if spec is not None else FIELDS.get(str(field)),
        affordances=("session_status", tool),
    )


def inspect_field(
    session_id: str,
    field: str,
    kpoint: int | None = None,
    kappa: int | None = None,
    *,
    scf_step: int | None = None,
    spin: int = 0,
    transport: str | None = None,
    registry: SessionRegistry | None = None,
) -> dict:
    """取一个驻留场的**数据快照 + 自描述 metadata**（大数组只回句柄）。

    参数：
        session_id: 会话 id（``open_session`` 的返回值）。
        field: 场名（参数域 = :data:`adm.mcp.FIELDS`；如 ``rho_g`` / ``wfc`` / ``evals``）。
        kpoint: 逐 k 场的 k 下标（``wfc`` / ``evals`` / ``kinetic`` 等必须给）。
        kappa: 逐物种场的物种号（如 ``pwproj_radial`` / ``vloc_form_factor`` / ``kb_c_block``；
            三轨径向表均走 ``pwproj_grid_*``，D 组径向四槽 25e-3b 已删）。
        scf_step: 自洽轮次（调用方记账；进 ``context.scf_step``，非物理量）。
        spin: 自旋通道号（非磁性闭壳层恒 0；进 ``context.spin``）。
        transport: bulk 通道偏好（``None``/空 = 现行为：≤4096 内联、超限只回句柄）。
            ``"shm"`` = POSIX 共享内存优先（任意尺寸回段名描述符，``data=None``）；
            ``"socket"`` = unix socket raw bytes（回 endpoint+token）。shm 放不下或不可用时
            按尺寸预算/能力表退 socket；两者皆不可用回 ``error.code``（不静默降级）。
        registry: 会话表（缺省用进程级表；测试自建实例以免互相污染）。

    返回：五要素 metadata dict。元素数 ≤ 4096 时 ``data`` 内联（复数拆 real/imag），超阈值
    ``data=None``（只给句柄 + shape/dtype）。给了 ``transport`` 时 ``data`` 恒为 ``None``，
    载荷经 ``transport`` 段（``kind`` / ``name`` 或 ``endpoint``+``token`` / ``shape`` / ``dtype`` /
    ``nbytes`` / ``direction``）交给 agent：shm 段用 ``adm.bulk_transport.attach_export``
    零拷贝映射，socket 端点用 ``recv_export`` 接收。失败（未知会话/未知场/内部场/轨不可达/
    缺索引/传输不可用）返回同构 dict，错误在 ``error`` 段 + ``affordances`` 给出下一步该调什么。

    三轨视图差异写在 ``context.view_semantics``（threads 零拷贝 / MPI 快照 / GPU 副本）。
    """
    from ._metadata import INLINE_ELEMENT_LIMIT  # noqa: PLC0415
    table = default_registry() if registry is None else registry
    session = table.find(session_id)
    shape: tuple[int, ...] | None = None
    try:
        resolved, spec = table.resolve(session_id, field)
        index = require_index(spec, kpoint, kappa)
        require_group(resolved, spec)
        if transport in (None, "") and spec.name in DEFAULT_RESULT_FIELDS and (
            spec.index != KPOINT or (index is not None and 0 <= index < int(resolved.nk))):
            candidate = exact_shape(resolved, spec.name, index)
            if int(np.prod(candidate)) > INLINE_ELEMENT_LIMIT:
                reader_of(resolved, spec)
                shape = candidate
        values = None if shape is not None else read_field(resolved, spec, index)
    except RegistryError as error:
        return _failure(error, field=field, tool="inspect_field", session_id=session_id,
                        session=session)
    backend = str(getattr(resolved, "backend", ""))
    elements = int(np.prod(shape)) if shape is not None else int(values.size)
    nbytes = elements * itemsize_of(spec) if shape is not None else int(values.nbytes)
    diagnostics = {"elements": elements, "bytes": nbytes}
    descriptor: dict | None = None
    if transport not in (None, ""):
        try:
            descriptor = bulk_transport.export(
                values,
                session_id=str(session_id),
                field=spec.name,
                requested=str(transport),
            )
        except bulk_transport.TransportError as error:
            return _transport_failure(
                error, field=field, tool="inspect_field", session_id=session_id,
                session=session, spec=spec,
            )
        meter_for(str(session_id)).note_transport(
            "export", str(descriptor["kind"]), int(descriptor["nbytes"]), "inspect_field"
        )
        diagnostics.update(
            {
                "transport_kind": descriptor["kind"],
                "transport_direction": descriptor["direction"],
                "transport_bytes": descriptor["nbytes"],
            }
        )
    record = build_metadata(
        spec,
        values,
        session_id=str(session_id),
        backend=backend,
        tool="inspect_field",
        inputs=(make_handle(session_id, spec.name),),
        scf_step=scf_step,
        kpoint=kpoint,
        kappa=kappa,
        spin=int(spin),
        diagnostics=diagnostics,
        inline=descriptor is None and shape is None,
        **({} if shape is None else {"shape": shape}),
    )
    if descriptor is not None:
        record["transport"] = descriptor
    return record


def push_field(
    session_id: str,
    field: str,
    data: object,
    kpoint: int | None = None,
    kappa: int | None = None,
    *,
    scf_step: int | None = None,
    spin: int = 0,
    transport: dict | None = None,
    registry: SessionRegistry | None = None,
) -> dict:
    """把 caller-owned 数值写回驻留槽（经既有 ``push_<field>``），回写入域的 metadata。

    参数：
        session_id / field / kpoint / kappa / scf_step / spin / registry: 同 :func:`inspect_field`。
        data: 要写的数组；按该场登记的 dtype 收敛（不做静默 reshape——形状契约由各轨实现校验）。
            tool 面另接受 bulk 载荷：``{"shm": "<段名>"}``（agent 自建段，server 拷出后立即
            unlink）或 ``{"socket": true}``（回 endpoint+token，agent 连接发送）。
        transport: 本层已在传输层消费掉那份载荷时的描述符（只是回执，不参与数值路径）。

    返回：五要素 metadata（``provenance.tool="push_field"``；``data`` 是**写入值**的内联，
    不读回驻留 ⇒ MPI 轨不会因为回读多付一次传输）。只读场（``wfc_back`` / ``hpsi_apply`` /
    ``vxc_g`` / ``potential_grid_field`` 等）返回 ``read_only_field`` 错误 metadata。
    """
    table = default_registry() if registry is None else registry
    session = table.find(session_id)
    try:
        resolved, spec = table.resolve(session_id, field)
        index = require_index(spec, kpoint, kappa)
        require_group(resolved, spec)
        values = write_field(resolved, spec, index, data)
    except RegistryError as error:
        return _failure(error, field=field, tool="push_field", session_id=session_id,
                        session=session)
    diagnostics = {"elements": int(values.size), "bytes": int(values.nbytes)}
    if transport is not None:
        diagnostics.update(
            {
                "transport_kind": transport.get("kind"),
                "transport_direction": transport.get("direction"),
                "transport_bytes": transport.get("nbytes"),
            }
        )
    record = build_metadata(
        spec,
        values,
        session_id=str(session_id),
        backend=str(getattr(resolved, "backend", "")),
        tool="push_field",
        inputs=(make_handle(session_id, spec.name),),
        scf_step=scf_step,
        kpoint=kpoint,
        kappa=kappa,
        spin=int(spin),
        diagnostics=diagnostics,
    )
    if transport is not None:
        record["transport"] = dict(transport)
    return record


def push_field_socket(
    session_id: str,
    field: str,
    kpoint: int | None = None,
    kappa: int | None = None,
    *,
    scf_step: int | None = None,
    spin: int = 0,
    registry: SessionRegistry | None = None,
) -> dict:
    """``push_field`` 的 socket 模式：**回 endpoint+token**，agent 连接发送后由后台写入驻留。

    写入发生在接收完成时（MCP 一轮一响，agent 拿不到同步返回值），故 metadata 的
    ``transport.direction="import"`` 且 ``format.shape=None``（形状由 agent 的连接头部给出）；
    发送完成后用 :func:`inspect_field` 复核驻留值。解析错误（未知会话/只读场/未分配/传输
    不可用）照旧回同构错误 metadata，不建作业。
    """
    table = default_registry() if registry is None else registry
    session = table.find(session_id)
    try:
        resolved, spec = table.resolve(session_id, field)
        index = require_index(spec, kpoint, kappa)
        require_group(resolved, spec)
        writer_of(resolved, spec)  # 只读场在开作业前就拒绝（不留悬空端点）
        descriptor = bulk_transport.import_socket(
            dtype=spec.dtype,
            receiver=lambda array: write_field(resolved, spec, index, array),
            session_id=str(session_id),
            field=spec.name,
        )
    except RegistryError as error:
        return _failure(error, field=field, tool="push_field", session_id=session_id,
                        session=session)
    except bulk_transport.TransportError as error:
        return _transport_failure(
            error, field=field, tool="push_field", session_id=session_id, session=session,
            spec=None,
        )
    record = build_metadata(
        spec,
        None,
        session_id=str(session_id),
        backend=str(getattr(resolved, "backend", "")),
        tool="push_field",
        inputs=(make_handle(session_id, spec.name),),
        scf_step=scf_step,
        kpoint=kpoint,
        kappa=kappa,
        spin=int(spin),
        diagnostics={
            "transport_kind": descriptor["kind"],
            "transport_direction": descriptor["direction"],
            "deferred": True,
            "note": "写入发生在 agent 连接端点发送完成时：之后用 inspect_field 复核驻留值",
        },
        shape=None,
        inline=False,
    )
    record["transport"] = descriptor
    return record


#: 组 → 就绪位掩码位。位序取 :data:`adm.mcp._fields.GROUPS` 的登记序，与 wire 契约
#: ``adm.rpc.ops.READY_*``（setup=1, eigensolve=2, kb=4, rho=8, potential=16, forces=32）逐位相同。
#: 这里**不 import** ``adm.rpc``：其包 ``__init__`` 会拉 msgpack codec，而本层要在只装
#: numpy 的环境（如 abk-gpu）可用；"两处一致"由测试 ``test_ready_bits_match_wire`` 把守。
READY_BITS: dict[str, int] = {group: 1 << position for position, group in enumerate(GROUPS)}


def ready_mask_of(session: object) -> int:
    """就绪位掩码（与 wire 契约 ``READY_*`` 位一一对应，三轨同一套位；见 ``READY_BITS``）。"""
    return sum(int(bit) for group, bit in READY_BITS.items() if group_ready(session, group))


def _scalar_value(session: object, name: str) -> object:
    """标量属性 → JSON 友好值（numpy 标量就地转 Python；不做单位换算）。"""
    value = getattr(session, name)
    return value.item() if isinstance(value, np.generic) else value


def resident_handles(session: object, session_id: str) -> dict[str, str]:
    """本 session 当前可取的场句柄表（已就绪组 + 本轨可达 + 非内部场）。

    GPU 的 ``potential_g`` 无公开 reader，静态跳过。

    GPU/MPI 的 ``pwproj_p`` 另需映射已建立且置换表覆盖全 pwproj 列块（共享判据
    :func:`adm.session._pwproj.pwproj_p_readable`）：缺视图不发布，显式读仍按原拒绝。
    """
    backend = str(getattr(session, "backend", ""))
    handles: dict[str, str] = {}
    for spec in exposed_fields():
        if not (reachable(spec, backend) and group_ready(session, spec.group)):
            continue
        if spec.name in NO_PUBLIC_READER_FIELDS:
            continue
        if spec.name == "pwproj_p" and backend in (GPU, MPI):
            # 惰性 import：避免 adm.mcp 导入期拉 adm.session 的重依赖。
            from adm.session._pwproj import pwproj_p_readable  # noqa: PLC0415

            if not pwproj_p_readable(session):
                continue
        handles[spec.name] = make_handle(session_id, spec.name)
    return handles


def session_status(
    session_id: str, *, scf_step: int | None = None, registry: SessionRegistry | None = None
) -> dict:
    """会话状态：**21 标量 + 就绪位 + 诊断 + 可取场句柄表**（21 视图/20 push/21 标量的折叠入口）。

    参数：
        session_id: 会话 id。
        scf_step: 调用方的自洽轮次记账（进 ``context``；本层不解释它）。
        registry: 会话表（缺省进程级表）。

    返回：metadata dict，其中 ``scalars`` 是 21 项（``n_threads`` / ``closed`` / 三个网格边长 /
    ``volume`` Bohr³ / ``nk`` / ``nband`` / ``expansion_factor`` / ``kb_rank`` /
    ``nplane_local`` / ``ng_local_density`` / 6 个就绪位 / ``forces_natom`` /
    ``forces_nspecies`` / ``forces_cutoff_rho_hartree`` Hartree）；``ready_mask`` 是 6 位掩码；
    ``diagnostics`` 带 ``backend`` / ``residency_bytes``（byte，内存/显存预算）/ ``n_ranks``
    （并行 rank 数，threads/gpu 恒 1）/ ``transport``（bulk 通道能力表：shm 可用性+容量、
    socket 监听目录；agent 据此决定 ``inspect_field(transport=...)`` 走哪条）；
    ``handles`` 是当前可取的场句柄表；``expression`` 是算符表达式视图（项名/kind/顺序/每项契约/
    ``is_default`` / ``act_path`` = ``fast-path`` 或 ``reference-composition``；ADR-0046 D2）。
    """
    table = default_registry() if registry is None else registry
    session = table.find(session_id)
    if session is None:
        error = RegistryError(UNKNOWN_SESSION, f"session {session_id!r} 不在本 registry")
        return _failure(
            error, field="session_status", tool="session_status", session_id=session_id, session=None
        )
    if bool(getattr(session, "closed", False)):
        # 21 标量里的驻留量（ngrid/nplane_local/体积…）在 clean 之后不可读 ⇒ 先判生命周期，
        # 否则 status 会抛 RuntimeError 而不是回错误 metadata。
        error = RegistryError(
            SESSION_CLOSED,
            f"session {session_id!r} 已 close（驻留资源已释放、标量不可读）："
            "threads/gpu 可再 setup() 重开，mpi 轨 close 后不可复用（须新开会话）",
        )
        return _failure(
            error, field="session_status", tool="session_status", session_id=session_id, session=session
        )
    backend = str(getattr(session, "backend", ""))
    return {
        "schema_version": SCHEMA_VERSION,
        "quantity": "session_status",
        "symbol": "",
        "physical_description": (
            "会话状态：21 标量 + 就绪位 + 内存/并行诊断 + 可取场句柄 + 算符表达式视图"
        ),
        "units": "",
        "format": {},
        "context": {
            "session_id": str(session_id),
            "backend": backend,
            "scf_step": scf_step,
            "kpoint": None,
            "kappa": None,
            "spin": 0,
            "view_semantics": VIEW_SEMANTICS.get(backend, ""),
        },
        "provenance": {"tool": "session_status", "inputs": []},
        "diagnostics": {
            "backend": backend,
            "residency_bytes": resident_bytes(session),
            "n_ranks": int(session.n_ranks),
            "transport": bulk_transport.probe(),
        },
        "affordances": hint_entries(
            ("setup", "allocate_eigensolve", "allocate_rho", "inspect_field", "clean")
        ),
        "scalars": {name: _scalar_value(session, name) for name in SCALAR_NAMES},
        "ready_mask": ready_mask_of(session),
        "handles": resident_handles(session, str(session_id)),
        "expression": session.expression_view(),
        "data": None,
    }
