"""server 侧值平面：caller-owned 数组槽 + 备料产物槽 + 句柄解析（16c-3）。

**为什么需要它**：schema §1 规定大数组绝不走 JSON，agent 在 tool 之间传 ``buf://`` 句柄。驻留场由
:mod:`adm.mcp._data` 的 field registry 兜着，但 F-ORCH 的**逐轮编排**还长生两类"大数组"：

1. **caller-owned 数组**——ρ_in / ρ_out / ρ_next、混合历史、NLCC 芯密度。它们按定义**不驻留**
   （``accumulate_rho`` 的 docstring：驻留 ``rho_grid()`` 每 k 被覆盖写，不能当累加器），却有
   ``npt`` 级体量；agent 的循环变量必须存在**某处**，故这里给一份会话内槽
   （``buf://session/<id>/<name>``，与驻留句柄同一 scheme、同一 :func:`adm.mcp.make_handle`）。
2. **备料产物**——赝势袋（UPF dict + 径向表）、MP k 网格、G 基组。备料是 setup **之前**的纯函数
   （不持 session），产物却是 KB 级 dict；每次 tool 调用重传一遍 JSON 既浪费又失真，故进程内备料槽
   （``buf://prep/<name>``）回句柄。

三条口径：

- **同名覆盖**：会话槽按名字存**一个**数组，重写即换值。循环变量每代复用同一名字（``rho_in`` /
  ``rho_out``）是**特性**：会话内槽不随迭代无界增长；混合历史里对旧数组的引用由 ``mix_rho`` 的
  history 列表持有（caller-owned 语义不变，见 ``adm.session`` 同名原语 docstring）。
- **C-order 契约**：会话槽里存的是 caller-owned **C-order 全网格**数组（``adm.session`` 归约原语
  的入参口径）。驻留视图是布局行序，两边的桥接只在**写回驻留**时做（:func:`bridge_to_layout`）；
  把驻留字段句柄当数组入参一律报错（见 :data:`RESIDENT_AS_ARG`），免得静默错序。
- **不 import mcp/pydantic**：本层是纯 numpy + 既有 registry，可在最小环境（abk-py）测试。

进程内单例（:func:`book` / :func:`prep_book`）与 :class:`adm.mcp.SessionRegistry` 的缺省表同理：
schema §3 规定"一进程一表"，server 是常驻进程，槽表必须跟着进程活；测试用 :func:`reset` 收尾。
"""

from __future__ import annotations

import numpy as np

from .. import bulk_transport as _transport

from ._fields import NPT, NPT3, SPACE_REAL, FIELDS
from ._registry import BAD_HANDLE, RegistryError, make_handle, parse_handle

#: 备料产物的句柄前缀（进程内、与 session 无关：备料是 setup 之前的纯数据）。
PREP_PREFIX = "buf://prep/"

#: bulk transport 载荷键（ADR-0046 D3）：``{"shm": "<段名>"}`` / ``{"socket": true}``。
#: 只被 ``push_field`` 接受（其余数组入参仍要会话槽句柄或内联载荷）。
#: 常量本身归 ``adm.bulk_transport``（client 与 server 共用的载荷契约），此处只重导出名字。
SHM_KEY = _transport.SHM_KEY
SOCKET_KEY = _transport.SOCKET_KEY

#: 把驻留**字段**句柄当数组入参的错误 code（布局行序 ≠ caller-owned C-order，禁静默换序）。
RESIDENT_AS_ARG = "resident_field_as_argument"
#: 名字在会话槽表里不存在（拼错/已 clean/跨 session）的错误 code。
MISSING_VALUE = "missing_scratch_value"
#: 数值/形状不合法的错误 code（tool 边界的入参校验）。
BAD_ARGUMENT = "bad_argument"


class ValueBook:
    """``session_id → 名字 → caller-owned 数组``（server 进程内；``close`` 即丢）。"""

    def __init__(self) -> None:
        self._slots: dict[str, dict[str, np.ndarray]] = {}

    def slots(self, session_id: str) -> dict[str, np.ndarray]:
        """该会话的槽表（惰性建；空表也返回 dict，不返回 None）。"""
        return self._slots.setdefault(str(session_id), {})

    def put(self, session_id: str, name: str, values: object) -> str:
        """存一个数组并回句柄（同名覆盖：旧数组对象若仍被历史引用则照旧活着）。"""
        array = np.asarray(values)
        self.slots(session_id)[str(name)] = array
        return make_handle(session_id, str(name))

    def get(self, session_id: str, name: str) -> np.ndarray:
        """按名字取数组；不存在即 :class:`RegistryError`（不静默造零缓冲）。"""
        try:
            return self.slots(session_id)[str(name)]
        except KeyError as error:
            available = sorted(self.slots(session_id))
            raise RegistryError(
                MISSING_VALUE,
                f"会话 {session_id!r} 没有 caller-owned 值 {name!r}（现有：{available}）："
                "它由 init_rho_from_atomic / accumulate_rho / mix_rho 等原语回传，先调它们",
            ) from error

    def names(self, session_id: str) -> tuple[str, ...]:
        """该会话的槽名（登记序）。"""
        return tuple(self.slots(session_id))

    def nbytes(self, session_id: str) -> int:
        """该会话 caller-owned 槽的总字节数（内存预算诊断，不是物理量）。"""
        return sum(int(array.nbytes) for array in self.slots(session_id).values())

    def drop(self, session_id: str) -> None:
        """丢弃该会话的全部槽（``clean`` / ``close`` 时调；幂等）。"""
        self._slots.pop(str(session_id), None)


class PrepBook:
    """备料产物槽：``buf://prep/<kind><n>`` → 原样对象（dict / ndarray / 列表）。"""

    def __init__(self) -> None:
        self._items: dict[str, object] = {}
        self._serial = 0

    def put(self, kind: str, item: object) -> str:
        """登记一个备料产物并回句柄（名 = ``<kind><序号>``，序号单调，不复用）。"""
        self._serial += 1
        name = f"{kind}{self._serial}"
        self._items[name] = item
        return PREP_PREFIX + name

    def get(self, reference: str) -> object:
        """按句柄取产物；未登记即 :class:`RegistryError`。"""
        name = str(reference)[len(PREP_PREFIX):]
        try:
            return self._items[name]
        except KeyError as error:
            raise RegistryError(
                MISSING_VALUE,
                f"未登记的备料产物 {reference!r}：先调 read_upf / make_mp_kmesh / generate_gbas_k",
            ) from error

    def names(self) -> tuple[str, ...]:
        """已登记产物名（登记序）。"""
        return tuple(self._items)

    def clear(self) -> None:
        """清空（server 收尾/测试用）。"""
        self._items.clear()


#: 进程级槽表（与 schema §3「一进程一表」同一条理由；测试用 :func:`reset` 收尾）。
_BOOK = ValueBook()
_PREP = PrepBook()


def book() -> ValueBook:
    """本进程的会话槽表（server 用；测试可在用例末尾 :func:`reset`）。"""
    return _BOOK


def prep_book() -> PrepBook:
    """本进程的备料槽表。"""
    return _PREP


def reset() -> None:
    """清空两张槽表（测试收尾；不影响驻留 registry）。"""
    _BOOK._slots.clear()
    _PREP.clear()


def is_handle(reference: object) -> bool:
    """是不是 ``buf://`` 句柄（驻留字段 / 会话槽 / 备料产物三者共用 scheme 前缀）。"""
    return isinstance(reference, str) and reference.startswith("buf://")


def transport_payload(data: object) -> tuple[str, dict] | None:
    """识别 bulk transport 载荷（ADR-0046 D3）：``("shm", {…})`` / ``("socket", {…})`` / ``None``。

    只认两种形状——``{"shm": "<段名>", "shape": …, "dtype": …}``（agent 自建段引用）与
    ``{"socket": true}``（socket 模式，tool 回 endpoint+token 后 agent 连接发送）。
    其余 dict（含既有 ``{"real": …, "imag": …}`` 内联）原样返回 ``None``，走既有路径。
    """
    if not isinstance(data, dict) or not data:
        return None
    if SHM_KEY in data:
        return "shm", dict(data)
    if data.get(SOCKET_KEY) is True or str(data.get("transport", "")) == "socket":
        return "socket", dict(data)
    return None


def array_payload(values: object) -> np.ndarray:
    """JSON 载荷 → numpy：普通嵌套列表直转；``{"real": …, "imag": …}`` 还原复数（内联格式的逆）。"""
    if isinstance(values, dict):
        if SHM_KEY in values or SOCKET_KEY in values:
            raise RegistryError(
                BAD_ARGUMENT,
                "bulk transport 载荷（{shm}/{socket}）只被 push_field 接受：其它原语的数组入参"
                "请用会话槽句柄或内联 {real, imag} / 嵌套列表",
            )
        real = np.asarray(values.get("real", []), dtype=np.float64)
        imag = np.asarray(values.get("imag", []), dtype=np.float64)
        if real.shape != imag.shape:
            raise RegistryError(
                BAD_ARGUMENT,
                f"复数内联载荷 real{real.shape} 与 imag{imag.shape} 形状不符（同一 shape 成对给）",
            )
        return real + 1j * imag
    return np.asarray(values)


def bridge_to_layout(values: object, spec: object, session: object) -> np.ndarray:
    """caller-owned C-order 全网格 → 该场**驻留布局行序**（只对 npt 形状；其余原样）。

    方向合同（ADR-0076 D1）：实空间驻留槽是 C++ density slab，C-order→slab 写向 =
    ``scatter_rows(C_order, density_rows, npt)``；倒空间驻留行序是「行 j → C-order 下标
    ``density_g_rows[j]``」，C-order→行序写向 = ``gather_rows(C_order, density_g_rows)``。两表
    索引方向相反（``density_rows`` 是 C-order 行→slab 偏移），不可互换。会话槽存的是
    ``adm.session`` 归约原语口径的 C-order 全网格；``push_field`` 收会话槽句柄时必须过这一道桥，
    否则数值会静默错序（非立方网格立刻错，立方网格看起来像"某个别处的 bug"）。
    """
    from adm.session import density_g_rows, density_rows, gather_rows, scatter_rows

    if spec.shape not in (NPT, NPT3):
        return np.asarray(values)
    if spec.space == SPACE_REAL:
        rows = density_rows(session)
        return np.asarray(scatter_rows(np.asarray(values), rows, int(np.asarray(rows).size)))
    return np.asarray(gather_rows(np.asarray(values), density_g_rows(session)))


def resolve_array(
    reference: object,
    session_id: str,
    *,
    from_resident: bool = False,
    index: int | None = None,
) -> np.ndarray:
    """数组入参解析：会话槽句柄 / 备料产物 / 内联载荷；``None`` 原样返回。

    ``from_resident=True`` 时**允许**驻留字段句柄（``push_field`` 的同名回环场景，值按该场自己的
    布局行序解释）；否则驻留句柄报 :data:`RESIDENT_AS_ARG`——原语入参是 C-order caller-owned
    数组，静默接受布局行序会让物理量错序。
    """
    if reference is None:
        return None
    if not is_handle(reference):
        return array_payload(reference)
    text = str(reference)
    if text.startswith(PREP_PREFIX):
        return np.asarray(_PREP.get(text))
    owner, name = parse_handle(text)
    if owner != str(session_id):
        raise RegistryError(
            BAD_HANDLE,
            f"句柄 {text!r} 属于 session {owner!r}，但本次调用是 session {session_id!r}"
            "（跨 session 句柄非法：在同一会话里取值，或重跑产出它的原语）",
        )
    if name in FIELDS:
        field = FIELDS[name]
        if from_resident:
            return _read_resident(session_id, name, index)
        raise RegistryError(
            RESIDENT_AS_ARG,
            f"{name!r} 是驻留字段（布局行序 {field.layout}），原语入参要的是 caller-owned "
            "C-order 全网格：用 init_rho_from_atomic / accumulate_rho / mix_rho 回传的会话槽句柄",
        )
    return _BOOK.get(session_id, name)


def resolve_channels(
    reference: object, session_id: str, *, from_resident: bool = False
) -> list[list[np.ndarray]] | None:
    """``[ispin][ik]`` 嵌套数组/句柄 → 逐通道逐 k 数组（薄解析；``None`` 原样返回）。"""
    if reference is None:
        return None
    return [
        [np.asarray(resolve_array(item, session_id, from_resident=from_resident)) for item in channel]
        for channel in reference
    ]


def spin_energy_kwargs(
    session_id: str,
    *,
    wfc_by_channel: object,
    evals_by_channel: object,
    nspin: int,
    vxc_grid: object,
) -> dict:
    """``calc_energy`` 的 ``nspin=2`` 基本门可选透传（薄解析，无公式；缺省返回空 dict）。"""
    extra: dict = {}
    if wfc_by_channel is not None:
        extra["wfc_by_channel"] = resolve_channels(wfc_by_channel, session_id)
    if evals_by_channel is not None:
        extra["evals_by_channel"] = resolve_channels(evals_by_channel, session_id)
    if int(nspin) != 1:
        extra["nspin"] = int(nspin)
    if vxc_grid is not None:
        extra["vxc_grid"] = resolve_array(vxc_grid, session_id)
    return extra


def force_wfc_kwargs(session_id: str, wfc_by_channel: object) -> dict:
    """``forces`` 的逐通道 ``wfc_by_channel`` 可选透传（每项 ``(n_occ_ispin, ng)``）。"""
    if wfc_by_channel is None:
        return {}
    return {
        "wfc_by_channel": [
            np.asarray(resolve_array(item, session_id, from_resident=True))
            for item in wfc_by_channel
        ]
    }


def resolve_kweights(reference: object, session_id: str) -> np.ndarray:
    """装配原语的 k 权重入参：**必填**（漏传/``None`` 即 :data:`BAD_ARGUMENT`，禁静默 NaN）。

    ``resolve_array(None)`` 原样返回 ``None``，下游 ``np.asarray(None, dtype=float64)`` 会变成
    ``nan``（坏值传播，不是等权回退）——分配/能量/力/应力五个装配 tool 在入口统一走本函数：
    权重要么来自 ``make_mp_kmesh`` / ``calc_ir_kpoints`` 的 ``weights``（内联），要么来自会话槽/
    备料句柄；缺省不猜等权。
    """
    if reference is None:
        raise RegistryError(
            BAD_ARGUMENT,
            "kweights 必填（(nk,) 权重，Σw=1）：传 make_mp_kmesh 或 calc_ir_kpoints 回传的 weights"
            "（内联列表或 buf://prep/... 句柄）——不做缺省等权回退，也不接受 None",
        )
    return np.asarray(resolve_array(reference, session_id), dtype=np.float64).reshape(-1)


def _read_resident(session_id: str, name: str, index: int | None) -> np.ndarray:
    """按字段名读取驻留场（``push_field`` 的同名回环语义：值落在该场的布局行序）。"""
    from adm.mcp._data import read_field
    from adm.mcp._registry import default_registry

    session, spec = default_registry().resolve(session_id, name)
    return np.asarray(read_field(session, spec, index))
