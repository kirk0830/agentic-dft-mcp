"""算符表达式（``OperatorExpression``）：会话级算符和的声明 + act 求值（ADR-0046 D2）。

**语法只有加号**：``H = K + Vloc + Vh + Vxc + KB``。表达式是**会话状态数据**
（type-register T018），可 inspect / 增删项 / 重置；**求值边界是 act**——act 由既有 ``hpsi``
原语承担（签名不变，语义 = 求值当前表达式），编辑本身不做任何数值（惰性）。

**默认表达式 = 整段委托**（:data:`ACT_PATH_DEFAULT`）：先 ``potential_grid()`` 合并势
（G 空间左结合 ``(vh+vxc)+vloc`` 单次 IFFT），再既有薄 sum ``kinetic → potential → kb``
——三轨**逐位**等于 wave-9 之前的 ``hpsi``。禁拆三个独立势项各做 FFT 往返（浮点结合律会
破坏逐位；默认融合是 kernel 职权，ADR-0046 D2 fusion 边界澄清）。

**非默认表达式 = kernel numpy 参考组合**（:data:`ACT_PATH_REFERENCE`，:func:`compose_hpsi`）：
host 侧取操作数（``psi`` / ``kinetic(ik)`` / ``vloc_g`` / ``vh_g`` / ``vxc_grid`` / ``kb_p`` /
``kb_c_block``（逐物种块 + 块列偏移）/ 网格 / 体积），复用 :mod:`adm.scf.hamiltonian` 的**参考核**（只读复用，禁改公式）：
动能 = G 空间对角乘；剩余势项按**项序左结合**在 G 空间求和后**单次** FFT 往返；KB = 矩阵自由
GEMV 三明治。数值 ≠ 快路径（多 FFT 往返）⇒ 自身对照容差 1e-12，**要逐位请 ``reset`` 回默认**。
三轨同构：操作数经各轨既有读路径（threads 零拷贝视图 / gpu ``asnumpy`` 快照 / mpi
``FETCH_FIELD`` 归并），结果写回 ``hpsi`` 输出槽；**零新 wire op、零 C++ 改动**（项级服务端
快路径属 wave-9/20d 性能工程）。

**词汇**：内置五项 ``kinetic`` / ``vloc`` / ``vh`` / ``vxc`` / ``kb``（契约表
:data:`BUILTIN_KINDS` 是项级五要素 metadata 的**单一来源**）；项名唯一；同一 kind 可重复出现
（加法语义下即该项的倍数）。**自定义项**（``kind="custom"``，agent 自写代码叶子）的契约声明与
两轮 act 校验在 :mod:`adm.session._expression_custom`（wave-9/20c）：server 只持名字 + 契约，
代码永不进 server；含自定义项时 act 是两轮协议（phase 1 导出操作数 + pending，phase 2 收贡献
按项序左结合累加）。

**状态归属**：本模块只有 :class:`OperatorExpression`（纯 Python 状态）与 free function
（参考组合）；各 backend session 的 ``__init__`` 持一份 ``self._expression``，
:class:`ExpressionOps` 是**不持状态**的 mixin（与 T015 同纪律），act 分派落在各轨自己的
``hpsi`` 里（默认分支逐字保留既有调用）。

**声明式结构快路径**（wave-9/20d，ADR-0046 D5）：自定义项契约可扩 ``structure``（首期
``g_diagonal`` = ``table(G)·ψ`` 对角乘，表驻留在本对象的 ``_tables``）。结构项是**数据声明**，
server 侧直接执行 ⇒ 含它的表达式 act **单轮完成**（无 awaiting、无 client 往返；GPU 轨交
``_structured_diag`` 在 device 上乘）。逐项 act 次数/耗时记在 ``_meter``（:mod:`adm.session._metering`），
``performance_report`` 消费它。
"""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from . import _metering
from ._expression_compose import POTENTIAL_KINDS, compose_hpsi
from ._expression_custom import (
    CUSTOM_KIND,
    GROUP_OF_OPERAND,
    STRUCTURES,
    ContractViolation,
    accumulate,
    parse_custom_contract,
    pending_view,
    require_pending,
    signature_of,
    start_pending,
    structured_contribution,
    validate_contributions,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

__all__ = [
    "ACT_DESCRIPTION",
    "ACT_PATH_DEFAULT",
    "ACT_PATH_REFERENCE",
    "BUILTIN_KINDS",
    "DEFAULT_ITEMS",
    "ExpressionOps",
    "OperatorExpression",
    "POTENTIAL_KINDS",
    "compose_hpsi",
    "contract_of",
]

#: act 路径标签（进 ``session_status`` 诊断）。
ACT_PATH_DEFAULT = "fast-path"
ACT_PATH_REFERENCE = "reference-composition"

#: act 路径的物理说明（进表达式视图；agent 据此决定要不要逐位）。
ACT_DESCRIPTION = (
    "默认表达式 = fast-path：整段委托既有 hpsi（potential_grid() 合并势 → G 空间左结合 "
    "(vh+vxc)+vloc 单次 IFFT → 薄 sum kinetic→potential→kb），三轨逐位。"
    "非默认表达式 = reference-composition：host numpy 参考组合（复用 adm.scf.hamiltonian "
    "参考核；势项按项序左结合后单次 FFT 往返），数值与快路径不等（多 FFT 往返）。"
    "声明 structure 的项（如 g_diagonal）由 server 侧单轮执行（无 awaiting、无 client 往返）。"
    "要逐位请 op='reset' 回默认表达式。"
)

#: 势项 kind：G 空间左结合求和后**单次** FFT 往返（默认表达的融合快路径正是这三项合一）。
POTENTIAL_KINDS: tuple[str, ...] = ("vloc", "vh", "vxc")

#: 默认表达式的项（项名, kind）与项序 = 物理视图 ``[K, Vloc, Vh, Vxc, KB]``（introspection 用）。
DEFAULT_ITEMS: tuple[tuple[str, str], ...] = (
    ("kinetic", "kinetic"),
    ("vloc", "vloc"),
    ("vh", "vh"),
    ("vxc", "vxc"),
    ("kb", "kb"),
)

#: 内置 kind → 项契约记录（五要素 metadata + 操作数名 + act 动作；MCP/type-register 的单一来源）。
BUILTIN_KINDS: dict[str, dict[str, object]] = {
    "kinetic": {
        "quantity": "kinetic_operator",
        "symbol": "T",
        "physical_description": (
            "动能算符 −∇²/2 的 G 表象对角作用：|G+k|²/2 逐 G 相乘（含 k 偏移，无 FFT）"
        ),
        "units": "Hartree",
        "format": {
            "dtype": "float64",
            "shape": ["ng_w(ik)"],
            "layout": "reciprocal wave-sphere rows（球内逐行，与 wfc(ik) 同一行序）",
        },
        "operands": ["kinetic(ik)"],
        "act": "g_space_diagonal_multiply",
    },
    "vloc": {
        "quantity": "local_pseudopotential_operator",
        "symbol": "V_loc",
        "physical_description": (
            "局域赝势算符：V_loc(G) 与其余势项在 G 空间左结合求和后经单次 FFT 往返在实空间对角作用"
        ),
        "units": "Hartree",
        "format": {
            "dtype": "complex128",
            "shape": ["npt"],
            "layout": "reciprocal full padded grid（density 倒空间行序）",
            "normalization": "fftn/npt 约定（同 fft_grid_to_g，V(G) 即连续傅里叶系数）",
        },
        "operands": ["vloc_g"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
    },
    "vh": {
        "quantity": "hartree_operator",
        "symbol": "V_H",
        "physical_description": "Hartree 势算符（价密度经 Poisson 解 ρ(G)/G²；自旋通道共享同一份）",
        "units": "Hartree",
        "format": {
            "dtype": "complex128",
            "shape": ["npt"],
            "layout": "reciprocal full padded grid（density 倒空间行序）",
            "normalization": "fftn/npt 约定（同 fft_grid_to_g）",
        },
        "operands": ["vh_g"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
    },
    "vxc": {
        "quantity": "xc_operator",
        "symbol": "V_xc",
        "physical_description": (
            "XC 势算符（驻留实空间 v_xc(r)，经 fft_grid_to_g 升到 G 空间参与求和；"
            "自旋时是当前写进驻留槽的通道）"
        ),
        "units": "Hartree",
        "format": {
            "dtype": "float64",
            "shape": ["npt"],
            "layout": "real-space full padded grid（density 实空间行序）→ fft_grid_to_g",
            "normalization": "v_xc(r) 为每粒子 Hartree；G 空间系数 fftn/npt",
        },
        "operands": ["vxc_grid"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
    },
    "kb": {
        "quantity": "nonlocal_kb_operator",
        "symbol": "V_KB",
        "physical_description": (
            "KB 非局域算符（矩阵自由 GEMV 三明治 P·(C·(P†ψ))/Ω，永不构造 ng×ng 稠密块）"
        ),
        "units": "Hartree",
        "format": {
            "dtype": "complex128（P）/ float64（D_κ 块）",
            "shape": ["(ng_w(ik), kb_rank)", "(rank_κ, rank_κ) 逐物种块"],
            "layout": (
                "projectors 球内逐行（同 wfc 行序）；coupling 逐物种块（块列偏移取 "
                "kb_c_block_offsets，跨物种块外恒 0 不物化）"
            ),
        },
        "operands": ["kb_p(ik)", "kb_c_block(kappa)", "volume"],
        "act": "matrix_free_gemv_sandwich",
    },
}

#: kind → 加法组（同组在一次 act 里只做一次算符作用：三势共享一次 FFT 往返）。
_GROUP_OF: dict[str, str] = {
    "kinetic": "kinetic",
    "vloc": "potential",
    "vh": "potential",
    "vxc": "potential",
    "kb": "kb",
}


def contract_of(kind: str) -> dict[str, object]:
    """kind → 项契约记录（五要素 metadata + 操作数名 + act 动作）；未知 kind 显式报错。"""
    key = str(kind)
    record = BUILTIN_KINDS.get(key)
    if record is not None:
        return dict(record)
    if key == CUSTOM_KIND:
        raise ValueError(
            "kind='custom' 需要 contract 声明：用 edit_operator_expression(op='add', name=..., "
            "kind='custom', contract={inputs, output}) 注册自定义项（wave-9/20c 两轮 client 执行环；"
            "代码永不进 server）。内置五项：" + " / ".join(BUILTIN_KINDS)
        )
    raise ValueError(
        f"未知算符 kind {key!r}：只支持内置五项 {', '.join(BUILTIN_KINDS)}"
        "（自定义项用 kind='custom' + contract 声明，属 wave-9/20c）"
    )


class OperatorExpression:
    """算符和表达式：有序项列表 + 每项契约记录（type-register T018；ADR-0046 D2）。

    契约：**只加号**；项名唯一；内置 kind 封闭五项；构造/编辑是声明式的（**惰性**，求值发生在
    session 的 ``hpsi``）；默认项序 = ``[K, Vloc, Vh, Vxc, KB]``；``reset()`` 回默认（逐位回
    快路径）。不提任何数值：本对象不 own 缓冲、不缓存 act 结果。
    """

    def __init__(self, items: Sequence[tuple[str, str]] | None = None) -> None:
        self._items: list[dict[str, object]] = []
        #: 结构项的对角表（项名 → ndarray；驻留内存，**不进** JSON metadata，只留 handle/shape/dtype）
        self._tables: dict[str, np.ndarray] = {}
        #: 逐项 act 计量（wave-9/20d；``clean`` 清零，见 :func:`adm.session._metering.clear_meter`）
        self._meter: dict = _metering.new_meter()
        for name, kind in DEFAULT_ITEMS if items is None else items:
            self._items.append(self._record(name, kind))

    # ---- 读取 ---------------------------------------------------------------------
    @property
    def names(self) -> tuple[str, ...]:
        """项名按项序（``hpsi`` 的 act 按此序组合）。"""
        return tuple(str(item["name"]) for item in self._items)

    @property
    def kinds(self) -> tuple[str, ...]:
        """kind 按项序（含重复：同一 kind 出现 n 次即该项的 n 倍）。"""
        return tuple(str(item["kind"]) for item in self._items)

    @property
    def builtin_kinds(self) -> tuple[str, ...]:
        """内置 kind 按项序（自定义项**不在其中**：它们走两轮协议的贡献累加）。"""
        return tuple(kind for kind in self.kinds if kind in BUILTIN_KINDS)

    @property
    def builtin_names(self) -> tuple[str, ...]:
        """内置项名按项序（与 :attr:`builtin_kinds` **逐位对应**：组合计时的项归因用）。"""
        return tuple(str(item["name"]) for item in self._items if str(item["kind"]) in BUILTIN_KINDS)

    @property
    def custom_items(self) -> tuple[dict[str, object], ...]:
        """**两轮协议**的自定义项记录按项序（``order`` = 表达式序号；结构项不在其中）。"""
        records: list[dict[str, object]] = []
        for order, item in enumerate(self._items):
            if str(item["kind"]) == CUSTOM_KIND and not item.get("structure"):
                record = dict(item)
                record["order"] = order
                records.append(record)
        return tuple(records)

    def structured_entries(self) -> tuple[tuple[dict[str, object], np.ndarray], ...]:
        """结构快路径项 ``(记录, 对角表)`` 按项序（server 侧单轮执行；表不进 metadata）。"""
        entries: list[tuple[dict[str, object], np.ndarray]] = []
        for order, item in enumerate(self._items):
            if item.get("structure"):
                record = dict(item)
                record["order"] = order
                entries.append((record, self._tables[str(item["name"])]))
        return tuple(entries)

    @property
    def is_default(self) -> bool:
        """是否逐项等于默认表达式（项名与 kind 同时相等；默认 ⇒ act 整段委托、逐位）。"""
        return tuple((str(item["name"]), str(item["kind"])) for item in self._items) == DEFAULT_ITEMS

    def describe(self) -> dict[str, object]:
        """自描述视图：项名/kind/顺序/每项契约/是否默认/act 路径（MCP 与 ``session_status`` 共用）。"""
        items: list[dict[str, object]] = []
        for order, item in enumerate(self._items):
            record = dict(item)
            record["order"] = order
            items.append(record)
        return {
            "items": items,
            "names": list(self.names),
            "kinds": list(self.kinds),
            "is_default": self.is_default,
            "act_path": ACT_PATH_DEFAULT if self.is_default else ACT_PATH_REFERENCE,
            "act_description": ACT_DESCRIPTION,
            "default_names": [name for name, _kind in DEFAULT_ITEMS],
            "builtin_kinds": list(BUILTIN_KINDS),
            "custom_kind_support": (
                "wave-9/20c：kind='custom' + contract 声明（inputs/output 契约，两轮 client 执行环，"
                "代码永不进 server）"
            ),
            "structure_support": (
                "wave-9/20d：contract 加 structure 声明即 server 侧单轮执行（本期 "
                f"{', '.join(STRUCTURES)}；表驻留会话槽；其余结构类在 backlog）"
            ),
            "structures": list(STRUCTURES),
        }

    # ---- 编辑（声明式、惰性：只改项列表，不触发求值） -------------------------------
    def add(
        self,
        name: str,
        kind: str,
        contract: Mapping[str, object] | None = None,
        table: object = None,
    ) -> OperatorExpression:
        """追加一项（项名唯一；内置五项，或 ``kind='custom'`` + 契约/结构声明）——只改声明。"""
        self._items.append(self._record(name, kind, contract, table))
        return self

    def remove(self, name: str) -> OperatorExpression:
        """按项名删一项；不知道名/删到空一律显式报错（空和的 ``Hψ`` 恒零，不静默给出）。"""
        key = str(name).strip()
        keep = [item for item in self._items if str(item["name"]) != key]
        if len(keep) == len(self._items):
            raise ValueError(f"表达式里没有项 {key!r}（现有：{', '.join(self.names)}）")
        if not keep:
            raise ValueError(
                "不能删到空表达式：空算符和的 Hψ 恒为零（无物理意义）；要回默认表达式请 op='reset'"
            )
        self._items = keep
        self._tables.pop(key, None)
        return self

    def reset(self) -> OperatorExpression:
        """回默认表达式 ``[K, Vloc, Vh, Vxc, KB]``（默认 ⇒ act 整段委托现 ``hpsi``，逐位）。"""
        self._items = []
        self._tables.clear()
        for name, kind in DEFAULT_ITEMS:
            self._items.append(self._record(name, kind))
        return self

    # ---- 内部 ---------------------------------------------------------------------
    def _record(
        self,
        name: str,
        kind: str,
        contract: Mapping[str, object] | None = None,
        table: object = None,
    ) -> dict[str, object]:
        key = str(name).strip()
        if not key:
            raise ValueError("项名不能为空（op='add' 需要 name，且项名唯一）")
        if key in self.names:
            raise ValueError(
                f"项名 {key!r} 已存在（项名唯一）：要改该项请先 op='remove' 再 op='add'"
            )
        if str(kind) == CUSTOM_KIND:
            record = parse_custom_contract(key, contract, table)
            if record.get("structure"):
                self._tables[key] = np.asarray(table)
        else:
            if contract is not None or table is not None:
                raise ValueError(
                    f"只有 kind='custom' 接受 contract/structure 声明（内置 kind {str(kind)!r} 的契约"
                    "固定，见 contract_of）；自定义项要声明 inputs/output（或 structure + table）"
                )
            record = contract_of(kind)
        record["name"] = key
        record["kind"] = str(kind)
        return record


#: kind → act 需要的 allocate 组（非默认 act 取的是**驻留操作数**，不是现算的）。
_KIND_GROUP: dict[str, str] = {
    "kinetic": "eigensolve",
    "vloc": "potential",
    "vh": "potential",
    "vxc": "potential",
    "kb": "kb",
}


class ExpressionOps:
    """会话级算符表达式原语 mixin（视图 / 编辑 / act 分派；三轨同形，**不持状态**）。

    运行期依赖（``closed`` / 三就绪位 / ``volume`` / 视图访问器 / ``_expression_store`` / pending
    槽 ``_expression_pending``）由各 backend session 提供——mixin 只声明依赖、不复制实现（与
    ``_mpi/hotops.py`` 同一纪律）。
    """

    if TYPE_CHECKING:  # pragma: no cover - 运行期由 MpiSession / GpuSession / ThreadsSession 提供
        _expression: OperatorExpression
        _expression_pending: dict[str, object] | None
        closed: bool
        eigensolve_ready: bool
        kb_ready: bool
        potential_ready: bool
        volume: float

        def wfc(self, ik: int) -> NDArray[np.complex128]: ...
        def kinetic(self, ik: int) -> NDArray[np.float64]: ...
        def kb_p(self, ik: int) -> NDArray[np.complex128]: ...
        def kb_c_block(self, kappa: int = 0) -> NDArray[np.float64]: ...
        @property
        def kb_c_block_count(self) -> int: ...
        def kb_c_block_offsets(self) -> list[int]: ...
        def vh_g(self) -> NDArray[np.complex128]: ...
        def vloc_g(self) -> NDArray[np.complex128]: ...
        def vxc_grid(self) -> NDArray[np.float64]: ...

    # ---- 读取 ---------------------------------------------------------------------
    @property
    def _pending(self) -> dict[str, object] | None:
        """自定义项 pending act（``getattr`` 兜底：只挂表达式状态的轻量宿主也能读视图）。"""
        return getattr(self, "_expression_pending", None)

    def expression_view(self) -> dict[str, object]:
        """当前算符表达式视图：项名 / kind / 顺序 / 每项契约 / 是否默认 / act 路径 / pending。

        表达式是**会话状态数据**（不触驻留资源）：``setup`` 之前也可读取与编辑。``is_default``
        为真时 act 走 fast-path（整段委托 ``hpsi``，逐位）；否则走 reference-composition
        （numpy 参考组合，数值与快路径不等，自身对照容差 1e-12）。含 ``kind='custom'`` 项时 act
        是两轮协议：``pending`` 非 ``None`` ⇒ 已做 phase 1、正等 agent 提交贡献（ADR-0046 D4）。
        """
        view = self._expression.describe()
        view["pending"] = pending_view(self._pending)
        return view

    # ---- 编辑（声明式、惰性：只改声明，求值发生在 hpsi） ---------------------------
    def edit_operator_expression(
        self,
        op: str,
        name: str | None = None,
        kind: str | None = None,
        contract: Mapping[str, object] | None = None,
        table: object = None,
    ) -> dict[str, object]:
        """编辑算符表达式（``op='add' | 'remove' | 'reset'``），返回编辑后的表达式视图。

        参数：
            op: ``add`` 追加一项（需 ``name`` + ``kind``）；``remove`` 按项名删一项（需 ``name``）；
                ``reset`` 回默认表达式 ``[K, Vloc, Vh, Vxc, KB]``（逐位回快路径）。
            name: 项名（唯一；默认项名 = ``kinetic`` / ``vloc`` / ``vh`` / ``vxc`` / ``kb``）。
            kind: ``kinetic`` / ``vloc`` / ``vh`` / ``vxc`` / ``kb``；或 ``custom``（agent 自写
                代码叶子，需 ``contract``：``inputs`` 场名列表 + ``output`` 的 shape/dtype/units/
                layout，见 :func:`adm.session._expression_custom.parse_custom_contract`）。
            contract: 仅 ``kind='custom'`` 使用；server 只存声明，代码永不进 server。加
                ``structure="g_diagonal"`` 即声明**结构快路径**（server 侧单轮执行，表经 ``table``）。
            table: 结构项的对角表（``g_diagonal`` 的 ``table(G)``，一维、长度 = ``ng_w(ik)``；
                MCP 层解析句柄/内联后传入；驻留本对象，不进 JSON metadata）。

        **编辑不改变任何驻留量、不触发求值**：下一次 ``hpsi`` 才按新表达式作用（act 是求值边界）。
        编辑/reset 使已存在的自定义项 pending act 失效（视图 ``pending_invalidated`` 注明）。
        契约违约（缺项/未知操作数/output 与 ``Hψ`` 不兼容）/ 非法 kind / 重名 / 未知项名 /
        删到空一律显式报错（空算符和的 ``Hψ`` 恒零，不静默给出）。
        """
        action = str(op).strip().lower()
        if action == "add":
            if name is None or kind is None:
                raise ValueError(
                    "op='add' 需要 name 与 kind（内置五项 kinetic/vloc/vh/vxc/kb；自定义项用 "
                    "kind='custom' + contract 声明，或 contract 里加 structure 声明结构快路径）"
                )
            self._expression.add(name, kind, contract=contract, table=table)
        elif action == "remove":
            if name is None:
                raise ValueError("op='remove' 需要 name（默认项名 = kinetic/vloc/vh/vxc/kb）")
            self._expression.remove(name)
        elif action == "reset":
            self._expression.reset()
        else:
            raise ValueError(f"未知 op {op!r}：只支持 'add' / 'remove' / 'reset'")
        invalidated = self._pending is not None
        self._expression_pending = None
        view = self.expression_view()
        if invalidated:
            view["pending_invalidated"] = True
        return view

    # ---- act 分派（由各轨 hpsi 的非默认分支调用） ----------------------------------
    def _expression_act(
        self,
        ik: int,
        psi: NDArray[np.complex128] | None,
        result: NDArray[np.complex128] | None,
        custom_contribution: Mapping[str, object] | None = None,
    ) -> None:
        """表达式 act：纯内置/结构 = 单轮参考组合；含**代理项**（两轮）才要 agent 贡献。

        phase 1（``custom_contribution is None``）：内置项参考组合 + 结构项（server 侧单轮）写回
        + 记 pending；phase 2：契约校验 → 基础组合 + 各项贡献按表达式项序左结合 → 写回并清 pending。
        全程计时记进会话计量（:mod:`adm.session._metering`）。
        """
        custom_items = self._expression.custom_items
        coefficients = self.wfc(ik) if psi is None else psi
        builtin = self._expression.builtin_kinds
        operands = tuple(
            dict.fromkeys(
                str(operand)
                for item in custom_items
                for operand in (item.get("contract") or {}).get("inputs", ())
            )
        )
        self._require_expression_ready(builtin, operands)
        if not custom_items:
            if custom_contribution is not None:
                raise ContractViolation(
                    "表达式里没有需要 agent 贡献的 kind='custom' 项：custom_contribution 无处可加；"
                    "把该项的 contract 加上 structure 声明（server 侧单轮执行），或去掉 structure "
                    "走两轮 client 环"
                )
            self._write_act(ik, result, self._act_values(int(ik), coefficients, builtin))
            return
        shape = np.shape(coefficients)
        if custom_contribution is None:
            self._expression_pending = start_pending(self._pending, int(ik), custom_items)
            self._write_act(ik, result, self._act_values(int(ik), coefficients, builtin))
            return
        pending = self._pending
        if pending is not None and pending.get("signature") != signature_of(custom_items):
            self._expression_pending = None  # 表达式在 phase 1 之后被改：pending 不再有意义
            pending = None
        require_pending(pending, int(ik))
        validated = validate_contributions(custom_items, custom_contribution, shape)
        base = self._act_values(int(ik), coefficients, builtin)
        self._write_act(ik, result, accumulate(base, custom_items, validated))
        self._expression_pending = None

    def _act_values(
        self,
        ik: int,
        coefficients: NDArray[np.complex128],
        kinds: Sequence[str],
    ) -> NDArray[np.complex128]:
        """一次 act 的数值组合：内置组参考组合 + 结构项按项序左结合；总耗时按项计量。"""
        start = perf_counter()
        values = _compose_builtin(
            self, ik, coefficients, kinds, self._expression.builtin_names
        )
        entries = self._expression.structured_entries()
        extra = structured_contribution(self, coefficients, entries)
        if extra is not None:
            values = values + extra
        pairs = tuple(zip(self._expression.names, self._expression.kinds))
        elapsed = (perf_counter() - start) * 1000.0
        _metering.note_act(
            self,
            elapsed,
            pairs,
            structured=bool(entries),
            structured_items=tuple(str(item["name"]) for item, _table in entries),
        )
        return values

    def clear_meter(self) -> None:
        """清零本会话的 act 计量（``clean`` 调用；物理态不变——计量不是物理状态）。"""
        _metering.clear_meter(self)

    def _require_expression_ready(
        self, kinds: Sequence[str], operands: Sequence[str] = ()
    ) -> None:
        """组就绪守卫：缺组时点名缺哪一组（非默认 act 取的是**驻留操作数**，不是现算的）。"""
        groups = {_KIND_GROUP[kind] for kind in kinds if kind in _KIND_GROUP}
        groups.update(GROUP_OF_OPERAND[str(op)] for op in operands if str(op) in GROUP_OF_OPERAND)
        if self._expression.structured_entries() and "eigensolve" not in groups:
            groups.add("eigensolve")  # 结构项也要 ψ（nband × ng_w(ik) 的行序与 hpsi 输出相同）
        if "eigensolve" in groups and not bool(self.eigensolve_ready):
            raise RuntimeError(
                "非默认算符表达式 act 需要 eigensolve 组（ψ 与 kinetic 行）："
                "先 allocate_eigensolve + init_wfc；要逐位请 op='reset' 回默认表达式"
            )
        if "potential" in groups and not bool(self.potential_ready):
            raise RuntimeError(
                "含 vloc/vh/vxc 项（或声明了势操作数）的表达式 act 需要 potential 组（三势驻留槽）："
                "先 allocate_potential + calc_vh_vloc_vxc（vxc_grid 由它写）"
            )
        if "kb" in groups and not bool(self.kb_ready):
            raise RuntimeError(
                "含 kb 项（或声明了 kinetic/g_shifted/kb_p/kb_c_block 操作数）的表达式 act 需要 "
                "kb 组（kb_p/kb_c_block/kinetic 行）：先 allocate_kb + init_gplusk_ekin_kb"
            )

    def _write_act(
        self,
        ik: int,
        result: NDArray[np.complex128] | None,
        values: NDArray[np.complex128],
    ) -> None:
        """act 结果写回：显式 ``result`` 就拷进调用方数组，否则落驻留 ``hpsi_apply(ik)``。"""
        if result is None:
            self._expression_store(int(ik), values)
            return
        np.copyto(np.asarray(result), values)

    def _expression_store(self, ik: int, values: NDArray[np.complex128]) -> None:
        """把 act 结果写回驻留 ``hpsi_apply(ik)``（各 backend 的行序/搬运方式不同）。"""
        raise NotImplementedError("各 backend session 必须实现 _expression_store")


def _compose_builtin(
    session: object,
    ik: int,
    coefficients: NDArray[np.complex128],
    kinds: Sequence[str],
    names: Sequence[str] | None = None,
) -> NDArray[np.complex128]:
    """内置项参考组合；只有自定义项时基底是全零（贡献本身构成整个 ``Hψ``）。"""
    if not kinds:
        return np.zeros_like(np.asarray(coefficients), dtype=np.complex128)
    return compose_hpsi(session, int(ik), coefficients, kinds, names)
