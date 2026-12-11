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
``kb_c`` / 网格 / 体积），复用 :mod:`adm.scf.hamiltonian` 的**参考核**（只读复用，禁改公式）：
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
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian import hpsi_kb, hpsi_kinetic, hpsi_potential
from adm.scf.planewave import fft_grid_to_g

from ._expression_custom import (
    CUSTOM_KIND,
    GROUP_OF_OPERAND,
    ContractViolation,
    accumulate,
    parse_custom_contract,
    pending_view,
    require_pending,
    signature_of,
    start_pending,
    validate_contributions,
)
from ._layout import density_g_rows, density_rows, scatter_rows, wave_rows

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
            "dtype": "complex128（P）/ float64（C）",
            "shape": ["(ng_w(ik), kb_rank)", "(kb_rank, kb_rank)"],
            "layout": "projectors 球内逐行（同 wfc 行序）；coupling 方阵",
        },
        "operands": ["kb_p(ik)", "kb_c()", "volume"],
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
    def custom_items(self) -> tuple[dict[str, object], ...]:
        """自定义项记录按项序（含 ``order`` = 在表达式里的序号；phase 1 导出/校验用）。"""
        records: list[dict[str, object]] = []
        for order, item in enumerate(self._items):
            if str(item["kind"]) == CUSTOM_KIND:
                record = dict(item)
                record["order"] = order
                records.append(record)
        return tuple(records)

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
        }

    # ---- 编辑（声明式、惰性：只改项列表，不触发求值） -------------------------------
    def add(self, name: str, kind: str, contract: Mapping[str, object] | None = None) -> OperatorExpression:
        """追加一项（项名唯一；内置五项，或 ``kind='custom'`` + 契约声明）——只改声明。"""
        self._items.append(self._record(name, kind, contract))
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
        return self

    def reset(self) -> OperatorExpression:
        """回默认表达式 ``[K, Vloc, Vh, Vxc, KB]``（默认 ⇒ act 整段委托现 ``hpsi``，逐位）。"""
        self._items = []
        for name, kind in DEFAULT_ITEMS:
            self._items.append(self._record(name, kind))
        return self

    # ---- 内部 ---------------------------------------------------------------------
    def _record(
        self, name: str, kind: str, contract: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        key = str(name).strip()
        if not key:
            raise ValueError("项名不能为空（op='add' 需要 name，且项名唯一）")
        if key in self.names:
            raise ValueError(
                f"项名 {key!r} 已存在（项名唯一）：要改该项请先 op='remove' 再 op='add'"
            )
        if str(kind) == CUSTOM_KIND:
            record = parse_custom_contract(key, contract)
        else:
            if contract is not None:
                raise ValueError(
                    f"只有 kind='custom' 接受 contract 声明（内置 kind {str(kind)!r} 的契约固定，"
                    "见 contract_of）；自定义项要声明 inputs/output"
                )
            record = contract_of(kind)
        record["name"] = key
        record["kind"] = str(kind)
        return record


def compose_hpsi(
    session: object,
    ik: int,
    coefficients: NDArray[np.complex128],
    kinds: Sequence[str],
) -> NDArray[np.complex128]:
    """按表达式项序做 numpy 参考组合（非默认 act；复用 ``adm.scf.hamiltonian`` 参考核，只读）。

    组合口径（与默认快路径的同名物理量一致，差别只在浮点结合序与 FFT 往返次数）：

    - 动能（``kinetic``）：G 空间对角乘 ``|G+k|²/2 · ψ``，无 FFT；重复项 = 该项倍数；
    - 势项（``vloc``/``vh``/``vxc``）：每项各自升到 G 空间（``vxc`` 由实空间 ``vxc_grid`` 经
      ``fft_grid_to_g``），按**项序左结合**求和后**单次** scatter→IFFT→乘→FFT→gather；
    - KB（``kb``）：矩阵自由 GEMV 三明治 ``P·(C·(P†ψ))/Ω``，重复项 = 该项倍数；
    - 三组按**首次出现的项序**累加（只影响浮点结合序，差异 ≪ 1e-12）。

    操作数经 session 的既有读路径取（threads 视图 / gpu 快照 / mpi 归并），布局桥把驻留行序
    （density 实/倒空间、wave 球内）翻成 numpy C-order 全网格——与 :mod:`adm.session._layout`
    同一口径，禁在这里二次推导行序。
    """
    order = tuple(str(kind) for kind in kinds)
    batch = np.asarray(coefficients, dtype=np.complex128)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = grid_shape[0] * grid_shape[1] * grid_shape[2]
    sphere_index = wave_rows(session, int(ik))

    terms: dict[str, np.ndarray] = {}
    kinetic_count = order.count("kinetic")
    if kinetic_count:
        kinetic_term = np.asarray(hpsi_kinetic(batch, session.kinetic(ik)), dtype=np.complex128)
        terms["kinetic"] = kinetic_term * kinetic_count if kinetic_count > 1 else kinetic_term

    potential_items = [kind for kind in order if kind in POTENTIAL_KINDS]
    if potential_items:
        total_g: np.ndarray | None = None
        for kind in potential_items:
            values = _potential_g(session, kind, grid_shape, npt)
            total_g = values if total_g is None else total_g + values
        terms["potential"] = np.asarray(
            hpsi_potential(batch, total_g, sphere_index, grid_shape), dtype=np.complex128
        )

    kb_count = order.count("kb")
    if kb_count:
        kb_term = np.asarray(
            hpsi_kb(batch, session.kb_p(ik), session.kb_c(), float(session.volume)),
            dtype=np.complex128,
        )
        terms["kb"] = kb_term * kb_count if kb_count > 1 else kb_term

    result: np.ndarray | None = None
    seen: set[str] = set()
    for kind in order:
        group = _GROUP_OF[kind]
        if group in seen:
            continue
        seen.add(group)
        term = terms[group]
        result = term.copy() if result is None else result + term
    if result is None:  # pragma: no cover - OperatorExpression.remove 已禁止删到空
        raise ValueError("表达式为空：没有任何算符项可作用（要回默认请 op='reset'）")
    return result


def _potential_g(
    session: object,
    kind: str,
    grid_shape: tuple[int, int, int],
    npt: int,
) -> NDArray[np.complex128]:
    """单项势 → C-order 全网格 G 空间系数（density 行序桥 + ``fft_grid_to_g`` 归一化）。"""
    if kind == "vxc":
        # vxc 驻留在实空间（density 实空间行序）：先 scatter 到 C-order，再 fftn/npt 升到 G 空间。
        real_values = scatter_rows(
            np.asarray(session.vxc_grid(), dtype=np.float64), density_rows(session), npt
        )
        return np.asarray(fft_grid_to_g(real_values, grid_shape), dtype=np.complex128)
    source = session.vloc_g() if kind == "vloc" else session.vh_g()
    values = scatter_rows(
        np.asarray(source, dtype=np.complex128), density_g_rows(session), npt
    )
    return np.asarray(values, dtype=np.complex128)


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
        def kb_c(self) -> NDArray[np.float64]: ...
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
    ) -> dict[str, object]:
        """编辑算符表达式（``op='add' | 'remove' | 'reset'``），返回编辑后的表达式视图。

        参数：
            op: ``add`` 追加一项（需 ``name`` + ``kind``）；``remove`` 按项名删一项（需 ``name``）；
                ``reset`` 回默认表达式 ``[K, Vloc, Vh, Vxc, KB]``（逐位回快路径）。
            name: 项名（唯一；默认项名 = ``kinetic`` / ``vloc`` / ``vh`` / ``vxc`` / ``kb``）。
            kind: ``kinetic`` / ``vloc`` / ``vh`` / ``vxc`` / ``kb``；或 ``custom``（agent 自写
                代码叶子，需 ``contract``：``inputs`` 场名列表 + ``output`` 的 shape/dtype/units/
                layout，见 :func:`adm.session._expression_custom.parse_custom_contract`）。
            contract: 仅 ``kind='custom'`` 使用；server 只存声明，代码永不进 server。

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
                    "kind='custom' + contract 声明）"
                )
            self._expression.add(name, kind, contract=contract)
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
        """表达式 act：纯内置 = numpy 参考组合；含自定义项 = 两轮协议（ADR-0046 D4）。

        phase 1（``custom_contribution is None``）：内置项参考组合写回 + 记 pending；
        phase 2：契约校验 → 内置参考组合 + 各项贡献按表达式项序左结合 → 写回并清 pending。
        """
        kinds = self._expression.kinds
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
                    "表达式里没有 kind='custom' 项：custom_contribution 无处可加；"
                    "先用 edit_operator_expression(op='add', kind='custom', contract=...) 注册"
                )
            self._write_act(ik, result, compose_hpsi(self, int(ik), coefficients, kinds))
            return
        shape = np.shape(coefficients)
        if custom_contribution is None:
            self._expression_pending = start_pending(self._pending, int(ik), custom_items)
            self._write_act(ik, result, _compose_builtin(self, int(ik), coefficients, builtin))
            return
        pending = self._pending
        if pending is not None and pending.get("signature") != signature_of(custom_items):
            self._expression_pending = None  # 表达式在 phase 1 之后被改：pending 不再有意义
            pending = None
        require_pending(pending, int(ik))
        validated = validate_contributions(custom_items, custom_contribution, shape)
        base = _compose_builtin(self, int(ik), coefficients, builtin)
        self._write_act(ik, result, accumulate(base, custom_items, validated))
        self._expression_pending = None

    def _require_expression_ready(
        self, kinds: Sequence[str], operands: Sequence[str] = ()
    ) -> None:
        """组就绪守卫：缺组时点名缺哪一组（非默认 act 取的是**驻留操作数**，不是现算的）。"""
        groups = {_KIND_GROUP[kind] for kind in kinds if kind in _KIND_GROUP}
        groups.update(GROUP_OF_OPERAND[str(op)] for op in operands if str(op) in GROUP_OF_OPERAND)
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
                "含 kb 项（或声明了 kinetic/g_shifted/kb_p/kb_c 操作数）的表达式 act 需要 kb 组"
                "（kb_p/kb_c/kinetic 行）：先 allocate_kb + init_gplusk_ekin_kb"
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
) -> NDArray[np.complex128]:
    """内置项参考组合；只有自定义项时基底是全零（贡献本身构成整个 ``Hψ``）。"""
    if not kinds:
        return np.zeros_like(np.asarray(coefficients), dtype=np.complex128)
    return compose_hpsi(session, int(ik), coefficients, kinds)
