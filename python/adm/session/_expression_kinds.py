"""算符表达式叶子种类注册表（ADR-0060 D1/D11；单一路径：``_expression_compose`` 查表组合）。

**为什么单独一个模块**：内置 kind 的契约（五要素 metadata + 加法组）与 act 动作是表达式层的
**单一事实源**——原先硬编码在 ``_expression.py`` 的封闭常量与 ``_expression_compose.py`` 的
kind 分支里，加一个内置 kind 必须改编排核心。本模块把它提升为 plain dict 注册表
（free-function-first，不建类）：``KIND_REGISTRY`` 存记录，``register_kind`` 登记，
``kind_contract`` 回公开契约（JSON 友好的 metadata 副本），``kind_dispatch`` /
``kind_requires`` 供组合与就绪守卫消费。编排核心只按 ``group`` / act 映射查表，不再认识
具体 kind 名。

**本卡（E1）只做纯重构**：记录只含现有五要素 metadata、``operands``、``act`` 标签、``group``
（加法组，取代此前硬编码在两处的组映射）与 ``act_dispatch``（单策略的 act 分派映射——组级
``combine`` + 单项 ``apply`` + 就绪守卫 ``requires``）。strategy / geometry 维属 E2/E3，本卡
不引入任何新字段/参数；行为与重构前逐位一致。

**``act_dispatch`` 不进公开契约**：内含可调用对象，``kind_contract`` 返回时剥掉（表达式视图
会进 JSON metadata），调用方经 ``kind_dispatch`` / ``kind_requires`` 取。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential
from adm.scf.planewave import fft_grid_to_g

from ._expression_custom import CUSTOM_KIND
from ._kb_blocks import kb_c_block_layout
from ._layout import density_g_rows, density_rows, scatter_rows, wave_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "KIND_REGISTRY",
    "POTENTIAL_KINDS",
    "kind_contract",
    "kind_dispatch",
    "kind_requires",
    "register_kind",
]

#: kind → 注册记录（单一事实源；登记顺序即公开词表顺序）。
KIND_REGISTRY: dict[str, dict[str, object]] = {}

#: 注册记录里**不公开**（不进 JSON metadata）的分派字段。
_INTERNAL_FIELDS = ("act_dispatch",)


def register_kind(kind: str, record: Mapping[str, object]) -> None:
    """登记一个内置叶子种类（``record`` 含公开契约字段 + ``group`` + ``act_dispatch``）。"""
    key = str(kind).strip()
    if not key:
        raise ValueError("注册表的 kind 不能为空")
    KIND_REGISTRY[key] = dict(record)


def kind_contract(kind: str) -> dict[str, object]:
    """kind → 公开项契约记录（五要素 metadata + 操作数 + act 标签 + 加法组）；未知 kind 显式报错。"""
    key = str(kind)
    record = KIND_REGISTRY.get(key)
    if record is not None:
        return {field: value for field, value in record.items() if field not in _INTERNAL_FIELDS}
    if key == CUSTOM_KIND:
        raise ValueError(
            "kind='custom' 需要 contract 声明：用 edit_operator_expression(op='add', name=..., "
            "kind='custom', contract={inputs, output}) 注册自定义项（wave-9/20c 两轮 client 执行环；"
            "代码永不进 server）。内置五项：" + " / ".join(KIND_REGISTRY)
        )
    raise ValueError(
        f"未知算符 kind {key!r}：只支持内置五项 {', '.join(KIND_REGISTRY)}"
        "（自定义项用 kind='custom' + contract 声明，属 wave-9/20c）"
    )


def kind_dispatch(kind: str) -> Mapping[str, object]:
    """kind → 内部 act 分派映射（``combine`` / ``apply`` / ``requires``；不进公开契约）。"""
    key = str(kind)
    record = KIND_REGISTRY.get(key)
    if record is None:
        raise ValueError(f"未知算符 kind {key!r}：注册表无此项")
    dispatch = record.get("act_dispatch")
    if not isinstance(dispatch, Mapping):
        raise ValueError(f"算符 kind {key!r} 的注册记录缺 act_dispatch 映射")
    return dispatch


def kind_requires(kind: str) -> tuple[str, ...]:
    """kind → act 所需的 allocate 组（非默认 act 的就绪守卫消费）。"""
    requires = kind_dispatch(kind)["requires"]
    if not isinstance(requires, (list, tuple)):
        raise ValueError(f"算符 kind {str(kind)!r} 的 act_dispatch.requires 必须是组名序列")
    return tuple(str(group) for group in requires)


def _apply_of(kind: str) -> Callable[..., NDArray[np.complex128]]:
    """kind → 单项贡献的 free function（``act_dispatch["apply"]``）。"""
    apply = kind_dispatch(kind)["apply"]
    if not callable(apply):
        raise ValueError(f"算符 kind {kind!r} 的 act_dispatch 缺 apply 可调用")
    return apply


# --------------------------------------------------------------------------------------
# 单项 act（在所属组 accumulate 域里给出该项贡献；数值与重构前逐位一致）
# --------------------------------------------------------------------------------------


def _kinetic_apply(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """动能项：G 空间对角乘 ``|G+k|²/2 · ψ``（无 FFT）。"""
    return np.asarray(hpsi_kinetic(batch, session.kinetic(ik)), dtype=np.complex128)  # type: ignore[attr-defined]


def _vloc_apply(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """局域势项：驻留 ``vloc_g`` → C-order 全网格 G 空间系数。"""
    values = scatter_rows(
        np.asarray(session.vloc_g(), dtype=np.complex128),  # type: ignore[attr-defined]
        density_g_rows(session),  # type: ignore[arg-type]
        npt,
    )
    return np.asarray(values, dtype=np.complex128)


def _vh_apply(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """Hartree 势项：驻留 ``vh_g`` → C-order 全网格 G 空间系数。"""
    values = scatter_rows(
        np.asarray(session.vh_g(), dtype=np.complex128),  # type: ignore[attr-defined]
        density_g_rows(session),  # type: ignore[arg-type]
        npt,
    )
    return np.asarray(values, dtype=np.complex128)


def _vxc_apply(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """XC 势项：驻留实空间 ``vxc_grid`` → scatter → ``fft_grid_to_g`` 升到 G 空间。"""
    real_values = scatter_rows(
        np.asarray(session.vxc_grid(), dtype=np.float64),  # type: ignore[attr-defined]
        density_rows(session),  # type: ignore[arg-type]
        npt,
    )
    return np.asarray(fft_grid_to_g(real_values, grid_shape), dtype=np.complex128)


def _kb_apply(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """KB 项：矩阵自由 GEMV 三明治（逐物种块，块列偏移取 ``kb_c_block_layout``）。"""
    blocks, offsets = kb_c_block_layout(session)  # type: ignore[arg-type]
    return np.asarray(
        hpsi_kb_blocks(
            batch,
            session.kb_p(ik),  # type: ignore[attr-defined]
            blocks,
            offsets,
            float(session.volume),  # type: ignore[attr-defined]
        ),
        dtype=np.complex128,
    )


# --------------------------------------------------------------------------------------
# 组级 combine（同组在一次 act 里只做一次算符作用：三势共享一次 FFT 往返）
# --------------------------------------------------------------------------------------


def _combine_scaled(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    kinds: Sequence[str],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """重复项 = 该项倍数：一次算符作用后乘出现次数（动能 / KB 组的既有口径）。"""
    count = len(kinds)
    term = _apply_of(kinds[0])(session, ik, batch, grid_shape, npt, sphere_index)
    return term * count if count > 1 else term


def _combine_summed(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    kinds: Sequence[str],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """势组：各项 G 空间系数按项序左结合求和后单次 FFT 往返（默认融合快路径同理）。"""
    total_g: np.ndarray | None = None
    for kind in kinds:
        values = _apply_of(kind)(session, ik, batch, grid_shape, npt, sphere_index)
        total_g = values if total_g is None else total_g + values
    return np.asarray(
        hpsi_potential(batch, total_g, sphere_index, grid_shape), dtype=np.complex128
    )


# --------------------------------------------------------------------------------------
# 内置五项一次性登记（迁移期集中在注册表模块内；行为逐位不变）
# --------------------------------------------------------------------------------------

register_kind(
    "kinetic",
    {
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
        "group": "kinetic",
        "operands": ["kinetic(ik)"],
        "act": "g_space_diagonal_multiply",
        "act_dispatch": {
            "requires": ("eigensolve",),
            "combine": _combine_scaled,
            "apply": _kinetic_apply,
        },
    },
)

register_kind(
    "vloc",
    {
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
        "group": "potential",
        "operands": ["vloc_g"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
        "act_dispatch": {
            "requires": ("potential",),
            "combine": _combine_summed,
            "apply": _vloc_apply,
        },
    },
)

register_kind(
    "vh",
    {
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
        "group": "potential",
        "operands": ["vh_g"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
        "act_dispatch": {
            "requires": ("potential",),
            "combine": _combine_summed,
            "apply": _vh_apply,
        },
    },
)

register_kind(
    "vxc",
    {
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
        "group": "potential",
        "operands": ["vxc_grid"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
        "act_dispatch": {
            "requires": ("potential",),
            "combine": _combine_summed,
            "apply": _vxc_apply,
        },
    },
)

register_kind(
    "kb",
    {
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
        "group": "kb",
        "operands": ["kb_p(ik)", "kb_c_block(kappa)", "volume"],
        "act": "matrix_free_gemv_sandwich",
        "act_dispatch": {
            "requires": ("kb",),
            "combine": _combine_scaled,
            "apply": _kb_apply,
        },
    },
)

#: 势项 kind：G 空间左结合求和后**单次** FFT 往返（默认表达的融合快路径正是这三项合一）。
POTENTIAL_KINDS: tuple[str, ...] = tuple(
    kind for kind, record in KIND_REGISTRY.items() if record["group"] == "potential"
)
