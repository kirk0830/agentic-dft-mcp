"""算符表达式叶子种类注册表（ADR-0060 D1/D11；单一路径：``_expression_compose`` 查表组合）。

**为什么单独一个模块**：内置 kind 的契约（五要素 metadata + 加法组）与 act 动作是表达式层的
**单一事实源**——原先硬编码在 ``_expression.py`` 的封闭常量与 ``_expression_compose.py`` 的
kind 分支里，加一个内置 kind 必须改编排核心。本模块把它提升为 plain dict 注册表
（free-function-first，不建类）：``KIND_REGISTRY`` 存记录，``register_kind`` 登记，
``kind_contract`` 回公开契约（JSON 友好的 metadata 副本），``kind_requires`` /
``resolve_strategy_for_track`` 供组合与编辑边界消费。编排核心只按 ``group`` / 策略表查表，
不再认识具体 kind 名。

**strategy 是唯一选路分支维**（ADR-0060 D11）：每条记录带
``strategies: {策略名: {"act": 单项 free function, "tracks": 支持的会话轨, "requires": 就绪组}}``
与固定成文的 ``canonical``（省略 strategy 时的声明缺省，**非启发式**）；``combine`` 是组级
合并函数（同组一次算符作用）。几何是数据声明（E3）、backend 是 Session 环境维，均不在本维内。

**内部字段不进公开契约**：``combine`` 与 ``strategies`` 内含可调用对象，``kind_contract``
返回时剥掉，改给 JSON 友好的策略名列表（``strategies: [名]``）与 ``canonical``。调用方经
``kind_strategies`` / ``kind_canonical`` / ``resolve_strategy_for_track`` / ``kind_requires`` /
``kind_combine`` 查表。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian import (
    hpsi_kb_blocks,
    hpsi_kinetic,
    hpsi_potential_from_grid,
    hpsi_potential_grid,
)
from adm.scf.planewave import fft_grid_to_g

from ._box_coupling import _grid_field
from ._expression_box import _resident_wfc_offset, kb_box_spherical, kb_box_uniform, vloc_lr_reciprocal, vloc_sr_box
from ._expression_custom import CUSTOM_KIND
from ._kb_blocks import kb_c_block_layout
from ._layout import _act_cache_of, density_g_rows, density_rows, gather_rows, scatter_rows, wave_rows
from ._potential_group import borrow_resident_potential_grid, potential_group_key, potential_group_lookup, potential_group_store

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "KIND_REGISTRY",
    "POTENTIAL_KINDS",
    "kind_canonical",
    "kind_combine",
    "kind_contract",
    "kind_requires",
    "kind_strategies",
    "register_kind",
    "resolve_strategy",
    "resolve_strategy_for_track",
]

#: kind → 注册记录（单一事实源；登记顺序即公开词表顺序）。
KIND_REGISTRY: dict[str, dict[str, object]] = {}

#: 注册记录里**不公开**（不进 JSON metadata）的分派字段。
_INTERNAL_FIELDS = ("combine", "strategies")

#: 三个执行轨（strategy 的支持集元素取值域；backend 是 Session 构造环境维）。
SESSION_TRACKS: tuple[str, ...] = ("threads", "mpi", "gpu")

#: 小盒驻留路线（box_* 策略与 vloc_sr/vloc_lr）的支持轨。add 边界按此集合显式拒绝
#: （``resolve_strategy_for_track``）。〔wave-25/G6a：增 gpu——vloc_sr/vloc_lr 的 device act
#: 已实装（``_expression_box`` gpu 支 → ``_gpu/box_vloc_act.py``）；kb 的 box_* act 的 GPU 支
#: 自 G6c（6a45339）起已实装（``_gpu/box_kb_act.py``）；旧「仍归 G6c」注释已废。〕
BOX_TRACKS: tuple[str, ...] = ("threads", "mpi", "gpu")


def _clean_strategies(kind: str, raw: object) -> dict[str, dict[str, object]]:
    """校验并规范化 ``strategies`` 映射：每项 {act 可调用, tracks 轨序列, requires 组序列}。"""
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"算符 kind {kind!r} 的注册记录必须声明非空 strategies 映射")
    cleaned: dict[str, dict[str, object]] = {}
    for raw_name, entry in raw.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError(f"算符 kind {kind!r} 的 strategy 名不能为空")
        if not isinstance(entry, Mapping):
            raise ValueError(f"算符 kind {kind!r} 的 strategy {name!r} 必须是映射")
        act = entry.get("act")
        if not callable(act):
            raise ValueError(f"算符 kind {kind!r} 的 strategy {name!r} 缺可调用 act")
        tracks = entry.get("tracks")
        if not isinstance(tracks, (list, tuple)) or not tracks:
            raise ValueError(f"算符 kind {kind!r} 的 strategy {name!r} 缺非空 tracks 支持集")
        resolved_tracks = tuple(str(track) for track in tracks)
        unknown = [track for track in resolved_tracks if track not in SESSION_TRACKS]
        if unknown:
            raise ValueError(
                f"算符 kind {kind!r} 的 strategy {name!r} 含未知轨 {unknown}："
                f"只支持 {', '.join(SESSION_TRACKS)}"
            )
        requires = entry.get("requires")
        if not isinstance(requires, (list, tuple)):
            raise ValueError(f"算符 kind {kind!r} 的 strategy {name!r} 的 requires 必须是组名序列")
        cleaned[name] = {
            "act": act,
            "tracks": resolved_tracks,
            "requires": tuple(str(group) for group in requires),
        }
    return cleaned


def register_kind(kind: str, record: Mapping[str, object]) -> None:
    """登记一个内置叶子种类（公开契约字段 + ``group`` + ``combine`` + ``strategies`` + ``canonical``）。"""
    key = str(kind).strip()
    if not key:
        raise ValueError("注册表的 kind 不能为空")
    combine = record.get("combine")
    if not callable(combine):
        raise ValueError(f"算符 kind {key!r} 的注册记录缺可调用 combine（组级合并）")
    strategies = _clean_strategies(key, record.get("strategies"))
    canonical = str(record.get("canonical") or "").strip()
    if canonical not in strategies:
        raise ValueError(
            f"算符 kind {key!r} 的 canonical={canonical!r} 不在 strategies 键集 "
            f"{list(strategies)} 中"
        )
    merged = dict(record)
    merged["strategies"] = strategies
    merged["canonical"] = canonical
    KIND_REGISTRY[key] = merged


def _record_of(kind: str) -> dict[str, object]:
    """kind → 注册记录；未知 kind 显式报错。"""
    key = str(kind)
    record = KIND_REGISTRY.get(key)
    if record is None:
        raise ValueError(f"未知算符 kind {key!r}：注册表无此项")
    return record


def kind_contract(kind: str) -> dict[str, object]:
    """kind → 公开项契约记录（五要素 metadata + 操作数 + act 标签 + 加法组 + canonical + 策略词表）。"""
    key = str(kind)
    record = KIND_REGISTRY.get(key)
    if record is not None:
        public = {field: value for field, value in record.items() if field not in _INTERNAL_FIELDS}
        public["strategies"] = list(record["strategies"])  # type: ignore[arg-type]
        return public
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


def kind_strategies(kind: str) -> Mapping[str, Mapping[str, object]]:
    """kind → strategy 名 → {act, tracks, requires} 映射。"""
    strategies = _record_of(kind).get("strategies")
    if not isinstance(strategies, Mapping):
        raise ValueError(f"算符 kind {str(kind)!r} 的注册记录缺 strategies 映射")
    return strategies  # type: ignore[return-value]


def kind_canonical(kind: str) -> str:
    """kind → 固定成文的缺省 strategy 名（省略 strategy 时使用，非启发式）。"""
    canonical = str(_record_of(kind).get("canonical") or "").strip()
    if canonical not in kind_strategies(kind):
        raise ValueError(f"算符 kind {str(kind)!r} 的 canonical 不在 strategies 键集")
    return canonical


def resolve_strategy(kind: str, strategy: str | None = None) -> str:
    """kind × 显式/省略 strategy → 合法 strategy 名；未知值在边界显式报错（禁静默降级）。"""
    strategies = kind_strategies(kind)
    if strategy is None:
        return kind_canonical(kind)
    key = str(strategy).strip()
    if key not in strategies:
        raise ValueError(
            f"算符 kind {str(kind)!r} 不支持 strategy={strategy!r}："
            f"合法值 {list(strategies)}（省略 ⇒ canonical={kind_canonical(kind)!r}）；"
            "禁静默降级到 canonical"
        )
    return key


def resolve_strategy_for_track(
    kind: str, strategy: str | None, track: str | None
) -> str:
    """解析 strategy 并按会话轨校验支持集；不支持即显式报错（禁静默降级）。"""
    key = resolve_strategy(kind, strategy)
    if track is None:
        return key
    entry = kind_strategies(kind)[key]
    tracks = tuple(str(item) for item in entry["tracks"])  # type: ignore[union-attr]
    if str(track) not in tracks:
        raise ValueError(
            f"算符 kind {str(kind)!r} 的 strategy={key!r} 不支持当前会话轨 {track!r}："
            f"支持轨 {list(tracks)}；禁静默降级到 canonical，请换策略或换轨"
        )
    return key


def strategy_entry(kind: str, strategy: str | None = None) -> Mapping[str, object]:
    """kind × strategy → 策略条目（{act, tracks, requires}）。"""
    key = resolve_strategy(kind, strategy)
    return kind_strategies(kind)[key]


def kind_requires(kind: str, strategy: str | None = None) -> tuple[str, ...]:
    """kind × strategy → act 所需的 allocate 组（就绪守卫消费；缺省 canonical）。"""
    requires = strategy_entry(kind, strategy)["requires"]
    if not isinstance(requires, (list, tuple)):
        raise ValueError(f"算符 kind {str(kind)!r} 的 strategy.requires 必须是组名序列")
    return tuple(str(group) for group in requires)


def kind_combine(kind: str) -> Callable[..., NDArray[np.complex128]]:
    """kind → 组级合并自由函数（同组项一次算符作用）。"""
    combine = _record_of(kind).get("combine")
    if not callable(combine):
        raise ValueError(f"算符 kind {str(kind)!r} 的注册记录缺 combine 可调用")
    return combine


def _apply_of(
    kind: str, strategy: str | None = None
) -> Callable[..., NDArray[np.complex128]]:
    """kind × strategy → 单项贡献的 free function（``strategies[..]['act']``）。"""
    act = strategy_entry(kind, strategy)["act"]
    if not callable(act):
        raise ValueError(f"算符 kind {kind!r} 的 strategy act 缺可调用")
    return act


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
    """XC 势项：驻留实空间 ``vxc_grid`` → gather → ``fft_grid_to_g`` 升到 G 空间。"""
    real_values = gather_rows(
        np.asarray(session.vxc_grid(), dtype=np.float64),  # type: ignore[attr-defined]
        density_rows(session),  # type: ignore[arg-type]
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
    strategies: Sequence[str],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """同 kind/strategy 的重复项 = 该项倍数；不同 (kind, strategy) 各自施加后左结合求和。"""
    count = len(kinds)
    if len(set(zip(kinds, strategies))) == 1:
        term = _apply_of(kinds[0], strategies[0])(session, ik, batch, grid_shape, npt, sphere_index)
        return term * count if count > 1 else term
    total: np.ndarray | None = None
    for kind, strategy in zip(kinds, strategies):
        term = _apply_of(kind, strategy)(session, ik, batch, grid_shape, npt, sphere_index)
        total = term if total is None else total + term
    return np.asarray(total, dtype=np.complex128)


def _combine_summed(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    kinds: Sequence[str],
    strategies: Sequence[str],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """势组：各项 G 空间系数按项序左结合求和后单次 FFT 往返（默认融合快路径同理）。

    势表示寿命槽（wave-23/C7，ADR-0074）：势组操作数都是驻留场（与 batch/k 无关），故
    ``total_g`` 与 ``V(r)=FFT⁻¹[total_g]`` 的不变周期是**势版本**——住 **Python impl 会话级槽**
    （:mod:`adm.session._potential_group`，取代旧 C1 act 缓存路径），键 = ``(kinds, strategies,
    potential_version)``（**去 ik 单份**）；键 mismatch 即删旧重建，超预算拒绝缓存/降级。
    逐位不变（求和序与 FFT 原语不变）；trial ψ 的每带往返不在缓存范围（仍每带做）。
    当前 act 的 threads 显式非驻留 trial 经唯一 ``_grid_field`` 共享 ``refine=1`` ψ 网格场；
    resident/异值/异 refine/act 外保持旧路。
    槽 miss 且默认势组项序/策略匹配且驻留组装戳新鲜时借驻留 ``V(r)``（gather 桥），免第二份
    NumPy IFFT（C14/T1/T2；容差 rel ≤ 钉值，自定义编辑仍走 NumPy 路）。
    """
    key = potential_group_key(session, ik, kinds, strategies)
    if (entry := potential_group_lookup(session, key)) is not None:
        total_g, potential_grid = entry["total_g"], entry["potential_grid"]
    else:
        total_g = None
        for kind, strategy in zip(kinds, strategies):
            values = _apply_of(kind, strategy)(session, ik, batch, grid_shape, npt, sphere_index)
            total_g = values if total_g is None else total_g + values
        borrowed = borrow_resident_potential_grid(session, kinds, strategies)
        potential_grid = hpsi_potential_grid(total_g, grid_shape) if borrowed is None else borrowed
        potential_group_store(session, key, total_g, potential_grid, npt)
    psi_grid = (
        _grid_field(session, int(ik), batch, 1)
        if _act_cache_of(session) is not None
        and str(getattr(getattr(session, "_impl", session), "backend", "")) == "threads"
        and _resident_wfc_offset(session, int(ik), batch) is None else None
    )
    return hpsi_potential_from_grid(batch, potential_grid, sphere_index, grid_shape, psi_grid=psi_grid)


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
        "combine": _combine_scaled,
        "strategies": {
            "reciprocal": {
                "act": _kinetic_apply,
                "tracks": SESSION_TRACKS,
                "requires": ("eigensolve",),
            },
        },
        "canonical": "reciprocal",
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
        "combine": _combine_summed,
        "strategies": {
            "reciprocal": {
                "act": _vloc_apply,
                "tracks": SESSION_TRACKS,
                "requires": ("potential",),
            },
        },
        "canonical": "reciprocal",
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
        "combine": _combine_summed,
        "strategies": {
            "reciprocal": {
                "act": _vh_apply,
                "tracks": SESSION_TRACKS,
                "requires": ("potential",),
            },
        },
        "canonical": "reciprocal",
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
        "combine": _combine_summed,
        "strategies": {
            "reciprocal": {
                "act": _vxc_apply,
                "tracks": SESSION_TRACKS,
                "requires": ("potential",),
            },
        },
        "canonical": "reciprocal",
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
        "combine": _combine_scaled,
        "strategies": {
            "reciprocal": {
                "act": _kb_apply,
                "tracks": SESSION_TRACKS,
                "requires": ("kb",),
            },
            "box_uniform": {
                "act": kb_box_uniform,
                "tracks": BOX_TRACKS,
                "requires": ("kb", "boxes"),
            },
            "box_spherical": {
                "act": kb_box_spherical,
                "tracks": BOX_TRACKS,
                "requires": ("kb", "boxes"),
            },
        },
        "canonical": "reciprocal",
    },
)

register_kind(
    "vloc_sr",
    {
        "quantity": "short_range_local_potential_operator",
        "symbol": "V_loc,sr",
        "physical_description": (
            "短程局域势算符（范围分离 vloc 的盒部分）：V_sr(r)=V_loc(r)·m(r)（Wang mask，η 取"
            " allocate_boxes 几何声明；S1 v_sr 样条盒点驻留表 box_short_values）实空间乘 V_sr·ψ"
            " → B4 accumulate_boxes_to_grid 累加回全局网格 → 本组单次前向 FFT 取球内行（不跨组合并）"
        ),
        "units": "Hartree",
        "format": {
            "dtype": "complex128",
            "shape": ["ng_w(ik)"],
            "layout": "wave-sphere rows（与 hpsi 输出同一行序）",
            "normalization": "V_sr·ψ 的 fftn/npt 约定（同 fft_grid_to_g）；ψ 为球内系数（u_k gauge）",
        },
        "group": "local_box",
        "operands": ["box_short_values", "psi"],
        "act": "box_grid_multiply_then_accumulate_to_g",
        "combine": _combine_scaled,
        "strategies": {
            "box_uniform": {
                "act": vloc_sr_box,
                "tracks": BOX_TRACKS,
                "requires": ("boxes",),
            },
        },
        "canonical": "box_uniform",
    },
)

register_kind(
    "vloc_lr",
    {
        "quantity": "long_range_local_potential_operator",
        "symbol": "V_loc,lr",
        "physical_description": (
            "长程平滑局域势算符（范围分离 vloc 的倒空间部分）：setup 驻留表 vloc_lr_g(G)=V_loc(G)"
            "−(1/Ω)Σ_a e^{−iG·τ_a}·v̂_sr(|G|)（B2b 已含 1/Ω 归一化）→ 势组单次 FFT 往返作用"
        ),
        "units": "Hartree",
        "format": {
            "dtype": "complex128",
            "shape": ["npt"],
            "layout": "reciprocal full padded grid（density 倒空间行序）",
            "normalization": "fftn/npt 约定（同 fft_grid_to_g；vloc_lr_g 表 setup 驻留、已含 1/Ω）",
        },
        "group": "potential",
        "operands": ["vloc_lr_g"],
        "act": "potential_g_sum_then_single_fft_roundtrip",
        "combine": _combine_summed,
        "strategies": {
            "reciprocal": {
                "act": vloc_lr_reciprocal,
                "tracks": BOX_TRACKS,
                "requires": ("potential", "boxes"),
            },
        },
        "canonical": "reciprocal",
    },
)

#: 势项 kind：G 空间左结合求和后**单次** FFT 往返（默认表达的融合快路径正是这三项合一）。
POTENTIAL_KINDS: tuple[str, ...] = tuple(
    kind for kind, record in KIND_REGISTRY.items() if record["group"] == "potential"
)
