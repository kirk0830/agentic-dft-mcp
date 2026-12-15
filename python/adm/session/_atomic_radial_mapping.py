"""原子径向通道显式双射映射（ADR-0055 D1）：``(ityp, iat, l, irdl, m) ↔ irdl_glb``。

模块定位与命名：``AtomicRadialFlattenedMapping`` 落在 session 层元数据（小 int 表，不搬运
G 规模数据，ADR-0053 D1 合规）；只做索引映射与列序投影，不含物理场、不做内存所有权。

生成参数（ADR-0055 D1）：

- ``atoms_per_type``：每物种原子的个数 ``nat_ityp ≥ 1``（``ntyp = len(atoms_per_type)``）；
- ``angular_momenta_per_type``：每物种的角动量 ``l`` 列表（严格升序、去重，非降硬门口径沿
  25d-3b：乱序 UPF 的完整置换支持属 backlog，本类型只拒乱序、禁静默重排）；
- ``radial_counts_per_type``：每 ``(ityp, l)`` 的局域径向函数个数 ``nrdl ≥ 1``（键集合须与
  该物种 l 列表完全一致）；
- 可选 ``species_index``：长度 ``natom`` 的原子→物种号数组，用于校验「原子按物种号聚簇」
  前提（``kb_p`` 物种-major 列块 / ``kb_c`` 块对角的前缀和前提，口径同
  ``python/adm/session/_stress_species.py`` 的 ``_require_index``）。缺省时按
  ``atoms_per_type`` 的前缀和隐式构造同一聚簇序。

规范序（irdl_glb 的显式选定，论证见任务卡 25f-1 实现交付节）：

    ityp 升序 → l 升序（去重）→ m = −l..+l 升序 → 该物种原子（全局下标升序）→ irdl 升序

该序恰为 KB 列序（``include/adm/scf/kb.h``：l 升序去重 → m −l..+l → atom 全局升序 →
projector/irdl 升序），故 ``irdl_glb`` 直接就是 KB 列号；同时每个 (ityp, l, m, iat) 的
``irdl`` 连续成块，便于未来 Dij 分块耦合施加（ADR-0055 D2）。m 序固定 −l..+l（ADR-0055 D4，
ADR-0052 D2，禁改）。

列序投影（两套既有列序均可作为 irdl_glb 的投影逐位复现）：

- KB 列序：``kb_column_indices()`` = ``arange(rank)``（规范序即 KB 列序；恒等投影）；
- pwproj 列序：``pwproj_column_indices()`` 第 j 项 = irdl_glb=j 的 pwproj 列号；
  物种块按 ityp 升序首尾相接，块内通道 ``(l, irdl)`` 升序 → ``m = −l..+l`` 升序 →
  原子全局升序（``include/adm/scf/pwproj.h`` 列序；每物种块含全部 ``natom`` 原子，
  仅归属该物种的原子进入本映射元组空间）。因规范序 = KB 列序，该数组同时就是
  25d-1 置换表（``src/binding/cpu_calculation_context.cpp`` 的 ``kb_from_pwproj_columns``）
  的推广：第 j 项 = KB 列 j 在 pwproj 列块中的源列。

所有构建期与查询期非法输入抛 ``ValueError``（禁静默）；m 范围在查询时校验。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_INDEX_DTYPE = np.int64
_INTEGER_KINDS = (int, np.integer)


def _require_int(value: object, name: str) -> int:
    """整数校验（拒绝 bool/浮点/字符串等非整型），非法抛 ``ValueError``。"""
    if isinstance(value, bool) or not isinstance(value, _INTEGER_KINDS):
        raise ValueError(f"{name} 须为整数，收到 {value!r}")
    return int(value)


def _checked_index(value: object, upper: int, name: str) -> int:
    """取 ``[0, upper)`` 内的整数索引；越界/非整型抛 ``ValueError``。"""
    index = _require_int(value, name)
    if index < 0 or index >= upper:
        raise ValueError(f"{name}={index} 越界：取值域 [0, {upper})")
    return index


def _parse_atoms_per_type(atoms_per_type: Sequence[int]) -> tuple[int, ...]:
    raw = list(atoms_per_type)
    if not raw:
        raise ValueError("atoms_per_type 不能为空：至少需要一个物种（ntyp >= 1）")
    counts = tuple(_require_int(value, "atoms_per_type") for value in raw)
    if any(count < 1 for count in counts):
        raise ValueError(f"每个物种的原子数须 >= 1，收到 {counts}")
    return counts


def _parse_angular_momenta(
    angular_momenta_per_type: Sequence[Sequence[int]], ntyp: int
) -> tuple[tuple[int, ...], ...]:
    rows = list(angular_momenta_per_type)
    if len(rows) != ntyp:
        raise ValueError(f"angular_momenta_per_type 长度 {len(rows)} != 物种数 {ntyp}")
    parsed: list[tuple[int, ...]] = []
    for ityp, row in enumerate(rows):
        momenta = tuple(
            _require_int(value, f"angular_momenta_per_type[{ityp}]") for value in row
        )
        if not momenta:
            raise ValueError(f"物种 {ityp} 的 l 列表为空：每个物种至少一个角动量通道")
        previous = -1
        for channel, angular in enumerate(momenta):
            if angular < 0:
                raise ValueError(f"物种 {ityp} 的通道 {channel} l={angular} < 0")
            if angular <= previous:
                raise ValueError(
                    f"物种 {ityp} 的 l 列表 {momenta} 非严格升序（通道 {channel} l={angular} "
                    f"在 l={previous} 之后未上升）：乱序 UPF 的完整置换支持属 backlog，"
                    "禁静默重排"
                )
            previous = angular
        parsed.append(momenta)
    return tuple(parsed)


def _parse_radial_counts(
    radial_counts_per_type: Sequence[Mapping[int, int]],
    angular_momenta_per_type: tuple[tuple[int, ...], ...],
) -> tuple[MappingProxyType, ...]:
    rows = list(radial_counts_per_type)
    if len(rows) != len(angular_momenta_per_type):
        raise ValueError(
            f"radial_counts_per_type 长度 {len(rows)} != 物种数 {len(angular_momenta_per_type)}"
        )
    parsed: list[MappingProxyType] = []
    for ityp, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(
                f"radial_counts_per_type[{ityp}] 须为 {{l: nrdl}} 映射，收到 {type(row).__name__}"
            )
        counts: dict[int, int] = {}
        for key, value in row.items():
            angular = _require_int(key, f"radial_counts_per_type[{ityp}] 的 l 键")
            if angular < 0:
                raise ValueError(f"物种 {ityp} 的 l 键 {angular} < 0")
            count = _require_int(value, f"radial_counts_per_type[{ityp}][{angular}]")
            if count < 1:
                raise ValueError(f"物种 {ityp} l={angular} 的 nrdl={count} < 1")
            counts[angular] = count
        expected = set(angular_momenta_per_type[ityp])
        if set(counts) != expected:
            raise ValueError(
                f"物种 {ityp} 的 radial_counts 键 {sorted(counts)} 与 l 列表 "
                f"{list(angular_momenta_per_type[ityp])} 不一致"
            )
        parsed.append(MappingProxyType(dict(sorted(counts.items()))))
    return tuple(parsed)


def _atom_types_from_cluster(atoms_per_type: tuple[int, ...]) -> NDArray[np.int64]:
    return np.concatenate(
        [np.full(count, ityp, dtype=_INDEX_DTYPE) for ityp, count in enumerate(atoms_per_type)]
    )


def _validate_species_index(
    species_index: object | None,
    atoms_per_type: tuple[int, ...],
    expected: NDArray[np.int64],
    ntyp: int,
) -> NDArray[np.int64]:
    if species_index is None:
        return expected
    raw = np.asarray(species_index)
    if raw.ndim != 1 or raw.shape != expected.shape:
        raise ValueError(
            f"species_index 形状 {raw.shape} 与 natom {expected.size} 不符（须为 (natom,)）"
        )
    if raw.size and not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"species_index dtype 须为整数，收到 {raw.dtype}")
    actual = raw.astype(_INDEX_DTYPE, copy=False)
    if actual.size and (actual.min() < 0 or actual.max() >= ntyp):
        raise ValueError(
            f"species_index 取值须落在 [0, {ntyp})，收到 [{actual.min()}, {actual.max()}]"
        )
    if not np.array_equal(actual, expected):
        raise ValueError(
            "species_index 与每 type 的 nat 前缀和聚簇序不一致：原子须按物种号升序聚簇"
            "（kb_p 物种-major 列块 / kb_c 块对角的前缀和前提，同 _stress_species 契约）"
        )
    return expected


def _build_tables(
    atoms_per_type: tuple[int, ...],
    angular_momenta_per_type: tuple[tuple[int, ...], ...],
    radial_counts_per_type: tuple[MappingProxyType, ...],
):
    """按规范序（KB 列序）铺平双向索引表并算两套列序投影（纯索引，无物理量）。"""
    ntyp = len(atoms_per_type)
    natom = sum(atoms_per_type)
    atom_starts = np.concatenate([[0], np.cumsum(atoms_per_type)]).astype(_INDEX_DTYPE)
    channel_blocks: list[MappingProxyType] = []
    channel_counts: dict[tuple[int, int], int] = {}
    type_ends: list[int] = []
    offset = 0
    for ityp in range(ntyp):
        nat = atoms_per_type[ityp]
        blocks: dict[int, tuple[int, int, int]] = {}
        for angular in angular_momenta_per_type[ityp]:
            nrdl = int(radial_counts_per_type[ityp][angular])
            blocks[angular] = (offset, nrdl, int(atom_starts[ityp]))
            channel_counts[(ityp, angular)] = nat * (2 * angular + 1) * nrdl
            offset += nat * (2 * angular + 1) * nrdl
        channel_blocks.append(MappingProxyType(blocks))
        type_ends.append(offset)
    rank = offset
    type_column_offsets = (0,) + tuple(type_ends)

    index_type = np.empty(rank, dtype=_INDEX_DTYPE)
    index_atom = np.empty(rank, dtype=_INDEX_DTYPE)
    index_l = np.empty(rank, dtype=_INDEX_DTYPE)
    index_irdl = np.empty(rank, dtype=_INDEX_DTYPE)
    index_m = np.empty(rank, dtype=_INDEX_DTYPE)
    pwproj_columns = np.empty(rank, dtype=_INDEX_DTYPE)
    pwproj_offset = 0
    for ityp in range(ntyp):
        nat = atoms_per_type[ityp]
        atom_start = int(atom_starts[ityp])
        running_channels = 0
        for angular in angular_momenta_per_type[ityp]:
            nrdl = int(radial_counts_per_type[ityp][angular])
            base = channel_blocks[ityp][angular][0]
            block = nat * (2 * angular + 1) * nrdl
            m_gate = np.arange(-angular, angular + 1, dtype=_INDEX_DTYPE)[:, None, None]
            atom_gate = np.arange(atom_start, atom_start + nat, dtype=_INDEX_DTYPE)[None, :, None]
            irdl_gate = np.arange(nrdl, dtype=_INDEX_DTYPE)[None, None, :]
            shape = (2 * angular + 1, nat, nrdl)
            index_type[base : base + block] = ityp
            index_l[base : base + block] = angular
            index_m[base : base + block] = np.broadcast_to(m_gate, shape).ravel()
            index_atom[base : base + block] = np.broadcast_to(atom_gate, shape).ravel()
            index_irdl[base : base + block] = np.broadcast_to(irdl_gate, shape).ravel()
            pwproj_index = (
                pwproj_offset
                + running_channels * natom
                + (m_gate + angular) * natom
                + atom_gate
                + irdl_gate * (2 * angular + 1) * natom
            )
            pwproj_columns[base : base + block] = np.broadcast_to(pwproj_index, shape).ravel()
            running_channels += nrdl * (2 * angular + 1)
        pwproj_offset += natom * running_channels
    for array in (
        index_type,
        index_atom,
        index_l,
        index_irdl,
        index_m,
        pwproj_columns,
    ):
        array.setflags(write=False)
    return {
        "ntyp": ntyp,
        "natom": natom,
        "rank": rank,
        "type_column_offsets": type_column_offsets,
        "channel_blocks": tuple(channel_blocks),
        "channel_column_counts": MappingProxyType(channel_counts),
        "index_type": index_type,
        "index_atom": index_atom,
        "index_l": index_l,
        "index_irdl": index_irdl,
        "index_m": index_m,
        "pwproj_columns": pwproj_columns,
        "pwproj_column_total": pwproj_offset,
    }


def _read_only_copy(array: NDArray[np.int64]) -> NDArray[np.int64]:
    copy = np.array(array, dtype=_INDEX_DTYPE, copy=True)
    copy.setflags(write=False)
    return copy


class AtomicRadialFlattenedMapping:
    """不可变 ``(ityp, iat, l, irdl, m) ↔ irdl_glb`` 显式双射（契约见模块 docstring）。

    构建后冻结：无任何可变入口；公开的数组返回值均为只读副本（改不到内部状态）。
    """

    __slots__ = (
        "_ntyp",
        "_natom",
        "_rank",
        "_atoms_per_type",
        "_angular_momenta_per_type",
        "_radial_counts_per_type",
        "_type_column_offsets",
        "_channel_blocks",
        "_channel_column_counts",
        "_atom_type",
        "_index_type",
        "_index_atom",
        "_index_l",
        "_index_irdl",
        "_index_m",
        "_pwproj_columns",
        "_pwproj_column_total",
    )

    def __init__(
        self,
        atoms_per_type: Sequence[int],
        angular_momenta_per_type: Sequence[Sequence[int]],
        radial_counts_per_type: Sequence[Mapping[int, int]],
        *,
        species_index: Sequence[int] | NDArray[np.integer] | None = None,
    ) -> None:
        atoms = _parse_atoms_per_type(atoms_per_type)
        ntyp = len(atoms)
        momenta = _parse_angular_momenta(angular_momenta_per_type, ntyp)
        radial_counts = _parse_radial_counts(radial_counts_per_type, momenta)
        expected_atoms = _atom_types_from_cluster(atoms)
        atom_type = _validate_species_index(species_index, atoms, expected_atoms, ntyp)
        atom_type = _read_only_copy(atom_type)
        tables = _build_tables(atoms, momenta, radial_counts)
        values = {
            "_ntyp": ntyp,
            "_natom": tables["natom"],
            "_rank": tables["rank"],
            "_atoms_per_type": atoms,
            "_angular_momenta_per_type": momenta,
            "_radial_counts_per_type": radial_counts,
            "_type_column_offsets": tables["type_column_offsets"],
            "_channel_blocks": tables["channel_blocks"],
            "_channel_column_counts": tables["channel_column_counts"],
            "_atom_type": atom_type,
            "_index_type": tables["index_type"],
            "_index_atom": tables["index_atom"],
            "_index_l": tables["index_l"],
            "_index_irdl": tables["index_irdl"],
            "_index_m": tables["index_m"],
            "_pwproj_columns": tables["pwproj_columns"],
            "_pwproj_column_total": tables["pwproj_column_total"],
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} 构建后冻结，禁改属性 {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} 构建后冻结，禁删属性 {name!r}")

    # ---- 生成参数 / 派生量（只读） -------------------------------------------------
    @property
    def ntyp(self) -> int:
        """物种数 ``ntyp``。"""
        return self._ntyp

    @property
    def natom(self) -> int:
        """原子总数 ``Σ_ityp nat_ityp``。"""
        return self._natom

    @property
    def rank(self) -> int:
        """irdl_glb 值域大小 ``Σ_ityp nat_ityp·Σ_l nrdl·(2l+1)``（= KB 列数）。"""
        return self._rank

    @property
    def atoms_per_type(self) -> tuple[int, ...]:
        """每物种原子数（只读元组）。"""
        return self._atoms_per_type

    @property
    def angular_momenta_per_type(self) -> tuple[tuple[int, ...], ...]:
        """每物种角动量 l 列表（严格升序去重，只读元组）。"""
        return self._angular_momenta_per_type

    @property
    def radial_counts_per_type(self) -> tuple[MappingProxyType, ...]:
        """每物种 ``{l: nrdl}`` 径向函数计数（只读映射）。"""
        return self._radial_counts_per_type

    @property
    def type_column_offsets(self) -> tuple[int, ...]:
        """逐 ityp 列偏移前缀和（长 ``ntyp+1``，末项 = ``rank``）。"""
        return self._type_column_offsets

    @property
    def channel_column_counts(self) -> MappingProxyType:
        """逐 ``(ityp, l)`` 通道列数 ``nat_ityp·nrdl·(2l+1)``（只读映射）。"""
        return self._channel_column_counts

    @property
    def pwproj_column_total(self) -> int:
        """pwproj 列块总长 ``Σ_ityp natom·Σ_l nrdl·(2l+1)``（每物种块含全部原子）。"""
        return self._pwproj_column_total

    # ---- 双向查询（O(1)） ---------------------------------------------------------
    def index_of(self, ityp: int, iat: int, l: int, irdl: int, m: int) -> int:
        """``(ityp, iat, l, irdl, m) → irdl_glb``；非法分量抛 ``ValueError``。"""
        type_index = self._require_type(ityp)
        atom_index = _checked_index(iat, self._natom, "iat")
        if int(self._atom_type[atom_index]) != type_index:
            raise ValueError(
                f"iat={atom_index} 归属物种 {int(self._atom_type[atom_index])}，"
                f"与 ityp={type_index} 不一致"
            )
        angular = _require_int(l, "l")
        block = self._channel_blocks[type_index].get(angular)
        if block is None:
            raise ValueError(
                f"物种 {type_index} 不含 l={angular} 通道（l 列表 "
                f"{list(self._angular_momenta_per_type[type_index])}）"
            )
        base, nrdl, atom_start = block
        radial_index = _checked_index(irdl, nrdl, "irdl")
        magnetic = _require_int(m, "m")
        if magnetic < -angular or magnetic > angular:
            raise ValueError(f"m={magnetic} 越界：l={angular} 要求 −l..+l 即 [{-angular}, {angular}]")
        atom_local = atom_index - atom_start
        nat = self._atoms_per_type[type_index]
        return base + ((magnetic + angular) * nat + atom_local) * nrdl + radial_index

    def tuple_of(self, index: int) -> tuple[int, int, int, int, int]:
        """``irdl_glb → (ityp, iat, l, irdl, m)``；越界抛 ``ValueError``。"""
        flat_index = _checked_index(index, self._rank, "irdl_glb")
        return (
            int(self._index_type[flat_index]),
            int(self._index_atom[flat_index]),
            int(self._index_l[flat_index]),
            int(self._index_irdl[flat_index]),
            int(self._index_m[flat_index]),
        )

    def select_indices(
        self,
        *,
        ityp: int | None = None,
        iat: int | None = None,
        l: int | None = None,
    ) -> NDArray[np.int64]:
        """按 ityp/iat/l 切片，返回升序 irdl_glb 数组（只读副本；无匹配为空数组）。"""
        mask = np.ones(self._rank, dtype=bool)
        resolved_type: int | None = None
        if ityp is not None:
            resolved_type = self._require_type(ityp)
            mask &= self._index_type == resolved_type
        if iat is not None:
            atom_index = _checked_index(iat, self._natom, "iat")
            atom_type = int(self._atom_type[atom_index])
            if resolved_type is not None and atom_type != resolved_type:
                raise ValueError(
                    f"iat={atom_index} 归属物种 {atom_type}，与 ityp={resolved_type} 不一致"
                )
            resolved_type = atom_type
            mask &= self._index_atom == atom_index
        if l is not None:
            angular = _require_int(l, "l")
            if angular < 0:
                raise ValueError(f"l={angular} < 0")
            if resolved_type is not None:
                if angular not in self._channel_blocks[resolved_type]:
                    raise ValueError(
                        f"物种 {resolved_type} 不含 l={angular} 通道（l 列表 "
                        f"{list(self._angular_momenta_per_type[resolved_type])}）"
                    )
            elif not any(angular in blocks for blocks in self._channel_blocks):
                raise ValueError(f"没有任何物种含 l={angular} 通道")
            mask &= self._index_l == angular
        indices = np.flatnonzero(mask).astype(_INDEX_DTYPE, copy=False)
        indices.setflags(write=False)
        return indices

    # ---- 两套既有列序的投影/置换表 -------------------------------------------------
    def kb_column_indices(self) -> NDArray[np.int64]:
        """KB 列序投影：第 j 项 = irdl_glb j 的 KB 列号（规范序即 KB 列序 ⇒ 恒等）。"""
        return _read_only_copy(np.arange(self._rank, dtype=_INDEX_DTYPE))

    def pwproj_column_indices(self) -> NDArray[np.int64]:
        """pwproj 列序投影：第 j 项 = irdl_glb j 的 pwproj 列号。

        规范序 = KB 列序，故第 j 项即 KB 列 j 在 pwproj 列块中的源列（25d-1 置换表推广）。
        """
        return _read_only_copy(self._pwproj_columns)

    # ---- 内部 ---------------------------------------------------------------------
    def _require_type(self, ityp: int) -> int:
        return _checked_index(ityp, self._ntyp, "ityp")
