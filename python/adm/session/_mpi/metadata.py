"""`FETCH_METADATA` 的解码 + 缓存（15 项冻结 schema，ADR-0041 D7 + M2d）。

wire 上这 15 项是**逐 rank 计数**（``rank_nplane`` / ``wave_ngmax`` 两个数组），**没有索引表**
（M1 §B 冻结 schema）——这正是 M3b 卡 R2 裁决的由来：布局表只能由客户端复算
（``layout.Layout``），本模块只负责把计数解出来并做**缓存失效**（setup / allocate_* / clean
都会改这些值）。

缓存语义（卡面「标量访问器 → FETCH_METADATA 缓存，setup/prepare/clean 失效」）：一次 RPC 后
把不可变的 :class:`Metadata` 快照留住；任何生命周期变更都把它丢掉，下次访问重取——绝不返回
可能过期的就绪位/带数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from adm.rpc import ops

from .transport import require_status_ok

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

#: 回复字段数（`REPLY_SCHEMA[OP_FETCH_METADATA]` 的唯一权威是 `adm.rpc.ops`）。
_METADATA_FIELDS = len(ops.REPLY_SCHEMA[ops.OP_FETCH_METADATA])


@dataclass(frozen=True)
class Metadata:
    """一次 `FETCH_METADATA` 的解码结果（不可变快照）。

    ``nplane_local`` / ``ng_local_density`` 是**rank0 的本地量**（server 只回 rank0 的值）；
    MPI 轨的公开标量访问器按 ADR-0041 D7「MPI 口径 = 全局等价量」改用：
    ``nplane_local -> ngrid_z``、``ng_local_density -> ngrid_x·ngrid_y·ngrid_z``。
    逐 rank 的真值在 ``rank_nplane`` 数组里，供 :meth:`adm.session._mpi.layout.Layout.check_counts`
    交叉校验。
    """

    ngrid_x: int
    ngrid_y: int
    ngrid_z: int
    volume: float
    nk: int
    nband: int
    expansion_factor: int
    n_threads: int
    nplane_local: int
    ng_local_density: int
    natom: int
    nspecies: int
    ready_mask: int
    rank_nplane: NDArray[np.int32]
    wave_ngmax: NDArray[np.int32]

    @classmethod
    def from_fields(cls, fields: Sequence[object]) -> Metadata:
        """15 项 → 快照（项数不符即协议错误：schema 与 server 漂移）。"""
        if len(fields) != _METADATA_FIELDS:
            raise ValueError(
                f"FETCH_METADATA 回复 {len(fields)} 项，与冻结 schema 的 {_METADATA_FIELDS} 项不符"
            )
        rank_nplane = np.asarray(fields[13], dtype=np.int32).reshape(-1)
        wave_ngmax = np.asarray(fields[14], dtype=np.int32).reshape(-1)
        return cls(
            ngrid_x=int(fields[0]),
            ngrid_y=int(fields[1]),
            ngrid_z=int(fields[2]),
            volume=float(fields[3]),
            nk=int(fields[4]),
            nband=int(fields[5]),
            expansion_factor=int(fields[6]),
            n_threads=int(fields[7]),
            nplane_local=int(fields[8]),
            ng_local_density=int(fields[9]),
            natom=int(fields[10]),
            nspecies=int(fields[11]),
            ready_mask=int(fields[12]),
            rank_nplane=rank_nplane,
            wave_ngmax=wave_ngmax,
        )

    @property
    def npt(self) -> int:
        """全网格点数（串行等价量；server 的 ``ng_local_density`` 只是 rank0 的本地行数）。"""
        return self.ngrid_x * self.ngrid_y * self.ngrid_z

    @property
    def setup_done(self) -> bool:
        return bool(self.ready_mask & ops.READY_SETUP)

    @property
    def eigensolve_ready(self) -> bool:
        return bool(self.ready_mask & ops.READY_EIGENSOLVE)

    @property
    def kb_ready(self) -> bool:
        return bool(self.ready_mask & ops.READY_KB)

    @property
    def rho_ready(self) -> bool:
        return bool(self.ready_mask & ops.READY_RHO)

    @property
    def potential_ready(self) -> bool:
        return bool(self.ready_mask & ops.READY_POTENTIAL)

    @property
    def forces_ready(self) -> bool:
        return bool(self.ready_mask & ops.READY_FORCES)

    @property
    def stress_ready(self) -> bool:
        """应力 staging 就绪位（``prepare_stress`` 之后；16c-4c 新增的位，schema 不变）。"""
        return bool(self.ready_mask & ops.READY_STRESS)

    @property
    def pwproj_ready(self) -> bool:
        """pwproj F 组就绪位（``prepare_pwproj`` 之后；25e-1a 新增的位，schema 不变）。"""
        return bool(self.ready_mask & ops.READY_PWPROJ)

    @property
    def boxes_ready(self) -> bool:
        """小盒几何槽就绪位（``OP_PREPARE_BOXES`` 之后；wave-21/E3 新增的位，schema 不变）。"""
        return bool(self.ready_mask & ops.READY_BOXES)

    @property
    def box_spherical_ready(self) -> bool:
        """球格点求积表槽就绪位（``OP_PREPARE_BOX_SPHERICAL`` 之后；wave-21/E4 新位）。"""
        return bool(self.ready_mask & ops.READY_BOX_SPHERICAL)

    @property
    def vloc_lr_ready(self) -> bool:
        """长程局域势 G 表就绪位（``OP_PREPARE_VLOC_LR`` 之后；wave-22/B2b 新位，schema 不变）。"""
        return bool(self.ready_mask & ops.READY_VLOC_LR)

    @property
    def psinkr_ready(self) -> bool:
        """psinkr 惰性块就绪位（已 ensure 且标签未失效；wave-22/B2b 新位，schema 不变）。"""
        return bool(self.ready_mask & ops.READY_PSINKR)

    @property
    def box_fft_ready(self) -> bool:
        """盒局域 FFT plan 缓存就绪位（``OP_PREPARE_BOX_FFT`` 之后；wave-22/B3 新位）。"""
        return bool(self.ready_mask & ops.READY_BOX_FFT)

    @property
    def box_spectral_ready(self) -> bool:
        """盒局域 NUFFT 句柄就绪位（``OP_PREPARE_BOX_SPECTRAL`` 之后；wave-22/B3 新位）。"""
        return bool(self.ready_mask & ops.READY_BOX_SPECTRAL)

    @property
    def box_rank_ready(self) -> bool:
        """盒→rank 划分计划就绪位（``OP_PREPARE_BOX_RANK`` 之后；wave-22/B6a-1a 新位）。"""
        return bool(self.ready_mask & ops.READY_BOX_RANK)

    def check_rank_count(self, n_ranks: int) -> None:
        """逐 rank 表项数须等于连接协商出的 rank 数（HELLO 已校验，这里防表/连接漂移）。"""
        if self.rank_nplane.size != int(n_ranks) or self.wave_ngmax.size != int(n_ranks):
            raise ValueError(
                f"FETCH_METADATA 逐 rank 表项数（{self.rank_nplane.size}/{self.wave_ngmax.size}）"
                f"与 n_ranks {int(n_ranks)} 不符"
            )


def fetch_metadata(call: Callable[[int, Sequence[object]], tuple[int, list[object], str]]) -> Metadata:
    """一次 `FETCH_METADATA`（``call`` = session 的锁步 RPC 包装）。"""
    _status, fields = require_status_ok(
        ops.OP_FETCH_METADATA, call(ops.OP_FETCH_METADATA, [])
    )
    return Metadata.from_fields(fields)
