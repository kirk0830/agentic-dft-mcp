"""KB 耦合逐物种块观测面（25e-3a；25f-4 块契约）：facade / threads 的 1:1 委托 mixin。

**为什么单独成文件**：:mod:`adm.session._threads` 与 :mod:`adm.session._facade` 都贴着
ADR-0028 的 500 行代码硬门，逐方法复制访问器会把两处顶破门（同 :mod:`adm.session._pwproj`
的拆出理由）。本 mixin 只做委托：threads 轨直达 ``CpuCalculationContext`` 的块访问器
（``kb_c_block`` / ``kb_c_block_count``），MPI / GPU 轨委托实现对象的同名访问器；不含数值。

**块契约（25f-4 / ADR-0055 D2）**：驻留耦合存储是 ntyp 个逐物种块 ``D_κ``（``(rank_κ, rank_κ)``
行主序，Hartree；跨物种块外恒 0 不物化）。块列偏移前缀和 ``[0, rank_0, rank_0+rank_1, ...]``
（末项 = ``kb_rank``）给出各块在 ``kb_p(ik)`` 列序中的位置；单块（``allocate_forces`` 前）即
``[0, kb_rank]``。

**只读观测**：三轨 ``kb_c_block(kappa)`` 都返回只读 numpy（threads 是驻留视图置只读位；MPI/GPU
是快照副本）。写耦合走新 push 面 ``push_kb_c_block``（内部 staging 用），不经本访问器。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class KbBlockOps:
    """KB 耦合块观测面的逐方法 1:1 委托（公开入口是 ``Session``；本类不独立实例化）。"""

    def kb_c_block(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 KB 耦合块 ``D_κ``：``(rank_κ, rank_κ)`` float64，单位 **Hartree**。

        25f-4（ADR-0055 D2）块契约的公开观测面：驻留存储的单一权威是逐物种块（跨物种块外恒 0
        不物化；``rank_κ = natom_κ·每原子列数``，块列偏移见 :meth:`kb_c_block_offsets`）。只读
        观测（threads 只读视图 / mpi 快照 / gpu 副本），**不经此写耦合**（热路径写走 staging 的
        ``push_kb_c_block``）。``allocate_forces`` 之前布局是单块 ``(kb_rank, kb_rank)``。
        """
        owner = getattr(self, "_impl", self)
        context = getattr(owner, "_context", None)
        if context is not None:
            view = context.kb_c_block(int(kappa))
            view.setflags(write=False)
            return view
        return owner.kb_c_block(int(kappa))

    @property
    def kb_c_block_count(self) -> int:
        """KB 耦合块数（``kb`` 组就绪后：``allocate_forces`` 后 = 物种数；否则单块 1；未就绪 0）。"""
        owner = getattr(self, "_impl", self)
        context = getattr(owner, "_context", None)
        if context is not None:
            return int(context.kb_c_block_count)
        return int(owner.kb_c_block_count)

    def kb_c_block_offsets(self) -> list[int]:
        """KB 耦合块列偏移前缀和（长 ``nblocks+1``：首 0、末 ``kb_rank``；块 ``kappa`` 宽 =
        ``offsets[kappa+1] − offsets[kappa]``）。未就绪（块数 0）返回空表。"""
        owner = getattr(self, "_impl", self)
        context = getattr(owner, "_context", None)
        if context is not None:
            offsets = [0]
            for kappa in range(int(context.kb_c_block_count)):
                offsets.append(offsets[-1] + int(context.kb_c_block(kappa).shape[0]))
            return offsets
        return [int(value) for value in owner.kb_c_block_offsets()]


def kb_c_block_layout(
    session: object,
) -> tuple[list[NDArray[np.float64]], list[int]]:
    """取逐物种耦合块与块列偏移（25f-4 块契约）：返 ``(blocks, offsets)``，blocks 每项
    ``(rank_κ, rank_κ)``、offsets 为长 ``nblocks+1`` 的列偏移前缀和（末项须等于 ``kb_rank``）。

    消费方（能量装配 / 表达式参考组合 / 自定义项操作数导出）的唯一取块入口：禁在调用点自建
    全矩阵块对角（全矩阵观测 ``kb_c()`` 25e-3b 已删），也禁另算偏移前缀和。
    """
    offsets = [int(value) for value in session.kb_c_block_offsets()]  # type: ignore[attr-defined]
    if len(offsets) < 2:
        raise RuntimeError("kb_c_block_layout: KB 耦合块未就绪（先 allocate_kb）")
    blocks: list[NDArray[np.float64]] = []
    for kappa in range(len(offsets) - 1):
        width = offsets[kappa + 1] - offsets[kappa]
        values = session.kb_c_block(kappa)  # type: ignore[attr-defined]
        blocks.append(np.asarray(values, dtype=np.float64).reshape(width, width))
    rank = int(session.kb_rank)  # type: ignore[attr-defined]
    if offsets[-1] != rank:
        raise ValueError(
            f"kb_c_block_layout: 块列偏移末项 {offsets[-1]} != kb_rank {rank}（块布局与 kb_p 列序不一致）"
        )
    return blocks, offsets
