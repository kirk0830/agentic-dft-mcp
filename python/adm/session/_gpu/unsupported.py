"""``GpuSession`` 的 wave-22 declare-unsupported 同形桩（B10）。

wave-22 在 threads 轨新增的盒格点/盒缓存/谱/耦合/KB act 公开原语在 GPU 轨**未提供数值实现**
（既定口径：declare-unsupported）。本模块是**无状态 mixin**，只为每个公开名补同名同参数表的
桩：``inspect.signature`` 逐项同形（名 / 种类 / 默认值），桩体一律显式 ``NotImplementedError``
（禁伪造成功/禁占位返回值）。真 GPU 支持另议，不在本卡范围。

方法面按 wave-22 原语家族组织（B1 盒几何、B2a 盒缓存、B2b psinkr/vloc_lr、B3 BoxFft /
BoxSpectral、B4 耦合）；threads 轨是公开面权威（:mod:`adm.session._threads` 的 mixin 集合）。

〔wave-25/G1：B1 盒自有格点五场 + offsets 的 device 化已实现（``BoxOps`` 提供盒几何访问器
/分配原语），故本 mixin 不再覆盖 ``boxes_ready`` / ``allocate_boxes`` / ``boxes_descriptor`` /
``box_grid_*`` / ``push_box_grid_*``。〕

〔wave-25/G2：B2a 盒缓存（S1 样条 + S2 七表 + ``box_beta_y_gradient``）的 cupy device 建表
与 B1 球格点两表（``box_spherical_points`` / ``box_spherical_weights``）已实现（``BoxCacheOps``
＋ ``BoxOps`` 提供访问器），故本 mixin 不再覆盖这些名；B2b/B3/B4/B6a 桩仍 declare-unsupported，
留 G3-G8 逐卡解除。〕

〔wave-25/G3：B3 盒局域 FFT / NUFFT 的 setup/plan/窗基础设施已 device 化（``BoxFftOps`` /
``BoxSpectralOps`` 提供 ``*_ready`` / ``init_box_*`` / ``*_descriptor``），故本 mixin 不再覆盖
这些名；``box_fft_to_g`` / ``box_fft_g_to_boxes`` act 桩仍 declare-unsupported。〕

〔wave-25/G4：B3 NUFFT ``spread_g_to_boxes`` / ``gather_boxes_to_g`` 与 B4 上盒/回积
``upload_wave_to_boxes`` / ``accumulate_boxes_to_grid`` 的 device act 已实现（``BoxSpectralOps``
＋ ``BoxCouplingOps`` 提供），故本 mixin 不再覆盖这 4 个名（BoxFft act 于 G4b 补全，见下）。〕

〔wave-25/G4b：B3 BoxFft act ``box_fft_to_g`` / ``box_fft_g_to_boxes`` 已实现（``BoxFftOps``
GPU 支委托 ``_gpu/box_fft.py`` 消费 G3 cuFFT plan 缓存），故本 mixin 不再覆盖这 2 个名。〕

〔wave-25/G6a：B2b ``vloc_lr_g`` 家族已 device 化，不再 declare-unsupported——本类直接继承
既有 ``VlocLrOps``（唯一实现、无第二份委托），GPU 支在 ``_vloc_lr.py`` ＋
``_gpu/box_vloc_act.py``。〕

〔wave-25/G6c：``kb`` 小盒 act 的 GPU 支已实装（``_expression_box`` gpu 支 →
``_gpu/box_kb_act.py``，消费 G7 求积/上球点核）；**psinkr 桩仍保留**——GPU kb act 的 s=1
命中路改用 G4 ``_grid_field(refine=1)``（每 act 一次 cuFFT ifft，沿 G6a ``vloc_sr`` 先例替代
psinkr 惰性块），psinkr GPU 化登记后续优化。〕
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._vloc_lr import VlocLrOps

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class UnsupportedWave22Ops(VlocLrOps):
    """wave-22 threads 公开原语的 GPU declare-unsupported 同形桩 mixin。

    ``vloc_lr_g`` 家族（:class:`adm.session._vloc_lr.VlocLrOps`）已 device 化（wave-25/G6a），
    由基类提供唯一实现；本类只余 psinkr（G6c 后仍保留：GPU kb act 用 cuFFT 替命中路）与
    box→rank（GPU 退休）桩。
    """

    # ---- B2b psinkr ---------------------------------------------------------------
    @property
    def psinkr_ready(self) -> bool:
        """sin(K·r) 表就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：psinkr_ready（wave-22/B2b）")

    def ensure_psinkr(self, ik: int, iband: int) -> NDArray[np.complex128]:
        """按需构建 psinkr（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：ensure_psinkr（wave-22/B2b）")

    def psinkr_descriptor(self) -> dict[str, object]:
        """psinkr 描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：psinkr_descriptor（wave-22/B2b）"
        )

    def invalidate_psinkr(self, ik: int | None = None) -> None:
        """作废 psinkr（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：invalidate_psinkr（wave-22/B2b）")

    def psinkr(self) -> NDArray[np.complex128]:
        """psinkr 读视图（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：psinkr（wave-22/B2b）")

    def push_psinkr(self, values: object) -> NDArray[np.complex128]:
        """写 psinkr（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：push_psinkr（wave-22/B2b）")

    # ---- B6a-1a 盒→rank 划分计划（_box_rank） ---------------------------------------
    @property
    def box_rank_ready(self) -> bool:
        """盒→rank 划分计划就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_rank_ready（wave-22/B6a-1a）")

    def init_box_rank_plan(self) -> None:
        """构建盒→rank 划分计划（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：init_box_rank_plan（wave-22/B6a-1a）"
        )

    def box_rank_descriptor(self) -> dict[str, object]:
        """盒→rank 划分计划描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_rank_descriptor（wave-22/B6a-1a）"
        )

    def box_rank_ranges(self) -> NDArray[np.float64]:
        """owned 区间表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_rank_ranges（wave-22/B6a-1a）"
        )

    def box_rank_route(self) -> NDArray[np.float64]:
        """盒→rank 路由表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_rank_route（wave-22/B6a-1a）"
        )
