"""``GpuSession`` 的 wave-22 declare-unsupported 同形桩（B10）。

wave-22 在 threads 轨新增的盒格点/盒缓存/谱/耦合/KB act 公开原语在 GPU 轨**未提供数值实现**
（既定口径：declare-unsupported）。本模块是**无状态 mixin**，只为每个公开名补同名同参数表的
桩：``inspect.signature`` 逐项同形（名 / 种类 / 默认值），桩体一律显式 ``NotImplementedError``
（禁伪造成功/禁占位返回值）。真 GPU 支持另议，不在本卡范围。

方法面按 wave-22 原语家族组织（B1 盒几何、B2a 盒缓存、B2b psinkr/vloc_lr、B3 BoxFft /
BoxSpectral、B4 耦合）；threads 轨是公开面权威（:mod:`adm.session._threads` 的 mixin 集合）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class UnsupportedWave22Ops:
    """wave-22 threads 公开原语的 GPU declare-unsupported 同形桩 mixin。"""

    # ---- B1 盒几何（_boxes） ------------------------------------------------------
    @property
    def boxes_ready(self) -> bool:
        """盒几何槽就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：boxes_ready（wave-22/B1）")

    def allocate_boxes(
        self,
        rc_by_species: object,
        eta: float = 15.0,
        spherical_radial_order: object = None,
        spherical_angular_order: object = None,
        box_refine_by_species: object = None,
        box_margin: object = None,
    ) -> None:
        """盒几何驻留槽分配 + 一次性下推（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：allocate_boxes（wave-22/B1）")

    def boxes_descriptor(self) -> dict[str, object]:
        """当前盒几何描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：boxes_descriptor（wave-22/B1）")

    def box_grid_origin(self) -> NDArray[np.float64]:
        """盒自有格点原点表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_grid_origin（wave-22/B1）")

    def box_grid_spacing(self) -> NDArray[np.float64]:
        """盒自有格点格距表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_grid_spacing（wave-22/B1）")

    def box_grid_shape(self) -> NDArray[np.float64]:
        """盒自有格点尺寸表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_grid_shape（wave-22/B1）")

    def box_grid_weights(self) -> NDArray[np.float64]:
        """盒自有格点求积权重（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_grid_weights（wave-22/B1）")

    def box_grid_mask(self) -> NDArray[np.float64]:
        """盒自有格点 Wang mask 采样（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_grid_mask（wave-22/B1）")

    def box_spherical_points(self) -> NDArray[np.float64]:
        """球格点相对偏移表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_spherical_points（wave-22/B1）"
        )

    def box_spherical_weights(self) -> NDArray[np.float64]:
        """球格点求积权重（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_spherical_weights（wave-22/B1）"
        )

    def push_box_grid_origin(self, values: object) -> NDArray[np.float64]:
        """写 box_grid_origin（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_grid_origin（wave-22/B1）"
        )

    def push_box_grid_spacing(self, values: object) -> NDArray[np.float64]:
        """写 box_grid_spacing（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_grid_spacing（wave-22/B1）"
        )

    def push_box_grid_shape(self, values: object) -> NDArray[np.float64]:
        """写 box_grid_shape（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_grid_shape（wave-22/B1）"
        )

    def push_box_grid_weights(self, values: object) -> NDArray[np.float64]:
        """写 box_grid_weights（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_grid_weights（wave-22/B1）"
        )

    def push_box_grid_mask(self, values: object) -> NDArray[np.float64]:
        """写 box_grid_mask（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_grid_mask（wave-22/B1）"
        )

    def push_box_spherical_points(self, values: object) -> NDArray[np.float64]:
        """写 box_spherical_points（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_spherical_points（wave-22/B1）"
        )

    def push_box_spherical_weights(self, values: object) -> NDArray[np.float64]:
        """写 box_spherical_weights（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_spherical_weights（wave-22/B1）"
        )

    # ---- B2a 盒缓存（_box_cache） -------------------------------------------------
    @property
    def box_cache_ready(self) -> bool:
        """盒缓存就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_cache_ready（wave-22/B2a）")

    def init_box_cache(self, species_bag: object) -> None:
        """构建盒缓存（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：init_box_cache（wave-22/B2a）")

    def box_cache_descriptor(self) -> dict[str, object]:
        """盒缓存描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_cache_descriptor（wave-22/B2a）"
        )

    @property
    def box_spline_build_count(self) -> int:
        """盒样条表构建计数（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_spline_build_count（wave-22/B2a）"
        )

    @property
    def box_table_build_count(self) -> int:
        """盒表构建计数（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_table_build_count（wave-22/B2a）"
        )

    def box_beta_y_uniform(self) -> NDArray[np.float64]:
        """均匀盒 beta_y 表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_beta_y_uniform（wave-22/B2a）"
        )

    def box_beta_y_spherical(self) -> NDArray[np.float64]:
        """球格点盒 beta_y 表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_beta_y_spherical（wave-22/B2a）"
        )

    def box_short_values(self) -> NDArray[np.float64]:
        """盒短程值表（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_short_values（wave-22/B2a）")

    def box_upload_weights(self) -> NDArray[np.float64]:
        """盒上传权重（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_upload_weights（wave-22/B2a）")

    def box_upload_offsets(self) -> NDArray[np.float64]:
        """盒上传偏移（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_upload_offsets（wave-22/B2a）")

    def spherical_upload_weights(self) -> NDArray[np.float64]:
        """球格点上传权重（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：spherical_upload_weights（wave-22/B2a）"
        )

    def spherical_upload_offsets(self) -> NDArray[np.float64]:
        """球格点上传偏移（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：spherical_upload_offsets（wave-22/B2a）"
        )

    def push_box_beta_y_uniform(self, values: object) -> NDArray[np.float64]:
        """写 box_beta_y_uniform（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_beta_y_uniform（wave-22/B2a）"
        )

    def push_box_beta_y_spherical(self, values: object) -> NDArray[np.float64]:
        """写 box_beta_y_spherical（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_beta_y_spherical（wave-22/B2a）"
        )

    def push_box_short_values(self, values: object) -> NDArray[np.float64]:
        """写 box_short_values（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_short_values（wave-22/B2a）"
        )

    def push_box_upload_weights(self, values: object) -> NDArray[np.float64]:
        """写 box_upload_weights（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_upload_weights（wave-22/B2a）"
        )

    def push_box_upload_offsets(self, values: object) -> NDArray[np.float64]:
        """写 box_upload_offsets（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_box_upload_offsets（wave-22/B2a）"
        )

    def push_spherical_upload_weights(self, values: object) -> NDArray[np.float64]:
        """写 spherical_upload_weights（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_spherical_upload_weights（wave-22/B2a）"
        )

    def push_spherical_upload_offsets(self, values: object) -> NDArray[np.float64]:
        """写 spherical_upload_offsets（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：push_spherical_upload_offsets（wave-22/B2a）"
        )

    # ---- B2b psinkr / vloc_lr -----------------------------------------------------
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

    @property
    def vloc_lr_g_ready(self) -> bool:
        """局域长程势 G 空间就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：vloc_lr_g_ready（wave-22/B2b）")

    def init_vloc_lr_g(self) -> dict[str, object]:
        """构建 vloc_lr_g（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：init_vloc_lr_g（wave-22/B2b）")

    def vloc_lr_g_descriptor(self) -> dict[str, object]:
        """vloc_lr_g 描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：vloc_lr_g_descriptor（wave-22/B2b）"
        )

    @property
    def vloc_lr_g_build_count(self) -> int:
        """vloc_lr_g 构建计数（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：vloc_lr_g_build_count（wave-22/B2b）"
        )

    def vloc_lr_g(self) -> NDArray[np.complex128]:
        """vloc_lr_g 读视图（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：vloc_lr_g（wave-22/B2b）")

    def push_vloc_lr_g(self, values: object) -> NDArray[np.complex128]:
        """写 vloc_lr_g（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：push_vloc_lr_g（wave-22/B2b）")

    # ---- B3 BoxFft / BoxSpectral --------------------------------------------------
    @property
    def box_fft_ready(self) -> bool:
        """BoxFft 就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_fft_ready（wave-22/B3）")

    def init_box_fft(self) -> None:
        """构建 BoxFft（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：init_box_fft（wave-22/B3）")

    def box_fft_descriptor(self) -> dict[str, object]:
        """BoxFft 描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_fft_descriptor（wave-22/B3）")

    def box_fft_to_g(self, values: object, nbands: int) -> NDArray[np.complex128]:
        """盒格点 → G 空间（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_fft_to_g（wave-22/B3）")

    def box_fft_g_to_boxes(self, coeff: object, nbands: int) -> NDArray[np.complex128]:
        """G 空间 → 盒格点（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_fft_g_to_boxes（wave-22/B3）")

    @property
    def box_spectral_ready(self) -> bool:
        """BoxSpectral 就绪位（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：box_spectral_ready（wave-22/B3）")

    def init_box_spectral(self, kernel_width: int) -> None:
        """构建 BoxSpectral（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：init_box_spectral（wave-22/B3）")

    def box_spectral_descriptor(self) -> dict[str, object]:
        """BoxSpectral 描述符（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：box_spectral_descriptor（wave-22/B3）"
        )

    def spread_g_to_boxes(
        self,
        coefficients: object,
        nbands: int,
        ng: int,
        g_vectors: object,
    ) -> NDArray[np.complex128]:
        """G → 盒格点谱传播（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：spread_g_to_boxes（wave-22/B3）")

    def gather_boxes_to_g(
        self,
        values: object,
        nbands: int,
        ng: int,
        g_vectors: object,
    ) -> NDArray[np.complex128]:
        """盒格点 → G 谱聚集（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError("GPU 轨 declare-unsupported：gather_boxes_to_g（wave-22/B3）")

    # ---- B4 盒耦合 -----------------------------------------------------------------
    def upload_wave_to_boxes(
        self,
        ik: int,
        batch: NDArray[np.complex128],
        route: str = "grid_gather",
    ) -> NDArray[np.complex128]:
        """波函数上传到盒格点（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：upload_wave_to_boxes（wave-22/B4）"
        )

    def accumulate_boxes_to_grid(
        self,
        box_values: NDArray[np.complex128],
        nbands: int,
        grid_values: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """盒格点累加回全局网格（GPU 轨 declare-unsupported）。"""
        raise NotImplementedError(
            "GPU 轨 declare-unsupported：accumulate_boxes_to_grid（wave-22/B4）"
        )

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
