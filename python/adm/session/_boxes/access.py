"""盒几何驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；与 ``PwprojOps`` 同形态）。

**无状态**：只把访问器/写点/分配原语转发到 :mod:`adm.session._boxes.residency`（无实例状态、
无内存、无 RAII）。新盒自有格点五场的访问器与 legacy 四场同形（都走
``_read_box_array`` / ``_write_box_array``：threads 零拷贝驻留视图、mpi 经既有 Field wire）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .residency import (
    _boxes_ready,
    _owner,
    _read_box_array,
    _write_box_array,
    allocate_boxes,
    boxes_descriptor,
    spherical_grid_descriptor,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["BoxOps"]


class BoxOps:
    """盒几何驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；与 ``PwprojOps`` 同形态）。"""

    @property
    def boxes_ready(self) -> bool:
        """盒几何槽就绪位（allocate_boxes 完成且槽有效；setup/clean 后为假）。"""
        return _boxes_ready(_owner(self))

    def allocate_boxes(
        self,
        rc_by_species: object,
        eta: float = 15.0,
        spherical_radial_order: object = None,
        spherical_angular_order: object = None,
        box_refine_by_species: object = None,
        box_margin: object = None,
    ) -> None:
        """分配盒几何驻留槽并一次性下推（**setup 期一次性**；allocate_* 家族纪律）。

        消费既有 :func:`adm.scf.atom_box.build_atom_boxes`（legacy 全局子集几何）与
        :func:`adm.scf.box_local_grid.build_box_local_grids`（盒自有格点几何，ADR-0064 D2）：
        每原子一盒；legacy 四表（``grid_indices`` / ``quadrature_weights`` / ``periodic_images``
        / ``mask``）与盒自有格点五表（``grid_origin`` / ``grid_spacing`` / ``grid_shape`` /
        ``grid_weights`` / ``grid_mask``）连同 ``box_grid_offsets`` **一次性下推**到驻留槽
        （threads = C++ Buffer 槽；MPI = server ``OP_PREPARE_BOXES`` + ``FIELD_BOX_*``；GPU
        declare-unsupported 显式拒绝）。

        参数：
            rc_by_species: 每物种截断半径 ``r_c``（Bohr，长度 = 物种数；有限正数）。
            eta: Wang mask 参数 ``η = q_c·r_c``（推荐 15.0；无量纲正数）。
            spherical_radial_order / spherical_angular_order: 球格点阶数（两者同时给或同时省）。
            box_refine_by_species: 每物种**公度整数加密** ``s ≥ 1``（ADR-0064 D6.3 单一物理
                旋钮：盒格距 ``h = 全局 dx/s``，缺省 1）；须为长度 nspecies 的整数数组。
            box_margin: 盒半宽余量（Bohr，标量 ≥ 0；缺省 ``2·max(全局 dx)/min(s)`` ≥ 2·h）。

        前置：``setup`` + ``allocate_forces`` + ``set_positions_charges``。描述符
        （``boxes_descriptor``）记标量元数据 + ``positions_fingerprint`` +
        ``grid_declaration_fingerprint``；任一指纹不符 ⇒ 消费入口显式报错指路重建（禁静默重建/
        禁布尔 stale 旗标）。``setup`` / ``clean`` 重入作废旧槽与描述符。盒几何槽缺槽或指纹
        失效时，消费方须重新调 ``allocate_boxes(rc_by_species, eta=15.0, ...)`` 重建。
        """
        allocate_boxes(
            self,
            rc_by_species,
            float(eta),
            spherical_radial_order,
            spherical_angular_order,
            box_refine_by_species,
            box_margin,
        )

    def boxes_descriptor(self) -> dict[str, object]:
        """当前盒几何描述符（nbox / npts / rc / 自有格点元数据 / 指纹 / 字段名；缺槽报错）。"""
        return boxes_descriptor(self)

    def box_grid_indices(self) -> NDArray[np.float64]:
        """legacy 小盒格点展平下标表（全局 C-order，盒升序串联；f64 精确保存，< 2^53）。

        **卡绑定临时态**（ADR-0064 D6.5）：随 B5-del 取代卡退役。MPI 轨：``push_box_grid_indices``
        改写了该表后，setup 期下推的盒通信计划与几何不符 ⇒ 本访问器与所有消费入口显式报错。
        """
        return _read_box_array(self, "box_grid_indices")

    def box_quadrature_weights(self) -> NDArray[np.float64]:
        """legacy 小盒均匀求积权重表（每盒 ΔV = 全局 dx·dy·dz，盒升序串联；Bohr³）。"""
        return _read_box_array(self, "box_quadrature_weights")

    def box_periodic_images(self) -> NDArray[np.float64]:
        """legacy 小盒周期镜像偏移表（逐盒 (nimg, 3) 展平；晶格整数系数；B5-del 退役）。"""
        return _read_box_array(self, "box_periodic_images")

    def box_mask(self) -> NDArray[np.float64]:
        """legacy 小盒格点上的 Wang mask 采样表（盒升序串联，无量纲；(npoint,)）。"""
        return _read_box_array(self, "box_mask")

    def box_grid_origin(self) -> NDArray[np.float64]:
        """盒自有格点原点表（(nbox, 3) Bohr；``o_a = c_a − (n_a//2)·h_a``，吸附到加密格点）。"""
        return _read_box_array(self, "box_grid_origin")

    def box_grid_spacing(self) -> NDArray[np.float64]:
        """盒自有格点格距表（(nbox, 3) Bohr；``h_a = 全局 dx/s``，s 缺省 1）。"""
        return _read_box_array(self, "box_grid_spacing")

    def box_grid_shape(self) -> NDArray[np.float64]:
        """盒自有格点尺寸表（(nbox, 3) f64 精确整数语义；每轴 ≥ 4 且 5-smooth）。"""
        return _read_box_array(self, "box_grid_shape")

    def box_grid_weights(self) -> NDArray[np.float64]:
        """盒自有格点求积权重（``(Σnb,)`` 逐点 ΔV = ``hx·hy·hz``，每盒常数；Bohr³）。"""
        return _read_box_array(self, "box_grid_weights")

    def box_grid_mask(self) -> NDArray[np.float64]:
        """盒自有格点上的 Wang mask 采样（``(Σnb,)`` 盒升序串联，无量纲；setup 一次）。"""
        return _read_box_array(self, "box_grid_mask")

    def box_spherical_points(self) -> NDArray[np.float64]:
        """球格点相对偏移表（(npoint_sph, 3) 物种升序串联，Bohr；需 spherical 阶数 setup）。"""
        spherical_grid_descriptor(self)
        return _read_box_array(self, "box_spherical_points")

    def box_spherical_weights(self) -> NDArray[np.float64]:
        """球格点求积权重（(npoint_sph,) 含 r² 体积元与 Jacobian，Bohr³；物种升序串联）。"""
        spherical_grid_descriptor(self)
        return _read_box_array(self, "box_spherical_weights")

    def push_box_grid_indices(self, values: object) -> NDArray[np.float64]:
        """写 legacy ``box_grid_indices``（(npoint,) f64 精确整数下标），返回写入的视图/数组。

        **MPI 轨计划过期守卫（wave-21/W5b）**：本写点改了几何表后，后续任何消费入口显式报错
        指路重新 ``allocate_boxes`` 重建几何与计划（禁静默消费过期计划）；同值写回不触发。
        """
        return _write_box_array(self, "box_grid_indices", values)

    def push_box_quadrature_weights(self, values: object) -> NDArray[np.float64]:
        """写 legacy ``box_quadrature_weights``（(npoint,) Bohr³ 权重），返回写入的视图/数组。"""
        return _write_box_array(self, "box_quadrature_weights", values)

    def push_box_periodic_images(self, values: object) -> NDArray[np.float64]:
        """写 legacy ``box_periodic_images``（(nimage, 3) 镜像偏移），返回写入的视图/数组。"""
        return _write_box_array(self, "box_periodic_images", values)

    def push_box_mask(self, values: object) -> NDArray[np.float64]:
        """写 legacy ``box_mask``（(npoint,) mask 采样），返回写入的视图/数组。"""
        return _write_box_array(self, "box_mask", values)

    def push_box_grid_origin(self, values: object) -> NDArray[np.float64]:
        """写 ``box_grid_origin``（(nbox, 3) Bohr），返回写入的视图/数组。"""
        return _write_box_array(self, "box_grid_origin", values)

    def push_box_grid_spacing(self, values: object) -> NDArray[np.float64]:
        """写 ``box_grid_spacing``（(nbox, 3) Bohr），返回写入的视图/数组。"""
        return _write_box_array(self, "box_grid_spacing", values)

    def push_box_grid_shape(self, values: object) -> NDArray[np.float64]:
        """写 ``box_grid_shape``（(nbox, 3) f64 精确整数语义），返回写入的视图/数组。"""
        return _write_box_array(self, "box_grid_shape", values)

    def push_box_grid_weights(self, values: object) -> NDArray[np.float64]:
        """写 ``box_grid_weights``（(Σnb,) Bohr³ 逐点 ΔV），返回写入的视图/数组。"""
        return _write_box_array(self, "box_grid_weights", values)

    def push_box_grid_mask(self, values: object) -> NDArray[np.float64]:
        """写 ``box_grid_mask``（(Σnb,) mask 采样），返回写入的视图/数组。"""
        return _write_box_array(self, "box_grid_mask", values)

    def push_box_spherical_points(self, values: object) -> NDArray[np.float64]:
        """写 ``box_spherical_points``（(npoint_sph, 3) 偏移表），返回写入的视图/数组。"""
        spherical_grid_descriptor(self)
        return _write_box_array(self, "box_spherical_points", values)

    def push_box_spherical_weights(self, values: object) -> NDArray[np.float64]:
        """写 ``box_spherical_weights``（(npoint_sph,) 球格点权重），返回写入的视图/数组。"""
        spherical_grid_descriptor(self)
        return _write_box_array(self, "box_spherical_weights", values)
