"""GPU 轨驻留场表：字段元数据（dtype / 索引槽语义 / 所属 prepare 组）。

数值本体住在 :class:`adm.session._gpu.workspace.GpuWorkspace` 的 device 数组里；本模块只回答
三个机械问题：**这个场叫什么、什么 dtype、要不要 ik / 物种索引**。行序与形状见
:mod:`adm.session._gpu.layout`（恒等行序，故没有 MPI 轨那样的归并与置换口径）。

组的归属逐项镜像 C++ ``CpuCalculationContext``（ADR-0039 D1 驻留分组；GPU 的 GpuWorkspace 是
``CpuCalculationContext`` 的 GPU 对应物）：

- ``setup``：``rho_grid`` / ``rho_g`` / ``potential_grid_field``（+ 内部 ``potential_g``）+ 私有 ``sphere_index``（setup 逐 k int32 设备索引，默认 Hψ/密度共享）；
- ``allocate_eigensolve``：``wfc`` / ``wfc_back`` / ``hpsi_apply`` / ``hpsi_rotated`` / ``evals``；
- ``allocate_kb``：``kinetic`` / ``g_shifted`` / ``kb_p`` / ``kb_c_block``；
- ``allocate_rho``：``rho_complex``；
- ``allocate_potential``：``vh_g`` / ``vloc_g`` / ``vxc_grid`` / ``vxc_complex`` / ``vxc_g``，
  以及 G6a ``vloc_lr_g``（范围分离长程局域势 G 表；setup 一次建、act 零 FFT 直读；就绪位
  走 workspace 的 ``vloc_lr_ready`` 属性，不由 ``GROUPS`` 分配位表达）；
- ``allocate_forces``：``positions`` / ``charges`` / ``vloc_form_factor`` /
  ``core_form_factor`` +
  device 中间量槽（25e-2c G7）：``g_cart``（setup 一次性下推的 G 矢量）/ ``density_g`` /
  ``vxc_g_forces``（G3 FFT 结果）/ ``stress_g_norm`` / ``stress_weights``（应力径向导数 SBT
  自变量与应变通量权重；G 规模中间量记账，禁藏 host 内存不记账）+ 自旋/GGA per-channel 驻留场
  （25e-2e 路线 (a)：``rho_spin_grid`` / ``vxc_spin`` ``(npt, 2)``、``flux_spin`` /
  ``gradient_spin`` ``(npt, 2, 3)``（nspin=1 ``(npt, 3)``，写点按场形定尺）、``grid_g_cart``
  ``(npt, 3)``（全网格 G，setup 一次性下推，D2 容忍））；
- ``allocate_pwproj``：``pwproj_radial`` / ``pwproj_grid_radius`` / ``pwproj_grid_weights``
  （F 组径向小表 device 槽；25e-2b GPU 获 pwproj 面，行序恒等约定不变）；
- ``allocate_boxes``（G1）：盒自有格点五场 + offsets（``box_grid_origin`` / ``spacing`` /
  ``shape`` / ``weights`` / ``mask`` / ``offsets``；dtype 沿 CPU，几何 setup 一次下推）。
- ``init_box_cache``（G2，ADR-0078 D3）：S1 盒径向样条槽（``box_beta_spline`` /
  ``box_short_spline``，逐物种 ``(channels, 4, nmesh-1)``）+ S2 七表
  （``box_beta_y_uniform`` / ``box_beta_y_spherical`` / ``box_short_values`` /
  ``box_upload_weights`` / ``box_upload_offsets`` / ``spherical_upload_weights`` /
  ``spherical_upload_offsets``）+ ``box_beta_y_gradient``（C20 ∇βY 表）；组标签沿 MCP
  registry 的 ``boxes``（就绪位走 workspace 的 ``box_*_ready`` 属性，不由 ``GROUPS`` 分配位表达）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: 索引槽语义：无索引 / 逐 k / 逐物种。
NONE = "none"
KPOINT = "kpoint"
SPECIES = "species"

#: prepare 组名（与生命周期方法的对应关系见模块 docstring）。
GROUPS = ("setup", "eigensolve", "kb", "rho", "potential", "forces", "pwproj", "boxes")

#: 盒几何 device 槽名（G1：盒自有格点五场 + offsets；顺序稳定）。
BOX_GEOMETRY_FIELDS = (
    "box_grid_origin",
    "box_grid_spacing",
    "box_grid_shape",
    "box_grid_weights",
    "box_grid_mask",
    "box_grid_offsets",
)

#: 球格点求积两表 device 槽名（wave-21/E4；G2 GPU device 化：allocate_boxes 一次下推）。
BOX_SPHERICAL_FIELDS = ("box_spherical_points", "box_spherical_weights")

#: S1 盒径向样条 device 槽（G2；``box_short_nodes`` = 统一 C++ ``v_sr`` 均匀 sr 节点，
#: ``box_short_spline`` = 逐物种 ``(channels, 4, n-1)``：constant/linear/quadratic/cubic）。
BOX_SPLINE_FIELDS = ("box_beta_spline", "box_short_spline", "box_short_nodes")

#: S2 盒缓存表 + C20 ∇βY 梯度表 device 槽名（G2；名同 threads/MPI 访问器；顺序稳定）。
BOX_CACHE_TABLE_FIELDS = (
    "box_beta_y_uniform",
    "box_beta_y_uniform_gradient",
    "box_beta_y_spherical",
    "box_beta_y_gradient",
    "box_short_values",
    "box_short_gradient",
    "box_points",
    "box_upload_weights",
    "box_upload_offsets",
    "spherical_upload_weights",
    "spherical_upload_offsets",
)

#: 盒缓存全部 device 槽（S1 样条 + S2 七表 + gradient；descriptor 字节入账口径）。
BOX_CACHE_FIELDS = BOX_SPLINE_FIELDS + BOX_CACHE_TABLE_FIELDS


@dataclass(frozen=True)
class FieldSpec:
    """一项驻留场：dtype + 索引槽语义 + 所属 prepare 组。"""

    dtype: object
    kind: str
    group: str


#: 驻留场表（名 → 规格）。名与 threads/MPI 轨的访问器名逐项相同（原语面同形）。
FIELDS: dict[str, FieldSpec] = {
    # setup
    "rho_grid": FieldSpec(np.float64, NONE, "setup"),
    "rho_g": FieldSpec(np.complex128, NONE, "setup"),
    "potential_grid_field": FieldSpec(np.complex128, NONE, "setup"),
    "potential_g": FieldSpec(np.complex128, NONE, "setup"),
    "sphere_index": FieldSpec(np.int32, KPOINT, "setup"),
    # allocate_eigensolve
    "wfc": FieldSpec(np.complex128, KPOINT, "eigensolve"),
    "wfc_back": FieldSpec(np.complex128, KPOINT, "eigensolve"),
    "hpsi_apply": FieldSpec(np.complex128, KPOINT, "eigensolve"),
    "hpsi_rotated": FieldSpec(np.complex128, KPOINT, "eigensolve"),
    "evals": FieldSpec(np.float64, KPOINT, "eigensolve"),
    # allocate_kb
    "kinetic": FieldSpec(np.float64, KPOINT, "kb"),
    "g_shifted": FieldSpec(np.float64, KPOINT, "kb"),
    "kb_p": FieldSpec(np.complex128, KPOINT, "kb"),
    "kb_c_block": FieldSpec(np.float64, SPECIES, "kb"),
    # allocate_rho
    "rho_complex": FieldSpec(np.complex128, NONE, "rho"),
    # allocate_potential
    "vh_g": FieldSpec(np.complex128, NONE, "potential"),
    "vloc_g": FieldSpec(np.complex128, NONE, "potential"),
    "vxc_grid": FieldSpec(np.float64, NONE, "potential"),
    "vxc_complex": FieldSpec(np.complex128, NONE, "potential"),
    "vxc_g": FieldSpec(np.complex128, NONE, "potential"),
    # G6a（ADR-0078）：长程局域势 G 表（(ng,) 势场，density 倒空间恒等行序；禁 ng×ng）
    "vloc_lr_g": FieldSpec(np.complex128, NONE, "potential"),
    # allocate_forces
    "positions": FieldSpec(np.float64, NONE, "forces"),
    "charges": FieldSpec(np.float64, NONE, "forces"),
    "vloc_form_factor": FieldSpec(np.complex128, SPECIES, "forces"),
    "core_form_factor": FieldSpec(np.complex128, SPECIES, "forces"),
    # forces/stress device 中间量槽（25e-2c G7；allocate_forces 分配、记账入 residency_bytes）
    "g_cart": FieldSpec(np.float64, NONE, "forces"),
    "density_g": FieldSpec(np.complex128, NONE, "forces"),
    "vxc_g_forces": FieldSpec(np.complex128, NONE, "forces"),
    "stress_g_norm": FieldSpec(np.float64, NONE, "forces"),
    "stress_weights": FieldSpec(np.float64, NONE, "forces"),
    # 自旋/GGA per-channel 驻留场（25e-2e 路线 (a)：host 产场 + staging 上传 + device 收缩；
    # 与 G7 中间量槽同归 forces 组——allocate_forces 已先于 SCF，写点在 SCF/应力装配期）
    "rho_spin_grid": FieldSpec(np.float64, NONE, "forces"),
    "vxc_spin": FieldSpec(np.float64, NONE, "forces"),
    "flux_spin": FieldSpec(np.float64, NONE, "forces"),
    "gradient_spin": FieldSpec(np.float64, NONE, "forces"),
    "grid_g_cart": FieldSpec(np.float64, NONE, "forces"),
    # allocate_pwproj（25e-2b：F 组径向三场 device 槽；metadata 存 workspace 属性）
    "pwproj_radial": FieldSpec(np.float64, SPECIES, "pwproj"),
    "pwproj_grid_radius": FieldSpec(np.float64, SPECIES, "pwproj"),
    "pwproj_grid_weights": FieldSpec(np.float64, SPECIES, "pwproj"),
    # allocate_boxes（G1）：盒自有格点五场 + offsets（dtype 沿 CPU；box_grid_shape 以 f64
    # 精确保存整数语义，见 _boxes/geometry.py:_build_local_arrays）
    "box_grid_origin": FieldSpec(np.float64, NONE, "boxes"),
    "box_grid_spacing": FieldSpec(np.float64, NONE, "boxes"),
    "box_grid_shape": FieldSpec(np.float64, NONE, "boxes"),
    "box_grid_weights": FieldSpec(np.float64, NONE, "boxes"),
    "box_grid_mask": FieldSpec(np.float64, NONE, "boxes"),
    "box_grid_offsets": FieldSpec(np.int64, NONE, "boxes"),
    # 球格点两表（wave-21/E4；G2 GPU device 化）
    "box_spherical_points": FieldSpec(np.float64, NONE, "boxes"),
    "box_spherical_weights": FieldSpec(np.float64, NONE, "boxes"),
    # init_box_cache（G2）：S1 样条槽（逐物种）+ S2 七表 + ∇βY 梯度表
    "box_beta_spline": FieldSpec(np.float64, SPECIES, "boxes"),
    "box_short_spline": FieldSpec(np.float64, SPECIES, "boxes"),
    "box_short_nodes": FieldSpec(np.float64, SPECIES, "boxes"),
    "box_beta_y_uniform": FieldSpec(np.float64, NONE, "boxes"),
    "box_beta_y_uniform_gradient": FieldSpec(np.float64, NONE, "boxes"),
    "box_beta_y_spherical": FieldSpec(np.float64, NONE, "boxes"),
    "box_beta_y_gradient": FieldSpec(np.float64, NONE, "boxes"),
    "box_short_values": FieldSpec(np.float64, NONE, "boxes"),
    "box_short_gradient": FieldSpec(np.float64, NONE, "boxes"),
    "box_points": FieldSpec(np.float64, NONE, "boxes"),
    "box_upload_weights": FieldSpec(np.float64, NONE, "boxes"),
    "box_upload_offsets": FieldSpec(np.float64, NONE, "boxes"),
    "spherical_upload_weights": FieldSpec(np.float64, NONE, "boxes"),
    "spherical_upload_offsets": FieldSpec(np.float64, NONE, "boxes"),
}


def spec_of(name: str) -> FieldSpec:
    """场名 → 规格；未知场名是调用方的编程错误（``KeyError``，不静默造默认）。"""
    try:
        return FIELDS[name]
    except KeyError as error:  # pragma: no cover - 只在新增场忘了登记时触发
        raise KeyError(f"未登记的驻留场 {name!r}：先加到 _gpu/fields.py 的 FIELDS") from error


def require_index(spec: FieldSpec, index: int | None) -> int | None:
    """索引槽校验：逐 k/逐物种场缺索引即 ``TypeError``（不静默取 index 0）。"""
    if spec.kind == NONE:
        return None
    if index is None:
        raise TypeError(f"该场需要 {spec.kind} 索引（收到 None）")
    return int(index)


def dtype_of(name: str) -> np.dtype:
    """场的 numpy dtype（写入路径的显式收敛口径）。"""
    return np.dtype(spec_of(name).dtype)


def as_field_array(name: str, values: NDArray[np.generic]) -> NDArray[np.generic]:
    """把写入值收敛到该场的 dtype（``push_X`` 的输入规整；不做静默 reshape）。"""
    return np.asarray(values, dtype=dtype_of(name))
