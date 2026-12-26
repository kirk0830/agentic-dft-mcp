"""盒缓存表（S1/S2）驻留面：setup 期一次构建并驻留，act 期纯 C++ 求值（wave-22/B2a）。

**一句话**：``init_box_cache`` 在 setup 链里**一次**让驻留侧构建 S1 物种径向样条（β 族 +
v_sr = V_loc·m，C++ ``CubicSpline1D``）与 S2 盒几何派生表（kb β·Y 盒表 uniform/spherical、
v_sr 盒表、上盒 stencil 64 权/偏移、**球格点 stencil 64 权/偏移**〔wave-22/B5a-sph：球格点绝对
坐标 ``center + r·dir`` 上建，kb ``box_spherical`` 的 ψ 上盒〕），Python 只留**描述符**
（O(nspecies/nbox) 小表 + ``cache_bytes`` 标量 + 字节单列 ``spherical_cache_bytes``）。插值全
下沉（ADR-0056 §11 第 2 条）：样条构建与求值都在 C++，本模块只编排 + 算失效 key；**无 Python
插值缝**。

**分层（ADR-0056 §11 第 3 条）**：

- **S1 物种径向**（仅赝势/物种表或 rc/eta 声明变更失效；positions 移动**不**失效）：C++ 上下文
  持 ``CubicSpline1D`` 句柄（物种级一份，禁每盒实例化）；``s1_key`` 相同则跳过重建。
- **S2 盒几何派生**（positions/几何指纹失效）：C++ 驻留 f64 表（``box_beta_y_uniform`` /
  ``box_beta_y_spherical`` / ``box_short_values`` / ``box_upload_weights`` / ``box_upload_offsets``
  / ``spherical_upload_weights`` / ``spherical_upload_offsets``（后两场 = B5a-sph 球格点 stencil），
  MPI 轨 ``FIELD_BOX_*`` 0x003E..0x0042 + ``FIELD_SPHERICAL_UPLOAD_*`` 0x0045/0x0046 纯追加）；
  ``prepare_boxes`` / setup / clean 作废。
  **例外（wave-23/H23 H2）**：``box_beta_y_spherical`` 内容与 positions/盒几何无关 ⇒ C++ 独立
  内容键（species_key ∪ 球格点偏移 ∪ 球点/权内容位模式；零 wire 传参）与独立槽生命周期，
  ``prepare_boxes`` **不再**连坐作废（普通离子步跳过重建；setup/clean 与 pwproj 重建作废）；
  ``s2_key`` 组成不改（C1 act 缓存键不变），球表自身按 C++ 内容键裁决。
- **mask 盒采样**不新建表：消费 B1 ``box_grid_mask``（已自有格点采样，禁重建）。

**失效（D10 无布尔 stale 旗标；wave-23/C6b 事件化）**：消费入口（``require_box_cache`` /
描述符 / 表访问器）先过 B1 ``require_boxes``（positions 内容指纹 / 格点声明版本不符 ⇒
``RuntimeError`` 指路 ``allocate_boxes``），再比对缓存描述符的格点声明指纹字符串（O(1)）、
盒几何写点版本（``box_geometry_version``；agent 经 ``push_box_grid_*`` 改写 origin/spacing/shape
⇒ 不符 ⇒ ``RuntimeError`` 指路 ``allocate_boxes`` + ``init_box_cache``）与球格点写点版本
（``sphere_version``；直改球点/权后消费显式报错，闭 I11 风险 1.1 盲区；不入 s2_key/C1 键）。
版本槽/描述符缺版本（未接线/旧描述符代/已作废）⇒ D3 内容哈希/内容比对回退；同值写回不误报。

**复核口径（ADR-0056 §9）**：默认路径 + setup 一次性下推既定例外（§3.1）：发起者 = setup 链
（``init_box_cache``，须在 ``allocate_boxes`` + ``init_pwproj_tables`` 之后）；S1/S2 大数组唯一
owner = 驻留侧（threads ``CpuCalculationContext`` / mpi server 同 context / gpu
``GpuWorkspace`` device 槽）；Python 只持描述符。
搬运：MPI 只下发标量元数据 + mask 径向小表（O(nspecies·200)）+ 两个 key；S1/S2 大表在驻留侧
**就地构建**（不搬运）；``inspect_field`` / ``push_field`` 对七张 S2 场是合法显式数据访问（不
新造数据面，写回后同值/改值语义沿既有数据平面）。

**GPU 轨（wave-25/G2；ADR-0078 D3）**：盒表 **cupy device 建表视同下沉**（device 执行体非 host
Python 插值）——``_gpu/box_cache.py`` 在 device 上按 C++ 同口径构建 S1 样条与 S2 七表＋∇βY 梯度
表，写入 workspace device 槽（``_gpu/fields.py`` 的 ``box_*`` 槽）；``s1_key`` / ``s2_key`` /
``box_beta_y_spherical`` 独立内容键（GPU 取 ``sphere_version`` 内容版本，零 device→host 内容
快照）分别裁决重建。访问器经显式 ``cupy.asnumpy`` 快照（agent 数据面，非默认 act 路径）。

**类型审问结论（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；``BoxCacheOps``
无状态 1:1 委托 mixin（与 ``BoxOps`` 同形态）；C++ 侧复用 ``Buffer``/``CubicSpline1D`` 与既有
``CpuCalculationContext``，零新类。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from ._box_refine import (  # noqa: I001（sibling 拆分后重导出；_box_coupling 经本模块消费）
    _refine_from_box_spacing,
    _stencil_node_aligned,
    _stencil_refine,
)
from ._box_support import beta_support_radii

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "BoxCacheOps",
    "box_cache_descriptor",
    "init_box_cache",
    "require_box_cache",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；大数组在驻留侧）。
_DESCRIPTOR_ATTR = "_box_cache_descriptor"

#: S2 驻留表（描述符键 → 驻留场名；与 threads 绑定方法同名）。前五张 = B2a 盒自有格点族；
#: 后两场 = wave-22/B5a-sph 球格点 stencil 表（kb box_spherical 的 ψ 上盒；同槽族同 key）。
_FIELDS: dict[str, str] = {
    "beta_y_uniform": "box_beta_y_uniform",
    "beta_y_spherical": "box_beta_y_spherical",
    "short_values": "box_short_values",
    "upload_weights": "box_upload_weights",
    "upload_offsets": "box_upload_offsets",
    "spherical_upload_weights": "spherical_upload_weights",
    "spherical_upload_offsets": "spherical_upload_offsets",
}

#: stencil 每点项数（2×2×2 节点 × 8 Hermite 表；见 `adm/pw/grid_interpolate.h`）。
_STENCIL_ENTRIES = 64


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _cache_ready(owner: object) -> bool:
    """盒缓存表就绪探测（threads = C++ context 就绪位；mpi = wire ``READY_BOX_CACHE``；
    gpu = workspace ``box_cache_ready``）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "box_cache_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_BOX_CACHE) if callable(metadata) else False
    if track == "gpu":
        workspace = getattr(owner, "_workspace", None)
        return bool(workspace is not None and getattr(workspace, "box_cache_ready", False))
    return False


def _digest(parts: Sequence[object], seed: bytes) -> int:
    """sha256（seed ‖ 序列化数组/标量）取前 8 字节 LE → uint64 key（跨轨确定）。"""
    digest = hashlib.sha256()
    digest.update(seed)
    for part in parts:
        if isinstance(part, (bytes, bytearray)):
            digest.update(part)
        elif isinstance(part, str):
            digest.update(part.encode("ascii"))
        else:
            array = np.ascontiguousarray(np.asarray(part, dtype=np.float64))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
    # codec 的 u64 字段只承载 ≤ 2^63−1（最小宽度 msgpack 整数）⇒ 取前 8 字节并清最高位。
    return int.from_bytes(digest.digest()[:8], "little") & ((1 << 63) - 1)


def _geometry_state(session: object) -> list[NDArray[np.float64]]:
    """盒几何三表（origin / spacing / shape；决定 S2 表与 stencil 的几何量）。"""
    return [
        np.ascontiguousarray(np.asarray(session.box_grid_origin(), dtype=np.float64)).reshape(-1),
        np.ascontiguousarray(np.asarray(session.box_grid_spacing(), dtype=np.float64)).reshape(-1),
        np.ascontiguousarray(np.asarray(session.box_grid_shape(), dtype=np.float64)).reshape(-1),
    ]


def _geometry_key(session: object) -> int:
    return _digest(_geometry_state(session), b"adm-box-geometry-v1")


def _pwproj_ready(owner: object) -> bool:
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "pwproj_ready", False)) if context is not None else False
    if track == "mpi":
        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().pwproj_ready) if callable(metadata) else False
    if track == "gpu":
        workspace = getattr(owner, "_workspace", None)
        return bool(workspace is not None and workspace.ready("pwproj"))
    return False


def _ensure_local_radial(owner: object, species_bag: Sequence[object]) -> list[NDArray[np.float64]]:
    """把 UPF PP_LOCAL 原样表推进既有 ``stress_local_radial`` 槽（**唯一 V_loc r 槽**）。

    wave-22/B2a：该槽随 ``prepare_pwproj`` 定尺（与应力门解耦），故 setup 链在未
    ``allocate_stress`` 时也可写它。同值不重推（幂等；已由 ``init_stress_staging`` 推过则跳过）。
    返回逐物种 V_loc 表（供 key 计算；= 驻留内容）。
    """
    if _track(owner) == "gpu":
        from ._gpu.box_cache import ensure_local_radial  # noqa: PLC0415（延迟：仅 gpu 轨需要）

        return ensure_local_radial(owner, species_bag)
    tables: list[NDArray[np.float64]] = []
    for kappa, bag in enumerate(species_bag):
        local = bag.get("local") if isinstance(bag, dict) else None
        if local is None:
            raise ValueError(f"species_bag[{kappa}] 缺 PP_LOCAL（local）表，无法构建 S1 v_sr")
        values = np.ascontiguousarray(np.asarray(local, dtype=np.float64).reshape(-1))
        current = np.asarray(owner.stress_local_radial(int(kappa)), dtype=np.float64).reshape(-1)
        if current.size != values.size:
            raise ValueError(
                f"物种 {kappa} 的 PP_LOCAL 表长 {values.size} != pwproj 径向网格点数 "
                f"{current.size}（须先 init_pwproj_tables 建 A 路线表；禁第二张 V_loc r 表）"
            )
        if current.tobytes() != values.tobytes():
            owner.push_stress_local_radial(values, int(kappa))  # type: ignore[attr-defined]
        tables.append(values)
    return tables


def _spherical_offsets(descriptor: object) -> NDArray[np.int64]:
    """球格点逐物种前缀和（物种级串联偏移，长 nspecies+1）；未 setup 球格点 ⇒ 空表。"""
    spherical = descriptor.get("spherical_grid")  # type: ignore[attr-defined]
    if not isinstance(spherical, dict):
        return np.zeros(0, dtype=np.int64)
    counts = np.asarray(spherical["npoint_by_species"], dtype=np.int64).reshape(-1)
    offsets = np.zeros(counts.size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return offsets


def _row_counts(session: object, nspecies: int) -> list[int]:
    """逐物种 β·Y 行数 ``Σ_通道 (2·l + 1)``（通道序 = pwproj 表序，唯一权威）。"""
    rows: list[int] = []
    for kappa in range(int(nspecies)):
        moments = np.asarray(session.pwproj_angular_momenta(int(kappa)), dtype=np.int64).reshape(-1)
        rows.append(int(np.sum(2 * moments + 1)))
    return rows


def _species_row_bases(session: object) -> list[tuple[dict[tuple[int, int], int], int]]:
    """逐物种 S2 β·Y 表行基址 ``(l, ζ) → 行首``（通道序权威 = pwproj 表序：l 升序、ζ 升序）。"""
    bases: list[tuple[dict[tuple[int, int], int], int]] = []
    for kappa in range(int(getattr(session, "pwproj_nspecies"))):
        momenta = np.asarray(
            session.pwproj_angular_momenta(kappa), dtype=np.int64  # type: ignore[attr-defined]
        ).reshape(-1)
        radial = np.asarray(
            session.pwproj_radial_indices(kappa), dtype=np.int64  # type: ignore[attr-defined]
        ).reshape(-1)
        table: dict[tuple[int, int], int] = {}
        cursor = 0
        for channel in range(momenta.size):
            angular = int(momenta[channel])
            table[(angular, int(radial[channel]))] = cursor
            cursor += 2 * angular + 1
        bases.append((table, cursor))
    return bases


def _kb_flat_index(
    session: object, box_species: Sequence[int], box_rows: Sequence[int]
) -> NDArray[np.int64]:
    """KB 列 → S2 β·Y 行表展平下标（描述符预计算，wave-23/H47 H4；setup 一次）。

    按 ``AtomicRadialFlattenedMapping`` 的 KB 元组序（l → m → atom → ζ）**权威选行**（无第二套
    置换表；S2 表行序是 l → ζ → m，同 l 多 ζ/多原子时两者不同）。真实依赖 = mapping + 盒物种
    + 盒行数（setup 级），契约骑既有描述符代际（``s2_key`` + 指纹守卫链），**无新键**。
    原每 act 在 ``_kb_becp_columns`` 的两项校验改在这里（``init_box_cache`` 期）显式
    ``ValueError``。
    """
    from ._pwproj import session_mapping  # noqa: PLC0415（避开导入环）

    mapping = session_mapping(session)
    bases = _species_row_bases(session)
    nbox = len(box_rows)
    species_of_box = [int(entry) for entry in box_species]
    row_offsets = np.zeros(nbox + 1, dtype=np.int64)
    row_offsets[1:] = np.cumsum(np.asarray(box_rows, dtype=np.int64))
    rank = int(mapping.rank)
    flat_index = np.empty(rank, dtype=np.int64)
    for column in range(rank):
        ityp, atom, angular, radial, magnetic = mapping.tuple_of(column)
        if atom >= nbox or species_of_box[atom] != ityp:
            raise ValueError(f"KB 列 {column} 指向原子 {atom}（物种 {ityp}）与盒物种表不符")
        table_rows, total = bases[ityp]
        if total != box_rows[atom]:
            raise ValueError(f"物种 {ityp} 的 S2 β·Y 行数 {box_rows[atom]} != 通道表派生 {total}")
        flat_index[column] = (
            row_offsets[atom] + table_rows[(angular, radial)] + (magnetic + angular)
        )
    return flat_index


def init_box_cache(session: object, species_bag: Sequence[object]) -> None:
    """setup 期一次构建并驻留 S1/S2 盒缓存表（threads / mpi / gpu；gpu 走 cupy device 建表）。

    前置：``setup`` + ``allocate_forces`` + ``set_positions_charges`` + ``allocate_pwproj`` /
    ``init_pwproj_tables``（pwproj F 组 A 路线；重采样态拒绝）+ ``allocate_boxes``。
    ``species_bag`` 是 UPF 解析袋序列（逐物种 ``local`` 表推进既有 ``stress_local_radial`` 槽，
    与 ``init_stress_staging`` 同一来源/同一槽；同值不重推）。

    失效 key 口径：
      - ``s1_key`` = sha256(rc ‖ eta ‖ 逐通道 β 支撑半径 r_0（UPF PP_BETA cutoff_radius）‖
        逐物种 pwproj 径向三表 ‖ V_loc ‖ mask 节点/值)：只有赝势/物种表或 rc/eta 声明变更
        才变 ⇒ positions 移动**不**重建 S1；
      - ``s2_key`` = sha256(格点声明指纹 ‖ s1_key ‖ 球格点偏移 ‖ box_grid_origin/spacing/shape)：
        positions / 几何声明 / 盒几何表改写任一变 ⇒ 重建 S2。
    两个 key 都送驻留侧比对：相同（且就绪）则跳过对应重建（**不构造 CubicSpline**）。
    ``box_beta_y_spherical`` 另由 C++ 就地内容键（species_key ∪ 球格点偏移 ∪ 球点/权内容，
    wave-23/H23 H2）独立裁决：普通离子步（球内容不变）跳过、agent 直改球点/权必重建；
    ``s2_key`` 组成不变（C1 act 缓存键不受影响）。

    wave-23/H47（H4）：本函数同时经 ``_build_descriptor`` 预计算描述符键 ``kb_flat_index``
    （KB 列 → S2 β·Y 行表展平下标，act 期 ``_kb_becp_columns`` 直读）。**行为变化**：原每 act
    的两项校验（KB 列指向的原子/物种须与盒物种表一致；盒 β·Y 行数须等于通道表派生行数）改为
    本 setup 期显式 ``ValueError``。
    """
    from ._guard import require_pwproj_a_route  # noqa: PLC0415（守卫措辞 + A 路线 pin）
    from ._boxes import require_boxes  # noqa: PLC0415
    from ._boxes.geometry import (  # noqa: PLC0415（唯一 mask 径向 mesh 约定 + 写点版本读取）
        box_geometry_version_of,
        mask_radial_table,
        sphere_version_of,
    )
    from ._pwproj import species_meta  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise NotImplementedError(
            f"init_box_cache 不支持的 backend {track!r}（只 threads / mpi / gpu）"
        )
    require_pwproj_a_route(session, "init_box_cache")
    descriptor = require_boxes(session)
    if not _pwproj_ready(owner):
        raise RuntimeError(
            "init_box_cache 需要 pwproj F 组径向三表（S1 β 样条源）：先调 init_pwproj_tables"
            "（或 allocate_pwproj + 填表）"
        )
    rc = np.ascontiguousarray(np.asarray(descriptor["rc_by_species"], dtype=np.float64))
    eta = float(descriptor["eta"])
    species_index, natom, nspecies = species_meta(session)
    if len(species_bag) != int(nspecies):
        raise ValueError(f"species_bag 物种数 {len(species_bag)} != allocate_forces 的 {nspecies}")
    box_species = np.ascontiguousarray(np.asarray(species_index, dtype=np.int32).reshape(-1))
    if int(descriptor["nbox"]) != int(natom) or box_species.size != int(natom):
        raise ValueError(
            f"盒数 {descriptor['nbox']} / species_index 长 {box_species.size} 须等于原子数 {natom}"
        )
    # V_loc：既有 stress_local_radial 槽（唯一；与应力门解耦）——同值不重推。
    local_tables = _ensure_local_radial(owner, species_bag)
    # 逐通道支撑半径 r_0 = UPF PP_BETA 原生 cutoff_radius（显式传入；禁网格非零扫描）。
    support_radii = beta_support_radii(session, species_bag)
    # mask 径向表（build_mask 唯一实现，setup 一次；mask 为特征值问题非插值，不违反 §11）。
    mask_nodes: list[NDArray[np.float64]] = []
    mask_values: list[NDArray[np.float64]] = []
    for kappa in range(int(nspecies)):
        mesh, table = mask_radial_table(eta, float(rc[kappa]))
        mask_nodes.append(np.ascontiguousarray(mesh, dtype=np.float64))
        mask_values.append(np.ascontiguousarray(table, dtype=np.float64))
    # 驻留 pwproj 三表（源真值；threads 零拷贝视图 / mpi replicated 小表快照）。
    radial_tables = [
        np.asarray(session.pwproj_radial(k), dtype=np.float64).reshape(-1)
        for k in range(int(nspecies))
    ]
    radius_tables = [
        np.asarray(session.pwproj_grid_radius(k), dtype=np.float64).reshape(-1)
        for k in range(int(nspecies))
    ]
    moments = [
        np.asarray(session.pwproj_angular_momenta(k), dtype=np.float64).reshape(-1)
        for k in range(int(nspecies))
    ]
    s1_parts: list[object] = [rc, np.asarray([eta], dtype=np.float64), support_radii]
    for kappa in range(int(nspecies)):
        s1_parts = [*s1_parts, radius_tables[kappa], radial_tables[kappa], moments[kappa],
                    local_tables[kappa], mask_nodes[kappa], mask_values[kappa]]
    s1_key = _digest(s1_parts, b"adm-box-s1-v1")
    geometry = _geometry_state(session)
    geometry_key = _digest(geometry, b"adm-box-geometry-v1")
    spherical_offsets = _spherical_offsets(descriptor)
    s2_key = _digest(
        [
            str(descriptor["grid_declaration_fingerprint"]),
            np.asarray([s1_key], dtype=np.float64),
            spherical_offsets,
            *geometry,
        ],
        b"adm-box-s2-v1",
    )
    from adm.scf.atom_box import _session_grid  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    _mesh_shape, mesh_spacing, _cell_lengths = _session_grid(session)
    refine = _stencil_refine(geometry, mesh_spacing)
    node_aligned = _stencil_node_aligned(geometry, refine, mesh_spacing)
    gpu_accounting: dict[str, int] = {}
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        counts = context.prepare_box_cache(
            rc, box_species, spherical_offsets, mask_nodes, mask_values, int(s1_key),
            int(s2_key), float(eta), support_radii
        )
        spline_count, table_count = int(counts[0]), int(counts[1])
    elif track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PREPARE_BOX_CACHE,
            [box_species, rc, spherical_offsets, mask_nodes, mask_values, int(s1_key),
             int(s2_key), float(eta), support_radii],
        )
        owner._invalidate()  # type: ignore[attr-defined]  # READY_BOX_CACHE 位刷新（FETCH_METADATA 重取）
        spline_count, table_count = int(reply[0]), int(reply[1])
    else:  # gpu：cupy device 建表（S1 样条 → S2 七表 + ∇βY；ADR-0078 D3）
        from ._gpu.box_cache import prepare_box_cache  # noqa: PLC0415

        spline_count, table_count, gpu_accounting = prepare_box_cache(
            session, owner, owner._open_workspace(),  # type: ignore[attr-defined]
            descriptor=descriptor, nspecies=int(nspecies), rc=rc, box_species=box_species,
            mask_nodes=mask_nodes, mask_values=mask_values, local_tables=local_tables,
            beta_support_radii=support_radii, eta=float(eta),
            s1_key=int(s1_key), s2_key=int(s2_key), spherical_offsets=spherical_offsets,
            refine=int(refine), mesh_shape=_mesh_shape,
        )
    descriptor_store = _build_descriptor(
        session, descriptor, species_bag, int(nspecies), box_species, s1_key, s2_key,
        geometry_key, spherical_offsets, spline_count, table_count, refine, node_aligned,
    )
    # wave-23/C6b：描述符记几何/球格点写点版本现值（消费守卫 O(1) 比对；不入 s2_key/C1 键）。
    descriptor_store["box_geometry_version"] = box_geometry_version_of(owner)
    descriptor_store["sphere_version"] = sphere_version_of(owner)
    if gpu_accounting:
        # G2 显存/计数入账（S1 样条 + S2 七表 + ∇βY 的 device 槽字节；禁 ng×ng）。
        descriptor_store.update(gpu_accounting)
    setattr(owner, _DESCRIPTOR_ATTR, descriptor_store)


def _build_descriptor(
    session: object,
    boxes: object,
    species_bag: Sequence[object],
    nspecies: int,
    box_species: NDArray[np.int32],
    s1_key: int,
    s2_key: int,
    geometry_key: int,
    spherical_offsets: NDArray[np.int64],
    spline_count: int,
    table_count: int,
    refine: int,
    node_aligned: bool,
) -> dict[str, object]:
    """缓存描述符（O(nspecies/nbox) 小表 + ``cache_bytes`` 标量；大数组留驻留侧）。

    wave-23/H47（H4）：另预计算 ``kb_flat_index``（KB 列 → S2 β·Y 行表展平下标；act 期
    ``_kb_becp_columns`` 直读，每带 O(rank) Python 循环归零）。行为变化：原每 act 的两项
    校验（KB 列原子/物种与盒物种表一致；盒 β·Y 行数 = 通道表派生行数）改在本函数（init 期）
    显式 ``ValueError``。键 = 描述符代际（既有 ``s2_key`` + 指纹守卫链），**无新键**。
    """
    rows = _row_counts(session, nspecies)
    point_counts = [int(value) for value in boxes["grid_npt"]]
    nbox = len(point_counts)
    box_rows = [rows[int(box_species[index])] for index in range(nbox)]
    kb_flat_index = _kb_flat_index(session, [int(v) for v in box_species], box_rows)
    uniform_offsets = np.zeros(nbox + 1, dtype=np.int64)
    for index in range(nbox):
        uniform_offsets[index + 1] = uniform_offsets[index] + box_rows[index] * point_counts[index]
    spherical = boxes.get("spherical_grid")
    if isinstance(spherical, dict):
        counts = [int(v) for v in spherical["npoint_by_species"]]
        spherical_rows = list(rows)
        sph_offsets = np.zeros(nspecies + 1, dtype=np.int64)
        for kappa in range(nspecies):
            sph_offsets[kappa + 1] = sph_offsets[kappa] + rows[kappa] * counts[kappa]
    else:
        counts = []
        spherical_rows = []
        sph_offsets = np.zeros(nspecies + 1, dtype=np.int64)
    total_points = int(boxes["grid_npoint"])
    stencil_total = _STENCIL_ENTRIES * total_points
    uniform_total = int(uniform_offsets[-1])
    spherical_total = int(sph_offsets[-1])
    cache_bytes = 8 * (uniform_total + spherical_total + total_points + 2 * stencil_total)
    # wave-22/B5a-sph：球格点 stencil S2 表（逐盒取该盒物种的球格点点数；未 setup 球格点 ⇒ 0）。
    # 字节单列（`spherical_cache_bytes`：权 f64 + 偏移 f64 + int64 本地副本），不混入 B2a
    # `cache_bytes`（保 B2a 口径不变）。
    spherical_stencil_counts = (
        [int(counts[int(box_species[index])]) for index in range(nbox)] if counts else []
    )
    spherical_stencil_offsets = np.zeros(nbox + 1, dtype=np.int64)
    for index, count in enumerate(spherical_stencil_counts):
        spherical_stencil_offsets[index + 1] = spherical_stencil_offsets[index] + count
    spherical_stencil_entries = _STENCIL_ENTRIES * int(spherical_stencil_offsets[-1])
    spherical_cache_bytes = 8 * 3 * spherical_stencil_entries
    mesh_shape = [int(axis) for axis in boxes["mesh_shape"]]  # type: ignore[index]
    stencil_grid_shape = [int(refine) * int(axis) for axis in mesh_shape]
    stencil_grid_npt = int(np.prod(np.asarray(stencil_grid_shape, dtype=np.int64)))
    coupling_cache_bytes = 8 * (total_points + stencil_total)
    # wave-22/B6a-3：加密网格（s≥2）分布式 FFT 槽的逻辑格点记账（s=1 时未建 ⇒ 0；s≥2 时
    # 点数/字节 = s³·全局网格点数，如实记录 8× 放大）。本 rank 驻留工作缓冲 + plan 句柄槽的
    # 精确字节数由驻留侧 `refined_fft_bytes`（threads 绑定额外暴露；MPI 侧为算法通信/工作缓冲
    # 观测项）给出，不进描述符（描述符须对 threads/mpi 同键可无抓取算出）。
    refined_fft_npt = int(stencil_grid_npt) if int(refine) > 1 else 0
    refined_fft_bytes = 16 * refined_fft_npt
    from ._boxes.geometry import BOX_REFINE_PRECISION_NOTE  # noqa: PLC0415（避开导入环）
    bytes_by_box = [
        8 * (box_rows[index] * point_counts[index] + point_counts[index]
             + 2 * _STENCIL_ENTRIES * point_counts[index])
        for index in range(nbox)
    ]
    return {
        "nspecies": int(nspecies),
        "nbox": int(nbox),
        "s1_key": int(s1_key),
        "s2_key": int(s2_key),
        "spline_build_count": int(spline_count),
        "table_build_count": int(table_count),
        "grid_declaration_fingerprint": str(boxes["grid_declaration_fingerprint"]),
        "box_geometry_fingerprint": int(geometry_key),
        "box_species": [int(value) for value in box_species],
        "kb_flat_index": kb_flat_index,
        "beta_y_uniform_rows": [int(value) for value in box_rows],
        "beta_y_uniform_offsets": [int(value) for value in uniform_offsets],
        "beta_y_spherical_rows": [int(value) for value in spherical_rows],
        "beta_y_spherical_offsets": [int(value) for value in sph_offsets],
        "spherical_offsets": [int(value) for value in spherical_offsets],
        "spherical_point_counts": counts,
        "vloc_sr_point_count": int(total_points),
        "stencil_entry_count": int(stencil_total),
        "cache_bytes": int(cache_bytes),
        "cache_bytes_by_box": [int(value) for value in bytes_by_box],
        "coupling_cache_bytes": int(coupling_cache_bytes),
        "spherical_stencil_point_counts": [int(value) for value in spherical_stencil_counts],
        "spherical_stencil_point_offsets": [int(value) for value in spherical_stencil_offsets],
        "spherical_stencil_entry_count": int(spherical_stencil_entries),
        "spherical_cache_bytes": int(spherical_cache_bytes),
        "stencil_grid_refine": int(refine),
        "box_refine_precision_knob": True,
        "box_refine_precision_note": BOX_REFINE_PRECISION_NOTE,
        "stencil_grid_shape": stencil_grid_shape,
        "stencil_grid_npt": int(stencil_grid_npt),
        "stencil_grid_node_aligned": bool(node_aligned),
        "refined_fft_refine": int(refine),
        "refined_fft_grid_shape": stencil_grid_shape,
        "refined_fft_grid_npt": int(refined_fft_npt),
        "refined_fft_bytes": int(refined_fft_bytes),
        "refined_fft_bytes_kind": "logical_footprint_not_resident_peak",
        "fields": dict(_FIELDS),
        "box_refine_by_species": list(boxes["box_refine_by_species"]),
    }


def require_box_cache(session: object) -> dict[str, object]:
    """盒缓存表消费守卫（描述符与表访问器共用；无布尔 stale 旗标）。

    顺序：B1 ``require_boxes``（positions 内容指纹 / 格点声明版本不符 ⇒ ``RuntimeError`` 指路
    ``allocate_boxes``）→ 缓存就绪位（缺 ⇒ 指路 ``init_box_cache``）→ 缓存描述符的格点声明
    指纹字符串比对（O(1)）→ 盒几何写点版本（``box_geometry_version``；缺版本 ⇒ D3 内容哈希
    回退）→ 球格点写点版本（``sphere_version``；直改球点/权后消费显式报错，缺版本 ⇒ D3 内容
    回退）。版本槽/描述符有效期与就绪位同位（setup/clean 作废）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415
    from ._boxes.residency import (  # noqa: PLC0415（几何/球格点守卫维）
        _require_cached_box_geometry,
        _require_cached_box_sphere,
    )

    owner = _owner(session)
    boxes = require_boxes(session)
    stored = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _cache_ready(owner) or not isinstance(stored, dict):
        raise RuntimeError(
            "盒缓存表（S1/S2）未构建：先调 init_box_cache(species_bag)（setup + allocate_forces + "
            "set_positions_charges + init_pwproj_tables + allocate_boxes 之后）"
        )
    if stored.get("grid_declaration_fingerprint") != boxes["grid_declaration_fingerprint"]:
        raise RuntimeError(
            "盒缓存表的格点声明指纹与当前盒几何不符（positions/rc/eta/refine/margin/网格已变）："
            "请重新调 allocate_boxes(...) + init_box_cache(species_bag)（禁静默重建/陈旧缓存消费）"
        )
    _require_cached_box_geometry(session, owner, stored)
    _require_cached_box_sphere(session, owner, stored, boxes)
    return stored


def box_cache_descriptor(session: object) -> dict[str, object]:
    """盒缓存描述符副本（键表见 ``_build_descriptor``；消费守卫含指纹校验）。"""
    stored = require_box_cache(session)
    copied = dict(stored)
    for key in (
        "box_species",
        "beta_y_uniform_rows",
        "beta_y_uniform_offsets",
        "beta_y_spherical_rows",
        "beta_y_spherical_offsets",
        "spherical_offsets",
        "spherical_point_counts",
        "cache_bytes_by_box",
        "stencil_grid_shape",
        "refined_fft_grid_shape",
        "box_refine_by_species",
        "spherical_stencil_point_counts",
        "spherical_stencil_point_offsets",
    ):
        copied[key] = list(stored[key])  # type: ignore[arg-type]
    # wave-23/H47（H4）：预计算行映射（int64 数组副本；消费侧零拷贝读 int64 视图）。
    copied["kb_flat_index"] = np.array(stored["kb_flat_index"], dtype=np.int64, copy=True)
    copied["fields"] = dict(stored["fields"])  # type: ignore[arg-type]
    return copied


def _read_cache_array(session: object, field: str) -> NDArray[np.float64]:
    """读一张 S2 缓存表（threads 零拷贝视图 / mpi 归并快照 / gpu 显式快照；守卫含指纹校验）。"""
    require_box_cache(session)
    owner = _owner(session)
    track = _track(owner)
    if track == "threads":
        view = getattr(owner._context, field)()  # type: ignore[attr-defined]
        return np.asarray(view, dtype=np.float64).reshape(-1)
    if track == "gpu":
        return np.asarray(owner._snapshot(field), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    return np.asarray(owner._read(field), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]


def _write_cache_array(session: object, field: str, values: object) -> NDArray[np.float64]:
    """写一张 S2 缓存表（agent 显式数据访问；threads 零拷贝视图写 / mpi ``PUSH_FIELD`` / gpu 槽写）。"""
    require_box_cache(session)
    owner = _owner(session)
    array = np.asarray(values, dtype=np.float64)
    track = _track(owner)
    if track == "threads":
        # 内部写句柄：pybind writeable=True（ADR-0072 D5：对外访问器恒只读，写经 push）。
        view = getattr(owner._context, field)(writeable=True)  # type: ignore[attr-defined]
        flat = np.asarray(view, dtype=np.float64).reshape(-1)
        flat[...] = array.reshape(-1)
        flat.setflags(write=False)
        return flat
    if track == "gpu":
        payload = array.reshape(-1)
        owner._store(field, None, payload)  # type: ignore[attr-defined]
        return np.asarray(payload, dtype=np.float64)
    payload = array.reshape(-1)
    owner._write(field, None, payload)  # type: ignore[attr-defined]
    return np.asarray(payload, dtype=np.float64)


class BoxCacheOps:
    """盒缓存表（S1/S2）驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；与 ``BoxOps`` 同形态）。

    **无状态**：只把 ``init_box_cache`` / 描述符 / S2 表访问器转发到本模块（无实例状态、
    无内存、无 RAII）。表格返回一维 f64 数组（行/盒切分口径见 ``box_cache_descriptor``）。
    """

    @property
    def box_cache_ready(self) -> bool:
        """盒缓存表（S1 与 S2）就绪位（``init_box_cache`` 完成且几何/声明未失效）。"""
        return _cache_ready(_owner(self))

    def init_box_cache(self, species_bag: object) -> None:
        """setup 期一次构建并驻留 S1/S2 盒缓存表（详见 :func:`adm.session._box_cache.init_box_cache`）。"""
        init_box_cache(self, species_bag)  # type: ignore[arg-type]

    def box_cache_descriptor(self) -> dict[str, object]:
        """盒缓存描述符（行数/偏移/``cache_bytes``/计量计数/指纹；缺缓存报错）。"""
        return box_cache_descriptor(self)

    @property
    def box_spline_build_count(self) -> int:
        """S1 样条构造器计数（每次实际重建 +2·nspecies：β + v_sr 两张/物种）。"""
        return int(require_box_cache(self)["spline_build_count"])

    @property
    def box_table_build_count(self) -> int:
        """S2 表重建计数（每次实际重建 +1）。"""
        return int(require_box_cache(self)["table_build_count"])

    def box_beta_y_uniform(self) -> NDArray[np.float64]:
        """kb β·Y 盒表（uniform：逐盒 ``(nrow_κ, npoint_b)`` 行主序相接；**不折权重 w**）。"""
        return _read_cache_array(self, _FIELDS["beta_y_uniform"])

    def box_beta_y_spherical(self) -> NDArray[np.float64]:
        """kb β·Y 球格点表（逐物种 ``(nrow_κ, npoint_sph_κ)`` 行主序相接；未 setup ⇒ 空）。"""
        return _read_cache_array(self, _FIELDS["beta_y_spherical"])

    def box_beta_y_gradient(self) -> NDArray[np.float64]:
        """kb β·Y 球格点 Cartesian 梯度表（C20 盒 KB 力核 b 的 ``u`` 行表）。

        逐物种 ``(3·nrow_κ, npoint_sph_κ)`` 行主序相接，行序 = ``3·table_row + component``
        （component 0/1/2 = x/y/z；table_row 序同 ``box_beta_y_spherical``）；未 setup 球格点 ⇒
        空。threads 轨只读零拷贝视图；gpu 轨显式快照（device 槽同表）；MPI 轨 box 力未接线
        （显式拒绝，请用 canonical）。
        """
        require_box_cache(self)
        owner = _owner(self)
        track = _track(owner)
        if track == "threads":
            return np.asarray(
                owner._context.box_beta_y_gradient(),  # type: ignore[attr-defined]
                dtype=np.float64,
            ).reshape(-1)
        if track == "gpu":
            return np.asarray(owner._snapshot("box_beta_y_gradient"), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
        raise NotImplementedError(
            "box_beta_y_gradient 仅 threads / gpu 轨（MPI box 力未接线；请用 strategy='canonical'）"
        )

    def box_short_values(self) -> NDArray[np.float64]:
        """v_sr 盒表 ``(Σnb,)``（S1 v_sr 样条在盒点半径求值；r > rc 严格 0）。"""
        return _read_cache_array(self, _FIELDS["short_values"])

    def box_upload_weights(self) -> NDArray[np.float64]:
        """上盒 stencil 权 ``(Σnb·64,)``（每点 64 项；列序见 ``build_interpolation_stencil``）。"""
        return _read_cache_array(self, _FIELDS["upload_weights"])

    def box_upload_offsets(self) -> NDArray[np.float64]:
        """上盒 stencil 节点偏移 ``(Σnb·64,)``（f64 精确整数语义 = W2 pad+wrap 表 C-order 偏移）。"""
        return _read_cache_array(self, _FIELDS["upload_offsets"])

    def spherical_upload_weights(self) -> NDArray[np.float64]:
        """球格点 stencil 权 ``(S·64,)``（S = Σ_b npoint_sph_{κ(b)}；列序同 ``box_upload_weights``）。"""
        return _read_cache_array(self, _FIELDS["spherical_upload_weights"])

    def spherical_upload_offsets(self) -> NDArray[np.float64]:
        """球格点 stencil 节点偏移 ``(S·64,)``（f64 精确整数语义 = W2 pad+wrap 表 C-order 偏移）。"""
        return _read_cache_array(self, _FIELDS["spherical_upload_offsets"])

    def push_box_beta_y_uniform(self, values: object) -> NDArray[np.float64]:
        """写 ``box_beta_y_uniform``（agent 显式数据访问；返回值 = 本次写入的只读视图/数组）。"""
        return _write_cache_array(self, _FIELDS["beta_y_uniform"], values)

    def push_box_beta_y_spherical(self, values: object) -> NDArray[np.float64]:
        """写 ``box_beta_y_spherical``（agent 显式数据访问）。"""
        return _write_cache_array(self, _FIELDS["beta_y_spherical"], values)

    def push_box_short_values(self, values: object) -> NDArray[np.float64]:
        """写 ``box_short_values``（agent 显式数据访问）。"""
        return _write_cache_array(self, _FIELDS["short_values"], values)

    def push_box_upload_weights(self, values: object) -> NDArray[np.float64]:
        """写 ``box_upload_weights``（agent 显式数据访问）。"""
        return _write_cache_array(self, _FIELDS["upload_weights"], values)

    def push_box_upload_offsets(self, values: object) -> NDArray[np.float64]:
        """写 ``box_upload_offsets``（agent 显式数据访问）。"""
        return _write_cache_array(self, _FIELDS["upload_offsets"], values)

    def push_spherical_upload_weights(self, values: object) -> NDArray[np.float64]:
        """写 ``spherical_upload_weights``（agent 显式数据访问）。"""
        return _write_cache_array(self, _FIELDS["spherical_upload_weights"], values)

    def push_spherical_upload_offsets(self, values: object) -> NDArray[np.float64]:
        """写 ``spherical_upload_offsets``（agent 显式数据访问）。"""
        return _write_cache_array(self, _FIELDS["spherical_upload_offsets"], values)
