"""盒↔全局耦合原语（wave-22/B4，ADR-0064 D6.2/D6.5）：上盒全路线 + C3 伴随累加。

**一句话**：``upload_wave_to_boxes`` 把 ψ_G ``(nband, ng)`` 上到盒自有格点 ``(nband, Σnb)``
（route 枚举单维分派，全路线单一实现）；``accumulate_boxes_to_grid`` 是上盒算子链 W 的**真离散
伴随** Wᵀ（C3 返回耦合核心，盒值累加进全局 C-order 网格，随后由调用方消费既有
``fft_grid_to_g``/``context_grid_to_g`` 返回 G——禁第二套 FFT）；``gather_boxes_to_g`` 的 C2
备选返回耦合由既有 B3 session 原语（``session.gather_boxes_to_g`` / ``spread_g_to_boxes``）
承担，成本 κ ≈ 1.55·n_box（w=8，静态推导，未实测）如实文档——**不是必胜路线**。

**route × 公度性（单维分派，D10；与格点公度性不符的组合显式拒绝）**：

- ``grid_gather``（U1，**需 s=1 公度 + 节点对齐**）：全局 IFFT（既有 ``fft_g_to_grid``）+
  盒点 gather（**setup 派生的 S2 索引映射**，C++ 驻留侧消费；act 期零几何推导）。机器精度。
- ``grid_refine``（U2，**需 s≥2 公度 + 节点对齐**）：(s·n)³ 零填充全局 IFFT（**精确三角插值，
  无 2.2e-7 地板**）+ 同一 S2 索引映射取点；s³× FFT 成本。``s=1`` 显式拒绝（=冗余，请用
  ``grid_gather``）。
- ``spline``（U3，公度 s≥1）：全局 IFFT（s≥2 为零填充过采样网格）→ C++ Hermite 表
  （``CubicSpline3D`` 唯一实现）→ B2a stencil 稀疏乘；B1 origin snap 的节点对齐盒点 = 节点复现
  （精确）；一般（非节点）目标点 = 三次样条插值（误差 O(h⁴)，随机场地板 ~2.2e-7，设计问 2.2）。
- ``spectral``（U4，**仅 oracle/小例验证，禁生产**）：消费 W4 ``adm.pw.spectral_sum``；
  B5 生产策略**禁选**本路线。
- ``box_nufft``（U5）：消费 B3 ``session.spread_g_to_boxes``（KB 窗宽 ``kernel_width`` 声明、
  容差档 B3 已实测钉死）。

**C3 伴随约定（数学核心硬门）**：``accumulate_boxes_to_grid`` 实现 W = E∘D∘P 的 Wᵀ =
Pᵀ∘Dᵀ∘Eᵀ（stencil 转置 scatter → Hermite 表构建伴随（与 ``CubicSpline3D`` 共享同一三对角
系统装配）→ pad+wrap 折叠累加），按构造满足 ``⟨upload(ψ), f⟩_box = ⟨ψ, accumulate(f)⟩_grid``
（s=1/s=2 随机复 ψ/f 实测 ≤1e-12）与 Hermite 配对对称 ``⟨ψ1, Wᵀ diag(v) W ψ2⟩``（Wᵀ diag(v) W
按构造 Hermite）。s=1 公度 stencil = 节点选择 ⇒ 累加 = 逐位精确 scatter-add。

**网格形状**：stencil 建在 ``stencil_grid_shape = s·(ngrid_x, ngrid_y, ngrid_z)`` 上（B2a 驻留
表口径；s=1 即全局网格）。``accumulate_boxes_to_grid`` 输出的 ``grid_values`` 形状
``(nband, prod(stencil_grid_shape))`` 由**调用方分配/持有**（累加 ``+=`` 语义）；s≥2 时调用方
在过采样网格上做返回 G 的 FFT（既有 "fft_grid_to_g"/"context_grid_to_g"，禁第二套）。

**数据面合同（ADR-0056 §9）**：

- 目的与分类：默认热点计算（§3.1）+ setup 一次性下推既定例外（S2 索引映射 / stencil / 偏移
  int64 副本均在 setup 期驻留、随几何指纹作废）；agent 显式读上述驻留表 = 合法数据面。
- 数据与所有权：stencil/NUFFT 表/索引映射唯一 owner = 驻留侧（threads ``CpuCalculationContext``
  / mpi server）；batch/box_values/grid_values 为调用方缓冲（借用 span）；Python 只留描述符小表。
- 搬运合同：act 期零几何 fetch、零重建（计量计数器）；U1/U2/U3 的全局 IFFT 消费既有 FFT 原语
  （threads numpy / server FFTW 双轨口径沿 B2b 裁决 2）；U3 = O(64·nb) 稀疏乘；U5 = B3 成本。
- 访问与寿命：沿 B1/B2a 指纹/就绪位；索引映射与 S2 表随几何指纹作废；指纹不符显式
  ``RuntimeError``；GPU declare-unsupported；MPI 轨 act 归 B6（本卡显式指路）。
- 复用与取代：消费 B2a stencil/驻留模式、B3 ``BoxFft``/``BoxSpectral``、W2 Hermite 数学、W4
  ``spectral_sum``（仅 oracle）、既有 ``fft_g_to_grid``/``scatter_rows``/``wave_rows``、B1 几何；
  **禁第二套 stencil/FFT/几何解码/上盒实现**。

**类型审问（ADR-0010）**：无新资源/容器类型本体——描述符为 plain dict；``BoxCouplingOps`` 是
无状态 1:1 委托 mixin（与 ``BoxOps``/``BoxCacheOps``/``BoxFftOps`` 同形态）；C++ 侧复用
``BoxGridSpec`` 与既有 context，零新类。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.planewave import fft_g_to_grid

from ._box_cache import _refine_from_box_spacing, require_box_cache
from ._box_spectral import require_box_spectral
from ._boxes import require_boxes
from ._layout import _BOX_SLAB_CACHE_ATTR, _act_cache_of, density_rows, wave_rows

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "BoxCouplingOps",
    "accumulate_boxes_to_grid",
    "upload_wave_to_boxes",
]

#: route 名（枚举单维分派；未知 route 显式 ValueError）。
_ROUTE_NAMES = ("grid_gather", "grid_refine", "spline", "spectral", "box_nufft")


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _unsupported_gpu(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"GPU 轨 {what} declare-unsupported（ADR-0062 K3 / ADR-0060 D11：CuPy 后置）："
        "盒耦合原语只服务 threads 轨（MPI 盒划分归 B6）"
    )


def _unsupported_mpi(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"{what}：MPI 轨盒耦合 act 归 B6 server 编排层接线（本卡只建本地核与 threads 原语；"
        "驻留表随既有 init_box_cache 在 server 侧同源构建）"
    )


def _threads_context(owner: object, what: str) -> object:
    if _track(owner) == "gpu":
        raise _unsupported_gpu(what)
    if _track(owner) == "mpi":
        raise _unsupported_mpi(what)
    if _track(owner) != "threads":
        raise NotImplementedError(f"{what} 不支持的 backend {_track(owner)!r}（只 threads 轨）")
    context = getattr(owner, "_context", None)
    if context is None:
        raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
    return context


def _mesh_shape(session: object) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _current_refine(session: object) -> int:
    """当前驻留盒格距的公度整数 s（非公度/混合 s 显式 ValueError；供 route 公度拒绝用）。"""
    from adm.scf.atom_box import _session_grid  # noqa: PLC0415（避开导入环）

    _mesh, mesh_spacing, _lengths = _session_grid(session)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    return _refine_from_box_spacing(spacing, mesh_spacing)


def _validate_route(route: object) -> str:
    if not isinstance(route, str) or route not in _ROUTE_NAMES:
        raise ValueError(
            f"upload_wave_to_boxes 的 route 须为 {_ROUTE_NAMES} 之一（枚举单维分派；"
            f"与格点公度性不符的组合显式拒绝），收到 {route!r}"
        )
    return route


def _check_route_compatible(route: str, refine: int, node_aligned: bool) -> None:
    """route × 公度性/节点对齐显式拒绝（D10 单维分支闭合）。"""
    if route in ("grid_gather", "grid_refine") and not node_aligned:
        raise ValueError(
            f"upload_wave_to_boxes(route={route!r}) 需要盒点落在网格节点上（B1 origin snap 的"
            "公度节点几何）；当前几何不是节点对齐（spline / box_nufft 可用）"
        )
    if route == "grid_gather" and refine != 1:
        raise ValueError(
            f"upload_wave_to_boxes(route='grid_gather') 需 s=1 公度（当前 s={refine}）："
            "s≥2 请用 grid_refine（精确）/ spline / box_nufft"
        )
    if route == "grid_refine" and refine == 1:
        raise ValueError(
            "upload_wave_to_boxes(route='grid_refine') 需 s≥2（s=1 时与 grid_gather 等价、冗余）："
            "请用 grid_gather（或 spline）"
        )


def _stencil_rows(session: object, ik: int, refine: int) -> NDArray[np.int64]:
    """第 ``ik`` 个 k 的球内行在 stencil 网格（``refine × mesh_shape``）C-order 的展平下标。

    ``refine == 1``：全局网格 C-order 行下标（既有 ``wave_rows`` 布局桥，含 setup 缓存）；
    ``refine ≥ 2``：Miller 三元组按 ``refine`` 倍网格取模落位（零填充过采样网格的频域行）。
    **唯一实现**：上盒（:func:`_grid_field`）与返回耦合（``accumulate_boxes_to_grid`` 后的
    前向 FFT 取球内行）共用，禁第二套 Miller→网格索引算术。
    """
    if int(refine) == 1:
        return np.asarray(wave_rows(session, ik), dtype=np.int64).reshape(-1)
    mesh_shape = _mesh_shape(session)
    refined = (int(refine) * mesh_shape[0], int(refine) * mesh_shape[1], int(refine) * mesh_shape[2])
    triples = np.asarray(
        session.map_wave(ik).g_miller_index, dtype=np.int64  # type: ignore[attr-defined]
    ).reshape(-1, 3)
    modulus = np.asarray(refined, dtype=np.int64)
    reduced = triples % modulus
    return (reduced[:, 0] * refined[1] + reduced[:, 1]) * refined[2] + reduced[:, 2]


def _box_slab_rows(session: object, owner: object, descriptor: dict) -> NDArray[np.int64]:
    """s=1 节点对齐：盒点 C-order 下标 → density slab 行下标（键控缓存）。

    与 C++ ``prepare_box_cache`` 的 ``box_grid_index_`` 同一整数算术（盒升序、``ix,iy,iz``
    C-order），再经 ``density_rows``（C-order 行 i → slab flat 偏移）直接取盒点的 slab 行下标
    ``rows[box_index]``——直接 ``psinkr[slab_rows]`` 即可取盒点值，免去每带 O(npt) slab→C-order
    全网格拷贝。缓存键 = s2_key ‖ 几何指纹 ‖ 网格形状 ‖ 行序数组身份；``setup``/``clean`` 清槽
    （生命周期 = 一次盒缓存/几何代际，不跨代际复用；只读索引小表，O(Σnb) int64）。
    """
    from adm.scf.atom_box import _session_grid  # noqa: PLC0415（避开导入环）

    mesh, mesh_spacing, _lengths = _session_grid(session)
    del mesh_spacing
    rows = np.asarray(density_rows(session), dtype=np.int64).reshape(-1)
    key = (
        int(descriptor["s2_key"]),
        int(descriptor["box_geometry_fingerprint"]),
        tuple(int(axis) for axis in mesh),
        int(descriptor["stencil_grid_refine"]),
        bool(descriptor["stencil_grid_node_aligned"]),
        id(rows),
    )
    cached = getattr(owner, _BOX_SLAB_CACHE_ATTR, None)
    if isinstance(cached, dict) and cached.get("key") == key and cached.get("rows") is rows:
        return cached["slab_rows"]
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    shapes = np.rint(
        np.asarray(session.box_grid_shape(), dtype=np.float64)  # type: ignore[attr-defined]
    ).astype(np.int64).reshape(-1, 3)
    refine = int(descriptor["stencil_grid_refine"])
    mesh_array = np.asarray(mesh, dtype=np.int64)
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    step = np.diag(lattice) / mesh_array
    chunks: list[NDArray[np.int64]] = []
    for box in range(origin.shape[0]):
        axes = [
            np.rint(
                (origin[box, axis] + np.arange(int(shapes[box, axis])) * spacing[box, axis])
                * float(refine)
                / step[axis]
            ).astype(np.int64)
            % (refine * int(mesh_array[axis]))
            for axis in range(3)
        ]
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        chunks.append(
            (
                (grid_x * (refine * int(mesh_array[1])) + grid_y)
                * (refine * int(mesh_array[2]))
                + grid_z
            ).reshape(-1)
        )
    box_index = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
    slab_rows = rows[box_index]
    setattr(owner, _BOX_SLAB_CACHE_ATTR, {"key": key, "rows": rows, "slab_rows": slab_rows})
    return slab_rows


def _grid_field(
    session: object, ik: int, values: NDArray[np.complex128], refine: int
) -> NDArray[np.complex128]:
    """ψ_G（compact 球内行）→ stencil 网格 C-order 实空间场（既有 FFT 原语）。

    refine == 1：``scatter_rows`` + ``fft_g_to_grid``（全局网格，既有原语）。
    refine ≥ 2：零填充到 (s·n)³ 网格（**精确三角插值**；Miller 三元组按 s 倍网格取模落位）+
    同一 ``fft_g_to_grid``（唯一 FFT 原语）。返回 (nband, prod(stencil_grid_shape)) complex128。

    act 内复用（wave-23/C1，I5b F7）：同一 act 内同 (ik, batch 对象, refine) 的网格场只做
    一次 scatter + iFFT，同带 kb box 与 vloc_sr（显式 ψ 场景）共享；缓存只活在当前 act
    （退出即释放），act 外调用（公开原语直接调用）行为不变。
    """
    cache = _act_cache_of(session)
    key = ("grid_field", int(ik), int(refine), id(values))
    if cache is not None:
        entry = cache.get(key)
        if entry is not None and entry["values"] is values:
            return entry["field"]
    nbands, ng = values.shape
    shape = tuple(int(refine) * int(axis) for axis in _mesh_shape(session))
    rows = _stencil_rows(session, ik, refine)
    if rows.size != ng:
        raise ValueError(
            f"upload_wave_to_boxes：batch 列数 ng={ng} 与第 {ik} 个 k 的波函数行数 {rows.size} 不符"
        )
    field_g = np.zeros((nbands, int(np.prod(np.asarray(shape, dtype=np.int64)))), dtype=np.complex128)
    field_g[:, rows] = values
    field = np.asarray(fft_g_to_grid(field_g, shape), dtype=np.complex128)
    if cache is not None:
        cache[key] = {"values": values, "field": field}
    return field


def _box_points(session: object) -> NDArray[np.float64]:
    """盒点绝对坐标 ``(Σnb, 3)``（仅 ``spectral`` oracle 路线消费；非生产路径）。"""
    origins = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    spacings = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    shapes = np.rint(
        np.asarray(session.box_grid_shape(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    ).astype(np.int64)
    chunks: list[NDArray[np.float64]] = []
    for box in range(origins.shape[0]):
        axes = [
            origins[box, axis] + np.arange(int(shapes[box, axis]), dtype=np.float64) * spacings[box, axis]
            for axis in range(3)
        ]
        mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        chunks.append(
            np.stack(
                [mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")],
                axis=1,
            )
        )
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float64)


def _route_grid_gather(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], descriptor: dict
) -> NDArray[np.complex128]:
    del descriptor
    grid = _grid_field(session, ik, values, 1)
    context = _threads_context(owner, "upload_wave_to_boxes(grid_gather)")
    return np.asarray(
        context.gather_boxes_from_grid(  # type: ignore[attr-defined]
            np.ascontiguousarray(grid, dtype=np.complex128), int(values.shape[0])
        ),
        dtype=np.complex128,
    )


def _route_grid_refine(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], descriptor: dict
) -> NDArray[np.complex128]:
    refine = int(descriptor["stencil_grid_refine"])
    grid = _grid_field(session, ik, values, refine)
    context = _threads_context(owner, "upload_wave_to_boxes(grid_refine)")
    return np.asarray(
        context.gather_boxes_from_grid(  # type: ignore[attr-defined]
            np.ascontiguousarray(grid, dtype=np.complex128), int(values.shape[0])
        ),
        dtype=np.complex128,
    )


def _route_spline(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], descriptor: dict
) -> NDArray[np.complex128]:
    refine = int(descriptor["stencil_grid_refine"])
    grid = _grid_field(session, ik, values, refine)
    context = _threads_context(owner, "upload_wave_to_boxes(spline)")
    return np.asarray(
        context.upload_boxes_from_grid(  # type: ignore[attr-defined]
            np.ascontiguousarray(grid, dtype=np.complex128), int(values.shape[0])
        ),
        dtype=np.complex128,
    )


def _route_spectral(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], boxes: dict
) -> NDArray[np.complex128]:
    import adm  # noqa: PLC0415（_core 可选扩展延迟访问）

    _threads_context(owner, "upload_wave_to_boxes(spectral)")
    points = _box_points(session)
    expected_points = int(sum(int(count) for count in boxes["grid_npt"]))
    if points.shape[0] != expected_points:
        raise ValueError(
            f"spectral oracle 路线盒点数 {points.shape[0]} != 几何描述符 Σnb={expected_points}"
        )
    g_vectors = np.ascontiguousarray(
        np.asarray(session.g_shifted(ik), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    )
    if g_vectors.shape[0] != values.shape[1]:
        raise ValueError(
            f"spectral 路线 g_shifted(ik={ik}) 行数 {g_vectors.shape[0]} != ng={values.shape[1]}"
        )
    return np.asarray(
        adm.pw.spectral_sum(np.ascontiguousarray(values, dtype=np.complex128), g_vectors, points),
        dtype=np.complex128,
    )


def _route_box_nufft(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], boxes: dict
) -> NDArray[np.complex128]:
    del boxes
    _threads_context(owner, "upload_wave_to_boxes(box_nufft)")
    require_box_spectral(session)
    g_vectors = np.ascontiguousarray(
        np.asarray(session.g_shifted(ik), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
    )
    ng = int(values.shape[1])
    if g_vectors.shape[0] != ng:
        raise ValueError(
            f"box_nufft 路线 g_shifted(ik={ik}) 行数 {g_vectors.shape[0]} != ng={ng}"
        )
    return np.asarray(
        session.spread_g_to_boxes(values, int(values.shape[0]), ng, g_vectors),  # type: ignore[attr-defined]
        dtype=np.complex128,
    )


def upload_wave_to_boxes(
    session: object, ik: int, batch: NDArray[np.complex128], route: str = "grid_gather"
) -> NDArray[np.complex128]:
    """ψ_G ``(nband, ng)`` → 盒自有格点值 ``(nband, Σnb)``（route 枚举单维分派）。

    ``route ∈ {"grid_gather", "grid_refine", "spline", "spectral", "box_nufft"}``（D10 单维
    分派；与格点公度性/节点对齐不符的组合显式 ``ValueError``）：
    - ``grid_gather``（U1，s=1 公度 + 节点对齐）：全局 IFFT + S2 索引映射 gather，机器精度；
    - ``grid_refine``（U2，s≥2 公度 + 节点对齐）：(s·n)³ 零填充 IFFT（**精确三角插值，无
      2.2e-7 地板**）+ 同一索引映射 gather；s=1 显式拒绝（请用 grid_gather）；
    - ``spline``（U3，s≥1 公度）：全局 IFFT → Hermite 表 → B2a stencil 稀疏乘（节点对齐时为
      节点复现；一般目标点 = 三次样条插值 O(h⁴)）；
    - ``spectral``（U4，**仅 oracle/小例验证，禁生产**；B5 生产策略禁选）：W4 spectral_sum；
    - ``box_nufft``（U5）：B3 KB 窗 spreading（``kernel_width`` 声明，容差档 B3 已钉）。

    消费 setup 驻留 S2 表（stencil/索引映射）与 B3 句柄；act 期零几何重建/零 fetch（计量）；
    指纹不符显式 ``RuntimeError`` 指路 ``allocate_boxes``/``init_box_cache``（或
    ``init_box_spectral``）。threads 轨实现；GPU declare-unsupported；MPI 轨 act 归 B6
    （显式 ``NotImplementedError`` 指路）。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "mpi":
        raise _unsupported_mpi("upload_wave_to_boxes")
    if track not in ("threads", "gpu"):
        raise NotImplementedError(
            f"upload_wave_to_boxes 不支持的 backend {track!r}（只 threads / gpu）"
        )
    name = _validate_route(route)
    if not isinstance(batch, np.ndarray):
        raise TypeError("batch 必须是 numpy 数组（complex128，形状 (nband, ng)）")
    if batch.dtype != np.complex128:
        raise TypeError(f"batch 的 dtype 必须是 complex128（不做隐式转换），收到 {batch.dtype}")
    if batch.ndim != 2:
        raise ValueError(f"batch 须为二维 (nband, ng) 数组，收到 shape={batch.shape}")
    values = np.ascontiguousarray(batch, dtype=np.complex128)
    boxes = require_boxes(session)
    if name in ("spectral", "box_nufft"):
        if track == "gpu":
            if name == "spectral":
                raise NotImplementedError(
                    "GPU 轨 upload_wave_to_boxes(route='spectral') declare-unsupported：spectral "
                    "为仅 oracle/小例验证路线（禁生产）；GPU 轨请用 grid_gather / grid_refine / "
                    "spline / box_nufft"
                )
            from ._gpu.box_spectral_act import box_nufft_spread  # noqa: PLC0415

            require_box_spectral(session)
            workspace = owner._open_workspace()  # type: ignore[attr-defined]
            return box_nufft_spread(workspace, values, int(ik))
        # 非 stencil 路线：box_nufft 消费 B3 NUFFT 表（支持任意格距，非公度备选）；spectral 为
        # 仅 oracle 的 W4 谱求和（不消费 stencil 表；逐次由几何算点，禁生产）。
        return {"spectral": _route_spectral, "box_nufft": _route_box_nufft}[name](
            session, owner, int(ik), values, boxes
        )
    if track == "gpu":
        descriptor = require_box_cache(session)
        refine = int(descriptor["stencil_grid_refine"])
        _check_route_compatible(name, refine, bool(descriptor["stencil_grid_node_aligned"]))
        from ._gpu.box_spectral_act import upload_wave_to_boxes as gpu_upload  # noqa: PLC0415

        return gpu_upload(session, owner, int(ik), values, name, descriptor, boxes)
    refine = _current_refine(session)
    descriptor = require_box_cache(session)
    _check_route_compatible(name, refine, bool(descriptor["stencil_grid_node_aligned"]))
    if refine != int(descriptor["stencil_grid_refine"]):
        raise RuntimeError(
            "盒几何的格距公度倍数与盒缓存表描述符不符（几何表已被改写）：请重新调 "
            "allocate_boxes(...) + init_box_cache(...)（禁静默消费过期缓存）"
        )
    handler = {
        "grid_gather": _route_grid_gather,
        "grid_refine": _route_grid_refine,
        "spline": _route_spline,
    }[name]
    return handler(session, owner, int(ik), values, descriptor)


def accumulate_boxes_to_grid(
    session: object, box_values: NDArray[np.complex128], nbands: int, grid_values: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """C3 返回耦合（真离散伴随 Wᵀ）：盒值 ``(nband, Σnb)`` **累加（+=）**进全局 C-order 网格。

    前两者由调用方分配/持有：``box_values`` ``(nband, Σnb)`` complex128；``grid_values``
    ``(nband, prod(stencil_grid_shape))`` complex128（形状见 ``box_cache_descriptor()`` 的
    ``stencil_grid_shape``；s=1 即全局网格、s≥2 为过采样网格）。返回同一 ``grid_values``。
    累加后返回全局 G 的最后一步由调用方消费既有 ``fft_grid_to_g``/``context_grid_to_g``
    （禁第二套 FFT）。s=1 公度 = 逐位精确 scatter-add；s≥2/一般点 = 伴随插值（与 U3 同阶）。
    threads 轨实现；GPU declare-unsupported；MPI 轨 act 归 B6（显式 ``NotImplementedError``）。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "mpi":
        raise _unsupported_mpi("accumulate_boxes_to_grid")
    if track not in ("threads", "gpu"):
        raise NotImplementedError(
            f"accumulate_boxes_to_grid 不支持的 backend {track!r}（只 threads / gpu）"
        )
    if isinstance(nbands, (bool, np.bool_)) or int(nbands) != nbands or int(nbands) < 0:
        raise ValueError(f"nbands 须为非负整数，收到 {nbands!r}")
    descriptor = require_box_cache(session)
    if track == "gpu":
        from ._gpu.box_spectral_act import accumulate_boxes_to_grid as gpu_accumulate  # noqa: PLC0415

        return gpu_accumulate(
            session, owner, box_values, int(nbands), grid_values, descriptor
        )
    context = _threads_context(owner, "accumulate_boxes_to_grid")
    return np.asarray(
        context.accumulate_boxes_to_grid(  # type: ignore[attr-defined]
            box_values, int(nbands), grid_values
        ),
        dtype=np.complex128,
    )


class BoxCouplingOps:
    """盒↔全局耦合原语面的 1:1 委托 mixin（公开入口是 ``Session`` facade；无状态）。

    C2 备选返回耦合（盒 FFT + type-1 NUFFT）由既有 ``BoxSpectralOps.gather_boxes_to_g``/
    ``spread_g_to_boxes`` 承担（B3 session 原语）；成本 κ ≈ 1.55·n_box（静态推导，未实测）如实文档，非必胜路线。
    """

    def upload_wave_to_boxes(
        self, ik: int, batch: NDArray[np.complex128], route: str = "grid_gather"
    ) -> NDArray[np.complex128]:
        """ψ_G (nband, ng) → 盒自有格点值 (nband, Σnb)（route 枚举单维分派）。"""
        return upload_wave_to_boxes(self, int(ik), batch, route)

    def accumulate_boxes_to_grid(
        self, box_values: NDArray[np.complex128], nbands: int, grid_values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """C3 返回耦合伴随累加：盒值 (nband, Σnb) 累加（+=）进全局 C-order 网格并返回它。"""
        return accumulate_boxes_to_grid(self, box_values, int(nbands), grid_values)
