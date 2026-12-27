"""vloc_lr_g —— 长程局域势 G 空间表 setup 一次驻留（wave-22/B2b；U1 统一范围分离链）。

**一句话**：``init_vloc_lr_g`` 在 setup 链里**一次**让驻留侧构建长程局域势 G 表并驻留新槽
``vloc_lr_g``（ng_density ``complex128``，沿 ``vloc_g`` 槽模式）：

    V_lr(G) = vloc_g(G) − Σ_a e^{−iG·τ_a}·v̂_sr,κ(a)(|G|)/Ω
            = vloc_g(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)

其中 ``S_κ(G) = Σ_{a∈κ} e^{−iG·τ_a}`` 消费**既有结构因子机器**（C++ ``calc_structure_factor``），
``v̂_sr,κ(q) = 4π∫ v_sr,κ(r)·sinc(qr)·r²dr`` 由**统一 ``v_sr`` 径向构建器**
（``adm::build_short_radial_spline``；`method` 显式分派）产出的样条在 C++ setup 求积
（``calc_short_radial_fourier``；禁第二套径向 FT / 禁每 act 求积）；**``1/Ω`` = G 空间系数
归一化**（与 ``vloc_g`` 的 ``(4π/Ω)`` 口径一致；范围分离恒等式 ``V_sr(G)+V_lr(G)=vloc_g(G)``
由它闭合）。

**两种方法（ADR-0087 增补 A2；旧裸 ``V_loc·m`` 公式已原位删除）**：
  - ``method="mask"``（修复版 Wang mask 卷积分离，显式可选；与盒 S1 同参复用盒 S1）：``v_sr,κ(r) = V_loc,κ(r) −
    (m*V_loc,κ)(r)``（``m`` = ``atom_box.build_mask`` 径向表，积分归一 ``∫m d³r = 1``；
    ``r > rc`` 严格 0）。参数 ``eta``（无量纲，默认 = 盒 S1 的 η，无盒时 15.0）与逐物种
    ``mask_rc``（Bohr，默认 = 盒 ``rc_by_species``，无盒时 4.0）。
  - ``method="erf"``（别名 ``"erfc"``：**入口即归一为 ``"erf"``**，同 key 同缓存同
    ``build_count``）：``v_sr,κ(r) = V_loc,κ(r) + Z_κ·erf(β_er·r)/r``（远场
    ``−Z_κ·erfc(β_er·r)/r``；``r→0`` 解析极限 ``V_loc(0)+2Z_κβ_er/√π``）。参数 ``beta_er``
    （Bohr⁻¹，默认 0.5）、``rmax_sr``（Bohr，默认 20.0）、``tol_sr_boundary``（Ha，默认 1e-7），
    ``Z_κ`` = 物种价电荷（与 ``calc_vloc`` 同源：``set_positions_charges`` 写下的逐原子
    ``z_valence``，逐物种一致性校验）。边界残余超 ``tol_sr_boundary`` ⇒ ``ValueError``（含实测
    残余 + 「增大 ``rmax_sr`` / 增大 ``beta_er``」建议），禁静默截断。
  - 边界残余诊断：descriptor 记 ``max_boundary_v_sr``（逐物种
    ``max_{r∈[0.97·r_cut, r_cut]}|v_sr|``）与 ``v_sr_fingerprint``。

**方法参数取值（卡面固定关键字名）**：``init_vloc_lr_g(session, method=None, *, beta_er=0.5,
rmax_sr=20.0, tol_sr_boundary=1e-7, tol_mask_boundary=1e-3, sr_dr=0.02, eta=None, mask_rc=None)``。
``method=None`` ⇒ 默认 ``"erf"``（ADR-0087 增补 A4，PW 与 AO 同为 ``"erf"``）；``eta`` / ``mask_rc`` 为 ``None`` ⇒ 取盒
descriptor 已声明值（逐物种 ``rc_by_species``），两者显式给则按给定值建本地 ``v_sr`` 样条。
``tol_mask_boundary`` 默认 ``1e-3`` Ha（**卡内 Si 实测校准**：``Si.pz-n-nc.UPF`` 在
``η=15``、``rc=3/4/5`` Bohr 的边界残余实测 ``5.5e-4 / 9.7e-5 / 2.8e-5`` Ha）。

**盒同源硬门**：``method="mask"`` 且 ``(eta, mask_rc, sr_dr)`` 与盒 S1 完全一致 ⇒ 直接复用盒
S1 ``box_short_splines_``（与 ``box_short_values``/盒力应力**同一对象**；``v_sr_source =
"box_s1"``）；否则建本地样条（``v_sr_source = "unified"``）。盒消费路径（盒 hψ / 盒能量 /
盒力 / 盒应力）在 ``require_vloc_lr_g(..., box_consumption=True)`` 处校验
``v_sr_source == "box_s1"``，跨方法混加长短程 ⇒ 显式 ``RuntimeError``（禁静默混加）。

**失效（D10 无布尔 stale 旗标；ADR-0072 D1/D2 写点事件化）**：判据分量 =
``positions_version``（写点计数器；回退内容哈希，D3）‖ ``s1_key`` ‖ ``vloc_g`` 写点记录摘要
‖ **方法参数**（method 归一后 / beta_er / rmax_sr / tol / sr_dr / eta / mask_rc / z_valence）。
任一变化 ⇒ 消费入口显式 ``RuntimeError``；同值写回不误报；``init_vloc_lr_g`` 同 key **跳过
重算**（计量硬门 = ``build_count`` 不变）。key 前缀 ``"adm-vloc-lr-v3"``（v2→v3：增方法参数）。

**数据面（既有 ``inspect_field`` / ``push_field``；不新造数据面）**：新场 ``vloc_lr_g``
（0x0043）；threads 零拷贝驻留视图 / MPI FETCH 归并快照 / GPU 显式快照；``push_vloc_lr_g`` =
显式写回。``v_sr`` 径向小表经 ``session.vloc_sr_radial_tables()`` 显式读回，实空间点值经
``session.eval_vloc_sr_on_points(points)``（吃同一张表；见 ``_vloc_sr.py``）。

**三轨状态（U1 收尾）**：threads / mpi / gpu 均支持 ``mask``（盒复用或统一本地构建）、
``erf``（``erfc`` 别名归一）与干净非盒独立模式；逐物种 ``v_sr`` 径向小表经
``session.vloc_sr_radial_tables()`` 显式读回（threads 零拷贝 C++ 槽 / mpi RPC 小表读回 /
gpu 从统一 C++ 构建器产物下推），三轨与纯函数 ``eval_vloc_sr_on_points`` 吃同一张表。

**非盒最小前置**：``setup`` → ``allocate_forces`` → ``set_positions_charges`` →
``allocate_potential`` + ``vloc_g`` 写入，另须给出逐物种 ``V_loc(r)`` 径向表（``species_bag``
或已备 ``pwproj_grid_radius`` + ``stress_local_radial``；KB 级 setup 一次性小表）。
盒消费路径（盒 hψ / 盒能量 / 盒力 / 盒应力）仍要求 ``v_sr_source == "box_s1"``，禁混用。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from ._box_cache import require_box_cache
from ._boxes.geometry import _current_positions, positions_fingerprint, positions_version_of
from ._potential_group import note_potential_write
from ._vloc_params import normalize_vloc_method, resolve_parameters, species_valence
from ._vloc_radial import (
    gpu_box_radial_tables,
    has_box_declaration,
    local_radial_tables,
    mpi_radial_tables,
    unified_vsr_tables,
)
from ._vloc_sr import (
    eval_vloc_sr_on_points_session,
    store_vloc_sr_radial,
    vloc_sr_boundary_maxima,
    vloc_sr_radial_tables,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "VlocLrOps",
    "init_vloc_lr_g",
    "normalize_vloc_method",
    "record_vloc_g_write",
    "require_vloc_lr_g",
    "vloc_lr_g_descriptor",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；大表在驻留侧）。
_DESCRIPTOR_ATTR = "_vloc_lr_descriptor"
#: MPI 轨最近一次成功写回的 ``vloc_g`` 内容指纹（threads 轨直接读零拷贝视图，不用本槽）。
_VLOC_G_FP_ATTR = "_vloc_g_fingerprint"
#: 盒 S1 ``v_sr`` 均匀 sr 步长（C++ ``prepare_box_cache`` 常量；复用判定的参数分量）。
_BOX_SR_DR = 0.02
#: 无盒模式下 ``eta`` / ``mask_rc`` 的过渡默认（见 :mod:`_vloc_params`）。
#: ``method`` 别名表：``"erfc"`` 是 ``"erf"`` 配对的显式别名（同值同 key 同 build_count）。


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def complex_fingerprint(values: object) -> str:
    """复数驻留表内容指纹：sha256(shape 字符串 + complex128 C 连续字节)（跨轨确定）。"""
    data = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
    digest = hashlib.sha256()
    digest.update(str(data.shape).encode("ascii"))
    digest.update(data.tobytes())
    return digest.hexdigest()


def record_vloc_g_write(owner: object, values: object) -> None:
    """``push_vloc_g`` 写点成功后记内容指纹（threads/mpi 两轨统一；消费守卫零现算/零 fetch 依据）。"""
    setattr(owner, _VLOC_G_FP_ATTR, complex_fingerprint(values))


#: 失效判据分量（消费守卫逐分量比对；纯标量/串，无每 act 哈希）。
_KEY_FIELDS = (
    "positions_version",
    "positions_fingerprint",
    "s1_key",
    "vloc_g_fingerprint",
    "method",
    "method_parameters",
)


def _vloc_g_fingerprint(session: object, owner: object) -> str:
    """``vloc_g`` 写点记录摘要（threads/mpi 统一读 C5 ``record_vloc_g_write``；无写点 ⇒ 全零表摘要）。"""
    recorded = getattr(owner, _VLOC_G_FP_ATTR, None)
    if recorded is not None:
        return str(recorded)
    shape = [
        int(getattr(owner, "ngrid_x", 0) or 0),
        int(getattr(owner, "ngrid_y", 0) or 0),
        int(getattr(owner, "ngrid_z", 0) or 0),
    ]
    return complex_fingerprint(np.zeros(shape[0] * shape[1] * shape[2], dtype=np.complex128))


#: 判据里进哈希/比对的方法参数键（顺序固定）。
_PARAMETER_FIELDS = (
    "method",
    "eta",
    "mask_rc",
    "beta_er",
    "rmax_sr",
    "tol_sr_boundary",
    "tol_mask_boundary",
    "sr_dr",
    "z_valence",
)


def _stored_parameters(owner: object) -> dict[str, object]:
    """描述符记录的方法参数分量（未构建 ⇒ 中性占位；供版本键/守卫零重算读取）。"""
    descriptor = getattr(owner, _DESCRIPTOR_ATTR, None)
    if isinstance(descriptor, dict) and "method" in descriptor:
        return {key: descriptor.get(key) for key in _PARAMETER_FIELDS}
    return dict.fromkeys(_PARAMETER_FIELDS)


def _vloc_lr_parts(
    session: object,
    boxes: dict | int,
    owner: object,
    parameters: dict[str, object] | None = None,
) -> dict[str, object]:
    """当前失效判据分量（纯标量/串比对，无哈希）：positions 版本 ‖ s1_key ‖ vloc_g 摘要 ‖ 方法参数。

    ``boxes`` 可为盒描述符 dict（取 ``s1_key``）或非盒整数 s1_key（恒 0）。
    """
    if parameters is None:
        parameters = _stored_parameters(owner)
    version = positions_version_of(owner)
    if version is None:
        position_part: object = positions_fingerprint(_current_positions(owner))
    else:
        position_part = f"version:{int(version)}"
    s1_key = int(boxes["s1_key"]) if isinstance(boxes, dict) else int(boxes)
    return {
        "positions_version": version,
        "positions_fingerprint": position_part,
        "s1_key": s1_key,
        "vloc_g_fingerprint": _vloc_g_fingerprint(session, owner),
        "method": str(parameters["method"]),
        "method_parameters": (
            f"eta={parameters['eta']!r};rc={parameters['mask_rc']!r};"
            f"beta_er={parameters['beta_er']!r};rmax_sr={parameters['rmax_sr']!r};"
            f"tol_sr={parameters['tol_sr_boundary']!r};tol_mask={parameters['tol_mask_boundary']!r};"
            f"sr_dr={parameters['sr_dr']!r};z={parameters['z_valence']!r}"
        ),
    }


def _vloc_lr_key(
    session: object, boxes: dict | int, owner: object, parameters: dict[str, object] | None = None
):
    """失效 key = sha256(positions 版本/回退指纹 ‖ s1_key ‖ vloc_g 摘要 ‖ 方法参数) 截 63 位。"""
    parts = _vloc_lr_parts(session, boxes, owner, parameters)
    digest = hashlib.sha256()
    digest.update(b"adm-vloc-lr-v3")
    digest.update(str(parts["positions_fingerprint"]).encode("ascii"))
    digest.update(np.int64(int(parts["s1_key"])).tobytes())
    digest.update(str(parts["vloc_g_fingerprint"]).encode("ascii"))
    digest.update(str(parts["method"]).encode("ascii"))
    digest.update(str(parts["method_parameters"]).encode("ascii"))
    key = int.from_bytes(digest.digest()[:8], "little") & ((1 << 63) - 1)
    return key, parts


def _vloc_lr_ready(owner: object) -> bool:
    """驻留槽就绪位（threads = C++ context；mpi = wire ``READY_VLOC_LR``；gpu = workspace 位）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "vloc_lr_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_VLOC_LR) if callable(metadata) else False
    if track == "gpu":
        workspace = getattr(owner, "_workspace", None)
        return bool(
            workspace is not None
            and workspace.ready("potential")
            and getattr(workspace, "vloc_lr_ready", False)
        )
    return False


def _grid_meta(owner: object) -> tuple[list[int], int, int]:
    shape = [
        int(getattr(owner, "ngrid_x", 0) or 0),
        int(getattr(owner, "ngrid_y", 0) or 0),
        int(getattr(owner, "ngrid_z", 0) or 0),
    ]
    npt = shape[0] * shape[1] * shape[2]
    return shape, int(npt), int(npt) * 16


def init_vloc_lr_g(
    session: object,
    method: object = None,
    *,
    beta_er: float = 0.5,
    rmax_sr: float = 20.0,
    tol_sr_boundary: float = 1e-7,
    tol_mask_boundary: float = 1e-3,
    sr_dr: float = 0.02,
    eta: float | None = None,
    mask_rc: float | None = None,
    species_bag: object = None,
) -> dict[str, object]:
    """setup 链一次构建并驻留长程局域势 G 表 ``vloc_lr_g``（threads / mpi / gpu）。

    ``method=None`` ⇒ 默认 ``"erf"``（ADR-0087 增补 A4，PW 与 AO 同为 ``"erf"``；``"mask"``
    保留为显式可选，与盒 S1 同参时复用盒 S1）；``"erfc"``
    入口归一为 ``"erf"``（同 key / 同缓存 / ``build_count`` 不增）。参数默认与单位见模块
    docstring（Bohr / Ha / Bohr⁻¹）。``eta`` / ``mask_rc`` 为 ``None`` ⇒ 取盒已声明值
    （非盒取 :data:`_vloc_params.DEFAULT_ETA` / ``DEFAULT_MASK_RC``）。

    盒路径顺序：``setup`` → ``allocate_eigensolve``/``allocate_kb`` → ``allocate_forces`` →
    ``set_positions_charges`` → ``init_pwproj_tables`` → ``allocate_boxes`` →
    ``init_box_cache`` → ``allocate_potential`` + ``vloc_g`` push → **``init_vloc_lr_g``**。
    干净非盒路径无需 ``allocate_boxes``/``init_box_cache``/``allocate_kb``/``init_pwproj_tables``：
    ``setup`` → ``allocate_forces`` → ``set_positions_charges`` → ``allocate_potential`` +
    ``vloc_g`` push + 逐物种 ``V_loc(r)`` 径向表（``species_bag`` 或既有 pwproj/stress 槽）
    → **``init_vloc_lr_g``**。同 key ⇒ 驻留侧**跳过重算**；非法输入抛可恢复 ``ValueError``。
    """
    owner = _owner(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise NotImplementedError(
            f"init_vloc_lr_g 不支持的 backend {track!r}（只 threads / mpi / gpu）"
        )
    canonical, requested = normalize_vloc_method(method)
    from ._boxes import boxes_descriptor  # noqa: PLC0415（避开导入环）

    has_box = has_box_declaration(session)
    boxes = require_box_cache(session) if has_box else None  # B1 指纹 + 盒缓存就绪守卫
    if not bool(getattr(owner, "potential_ready", False)):
        raise RuntimeError(
            "init_vloc_lr_g 需要 potential 组（vloc_g 槽）：先 allocate_potential 并 push vloc_g"
            "（calc_vh_vloc_vxc 或 push_vloc_g）"
        )
    if not bool(getattr(owner, "forces_ready", False)):
        raise RuntimeError(
            "init_vloc_lr_g 需要 forces 组（positions 槽）：先 allocate_forces + set_positions_charges"
        )
    geometry = boxes_descriptor(session) if has_box else None
    parameters = resolve_parameters(
        session,
        geometry,
        canonical,
        beta_er=beta_er,
        rmax_sr=rmax_sr,
        tol_sr_boundary=tol_sr_boundary,
        tol_mask_boundary=tol_mask_boundary,
        sr_dr=sr_dr,
        eta=eta,
        mask_rc=mask_rc,
    )
    reuse_box_short = bool(
        has_box
        and canonical == "mask"
        and parameters["eta"] == parameters["box_eta"]
        and parameters["mask_rc"] == parameters["box_rc"]
        and parameters["sr_dr"] == _BOX_SR_DR
    )
    mask_nodes: list[NDArray[np.float64]] = []
    mask_values: list[NDArray[np.float64]] = []
    if canonical == "mask" and not reuse_box_short:
        from ._boxes.geometry import mask_radial_table  # noqa: PLC0415

        for kappa, radius in enumerate(parameters["mask_rc"]):
            mesh, table = mask_radial_table(float(parameters["eta"]), float(radius))
            mask_nodes.append(np.ascontiguousarray(mesh, dtype=np.float64))
            mask_values.append(np.ascontiguousarray(table, dtype=np.float64))
    key, parts = _vloc_lr_key(session, boxes if has_box else 0, owner, parameters)
    accounting: dict[str, int] = {}
    radial: dict[str, object] | None = None
    local_nodes: list[NDArray[np.float64]] = []
    local_values: list[NDArray[np.float64]] = []
    if not reuse_box_short:
        local_nodes, local_values = local_radial_tables(
            session, species_bag, len(parameters["z_valence"])
        )
    if track == "gpu":
        from ._gpu.box_vloc_act import prepare_vloc_lr  # noqa: PLC0415

        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        if not reuse_box_short:
            radial = unified_vsr_tables(
                local_nodes, local_values, mask_nodes, mask_values, parameters, canonical
            )
        build_count = int(
            prepare_vloc_lr(
                session,
                workspace,
                descriptor=boxes,
                key=int(key),
                short_nodes=None if radial is None else radial["nodes"],
                short_values=None if radial is None else radial["values"],
                short_cutoffs=None if radial is None else radial["cutoff_radii"],
            )
        )
        if radial is None:
            radial = gpu_box_radial_tables(
                workspace, len(parameters["z_valence"]), parameters["mask_rc"]
            )
        accounting = {
            "vram_bytes": int(workspace.vram_bytes()),
            "peak_vram_bytes": int(workspace.peak_vram_bytes()),
        }
    elif track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        build_count = int(
            context.prepare_vloc_lr(
                int(key),
                canonical,
                float(parameters["beta_er"]),
                float(parameters["rmax_sr"]),
                float(parameters["tol_sr_boundary"]),
                float(parameters["tol_mask_boundary"]),
                float(parameters["sr_dr"]),
                reuse_box_short,
                None if canonical != "erf" else np.asarray(parameters["z_valence"], np.float64),
                np.asarray(parameters["mask_rc"], np.float64) if mask_nodes else None,
                mask_nodes or None,
                mask_values or None,
                local_nodes or None,
                local_values or None,
            )
        )
        radial = _threads_radial_tables(context, len(parameters["z_valence"]))
    else:
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        if not reuse_box_short and not local_nodes:
            local_nodes, local_values = local_radial_tables(
                session, species_bag, len(parameters["z_valence"])
            )
        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PREPARE_VLOC_LR,
            [
                int(key),
                0 if canonical == "mask" else 1,
                float(parameters["beta_er"]),
                float(parameters["rmax_sr"]),
                float(parameters["tol_sr_boundary"]),
                float(parameters["tol_mask_boundary"]),
                float(parameters["sr_dr"]),
                1 if reuse_box_short else 0,
                np.asarray(parameters["z_valence"], dtype=np.float64),
                local_nodes,
                local_values,
                np.asarray(parameters["mask_rc"], dtype=np.float64)
                if mask_nodes else np.empty(0, dtype=np.float64),
                mask_nodes,
                mask_values,
            ],
        )
        build_count = int(reply[0])
        owner._metadata_cache = None  # type: ignore[attr-defined]  # READY_VLOC_LR 位刷新
        radial = mpi_radial_tables(owner, len(parameters["z_valence"]))
    v_sr_source = "box_s1" if reuse_box_short else "unified"
    shape, npt, nbytes = _grid_meta(owner)
    descriptor: dict[str, object] = {
        "key": int(key),
        "s1_key": int(parts["s1_key"]),
        "positions_version": parts["positions_version"],
        "positions_fingerprint": parts["positions_fingerprint"],
        "vloc_g_fingerprint": parts["vloc_g_fingerprint"],
        "method": canonical,
        "beta_er": float(parameters["beta_er"]),
        "rmax_sr": float(parameters["rmax_sr"]),
        "tol_sr_boundary": float(parameters["tol_sr_boundary"]),
        "tol_mask_boundary": float(parameters["tol_mask_boundary"]),
        "sr_dr": float(parameters["sr_dr"]),
        "eta": float(parameters["eta"]),
        "mask_rc": [float(value) for value in parameters["mask_rc"]],
        "z_valence": [float(value) for value in parameters["z_valence"]],
        "method_parameters": parts["method_parameters"],
        "v_sr_source": v_sr_source,
        "build_count": int(build_count),
        "grid_shape": shape,
        "npt": npt,
        "bytes": nbytes,
        "layout": "density 倒空间行序（含 padding 全网格，FFT 频率序）",
    }
    if requested is not None:
        descriptor["requested_method"] = requested
    if radial is not None:
        store_vloc_sr_radial(
            owner,
            radial["nodes"],
            radial["values"],
            radial["cutoff_radii"],
            canonical,
            v_sr_source,
        )
        tables = {"nodes": radial["nodes"], "values": radial["values"],
                  "cutoff_radii": radial["cutoff_radii"]}
        descriptor["max_boundary_v_sr"] = vloc_sr_boundary_maxima(tables)
        descriptor["v_sr_cutoff_radii"] = [float(value) for value in radial["cutoff_radii"]]
        descriptor["v_sr_fingerprint"] = _radial_fingerprint(tables)
    descriptor.update(accounting)
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)
    return dict(descriptor)


def _threads_radial_tables(context: object, nspecies: int) -> dict[str, object]:
    """threads 轨从 C++ 驻留槽显式读回逐物种 ``v_sr`` 径向表（KB 级小表）。"""
    nodes: list[NDArray[np.float64]] = []
    values: list[NDArray[np.float64]] = []
    for kappa in range(int(nspecies)):
        nodes.append(np.asarray(context.vloc_sr_radial_nodes(kappa), dtype=np.float64))  # type: ignore[attr-defined]
        values.append(np.asarray(context.vloc_sr_radial_values(kappa), dtype=np.float64))  # type: ignore[attr-defined]
    cutoffs = np.asarray(context.vloc_sr_cutoffs(), dtype=np.float64)  # type: ignore[attr-defined]
    return {"nodes": nodes, "values": values, "cutoff_radii": cutoffs}


def _radial_fingerprint(tables: dict[str, object]) -> str:
    digest = hashlib.sha256()
    for nodes, values in zip(tables["nodes"], tables["values"]):
        digest.update(np.ascontiguousarray(nodes, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(tables["cutoff_radii"], dtype=np.float64).tobytes())
    return digest.hexdigest()


def require_vloc_lr_g(session: object, *, box_consumption: bool = False) -> dict[str, object]:
    """vloc_lr_g 消费守卫（描述符 / 读写访问器共用；无布尔 stale 旗标）。

    顺序：盒缓存守卫（B1 positions/声明指纹 → 盒缓存就绪/指纹）→ 驻留槽就绪位（缺 ⇒ 指路
    ``init_vloc_lr_g``）→ 当前判据分量比对（positions 版本/回退指纹 / s1_key / vloc_g 记录摘要
    / 方法参数任一变 ⇒ ``RuntimeError``；纯标量/串比对，无每 act 哈希）。``box_consumption=True``
    （盒 hψ / 盒能量 / 盒力 / 盒应力等盒消费路径）另校验 ``v_sr_source == "box_s1"``：盒 S1
    的 ``v_sr`` 与 ``vloc_lr_g`` 用不同方法/参数时显式 ``RuntimeError``（禁静默混加长短程）。
    """
    owner = _owner(session)
    has_box = has_box_declaration(session)
    boxes = require_box_cache(session) if has_box else 0
    descriptor = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _vloc_lr_ready(owner) or not isinstance(descriptor, dict):
        raise RuntimeError(
            "vloc_lr_g 未构建：先 allocate_potential + vloc_g push + init_vloc_lr_g(session)"
            "（盒路径还须 allocate_boxes + init_box_cache）"
        )
    if not bool(getattr(owner, "potential_ready", False)) or not bool(
        getattr(owner, "forces_ready", False)
    ):
        raise RuntimeError(
            "vloc_lr_g 需要 potential（vloc_g）与 forces（positions）组：请重跑 setup 链"
        )
    from ._boxes import boxes_descriptor  # noqa: PLC0415（避开导入环）

    geometry = boxes_descriptor(session) if has_box else None
    parameters = {
        "method": str(descriptor.get("method", "erf")),
        "eta": descriptor.get("eta"),
        "mask_rc": descriptor.get("mask_rc"),
        "beta_er": descriptor.get("beta_er"),
        "rmax_sr": descriptor.get("rmax_sr"),
        "tol_sr_boundary": descriptor.get("tol_sr_boundary"),
        "tol_mask_boundary": descriptor.get("tol_mask_boundary"),
        "sr_dr": descriptor.get("sr_dr"),
        "z_valence": _descriptor_valence(owner, descriptor, geometry),
    }
    current = _vloc_lr_parts(session, boxes, owner, parameters)
    if any(descriptor.get(field) != current[field] for field in _KEY_FIELDS):
        raise RuntimeError(
            "vloc_lr_g 的失效指纹与当前声明不符（positions / s1_key（赝势/rc/eta）/ vloc_g / "
            "method 及方法参数 任一变化）：请重跑 init_vloc_lr_g(session)"
            "（盒路径须先 allocate_boxes + init_box_cache；禁静默陈旧/布尔 stale）"
        )
    if box_consumption and (
        not has_box or str(descriptor.get("v_sr_source", "")) != "box_s1"
    ):
        raise RuntimeError(
            "vloc_lr_g 的短程 v_sr 来源（v_sr_source = "
            f"{descriptor.get('v_sr_source')!r}，method={descriptor.get('method')!r}）与盒 S1 "
            "v_sr（固定 mask + 盒 rc/eta）不一致：盒 hpsi / 盒能量 / 盒力 / 盒应力不能混用不同"
            "方法的短程与长程。请重跑 init_vloc_lr_g(session)（method=\"mask\" 且 eta/mask_rc/"
            "sr_dr 与盒一致）使长短程同源（禁静默混加）"
        )
    return descriptor


def _descriptor_valence(owner: object, descriptor: dict, geometry: dict) -> list[float]:
    """描述符的方法参数分量：逐物种 Z_κ（若描述符无记录则按当前会话重算）。"""
    recorded = descriptor.get("z_valence")
    if isinstance(recorded, list):
        return [float(value) for value in recorded]
    session = owner
    return species_valence(session, len(geometry["rc_by_species"]))


def vloc_lr_g_descriptor(session: object) -> dict[str, object]:
    """vloc_lr_g 描述符副本（key / 判据分量 / 方法参数 / 构建计数 / 网格 / 字节；守卫含分量校验）。"""
    descriptor = require_vloc_lr_g(session)
    copied = dict(descriptor)
    copied["grid_shape"] = list(descriptor["grid_shape"])  # type: ignore[arg-type]
    return copied


def _read_vloc_lr_g(session: object) -> NDArray[np.complex128]:
    """读 vloc_lr_g（threads 零拷贝视图 / mpi 归并快照 / gpu 显式快照；消费守卫含指纹校验）。"""
    require_vloc_lr_g(session)
    owner = _owner(session)
    if _track(owner) == "threads":
        return np.asarray(owner._context.vloc_lr_g(), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    if _track(owner) == "gpu":
        return np.asarray(owner._snapshot("vloc_lr_g"), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    return np.asarray(owner._read("vloc_lr_g"), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]


def _write_vloc_lr_g(session: object, values: object) -> NDArray[np.complex128]:
    """写 vloc_lr_g（agent 显式数据访问；threads 内部写句柄零拷贝写、返回只读视图 / mpi
    ``PUSH_FIELD`` / gpu device 槽写）。"""
    require_vloc_lr_g(session)
    owner = _owner(session)
    array = np.asarray(values, dtype=np.complex128).reshape(-1)
    if _track(owner) == "threads":
        # 内部写句柄：pybind writeable=True（ADR-0072 D5：对外访问器恒只读，写经 push）。
        view = np.asarray(  # type: ignore[attr-defined]
            owner._context.vloc_lr_g(writeable=True), dtype=np.complex128
        ).reshape(-1)
        if array.size != view.size:
            raise ValueError(
                f"push_vloc_lr_g 长度 {array.size} != vloc_lr_g 槽长 {view.size}（ng_density）"
            )
        view[...] = array
        view.setflags(write=False)
        note_potential_write(owner, "vloc_lr_write", array)  # C7/ADR-0074 D5：活表直写写事件（保留干预缝）
        return view
    if _track(owner) == "gpu":
        owner._store("vloc_lr_g", None, array)  # type: ignore[attr-defined]
        note_potential_write(owner, "vloc_lr_write", array)  # 同上（gpu 轨）
        return array
    owner._write("vloc_lr_g", None, array)  # type: ignore[attr-defined]
    note_potential_write(owner, "vloc_lr_write", array)  # 同上（mpi 轨）
    return array


class VlocLrOps:
    """vloc_lr_g 驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；**无状态**）。"""

    @property
    def vloc_lr_g_ready(self) -> bool:
        """vloc_lr_g 槽就绪位（``init_vloc_lr_g`` 之后且未失效）。"""
        return _vloc_lr_ready(_owner(self))

    def init_vloc_lr_g(
        self,
        method: object = None,
        *,
        beta_er: float = 0.5,
        rmax_sr: float = 20.0,
        tol_sr_boundary: float = 1e-7,
        tol_mask_boundary: float = 1e-3,
        sr_dr: float = 0.02,
        eta: float | None = None,
        mask_rc: float | None = None,
        species_bag: object = None,
    ) -> dict[str, object]:
        """setup 链一次构建并驻留 ``vloc_lr_g``（默认 ``method=None`` ⇒ ``"erf"``，见
        :func:`adm.session._vloc_lr.init_vloc_lr_g`）。"""
        return init_vloc_lr_g(
            self,
            method,
            beta_er=beta_er,
            rmax_sr=rmax_sr,
            tol_sr_boundary=tol_sr_boundary,
            tol_mask_boundary=tol_mask_boundary,
            sr_dr=sr_dr,
            eta=eta,
            mask_rc=mask_rc,
            species_bag=species_bag,
        )

    def vloc_lr_g_descriptor(self) -> dict[str, object]:
        """vloc_lr_g 描述符（指纹 / 方法参数 / 构建计数 / 网格 / 字节；缺表或失效报错）。"""
        return vloc_lr_g_descriptor(self)

    @property
    def vloc_lr_g_build_count(self) -> int:
        """vloc_lr_g 累计构建计数（同 key 不重算计量硬门）。"""
        return int(require_vloc_lr_g(self)["build_count"])

    def vloc_lr_g(self) -> NDArray[np.complex128]:
        """长程局域势 G 表（density 倒空间行序一维 ``complex128``；threads 零拷贝视图）。"""
        return _read_vloc_lr_g(self)

    def push_vloc_lr_g(self, values: object) -> NDArray[np.complex128]:
        """写 ``vloc_lr_g``（agent 显式数据访问；返回值 = 本次写入的只读视图/数组）。"""
        return _write_vloc_lr_g(self, values)

    def vloc_sr_radial_tables(self) -> dict[str, object]:
        """本次 ``vloc_lr_g`` 消费的逐物种 ``v_sr`` 径向表（显式读回；硬门 3）。"""
        return vloc_sr_radial_tables(self)

    def eval_vloc_sr_on_points(self, points: object) -> NDArray[np.float64]:
        """实空间短程局域势点值 ``V_SR(points)``（吃同源 ``v_sr`` 径向表；逐位同纯函数）。"""
        return eval_vloc_sr_on_points_session(self, points)
