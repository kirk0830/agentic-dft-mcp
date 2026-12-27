"""``vloc_lr_g`` 逐物种 ``V_loc`` / ``v_sr`` 径向小表供给（U1 收尾；ADR-0056 / ADR-0087 A2）。

**一句话**：非盒与 GPU 轨的 ``init_vloc_lr_g`` 需要逐物种 ``V_loc(r)``（构建 ``v_sr``）与
``v_sr`` 节点/值小表（KB 级 setup 一次），本模块提供三项显式入口：

- :func:`has_box_declaration`：区分「已 ``allocate_boxes``」与「干净非盒」；
- :func:`local_radial_tables`：从显式 ``species_bag`` 或既有 pwproj/stress 槽取逐物种
  ``V_loc`` 节点/值（禁新建平行 V_loc 径向表）；
- :func:`unified_vsr_tables`：GPU 轨直接调用统一 C++ ``adm::build_short_radial_spline``
  构造 ``v_sr`` 节点/值/截断小表（与 threads/MPI 同源，禁第二套公式）；
- :func:`mpi_radial_tables`：MPI 轨经 ``OP_VLOC_SR_TABLES`` 从 server 显式读回
  逐物种 ``v_sr`` 小表（ADR-0056 数据面，setup 一次）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "gpu_box_radial_tables",
    "has_box_declaration",
    "local_radial_tables",
    "mpi_radial_tables",
    "unified_vsr_tables",
]


def has_box_declaration(session: object) -> bool:
    """会话是否已 ``allocate_boxes``（区分「有盒但未 init_box_cache」与「干净非盒」）。"""
    try:
        from ._boxes import boxes_descriptor  # noqa: PLC0415（避开导入环）

        boxes_descriptor(session)
    except (RuntimeError, ValueError, AttributeError, KeyError):
        return False
    return True


def local_radial_tables(
    session: object, species_bag: object, nspecies: int
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """逐物种 ``V_loc(r)`` 节点/值（KB 级 setup 小表；显式 ``species_bag`` 或既有 pwproj/stress 槽）。"""
    if species_bag is not None:
        nodes: list[NDArray[np.float64]] = []
        values: list[NDArray[np.float64]] = []
        if len(species_bag) != int(nspecies):
            raise ValueError(
                f"init_vloc_lr_g 的 species_bag 物种数 {len(species_bag)} != {int(nspecies)}"
            )
        for kappa, bag in enumerate(species_bag):
            if not isinstance(bag, dict) or "mesh" not in bag or "local" not in bag:
                raise ValueError(f"species_bag[{kappa}] 缺 mesh.r / local（V_loc 径向表）")
            nodes.append(np.ascontiguousarray(bag["mesh"]["r"], dtype=np.float64).reshape(-1))
            values.append(np.ascontiguousarray(bag["local"], dtype=np.float64).reshape(-1))
        return nodes, values
    nodes = []
    values = []
    for kappa in range(int(nspecies)):
        try:
            nodes.append(
                np.ascontiguousarray(session.pwproj_grid_radius(kappa), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
            )
            values.append(
                np.ascontiguousarray(session.stress_local_radial(kappa), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
            )
        except (RuntimeError, AssertionError, AttributeError) as error:
            raise RuntimeError(
                "非盒 init_vloc_lr_g 需要逐物种 V_loc 径向表：传 species_bag（UPF 解析袋），"
                "或先 init_pwproj_tables + 填 pwproj_grid_radius / stress_local_radial 槽"
            ) from error
    return nodes, values


def unified_vsr_tables(
    local_nodes: list[NDArray[np.float64]],
    local_values: list[NDArray[np.float64]],
    mask_nodes: list[NDArray[np.float64]],
    mask_values: list[NDArray[np.float64]],
    parameters: dict[str, object],
    canonical: str,
) -> dict[str, object]:
    """GPU 轨调用统一 C++ ``adm::build_short_radial_spline`` 构造逐物种 ``v_sr`` 节点/值小表。"""
    from adm import _core  # noqa: PLC0415（adm._core 已在 GpuSession 构造期校验）

    nodes: list[NDArray[np.float64]] = []
    values: list[NDArray[np.float64]] = []
    cutoffs: list[float] = []
    for kappa, (grid, local) in enumerate(zip(local_nodes, local_values)):
        result = _core.pw.build_short_radial_spline(
            grid,
            local,
            mask_nodes[kappa] if canonical == "mask" else None,
            mask_values[kappa] if canonical == "mask" else None,
            canonical,
            float(parameters["z_valence"][kappa]),
            float(parameters["mask_rc"][kappa]),
            float(parameters["rmax_sr"]),
            float(parameters["beta_er"]),
            float(parameters["tol_mask_boundary"] if canonical == "mask"
                  else parameters["tol_sr_boundary"]),
            float(parameters["sr_dr"]),
        )
        nodes.append(np.ascontiguousarray(result["nodes"], dtype=np.float64))
        values.append(np.ascontiguousarray(result["values"], dtype=np.float64))
        cutoffs.append(float(result["cutoff_radius"]))
    return {"nodes": nodes, "values": values, "cutoff_radii": np.asarray(cutoffs, dtype=np.float64)}


def mpi_radial_tables(owner: object, nspecies: int) -> dict[str, object]:
    """MPI 轨从 server 显式读回逐物种 ``v_sr`` 径向小表（KB 级，setup 一次）。"""
    from adm.rpc import ops  # noqa: PLC0415

    nodes: list[NDArray[np.float64]] = []
    values: list[NDArray[np.float64]] = []
    cutoffs: list[float] = []
    for kappa in range(int(nspecies)):
        _status, reply = owner._open(ops.OP_VLOC_SR_TABLES, [kappa])  # type: ignore[attr-defined]
        nodes.append(np.ascontiguousarray(reply[0], dtype=np.float64))
        values.append(np.ascontiguousarray(reply[1], dtype=np.float64))
        cutoffs.append(float(reply[2]))
    return {"nodes": nodes, "values": values, "cutoff_radii": np.asarray(cutoffs, dtype=np.float64)}


def gpu_box_radial_tables(workspace: object, nspecies: int, cutoffs: object) -> dict[str, object]:
    """GPU 盒路径从统一 C++ 构建器下推的 ``box_short_nodes`` / ``box_short_spline`` 读回 ``v_sr`` 小表。

    样条在节点处插值恒等，故在节点上求值即恢复统一 C++ 构建器的 ``v_sr`` 节点值；显式读回
    KB 级小表供 ``vloc_sr_radial_tables`` / ``eval_vloc_sr_on_points`` 消费（setup 一次）。
    """
    from ._gpu.box_spline import evaluate_spline  # noqa: PLC0415（仅 GPU 轨导入 cupy）

    cupy = workspace.cupy
    nodes: list[NDArray[np.float64]] = []
    values: list[NDArray[np.float64]] = []
    for kappa in range(int(nspecies)):
        node = workspace.array("box_short_nodes", kappa)
        coeff = workspace.array("box_short_spline", kappa)
        value = cupy.asnumpy(evaluate_spline(cupy, coeff, node, node)[0])
        nodes.append(np.ascontiguousarray(cupy.asnumpy(node), dtype=np.float64))
        values.append(np.ascontiguousarray(value, dtype=np.float64))
    return {
        "nodes": nodes,
        "values": values,
        "cutoff_radii": np.ascontiguousarray(cutoffs, dtype=np.float64),
    }
