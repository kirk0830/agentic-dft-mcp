"""短程 `v_sr` 径向表读回与实空间点值入口（U1；ADR-0087 增补 A2）。

**一句话**：``init_vloc_lr_g`` 建表后把本次实际消费的逐物种 ``v_sr`` 径向表（均匀 ``sr``
网格节点 + 节点值 + 截断半径，KB 级小表）存进会话公开只读槽（硬门 3「驻留侧同源供给与显式
读写回」），并把纯函数 :func:`adm.scf.vloc_sr_points.eval_vloc_sr_on_points` 包成薄会话方法
``session.eval_vloc_sr_on_points(points)``——两者吃**同一张表** ⇒ 结果逐位一致；agent 读回表
后自行修改再喂纯函数即可立即改变点势输出（方法开发干预缝，ADR-0056）。

**搬运账**：表 = 每物种 ``n_sr``（默认 rc/sr_dr ≈ 200）个 float64 × 2（节点/值）+ 标量截断
半径；threads 轨从 C++ 驻留槽读回（一次性、setup 级）；mpi 轨经
``OP_VLOC_SR_TABLES`` 从 server 显式读回同一张小表（setup 一次）；gpu 轨由统一 C++
构建器产物在 setup 一次下推，三轨与纯函数逐位/容差同源。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "eval_vloc_sr_on_points_session",
    "vloc_sr_boundary_maxima",
    "vloc_sr_radial_tables",
]

#: 会话对象上的只读径向表槽名（Python 小元数据 + KB 级小数组）。
_RADIAL_ATTR = "_vloc_sr_radial"


def _owner(session: object) -> object:
    return getattr(session, "_impl", session)


def store_vloc_sr_radial(
    owner: object,
    nodes: list[NDArray[np.float64]],
    values: list[NDArray[np.float64]],
    cutoffs: NDArray[np.float64],
    method: str,
    source: str,
) -> None:
    """登记本次 ``vloc_lr_g`` 消费的逐物种 ``v_sr`` 径向表（init 成功后调用一次）。"""
    setattr(
        owner,
        _RADIAL_ATTR,
        {
            "method": str(method),
            "v_sr_source": str(source),
            "nodes": [np.ascontiguousarray(item, dtype=np.float64) for item in nodes],
            "values": [np.ascontiguousarray(item, dtype=np.float64) for item in values],
            "cutoff_radii": np.ascontiguousarray(cutoffs, dtype=np.float64),
        },
    )


def _stored(owner: object) -> dict[str, object]:
    tables = getattr(owner, _RADIAL_ATTR, None)
    if not isinstance(tables, dict):
        raise RuntimeError(
            "v_sr 径向表未登记：先调 init_vloc_lr_g（setup 链 allocate_boxes → init_box_cache → "
            "vloc_g 就绪 → init_vloc_lr_g）"
        )
    return tables


def vloc_sr_radial_tables(session: object) -> dict[str, object]:
    """本次 ``vloc_lr_g`` 消费的逐物种 ``v_sr`` 径向表（公开只读副本；硬门 3 显式读回）。

    返回 ``{"method", "v_sr_source", "nodes": [逐物种一维 float64], "values": [逐物种一维
    float64], "cutoff_radii": (nspecies,) float64}``（均为副本，改动不影响驻留侧；要把改动
    喂回点势计算，直接把改后的表传给 :func:`adm.scf.eval_vloc_sr_on_points`）。
    """
    from ._vloc_lr import require_vloc_lr_g  # noqa: PLC0415（避开导入环）

    require_vloc_lr_g(session)
    tables = _stored(_owner(session))
    return {
        "method": str(tables["method"]),
        "v_sr_source": str(tables["v_sr_source"]),
        "nodes": [np.array(item, dtype=np.float64, copy=True) for item in tables["nodes"]],
        "values": [np.array(item, dtype=np.float64, copy=True) for item in tables["values"]],
        "cutoff_radii": np.array(tables["cutoff_radii"], dtype=np.float64, copy=True),
    }


def vloc_sr_boundary_maxima(tables: dict[str, object]) -> list[float]:
    """逐物种 ``max_{r∈[0.97·r_cut, r_cut]} |v_sr(r)|``（Ha；descriptor 诊断字段）。"""
    cutoffs = np.asarray(tables["cutoff_radii"], dtype=np.float64).reshape(-1)
    maxima: list[float] = []
    for kappa, values in enumerate(tables["values"]):
        nodes = np.asarray(tables["nodes"][kappa], dtype=np.float64).reshape(-1)
        data = np.asarray(values, dtype=np.float64).reshape(-1)
        start = 0.97 * float(cutoffs[kappa])
        window = (nodes >= start) & (nodes <= float(cutoffs[kappa]))
        maxima.append(float(np.max(np.abs(data[window]))) if np.any(window) else 0.0)
    return maxima


def eval_vloc_sr_on_points_session(session: object, points: object) -> NDArray[np.float64]:
    """``session.eval_vloc_sr_on_points(points)``：实空间短程点值（吃驻留同源 ``v_sr`` 表）。

    与纯函数 :func:`adm.scf.eval_vloc_sr_on_points` 吃**同一张表**（逐位一致）；
    ``positions`` / 物种映射 / 晶格取会话当前值（``species_meta`` / ``positions`` / ``lattice``）。
    """
    from adm.scf.vloc_sr_points import eval_vloc_sr_on_points  # noqa: PLC0415

    from ._vloc_lr import require_vloc_lr_g  # noqa: PLC0415（避开导入环）
    from ._pwproj import species_meta  # noqa: PLC0415

    require_vloc_lr_g(session)
    owner = _owner(session)
    tables = _stored(owner)
    species_index, _natom, _nspecies = species_meta(session)
    return eval_vloc_sr_on_points(
        points,
        np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3),  # type: ignore[attr-defined]
        np.asarray(species_index, dtype=np.int64).reshape(-1),
        np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),  # type: ignore[attr-defined]
        tables["values"],
        tables["nodes"],
        tables["cutoff_radii"],
    )
