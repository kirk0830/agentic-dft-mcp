"""MCP tool 族：setup 备料（5 个，``adm.session`` 的 ``_prep`` 纯函数）。

备料原语在 ``setup`` **之前**跑（ADR-0042 D1）：它们不持会话句柄，只吃几何/路径、回纯值。
产物分两类：

- **大产物**（赝势袋、G 球表）→ 存进程级备料槽，回 ``buf://prep/...`` 句柄；agent 后续把它
  当参数传回（:func:`adm.mcp._values.resolve_array` 认得这个 scheme），不必让 JSON 背几十万个数。
- **小产物**（k 点表、带数方案、一个能量标量）→ 直接内联在 ``data`` 里。

metadata 的口径：**直接用备料原语自己那份五要素**（``_prep._describe`` → ``describe_quantity``），
本层只补 ``handles`` / ``data`` / ``affordances`` 三个键（不另写一份物理描述）。**本层无物理**：
公式全在被包装的纯函数里。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.session import (
    calc_vnn as prep_vnn,
    estimate_nbands as prep_nbands,
    generate_gbas_k as prep_gbas,
    make_mp_kmesh as prep_kmesh,
    read_upf as prep_read_upf,
)

from ._prep_cache import cached_prep
from ._values import BAD_ARGUMENT, PREP_PREFIX, is_handle, prep_book, resolve_array
from ._registry import RegistryError
from ._wiring import hints, jsonable, symmetry_ops_of, wired

__all__ = ["read_upf", "make_mp_kmesh", "generate_gbas_k", "estimate_nbands", "calc_vnn"]


# 纯计算缓存层（Wave C / C3）：只缓存原语结果，不缓存带 prep 句柄的 tool 返回，
# 避免 prep_book 清空后命中缓存拿到失效句柄。
@cached_prep
def _cached_read_upf(path: str) -> tuple[Any, dict]:
    return prep_read_upf(str(path))


@cached_prep
def _cached_kmesh(
    cell: np.ndarray,
    divisions: list[int],
    shift: Any,
    symmetry_reduction: bool,
    symmetry_ops: dict | None,
) -> tuple[Any, dict]:
    return prep_kmesh(
        cell,
        divisions,
        shift,
        symmetry_reduction=symmetry_reduction,
        symmetry_ops=symmetry_ops,
    )


@cached_prep
def _cached_gbas(
    cell: np.ndarray, cutoff_hartree: float, k_cart: np.ndarray
) -> tuple[Any, dict]:
    return prep_gbas(cell, cutoff_hartree, k_cart)


@cached_prep
def _cached_nbands(
    number_of_electrons: float,
    nspin: int,
    smearing_sigma: float,
    nband: int | None,
    smearing_factor: float,
    k_bases: Any,
    k_cart: Any,
) -> tuple[Any, dict]:
    return prep_nbands(
        number_of_electrons,
        nspin=nspin,
        smearing_sigma=smearing_sigma,
        nband=nband,
        smearing_factor=smearing_factor,
        k_bases=k_bases,
        k_cart=k_cart,
    )


@cached_prep
def _cached_vnn(
    cell: np.ndarray,
    atom_positions: np.ndarray,
    charges: np.ndarray,
    cutoff_rho_hartree: float,
    alpha: float | None,
) -> tuple[Any, dict]:
    return prep_vnn(cell, atom_positions, charges, cutoff_rho_hartree, alpha)


def _array(reference: object) -> np.ndarray | None:
    """备料数组入参（**无会话**）：内联 JSON，或 ``buf://prep/...`` 备料产物句柄。

    备料原语在 ``setup`` 之前跑、不持 session，故这里的 ``resolve_array`` 会话位是空的：会话槽
    （``buf://session/<id>/<name>``）与驻留场句柄一律拒绝，免得 agent 以为"传个句柄就行"却在
    无人处拿到另一份数据。
    """
    if reference is None:
        return None
    if is_handle(reference) and not str(reference).startswith(PREP_PREFIX):
        raise RegistryError(
            BAD_ARGUMENT,
            f"备料 tool 只收内联数组或备料产物句柄（buf://prep/...），收到 {str(reference)!r}："
            "会话槽/驻留场属于某个 session，备料阶段还没有会话",
        )
    return resolve_array(reference, "")


def _enrich(
    metadata: dict,
    tool: str,
    *,
    kind: str | None = None,
    item: object = None,
    values: object = None,
    inputs: tuple[str, ...] = (),
    diagnostics: dict | None = None,
    actions: tuple[str, ...] = (),
) -> dict:
    """备料原语的 metadata + tool 面的三个键：句柄（大产物）、内联 data（小产物）、可供性。"""
    record = dict(metadata)
    record["provenance"] = {"tool": tool, "inputs": list(inputs)}
    record["diagnostics"] = {**record.get("diagnostics", {}), **dict(diagnostics or {})}
    if kind is not None:
        record["handles"] = {"artifact": prep_book().put(kind, item)}
    record["data"] = jsonable(values)
    if actions:
        record["affordances"] = hints(actions)
    return record


@wired
def read_upf(path: str) -> dict:
    """见 ``adm.session.read_upf``。"""
    pseudopotential, metadata = _cached_read_upf(str(path))
    return _enrich(
        metadata,
        "read_upf",
        kind="upf",
        item=pseudopotential,
        inputs=(str(path),),
        diagnostics={
            "path": str(path),
            "z_valence": float(pseudopotential["header"]["z_valence"]),
            "has_nlcc": pseudopotential["nlcc"] is not None,
            # 逐投影子角动量是 allocate_kb / allocate_forces 的必填入参，只有 UPF 知道 ⇒ 放诊断里
            # 让 agent 自己拼 KB 列秩（Σ_l channels_l·(2l+1)），不另设 tool。
            "angular_momenta": [
                int(beta["angular_momentum"]) for beta in pseudopotential["nonlocal"]["beta"]
            ],
            "settings_keys": sorted(str(key) for key in pseudopotential),
        },
        actions=("allocate_kb", "allocate_forces", "init_kbproj_vloc_core_tables", "calc_vnn"),
    )


@wired
def make_mp_kmesh(
    cell: Any = None,
    divisions: Any = None,
    shift: Any = None,
    symmetry_reduction: bool = False,
    symmetry_ops: Any = None,
) -> dict:
    """见 ``adm.session.make_mp_kmesh``（``symmetry_reduction=True`` 时出 ir-k 9 键 dict）。"""
    ops = None if symmetry_ops is None else symmetry_ops_of(symmetry_ops, tool="make_mp_kmesh")
    kpoints, metadata = _cached_kmesh(
        np.asarray(_array(cell), dtype=np.float64).reshape(3, 3),
        [int(value) for value in np.asarray(_array(divisions)).reshape(-1)],
        None if shift is None else _array(shift),
        bool(symmetry_reduction),
        ops,
    )
    if symmetry_reduction:
        return _enrich(
            metadata,
            "make_mp_kmesh",
            kind="kmesh",
            item=kpoints,
            values=kpoints,
            diagnostics={
                "nk": int(kpoints["nk"]),
                "nk_full": int(kpoints["nk_full"]),
                "n_ops_used": int(kpoints["n_ops_used"]),
            },
            actions=("setup", "accumulate_rho", "calc_energy", "generate_gbas_k", "estimate_nbands"),
        )
    return _enrich(
        metadata,
        "make_mp_kmesh",
        kind="kmesh",
        item=kpoints,
        values={"k_cart": np.asarray(kpoints["k_cart"]), "weights": np.asarray(kpoints["weights"])},
        diagnostics={"nk": int(np.asarray(kpoints["k_cart"]).shape[0])},
        actions=("setup", "generate_gbas_k", "estimate_nbands"),
    )


@wired
def generate_gbas_k(cell: Any = None, cutoff_hartree: float = 0.0, k_cart: Any = None) -> dict:
    """逐 k 建平面波 G 基组（``0.5·|G+k|² ≤ cutoff_hartree``），见 ``adm.session.generate_gbas_k``。

    Args:
        cell: (3, 3) 晶格矢量（行是 ``a_i``，Bohr）；可传内联数组或 ``buf://prep/...`` 句柄。
        cutoff_hartree: 动能截断 ``E_cut``（**Hartree**；与 session 原函数一致）。
        k_cart: (nk, 3) 笛卡尔波矢（Bohr⁻¹），如 ``make_mp_kmesh`` 的 ``k_cart``；
            必填，空列表/形状非法由原函数抛 ``ValueError``，``@wired`` 回同构可恢复 ``error``。

    Returns:
        备料 metadata；``handles["artifact"]`` 为 ``buf://prep/...`` 句柄，载荷是
        ``{"pws", "k_bases", "k_cart", "ng"}``（与 ``adm.session.generate_gbas_k`` 一致：
        ``pws`` 是 Γ 球全局平面波网格 dict，``k_bases`` 才是逐 k 的 dict 列表，每项含
        ``gk_cart`` (ng,3)、``ng`` 等）；``diagnostics`` 补 ``nk``（k 点数）与
        ``ng_per_k``（逐 k 平面波数，Python int 列表，与 ``k_bases`` 一一对应）。
    """
    spheres, metadata = _cached_gbas(
        np.asarray(_array(cell), dtype=np.float64).reshape(3, 3),
        float(cutoff_hartree),
        np.asarray(_array(k_cart), dtype=np.float64).reshape(-1, 3),
    )
    k_bases = list(spheres["k_bases"])
    return _enrich(
        metadata,
        "generate_gbas_k",
        kind="gbas",
        item=spheres,
        diagnostics={
            "nk": len(k_bases),
            "ng_per_k": [int(np.asarray(item["gk_cart"]).shape[0]) for item in k_bases],
        },
        actions=("estimate_nbands", "setup"),
    )


@wired
def estimate_nbands(
    number_of_electrons: float,
    nspin: int = 1,
    smearing_sigma: float = 0.0,
    nband: int | None = None,
    smearing_factor: float = 1.4,
    k_bases: Any = None,
    k_cart: Any = None,
) -> dict:
    """见 ``adm.session.estimate_nbands``。"""
    spheres = None if k_bases is None else list(k_bases)
    points = None if k_cart is None else np.asarray(_array(k_cart)).reshape(-1, 3)
    plan, metadata = _cached_nbands(
        float(number_of_electrons),
        int(nspin),
        float(smearing_sigma),
        nband,
        float(smearing_factor),
        spheres,
        points,
    )
    return _enrich(
        metadata,
        "estimate_nbands",
        values=plan,
        inputs=(f"n_electrons={float(number_of_electrons)}",),
        actions=("allocate_eigensolve", "setup"),
    )


@wired
def calc_vnn(
    cell: Any = None,
    atom_positions: Any = None,
    charges: Any = None,
    cutoff_rho_hartree: float = 0.0,
    alpha: float = 0.0,
) -> dict:
    """见 ``adm.session.calc_vnn``。"""
    # alpha 的 JSON 面没有 None：``<= 0`` 是"核内自动选取"的哨兵（与 ``forces`` 的 C++ 惯例同一条），
    # 直接透传 0.0 会被核当"非正"拒绝。
    energy, metadata = _cached_vnn(
        np.asarray(_array(cell), dtype=np.float64).reshape(3, 3),
        np.asarray(_array(atom_positions), dtype=np.float64).reshape(-1, 3),
        np.asarray(_array(charges), dtype=np.float64).reshape(-1),
        float(cutoff_rho_hartree),
        float(alpha) if float(alpha) > 0.0 else None,
    )
    return _enrich(metadata, "calc_vnn", values=float(energy), actions=("calc_energy",))
