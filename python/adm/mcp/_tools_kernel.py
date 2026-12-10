"""MCP tool 族：热点核（10 个）——求解器、FFT 对、力、解析应力。

**薄包装纪律**（ADR-0042 D2）：入参只做"JSON → numpy/句柄"解析，数值全部由
:class:`adm.session.Session` 的方法或 :mod:`adm.session` 的自由函数给出。本层不加公式、不做 fusion
（三势不合并、密度不做隐式 k 求和）。

返回一律是**五要素 metadata**：成功时尽可能给"这一核产出的那个驻留场"的字段级快照
（:func:`adm.mcp._wiring.field_meta`，大数组只回句柄）；只有显式传了 caller-owned 输出数组时
才退化成 tool 级摘要（驻留槽没被写，读它反而是错的）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
)
from adm.scf.stress_analytic import ewald_reference
from adm.session import Session
from adm.session import calc_stress as stress_of
from adm.session import init_stress_staging

from ._registry import RegistryError
from ._values import BAD_ARGUMENT, resolve_array
from ._metadata import hint_entries
from ._wiring import (
    field_meta,
    materialise,
    occupations_of,
    resolve_artifact,
    session_of,
    status_block,
    tool_meta,
    wired,
)

__all__ = [
    "eigensolve",
    "hpsi",
    "rayleigh_ritz",
    "accept_wfc",
    "rho_from_wfc",
    "potential_grid",
    "grid_to_g",
    "g_to_grid",
    "forces",
    "calc_stress",
]


def _band_count(session: object, nband: int | None) -> int:
    """带数缺省 = 该会话 ``allocate_eigensolve`` 时定下的 ``nband``（不猜）。"""
    return int(session.nband) if not nband else int(nband)


def _operand(reference: object, session_id: str) -> np.ndarray | None:
    """原语操作数：驻留场句柄按该场布局行序取（threads 零拷贝视图即原切片），内联值直转。"""
    return resolve_array(reference, session_id, from_resident=True)


def _field(tool: str, session_id: str, name: str, *, kpoint: int | None = None) -> dict:
    """字段级 metadata + 该工具的下一步可供性。"""
    record = field_meta(tool, session_id, name, kpoint=kpoint)
    record["affordances"] = hint_entries(_NEXT.get(tool, ("inspect_field", "session_status")))
    return record


#: 每族产出的"下一步"（判据全在物理核里，这里只是导航）。
_NEXT: dict[str, tuple[str, ...]] = {
    "eigensolve": ("solve_warm", "calc_occupation", "inspect_field"),
    "hpsi": ("rayleigh_ritz", "inspect_field"),
    "rayleigh_ritz": ("accept_wfc", "calc_occupation", "inspect_field"),
    "accept_wfc": ("solve_warm", "eigensolve", "inspect_field"),
    "rho_from_wfc": ("accumulate_rho", "calc_drho", "inspect_field"),
    "potential_grid": ("solve_warm", "hpsi", "inspect_field"),
    "grid_to_g": ("calc_energy", "inspect_field"),
    "g_to_grid": ("calc_energy", "inspect_field"),
    "forces": ("calc_stress", "validate_forces_fd", "session_status"),
    "calc_stress": ("validate_stress_fd", "session_status"),
}


@wired
def eigensolve(
    session_id: str,
    ik: int = 0,
    nband: int | None = None,
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    expansion_factor: int = DEFAULT_EXPANSION_FACTOR,
    max_subspace: int | None = None,
) -> dict:
    """见 ``adm.session.Session.eigensolve``。"""
    session = session_of(session_id)
    band = _band_count(session, nband)
    subspace = int(session.map_wave(int(ik)).ngmax) if max_subspace is None else int(max_subspace)
    status, converged, niter = session.eigensolve(
        int(ik),
        band,
        float(energy_tolerance),
        int(max_iterations),
        int(expansion_factor),
        subspace,
    )
    record = _field("eigensolve", session_id, "evals", kpoint=int(ik))
    record["diagnostics"].update(
        status_block(
            status,
            niter=int(niter),
            nband=band,
            converged_bands=int(np.count_nonzero(converged)),
            max_subspace=subspace,
        )
    )
    return record


@wired
def hpsi(session_id: str, ik: int = 0, psi: Any = None, result: Any = None) -> dict:
    """见 ``adm.session.Session.hpsi``。"""
    session = session_of(session_id)
    explicit = _operand(result, session_id)
    session.hpsi(int(ik), _operand(psi, session_id), explicit)
    if explicit is None:
        return _field("hpsi", session_id, "hpsi_apply", kpoint=int(ik))
    record = tool_meta(
        "hpsi",
        Session.hpsi,
        session,
        session_id,
        quantity="hpsi_apply",
        symbol="Hψ",
        units="Hartree·系数",
        diagnostics={"nband": int(np.asarray(explicit).shape[0]), "wrote": "caller_owned"},
        handles={"hpsi_apply": materialise(session_id, "hpsi_apply", explicit)},
        actions=_NEXT["hpsi"],
    )
    return record


@wired
def rayleigh_ritz(session_id: str, ik: int = 0, nband: int | None = None) -> dict:
    """见 ``adm.session.Session.rayleigh_ritz``。"""
    session = session_of(session_id)
    band = _band_count(session, nband)
    status, evals, _evals_all, evecs = session.rayleigh_ritz(int(ik), band)
    record = _field("rayleigh_ritz", session_id, "evals", kpoint=int(ik))
    record["diagnostics"].update(
        status_block(
            status,
            nband=band,
            ritz_evals=[float(value) for value in np.asarray(evals)],
            rotation_shape=list(np.asarray(evecs).shape),
            accepted=False,
        )
    )
    return record


@wired
def accept_wfc(session_id: str, ik: int = 0) -> dict:
    """见 ``adm.session.Session.accept_wfc``。"""
    session = session_of(session_id)
    session.accept_wfc(int(ik))
    return _field("accept_wfc", session_id, "wfc", kpoint=int(ik))


@wired
def rho_from_wfc(
    session_id: str, ik: int = 0, wfc_borrowed: Any = None, occupation: Any = None
) -> dict:
    """见 ``adm.session.Session.rho_from_wfc``。"""
    if occupation is None:
        raise RegistryError(
            BAD_ARGUMENT,
            "rho_from_wfc 需要 occupation（逐带占据数，已含自旋简并、未乘 w_k）："
            "用 calc_occupation 回传的 buf://prep/... 句柄或内联一维数组",
        )
    session = session_of(session_id)
    weights = np.asarray(_operand(occupation, session_id), dtype=np.float64).reshape(-1)
    session.rho_from_wfc(int(ik), _operand(wfc_borrowed, session_id), weights)
    record = _field("rho_from_wfc", session_id, "rho_grid")
    record["diagnostics"].update({"kpoint": int(ik), "bands": int(weights.size)})
    return record


@wired
def potential_grid(session_id: str) -> dict:
    """见 ``adm.session.Session.potential_grid``。"""
    session = session_of(session_id)
    session.potential_grid()
    return _field("potential_grid", session_id, "potential_grid_field")


@wired
def grid_to_g(session_id: str, field_grid: Any = None, field_g: Any = None) -> dict:
    """见 ``adm.session.Session.grid_to_g``。"""
    session = session_of(session_id)
    source = _operand(field_grid, session_id)
    target = _operand(field_g, session_id)
    session.grid_to_g(source, target)
    if target is not None:
        return tool_meta(
            "grid_to_g",
            Session.grid_to_g,
            session,
            session_id,
            quantity="field_g",
            symbol="A(G)",
            units="见输入场",
            diagnostics={"wrote": "caller_owned"},
            actions=_NEXT["grid_to_g"],
        )
    return _field("grid_to_g", session_id, "rho_g")


@wired
def g_to_grid(session_id: str, field_g: Any = None, field_grid: Any = None) -> dict:
    """见 ``adm.session.Session.g_to_grid``。"""
    session = session_of(session_id)
    source = _operand(field_g, session_id)
    target = _operand(field_grid, session_id)
    session.g_to_grid(source, target)
    if target is not None:
        return tool_meta(
            "g_to_grid",
            Session.g_to_grid,
            session,
            session_id,
            quantity="field_grid",
            symbol="A(r)",
            units="见输入场",
            diagnostics={"wrote": "caller_owned"},
            actions=_NEXT["g_to_grid"],
        )
    return _field("g_to_grid", session_id, "rho_complex")


@wired
def forces(
    session_id: str,
    species_index: Any = None,
    angular_by_species: Any = None,
    presence: Any = None,
    occupations_by_k: Any = None,
    kweights: Any = None,
    alpha: float = 0.0,
) -> dict:
    """见 ``adm.session.Session.forces``。"""
    session = session_of(session_id)
    angular = [
        np.asarray(_operand(item, session_id), dtype=np.int32).reshape(-1)
        for item in (angular_by_species or [])
    ]
    status, values = session.forces(
        np.asarray(_operand(species_index, session_id), dtype=np.int32).reshape(-1),
        angular,
        np.asarray(_operand(presence, session_id), dtype=np.uint8).reshape(-1),
        occupations_of(occupations_by_k),
        np.asarray(_operand(kweights, session_id), dtype=np.float64).reshape(-1),
        float(alpha),
    )
    return tool_meta(
        "forces",
        Session.forces,
        session,
        session_id,
        quantity="forces",
        symbol="F",
        units="Hartree/Bohr",
        values={"forces": np.asarray(values, dtype=np.float64)},
        diagnostics=status_block(status, shape=list(np.asarray(values).shape)),
        actions=_NEXT["forces"],
    )


@wired
def calc_stress(
    session_id: str,
    occupations: Any = None,
    kweights: Any = None,
    energies: dict | None = None,
    angular_by_species: Any = None,
    pseudopotential: Any = None,
    positions: Any = None,
    charges: Any = None,
    cutoff_rho_hartree: float = 0.0,
    use_nlcc: bool = False,
    rho_core_grid: Any = None,
) -> dict:
    """见 ``adm.session.calc_stress``。"""
    session = session_of(session_id)
    species = resolve_artifact(pseudopotential)
    points = np.asarray(_operand(positions, session_id), dtype=np.float64).reshape(-1, 3)
    ions = np.asarray(_operand(charges, session_id), dtype=np.float64).reshape(-1)
    ewald = ewald_reference(
        np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
        points,
        ions,
        float(cutoff_rho_hartree),
        float(session.volume),
        alpha=float(session.stress_alpha),
    )
    init_stress_staging(
        session,
        species,
        points,
        ions,
        ewald,
        use_nlcc=bool(use_nlcc),
        rho_core_grid=_operand(rho_core_grid, session_id),
    )
    matrix = np.asarray(
        stress_of(
            session,
            occupations_of(occupations),
            np.asarray(_operand(kweights, session_id), dtype=np.float64).reshape(-1),
            {str(key): float(value) for key, value in (energies or {}).items()},
            angular_by_species,
            ewald=ewald,
            use_nlcc=bool(use_nlcc),
        ),
        dtype=np.float64,
    )
    return tool_meta(
        "calc_stress",
        stress_of,
        session,
        session_id,
        quantity="stress",
        symbol="σ",
        units="Hartree/Bohr^3",
        values={"stress": matrix, "voigt": matrix.reshape(9)[[0, 4, 8, 5, 2, 1]]},
        diagnostics={"alpha": float(session.stress_alpha), "use_nlcc": bool(use_nlcc)},
        actions=_NEXT["calc_stress"],
    )
