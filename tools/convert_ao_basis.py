#!/usr/bin/env python3
"""外部 AO 轨道文件 -> adm AO basis 契约 npz 转换脚本（ADR-0068 D5）。

外部脏格式只在本脚本处理，不进程序（``adm.ao_basis`` 只读我方 npz）：
- ``abacus --orb A.orb --out B.npz``：ABACUS 数值原子轨道（径向格点值，``radial_grid``）。
- ``csw-nao --orb A.orb [--param P.param] --out B.npz [--ecut 100] [--lmax 2]``：
  csw-nao 的 ``.orb``（径向格点值）与 ``.param``（raw 截断 SBF->AO 系数，``sbf_coeff``）；
  两者同给时校验并合并为双形态（``forms=["radial_grid", "sbf_coeff"]``）。

外部读取坑处理（I7a/I7b）：
- ``.orb`` 超出头声明的多余块：以头为准，忽略并记 ``provenance.actions``；
- ``Number of {L}orbital(s)-->`` 单/复数变体：按 token 正则解析；
- 偶数 Mesh：末尾补一个 ψ=0 点，记 ``pad_even_mesh_append_zero``；
- rcut 与网格 ``(Mesh-1)*dr`` 不一致：显式判定并记 ``rcut_grid_mismatch``（不静默接受）；
- 文件无版本/生成器标识：脚本写 provenance（``source_version_recorded=false``）；
- σ 不写入 ``.orb``：``meta.sigma=null`` + ``sigma_note``（禁当 0）；
- ``.param`` 无 ecut/lmax 表：ecut 取 ``--ecut`` 或 null+注明；lmax 取 ``--lmax`` 或由块推断并记录；
- 文件名一律不作权威元数据（只作为 ``provenance.filename_hint`` 且标 ``authoritative=false``）。
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from adm.ao_basis import (  # noqa: E402
    FORMAT,
    FORM_RADIAL_GRID,
    FORM_SBF_COEFF,
    RADIAL_ARRAY_PREFIX,
    RADIAL_CONVENTION,
    RADIAL_GRID_ARRAY,
    SBF_ARRAY_PREFIX,
    SCHEMA_VERSION,
    SPHERICAL_HARMONICS,
    UNITS,
    write_basis,
)

CONVERTER_NAME = "tools/convert_ao_basis.py"
CONVERTER_VERSION = "1.0.0"
ANGULAR_LETTERS = "SPDFGHIKLMNOQRTUVWXYZ"
_RCUT_TOLERANCE = 1e-10
_NORM_TOLERANCE = 1e-6
_ZETA_TOKEN_RE = re.compile(r"^([A-Z])orbitals?-->$")
_PARAM_ATTR_RE = re.compile(r'([A-Za-z_][\w-]*)\s*=\s*"([^"]*)"')
_PARAM_BLOCK_RE = re.compile(r"<Coefficient\b([^>]*)>(.*?)</Coefficient>", flags=re.S)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_timestamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _find_token(tokens: list[str], target: str, start: int, stop: int | None = None) -> int:
    limit = len(tokens) if stop is None else stop
    for index in range(start, limit):
        if tokens[index] == target:
            return index
    raise ValueError(f"required token {target!r} not found")


def _parse_orb_zeta_counts(tokens: list[str], lmax: int) -> list[int]:
    found: dict[int, int] = {}
    for index, token in enumerate(tokens):
        match = _ZETA_TOKEN_RE.match(token)
        if match is None:
            continue
        l_value = ANGULAR_LETTERS.index(match.group(1))
        if index + 1 >= len(tokens):
            raise ValueError(f"missing zeta count after {token!r}")
        found[l_value] = int(tokens[index + 1])
    if any(count != 0 and l_value > lmax for l_value, count in found.items()):
        raise ValueError(f"nonzero orbital count declared for l > Lmax={lmax}")
    return [found.get(l_value, 0) for l_value in range(lmax + 1)]


def _parse_orb_blocks(
    tokens: list[str], cursor: int, mesh: int
) -> tuple[dict[tuple[int, int], np.ndarray], list[int]]:
    blocks: dict[tuple[int, int], np.ndarray] = {}
    type_values: list[int] = []
    while cursor < len(tokens):
        if tokens[cursor : cursor + 3] != ["Type", "L", "N"]:
            raise ValueError(f"unexpected token at block header: {tokens[cursor]!r}")
        type_value = int(tokens[cursor + 3])
        l_value = int(tokens[cursor + 4])
        zeta = int(tokens[cursor + 5])
        values_start = cursor + 6
        values_stop = values_start + mesh
        if values_stop > len(tokens):
            raise ValueError(f"truncated orbital block for (l={l_value}, zeta={zeta})")
        key = (l_value, zeta)
        if key in blocks:
            raise ValueError(f"duplicate orbital block (l={l_value}, zeta={zeta})")
        blocks[key] = np.array([float(token) for token in tokens[values_start:values_stop]], dtype=np.float64)
        if type_value != 0:
            type_values.append(type_value)
        cursor = values_stop
    return blocks, type_values


def _radial_norm(psi: np.ndarray, r: np.ndarray) -> float:
    integrand = (psi * r) ** 2
    return float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r)))


def _parse_orb(path: Path, species_override: str | None) -> dict[str, Any]:
    tokens = path.read_text(encoding="utf-8").split()
    element_missing = "Element" not in tokens
    if element_missing and species_override is None:
        raise ValueError(f"{path}: missing Element token and no --species fallback given")
    species = species_override if element_missing else tokens[_find_token(tokens, "Element", 0) + 1]
    ecut = float(tokens[_find_token(tokens, "Cutoff(Ry)", 0) + 1])
    rcut = float(tokens[_find_token(tokens, "Cutoff(a.u.)", 0) + 1])
    lmax = int(tokens[_find_token(tokens, "Lmax", 0) + 1])
    counts = _parse_orb_zeta_counts(tokens, lmax)
    summary = _find_token(tokens, "SUMMARY", 0)
    if tokens[summary + 1] != "END":
        raise ValueError(f"{path}: SUMMARY not followed by END")
    mesh = int(tokens[_find_token(tokens, "Mesh", summary + 2) + 1])
    dr_index = _find_token(tokens, "dr", _find_token(tokens, "Mesh", summary + 2) + 2)
    dr = float(tokens[dr_index + 1])
    blocks, type_values = _parse_orb_blocks(tokens, dr_index + 2, mesh)
    declared = [(l_value, zeta) for l_value, count in enumerate(counts) for zeta in range(count)]
    missing = [key for key in declared if key not in blocks]
    if missing:
        raise ValueError(f"{path}: missing declared orbital blocks {missing}")
    extra = sorted(key for key in blocks if key not in set(declared))
    actions: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if extra:
        ignored_keys = [list(key) for key in extra]
        actions.append({"action": "extra_blocks_ignored", "detail": {"declared_lmax": lmax, "ignored_keys": ignored_keys}})
    if type_values:
        warnings.append({"kind": "nonzero_type_column", "values": type_values})
    n_points = mesh
    chi = [blocks[key].copy() for key in declared]
    if mesh % 2 == 0:
        n_points = mesh + 1
        chi = [np.concatenate([psi, np.zeros(1, dtype=np.float64)]) for psi in chi]
        actions.append({
            "action": "pad_even_mesh_append_zero",
            "detail": {"original_n_points": mesh, "new_n_points": n_points, "dr": dr},
        })
    grid_rcut = (mesh - 1) * dr
    tolerance = _RCUT_TOLERANCE * max(1.0, rcut)
    if abs(rcut - grid_rcut) > tolerance:
        detail = {
            "declared_rcut": rcut,
            "grid_rcut": grid_rcut,
            "abs_diff": abs(rcut - grid_rcut),
            "tolerance": tolerance,
            "resolution": "kept declared rcut in meta; r array remains i*dr",
        }
        actions.append({"action": "rcut_grid_mismatch", "detail": detail})
    r_grid = np.arange(n_points, dtype=np.float64) * dr
    norms = [_radial_norm(psi, r_grid) for psi in chi]
    out_of_tolerance = [index for index, norm in enumerate(norms) if abs(norm - 1.0) > _NORM_TOLERANCE]
    max_deviation = float(np.max(np.abs(np.asarray(norms) - 1.0))) if norms else 0.0
    if out_of_tolerance:
        warnings.append({
            "kind": "radial_norm_deviation",
            "indices": out_of_tolerance,
            "max_abs_deviation": max_deviation,
        })
    norm_check = {
        "method": "trapezoid",
        "tolerance": _NORM_TOLERANCE,
        "max_abs_deviation": max_deviation,
        "out_of_tolerance_indices": out_of_tolerance,
    }
    return {
        "species": species, "ecut": ecut, "rcut": rcut, "lmax": lmax,
        "zeta_counts": counts, "mesh": mesh, "dr": dr, "n_points": n_points,
        "r": r_grid, "chi": chi, "actions": actions, "warnings": warnings,
        "norm_check": norm_check,
    }


def _parse_param(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    match = _PARAM_BLOCK_RE.search(text)
    if match is None:
        raise ValueError(f"{path}: <Coefficient> block not found")
    attrs = {key: value.strip() for key, value in _PARAM_ATTR_RE.findall(match.group(1))}
    if "element" not in attrs or "rcut" not in attrs:
        raise ValueError(f"{path}: <Coefficient> missing element or rcut attribute")
    species = attrs["element"]
    rcut = float(attrs["rcut"])
    sigma_source = float(attrs["sigma"]) if attrs.get("sigma") not in (None, "") else None
    tokens = match.group(2).split()
    starts = [index for index, token in enumerate(tokens) if token == "Type"]
    if not starts:
        raise ValueError(f"{path}: no coefficient blocks inside <Coefficient>")
    source_blocks: dict[tuple[int, int], np.ndarray] = {}
    for index, start in enumerate(starts):
        stop = starts[index + 1] if index + 1 < len(starts) else len(tokens)
        if tokens[start + 1 : start + 3] != ["L", "Zeta-Orbital"]:
            raise ValueError(f"{path}: malformed coefficient block header")
        if tokens[start + 3] != species:
            raise ValueError(f"{path}: block element {tokens[start + 3]!r} differs from {species!r}")
        l_value = int(tokens[start + 4])
        zeta_source = int(tokens[start + 5])
        values = np.array([float(token) for token in tokens[start + 6 : stop]], dtype=np.float64)
        if values.size == 0:
            raise ValueError(f"{path}: empty coefficient block (l={l_value}, zeta={zeta_source})")
        if (l_value, zeta_source) in source_blocks:
            raise ValueError(f"{path}: duplicate coefficient block (l={l_value}, zeta={zeta_source})")
        source_blocks[(l_value, zeta_source)] = values
    return {
        "species": species,
        "rcut": rcut,
        "sigma_source": sigma_source,
        "source_blocks": source_blocks,
    }


def _canonicalize_param_blocks(source_blocks: dict[tuple[int, int], np.ndarray], cli_lmax: int | None):
    per_l: dict[int, dict[int, np.ndarray]] = {}
    for (l_value, zeta_source), values in source_blocks.items():
        per_l.setdefault(l_value, {})[zeta_source] = values
    max_seen = max(per_l)
    if cli_lmax is not None and cli_lmax < max_seen:
        raise ValueError(f"--lmax={cli_lmax} is below max l={max_seen} present in .param blocks")
    lmax = max_seen if cli_lmax is None else cli_lmax
    counts = [len(per_l.get(l_value, {})) for l_value in range(lmax + 1)]
    actions: list[dict[str, Any]] = []
    if cli_lmax is None:
        actions.append({"action": "lmax_inferred_from_blocks", "detail": {"lmax": lmax}})
    blocks: dict[tuple[int, int], np.ndarray] = {}
    q_per_l = [0] * (lmax + 1)
    for l_value in range(lmax + 1):
        if l_value not in per_l:
            continue
        source_zetas = sorted(per_l[l_value])
        if source_zetas != list(range(len(source_zetas))):
            actions.append(
                {
                    "action": "zeta_index_reassigned",
                    "detail": {
                        "l": l_value,
                        "source_zeta_values": source_zetas,
                        "canonical_zeta_values": list(range(len(source_zetas))),
                    },
                }
            )
        lengths = {per_l[l_value][source_z].size for source_z in source_zetas}
        if len(lengths) != 1:
            raise ValueError(f"inconsistent coefficient lengths for l={l_value}: {sorted(lengths)}")
        q_per_l[l_value] = lengths.pop()
        for canonical_zeta, source_zeta in enumerate(source_zetas):
            blocks[(l_value, canonical_zeta)] = per_l[l_value][source_zeta].copy()
    return {
        "lmax": lmax,
        "zeta_counts": counts,
        "q_per_l": q_per_l,
        "blocks": blocks,
        "actions": actions,
    }


def _orbital_entries(counts: list[int]) -> list[dict[str, int]]:
    return [{"l": l_value, "zeta": zeta} for l_value, count in enumerate(counts) for zeta in range(count)]


def _file_record(role: str, path: Path) -> dict[str, str]:
    return {"role": role, "path": str(path), "sha256": _sha256_file(path)}


def _base_meta(
    species: str,
    counts: list[int],
    rcut: float,
    sigma: float | None,
    sigma_note: str,
    forms: list[str],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "forms": forms,
        "species": species,
        "lmax": len(counts) - 1,
        "zeta_counts": counts,
        "orbitals": _orbital_entries(counts),
        "rcut": float(rcut),
        "sigma": sigma,
        "sigma_note": sigma_note,
        "units": dict(UNITS),
        "radial_convention": dict(RADIAL_CONVENTION),
        "spherical_harmonics": dict(SPHERICAL_HARMONICS),
        "provenance": provenance,
    }


def _orb_provenance(
    source: str,
    orb_path: Path,
    parsed: dict[str, Any],
    cli_arguments: dict[str, Any],
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "source": source,
        "source_files": [_file_record("orb", orb_path)],
        "converter": CONVERTER_NAME,
        "converter_version": CONVERTER_VERSION,
        "timestamp_utc": _current_timestamp(),
        "parameters": {
            "energy_cutoff_ry_from_header": parsed["ecut"],
            "header_rcut": parsed["rcut"],
            "header_lmax": parsed["lmax"],
            "header_mesh": parsed["mesh"],
            "header_dr": parsed["dr"],
            "cli_arguments": cli_arguments,
        },
        "actions": list(parsed["actions"]),
        "source_version_recorded": False,
        "source_version_note": "source .orb file contains no version or generator identifier; recorded by converter",
        "radial_norm_check": parsed["norm_check"],
        "warnings": list(parsed["warnings"]),
    }
    if source == "csw-nao-develop":
        provenance["filename_hint"] = {
            "filename": orb_path.name,
            "authoritative": False,
            "note": "filename is a hint only; metadata comes from file contents and CLI parameters",
        }
    return provenance


def _radial_arrays(parsed: dict[str, Any]) -> dict[str, np.ndarray]:
    arrays = {RADIAL_GRID_ARRAY: parsed["r"]}
    for index, chi in enumerate(parsed["chi"]):
        arrays[f"{RADIAL_ARRAY_PREFIX}{index}"] = chi
    return arrays


def _param_sigma(parsed: dict[str, Any]) -> tuple[float | None, str]:
    sigma_source = parsed["sigma_source"]
    if sigma_source is None:
        return None, "source <Coefficient> header has no sigma attribute"
    if sigma_source == 0.0:
        return (
            None,
            "source <Coefficient> header records sigma=0.0 as an implementation placeholder "
            "(smoothing handled by reduced SBF basis); not treated as a physical width",
        )
    return float(sigma_source), "sigma value copied from source <Coefficient> header"


def _param_provenance(
    param_path: Path,
    parsed: dict[str, Any],
    canonical: dict[str, Any],
    ecut: float | None,
    cli_lmax: int | None,
    cli_arguments: dict[str, Any],
) -> dict[str, Any]:
    return {
        "source": "csw-nao-develop",
        "source_files": [_file_record("param", param_path)],
        "converter": CONVERTER_NAME,
        "converter_version": CONVERTER_VERSION,
        "timestamp_utc": _current_timestamp(),
        "parameters": {
            "param_header_rcut": parsed["rcut"],
            "param_header_sigma_source": parsed["sigma_source"],
            "ecut_from_cli": ecut,
            "lmax_from_cli": cli_lmax,
            "lmax_source": "cli" if cli_lmax is not None else "inferred_from_blocks",
            "lmax_note": (
                "lmax supplied via --lmax"
                if cli_lmax is not None
                else "source .param has no lmax table; lmax inferred from maximum l present in blocks"
            ),
            "cli_arguments": cli_arguments,
        },
        "actions": list(canonical["actions"]),
        "source_version_recorded": False,
        "source_version_note": "source .param file contains no version or generator identifier; recorded by converter",
        "basis_kind_note": "source persists raw SBF->AO coefficients; reduced coefficients are memory-only and not persisted",
        "filename_hint": {
            "filename": param_path.name,
            "authoritative": False,
            "note": "filename is a hint only; metadata comes from file contents and CLI parameters",
        },
        "warnings": [],
    }


def _sbf_ecut_note(ecut: float | None) -> str | None:
    if ecut is None:
        return "source .param has no ecut field and none was supplied via --ecut"
    return None


def _sbf_arrays(canonical: dict[str, Any]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    index = 0
    for l_value, count in enumerate(canonical["zeta_counts"]):
        for zeta in range(count):
            arrays[f"{SBF_ARRAY_PREFIX}{index}"] = canonical["blocks"][(l_value, zeta)]
            index += 1
    return arrays


def _convert_abacus(args: argparse.Namespace) -> dict[str, np.ndarray]:
    orb_path = Path(args.orb)
    parsed = _parse_orb(orb_path, args.species)
    provenance = _orb_provenance(
        "abacus-develop", orb_path, parsed, {"orb": str(orb_path), "species": args.species}
    )
    meta = _base_meta(
        parsed["species"],
        parsed["zeta_counts"],
        parsed["rcut"],
        None,
        "source .orb file does not record sigma",
        [FORM_RADIAL_GRID],
        provenance,
    )
    meta["radial_grid"] = {"dr": parsed["dr"], "n_points": parsed["n_points"], "includes_zero": True}
    arrays = _radial_arrays(parsed)
    write_basis(args.out, meta, arrays)
    return arrays


def _convert_csw_nao(args: argparse.Namespace) -> None:
    if args.orb is None and args.param is None:
        raise ValueError("csw-nao requires at least one of --orb or --param")
    orb_path = Path(args.orb) if args.orb is not None else None
    param_path = Path(args.param) if args.param is not None else None
    orb_parsed = _parse_orb(orb_path, args.species) if orb_path is not None else None
    param_parsed = _parse_param(param_path) if param_path is not None else None
    canonical = (
        _canonicalize_param_blocks(param_parsed["source_blocks"], args.lmax)
        if param_parsed is not None
        else None
    )
    _check_combined(orb_parsed, param_parsed, canonical)
    meta, arrays = _build_csw_meta_arrays(args, orb_path, param_path, orb_parsed, param_parsed, canonical)
    write_basis(args.out, meta, arrays)


def _check_combined(orb: dict[str, Any] | None, param: dict[str, Any] | None, canonical: dict[str, Any] | None) -> None:
    if orb is None or param is None or canonical is None:
        return
    if orb["species"] != param["species"]:
        raise ValueError(f"species mismatch between .orb ({orb['species']}) and .param ({param['species']})")
    tolerance = _RCUT_TOLERANCE * max(1.0, orb["rcut"])
    if abs(orb["rcut"] - param["rcut"]) > tolerance:
        raise ValueError(f"rcut mismatch between .orb ({orb['rcut']}) and .param ({param['rcut']})")
    if orb["zeta_counts"] != canonical["zeta_counts"]:
        raise ValueError(
            f"orbital counts mismatch between .orb {orb['zeta_counts']} and .param {canonical['zeta_counts']}"
        )


def _build_csw_meta_arrays(args, orb_path, param_path, orb, param, canonical):
    forms: list[str] = []
    if orb is not None:
        forms.append(FORM_RADIAL_GRID)
    if param is not None:
        forms.append(FORM_SBF_COEFF)
    species = orb["species"] if orb is not None else param["species"]
    rcut = orb["rcut"] if orb is not None else param["rcut"]
    counts = orb["zeta_counts"] if orb is not None else canonical["zeta_counts"]
    cli_arguments = {"ecut": args.ecut, "lmax": args.lmax, "species": args.species}
    provenance = _merge_provenance(args, orb_path, param_path, orb, param, canonical, cli_arguments)
    sigma, sigma_note = _param_sigma(param) if param is not None else (None, "source .orb file does not record sigma")
    meta = _base_meta(species, counts, rcut, sigma, sigma_note, forms, provenance)
    arrays: dict[str, np.ndarray] = {}
    if orb is not None:
        meta["radial_grid"] = {"dr": orb["dr"], "n_points": orb["n_points"], "includes_zero": True}
        arrays.update(_radial_arrays(orb))
    if param is not None:
        meta["sbf_basis"] = {
            "ecut": args.ecut,
            "ecut_note": _sbf_ecut_note(args.ecut),
            "q_per_l": canonical["q_per_l"],
        }
        meta["basis_kind"] = "raw"
        arrays.update(_sbf_arrays(canonical))
    return meta, arrays


def _merge_provenance(args, orb_path, param_path, orb, param, canonical, cli_arguments):
    parts: list[dict[str, Any]] = []
    if orb is not None:
        parts.append(_orb_provenance("csw-nao-develop", orb_path, orb, cli_arguments))
    if param is not None:
        parts.append(_param_provenance(param_path, param, canonical, args.ecut, args.lmax, cli_arguments))
    merged = dict(parts[0])
    merged["source_files"] = [entry for part in parts for entry in part["source_files"]]
    merged["parameters"] = {key: value for part in parts for key, value in part["parameters"].items()}
    merged["actions"] = [action for part in parts for action in part["actions"]]
    merged["warnings"] = [warning for part in parts for warning in part["warnings"]]
    basis_notes = [part["basis_kind_note"] for part in parts if "basis_kind_note" in part]
    if basis_notes:
        merged["basis_kind_note"] = basis_notes[0]
    if len(parts) > 1:
        merged["filename_hint"] = {
            "filenames": [entry["path"].rsplit("/", 1)[-1] for entry in merged["source_files"]],
            "authoritative": False,
            "note": "filenames are hints only; metadata comes from file contents and CLI parameters",
        }
    return merged


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="source", required=True)
    abacus = sub.add_parser("abacus", help="convert an ABACUS .orb file (radial_grid form)")
    abacus.add_argument("--orb", required=True)
    abacus.add_argument("--out", required=True)
    abacus.add_argument("--species", default=None)
    csw = sub.add_parser("csw-nao", help="convert csw-nao .orb and/or .param files")
    csw.add_argument("--orb", default=None)
    csw.add_argument("--param", default=None)
    csw.add_argument("--out", required=True)
    csw.add_argument("--ecut", type=float, default=None)
    csw.add_argument("--lmax", type=int, default=None)
    csw.add_argument("--species", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.source == "abacus":
        _convert_abacus(args)
    else:
        _convert_csw_nao(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
