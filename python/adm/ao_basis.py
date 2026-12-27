"""AO basis 存储契约（单文件 npz + 内嵌 JSON 元数据；ADR-0068）。

读取侧只做契约校验与按 ``meta.forms`` 分派，不做任何物理处理（不重整归一化、不改单位、
不插值、不补点）。外部脏格式（ABACUS ``.orb`` / csw-nao ``*.orb``+``*.param``）只经
``tools/convert_ao_basis.py`` 转换，本模块不读外部格式。

文件布局（ADR-0068 D1/D2）：
- 固定数组名 ``meta`` 存 JSON 元数据字符串；其余数组为数值数据。
- 两条数值形态由 ``meta.forms`` 声明，可单可双（禁假定同时存在）：
  * ``radial_grid``：径向网格数组 ``r`` + 每条轨道 ``radial_chi_<index>``；
  * ``sbf_coeff``：每条轨道 ``sbf_coeff_<index>``（配 ``sbf_basis`` 与 ``basis_kind``）。
- ``index`` 为 ``meta.orbitals`` 列表下标；每条轨道（species, l, 0 基 zeta）独立一数组，
  存储结构不假设任何子空间嵌套或冻结（D3）。

内容指纹 ``content_sha256`` 对规范化 meta（去掉指纹字段本身）+ 排序后的全部数组求
sha256；不含任何原子位置相关量。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "adm-ao-basis"
SCHEMA_VERSION = 1
FORM_RADIAL_GRID = "radial_grid"
FORM_SBF_COEFF = "sbf_coeff"
KNOWN_FORMS = (FORM_RADIAL_GRID, FORM_SBF_COEFF)
META_KEY = "meta"
FINGERPRINT_KEY = "content_sha256"
RADIAL_GRID_ARRAY = "r"
RADIAL_ARRAY_PREFIX = "radial_chi_"
SBF_ARRAY_PREFIX = "sbf_coeff_"

UNITS = {"length": "bohr", "energy": "rydberg"}
RADIAL_CONVENTION = {
    "stored_function": "psi_r",
    "normalization": "integral_r2_psi_squared_dr_equals_1",
}
SPHERICAL_HARMONICS = {
    "basis": "real_spherical_harmonics",
    "condon_shortley": False,
    "m_order": "ascending_minus_l_to_plus_l",
}
BASIS_KINDS = ("raw", "reduced")

_FINGERPRINT_DOMAIN = b"adm-ao-basis-fingerprint-v1\0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROVENANCE_REQUIRED = (
    "source",
    "source_files",
    "converter",
    "converter_version",
    "timestamp_utc",
    "parameters",
    "actions",
)


class BasisContractError(ValueError):
    """AO basis 存储契约违规（未知主版本 / 必填字段缺失 / 指纹不符等；无绕过开关）。"""


@dataclass(frozen=True)
class AtomicOrbitalBasis:
    """AO basis 契约的纯数据视图：元数据 dict + 数值数组 dict（零领域方法）。"""

    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]


def _raise_error(message: str) -> None:
    raise BasisContractError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def _canonical_array_bytes(array: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
    """规范化数组：C 连续、小端字节序；返回 (dtype.str, shape, bytes)。"""
    data = np.ascontiguousarray(np.asarray(array))
    if not np.issubdtype(data.dtype, np.number) or np.issubdtype(data.dtype, np.complexfloating):
        _raise_error(f"array dtype must be real numeric, got {data.dtype}")
    little = data.astype(data.dtype.newbyteorder("<"), copy=False)
    return str(little.dtype.str), tuple(int(size) for size in little.shape), little.tobytes(order="C")


def _canonical_meta_bytes(meta: dict[str, Any]) -> bytes:
    payload = {key: value for key, value in meta.items() if key != FINGERPRINT_KEY}
    try:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        _raise_error(f"meta is not canonical JSON: {error}")
    return text.encode("utf-8")


def calc_content_sha256(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> str:
    """计算位置无关内容指纹（对去指纹 meta 的规范化 JSON + 排序数组逐字节哈希）。"""
    hasher = hashlib.sha256()
    hasher.update(_FINGERPRINT_DOMAIN)
    hasher.update(_canonical_meta_bytes(meta))
    for name in sorted(arrays):
        dtype_str, shape, payload = _canonical_array_bytes(arrays[name])
        header = f"{name}\0{dtype_str}\0{shape}\0{len(payload)}\0".encode("utf-8")
        hasher.update(header)
        hasher.update(payload)
    return hasher.hexdigest()


def _validate_header(meta: dict[str, Any]) -> None:
    if not isinstance(meta, dict):
        _raise_error("meta must be a JSON object")
    if meta.get("format") != FORMAT:
        _raise_error(f"unsupported format: {meta.get('format')!r} (expected {FORMAT!r})")
    version = meta.get("schema_version")
    if not _is_int(version) or version != SCHEMA_VERSION:
        _raise_error(f"unknown schema_version: {version!r} (supported: {SCHEMA_VERSION})")


def _validate_forms(meta: dict[str, Any]) -> list[str]:
    forms = meta.get("forms")
    if not isinstance(forms, list) or not forms:
        _raise_error("meta.forms must be a non-empty list")
    if len(set(forms)) != len(forms):
        _raise_error(f"meta.forms contains duplicates: {forms!r}")
    unknown = [form for form in forms if form not in KNOWN_FORMS]
    if unknown:
        _raise_error(f"unknown forms: {unknown!r} (known: {list(KNOWN_FORMS)!r})")
    return forms


def _validate_conventions(meta: dict[str, Any]) -> None:
    if meta.get("units") != UNITS:
        _raise_error(f"meta.units must be {UNITS!r}, got {meta.get('units')!r}")
    if meta.get("radial_convention") != RADIAL_CONVENTION:
        _raise_error(f"meta.radial_convention must be {RADIAL_CONVENTION!r}")
    if meta.get("spherical_harmonics") != SPHERICAL_HARMONICS:
        _raise_error(f"meta.spherical_harmonics must be {SPHERICAL_HARMONICS!r}")


def _validate_orbitals(meta: dict[str, Any]) -> list[dict[str, Any]]:
    species = meta.get("species")
    if not isinstance(species, str) or not species.strip():
        _raise_error("meta.species must be a non-empty string")
    lmax = meta.get("lmax")
    if not _is_int(lmax) or lmax < 0:
        _raise_error(f"meta.lmax must be a non-negative integer, got {lmax!r}")
    counts = meta.get("zeta_counts")
    if not isinstance(counts, list) or len(counts) != lmax + 1:
        _raise_error(f"meta.zeta_counts must be a list of length lmax+1={lmax + 1}")
    if any(not _is_int(count) or count < 0 for count in counts) or sum(counts) < 1:
        _raise_error("meta.zeta_counts entries must be non-negative integers with a positive sum")
    orbitals = meta.get("orbitals")
    expected = [{"l": l, "zeta": zeta} for l, count in enumerate(counts) for zeta in range(count)]
    if orbitals != expected:
        _raise_error("meta.orbitals must match zeta_counts ordered by ascending (l, zeta)")
    rcut = meta.get("rcut")
    if not _is_real(rcut) or float(rcut) <= 0.0:
        _raise_error(f"meta.rcut must be a finite positive number, got {rcut!r}")
    return orbitals


def _validate_sigma(meta: dict[str, Any]) -> None:
    if "sigma" not in meta:
        _raise_error("missing required field: meta.sigma")
    sigma = meta["sigma"]
    if sigma is None:
        note = meta.get("sigma_note")
        if not isinstance(note, str) or not note.strip():
            _raise_error("meta.sigma is null, so meta.sigma_note must explain why")
        return
    if not _is_real(sigma) or float(sigma) < 0.0:
        _raise_error(f"meta.sigma must be null or a finite non-negative number, got {sigma!r}")


def _validate_provenance(meta: dict[str, Any]) -> None:
    provenance = meta.get("provenance")
    if not isinstance(provenance, dict):
        _raise_error("missing required field: meta.provenance")
    missing = [key for key in _PROVENANCE_REQUIRED if key not in provenance]
    if missing:
        _raise_error(f"meta.provenance missing required fields: {missing}")
    for key in ("source", "converter", "converter_version", "timestamp_utc"):
        if not isinstance(provenance[key], str) or not provenance[key].strip():
            _raise_error(f"meta.provenance.{key} must be a non-empty string")
    if not isinstance(provenance["parameters"], dict):
        _raise_error("meta.provenance.parameters must be an object")
    if not isinstance(provenance["actions"], list):
        _raise_error("meta.provenance.actions must be a list")
    files = provenance["source_files"]
    if not isinstance(files, list) or not files:
        _raise_error("meta.provenance.source_files must be a non-empty list")
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            _raise_error("meta.provenance.source_files entries need a string path")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            _raise_error("meta.provenance.source_files entries need a 64-hex sha256")


def _validate_radial_grid(
    meta: dict[str, Any], arrays: dict[str, np.ndarray], orbitals: list[dict[str, Any]]
) -> None:
    grid = meta.get("radial_grid")
    if not isinstance(grid, dict):
        _raise_error("form radial_grid requires meta.radial_grid")
    dr = grid.get("dr")
    n_points = grid.get("n_points")
    if not _is_real(dr) or float(dr) <= 0.0:
        _raise_error(f"meta.radial_grid.dr must be finite positive, got {dr!r}")
    if not _is_int(n_points) or n_points < 1:
        _raise_error(f"meta.radial_grid.n_points must be a positive integer, got {n_points!r}")
    if not isinstance(grid.get("includes_zero"), bool):
        _raise_error("meta.radial_grid.includes_zero must be a boolean")
    if RADIAL_GRID_ARRAY not in arrays:
        _raise_error(f"form radial_grid requires array {RADIAL_GRID_ARRAY!r}")
    r = arrays[RADIAL_GRID_ARRAY]
    if r.ndim != 1 or r.size != n_points:
        _raise_error(f"array {RADIAL_GRID_ARRAY!r} must be 1-D of length {n_points}")
    offset = 0.0 if grid["includes_zero"] else float(dr)
    expected = offset + float(dr) * np.arange(n_points, dtype=np.float64)
    if not np.allclose(r, expected, rtol=0.0, atol=1e-10 * max(1.0, float(expected[-1]))):
        _raise_error("array 'r' does not follow r_i = i*dr (with optional zero start)")
    _validate_per_orbital_arrays(arrays, orbitals, RADIAL_ARRAY_PREFIX, lambda l: n_points)


def _validate_sbf_basis(
    meta: dict[str, Any], arrays: dict[str, np.ndarray], orbitals: list[dict[str, Any]]
) -> None:
    basis = meta.get("sbf_basis")
    if not isinstance(basis, dict):
        _raise_error("form sbf_coeff requires meta.sbf_basis")
    ecut = basis.get("ecut")
    if ecut is None:
        note = basis.get("ecut_note")
        if not isinstance(note, str) or not note.strip():
            _raise_error("meta.sbf_basis.ecut is null, so meta.sbf_basis.ecut_note must explain why")
    elif not _is_real(ecut) or float(ecut) <= 0.0:
        _raise_error(f"meta.sbf_basis.ecut must be null or finite positive, got {ecut!r}")
    lmax = meta["lmax"]
    q_per_l = basis.get("q_per_l")
    if not isinstance(q_per_l, list) or len(q_per_l) != lmax + 1:
        _raise_error(f"meta.sbf_basis.q_per_l must be a list of length lmax+1={lmax + 1}")
    if any(not _is_int(count) or count < 0 for count in q_per_l):
        _raise_error("meta.sbf_basis.q_per_l entries must be non-negative integers")
    kind = meta.get("basis_kind")
    if kind not in BASIS_KINDS:
        _raise_error(f"meta.basis_kind must be one of {list(BASIS_KINDS)!r}, got {kind!r}")
    _validate_per_orbital_arrays(arrays, orbitals, SBF_ARRAY_PREFIX, lambda l: q_per_l[l])


def _validate_per_orbital_arrays(
    arrays: dict[str, np.ndarray],
    orbitals: list[dict[str, Any]],
    prefix: str,
    expected_length: Any,
) -> None:
    for index, orbital in enumerate(orbitals):
        name = f"{prefix}{index}"
        if name not in arrays:
            _raise_error(f"missing orbital array {name!r}")
        values = arrays[name]
        length = expected_length(orbital["l"])
        if values.ndim != 1 or values.size != length:
            _raise_error(f"array {name!r} must be 1-D of length {length}")
        if not np.all(np.isfinite(values)):
            _raise_error(f"array {name!r} contains non-finite values")


def _validate_forms_data(
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
    forms: list[str],
    orbitals: list[dict[str, Any]],
) -> None:
    if META_KEY in arrays:
        _raise_error(f"arrays must not use reserved name {META_KEY!r}")
    if FORM_RADIAL_GRID in forms:
        _validate_radial_grid(meta, arrays, orbitals)
    if FORM_SBF_COEFF in forms:
        _validate_sbf_basis(meta, arrays, orbitals)


def validate_basis(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """按 ADR-0068 校验 meta + arrays；任何违规抛 BasisContractError（无绕过开关）。"""
    _validate_header(meta)
    forms = _validate_forms(meta)
    _validate_conventions(meta)
    orbitals = _validate_orbitals(meta)
    _validate_sigma(meta)
    _validate_provenance(meta)
    if not isinstance(arrays, dict):
        _raise_error("arrays must be a dict of numpy arrays")
    _validate_forms_data(meta, arrays, forms, orbitals)
    recorded = meta.get(FINGERPRINT_KEY)
    if not isinstance(recorded, str) or not _SHA256_RE.match(recorded):
        _raise_error(f"missing or malformed {FINGERPRINT_KEY}")
    computed = calc_content_sha256(meta, arrays)
    if recorded != computed:
        _raise_error(f"{FINGERPRINT_KEY} mismatch: recorded {recorded}, computed {computed}")


def _normalize_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not isinstance(arrays, dict):
        _raise_error("arrays must be a dict of numpy arrays")
    normalized: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        if not isinstance(name, str) or not name:
            _raise_error("array names must be non-empty strings")
        data = np.asarray(value)
        if np.issubdtype(data.dtype, np.complexfloating):
            _raise_error(f"array {name!r} must be real-valued")
        normalized[name] = np.ascontiguousarray(data, dtype=np.float64)
    return normalized


def write_basis(path: str | Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> AtomicOrbitalBasis:
    """规范化序列化并写出单个 ``.npz``；计算并写入内容指纹后校验，再落盘。"""
    normalized = _normalize_arrays(arrays)
    payload = dict(meta)
    payload.pop(FINGERPRINT_KEY, None)
    payload[FINGERPRINT_KEY] = calc_content_sha256(payload, normalized)
    validate_basis(payload, normalized)
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)
    np.savez(
        Path(path),
        **{name: normalized[name] for name in sorted(normalized)},
        **{META_KEY: np.array(text, dtype=np.str_)},
    )
    return AtomicOrbitalBasis(meta=payload, arrays=normalized)


def _decode_meta(payload: np.ndarray) -> str:
    value = payload.item() if payload.ndim == 0 else payload.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    _raise_error("embedded metadata array 'meta' must hold a JSON string")


def load_basis(path: str | Path) -> AtomicOrbitalBasis:
    """加载单个 ``.npz`` 并校验契约（schema 主版本 / 必填字段 / 内容指纹）。"""
    with np.load(Path(path), allow_pickle=False) as archive:
        if META_KEY not in archive.files:
            _raise_error(f"{Path(path)}: missing embedded metadata array {META_KEY!r}")
        text = _decode_meta(archive[META_KEY])
        meta = json.loads(text)
        arrays = {
            name: np.array(archive[name], copy=True)
            for name in archive.files
            if name != META_KEY
        }
    validate_basis(meta, arrays)
    return AtomicOrbitalBasis(meta=meta, arrays=arrays)


__all__ = [
    "FORMAT",
    "SCHEMA_VERSION",
    "FORM_RADIAL_GRID",
    "FORM_SBF_COEFF",
    "KNOWN_FORMS",
    "META_KEY",
    "FINGERPRINT_KEY",
    "RADIAL_GRID_ARRAY",
    "RADIAL_ARRAY_PREFIX",
    "SBF_ARRAY_PREFIX",
    "UNITS",
    "RADIAL_CONVENTION",
    "SPHERICAL_HARMONICS",
    "BASIS_KINDS",
    "BasisContractError",
    "AtomicOrbitalBasis",
    "calc_content_sha256",
    "validate_basis",
    "write_basis",
    "load_basis",
]
