"""AO basis 存储契约 API 自测（wave-23/B2，ADR-0068 D1/D2/D4/D6）。

被测：``python/adm/ao_basis.py`` —— 写出/加载/校验/指纹/forms 分派/读取侧无物理处理。
运行：PYTHONPATH=python:tests/python pytest tests/python/test_ao_basis_contract.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.ao_basis import (  # noqa: E402
    FORMAT,
    META_KEY,
    RADIAL_CONVENTION,
    SCHEMA_VERSION,
    SPHERICAL_HARMONICS,
    UNITS,
    BasisContractError,
    calc_content_sha256,
    load_basis,
    validate_basis,
    write_basis,
)


def _provenance() -> dict:
    return {
        "source": "unit-test",
        "source_files": [{"role": "orb", "path": "memory.orb", "sha256": "0" * 64}],
        "converter": "tests",
        "converter_version": "1",
        "timestamp_utc": "2026-12-20T00:00:00+00:00",
        "parameters": {},
        "actions": [],
    }


def _radial_meta(n_points: int = 5, dr: float = 0.1) -> dict:
    return {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "forms": ["radial_grid"],
        "species": "H",
        "lmax": 1,
        "zeta_counts": [1, 1],
        "orbitals": [{"l": 0, "zeta": 0}, {"l": 1, "zeta": 0}],
        "rcut": dr * (n_points - 1),
        "sigma": None,
        "sigma_note": "source does not record sigma",
        "units": dict(UNITS),
        "radial_convention": dict(RADIAL_CONVENTION),
        "spherical_harmonics": dict(SPHERICAL_HARMONICS),
        "radial_grid": {"dr": dr, "n_points": n_points, "includes_zero": True},
        "provenance": _provenance(),
    }


def _radial_arrays(n_points: int = 5, dr: float = 0.1) -> dict:
    return {
        "r": np.arange(n_points, dtype=np.float64) * dr,
        "radial_chi_0": np.linspace(0.2, 0.8, n_points),
        "radial_chi_1": np.linspace(0.1, 0.4, n_points),
    }


def _sbf_meta(ecut: float | None = 100.0) -> dict:
    return {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "forms": ["sbf_coeff"],
        "species": "H",
        "lmax": 1,
        "zeta_counts": [1, 1],
        "orbitals": [{"l": 0, "zeta": 0}, {"l": 1, "zeta": 0}],
        "rcut": 8.0,
        "sigma": None,
        "sigma_note": "source does not record sigma",
        "units": dict(UNITS),
        "radial_convention": dict(RADIAL_CONVENTION),
        "spherical_harmonics": dict(SPHERICAL_HARMONICS),
        "sbf_basis": {
            "ecut": ecut,
            "ecut_note": None if ecut is not None else "not supplied",
            "q_per_l": [2, 3],
        },
        "basis_kind": "raw",
        "provenance": _provenance(),
    }


def _sbf_arrays() -> dict:
    return {
        "sbf_coeff_0": np.array([0.1, -0.2]),
        "sbf_coeff_1": np.array([0.3, 0.4, -0.5]),
    }


def _both_meta() -> dict:
    meta = _radial_meta()
    meta["forms"] = ["radial_grid", "sbf_coeff"]
    meta["rcut"] = 0.4
    meta["sbf_basis"] = {"ecut": None, "ecut_note": "source .param has no ecut", "q_per_l": [2, 3]}
    meta["basis_kind"] = "raw"
    return meta


def _both_arrays() -> dict:
    arrays = _radial_arrays()
    arrays.update(_sbf_arrays())
    return arrays


def _save_raw(path: Path, meta: dict, arrays: dict) -> None:
    payload = {name: np.asarray(value) for name, value in arrays.items()}
    payload[META_KEY] = np.array(json.dumps(meta), dtype=np.str_)
    np.savez(path, **payload)


def test_roundtrip_radial_grid_single_form(tmp_path):
    target = tmp_path / "radial.npz"
    meta, arrays = _radial_meta(), _radial_arrays()
    written = write_basis(target, meta, arrays)
    loaded = load_basis(target)
    assert loaded.meta["forms"] == ["radial_grid"]
    assert "sbf_basis" not in loaded.meta
    assert loaded.meta["content_sha256"] == written.meta["content_sha256"]
    assert loaded.meta == written.meta
    assert set(loaded.arrays) == set(arrays)
    for name, values in arrays.items():
        assert np.array_equal(loaded.arrays[name], np.asarray(values, dtype=np.float64))


def test_roundtrip_sbf_coeff_single_form(tmp_path):
    target = tmp_path / "sbf.npz"
    write_basis(target, _sbf_meta(), _sbf_arrays())
    loaded = load_basis(target)
    assert loaded.meta["forms"] == ["sbf_coeff"]
    assert loaded.meta["basis_kind"] == "raw"
    assert "radial_grid" not in loaded.meta
    assert "r" not in loaded.arrays
    assert np.array_equal(loaded.arrays["sbf_coeff_1"], _sbf_arrays()["sbf_coeff_1"])


def test_roundtrip_both_forms(tmp_path):
    target = tmp_path / "both.npz"
    write_basis(target, _both_meta(), _both_arrays())
    loaded = load_basis(target)
    assert loaded.meta["forms"] == ["radial_grid", "sbf_coeff"]
    assert "r" in loaded.arrays and "sbf_coeff_0" in loaded.arrays
    assert loaded.arrays["radial_chi_0"].shape == loaded.arrays["r"].shape


def test_unknown_schema_version_is_explicit_error(tmp_path):
    target = tmp_path / "future.npz"
    meta = _radial_meta()
    arrays = _radial_arrays()
    meta["schema_version"] = SCHEMA_VERSION + 1
    meta["content_sha256"] = calc_content_sha256(meta, arrays)
    _save_raw(target, meta, arrays)
    with pytest.raises(BasisContractError, match="schema_version"):
        load_basis(target)


def test_missing_required_field_is_explicit_error(tmp_path):
    target = tmp_path / "missing.npz"
    meta = _radial_meta()
    arrays = _radial_arrays()
    del meta["provenance"]
    meta["content_sha256"] = calc_content_sha256(meta, arrays)
    _save_raw(target, meta, arrays)
    with pytest.raises(BasisContractError, match="provenance"):
        load_basis(target)


def test_fingerprint_tamper_on_array_is_rejected(tmp_path):
    target = tmp_path / "tampered_array.npz"
    meta = _radial_meta()
    arrays = _radial_arrays()
    write_basis(target, meta, arrays)
    tampered = {name: np.array(value, copy=True) for name, value in arrays.items()}
    tampered["radial_chi_0"][0] += 0.5
    stored_meta = dict(meta)
    stored_meta["content_sha256"] = calc_content_sha256(meta, arrays)
    _save_raw(target, stored_meta, tampered)
    with pytest.raises(BasisContractError, match="content_sha256 mismatch"):
        load_basis(target)


def test_fingerprint_tamper_on_meta_is_rejected(tmp_path):
    target = tmp_path / "tampered_meta.npz"
    meta = _radial_meta()
    arrays = _radial_arrays()
    write_basis(target, meta, arrays)
    stored_meta = dict(meta)
    stored_meta["content_sha256"] = calc_content_sha256(meta, arrays)
    stored_meta["rcut"] = 9.0
    _save_raw(target, stored_meta, arrays)
    with pytest.raises(BasisContractError, match="content_sha256 mismatch"):
        load_basis(target)


def test_forms_dispatch_requires_declared_form_data():
    meta = _radial_meta()
    meta["forms"] = ["radial_grid", "sbf_coeff"]
    with pytest.raises(BasisContractError, match="sbf_basis"):
        validate_basis({**meta, "content_sha256": "0" * 64}, _radial_arrays())
    meta_sbf = _sbf_meta()
    arrays = {"sbf_coeff_0": np.array([0.1, 0.2])}
    with pytest.raises(BasisContractError, match="missing orbital array"):
        validate_basis({**meta_sbf, "content_sha256": "0" * 64}, arrays)


def test_unknown_form_is_rejected(tmp_path):
    meta = _radial_meta()
    meta["forms"] = ["radial_grid", "mystery"]
    with pytest.raises(BasisContractError, match="unknown forms"):
        write_basis(tmp_path / "bad.npz", meta, _radial_arrays())


def test_orbital_order_and_zeta_counts_are_validated(tmp_path):
    meta = _radial_meta()
    meta["orbitals"] = [{"l": 1, "zeta": 0}, {"l": 0, "zeta": 0}]
    with pytest.raises(BasisContractError, match="meta.orbitals"):
        write_basis(tmp_path / "bad.npz", meta, _radial_arrays())


def test_sigma_null_requires_note_but_zero_is_accepted(tmp_path):
    meta = _radial_meta()
    del meta["sigma_note"]
    with pytest.raises(BasisContractError, match="sigma_note"):
        write_basis(tmp_path / "bad.npz", meta, _radial_arrays())
    meta["sigma"] = 0.0
    write_basis(tmp_path / "zero.npz", meta, _radial_arrays())
    assert load_basis(tmp_path / "zero.npz").meta["sigma"] == 0.0


def test_load_does_not_apply_physics_to_even_grid(tmp_path):
    target = tmp_path / "even.npz"
    meta = _radial_meta(n_points=4, dr=0.1)
    arrays = {
        "r": np.arange(4, dtype=np.float64) * 0.1,
        "radial_chi_0": np.array([0.3, 0.2, 0.1, 0.05]),
        "radial_chi_1": np.array([0.0, 0.1, 0.2, 0.3]),
    }
    write_basis(target, meta, arrays)
    loaded = load_basis(target)
    assert loaded.arrays["r"].size == 4
    assert loaded.arrays["radial_chi_0"].size == 4
    assert np.array_equal(loaded.arrays["radial_chi_0"], arrays["radial_chi_0"])


def test_reserved_meta_array_name_is_rejected(tmp_path):
    arrays = _radial_arrays()
    arrays["meta"] = np.array([1.0])
    with pytest.raises(BasisContractError, match="reserved name"):
        write_basis(tmp_path / "bad.npz", _radial_meta(), arrays)


def test_write_recomputes_stale_fingerprint(tmp_path):
    meta = _radial_meta()
    meta["content_sha256"] = "0" * 64
    target = tmp_path / "recomputed.npz"
    written = write_basis(target, meta, _radial_arrays())
    assert written.meta["content_sha256"] != "0" * 64
    assert load_basis(target).meta["content_sha256"] == written.meta["content_sha256"]
