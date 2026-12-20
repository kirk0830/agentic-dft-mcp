"""AO basis 双源转换脚本自测（wave-23/B2，ADR-0068 D5）。

被测：``tools/convert_ao_basis.py`` —— 真实样本（ABACUS ``.orb``、csw-nao ``.orb``+``.param``）
+ I7a/I7b 坑用例（多余块 / 偶数 Mesh / rcut≠网格 / 单复数键名 / σ 缺失 / 无版本 / 文件名非权威）。
外部仓库只读；样本不存在时相关用例 skip。
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.ao_basis import load_basis  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "convert_ao_basis.py"
HOME = Path.home()
ABACUS_ORB_DIR = HOME / "deepmodeling" / "abacus-develop" / "tests" / "PP_ORB"
ABACUS_SIMPLE = ABACUS_ORB_DIR / "H_gga_8au_60Ry_2s1p.orb"
ABACUS_EXTRA = ABACUS_ORB_DIR / "H_gga_8au_100Ry_1s.orb"
CSW_TESTFILES = HOME / "deepmodeling" / "csw-nao-develop" / "SIAB" / "spillage" / "testfiles"
CSW_SI_ORB = (
    HOME
    / "deepmodeling"
    / "csw-nao-develop"
    / "tests"
    / "integrated"
    / "Si_7au_jy"
    / "primitive_jy"
    / "Si_gga_7au_40Ry_13s12p12d.orb"
)
CSW_IN_ORB = CSW_TESTFILES / "In_gga_10au_100Ry_3s3p3d2f.orb"
CSW_PARAM = CSW_TESTFILES / "ORBITAL_RESULTS.txt"


def _run_convert(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _actions(meta: dict) -> list[str]:
    return [entry["action"] for entry in meta["provenance"]["actions"]]


def _synthetic_orb_text(mesh: int, dr: float, rcut: float, values: list[float]) -> str:
    lines = [
        "-" * 75,
        "Element                     H",
        "Energy Cutoff(Ry)           60",
        f"Radius Cutoff(a.u.)         {rcut}",
        "Lmax                        0",
        "Number of Sorbital-->       1",
        "-" * 75,
        "SUMMARY  END",
        "",
        f"Mesh                        {mesh}",
        f"dr                          {dr}",
        "Type   L   N",
        "0 0 0",
        " ".join(str(value) for value in values),
    ]
    return "\n".join(lines) + "\n"


def _synthetic_param_text(include_sigma: bool, sigma: float = 0.0) -> str:
    sigma_attr = f' sigma="{sigma}"' if include_sigma else ""
    return (
        f'<Coefficient rcut="2.0"{sigma_attr} element="H">\n'
        "  1 Total number of radial orbitals.\n"
        "  Type   L   Zeta-Orbital\n"
        "  H 0 0\n"
        "  0.1\n"
        "  0.2\n"
        "</Coefficient>\n"
    )


def _mutate_real_orb(tmp_path: Path, source: Path, replacements: list[tuple[str, str]]) -> Path:
    text = source.read_text(encoding="utf-8")
    for pattern, replacement in replacements:
        mutated, count = re.subn(pattern, replacement, text)
        assert count == 1, f"anchor {pattern!r} occurred {count} times"
        text = mutated
    target = tmp_path / "mutated.orb"
    target.write_text(text, encoding="utf-8")
    return target


@pytest.mark.skipif(not ABACUS_SIMPLE.is_file(), reason="ABACUS .orb sample not available")
def test_abacus_real_orb_radial_grid(tmp_path):
    target = tmp_path / "h.npz"
    _run_convert(["abacus", "--orb", str(ABACUS_SIMPLE), "--out", str(target)])
    basis = load_basis(target)
    meta = basis.meta
    assert meta["forms"] == ["radial_grid"]
    assert meta["species"] == "H"
    assert meta["lmax"] == 1 and meta["zeta_counts"] == [2, 1]
    assert meta["rcut"] == pytest.approx(8.0)
    assert meta["radial_grid"] == {"dr": pytest.approx(0.01), "n_points": 801, "includes_zero": True}
    assert meta["sigma"] is None and "does not record sigma" in meta["sigma_note"]
    assert basis.arrays["r"].shape == (801,)
    assert basis.arrays["radial_chi_0"][0] == pytest.approx(1.837183001954)
    provenance = meta["provenance"]
    assert provenance["source"] == "abacus-develop"
    assert provenance["source_version_recorded"] is False
    assert provenance["source_files"][0]["sha256"] == hashlib.sha256(ABACUS_SIMPLE.read_bytes()).hexdigest()
    assert provenance["converter_version"]


@pytest.mark.skipif(not ABACUS_EXTRA.is_file(), reason="ABACUS .orb sample not available")
def test_abacus_extra_blocks_are_ignored_and_recorded(tmp_path):
    target = tmp_path / "h_extra.npz"
    _run_convert(["abacus", "--orb", str(ABACUS_EXTRA), "--out", str(target)])
    meta = load_basis(target).meta
    assert meta["lmax"] == 0 and meta["zeta_counts"] == [1]
    assert "radial_chi_1" not in load_basis(target).arrays
    actions = meta["provenance"]["actions"]
    ignored = [entry for entry in actions if entry["action"] == "extra_blocks_ignored"]
    assert ignored and ignored[0]["detail"]["ignored_keys"] == [[0, 1], [1, 0]]


@pytest.mark.skipif(not CSW_SI_ORB.is_file(), reason="csw-nao Si .orb sample not available")
def test_csw_nao_si_orb_radial_grid(tmp_path):
    target = tmp_path / "si.npz"
    _run_convert(["csw-nao", "--orb", str(CSW_SI_ORB), "--out", str(target)])
    basis = load_basis(target)
    meta = basis.meta
    assert meta["forms"] == ["radial_grid"]
    assert meta["species"] == "Si"
    assert meta["zeta_counts"] == [13, 12, 12]
    assert meta["rcut"] == pytest.approx(7.0)
    assert meta["radial_grid"]["n_points"] == 701
    assert basis.arrays["r"][-1] == pytest.approx(7.0)
    assert meta["provenance"]["filename_hint"]["authoritative"] is False


@pytest.mark.skipif(
    not (CSW_IN_ORB.is_file() and CSW_PARAM.is_file()), reason="csw-nao In samples not available"
)
def test_csw_nao_orb_and_param_combined_forms(tmp_path):
    target = tmp_path / "in_both.npz"
    _run_convert(
        [
            "csw-nao",
            "--orb",
            str(CSW_IN_ORB),
            "--param",
            str(CSW_PARAM),
            "--ecut",
            "100",
            "--out",
            str(target),
        ]
    )
    basis = load_basis(target)
    meta = basis.meta
    assert meta["forms"] == ["radial_grid", "sbf_coeff"]
    assert meta["species"] == "In"
    assert meta["zeta_counts"] == [3, 3, 3, 2]
    assert meta["basis_kind"] == "raw"
    assert meta["sbf_basis"]["ecut"] == pytest.approx(100.0)
    assert meta["sbf_basis"]["q_per_l"] == [31, 31, 31, 31]
    assert basis.arrays["sbf_coeff_0"][0] == pytest.approx(0.09775364133148)
    assert "zeta_index_reassigned" in _actions(meta)
    assert meta["sigma"] == pytest.approx(0.1)
    assert {entry["role"] for entry in meta["provenance"]["source_files"]} == {"orb", "param"}


@pytest.mark.skipif(not CSW_PARAM.is_file(), reason="csw-nao .param sample not available")
def test_csw_nao_param_only_ecut_null_and_lmax_inferred(tmp_path):
    target = tmp_path / "in_param.npz"
    _run_convert(["csw-nao", "--param", str(CSW_PARAM), "--out", str(target)])
    basis = load_basis(target)
    meta = basis.meta
    assert meta["forms"] == ["sbf_coeff"]
    assert "r" not in basis.arrays and "radial_grid" not in meta
    assert meta["lmax"] == 3
    assert meta["sbf_basis"]["ecut"] is None
    assert "no ecut" in meta["sbf_basis"]["ecut_note"]
    assert "lmax_inferred_from_blocks" in _actions(meta)


def test_even_mesh_pads_one_zero_point_and_records_action(tmp_path):
    orb = tmp_path / "even.orb"
    orb.write_text(_synthetic_orb_text(4, 0.5, 1.5, [1.0, 0.8, 0.4, 0.1]), encoding="utf-8")
    target = tmp_path / "even.npz"
    _run_convert(["abacus", "--orb", str(orb), "--out", str(target)])
    basis = load_basis(target)
    assert basis.meta["radial_grid"]["n_points"] == 5
    assert basis.arrays["r"].size == 5
    assert basis.arrays["radial_chi_0"][-1] == 0.0
    action = [e for e in basis.meta["provenance"]["actions"] if e["action"] == "pad_even_mesh_append_zero"]
    assert action and action[0]["detail"]["original_n_points"] == 4


@pytest.mark.skipif(not ABACUS_SIMPLE.is_file(), reason="ABACUS .orb sample not available")
def test_rcut_grid_mismatch_is_explicitly_recorded(tmp_path):
    orb = _mutate_real_orb(
        tmp_path, ABACUS_SIMPLE, [(r"Radius Cutoff\(a\.u\.\)\s+8\b", "Radius Cutoff(a.u.)         8.5")]
    )
    target = tmp_path / "mismatch.npz"
    _run_convert(["abacus", "--orb", str(orb), "--out", str(target)])
    meta = load_basis(target).meta
    assert meta["rcut"] == pytest.approx(8.5)
    action = [e for e in meta["provenance"]["actions"] if e["action"] == "rcut_grid_mismatch"]
    assert action and action[0]["detail"]["grid_rcut"] == pytest.approx(8.0)


@pytest.mark.skipif(not ABACUS_SIMPLE.is_file(), reason="ABACUS .orb sample not available")
def test_plural_orbital_key_variant_parses_same(tmp_path):
    orb = _mutate_real_orb(
        tmp_path,
        ABACUS_SIMPLE,
        [(r"Number of Sorbital-->", "Number of Sorbitals-->"), (r"Number of Porbital-->", "Number of Porbitals-->")],
    )
    target = tmp_path / "plural.npz"
    _run_convert(["abacus", "--orb", str(orb), "--out", str(target)])
    meta = load_basis(target).meta
    assert meta["zeta_counts"] == [2, 1]


@pytest.mark.skipif(not CSW_SI_ORB.is_file(), reason="csw-nao Si .orb sample not available")
def test_filename_is_not_authoritative_metadata(tmp_path):
    disguised = tmp_path / "Bogus_999au_999Ry_99s99p.orb"
    disguised.write_text(CSW_SI_ORB.read_text(encoding="utf-8"), encoding="utf-8")
    target = tmp_path / "disguised.npz"
    _run_convert(["csw-nao", "--orb", str(disguised), "--out", str(target)])
    meta = load_basis(target).meta
    assert meta["species"] == "Si"
    assert meta["rcut"] == pytest.approx(7.0)
    assert meta["zeta_counts"] == [13, 12, 12]
    assert meta["provenance"]["filename_hint"]["authoritative"] is False


def test_param_sigma_placeholder_and_missing_sigma_become_null_with_note(tmp_path):
    zero_param = tmp_path / "zero.param"
    zero_param.write_text(_synthetic_param_text(include_sigma=True, sigma=0.0), encoding="utf-8")
    zero_out = tmp_path / "zero.npz"
    _run_convert(["csw-nao", "--param", str(zero_param), "--out", str(zero_out)])
    zero_meta = load_basis(zero_out).meta
    assert zero_meta["sigma"] is None and "placeholder" in zero_meta["sigma_note"]
    missing_param = tmp_path / "missing.param"
    missing_param.write_text(_synthetic_param_text(include_sigma=False), encoding="utf-8")
    missing_out = tmp_path / "missing.npz"
    _run_convert(["csw-nao", "--param", str(missing_param), "--out", str(missing_out)])
    missing_meta = load_basis(missing_out).meta
    assert missing_meta["sigma"] is None and "no sigma attribute" in missing_meta["sigma_note"]
