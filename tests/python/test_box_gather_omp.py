"""盒点 gather 的受控 OMP1/4 线程政策观测与独立节点索引参考逐位测试。"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

import test_box_coupling as tc  # noqa: E402


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return tc.read_upf(tc.DATA)


def _gather_grid_inputs(nbands: int, grid_points: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        rng.normal(size=(nbands, grid_points)) + 1j * rng.normal(size=(nbands, grid_points)),
        dtype=np.complex128,
    )


_GATHER_CASES = (
    ("s1_single_band", 1, 1, 1, 20261221),
    ("s1_multi_band", 1, 1, 3, 20261222),
    ("s1_multi_box", 1, 2, 2, 20261223),
    ("s2_single_band", 2, 1, 1, 20261224),
    ("s2_multi_box", 2, 2, 2, 20261225),
)


def _python_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    parts = [str(REPO_ROOT / "python"), str(REPO_ROOT / "tests" / "python")]
    existing = env.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra:
        env.update(extra)
    return env


_GATHER_OMP_SCRIPT = r"""
import ctypes
import ctypes.util
import hashlib
import json
import sys

import numpy as np

import adm
import adm._core
import test_box_coupling as tc
import test_box_gather_omp as tg
from adm.io import read_upf

try:
    _gomp = ctypes.CDLL("libgomp.so.1")
except OSError:
    _gomp = ctypes.CDLL(ctypes.util.find_library("gomp"))
omp_max = int(_gomp.omp_get_max_threads())

upf = read_upf(tc.DATA)
cases = {}
session_n_threads = None
for label, refine, natom, nbands, seed in tg._GATHER_CASES:
    session = tc._session(upf, refine=refine, natom=natom)
    try:
        session_n_threads = int(session._impl.n_threads)
        desc = session.box_cache_descriptor()
        grid_points = int(np.prod(desc["stencil_grid_shape"]))
        total_points = int(desc["vloc_sr_point_count"])
        grid = tg._gather_grid_inputs(nbands, grid_points, seed)
        context = session._impl._context
        digests = []
        shape = None
        for _ in range(3):
            out = np.asarray(
                context.gather_boxes_from_grid(grid, nbands), dtype=np.complex128
            )
            shape = [int(out.shape[0]), int(out.shape[1])]
            digests.append(hashlib.sha256(out.tobytes()).hexdigest())
        cases[label] = {"shape": shape, "digests": digests}
    finally:
        session.close()

empty_session = tc._session(upf, refine=1)
try:
    desc = empty_session.box_cache_descriptor()
    grid_points = int(np.prod(desc["stencil_grid_shape"]))
    total_points = int(desc["vloc_sr_point_count"])
    empty_grid = np.zeros((0, grid_points), dtype=np.complex128)
    empty_out = np.asarray(
        empty_session._impl._context.gather_boxes_from_grid(empty_grid, 0),
        dtype=np.complex128,
    )
    empty_ok = bool(empty_out.shape == (0, total_points))
finally:
    empty_session.close()

nonaligned_session = tc._session(upf, refine=1)
try:
    nonaligned_session.push_box_grid_origin(
        np.asarray(nonaligned_session.box_grid_origin()) + 0.13
    )
    tc.init_box_cache(nonaligned_session, [upf])
    desc = nonaligned_session.box_cache_descriptor()
    grid_points = int(np.prod(desc["stencil_grid_shape"]))
    grid = tg._gather_grid_inputs(1, grid_points, 20261226)
    try:
        nonaligned_session._impl._context.gather_boxes_from_grid(grid, 1)
        nonaligned_rejected = False
    except ValueError as error:
        nonaligned_rejected = "节点对齐" in str(error)
finally:
    nonaligned_session.close()

size_session = tc._session(upf, refine=1)
try:
    desc = size_session.box_cache_descriptor()
    grid_points = int(np.prod(desc["stencil_grid_shape"]))
    grid = tg._gather_grid_inputs(1, grid_points, 20261227)
    context = size_session._impl._context
    try:
        context.gather_boxes_from_grid(np.ascontiguousarray(grid[:, :-1]), 1)
        size_rejected_short = False
    except ValueError:
        size_rejected_short = True
    try:
        context.gather_boxes_from_grid(grid, 2)
        size_rejected_band_mismatch = False
    except ValueError:
        size_rejected_band_mismatch = True
finally:
    size_session.close()

print(json.dumps({
    "omp_max": omp_max,
    "session_n_threads": session_n_threads,
    "cases": cases,
    "empty_ok": empty_ok,
    "nonaligned_rejected": nonaligned_rejected,
    "size_rejected_short": size_rejected_short,
    "size_rejected_band_mismatch": size_rejected_band_mismatch,
}))
"""


def _run_gather_omp(threads: int) -> dict:
    completed = subprocess.run(
        [sys.executable, "-c", _GATHER_OMP_SCRIPT],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
        env=_python_env({"OMP_NUM_THREADS": str(threads)}),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_gather_boxes_point_parallel_omp_policy_bitwise(si_upf: dict) -> None:
    payloads = {threads: _run_gather_omp(threads) for threads in (1, 4)}
    expected: dict[str, tuple[str, list[int]]] = {}
    for label, refine, natom, nbands, seed in _GATHER_CASES:
        session = tc._session(si_upf, refine=refine, natom=natom)
        try:
            descriptor = session.box_cache_descriptor()
            grid_points = int(np.prod(descriptor["stencil_grid_shape"]))
            total_points = int(descriptor["vloc_sr_point_count"])
            index_map = tc._reference_index_map(session, refine)
            assert np.array_equal(
                np.asarray(session._impl._context.box_grid_index(), dtype=np.int64), index_map
            )
            grid = _gather_grid_inputs(nbands, grid_points, seed)
            reference = np.ascontiguousarray(grid[:, index_map])
            expected[label] = (
                hashlib.sha256(reference.tobytes()).hexdigest(),
                [nbands, total_points],
            )
        finally:
            session.close()

    for threads, payload in payloads.items():
        assert payload["omp_max"] == threads
        assert payload["session_n_threads"] == 1
        assert payload["empty_ok"] is True
        assert payload["nonaligned_rejected"] is True
        assert payload["size_rejected_short"] is True
        assert payload["size_rejected_band_mismatch"] is True
        for label, (digest, shape) in expected.items():
            got = payload["cases"][label]
            assert got["shape"] == shape
            assert len(got["digests"]) == 3
            assert len(set(got["digests"])) == 1
            assert got["digests"][0] == digest
    assert payloads[1]["cases"] == payloads[4]["cases"]
