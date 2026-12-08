"""逐 k G+k 位移场 / |G+k|² / 动能 golden；球与物理量全部取自原 Python 参考。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import kpoints as kp  # noqa: E402
from abk.scf import planewave as pw  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "data" / "k_shifted_kinetic" / "cases.txt"
TOKENS_PER_LINE = 16
GridShape = tuple[int, int, int]
Case = tuple[str, np.ndarray, float, GridShape, GridShape | None]


def cases() -> tuple[Case, ...]:
    """固定小型用例：Γ / 多 k / 三斜 / 左手 / 偶数显式网格。"""
    cubic = 8.0 * np.eye(3)
    triclinic = np.array([[8.0, 0.0, 0.0], [0.6, 9.0, 0.0], [0.2, 0.4, 10.5]])
    left_handed = np.array([[0.0, 8.0, 0.0], [8.0, 0.0, 0.0], [0.0, 0.0, 8.0]])
    even_cell = 4.0 * np.pi * np.eye(3)  # 倒格矢 = 0.5·I，显式 4×4×4 的 Nyquist 为 -2。
    return (
        ("gamma_cubic", cubic, 0.4, (1, 1, 1), None),
        ("mp_2x2x2", cubic, 0.4, (2, 2, 2), None),
        ("mp_3x1x1", cubic, 0.4, (3, 1, 1), None),
        ("triclinic", triclinic, 0.3, (2, 1, 1), None),
        ("left_handed", left_handed, 0.2, (2, 2, 1), None),
        ("even_nyquist", even_cell, 0.3, (2, 1, 1), (4, 4, 4)),
    )


def _grid_triples(ngrid: GridShape) -> np.ndarray:
    axes = [np.rint(np.fft.fftfreq(count) * count).astype(int) for count in ngrid]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _union_sticks(ngrid: GridShape, per_k: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """跨 k 去重的 (ix, iy) 与每棒跨 k 的 iz 数；按全局棒号升序。"""
    flat = np.concatenate(per_k) if per_k else np.zeros(0, dtype=np.int64)
    column_x, column_y, plane_z = np.unravel_index(flat, ngrid)
    sticks = column_x.astype(np.int64) * ngrid[1] + column_y
    order = np.argsort(sticks, kind="stable")
    sticks, plane_z = sticks[order], plane_z[order]
    unique_sticks, starts = np.unique(sticks, return_index=True)
    ends = np.append(starts[1:], sticks.size)
    lengths = [int(np.unique(plane_z[start:end]).size) for start, end in zip(starts, ends)]
    columns = np.stack([unique_sticks // ngrid[1], unique_sticks % ngrid[1]], axis=1)
    return columns.astype(np.int64), lengths


def _scalar(value: float) -> str:
    return f"{float(value):.17g}"


def _emit(lines: list[str], marker: str, tokens: list[str]) -> None:
    lines.append(" ".join([marker] + tokens[:TOKENS_PER_LINE]))
    for start in range(TOKENS_PER_LINE, len(tokens), TOKENS_PER_LINE):
        lines.append(" ".join(tokens[start : start + TOKENS_PER_LINE]))


def _case_reference(case: Case) -> dict:
    name, cell, cutoff, kmesh, explicit = case
    pws = pw.enumerate_planewaves(cell, cutoff)
    reciprocal = pws["reciprocal"]
    ngrid = explicit if explicit is not None else tuple(int(v) for v in pws["grid_shape"])
    triples = pws["integer_triples"] if explicit is None else _grid_triples(ngrid)
    g_cart = pws["g_cart"] if explicit is None else triples @ reciprocal
    k_cart = kp.enumerate_kpoints(kmesh, reciprocal)["k_cart"]
    spheres = [pw.enumerate_planewaves_at_k(triples, g_cart, cutoff, k) for k in k_cart]
    columns, lengths = _union_sticks(ngrid, [sphere["sphere_index"] for sphere in spheres])
    return {
        "name": name,
        "reciprocal": reciprocal,
        "cutoff": cutoff,
        "ngrid": ngrid,
        "k_cart": k_cart,
        "spheres": spheres,
        "columns": columns,
        "lengths": lengths,
    }


def _case_lines(reference: dict) -> list[str]:
    lines = [f"case {reference['name']}"]
    _emit(lines, "reciprocal", [_scalar(value) for value in reference["reciprocal"].ravel()])
    lines.append(f"cutoff {_scalar(reference['cutoff'])}")
    lines.append("ngrid " + " ".join(str(value) for value in reference["ngrid"]))
    lines.append(f"nk {len(reference['spheres'])}")
    _emit(lines, "k_cart", [_scalar(value) for value in reference["k_cart"].ravel()])
    lines.append(f"union {len(reference['lengths'])}")
    _emit(lines, "union_columns", [str(int(v)) for v in reference["columns"].ravel()])
    _emit(lines, "union_lengths", [str(int(v)) for v in reference["lengths"]])
    for ik, sphere in enumerate(reference["spheres"]):
        lines.append(f"kblock {ik} {int(sphere['ng'])}")
        rows = np.column_stack([sphere["sphere_index"], sphere["sphere_triples"]])
        for row in rows:
            lines.append("row " + " ".join(str(int(value)) for value in row))
        _emit(lines, "gk_cart", [_scalar(value) for value in sphere["gk_cart"].ravel()])
        _emit(lines, "gk2", [_scalar(value) for value in sphere["gk2"]])
        _emit(lines, "kinetic", [_scalar(value) for value in sphere["kinetic"]])
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output: Path = parser.parse_args().output
    specs = cases()
    lines = ["version 1", f"cases {len(specs)}"]
    for case in specs:
        lines.extend(_case_lines(_case_reference(case)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
