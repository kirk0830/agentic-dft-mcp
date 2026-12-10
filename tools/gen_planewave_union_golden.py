"""平面波全局枚举与并集棒表 golden；全部离散集合取自原 Python 参考。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import kpoints as kp  # noqa: E402
from adm.scf import planewave as pw  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "data" / "planewave_union" / "cases.txt"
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


def _case_reference(case: Case) -> dict:
    name, cell, cutoff, kmesh, explicit = case
    pws = pw.enumerate_planewaves(cell, cutoff)
    reciprocal = pws["reciprocal"]
    ngrid = explicit if explicit is not None else tuple(int(v) for v in pws["grid_shape"])
    triples = pws["integer_triples"] if explicit is None else _grid_triples(ngrid)
    g_cart = pws["g_cart"] if explicit is None else triples @ reciprocal
    k_cart = kp.enumerate_kpoints(kmesh, reciprocal)["k_cart"]
    spheres = [pw.enumerate_planewaves_at_k(triples, g_cart, cutoff, k) for k in k_cart]
    union = _union_reference(ngrid, [sphere["sphere_index"] for sphere in spheres])
    return {
        "name": name,
        "reciprocal": reciprocal,
        "cutoff": cutoff,
        "ngrid": ngrid,
        "triples": triples,
        "k_cart": k_cart,
        "spheres": spheres,
        "union": union,
    }


def _union_reference(ngrid: GridShape, per_k: list[np.ndarray]) -> list[tuple[int, int, int]]:
    """按全局棒号升序给出 (ix, iy, 跨 k 去重 iz 数)；去重不依赖复数计数。"""
    flat = np.concatenate(per_k) if per_k else np.zeros(0, dtype=np.int64)
    column_x, column_y, plane_z = np.unravel_index(flat, ngrid)
    sticks = column_x.astype(np.int64) * ngrid[1] + column_y
    order = np.argsort(sticks, kind="stable")
    sticks, plane_z = sticks[order], plane_z[order]
    unique_sticks, starts = np.unique(sticks, return_index=True)
    ends = np.append(starts[1:], sticks.size)
    lengths = [int(np.unique(plane_z[start:end]).size) for start, end in zip(starts, ends)]
    return [
        (int(stick) // ngrid[1], int(stick) % ngrid[1], length)
        for stick, length in zip(unique_sticks, lengths)
    ]


def _scalar(value: float) -> str:
    return f"{float(value):.17g}"


def _emit(lines: list[str], marker: str, tokens: list[str]) -> None:
    if not tokens:
        lines.append(marker)
        return
    lines.append(" ".join([marker] + tokens[:TOKENS_PER_LINE]))
    for start in range(TOKENS_PER_LINE, len(tokens), TOKENS_PER_LINE):
        lines.append(" ".join(tokens[start : start + TOKENS_PER_LINE]))


def _sphere_lines(index: np.ndarray, triples: np.ndarray) -> list[str]:
    if index.size == 0:
        return []
    rows = np.column_stack([index, triples])
    return ["row " + " ".join(str(int(value)) for value in row) for row in rows]


def _case_lines(reference: dict) -> list[str]:
    lines = [f"case {reference['name']}"]
    _emit(lines, "reciprocal", [_scalar(value) for value in reference["reciprocal"].ravel()])
    lines.append(f"cutoff {_scalar(reference['cutoff'])}")
    lines.append("ngrid " + " ".join(str(value) for value in reference["ngrid"]))
    lines.append(f"nk {len(reference['spheres'])}")
    _emit(lines, "k_cart", [_scalar(value) for value in reference["k_cart"].ravel()])
    _emit(lines, "triples", [str(int(value)) for value in reference["triples"].ravel()])
    for ik, sphere in enumerate(reference["spheres"]):
        lines.append(f"kblock {ik} {int(sphere['ng'])}")
        lines.extend(_sphere_lines(sphere["sphere_index"], sphere["sphere_triples"]))
    lines.append(f"union {len(reference['union'])}")
    for column_x, column_y, length in reference["union"]:
        lines.append(f"stick {column_x} {column_y} {length}")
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
