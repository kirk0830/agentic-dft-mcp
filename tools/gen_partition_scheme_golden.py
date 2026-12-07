"""晶格几何 golden（wave-3/16a-6a1）：volume / reciprocal / grid_shape 取自原 enumerate_planewaves。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import BOHR_PER_ANGSTROM  # noqa: E402
from abk.scf import planewave as pw  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "data" / "partition_scheme" / "geometry.txt"


def cases() -> tuple[tuple[str, np.ndarray, float], ...]:
    half = 5.43 / 2.0 * BOHR_PER_ANGSTROM
    si_fcc = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    exact = 2.0 * np.pi * 3.0
    return (
        ("cubic", 8.0 * np.eye(3), 2.0),
        ("orthorhombic", np.diag([6.0, 8.0, 10.0]), 1.0),
        ("triclinic", np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]]), 0.8),
        ("si_fcc", si_fcc, 0.6),
        ("left_handed", np.array([[0.0, 8.0, 0.0], [8.0, 0.0, 0.0], [0.0, 0.0, 8.0]]), 0.5),
        ("row_column_trap",
         np.array([[3.0, 0.0, 0.0], [4.5, 2.0, 0.0], [1.5, 0.5, 6.0]]), 2.0),
        ("ceil_edges", np.diag([exact * (1.0 - 1e-9), exact, exact * (1.0 + 1e-9)]), 0.5),
        ("zero_cutoff", np.diag([5.0, 6.0, 7.0]), 0.0),
    )


def _scalar_text(value: float) -> str:
    return f"{float(value):.17g}"


def _case_line(name: str, cell: np.ndarray, cutoff: float, pws: dict) -> str:
    fields = [name]
    fields.extend(_scalar_text(value) for value in cell.ravel())
    fields.append(_scalar_text(cutoff))
    fields.append(_scalar_text(pws["volume"]))
    fields.extend(_scalar_text(value) for value in pws["reciprocal"].ravel())
    fields.extend(_scalar_text(value) for value in pws["grid_shape"])
    return " ".join(fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ftxt: Path = parser.parse_args().output
    ftxt.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, cell, cutoff in cases():
        pws = pw.enumerate_planewaves(cell, cutoff)
        lines.append(_case_line(name, cell, cutoff, pws))
    ftxt.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
