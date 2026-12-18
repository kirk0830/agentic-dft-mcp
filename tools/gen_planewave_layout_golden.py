"""分布布局装配（并集 parent_stick / 逐 k 本地四表 / fullmesh 四表）的纯串行 numpy 独立参考。

球与并集表调原 ref（enumerate_planewaves* / enumerate_kpoints）；波函数 owner 用生产侧串行
镜像 ``adm.session._mpi.layout_math.balanced_owner``（C++ ``build_fft_partition_balanced``
的逐函数镜像；``planewave_mpi`` 已按 ADR-0061 退休）作用于全网格去重并集计数；inherit 无
Python 参考，按本卡契约在此独立重写（present 棒继承 owner，新棒 stable 降序长度贪心）。
生成器自身断言每 k 各 rank 本地集合划分全局球块、fullmesh 各 rank 划分全网格（无重漏）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import kpoints as kp  # noqa: E402
from adm.scf import planewave as pw  # noqa: E402
from adm.session._mpi.layout_math import balanced_owner  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "data" / "planewave_layout" / "cases.txt"
RANKS = (1, 2, 4)
TOKENS_PER_LINE = 16
GridShape = tuple[int, int, int]
Case = tuple[str, np.ndarray, float, tuple[int, int, int], GridShape | None]
Blocks = dict[str, np.ndarray]


def cases() -> tuple[Case, ...]:
    """固定小型用例：Γ / 多 k / 三斜 / 左手 / 偶数 Nyquist / 稀疏位移 / 极小 Γ。"""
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
        ("sparse_shift", cubic, 0.15, (3, 1, 1), None),
        ("tiny_gamma", cubic, 0.02, (1, 1, 1), None),
    )


def _grid_triples(ngrid: GridShape) -> np.ndarray:
    axes = [_signed_frequency(np.arange(count), count) for count in ngrid]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _signed_frequency(positions: np.ndarray, size: int) -> np.ndarray:
    """numpy rint(fftfreq(size)*size) 语义：偶数 Nyquist 取最负。"""
    table = np.rint(np.fft.fftfreq(size) * size).astype(np.int64)
    return table[np.asarray(positions, dtype=np.int64)]


def _union_reference(ngrid: GridShape, per_k: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    flat = np.concatenate(per_k) if per_k else np.zeros(0, dtype=np.int64)
    column_x, column_y, plane_z = np.unravel_index(flat, ngrid)
    sticks = column_x.astype(np.int64) * ngrid[1] + column_y
    order = np.argsort(sticks, kind="stable")
    sticks, plane_z = sticks[order], plane_z[order]
    unique_sticks, starts = np.unique(sticks, return_index=True)
    ends = np.append(starts[1:], sticks.size)
    lengths = np.array(
        [np.unique(plane_z[start:end]).size for start, end in zip(starts, ends)], dtype=np.int64
    )
    return unique_sticks, lengths


def _parent_table(union_sticks: np.ndarray, nstick: int) -> np.ndarray:
    table = np.full(nstick, -1, dtype=np.int64)
    table[union_sticks] = np.arange(union_sticks.size, dtype=np.int64)
    return table


def _wave_owner(union_sticks: np.ndarray, lens: np.ndarray, nstick: int, nrank: int) -> np.ndarray:
    """全网格去重计数（并集棒填并集长度、其余 0）→ balanced_owner → 截并集前缀。"""
    counts = np.zeros(nstick, dtype=np.int64)
    counts[union_sticks] = lens
    aligned = balanced_owner(counts, nrank)[union_sticks]
    assert np.all(aligned >= 0), "并集棒长度必须为正，balanced owner 应全部非负"
    return aligned


def _inherit_owner(
    parent: np.ndarray, stick_len: np.ndarray, wave_owner: np.ndarray, nrank: int
) -> np.ndarray:
    owner = np.full(parent.size, -1, dtype=np.int64)
    load = np.zeros(nrank, dtype=np.int64)
    count = np.zeros(nrank, dtype=np.int64)
    present = np.flatnonzero((parent >= 0) & (parent < wave_owner.size))
    owner[present] = wave_owner[parent[present]]
    np.add.at(load, owner[present], stick_len[present])
    np.add.at(count, owner[present], 1)
    pending = np.flatnonzero(owner < 0)
    for istick in pending[np.argsort(-stick_len[pending], kind="stable")]:
        target = min(range(nrank), key=lambda ip: (load[ip], count[ip], ip))
        owner[istick] = target
        load[target] += stick_len[istick]
        count[target] += 1
    return owner


def _k_local_rows(
    sphere: dict, union_sticks: np.ndarray, union_columns: np.ndarray, owner: np.ndarray,
    irank: int, ngrid: GridShape,
) -> Blocks:
    nz = ngrid[2]
    glb = np.asarray(sphere["sphere_index"], dtype=np.int64)
    slot = np.searchsorted(union_sticks, glb // nz)
    assert np.all(union_sticks[slot] == glb // nz), "输入行的棒必须在并集表中"
    local_row = np.zeros(owner.size + 1, dtype=np.int64)
    np.cumsum(owner == irank, out=local_row[1:])
    keep = owner[slot] == irank
    iz = glb[keep] % nz
    column_x = union_columns[0][slot[keep]]
    column_y = union_columns[1][slot[keep]]
    return {
        "glb": glb[keep],
        "miller": np.asarray(sphere["sphere_triples"], dtype=np.int64)[keep],
        "fft": local_row[slot[keep]] * nz + iz,
        "grid": iz * ngrid[0] * ngrid[1] + column_y * ngrid[0] + column_x,
    }


def _full_grid_rows(owner: np.ndarray, irank: int, ngrid: GridShape) -> Blocks:
    nz = ngrid[2]
    owned = np.flatnonzero(owner == irank)
    column_x, column_y = owned // ngrid[1], owned % ngrid[1]
    plane_z = np.arange(nz, dtype=np.int64)
    miller = np.stack(
        np.broadcast_arrays(
            _signed_frequency(column_x, ngrid[0])[:, None],
            _signed_frequency(column_y, ngrid[1])[:, None],
            _signed_frequency(plane_z, nz)[None, :],
        ),
        axis=-1,
    ).reshape(-1, 3)
    return {
        "glb": (owned[:, None] * nz + plane_z[None, :]).ravel(),
        "miller": miller,
        "fft": (np.arange(owned.size)[:, None] * nz + plane_z[None, :]).ravel(),
        "grid": (
            plane_z[None, :] * ngrid[0] * ngrid[1]
            + column_y[:, None] * ngrid[0]
            + column_x[:, None]
        ).ravel(),
    }


def _assert_partition(blocks: list[Blocks], expected: np.ndarray) -> None:
    """各 rank 的本地全局下标并集必须无重漏地覆盖 expected（升序离散集合）。"""
    joined = np.sort(np.concatenate([block["glb"] for block in blocks]))
    assert joined.size == expected.size, "本地行总数与全局集合不符（重或漏）"
    assert np.array_equal(joined, np.sort(expected)), "本地行并集与全局集合不一致"


def _case_inputs(case: Case) -> dict:
    name, cell, cutoff, kmesh, explicit = case
    pws = pw.enumerate_planewaves(cell, cutoff)
    reciprocal = pws["reciprocal"]
    ngrid = explicit if explicit is not None else tuple(int(v) for v in pws["grid_shape"])
    triples = pws["integer_triples"] if explicit is None else _grid_triples(ngrid)
    g_cart = pws["g_cart"] if explicit is None else triples @ reciprocal
    k_cart = kp.enumerate_kpoints(kmesh, reciprocal)["k_cart"]
    spheres = [pw.enumerate_planewaves_at_k(triples, g_cart, cutoff, kk) for kk in k_cart]
    union_sticks, lens = _union_reference(ngrid, [s["sphere_index"] for s in spheres])
    return {
        "name": name,
        "ngrid": ngrid,
        "nk": len(spheres),
        "spheres": spheres,
        "union_sticks": union_sticks,
        "union_columns": (union_sticks // ngrid[1], union_sticks % ngrid[1]),
        "union_lens": lens,
        "parent": _parent_table(union_sticks, ngrid[0] * ngrid[1]),
    }


def _local_lines(
    reference: dict, irank: int, wave_blocks: list[list[Blocks]], full: Blocks,
    ns_local: int, ng_wave: int, flags: dict[str, bool],
) -> list[str]:
    lines = [f"irank {irank} {ns_local} {ng_wave}"]
    for ik, per_rank in enumerate(wave_blocks):
        block = per_rank[irank]
        lines.append(f"klocal {ik} {block['glb'].size}")
        lines.extend(_row_lines("krow", block))
        flags["zero_row"] = flags["zero_row"] or (ns_local > 0 and block["glb"].size == 0)
    flags["zero_stick"] = flags["zero_stick"] or ns_local == 0
    lines.append(f"fullmesh {full['glb'].size}")
    lines.extend(_row_lines("frow", full))
    return lines


def _row_lines(marker: str, block: Blocks) -> list[str]:
    """每行 <glb> <m 三元组> [<fft> <grid>]；球块只要前两列。"""
    if block["glb"].size == 0:
        return []
    columns = [block["glb"][:, None], block["miller"]]
    columns += [block[key][:, None] for key in ("fft", "grid") if key in block]
    return [marker + " " + " ".join(str(int(value)) for value in row)
            for row in np.column_stack(columns)]


def _rank_lines(reference: dict, nrank: int, flags: dict[str, bool]) -> list[str]:
    ngrid = reference["ngrid"]
    nstick = ngrid[0] * ngrid[1]
    wave_owner = _wave_owner(reference["union_sticks"], reference["union_lens"], nstick, nrank)
    density_owner = _inherit_owner(reference["parent"], np.full(nstick, ngrid[2]), wave_owner,
                                   nrank)
    present = reference["parent"] >= 0
    assert np.array_equal(density_owner[present], wave_owner[reference["parent"][present]]), (
        "present 棒的密度 owner 必须继承并等于波函数 owner"
    )
    # 每 k 各 rank 的本地集合必须无重漏地划分该 k 的全局球块。
    wave_blocks = [
        [
            _k_local_rows(sphere, reference["union_sticks"], reference["union_columns"],
                          wave_owner, irank, ngrid)
            for irank in range(nrank)
        ]
        for sphere in reference["spheres"]
    ]
    for sphere, per_rank in zip(reference["spheres"], wave_blocks):
        _assert_partition(per_rank, np.asarray(sphere["sphere_index"], dtype=np.int64))
    full_blocks = [_full_grid_rows(density_owner, irank, ngrid) for irank in range(nrank)]
    _assert_partition(full_blocks, np.arange(nstick * ngrid[2], dtype=np.int64))
    lines = [f"rank {nrank}", _values("wave_owner", wave_owner)]
    lines.append(_values("density_owner", density_owner))
    for irank in range(nrank):
        # ng_local 是划分标量（与 k 无关）：本 rank 拥有的并集棒长度和。
        ng_wave = int(np.sum(reference["union_lens"][wave_owner == irank]))
        lines.extend(_local_lines(reference, irank, wave_blocks, full_blocks[irank],
                                  int(np.count_nonzero(wave_owner == irank)), ng_wave, flags))
    return lines


def _values(marker: str, values: np.ndarray) -> str:
    return marker + " " + " ".join(str(int(value)) for value in values)


def _emit(lines: list[str], marker: str, tokens: list[str]) -> None:
    lines.append(" ".join([marker] + tokens[:TOKENS_PER_LINE]))
    for start in range(TOKENS_PER_LINE, len(tokens), TOKENS_PER_LINE):
        lines.append(" ".join(tokens[start : start + TOKENS_PER_LINE]))


def _case_lines(reference: dict, flags: dict[str, bool]) -> list[str]:
    lines = [f"case {reference['name']}"]
    _emit(lines, "ngrid", [str(value) for value in reference["ngrid"]])
    lines.append(f"nk {reference['nk']}")
    for ik, sphere in enumerate(reference["spheres"]):
        lines.append(f"kblock {ik} {int(sphere['ng'])}")
        lines.extend(_row_lines("row", {
            "glb": np.asarray(sphere["sphere_index"], dtype=np.int64),
            "miller": np.asarray(sphere["sphere_triples"], dtype=np.int64),
        }))
    lines.append(f"union {reference['union_sticks'].size}")
    for stick, length in zip(reference["union_sticks"], reference["union_lens"]):
        lines.append(f"stick {int(stick) // reference['ngrid'][1]} "
                     f"{int(stick) % reference['ngrid'][1]} {int(length)}")
    _emit(lines, "parent", [str(int(value)) for value in reference["parent"]])
    for nrank in RANKS:
        lines.extend(_rank_lines(reference, nrank, flags))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output: Path = parser.parse_args().output
    specs = cases()
    references = [_case_inputs(case) for case in specs]
    flags = {"zero_row": False, "zero_stick": False}
    lines = ["version 1", f"cases {len(references)}"]
    for reference in references:
        lines.extend(_case_lines(reference, flags))
    assert flags["zero_row"], "用例集必须含某 rank 有棒而某 k 零行"
    assert flags["zero_stick"], "用例集必须含零棒 rank"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
