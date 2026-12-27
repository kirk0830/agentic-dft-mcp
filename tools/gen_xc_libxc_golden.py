"""生成 C libxc 7.2.1（ctypes 路径）对 ``calc_exc_vxc_libxc`` 的 Python 对照基准（任务卡 BL-gga-01）。

被测实现：``include/adm/scf/potential.h`` 的 ``calc_exc_vxc_libxc``（C++ 直调 libxc）。
对照基线：``python/adm/scf/potential.py::calc_exc_vxc_lda_libxc``（ctypes 包**同一个**
``libxc.so.15`` 7.2.1）。二者同源（ADR-0031：Python 与 C++ 落在一个二进制上），故这是
「Python libxc == C++ libxc」的逐位/紧容差硬门（C++ 侧判据 1e-15，实测逐位相同）。

ρ 不重新生成：直接取 ``tests/data/xc/<case>_p<P>.txt``（wave-3/05 的硬编码 PZ 基准）里**同一
份**逐 rank z-slab 密度，于是三方可直接互比：

    Python 硬编码 PZ（wave-3/05 基准）  vs  Python libxc（本文件）  vs  C++ libxc（xc_test）

本内核是逐格点 elementwise、与 rank 无关，故无需 MPI：源基准已按 ``decompose_slab`` 切好各
rank 的 ρ slab，本脚本串行重算并原样沿用 rank 布局与 ``nplane`` 表。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_xc_libxc_golden.py

输出：``tests/data/xc/<case>_libxc_p<P>.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np  # noqa: E402  (须在 sys.path 修正后导入，与其它 golden 脚本同序)

from adm.scf.potential import calc_exc_vxc_lda_libxc, calc_exc_vxc_lda_pz  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data" / "xc"
#: (用例名, 已有硬编码 PZ 基准的 rank 数集合)。
CASES = (("spread4x3x5", (1, 2, 4)), ("threshold2x2x4", (1, 2, 4)))
#: 源基准里记录的参考实现名（只作 provenance 校验，不参与计算）。
SOURCE_REFERENCE = "python_calc_exc_vxc_lda_pz"
OUTPUT_REFERENCE = "python_calc_exc_vxc_lda_libxc"


def _read_golden(path):
    """解析 ``tests/data/xc`` 的 token 格式（键 + 计数 + 数值列表，逐 rank）。"""
    tokens = path.read_text(encoding="utf-8").split()
    golden = {"ngrid": None, "nplane": None, "reference": None, "ranks": []}
    current = None
    cursor = 0

    def take():
        nonlocal cursor
        value = tokens[cursor]
        cursor += 1
        return value

    while cursor < len(tokens):
        key = take()
        if key in ("version", "case"):
            take()
        elif key == "reference":
            golden["reference"] = take()
        elif key == "ngrid":
            golden["ngrid"] = tuple(int(take()) for _ in range(3))
        elif key == "nrank":
            golden["nrank"] = int(take())
        elif key == "nplane":
            golden["nplane"] = [int(take()) for _ in range(golden["nrank"])]
        elif key == "rank":
            take()  # rank 序号即列表下标
            current = {}
            golden["ranks"].append(current)
        elif key == "npt_loc":
            current["npt_loc"] = int(take())
        elif key in ("rho", "exc", "vxc"):
            count = int(take())
            current[key] = np.asarray([float(take()) for _ in range(count)], dtype=np.float64)
        else:
            raise ValueError(f"{path}: 未知键 {key}")
    if golden["reference"] != SOURCE_REFERENCE:
        raise ValueError(f"{path}: 期望参考 {SOURCE_REFERENCE}，实际 {golden['reference']}")
    return golden


def _format_values(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _format_ranks(golden, case, path):
    """按源基准的 rank 布局逐段重算 libxc 场，返回待落盘的行。"""
    lines = [
        "version 1",
        f"case {case}_libxc",
        f"reference {OUTPUT_REFERENCE}",
        "ngrid {} {} {}".format(*golden["ngrid"]),
        f"nrank {golden['nrank']}",
        "nplane " + " ".join(str(value) for value in golden["nplane"]),
    ]
    largest_pz_difference = 0.0
    for rank, entry in enumerate(golden["ranks"]):
        density = entry["rho"]
        assert density.size == entry["npt_loc"], f"{path}: rank {rank} 的 rho 长度与 npt_loc 不符"
        exc, vxc = calc_exc_vxc_lda_libxc(density)
        pz_exc, pz_vxc = calc_exc_vxc_lda_pz(density)
        largest_pz_difference = max(
            largest_pz_difference,
            float(np.max(np.abs(exc - pz_exc))),
            float(np.max(np.abs(vxc - pz_vxc))),
        )
        lines.append(f"rank {rank}")
        lines.append(f"npt_loc {entry['npt_loc']}")
        lines.append(f"rho {density.size} " + _format_values(density))
        lines.append(f"exc {exc.size} " + _format_values(exc))
        lines.append(f"vxc {vxc.size} " + _format_values(vxc))
    return lines, largest_pz_difference


def main():
    for case, rank_counts in CASES:
        for nrank in rank_counts:
            source = DATA_DIR / f"{case}_p{nrank}.txt"
            golden = _read_golden(source)
            assert len(golden["ranks"]) == nrank == golden["nrank"], source
            lines, pz_difference = _format_ranks(golden, case, source)
            target = DATA_DIR / f"{case}_libxc_p{nrank}.txt"
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(
                f"wrote {target.relative_to(REPO_ROOT)}"
                f"（对硬编码 PZ 的最大绝对差 {pz_difference:.3e}）",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
