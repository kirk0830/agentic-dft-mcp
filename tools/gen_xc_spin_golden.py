"""生成 C++ 共线自旋极化 LDA 内核 ``calc_exc_vxc_spin`` 的 **Python 对照基准**（任务卡 BL-spin-01）。

被测实现：``include/adm/scf/potential.h`` 的 ``calc_exc_vxc_spin``（C++ 直调 libxc 7.2.1，
``nspin = 2``、rho/vrho 按格点交错）。对照基线：``python/adm/scf/potential.py`` 的
``calc_exc_vxc_lda_spin``（ctypes 包**同一个** ``libxc.so.15`` 7.2.1，ADR-0031）。二者同源，
故这是「Python libxc nspin=2 == C++ libxc nspin=2」的逐位/紧容差硬门。

总密度不重新生成：直接读 ``tests/data/xc/<case>_p<P>.txt``（wave-3/05 硬编码 PZ 基准）里的
**同一份**逐 rank ρ slab（读前校验 ``reference python_calc_exc_vxc_lda_pz``，防拿错输入），
再按下面的固定极化度模式把它劈成 ρ_up / ρ_down：``ρ_down = ρ − ρ_up`` 保证
``ρ_up + ρ_down`` 逐位等于原 ρ（真空判据用总密度，必须逐位可控）。

极化度模式（按 slab 内下标循环，故每份基准都同时覆盖下列物理区）：

    0.0    ζ = 0：退化到非极化（与 calc_exc_vxc_lda_libxc 逐点对拍，脚本内打印实测差）
    1.0    ζ = +1：全极化（ρ_down = 0）
   -1.0    ζ = −1：全极化（ρ_up = 0）
    0.5 / −0.75 / 0.25 / 0.9 / −0.1：中间极化（上下势不同）

与 ρ 的特殊值（0 / denormal / 1e-14 及两侧 nextafter / 高密度 / rs=1 邻域）交叉后，真空、
阈值、全极化、中间极化都有覆盖。

本内核逐格点 elementwise、与 rank 无关：各 rank 只算自己的 slab（无通信），基准按 rank 存。
本脚本串行运行（不依赖 mpi4py）：输入的 rank 布局已经切好，直接逐 rank 复算。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_xc_spin_golden.py

输出：``tests/data/xc_spin/<case>_spin_p<P>.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np  # noqa: E402  (须在 sys.path 修正后再导入，与其它 golden 脚本同序)

from adm.scf.potential import calc_exc_vxc_lda_libxc, calc_exc_vxc_lda_spin  # noqa: E402

SOURCE_DIR = REPO_ROOT / "tests" / "data" / "xc"
OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "xc_spin"
#: (用例名, 已有硬编码 PZ 基准的 rank 数集合)。
CASES = (("spread4x3x5", (1, 2, 4)), ("threshold2x2x4", (1, 2, 4)))
#: 源基准里记录的参考实现名（只作 provenance 校验，不参与计算）。
SOURCE_REFERENCE = "python_calc_exc_vxc_lda_pz"
OUTPUT_REFERENCE = "python_calc_exc_vxc_lda_spin"
#: 极化度 ζ = (ρ_up − ρ_down)/(ρ_up + ρ_down) 的循环模式（见模块文档的覆盖面）。
SPIN_POLARIZATION = (0.0, 1.0, -1.0, 0.5, -0.75, 0.25, 0.9, -0.1)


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


def _split_spin(density):
    """总密度 → (ρ_up, ρ_down, ζ)；``ρ_down = ρ − ρ_up`` 保证总密度逐位不变。"""
    polarization = np.resize(np.asarray(SPIN_POLARIZATION, dtype=np.float64), density.size)
    spin_up = 0.5 * density * (1.0 + polarization)
    spin_down = density - spin_up
    return spin_up, spin_down, polarization


def _format_values(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _format_ranks(golden, case, path):
    """按源基准的 rank 布局逐段重算极化场，返回待落盘的行 + 退化锚点实测差。"""
    lines = [
        "version 1",
        f"case {case}_spin",
        f"reference {OUTPUT_REFERENCE}",
        "ngrid {} {} {}".format(*golden["ngrid"]),
        f"nrank {golden['nrank']}",
        "nplane " + " ".join(str(value) for value in golden["nplane"]),
    ]
    degeneracy_difference = 0.0
    for rank, entry in enumerate(golden["ranks"]):
        density = entry["rho"]
        assert density.size == entry["npt_loc"], f"{path}: rank {rank} 的 rho 长度与 npt_loc 不符"
        spin_up, spin_down, polarization = _split_spin(density)
        exc, potential = calc_exc_vxc_lda_spin(np.stack([spin_up, spin_down], axis=-1))
        # ζ=0 的格点必须退化到非极化参考（脚本内自检；硬门在 pytest/ctest 里另立）。
        degenerate = polarization == 0.0
        if np.any(degenerate):
            reference_exc, reference_potential = calc_exc_vxc_lda_libxc(density[degenerate])
            degeneracy_difference = max(
                degeneracy_difference,
                float(np.max(np.abs(exc[degenerate] - reference_exc), initial=0.0)),
                float(np.max(np.abs(potential[degenerate, 0] - reference_potential), initial=0.0)),
                float(np.max(np.abs(potential[degenerate, 1] - reference_potential), initial=0.0)),
            )
        lines.append(f"rank {rank}")
        lines.append(f"npt_loc {entry['npt_loc']}")
        lines.append(f"rho_up {spin_up.size} " + _format_values(spin_up))
        lines.append(f"rho_down {spin_down.size} " + _format_values(spin_down))
        lines.append(f"exc {exc.size} " + _format_values(exc))
        lines.append(f"vxc_up {potential[:, 0].size} " + _format_values(potential[:, 0]))
        lines.append(f"vxc_down {potential[:, 1].size} " + _format_values(potential[:, 1]))
    return lines, degeneracy_difference


def main():
    for case, rank_counts in CASES:
        for nrank in rank_counts:
            source = SOURCE_DIR / f"{case}_p{nrank}.txt"
            golden = _read_golden(source)
            assert len(golden["ranks"]) == nrank == golden["nrank"], source
            lines, degeneracy_difference = _format_ranks(golden, case, source)
            target = OUTPUT_DIR / f"{case}_spin_p{nrank}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(
                f"wrote {target.relative_to(REPO_ROOT)}"
                f"（ζ=0 对非极化的最大绝对差 {degeneracy_difference:.3e}）",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
