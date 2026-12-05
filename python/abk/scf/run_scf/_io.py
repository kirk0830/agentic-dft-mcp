"""I/O 边界（verbose 打印）。数值步骤与驱动不写日志（ADR-0027 禁则 4）。"""

from __future__ import annotations


def _print_iteration(iteration, drho, total_energy, free_energy, entropy):
    """verbose 的每步一行。"""
    print(
        f"iter {iteration:3d}  drho {drho:.3e}  energy {total_energy:.10f} Ha"
        f"  free {free_energy:.10f} Ha  S {entropy:.3e}"
    )


def _print_nlcc_disabled():
    """verbose 下 PP_NLCC 存在却被 ``use_nlcc=False`` 关掉的提示。"""
    print("note: PP_NLCC present but disabled by use_nlcc=False")
