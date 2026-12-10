"""生成广义厄米本征原语的 **Python 对照基准**（任务卡 wave-3/11）。

被测实现：``include/adm/scf/linear_algebra.h::diagonalize``
（全局厄米 / 广义厄米问题 ``H c = ε S c`` 的薄 LAPACK 封装，``nstart × nstart`` 稠密小矩阵，
**禁 ng×ng**，ADR-0023 决策 1）。

对照基线是 **Python 参考** ``python/adm/scf/linear_algebra.py::diagonalize``，即任务卡硬门
「C++ == Python ~1e-12」。Python 侧不因本卡改动（ADR-0017）。

本原语**无 MPI、无 G 维**：矩阵在各 rank replicated、串行调用（子空间原语，不碰 FFT），
故基准文件与 rank 数无关，每个用例一份。

**evecs 为什么不能逐位对照**：本征矢的相位由实现自由选择（C++ 走 LAPACK ``zhegv``/``zheev``，
Python 走 ``numpy.linalg.eigh`` 的 ``S^{-1/2}`` 路径），逐位比必然失败。故基准同时落 ``h``/``s``，
测试侧只用三种**相位无关**判据对照：

- 本征值 ``evals`` 逐元素（~1e-12，Hartree）；
- 逐列残差 ``H·c_j − ε_j·S·c_j``（~1e-12，相位/简并旋转不变）；
- ``evecs† S evecs = I``（~1e-12，S-正交归一）+ 简并子空间投影器一致。

用法（仓库根目录；纯 numpy，无需 MPI）::

    MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \\
        -n abk-py python tools/gen_diagonalize_golden.py

输出：``tests/data/diagonalize/<case>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf.linear_algebra import diagonalize  # noqa: E402  (须在 sys.path 修正后导入)

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "diagonalize"

COMPLEX128 = np.complex128


def _format_double(values) -> str:
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _format_complex(values) -> str:
    """复数按 ``re im`` 交替落盘（与 tests/data/hpsi、linear_algebra_test.cpp 的读法一致）。"""
    flat = np.asarray(values, dtype=COMPLEX128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def random_hermitian(rng, dim, spectral_norm=1.0):
    """随机厄米矩阵，谱范数归一到 ``spectral_norm``（Hartree）。

    归一化让判据有统一的绝对量纲：``|Δε|`` 的量级是 ``cond(S)·ε_machine·‖H‖``，故各用例
    都以 1 Hartree 量级的 H 比 1e-12，病态用例的数值下限随 cond(S) 增大而升（见 README）。
    """
    dense = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    dense = (dense + dense.conj().T) / 2.0
    return dense * (spectral_norm / np.linalg.norm(dense, 2))


def random_positive_definite(rng, dim, condition):
    """随机厄米正定矩阵，谱条件数 ``condition``（对角化 S^{-1/2} 的必经条件，Python 参考同款）。"""
    basis, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    spectrum = np.geomspace(1.0, condition, dim)
    dense = (basis * spectrum) @ basis.conj().T
    return (dense + dense.conj().T) / 2.0


def degenerate_hermitian(rng, eigenvalues):
    """随机幺正基下的规定谱（人为简并簇）：抓「简并子空间内本征矢可任意旋转」。"""
    dim = len(eigenvalues)
    basis, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return (basis * np.asarray(eigenvalues, dtype=np.float64)) @ basis.conj().T


def build_cases():
    """(名字, h, s) 表；``s = None`` 表示正交基（S = I）。"""
    rng = np.random.default_rng(202)
    scaled_identity = 2.5 * np.eye(5, dtype=COMPLEX128)
    return [
        # 维数阶梯（Hartree 量级谱）：n=1 抓空/平凡路径，n=40 抓 LAPACK 分块与 workspace 下限。
        ("n1_standard", np.array([[-0.75]], dtype=COMPLEX128), None),
        ("n1_general", np.array([[-0.75]], dtype=COMPLEX128),
         np.array([[2.0]], dtype=COMPLEX128)),
        ("n2_standard", random_hermitian(rng, 2, 2.0), None),
        ("n5_standard", random_hermitian(rng, 5, 3.0), None),
        ("n20_standard", random_hermitian(rng, 20, 3.0), None),
        # 广义路径：S 良态（cond ~ 1e2），与 Python 的 S^{-1/2} 路径逐 ε 同量级。
        ("n10_general", random_hermitian(rng, 10, 3.0), random_positive_definite(rng, 10, 1e2)),
        ("n40_general", random_hermitian(rng, 40, 3.0), random_positive_definite(rng, 40, 1e2)),
        # 病态 S（接近奇异但仍正定，cond ~ 1e4）：抓「把 S 丢掉/当单位阵」与 S^{-1/2} 数值放大。
        ("n10_illcond", random_hermitian(rng, 10, 1.0),
         random_positive_definite(rng, 10, 1e4)),
        ("n20_illcond", random_hermitian(rng, 20, 1.0),
         random_positive_definite(rng, 20, 1e4)),
        # 简并谱：同类本征矢可任意旋转，故 evecs 只能按子空间投影器比（逐列残差仍成立）。
        ("n5_degenerate", degenerate_hermitian(rng, [1.0, 1.0, 1.0, 2.0, 2.0]), None),
        # S = c·I 的广义路径保留精确简并（ε → ε/c），同时抓「广义却没除 c」。
        ("n5_degenerate_scaled", degenerate_hermitian(rng, [1.0, 1.0, 1.0, 2.0, 2.0]),
         scaled_identity),
        ("n10_degenerate",
         degenerate_hermitian(rng, [0.5, 0.5, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 0.5]), None),
    ]


def run_case(name, matrix, overlap):
    values, vectors = diagonalize(matrix, overlap)
    values = np.asarray(values, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=COMPLEX128)
    dim = values.size
    has_overlap = overlap is not None
    metric = np.eye(dim, dtype=COMPLEX128) if not has_overlap else np.asarray(overlap)
    # 基准自身的自检（相位无关判据）：基准若不自洽，测试拿着它比就没意义。
    residual = np.linalg.norm(matrix @ vectors - metric @ vectors * values)
    orthonormality = np.linalg.norm(vectors.conj().T @ metric @ vectors - np.eye(dim))
    if not np.all(np.diff(values) >= 0.0):
        raise RuntimeError(f"{name}: Python 参考的本征值未升序")

    lines = [
        "version 1",
        f"case {name}",
        "reference python_linear_algebra_diagonalize",
        f"n {dim}",
        f"has_s {1 if has_overlap else 0}",
    ]
    # h/s 落复数对（厄米矩阵的两三角都算输入；测试侧要拿回完整矩阵算残差与 S-正交归一）。
    if has_overlap:
        lines.append(f"s {np.asarray(overlap).size} " + _format_complex(overlap))
    lines += [
        f"h {matrix.size} " + _format_complex(matrix),
        f"evals {dim} " + _format_double(values),
        f"evecs {vectors.size} " + _format_complex(vectors),
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"wrote {path.relative_to(REPO_ROOT)}  n={dim}  s={'yes' if has_overlap else 'no'}"
        f"  ref_residual={residual:.3e}  ref_orthonormality={orthonormality:.3e}",
        flush=True,
    )


def main():
    for name, matrix, overlap in build_cases():
        run_case(name, matrix, overlap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
