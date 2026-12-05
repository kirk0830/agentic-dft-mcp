"""生成稠密矩阵 gemm 原语的 **Python 对照基准**（任务卡 wave-3/12）。

被测实现：``include/abk/scf/dense_matrix.h::gemm``
（``product ← alpha·op(left)·op(right) + beta·product``，复数、**host 行主序**，serial 走
OpenBLAS ``cblas_zgemm``；子空间尺度小矩阵，**禁 ng×ng**，ADR-0023 决策 1/7）。

对照基线是 **numpy**（``op(A) @ op(B)``）：任务卡硬门「C++ == Python ~1e-12」。gemm 无相位/简并
自由度，故结果可逐元素对照；Python 侧不因本卡改动（ADR-0017）。

**为什么要落整个带 padding 的存储缓冲**：``ld > cols`` 是合法布局（子块/列切片），而「把行主序
当列主序」「忽略 ld 用 cols 当步长」这两类实现错误只在 padding 存在时才可观测。故基准把 A/B/C
的**完整存储**（含 padding 区）都落盘，padding 填**确定的有限垃圾值**（不是 0，也不是 NaN）：
- 内核若读 padding 当数据 ⇒ 结果里出现 1e6 量级的错；
- 内核若写 padding ⇒ 测试逐元素对照 ``c_out`` 的 padding 区（= ``c_in`` 的 padding）即发现；
- padding 不用 NaN/Inf：那会把「读错位置」变成 NaN 传播，测试只能看出「不是数」，看不出错在哪。

用法（仓库根目录；纯 numpy，无需 MPI）::

    MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \\
        -n abk-py python tools/gen_dense_matrix_golden.py

输出：``tests/data/dense_matrix/<case>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "dense_matrix"

COMPLEX128 = np.complex128

#: padding 垃圾值的量级：远大于矩阵元（O(1)），使「读/写 padding」的结果不可能落进 1e-12。
PADDING_SCALE = 1.0e6


def _format_complex(values) -> str:
    """复数按 ``re im`` 交替落盘（与 tests/data/diagonalize、linear_algebra_test.cpp 同款读法）。"""
    flat = np.asarray(values, dtype=COMPLEX128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def op(matrix, trans):
    """op(X)：``N`` 原样、``T`` 转置、``C`` 共轭转置（cblas 约定）。"""
    if trans == "C":
        return matrix.conj().T
    if trans == "T":
        return matrix.T
    if trans == "N":
        return matrix
    raise ValueError(f"未知 trans: {trans!r}")


def random_dense(rng, rows, cols):
    """随机复数矩阵（实虚部都非零，故 conj 与 非 conj 结果必然可区分）。"""
    return rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))


def padded_storage(rng, matrix, leading_dimension):
    """把矩阵铺进行主序 ``rows × ld`` 缓冲，padding 填有限垃圾值。"""
    rows, cols = matrix.shape
    storage = PADDING_SCALE * random_dense(rng, rows, leading_dimension)
    for i in range(rows):
        storage[i, :cols] = matrix[i, :]
    return storage


def build_cases():
    """用例表：``(名字, trans_a, trans_b, alpha, beta, 存储形状 a, b, c, 说明)``。

    存储形状是 ``(rows, cols, ld)``，即**存储**（不是 op 之后）的形状；m/k/n 由 trans 派生。
    """
    rng = np.random.default_rng(312)
    one = (1.0 + 0.0j)
    zero = (0.0 + 0.0j)

    def case(name, trans_a, trans_b, alpha, beta, a_shape, b_shape, c_shape):
        return (name, trans_a, trans_b, alpha, beta, a_shape, b_shape, c_shape)

    return [
        # --- 基础：方阵 / 紧凑布局（ld == cols），先把 NN 走通 --------------------------------
        case("nn_square_n3", "N", "N", one, zero, (3, 3, 3), (3, 3, 3), (3, 3, 3)),
        # --- 行主序钉：三边都带 padding，任何「列主序/忽略 ld」实现都会被逐元素抓 ------------
        case("nn_square_n3_padded", "N", "N", one, zero, (3, 3, 5), (3, 3, 4), (3, 3, 6)),
        # --- 长方（瘦/高）：抓 m/n/k 三者互换之类的错误 --------------------------------------
        case("nn_rect_tall", "N", "N", one, zero, (4, 3, 5), (3, 5, 6), (4, 5, 7)),
        case("nn_rect_wide", "N", "N", 0.5 - 0.25j, 2.0 + 1.5j, (5, 2, 2), (2, 2, 4), (5, 2, 3)),
        # --- 单边转置 ------------------------------------------------------------------------
        case("tn", "T", "N", one, zero, (3, 4, 4), (3, 2, 3), (4, 2, 2)),
        case("nt", "N", "T", one, zero, (2, 3, 4), (2, 3, 5), (2, 2, 3)),
        # --- 共轭转置（RR 的 hcc 收缩用 transb='C'）：漏 conj 时结果必错 ------------------------
        case("cn", "C", "N", 0.75 - 0.5j, zero, (4, 3, 4), (4, 2, 5), (3, 2, 2)),
        case(
            "nc_accumulate", "N", "C", one, one, (3, 4, 5), (2, 4, 6), (3, 2, 2)
        ),
        case("cc", "C", "C", 0.5 + 0.5j, zero, (4, 3, 4), (2, 4, 5), (3, 2, 3)),
        case("tt", "T", "T", one, zero, (3, 4, 6), (2, 3, 4), (4, 2, 3)),
        # --- alpha / beta 的四种极端：漏乘哪个都会被逐元素对照抓 ------------------------------
        case("alpha_only_beta_zero", "N", "N", 0.1 + 0.2j, zero, (3, 3, 4), (3, 3, 3), (3, 3, 5)),
        case("beta_only_alpha_zero", "N", "N", zero, 0.7 - 1.3j, (3, 3, 3), (3, 3, 4), (3, 3, 3)),
        case("nstart_like_n8_accumulate", "N", "N", one, one, (8, 8, 8), (8, 8, 9), (8, 8, 10)),
        case("n1_scalar", "N", "N", 2.0 - 1.0j, 0.5 + 0.5j, (1, 1, 1), (1, 1, 3), (1, 1, 2)),
        # --- 退化内维：k == 1（无内层循环）/ k == 0（只剩 beta·C，BLAS 之外拦下）--------------
        case("nn_k1", "N", "N", one, zero, (4, 1, 3), (1, 3, 4), (4, 3, 5)),
        case("k_zero", "N", "N", 2.0 + 0.0j, 3.0 + 0.0j, (2, 0, 1), (0, 2, 2), (2, 2, 3)),
    ]


def run_case(rng, name, trans_a, trans_b, alpha, beta, a_shape, b_shape, c_shape):
    alpha = np.complex128(alpha)
    beta = np.complex128(beta)
    a_matrix = random_dense(rng, a_shape[0], a_shape[1])
    b_matrix = random_dense(rng, b_shape[0], b_shape[1])
    c_matrix = random_dense(rng, c_shape[0], c_shape[1])
    if beta == 0:
        # beta == 0 时 C 的旧值不参与结果：把有效区塞大数垃圾，抓「假装累加/漏乘 beta」的实现。
        c_matrix = np.full(c_shape[:2], 1.0e6 + 1.0e6j, dtype=COMPLEX128)

    a_storage = padded_storage(rng, a_matrix, a_shape[2])
    b_storage = padded_storage(rng, b_matrix, b_shape[2])
    c_storage = padded_storage(rng, c_matrix, c_shape[2])

    op_a = op(a_storage[:, : a_shape[1]], trans_a)
    op_b = op(b_storage[:, : b_shape[1]], trans_b)
    if op_a.shape[1] != op_b.shape[0]:
        raise RuntimeError(f"{name}: 内维不匹配 op(A)={op_a.shape} op(B)={op_b.shape}")
    expected = alpha * (op_a @ op_b) + beta * c_storage[: c_shape[0], : c_shape[1]]
    m, n = expected.shape
    if (m, n) != (c_shape[0], c_shape[1]):
        raise RuntimeError(f"{name}: op(A)·op(B) 的形状 {expected.shape} 与 C 的 {c_shape[:2]} 不符")

    # 基准自检：只有有效区被改写，padding 必须保持输入值（测试侧逐元素对照同一条不变量）。
    c_out = c_storage.copy()
    c_out[:m, :n] = expected

    if beta == 0:
        # 自检：beta == 0 时结果与 C 的旧值无关（否则基准本身在偷偷用 C）。
        alternative = alpha * (op_a @ op_b)
        if not np.allclose(alternative, expected, rtol=0.0, atol=0.0):
            raise RuntimeError(f"{name}: beta == 0 的基准依赖了 C 的旧值")

    lines = [
        "version 1",
        f"case {name}",
        "reference numpy_gemm",
        f"trans_a {trans_a}",
        f"trans_b {trans_b}",
        f"alpha {alpha.real:.17g} {alpha.imag:.17g}",
        f"beta {beta.real:.17g} {beta.imag:.17g}",
        f"a_rows {a_shape[0]}",
        f"a_cols {a_shape[1]}",
        f"a_ld {a_shape[2]}",
        f"b_rows {b_shape[0]}",
        f"b_cols {b_shape[1]}",
        f"b_ld {b_shape[2]}",
        f"c_rows {c_shape[0]}",
        f"c_cols {c_shape[1]}",
        f"c_ld {c_shape[2]}",
        f"a {a_storage.size} " + _format_complex(a_storage),
        f"b {b_storage.size} " + _format_complex(b_storage),
        f"c_in {c_storage.size} " + _format_complex(c_storage),
        f"c_out {c_out.size} " + _format_complex(c_out),
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    residual = np.max(np.abs(expected - (alpha * (op_a @ op_b) + beta * c_storage[:m, :n])))
    print(
        f"wrote {path.relative_to(REPO_ROOT)}  op(A)={op_a.shape} op(B)={op_b.shape}"
        f"  alpha={alpha} beta={beta}  ref_recheck={residual:.3e}",
        flush=True,
    )


def main():
    rng = np.random.default_rng(312)
    for case in build_cases():
        run_case(rng, *case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
