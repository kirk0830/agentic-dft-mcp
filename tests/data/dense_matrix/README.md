# tests/data/dense_matrix — 稠密矩阵 gemm 的 numpy 基准值

本目录数据由 `tools/gen_dense_matrix_golden.py` 生成，供 `tests/dense_matrix_test.cpp` 对照。
被测对象是 `include/adm/scf/dense_matrix.h` 的 gemm free function：

- `gemm` — `product ← alpha·op(left)·op(right) + beta·product`（复数、**host 行主序**、
  `trans ∈ {N, T, C}`，`C` = 共轭转置），serial 路径走 OpenBLAS `cblas_zgemm`
  （`CblasRowMajor`）；BLACS/ScaLAPACK 分布路径是 step4，本卡只留 `NOT_IMPLEMENTED` 分派。

验收见任务卡 `docs/tasks/wave-3/12-cpp-dense-matrix.md`。原语是**通用稠密乘**，调用方
（wave-3/13 Rayleigh-Ritz）喂 `nstart×nstart` 子空间 / 小矩阵；**内核永不碰 ng×ng**
（ADR-0023 决策 1/7）。

## 来源（provenance）

- 生成脚本：`tools/gen_dense_matrix_golden.py`（本仓库）。参考实现是 **numpy**
  （`op(A) @ op(B)`）；gemm 没有相位/简并自由度，故结果可逐元素对照。Python 侧**不**因本卡
  改动（ADR-0017）。
- 生成命令（仓库根目录；纯 numpy，不需要 MPI）：

  ```
  MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \
      -n abk-py python tools/gen_dense_matrix_golden.py
  ```

- **与 rank 数无关**：本原语没有 MPI、不碰 FFT / G 维；`nstart×nstart` 矩阵在各 rank
  replicated，串行调用即得相同结果，故每个用例只有一份文件（不同于 `tests/data/hpsi` 的
  `_p<P>.txt`）。
- 随机种子固定 `312`，生成即确定（重跑逐位相同）。生成时脚本对**基准自身**做自检
  （`op(A)·op(B)` 的形状与 C 相符、`beta == 0` 时结果与 C 的旧值无关），不自洽即抛错。

## 为什么落「整个带 padding 的存储缓冲」

`ld > cols` 是合法布局（父矩阵子块 / 列切片）：元素 `(i, j)` 在 `data()[i·ld + j]`，padding
区**不属矩阵值**。而「把行主序当列主序」「用 cols 当步长忽略 ld」这两类实现错误只在 padding
存在时才可观测。故基准把 A/B/C 的**完整存储**（含 padding 区）都落盘，padding 填**确定的有限
垃圾值**（量级 1e6，不是 0 也不是 NaN/Inf）：

- 内核若把 padding 当数据读 ⇒ 结果里出现 1e6 量级的错（远大于 1e-12 判据）；
- 内核若写 padding ⇒ 测试逐元素对照 `c_out` 的 padding 区（= `c_in` 的 padding）即发现；
- 不用 NaN/Inf 作垃圾：那会把「读错位置」变成 NaN 传播，测试只能看出「不是数」，看不出错在哪。

同理，`beta == 0` 的用例把 C 的有效区也塞成 1e6 量级垃圾（BLAS 契约：`beta == 0` 时 C 的旧值
不参与结果），抓「漏乘 beta / 假装累加」的实现。

## 用例

| 用例 | op(A) | op(B) | trans (a,b) | alpha / beta | 抓什么 |
|---|---|---|---|---|---|
| `nn_square_n3` | 3×3 | 3×3 | N,N | 1 / 0 | 最小方阵基线（紧凑布局） |
| `nn_square_n3_padded` | 3×3 | 3×3 | N,N | 1 / 0 | 三边 padding（lda/ldb/ldc 都 > 维数） |
| `nn_rect_tall` | 4×3 | 3×5 | N,N | 1 / 0 | 瘦长方 + 三边 padding（m/n/k 互换必错） |
| `nn_rect_wide` | 5×2 | 2×2 | N,N | 0.5−0.25i / 2+1.5i | 宽长方 + 复标量 alpha **和** beta |
| `tn` | 4×3 | 3×2 | T,N | 1 / 0 | 只转置 A |
| `nt` | 2×3 | 3×2 | N,T | 1 / 0 | 只转置 B |
| `cn` | 3×4 | 4×2 | C,N | 0.75−0.5i / 0 | 共轭转置 A（漏 conj 必错） |
| `nc_accumulate` | 3×4 | 4×2 | N,C | 1 / 1 | **RR 的 hcc 收缩形态**：B 共轭转置 + 累加 |
| `cc` | 3×4 | 4×2 | C,C | 0.5+0.5i / 0 | 两侧共轭转置 |
| `tt` | 4×3 | 3×2 | T,T | 1 / 0 | 两侧普通转置 |
| `alpha_only_beta_zero` | 3×3 | 3×3 | N,N | 0.1+0.2i / 0 | C 有效区是 1e6 垃圾 ⇒ 抓漏乘 beta |
| `beta_only_alpha_zero` | 3×3 | 3×3 | N,N | 0 / 0.7−1.3i | alpha = 0 ⇒ C = beta·C（抓漏乘 alpha） |
| `nstart_like_n8_accumulate` | 8×8 | 8×8 | N,N | 1 / 1 | nstart 量级 + padding + 累加 |
| `n1_scalar` | 1×1 | 1×1 | N,N | 2−i / 0.5+0.5i | 平凡路径（无内层循环的边界） |
| `nn_k1` | 4×1 | 1×3 | N,N | 1 / 0 | k = 1（内积退化成一个乘加） |
| `k_zero` | 2×0 | 0×2 | N,N | 2 / 3 | k = 0：按定义只剩 `beta·C`（BLAS 之外拦下） |

## 文件格式

键值 token 流（`%.17g` 落盘，可精确回读；复数写成 `实部 虚部` 两个 double，行主序）：

| 键 | 形状 | 含义 |
|---|---|---|
| `version` | 标量 | 格式版本（当前 `1`） |
| `case` | 串 | 用例名 |
| `reference` | 串 | `numpy_gemm` |
| `trans_a` / `trans_b` | 串 | `N` / `T` / `C`（cblas 约定；`C` = 共轭转置） |
| `alpha` / `beta` | 2 | 复数对（BLAS 标量） |
| `a_rows` `a_cols` `a_ld` | 标量 | **存储**形状与行主序前导维（`a_ld ≥ a_cols`） |
| `b_rows` `b_cols` `b_ld` | 标量 | 同上（B） |
| `c_rows` `c_cols` `c_ld` | 标量 | 同上（C） |
| `a` | `2·a_rows·a_ld` | 复数对：A 的**整个存储**（含 padding 垃圾） |
| `b` | `2·b_rows·b_ld` | 复数对：B 的整个存储 |
| `c_in` | `2·c_rows·c_ld` | 复数对：C 的输入（含 padding） |
| `c_out` | `2·c_rows·c_ld` | 复数对：C 的期望输出（有效区 = `alpha·op(A)·op(B)+beta·c_in`，padding 保持 `c_in`） |

## 判据

`GOLDEN_TOL = 1e-12`（任务卡硬门）：

1. 有效区 `max_{i<rows, j<cols} |C[i·ld+j] − c_out[i·ld+j]|`；
2. padding 区**逐位**等于 `c_in` 的 padding（`gemm` 不得读写 padding）。

实测（本目录 16 个用例，同一构建、同一 golden）：最大偏差 **8.9e-16**（`nn_rect_wide`
与 `beta_only_alpha_zero` 等含复标量缩放的用例；其余用例多为 0）。numpy 与 OpenBLAS 都是
IEEE double，差异只来自内积求和顺序；1e-12 判据仍远小于任何实现错误的量级（读错 ld/padding
是 1e6 量级，漏 conj 或漏乘 alpha/beta 是 O(1)）。
