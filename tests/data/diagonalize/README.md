# tests/data/diagonalize — 广义厄米本征问题 `H c = ε S c` 的 Python 基准值

本目录数据由 `tools/gen_diagonalize_golden.py` 生成，供 `tests/linear_algebra_test.cpp` 对照。
被测对象是 `include/adm/scf/linear_algebra.h` 的唯一原语：

- `diagonalize` — 广义厄米本征问题 `H c = ε S c`（`S` 为空 span 时退化为标准问题 `H c = ε c`），
  薄 LAPACK 封装（`zhegv` / `zheev`），输出升序 evals 与 **S-正交归一**的 evecs。

验收见任务卡 `docs/tasks/wave-3/11-cpp-diagonalize.md`。原语是**子空间尺度**（`nstart×nstart`，
nstart = 数十）的稠密小矩阵；**内核永不碰 ng×ng**（ADR-0023 决策 1/7）。

## 来源（provenance）

- 生成脚本：`tools/gen_diagonalize_golden.py`（本仓库）。参考实现为 Python
  `python/adm/scf/linear_algebra.py::diagonalize`（S = I → `numpy.linalg.eigh`；广义 →
  `eigh(S)` 取 `S^{-1/2}`、`eigh(S^{-1/2} H S^{-1/2})`、乘回）。Python 侧**不**因本卡改动（ADR-0017）。
- 生成命令（仓库根目录；纯 numpy，不需要 MPI）：

  ```
  MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \
      -n abk-py python tools/gen_diagonalize_golden.py
  ```

- **与 rank 数无关**：本原语没有 MPI、不碰 FFT / G 维；`nstart×nstart` 矩阵在各 rank replicated，
  串行调用即得相同结果，故每个用例只有一份文件（不同于 `tests/data/hpsi` 的 `_p<P>.txt`）。
- 随机种子固定 `202`，生成即确定（重跑逐位相同）。H 的谱范数归一到 O(1..3) Hartree，使
  「`|Δε|` 量级 = `cond(S)·ε_machine·‖H‖`」这条判据在用例间可比。
- 生成时脚本对**基准自身**做相位无关自检（残差 / S-正交归一 / 升序），不自洽即抛错——基准若
  不自洽，拿去比测试没有意义。

## 用例

| 用例 | n | S | 抓什么 |
|---|---|---|---|
| `n1_standard` | 1 | 无 | 平凡路径（无循环、无分块） |
| `n1_general` | 1 | `[2.0]` | 广义路径的最小情形（ε = h/s） |
| `n2_standard` | 2 | 无 | 最小非平凡标准问题 |
| `n5_standard` | 5 | 无 | 中小规模标准问题 |
| `n20_standard` | 20 | 无 | LAPACK 分块开始生效 |
| `n10_general` | 10 | 良态 PD（cond ~ 1e2） | 广义路径主用例 |
| `n40_general` | 40 | 良态 PD（cond ~ 1e2） | 大规模 + 广义 + workspace 下限压力 |
| `n10_illcond` | 10 | 病态 PD（cond ~ 1e4） | 抓 `S` 被丢掉/当单位阵；S^{-1/2} 的数值放大 |
| `n20_illcond` | 20 | 病态 PD（cond ~ 1e4） | 同上，更大规模 |
| `n5_degenerate` | 5 | 无 | 简并谱 `{1,1,1,2,2}`：簇内本征矢可任意旋转 |
| `n5_degenerate_scaled` | 5 | `2.5·I` | 广义路径保留精确简并（ε → ε/2.5），抓「广义却没除 c」 |
| `n10_degenerate` | 10 | 无 | 更多简并簇（4 个簇，簇大小 2/3/4/1） |

## 文件格式

键值 token 流（`%.17g` 落盘，可精确回读；复数写成 `实部 虚部` 两个 double，行主序）：

| 键 | 形状 | 含义 |
|---|---|---|
| `version` | 标量 | 格式版本（当前 `1`） |
| `case` | 串 | 用例名 |
| `reference` | 串 | `python_linear_algebra_diagonalize` |
| `n` | 标量 | 维数 `n`（`h` 为 `n·n`） |
| `has_s` | 标量 | `0` ⇒ 正交基（S = I，对应 C++ 的**空 overlap span**）；`1` ⇒ 有 `s` 段 |
| `s` | `2·n²` | 复数对：S（仅 `has_s 1` 时出现） |
| `h` | `2·n²` | 复数对：H（Hartree） |
| `evals` | `n` | 升序本征值（Hartree） |
| `evecs` | `2·n²` | 复数对：行主序，**列 j = 第 j 个本征矢**（Python 的 `evecs[:, j]`） |

## 判据（为什么不能逐位比 evecs）

本征矢的相位由实现自由选择（C++ 走 LAPACK `zhegv`/`zheev`，Python 走 `numpy.linalg.eigh` 的
`S^{-1/2}` 路径），且**简并子空间内的旋转**同样任意 ⇒ 逐位比必然假失败。故基准同时落 `h`/`s`，
测试侧只用三种**相位无关（且简并旋转无关）**判据，`GOLDEN_TOL = 1e-12`：

1. `evals` 逐元素对 Python：`max_i |ε_i − ε_i^py|`；
2. `evecs† S evecs = I`：S-正交归一（S = I 时退化为普通正交归一），即 LAPACK 的 `Z† B Z = I` 契约；
3. 逐列残差 `max_j ‖H·c_j − ε_j·S·c_j‖_∞`；
4. 简并簇的 S-正交投影器 `P = Σ_{j∈簇} c_j (S c_j)†`（`P² = P`、`P c_j = c_j`）：簇内可任意旋转而
   `P` 唯一，故这是「evecs 与 Python 一致」的相位/简并双不变表述。簇判据取相邻参考本征值差
   `≤ 1e-6`（本目录简并簇实测 ~1e-16，最小真实间隙 ≥ 3e-5，两者干净分开）。

实测偏差（本目录全部 12 用例，scientific 2 位；同一构建、同一 golden）：

| 用例 | `|Δε|` | `‖E†SE−I‖_∞` | 残差 | `‖P−P_ref‖_∞` |
|---|---|---|---|---|
| 标准路径 n ≤ 20 | ≤ 3.6e-15 | ≤ 1.9e-15 | ≤ 1.4e-15 | ≤ 1.1e-15 |
| 广义良态 n = 10 / 40 | ≤ 5.2e-15 | ≤ 3.6e-15 | ≤ 3.1e-15 | ≤ 8.3e-15 |
| 简并（含 `2.5·I`） | ≤ 1.2e-15 | ≤ 1.2e-15 | ≤ 9.5e-16 | ≤ 9.0e-16 |
| 病态 S n = 10 / 20 | ≤ 3.8e-14 | ≤ 1.9e-13 | ≤ 3.7e-14 | ≤ 3.1e-13 |

量级解释：四条判据的舍入量级都是 `cond(S)·ε_machine·‖H‖`，病态用例（cond ~ 1e4）因而抬到
1e-13 量级——仍在 1e-12 内，且远小于任何实现错误的量级（漏 S、读错三角、写错布局都是 O(1)）。
故判据统一取 1e-12，**不**按用例放宽。
