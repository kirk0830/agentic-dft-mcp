# tests/data/rayleigh_ritz — Rayleigh-Ritz 子空间对角化的 Python 基准值

本目录数据由 `tools/gen_rayleigh_ritz_golden.py` 生成，供 `tests/rayleigh_ritz_test.cpp` 对照。
被测对象是 `include/abk/scf/rayleigh_ritz.h` 的 `rayleigh_ritz` free function：一次 Rayleigh-Ritz
子空间对角化的三步（`hcc`/`scc` 收缩 + 跨 rank 归约 → 广义本征 → 旋转）。

验收见任务卡 `docs/tasks/wave-3/13-cpp-rayleigh-ritz.md`。原语只做子空间代数
（`nstart × nstart` + `O(nband·ng_local)` 旋转结果），**永不物化 ng×ng**（ADR-0023 决策 1），
也不调 `hpsi`（`Hψ` 由调用方给）。

## 来源（provenance）

- 生成脚本：`tools/gen_rayleigh_ritz_golden.py`（本仓库）。参考实现是 **Python**
  `abk.scf.rayleigh_ritz.rayleigh_ritz`（wave-4/02 已验收，`python/abk/scf/rayleigh_ritz.py`）；
  Python 侧**不**因本卡改动（ADR-0017）。
- 生成命令（仓库根目录；纯 numpy，不需要 MPI）：

  ```
  MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \
      -n abk-py python tools/gen_rayleigh_ritz_golden.py
  ```

- 随机种子固定 `313`，生成即确定（重跑逐位相同）。生成时脚本对**基准自身**做相位无关自检
  （逐列残差 `‖hcc·vcc − scc·vcc·ε‖`、`vcc† scc vcc = I`、NCPP 的 `psi_rotated† psi_rotated = I`、
  Rayleigh 商 `diag(psi_rotated† hpsi_rotated) = evals`、相邻本征值间隙 > 1e-3），不自洽即抛错。

## 为什么文件只有一份（与 rank 数无关）

`psi`/`hpsi`/`spsi` 的末维是**球内平面波 G**。生产里这些列按 T003 分布（同一 k 球的行切到各
rank），本原语只对**本地列**求和 ⇒ 与具体切法无关，只要各 rank 的列构成全局 G 集合的划分。
故基准落**全局**数组，测试侧按固定规则切成各 rank 的本地列（`rayleigh_ritz_test.cpp` 的
`local_offset`/`local_count`：连续块、余数给前面的 rank，列数可不等也可为 0），P=1/2/4 共用
同一份数据。注意这与 `tests/data/hpsi` 的 `_p<P>.txt` 不同——那里的参考实现（3-pass FFT）
依赖真实 T005 分布，这里不依赖。

## 为什么本征矢不能逐位对照

`psi_rotated`/`vcc` 的相位由实现自由选择（C++ 走 LAPACK `zhegv`，Python 走
`numpy.linalg.eigh` 的 `S^{-1/2}` 路径），逐位比必然失败。故测试侧只用**相位鲁棒**判据：
`evals` 逐元素（~1e-12，Hartree）；矢量**逐带相位对齐**后比（基准的谱非简并，相位是唯一自由度，
相位取自 replicated 的 `vcc` 列并套用到本地列切片上）；`vcc† scc vcc = I`；
`psi_rotated† psi_rotated = I`（NCPP）；Rayleigh 商；稠密全谱交叉（仅 `ncpp_full_span`）。

## 用例

| 用例 | ng | nstart | nband | 抓什么 |
|---|---|---|---|---|
| `ncpp_subspace` | 24 | 6 | 4 | 主用例：`nstart > nband`（Davidson 扩增子空间）+ 长方形 |
| `ncpp_restart` | 16 | 4 | 4 | `nstart == nband`（重启 / 一次子空间对角化，无余谱可丢） |
| `ncpp_single_band` | 12 | 3 | 1 | `nband = 1`（抓「取错端」） |
| `ncpp_tiny` | 3 | 2 | 1 | `ng < rank 数`：P=4 时出现**零本地列**的 rank（归约退化路径） |
| `ncpp_full_span` | 5 | 5 | 3 | 子空间张满整个球（`nstart == ng`）⇒ 与稠密 `H` 的全谱 eigh 交叉 |
| `ncpp_large` | 64 | 10 | 5 | 规模：`nstart = 10` 的 LAPACK 分块与工作区下限 |
| `spsi_scaled` | 12 | 3 | 2 | `spsi = 1.5·psi`（`S = 1.5·I`）：抓「spsi 被静默忽略」与广义路径的 ε 缩放 |
| `applied_not_hermitian` | 10 | 4 | 3 | `ψ†Hψ` 在 O(1) 尺度上**非厄米**：把「必须做 `0.5·(x + x†)`」从舍入层变成可判据形式 |
| `ncpp_nonorthogonal` | 12 | 6 | 4 | **非正交子空间**（Davidson 扩增/重启的真实输入）：`scc = ψ†ψ ≠ I`，带复数非对角元（实测 `max|scc_offdiag| = 4.6e-1`、`cond(scc) ≈ 10`） |

`applied_not_hermitian` 的输入不是某个厄米算符的作用（`Hψ` 由「厄米部分 + 同量级非厄米噪声」
给出），因此该用例的 Rayleigh 商**不**等于 ε（测试侧对该用例跳过那条判据）；除
`ncpp_nonorthogonal` 外，其余用例的 `psi` 是正交归一子空间（`cond(scc) ≈ 1`），`hpsi = Hψ`（`H` 厄米）。

`ncpp_nonorthogonal` 是「`scc` 组装漏共轭」与「旋转用共轭转置」两条判据的**唯一可观测用例**：
`psi` 正交归一时 `scc = I`，漏共轭是数值恒等（`conj(I) = I`），共轭旋转也与普通转置给出相同
结果，任何断言都抓不到；非正交时 `scc` 是厄米复矩阵，漏共轭等价于把广义问题从 `S` 换成
`Sᵀ`（谱改变），共轭旋转则破坏 `psi_rotated† psi_rotated = I`。其 `psi` 逐行单位范数但**不**
正交化（`non_orthogonal_subspace`），`cond(scc)` 良态（`~10`）、谱非简并（间隙 > 1e-3），
故 ~1e-12 判据仍可达。

## 文件格式

键值 token 流（`%.17g` 落盘，可精确回读；复数写成 `实部 虚部` 两个 double）：

| 键 | 形状 | 含义 |
|---|---|---|
| `version` / `case` / `reference` | 标量 | 格式版本 / 用例名 / `python_rayleigh_ritz` |
| `nstart` / `ng` / `nband` | 标量 | 子空间维数 / 全局球内平面波数 / 目标能带数 |
| `has_spsi` / `has_dense` | 0/1 | 是否带 `spsi` / 是否带稠密 `H` |
| `psi` | `[nstart·ng]` | 子空间矢量（行主序，行 = 矢量） |
| `hpsi` | `[nstart·ng]` | `Hψ`（调用方算好） |
| `spsi` | `[nstart·ng]` | `Sψ`（`has_spsi` 时） |
| `dense_matrix` | `[ng²]` | 稠密 `H`（`has_dense` 时；只在基准文件里存在，内核永不产它） |
| `hcc` / `scc` | `[nstart²]` | 子空间哈密顿量/重叠（**厄米对称化后**，Python 侧组装结果） |
| `evals` | `[nband]` | 升序本征值（Hartree） |
| `psi_rotated` / `hpsi_rotated` | `[nband·ng]` | 旋转后子空间 / 同一旋转下的 `Hψ` |
| `vcc` | `[nstart·nband]` | 子空间本征矢 / 旋转矩阵 |
