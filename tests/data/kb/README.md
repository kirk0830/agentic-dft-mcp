# tests/data/kb — KB 非局域算符「矩阵自由分解」的 Python 基准值

本目录数据由 `tools/gen_kb_golden.py` 生成，供 `tests/kb_test.cpp` 对照。被测对象是
`include/adm/scf/kb.h` 的 `calc_kb_factorization`（以及只服务 KB 的实球谐
`calc_real_spherical_harmonic`），验收见任务卡 `docs/tasks/wave-3/09-cpp-kb-operator.md`。

被测语义：Kleinman-Bylander 非局域算符的**矩阵自由**形式 `H_KB = (1/Ω)·P·C·P†`，
内核只产出投影子 `P (ng, rank)` 与耦合 `C (rank, rank)`，**从不物化 ng×ng**。

## 来源（provenance）

- 生成脚本：`tools/gen_kb_golden.py`（本仓库）。参考实现：
  - `python/adm/scf/hamiltonian_gpu.py::calc_kb_factorization` — P / C 的权威基线（硬门 1）；
  - `python/adm/scf/kb.py::calc_kb_operator` — 稠密 `⟨G|V_NL|G'⟩`（**已含 1/Ω**），供
    测试侧展开 `(1/Ω)·P·C·P†` 的交叉核对（硬门 2）。
  Python 侧**不**因本卡改动（ADR-0022 决策 1）。
- 径向数据来自真实 UPF（`adm.io.read_upf` 得 `nonlocal.beta[i].radial` = **r·β(r)**（文件原样）、
  `nonlocal.dij`（Hartree）、`mesh.r` / `mesh.rab`）：
  - Si 用例用 `tests/data/Si.pz-n-nc.UPF`（s + p，`l` 各异，`number_of_proj 2` → rank 4/原子）；
  - 同 l 多投影子用例用 `tests/data/H.LDA.UPF`（ONCV，`l = [0, 0, 1]`：两个 s + 一个 p →
    rank 5/原子），它是 KB 列秩缺陷（rank 漏乘 `channel_projectors_l`）的暴露用例。
- 生成命令（仓库根目录）：

  ```
  for P in 1 2 4; do
    micromamba run -n abk-mpi mpiexec -n $P python tools/gen_kb_golden.py
  done
  ```

## 文件与内容

| 文件 | 内容 |
|---|---|
| `si_diamond_p<P>.txt` | 真实 Si 金刚石 fcc 原胞（a = 5.43 Å）、截断 4 Ha、两原子 → `rank = 2·(1+3) = 8`；两个波矢：`k0`（Γ 球，ng 113）与 `k_general = (0.31,−0.47,0.23)`（ng 104） |
| `si_diamond_dense_p<P>.txt` | 同一体系、截断 1 Ha（ng 12，稠密才 144 个复数）、`k_general`；**唯一带 `dense` 条目**的用例，用于「矩阵自由 == 稠密」 |
| `single_at_origin_p<P>.txt` | 简单立方 8 Bohr、单原子 R = 0（逐原子相位恒 1）、截断 2 Ha、`rank = 4`、ng 69 |
| `triclinic_general_p<P>.txt` | 非对称三斜 cell（`[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]`）、三个一般位置、截断 8 Ha、`rank = 3·(1+3) = 12`、ng 142 |
| `g_shifted_zero_p<P>.txt` | 简单立方 8 Bohr、单原子、截断 2 Ha、`k = −b₁`：球内**恰有一行 G+k = 0**，专测 l ≥ 1 置零 / l = 0 正常的分支（该行 l=0 列模 9.2225…，l=1 三列全 0） |
| `h_multi_projector_p<P>.txt` | **同 l 多投影子**（真实 H 的 `l = [0, 0, 1]`）：简单立方 8 Bohr、两原子（分数坐标 `[0,0,0]` 与 `[1/4,1/4,1/4]`）、截断 4 Ha → `rank = 2·(2·1 + 3) = 10`；`k0`（ng 179）与 `k_general`（ng 187） |
| `h_multi_projector_dense_p<P>.txt` | 同一 H 体系、截断 1 Ha（ng 27）、`k_general`：同 l 多投影子的「矩阵自由 == 稠密」交叉（C 的 l=0 块为 2×2 的 `D_ij`） |

四个 Si 非稠密用例覆盖：Γ 球（k=0）与一般 k（`g_shifted = G+k ≠ G`）、多原子 rank 不塌缩
（2 原子 rank 8、3 原子 rank 12）、对称与**非对称** cell（抓 `G·R` 相位的转置约定）、
`G+k = 0` 的退化行。两个 H 用例覆盖**同 l 多投影子**的列秩（每原子 5 列而非 4 列）与 2×2 的
`D_ij` 块（Si 的 `l` 各异时 `channel_projectors_l ≡ 1`，故列秩缺陷在 Si 上不可见）。

## 为什么三份 P 的内容逐位相同

KB 是 per-k 量（每个 k 点独立的 `g_shifted = G+k`），本内核**无通信**（任务卡「无 comm 参数」）：
各 rank 都用整份 `g_shifted` 与整份径向网格，结果与本 rank 身份无关。脚本在每个 P 下各跑一遍，
并用 `comm.gather` + allgather 断言各 rank 的 P/C 指纹逐位一致，把「无通信」变成可核验的事实；
`tests/kb_test.cpp::GoldenIsRankIndependent` 再在测试侧比对 `_p1` 与 `_p<N>` 的数组相等。
各文件的唯一差异是 `nrank` 那一行的数值。

## 格式

纯 token 流，`%.17g` 落盘、可精确回读。全局键序（每个文件一份）：

```
version / case / reference / nrank / number_of_proj / angular_momenta <count> … / natom /
volume / cutoff / cell <9> / atom_positions <3·natom> / nmesh /
grid_radius <nmesh> / grid_weights <nmesh> / beta_radial <nmesh·nproj> /
projector_coupling <nproj²>
```

随后每个波矢一组：

```
wavevector <label> / k_cart <3> / ng / rank / g_shifted <3·ng> /
projectors <2·ng·rank> / channel_coupling <rank²> / dense <0 或 2·ng²>
```

复数按「实部 虚部」成对紧邻落盘；`dense 0` 表示该条目不含稠密矩阵。
`rank = natom·Σ_l channel_projectors_l·(2l+1)`（`channel_projectors_l` = `angular_momenta` 里
等于 l 的投影子个数；同 l 多投影子时每个投影子各占一列），由 Python 的实际列数
（`projectors.shape[1]`）给出，C++ 侧 `kb_column_rank` 必须与它相等。
`volume` 只出现在文件里供测试侧展开 `(1/Ω)·P·C·P†` 使用——内核本体**不含体积参数**
（1/Ω 属 `hpsi`，wave-3/11）。

## 容差与判据

测试侧（`tests/kb_test.cpp`）对 P / C 用相对容差 `1e-12`（绝对地板 `1e-12`）；对展开后的
`(1/Ω)·P·C·P†` vs `dense` 用 `1e-12`。反塌缩断言要求「错误的 `S(G)·S*(G')` 写法」与正确
结果的差异 `> 0.1·max|dense|`（实测差异 0.636、`max|dense| = 0.2158`），即该判定确有区分度，
不是形式断言。
