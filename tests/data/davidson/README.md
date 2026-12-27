# tests/data/davidson — block Davidson 迭代本征求解的 Python 基准值

本目录数据由 `tools/gen_davidson_golden.py` 生成，供 `tests/davidson_test.cpp` 对照。
被测对象是 `include/adm/scf/davidson.h` 的 `davidson` free function：matrix-free 的 block
Davidson（`Hψ`/`Sψ` 都经回调，算符只作用于已有方向；子空间里的 `hcc`/`scc`/广义本征/旋转
全部复用 3/13 的 `rayleigh_ritz`）。

验收见任务卡 `docs/tasks/wave-3/14-cpp-davidson.md`。内核**永不物化 ng×ng**（ADR-0023
决策 1），也**不重调**算符去取残差（决策 4：用缓存的 Ritz 旋转结果），重启同理。

## 来源（provenance）

- 生成脚本：`tools/gen_davidson_golden.py`（本仓库）。参考实现是 **Python**
  `adm.scf.davidson.davidson`（wave-4/03 已验收，`python/adm/scf/davidson.py`）；
  Python 侧**不**因本卡改动（ADR-0017）。脚本用 `importlib` 取模块并在**同一模块对象**上
  替换 `rayleigh_ritz`/包装 `apply_h` 以记录迭代轨迹（不解引用副本），故记录到的是真实调用序列。
- 生成命令（仓库根目录；纯 numpy，不需要 MPI）：

  ```
  MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \
      -n abk-py python tools/gen_davidson_golden.py
  ```

- 随机种子固定 `314`，生成即确定（重跑逐位相同）。生成时对**基准自身**做自检：
  `niter == len(growth)`、`len(applied) == niter`、`evals` 升序、收敛用例与稠密全谱一致
  （< 1e-8·scale）、未收敛用例 `converged` 全假且 `niter == max_iterations`，不自洽即抛错。

## 算符与重叠在基准里是稠密矩阵（测试侧的事，不是内核的设计）

基准落 `operator`（`[ng²]` 行主序 Hermitian `H`，谱范数归一到 3 Hartree）与可选的 `overlap`
（`[ng²]` 合成 SPD `S`，`S = I + 0.4·(随机 PSD)`）。它们在**测试侧**扮演生产
`hamiltonian.hpsi` / `apply_s` 的位置：`tests/davidson_test.cpp` 用「散布本地列 → allreduce →
乘稠密算符 → 切回本地列」把这个稠密算符变成与生产同语义的分布作用（本地列只由本 rank 算）。
内核本身只经回调看到「对一批方向算 `Hψ`」，故 `HotPathDoesNotAllocate` 能证明热路径没有
ng×ng 分配。

`kinetic` 是逐 G 的动能（Hartree，`|G+k|²/2` 的位置），取 `linspace(0, 5, ng)`：覆盖球内
`x=0`（Teter 分母 `P(0)=2`）到 `x=5`。

## 为什么文件只有一份（与 rank 数无关）

方向/结果的末维是**球内平面波 G**。生产里这些列按 T003 分布，本内核只对**本地列**求和
（残差范数用 `allreduce` 汇总成**全局** ng 范数，决策 6），故与具体切法无关。基准落全局数组，
测试侧按固定规则切成本地列（`local_offset`/`local_count`：连续块、余数给前面的 rank，列数
可不等也可为 0），P=1/2/4 共用同一份数据。

## 判据（测试侧）

- `evals`：逐元素直接比（升序 Hartree，相位无关），门 `1e-10`（实测 ≲ 5e-15）。
- `psi`/`hpsi`：逐带**全局**相位对齐后比（相位是实现自由度：numpy `S^{-1/2}`+`eigh` vs LAPACK
  `zhegv`），门 `1e-10`（实测 ≲ 3e-13）。
- `niter`、`converged`、`growth`、`applied`：**整数**轨迹，跨实现应逐位相同 ⇒ 精确对照。
  `growth` 是每轮 RR 的子空间维数（重启与增量扩增的直接证据），`applied` 是每次 `apply_h`
  的行数（"只对新方向调算符"的直接证据；`applied[0] == nband` 是初始猜测那一次）。

## 用例

| 用例 | ng | nband | 收敛 | niter | 抓什么 |
|---|---|---|---|---|---|
| `ncpp_main` | 24 | 4 | 是 | 78 | 主用例：随机猜测 + 多轮重启 |
| `ncpp_single_band` | 10 | 1 | 是 | 64 | `nband = 1`（抓「取最高端」） |
| `ncpp_near_solved` | 20 | 4 | 是 | 39 | **增量扩增**：猜测接近解，首轮全未收敛（D13）、第 2 轮起每轮只补 1 行（`applied` = 4,4,1,1,…） |
| `ncpp_tiny` | 3 | 1 | 是 | 15 | `ng < rank 数`：P=4 时出现**零本地列**的 rank |
| `ncpp_capped` | 16 | 3 | **否** | 3 | `max_iterations = 3`：未收敛如实报 `NOT_CONVERGED`（`converged` 全假，残差 ~6e-1） |
| `spsi_scaled` | 16 | 3 | 是 | 89 | `apply_s`（`S ≠ I`）广义通路：`spsi_rotated` 的旋转用 `transpose` 非 `conj` |
| `ncpp_restart_large` | 36 | 5 | 是 | 108 | 规模 + 多轮重启（`nbase_x = 10`、每轮 5 个方向） |

> ADR-0083 D1/D5/D13（2026-12-25）：收敛判据改逐带残差双门 `‖(H−εS)ψ_Ritz‖ < residual_tolerance`
> （**缺省 1e-5 Ha**，ADR-0083 D10 可达档；D2 的 1e-6 已 superseded）且 `|Δε| < energy_tolerance`
> （**首轮只接受残差 ~0**＝精确本征基，`‖r‖ < FIRST_ROUND_EXACT_NORM`＝1e-12，D13；第二轮起
> 才是残差安全网 + |Δε| 精度门）⇒ **全量重生**（version 2，增 `residual_tolerance` 与
> `residual_norms` 键）；`ncpp_capped` 的未收敛语义由 `OK + converged 全假` 改为
> `NOT_CONVERGED + converged 全假`。niter 随判据变更重录（旧 |Δε|-only 基线
> 72/60/38/15/3/83/116 → 本表；`ncpp_near_solved` 40 → 39 是 D13 首轮只接受残差 ~0 所致，
> 其余 6 例首轮残差 O(1)，D13 不改轨迹）。

全部用例的扩增方向都以**全局** Euclidean 范数归一且**不**与已有子空间正交（决策 6：
`ncpp_main` 实测 `max|cross-Gram| = 3.7e-1`）——这是区分「Euclidean 归一」与「先正交化/ S-正交」
的可观测性来源。`ncpp_capped` 的 `evals` 与全谱相差 O(1)（未收敛如实）。

## 文件格式

键值 token 流（`%.17g` 落盘，可精确回读；复数写成 `实部 虚部` 两个 double；**v2** 起含残差双门字段）：

| 键 | 形状 | 含义 |
|---|---|---|
| `version` / `case` / `reference` | 标量 | 格式版本（v2 = 残差双门）/ 用例名 / `python_davidson` |
| `ng` / `nband` / `expansion_factor` | 标量 | 全局球内平面波数 / 目标能带数 / `nbase_x = expansion_factor·nband` |
| `energy_tolerance` / `residual_tolerance` / `max_iterations` | 标量 | 逐带 `|Δε|` 阈值 / 真残差范数阈值（Hartree）/ 迭代上限 |
| `has_overlap` | 0/1 | 是否走 `apply_s`（`S ≠ I`）通路 |
| `psi_init` | `[nband·ng]` | 初始猜测（行主序，行 = 能带） |
| `kinetic` | `[ng]` | 逐 G 动能（Hartree）⇒ Teter 预条件因子 |
| `operator` | `[ng²]` | 稠密 Hermitian `H`（测试侧扮演 `hpsi`） |
| `overlap` | `[ng²]` | 稠密 SPD `S`（`has_overlap` 时） |
| `evals` | `[nband]` | 升序本征值（Hartree） |
| `psi` / `hpsi` | `[nband·ng]` | 收敛/终止时的 Ritz 矢量与 `Hψ_Ritz` |
| `converged` | `[nband]` | 逐带双门收敛掩码（0/1） |
| `residual_norms` | `[nband]` | 末轮逐带真残差范数（Hartree，`‖(H−εS)ψ_Ritz‖`） |
| `niter` | 标量 | 实际迭代轮数 |
| `growth` | `[niter]` | 每轮 RR 的子空间维数（重启/增量扩增的轨迹） |
| `applied` | `[niter]` | 每次 `apply_h` 的行数（含初始猜测那一次） |
