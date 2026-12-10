# tests/data/hpsi — 矩阵自由 `Hψ` 三项算符和的 Python 基准值

本目录数据由 `tools/gen_hpsi_golden.py` 生成，供 `tests/hpsi_test.cpp` 对照。被测对象是
`include/adm/pw/hpsi.h` 的四个自由函数：

- `hpsi_kinetic` — 动能对角 `out += kinetic·ψ`（`kinetic = |G+k|²/2`，Hartree，无 FFT）；
- `hpsi_potential` — 局域势 `V(G_i−G_j)ψ_j` 经 3-pass FFT（scatter 球内 → `u_k(r)` → 乘
  `V(r)` → FFT 回 → gather）；
- `hpsi_kb` — KB 非局域项 `(1/Ω)·P·(C·(P†ψ))`（矩阵自由，`O(ng·rank)`）；
- `hpsi` — 薄 sum 驱动（三项累加，**对外覆盖语义**）。

验收见任务卡 `docs/tasks/wave-3/10-cpp-matrixfree-hpsi.md`。**内核从不物化 ng×ng**（ADR-0023）。

## 来源（provenance）

- 生成脚本：`tools/gen_hpsi_golden.py`（本仓库）。参考实现为 wave-4/01 已验收的 Python 矩阵自由
  路径 `python/adm/scf/hamiltonian.py`（`hpsi` / `hpsi_kinetic` / `hpsi_potential` / `hpsi_kb`），
  Python 侧**不**因本卡改动。
- 势的物理来源是生产装配的三项（ML 注入粒度，ADR-0023 决策 5）：`vloc` = UPF PP_LOCAL
  （`calc_vloc`，erf 尾解析扣除）、`vh` = `4πρ/|G|²`（初始原子赝密度 `calc_rho_from_atomic`）、
  `vxc` = LDA-PZ 实空间 `v_xc` 的倒空间像。三份**分开**存（`potential_vloc/vh/vxc`），另有合并的总势
  `potential_grid`。赝势取真实 `tests/data/Si.pz-n-nc.UPF`（`adm.io.read_upf`）。
- 势的表示：C++ 接口收**实空间** `V(r)`（k 无关，见 `include/adm/pw/hpsi.h` 的裁决注释），
  Python 参考收 `V(G)`。脚本对同一份 `V(G)` 两路产出（`potential_grid = fft_g_to_grid(V_g)` 喂
  C++），两边乘的是同一个 `V(r)`，故对照只差 C++ 3-pass FFT 与 pocketfft 的舍入。
- 稠密交叉（仅 `dense_small`）：`calc_kb_operator`（**已含 1/Ω**）+ `diag(kinetic)` +
  `V(G_i−G_j)`（`(triple_i − triple_j) mod ngrid` 取 `V_g`，与 `hpsi_potential` 的循环卷积口径一致）
  → 生成时自检 `dense @ ψ` 与 Python `hpsi` 的最大差 **9.155e-16**（打印在本目录生成日志里）。该矩阵
  只在基准文件里存在，**测试侧才展开**，内核永不产它。
- 生成命令（仓库根目录）：

  ```
  for P in 1 2 4; do
    micromamba run -n abk-mpi mpiexec -n $P python tools/gen_hpsi_golden.py
  done
  ```

  注：脚本在导入 `adm.scf` 的**数值子模块**时跳过该包的 `__init__`（`_load_numeric_scf`），因为
  `adm/scf/__init__.py` 会连带导入 SCF 驱动而其中 `occupation.py` 需要 scipy，而带 mpi4py 的环境
  （`abk-mpi`）没有 scipy、且装包属共享环境变更。脚本只用 numpy 数值子模块，故不伪造任何数值。

## 用例

| 用例 | cell / 截断 / 原子 | k | nband | 说明 |
|---|---|---|---|---|
| `si_gamma` | Si 金刚石 fcc 原胞（a = 5.43 Å） / 1.5 Ha / 2 原子 | Γ | 3 | Γ 球（波函数球 = 势球的 k 无关特例）、KB rank 8 |
| `si_k` | 同上 | (0.31, −0.47, 0.23) | 3 | `|G+k|²/2` 与「势项无 k 相位」、KB 的 `G+k` 自变量 |
| `si_cubic_k` | 立方惯用胞 a = 5.43 Å / 1.5 Ha / 1 原子 | (0.31, −0.47, 0.23) | 2 | 三轴等长（z 切段均匀）、单原子（逐原子相位恒 1） |
| `triclinic_k` | 三斜 `[[4.4,0,0],[0.7,5.3,0],[0.3,0.5,6.7]]` / 1.5 Ha / 1 原子 | (0.23, 0.41, −0.19) | 2 | 三轴长度全不同（抓 index 序混淆与一般取向） |
| `dense_small` | 立方惯用胞 / 0.8 Ha / 2 原子 | (0.31, −0.47, 0.23) | 2 | ng 40（`dense` = 1600 个复数），**唯一带稠密 `dense_matrix` + 全局 `wavefunction`** 的用例 |

文件名后缀 `_p<P>.txt` 的 `P` 必须与运行的 rank 数一致（`mpiexec -n P`）。

## 文件格式

键值 token 流（`%.17g` 落盘，可精确回读；复数写成 `实部 虚部` 两个 double）。用例级键在前，
随后按 `rank 0`、`rank 1`、… 排列，每个 rank 只有**本 rank** 的数据。

用例级：

| 键 | 含义 |
|---|---|
| `version` / `case` / `reference` | 格式版本 / 用例名 / `python_hpsi` |
| `ngrid` | FFT 网格 `nx ny nz`（slab 序 `[iz][iy][ix]`，x 最快） |
| `nrank` / `ns_total` | rank 数 / **球内**棒数（球外空棒不参与，见 wave-2/22） |
| `stick_len` | `[ns_total]` 每根球内棒的平面波数 |
| `stick_columns` | `[2·ns_total]` 每根棒的 `(ix, iy)`（T005 的输入） |
| `owner` | `[ns_total]` 球内棒的归属 rank（与 `FftGridRankPartition::stick_owner` 同序） |
| `nplane` | `[nrank]` z-slab 每 rank 的平面数 |
| `volume` | 晶胞体积（Bohr³，`1/Ω` 只在 KB 项里乘一次） |
| `nband` / `ng_global` | 带数 / 球内平面波总数（所有 rank 之和） |
| `k_cart` | 波矢（Bohr⁻¹，只用于核对 `|G+k|²/2`；C++ 势项接口不含 k） |
| `dense` / `dense_matrix` / `wavefunction` | 稠密 `H` 的元素个数（无则 `0`）/ `[ng_global²]` 稠密矩阵 / `[nband·ng_global]` 全局波函数（球内序） |

rank 级（`ng` 行 × `nband` 列的行主序；`g_shifted = G+k`）：

| 键 | 形状 | 含义 |
|---|---|---|
| `npt_loc` | 标量 | 本 rank 的实空间格点数 `nplane_local·nx·ny` |
| `ng` | 标量 | 本 rank 的本地系数行数 |
| `kb_rank` | 标量 | KB 投影子列数（`natom·Σ_l(2l+1)`） |
| `g_index_fft` | `[ng]` | T003 本地系数序 → FFT 工作缓冲位置 |
| `g_index_glb` | `[ng]` | 本 rank 每行在全局球内的序号（测试侧稠密交叉要用） |
| `g_shifted` | `[3·ng]` | `G+k`（Bohr⁻¹，测试侧据此独立重算 `|G+k|²/2`） |
| `coefficients` | `[nband·ng]` | 波函数系数（种子 20251206，与 rank 无关） |
| `potential_grid` | `[npt_loc]` | 合并势的 `V(r)`（实空间 slab，`fft_g_to_grid` 口径） |
| `potential_vloc` / `potential_vh` / `potential_vxc` | `[npt_loc]` | 三项分开的 `V(r)` |
| `projectors` | `[ng·kb_rank]` | `P`（wave-3/09 口径，**不含 1/Ω**） |
| `channel_coupling` | `[kb_rank²]` | `C`（**不含 1/Ω**） |
| `out_kinetic` / `out_potential` / `out_kb` / `out_hpsi` | `[nband·ng]` | Python 参考的分项与总和 |

## 判据

`tests/hpsi_test.cpp` 用 `|actual − expect| ≤ 1e-12·|expect| + 1e-12` 逐元素判（C++ 3-pass FFT
与 pocketfft 的舍入不同，非逐位）；解析用例（常势 = 动能平移）用 1e-12 相对判据。
