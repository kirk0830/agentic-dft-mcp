# tests/data/vh — G 空间对角场 + Hartree 势内核的 Python 基准值

本目录数据由 `tools/gen_vh_golden.py` 生成，供
`tests/potential_test.cpp :: PotentialTest.MatchesPythonReference`（及解析用例）对照。被测对象是
`include/adm/scf/potential.h` 的 `calc_g_squared_kinetic` 与 `calc_vhartree`，验收见任务卡
`docs/tasks/wave-3/04-cpp-g2-kinetic-vhartree.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_vh_golden.py`（本仓库），`reference` 恒为 `python_calc_vhartree`。
- 参考实现：`python/adm/scf/planewave.py::enumerate_planewaves`（`reciprocal = 2π·inv(cell).T`、
  `g_cart = triples @ reciprocal`、`g2 = |g_cart|²`、`kinetic = g2/2`）与
  `python/adm/scf/potential.py::calc_vhartree`（`vh = 4πρ/|G|²`，`G=0 → 0`）。Python 侧**不**因本卡改动。
- 生成命令（仓库根目录；纯串行，一次生成全部 P；生成器已切除 MPI 参考，串行再生可用，
  ADR-0061）：

  ```
  micromamba run -n abk-py python tools/gen_vh_golden.py
  ```
- 只有**索引划分**与 rank 有关（串行划分表，与 wave-3/02/03 同一份 T005 输入；划分数学来自
  `adm.session._mpi.layout_math`，见 `tools/golden_partition.py`，`planewave_mpi` 已退休）；
  `g_cart / g2 / kinetic / rho_g / vh_g` 都是逐 G 的量，故按全局球内数组算一次、再取本 rank 局部
  系数序（`ig2isz` 升序）的子集。`miller` 是有符号整数指标 `(h,k,l)`（FFT 频率序），
  **不是**网格下标——`calc_g_squared_kinetic` 用它做 `M @ reciprocal`。

## 用例清单

| 文件 | cell | 截断 (Ha) | ng（全局） | P | 覆盖点 |
|---|---|---|---|---|---|
| `cubic_p{1,2,4}.txt` | 8·I Bohr | 2.0 | 81 | 1/2/4 | 简单立方解析 `\|G\|²=(2π/a)²(h²+k²+l²)`；含 G=0 |
| `si_fcc_p{2,4}.txt` | Si 金刚石 a=5.43 Å | 0.6 | 9 | 2/4 | 真实体系、小球（多 rank 各持少量 G） |
| `triclinic_p{1,2,4}.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` Bohr | 1.5 | — | 1/2/4 | **非对称** cell，抓 `2π·inv(cell).T` 的转置约定（对称 cell 抓不到） |

## 容差

不要求逐位相等（numpy `matmul`/`einsum` 的求和路径与被测代码的顺序累加不同）。判据相对差
`max|Δ| / max(1, max|期望|) <= 1e-12`（`GOLDEN_TOL`）。实测（P=1/2/4）：`g_cart` 与 `vh_g` 逐位
相同，`g_squared` / `kinetic` 相对差 `<= 1.2e-16`。超差说明 `M @ reciprocal` 的分量顺序、
`reciprocal` 转置约定、`4π` 因子或 `G=0` 判据有实质错误，应停止定位，不得放宽容差。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>
reference python_calc_vhartree
ngrid <nx> <ny> <nz>
nrank <P>
ns_total <球内棒数>
stick_len <每根球内棒的 |G| 个数，按全局棒序号升序>
stick_columns <每根棒 2 个 int：ix iy，按全局棒序号升序>
owner <每根棒的归属 rank，按全局棒序号升序>
nplane <每个 rank 分到的 z 平面数>
cell <9 个 double，行主序，Bohr>
cutoff <截断 Hartree>
reciprocal <9 个 double，行主序 b_i，Bohr⁻¹>
rank <r>
ng <本 rank 本地系数个数>
g_index_fft <count> <int> ...              # T003：倒空间位置 = local_row*nz + iz
miller <3*ng> <int> ...                    # 本地系数序的 (h,k,l)，FFT 频率序
g_cart <3*ng> <double> ...                 # 本地系数序的 G 笛卡尔分量（Bohr⁻¹）
g_squared <ng> <double> ...                # |G|²（Bohr⁻²）
kinetic <ng> <double> ...                  # |G|²/2（Hartree）
rho_g <ng> <re> <im> ...                   # 本 rank 球内密度系数（Bohr⁻³）
vh_g <ng> <re> <im> ...                    # 参考 vh（Hartree），G=0 处为 0
rank <r+1>
...
```
