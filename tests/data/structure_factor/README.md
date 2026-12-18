# tests/data/structure_factor — 离子结构因子内核的 Python 基准值

本目录数据由 `tools/gen_structure_factor_golden.py` 生成，供
`tests/structure_factor_test.cpp :: StructureFactorTest.MatchesPythonReference`（及解析用例，
见该文件的其余 TEST）对照。被测对象是 `include/adm/scf/structure_factor.h` 的
`calc_structure_factor`，验收见任务卡 `docs/tasks/wave-3/06-cpp-structure-factor.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_structure_factor_golden.py`（本仓库），`reference` 恒为
  `python_calc_structure_factor`。
- 参考实现：`python/adm/scf/potential.py::calc_structure_factor`
  （`np.exp(-1j * (g_cart @ atom_positions.T)).sum(axis=1)`）。
  Python 侧**不**因本卡改动。
- 生成命令（仓库根目录；纯串行，一次生成全部 P；生成器已切除 MPI 参考，串行再生可用，
  ADR-0061）：

  ```
  micromamba run -n abk-py python tools/gen_structure_factor_golden.py
  ```
- 与本 rank 有关的只有**索引划分**（串行划分表，与 wave-3/02–05 同一份 T005 输入；划分数学
  来自 `adm.session._mpi.layout_math`，见 `tools/golden_partition.py`，`planewave_mpi` 已退休）：
  `g_cart` 是逐 G 的量，故按全局球内数组算一次、再取本 rank 局部系数序
  （`ig2isz` 升序）的子集；`S(G)` 只依赖该局部 `g_cart` 与原子位置，故参考值就是
  「Python 对同一局部 `g_cart` 的输出」。原子位置与 rank 无关，文件里只存一份。
- 相位约定：`S(G) = Σ_a e^{−iG·R_a}`（**负号**），与 `ρ(G) = (1/Ω)∫ρ e^{−iG·r}` 一致；
  单位权重（每个原子贡献 1，不乘 `z_valence`）；`G=0` 处 `S(0) = natom`。

## 用例清单

| 文件 | cell | 截断 (Ha) | natom | 球内 ng（P=1） | 覆盖点 |
|---|---|---|---|---|---|
| `single_atom_p{1,2,4}.txt` | 8·I Bohr | 2.0 | 1 | 81 | 单原子在**非对称一般位置**（0.37,−1.13,2.71）：`\|S\|≡1`、相位 −G·R |
| `si_diamond_p{1,2,4}.txt` | Si 金刚石 a=5.43 Å | 0.6 | 2 | 9 | 真实体系、小球（多 rank 各持少量 G） |
| `triclinic_asym_p{1,2,4}.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` Bohr | 1.5 | 3 | 11 | **三斜 cell + 非对称分数坐标**：抓相位符号与 G·R 点积序（对称 cell 抓不到） |
| `small_sphere_p{1,2,4}.txt` | 同上三斜 cell | 0.05 | 3 | 1 | 球内只有 G=0 ⇒ P=2/4 出现**零本地系数 rank**（空本地集路径） |

## 容差

不要求逐位相等（numpy 的 `exp(...).sum(axis=1)` 与本实现的逐原子顺序累加求和路径不同）。
判据相对差 `max|Δ| / max(1, max|期望|) <= 1e-12`（`GOLDEN_TOL`）。实测（P=1/2/4）：
最大绝对差 `<= 8.9e-16`（相对 `<= 4.5e-16`），即 ~1e-16。超差说明相位符号（应为 `e^{−iG·R}`）、
`g_cart·R` 点积分量序、单位权重（误乘电荷 Z）或 `G=0` 处理有实质错误，应停止定位，
不得放宽容差。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>
reference python_calc_structure_factor
nrank <P>
natom <原子数>
cell <9 个 double，行主序，Bohr>
cutoff <截断 Hartree>
atom_positions <3*natom 个 double ...>    # 笛卡尔坐标（Bohr），与 rank 无关
rank <r>
ng <本 rank 本地系数个数，可为 0>
g_cart <3*ng> <double> ...                # 本地系数序的 G 笛卡尔分量（Bohr⁻¹）
structure_factor <ng> <re> <im> ...       # 参考 S(G)（无量纲），G=0 处为 natom + 0i
rank <r+1>
...
```
