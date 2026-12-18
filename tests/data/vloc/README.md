# tests/data/vloc — 局域赝势内核的 Python 基准值

本目录数据由 `tools/gen_vloc_golden.py` 生成，供 `tests/vloc_test.cpp` 中对 Python 参考的对照。
被测对象是 `include/adm/scf/potential.h` 的 `calc_vloc`（UPF 局域赝势的倒空间值：
长程 `−Z/r` 尾解析扣除 + 单位权重结构因子 + 有限的 `G=0` 分量 α_Z），
验收见任务卡 `docs/tasks/wave-3/08-cpp-vloc.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_vloc_golden.py`（本仓库）。参考实现：
  `python/adm/scf/potential.py::calc_vloc`（Python 侧**不**因本卡改动，ADR-0017）。
- 径向数据：`tests/data/Si.pz-n-nc.UPF` 经 `adm.io.read_upf` 解析——
  `mesh.r` / `mesh.rab`（Bohr）、`local`（PP_LOCAL，Ry 已在 I/O 边界换算成 Hartree）、
  `header.z_valence`。故被测量含真实赝势的芯区结构与大 r 的裸库仑尾（短程化针对它）。
- 生成命令（仓库根目录；纯串行，一次生成全部 P；生成器已切除 MPI 参考，串行再生可用，
  ADR-0061）：

  ```
  micromamba run -n abk-py python tools/gen_vloc_golden.py
  ```

## 文件与内容

| 文件 | 内容 |
|---|---|
| `si_triclinic_p<P>.txt` | 三斜 cell（4.0/0.6/5.0/0.2/0.4/6.5 Bohr）+ 3 个一般位置原子 + UPF，截断 6 Ha（93 个 G） |
| `si_diamond_p<P>.txt` | Si 金刚石 fcc（a=5.43 Å）+ 2 原子，截断 4 Ha |
| `single_at_origin_p<P>.txt` | 单原子在原点（S(G) ≡ 1）、简单立方 8 Bohr，截断 2 Ha |
| `zero_wavevector_only_p<P>.txt` | 极小球（只有 G=0，1 个系数）——专测 α_Z，P=2/4 时有零本地系数 rank |

每个文件含：`nrank` / `natom` / `cell` / `cutoff` / `atom_positions` / `volume` /
`valence_charge` / `nmesh` / `grid_radius` / `grid_weights` / `local_radial`（与 rank 无关，
各 rank 复制），以及逐 rank 的 `ng` / `g_squared` / `structure_factor` / `vloc_g`（本地子集）。
数值 `%.17g` 落盘，可精确回读。

## 为什么按 rank 切分

`g_squared` / `S(G)` / `V_loc(G)` 都是逐 G 的量，按串行划分表的局部系数序（`ig2npt`）切分
（与 wave-3/02–07 同一份 T005 输入；划分数学来自 `adm.session._mpi.layout_math`，见
`tools/golden_partition.py`；`planewave_mpi` 已按 ADR-0061 退休）。内核无通信，各 rank 的
结果不依赖本进程的 rank 身份——测试在每个进程上验证**所有 rank** 的切片正是为了钉住这点。
