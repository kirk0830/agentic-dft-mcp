# tests/data/fft_kernel — 3-pass FFT 内核的 Python 基准值

本目录数据由 `tools/gen_fft_golden.py` 生成，供
`tests/fft_kernel_test.cpp :: FftKernelTest.MatchesPythonReference` 对照。
被测对象是 C++ 单带 3-pass FFT 内核 `include/adm/fft/fft_kernel.h`
（`fft_grid_to_g` / `fft_g_to_grid`），验收见任务卡
`docs/tasks/wave-3/02-cpp-3pass-fft.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_fft_golden.py` 已随 `planewave_mpi` 退休（ADR-0061）移入仓外隔离区
  `~/data/adm-legacy-quarantine-2026-12-18/tools/gen_fft_golden.py`（判据 B：golden 值本质来自
  并行参考，无独立串行参考）。**本目录 golden 冻结为历史参考**，不再可再生；ctest 回归保护不丢。
- 两类参考实现（`reference` 头字段标明；历史记录）：

  | `reference` | Python 侧 | 用途 |
  |---|---|---|
  | `mpi` | `python/adm/scf/planewave_mpi.py`（wave-2/22）`fft_grid_to_g_mpi` / `fft_g_to_grid_mpi` | 与并行参考同一 slab/z-pencil 分布、同一 3-pass 变换序 ⇒ 硬门「C++ == Python mpi FFT ~1e-12」 |
  | `serial` | `python/adm/scf/planewave.py` `fft_grid_to_g` / `fft_g_to_grid` | 只用于单轴分项用例（另两轴长度为 1，1D 变换退化为恒等） |

  Python 侧**不**因本波次改动。
- 生成命令（**已冻结，仅历史存档，不再可执行**；在仓库根目录，P 必须与文件后缀一致）：

  ```
  module load abk
  for P in 1 2 4; do
    micromamba run -n abk-mpi mpiexec -n $P python tools/gen_fft_golden.py
  done
  ```

  并行参考的随机数种子为 `SEED + 1000*P + irank`（各 rank 本地各自随机）；
  串行参考的场与 G 向量是**全局**的（种子与 rank 无关），逆向基准用 `allreduce` 把各 rank
  的 G 切片合成全局向量后再做一次串行 `fft_g_to_grid`——这与分布式语义（每个 rank 的棒
  经 alltoallv 合成到所有 rank 的 slab）等价，不能只填本 rank 一份。

## 用例清单

| 文件 | 网格 (nx×ny×nz) | ns_total | P | reference | 覆盖点 |
|---|---|---|---|---|---|
| `grid4x3x5_p{1,2,4}.txt` | 4×3×5 | 5 | 1/2/4 | mpi | 三轴长度全不同（抓 x 最快/z 最快混淆）；z 切段不均匀；plan 的 rank=2 平面内批与 z 批都被真值约束 |
| `zero_stick_p{2,4}.txt` | 3×3×4 | 2 | 2/4 | mpi | P=4 时 rank 2、3 一根球内棒都没有（零棒 rank 仍须进 alltoallv，且其输出合法为空） |
| `si_tiny_p{2,4}.txt` | 9×9×9 | 7 | 2/4 | mpi | 真实 Si 金刚石结构（0.6 Ha 截断）的球内棒集合，棒数 7 不整除 P |
| `axis_x_p1.txt` | 8×1×1 | 8 | 1 | serial | 只剩 x 轴（y/z 退化） |
| `axis_y_p1.txt` | 1×6×1 | 6 | 1 | serial | 只剩 y 轴（rank=1 无法单独批 y 的那一维；由 rank=2 平面内批覆盖） |
| `axis_z_p{1,2,4}.txt` | 1×1×8 | 1 | 1/2/4 | serial | 只剩 z 轴；P>1 时同时覆盖 `howmany = ns_local` 的 z 批与 z 切段（P=2/4 有零棒 rank） |

单轴用例只在 `(nx,1,1)` / `(1,ny,1)` / `(1,1,nz)` 三种退化网格上与串行 numpy 比对：
这些网格上 slab 展平序 `[iz][iy][ix]`（x 最快）与串行 `reshape(nx,ny,nz)` 的 C 序
（z 最快）**恰好重合**，生成脚本里对此有断言。一般网格不能直接这样比
（`docs/design/python-scf-flow.md` §3.16 的索引序陷阱），故一般网格只对 mpi 参考。

## 容差

**不要求逐位相等**：FFTW 与 pocketfft 的舍入路径不同。判据取相对差
`max|Δ| / max(1, max|期望|) <= 1e-12`（`GOLDEN_TOL`），实测（P=1/2/4，正向与逆向）：

- 正向 `max|Δ| <= 1.2e-16`，相对 `<= 1.2e-16`；
- 逆向 `max|Δ| <= 5.5e-15`，相对 `<= 5.0e-16`。

若出现超差，说明变换序、归一化或索引序有实质错误，按任务卡要求应停止并定位，
**不得**放宽容差。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>
reference <mpi|serial>
ngrid <nx> <ny> <nz>
nrank <P>
ns_total <球内棒数>
stick_len <每根球内棒的 |G| 个数，按全局棒序号升序>
stick_columns <每根棒 2 个 int：ix iy，按全局棒序号升序>
owner <每根棒的归属 rank，按全局棒序号升序>
nplane <每个 rank 分到的 z 平面数>
rank <r>
npt_loc <本 rank slab 长度>
ng <本 rank 本地系数个数>
slab_in   <count> <re> <im> <re> <im> ...
g_out     <count> <re> <im> ...
g_in      <count> <re> <im> ...
slab_out  <count> <re> <im> ...
g_index_fft    <count> <int> ...   # T003：倒空间位置 = local_row*nz + iz
g_index_grid   <count> <int> ...   # 实空间位置 = (iz*ny + iy)*nx + ix（x 最快）
g_index_glb    <count> <int> ...   # 全局球内序号
g_miller_index <count> <int> ...   # 三元组 ix iy iz，长度 3*ng
rank <r+1>
...
```

计数值与数组长度约定：

- `slab_in` / `slab_out` 长度 = `nplane[r] * nx*ny`，布局 `[kplane][iy][ix]`（x 最快）；
- `g_out` / `g_in` 长度 = 本 rank 本地系数个数（球内、且该棒的 owner 是本 rank）；
- 全局棒序号 = `ix*ny + iy`（与 Python `_block_index` / T003 `g_index_grid` 一致），
  **不是** numpy C 序的 `iz` 最快。

`stick_len` / `owner` / `nplane` 三个头字段也参与断言：C++ 的 `build_fft_partition_balanced`
必须与 Python `_balanced_owner` 作出**完全相同**的棒归属与 z 切段。
