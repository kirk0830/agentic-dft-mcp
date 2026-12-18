# tests/data/fft_transpose — slab↔stick 转置的 Python 基准值

本目录数据由 `tools/gen_fft_transpose_golden.py` 生成，供
`tests/fft_transpose_test.cpp :: FftTransposeTest.MatchesPythonReferenceBitwise` 逐位对照。
被测对象是 C++ 转置 `include/adm/fft/fft_transpose.h`
（`transpose_slab_to_stick` / `transpose_stick_to_slab`），验收见任务卡
`docs/tasks/wave-3/01-cpp-fft-transpose.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_fft_transpose_golden.py` 已随 `planewave_mpi` 退休（ADR-0061）移入仓外
  隔离区 `~/data/adm-legacy-quarantine-2026-12-18/tools/gen_fft_transpose_golden.py`
  （判据 B：golden 值本质来自并行参考 `planewave_mpi` 的转置，无独立串行参考）。
  **本目录 golden 冻结为历史参考**，不再可再生；ctest 回归保护不丢。
- 生成依据（历史记录）：Python 参考实现 `python/adm/scf/planewave_mpi.py`
  （`decompose_slab` / `decompose_sticks` / `transpose_slab_to_stick` /
  `transpose_stick_to_slab` / `_balanced_owner`），即 wave-2/22 的串并行转置对照基线。
  Python 侧**不**因本波次改动。
- 生成命令（**已冻结，仅历史存档，不再可执行**；在仓库根目录）：

  ```
  module load abk
  micromamba run -n abk-mpi python tools/gen_fft_transpose_golden.py
  ```

  脚本用 `mpi4py` 在 `P=1/2/4` 上真实跑一遍 Python 转置，各自随机数种子为
  `SEED + 1000*P + irank`，rank 0 汇总后按文件写出。

## 用例清单

| 文件 | 网格 (nx×ny×nz) | ns_total | P | 覆盖点 |
|---|---|---|---|---|
| `grid4x3x5_p{1,2,4}.txt` | 4×3×5 | 5 | 1/2/4 | x 与 z 尺寸不等（抓 x 最快/z 最快混淆）；z 切段不均匀（P=2 为 3+2、P=4 为 2+1+1+1），棒归属也有 rank 拿到 2 根 |
| `zero_stick_p{1,2,4}.txt` | 3×3×4 | 2 | 1/2/4 | P=4 的 `owner = 1 0`，rank 2、3 一根球内棒都没有（零棒 rank 仍须进 alltoallv） |
| `si_tiny_p4.txt` | 9×9×9 | 7 | 4 | 真实 Si 金刚石结构（0.6 Ha 截断）的球内棒集合，P=4 且 `owner = 0 1 2 3 1 2 3`（棒数 7 不整除 4） |

zero-plane rank（某个 rank 一个 z 平面都分不到）没有单独造例：所有用例都保持
`nz ≥ P`，因为真实计算里 `nz < P` 的划分本就不该用于三维 FFT 分解
（`nplane[ip] == 0` 时该 rank 不参与 slab 方向，属上层调度问题，不在本转置原语的验收范围）。

`si_tiny` 只生成 P=4 一份：用途是“真实球内棒形状 + 多 rank”，不需要全 P 覆盖。

## 容差

**零容差（逐位相等）**。转置是纯数据搬移，不做任何浮点运算
（Python 侧 `copy`/`reshape`，C++ 侧 `std::copy_n`），因此基准值是**精确可往返**的：

- 数值以 `%.17g` 写出（double 的 17 位有效数字足以精确往返二进制值）；
- 测试侧用 `std::strtod` 解析后做 `==` 比较，`max|Δ|` 必须为 `0.0`。
  见 `FftTransposeTest.RoundTripKeepsSlabInsideColumns` /
  `RoundTripKeepsStickValues` / `MatchesPythonReferenceBitwise`。

如果这里出现非零差（哪怕 1 ULP），说明实现不是纯重排（例如经过了一次浮点运算、或
索引出现错位），按任务卡要求应停止并定位，**不得**放宽容差。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>
ngrid <nx> <ny> <nz>
nrank <P>
ns_total <球内棒数>
stick_len <每根球内棒的 |G| 个数，按全局棒序号升序>
stick_columns <每根棒 2 个 int：ix iy，按全局棒序号升序>
owner <每根棒的归属 rank，按全局棒序号升序>
nplane <每个 rank 分到的 z 平面数>
rank <r>
slab_in  <count> <re> <im> <re> <im> ...
stick_out <count> <re> <im> ...
stick_in  <count> <re> <im> ...
slab_out  <count> <re> <im> ...
rank <r+1>
...
```

计数值与数组长度约定：

- `slab_in` / `slab_out` 长度 = `nplane[r] * nx*ny`，布局 `[kplane][iy][ix]`（x 最快）；
- `stick_in` / `stick_out` 长度 = `ns_per_rank[r] * nz`，布局 `[local_stick][iz]`；
- 全局棒序号 = `ix*ny + iy`（与 Python `_block_index` / T003 `g_index_grid` 一致），
  **不是** numpy C 序的 `iz` 最快；测试里比较前已按此显式换算（wave-2/22 §3.16 的坑）。

`stick_len` / `owner` / `nplane` 三个头字段也参与断言：C++ 的
`build_fft_partition_balanced` 必须与 Python `_balanced_owner` 作出**完全相同**的
棒归属与 z 切段，否则说明两边排序/并列打破规则已漂移。
