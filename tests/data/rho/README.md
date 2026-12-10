# tests/data/rho — 实空间密度内核的 Python 基准值

本目录数据由 `tools/gen_rho_golden.py` 生成，供
`tests/rho_test.cpp :: RhoTest.MatchesPythonReference` 对照。被测对象是 C++ 单 k 逐带密度内核
`include/adm/scf/rho.h`（`calc_rho_from_wfc`），验收见任务卡
`docs/tasks/wave-3/03-cpp-density-kernel.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_rho_golden.py`（本仓库），`reference` 恒为 `serial_rho`。
- 参考实现：`python/adm/scf/density.py::calc_rho_from_wfc`（`ρ=Σ_i f_i|ψ_i|²`、
  `ψ=fft_g_to_grid/√volume`）。Python 侧**不**因本波次改动。
- 生成命令（仓库根目录，P 必须与文件后缀一致）：

  ```
  module load abk
  for P in 1 2 4; do
    micromamba run -n abk-mpi mpiexec -n $P python tools/gen_rho_golden.py
  done
  ```

  全局球内系数种子固定（与 rank 无关），各 rank 只持有 `g_index_glb` 指定的那几列；
  所有 rank 的切片合起来是同一物理波函数。
- **索引序陷阱**（`docs/design/python-scf-flow.md` §3.16）：Python 串行 `reshape(nx,ny,nz)`
  C 序 z 最快、C++ slab `[iz][iy][ix]` x 最快。ρ 是逐格点实数量，故按存储序换序
  （`reshape(nx,ny,nz).transpose(2,1,0).ravel()`）后按 rank 的 z 区间切 slab。

## 用例清单

| 文件 | 网格 (nx×ny×nz) | nband | 占据数 | P | 覆盖点 |
|---|---|---|---|---|---|
| `grid4x3x5_p{1,2,4}.txt` | 4×3×5 | 3 | 2 / 1.3 / 0 | 1/2/4 | 三轴长度全不同（抓 x/z 序混淆）；含占据 0 的带（不贡献）与部分占据带；z 切段不均 |
| `zero_stick_p{2,4}.txt` | 3×3×4 | 2 | 1 / 0.7 | 2/4 | P=4 时有零棒 rank（仍逐带进 alltoallv，其 rho 由其他 rank 的棒合成） |
| `si_tiny_p{2,4}.txt` | 9×9×9 | 1 | 2 | 2/4 | 真实 Si 金刚石结构（0.6 Ha 截断），单带闭壳层；棒数 7 不整除 P |

## 容差

不要求逐位相等（FFTW vs pocketfft 舍入路径不同）。判据相对差
`max|Δ| / max(1, max|期望|) <= 1e-12`（`GOLDEN_TOL`）。实测（P=1/2/4）：
最大绝对差 `<= 1.4e-15`、相对 `<= 1.4e-15`。超差说明 §√volume 因子、占据加权、
索引序或逐带集合进有实质错误，应停止定位，不得放宽容差。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>
reference serial_rho
ngrid <nx> <ny> <nz>
nrank <P>
ns_total <球内棒数>
stick_len <每根球内棒的 |G| 个数，按全局棒序号升序>
stick_columns <每根棒 2 个 int：ix iy，按全局棒序号升序>
owner <每根棒的归属 rank，按全局棒序号升序>
nplane <每个 rank 分到的 z 平面数>
volume <晶胞体积，Bohr³>
nband <能带数>
occupation <nband 个 double 占据数>
rank <r>
npt_loc <本 rank slab 长度>
ng <本 rank 本地系数个数>
g_index_fft <count> <int> ...              # T003：倒空间位置 = local_row*nz + iz
wfc <nband*ng> <re> <im> ...               # 行主序 (nband, ng)，行内 = 本地系数序（g_index_fft 序）
rho <npt_loc> <double> ...                 # 本 rank 的 ρ slab（Bohr⁻³），[kplane][iy][ix] x 最快
rank <r+1>
...
```
