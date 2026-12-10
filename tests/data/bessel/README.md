# tests/data/bessel — 球 Bessel 内核的 Python 基准值

本目录数据由 `tools/gen_bessel_golden.py` 生成，供 `tests/bessel_test.cpp` 中
`BesselTest.SphericalBesselMatchesPython` / `BesselTest.TransformMatchesPython` 对照。
被测对象是 `include/adm/scf/bessel.h` 的 `calc_spherical_bessel` 与
`calc_radial_bessel_transform`，验收见任务卡 `docs/tasks/wave-3/07-cpp-radial-bessel.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_bessel_golden.py`（本仓库）。参考实现：
  `python/adm/scf/bessel.py`（Python 侧**不**因本卡改动，ADR-0022 决策 1）。
- 生成命令（仓库根目录）：

  ```
  module load abk
  for P in 1 2 4; do
    micromamba run -n abk-mpi mpiexec -n $P python tools/gen_bessel_golden.py
  done
  ```

## 文件与内容

| 文件 | 内容 |
|---|---|
| `points_p<P>.txt` | j₀ / j₁ 在 23 个自变量上的值（0、近零 <1e-8、一般、大） |
| `uniform_mesh_p<P>.txt` | 128 点线性径向网格 + `r²e^{−r}` 被积函数，10 个 q |
| `decaying_mesh_p<P>.txt` | 200 点网格 + 振荡衰减被积函数，8 个 q |
| `single_point_p<P>.txt` | 单 mesh 点 r=1.7、integrand=1（解析钉 f(q)=j_l(q·r)），10 个 q |
| `wide_q_p<P>.txt` | 64 点网格、9 个 q（含大 q·r，覆盖 j_l 的大自变量） |

## 为什么三份 P 的内容逐位相同

`calc_radial_bessel_transform` **无通信**（任务卡「无 comm 参数」）：各 rank 都用整份径向网格与
整份 `g_norm`，结果与本 rank 身份无关。故 P=1/2/4 只在 mpi4py 不同 rank 数下各生成一遍，
用「三份文件逐位相同」把「与 rank 数无关」变成可核验的事实。

## 近零 q 的取值（重要）

近零 q 取 `1e-12`，不是 `1e-9…1e-8`：Python 参考的 j₁ 只在 `|x| < 1e-8` 走精确的 `x/3` 分支，
稍大的 x 用 `sin(x)/x² − cos(x)/x`（两个 ~1/x 的项相减，参考自身带 ~ε/x 的相消误差）。
取 `q·r_max ≤ 8e-12` 才能保证参考在近零处也精确。`points_p<P>.txt` 中 l=1 的小 x 点因此
在测试侧按 `ε/x` 的绝对地板判定（见 `tests/bessel_test.cpp` 注释），小 x 的真值精度另由
级数（j₁ ≈ x/3）与 `std::sph_bessel` 交叉兜底。

## 格式

纯 token 流，数值 `%.17g` 落盘、可精确回读。变换文件键序：
`version / reference / case / nmesh / mesh_radius / integrand / npt / g_norm / angle 0 / transform / angle 1 / transform`；
逐点文件键序：`version / reference / npoint / arguments / angle 0 / bessel / angle 1 / bessel`。
