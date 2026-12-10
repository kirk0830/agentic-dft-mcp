# tests/data/stress — 解析应力三项的 Python 有限差分 + 解析双基准

本目录数据由 `tools/gen_stress_golden.py` 生成，供 `tests/stress_test.cpp` 使用：

- `StressGoldenTest.MatchesAnalyticAndFiniteDifference` — 三项各自对**同一份数据**的
  numpy 解析值与**独立前向有限差分**值双重对照；
- `StressTraceTest.TraceIdentitiesAndVolumeScaling` — 迹等式与体变 FD 交叉；
- `StressAnchorTest.*` / `StressReductionTest.*` / `StressGuardTest.*` /
  `StressMemoryTest.*` — 锚点、归约、守卫、零分配（不读数据文件或只读一个用例）。

被测对象是 `include/adm/scf/stress.h` 的 `calc_stress_kinetic` / `calc_stress_hartree` /
`calc_stress_xc`，以及原语 `calc_strain_coupling_6`。验收见任务卡
`docs/tasks/backlog/BL-stress-analytic-01.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_golden.py`（本仓库，串行 numpy），`reference` 恒为
  `python_stress_term_finite_difference`。
- 复用的 Python 参考：`adm.scf.planewave.enumerate_planewaves` /
  `enumerate_planewaves_at_k`（G 球枚举，与 C++ `enumerate_planewaves` 同一截断定义）、
  `adm.scf.potential.calc_exc_vxc_lda_pz`（PZ1981 的 ε_xc，仅用于生成 XC 能量）。
- Python 侧**不**因本卡改动。特别注意：本生成器**不复用** `python/adm/scf/stress.py` 的
  `calc_strain_tensor`，原因见下节「非对角差分约定」。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  micromamba run -n abk-py python tools/gen_stress_golden.py
  ```

  生成器固定 `SEED = 20261206`，同一 numpy 版本下输出逐字节可复现（已用 sha256 验证）。

## 为什么是「逐分项独立 FD」而不是 `stress.py` 的总应力

`python/adm/scf/stress.py` 把七项（动能、Hartree、XC、局域、KB 非局域、Ewald、NLCC）的
12 次 SCF 揉进一个总能量，**无法逐分项验证**；本卡只实现三项，总应力也还不可比。故本目录对
三项各写独立的前向差分（能量函数只含该项），并固定参考胞的
`{f_nk, ψ(G), ρ(G), ρ(r), v_xc(r)}` 与 G 集合，只让

```
G(ε) = (1+ε)^{-T} G,   Ω(ε) = Ω₀·det(1+ε),   ρ(ε) = ρ/det(1+ε)   （S_e = Ωρ 应变不变量）
```

仿射变形。这与 C++ 三项的公式**严格同源**：

```
E_kin(ε) = Σ_n f_n · ½ · Σ_G |c_nG|² |q(ε)|²,                 q = G + k
E_H(ε)   = 2πΩ(ε) · Σ_{G≠0} |ρ(ε)|² / |G(ε)|²                   （Hartree，e2 = 1）
E_xc(ε)  = Ω(ε)/npt · Σ_r ε_xc(ρ_r/det) · (ρ_r/det)              （PZ ε_xc，价密度稀释）
```

## 非对角差分约定（重要）

任务卡公式对应**矩阵元导数** `∂/∂ε_ij`（对称应变，i≠j 时 ε_ij = ε_ji），其唯一原语是
`∂|G+k|²/∂ε_ij = −2 q_i q_j`。数值 FD 必须与之一致，即**每边写 strain/2**、再除 `2·strain`：

```
ε_ij = ε_ji = strain/2,   σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)
```

这正是 ASE `ase.stress.calculate_numerical_stress` 的约定（`±0.5·eps` per entry，除
`2·eps`；已对 ASE 3.30.0 源码核实）。

**已修复（BL-stress-py-voigt-fix，2026-12-06）**：`python/adm/scf/stress.py::calc_strain_tensor`
曾对非对角分量写 `ε_ij = ε_ji = h` 再除 `2h`（对称方向 `(ε_ij+ε_ji)/2` 的导数，等于矩阵元
导数的 **2 倍**，非对角与任务卡公式有精确 2× 差异；对角与迹不受影响）。现该函数改为半格
`ε_ij = ε_ji = h/2` 除 `2hΩ`，得矩阵元导数 `σ_ij`（真张量分量），与本 golden FD（ASE 半格）
+ C++ 解析应力**同口径**；原全格 2× bug 已纠正。本卡 FD 基准仍独立实现上面的半入口径，不依赖该函数。

## 用例清单

| 文件 | cell（Bohr） | cutoff (Ha) | k 点 | nband | ng | npt | Ω (Bohr³) | 用途 |
|---|---|---|---|---|---|---|---|---|
| `cubic_random.txt` | `8·I` | 6 | 0 | 4 | 365 | 512 | 512 | 一般随机系数/密度；立方对称但数据不人为对称 |
| `cubic_symmetric.txt` | `8·I` | 6 | 0 | 4 | 365 | 512 | 512 | 人为对称（`|c|²` 均匀、ρ 按壳层），抓「对角相等 + 非对角精确 0」 |
| `triclinic_general.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 4 | (0.31,−0.47,0.23) | 4 | 49 | 512 | 130 | 三斜 + k≠0，抓 `(1+ε)^{-T}` 转置约定与 q=G+k |

`|c_nG|²` 与 `ρ(G)` 由固定种子生成后统一缩放到温和量级（随机 ψ 归一、ρ 幅度 0.02；对称
用例 ρ 幅度 0.1），使三项应力都在 O(0.01–1) Hartree/Bohr³，避免大数相减吞掉 FD 信号。
XC 的实空间 slab（`npt = 512`）取平滑正密度（0.75–1.25 Bohr⁻³），`v_xc` 由 PZ 参考给出。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定：

```
version 1
case <name>
reference python_stress_term_finite_difference
impose_cubic 0|1
nband <nb>
ng <ng>
npt <npt>
volume <Ω>
cutoff <Ha>
fd_step <h>
kpoint 3 kx ky kz
g_cart <3·ng> <Gx Gy Gz>...
psi <2·nb·ng> <Re Im>...          # 行主序 [ib*ng + ig]
occupation <nb> <f_n>...
rho_g <2·ng> <Re Im>...
rho_slab <npt> <ρ_r>...
vxc_slab <npt> <v_xc,r>...
exc_energy <E_xc>
hartree_energy <E_H>
vxc_rho_integral <∫v_xc·ρ_val dr>
analytic_kinetic 6 <Voigt 6>
fd_kinetic 6 <Voigt 6>
analytic_hartree 6 <Voigt 6>
fd_hartree 6 <Voigt 6>
analytic_xc 6 <Voigt 6>
fd_xc 6 <Voigt 6>
trace_fd_kinetic <Tr via 体变 FD>
trace_fd_hartree <Tr via 体变 FD>
trace_fd_xc <Tr via 体变 FD>
```

Voigt 序与 C++ `STRAIN_COMPONENTS` 及 Python 一致：`xx, yy, zz, yz, xz, xy`。
`analytic_*` 是 numpy 按 C++ 同一公式算出的解析值（只差求和顺序）；`fd_*` 是上面的中心
差分；`trace_fd_*` 是 `(E(h·I) − E(−h·I))/(2hΩ₀)` 的独立体变交叉。

## 并行切分（P = 1/2/4 共用一份文件）

文件只存**全局**数组，C++ 测试对每个 rank `r`（共 `P`）取半开块

```
[ total·r/P,  total·(r+1)/P )
```

- G 行：`g_cart` / `psi` 的列 / `rho_g` —— 动能与 Hartree 的本 rank 输入；
- 实空间 slab：`rho_slab` / `vxc_slab` —— XC 的本 rank 输入。

三项内核各自把本地部分和 allreduce（动能/Hartree 6 分量；XC 的 `∫v_xcρ` 标量），故任一 P 下
结果应与 P=1 一致。`ng = 365` 不被 4 整除（91/91/91/92），`npt = 512` 可整除，两者都覆盖。

## 容差

C++ 判据：`|actual − expected| <= tol · max(1, |expected|)`。

| 对照 | tol | 依据 |
|---|---|---|
| `analytic_*` | `1e-12` | 同一公式、不同求和顺序的舍入；实测差 0（浮点逐位或 1 ulp） |
| `fd_*` | `1e-6` | 中心差分截断 + 能量求和的舍入，实测最大偏差见下表（留 ~6× 余量） |
| 锚点（构造解析） | `1e-12` | 均匀电子气/±e_i 最小集，只有求和舍入 |
| 立方对称 | `1e-12` | 对称数据下非对角为 0、对角相等（解析值 ~1e-20） |

实测 `max|analytic − fd|`（`h = 1e-3`，固定 G 集合）：

| 用例 | kinetic | hartree | xc |
|---|---|---|---|
| `cubic_random` | 4.71e-08 | 7.26e-08 | 1.31e-07 |
| `cubic_symmetric` | 4.74e-08 | 1.53e-07 | 1.31e-07 |
| `triclinic_general` | 1.42e-07 | 4.37e-08 | 1.31e-07 |

XC 的偏差在三例中相同（1.31e-07），因为它只依赖同一份 `rho_slab`；其余差异来自 G/k 与
随机系数的量级。任务卡建议硬截断用 `h = 1e-2`：若 FD 时**重枚举** G 球，壳层跳变会让能量
不光滑、1e-3 被污染；本生成器**保持参考 G 集合**不重枚举（能量对应变光滑），故 1e-3 的
截断误差远小于 1e-4，无需放大步长。
