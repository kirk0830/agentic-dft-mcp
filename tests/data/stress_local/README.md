# tests/data/stress_local — 局域赝势应力项（report ②）的 Python 有限差分 + 解析双基准

本目录数据由 `tools/gen_stress_local_golden.py` 生成，供 `tests/stress_local_test.cpp` 使用：

- `Golden/LocalGoldenTest.*` — `calc_stress_local` 对**同一份数据**的 numpy 解析值与
  **独立前向有限差分**值双重对照（3 个用例参数化）；
- `LocalSignPinningTest.*` — report 的未定项「type3 减 / 库仑加」相对符号的钉死证据；
- `DerivativeKernelAnchorTest.*` — `calc_vloc_derivative` 的两个闭式锚点；
- `DegenerateFiniteDifferenceTest.*` — 小算例内自建的独立能量 FD（不依赖本目录数据）；
- `LocalCubicSymmetryTest` / `LocalReductionTest` / `LocalGuardTest` / `LocalMemoryTest`
  — 立方对称、归约指纹、守卫、零热路径分配。

被测对象是 `include/adm/scf/stress.h` 的 `calc_stress_local` 与导数核
`calc_vloc_derivative`（后者复用现有 `calc_vloc` 的径向网格与短程化核，**不改 calc_vloc**）。
验收见任务卡 `docs/tasks/backlog/BL-stress-analytic-02.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_local_golden.py`（本仓库，串行 numpy）。
- 径向数据来自真实 UPF：`tests/data/Si.pz-n-nc.UPF` 的 `mesh.r` / `mesh.rab` / `local`
  （Hartree）与 `z_valence = 4`，经 `adm.io.read_upf` 读出；即被测量含真实赝势的芯区
  结构与**大 r 的裸库仑尾**（短程化正是针对它）。
- G 球与体积：`adm.scf.planewave.enumerate_planewaves`（与 C++ 同一截断定义），
  取 `sphere_index` 的球内分量（不是完整 padded FFT 网格）。
- 结构因子：`adm.scf.potential.calc_structure_factor`（单位权重，非电荷权重）。
- Python 侧**不**因本卡改动。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  micromamba run -n abk-py python tools/gen_stress_local_golden.py
  ```

  固定 `SEED = 20261206`；同一 numpy 版本下输出逐字节可复现。

## 能量函数与解析式（与 C++ 严格同源）

固定参考胞的 `{G 集合, ρ(G), S(G), 径向网格, V_loc(r), Z, Ω}`，只让

```
G(ε) = (1+ε)^{-T}G,   ρ(ε) = ρ/det(1+ε)   （S_e = Ωρ 应变不变量；S(G) 应变不变）
```

仿射变形。局域项能量（Hartree，e2 = 1；含 G=0 的 α_Z 分量）：

```
E_loc(ε) = 4π · Σ_G Re[ρ*(G)·S(G)·F(|G(ε)|²)] / det(1+ε)
F(q²)    = Σ_k integrand_k·j₀(q·r_k) − Z·exp(−q²/4)/q²      (q² > 0)
F(0)     = α_Z = Σ_k r_k·(r_k·V_k + Z)·rab_k                （与 calc_vloc 逐字一致）
integrand_k = (r_k·V_k + Z·erf(r_k))·r_k·rab_k
```

解析应力（`σ = +(1/Ω)∂E/∂ε`，拉伸正）：

```
σ^loc_ij = −δ_ij·(E_loc/Ω) − 2·Σ_{G≠0}(dṽ/dG²)·Re[ρ*(G)S(G)]·G_iG_j
dṽ/dG²  = (4π/Ω)·[ −(1/(2G))·Σ_k short_range_k·r_k²·rab_k·j₁(G·r_k)
                    + Z·exp(−G²/4)·(G²/4+1)/G⁴ ]
```

## type3 / 库仑相对符号的钉死（report ⚠ 未定项）

**推导**：`F = I(G) − Z·e^{−G²/4}/G²`，`I(G) = Σ integrand·j₀`。用 `j₀'(x) = −j₁(x)`：

- type3（短程化核的球变换导数）`d/dG²[j₀(Gr)] = −r·j₁(Gr)/(2G)` ⇒ **负号**；
- 库仑回加项 `d/dG²[−Z·e^{−G²/4}/G²] = +Z·e^{−G²/4}(G²/4+1)/G⁴` ⇒ **正号**。

**数值钉死（不照抄任何外部实现）**：生成器同时用「翻转相对符号」算一遍解析应力，打印它
与独立 FD 的差距：

| 用例 | 正确符号 max\|analytic−fd\| | 翻转符号 max\|flipped−fd\||
|---|---|---|---|
| `si_cubic_symmetric` | 5.47e-09 | 1.377e-01 |
| `si_triclinic_general` | 1.94e-08 | 1.109e-01 |
| `si_large_cell_coulomb` | 9.26e-09 | 1.573e-01 |

两者相差 7 个量级——FD 唯一地选中「type3 负 / 库仑正」。`analytic_local_flipped` 也写入
数据文件，`LocalSignPinningTest` 永久断言 `\|flipped−fd\| > 1e-2` 且
`\|analytic−fd\| < 1e-6`，防止将来改动把符号翻转却仍贴近期望值。

**另有两条闭式锚点**（`DerivativeKernelAnchorTest`，不依赖本目录数据）：

- `Z = 0`、单点 `r = rab = 1`、`V = 1` ⇒ `dṽ/dG² = −(4π/(2ΩG))·j₁(G)`（钉 type3 的符号与
  1/(2G) 因子）；
- `V_loc(r) = −Z·erf(r)/r` ⇒ 短程化核恒为 0，`dṽ/dG² = (4πZ/Ω)·e^{−G²/4}(G²/4+1)/G⁴`
  （钉库仑项的符号与因子）。

`DegenerateFiniteDifferenceTest` 再用小径向网格 + 小 G 集，在测试内用 j₀ 闭式重建
`E_loc(ε)` 并做中心差分，直接钉 `calc_stress_local` 的 −2 通量、−δ·E_loc/Ω 对角与
coupling 组装（G=0 也在集合内）。

## 用例清单

| 文件 | cell（Bohr） | cutoff (Ha) | 原子 | ng | nmesh | Ω (Bohr³) | 用途 |
|---|---|---|---|---|---|---|---|
| `si_cubic_symmetric.txt` | `8·I` | 6 | 单原子原点（S≡1） | 365 | 1141 | 512 | 实数径向 ρ ⇒ 立方锚点（对角相等、非对角 ~1e-19）；含 G=0 |
| `si_triclinic_general.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 4 | 3 原子一般分数坐标 | 49 | 1141 | 130 | 复数 ρ/S、三斜非对角；抓通量与 2 倍错 |
| `si_large_cell_coulomb.txt` | `16·I` | 3 | 单原子原点（S≡1） | 1021 | 1141 | 4096 | 单原子大胞：小 G 上库仑回加项显著，符号最灵敏 |

`si_cubic_symmetric` 的 ρ(G) 只依赖 |G|（`0.05/(1+|G|²)`），配合 S≡1 使球壳权重各向同性；
三斜用例的 ρ(G) 用固定种子随机复数（幅度 0.02），S(G) 带真实原子相位。三个用例的应力都在
O(0.01–0.1) Hartree/Bohr³，避免大数相减吞掉 FD 信号。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定：

```
version 1
case <name>
reference python_stress_local_term_finite_difference
impose_cubic 0|1
ng <ng>
nmesh <nmesh>
volume <Ω>
cutoff <Ha>
fd_step <h>
valence_charge <Z>
grid_radius <nmesh> <r>...
grid_weights <nmesh> <rab>...
local_radial <nmesh> <V_loc(r)>...
g_cart <3·ng> <Gx Gy Gz>...
structure_factor <2·ng> <Re Im>...     # 单位权重 S(G)
rho_g <2·ng> <Re Im>...
local_energy <E_loc>                   # 含 G=0
analytic_local 6 <Voigt 6>
analytic_local_flipped 6 <Voigt 6>     # 翻转 type3/库仑相对符号，仅作钉死证据
fd_local 6 <Voigt 6>
trace_fd_local <Tr via 体变 FD>
```

Voigt 序与 C++ `STRAIN_COMPONENTS` 一致：`xx, yy, zz, yz, xz, xy`。`analytic_local` 是
numpy 按 C++ 同一公式算出的解析值（只差求和顺序）；`fd_local` 是下面的中心差分；
`trace_fd_local` 是 `(E(h·I) − E(−h·I))/(2hΩ₀)` 的独立体变交叉。

## 非对角差分约定（重要）

任务卡公式对应**矩阵元导数** `∂/∂ε_ij`（对称应变，i≠j 时 ε_ij = ε_ji），唯一原语是
`∂|G|²/∂ε_ij = −2G_iG_j`。FD 必须与之一致（ASE `calculate_numerical_stress` 同约定）：

```
ε_ij = ε_ji = strain/2,   σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)
```

即每边写 `strain/2`、再除 `2·strain`（**半入口径**）。`STRAIN_COMPONENTS` 的每个分量只对
一个矩阵元求导，与 coupling 原语的单次 `G_iG_j` 计数严格对应。

## 并行切分（P = 1/2/4 共用一份文件）

文件只存**全局**数组。C++ 测试对每个 rank `r`（共 `P`）取半开块
`[ ng·r/P, ng·(r+1)/P )` 切 G 行、S(G)、ρ(G)；径向网格、Z、Ω、E_loc 是各 rank 复制的
输入。`calc_stress_local` 把局部通量部分和跨池 allreduce，`−δ·E_loc/Ω` 在归约后加一次，
故任一 P 下结果与 P=1 一致。`ng = 365` / `1021` 不被 4 整除，`ng = 49` 覆盖小集合；
G=0 只在 rank 0 的块里（其余 rank 的导数核跳过它）。

## 容差

C++ 判据：`|actual − expected| <= tol · max(1, |expected|)`。

| 对照 | tol | 依据 |
|---|---|---|
| `analytic_local` | `1e-12` | 同一公式、不同求和顺序的舍入（实测差 ~1e-15 量级） |
| `fd_local` | `1e-6` | 中心差分截断（h = 1e-3，固定 G 集合能量光滑）+ 求和的舍入，实测见上表 |
| 导数核闭式锚点 | `1e-12` | 闭式可核，只有求和与 j₁ 求值舍入 |
| 立方对称 | `1e-12` | 对称数据下非对角 ~1e-19、对角相等 |
| 体变迹交叉 | `1e-6` | 同 `fd_local` 的差分截断 |

`h = 1e-3` 不需要放大到 `1e-2`：本生成器**保持参考 G 集合不重枚举**，能量对应变光滑，
截断误差远小于 1e-7（表头实测）。
