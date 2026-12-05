# tests/data/stress_nlcc — NLCC 芯密度应力项（report ⑦）的 Python 有限差分 + 解析双基准

本目录数据由 `tools/gen_stress_nlcc_golden.py` 生成，供 `tests/stress_nlcc_test.cpp` 使用：

- `Golden/NlccGoldenTest.*` — `calc_stress_nlcc` 对**同一份数据**的 numpy 解析值与
  **独立前向有限差分**值双重对照（3 个用例参数化），并逐点核对 type1/type0 径向核；
- `NlccSignPinningTest.*` — 通量符号（report ⑦ 写 `+Σ`）的钉死证据；
- `CoreKernelAnchorTest.*` — type1/type0 的闭式锚点 + G=0 约定；
- `CoreEnergyConventionTest.*` — `E_cc = Ω·Σ Re[V*S]ρ_c(G)` 的 4π/Ω 与 ρ_c 体密度口径；
- `NlccDegenerateFiniteDifferenceTest.*` — 小算例内自建的独立能量 FD（不依赖本目录数据）；
- `NlccCubicSymmetryTest` / `NlccReductionTest` / `NlccGuardTest` / `NlccMemoryTest`
  — 立方对称、归约指纹、守卫、零热路径分配。

被测对象是 `include/abk/scf/stress.h` 的 `calc_stress_nlcc`、`calc_rho_core_transform`
（type1）与 `calc_rho_core_derivative`（type0）；复用既有 `calc_radial_bessel_transform`
与 `calc_strain_coupling_6`，**不改** bessel/vloc/structure_factor/stress-01/02。
验收见任务卡 `docs/tasks/backlog/BL-stress-analytic-03.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_nlcc_golden.py`（本仓库，串行 numpy）。
- 径向数据来自真实 UPF：`tests/data/Si.pz-n-nc.UPF` 的 `mesh.r` / `mesh.rab` / `nlcc`
  （`PP_NLCC` 的 ρ_c(r)，Bohr⁻³ 体密度），经 `abk.io.read_upf` 读出。
- G 球与体积：`abk.scf.planewave.enumerate_planewaves`（与 C++ 同一截断定义），
  取 `sphere_index` 的球内分量（不是完整 padded FFT 网格）。
- 结构因子：`abk.scf.potential.calc_structure_factor`（单位权重，非电荷权重）。
- `V_xc(G)` 是**调用方构造的冻结输入**（本项不重算 v_xc/FFT/E_cc）：各向同性用例取
  实数 `1/(1+|G|²)`，三斜用例取固定种子随机复数（幅度 0.2）。
- Python 侧**不**因本卡改动。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  micromamba run -n abk-py python tools/gen_stress_nlcc_golden.py
  ```

  固定 `SEED = 20261206`；同一 numpy 版本下输出逐字节可复现。

## ρ_c 单位约定（UPF）

`PP_NLCC` 给的是**体密度** ρ_c(r)（Bohr⁻³，**不含** 4πr²；见 `docs/design/upf-parser.md`
§9），不做归一化（Si 的 `4π∫r²ρ_c dr = 1.6976` 是设计值）。因此：

```
ρ_c(G)   = (4π/Ω)·Σ_k r_k²·ρ_c(r_k)·rab_k·j₀(|G|·r_k)      # type1
dρ_c/dG  = −(4π/Ω)·Σ_k r_k³·ρ_c(r_k)·rab_k·j₁(|G|·r_k)     # type0
```

`4π` 前缀就是把体密度还原成 `4πr²ρ_c` 的球平均；`CoreEnergyConventionTest` 用恒等式
`E_cc = Ω·Σ_G Re[V_xc*(G)S(G)]·ρ_c(G)`（对同一截断 G 球精确成立）把这一口径钉死。

## 能量函数与解析式（与 C++ 严格同源）

固定参考胞的 `{G 集合, V_xc(G), S(G), 径向网格, ρ_c(r), Ω}`，只让

```
G(ε) = (1+ε)^{-T}G,   ρ_c 经 |G(ε)| 求值（固定参考 G 集合不重枚举）
```

仿射变形。能量（Hartree，e2 = 1；含 G=0）：

```
E_cc(ε) = (4π/det(1+ε))·Σ_G Re[V_xc*(G)·S(G)]·R(|G(ε)|)
R(q)    = Σ_k r_k²·ρ_c(r_k)·rab_k·j₀(q·r_k)
```

解析应力（`σ = +(1/Ω)∂E/∂ε`，拉伸正；`∂|G|²/∂ε_ij = −2G_iG_j`，单次计数）：

```
σ^cc_ij = −δ_ij·(E_cc/Ω) − Σ_{G≠0} Re[V_xc*(G)·S(G)·dρ_c/dG]·G_iG_j/|G|
```

## 通量符号的钉死（report ⑦ ⚠）

**推导**：`E_cc = (4π/det)·Σ w_G·R(|G(ε)|)`，`w_G = Re[V*S]`。应变导数
`∂R/∂ε_ij = (dρ_c/dG)·(Ω/4π)·(−2G_iG_j)`，故

```
σ^cc_ij = −δ_ij·E_cc/Ω − Σ_{G≠0} Re[V*S·dρ_c/dG]·G_iG_j/|G|     （通量 → **负号**）
```

而 report ⑦ 的 `+Σ` 形式与之相反。**数值钉死（不照抄 report/隔壁实现）**：生成器同时
用「翻转通量符号」算一遍解析应力，打印它与独立 FD 的差距：

| 用例 | 正确符号 max\|analytic−fd\| | 翻转符号 max\|flipped−fd\||
|---|---|---|---|
| `si_cubic_symmetric` | 5.613e-09 | 7.564e-02 |
| `si_triclinic_general` | 1.527e-08 | 1.804e-02 |
| `si_large_cell_isotropic` | 1.405e-08 | 3.531e-02 |

两者相差 6 个量级以上——FD 唯一地选中「通量负号」。`analytic_nlcc_flipped` 也写入数据
文件，`NlccSignPinningTest` 永久断言 `|flipped−fd| > 1e-2`、`|analytic−fd| < 1e-6` 且
钉死余量 > 1e4 倍，防止将来改动把符号翻转却仍贴近期望值。

## G = 0 的处理

- `j₁(0) = 0` ⇒ `dρ_c/dG(0) = 0` 本身有限；但通量权重 `w_G/|G|` 在 `|G| = 0` 无定义，
  故 `calc_stress_nlcc` 对 `|G|² = 0` **显式把权重置 0**（`G_iG_j = 0`，本无通量贡献），
  避免 0/0 得 NaN。`CoreKernelAnchorTest.ZeroVectorCarriesDiagonalOnly` 永久断言。
- 对角项 `−δ·E_cc/Ω` 的 `E_cc` **含 G=0**（芯电荷均匀背景有限）。它是全局标量：
  `calc_stress_nlcc` 先 allreduce 通量部分和，再在归约结果上累加一次（防 P 倍放大）。
- `NlccDegenerateFiniteDifferenceTest` 的小 G 集**含 {0}**，在测试内用 j₀ 闭式重建
  `E_cc(ε)` 做中心差分，同时钉死「G=0 只进对角」「通量负号」与 coupling 组装。
- type1 在 G=0 **不置零**（`ρ_c(0) = (4π/Ω)∫r²ρ_c dr`），type0 在 G=0 显式写 0。

## 用例清单

| 文件 | cell（Bohr） | cutoff (Ha) | 原子 | ng | nmesh | Ω (Bohr³) | 用途 |
|---|---|---|---|---|---|---|---|
| `si_cubic_symmetric.txt` | `8·I` | 6 | 单原子原点（S≡1），V(G) 实各向同性 | 365 | 1141 | 512 | 立方锚点（对角相等、非对角 ~1e-19）；含 G=0 |
| `si_triclinic_general.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 4 | 3 原子一般分数坐标 | 49 | 1141 | 130 | 复数 V/S、三斜非对角；抓通量符号与 2 倍错 |
| `si_large_cell_isotropic.txt` | `16·I` | 3 | 单原子原点（S≡1），V(G) 实各向同性 | 1021 | 1141 | 4096 | 单原子大胞：小 G 上 `|w_G|/|G|` 最大，符号最灵敏 |

`si_cubic_symmetric` / `si_large_cell_isotropic` 的 `V_xc(G)` 只依赖 |G|，配合 S≡1 与
径向 ρ_c 使球壳权重各向同性；三斜用例的 `V_xc(G)` 用固定种子随机复数、S(G) 带真实原子
相位。三个用例的应力都在 O(0.01–0.06) Hartree/Bohr³，避免大数相减吞掉 FD 信号。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定：

```
version 1
case <name>
reference python_stress_nlcc_term_finite_difference
impose_cubic 0|1
ng <ng>
nmesh <nmesh>
volume <Ω>
cutoff <Ha>
fd_step <h>
grid_radius <r>...                      # nmesh 个，不带计数
grid_weights <rab>...                   # nmesh 个，不带计数
core_radial <ρ_c(r)>...                 # nmesh 个，不带计数（体密度 Bohr⁻³）
g_cart <3·ng> <Gx Gy Gz>...
structure_factor <2·ng> <Re Im>...      # 单位权重 S(G)
vxc_g <2·ng> <Re Im>...                 # 冻结输入 V_xc(G)（Hartree）
core_transform <ng> <ρ_c(G)>            # type1
core_derivative <ng> <dρ_c/dG>          # type0（G=0 为 0）
nlcc_energy <E_cc>                      # 含 G=0
analytic_nlcc 6 <Voigt 6>
analytic_nlcc_flipped 6 <Voigt 6>       # 翻转通量符号（= report 的 +Σ），仅作钉死证据
fd_nlcc 6 <Voigt 6>
trace_fd_nlcc <Tr via 体变 FD>
```

Voigt 序与 C++ `STRAIN_COMPONENTS` 一致：`xx, yy, zz, yz, xz, xy`。`analytic_nlcc` 是
numpy 按 C++ 同一公式算出的解析值（只差求和顺序）；`fd_nlcc` 是下面的中心差分；
`trace_fd_nlcc` 是 `(E(h·I) − E(−h·I))/(2hΩ₀)` 的独立体变交叉。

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
`[ ng·r/P, ng·(r+1)/P )` 切 G 行、S(G)、V_xc(G)、ρ_c(G)、dρ_c/dG；径向网格、Ω、E_cc 是
各 rank 复制的输入。`calc_stress_nlcc` 把局部通量部分和跨池 allreduce，`−δ·E_cc/Ω` 在
归约后加一次，故任一 P 下结果与 P=1 一致。`ng = 365` / `1021` 不被 4 整除，`ng = 49`
覆盖小集合；G=0 只在 rank 0 的块里（其余 rank 的权重遮蔽不触发）。

## 容差

C++ 判据：`|actual − expected| <= tol · max(1, |expected|)`。

| 对照 | tol | 依据 |
|---|---|---|
| `analytic_nlcc` / `core_transform` / `core_derivative` | `1e-12` | 同一公式、不同求和顺序的舍入 |
| `fd_nlcc` | `1e-6` | 中心差分截断（h = 1e-3，固定 G 集合能量光滑）+ 求和的舍入，实测 ≤1.5e-8 |
| `E_cc` 恒等式 | `1e-12·|E_cc|` | 同一截断 G 球上的代数恒等式 |
| 径向核闭式锚点 | `1e-12` | 闭式可核，只有求和与 j₀/j₁ 求值舍入 |
| type1→type0 中心差分 | `1e-6` | h = 1e-4 的差分截断 |
| 立方对称 | `1e-12` | 对称数据下非对角 ~1e-19、对角相等 |
| 体变迹交叉 | `1e-6` | 同 `fd_nlcc` 的差分截断 |

`h = 1e-3` 不需要放大：本生成器**保持参考 G 集合不重枚举**，能量对应变光滑，截断误差
远小于 1e-7（表头实测）。
