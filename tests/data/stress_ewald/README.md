# tests/data/stress_ewald — Ewald 离子-离子应力项（report ⑥）的 Python 有限差分 + 解析双基准

本目录数据由 `tools/gen_stress_ewald_golden.py` 生成，供 `tests/stress_ewald_test.cpp` 使用：

- `Golden/EwaldGoldenTest.*` — `calc_stress_ewald` 对**同一份数据**的 numpy 解析值与
  **独立前向有限差分**值双重对照（4 个用例参数化），并从输入 span 独立重建四个能量分项；
- `EwaldSignPinningTest.*` — 倒空间/实空间通量符号的 FD 钉死（rec / real / 两者同时翻转）；
- `EwaldBackgroundPowerPinningTest.*` — G=0 本底项的 Ω 幂钉死（Ω² → Ω¹ 变体）；
- `EwaldDegenerateFiniteDifferenceTest.*` — 测试侧自建能量函数的前向 FD（单原子 Q=Z、
  两点电荷 Q=0），钉死背景项的 π/2 系数与 Ω² 幂、通量符号；
- `EwaldCubicSymmetryTest` / `EwaldReductionTest` / `EwaldGuardTest` / `EwaldMemoryTest`
  — 立方对称、归约域分层指纹、守卫（G=0 掩码 / 空输入 / 非法值）、零热路径分配。

被测对象是 `include/adm/scf/stress.h` 的 `calc_stress_ewald`；复用既有
`calc_strain_coupling_6` 与 `StressStatus` 约定边界，**不改** structure_factor /
stress-01/02/03 / Python `adm.scf.ewald`。验收见任务卡
`docs/tasks/backlog/BL-stress-analytic-04.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_ewald_golden.py`（本仓库，串行 numpy；`math.erfc` 向量化，
  不引入 scipy）。
- G 球与 α：镜像 `adm.scf.ewald._calc_reciprocal_sum` 的枚举定义（`|G|² ≤ 2·cutoff`、
  含 G=0），α 走生产路径 `adm.scf.ewald._select_alpha`（`cubic_symmetric` /
  `triclinic_general`）或显式给定（`compact_triclinic` / `neutral_two_sites`，把实空间
  壳层推到 `erfc(√α r)` 可分辨）。
- pair 列表：镜像 `adm.scf.ewald._calc_real_sum`（`_RADIUS_FACTOR/√α`，跳过 `r ≤ 1e-12`）。
- 结构因子：电荷权重 `S_Z(G) = Σ_a Z_a e^{iG·R_a}`（每晶胞，无量纲）。
- 镜像能量在生成时与 `adm.scf.ewald.calc_ewald_energy(cell, positions, charges, cutoff,
  alpha=alpha)` 交叉校验（相对 1e-11），故 `ewald_energy` 字段即 Python 参考总能量。
- Python 侧**不**因本卡改动。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  micromamba run -n abk-py python tools/gen_stress_ewald_golden.py
  ```

  无随机数；同一 numpy 版本下输出逐字节可复现（已用 sha256 前后一致核对）。

## 能量分解与解析式（与 C++ 严格同源）

固定参考胞的 `{G 集合, S_Z(G), pair 列表, α, Ω}`，只让 `G(ε) = (1+ε)^{-T}G`、
`d(ε) = (1+ε)d`、`Ω(ε) = det(1+ε)Ω₀` 仿射变形（固定分数坐标 ⇒ `S_Z` 不变）：

```
E_ewald  = ½·[Σ_R + Σ_G − Σ_{G=0} − Σ_self]                                (Hartree, e2 = 1)
Σ_G      = (4π/Ω)·Σ_{G≠0} |S_Z|²·e^{−G²/4α}/G²
Σ_R      = Σ_pairs Z_aZ_b·erfc(√α r)/r
Σ_{G=0}  = (4π/Ω)·Q²/(4α),        Q = Σ_a Z_a
Σ_self   = 2√(α/π)·Σ_a Z_a²
```

应力（`σ = +(1/Ω)∂E/∂ε`，拉伸正，Hartree/Bohr³；`∂|G|²/∂ε_ij = −2G_iG_j`、
`∂r/∂ε_ij = r_i r_j / r`、`∂det/∂ε_ij = δ_ij`；单位矩阵元单次计数，不写第二个 2）：

```
σ^rec_ij  = −δ_ij·E_rec/Ω + (4π/Ω²)·Σ_{G≠0}|S_Z|²e^{−G²/4α}·(G²/4α + 1)·G_iG_j/G⁴
σ^real_ij = −(1/2Ω)·Σ_pairs Z_aZ_b·r_i r_j·[erfc(√α r)/r³ + 2√(α/π)·e^{−αr²}/r²]
σ^bg_ij   = +δ_ij·πQ²/(2αΩ²) = δ_ij·4πQ²/(8αΩ²)
```

`σ^rec` 的对角部分 = 通量迹 + `−E_rec/Ω`；`σ^real` 的 `r_i r_j` 由
`calc_strain_coupling_6` 单次给出（对角只加一次、非对角只加一次）。

## report ⑥ 的两处勘误（均由 FD 钉死，不照抄 report）

**① 倒空间通量系数是 `4π/Ω²`，不是 `4π/Ω`。** `E_rec` 自带一次 `1/Ω`；`σ = (1/Ω)∂E/∂ε`
再除一次，故通量系数为 `4π/Ω²`。首版按 report 写 `4π/Ω` 时，解析值与 FD 差 `O(1–6)`
Hartree/Bohr³（同用例 rec 通量整体偏大约 713 倍），实空间与背景两项则逐项吻合；
改正后偏差降到 1e-11–1e-9（见下表）。Ω 幂在这里**只能由 FD 唯一选出**。

**② G=0/本底项的系数与 Ω 幂：`+δ·πQ²/(2αΩ²)`（= `4πQ²/(8αΩ²)`）。**
推导：`Σ_{G=0} = (4π/Ω)Q²/(4α)` ⇒ `E_bg = −½Σ_{G=0} = −(2π/Ω)Q²/(4α)`；
`∂E_bg/∂ε_ij = −(2π)Q²/(4α)·∂(1/Ω)/∂ε_ij = −(2π)Q²/(4α)·(−δ_ij/Ω²) = +2πQ²δ_ij/(4αΩ²)`
⇒ `σ^bg_ij = +δ_ij·πQ²/(2αΩ²)`。α 单位 Bohr⁻²（与 `adm.scf.ewald` 一致）。
report 只写「∝ Q²/(αΩ²)」，未给系数与幂次；生成器的 `background_power=1` 变体
（把 Ω² 写成 Ω¹）提供了钉死证据。

## 通量符号 + 背景幂的钉死表（生成器打印，随数据永久复算）

| 用例 | max\|analytic−fd\| | rec 翻转 | real 翻转 | 通量全翻转 | 背景 Ω¹ 错幂 |
|---|---|---|---|---|---|
| `cubic_symmetric` | 1.417e-11 | 8.381e-03 | 9.035e-08 | 8.381e-03 | 2.450e-01 |
| `triclinic_general` | 9.871e-10 | 1.007e-01 | 1.726e-01 | 1.672e-01 | 8.633e+00 |
| `compact_triclinic` | 1.003e-10 | 9.420e-03 | 1.309e-02 | 1.014e-02 | 9.262e-01 |
| `neutral_two_sites` | 4.202e-11 | 1.639e-02 | 3.625e-04 | 1.675e-02 | 0（Q=0 精确为零） |

表列均为相对 FD 的 `max|…−fd|`。`cubic_symmetric` / `neutral_two_sites` 的 real 翻转量
低于 1e-3：这两例实空间只剩极少数 `erfc(√α r) ≈ 0` 的镜像，实空间项本身可忽略，
`EwaldSignPinningTest` 对低于 `PINNING_TERM_FLOOR = 1e-3` 的翻转量**不**要求 FD 判据
（由 `flux_flipped`（含 rec）与 `compact_triclinic` 的 real 翻转覆盖）。翻转量也写入数据
文件，测试永久断言 `|variant−fd| > 1e-3`、`|analytic−fd| < 1e-6` 且
`|variant−analytic| > 10×|analytic−fd|`（钉死余量）。

背景幂：`Q ≠ 0` 的用例要求 `|background_power_wrong − fd| > 1e-2`（实测最小 2.45e-1）；
`neutral_two_sites`（Q=0）要求该变体与正确解析值**逐位相等**（背景项精确为 0）。

## 退化算例的独立 FD（测试内自建，不依赖本目录数据）

`EwaldDegenerateFiniteDifferenceTest` 在测试代码里重建能量函数（同一 G 集合 / pair 列表 /
α，只仿射变形）并做中心差分（`h = 1e-4`，ASE 半入口径）：

| 算例 | cell（Bohr） | 原子 / 电荷 | 半宽 | α | ng | npairs | 实测 max\|kernel−FD\| |
|---|---|---|---|---|---|---|---|
| `single_atom` | `3·I` | 1 原子 Z=2（Q=2） | 3 | 1.2 | 343 | 6 | 1.794e-10 |
| `two_point_charges` | `[[4.4,0,0],[0.5,5.1,0],[0.2,0.3,4.7]]` | 2 原子 Z=[2,−2]（Q=0） | 2 | 0.6 | 125 | 28 | 1.539e-10 |

同时钉死：① 背景项错 Ω 幂的可分辨量（单原子 `πQ²/(2α)·(1/Ω − 1/Ω²) = 1.87e-1`，两点
电荷精确 0）；② 通量整体翻符号相对独立 FD 的偏离（实测 8.97e-2 / 5.18e-2，门限
`DEGENERATE_SIGN_MIN_GAP = 1e-2`）。单原子集含 `G = 0` 行，故也覆盖 G=0 掩码。

## FD 步长敏感性（实测）

背景项 ∝ `1/det(1+ε)` 的三阶曲率给中心差分带来 `O(h²)` 误差（`≈ h²·σ_bg·Ω`），
大胞 + 大 Q 的 `triclinic_general` 最明显：

| h | `cubic_symmetric` | `triclinic_general` | `compact_triclinic` | `neutral_two_sites` |
|---|---|---|---|---|
| 1e-3  | 1.418e-09 | 9.871e-08 | 1.004e-08 | 4.202e-09 |
| 3e-4  | 1.276e-10 | 8.884e-09 | 9.033e-10 | 3.782e-10 |
| 1e-4  | 1.417e-11 | 9.871e-10 | 1.003e-10 | 4.202e-11 |

取 `FD_STEP = 1e-4`（卡上建议 1e-3 的偏离理由：1e-3 只剩 1 个量级余量），
`GOLDEN_CENTRAL_TOL = 1e-6` 仍有 3 个量级余量；舍入底 ~1e-11。

## 用例清单

| 文件 | cell（Bohr） | cutoff (Ha) | 原子 / 电荷 | α | ng | npairs | Ω (Bohr³) | 用途 |
|---|---|---|---|---|---|---|---|---|
| `cubic_symmetric.txt` | `8·I` | 8 | 单原子原点 Z=4（S_Z ≡ 4） | 0.2（生产 α 选择） | 515 | 6 | 512 | 立方锚点（对角相等、非对角 1e-19）；Q≠0 ⇒ 背景项大 |
| `triclinic_general.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 10 | 3 原子 Z=[4,3,5]，一般分数坐标 | 0.2 | 201 | 202 | 130 | 复数 S_Z、三斜非对角；Q=12 ⇒ 背景幂最灵敏 |
| `compact_triclinic.txt` | `[[3.2,0,0],[0.4,3.8,0],[0.1,0.3,4.1]]` | 6 | 2 原子 Z=[2,1] | 0.3（显式） | 33 | 128 | 49.9 | 实空间项占优（real 翻转 1.3e-2）；小 G 集 |
| `neutral_two_sites.txt` | `6·I` | 6 | 2 原子 Z=[2,−2]，一般分数坐标 | 0.3（显式） | 147 | 28 | 216 | 中性 Q=0：背景项必须精确为 0 |

四个用例的应力分量都在 `1.8e-3 – 7.6e-2` Hartree/Bohr³ 量级（`triclinic_general` 最大
0.076），避免大数相减吞掉 FD 信号；`cubic_symmetric` 的非对角解析值为 `O(1e-20)`。
`ANCHOR_TOL = 1e-12` 因此既是绝对判据也是立方对称判据。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定：

```
version 1
case <name>
reference python_stress_ewald_term_finite_difference
impose_cubic 0|1
ng <ng>
npairs <npairs>
volume <Ω>
cutoff <Ha>
alpha <α, Bohr^-2>
fd_step <h>
total_charge <Q>
charge_squares <Σ Z_a²>
ewald_reciprocal_energy <Σ_G/2>          # (2π/Ω)Σ|S_Z|²e^{−G²/4α}/G²，跳 G=0
ewald_real_energy <Σ_R/2>
ewald_background_energy <−Σ_{G=0}/2>     # 负值
ewald_self_energy <−Σ_self/2>            # 负值
ewald_energy <E_ewald>                   # 与 adm.scf.ewald.calc_ewald_energy 交叉校验
g_cart <3·ng> <Gx Gy Gz>...              # 含 G=0 行（全 0）
g_squared <ng> <|G|²>...
charge_structure_factor <2·ng> <Re Im>...   # 电荷权重 S_Z(G)
pair_vectors <3·npairs> <Rx Ry Rz>...       # 参考胞 pair 矢量（Bohr）
pair_distances <npairs> <r>...              # 须 > 0
pair_charge_products <npairs> <Z_aZ_b>...
analytic_ewald 6 <Voigt 6>
analytic_ewald_rec_flipped 6 <Voigt 6>
analytic_ewald_real_flipped 6 <Voigt 6>
analytic_ewald_flux_flipped 6 <Voigt 6>
analytic_ewald_background_power_wrong 6 <Voigt 6>   # Ω² → Ω¹ 的错幂变体
fd_ewald 6 <Voigt 6>
trace_fd_ewald <Tr>                      # 体变迹独立 FD
```

Voigt 顺序与 C++ `STRAIN_COMPONENTS` 一致：`xx/yy/zz/yz/xz/xy`（工程剪切，非张量分量）。
FD 约定（ASE 半入口径）：`ε_ij = ε_ji = strain/2`，
`σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)`。

## 并行切分（一份文件服务 P = 1/2/4）

G 球与 pair 列表都是**全局数组**；C++ 测试用 `block_slice` 按 `cd.rank()/cd.size()` 做
**块切分**（不复制）：第 r 个 rank 拿 `[ng·r/P, ng·(r+1)/P)` 的 G 行与
`[npairs·r/P, npairs·(r+1)/P)` 的 pair 行。内核分别对两者求本地部分和、合并成**一次**
allreduce，再在归约结果上各加一次对角项（`−E_rec/Ω` 与 `πQ²/(2αΩ²)`）。
`GOLDEN_ANALYTIC_TOL = 1e-12`（相对）、`GOLDEN_CENTRAL_TOL = 1e-6`、`ANCHOR_TOL = 1e-12`；
求和顺序差异（分块部分和 vs numpy 全量）在 1e-16 相对量级，不触判据。

ng 与 npairs 在四个用例上对 2/4 均非整除（515、201、33、147 / 6、202、128、28），
`stress_ewald_test_mpi4` 额外覆盖「G=0 只落在 rank 0」与 4 段块切分下的部分和合并；
`EwaldReductionTest` 另用本地部分和 vs 全局值做「漏 allreduce」指纹。
