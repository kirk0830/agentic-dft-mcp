# tests/data/form_factor_force — form-factor 力（局域赝势力 + NLCC 芯力）的 Python 基准

本目录数据由 `tools/gen_form_factor_force_golden.py` 生成，供 `tests/form_factor_force_test.cpp`
使用（wave-3/16a-3）。被测对象是 `include/abk/scf/forces.h` 的 `calc_force_local` /
`calc_force_nlcc`（共用 `calc_form_factor_force` 代数）：

```
F_a = −Ω Re Σ_G field*(G)·f(G)·(−iG)·e^{−iG·R_a}          (Hartree / Bohr)
local: field = ρ_val(G)，f = ṽ_loc(G)（calc_vloc 的 S ≡ 1 输出）
nlcc : field = v_xc(G) ，f = f_c(G)  （calc_rho_from_core 的 S ≡ 1 输出）
```

- `Golden/FormFactorForceGoldenTest.*` — C++ 力对 Python `abk.scf.forces.calc_force_local` /
  `calc_force_nlcc`（5 用例参数化，P = 1/2/4 块切分）；
- `FormFactorForceFiniteDifferenceTest` — 力 vs 测试侧自建 **冻结场能量**
  `E = Ω Re Σ_G field*·f·S(G)` 的中心差分，纯 h² ratio ≈ 4；
- `FormFactorForceZeroModeTest` — G = 0 贡献精确 0（仅 G=0 场 ⇒ 力 0；改 G=0 行不改变力）；
- `FormFactorForceWrapperTest` — local/nlcc 同构（wrapper == 直调代数，逐位）；
- `FormFactorForceMutationTest` — 测试侧代数重建内核力，再逐项注入错项（漏 −iG / 实部误取虚部 /
  相位符号 / 漏 conj / 漏 Ω / 漏负号 / 漏 allreduce）证明显著偏离；
- `FormFactorForceGuardTest` / `FormFactorForceDegenerateTest` / `FormFactorForceMemoryTest` —
  守卫状态码、空 G / 空 positions / 单原子退化、零热路径分配 + scratch 复用 + 尾部哨兵。

**冻结场而非自洽场**：`field_g` / `form_factor` 与原子位置无关（ρ_val / v_xc / ṽ_loc / f_c
冻结），只有结构因子 `S(G) = Σ_a e^{−iG·R_a}` 随位置变，故解析力必须等于
`−[E(R+h e)−E(R−h e)]/(2h)`。这与自洽与否无关，是"导数公式对不对"的数值仲裁。

## 来源（provenance）

- 生成脚本：`tools/gen_form_factor_force_golden.py`（本仓库，纯串行 numpy，无随机数）。
- 基准值：`abk.scf.forces.calc_force_local` / `calc_force_nlcc`（wave-2/15 已验收的 Python
  参考），单位 Hartree/Bohr。
- 生成时交叉校验（断言，失败即中止）：**冻结场中心差分** `−[E(R+h)−E(R−h)]/(2h)`，
  `h = 1e-5` Bohr，容差 `1e-6`；实测 `max|F−FD|` 见下表（1e-9 量级 = 双精度差分舍入底噪）。
- `si_realistic` 的 `ṽ_loc` / `f_c` 来自真实 Si UPF（`tests/data/Si.pz-n-nc.UPF` 经
  `abk.io.read_upf`），用 `calc_vloc(g_cart, ones, ...)` / `calc_rho_from_core(|G|, ones, ...)`
  取**单原子**变换（S ≡ 1）；`field_g` 仍是解析合成的复相位 Gauss 场。
- `g_cart` 取中心化 FFT 网格 `b = 2π·A^{-T}`（含 G = 0），是 `fft_grid_to_g` 的真实网格子集。
- 生成命令（仓库根目录，纯串行，与 rank 数无关；sha256 前后一致已核对）：

  ```
  micromamba run -n abk-py python tools/gen_form_factor_force_golden.py
  ```

## 用例清单

| 文件 | g 网格 / npt | natom | 覆盖点 | max\|F_local\| | max\|F_nlcc\| | 生成时 max\|F−FD\| |
|---|---|---|---|---|---|---|
| `triclinic_multi_atom.txt` | 3×3×3 / 27 | 3 | 一般三斜 + 多原子一般位置（抓相位）+ 含 G=0 + 复场 + 实 form factor | 1.393e+01 | 3.954e+00 | 7.6e-10 / 5.4e-10 |
| `single_atom_origin.txt` | 2×2×2 / 8 | 1 | 单原子原点（S ≡ 1）+ 实 form factor + 复场（力非零） | 2.507e+01 | 2.266e+01 | 4.4e-9 / 1.8e-9 |
| `complex_form_factor.txt` | 3×2×2 / 12 | 2 | **复 form factor**（抓漏 conj(f)）+ 一般位置 | 1.453e+00 | 2.364e-01 | 6.3e-11 / 5.8e-11 |
| `zero_mode_only.txt` | 2×2×2 / 8 | 2 | field/f **只在 G=0 非零** ⇒ 力精确 0 | 0 | 0 | 0 / 0 |
| `si_realistic.txt` | 3×3×2 / 18 | 3 | 真实 Si UPF 的 ṽ_loc / f_c + 一般三斜位置 | 1.933e+00 | 3.685e-02 | 9.3e-11 / 2.7e-12 |

所有合成场在 G=0 之外的 G 都有非零实部与虚部（线性复相位），G=0 行的 field/f 也非零——所以
"G=0 不贡献"是被真正踩到的分支，不是空场退化。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定；complex 以交错 `re im` 落盘（token
计数是 double 个数 = 2·npt）：

```
version 1
case <name>
reference python_force_local_force_nlcc_frozen_field_fd
natom <natom>
npt <npt>
volume <Ω, Bohr^3>
positions <3·natom> <x y z>...
g_cart <3·npt> <Gx Gy Gz>...          # 全局 G 集（测试按 rank 切本地块）
density_g <2·npt> <re im>...          # ρ_val(G)
vloc_form_factor <2·npt> <re im>...   # ṽ_loc(G)
vxc_g <2·npt> <re im>...              # v_xc(G)
core_form_factor <2·npt> <re im>...   # f_c(G)
force_local <3·natom> ...             # Python calc_force_local（Hartree/Bohr）
force_nlcc <3·natom> ...
force_local_finite_difference <3·natom> ...   # 生成器冻结场中心差分（交叉校验证据）
force_nlcc_finite_difference <3·natom> ...
```

文件自带全部输入（positions / g_cart / field / form / volume），C++ 测试不需要另一份 case 表。

## 并行与容差

G 是**本地块**（内核取本 rank 的系数子集；`cd` 只用于归约），各 rank 只算本地部分力，合并成
**一次** `allreduce(double, natom*3)`；golden 是全局力，与 P = 1/2/4 无关。
`GOLDEN_FORCE_TOL = 1e-12`（实测 max diff ≤ 3.6e-15），`DECOMPOSITION_TOL = 1e-12`（测试侧
代数重建实测 ≤ 1.8e-15），`MUTATION_GAP = 1e-3`（实测最小错项偏离 ≈ 1.4），
`REDUCTION_FINGERPRINT = 1e-2`（P=2 时本地部分力 vs 全局力实测 ≥ 0.9，P=4 ≥ 0.78）。

## 力 vs 冻结场能量中心差分的 h² 收敛（实测，`triclinic_multi_atom`）

| h (Bohr) | force_local max\|F−FD\| | force_nlcc max\|F−FD\| |
|---|---|---|
| 1e-3 | 5.727e-06 | 1.049e-06 |
| 5e-4 | 1.432e-06 | 2.623e-07 |
| 1e-5 | 1.003e-09 | 7.151e-10 |

`h` 减半偏差降 4×（ratio = 4.00004，纯 h²）；相位/符号/conj 错会是 O(1) 偏离，绝无此比例。

## 抗变异实测（`triclinic_multi_atom`，Hartree/Bohr）

| 错项 | max\|F_wrong − F_kernel\| |
|---|---|
| 漏 −iG（Re 而非 Im） | 1.393e+01 |
| 实部误取虚部（Im[weight·(−iG)·phase]） | 1.393e+01 |
| 相位符号错 e^{+iG·R} | 1.371e+01 |
| 漏 conj(field) | 1.952e+01 |
| 漏 Ω 因子 | 1.382e+01 |
| 漏负号（F = +∂E） | 2.785e+01 |
| 漏 allreduce（P=2） | 6.963e+00 |

全部远超 `MUTATION_GAP = 1e-3`。验收见任务卡 `docs/tasks/wave-3/16a-3-cpp-form-factor-force.md`。
