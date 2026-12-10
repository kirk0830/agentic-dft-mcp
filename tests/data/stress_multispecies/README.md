# tests/data/stress_multispecies — 解析应力**多物种**三项（④ 局域 / ⑦ NLCC / ⑤ KB 非局域）的 Python 双基准

本目录数据由 `tools/gen_stress_multispecies_golden.py` 生成，供
`tests/python/test_stress_multispecies.py` 使用（本卡是 Python 参考层，**无 C++ 消费者**：C++ 逐物种
staging 归 18b）：

- `test_local_vs_golden` / `test_nlcc_vs_golden` / `test_nonlocal_vs_golden` — 本实现
  （`adm.scf.stress_multispecies`）对**同一份数据**的逐物种累加值 vs 文件里的 numpy 解析值
  （`1e-12`），且该解析值 vs **独立前向有限差分**（`1e-6`）；
- `test_three_terms_total_vs_golden` — 三项之和（不是七项：动能/Hartree/XC/Ewald 在本卡不动，
  已由 `stress` / `stress_total` golden 覆盖）；
- `test_wrong_variants_are_reconstructible_and_rejected` — 五条错值变体的 TrapPinning
  （"总结构因子串物种" / "G=0 对角放大" / "KB 原子不分子集" / "KB 漏物种"），用**公开**分项核
  按错参数重建，断言与文件记录一致（`1e-12`）且与 FD 的差远大于容差（`> 1e-6`）；
- `test_coreless_species_is_skipped_not_fatal` — 无芯密度物种（H）的 ⑦ 贡献恰为 0、不报错。

被测对象是 `python/adm/scf/stress_multispecies.py`（物种循环在驱动层，分项核零改，ADR-0033
决策 3）及其在 `python/adm/scf/stress_analytic.py` 的分派。验收见任务卡
`docs/tasks/wave-7/18a-stress-multispecies-reference.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_multispecies_golden.py`（本仓库，串行 numpy；球 Bessel `j0/j1`
  自带闭式 + 小宗量级数分支、`erf` 用标准库 `math.erf` 向量化，不引入 scipy）。
- UPF：`tests/data/` 既有 NC/LDA 文件，**未修改**——
  `H.LDA.UPF`（`z = 1`，**无 PP_NLCC**，`l = [0, 0, 1]`）、
  `C.LDA.UPF`（`z = 4`，有 PP_NLCC，`l = [0, 0, 1, 1]`）、
  `Si.pz-n-nc.UPF`（`z = 4`，有 PP_NLCC，`l = [0, 1]`）。
- 径向表：`r·V_loc` / `r·β` / `ρ_c`（**体**密度）与网格 `r` / `rab` 取自 `adm.io.read_upf`，
  与生产路径同源；投影子由生产 `adm.scf.hamiltonian_gpu.calc_kb_factorization` 构造
  （列序 `(l, m, atom, projector)` 的真相只有一处）。
- `S_κ(G)`：由生产 `adm.scf.potential.calc_structure_factor` 用 mask 权重
  `(species_index == κ)` 算（与 `run_scf/_setup.py` 的逐物种模式同一构造）。
- 固定输入（不随实现演化）：`ρ(G)` / `V_xc(G)` / `ψ_nk(G)` / `f_nk` 由固定种子的
  `np.random.default_rng(SEED + len(case))` 生成，带高斯包络并逐带归一化；对称用例另用只依赖
  `|G|` 的实值密度与 `V_xc`。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  micromamba run -n abk-py python tools/gen_stress_multispecies_golden.py
  ```

  固定随机种子 ⇒ 同一 numpy 版本下输出逐字节可复现（已用 sha256 前后一致核对）。
- Python 侧生产代码**不依赖**本目录；数据只被测试读。

## 统一约定

`σ_ij = +(1/Ω)∂E/∂ε_ij`（**拉伸为正**，Hartree / Bohr³，`e² = 1`），Voigt 序
`xx/yy/zz/yz/xz/xy`（工程剪切，非张量分量）。固定参考胞的
`{G 集合, ρ(G), V_xc(G), ψ_nk, f_nk, 逐物种径向表}` 只做仿射变形
`G(ε) = (1+ε)^{-T}G`、`Ω(ε) = det(1+ε)·Ω₀`（密度随体变稀释 `ρ → ρ/det`）。固定分数坐标 ⇒
位置应变只经 `R_a(ε) = (1+ε)R_a` 进平面波相位，`∂|G|²/∂ε_ij = −2G_iG_j` 只计一次。

逐物种能量分项（`S_κ` 是**该物种原子子集**的单位权重结构因子；`F_κ`/`R_κ` 用该物种自己的
径向表与自己的 `α_Z,κ`）：

```
E_loc(ε) = (4π/det)·Σ_κ Σ_G Re[ρ*(G)·S_κ(G)]·F_κ(|G(ε)|²)
E_cc(ε)  = (4π/det)·Σ_κ Σ_G Re[V_xc*(G)·S_κ(G)]·R_κ(|G(ε)|)      （仅 κ 有芯密度）
E_nl(ε)  = (1/(Ω₀·det))·Σ_κ Σ_n f_nk·becp_κ†·C_κ·becp_κ
```

对应解析应力（逐物种调同一批分项核再 `(3,3)` 累加，即被卡钉死的驱动层命题）：

```
σ_loc,κ = −δ·E_loc,κ/Ω − 2·Σ_G (dṽ_κ/dG²)·Re[ρ*·S_κ]·G_iG_j
σ_cc,κ  = −δ·E_cc,κ/Ω  − Σ_{G≠0} Re[V_xc*·S_κ·dρ_c,κ/dG]·G_iG_j/|G|
σ_nl,κ  = −δ·E_nl,κ/Ω²  + (2/Ω²)·Σ_n f_nk·Re[conj(dbecp_κ)†·C_κ·becp_κ]
```

**G=0 对角陷阱**：`E_loc,κ` 必须逐物种（含各自 `α_Z,κ` 有限分量），不可把**总** `E_loc` 传进
单物种核——那会把对角 `−δ·Σ_κ E_loc,κ/Ω` 放大 `nspecies` 倍（下表 `local_diagonal_nspecies`）。

## 用例清单

| 文件 | cell（Bohr） | cutoff (Ha) | 物种 / 原子 | ng / ngk | nband | 用途 |
|---|---|---|---|---|---|---|
| `h_si_triclinic.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 4 | H（原点）+ Si（`0.173, 0.361, 0.529`） | 74 / 71 | 3 | H 无芯密度 ⇒ 钉死 NLCC **跳过**；三斜 + 复数 `S_κ` ⇒ 非对角非零 |
| `c_si_cubic.txt` | `8·I` | 6 | C（原点）+ Si（体心 `½,½,½`） | 81 / 81 | 1 | 两物种都有芯密度；立方点群封闭 ⇒ 对角三分量相等、非对角解析值 ~0（独立锚点） |

H+Si 是 5 个价电子，`nspin=1` 闭壳层**不能**跑 SCF（`_check_occupied_bands` 直接拒绝），故本用例
只做 numpy 层 golden；自旋应力归 18e。闭壳层多物种闭环另取偶数电子构型（见下）。

## 错值变体（生成器打印，随数据永久复算）

表列均为相对 FD 的 `max|…−fd|`（`fd_step = 1e-3`）：

| 用例 | 正确解析 | 局域用总 `S` | 局域对角 ×`nspecies` | NLCC 用总 `S` | KB 全原子 | KB 只第一物种 |
|---|---|---|---|---|---|---|
| `h_si_triclinic` | 5.338e-09 | 7.275e-03 | 8.385e-03 | 2.194e-02 | 2.243e-02 | 1.981e-02 |
| `c_si_cubic` | 2.509e-08 | 5.559e-02 | 9.991e-02 | 7.004e-02 | 2.708e-02 | 2.747e-02 |

五条错法的最小可区分差是 `1.98e-02`，比 `TRAP_TOL = 1e-6` 高 4 个量级；正确解析值在
`GOLDEN_FD_TOL = 1e-6` 下仍有 2 个量级余量（`h = 1e-3` 的中心差分 `O(h²)` 误差是这 1e-9 的来源）。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定；逐物种键带 `species_<κ>_` 前缀：

```
version 1
case <name>
reference python_stress_multispecies_terms_finite_difference
impose_cubic 0|1
nspecies <κ_count>              # 袋序 = species_index 的取值域
natom <natom>
ng <ng>                         # Γ 球（密度项 ④⑦ 用）
nband <nband>                   # 波函数带数（≤ 移位球 ngk）
symbols <sym_0> <sym_1> ...
nmesh <nmesh_0> <nmesh_1> ...   # 逐物种径向网格点数
nproj <nproj_0> <nproj_1> ...   # 逐物种投影子数
volume <Ω>                      # Bohr³
cutoff <Ha>
fd_step <h>
species_index <κ_0 κ_1 ...>     # (natom,)，边界派生
g_cart <3·ng> <Gx Gy Gz>...             # 参考 Γ 球（含 G=0）
rho_g <2·ng> <Re Im>...                 # 价密度谱
vxc_g <2·ng> <Re Im>...                 # NLCC 自变量
atom_positions <3·natom> <x y z>...     # Bohr
g_shifted <3·ngk> <qx qy qz>...         # k ≠ 0 的移位球（KB/动能）
wfc_bands <2·nband·ngk> <Re Im>...      # 逐带归一 Σ_G|c|² = 1
occupation <nband> <f_1 ...>
species_<κ>_symbol <sym>
species_<κ>_valence_charge <Z_κ>
species_<κ>_grid_radius <nmesh_κ> <r>...
species_<κ>_grid_weights <nmesh_κ> <rab>...
species_<κ>_local_radial <nmesh_κ> <r·V_loc>...
species_<κ>_angular_momenta <nproj_κ> <l_p>...
species_<κ>_beta_radial <nproj_κ·nmesh_κ> <r·β>...
species_<κ>_projector_coupling <nproj_κ²> <D_pq>...
species_<κ>_structure_factor <2·ng> <Re Im>...   # 该物种单位权重 S_κ
species_<κ>_core_radial <nmesh_κ> <ρ_c>...       # **仅当该物种有 PP_NLCC**（H 缺此键）
local_energy <E_loc 总 / Hartree>
nlcc_energy <E_cc 总 / Hartree>
nonlocal_energy <E_nl 总 / Hartree>
analytic_local 6 <Voigt 6>
analytic_local_total_structure_factor 6 <Voigt 6>
analytic_local_diagonal_nspecies 6 <Voigt 6>
analytic_nlcc 6 <Voigt 6>
analytic_nlcc_total_structure_factor 6 <Voigt 6>
analytic_nonlocal 6 <Voigt 6>
analytic_nonlocal_all_atoms 6 <Voigt 6>
analytic_nonlocal_first_species_only 6 <Voigt 6>
analytic_total 6 <Voigt 6>
fd_local 6 <Voigt 6>
fd_nlcc 6 <Voigt 6>
fd_nonlocal 6 <Voigt 6>
fd_total 6 <Voigt 6>
```

FD 约定（ASE 半入口径）：`ε_ij = ε_ji = strain/2`，
`σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)`。`h` 固定 `1e-3`（与其余 `stress*/` golden
同口径）；`Ω₀` 取**参考**体积（不做 `det` 归一——`σ` 的定义已含 `1/Ω₀`）。

## 全 SCF 闭环（多物种，`nspin=1`）

`tests/python/test_stress_multispecies.py::test_validate_stress_fd_multispecies_closed_loop`
（`slow` 标记）用 `adm.validation.validate_stress_fd` 跑两个**偶数价电子**构型：解析侧 1 次
`reference_scf` + 六个 Voigt 分量各 2 次紧 SCF（共 13 次），容差 **1e-3 Hartree/Bohr³**
（硬截断 G 球重枚举的壳层跳变，ADR-0042 D7，**不放宽**）：

| 用例 | 体素 | 电子数 | 参考 SCF | `max\|analytic−fd\|` |
|---|---|---|---|---|
| `h_h_si` | 4 Å 立方，H@(0,0,0) + H@(½,½,½) + Si@(¼,¼,¼) | 6（Z=[1,1,4]） | 38 代 / 2.3 s | 5.926e-05 |
| `c_si_zincblende` | 3.567 Å 金刚石胞，C@(0,0,0) + Si@(¼,¼,¼) | 8（Z=[4,4]） | 27 代 / 1.0 s | 9.017e-05 |

解析 Voigt-6（`h_h_si`）：`[-3.719e-04 ×3, -4.635e-05 ×3]`；FD：`[-3.749e-04 ×3, -4.623e-05 ×3]`。
`c_si_zincblende` 的对角 `-1.5088e-02`、非对角解析值 `~1e-12`（闪锌矿位的高对称锚点），FD 非对角
`~1e-11`。同法对照（单物种 Si 金刚石 5.43 Å / 8 Ha，`tests/python/test_stress_analytic.py`
的既有闭环）实测 `max|analytic−fd| = 1.136e-04`——多物种的两个构型与它**同量级**（5.9e-05 /
9.0e-05），说明逐物种累加没有引入额外的口径误差，偏差只剩硬截断壳层跳变本身。两个构型的偏差都在 1e-3 内、且**非零**（FD 侧重枚举 G 球，解析侧固定参考球只用通量项
近似其壳层跳变）。C+Si 在 5.43 Å（C–Si 键 ~2.4 Å，远离平衡）与 `α_mix = 0.15` 下 250 代不收敛，
故取 3.567 Å 闪锌矿位（均衡、27 代收敛）；H+Si 的 4 Å 立方里 Si 若放在 `0.3, 0.2, 0.6`
这种一般位置则不收敛，放金刚石位 `¼,¼,¼` 后 38 代收敛——闭环构型因此都是高对称小胞。
