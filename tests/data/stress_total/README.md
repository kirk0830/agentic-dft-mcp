# tests/data/stress_total — 七项总装 `calc_stress_total` 的 Python 解析 + **总能量** FD 双基准

本目录数据由 `tools/gen_stress_total_golden.py` 生成，供 `tests/stress_total_test.cpp` 使用：

- `StressTotalCases/StressTotalGoldenTest.*` — C++ 用七个分项内核（`calc_stress_kinetic` /
  `calc_stress_nonlocal` × nk，`calc_stress_hartree` / `calc_stress_exchange_correlation` /
  `calc_stress_local` / `calc_stress_nlcc` / `calc_stress_ewald` 各一次）算齐七项，交给
  `calc_stress_total` 按 k 权重求和；结果对 **numpy 解析总应力**（1e-12）与
  **总能量独立前向 FD**（1e-6）双基准，并验迹等式 `Tr σ = (3/Ω)∂E/∂lnΩ`。
- `StressTotalPinningTest.*` — 漏 Ewald / 错 k 权重 / 重复 Hartree / 两种约定不一致
  （动能补 1/Ω、非局域去 1/Ω）/ 翻 Ewald 符号的**错总应力**与总 FD 的差（> 1e-4）永久钉死；
  同时断言正确七项之和 < 1e-6（两条判据之间的缝隙 ≥ 200×）。
- `StressTotalSymmetricCases/StressTotalAnchorTest.*` — 立方对称 / 单原子大胞锚点：
  三个对角分量相等、三个非对角分量为 0（1e-12）。
- `StressTotalDegenerateTest.TotalEqualsTheOnlyNonzeroTerm` — 七项各自单独非零时总装逐位等于该项；
  全零输入 → 全零（含 `nk == 0` 合法退化）。
- `StressTotalReductionTest.WeightedKSumUsesGlobalPerKValues` — 同口径归约：k 权重在逐 k
  **全局值**上乘一次；P = 1/2/4 都等于同一份 golden（多一次 allreduce 会放大 P 倍）。
- `StressTotalGuardTest` / `StressTotalMemoryTest` — 形状/数值守卫（输出不被写、尾哨兵不动）
  与零热路径分配（`nk = 1024` 仍 0 次堆分配，本层看不到 `ng`，**不存在 ng×ng**）。

被测对象是 `include/adm/scf/stress.h` 的 `calc_stress_total`（thin accumulator，
见该头「第六子卡」注释的接口裁决）；它**不**计算七项、**不**做通信，只负责 k 加权与求和。
验收见任务卡 `docs/tasks/backlog/BL-stress-analytic-06.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_total_golden.py`（487 行，纯串行 numpy；**不引入新依赖**）。
- 五个分项的能量函数/类**直接复用**前五张卡的生成器，不重写：
  `gen_stress_golden`（动能/Hartree/XC）、`gen_stress_local_golden`（局域 vloc）、
  `gen_stress_nlcc_golden`（芯密度）、`gen_stress_ewald_golden`（Ewald）、
  `gen_stress_nonlocal_golden`（KB 非局域）。
- 赝势：`tests/data/Si.pz-n-nc.UPF`（单物种 Si，Z = 4）；径向网格/`r·β`/`ρ_c` 均由上述
  生成器的 `read_*` 复用。
- 波函数系数：固定种子 `SEED = 20261206`（逐带归一化），k 点与权重由用例给定。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba \
    run -n abk-py python tools/gen_stress_total_golden.py
  ```

  输出（见下节）是本 README 全部容差与差距数值的来源。

## 总能量与总应力（与 C++ 严格同源）

固定参考胞的 `{G, G+k, c_nG, f_nk, ρ(G), ρ(r), v_xc, V_loc, ρ_c, 径向表, pair 列表}`，
只做仿射变形（固定分数坐标）：

```
G(ε) = (1+ε)^{-T}G,   q(ε) = (1+ε)^{-T}(G+k)
Ω(ε) = det(1+ε)·Ω₀,   ρ(ε) → ρ/det(1+ε),   pair 矢量 d(ε) = (1+ε)d
```

```
E_total(ε) = Σ_k w_k·[E_kin,k(ε) + E_nl,k(ε)] + E_H(ε) + E_xc(ε) + E_loc(ε) + E_cc(ε) + E_ewald(ε)

E_kin,k = ½·Σ_n f_nk Σ_G |c_nk(G)|²·|q|²                    （归一化 c，无显式 1/Ω）
E_nl,k  = (1/Ω)·Σ_n f_nk Σ_ab C_ab·conj(becp_a)·becp_b       （bare becp，显式 1/Ω）
E_H     = 2πΩ·Σ_{G≠0} |ρ|²/G²
E_xc    = Σ_r ε_xc(ρ)ρ·Ω/npt
E_loc   = 4π·Σ_G Re[ρ*S]·F(|G|²)/det
E_cc    = (4π/det)·Σ_G Re[V_xc*S]·R(|G|)
E_ewald = ½·[Σ_G + Σ_pairs − Σ_{G=0} − Σ_self]
```

**总应力** = 上述总能量对 `ε_ij` 的导数（`σ = (1/Ω₀)∂E/∂ε`，拉伸正、Hartree、e2 = 1、
Voigt 序 xx/yy/zz/yz/xz/xy）：

```
σ_total = Σ_k w_k·[σ_kin(k) + σ_nl(k)] + σ_H + σ_xc + σ_loc + σ_cc + σ_ewald
```

逐项定义与各自的 `−δ·E_term/Ω` 对角项见 `include/adm/scf/stress.h`；本卡**不再补任何对角**
（每一项在自己的内核里对归约结果加**一次**）。

## 约定一致性为什么必须由**总** FD 钉死

动能用**归一化系数** c（`E_kin = ½Σf|c|²|q|²`，没有显式 `1/Ω`），非局域用 **bare becp**
（`E_nl = (1/Ω)ΣC|becp|²`，有显式 `1/Ω`）。两者逐分项都与自己的 FD 自洽（前五张卡已验），
但「七项加起来是否同一套约定」是**跨项**命题：逐分项 FD 对共同的约定错误**不敏感**。
本卡对 `E_total(ε)` 做独立前向 FD（`h = fd_step`，ASE 半入口径 `ε_ij = ε_ji = h/2`，
除 `2·h·Ω₀`），唯一能通过 FD 的求和就是正确的七项加权和。

总 FD 的变形约定与前五张卡**逐字一致**（同一批 `ρ/det`、`d → (1+ε)d`、
`∂|q|²/∂ε_ij = −2q_iq_j`、`∂Ω/∂ε_ij = δ_ijΩ`），因此它同时钉住：

1. 每一项的 `1/Ω` 幂次与 `δ·E/Ω` 对角项的符号/次数；
2. 逐 k 项必须乘 k 权重、且**只乘一次**（在逐 k 全局值上）；
3. 全局项只加一次（不重复计数）；
4. 每项自身的通量符号。

## 用例与实测容差

| 用例 | nk | ng (bare) | ngk | natom | xc slab (npt) | Ewald G / pair |
|---|---|---|---|---|---|---|
| `triclinic_general` | 2（w = 0.7 / 0.3） | 145 | 142 / 140 | 3 | 512 | 145 / 202 |
| `cubic_symmetric` | 1 | 515 | 515 | 2 | 512 | 515 / 28 |
| `single_atom_large` | 1 | 1045 | 1045 | 1 | 512 | 1045 / 0 |

截止 `cutoff = 8.0`（`α = 0.2`，三斜胞 10 Bohr 级），FD 步长 `h = 1e-4`。

实测（生成器输出，`max|σ_analytic − σ_fd|`）：

| 用例 | 解析 vs 总 FD |
|---|---|
| `triclinic_general` | 1.257e-09 |
| `cubic_symmetric` | 1.979e-10 |
| `single_atom_large` | 2.225e-10 |

迹等式：三斜 `Tr σ = 0.696924973623` vs 体变 FD `0.696924979707`（差 6.1e-9）；
立方 1.0e-9 量级；单原子 1.8e-9 量级。测试判据 `GOLDEN_FINITE_DIFFERENCE_TOL = 1e-6`（相对
`max(1, |σ|)`），约三个量级余量——与 stress-01/03 同档。

解析基准（numpy 逐项求和）判据 `GOLDEN_ANALYTIC_TOL = 1e-12`：C++ 与 numpy 只差 6 次加法的
顺序（实测 ≤ 1e-15 相对）。

立方/单原子对称：对角离散度 `1.5e-16` / `6.1e-16`，非对角 `1.3e-18` / `9.2e-19`
（判据 `ANCHOR_TOL = 1e-12`）。

## 错总应力与总 FD 的差距（永久 Pinning 数据）

`triclinic_general`（k 权重 0.7/0.3，Ω = 130）：

| 错变体 | 构造 | `max|错 − fd|` |
|---|---|---|
| `missing_ewald` | 去掉 Ewald 项 | 7.610e-02 |
| `unit_kweight` | 逐 k 相加不乘 w_k | 2.248e-02 |
| `double_hartree` | Hartree 加两次 | 4.681e-02 |
| `kinetic_scale_wrong` | 动能「补」1/Ω | 2.120e-02 |
| `nonlocal_scale_wrong` | 非局域「去掉」1/Ω | 2.838e-01 |
| `ewald_flipped` | Ewald 整体取反 | 1.522e-01 |

单 k 用例（`cubic_symmetric` / `single_atom_large`）里 `unit_kweight` 与正确值**恒等**
（w_1 = 1，该变体在这两个用例上不可辨），因此 WeightPinning 只对 `triclinic_general` 设断言；
`double_hartree` / `nonlocal_scale_wrong` 等在三个用例上都远超判据。

测试侧断言：正确总应力 `|σ − fd| < 1e-6`，每个错变体 `|σ_wrong − fd| > 1e-4`
（`PINNING_MIN_GAP`；最小实测差距 2.120e-02，余量 ≥ 200×）。C++ 测试不直接读错变体的
numpy 数组来判定，而是**用 C++ 自己算出的七项**重建同一个错总应力（例如 `total − ewald`），
再与 golden 的 `fd_total` 比较；numpy 的错变体同时保留在数据里作为对照。

## 归约口径（本层不做通信）

七项的归约域不同，但都已在各自内核内完成：逐 k 项用**全局** `cd` allreduce，Hartree/XC/局域/
NLCC 用**池内** `cd`，Ewald 用覆盖 G 球 + pair 所有者的 `cd`。因此逐 k 的 6 分量在**每个 rank
上逐位相同**，driver 在 k 循环里对每个 k 调一次分项内核、把 `(nk, 6)` 交给本层，本层只需
本地加权求和即得全 k 和。**本层若再加一次 allreduce 就会把总应力放大 P 倍**——这不是可以用
测试侧构造出来的错误（分项内核无法关掉自己的归约），而是由：

- `adm_add_unit_test` 自带的 **MPI 2 rank** 重跑、`stress_total_test_mpi4` 的 **4 rank** 重跑，
- 三者都必须等于**同一份** golden 的 `analytic_total`（1e-12），

共同钉住。手动验证：`mpirun -n 1/2/4 ./stress_total_test` 全绿。

## 复现与逐位一致性

生成器无随机漂移（`SEED = 20261206`）；同一 numpy 版本下三个 `.txt` 逐字节可复现。
本 README 对应的 sha256：

```
b0c688e3de129b175d705518dff6aec9f8ac013e8802c3284e7703265bfc89bb  cubic_symmetric.txt
e476718b7f6253556154fb7c5d48ec6208703bd57ec09747de2e82f6dc201ced  single_atom_large.txt
e94f82af13749cec4a0818585aa399f7216898a78870eb969ba2bd4db2a882a2  triclinic_general.txt
```

## 文件格式

空格分隔的 `key value...` 令牌流（`TokenStream` 逐 token 分派）。带**计数前缀**的数组：
`k_weights`、`ewald_g_cart`（3×G）、`ewald_g_squared`（G）、`charge_structure_factor`
（2×G，复数实虚交替）、`pair_vectors`（3×pair）、`pair_distances`、`pair_charge_products`，
以及每个 `analytic_*` 6 分量前的字面 `6`。长度由头部字段推出的数组（无计数前缀）：
`k_ng`（nk）、`k_g_shifted`（Σ3·ngk）、`k_wfc_bands`（Σnband·ngk）、`k_occupation`
（Σnband）、`k_kb_overlap`（Σnband·rank）、`g_cart`/`rho_g`/`structure_factor`/`vxc_g`
（ng）、`rho_slab`/`vxc_slab`（npt）、径向表（nmesh / nproj·nmesh / nproj² / rank² /
3·natom）、`analytic_kinetic`/`analytic_nonlocal`（nk×6 展平，**无** `6` 前缀）。
