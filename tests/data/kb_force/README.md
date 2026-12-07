# kb_force — C++ `calc_force_nonlocal` 基准（wave-3/16a-4）

被测实现：`include/abk/scf/forces.h` 的 `calc_force_nonlocal`（KB 非局域力，**解析相位导数**：
`A = P†ψ`、`u = i·Σ_G (G+k)·conj(P)ψ`，力 `= −(1/Ω)Σ_k w_k Σ_n f_nk Σ_ij D_ij
Re[conj(u_i)A_j + conj(A_i)u_j]`，**无球谐/贝塞尔导数**）。

基准值来自 Python 参考实现 `abk.scf.forces.calc_force_nonlocal`（wave-2/15 已验收），并在生成
时用**同一份冻结波函数**的**能量中心差分**独立交叉校验：

```
E_nl(R) = (1/Ω) Σ_k w_k Σ_n f_nk · becp(R)† C becp(R),   becp = P(R)†ψ,  ψ 与 f 冻结
F_a     = −∂E_nl/∂R_a   （中心差分，h = 1e-5 Bohr）
```

## 复现

```bash
~/data/micromamba/envs/abk-py/bin/python tools/gen_kb_force_golden.py
```

（纯串行 numpy，不引 scipy；固定 `SEED = 20261207`，波函数为逐带归一化的确定性合成系数，
**与原子位置无关** = 冻结场。生成器对每个用例断言 `max|F_analytic − F_FD| < 1e-5`。）

赝势（仓库内已有，未改动）：`tests/data/Si.pz-n-nc.UPF`（`l = 0,1`）、
`tests/data/H.LDA.UPF`（`l = 0,0,1`，**截断**为 `l = 0,1`，见下"已知限制"）。

## 用例

| 用例 | 赝势 | 晶胞 | cutoff (Ha) | natom | nk | ng（每 k） | nband | rank | Ω (Bohr³) | k 权重 |
|---|---|---|---|---|---|---|---|---|---|---|
| `si_diamond` | Si.pz-n-nc | 真实 Si 金刚石 a = 5.43 Å 的 fcc 原胞 | 4.0 | 2 | 2（Γ + 一般 k） | 113 / 104 | 4 / 4 | 8 | 270.10716120683617 | 0.6 / 0.4 |
| `h_two_projectors` | H.LDA（截断 `l=0,1`） | 立方 4 Bohr | 5.0 | 2 | 1 | 31 | 3 | 8 | 63.99999999999998 | 1.0 |
| `triclinic_multi_atom` | Si.pz-n-nc | 三斜 `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 5.0 | 3（一般位置） | 1 | 70 | 3 | 12 | 129.99999999999997 | 1.0 |
| `single_atom_origin` | Si.pz-n-nc | 立方 6 Bohr | 6.0 | 1（原点） | 1 | 151 | 2 | 4 | 216.00000000000006 | 1.0 |
| `g_shifted_zero` | Si.pz-n-nc | 立方 8 Bohr | 2.0 | 1（原点） | 1 | 81 | 2 | 4 | 511.99999999999949 | 1.0 |

覆盖点：`Γ` 与一般 k（相位非平凡）、分数/零占据（第三、四条带 f = 0 必须精确不贡献）、
一般三斜 + 多原子（抓跨原子相位与 `δ_ab` 分块）、单原子原点（相位 ≡ 1 的退化）、
`G+k = 0` 行（`k = −b1`，`l ≥ 1` 的 P 列精确 0）。

## 文件格式

空白分隔的 `key value...` 记号流（`%.17g`，复数以交错的 `re im` 落盘，计数是 **double 个数**）：

```
version 1
case <名字>
reference python_calc_force_nonlocal_frozen_field_fd
nproj / nmesh / natom / nk / rank / volume
angular_momenta <n> l_0 ... l_{n-1}
grid_radius <n> ...
grid_weights <n> ...
beta_radial <nproj*nmesh> ...        # UPF 原样 r·β(r)
projector_coupling <nproj²> ...      # Hartree
atom_positions <3*natom> ...         # Bohr
kweights <nk> ...
k_cart <3*nk> ...
每 k：wavevector <label> / ng / nband / occupations / g_shifted (3*ng) / wfc_bands (2*nband*ng)
force_nonlocal <3*natom> ...                       # Python 值（本文件的 golden）
force_nonlocal_finite_difference <3*natom> ...     # 同一冻结场的能量中心差分（h = 1e-5）
```

`g_shifted` 是**每 k 的 G+k 球**（Bohr⁻¹）。测试侧按 `block_slice`（`total*rank/P` 起、连续块）
切分 `g_shifted` 与 `wfc_bands` 的行，用来覆盖 P = 1/2/4 的分布路径；各用例的 ng 都不是 2 或 4
的倍数（`g_shifted_zero` 与 `si_diamond` 的 Γ 球各含 1 个 `G+k = 0` 行，在 P ≥ 2 时只落在
单个 rank 的块里）。

## 精度与判据

生成时 Python 解析力 vs 冻结场中心差分（独立锚点，h = 1e-5 Bohr）：

| 用例 | max\|F\| (Ha/Bohr) | max\|F_analytic − F_FD\| |
|---|---|---|
| `si_diamond` | 1.291e-01 | 1.236e-11 |
| `h_two_projectors` | 4.407e-03 | 9.430e-13 |
| `triclinic_multi_atom` | 2.252e-01 | 4.228e-11 |
| `single_atom_origin` | 1.228e-01 | 1.543e-11 |
| `g_shifted_zero` | 2.402e-01 | 1.770e-11 |

C++ 内核 vs 本目录 golden（`tests/kb_force_test.cpp`，容差 1e-11，实测 ≤ 2.5e-16）：
`si_diamond` 2.186e-16 / `h_two_projectors` 8.674e-18 / `triclinic_multi_atom` 2.498e-16 /
`single_atom_origin` 1.388e-16 / `g_shifted_zero` 8.327e-17。

C++ 侧**冻结场 FD**（测试内独立重建 `(1/Ω)Σ_k w_k Σ_n f_nk·becp†C·becp` 并中心差分）：
纯 h² 标度，ratio = coarse(1e-3)/half(5e-4) = **4.000**（四个用例全部），
tight(1e-5) 偏差 9.4e-12 … 3.2e-11。

抗变异（C++ 侧代数重建，`MUTATION_GAP = 1e-3`，实测 gap）：
`NO_MINUS_I` 4.4e-1 / `DROP_CONJ_U` 8.4e-2 / `OCCUPATION_SQUARED` 1.3e-1 /
`MISSING_VOLUME` 3.5e+1 / `MISSING_SECOND_TERM` 6.5e-2 / `MISSING_KWEIGHT` 1.3e-1 /
`CROSS_ATOM_COUPLING` 1.0e-1 / `RANK_ONE_COLLAPSE` 2.0e-1 / `NO_REDUCE`（P ≥ 2）≥ 1e-2 相对指纹。

两条**测不出来但物理无害**的等式（已在测试里显式记录，不当作漏洞）：
- `MISSING_KWEIGHT` 在 `w_k ≡ 1` 的用例（三斜/单原子/G+k=0/H）上恒等于正确式；
- `u 用 G 而非 G+k` 在 C 对角时于**力**上恰好对消（`δu = −i k A ⇒ Re[conj(δu)A + conj(A)δu] ≡ 0`），
  故改为在 **u 上逐元素**钉死（全 G 球独立重建，实测 gap 3.332，容差 1e-12）。

## 已知限制（重要，阻塞项）

`include/abk/scf/kb.h` 的 rank 约定是 `natom·Σ_{l∈唯一值}(2l+1)`（**每个 l 通道按一列记账**），
而 `calc_kb_factorization` 的列走查按 `channel_projectors` 铺列。于是**同一 l 上有多个投影子**
（`H.LDA` = `l(0,0,1)`、`C.LDA` = `(0,0,1,1)`、`Si_ONCV_PBE` = `(0,0,1,1)`）时列数多于 rank，
内核会越界写调用方的 `projectors` 缓冲（wave-3/09 的缺陷，不是本卡引入；本卡禁止修改
`kb.*`/`stress.*`）。

影响与处置：

1. 本目录的 H 用例因此只能用 `l = 0,1` 的**截断**赝势（丢掉第二个 s 投影子；这些 UPF 的
   `PP_DIJ` 本就按 l 分块对角，同通道 off-diagonal 为 0，取子集只是去掉一个对角项，数学上仍是
   良定的截断赝势，β̃ 与网格保持原样）。
2. `calc_force_nonlocal` 对"同 l 多投影子"的 `angular_momenta` **显式返回 `BAD_VALUE`**
   （在任何集合通信之前；`tests/kb_force_test.cpp` 的守卫用例钉死），而不是静默写坏缓冲。
3. 真正的修复是在 `kb.h`/`kb.cpp`（以及 `stress.cpp` 的同名 `kb_column_rank`）的 rank 里补
   `channel_projectors` 因子（即 `rank = natom·Σ_p(2l_p+1)`，与 Python
   `hamiltonian_gpu.calc_kb_factorization` 一致），需另立任务卡。

## 校验和

```
20dba79844285c6ebdee419cfa3b0680da877a5736d2086f497220ef52f4225e  g_shifted_zero.txt
d50396db2ab450bef6e7da1621ac887ffe7be96269cc153772105d99196181f8  h_two_projectors.txt
d7e1140178ef5148f8c2fa752be4e65b0c7eca699a1d79b36c11b1517c9f2aae  si_diamond.txt
b85c5f6c1151ddfa1adb94f0623dd26254416579cd44ba5bffe3c81e828a6c30  single_atom_origin.txt
69c12886411e47458a827fb4acce3b61c88183528bb5a27891c0b3d07a0d983d  triclinic_multi_atom.txt
```
