# tests/data/ewald_force — Ewald 离子-离子力（wave-3/16a-2）的 Python 基准

本目录数据由 `tools/gen_ewald_force_golden.py` 生成，供 `tests/ewald_force_test.cpp` 使用：

- `Golden/EwaldForceGoldenTest.*` — C++ `calc_force_ewald` 对 Python
  `abk.scf.forces.calc_force_ewald` 的力值（4 用例参数化，自动 + 显式 α 双路径）；
- `EwaldForceFiniteDifferenceTest` — 力 vs C++ `calc_ewald_energy` 中心差分，纯 h² ratio ≈ 4；
- `EwaldForceTranslationTest` — `Σ_a F_a = 0`（平移不变，含中性 Q=0）；
- `EwaldForceMutationTest` — 倒空间 + 实空间分项重建内核力，再逐项注入错项（f' 漏第二项 /
  因子 2 / 相位符号 / 漏项 / G=0 / 漏 allreduce）证明显著偏离；
- `EwaldForceCouplingTest` — 全局耦合（decision 9：charges 逐原子、逐物种 loop 可分辨、中性
  Q=0 有限且 ΣF=0）；
- `EwaldForceGuardTest` / `EwaldForceDegenerateTest` / `EwaldForceMemoryTest` — 守卫状态码、
  空 G 球 / 无 pair 力 = 0、零热路径分配 + scratch 复用 + 尾部哨兵。

被测对象是 `include/abk/scf/ewald.h` 的 `calc_force_ewald`，复用 16a-1 的 α 搜索 / G 球枚举
（`enumerate_ewald_g`，负相位 S_Z'）/ 容量 helper，**不改** Python / 16a-1 能量 API /
stress_ewald 数据。验收见任务卡 `docs/tasks/wave-3/16a-2-cpp-ewald-force.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_ewald_force_golden.py`（本仓库，纯串行 numpy；`math.erfc` 向量化，
  不引入 scipy）。
- 基准值：`abk.scf.forces.calc_force_ewald(cell, positions, charges, cutoff, alpha=alpha)`
  （wave-2/15 已验收的 Python 参考），单位 Hartree/Bohr。
- 生成时两重交叉校验（断言，失败即中止）：
  1. **能量中心差分** `−[E(R+h)−E(R−h)]/(2h)`（`abk.scf.ewald.calc_ewald_energy`，同一 α /
     同一截断，`FD_STEP = 1e-5` Bohr），容差 `1e-7`；实测 `max|force−fd|` 见下表；
  2. **平移不变** `Σ_a F_a = 0`，容差 `1e-10`。
- 用例与 `tools/gen_stress_ewald_golden.py` 的 4 个配置同构型（cell / charges / 分数坐标 /
  cutoff / α），便于在「能量-应力-力」三套基准上互证同一构型。
- 生成命令（仓库根目录，纯串行，无随机数，与 rank 数无关；sha256 前后一致已核对）：

  ```
  micromamba run -n abk-py python tools/gen_ewald_force_golden.py
  ```

## 力公式（与 C++ 严格同源，负相位约定）

```
F_a = −∂E/∂τ_a = −½·[∂Σ_R/∂τ_a + ∂Σ_G/∂τ_a]                       (Hartree/Bohr, e2 = 1)
实空间  f'(r) = −erfc(√α r)/r² − (2√α/√π)·e^{−α r²}/r
        ∂Σ_R/∂τ_a = 2·Σ_R Σ_b Z_aZ_b·[f'(r)/r]·(R + τ_a − τ_b)      （pair 双向，因子 2；只 scatter 到 a）
倒空间  S_Z'(G) = Σ_a Z_a e^{−iG·τ_a}（负相位 = Python 正相位 S_Z 的复共轭）
        ∂Σ_G/∂τ_a = (4π/Ω)·Σ_{G≠0} 2Re[conj(S_Z')·Z_a·(−iG)·e^{−iG·τ_a}]·e^{−G²/4α}/G²
```

背景项 `Σ_{G=0}` 与自能 `Σ_self` 与几何无关，导数为 0（不参与力）。相位约定锁定为
**负相位 + conj(S_Z')**（与 16a-1 `enumerate_ewald_g` / `calc_structure_factor` 一致）；
正/负相位混用会把倒空间项整体翻符号。G=0 排除（−iG = 0 且 1/G² 发散）。

## 用例清单

| 文件 | cell（Bohr） | cutoff (Ha) | 原子 / 电荷 | α | natom | max\|F\| | 生成时 max\|force−fd\| |
|---|---|---|---|---|---|---|---|
| `cubic_symmetric.txt` | `8·I` | 8 | 单原子原点 Z=4 | 0.2（生产 α） | 1 | 0 | 0 |
| `triclinic_general.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 10 | 3 原子 Z=[4,3,5] | 0.2（生产 α） | 3 | 3.559 | 1.362e-10 |
| `compact_triclinic.txt` | `[[3.2,0,0],[0.4,3.8,0],[0.1,0.3,4.1]]` | 6 | 2 原子 Z=[2,1] | 0.3（显式） | 2 | 8.670e-2 | 2.071e-11 |
| `neutral_two_sites.txt` | `6·I` | 6 | 2 原子 Z=[2,−2]（Q=0） | 0.3（显式） | 2 | 1.022e-1 | 2.219e-11 |

`cubic_symmetric`（单原子在原点）力精确为 0（对称锚点，覆盖 ΣF=0 与 trivial 分支）；其余三例
覆盖复数 S_Z、实空间占优、中性 Q=0。生产用例（`cubic_symmetric` / `triclinic_general`）走
`abk.scf.ewald._select_alpha`（选中 0.2）；`compact_triclinic` / `neutral_two_sites` 用显式 α
（把实空间壳层推到 `erfc(√α r)` 可分辨，与 stress_ewald 同口径）。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定：

```
version 1
case <name>
reference python_force_ewald_term_finite_difference
natom <natom>
volume <Ω, Bohr^3>
cutoff <Ha>
alpha <α, Bohr^-2>
total_charge <Q = Σ_a Z_a>
force_ewald <3·natom> <Fx Fy Fz>...              # Python calc_force_ewald（Hartree/Bohr）
force_ewald_finite_difference <3·natom> <...>     # 生成器能量中心差分（交叉校验证据）
force_ewald_sum 3 <ΣFx ΣFy ΣFz>                  # 应 ≈ 0
```

## 并行与容差

力是**构型级别**的全原子矢量：G 球按 `block_slice` 切分、实空间按 translation 立方体块切分，
各 rank 只算本地部分力，合并成**一次** `allreduce(double, natom*3)`；golden 是全局力，与
P = 1/2/4 无关。`GOLDEN_FORCE_TOL = 1e-11`（实测 max diff ≈ 1.8e-15，远在门内），
`FORCE_SUM_TOL = 1e-10`，`DECOMPOSITION_TOL = 1e-12`（分项重建实测 ≤ 1.3e-15）。

## 力 vs 能量中心差分的 h² 收敛（实测，`triclinic_general`）

| h (Bohr) | max\|F − FD\| |
|---|---|
| 1e-3 | 1.103e-6 |
| 5e-4 | 2.757e-7 |
| 1e-5 | 2.942e-10 |

`h` 减半偏差降 4×（ratio = 4.000，纯 h²）；相位/符号错会是 O(1) 偏离，绝无此比例。
