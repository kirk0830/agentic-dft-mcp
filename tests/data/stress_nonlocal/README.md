# tests/data/stress_nonlocal — KB 非局域赝势应力项（report ⑤）的 Python 有限差分 + 解析双基准

本目录数据由 `tools/gen_stress_nonlocal_golden.py` 生成，供 `tests/stress_nonlocal_test.cpp` 使用：

- `Golden/KbGoldenTest.*` — `calc_stress_nonlocal` 对**同一份数据**的 numpy 解析值与
  **独立前向有限差分**值双重对照（3 个用例参数化）；
- `KbSignPinningTest.*` — 通量符号翻转 / 错系数（4/Ω²）的 FD 钉死；
- `KbTrapPinningTest.ReportOverlapTermIsRejectedByFiniteDifference` — report ⑤ 的
  `−ε_nk·q_ab`（增强重叠）项的 FD 否决（永久证据）；
- `KbCubicSymmetryTest` / `KbReductionTest` / `KbGuardTest` / `KbMemoryTest.*`
  — 立方对称、归约域指纹、守卫（空输入 / 形状 / 非法值 / 越界写）、零热路径分配与流式
  （`StreamingLargeSphereDoesNotMaterializeDerivative` 探针）；
- `KbRadialDerivativeTest.*` / `KbProjectorDerivativeTest.*` / `KbProjectorOverlapTest.*`
  — 径向导数核 R_p′(q) 与 ∂P/∂ε 的闭式/FD 锚点、q_ab = P†P 的闭式与厄米性；
- `KbDegenerateFiniteDifferenceTest.AssemblyMatchesIndependentEnergyDerivative`
  — 测试侧**完全独立**重建 P/C/能量（闭式 j₀/j₁ + 实球谐 + 相位）并做前向 FD。

被测对象是 `include/adm/scf/stress.h` 的 `calc_stress_nonlocal`、
`calc_kb_radial_derivative`、`calc_kb_projector_derivative` 与 `calc_kb_projector_overlap`；
复用 `adm/scf/kb.h` 的 P/G+k、C、径向球坐标变换、实球谐与 `bessel.h` 的 j_l，**不改**它们。
验收见任务卡 `docs/tasks/backlog/BL-stress-analytic-05.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_nonlocal_golden.py`（本仓库，串行 numpy；不引入 scipy）。
- UPF 径向数据：Si 用例用 `tests/data/Si.pz-n-nc.UPF`、同 l 多投影子用例用
  `tests/data/H.LDA.UPF`；取各文件 `nonlocal.beta`（r·β(r)）、`nonlocal.dij`（Hartree，作为
  投影子耦合 C 的原料）与 `mesh.r` / `mesh.rab`。角量子数 `l ∈ {0, 1}`（其余 l 未实现，与
  `kb.h` 同域）。H 的 `l = [0, 0, 1]` 使 rank = 5/原子（Si 的 l 各异 → 4/原子）。
- 投影子 P 与通道耦合 C：直接调 `adm.scf.hamiltonian_gpu.calc_kb_factorization`
  （与 C++ / `kb.h` 同一分解），能量侧另有 `adm.scf.kb.calc_kb_operator` 的稠密交叉校验。
- 平面波球与 Ω：`adm.scf.planewave.enumerate_planewaves`（参考胞）与
  `enumerate_planewaves_at_k`（k 偏移后的 G+k 集）；参考 G 集（`reference_g_cart`，bare 球）
  用于 q_ab = P†P 的**固定**操作数。
- 波函数系数 c_nG：无随机或固定种子 `SEED = 20261206`（随机用例的 rng 为
  `default_rng(SEED + round(1000·|k|))`），逐带归一化；立方用例取 q_x / q_y / q_z 三个
  对称带，各向同性用例取单带。
- Python 侧**不**因本卡改动。
- 生成命令（仓库根目录，纯串行，与 rank 数无关）：

  ```
  micromamba run -n abk-py python tools/gen_stress_nonlocal_golden.py
  ```

  运行输出（解析 vs FD 的差距表）为本 README 的容差来源。无随机漂移；同一 numpy 版本下
  各 `.txt` 逐字节可复现（已用 sha256 前后一致核对：见文末）。

## 能量与解析式（与 C++ 严格同源）

固定参考胞的 `{G+k 集合, c_nG, f_nk, 径向表, C}`，只做仿射变形
`q(ε) = (1+ε)^{-T}q`、`R_a(ε) = (1+ε)R_a`、`Ω(ε) = det(1+ε)·Ω₀`（固定分数坐标）：

```
E_k(ε)   = (1/Ω(ε))·Σ_n f_nk·becp_n(ε)†·C·becp_n(ε)
becp_n(ε) = Σ_G conj(P[G,a](ε))·c_nG
P[G,a](ε) = 4π(−i)^l·Y_lm(q̂)·R_p(|q|)·e^{−i q·R_a},   q = G+k
R_p(|q|)  = Σ_k (rβ)_{p,k}·r_k·rab_k·j_l(|q|r_k)
```

**相位应变不变**：分数坐标固定 ⇒ `q(ε)·R_a(ε) = q·R_a` 精确不变（`∂(q·R)/∂ε` 中
`−(q_iR_j) + (q_iR_j)` 相消）⇒ ∂P/∂ε 只来自 β̃ 的角向与径向部分，**相位无导数**。
`KbProjectorDerivativeTest.MatchesFiniteDifferenceOfFactorization` 用
`calc_kb_factorization` 的独立中心差分逐列钉住这一点（含 G+k=0 行）。

### ∂β̃/∂ε 的两条分解（l = 0 / 1）

```
β̃_p(q) = 4π(−i)^l·Y_lm(q̂)·R_p(|q|)
∂β̃/∂ε_ij = 4π(−i)^l·[ (∂Y_lm/∂ε_ij)·R_p + Y_lm·R_p'(|q|)·∂|q|/∂ε_ij ]
∂|q|/∂ε_ij = −q_i q_j/|q|      （唯一求导原语 ∂|q|²/∂ε = −2 q_i q_j 的 |q| 形式）
```

- **角向**：`l = 0` 时 `∂Y_00/∂ε_ij = 0`（s 通道只有径向项；`KbRadialDerivativeTest`
  与退化 FD 都覆盖）；`l = 1` 时对 `Y_1m = √(3/4π)·q_comp/|q|`（comp = {−1→y, 0→z, 1→x}）
  求商法则：

  ```
  ∂Y_1m/∂ε_ij = √(3/4π)·[ −δ_{j,comp}·q_i/|q| + q_comp·q_i q_j/|q|³ ]
  ```

  第一项来自 `q_comp(ε)` 的应变依赖（仅当应变列与 comp 同向），第二项来自 `1/|q|`。
  `|q| = 0`（G+k=0）时整列投影子被遮蔽（测试断言精确 0）。
- **径向**：`R_p′(q) = Σ_k (rβ)_{p,k}·r_k·rab_k·r_k·j_l′(q r_k)`（多一个 r 来自
  `d j_l(qr)/dq`），球 Bessel 导数：

  ```
  j_0′(x) = −j_1(x)
  j_1′(x) = j_0(x) − 2 j_1(x)/x      （x → 0 的极限 1/3）
  ```

  `R_0′(0) = 0` 是 `j_1(0) = 0` 的自然结果；`R_1′(0)` 写成 0（该行被遮蔽）。
  生成器的 `j1` 在 `x < 1` 用收敛幂级数、`x ≥ 1` 用闭式，与 C++ 稳定分支一致到舍入。
  锚点：单点网格闭式（`SinglePointGridMatchesClosedForm`）、高斯 β 连续变换闭式
  （`GaussianBetaMatchesContinuousTransform`，`∫₀^∞ r²·e^{−ar²}·j_0(qr) dr = √π/(4a^{3/2})·e^{−q²/4a}`）。

### 组装与生产公式

`∂E/∂ε` 经 `∂Ω/∂ε_ij = δ_ij·Ω` 与 `∂becp/∂ε` 两项；C 实对称使两个 `conj(dbecp)·becp`
交叉项相等，故

```
σ^nl_ij = −δ_ij·G_k/Ω² + (2/Ω²)·Σ_n f_nk·Σ_ab C_ab·Re[conj(dbecp^{ij}_{n,a})·becp_{n,b}]
G_k     = Σ_n f_nk·Σ_ab C_ab·conj(becp_{n,a})·becp_{n,b}     （实标量，全局）
```

- 对角项 `−δ_ij·G_k/Ω² = −δ_ij·E_k/Ω`：`becp` 已是全 G 归约后的输入 ⇒ `G_k` 是全局标量，
  在归约结果上加一次。
- 通量项系数 `2/Ω²` 是「∂becp 的 1/Ω」与「∂Ω 的 1/Ω²」两项之和的唯一正确值：
  `E_k ∝ 1/Ω`，`σ = (1/Ω)∂E/∂ε` 对 Ω 再除一次 ⇒ `1/Ω²`。
- 单 k 点粒度：k 权重由 driver 乘，本核只接受该 k 点的 `f_nk`。

## report ⑤ 的 `−ε_nk·q_ab` 项：USPP 增强重叠污染，NCPP 必须排除（FD 钉死）

report 的表达式含一项 `−ε_nk·⟨β_a|β_b⟩`（`q_ab = Σ_G conj(P_bare[G,a])P_bare[G,b]`）。
本仓库实现的是 **NCPP（S = I）** 模型：能量 `E_k(ε)` 对**固定系数** c_nG 的应变导数只有
上面的 `−δG_k/Ω² + 2/Ω²·flux`，**没有** q_ab 项。证据链三层：

1. **独立前向 FD（生成器）**：对同一份固定系数、同一仿射变形做
   `E(ε) = (1/(Ω₀·det))Σ_n f_n·becp(ε)†C·becp(ε)`（P 在 `q(ε)`、`R_a(ε)` 上重建，
   应变投影子 `∂P/∂ε` 由角向 + 径向闭式给出）。把 report 的 q_ab 项按同一括号归一化
   加进解析值（`analytic_overlap`，所加量记录在 `overlap_shift`），它偏离 FD **数个量级**：

   | 用例 | max\|analytic−fd\|（正确，不含 q） | max\|analytic_overlap−fd\|（含 q 错值） | max\|overlap_shift\| |
   |---|---|---|---|
   | `si_cubic_symmetric` | 1.581e-07 | 3.780e+03 | 3.780e+03 |
   | `si_triclinic_general` | 3.572e-09 | 2.631e+01 | 2.631e+01 |
   | `si_small_cell_strong_flux` | 1.204e-07 | 5.316e+03 | 5.316e+03 |

   即：**不含 q 的解析值与 FD 一致到 1e-7 量级，加入 q 项后偏出 10^1–10^3**。
   `KbTrapPinningTest` 永久断言 `|with_overlap−fd| > 1e-2`、`|without_overlap−fd| < 1e-5`、
   `|overlap_shift| > 1e-2` 且 `analytic_overlap − analytic = −overlap_shift`（符号/归一自洽）。
2. **测试侧完全独立 FD（`KbDegenerateFiniteDifferenceTest`）**：在测试代码里用闭式
   `j_0/j_1`、实球谐与相位重建 P/C/能量（不调被测导数核、不读本目录数据），对
   dbecp 做中心差分（h = 1e-4），同样只在通量恒等式 `σ = σ_diag + 2/Ω²·flux` 上闭合
   （实测最大偏差 1.1e-10，判据 `DERIVATIVE_FD_TOL = 1e-8`）；该恒等式不含 q_ab。
3. **隔壁 investigator 确证（上下文隔离获得，非本仓库读取）**：q_ab 是**超软赝势（USPP）
   增强重叠**的应变项，仅在 USPP 的 `tvanp` 标志激活时存在，NCPP 恒为零；相位
   `(G+k)·R` 在分数坐标固定下应变不变，故 `∂P/∂ε` 只来自 β̃ 的角向 + 径向导数。

结论：`calc_kb_projector_overlap`（bare 球上的 `P†P`）**只**作为钉死该陷阱的操作数，
生产路径的系数必须为 0；`KbProjectorOverlapTest` 另用单点网格的闭式
`q_00 = Σ_G |√(4π)·(rβ)·r·rab·j_0(qr)|²`（单投影子、单原子原点）与厄米性钉住该操作数本身
正确（`OVERLAP_ANCHOR_TOL = 1e-10`）。

### Ω 幂约定差异（非物理矛盾）

report 以**矩阵元**书写（能量隐含 `1/Ω` 已提出），其应力通量出现 `1/Ω` 单因子；
本仓库显式保留能量约定 `E = (1/Ω)·becp†C·becp`，`σ = (1/Ω)∂E/∂ε` 再除一次 Ω，
故通量系数是 `2/Ω²`（对角项同理 `−δ·G_k/Ω²`）。两者只差归一化约定；换算到同一
能量口径后一致。这也是 `analytic_flipped` / `analytic_doubled` 钉死的对象：
把通量整体取负，或把 `2/Ω²` 错写成 `4/Ω²`，都必须被 FD 否决。

## 符号 / 错系数 / q 项的钉死表（生成器实际运行输出）

表列为相对 `fd_nonlocal` 的 `max|…−fd|`。门限：`SIGN_PINNING_MIN_GAP = 1e-3`、
`TRAP_PINNING_MIN_GAP = 1e-2`；正确解析值另有 `GOLDEN_CENTRAL_TOL = 1e-5`。

| 用例 | analytic（正确） | flipped（通量取反） | doubled（4/Ω²） | overlap（加 q_ab） |
|---|---|---|---|---|
| `si_cubic_symmetric` | 1.581e-07 | 1.009e-01 | 5.047e-02 | 3.780e+03 |
| `si_triclinic_general` | 3.572e-09 | 7.135e-03 | 3.567e-03 | 2.631e+01 |
| `si_small_cell_strong_flux` | 1.204e-07 | 1.143e+00 | 5.714e-01 | 5.316e+03 |

`KbSignPinningTest` 还要求翻转/错系数差距 > `1e4 ×` 正确差距（钉死余量），本表均满足
（最小余量：`triclinic` 的 7.135e-03 / 3.572e-09 ≈ 2.0e6）。

能量侧一致性交叉校验（生成器打印）：分解能量 vs `calc_kb_operator` 稠密能量
`max|E_decomposition − E_dense|` = 5.684e-14 / 5.551e-16 / 4.619e-14（三用例），
应变后 0 / 1.221e-15 / 3.553e-14 ⇒ 能量口径与 kb.h 同源。

## 归约陷阱（两个，均由 `mpirun -n 2` 抓）

G 集按 T003 分布在各 rank；`becp` 作为输入已是全 G 归约后的全局量（不切、不重复归约），
`wfc_bands` 的 G 列按 `block_slice` 切分。

1. **收缩顺序：本地 dbecp 部分和先收缩，再 allreduce 标量。**
   通量对 dbecp 线性、对 becp 非线性。若先把 dbecp allreduce 成全局量、再在每个 rank
   与全局 becp 收缩，则每个 rank 得到**全量**通量，最后一次 allreduce 会把它放大 **P 倍**。
   `KbReductionTest.GlobalReductionIsObservable` 在本 rank 的 G 行上重算「只做本地部分和」
   的指纹，断言它与内核全局值相差 > `REDUCTION_FINGERPRINT = 1e-2` 的相对量
   （P = 1 / 本 rank 无 G / 本地即全局时跳过）。实现里 `kb_derivative_local` 是
   `(nband, rank)` 的**本地** dbecp 部分和，6 个分量流式计算、立即收缩。
2. **缺最后 6 分量 allreduce。** 6 个应变分量的本地通量存入 `std::array<double, 6>`，
   末尾**一次** `allreduce(cd, local, stress_6, 6)`；漏掉时 P > 1 只剩本地部分和
   （`mpirun -n 2/4` 的 `Golden` 与 `KbReductionTest` 抓；`-n 1` 不可分辨，属预期）。
   对角项 `−δ_ij·G_k/Ω²` 在归约结果上加一次，绝不进本地部分和（否则同样 P 倍放大）。

## 内存（ADR-0019）：流式，禁物化

dbecp 全张量 `(nk, nband, 6, rank)` **绝不物化**：本核逐应变分量算 ∂P（`(ng,rank)` 复用
同一 scratch）→ 立即收缩成 6 个标量；只有 `(nband, rank)` 的 dbecp 活到收缩完。
**禁 ng×ng、禁 (ng, rank, 6) 稠密表**；`q_ab` 也只有 `rank×rank`。
`KbMemoryTest.StreamingLargeSphereDoesNotMaterializeDerivative` 用 ng = 20000、rank = 12、
2 带的大球：物化 6 分量张量会触发 ~20 MB 堆分配，ng×ng 更会 ~6 GB，零分配探针
（`operator new` 计数）与有限性断言同时否决。`KbMemoryTest.ZeroAllocationAndScratchReuse`
另钉住热路径零分配、scratch 可复用/脏 scratch 覆盖与越界写哨兵。

## 用例清单

三个 Si 用例共同：`nproj = 2`（UPF 的 l = 0, 1 各一）、`nmesh = 1141`、`rank = natom × 4`
（l=0 占 1 列、l=1 占 3 列，列序 (l, m, atom, projector)）。k 权重未乘（单 k 点）。
H 用例 `nproj = 3`（l = [0, 0, 1]）、`nmesh = 1180`、`rank = natom × 5`。

| 文件 | cell（Bohr） | cutoff (Ha) | 原子 / 波函数 | k | ng | nbare | rank | nband | Ω (Bohr³) | 用途 |
|---|---|---|---|---|---|---|---|---|---|---|
| `si_cubic_symmetric.txt` | `6·I` | 6 | 2 原子 {0, (½,½,½)}；3 带 q_x/q_y/q_z（各 f=4） | 0 | 147 | 147 | 8 | 3 | 216 | 立方锚点（对角相等、非对角 ~1e-19）、对称带 |
| `si_triclinic_general.txt` | `[[4,0,0],[0.6,5,0],[0.2,0.4,6.5]]` | 4 | 3 原子分数坐标（一般位）；3 随机带，f = 0.85/0.4/0 | (0.23, 0.41, −0.19) | 47 | 49 | 12 | 3 | 130 | 复数 c、三斜非对角、零占据带（跳过分支） |
| `si_small_cell_strong_flux.txt` | `4·I` | 8 | 1 原子原点；单各向同性带 f=8 | (0.4, −0.3, 0.2) | 70 | 81 | 4 | 1 | 64 | 小胞大通量、单原子 R=0、单带 |
| `h_multi_projector.txt` | `4·I` | 4 | 2 原子 {0, (½,½,½)}；2 随机带，f = 0.85/0.4 | (0.23, 0.41, −0.19) | 25 | 27 | 10 | 2 | 64 | **同 l 多投影子**（真实 H 的 l = [0,0,1]，rank 5/原子）：∂P/∂ε 列走查与 `kb_column_rank` 一致 |

三例的解析应力分量在 `3.6e-3 – 2.5e-1` Hartree/Bohr³（`small_cell` 最大 0.253），
避免大数相减吞掉 FD 信号；`cubic` 的非对角解析值为 `O(1e-19)`。
`ng` 对 2/4 均不整除（147、47、70 / 4 = 36.75、11.75、17.5），4 段块切分下每 rank 的
`ng` 不同，覆盖本地部分和合并。

## 文件格式

纯空白分隔 token 流（`%.17g` 精确回读），键值顺序固定：

```
version 1
case <name>
reference python_stress_nonlocal_term_finite_difference
impose_cubic 0|1
ng <ng>                          # 本用例 G+k 球行数
nbare <nbare>                    # bare G 球行数（q_ab 的固定操作数）
nmesh <nmesh>                    # 径向网格点数（UPF mesh.size()）
nproj <nproj>                    # 投影子数（UPF nonlocal.beta 数）
rank <rank>                      # 投影子通道维数 = natom·Σ_l channel_projectors_l·(2l+1)
nband <nband>
natom <natom>
volume <Ω>
cutoff <Ha>
fd_step <h>                      # 生成器 FD 步长（1e-3）
angular_momenta <nproj 个 int>
grid_radius <nmesh>              # UPF mesh.r（Bohr）
grid_weights <nmesh>             # UPF mesh.rab
beta_radial <nproj·nmesh>        # UPF nonlocal.beta（r·β(r)）
projector_coupling <nproj²>      # UPF nonlocal.dij（Hartree）
channel_coupling <rank²>         # calc_kb_factorization 的 C（同 kb.h 规则）
atom_positions <3·natom>         # 参考胞笛卡尔坐标（Bohr）
g_shifted <3·ng>                 # q = G+k（Bohr⁻¹）
reference_g_cart <3·nbare>       # bare G（Bohr⁻¹）
wfc_bands <2·nband·ng> <Re Im>... # 固定平面波系数 c_nG（逐带回读后归一化）
occupation <nband>               # f_nk（单 k 点）
kb_overlap <2·nband·rank> <Re Im>...   # becp（calc_kb_factorization 输出）
projector_overlap <2·rank²> <Re Im>...  # q_ab = P_bare†P_bare（陷阱操作数）
analytic 6 <Voigt 6>             # 正确生产公式（不含 q_ab）
analytic_flipped 6 <Voigt 6>     # 通量整体取反
analytic_doubled 6 <Voigt 6>     # 通量系数 4/Ω²
analytic_overlap 6 <Voigt 6>     # analytic − overlap_shift（加 report 的 q 项）
overlap_shift 6 <Voigt 6>        # 所加 q 项（2/Ω²·Σ f·ε_nk·q_ab 收缩）
fd_nonlocal 6 <Voigt 6>          # 独立前向 FD
trace_fd_nonlocal <Tr>           # 体变迹独立 FD（h·I 变形）
```

Voigt 顺序与 C++ `STRAIN_COMPONENTS` 一致：`xx/yy/zz/yz/xz/xy`（工程剪切，非张量分量）。
FD 约定（ASE 半入口径）：`ε_ij = ε_ji = strain/2`，
`σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)`，`E(ε)` 由生成器的
`CaseReference.energy_at` 在变形后的 `q`、`R_a`、`Ω` 上重建。

判据汇总（测试侧常量）：`GOLDEN_ANALYTIC_TOL = 1e-12`（相对，纯求和顺序差 1e-16 量级）、
`GOLDEN_CENTRAL_TOL = 1e-5`（实测最大 1.581e-07，两个量级余量）、`ANCHOR_TOL = 1e-12`、
`PROJECTOR_FD_TOL = 1e-5`（∂P/∂ε 实测 ~1e-9）、`DERIVATIVE_FD_TOL = 1e-8`（实测 1.1e-10）、
`SIGN_PINNING_MIN_GAP = 1e-3`、`TRAP_PINNING_MIN_GAP = 1e-2`、`REDUCTION_FINGERPRINT = 1e-2`。

## 并行切分（一份文件服务 P = 1/2/4）

G+k 球与波函数列是**全局数组**；C++ 测试用 `block_slice` 按 `cd.rank()/cd.size()` 做
**块切分**（不复制）：第 r 个 rank 拿 `[ng·r/P, ng·(r+1)/P)` 的 G 行与对应的 `wfc_bands`
列。`becp`、`C`、径向表、原子位置、`Ω` 与 `f_nk` 都是全局量（`becp` 是 `hpsi_kb` 已归约的
输出，按契约**不切**）。内核逐分量求本地 dbecp 部分和并与**全局** becp 收缩成 6 个本地标量，
末尾一次 allreduce，再在归约结果上各加一次对角项（`−δ·G_k/Ω²`）。
`stress_nonlocal_test` 在 `-n 2` / `-n 4` 下覆盖非整除块切分、`G+k = 0` 行只落某 rank、
以及上述两个归约陷阱的可观测性。

## 可复现性核对（sha256）

三个数据文件生成前后逐字节一致：

```
2ac3b4bae0d6253dc0c2a1343d4d7ade3c892af47c36977871bc653e1e0dd034  si_cubic_symmetric.txt
c3500d44fb2f891ac23efa88910c9ecc2c6a5df35329e02c87eb57de186a8528  si_small_cell_strong_flux.txt
0911858e247b1957cedb6ee6188b8bd22b9f0cfce1d0b0f132d0abc89affcc7d  si_triclinic_general.txt
```
