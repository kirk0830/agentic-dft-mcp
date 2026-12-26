# 原子中心算子的掩码范围分离实现指南（以 `vloc`/`vkb` 为案例）

本指南是 ADR-0085（原子中心掩码范围分离框架）的公开配方：前半讲**内置案例**（`vloc` 局域势与
`vkb` 非局域投影的掩码范围分离、自洽能量/力/应力与三轨实现），后半讲**如何用 MCP 通用积木仿写
任意以原子为中心的算符**（G-A 点集 `W`/`Wᵀ`、G-B 基表梯度、G-C 二次型收缩、G-D 形式因子力/能），
并诚实披露当前能力边界与物理近似偏差（机制 H）。

同一份文本同时是 MCP resource `adm://range-separation-guide` 的返回值——本文件与
`python/adm/mcp/_range_sep_guide.py` 的 `RANGE_SEP_RECIPE_GUIDE` 常量**逐字相等**（单源防漂移；
测试断言两者相等，改一处即须同步另一处）。

---

## 1. `vloc` 案例：掩码短程局域势 + 长程倒空间修正

### 1.1 掩码函数

Wang 掩码（PRB 64, 201107(R), 2001）按本仓库数值构造一次性径向表（`adm.scf.atom_box.build_mask(eta, rc, mesh)`）：
在 3D 归一化约束 `∫ m(r) d³r = 1` 下最小化带外能量 `O = ∫_η^{πM} |m_n(q')|² q'² dq'`
（`x = r/r_c`, `q' = q·r_c`, `η = q_c·r_c`, 默认 `η = 15`），等价于一个对称矩阵最小本征值问题；
`r > r_c` 严格为 0。`q_max = 2η/r_c` 是掩码的倒空间带限档位。

### 1.2 长短程分解

对物种 `κ` 的局域势（UPF 径向 `v_loc,κ(r)`）：

- 短程：`v_sr,κ(r) = m_κ(r) · v_loc,κ(r)`（`r > r_c,κ` 严格 0）。盒侧在**自有盒格点**上逐点求值
  （`box_short_values`）；盒力/应力消费其空间梯度表 `box_short_gradient`（`∂/∂R_a = −∇_r`）。
- 长程倒空间修正：`V_lr(G) = vloc_g(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)`，其中
  `S_κ(G) = Σ_{a∈κ} e^{−iG·τ_a}`（结构因子）且 `v̂_sr,κ(q) = 4π∫ v_sr,κ(r)·sinc(qr)·r²dr`
  （`calc_short_radial_fourier` 求积）。范围分离恒等式 `V_sr(G) + V_lr(G) = vloc_g(G)` 由 `1/Ω`
  归一闭合（V_lr 重构恒等式实测误差 `2.1e-16`）。`V_lr(G)` 由 `init_vloc_lr_g` 一次性驻留。

### 1.3 `vkb` 案例：Wang 带限掩码投影与 `Q†DQ`

对每条 KB 通道 `(l, ζ)`：`w_m(r) = β_κ(r)/m_κ(r)`（`r ≤ r_0`，`r_0` = UPF `PP_BETA` 原生
`cutoff_radius`，须严格 `r_c > r_0`，代码绝不静默抬 `r_c`）→ 径向球 Bessel 变换 → 带限
`|q| < q_max = 2η/r_c` → 逆变换（含 `2/π`）→ 掩码回复 `g(r) = w_m'(r)·m_κ(r)`（掩模带限投影子，
`build_masked_projector_spline`）。这一「变换-带限-逆变换」正是文献 `w_{m'm}` 权重在实空间径向
表上的等价实现，本仓库不另写显式 `w_{m'm}` 矩阵。

两档盒求积：

- `kb_strategy="box_uniform"`：均匀盒自有格点（`upload_wave_to_boxes` 同源的盒点 `W`）；
- `kb_strategy="box_spherical"`：球格点 + 8 节点局部 Lagrange（`8×8×8 = 512` 算子，紧凑驻留仅
  `(24·S,)` 权 + `(3·S,)` 基下标 = 每点 `216 B`，**不物化** 512 平铺大表）。

两条路径的算符都必须是严格 Hermitian 的 `Q†DQ`：投影 `A = <χ_box|ψ_box>`，能量
`E_kb_box = (1/Ω)·Σ_n f_n Re(A_n† D A_n)`（`D` 块由 `kb_c_block_layout` 给出）。旧「盒求积 `A`
配 canonical `kb_p` ket 回传」的非 Hermitian 组合已由 ADR-0085 D11 R1 取代删除。

### 1.4 内置离散能量各项与 H/F/S 对应关系

| 项 | 离散能量（`calc_energy` 键） | `H_box ψ`（`hpsi(strategy="box")`） | 力分项（`forces(strategy="box")`） | 应力分项（`calc_stress(strategy="box")`） |
|---|---|---|---|---|
| 动能 | `kinetic`（canonical） | `T ψ`（canonical） | canonical 动能项 | `kinetic`（canonical 保留项） |
| 局域势 | `vloc = E_sr_box + E_lr` | `v_sr[box]·ψ_box + V_lr[G]·ψ` | `F_sr + F_lr` | `local = S_sr_box + S_lr` |
| 非局域 | `nonlocal = E_kb_box = (1/Ω) Σ f_n Re(A†DA)` | `KB_box(ψ)`（Hermitian `Q†DQ`） | `F_kb` | `nonlocal_kb = S_kb_box` |
| Hartree / XC | `hartree`、`xc`（canonical，含自旋感知） | `V_H + V_xc`（canonical） | `F_H + F_xc`（canonical） | `hartree`、`xc`（canonical 保留项） |
| Ewald | `ewald`（caller 备料 `calc_vnn`） | — | `F_ewald` | `ewald`（canonical 保留项） |
| 总能 | `energy`、`free_energy` | — | `F = F_sr + F_kb + F_lr + F_ewald` | 六分量映射 `local/nonlocal_kb/kinetic/hartree/xc/ewald`，`nlcc = 0` |

自洽性证据（已验收）：固定 `ψ` 下 SR/KB 分项 FD 相对误差 `1.5e-8`/`2.7e-9`（另档 `3.1e-8–4.2e-8`），
固定 `rho_g` 下 `F_lr` FD `8.58e-9`；盒自身 SCF 收敛总能位置 FD threads/GPU 在
`1.0e-8–1.22e-6 Ha/Bohr`（硬门 `1e-5`）；跨轨 GPU vs threads 力差 `≤1.89e-14`。
应力：盒自身 SCF 总能六分量 FD 误差 `6.0e-10–1.07e-9 Ha/Bohr³`（硬门 `1e-6`）；GPU 跨轨差
`≤2.43e-17`；MPI `OP_BOX_STRESS` reply 仅 18 个 f64。内置 `vkb`/`vloc` 范围分离离散式与
canonical 的 Rayleigh 配对（`tests/python/test_box_energy.py::test_rayleigh_pairing`）误差
`≤1e-12`。

---

## 2. 四条核心不变量（仿写任意算符都必须守）

1. **`W` 与 `Wᵀ` 严格互伴、算子 Hermitian**：`stencil_gather_points`（`W`）与
   `stencil_scatter_points`（`Wᵀ`，缺省 `scale=None` ⇒ `prod(grid)`）满足无权重内积恒等式
   `<Wψ, φ>_points == <ψ, Wᵀφ>_G`（threads/MPI/GPU 实测 `≤1e-12`）。显式 `scale=1` 是物理格点
   口径（`1/npt` 因子版），用哪一档必须在能量/力配对里前后一致。任何可分离投影项写成
   `Q†DQ`（`D` 实对称），禁「一侧盒求积、另一侧 canonical ket」的非 Hermitian 混搭。
2. **固定盒锚下点位置 `r_p` 与索引不动**：原子移动只重算 `u_p = r_p − R_a` 处的基表值
   （`radial_basis_table(offsets=u_p)`），`W`/`Wᵀ` 的权与基下标表不变；同时保留包含裕度
   （点集须覆盖掩码支撑，位移超出裕度须重锚）。
3. **能量—H—力—应力同一离散求积点/权重/显式归一常数配对**：同一个 `Σ_p w_p (...)`
   同时定义 E、H、F、S 的离散泛函；`normalization`（缺省 1.0）必须显式给，不藏 `1/Ω` 或 `−2`；
   `u` 与 `F` 的符号由调用方按 `normalization` 携带。不动点处 Hartree/XC 链式响应项相消
   （固定 `ψ`/`ρ` 的分项 FD 就是查这一点）。
4. **两级 FD 验证流程**：① 固定 `ψ`/`ρ` 下对每个分项做中心差分（查公式与符号配对）；
   ② 再对**非对称多原子**盒自身 SCF 收敛总能做位置/应变中心差分（查总装与占据/密度响应）。
   禁「单原子对称导致解析量为全零的假象」，禁拿 canonical `forces`/`calc_energy` 的 FD 冒充盒泛函
   FD（两者是不同的离散泛函，见 §3 偏差披露）。

---

## 3. 机制 H 披露：离散泛函精确 ≠ canonical 物理参考高精度

盒 E/F/S 是**紧致掩码盒离散泛函自身的精确自洽导数**（上面的分项 FD 与 SCF 总能 FD 证明），但
**不是** canonical 物理参考的高精度逼近——在小截断盒/粗求积参数下存在离散近似偏差。测试尺度
`L = 8, r_c = 2.5, refine = 1, orders = (10, 13)` 下实测：

- 盒收敛态力与 canonical 力最大绝对差：spherical `2.27e-2 Ha/Bohr`（相对 `2.9%`）；
  粗 uniform `0.406 Ha/Bohr`（相对 `52%`）。
- 盒应力与 canonical 应力最大绝对差：spherical `1.07–1.08e-3`（相对小残余应力 `~44%`）；
  粗 uniform `2.36–2.39e-3 Ha/Bohr³`（相对 `~91%`）。

提高 `r_c`、`refine`（`box_refine_by_species`）与求积阶（球格点 `spherical_radial_order` /
`spherical_angular_order`、盒 `box_margin`）可减小离散近似偏差；使用时应按物理目标做收敛测试，
不要只看本指南给出的单组数字。

**当前能力边界（硬事实）**：内置盒策略仅 Γ 点（`nk = 1, ik = 0`）、`use_nlcc = False`（NLCC 拒支
抛 `NotImplementedError`）；`nspin = 1` 全硬门，`nspin = 2` 为**基本门**（共享自旋无关线性路径、
基本 FD 与跨轨对拍：力 FD `~1e-7–8.5e-7 Ha/Bohr`、应力 FD `~1e-10–3e-9 Ha/Bohr³`，非穷尽自旋
矩阵覆盖）；Hartree/XC/Ewald 仍走 canonical 全局路径，盒加速的收益来自 vloc-SR 与 KB 投影被
局部盒求积替代，**不要把它宣传成「所有算符都已盒化」**。

---

## 4. 三轨高性能工程范式

- **threads**：C++ 热点核（`box_short_values`/`box_short_gradient`、KB 投影、通用二次型收缩
  `calc_quadratic_form_value`/`calc_quadratic_force_contraction`、形式因子力
  `calc_form_factor_force`）在 `CpuCalculationContext` 上零 Python 回调完成内环；
  `@wired` MCP 工具只做参数解析与 metadata 打包。
- **C++ MPI**：属主空间分治（按 z 平面 / 盒归属分给 rank），跨 rank 只交换**窄 halo** 的 z 平面
  点批与 `O(natom)` 小标量归约；禁全网格 `gatherv`/`bcast` 归集。验证方法：读
  `OP_BOX_DOMAIN_STATS`（`adm.rpc.ops.OP_BOX_DOMAIN_STATS`，槽 2 = 全网格集合通信字节、
  槽 5/6 = 窄 halo 平面交换字节），硬断言槽 2 恒 0、槽 5+6 落在与点批规模相关的上界内
  （见 `tests/python/test_point_stencil_mpi.py`）。实测：`H_box` 与独立盒叶在 MPI server 全网格
  集合字节 `= 0`；`33³` 网格 KB 域核 z 平面点对点交换窄 halo 相对旧全 z 方案字节在 r2 降 `8.50×`、
  r4 降 `6.80×`。
- **GPU device-native**：紧凑表常驻 device，内环无 host compose、无整场 D2H；球格点插值用紧凑
  `8×8×8 = 512` 局部 Lagrange（每点 `216 B` 紧凑表账，不物化 512 平铺表）；结果回传只回小数组
  （盒力 D2H 最大 `48 B`；盒应力 reply 18 个 f64）。显存预算意识：8 GB 显存卡上按盒/能带分块，
  以 `box_cache_descriptor` 的 `vram_bytes`/`peak_vram_bytes` 记账。

---

## 5. 用通用积木仿写自定义原子中心算子（G-A..G-D）

### 5.1 积木清单（全部在 `kernel` 组，参数算符中立）

| 能力 | MCP 工具 | 关键参数与返回 |
|---|---|---|
| G-A 点集 `W`/`Wᵀ` | `build_point_stencil`、`point_stencil_tables`、`stencil_gather_points`、`stencil_scatter_points` | `points (npoints,3)`、`atom_of_point`、`mode="lagrange8"`；返回 `data.stencil.token`；`resident_bytes = 24·N·8 + 3·N·8`；gather `input_space="g"`、scatter `output_space="g"`、`scale=None` |
| G-B 基表/梯度 | `radial_basis_table` | `radial_nodes`/`radial_values`（纯数据）、`channel_angular`、`cutoff_radius`、`quantity ∈ {"values","gradient"}`、`offsets (npoint,3)` 或 `radii`+`unit`；梯度行 `3·row + comp = ∇_r`（原子位置导数取负号） |
| G-C 二次型 | `quadratic_form_value`、`quadratic_form_contract` | `projection A (nband,rank)`、`projection_gradient u (nband,rank,ncomp)`、`block_data`（逐块行主序平铺）、`block_offsets`（`nblocks+1`）、`atom_of_column`、`band_weights`、`normalization`；返回 `data.energy` / `data.force (natom,ncomp)` |
| G-D 形式因子 | `field_form_factor_force` | `field_g (npt,)`、`terms=[{"atom_indices":[...],"form_factor":(npt,)}]`、`natom`、`volume`、`g_cart`（threads/GPU）、`normalization`、`positions`/`subset_positions`；返回 `data.force`、`data.energy` |
| 既有原语 | `integrate_boxes`、`upload_wave_to_boxes`、`interpolate_grid`、`inspect_field`/`push_field` | `integrate_boxes(points, weights, f_values, g_values)` = 逐盒 `Σ conj(f)·g·w`（不含 `1/Ω`）；显式数据面读/写回 |

### 5.2 组合五步（以自定义「高斯掩码原子中心投影-二次型 + 指数屏蔽长程」算子为例）

1. **选点集 / stencil**：`build_point_stencil(session_id, points=r_p, atom_of_point=a(p))` 拿
   `token`；点集在固定盒锚下不动。
2. **`W`/`Wᵀ` 或 G-B 基表**：`stencil_gather_points(session_id, stencil=token, batch=psi_G, ik=0,
   input_space="g")` 得 `ψ_p = (W ψ)_p`；`radial_basis_table(session_id, radial_nodes=nodes,
   radial_values=f_table, channel_angular=[0,0], cutoff_radius=r_c, quantity="values",
   offsets=r_p − R_a)` 得 `χ_j(r_p)`，`quantity="gradient"` 得 `∇_r χ_j`（取负号即 `∂χ_j/∂R_a`）。
   投影 `A_{n,j} = Σ_p w_p χ_j(p) ψ_n(p)`（client numpy 或 `integrate_boxes`，两者应一致）。
3. **G-C 短程项 + G-D 长程项**：`quadratic_form_value(..., normalization=c)` 得
   `E_sr = c Σ_n f_n Re(A_n† D A_n)`；`quadratic_form_contract(..., projection_gradient=u,
   normalization=−2c)` 得 `F_sr = −∂E_sr/∂R`（`u = ∂A/∂R` 已含 `−∇_r` 链式法则符号）；
   `field_form_factor_force(..., normalization=N)` 得 `E_tool = −N·Ω·Re Σ_G conj(field_g)·form · Σ_a e^{−iG·R_a}`
   与 `F_tool = −N·Ω·Re Σ_G conj(field_g)·form · (−iG) · e^{−iG·R_a}`——**实测口径是
   `F_tool = +∂E_tool/∂R`**（与「E 带负号」的写法相差一个整体符号）。因此把自定义长程能定义为
   `E_lr = −E_tool`（`N = c_lr > 0` 时即 `E_lr = c_lr·Ω·Re Σ_G conj(field_g)·form·Σ_a e^{−iG·R_a}`
   正号口径）时，`F_tool = −∂E_lr/∂R` 精确配对，可直接进两级 FD；若沿用 `−∂E_tool/∂R` 的定义，
   须自行对 `normalization` 取负号后再配对。
4. **进哈密顿量 / SCF**：自定义项经 `edit_operator_expression(session_id, op="add", name="myop",
   kind="custom", contract={...})` 声明契约（代码永不进 server），`hpsi(session_id, ik=0)` 第 1 轮
   回 `status="awaiting_custom_contribution"` 并导出操作数，client 算好贡献后第 2 轮
   `hpsi(..., custom_contribution={"myop": 句柄或内联载荷})` 回 `status="custom_contribution_applied"`；
   对角表结构项可走 `contract={"structure":"g_diagonal", ...}` 由 server 单轮执行；持久化用
   `save_mod`/`load_mod`（`save_mod(session_id, name, code_refs=...)` → `load_mod(session_id, name,
   mode="replace")`）。也可在 client 侧编排完整 SCF 循环，把 G-A/G-C/G-D 当 server 侧热点。
5. **两级 FD 自检**：先固定 `ψ`/`ρ` 对每个分项做 `R_a ± δ` 中心差分对比 `F_sr`/`F_lr`；再对
   非对称多原子的离散总能量做 FD 与解析力之和对比（目标相对误差 `≤1e-5`，并把实测地板写进
   测试出证）。

### 5.3 最小调用片段（工具名/参数均取真实签名）

```python
from adm.mcp import default_registry, get_session
from adm.mcp._tools_generic_ops import (
    field_form_factor_force, quadratic_form_contract, quadratic_form_value,
)
from adm.mcp._tools_point_stencil import (
    build_point_stencil, point_stencil_tables, radial_basis_table,
    stencil_gather_points, stencil_scatter_points,
)

sid = default_registry().open("threads")
default_registry().get(sid).setup(lattice.ravel(), cutoff, k_cart)

descriptor = build_point_stencil(sid, points=r_p, atom_of_point=atom_of_point)
token = descriptor["data"]["stencil"]["token"]
psi_points = stencil_gather_points(sid, stencil=token, batch=psi_g, ik=0, input_space="g")
adjoint = stencil_scatter_points(sid, stencil=token, point_values=phi_p, output_space="g")
table = radial_basis_table(
    sid, radial_nodes=nodes, radial_values=f_values, channel_angular=[0, 0],
    cutoff_radius=rc, quantity="gradient", offsets=r_p - R_atom,
)
energy = quadratic_form_value(sid, projection=A, block_data=D, block_offsets=offsets,
                              band_weights=f, normalization=c)
force = quadratic_form_contract(sid, projection=A, projection_gradient=u, block_data=D,
                                block_offsets=offsets, atom_of_column=atom_of_column,
                                band_weights=f, normalization=-2.0 * c)
long_range = field_form_factor_force(sid, field_g=field, terms=terms, natom=natom,
                                     volume=volume, g_cart=g_cart, normalization=-c_lr,
                                     positions=positions)
```

MPI 轨注意：`stencil_gather_points`/`stencil_scatter_points` 只支持 `input_space="g"` /
`output_space="g"`（传 `"grid"` 显式 `NotImplementedError`，因全网格回传被禁）；
`field_form_factor_force` 的 `g_cart` 可省，`positions` 在三轨均作为显式原子位置生效
（MPI 下优先用各 term 自带 `subset_positions`，否则用 `positions` 按 `atom_indices` 取行；
都缺省时须 server 端已 `allocate_forces` + `set_positions_charges` 准备驻留 `positions`，
否则返回可恢复 `error` 而非崩溃）。GPU 轨 `radial_basis_table` 的 `boundary` 只支持
`"not_a_knot"`。

### 5.4 诚实边界（自定义项的现有契约）

- `strategy="box"` 内置快路径与自定义表达式/`custom_contribution` **显式互斥**：
  `hpsi(..., strategy="box", custom_contribution=...)` 或当前表达式非缺省时抛
  `ValueError("strategy='box' 与自定义表达式 / custom_contribution 二选一")`。
- 非对角 `kind="custom"` 项走 **client 两轮贡献环**，**不在** server 端 Davidson 内执行任意
  agent 代码（就不进 server 内置 `eigensolve`/`solve_warm`）；想让自定义项进入本征循环，请在
  client 侧编排迭代或用 `hpsi` 两轮协议叠加到 `Hψ`。
- 内置盒 `eigensolve(strategy="box")` 只消费内置盒 `H_box`；不要假设它可以吃自定义表达式。

---

## 6. 内置案例的纯 MCP 入口（顺序 setup 链）

```text
init_session → setup → allocate_eigensolve / allocate_kb / allocate_rho / allocate_potential
→ allocate_forces / allocate_stress → set_positions_charges → init_pwproj_tables
→ init_kbproj_vloc_core_tables → init_gplusk_ekin_kb → init_rho_from_atomic → init_wfc
→ allocate_boxes(rc_by_species=[rc], eta=15, spherical_radial_order=..., spherical_angular_order=...)
→ init_box_cache(pseudopotential=upf_ref) → calc_vh_vloc_vxc(...) / push_field(field="vloc_g")
→ potential_grid → init_vloc_lr_g
→ hpsi(strategy="box", kb_strategy=...) / eigensolve(strategy="box")
→ calc_energy(strategy="box") / forces(strategy="box") / calc_stress(strategy="box")
```

`positions` 变动后必须重跑 `allocate_boxes` → `init_box_cache` → `init_vloc_lr_g`（`s2_key` /
指纹失效；同 key 重复调用 `build_count` 不增）。`read_upf`/`make_mp_kmesh`/`calc_vnn` 是无会话
备料（`calc_vnn` 给 `ewald_energy` 与 `alpha`）。

---

## 7. 性能实测参考（非 CI 门）


### 7.1 测量口径与环境

- 测量日期：2026-12-27；脚本 `bench/range_separation_perf.py`（墙钟只报告，非 CI 门；禁 `assert t_box < t_canon`）。
- 硬件/软件：AMD Ryzen 7 9700X（12 逻辑核 / 6 物理核，WSL2）；NVIDIA GeForce RTX 5060（sm_120，8151 MiB 可见显存）；CUDA runtime 12.9（驱动 13.050）、CuPy 13.6.0；Python 3.15.2（threads/MPI，NumPy 2.5.5）与 Python 3.12（GPU，NumPy 2.5.5）。
- 体系与网格：2 原子 Si fcc 原胞（`a = 5.43 Å`，`Si.pz-n-nc.UPF`，Γ-only，`cutoff = 8.0 Ha`，`η = 15`，`nband = 8`，球阶 `(6, 7)`），FFT 网格 `21×21×21 = 9261` 点；`r_c = 2.0 / 2.5 / 3.5` 三档。这是**小体系网格**，盒/FFT 固定开销占比高，结论不可直接外推到大体系。
- 口径：每档预热 3 次、计时 10 次，表中为中位数 `[min, max]`（单位 ms）；`calc_stress` 含 canonical 全局路径。所有墙钟数字与显存观测仅作参考，不作为 CI 断言。

### 7.2 (a) threads 与 GPU 各策略各 `r_c` 单次耗时（ms，中位数 [min, max]）

**threads 轨**

| `r_c` (Bohr) | 策略 | `hpsi` | `calc_energy` | `forces` | `calc_stress` |
|---:|---|---:|---:|---:|---:|
| 2.0 | canonical（基准） | 0.926 [0.889, 1.244] | 0.518 [0.499, 0.627] | 0.583 [0.538, 0.667] | 127.970 [120.223, 131.497] |
| 2.0 | box_uniform（均匀盒） | 6.950 [6.734, 8.238] | 12.672 [11.548, 17.790] | 28.796 [27.359, 29.950] | 169.404 [166.020, 173.728] |
| 2.0 | box_spherical（球格点盒） | 5.356 [4.901, 23.390] | 4.890 [4.077, 52.923] | 23.491 [23.089, 28.775] | 164.086 [158.876, 173.553] |
| 2.5 | canonical（基准） | 0.947 [0.917, 1.022] | 0.542 [0.493, 0.565] | 0.554 [0.536, 0.587] | 126.592 [122.324, 131.621] |
| 2.5 | box_uniform（均匀盒） | 8.964 [8.651, 9.235] | 13.810 [13.071, 15.330] | 30.675 [28.027, 32.030] | 168.821 [163.824, 174.596] |
| 2.5 | box_spherical（球格点盒） | 5.908 [5.771, 7.668] | 5.674 [4.870, 7.102] | 23.994 [23.426, 24.637] | 165.760 [161.722, 170.659] |
| 3.5 | canonical（基准） | 0.975 [0.938, 1.053] | 0.562 [0.495, 0.598] | 0.584 [0.551, 0.618] | 130.776 [122.625, 133.377] |
| 3.5 | box_uniform（均匀盒） | 24.341 [23.413, 25.592] | 38.652 [20.539, 64.316] | 34.403 [32.633, 36.220] | 175.378 [168.998, 178.152] |
| 3.5 | box_spherical（球格点盒） | 12.858 [12.335, 29.698] | 9.902 [9.739, 52.462] | 25.198 [24.946, 30.383] | 170.533 [166.481, 175.967] |

**GPU 轨（RTX 5060 sm_120）**

| `r_c` (Bohr) | 策略 | `hpsi` | `calc_energy` | `forces` | `calc_stress` |
|---:|---|---:|---:|---:|---:|
| 2.0 | canonical（基准） | 1.376 [1.032, 3.960] | 1.218 [1.056, 1.559] | 4.433 [3.675, 7.007] | 50.369 [44.364, 60.496] |
| 2.0 | box_uniform（均匀盒） | 53.571 [51.259, 58.167] | 26.324 [24.950, 28.348] | 14.160 [13.836, 14.842] | 48.560 [45.727, 51.583] |
| 2.0 | box_spherical（球格点盒） | 40.406 [34.457, 47.424] | 16.392 [15.947, 23.373] | 9.073 [8.278, 12.218] | 42.089 [35.805, 55.030] |
| 2.5 | canonical（基准） | 1.490 [1.048, 4.776] | 1.350 [1.044, 2.467] | 5.211 [3.980, 13.484] | 48.732 [43.266, 59.525] |
| 2.5 | box_uniform（均匀盒） | 57.903 [54.796, 82.373] | 27.514 [25.866, 36.569] | 9.443 [9.017, 10.395] | 43.194 [38.311, 45.300] |
| 2.5 | box_spherical（球格点盒） | 38.437 [33.444, 47.514] | 16.705 [16.160, 19.380] | 9.041 [8.306, 9.577] | 42.473 [40.384, 54.830] |
| 3.5 | canonical（基准） | 1.536 [1.205, 1.984] | 1.360 [1.199, 2.297] | 4.724 [3.850, 10.835] | 49.915 [46.622, 57.831] |
| 3.5 | box_uniform（均匀盒） | 59.129 [55.028, 67.439] | 27.445 [26.917, 29.689] | 11.587 [11.184, 13.965] | 44.379 [41.457, 46.709] |
| 3.5 | box_spherical（球格点盒） | 39.403 [36.405, 45.559] | 16.060 [15.685, 16.840] | 8.827 [8.530, 9.129] | 40.862 [38.391, 44.733] |

### 7.3 (b) MPI r1 / r2 中位耗时（ms）与域通信字节（B）

`OP_BOX_DOMAIN_STATS` 10 槽定义见 `include/adm/binding/cpu_calculation_context.h:768-771`；本表列出槽 2–6：槽 2 = 全网格集合通信字节（all rank 和，恒 0）；槽 3 = 紧凑 flat overlap `allreduce` 调用次数（每 rank）；槽 4 = 紧凑 flat overlap `allreduce` 字节（每 rank）；槽 5 = 窄 halo z 平面交换发送字节（all rank 和）；槽 6 = 窄 halo z 平面交换接收字节（all rank 和）。

| `r_c` | ranks | 策略 | `hpsi` | `calc_energy` | `forces` | `calc_stress` | 槽 2 | 槽 3 | 槽 4 | 槽 5 | 槽 6 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | 1 | canonical（基准） | 1.276 | 2.459 | 0.761 | 127.789 | 0 | 0 | 0 | 0 | 0 |
| 2.0 | 1 | box_uniform（均匀盒） | 7.249 | 5.926 | 23.099 | 165.727 | 0 | 20 | 20480 | 0 | 0 |
| 2.0 | 1 | box_spherical（球格点盒） | 5.489 | 4.741 | 23.384 | 171.001 | 0 | 20 | 20480 | 0 | 0 |
| 2.5 | 1 | canonical（基准） | 1.311 | 2.479 | 0.779 | 126.768 | 0 | 0 | 0 | 0 | 0 |
| 2.5 | 1 | box_uniform（均匀盒） | 12.647 | 10.899 | 24.401 | 167.134 | 0 | 20 | 20480 | 0 | 0 |
| 2.5 | 1 | box_spherical（球格点盒） | 7.748 | 7.514 | 24.434 | 172.413 | 0 | 20 | 20480 | 0 | 0 |
| 3.5 | 1 | canonical（基准） | 1.312 | 2.538 | 0.780 | 127.819 | 0 | 0 | 0 | 0 | 0 |
| 3.5 | 1 | box_uniform（均匀盒） | 24.273 | 23.048 | 27.478 | 172.749 | 0 | 20 | 20480 | 0 | 0 |
| 3.5 | 1 | box_spherical（球格点盒） | 13.673 | 13.185 | 26.120 | 179.018 | 0 | 20 | 20480 | 0 | 0 |
| 2.0 | 2 | canonical（基准） | 0.877 | 1.585 | 0.587 | 81.865 | 0 | 0 | 0 | 0 | 0 |
| 2.0 | 2 | box_uniform（均匀盒） | 4.640 | 3.476 | 20.842 | 120.345 | 0 | 20 | 20480 | 5080320 | 5080320 |
| 2.0 | 2 | box_spherical（球格点盒） | 3.984 | 3.166 | 20.804 | 116.978 | 0 | 20 | 20480 | 50803200 | 50803200 |
| 2.5 | 2 | canonical（基准） | 0.962 | 2.065 | 0.548 | 82.000 | 0 | 0 | 0 | 0 | 0 |
| 2.5 | 2 | box_uniform（均匀盒） | 6.977 | 5.720 | 22.055 | 122.922 | 0 | 20 | 20480 | 5080320 | 5080320 |
| 2.5 | 2 | box_spherical（球格点盒） | 4.759 | 4.004 | 21.562 | 120.419 | 0 | 20 | 20480 | 50803200 | 50803200 |
| 3.5 | 2 | canonical（基准） | 1.001 | 2.538 | 0.596 | 81.444 | 0 | 0 | 0 | 0 | 0 |
| 3.5 | 2 | box_uniform（均匀盒） | 13.984 | 12.796 | 24.718 | 124.620 | 0 | 20 | 20480 | 5080320 | 5080320 |
| 3.5 | 2 | box_spherical（球格点盒） | 8.525 | 7.531 | 22.045 | 122.052 | 0 | 20 | 20480 | 45158400 | 45158400 |

### 7.4 (c) `r_c` 截断扫描：能量偏差与耗时折中、GPU 传输字节与显存

能量偏差列 = 盒策略 − canonical（同一状态，单位 Ha），取自各 JSON 的 `energy_diff_vs_canonical`（threads 轨）：

| `r_c` | 策略 | Δ`energy` | Δ`vloc` | Δ`nonlocal` | `hpsi` 中位 (ms) | 盒短程点数 |
|---:|---|---:|---:|---:|---:|---:|
| 2.0 | canonical（基准） | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.926 | 18522 |
| 2.0 | box_uniform（均匀盒） | -4.914e-05 | -2.184e-06 | -4.696e-05 | 6.950 | 18522 |
| 2.0 | box_spherical（球格点盒） | -1.212e+00 | -4.459e-06 | -1.212e+00 | 5.356 | 18522 |
| 2.5 | canonical（基准） | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.947 | 31250 |
| 2.5 | box_uniform（均匀盒） | -1.409e-06 | -1.306e-06 | -1.037e-07 | 8.964 | 31250 |
| 2.5 | box_spherical（球格点盒） | -1.515e-01 | -1.192e-06 | -1.515e-01 | 5.908 | 31250 |
| 3.5 | canonical（基准） | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.975 | 65728 |
| 3.5 | box_uniform（均匀盒） | -1.750e-06 | -1.693e-06 | -5.702e-08 | 24.341 | 65728 |
| 3.5 | box_spherical（球格点盒） | 5.325e-01 | -1.272e-06 | 5.325e-01 | 12.858 | 65728 |

GPU 轨同态偏差（如实列出，**显著大于** threads 轨，说明 GPU 路径在小网格上同样须按 `r_c` 收敛验证）：

| `r_c` | 策略 | Δ`energy` | Δ`vloc` | Δ`nonlocal` |
|---:|---|---:|---:|---:|
| 2.0 | box_uniform（均匀盒） | -1.246e+01 | 4.198e+00 | -1.666e+01 |
| 2.0 | box_spherical（球格点盒） | -8.794e-01 | 9.224e-02 | -9.717e-01 |
| 2.5 | box_uniform（均匀盒） | -1.478e+01 | 3.443e+00 | -1.822e+01 |
| 2.5 | box_spherical（球格点盒） | 3.530e-02 | 1.836e-01 | -1.483e-01 |
| 3.5 | box_uniform（均匀盒） | -1.600e+01 | 1.760e+00 | -1.775e+01 |
| 3.5 | box_spherical（球格点盒） | 6.418e-01 | 1.497e-01 | 4.920e-01 |

GPU D2H / H2D 字节观测（临时包装 `cupy.asnumpy` / `ndarray.get` / `cupy.asarray` 计数，`sum` / `max_call` 单位 B）与池占用：

| `r_c` | 策略 | D2H `sum` | D2H `max_call` | H2D `sum` | H2D `max_call` | `gpu_pool_used_bytes` |
|---:|---|---:|---:|---:|---:|---:|
| 2.0 | canonical（基准） | 696320 | 148176 | 368584 | 148176 | 27392512 |
| 2.0 | box_uniform（均匀盒） | 37310 | 36224 | 513072 | 148176 | 27392512 |
| 2.0 | box_spherical（球格点盒） | 37310 | 36224 | 513216 | 148176 | 27506176 |
| 2.5 | canonical（基准） | 696320 | 148176 | 368584 | 148176 | 42971648 |
| 2.5 | box_uniform（均匀盒） | 37310 | 36224 | 614896 | 250000 | 42971648 |
| 2.5 | box_spherical（球格点盒） | 37310 | 36224 | 615040 | 250000 | 43085312 |
| 3.5 | canonical（基准） | 696320 | 148176 | 368584 | 148176 | 85170688 |
| 3.5 | box_uniform（均匀盒） | 37310 | 36224 | 890720 | 525824 | 85170688 |
| 3.5 | box_spherical（球格点盒） | 37310 | 36224 | 890864 | 525824 | 85284352 |

显存口径说明：cupy 内存池 `gpu_pool_before = 0`、`gpu_pool_after = 0`（该口径未捕获到池增长，不作池增长证据）；`cudaMemGetInfo` 进程级 `free_bytes` 由 `7,359,954,944 B` 降至 `6,776,946,688 B`，差 `583,008,256 B`（约 `0.54 GiB`）为进程级显存占用；上表 `gpu_pool_used_bytes` 为各档池用量观测。

### 7.5 诚实性能结论与机制 H 精度敏感项

**性能结论（禁粉饰）**：在本小体系（21³ 网格、2 Si 原子、8 能带）上网格与盒固定开销占主导，盒策略多数工况明显慢于 canonical：threads `hpsi` canonical `0.926 ms` vs box_uniform (r_c=2.0) `6.950 ms`、box_uniform (r_c=3.5) `24.341 ms`、box_spherical (r_c=3.5) `12.858 ms`；`calc_energy`/`forces` 盒同样明显慢于 canonical（threads 基准约 `0.52`/`0.58 ms`，盒 `calc_energy` 约 `4.9–38.7 ms`、`forces` 约 `23.5–34.4 ms`）。GPU `hpsi` canonical `1.376 ms` vs box_spherical (r_c=2.0) `40.406 ms`（约 40 ms 档，box_uniform 约 53–59 ms）；**唯一略快的是 GPU 盒 `calc_stress`（box_spherical `40.9–42.5 ms`、box_uniform `43.2–48.6 ms` vs canonical `48.7–50.4 ms`）**。MPI r2 上 canonical `hpsi`/`forces` 约 `0.88–1.00`/`0.55–0.60 ms`，盒策略约 `3.98–13.98`/`20.8–24.7 ms`，同样盒更慢；域统计槽 2 恒 0，但盒引入窄 halo 平面交换（槽 5/6：uniform `5,080,320 B`、spherical `45,158,400–50,803,200 B`）与 flat allreduce（槽 3/4：20 次 / `20,480 B`）。表 7.3 如实给出各档数字，**不得写成「盒策略已更快」**；盒加速需在大体系/更多能带/更高截断下重测。

**机制 H 精度敏感项：`box_spherical` 非局域（KB）能量偏差随 `r_c` 大且不单调**

| `r_c` (Bohr) | Δ`energy` (Ha) | Δ`nonlocal` / KB (Ha) | Δ`vloc` (Ha) | `hpsi` 中位 (ms) |
|---:|---:|---:|---:|---:|
| 2.0 | -1.212037e+00 | -1.212032e+00 | -4.458737e-06 | 5.356 |
| 2.5 | -1.514787e-01 | -1.514776e-01 | -1.192115e-06 | 5.908 |
| 3.5 | 5.325133e-01 | 5.325146e-01 | -1.271904e-06 | 12.858 |

醒目事实：`box_spherical` 在 `r_c = 2.0 / 2.5 / 3.5` 的总能偏差几乎全部来自非局域 KB 分量（`-1.212032` / `-0.151478` / `+0.532515 Ha`），局域 `vloc` 偏差仅 `-4.46e-6` / `-1.19e-6` / `-1.27e-6 Ha`；误差随 `r_c` 增大**不单调收敛且变号**，不能用「截断不够」单因解释。可能原因（基于数据，不作定论）：球格点 8 节点 7 次局部 Lagrange 求积与 Wang 带限掩码投影 `g(r) = w_m'(r)·m_κ(r)` 在给定球阶 `(6, 7)`、盒包含裕度与 21³ 基网格下的离散失配；`E_kb_box` 是 Hermitian `Q†DQ` 离散泛函（自身 FD 自洽），但与 canonical 全局网格 KB 算符不是同一离散算符，且盒/球点集随 `r_c` 重构会改变误差符号。对照 `box_uniform` 同三档 Δ`nonlocal` 仅 `-4.70e-5` / `-1.04e-7` / `-5.70e-8 Ha`，说明该大偏差特定于 `box_spherical` 求积/带限投影组合；GPU 轨同态偏差更大（见表 7.4）。**这是精度敏感项：使用者必须按 `r_c`、球阶与求积做收敛验证，禁把任何单档盒能量当作 canonical 物理近似使用。**

---

## 8. 后续优化方向

- 收敛测试：提高 `r_c`（须 `> r_0`，换更小支撑赝势才能降 `r_c`）、`box_refine_by_species`、
  球格点阶数与 `box_margin`，观察盒 E/F/S vs canonical 偏差随参数下降的趋势。
- 性能侧：把 `V_lr`/Hartree/XC 的全局 G 空间路径盒化（当前仍是 canonical），以及
  `nspin = 2` 的穷尽自旋通道覆盖。
