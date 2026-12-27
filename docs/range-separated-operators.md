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

- 短程（U1：`method` 显式分派，旧裸 `V_loc·m` 公式已删除；ADR-0087 增补 A2）：
  · `method="mask"`（修复版，显式可选；与盒 S1 同参时复用盒 S1）：`v_sr,κ(r) = v_loc,κ(r) − (m * v_loc,κ)(r)`
    （`m` = `build_mask` 径向表，`∫m d³r = 1`，`r > r_c,κ` 严格 0；`eta` 默认 15.0、逐物种
    `mask_rc` 默认取盒 `rc_by_species`）；
  · `method="erf"`（别名 `"erfc"` 入口归一为 `"erf"`）：`v_sr,κ(r) = v_loc,κ(r) + Z_κ·erf(β_er·r)/r`
    （`beta_er` 默认 0.5 Bohr⁻¹、`rmax_sr` 默认 20.0 Bohr、`tol_sr_boundary` 默认 1e-7 Ha）。
  盒侧在**自有盒格点**上逐点求值（`box_short_values`）；盒力/应力消费其空间梯度表
  `box_short_gradient`（`∂/∂R_a = −∇_r`）。盒 S1 的 `v_sr` 恒为 mask 方法：`init_vloc_lr_g`
  用其它方法/参数时 `v_sr_source != "box_s1"`，盒 hpsi/能量/力/应力会显式报错（禁静默混加）。
- 长程倒空间修正：`V_lr(G) = vloc_g(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)`，其中
  `S_κ(G) = Σ_{a∈κ} e^{−iG·τ_a}`（结构因子）且 `v̂_sr,κ(q) = 4π∫ v_sr,κ(r)·sinc(qr)·r²dr`
  （`calc_short_radial_fourier` 求积）。范围分离恒等式 `V_sr(G) + V_lr(G) = vloc_g(G)` 由 `1/Ω`
  归一闭合（G 空间逐位闭合；V_lr 重构恒等式实测误差 `2.1e-16`）。`V_lr(G)` 由 `init_vloc_lr_g` 一次性驻留；`init_vloc_lr_g`
  默认 `method=None` ⇒ `"erf"`（ADR-0087 增补 A4 用户裁决，PW 与 AO 同为 `"erf"`；`"erfc"` 为
  `"erf"` 别名；`"mask"` 保留为显式可选）。裁决依据（干净非盒实测，Si.pz-n-nc.UPF）：`erf`
  在 `g_cut=4 Bohr⁻¹`（`n_G=515`）点势自漂移 `2.2e-7 Ha`、矩阵元自差 `1.3e-7 Ha`；mask
  非盒默认需 `g_cut=8`（`n_G=4385`）才到 `1e-5 Ha`；两收敛方法矩阵元互差 `1.95e-6 Ha`。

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

- 测量日期：2026-12-27（W6-5 四轨重测）；脚本 `bench/range_separation_perf.py`（墙钟只报告，非 CI 门；禁 `assert t_box < t_canon`）。输出：`/tmp/w6_5_perf_{threads,mpi1,mpi2,gpu}.json`。
- 硬件/软件：AMD Ryzen 7 9700X（12 逻辑核 / 6 物理核，WSL2）；NVIDIA GeForce RTX 5060（sm_120，8151 MiB 可见显存）；CUDA runtime 12.9（驱动 13.050）、CuPy 13.6.0；Python 3.15.2（threads/MPI，NumPy 2.5.5）与 Python 3.12（GPU，NumPy 2.5.5）。
- 体系与网格：2 原子 Si fcc 原胞（`a = 5.43 Å`，`Si.pz-n-nc.UPF`，Γ-only，`cutoff = 8.0 Ha`，`η = 15`，`nband = 8`，球阶 `(6, 7)`），FFT 网格 `21×21×21 = 9261` 点；`r_c = 2.0 / 2.5 / 3.5` 三档。这是**小体系网格**，盒/FFT 固定开销占比高，结论不可直接外推到大体系。
- 口径：每档预热 3 次、计时 10 次，表中耗时为中位数 `[min, max]`（单位 ms）；`calc_stress` 含 canonical 全局路径。所有墙钟数字与显存观测仅作参考，不作为 CI 断言。
- **状态口径（W6-5 勘误）**：`state_mode = shared_frozen_canonical_state`——每个 `r_c` 只做一次 canonical 本征解/占据/密度/势刷新，先建齐全部盒缓存（含球格点），再冻结 `wfc`/`rho` 逐位指纹；三策略 `calc_energy` 分项全部在同一冻结态下计算，每算完一项立即逐位校验 `wfc`/`rho` 未变（`frozen_state_unchanged = True`），因此 `energy_diff_vs_canonical` 是纯算子离散泛函差。计时仍按各策略自身盒本征解态测量，`timing_state_mode = per_strategy_box_eigensolve_state`，两者不可混读。

### 7.2 (a) threads 与 GPU 各策略各 `r_c` 单次耗时（ms，中位数 [min, max]）

**threads 轨**

| `r_c` (Bohr) | 策略 | `hpsi` | `calc_energy` | `forces` | `calc_stress` |
|---:|---|---:|---:|---:|---:|
| 2.00 | canonical（基准） | 0.922 [0.893, 0.959] | 0.523 [0.484, 0.554] | 0.545 [0.530, 0.583] | 125.393 [122.183, 128.939] |
| 2.00 | box_uniform（均匀盒） | 6.969 [6.570, 7.430] | 12.539 [12.234, 15.518] | 27.662 [24.956, 30.887] | 163.740 [159.091, 174.910] |
| 2.00 | box_spherical（球格点盒） | 5.107 [4.702, 16.683] | 4.555 [4.488, 52.490] | 23.047 [22.594, 28.980] | 162.946 [154.445, 170.408] |
| 2.50 | canonical（基准） | 0.912 [0.900, 1.016] | 0.533 [0.494, 0.567] | 0.561 [0.538, 0.603] | 126.039 [122.063, 130.873] |
| 2.50 | box_uniform（均匀盒） | 9.553 [9.182, 9.852] | 14.760 [13.718, 50.971] | 29.789 [26.698, 31.460] | 166.927 [161.741, 173.025] |
| 2.50 | box_spherical（球格点盒） | 8.075 [6.186, 21.640] | 6.876 [4.610, 48.670] | 24.534 [23.698, 33.451] | 167.949 [159.134, 171.902] |
| 3.50 | canonical（基准） | 0.955 [0.925, 1.135] | 0.507 [0.484, 1.013] | 0.566 [0.530, 0.637] | 127.772 [124.181, 130.096] |
| 3.50 | box_uniform（均匀盒） | 22.680 [22.145, 23.139] | 21.872 [19.576, 49.538] | 33.630 [31.265, 34.906] | 169.171 [166.293, 173.098] |
| 3.50 | box_spherical（球格点盒） | 12.839 [12.524, 23.867] | 9.586 [8.242, 59.617] | 24.831 [24.332, 30.478] | 166.121 [158.029, 172.346] |

**GPU 轨（RTX 5060 sm_120）**

| `r_c` (Bohr) | 策略 | `hpsi` | `calc_energy` | `forces` | `calc_stress` |
|---:|---|---:|---:|---:|---:|
| 2.00 | canonical（基准） | 1.174 [1.031, 2.664] | 1.186 [0.958, 1.465] | 4.119 [3.777, 6.692] | 49.261 [40.107, 63.982] |
| 2.00 | box_uniform（均匀盒） | 52.853 [42.123, 58.381] | 24.203 [23.453, 28.192] | 13.366 [12.900, 14.307] | 46.640 [44.630, 68.336] |
| 2.00 | box_spherical（球格点盒） | 38.959 [32.902, 43.823] | 15.837 [14.779, 16.734] | 7.830 [7.729, 8.396] | 38.080 [36.328, 43.967] |
| 2.50 | canonical（基准） | 1.239 [1.003, 2.244] | 1.224 [0.983, 1.805] | 3.917 [3.328, 9.855] | 46.225 [42.136, 56.660] |
| 2.50 | box_uniform（均匀盒） | 53.161 [49.181, 63.001] | 25.487 [23.273, 31.023] | 8.675 [8.116, 9.430] | 39.812 [37.006, 43.586] |
| 2.50 | box_spherical（球格点盒） | 38.133 [34.648, 46.025] | 15.606 [14.773, 22.024] | 8.011 [7.602, 8.148] | 38.321 [35.988, 41.681] |
| 3.50 | canonical（基准） | 1.317 [1.094, 2.808] | 1.249 [0.997, 1.969] | 4.107 [3.633, 6.689] | 49.520 [42.335, 74.904] |
| 3.50 | box_uniform（均匀盒） | 65.761 [53.543, 95.482] | 32.333 [25.660, 49.158] | 11.831 [10.681, 24.901] | 54.391 [47.910, 79.045] |
| 3.50 | box_spherical（球格点盒） | 35.699 [32.324, 39.829] | 16.270 [15.165, 16.798] | 8.150 [7.652, 8.770] | 38.751 [37.465, 54.941] |

### 7.3 (b) MPI r1 / r2 中位耗时（ms）与域通信字节（B）

`OP_BOX_DOMAIN_STATS` 10 槽定义见 `include/adm/binding/cpu_calculation_context.h:768-771`；本表列出槽 2–6：槽 2 = 全网格集合通信字节（all rank 和，恒 0）；槽 3 = 紧凑 flat overlap `allreduce` 调用次数（每 rank）；槽 4 = 紧凑 flat overlap `allreduce` 字节（每 rank）；槽 5 = 窄 halo z 平面交换发送字节（all rank 和）；槽 6 = 窄 halo z 平面交换接收字节（all rank 和）。

| `r_c` | ranks | 策略 | `hpsi` | `calc_energy` | `forces` | `calc_stress` | 槽 2 | 槽 3 | 槽 4 | 槽 5 | 槽 6 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.00 | 1 | canonical（基准） | 1.301 | 2.492 | 0.753 | 126.478 | 0 | 0 | 0 | 0 | 0 |
| 2.00 | 1 | box_uniform（均匀盒） | 7.325 | 6.108 | 22.805 | 161.846 | 0 | 20 | 20480 | 0 | 0 |
| 2.00 | 1 | box_spherical（球格点盒） | 5.587 | 5.008 | 23.560 | 169.982 | 0 | 20 | 20480 | 0 | 0 |
| 2.50 | 1 | canonical（基准） | 1.307 | 2.522 | 0.771 | 125.685 | 0 | 0 | 0 | 0 | 0 |
| 2.50 | 1 | box_uniform（均匀盒） | 11.527 | 10.249 | 24.170 | 165.797 | 0 | 20 | 20480 | 0 | 0 |
| 2.50 | 1 | box_spherical（球格点盒） | 7.540 | 7.331 | 23.927 | 168.051 | 0 | 20 | 20480 | 0 | 0 |
| 3.50 | 1 | canonical（基准） | 1.300 | 2.440 | 0.753 | 124.878 | 0 | 0 | 0 | 0 | 0 |
| 3.50 | 1 | box_uniform（均匀盒） | 24.263 | 22.777 | 27.281 | 171.071 | 0 | 20 | 20480 | 0 | 0 |
| 3.50 | 1 | box_spherical（球格点盒） | 13.245 | 13.268 | 25.203 | 170.417 | 0 | 20 | 20480 | 0 | 0 |
| 2.00 | 2 | canonical（基准） | 0.860 | 1.590 | 0.563 | 78.471 | 0 | 0 | 0 | 0 | 0 |
| 2.00 | 2 | box_uniform（均匀盒） | 4.568 | 3.593 | 20.715 | 114.682 | 0 | 20 | 20480 | 5080320 | 5080320 |
| 2.00 | 2 | box_spherical（球格点盒） | 4.102 | 3.108 | 20.331 | 115.236 | 0 | 20 | 20480 | 50803200 | 50803200 |
| 2.50 | 2 | canonical（基准） | 0.900 | 2.113 | 0.646 | 78.032 | 0 | 0 | 0 | 0 | 0 |
| 2.50 | 2 | box_uniform（均匀盒） | 6.186 | 5.279 | 21.780 | 116.959 | 0 | 20 | 20480 | 5080320 | 5080320 |
| 2.50 | 2 | box_spherical（球格点盒） | 4.782 | 3.705 | 20.763 | 117.040 | 0 | 20 | 20480 | 50803200 | 50803200 |
| 3.50 | 2 | canonical（基准） | 0.857 | 1.874 | 0.552 | 79.141 | 0 | 0 | 0 | 0 | 0 |
| 3.50 | 2 | box_uniform（均匀盒） | 13.096 | 12.281 | 24.331 | 121.636 | 0 | 20 | 20480 | 5080320 | 5080320 |
| 3.50 | 2 | box_spherical（球格点盒） | 8.034 | 6.965 | 21.717 | 118.298 | 0 | 20 | 20480 | 45158400 | 45158400 |

### 7.4 (c) `r_c` 截断扫描：共享冻结态能量偏差与耗时折中、GPU 传输字节与显存

能量偏差列 = 盒策略 − canonical（**同一冻结 canonical 态**，单位 Ha），取自各 JSON 的 `energy_diff_vs_canonical`；threads/GPU/MPI r1/r2 四轨逐项一致到 `≤1e-15 Ha`。

| `r_c` | 策略 | Δ`energy` | Δ`vloc` | Δ`nonlocal` | `hpsi` 中位 (ms) | 盒短程点数 |
|---:|---|---:|---:|---:|---:|---:|
| 2.00 | canonical（基准） | +0.000e+00 | +0.000e+00 | +0.000e+00 | 0.922 | 18522 |
| 2.00 | box_uniform（均匀盒） | -4.873e-05 | -2.184e-06 | -4.654e-05 | 6.969 | 18522 |
| 2.00 | box_spherical（球格点盒） | -3.377e-01 | -2.184e-06 | -3.377e-01 | 5.107 | 18522 |
| 2.50 | canonical（基准） | +0.000e+00 | +0.000e+00 | +0.000e+00 | 0.912 | 31250 |
| 2.50 | box_uniform（均匀盒） | -1.409e-06 | -1.305e-06 | -1.037e-07 | 9.553 | 31250 |
| 2.50 | box_spherical（球格点盒） | -1.024e-01 | -1.305e-06 | -1.024e-01 | 8.075 | 31250 |
| 3.50 | canonical（基准） | +0.000e+00 | +0.000e+00 | +0.000e+00 | 0.955 | 65728 |
| 3.50 | box_uniform（均匀盒） | -1.750e-06 | -1.693e-06 | -5.702e-08 | 22.680 | 65728 |
| 3.50 | box_spherical（球格点盒） | +1.458e+00 | -1.693e-06 | +1.458e+00 | 12.839 | 65728 |

GPU 轨同冻结态偏差（与 threads 逐项一致，修复非对角节点索引后旧 `-1.10 Ha` 级伪偏差消失）：

| `r_c` | 策略 | Δ`energy` | Δ`vloc` | Δ`nonlocal` |
|---:|---|---:|---:|---:|
| 2.00 | box_uniform（均匀盒） | -4.873e-05 | -2.184e-06 | -4.654e-05 |
| 2.00 | box_spherical（球格点盒） | -3.377e-01 | -2.184e-06 | -3.377e-01 |
| 2.50 | box_uniform（均匀盒） | -1.409e-06 | -1.305e-06 | -1.037e-07 |
| 2.50 | box_spherical（球格点盒） | -1.024e-01 | -1.305e-06 | -1.024e-01 |
| 3.50 | box_uniform（均匀盒） | -1.750e-06 | -1.693e-06 | -5.702e-08 |
| 3.50 | box_spherical（球格点盒） | +1.458e+00 | -1.693e-06 | +1.458e+00 |

GPU D2H / H2D 字节观测（临时包装 `cupy.asnumpy` / `ndarray.get` / `cupy.asarray` 计数，`sum` / `max_call` 单位 B）与池占用：

| `r_c` | 策略 | D2H `sum` | D2H `max_call` | H2D `sum` | H2D `max_call` | `gpu_pool_used_bytes` |
|---:|---|---:|---:|---:|---:|---:|
| 2.00 | canonical（基准） | 696320 | 148176 | 368584 | 148176 | 27540992 |
| 2.00 | box_uniform（均匀盒） | 37310 | 36224 | 513072 | 148176 | 27540992 |
| 2.00 | box_spherical（球格点盒） | 37310 | 36224 | 513216 | 148176 | 27654656 |
| 2.50 | canonical（基准） | 696320 | 148176 | 368584 | 148176 | 43222016 |
| 2.50 | box_uniform（均匀盒） | 37310 | 36224 | 614896 | 250000 | 43222016 |
| 2.50 | box_spherical（球格点盒） | 37310 | 36224 | 615040 | 250000 | 43335680 |
| 3.50 | canonical（基准） | 696320 | 148176 | 368584 | 148176 | 85696512 |
| 3.50 | box_uniform（均匀盒） | 37310 | 36224 | 890720 | 525824 | 85696512 |
| 3.50 | box_spherical（球格点盒） | 37310 | 36224 | 890864 | 525824 | 85810176 |

显存口径说明：`cudaMemGetInfo` 进程级 `free_bytes` 由 `7,359,954,944 B` 降至 `6,776,946,688 B`，差 `583,008,256 B`（约 `0.54 GiB`）为进程级显存占用；cupy 内存池 `gpu_pool_before = 0`、`gpu_pool_after = 0`（池在这组结束时已释放，不作池增长证据）；上表 `gpu_pool_used_bytes` 为各档池用量观测。

### 7.5 诚实性能结论与机制 H 精度敏感项

**性能结论（禁粉饰）**：在本小体系（21³ 网格、2 Si 原子、8 能带）上网格与盒固定开销占主导，盒策略多数工况明显慢于 canonical：threads `hpsi` canonical `0.922–0.955 ms` vs box_uniform (r_c=2.0) `6.969 ms`、box_uniform (r_c=3.5) `22.680 ms`、box_spherical (r_c=3.5) `12.839 ms`；`calc_energy`/`forces` 盒同样明显慢于 canonical（threads 基准约 `0.51–0.53`/`0.55–0.57 ms`，盒 `calc_energy` 约 `4.56–21.87 ms`、`forces` 约 `23.05–33.63 ms`）。GPU `hpsi` canonical `1.174–1.317 ms` vs box_spherical `35.70–38.96 ms`、box_uniform `52.85–65.76 ms`；**唯一部分略快的是 GPU 盒 `calc_stress`（box_spherical `38.08–38.75 ms`、box_uniform r_c=2.0/2.5 `39.81–46.64 ms` vs canonical `46.23–49.52 ms`，但 box_uniform r_c=3.5 为 `54.39 ms` 反慢）**；GPU 盒 `forces` `7.83–13.37 ms` 仍慢于 GPU canonical `3.92–4.12 ms`。MPI r2 上 canonical `hpsi`/`forces` 约 `0.86–0.90`/`0.55–0.65 ms`，盒策略约 `4.10–13.10`/`20.33–24.33 ms`，同样盒更慢；域统计槽 2 恒 0，但盒引入窄 halo 平面交换（槽 5/6：uniform `5,080,320 B`、spherical `45,158,400–50,803,200 B`）与 flat allreduce（槽 3/4：20 次 / `20,480 B`）。表 7.2/7.3 如实给出各档数字，**不得写成「盒策略已更快」**；盒加速需在大体系/更多能带/更高截断下重测。

**勘误注记（W6-5）**：旧版指南与 `/tmp/w6_4_perf_*.json` 中「`box_spherical` 非局域偏差 `-1.212 / -0.151 / +0.533 Ha` 随 `r_c` 不单调且不收敛、原因不明」的解释**作废**。旧脚本让每个 `(r_c, strategy)` 行用**被测算子自己**做本征解/密度刷新得到的态当基准，低精度球盒算子的自产态被推向高激发（Hartree 可偏高到 ~`1.34 Ha` vs 物理态 ~`0.90 Ha`），把同冻结态下 `(6, 7)` 的真实 Δ`nonlocal` `-0.337672 Ha` 放大成 `-1.212037 Ha`（约 `3.6×`）；并且旧 GPU 非对角晶胞的节点索引 bug 又叠加了更大的伪偏差。W6-5 改为共享冻结 canonical 态后，四轨实测 Δ`nonlocal` 一致（见表 7.4）：`r_c = 2.0 / 2.5 / 3.5` 下 `(6, 7)` 为 `-3.377e-1 / -1.024e-1 / +1.458e+00 Ha`，而 Δ`vloc` 仅 `-2.184e-6 / -1.305e-6 / -1.693e-6 Ha`（局域部分准确），`box_uniform` Δ`nonlocal` 为 `-4.654e-5 / -1.037e-7 / -5.702e-8 Ha`。

**机制 H 精度敏感项真因：默认球盒径向 6 节点欠分辨（非盒泛函 FD 错误）**。冻结 canonical 态下 threads 实测径向阶收敛（`spherical_radial_order` / `spherical_angular_order`，Δ`nonlocal` 单位 Ha，`hpsi`/`calc_energy` 中位单位 ms）：

| 球求积阶 `(径向, 角阶)` | 每盒球点数 | Δ`nonlocal` @2.0 | Δ`nonlocal` @2.5 | Δ`nonlocal` @3.5 | `hpsi` @2.0/@2.5/@3.5 (ms) | `calc_energy` @2.0/@2.5/@3.5 (ms) |
|---|---:|---:|---:|---:|---|---|
| `(6, 7)`（默认） | 156 | -3.377e-1 | -1.024e-1 | +1.458e+00 | 4.759 / 7.322 / 13.929 | 4.337 / 6.474 / 30.483 |
| `(6, 11)` | 300 | -3.381e-1 | — | — | — | — |
| `(6, 17)` | 660 | -3.381e-1 | — | — | — | — |
| `(12, 7)` | 312 | +2.909e-2 | -1.831e-2 | +9.760e-3 | 6.061 / 8.574 / 19.312 | 6.257 / 30.169 / 45.400 |
| `(24, 17)`（推荐） | 2640 | +6.110e-5 | +9.601e-5 | +9.978e-5 | 8.933 / 11.397 / 26.725 | 17.182 / 17.342 / 31.367 |
| `(40, 31)` | 14000 | +8.882e-5 | +8.962e-5 | +8.949e-5 | 28.027 / 28.419 / 36.262 | 30.279 / 31.513 / 35.995 |

径向 6→12→24 把 Δ`nonlocal` 从 `~0.3–1.5 Ha` 降到 `~1e-4 Ha`；固定径向 6、把 Lebedev 角阶从 7 提到 11/17（每盒 156→300/660 点）几乎不变（`-3.3767e-1` → `-3.3808e-1 Ha`）；40 径向点不再改善（~`8.9e-5 Ha` 为当前基组/Wang 带限掩码下的残余 floor）。瓶颈明确在**径向节点数**，而非角向阶或 `r_c` 单调收敛。

**可操作收敛建议**：默认球盒求积阶 `(6, 7)`（6 径向 × Lebedev-26 = 156 点/盒）**保持不变**，定位是低成本快速档；`allocate_boxes` 的代码真实参数名为 `spherical_radial_order` 与 `spherical_angular_order`（两者须同时给）。在 `8 Ha` 动能截断、fcc Si 原胞尺度下若要求 `box_spherical` 非局域能量与 canonical 差到 `~1e-4 Ha`，须显式提高 `spherical_radial_order` 到 **24**（如 `spherical_radial_order=24, spherical_angular_order=17`）：实测 Δ`nonlocal` `+6.11e-5 / +9.60e-5 / +9.98e-5 Ha`（`r_c=2.0/2.5/3.5`），每盒 2640 点（2 原子共 5280 点，相对默认 312 点约 16.9×），`hpsi` `8.93 / 11.40 / 26.73 ms`、`calc_energy` `17.18 / 17.34 / 31.37 ms`（canonical `hpsi` 约 `0.92–0.96 ms`、`calc_energy` 约 `0.51–0.53 ms`）；`spherical_radial_order=40` 精度无实质提升而点数涨到 14000/盒、`hpsi` 涨到 28–36 ms，不建议默认采用。

**两层硬门必须区分**：`box_spherical` 的力/应力对**它自身的盒离散能量泛函**是自洽精确的（W4-2/W5 有限差分门已验证），这与它是否逼近 canonical 全局物理算符是两个不同问题；后者取决于求积阶数与 `r_c`，使用者必须按目标精度做显式收敛测试，禁把默认 `(6, 7)` 单档盒能量当作 canonical 物理近似。

**本次 GPU 修复事实（W6-5）**：GPU 非正交晶胞「节点对齐」上盒索引此前误用对角晶格步长 `np.diag(lattice)`（fcc 原胞对角元全为 0），已改为与 C++ `box_grid_index` 同式的分数坐标映射 `frac = box_points · cell⁻¹`、`scaled = frac · refined_shape`、`rint`/`mod`/C-order 展平，在 host 侧代际首次构建一次后下推 workspace 驻留 device 缓存（act 期零重算零 H2D）。非正交 fcc 原胞硬门实测：31250 个盒点与 C++ 驻留表逐位相等、重复调用缓存身份不变且 H2D 计数 0；`upload_wave_to_boxes` 跨轨差 `3.623e-14`（旧式对角算术误差 `76.85`）；冻结态 GPU vs threads `box_uniform` 能量分项差 `0.0`（硬门 `≤1e-10`），Δ`nonlocal` = `0.0 Ha`（硬门 `≤5e-5`）。

---

## 8. 后续优化方向

- 收敛测试：提高 `r_c`（须 `> r_0`，换更小支撑赝势才能降 `r_c`）、`box_refine_by_species`、
  球格点阶数与 `box_margin`，观察盒 E/F/S vs canonical 偏差随参数下降的趋势。
- 性能侧：把 `V_lr`/Hartree/XC 的全局 G 空间路径盒化（当前仍是 canonical），以及
  `nspin = 2` 的穷尽自旋通道覆盖。
