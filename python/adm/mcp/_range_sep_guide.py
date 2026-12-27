"""SERVER_INSTRUCTIONS 单源模块：基础段 + 原子中心算子范围分离实现段与公开配方文档（ADR-0085 A3.4）。

为什么独立成模块：``server.py`` 已在 500 代码行硬门顶格（ADR-0028 §1），把基础 instructions
常量与新增的范围分离段/公开配方文档移到这里，``server.py`` 只保留两行拼接（import + 赋值），
``from adm.mcp.server import SERVER_INSTRUCTIONS`` 契约不变（ADR-0085 A3.4.1）。

``RANGE_SEP_RECIPE_GUIDE`` 与仓库公开文档 ``docs/range-separated-operators.md`` **逐字相等**
（单源防漂移，测试断言：改一处即须同步另一处）。
"""

from __future__ import annotations

from ._range_sep_perf_tables import PERF_MEASUREMENT_MARKDOWN

#: 基础 instructions（原 ``server.py`` 内联常量，逐字迁入；ADR-0085 A3.4.1）。
BASE_SERVER_INSTRUCTIONS = (
    "周期性 DFT（LDA-PZ / NCPP）SCF 原语服务器：**你是编排者**，一轮一轮自己调原语（agent 即引擎），"
    "每条都是独立 tool，禁跳步。\n"
    "\n"
    "先解锁再干活（渐进式披露）：默认只见 core 组（会话管理与 allocate_*）+ 导航 tool "
    "select_tool_group。\n"
    "select_tool_group(groups=[\"prep\"]) 解锁备料 tool；组名映射：prep=备料，kernel=热点核，"
    "scf=非热点数值，data=数据平面（inspect_field/push_field），validation=验证/性能，"
    "expression=算符表达式，mod=admmod。\n"
    "典型解锁顺序：prep → kernel+scf → data → validation（解锁自动触发 tool 列表变更通知）。\n"
    "\n"
    "SCF 循环模型（自洽 = 定点迭代，不是线性流水线）：密度 ρ → 势（calc_vh_vloc_vxc → "
    "potential_grid）→ 逐 k 本征求解（solve_warm/eigensolve）→ 占据（calc_occupation）→ "
    "新密度（accumulate_rho）→ 判据 drho 与 |ΔF| 双过（calc_drho + check_rho_e_conv）→ "
    "mix_rho 回到势；收敛后 forces / calc_stress。\n"
    "自适应本征阈值：dr2 = calc_density_residual_energy(rho_out, rho_in) → ethr = "
    "get_davidson_conv_thr(ethr_prev, dr2, n_electrons, floor=5e-12) → eigensolve/solve_warm("
    "energy_tolerance=ethr)；ethr_prev 由你自己跨轮携带（复位用 anchor）。\n"
    "密度振荡：调 mix_rho 的 alpha 或 restart=True；占据异常：查 nbands / sigma / kweights。\n"
    "\n"
    "会话外备料（无 session_id）：read_upf/make_mp_kmesh/generate_gbas_k/estimate_nbands/"
    "calc_vnn/calc_symmetry_ops/calc_ir_kpoints → init_session → setup → allocate_* → "
    "init_gplusk_ekin_kb / "
    "init_kbproj_vloc_core_tables / set_positions_charges / init_rho_from_atomic / "
    "init_wfc（每 k）；⟨G|f⟩ 投影另走 init_pwproj_tables → pwproj(ik)（只回句柄+列块元数据，"
    "不回传 P 本体）。\n"
    "\n"
    "单位：长度 Bohr、能量 Hartree、k 与 G Bohr⁻¹、力 Hartree/Bohr、应力 Hartree/Bohr³。\n"
    "大数组只回句柄 ``buf://session/<id>/<field>``（驻留场）或 ``buf://prep/<kind><n>``："
    "把句柄字符串当参数传回即可，别把几万个数搬进 JSON；元素数 ≤4096 内联在 metadata 的 ``data`` 里。\n"
    "要拿大场到自己的 numpy：``inspect_field(transport=\"shm\"|\"socket\")`` 回传输描述符，"
    "写回用 ``push_field`` 对应载荷；都不可用时回 ``error.code``，不静默降级。\n"
    "每条返回值都是自描述 metadata：``physical_description`` / ``format`` / ``units`` / "
    "``context`` / ``diagnostics`` / ``affordances``（下一步该调谁）/ ``handles`` / "
    "``error``（失败时 ``code`` 机器可读）。\n"
    "失败不是异常而是同构 metadata：**报错先读 ``affordances``** 再改参数或补前置；"
    "**重 setup 后所有旧句柄与视图作废，须重取**。\n"
    "\n"
    "admmod（RSI 持久化环）：算符表达式 + 结构表可存成个人 mod 包（``save_mod`` → "
    "``~/.adm/mods/<name>/``，manifest.json + tables/*.npy + code/*.py），跨会话新进程里 "
    "``load_mod`` 重建表达式与表、把 code 引用回给你自己重挂（``list_mods`` 枚举）。"
    "mod 里写什么算符、怎么组织粒度是**你的创作自由**；机制只保证容器可存载 + 契约校验 + "
    "三轨同形，server 永不执行 mod 代码。"
)

#: 精炼「范围分离与自定义原子中心算子实现」段（≤25 行，测试断言 ``len(splitlines()) <= 25``）。
RANGE_SEP_INSTRUCTIONS = "\n".join([
    "范围分离与自定义原子中心算子实现（完整配方：MCP resource adm://range-separation-guide 与",
    "docs/range-separated-operators.md）：",
    '1) 内置案例入口：vloc/vkb 走 strategy="box"（vkb 另给 kb_strategy∈{"box_uniform","box_spherical"}），',
    "   hpsi/eigensolve/calc_energy/forces/calc_stress 均支持；顺序 setup 链 =",
    "   allocate_boxes → init_box_cache → vloc_g 就绪（calc_vh_vloc_vxc 或 push_field）→ init_vloc_lr_g；",
    "   positions 变动须重跑该链（盒原点重锚）。",
    "2) 通用积木（kernel 组，参数算符中立，零 KB/UPF 语义）：",
    "   G-A build_point_stencil / point_stencil_tables / stencil_gather_points(W) / stencil_scatter_points(Wᵀ)；",
    "   scale 缺省 None = prod(grid) 给出无权重内积精确伴随 <Wψ,φ>=<ψ,Wᵀφ>，显式 scale=1 是 1/npt 版；MPI 仅 g 端；",
    "   G-B radial_basis_table（值 / ∇_r 梯度，原子位置导数 = −∇_r）；",
    "   G-C quadratic_form_value / quadratic_form_contract（E=c·Σ_n f_n Re(A†DA)；导数=c·Re Σ_n f_n conj((DA))·u；",
    "   normalization 显式，不藏 1/Ω 或 −2）；",
    "   G-D field_form_factor_force（E=−c·Ω·Re Σ_G conj(field_g)·form_factor·Σ_a e^{−iG·R_a}，F=−∂E/∂R_a）。",
    "3) 组合五步：选点集/stencil → W/Wᵀ 或 G-B 基表/梯度 → G-C 短程可分离项 + G-D 长程形式因子项 →",
    '   edit_operator_expression(kind="custom", contract=...) + hpsi 两轮 custom_contribution（或 client SCF 循环）→',
    "   两级 FD 自检（固定 ψ/ρ 分项 FD，再非对称多原子盒自身 SCF 总能 FD；禁单原子对称全零假象）。",
    '4) 诚实边界：strategy="box" 与自定义表达式/custom_contribution 互斥（hpsi 抛 ValueError）；非对角 custom 项走',
    "   client 两轮环，不进 server 内置 Davidson；内置盒 Γ-only、use_nlcc=False、nspin=1 全门 / nspin=2 基本门；",
    "   小 r_c/粗求积下盒 E/F/S 与 canonical 有离散近似偏差（非盒泛函 FD 错误），按物理目标做收敛测试；",
    "   默认球盒求积阶 (6,7) 为低成本档，8 Ha 下 box_spherical 要与 canonical 差 ~1e-4 Ha 需径向阶 24。",
])

#: 完整公开配方文档（与仓库 ``docs/range-separated-operators.md`` 逐字相等）。
RANGE_SEP_RECIPE_GUIDE = (r"""# 原子中心算子的掩码范围分离实现指南（以 `vloc`/`vkb` 为案例）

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

"""
    + PERF_MEASUREMENT_MARKDOWN
    + r"""
---

## 8. 后续优化方向

- 收敛测试：提高 `r_c`（须 `> r_0`，换更小支撑赝势才能降 `r_c`）、`box_refine_by_species`、
  球格点阶数与 `box_margin`，观察盒 E/F/S vs canonical 偏差随参数下降的趋势。
- 性能侧：把 `V_lr`/Hartree/XC 的全局 G 空间路径盒化（当前仍是 canonical），以及
  `nspin = 2` 的穷尽自旋通道覆盖。
""")

__all__ = [
    "BASE_SERVER_INSTRUCTIONS",
    "RANGE_SEP_INSTRUCTIONS",
    "RANGE_SEP_RECIPE_GUIDE",
]
