# 变更记录（CHANGELOG）

格式：`## [版本] - YYYY-MM-DD`；只记**对外可见**的变化（产品入口 / tool 面 / 物理能力 / 环境前置）。
内部重构与卡级细节在 `.qoder/docs/tasks/` 与 `.qoder/docs/adr/`（本地私有，ADR-0044），不在此重复。

## [0.1.3] - 2026-12-27

### 新增

- **原子中心掩码范围分离盒算子（ADR-0085）与策略工具面**：`hpsi` / `eigensolve` / `calc_energy` /
  `forces` / `calc_stress` 新增 `strategy`（`"canonical"` 默认逐位不变 / `"box"`）与 `kb_strategy`
  （`"box_uniform"` / `"box_spherical"`）；自洽盒能量/力/应力三轨（threads / MPI / GPU）可用，
  支持非正交晶胞与 `nspin=2` 基本门（后者输入形状/通道约定见指南）；`allocate_boxes` 支持非正交
  分数几何参数，新增 `init_box_cache` / `init_vloc_lr_g` 两个 MCP 盒初始化工具。MCP 工具总数现为
  **85**（渐进式披露分组不变，默认 core 工具数不变）。
- **去算符通用积木（G-A 到 G-D，8 个 `kernel` 组 MCP 工具）**：
  - `build_point_stencil` / `point_stencil_tables`：构建任意点集插值核与基表；
  - `stencil_gather_points` / `stencil_scatter_points`：任意点集插值采样与精确回散（W/Wᵀ 对偶）；
  - `radial_basis_table`：径向/球谐基值与梯度表；
  - `quadratic_form_value` / `quadratic_form_contract`：通用二次型能量与力收缩；
  - `field_form_factor_force`：形式因子力与能量。
  缩放因子显式可传，不绑定 UPF / KB 驻留，供 agent 在公开原语上自行仿写新算符。
- **公开实现指南与 MCP 资源**：`docs/range-separated-operators.md`（README 已加链接）与 MCP 资源
  `adm://range-separation-guide`、`SERVER_INSTRUCTIONS` 新增段，含非内置算子纯公开原语仿写方法与
  三轨实测性能/精度表。

### 变更

- **版本元数据对齐**：Python 包版本与 MCP server 版本统一对齐到 `0.1.3`（此前停留在 `0.1.0`）。

### 修正

- `generate_gbas_k` 工具诊断统计误遍历全局基字典键导致的 `TypeError` 修复，正确返回逐 k 平面波数
  `ng_per_k` 与 `nk`；产物句柄载荷结构不变。
- 修复非正交（非对角晶格，如 fcc 原胞）晶胞下 GPU 节点对齐盒点索引错误导致的能量/力数值错误
  （此前旧测试因对称构型伪力未暴露，现已与线程侧跨轨一致）。

### 已知限制与精度口径（机制 H 披露）

- **盒策略当前边界**：Γ 点 only、`use_nlcc=False`（不支持 NLCC 非线性芯修正），
  `vhartree-box` 独立路线未提供（Hartree 仍按策略规则组装）；生产默认仍推荐 `canonical`
  作精确基准。
- **`box_spherical` 默认球盒求积欠分辨**：默认参数（径向阶 6 × 角阶 7）在 8 Ha 级动能截断下
  径向求积欠分辨，同冻结态下非局域能量对 canonical 可有 `O(0.1–1) Ha` 级偏差；需要高精度
  非局域能量时须用 `spherical_radial_order`（如提高到 24，对应 `~1e-4 Ha` 量级但球点数与
  耗时显著增加）做收敛验证。盒 E/F/S 对其自身离散泛函是精确自洽的导数（FD 自洽），
  不等于对 canonical 任意参数下都已达高精度近似。
- **小体系性能**：小体系（如 21³ 网格 2 Si 原子测试）上盒策略内环 `hpsi`/能量/力耗时高于
  canonical（固定变换与插值开销主导），仅部分应力项略快；实测数字见指南 §7。
- **已知基线偶发非逐位项**：`tests/python/test_gpu_session/test_gpu_psinkr.py` 中球格点叶跨次
  重建的 `tobytes()` 偶发 **1 ULP** 级非逐位差异（容差断言不受影响，基线既有非本版引入，
  列入后续清理）。

### 变更（环境前置 · 数值面）

- **libxc 5.2.3 → 7.2.1 全仓升级（ADR-0082 D8 用户裁决）**：C++ 依赖 env `adm-deps` 的源码构建
  改为 libxc **7.2.1** 纯 C / CPU/AOT host 构建（`ENABLE_CUDA=OFF`；SONAME `libxc.so.9` →
  `libxc.so.15`，`.pc` Version=7.2.1）；tarball 无国内镜像，经用户一次性授权从 gitlab 国际源取
  并 SHA256 钉死（`tools/deps-lock.json`）。setup 脚本/CI/构建下界同步；Python ctypes 桥改为
  `xc_func_alloc`/`xc_func_free` 堆分配（消 struct 布局耦合）＋版本守卫接受 7.x＋soname 搜索序
  `libxc.so.15`。C++ 侧仅补 `#include <xc_funcs.h>`（7.x 的 `xc.h` 不再顺带包含泛函 id 宏）。
  - **数值影响（对外可见）**：以 7.2.1 重生成全部 libxc golden（nspin1 X/PZ 漂 ≤1.3e-15）并重基线
    受影响数值门。已量化的跨版本漂移（GB-X1/GB-X2）：`GGA_C_PBE` 良态逐点 ≤1.1e-11、真空尾
    rel=1.0（相关泛函低密度截断 7.2.1 从 ρ≈1e-15 起、5.2.3 从 ρ≈1e-12 起）；`nspin2` 的
    `LDA_C_PZ` **ζ=±1 空通道** ~1e-7（唯一显著的 LDA 项）；`LDA_C_PW` 低密度尾（ρ≲3e-11）
    相对 ≤8.3e-9。`lda_pz`×nspin1 闭式主路径不经 libxc ⇒ 逐位基线不变。
  - 不涉及产品 tool 面/wire 契约变化；**同一 `libxc.so.15` 同进程只能有一份**（cuda 与 cpu 变体
    同 SONAME，GB-X1 §1.4④）——cuda 变体留待后续卡，且不与本 cpu 变体同进程加载。

### 变更（数值面 · 本征求解收敛判据）

- **Davidson 残差双门判据＋未收敛诚实暴露（ADR-0083，修订 ADR-0023 决策 4）**：三轨（Python /
  GPU / C+++MPI）本征求解器的逐带收敛判据由「仅 |Δε|」改为**双门并联**——
  真残差 `‖(H−εS)ψ_Ritz‖ < residual_tolerance` **且** `|Δε| < energy_tolerance` 两门皆过才判该带
  收敛（残差复用已缓存的 Ritz 残差，零额外 apply_h/算符作用）。
  - **未收敛不再静默**：达 `max_iterations` 仍有带未收敛时状态为 `NOT_CONVERGED`（MCP `eigensolve` /
    `solve_warm` diagnostics 回 `status="not_converged"`＋逐带 `converged_per_band`＋逐带真残差范数
    `residual_norms`，server 不硬报错，由 agent 自决续迭代/调容差/中止）。
  - **首轮语义**：首轮仅精确本征基猜测（残差 ~0，<1e-12）判收敛；warm-start 猜（如上一代波函数，
    残差 ~1e-5 量级）首轮不判收敛、进入迭代由 |Δε| 门驱动精度（~1e-10 档），避免 1 轮 lazy 假收敛。
  - **缺省容差**：`residual_tolerance` 缺省 **1e-5 Ha**（定位为抓粗差假收敛的安全网；可达档，
    高于冻结非正交扩增变体在近简并体系的残差停滞地板），`energy_tolerance` 缺省保持 **1e-10 Ha**；
    `eigensolve` / `solve_warm` 均作参数暴露（kernel 签名＋MCP tool 入参）。
  - **接口**：`eigensolve` 请求 wire 增加 `residual_tolerance` 字段（C++ / MPI 侧同形）；本征 kernel
    返回增加逐带残差范数。三轨（threads / gpu / mpi）同契约。
  - **数值影响（对外可见）**：近简并体系假收敛被抓（N3a2 错带残差 ~1e-3 ≫ tolR，报 `not_converged`）；
    良态体系默认容差下仍收敛（Si Γ 参考环 18 → 22 代）；逐位 golden 基线随判据行为变更重铸。
    旧的「vs `git show HEAD` 逐位相同」测试不变量（`test_pp_species_bag` /
    `test_force_kb_species` 的 `*_bitwise_identical_to_head`）因故意数值变更退休。

### 修正（验证契约 · 收敛判据）

- **应力 FD 验证的 nspin2×pbe 收敛口径（ADR-0082 D13）**：`validate_stress_fd` 的默认
  `tol_drho` 由 1e-11 放宽到 **1e-8**，**仅**当构型是 `nspin=2` 且 `xc="pbe"`（libxc 7.2.1 的
  `GGA_C_PBE` 在 ζ=0 给上下通道差 ≤1 ulp ⇒ `use_symmetry=False` 的磁化通道残差地板 ~2.5e-9，
  1e-11 不可达，FD 腿会被收敛门误标 `leg_not_converged`）；其他组合保持 1e-11、`tol_energy`
  不变、调用方显式 `scf_kwargs` 仍逐键覆盖默认。地板常量
  `adm.validation.NSPIN2_PBE_TOL_DRHO_FLOOR` 显式钉死。
- **SCF 发散 watchdog 修误判**：发散早停的 ratio 判据不再把**零起点通道**（首步残差 ≤
  `tol_drho`，典型为 ζ=0 的磁化通道 m≡0 起步）算进去——它的「相对首步放大 N 倍」无物理含义，
  会误杀正在放松收敛的自旋+GGA 轨迹。真发散通道（起点是非自洽密度残差 O(1e-2)）仍被捉。
  内部实现改动（`adm.scf.driver` 的收敛诊断），不改 tool/wire 契约。
- **ζ=0 闭壳层 XC 势自旋对称化（ADR-0082 D14）**：自旋 XC 势核（LDA / GGA PBE）在**严格闭壳层**
  （`nspin=2` 且 `ρ_up == ρ_down` 逐位）时把两自旋通道的 `v_xc` 取平均（GGA 的 `vsigma_uu/dd`
  同步，保证通量场与势同源）。**物理正当性**：闭壳层本应自旋对称，libxc 7.2.1 的 `GGA_C_PBE`
  逐通道求值在 ζ=0 给 `vrho_up/vrho_down` ≤1 ulp 的差（5.2.3 逐位相等）是数值伪影非物理，
  对称化是**恢复物理不变量**，不是改物理凑一致。仅严格 ζ=0 生效（判据逐位相等、零容差）：
  真磁体系（ζ≠0）与 `nspin=1` 逐位不变，逐位基线（lda_pz×nspin1 闭式）不受影响。效果：闭壳层
  自旋 GGA 的虚假通道磁化（1 ulp 势差经 Davidson 近简并本征分解放大成 1e-3）与 SCF 极限环消除
  （Si₂ 金刚石 nspin2×PBE 斜应变 FD 闭环收敛 53 代、m≡0；此前 400 代不收敛）。内部数值核改动，
  不改 tool/wire 契约。

## [0.1.2] - 2026-12-18

### 新增

- **MCP `fastmcp` v4 迁移与工具渐进式披露分组/导航（ADR-0057）**：按工具组渐进披露，新增
  `select_tool_group` 等导航 tool，默认仅暴露 core 组与始终可见 tool。
- **Wave B/C/D 工具面增强**：工具描述、元数据与分页/可观测性增强，支持按需解锁与列目录。
- **`execute_sequence` 批量执行 PoC 与 `OP_EXEC_SEQUENCE` 批量 RPC**：一次调用录制-重放多个
  tool 调用；MPI 侧批量 RPC 以单帧承载 N 次调用，降低往返开销。

（本节为 v0.1.3 发版时对 tag `v0.1.2` 的补记，此前发 tag 时漏建小节）

## [0.1.1] - 2026-12-13

### 新增

- **admmod 持久化三 tool（ADR-0048）**：`save_mod` / `load_mod` / `list_mods` 把会话算符表达式
  声明 + 结构对角表存成个人 mod 包（`~/.adm/mods/<name>/`：`manifest.json` + `tables/*.npy` +
  `code/*.py` 副本），跨会话/换进程 `load_mod` 重建表达式与表、把 code 引用回给 client 自己重挂
  （**server 永不执行 mod 代码**）；`list_mods` 枚举可用 mod。契约/schema_version/表指纹违约回同构
  `error.code`。**tool 面 49 → 52**。零 C++ 改动、零新 wire op（RPC golden 逐位不变）。
- **数据平面零盘 bulk 通道（ADR-0046 D3）**：`inspect_field` 增可选 `transport` 参数
  （`"shm"` / `"socket"`；缺省 `None` 行为逐位不变——≤4096 内联、超限只回句柄）。
  给 `transport` 时任意尺寸的场回 **transport 描述符**（`kind` / `name` 或 `endpoint`+`token` /
  `shape` / `dtype` / `nbytes` / `direction`）且 `data` 为 `null`；agent 用
  `adm.bulk_transport.attach_export(name, shape, dtype)` 在自己进程里**零拷贝**映射 `/dev/shm`
  段（owner-only 0600，段名 `adm-<pid>-<sid>-<field>-<seq>`）。
- **写回**：`push_field` 的 `data` 另接受 `{"shm": "<段名>"}`（或直接
  `adm.bulk_transport.import_payload(array)` 的载荷：段名 + shape/dtype）与 `{"socket": true}`。
  shm 段被 server 拷进驻留后**立即 unlink**；socket 模式回 `endpoint`+`token`（一次性），
  agent `send_import(...)` 发送后由后台写入驻留。
- **选路与诊断**：`/dev/shm` 优先；单场 `nbytes > 可用容量//2` 或 shm 不可用时自动退 unix socket
  （owner-only 监听目录、一次性 token、独立小头部，不触 MPI RPC wire）；两者皆不可用回显式
  `error.code = transport_unavailable`（禁静默降级）。能力表进
  `session_status.diagnostics.transport`；崩溃残留由 server 启动清扫（只删 `adm-<dead-pid>-*` 且同 uid）。
- **client 助手** `adm.bulk_transport`：纯 numpy + 标准库（不 import server / mcp），
  `attach_export` / `detach` / `make_import` / `import_payload` / `recv_export` / `send_import`。
- **文档**：`docs/design/mcp-metadata-schema.md` 新增 §8 bulk transport 契约；README 数据平面对应一句。
- **算符表达式（OperatorExpression，ADR-0046 D2）**：会话状态数据
  `H = K + Vloc + Vh + Vxc + KB`（只加号；项名唯一；内置五项 `kinetic` / `vloc` / `vh` / `vxc` / `kb`），
  构造与编辑是声明式的（**惰性**——求值边界是 `hpsi`，签名不变、语义 = 求值当前表达式）。
  默认表达式**整段委托**既有 `hpsi`（`potential_grid()` 合并势 → 单次 IFFT → 薄 sum），三轨
  **逐位**不变；编辑后的非默认表达式走 host 侧 numpy **参考组合**（复用 `adm.scf.hamiltonian`
  参考核，势项按项序左结合后单次 FFT 往返），自身对照容差 1e-12——多 FFT 往返 ⇒ 数值 ≠ 快路径，
  要逐位请 `reset` 回默认。
- **新 tool** `edit_operator_expression`（`op=add/remove/reset`；`kind` 限内置五项），表达式视图
  （项名 / kind / 顺序 / 每项契约 / `is_default` / `act_path`）折叠进 `session_status.expression`。
  **tool 面 47 → 48**。零 C++ 改动、零新 wire op（RPC golden 逐位不变）。
- **自定义算符项（agent 自写代码叶子，ADR-0046 D1/D4）**：`edit_operator_expression` 的
  `kind="custom"` 接受契约声明 `contract={inputs, output}`（`inputs` = 所需驻留场名列表 +
  `psi`；`output` = `shape` / `dtype` / `units` / `layout`）。server 只持**名字 + 契约**，
  **代码永不进 server**；契约缺项/未知操作数/与 `Hψ` 输出不兼容一律 `error.code =
  contract_violation`。
- **两轮 `hpsi` client 执行环**：表达式含自定义项时，第一次 `hpsi`（不给
  `custom_contribution`）让内置项走 numpy 参考组合、把各项声明的操作数经 bulk transport 导出
  （`diagnostics.custom_act.items[*].operands` 的 transport 描述符），回 `status =
  awaiting_custom_contribution` + 提交指引；agent 在自己进程算好贡献后带
  `hpsi(custom_contribution={项名: 句柄/内联/shm 载荷})` 再调一次，kernel 按契约校验
  （shape / dtype / 布局与单位声明）后**按表达式项序左结合**累加到参考组合结果上，回
  `status = custom_contribution_applied`。校验失败同构报错且 pending 保留可重交；
  自定义项不新增 tool（只扩 `hpsi` 入参）；零 C++ 改动、零新 wire op（RPC golden 逐位不变）。
- **性能理智面（ADR-0046 D5，性能真值 oracle）**：每个 tool 回传都带 `cost`
  （`wall_ms` + `clock`；GPU 轨另带 CUDA event 实测的 `device_ms`，起点先排空设备，
  异步核不用裸墙钟低估），**失败回传同样带**；计量常开但廉价（一次 `perf_counter` + 字典自增）。
- **新 tool `performance_report`（只读；tool 面 48 → 49）**：入参 `session_id`（缺省 = 进程级环，
  无会话 tool 与失败调用不隐身）/ `window`（`recent` 条数，默认 32、上限 = 环形容量 256）/
  `reset`（**只清计量，物理态不变**）。报告内容：逐原语调用数 + 累计/均值/最大耗时 + 失败数；
  逐算符项 act 次数/耗时（归因口径 `share`：组共享 / 独占 / 两轮 / 结构）；transport 搬运次数、
  字节数、拷贝次数、通道分布（shm vs socket）与逐 tool 分解；自定义项两轮耗时拆分
  （phase 1 导出 / agent 间隙 / phase 2 校验累加）；结构快路径汇总；热项排名；**由计量数字生成的
  矫正建议**（声明结构 / 固化热原语 / 批处理 transport）。存储 = 每会话有界环形（256 次调用 /
  64 轮 / 64 条项历史），`clean` 清零。
- **诚实计量（MPI 双时钟）**：client RPC 往返墙钟**必报**（逐操作码分解）；server 核内耗时走
  opt-in `init_session(meter_server=True)` 的**客户端估计**（往返总耗时 − 空转基线，标
  `exact=false`）；缺省关，**不新增任何 wire 帧，默认帧逐位不变**（RPC golden 门）。
- **声明式结构快路径 `g_diagonal`**：自定义项契约加 `structure="g_diagonal"` + `table`
  （贡献 = `table(G)·ψ` 对角乘，表经句柄/内联给出、驻留会话槽）⇒ 该项由 server 侧**单轮**执行
  （无 awaiting、无操作数导出、无贡献回传；GPU 轨在 device 上对角乘）。声明是**数据不是代码**。
  落地实证：同一 `α·动能` 自定义项，20c 两轮 client 环 vs `g_diagonal` 单轮快路径，
  threads / GPU / MPI 三轨结果 **≤1e-12** 一致且贡献真进 act；快路径 bulk transport 往返 **0**
  （两轮环 exports ≥ 2 + imports ≥ 1），单次 act 耗时约为整轮环的 1/2–1/3。MPI 轨的结构项走
  client 参考组合（server 侧执行需新 wire op，本版零 C++ 改动；报告 `structured.note` 诚实注明）。
- **文档**：`docs/design/mcp-metadata-schema.md` 新增性能理智面小节（`cost` / 报告字段 /
  环形容量 / `structure` 声明）；README 中英 §3.6 表 48 → 49。

- **应力 FD 验证收敛门**：`validate_stress_fd` 逐腿检查应变 SCF 收敛——任一腿不收敛时该分量
  FD 标无效（`finite_difference_stress` 为 `null` + `verification.components` 记
  `status="leg_not_converged"` 与 `n_iterations`/`drho` 证据），**不入 worst 统计**；总判定
  `verification.verdict` 区分「收敛失败」与「真超差（`tolerance_exceeded`）」，全分量无效抛
  `RuntimeError` 并提示 `smearing_sigma ≪ 带隙`。零物理改动、RPC golden 逐位不变。
- **应力 FD 验证 G 球口径对齐**：`validate_stress_fd` 的解析腿（`nspin=1`/LDA）改用**驻留密度行
  批次**的 G 球/行序（与生产 `calc_stress` 核同源），与生产解析应力的解析-解析对照从 ~1e-4 压到
  ≤1e-8；metadata `system.g_sphere_source` 标出该口径（无会话的纯 numpy 路径保留重枚举旧口径并
  显式标注）。零物理改动、FD 容差 1e-3 不变、RPC golden 逐位不变。
- **应力矩阵多物种 GGA 自旋 FD 格启用**：`tests/data` 补入异元素 `C_ONCV_PBE-1.0.upf`
  （与 `Si_ONCV_PBE` 同族 Schlipf-Gygi ONCV PBE，CC BY-SA 4.0；provenance 见 `tests/data/README.md`），
  18f 矩阵 e 格（C+Si 闪锌矿 PBE `a=4.36 Å`、`nspin=2`）的 FD 腿由 skip 转为实测闭环
  （对角三分量 `max|analytic-fd| = 9.6e-5` Hartree/Bohr³，容差 1e-3 不变）。
- **admmod 数据地基（ADR-0048 D3/D4/D6/D7）**：用户级 mod 包格式（`~/.adm/mods/<name>/` 下
  `manifest.json` + `tables/*.npy` + `code/*.py`）与表达式声明 / 结构表序列化——声明 round-trip
  逐字一致、表 npy round-trip 数值逐位（float64/complex128）、`schema_version` 不符显式 error
  （v1 不自动迁移）、自定义项契约复用 `parse_custom_contract` 校验；代码只存引用不复制不执行。
  纯 Python 数据层（不依赖 `_core`），save/load/list 三 tool 与 client 代码重挂后置。
- **admmod client 代码重挂助手（ADR-0048 D4）**：`adm.session._mod_client` 在 **client 进程**
  加载 `load_mod` 回传的 `code_refs`（约定见模块 docstring：模块级 `TERM` 项名 +
  `contribute(operands) -> (nband, ng_w(ik)) complex128`），`compute_contributions` 用注册代码
  算 phase 1 awaiting 块的操作数贡献、`contribution_payload` 编码成 phase 2
  `hpsi(custom_contribution=...)` 载荷（shm / inline）；契约漂移与输出违约回同构
  `contract_violation`、代码文件完整性回 `mod_format_error`。**代码不进 server**、零 C++ 改动、
  零新 wire op、tool 面不变。
- **RSI 固化累积环端到端实证（ADR-0048 D8）**：三轨（threads/gpu/mpi）集成 demo 走通
  measure→modify→validate→persist→reload→measure——两轮自定义项（α·动能）由 `performance_report`
  的 `custom_rounds`/`transport`/`declare_structure` 建议浮现，改声明 `structure='g_diagonal'` 后
  结构快路径与两轮 act 逐位一致、再测量 `custom_rounds` 零新增；存成**无 code_refs** 的 mod
  （结构项 + 对角表 npy）后新会话 load 即单轮复现改善、**无需 client 代码重挂**，表 sha256 逐位。

- **依赖获取改为 hybrid：conda-forge + libxc 源码 + OpenBLAS 提供 LAPACK（ADR-0051 D1/D2/D7/A1）**：
  新增 `tools/setup_deps_env.sh` 建立**专用 C++ 依赖 env**（`adm-deps`，与 Python env 隔离）——conda-forge
  国内镜像包按 `tools/conda-lock.yml`（repo-tracked，精确版本+build+SHA256）认锁安装 FFTW 3.3.10 /
  OpenBLAS 0.3.26（含 LAPACK）/ OpenMPI 4.1.6 / Eigen 3.4.0 / GTest 1.14.0 / msgpack-cxx 6.1.0；
  libxc 5.2.3 从 TUNA ubuntu pool 取源码做**纯 C** 构建（SHA256 锁定，不取 python 绑定、不跳 6.x），
  装进同一前缀；`cmake/FindLAPACK.cmake` 让 LAPACK 只认 OpenBLAS，`Findmsgpack` 以 MODULE 抢占
  conda config 的 `Boost::boost` 传递依赖并断言不挂 Boost；`tools/deps-lock.json` 升级为
  `adm-deps-lock/2`（D3 断言 pin 的机读来源）；deb 伪根获取路线（`tools/install_prefix_env.sh`）退休。
  `ADM_DEPS_ROOT` 语义改为 conda env 扁平前缀（旧 `<root>/usr` 过渡期仍识别）。零数值核改动，
  tool 面不变，golden 逐位不变。
- **依赖获取锁文件（ADR-0049 D9/D1）**：新增 repo-tracked `tools/deps-lock.json`——76 个 deb 的精确版本 +
  SHA256 + 国内镜像 pool 路径 + 分层 pin 表（libxc/msgpack pin，FFTW/OpenBLAS/LAPACK/OpenMPI ABI 级记录，
  含 libxc 源码构建占位 schema）；`tools/install_prefix_env.sh` 改为一律按锁文件精确版本获取并校验锁文件
  SHA256（不再追踪 apt 候选、禁静默回退）、逐包落地判定（新增/升级包能解包）、补 apt-get update、新增
  runner 镜像豁免 `ADM_ALLOW_ANY_MIRROR=1`（默认 OFF 仍强制国内镜像）；`tools/environment.yml` 精确 pin
  扩到 msgpack/mcp/pydantic（abk-py 为 Python 依赖单一权威清单）。零数值核改动，golden 逐位不变。
- **依赖强制层（ADR-0049 D2/D3/D4/D5）**：四个自带 Find 模块（libxc / msgpack / FFTW3 / OpenBLAS）改为
  **排他搜索**——只认权威根 `<ADM_DEPS_ROOT>/usr`（`NO_DEFAULT_PATH`），根缺席即 configure 期
  `FATAL_ERROR`（忘 `module load adm` 不再静默降到系统版本）；libxc 与 msgpack 按
  `tools/deps-lock.json` 的 pin **在 configure 期断言版本**（不符即报错并打印实际命中文件的绝对路径），
  ABI 档（FFTW / OpenBLAS / LAPACK / OpenMPI）把命中版本记进 configure 日志使漂移可见。
  环境前置因此变硬：构建必须先有伪根（`tools/install_prefix_env.sh` + `module load adm`）。
  零数值核改动，golden 逐位不变。
- **编译面同源（ADR-0049 D7）**：构建默认显式落到 `Release`（`-O3`）但**不定义 `NDEBUG`**——assert 保留，
  科学代码的契约检查在发布构建里同样生效；测试的分配计数探针抽到独立翻译单元，消除 GCC `-O3` 下
  mismatched-new-delete 的同 TU 误报（修代码而非 `-Wno-*` 抑制）。零数值核改动，golden 逐位不变。
- **CI 依赖获取迁 conda + 三轨 Python 端到端覆盖（ADR-0051 D5 / ADR-0050 D2/D3）**：
  `.github/workflows/ci.yml` 的 C++ 构建 job 与新增的 threading / libxc / mpi 三轨 Python 端到端 job
  一律经 `tools/setup_deps_env.sh` 建 conda env `adm-deps`（conda-forge 闭包 + libxc 5.2.3 源码纯 C 构建），
  不再有 deb 伪根 / 发行版 baseline 耦合（runner 发行版无关，不再 pin noble）；设置脚本 channel 参数化
  （`ADM_CONDA_CHANNEL` / `ADM_LIBXC_MIRROR_BASE`，锁内 URL 前缀改写、sha256 不变），runner 先探 TUNA、
  不可达才按 ADR-0043 D4 用公开源兜底（本机仍强制国内镜像）。三轨 job 处 experimental 观察期并显式
  deselect 三条跨机不可复现的逐位 golden（本地 `tools/run_python_tests.sh bitwise` 保留哨兵）；
  `tools/run_python_tests.sh` 的依赖封装默认取 conda 扁平前缀（`<env>/{bin,lib,lib/pkgconfig}`，无 `/usr`）。
  libxc 5.2.3 源码构建对 cmake 4.x 兼容：`tools/setup_deps_env.sh` 检测到 cmake 主版本 ≥4 时追加
  `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`（cmake 4 移除了 CMake<3.5 兼容，libxc 5.2.3 声明低于该下限），
  cmake 3.x 不加该 flag、构建产物与参数不变。
  零数值核改动，golden 逐位不变。

### 修复

- **Ewald 截断接口契约修（ADR-0030 A2）**：`session.forces` / MCP `forces` 的 caller 侧 Ewald
  分裂参数 α 此前**双重套用 NCPP 4×**（密度截断已是 4·波函数截断，caller 又乘一次）⇒ 选到
  α=2.9 而力核按 `g_max=√(2·cutoff_rho)` 截断，落进坏参数对——**非平衡（位移）几何下力带
  ~2e-3 Ha/Bohr 截断误差**（既有对照全在对称平衡几何、力按对称恒 0，故从未暴露）。现 caller α
  对齐能量侧同一规则 `_select_alpha(ΣZ, √(2·cutoff_rho))`，三轨 + FD harness 同参数对，位移几何
  机器精度重合；GPU 轨把 α≤0 当**自动哨兵**（镜像 C++ 力核语义），MCP `forces` 缺省 α 跨轨一致
  合法。纯 Python session 层改动、C++ 核零改；threads 逐位 golden 仅 forces 三哈希随修复再生成
  （其余逐字不变），RPC wire golden 不变。新增位移几何跨轨回归用例堵对称零力盲区。
- **C++ 测试容差改「相对 + 绝对底」并新增 serial/MPI 分档机制（ADR-0050 A1.1①②③、A1.2）**：
  测试层新增运行期分档——ctest 给全部多 rank 变体注入 `ADM_TEST_MPI_MODE=1`，测试入口启动时冻结档位，
  新助手头 `tests/tolerance_mode.h` 提供 `mpi_mode()` / `select_tol(serial, mpi)`：**serial 档仍可逐位、
  MPI 档退到相对**（allreduce 归约树重排部分和），另配自证测试用 rank 数独立对账档位。
  六个测试文件（`vloc` / `kb_force` / `xc` / `xc_spin` / `gga` / `gga_spin`）判据改 house norm
  `tol·max(1,|ref|)`：`vloc` 的 **`1e-60` 不可达地板换成物理下界 `4·eps·Z`**（erf 尾是两个 O(Z) 量
  精确对消，残差下界由机器 eps 决定，旧值本机为 0 纯属巧合）、小 `|vloc|` 点补绝对底；
  libxc 族 `1e-15` 逐位改 `1e-13`/`1e-12` 相对——**「C++ 与 Python 调同一份 `libxc.so.9`」的前提已被
  ADR-0051 D5 的 conda 源码构建破坏**，属跨构建差异而非归约序差异，故两档同值。
  该保留的逐位判据（真空点精确 0、同二进制重复性、结构零）全部保留。每个常数按实测最坏偏差或
  物理下界推导定档并附裕度。零产品代码改动，golden 逐位不变（`a1c80de6…`），逐位哨兵未放松。
- **Python oracle 判据改「相对 + 绝对底」形态（ADR-0050 A1.1①②）**：三处测试判据从「纯绝对」改为
  house norm——参考环与 `run` 的统一对照 helper（`test_session/test_reference/conftest.py`
  的 `assert_matches_oracle`）由 `1e-8` 绝对改为 `1e-8 + 1e-6·|oracle|`；自旋/GGA 与应力 golden
  两族的既有常数同形态补相对项（`GOLDEN_RTOL = 1e-10`）；MCP 解析应力对 Python 参考的对照按
  `max|σ|` 归一并按后端分档（threads/gpu `1e-7`、mpi `5e-7`）。理由：这些被测量是对消主导、
  或两次独立 SCF 之差落在收敛残差量级的量，绝对界低于跨机求和序残差（另一份 libxc / 另一套 BLAS
  派发）——CI 实测 3 条假红（threading 2 + mpi 1）；新常数按本机实测最坏偏差定档并附裕度。
  零产品代码（`src/`、`python/adm/`）改动，golden 逐位不变（`a1c80de6…`），逐位哨兵未放松。
- **CI 运行期钉单线程确定性**：`build-ctest` 的 ctest 步与三轨（threading/libxc/mpi）测试运行步设
  `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1`——托管 runner 多线程 BLAS 使特征向量简并子空间旋转
  与归约序非确定，导致容差型 C++ 测试 O(1) 级假红与 Python oracle ~1e-8 超容差；本地门（含逐位
  golden）口径不变（runner 脚本仍不钉线程），零容差/golden/数值核改动。
- **CI 构建 job pin noble 工具链（ADR-0051 A2.1）**：`ubuntu-latest` 已升 resolute 26.04（apt 侧
  GCC 15 + cmake 4.2.3），与本机 noble（GCC 13.3 / cmake 3.28）漂移——GCC 15 新增 `-Werror` 告警
  打挂 mpi 轨构建。故 `build-ctest` 与 `tracks` 三轨 job 的 `runs-on` 改 `ubuntu-24.04`（工具链对齐
  本机）；`lint` / `python-pure` 不依赖 C++ 工具链，仍用 `ubuntu-latest`。依赖获取仍全走 conda env，
  发行版无关，零容差/golden/数值核改动。
- **CI 多编译器并行矩阵 + mpi 轨超订修（ADR-0050 A1.4 / A1.7①④）**：`build-ctest` 铺**并行**矩阵
  noble × GCC **12 / 13 / 14 三档阻塞门** + `ubuntu-latest`（resolute）**GCC 15 观察档**
  （`continue-on-error`，不阻塞；它同时换了 glibc，属混淆变量观察档）。矩阵是新容差常数的实测回归
  验收面——**noble 三档本来就绿，故「修对与否」看 GCC 15 观察档是否转绿**。另新增 GCC 15 下
  compute-server 双树构建的**告警采集 job**（只构建不跑测试、非阻塞），为 `-Werror`/`-Wstringop`
  根因诊断采原文。mpi 轨修 **OpenMPI slot 不足**：托管 runner 4 vCPU 在 OpenMPI 按物理核计 slot
  ⇒ 只有 2 slot，`mpirun -n 4` 启动失败并毒化一次性建 ranks=1/2/4 的夹具（连带 P=1/P=2 红）。
  修法是 CI 运行步给 `OMPI_MCA_rmaps_base_oversubscribe=1`（**不是** `mpirun --oversubscribe`——
  MPICH/Hydra 不认该 flag，无条件写进产品代码会打红本机门）；**产品代码零改**，mpi 轨时限 45→60 min。

### 环境前置

- **本机多编译器工具链经 Lmod 管理（ADR-0050 A1.7②）**：新增 `gcc/12.4.0`、`gcc/14.2.0` 两个
  modulefile（仓库源 `tools/modulefiles/gcc/`，生效位置 `~/soft/modulefiles/gcc/`；apt 装
  `gcc-12`/`g++-12`/`gcc-14`/`g++-14`，USTC noble 镜像，与 CI 同包同构建）。`family("compiler")`
  互斥切换，覆盖 `CC`/`CXX`/`OMPI_CC`/`OMPI_CXX`（后者必需：conda 的 `mpicxx` wrapper 靠它选底层
  编译器，不覆盖则 MPI 构建仍走系统 GCC 13）。加载顺序 `module load adm` 后再 `module load gcc/<ver>`。
  系统默认 `gcc` 仍是 13.3，未被改动。
- **新增 `gcc/15.2.0` modulefile（conda-forge 构建，诊断用）**：仓库源
  `tools/modulefiles/gcc/15.2.0.lua`，生效位置同上；编译器经 micromamba 装 `gxx_linux-64=15.2`
  （TUNA 镜像，独立 env `gcc15`，不动 adm-deps 锁版本）。与 apt 档差异：conda 二进制在 env/bin，
  modulefile `prepend_path` PATH 与 LD_LIBRARY_PATH（运行期 libstdc++）。用途：GCC 15 观察档
  错编（上游机制家族 PR126225 在案）的本地诊断复现面；**注意 CI 观察档是 resolute apt 构建
  （15.2.0-16ubuntu1），与 conda 构建（-20）不同源**，本地 conda 档全量复现为绿。
- **`module load adm` 后 cmake 不可用已修**：`adm/0.1.0.lua` 原只把 conda env 的扁平 `lib/` 加进
  `LD_LIBRARY_PATH`，漏了工具前缀的多架构目录（`libarchive.so.13` 实体在那儿，系统未装）⇒
  `cmake` 报 `cannot open shared object file`。现补该路径，且**必须 `append_path` 不能 `prepend_path`**：
  工具前缀内另含第二套 OpenMPI 4.1.x / FFTW / pthread 版 OpenBLAS，排到 conda 之前会顶替锁文件版本
  ⇒ `MPI_Init` abort（`opal_shmem_base_select failed`）且数值测量静默偏离锁文件依赖。

### 不变

- tool 面 **52**（bulk 通道与结构快路径本身不新增 tool；performance_report +1、admmod 持久化 +3 见上）；
  4096 内联阈值不放宽；MPI RPC wire / codec 帧 / golden 逐位不变（性能计量与结构快路径零 C++
  改动、零新 wire op）；三轨（threads/gpu/mpi）round-trip 逐位一致（`max|Δ| == 0`）。

## [0.1.0] - 2026-12-11

首个产品版本，以 **adm** 之名发布：**agentic-dft-mcp** = MCP server 暴露 SCF 原语 tool，agent 逐轮编排
（ADR-0021 F-ORCH / ADR-0042 D8）。短名 **adm** = a-gentic d-ft m-cp 首字母，谐音 Adam（第一个人类）——
「让 DFT 运行过程第一次拥有智能编排者」的双关（ADR-0043 D3）。

> **版本口径（ADR-0043 D2，用户 2026-12-10 裁决）**：改名批 + README 重写 + CI **并入本 0.1.0 节**，
> 不另开 0.2.0；完工验收后把 `v0.1.0` tag 平移到含上述内容的 commit。此前以旧名 `abk` 打的 `v0.1.0`
> tag 点（commit `3f65e56`，16c 发布门全绿）**留作历史**，不再代表当前 0.1.0 内容。
> **增补（用户 2026-12-11 裁决）**：wave-7 应力完整性 + wave-8（Voigt 对称填充 / k 网格一般移位 /
> 对称性两 tool / README 动态胶囊）同口径并入本节，不另开 0.2.0；`v0.1.0` tag 平移到 wave-8
> 收官且 CI 绿的 commit。

### 新增

- **MCP 原语服务器（47 个 tool）**：session 管理 12 + setup 备料 6 + 热点核 10 + 非热点数值 14 +
  数据平面 2（`inspect_field` / `push_field`）+ skill/验证 3。`run` 仍是冻结 oracle，不暴露。
- **自描述 metadata**（`docs/design/mcp-metadata-schema.md`）：每条回传带物理语义/格式单位/上下文
  溯源/affordances/句柄五要素；失败同构（`error.code`）。
- **数据平面句柄**：`buf://session/<id>/<field>` 与 `buf://prep/<kind><n>`；数组元素数 ≤ 4096 才内联。
- **解析应力**：七分项 + `allocate_stress` / `calc_stress` / `validate_stress_fd`；对全 SCF 能量应变
  导数闭环，容差 1e-3 Hartree/Bohr³（硬截断 G 球壳层跳变，erf 平滑留 follow-up）。
- **打包**：`pyproject.toml`（`adm` 0.1.0，`numpy` 硬依赖，`[mcp]` / `[rpc]` extras）+ 控制台入口
  `agentic-dft-mcp = adm.mcp.server:main`（stdio）；`SERVER_NAME` = `adm-scf`。
- **独立身份改名（ADR-0043 D1）**：项目短名 `abk`→`adm` 全代码面落地——Python 包 `adm`、
  C++ `namespace adm` + `include/adm/`、CMake 项目/库 `adm_kernel`、选项与环境变量 `ADM_*`、
  server 二进制 `adm_compute_server`。**wire 协议零变**：`RPC_MAGIC` 数值、field_id/op 整数、
  golden 帧内容与既有 fixture 字面量逐位不变（历史文档与 wire fixture 保留旧名字面）。
  `pip install -e .` 需重装（包名变更）。
- **README 重写**：理念叙事（意义之问 → 数学库在 AI 时代的价值 → AI 与 skill/harness 共同进化 →
  放开 DFT 内部流程调度、agent 即引擎）+ 安装/配置 + 早期版本声明 + Qoder 开源支持致谢（ADR-0043 D3）。
- **CI（GitHub Actions）**：PR 与 push main 触发，托管 runner **CPU-only 分层**（lint + 纯 Python 测试 +
  可 pip/apt 满足依赖的绑定构建与 threads 轨测试）；GPU/MPI 轨在 runner 上按既有 skip 机制跳过，
  本地三 env 全量仍是验收门（ADR-0043 D4）。
- **文档**：仓库 `README.md`（定位/快速开始/tool 面/三 backend/范围与 follow-up）；
  `docs/design/agent-scf-orchestration.md` §9「经 MCP tool 调用」（agent 指南）；
  活文档（GUIDE / RULES / AGENTS / docs/design / docs/env）同步 adm 名（历史文档保留旧名）。
- **应力完整性（wave-7，2026-12-11）**：解析应力支持**任意物种数**（局域/KB 非局域/NLCC 三项
  驱动层逐物种调核累加，C++ 分项核公式零改）× **共线自旋**（`nspin=2`）× **GGA（PBE）**；
  驻留参考环与 MCP skill `run_to_convergence` 同步解锁；`calc_stress` 增 `stress_state` /
  `species_index` 入参（自旋/GGA 取数面经句柄图）。三轨（threads/GPU/MPI）原语面同形。
- **收官矩阵经 MCP 三轨实测**：对 Python 参考腿 15/15 ≤1e-12；对全 SCF 应变 FD 腿
  多物种 LDA 9.0e-5 / 自旋 LDA 1.2e-10 / GGA 3.1e-7 / 自旋 GGA 3.1e-7 Hartree/Bohr³（容差 1e-3 未放宽）。
- **对称性两 tool（wave-8/19d，2026-12-11）**：`calc_symmetry_ops`（备料期 spglib 探测空间群操作，
  回旋转/平移 + 空间群溯源自检量，大产物走 `buf://prep/` 句柄；spglib 缺失回
  `error.code = missing_dependency`，不静默降级、也不把它变成硬依赖）与 `symmetrize_rho_g`
  （会话内把倒空间价密度投回对称子空间：逐自旋通道群平均，g 列表由 `density_g_rows` 的 Miller
  三元组给出、**不假设行序**；诊断报 `max|Δρ(G)|` 与 `G=0` 电荷不变；单通道结果经布局桥写回驻留
  `rho_g`）。tool 面 45 → **47**（备料 6 / 非热点 14）。
- **`push_rho_g` 写入口（三轨同形）**：`rho_g` 从只读场变为可写场，写入口 19 → **20**；零新 wire
  op / 零 C++ 核改（`FIELD_RHO_G` 在 server 侧本就可写）。
- **k 网格一般移位（wave-8/19c，2026-12-11）**：`make_mp_kmesh` 增 `shift` 入参，
  `k_i = (2m + 1 − n + s_i)/(2n_i)`；缺省（`shift=None`）逐位等于标准 MP，`s_i=1` 该轴含 Γ
  （偶数网格也是）。内核/原语/MCP tool 三层同参。

### 变更

- **解析应力非局域核对称填充（wave-8/19b，2026-12-11）**：Python 参考层 3×3 矩阵下三角镜像补齐
  （此前只写上三角），三斜/剪切胞 FD 闭环解锁（剪切 Si 胞实测 1.7e-5，容差 1e-3 未放宽）；
  C++ Voigt-6 输出与 GPU 轨数值不受影响。
- **README 动态胶囊（wave-8/19e，2026-12-11）**：中英文标题去掉写死版本号，改动态版本徽章
  （读最新 tag）+ CI 状态徽章；§3.6 标题版本字样同步清除（带日期的历史实测记录保留）。
- **内部工作记录私有化（ADR-0044，用户裁决）**：`docs/` 整体移入 `.qoder/docs/`（不入 git），
  并从全部历史抹除（历史重写 + main/tag 强更，一次性例外）；公开例外：英文 README 移根目录
  `README.en.md`、命名 lint 注册表移 `tools/naming/`。旧 commit SHA 以本地备份镜像考古。

### 已知边界

- 多物种×GGA 的 FD 对照受限于单份 PBE 赝势数据（状态级两物种表示覆盖正交性；异元素数据待补）。
- 应力 FD 闭环已解锁三斜/剪切胞（19b 对称填充）；残差仍由硬截断 G 球壳层跳变主导
  （erf 平滑截断为 follow-up）。
- 自旋+smearing 的 ζ=0 绝缘体边界偏差在查（BL-stress-spin-smear-fd；开壳层 H+Si 自旋+smearing 已闭合 4.4e-6）。

### 环境前置

- `abk-gpu` 环境新增 `mcp 2.3.0`、`pydantic 2.14.4`、`msgpack 1.2.4`（TUNA 镜像，记录见
  `docs/env/02-packages.md` §6）。单 server 进程覆盖 threads / mpi / gpu 三 backend。
- mpi 轨需 `build-server*/server/adm_compute_server` 与伪根前缀环境（`docs/env/08-server-build.md` §2）。
- 对称性两 tool 需 `spglib`（**可选依赖**，三环境已装 2.8.0；缺失时显式 `missing_dependency`
  报错指路，不是硬依赖）。

### 已验证（发布门 2026-12-10；wave-8 收官门 2026-12-11）

- agent 式逐轮原语 SCF 对 `reference_scf`：能量/自由能/熵/力/逐 k 谱与占据/逐代轨迹 1e-8 内一致。
- 三 backend 各跑一遍同一 Si 构型（threads / gpu / mpi 经 MCP 真跑），能量对 threads 参考环 1e-8。
- `calc_stress` 经 MCP 与 FD harness 闭环（对角差 ~4e-9，容差 1e-3）。
- `pip install -e .` 后入口 stdio 握手 + `tools/list` 与注册表逐字相同；`server_info = adm-scf/0.1.0`。
- wave-8 收官门：全量 1301/0、GPU 144/0、MPI 189/0、MCP 134/0；对称化三轨对 oracle G 空间逐位 0 /
  实空间 ≤1.1e-16，写回后继续 SCF 收敛不破坏；三斜剪切胞 FD 1.7e-5；kmesh 缺省逐位等价；
  RPC golden 逐位不变；`tools/list` 47 与注册表逐字相同。

### 不在本版本

GPU k 点 stream 并行 / profiling 驱动优化 / worker 硬崩溃语义 / erf 平滑截断 / ir-k 折叠 /
任何 fusion（永久反目标）。
注：**micromamba 环境名 `abk-py`/`abk-gpu`/`abk-mpi` 与依赖前缀 `~/soft/abk-deps` 是历史遗留标签**，
本版本未改名（改名涉及环境重建，另议，ADR-0043 D1）。