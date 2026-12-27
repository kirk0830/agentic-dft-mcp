# 缩写注册表（Abbreviation Registry）

政策（RULES §3，已定）：**严格注册表**——仅本表登记的缩写可用；未登记禁用；新缩写经讨论登记。
防碰撞：一个缩写只能有一个语义；不同语义必须用不同缩写。物理量缩写须与单位/强类型协调（RULES §5）。

状态：种子已用户批准（按编排者推荐），全部**已登记**。大小写形式：snake_case 变量中用小写；
PascalCase 类型中缩写按词（首字母大写，其余小写，如 Fft/Xc/Pw）。

## 登记格式
| 缩写 | 全称 | 语义 / 适用语境 | 状态 | 备注 |
|---|---|---|---|---|

## 种子（提案，待批）
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| loc | local | 局部（本 rank / 本进程） | 已登记 | 用户举例 |
| glb | global | 全局 | 已登记 | 用户举例 |
| pw | planewave | 平面波（索引空间） | 已登记 | |
| fft | fast Fourier transform | 快速傅里叶变换 | 已登记 | |
| xc | exchange-correlation | 交换关联 | 已登记 | |
| pp | pseudopotential | 赝势 | 已登记 | |
| mpi | message passing interface | MPI 并行 | 已登记 | |
| gpu | graphics processing unit | 设备 | 已登记 | |
| cpu | central processing unit | 主机 | 已登记 | |
| scf | self-consistent field | 自洽场 | 已登记 | |
| dft | density functional theory | 密度泛函理论 | 已登记 | |
| ks | Kohn-Sham | Kohn-Sham | 已登记 | |
| lda | local density approximation | 局域密度近似 | 已登记 | |
| gga | generalized gradient approximation | 广义梯度近似 | 已登记 | |
| idx | index | 索引 | 已登记 | |
| ig | G index | 平面波（G）局部索引 | 已登记 | 循环短名豁免最小长度 |
| ik | k index | k 点索引 | 已登记 | 同上 |
| ib | band index | 能带索引 | 已登记 | 同上 |
| ipol | spin component index | 自旋分量索引 | 已登记 | |
| i | loop index | 循环变量（最内层原变量索引） | 已登记 | wave-1/04 补登：任务卡明列的最小长度豁免短索引 |
| j | loop index | 循环变量（第二层原变量索引） | 已登记 | 同上，与 i 成对 |
| ng | number of G | 平面波数 | 已登记 | |
| nb | number of bands | 能带数 | 已登记 | |
| nk | number of k | k 点数 | 已登记 | |
| ns | number of sticks | stick（z-pencil）数 | 已登记 | |
| cd | CommunicationDomain | 通讯域句柄实例短别名 | 已登记 | 类型全称自解释，实例可短 |
| irank | rank index | rank 索引 | 已登记 | 用户 pseudocode 风格 |
| nrank | number of ranks | rank 数 | 已登记 | |
| buf | Buffer | 存储 buffer 实例短别名 | 已登记 | 类型全称自解释 |
| vw | BufferView | 视图实例短别名 | 已登记 | 类型全称自解释 |
| ngrid | grid dimensions | 实空间网格维度（per-axis） | 已登记 | 碰撞裁定：维度 |
| npt | number of points | 实空间点数 | 已登记 | 碰撞裁定：点数 |
| npol | number of spinor polarizations | 旋量分量数（波函数 spinor 维：二分量=2，共线/标量=1） | 已登记 | 与 ipol 呼应；**≠ nspin**（用户纠正：npol 是波函数旋量维，nspin 是自旋通道/密度分量数） |
| nspin | number of spin channels | 自旋通道数 / 密度分量数（LDA=1、共线 LSDA=2、非共线=4：电荷+3 磁化） | 已登记 | 用户纠正补登：与 npol 严格区分；共线 nspin=1/2 时 npol=1，二分量 nspin=4 时 npol=2 |
| ispin | spin channel index | 自旋通道索引（0..nspin−1） | 已登记 | 与 nspin 呼应；区别于 ipol（旋量分量索引 0..npol−1） |
| uks | unrestricted Kohn-Sham | 非限制 KS 标志（自旋极化，上下势不同） | 已登记 | 用户纠正：**UKS ≠ 破缺时间反演**；独立于 npol/nspin 的开关 |
| wfc | wavefunction (coefficients) | 波函数（系数） | 已登记 | calc_rho_from_wfc 用 |
| len | length | 长度 | 已登记 | 批登记（用户批准） |
| cart | cartesian | 笛卡尔 | 已登记 | 批登记 |
| comm | communicator | 通讯体/通信 | 已登记 | 批登记 |
| recv | receive | 接收 | 已登记 | 批登记 |
| send | send | 发送 | 已登记 | 批登记 |
| src | source | 源 | 已登记 | 批登记 |
| dst | destination | 目的 | 已登记 | 批登记；dest 统一改 dst |
| acc | accumulate | 累积 | 已登记 | 批登记 |
| rhs | right-hand side | 右端 | 已登记 | 批登记 |
| lhs | left-hand side | 左端 | 已登记 | 批登记 |
| argc | argument count | C main 参数个数 | 已登记 | 批登记 |
| argv | argument vector | C main 参数数组 | 已登记 | 批登记 |
| gk2 | (G+k)² 模方 | 动能模方 | 已登记 | 物理符号；全称列避免竖线防 lint 分列错位 |
| g2 | G² 模方（Γ 球，无 k 偏移） | 倒格矢模方平方（动能对角 = g2/2） | 已登记 | 批6：wave-3/04；与 gk2=(G+k)² 严格区分（g2 无 k）；物理符号，全称列避竖线 |
| rho | ρ | 电荷密度 | 已登记 | 物理符号（登记而非 NOLINT） |
| psi | ψ | 波函数 | 已登记 | 物理符号 |
| vxc | v_xc | XC 势 | 已登记 | 物理符号 |
| vh | v_H | Hartree 势 | 已登记 | 物理符号 |
| vloc | v_loc | 局域势 | 已登记 | 物理符号 |
| exc | e_xc | XC 能量 | 已登记 | 物理符号 |
| evals | eigenvalues | 本征值 | 已登记 | 批登记 |
| occ | occupations | 占据数 | 已登记 | 批登记 |
| dim | dimension | 维度 | 已登记 | 批登记；idim 统一改 dim |
| g | G (reciprocal lattice vector) | 倒格矢符号 | 已登记 | 批2 |
| k | k (k-point) | k 点符号 | 已登记 | 批2 |
| ngmax | max number of G | 最大 G 数 | 已登记 | 批2 |
| nplane | number of planes | z 平面数 | 已登记 | 批2 |
| stick | stick (z-pencil) | z-pencil 棒 | 已登记 | 批2 |
| isend | nonblocking send | 非阻塞发送 | 已登记 | 批2 |
| irecv | nonblocking receive | 非阻塞接收 | 已登记 | 批2 |
| span | span | C++20 `std::span` 视图（`shape_span`/`stride_span` 等续接量） | 已登记 | 批3：wave-2 绑定层补登；标准库类型名，非缩写缩写化；与 BufferView 语义不冲突（后者是自研 T007） |
| ir | irreducible | 不可约（ir-k = 不可约 k 点，`calc_ir_kpoints` / `nk` 对照 `nk_full`） | 已登记 | 批4：wave-2/18 对称约化；2 字母为最小长度豁免项（与 `ik` 组合成 `ir_k`） |
| ops | operations | 操作（`symmetry_ops` = 空间群操作集合） | 已登记 | 批4：wave-2/18；只作 `symmetry_ops` 的段，不单独当变量名 |
| symprec | symmetry precision | 对称性探测容差（spglib 参数，长度单位） | 已登记 | 批4：wave-2/18；沿用 spglib 官方参数名，不自造 `tolerance` 以免与网格容差混淆 |
| dual | dual | 对偶（`dual_rotation` = 对偶变换 `R^{-T}`，作用在倒格矢/k 上） | 已登记 | 批4：wave-2/18；与 `reciprocal`（倒格基矢本身）区分 |
| tol | tolerance | 数值容差（浮点/匹配判定） | 已登记 | 批4：wave-2/18；与 `symprec`（物理对称容差）严格区分：`tol` 只吸收舍入 |
| hpsi | Hamiltonian applied to psi (Hψ) | 矩阵自由算符作用（动能逐 G 对角乘 + 势 FFT 实空间乘 + KB 投影子 GEMV），不存 ng×ng 稠密 H | 已登记 | 批5：wave-2/21 GPU hpsi；RULES §3 业内通用名优先（非自造 apply_hamiltonian）；与 `psi`（波函数）呼应；子代理正确未自行登记，编排者补登 |
| rs | Wigner-Seitz radius | (3/(4πρ))^{1/3}，Bohr；LDA 相关能/势的密度变量（rs<1 对数支 / rs≥1 有理支） | 已登记 | 批7：wave-3/05；物理符号（同 rho/psi/exc/vxc 类）；与 rhs/lhs 不碰撞；子代理正确未自行登记，编排者补登 |
| pz | Perdew-Zunger (1981) | LDA 相关能参数化（Ceperley-Alder 均匀电子气拟合），`calc_exc_vxc_pz`；rs=1 处固有 ~3e-5 跳变（拟合本身不严格连续） | 已登记 | 批7：wave-3/05；与 `lda`（近似）区分：pz 是具体参数化，pz 已蕴含 LDA；命名裁决：Python `calc_exc_vxc_lda_pz`（4 下划线超 RULES §3 ≤3）→ C++ `calc_exc_vxc_pz`（3 下划线合规，删 lda 无语义损失），循 wave-3/04 g2→g_squared 先例 |
| kb | Kleinman-Bylander | 非局域赝势算符可分离形式（V_NL=Σ_ij D_ij Σ_m ∣β_i Y_lm⟩⟨β_j Y_lm∣），`calc_kb_operator` | 已登记 | 批8：wave-3/09；业内通用名（同 ks/lda 类）；Python 模块 kb.py（nonlocal 是 Python 关键字不能作模块名）；与 `pp`（赝势总称）区分：kb 是非局域算符具体形式。**语义列用 ∣（U+2223）非 ASCII 竖线**，防 lint 朴素 split 截断（parser 健壮性归 BL-lint-python） |
| beta | β (KB projector radial) | KB 非局域投影子径向函数 β(r)（UPF 表存 r·β(r)，r× 约定），`beta_radial` | 已登记 | 批8：wave-3/09；物理符号（同 rho/psi 类）；β̃(G)=4π(−i)^l Y_lm ∫r²β j_l dr；与 dij（耦合矩阵 D_ij，C++ 用全称 coupling）区分 |
| hcc | Hamiltonian in subspace (ψ†Hψ) | Rayleigh-Ritz 子空间哈密顿量 (nstart,nstart)，GEMM 收缩 ng（非 padding）；禁 ng×ng | 已登记 | 批9：wave-4/02；业内通用名（QE 系，同 hpsi 类，RULES §3）；与 `hpsi`（Hψ 作用，(nb,ng)）区分：hcc 是子空间投影矩阵 |
| scc | overlap in subspace (ψ†Sψ) | Rayleigh-Ritz 子空间重叠 (nstart,nstart)；NCPP S=I ⇒ scc=ψ†ψ；广义本征 hcc·c=ε·scc·c | 已登记 | 批9：wave-4/02；业内通用名（QE 系）；与 `hcc` 呼应（H/S 子空间投影）；不正交 Davidson 保留 scc（ADR-0023 决策4） |
| vcc | subspace eigenvectors (rotation) | 子空间本征矢/旋转矩阵 (nstart,nband)，diagonalize(hcc,scc) 取最低 nband 列；ψ←vccᵀ·ψ | 已登记 | 批9：wave-4/02；业内通用名（QE 系）；与 `evecs`（diagonalize 全谱输出）区分：vcc 是截断到 nband 的旋转 |
| spsi | S applied to psi (Sψ) | 重叠算符作用 (nb,ng)；NCPP S=I ⇒ spsi=psi（平凡）；广义/USPP/NAO 留接口 | 已登记 | 批9：wave-4/02；业内通用名（QE 系，与 hpsi 同构 H/S）；NCPP 默认不调（S=I），scc 直接 ψ†ψ |
| nstart | subspace dimension | Rayleigh-Ritz/Davidson 子空间矢量数（起始/扩增后维数）；hcc/scc 维 = nstart×nstart | 已登记 | 批9：wave-4/02；业内通用名（QE 系）；与 `nb`（能带数 nband）区分：nstart≥nb，Davidson 扩增 nstart 至 ndim·nb |
| evecs | eigenvectors | diagonalize 全谱本征矢输出 (n,n)（列矢），与 `evals`（本征值）成对 | 已登记 | 批9：wave-4/02；与 evals 批登记（linear_algebra.diagonalize 返回 (evals,evecs)）；vcc 是其截断旋转 |

## 批10（wave-3/12 C++ DenseMatrix + gemm）——accepted（编排者裁决 2026-12-05）
下面三条由 wave-3/12 子代理登记，名字是任务卡 `docs/tasks/wave-3/12-cpp-dense-matrix.md` 与
ADR-0029 裁决 2 明定的业内通用名（非子代理自造）。编排者验收裁决：gemm（BLAS 3 级标准例程名，
同 hpsi/kb 类业内名优先 RULES §3）、ld（BLAS/LAPACK 通用前导维 lda/ldb/ldc，与 dim 严格区分）、
cols（与已收录 rows 成对，语义唯一）均属**规范内登记**（卡/ADR 已写定，非架构改名），**接受保留**。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| gemm | general matrix multiply | 通用稠密矩阵乘 `alpha·op(A)·op(B) + beta·C`（BLAS 3 级例程的标准名）；`adm::gemm` free function、`GemmStatus` | 已登记 | 批10：wave-3/12；业内通用名（同 hpsi/kb 类，RULES §3 要求业内名优先）；ADR-0029 裁决 2 与任务卡均写定 `gemm`，非自造缩写 |
| ld | leading dimension | 行主序前导维/存储步长（元素为单位；元素 (i,j) 在 `i·ld + j`，`ld ≥ cols`）；`DenseMatrix::ld()` | 已登记 | 批10：wave-3/12；BLAS/LAPACK 通用名（`lda/ldb/ldc`）；与 `dim`（维度）严格区分：ld 是存储步长，不是维数；任务卡明定访问器名 `ld()` |
| cols | columns | 矩阵列数（与已收录的 `rows` 成对） | 已登记 | 批10：wave-3/12；`rows` 早已在 PLAIN_SHORT_WORDS，若只收 `rows` 不收 `cols` 会逼调用方给同一对起两种风格的名字；语义唯一（列数） |

## 批11（wave-3/13 C++ Rayleigh-Ritz）——accepted（编排者裁决 2026-12-05）
任务卡 `docs/tasks/wave-3/13-cpp-rayleigh-ritz.md` 明定 `rayleigh_ritz` 全称名（内含人名 Ritz），
但 C++ 命名 lint 把长度 ≤ 4 的段一律按「疑似缩写」查表，`ritz` 因此被报 `naming-abbr-unregistered`
（Python 侧同名模块不受该 lint 约束，故 card 的「已登记批9」只覆盖 hcc/scc/vcc/nstart/evals/evecs）。
编排者验收裁决：`ritz` 是**人名（eponym）非缩写**——「Rayleigh–Ritz」是变分法/子空间对角化原语的
固定名称（RULES §3 业内通用名优先），lint 段长 ≤4 启发式误报，按段登记而非改名，**接受保留**。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| ritz | Ritz（人名，Rayleigh–Ritz 变分法） | 段级登记：`rayleigh_ritz`（子空间对角化原语 free function）、`RayleighRitzStatus`（其状态码枚举）；只在 `rayleigh`+`ritz` 组合里出现 | 已登记 | 批11：wave-3/13；人名不是缩写，lint 的段长 ≤4 启发式会误报，故按段登记；语义唯一（不与 `ritz` 之外任何词碰撞） |

## 批12（wave-3/14 C++ block Davidson）——accepted（编排者裁决 2026-12-06）
任务卡 `docs/tasks/wave-3/14-cpp-davidson.md` 明定 `davidson`/`teter_preconditioner` 与参数名
`psi_init`/`max_iterations`/`max_subspace`（与 Python 参考同名，调用方按卡书写）。`davidson`
（9 字）与 `teter`（5 字，人名 eponym）不触发段长 ≤4 的启发式；`init`/`max` 两个段被报
`naming-abbr-unregistered`。二者是**通用英文词素**（不是自造缩写），且出现在卡与 Python 参考
已写定的名字里，改名会与任务卡/Python 契约漂移，故按段登记（同批 11 的处理方式）。其余同类
短词（`min`、`has`、`prev`、`run` 等）**未**登记：本卡代码已把它们改成完整词
（`smallest_*`/`previous_*`/`cross_seen`/`*_enabled`/`run_davidson`），登记面尽量小。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| init | initial / initialise | 初始量：`psi_init`（Davidson 的初始猜测矩阵，卡与 Python 参考同名） | 已登记 | 批12：wave-3/14；参数名由任务卡明定，改 `initial` 会与 Python 契约与卡漂移；语义唯一（只作"初值"前缀） |
| max | maximum | 上限：`max_iterations`（迭代上限）、`max_subspace`（允许的最大子空间维数，护栏用） | 已登记 | 批12：wave-3/14；同上由卡明定；与已登记的 `ngmax`（最大 G 数）不碰撞（后者是独立标识符） |

## 批13（BL-fd-validation-harness 力 FD 验证 harness）——accepted（编排者裁决 2026-12-06）
任务卡 `docs/tasks/backlog/BL-fd-validation-harness.md` 明定公共 API `validate_forces_fd` /
`validate_stress_fd`（预留）与测试文件 `tests/python/test_fd_harness.py`。`fd`（2 字）是**标准领域
缩写**（finite difference，同 `scf`/`xc`/`fft`/`pw` 类，RULES §3「标准领域缩写也须登记」），且是
**用户明示术语**（2026-12-06「FD 泛化成 harness」）。子模块名已用全称（`_force_finite_difference.py` /
`_stress_finite_difference.py` / `_result.py`），仅公共 API 函数名 + 测试文件名用 `fd`（简洁且业内
通用，改全称会与卡/用户术语漂移）。语义唯一（有限差分，全仓库无 file-descriptor 等碰撞）。
**Python 命名 lint 覆盖尚 pending（BL-lint-python），现登记备其落地后合规**；命名 lint 现 0/77/90
（C++ 为主），登记后 `fd` 入表。其余标识符代理已用全称（finite_difference/deviation/affordance/validation）。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| fd | finite difference | 有限差分：`validate_forces_fd`（力 FD 验证 harness 公共 API）、`validate_stress_fd`（应力预留）、`test_fd_harness.py` | 已登记 | 批13：BL-fd-validation-harness；标准领域缩写 + 用户明示「FD」术语 + 卡给 API 名（同 scf/xc 先例）；子模块用全称 finite_difference，仅 API/测试名用 fd；语义唯一无碰撞 |

## 批14（BL-stress-analytic-03 C++ NLCC 应力）——accepted（编排者裁决 2026-12-06）
`nlcc`（nonlinear core correction，非线性芯修正）是**标准领域缩写**（同 `kb`/`xc`/`lda` 类，RULES §3
「标准领域缩写也须登记」），**Python 侧早已广泛使用**（`density.py`/`forces.py`/`driver/_forces.py`/
`__init__.py` 的 `calc_force_nlcc`/`rho_core`/nlcc 旗标），因 Python 命名 lint 覆盖尚 pending
（BL-lint-python）此前未检。C++ NLCC 应力子卡（`calc_stress_nlcc`）命名 lint 覆盖 C++，故现登记备合规。
语义唯一（非线性芯修正，赝势芯密度 ρ_c 参与 XC），无碰撞。`core`/`rho`/`transform`/`derivative` 为全称
非缩写（rho 若已登记物理符号则沿用）。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| nlcc | nonlinear core correction | 非线性芯修正：赝势芯密度 ρ_c 参与 XC（ρ_total=ρ_val+ρ_c），`calc_stress_nlcc`（C++ NLCC 应力）、`calc_force_nlcc`（Python 力分项）、nlcc 旗标 | 已登记 | 批14：BL-stress-analytic-03；标准领域缩写（同 kb/xc）；Python 早已用（命名覆盖 pending 未检），C++ 应力卡现登记；语义唯一无碰撞 |

## 批15（BL-stress-analytic-05 C++ KB 非局域应力）——accepted（编排者裁决 2026-12-06）
`becp`（⟨ψ∣β⟩ KB 投影重叠）是**标准 DFT 物理记号**（同 `beta`/`psi`/`rho` 类），其兄弟 `dbecp`（5 字）
已因段长 >4 豁免；生产 API 标识符用全称 `kb_overlap`/`kb_overlap_derivative`（卡约定），测试内合成
能量函数的局部物理记号用 `becp`/`synthetic_becp`，现登记备合规。`exp`（exponential，`std::exp`）是
**标准数学/库缩写**（同 `fd` 标准领域缩写先例），KB 测试高斯 β 闭式锚点用 `std::exp`，登记豁免。
另 `flux`/`six`/`gap`/`plus`/`trap`/`term` 为**普通英文词**（≤4 字触发启发式但非缩写），加入
`PLAIN_SHORT_WORDS` 豁免（同 `pair`/`real`/`core`/`zero` 先例），不登记为缩写。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| becp | ⟨ψ∣β⟩ KB projected overlap | KB 非局域投影重叠 becp_{n,a}=⟨ψ_n∣β_a⟩（hpsi_kb P†ψ），测试合成能量局部记号 `becp`/`synthetic_becp`；生产 API 用全称 kb_overlap | 已登记 | 批15：BL-stress-analytic-05；标准 DFT 物理记号（同 beta/psi/rho）；兄弟 dbecp 5字已豁免；语义唯一无碰撞 |
| exp | exponential (std::exp) | 标准指数函数 `std::exp`，KB 测试高斯 β 闭式锚点/径向变换 | 已登记 | 批15：BL-stress-analytic-05；标准数学/库缩写（同 fd 先例）；语义唯一无碰撞 |

## 批16（BL-gga-01 libxc 接入管线）——accepted（编排者裁决 2026-12-06）
`libxc` 是**交换关联泛函库专名**（library of exchange-correlation functionals，>4 字符 lint 启发式不报，
但属新增记号须登记备合规）。本仓库经 ctypes 包本地 C libxc（现 7.2.1，ADR-0031 零安装），Python 模块
`python/adm/scf/libxc.py`、函数 `calc_exc_vxc_lda_libxc`（Python）/ `calc_exc_vxc_libxc`（C++）。
**命名裁决**：Python `calc_exc_vxc_lda_libxc`（4 下划线超 RULES §3 ≤3）**接受**，循 `calc_exc_vxc_lda_pz`
先例（批7 pz 条目：Python 保留 lda 4 下划线祖父化，C++ 删 lda 3 下划线合规）；此处 `lda` 段**有语义**
（区分未来 GGA sibling `calc_exc_vxc_gga_libxc`），与 pz 并列对称可读，不删。C++ `calc_exc_vxc_libxc`
（3 下划线）合规。测试局部变量 `libxc_jump/pz_jump/quiet_nan`（段 ≤4 触发启发式）已由子代理改为
`libxc_branch_change/pz_branch_change/invalid_density`（全称，**未新增缩写**）。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| libxc | library of exchange-correlation functionals | 交换关联泛函库专名（ctypes 包本地 C libxc，ADR-0031；版本 7.2.1 per ADR-0082 D8）；Python 模块 libxc.py、calc_exc_vxc_lda_libxc（Python）/ calc_exc_vxc_libxc（C++） | 已登记 | 批16：BL-gga-01；库专名（>4 字启发式不报，登记备合规）；xc 早已登记，libxc 是库名非 xc 重复；Python 4 下划线循 pz 先例接受（lda 区分 GGA sibling）；语义唯一无碰撞 |

## 批17（BL-gga-02 GGA PBE）——accepted（编排者裁决 2026-12-06）
`sine`（正弦，三角函数完整英文词，4 字母触发段长启发式但**非缩写**）加入 `PLAIN_SHORT_WORDS` 豁免
（同 `flux`/`six`/`gap`/`plus`/`trap`/`term` 批15 先例），**不登记为缩写**。GGA 解析锚点测试包装函数
`sine_of`/`cosine_of`（`cosine` 6 字母 >4 不触发）用 `std::sin`/`std::cos`。子代理按纪律未自行改名/改注册表，
停下回报编排者裁决（正确）。另 GGA 新记号 `gga`（generalized gradient approximation）/`pbe`（Perdew-Burke-Ernzerhof）/
`sigma`（∇ρ·∇ρ）/`vsigma`（∂(ρε)/∂σ）均 >4 字母或完整词，lint 启发式不报；`gga`/`pbe` 是标准领域缩写/泛函专名，
若未来 ≤4 字段使用须登记（现 calc_exc_vxc_gga_libxc / GGA_X_PBE 等合规，lint 0）。

## 批18（文件路径 f 前缀命名公约）——accepted（用户裁决 2026-12-06）
用户 2026-12-06 定文件路径标识符命名公约（RULES §3）：`f` 前缀（file 标记，**非缩写**）+ 格式/类型 token 直连无下划线（fupf/fpsp/fjson）。token 选 **fpsp**（格式无关赝势文件，不绑定 UPF，未来 psp8 等通用）。**渐进推行**：新/改内部路径变量 f 化，用户输入键 pp_path/pp_paths 保留向后兼容（不破坏 MS-01..03 契约），现有名后续卡逐步统一。`psp`（3 字）是赝势文件格式族名（.psp8/.psp 等），与 `pp`（赝势概念/量，批前早已登记）区分：**psp 专指 f 前缀路径命名的文件 token（fpsp），pp 用于概念/量名与 grandfather 输入键 pp_path**（一缩写一语义不碰撞：psp=文件路径 token，pp=赝势概念）。`upf`（UPF 格式专名）/`json`（格式名）同属格式 token（>4 字或完整词，lint 启发式不报；upf 3 字若未来 C++ 用须登记，现 C++ 内核不读文件路径故不触）。Python 命名 lint 覆盖尚 pending（BL-lint-python），现登记备其落地后合规。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| psp | pseudopotential (file) | 赝势文件（f 前缀路径命名 token，格式无关）：`fpsp`（赝势文件路径标识符，RULES §3 文件路径公约）；与 `pp`（赝势概念/量）区分，psp 专指文件路径 token | 已登记 | 批18：用户 2026-12-06 文件路径 f 前缀公约；格式族名（.psp8/.psp）；f 是公约标记非缩写；upf/json 同属格式 token；渐进推行输入键 pp_path 保留；Python lint pending 登记备合规 |

## 批19（wave-3/16a-7-T3a eigensolve 绑定命名）——accepted（编排者裁决 2026-12-09）
T3a 绑定层 lint_naming 11 条 + clang-format 22 条裁决（循批16「测试局部变量改全称未新增缩写」+ 批17/span
「标准库名 ≤4 字母走登记」先例；编排者命名权限，非 NOLINT 豁免故无需用户批准）：
- `cos`/`sin`（`std::cos`/`std::sin` 标准库三角函数名，≤4 字母触发段长启发式）：循 `span`（std::span，
  naming-lint.md §4）先例「标准领域缩写也须登记」，登记为 cosine/sine 标准库数学函数名（非用户自造缩写）。
  测试 fill_synthetic_kb 用 `std::cos` 填合成耦合数据属 call site（§6 line 130 本不查调用点，正则启发式
  漏判为构造调用），登记后合规，**不改物理 fixture 数据**。`sine` 完整词已在 PLAIN_SHORT_WORDS（批17），
  `sin` 是其标准库缩写名，成对登记备未来 ≤4 字段使用。一缩写一语义无碰撞。
- 生产形参 `evals_out`（段 `out` 未登记）→ 改全称 `evals_output`（output >4 字母不触发；批16「全称未新增
  缩写」先例；context_kernels 新文件 cosmetic 形参改名，非数值/类型签名变更）。**不登记 generic `out`**。
- 测试局部变量改全称（批16 先例，未新增缩写）：`wrapper_sub`/`chain_sub`→`wrapper_subspace`/`chain_subspace`；
  `wrapper_rr_evals`/`chain_rr_evals`→`wrapper_subspace_evals`/`chain_subspace_evals`；`re`/`im`→`real_part`/
  `imaginary_part`；`ng0`/`ng1`→`ng_first`/`ng_second`（`ng` 已登记，数字后缀成独立段，改全称词）。
- 22 条 clang-format 违规均在 T3a 自有新文件（context_kernels.h/cpp）+ 追加头行（cpu_calculation_context.h），
  cosmetic 格式化（whitespace），不改数值/签名/既有核；git diff 须仍纯追加（0 deletions）。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| cos | cosine | 标准库三角函数 std::cos（实空间解析势 / 合成耦合数据）；≤4 字母标准领域缩写须登记 | 已登记 | 批19：T3a；循 span（std::span）先例；call site 启发式漏判，登记合规不改 fixture |
| sin | sine | 标准库三角函数 std::sin；与 cos 成对登记备未来 ≤4 字段使用 | 已登记 | 批19：T3a；sine 完整词已在 PLAIN_SHORT_WORDS（批17），sin 是其标准库缩写名 |

## 改名待执行 → 已执行（wave-1/03 完成）
- idim → dim、dest → dst 已由 wave-1/03 落地；ie 在其代码中本不存在（用 idx）。
- 物理符号已登记，lint 不再报；不用 NOLINT 掩盖。
- wave-1/03 另为 lint 做的语义不变重命名：gk2→kinetic、live_count→alive_count、n→rank_count、
  peer/prev→next_rank/back_rank、b→b_cart、g1/g2→g_cart1/g_cart2、g_plus_k→g_shifted、
  good→intact、too_small→narrow_buf（已认可）。

## 碰撞裁定（已决，用户按推荐批准）
- 网格维度 = `ngrid`（per-axis ngrid_x/y/z 或 ngrid[3]）；实空间点数 = `npt`。不再用 nr 指两者。
- stick 数 = `ns`；**旋量分量数 = `npol`**（波函数 spinor 维，与 ipol 呼应）；**自旋通道数 = `nspin`**（密度分量，与 ispin 呼应）。
  二者严格区分（用户纠正）：共线 nspin=1/2 → npol=1；二分量非共线 nspin=4 → npol=2。`uks` 是独立的自旋极化标志（≠时间反演破缺）。
  **wave-2/10 曾误把 occupation 的 nspin 改名 npol，需回退**（nspin 本就正确）。
- 其它新增缩写登记前须查本表防碰撞。

## 豁免登记（naming-exemptions）
硬上限/最小长度/缩写合规的人工豁免在此登记（或独立文件），格式：
| 标识符 | 违反条目 | 理由 | 批准人 | 日期 |
|---|---|---|---|---|
代码中对应 `// NOLINT(具体check)` + 理由注释。豁免须人工评审批准，不得自动放行。
## 批20（wave-3/16a-7-T7 M1 RPC codec / msgpack）——accepted（implementor 依卡登记，待编排者验收）
M1 卡 `docs/tasks/wave-3/16a-7-m1-rpc-codec.md` §A/§B/§C 与 ADR-0041 D1/D3 + 增补 A1 明定 RPC 帧格式与
msgpack 载荷。`Rpc`（3 字）、`op`（2 字）、`ack`（3 字）、`ext`（3 字）是**标准协议/序列化术语**（同
`scf`/`fft`/`fd` 类，RULES §3「标准领域缩写也须登记」），且已是卡/ADR 写定的名字（`RpcFrameError`/
`RpcProtocolError`/`RpcStream`/`reply_op`/`HELLO_ACK`/`EXT_TYPE_ARRAY`），改名会与卡和 Python 侧
（`python/adm/rpc/`）契约漂移，故登记而非改名。语义均唯一、互不碰撞：`op` = operation（帧头 op 码 /
op 表），与已登记 `ops`（symmetry operations，只作 `symmetry_ops` 段）不冲突——后者是空间群操作集合，
前者是 RPC 操作码，语境完全不同（本条只在 rpc 域使用）。`msgpack`（7 字，>4 不触发启发式）作库专名登记
备合规（同批16 `libxc` 先例）。
`pack`/`host`/`wire`/`low`/`high`/`raw`/`trim`/`fail` 等 ≤4 字的**普通英文词**一律**不登记**，改全称
（同批16/批19「全称未新增缩写」先例）：`pack_array/pack_string/pack_fields`→`write_ext_block`/
`write_text_block`/`write_field_block`（msgpack 自身的 `packer.pack_array/pack_ext/...` 是调用点，保留）；
`host`→`native`、`wire_bytes_count`→`declared_bytes`、`low/high`→`minimum/maximum`。
| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| rpc | remote procedure call | 远程过程调用（Stage M 计算服务协议）：`include/adm/rpc/`、`python/adm/rpc/`、`RpcFrameError`/`RpcProtocolError`/`RpcStream`、帧头 op 码 | 已登记 | 批20：M1 卡 §A + ADR-0041 D1；标准领域缩写（同 scf/fft 类）；PascalCase 按词作 `Rpc`（非 `RPC`） |
| op | operation | RPC 操作码：帧头 `op`（u32）、`reply_op`/`is_reply_op`/`request_op`、op 表与 per-op schema | 已登记 | 批20：M1 卡 §B；与已登记 `ops`（symmetry operations，只作 symmetry_ops 段）语境不同不碰撞：op=操作码，ops=空间群操作集合 |
| ack | acknowledgement | 握手确认帧：`HELLO_ACK`（op 0x0002）、`check_hello_ack`、`SERVER_FLAG_ENDIAN_MARKER` 所在回复 | 已登记 | 批20：M1 卡 §B2（HELLO_ACK 四字段冻结点）；协议标准术语 |
| ext | extension | msgpack 扩展类型：numpy 数组走 ext type 0x01（`EXT_TYPE_ARRAY`、`ext_body`、`packer.pack_ext`） | 已登记 | 批20：M1 卡 §C + 增补 A1；msgpack 规范术语（fixext/ext8/16/32） |
| msgpack | MessagePack | 序列化库专名（C++ msgpack-cxx 6.1.0 / Python msgpack 1.2.4）：承载 per-op 定序 array 载荷，帧/op/None/错误协议仍手写 | 已登记 | 批20：ADR-0041 增补 A1；库专名（>4 字启发式不报，登记备合规，同批16 libxc 先例） |

## 批21（server 命名债清理 + 命名门覆盖扩展到 server/）——implementor 依任务登记，待编排者验收
`tools/lint_naming.py` 的默认扫描原先漏 `server/`（C++ 目录清单里没有）与 `tests/server_*.py`
（`.py` 不在 `SOURCE_SUFFIXES` 里 ⇒ 只在显式传文件时被扫），Stage M 的服务器代码因此长期脱离
命名门。补扫后暴露的三类段在**注册表**侧登记（其余按 批16/批19/批20「改全称不留短写」先例处理）：

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| id | identifier | 标识符（场的数值键）：`field_id`（M1 卡 §B 冻结的 26 项场表的键，wire 契约术语），及其派生的测试名段 | 已登记 | 批21：`field_id` 是 M1/ADR-0041 冻结契约，改名即破 wire；与已登记 `idx`（index = 位置索引）语义不同不碰撞——`id` 指标识符本身，`idx` 指序号 |
| hot | hot path / hot kernel | 热点核（Stage M 的九个热点 op 及其 dispatch 面）：`server/dispatch_hot.*`、拒绝带 `HOT_STATUS_NOT_READY`/`HOT_STATUS_BAD_REQUEST`、测试助手 `hot_call`/`expect_hot`/`hot_script` | 已登记 | 批21：项目内既有术语（文件/常量/A2A 语境已用）；语义唯一无碰撞 |
| str | string | Python 内建文本类型 `str`（测试函数签名的 type 注释：`what: str`、`-> str`） | 已登记 | 批21：语言内建类型名（同 `CPP_TYPE_TOKENS` 里 `int`/`bool` 的先例），无法改全称（改了就不是语言类型） |

同批**不登记、改全称/挪 PLAIN_SHORT_WORDS** 的段（批16/19/20 先例）：`wire`（改 `dtype_mismatch`）、
`not`/`end`（改 `unready`/`match`）、`bytes` 复数形式不新增（`byte` 是完整英文词，入 `PLAIN_SHORT_WORDS`）；
`exit`/`ping`/`try` 同样是完整英文词，入 `PLAIN_SHORT_WORDS` 而非注册表。

## 批22（wave-5/16c-0 公开面改名：session 原语新名里的缩写）——implementor 依卡登记，待编排者验收
卡 `docs/tasks/wave-5/16c-0-naming-docstring-refactor.md` 按 ADR-0042 D3 把 session 原语改成
`init_gplusk_ekin_kb` / `init_kbproj_vloc_core_tables` 等名字，其中出现下列段。语义均唯一、互不碰撞
（`ekin` 是动能**量**，`kbproj` 是 KB 投影**子表**，`gplusk` 是波矢**平移后的 G**，三者不同层）。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| mp | Monkhorst-Pack | k 网格取样方案：`kmesh` 展开的**完整** MP 网格（`adm.scf.kpoints.enumerate_kpoints`，标准移位 `k_i=(2m−n−1)/(2n)`；不做对称约化，ADR-0008） | 已登记 | 批22：卡面登记项；当前只出现在文档/注释（标识符侧仍写 `kmesh`/`kpoints`），登记备后续命名合规 |
| gbas | G basis | 倒空间（G）基组：某 k 球内平面波集合（`|G+k|²/2 ≤ cutoff`），即 `wfc`/`kinetic` 的列/行所在的基 | 已登记 | 批22：卡面登记项；当前仅文档术语，标识符侧用 `ng_w(ik)`/`sphere`/球内行序表述 |
| vnn | nuclear-nuclear (ion-ion) potential energy | **离子-离子**静电能（Ewald 求和，Hartree）：`adm.scf.ewald.calc_ewald_energy` 的输出，`calc_energy` 的 `ewald_energy` 入参 | 已登记 | 批22：卡面登记项；内核函数名保持 `calc_ewald_energy`（既有名，不改），本缩写只用于文档/简称 |
| ekin | kinetic energy | 动能：对角 `kinetic(ik) = |G+k|²/2`（Hartree，ħ²/2m=1），也是 Davidson 预条件器的输入 | 已登记 | 批22：出现在 `init_gplusk_ekin_kb`（公共原语名）；与已登记 `kinetic`（C++ buffer 名）同义不同形，逐字面区分是无量纲别名不碰撞 |
| kbproj | Kleinman-Bylander projector | KB 非局域赝势投影子表：`β` 径向表 / `D_ij` 耦合 / 形状因子等逐物种 ragged 表 | 已登记 | 批22：出现在 `init_kbproj_vloc_core_tables`；与已登记 `kb`（可分离形式算符）配合：`kb` 指形式，`kbproj` 指逐物种投影子**表** |
| gplusk | G + k | 平移波矢 `G+k`（Bohr⁻¹）：动能与 KB 投影子自变量的来源，`g_shifted(ik)` 视图即它 | 已登记 | 批22：出现在 `init_gplusk_ekin_kb`；强调它**不是** `G`（非 Γ 点下不同），故不简写为 `g` |

## 批23（wave-5/16c-4c 应力 staging 场常量改名：把超 RULES §3 长度/下划线限的常量压回合规）——implementor 依卡登记，待编排者验收
卡 `docs/tasks/wave-5/16c-4c-*.md` 项1：`include/adm/rpc/ops.h` 的四个应力 staging 场常量
（原 `FIELD_STRESS_EWALD_G_CART` / `_EWALD_G_SQUARED` / `_EWALD_STRUCTURE_FACTOR` /
`_PAIR_CHARGE_PRODUCTS`）总长 >32 或下划线 4 个 >3，`tools/lint_naming.py` 报 6 条。压缩时**优先复用
既有登记缩写**：`ew` 未登记且单用不足以压段数（`FIELD_STRESS_EW_G_CART` 仍 4 下划线），故把
「Ewald 求和球内的 G」整体登记为 `ewg`（一段承载 `G` 与 `ewald` 两层语义，正好把段数从 5 压到 4）。
wire field_id 整数值**零改**（golden 帧逐位不变为硬门），只改标识符。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| ewg | Ewald sum G (sphere) | Ewald 求和球内的 G 集合：应力 staging 的 `FIELD_STRESS_EWG_CART`（3·n 分量）/ `FIELD_STRESS_EWG_SQUARED`（G² 模方）/ `FIELD_STRESS_EWG_SFAC`（S_Z(G)）三表共用；与密度球 `FIELD_STRESS_G_*` 区分——前者是 Ewald 参考表的枚举域，后者是密度行序的 G | 已登记 | 批23：借 `ew`+`g` 合并成段，纯为满足 RULES §3 下划线 ≤3；语义唯一无碰撞（`g`=单个倒格矢，`ewg`=Ewald 球内 G 集合） |
| sfac | structure factor | 结构因子 S(G)=Σ_j exp(iG·r_j)：`FIELD_STRESS_EWG_SFAC`（Ewald 侧，电荷加权 S_Z(G)）；密度侧仍写全称 `FIELD_STRESS_STRUCTURE_FACTOR`（长度合规不改） | 已登记 | 批23：段长压缩所需；与已登记 `vnn`/`ekin` 同批风格（只用于标识符，文档仍写 structure factor） |
| qprod | charge products | pair 电荷积 Z_i·Z_j：`FIELD_STRESS_PAIR_QPROD`（Ewald 实空间 pair 表的第三列，与 `PAIR_VECTORS`/`PAIR_DISTANCES` 同序） | 已登记 | 批23：原 `PAIR_CHARGE_PRODUCTS` 总长 33 > 32；`q` = charge（本项目内尚无 `q` 语义占用），与 `pp`（赝势）不碰撞 |

## 批24（wave-6/17a 项目短名：abk→adm）——implementor 依卡登记，待编排者验收
卡 `docs/tasks/wave-6/17a-adm-atomic-rename.md` 项6 + ADR-0043 D1/D3：项目短名由 `abk` 改为 `adm`，
成为根命名空间（`namespace adm`）、Python 包名（`adm.*`）、CMake 项目/库名（`adm_kernel`）、
server 二进制名（`adm_compute_server`）与 `SERVER_NAME`（`adm-scf`）。**逐位门不破**：`RPC_MAGIC` 数值、
wire field_id/op 整数值、golden 帧内容与 `tests/data/rpc_frames/` 的 `"abk-0.1.0"` 历史 fixture 字面量零改。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| adm | agentic-dft-mcp | 项目短名：根命名空间 `adm::`、Python 包 `adm`、CMake 项目/库 `adm_kernel`、server `adm_compute_server`（`SERVER_NAME` = `adm-scf`） | 已登记 | 批24：ADR-0043 D1/D3；`a`gentic `d`ft `m`cp 首字母，并谐音 Adam（双关，README 叙事）。非可拆段缩写，命名空间/项目短名不查段长 |

## 批25（wave-11/22c admmod 三 tool：save_mod / load_mod / list_mods）——implementor 依卡登记，待编排者验收
卡 `.qoder/docs/tasks/wave-11/22c-admmod-tools.md` + ADR-0048 D1/D5：机制名 `admmod`，产物单位
`mod`（customization/game-mod 义，非 module 缩写）；MCP tool 名 `save_mod` / `load_mod` /
`list_mods` 由卡面写定。`mod` 为 3 字段，按"疑似缩写"登记；`mods` 是复数形，注册表不做复数展开，一并登记。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| mod | modification (game-mod sense) | 个人化持久化产物单位（非 Python module）：一个 mod = 一个目录（manifest.json + tables/*.npy + code/*.py），存算符表达式声明 + 结构表 + code 引用 | 已登记 | 批25：ADR-0048 D1/D3 用户亲裁命名（modding 机制同构，避 `harness`/`module` 碰撞）；MCP tool `save_mod`/`load_mod` |
| mods | modifications (plural) | `mod` 的复数形，出现在 `list_mods`（枚举可用 mod 包） | 已登记 | 批25：注册表不自动展开复数（`is_plain_word` 只对普通英文词做复数），故显式登记 |
| admmod | adm modding | adm 的 modding 机制全称：数据层 `adm.session._mod` + MCP 面三 tool + mod 包格式 | 已登记 | 批25：ADR-0048 D1；非可拆段（同 `adm` 项目短名），文档/注释用 |

## 批27（wave-14/25a-i 径向样条重采样前端）——implementor 依卡登记
任务卡 `.qoder/docs/tasks/wave-14/25a-i-radial-resample.md`：新公共函数 `calc_pwproj_from_upf`
用格式专名 `upf`（UPF v2 赝势格式；与批18 文件格式 token 族一致，`upf.py`/`read_upf` 先例）。
`upf` 为 3 字格式 token，语义唯一（专指该格式，不泛化为任意赝势），一缩写一语义不碰撞。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| upf | UltraSoft Pseudopotential format | UPF v2 赝势格式专名：`calc_pwproj_from_upf` opt-in 适配器（read_upf 输出 r·β 原样）；与 `pp`（赝势概念）/ `psp`（路径 token，格式无关）区分——`upf` 专指该格式 | 已登记 | 批27：wave-14/25a-i；任务卡钦定 UPF 适配器入口；格式 token 现役先例 upf.py/read_upf，登记备 Python lint 合规 |

## 批28（wave-14/25r 通用 ⟨G,f⟩ 投影核族改名 pwproj）——implementor 依卡登记，待编排者验收
任务卡 `.qoder/docs/tasks/wave-14/25r-pwproj-rename.md`（承接原批26 登记）：用户裁决旧名语义不透明，
通用 ⟨G,f⟩ 投影核族全量改名 pwproj，函数名 `calc_pwproj`（禁 `calc_pwproj_projection` 语义重复）。
`pwproj` 为非通用英文词组，按「疑似缩写」登记；语义唯一（全仓无其它 pwproj 占用），
记号 ⟨G,f⟩ 沿原批26 修复先例（表内用逗号替 ASCII 竖线，避免分列）。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| pwproj | plane-wave projection | 原子中心函数到平面波的投影核：`pwproj.py` / `calc_pwproj` / `test_pwproj.py`（ADR-0052 通用 ⟨G,f⟩ 核）；与 `g`（倒格矢）/`f`（函数）组合记号，非独立物理量 | 已登记 | 批28：wave-14/25r；取代原批26 的旧名登记（机制 G 零残留），任务卡/用户已裁决 API 名，语义唯一无碰撞 |

## 批29（wave-14/25f-1 AtomicRadialFlattenedMapping 索引双射）——编排者验收 accepted（2026-12-15）
任务卡 `.qoder/docs/tasks/wave-14/25f-1-atomic-radial-mapping.md` + ADR-0055 D1：
`AtomicRadialFlattenedMapping` 类型名本身无缩写（全称自解释），但 ADR D1 明文定义的生成/查询
分量记号（`ityp`/`iat`/`irdl`/`irdl_glb`/`nrdl`/`ntyp`）与角动量/磁量子数物理符号
（`l`/`m`）作为公开方法参数与元数据键直接落在 Python API 上，按严格注册表登记备合规。
语义均唯一、互不碰撞：`iat` 是全局原子序，与 `ityp`（物种序）成对；`irdl` 是局域径向函数序
（现名 ζ 的显式名），`irdl_glb` 是全局扁平序（`glb` 已登记）；`nrdl` 是每 (ityp,l) 径向函数
个数；`ntyp` 是物种数。`l`/`m` 为物理符号（同已登记 `rho`/`psi` 类），非缩写。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| ntyp | number of species types | 物种类型数（`atoms_per_type` 之长度；`ityp ∈ [0, ntyp)`） | 已登记 | 批29：ADR-0055 D1 生成参数；与 `nrdl`/`nspin` 等成对不碰撞 |
| ityp | species type index | 物种序索引 `0..ntyp-1`（`(ityp, iat, l, irdl, m) ↔ irdl_glb` 分量之一） | 已登记 | 批29：ADR-0055 D1；与 `iat` 成对（物种 vs 原子） |
| iat | atom index | 全局原子序索引 `0..natom-1`（须归属其 `ityp` 聚簇段） | 已登记 | 批29：ADR-0055 D1；与 `ityp` 成对 |
| irdl | local radial function index | 同一 `(ityp, l)` 内的局域径向函数序（ζ 的显式名，`0..nrdl-1`） | 已登记 | 批29：ADR-0055 D1；与 `irdl_glb` 局部/全局成对 |
| irdl_glb | global flattened radial function index | 全局扁平径向函数序 `0..rank-1`（映射值域；`glb` 已登记） | 已登记 | 批29：ADR-0055 D1；`irdl` + `glb` 组合，非新语义碰撞 |
| nrdl | number of local radial functions (per l) | 每 `(ityp, l)` 的局域径向函数个数（≥1） | 已登记 | 批29：ADR-0055 D1 生成参数；与 `irdl` 成对 |
| l | angular momentum quantum number | 角动量量子数（物理符号；`l ≥ 0`，实球谐阶） | 已登记 | 批29：物理符号（同 rho/psi 类）；同时作 `index_of` 形参名（单字母已登记故 min-length 合规） |
| m | magnetic quantum number | 磁量子数（物理符号；固定 `−l..+l` 升序，ADR-0052 D2 / ADR-0055 D4） | 已登记 | 批29：物理符号（同 rho/psi 类）；同时作 `index_of` 形参名 |

## 批30（wave-18/B1 小盒通信：`wfn` 登记）——implementor 依卡登记，待编排者验收
任务卡 `.qoder/docs/tasks/wave-18/B1-mpi-communication.md`：C++ 交换原语参数名 `wfn_slab`
（小盒调用方给出的实空间场 slab）需要 `wfn` 段；它与已登记的 `wfc`（**系数**）区分——`wfc`
是球内 G 系数，`wfn` 是实空间场值（同一物理量波函数的不同表示，语义不碰撞）。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| wfn | wavefunction (real-space values) | 实空间波函数场值（盒格点 / slab 上的 u(r)）：`wfn_slab`、`test_atom_box.py` 的 `wfn`；与 `wfc`（倒空间系数）区分 | 已登记 | 批30：wave-18/B1；盒内核输入记号（ADR-0058 阶段 A/B 同源） |

## 批31（wave-21/R3：ADR-0060 D11 定名 vloc_sr/vloc_lr + server 测试标准缩写批登记）——implementor 依卡登记，待编排者验收

- **`sr`/`lr`（ADR-0060 D11 用户 2026-12-18 第三轮裁决定名）**：表达式扩展新 kind 定名
  `vloc_sr` / `vloc_lr`（禁 short/long 全词版，卡面要求登记缩写注册表）。碰撞检查：本表
  `sr`/`lr` 无既有语义占用（`grep '^| *sr *|'` / `'^| *lr *|'` 零命中），全仓标识符侧亦无
  既有 `_sr`/`_lr` 语义（仅本次 `vloc_sr`/`vloc_lr` 计划使用）；`vloc` 已登记（局域势），
  `sr`/`lr` 各补距离区间语义，一缩写一语义不碰撞。
- **`atol`/`rng`/`tmp`（默认门 tests/server_*.py 14 问题修复）**：三者均为标准 pytest /
  科学计算缩写（`numpy.isclose(atol=...)` / `numpy.random.Generator` / pytest 内建
  `tmp_path` 夹具），按卡「标准 pytest/科学计算缩写可批量登记」登记；`tmp_path` 是 pytest
  注入的夹具名，改名即断夹具注入，故必须登记而非改名。碰撞检查：本表 `atol`/`rng`/`tmp`
  零命中（`tmp` 仅在 lint_naming_constants.py 注释里作为"不放 PLAIN_SHORT_WORDS"的反例提到，
  非语义占用），全仓标识符侧无冲突语义。`rng` 是随机数生成器（不是 range）；`atol` 是绝对
  容差（与已登记 `tol` 区分：`tol` 通用数值容差，`atol` 是测试断言的绝对容差参数名）。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| sr | short-range | 短程：`vloc_sr`（表达式扩展内置 kind，短程局域势；ADR-0060 D11 用户裁决定名，禁 `short` 全词版） | 已登记 | 批31：ADR-0060 D11；碰撞检查：本表/全仓无既有 `sr` 语义占用；与 `vloc` 组合 |
| lr | long-range | 长程：`vloc_lr`（表达式扩展内置 kind，长程局域势；ADR-0060 D11 用户裁决定名，禁 `long` 全词版） | 已登记 | 批31：ADR-0060 D11；与 `sr` 成对；碰撞检查：本表/全仓无既有 `lr` 语义占用 |
| atol | absolute tolerance | 测试断言的绝对容差参数：`server_hot_numeric_test.py` 的 `assert_close(..., atol=...)` / `assert_field_close(..., atol=...)`（沿用 `numpy.isclose` 参数名） | 已登记 | 批31：wave-21/R3 默认门修复；标准科学计算缩写（numpy.isclose 参数名）；与 `tol`（通用数值容差）区分：atol 是测试断言专用绝对容差 |
| rng | random number generator | 随机数生成器实例：`server_hot_support.py` 的 `noise(rng, shape)` 形参（`numpy.random.Generator`） | 已登记 | 批31：wave-21/R3 默认门修复；标准 numpy 缩写（非 range 缩写）；语义唯一无碰撞 |
| tmp | temporary | 临时目录/文件：pytest 内建夹具 `tmp_path`（`server_integration_test.py` 等测试形参，pytest 注入名不可改） | 已登记 | 批31：wave-21/R3 默认门修复；标准 pytest 缩写（夹具 `tmp_path`）；改全称会断 pytest 夹具注入，故登记 |

## 批32（U1：vloc 统一范围分离链 — `method` 参数与短程径向表定名）——implementor 依卡登记

卡面（`.qoder/docs/tasks/ao-0.2.0/07-unified-vloc-range-separation.md`）固定了 `erf` 法参数名
`beta_er` / `rmax_sr` / `sr_dr` / `mask_rc`（强制不得改名），故需登记 4 个新缩写段：

- **`rc`**：mask 截断半径（`mask_rc` / `rc_mask` / `mask_rc_by_species`；Bohr）。碰撞检查：本表
  `rc` 零命中；全仓既有 `rc_by_species` 同一语义（截断半径），无第二语义占用。
- **`er`**：`erf` 屏蔽库仑分裂参数（`beta_er`，Bohr⁻¹）。碰撞检查：本表 `er` 零命中；与既有
  `erf`/`erfc` 数学函数名一致，语义唯一。
- **`rmax`**：径向截断上限（`rmax_sr`，Bohr）。碰撞检查：本表 `rmax` 零命中。
- **`dr`**：径向网格步长（`sr_dr`，Bohr）。碰撞检查：本表 `dr` 零命中。

| 缩写 | 全称 | 语义 / 语境 | 状态 | 备注 |
|---|---|---|---|---|
| rc | cutoff radius | 物种短程/掩模截断半径（Bohr）：`mask_rc`（U1 `init_vloc_lr_g` 关键字，卡面固定名）、`rc_mask`（`ShortRadialSpec`）、`mask_rc_by_species`（`prepare_vloc_lr`） | 已登记 | 批32：U1（ADR-0087 A2）；与既有 `rc_by_species` 同语义，无碰撞 |
| er | erf-screening | erf 屏蔽库仑分裂参数：`beta_er`（Bohr⁻¹；U1 `init_vloc_lr_g` 关键字，卡面固定名） | 已登记 | 批32：U1（ADR-0087 A2-3）；与 `erf`/`erfc` 数学函数同源，语义唯一 |
| rmax | radial maximum | 径向短程截断上限：`rmax_sr`（Bohr；U1 `init_vloc_lr_g` 关键字，卡面固定名） | 已登记 | 批32：U1（ADR-0087 A2-3）；与 `rc` 区分：rmax 是 erf 法短程上限 |
| dr | grid spacing | 均匀径向网格步长：`sr_dr`（Bohr；U1 `init_vloc_lr_g` 关键字，卡面固定名） | 已登记 | 批32：U1（ADR-0087 A2）；径向 `sr` 节点步长 |
