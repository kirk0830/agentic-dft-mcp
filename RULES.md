# RULES.md — adm（agentic-dft-mcp）工程规范 v0.1

状态标记：【已定】= 用户已确认；【待议】= 提案，待讨论后转【已定】（重大项另立 ADR）。

## 1. 总则【已定】
- 干净重写：不继承任何命名、结构、反模式（ADR-0002 / ADR-0003）。
- 物理优先：先定物理量、单位、数据流，再定容器与算法；内核必须可独立测试。
- 编排者不实现、不调研隔壁仓库；实现与调研一律走子代理任务卡（AGENTS.md 铁律）。
- 【已定】定位：PW 基组、仅 KSDFT 的 **E/受力/应力计算器**（ASE 可调用跑 AIMD）；SCF 为内核；
  能带/DOS/内部 MD/OFDFT/SDFT 排除（ADR-0004 经 ADR-0016 修订）。

## 2. 语言与工具链【部分已定】
- 【已定】C++20（GCC 13.3）+ CUDA ≥ 12.8（sm_120）；CMake ≥ 3.28 + Ninja（ADR-0005 / ADR-0006）。
- `std::mdspan` 不可用（需 GCC 15）：视图类型自研薄封装或 vendored mdspan 参考实现（需 ADR）。
- 格式化：clang-format（LLVM 基线，4 空格缩进，100 列）；静态检查：clang-tidy。
- 编译器警告：`-Wall -Wextra -Wpedantic -Werror`（CI 与本地一致）。

## 3. 命名【部分已定】
| 对象 | 提案 | 示例 |
|---|---|---|
| 目录 / 文件 | snake_case | `src/scf/density_mixing.cpp` |
| 头文件 / 源文件 | `.h` / `.cpp`；CUDA `.cu`；测试 `*_test.cpp` | `poisson_solver.h` |
| 类 / 结构体 / 枚举 | PascalCase | `PoissonSolver` |
| 函数 / 变量 | snake_case | `mix_density(...)` |
| 私有成员 | 尾下划线 | `grid_` |
| 编译期常量 | UPPER_SNAKE_CASE | `BOHR_PER_ANGSTROM` |
| 模板参数 | PascalCase | `typename Scalar` |
| 命名空间 | 全小写，根命名空间 = 项目短名 `adm`（ADR-0043） | `adm::scf` |
| 宏 | 禁止（`#pragma once` 代替 include guard）；**配置宏例外**（CMake 定义、`ADM_` 前缀，如 `ADM_HAS_MPI`）；`_MPI` 等保留标识符禁用 | — |
- 物理量命名必须体现单位或采用强类型（提案：内部原子单位制，见 §5）。
- 【已定】文件结构即语义（用户定）：目录路径读作 "c of b of a"（src/scf/davidson.cpp = davidson of scf of src）；
  目录名 snake_case 语义层级；**禁止无意义前缀**（module/source 等，隔壁污染）。文件局部 helper 用
  static free function 置于消费它的 .cpp（如 orthogonalize），不进公共 API。
- 【已定】**名不重复路径域语义**（ADR-0024，用户 2026-12-05）：函数/类型名不重复 import 路径（包/模块）已携带的**域语境**——
  路径既给域（scf/pw/pp/xc 等），名只补「区分自身所需」的动作+对象/方法，不复述域（避免不良语义扩散）。
  反例：驱动名把域 `scf` 再写一遍（念作 "run 带 scf 后缀 of scf of adm"，scf 域重复，A 类违例；
  该存量违例已于 2026-12-23 改名波次改为 `adm.scf.run`＋包 `adm.scf.driver/`，ADR-0024 增补）；
  正例 `from adm.scf import run`（= "run of scf of adm"）、`os.path.join`。
  **判定**：重复 token 是**域语境**（A 类，原则禁止，新命名当场否）还是**动作对象**（B 类，受 calc_<具体量> 保护，容忍模块=对象结构冗余如 stress.calc_stress）。
  存量 A 类违例已由 2026-12-23 改名波次清零（FP-02② 闭合，clean break 无别名）；
  前瞻即刻生效，新命名 bargain 须念 "c of b of a" 查域 token 重复。
- 【已定】容器命名原则（ADR-0009）：容器名可指称其索引空间（planewave / grid / band 等
  基组/几何概念），严禁指称所存物理量（density / wavefunction / potential）。
  禁止 `PW_Basis` 式"物理量即容器"命名。
- 【已定】命名纪律（ADR-0009）：禁止仓促命名与黑话（如 Slab3D 被否）；名字必须语义自明；
  命名经讨论 bargain 确认后才进实现；opaque jargon 不可。**业内通用名优先**（标准运算用领域惯用名，
  如 `hpsi` 而非自造 `apply_hamiltonian`）。**物理量计算 free function 用 `calc_<具体量>` 前缀**
  （如 `calc_vhartree`）；solve/compute 等泛动词被否（不够具体/太大）。**多输出函数名字诚实列全输出**
  （如 `calc_exc_vxc` 同时列 exc 与 vxc，不偏指/隐含）。**同量多法时名字带来源/方法**
  （如 `calc_rho_from_wfc` vs `calc_rho_from_atomic`，避免 calc_rho 歧义）。**原语名字只含内禀语义，
  调用者语境/参考系不入名**（如 `diagonalize` 不含 subspace；subspace/Rayleigh-Ritz 属 davidson 调用层）。
- 【已定】变量命名公约（用户确认）：
  - 缩写：**严格注册表**——仅 `tools/naming/abbreviations.md` 登记的缩写可用，未登记禁用，
    新缩写经讨论登记，注册表须防碰撞（一缩写一语义）。标准领域缩写也须登记（种子待批）。
  - 大小写：类型 PascalCase（**尽可能全称**，自解释），**缩写按词**（Fft/Xc/Pw/Mpi/Gpu，非 FFT/XC/PW）；
    变量/函数 snake_case；常量 UPPER_SNAKE_CASE（配置宏保留 ADM_ 前缀以区分）；宏禁止（配置宏例外）。
  - 实例短别名：类型名全称自解释时，实例变量可用注册短别名（如 cd = CommunicationDomain）；别名须登记注册表。
  - 下划线：snake_case 词间单 `_`；C++ 私有成员尾单 `_`（不计入数量上限）；**Python 私有符号允许前导单下划线**
    （语言惯例，ADR-0060 D5，用户 2026-12-18 裁决）；禁双前导（name mangling）/连续下划线。
  - 硬上限（已定，可豁免）：标识符总长 ≤ 32 字符；每段（snake 词 / Pascal 大写词）≤ 16 字符
    （容纳全称如 Communication=13）；snake_case 下划线数 ≤ 3。最小长度：变量 ≥ 2（注册短索引/别名豁免）。
    **测试函数名豁免总长/下划线数硬上限**（pytest 长描述名行业惯例，ADR-0060 D5，用户 2026-12-18 裁决）；仍须语义自明。
  - 检查：`readability-identifier-naming`（大小写/前后缀，现成）+ `readability-identifier-length`
    （**最小**长度，现成）；**最大长度/段长/下划线数/缩写合规需自研 lint**（clang-tidy 无现成最大长度检查）。
  - 豁免：`// NOLINT(具体check)` + 理由注释 + 登记 naming-exemptions + 人工评审批准。
- 【已定】**文件路径标识符命名公约**（用户 2026-12-06）：持有文件路径的标识符 = **`f` 前缀（file 标记，非缩写）+ 格式/类型 token 直连，中间无下划线**——`fupf`（UPF 文件）、`fpsp`（赝势文件，**格式无关，用户选定优先**，不绑定 UPF，未来 psp8 等通用）、`fjson`（json 文件）等。格式 token（psp/upf/json）按注册表/PLAIN_SHORT_WORDS 合规（psp 批18 登记，与 `pp` 赝势概念区分：psp 专指文件路径 token）。**渐进推行**（用户裁决）：**新增/修改的内部路径变量与新代码即用 f 风格**；**用户输入契约键 `pp_path`/`pp_paths` 保留**（向后兼容既有 json/examples/ase/stress 下游，不破坏 MS-01..03 已验收契约）；现有内部名随后续卡逐步统一（可选独立 retrofit 卡）。复数/容器形式（如 `fpsps`）per-card bargain。与 ADR-0024（名不重复路径域语义）协同：f+格式 token 若与模块域重复（如 `adm.io.upf` 内 `fupf`）优先格式无关 `fpsp` 或 per-card 裁决。
- 【已定】**编号双义规避（书写规约）**（用户 2026-12-09 裁决）：`M1–M4` 在本文档体系内有**两个含义**——Stage-M 卡号（RPC codec / SPMD server / client / benchmark）与各卡「变异门」测试编号。书写时必须消歧：**Stage-M 卡号称「Stage-M M1」（或卡号「16a-7-m1」），变异门称「变异门 M1–M4」**，禁裸用 `M1`/`M2`/`M3`/`M4`。同一道理适用于其它可能双义的短编号（如 `T1`–`T6` 既是绑定子卡号又是类型档案号）：首次出现须带限定前缀。

## 4. 代码标准【部分已定】
- 【已定】Free function first（ADR-0009）：领域行为一律 free function；类型仅为 plain data
  记录（公有字段、零领域方法）或 RAII 资源句柄（仅所有权）。能不捆绑就不捆绑。
- 【已定】反过早封装（ADR-0009）：物理量各为独立一等值，禁止 god object（ScfState 被否）；
  SCF 驱动为 free function，各量独立局部、显式传递；ML 注入点即函数参数，签名即契约。
- 【已定】**函数单一职责 + Python 紧凑性**（ADR-0026，用户 2026-12-05）：**一个函数只做一件事**，多职责分解为单职责 free function 组合
  （occupation 接口耦合即职责蔓延反例，ADR-0025 解耦）。**Python 正文 >10 行的函数须拷问职责是否单一**（启发式非硬禁，docstring/注释不计；
  确需长的单职责复杂算法须说明）；**善用 numpy broadcast**（避显式 loop/tiling）、**einsum**（张量收缩紧凑自描述，下标即契约，禁 ng×ng 天然）、
  Python 工具函数（分解复用）；代码应非常紧凑。implementor 卡须要求单一职责+紧凑，编排者验收拷问 >10 行函数；C++ 单一职责同适用但阈值/工具另议。
- 【已定】**Python 文件代码行数上限 500 行 + 包化拆分**（ADR-0028，用户 2026-12-05）：**单个 Python 文件代码部分 ≤500 行**
  （代码部分=非空行、非纯注释行、非 docstring 的物理行；与 ADR-0026 正文口径一致，docstring/注释不计）；lint 机械硬门（BL-lint-python，tokenize/AST 计行）。
  **超限拆分方式：原文件名→文件夹（包）**——`foo.py`→`foo/` 包 + 按职责分项子模块 `foo/<子项>.py`（每子模块单一关注点、代码 ≤500 行，**按职责拆非机械按行数切**），
  **`foo/__init__.py` 重导出/再聚合原 public API**（`from .<子项> import <名>`），保持导入路径与契约**不变**（向后兼容，调用方无感；包化是内部组织重构非 API 变更）。
  适用所有 .py（源/测试/工具，测试按关注点拆包 pytest 发现不变）；**前瞻硬门 + 现存渐进整改**（与职责分解协同：先拆单职责函数〔ADR-0027〕再分布子模块文件）；
  子模块/重导出名遵循 §3 + ADR-0024（名不重复路径域语义）；`__init__.py` 只重导出不承载业务逻辑（ADR-0013/0009）。
- 【已定】**Python 函数 typing 注释**（用户 2026-12-06）：**每个函数形参表 + 返回值加 type 注释**（PEP 484）；`from __future__ import annotations`（已普遍用，惰性求值免运行时开销）；numpy 数组用 `np.ndarray` 或 `numpy.typing.NDArray[np.float64]`（**形状/单位写 docstring 不入 type**，与 §5 物理量命名协调）；可选/联合用 `X | None`（Py3.10+）。**渐进推行**（用户裁决「之后要改」）：**新增/修改函数强制**（implementor 卡须要求新/改函数形参+返回 typing，编排者验收拷问）；现有函数随后续各卡逐步 retrofit（改哪个函数补哪个），可选独立全量 retrofit 卡。lint 强制待 BL-lint-python（现 Python 命名/typing lint pending）。typing 是注释不改行为，逐位回归不受影响。
- 【已定】分布数组不聚合（用户定）：buffer / 索引(T003) / 划分(T005) 三者**完全独立**作 free function
  参数，不建聚合记录；一致性由 setup sizing + debug 校验 free function 保证，不靠捆绑。
- 【已定】可Python化（ADR-0014，横切）：一切容器/接口须可 pybind11 **零拷贝**绑定
  （Buffer→numpy buffer protocol、BufferView→strides、double/complex<double>→float64/complex128）；
  lifetime 用 keep_alive/capsule 防悬垂；计算绑定 gil_scoped_release；语义目录映射 Python 子模块。
- 【已定】类型创建审问协议（ADR-0010，强制门禁）：创建任何 class/struct 前先答 "what is what"——
  ① 对象还是描述？② 可数还是单例？③ 静态还是动态、生命周期多长？④ 携带数据否（几何/索引 vs 物理场）？
  ⑤ 管理内存否（若否无 RAII 行为，若是仅所有权）？⑥ 内存能否连续规整便于发 GPU、迭代是否 view/iterator
  over 连续内存？⑦ 是否一种划分？⑧ 几个量是真构成对象还是仅被一起消费（后者不捆绑）？
  逐类与用户协商命名；implementor 任务卡创建类型前须附本体档案。
- RAII 一切资源；禁止裸 `new`/`delete`；禁止全局可变状态。
- 【已定】**禁裸指针（新代码）**（ADR-0060 D11，用户 2026-12-18 裁决）：观察用**引用**、拥有用**智能指针**，
  禁裸指针参数/局部拥有（"万一有人不小心给 new 一下"）；span 等视图封装的内部实现除外；
  存量非拥有观察指针渐进 retrofit。**Integrator 式资源句柄封装获准**：通讯域等环境上下文不作形参
  来回传（心智负担），以对象存引用（free-function-first 的句柄式例外，用户明确批准）；领域行为仍 free function。
- 错误处理提案：边界处异常 / 内部 `std::expected<T,E>`（GCC 13 可用）；不变量用 assert。
- const 正确性：默认 const，可变性显式声明。
- 【已定】**布尔分支闭合原则**（ADR-0060 D10，用户 2026-12-18 裁决）：分支判断谨慎加入布尔量——
  每多一个布尔，分支空间整整翻倍；优先用**数据存在性/枚举/类型**做单维分派，不用布尔旗标做方法路由
  （反例：`becp_is_input` 旗标×输入数据的组合空间，ADR-0060 D9 整改）。**每一支都必须行为良定义
  （分支闭合）**：不可能/非法组合须显式拒绝或被设计消除，禁留未定义支；验收须查布尔分支闭合。
- 头文件自包含（include-what-you-use）；禁止 `using namespace std;` 出现在头文件。
- 注释只写 WHY（隐藏约束、不变量、反直觉行为）；公共 API 需简短 doc 注释。
- host / device 代码物理分离；kernel 启动必须经统一封装（流、错误检查、launch 配置）。

## 5. 数值约定【待议】
- 内部单位：原子单位（Hartree / Bohr / 电子电荷=1）；换算只发生在 I/O 边界。
- 默认双精度（float64）；混合精度必须立 ADR 并附误差分析。
- 物理内核必须有解析参考测试（如自由电子气、谐振子、氢原子、均匀网格 Poisson）。

## 6. 异构与混合编程【已定】
- 【已定】实施顺序：CPU MPI 优先，GPU 按热点后置（ADR-0012，修订 ADR-0005 sequencing）。〔sequencing 已再修订：MPI 后置 step4（C++ kernels 后）、CUDA step5，「CPU MPI 优先」失效——per ADR-0017:35 与下条增量顺序，2026-12-09〕
- 【已定】增量顺序（ADR-0017，修订 0012 sequencing）：Python-first 流程 → C++ kernels（无营养留
  Python、开放 ML 注入）→ OpenMP/MPI → CUDA → 流程下沉 C++ face〔**2026-12-09 精确化（ADR-0036/0034 增补 + ADR-0039 F-ORCH）：step6「C++ face」语义 = 热点核 binding + 驻留双轨 + 原语暴露供 agent 逐轮编排，非 C++ run 全驱动；run 降级 Python 参考/oracle，产品入口是原语 tool + agent 编排**〕；避免不必要封装/抽象。
- 【已定】自研薄抽象，不引入 Kokkos/SYCL 重框架（ADR-0005）；容器/布局第一天 GPU-friendly
  （连续、G-fastest、pinned-ready、显式驻留），GPU 后置 = 加速非返工。
- 【已定】混合层级：MPI（k 点 / 能带 / 实空间分组）+ OpenMP（主机线程）+ CUDA（设备，后置）。
- 【已定】XC libxc（主机）；FFT FFTW（主机，主路径）/ cuFFT（设备，后置）；host↔device 显式同步。
- 【已定】线代自研薄层 + OpenBLAS/LAPACK（主路径）/ cuBLAS/cuSOLVER（后置）（ADR-0007）。
- 【已定】HPC 设计原则（用户提醒）：学习 legacy 可取 HPC 设计（内存连续、布局、plan 复用、批量）；
  但 **kernel launch overhead 是性能大头** → 前期设计融合/批量/减少 launch（fusion-friendly 接口〔**F-MIX（ADR-0038 增补，2026-12-09）：数值 fusion 须经用户批，禁未经允许；非热点数值留 Python 编排层，C++ 只热点核 + RAII 内存。GPU kernel fusion 届时须批（cpu-gpu-coordination:31 同）；ADR-0019:26/58 已把 fusion 降为独立实验**〕、
  连续布局），后期 profiling 优化（"一半前期设计、一半后期高性能"）。
- 显存预算：8 GB 上限，容器设计须支持分块与流式处理；禁止无界缓存。

## 7. 测试与验收【部分已定】
- 【已定】测试栈（用户定）：C++ **GoogleTest**；Python **pytest + 科学计算常用插件**（xdist 并行、
  cov、benchmark 等）；Python 环境用 **module 里的 micromamba** 管理（pybind11/numpy/pytest/xdist…）。
  Python 侧调试/测试经 pybind11 模块（ADR-0014）。
- 每个任务卡交付必须附测试；构建 + 全部测试通过是验收前提。
- 回归：关键物理量存 golden 参考值（含容差与来源说明）。
- 编排者验收清单：契约符合 / 规范符合 / 测试充分 / 无越界（未触碰隔壁仓库、未引入未批准依赖）。
- 【已定，2026-12-14 实测事故立规，用户裁决入规范】**测试执行纪律**：
  1. **重门全局串行**：全量 pytest / runner gate / 计时对照等重测试门，编排者与子代理、
     子代理与子代理之间**不得同时跑**。派重门前先查 `ps`/`uptime`，有重门在跑则等其结束。
     （事故：两门并发 load 42/12 核，裸 pytest 全量进程被挤兑消失。）
  2. **Python 门与 C++ 门分 shell**：Python 测试 shell 禁带 C++ 运行库导出
     （LD_LIBRARY_PATH 旧前缀 / OPAL_PREFIX）——同 shell 致 pytest 挂死×2 实测。
  3. **负载判读**：OpenBLAS 线程自旋等待虚增 load（-n4 worker×12 BLAS 线程 load≈38 而真实
     CPU≈11 核）；判断超订看真实 CPU 占用与推进（CPU 时间采样），不单看 load。
  4. **线程数与并行口径**（2026-12-14 用户裁决：保留 xdist 并行 + 线程配额 fail-fast）：
     **不全局 export** 线程数环境变量（会改 BLAS 归约序，钉 1 线程实测打红逐位 golden，见
     `tests/python/conftest.py` 注记）；**并行阶段由 runner（`tools/run_python_tests.sh`）按次
     注入**三键 `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` = 每 worker
     线程数（`ADM_TEST_WORKER_THREADS`，默认 1）；配额 `W × T ≤ ADM_THREAD_BUDGET`（缺省
     nproc=12），超限 **fail-fast**（runner 启动 pytest 前 exit 2；直接 `pytest -n` 受
     `tests/python/conftest.py` 的 `pytest_configure` guard 拦截）。`fast` / `gate` 阶段 1 用
     xdist 并行（默认 fast 12 / gate 4 workers）；**串行 / bitwise / subprocess 目录不注入
     线程 env**，**逐位 golden 必须串行且不钉线程数**；MPI / bitwise / 子进程测试组串行沿
     `tools/run_python_tests.sh` 既有分组，禁擅自改。`ADM_THREAD_STRICT` 默认 1（显式线程 env
     超预算抛 `ValueError`，可设 0 关）。
  5. **format 门以退出码 / `grep -c 'error:'` 计数为准**（`--Werror` 输出 error: 行，
     配 warning 计数=假绿，25c-1 事故）；子代理长门须前台长超时跑完再回传，禁以「等后台通知」
     结束回合（多卡 turn 耗尽教训）。

## 8. 仓库管理【已定，ADR-0045，用户 2026-12-11 裁决】
- `main` 受 GitHub branch protection 保护；一切改动走短生命周期 `feat/*` / `fix/*` 分支 →
  push 分支 → PR → CI 检查绿 → merge；Conventional Commits。直推 main 退休
  （ADR-0044 D2 历史重写强更为已执行完毕的一次性例外）。
- 发布 tag 在 merge 后的 main commit 上打/平移并 push tag。
- ADR 门禁：架构变更必须先有被接受的 ADR。
- 任务卡与验收记录写于 `.qoder/docs/tasks/`（本地私有，不入 git，`.qoder/` 已被 `.gitignore`
  整体忽略，见 ADR-0044），保证可追溯。
- 【已定】依赖获取：apt 国内镜像（aliyun/TUNA/USTC）+ TUNA nvidia-cuda 镜像 WSL-Ubuntu
  仓库（ADR-0006）；未打包依赖须 vendored + 锁版本 + 校验和 + ADR 批准；禁止直连国外源。

## 9. 文档
- ADR：一事一议，编号递增，状态（proposed / accepted / superseded）。
- 本文件是规范唯一来源；与 ADR 冲突时以最新 accepted ADR 为准，并回写本文件。
