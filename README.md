# agentic-dft-mcp（`adm`）

> Bringing intelligence into DFT engine.

[![version](https://img.shields.io/github/v/tag/kirk0830/agentic-dft-mcp?label=version&sort=semver)](https://github.com/kirk0830/agentic-dft-mcp/tags)
[![CI](https://github.com/kirk0830/agentic-dft-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/kirk0830/agentic-dft-mcp/actions/workflows/ci.yml)

**中文 | [English](README.en.md)**

我们都在想，AI-coding 时代的到来，对计算化学与凝聚态物理领域的工具开发，究竟意味着什么。

三四十年前到现在，一款计算化学软件的诞生，需要一代又一代同时懂量子化学、懂凝聚态物理、懂应用
数学、也懂软件工程的学者与工程师，前仆后继地把公式一行一行变成可运行的代码。而如今，那些曾埋在
每个人脑中的、可贵的知识，是否已经不再重要？AI 解放了人类劳动力的同时，是否也一并消解了一切与
coding 相关的意义？带着这样的疑问，我们一次又一次地追问：未来到底要到什么地方去。

但大浪淘沙，fftw、blas、scalapack 这些数学库，没有人会觉得它们在 AI 时代失去了价值——它们只是
换了一种样子继续存在：成为更上一层的事物脚下的地面。这也正是 AI／智能体与 skill／harness 之间的
关系给我们的启发：两者在发展上相互辅助，又相互竞争；越来越强的 AI，催生出抽象层级越来越高的
skill 与 harness，而更高层的抽象又反过来喂养更强的 AI。这种持续共同进化的形态，说不定就是未来
真正有意义的存在形态中的一种。

凭着这种思想，我们做了一件很小、但方向很明确的事：**放开 DFT 软件内部的流程调度**。不再让一个
写死的循环独自决定每一步该做什么，而是通过上下文注入——让每一次计算的回传都自带物理语义、单位、
溯源与"下一步能做什么"的可供性——把更多的自由度交给 AI，让它在更深入的地方进一步使用自己的
coding 能力，让 DFT 这台机器拥有更智能的调度。agentic-dft-mcp 的项目，由此拉开序幕。

> 我们所有人都会在AI时代重新找到自己的价值，那份价值不在现在，而在不断进化的未来。
> 这一次，将智能带给DFT，让DFT引擎开始进化起来。

## 1. 名字：adm，也就是 Adam

`adm` 是 **a**gentic-**d**ft-**m**cp 的三个首字母；它读起来又像 **Adam——第一个人类**。

这个双关不是毫无意义的装饰。agentic DFT 是让 DFT 的**运行过程本身**真正 intelligent 的第一次尝试：
不是给既有的 DFT 软件加一层 AI 外壳（外壳里仍是那个写死的循环），而是让智能体成为 DFT 引擎本身
（**agent-as-dft-engine**）。「第一个人类」讲的是诞生叙事——从「程序即引擎」到「agent 即引擎」，
DFT 的运行过程第一次有了一个真正懂物理的编排者。浪漫一点说：每一次 SCF 收敛，都可以是一次由
智能体即兴编织的演奏。

- 仓库名／产品名：`agentic-dft-mcp`（console script 同名，仓库名不变）
- Python 包名：`adm`（`import adm`；C++ 侧 `adm._core`、`adm_kernel`、`adm_compute_server`）
- MCP server 自报身份：`adm-scf`（版本 `0.1.0`）

## 2. agent 即 DFT 引擎

v0.1.0 的 server 只暴露**原语（primitive）**，不提供"一键跑完整个 SCF"的黑盒——`run` 在
本仓库里只是冻结的参考实现（oracle），不是产品入口。SCF 被拆成对角化、密度、势、占据、混合、
收敛判定等一步一 tool，agent 凭自身的计算化学知识，一轮一轮亲自把它们串起来。

原语之所以能被 agent 编排，靠的是每条回传都**自描述**：

| 要素 | 内容 |
|---|---|
| 物理语义 | `quantity` / `symbol` / `physical_description`（参考系、自旋通道、k 点、归一化约定） |
| 格式 | `format.dtype/shape/layout/normalization` + `units` |
| 上下文溯源 | `context.session_id/backend/scf_step/kpoint` + `provenance.tool/inputs` |
| 可供性 | `affordances[]`：这份数据下一步**合法的物理操作**（tool 名 + 物理理由） |
| 句柄 | `handles{}`：大数组只回 `buf://session/<id>/<field>`，agent 把句柄当参数传回 |

小数组（元素数 ≤ 4096，如本征值／占据／力／小矩阵）直接内联；几万个数的场绝不走 JSON。失败不是
异常，而是**同构**的 metadata（`error.code` + `affordances`），agent 不必为查错写另一条分支。
超大数组另有**零盘 bulk 通道**：`inspect_field(transport="shm")` 回 `transport` 描述符，用
`adm.bulk_transport.attach_export` 在自己的进程里零拷贝映射（`/dev/shm`，owner-only）；写回用
`push_field` 收 `{"shm": 段名}` 或 `{"socket": true}`（unix socket 退路，一次性 token）。shm 放不
下或不可用时按尺寸预算自动退 socket，两者皆不可用则显式 `error.code`——阈值 4096 与工具面都不变。

**分工是清楚的**：物理护栏（守恒、收敛判据、显存／内存预算、单位约定）由 kernel 强制，agent 不能
即兴改物理；而**编排自由度**完全在 agent 手里——先后顺序、要不要重取视图、用哪条路径、什么时候
插入一次诊断，都不再由程序替它决定。

### 一个具体的例子：mixing 不再写死

传统 DFT 软件把混合方案写死在代码里（Pulay 就是这个，历史深度就是这个，阻尼系数就是这个）。
在这里，`mix_rho` 是一个原语，混合策略是 agent 的**选择**：它读到 `calc_drho` /
`check_rho_e_conv` 回传的收敛诊断（残差范数、是否震荡、是否单调），就可以这一代切线性混合求稳、
下一代切 Pulay 加速、调历史深度、调整阻尼，乃至组合出更复杂的策略，甚至回头重取一次密度视图再
决定。smearing、k 点采样、暖启动（`solve_warm` 的沿用判据）同理：路都在，怎么走由懂物理的那一方
决定。

这就是「无限可能」具体的样子。

## 3. 安装与配置

### 3.1 前置：三套 micromamba 环境与 C++ 依赖伪根

本机既有布局（环境名是历史遗留，包名已是 `adm`）：

| 环境 | Python | 用途 | 关键包 |
|---|---|---|---|
| `abk-gpu` | 3.12 | MCP server / e2e / GPU 轨 | `numpy`、`mcp`、`pydantic`、`msgpack`、`cupy` |
| `abk-py` | 3.15 | 纯 Python 数值测试 | `numpy`、`msgpack` |
| `abk-mpi` | — | MPI 轨运行环境 | `openmpi`、`msgpack` |

C++ 侧运行时依赖（FFTW / OpenBLAS / LAPACK / OpenMPI / libxc / msgpack-cxx / GoogleTest）装在
conda env `$HOME/data/micromamba/envs/adm-deps`（`ADM_DEPS_ROOT` 默认指向它）。构建工具
（cmake/ninja/clang-format/clang-tidy）由独立构建工具前缀 `$HOME/soft/abk-deps/usr` 提供，非运行时依赖。
Python 依赖只用国内镜像（TUNA `https://pypi.tuna.tsinghua.edu.cn/simple`）。

### 3.2 构建 C++ 绑定（先构建，再装包）

```bash
cd /home/huangyike/devel/agentic-dft-mcp
P=$HOME/data/micromamba/envs/adm-deps
export PATH=$HOME/soft/abk-deps/usr/bin:$PATH   # 构建工具前缀（cmake/ninja），非运行时依赖
export LD_LIBRARY_PATH=$P/lib:$LD_LIBRARY_PATH
export CMAKE_PREFIX_PATH=$P
# pybind11 与 Python 解释器来自 abk-py 环境（或同等方式让 CMAKE 找到它们）
export CONDA_PREFIX=$HOME/data/micromamba/envs/abk-py

cmake -S . -B build-py -DADM_HAS_MPI=OFF -DADM_BUILD_PYTHON=ON -G Ninja
cmake --build build-py          # 产物：python/adm/_core.cpython-<abi>-<platform>.so
```

扩展是**可选加速面**：未构建时纯 Python 子模块（`adm.io` / `adm.mcp` / `adm.scf` 的 numpy 参考
路径）照常可导入，只有访问 `adm.core/geometry/parallel/pw` 才报 `ImportError`。

### 3.3 装包（editable，TUNA）

```bash
~/data/micromamba/envs/abk-gpu/bin/python -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple -e '.[mcp,rpc]'
# 得到控制台脚本：~/data/micromamba/envs/abk-gpu/bin/agentic-dft-mcp
```

`numpy` 是硬依赖（Python 编排 + numpy 参考核）；`mcp`/`pydantic` 走 `[mcp]` extra、`msgpack` 走
`[rpc]` extra。本机 `abk-gpu` 已装好这些包，不带 extra 的 `-e .` 同样可用。

### 3.4 三种计算 backend

`init_session(backend=...)` 选轨；**一个 server 进程可以同时服务三轨会话**（不分裂多 server）。

- **threads（缺省，单进程多线程）**：`init_session(backend="threads", n_threads=N)`，除源码树运行时
  的 `PYTHONPATH` 外无需额外环境变量。
- **mpi（纯 socket client ↔ C++ SPMD 计算子进程）**：client 侧**零 MPI**，server 自己
  `mpirun -n P adm_compute_server`，Python 侧只发 RPC。先构建服务端：

  ```bash
  P=$HOME/data/micromamba/envs/adm-deps
  export PATH=$HOME/soft/abk-deps/usr/bin:$PATH   # 构建工具前缀（cmake/ninja），非运行时依赖
  export LD_LIBRARY_PATH=$P/lib:$LD_LIBRARY_PATH
  export OPAL_PREFIX=$P
  export CMAKE_PREFIX_PATH=$P
  cmake -S . -B build-server -G Ninja -DADM_HAS_MPI=ON -DADM_BUILD_SERVER=ON
  cmake --build build-server      # 产物：build-server/server/adm_compute_server
  ```

  二进制位置可用 `ADM_SERVER_BIN` 覆盖，缺省 rank 数可用 `ADM_MPI_RANKS` 设置。缺 `msgpack`／二进制／
  `mpirun` 时 mpi 轨**显式不可用**（报错 metadata 指路），不静默降级。
- **gpu（cupy 驻留，cuSOLVER 走 pip 安装的 CUDA 轮子）**：

  ```bash
  NV=~/data/micromamba/envs/abk-gpu/lib/python3.12/site-packages/nvidia
  export CUDA_PATH=~/data/cuda12-pyroot
  export LD_LIBRARY_PATH=$NV/cusolver/lib:$NV/cusparse/lib:$NV/curand/lib:$NV/cublas/lib:$CUDA_PATH/lib64:$LD_LIBRARY_PATH
  ```

  驻留量见 `session_status` 的 `diagnostics.residency_bytes`（8 GB 显存，分块／分组是 agent 的责任）。
  C libxc 位置可用 `ADM_LIBXC_PATH` 显式指定。

三轨**同一份 Python 编排、同一组原语名与签名**（跨轨换 backend 不需要改编排）。

### 3.5 起 server，让 agent 连上

MCP 客户端里只需要一条 `command`（stdio，无端口、client 零 MPI）：

```json
{
  "mcpServers": {
    "adm-scf": {
      "command": "/home/huangyike/data/micromamba/envs/abk-gpu/bin/agentic-dft-mcp",
      "args": []
    }
  }
}
```

不装包也可以直接跑源码树（等价入口）：

```bash
cd /home/huangyike/devel/agentic-dft-mcp
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m adm.mcp          # 缺省 stdio
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m adm.mcp stdio    # 显式 transport
```

### 3.6 tool 面（71 个）

| 族 | 数量 | tool |
|---|---|---|
| session 管理与分配（core 组） | 14 | `init_session` `list_sessions` `session_status` `setup` `clean` `close` `allocate_eigensolve` `allocate_kb` `allocate_rho` `allocate_potential` `allocate_forces` `allocate_stress` `execute_sequence` `allocate_boxes` |
| 算符表达式（会话状态） | 1 | `edit_operator_expression`（`op=add/remove/reset`；只加号、惰性：下一次 `hpsi` 才求值；`reset` 回默认表达式才逐位）。`kind="custom"` 带契约声明接入 agent 自写算符：**代码永不进 server**，两轮 `hpsi`（第一次导出操作数并回 `awaiting_custom_contribution`，agent 在自己进程算好贡献后经 `custom_contribution=` 提交）；契约加 `structure="g_diagonal"` + `table` 则声明**结构快路径**（`table(G)·ψ` 由 server 侧单轮执行，无 awaiting、无 client 往返） |
| admmod 持久化 | 3 | `save_mod` `load_mod` `list_mods` |
| setup 备料（无会话） | 6 | `read_upf` `make_mp_kmesh` `generate_gbas_k` `estimate_nbands` `calc_vnn` `calc_symmetry_ops` |
| 热点核 | 21 | `eigensolve` `hpsi` `rayleigh_ritz` `accept_wfc` `rho_from_wfc` `potential_grid` `grid_to_g` `g_to_grid` `forces` `calc_stress` `pwproj` `integrate_boxes` `interpolate_grid` `spectral_sum` `build_spherical_grid` `upload_wave_to_boxes` `accumulate_boxes_to_grid` `box_fft_to_g` `box_fft_g_to_boxes` `spread_g_to_boxes` `gather_boxes_to_g` |
| 非热点数值 | 15 | `calc_occupation` `accumulate_rho` `calc_energy` `calc_drho` `check_rho_e_conv` `mix_rho` `init_wfc` `solve_warm` `init_rho_from_atomic` `init_kbproj_vloc_core_tables` `init_pwproj_tables` `init_gplusk_ekin_kb` `calc_vh_vloc_vxc` `set_positions_charges` `symmetrize_rho_g` |
| 数据平面 | 2 | `inspect_field` `push_field`（30 个视图 + 20 个写入口折叠于此，字段名参数化） |
| 性能理智 | 3 | `performance_report`（逐原语/逐算符项的调用数与耗时、transport 字节/通道分布、自定义项两轮耗时拆分、热项排名与矫正建议；只读，`reset` 只清计量）`gantt_tool`（只读汇总驻留会话跨步生命周期甘特，返回事件+SVG/HTML 路径）`flamegraph_tool`（spawn 有界子进程 py-spy 采样代表性 SCF，返回 SVG/raw 路径+热点 JSON） |
| skill / 验证 | 3 | `run_to_convergence`（可选封装，包装 `reference_scf`）`validate_forces_fd` `validate_stress_fd` |
| 始终可见（无组） | 3 | `submit_feedback` `select_stage` `list_tools_paged`（另加导航 tool `select_tool_group`，共 72 个可见名） |

**不暴露**：`run`（冻结 oracle，非产品入口）、`fill_forces_staging`（组合内部化）、
21 个标量属性（并入 `session_status`）。tool description 由原语 docstring +
可供性理由**生成**（单一来源）。

**性能理智面**（性能真值 oracle，先测再改）：每个 tool 回传都带 `cost.wall_ms`（GPU 轨另带
CUDA event 实测的 `device_ms`），`performance_report` 把这些计量机械汇总成「哪一步贵、贵在哪」
——agent 读数字决定矫正动作（声明结构快路径 / 固化热原语 / 批处理 transport），不靠提示词自觉。

## 4. 这是早期版本

**已覆盖**（PW-KS-DFT 的 SCF 闭环）：`nspin ∈ {1,2}`（共线自旋）/ LDA-PZ 与 PBE / 模守恒赝势
（NCPP，含 NLCC 的 XC 输入）/ **任意物种数** / ir-k 折叠尚未接入（倒空间密度对称化经
`symmetrize_rho_g` 可选）；单位一律 Bohr 与 Hartree（能量 Hartree、
力 Hartree/Bohr、应力 Hartree/Bohr³）。

**v0.1.0 发布门实测**（2026-12-10，`abk-gpu` + `abk-py`）：

| 门 | 结果 |
|---|---|
| agent 式逐轮原语 SCF（Si 金刚石 Γ-only）对 `reference_scf` | 能量/自由能/熵/力/本征值/占据/逐代轨迹 1e-8 内一致 |
| skill 路径 `run_to_convergence` 同构型 | 同一收敛量（迭代数相同） |
| threads / gpu / mpi 三轨 | 各跑一遍同一构型；mpi 轨经 MCP 真跑，能量对 threads 参考环 1e-8 |
| `calc_stress` 经 MCP 对 FD harness | 对角分量与全 SCF 能量应变导数差 ~4e-9 Hartree/Bohr³（容差 1e-3） |
| `pip install -e .` + 入口 stdio 握手 | `tools/list` 49 个名字与注册表逐字相同，`server_info = adm-scf/0.1.0` |

**应力完整性实测**（wave-7，2026-12-11）：解析应力覆盖**多物种 × 共线自旋 × GGA**，经 MCP 三轨
（threads/GPU/MPI）收官矩阵——对 Python 参考腿 15/15 ≤1e-12；对全 SCF 应变有限差分腿：
多物种 LDA 9.0e-5 / 自旋 LDA 1.2e-10 / GGA 3.1e-7 / 自旋 GGA 3.1e-7 Hartree/Bohr³（容差 1e-3）。
多物种×GGA 的 FD 对照格受限于单份 PBE 赝势数据而缺格注明（状态级两物种表示已覆盖正交性）。

**之后的版本**：代码结构整理（本仓库仍在从零重写的早期阶段，接口先于实现收口）、高性能工程
（GPU k 点 stream 并行、profiling 驱动的优化、worker 硬崩溃语义）、erf 平滑截断、ir-k 折叠
（对称化后的密度/力约化）。

完整的变更记录以 [`CHANGELOG.md`](CHANGELOG.md) 为准；本文只承诺已经跑通的东西。

## 5. 致谢

adm v0.1.0 完全由 Qoder 开源支持项目支持完成。

v0.1.2 由 Paratera（并行科技）与 CCF（中国计算机学会）共同支持。

## 6. 文档地图

| 主题 | 文件 |
|---|---|
| 变更记录 | [`CHANGELOG.md`](CHANGELOG.md) |
| 开发规范 | [`RULES.md`](RULES.md)、[`AGENTS.md`](AGENTS.md) |
| 原子中心算子的掩码范围分离实现指南 | [`docs/range-separated-operators.md`](docs/range-separated-operators.md) |
| PW 跨离子步热启动与外推编排指南（固定晶胞） | [`docs/pw-ion-step-warm-start.md`](docs/pw-ion-step-warm-start.md) |
