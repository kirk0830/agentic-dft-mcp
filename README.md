# agentic-dft-mcp（`adm`，v0.1.0）

**中文 | [English](docs/README.en.md)**

我们都在想，AI-coding 时代的到来，对计算化学与凝聚态物理领域的工具开发，究竟意味着什么。

三四十年前到现在，一款计算化学软件的诞生，需要一代又一代同时懂量子化学、懂凝聚态物理、懂应用
数学、也懂软件工程的学者与工程师，前仆后继地把公式一行一行变成可运行的代码。而如今，那些曾埋在
每个人脑中的、可贵的知识，是否已经不再重要？AI 解放了人类劳动力的同时，是否也一并消解了一切与
coding 相关的意义？带着这样的疑问，我们一次又一次地追问：未来到底要到什么地方去。

但大浪淘沙，fftw、blas、scalapack 这些数学库，没有人会觉得它们在 AI 时代失去了价值——它们只是
换了一种样子继续存在：成为更上一层的东西脚下的地面。这也正是 AI／智能体与 skill／harness 之间的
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

这个双关不是装饰。agentic DFT 是让 DFT 的**运行过程本身**真正 intelligent 的第一次尝试：
不是给既有的 DFT 软件加一层 AI 外壳（外壳里仍是那个写死的循环），而是让智能体成为 DFT 引擎本身
（**agent-as-dft-engine**）。「第一个人类」讲的是诞生叙事——从「程序即引擎」到「agent 即引擎」，
DFT 的运行过程第一次有了一个真正懂物理的编排者。浪漫一点说：每一次 SCF 收敛，都可以是一次由
智能体即兴编织的演奏。

- 仓库名／产品名：`agentic-dft-mcp`（console script 同名，仓库名不变）
- Python 包名：`adm`（`import adm`；C++ 侧 `adm._core`、`adm_kernel`、`adm_compute_server`）
- MCP server 自报身份：`adm-scf`（版本 `0.1.0`）

## 2. agent 即 DFT 引擎

v0.1.0 的 server 只暴露**原语（primitive）**，不提供"一键跑完整个 SCF"的黑盒——`run_scf` 在
本仓库里只是冻结的参考实现（oracle），不是产品入口。SCF 被拆成对角化、密度、势、占据、混合、
收敛判定等一步一 tool，agent 凭自身的计算化学知识，一轮一轮亲自把它们串起来。

原语之所以能被 agent 编排，靠的是每条回传都**自描述**（schema 见
[`docs/design/mcp-metadata-schema.md`](docs/design/mcp-metadata-schema.md)）：

| 要素 | 内容 |
|---|---|
| 物理语义 | `quantity` / `symbol` / `physical_description`（参考系、自旋通道、k 点、归一化约定） |
| 格式 | `format.dtype/shape/layout/normalization` + `units` |
| 上下文溯源 | `context.session_id/backend/scf_step/kpoint` + `provenance.tool/inputs` |
| 可供性 | `affordances[]`：这份数据下一步**合法的物理操作**（tool 名 + 物理理由） |
| 句柄 | `handles{}`：大数组只回 `buf://session/<id>/<field>`，agent 把句柄当参数传回 |

小数组（元素数 ≤ 4096，如本征值／占据／力／小矩阵）直接内联；几万个数的场绝不走 JSON。失败不是
异常，而是**同构**的 metadata（`error.code` + `affordances`），agent 不必为查错写另一条分支。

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

这就是「无限可能」具体的样子：不是多一个开关，而是把调度的笔交给 agent。当然，v0.1.0 只给了这支
笔和这张纸——纸上的每一幅画，都还在后面。

## 3. 安装与配置

### 3.1 前置：三套 micromamba 环境与 C++ 依赖伪根

本机既有布局（环境名是历史遗留，包名已是 `adm`）：

| 环境 | Python | 用途 | 关键包 |
|---|---|---|---|
| `abk-gpu` | 3.12 | MCP server / e2e / GPU 轨 | `numpy`、`mcp`、`pydantic`、`msgpack`、`cupy` |
| `abk-py` | 3.15 | 纯 Python 数值测试 | `numpy`、`msgpack` |
| `abk-mpi` | — | MPI 轨运行环境 | `openmpi`、`msgpack` |

C++ 侧依赖（FFTW / OpenBLAS / LAPACK / OpenMPI / libxc / msgpack-cxx / GoogleTest）装在伪根
`$HOME/soft/abk-deps/usr`（`ADM_DEPS_ROOT` 默认指向 `$HOME/soft/abk-deps`；目录名同样历史遗留）。
Python 依赖只用国内镜像（TUNA `https://pypi.tuna.tsinghua.edu.cn/simple`）。

### 3.2 构建 C++ 绑定（先构建，再装包）

```bash
cd /home/huangyike/deepmodeling/agentic-dft-mcp
P=$HOME/soft/abk-deps/usr
export PATH=$P/bin:$PATH
export LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread:$LD_LIBRARY_PATH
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
  P=$HOME/soft/abk-deps/usr
  export PATH=$P/bin:$PATH
  export LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread:$LD_LIBRARY_PATH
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
cd /home/huangyike/deepmodeling/agentic-dft-mcp
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m adm.mcp          # 缺省 stdio
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m adm.mcp stdio    # 显式 transport
```

agent 侧怎么编排（tool 名映射、逐轮序列、affordances 用法、句柄何时必须重取）见
[`docs/design/agent-scf-orchestration.md`](docs/design/agent-scf-orchestration.md) §9。

### 3.6 tool 面（45 个，v0.1.0）

完整清单、命名与裁决依据：`docs/design/mcp-metadata-schema.md` §7（ADR-0042 D1/D2）。

| 族 | 数量 | tool |
|---|---|---|
| session 管理与分配 | 12 | `init_session` `list_sessions` `session_status` `setup` `clean` `close` `allocate_eigensolve` `allocate_kb` `allocate_rho` `allocate_potential` `allocate_forces` `allocate_stress` |
| setup 备料（无会话） | 5 | `read_upf` `make_mp_kmesh` `generate_gbas_k` `estimate_nbands` `calc_vnn` |
| 热点核 | 10 | `eigensolve` `hpsi` `rayleigh_ritz` `accept_wfc` `rho_from_wfc` `potential_grid` `grid_to_g` `g_to_grid` `forces` `calc_stress` |
| 非热点数值 | 13 | `calc_occupation` `accumulate_rho` `calc_energy` `calc_drho` `check_rho_e_conv` `mix_rho` `init_wfc` `solve_warm` `init_rho_from_atomic` `init_kbproj_vloc_core_tables` `init_gplusk_ekin_kb` `calc_vh_vloc_vxc` `set_positions_charges` |
| 数据平面 | 2 | `inspect_field` `push_field`（30 个视图 + 19 个写入口折叠于此，字段名参数化） |
| skill / 验证 | 3 | `run_scf_to_convergence`（可选封装，包装 `reference_scf`）`validate_forces_fd` `validate_stress_fd` |

**不暴露**：`run_scf`（冻结 oracle，非产品入口）、`fill_forces_staging`（组合内部化）、
`symmetrize`（后置）、21 个标量属性（并入 `session_status`）。tool description 由原语 docstring +
可供性理由**生成**（单一来源）。

## 4. 这是早期版本：v0.1.0

v0.1.0 是故事的**第一章**，不是全书的目录。诚实地讲清楚它的边界：

**已覆盖**（PW-KS-DFT 的 SCF 闭环）：`nspin=1` 闭壳层 / LDA-PZ / 模守恒赝势（NCPP，含 NLCC 的 XC
输入）/ 无对称约化；单位一律 Bohr 与 Hartree（能量 Hartree、力 Hartree/Bohr、应力 Hartree/Bohr³）；
解析应力为**单物种**假设，容差 1e-3 Hartree/Bohr³（硬截断 G 球壳层跳变所致，erf 平滑截断留待后续）。

**v0.1.0 发布门实测**（2026-12-10，`abk-gpu` + `abk-py`）：

| 门 | 结果 |
|---|---|
| agent 式逐轮原语 SCF（Si 金刚石 Γ-only）对 `reference_scf` | 能量/自由能/熵/力/本征值/占据/逐代轨迹 1e-8 内一致 |
| skill 路径 `run_scf_to_convergence` 同构型 | 同一收敛量（迭代数相同） |
| threads / gpu / mpi 三轨 | 各跑一遍同一构型；mpi 轨经 MCP 真跑，能量对 threads 参考环 1e-8 |
| `calc_stress` 经 MCP 对 FD harness | 对角分量与全 SCF 能量应变导数差 ~4e-9 Hartree/Bohr³（容差 1e-3） |
| `pip install -e .` + 入口 stdio 握手 | `tools/list` 45 个名字与注册表逐字相同，`server_info = adm-scf/0.1.0` |

**之后的版本会来的**：代码结构整理（本仓库仍在从零重写的早期阶段，接口先于实现收口）、高性能工程
（GPU k 点 stream 并行、profiling 驱动的优化、worker 硬崩溃语义）、erf 平滑截断、对称化
（`symmetrize_rho_g`）、多物种／自旋／GGA 的应力覆盖。其中"把多步合成一个内核"（fusion）是**永久
反目标**：原语必须保持可被 agent 看见与编排。

完整的 follow-up 清单与进度以 [`docs/dashboard.json`](docs/dashboard.json) 与
[`CHANGELOG.md`](CHANGELOG.md) 为准；本文只承诺已经跑通的东西。

## 5. 致谢

**adm v0.1.0 完全由 Qoder 开源支持项目支持完成。** 从第一行 kernel 到 45 个原语的 MCP 接线，
从三 backend 的跑通到发布门的一遍遍复证，这条路是在它的支持下走完的。一个愿为"让引擎开始进化"
这类尚无定论的事情下注的项目，值得被认真道一声谢。

## 6. 文档地图

| 主题 | 文件 |
|---|---|
| 断点续做与工作流（新会话入口） | [`docs/GUIDE.md`](docs/GUIDE.md) |
| 北极星：agent-as-DFT-engine 的产品定位与理念 | [`docs/adr/0021-northstar-agentic-dft-mcp.md`](docs/adr/0021-northstar-agentic-dft-mcp.md) |
| MCP tool 层设计（tool 面/命名/backend/v0.1.0 范围） | [`docs/adr/0042-mcp-tool-layer-design.md`](docs/adr/0042-mcp-tool-layer-design.md) |
| 独立身份：`adm` 之名、README 理念、CI | [`docs/adr/0043-adm-rename-readme-ci.md`](docs/adr/0043-adm-rename-readme-ci.md) |
| metadata schema 与 tool 面清单（§7） | [`docs/design/mcp-metadata-schema.md`](docs/design/mcp-metadata-schema.md) |
| agent 编排指南（逐轮序列 / 经 MCP 调用 / 物理护栏，§9） | [`docs/design/agent-scf-orchestration.md`](docs/design/agent-scf-orchestration.md) |
| 环境（镜像/依赖/绑定/server/msgpack） | `docs/env/`（`02-packages.md` §6 是 Python 依赖总账） |
| 进度看板与变更记录 | [`docs/dashboard.json`](docs/dashboard.json)、[`CHANGELOG.md`](CHANGELOG.md) |
| 开发规范 | [`RULES.md`](RULES.md)、[`AGENTS.md`](AGENTS.md) |
