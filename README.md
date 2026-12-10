# agentic-dft-mcp（包名 `abk`，v0.1.0）

周期性 DFT 内核 + **MCP 原语服务器**：把自洽场（SCF）的每一步计算作为独立 tool 暴露给 AI agent，
由 agent **一轮一轮亲自编排**（agent 即引擎），而不是调一个黑盒 `run_scf`。

- 内核：C++20 热点核（FFT / 平面波 / 线代 / 势 / 力 / 应力）+ pybind11 共享内存绑定（零拷贝驻留）。
- 数值面：Python 编排 + numpy 参考实现（非热点步骤留在 Python，**禁 fusion**）。
- product 入口只有一个：`agentic-dft-mcp`（stdio transport），45 个 SCF 原语 tool。
- 物理范围（v0.1.0）：`nspin=1`（闭壳层）/ LDA-PZ / 模守恒赝势（NCPP，含 NLCC 的 XC 输入）/
  无对称约化；单位一律 **Bohr / Hartree**（能量 Hartree、力 Hartree/Bohr、应力 Hartree/Bohr³）。

## 1. 为什么是"原语 + 自描述 metadata + 句柄"

一条 `tools/call` 的返回值就是一份**自包含**的 metadata（schema：
`docs/design/mcp-metadata-schema.md`）：

| 要素 | 内容 |
|---|---|
| 物理语义 | `quantity` / `symbol` / `physical_description`（参考系、自旋通道、k 点、归一化约定） |
| 格式 | `format.dtype/shape/layout/normalization` + `units` |
| 上下文溯源 | `context.session_id/backend/scf_step/kpoint` + `provenance.tool/inputs` |
| 可供性 | `affordances[]`：这份数据下一步**合法的物理操作**（tool 名 + 物理理由） |
| 句柄 | `handles{}`：大数组只回 `buf://session/<id>/<field>`，agent 把句柄当参数传回 |

小数组（元素数 ≤ 4096，如本征值/占据/力/小矩阵）直接内联在 `data` 里；几万个数的场**绝不**走
JSON。失败不是异常，而是同构 metadata（`error.code` + `affordances`），agent 不必为查错写另一条分支。

## 2. 快速开始

### 2.1 环境

两个 micromamba 环境（本机既有布局）：

| 环境 | Python | 用途 | 关键包 |
|---|---|---|---|
| `abk-gpu` | 3.12 | **MCP server / e2e / GPU 轨** | `numpy`、`mcp`、`pydantic`、`msgpack`、`cupy` |
| `abk-py` | 3.15 | 纯 Python 数值测试 | `numpy`、`msgpack` |

依赖来源只用国内镜像（TUNA `https://pypi.tuna.tsinghua.edu.cn/simple`）；C++ 侧依赖（FFTW / OpenBLAS /
LAPACK / OpenMPI / libxc / msgpack-cxx / GoogleTest）装在伪根 `$HOME/soft/abk-deps/usr`
（`docs/env/02-packages.md`、`04-modulefile.md`、`07-msgpack.md`、`08-server-build.md`）。

### 2.2 构建 C++ 绑定（先构建，再装包）

```bash
cd /home/huangyike/deepmodeling/agentic-dft-mcp
cmake -S . -B build-py -DABK_HAS_MPI=OFF -DABK_BUILD_PYTHON=ON -G Ninja
cmake --build build-py          # 产物：python/abk/_core.cpython-<abi>-<platform>.so
```

扩展是**可选加速面**：未构建时纯 Python 子模块（`abk.io` / `abk.mcp` / numpy 参考路径）照常可用，
只有访问 `abk.core/geometry/parallel/pw` 才报 ImportError。

### 2.3 装包（editable，TUNA）

```bash
~/data/micromamba/envs/abk-gpu/bin/python -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
# 得到控制台脚本：~/data/micromamba/envs/abk-gpu/bin/agentic-dft-mcp
```

`pyproject.toml` 里 `numpy` 是硬依赖；`mcp`/`pydantic` 走 `[mcp]` extra、`msgpack` 走 `[rpc]` extra
（本机两环境都已显式装好，不需要额外 extra）。

### 2.4 起 server & 让 agent 连上

MCP 客户端里只需要一条 `command`（stdio，无端口、client 零 MPI）：

```json
{
  "mcpServers": {
    "abk-scf": {
      "command": "/home/huangyike/data/micromamba/envs/abk-gpu/bin/agentic-dft-mcp",
      "args": []
    }
  }
}
```

不装包也可以跑源码树（等价入口）：

```bash
cd /home/huangyike/deepmodeling/agentic-dft-mcp
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m abk.mcp          # 缺省 stdio
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m abk.mcp stdio    # 显式 transport
```

agent 侧怎么编排（tool 名映射、逐轮序列、affordances 用法、视图重取规则）见
[`docs/design/agent-scf-orchestration.md`](docs/design/agent-scf-orchestration.md) §9；本文件只讲部署。

## 3. tool 面（45 个，v0.1.0）

完整清单与裁决依据：`docs/design/mcp-metadata-schema.md` §7（ADR-0042 D1/D2）。

| 族 | 数量 | tool |
|---|---|---|
| session 管理与分配 | 12 | `init_session` `list_sessions` `session_status` `setup` `clean` `close` `allocate_eigensolve` `allocate_kb` `allocate_rho` `allocate_potential` `allocate_forces` `allocate_stress` |
| setup 备料（无会话） | 5 | `read_upf` `make_mp_kmesh` `generate_gbas_k` `estimate_nbands` `calc_vnn` |
| 热点核 | 10 | `eigensolve` `hpsi` `rayleigh_ritz` `accept_wfc` `rho_from_wfc` `potential_grid` `grid_to_g` `g_to_grid` `forces` `calc_stress` |
| 非热点数值 | 13 | `calc_occupation` `accumulate_rho` `calc_energy` `calc_drho` `check_rho_e_conv` `mix_rho` `init_wfc` `solve_warm` `init_rho_from_atomic` `init_kbproj_vloc_core_tables` `init_gplusk_ekin_kb` `calc_vh_vloc_vxc` `set_positions_charges` |
| 数据平面 | 2 | `inspect_field` `push_field`（30 个视图 + 19 个写入口折叠于此，字段名参数化） |
| skill / 验证 | 3 | `run_scf_to_convergence`（可选封装，包装 `reference_scf`）`validate_forces_fd` `validate_stress_fd` |

**不暴露**：`run_scf`（冻结 oracle，非产品入口）、`fill_forces_staging`（组合内部化）、
`symmetrize`（后置）、21 个标量属性（并入 `session_status`）。tool description 由原语 docstring
+ 可供性理由**生成**（单一来源，禁另写一份）。

## 4. 三种计算 backend

`init_session(backend=...)` 选轨；**一个 server 进程可同时服务三轨会话**（ADR-0042 D6：不分裂多 server）。

### 4.1 threads（缺省，单进程多线程）

```text
init_session(backend="threads", n_threads=N)
```

除 `PYTHONPATH`（源码树运行时）外无需额外环境变量。

### 4.2 mpi（纯 socket client ↔ C++ SPMD 计算子进程）

client 侧**零 MPI**：server 自己拉起 `abk_compute_server`（`mpirun -n P`），Python 侧只发 RPC。
前置两件事：

1. 构建 SPMD server（`docs/env/08-server-build.md` §2）：
   `cmake -S . -B build-server -G Ninja -DABK_HAS_MPI=ON -DABK_BUILD_SERVER=ON && cmake --build build-server`
2. **拉起侧**导出伪根动态库前缀（server 进程环境，不是 agent 的事）：

```bash
P=$HOME/soft/abk-deps/usr
export PATH=$P/bin:$PATH
export LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread:$LD_LIBRARY_PATH
export OPAL_PREFIX=$P
```

之后 `init_session(backend="mpi", n_ranks=P)` 即可；缺 `msgpack`/二进制/`mpirun` 时 mpi 轨显式不可用
（报错 metadata 指路），不静默降级。

### 4.3 gpu（cupy 驻留，cuSOLVER 走 pip CUDA 轮子）

```bash
NV=~/data/micromamba/envs/abk-gpu/lib/python3.12/site-packages/nvidia
export CUDA_PATH=~/data/cuda12-pyroot
export LD_LIBRARY_PATH=$NV/cusolver/lib:$NV/cusparse/lib:$NV/curand/lib:$NV/cublas/lib:$CUDA_PATH/lib64:$LD_LIBRARY_PATH
```

`init_session(backend="gpu")` 的驻留量在 `session_status` 的 `diagnostics.residency_bytes`（8 GB 显存，
分块/分组是 agent 的责任）。三轨**同一份 Python 编排 + 同一组原语名/签名**（三轨同形，跨轨换 backend
不需改编排）。

## 5. 验证与测试

```bash
# MCP 端到端（打包门 + 三 backend + 应力闭环）；需 mcp SDK 与（mpi 轨）server 二进制
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m pytest tests/python/test_mcp -v

# 内核 / 数值面（C++ ctest + Python 全量）
ctest --test-dir build-py --output-on-failure
PYTHONPATH=python ~/data/micromamba/envs/abk-py/bin/python -m pytest tests/python -m "not slow"
```

v0.1.0 发布门实测（2026-12-10，abk-gpu + abk-py）：

| 门 | 结果 |
|---|---|
| agent 式逐轮原语 SCF（Si 金刚石 Γ-only）对 `reference_scf` | 能量/自由能/熵/力/本征值/占据/逐代轨迹 **1e-8** 内一致 |
| skill 路径 `run_scf_to_convergence` 同构型 | 同一收敛量（迭代数相同） |
| **threads / gpu / mpi 三轨** | 各跑一遍同一构型；mpi 轨经 MCP 真跑（server 自拉子进程），能量对 threads 参考环 1e-8 |
| `calc_stress` 经 MCP 对 FD harness | 对角分量与全 SCF 能量应变导数差 **~4e-9** Hartree/Bohr³（容差 1e-3） |
| `pip install -e .` + 入口 stdio 握手 | `tools/list` 45 个名字与注册表逐字相同，`server_info = abk-scf/0.1.0` |

## 6. v0.1.0 范围与 follow-up

**范围内**（ADR-0042 D8）：MCP 接线（tool 面/metadata/句柄/session 生命周期/三 backend）+
解析应力集成（七分项 + FD 闭环 + MCP tool）+ 打包发布（`pyproject.toml`、入口、本文档、agent 指南）。

**不在 v0.1.0（已裁决的 follow-up，只列不做）**：

- 高性能 infra：GPU k 点 stream 并行、profiling 驱动优化、worker 硬崩溃语义（dashboard 未决项）；
- erf 平滑截断（硬截断 G 球壳层跳变 ⇒ 应力容差现为 1e-3；平滑后可收紧）；
- 对称化 `symmetrize_rho_g`（ADR-0042 D1 显式后置）；
- 应力覆盖扩展：多物种（`stress.h` 单物种假设）、自旋、GGA；
- 仓库/包改名 `abk` → 项目名（独立后续任务，本版本刻意不改）；
- 任何 fusion（把多步合成一个内核）——**永久反目标**（F-RHO/F-MIX）。

## 7. 版本记录

当前版本 **0.1.0**（`pyproject.toml` `[project].version`；server `server_info.version` 同值）。
变更历史见 [`CHANGELOG.md`](CHANGELOG.md)。git tag 由发布流程另行执行（不在代码提交里打）。

## 8. 文档地图

| 主题 | 文件 |
|---|---|
| agent 编排（逐轮序列 / 经 MCP 调用 / 物理护栏） | `docs/design/agent-scf-orchestration.md` |
| metadata schema 与 tool 面清单 | `docs/design/mcp-metadata-schema.md` |
| MCP tool 层决策（tool 面/命名/env/v0.1.0 范围） | `docs/adr/0042-mcp-tool-layer-design.md` |
| 产品定位（agent-as-DFT-engine） | `docs/adr/0021-northstar-agentic-dft-mcp.md` |
| 环境（镜像/依赖/绑定/server/msgpack） | `docs/env/`（`02-packages.md` §6 是 Python 依赖总账） |
| 进度与断点 | `docs/dashboard.json`、`docs/GUIDE.md` |
| 开发规范 | `RULES.md`、`AGENTS.md` |
