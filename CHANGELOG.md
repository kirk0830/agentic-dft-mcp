# 变更记录（CHANGELOG）

格式：`## [版本] - YYYY-MM-DD`；只记**对外可见**的变化（产品入口 / tool 面 / 物理能力 / 环境前置）。
内部重构与卡级细节在 `docs/tasks/` 与 `docs/adr/`，不在此重复。

## [0.1.0] - 2026-12-10

首个产品版本，以 **adm** 之名发布：**agentic-dft-mcp** = MCP server 暴露 SCF 原语 tool，agent 逐轮编排
（ADR-0021 F-ORCH / ADR-0042 D8）。短名 **adm** = a-gentic d-ft m-cp 首字母，谐音 Adam（第一个人类）——
「让 DFT 运行过程第一次拥有智能编排者」的双关（ADR-0043 D3）。

> **版本口径（ADR-0043 D2，用户 2026-12-10 裁决）**：改名批 + README 重写 + CI **并入本 0.1.0 节**，
> 不另开 0.2.0；完工验收后把 `v0.1.0` tag 平移到含上述内容的 commit。此前以旧名 `abk` 打的 `v0.1.0`
> tag 点（commit `3f65e56`，16c 发布门全绿）**留作历史**，不再代表当前 0.1.0 内容。

### 新增

- **MCP 原语服务器（45 个 tool）**：session 管理 12 + setup 备料 5 + 热点核 10 + 非热点数值 13 +
  数据平面 2（`inspect_field` / `push_field`）+ skill/验证 3。`run_scf` 仍是冻结 oracle，不暴露。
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

### 环境前置

- `abk-gpu` 环境新增 `mcp 2.3.0`、`pydantic 2.14.4`、`msgpack 1.2.4`（TUNA 镜像，记录见
  `docs/env/02-packages.md` §6）。单 server 进程覆盖 threads / mpi / gpu 三 backend。
- mpi 轨需 `build-server*/server/adm_compute_server` 与伪根前缀环境（`docs/env/08-server-build.md` §2）。

### 已验证（发布门，2026-12-10）

- agent 式逐轮原语 SCF 对 `reference_scf`：能量/自由能/熵/力/逐 k 谱与占据/逐代轨迹 1e-8 内一致。
- 三 backend 各跑一遍同一 Si 构型（threads / gpu / mpi 经 MCP 真跑），能量对 threads 参考环 1e-8。
- `calc_stress` 经 MCP 与 FD harness 闭环（对角差 ~4e-9，容差 1e-3）。
- `pip install -e .` 后入口 stdio 握手 + `tools/list` 与注册表逐字相同；`server_info = adm-scf/0.1.0`。

### 不在本版本

GPU k 点 stream 并行 / profiling 驱动优化 / worker 硬崩溃语义 / erf 平滑截断 / 对称化
（`symmetrize_rho_g`）/ 多物种·自旋·GGA 应力 / 任何 fusion（永久反目标）。
注：**micromamba 环境名 `abk-py`/`abk-gpu`/`abk-mpi` 与依赖前缀 `~/soft/abk-deps` 是历史遗留标签**，
本版本未改名（改名涉及环境重建，另议，ADR-0043 D1）。
