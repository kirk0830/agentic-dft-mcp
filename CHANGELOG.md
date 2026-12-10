# 变更记录（CHANGELOG）

格式：`## [版本] - YYYY-MM-DD`；只记**对外可见**的变化（产品入口 / tool 面 / 物理能力 / 环境前置）。
内部重构与卡级细节在 `docs/tasks/` 与 `docs/adr/`，不在此重复。

## [0.1.0] - 2026-12-10

首个产品版本：**agentic-dft-mcp** = MCP server 暴露 SCF 原语 tool，agent 逐轮编排（ADR-0021 F-ORCH /
ADR-0042 D8）。包名仍是 `abk`（改名是独立后续任务）。

### 新增

- **MCP 原语服务器（45 个 tool）**：session 管理 12 + setup 备料 5 + 热点核 10 + 非热点数值 13 +
  数据平面 2（`inspect_field` / `push_field`）+ skill/验证 3。`run_scf` 仍是冻结 oracle，不暴露。
- **自描述 metadata**（`docs/design/mcp-metadata-schema.md`）：每条回传带物理语义/格式单位/上下文
  溯源/affordances/句柄五要素；失败同构（`error.code`）。
- **数据平面句柄**：`buf://session/<id>/<field>` 与 `buf://prep/<kind><n>`；数组元素数 ≤ 4096 才内联。
- **解析应力**：七分项 + `allocate_stress` / `calc_stress` / `validate_stress_fd`；对全 SCF 能量应变
  导数闭环，容差 1e-3 Hartree/Bohr³（硬截断 G 球壳层跳变，erf 平滑留 follow-up）。
- **打包**：`pyproject.toml`（`abk` 0.1.0，`numpy` 硬依赖，`[mcp]` / `[rpc]` extras）+ 控制台入口
  `agentic-dft-mcp = abk.mcp.server:main`（stdio）。
- **文档**：仓库 `README.md`（定位/快速开始/tool 面/三 backend/范围与 follow-up）；
  `docs/design/agent-scf-orchestration.md` §9「经 MCP tool 调用」（agent 指南）。

### 环境前置

- `abk-gpu` 环境新增 `mcp 2.3.0`、`pydantic 2.14.4`、`msgpack 1.2.4`（TUNA 镜像，记录见
  `docs/env/02-packages.md` §6）。单 server 进程覆盖 threads / mpi / gpu 三 backend。
- mpi 轨需 `build-server*/server/abk_compute_server` 与伪根前缀环境（`docs/env/08-server-build.md` §2）。

### 已验证（发布门，2026-12-10）

- agent 式逐轮原语 SCF 对 `reference_scf`：能量/自由能/熵/力/逐 k 谱与占据/逐代轨迹 1e-8 内一致。
- 三 backend 各跑一遍同一 Si 构型（threads / gpu / mpi 经 MCP 真跑），能量对 threads 参考环 1e-8。
- `calc_stress` 经 MCP 与 FD harness 闭环（对角差 ~4e-9，容差 1e-3）。
- `pip install -e .` 后入口 stdio 握手 + `tools/list` 与注册表逐字相同；`server_info = abk-scf/0.1.0`。

### 不在本版本

GPU k 点 stream 并行 / profiling 驱动优化 / worker 硬崩溃语义 / erf 平滑截断 / 对称化
（`symmetrize_rho_g`）/ 多物种·自旋·GGA 应力 / 仓库与包改名 / 任何 fusion（永久反目标）。
