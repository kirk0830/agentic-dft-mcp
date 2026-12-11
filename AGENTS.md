# AGENTS.md — adm（agentic-dft-mcp）AI 协作宪章

## 项目定位
**adm**（agentic-dft-mcp，短名 = a-gentic d-ft m-cp 首字母，谐音 Adam）：
从零重写的周期性 DFT 核心库（决策见 `.qoder/docs/adr/0002`）。
目标：为方法开发提供干净、可测试、GPU 友好的内核。
**产品形态（ADR-0021/0039，F-ORCH）**：agentic-dft-mcp = MCP server 暴露 SCF **原语 tool**，**agent 一轮一轮亲自编排**（agent 即引擎，非 call 一个 run_scf monolith）；run_scf 仅 Python 参考/oracle。C++ 只**热点核 + RAII 驻留内存**（CpuCalculationContext），非热点数值留 Python 原语，**禁未经允许 fusion**（F-RHO/F-MIX）。权威边界见 ADR-0021/0036/0038/0039 增补 + ADR-0040（push 存档安全门）+ ADR-0041（Stage M MPI 计算服务器，accepted）+ dashboard `next_action` 当前段。

## 铁律（约束本仓库所有 AI 会话）
1. **主会话 = 编排者（orchestrator）**。职责仅限：与用户讨论决策、制定计划、撰写治理文档
   （AGENTS.md / RULES.md / ADR / 任务卡）、切分波次任务、派发子代理、验收。
   - 严禁编排者亲自实现任何代码（含脚本、构建文件、数值内核）。
2. **对 其他DFT代码 的一切认知只能经 investigator / advanced-investigator 子代理获得**（上下文隔离）：
   - 任务卡必须窄而具体（如"UPF 格式中某字段的语义与单位"），禁止宽泛浏览式调研。
   - 回传内容必须净化：只带回接口契约、算法事实、格式规范、物理参数约定；
     禁止带回其命名、代码结构、实现风格。
   - 代码搬运流程：子代理摘录最小片段 + 语义说明 → 编排者与用户评审 →
     implementor 按本仓库规范重写。禁止整文件复制。
3. **一切实现派发给 implementor / advanced-implementor 子代理**，按 `.qoder/docs/tasks/` 任务卡执行，
   交付前必须自测（构建 + 单元测试通过）。
4. **架构级决策先写 ADR，经用户确认后才动工**；规范内的小改动不需要 ADR。

## 波次工作流
计划（讨论 + ADR）→ 任务卡（`.qoder/docs/tasks/wave-N/NN-name.md`）→ 派发 → 子代理实现 + 自测
→ 编排者验收（测试通过 / 规范符合 / 边界未越）→ 用户确认 → 下一波次。

任务卡要素：目标、输入/输出契约、约束（引用 RULES / ADR 条目）、验收标准、禁止事项，**外加密封派发两节（机制 C）**：
- **「权威依据清单」**：精确到 ADR 编号 + 节/行锚点（以及相关卡/报告的绝对路径）。子代理**只准读任务卡 + 清单所列文件**，禁自行浏览其他文档"找依据"。
- **「已作废路线勿实现」**：显式反目标——哪些旧路线已废、哪些既有未提交交付物不代表当前裁决、哪些文件禁触。

**机制 B 墓碑规则（路线变更同一 commit 三件事）**：任何路线变更必须在**同一 commit** 完成三件事——① 新裁决文书（ADR / ADR 增补，经用户裁决）；② 旧文被废段落**原位**标注 `〔superseded by ADR-XXXX §Y，YYYY-MM-DD〕`（只加标注/勘误注，**禁改决策内容本体**）；③ dashboard `next_action` 当前段更新。缺任一即视为治理缺陷：只有在**新文**声明废弃，读者落到**旧文**就会把废案当现役（污染事故根因）。

**机制 C 密封派发契约**：任务卡按上两节密封；子代理发现代码/文档/卡面互相矛盾时**停下回传，禁自行裁决或选边**（错误路线的代码会污染下一个会话，恶性循环）。

**机制 D 死会话遗产规则**：**无验收记录的未提交交付物一律视为不可信遗产**——不得因"看起来写完了"就当作已完成的现状陈述。复用前必须按**当前卡**审计（合规/偏离/缺失），结论入卡后才续做；**卡赢代码**，不是代码赢卡。

**机制 F 人类沟通规则（约束所有 AI 会话，用户 2026-12-09 裁决）**：与用户的一切交流（汇报/提问/摘要/选项）中，**任何编号首次出现必须附短白话说明**（它是什么/大概做什么），禁止裸编号（ADR 号、任务卡号、item id、wave 号、stage 字母、审计条目号等）。编号体系是为 AI 快速检索设计的，人类会迅速忘记编号背后的内容；AI 可以 grep，人类不能。同一条消息内已说明的编号后续可复用。**提问必须自包含**：用户不打开任何文件就能理解背景并做出裁决。
- 反例（禁止）：「GC-01：step4-mpi-omp 与 Stage M M2/M4 重叠，是否吸收退休？」
- 正例：「待办清单里有一条『C++ MPI/OMP 灵活并行』（内容：…），而你今天裁决的『MPI 多进程计算服务器路线』已覆盖其大部分（…），是否把旧待办标记为被新路线吸收？」

**dashboard 滚动规则（机制 A 权威单点 + 滚动窗口）**：`dashboard.json` 的 `next_action` 只保留 ≤2000 字符的**「当前」段**（活跃卡 + 下一步 + 未决须问用户的问题 + 最近验收锚点 + 权威声明），**整段替换制**，禁 append 混写。每验收一卡：旧「当前」段**逐字**滚入 `.qoder/docs/history/` 存档文件头部，「当前」段重写为最新状态。存档只供考古，**新会话禁读**。

**push 存档安全门（ADR-0040，用户 2026-12-09 裁决）**：committed-code handoff（push/PR/merge）前的**隐式 L3 安全审查门 standing 预授权跳过**——编排者不再每次询问，直接 skip + push。**显式 `/security-scan` 请求仍正常路由**（不在预授权范围）。其它 push 前职责不变（变更已 commit、`.zed/` 不提交、不 force-push main〔superseded by ADR-0044 D2 一次性例外，2026-12-10：docs 私有化历史重写强更 main+tag，执行后规则恢复〕、敏感文件不提交）。
〔**直推 main 路线退休（ADR-0045，用户 2026-12-11 裁决）**：v0.1.0 发布后 main 受 branch protection 保护，一切改动走 `feat/*`/`fix/*` 分支 → push 分支 → PR → CI 检查绿 → merge；standing「修到绿为止」口径 = PR 检查绿；发布 tag 在 merge 后的 main commit 上打/平移。〕

## 文档地图
- `.qoder/docs/GUIDE.md` — **断点续做向导（新会话入口）**：引用 dashboard + 文档体系 + 工作流 + 环境命令 + 续做步骤
- `.qoder/docs/dashboard.json` — **进度看板 + 持久化存档点 + todo list**（状态源；目标=所有 items 翻绿，每验收一卡更新）
- `RULES.md` — 命名 / 编码 / 仓库管理规范的唯一来源
- `.qoder/docs/adr/` — 架构决策记录（`0000` 为模板）
- `.qoder/docs/design/type-register.md` — 类型本体档案（ADR-0010 审问协议的活文档，创建类型前必登记）
- `.qoder/docs/design/future-plans.md` — 未来计划 FP-01..04 + backlog
- `.qoder/docs/tasks/` — 波次任务卡与验收记录

## 环境硬约束
- 网络：只允许国内镜像（TUNA / USTC / 阿里云 / 腾讯），禁止直连国外源。
- 平台：WSL2 + Ubuntu 24.04。GPU 驱动由 Windows 侧提供；WSL 内只装 CUDA toolkit
  （WSL-Ubuntu 变体），禁止在 WSL 内安装驱动。
- 硬件：RTX 5060（sm_120，8 GB 显存）→ 要求 CUDA ≥ 12.8；12 核 CPU / 19 GB 内存。
  显存紧张：容器与算法设计必须有内存预算意识（分块、流式、能带/k 点分组）。
