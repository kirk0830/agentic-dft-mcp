# 命名豁免登记（naming-exemptions）

政策来源：RULES §3。豁免须同时满足三件事，缺一不可：

1. 代码中在声明处写 `// NOLINT(naming-xxx): 理由`（可同行，或独占一行写在其上）；
2. 本表登记一行（标识符 + 违反条目 + 理由 + 批准人 + 日期）；
3. 人工评审批准（批准人列必须是真实评审者，不得自行填写放行）。

`tools/lint_naming.py` 会强制前两条：未登记的 NOLINT 报 `naming-exemption-unregistered`，
缺理由的 NOLINT 报 `naming-exemption-invalid`，登记了却没有对应 NOLINT 的条目报
`naming-exemption-stale`（失效条目应删除）。详见 `docs/design/naming-lint.md`。

违反条目一列可写多个 check 名（逗号/空格分隔），也可写 `naming-*` 表示该标识符全部命名检查。

## 登记表

| 标识符 | 违反条目 | 理由 | 批准人 | 日期 |
|---|---|---|---|---|
| OP_EXCHANGE_SLAB_TO_BOX | naming-underscore-count | include/adm/rpc/ops.h:112 wire 协议契约常量名（slab↔小盒交换 op），双端稳定性优先，禁改名/禁改码值 | 用户（ADR-0060 D6 重审） | 2026-12-18 |
| OP_EXCHANGE_BOX_TO_SLAB | naming-underscore-count | include/adm/rpc/ops.h:114 wire 协议契约常量名（slab↔小盒交换 op），双端稳定性优先，禁改名/禁改码值 | 用户（ADR-0060 D6 重审） | 2026-12-18 |
