"""命名 lint 的 plain data 记录（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。

ADR-0009 free-function：这些 dataclass 只装载数据，规则判断留在 lint_naming_checks。
"""

from __future__ import annotations

import dataclasses


# ----------------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Finding:
    path: str
    line: int
    column: int
    check: str
    identifier: str
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: {self.check}: {self.message} [{self.identifier}]"


@dataclasses.dataclass(frozen=True)
class Decl:
    kind: str  # namespace | type | function | variable | constant | macro
    name: str
    offset: int


@dataclasses.dataclass(frozen=True)
class Comment:
    offset: int
    text: str


@dataclasses.dataclass(frozen=True)
class Directive:
    offset: int
    line: int
    checks: frozenset
    reason: str
    valid: bool


@dataclasses.dataclass(frozen=True)
class ExemptionRow:
    identifier: str
    checks: frozenset
    reason: str
    approver: str
    date: str
    path: str
    line: int

    @property
    def valid(self) -> bool:
        return bool(self.reason.strip()) and bool(self.approver.strip()) and bool(self.date.strip())

    def covers(self, identifier: str, check: str) -> bool:
        if self.identifier != identifier or not self.valid:
            return False
        return check in self.checks or "naming-*" in self.checks
