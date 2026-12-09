"""``python -m tools.benchmark`` 入口：run-config / run-matrix / report 分派。"""

from __future__ import annotations

import sys

from .matrix import main as matrix_main
from .report import main as report_main


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"run-config", "run-matrix"}:
        return matrix_main(["--mode", arguments[0], *arguments[1:]])
    if arguments and arguments[0] == "report":
        return report_main(arguments[1:])
    print(
        "usage: python -m tools.benchmark [run-config|run-matrix|report] ...",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
