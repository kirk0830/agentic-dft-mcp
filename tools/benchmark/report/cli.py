"""``tools.benchmark.report`` CLI：读 matrix JSONL，写 ``.qoder/benchmarks`` md + 精简 JSON。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .render import render_markdown
from .summary import REPO_ROOT, build_summary, load_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="16a-7-T6 报告汇总")
    parser.add_argument("--input", required=True, help="matrix JSONL 文件或目录")
    parser.add_argument("--outdir", default=str(REPO_ROOT / ".qoder" / "benchmarks"))
    parser.add_argument("--name", default="16a-7-t6-benchmark")
    args = parser.parse_args(argv)

    records = load_records(Path(args.input))
    if not records:
        print(f"未找到记录：{args.input}", file=sys.stderr)
        return 1
    summary = build_summary(records)
    markdown = render_markdown(summary)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    md_path = outdir / f"{args.name}.md"
    json_path = outdir / f"{args.name}.json"
    md_path.write_text(markdown + "\n", encoding="utf-8")
    compact = {
        key: summary[key] for key in ("environment", "cases", "configs", "correctness")
    }
    compact["records"] = summary["records"]
    json_path.write_text(json.dumps(compact, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
