"""Read-only post-run report using the same evidence and timeline as Operations.

Usage: python -m chipiron.environments.morpion.bootstrap.performance_report --work-dir PATH
Redirect stdout to a runtime directory to retain JSON. No workspace files are written.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from .dashboard.performance_view import load_performance_summary

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Write a JSON summary to stdout, without repairing or loading scientific artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--phases",
        action="store_true",
        help="Read only bounded phase ring; work-dir is diagnostic root",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Standalone phase HTML to stdout (requires --phases)",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Separate phase diagnostic root; joins existing Operations reader for work-dir",
    )
    args = parser.parse_args(argv)
    if args.trace_dir is not None and not args.phases:
        parser.error("--trace-dir requires --phases")
    if args.html and not args.phases:
        parser.error("--html requires --phases")
    if args.phases:
        from .phase_report import load_traces, render_html

        summary = load_traces(args.trace_dir or args.work_dir)
        if args.trace_dir is not None:
            operations = asdict(load_performance_summary(args.work_dir))
            summary["operations"] = {
                "timeline": operations["timeline"][:512],
                "warnings": operations["warnings"][:64],
                "diagnostics": operations["diagnostics"],
                "graph_history": operations.get("graph_history", []),
                "truncated_timeline_rows": max(0, len(operations["timeline"]) - 512),
            }
        print(
            render_html(summary)
            if args.html
            else json.dumps(summary, indent=2, allow_nan=False)
        )
        return 0
    print(
        json.dumps(
            asdict(load_performance_summary(args.work_dir)), indent=2, allow_nan=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
