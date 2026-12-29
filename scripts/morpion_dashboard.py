"""Launch this checkout's single dashboard with an existing compatible Python.

No installation, experiment selection mutation or scientific execution. An
absolute source root prevents a wrapper from silently importing an older wheel.
"""

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    """Delegate to the existing operator launcher with explicit import provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8505)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": str(root / "src")}
    command = [
        args.python,
        "-m",
        "chipiron.environments.morpion.bootstrap.operator_cli",
        "dashboard",
        "--work-dir",
        str(args.work_dir.resolve()),
        "--port",
        str(args.port),
    ]
    if args.no_browser:
        command.append("--no-browser")
    os.execvpe(args.python, command, environment)


if __name__ == "__main__":
    main()
