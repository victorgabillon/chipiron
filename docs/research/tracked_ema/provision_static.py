"""Owner-run isolated tools setup; offline unless the owner explicitly allows 13.39 MiB."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

OLD_PYTHON = Path(
    "/home/pompote/oldata/victor/python314-chipiron-20261028/venv/bin/python"
)
WHEELHOUSE = Path("/home/pompote/oldata/victor/chipiron-c6-local-wheelhouse")
DEFAULT_ROOT = Path("/home/pompote/oldata/victor/chipiron-static-pinned-20261217")


def sha(path: Path) -> str:
    """Record exact tool and dependency bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Install only enumerated wheels into a new small environment, never scientific deps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 14):
        parser.error("Use the retained Python 3.14 interpreter")
    manifest_path = Path(__file__).with_name("static-tools.json")
    manifest = json.loads(manifest_path.read_text())
    root = args.root
    target = root / "env"
    if target.exists() or (root / "PROVISION_RECEIPT.json").exists():
        parser.error("Target/receipt already exists; inspect it, do not overwrite")
    root.mkdir(exist_ok=True)
    wheels = root / "wheels"
    wheels.mkdir(exist_ok=True)
    chosen = []
    for package, version in manifest["cached_dependencies"].items():
        matches = list(WHEELHOUSE.glob(f"{package}-{version}-*.whl"))
        if len(matches) != 1:
            parser.error(
                f"Missing or ambiguous cached dependency: {package}=={version}"
            )
        chosen.append(matches[0])
    missing = []
    for item in manifest["missing_wheels"]:
        cached = WHEELHOUSE / item["filename"]
        path = cached if cached.exists() else wheels / item["filename"]
        if path.exists():
            if sha(path) != item["sha256"]:
                parser.error(f"Wheel hash mismatch: {path}")
        else:
            missing.append((item, path))
        chosen.append(path)
    if missing and not args.allow_download:
        parser.error(
            "Offline setup blocked. Missing "
            + str(sum(item["bytes"] for item, _ in missing))
            + " bytes; owner may explicitly allow these three tools with --allow-download. "
            + "No environment created and no package downloaded."
        )
    receipt: dict[str, Any] = {
        "manifest_sha256": sha(manifest_path),
        "download_authorized": args.allow_download,
        "success": False,
        "commands": [],
        "wheels": [],
    }
    environment = {
        **os.environ,
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    environment.pop("PYTHONPATH", None)

    def command(name: str, argv: list[str | Path]) -> None:
        """Save bounded setup logs and exact exit status; no retries."""
        with (root / (name + ".log")).open("x") as log:
            result = subprocess.run(
                list(map(str, argv)),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=False,
            )
        receipt["commands"].append({"name": name, "exit": result.returncode})
        result.check_returncode()

    try:
        for item, path in missing:
            partial = path.with_suffix(".partial")
            with urllib.request.urlopen(item["url"], timeout=60) as response:
                data = response.read(item["bytes"] + 1)
            if (
                len(data) != item["bytes"]
                or hashlib.sha256(data).hexdigest() != item["sha256"]
            ):
                message = "Downloaded tool size/hash differs: " + item["filename"]
                raise ValueError(message)
            with partial.open("xb") as stream:
                stream.write(data)
            partial.rename(path)
        receipt["wheels"] = [
            {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}
            for p in chosen
        ]
        command(
            "create",
            [sys.executable, "-I", "-B", "-m", "venv", "--without-pip", target],
        )
        python = target / "bin/python"
        command(
            "install",
            [
                OLD_PYTHON,
                "-I",
                "-B",
                "-m",
                "pip",
                "--python",
                python,
                "install",
                "--no-index",
                "--no-deps",
                "--no-compile",
                *chosen,
            ],
        )
        command(
            "pip-check",
            [OLD_PYTHON, "-I", "-B", "-m", "pip", "--python", python, "check"],
        )
        command(
            "versions",
            [
                python,
                "-I",
                "-B",
                "-c",
                (
                    "import json,importlib.metadata as m; "
                    "v={n:m.version(n) for n in ('ruff','mypy','pylint','pyright')}; "
                    "print(json.dumps(v)); "
                    "assert v==dict(ruff='0.17.6',mypy='2.4.1',pylint='4.1.4',pyright='1.1.414')"
                ),
            ],
        )
        receipt["success"] = True
    finally:
        with (root / "PROVISION_RECEIPT.json").open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print("Pinned tools ready:", target, "; no tests or science executed")


if __name__ == "__main__":
    main()
