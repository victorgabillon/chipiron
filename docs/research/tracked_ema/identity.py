"""Read-only byte identities for the installed candidate and reused frozen dependencies."""

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

PACKAGES = {
    "chipiron": "chipiron",
    "algorhino-anemone": "anemone",
    "atomheart": "atomheart",
    "valanga": "valanga",
    "algorhino-coral": "coral",
    "parsley-coco": "parsley",
    "torch": "torch",
}


def digest(path: Path) -> str:
    """Hash the actual bytes, excluding no file contents."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory() -> dict[str, Any]:
    """Record resolved imports, complete package bytes and visible distribution records."""
    result = {
        "python": sys.version,
        "python_sha256": digest(Path(sys.executable).resolve()),
        "packages": {},
        "distributions": {},
    }
    for name in sorted({d.metadata["Name"] for d in metadata.distributions()}):
        distribution = metadata.distribution(name)
        result["distributions"][name] = {
            "version": distribution.version,
            "metadata": {
                str(p): digest(Path(distribution.locate_file(p)))
                for p in distribution.files or ()
                if p.name in {"METADATA", "RECORD", "WHEEL"}
            },
        }
    for name, module in PACKAGES.items():
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            message = f"Missing installed package: {name}"
            raise ValueError(message)
        root = Path(spec.origin).resolve().parent
        result["packages"][name] = {
            "version": metadata.version(name),
            "root": str(root),
            "files": {
                str(p.relative_to(root)): digest(p)
                for p in sorted(root.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
            },
        }
    return result


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2, sort_keys=True))
