"""Load only the reviewed operator update; reuse the frozen scientific installation.

This compatibility entrypoint does not replace installed modules, alter sys.path,
install packages or implement continuation. The native operator owns recovery,
validation, admission, restoration, scheduling, shutdown and cumulative time.
"""

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--expect-close", required=True)
    parser.add_argument("--controller-sha256", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    import chipiron
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )

    if not Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("Use the original frozen installed Python.")
    source = (
        Path(__file__).resolve().parents[1]
        / "src/chipiron/environments/morpion/bootstrap/continual_operator.py"
    )
    if hashlib.sha256(source.read_bytes()).hexdigest() != args.controller_sha256:
        raise ValueError("Reviewed controller changed; inspect before recovery.")
    name = "chipiron.environments.morpion.bootstrap.reviewed_continual_operator"
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if hashlib.sha256(source.read_bytes()).hexdigest() != args.controller_sha256:
        raise ValueError("Controller changed during loading.")
    return module.execute_worker_timeout_recovery(
        MorpionBootstrapPaths.from_work_dir(args.work_dir.resolve()),
        args.expect_close,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Recovery refused: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
