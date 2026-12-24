"""Owner-run offline P2 gates with exact source/artifact identities and time caps.

No installation, environment modification, downloads, worker launch or history
reuse. The existing environment supplies dependencies; checked source and the
exact qualified P1 wheel supply process-local imports. FULL installed-candidate
qualification remains a separate gate after these focused results are reviewed.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from contextlib import suppress
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
AUDIT = Path(
    "/home/pompote/oldata/victor/audits/anemone-release-0.7.0-20261222/packaging-01"
)
WHEEL = AUDIT / "dist/algorhino_anemone-0.7.0-py3-none-any.whl"
WHEEL_SHA256 = "4165f12aaacaecaeb0b7d02614d3a74b16a82cc69c633d447d29456f3d7e4ed3"
ANEMONE_COMMIT = "4e1a795fdbb5bec8183270658235f6871eb5033b"
ANEMONE_TREE = "e2e903a68fe8c8d6eeaec3358f0e32d1dacbe033"
EXPECTED = {
    "algorhino-anemone": "0.7.0",
    "torch": "2.14.1+cpu",
    "pytest": "9.2.0",
    "atomheart": "0.3.2",
    "valanga": "0.3.0",
    "algorhino-coral": "0.2.0",
    "dacite": "1.9.2",
}


def require(condition: bool, message: str) -> None:
    """Stop without installing, substituting or rerunning a candidate."""
    if not condition:
        raise RuntimeError(message)


def git(*args: str) -> str:
    """Read exact checkout state without changing branches or refs."""
    return subprocess.check_output(["git", *args], cwd=SOURCE, text=True).strip()


def sha(path: Path) -> str:
    """Hash one small evidence or provenance file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(output: Path) -> dict[str, object]:
    """Authenticate and unpack the exact release wheel inside this gate's output."""
    require(
        sys.version_info[:2] == (3, 14), "Use the existing Python 3.14 environment."
    )
    require(sha(WHEEL) == WHEEL_SHA256, "The qualified Anemone wheel changed.")
    anemone_root = output / "anemone-wheel"
    anemone_root.mkdir(exist_ok=False)
    with zipfile.ZipFile(WHEEL) as archive:
        archive.extractall(anemone_root)
        names = {
            name
            for name in archive.namelist()
            if name.startswith("anemone/") and not name.endswith("/")
        }
        actual = {
            str(path.relative_to(anemone_root))
            for path in (anemone_root / "anemone").rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }
        require(actual == names, "Qualified extracted Anemone inventory changed.")
        for name in names:
            require(
                (anemone_root / name).read_bytes() == archive.read(name),
                f"Qualified Anemone bytes changed: {name}",
            )
    sys.path[:0] = [str(anemone_root), str(SOURCE / "src"), str(SOURCE)]
    versions = {name: importlib.metadata.version(name) for name in EXPECTED}
    require(
        versions == EXPECTED,
        f"Dependency identity differs; do not install or substitute automatically: {versions}",
    )
    import anemone

    import chipiron

    require(
        Path(anemone.__file__).is_relative_to(anemone_root),
        "Wrong Anemone import source.",
    )
    require(
        Path(chipiron.__file__).is_relative_to(SOURCE / "src"),
        "Wrong Chipiron import source.",
    )
    records = {}
    for name in EXPECTED:
        distribution = importlib.metadata.distribution(name)
        record = distribution.read_text("RECORD")
        records[name] = {
            "version": distribution.version,
            "root": str(distribution.locate_file("")),
            "record_sha256": None
            if record is None
            else hashlib.sha256(record.encode()).hexdigest(),
            "direct_url": distribution.read_text("direct_url.json"),
        }
    return {
        "python": sys.version,
        "executable": sys.executable,
        "chipiron_source": chipiron.__file__,
        "anemone_source": anemone.__file__,
        "dependency_records": records,
        "anemone_commit": ANEMONE_COMMIT,
        "anemone_tree": ANEMONE_TREE,
        "wheel_sha256": WHEEL_SHA256,
    }


def child(mode: str, output: Path) -> int:
    """Execute only the explicitly selected bounded owner gate."""
    environment = preflight(output)
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    if mode == "focused":
        import pytest

        return int(
            pytest.main([
                "-q",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "--maxfail=0",
                f"--basetemp={output / 'pytest-tmp'}",
                f"--junitxml={output / 'junit.xml'}",
                "tests/environments/test_morpion_selective_config.py",
                "tests/environments/test_morpion_action_comparisons.py",
                "tests/environments/test_morpion_selective_publication.py",
                "tests/environments/test_morpion_bootstrap_config.py",
                "tests/environments/test_morpion_unique_node_budget.py",
                "tests/environments/test_morpion_scientific_dependencies.py",
                "tests/environments/test_morpion_reachable_evidence.py",
                "tests/maintenance/test_scientific_ci.py",
                "tests/environments/test_morpion_bootstrap_tree_lazy.py",
                "tests/environments/test_morpion_bootstrap_history_view.py",
                "tests/maintenance/test_ci_test_metrics.py",
            ])
        )
    sys.argv = [str(SOURCE / "scripts/morpion_selective_diagnostic.py"), str(output)]
    runpy.run_path(sys.argv[0], run_name="__main__")
    return 0


def test_summary(output: Path) -> tuple[bool, dict[str, object]]:
    """Require every focused file to run and retain JUnit counts and identity."""
    junit = output / "junit.xml"
    if not junit.exists():
        return False, {"pytest_error": "JUnit evidence is missing."}
    suites = ET.parse(junit).getroot()
    counts = {
        key: sum(int(suite.get(key, "0")) for suite in suites.iter("testsuite"))
        for key in ("tests", "errors", "failures", "skipped")
    }
    expected_files = (
        "test_morpion_selective_config",
        "test_morpion_action_comparisons",
        "test_morpion_selective_publication",
        "test_morpion_bootstrap_config",
        "test_morpion_unique_node_budget",
        "test_morpion_scientific_dependencies",
        "test_morpion_reachable_evidence",
        "test_scientific_ci",
        "test_morpion_bootstrap_tree_lazy",
        "test_morpion_bootstrap_history_view",
        "test_ci_test_metrics",
    )
    collected = {case.get("classname", "") for case in suites.iter("testcase")}
    complete = (
        counts["tests"] > 0
        and not any(counts[key] for key in ("errors", "failures", "skipped"))
        and all(any(name in item for item in collected) for name in expected_files)
    )
    return complete, {"pytest_counts": counts, "junit_sha256": sha(junit)}


def main() -> None:
    """Record failures and timing while leaving every historical output intact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("focused", "diagnostic"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--focused", type=Path)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        raise SystemExit(child(args.mode, args.output))
    identity = {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
    }
    require(
        identity["commit"] == args.commit and not git("status", "--porcelain"),
        "An exact clean committed candidate is required.",
    )
    output = args.output.resolve()
    require(
        not output.exists() and not output.is_relative_to(SOURCE),
        "Use a fresh output directory outside source.",
    )
    ancestor = output.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    require(
        shutil.disk_usage(ancestor).free >= 4 * 1024**3,
        "Need 4 GiB free before this gate (3 GiB retained allowance plus headroom).",
    )
    if args.mode == "diagnostic":
        require(args.focused is not None, "Supply the completed focused RESULT.json.")
        focused = json.loads(args.focused.read_bytes())
        require(
            focused.get("status") == "PASS"
            and focused.get("mode") == "focused"
            and focused.get("source") == identity
            and focused.get("wheel_sha256") == WHEEL_SHA256,
            "A passing focused receipt for this exact candidate is required.",
        )
    output.mkdir(parents=True, exist_ok=False)
    cap = 900 if args.mode == "focused" else 180
    result = {
        "mode": args.mode,
        "source": identity,
        "wheel_sha256": WHEEL_SHA256,
        "status": "FAIL",
        "time_cap_seconds": cap,
        "retention_allowance_bytes": 3 * 1024**3,
        "output": str(output),
        "focused_receipt_sha256": None if args.focused is None else sha(args.focused),
    }
    command = [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        args.mode,
        "--commit",
        args.commit,
        "--output",
        str(output),
        "--child",
    ]
    environment = {
        **os.environ,
        "UV_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HF_HUB_OFFLINE": "1",
        "CHIPIRON_OUTPUT_DIR": str(output / "test-output"),
        "MORPION_LEADERBOARD_PATH": str(output / "leaderboard.json"),
        "PYTHONPATH": os.pathsep.join((
            str(output / "anemone-wheel"),
            str(SOURCE / "src"),
            str(SOURCE),
        )),
    }
    environment.pop("CHIPIRON_TEST_INSTALLED", None)
    started = time.monotonic()
    log = output / f"{args.mode}.log"
    receipt = output / "RESULT.json"
    result.update(argv=command, log=str(log), exit_code=None)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    process = None
    code = 1
    try:
        with log.open("wb") as stream:
            process = subprocess.Popen(
                command,
                cwd=SOURCE,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            code = process.wait(timeout=cap)
    except BaseException as error:
        result["error"] = type(error).__name__ + ": " + str(error)
        code = 124 if isinstance(error, subprocess.TimeoutExpired) else 1
    finally:
        if process is not None and process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        unchanged = False
        evidence_ok = False
        try:
            unchanged = git("rev-parse", "HEAD") == identity["commit"] and not git(
                "status", "--porcelain"
            )
            if args.mode == "focused":
                evidence_ok, summary = test_summary(output)
                result.update(summary)
            else:
                diagnostic = output / "DIAGNOSTIC.json"
                evidence_ok = (
                    diagnostic.exists()
                    and json.loads(diagnostic.read_bytes()).get("status") == "PASS"
                )
                result["diagnostic_sha256"] = (
                    sha(diagnostic) if diagnostic.exists() else None
                )
            result["retained_bytes"] = sum(
                path.stat().st_size for path in output.rglob("*") if path.is_file()
            )
            result["log_sha256"] = sha(log) if log.exists() else None
        except BaseException as error:
            result["finalization_error"] = type(error).__name__ + ": " + str(error)
            code = 1
        result.update(
            exit_code=code,
            elapsed_seconds=time.monotonic() - started,
            source_unchanged=unchanged,
            status="PASS" if code == 0 and unchanged and evidence_ok else "FAIL",
        )
        receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(receipt)
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
