"""External offline installed-wheel validation. Never launches a long experiment."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from contextlib import suppress
from pathlib import Path
from typing import Any

BASE_PYTHON = Path(
    "/home/pompote/oldata/victor/audits/chipiron-anemone050-g34-20261211/env/bin/python"
)
TOOL_ENV = Path("/home/pompote/oldata/victor/chipiron-static-pinned-20261217/env")
YAML_STUB_WHEEL = Path(
    "/home/pompote/oldata/victor/chipiron-c6-local-wheelhouse/"
    "types_pyyaml-6.0.12.20260906-py3-none-any.whl"
)
YAML_STUB_SHA256 = "bca893ff0d51df5c9053137d5d0e6ccd36e939a196356f1d5c16372422f5137b"
DEFAULT_OUTPUT = Path(
    "/home/pompote/oldata/victor/audits/chipiron-tracked-ema-20261217"
)
PINNED = {
    "algorhino-anemone": "0.5.0",
    "atomheart": "0.3.2",
    "valanga": "0.3.0",
    "algorhino-coral": "0.2.0",
}
ENTRYPOINT_FIX = [
    "tests/environments/test_morpion_progressive_default.py::test_installed_start_promotes_grows_and_restores",
]
FOCUSED = [
    "tests/environments/test_morpion_tracked_ema.py",
    "tests/environments/test_morpion_value_certainty.py",
    *ENTRYPOINT_FIX,
]
REGRESSIONS = [
    "tests/environments/" + name + ".py"
    for name in (
        "test_morpion_anemone_runner",
        "test_morpion_prediction_lineage",
        "test_morpion_prediction_origin_writes",
        "test_morpion_progressive_activation",
        "test_morpion_progressive_sources",
        "test_morpion_rolling_reevaluation",
        "test_morpion_model_activation_edges",
        "test_morpion_model_activation_crashes",
        "test_morpion_activation_publication_overlap",
        "test_morpion_scientific_launcher",
    )
]
REGRESSION_FIX = [
    "tests/environments/test_morpion_activation_publication_overlap.py::test_reserved_promotion_preserves_concurrent_ready_and_training",
]
EVIDENCE_REVISION = [
    *FOCUSED,
    "tests/environments/test_morpion_prediction_lineage.py",
    "tests/environments/test_morpion_prediction_origin_writes.py",
]


def require(ok: bool, message: str) -> None:
    """Stop without retry when a qualification condition fails."""
    if not ok:
        raise ValueError(message)


def sha(path: str | Path) -> str:
    """Hash retained evidence bytes."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: str | Path) -> dict[str, Any]:
    """Read an existing JSON receipt."""
    return json.loads(Path(path).read_text())


def save(path: str | Path, value: Any) -> None:
    """Update only the current execution receipt."""
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Build once offline and execute independently attributable validation phases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tool-env", type=Path, default=TOOL_ENV)
    parser.add_argument(
        "--phase",
        choices=(
            "all",
            "remaining",
            "focused",
            "regressions",
            "regression-fix",
            "entrypoint-fix",
            "evidence-revision",
            "checks",
            "benchmark",
            "benchmark-g34",
        ),
        default="all",
    )
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 14), "Use the retained Python 3.14 interpreter")

    def git(*argv: str) -> str:
        """Read the specified local candidate without network operations."""
        return (
            subprocess
            .check_output(["git", "-C", str(args.repo), *argv], timeout=30)
            .decode()
            .strip()
        )

    require(
        git("rev-parse", args.commit + "^{tree}") == args.tree, "Candidate tree differs"
    )
    require(
        git("rev-parse", "HEAD") == args.commit and not git("status", "--porcelain"),
        "Checkout changed or dirty; no execution",
    )
    require(
        shutil.disk_usage(args.output.parent).free >= 36 * 2**30,
        "36 GiB free required, including native disk floor; no deletion",
    )
    ram = (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        * 1024
    )
    require(ram >= 24 * 2**30, "24 GiB available RAM required")
    cpus = {2, 3, 4, 5}
    require(cpus <= os.sched_getaffinity(0), "CPU2-5 unavailable")
    os.sched_setaffinity(0, cpus)
    args.output.mkdir(exist_ok=True)
    with Path("/tmp/chipiron-benchmark-timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        evidence = args.output / f"{args.phase}-{stamp}-{os.getpid()}"
        evidence.mkdir()
        for name in ("tmp", "cache", "output", "config", "data"):
            (evidence / name).mkdir()
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith((
                "MORPION_",
                "CHIPIRON_",
                "PYTEST_",
                "CI_TEST_",
                "ML_FLOW_",
            ))
        }
        env.pop("PYTHONPATH", None)
        env.update(
            PIP_NO_INDEX="1",
            UV_OFFLINE="1",
            PIP_DISABLE_PIP_VERSION_CHECK="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            CHIPIRON_TEST_INSTALLED="1",
            QT_QPA_PLATFORM="offscreen",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            TMPDIR=str(evidence / "tmp"),
            XDG_CACHE_HOME=str(evidence / "cache"),
            XDG_CONFIG_HOME=str(evidence / "config"),
            XDG_DATA_HOME=str(evidence / "data"),
            CHIPIRON_OUTPUT_DIR=str(evidence / "output"),
        )
        receipt = dict(
            commit=args.commit,
            tree=args.tree,
            phase=args.phase,
            commands=[],
            success=False,
            offline=True,
            cpus=sorted(cpus),
            qualification="focused installed wheel; not FULL",
            original_python=str(BASE_PYTHON),
            started_utc=stamp,
        )
        save(evidence / "RECEIPT.json", receipt)
        print("EMA evidence:", evidence, flush=True)

        def command(
            name: str,
            argv: list[Any],
            *,
            cwd: Path = evidence,
            timeout: int = 300,
            extra: dict[str, str] | None = None,
            fail: bool = True,
        ) -> bool:
            """Retain command, exit, duration and logs, including failed phases."""
            started = time.monotonic()
            with (evidence / (name + ".log")).open("x") as log:
                child = subprocess.Popen(
                    list(map(str, argv)),
                    cwd=cwd,
                    env={**env, **(extra or {})},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    import psutil

                    timed_out = True
                    descendants = psutil.Process(child.pid).children(recursive=True)
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=10)
                    for process in reversed(descendants):
                        with suppress(psutil.NoSuchProcess):
                            process.kill()
                    _, survivors = psutil.wait_procs(descendants, timeout=10)
                    receipt["timeout_survivors"] = [p.pid for p in survivors]
                receipt["commands"].append(
                    dict(
                        name=name,
                        argv=list(map(str, argv)),
                        cwd=str(cwd),
                        exit_code=child.returncode,
                        timed_out=timed_out,
                        wall_s=time.monotonic() - started,
                        log_sha256=sha(evidence / (name + ".log")),
                    )
                )
                save(evidence / "RECEIPT.json", receipt)
            print(name, "exit", child.returncode, flush=True)
            if fail:
                require(
                    not timed_out and child.returncode == 0,
                    name + " failed; evidence retained; no automatic retry",
                )
            return not timed_out and child.returncode == 0

        archive = evidence / "source.tar"
        with archive.open("xb") as stream:
            subprocess.run(
                ["git", "-C", str(args.repo), "archive", args.commit],
                stdout=stream,
                check=True,
                timeout=30,
            )
        source = evidence / "source"
        source.mkdir()
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        helpers = source / "docs/research/tracked_ema"
        require(
            sha(__file__) == sha(helpers / "validate.py"),
            "Validator is not from the specified commit",
        )
        receipt["archive_sha256"] = sha(archive)
        runtime = args.output / ("runtime-" + args.commit)
        python = runtime / "env/bin/python"
        candidate_before = None
        original_before = None
        phases_passed = False
        try:
            require(
                YAML_STUB_WHEEL.is_file() and sha(YAML_STUB_WHEEL) == YAML_STUB_SHA256,
                "Exact cached types-PyYAML wheel unavailable; no downloads",
            )
            command(
                "original-identity-before",
                [BASE_PYTHON, "-I", "-B", helpers / "identity.py"],
            )
            original_before = read(evidence / "original-identity-before.log")
            for name, version in PINNED.items():
                require(
                    original_before["packages"][name]["version"] == version,
                    "Missing exact offline dependency: " + name,
                )
            require(
                original_before["packages"]["torch"]["version"].endswith("+cpu"),
                "Expected retained CPU Torch",
            )
            if runtime.exists():
                install = read(runtime / "INSTALL_RECEIPT.json")
                require(
                    install["commit"] == args.commit
                    and install["tree"] == args.tree
                    and sha(install["wheel"]) == install["wheel_sha256"],
                    "Existing runtime incomplete or changed",
                )
            else:
                runtime.mkdir()
                command(
                    "create-small-overlay",
                    [
                        BASE_PYTHON,
                        "-I",
                        "-B",
                        "-m",
                        "venv",
                        "--without-pip",
                        runtime / "env",
                    ],
                )
                site = runtime / "env/lib/python3.14/site-packages"
                # Explicit read-only layers, recorded and rehashed before/after. No Torch copy/install.
                overlay = BASE_PYTHON.parent.parent / "lib/python3.14/site-packages"
                dependency_paths = [
                    str(overlay),
                    *(overlay / "frozen_dependencies.pth").read_text().splitlines(),
                ]
                (site / "frozen_dependencies.pth").write_text(
                    "\n".join(dependency_paths) + "\n"
                )
                command(
                    "build-chipiron-only",
                    [
                        BASE_PYTHON,
                        "-I",
                        "-B",
                        "-m",
                        "build",
                        "--wheel",
                        "--no-isolation",
                        "--outdir",
                        runtime / "dist",
                        source,
                    ],
                    timeout=600,
                )
                wheels = list((runtime / "dist").glob("*.whl"))
                require(len(wheels) == 1, "Expected exactly one candidate wheel")
                wheel = wheels[0]
                command(
                    "install-chipiron-only",
                    [
                        python,
                        "-I",
                        "-B",
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--no-deps",
                        "--no-compile",
                        "--ignore-installed",
                        "--target",
                        site,
                        wheel,
                    ],
                )
                # mypy's --python-executable discovers stubs in the candidate
                # overlay, not in the separate tool venv. Keep frozen deps intact.
                command(
                    "install-cached-typecheck-stubs",
                    [
                        python,
                        "-I",
                        "-B",
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--no-deps",
                        "--no-compile",
                        "--ignore-installed",
                        "--target",
                        site,
                        YAML_STUB_WHEEL,
                    ],
                )
                install = dict(
                    commit=args.commit,
                    tree=args.tree,
                    wheel=str(wheel),
                    wheel_sha256=sha(wheel),
                    frozen_dependency_paths=dependency_paths,
                    typing_stub_wheel=str(YAML_STUB_WHEEL),
                    typing_stub_sha256=YAML_STUB_SHA256,
                )
                save(runtime / "INSTALL_RECEIPT.json", install)
            receipt["install"] = install
            require(
                install["typing_stub_sha256"] == YAML_STUB_SHA256,
                "Candidate typecheck stubs changed",
            )
            with zipfile.ZipFile(YAML_STUB_WHEEL) as stubs:
                for name in stubs.namelist():
                    if name.startswith("yaml-stubs/") and not name.endswith("/"):
                        require(
                            stubs.read(name)
                            == (
                                runtime / "env/lib/python3.14/site-packages" / name
                            ).read_bytes(),
                            "Installed typecheck stub differs: " + name,
                        )
            command("pip-check", [python, "-I", "-B", "-m", "pip", "check"])
            command(
                "candidate-identity-before",
                [python, "-I", "-B", helpers / "identity.py"],
            )
            candidate_before = read(evidence / "candidate-identity-before.log")
            for name in original_before["packages"]:
                if name != "chipiron":
                    require(
                        candidate_before["packages"][name]
                        == original_before["packages"][name],
                        "Dependency changed: " + name,
                    )
            installed = Path(candidate_before["packages"]["chipiron"]["root"])
            require(
                installed.is_relative_to(runtime),
                "Chipiron import does not use candidate wheel",
            )
            with zipfile.ZipFile(install["wheel"]) as wheel:
                for name in wheel.namelist():
                    if name.startswith("chipiron/") and not name.endswith("/"):
                        require(
                            wheel.read(name) == (installed.parent / name).read_bytes(),
                            "Installed wheel bytes differ: " + name,
                        )
            for path in (source / "src/chipiron").rglob("*.py"):
                require(
                    path.read_bytes()
                    == (
                        installed / path.relative_to(source / "src/chipiron")
                    ).read_bytes(),
                    "Installed source differs: " + str(path),
                )
            receipt["installed_source_verified"] = True
            chosen = {
                "all": ["focused", "regressions", "checks"],
                "remaining": ["checks", "entrypoint-fix", "regressions"],
            }.get(args.phase, [args.phase])
            for phase in chosen:
                if phase in (
                    "focused",
                    "regressions",
                    "regression-fix",
                    "entrypoint-fix",
                    "evidence-revision",
                ):
                    targets = {
                        "focused": FOCUSED,
                        "regressions": REGRESSIONS,
                        "regression-fix": REGRESSION_FIX,
                        "entrypoint-fix": ENTRYPOINT_FIX,
                        "evidence-revision": EVIDENCE_REVISION,
                    }[phase]
                    command(
                        phase,
                        [
                            python,
                            "-B",
                            "-m",
                            "pytest",
                            "-p",
                            "ci_test_metrics",
                            "-n",
                            "1",
                            "--dist=loadfile",
                            "--basetemp=" + str(evidence / "tmp" / phase),
                            "-o",
                            "cache_dir=" + str(evidence / "cache" / phase),
                            "--junitxml=" + str(evidence / (phase + "-junit.xml")),
                            "--cov-report=json:"
                            + str(evidence / (phase + "-coverage.json")),
                            *targets,
                        ],
                        cwd=source,
                        timeout=2400,
                        extra={
                            "PYTHONPATH": os.pathsep.join(
                                map(str, [source, source / "scripts"])
                            ),
                            "CI_TEST_METRICS_OUTPUT": str(
                                evidence / (phase + "-test-identities.json")
                            ),
                            "COVERAGE_FILE": str(evidence / (phase + ".coverage")),
                        },
                    )
                elif phase == "checks":
                    # The official entrypoint sets __rootDirectory, which is
                    # required to find bundled typeshed. Do not call dist/pyright.js.
                    pyright_entry = (
                        args.tool_env
                        / "lib/python3.14/site-packages/pyright/dist/index.js"
                    )
                    stdlib = pyright_entry.parent / "dist/typeshed-fallback/stdlib"
                    stub_names = (
                        "builtins.pyi",
                        "sys/__init__.pyi",
                        "collections/abc.pyi",
                    )
                    require(
                        Path("/usr/bin/node").is_file()
                        and pyright_entry.is_file()
                        and (pyright_entry.parent / "dist/pyright.js").is_file()
                        and all((stdlib / name).is_file() for name in stub_names),
                        "Local Pyright entrypoint or bundled stdlib missing; no npm fallback",
                    )
                    require(
                        read(pyright_entry.parent / "package.json")["version"]
                        == "1.1.414",
                        "Bundled Pyright version differs",
                    )
                    receipt["pyright_bootstrap"] = dict(
                        entrypoint=str(pyright_entry),
                        entrypoint_sha256=sha(pyright_entry),
                        typeshed_stdlib=str(stdlib),
                        stub_sha256={name: sha(stdlib / name) for name in stub_names},
                    )
                    command(
                        "tool-versions",
                        [
                            args.tool_env / "bin/python",
                            "-I",
                            "-B",
                            "-c",
                            'import json,importlib.metadata as m; print(json.dumps({n:m.version(n) for n in ("ruff","mypy","pyright","pylint")}))',
                        ],
                    )
                    tool_versions = read(evidence / "tool-versions.log")
                    expected_tools = {
                        "ruff": "0.17.6",
                        "mypy": "2.4.1",
                        "pyright": "1.1.414",
                        "pylint": "4.1.4",
                    }
                    receipt["tool_versions"] = tool_versions
                    require(
                        tool_versions == expected_tools,
                        "Exact static toolchain unavailable: expected "
                        + str(expected_tools)
                        + "; found "
                        + str(tool_versions)
                        + "; no downloads or substitutions",
                    )
                    # Collect all independent diagnostics once, rather than one failure per owner invocation.
                    results = []
                    for name, argv in (
                        (
                            "ruff-format",
                            [args.tool_env / "bin/ruff", "format", "--check", "."],
                        ),
                        ("ruff-check", [args.tool_env / "bin/ruff", "check", "."]),
                        (
                            "mypy",
                            [
                                args.tool_env / "bin/mypy",
                                "--strict",
                                "--cache-dir",
                                evidence / "cache/mypy",
                                "--python-executable",
                                python,
                                "src/chipiron",
                            ],
                        ),
                        (
                            "pyright",
                            [
                                "/usr/bin/node",
                                pyright_entry,
                                "--pythonpath",
                                python,
                                "src/chipiron",
                            ],
                        ),
                        (
                            "pylint",
                            [
                                python,
                                "-B",
                                "-c",
                                (
                                    "import sys; sys.path.insert(0,sys.argv.pop(1)); "
                                    "import importlib.metadata as m; "
                                    "assert m.version('pylint') == '4.1.4'; "
                                    "from pylint import run_pylint; run_pylint()"
                                ),
                                str(args.tool_env / "lib/python3.14/site-packages"),
                                "src/chipiron",
                            ],
                        ),
                    ):
                        results.append(
                            command(
                                name,
                                argv,
                                cwd=source,
                                timeout=600,
                                fail=False,
                                extra={"PYLINTHOME": str(evidence / "cache/pylint")},
                            )
                        )
                    require(
                        all(results),
                        "Static diagnostics failed; inspect each retained log",
                    )
                else:
                    command(
                        "benchmark",
                        [
                            python,
                            "-B",
                            helpers / "measure.py",
                            evidence / "measurements",
                            *(["--scope", "g34"] if phase == "benchmark-g34" else []),
                        ],
                        cwd=source,
                        timeout=2400,
                        extra={
                            "PYTHONPATH": os.pathsep.join(
                                map(str, [source, source / "scripts"])
                            )
                        },
                    )
            phases_passed = True
        except BaseException as error:
            receipt["primary_error"] = repr(error)
            raise
        finally:
            identity_errors = []
            for label, interpreter, expected in (
                ("candidate", python, candidate_before),
                ("original", BASE_PYTHON, original_before),
            ):
                if expected is None:
                    continue
                ok = command(
                    label + "-identity-after",
                    [interpreter, "-I", "-B", helpers / "identity.py"],
                    fail=False,
                )
                if (
                    not ok
                    or read(evidence / (label + "-identity-after.log")) != expected
                ):
                    identity_errors.append(
                        label + " environment changed or could not be verified"
                    )
            receipt["identity_errors"] = identity_errors
            receipt["success"] = phases_passed and not identity_errors
            receipt["finished_utc"] = dt.datetime.now(dt.UTC).isoformat()
            save(evidence / "RECEIPT.json", receipt)
            if identity_errors and "primary_error" not in receipt:
                require(False, "; ".join(identity_errors))
        print(
            "Completed external validation; no FULL, remote operation or long experiment.",
            flush=True,
        )


if __name__ == "__main__":
    main()
