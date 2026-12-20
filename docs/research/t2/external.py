"""Owner-run offline installation and validation. Never downloads dependencies."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

BASE = Path("/home/pompote/oldata/victor/audits/chipiron-anemone050-g34-20261211/env")
DONORS = [
    BASE / "lib/python3.14/site-packages",
    Path(
        "/home/pompote/oldata/victor/morpion-progressive-7200s-200k-pr165-20261210/prepared/after/env/lib/python3.14/site-packages"
    ),
]
TOOLS = Path("/home/pompote/oldata/victor/chipiron-static-pinned-20261217/env")
ANEMONE_WHEEL = Path(
    "/home/pompote/oldata/victor/audits/anemone-release-0.6.0-20261219/public-01/algorhino_anemone-0.6.0-py3-none-any.whl"
)
ANEMONE_SHA256 = "3762f0bff71cfdd910f32d847d34eb3139e7f7afe5a2c3ae18950aef69a70c86"
TOX_SITE = Path("/home/pompote/oldata/victor/ci-tools/tox-4.67.16/site-packages")
TOX_PYTHON = Path(
    "/home/pompote/oldata/victor/python314-chipiron-20261028/venv/bin/python"
)
REPO = Path(__file__).resolve().parents[3]
FOCUSED = [
    "tests/environments/test_morpion_scientific_dependencies.py",
    "tests/environments/test_morpion_reachable_evidence.py",
    "tests/maintenance/test_scientific_ci.py",
    "tests/environments/test_morpion_t2_ema_integration.py",
    "tests/environments/test_morpion_t2_ema_parity.py",
    "tests/environments/test_morpion_tracked_ema.py",
    "tests/learning/supervised/test_value_supervision.py",
    "tests/environments/test_morpion_value_supervision.py",
    "tests/environments/test_morpion_representative_sampling.py",
    "tests/environments/test_morpion_objective_promotion.py",
    "tests/environments/test_morpion_t2_recipe.py",
    "tests/environments/test_morpion_t2_observer.py",
    "tests/environments/test_morpion_shared_preparation.py",
    "tests/environments/test_morpion_prepared_dataset.py",
]
REGRESSIONS = [
    "tests/environments/test_morpion_prediction_origin_writes.py",
    "tests/environments/test_morpion_progressive_activation.py",
    "tests/environments/test_morpion_model_activation_crashes.py",
    "tests/environments/test_morpion_activation_publication_overlap.py",
    "tests/environments/test_morpion_rolling_reevaluation.py",
    "tests/learning/supervised",
    "tests/learning/test_chess_supervised_batch_common_kernel.py",
    "tests/environments/test_morpion_reachable_evidence.py",
    "tests/environments/test_morpion_continual_training.py",
    "tests/environments/test_morpion_bootstrap_config.py",
    "tests/environments/test_morpion_closed_scientific_snapshot.py",
    "tests/environments/test_morpion_streaming_dataset.py",
    "tests/environments/test_morpion_flat_tensor_cache.py",
    "tests/environments/test_morpion_entity_token_cache.py",
    "tests/environments/test_morpion_relational_entity_token_cache.py",
    "tests/environments/test_morpion_training_recovery.py",
    "tests/environments/test_morpion_continual_publication.py",
    "tests/environments/test_morpion_continuous_runtime.py",
    "tests/environments/test_morpion_continuous_publication.py",
    "tests/environments/test_morpion_state_split_cache.py",
    "tests/environments/test_morpion_shared_preparation.py",
    "tests/environments/test_morpion_target_policy.py",
    "tests/environments/test_morpion_progressive_default.py",
    "tests/environments/test_morpion_t2_recipe.py",
    "tests/environments/test_morpion_prepared_dataset.py",
]


def sha(path: Path) -> str:
    """Record exact bytes of an artifact."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path: Path, value: Any) -> None:
    """Persist a structured external receipt."""
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def offline_tox(evidence: Path) -> Path:
    """Use retained Tox 4.67.16 with its existing dependency base, without installs."""
    assert TOX_PYTHON.is_file(), "Retained Tox dependency interpreter is missing"
    for package, version in (("tox", "4.67.16"), ("python_discovery", "1.9.0")):
        metadata = TOX_SITE / f"{package}-{version}.dist-info/METADATA"
        assert (
            metadata.is_file()
            and f"Version: {version}" in metadata.read_text().splitlines()
        ), f"Retained {package} {version} is missing; do not download it"
    folder = evidence / "tool-bin"
    folder.mkdir()
    launcher = folder / "tox"
    launcher.write_text(
        f"#!/usr/bin/env -S {TOX_PYTHON} -I -B\n"
        "import sys\n"
        f"sys.path.insert(0, {str(TOX_SITE)!r})\n"
        "from tox.run import run\n"
        "sys.exit(run())\n"
    )
    launcher.chmod(0o755)
    save(
        evidence / "tox-identity.json",
        {
            "python": str(TOX_PYTHON),
            "site": str(TOX_SITE),
            "launcher_sha256": sha(launcher),
            "files": {
                str(path.relative_to(TOX_SITE)): sha(path)
                for path in TOX_SITE.rglob("*")
                if path.is_file()
                and (path.suffix == ".py" or path.name in {"METADATA", "RECORD"})
            },
        },
    )
    return launcher


def identity(source: Path) -> None:
    """Assert installed Chipiron bytes, then record exact shared dependencies."""
    import importlib
    import importlib.metadata

    import chipiron

    actual = Path(chipiron.__file__).parent
    expected = Path(source) / "src/chipiron"

    def files(root: Path) -> dict[str, str]:
        return {str(p.relative_to(root)): sha(p) for p in root.rglob("*.py")}

    assert files(actual) == files(expected), "Installed Chipiron/source mismatch"
    result = {
        "python": sys.version,
        "executable": sys.executable,
        "chipiron_path": str(actual),
        "sources": {},
    }
    for package in ("chipiron", "anemone", "coral", "atomheart", "valanga", "parsley"):
        module = importlib.import_module(package)
        root = Path(module.__file__).parent
        result["sources"][package] = {"path": str(root), "files": files(root)}
    result["packages"] = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "numpy",
            "pandas",
            "algorhino-anemone",
            "atomheart",
            "valanga",
            "algorhino-coral",
            "parsley-coco",
        )
    }
    result["distribution_records"] = {}
    for name in result["packages"]:
        distribution = importlib.metadata.distribution(name)
        result["distribution_records"][name] = {
            key: hashlib.sha256(value.encode()).hexdigest()
            if value is not None
            else None
            for key in ("RECORD", "METADATA", "direct_url.json")
            for value in (distribution.read_text(key),)
        }
    assert result["packages"]["algorhino-anemone"] == "0.6.0"
    assert result["packages"]["atomheart"] == "0.3.2"
    # Bind the imported dependency to the public wheel, not just its version.
    assert sha(ANEMONE_WHEEL) == ANEMONE_SHA256
    anemone_root = Path(result["sources"]["anemone"]["path"])
    assert anemone_root.is_relative_to(Path(sys.prefix)), "Use the isolated wheel"
    with zipfile.ZipFile(ANEMONE_WHEEL) as wheel:
        expected_anemone = {
            name.removeprefix("anemone/"): hashlib.sha256(wheel.read(name)).hexdigest()
            for name in wheel.namelist()
            if name.startswith("anemone/") and not name.endswith("/")
        }
    assert {
        str(path.relative_to(anemone_root)): sha(path)
        for path in anemone_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    } == expected_anemone, "Installed Anemone differs from the public wheel"
    distribution = importlib.metadata.distribution("algorhino-anemone")
    installed_artifact = json.loads(distribution.read_text("direct_url.json") or "{}")
    assert (
        installed_artifact.get("archive_info", {}).get("hashes", {}).get("sha256")
        == ANEMONE_SHA256
    ), "Installed Anemone artifact hash differs from the public wheel"
    from anemone.evidence import recursive_estimates

    assert callable(recursive_estimates)
    result["anemone_wheel"] = {
        "path": str(ANEMONE_WHEEL),
        "sha256": ANEMONE_SHA256,
        "installed_artifact": installed_artifact,
        "members_verified": len(expected_anemone),
        "recursive_estimates": recursive_estimates.__module__,
    }
    print(json.dumps(result, sort_keys=True))


def main() -> None:
    """Execute a single owner-selected phase and retain exit evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "setup",
            "focused",
            "parity",
            "regressions",
            "checks",
            "full",
            "cohort",
            "identity",
        ],
    )
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        choices=(1, 2),
        default=1,
        help="FULL pytest workers; two uses the repository's CI file scheduling",
    )
    args = parser.parse_args()
    if args.workers != 1 and args.phase != "full":
        parser.error("Parallel workers apply only to FULL qualification")
    runtime = args.runtime.resolve()
    if args.phase == "identity":
        identity(runtime / "source")
        return
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    tree = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    assert not subprocess.check_output([
        "git",
        "-C",
        str(REPO),
        "status",
        "--porcelain",
    ]), "Commit the reviewed candidate first"
    if args.phase == "setup":
        runtime.mkdir(parents=True, exist_ok=False)
    else:
        installed = json.loads((runtime / "INSTALL.json").read_text())
        assert installed["commit"] == commit and installed["tree"] == tree, (
            "Runtime belongs to another candidate"
        )
    evidence = Path(tempfile.mkdtemp(prefix=args.phase + "-", dir=runtime))
    receipt = {
        "commit": commit,
        "tree": tree,
        "phase": args.phase,
        "commands": [],
        "success": False,
        "offline": True,
        "pytest_workers": args.workers,
    }
    save(evidence / "RECEIPT.json", receipt)
    print(evidence, flush=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith((
            "PYTHON",
            "CHIPIRON_",
            "MORPION_",
            "PYTEST_",
            "CI_TEST_",
            "COVERAGE_",
        ))
    }
    env.update(
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CHIPIRON_TEST_INSTALLED="1",
        CHIPIRON_TEST_SOURCE_REPOSITORY=str(REPO),
        QT_QPA_PLATFORM="offscreen",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
    )
    for variable, folder in [
        ("TMPDIR", "tmp"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("CHIPIRON_OUTPUT_DIR", "output"),
    ]:
        path = evidence / folder
        path.mkdir()
        env[variable] = str(path)
    source = runtime / "source"
    python = runtime / "env/bin/python"
    failed_checks: list[str] = []

    def command(
        name: str,
        argv: list[str | Path],
        cwd: Path | None = None,
        *,
        collect_failure: bool = False,
    ) -> None:
        start = time.monotonic()
        log = evidence / (name + ".log")
        with log.open("x") as stream:
            result = subprocess.run(
                list(map(str, argv)),
                cwd=cwd or evidence,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        receipt["commands"].append({
            "name": name,
            "argv": list(map(str, argv)),
            "cwd": str(cwd or evidence),
            "exit_code": result.returncode,
            "seconds": time.monotonic() - start,
            "log_sha256": sha(log),
        })
        save(evidence / "RECEIPT.json", receipt)
        (evidence / (name + ".exit")).write_text(str(result.returncode) + "\n")
        if collect_failure and result.returncode != 0:
            failed_checks.append(name)
            receipt["failed_checks"] = list(failed_checks)
            save(evidence / "RECEIPT.json", receipt)
            return
        assert result.returncode == 0, (
            f"{name} failed; inspect {log}. No retry or download."
        )

    try:
        if args.phase in ("regressions", "full"):
            assert shutil.disk_usage(runtime).free >= 48 * 1024**3, (
                "Need 48 GiB free for native fixture reservation guards; preserve historical artifacts"
            )
        if args.phase == "full":
            tox = offline_tox(evidence)
            env["PATH"] = str(tox.parent) + os.pathsep + env.get("PATH", "")
            receipt["tox_cli"] = {
                "path": str(tox),
                "sha256": sha(tox),
                "identity_sha256": sha(evidence / "tox-identity.json"),
            }
        if args.phase == "setup":
            assert all(p.is_dir() for p in DONORS), (
                "A frozen dependency donor is missing"
            )
            assert sha(ANEMONE_WHEEL) == ANEMONE_SHA256, "Wrong public wheel"
            archive = runtime / "source.tar"
            with archive.open("xb") as stream:
                subprocess.run(
                    ["git", "-C", str(REPO), "archive", commit],
                    stdout=stream,
                    check=True,
                )
            source.mkdir()
            with tarfile.open(archive) as tar:
                tar.extractall(source, filter="data")
            command(
                "create-overlay",
                [
                    BASE / "bin/python",
                    "-I",
                    "-B",
                    "-m",
                    "venv",
                    "--without-pip",
                    runtime / "env",
                ],
            )
            site = runtime / "env/lib/python3.14/site-packages"
            (site / "t2_frozen_dependencies.pth").write_text(
                # addsitedir also processes donor startup hooks. Merely adding
                # paths loses coverage's subprocess startup .pth hook.
                "import site; "
                + "; ".join(f"site.addsitedir({str(p)!r})" for p in DONORS)
                + "\n"
            )
            command(
                "install-public-anemone-only",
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
                    ANEMONE_WHEEL,
                ],
            )
            command(
                "build-chipiron-only",
                [
                    BASE / "bin/python",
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
            )
            wheels = list((runtime / "dist").glob("chipiron-*.whl"))
            assert len(wheels) == 1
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
                    wheels[0],
                ],
            )
            stubs = Path(
                "/home/pompote/oldata/victor/chipiron-c6-local-wheelhouse/types_pyyaml-6.0.12.20260906-py3-none-any.whl"
            )
            assert (
                sha(stubs)
                == "bca893ff0d51df5c9053137d5d0e6ccd36e939a196356f1d5c16372422f5137b"
            )
            command(
                "install-local-stubs",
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
                    stubs,
                ],
            )
            command("pip-check", [python, "-I", "-B", "-m", "pip", "check"])
            receipt.update(
                wheel_sha256=sha(wheels[0]),
                archive_sha256=sha(archive),
                donors=list(map(str, DONORS)),
                anemone_version="0.6.0",
                anemone_wheel=str(ANEMONE_WHEEL),
                anemone_wheel_sha256=ANEMONE_SHA256,
            )
        command(
            "identity-before",
            [
                python,
                "-I",
                "-B",
                source / "docs/research/t2/external.py",
                "identity",
                "--runtime",
                runtime,
            ],
        )
        if args.phase == "parity":
            # Reuse the qualified T2 wheel read-only; all new files belong here.
            baseline = Path(
                "/home/pompote/oldata/victor/experiments/t2-20261217/runtime-qualified-12"
            )
            qualification = Path(
                "/home/pompote/oldata/victor/audits/chipiron-t2-representative-20261217/qualified-ade6d8be/QUALIFICATION.json"
            )
            qualified = json.loads(qualification.read_text())
            assert qualified["success"] and qualified["qualification"] == "FULL"
            assert qualified["commit"] == "ade6d8be0a200cac0386c2c6178213d1a3b26781"
            assert qualified["tree"] == "5ae258aa65ef1ef4dfc38e5204166c944ab3d573"
            assert (
                json.loads((baseline / "INSTALL.json").read_text())["commit"]
                == qualified["commit"]
            )
            receipt["baseline_qualification"] = {
                "path": str(qualification),
                "sha256": sha(qualification),
            }
            base_python = baseline / "env/bin/python"
            base_identity = [
                base_python,
                "-I",
                "-B",
                baseline / "source/docs/research/t2/external.py",
                "identity",
                "--runtime",
                baseline,
            ]
            command("baseline-identity-before", base_identity)
            baseline_environment = json.loads(
                (evidence / "baseline-identity-before.log").read_text()
            )
            integrated_environment = json.loads(
                (evidence / "identity-before.log").read_text()
            )
            # The frozen qualified T2 baseline remains on 0.5.0. Only Anemone
            # changes; keep every other dependency byte/metadata identity exact.
            assert baseline_environment["packages"]["algorhino-anemone"] == "0.5.0"
            assert integrated_environment["packages"]["algorhino-anemone"] == "0.6.0"
            for field in ("packages", "distribution_records"):
                assert {
                    key: value
                    for key, value in baseline_environment[field].items()
                    if key != "algorhino-anemone"
                } == {
                    key: value
                    for key, value in integrated_environment[field].items()
                    if key != "algorhino-anemone"
                }
            for package in baseline_environment["sources"]:
                if package not in {"chipiron", "anemone"}:
                    assert (
                        baseline_environment["sources"][package]
                        == integrated_environment["sources"][package]
                    )
            outputs = {}
            for label, interpreter in (
                ("baseline", base_python),
                ("integrated", python),
            ):
                destination = evidence / label
                destination.mkdir()
                for variable in ("CHIPIRON_OUTPUT_DIR", "XDG_CACHE_HOME", "TMPDIR"):
                    folder = destination / variable.lower()
                    folder.mkdir()
                    env[variable] = str(folder)
                env["T2_VALIDATION_EVIDENCE_DIR"] = str(destination / "native-evidence")
                env["CI_TEST_METRICS_OUTPUT"] = str(
                    destination / "test-identities.json"
                )
                env["COVERAGE_FILE"] = str(destination / ".coverage")
                command(
                    label + "-parity",
                    [
                        interpreter,
                        "-I",
                        "-B",
                        "-c",
                        "import sys; sys.path.insert(0,sys.argv.pop(1)); import pytest; raise SystemExit(pytest.main(sys.argv[1:]))",
                        source / "scripts",
                        "-p",
                        "ci_test_metrics",
                        "-q",
                        "tests/environments/test_morpion_t2_ema_parity.py",
                        "tests/environments/test_morpion_objective_promotion.py::test_native_current_population_promotion_and_receipts[D]",
                        "--junitxml=" + str(destination / "junit.xml"),
                        "--basetemp=" + str(destination / "pytest-tmp"),
                        "-o",
                        "cache_dir=" + str(destination / "pytest-cache"),
                        "--cov-report=json:" + str(destination / "coverage.json"),
                    ],
                    cwd=source,
                )
                native = destination / "native-evidence"
                promotion = json.loads((native / "promotion-D.json").read_text())
                outputs[label] = {
                    "training": json.loads(
                        (native / "mlp-d-alpha1-oracle.json").read_text()
                    ),
                    "promotion_losses": promotion["losses"],
                    "decision": promotion["continual_decision"]["decision"],
                    "validation_count": promotion["current_population"][
                        "validation_count"
                    ],
                    "train_count": promotion["current_population"]["train_count"],
                }
            command("baseline-identity-after", base_identity)
            assert (evidence / "baseline-identity-before.log").read_bytes() == (
                evidence / "baseline-identity-after.log"
            ).read_bytes()
            save(evidence / "PARITY.json", outputs)
            assert outputs["baseline"] == outputs["integrated"], (
                "Deterministic T2 alpha=1 oracle changed"
            )
        if args.phase == "cohort":
            command(
                "freeze-cohort",
                [
                    python,
                    "-I",
                    "-B",
                    source / "docs/research/t2/observe.py",
                    "freeze",
                    "--output",
                    runtime / "frozen-cohort.json",
                ],
            )
        if args.phase in ("checks", "full"):
            command(
                "tool-versions",
                [
                    TOOLS / "bin/python",
                    "-I",
                    "-B",
                    "-c",
                    "import importlib.metadata as m; expected={'ruff':'0.17.6','mypy':'2.4.1','pylint':'4.1.4','pyright':'1.1.414'}; actual={n:m.version(n) for n in expected}; print(actual); assert actual==expected",
                ],
            )
            command(
                "format",
                [TOOLS / "bin/ruff", "format", "--check", "."],
                cwd=source,
                collect_failure=True,
            )
            command(
                "ruff",
                [TOOLS / "bin/ruff", "check", "."],
                cwd=source,
                collect_failure=True,
            )
            command(
                "mypy",
                [
                    TOOLS / "bin/mypy",
                    "--strict",
                    "--cache-dir",
                    evidence / "mypy",
                    "--python-executable",
                    python,
                    "src/chipiron",
                ],
                cwd=source,
                collect_failure=True,
            )
            command(
                "pyright",
                [
                    "/usr/bin/node",
                    TOOLS / "lib/python3.14/site-packages/pyright/dist/index.js",
                    "--pythonpath",
                    python,
                    "src/chipiron",
                ],
                cwd=source,
                collect_failure=True,
            )
            command(
                "pylint",
                [
                    python,
                    "-I",
                    "-B",
                    "-c",
                    "import sys; sys.path.insert(0,sys.argv.pop(1)); from pylint import run_pylint; run_pylint()",
                    TOOLS / "lib/python3.14/site-packages",
                    "src/chipiron",
                ],
                cwd=source,
                collect_failure=True,
            )
        # Fail cheap gates before running the long installed regression suite.
        if not failed_checks and args.phase in ("focused", "regressions", "full"):
            tests = (
                FOCUSED
                if args.phase == "focused"
                else REGRESSIONS
                if args.phase == "regressions"
                else ["tests"]
            )
            assert all((source / p).exists() for p in tests), (
                "Validation inventory has a missing test path"
            )
            env["T2_VALIDATION_EVIDENCE_DIR"] = str(evidence / "native-evidence")
            env["CI_TEST_METRICS_OUTPUT"] = str(evidence / "test-identities.json")
            command(
                "pytest",
                [
                    python,
                    "-I",
                    "-B",
                    "-c",
                    "import sys; sys.path.insert(0,sys.argv.pop(1)); import pytest; raise SystemExit(pytest.main(sys.argv[1:]))",
                    source / "scripts",
                    "-p",
                    "ci_test_metrics",
                    "-q",
                    *(
                        ["-n", "2", "--dist=loadfile", "--no-loadscope-reorder"]
                        if args.workers == 2
                        else []
                    ),
                    "-m",
                    "not integration and not external_data",
                    *tests,
                    "--junitxml=" + str(evidence / "junit.xml"),
                    "--basetemp=" + str(evidence / "pytest-tmp"),
                ],
                cwd=source,
            )
        command(
            "identity-after",
            [
                python,
                "-I",
                "-B",
                source / "docs/research/t2/external.py",
                "identity",
                "--runtime",
                runtime,
            ],
        )
        assert (evidence / "identity-before.log").read_bytes() == (
            evidence / "identity-after.log"
        ).read_bytes()
        assert not failed_checks, (
            f"Static checks failed: {', '.join(failed_checks)}; inspect {evidence}. "
            "All check logs and exit codes were saved. No retry or download."
        )
        receipt["success"] = True
        if args.phase == "setup":
            save(runtime / "INSTALL.json", receipt)
    finally:
        save(evidence / "RECEIPT.json", receipt)
        (evidence / "pipeline.exit").write_text("0\n" if receipt["success"] else "1\n")


if __name__ == "__main__":
    main()
