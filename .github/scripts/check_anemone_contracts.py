"""Run optional upstream contracts with exact execution and installed identities.

This supplements the existing installed integration lane; it installs nothing.
The build receipt binds a binary to reviewed native source. Test receipts bind
whole-suite collection, every phase, JUnit and installed origins to that receipt.
They are CI evidence, not signatures against a malicious repository maintainer.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import runpy
import subprocess
import sys
import sysconfig
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
NATIVE_PATHS = (
    "rust/src",
    "rust/Cargo.toml",
    "rust/Cargo.lock",
    "bindings/python/src",
    "bindings/python/Cargo.toml",
    "bindings/python/Cargo.lock",
)
SUITES = (
    "tests/test_native_consumer_contract.py",
    "tests/test_native_consumer_bridge.py",
    "tests/test_native_entity_buffers.py",
)
CHECKER_PATHS = (
    ".github/scripts/check_anemone_contracts.py",
    ".github/scripts/scientific_ci.py",
    ".github/anemone-contracts.json",
    ".github/ci-source-contracts.json",
    ".github/ci-cpu-constraints.txt",
    "scripts/ci_test_metrics.py",
)
CHILD_NATIVE_IMPORTS: list[dict[str, str]] = []


def loaded_origins(installed: dict[str, Any]) -> dict[str, str]:
    """Check the executing interpreter's loaded modules, not just its parent's spec."""
    origins = {}
    for distribution, identity in installed.items():
        module_name = Path(identity["origin"]).parent.name
        module = importlib.import_module(module_name)
        origin = str(Path(module.__file__).resolve())
        require(origin == identity["origin"], f"Child source override: {distribution}")
        origins[distribution] = origin
    return origins


def pytest_sessionstart(session: Any) -> None:
    """Authenticate imports in the actual pytest process before optional execution."""
    del session
    expected = json.loads(Path(os.environ["ANEMONE_CONTRACT_EXPECTED"]).read_text())
    verify_binding(
        expected["installed"], installed_identity(expected["chipiron_source"])
    )
    loaded_origins(expected["installed"])

    def imported(event: str, args: tuple[Any, ...]) -> None:
        if event == "import" and args[0] == "anemone_native_consumer" and args[1]:
            from hashlib import sha256

            binary = Path(args[1]).resolve()
            require(
                str(binary) == expected["extension_path"], "Child native origin changed"
            )
            digest = sha256(binary.read_bytes()).hexdigest()
            require(
                digest == expected["native"]["sha256"], "Child native binary changed"
            )
            CHILD_NATIVE_IMPORTS.append({"origin": str(binary), "sha256": digest})

    sys.addaudithook(imported)


def pytest_sessionfinish(session: Any) -> None:
    """Retain child-side package and actual dynamic-library load evidence."""
    expected = json.loads(Path(os.environ["ANEMONE_CONTRACT_EXPECTED"]).read_text())
    actual = installed_identity(expected["chipiron_source"])
    verify_binding(expected["installed"], actual)
    origins = loaded_origins(actual)
    result = {
        "installed": actual,
        "loaded_origins": origins,
        "native_imports": CHILD_NATIVE_IMPORTS,
        "exit_code": int(session.exitstatus),
    }
    Path(os.environ["ANEMONE_CONTRACT_CHILD"]).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    require(
        bool(CHILD_NATIVE_IMPORTS),
        "No native library load observed in executing process",
    )


def require(condition: bool, message: str) -> None:
    """Keep refusal active under optimized Python too."""
    if not condition:
        raise ValueError(message)


def git(root: Path, *args: str) -> str:
    """Read exact Git objects without modifying a checkout."""
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def source(root: Path, reference: str, paths: tuple[str, ...]) -> dict[str, str]:
    """Require exact tracked bytes, including new/untracked source members."""
    require(len(reference) == 40, "Full immutable source reference required")
    require(
        git(root, "rev-parse", reference + "^{commit}") == reference, "Not a commit"
    )
    entries = git(root, "ls-tree", "-r", reference, "--", *paths).splitlines()
    expected = {line.split("\t")[1]: line.split()[2] for line in entries}
    actual = set(
        git(
            root, "ls-files", "--cached", "--others", "--exclude-standard", "--", *paths
        ).splitlines()
    )
    require(actual == set(expected), "Source membership differs from reference")
    for name, blob in expected.items():
        require(git(root, "hash-object", name) == blob, f"Source changed: {name}")
    return expected


def required_cases(manifest: dict[str, Any]) -> list[str]:
    """Expansion is explicit; arbitrary extra passing cases cannot replace required ones."""
    require(manifest["schema"] == 1, "Unsupported contract manifest")
    base, additions = manifest["required"], manifest["additions"]
    require(
        all(
            isinstance(reason, str) and reason.strip() for reason in additions.values()
        ),
        "Added cases need a reviewed reason",
    )
    cases = [*base, *additions]
    require(
        bool(base) and len(cases) == len(set(cases)), "Duplicate required identities"
    )
    require(
        all(n.partition("::")[0] in SUITES and n.partition("::")[2] for n in cases),
        "Unapproved test module",
    )
    return sorted(cases)


def verify_execution(
    report: Path, execution: dict[str, Any], required: list[str]
) -> None:
    """Reject wrong class origins, omissions, extras, repeats, skips and missing phases."""
    require(
        execution["exit_code"] == 0
        and not execution["collect_only"]
        and not execution["execution_errors"],
        "Tests did not execute successfully",
    )
    require(
        Counter(execution["selected_ids"]) == Counter(required)
        and not execution["deselected_ids"],
        "Selected identities differ",
    )
    phases = [(n, p) for n in required for p in ("setup", "call", "teardown")]
    rows = execution["reports"]
    require(
        Counter((r["nodeid"], r["phase"]) for r in rows) == Counter(phases),
        "Missing or duplicate execution phases",
    )
    require(
        all(r["outcome"] == "passed" for r in rows), "A required phase did not pass"
    )
    expected = Counter(
        (n.split("::")[0][:-3].replace("/", "."), n.split("::", 1)[1]) for n in required
    )
    observed: Counter[tuple[str, str]] = Counter()
    for case in ET.parse(report).iter("testcase"):
        key = (case.attrib["classname"], case.attrib["name"])
        require(
            not any(
                case.find(tag) is not None for tag in ("skipped", "failure", "error")
            ),
            f"Case did not pass: {key}",
        )
        observed[key] += 1
    require(observed == expected, "JUnit exact identities differ")


def installed_identity(reference: str) -> dict[str, Any]:
    """Reuse the scientific verifier's membership/hash contract, without installation."""
    ci = runpy.run_path(str(ROOT / ".github/scripts/scientific_ci.py"))
    contract = json.loads((ROOT / ".github/ci-source-contracts.json").read_text())
    require(platform.python_version() == contract["python"], "Wrong interpreter")
    ci["immutable_commit"](reference)
    site = Path(sysconfig.get_path("purelib")).resolve()
    packages = contract["packages"] | contract.get("candidate_package_overrides", {})
    result: dict[str, Any] = {}
    for distribution, package in packages.items():
        require(
            importlib.metadata.version(distribution) == package["version"],
            f"Wrong distribution: {distribution}",
        )
        spec = importlib.util.find_spec(package["module"])
        expected = site / package["module"] / "__init__.py"
        require(
            spec is not None
            and spec.origin is not None
            and Path(spec.origin).resolve() == expected,
            f"Source override: {distribution}",
        )
        ci["check_files"](site, package["files"])
        actual = {
            str(p.relative_to(site))
            for p in expected.parent.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        require(actual == set(package["files"]), f"Changed membership: {distribution}")
        result[distribution] = {
            "origin": str(expected),
            "version": package["version"],
            "files": package["files"],
        }
    spec = importlib.util.find_spec("chipiron")
    require(
        spec is not None and spec.origin == str(site / "chipiron/__init__.py"),
        "Chipiron source override",
    )
    members = ci["verify_chipiron_sources"](site, reference)
    result["chipiron"] = {
        "origin": spec.origin,
        "reference": reference,
        "version": importlib.metadata.version("chipiron"),
        "members": list(members),
    }
    # Numerical packages retain the existing CI profile, never a new tolerance/profile.
    constraints = dict(
        line.split("==", 1)
        for line in (ROOT / ".github/ci-cpu-constraints.txt").read_text().splitlines()
        if "==" in line and not line.startswith("#")
    )
    for name in ("numpy", "torch", "pytest"):
        version = importlib.metadata.version(name)
        require(
            version == constraints[name], f"Wrong numerical/test distribution: {name}"
        )
        module = importlib.util.find_spec(name)
        require(
            module is not None
            and module.origin is not None
            and "site-packages" in Path(module.origin).parts,
            f"Uninstalled numerical module: {name}",
        )
        result[name] = {
            "version": version,
            "origin": str(Path(module.origin).resolve()),
        }
    return result


def native_identity(
    root: Path,
    reference: str,
    binary: Path,
    dependency_refs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Record the just-built extension and all three independent native source owners."""
    from hashlib import sha256

    dependencies = {}
    for name in ("valanga", "atomheart"):
        sibling = root.parent / name
        ref = (
            git(sibling, "rev-parse", "HEAD")
            if dependency_refs is None
            else dependency_refs[name]
        )
        dependencies[name] = {
            "reference": ref,
            "files": source(
                sibling, ref, ("rust/src", "rust/Cargo.toml", "rust/Cargo.lock")
            ),
        }
    return {
        "source": reference,
        "files": source(root, reference, NATIVE_PATHS),
        "dependencies": dependencies,
        "sha256": sha256(binary.read_bytes()).hexdigest(),
        "abi": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def verify_binding(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    """Reject changed binary, source, ABI, distribution or import origin identities."""
    require(actual == expected, "Execution identity changed")


def main() -> None:
    """Build receipts are produced by the existing build; run mode only reads them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record-native", "run"))
    parser.add_argument("--anemone", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--native-receipt", type=Path, required=True)
    parser.add_argument("--chipiron-source")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root, binary = args.anemone.resolve(), args.binary.resolve()
    expected_native = (
        None
        if args.mode == "record-native"
        else json.loads(args.native_receipt.read_text())
    )
    refs = (
        None
        if expected_native is None
        else {
            name: data["reference"]
            for name, data in expected_native["dependencies"].items()
        }
    )
    native = native_identity(root, args.source, binary, refs)
    if args.mode == "record-native":
        args.native_receipt.write_text(json.dumps(native, indent=2) + "\n")
        return
    require(
        args.output is not None and args.chipiron_source is not None,
        "Run needs output and installed Chipiron reference",
    )
    verify_binding(expected_native, native)
    checker_head = git(ROOT, "rev-parse", "HEAD")
    checker_files = source(ROOT, checker_head, CHECKER_PATHS)
    manifest = json.loads((ROOT / ".github/anemone-contracts.json").read_text())
    required = required_cases(manifest)
    test_source = git(root, "rev-parse", "HEAD")
    test_files = source(
        root,
        test_source,
        (
            *SUITES,
            "examples/native_consumer",
            "examples/native_neural",
            "tests/controlled_search",
            "tests/dynamic_evaluation",
            "specs/fixtures",
        ),
    )
    before = installed_identity(args.chipiron_source)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report, metrics = (
        output / "anemone-contracts.xml",
        output / "anemone-execution.json",
    )
    expected_path, child_path = (
        output / "anemone-expected.json",
        output / "anemone-child.json",
    )
    expected_path.write_text(
        json.dumps(
            {
                "installed": before,
                "native": native,
                "extension_path": str(binary),
                "chipiron_source": args.chipiron_source,
            },
            indent=2,
        )
        + "\n"
    )
    environment = os.environ | {
        "PYTHONPATH": os.pathsep.join((
            str(ROOT / ".github/scripts"),
            str(ROOT / "scripts"),
            str(root),
        )),
        "PYTEST_PLUGINS": "",
        "ANEMONE_NATIVE_EXTENSION": str(binary),
        "CI_TEST_METRICS_OUTPUT": str(metrics),
        "ANEMONE_CONTRACT_EXPECTED": str(expected_path),
        "ANEMONE_CONTRACT_CHILD": str(child_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-x",
        "--disable-plugin-autoload",
        "-o",
        "addopts=",
        "--import-mode=importlib",
        "-p",
        "ci_test_metrics",
        "-p",
        "check_anemone_contracts",
        *SUITES,
        f"--junitxml={report}",
    ]
    completed = subprocess.run(command, cwd=root, env=environment, check=False)
    after = installed_identity(args.chipiron_source)
    verify_binding(before, after)
    verify_binding(native, native_identity(root, args.source, binary, refs))
    verify_binding(
        test_files,
        source(
            root,
            test_source,
            (
                *SUITES,
                "examples/native_consumer",
                "examples/native_neural",
                "tests/controlled_search",
                "tests/dynamic_evaluation",
                "specs/fixtures",
            ),
        ),
    )
    receipt = {
        "schema": 1,
        "scope": "installed-consumer; upstream test adapters only",
        "chipiron_checker_head": checker_head,
        "checker_files": checker_files,
        "native": native,
        "test_source": test_source,
        "test_files": test_files,
        "installed": before,
        "manifest": manifest,
        "command": command,
        "exit_code": completed.returncode,
    }
    (output / "anemone-identity.json").write_text(json.dumps(receipt, indent=2) + "\n")
    require(
        completed.returncode == 0, "Optional contracts failed; retain first divergence"
    )
    verify_binding(checker_files, source(ROOT, checker_head, CHECKER_PATHS))
    child = json.loads(child_path.read_text())
    verify_binding(before, child["installed"])
    require(
        child["exit_code"] == 0 and bool(child["native_imports"]),
        "Incomplete child execution identity",
    )
    verify_execution(report, json.loads(metrics.read_text()), required)
    print(f"Authenticated {len(required)} optional contract executions; {output}")


if __name__ == "__main__":
    main()
