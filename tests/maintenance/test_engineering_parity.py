"""Parity evidence must describe the exact passing execution, not a test count."""

import copy
import json
import runpy
import subprocess
import sys
import sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = runpy.run_path(str(ROOT / ".github/scripts/check_anemone_contracts.py"))
MANIFEST = json.loads((ROOT / ".github/anemone-contracts.json").read_text())
pytestmark = pytest.mark.fast


def receipt(tmp_path: Path) -> tuple[Path, dict[str, Any], list[str]]:
    """Produce explicit fixtures; actual optional execution has its own integration lane."""
    cases = CHECK["required_cases"](MANIFEST)
    suite = ET.Element("testsuite")
    for node in cases:
        module, name = node.split("::")
        ET.SubElement(
            suite, "testcase", classname=module[:-3].replace("/", "."), name=name
        )
    path = tmp_path / "report.xml"
    ET.ElementTree(suite).write(path)
    execution = {
        "exit_code": 0,
        "collect_only": False,
        "execution_errors": [],
        "selected_ids": cases.copy(),
        "deselected_ids": [],
        "reports": [
            {"nodeid": n, "phase": phase, "outcome": "passed"}
            for n in cases
            for phase in ("setup", "call", "teardown")
        ],
    }
    return path, execution, cases


def test_exact_contract_evidence_and_explicit_expansion(tmp_path: Path) -> None:
    """An intentional new case needs a reviewed identity/reason and real execution."""
    report, execution, cases = receipt(tmp_path)
    CHECK["verify_execution"](report, execution, cases)
    expanded = copy.deepcopy(MANIFEST)
    added = "tests/test_native_consumer_bridge.py::test_new_reviewed_capability"
    expanded["additions"][added] = "Owner R: new supported bridge capability"
    required = CHECK["required_cases"](expanded)
    assert set(required) == {*cases, added}
    with pytest.raises(ValueError, match="identities"):
        CHECK["verify_execution"](report, execution, required)
    expanded["additions"][added] = ""
    with pytest.raises(ValueError, match="reason"):
        CHECK["required_cases"](expanded)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "replaced",
        "extra",
        "basename",
        "skipped",
        "failure",
        "error",
    ],
)
def test_junit_refuses_count_preserving_and_origin_drift(
    tmp_path: Path, mutation: str
) -> None:
    """Wrong class origin cannot masquerade as an identical basename or passing total."""
    report, execution, cases = receipt(tmp_path)
    tree = ET.parse(report)
    root = tree.getroot()
    first = root[0]
    if mutation == "missing":
        root.remove(first)
    elif mutation == "duplicate":
        root.append(copy.deepcopy(first))
    elif mutation in {"replaced", "extra"}:
        other = copy.deepcopy(first)
        other.set("name", "test_unreviewed")
        if mutation == "replaced":
            root.remove(first)
        root.append(other)
    elif mutation == "basename":
        first.set("classname", "impostor." + first.attrib["classname"].split(".")[-1])
    else:
        ET.SubElement(first, mutation)
    tree.write(report)
    with pytest.raises(ValueError):
        CHECK["verify_execution"](report, execution, cases)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "skip",
        "setup",
        "collect",
        "nonzero",
        "selected",
        "deselected",
    ],
)
def test_execution_requires_all_passing_phases(tmp_path: Path, mutation: str) -> None:
    """JUnit alone cannot authenticate a successful setup/call/teardown."""
    report, execution, cases = receipt(tmp_path)
    if mutation == "missing":
        execution["reports"].pop()
    elif mutation == "duplicate":
        execution["reports"].append(execution["reports"][0])
    elif mutation in {"skip", "setup"}:
        execution["reports"][0]["outcome"] = (
            "skipped" if mutation == "skip" else "failed"
        )
    elif mutation == "collect":
        execution["collect_only"] = True
    elif mutation == "nonzero":
        execution["exit_code"] = 1
    elif mutation == "selected":
        execution["selected_ids"][0] = "elsewhere::test_replacement"
    else:
        execution["deselected_ids"] = [cases[0]]
    with pytest.raises(ValueError):
        CHECK["verify_execution"](report, execution, cases)


@pytest.mark.parametrize("field", ["origin", "distribution", "binary", "source", "abi"])
def test_receipt_identity_cannot_be_substituted(field: str) -> None:
    """Pinned installation, source and binary are separate evidence identities."""
    expected = dict.fromkeys(
        ("origin", "distribution", "binary", "source", "abi"), "reviewed"
    )
    CHECK["verify_binding"](expected, expected.copy())
    with pytest.raises(ValueError, match="identity"):
        CHECK["verify_binding"](expected, expected | {field: "different"})


def test_child_only_source_override_is_rejected(tmp_path: Path) -> None:
    """Reject an actual child import override even when the parent's installation passes."""
    fake = tmp_path / "anemone"
    fake.mkdir()
    (fake / "__init__.py").write_text("# same name, wrong source\n")
    expected = str(Path(sysconfig.get_path("purelib")) / "anemone/__init__.py")
    command = [
        sys.executable,
        "-I",
        "-c",
        "import json,runpy,sys; m=runpy.run_path(sys.argv[1]); sys.path.insert(0,sys.argv[2]); m['loaded_origins'](json.loads(sys.argv[3]))",
        str(ROOT / ".github/scripts/check_anemone_contracts.py"),
        str(tmp_path),
        json.dumps({"algorhino-anemone": {"origin": expected}}),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode != 0 and "Child source override" in completed.stderr


def test_optional_contracts_share_existing_integration_build() -> None:
    """Keep optional execution on the installed lane, without a second build or pin adoption."""
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yaml").read_text())
    steps = workflow["jobs"]["pytest"]["steps"]
    build = [
        s for s in steps if s.get("name") == "Build optional native scientific backend"
    ]
    contract = next(
        s
        for s in steps
        if s.get("name") == "Qualify Anemone model and bridge contracts"
    )
    assert len(build) == 1 and contract["if"] == "matrix.lane == 'integration'"
    assert "record-native" in contract["run"] and "--chipiron-source" in contract["run"]
    assert "pip install" not in contract["run"] and "cargo" not in contract["run"]
    gate = (ROOT / "scripts/ci_validation.py").read_text()
    writer = (ROOT / ".github/scripts/ci_evidence.py").read_text()
    for owned_input in ('"specs"', '"examples"', '".github/anemone-contracts.json"'):
        assert owned_input in gate and owned_input in writer
