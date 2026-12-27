"""An incomplete static dependency proposal cannot silently acquire CI authority."""

import copy
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

package = ModuleType("impact_fixture")
package.__path__ = [str(Path(__file__).resolve().parents[2] / "scripts")]
sys.modules[package.__name__] = package
impact = importlib.import_module("impact_fixture.ci_test_impact")
gate = importlib.import_module("impact_fixture.ci_validation")
pytestmark = pytest.mark.fast


def test_reverse_imports_keeps_old_edges_packages_and_shared_helpers() -> None:
    """The second fixture consumer and a removed import remain possible dependents."""
    before = {
        "src/demo/__init__.py": "",
        "src/demo/value.py": "VALUE = 1",
        "src/demo/helper.py": "from .value import VALUE",
        "tests/fixture.py": "from demo import helper",
        "tests/test_first.py": "from tests.fixture import shared",
        "tests/test_second.py": "from tests.fixture import shared",
        "tests/test_other.py": "assert True",
    }
    after = before | {"src/demo/helper.py": "VALUE = 2"}
    affected, opaque = impact.impacted_files(before, after, {"src/demo/value.py"})
    assert affected == set(before) - {"src/demo/__init__.py", "tests/test_other.py"}
    assert not opaque
    affected, _ = impact.impacted_files(before, after, {"src/demo/__init__.py"})
    assert "tests/test_second.py" in affected


def test_dynamic_and_unparseable_python_is_explicitly_unknown() -> None:
    """No empty dependency set can be mistaken for proof of independence."""
    _, unknown = impact.reverse_imports({
        "tests/test_dynamic.py": "__import__(name)",
        "tests/test_bad.py": "from",
    })
    assert unknown == ["tests/test_bad.py", "tests/test_dynamic.py"]


@pytest.fixture
def evidence(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Supply complete tiny selection with reporter phases and worker views."""
    monkeypatch.setattr(gate, "pedantic_plan", lambda: {"seconds_by_nodeid": {}})
    nodes = ["tests/test_first.py::test_a", "tests/test_second.py::test_b"]
    reference = {
        "selected_ids": nodes,
        "pedantic_ids": [],
        "deselected_ids": [],
        "profile": "pedantic",
        "collect_only": True,
        "exit_code": 0,
        "reports": [],
        "shard": None,
    }
    worker = {
        "selected": nodes,
        "deselected": [],
        "profile": "normal",
        "pedantic_ids": [],
    }
    metrics = {
        **reference,
        "profile": "normal",
        "collect_only": False,
        "execution_errors": [],
        "worker_collections": {"gw0": worker, "gw1": copy.deepcopy(worker)},
        "reports": [
            {"nodeid": node, "phase": phase, "outcome": "passed", "duration": 1.0}
            for node in nodes
            for phase in ("setup", "call", "teardown")
        ],
    }
    return {
        "profile": "normal",
        "reference": reference,
        "lanes": {"full-0": {"metrics": metrics}},
    }


def test_unknown_changes_keep_broad_guard_and_reject_incomplete_evidence(
    evidence: dict[str, Any],
) -> None:
    """Static zero hits never authorize skipping unknown shell or native consumers."""
    result = impact.compare({}, {}, [("M", "scripts/launcher.sh")], evidence)
    assert result["authority"] == "advisory_only"
    assert not result["complete_qualification"]
    assert result["candidate_collection_required"]
    assert result["static_candidate_ids"] == []
    assert result["proposed_selected_ids"] == evidence["reference"]["selected_ids"]
    assert result["proposed_phase_seconds"] == 6
    evidence["lanes"]["full-0"]["metrics"]["reports"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        impact.compare({}, {}, [("M", "scripts/launcher.sh")], evidence)


def test_new_test_and_opaque_import_cannot_be_reported_as_verified(
    evidence: dict[str, Any],
) -> None:
    """The old inventory never establishes coverage of a new test or hidden caller."""
    result = impact.compare(
        {},
        {"tests/test_new.py": "__import__(plugin)"},
        [("A", "tests/test_new.py")],
        evidence,
    )
    assert result["broad_fallback"]
    assert result["unobserved_changed_test_files"] == ["tests/test_new.py"]
    assert result["opaque_python_files"] == ["tests/test_new.py"]


def test_prose_still_needs_verification(evidence: dict[str, Any]) -> None:
    """Existing reviewed prose scope must not be inferred from a filename alone."""
    change = [("M", "docs/testing.md")]
    assert impact.compare({}, {}, change, evidence)["broad_fallback"]
    result = impact.compare({}, {}, change, evidence, verified_prose=True)
    assert result["proposed_selected_ids"] == []
    assert not result["complete_qualification"]


def test_cli_uses_cumulative_evidence_base_and_refuses_last_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence: dict[str, Any]
) -> None:
    """Two unverified commits stay in scope; HEAD~1 is not an evidence baseline."""
    monkeypatch.chdir(tmp_path)

    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    run("init", "-q")
    run("config", "user.name", "CI fixture")
    run("config", "user.email", "fixture@example.invalid")
    (tmp_path / "one.py").write_text("FIRST = 1\n")
    (tmp_path / "two.py").write_text("SECOND = 1\n")
    run("add", ".")
    run("update-index", "--chmod=+x", "one.py")
    run("commit", "-qm", "baseline")
    base = run("rev-parse", "HEAD")
    evidence.update(complete=True, source={"tree": run("rev-parse", "HEAD^{tree}")})
    receipt = tmp_path / "evidence.json"
    receipt.write_text(json.dumps(evidence))
    for path in ("one.py", "two.py"):
        (tmp_path / path).write_text("CHANGED = 2\n")
        run("commit", "-qam", path)
    output = tmp_path / "result.json"
    command = [
        "ci_test_impact",
        "--qualification",
        str(receipt),
        "--baseline",
        base,
        "--candidate",
        "HEAD",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", command)
    impact.main()
    result = json.loads(output.read_text())
    assert result["changes"] == [["M", "one.py"], ["M", "two.py"]]
    assert impact.snapshot(base) == {"one.py": "FIRST = 1\n", "two.py": "SECOND = 1\n"}
    saved = output.read_bytes()
    command[4] = "HEAD~1"
    with pytest.raises(ValueError, match="Baseline must match"):
        impact.main()
    assert output.read_bytes() == saved
