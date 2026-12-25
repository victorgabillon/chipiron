"""Release transfers exact exhaustive evidence; it never rebuilds or reruns it."""

import base64
import csv
import hashlib
import importlib.util
import io
import shutil
import tarfile
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.maintenance.test_ci_validation import evidence as evidence
from tests.maintenance.test_ci_validation import gate
from tests.maintenance.test_scientific_ci import git as fixture_git
from tests.maintenance.test_scientific_ci import identity as identity

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.fast


@pytest.mark.parametrize(
    ("ci", "publication", "valid"),
    [
        ("tox==4.71.1 build==1.6.1", "python -m scripts.ci_release publish", True),
        ("tox==4.71.1 build==1.6.1", "tox==4.71.1 build==1.6.1", True),
        ("tox==4.71.1 build==1.6.1", "tox==4.67.2", False),
        ("tox==4.71.1 build==1.6.1", "build==1.5.0", False),
        ("tox==4.67.2 build==1.6.1", "", False),
        ("tox==4.71.1", "", False),
    ],
)
def test_toolchain_requires_builders_only_in_qualification(
    monkeypatch: pytest.MonkeyPatch, ci: str, publication: str, valid: bool
) -> None:
    """Artifact-only release needs no builders; existing pins still cannot drift."""
    spec = importlib.util.spec_from_file_location(
        "release_toolchain_fixture", ROOT / "scripts/check_toolchain_versions.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "read_text",
        lambda path: ci if path.endswith("ci.yaml") else publication,
    )
    errors: list[str] = []
    module.check_workflows({"tox": "4.71.1", "build": "1.6.1"}, errors)
    assert (not errors) == valid


@pytest.fixture
def release(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Use the real release implementation with the existing isolated CI verifier."""
    spec = importlib.util.spec_from_file_location(
        "ci_speed_fixture.ci_release", ROOT / "scripts/ci_release.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "gate", gate)
    monkeypatch.setattr(module, "INPUT", tmp_path / "inputs")
    monkeypatch.setattr(module, "OUTPUT", tmp_path / "output")
    return module


@pytest.fixture
def complete(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Any:
    """Reuse complete phase/identity fixtures under an explicit exhaustive profile."""
    monkeypatch.setenv("CHIPIRON_CI_PROFILE", "pedantic")
    return request.getfixturevalue("evidence")


@pytest.mark.parametrize(
    "fault", [None, "source", "normal", "phase", "coverage", "attempt", "artifact"]
)
def test_release_requires_exact_exhaustive_receipts(
    release: Any, complete: Any, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    """NORMAL, missing phases, source drift and changed coverage/artifacts refuse."""
    q = complete["q"]
    q["event"] = "workflow_dispatch"
    for lane in q["lanes"].values():
        lane["candidate"]["event"] = "workflow_dispatch"
    coverage = b'{"fixture":"combined"}'
    q["coverage"]["sha256"] = gate.digest(coverage)
    run = {
        "id": q["run_id"],
        "attempt": q["run_attempt"],
        "artifacts": complete["artifacts"],
    }
    monkeypatch.setattr(gate, "source_identity", lambda: complete["q"]["source"])
    if fault == "source":
        monkeypatch.setattr(
            gate, "source_identity", lambda: {**q["source"], "tree": "0" * 40}
        )
    elif fault == "normal":
        q["profile"] = "normal"
        q["full_qualification"] = False
        for lane in q["lanes"].values():
            lane["candidate"]["profile"] = "normal"
            lane["metrics"]["profile"] = "normal"
            for worker in lane["metrics"]["worker_collections"].values():
                worker["profile"] = "normal"
    elif fault == "phase":
        q["lanes"]["full-0"]["metrics"]["reports"].pop()
    elif fault == "coverage":
        coverage += b"changed"
    elif fault == "attempt":
        run["attempt"] = "2"
    elif fault == "artifact":
        run["artifacts"][0]["digest"] = "sha256:" + "0" * 64
    gate.write_json(release.INPUT / "run.json", run)
    gate.write_json(release.INPUT / "qualification/qualification.json", q)
    (release.INPUT / "qualification/full-coverage.json").write_bytes(coverage)
    if fault:
        with pytest.raises(ValueError):
            release.qualification()
    else:
        assert release.qualification() == q


@pytest.mark.parametrize("fault", [None, "head", "normal", "failed", "expired", "tag"])
def test_release_authenticates_the_actual_completed_run(
    release: Any,
    complete: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str | None,
) -> None:
    """Actual GitHub provenance is required before downloading a selected artifact."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion="0.3.0"\n')
    q = complete["q"]
    run = complete["run"]
    run.update(
        event="workflow_dispatch",
        head_sha=q["source"]["candidate"],
        updated_at=datetime.now(UTC).isoformat(),
    )
    run["repository"]["full_name"] = "victorgabillon/chipiron"
    jobs = complete["jobs"]
    for job in jobs:
        if job["name"] == "test":
            job["name"] = "pedantic"
    if fault == "head":
        run["head_sha"] = "0" * 40
    elif fault == "normal":
        next(j for j in jobs if j["name"] == "pedantic")["name"] = "test"
    elif fault == "failed":
        jobs[0]["conclusion"] = "failure"
    elif fault == "expired":
        run["updated_at"] = (datetime.now(UTC) - timedelta(days=8)).isoformat()
    monkeypatch.setattr(gate, "source_identity", lambda: q["source"])
    monkeypatch.setattr(gate, "git", lambda *_args: "")
    monkeypatch.setattr(
        gate,
        "api",
        lambda path: (
            {"total_count": len(jobs), "jobs": jobs} if "/jobs?" in path else run
        ),
    )
    name = f"ci-qualification-{q['source']['candidate']}-7-1"
    monkeypatch.setattr(
        gate, "artifacts_for", lambda _run: [{"name": name, "expired": False}]
    )
    for key, value in {
        "QUALIFICATION_RUN_ID": "7",
        "GITHUB_REPOSITORY": "victorgabillon/chipiron",
        "GITHUB_REF": "refs/tags/v0.2.4" if fault == "tag" else "refs/tags/v0.3.0",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
    }.items():
        monkeypatch.setenv(key, value)
    if fault:
        with pytest.raises(ValueError):
            release.authenticate_source()
        assert not (tmp_path / "outputs").exists()
    else:
        release.authenticate_source()
        assert (tmp_path / "outputs").read_text() == f"artifact={name}\n"


@pytest.mark.parametrize("fault", [None, "bytes", "extra", "source", "sealed"])
def test_transferred_artifacts_are_never_rebuilt(
    release: Any, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    """Both transfers preserve exact bytes; corrupt evidence never reaches output."""
    root = release.INPUT / "distributions"
    root.mkdir(parents=True)
    for name in ("chipiron.whl", "chipiron.tar.gz"):
        (root / name).write_bytes(name.encode())
    gate.seal(root)
    source = {"candidate": "a" * 40}
    q = {
        "source": source,
        "run_id": "7",
        "run_attempt": "1",
        "profile": "pedantic",
        "coverage": {"sha256": "0" * 64},
        "lanes": {"full-0": {"files": gate.check_seal(root)}},
    }
    monkeypatch.setattr(release, "qualification", lambda: q)
    monkeypatch.setattr(gate, "source_identity", lambda: source)
    verified = []
    monkeypatch.setattr(release, "verify_archives", lambda *args: verified.append(args))
    if fault == "sealed":
        (root / "chipiron.whl").write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="hash"):
            release.distributions()
        assert not release.OUTPUT.exists()
        return
    release.distributions()
    assert len(verified) == 1
    assert (release.OUTPUT / "dist/chipiron.whl").read_bytes() == b"chipiron.whl"
    if fault == "bytes":
        (release.OUTPUT / "dist/chipiron.whl").write_bytes(b"corrupt")
    elif fault == "extra":
        (release.OUTPUT / "dist/extra.whl").touch()
    elif fault == "source":
        monkeypatch.setattr(gate, "source_identity", lambda: {"candidate": "b" * 40})
    if fault:
        with pytest.raises(ValueError):
            release.verify_publication()
    else:
        release.verify_publication()


@pytest.mark.parametrize(
    "fault", [None, "payload", "extra", "metadata", "dependencies", "record", "sdist"]
)
def test_wheel_and_sdist_match_the_complete_git_payload(
    release: Any,
    identity: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fault: str | None,
) -> None:
    """A rehashed but unrelated payload, extra member or wrong metadata still fails."""
    _, root, site, _ = identity
    # Match hosted runners even when the developer has a global Git identity.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "absent-git-config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    metadata = (
        '[project]\nname="chipiron"\nversion="0.3.0"\nrequires-python=">=3.14"\n'
        'dependencies=["PyYAML>=6"]\n[project.optional-dependencies]\n'
        'dashboard=["streamlit==1.69.0"]\n'
    )
    config = root / "pyproject.toml"
    config.write_text(metadata + config.read_text())
    (root / "README.md").write_text("Fixture readme\n")
    (root / "LICENSE").write_text("Fixture license\n")
    script = root / ".github/scripts/scientific_ci.py"
    script.parent.mkdir()
    shutil.copyfile(ROOT / ".github/scripts/scientific_ci.py", script)
    fixture_git(root, "add", ".")
    fixture_git(root, "commit", "-qm", "Release fixture")
    ref = fixture_git(root, "rev-parse", "HEAD")
    payload = {
        p.relative_to(site).as_posix(): p.read_bytes()
        for p in (site / "chipiron").rglob("*")
        if p.is_file()
    }
    contents = dict(payload)
    info = "chipiron-0.3.0.dist-info/"
    contents[info + "METADATA"] = (
        b"Name: chipiron\nVersion: 0.3.0\nRequires-Python: >=3.14\n"
        b"Requires-Dist: pyyaml>=6\n"
        b'Requires-Dist: streamlit==1.69.0; extra == "dashboard"\n'
        b"Provides-Extra: dashboard\n"
    )
    contents[info + "licenses/LICENSE"] = (root / "LICENSE").read_bytes()
    if fault == "payload":
        contents["chipiron/science.py"] = b"VALUE = 2\n"
    elif fault == "extra":
        contents["unrelated.py"] = b"unexpected"
    elif fault == "metadata":
        contents[info + "METADATA"] = (
            b"Name: chipiron\nVersion: 0.2.4\nRequires-Python: >=3.14\n"
        )
    if fault == "dependencies":
        contents[info + "METADATA"] = contents[info + "METADATA"].replace(
            b"streamlit==1.69.0", b"streamlit==1.67.0"
        )
    record = io.StringIO()
    writer = csv.writer(record)
    for name, data in contents.items():
        encoded = (
            base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        )
        writer.writerow((name, "sha256=" + encoded, str(len(data))))
    writer.writerow((info + "RECORD", "", ""))
    contents[info + "RECORD"] = record.getvalue().encode()
    if fault == "record":
        contents["chipiron/science.py"] = b"changed after RECORD"
    wheel = tmp_path / "chipiron.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    source = {"src/" + k: v for k, v in payload.items()}
    source.update({
        name: (root / name).read_bytes()
        for name in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE")
    })
    if fault == "sdist":
        source["src/chipiron/science.py"] = b"VALUE = 2\n"
    sdist = tmp_path / "chipiron.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for name, data in source.items():
            member = tarfile.TarInfo("chipiron-0.3.0/" + name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    monkeypatch.chdir(root)
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            release.verify_archives(wheel, sdist, ref)
    else:
        release.verify_archives(wheel, sdist, ref)
