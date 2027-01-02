"""Installed scientific identity must follow an explicit immutable build candidate."""

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


@pytest.mark.fast
@pytest.mark.parametrize("corrupt", [False, True])
def test_source_preparation_preserves_current_constraints_and_checks_inputs(
    identity: tuple[ModuleType, Path, Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt: bool,
) -> None:
    """The actual preparer must use current pins and refuse before any build."""
    module, root, _, _ = identity
    constraints = "torch==2.16.0+cpu\nalgorhino-anemone==0.9.0\n"
    (root / ".github/ci-cpu-constraints.txt").write_text(constraints)
    source = b"[build-system]\nrequires = []\n"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        member = tarfile.TarInfo("candidate/pyproject.toml")
        member.size = len(source)
        bundle.addfile(member, io.BytesIO(source))
    payload = archive.getvalue()
    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(payload)
    )
    temporary = tmp_path / "runner"
    temporary.mkdir()
    environment = tmp_path / "github-env"
    monkeypatch.setenv("RUNNER_TEMP", str(temporary))
    monkeypatch.setenv("GITHUB_ENV", str(environment))
    calls = []

    def build(command: list[str], *, check: bool) -> None:
        assert check
        calls.append(command)
        if "--wheel-dir" in command:
            wheels = Path(command[command.index("--wheel-dir") + 1])
            wheels.mkdir()
            (wheels / "algorhino_anemone-0.9.0-py3-none-any.whl").write_bytes(
                b"isolated wheel fixture"
            )

    monkeypatch.setattr(module.subprocess, "run", build)
    contract = {
        "source_build": {
            "commit": "a" * 40,
            "url": "https://example.invalid/immutable-source.tar.gz",
            "files": {
                "pyproject.toml": "0" * 64
                if corrupt
                else hashlib.sha256(source).hexdigest()
            },
            "build_deps": ["setuptools==84.2.1"],
        }
    }
    if corrupt:
        with pytest.raises(RuntimeError, match="Scientific source mismatch"):
            module.prepare(contract)
        assert not calls and not environment.exists()
        return
    module.prepare(contract)
    assert len(calls) == 2
    prepared = temporary / "chipiron-scientific-dependency"
    frozen = (prepared / "constraints.txt").read_text()
    assert frozen.startswith(constraints + "\nalgorhino-anemone @ ")
    assert frozen.endswith(
        "#sha256=" + hashlib.sha256(b"isolated wheel fixture").hexdigest() + "\n"
    )
    assert environment.read_text() == (
        f"PIP_CONSTRAINT={prepared / 'constraints.txt'}\n"
    )


def git(root: Path, *args: str) -> str:
    """Run Git against a private fixture repository, never the real checkout."""
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Identity test",
            "-c",
            "user.email=test@example.invalid",
            *args,
        ],
        cwd=root,
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


@pytest.fixture
def identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModuleType, Path, Path, str]:
    """Provide a real committed source tree and a matching isolated installation."""
    path = Path(__file__).resolve().parents[2] / ".github/scripts/scientific_ci.py"
    spec = importlib.util.spec_from_file_location("scientific_ci_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "checkout"
    source = root / "src/chipiron"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text('"""Scientific fixture."""\n')
    (source / "science.py").write_text("VALUE = 1\n")
    (source / "science.pyi").write_text("VALUE: int\n")
    (source / "py.typed").touch()
    (source / "README.md").write_text("Unpackaged source documentation.\n")
    (source / "ignored.yaml").write_text("unpackaged: true\n")
    for name in (
        "data/declared.yaml",
        "data/nested/manifest.yaml",
        "web/index.html",
        "weights/model.pt",
    ):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("committed package payload\n")
    (root / "pyproject.toml").write_text(
        "[tool.setuptools]\ninclude-package-data = true\n"
        "[tool.setuptools.package-data]\n"
        'chipiron = ["py.typed", "data/*.yaml", "web/*.html", "weights/*.pt"]\n'
    )
    (root / "MANIFEST.in").write_text(
        "recursive-include src/chipiron/data *.yaml\n"
        "include tests/data/fixture.json\n"
        "prune src/chipiron/**/outputs\n"
        "global-exclude *.pyc\n"
    )
    (root / ".github").mkdir()
    (root / ".github/ci-source-contracts.json").write_text("{}\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "Frozen science")
    reference = git(root, "rev-parse", "HEAD")
    site = tmp_path / "site-packages"
    shutil.copytree(
        source,
        site / "chipiron",
        ignore=shutil.ignore_patterns("README.md", "ignored.yaml"),
    )
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module.sysconfig, "get_path", lambda _name: str(site))
    monkeypatch.setattr(
        module.importlib.util,
        "find_spec",
        lambda _name: SimpleNamespace(origin=str(site / "chipiron/__init__.py")),
    )
    return module, root, site, reference


@pytest.mark.fast
@pytest.mark.parametrize("editable", [False, True])
def test_candidate_allows_committed_evolution_but_frozen_replay_rejects_it(
    identity: tuple[ModuleType, Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
    editable: bool,
) -> None:
    """Replay stays frozen while a new installed source must match its own commit."""
    module, root, site, frozen = identity
    contract = {"packages": {}, "chipiron_reference": frozen}
    if editable:
        monkeypatch.setattr(
            module.importlib.util,
            "find_spec",
            lambda _name: SimpleNamespace(
                origin=str(root / "src/chipiron/__init__.py")
            ),
        )
    module.verify(contract, editable_chipiron=editable)
    report_path = root / ".ci-reports/scientific-installed-identity.json"
    assert json.loads(report_path.read_text())["chipiron"]["mode"] == "frozen-replay"
    for base in (root / "src", site):
        (base / "chipiron/science.py").write_text("VALUE = 2\n")
        (base / "chipiron/new.py").write_text("CAPABILITY = True\n")
    git(root, "add", "src")
    git(root, "commit", "-qm", "Candidate evolution")
    candidate = git(root, "rev-parse", "HEAD")
    module.verify(contract, candidate=candidate, editable_chipiron=editable)
    report = json.loads(report_path.read_text())["chipiron"]
    assert report["reference"] == candidate
    assert report["mode"] == "build-candidate"
    assert report["source_members"] == 5
    assert report["package_members"] == 9
    with pytest.raises(RuntimeError, match="source membership mismatch"):
        module.verify(contract, editable_chipiron=editable)


@pytest.mark.fast
@pytest.mark.parametrize("location", ["installed", "checkout"])
@pytest.mark.parametrize(
    "fault", ["changed", "missing", "unexpected", "native", "bytecode"]
)
@pytest.mark.parametrize("candidate_mode", [False, True])
def test_candidate_rejects_source_drift(
    identity: tuple[ModuleType, Path, Path, str],
    location: str,
    fault: str,
    candidate_mode: bool,
) -> None:
    """Changing either side after the immutable commit invalidates the build."""
    module, root, site, reference = identity
    source = (site if location == "installed" else root / "src") / "chipiron"
    if fault == "changed":
        (source / "science.py").write_text("VALUE = 999\n")
    elif fault == "missing":
        (source / "science.pyi").unlink()
    elif fault == "native":
        (source / "unexpected.so").touch()
    elif fault == "bytecode":
        (source / "unexpected.pyc").touch()
    else:
        (source / "unexpected.py").write_text("UNREVIEWED = True\n")
    with pytest.raises(
        RuntimeError, match=r"Chipiron (source membership mismatch|differs)"
    ):
        module.verify(
            {"packages": {}, "chipiron_reference": reference},
            candidate=reference if candidate_mode else None,
        )


@pytest.mark.fast
@pytest.mark.parametrize("location", ["installed", "checkout"])
@pytest.mark.parametrize("fault", ["changed", "missing", "unexpected"])
@pytest.mark.parametrize(
    "name", ["data/nested/manifest.yaml", "web/index.html", "weights/model.pt"]
)
def test_candidate_rejects_package_payload_drift(
    identity: tuple[ModuleType, Path, Path, str],
    location: str,
    fault: str,
    name: str,
) -> None:
    """Declared data and recursively included manifest payloads are source identities."""
    module, root, site, reference = identity
    source = (site if location == "installed" else root / "src") / "chipiron"
    payload = source / name
    if fault == "changed":
        payload.write_bytes(b"changed science payload")
    elif fault == "missing":
        payload.unlink()
    else:
        payload.with_name("unexpected" + payload.suffix).touch()
    with pytest.raises(
        RuntimeError, match=r"Chipiron (source membership mismatch|differs)"
    ):
        module.verify({"packages": {}}, candidate=reference)


@pytest.mark.fast
def test_candidate_rejects_undeclared_installed_payload(
    identity: tuple[ModuleType, Path, Path, str],
) -> None:
    """Installed package membership includes every payload, even unrecognized suffixes."""
    module, _, site, reference = identity
    (site / "chipiron/unexpected.data").touch()
    with pytest.raises(RuntimeError, match="source membership mismatch"):
        module.verify({"packages": {}}, candidate=reference)


@pytest.mark.fast
@pytest.mark.parametrize(
    "name",
    [
        "pyproject.toml",
        "MANIFEST.in",
        "setup.py",
        "setup.cfg",
        ".github/ci-source-contracts.json",
    ],
)
@pytest.mark.parametrize("fault", ["changed", "missing"])
def test_candidate_binds_build_input_bytes_and_membership(
    identity: tuple[ModuleType, Path, Path, str], name: str, fault: str
) -> None:
    """Both modifying packaging declarations and adding alternate build inputs fail."""
    module, root, _, reference = identity
    path = root / name
    if fault == "missing":
        if not path.exists():
            path.write_text("committed build input\n")
            git(root, "add", name)
            git(root, "commit", "-qm", "Declare alternate build input")
            reference = git(root, "rev-parse", "HEAD")
        path.unlink()
    else:
        path.write_text("uncommitted build input\n")
    with pytest.raises(
        RuntimeError, match=r"Chipiron (build input membership|differs)"
    ):
        module.verify({"packages": {}}, candidate=reference)


@pytest.mark.fast
def test_candidate_rejects_unknown_committed_manifest_rules(
    identity: tuple[ModuleType, Path, Path, str],
) -> None:
    """Unsupported packaging syntax cannot silently weaken payload verification."""
    module, root, _, _ = identity
    (root / "MANIFEST.in").write_text("graft src/chipiron\n")
    git(root, "add", "MANIFEST.in")
    git(root, "commit", "-qm", "Unsupported package membership declaration")
    with pytest.raises(RuntimeError, match="Unsupported Chipiron manifest rule"):
        module.verify({"packages": {}}, candidate=git(root, "rev-parse", "HEAD"))


@pytest.mark.fast
def test_frozen_replay_uses_historical_payload_declarations(
    identity: tuple[ModuleType, Path, Path, str],
) -> None:
    """Migration metadata may evolve while historical package payloads remain frozen."""
    module, root, site, reference = identity
    (root / "pyproject.toml").write_text("# Different migration build metadata\n")
    (root / ".github/ci-source-contracts.json").write_text(
        "{}\n# Later identity contract\n"
    )
    contract = {"packages": {}, "chipiron_reference": reference}
    module.verify(contract)
    (site / "chipiron/data/nested/manifest.yaml").write_text("changed frozen payload\n")
    with pytest.raises(RuntimeError, match="differs from reviewed Git source"):
        module.verify(contract)


@pytest.mark.fast
@pytest.mark.parametrize("reference", ["HEAD", "main", "a6987792", "", "A" * 40])
def test_candidate_requires_full_immutable_sha(
    identity: tuple[ModuleType, Path, Path, str], reference: str
) -> None:
    """Mutable refs and abbreviations cannot serve as package source identity."""
    module, _, _, _ = identity
    with pytest.raises(RuntimeError, match="full immutable commit SHA"):
        module.verify({"packages": {}}, candidate=reference)


@pytest.mark.fast
def test_candidate_must_identify_checkout_head(
    identity: tuple[ModuleType, Path, Path, str],
) -> None:
    """An unrelated or stale commit cannot attest to a build checkout."""
    module, root, _, frozen = identity
    git(root, "commit", "--allow-empty", "-qm", "Different build candidate")
    with pytest.raises(RuntimeError, match="differs from checkout HEAD"):
        module.verify({"packages": {}}, candidate=frozen)


@pytest.mark.fast
def test_candidate_rejects_tree_identity(
    identity: tuple[ModuleType, Path, Path, str],
) -> None:
    """A full tree hash is not an immutable build commit."""
    module, root, _, _ = identity
    with pytest.raises(subprocess.CalledProcessError):
        module.verify({"packages": {}}, candidate=git(root, "rev-parse", "HEAD^{tree}"))


@pytest.mark.fast
def test_candidate_rejects_unknown_commit(
    identity: tuple[ModuleType, Path, Path, str],
) -> None:
    """A syntactically valid but unavailable identity cannot silently fall back."""
    module, _, _, _ = identity
    with pytest.raises(subprocess.CalledProcessError):
        module.verify({"packages": {}}, candidate="0" * 40)


@pytest.mark.fast
@pytest.mark.parametrize("command", ["verify-candidate", "verify-static-candidate"])
def test_candidate_cli_requires_revision(
    identity: tuple[ModuleType, Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    """Candidate CLI commands cannot implicitly attest to mutable HEAD."""
    module, root, _, reference = identity
    contract_path = root / ".github/ci-source-contracts.json"
    contract_path.parent.mkdir(exist_ok=True)
    contract_path.write_text(
        json.dumps({
            "packages": {},
            "chipiron_reference": reference,
            "python": module.platform.python_version(),
        })
    )
    monkeypatch.setattr(module.sys, "argv", ["scientific_ci.py", command])
    with pytest.raises(SystemExit, match="FULL_COMMIT_SHA"):
        module.main()


@pytest.mark.fast
def test_candidate_rejects_import_override(
    identity: tuple[ModuleType, Path, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matching wheel bytes do not authorize importing a different source tree."""
    module, root, _, reference = identity
    monkeypatch.setattr(
        module.importlib.util,
        "find_spec",
        lambda _name: SimpleNamespace(origin=str(root / "src/chipiron/__init__.py")),
    )
    with pytest.raises(RuntimeError, match="Unexpected Chipiron origin"):
        module.verify({"packages": {}}, candidate=reference)


@pytest.mark.fast
@pytest.mark.parametrize(
    "fault",
    ["changed", "missing", "unexpected", "version", "origin", "installed-origin"],
)
def test_candidate_retains_dependency_identity_checks(
    identity: tuple[ModuleType, Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """Forward verification retains every selected dependency identity check."""
    module, root, site, reference = identity
    dependency = site / "dependency/__init__.py"
    dependency.parent.mkdir()
    dependency.write_text("FROZEN = True\n")
    contract = {
        "packages": {
            "dependency": {
                "version": "1.0",
                "module": "dependency",
                "files": {"dependency/__init__.py": module.digest(dependency)},
            }
        }
    }
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "1.0")
    monkeypatch.setattr(
        module.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(site / name / "__init__.py")),
    )
    module.verify(contract, candidate=reference)
    if fault == "changed":
        dependency.write_text("FROZEN = False\n")
    elif fault == "missing":
        dependency.unlink()
    elif fault == "unexpected":
        (dependency.parent / "unexpected.py").touch()
    elif fault == "version":
        monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "2.0")
    else:
        monkeypatch.setattr(
            module.importlib.util,
            "find_spec",
            lambda _name: SimpleNamespace(
                origin=str(
                    (
                        site / "chipiron"
                        if fault == "installed-origin"
                        else root / "dependency"
                    )
                    / "__init__.py"
                )
            ),
        )
    with pytest.raises((RuntimeError, FileNotFoundError)):
        module.verify(contract, candidate=reference)


@pytest.mark.fast
def test_replay_contract_preserves_pre_e3_dependency_identities() -> None:
    """Keep every frozen version/hash/member and the reviewed forward identity."""
    root = Path(__file__).resolve().parents[2]
    path = ".github/ci-source-contracts.json"
    contract = json.loads((root / path).read_text())
    # Archived source has no .git directory. An offline runner may supply the
    # original repository for these two read-only, immutable history queries.
    history = Path(os.environ.get("CHIPIRON_TEST_SOURCE_REPOSITORY", str(root)))
    frozen = json.loads(
        git(history, "show", f"f6ff2fba53e307f7e56738fde9c276bb28f3ceed:{path}")
    )
    forward = json.loads(
        git(history, "show", f"5bcceff7ab7aa8c549167b949563a663c84616be:{path}")
    )
    assert contract["packages"] == frozen["packages"]
    assert contract["python"] == frozen["python"]
    assert contract["chipiron_reference"] == frozen["chipiron_reference"]
    assert contract["chipiron_reference"] == "a6987792796e21210315a2d76358aa48d71bce71"
    assert contract["packages"]["parsley-coco"]["version"] == "0.2.0"
    assert forward["packages"]["parsley-coco"]["version"] == "0.3.0"
    parsley = contract["candidate_package_overrides"]["parsley-coco"]
    assert parsley["version"] == "0.5.0"
    # Exact module/version/member hashes from the published 0.5.0 wheel:
    # SHA256 f403e46dad584a4e175a4f7689c5c9b86661b33cd8646d61611df57b71e95e00.
    # Keep historical replay independent of the reviewed forward dependency.
    assert (
        hashlib.sha256(json.dumps(parsley, sort_keys=True).encode()).hexdigest()
        == "415c2adf6d659bb13cc7ccbaad15d3a86a6a781e59014ff5fe423578c0adb70c"
    )
    atomheart = contract["candidate_package_overrides"]["atomheart"]
    assert atomheart["version"] == "0.3.2"
    assert atomheart["module"] == "atomheart"
    assert set(atomheart["files"]) == set(contract["packages"]["atomheart"]["files"])
    assert {
        name
        for name in atomheart["files"]
        if atomheart["files"][name] != contract["packages"]["atomheart"]["files"][name]
    } == {
        "atomheart/games/chess/board/board_chi.py",
        "atomheart/games/morpion/checkpoints.py",
        "atomheart/games/morpion/dynamics.py",
    }


@pytest.mark.fast
@pytest.mark.parametrize(
    "dependency_name,module_name,frozen_version,candidate_version",
    [
        ("parsley-coco", "parsley", "0.2.0", "0.3.0"),
        ("atomheart", "atomheart", "0.3.0", "0.3.2"),
        ("algorhino-anemone", "anemone", "0.3.1", "0.7.0"),
    ],
)
@pytest.mark.parametrize(
    "command",
    ["verify", "verify-static", "verify-candidate", "verify-static-candidate"],
)
@pytest.mark.parametrize(
    "fault",
    ["version", "changed", "missing", "unexpected", "origin", "installed-origin"],
)
def test_cli_selects_dependency_identity_and_retains_all_guards(
    identity: tuple[ModuleType, Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    fault: str,
    dependency_name: str,
    module_name: str,
    frozen_version: str,
    candidate_version: str,
) -> None:
    """All CLI modes accept only their own exact installed dependency identity."""
    module, root, site, reference = identity
    dependency = site / module_name
    dependency.mkdir()
    identities = {}
    payloads = {
        frozen_version: {f"{module_name}/__init__.py": "RELEASE = 'frozen'\n"},
        candidate_version: {
            f"{module_name}/__init__.py": "RELEASE = 'candidate'\n",
            f"{module_name}/construction.py": "CONSTRUCTION = True\n",
        },
    }
    for version, files in payloads.items():
        identities[version] = {
            "version": version,
            "module": module_name,
            "files": {
                name: module.hashlib.sha256(content.encode()).hexdigest()
                for name, content in files.items()
            },
        }
    contract = {
        "chipiron_reference": reference,
        "python": module.platform.python_version(),
        "packages": {dependency_name: identities[frozen_version]},
        "candidate_package_overrides": {dependency_name: identities[candidate_version]},
    }
    contract_path = root / ".github/ci-source-contracts.json"
    contract_path.write_text(json.dumps(contract))
    git(root, "add", ".github/ci-source-contracts.json")
    git(root, "commit", "-qm", "Separate candidate dependency identity")
    candidate_mode = command.endswith("candidate")
    selected_version = candidate_version if candidate_mode else frozen_version
    other_version = frozen_version if candidate_mode else candidate_version
    for name, content in payloads[selected_version].items():
        (site / name).write_text(content)
    monkeypatch.setattr(
        module.importlib.metadata, "version", lambda _name: selected_version
    )
    chipiron_root = root / "src" if "static" in command else site
    monkeypatch.setattr(
        module.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(
            origin=str(
                (chipiron_root if name == "chipiron" else site) / name / "__init__.py"
            )
        ),
    )
    monkeypatch.setattr(
        module.sys,
        "argv",
        ["scientific_ci.py", command]
        + ([git(root, "rev-parse", "HEAD")] if candidate_mode else []),
    )
    module.main()
    report = json.loads(
        (root / ".ci-reports/scientific-installed-identity.json").read_text()
    )
    assert report[dependency_name]["members"] == len(payloads[selected_version])
    assert report["chipiron"]["mode"] == (
        "build-candidate" if candidate_mode else "frozen-replay"
    )
    assert json.loads(contract_path.read_text()) == contract

    if fault == "version":
        # Install the other complete release, not just incorrect metadata.
        for path in dependency.iterdir():
            path.unlink()
        for name, content in payloads[other_version].items():
            (site / name).write_text(content)
        monkeypatch.setattr(
            module.importlib.metadata, "version", lambda _name: other_version
        )
        message = "Wrong scientific dependency version"
    elif fault == "changed":
        (dependency / "__init__.py").write_text(
            payloads[other_version][f"{module_name}/__init__.py"]
        )
        message = "Scientific source mismatch"
    elif fault == "missing":
        (dependency / "__init__.py").unlink()
        message = "No such file"
    elif fault == "unexpected":
        (dependency / "unexpected.py").touch()
        message = "Unexpected scientific package members"
    else:
        monkeypatch.setattr(
            module.importlib.util,
            "find_spec",
            lambda _name: SimpleNamespace(
                origin=str(
                    (
                        site / "chipiron"
                        if fault == "installed-origin"
                        else root / module_name
                    )
                    / "__init__.py"
                )
            ),
        )
        message = "Source override"
    with pytest.raises((RuntimeError, FileNotFoundError), match=message):
        module.main()
