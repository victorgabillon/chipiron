"""Verify existing exhaustive CI artifacts without building or publishing them."""

import argparse
import base64
import csv
import email.parser
import hashlib
import importlib.util
import os
import shutil
import tarfile
import tempfile
import tomllib
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from . import ci_validation as gate

INPUT = Path(".release-inputs")
OUTPUT = Path(".release-output")


def authenticate_source() -> None:
    """Require successful complete manual CI on the exact authorized release tag."""
    run_id = os.environ["QUALIFICATION_RUN_ID"]
    gate.require(run_id.isascii() and run_id.isdecimal(), "Invalid qualification run")
    source = gate.source_identity()
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    gate.require(
        os.environ["GITHUB_REF"] == f"refs/tags/v{version}", "Wrong release tag"
    )
    gate.git("merge-base", "--is-ancestor", source["candidate"], "origin/main")
    gate.require(
        not gate.git("status", "--porcelain", "--untracked-files=no"),
        "Dirty release source",
    )
    run = gate.api(f"actions/runs/{run_id}")
    gate.require(
        run["event"] == "workflow_dispatch"
        and run["path"] == ".github/workflows/ci.yaml"
        and run["head_sha"] == source["candidate"]
        and run["repository"]["full_name"] == os.environ["GITHUB_REPOSITORY"]
        and run["head_repository"]["id"] == run["repository"]["id"]
        and run["status"] == "completed"
        and run["conclusion"] == "success",
        "Untrusted or unsuccessful qualification run",
    )
    age = datetime.now(UTC) - datetime.fromisoformat(
        run["updated_at"].replace("Z", "+00:00")
    )
    gate.require(
        0 <= age.total_seconds() <= gate.MAX_REUSE_AGE.total_seconds(),
        "Expired or future qualification",
    )
    jobs = gate.api(f"actions/runs/{run_id}/jobs?per_page=100")
    expected = (gate.REQUIRED_JOBS - {"test"}) | {"pedantic"}
    gate.require(
        jobs["total_count"] == len(expected)
        and Counter(j["name"] for j in jobs["jobs"]) == Counter(expected)
        and all(
            j["status"] == "completed"
            and j["conclusion"] == "success"
            and str(j["run_id"]) == run_id
            for j in jobs["jobs"]
        ),
        "Incomplete exhaustive CI jobs",
    )
    artifacts = gate.artifacts_for(run_id)
    name = f"ci-qualification-{source['candidate']}-{run_id}-{run['run_attempt']}"
    gate.require(
        any(a["name"] == name and not a["expired"] for a in artifacts),
        "Missing qualification artifact",
    )
    gate.write_json(
        INPUT / "run.json",
        {"id": run_id, "attempt": str(run["run_attempt"]), "artifacts": artifacts},
    )
    emit_artifact(name)


def emit_artifact(name: str) -> None:
    """Pass an authenticated artifact name as data, never shell source."""
    gate.require(
        bool(name) and "\n" not in name and "\r" not in name, "Invalid artifact name"
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"artifact={name}\n")


def qualification() -> dict[str, Any]:
    """Reuse existing execution, provenance and coverage acceptance checks."""
    folder = INPUT / "qualification"
    q = gate.read_json(folder / "qualification.json")
    gate.check_qualification(q, gate.source_identity())
    run = gate.read_json(INPUT / "run.json")
    gate.require(
        q["complete"] is True
        and q["full_qualification"] is True
        and q["profile"] == "pedantic",
        "Release requires exhaustive qualification",
    )
    gate.require(
        q["run_id"] == run["id"]
        and q["run_attempt"] == run["attempt"]
        and q["event"] == "workflow_dispatch",
        "Foreign qualification attempt",
    )
    gate.require(
        gate.digest((folder / "full-coverage.json").read_bytes())
        == q["coverage"]["sha256"],
        "Changed combined coverage",
    )
    artifact = q["lanes"]["full-0"]["artifact"]
    gate.require(
        any(
            all(a[k] == artifact[k] for k in ("id", "name", "digest"))
            and not a["expired"]
            for a in run["artifacts"]
        ),
        "Foreign distribution artifact",
    )
    return q


def verify_archives(wheel: Path, sdist: Path, reference: str) -> None:
    """Reuse complete Git/package membership validation for both distributions."""
    spec = importlib.util.spec_from_file_location(
        "release_scientific_ci", Path(".github/scripts/scientific_ci.py")
    )
    gate.require(
        spec is not None and spec.loader is not None, "Missing source verifier"
    )
    assert spec is not None and spec.loader is not None
    scientific = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scientific)
    project = tomllib.loads(scientific.git_text(reference, "pyproject.toml"))["project"]
    prefix = f"{project['name']}-{project['version']}"
    with tempfile.TemporaryDirectory(prefix="chipiron-release-") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(wheel) as bundle:
            names = bundle.namelist()
            gate.require(
                len(names) == len(set(names))
                and all(
                    not n.startswith("/")
                    and ".." not in Path(n).parts
                    and "\\" not in n
                    for n in names
                ),
                "Unsafe wheel membership",
            )
            gate.require(
                all(
                    n.startswith((project["name"] + "/", prefix + ".dist-info/"))
                    for n in names
                ),
                "Unexpected wheel namespace",
            )
            metadata = email.parser.BytesParser().parsebytes(
                bundle.read(prefix + ".dist-info/METADATA")
            )
            gate.require(
                metadata["Name"] == project["name"]
                and metadata["Version"] == project["version"]
                and metadata["Requires-Python"] == project["requires-python"],
                "Wrong wheel metadata",
            )
            expected = list(project.get("dependencies", []))
            extras = project.get("optional-dependencies", {})
            for extra, requirements in extras.items():
                for raw in requirements:
                    req = Requirement(raw)
                    condition = f'extra == "{extra}"'
                    if req.marker:
                        condition = f"({req.marker}) and {condition}"
                    expected.append(f"{str(req).split(';')[0]}; {condition}")
            gate.require(
                Counter(map(normalized_requirement, expected))
                == Counter(
                    map(normalized_requirement, metadata.get_all("Requires-Dist", []))
                )
                and Counter(extras.keys())
                == Counter(metadata.get_all("Provides-Extra", [])),
                "Wrong wheel dependency requirements",
            )
            gate.require(
                bundle.read(prefix + ".dist-info/licenses/LICENSE")
                == Path("LICENSE").read_bytes(),
                "Wrong packaged license",
            )
            records = [n for n in names if n.endswith(".dist-info/RECORD")]
            gate.require(len(records) == 1, "Missing wheel RECORD")
            rows = list(csv.reader(bundle.read(records[0]).decode().splitlines()))
            gate.require(
                Counter(r[0] for r in rows)
                == Counter(n for n in names if not n.endswith("/")),
                "Wheel RECORD membership differs",
            )
            for name, encoded, size in rows:
                if name == records[0]:
                    gate.require(encoded == size == "", "Invalid RECORD self-entry")
                else:
                    data = bundle.read(name)
                    wanted = "sha256=" + base64.urlsafe_b64encode(
                        hashlib.sha256(data).digest()
                    ).decode().rstrip("=")
                    gate.require(
                        encoded == wanted and size == str(len(data)),
                        "Wheel RECORD hash/size differs",
                    )
            bundle.extractall(root / "wheel")
        scientific.verify_chipiron_sources(root / "wheel", reference)
        with tarfile.open(sdist) as bundle:
            members = bundle.getmembers()
            gate.require(
                bool(members)
                and all(
                    not m.name.startswith("/")
                    and ".." not in Path(m.name).parts
                    and not m.issym()
                    and not m.islnk()
                    and (m.isfile() or m.isdir())
                    for m in members
                ),
                "Unsafe sdist membership",
            )
            gate.require(
                len({m.name for m in members}) == len(members), "Duplicate sdist member"
            )
            bundle.extractall(root / "sdist", filter="data")
        roots = list((root / "sdist").iterdir())
        gate.require(len(roots) == 1 and roots[0].is_dir(), "Ambiguous sdist root")
        gate.require(roots[0].name == prefix, "Wrong sdist identity")
        scientific.verify_chipiron_sources(roots[0] / "src", reference)
        scientific.check_git_bytes(
            roots[0],
            scientific.git_members(
                reference, "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"
            ),
        )


def normalized_requirement(raw: str) -> str:
    """Compare PEP 508 requirements without distribution-name spelling variance."""
    requirement = Requirement(raw)
    requirement.name = canonicalize_name(requirement.name)
    return str(requirement)


def distributions() -> None:
    """Copy only the two sealed, qualified distributions without rebuilding."""
    q = qualification()
    root = INPUT / "distributions"
    files = gate.check_seal(root)
    gate.require(files == q["lanes"]["full-0"]["files"], "Changed qualified artifacts")
    wheels = list(root.glob("*.whl"))
    sdists = list(root.glob("*.tar.gz"))
    gate.require(len(wheels) == len(sdists) == 1, "Expected one wheel and sdist")
    verify_archives(wheels[0], sdists[0], q["source"]["candidate"])
    target = OUTPUT / "dist"
    target.mkdir(parents=True, exist_ok=False)
    for path in (*wheels, *sdists):
        shutil.copyfile(path, target / path.name)
    gate.write_json(
        OUTPUT / "release.json",
        {
            "source": q["source"],
            "qualification_run": q["run_id"],
            "qualification_attempt": q["run_attempt"],
            "profile": q["profile"],
            "coverage_sha256": q["coverage"]["sha256"],
            "files": {p.name: files[p.name] for p in (*wheels, *sdists)},
        },
    )
    verify_publication()


def verify_publication() -> None:
    """Recheck transferred bytes in the separate protected publisher job."""
    manifest = gate.read_json(OUTPUT / "release.json")
    gate.require(
        manifest["source"] == gate.source_identity()
        and manifest["profile"] == "pedantic",
        "Wrong publication source",
    )
    files = {
        p.name: gate.digest(p.read_bytes())
        for p in (OUTPUT / "dist").iterdir()
        if p.is_file() and not p.is_symlink()
    }
    gate.require(
        len(files) == 2
        and files == manifest["files"]
        and len(list((OUTPUT / "dist").iterdir())) == 2,
        "Publication membership/hash differs",
    )


def main() -> None:
    """Expose the workflow's four bounded verification steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=("source", "qualification", "distributions", "publish")
    )
    args = parser.parse_args()
    if args.operation == "source":
        authenticate_source()
    elif args.operation == "qualification":
        emit_artifact(qualification()["lanes"]["full-0"]["artifact"]["name"])
    elif args.operation == "distributions":
        distributions()
    else:
        verify_publication()


if __name__ == "__main__":
    main()
