"""Hosted installer arguments preserve the scientific and installed-wheel boundary."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / ".github/scripts/install_test_environment.sh"
)
pytestmark = pytest.mark.fast


@pytest.fixture
def installer(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Use inert executables; never create a Python environment or install packages."""
    root = tmp_path / "checkout with spaces"
    root.mkdir()
    tools = root / "fake tools"
    tools.mkdir()
    python = tools / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path('invocation.json').write_text(json.dumps({\n"
        "    'argv': sys.argv[1:], 'constraint': os.environ['PIP_CONSTRAINT'],\n"
        "}))\n"
        "sys.exit(int(os.environ.get('FAKE_TOX_EXIT', '0')))\n"
    )
    python.chmod(0o755)
    uv = tools / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "${FAKE_UV_VERSION:-uv 0.11.29}"\n')
    uv.chmod(0o755)
    constraint = root / "prepared dependency constraints.txt"
    constraint.write_text("torch==2.16.0+cpu\n")
    distributions = root / ".ci-dist"
    distributions.mkdir()
    (distributions / "candidate with spaces.whl").write_bytes(b"shared wheel bytes")
    (distributions / "candidate.tar.gz").write_bytes(b"shared sdist bytes")
    return root, {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "PIP_CONSTRAINT": str(constraint),
        "CI_INSTALLER": "uv",
    }


def run(root: Path, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Exercise the actual shell script with fake uv and Tox entry points."""
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def test_hosted_installer_preserves_constraint_and_wheel_paths(
    installer: tuple[Path, dict[str, str]],
) -> None:
    """The prepared constraint and shared wheel survive both argument boundaries."""
    root, environment = installer
    result = run(root, environment)
    assert result.returncode == 0, result.stderr
    invocation = json.loads((root / "invocation.json").read_text())
    arguments = invocation["argv"]
    assert arguments[:4] == ["-m", "tox", "-e", "py314"]
    assert invocation["constraint"] == environment["PIP_CONSTRAINT"]
    overrides = [arguments[i + 1] for i, value in enumerate(arguments) if value == "-x"]
    assert "tool.tox.env.py314.allowlist_externals=uv" in overrides
    command = next(
        value.removeprefix("tool.tox.env.py314.install_command=")
        for value in overrides
        if value.startswith("tool.tox.env.py314.install_command=")
    )
    # Check the documented Tox substitution/argument boundary, including spaces.
    interpreter = str(root / ".tox/py314/bin/python")
    command = command.replace("{env_python}", interpreter).replace(
        "{env:PIP_CONSTRAINT}", environment["PIP_CONSTRAINT"]
    )
    assert shlex.split(command) == [
        "uv",
        "pip",
        "install",
        "--python",
        interpreter,
        "--constraint",
        environment["PIP_CONSTRAINT"],
        "--build-constraint",
        environment["PIP_CONSTRAINT"],
        "--default-index",
        "https://pypi.org/simple",
        "--extra-index-url",
        "https://download.pytorch.org/whl/cpu",
        "--index-strategy",
        "unsafe-best-match",
        "--compile-bytecode",
        "--link-mode",
        "copy",
        "--no-config",
        "--no-python-downloads",
        "{opts}",
        "{packages}",
    ]
    assert arguments[-5:] == [
        "--installpkg",
        ".ci-dist/candidate with spaces.whl",
        "--notest",
        "--result-json",
        ".ci-reports/install-tox.json",
    ]
    for source in (root / ".ci-dist").iterdir():
        assert (
            root / ".tox/py314/tmp/dist" / source.name
        ).read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    "problem",
    ["missing_constraint", "wrong_uv", "missing_wheel", "two_wheels", "bad_backend"],
)
def test_hosted_installer_refuses_ambiguous_inputs_before_tox(
    installer: tuple[Path, dict[str, str]],
    problem: str,
) -> None:
    """Missing scientific inputs or an unapproved installer cannot start Tox."""
    root, environment = installer
    if problem == "missing_constraint":
        environment.pop("PIP_CONSTRAINT")
    elif problem == "wrong_uv":
        environment["FAKE_UV_VERSION"] = "uv 0.11.28"
    elif problem == "missing_wheel":
        (root / ".ci-dist/candidate with spaces.whl").unlink()
    elif problem == "bad_backend":
        environment["CI_INSTALLER"] = "other"
    else:
        (root / ".ci-dist/other.whl").write_bytes(b"other")
    result = run(root, environment)
    assert result.returncode != 0
    assert not (root / "invocation.json").exists()
    assert not (root / ".tox").exists()


def test_pip_comparison_keeps_native_tox_arguments_without_uv(
    installer: tuple[Path, dict[str, str]],
) -> None:
    """The controlled baseline uses ordinary Tox and does not consult uv."""
    root, environment = installer
    environment["CI_INSTALLER"] = "pip"
    (root / "fake tools/uv").write_text("#!/bin/sh\nexit 99\n")
    result = run(root, environment)
    assert result.returncode == 0, result.stderr
    invocation = json.loads((root / "invocation.json").read_text())
    assert invocation["constraint"] == environment["PIP_CONSTRAINT"]
    assert invocation["argv"] == [
        "-m",
        "tox",
        "-e",
        "py314",
        "--installpkg",
        ".ci-dist/candidate with spaces.whl",
        "--notest",
        "--result-json",
        ".ci-reports/install-tox.json",
    ]
    assert (
        root / ".tox/py314/tmp/dist/candidate with spaces.whl"
    ).read_bytes() == b"shared wheel bytes"


def test_hosted_installer_propagates_installation_failure(
    installer: tuple[Path, dict[str, str]],
) -> None:
    """A failed installation never leaves distributions presented as tested."""
    root, environment = installer
    environment["FAKE_TOX_EXIT"] = "23"
    result = run(root, environment)
    assert result.returncode == 23
    assert not (root / ".tox").exists()
