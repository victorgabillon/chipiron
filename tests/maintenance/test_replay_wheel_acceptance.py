"""Wheel acceptance must bind source pins, wheel metadata and the real donor."""

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def verifier() -> ModuleType:
    """Load the actual owner-run command without importing scientific modules."""
    path = (
        Path(__file__).resolve().parents[2] / "scripts/verify_morpion_replay_wheel.py"
    )
    spec = importlib.util.spec_from_file_location("replay_wheel_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "declared,installed", [("1.69.0", "1.67.0"), ("1.70.0", "1.69.0")]
)
def test_wrong_donor_refuses_before_output(
    verifier: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    declared: str,
    installed: str,
) -> None:
    """Changing the source pin cannot silently reuse the previous dependency."""
    monkeypatch.setattr(
        verifier,
        "tomllib",
        SimpleNamespace(
            loads=lambda _: {
                "project": {
                    "optional-dependencies": {"dashboard": [f"streamlit=={declared}"]}
                }
            }
        ),
    )
    monkeypatch.setattr(verifier.importlib.metadata, "version", lambda _: installed)
    output = tmp_path / "acceptance"
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify", "--wheel", str(tmp_path / "absent.whl"), "--output", str(output)],
    )
    with pytest.raises(RuntimeError, match="Pinned"):
        verifier.main()
    assert not output.exists()


@pytest.mark.parametrize(
    "requirement",
    [
        'streamlit==1.67.0; extra == "dashboard"',
        'streamlit>=1.69.0; extra == "dashboard"',
        "streamlit==1.69.0",
        'streamlit==1.69.0; extra == "other"',
        'streamlit==1.69.0; extra == "dashboard"',
    ],
)
def test_wheel_requirement_is_independent_of_installed_version(
    verifier: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requirement: str,
) -> None:
    """A matching donor cannot authenticate a wrong wheel or weakened extra pin."""
    monkeypatch.setattr(
        verifier,
        "tomllib",
        SimpleNamespace(
            loads=lambda _: {
                "project": {
                    "optional-dependencies": {"dashboard": ["streamlit==1.69.0"]}
                }
            }
        ),
    )
    monkeypatch.setattr(verifier.importlib.metadata, "version", lambda _: "1.69.0")
    wheel = tmp_path / "chipiron.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "chipiron-0.3.0.dist-info/METADATA",
            f"Name: chipiron\nRequires-Dist: {requirement}\n",
        )
        archive.writestr(verifier.HTML_PATH, "retained packaged resource")
    output = tmp_path / "acceptance"
    monkeypatch.setattr(
        sys, "argv", ["verify", "--wheel", str(wheel), "--output", str(output)]
    )
    calls = []

    def child(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert command[-1] == "1.69.0"
        assert command[-2] == str(output / "wheel")
        return subprocess.CompletedProcess(
            command, 0, stdout="child fixture", stderr=""
        )

    monkeypatch.setattr(verifier.subprocess, "run", child)
    if requirement != 'streamlit==1.69.0; extra == "dashboard"':
        with pytest.raises(RuntimeError, match="Wheel dashboard requirement"):
            verifier.main()
        assert not output.exists() and not calls
    else:
        # This checks parent/child binding, not actual Streamlit rendering.
        # The installed packaged-resource regression remains the real CI gate.
        with pytest.raises(SystemExit) as result:
            verifier.main()
        assert result.value.code == 0 and len(calls) == 1
        report = json.loads((output / "RESULT.json").read_text())
        assert report["streamlit_requirement"] == "streamlit==1.69.0"
        assert report["exit_code"] == 0
