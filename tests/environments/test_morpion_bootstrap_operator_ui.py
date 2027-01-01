"""High-value native Streamlit integration checks for navigation and operator safety."""

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from _pytest.monkeypatch import MonkeyPatch
    from streamlit.testing.v1 import AppTest


def _app(work_dir: Path) -> AppTest:
    """Run the real page composition with an isolated artifact directory."""
    from streamlit.testing.v1 import AppTest

    return AppTest.from_string(
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.app import run_dashboard_app\n"
        f"run_dashboard_app(Path({str(work_dir)!r}))\n",
        default_timeout=30,
    )


def test_dashboard_starts_without_desktop_imports(tmp_path: Path) -> None:
    """The actual Streamlit page must not acquire Qt/OpenGL desktop dependencies."""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import importlib.abc,os,sys\n"
                "os.environ['MPLBACKEND']='Agg'\n"
                "from pathlib import Path\n"
                "class RejectDesktop(importlib.abc.MetaPathFinder):\n"
                " def find_spec(self,fullname,path=None,target=None):\n"
                "  if fullname.split('.')[0] in "
                "{'PySide6','PyQt6','PyQt5','PySide2','OpenGL'}:\n"
                "   raise AssertionError('Desktop import in dashboard: '+fullname)\n"
                "sys.meta_path.insert(0,RejectDesktop())\n"
                "from tests.environments.test_morpion_bootstrap_operator_ui import _app\n"
                "app=_app(Path(sys.argv[1])).run()\n"
                "assert not app.exception, [e.message for e in app.exception]\n"
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_empty_pages_navigation_and_pipeline_controls(tmp_path: Path) -> None:
    """All five views handle empty artifacts and pipeline mode hides unsafe Start."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        bootstrap_config_from_args,
        save_bootstrap_config,
    )

    config = bootstrap_config_from_args(
        MorpionBootstrapArgs(work_dir=tmp_path, pipeline_mode="artifact_pipeline")
    )
    save_bootstrap_config(config, tmp_path / "bootstrap_config.json")
    app = _app(tmp_path).run()
    assert not app.exception
    assert app.radio(key="bootstrap_operator_page").value == "Overview"
    assert app.selectbox(key="operator_refresh_Overview").value == "15s"
    assert not app.json
    for page in ("Record", "Tree", "Evaluator", "Operations"):
        app.radio(key="bootstrap_operator_page").set_value(page).run()
        assert not app.exception, [e.message for e in app.exception]
        assert app.selectbox(key=f"operator_refresh_{page}").value == "Off"
    assert not {"Start", "Stop", "Restart"}.intersection(
        button.label for button in app.button
    )
    assert not (tmp_path / "control.json").exists()
    app.radio(key="bootstrap_operator_page").set_value("Overview").run()
    assert not app.exception and not app.json


def test_overview_never_deserializes_checkpoint(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A periodic overview refresh must not enter expensive tree or record readers."""
    from chipiron.environments.morpion.bootstrap.dashboard import (
        history_view,
        tree_inspector,
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Overview attempted an expensive artifact load")

    monkeypatch.setattr(
        history_view, "build_morpion_bootstrap_dashboard_data", forbidden
    )
    monkeypatch.setattr(
        history_view, "build_current_certified_record_board_view", forbidden
    )
    monkeypatch.setattr(
        tree_inspector, "build_morpion_bootstrap_tree_inspector_snapshot", forbidden
    )
    (tmp_path / "bootstrap_config.json").write_text("{}")
    app = _app(tmp_path).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception


def test_pending_edit_preview_precedes_apply(tmp_path: Path) -> None:
    """Operator edits preview a persistent request; no mutation occurs until apply."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        bootstrap_config_from_args,
        save_bootstrap_config,
    )

    save_bootstrap_config(
        bootstrap_config_from_args(
            MorpionBootstrapArgs(work_dir=tmp_path, pipeline_mode="single_process")
        ),
        tmp_path / "bootstrap_config.json",
    )
    app = _app(tmp_path).run()
    app.radio(key="bootstrap_operator_page").set_value("Operations").run()
    assert not app.exception
    next(
        w for w in app.checkbox if w.label == "Persist explicit override for max rows"
    ).check().run()
    next(w for w in app.number_input if w.label == "Max rows").set_value(42).run()
    assert not (tmp_path / "control.json").exists()
    assert any("max_rows" in str(frame.value) for frame in app.dataframe)
    next(w for w in app.button if w.label == "Apply changes").click().run()
    assert not app.exception
    assert json.loads((tmp_path / "control.json").read_text())["max_rows"] == 42
