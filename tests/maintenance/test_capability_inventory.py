"""Every discovered consumer extension needs a deliberate backend support decision."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DISCOVERY = runpy.run_path(str(ROOT / "scripts/capability_inventory.py"))
pytestmark = pytest.mark.fast


def test_owned_capability_inventory() -> None:
    """A new method, game, model or recipe cannot inherit an unreviewed parity claim."""
    inventory = json.loads((ROOT / "specs/capabilities.json").read_text())
    features = {row["id"]: row for row in inventory["features"]}
    assert inventory["schema"] == 1 and len(features) == len(inventory["features"])
    for row in features.values():
        for field in (
            "python",
            "rust",
            "owner",
            "reason",
            "follow_up",
            "domain",
            "numerical",
            "evidence",
        ):
            assert row[field], (row["id"], field)
        for path in row["evidence"]:
            assert (ROOT / path.split("::")[0]).is_file(), path
    actual, reviewed = DISCOVERY["discover"](ROOT), inventory["discovery"]
    assert actual.keys() == reviewed.keys(), (
        "New consumer module: decide backend support"
    )
    for path, digest in actual.items():
        decision = reviewed[path]
        assert decision["features"] and set(decision["features"]) <= features.keys()
        assert digest == decision["surface_sha256"], (
            f"Changed consumer extension: {path}; review support and paired evidence"
        )
    assert set(features) == {
        feature for row in reviewed.values() for feature in row["features"]
    }


@pytest.mark.parametrize(
    "before,after",
    [
        (
            "class SearchBackend:\n def observe(self): ...",
            "class SearchBackend:\n def observe(self): ...\n def prune(self): ...",
        ),
        (
            "def model(args):\n if args.model_kind == 'linear': pass",
            "def model(args):\n if args.model_kind == 'new': pass",
        ),
        (
            "_FEATURE_SUBSET_REGISTRY = {'full': 41}",
            "_FEATURE_SUBSET_REGISTRY = {'full': 41, 'new': 42}",
        ),
        (
            "class Config:\n backend: str = 'python'",
            "class Config:\n backend: str = 'rust'",
        ),
    ],
)
def test_actual_extension_discovery(before: str, after: str) -> None:
    """Negative controls use actual signatures, factory tags, schema registry and defaults."""
    assert DISCOVERY["python_surface"](before) != DISCOVERY["python_surface"](after)


def test_new_game_module_requires_a_decision(tmp_path: Path) -> None:
    """Module discovery, unlike a handwritten registry alone, sees a newly added game."""
    path = tmp_path / "src/chipiron/environments/new_game/bootstrap/__init__.py"
    assert DISCOVERY["discover"](tmp_path) == {}
    path.parent.mkdir(parents=True)
    path.write_text("# New game consumer\n")
    assert str(path.relative_to(tmp_path)) in DISCOVERY["discover"](tmp_path)
