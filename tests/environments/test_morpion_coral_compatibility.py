"""Coral recovery boundaries without changing scientific producers or guards."""

import copy
import importlib.metadata
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    fork,
    lifecycle,
    lifecycle_metadata,
    recipe_transition,
    sharded_training_v2,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.derived.cli import package_fingerprint
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    publication_records,
    validate_capsule,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.learning.actor_data import (
    ActorDataSelection,
    load_actor_dataset,
)
from chipiron.learning.torch_runtime import configure_torch_process_threads
from tests.environments.test_morpion_actor_data import _chunk, _reader, _state
from tests.environments.test_morpion_fork_contracts import (
    equal_state,
    initialize,
    semantic,
)
from tests.environments.test_morpion_lifecycle import inventory

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def parent(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Use native managed genesis; no Growth, training or supervisor is launched."""
    configure_torch_process_threads(intra_op=1, inter_op=1)
    root = tmp_path / "parent"
    initialize(root)
    # Fork preview probes an existing monitor lock without creating it.
    monitor = root / "resource_monitor"
    monitor.mkdir()
    (monitor / "owner.lock").touch(exist_ok=False)
    script = tmp_path / "inert.sh"
    script.write_text("#!/bin/bash\nexit 0\n")
    head = publication_records(
        load_bootstrap_run_state(root / "run_state.json").metadata
    )[-1]
    validate_capsule(root, head)
    return root, script, head


def test_matching_coral_recovers_native_graph_and_rng_without_relabelling(
    parent: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Cold ordinary recovery under the actual candidate, with immutable authority."""
    root, script, head = parent
    before = inventory(root)
    producer = head["scientific_identity"]["producer"]
    # Coral is bound by source fingerprint, not a version entry in this schema.
    assert "algorhino-coral" not in producer["packages"]
    sharded_training_v2._validate_producer(producer)
    lifecycle_metadata.source_identity(
        producer["identity"], lifecycle_metadata.Metadata()
    )
    assert (
        lifecycle.plan_start(root, "resume", cluster_script=script)["action"]
        == "resume"
    )
    equal_state(semantic(root), semantic(root))
    assert inventory(root) == before
    assert (
        validate_capsule(root, head)["scientific_identity"]
        == head["scientific_identity"]
    )


@pytest.mark.parametrize(
    "source,target",
    [
        (source, target)
        for source in ("0.2.0", "0.2.1", "0.3.0")
        for target in ("0.2.0", "0.2.1", "0.3.0")
    ],
)
def test_coral_source_pairs_require_exact_fingerprints(
    parent: tuple[Path, Path, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    target: str,
) -> None:
    """Synthetic source variants exercise both directions without legacy installs."""
    root, _, head = parent
    original = inventory(root)
    variants = {}
    for version in ("0.2.0", "0.2.1", "0.3.0"):
        path = tmp_path / version / "__init__.py"
        path.parent.mkdir()
        path.write_text(f"# Synthetic source variant {version}.\n")
        variants[version] = path
    recorded = copy.deepcopy(head["scientific_identity"]["producer"]["identity"])
    recorded["coral_source_sha256"] = package_fingerprint(variants[source].parent)
    before = copy.deepcopy(recorded)
    import_module = lifecycle_metadata.importlib.import_module
    monkeypatch.setattr(
        lifecycle_metadata.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(__file__=str(variants[target]))
            if name == "coral"
            else import_module(name)
        ),
    )
    if source == target:
        actual = lifecycle_metadata.source_identity(
            recorded, lifecycle_metadata.Metadata()
        )
        assert actual["coral_source_sha256"] == recorded["coral_source_sha256"]
    else:
        with pytest.raises(ValueError, match=r"^Installed coral source differs\.$"):
            lifecycle_metadata.source_identity(recorded, lifecycle_metadata.Metadata())
    assert recorded == before and inventory(root) == original


@pytest.mark.parametrize("operation", ["resume", "fork", "code", "recipe"])
def test_same_version_different_coral_source_refuses_without_mutation(
    parent: tuple[Path, Path, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Change only the observed source origin, never an installed file or producer."""
    root, script, head = parent
    before = inventory(root)
    version = importlib.metadata.version("algorhino-coral")
    fake = tmp_path / "different-coral" / "__init__.py"
    fake.parent.mkdir()
    fake.write_text("# Deliberately incompatible synthetic source.\n")
    import_module = lifecycle_metadata.importlib.import_module
    monkeypatch.setattr(
        lifecycle_metadata.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(__file__=str(fake))
            if name == "coral"
            else import_module(name)
        ),
    )
    child = tmp_path / "child"
    with pytest.raises(ValueError, match=r"^Installed coral source differs\.$"):
        if operation == "resume":
            lifecycle.plan_start(root, "resume", cluster_script=script)
        elif operation in {"fork", "code"}:
            fork.plan_fork(root, child, 300, 10000, upgrade_code=operation == "code")
        else:
            recipe_transition.transition(
                head,
                lifecycle_metadata.Metadata(),
                load_bootstrap_config(root / "bootstrap_config.json"),
                {},
                recipe_transition.RecipeChanges(training_batch_size=8),
                upgrade_code=True,
            )
    assert importlib.metadata.version("algorhino-coral") == version
    assert inventory(root) == before and not child.exists()


def test_actor_consumer_preserves_historical_dependency_and_policy_identities(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Synthetic reader output checks consumption only; native admission is not mocked in acceptance."""
    original = replace(
        _chunk("historical-observation"),
        source_identity=(("coral_source_sha256", "a" * 64), ("coral_version", "0.2.0")),
    )
    _reader(monkeypatch, (original,))
    dataset = load_actor_dataset(
        tmp_path, _state(), selection=ActorDataSelection(validation_fraction=0)
    )
    example = dataset.train[0]
    assert example.source_identity == original.source_identity
    assert example.chunk_sha256 == original.sha256
    assert example.pair.observation == original.observations[0]
