"""Exact released dependency qualification without adopting older provenance."""

import importlib.metadata
import json
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
    ShardedTrainingGenerationView,
    read_closed_manifest,
)
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    ScientificExportError,
    _producer,
    load_scientific_training_generation,
    save_scientific_training_generation,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed
from tests.environments.test_morpion_sharded_training_v2 import PRODUCER, nodes_fixture

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("layout", ["catalogued", "closed"])
def test_released_producer_records_exact_identity(tmp_path: Path, layout: str) -> None:
    """Both layouts record the installed release and restore with both readers."""
    identity = _producer(PRODUCER)
    assert identity["packages"]["algorhino-anemone"] == "0.9.0"
    assert identity["packages"]["atomheart"] == "0.3.2"
    assert identity["packages"]["valanga"] == "0.3.0"
    assert identity["identity"] == PRODUCER
    assert identity["api_sha256"]
    if layout == "closed":
        path = closed(tmp_path / "source")
        assert read_closed_manifest(path)["producer"] == identity
        restored = load_closed_scientific_snapshot(path)
    else:
        path, _ = save_scientific_training_generation(
            nodes=nodes_fixture(),
            root_node_id="0",
            output_dir=tmp_path / "source",
            generation=1,
            producer=PRODUCER,
        )
        restored = load_scientific_training_generation(path)
    assert json.loads(path.read_text())["producer"] == identity
    assert restored.provenance["producer"] == identity
    with ShardedTrainingGenerationView(
        path,
        cache_dir=tmp_path / "cache",
        allow_closed_snapshot=layout == "closed",
        allow_scientific_v2=layout == "catalogued",
    ) as view:
        assert view.provenance == restored.provenance
        assert tuple(view.iter_nodes_in_export_order()) == restored.snapshot.nodes


@pytest.mark.parametrize(
    "package,version",
    [
        ("algorhino-anemone", "0.3.1"),
        ("algorhino-anemone", "0.4.0"),
        ("algorhino-anemone", "0.4.1"),
        ("algorhino-anemone", "0.5.0"),
        ("algorhino-anemone", "0.5.0rc1"),
        ("algorhino-anemone", "0.5.0+unqualified"),
        ("algorhino-anemone", "0.6.0"),
        ("algorhino-anemone", "0.6.0rc1"),
        ("algorhino-anemone", "0.6.0+unqualified"),
        ("algorhino-anemone", "0.7.0"),
        ("algorhino-anemone", "0.7.0rc1"),
        ("algorhino-anemone", "0.7.0+unqualified"),
        ("algorhino-anemone", "0.8.0"),
        ("algorhino-anemone", "0.9.0rc1"),
        ("algorhino-anemone", "0.9.0+unqualified"),
        ("algorhino-anemone", "0.8.0rc1"),
        ("algorhino-anemone", "0.8.0+unqualified"),
        ("atomheart", "0.3.0"),
        ("atomheart", "0.3.1"),
        ("atomheart", "0.3.3"),
        ("atomheart", "0.3.2rc1"),
        ("atomheart", "0.3.2+unqualified"),
        ("valanga", "0.4.0"),
    ],
)
def test_unqualified_dependency_refused_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package: str, version: str
) -> None:
    """Other versions cannot publish even if their imports happen to work."""
    installed_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: version if name == package else installed_version(name),
    )
    destination = tmp_path / "refused"
    with pytest.raises(
        ScientificExportError, match="unsupported scientific dependency"
    ):
        closed(destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "change",
    [
        "old-package",
        "previous-release",
        "previous-native-release",
        "previous-0.8-release",
        "previous-atomheart",
        "api",
        "previous-atomheart-api",
        "state-contract",
        "config",
    ],
)
def test_previous_or_changed_provenance_is_not_reinterpreted(
    tmp_path: Path, change: str
) -> None:
    """Only a newly generated fixture is changed; readers never rewrite its identity."""
    path = closed(tmp_path / "source")
    manifest = json.loads(path.read_text())
    producer = manifest["producer"]
    if change == "old-package":
        # Reproduce an older recorded package identity without reading history.
        producer["packages"]["algorhino-anemone"] = "0.3.1"
    elif change == "previous-release":
        producer["packages"]["algorhino-anemone"] = "0.5.0"
    elif change == "previous-native-release":
        producer["packages"]["algorhino-anemone"] = "0.7.0"
    elif change == "previous-0.8-release":
        producer["packages"]["algorhino-anemone"] = "0.8.0"
    elif change == "previous-atomheart":
        producer["packages"]["atomheart"] = "0.3.1"
    elif change == "api":
        key = next(iter(producer["api_sha256"]))
        producer["api_sha256"][key] = "0" * 64
    elif change == "previous-atomheart-api":
        # Exact codec hash from the previous 0.3.1 candidate contract.
        producer["api_sha256"]["atomheart.games.morpion.checkpoints"] = (
            "7650ff7d9f4fa90484757499c79f664d99755aec6b385fdc663ce84ae3433865"
        )
    elif change == "state-contract":
        producer["state_ref_contract"] = "unknown"
    else:
        producer["identity"]["config_sha256"] = "invalid"
    path.write_text(json.dumps(manifest))
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    for reader in (read_closed_manifest, load_closed_scientific_snapshot):
        with pytest.raises(ScientificExportError, match=r"identity|config SHA256"):
            reader(path)
    with (
        pytest.raises(ScientificExportError, match=r"identity|config SHA256"),
        ShardedTrainingGenerationView(
            path, cache_dir=tmp_path / "cache", allow_closed_snapshot=True
        ),
    ):
        pass
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


@pytest.mark.parametrize(
    "change", ["previous-anemone", "previous-atomheart", "previous-atomheart-api"]
)
def test_catalogued_matching_old_provenance_refused_by_both_readers(
    tmp_path: Path, change: str
) -> None:
    """Matching catalog/manifest claims must also match the installed producer."""
    path, _ = save_scientific_training_generation(
        nodes=nodes_fixture(),
        root_node_id="0",
        output_dir=tmp_path / "source",
        generation=1,
        producer=PRODUCER,
    )
    catalog_path = path.parent.parent / "manifest.json"
    original = {p: p.read_bytes() for p in (catalog_path, path)}
    intact = load_scientific_training_generation(path)
    assert intact.provenance["producer"]["packages"]["atomheart"] == "0.3.2"
    with ShardedTrainingGenerationView(
        path, cache_dir=tmp_path / "cache", allow_scientific_v2=True
    ) as view:
        assert view.provenance == intact.provenance
        assert tuple(view.iter_nodes_in_export_order()) == intact.snapshot.nodes

    for document, contents in original.items():
        manifest = json.loads(contents)
        producer = manifest["producer"]
        if change == "previous-anemone":
            producer["packages"]["algorhino-anemone"] = "0.5.0"
        elif change == "previous-atomheart":
            producer["packages"]["atomheart"] = "0.3.1"
        else:
            # Keep version 0.3.2, but claim the exact 0.3.1 codec bytes.
            producer["api_sha256"]["atomheart.games.morpion.checkpoints"] = (
                "7650ff7d9f4fa90484757499c79f664d99755aec6b385fdc663ce84ae3433865"
            )
        document.write_text(json.dumps(manifest))
    assert (
        json.loads(path.read_bytes())["producer"]
        == json.loads(catalog_path.read_bytes())["producer"]
    )
    changed = {p: p.read_bytes() for p in original}
    with pytest.raises(ScientificExportError, match="incompatible producer/codec"):
        load_scientific_training_generation(path)
    with (
        pytest.raises(ScientificExportError, match="incompatible producer/codec"),
        ShardedTrainingGenerationView(
            path, cache_dir=tmp_path / "cache", allow_scientific_v2=True
        ),
    ):
        pass
    assert {p: p.read_bytes() for p in original} == changed

    # Restore only this temporary fixture, never any historical artifact.
    for document, contents in original.items():
        document.write_bytes(contents)
    assert load_scientific_training_generation(path) == intact
    with ShardedTrainingGenerationView(
        path, cache_dir=tmp_path / "cache", allow_scientific_v2=True
    ) as view:
        assert view.provenance == intact.provenance
        assert tuple(view.iter_nodes_in_export_order()) == intact.snapshot.nodes


@pytest.mark.parametrize("version", ["0.3.1", "0.3.2+unqualified"])
def test_unqualified_decoder_refused_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    """A compatible-looking decoder must not bypass either reader's exact guard."""
    path, _ = save_scientific_training_generation(
        nodes=nodes_fixture(),
        root_node_id="0",
        output_dir=tmp_path / "source",
        generation=1,
        producer=PRODUCER,
    )
    installed_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: version if name == "atomheart" else installed_version(name),
    )
    with pytest.raises(ScientificExportError, match="unsupported canonical decoder"):
        load_scientific_training_generation(path)
    with (
        pytest.raises(ValueError, match="Unsupported scientific state-reference"),
        ShardedTrainingGenerationView(
            path, cache_dir=tmp_path / "cache", allow_scientific_v2=True
        ),
    ):
        pass
