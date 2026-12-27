"""Event-specific indexing must preserve authenticated write evidence."""

import copy
import json
import shutil
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import prediction_origin_publication as p
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    publication_records,
    read_object,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_model_activation_edges import propose
from tests.environments.test_morpion_prediction_origin_writes import grow, tracked

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


class WrittenList(list[str]):
    """Keep list/JSON semantics, but expose a regression to per-node linear scans."""

    def __contains__(self, value: object) -> bool:
        """Reject a linear scan while retaining the original ordered list."""
        message = "Per-node membership must not scan the ordered written list"
        raise AssertionError(message)


@pytest.fixture(scope="module")
def prepared_membership(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Path]:
    """Earn one closed publication per worker; every trial owns a private copy.

    This non-continuous fixture binds relative artifacts, unlike managed parents
    whose enrollment requires their original absolute workspace root.
    """
    root = tmp_path_factory.mktemp("prediction-membership-preparation")
    with pytest.MonkeyPatch.context() as monkeypatch:
        local_leaderboard(monkeypatch, root)
        args, paths, _ = setup_activation(
            root / "work", prediction_origin_tracking=True
        )
        assert propose(args).patch_written
        grow(args, paths)
    return args, paths.work_dir


def fixture(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared_membership: tuple[Any, Path],
) -> Any:
    """Restore independent bytes with both inherited and actual applied origins."""
    local_leaderboard(monkeypatch, root)
    args, source = prepared_membership
    paths = MorpionBootstrapPaths.from_work_dir(shutil.copytree(source, root / "work"))
    args = replace(args, work_dir=paths.work_dir)
    state = load_bootstrap_run_state(paths.run_state_path)
    head = copy.deepcopy(publication_records(state.metadata)[-1])
    descriptor = read_object(paths.work_dir / head["descriptor_path"])
    return args, paths, head, descriptor


def test_membership_preparation_preserves_private_authenticated_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared_membership: tuple[Any, Path],
) -> None:
    """Real readers authenticate copied bytes; damage cannot reach another trial."""
    source = prepared_membership[1]
    with monkeypatch.context() as patch:
        _, first, head, _ = fixture(tmp_path / "first", patch, prepared_membership)
    with monkeypatch.context() as patch:
        _, second, _, _ = fixture(tmp_path / "second", patch, prepared_membership)
    expected = tracked(MorpionBootstrapPaths.from_work_dir(source))
    assert tracked(first) == tracked(second) == expected
    for path in source.rglob("*"):
        if path.is_file():
            copies = [
                root / path.relative_to(source)
                for root in (first.work_dir, second.work_dir)
            ]
            assert all(target.read_bytes() == path.read_bytes() for target in copies)
            assert (
                len({(p.stat().st_dev, p.stat().st_ino) for p in (path, *copies)}) == 3
            )
    evidence = (first.work_dir / head["descriptor_path"]).parent / p.EVIDENCE
    evidence.write_bytes(b"damaged private evidence")
    with pytest.raises(ValueError):
        tracked(first)
    assert tracked(second) == expected
    assert tracked(MorpionBootstrapPaths.from_work_dir(source)) == expected


def rewrite(paths: Any, head: Any, descriptor: Any, evidence: Any) -> None:
    """Rebind test evidence only, bypassing the outer seal to exercise inner checks."""
    path = (paths.work_dir / head["descriptor_path"]).parent / p.EVIDENCE
    path.write_text(json.dumps(evidence))
    descriptor["prediction_lineage"]["evidence_sha256"] = file_digest(path)
    head["prediction_lineage"] = descriptor["prediction_lineage"]
    for entry in descriptor["files"]:
        if entry["path"] == p.EVIDENCE:
            entry.update(sha256=file_digest(path), size=path.stat().st_size)


@pytest.mark.parametrize("operation", ["seal", "read"])
def test_index_once_without_changing_written_lists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    prepared_membership: tuple[Any, Path],
) -> None:
    """Both production operations index once per event and leave ordered bytes intact."""
    args, paths, _, _ = fixture(tmp_path, monkeypatch, prepared_membership)
    before = tracked(paths)
    indexed: Counter[int] = Counter()
    retained: list[WrittenList] = []

    def instrument(events: Any) -> None:
        for event in events.values():
            written = WrittenList(event["written"])
            retained.append(written)  # Prevent object-ID reuse during this operation.
            event["written"] = written

    def index(values: Any = ()) -> Any:
        if isinstance(values, WrittenList):
            indexed[id(values)] += 1
        return set(values)

    monkeypatch.setattr(p, "set", index, raising=False)
    if operation == "read":
        original_read = p.read_object

        def read(path: Path) -> Any:
            value = original_read(path)
            if path.name == p.EVIDENCE:
                instrument(value["events"])
            return value

        monkeypatch.setattr(p, "read_object", read)
        assert tracked(paths) == before
    else:
        original_seal = p.seal_prediction_origins

        def seal(tracker: Any, publication: Any, checkpoint: Path, **kw: Any) -> Any:
            instrument(tracker.evidence)
            original_events = copy.deepcopy(tracker.evidence)
            result = original_seal(tracker, publication, checkpoint, **kw)
            sealed = read_object(publication.staging / p.EVIDENCE)
            for sha, event in original_events.items():
                if sha in sealed["events"]:
                    assert sealed["events"][sha] == event
                    assert tracker.evidence[sha] == event
            return result

        monkeypatch.setattr(p, "seal_prediction_origins", seal)
        grow(args, paths)
    assert retained and indexed
    assert set(indexed.values()) == {1}
    assert all(isinstance(written, list) for written in retained)


@pytest.mark.parametrize("damage", ["duplicate", "container", "type", "unknown"])
def test_index_does_not_hide_invalid_written_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
    prepared_membership: tuple[Any, Path],
) -> None:
    """Rehashed patch events still reject duplicates, wrong types and unknown nodes."""
    _, paths, head, descriptor = fixture(tmp_path, monkeypatch, prepared_membership)
    root = (paths.work_dir / head["descriptor_path"]).parent
    evidence = read_object(root / p.EVIDENCE)
    event = next(
        e for e in evidence["events"].values() if e["kind"] == "accepted_patch"
    )
    written = event["written"]
    assert written
    event["written"] = {
        "duplicate": [*written, written[0]],
        "container": "not-a-list",
        "type": [*written, 1],
        "unknown": [*written, "not-a-created-node"],
    }[damage]
    rewrite(paths, head, descriptor, evidence)
    with pytest.raises(ValueError, match="Invalid observed write IDs"):
        p.read_prediction_evidence(paths.work_dir, head, descriptor)


def test_seal_rejects_another_events_written_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared_membership: tuple[Any, Path],
) -> None:
    """The union of all written nodes cannot authorize an event-specific assignment."""
    args, paths, _, _ = fixture(tmp_path, monkeypatch, prepared_membership)
    original = p.seal_prediction_origins

    def seal(tracker: Any, publication: Any, checkpoint: Path, **kw: Any) -> Any:
        node, wrong = next(
            (node, other)
            for node in tracker.current
            for other in tracker.current.values()
            if node not in tracker.evidence[other.evidence_sha256]["written"]
        )
        tracker.current[node] = wrong
        return original(tracker, publication, checkpoint, **kw)

    monkeypatch.setattr(p, "seal_prediction_origins", seal)
    with pytest.raises(ValueError, match="Current origin differs from actual observed"):
        grow(args, paths)


@pytest.mark.parametrize("changed", [False, True])
def test_imported_events_have_their_own_membership_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
    prepared_membership: tuple[Any, Path],
) -> None:
    """The imported fast path indexes authenticated events and still rejects rewrites."""
    _, paths, head, descriptor = fixture(tmp_path, monkeypatch, prepared_membership)
    ancestor = p.read_prediction_evidence(paths.work_dir, head, descriptor)
    assert ancestor is not None
    root = (paths.work_dir / head["descriptor_path"]).parent
    evidence = read_object(root / p.EVIDENCE)
    evidence["imported_source"] = {"test": "authenticated-ancestor-boundary"}
    if changed:
        event = next(
            e for e in evidence["events"].values() if e["kind"] == "accepted_patch"
        )
        event["written"] = []
    rewrite(paths, head, descriptor, evidence)
    # Only the ancestor-loading boundary is supplied by the fixture. The real
    # reader still checks event equality, current origin/value equality and IDs.
    monkeypatch.setattr(p, "read_imported_origins", lambda *_a, **_kw: ancestor)
    if changed:
        with pytest.raises(ValueError, match="Imported prediction event was rewritten"):
            p.read_prediction_evidence(paths.work_dir, head, descriptor)
    else:
        result = p.read_prediction_evidence(paths.work_dir, head, descriptor)
        assert result is not None
        assert result.current == ancestor.current
        assert result.evidence == ancestor.evidence
        assert result.source_values == ancestor.source_values
