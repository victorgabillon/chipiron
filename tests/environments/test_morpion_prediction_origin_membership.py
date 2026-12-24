"""Event-specific indexing must preserve authenticated write evidence."""

import copy
import json
from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import prediction_origin_publication as p
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    publication_records,
    read_object,
)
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


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Reuse a tiny real publication with both inherited and applied origins."""
    local_leaderboard(monkeypatch, root)
    args, paths, _ = setup_activation(root / "work", prediction_origin_tracking=True)
    assert propose(args).patch_written
    state = grow(args, paths)
    head = copy.deepcopy(publication_records(state.metadata)[-1])
    descriptor = read_object(paths.work_dir / head["descriptor_path"])
    return args, paths, head, descriptor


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Both production operations index once per event and leave ordered bytes intact."""
    args, paths, _, _ = fixture(tmp_path, monkeypatch)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Rehashed patch events still reject duplicates, wrong types and unknown nodes."""
    _, paths, head, descriptor = fixture(tmp_path, monkeypatch)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The union of all written nodes cannot authorize an event-specific assignment."""
    args, paths, _, _ = fixture(tmp_path, monkeypatch)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    """The imported fast path indexes authenticated events and still rejects rewrites."""
    _, paths, head, descriptor = fixture(tmp_path, monkeypatch)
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
