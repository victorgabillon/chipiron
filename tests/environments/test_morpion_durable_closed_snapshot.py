"""The closed-layout adapter shares one durable capsule/receipt transaction."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import pytest

from chipiron.environments.morpion.bootstrap import (
    generation_publication as publication,
)
from chipiron.environments.morpion.bootstrap import (
    load_bootstrap_run_state,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    PUBLICATION_KEY,
    GenerationPublicationError,
    capsule_lease,
    capsule_path,
    publication_records,
    validate_capsule,
)
from chipiron.environments.morpion.bootstrap.pv_family_targets import (
    PvFamilyTargetPolicy,
)
from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
    ShardedTrainingGenerationView,
)
from tests.environments.morpion_atomic_reevaluation_helpers import (
    accepted,
    publish_proposal,
    setup_atomic,
)
from tests.environments.morpion_durable_closed_helpers import (
    ClosedPublicationRunner,
    run_closed_publication,
    setup_closed_baseline,
)
from tests.environments.morpion_durable_v2_helpers import publish_scientific_patch


def test_stable_pin_is_durable_before_new_closed_capsule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish an unread head with its existing read-only lifetime lease ready."""
    args, paths, _ = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    before = paths.run_state_path.read_bytes()
    actual_sync, actual_publish = (
        publication.sync_artifact,
        publication.publish_directory_if_absent,
    )
    synced: set[Path] = set()
    identities: dict[str, int] = {}

    def sync(path: Path, root: Path) -> None:
        actual_sync(path, root)
        synced.add(path)

    def publish(staging: Path, final: Path, root: Path) -> None:
        if final.parent == tmp_path / "generation_publications_v3/objects":
            pin = tmp_path / "generation_publications_v3/pins" / f"{final.name}.lock"
            assert pin.is_file() and pin in synced
            assert paths.run_state_path.read_bytes() == before
            identities[final.name] = pin.stat().st_ino
        actual_publish(staging, final, root)

    monkeypatch.setattr(publication, "sync_artifact", sync)
    monkeypatch.setattr(publication, "publish_directory_if_absent", publish)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    state = run_closed_publication(args, runner)
    record = publication_records(state.metadata)[-1]
    assert state.generation == 2 and set(identities) == {record["id"]}
    pin = tmp_path / "generation_publications_v3/pins" / f"{record['id']}.lock"
    assert pin.stat().st_ino == identities[record["id"]]
    with capsule_lease(tmp_path, record["id"], version=3, create=False):
        assert pin.stat().st_ino == identities[record["id"]]


def test_pin_durability_failure_never_commits_closed_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve old authority if preparing the new operational input fails."""
    args, paths, _ = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    before = paths.run_state_path.read_bytes()
    actual_sync = publication.sync_artifact

    def sync(path: Path, root: Path) -> None:
        if path.suffix == ".lock":
            message = "injected pin fsync failure"
            raise OSError(message)
        actual_sync(path, root)

    monkeypatch.setattr(publication, "sync_artifact", sync)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    with pytest.raises(OSError, match="injected pin fsync failure"):
        run_closed_publication(args, runner)
    assert paths.run_state_path.read_bytes() == before
    assert len(list((tmp_path / "generation_publications_v3/objects").iterdir())) == 1


@pytest.mark.fast
def test_closed_commit_retry(tmp_path: Path) -> None:
    """Verify closed commit retry."""
    args, paths, initial = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    state = run_closed_publication(args, runner)
    assert state.generation == 2 and runner.apply_calls == 1
    assert state.metadata[PUBLICATION_KEY]["schema_version"] == 3
    assert set(receipt_ledger(state)) == {"patch-1"}
    ref = load_closed_scientific_snapshot(tmp_path / state.latest_tree_snapshot_path)
    assert ref.creation_generations == {"root": 1, "leaf": 1, "new": 2}
    assert ref.snapshot.nodes[1].parent_ids == ("root", "new")
    with ShardedTrainingGenerationView(
        tmp_path / state.latest_tree_snapshot_path,
        allow_closed_snapshot=True,
        cache_dir=tmp_path / "cache",
    ) as view:
        assert tuple(view.iter_nodes_in_export_order()) == ref.snapshot.nodes
        assert view.provenance == ref.provenance
    for record in publication_records(state.metadata):
        seal = validate_capsule(tmp_path, record)
        scientific = [
            e["path"]
            for e in seal["files"]
            if e["path"].startswith("scientific_snapshot/")
        ]
        assert sorted(scientific) == [
            "scientific_snapshot/generation.json",
            "scientific_snapshot/records.jsonl",
            "scientific_snapshot/updates.jsonl",
        ]
        assert "catalog_sha256" not in record["scientific_identity"]
    restarted = ClosedPublicationRunner()
    recovered = run_closed_publication(args, restarted, max_cycles=0)
    assert recovered.generation == 2 and restarted.apply_calls == 0
    assert not paths.pipeline_reevaluation_patch_path.exists()
    from tests.environments.morpion_durable_closed_helpers import publish_closed_patch

    publish_closed_patch(paths, "patch-2")
    third_runner = ClosedPublicationRunner()
    third_runner.grow_delta = 1
    third = run_closed_publication(args, third_runner)
    assert third.generation == 3
    assert load_closed_scientific_snapshot(
        tmp_path / initial.latest_tree_snapshot_path
    ).creation_generations == {"root": 1, "leaf": 1}


@pytest.mark.parametrize("policy", get_args(PvFamilyTargetPolicy))
@pytest.mark.parametrize("confidence", ["legacy_v1", "selected_value_v2"])
def test_closed_dataset_all_policies(
    tmp_path: Path, policy: str, confidence: str
) -> None:
    """Verify closed dataset all policies."""
    from chipiron.environments.morpion.bootstrap.cycle_dataset import (
        extract_rows_from_training_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.streaming_dataset import (
        IndexedDatasetSource,
        disk_dataset_context,
    )
    from chipiron.environments.morpion.learning import (
        save_morpion_supervised_rows_streaming,
    )

    args, _paths, state = setup_closed_baseline(tmp_path)
    args = replace(
        args, dataset_family_target_policy=policy, dataset_confidence_policy=confidence
    )
    source = tmp_path / state.latest_tree_snapshot_path
    ref = load_closed_scientific_snapshot(source)
    with ShardedTrainingGenerationView(
        source, allow_closed_snapshot=True, cache_dir=tmp_path / "cache"
    ) as view:
        kwargs = dict(
            args=args,
            snapshot=ref.snapshot,
            generation=1,
            value_contracts=ref.value_contracts,
            source_provenance=ref.provenance,
        )
        if confidence == "selected_value_v2" and policy.startswith("pv_exact_then_"):
            with pytest.raises(ValueError, match="gates pv_exact_then"):
                extract_rows_from_training_snapshot(**kwargs)
            with (
                pytest.raises(ValueError, match="gates pv_exact_then"),
                disk_dataset_context(IndexedDatasetSource(view), args),
            ):
                pass
            return
        expected = extract_rows_from_training_snapshot(**kwargs)
        with disk_dataset_context(IndexedDatasetSource(view), args) as ctx:
            stream = ctx.stream(1)
            assert (
                tuple(stream.rows) == expected.rows
                and stream.metadata == expected.metadata
            )
            save_morpion_supervised_rows_streaming(
                rows=ctx.rows(),
                metadata=stream.metadata,
                path=tmp_path / "indexed.jsonl",
            )
        save_morpion_supervised_rows_streaming(
            rows=expected.rows,
            metadata=expected.metadata,
            path=tmp_path / "reference.jsonl",
        )
        assert (tmp_path / "indexed.jsonl").read_bytes() == (
            tmp_path / "reference.jsonl"
        ).read_bytes()


@pytest.mark.parametrize(
    "target", ["records", "updates", "checkpoint", "model", "seal"]
)
def test_committed_corruption_fails_even_with_cache(
    tmp_path: Path, target: str
) -> None:
    """Verify committed corruption fails even with cache."""
    args, paths, state = setup_closed_baseline(tmp_path)
    source = tmp_path / state.latest_tree_snapshot_path
    with ShardedTrainingGenerationView(
        source, allow_closed_snapshot=True, cache_dir=tmp_path / "cache"
    ):
        pass
    record = publication_records(state.metadata)[0]
    seal = validate_capsule(tmp_path, record)
    victims = {
        "records": source.parent / "records.jsonl",
        "updates": source.parent / "updates.jsonl",
        "checkpoint": tmp_path / state.latest_runtime_checkpoint_path,
        "seal": tmp_path / record["descriptor_path"],
        "model": capsule_path(tmp_path, record["id"], 3)
        / seal["model_pins"][0]["path"]
        / "param.pt",
    }
    with victims[target].open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises((ValueError, OSError)):
        run_closed_publication(args, ClosedPublicationRunner(), max_cycles=0)
    with pytest.raises((ValueError, OSError)):
        ShardedTrainingGenerationView(
            source, allow_closed_snapshot=True, cache_dir=tmp_path / "cache"
        )
    assert paths.run_state_path.exists()


def test_previous_reader_pinned_across_new_head(tmp_path: Path) -> None:
    """Verify previous reader pinned across new head."""
    args, paths, state = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    source = tmp_path / state.latest_tree_snapshot_path
    record = publication_records(state.metadata)[0]
    with ShardedTrainingGenerationView(
        source, allow_closed_snapshot=True, cache_dir=tmp_path / "cache"
    ) as view:
        expected = tuple(view.iter_nodes_in_export_order())
        runner = ClosedPublicationRunner()
        runner.grow_delta = 1
        current = run_closed_publication(args, runner)
        assert current.generation == 2
        with (
            pytest.raises(BlockingIOError),
            capsule_lease(
                tmp_path, record["id"], version=3, exclusive=True, nonblocking=True
            ),
        ):
            pass
        assert tuple(view.iter_nodes_in_export_order()) == expected
        view.validate_source_identity()
    with capsule_lease(
        tmp_path, record["id"], version=3, exclusive=True, nonblocking=True
    ):
        pass


def test_concurrent_growth_owner_and_source_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify concurrent growth owner and source pin."""
    import subprocess
    import sys

    import chipiron.environments.morpion.bootstrap.generation_publication as pub

    args, paths, initial = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    record = publication_records(initial.metadata)[0]
    original = pub.DurableGenerationPublication.publish

    def publish(self: Any, state: Any, **kwargs: Any) -> Any:
        """Publish."""
        with (
            pytest.raises(BlockingIOError),
            capsule_lease(
                tmp_path, record["id"], version=3, exclusive=True, nonblocking=True
            ),
        ):
            pass
        code = "from pathlib import Path; from chipiron.environments.morpion.bootstrap import MorpionBootstrapPaths; from chipiron.environments.morpion.bootstrap.generation_publication_io import growth_receipt_ownership; import sys;\nwith growth_receipt_ownership(MorpionBootstrapPaths.from_work_dir(Path(sys.argv[1]))): pass"
        result = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)], capture_output=True, timeout=20
        )
        assert result.returncode != 0 and b"BlockingIOError" in result.stderr
        return original(self, state, **kwargs)

    monkeypatch.setattr(pub.DurableGenerationPublication, "publish", publish)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    run_closed_publication(args, runner)
    with capsule_lease(
        tmp_path, record["id"], version=3, exclusive=True, nonblocking=True
    ):
        pass


def test_private_and_published_uncommitted_are_invisible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify private and published uncommitted are invisible."""
    import chipiron.environments.morpion.bootstrap.generation_publication as pub

    args, paths, _state = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    original = pub.publish_directory_if_absent

    def publish(staging: Path, final: Path, root: Path) -> Any:
        """Publish."""
        if final.parent.name != "objects":
            return original(staging, final, root)
        for p in [staging / "scientific_snapshot/generation.json"]:
            with pytest.raises(GenerationPublicationError):
                load_closed_scientific_snapshot(p)
        original(staging, final, root)
        with pytest.raises(GenerationPublicationError):
            load_closed_scientific_snapshot(
                final / "scientific_snapshot/generation.json"
            )
        assert (
            publication_records(
                json.loads(paths.run_state_path.read_text())["metadata"]
            )[-1]["generation"]
            == 1
        )
        return None

    monkeypatch.setattr(pub, "publish_directory_if_absent", publish)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    run_closed_publication(args, runner)


@pytest.mark.parametrize(
    "change",
    [
        "record",
        "new_record",
        "updates",
        "producer",
        "codec",
        "checkpoint",
        "model",
        "source",
        "transfer",
    ],
)
def test_changed_attempt_or_source_never_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """Inject into live inputs, then refuse without advancing checkpoint/receipt/cursor."""
    import chipiron.environments.morpion.bootstrap.generation_publication as pub

    args, paths, _ = setup_atomic(tmp_path)
    publish_proposal(paths, identifier="accepted-before-corruption")
    initial = run_closed_publication(args, ClosedPublicationRunner())
    assert accepted(initial) is not None and receipt_ledger(initial)
    pending = publish_proposal(paths, identifier="must-not-be-accepted")
    previous = paths.run_state_path.read_bytes()
    checkpoint = tmp_path / initial.latest_runtime_checkpoint_path
    checkpoint_bytes = checkpoint.read_bytes()
    pending_bytes = paths.pipeline_reevaluation_patch_path.read_bytes()
    original = pub.DurableGenerationPublication.prepare_capsule
    witness: dict[str, Any] = {}
    commits: list[int] = []
    actual_publish = pub.DurableGenerationPublication.publish

    def observe_publish(self: Any, state: Any, **kwargs: Any) -> Any:
        """Count attempts to enter the final publication boundary."""
        commits.append(state.generation)
        return actual_publish(self, state, **kwargs)

    def mutate_file(path: Path, content: bytes) -> None:
        """Missing/moved files are fixture errors, never scientific refusals."""
        assert path.is_file()
        before = path.read_bytes()
        assert before != content
        path.write_bytes(content)
        assert path.read_bytes() == content
        witness.update(
            injected=True,
            path=str(path.relative_to(tmp_path)),
            before_sha256=hashlib.sha256(before).hexdigest(),
            after_sha256=hashlib.sha256(content).hexdigest(),
        )

    def prepare(self: Any, state: Any, **kwargs: Any) -> Any:
        """Mutate private inputs before sealing, or the committed source after sealing."""
        source = tmp_path / state.latest_tree_snapshot_path
        assert source.is_file() and source.parent.parent == self.staging
        assert self._sealed is None
        witness.update(change=change, phase="before-seal")
        if change == "source":
            result = original(self, state, **kwargs)
            assert self._sealed is not None and not source.exists()
            sealed = tmp_path / self._sealed[0].latest_tree_snapshot_path
            assert sealed.is_file() and "/objects/" in str(sealed)
            source = tmp_path / initial.latest_tree_snapshot_path
            witness.update(phase="after-seal-before-acceptance", sealed=str(sealed))
            data = json.loads(source.read_text())
            witness.update(
                field="producer.identity.revision",
                before=data["producer"]["identity"]["revision"],
                after="tampered-parent",
            )
            assert witness["before"] != witness["after"]
            data["producer"]["identity"]["revision"] = witness["after"]
            mutate_file(source, json.dumps(data).encode())
            return result
        if change in {"record", "new_record", "updates"}:
            path = source.parent / (
                "updates.jsonl" if change == "updates" else "records.jsonl"
            )
            rows = path.read_text().splitlines()
            node_id = "new" if change == "new_record" else "root"
            i = next(
                i
                for i, raw in enumerate(rows)
                if json.loads(raw).get("node_id") == node_id
            )
            row = json.loads(rows[i])
            field = "node_id" if change == "updates" else "creation_generation"
            witness.update(node_id=node_id, field=field, before=row[field])
            row[field] = "foreign-root" if change == "updates" else row[field] + 1
            witness["after"] = row[field]
            rows[i] = json.dumps(row)
            mutate_file(path, ("\n".join(rows) + "\n").encode())
        elif change in {"producer", "codec"}:
            data = json.loads(source.read_text())
            if change == "producer":
                witness.update(field="producer.identity.revision")
                data["producer"]["identity"]["revision"] = "different"
            else:
                witness.update(field="producer.state_ref_contract")
                data["producer"]["state_ref_contract"] = "unknown"
            mutate_file(source, json.dumps(data).encode())
        elif change == "checkpoint":
            witness.update(
                field="latest_runtime_checkpoint_path",
                before=state.latest_runtime_checkpoint_path,
                after=initial.latest_runtime_checkpoint_path,
            )
            assert witness["before"] != witness["after"]
            assert (tmp_path / witness["before"]).is_file() and checkpoint.is_file()
            state = replace(
                state,
                latest_runtime_checkpoint_path=initial.latest_runtime_checkpoint_path,
            )
            witness["injected"] = (
                state.latest_runtime_checkpoint_path == witness["after"]
            )
        elif change == "model":
            witness.update(
                field="model_pins[0].sha256",
                before=self.model_pins[0]["sha256"],
                after="0" * 64,
            )
            assert witness["before"] != witness["after"]
            self.model_pins[0]["sha256"] = "0" * 64
            witness["injected"] = self.model_pins[0]["sha256"] == witness["after"]
        elif change == "transfer":
            witness.update(
                field="closed_validation.manifest_sha256",
                before=self.closed_validation["manifest_sha256"],
                after="0" * 64,
            )
            assert witness["before"] != witness["after"]
            self.closed_validation["manifest_sha256"] = "0" * 64
            witness["injected"] = (
                self.closed_validation["manifest_sha256"] == witness["after"]
            )
        return original(self, state, **kwargs)

    monkeypatch.setattr(pub.DurableGenerationPublication, "prepare_capsule", prepare)
    monkeypatch.setattr(pub.DurableGenerationPublication, "publish", observe_publish)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    # In particular, FileNotFoundError from an obsolete staging path cannot pass.
    with pytest.raises(ValueError) as refusal:
        run_closed_publication(args, runner)
    assert witness.get("injected") is True and runner.apply_calls == 1 and not commits
    assert paths.run_state_path.read_bytes() == previous
    reloaded = load_bootstrap_run_state(paths.run_state_path)
    assert reloaded == initial
    assert checkpoint.read_bytes() == checkpoint_bytes
    assert receipt_ledger(reloaded) == receipt_ledger(initial)
    assert pending.patch_id not in receipt_ledger(reloaded)
    assert accepted(reloaded) == accepted(initial)
    assert paths.pipeline_reevaluation_patch_path.read_bytes() == pending_bytes
    assert not paths.pipeline_reevaluation_cursor_path.exists()
    (tmp_path / "corruption-refusal.json").write_text(
        json.dumps(
            {
                **witness,
                "error_type": type(refusal.value).__name__,
                "error": str(refusal.value),
                "previous_generation": initial.generation,
                "authority_sha256": hashlib.sha256(previous).hexdigest(),
                "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
                "accepted_cursor": accepted(reloaded),
                "publish_calls": commits,
            },
            indent=2,
        )
    )


def test_unchanged_canonical_checks_are_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unchanged canonical checks are reused."""
    from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

    args, paths, _ = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    calls = []
    original = MorpionStateCheckpointCodec.load_state_ref

    def load(self: Any, *a: Any, **kw: Any) -> Any:
        """Load."""
        calls.append(1)
        return original(self, *a, **kw)

    monkeypatch.setattr(MorpionStateCheckpointCodec, "load_state_ref", load)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    run_closed_publication(args, runner)
    assert len(calls) == 1  # Only the new node, no copied canonical references.
    calls.clear()
    from tests.environments.morpion_durable_closed_helpers import publish_closed_patch

    publish_closed_patch(paths, "patch-next")
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    run_closed_publication(args, runner)
    assert calls == []


@pytest.mark.parametrize("target", ["records", "checkpoint", "model", "config"])
def test_damage_after_seal_before_commit_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """Verify damage after seal before commit is rejected."""
    import chipiron.environments.morpion.bootstrap.generation_publication as pub

    args, paths, _initial = setup_closed_baseline(tmp_path)
    publish_scientific_patch(paths)
    before = paths.run_state_path.read_bytes()
    original = pub.publish_directory_if_absent

    def publish(staging: Path, final: Path, root: Path) -> Any:
        """Publish."""
        original(staging, final, root)
        if final.parent.name == "objects":
            path = {
                "records": final / "scientific_snapshot/records.jsonl",
                "checkpoint": next((final / "checkpoint").iterdir()),
                "model": next((final / "models").rglob("param.pt")),
                "config": final / "bootstrap_config.json",
            }[target]
            with path.open("ab") as f:
                f.write(b"corrupt")

    monkeypatch.setattr(pub, "publish_directory_if_absent", publish)
    with pytest.raises((ValueError, OSError)):
        run_closed_publication(args, ClosedPublicationRunner())
    assert paths.run_state_path.read_bytes() == before


def test_default_routing_and_old_publication_refuse_closed(tmp_path: Path) -> None:
    """Verify default routing and old publication refuse closed."""
    from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
        is_sharded_generation_manifest,
    )
    from tests.environments.morpion_durable_v2_helpers import run_scientific_publication

    args, _paths, state = setup_closed_baseline(tmp_path)
    source = tmp_path / state.latest_tree_snapshot_path
    with pytest.raises(ValueError, match="explicit allow_closed_snapshot"):
        ShardedTrainingGenerationView(source, cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="matching publication version"):
        run_scientific_publication(args, ClosedPublicationRunner(), max_cycles=0)
    with pytest.raises(ValueError, match="Unsupported explicit training-export format"):
        is_sharded_generation_manifest(source)


def test_discovery_repair_and_stale_projection(tmp_path: Path) -> None:
    """Verify discovery repair and stale projection."""
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        validate_manifest_publication,
    )
    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        load_pipeline_manifest,
    )

    args, paths, state = setup_closed_baseline(tmp_path)
    path = paths.pipeline_manifest_path_for_generation(1)
    expected = path.read_bytes()
    path.unlink()
    assert (
        run_closed_publication(args, ClosedPublicationRunner(), max_cycles=0) == state
    )
    assert path.read_bytes() == expected
    data = json.loads(expected)
    data["tree_snapshot_path"] = "genesis-closed/generation.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_manifest_publication(tmp_path, load_pipeline_manifest(path))
    with pytest.raises(ValueError):
        run_closed_publication(args, ClosedPublicationRunner(), max_cycles=0)


@pytest.mark.parametrize(
    "boundary",
    ["before_capsule", "after_capsule", "before_state", "after_state", "discovery"],
)
def test_closed_genesis_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Verify closed genesis retry."""
    import os

    from chipiron.environments.morpion.bootstrap import generation_publication as pub
    from chipiron.environments.morpion.bootstrap import (
        scientific_publication_initialization as init,
    )
    from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
        GrowthPatchReceiptSession,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
    )
    from tests.environments.morpion_durable_v2_helpers import scientific_producer

    args, paths, prepared = setup_closed_baseline(tmp_path, initialize=False)
    original_publish = pub.publish_directory_if_absent
    original_replace = os.replace
    original_manifest = GrowthPatchReceiptSession.publish_manifest
    digest = artifact_digest(tmp_path / "genesis-closed")

    def fail() -> None:
        """Fail."""
        message = "injected genesis interruption"
        raise OSError(message)

    def publish(staging: Path, final: Path, root: Path) -> Any:
        """Publish."""
        if boundary == "before_capsule":
            fail()
        original_publish(staging, final, root)
        if boundary == "after_capsule":
            fail()

    def replace_state(src: Any, dst: Any) -> Any:
        """Replace state."""
        state = Path(dst) == paths.run_state_path
        if state and boundary == "before_state":
            fail()
        original_replace(src, dst)
        if state and boundary == "after_state":
            fail()

    def manifest(session: Any, state: Any) -> Any:
        """Manifest."""
        if boundary == "discovery":
            fail()
        return original_manifest(session, state)

    with monkeypatch.context() as m:
        m.setattr(pub, "publish_directory_if_absent", publish)
        m.setattr(os, "replace", replace_state)
        m.setattr(GrowthPatchReceiptSession, "publish_manifest", manifest)
        with pytest.raises(OSError, match="injected genesis"):
            init.initialize_scientific_v2_publication(
                paths,
                prepared,
                producer=scientific_producer(args),
                closed_scientific_snapshot=True,
            )
    if paths.run_state_path.exists():
        state = run_closed_publication(args, ClosedPublicationRunner(), max_cycles=0)
    else:
        state = init.initialize_scientific_v2_publication(
            paths,
            prepared,
            producer=scientific_producer(args),
            closed_scientific_snapshot=True,
        )
    assert state.generation == 1 and len(publication_records(state.metadata)) == 1
    assert artifact_digest(tmp_path / "genesis-closed") == digest
