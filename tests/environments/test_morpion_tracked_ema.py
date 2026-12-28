"""Owned EMA arithmetic, actual pipeline writes and authenticated cold recovery."""

import copy
import io
import json
import shutil
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    MorpionBootstrapPaths,
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    committed_evaluator,
    object_digest,
    publication_records,
    read_object,
)
from chipiron.environments.morpion.bootstrap.model_activation import (
    _runner,
    activate_model,
    prepare_model_activation_request,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.prediction_ema import (
    CONTRACT,
    blend_value,
    predecessor,
    validate_blend,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import (
    local_leaderboard,
    run_dataset,
)
from tests.environments.test_morpion_prediction_origin_writes import grow, tracked
from tests.environments.test_morpion_rolling_reevaluation import accepted, propose

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "old,new,alpha,expected",
    [
        (80, 120, 0.1, 84),
        (84, 100, 0.1, 85.6),
        (80, 120, 1, 120),
        (80, 120, 0, 80),
        (None, 120, 0.1, 120),
        (None, 120, 0, 120),
        (80, 80, 0.1, 80),
    ],
)
def test_arithmetic(
    old: float | None, new: float, alpha: float, expected: float
) -> None:
    """First predictions and subsequent averaging use the documented convention."""
    assert blend_value(old, new, alpha) == pytest.approx(expected)


@pytest.mark.parametrize(
    "old,new,alpha",
    [
        (80, 120, -0.1),
        (80, 120, 1.1),
        (80, 120, True),
        (80, 120, float("nan")),
        (80, float("inf"), 0.1),
        (float("nan"), 120, 0.1),
        (float("inf"), 120, 1),
    ],
)
def test_invalid_arithmetic(old: float, new: float, alpha: float) -> None:
    """Invalid coefficients and nonfinite scores fail closed."""
    with pytest.raises(ValueError):
        blend_value(old, new, alpha)


def evidence_example() -> dict[str, Any]:
    """Construct a compact independently checkable one-step commitment."""
    origin = PredictionOrigin(
        "genesis", "a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64
    )
    origin_id = object_digest(asdict(origin))
    return {
        "contract": CONTRACT,
        "parent_checkpoint": "f" * 64,
        "predecessors": {origin_id: asdict(origin)},
        "models": {"a" * 64: "1" * 64, "9" * 64: "2" * 64},
        "updates": {
            "1": {
                "predecessor": predecessor("1", "f" * 64, origin, 80, 1),
                "previous_origin": origin_id,
                "previous": 80,
                "prediction": 120,
                "value": 84,
                "observations": 2,
            }
        },
        "repeated": {},
    }


@pytest.mark.parametrize(
    "damage",
    [None, "coefficient", "previous", "origin", "model", "count", "result", "missing"],
)
def test_recompute_evidence(damage: str | None) -> None:
    """Coefficient, predecessor, model, count and arithmetic tampering refuse."""
    evidence = evidence_example()
    alpha, model = 0.1, "9" * 64
    entry = evidence["updates"]["1"]
    if damage == "coefficient":
        alpha = 0.2
    if damage == "previous":
        entry["previous"] = 79
    if damage == "origin":
        entry["previous_origin"] = "0" * 64
    if damage == "model":
        model = "a" * 64  # Already observed: cannot add weight.
    if damage == "count":
        entry["observations"] = 3
    if damage == "result":
        entry["value"] = 87.6
    if damage == "missing":
        evidence["updates"].clear()

    def check() -> None:
        """Recompute the evidence against the accepted prediction."""
        validate_blend(
            evidence,
            alpha=alpha,
            model=model,
            numeric_recipe="d" * 64,
            predictions={"1": 120},
            applied=("1",),
            repeated=(),
        )

    if damage is None:
        check()
    else:
        with pytest.raises(ValueError):
            check()


def setup(root: Path, mp: pytest.MonkeyPatch, **kwargs: Any) -> Any:
    """Create a fresh tracked EMA scientific fixture with real workers."""
    local_leaderboard(mp, root)
    return setup_activation(
        root, count=8, blend_alpha=0.1, model_only_activation=True, **kwargs
    )


def cold(paths: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use the production cold reader, exact package/model binding and no refresh."""
    state = load_bootstrap_run_state(paths.run_state_path)
    runner, effective = _runner(paths, state)
    _, model = committed_evaluator(paths.work_dir, state)
    runner.load_or_create(
        paths.work_dir / state.latest_runtime_checkpoint_path, model, effective
    )
    tracker = runner.prediction_origins()
    assert tracker is not None
    nodes = runner._require_runtime()._nodes_by_public_id()
    values = {key: node.tree_evaluation.direct_value for key, node in nodes.items()}
    evidence = copy.deepcopy(tracker.evidence)
    runner.discard_uncommitted_runtime()
    return values, evidence


@pytest.mark.parametrize("layout", ["sharded", "json-zst"])
@pytest.mark.parametrize(
    "alpha,legacy_inline", [(0.1, False), (0.1, True), (1.0, False)]
)
def test_real_abc_arithmetic_births_resume_and_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    alpha: float,
    legacy_inline: bool,
) -> None:
    """Three real accepted models; independently calculate every applied direct slot."""
    from chipiron.environments.morpion.bootstrap import prediction_origin_publication

    original_json = prediction_origin_publication.atomic_json

    def historical_writer(path: Path, data: dict[str, Any]) -> None:
        """Seal the old inline representation using the real capsule transaction."""
        data = copy.deepcopy(data)
        accepted_patch = data.get("accepted_patch")
        if accepted_patch is not None and "blend_event" in accepted_patch:
            event = data["events"][accepted_patch.pop("blend_event")]
            accepted_patch["blend"] = event["blend"]
        original_json(path, data)

    if legacy_inline:
        monkeypatch.setattr(
            prediction_origin_publication, "atomic_json", historical_writer
        )
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(
        tmp_path / "work",
        count=8,
        blend_alpha=alpha,
        model_only_activation=True,
        layout=layout,
    )
    rows = []
    observed_models = set()
    for cycle in range(3):
        old, _ = cold(paths)
        origins = tracked(paths).current_origins
        state = load_bootstrap_run_state(paths.run_state_path)
        model, _ = committed_evaluator(paths.work_dir, state)
        observed_models.add(model["sha256"])
        assert propose(args, 100000).patch_written
        packet = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
        packet_bytes = paths.pipeline_reevaluation_patch_path.read_bytes()
        grown = grow(args, paths)
        actual, events = cold(paths)
        assert cold(paths) == (actual, events)
        head = publication_records(grown.metadata)[-1]
        evidence = read_object(
            (paths.work_dir / head["descriptor_path"]).parent
            / "prediction_evidence.json"
        )
        accepted_patch = evidence["accepted_patch"]
        disposition = accepted_patch["disposition"]
        if alpha == 1:
            assert set(accepted_patch) == {"receipt", "disposition"}
        elif disposition["applied"] and not legacy_inline:
            assert "blend" not in accepted_patch
            linked = evidence["events"][accepted_patch["blend_event"]]
            assert linked["receipt"] == accepted_patch["receipt"]
            assert linked["disposition"] == disposition
        else:
            assert "blend" in accepted_patch and "blend_event" not in accepted_patch
        by_id = {row.node_id: row for row in packet.rows}
        # All assertions below refer to the same committed generation. Authenticate
        # its complete origin map once instead of rehashing the capsule per node.
        current_origins = tracked(paths).current_origins
        for key in disposition["applied"]:
            prediction = by_id[key].direct_value  # Already Growth-scaled, once.
            expected = (
                prediction
                if old[key] is None
                else (1 - alpha) * old[key].score + alpha * prediction
            )
            assert actual[key].score == pytest.approx(expected, rel=0, abs=1e-12)
            if alpha < 1:
                origin = current_origins[key]
                event = events[origin.evidence_sha256]["blend"]["updates"][key]
                assert event["value"] == actual[key].score
                assert event["observations"] >= 2
        for key in disposition.get("repeated", []):
            assert actual[key] == old[key]
            assert current_origins[key] == origins[key]
        if alpha < 1 and cycle == 0:
            assert not disposition["applied"]
            assert disposition["repeated"]  # Native births already used seed.
        if cycle > 0:
            assert disposition["applied"]
        assert accepted(paths)["completed_full_pass_count"] == cycle + 1
        rows.append({
            "model": model,
            "disposition": disposition,
            "generation": grown.generation,
        })
        # Same packet is an idempotent retry, not another observation.
        ledger = receipt_ledger(grown)
        paths.pipeline_reevaluation_patch_path.write_bytes(packet_bytes)
        grow(args, paths, max_cycles=0)
        assert receipt_ledger(load_bootstrap_run_state(paths.run_state_path)) == ledger
        assert cold(paths) == (actual, events)
        if cycle == 2:
            break
        training_generation = 1 if cycle == 0 else grown.generation
        if cycle:
            assert (
                run_dataset(args, generation=training_generation).dataset_status
                == "done"
            )
            assert (
                run_pipeline_training_stage(
                    args, generation=training_generation
                ).training_status
                == "done"
            )
        request = prepare_model_activation_request(
            paths, training_generation=training_generation
        )
        activate_model(paths, request)
        assert cold(paths) == (
            actual,
            events,
        )  # Future-only activation changes no estimate.
    assert len(observed_models) == 3
    (tmp_path / "ema-observations.json").write_text(json.dumps(rows, indent=2))


def test_accepted_blend_reference_refuses_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject missing, ambiguous or unrelated local evidence before cold recovery."""
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        file_digest,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
        read_prediction_evidence,
    )

    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    activate_model(
        paths, prepare_model_activation_request(paths, training_generation=1)
    )
    assert propose(args, 100000).patch_written
    state = grow(args, paths)
    before = cold(paths)
    authority = paths.run_state_path.read_bytes()
    head = copy.deepcopy(publication_records(state.metadata)[-1])
    descriptor = read_object(paths.work_dir / head["descriptor_path"])
    path = (
        paths.work_dir / head["descriptor_path"]
    ).parent / "prediction_evidence.json"
    original = path.read_bytes()
    evidence = json.loads(original)
    accepted_patch = evidence["accepted_patch"]
    reference = accepted_patch["blend_event"]
    blend = evidence["events"][reference]["blend"]
    other = next(key for key in evidence["events"] if key != reference)
    variants = [
        ({**accepted_patch, "blend_event": "0" * 64}, "Missing or ambiguous"),
        ({**accepted_patch, "blend": blend}, "Missing or ambiguous"),
        ({**accepted_patch, "blend_event": other}, "different patch"),
        (
            {
                **accepted_patch,
                "receipt": {
                    **accepted_patch["receipt"],
                    "rows_requested": accepted_patch["receipt"]["rows_requested"] + 1,
                },
            },
            "different patch",
        ),
        (
            {
                **accepted_patch,
                "disposition": {**accepted_patch["disposition"], "applied": []},
            },
            "different patch",
        ),
    ]
    try:
        for changed, message in variants:
            path.write_text(json.dumps({**evidence, "accepted_patch": changed}))
            # The public reader rejects changed outer bindings first. Then give
            # the semantic reader matching hashes to exercise the local reference.
            with pytest.raises(ValueError):
                tracked(paths)
            descriptor["prediction_lineage"]["evidence_sha256"] = file_digest(path)
            head["prediction_lineage"] = descriptor["prediction_lineage"]
            for entry in descriptor["files"]:
                if entry["path"] == "prediction_evidence.json":
                    entry.update(sha256=file_digest(path), size=path.stat().st_size)
            with pytest.raises(ValueError, match=message):
                read_prediction_evidence(paths.work_dir, head, descriptor)
            assert paths.run_state_path.read_bytes() == authority
    finally:
        path.write_bytes(original)
    assert cold(paths) == before


def test_same_model_on_next_pass_does_not_accumulate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new cursor pass is not another observation of identical weights."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    activate_model(
        paths, prepare_model_activation_request(paths, training_generation=1)
    )
    assert propose(args, 100000).patch_written
    grow(args, paths)
    previous, _ = cold(paths)
    prior_origins = dict(tracked(paths).current_origins)
    assert any(o.kind == "ema_patch_v1" for o in prior_origins.values())
    assert propose(args, 100000).patch_written
    packet = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    state = grow(args, paths)
    assert receipt_ledger(state)[packet.patch_id].rows_applied == 0
    current, _ = cold(paths)
    assert all(current[key] == value for key, value in previous.items())
    current_origins = tracked(paths).current_origins
    assert all(current_origins[key] == origin for key, origin in prior_origins.items())
    assert accepted(paths)["completed_full_pass_count"] == 2


def test_full_refresh_is_explicit_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full activation replaces predictions and makes its own model a duplicate."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(tmp_path / "work", count=8, blend_alpha=0.1)
    assert propose(args, 100000).patch_written
    grow(args, paths)
    request = prepare_model_activation_request(paths, training_generation=1)
    activate_model(paths, request)
    assert {o.kind for o in tracked(paths).current_origins.values()} == {"full_refresh"}
    old, _ = cold(paths)
    assert propose(args, 100000).patch_written
    packet = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    state = grow(args, paths)
    assert receipt_ledger(state)[packet.patch_id].rows_applied == 0
    actual, _ = cold(paths)
    assert all(actual[key] == value for key, value in old.items())


def test_repacked_weights_repeat_after_cold_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Different authenticated artifacts cannot add weight to identical inference.

    Exercise binding/application on a disposable private runner. This does not
    claim that the clone passed admission or promotion: those still authenticate
    full artifacts, and the continuous promoter retains the incumbent on a tie.
    """
    import torch

    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        file_digest,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
        load_morpion_model_bundle,
        save_morpion_model_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
        weights_digest,
    )

    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    activate_model(
        paths, prepare_model_activation_request(paths, training_generation=1)
    )
    assert propose(args, 100000).patch_written
    grow(args, paths)
    previous, events = cold(paths)
    origins = dict(tracked(paths).current_origins)
    assert any(o.kind == "ema_patch_v1" for o in origins.values())
    assert propose(args, 100000).patch_written
    original_packet = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    authority = paths.run_state_path.read_bytes()
    state = load_bootstrap_run_state(paths.run_state_path)
    model_ref, bundle = committed_evaluator(paths.work_dir, state)
    assert bundle is not None and model_ref is not None
    with torch.random.fork_rng(devices=[]):
        model, model_args, manifest = load_morpion_model_bundle(bundle)
        clone = tmp_path / "repacked"
        save_morpion_model_bundle(
            model,
            clone,
            model_args=model_args,
            metadata={
                **manifest.metadata,
                "review_note": "metadata-only reserialization",
            },
        )
        # A different Torch container, with exactly the same named tensor values.
        # BytesIO uses a different ZIP root than the named bundle file. Both
        # archives remain modern restricted-loadable state dictionaries.
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        (clone / "param.pt").write_bytes(stream.getvalue())
        reloaded, _, _ = load_morpion_model_bundle(clone)
    assert file_digest(bundle / "param.pt") != file_digest(clone / "param.pt")
    assert weights_digest(model) == weights_digest(reloaded)
    clone_sha = artifact_digest(clone)
    assert clone_sha != model_ref["sha256"]
    runner, effective = _runner(paths, state)
    try:
        runner.load_or_create(
            paths.work_dir / state.latest_runtime_checkpoint_path, bundle, effective
        )
        before = runner.prediction_origins()
        assert before is not None
        old_inference = before.inference_sha256
        rng = torch.get_rng_state().clone()
        runner.switch_model_evaluator(clone)
        assert torch.equal(rng, torch.get_rng_state())
        tracker = runner.prediction_origins()
        assert tracker is not None
        assert tracker.model_sha256 == clone_sha
        assert tracker.inference_sha256 == old_inference
        # Numerical equivalence never relaxes the authenticated artifact fence.
        with pytest.raises(ValueError, match="loaded accepted evaluator"):
            runner.apply_reevaluation_patch(original_packet)
        metadata = copy.deepcopy(original_packet.metadata)
        metadata["atomic_reevaluation"]["model"]["sha256"] = clone_sha
        packet = replace(original_packet, metadata=metadata)
        runner.apply_reevaluation_patch(packet)
        assert tracker.disposition is not None and not tracker.disposition.applied
        assert tracker.disposition.repeated
        plan = tracker.blend_evidence
        assert plan is not None
        validate_blend(
            plan,
            alpha=0.1,
            model=clone_sha,
            numeric_recipe=tracker.native_recipe(),
            predictions={r.node_id: r.direct_value for r in packet.rows},
            applied=(),
            repeated=tracker.disposition.repeated,
        )
        for key in tracker.disposition.repeated:
            assert tracker.current[key] == origins[key]
            assert tracker.expected_values[key] == previous[key]
            old = events[origins[key].evidence_sha256]
            expected_count = (
                old["blend"]["updates"][key]["observations"]
                if origins[key].kind == "ema_patch_v1"
                else 1
            )
            assert plan["repeated"][key]["observations"] == expected_count
        assert paths.run_state_path.read_bytes() == authority
    finally:
        runner.discard_uncommitted_runtime()
    assert cold(paths) == (previous, events)


@pytest.mark.parametrize("change", ["weights", "input", "output_scale"])
def test_inference_identity_includes_weights_and_inference_configuration(
    tmp_path: Path, change: str
) -> None:
    """Equal output on one position is not evidence that two models are identical."""
    import torch

    from chipiron.environments.morpion.bootstrap.prediction_ema import (
        inference_identity,
    )
    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        load_morpion_evaluator_from_model_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
        load_morpion_model_bundle,
        save_morpion_model_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressorArgs,
        build_morpion_regressor,
    )

    with torch.random.fork_rng(devices=[]):
        bundle = tmp_path / "original"
        args = MorpionRegressorArgs(
            feature_subset_name="test_two", feature_names=("moves", "num_points")
        )
        save_morpion_model_bundle(
            build_morpion_regressor(args), bundle, model_args=args
        )
        original = load_morpion_evaluator_from_model_bundle(bundle)
        model, args, _ = load_morpion_model_bundle(bundle)
        if change == "weights":
            with torch.no_grad():
                next(model.parameters()).add_(1)
        elif change == "input":
            # Same input width/tensors, different second feature column.
            args = replace(args, feature_names=("moves", "legal_action_count"))
        else:
            args = replace(args, target_transform_enabled=True, target_mean=10.0)
        changed = tmp_path / "changed"
        save_morpion_model_bundle(model, changed, model_args=args)
        evaluator = load_morpion_evaluator_from_model_bundle(changed)
    assert inference_identity(original, bundle) != inference_identity(
        evaluator, changed
    )


@pytest.fixture(scope="module")
def prepared_ema_patch(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Earn a real second-model packet once; trials own independent cold copies."""
    root = tmp_path_factory.mktemp("ema-patch-preparation")
    with pytest.MonkeyPatch.context() as monkeypatch:
        args, paths, _ = setup(root / "work", monkeypatch)
        activate_model(
            paths, prepare_model_activation_request(paths, training_generation=1)
        )
        assert propose(args, 1000).patch_written
    return paths.work_dir


@pytest.fixture
def private_ema_patch(
    prepared_ema_patch: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> MorpionBootstrapPaths:
    """Copy relative artifacts without shared mutable inodes or live runners."""
    local_leaderboard(monkeypatch, tmp_path)
    return MorpionBootstrapPaths.from_work_dir(
        shutil.copytree(prepared_ema_patch, tmp_path / "work")
    )


def test_ema_preparation_is_isolated_and_valid(
    prepared_ema_patch: Path, private_ema_patch: MorpionBootstrapPaths, tmp_path: Path
) -> None:
    """An undamaged private packet saves; writes cannot contaminate the template."""
    paths = private_ema_patch
    original = {
        path.relative_to(prepared_ema_patch): path.read_bytes()
        for path in prepared_ema_patch.rglob("*")
        if path.is_file()
    }
    for relative, contents in original.items():
        source, target = prepared_ema_patch / relative, paths.work_dir / relative
        assert target.read_bytes() == contents
        assert (source.stat().st_dev, source.stat().st_ino) != (
            target.stat().st_dev,
            target.stat().st_ino,
        )
    state = load_bootstrap_run_state(paths.run_state_path)
    runner, effective = _runner(paths, state)
    _, model = committed_evaluator(paths.work_dir, state)
    try:
        runner.load_or_create(
            paths.work_dir / state.latest_runtime_checkpoint_path, model, effective
        )
        runner.apply_reevaluation_patch(
            load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
        )
        runner.save_checkpoint(tmp_path / "valid")
    finally:
        runner.discard_uncommitted_runtime()
    paths.run_state_path.write_text("damaged private trial")
    assert {
        path.relative_to(prepared_ema_patch): path.read_bytes()
        for path in prepared_ema_patch.rglob("*")
        if path.is_file()
    } == original


@pytest.mark.parametrize("damage", ["value", "evidence", "model", "depth", "alpha"])
def test_refuses_unobserved_or_inconsistent_inputs(
    tmp_path: Path, private_ema_patch: MorpionBootstrapPaths, damage: str
) -> None:
    """Keep the accepted state intact when private inputs or writes are invalid."""
    paths = private_ema_patch
    packet = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    authority = paths.run_state_path.read_bytes()
    runner, effective = _runner(paths, state)
    _, model = committed_evaluator(paths.work_dir, state)
    runner.load_or_create(
        paths.work_dir / state.latest_runtime_checkpoint_path, model, effective
    )
    try:
        if damage in {"model", "depth"}:
            packet = copy.deepcopy(packet)
            if damage == "model":
                packet.metadata["atomic_reevaluation"]["model"]["sha256"] = "0" * 64
            else:
                packet.rows[0].metadata["tree_depth"] += 1
            with pytest.raises(ValueError):
                runner.apply_reevaluation_patch(packet)
        elif damage == "alpha":
            with pytest.raises(ValueError, match="immutable genesis"):
                runner.apply_effective_runtime_config(
                    replace(effective, reevaluation_blend_alpha=0.2)
                )
        else:
            runner.apply_reevaluation_patch(packet)
            tracker = runner.prediction_origins()
            assert tracker is not None and tracker.blend_evidence["updates"]
            key = next(iter(tracker.blend_evidence["updates"]))
            if damage == "value":
                node = runner._require_runtime()._nodes_by_public_id()[key]
                node.tree_evaluation.direct_value = replace(
                    node.tree_evaluation.direct_value, score=-999
                )
            else:
                tracker.blend_evidence["updates"][key]["value"] += 1
            with pytest.raises(ValueError):
                runner.save_checkpoint(tmp_path / "refused")
        assert paths.run_state_path.read_bytes() == authority
    finally:
        runner.discard_uncommitted_runtime()


@pytest.mark.parametrize("boundary", ["before", "after"])
def test_process_death_exact_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Run the actual process-death receipt and cursor regression with EMA."""
    from tests.environments import test_morpion_rolling_reevaluation as rolling

    def activated(root: Path, mp: pytest.MonkeyPatch) -> Any:
        """Make the crash packet a genuine second-model observation."""
        args, paths, _ = setup(root, mp)
        state = activate_model(
            paths, prepare_model_activation_request(paths, training_generation=1)
        )
        return args, paths, state

    monkeypatch.setattr(rolling, "setup", activated)
    rolling.test_crash_recovers_receipt_cursor_once(tmp_path, monkeypatch, boundary)


def test_stale_model_and_concurrent_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse the real inference race under tracked EMA admission."""
    from tests.environments import test_morpion_rolling_reevaluation as rolling

    monkeypatch.setattr(rolling, "setup", setup)
    rolling.test_obsolete_inference_discards_only_batch_and_stale_packet_refuses(
        tmp_path, monkeypatch
    )


def test_finite_cursor_and_retired_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep progressive traversal and restore after old payload retirement."""
    from tests.environments import test_morpion_progressive_activation as progressive

    monkeypatch.setattr(progressive, "setup", setup)
    progressive.test_real_abc_mixed_dataset_training_and_finite_cursor(
        tmp_path, monkeypatch
    )


def test_configuration_refuses_zero_and_historical_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse a nonprogressing fresh policy and implicit historical migration."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        bootstrap_config_from_args,
    )
    from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
        initialize_scientific_experiment,
    )

    args = replace(
        MorpionBootstrapArgs.new_scientific(tmp_path / "zero", target_source="direct"),
        reevaluation_blend_alpha=0,
    )
    with pytest.raises(ValueError, match="alpha=0"):
        initialize_scientific_experiment(
            args,
            bootstrap_config_from_args(args),
            seed_model=tmp_path / "absent",
            initial_nodes=1,
        )
    assert not (tmp_path / "zero").exists()
    local_leaderboard(monkeypatch, tmp_path)
    _, paths, state = setup_activation(
        tmp_path / "legacy", prediction_origin_tracking=True
    )
    runner, effective = _runner(paths, state)
    try:
        runner.load_or_create(
            paths.work_dir / state.latest_runtime_checkpoint_path, None, effective
        )
        with pytest.raises(ValueError, match="immutable genesis"):
            runner.apply_effective_runtime_config(
                replace(effective, reevaluation_blend_alpha=0.1)
            )
    finally:
        runner.discard_uncommitted_runtime()


@pytest.fixture(scope="module")
def mixed_ema(tmp_path_factory: Any) -> Any:
    """Publish blended old positions and full-value births in one generation."""
    with pytest.MonkeyPatch.context() as mp:
        args, paths, _ = setup(tmp_path_factory.mktemp("mixed-ema"), mp)
        activate_model(
            paths, prepare_model_activation_request(paths, training_generation=1)
        )
        assert propose(args, 100000).patch_written
        state = grow(args, paths)
    return paths, publication_records(state.metadata)[-1]


@pytest.mark.parametrize("target", ["effective", "tree", "direct"])
def test_mixed_dataset_values_and_blend_origins(
    mixed_ema: Any, tmp_path: Path, target: Any
) -> None:
    """Both readers and admission preserve numerical and provenance semantics."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
        load_closed_scientific_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.cycle_dataset import (
        extract_rows_from_training_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.dataset_publication import (
        _validate_mixed_rows,
    )
    from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
        ShardedTrainingGenerationView,
    )
    from chipiron.environments.morpion.bootstrap.streaming_dataset import (
        IndexedDatasetSource,
        disk_dataset_context,
    )
    from chipiron.environments.morpion.learning import (
        save_morpion_supervised_rows_streaming,
    )

    paths, record = mixed_ema
    path = paths.work_dir / record["tree_snapshot_path"]
    args = MorpionBootstrapArgs.new_scientific(tmp_path, target_source=target)
    source = load_closed_scientific_snapshot(path)
    assert source.mixed_source is not None
    assert any(
        origin.kind == "ema_patch_v1" for origin in source.mixed_source.current.values()
    )
    expected = extract_rows_from_training_snapshot(
        args=args,
        snapshot=source.snapshot,
        generation=record["generation"],
        value_contracts=source.value_contracts,
        source_provenance=source.provenance,
        mixed_source=source.mixed_source,
    )
    rows_path = tmp_path / "rows.jsonl"
    with (
        ShardedTrainingGenerationView(
            path, cache_dir=tmp_path / "index", allow_closed_snapshot=True
        ) as view,
        disk_dataset_context(IndexedDatasetSource(view), args) as context,
    ):
        actual = context.stream(record["generation"])
        assert tuple(actual.rows) == expected.rows
        assert actual.metadata == expected.metadata
        save_morpion_supervised_rows_streaming(
            rows=context.rows(), metadata=actual.metadata, path=rows_path
        )
    _validate_mixed_rows(
        paths,
        rows_path,
        {
            "schema_version": 1,
            "generation": record["generation"],
            "options": {},
            "source": {
                k: record[k] for k in ("id", "descriptor_sha256", "scientific_identity")
            },
        },
    )
    if target == "direct":
        assert any(
            row.metadata["target_confidence"]["raw_target_origin"]["kind"]
            == "blended_prediction"
            for row in expected.rows
        )


def test_thirty_distinct_observations_and_equal_score(tmp_path: Path) -> None:
    """Independent affine recurrence; equal scores still advance distinct identity."""
    from types import SimpleNamespace

    from anemone.node_evaluation.common.canonical_value import make_estimate_value
    from anemone.value_updates import NodeValueUpdateResult

    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        MorpionReevaluationPatch,
        MorpionReevaluationPatchRow,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
        GROWTH_NUMERIC_POLICY,
    )

    old_origin = PredictionOrigin(
        "genesis",
        "a" * 64,
        "b" * 64,
        "c" * 64,
        GrowthPredictionOrigins().native_recipe(),
        "d" * 64,
    )
    value = make_estimate_value(score=80.0)
    accumulated = 80.0
    observations = []
    previous_evidence = {old_origin.evidence_sha256: {"inference_sha256": "a" * 64}}
    for index in range(1, 31):
        model = object_digest({"distinct_model": index})
        node = SimpleNamespace(
            tree_depth=7, tree_evaluation=SimpleNamespace(direct_value=value)
        )
        tracker = GrowthPredictionOrigins(
            ema_alpha=0.1,
            parent_checkpoint="f" * 64,
            current={"1": old_origin},
            evidence=previous_evidence,
            expected_values={"1": value},
            model_sha256=model,
            inference_sha256=model,
        )
        prediction = accumulated if index == 2 else 120.0  # Equal value, new model.
        patch = MorpionReevaluationPatch(
            str(index),
            "now",
            index,
            "model",
            "bundle",
            (
                MorpionReevaluationPatchRow(
                    "1",
                    prediction,
                    is_exact=False,
                    is_terminal=False,
                    metadata={
                        "source": "active_model_reevaluation",
                        "numeric_policy": GROWTH_NUMERIC_POLICY,
                        "tree_depth": 7,
                    },
                ),
            ),
            metadata={
                "atomic_reevaluation": {"model": {"sha256": model, "generation": index}}
            },
        )
        tracker.preflight_patch(None, patch, 0.1, nodes={"1": node})
        assert not tracker.repeated
        accumulated = 0.9 * accumulated + 0.1 * prediction
        value = make_estimate_value(score=accumulated)
        node.tree_evaluation.direct_value = value
        tracker.apply_patch(
            None,
            patch,
            (),
            NodeValueUpdateResult(1, 1, (), recomputed_count=0),
            nodes={"1": node},
        )
        event = tracker.blend_evidence
        assert event["updates"]["1"]["observations"] == index + 1
        validate_blend(
            event,
            alpha=0.1,
            model=model,
            numeric_recipe=tracker.native_recipe(),
            predictions={"1": prediction},
            applied=("1",),
            repeated=(),
        )
        old_origin = PredictionOrigin(
            "ema_patch_v1",
            model,
            "b" * 64,
            "c" * 64,
            tracker.native_recipe(),
            object_digest(event),
        )
        previous_evidence = {
            old_origin.evidence_sha256: {"blend": event, "inference_sha256": model}
        }
        observations.append({
            "count": index + 1,
            "value": value.score,
            "initial_weight": 0.9**index,
        })
        # Same observation after reconstruction of checkpoint-local state must skip.
        restored = GrowthPredictionOrigins(
            ema_alpha=0.1,
            parent_checkpoint="e" * 64,
            current={"1": old_origin},
            evidence=previous_evidence,
            expected_values={"1": value},
            model_sha256=model,
            inference_sha256=model,
        )
        restored.preflight_patch(None, patch, 0.1, nodes={"1": node})
        assert restored.repeated == ("1",) and not restored.blend_evidence["updates"]
    assert observations[-1]["initial_weight"] == pytest.approx(0.04239115827521624)
    (tmp_path / "thirty-observations.json").write_text(
        json.dumps(observations, indent=2)
    )
