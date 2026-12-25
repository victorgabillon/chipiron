"""Bounded CLI and future-policy fixtures; zero optimizer updates or live activation."""

import json
import signal
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from atomheart.games.morpion import initial_state
from atomheart.games.morpion.dynamics import transform_action_rooted

from chipiron.environments.morpion.bootstrap import (
    action_comparison_publication,
    action_comparisons,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
)
from chipiron.environments.morpion.bootstrap.run_state import save_bootstrap_run_state
from chipiron.environments.morpion.learning import actor_cli, actor_policy
from chipiron.environments.morpion.learning.actor_checkpoint import (
    ActorCheckpointRef,
    ActorCursor,
    ActorTrainingPlan,
    save_actor_checkpoint,
)
from chipiron.environments.morpion.learning.actor_model import (
    ActorPosition,
    prepare_actor_position,
)
from chipiron.environments.morpion.learning.actor_objective import make_actor_optimizer
from chipiron.environments.morpion.learning.actor_policy import (
    ActorInferenceConfig,
    ActorPolicy,
)
from chipiron.environments.morpion.learning.actor_training import ActorTrainingResult
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    rng_state,
    weights_digest,
)
from chipiron.environments.morpion.symmetry import transform_morpion_state
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState
from tests.environments.test_morpion_actor_checkpoint import (
    actor as actor,
)
from tests.environments.test_morpion_actor_checkpoint import (
    dataset as dataset,
)
from tests.environments.test_morpion_actor_checkpoint import (
    preserve_rng as preserve_rng,
)
from tests.environments.test_morpion_actor_data import _chunk, _state

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.learning.actor_data import ActorDataset
    from chipiron.environments.morpion.learning.actor_model import (
        MorpionTransformerActor,
    )


EMPTY_STATE = MorpionState(
    points=frozenset(), used_unit_segments=frozenset(), dir_usage_entries=()
)


@pytest.fixture
def position(monkeypatch: pytest.MonkeyPatch) -> ActorPosition:
    """Use small synthetic MOVE contexts with distinct full keys sharing a coordinate."""
    tokens = torch.arange(125, dtype=torch.float32).reshape(5, 25) / 100
    tokens[:, :4] = 0
    tokens[0, 0] = tokens[1, 1] = 1
    tokens[2:, 3] = 1
    tokens[:, 24] = 1
    value = ActorPosition(
        tokens,
        torch.tensor([[2, 0, 1], [3, 0, 2], [4, 1, 1]]),
        ((0, 0, 0, 0), (0, 0, 0, 1), (1, 0, 0, 0)),
        torch.tensor([2, 3, 4]),
    )
    monkeypatch.setattr(actor_policy, "prepare_actor_position", lambda *_a, **_k: value)
    monkeypatch.setattr(MorpionDynamics, "all_legal_actions", lambda *_a: value.actions)
    return value


@pytest.mark.parametrize(
    "temperature,uniform_mix",
    [
        (0, 0),
        (-1, 0),
        (float("nan"), 0),
        (float("inf"), 0),
        (1, -0.1),
        (1, 1.1),
        (1, float("nan")),
        (1, float("inf")),
    ],
)
def test_invalid_inference_configuration(
    temperature: float, uniform_mix: float
) -> None:
    """Refuse undefined probability recipes before copying a model."""
    with pytest.raises(ValueError):
        ActorInferenceConfig(temperature, uniform_mix)


def test_policy_is_independent_rng_neutral_and_action_keyed(
    actor: MorpionTransformerActor, position: ActorPosition
) -> None:
    """Preserve training storage/mode/RNG and full MOVE context for subset scoring."""
    before = rng_state(cuda=False)
    original = weights_digest(actor)
    policy = ActorPolicy(actor, ActorInferenceConfig(0.7, 0.2))
    full = policy(EMPTY_STATE)  # Synthetic converter fixture ignores the state.
    subset = policy(EMPTY_STATE, [position.actions[2], position.actions[0]])
    assert actor.training and weights_digest(actor) == original
    assert all(not p.requires_grad for p in policy._actor.parameters())
    assert all(
        a.data_ptr() != b.data_ptr()
        for a, b in zip(actor.parameters(), policy._actor.parameters(), strict=True)
    )
    assert full.actions == position.actions
    assert subset.actions == (position.actions[0], position.actions[2])
    assert subset.logits == (full.logits[0], full.logits[2])
    expected = torch.tensor(subset.logits, dtype=torch.float64).div(0.7).softmax(-1)
    expected = 0.8 * expected + 0.1
    assert subset.probabilities == pytest.approx(expected.tolist())
    assert policy(EMPTY_STATE) == full
    assert rng_state(cuda=False) == before
    with torch.no_grad():
        actor.move_head.weight.add_(1)
    assert policy(EMPTY_STATE) == full


def test_policy_provenance_distinguishes_weights_and_inference_recipe(
    actor: MorpionTransformerActor,
) -> None:
    """Keep model generations distinct from temperature/exploration policy versions."""
    first = ActorPolicy(actor).provenance()
    for config in (ActorInferenceConfig(0.5), ActorInferenceConfig(uniform_mix=0.1)):
        other = ActorPolicy(actor, config).provenance()
        assert other["model_identity"] == first["model_identity"]
        assert other["inference_policy_identity"] != first["inference_policy_identity"]
    policy = ActorPolicy(actor)
    detached = policy.provenance()
    detached["model"]["weights_sha256"] = "changed"
    assert policy.provenance() == first
    with torch.no_grad():
        actor.move_head.weight.add_(0.1)
    changed = ActorPolicy(actor).provenance()
    assert changed["model_identity"] != first["model_identity"]
    assert changed["inference_policy_identity"] != first["inference_policy_identity"]
    assert first["checkpoint_sha256"] is None


@pytest.mark.parametrize(
    "change", ["weights", "mode", "architecture", "execution", "config"]
)
def test_policy_rejects_identity_drift(
    actor: MorpionTransformerActor,
    position: ActorPosition,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Do not return stale provenance after owned state or execution changes."""
    policy = ActorPolicy(actor)
    if change == "weights":
        with torch.no_grad():
            policy._actor.move_head.weight.add_(1)
    elif change == "mode":
        policy._actor.train()
    elif change == "architecture":
        policy._actor.args = replace(actor.args, entity_max_tokens=100)
    elif change == "execution":
        monkeypatch.setattr(actor_policy, "actor_execution_identity", dict)
    else:
        policy._config = ActorInferenceConfig(0.5)
    with pytest.raises(ValueError, match="changed"):
        policy(EMPTY_STATE, position.actions)


@pytest.mark.parametrize("bad", ["duplicate", "illegal"])
def test_policy_rejects_bad_candidate_keys(
    actor: MorpionTransformerActor,
    position: ActorPosition,
    bad: str,
) -> None:
    """Refuse coordinate-only substitutions and duplicate full actions."""
    candidates = [position.actions[0]] * 2 if bad == "duplicate" else [(9, 9, 9, 9)]
    with pytest.raises(ValueError, match="unique legal"):
        ActorPolicy(actor)(EMPTY_STATE, candidates)


@pytest.mark.parametrize("terminal", [True, False])
def test_empty_policy_result_needs_no_encoder_call(
    actor: MorpionTransformerActor,
    position: ActorPosition,
    monkeypatch: pytest.MonkeyPatch,
    terminal: bool,
) -> None:
    """Return empty finite tuples for a terminal inventory or an empty subset."""
    if terminal:
        empty = replace(
            position, actions=(), move_indices=torch.empty(0, dtype=torch.long)
        )
        monkeypatch.setattr(
            actor_policy, "prepare_actor_position", lambda *_a, **_k: empty
        )
        monkeypatch.setattr(MorpionDynamics, "all_legal_actions", lambda *_a: ())
    policy = ActorPolicy(actor)
    monkeypatch.setattr(
        policy._actor, "forward", lambda *_a: pytest.fail("Unexpected inference")
    )
    result = policy(EMPTY_STATE, None if terminal else [])
    assert result.actions == result.logits == result.probabilities == ()


def test_policy_rejects_incomplete_canonical_mapping(
    actor: MorpionTransformerActor,
    position: ActorPosition,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a missing canonical MOVE before emitting caller-frame probabilities."""
    incomplete = replace(position, actions=position.actions[:-1])
    monkeypatch.setattr(
        actor_policy, "prepare_actor_position", lambda *_a, **_k: incomplete
    )
    with pytest.raises(ValueError, match="complete bijection"):
        ActorPolicy(actor)(EMPTY_STATE)


@pytest.mark.parametrize("bad", ["nonfinite", "dtype"])
def test_policy_rejects_unsupported_weights(
    actor: MorpionTransformerActor, bad: str
) -> None:
    """Fail before inference for nonfinite or incompatible tensor storage."""
    if bad == "dtype":
        actor.double()
    else:
        with torch.no_grad():
            actor.move_head.weight.fill_(torch.nan)
    with pytest.raises(ValueError, match="finite CPU float32"):
        ActorPolicy(actor)


def test_policy_checkpoint_uses_complete_recovery_without_rng_restore(
    tmp_path: Path,
    actor: MorpionTransformerActor,
    dataset: ActorDataset,
    position: ActorPosition,
) -> None:
    """Bind the authenticated artifact while keeping model identity storage-independent."""
    plan = ActorTrainingPlan()
    ref = save_actor_checkpoint(
        tmp_path / "cut",
        actor,
        make_actor_optimizer(actor),
        dataset,
        plan,
        ActorCursor(),
    )
    before = rng_state(cuda=False)
    policy = ActorPolicy.from_checkpoint(ref, dataset, plan, actor.args)
    assert policy(EMPTY_STATE, position.actions).checkpoint_sha256 == ref.sha256
    assert (
        policy.provenance()["model_identity"]
        == ActorPolicy(actor).provenance()["model_identity"]
    )
    assert rng_state(cuda=False) == before
    with pytest.raises(ValueError, match="artifact changed"):
        ActorPolicy.from_checkpoint(
            replace(ref, sha256="0" * 64), dataset, plan, actor.args
        )


@pytest.mark.parametrize("symmetry", range(8))
def test_policy_native_canonical_inventory_preserves_exact_keys(
    actor: MorpionTransformerActor,
    symmetry: int,
) -> None:
    """Match the training frame and recover caller action keys under every rooted D4 map."""
    dynamics = MorpionDynamics()
    state = dynamics.wrap_atomheart_state(initial_state())
    state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    state = transform_morpion_state(state, symmetry)
    orientation = action_comparisons._canonical_transform(state)
    position = prepare_actor_position(transform_morpion_state(state, orientation))
    result = ActorPolicy(actor)(state)
    assert result.actions == tuple(sorted(dynamics.all_legal_actions(state)))
    assert len(result.logits) == len(result.actions)
    actor.eval()
    with torch.inference_mode():
        expected = actor(position.tokens, position.relations, position.move_indices)
    for action, score in zip(result.actions, result.logits, strict=True):
        canonical = transform_action_rooted(action, orientation)
        assert score == expected[position.actions.index(canonical)].item()
    assert sum(result.probabilities) == pytest.approx(1)


@pytest.fixture
def cli_threads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Observe CLI startup requests without reconfiguring the pytest process."""
    calls: list[tuple[int, int]] = []

    def configure(*, intra_op: int, inter_op: int) -> None:
        calls.append((intra_op, inter_op))

    monkeypatch.setattr(actor_cli, "configure_torch_process_threads", configure)
    return calls


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, list[str]]:
    """Write a temporary synthetic state cut, never a retained scientific artifact."""
    source = tmp_path / "source"
    source.mkdir()
    save_bootstrap_run_state(_state(), source / "run_state.json")
    return source, [
        "--work-dir",
        str(source),
        "--state-sha256",
        file_digest(source / "run_state.json"),
    ]


def _train_args(corpus_args: list[str], output: Path) -> list[str]:
    return [
        "train",
        *corpus_args,
        "--output",
        str(output),
        "--epochs",
        "2",
        "--max-batches",
        "3",
        "--max-seconds",
        "20",
    ]


def test_cli_inspect_uses_full_history_reader_without_writing(
    corpus: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Use native corpus splitting above a synthetic history-reader boundary."""
    source, args = corpus
    before = (source / "run_state.json").read_bytes()
    chunks = tuple(_chunk(f"event-{i}", parent_id=f"parent-{i}") for i in range(8))
    calls = []

    def history(root: Path, state: Any) -> Any:
        calls.append((root, state))
        return iter(chunks)

    monkeypatch.setattr(action_comparison_publication, "iter_action_history", history)
    monkeypatch.setattr(
        action_comparison_publication,
        "iter_committed_action_chunks",
        lambda *_a: pytest.fail("Local-only evidence reader"),
    )
    monkeypatch.setattr(
        actor_cli, "train_actor_offline", lambda *_a, **_k: pytest.fail("Training")
    )
    assert actor_cli.main(["inspect", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(calls) == 1 and calls[0][0] == source
    assert report["manifest"]["reader"] == "iter_action_history"
    assert report["diagnostics"]["observations"] == 8
    assert report["diagnostics"]["distinct_canonical_parents"] == 8
    assert (source / "run_state.json").read_bytes() == before
    assert {p.name for p in source.iterdir()} == {"run_state.json"}


@pytest.mark.parametrize("resume", [False, True])
def test_cli_dispatches_fixed_recipe_and_invocation_bounds(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    dataset: ActorDataset,
    cli_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resume: bool,
) -> None:
    """Route admitted data and explicit limits to the qualified trainer exactly once."""
    output = tmp_path / "actor"
    monkeypatch.setattr(actor_cli, "load_actor_dataset", lambda *_a, **_k: dataset)
    calls = []

    def train(
        root: Path,
        admitted: ActorDataset,
        plan: ActorTrainingPlan,
        model: Any,
        **kwargs: Any,
    ) -> ActorTrainingResult:
        assert cli_threads == [(1, 1)]
        calls.append(kwargs)
        assert root == output and admitted is dataset
        assert plan == ActorTrainingPlan(7, 2, 0.002, "unit")
        assert model.entity_max_tokens == 200
        assert kwargs["epochs"] == 2 and kwargs["max_batches"] == 3
        assert 0 < kwargs["max_seconds"] <= 20
        assert kwargs["checkpoint_batches"] == 4 and kwargs["resume"] is resume
        assert not kwargs["stop_requested"]()
        ref = ActorCheckpointRef(root / "cut", "a" * 64)
        return ActorTrainingResult(root, ref, None, ActorCursor(), resume, 0)

    monkeypatch.setattr(actor_cli, "train_actor_offline", train)
    args = [
        *_train_args(corpus[1], output),
        "--seed",
        "7",
        "--batch-size",
        "2",
        "--learning-rate",
        "0.002",
        "--weighting",
        "unit",
        "--max-tokens",
        "200",
        "--checkpoint-batches",
        "4",
    ]
    if resume:
        args.append("--resume")
    assert actor_cli.main(args) == (0 if resume else 3)
    assert len(calls) == 1
    assert json.loads(capsys.readouterr().out)["complete"] is resume
    assert not output.exists()  # The stand-in trainer does no work.


@pytest.mark.parametrize("fail", [False, True])
def test_cli_signal_cancellation_and_handler_restoration(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    dataset: ActorDataset,
    cli_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    """Request a clean trainer stop and restore both process handlers even on failure."""
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(actor_cli, "load_actor_dataset", lambda *_a, **_k: dataset)

    def train(root: Path, *_args: Any, **kwargs: Any) -> ActorTrainingResult:
        assert cli_threads == [(1, 1)]
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
        assert kwargs["stop_requested"]()
        if fail:
            message = "Synthetic publication uncertainty"
            raise OSError(message)
        return ActorTrainingResult(
            root,
            ActorCheckpointRef(root / "cut", "a" * 64),
            None,
            ActorCursor(),
            False,
            0,
        )

    monkeypatch.setattr(actor_cli, "train_actor_offline", train)
    assert actor_cli.main(_train_args(corpus[1], tmp_path / "actor")) == (
        2 if fail else 3
    )
    assert {s: signal.getsignal(s) for s in previous} == previous


@pytest.mark.parametrize("change", ["wrong_pin", "during_read", "reader_failure"])
def test_cli_source_admission_fails_before_output(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    dataset: ActorDataset,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Reject changed or unauthenticated input without calling the trainer."""
    source, args = corpus

    def load(*_args: Any, **_kwargs: Any) -> ActorDataset:
        if change == "during_read":
            (source / "run_state.json").write_text("{}")
        if change == "reader_failure":
            message = "Synthetic ancestry authentication failure"
            raise ValueError(message)
        return dataset

    monkeypatch.setattr(actor_cli, "load_actor_dataset", load)
    monkeypatch.setattr(
        actor_cli, "train_actor_offline", lambda *_a, **_k: pytest.fail("Training")
    )
    if change == "wrong_pin":
        args = [*args[:-1], "0" * 64]
    output = tmp_path / "actor"
    assert actor_cli.main(_train_args(args, output)) == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "kind",
    ["source", "source_child", "source_parent", "symlink", "ancestor", "state_parent"],
)
def test_cli_refuses_source_or_scientific_output_overlap(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Protect direct sources, separately retained ancestors and symlink aliases."""
    source, args = corpus
    if kind == "source":
        output = source
    elif kind == "source_child":
        output = source / "actor"
    elif kind == "source_parent":
        output = tmp_path
    elif kind == "symlink":
        output = tmp_path / "alias"
        output.symlink_to(source, target_is_directory=True)
    elif kind == "ancestor":
        ancestor = tmp_path / "older-scientific-run"
        ancestor.mkdir()
        (ancestor / "bootstrap_config.json").write_text("{}")
        output = ancestor / "actor"
    else:
        output = tmp_path / "pinned-state"
        output.mkdir()
        state = output / "state.json"
        state.write_bytes((source / "run_state.json").read_bytes())
        args = [*args, "--state-file", str(state)]
    monkeypatch.setattr(
        actor_cli, "load_actor_dataset", lambda *_a, **_k: pytest.fail("Admission")
    )
    assert actor_cli.main(_train_args(args, output)) == 2


@pytest.mark.parametrize("seconds", ["0", "nan", "inf"])
def test_cli_refuses_invalid_time_bounds(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    seconds: str,
) -> None:
    """Require a finite positive invocation budget before corpus reading."""
    args = _train_args(corpus[1], tmp_path / "actor")
    args[-1] = seconds
    assert actor_cli.main(args) == 2


def test_cli_admission_time_counts_toward_invocation_limit(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    dataset: ActorDataset,
    cli_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not reset the deadline after reading and authenticating the corpus."""
    clock = iter((0.0, 21.0))
    monkeypatch.setattr(actor_cli.time, "monotonic", lambda: next(clock, 21.0))
    monkeypatch.setattr(actor_cli, "load_actor_dataset", lambda *_a, **_k: dataset)
    monkeypatch.setattr(
        actor_cli, "train_actor_offline", lambda *_a, **_k: pytest.fail("Training")
    )
    assert actor_cli.main(_train_args(corpus[1], tmp_path / "actor")) == 2
    assert cli_threads == [(1, 1)]
    assert not (tmp_path / "actor").exists()


def test_cli_requires_explicit_training_limits(corpus: tuple[Path, list[str]]) -> None:
    """Keep missing invocation bounds from silently launching a training run."""
    with pytest.raises(SystemExit) as exc:
        actor_cli.main(["train", *corpus[1]])
    assert exc.value.code == 2


def test_cli_empty_partition_is_not_repaired(
    tmp_path: Path,
    corpus: tuple[Path, list[str]],
    dataset: ActorDataset,
    cli_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep canonical-parent readiness authoritative through the real trainer boundary."""
    empty = replace(dataset, validation=())
    monkeypatch.setattr(actor_cli, "load_actor_dataset", lambda *_a, **_k: empty)
    assert actor_cli.main(_train_args(corpus[1], tmp_path / "actor")) == 2
    assert cli_threads == [(1, 1)]
    assert not (tmp_path / "actor").exists()
