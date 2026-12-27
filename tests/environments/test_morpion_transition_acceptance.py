"""Installed fork acceptance with nine learned candidates, queued work and EMA."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    committed_evaluator,
    file_digest,
    publication_records,
    read_object,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.test_morpion_fork import hashes, script
from tests.environments.test_morpion_fork_contracts import initialize, invoke, semantic
from tests.environments.test_morpion_prediction_origin_writes import tracked

if TYPE_CHECKING:
    from collections.abc import Callable


def parent(raw: str, mode: str) -> None:
    """Use actual native training/activation/queue APIs in a fresh CPU process."""
    from chipiron.environments.morpion.bootstrap.evaluator_family import (
        canonical_value_v1_morpion_evaluator_family_config,
    )

    root = Path(raw)
    catalog = canonical_value_v1_morpion_evaluator_family_config(
        preserve_legacy_subsets=True
    )
    catalog = replace(
        catalog,
        evaluators={
            name: replace(spec, num_epochs=1, batch_size=4)
            for name, spec in catalog.evaluators.items()
        },
    )
    assert len(catalog.evaluators) == 9
    initialize(root, tracked=True, evaluators=catalog, queued=True)
    invoke(root, script(root, mode))


def snapshot(raw: str, output: str) -> None:
    """Cold native graph/RNG/EMA state, original origin events and candidate bytes."""
    root = Path(raw)
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.execution_profile import (
        bootstrap_execution,
    )
    from chipiron.environments.morpion.bootstrap.launcher import _scientific_args
    from chipiron.environments.morpion.bootstrap.model_activation import (
        MODEL_ONLY_POLICY,
        activation_policy,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_queue import directory
    from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
        transaction_state,
    )
    from tests.environments.test_morpion_reevaluation_queue import queued

    assert activation_policy(paths, state) == MODEL_ONLY_POLICY
    assert config.runtime.reevaluation_blend_alpha == 0.1
    assert transaction_state(state)["schema_version"] == 3
    args = _scientific_args(MorpionBootstrapArgs(root), config)
    with bootstrap_execution(args, process_start=True):
        origins = tracked(paths)
        assert any(o.kind == "ema_patch_v1" for o in origins.current_origins.values())
        result = {
            "search": semantic(root),
            "origins": {n: asdict(o) for n, o in origins.current_origins.items()},
        }
    _, model = committed_evaluator(root, state)
    result["incumbent"] = artifact_digest(model)
    # Validate the queue, then count retained packets separately: a committed
    # mailbox awaiting acknowledgement deliberately exposes no eligible chunks.
    pending = queued(paths)
    result["queue_reason"] = pending.reason
    result["queued_chunks"] = len(tuple(directory(paths).glob("*.json")))
    Path(output).write_text(json.dumps(result, sort_keys=True))


def fresh(function: str, *args: Path | str) -> None:
    """Keep numerical initialization and native owners in fresh bounded processes."""
    code = (
        "import sys,torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); "
        "from tests.environments import test_morpion_transition_acceptance as t; "
        f"t.{function}(*sys.argv[1:])"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def cli(
    parent: Path, child: Path, options: list[str], *, expected: str | None = None
) -> Any:
    """Exercise the installed public operator with exact preview acknowledgement."""
    command = [
        sys.executable,
        "-B",
        "-m",
        "chipiron.environments.morpion.bootstrap.operator_cli",
        "fork",
        "--from",
        str(parent),
        "--to",
        str(child),
        "--max-elapsed-seconds",
        "300",
        "--max-tree-nodes",
        "10000",
        "--upgrade-code",
        *options,
    ]
    command += ["--dry-run"] if expected is None else ["--expect-plan", expected]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def transition_parents(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str], Path]:
    """Reuse earned parents at their managed enrollment's original absolute roots.

    Acceptance calls this lazy factory only after its installed-origin guard.
    Each worker owns its parents for the module; cases retain private descendants.
    """

    @cache
    def prepare(mode: str) -> Path:
        root = tmp_path_factory.mktemp(mode)
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("MORPION_LEADERBOARD_PATH", str(root / "leaderboard.json"))
            fresh("parent", root / "parent", mode)
        return root / "parent"

    return prepare


@pytest.mark.exhaustive
@pytest.mark.parametrize("mode", ["transition", "transition-ack"])
def test_transition_parent_preparation_preserves_managed_binding(
    tmp_path: Path,
    transition_parents: Callable[[str], Path],
    mode: str,
) -> None:
    """Real earned preparation supports independent previews at its enrolled root."""
    import chipiron
    from chipiron.environments.morpion.bootstrap.fork import plan_fork

    assert (
        Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    ), "Run this acceptance in the installed owner validation runtime."
    source = transition_parents(mode)
    assert transition_parents(mode) == source
    before = hashes(source)
    for name in ("first", "second"):
        target = tmp_path / name
        plan = plan_fork(source, target, 300, 10000, upgrade_code=True)
        assert plan["parent"]["root"] == str(source.resolve())
        assert hashes(source) == before
        assert not target.exists()


@pytest.mark.exhaustive
@pytest.mark.parametrize(
    "batch,selective,mode",
    [
        (False, False, "transition"),
        (True, False, "transition-ack"),
        (False, True, "transition"),
        (True, True, "transition-ack"),
    ],
)
def test_installed_nine_candidate_descendant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch: bool,
    selective: bool,
    mode: str,
    transition_parents: Callable[[str], Path],
) -> None:
    """Exact recipe and both independent patches preserve accepted science, not parent jobs."""
    import chipiron

    assert (
        Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    ), "Run this acceptance in the installed owner validation runtime."
    monkeypatch.setenv("MORPION_LEADERBOARD_PATH", str(tmp_path / "leaderboard.json"))
    source, child = transition_parents(mode), tmp_path / "child"
    before_path, after_path = tmp_path / "before.json", tmp_path / "after.json"
    fresh("snapshot", source, before_path)
    before = hashes(source)
    options = (["--training-batch-size", "8"] if batch else []) + (
        ["--selective-rollouts", "--allocation-seed-material", "41"]
        if selective
        else []
    )
    plan = cli(source, child, options)
    assert hashes(source) == before and not child.exists()
    cli(source, child, options, expected=plan["plan_sha256"])
    fresh("snapshot", child, after_path)
    original, copied = read_object(before_path), read_object(after_path)
    assert original.pop("queued_chunks") > 0 and copied.pop("queued_chunks") == 0
    reason = original.pop("queue_reason")
    assert (reason == "queue_acknowledgement_pending") == (mode == "transition-ack")
    assert copied.pop("queue_reason") != "queue_acknowledgement_pending"
    if selective:
        assert original["search"][1]["allocation_rng_state"] is None
        original["search"][1]["allocation_rng_state"] = copied["search"][1][
            "allocation_rng_state"
        ]
        assert original["search"][1]["allocation_rng_state"] is not None
    assert original == copied  # all graph/value/certificate/RNG/EMA/origin fields
    assert hashes(source) == before
    config = load_bootstrap_config(child / "bootstrap_config.json")
    assert {s.batch_size for s in config.evaluators.evaluators.values()} == {
        8 if batch else 4
    }
    origin = read_object(child / "genesis/fork/origin.json")
    assert len(origin["candidate_seeds"]) == 9
    assert all(seed is not None for seed in origin["candidate_seeds"].values())
    assert (
        len({seed["weights_sha256"] for seed in origin["candidate_seeds"].values()})
        == 9
    )
    for name, seed in origin["candidate_seeds"].items():
        bundle = child / seed["model"]["path"]
        previous = source / plan["parent"]["parents"][name]["model"]["path"]
        assert artifact_digest(bundle) == artifact_digest(previous)
        assert file_digest(bundle / "optimizer.pt") == file_digest(
            previous / "optimizer.pt"
        )
    # Incumbent remains the earlier accepted model, not the latest weights of
    # whichever competing candidate happened to have the same name.
    assert (
        plan["parent"]["parents"][origin["incumbent"]["name"]]["generation"]
        > origin["incumbent"]["generation"]
    )
    from chipiron.environments.morpion.bootstrap.action_comparison_publication import (
        iter_action_history,
    )

    state = load_bootstrap_run_state(child / "run_state.json")
    chunks = tuple(iter_action_history(child, state))
    assert (
        (len(chunks) == 1 and not chunks[0].observations) if selective else not chunks
    )
    if selective:
        assert chunks[0].run_id == origin["action_run_id"]
        identity = dict(chunks[0].source_identity)
        assert "parent_descriptor_sha256" not in identity
        assert (
            identity["ancestor_descriptor_sha256"]
            == plan["parent"]["head"]["descriptor_sha256"]
        )
    assert len(publication_records(state.metadata)) == 1
    # Normal Training must consume each imported Adam history and then replace
    # fork-seed provenance with local accepted parents on the second update.
    fresh("continue_child", child)
    assert hashes(source) == before
    if batch or selective:
        # Both sequential orders use the same transaction. The already selective
        # source has an advanced RNG and committed comparisons, so a training
        # patch must retain both instead of resetting generation/event identity.
        prior_state = load_bootstrap_run_state(child / "run_state.json")
        prior_chunks = tuple(iter_action_history(child, prior_state))
        preserved = tuple(chunk.to_bytes() for chunk in prior_chunks)
        grandchild = tmp_path / "grandchild"
        following = (
            ["--training-batch-size", "8"]
            if selective
            else ["--selective-rollouts", "--allocation-seed-material", "41"]
        )
        if selective:
            # Snapshot queue inspection records ownership timing. Complete it
            # before the byte baseline so every parent file stays protected.
            fresh("snapshot", child, before_path)
        second = cli(child, grandchild, following)
        child_before = hashes(child)
        cli(child, grandchild, following, expected=second["plan_sha256"])
        grand_state = load_bootstrap_run_state(grandchild / "run_state.json")
        history = tuple(iter_action_history(grandchild, grand_state))
        assert tuple(chunk.to_bytes() for chunk in history[:-1]) == preserved
        assert not history[-1].observations
        if selective:
            assert prior_chunks[-1].observations
            assert history[-1].run_id != prior_chunks[-1].run_id
            fresh("snapshot", grandchild, after_path)
            assert read_object(before_path) == read_object(after_path)
        assert hashes(child) == child_before and hashes(source) == before


def continue_child(raw: str) -> None:
    """Two native accepted updates prove continuation from all nine Adam histories."""
    from chipiron.environments.morpion.bootstrap import training_publication as training

    root = Path(raw)
    invoke(root, script(root, "child"))
    paths = MorpionBootstrapPaths.from_work_dir(root)
    state = load_bootstrap_run_state(paths.run_state_path)
    records = [r for r in publication_records(state.metadata) if training.ACCEPTED in r]
    assert len(records) == 2
    first = training._proposal(paths, records[0][training.ACCEPTED])
    last = training._proposal(paths, records[-1][training.ACCEPTED])
    assert len(first["models"]) == len(last["models"]) == 9
    assert all(p["kind"] == "fork_seed" for p in first["admission"]["parents"].values())
    assert all(
        p.get("kind") != "fork_seed" for p in last["admission"]["parents"].values()
    )
    for model in first["models"].values():
        continuation = read_object(root / model["path"] / "morpion_manifest.json")[
            "metadata"
        ]["continuation"]
        assert (
            continuation["optimizer_state_loaded"]
            and continuation["starting_optimizer_step_count"] > 0
        )
