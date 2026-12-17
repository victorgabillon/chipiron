"""Representative Dataset contracts and owner-readable native evidence."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from anemone.node_evaluation.common import canonical_value
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.dynamics import MorpionDynamics
from valanga import Outcome
from valanga.over_event import OverEvent

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_to_dict,
    validate_bootstrap_config_change,
)
from chipiron.environments.morpion.bootstrap.cycle_dataset import (
    extract_rows_from_training_snapshot,
)
from chipiron.environments.morpion.bootstrap.dataset_sampling import (
    sample_dataset,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _bootstrap_args_with_persisted_config,
)
from chipiron.environments.morpion.bootstrap.streaming_dataset import (
    IndexedDatasetSource,
    disk_dataset_context,
)
from chipiron.environments.morpion.learning import (
    save_morpion_supervised_rows_streaming,
)
from chipiron.environments.morpion.learning.state_identity import (
    canonical_key,
    is_validation_identity,
)
from chipiron.environments.morpion.learning.value_supervision import SAMPLING_CONTRACT
from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
    canonical_identity,
)
from chipiron.utils.position_sampling import SamplingPosition, select_positions
from tests.environments.morpion_scientific_reader_helpers import ScientificFixtureNode
from tests.environments.test_morpion_closed_scientific_snapshot import closed, view
from tests.environments.test_morpion_sharded_training_v2 import Evaluation


def policy(mode: str = "uniform_over_depths") -> dict:
    """Return the paired experimental composition."""
    return dict(
        contract=SAMPLING_CONTRACT,
        seed=1729,
        nonterminal_sampling=mode,
        terminal_sampling="uniform_over_distinct_terminals",
        terminal_fraction=0.2,
    )


def evidence(name: str, payload: dict) -> None:
    """External runner collects assertions' artifacts without streaming test logs."""
    directory = os.environ.get("T2_VALIDATION_EVIDENCE_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / (name + ".json")).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )


def test_uniform_and_capped_depth_quota_oracles() -> None:
    """Independent global priorities and exhausted-depth quota accounting."""
    positions = [
        SamplingPosition(
            str(i), str(i), 0 if i < 2 else 1 if i < 8 else 2, "ESTIMATE", False
        )
        for i in range(100)
    ]
    actual = select_positions(
        positions,
        count=20,
        seed=4,
        generation=3,
        uniform_depths=False,
        terminal_fraction=None,
    )
    expected = sorted(
        positions,
        key=lambda p: hashlib.sha256(
            f"representative_v1:4:3:{p.identity}".encode()
        ).digest(),
    )[:20]
    assert actual == expected and any(int(p.identity) > 20 for p in actual)
    balanced = select_positions(
        positions,
        count=20,
        seed=4,
        generation=3,
        uniform_depths=True,
        terminal_fraction=None,
    )
    assert Counter(p.depth for p in balanced) == {0: 2, 1: 6, 2: 12}
    rotated = select_positions(
        positions,
        count=20,
        seed=4,
        generation=4,
        uniform_depths=True,
        terminal_fraction=None,
    )
    assert {p.identity for p in rotated} != {p.identity for p in balanced}


def graph(terminal_count: int) -> list[ScientificFixtureNode]:
    """Legal geometry with controlled Values, not claims of solved game positions."""
    dynamics = MorpionDynamics()
    state = MorpionStateCheckpointCodec().load_state_ref((0, ()))
    nodes = []
    for depth in range(32):
        actions = dynamics.all_legal_actions(state)
        assert len(actions) >= 2
        main_id, side_id = "0" if depth == 0 else f"{depth:04d}", f"side-{depth:04d}"
        children = (f"{depth + 1:04d}", side_id) if depth < 31 else (side_id,)
        direct = canonical_value.make_estimate_value(score=40)
        # A tree-derived FORCED value needs a closed child set whose exact
        # maximum is the same score. Keep the entire main chain consistent.
        tree = canonical_value.make_forced_value(score=60)
        nodes.append(
            ScientificFixtureNode(
                main_id,
                depth,
                state,
                Evaluation(direct, tree, all_branches_generated=True),
                () if depth == 0 else ("0" if depth == 1 else f"{depth - 1:04d}",),
                children,
                3,
            )
        )
        side = dynamics.step(state, actions[1]).next_state
        value = (
            canonical_value.make_terminal_value(
                score=depth + 1, over_event=OverEvent(outcome=Outcome.DRAW)
            )
            if depth < terminal_count
            else canonical_value.make_forced_value(score=60)
        )
        nodes.append(
            ScientificFixtureNode(
                side_id, depth + 1, side, Evaluation(value, None), (main_id,), (), 3
            )
        )
        state = dynamics.step(state, actions[0]).next_state
    # A true duplicate reference under another source ID must consume no quota.
    nodes.append(replace(nodes[-1], id="zz-duplicate", parent_ids=()))
    return nodes


@pytest.mark.parametrize("terminal_count", [0, 2, 24])
def test_native_split_sampling_retry_cold_restore_and_provenance(
    tmp_path: Path, terminal_count: int
) -> None:
    """Scan a graph beyond the cap, preserve evidence and survive a cold retry."""
    source = closed(tmp_path / "source", graph(terminal_count))
    args = MorpionBootstrapArgs(
        tmp_path,
        dataset_confidence_policy="selected_value_v2",
        dataset_target_source="effective",
        use_backed_up_value=None,
        value_supervision_policy="D",
        max_rows=24,
        dataset_sampling_policy=policy(),
    )
    oracle = load_closed_scientific_snapshot(source)
    complete = extract_rows_from_training_snapshot(
        args=replace(args, dataset_sampling_policy=None, max_rows=None),
        snapshot=oracle.snapshot,
        generation=1,
        value_contracts=oracle.value_contracts,
        source_provenance=oracle.provenance,
    )
    native = {r.node_id: r for r in complete.rows}
    samples = []
    for attempt in range(2):
        with (
            view(source) as reader,
            disk_dataset_context(IndexedDatasetSource(reader), args) as context,
        ):
            stream = context.stream(1)
            rows = tuple(stream.rows)
            output = tmp_path / f"rows-{attempt}.jsonl"
            save_morpion_supervised_rows_streaming(
                rows=rows, metadata=stream.metadata, path=output
            )
            samples.append(output.read_bytes())
    assert samples[0] == samples[1]
    receipt = stream.metadata["canonical_sampling"]
    assert len(rows) == 24 < len(native)
    assert any(r.depth > max(p.depth for p in complete.rows[:24]) for r in rows)
    identities = [canonical_identity(r) for r in rows]
    assert len(set(identities)) == len(rows)
    assert identities == [canonical_key(r.state_ref_payload) for r in rows]
    assert receipt["duplicate_canonical_rows"] > 0
    assert any(r.is_exact and not r.is_terminal for r in rows)
    forced_examples = [
        r
        for r in rows
        if r.is_exact
        and not r.is_terminal
        and r.metadata["value_supervision_evidence"]["effective_source"] == "tree_child"
    ]
    assert forced_examples
    assert all(
        r.metadata["value_supervision_evidence"]["effective"] == 60
        and r.metadata["value_supervision_evidence"]["direct"] == 40
        and r.metadata["value_supervision_evidence"]["backup"] == 60
        for r in forced_examples
    )
    for row in rows:
        before = native[row.node_id]
        for key in ("target_confidence", "target_source", "value_supervision_evidence"):
            assert row.metadata[key] == before.metadata[key]
        assert row.target_value == before.target_value
    for name in ("train", "validation"):
        group = receipt["populations"][name]
        assert sum(group["selected_depths"].values()) == group["selected"]
        assert group["selected_categories"].get("TERMINAL", 0) <= group[
            "available_categories"
        ].get("TERMINAL", 0)
        if terminal_count == 0:
            assert group["selected_categories"].get("TERMINAL", 0) == 0
    validation = {
        p["canonical_sha256"]
        for p in receipt["positions"]
        if p["split"] == "validation"
    }
    train = set(identities) - validation
    assert not train & validation
    assert all(is_validation_identity(k, fraction=0.2, seed=0) for k in validation)
    rotated, rotated_metadata = sample_dataset(
        lambda: complete.rows,
        dict(complete.metadata),
        policy=policy(),
        generation=2,
        budget=24,
        fraction=0.2,
        split_seed=0,
    )
    second_validation = {
        canonical_identity(r)
        for r in rotated
        if is_validation_identity(canonical_identity(r), fraction=0.2, seed=0)
    }
    second_train = {canonical_identity(r) for r in rotated} - second_validation
    assert not train & second_validation and not validation & second_train
    assert set(identities) != {canonical_identity(r) for r in rotated}
    evidence(
        f"sampling-terminal-{terminal_count}",
        dict(
            receipt=receipt,
            next_generation=rotated_metadata["canonical_sampling"],
            retry_identical=True,
            canonical_separation=True,
            provenance_preserved=True,
            exact_effective_estimated_direct=[r.metadata for r in forced_examples],
            old_prefix_max_depth=max(p.depth for p in complete.rows[:24]),
        ),
    )


def test_saved_policy_and_compatibility(tmp_path: Path) -> None:
    """Opt-in fields round trip and incompatible resumed scientific recipes fail."""
    legacy = MorpionBootstrapArgs(tmp_path)
    assert (
        "dataset_sampling_policy"
        not in bootstrap_config_to_dict(bootstrap_config_from_args(legacy))["dataset"]
    )
    args = replace(
        legacy,
        dataset_target_source="effective",
        use_backed_up_value=None,
        dataset_confidence_policy="selected_value_v2",
        value_supervision_policy="D",
        dataset_sampling_policy=policy(),
        max_rows=2048,
    )
    config = bootstrap_config_from_dict(
        bootstrap_config_to_dict(bootstrap_config_from_args(args))
    )
    restored = _bootstrap_args_with_persisted_config(legacy, persisted_config=config)
    assert restored.dataset_sampling_policy == policy()
    from chipiron.environments.morpion.bootstrap.launcher import launcher_args_from_cli

    cli = launcher_args_from_cli([
        "--work-dir",
        str(tmp_path),
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--dataset-target-source",
        "effective",
        "--value-supervision-policy",
        "D",
        "--dataset-sampling-policy",
        json.dumps(policy()),
        "--max-rows",
        "2048",
    ])
    assert cli.bootstrap_args.dataset_sampling_policy == policy()

    for changed in (
        replace(config, dataset=replace(config.dataset, value_supervision_policy="A")),
        replace(
            config,
            dataset=replace(
                config.dataset,
                dataset_sampling_policy=policy("uniform_over_distinct_positions"),
            ),
        ),
        replace(config, validation_seed=77),
    ):
        with pytest.raises(ValueError, match="Unsafe"):
            validate_bootstrap_config_change(config, changed)


@pytest.mark.parametrize("terminals", [0, 1, 10, 29, 30])
def test_terminal_shortages_never_repeat_positions(terminals: int) -> None:
    """Exhaust either stratum while preserving size and distinctness."""
    positions = [
        SamplingPosition(
            str(i), str(i), i % 4, "TERMINAL" if i < terminals else "FORCED", False
        )
        for i in range(30)
    ]
    chosen = select_positions(
        positions,
        count=20,
        seed=1729,
        generation=1,
        uniform_depths=True,
        terminal_fraction=0.2,
    )
    assert len(chosen) == len({p.identity for p in chosen}) == 20
    assert sum(p.category == "TERMINAL" for p in chosen) == min(
        terminals, max(4, 20 - (30 - terminals))
    )
    assert (
        select_positions(
            list(reversed(positions)),
            count=20,
            seed=1729,
            generation=1,
            uniform_depths=True,
            terminal_fraction=0.2,
        )
        == chosen
    )


def test_population_digest_binds_policy_evidence_but_membership_is_stable(
    tmp_path: Path,
) -> None:
    """Changing the floor, objective or sampler never silently reuses a population digest."""
    from chipiron.environments.morpion.learning import load_morpion_supervised_rows
    from chipiron.environments.morpion.learning.value_supervision import (
        supervision_metadata,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
        _split_identified_rows,
    )
    from tests.environments.test_morpion_value_supervision import rows_file

    rows = load_morpion_supervised_rows(rows_file(tmp_path)).rows
    identified = [(r, canonical_identity(r)) for r in rows]
    seed = next(
        i
        for i in range(100)
        if is_validation_identity(identified[0][1], fraction=0.99, seed=i)
    )
    original = _split_identified_rows(identified, fraction=0.99, seed=seed)
    first, key = identified[0]
    changed_bound = {
        **first.metadata["value_supervision_evidence"],
        "certified_lower": 50,
    }
    for metadata in (
        {**first.metadata, **supervision_metadata("A")},
        {**first.metadata, "dataset_sampling_policy": policy()},
        {**first.metadata, "value_supervision_evidence": changed_bound},
    ):
        other = _split_identified_rows(
            [(replace(first, metadata=metadata), key), *identified[1:]],
            fraction=0.99,
            seed=seed,
        )
        assert other.validation_indices == original.validation_indices
        assert (
            other.validation_population_sha256 != original.validation_population_sha256
        )
