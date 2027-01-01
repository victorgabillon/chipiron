"""Frozen inventory borrows one Dataset result without weakening Training checks."""

import copy
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    dataset_publication as dataset,
)
from chipiron.environments.morpion.bootstrap import (
    live_recovery as recovery,
)
from chipiron.environments.morpion.bootstrap import (
    training_publication as training,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
    growth_tree_ownership,
)
from tests.environments.test_morpion_live_consumer_authority import (
    _prepare_live_training,
)
from tests.environments.test_morpion_live_consumer_authority import consumer as consumer
from tests.environments.test_morpion_live_consumer_authority import (
    live_fixture as live_fixture,
)
from tests.environments.test_morpion_live_consumer_authority import (
    monitored as monitored,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )

pytestmark = pytest.mark.fast


@pytest.fixture
def cohort(
    consumer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[SimpleNamespace, MorpionBootstrapRunState]]:
    """Use actual four-row source, accepted Dataset and two tiny candidate models."""
    state = _prepare_live_training(consumer, monkeypatch)
    # This fixture deliberately has no physical genesis capsule; its current
    # Source, Dataset, Ready, Training and model dependencies remain real.
    monkeypatch.setattr(recovery, "publication_records", lambda _: [])
    with (
        growth_tree_ownership(consumer.paths),
        growth_receipt_ownership(consumer.paths),
    ):
        yield consumer, state


def domain_counts(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count the actual complete Dataset/domain and model readers, without replacing them."""
    counts: Counter[str] = Counter()
    for module, name, key in (
        (dataset, "accepted_dataset_identity", "dataset"),
        (dataset, "_validate_mixed_rows", "rows_semantics"),
        (training, "_validate", "training"),
    ):
        original = getattr(module, name)

        def counted(
            *args: Any, _original: Any = original, _key: str = key, **kwargs: Any
        ) -> Any:
            counts[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    return counts


def accepted_files(
    f: SimpleNamespace, state: MorpionBootstrapRunState
) -> dict[str, Path]:
    """Resolve files through the accepted records, with no alternate authority."""
    record = training.publication_record(state, f.source_identity.generation)
    proposal = dataset._proposal(f.paths, record[dataset.ACCEPTED])
    trained = training._proposal(f.paths, record[training.ACCEPTED])
    model = next(iter(trained["models"].values()))
    return {
        "rows": f.paths.work_dir / proposal["manifest"]["rows_path"],
        "source_rows": f.paths.work_dir / f.rows_ref.path,
        "source_descriptor": f.paths.work_dir / record["descriptor"]["path"],
        "dataset_proposal": dataset._directory(
            f.paths, record[dataset.ACCEPTED]["attempt_id"]
        )
        / "proposal.json",
        "training_proposal": training._directory(
            f.paths, record[training.ACCEPTED]["attempt_id"]
        )
        / "proposal.json",
        "model": f.paths.work_dir / model["path"] / "param.pt",
        "optimizer": f.paths.work_dir / model["path"] / "optimizer.pt",
        "manifest": f.paths.work_dir / model["path"] / "morpion_manifest.json",
    }


def test_one_complete_dataset_validation_per_hot_inventory(
    cohort: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepare/precommit each validate once; cold retains both full validations."""
    f, state = cohort
    before = asdict(state)
    counts = domain_counts(monkeypatch)
    cold = recovery._runtime_dependencies(f.paths, state, recovering=True)
    assert counts == {"dataset": 2, "rows_semantics": 2, "training": 1}
    for _ in range(2):
        counts.clear()
        assert recovery._runtime_dependencies(f.paths, state) == cold
        assert counts == {"dataset": 1, "rows_semantics": 1, "training": 1}
    counts.clear()
    training.accepted_selected_model(f.paths, state, f.source_identity.generation)
    assert counts == {"dataset": 1, "rows_semantics": 1, "training": 1}
    assert asdict(state) == before


def test_dataset_semantic_reads_are_individually_fenced_before_validation(
    cohort: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reused reader consumes already fenced files, not unvisited directory contents."""
    f, state = cohort
    files = accepted_files(f, state)
    required = {
        files[key]
        for key in ("rows", "source_rows", "source_descriptor", "dataset_proposal")
    }
    required.add(f.paths.bootstrap_config_path)
    fenced: set[Path] = set()
    original_fence = recovery.artifact_stat_identity
    original_identity = dataset.accepted_dataset_identity
    original_open = Path.open
    reads: set[Path] = set()

    def fence(path: Path) -> Any:
        value = original_fence(path)
        fenced.add(path)
        return value

    def opened(path: Path, *args: Any, **kwargs: Any) -> Any:
        mode = args[0] if args else kwargs.get("mode", "r")
        if "r" in mode and path.is_relative_to(f.paths.work_dir):
            reads.add(path)
        return original_open(path, *args, **kwargs)

    def identity(*args: Any, **kwargs: Any) -> Any:
        before = set(fenced)
        assert required <= before
        with monkeypatch.context() as reader:
            reader.setattr(Path, "open", opened)
            result = original_identity(*args, **kwargs)
        assert reads <= before
        return result

    monkeypatch.setattr(recovery, "artifact_stat_identity", fence)
    monkeypatch.setattr(dataset, "accepted_dataset_identity", identity)
    recovery._runtime_dependencies(f.paths, state)
    assert files["rows"] in reads and files["source_rows"] in reads


@pytest.mark.parametrize(
    "damage",
    [
        "rows",
        "source_rows",
        "source_descriptor",
        "dataset_proposal",
        "training_proposal",
        "model",
        "optimizer",
        "manifest",
    ],
)
def test_hot_and_cold_refuse_identical_changed_dependencies(
    cohort: Any, damage: str
) -> None:
    """No previously accepted bytes can exempt corrupt rows, provenance or models."""
    f, state = cohort
    target = accepted_files(f, state)[damage]
    target.write_bytes(target.read_bytes() + b"changed")
    errors = []
    for recovering in (True, False):
        with pytest.raises(ValueError) as error:
            recovery._runtime_dependencies(f.paths, state, recovering=recovering)
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1]


@pytest.mark.parametrize(
    "mutation", ["change", "replace", "add", "remove", "symlink", "parent_symlink"]
)
def test_change_after_dataset_validation_refuses_inventory(
    cohort: Any, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    """Borrowed semantic identity never releases the original complete file fences."""
    f, state = cohort
    target = accepted_files(f, state)["rows"]
    original = training._accepted_selected_model

    def mutate(*args: Any, **kwargs: Any) -> Any:
        assert kwargs["dataset_identity_json"] is not None
        if mutation == "change":
            target.write_bytes(target.read_bytes() + b"changed")
        elif mutation == "replace":
            replacement = target.with_name("replacement")
            replacement.write_bytes(target.read_bytes())
            replacement.replace(target)
        elif mutation == "add":
            target.with_name("added").write_bytes(b"not inventoried")
        elif mutation == "remove":
            target.unlink()
        elif mutation == "symlink":
            replacement = target.with_name("replacement")
            replacement.write_bytes(target.read_bytes())
            target.unlink()
            target.symlink_to(replacement)
        else:
            moved = target.parent.with_name(target.parent.name + "-moved")
            target.parent.rename(moved)
            target.parent.symlink_to(moved, target_is_directory=True)
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "_accepted_selected_model", mutate)
    with pytest.raises(ValueError):
        recovery._runtime_dependencies(f.paths, state)


def test_next_inventory_revalidates_accepted_dataset(
    cohort: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new invocation has no semantic trust from the previous successful cut."""
    f, state = cohort
    recovery._runtime_dependencies(f.paths, state)

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        message = "Changed Dataset semantic validator"
        raise ValueError(message)

    monkeypatch.setattr(dataset, "_validate_mixed_rows", refuse)
    with pytest.raises(ValueError, match="Changed Dataset semantic validator"):
        recovery._runtime_dependencies(f.paths, state)


def test_in_place_state_mutation_refuses_inventory(
    cohort: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even mutation unrelated to the selected Training cannot escape the state fence."""
    f, state = cohort
    original = training.latest_candidate_parents

    def mutate(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        state.metadata["unexpected_writer"] = {"changed": True}
        return result

    monkeypatch.setattr(training, "latest_candidate_parents", mutate)
    with pytest.raises(ValueError, match="Recovery state changed during inventory"):
        recovery._runtime_dependencies(f.paths, state)


@pytest.mark.parametrize("field", ["reference", "source", "rows_sha256", "rows_bytes"])
def test_training_compares_every_expected_dataset_identity(
    cohort: Any, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Reuse changes no Training admission comparison, including digest and size."""
    f, state = cohort
    generation = f.source_identity.generation
    identity = dataset.accepted_dataset_identity(f.paths, state, generation)
    record = training.publication_record(state, generation)
    proposal = copy.deepcopy(training._proposal(f.paths, record[training.ACCEPTED]))
    claimed = proposal["admission"]["dataset"]
    if field == "reference":
        claimed[field]["descriptor_sha256"] = "0" * 64
    elif field == "source":
        claimed[field]["incumbent_epoch"] += 1
    elif field == "rows_sha256":
        claimed[field] = "0" * 64
    else:
        claimed[field] += 1
    original = training.read_object

    def admitted(path: Path) -> dict[str, Any]:
        return (
            proposal["admission"] if path.name == "admission.json" else original(path)
        )

    monkeypatch.setattr(training, "read_object", admitted)
    errors = []
    for borrowed in (None, json.dumps(identity, sort_keys=True)):
        with pytest.raises(ValueError) as error:
            training._validate(
                f.paths,
                state,
                proposal,
                verify=True,
                record=record,
                dataset_identity_json=borrowed,
            )
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1]
