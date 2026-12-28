"""Two real candidate computations preserve independent numerical histories."""

from typing import TYPE_CHECKING

from chipiron.environments.integer_reduction.bootstrap.artifacts import read_json
from chipiron.environments.integer_reduction.bootstrap.learning import (
    CANDIDATES,
    exact_rows,
    publish_candidate,
    train_candidate,
)
from chipiron.environments.integer_reduction.bootstrap.search import (
    create_search,
    observations,
)
from chipiron.learning.selection import best_validation_candidate

if TYPE_CHECKING:
    from pathlib import Path


def test_two_candidates_continue_their_own_adam_and_rng(tmp_path: Path) -> None:
    """A validation loser continues its own weights/moments, never the winner's."""
    search = create_search()
    for _ in range(4):
        search.step()
    rows = exact_rows(observations(search))
    validation = tuple(row for row in rows if (row.value, row.steps) == (2, 3))
    training = tuple(row for row in rows if row not in validation)
    first = {
        spec.name: train_candidate(tmp_path, spec, None, training, validation)
        for spec in CANDIDATES
    }
    parents = {
        name: publish_candidate(tmp_path, value) for name, value in first.items()
    }
    losses = {name: value.evidence["validation_loss"] for name, value in first.items()}
    winner = best_validation_candidate(losses)
    assert len(set(losses.values())) == 2
    assert all(
        value.evidence["validation_loss"] < value.evidence["before_validation_loss"]
        for value in first.values()
    )
    for spec in CANDIDATES:
        resumed = train_candidate(
            tmp_path, spec, parents[spec.name], training, validation
        )
        manifest = read_json(tmp_path, parents[spec.name])
        assert resumed.evidence["before"] == {
            key: manifest[key] for key in ("weights", "adam", "steps")
        }
        assert resumed.evidence["steps"] == 64
        if spec.name != winner:
            assert (
                resumed.evidence["before"]["weights"]
                != first[winner].evidence["weights"]
            )
        replay = train_candidate(
            tmp_path, spec, parents[spec.name], training, validation
        )
        assert replay.evidence == resumed.evidence
