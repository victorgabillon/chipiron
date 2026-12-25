"""Offline actor data from authenticated, ancestry-wide P2 observations.

PR #174's ``iter_action_history`` is the sole scientific admission route. This
module neither walks continuation ancestry nor interprets search/evaluator scores.
It reuses native completed-pair selection and canonical-parent sampling.
"""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from atomheart.games.morpion.dynamics import transform_action_rooted

from chipiron.environments.morpion.bootstrap.action_comparisons import (
    ActionComparisonChunk,
    ActionComparisonError,
    ActionComparisonPair,
    Identity,
    action_comparison_diagnostics,
    sample_action_pairs,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    publication_records,
)
from chipiron.environments.morpion.learning.state_identity import POLICY

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )
    from chipiron.environments.morpion.types import MorpionAction, MorpionState

CONTRACT = "morpion_actor_dataset_v1"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActionComparisonError(message)


@dataclass(frozen=True, slots=True)
class ActorDataSelection:
    """One split and sampling contract for the complete history, not each run."""

    validation_fraction: float = 0.2
    split_seed: int = 0
    sample_seed: int = 0
    train_limit: int | None = None
    validation_limit: int | None = None

    def __post_init__(self) -> None:
        """Reject nonfinite fractions, boolean seeds and ambiguous sample limits."""
        _require(
            0 <= self.validation_fraction <= 1, "Invalid actor validation fraction"
        )
        _require(
            # Seed identities must exclude bool and integer subclasses.
            # pylint: disable-next=unidiomatic-typecheck
            all(type(seed) is int for seed in (self.split_seed, self.sample_seed)),
            "Actor split and sampling seeds must be integers",
        )
        _require(
            all(
                # Sample limits must exclude bool and integer subclasses.
                # pylint: disable-next=unidiomatic-typecheck
                limit is None or (type(limit) is int and limit >= 0)
                for limit in (self.train_limit, self.validation_limit)
            ),
            "Actor sample limits must be nonnegative integers",
        )


@dataclass(frozen=True, slots=True)
class ActorExample:
    """A completed native pair and its original immutable source provenance.

    ``pair.observation`` retains allocation/continuation policy and execution
    identities unchanged, including any recorded future model/inference fields.
    Missing provenance is never inferred from an evaluator or current policy.
    """

    pair: ActionComparisonPair
    chunk_sha256: str
    run_id: str
    source_identity: Identity

    @property
    def legal_actions(self) -> tuple[MorpionAction, ...]:
        """Return every legal full action in the canonical parent frame."""
        parent = self.pair.parent
        actions = tuple(
            sorted(
                transform_action_rooted(action, parent.canonical_transform)
                for action in parent.legal_actions
            )
        )
        _require(len(actions) == len(set(actions)), "Duplicate canonical legal actions")
        _require(
            set(self.pair.canonical_actions) <= set(actions),
            "Selected actor actions are absent from the complete legal inventory",
        )
        return actions

    @property
    def selected_indices(self) -> tuple[int, int]:
        """Locate the two distinct selected actions without coordinate-only keys."""
        actions = self.legal_actions
        first, second = self.pair.canonical_actions
        _require(first != second, "An actor pair must contain distinct full actions")
        return actions.index(first), actions.index(second)

    def parent_state(self) -> MorpionState:
        """Replay the compact parent anchor only when representation is requested."""
        return self.pair.parent.state(canonical=True)


@dataclass(frozen=True, slots=True)
class ActorDataset:
    """A frozen history cut with diagnostics retained before partition sampling."""

    head_id: str
    head_sha256: str
    chunks: tuple[ActionComparisonChunk, ...]
    selection: ActorDataSelection
    train: tuple[ActorExample, ...]
    validation: tuple[ActorExample, ...]

    def manifest(self) -> dict[str, Any]:
        """Bind every ancestor/local increment, split contract and selected pair ID."""
        return {
            "contract": CONTRACT,
            "reader": "iter_action_history",
            "head": {"id": self.head_id, "descriptor_sha256": self.head_sha256},
            "chunks": [
                {
                    "sha256": chunk.sha256,
                    "run_id": chunk.run_id,
                    "source_identity": dict(chunk.source_identity),
                    "observation_ids": [o.observation_id for o in chunk.observations],
                }
                for chunk in self.chunks
            ],
            "split_policy": POLICY,
            "selection": asdict(self.selection),
            "train_pair_ids": [e.pair.pair_id for e in self.train],
            "validation_pair_ids": [e.pair.pair_id for e in self.validation],
        }

    @property
    def identity(self) -> str:
        """Changing a head, ancestor increment, selection or policy changes identity."""
        encoded = json.dumps(
            self.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def require_training_ready(self) -> None:
        """Fail empty partitions without resampling parents or leaking validation."""
        _require(bool(self.train), "Actor training partition is empty")
        _require(bool(self.validation), "Actor validation partition is empty")

    def diagnostics(self) -> dict[str, Any]:
        """Reuse native per-chunk reports and add global, unsampled parent counts."""
        counts: Counter[str] = Counter()
        for chunk in self.chunks:
            parents = {p.anchor_id: p for p in chunk.parents}
            counts.update(
                parents[o.parent_anchor_id].canonical_parent_id
                for o in chunk.observations
            )
        return {
            "chunks": [action_comparison_diagnostics(chunk) for chunk in self.chunks],
            "observations": sum(counts.values()),
            "distinct_canonical_parents": len(counts),
            "parent_observation_counts": dict(sorted(counts.items())),
            "repeated_parent_observations": sum(n - 1 for n in counts.values()),
            "selected_train_pairs": len(self.train),
            "selected_validation_pairs": len(self.validation),
        }


def load_actor_dataset(
    work_dir: Path,
    state: MorpionBootstrapRunState,
    *,
    selection: ActorDataSelection | None = None,
) -> ActorDataset:
    """Read the full authenticated ancestry, then split globally before sampling.

    Requires the history API introduced in PR #174. No local-only fallback is
    permitted. The history reader owns authentication, legal replay, ancestor
    identity visitation and duplicate observation rejection. Native pair selection
    also rejects duplicate IDs, including incomplete observations, globally.
    """
    from chipiron.environments.morpion.bootstrap.action_comparison_publication import (
        iter_action_history,
    )

    selection = selection or ActorDataSelection()
    head = publication_records(state.metadata)[-1]
    head_id, head_sha = head["id"], head["descriptor_sha256"]
    chunks = tuple(iter_action_history(work_dir, state))
    partitions: tuple[tuple[Literal["train", "validation"], int | None], ...] = (
        ("train", selection.train_limit),
        ("validation", selection.validation_limit),
    )
    # Native sampling validates every observation before filtering/limiting,
    # including when limits are zero. Do not collapse parent/action/return repeats.
    selected_pairs = [
        sample_action_pairs(
            chunks,
            partition=partition,
            validation_fraction=selection.validation_fraction,
            split_seed=selection.split_seed,
            sample_seed=selection.sample_seed,
            limit=limit,
        )
        for partition, limit in partitions
    ]
    sources: dict[str, tuple[str, str, Identity]] = {}
    for chunk in chunks:
        provenance = (chunk.sha256, chunk.run_id, chunk.source_identity)
        sources.update((o.observation_id, provenance) for o in chunk.observations)
    train, validation = (
        tuple(
            ActorExample(pair, *sources[pair.observation.observation_id])
            for pair in pairs
        )
        for pairs in selected_pairs
    )
    _require(
        not {e.pair.parent.canonical_parent_id for e in train}
        & {e.pair.parent.canonical_parent_id for e in validation},
        "Actor canonical parent leaked across the complete-corpus split",
    )
    _require(
        (head_id, head_sha)
        == tuple(
            publication_records(state.metadata)[-1][k]
            for k in ("id", "descriptor_sha256")
        ),
        "Actor publication head changed while reading history",
    )
    return ActorDataset(head_id, head_sha, chunks, selection, train, validation)
