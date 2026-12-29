"""Optional Rust owner for H's existing Integer Bootstrap search contract.

Only detached transport records cross this boundary. The existing application
retains training, acceptance, candidate RNG/Adam and the complete recovery root.
"""

# Receipt/count primitives reject bool-as-int and coercing subclasses.
# pylint: disable=unidiomatic-typecheck

import hashlib
import importlib.util
import json
import os
import uuid
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anemone._best_effort import format_over_event
from anemone.node_evaluation.direct.score import scale_nonterminal_score
from anemone.training_export import TrainingNodeSnapshot

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.search_backend import PredictionInput, Predictor
from chipiron.environments.integer_reduction.players.evaluators.integer_reduction_state_evaluator import (
    _terminal_over_event,
)

if TYPE_CHECKING:
    from random import Random

    from anemone.value_updates import NodeValueUpdate


PROFILE = "deterministic-best-v1"
EXTENSION_ENV = "ANEMONE_INTEGER_NATIVE_EXTENSION"


def extension_path() -> Path:
    """Require explicitly selected existing native code; never install or fall back."""
    configured = os.environ.get(EXTENSION_ENV)
    require(bool(configured), f"Rust Integer requires {EXTENSION_ENV}.")
    assert configured is not None
    path = Path(configured).resolve()
    require(path.is_file(), "Rust Integer extension is unavailable.")
    return path


def load_extension(path: Path) -> Any:
    """Load only the optional bridge; no Morpion Python composition is imported."""
    spec = importlib.util.spec_from_file_location("anemone_native_consumer", path)
    require(spec is not None and spec.loader is not None, "Invalid native extension.")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(hasattr(module, "IntegerSearch"), "Extension has no native Integer owner.")
    return module


@dataclass
class NativeIntegerSearch:
    """One native graph, with application predictors and detached training records."""

    native: Any
    predict: Predictor

    @classmethod
    def fresh(
        cls, module: Any, predict: Predictor, *, root: int = 12, steps: int = 0
    ) -> NativeIntegerSearch:
        """Preserve the complete game state, including nonzero initial step offsets."""
        require(
            type(root) is int
            and 0 < root < 2**64
            and type(steps) is int
            and 0 <= steps < 2**64,
            "Invalid bounded native Integer state.",
        )
        owner = cls(module.IntegerSearch(root, steps, uuid.uuid4().hex), predict)
        owner._evaluate()
        return owner

    def _evaluate(self) -> None:
        """Apply the existing application score transform exactly once in binary64."""
        request = self.native.request()
        if request is None:
            return
        scores = array(
            "d",
            (
                scale_nonterminal_score(self.predict(tuple(state)), depth)
                for state, depth in zip(
                    request["states"], request["depths"], strict=True
                )
            ),
        )
        self.native.apply(request["token"], scores, request["nodes"])

    @property
    def generation(self) -> int:
        """Read the engine's active evaluator generation."""
        return int(json.loads(self.native.source())["generation"])

    def grow(self, steps: int = 1) -> None:
        """Reuse native Uniform selection, complete expansion and all-parent backup."""
        require(type(steps) is int and steps >= 0, "Invalid Growth step count.")
        for _ in range(steps):
            # This contributor adapter already bounds its complete observation to 512.
            if self.observe()[0].is_exact:
                break
            self.native.advance()
            self._evaluate()

    def observe(self, *, limit: int = 512) -> tuple[TrainingNodeSnapshot, ...]:
        """Project a complete bounded inventory without constructing Python nodes."""
        require(type(limit) is int and 0 < limit <= 512, "Invalid observation bound.")
        result = []
        for row in json.loads(self.native.observe(limit))["nodes"]:
            direct, tree, effective = (
                row[slot] for slot in ("direct", "tree", "effective")
            )
            children = row["outgoing"]
            result.append(
                TrainingNodeSnapshot(
                    node_id=str(row["id"]),
                    parent_ids=tuple(
                        sorted({str(edge["parent"]) for edge in row["incoming"]})
                    ),
                    child_ids=tuple(sorted(str(edge["child"]) for edge in children)),
                    depth=row["depth"],
                    state_ref_payload=tuple(row["state"]),
                    direct_value_scalar=None if direct is None else direct["score"],
                    tree_value_scalar=None if tree is None else tree["score"],
                    effective_value_scalar=None
                    if effective is None
                    else effective["score"],
                    effective_value_source=row["effective_source"],
                    target_value_scalar=None if tree is None else tree["score"],
                    is_terminal=row["terminal"],
                    is_exact=effective is not None
                    and effective["certainty"] != "estimate",
                    backed_up_value_scalar=None if tree is None else tree["score"],
                    over_event_label=format_over_event(_terminal_over_event())
                    if effective is not None and effective["certainty"] != "estimate"
                    else None,
                    metadata={
                        "search_observation_v1": {
                            "edges": tuple(
                                (edge["action"], str(edge["child"]))
                                for edge in children
                            ),
                            "complete": row["complete"],
                            "direct_certainty": None
                            if direct is None
                            else direct["certainty"],
                            "tree_certainty": None
                            if tree is None
                            else tree["certainty"],
                            "effective_certainty": None
                            if effective is None
                            else effective["certainty"],
                            "direct_generation": row["direct_generation"],
                        }
                    },
                )
            )
        return tuple(result)

    def prediction_inputs(self, *, limit: int) -> tuple[PredictionInput, ...]:
        """Retain H's ordered unresolved-frontier selection and overflow refusal."""
        require(type(limit) is int and 0 < limit <= 512, "Invalid prediction bound.")
        return tuple(
            PredictionInput(row.node_id, row.state_ref_payload, row.depth)
            for row in self.observe()
            if not row.is_exact and not row.child_ids
        )[:limit]

    def switch(self, predict: Predictor) -> None:
        """Replace future predictions while preserving every historical value."""
        self.native.switch()
        self.predict = predict

    def apply(self, updates: tuple[NodeValueUpdate, ...]) -> dict[str, int | None]:
        """Validate the entire accepted direct batch before native propagation."""
        if not updates:
            return {"applied": 0, "ancestors": 0}
        eligible = {row.node_id for row in self.observe() if not row.is_exact}
        require(
            bool(updates)
            and len({u.node_id for u in updates}) == len(updates)
            and all(
                u.node_id in eligible
                and u.is_exact is False
                and u.is_terminal is False
                and u.backed_up_value is None
                for u in updates
            ),
            "Invalid or exact-node reevaluation.",
        )
        source = json.loads(self.native.source())
        self.native.patch(
            source["epoch"],
            source["generation"],
            [int(update.node_id) for update in updates],
            array("d", (update.direct_value for update in updates)),
        )
        # The public protocol permits unavailable diagnostics. Do not invent a
        # recomputation count from topology; actual ancestor values are tested.
        return {"applied": len(updates), "ancestors": None}

    def recommendation(self, rng: Random) -> str:
        """Return the declared deterministic choice without consuming application RNG."""
        del rng
        return str(self.native.recommendation())

    def fingerprint(self) -> str:
        """Hash deterministic settled continuation bytes, excluding public epochs."""
        return hashlib.sha256(self.native.snapshot()).hexdigest()

    def save(self, directory: Path) -> None:
        """Write backend state; the existing application commits and authenticates it."""
        payload = self.native.snapshot()
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "integer.native").write_bytes(payload)


@dataclass(frozen=True)
class NativeBackend:
    """Explicit optional implementation of the existing SearchFactory protocol."""

    profile: str
    extension: Path
    digest: str

    @classmethod
    def selected(cls, profile: str) -> NativeBackend:
        """Refuse unsupported policy or missing native code before creating outputs."""
        require(profile == PROFILE, "Rust Integer supports deterministic-best-v1 only.")
        path = extension_path()
        load_extension(path)
        return cls(profile, path, hashlib.sha256(path.read_bytes()).hexdigest())

    @property
    def identity(self) -> str:
        """Bind the actual native binary into the existing accepted recipe."""
        return f"anemone_rust:integer-total-steps-v1:{self.profile}:{self.digest}"

    def _module(self) -> Any:
        require(
            hashlib.sha256(self.extension.read_bytes()).hexdigest() == self.digest,
            "Native Integer binary changed.",
        )
        return load_extension(self.extension)

    def fresh(self, predict: Predictor) -> NativeIntegerSearch:
        """Construct the same root and objective used by the preserved Python fixture."""
        return NativeIntegerSearch.fresh(self._module(), predict)

    def restore(self, directory: Path, predict: Predictor) -> NativeIntegerSearch:
        """Recover one fresh native owner after the app validates its whole closure."""
        payload = (directory / "integer.native").read_bytes()
        native = self._module().IntegerSearch.from_snapshot(payload, uuid.uuid4().hex)
        return NativeIntegerSearch(native, predict)
