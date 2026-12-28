"""Experimental native graph owner using Chipiron's existing observation policy.

No production runner registration, live admission or scientific publication is
provided. Dataset/training consumers receive the existing detached contracts.
"""

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from anemone.value_updates import NodeValueUpdateResult
from examples.native_neural.geometry import state_from_geometry

from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    PendingPatch,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    object_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import LiveApplication
from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
    _finalize_observed_origins,
)
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    DirectObservation,
    GrowthPredictionOrigins,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
)
from chipiron.environments.morpion.bootstrap.runtime.reevaluation_patching import (
    protects_model_prediction,
)
from chipiron.environments.morpion.types import MorpionState
from examples.native_shadow.adapter import NativePeer, NativeRecipe
from examples.native_shadow.experimental_identity import producer
from examples.native_shadow.observations import NativeObservations, values

if TYPE_CHECKING:
    from pathlib import Path


class LearningSearch:
    """One native graph and the existing application-owned current origin map."""

    def __init__(
        self,
        extension: Path,
        recipe: NativeRecipe,
        bundle: Path,
        config: dict,
        draws: dict | None = None,
    ) -> None:
        """Bind actual source/model bytes and observe the evaluated root birth."""
        self.extension, self.recipe, self.config = extension, recipe, config
        self.peer = NativePeer(extension, recipe, draws, bundle, native_features=True)
        self.producer = producer(extension, config, artifact_digest(bundle))
        self.tracker = GrowthPredictionOrigins(ema_alpha=0.1)
        self.tracker.bind_model(bundle, self.peer.evaluator)
        self.model_pins = {str(bundle): artifact_digest(bundle)}
        self.source = self.population()
        rows = self.directs(self.source)
        self.tracker.bind_direct_observations(rows, epoch=self.source.fence["epoch"])
        # The genesis checkpoint is real. Later logical observations do not
        # serialize the graph; cold persistence belongs to explicit save().
        import hashlib

        self.tracker.parent_checkpoint = hashlib.sha256(
            self.peer.transport.call("snapshot")
        ).hexdigest()
        self.seal()

    @property
    def bundle(self) -> Path:
        """Return the active application model artifact."""
        return self.peer.bundle

    @property
    def node_count(self) -> int:
        """Report graph size without detaching its population."""
        return self.peer.transport.call("metrics")["nodes"]

    def population(self) -> NativeObservations:
        """Project bounded windows; no Python nodes or whole-graph JSON export."""
        return NativeObservations(self.peer.transport.search)

    @staticmethod
    def directs(source: NativeObservations) -> dict[str, DirectObservation]:
        """Read only direct receipt fields for a complete origin audit."""
        return {
            str(row["id"]): DirectObservation(
                str(row["id"]),
                row["depth"],
                values(row).direct_value,
                row["terminal"],
                row["prediction_revision"],
            )
            for row in source.records(source.ids, states=False)
        }

    def grow(self, steps: int = 1) -> list[dict]:
        """Run the existing native driver and observe exactly its new direct stores."""
        reports = []
        for _ in range(steps):
            start = self.peer.transport.call("metrics")["nodes"]
            reports.append(self.peer.grow())
            engine = self.peer.transport.search
            fence = json.loads(engine.source())
            for offset in range(start, fence["nodes"], 128):
                page = json.loads(
                    engine.observation_page(
                        fence["epoch"],
                        fence["revision"],
                        offset,
                        128,
                        include_edges=False,
                    )
                )
                for row in page["nodes"]:
                    self.tracker.observe_direct(
                        DirectObservation(
                            str(row["id"]),
                            row["depth"],
                            values(row).direct_value,
                            row["terminal"],
                            row["prediction_revision"],
                        ),
                        epoch=fence["epoch"],
                    )
        self.source = self.population()
        self.seal()
        return reports

    def seal(self, patch: MorpionReevaluationPatch | None = None) -> None:
        """Reuse actual event construction under the explicit experimental producer."""
        self.source.validate()
        self.tracker.audit_direct(
            self.directs(self.source), epoch=self.source.fence["epoch"]
        )
        finalize_observations(self.tracker, self.producer, self.model_pins, patch)

    def activate(self, bundle: Path) -> None:
        """Bind future predictions; old direct revisions and values stay unchanged."""
        before = self.directs(self.source)
        self.peer.activate(bundle)
        self.tracker.bind_model(bundle, self.peer.evaluator)
        self.model_pins[str(bundle)] = artifact_digest(bundle)
        self.producer = {
            **self.producer,
            "identity": {
                **self.producer["identity"],
                "evaluator": artifact_digest(bundle),
            },
        }
        self.source = self.population()
        require(before == self.directs(self.source), "Activation rewrote direct values")
        self.tracker.audit_direct(before, epoch=self.source.fence["epoch"])

    def proposal(self, limit: int = 128) -> MorpionReevaluationPatch:
        """Evaluate physical frames with the unchanged production numeric recipe."""
        rows = []
        # Production reevaluation exports string-ID order, independently of
        # Dataset's depth/creation order.
        for row in self.source.records(tuple(sorted(self.source.ids))[:limit]):
            slots = values(row)
            if protects_model_prediction(
                slots.direct_value, slots.tree_value, row["complete"]
            ):
                continue
            geometry = row["physical_state"]
            state = MorpionState.from_atomheart_state(
                state_from_geometry(
                    geometry["variant"],
                    geometry["points"],
                    geometry["lines"],
                )
            )
            prediction = self.peer.evaluator.evaluate(state).score
            rows.append(
                MorpionReevaluationPatchRow(
                    str(row["id"]),
                    (1 / 0.99999999) ** row["depth"] * prediction,
                    is_exact=False,
                    is_terminal=False,
                    metadata={
                        "source": "active_model_reevaluation",
                        "numeric_policy": GROWTH_NUMERIC_POLICY,
                        "tree_depth": row["depth"],
                    },
                )
            )
        generation = self.peer.transport.call("metrics")["generation"]
        return MorpionReevaluationPatch(
            f"experimental-refresh-{self.tracker.generation}",
            "experimental",
            generation,
            "incumbent",
            str(self.peer.bundle),
            tuple(rows),
            tree_generation=self.tracker.generation - 1,
            metadata={
                "atomic_reevaluation": {
                    "model": {
                        "sha256": self.tracker.model_sha256,
                        "generation": generation,
                    }
                }
            },
        )

    def apply(self, patch: MorpionReevaluationPatch) -> dict:
        """Use shared stale/repeated/EMA policy; only native Anemone mutates values."""
        before = self.directs(self.source)
        epoch = self.source.fence["epoch"]
        source = Source(
            "experimental-native-bootstrap",
            self.tracker.generation - 1,
            object_digest({
                "producer": self.producer,
                "generation": self.tracker.generation - 1,
                "direct_revisions": self.tracker.direct_revisions,
            }),
            self.tracker.generation - 1,
            self.source.fence["generation"],
        )
        self.tracker.live_source = {
            "incarnation": "isolated-native-bootstrap",
            "source": source.to_metadata(),
        }
        self.tracker.preflight_patch(None, patch, 0.1, observations=before, epoch=epoch)
        assert self.tracker.blend_evidence is not None
        updates = self.tracker.blend_evidence["updates"]
        ids = list(updates)
        self.peer.patch(
            [int(key) for key in ids], [updates[key]["value"] for key in ids]
        )
        self.source = self.population()
        after = self.directs(self.source)
        result = NodeValueUpdateResult(
            requested_count=len(ids),
            applied_count=len(ids),
            missing_node_ids=(),
            skipped_node_ids=(),
        )
        self.tracker.apply_patch(
            None, patch, (), result, observations=after, epoch=epoch
        )
        assert self.tracker.disposition is not None
        receipt = self.tracker.disposition.to_metadata()
        receipt["changed"] = sum(
            before[key].direct_value != after[key].direct_value for key in ids
        )
        receipt["decreased"] = sum(
            after[key].direct_value.score < before[key].direct_value.score
            for key in ids
        )
        self.seal(patch)
        return receipt

    def context(self) -> dict[str, Any]:
        """Supply the existing Dataset identity shape, explicitly experimental."""
        return scientific_context(
            self.tracker, self.producer, self.source.fence["generation"], self.bundle
        )


def finalize_observations(
    tracker: GrowthPredictionOrigins,
    producer: dict,
    model_pins: dict[str, str],
    patch: MorpionReevaluationPatch | None = None,
) -> None:
    """Share experimental finalization after each backend audits actual writes."""
    pending = application = None
    if patch is not None:
        pending = PendingPatch(patch, object_digest(asdict(patch)))
        assert tracker.disposition is not None
        assert tracker.live_source is not None
        source = Source.from_metadata(tracker.live_source["source"])
        application = LiveApplication(
            patch.patch_id,
            pending.content_sha256,
            patch.tree_generation,
            patch.evaluator_generation,
            patch.evaluator_name,
            patch.model_bundle_path,
            tracker.model_sha256,
            len(patch.rows),
            len(tracker.disposition.applied),
            0.1,
            tracker.live_source["incarnation"],
            source,
            source.generation + 1,
        )
        tracker.patch_bytes[pending.content_sha256] = json.dumps(asdict(patch)).encode()
    _finalize_observed_origins(
        tracker,
        producer=producer,
        model_pins=[{"sha256": sha} for sha in model_pins.values()],
        pending=pending,
        application=application,
    )
    tracker.generation += 1
    tracker.finish_accepted_observations()


def scientific_context(
    tracker: GrowthPredictionOrigins,
    producer: dict,
    generation: int,
    bundle: Path,
) -> dict[str, Any]:
    """Supply the existing interpretation context without granting acceptance."""
    return {
        "contract": "live_scientific_v1",
        "incarnation": "isolated-native-bootstrap",
        "generation": tracker.generation - 1,
        "cycle": tracker.generation - 1,
        "incumbent_epoch": generation,
        "producer": producer["identity"],
        "bootstrap_config_hash": producer["identity"]["config_sha256"],
        "model": {"sha256": artifact_digest(bundle)},
    }
