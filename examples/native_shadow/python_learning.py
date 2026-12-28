"""Python comparison owner for the same isolated Morpion learning stages.

ControlledRunner owns the sole graph and its real direct-write hooks. The owner
only composes existing Growth, Dataset, activation and reevaluation operations.
No production backend registration or scientific acceptance is supplied here.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.control import (
    MorpionBootstrapEffectiveRuntimeConfig,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    object_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.live_inputs import (
    prepare_native_dataset_input,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
)
from chipiron.environments.morpion.bootstrap.runtime.reevaluation_patching import (
    protects_model_prediction,
)
from examples.native_shadow.adapter import ControlledRunner
from examples.native_shadow.experimental_identity import producer
from examples.native_shadow.learning_search import (
    finalize_observations,
    scientific_context,
)

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )
    from examples.native_shadow.adapter import NativeRecipe


class PythonLearningSearch:
    """One actual Python search with the same bounded learning-cycle operations."""

    def __init__(
        self, extension: Path, recipe: NativeRecipe, bundle: Path, config: dict
    ) -> None:
        """Observe actual genesis and retain its real native Python checkpoint."""
        self.extension, self.recipe, self.config = extension, recipe, config
        self.variant, self.opening, self.root, self.max_nodes = (
            recipe.variant,
            recipe.opening,
            recipe.root,
            recipe.max_nodes,
        )
        self._bundle = bundle
        # Rust Search::new starts evaluator generation at zero. This explicit
        # comparison generation counts the same future-only replacements; it is
        # not Python Anemone's internal direct_evaluation_version.
        self.generation = 0
        self.runner = ControlledRunner(
            recipe.variant, recipe.opening, recipe.root, recipe.max_nodes
        )
        self.runner.load_or_create(
            None,
            bundle,
            MorpionBootstrapEffectiveRuntimeConfig(recipe.max_nodes * 10, 0.1),
        )
        self.runner.bind_resources()
        self.producer = producer(extension, config, artifact_digest(bundle))
        self.model_pins = {str(bundle): artifact_digest(bundle)}
        genesis = Path(config["args"]["work_dir"]) / "python-genesis.json.zst"
        require(not genesis.exists(), "Python genesis already exists")
        self.runner.save_checkpoint(genesis)
        self.tracker.parent_checkpoint = artifact_digest(genesis)
        self.seal()

    @property
    def bundle(self) -> Path:
        """Return the actual model currently bound by the runner."""
        return self._bundle

    @property
    def node_count(self) -> int:
        """Read the graph's node count without exporting any states."""
        return self.runner.current_tree_size()

    @property
    def tracker(self) -> GrowthPredictionOrigins:
        """Use the production identity-based origin audit, never detached wrappers."""
        tracker = self.runner.prediction_origins()
        require(tracker is not None, "Missing Python prediction origins")
        assert tracker is not None
        return tracker

    @property
    def streams(self) -> dict[str, Any]:
        """Expose the existing recorded streams for complete controlled replay."""
        return self.runner.streams

    def seal(self, patch: MorpionReevaluationPatch | None = None) -> None:
        """Audit actual Python stores and share only experimental event finalization."""
        finalize_observations(self.tracker, self.producer, self.model_pins, patch)

    def grow(self, steps: int = 1) -> list[dict]:
        """Use ordinary Growth and seal once at the shared phase boundary."""
        require(type(steps) is int and steps >= 0, "Invalid Growth step count")
        reports = []
        for _ in range(steps):
            before = self.node_count
            self.runner.grow(1)
            runtime = self.runner.scientific_runtime()
            report = runtime.latest_step_report
            selection = (
                None
                if not self.runner.last_growth_steps or report is None
                else report.selector_report
            )
            reports.append({
                "selected": None
                if selection is None
                else [
                    selection.selected_node_id,
                    selection.selected_depth,
                    selection.selected_node_rank,
                ],
                "nodes": self.node_count,
                "edges": self.runner.current_tree_branch_count(),
                "new_nodes": self.node_count - before,
            })
        self.seal()
        return reports

    def activate(self, bundle: Path) -> None:
        """Delegate future-only replacement; retain every existing direct slot."""
        tracker = self.tracker
        before = dict(tracker.expected_values)
        revision = tracker.revision
        self.runner.switch_model_evaluator(bundle)
        self._bundle = bundle
        self.generation += 1
        self.model_pins[str(bundle)] = artifact_digest(bundle)
        self.producer = {
            **self.producer,
            "identity": {
                **self.producer["identity"],
                "evaluator": artifact_digest(bundle),
            },
        }
        tracker = self.tracker
        require(
            tracker.revision == revision
            and tracker.expected_values.keys() == before.keys()
            and all(
                value is tracker.expected_values[key] for key, value in before.items()
            ),
            "Python model activation rewrote direct values",
        )

    def proposal(self, limit: int = 128) -> MorpionReevaluationPatch:
        """Use physical Python states, lexical IDs and the unchanged numeric rule."""
        require(type(limit) is int and limit >= 0, "Invalid reevaluation limit")
        runtime = self.runner.scientific_runtime()
        nodes = runtime._nodes_by_public_id()
        evaluator = runtime.tree_manager.node_evaluator.master_state_value_evaluator
        rows = []
        for key in sorted(nodes)[:limit]:
            node = nodes[key]
            evaluation = node.tree_evaluation
            if protects_model_prediction(
                evaluation.direct_value,
                evaluation.tree_value,
                node.all_branches_generated,
            ):
                continue
            prediction = evaluator.evaluate(node.state).score
            rows.append(
                MorpionReevaluationPatchRow(
                    key,
                    (1 / 0.99999999) ** node.tree_depth * prediction,
                    is_exact=False,
                    is_terminal=False,
                    metadata={
                        "source": "active_model_reevaluation",
                        "numeric_policy": GROWTH_NUMERIC_POLICY,
                        "tree_depth": node.tree_depth,
                    },
                )
            )
        tracker = self.tracker
        return MorpionReevaluationPatch(
            f"experimental-refresh-{tracker.generation}",
            "experimental",
            self.generation,
            "incumbent",
            str(self.bundle),
            tuple(rows),
            tree_generation=tracker.generation - 1,
            metadata={
                "atomic_reevaluation": {
                    "model": {
                        "sha256": tracker.model_sha256,
                        "generation": self.generation,
                    }
                }
            },
        )

    def apply(self, patch: MorpionReevaluationPatch) -> dict:
        """Keep exact protection, EMA, origin hooks and backup in their actual owners."""
        tracker = self.tracker
        before = dict(tracker.expected_values)
        source = Source(
            "experimental-native-bootstrap",
            tracker.generation - 1,
            object_digest({
                "backend": "python",
                "revision": tracker.revision,
                "generation": self.generation,
                "nodes": self.node_count,
                "parent_checkpoint": tracker.parent_checkpoint,
            }),
            tracker.generation - 1,
            self.generation,
        )
        tracker.live_source = {
            "incarnation": "isolated-native-bootstrap",
            "source": source.to_metadata(),
        }
        self.runner.apply_reevaluation_patch(patch)
        tracker = self.tracker
        assert tracker.disposition is not None
        receipt = tracker.disposition.to_metadata()
        applied = tracker.disposition.applied
        after = tracker.expected_values
        receipt["changed"] = sum(before[key] != after[key] for key in applied)
        receipt["decreased"] = sum(
            before[key] is not None and after[key].score < before[key].score
            for key in applied
        )
        self.seal(patch)
        return receipt

    def context(self) -> dict:
        """Supply the shared, explicitly experimental Dataset identity shape."""
        return scientific_context(
            self.tracker, self.producer, self.generation, self.bundle
        )

    def prepare_rows(
        self, paths: MorpionBootstrapPaths, args: MorpionBootstrapArgs, number: int
    ) -> Path:
        """Use the production Python population guard and compact Dataset sampler."""
        target = paths.rows_jsonl_path_for_generation(number)
        prepare_native_dataset_input(paths, args, self.runner, self.context(), target)
        return target
