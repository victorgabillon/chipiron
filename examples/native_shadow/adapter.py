"""Actual Chipiron Growth beside an optional, non-authoritative native peer.

Only construction inputs and controlled ordering are adapted. Growth, model
loading, exact protection, EMA arithmetic, origin planning and propagation use
their existing owners. No production run-state, receipt mailbox or publication
entrypoint is reachable from this demonstration.
"""

import copy
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from anemone.factory import create_tree_and_value_exploration_with_tree_eval_factory
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.rollouts import RandomLegalPreferOpenableActionSelector
from atomheart.games.morpion.dynamics import _ListBranchKeyGen
from atomheart.games.morpion.state import Variant, initial_state
from examples.native_consumer.native_search import Extension
from examples.native_consumer.transformer import TransformerBank, entity_tensor_rows
from examples.native_neural.geometry import state_from_geometry
from examples.native_neural.models import Models
from tests.controlled_search.morpion import canonical, mapped_action
from tests.controlled_search.trace import first_difference
from tests.test_native_r4_policies import RecordingRandom

from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    CheckpointPatchReceipt,
    PendingPatch,
)
from chipiron.environments.morpion.bootstrap.config import MorpionBootstrapRolloutConfig
from chipiron.environments.morpion.bootstrap.control import (
    MorpionBootstrapEffectiveRuntimeConfig,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    object_digest,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
    _origin,
)
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
)
from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
    RolloutResources,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
    load_morpion_evaluator_from_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
    save_morpion_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_schema import (
    morpion_feature_subset_from_name,
)
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState


def same(expected: Any, actual: Any) -> None:
    """Use the existing structural, ordering and binary64 comparison oracle."""
    difference = first_difference(expected, actual)
    if difference:
        raise AssertionError(difference)


class ControlledDynamics(MorpionDynamics):
    """Preserve actual Chipiron states with the explicit R17 comparison order."""

    reverse_inventory = False

    def legal_actions(self, state: MorpionState) -> Any:
        """Order representatives in the canonical parent frame only for matching."""
        actions = super().legal_actions(state).get_all()
        _, symmetries = canonical(state.to_atomheart_state())
        return _ListBranchKeyGen(
            sorted(
                actions,
                key=lambda action: mapped_action(action, symmetries),
                reverse=self.reverse_inventory,
            )
        )


class ControlledRunner(AnemoneMorpionSearchRunner):
    """Use the production runner with explicit root and comparison RNG inputs."""

    def __init__(
        self,
        variant: str,
        opening: str,
        root: dict | None = None,
        max_nodes: int = 10000,
    ) -> None:
        """Change setup only; ordinary production construction remains untouched."""
        selective = opening == "selective_natural"
        if opening not in {"all_children", "selective_natural"}:
            message = "Unknown opening profile"
            raise ValueError(message)
        if type(max_nodes) is not int or not 1 <= max_nodes <= 100000:
            message = "Shadow node capacity must be an integer in [1, 100000]"
            raise ValueError(message)
        self.max_nodes = max_nodes
        rollout = (
            MorpionBootstrapRolloutConfig(
                enabled=True,
                allocation_count=1,
                allocation_random_seed=24,
                random_seed=25,
                evidence_mode="value_only",
            )
            if selective
            else None
        )
        super().__init__(
            AnemoneMorpionSearchRunnerArgs(
                search_args=default_search_args(rollout=rollout),
                random_seed=23,
                prediction_origin_tracking=True,
                rollout_evidence_mode="value_only" if selective else None,
                max_tree_nodes=max_nodes,
            )
        )
        self.board = (
            state_from_geometry(variant, root["points"], root["lines"])
            if root
            else initial_state(Variant(variant))
        )
        self._dynamics = ControlledDynamics()
        # ONE_PLY consumes OpeningInstructions with popitem (LIFO); selective
        # expansion consumes the initial inventory forward. Match actual birth
        # order explicitly rather than calling those two input orders identical.
        self._dynamics.reverse_inventory = not selective
        self._state_codec.dynamics = self._dynamics
        self.streams = {
            name: RecordingRandom(23 + index)
            for index, name in enumerate(("selection", "allocation", "continuation"))
        }
        self._random_generator = self.streams["selection"]

    def _create_fresh_runtime(
        self, model_bundle_path: Path | None, *, search_args: Any
    ) -> Any:
        """Pass the explicit root through the existing Anemone construction call."""
        runtime = create_tree_and_value_exploration_with_tree_eval_factory(
            state_type=MorpionState,
            dynamics=self._dynamics,
            starting_state=self._dynamics.wrap_atomheart_state(self.board),
            args=search_args,
            random_generator=self._random_generator,
            master_state_evaluator=self._build_master_evaluator(model_bundle_path),
            state_representation_factory=None,
            node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
        )
        self.bind_streams(runtime)
        return runtime

    def bind_streams(self, runtime: Any) -> None:
        """Restore the same three logical streams after native graph deserialization."""
        runtime.node_selector.base.random_generator = self.streams["selection"]
        if self._args.rollout_evidence_mode != "value_only":
            return
        executor = runtime.tree_manager.opening_expansion_executor
        executor.allocation_random_generator = self.streams["allocation"]
        executor.rollout_action_selector = RandomLegalPreferOpenableActionSelector(
            self.streams["continuation"]
        )

    def bind_resources(self) -> None:
        """Bound the real value-only Growth path without application publication."""
        if self._args.rollout_evidence_mode == "value_only":
            self.bind_rollout_resources(RolloutResources(time.monotonic() + 120, 10))
            self.configure_rollout_outcomes(
                run_id="experimental-native-shadow",
                source_identity={"parent_descriptor_sha256": "0" * 64},
                generation=2,
            )

    def nodes(self) -> list[Any]:
        """Expose creation order for bounded comparison, never graph ownership."""
        return sorted(
            self._require_runtime()._nodes_by_public_id().values(), key=lambda n: n.id
        )

    def observe(self) -> dict:
        """Compare topology and all three value slots using the existing oracle."""

        def value(v: Any) -> Any:
            return (
                None
                if v is None
                else [v.score, str(v.certainty).lower().split(".")[-1]]
            )

        rows, edges = [], []
        for node in self.nodes():
            board = node.state.to_atomheart_state()
            (lines, points), maps = canonical(board)
            evaluation = node.tree_evaluation
            rows.append(
                dict(
                    id=node.id,
                    depth=node.tree_depth,
                    points=[list(p) for p in points],
                    lines=[list(line) for line in lines],
                    direct=value(evaluation.direct_value),
                    tree=value(evaluation.tree_value),
                    effective=value(evaluation.get_value()),
                    complete=node.all_branches_generated or node.state.is_terminal,
                    terminal=node.state.is_terminal,
                    parents=[
                        parent.id
                        for parent, branches in node.iter_parent_items()
                        for _ in branches
                    ],
                )
            )
            edges.extend(
                [node.id, list(mapped_action(branch, maps)), child.id]
                for branch, child in node.iter_child_links()
                if child is not None
            )
        return dict(nodes=rows, edges=sorted(edges))


def synthetic_bundles(directory: Path, kind: str) -> list[Path]:
    """Save deterministic, untrained actual model bundles using the real writer."""
    with torch.random.fork_rng(devices=[]):
        bank = (
            TransformerBank(kind)
            if kind in {"transformer", "relational"}
            else Models(kind)
        )
    models = bank._models if isinstance(bank, TransformerBank) else bank.models
    paths = []
    # The second supplied model is deliberately smaller, so EMA exercises a
    # real nonzero decrease rather than a fabricated replacement score.
    base = models[0.0]
    for index, scale in enumerate((1.0, 0.5)):
        model = copy.deepcopy(base)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(scale)
        path = directory / str(index)
        save_morpion_model_bundle(
            model,
            path,
            model_args=model.args,
            metadata={"purpose": "synthetic native shadow; never scientific authority"},
        )
        paths.append(path)
    return paths


class Shadow:
    """Keep all observation and EMA policy in the real Python runner."""

    def __init__(
        self,
        variant: str,
        opening: str,
        bundle: Path,
        root: dict | None = None,
        max_nodes: int = 10000,
    ) -> None:
        """Create a fresh Python authority; native replay is explicitly subordinate."""
        self.variant, self.opening, self.bundle, self.root = (
            variant,
            opening,
            bundle,
            root,
        )
        self.max_nodes = max_nodes
        self.runner = ControlledRunner(variant, opening, root, max_nodes)
        self.runner.load_or_create(
            None, bundle, MorpionBootstrapEffectiveRuntimeConfig(max_nodes * 10, 0.1)
        )
        self.runner.bind_resources()
        self.seal()

    @property
    def tracker(self) -> GrowthPredictionOrigins:
        """Return the actual production observer after its ordinary audit."""
        result = self.runner.prediction_origins()
        assert result is not None
        return result

    def seal(self, patch: MorpionReevaluationPatch | None = None) -> None:
        """Finalize an isolated candidate using existing evidence machinery.

        These in-memory receipts are test candidates, never published authority.
        Only this explicit shadow namespace progresses; no run-state exists.
        """
        tracker = self.tracker
        checkpoint = object_digest(self.runner.observe())
        pending = receipt = None
        if patch is not None:
            pending = PendingPatch(patch, object_digest(asdict(patch)))
            assert tracker.disposition is not None
            receipt = CheckpointPatchReceipt(
                patch.patch_id,
                pending.content_sha256,
                patch.tree_generation,
                patch.evaluator_generation,
                patch.evaluator_name,
                patch.model_bundle_path,
                tracker.model_sha256,
                "shadow-only",
                checkpoint,
                tracker.generation,
                len(patch.rows),
                len(tracker.disposition.applied),
                0.1,
            )
            tracker.patch_bytes[pending.content_sha256] = json.dumps(
                asdict(patch)
            ).encode()
        # Production finalization deliberately admits only its qualified installed
        # package contract. A source-overlay shadow must not impersonate that
        # producer. Record its actual observed writes as unaccepted test events,
        # reusing the origin constructor and full EMA receipt validator. The
        # prediction/suppression/arithmetic policy remains entirely production.
        grouped: dict[tuple[str, str], list[str]] = {}
        for key, write in tracker.writes.items():
            grouped.setdefault(write, []).append(key)
        for (kind, model), keys in grouped.items():
            model = model or tracker.model_sha256
            event = dict(
                kind=kind,
                model_sha256=model,
                producer={
                    "identity": dict(
                        revision="unaccepted-native-shadow-r18",
                        evaluator=model,
                        config_sha256=object_digest(
                            dict(variant=self.variant, opening=self.opening)
                        ),
                    )
                },
                numeric_recipe_sha256=tracker.native_recipe(),
                generation=tracker.generation,
                parent_checkpoint=tracker.parent_checkpoint,
                written=sorted(keys),
                inference_sha256=tracker.inference_sha256,
            )
            if kind == "ema_patch_v1":
                assert receipt is not None and tracker.disposition is not None
                event.update(
                    receipt=asdict(receipt),
                    disposition=tracker.disposition.to_metadata(),
                    blend=tracker.blend_evidence,
                )
            origin = _origin(event)
            if kind == "ema_patch_v1":
                tracker.disposition.validate_receipt(
                    pending, receipt, origin, tracker.blend_evidence
                )
            tracker.evidence[origin.evidence_sha256] = event
            for key in keys:
                tracker.current[key] = origin
        for key in tracker.expected_values:
            tracker.creation.setdefault(key, tracker.generation)
        tracker.parent_checkpoint = checkpoint
        tracker.generation += 1
        tracker.finish_accepted_observations(prune=False)

    def grow(self) -> dict:
        """Execute one actual production Growth iteration and seal its observations."""
        self.runner.grow(1)
        self.seal()
        return self.runner.observe()

    def activate(self, bundle: Path) -> None:
        """Call the production model-only switch and prove stored values unchanged."""
        before = self.runner.observe()
        self.runner.switch_model_evaluator(bundle)
        self.bundle = bundle
        same(before, self.runner.observe())

    def proposal(self, ids: list[int], label: str) -> MorpionReevaluationPatch:
        """Evaluate real physical states under the loaded model and Growth recipe."""
        runtime = self.runner._require_runtime()
        evaluator = runtime.tree_manager.node_evaluator.master_state_value_evaluator
        nodes = runtime._nodes_by_public_id()
        rows = []
        for key in ids:
            node = nodes[str(key)]
            prediction = evaluator.evaluate(node.state).score
            rows.append(
                MorpionReevaluationPatchRow(
                    str(key),
                    (1 / 0.99999999) ** node.tree_depth * prediction,
                    is_exact=False,
                    is_terminal=False,
                    metadata=dict(
                        source="active_model_reevaluation",
                        numeric_policy=GROWTH_NUMERIC_POLICY,
                        tree_depth=node.tree_depth,
                    ),
                )
            )
        return MorpionReevaluationPatch(
            label,
            "synthetic",
            1,
            "synthetic",
            str(self.bundle),
            tuple(rows),
            tree_generation=self.tracker.generation - 1,
            metadata={
                "atomic_reevaluation": {
                    "model": dict(sha256=self.tracker.model_sha256, generation=1)
                }
            },
        )

    def apply(
        self, patch: MorpionReevaluationPatch
    ) -> tuple[list[int], list[float], dict]:
        """Delegate policy and backup, then expose only the actual accepted operands."""
        self.runner.apply_reevaluation_patch(patch)
        tracker = self.tracker
        assert tracker.disposition is not None
        disposition = tracker.disposition.to_metadata()
        ids = [int(key) for key in tracker.disposition.applied]
        scores = [tracker.expected_values[str(key)].score for key in ids]
        self.seal(patch)
        return ids, scores, disposition

    def save(self, directory: Path) -> Path:
        """Persist a settled shadow-only graph and observer; never write run_state."""
        directory.mkdir()
        checkpoint = directory / "graph.json.zst"
        self.runner.save_checkpoint(checkpoint)
        tracker = self.tracker
        omitted = {"allowed_evaluator", "expected_values", "saved"}
        state = {
            f.name: getattr(tracker, f.name)
            for f in fields(tracker)
            if f.name not in omitted
        }
        state["current"] = {
            key: asdict(value) for key, value in tracker.current.items()
        }
        state["patch_bytes"] = {
            key: value.decode() for key, value in tracker.patch_bytes.items()
        }
        for key in ("scope_nodes", "imported_origins"):
            state[key] = sorted(state[key])
        data = dict(
            contract="experimental-chipiron-native-shadow-1",
            variant=self.variant,
            opening=self.opening,
            root=self.root,
            max_nodes=self.max_nodes,
            bundle=str(self.bundle),
            bundle_sha256=artifact_digest(self.bundle),
            graph_sha256=artifact_digest(checkpoint),
            observer=state,
            streams={
                name: dict(state=rng.getstate(), events=rng.events)
                for name, rng in self.runner.streams.items()
            },
        )
        path = directory / "shadow.json"
        path.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
        return path

    @classmethod
    def restore(cls, path: Path) -> Shadow:
        """Cold-decode the existing graph codec and bind the actual observer objects."""
        data = json.loads(path.read_text())
        if data["contract"] != "experimental-chipiron-native-shadow-1":
            message = "Unsupported shadow snapshot"
            raise ValueError(message)
        checkpoint, bundle = path.parent / "graph.json.zst", Path(data["bundle"])
        if (
            artifact_digest(checkpoint) != data["graph_sha256"]
            or artifact_digest(bundle) != data["bundle_sha256"]
        ):
            message = "Shadow snapshot graph/model changed"
            raise ValueError(message)
        result = cls.__new__(cls)
        result.variant, result.opening, result.bundle, result.root = (
            data["variant"],
            data["opening"],
            bundle,
            data["root"],
        )
        result.max_nodes = data["max_nodes"]
        runner = result.runner = ControlledRunner(
            result.variant, result.opening, result.root, result.max_nodes
        )
        runner._last_applied_runtime_config = MorpionBootstrapEffectiveRuntimeConfig(
            result.max_nodes * 10, 0.1
        )
        runner._runtime = runner._load_runtime_from_checkpoint(
            checkpoint, search_args=runner._args.search_args, model_bundle_path=bundle
        )

        def tuples(value: Any) -> Any:
            return tuple(map(tuples, value)) if isinstance(value, list) else value

        for name, row in data["streams"].items():
            runner.streams[name].setstate(tuples(row["state"]))
            runner.streams[name].events = row["events"]
        runner.bind_streams(runner._runtime)
        state = data["observer"]
        state["current"] = {
            key: PredictionOrigin(**value) for key, value in state["current"].items()
        }
        state["patch_bytes"] = {
            key: value.encode() for key, value in state["patch_bytes"].items()
        }
        state["scope_nodes"], state["imported_origins"] = (
            set(state["scope_nodes"]),
            frozenset(state["imported_origins"]),
        )
        state["repeated"] = tuple(state["repeated"])
        tracker = runner._prediction_origins = GrowthPredictionOrigins(**state)
        tracker.attach(runner._runtime)
        runner.apply_effective_runtime_config(runner._last_applied_runtime_config)
        runner._current_evaluator_bundle_path = bundle
        runner.bind_resources()
        return result


@dataclass(frozen=True)
class NativeRecipe:
    """Construction data for an isolated native search without a Python graph."""

    variant: str
    opening: str = "all_children"
    root: dict | None = None
    max_nodes: int = 10000


class NativePeer:
    """Use the existing optional bridge; keep no scientific ledger or EMA policy."""

    def __init__(
        self,
        extension: Path,
        shadow: Shadow | NativeRecipe,
        draws: dict | None,
        bundle: Path,
        native_features: bool = False,
    ) -> None:
        """Bind the actual production model to one isolated native graph."""
        self.transport = Extension(extension)
        self.bundle = bundle
        self.evaluator = load_morpion_evaluator_from_model_bundle(self.bundle)
        self.native_features = native_features
        self.subset = self.feature_subset(self.evaluator)
        self.python_conversion_s = self.python_inference_s = self.python_evaluate_s = (
            0.0
        )
        self.frames: dict[int, dict] = {}
        self.transport.call(
            "new",
            variant=shadow.variant,
            root=shadow.root,
            opening=shadow.opening,
            subset=self.subset,
            refresh_policy="estimated_direct",
            contract=artifact_digest(self.bundle),
            session="experimental-native-shadow",
            max_nodes=shadow.max_nodes,
            max_edges=shadow.max_nodes * 10,
            max_snapshot_bytes=(16 if shadow.max_nodes <= 10000 else 256) * 1024 * 1024,
            max_tokens=self.evaluator.regressor.args.entity_max_tokens,
        )
        self.evaluate()
        self.transport.call("configure", draws=draws)

    def feature_subset(self, evaluator: Any) -> str:
        """Admit only shipped exact schemas, independently of a convenient label."""
        if not self.native_features:
            return "geometry"
        args = evaluator.regressor.args
        if args.model_kind in {"linear", "mlp"}:
            for name in ("handcrafted_41", "handcrafted_20_core"):
                if (
                    args.feature_names
                    == morpion_feature_subset_from_name(name).feature_names
                ):
                    return name
        elif (
            args.model_kind
            in {
                "entity_token_transformer_value_net",
                "relation_biased_entity_token_transformer_value_net",
            }
            and args.legacy_graph_tokens is None
            and args.global_geometry_features == "none"
            and args.edge_token_mode == "drawn_only"
            and args.latent_window_move_features == "none"
            and args.entity_input_feature_dim == 25
            and args.entity_validity_feature_index == 24
        ):
            return (
                "entity25_relations"
                if args.entity_relation_schema is not None
                else "entity25"
            )
        message = "Native input buffers do not support this exact model input schema"
        raise ValueError(message)

    def evaluate(self) -> None:
        """Evaluate original physical frames with Chipiron's unchanged scalar path."""
        request = self.transport.call("request")
        if request is None:
            return
        if self.native_features:
            started = time.perf_counter()
            rows = (
                entity_tensor_rows(
                    request, relational=self.subset == "entity25_relations"
                )
                if self.subset.startswith("entity25")
                else [
                    (row,)
                    for row in torch.frombuffer(
                        request["data"], dtype=torch.float32
                    ).reshape(request["rows"], request["columns"])
                ]
            )
            self.python_conversion_s += time.perf_counter() - started
            started = time.perf_counter()
            with torch.no_grad():
                scores = [
                    float(
                        self.evaluator
                        .regressor(*row)
                        .detach()
                        .cpu()
                        .reshape(-1)[0]
                        .item()
                    )
                    for row in rows
                ]
            self.python_inference_s += time.perf_counter() - started
            self.transport.call(
                "apply",
                token=request["token"],
                nodes=request["nodes"],
                scores=np.asarray(scores, dtype=np.float32),
            )
            return
        started = time.perf_counter()
        geometry = request["geometry"]
        if isinstance(geometry, str):
            geometry = json.loads(geometry)
        scores = []
        for key, row in zip(request["nodes"], geometry, strict=True):
            self.frames.setdefault(key, row)
            state = MorpionState.from_atomheart_state(
                state_from_geometry(row["variant"], row["points"], row["lines"])
            )
            self.python_conversion_s += time.perf_counter() - started
            started = time.perf_counter()
            scores.append(self.evaluator.evaluate(state).score)
            self.python_evaluate_s += time.perf_counter() - started
            started = time.perf_counter()
        self.transport.call(
            "apply",
            token=request["token"],
            nodes=request["nodes"],
            scores=np.asarray(scores, dtype=np.float32),
        )

    def grow(self) -> dict:
        """Advance and satisfy one complete native evaluation window."""
        report = self.transport.call("advance")
        self.evaluate()
        return report

    def activate(self, bundle: Path) -> None:
        """Bind future predictions only; old direct/tree values stay untouched."""
        evaluator = load_morpion_evaluator_from_model_bundle(bundle)
        if self.feature_subset(evaluator) != self.subset:
            message = "Model activation changes the bound input schema"
            raise ValueError(message)
        self.transport.call("replace", contract=artifact_digest(bundle))
        self.bundle = bundle
        self.evaluator = evaluator

    def patch(self, ids: list[int], values: list[float]) -> None:
        """Apply accepted binary64 operands without another scaling or EMA step."""
        population = self.transport.call("eligible")
        generation = self.transport.call("metrics")["generation"]
        self.transport.call(
            "patch",
            epoch=population["epoch"],
            generation=generation,
            nodes=ids,
            scores=np.asarray(values, dtype=np.float64),
        )

    def observe(self) -> dict:
        """Return untimed native conformance evidence."""
        result = self.transport.call("observe")
        result["edges"].sort()
        return result


def compare_case(
    directory: Path,
    extension: Path,
    *,
    variant: str,
    kind: str,
    opening: str,
    root: dict | None = None,
    native_features: bool = False,
) -> dict:
    """Exercise actual Growth, model-only activation, EMA and cold continuation."""
    directory.mkdir()
    bundles = synthetic_bundles(directory / "models", kind)
    shadow = Shadow(variant, opening, bundles[0], root)
    initial = shadow.runner.observe()
    initial_steps = (
        3 if kind == "linear" and variant == "5T" and opening == "all_children" else 2
    )
    graphs = [shadow.grow() for _ in range(initial_steps)]
    shadow.activate(bundles[1])
    before_patch = shadow.runner.observe()
    ids = [node.id for node in shadow.runner.nodes()][:32]
    if initial_steps == 3:
        ids = [node.id for node in shadow.runner.nodes()]
    ids.extend(
        node.id
        for node in shadow.runner.nodes()
        if node.parent_count() > 1 and node.id not in ids
    )
    patch = shadow.proposal(ids, "first-observation")
    accepted, scores, disposition = shadow.apply(patch)
    patched = shadow.runner.observe()
    changed = [
        key
        for key, score in zip(accepted, scores, strict=True)
        if before_patch["nodes"][key]["direct"][0] != score
    ]
    assert changed, "The demonstration must contain genuine nonzero EMA"
    for key, score in zip(accepted, scores, strict=True):
        old = before_patch["nodes"][key]["direct"][0]
        predicted = next(
            row.direct_value for row in patch.rows if row.node_id == str(key)
        )
        assert score == 0.9 * old + 0.1 * predicted
    stale = copy.deepcopy(patch)
    stale.metadata["atomic_reevaluation"]["model"]["sha256"] = "0" * 64
    try:
        shadow.apply(stale)
    except ValueError:
        pass
    else:
        message = "Stale model was accepted"
        raise AssertionError(message)
    same(patched, shadow.runner.observe())
    repeated_ids, _, repeated = shadow.apply(
        shadow.proposal(ids, "repeated-observation")
    )
    assert not repeated_ids and repeated.get("repeated")
    same(patched, shadow.runner.observe())
    checkpoint = shadow.save(directory / "cold")
    cold = Shadow.restore(checkpoint)
    same(patched, cold.runner.observe())
    for name in shadow.runner.streams:
        assert (
            shadow.runner.streams[name].getstate()
            == cold.runner.streams[name].getstate()
        ), name
    for warm_node, cold_node in zip(
        shadow.runner.nodes(), cold.runner.nodes(), strict=True
    ):
        assert warm_node.state == cold_node.state, warm_node.id
    continuation = []
    for _ in range(2):
        expected = shadow.grow()
        actual = cold.grow()
        for name in shadow.runner.streams:
            same(shadow.runner.streams[name].events, cold.runner.streams[name].events)
        same(expected, actual)
        continuation.append(expected)
    tape = {name: rng.events for name, rng in shadow.runner.streams.items()}
    same(tape, {name: rng.events for name, rng in cold.runner.streams.items()})
    peer = NativePeer(
        extension, shadow, tape, bundles[0], native_features=native_features
    )
    try:
        same(initial, peer.observe())
        reports = []
        for expected in graphs:
            reports.append(peer.grow())
            same(expected, peer.observe())
        peer.activate(bundles[1])
        same(before_patch, peer.observe())
        peer.patch(accepted, scores)
        same(patched, peer.observe())
        snapshot = peer.transport.call("snapshot")
        old_epoch = peer.transport.call("eligible")["epoch"]
        for expected in continuation:
            peer.grow()
            same(expected, peer.observe())
        peer.transport.call(
            "restore",
            bytes=snapshot,
            contract=artifact_digest(bundles[1]),
            session="experimental-native-shadow-restored",
        )
        same(patched, peer.observe())
        try:
            peer.transport.call(
                "patch",
                epoch=old_epoch,
                generation=peer.transport.call("metrics")["generation"],
                nodes=accepted,
                scores=np.asarray(scores, dtype=np.float64),
            )
        except ValueError:
            pass
        else:
            message = "Pre-restore handles were accepted"
            raise AssertionError(message)
        for expected in continuation:
            peer.grow()
            same(expected, peer.observe())
        for node in shadow.runner.nodes():
            if node.id in peer.frames:
                row = peer.frames[node.id]
                board = node.state.to_atomheart_state()
                same(sorted(map(list, board.points)), sorted(row["points"]))
                same(sorted(map(list, board.played_moves)), sorted(row["lines"]))
        result = dict(
            variant=variant,
            model=kind,
            opening=opening,
            controlled_order="canonical-parent-representatives-v1",
            randomness="shared typed tapes; not equivalent independent seeds",
            nodes=len(continuation[-1]["nodes"]),
            edges=len(continuation[-1]["edges"]),
            applied=len(accepted),
            changed=len(changed),
            decreased=sum(
                scores[i] < before_patch["nodes"][key]["direct"][0]
                for i, key in enumerate(accepted)
            ),
            repeated=len(repeated["repeated"]),
            protected=len(disposition["protected"]),
            multiple_parent_nodes=sum(
                len(node["parents"]) > 1 for node in patched["nodes"]
            ),
            shared_updates=sum(
                len(patched["nodes"][key]["parents"]) > 1 for key in accepted
            ),
            growth_reports=reports,
            cold_subsequent_expansions=2,
            synthetic_only=True,
            publication=False,
            native_features=native_features,
        )
        if kind in {"linear", "mlp41"}:
            assert result["decreased"] > 0
        if initial_steps == 3:
            assert result["shared_updates"] > 0
        return result
    finally:
        peer.transport.close()
        shadow.runner.discard_uncommitted_runtime()
        cold.runner.discard_uncommitted_runtime()


def compare_exact(directory: Path, extension: Path, variant: str) -> dict:
    """Refresh an estimated direct slot beneath a complete terminal-backed proof."""
    directory.mkdir()
    bundles = synthetic_bundles(directory / "models", "linear")
    root = dict(points=[[0, 0], [1, 0], [2, 0], [3, 0]], lines=[])
    shadow = Shadow(variant, "all_children", bundles[0], root)
    initial = shadow.runner.observe()
    proved = shadow.grow()
    assert proved["nodes"][0]["tree"][1] == "forced"
    tape = {name: rng.events for name, rng in shadow.runner.streams.items()}
    peer = NativePeer(extension, shadow, tape, bundles[0])
    try:
        same(initial, peer.observe())
        peer.grow()
        same(proved, peer.observe())
        shadow.activate(bundles[1])
        peer.activate(bundles[1])
        ids = [node.id for node in shadow.runner.nodes()]
        accepted, scores, disposition = shadow.apply(
            shadow.proposal(ids, "proof-refresh")
        )
        assert accepted == [0] and disposition["protected"]
        peer.patch(accepted, scores)
        expected = shadow.runner.observe()
        same(expected, peer.observe())
        assert expected["nodes"][0]["tree"] == proved["nodes"][0]["tree"]
        assert expected["nodes"][0]["effective"] == proved["nodes"][0]["effective"]
        assert expected["nodes"][0]["direct"] != proved["nodes"][0]["direct"]
        return dict(
            protected=len(disposition["protected"]),
            refreshed_complete_exact_direct=True,
        )
    finally:
        peer.transport.close()
        shadow.runner.discard_uncommitted_runtime()
