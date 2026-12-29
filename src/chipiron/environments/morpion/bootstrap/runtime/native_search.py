"""Optional native Morpion ownership with ordinary Python model inference.

One peer owns one Rust graph. This module loads only an explicitly supplied
bridge; ordinary Python runners do not require Rust. Scientific observation,
EMA, acceptance and durability remain in their existing application owners.
"""

import importlib.util
import json
import struct
import sys
import time
import uuid
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    DirectObservation,
)
from chipiron.environments.morpion.players.evaluators.morpion_state_evaluator import (
    _terminal_over_event,
)
from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
    load_morpion_evaluator_from_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_schema import (
    morpion_feature_subset_from_name,
)
from chipiron.environments.morpion.types import MorpionState

from .observations import state_from_geometry

if TYPE_CHECKING:
    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        MorpionRegressorMasterEvaluator,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressor,
    )


class Extension:
    """Load an explicitly selected optional bridge and own its native graph."""

    def __init__(self, path: str | Path) -> None:
        """Load an existing shared library without installation or discovery."""
        path = Path(path).resolve()
        digest = artifact_digest(path)
        name = "anemone_native_consumer"
        module: Any = sys.modules.get(name)
        if module is not None:
            require(
                Path(module.__file__).resolve() == path
                and getattr(module, "_chipiron_binary_sha256", None) == digest,
                "A different native bridge is already loaded in this process.",
            )
        else:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                message = "Cannot load the explicit Anemone native bridge"
                raise ImportError(message)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module._chipiron_binary_sha256 = digest
            sys.modules[name] = module
        self.module: Any = module
        self.search: Any = None
        self.boundary_s = 0.0

    def call(self, op: str, **args: Any) -> Any:
        """Dispatch the bridge's existing operations, preserving buffers and tapes."""
        started = time.perf_counter()
        if op == "new":
            self.search = self.module.MorpionSearch(json.dumps(args))
            result = None
        elif op == "configure":
            result = self.search.configure(json.dumps(args["draws"]))
        else:
            result = getattr(self.search, op)(**args)
            if op in {"advance", "eligible", "observe", "metrics", "recommendation"}:
                result = json.loads(result)
        if op in {"request", "apply", "advance", "replace", "refresh"}:
            self.boundary_s += time.perf_counter() - started
        return result

    def close(self) -> None:
        """Release the owned graph; detached feature buffers retain their lifetime."""
        self.search = None


def entity_tensor_rows(
    request: dict[str, Any], *, relational: bool
) -> list[tuple[torch.Tensor, ...]]:
    """Decode the owned default entity25 wire layout for existing Python models."""

    def view(data: Any, dtype: torch.dtype, width: int) -> torch.Tensor:
        if isinstance(data, bytearray):
            return (
                torch.frombuffer(data, dtype=dtype)
                if data
                else torch.empty(0, dtype=dtype)
            ).reshape(-1, width)
        return torch.tensor(data, dtype=dtype).reshape(-1, width)

    entities = view(request["data"], torch.float32, 25)
    relations = view(request["relations"], torch.long, 3)
    offsets, roffsets = request["entity_offsets"], request["relation_offsets"]
    malformed_offsets = (
        (len(offsets), len(roffsets)) != (request["rows"] + 1, request["rows"] + 1)
        or (offsets[0], roffsets[0]) != (0, 0)
        or (offsets[-1], roffsets[-1]) != (len(entities), len(relations))
    )
    if (
        malformed_offsets
        or any(a >= b for a, b in pairwise(offsets))
        or any(a > b for a, b in pairwise(roffsets))
    ):
        message = "malformed native row offsets"
        raise ValueError(message)
    return [
        (entities[a:b], relations[roffsets[i] : roffsets[i + 1]])
        if relational
        else (entities[a:b],)
        for i, (a, b) in enumerate(pairwise(offsets))
    ]


@dataclass(frozen=True)
class NativeRecipe:
    """Construction inputs for one native graph, independent of application policy."""

    variant: str
    opening: str = "all_children"
    root: dict[str, Any] | None = None
    max_nodes: int = 10000


class NativePeer:
    """Use the existing optional bridge; keep no scientific ledger or EMA policy."""

    def __init__(
        self,
        extension: Path,
        shadow: Any,
        draws: dict[str, Any] | None,
        bundle: Path,
        native_features: bool = False,
        *,
        session: str | None = None,
        seed: int | None = None,
        geometry_fallback: bool = False,
    ) -> None:
        """Bind the actual production model to one isolated native graph."""
        require(draws is None or seed is None, "Supply either typed tapes or a seed.")
        self.geometry_fallback = geometry_fallback
        self._bind(extension, bundle, native_features)
        self.transport.call(
            "new",
            variant=shadow.variant,
            root=shadow.root,
            opening=shadow.opening,
            subset=self.subset,
            refresh_policy="estimated_direct",
            contract=artifact_digest(self.bundle),
            session=session if session is not None else uuid.uuid4().hex,
            max_nodes=shadow.max_nodes,
            max_edges=shadow.max_nodes * 10,
            max_snapshot_bytes=(16 if shadow.max_nodes <= 10000 else 256) * 1024 * 1024,
            # Pylint cannot narrow the evaluator's intentionally opaque Torch field.
            max_tokens=cast(  # pylint: disable=no-member
                "MorpionRegressor", self.evaluator.regressor
            ).args.entity_max_tokens,
        )
        self.evaluate()
        self.transport.call(
            "configure", draws={"seed": seed} if seed is not None else draws
        )

    def _bind(self, extension: Path, bundle: Path, native_features: bool) -> None:
        """Bind Python inference resources without constructing a graph."""
        self.transport = Extension(extension)
        self.bundle = bundle
        self.evaluator = cast(
            "MorpionRegressorMasterEvaluator",
            load_morpion_evaluator_from_model_bundle(self.bundle),
        )
        self.native_features = native_features
        self.subset = self.feature_subset(self.evaluator)
        self.python_conversion_s = self.python_inference_s = self.python_evaluate_s = (
            0.0
        )
        self.frames: dict[int, dict[str, Any]] = {}

    @classmethod
    def from_snapshot(
        cls,
        extension: Path,
        snapshot: bytes,
        bundle: Path,
        native_features: bool = False,
        *,
        session: str | None = None,
        geometry_fallback: bool = False,
    ) -> NativePeer:
        """Restore one graph under the actual model contract and a fresh epoch.

        The application authenticates snapshot bytes and recipe before calling.
        This owner grants no observation, publication or recovery authority.
        """
        result = cls.__new__(cls)
        result.geometry_fallback = geometry_fallback
        result._bind(extension, bundle, native_features)
        result.transport.search = result.transport.module.MorpionSearch.from_snapshot(
            snapshot,
            artifact_digest(bundle),
            session if session is not None else uuid.uuid4().hex,
        )
        return result

    def current_evaluator(self) -> Any:
        """Expose the actual bound evaluator to application inference authentication."""
        return self.evaluator

    def direct_observations(self) -> tuple[dict[str, DirectObservation], str]:
        """Read complete direct receipts, without states, edges or Python nodes."""
        engine = self.transport.search
        fence = json.loads(engine.source())
        observed = {}
        layout = struct.Struct("<IIdBBQ")
        certainties = (None, Certainty.ESTIMATE, Certainty.FORCED, Certainty.TERMINAL)
        for start in range(0, fence["nodes"], 4096):
            data = engine.direct_page(fence["epoch"], fence["revision"], start, 4096)
            require(
                len(data) == min(4096, fence["nodes"] - start) * layout.size,
                "Incomplete native direct page.",
            )
            for index, row in enumerate(layout.iter_unpack(data), start):
                node_id, depth, score, certainty, terminal, revision = row
                require(
                    node_id == index and certainty < len(certainties) and terminal <= 1,
                    "Malformed native direct receipt.",
                )
                quality = certainties[certainty]
                value = (
                    None
                    if quality is None
                    else Value(
                        score,
                        quality,
                        over_event=None
                        if quality == Certainty.ESTIMATE
                        else _terminal_over_event(),
                    )
                )
                key = str(node_id)
                observed[key] = DirectObservation(
                    key,
                    depth,
                    value,
                    bool(terminal),
                    revision,
                )
        require(
            len(observed) == fence["nodes"] and json.loads(engine.source()) == fence,
            "Native direct inventory changed during audit.",
        )
        return observed, fence["epoch"]

    def feature_subset(self, evaluator: MorpionRegressorMasterEvaluator) -> str:
        """Admit only shipped exact schemas, independently of a convenient label."""
        if not self.native_features:
            return "geometry"
        args = cast("MorpionRegressor", evaluator.regressor).args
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
            and (
                args.global_geometry_features,
                args.edge_token_mode,
                args.latent_window_move_features,
                args.entity_input_feature_dim,
                args.entity_validity_feature_index,
            )
            == ("none", "drawn_only", "none", 25, 24)
        ):
            return (
                "entity25_relations"
                if args.entity_relation_schema is not None
                else "entity25"
            )
        if self.geometry_fallback:
            return "geometry"
        message = "Native input buffers do not support this exact model input schema"
        raise ValueError(message)

    def evaluate(self) -> None:
        """Evaluate original physical frames with Chipiron's unchanged scalar path."""
        request = self.transport.call("request")
        if request is None:
            return
        if self.native_features and self.subset != "geometry":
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
            regressor = cast("MorpionRegressor", self.evaluator.regressor)
            with torch.no_grad():
                scores = [
                    float(regressor(*row).detach().cpu().reshape(-1)[0].item())  # pylint: disable=not-callable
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

    def grow(self, **limits: Any) -> dict[str, Any]:
        """Advance with original resource checks, then evaluate the admitted prefix."""
        report = self.transport.call("advance", **limits)
        self.evaluate()
        return cast("dict[str, Any]", report)

    def activate(self, bundle: Path, *, change_inputs: bool = False) -> None:
        """Bind future predictions only; old direct/tree values stay untouched."""
        evaluator = cast(
            "MorpionRegressorMasterEvaluator",
            load_morpion_evaluator_from_model_bundle(bundle),
        )
        subset = self.feature_subset(evaluator)
        if subset != self.subset and not change_inputs:
            message = "Model activation changes the bound input schema"
            raise ValueError(message)
        if change_inputs:
            self.transport.call(
                "replace_inputs",
                contract=artifact_digest(bundle),
                subset=subset,
                # Same typed bundle boundary as initial construction.
                max_tokens=cast(  # pylint: disable=no-member
                    "MorpionRegressor", evaluator.regressor
                ).args.entity_max_tokens,
            )
        else:
            self.transport.call("replace", contract=artifact_digest(bundle))
        self.subset = subset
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

    def observe(self) -> dict[str, Any]:
        """Return untimed native conformance evidence."""
        result = self.transport.call("observe")
        result["edges"].sort()
        return cast("dict[str, Any]", result)
