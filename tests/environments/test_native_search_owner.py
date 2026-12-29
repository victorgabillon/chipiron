"""Native ownership uses Python models and unchanged bridge numerical contracts."""

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from chipiron.environments.morpion.bootstrap.runtime import native_search as owner

if TYPE_CHECKING:
    import torch


@pytest.mark.parametrize(
    "damage", [None, "truncated", "id", "certainty", "terminal", "fence"]
)
def test_direct_receipts_use_bounded_buffers_and_preserve_evidence(
    damage: str | None,
) -> None:
    """No tree slots or JSON rows are needed for a complete direct audit."""
    from valanga.evaluations import Certainty

    rows = [(0, 0, 1.25, 1, 0, 2), (1, 1, 4.0, 3, 1, 0), (2, 1, 0.0, 0, 0, 0)]
    if damage in {"id", "certainty", "terminal"}:
        row = list(rows[0])
        row[{"id": 0, "certainty": 3, "terminal": 4}[damage]] = 9
        rows[0] = tuple(row)
    data = b"".join(struct.pack("<IIdBBQ", *row) for row in rows)
    if damage == "truncated":
        data = data[:-1]
    calls = []
    fence = {"epoch": "fresh:1", "revision": 9, "nodes": 3}

    def page(*args: Any) -> bytes:
        calls.append(args)
        if damage == "fence":
            fence["revision"] = 10
        return data

    peer = owner.NativePeer.__new__(owner.NativePeer)
    peer.transport = SimpleNamespace(
        search=SimpleNamespace(
            source=lambda: json.dumps(fence),
            direct_page=page,
        )
    )
    if damage is not None:
        with pytest.raises(ValueError, match=r"native|Native"):
            peer.direct_observations()
        return
    observed, epoch = peer.direct_observations()
    assert epoch == "fresh:1" and tuple(observed) == ("0", "1", "2")
    assert calls == [("fresh:1", 9, 0, 4096)]
    assert observed["0"].revision == 2
    assert observed["0"].direct_value is not None
    assert observed["1"].direct_value is not None
    assert observed["0"].direct_value.score == 1.25
    assert observed["0"].direct_value.certainty == Certainty.ESTIMATE
    assert observed["1"].terminal and observed["1"].revision == 0
    assert observed["1"].direct_value.certainty == Certainty.TERMINAL
    assert observed["1"].direct_value.over_event is not None
    assert observed["2"].direct_value is None


class Transport:
    """Record coarse calls without requiring an installed optional extension."""

    def __init__(self, request: dict | None) -> None:
        """Supply one initial request; keep restoration separate from creation."""
        self.request = request
        self.calls: list[tuple[str, dict]] = []
        self.search: Any = None
        self.restored: tuple | None = None
        self.module = SimpleNamespace(
            MorpionSearch=SimpleNamespace(from_snapshot=self.restore)
        )

    def restore(self, *args: Any) -> object:
        """Capture the complete cold binding, without a temporary graph."""
        self.restored = args
        return object()

    def call(self, operation: str, **args: Any) -> Any:
        """Expose only the existing calls exercised by the Python owner."""
        self.calls.append((operation, args))
        if operation == "request":
            request, self.request = self.request, None
            return request
        if operation == "eligible":
            return {"epoch": "fresh:1", "nodes": [0, 1]}
        if operation == "metrics":
            return {"generation": 3}
        return None


class Regressor:
    """Expose scalar evaluation order with an ordinary tensor result."""

    def __init__(self) -> None:
        """Use exactly a supported handcrafted schema."""
        self.args = SimpleNamespace(
            model_kind="linear",
            feature_names=owner.morpion_feature_subset_from_name(
                "handcrafted_41"
            ).feature_names,
            entity_max_tokens=1536,
        )
        self.shapes: list[tuple[int, ...]] = []

    def __call__(self, row: torch.Tensor) -> torch.Tensor:
        """Do not batch or change the first feature's floating-point value."""
        self.shapes.append(tuple(row.shape))
        return row[:1]


def bind(
    monkeypatch: pytest.MonkeyPatch, request: dict | None = None
) -> tuple[Transport, SimpleNamespace]:
    """Replace only I/O dependencies; run the actual owner implementation."""
    transport = Transport(request)
    evaluator = SimpleNamespace(regressor=Regressor())
    monkeypatch.setattr(owner, "Extension", lambda _path: transport)
    monkeypatch.setattr(
        owner, "load_morpion_evaluator_from_model_bundle", lambda _path: evaluator
    )
    monkeypatch.setattr(owner, "artifact_digest", lambda path: f"hash:{path.name}")
    return transport, evaluator


def test_scalar_request_order_and_binary64_patch_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Births remain scalar float32; accepted patch operands remain binary64."""
    features = np.zeros((2, 41), dtype=np.float32)
    features[:, 0] = [7.25, -3.5]
    transport, evaluator = bind(
        monkeypatch,
        {
            "token": "window:1",
            "nodes": [9, 2],
            "rows": 2,
            "columns": 41,
            "data": bytearray(features.tobytes()),
        },
    )
    draws = {
        "selection": [{"kind": "unit", "value": 0.125}],
        "allocation": [{"kind": "below", "bound": 5, "value": 3}],
        "continuation": [],
    }
    peer = owner.NativePeer(
        Path("bridge.so"), owner.NativeRecipe("5D"), draws, Path("model"), True
    )
    assert [op for op, _ in transport.calls] == ["new", "request", "apply", "configure"]
    assert evaluator.regressor.shapes == [(41,), (41,)]
    applied = transport.calls[2][1]
    assert applied["token"] == "window:1" and applied["nodes"] == [9, 2]
    assert applied["scores"].dtype == np.float32
    assert applied["scores"].tolist() == [7.25, -3.5]
    assert transport.calls[3][1]["draws"] is draws
    operand = 1.0 + 2.0**-40
    peer.patch([2], [operand])
    operation, patch = transport.calls[-1]
    assert operation == "patch" and patch["epoch"] == "fresh:1"
    assert patch["generation"] == 3 and patch["nodes"] == [2]
    assert patch["scores"].dtype == np.float64
    assert patch["scores"][0] == operand != float(np.float32(operand))


def test_schema_change_refused_before_model_or_graph_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different native input layout cannot be activated on an existing owner."""
    transport, evaluator = bind(monkeypatch)
    peer = owner.NativePeer(
        Path("bridge.so"), owner.NativeRecipe("5T"), None, Path("model"), True
    )
    changed = SimpleNamespace(regressor=Regressor())
    changed.regressor.args.feature_names = owner.morpion_feature_subset_from_name(
        "handcrafted_20_core"
    ).feature_names
    monkeypatch.setattr(
        owner, "load_morpion_evaluator_from_model_bundle", lambda _path: changed
    )
    calls = len(transport.calls)
    with pytest.raises(ValueError, match="bound input schema"):
        peer.activate(Path("changed"))
    assert len(transport.calls) == calls
    assert peer.evaluator is evaluator and peer.bundle == Path("model")


def test_cold_owner_binds_snapshot_without_fresh_search_or_reconfiguration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restore preserves native tape state and binds the actual model contract."""
    transport, evaluator = bind(monkeypatch)
    peer = owner.NativePeer.from_snapshot(
        Path("bridge.so"), b"snapshot", Path("model"), True, session="cold:2"
    )
    assert transport.restored == (b"snapshot", "hash:model", "cold:2")
    assert not transport.calls
    assert peer.transport.search is not None and peer.evaluator is evaluator
    assert peer.subset == "handcrafted_41" and peer.frames == {}


def test_entity_buffers_preserve_views_order_and_empty_relations() -> None:
    """The native entity25 layout reuses owned buffers without padding or batching."""
    data = bytearray(np.arange(75, dtype=np.float32).tobytes())
    request = {
        "data": data,
        "relations": bytearray(np.array([0, 1, 2], dtype=np.int64).tobytes()),
        "rows": 2,
        "entity_offsets": [0, 1, 3],
        "relation_offsets": [0, 0, 1],
    }
    rows = owner.entity_tensor_rows(request, relational=True)
    assert [tuple(row[0].shape) for row in rows] == [(1, 25), (2, 25)]
    assert rows[0][1].shape == (0, 3)
    assert rows[1][1].tolist() == [[0, 1, 2]]
    np.frombuffer(data, dtype=np.float32)[25] = 123.0
    assert rows[1][0][0, 0].item() == 123.0
    assert len(owner.entity_tensor_rows(request, relational=False)[0]) == 1
    with pytest.raises(ValueError, match="malformed native row offsets"):
        owner.entity_tensor_rows(
            {**request, "entity_offsets": [0, 0, 3]}, relational=True
        )


def test_extension_preserves_typed_tape_and_owned_buffers() -> None:
    """Only JSON control operations are serialized; binary operands pass through."""
    configured: list[dict] = []
    applied: list[dict] = []
    transport = owner.Extension.__new__(owner.Extension)
    transport.boundary_s = 0.0
    transport.search = SimpleNamespace(
        configure=lambda raw: configured.append(json.loads(raw)),
        apply=lambda **args: applied.append(args),
        metrics=lambda: '{"generation": 4}',
    )
    draws = {"selection": [{"kind": "below", "bound": 7, "value": 4}]}
    transport.call("configure", draws=draws)
    scores = np.asarray([1.0 + 2.0**-40], dtype=np.float64)
    transport.call("apply", token="request", nodes=[1], scores=scores)
    assert configured == [draws] and applied[0]["scores"] is scores
    assert transport.call("metrics") == {"generation": 4}
    transport.close()
    assert transport.search is None


def test_explicit_native_seed_keeps_tapes_unambiguous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary seeded runs pass their actual seed; taped replay never mixes streams."""
    transport, _ = bind(monkeypatch)
    owner.NativePeer(
        Path("bridge.so"),
        owner.NativeRecipe("5T"),
        None,
        Path("model"),
        True,
        seed=917,
    )
    assert transport.calls[-1] == ("configure", {"draws": {"seed": 917}})
    calls = len(transport.calls)
    with pytest.raises(ValueError, match="either typed tapes or a seed"):
        owner.NativePeer(
            Path("bridge.so"),
            owner.NativeRecipe("5T"),
            {},
            Path("model"),
            True,
            seed=917,
        )
    assert len(transport.calls) == calls


@pytest.mark.parametrize("unsupported", ["selective", "eviction", "untracked"])
def test_ordinary_runner_refuses_unsupported_profiles_before_bridge_loading(
    unsupported: str,
) -> None:
    """Unsupported scientific configurations cannot start a hidden partial runner."""
    from dataclasses import replace

    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunnerArgs,
    )

    args = AnemoneMorpionSearchRunnerArgs(
        prediction_origin_tracking=True, runtime_checkpoint_format="native-v1"
    )
    recipe = owner.NativeRecipe("5T")
    if unsupported == "selective":
        recipe = replace(recipe, opening="selective_natural")
    elif unsupported == "eviction":
        args = replace(args, growth_state_eviction_policy="cold")
    else:
        args = replace(args, prediction_origin_tracking=False)
    with pytest.raises(ValueError, match="Native runner"):
        NativeMorpionSearchRunner(
            args, extension=Path("must-not-be-loaded.so"), recipe=recipe
        )


def test_cold_restore_preserves_recorded_seed_without_reconfiguration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The saved native RNG state, not a new constructor's default seed, continues."""
    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunnerArgs,
    )

    extension, bundle = tmp_path / "bridge.so", tmp_path / "model"
    extension.write_bytes(b"explicit-bridge")
    bundle.write_bytes(b"actual-model")
    runner = NativeMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            prediction_origin_tracking=True,
            runtime_checkpoint_format="native-v1",
            random_seed=0,
        ),
        extension=extension,
        recipe=owner.NativeRecipe("5T"),
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    recorded = {**runner._checkpoint_identity(bundle), "seed": 4}
    (checkpoint / "owner.json").write_text(json.dumps(recorded))
    (checkpoint / "graph.native").write_bytes(b"graph-with-rng-state")
    restored = object()
    calls: list[tuple] = []

    def restore(*args: Any, **kwargs: Any) -> object:
        calls.append((args, kwargs))
        return restored

    monkeypatch.setattr(owner.NativePeer, "from_snapshot", restore)
    assert runner._restore_owner(checkpoint, bundle) is restored
    assert calls == [
        (
            (extension, b"graph-with-rng-state", bundle),
            {"native_features": True, "geometry_fallback": True},
        )
    ]
    assert runner._checkpoint_identity(bundle)["seed"] == 4
    (checkpoint / "owner.json").write_text(json.dumps({**recorded, "seed": True}))
    with pytest.raises(ValueError, match="RNG profile"):
        runner._restore_owner(checkpoint, bundle)
    assert len(calls) == 1


def test_model_input_rebinding_preserves_graph_and_existing_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Change candidate input layout through one binding, with no graph reconstruction."""
    transport, _ = bind(monkeypatch)
    peer = owner.NativePeer(
        Path("bridge.so"), owner.NativeRecipe("5T"), None, Path("model"), True
    )
    peer.frames[7] = {"physical": "first-discovery"}
    changed = SimpleNamespace(regressor=Regressor())
    changed.regressor.args.feature_names = owner.morpion_feature_subset_from_name(
        "handcrafted_20_core"
    ).feature_names
    monkeypatch.setattr(
        owner, "load_morpion_evaluator_from_model_bundle", lambda _path: changed
    )
    peer.activate(Path("changed"), change_inputs=True)
    assert transport.calls[-1] == (
        "replace_inputs",
        {
            "contract": "hash:changed",
            "subset": "handcrafted_20_core",
            "max_tokens": 1536,
        },
    )
    assert peer.evaluator is changed and peer.subset == "handcrafted_20_core"
    assert peer.frames == {7: {"physical": "first-discovery"}}
    assert sum(op == "new" for op, _args in transport.calls) == 1
    assert not any(op == "refresh" for op, _args in transport.calls)


def test_terminal_certificate_checks_actual_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal flag is insufficient; legal actions determine the physical fact."""
    from atomheart.games.morpion.state import initial_state

    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )

    row = {
        "id": 0,
        "terminal": True,
        "direct": {"score": 0.0, "certainty": "terminal"},
        "tree": None,
        "effective": {"score": 0.0, "certainty": "terminal"},
        "effective_source": "direct",
        "physical_state": {"variant": "5T", "points": [], "lines": []},
    }
    runner = NativeMorpionSearchRunner.__new__(NativeMorpionSearchRunner)
    from chipiron.environments.morpion.bootstrap.runtime.observations import values

    receipt = owner.DirectObservation("0", 0, values(row).direct_value, True, 0)
    search = SimpleNamespace(
        source=lambda: json.dumps({"epoch": "certificate:1", "revision": 1}),
        observation_nodes=lambda *_a, **_k: json.dumps({"nodes": [row]}),
    )
    monkeypatch.setattr(
        runner,
        "_runtime",
        SimpleNamespace(
            direct_observations=lambda: ({"0": receipt}, "certificate:1"),
            transport=SimpleNamespace(search=search),
        ),
        raising=False,
    )
    runner.validate_model_refresh_certificates()
    row["physical_state"]["points"] = [list(point) for point in initial_state().points]
    with pytest.raises(ValueError, match="Terminal certificate"):
        runner.validate_model_refresh_certificates()


def test_native_cut_rejects_boolean_revision_tokens(tmp_path: Path) -> None:
    """Authenticate the actual restore endpoint with terminal-only native inventory."""
    from copy import deepcopy

    from valanga.evaluations import Certainty, Value

    from chipiron.environments.morpion.bootstrap import live_prediction_origins
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        DirectObservation,
        GrowthPredictionOrigins,
    )

    model, checkpoint = tmp_path / "model", tmp_path / "graph.native"
    model.write_bytes(b"actual-model")
    checkpoint.write_bytes(b"actual-native-checkpoint")
    model_sha = artifact_digest(model)
    row = DirectObservation("0", 0, Value(0, Certainty.TERMINAL), True, 0)
    epoch = ["original"]
    runtime = SimpleNamespace(direct_observations=lambda: ({"0": row}, epoch[0]))
    tracker = GrowthPredictionOrigins(generation=1, model_sha256=model_sha)
    tracker.bind_direct_observations({"0": row}, epoch=epoch[0])
    tracker.creation = {"0": 1}
    tracker.generation = 2
    tracker.parent_checkpoint = artifact_digest(checkpoint)
    tracker.finish_accepted_observations()
    tracker.checkpoint(runtime, checkpoint)
    payload = live_prediction_origins.bind_checkpoint(tracker, runtime, checkpoint)
    epoch[0] = "restored"
    options = dict(
        expected_generation=2,
        expected_model_sha256=model_sha,
        expected_inference_sha256=None,
        expected_creation=tracker.creation,
        source_bindings={},
        model_pins={model_sha: model},
        inherited=tracker,
    )
    restored = live_prediction_origins.restore_checkpoint(
        payload, checkpoint, runtime, **options
    )
    assert restored.direct_epoch == "restored" and restored.direct_revisions == {"0": 0}
    damaged = deepcopy(payload)
    damaged["direct_revisions"]["0"] = False
    with pytest.raises(ValueError):
        live_prediction_origins.restore_checkpoint(
            damaged, checkpoint, runtime, **options
        )
