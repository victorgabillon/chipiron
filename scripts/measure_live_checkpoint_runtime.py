"""Owner-run fixed-work checkpoint-cadence comparison on the same live code.

Both arms build independent legal native seeds before timing, enroll four real
roles and execute the existing learning/EMA/activation fixture trace. This is
neither a legacy-versus-live speedup claim nor a scientific qualification.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "accepted_growth_probe", SOURCE / "scripts/measure_accepted_growth_runtime.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_PROBE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PROBE)
MODES = ("cut_each_interaction", "one_final_cut")
TRACE = [
    "growth",
    "dataset",
    "training",
    "comparison",
    "reevaluation",
    "ema_drain",
    "activation",
]


def observe_science(
    runtime: tuple[Any, ...], history: dict[str, Any], *, cut: bool = False
) -> None:
    """Retain proof bodies before ordinary pruning; only completed cuts add anchors."""
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )

    _, paths, _, _, owner, _ = runtime
    tracker = owner.runner.prediction_origins()
    assert tracker is not None
    for sha, event in tracker.evidence.items():
        if sha not in history["events"]:
            history["events"][sha] = json.loads(json.dumps(event))
    for sha, body in tracker.patch_bytes.items():
        assert hashlib.sha256(body).hexdigest() == sha
        assert history["patches"].get(sha, body) == body
        history["patches"][sha] = body
    if cut:
        saved = load_bootstrap_run_state(paths.run_state_path)
        assert saved.latest_runtime_checkpoint_path is not None
        # LiveWorker returned only after full publication verification and
        # accept_checkpoint_binding. Rehash each distinct anchor once in the
        # excluded oracle, rather than adding a second save-sized timed read.
        assert tracker.parent_checkpoint is not None
        history["anchors"].setdefault(
            tracker.parent_checkpoint, saved.latest_runtime_checkpoint_path
        )


def scientific_oracle(
    runtime: tuple[Any, ...], history: dict[str, Any]
) -> dict[str, Any]:
    """Compare complete proofs with explicit operational identities made relative.

    Original Source/Ref, patch, event and producer commitments are checked before
    replacement. Only authenticated enrollment/paths, recording UUID/time and
    measured bundle timings become relative; unknown differences still refuse.
    """
    import math

    import torch

    from chipiron.environments.morpion.bootstrap import (
        live_source,
        live_state,
        managed_sessions,
        training_publication,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        bootstrap_config_to_dict,
        load_bootstrap_config,
    )
    from chipiron.environments.morpion.bootstrap.continuous_contract import Ref
    from chipiron.environments.morpion.bootstrap.continuous_contract import (
        Source as LogicalSource,
    )
    from chipiron.environments.morpion.bootstrap.derived.provenance import inside
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        file_digest,
        growth_receipt_ownership,
        object_digest,
    )
    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        reevaluation_patch_from_dict,
    )
    from chipiron.environments.morpion.bootstrap.prediction_ema import predecessor
    from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
        _origin,
    )
    from chipiron.environments.morpion.bootstrap.worker_result_io import (
        file_reference,
        read_ref,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
        MORPION_MANIFEST_FILE_NAME,
    )
    from tests.environments.test_morpion_committed_evaluator_restore import (
        fingerprint,
        link_iteration_digest,
    )
    from tests.environments.test_morpion_unique_node_budget import payload

    args, paths, growth, _, owner, _ = runtime
    with growth_receipt_ownership(paths):
        state = live_state.scientific_state(
            live_state.read_owned(paths, growth.incarnation)
        )
        records = state.metadata[live_state.KEY]["sources"]
        descriptors = [
            live_source.read_source(
                paths, state, LogicalSource.from_metadata(r["source"])
            )
            for r in records
        ]
        parents = training_publication.latest_candidate_parents(
            paths, state, list(args.resolved_evaluators_config().evaluators)
        )
    runner = owner.runner
    assert runner is not None
    tracker = runner.prediction_origins()
    assert tracker is not None and tracker.live_applications
    aliases: dict[str, str] = {}

    def bind(raw: str, relative: str) -> None:
        assert isinstance(raw, str) and raw
        assert aliases.get(raw, relative) == relative, "Ambiguous semantic identity"
        aliases[raw] = relative

    def canonical(value: Any) -> Any:
        if isinstance(value, str):
            return aliases.get(value, value)
        if isinstance(value, dict):
            pairs = [
                (aliases.get(str(k), str(k)), canonical(v)) for k, v in value.items()
            ]
            assert len({k for k, _ in pairs}) == len(pairs), (
                "Relative identity erased distinct entries"
            )
            return dict(pairs)
        if isinstance(value, (list, tuple)):
            return [canonical(v) for v in value]
        return value

    def source_key(value: dict[str, Any]) -> str:
        source = LogicalSource.from_metadata(value)
        return f"source:{source.generation}:{source.cycle}:{source.incumbent_epoch}"

    config = bootstrap_config_to_dict(
        load_bootstrap_config(paths.bootstrap_config_path)
    )
    capability = config["metadata"][managed_sessions.KEY]
    bind(state.metadata["bootstrap_config_hash"], "<config>")
    bind(capability["enrollment_id"], "<managed-enrollment>")
    bind(capability["work_dir"], "<workdir>")
    bind(growth.incarnation, "<active-incarnation>")
    transaction = state.metadata["atomic_reevaluation"]
    for field in ("workspace_id", "epoch_id", "producer_id"):
        bind(transaction[field], "<reevaluation-" + field + ">")
    bundles: dict[str, tuple[Path, int, str, str]] = {}
    candidate_labels = set()
    for record, descriptor in zip(records, descriptors, strict=True):
        key = source_key(record["source"])
        for raw in (
            record["source"]["publication_id"],
            record["source"]["descriptor_sha256"],
            record["descriptor"]["path"],
        ):
            bind(raw, key)
        # Initial logical Source predates the enrolled active incarnation.
        if descriptor["incarnation"] != growth.incarnation:
            assert descriptor["generation"] == 1
            bind(descriptor["incarnation"], "<genesis-incarnation>")
        model = descriptor["model"]
        label = f"model:{model['name']}:{model['generation']}"
        proof = read_ref(paths, Ref.from_metadata(descriptor["inputs"]["model_bundle"]))
        physical = inside(paths.work_dir, proof["path"])
        assert proof["sha256"] == model["sha256"]
        assert artifact_digest(physical) == model["sha256"]
        # These references are declared before any dependent commitment is
        # normalized. Complete candidate bundle bodies are compared below.
        bind(model["sha256"], label)
        bind(model["path"], label + "/bundle")
        bind(proof["path"], label + "/bundle")
        bind(str(paths.work_dir / model["path"]), label + "/bundle")
        bind(str(physical), label + "/bundle")
        bundles.setdefault(
            label, (physical, model["generation"], model["name"], model["sha256"])
        )
    for name, parent in parents.items():
        assert parent is not None
        model = parent["model"]
        label = f"model:{name}:{parent['generation']}"
        physical = inside(paths.work_dir, model["path"])
        assert artifact_digest(physical) == model["sha256"]
        bind(model["sha256"], label)
        bind(model["path"], label + "/bundle")
        bundles.setdefault(
            label, (physical, parent["generation"], name, model["sha256"])
        )
        candidate_labels.add(label)
    for sha, path in history["anchors"].items():
        assert artifact_digest(paths.work_dir / path) == sha
        bind(sha, "<verified-durable-anchor>")
    bindings = {}
    for sha, binding in tracker.live_bindings.items():
        assert sha == object_digest(binding["live_source"])
        source = LogicalSource.from_metadata(binding["live_source"]["source"])
        live_source.read_source(paths, state, source)
        key = source_key(source.to_metadata())
        assert (
            key not in bindings and binding["parent_checkpoint"] in history["anchors"]
        )
        bind(sha, "context:" + key)
        bindings[key] = binding
    # Stable event identities never depend on dict/set insertion or digest order.
    event_keys = {}
    for sha, event in history["events"].items():
        assert _origin(event).evidence_sha256 == sha
        key = f"event:{event['kind']}:{event['generation']}:{aliases[event['model_sha256']]}"
        assert key not in event_keys
        event_keys[key] = event
        bind(sha, key)
        if event["kind"] == "genesis":
            assert event["generation"] == 1 and event["parent_checkpoint"] is None
        else:
            assert event["parent_checkpoint"] in history["anchors"]
    for event in history["events"].values():
        producer = event["producer"]
        bind(object_digest(producer), "producer:" + object_digest(canonical(producer)))
    patches = {}
    for sha, body in history["patches"].items():
        assert hashlib.sha256(body).hexdigest() == sha
        raw = json.loads(body)
        patch = reevaluation_patch_from_dict(raw)
        key = f"patch:{patch.tree_generation}:{patch.start_cursor}:{patch.end_cursor}:{patch.evaluator_generation}:{patch.evaluator_name}"
        assert key not in patches
        bind(patch.patch_id, key)
        bind(raw["created_at_utc"], "<recorded-utc>")
        envelope = raw["metadata"]["atomic_reevaluation"]
        for field in ("workspace_id", "epoch_id", "producer_id"):
            assert envelope[field] == transaction[field]
        bind(envelope["next_cursor"]["updated_at_utc"], "<recorded-utc>")
        # This fixed trace submits exactly one two-row native queue chunk. Prove
        # its original bytes before comparing the combined acceptance relatively.
        group = raw["metadata"]["reevaluation_queue_group_v1"]
        assert len(group) == 1 and group[0]["id"] == patch.patch_id
        original_chunk = {**raw, "metadata": dict(raw["metadata"])}
        original_chunk["metadata"].pop("reevaluation_queue_group_v1")
        chunk_bytes = (
            json.dumps(original_chunk, indent=2, sort_keys=True) + "\n"
        ).encode()
        assert hashlib.sha256(chunk_bytes).hexdigest() == group[0]["sha256"]
        bind(
            group[0]["sha256"],
            "queue-content:" + object_digest(canonical(original_chunk)),
        )
        relative = {**raw, "patch_id": key, "created_at_utc": "<recorded-utc>"}
        patches[key] = relative
        bind(sha, "patch-content:" + object_digest(canonical(relative)))
    # EMA predecessor hashes commit to their complete available inputs. Verify
    # original commitments first, then recompute the corresponding relative ones.
    blends = [v["blend"] for v in history["events"].values() if "blend" in v]
    blends += [v["blend"] for v in tracker.live_applications.values() if "blend" in v]
    for blend in blends:
        assert blend["parent_checkpoint"] in history["anchors"]
        for sha, origin in blend["predecessors"].items():
            assert object_digest(origin) == sha
            bind(sha, "origin:" + object_digest(canonical(origin)))
        for group in ("updates", "repeated"):
            for node, entry in blend[group].items():
                origin = blend["predecessors"].get(entry["previous_origin"])
                previous = entry["previous"] if group == "updates" else entry["value"]
                count = entry["observations"] - (group == "updates")
                original = predecessor(
                    node,
                    blend["parent_checkpoint"],
                    origin,
                    previous,
                    count,
                    live_source=blend.get("live_source"),
                )
                assert original == entry["predecessor"]
                relative = predecessor(
                    node,
                    "<verified-durable-anchor>",
                    canonical(origin),
                    previous,
                    count,
                    live_source=canonical(blend.get("live_source")),
                )
                bind(original, "predecessor:" + relative)

    def json_body(path: Path) -> Any:
        return (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.suffix == ".jsonl"
            else json.loads(path.read_text())
        )

    def rows_relative(body: Any) -> Any:
        """Re-intern one cohort; preserve row order and both confidence indices."""
        original_metadata = dict(body[0]["metadata"])
        extraction = original_metadata.pop("dataset_extraction_identity")
        assert (
            extraction
            == hashlib.sha256(
                json.dumps(
                    original_metadata, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
        )
        value = canonical(body)
        assert isinstance(value, list) and value
        assert value[0]["kind"] == "morpion_scientific_supervised_rows_metadata"
        assert value[0]["format_version"] == 2
        table = value[0]["metadata"]["scientific_source_provenance"]
        origins, counts = table["prediction_origins"], table["direct_origin_counts"]
        assert len(origins) == len(counts)
        order = sorted(
            range(len(origins)), key=lambda i: json.dumps(origins[i], sort_keys=True)
        )
        assert len({json.dumps(o, sort_keys=True) for o in origins}) == len(origins)
        remap = {old: new for new, old in enumerate(order)}
        table["prediction_origins"] = [origins[i] for i in order]
        table["direct_origin_counts"] = [counts[i] for i in order]
        bind(
            object_digest(original_metadata["scientific_source_provenance"]),
            object_digest(table),
        )
        for record in value[1:]:
            assert record["kind"] == "morpion_supervised_row"
            confidence = record["row"]["metadata"]["target_confidence"]
            index = confidence["direct_prediction_origin"]
            if index is not None:
                assert (
                    isinstance(index, int)
                    and not isinstance(index, bool)
                    and index in remap
                )
                confidence["direct_prediction_origin"] = remap[index]
            selected = confidence["raw_target_origin"]
            if "origin_index" in selected:
                index = selected["origin_index"]
                assert (
                    isinstance(index, int)
                    and not isinstance(index, bool)
                    and index in remap
                )
                selected["origin_index"] = remap[index]
        metadata = value[0]["metadata"]
        metadata.pop("dataset_extraction_identity")
        identity = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        bind(extraction, "extraction:" + identity)
        metadata["dataset_extraction_identity"] = "extraction:" + identity
        return value

    def outcomes_relative(body: Any) -> Any:
        from chipiron.environments.morpion.bootstrap.rollout_outcomes import (
            validate_outcomes,
        )

        validate_outcomes(body)
        bind(body["run_id"], "<rollout-run>")
        for row in body["selections"]:
            event = {
                "run_id": body["run_id"],
                "source": body["source_identity"],
                "ordinal": row["ordinal"],
                "parent": row["parent_id"],
            }
            bind(row["event_id"], "selection:" + object_digest(canonical(event)))
            for index, path in enumerate(row["paths"]):
                bind(
                    path["event_id"],
                    "rollout:"
                    + object_digest(
                        canonical({
                            "selection": row["event_id"],
                            "index": index,
                            "action": path["initial_action"],
                        })
                    ),
                )
        return canonical(body)

    def numerical(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            return {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "bytes": hashlib.sha256(
                    tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
        if isinstance(value, dict):
            return {str(k): numerical(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [numerical(v) for v in value]
        return value

    def operational_times(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: operational_times(v) for k, v in value.items()}
        assert isinstance(value, (str, int, float)) and not isinstance(value, bool)
        if isinstance(value, (int, float)):
            assert math.isfinite(value) and value >= 0
            return "<measured-seconds>"
        return value

    # Entire model files are compared. Only named recorded paths/timing fields
    # differ; parameters, Adam, initialization, metrics and recipe remain exact.
    models = {}
    for model_label, (bundle, generation, name, model_sha) in bundles.items():
        assert artifact_digest(bundle) == model_sha
        files = {}
        for path in sorted(bundle.rglob("*")):
            assert not path.is_symlink()
            if not path.is_file():
                continue
            relative = path.relative_to(bundle).as_posix()
            if path.suffix == ".pt":
                value = numerical(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
            elif path.suffix == ".json":
                value = json.loads(path.read_text())
                if path.name == MORPION_MANIFEST_FILE_NAME:
                    metadata = value["metadata"]
                    for field in ("dataset_file", "output_dir"):
                        if field in metadata:
                            recorded = Path(metadata[field])
                            assert recorded.is_absolute() and recorded.is_relative_to(
                                paths.work_dir
                            )
                            if field == "dataset_file":
                                source_body = rows_relative(json_body(recorded))
                                data_sha = object_digest(source_body)
                                bind(
                                    file_digest(recorded),
                                    "input:dataset_rows:" + data_sha,
                                )
                                bind(str(recorded), "input:dataset_rows:" + data_sha)
                                bind(
                                    paths.relative_to_work_dir(recorded),
                                    "input:dataset_rows:" + data_sha,
                                )
                                files["<training-cohort>"] = source_body
                                metadata[field] = "cohort:" + data_sha
                            else:
                                metadata[field] = (
                                    f"<candidate-output:{name}:{generation}>"
                                )
                    for field in list(metadata):
                        if field == "timing" or (
                            field.startswith("timing_") and field.endswith("_s")
                        ):
                            metadata[field] = operational_times(metadata[field])
                    for field in (
                        "flat_tensor_cache",
                        "entity_token_cache",
                        "relational_entity_token_cache",
                    ):
                        cache = metadata.get(field, {})
                        if cache.get("used"):
                            for key in ("path", "manifest_path"):
                                cached = Path(cache[key])
                                assert (
                                    cached.is_relative_to(paths.work_dir)
                                    and cached.is_file()
                                    and not cached.is_symlink()
                                )
                                if key == "path":
                                    data = numerical(
                                        torch.load(
                                            cached,
                                            map_location="cpu",
                                            weights_only=True,
                                        )
                                    )
                                else:
                                    data = json_body(cached)
                                    if field == "flat_tensor_cache":
                                        source_rows = Path(data["source_rows_path"])
                                        assert aliases.get(
                                            str(source_rows), ""
                                        ).startswith("input:dataset_rows:")
                                        stat = source_rows.stat()
                                        assert (
                                            data["source_rows_size"] == stat.st_size
                                            and data["source_rows_mtime"]
                                            == stat.st_mtime
                                        )
                                        data["source_rows_mtime"] = operational_times(
                                            data["source_rows_mtime"]
                                        )
                                        data["created_at_unix_s"] = operational_times(
                                            data["created_at_unix_s"]
                                        )
                                    data = canonical(data)
                                label = "cache:" + object_digest(data)
                                bind(str(cached), label)
                                bind(paths.relative_to_work_dir(cached), label)
                                files[f"<{field}:{key}>"] = data
                                cache[key] = label
                            for key in ("materialize_s", "load_s"):
                                if key in cache:
                                    cache[key] = operational_times(cache[key])
            else:
                value = {"sha256": file_digest(path)}
            files[relative] = canonical(value)
        assert "param.pt" in files
        assert model_label not in candidate_labels or "optimizer.pt" in files
        models[model_label] = {"generation": generation, "files": files}
    inputs = []
    for descriptor in descriptors:
        for name, value in descriptor["inputs"].items():
            ref = Ref.from_metadata(value)
            path = paths.work_dir / ref.path
            assert file_reference(paths, path) == ref
            body = (
                rows_relative(json_body(path))
                if name == "dataset_rows"
                else outcomes_relative(json_body(path))
                if name == "rollout_outcomes"
                else canonical(json_body(path))
            )
            identity = "input:" + name + ":" + object_digest(body)
            bind(ref.sha256, identity)
            # Different copies/dedup layouts have the same complete body.
            bind(ref.path, identity)
            inputs.append((descriptor["generation"], name, body))
    applications = {}
    for sha, value in tracker.live_applications.items():
        assert (
            sha == value["application"]["content_sha256"] and sha in history["patches"]
        )
        key = aliases[sha]
        assert key not in applications
        applications[key] = value
    result = {
        "graph": fingerprint(runner),
        "link_order": link_iteration_digest(runner),
        "native": payload(runner),
        "models": models,
        "sources": canonical(descriptors),
        "source_inputs": inputs,
        "origins": canonical({
            "creation": tracker.creation,
            "current": {k: asdict(v) for k, v in tracker.current.items()},
            "events": event_keys,
            "bindings": bindings,
            "applications": applications,
            "patches": patches,
            "blend": tracker.blend_evidence,
        }),
        "generation": state.generation,
        "cycle": state.cycle_index,
        "configuration": canonical(config),
    }
    _PROBE.write(
        paths.work_dir.parent / f"{paths.work_dir.name}-identities.json",
        {
            "incarnation": growth.incarnation,
            "sources": records,
            "candidates": parents,
            "events": history["events"],
            "patches": {
                sha: json.loads(body) for sha, body in history["patches"].items()
            },
            "checkpoint_anchors": history["anchors"],
        },
    )
    return result


def child(args: argparse.Namespace) -> None:
    """Run one independently enrolled arm inside the existing guarded child group."""
    import psutil
    import pytest

    import chipiron
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )
    from chipiron.environments.morpion.bootstrap.launcher import (
        MorpionBootstrapLauncherArgs,
    )
    from chipiron.environments.morpion.bootstrap.live_growth import (
        initialize_live_growth,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from tests.environments.test_morpion_checkpoint_parity import _selection_signature
    from tests.environments.test_morpion_live_runtime import (
        native_cut,
        native_interactions,
        native_runtime,
    )
    from tests.environments.test_morpion_unique_node_budget import payload

    assert args.fixture.is_relative_to(Path(os.environ["TMPDIR"]))
    assert Path(chipiron.__file__).resolve().is_relative_to(SOURCE / "src")
    _PROBE.write(
        args.fixture / "runtime.json",
        {
            "python": sys.executable,
            "source": chipiron.__file__,
            "dependencies": {
                n: importlib.metadata.version(n)
                for n in ("torch", "algorhino-anemone", "algorhino-coral")
            },
        },
    )
    with (
        pytest.MonkeyPatch.context() as patch,
        native_runtime(
            args.fixture / "work",
            patch,
            seconds=args.max_seconds,
            nodes=args.nodes + 50000,
            workspace_mb=args.disk_mib // 2,
            # Four genuine native work packages leave the timed fifth Growth below
            # the unchanged eight-cycle unresolved-learning gate. Both arms retain
            # this exact recipe during preparation and the timed interaction trace.
            growth_steps=args.nodes,
            growth_batch_new_nodes=(args.nodes + 2) // 4,
        ) as runtime,
    ):
        bootstrap, paths, growth, children, owner, advance = runtime
        history: dict[str, Any] = {"events": {}, "patches": {}, "anchors": {}}
        observer_wall = observer_cpu = 0.0

        def observe(*, cut: bool = False) -> None:
            nonlocal observer_wall, observer_cpu
            wall, cpu_started = time.perf_counter(), time.process_time()
            observe_science(runtime, history, cut=cut)
            observer_wall += time.perf_counter() - wall
            observer_cpu += time.process_time() - cpu_started

        observe(cut=True)
        preparation_started = time.perf_counter()
        seed_interactions = 0
        while owner.runner.current_tree_size() < args.nodes:
            assert seed_interactions < 4, (
                "Seed construction exceeded its declared four native work packages"
            )
            assert growth.boundary() and advance(), (
                "Native seed construction did not progress"
            )
            seed_interactions += 1
            observe()
        native_cut(runtime)
        observe(cut=True)
        seed_native = object_digest(payload(owner.runner))
        seed_nodes = owner.runner.current_tree_size()
        _PROBE.write(
            args.fixture / "preparation.json",
            {
                "nodes_requested": args.nodes,
                "actual_nodes": seed_nodes,
                "native": seed_native,
                "growth_interactions": seed_interactions,
                "wall_s": time.perf_counter() - preparation_started,
            },
        )
        cuts = 0

        def completed(name: str) -> None:
            nonlocal cuts
            observe()
            if args.mode == MODES[0] and name != TRACE[-1]:
                native_cut(runtime)
                observe(cut=True)
                cuts += 1

        processes = [
            psutil.Process(os.getpid()),
            *(psutil.Process(child.pid) for child in children.values()),
        ]

        def cpu() -> float:
            return sum(p.cpu_times().user + p.cpu_times().system for p in processes)

        before_cpu = cpu()
        observer_wall = observer_cpu = 0.0
        started = time.perf_counter()
        with (
            pytest.MonkeyPatch.context() as timings,
            _PROBE.measured(timings, reuse=True) as operations,
        ):
            completed_trace = native_interactions(runtime, completed)
            # Observe the full graph before releasing its owner; this validation
            # is deliberately excluded from the fixed-work elapsed measurement.
            interaction_wall = time.perf_counter() - started - observer_wall
        interaction_cpu = cpu() - before_cpu - observer_cpu
        oracle_started = time.perf_counter()
        oracle = scientific_oracle(runtime, history)
        oracle_wall = time.perf_counter() - oracle_started
        cut_cpu = cpu()
        cut_started = time.perf_counter()
        with (
            pytest.MonkeyPatch.context() as timings,
            _PROBE.measured(timings, reuse=True) as final_operations,
        ):
            native_cut(runtime, reason="pause")
        cuts += 1
        final_cut_wall = time.perf_counter() - cut_started
        timed_cpu = interaction_cpu + cpu() - cut_cpu
        saved = load_bootstrap_run_state(paths.run_state_path)
        launcher = MorpionBootstrapLauncherArgs(
            bootstrap, pipeline_stage="growth", scientific=True, max_cycles=1
        )
        cold, cold_state, sources, models = initialize_live_growth(
            launcher, paths, saved
        )
        try:
            assert cold_state == saved and payload(cold) == oracle["native"]
            cold.grow(1)
            oracle["next_native"] = payload(cold)
            oracle["next_selection"] = _selection_signature(cold)
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()
        assert completed_trace == TRACE
        assert cuts == (len(TRACE) if args.mode == MODES[0] else 1)
        _PROBE.write(args.fixture / "oracle.json", oracle)
        _PROBE.write(
            args.fixture / "timing.json",
            {
                "trace": completed_trace,
                "cuts": cuts,
                "fixed_work_wall_s": interaction_wall + final_cut_wall,
                "final_cut_wall_s": final_cut_wall,
                "four_role_cpu_s": timed_cpu,
                "excluded_oracle_wall_s": oracle_wall,
                "excluded_observer_wall_s": observer_wall,
                "excluded_observer_cpu_s": observer_cpu,
                "growth_process_operations": operations,
                "final_cut_growth_process_operations": final_operations,
            },
        )


def main() -> None:
    """Use the original owner guard without another runner or environment setup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--max-seconds", type=int, default=2700)
    parser.add_argument("--memory-mib", type=int, default=16384)
    parser.add_argument("--disk-mib", type=int, default=8192)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (
        8 <= args.nodes <= 110000
        and 1 <= args.max_seconds <= 2700
        and 1 <= args.memory_mib <= 16384
        and 4 <= args.disk_mib <= 8192
    ):
        parser.error(
            "Require nodes8..110000, seconds1..2700, memoryMiB1..16384, diskMiB4..8192"
        )
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE)]
    if args.child:
        child(args)
        return
    if args.python is None or args.output_root is None:
        parser.error(
            "Pass --python and --output-root using existing compatible tooling"
        )

    args.reuse_from = None

    def identity() -> dict[str, str]:
        return {
            key: subprocess.check_output(command, cwd=SOURCE, text=True)
            for key, command in {
                "commit_tree": ["git", "rev-parse", "HEAD", "HEAD^{tree}"],
                "status": ["git", "status", "--porcelain"],
            }.items()
        }

    before = identity()
    assert not before["status"], "Use the sealed clean local candidate"
    root = Path(tempfile.mkdtemp(prefix="live-cadence-", dir=args.output_root))
    print(f"Evidence: {root}", flush=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "MORPION_", "CHIPIRON_", "PYTEST_"))
    }
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        TMPDIR=str(root),
        CHIPIRON_OUTPUT_DIR=str(root / "output"),
    )
    deadline = time.monotonic() + args.max_seconds
    result: dict[str, Any] = {
        "status": "FAIL",
        "source": before,
        "processes": {},
        "limits": vars(args)
        | {"python": str(args.python), "output_root": str(args.output_root)},
        "scope": "Checkpoint cadence on identical new live code; not legacy-vs-live or scientific qualification.",
    }
    try:
        for mode in MODES:
            fixture = root / mode
            fixture.mkdir()
            command = [
                str(args.python),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--child",
                "--fixture",
                str(fixture),
                "--mode",
                mode,
                "--nodes",
                str(args.nodes),
                "--max-seconds",
                str(args.max_seconds),
                "--memory-mib",
                str(args.memory_mib),
                "--disk-mib",
                str(args.disk_mib),
            ]
            result["processes"][mode] = _PROBE.bounded(
                command, root, fixture / "run.log", deadline, env, args
            )
        preparations = [
            json.loads((root / mode / "preparation.json").read_text()) for mode in MODES
        ]
        assert preparations[0]["native"] == preparations[1]["native"]
        assert (
            preparations[0]["actual_nodes"]
            == preparations[1]["actual_nodes"]
            >= args.nodes
        )
        assert (
            preparations[0]["growth_interactions"]
            == preparations[1]["growth_interactions"]
        )
        oracles = [
            json.loads((root / mode / "oracle.json").read_text()) for mode in MODES
        ]
        assert oracles[0] == oracles[1], (
            "Scientific equality failed; no speedup claim is admissible"
        )
        runtimes = [
            json.loads((root / mode / "runtime.json").read_text()) for mode in MODES
        ]
        assert runtimes[0] == runtimes[1]
        assert Path(runtimes[0]["python"]).resolve() == args.python.resolve()
        assert identity() == before, "Source changed during comparison"
        timings = [
            json.loads((root / mode / "timing.json").read_text()) for mode in MODES
        ]
        result.update(
            status="PASS",
            timings=timings,
            speedup=timings[0]["fixed_work_wall_s"] / timings[1]["fixed_work_wall_s"],
            runtime=runtimes[0],
        )
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _PROBE.write(root / "RESULT.json", result)
    print(f"PASS {root / 'RESULT.json'}", flush=True)


if __name__ == "__main__":
    main()
