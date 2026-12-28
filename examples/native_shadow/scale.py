"""Bounded matched-work readiness measurement of the isolated Chipiron shadow.

This driver creates synthetic model bundles in a new directory. It never opens
an experiment, publishes a result, or enables a production backend.
"""

import argparse
import gc
import hashlib
import json
import logging
import os
import resource
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.native_shadow.support import reference_source

if TYPE_CHECKING:
    from collections.abc import Callable


def graph_digest(graph: dict) -> str:
    """Hash a complete single-owner graph without building another JSON copy."""
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)
    for piece in encoder.iterencode(graph):
        digest.update(piece.encode())
    return digest.hexdigest()


def memory() -> dict[str, int]:
    """Report Linux process RSS, distinguishing current use from cumulative peak."""
    result = {"peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                result["current_kib"] = int(line.split()[1])
                break
    return result


def main() -> None:
    """Measure application Growth, accepted EMA, cold recovery and continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anemone-source", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--target", type=int, choices=(1000, 10000, 100000), required=True
    )
    parser.add_argument("--variant", choices=("5T", "5D"), default="5T")
    parser.add_argument("--model", choices=("linear", "mlp41"), default="linear")
    parser.add_argument(
        "--opening",
        choices=("all_children", "selective_natural"),
        default="all_children",
    )
    parser.add_argument(
        "--native-features", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--max-seconds", type=int, default=540)
    args = parser.parse_args()
    if not 1 <= args.max_seconds <= 540:
        parser.error("logical deadline must be between 1 and 540 seconds")
    if args.output.exists():
        parser.error("output must be a new directory; previous evidence is preserved")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    reference_source(args.anemone_source)

    from examples.native_consumer.buffer_compare import sources
    from examples.native_consumer.inference import numerical_profile

    from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
        RolloutResources,
    )
    from chipiron.learning.torch_runtime import (
        configure_torch_process_threads,
        torch_execution_profile,
    )
    from examples.native_shadow.adapter import (
        NativePeer,
        Shadow,
        artifact_digest,
        same,
        synthetic_bundles,
    )

    logging.disable(logging.INFO)
    configure_torch_process_threads(intra_op=1, inter_op=1)
    started = time.monotonic()
    deadline = started + args.max_seconds
    receipt: dict[str, Any] = dict(
        schema="chipiron-native-shadow-scale-v1",
        started_at=time.time(),
        target_nodes=args.target,
        node_capacity=100000,
        variant=args.variant,
        model=args.model,
        opening=args.opening,
        native_features=args.native_features,
        max_seconds=args.max_seconds,
        complete=False,
        synthetic_only=True,
        publication=False,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        timings_s={},
        memory={},
        semantics={
            "authority": "Python Chipiron Growth and accepted binary64 EMA operands",
            "ordering": "canonical-parent-representatives-v1",
            "randomness": "shared typed Python decision tapes; no independent-seed comparison",
            "ema_alpha": 0.1,
            "production_closure": "not exercised; isolated shadow receipts only",
        },
        notes=[
            "Growth clocks exclude conformance graph exports and sealing. Seals, serialization, restoration and closure are separate costs.",
            "Python patch application includes its shadow seal; production apply submetrics are reported separately.",
            "Native reevaluation replays Python-accepted binary64 operands. It does not duplicate application prediction identity or EMA policy.",
            "Full cross-language graph comparison occurs after restored continuation; checkpoint round trips also get exact within-owner graph checks.",
            "RSS is from one process. Native phase retains the expected Python graph for conformance; peaks are not isolated backend memory measurements.",
            "At capacity, refused Python decisions are counted explicitly. Native replays admitted decisions only; skipped replay is not a native capacity proof.",
        ],
    )
    shadow = cold = peer = None
    expected = actual = None

    def check_deadline(phase: str) -> None:
        if time.monotonic() >= deadline:
            message = f"Logical deadline reached before {phase}"
            raise TimeoutError(message)

    def timed(label: str, operation: Callable[[], Any]) -> Any:
        check_deadline(label)
        phase = time.perf_counter()
        try:
            return operation()
        finally:
            timings = receipt["timings_s"]
            timings[label] = timings.get(label, 0.0) + time.perf_counter() - phase

    def bind_deadline(owner: Any) -> None:
        if args.opening == "selective_natural":
            # One original CLI deadline is shared across fresh/cold owners.
            owner.runner.bind_rollout_resources(RolloutResources(deadline, 1.0))

    def python_step(owner: Any, label: str) -> dict:
        check_deadline(label)
        streams = owner.runner.streams
        before = {name: rng.getstate() for name, rng in streams.items()}
        event_counts = {name: len(rng.events) for name, rng in streams.items()}
        timed(label, lambda: owner.runner.grow(1))
        steps = owner.runner.last_growth_steps
        stop = owner.runner.last_growth_stop_reason
        report = owner.runner._require_runtime().latest_step_report
        result = dict(
            steps=steps,
            nodes=owner.runner.current_tree_size(),
            stop_reason=stop,
            capacity_stop=owner.runner.last_node_budget_stop_reason,
            selected=None,
            depth=None,
        )
        if steps == 0:
            for name, rng in streams.items():
                if rng.getstate() != before[name]:
                    message = f"Refused Growth changed the {name} RNG state"
                    raise AssertionError(message)
                # Recording history is diagnostic, outside the RNG state restored
                # by production admission/rollback. Remove only refused events.
                del rng.events[event_counts[name] :]
            owner.runner.bind_streams(owner.runner._require_runtime())
        elif steps == 1 and report is not None:
            result.update(
                selected=report.selected_node_id,
                depth=report.selected_depth,
                edges=report.branch_count,
                nodes_added=report.nodes_added,
            )
            totals = receipt.setdefault("python_step_counters_s", {}).setdefault(
                label, {}
            )
            for field in (
                "select_s",
                "limit_s",
                "expand_s",
                "evaluate_s",
                "propagate_s",
                "total_s",
            ):
                value = getattr(report, field, None)
                if value is not None:
                    totals[field] = totals.get(field, 0.0) + value
        else:
            message = "One Growth call returned an unexpected admitted-step count"
            raise AssertionError(message)
        if stop and stop.startswith(("managed_deadline", "operator_or_monitor_")):
            receipt["interrupted_growth"] = result
            message = "Selective Growth stopped inside a resource-bound rollout"
            raise TimeoutError(message)
        return result

    def close_python(owner: Any, label: str) -> None:
        phase = time.perf_counter()
        owner.runner.discard_uncommitted_runtime()
        gc.collect()
        receipt["timings_s"][label] = time.perf_counter() - phase

    try:
        with torch_execution_profile("strict_math"):
            receipt["source_start"] = sources()
            receipt["artifact"] = dict(
                path=str(args.extension.resolve()),
                sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),
                bytes=args.extension.stat().st_size,
            )
            receipt["execution_profile"] = numerical_profile()
            receipt["cpu_affinity"] = sorted(os.sched_getaffinity(0))
            print(
                json.dumps({
                    key: receipt[key]
                    for key in (
                        "source_start",
                        "artifact",
                        "execution_profile",
                        "cpu_affinity",
                    )
                }),
                flush=True,
            )
            bundles = timed(
                "synthetic_model_setup",
                lambda: synthetic_bundles(args.output / "models", args.model),
            )
            receipt["model_digests"] = [artifact_digest(bundle) for bundle in bundles]
            shadow = timed(
                "python_initialize",
                lambda: Shadow(
                    args.variant, args.opening, bundles[0], max_nodes=100000
                ),
            )
            bind_deadline(shadow)
            receipt["memory"]["python_initialized"] = memory()
            growth = []
            while shadow.runner.current_tree_size() < args.target:
                row = python_step(shadow, "python_growth")
                growth.append(row)
                receipt["growth_progress"] = dict(
                    completed_calls=len(growth), nodes=row["nodes"], last=row
                )
                if row["steps"] == 0 or row["capacity_stop"]:
                    break
            receipt["growth"] = dict(
                admitted_decisions=sum(row["steps"] for row in growth),
                attempted_decisions=len(growth),
                nodes=shadow.runner.current_tree_size(),
                target_reached=shadow.runner.current_tree_size() >= args.target,
                stop_reason=growth[-1]["stop_reason"] if growth else "target_reached",
                capacity_stop=growth[-1]["capacity_stop"] if growth else None,
            )
            timed("python_growth_seal", shadow.seal)
            receipt["memory"]["python_after_growth"] = memory()
            activation_before = timed(
                "conformance_python_activation_before",
                lambda: graph_digest(shadow.runner.observe()),
            )
            timed(
                "python_model_activation",
                lambda: shadow.runner.switch_model_evaluator(bundles[1]),
            )
            shadow.bundle = bundles[1]
            activation_after = timed(
                "conformance_python_activation_after",
                lambda: graph_digest(shadow.runner.observe()),
            )
            if activation_before != activation_after:
                message = "Model-only activation changed existing graph values"
                raise AssertionError(message)  # noqa: TRY301
            selected = timed(
                "python_patch_population", lambda: shadow.runner.nodes()[:512]
            )
            ids = [node.id for node in selected]
            previous = {
                node.id: node.tree_evaluation.direct_value.score for node in selected
            }
            del selected
            patch = timed(
                "python_reevaluation_predictions",
                lambda: shadow.proposal(ids, "scale-first-observation"),
            )
            accepted, scores, disposition = timed(
                "python_patch_apply_and_seal", lambda: shadow.apply(patch)
            )
            raw = {int(row.node_id): row.direct_value for row in patch.rows}
            for key, score in zip(accepted, scores, strict=True):
                if score != 0.9 * previous[key] + 0.1 * raw[key]:
                    message = "Accepted operands do not match production EMA alpha 0.1"
                    raise AssertionError(message)  # noqa: TRY301
            changed = sum(
                score != previous[key]
                for key, score in zip(accepted, scores, strict=True)
            )
            if not changed:
                message = "Scale workload did not produce genuine nonzero reevaluation"
                raise AssertionError(message)  # noqa: TRY301
            receipt["reevaluation"] = dict(
                requested=len(ids),
                applied=len(accepted),
                changed=changed,
                decreased=sum(
                    score < previous[key]
                    for key, score in zip(accepted, scores, strict=True)
                ),
                disposition=disposition,
                application_metrics=shadow.runner.last_reevaluation_patch_apply_metrics,
            )
            (args.output / "accepted_patch.json").write_text(
                json.dumps(dict(nodes=accepted, scores=scores), allow_nan=False)
            )
            checkpoint_digest = timed(
                "conformance_python_checkpoint_digest",
                lambda: graph_digest(shadow.runner.observe()),
            )
            checkpoint = timed(
                "python_snapshot_write",
                lambda: shadow.save(args.output / "python_checkpoint"),
            )
            receipt["python_checkpoint_metrics"] = (
                shadow.runner.latest_checkpoint_metrics()
            )
            receipt["memory"]["python_after_snapshot"] = memory()
            close_python(shadow, "python_original_close_and_gc")
            cold = timed("python_cold_restore", lambda: Shadow.restore(checkpoint))
            bind_deadline(cold)
            restored_digest = timed(
                "conformance_python_restore_digest",
                lambda: graph_digest(cold.runner.observe()),
            )
            if checkpoint_digest != restored_digest:
                message = "Python cold restore changed the complete canonical graph"
                raise AssertionError(message)  # noqa: TRY301
            continuation = [python_step(cold, "python_continuation") for _ in range(2)]
            timed("python_continuation_seal", cold.seal)
            expected = timed("conformance_python_final_graph", cold.runner.observe)
            tape = {name: rng.events for name, rng in cold.runner.streams.items()}
            (args.output / "draws.json").write_text(
                json.dumps(tape, separators=(",", ":"))
            )
            receipt["draws"] = dict(
                path="draws.json",
                counts={name: len(events) for name, events in tape.items()},
            )
            receipt["continuation"] = dict(
                requested=2,
                admitted=sum(row["steps"] for row in continuation),
                decisions=continuation,
            )
            receipt["memory"]["python_final_with_oracle"] = memory()
            close_python(cold, "python_restored_close_and_gc")
            receipt["memory"]["before_native_with_oracle"] = memory()
            peer = timed(
                "native_initialize",
                lambda: NativePeer(
                    args.extension,
                    shadow,
                    tape,
                    bundles[0],
                    native_features=args.native_features,
                ),
            )

            def native_decisions(decisions: list[dict], label: str) -> None:
                for wanted in decisions:
                    if wanted["steps"] == 0:
                        continue
                    observed = timed(label, peer.grow)
                    same(wanted["nodes"], observed["nodes"])
                    same(wanted["edges"], observed["edges"])
                    if wanted["selected"] is not None:
                        same(
                            [wanted["selected"], wanted["depth"]],
                            observed["selected"][:2],
                        )

            native_decisions(growth, "native_growth")
            receipt["native_after_growth_counters"] = peer.transport.call("metrics")
            receipt["native_after_growth_consumer_counters"] = dict(
                conversion_s=peer.python_conversion_s,
                inference_s=peer.python_inference_s,
                geometry_evaluation_s=peer.python_evaluate_s,
                boundary_including_native_work_s=peer.transport.boundary_s,
            )
            timed("native_model_activation", lambda: peer.activate(bundles[1]))
            timed("native_accepted_patch_backup", lambda: peer.patch(accepted, scores))
            native_checkpoint_digest = timed(
                "conformance_native_checkpoint_digest",
                lambda: graph_digest(peer.observe()),
            )
            snapshot = timed(
                "native_snapshot_serialize", lambda: peer.transport.call("snapshot")
            )
            receipt["native_snapshot_bytes"] = len(snapshot)
            native_path = args.output / "native.snapshot"
            timed("native_snapshot_write", lambda: native_path.write_bytes(snapshot))
            snapshot = None
            snapshot = timed("native_snapshot_read", native_path.read_bytes)
            timed(
                "native_cold_restore",
                lambda: peer.transport.call(
                    "restore",
                    bytes=snapshot,
                    contract=artifact_digest(bundles[1]),
                    session="scale-native-restored",
                ),
            )
            snapshot = None
            restored_digest = timed(
                "conformance_native_restore_digest",
                lambda: graph_digest(peer.observe()),
            )
            if native_checkpoint_digest != restored_digest:
                message = "Native cold restore changed the complete canonical graph"
                raise AssertionError(message)  # noqa: TRY301
            native_decisions(continuation, "native_continuation")
            receipt["native_after_restore_counters"] = peer.transport.call("metrics")
            receipt["native_total_consumer_counters"] = dict(
                conversion_s=peer.python_conversion_s,
                inference_s=peer.python_inference_s,
                geometry_evaluation_s=peer.python_evaluate_s,
                boundary_including_native_work_s=peer.transport.boundary_s,
            )
            actual = timed("conformance_native_final_graph", peer.observe)
            timed("conformance_full_final_comparison", lambda: same(expected, actual))
            receipt["matched"] = dict(
                nodes=len(actual["nodes"]),
                edges=len(actual["edges"]),
                admitted_growth_decisions=sum(row["steps"] for row in growth),
                admitted_continuation_decisions=sum(
                    row["steps"] for row in continuation
                ),
                complete_canonical_graph=True,
                selection_ids_and_depths=True,
                exact_checkpoint_roundtrips=True,
                accepted_binary64_patch=True,
            )
            receipt["memory"]["native_final_with_both_oracles"] = memory()
            actual = None
            expected = None
            receipt["complete"] = True
            receipt["source_end"] = sources()
            receipt["source_changed"] = receipt["source_start"] != receipt["source_end"]
            if (
                hashlib.sha256(args.extension.read_bytes()).hexdigest()
                != receipt["artifact"]["sha256"]
            ):
                message = "Native artifact changed during measurement"
                raise AssertionError(message)  # noqa: TRY301
    except Exception as exc:
        receipt["complete"] = False
        receipt["error"] = dict(type=type(exc).__name__, message=str(exc))
        for owner in (cold, shadow):
            if owner is not None and owner.runner._runtime is not None:
                receipt["partial_python_nodes"] = owner.runner.current_tree_size()
                break
        raise
    finally:
        phase = time.perf_counter()
        if peer is not None:
            peer.transport.close()
        for owner in (shadow, cold):
            if owner is not None:
                owner.runner.discard_uncommitted_runtime()
        expected = actual = None
        peer = shadow = cold = None
        gc.collect()
        receipt["timings_s"]["final_peer_and_runtime_close_gc"] = (
            time.perf_counter() - phase
        )
        receipt["memory"]["after_finalization"] = memory()
        receipt["finished_at"] = time.time()
        receipt["complete_lifecycle_s"] = time.monotonic() - started
        receipt["files"] = {
            str(path.relative_to(args.output)): path.stat().st_size
            for path in args.output.rglob("*")
            if path.is_file()
        }
        (args.output / "result.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        )
        print(
            json.dumps({
                key: receipt[key]
                for key in (
                    "complete",
                    "target_nodes",
                    "complete_lifecycle_s",
                    "timings_s",
                )
            }),
            flush=True,
        )


if __name__ == "__main__":
    main()
