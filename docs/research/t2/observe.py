"""Owner-run, read-only observations of settled T2 artifacts and fixed legal evidence."""

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    """Hash an immutable input without reading it all at once."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Any:
    """Read JSON scientific artifacts."""
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    """Never overwrite an existing report or historical evidence."""
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def lines(path: Path) -> list[dict[str, Any]]:
    """Read completed native JSONL records."""
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def freeze(output: Path) -> None:
    """Pin the previously reviewed 411-position cohort and replay its legal witnesses."""
    from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
    from atomheart.games.morpion.dynamics import MorpionDynamics

    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
        _canonical_identity_from_state,
    )

    inputs = read(Path(__file__).with_name("FROZEN_INPUTS.json"))
    for item in inputs.values():
        assert sha(Path(item["path"])) == item["sha256"], item["path"]
    labels = read(Path(inputs["labels"]["path"]))
    sources = [
        record["row"]
        for record in lines(Path(inputs["rows"]["path"]))
        if record.get("type") == "row"
    ]
    # Historical JSONL envelopes identify rows with record_type in some revisions.
    if not sources:
        sources = [
            record["row"]
            for record in lines(Path(inputs["rows"]["path"]))
            if "row" in record
        ]
    witnesses: dict[int, list[dict[str, Any]]] = {}
    for record in lines(Path(inputs["continuations"]["path"])):
        witnesses.setdefault(record["index"], []).append(record)
    codec, dynamics = MorpionStateCheckpointCodec(), MorpionDynamics()
    result = []
    for label, source in zip(labels, sources, strict=True):
        if label["split"] != "validation":
            continue
        records = witnesses[label["index"]]
        assert {record["continuation"] for record in records} == set(range(8))
        winner = max(records, key=lambda record: record["terminal_score"])
        assert winner["canonical_sha256"] == label["canonical_sha256"]
        assert (
            label["node_id"] == source["node_id"]
            and label["E"] == source["target_value"]
        )
        state = codec.load_state_ref(source["state_ref_payload"])
        assert state.variant.value == "5T" and state.moves == label["depth"]
        key = _canonical_identity_from_state(state)
        for action in winner["actions"]:
            state = dynamics.next_state(state, tuple(action))
        assert not dynamics.all_legal_actions(state)
        assert (
            state.moves
            == winner["terminal_score"]
            == label["depth"] + len(winner["actions"])
        )
        assert (
            len(state.points) - 36 == state.moves
            and str(state.tag) == winner["terminal_tag"]
        )
        assert label["Y"] is None or state.moves <= label["Y"]
        result.append({
            **label,
            "state_ref_payload": source["state_ref_payload"],
            "split_identity": key,
            "achieved": state.moves,
            "witness": winner,
        })
    assert len(result) == 411 and len({row["split_identity"] for row in result}) == 411
    write(
        output,
        {
            "inputs": inputs,
            "positions": result,
            "native_witness_replay": True,
            "purpose": "retrospective independent continuation diagnostic; never a T2 training label; state overlap reported separately",
        },
    )


def distribution(values: list[float]) -> dict[str, Any]:
    """Describe a population without interpreting achieved bounds as optimal values."""
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "sd": statistics.pstdev(values) if values else None,
        "quantiles": {
            str(q): ordered[int(q * (len(ordered) - 1))] if ordered else None
            for q in (0, 0.1, 0.5, 0.9, 1)
        },
    }


def frozen_metrics(
    rows: list[dict[str, Any]], predictions: list[float]
) -> dict[str, Any]:
    """Separate exact calibration, achieved-score ranking and certified comparisons."""
    result: dict[str, Any] = {}
    for certainty in ("all", "ESTIMATE", "TERMINAL", "FORCED"):
        indices = [
            i
            for i, row in enumerate(rows)
            if certainty == "all" or row["certainty"] == certainty
        ]
        exact = [
            predictions[i] - rows[i]["Y"] for i in indices if rows[i]["Y"] is not None
        ]
        depths: dict[int, list[float]] = {}
        for i in indices:
            depths.setdefault(rows[i]["depth"], []).append(predictions[i])
        result[certainty] = {
            "predictions": distribution([predictions[i] for i in indices]),
            "exact_errors": distribution(exact),
            "exact_mae": statistics.fmean(map(abs, exact)) if exact else None,
            "achieved_shortfall": distribution([
                max(0.0, rows[i]["achieved"] - predictions[i]) for i in indices
            ]),
            "within_depth_rms": math.sqrt(
                sum(
                    sum((v - statistics.fmean(vs)) ** 2 for v in vs)
                    for vs in depths.values()
                )
                / len(indices)
            )
            if indices
            else None,
        }
    ranking = {"equal_depth_achieved": [], "equal_depth_certified": []}
    for i, j in itertools.combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a["depth"] != b["depth"]:
            continue
        if a["Y"] is None and b["Y"] is None and a["achieved"] != b["achieved"]:
            delta = (predictions[i] - predictions[j]) * (a["achieved"] - b["achieved"])
            ranking["equal_depth_achieved"].append(
                1.0 if delta > 0 else 0.5 if delta == 0 else 0.0
            )
        order = (
            1
            if b["Y"] is not None and max(a["B"], a["achieved"]) > b["Y"]
            else -1
            if a["Y"] is not None and max(b["B"], b["achieved"]) > a["Y"]
            else 0
        )
        if order:
            delta = (predictions[i] - predictions[j]) * order
            ranking["equal_depth_certified"].append(
                1.0 if delta > 0 else 0.5 if delta == 0 else 0.0
            )
    result["ranking"] = {
        key: {
            "pairs": len(values),
            "concordance_ties_half": statistics.fmean(values) if values else None,
        }
        for key, values in ranking.items()
    }
    return result


def growth_cost(record: dict[str, Any], growth: list[dict[str, Any]]) -> dict[str, int]:
    """Count completed measured attempts, including retries, at a committed boundary."""
    boundary = datetime.fromisoformat(record["timestamp_utc"]).timestamp()
    completed = [item for item in growth if item["finished_unix_s"] <= boundary]
    assert all(
        type(item["growth_steps"]) is int and item["growth_steps"] >= 0
        for item in completed
    ), "Missing measured native expansion-call evidence"
    identities = [
        (item["process_identity"], item["started_unix_s"], item["finished_unix_s"])
        for item in completed
    ]
    assert len(identities) == len(set(identities)), (
        "Duplicate physical attempt evidence"
    )
    matches = [
        item
        for item in completed
        if item["generation"] == record["generation"]
        and item["cycle_index"] == record["cycle_index"]
        and item["node_count_after"] == record["tree"]["num_nodes"]
        and item["branch_count_after"] == record["metadata"]["tree"]["branch_count"]
    ]
    assert matches, "Missing native expansion-call evidence for committed cycle"
    return {
        "native_growth_steps": sum(item["growth_steps"] for item in completed),
        "native_growth_attempts": len(completed),
        "matching_growth_attempts": len(matches),
    }


def observe(
    work: Path,
    cohort_path: Path,
    output: Path,
    *,
    smoke: bool,
    runtime: Path | None = None,
) -> None:
    """Read authority-linked accepted bundles, never arbitrary staging outputs."""
    import torch

    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.derived.provenance import inside
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        publication_records,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from chipiron.environments.morpion.bootstrap.worker_result_io import (
        DATASET_NAMESPACE,
        TRAINING_NAMESPACE,
        read_proposal,
    )
    from chipiron.environments.morpion.learning import (
        decode_morpion_state_ref_payload,
        iter_morpion_supervised_rows_from_path,
        load_morpion_supervised_rows_metadata,
    )
    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        load_morpion_evaluator_from_model_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
        canonical_identity,
    )

    plan = read(work.parent / "PLAN.json")
    runtime = runtime or Path(__file__).resolve().parents[4]
    installation = read(runtime / "INSTALL.json")
    assert (plan["commit"], plan["tree"]) == (
        installation["commit"],
        installation["tree"],
    )
    paths = MorpionBootstrapPaths.from_work_dir(work)
    initial_state_hash = sha(paths.run_state_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    assert state.metadata["managed_sessions_v1"]["active"] is None, (
        "Observe a settled run"
    )
    cohort = read(cohort_path)
    assert cohort["native_witness_replay"]
    frozen = cohort["positions"]
    frozen_ids = {row["split_identity"] for row in frozen}
    sessions = [
        read(p)
        for pattern in ("run-*/RECEIPT.json", "resume-smoke-*/RECEIPT.json")
        for p in work.parent.glob(pattern)
    ]
    assert sessions and all(s["exit_code"] == 0 for s in sessions), (
        "Incomplete native session"
    )

    def seconds(timestamp: str) -> float:
        epoch = datetime.fromisoformat(timestamp).timestamp()
        return sum(
            max(0.0, min(epoch, s["finished_unix"]) - s["started_unix"])
            for s in sessions
        )

    growth_paths = sorted(
        (work / "pipeline/performance").glob("generation_*/growth-*.json")
    )
    growth = [read(p) for p in growth_paths]
    trajectory = []
    best = 0
    for record in lines(paths.history_jsonl_path):
        if not record["metadata"].get("cycle_accepted"):
            continue
        best = max(best, record["tree"]["max_depth_present"])
        costs = growth_cost(record, growth)
        trajectory.append({
            "generation": record["generation"],
            "cycle": record["cycle_index"],
            "operator_active_wall_seconds": seconds(record["timestamp_utc"]),
            "legal_moves_best": best,
            **costs,
            "total_points_best": 36 + best,
            "opened_action_edges": record["metadata"]["tree"]["branch_count"],
            "fully_expanded_nodes": record["tree"].get("num_expanded_nodes"),
            "nodes": record["tree"]["num_nodes"]
            if "num_nodes" in record["tree"]
            else record["tree"].get("num_nodes_total"),
            "native_growth_seconds": record["metadata"]["tree"].get("growth_elapsed_s"),
        })
    assert trajectory
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    states = [
        decode_morpion_state_ref_payload(row["state_ref_payload"]) for row in frozen
    ]
    rounds = []
    dataset_generations = []
    sampling_seen = {"train": set(), "validation": set()}
    sampling_previous = {"train": set(), "validation": set()}
    first_sampled = {}
    previous_predictions = None
    for record in sorted(
        publication_records(state.metadata), key=lambda item: item["generation"]
    ):
        if "accepted_dataset" not in record:
            continue
        dataset = read_proposal(
            paths, record["accepted_dataset"], namespace=DATASET_NAMESPACE
        )
        rows_path = inside(work, dataset["manifest"]["rows_path"])
        assert sha(rows_path) == dataset["rows_sha256"]
        header = load_morpion_supervised_rows_metadata(rows_path)
        sampling = header["canonical_sampling"]
        assert header["dataset_sampling_policy"] == plan["dataset_sampling_policy"]
        coverage = {}
        for split in ("train", "validation"):
            positions = [p for p in sampling["positions"] if p["split"] == split]
            keys = {p["canonical_sha256"] for p in positions}
            assert (
                not keys & sampling_seen["validation" if split == "train" else "train"]
            )
            for key in keys:
                first_sampled.setdefault(key, record["generation"])
            coverage[split] = dict(
                cumulative_distinct=len(sampling_seen[split] | keys),
                new_distinct=len(keys - sampling_seen[split]),
                retained_from_previous=len(keys & sampling_previous[split]),
                turnover_fraction=len(keys - sampling_previous[split]) / len(keys)
                if keys
                else None,
                source_age_generations=distribution([
                    p["age_generations"]
                    for p in positions
                    if p["age_generations"] is not None
                ]),
                generations_since_first_sample=distribution([
                    record["generation"] - first_sampled[k] for k in keys
                ]),
            )
            sampling_seen[split].update(keys)
            sampling_previous[split] = keys
        dataset_generations.append(
            dict(
                generation=record["generation"],
                consumed_by_training="accepted_training" in record,
                sampling=sampling,
                history=coverage,
            )
        )
        if "accepted_training" not in record:
            continue
        proposal = read_proposal(
            paths, record["accepted_training"], namespace=TRAINING_NAMESPACE
        )
        identities = []
        for row in iter_morpion_supervised_rows_from_path(rows_path):
            raw = row.metadata["value_supervision_evidence"]
            identities.append([
                canonical_identity(row),
                row.target_value,
                row.is_exact,
                raw["certified_lower"],
            ])
        overlap = frozen_ids.intersection(item[0] for item in identities)
        content_sha256 = hashlib.sha256(
            json.dumps(identities, separators=(",", ":")).encode()
        ).hexdigest()
        model_info = proposal["models"]["mlp_10"]
        bundle = inside(work, model_info["path"])
        assert artifact_digest(bundle) == model_info["sha256"]
        manifest = read(bundle / "morpion_manifest.json")
        metadata = manifest["metadata"]
        assert metadata["value_supervision"]["policy"] == plan["supervision"]
        evaluator = load_morpion_evaluator_from_model_bundle(bundle)
        predictions = []
        # Bypass the terminal detector: this is direct NN calibration, not exact search evaluation.
        with torch.no_grad():
            for position in states:
                inputs = evaluator.input_converter.state_to_model_input_tensors(
                    position
                )
                predictions.append(float(evaluator.regressor(*inputs).reshape(-1)[0]))
        rounds.append({
            "sampling": sampling,
            "sampling_history": coverage,
            "generation": record["generation"],
            "bundle": model_info,
            "dataset_content_sha256": content_sha256,
            "continuation": metadata["continuation"],
            "supervision_diagnostics": metadata.get("supervision_diagnostics"),
            "complete_graph": header["supervision_evidence_summary"],
            "selection": proposal["status"],
            "frozen": frozen_metrics(frozen, predictions),
            "frozen_predictions": predictions,
            "frozen_prediction_drift": distribution([
                a - b for a, b in zip(predictions, previous_predictions, strict=True)
            ])
            if previous_predictions is not None
            else None,
            "frozen_state_overlap_with_dataset": sorted(overlap),
        })
        previous_predictions = predictions
    assert rounds
    # Candidate parent digests are receipts from the native Adam initialization, independent per arm.
    for previous, current in itertools.pairwise(rounds):
        assert (
            current["continuation"]["starting_weights_sha256"]
            == previous["continuation"]["final_weights_sha256"]
        )
        assert (
            current["continuation"]["starting_optimizer_step_count"]
            == previous["continuation"]["final_optimizer_step_count"]
        )
        assert current["continuation"]["optimizer_state_loaded"]
    if smoke:
        assert len(rounds) >= 2 and len(sessions) >= 2, (
            "Smoke needs two accepted training rounds and a cold resume"
        )
        assert state.metadata["continuous_pipeline_v1"]["incumbent_epoch"] > 0, (
            "No model activation observed"
        )
        assert state.metadata["atomic_reevaluation"]["accepted_cursor"] is not None, (
            "No reevaluation coverage observed"
        )
    assert sha(paths.run_state_path) == initial_state_hash, (
        "Run changed during offline observation"
    )
    milestones = {
        str(score): next(
            (r for r in trajectory if r["legal_moves_best"] >= score), None
        )
        for score in (50, 60, 70, 75, 80, 85, 90)
    }
    leaderboard = work / "leaderboard.jsonl"
    if not leaderboard.exists():
        leaderboard = work.parent / "leaderboard.jsonl"
    solutions = lines(leaderboard) if leaderboard.exists() else []
    solution_ids = {row["state_fingerprint"] for row in solutions}
    write(
        output,
        {
            "plan": plan,
            "observer_source_sha256": sha(Path(__file__)),
            "growth_evidence": {str(p.relative_to(work)): sha(p) for p in growth_paths},
            "growth_cost_scope": "completed measured attempts before each committed boundary, including retries; interrupted work without a measurement is unavailable",
            "retained_solutions": {
                "count": len(solutions),
                "unique_fingerprints": len(solution_ids),
                "entries": solutions,
                "scope": "native retained leaderboard, not every terminal reached",
            },
            "run_state_sha256": initial_state_hash,
            "generation_publications": publication_records(state.metadata),
            "cohort_sha256": sha(cohort_path),
            "trajectory": trajectory,
            "milestones_observed_at_cycle_end": milestones,
            "rounds": rounds,
            "dataset_generations": dataset_generations,
            "reevaluation": {
                key: state.metadata.get(key)
                for key in (
                    "atomic_reevaluation",
                    "checkpoint_bound_reevaluation_v1",
                    "continuous_pipeline_v1",
                )
            },
            "operator_active_wall_seconds": sum(
                s["finished_unix"] - s["started_unix"] for s in sessions
            ),
            "scope": "cycle-end legal lower-bound observations; opened edges are not expansion calls; frozen cohort is retrospective and may overlap visited states",
            "smoke_gate": smoke,
        },
    )


def compare(reports: list[Path], output: Path) -> None:
    """Use common observed costs; never select a loss from its training objective."""
    loaded = [read(path) for path in reports]
    pairs = []
    for seed in sorted({report["plan"]["seed"] for report in loaded}):
        by_arm = {
            report["plan"]["arm"]: report
            for report in loaded
            if report["plan"]["seed"] == seed
        }
        for control, candidate in (
            ("A1", "D1"),
            ("A2", "D2"),
            ("A1", "A2"),
            ("D1", "D2"),
        ):
            if control not in by_arm or candidate not in by_arm:
                continue
            a, d = by_arm[control], by_arm[candidate]
            assert a.get("observer_source_sha256") == d.get("observer_source_sha256")
            assert (
                a["plan"]["commit"] == d["plan"]["commit"]
                and a["plan"]["tree"] == d["plan"]["tree"]
            )
            assert a["plan"]["budget"] == d["plan"]["budget"]
            assert (
                a["plan"]["dataset_sampling_policy"]
                == d["plan"]["dataset_sampling_policy"]
            )
            first = [x["rounds"][0]["continuation"] for x in (a, d)]
            assert (
                a["rounds"][0]["dataset_content_sha256"]
                == d["rounds"][0]["dataset_content_sha256"]
            ), "Paired first training population differs before learned-policy effects"
            assert (
                first[0]["starting_weights_sha256"]
                == first[1]["starting_weights_sha256"]
            )
            assert all(
                x["starting_optimizer_step_count"] == 0
                and not x["optimizer_state_loaded"]
                for x in first
            )
            costs = {}
            for key, ticks in (
                ("opened_action_edges", (25000, 50000, 75000, 90000, 100000, 150000)),
                ("native_growth_steps", (32, 64, 128, 256)),
                ("operator_active_wall_seconds", (900, 1800, 3600, 7200, 14400)),
            ):
                costs[key] = []
                common = min(x["trajectory"][-1][key] for x in (a, d))
                for tick in (*[t for t in ticks if t < common], common):
                    last = [
                        next(
                            (r for r in reversed(x["trajectory"]) if r[key] <= tick),
                            None,
                        )
                        for x in (a, d)
                    ]
                    if all(row is not None for row in last):
                        costs[key].append({
                            "budget": tick,
                            "control": last[0],
                            "candidate": last[1],
                            "candidate_minus_control_moves": last[1]["legal_moves_best"]
                            - last[0]["legal_moves_best"],
                        })
            pairs.append({
                "seed": seed,
                "control": control,
                "candidate": candidate,
                "matched_costs": costs,
                "mature_pair": all(
                    x["trajectory"][-1]["opened_action_edges"] >= 90000
                    and len(x["rounds"]) >= 12
                    for x in (a, d)
                ),
            })
    assert pairs
    write(
        output,
        {
            "inputs": {str(path): sha(path) for path in reports},
            "pairs": pairs,
            "interpretation": "descriptive paired observations; milestones are interval-censored at cycle boundaries; apply README criteria, never pick a winner from MSE",
        },
    )


def main() -> None:
    """Run one external observation action without touching a search workspace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "observe", "compare"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reports", type=Path, nargs="+")
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    runtime = (
        args.runtime.resolve() if args.runtime else Path(__file__).resolve().parents[4]
    )
    assert Path(sys.prefix).resolve() == runtime / "env"
    assert not args.output.exists()
    if args.action == "freeze":
        freeze(args.output)
    elif args.action == "compare":
        assert args.reports
        compare(args.reports, args.output)
    else:
        assert args.work is not None and args.cohort is not None
        from chipiron.environments.morpion.bootstrap.bootstrap_args import (
            MorpionBootstrapArgs,
        )
        from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
        from chipiron.environments.morpion.bootstrap.execution_profile import (
            args_with_policy,
            bootstrap_execution,
        )

        work = args.work.resolve()
        config = load_bootstrap_config(work / "bootstrap_config.json")
        configured = args_with_policy(MorpionBootstrapArgs(work_dir=work), config)
        with bootstrap_execution(configured, process_start=True):
            observe(
                work,
                args.cohort.resolve(),
                args.output,
                smoke=args.smoke,
                runtime=runtime,
            )


if __name__ == "__main__":
    main()
