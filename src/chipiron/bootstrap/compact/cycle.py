"""One ordinary learning round composed from shared production coordination.

This adapter supplies game rows, model codecs and scientific operations. Shared
bounded transitions own scheduling/acceptance rules. Anemone owns the graph.
A completed round is one durable scientific unit; failed private work is fenced
and recovery returns to the preceding complete root, never orphan publications.
"""

import io
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any

import torch
from anemone.value_updates import NodeValueUpdate

from chipiron.bootstrap import bounded_transitions as t
from chipiron.bootstrap.attempts import Pending, Resolved, run_attempt
from chipiron.bootstrap.bounded_contract import (
    Accepted,
    Comparison,
    Context,
    ControlRecord,
    Debt,
    Job,
    JobRecord,
    Opportunity,
    Population,
    Ready,
    ReadyRecord,
    Record,
    Ref,
    Reservation,
    Source,
    decode_record,
    record_ref,
    require,
)
from chipiron.bootstrap.coordination import (
    prepared_dataset_roots,
    publish_bytes,
    publish_transition,
    slot_records,
)
from chipiron.bootstrap.identity import object_digest
from chipiron.bootstrap.search_backend import SearchBackend, SearchFactory
from chipiron.learning.selection import best_validation_candidate

from .artifacts import (
    MAX_BYTES,
    is_owned,
    put_bytes,
    put_json,
    read_bytes,
    read_json,
    root_digest,
)
from .learning import (
    Evaluator,
    Trained,
    load_candidate,
    make_model,
    predict_updates,
    publish_candidate,
    train_candidate,
    validation_loss,
)
from .problem import Problem, Row, Settings, holdout, partition

if TYPE_CHECKING:
    from collections.abc import Iterator


def load_evaluator(
    root: Path, ref: Ref, problem: Problem, settings: Settings
) -> Evaluator:
    """Decode the initial weak model or an actually accepted candidate bundle."""
    manifest = read_json(root, ref)
    with torch.random.fork_rng(devices=[]):
        if "candidate" in manifest:
            spec = next(
                c
                for c in settings.candidates
                if c.name == manifest["candidate"]["name"]
            )
            model, _ = load_candidate(
                root, ref, spec, input_size=len(problem.feature_names)
            )
        else:
            require(
                manifest.get("kind") == "weak_incumbent_v1", "Foreign evaluator codec."
            )
            model = make_model(4, input_size=len(problem.feature_names))
            model.load_state_dict(
                torch.load(
                    io.BytesIO(
                        read_bytes(root, Ref.from_metadata(manifest["weights"]))
                    ),
                    weights_only=True,
                    map_location="cpu",
                ),
                strict=True,
            )
    return Evaluator(model, problem)


def initial_evaluator(root: Path, problem: Problem) -> Ref:
    """Use a declared constant +20 incumbent; candidate decisions remain measured."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(1)
        model = make_model(4, input_size=len(problem.feature_names))
        for parameter in model.parameters():
            parameter.zero_()
        last = list(model.modules())[-1]
        assert isinstance(last, torch.nn.Linear) and last.bias is not None
        last.bias.fill_(problem.initial_value)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
    ref = put_bytes(root, buffer.getvalue(), "pt")
    return put_json(root, {"kind": "weak_incumbent_v1", "weights": ref.to_metadata()})


def rows_from_bytes(payload: bytes, problem: Problem) -> tuple[Row, ...]:
    """Read exact exported targets, never synthesize an oracle label."""
    return tuple(problem.decode_row(json.loads(line)) for line in payload.splitlines())


@dataclass(frozen=True)
class Admission:
    """Freeze this cohort's source, rows, incumbent and each accepted parent."""

    job: JobRecord
    ready: ReadyRecord
    rows: Ref
    parents: tuple[tuple[str, Ref | None], ...]
    incumbent: Ref
    proof: Ref


@dataclass
class Bootstrap:
    """Game composition with one graph owner and a complete accepted recovery root."""

    root: Path
    search: SearchBackend
    frame: t.Frame
    incumbent: Ref
    parents: dict[str, Ref | None]
    backend: SearchFactory
    problem: Problem
    settings: Settings
    validation: tuple[Row, ...] = ()
    validation_ref: Ref | None = None
    record_refs: list[Ref] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    pending: list[Ref] = field(default_factory=list)
    applied: list[Ref] = field(default_factory=list)
    recommendation_rng: Random = field(default_factory=lambda: Random(19))
    committed_sha256: str | None = None
    failed: bool = False

    def read_record(self, ref: Ref, context: Context) -> Record:
        """Resolve authenticated coordination records in this exact workspace."""
        record = decode_record(read_json(self.root, ref))
        require(
            record.context == context and record_ref(record) == ref,
            "Changed coordination record.",
        )
        return record

    def records(self) -> dict[Ref, Record]:
        """Use the production bounded closure, excluding historical back-links."""
        return slot_records(self.frame, self.read_record)

    def apply_transition(self, action: t.Transition, cycle: int) -> None:
        """Publish the same transition proposals used by Morpion's owned service."""
        result = publish_transition(
            self.root,
            self.frame,
            t.Boundary(self.frame.context, self.frame.state.revision, cycle),
            action,
            self.records(),
            max_bytes=MAX_BYTES,
        )
        require(isinstance(result, t.Change), f"Bounded operation refused: {result}")
        assert isinstance(result, t.Change)
        require(
            result.displacement is None,
            "Sequential fixture unexpectedly displaced work.",
        )
        self.frame = result.frame
        self.record_refs.extend(record_ref(r) for r in result.records)

    def check_owner(self) -> None:
        """Fence failed work or a changed durable root before acceptance/mutation."""
        require(
            is_owned(self.root),
            "Bootstrap requires exclusive ordinary ownership.",
        )
        require(not self.failed, "Failed incarnation requires cold recovery.")
        require(
            root_digest(self.root) == self.committed_sha256, "Accepted root changed."
        )

    def prepare_dataset(self, cycle: int) -> tuple[ReadyRecord, Ref]:
        """Export and prepare genuine search rows through source/Dataset transitions."""
        observed = self.search.observe(limit=self.settings.observation_limit)
        rows = self.problem.rows(observed)
        if not self.validation:
            self.validation = holdout(rows, self.settings)
            self.validation_ref = put_json(
                self.root, {"rows": [r.payload() for r in self.validation]}
            )
        require(
            all(r in rows for r in self.validation),
            "Frozen validation targets changed.",
        )
        source_ref = put_json(
            self.root,
            {
                "observations": [asdict(r) for r in observed],
                "incumbent": self.incumbent.to_metadata(),
                "cycle": cycle,
            },
        )
        source = Source(
            f"{self.problem.name}-{cycle}",
            cycle,
            source_ref.sha256,
            cycle,
            self.frame.state.incumbent_epoch,
        )
        self.apply_transition(t.Offer(source), cycle)
        proof = put_json(
            self.root,
            {
                "execution": "exclusive_ordinary_bootstrap_v1",
                "cycle": cycle,
                "source": source_ref.to_metadata(),
                "updates_per_candidate": self.settings.updates_per_candidate,
                "max_candidates": len(self.settings.candidates),
            },
        )
        job = JobRecord(
            self.frame.context,
            Job(
                f"dataset-{cycle}",
                "EXTRACT",
                source,
                proof,
                proof,
                proof,
                "ADMITTED",
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )
        self.apply_transition(t.AdmitDataset(job), cycle)
        body = b"".join(
            json.dumps(r.payload(), sort_keys=True).encode() + b"\n" for r in rows
        )
        rows_ref = put_bytes(self.root, body, "jsonl")
        assert self.validation_ref is not None
        dataset = put_json(
            self.root,
            {
                "source": source_ref.to_metadata(),
                "rows": rows_ref.to_metadata(),
                "validation": self.validation_ref.to_metadata(),
            },
        )
        accepted = Accepted(f"dataset-{cycle}", dataset.sha256)
        self.apply_transition(t.BindDataset(job, accepted), cycle)
        assert self.frame.state.dataset_job is not None
        prepared = self.read_record(self.frame.state.dataset_job, self.frame.context)
        assert isinstance(prepared, JobRecord)
        directory = f"pipeline/prepared_inputs_v1/{accepted.descriptor_sha256}"
        entry = f"{directory}/.rows.jsonl.shared-preparation-v1/entry"
        operational_rows = Ref(
            f"{directory}/rows.jsonl", rows_ref.sha256, rows_ref.bytes
        )
        publish_bytes(self.root, operational_rows, body, max_bytes=MAX_BYTES)
        split_body = json.dumps(
            {"validation": [r.payload() for r in self.validation]}, sort_keys=True
        ).encode()
        split_blob = put_bytes(self.root, split_body, "json")
        split = Ref(f"{entry}/split.json", split_blob.sha256, split_blob.bytes)
        publish_bytes(self.root, split, split_body, max_bytes=MAX_BYTES)
        completion = put_json(
            self.root,
            {
                "rows": operational_rows.to_metadata(),
                "split": split.to_metadata(),
                "codec": self.problem.codec + ":rows",
            },
        )
        complete = Ref(f"{entry}/complete.json", completion.sha256, completion.bytes)
        publish_bytes(
            self.root, complete, read_bytes(self.root, completion), max_bytes=MAX_BYTES
        )
        ready = ReadyRecord(
            self.frame.context,
            Ready(
                accepted,
                source,
                rows_ref,
                operational_rows,
                self.frame.context.config_sha256,
                complete,
                split,
                (("split.json", split),),
                job.payload.id,
            ),
        )
        self.apply_transition(t.PublishReady(prepared, ready), cycle)
        return ready, dataset

    @contextmanager
    def admit_training(
        self, ready: ReadyRecord, cycle: int
    ) -> Iterator[Pending[Admission] | Resolved[Ref]]:
        """Freeze current bindings under the outer ordinary owner."""
        self.check_owner()
        parents = tuple(self.parents.items())
        proof = put_json(
            self.root,
            {
                "parents": {
                    n: None if r is None else r.to_metadata() for n, r in parents
                },
                "incumbent": self.incumbent.to_metadata(),
                "ready": record_ref(ready).to_metadata(),
                "cycle": cycle,
            },
        )
        job = JobRecord(
            self.frame.context,
            Job(
                f"train-{cycle}",
                "TRAIN",
                ready.payload.source,
                proof,
                proof,
                proof,
                "ADMITTED",
                ready.payload.accepted_dataset,
                record_ref(ready),
                proof,
                f"cohort-{cycle}",
                cycle,
                None,
            ),
        )
        self.apply_transition(t.AdmitCohort(job, ready, len(self.validation)), cycle)
        yield Pending(
            Admission(
                job, ready, ready.payload.accepted_rows, parents, self.incumbent, proof
            )
        )

    def compute_training(self, admission: Admission) -> tuple[Trained, ...]:
        """Use the selected immutable population and each individual accepted parent."""
        rows = rows_from_bytes(read_bytes(self.root, admission.rows), self.problem)
        training = partition(rows, self.validation)
        require(bool(training), "No disjoint training population.")
        return tuple(
            train_candidate(
                self.root,
                spec,
                dict(admission.parents)[spec.name],
                training,
                self.validation,
                updates=self.settings.updates_per_candidate,
                input_size=len(self.problem.feature_names),
            )
            for spec in self.settings.candidates
        )

    def publish_training(
        self, admission: Admission, trained: tuple[Trained, ...]
    ) -> Ref:
        """Publish the whole cohort before granting acceptance to either candidate."""
        candidates = {
            spec.name: publish_candidate(self.root, result).to_metadata()
            for spec, result in zip(self.settings.candidates, trained, strict=True)
        }
        return put_json(
            self.root,
            {
                "admission": admission.proof.to_metadata(),
                "job": record_ref(admission.job).to_metadata(),
                "rows": admission.rows.to_metadata(),
                "candidates": candidates,
            },
        )

    def accept_training(self, reference: Ref) -> Ref:
        """Revalidate rows, latest own parents and incumbent, then accept the cohort."""
        self.check_owner()
        result = read_json(self.root, reference)
        admission = read_json(self.root, Ref.from_metadata(result["admission"]))
        require(
            admission["parents"]
            == {
                n: None if r is None else r.to_metadata()
                for n, r in self.parents.items()
            },
            "Stale candidate parents.",
        )
        require(
            admission["incumbent"] == self.incumbent.to_metadata(), "Stale incumbent."
        )
        job = self.read_record(Ref.from_metadata(result["job"]), self.frame.context)
        assert isinstance(job, JobRecord)
        require(
            job.payload.claim == Ref.from_metadata(result["admission"]),
            "Changed training admission.",
        )
        assert job.payload.ready is not None
        ready = self.read_record(job.payload.ready, self.frame.context)
        assert isinstance(ready, ReadyRecord)
        require(
            ready.payload.accepted_rows == Ref.from_metadata(result["rows"]),
            "Changed training rows.",
        )
        rows = rows_from_bytes(
            read_bytes(self.root, ready.payload.accepted_rows), self.problem
        )
        training = partition(rows, self.validation)
        candidates = {
            name: Ref.from_metadata(value)
            for name, value in result["candidates"].items()
        }
        require(set(candidates) == set(self.parents), "Incomplete candidate cohort.")
        losses = {}
        for spec in self.settings.candidates:
            ref = candidates[spec.name]
            model, _ = load_candidate(
                self.root, ref, spec, input_size=len(self.problem.feature_names)
            )
            manifest = read_json(self.root, ref)
            require(
                manifest["training_population"]
                == object_digest([r.payload() for r in training])
                and manifest["validation_population"]
                == object_digest([r.payload() for r in self.validation])
                and manifest["training_count"] == len(training)
                and manifest["validation_count"] == len(self.validation),
                "Changed training or common validation population.",
            )
            expected_parent = admission["parents"][spec.name]
            require(
                manifest["parent"] == expected_parent,
                "Candidate parent binding changed.",
            )
            if expected_parent is not None:
                previous = read_json(self.root, Ref.from_metadata(expected_parent))
                require(
                    manifest["before"]
                    == {k: previous[k] for k in ("weights", "adam", "steps")}
                    and manifest["rng_before"] == previous["rng_after"],
                    "Candidate did not continue its own accepted optimizer/RNG history.",
                )
            measured = validation_loss(model, self.validation)
            require(
                measured == manifest["validation_loss"], "Validation evidence changed."
            )
            losses[spec.name] = measured
        winner = best_validation_candidate(losses)
        assert (
            job.payload.round_number is not None
            and job.payload.accepted_dataset is not None
        )
        cycle = job.payload.round_number
        accepted = Accepted(f"training-{cycle}", reference.sha256)
        opportunity = ControlRecord(
            self.frame.context,
            Opportunity(
                f"promotion-{cycle}",
                accepted,
                job.payload.source.generation,
                cycle,
                winner,
                candidates[winner],
                job.payload.accepted_dataset,
                Debt(f"promotion-{cycle}", cycle),
            ),
        )
        self.apply_transition(t.AcceptCohort(job, accepted, opportunity, None), cycle)
        self.parents.update(candidates)
        return reference

    def compare_and_activate(self, ready: ReadyRecord, cycle: int) -> dict[str, Any]:
        """Reserve, evaluate, verify and resolve the real common-population comparison."""
        assert (
            self.frame.state.pending_promotion is not None
            and self.validation_ref is not None
        )
        opportunity_ref = self.frame.state.pending_promotion
        opportunity = self.read_record(opportunity_ref, self.frame.context)
        assert isinstance(opportunity, ControlRecord) and isinstance(
            opportunity.payload, Opportunity
        )
        population = ControlRecord(
            self.frame.context,
            Population(
                ready.payload.accepted_dataset,
                self.validation_ref.sha256,
                ready.payload.split.sha256,
                len(self.validation),
                self.validation_ref,
            ),
        )
        from chipiron.bootstrap.coordination import put_record

        population_ref = put_record(self.root, population, max_bytes=MAX_BYTES)
        self.record_refs.append(population_ref)
        reservation = ControlRecord(
            self.frame.context,
            Reservation(
                opportunity_ref,
                self.incumbent,
                population_ref,
                None,
                None,
                None,
                None,
                "RESERVED",
            ),
        )
        self.apply_transition(t.ReservePromotion(reservation), cycle)
        proof = put_json(
            self.root, {"reservation": record_ref(reservation).to_metadata()}
        )
        comparison_job = JobRecord(
            self.frame.context,
            Job(
                f"compare-{cycle}",
                "COMPARE",
                ready.payload.source,
                proof,
                proof,
                proof,
                "ADMITTED",
                ready.payload.accepted_dataset,
                record_ref(ready),
                proof,
                f"cohort-{cycle}",
                cycle,
                opportunity_ref.sha256,
            ),
        )
        self.apply_transition(t.StartComparison(reservation, comparison_job), cycle)
        assert self.frame.state.reserved_promotion is not None
        comparing = self.read_record(
            self.frame.state.reserved_promotion, self.frame.context
        )
        assert isinstance(comparing, ControlRecord)
        candidate = load_evaluator(
            self.root, opportunity.payload.candidate, self.problem, self.settings
        )
        incumbent = load_evaluator(
            self.root, self.incumbent, self.problem, self.settings
        )
        candidate_loss = validation_loss(candidate.model, self.validation)
        incumbent_loss = validation_loss(incumbent.model, self.validation)
        decision = Comparison(
            opportunity_ref.sha256,
            proof,
            opportunity.payload.candidate,
            self.incumbent,
            population_ref,
            candidate_loss,
            incumbent_loss,
            "promote" if candidate_loss < incumbent_loss else "retain",
            "incumbent_on_equal_else_candidate_name",
        )
        comparison = ControlRecord(self.frame.context, decision)
        self.apply_transition(t.VerifyComparison(comparing, comparison), cycle)
        assert self.frame.state.reserved_promotion is not None
        verified = self.read_record(
            self.frame.state.reserved_promotion, self.frame.context
        )
        assert isinstance(verified, ControlRecord)
        promoted = decision.decision == "promote"
        if promoted:
            require(
                not self.pending, "Old-model reevaluation must drain before activation."
            )
            before = self.search.observe(limit=self.settings.observation_limit)
            self.search.switch(candidate.predict)
            require(
                self.search.observe(limit=self.settings.observation_limit) == before,
                "Future-only switch mutated historical observations.",
            )
            self.incumbent = opportunity.payload.candidate
        self.apply_transition(t.ResolvePromotion(verified, comparison, promoted), cycle)
        return {
            "candidate": opportunity.payload.candidate_name,
            "candidate_loss": candidate_loss,
            "incumbent_loss": incumbent_loss,
            "promoted": promoted,
        }

    def enqueue_reevaluation(self) -> Ref:
        """Publish ordered predictions against the current graph and evaluator."""
        self.check_owner()
        updates = predict_updates(
            load_evaluator(self.root, self.incumbent, self.problem, self.settings),
            self.search.prediction_inputs(limit=self.settings.observation_limit),
        )
        ref = put_json(
            self.root,
            {
                "incumbent": self.incumbent.to_metadata(),
                "epoch": self.frame.state.incumbent_epoch,
                "source": self.search.fingerprint(),
                "sequence": len(self.applied) + len(self.pending),
                "updates": [asdict(update) for update in updates],
            },
        )
        require(
            ref not in self.pending and ref not in self.applied,
            "Duplicate reevaluation.",
        )
        self.pending.append(ref)
        return ref

    def apply_reevaluation(self, ref: Ref) -> dict[str, Any]:
        """Accept each queued prediction batch once, preserving exact native values."""
        self.check_owner()
        require(
            ref in self.pending and ref not in self.applied,
            "Duplicate or unadmitted reevaluation.",
        )
        payload = read_json(self.root, ref)
        require(
            payload["incumbent"] == self.incumbent.to_metadata()
            and payload["epoch"] == self.frame.state.incumbent_epoch,
            "Stale reevaluation model.",
        )
        require(
            payload["source"] == self.search.fingerprint(),
            "Stale reevaluation graph.",
        )
        before = self.search.observe(limit=self.settings.observation_limit)[
            0
        ].effective_value_scalar
        metrics = (
            self.search.apply(
                tuple(NodeValueUpdate(**value) for value in payload["updates"])
            )
            if payload["updates"]
            else {"applied": 0, "ancestors": 0}
        )
        self.pending.remove(ref)
        self.applied.append(ref)
        return {
            **metrics,
            "root_before": before,
            "root_after": self.search.observe(limit=self.settings.observation_limit)[
                0
            ].effective_value_scalar,
        }

    def run_round(self) -> dict[str, Any]:
        """Run one complete admitted interaction on the same mutable search graph."""
        self.check_owner()
        try:
            for ref in tuple(self.pending):
                self.apply_reevaluation(ref)
            cycle = self.frame.state.last_accepted_round + 1
            require(
                cycle <= self.settings.rounds,
                "Configured learning rounds are complete.",
            )
            probe = Random()
            probe.setstate(self.recommendation_rng.getstate())
            before_action = self.search.recommendation(probe)
            ready, dataset = self.prepare_dataset(cycle)
            result = run_attempt(
                admission=self.admit_training(ready, cycle),
                compute=self.compute_training,
                publish=self.publish_training,
                accept=self.accept_training,
            )
            comparison = self.compare_and_activate(ready, cycle)
            probe.setstate(self.recommendation_rng.getstate())
            after_activation = self.search.recommendation(probe)
            patch = self.enqueue_reevaluation()
            update = self.apply_reevaluation(patch)
            before_growth = len(
                self.search.observe(limit=self.settings.observation_limit)
            )
            self.search.grow(self.settings.growth_steps_per_round)
            require(
                not prepared_dataset_roots(self.records().values()),
                "Consumed work retained a reader slot.",
            )
            evidence = {
                "round": cycle,
                "dataset": dataset.to_metadata(),
                "training": result.to_metadata(),
                "comparison": comparison,
                "reevaluation": update,
                "patch": patch.to_metadata(),
                "nodes_before_growth": before_growth,
                "nodes_after_growth": len(
                    self.search.observe(limit=self.settings.observation_limit)
                ),
                "recommendation_before": before_action,
                "recommendation_after_activation": after_activation,
                "recommendation_after_growth": self.search.recommendation(
                    self.recommendation_rng
                ),
            }
            self.history.append(evidence)
        except BaseException:
            self.failed = True
            raise
        return evidence
