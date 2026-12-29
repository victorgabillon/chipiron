"""Bounded accepted Training views shared by historical and live dashboards."""

import re
from typing import TYPE_CHECKING, Any

from .formatting import object_mapping as mapping
from .performance_evidence import MAX_ATTEMPTS
from .performance_timeline import number

if TYPE_CHECKING:
    from .performance_evidence import EvidenceReader

_ID = re.compile(r"[0-9a-f]{32}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _accepted_records(state: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Use selected authority records, never discover acceptance from directories."""
    metadata = mapping(state.get("metadata"))
    records = mapping(metadata.get("durable_generation_publication_v1")).get(
        "generations", []
    )
    live = mapping(metadata.get("live_checkpoint_v1"))
    sources = live.get("sources", []) if live.get("mode") == "live" else []
    result = []
    for items, is_live in ((records, False), (sources, True)):
        for item in items if isinstance(items, list) else []:
            record = mapping(item)
            generation = (
                mapping(record.get("source")).get("generation")
                if is_live
                else record.get("generation")
            )
            if isinstance(generation, int) and not isinstance(generation, bool):
                result.append((generation, record))
    return result


def load_accepted_training(
    reader: EvidenceReader,
    state: dict[str, Any],
    inherited_attempts: set[str],
) -> tuple[dict[str, Any], ...]:
    """Return original statuses plus provenance, authenticated by selected references.

    This is metadata inspection, not model loading or scientific revalidation.
    Caller supplies one coherent live or durable state snapshot and inherited IDs
    from the selected recovery cut, not the failed parent's later live endpoint.
    """
    references: dict[str, tuple[int, str]] = {}
    conflicts: set[str] = set()
    for generation, record in _accepted_records(state):
        ref = mapping(record.get("accepted_training"))
        if not ref:
            continue
        attempt, digest = ref.get("attempt_id"), ref.get("descriptor_sha256")
        if (
            not isinstance(attempt, str)
            or not _ID.fullmatch(attempt)
            or not isinstance(digest, str)
            or not _SHA.fullmatch(digest)
        ):
            reader.warnings.append("Malformed accepted Training reference")
            continue
        identity = (generation, digest)
        if attempt in references and references[attempt] != identity:
            conflicts.add(attempt)
            reader.warnings.append(f"Conflicting accepted Training reference {attempt}")
        references[attempt] = identity
    ordered = sorted(references.items(), key=lambda item: (item[1][0], item[0]))
    if len(ordered) > MAX_ATTEMPTS:
        reader.warnings.append(
            f"Only latest {MAX_ATTEMPTS} accepted Training rounds retained in view"
        )
    result = []
    for attempt, (generation, digest) in ordered[-MAX_ATTEMPTS:]:
        if attempt in conflicts:
            continue
        path = (
            reader.root / "training_publications_v1/objects" / attempt / "proposal.json"
        )
        proposal = reader.read(path, digest=digest)
        admission = mapping(proposal.get("admission"))
        status = mapping(proposal.get("status"))
        if (
            not proposal
            or admission.get("attempt_id") != attempt
            or admission.get("generation") != generation
            or status.get("generation") != generation
            or status.get("status") != "done"
        ):
            reader.warnings.append(
                f"Generation {generation}: accepted Training evidence missing or inconsistent"
            )
            continue
        metadata = mapping(status.get("metadata"))
        cohort = mapping(metadata.get("learned_cohort_v1"))
        round_number = admission.get("round_number", cohort.get("round_number"))
        if round_number is not None and (
            not isinstance(round_number, int)
            or isinstance(round_number, bool)
            or round_number <= 0
            or cohort.get("round_number", round_number) != round_number
        ):
            reader.warnings.append(
                f"Generation {generation}: inconsistent learning round"
            )
            continue
        timing = mapping(metadata.get("round_performance"))
        result.append({
            **status,
            "_dashboard": {
                "run": str(reader.root),
                "attempt_id": attempt,
                "descriptor_sha256": digest,
                "learning_round": round_number,
                "started_unix_s": number(timing.get("started_unix_s")),
                "finished_unix_s": number(timing.get("finished_unix_s")),
                "updated_at_utc": status.get("updated_at_utc"),
                "models": mapping(proposal.get("models")),
                "source": str(path.relative_to(reader.root)),
                "dataset": mapping(admission.get("dataset")),
                "inherited": attempt in inherited_attempts,
                "evidence_status": "accepted",
            },
        })
    return tuple(result)
