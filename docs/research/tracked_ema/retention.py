"""Owner-run read-only inventory of retained prediction evidence across committed generations."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any


def sha(data: bytes) -> str:
    """Hash the exact input representation."""
    return hashlib.sha256(data).hexdigest()


def require(ok: bool, message: str) -> None:
    """Stop on changed or unauthenticated input; never repair historical artifacts."""
    if not ok:
        raise ValueError(message)


def inside(root: Path, relative: str) -> Path:
    """Read only files beneath the supplied historical workspace."""
    path = (root / relative).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), "Artifact escaped workspace")
    return path


def main() -> None:
    """Measure logical, allocated and hypothetical compressed sizes without publishing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        not any(args.output.resolve().is_relative_to(w.resolve()) for w in args.work),
        "Report must be outside historical workspaces",
    )
    report: dict[str, Any] = {
        "scope": "Committed prediction evidence, lineage maps and packet files only",
        "compression": "Hypothetical per-file zlib level 6; production JSON is uncompressed",
        "inputs": [],
        "generations": [],
    }
    for work in args.work:
        state_path = work / "run_state.json"
        state_bytes = state_path.read_bytes()
        records = json.loads(state_bytes)["metadata"][
            "durable_generation_publication_v1"
        ]["generations"]
        cumulative = 0
        allocated = 0
        unique: dict[str, int] = {}
        events_seen = set()
        inputs = {state_path: sha(state_bytes)}
        for record in records:
            if "prediction_lineage" not in record:
                continue
            descriptor_path = inside(work, record["descriptor_path"])
            raw_descriptor = descriptor_path.read_bytes()
            require(
                sha(raw_descriptor) == record["descriptor_sha256"], "Descriptor changed"
            )
            descriptor = json.loads(raw_descriptor)
            require(
                descriptor["prediction_lineage"] == record["prediction_lineage"],
                "Lineage binding changed",
            )
            inputs[descriptor_path] = sha(raw_descriptor)
            root = descriptor_path.parent
            inventory = {entry["path"]: entry for entry in descriptor["files"]}
            reference = descriptor["prediction_lineage"]
            require(
                inventory[reference["path"]]["sha256"] == reference["sha256"]
                and inventory[reference["evidence_path"]]["sha256"]
                == reference["evidence_sha256"],
                "Evidence inventory binding changed",
            )
            files = [
                entry
                for entry in descriptor["files"]
                if entry["path"]
                in {"prediction_evidence.json", "prediction_lineage.json"}
                or entry["path"].startswith("prediction_patches/")
            ]
            sizes = {}
            physical = compressed = 0
            evidence: dict[str, Any] = {}
            for entry in files:
                path = inside(root, entry["path"])
                raw = path.read_bytes()
                digest = sha(raw)
                require(
                    digest == entry["sha256"] and len(raw) == entry["size"],
                    "Evidence changed",
                )
                inputs[path] = digest
                sizes[entry["path"]] = len(raw)
                physical += path.stat().st_blocks * 512
                compressed += len(zlib.compress(raw, 6))
                unique[digest] = len(raw)
                if entry["path"] == "prediction_evidence.json":
                    evidence = json.loads(raw)
            events = evidence["events"]
            accepted = evidence["accepted_patch"]
            duplicate = 0
            if accepted is not None and "blend" in accepted:
                matches = [
                    key
                    for key, event in events.items()
                    if event.get("receipt") == accepted["receipt"]
                    and event.get("disposition") == accepted["disposition"]
                    and event.get("blend") == accepted["blend"]
                ]
                if len(matches) == 1:
                    del accepted["blend"]
                    accepted["blend_event"] = matches[0]
                    revised = (
                        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
                    ).encode()
                    duplicate = sizes["prediction_evidence.json"] - len(revised)
            cumulative += sum(sizes.values())
            allocated += physical
            report["generations"].append({
                "work": str(work),
                "generation": record["generation"],
                "retired_payload": "retired_payload_v1" in record,
                "nodes": len(evidence["creation"]),
                "events": len(events),
                "events_already_seen": len(set(events) & events_seen),
                "file_bytes": sizes,
                "logical_bytes": sum(sizes.values()),
                "allocated_bytes": physical,
                "hypothetical_deflate_bytes": compressed,
                "local_reference_saving_bytes": duplicate,
                "cumulative_logical_bytes": cumulative,
                "cumulative_allocated_bytes": allocated,
                "unique_complete_file_bytes": sum(unique.values()),
            })
            events_seen.update(events)
        for path, digest in inputs.items():
            require(sha(path.read_bytes()) == digest, "Input changed during inspection")
            report["inputs"].append({"path": str(path), "sha256": digest})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("Read-only retention report:", args.output)


if __name__ == "__main__":
    main()
