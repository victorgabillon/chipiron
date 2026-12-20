"""Select a disposable reader-cache key without loading a model or a tree."""

import json
import sys
from pathlib import Path


def reader_source(work_dir: Path) -> str:
    """Follow the fixed sweep, not the independently advancing Growth head.

    This is only a cache hint. Native worker admission still authenticates and
    pins its own source. A concurrent acknowledgement may remove a queue file.
    """
    state = json.loads((work_dir / "run_state.json").read_text())
    metadata = state["metadata"]
    transaction = metadata.get("atomic_reevaluation", {})
    cursor = transaction.get("accepted_cursor")
    generation = None
    if (
        transaction.get("schema_version") == 3
        and cursor is not None
        and cursor["next_node_cursor"] is not None
    ):
        generation = cursor["tree_generation"]
    if generation is None and "reevaluation_queue_v1" in metadata:
        for path in sorted(
            (work_dir / "pipeline/reevaluation_queue_v1").glob("*.json")
        ):
            try:
                generation = json.loads(path.read_text())["tree_generation"]
            except FileNotFoundError:
                continue
            break
    if generation is not None:
        for record in metadata["durable_generation_publication_v1"]["generations"]:
            if record["generation"] == generation:
                return str(record["tree_snapshot_path"])
    return str(state["latest_tree_snapshot_path"])


if __name__ == "__main__":
    print(reader_source(Path(sys.argv[1])))
