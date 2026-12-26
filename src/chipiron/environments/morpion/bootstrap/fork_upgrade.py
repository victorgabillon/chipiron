"""Explicit compatible-code transition for retained search and prediction origins.

Ordinary resume and fork still require identical installed sources. This adapter
admits the 0.6/0.7/0.8/0.9 Anemone data contract, preserves the foreign evidence verbatim,
and starts new operational authority through the existing fork transaction.
"""

from typing import TYPE_CHECKING, Any

from .derived.provenance import inside
from .generation_publication_io import (
    capsule_path,
    file_digest,
    publication_records,
    read_committed_descriptor,
    read_object,
    require,
    validate_capsule,
)
from .lifecycle_metadata import regular_files, source_identity

CONTRACT = "compatible_search_code_upgrade_v1"
MAX_IMPORT_DEPTH = 8

if TYPE_CHECKING:
    from pathlib import Path

    from .lifecycle_metadata import Metadata


def compatible_producer(recorded: dict[str, Any]) -> None:
    """Version support is explicit; decoder/API identity must remain exact."""
    from .sharded_training_v2 import _producer

    require(isinstance(recorded.get("identity"), dict), "Missing upgrade identity.")
    current = _producer(recorded["identity"])
    packages = recorded.get("packages", {})
    require(isinstance(packages, dict), "Invalid upgrade package identities.")
    require(
        packages.get("algorhino-anemone") in {"0.6.0", "0.7.0", "0.8.0", "0.9.0"}
        and {k: v for k, v in packages.items() if k != "algorhino-anemone"}
        == {k: v for k, v in current["packages"].items() if k != "algorhino-anemone"}
        and {k: v for k, v in recorded.items() if k != "packages"}
        == {k: v for k, v in current.items() if k != "packages"},
        "Unsupported upgrade producer/decoder contract; an explicit migration is required.",
    )


def transition(head: dict[str, Any], reader: Metadata) -> dict[str, Any]:
    """Bind both source revisions without relaxing normal scientific admission."""
    from .sharded_training_v2 import _producer

    old = head["scientific_identity"]["producer"]
    compatible_producer(old)
    require(
        all(
            isinstance(old["identity"].get(key), str)
            and len(old["identity"][key]) == 64
            and all(c in "0123456789abcdef" for c in old["identity"][key])
            for key in ("revision", "anemone_source_sha256")
        ),
        "Missing exact source code identities for upgrade.",
    )
    actual = source_identity(
        old["identity"], reader, changed_packages=frozenset({"chipiron", "anemone"})
    )
    target = _producer({**old["identity"], **actual})
    return {
        "contract": CONTRACT,
        "source_producer": old,
        "target_code": {
            **actual,
            "python_version": old["identity"]["python_version"],
            "torch_version": old["identity"]["torch_version"],
            "packages": target["packages"],
            "api_sha256": target["api_sha256"],
        },
        "scientific_recipe": "inherit_exactly",
        "unaccepted_work": "retain_in_parent_regenerate_in_child",
    }


def evidence_files(
    root: Path, state: Any, *, include_actions: bool = False
) -> set[str]:
    """Retain the head and the model/descriptor closure proving its mixed origins."""
    records = publication_records(state.metadata)
    selected = {"run_state.json", "bootstrap_config.json"}
    for record in records:
        selected.add(record["descriptor_path"])
        descriptor = read_committed_descriptor(root, record)
        capsule = capsule_path(root, record["id"], record["publication_version"])
        if include_actions:
            from .action_comparisons import CHUNK_PATH
            from .action_comparisons import KEY as ACTIONS

            if ACTIONS in descriptor:
                selected.add(str((capsule / CHUNK_PATH).relative_to(root)))
        for pin in descriptor["model_pins"]:
            selected.update(
                str(path.relative_to(root))
                for path in regular_files(inside(capsule, pin["path"]))
            )
        if record["id"] == records[-1]["id"]:
            selected.update(
                str(inside(capsule, entry["path"]).relative_to(root))
                for entry in descriptor["files"]
            )
    # A subsequent upgrade retains the preceding import proof as well. Relative
    # paths remain relative to each nested source, with an explicit depth bound.
    previous = root / "genesis/fork"
    if previous.exists():
        selected.update(str(path.relative_to(root)) for path in regular_files(previous))
    return selected


def imported_source(
    work_dir: Path, reference: dict[str, Any], *, depth: int = 0
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Authenticate the original committed map, never infer origins from a model."""
    from .fork_origin import KEY
    from .run_state import load_bootstrap_run_state

    require(depth < MAX_IMPORT_DEPTH, "Prediction import ancestry bound exceeded.")
    require(
        set(reference) == {"path", "sha256"}
        and reference["path"] == "genesis/fork/origin.json",
        "Invalid prediction import reference.",
    )
    origin_path = inside(work_dir, reference["path"])
    require(
        read_object(work_dir / "bootstrap_config.json")["metadata"].get(KEY)
        == reference,
        "Prediction import is not bound to this workspace's configuration.",
    )
    require(file_digest(origin_path) == reference["sha256"], "Import origin changed.")
    origin = read_object(origin_path)
    from .recipe_transition import CONTRACT as RECIPE_CONTRACT

    require(
        origin.get("upgrade", {}).get("contract") in {CONTRACT, RECIPE_CONTRACT},
        "Prediction import requires an explicit compatible-code transition.",
    )
    source = work_dir / "genesis/fork/evidence"
    state_path = source / "run_state.json"
    require(
        file_digest(state_path) == origin["parent"]["run_state_sha256"]
        and file_digest(source / "bootstrap_config.json")
        == origin["parent"]["config_sha256"],
        "Imported source authority changed.",
    )
    state = load_bootstrap_run_state(state_path)
    head = publication_records(state.metadata)[-1]
    require(
        {k: head[k] for k in ("id", "descriptor_sha256")} == origin["parent"]["head"]
        and head["scientific_identity"]["producer"]
        == origin["upgrade"]["source_producer"],
        "Imported prediction source differs from the accepted cut.",
    )
    compatible_producer(head["scientific_identity"]["producer"])
    descriptor = validate_capsule(source, head)
    if origin["upgrade"]["contract"] == RECIPE_CONTRACT:
        from .recipe_transition import verify_transition

        verify_transition(work_dir, origin, head)
    return source, head, descriptor
