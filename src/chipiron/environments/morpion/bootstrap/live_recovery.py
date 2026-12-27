"""Authenticate a declared hourly recovery closure and original remaining credit.

Only run_state.json is recovery authority. The caller owns Growth, has fenced all
old participants, and supplies domain validation of COMPLETE scientific state.
File hashes alone do not prove graph/model/Adam/queue/RNG coherence. This module
neither constructs a cut nor restores a component in isolation or repairs credit.
"""

import hashlib
import json
import math
from dataclasses import asdict
from typing import TYPE_CHECKING

from . import managed_sessions
from .continuous_contract import Ref
from .continuous_publication import reference
from .derived.provenance import inside
from .generation_publication_io import artifact_stat_identity, object_digest, require
from .run_state import MorpionBootstrapRunState, _run_state_from_dict

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .bootstrap_paths import MorpionBootstrapPaths
    from .config import MorpionBootstrapConfig

KEY = "live_checkpoint_v1"


def _check_declared_closure(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> dict[Path, dict[str, tuple[int, ...]]]:
    """Check every declared byte and coverage of the root's explicit payloads."""
    mode = state.metadata.get(KEY)
    require(
        isinstance(mode, dict) and mode.get("mode") == "live",
        "Not a live recovery cut.",
    )
    assert isinstance(mode, dict)
    raw = mode.get("closure")
    require(isinstance(raw, list) and bool(raw), "Missing complete recovery closure.")
    assert isinstance(raw, list)
    refs = [Ref.from_metadata(item) for item in raw]
    names = [ref.path for ref in refs]
    require(names == sorted(set(names)), "Recovery closure must be sorted and unique.")
    require("run_state.json" not in names, "Recovery root cannot include itself.")
    fences = {}
    for ref in refs:
        target = inside(paths.work_dir, ref.path)
        fences[target] = artifact_stat_identity(target)
        require(
            reference(paths, inside(paths.work_dir, ref.path)) == ref,
            "Recovery dependency bytes changed.",
        )
    require(
        state.latest_runtime_checkpoint_path is not None,
        "Recovery cut has no native checkpoint.",
    )
    artifacts = [
        state.latest_runtime_checkpoint_path,
        state.latest_tree_snapshot_path,
        state.latest_rows_path,
        *(state.latest_model_bundle_paths or {}).values(),
    ]
    declared = set(names)
    for relative in artifacts:
        if relative is None:
            continue
        path = inside(paths.work_dir, relative)
        fences.setdefault(path, artifact_stat_identity(path))
        candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
        found = False
        for candidate in candidates:
            checked = inside(paths.work_dir, paths.relative_to_work_dir(candidate))
            if checked.is_file():
                found = True
                require(
                    paths.relative_to_work_dir(checked) in declared,
                    "Recovery closure omits a root payload.",
                )
        require(found, "Empty recovery payload.")
    return fences


def validate_recovery_closure(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    validate_scientific: Callable[[MorpionBootstrapRunState], None],
) -> None:
    """Authenticate a prepared cut before C synchronizes and commits its root.

    C builds the inline closure using existing ``continuous_publication.reference``
    over the COMPLETE materialized dependency set. This function never discovers
    that set, writes a manifest, commits authority or requires an inactive session.
    Caller holds the frozen barrier and immutable artifact ownership through commit.
    """
    identity = object_digest(asdict(state))
    fences = _check_declared_closure(paths, state)
    validate_scientific(state)
    require(
        object_digest(asdict(state)) == identity,
        "Scientific validator mutated selected recovery state.",
    )
    require(
        all(artifact_stat_identity(path) == before for path, before in fences.items()),
        "Recovery dependency changed during validation.",
    )


def load_recovery_owned(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    *,
    validate_scientific: Callable[[MorpionBootstrapRunState], None],
    expected_root_sha256: str | None = None,
) -> tuple[MorpionBootstrapRunState, float]:
    """Return the checked durable cut and proven credit, without changing either.

    ``validate_scientific`` must check the actual graph, every candidate's matching
    Adam/parents, datasets, queue/cursor, RNG and scheduling dependencies. It must
    reject omitted semantic dependencies, not merely trust the declared list.
    Caller remains responsible for all-participant fencing and restoring this
    entire returned closure before new admission. Uncertain accounting refuses.
    """
    root = inside(paths.work_dir, paths.relative_to_work_dir(paths.run_state_path))
    raw = root.read_bytes()
    require(
        expected_root_sha256 is None
        or hashlib.sha256(raw).hexdigest() == expected_root_sha256,
        "Recovery root differs from selected authority.",
    )
    state = _run_state_from_dict(json.loads(raw))
    identity = object_digest(asdict(state))
    fences = _check_declared_closure(paths, state)
    validate_scientific(state)
    require(
        object_digest(asdict(state)) == identity,
        "Scientific validator mutated selected recovery state.",
    )
    summary = managed_sessions.inspect(paths, config, state)
    require(
        summary is not None
        and summary["status"] in {"ready", "paused", "admitted-not-launched"},
        "Recovery requires proven original remaining credit; explicit recovery required.",
    )
    assert summary is not None
    authorized, consumed = summary["authorized_seconds"], summary["consumed_seconds"]
    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in (authorized, consumed)
        )
        and authorized - consumed >= 1,
        "Original managed credit is invalid or exhausted.",
    )
    require(
        all(artifact_stat_identity(path) == before for path, before in fences.items()),
        "Recovery dependency changed during validation.",
    )
    require(
        object_digest(asdict(state)) == identity, "Recovery accounting mutated state."
    )
    require(root.read_bytes() == raw, "Recovery root changed during validation.")
    return state, float(authorized - consumed)
