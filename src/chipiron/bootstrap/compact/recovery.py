"""Game semantic closure over the shared durable publication/recovery operations."""

import hashlib
import json
import sys
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from chipiron.bootstrap import bounded_transitions as t
from chipiron.bootstrap.artifact_io import atomic_json, sync_checkpoint
from chipiron.bootstrap.bounded_contract import Context, Ref, State, require
from chipiron.bootstrap.coordination import file_reference
from chipiron.bootstrap.identity import object_digest
from chipiron.bootstrap.lifecycle import select_action
from chipiron.bootstrap.recovery import verify_file_closure

from .artifacts import MAX_BYTES, ROOT_NAME, read_bytes, read_json, root_digest
from .artifacts import ownership as ownership  # pylint: disable=useless-import-alias,unused-import
from .cycle import Bootstrap, initial_evaluator, load_evaluator
from .learning import load_candidate

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from chipiron.bootstrap.search_backend import SearchFactory

    from .problem import Problem, Settings


def recipe(
    problem: Problem, settings: Settings, backend: SearchFactory
) -> dict[str, Any]:
    """Bind declared science and executable sources; historic roots remain immutable."""
    package = Path(__file__).parents[2]
    sources = [
        *problem.sources,
        *(package / "bootstrap").rglob("*.py"),
        *(package / "learning").rglob("*.py"),
    ]
    return {
        "schema": "compact_bootstrap_v2",
        "game": problem.name,
        "codec": problem.codec,
        "objective": problem.objective,
        "backend": backend.identity,
        "nonterminal_transform": "(1/0.99999999)**tree_depth",
        "root": list(problem.root_identity),
        "settings": json.loads(json.dumps(asdict(settings))),
        "features": list(problem.feature_names),
        "initial_value": problem.initial_value,
        "targets": "proved_effective_search_values",
        "loss": "MSE",
        "reevaluation": "unresolved_frontier_replace",
        "activation": "future_only",
        "alias_cache_order": "native_key_then_lexical_branch",
        "execution": {
            "device": "cpu",
            "dtype": "float32",
            "intra_op": 1,
            "inter_op": 1,
            "python": list(sys.version_info[:3]),
        },
        "dependencies": {
            name: version(name)
            for name in (
                "algorhino-anemone",
                "algorhino-coral",
                "atomheart",
                "valanga",
                "torch",
            )
        },
        "source_sha256": {
            p.relative_to(package).as_posix(): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in sorted(sources)
        },
    }


def fresh(
    root: Path, *, problem: Problem, settings: Settings, backend: SearchFactory
) -> Bootstrap:
    """Initialize an empty owned workspace, grow partially and save its genesis."""
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "Compact Bootstrap requires explicit CPU thread settings 1/1.",
    )
    empty = not any(p.name != ".owner.lock" for p in root.iterdir())
    select_action(mode="fresh", empty=empty, committed=False, terminal=False)
    incumbent = initial_evaluator(root, problem)
    search = backend.fresh(load_evaluator(root, incumbent, problem, settings).predict)
    require(
        search.observe(limit=settings.observation_limit)[0].state_ref_payload
        == problem.root_identity,
        "Search root disagrees with problem identity.",
    )
    search.grow(settings.initial_growth_steps)
    run = Bootstrap(
        root,
        search,
        t.initialize(
            object_digest(uuid.uuid4().hex),
            object_digest(recipe(problem, settings, backend)),
        ),
        incumbent,
        {c.name: None for c in settings.candidates},
        backend,
        problem,
        settings,
    )
    save(run)
    return run


def scientific_state(run: Bootstrap) -> dict[str, Any]:
    """Serialize logical science independently of physical checkpoint file names."""
    return {
        "recipe": recipe(run.problem, run.settings, run.backend),
        "context": run.frame.context.to_metadata(),
        "coordination": run.frame.state.to_metadata(),
        "incumbent": run.incumbent.to_metadata(),
        "parents": {
            n: None if r is None else r.to_metadata() for n, r in run.parents.items()
        },
        "validation": None
        if run.validation_ref is None
        else run.validation_ref.to_metadata(),
        "records": [r.to_metadata() for r in run.record_refs],
        "history": run.history,
        "pending": [r.to_metadata() for r in run.pending],
        "applied": [r.to_metadata() for r in run.applied],
        "recommendation_rng": run.recommendation_rng.getstate(),
    }


def _references(value: object) -> Iterator[Ref]:
    if isinstance(value, dict):
        if set(value) == {"path", "sha256", "bytes"}:
            yield Ref.from_metadata(value)
        else:
            for child in value.values():
                yield from _references(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _references(child)


def semantic_closure(root: Path, state: dict[str, Any]) -> dict[Path, Ref]:
    """Follow accepted model/Adam, Dataset, admission, comparison and queue references."""
    pending = list(_references(state))
    result: dict[Path, Ref] = {}
    while pending:
        ref = pending.pop()
        path = root / ref.path
        if path in result:
            require(result[path] == ref, "Conflicting semantic reference.")
            continue
        require(len(result) < 4096, "Bootstrap closure exceeds the development bound.")
        payload = read_bytes(root, ref)
        result[path] = ref
        if ref.path.endswith(".json"):
            pending.extend(_references(json.loads(payload)))
    return result


def save(
    run: Bootstrap,
    *,
    publish_root: Callable[[Path, dict[str, Any]], None] = atomic_json,
) -> None:
    """Fence any failed/uncertain commit until the complete durable root is reread."""
    try:
        _save(run, publish_root=publish_root)
    except BaseException:
        run.failed = True
        raise


def _save(
    run: Bootstrap,
    *,
    publish_root: Callable[[Path, dict[str, Any]], None] = atomic_json,
) -> None:
    """Close science and native search before atomically replacing the accepted root."""
    run.check_owner()
    state = scientific_state(run)
    require(
        run.frame.context.config_sha256 == object_digest(state["recipe"]),
        "Source or recipe changed before save.",
    )
    snapshot = run.search.fingerprint()
    digest = object_digest({"science": state, "search": snapshot})
    relative = f"checkpoints/{digest}"
    directory = run.root / relative
    if directory.exists():
        restored = run.backend.restore(
            directory,
            load_evaluator(run.root, run.incumbent, run.problem, run.settings).predict,
        )
        require(restored.fingerprint() == snapshot, "Interrupted checkpoint differs.")
    else:
        run.search.save(directory)
    sync_checkpoint(directory)
    declared = semantic_closure(run.root, state)
    required = list(declared)
    declared.update(
        (path, file_reference(run.root, path))
        for path in directory.rglob("*")
        if path.is_file()
    )
    verify_file_closure(run.root, declared, [*required, directory])
    run.check_owner()
    publish_root(
        run.root / ROOT_NAME,
        {
            "science": state,
            "search_checkpoint": relative,
            "search_sha256": snapshot,
            "closure": [ref.to_metadata() for _, ref in sorted(declared.items())],
        },
    )
    run.committed_sha256 = root_digest(run.root)


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def restore(
    root: Path, *, problem: Problem, settings: Settings, backend: SearchFactory
) -> Bootstrap:
    """Verify the complete accepted closure before constructing a mutable graph."""
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "Compact Bootstrap requires explicit CPU thread settings 1/1.",
    )
    select_action(
        mode="resume",
        empty=False,
        committed=(root / ROOT_NAME).is_file(),
        terminal=False,
    )
    root_ref = file_reference(root, root / ROOT_NAME)
    require(root_ref.bytes <= MAX_BYTES, "Recovery root exceeds bound.")
    document = read_json(root, root_ref)
    state = document["science"]
    require(
        state["recipe"] == recipe(problem, settings, backend),
        "Incorrect game, codec, objective, backend or recipe.",
    )
    context = Context.from_metadata(state["context"])
    require(
        context.config_sha256 == object_digest(recipe(problem, settings, backend)),
        "Changed scientific context.",
    )
    frame = t.Frame(context, State.from_metadata(state["coordination"]))
    require(
        frame.state.last_accepted_round == len(state["history"]) <= settings.rounds,
        "Incomplete accepted round history.",
    )
    refs = [Ref.from_metadata(value) for value in document["closure"]]
    require(
        [r.path for r in refs] == sorted({r.path for r in refs}) and bool(refs),
        "Incomplete or duplicate recovery closure.",
    )
    required = semantic_closure(root, state)
    relative = document["search_checkpoint"]
    require(
        isinstance(relative, str)
        and relative.startswith("checkpoints/")
        and len(relative.split("/")) == 2
        and len(relative.split("/")[1]) == 64,
        "Incorrect native checkpoint path.",
    )
    directory = root / relative
    verify_file_closure(root, {root / r.path: r for r in refs}, [*required, directory])
    incumbent = Ref.from_metadata(state["incumbent"])
    parents = {
        name: None if value is None else Ref.from_metadata(value)
        for name, value in state["parents"].items()
    }
    require(
        set(parents) == {c.name for c in settings.candidates},
        "Incomplete candidate histories.",
    )
    for spec in settings.candidates:
        parent = parents[spec.name]
        require(
            (parent is None) == (not state["history"]),
            "Missing accepted candidate parent.",
        )
        if parent is not None:
            load_candidate(root, parent, spec, input_size=len(problem.feature_names))
    if state["history"]:
        latest = state["history"][-1]
        trained = read_json(root, Ref.from_metadata(latest["training"]))
        require(
            trained["candidates"] == state["parents"],
            "Stale candidate recovery parents.",
        )
        admission = read_json(root, Ref.from_metadata(trained["admission"]))
        expected = (
            trained["candidates"][latest["comparison"]["candidate"]]
            if latest["comparison"]["promoted"]
            else admission["incumbent"]
        )
        require(expected == state["incumbent"], "Stale recovery incumbent.")
    search = backend.restore(
        directory, load_evaluator(root, incumbent, problem, settings).predict
    )
    require(
        search.observe(limit=settings.observation_limit)[0].state_ref_payload
        == problem.root_identity,
        "Restored search root disagrees with problem identity.",
    )
    snapshot = search.fingerprint()
    require(
        snapshot == document["search_sha256"],
        "Native recovery changed scientific state.",
    )
    require(
        search.generation == frame.state.incumbent_epoch,
        "Recovered evaluator generation differs.",
    )
    validation_ref = (
        None if state["validation"] is None else Ref.from_metadata(state["validation"])
    )
    validation = (
        ()
        if validation_ref is None
        else tuple(
            problem.decode_row(r) for r in read_json(root, validation_ref)["rows"]
        )
    )
    run = Bootstrap(
        root,
        search,
        frame,
        incumbent,
        parents,
        backend,
        problem,
        settings,
        validation,
        validation_ref,
        [Ref.from_metadata(r) for r in state["records"]],
        state["history"],
        [Ref.from_metadata(r) for r in state["pending"]],
        [Ref.from_metadata(r) for r in state["applied"]],
    )
    require(
        not set(run.pending) & set(run.applied), "Duplicate recovered reevaluation."
    )
    run.recommendation_rng.setstate(_tuples(state["recommendation_rng"]))
    require(not run.records(), "Incomplete ordinary learning interaction.")
    for ref in run.record_refs:
        run.read_record(ref, context)
    run.committed_sha256 = root_ref.sha256
    run.check_owner()
    return run
