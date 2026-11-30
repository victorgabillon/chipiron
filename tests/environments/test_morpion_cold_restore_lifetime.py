"""Cold replacement must release an unowned graph before building its successor."""

from __future__ import annotations

import gc
import hashlib
import weakref
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap.runtime.checkpoint_codec import (
    InvalidMorpionSearchCheckpointError,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    UninitializedMorpionSearchRunnerError,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any


def _watch_graph(
    runner: AnemoneMorpionSearchRunner,
) -> tuple[weakref.ReferenceType[Any], ...]:
    runtime: Any = runner.profile_runtime_root()
    assert runtime is not None
    return tuple(
        weakref.ref(obj) for obj in (runtime, runtime.tree, runtime.tree.root_node)
    )


def _checkpoint_hashes(path: Path) -> dict[str, str]:
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    return {
        str(file): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in files
        if file.is_file()
    }


@pytest.mark.parametrize("checkpoint_format", ["json-zst", "sharded"])
@pytest.mark.parametrize("discard_first", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_cold_restore_releases_old_graph_before_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_format: str,
    discard_first: bool,
    missing: bool,
) -> None:
    """Cover direct ownership, prior discard, real restores and failed loads."""
    runner = AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(runtime_checkpoint_format=checkpoint_format)
    )
    checkpoint = tmp_path / (
        "checkpoint.sharded"
        if checkpoint_format == "sharded"
        else "checkpoint.json.zst"
    )
    runner.load_or_create(None, None)
    runner.grow(2)
    runner.save_checkpoint(checkpoint)
    size = runner.current_tree_size()
    before = _checkpoint_hashes(checkpoint)
    old = _watch_graph(runner)
    real_load = runner._load_runtime_from_checkpoint
    calls = 0

    def observed_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        assert all(reference() is None for reference in old)
        assert runner.profile_runtime_root() is None
        return real_load(*args, **kwargs)

    monkeypatch.setattr(runner, "_load_runtime_from_checkpoint", observed_load)
    automatic_gc = gc.isenabled()
    gc.disable()
    try:
        if discard_first:
            runner.discard_uncommitted_runtime()
            runner.discard_uncommitted_runtime()
            assert runner.profile_runtime_root() is None
        # The hooks' bound-method cycles survive without automatic collection.
        assert all(reference() is not None for reference in old)
        if missing:
            with pytest.raises(InvalidMorpionSearchCheckpointError):
                runner.load_or_create(tmp_path / "missing.json", None)
            assert runner.profile_runtime_root() is None
            with pytest.raises(UninitializedMorpionSearchRunnerError):
                runner.current_tree_size()
            assert _checkpoint_hashes(checkpoint) == before
        runner.load_or_create(checkpoint, None)
        assert runner.current_tree_size() == size
        assert _checkpoint_hashes(checkpoint) == before
        runner.grow(1)
        assert runner.current_tree_size() >= size
        assert calls == (2 if missing else 1)
    finally:
        runner.discard_uncommitted_runtime()
        gc.collect()
        if automatic_gc:
            gc.enable()


@pytest.mark.parametrize("kind", ["fresh", "json-zst", "sharded"])
def test_first_load_does_not_collect_an_old_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """A new runner has nothing to collect before creation or checkpoint decoding."""
    checkpoint = None
    if kind != "fresh":
        checkpoint = tmp_path / (
            "checkpoint.sharded" if kind == "sharded" else "checkpoint.json.zst"
        )
        seed = AnemoneMorpionSearchRunner(
            AnemoneMorpionSearchRunnerArgs(runtime_checkpoint_format=kind)
        )
        seed.load_or_create(None, None)
        seed.grow(2)
        seed.save_checkpoint(checkpoint)
        seed.discard_uncommitted_runtime()
        del seed
        gc.collect()

    runner = AnemoneMorpionSearchRunner()
    method = (
        "_create_fresh_runtime" if kind == "fresh" else "_load_runtime_from_checkpoint"
    )
    real_construct = getattr(runner, method)
    real_collect = gc.collect
    collections = 0
    constructions = 0

    def observed_collect(*args: Any, **kwargs: Any) -> int:
        nonlocal collections
        collections += 1
        return real_collect(*args, **kwargs)

    def observed_construct(*args: Any, **kwargs: Any) -> Any:
        nonlocal constructions
        constructions += 1
        assert collections == 0
        return real_construct(*args, **kwargs)

    monkeypatch.setattr(gc, "collect", observed_collect)
    monkeypatch.setattr(runner, method, observed_construct)
    try:
        # Repeated no-op session cleanup must not invent an old runtime.
        runner.discard_uncommitted_runtime()
        runner.discard_uncommitted_runtime()
        runner.load_or_create(checkpoint, None)
        assert constructions == 1
        assert runner.current_tree_size() > 0
        if kind != "fresh":
            # Existing post-decode payload cleanup is still exercised.
            assert collections >= 1
    finally:
        runner.discard_uncommitted_runtime()
        real_collect()


def test_fresh_replacement_releases_old_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh construction has the same no-overlap boundary as restoration."""
    runner = AnemoneMorpionSearchRunner()
    runner.load_or_create(None, None)
    runner.grow(2)
    old = _watch_graph(runner)
    real_create = runner._create_fresh_runtime
    calls = 0

    def observed_create(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        assert all(reference() is None for reference in old)
        return real_create(*args, **kwargs)

    monkeypatch.setattr(runner, "_create_fresh_runtime", observed_create)
    try:
        runner.load_or_create(None, None)
        assert calls == 1
        assert runner.current_tree_size() == 1
    finally:
        runner.discard_uncommitted_runtime()
        gc.collect()


def test_external_graph_owner_is_not_invalidated(tmp_path: Path) -> None:
    """Collection cannot release an object still explicitly owned by a caller."""
    runner = AnemoneMorpionSearchRunner()
    runner.load_or_create(None, None)
    runner.grow(2)
    checkpoint = tmp_path / "checkpoint.json.zst"
    runner.save_checkpoint(checkpoint)
    external: Any = runner.profile_runtime_root()
    old = _watch_graph(runner)
    size = external.tree.nodes_count
    try:
        runner.load_or_create(checkpoint, None)
        assert runner.profile_runtime_root() is not external
        assert external.tree.nodes_count == size
        assert all(reference() is not None for reference in old)
        del external
        gc.collect()
        assert all(reference() is None for reference in old)
    finally:
        runner.discard_uncommitted_runtime()
        gc.collect()
