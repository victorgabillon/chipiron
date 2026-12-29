"""Small storage-routing, real SQLite spill and native-accounting regressions."""

import json
import os
import select
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from chipiron.environments.morpion.bootstrap import continuous_resources as budgets
from chipiron.environments.morpion.bootstrap import pipeline_memory as storage
from chipiron.environments.morpion.bootstrap import sharded_training_reader as readers
from tests.environments.test_morpion_sharded_training_reader import write_generation


def managed(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install isolated monitor routing without starting any scientific process."""
    scratch = storage.native_scratch_root(root) / "session-test"
    scratch.mkdir(parents=True)
    for key, value in {
        "MORPION_RESOURCE_MONITOR_PID": str(os.getpid()),
        "MORPION_WORK_DIR": str(root),
        "MORPION_SCRATCH_DIR": str(scratch),
        "TMPDIR": str(scratch),
        "SQLITE_TMPDIR": str(scratch),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def test_managed_reader_placement_reuse_and_source_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested readers reuse the invocation cache without HOME/XDG writes."""
    path = write_generation(tmp_path / "source", ("0", "1", "2"))
    original = {p: p.read_bytes() for p in path.parent.iterdir()}
    scratch = managed(tmp_path, monkeypatch)
    monkeypatch.setattr(budgets, "require_reader_disk_headroom", lambda: None)
    monkeypatch.setenv("HOME", str(tmp_path / "forbidden-home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "forbidden-xdg"))
    with storage.reader_cache_scope(scratch / "invocation"):
        with readers.ShardedTrainingGenerationView(path) as first:
            expected = tuple(first.iter_nodes_in_export_order())
            assert first.index_path.parent == scratch / "invocation"
        with readers.ShardedTrainingGenerationView(path) as second:
            assert second.index_reused
            assert tuple(second.iter_nodes_in_export_order()) == expected
        with readers.ShardedTrainingGenerationView(
            path, cache_dir=scratch / "other"
        ) as cold:
            assert not cold.index_reused
            assert tuple(cold.iter_nodes_in_export_order()) == expected
    assert {p: p.read_bytes() for p in path.parent.iterdir()} == original
    assert not (tmp_path / "forbidden-home").exists()
    assert not (tmp_path / "forbidden-xdg").exists()
    assert storage.reader_cache_directory() == scratch / "readers"


@pytest.mark.parametrize(
    "damage", ["missing", "python", "sqlite", "external", "symlink", "permission"]
)
def test_managed_unsafe_routing_refuses_before_source_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Fail before even opening a manifest; never silently recreate unsafe scratch."""
    scratch = managed(tmp_path, monkeypatch)
    cache = scratch / "cache"
    if damage == "missing":
        monkeypatch.delenv("MORPION_SCRATCH_DIR")
    elif damage == "python":
        monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    elif damage == "sqlite":
        monkeypatch.setenv("SQLITE_TMPDIR", "/tmp")
    elif damage == "external":
        cache = tmp_path.parent / "outside"
    elif damage == "symlink":
        cache.symlink_to(tmp_path.parent, target_is_directory=True)
    else:
        monkeypatch.setattr(storage.os, "access", lambda *_args: False)
    with pytest.raises(ValueError, match="Managed"):
        readers.ShardedTrainingGenerationView(
            tmp_path / "never-read.json", cache_dir=cache
        )


def test_source_containment_does_not_create_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit source-local cache must fail without modifying the source."""
    path = write_generation(tmp_path / "source", ("0", "1"))
    managed(tmp_path, monkeypatch)
    cache = path.parent / "forbidden"
    with pytest.raises(ValueError, match="outside the source"):
        readers.ShardedTrainingGenerationView(path, cache_dir=cache)
    assert not cache.exists()


def test_unmanaged_library_default_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Independent library callers retain platformdirs and explicit overrides."""
    monkeypatch.delenv("MORPION_RESOURCE_MONITOR_PID", raising=False)
    monkeypatch.setattr(readers, "user_cache_path", lambda _: tmp_path / "user-cache")
    path = write_generation(tmp_path / "source", ("0", "1"))
    with readers.ShardedTrainingGenerationView(path) as view:
        assert view.index_path.parent == tmp_path / "user-cache/sharded_training_reader"


def test_sqlite_spill_and_replaced_open_files_are_counted_once(tmp_path: Path) -> None:
    """A fresh interpreter routes SQLite before initialization and counts unlinked FDs."""
    scratch = storage.native_scratch_root(tmp_path) / "session-test"
    scratch.mkdir(parents=True)
    script = """
import json, os, sqlite3
from pathlib import Path
from chipiron.environments.morpion.bootstrap.pipeline_memory import (
    managed_temporary_directory, directory_disk_usage, unlinked_disk_usage,
)
root = Path(os.environ["MORPION_WORK_DIR"])
scratch = managed_temporary_directory()
connection = sqlite3.connect(scratch / "named.sqlite3")
connection.executescript("PRAGMA temp_store=FILE; PRAGMA temp.cache_size=-64; CREATE TEMP TABLE t(v BLOB);")
connection.executemany("INSERT INTO t VALUES (zeroblob(4096))", [()] * 512)
held = unlinked_disk_usage(root, [os.getpid(), os.getpid()])
assert held["scratch_bytes"] > 1024 * 1024
assert held["workspace_bytes"] == held["scratch_bytes"]
assert held == unlinked_disk_usage(root, [os.getpid()])
for fd in Path("/proc/self/fd").iterdir():
    try:
        target = os.readlink(fd)
    except FileNotFoundError:
        continue
    if "etilqs_" in target:
        assert target.startswith(str(scratch) + "/"), target
connection.close()
assert unlinked_disk_usage(root, [os.getpid()])["workspace_bytes"] == 0
named = scratch / ".building-interrupted.sqlite3"
named.write_bytes(b"x" * 8192)
with named.open("rb") as old:
    allocated = os.fstat(old.fileno()).st_blocks * 512
    named.unlink()
    named.write_bytes(b"y" * 8192)
    assert unlinked_disk_usage(root, [os.getpid()])["workspace_bytes"] == allocated
    assert directory_disk_usage(scratch)["allocated_bytes"] >= allocated
assert unlinked_disk_usage(root, [os.getpid()])["workspace_bytes"] == 0
assert named.read_bytes() == b"y" * 8192
print(json.dumps(held))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=os.environ
        | {
            "MORPION_RESOURCE_MONITOR_PID": str(os.getpid()),
            "MORPION_WORK_DIR": str(tmp_path),
            "MORPION_SCRATCH_DIR": str(scratch),
            "TMPDIR": str(scratch),
            "SQLITE_TMPDIR": str(scratch),
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["scratch_bytes"] > 0


def test_reader_headroom_preserves_outstanding_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing completion reservations cannot be spent by a new index build."""
    from chipiron.environments.morpion.bootstrap import (
        config,
        learning_policy,
        run_state,
    )

    managed(tmp_path, monkeypatch)
    monkeypatch.setattr(
        config, "load_bootstrap_config", lambda _: SimpleNamespace(metadata={})
    )
    monkeypatch.setattr(
        learning_policy,
        "policy_from_metadata",
        lambda _: SimpleNamespace(min_free_disk_mb=1),
    )
    monkeypatch.setattr(
        run_state, "load_bootstrap_run_state", lambda _: SimpleNamespace(metadata={})
    )
    monkeypatch.setattr(budgets.publication, "enabled", lambda _: True)
    monkeypatch.setattr(budgets, "outstanding", lambda *_: (2**20, 2**20))
    monkeypatch.setattr(
        budgets.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 * 2**20 - 1)
    )
    with pytest.raises(budgets.AdmissionDeferredError, match="reservations"):
        budgets.require_reader_disk_headroom()
    monkeypatch.setattr(
        budgets.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 * 2**20)
    )
    budgets.require_reader_disk_headroom()


def test_internal_validators_pass_explicit_workspace_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both formerly implicit constructors propagate the owned cache directory."""
    from chipiron.environments.morpion.bootstrap import dataset_publication as dataset
    from chipiron.environments.morpion.bootstrap import reevaluation_transaction as tx
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.derived import provenance
    from chipiron.environments.morpion.bootstrap.sharded_training_v2_contract import (
        MIXED_SOURCE_CONTRACT,
    )
    from chipiron.environments.morpion.learning import mixed_source, value_supervision

    calls: list[Path] = []
    source = tmp_path / "source.json"
    source.touch()
    record = {
        "generation": 1,
        "tree_snapshot_path": source.name,
        "id": "id",
        "descriptor_sha256": "sha",
        "scientific_identity": {"scientific_contract": MIXED_SOURCE_CONTRACT},
    }
    identity = {
        key: record[key] for key in ("id", "descriptor_sha256", "scientific_identity")
    }

    class ReachedReaderError(Exception):
        """Stop immediately after verifying the constructor boundary."""

    def reader(_path: Path, **kwargs: Any) -> Any:
        calls.append(kwargs["cache_dir"])
        raise ReachedReaderError

    monkeypatch.setattr(readers, "ShardedTrainingGenerationView", reader)
    monkeypatch.setattr(tx, "rolling_source_generation", lambda _: None)
    monkeypatch.setattr(tx, "source_identity", lambda *_args, **_kwargs: identity)
    monkeypatch.setattr(tx, "publication_records", lambda _: [record])
    monkeypatch.setattr(provenance, "inside", lambda *_: source)
    with pytest.raises(ReachedReaderError):
        tx._validate_rolling_prefix(
            SimpleNamespace(metadata={}),
            SimpleNamespace(tree_generation=1, metadata={"max_nodes_per_patch": 1}),
            None,
            SimpleNamespace(
                metadata={"source": "reevaluation_worker", "rolling_source": identity}
            ),
            tmp_path,
        )
    monkeypatch.setattr(dataset, "load_morpion_supervised_rows_metadata", lambda _: {})
    monkeypatch.setattr(
        dataset, "load_bootstrap_run_state", lambda _: SimpleNamespace()
    )
    monkeypatch.setattr(dataset, "_record", lambda *_: record)
    monkeypatch.setattr(mixed_source, "validate_source_policy", lambda _: True)
    monkeypatch.setattr(
        value_supervision, "validate_supervision_metadata", lambda _: None
    )
    monkeypatch.setattr(value_supervision, "validate_sampling_policy", lambda _: None)
    with pytest.raises(ReachedReaderError):
        dataset._validate_mixed_rows(
            MorpionBootstrapPaths.from_work_dir(tmp_path),
            source,
            {"schema_version": 1, "options": {}, "source": identity, "generation": 1},
        )
    assert calls == [storage.native_scratch_root(tmp_path) / "readers"] * 2


@pytest.mark.parametrize(
    "setting",
    [
        "CHIPIRON_EVALUATOR_INPUT_CACHE",
        "CHIPIRON_SHARED_PREPARATION_REUSE",
        "CHIPIRON_STATE_SPLIT_CACHE",
    ],
)
def test_managed_optional_cache_override_cannot_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """Optional input caches cannot write to an unaccounted external volume."""
    managed(tmp_path, monkeypatch)
    if setting != "CHIPIRON_STATE_SPLIT_CACHE":
        monkeypatch.setenv(setting, "1")
    monkeypatch.setenv(setting + "_DIR", str(tmp_path.parent / "outside"))
    with pytest.raises(ValueError, match="inside its workspace"):
        storage.managed_temporary_directory()
    monkeypatch.setenv(setting + "_DIR", str(tmp_path / "pipeline/cache"))
    assert storage.managed_temporary_directory() is not None
    assert not (tmp_path / "pipeline/cache").exists()
    monkeypatch.setenv(setting + "_DIR", "")
    with pytest.raises(ValueError, match="accounted directory"):
        storage.managed_temporary_directory()


def test_monitor_accounts_scratch_subset_and_retains_previous_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native sampling adds held bytes once and cleans only its proven-dead session."""
    from chipiron.environments.morpion.bootstrap import continual_operator as operator
    from tests.environments.test_morpion_monitor_accounting import run_sample

    original = storage.contained_storage_directory

    def prepare(root: Path, directory: Path) -> Path:
        result = original(root, directory)
        old = result / "old-session"
        old.mkdir()
        (old / ".building-retained.sqlite3").write_bytes(b"old retained bytes")
        return result

    monkeypatch.setattr(operator, "contained_storage_directory", prepare)
    monkeypatch.setattr(
        operator,
        "unlinked_disk_usage",
        lambda *_: {
            "workspace_bytes": 3 * 2**20,
            "scratch_bytes": 2 * 2**20,
        },
    )
    receipt = run_sample(
        tmp_path, monkeypatch, resource_sample={"workspace_mb": 7, "scratch_mb": 5}
    )
    assert receipt["peaks"]["workspace_mb"] == 10
    assert receipt["peaks"]["scratch_mb"] == 7
    assert receipt["scratch_root"] == str(storage.native_scratch_root(tmp_path))
    assert (
        storage.native_scratch_root(tmp_path) / "old-session/.building-retained.sqlite3"
    ).read_bytes() == b"old retained bytes"


def test_named_sidecars_and_hardlinks_are_physical_not_logical_duplicates(
    tmp_path: Path,
) -> None:
    """Named builders, completed files and sidecars share the existing inode accounting."""
    names = (
        "v3-complete.sqlite3",
        ".building-interrupted.sqlite3",
        "cache.sqlite3-wal",
        "cache.sqlite3-shm",
        "cache.sqlite3-journal",
    )
    expected = 0
    for name in names:
        path = tmp_path / name
        path.write_bytes(b"x" * 8192)
        expected += path.stat().st_blocks * 512
    (tmp_path / "second-name").hardlink_to(tmp_path / names[0])
    usage = storage.directory_disk_usage(tmp_path)
    assert usage["allocated_bytes"] == expected
    assert usage["logical_bytes"] == (len(names) + 1) * 8192


def test_new_reservation_debits_existing_native_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reader bytes consume existing capacity without a new cap or reservation ledger."""
    from chipiron.environments.morpion.bootstrap import candidate_resources
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.learning_policy import (
        MorpionContinualLearningPolicy,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
        shared_preparation,
        shared_preparation_reuse,
    )

    policy = MorpionContinualLearningPolicy()
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    monkeypatch.setattr(budgets, "outstanding", lambda *_: (0, 0))
    monkeypatch.setattr(budgets.storage, "entries", lambda _: {})
    monkeypatch.setattr(shared_preparation_reuse, "requested", lambda: False)
    monkeypatch.setattr(
        shared_preparation._Budget,
        "configured",
        lambda: SimpleNamespace(
            scratch_bytes=4 * 2**30, headroom_bytes=2**20, chunk_bytes=2**20
        ),
    )
    monkeypatch.setattr(
        budgets.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 2**30)
    )
    monkeypatch.setattr(candidate_resources, "available_memory_mb", lambda: 100000)
    _, before = budgets.reserve(paths, SimpleNamespace(), policy, dataset=True)
    scratch = storage.native_scratch_root(tmp_path)
    scratch.mkdir(parents=True)
    (scratch / ".building.sqlite3").write_bytes(b"x" * 8192)
    _, after = budgets.reserve(paths, SimpleNamespace(), policy, dataset=True)
    assert before - after == 8192


@pytest.mark.parametrize("fail", [False, True])
def test_growth_launcher_owns_nested_reader_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """Growth's internal validators share one scope, closed on success or exception."""
    from chipiron.environments.morpion.bootstrap import launcher
    from tests.environments.test_morpion_persistent_workers import _launcher

    scratch = managed(tmp_path, monkeypatch)
    historical = scratch / "prior.sqlite3"
    historical.write_bytes(b"retained")
    scopes: list[Path] = []
    monkeypatch.setattr(budgets, "require_reader_disk_headroom", lambda: None)

    class FixtureFailureError(Exception):
        """Exercise the invocation cleanup boundary."""

    def run(args: Any) -> None:
        directory = storage.reader_cache_directory(work_dir=tmp_path)
        assert directory == args.reader_cache_dir
        assert directory is not None and directory.is_dir()
        assert directory.is_relative_to(scratch)
        (directory / "new.sqlite3").write_bytes(b"temporary")
        scopes.append(directory)
        if fail:
            raise FixtureFailureError

    monkeypatch.setattr(launcher, "run_morpion_bootstrap_experiment", run)
    args = _launcher(tmp_path, pipeline_stage="growth")
    if fail:
        with pytest.raises(FixtureFailureError):
            launcher._run_launcher_cli(args, _job_id=1)
    else:
        assert launcher._run_launcher_cli(args, _job_id=1) == 0
    assert len(scopes) == 1 and not scopes[0].exists()
    assert storage.reader_cache_directory() == scratch / "readers"
    assert historical.read_bytes() == b"retained"


@pytest.mark.parametrize("state", ["Z", "X", "gone", "R", "S"])
def test_fd_permission_race_requires_positive_process_death(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    """An inaccessible live process still fails closed; only exited FDs are absent."""
    from pathlib import Path

    original_iter = Path.iterdir
    original_read = Path.read_text

    def entries(path: Path) -> Any:
        if str(path) == "/proc/123456789/fd":
            raise PermissionError
        return original_iter(path)

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if str(path) == "/proc/123456789/stat":
            if state == "gone":
                raise FileNotFoundError
            return "123456789 (exiting worker) " + state + " 1 1"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", entries)
    monkeypatch.setattr(Path, "read_text", read)
    if state in {"R", "S"}:
        with pytest.raises(PermissionError) as failure:
            storage.unlinked_disk_usage(tmp_path, [123456789])
        note = "\n".join(failure.value.__notes__)
        assert "pid=123456789" in note
        assert f"observed_state={state}" in note
        assert "Process death is unconfirmed" in note
        assert "refusing incomplete accounting" in note
    else:
        assert storage.unlinked_disk_usage(tmp_path, [123456789]) == {
            "workspace_bytes": 0,
            "scratch_bytes": 0,
        }


@pytest.mark.parametrize("denied_state", [False, True])
def test_unreadable_owner_never_returns_partial_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, denied_state: bool
) -> None:
    """A complete first inventory cannot conceal a denied second live owner."""
    from pathlib import Path

    original_iter = Path.iterdir
    original_read = Path.read_text
    scans: list[int] = []
    sleeps: list[float] = []
    elapsed = 0.0
    denial = PermissionError(13, "Permission denied", "/proc/123456789/fd")
    state_denial = PermissionError(13, "Permission denied", "/proc/123456789/stat")

    def entries(path: Path) -> Any:
        if str(path) == "/proc/123456789/fd":
            scans.append(123456789)
            raise denial
        return original_iter(path)

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if str(path) == "/proc/123456789/stat":
            if denied_state:
                raise state_denial
            return "123456789 (managed worker) S " + "0 " * 18 + "987654"
        return original_read(path, *args, **kwargs)

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        sleeps.append(seconds)
        elapsed += seconds

    monkeypatch.setattr(Path, "iterdir", entries)
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(storage.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(storage.time, "sleep", sleep)
    with tempfile.TemporaryFile(dir=tmp_path) as held:
        held.write(b"x" * 8192)
        held.flush()
        assert (
            storage.unlinked_disk_usage(tmp_path, [os.getpid()])["workspace_bytes"] > 0
        )
        with pytest.raises(PermissionError) as failure:
            storage.unlinked_disk_usage(tmp_path, [os.getpid(), 123456789])
    assert failure.value is (state_denial if denied_state else denial)
    note = "\n".join(failure.value.__notes__)
    assert "pid=123456789" in note and f"workspace={tmp_path}" in note
    assert "refusing incomplete accounting" in note
    assert "Verify procfs/ptrace access" in note
    if denied_state:
        assert len(scans) == 1 and not sleeps
        assert "FD and process-state access denied" in note
    else:
        assert len(scans) == 11 and len(sleeps) == 10
        assert sum(sleeps) <= 0.05
        assert "observed_start_ticks=987654" in note
        assert "shared 0.05s/10-retry budget exhausted (retries_used=10)" in note


@pytest.mark.parametrize("transient", [False, True])
def test_restricted_live_process_never_loses_sqlite_spill_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transient: bool
) -> None:
    """Real Linux ptrace restrictions either recover a full sample or fail closed."""
    from pathlib import Path

    scratch = storage.native_scratch_root(tmp_path) / "restricted-child"
    scratch.mkdir(parents=True)
    script = """
import ctypes, os, sqlite3, sys
from pathlib import Path
scratch = Path(os.environ["SQLITE_TMPDIR"])
connection = sqlite3.connect(scratch / "named.sqlite3")
connection.executescript("PRAGMA temp_store=FILE; PRAGMA temp.cache_size=-64; CREATE TEMP TABLE t(v BLOB);")
connection.executemany("INSERT INTO t VALUES (zeroblob(4096))", [()] * 512)
libc = ctypes.CDLL(None, use_errno=True)
assert libc.prctl(4, 0, 0, 0, 0) == 0  # PR_SET_DUMPABLE: deny parent fd inspection.
print("restricted", flush=True)
assert sys.stdin.readline() == "release\\n"
assert libc.prctl(4, 1, 0, 0, 0) == 0
print("readable", flush=True)
assert sys.stdin.readline() == "close\\n"
connection.close()
"""
    with subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", script],
        env=os.environ | {"TMPDIR": str(scratch), "SQLITE_TMPDIR": str(scratch)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdin is not None and child.stdout is not None
        real_sleep = storage.time.sleep

        def acknowledgement(expected: str) -> None:
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline().strip() == expected

        def release(_seconds: float = 0) -> None:
            monkeypatch.setattr(storage.time, "sleep", real_sleep)
            child.stdin.write("release\n")
            child.stdin.flush()
            acknowledgement("readable")

        try:
            acknowledgement("restricted")
            with pytest.raises(PermissionError):
                list(Path(f"/proc/{child.pid}/fd").iterdir())
            if transient:
                monkeypatch.setattr(storage.time, "sleep", release)
            else:
                with pytest.raises(PermissionError):
                    storage.unlinked_disk_usage(tmp_path, [child.pid])
                release()
            held = storage.unlinked_disk_usage(tmp_path, [child.pid, child.pid])
            assert held["scratch_bytes"] > 1024 * 1024
            assert held["workspace_bytes"] == held["scratch_bytes"]
            assert held == storage.unlinked_disk_usage(tmp_path, [child.pid])
            child.stdin.write("close\n")
            child.stdin.flush()
            assert child.wait(timeout=5) == 0
            assert storage.unlinked_disk_usage(tmp_path, [child.pid]) == {
                "workspace_bytes": 0,
                "scratch_bytes": 0,
            }
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
