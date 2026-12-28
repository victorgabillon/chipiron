"""Declared-cut byte/credit refusal, independently of C's integrated restoration.

Small payloads and controlled accounting exercise this helper's contract. They
are not evidence of full native graph/all-candidate optimizer restoration.
"""

import hashlib
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.bootstrap import recovery as closure_io
from chipiron.environments.morpion.bootstrap import live_recovery as recovery
from chipiron.environments.morpion.bootstrap import managed_sessions
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import bootstrap_config_from_args
from chipiron.environments.morpion.bootstrap.continuous_publication import reference
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )


@pytest.fixture
def cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MorpionBootstrapPaths:
    """Create a tiny declared closure; managed receipt behavior is explicitly mocked."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    files = []
    for name in (
        "checkpoint/graph",
        "checkpoint/rng",
        "candidate/weights",
        "candidate/adam",
        "dataset/rows",
        "queue/cursor",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        files.append(path)
    state = replace(
        initialize_bootstrap_run_state(),
        generation=3,
        latest_runtime_checkpoint_path="checkpoint",
        latest_rows_path="dataset/rows",
        latest_model_bundle_paths={"candidate": "candidate"},
        metadata={
            recovery.KEY: {
                "mode": "live",
                "closure": [reference(paths, p).to_metadata() for p in sorted(files)],
            }
        },
    )
    save_bootstrap_run_state(state, paths.run_state_path, durable=True)
    monkeypatch.setattr(
        managed_sessions,
        "inspect",
        lambda *_: {
            "status": "paused",
            "authorized_seconds": 3600,
            "consumed_seconds": 123,
        },
    )
    return paths


def load(
    paths: MorpionBootstrapPaths, **kwargs: Any
) -> tuple[MorpionBootstrapRunState, float]:
    """Invoke the declared-closure helper with a visible test-only semantic validator."""
    return managed_sessions.load_recovery_owned(
        paths,
        bootstrap_config_from_args(MorpionBootstrapArgs(work_dir=paths.work_dir)),
        validate_scientific=kwargs.pop("validate_scientific", lambda _: None),
        **kwargs,
    )


def rewrite(paths: MorpionBootstrapPaths, change: Any) -> None:
    """Mutate the test authority to challenge validation, never production fixtures."""
    state = load_bootstrap_run_state(paths.run_state_path)
    change(state.metadata[recovery.KEY])
    save_bootstrap_run_state(state, paths.run_state_path, durable=True)


def test_selects_only_durable_cut_and_calls_semantic_validator(
    cut: MorpionBootstrapPaths,
) -> None:
    """A newer live root or stray output cannot replace the selected checkpoint."""
    live = cut.pipeline_dir / recovery.KEY / "live.json"
    live.parent.mkdir(parents=True)
    live.write_text('{"state": "newer invalid future", "generation": 99}')
    (cut.work_dir / "newest-model").write_text("discarded future")
    before = cut.run_state_path.read_bytes()
    seen = []
    state, remaining = load(
        cut,
        expected_root_sha256=hashlib.sha256(before).hexdigest(),
        validate_scientific=seen.append,
    )
    assert state.generation == 3 and remaining == 3477
    assert seen == [state]
    assert cut.run_state_path.read_bytes() == before
    assert live.read_text() == '{"state": "newer invalid future", "generation": 99}'
    with pytest.raises(ValueError, match="selected authority"):
        load(cut, expected_root_sha256="0" * 64)


@pytest.mark.parametrize("action", ["change", "delete", "symlink"])
def test_corrupt_declared_component_refused(
    cut: MorpionBootstrapPaths, action: str
) -> None:
    """Graph, model and optimizer files are indivisible declared recovery inputs."""
    path = cut.work_dir / "candidate/adam"
    if action == "change":
        path.write_text("altered")
    else:
        path.unlink()
        if action == "symlink":
            path.symlink_to(cut.work_dir / "candidate/weights")
    with pytest.raises(ValueError):
        load(cut)


@pytest.mark.parametrize("mutation", ["duplicate", "boolean", "escape", "omit"])
def test_invalid_or_incomplete_inventory_refused(
    cut: MorpionBootstrapPaths, mutation: str
) -> None:
    """Reject duplicate/unsafe wires and omitted checkpoint or model payloads."""

    def change(mode: dict[str, Any]) -> None:
        refs = mode["closure"]
        if mutation == "duplicate":
            refs.append(refs[0])
        elif mutation == "boolean":
            refs[0]["bytes"] = True
        elif mutation == "escape":
            refs[0]["path"] = "../outside"
        else:
            mode["closure"] = [ref for ref in refs if ref["path"] != "candidate/adam"]

    rewrite(cut, change)
    with pytest.raises(ValueError):
        load(cut)


@pytest.mark.parametrize(
    "status",
    [
        None,
        "running",
        "blocked/uncertain",
        "accounting-finalization-required",
        "clean-time-ended",
        "scientific-terminal",
    ],
)
def test_uncertain_or_unusable_credit_never_repaired(
    cut: MorpionBootstrapPaths, monkeypatch: pytest.MonkeyPatch, status: str | None
) -> None:
    """Recovery cannot silently invent a valid close, refund time or add a grant."""
    before = cut.run_state_path.read_bytes()
    monkeypatch.setattr(
        managed_sessions,
        "inspect",
        lambda *_: (
            None
            if status is None
            else {
                "status": status,
                "authorized_seconds": 3600,
                "consumed_seconds": 120,
            }
        ),
    )
    with pytest.raises(ValueError, match="explicit recovery required"):
        load(cut)
    assert cut.run_state_path.read_bytes() == before


@pytest.mark.parametrize("consumed", [True, float("nan"), 3600, 3601])
def test_invalid_or_exhausted_remaining_credit_refused(
    cut: MorpionBootstrapPaths, monkeypatch: pytest.MonkeyPatch, consumed: float
) -> None:
    """A readiness label never overrides malformed/exhausted original accounting."""
    monkeypatch.setattr(
        managed_sessions,
        "inspect",
        lambda *_: {
            "status": "ready",
            "authorized_seconds": 3600,
            "consumed_seconds": consumed,
        },
    )
    with pytest.raises(ValueError, match="invalid or exhausted"):
        load(cut)


@pytest.mark.parametrize("target", ["root", "dependency", "omitted-scientific-input"])
def test_change_or_semantic_refusal_prevents_restore(
    cut: MorpionBootstrapPaths, target: str
) -> None:
    """The domain completeness validator is mandatory and runs before admission."""

    def validate(_: MorpionBootstrapRunState) -> None:
        if target == "root":
            cut.run_state_path.write_bytes(cut.run_state_path.read_bytes() + b"\n")
        elif target == "dependency":
            (cut.work_dir / "queue/cursor").write_text("future cursor")
        else:
            message = "missing scientific predecessor"
            raise ValueError(message)

    with pytest.raises(
        ValueError, match=r"changed during validation|missing scientific"
    ):
        load(cut, validate_scientific=validate)


@pytest.mark.parametrize("precommit", [False, True])
def test_validator_cannot_mutate_selected_state(
    cut: MorpionBootstrapPaths, precommit: bool
) -> None:
    """A validator is observational, even though nested metadata is mutable."""

    def mutate(state: MorpionBootstrapRunState) -> None:
        state.metadata["future_model"] = "silently-reinjected"

    before = cut.run_state_path.read_bytes()
    with pytest.raises(ValueError, match="mutated selected"):
        if precommit:
            recovery.validate_recovery_closure(
                cut,
                load_bootstrap_run_state(cut.run_state_path),
                validate_scientific=mutate,
            )
        else:
            load(cut, validate_scientific=mutate)
    assert cut.run_state_path.read_bytes() == before


def test_explicit_payload_does_not_replace_pre_hash_fence(
    cut: MorpionBootstrapPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A direct root payload changed after hashing cannot establish a fresh fence."""
    original = closure_io.file_reference

    def change_after_hash(root: Path, path: Path) -> Any:
        ref = original(root, path)
        if ref.path == "dataset/rows":
            path.write_text("future targets")
        return ref

    monkeypatch.setattr(closure_io, "file_reference", change_after_hash)
    with pytest.raises(ValueError, match="dependency changed"):
        load(cut)


def test_precommit_does_not_require_inactive_managed_session(
    cut: MorpionBootstrapPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C validates a frozen cut before ending the still-active managed session."""

    def unexpected(*_: Any) -> None:
        pytest.fail("Precommit must not require cold-recovery accounting")

    monkeypatch.setattr(managed_sessions, "inspect", unexpected)
    seen = []
    state = load_bootstrap_run_state(cut.run_state_path)
    recovery.validate_recovery_closure(cut, state, validate_scientific=seen.append)
    assert seen == [state]
