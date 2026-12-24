"""Cold Growth yields before admission; partial activation and real errors stay exact."""

import subprocess
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import model_activation, promotion
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    committed_evaluator,
    growth_receipt_ownership,
    growth_tree_ownership,
    object_digest,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
    _run_launcher_cli,
)
from chipiron.environments.morpion.bootstrap.pipeline import stages
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_races import activation_fixture
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_growth_activation_boundary import prepare_promotion
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def held_by_another_process(path: Path) -> Iterator[None]:
    """Use a real flock, with a finite holder lifetime even if the caller blocks."""
    child = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import fcntl,select,sys; f=open(sys.argv[1],'a+'); "
                "fcntl.flock(f,fcntl.LOCK_EX); print('held',flush=True); "
                "ready=select.select([sys.stdin],[],[],30)[0]; "
                "sys.exit(0 if ready and sys.stdin.read(1)=='x' else 124)"
            ),
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "held"
        yield
    finally:
        child.communicate("x", timeout=10)
        assert child.returncode == 0, (
            "Lock holder timed out; admission waited or leaked"
        )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize(
    "boundary", ["activation", "growth_publication", "growth_tree"]
)
def test_cold_growth_defers_real_contention_then_progresses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Exercise the same CLI job as the failed run; busy ownership is a zero exit."""
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    before = paths.run_state_path.read_bytes()
    initial = load_bootstrap_run_state(paths.run_state_path)
    launcher = MorpionBootstrapLauncherArgs(
        args,
        scientific=True,
        pipeline_stage="growth",
        max_cycles=1,
        print_startup_summary=False,
        print_dashboard_hint=False,
    )
    lock = paths.pipeline_dir / (
        ".growth_tree_owner.lock"
        if boundary == "growth_tree"
        else ".growth_patch_consumer.lock"
    )
    with monkeypatch.context() as at, held_by_another_process(lock):
        if boundary == "growth_publication":
            # Isolate the admission race AFTER the activation preflight.
            at.setattr(promotion, "activate_at_boundary", lambda _paths: None)
        assert _run_launcher_cli(launcher) == 0
        assert paths.run_state_path.read_bytes() == before
    # No tree/publication lease leaks; no ownership inode was replaced.
    with growth_tree_ownership(paths), growth_receipt_ownership(paths):
        assert paths.run_state_path.read_bytes() == before
    assert _run_launcher_cli(launcher) == 0
    after = load_bootstrap_run_state(paths.run_state_path)
    assert after.generation > initial.generation
    assert after.cycle_index == initial.cycle_index + 1
    assert after.tree_size_at_last_save > initial.tree_size_at_last_save


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize(
    "lease", [".growth_tree_owner.lock", ".growth_patch_consumer.lock"]
)
def test_cutover_request_survives_admission_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lease: str
) -> None:
    """A real winning comparison keeps its exact CUTOVER request and activates once."""
    args, paths = activation_fixture(
        tmp_path / "work", monkeypatch, supervisor_limit_seconds=600
    )
    prepare_promotion(args, paths)
    before = load_bootstrap_run_state(paths.run_state_path)
    previous_model = committed_evaluator(paths.work_dir, before)[0]
    activate = model_activation.activate_model
    requests = []

    def contended(actual_paths: Any, request: dict[str, Any]) -> Any:
        requests.append(request)
        with held_by_another_process(paths.pipeline_dir / lease):
            return activate(actual_paths, request)

    with monkeypatch.context() as at:
        at.setattr(model_activation, "activate_model", contended)
        deferred = grow(args)
    assert len(requests) == 1
    assert deferred.generation == before.generation
    assert deferred.cycle_index == before.cycle_index
    assert committed_evaluator(paths.work_dir, deferred)[0] == previous_model
    reserved = promotion.reservation(paths, deferred)
    assert reserved is not None and reserved.payload.phase == "CUTOVER"
    assert reserved.payload.activation_request is not None
    from chipiron.environments.morpion.bootstrap import continuous_publication

    assert (
        continuous_publication.read_ref(paths, reserved.payload.activation_request)
        == requests[0]
    )
    after = grow(args)
    digest = object_digest(requests[0])
    matching = [
        r
        for r in publication_records(after.metadata)
        if r.get("activation_request_sha256") == digest
    ]
    assert len(matching) == 1
    assert after.cycle_index == before.cycle_index
    assert committed_evaluator(paths.work_dir, after)[0] == requests[0]["candidate"]
    model_activation.activation_completion(paths, after, matching[0])


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize(
    "failure", [GrowthOwnershipBlockingIOError, BlockingIOError, ValueError]
)
def test_owned_promotion_error_is_not_an_idle_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[Exception]
) -> None:
    """Errors after acquisition must escape even when they resemble contention."""
    args, paths = fixture(tmp_path / "work")
    before = paths.run_state_path.read_bytes()

    def fail(*_args: Any) -> Any:
        message = "owned promotion failed"
        raise failure(message)

    monkeypatch.setattr(promotion, "reservation", fail)
    with pytest.raises(failure, match="owned promotion failed") as caught:
        grow(args)
    assert type(caught.value) is failure
    assert paths.run_state_path.read_bytes() == before
    with growth_tree_ownership(paths), growth_receipt_ownership(paths):
        pass


@pytest.mark.usefixtures("continuous")
def test_promotion_cleanup_error_remains_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A released lease does not turn a cleanup failure into successful idle work."""
    args, paths = fixture(tmp_path / "work")
    before = paths.run_state_path.read_bytes()
    ownership = promotion.growth_receipt_ownership

    @contextmanager
    def broken_cleanup(actual_paths: Any) -> Iterator[None]:
        with ownership(actual_paths):
            yield
        message = "cleanup failed"
        raise GrowthOwnershipBlockingIOError(message)

    monkeypatch.setattr(promotion, "growth_receipt_ownership", broken_cleanup)
    with pytest.raises(
        GrowthOwnershipBlockingIOError, match="cleanup failed"
    ) as caught:
        grow(args)
    assert type(caught.value) is GrowthOwnershipBlockingIOError
    assert paths.run_state_path.read_bytes() == before
    with growth_receipt_ownership(paths):
        pass


def test_activation_failure_after_admission_is_not_deferred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual activation body can still fail closed after all fences are held."""
    local_leaderboard(monkeypatch, tmp_path)
    _, paths, _ = setup_activation(tmp_path / "work")
    request = model_activation.prepare_model_activation_request(
        paths, training_generation=1
    )
    before = paths.run_state_path.read_bytes()

    def fail(*_args: Any) -> Any:
        message = "owned activation failed"
        raise GrowthOwnershipBlockingIOError(message)

    monkeypatch.setattr(model_activation, "_request", fail)
    monkeypatch.setattr(
        model_activation,
        "activate_selected_round_automatically",
        lambda p: model_activation.activate_model(p, request),
    )
    with pytest.raises(
        GrowthOwnershipBlockingIOError, match="owned activation failed"
    ) as caught:
        stages._activate_growth_boundary(paths)
    assert type(caught.value) is GrowthOwnershipBlockingIOError
    assert paths.run_state_path.read_bytes() == before
    with growth_tree_ownership(paths), growth_receipt_ownership(paths):
        pass
