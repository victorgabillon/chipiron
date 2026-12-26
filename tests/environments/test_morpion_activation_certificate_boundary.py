"""Validate retained or restored graphs without weakening direct switch calls."""

from typing import TYPE_CHECKING, Any

import pytest
from anemone.node_evaluation.common.canonical_value import make_terminal_value
from valanga import Outcome
from valanga.over_event import OverEvent

from chipiron.environments.morpion.bootstrap import model_activation as activation
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    committed_evaluator,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_model_activation_edges import propose

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("model_only", [False, True], ids=["full", "model_only"])
@pytest.mark.parametrize("pending", [False, True], ids=["none", "pending"])
def test_certificate_gate_follows_last_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_only: bool,
    pending: bool,
) -> None:
    """Keep the initial gate, both switch audits, and full-refresh preflight."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, before = setup_activation(
        tmp_path / "work", model_only_activation=model_only
    )
    request = activation.prepare_model_activation_request(paths, training_generation=1)
    if pending:
        assert propose(args).patch_written
    load = AnemoneMorpionSearchRunner.load_or_create
    validate = AnemoneMorpionSearchRunner.validate_model_refresh_certificates
    switch = AnemoneMorpionSearchRunner.switch_model_evaluator
    origins = AnemoneMorpionSearchRunner.prediction_origins
    events: list[tuple[str, int]] = []
    load_number = 0
    in_switch = False

    def loaded(self: AnemoneMorpionSearchRunner, *args: Any, **kwargs: Any) -> None:
        nonlocal load_number
        load(self, *args, **kwargs)
        load_number += 1
        events.append(("restore", load_number))

    def validated(self: AnemoneMorpionSearchRunner) -> None:
        events.append((
            "switch.certificates" if in_switch else "preflight",
            load_number,
        ))
        validate(self)

    def audited(self: AnemoneMorpionSearchRunner) -> Any:
        if in_switch:
            events.append(("origins", load_number))
        return origins(self)

    def switched(self: AnemoneMorpionSearchRunner, path: Path) -> None:
        nonlocal in_switch
        in_switch = True
        try:
            switch(self, path)
        finally:
            in_switch = False

    monkeypatch.setattr(AnemoneMorpionSearchRunner, "load_or_create", loaded)
    monkeypatch.setattr(
        AnemoneMorpionSearchRunner, "validate_model_refresh_certificates", validated
    )
    monkeypatch.setattr(AnemoneMorpionSearchRunner, "prediction_origins", audited)
    monkeypatch.setattr(AnemoneMorpionSearchRunner, "switch_model_evaluator", switched)
    after = activation.activate_model(paths, request)
    expected = [("restore", 1), ("preflight", 1)]
    if pending and not model_only:
        expected.append(("preflight", 1))
    if model_only:
        last = 1
        expected.extend([
            ("origins", last),
            ("switch.certificates", last),
            ("origins", last),
        ])
    assert events == expected
    assert after.generation == before.generation + 1 + pending
    assert committed_evaluator(paths.work_dir, after)[0] == request["candidate"]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_bad_restored_drain_certificate_refuses_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct: bool, warm: bool
) -> None:
    """A coherent but false terminal assertion cannot pass the remaining gate.

    Damage the private runtime after drain acceptance or cold restore, not its
    archived bytes. Match the origin tracker's object identity so it is the real
    certificate validator, rather than the earlier mutation audit, that refuses.
    Neither validator nor origin audit is bypassed.
    """
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, before = setup_activation(
        tmp_path / "work", model_only_activation=True
    )
    request = activation.prepare_model_activation_request(paths, training_generation=1)
    assert propose(args).patch_written
    patch_bytes = paths.pipeline_reevaluation_patch_path.read_bytes()
    load = AnemoneMorpionSearchRunner.load_or_create
    accept = AnemoneMorpionSearchRunner.accept_activation_drain
    bind = AnemoneMorpionSearchRunner._set_runtime_evaluator_from_bundle
    origins = AnemoneMorpionSearchRunner.prediction_origins
    loads = 0
    corrupted = False
    audits = 0

    def loaded(self: AnemoneMorpionSearchRunner, *args: Any, **kwargs: Any) -> None:
        nonlocal loads
        load(self, *args, **kwargs)
        loads += 1
        if loads == 2:
            corrupt(self)

    def accepted(self: AnemoneMorpionSearchRunner, *args: Any) -> None:
        accept(self, *args)
        corrupt(self)

    def corrupt(self: AnemoneMorpionSearchRunner) -> None:
        nonlocal corrupted
        assert load_bootstrap_run_state(paths.run_state_path).generation == (
            before.generation + 1
        )
        node = self._require_runtime().tree.root_node
        assert not node.state.is_game_over()
        invalid = make_terminal_value(
            score=999, over_event=OverEvent(outcome=Outcome.DRAW)
        )
        node.tree_evaluation.direct_value = invalid
        assert self._prediction_origins is not None
        self._prediction_origins.expected_values[str(node.id)] = invalid
        corrupted = True
        if direct:
            self.switch_model_evaluator(paths.work_dir / request["candidate"]["path"])

    def bound(self: AnemoneMorpionSearchRunner, *args: Any, **kwargs: Any) -> None:
        assert not corrupted, "A false G17 terminal certificate reached model binding"
        bind(self, *args, **kwargs)

    def audited(self: AnemoneMorpionSearchRunner) -> Any:
        nonlocal audits
        result = origins(self)
        if corrupted:
            audits += 1
        return result

    monkeypatch.setattr(AnemoneMorpionSearchRunner, "load_or_create", loaded)
    monkeypatch.setattr(
        AnemoneMorpionSearchRunner,
        "accept_activation_drain",
        accepted if warm else None,
    )
    monkeypatch.setattr(
        AnemoneMorpionSearchRunner, "_set_runtime_evaluator_from_bundle", bound
    )
    monkeypatch.setattr(AnemoneMorpionSearchRunner, "prediction_origins", audited)
    with pytest.raises(ValueError, match="Terminal certificate disagrees"):
        activation.activate_model(paths, request)
    assert loads == (1 if warm else 2) and corrupted and audits == 1
    survived = load_bootstrap_run_state(paths.run_state_path)
    assert survived.generation == before.generation + 1
    assert len(publication_records(survived.metadata)) == (
        len(publication_records(before.metadata)) + 1
    )
    assert committed_evaluator(paths.work_dir, survived)[0] == request["previous_model"]
    assert len(receipt_ledger(survived)) == 1
    assert paths.pipeline_reevaluation_patch_path.read_bytes() == patch_bytes
