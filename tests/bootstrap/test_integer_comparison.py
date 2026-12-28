"""Explicit policy/RNG identity and comparison evidence that detects real drift."""

import copy
from random import Random
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.integer_reduction.bootstrap.__main__ import demonstrate
from chipiron.environments.integer_reduction.bootstrap.backends import PythonBackend
from chipiron.environments.integer_reduction.bootstrap.comparison import compare
from chipiron.environments.integer_reduction.bootstrap.recovery import (
    fresh,
    ownership,
    restore,
)
from chipiron.learning.torch_runtime import configure_torch_process_threads

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def control(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the actual shared two-round loop under its named comparison policy."""
    configure_torch_process_threads(intra_op=1, inter_op=1)
    return demonstrate(
        tmp_path_factory.mktemp("integer-comparison"), profile="deterministic-best-v1"
    )


def test_deterministic_profile_cold_continuation_and_both_rng_histories(
    control: dict[str, Any],
) -> None:
    """Both candidates continue their own streams even when one loses twice."""
    result = compare(control, control)
    assert all(value for value in result.values() if isinstance(value, bool))
    for name in ("small", "wide"):
        first = control["first"]["candidates"][name]
        second = control["second"]["candidates"][name]
        assert second["rng_before"] == first["rng_after"]
        assert second["rng_after"] != first["rng_after"]
        assert second["before"]["adam"] == first["adam"]
        assert second["before"]["weights"] == first["weights"]
    assert control["second"]["pending_updates"] == 1
    assert control["next"]["report"]["pending_updates"] == 0


def test_comparison_distinguishes_semantics_arithmetic_and_learning(
    control: dict[str, Any],
) -> None:
    """Numerical tolerance cannot conceal row order, policy or candidate drift."""
    arithmetic = copy.deepcopy(control)
    arithmetic["first"]["comparison_observations"]["graph"][0]["values"]["direct"] += (
        1e-13
    )
    result = compare(control, arithmetic)
    assert result["semantic_and_order_equivalence"]
    assert not result["numeric_exact"] and result["numeric_within_1e_12"]
    changed = copy.deepcopy(control)
    changed["second"]["comparison_observations"]["candidates"]["wide"]["adam"] = (
        "foreign"
    )
    assert not compare(control, changed)["exact_rows_weights_adam_rng"]
    changed = copy.deepcopy(control)
    changed["second"]["comparison_observations"]["datasets"][0]["training"].reverse()
    assert not compare(control, changed)["exact_rows_weights_adam_rng"]
    changed = copy.deepcopy(control)
    changed["first"]["comparison_observations"]["graph"][0]["edges"].reverse()
    assert not compare(control, changed)["semantic_and_order_equivalence"]
    changed = copy.deepcopy(control)
    changed["second"]["comparison_observations"]["comparisons"][0]["promoted"] = False
    assert not compare(control, changed)["exact_rows_weights_adam_rng"]
    changed = copy.deepcopy(control)
    changed["second"]["comparison_observations"]["updates"]["pending"][0][
        "rows"
    ].reverse()
    assert not compare(control, changed)["exact_rows_weights_adam_rng"]


def test_recommendation_profiles_preserve_rng_ownership_and_refuse_resume_change(
    tmp_path: Path,
) -> None:
    """The default samples; the named deterministic profile consumes no draw."""
    default = PythonBackend("almost_equal_logistic")
    deterministic = PythonBackend("deterministic-best-v1")
    python_search = default.fresh(lambda _: 20.0)
    comparison_search = deterministic.fresh(lambda _: 20.0)
    python_search.grow(2)
    comparison_search.grow(2)
    assert python_search.observe() == comparison_search.observe()
    rng = Random(31)
    before = rng.getstate()
    comparison_search.recommendation(rng)
    assert rng.getstate() == before
    python_search.recommendation(rng)
    assert rng.getstate() != before
    assert python_search.fingerprint() != comparison_search.fingerprint()
    configure_torch_process_threads(intra_op=1, inter_op=1)
    with ownership(tmp_path):
        run = fresh(tmp_path, backend=deterministic)
        with pytest.raises(ValueError, match="backend or recipe"):
            restore(tmp_path, backend=default)
        assert (
            restore(tmp_path, backend=deterministic).search.fingerprint()
            == run.search.fingerprint()
        )


def test_unavailable_rust_refuses_before_creating_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Morpion-only bridge is never silently presented as Integer support."""
    destination = tmp_path / "absent"
    monkeypatch.delenv("ANEMONE_INTEGER_NATIVE_EXTENSION", raising=False)
    with pytest.raises(ValueError, match="ANEMONE_INTEGER_NATIVE_EXTENSION"):
        demonstrate(destination, backend_name="rust", profile="deterministic-best-v1")
    assert not destination.exists()
