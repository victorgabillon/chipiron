"""Optional native consumer against H's preserved independent Python witnesses."""

import os
from random import Random
from typing import TYPE_CHECKING, Any, cast

import pytest
from anemone.value_updates import NodeValueUpdate

from chipiron.environments.integer_reduction.bootstrap.backends import PythonBackend
from chipiron.environments.integer_reduction.bootstrap.native_search import (
    EXTENSION_ENV,
    NativeIntegerSearch,
    extension_path,
    load_extension,
)
from tests.bootstrap.test_integer_backend_contract import (
    test_offset_objective_order_parallel_edges_and_exact_training_rows as offset_witness,
)
from tests.bootstrap.test_integer_backend_contract import (
    test_partial_observations_proof_membership_and_detached_metadata as partial_witness,
)

if TYPE_CHECKING:
    from chipiron.bootstrap.search_backend import SearchBackend


@pytest.fixture(scope="module")
def native_module() -> Any:
    """Use only an explicitly supplied already-built optional extension."""
    if not os.environ.get(EXTENSION_ENV):
        pytest.skip("optional Integer native extension not selected")
    return load_extension(extension_path())


def test_preserved_independent_witnesses(native_module: Any) -> None:
    """Run unchanged H fixtures against the native graph owner."""
    offset_witness(
        NativeIntegerSearch.fresh(
            native_module,
            lambda state: -float(cast("tuple[int, int]", state)[1]),
            root=4,
            steps=7,
        )
    )
    partial_witness(NativeIntegerSearch.fresh(native_module, lambda _: 20.0))


def test_shared_decrease_refusal_and_restored_continuation(native_module: Any) -> None:
    """Compare all detached slots after patches and multiple cold continuations."""
    python = PythonBackend("deterministic-best-v1").fresh(lambda _: 20.0)
    native = NativeIntegerSearch.fresh(native_module, lambda _: 20.0)
    backends: tuple[SearchBackend, ...] = (python, native)
    for backend in backends:
        backend.grow(5)
        inputs = backend.prediction_inputs(limit=512)
        backend.apply(
            tuple(
                NodeValueUpdate(
                    row.node_id,
                    40.0 if row.state_ref == (2, 5) else -50.0,
                    is_exact=False,
                    is_terminal=False,
                )
                for row in inputs
            )
        )
        before = backend.observe()
        by_state = {row.state_ref_payload: row for row in before}
        backend.switch(lambda _: -30.0)
        assert backend.observe() == before
        decrease = NodeValueUpdate(
            by_state[(2, 5)].node_id, -6.0, is_exact=False, is_terminal=False
        )
        invalid = NodeValueUpdate(
            by_state[(2, 3)].node_id, 100.0, is_exact=False, is_terminal=False
        )
        fingerprint = backend.fingerprint()
        with pytest.raises(ValueError, match="exact-node"):
            backend.apply((decrease, invalid))
        assert backend.fingerprint() == fingerprint
        assert backend.apply((decrease,))["applied"] == 1
    assert native.observe() == python.observe()
    saved = native.native.snapshot()
    restored = NativeIntegerSearch(
        native_module.IntegerSearch.from_snapshot(saved, "cold"), lambda _: -30.0
    )
    assert restored.fingerprint() == native.fingerprint()
    for _ in range(3):
        for backend in (*backends, restored):
            backend.grow()
        assert restored.observe() == native.observe() == python.observe()
    rng = Random(31)
    before_rng = rng.getstate()
    assert restored.recommendation(rng) == python.recommendation(rng)
    assert rng.getstate() == before_rng


def test_terminal_empty_reevaluation_is_noop(native_module: Any) -> None:
    """A solved frontier has an empty input/update batch on both real backends."""
    from chipiron.environments.integer_reduction.bootstrap.search import (
        IntegerSearch,
        create_search,
    )

    python = IntegerSearch(create_search(root=1))
    native = NativeIntegerSearch.fresh(native_module, lambda _: 20.0, root=1)
    for backend in (python, native):
        before = backend.fingerprint()
        assert backend.prediction_inputs(limit=16) == ()
        assert backend.apply(()) == {"applied": 0, "ancestors": 0}
        backend.grow()
        assert backend.fingerprint() == before
