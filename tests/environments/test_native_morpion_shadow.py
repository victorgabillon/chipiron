"""Opt-in real Chipiron/PyO3 integration; ordinary Python tests need no Rust."""

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [
    pytest.mark.fast,
    pytest.mark.skipif(
        not os.environ.get("ANEMONE_NATIVE_EXTENSION")
        or not os.environ.get("ANEMONE_NATIVE_SOURCE"),
        reason="Explicit built bridge and reviewed source required for native shadow",
    ),
]


@pytest.fixture(scope="module")
def shadow_support() -> Iterator[Any]:
    """Use existing CPU tools and strict math without environment installation."""
    from examples.native_shadow.support import reference_source

    reference_source(Path(os.environ["ANEMONE_NATIVE_SOURCE"]))
    from chipiron.learning.torch_runtime import torch_execution_profile
    from examples.native_shadow.adapter import compare_case

    with torch_execution_profile("strict_math"):
        yield compare_case


@pytest.mark.parametrize("variant", ["5T", "5D"])
@pytest.mark.parametrize("kind", ["linear", "mlp41", "transformer"])
@pytest.mark.parametrize("opening", ["all_children", "selective_natural"])
def test_real_growth_ema_activation_and_cold_continuation(
    tmp_path: Path,
    shadow_support: Any,
    variant: str,
    kind: str,
    opening: str,
) -> None:
    """Match actual runner decisions, nonzero EMA and two post-restore expansions."""
    result = shadow_support(
        tmp_path / "shadow",
        Path(os.environ["ANEMONE_NATIVE_EXTENSION"]),
        variant=variant,
        kind=kind,
        opening=opening,
    )
    assert result["changed"] > 0 and result["repeated"] > 0
    assert result["cold_subsequent_expansions"] == 2
    assert result["publication"] is False


@pytest.mark.parametrize("variant", ["5T", "5D"])
def test_real_exact_protection_and_complete_direct_refresh(
    tmp_path: Path,
    shadow_support: Any,
    variant: str,
) -> None:
    """Retain terminal proofs while production EMA updates the permitted direct slot."""
    del shadow_support
    from examples.native_shadow.adapter import compare_exact

    result = compare_exact(
        tmp_path / "exact", Path(os.environ["ANEMONE_NATIVE_EXTENSION"]), variant
    )
    assert result["protected"] > 0 and result["refreshed_complete_exact_direct"]


@pytest.mark.parametrize(
    "kind,variant", [("linear", "5T"), ("transformer", "5D"), ("relational", "5D")]
)
def test_native_buffers_keep_actual_scalar_model_results(
    tmp_path: Path,
    shadow_support: Any,
    kind: str,
    variant: str,
) -> None:
    """Skip intermediate geometry objects with identical production scalar inputs."""
    result = shadow_support(
        tmp_path / "buffers",
        Path(os.environ["ANEMONE_NATIVE_EXTENSION"]),
        variant=variant,
        kind=kind,
        opening="all_children",
        native_features=True,
    )
    assert result["native_features"] and result["changed"] > 0
