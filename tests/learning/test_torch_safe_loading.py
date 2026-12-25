"""Native tensor caches never fall back to unrestricted checkpoint loading."""

import importlib
from typing import TYPE_CHECKING, Any

import pytest
import torch

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "module_name",
    ["flat_tensor_cache", "entity_token_cache", "relational_entity_token_cache"],
)
def test_cache_safe_load_does_not_retry_after_type_error(
    module_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid payload must not trigger an old-Torch signature fallback."""
    module = importlib.import_module(
        "chipiron.environments.morpion.players.evaluators.neural_networks.training."
        + module_name
    )
    calls = []

    def reject(path: Path, **options: Any) -> None:
        calls.append((path, options))
        message = "invalid tensor payload"
        raise TypeError(message)

    monkeypatch.setattr(torch, "load", reject)
    path = tmp_path / "cache.pt"
    with pytest.raises(TypeError, match="invalid tensor payload"):
        module._torch_load_cpu(path)
    assert calls == [(path, {"map_location": "cpu", "weights_only": True})]


@pytest.mark.parametrize(
    "module_name",
    ["flat_tensor_cache", "entity_token_cache", "relational_entity_token_cache"],
)
def test_cache_safe_load_round_trips_native_tensor_dictionary(
    module_name: str, tmp_path: Path
) -> None:
    """Modern tensor-only serialization retains exact CPU values and types."""
    module = importlib.import_module(
        "chipiron.environments.morpion.players.evaluators.neural_networks.training."
        + module_name
    )
    path = tmp_path / "cache.pt"
    expected = {"values": torch.tensor([[1.0, -2.0]], dtype=torch.float64)}
    torch.save(expected, path)
    restored = module._torch_load_cpu(path)
    assert set(restored) == set(expected)
    torch.testing.assert_close(restored["values"], expected["values"], rtol=0, atol=0)
    assert restored["values"].device.type == "cpu"
