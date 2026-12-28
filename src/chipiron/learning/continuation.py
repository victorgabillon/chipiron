"""Candidate numerical identity and Adam continuation shared by game adapters.

Bundle codecs, parent authentication and cross-round RNG policy remain explicit
at the caller. In particular Morpion reseeds rounds; Integer continues its RNGs.
"""

import hashlib
import json
import random
from typing import Any

import numpy as np
import torch


def candidate_training_seed(
    base_seed: int, name: str, generation: int, *, paired_initial: bool = False
) -> int:
    """Keep retry seeds stable; explicit paired genesis ignores scheduling generation."""
    if paired_initial:
        generation = 0
    return (
        int.from_bytes(
            hashlib.sha256(f"{base_seed}:{name}:{generation}".encode()).digest()[:8],
            "big",
        )
        % 2**63
    )


def weights_digest(model: torch.nn.Module) -> str:
    """Hash actual named tensor values independently of Torch archive serialization."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def rng_state(*, cuda: bool = True) -> dict[str, Any]:
    """Record all RNGs used by these trainers without claiming cross-round replay."""
    # The seeded global RandomState returns MT19937 state; NumPy stubs disagree
    # on the no-argument overload, so retain its observed runtime tuple explicitly.
    numpy_state: Any = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch_cpu_hex": bytes(torch.get_rng_state().tolist()).hex(),
        "torch_cuda_hex": [
            bytes(s.tolist()).hex() for s in torch.cuda.get_rng_state_all()
        ]
        if cuda and torch.cuda.is_available()
        else [],
    }


def optimizer_step_count(optimizer: torch.optim.Adam) -> int:
    """Observe Adam's actual update counter, distinct from cumulative round work."""
    return max(
        (
            int(state["step"].item())
            for state in optimizer.state.values()
            if "step" in state
        ),
        default=0,
    )


def seed_training(seed: int, device: torch.device) -> None:
    """Apply the existing explicit process seed policy without initializing CUDA on CPU."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    if device.type == "cpu":
        torch.default_generator.manual_seed(seed)
    else:
        torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def restore_adam(
    optimizer: torch.optim.Adam, checkpoint: dict[str, Any], *, learning_rate: float
) -> None:
    """Load the supplied exact state and retain the configured per-round rate.

    File/lineage authentication belongs to the bundle adapter. Missing or invalid
    state propagates an error; this operation never substitutes a fresh optimizer.
    """
    optimizer.load_state_dict(checkpoint)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
