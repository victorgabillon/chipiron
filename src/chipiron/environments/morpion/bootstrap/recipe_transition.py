"""Explicit recipe patches at a closed fork, never an ordinary restore override.

Only the allocation stream is new. Graph shards, the two existing RNG streams,
candidate bundles and prediction evidence retain their original identities.
The small retained checkpoint delta is checked against the sealed parent before
any prediction origin can be imported, and again when reading that ancestry.
"""

import hashlib
import io
import json
from dataclasses import asdict, dataclass, replace
from random import Random
from typing import TYPE_CHECKING, Any

from .config import bootstrap_config_to_dict, load_bootstrap_config
from .derived.provenance import inside
from .generation_publication_io import (
    artifact_digest,
    copy_artifact,
    file_digest,
    object_digest,
    require,
)
from .lifecycle_metadata import Metadata, regular_files, source_identity

if TYPE_CHECKING:
    from pathlib import Path

    from .config import MorpionBootstrapConfig, MorpionBootstrapRolloutConfig

CONTRACT = "scientific_recipe_transition_v1"
PROOF = "genesis/fork/checkpoint-transition"
MAX_METADATA = 2**20


@dataclass(frozen=True)
class RecipeChanges:
    """Independent opt-ins; future training fields belong in this same patch."""

    training_batch_size: int | None = None
    selective_rollouts: bool = False
    allocation_seed_material: int | None = None

    def __post_init__(self) -> None:
        """Reject implicit RNG creation and malformed numeric options."""
        # Exact built-in types are part of the persisted recipe contract:
        # bool is an int subclass, and numeric subclasses are not recipe inputs.
        require(
            self.training_batch_size is None
            or (
                type(self.training_batch_size) is int  # pylint: disable=unidiomatic-typecheck
                and self.training_batch_size > 0
            ),
            "Training batch size must be a positive integer.",
        )
        require(
            type(self.selective_rollouts) is bool,  # pylint: disable=unidiomatic-typecheck
            "Invalid collection option.",
        )
        require(
            (type(self.allocation_seed_material) is int)  # pylint: disable=unidiomatic-typecheck
            if self.selective_rollouts
            else self.allocation_seed_material is None,
            "Selective transition requires explicit integer allocation seed material only.",
        )

    @property
    def requested(self) -> bool:
        """An empty patch preserves the existing exact-recipe fork protocol."""
        return self.training_batch_size is not None or self.selective_rollouts


def _rollout_description(rollout: MorpionBootstrapRolloutConfig) -> dict[str, Any]:
    """Preserve pre-B2 recipe proofs and allocation seeds when mode is absent."""
    result = asdict(rollout)
    if rollout.evidence_mode is None:
        del result["evidence_mode"]
    return result


def apply_recipe(
    config: MorpionBootstrapConfig, changes: RecipeChanges, parent: dict[str, Any]
) -> tuple[MorpionBootstrapConfig, dict[str, Any] | None]:
    """Patch persisted candidate specifications, never rebuild a preset catalogue."""
    result = config
    if changes.training_batch_size is not None:
        result = replace(
            result,
            evaluators=replace(
                result.evaluators,
                evaluators={
                    name: replace(spec, batch_size=changes.training_batch_size)
                    for name, spec in result.evaluators.evaluators.items()
                },
            ),
        )
    provenance = None
    if changes.selective_rollouts:
        rollout = config.search.rollout
        require(
            rollout.enabled
            and rollout.allocation_count is None
            and rollout.random_seed is not None,
            "Selective transition requires ordinary rollouts with a saved continuation stream.",
        )
        selective_rollout = replace(
            rollout,
            max_extra_steps=128,
            action_selector_kind="random_legal_prefer_openable",
            stop_on_existing_node=False,
        )
        # Training options, destination, wall clock and process identity are
        # deliberately absent: composing the two patches cannot alter this RNG.
        material = {
            "domain": CONTRACT + "/allocation_rng",
            "parent": {
                key: parent[key]
                for key in ("run_state_sha256", "config_sha256", "head")
            },
            "rollout": {
                **_rollout_description(selective_rollout),
                "allocation_count": 2,
                "allocation_random_seed": None,
            },
            "seed_material": changes.allocation_seed_material,
        }
        digest = object_digest(material)
        seed = int(digest, 16)
        require(seed != rollout.random_seed, "Allocation/continuation seed collision.")
        provenance = {"material": material, "sha256": digest, "seed": seed}
        result = replace(
            result,
            search=replace(
                result.search,
                rollout=replace(
                    selective_rollout, allocation_count=2, allocation_random_seed=seed
                ),
            ),
        )
    return result, provenance


def transition(
    head: dict[str, Any],
    reader: Metadata,
    config: MorpionBootstrapConfig,
    parent: dict[str, Any],
    changes: RecipeChanges,
    *,
    upgrade_code: bool,
) -> dict[str, Any]:
    """Use the existing explicit code compatibility boundary, including Coral."""
    # Upgrade authentication also reads recipe proofs. Resolve that service only
    # when invoked, after both modules have finished initialization.
    from .fork_upgrade import (  # pylint: disable=cyclic-import
        transition as code_transition,
    )

    require(changes.requested, "Empty scientific transition.")
    # An explicit opt-in must be a boolean, never a truthy substitute.
    require(
        type(upgrade_code) is bool,  # pylint: disable=unidiomatic-typecheck
        "Invalid explicit code transition option.",
    )
    code = code_transition(head, reader)
    if not upgrade_code:
        source_identity(head["scientific_identity"]["producer"]["identity"], reader)
    return {
        **code,
        "contract": CONTRACT,
        "scientific_recipe": describe_recipe(config, changes, parent),
        "upgrade_code": upgrade_code,
    }


def describe_recipe(
    config: MorpionBootstrapConfig, changes: RecipeChanges, parent: dict[str, Any]
) -> dict[str, Any]:
    """Expose exact persisted names and effective changes in the reviewable plan."""
    target, allocation = apply_recipe(config, changes, parent)
    return {
        "changes": asdict(changes),
        "source_sha256": _recipe_identity(config),
        "target_sha256": _recipe_identity(target),
        "training_batch_sizes": {
            name: {
                "before": spec.batch_size,
                "after": target.evaluators.evaluators[name].batch_size,
            }
            for name, spec in sorted(config.evaluators.evaluators.items())
        }
        if changes.training_batch_size is not None
        else {},
        "rollout": {
            "before": _rollout_description(config.search.rollout),
            "after": _rollout_description(target.search.rollout),
        }
        if changes.selective_rollouts
        else None,
        "allocation_rng": allocation,
    }


def _recipe_identity(config: MorpionBootstrapConfig) -> str:
    """Exclude fork enrollment/origin and renewed time/node allowances from recipes."""
    from .fork_origin import KEY
    from .managed_sessions import KEY as MANAGED

    value = bootstrap_config_to_dict(config)
    metadata = {k: v for k, v in config.metadata.items() if k not in {KEY, MANAGED}}
    policy: Any = metadata.get("continual_learning")
    if isinstance(policy, dict):
        metadata["continual_learning"] = {
            k: v
            for k, v in policy.items()
            if k not in {"max_elapsed_seconds", "max_tree_nodes"}
        }
    value["metadata"] = metadata
    return object_digest(value)


def _policy(config: MorpionBootstrapConfig) -> dict[str, Any] | None:
    # Reuse the runner's authoritative defaults lazily: its prediction-origin
    # reader calls this recipe verifier after module initialization.
    from .runtime.runner import (  # pylint: disable=cyclic-import
        AnemoneMorpionSearchRunnerArgs,
        default_search_args,
    )
    from .runtime.selective_rollouts import selective_policy

    return selective_policy(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=config.search.rollout)
        )
    )


def _metadata(checkpoint: Path) -> tuple[Any, Any, dict[str, Any], int]:
    """Decode only a bounded singleton; never materialize the scientific graph."""
    from anemone.checkpoints.sharded_manifest import (
        sharded_checkpoint_manifest_from_jsonable,
        sharded_checkpoint_manifest_to_jsonable,
    )

    raw_manifest = Metadata().read(checkpoint / "manifest.json")
    manifest = sharded_checkpoint_manifest_from_jsonable(raw_manifest)
    require(
        sharded_checkpoint_manifest_to_jsonable(manifest) == raw_manifest,
        "Transition requires the complete native checkpoint manifest.",
    )
    shards = [s for s in manifest.shards if s.kind == "metadata"]
    require(len(shards) == 1, "Transition needs one checkpoint metadata shard.")
    shard = shards[0]
    require(
        shard.record_count == 1 and shard.encoding in {"json", "json_zst"},
        "Unsupported transition metadata encoding.",
    )
    data = Metadata().data(inside(checkpoint, shard.path), MAX_METADATA)
    require(
        len(data) == shard.compressed_bytes
        and shard.sha256 in (None, hashlib.sha256(data).hexdigest()),
        "Checkpoint metadata shard changed.",
    )
    if shard.encoding == "json_zst":
        import zstandard

        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as stream:
            data = stream.read(MAX_METADATA + 1)
    require(
        len(data) <= MAX_METADATA and len(data) == shard.uncompressed_bytes,
        "Checkpoint metadata expansion bound exceeded.",
    )
    payload = json.loads(data)
    require(isinstance(payload, dict), "Invalid checkpoint metadata object.")
    return manifest, shard, payload, len(data)


def _inventory(checkpoint: Path) -> dict[str, list[Any]]:
    """Read exact files under the existing bounded no-link traversal."""
    return {
        str(path.relative_to(checkpoint)): [path.stat().st_size, file_digest(path)]
        for path in regular_files(checkpoint)
    }


def _inventory_digest(inventory: dict[str, list[Any]]) -> str:
    """Derive a virtual directory identity without copying unchanged graph shards."""
    # Same canonical directory identity as generation_publication_io.artifact_digest.
    return hashlib.sha256(
        json.dumps(
            [[name, *inventory[name]] for name in sorted(inventory)],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def prepare_checkpoint(
    root: Path,
    checkpoint: Path,
    source: MorpionBootstrapConfig,
    target: MorpionBootstrapConfig,
    upgrade: dict[str, Any],
) -> dict[str, Any]:
    """Transform only the owned input copy and retain its small independent proof."""
    from anemone.checkpoints.io import (
        checkpoint_payload_to_jsonable,
        write_checkpoint_json_payload,
    )
    from anemone.checkpoints.sharded_manifest import write_sharded_checkpoint_manifest

    from .runtime.selective_rollouts import (
        save_checkpoint_policy,
        validate_checkpoint_policy,
    )

    validate_checkpoint_policy(checkpoint, _policy(source))
    allocation = upgrade["scientific_recipe"]["allocation_rng"]
    if allocation is None:
        return {
            "path": None,
            "sha256": None,
            "checkpoint_sha256": artifact_digest(checkpoint),
        }
    manifest, shard, payload, _ = _metadata(checkpoint)
    require(
        payload.get("allocation_rng_state") is None
        and payload.get("rng_state") is not None
        and payload.get("rollout_rng_state") is not None,
        "Transition requires both saved native RNGs and no allocation stream.",
    )
    before_rng = {
        key: object_digest(payload.get(key))
        for key in ("rng_state", "rollout_rng_state", "allocation_rng_state")
    }
    payload["allocation_rng_state"] = checkpoint_payload_to_jsonable(
        Random(allocation["seed"]).getstate()
    )
    stats = write_checkpoint_json_payload(payload, inside(checkpoint, shard.path))
    updated = replace(
        shard,
        compressed_bytes=stats.compressed_bytes,
        uncompressed_bytes=stats.uncompressed_bytes,
        sha256=file_digest(inside(checkpoint, shard.path)),
    )
    write_sharded_checkpoint_manifest(
        replace(
            manifest,
            shards=tuple(updated if s == shard else s for s in manifest.shards),
        ),
        checkpoint / "manifest.json",
    )
    save_checkpoint_policy(checkpoint, _policy(target))
    proof = root / PROOF
    require(not proof.exists(), "Checkpoint transition proof already exists.")
    for name in ("manifest.json", shard.path, "selective_policy.json"):
        # All three names have already been validated inside the source copy.
        destination = proof / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_artifact(inside(checkpoint, name), destination)
    return {
        "path": PROOF,
        "sha256": artifact_digest(proof),
        "checkpoint_sha256": artifact_digest(checkpoint),
        "rng_state_sha256": {
            "source": before_rng,
            "target": {key: object_digest(payload.get(key)) for key in before_rng},
        },
    }


def verify_transition(
    root: Path,
    origin: dict[str, Any],
    head: dict[str, Any],
    *,
    checkpoint: Path | None = None,
) -> None:
    """Derive permitted differences from authenticated source bytes, not a claim.

    The retained proof permits later ancestry reads without retaining another
    full graph. During genesis the actual input inventory must equal this derived
    inventory before the origin tracker is imported.
    """
    from anemone.checkpoints.io import checkpoint_payload_to_jsonable

    from .fork_origin import KEY
    from .learning_policy import policy_from_metadata
    from .managed_sessions import KEY as MANAGED
    from .runtime.selective_rollouts import validate_checkpoint_policy

    upgrade = origin["upgrade"]
    require(upgrade.get("contract") == CONTRACT, "Wrong recipe transition contract.")
    source_root = root / "genesis/fork/evidence"
    source = load_bootstrap_config(source_root / "bootstrap_config.json")
    recipe = upgrade["scientific_recipe"]
    changes = RecipeChanges(**recipe["changes"])
    require(changes.requested, "Missing explicit recipe patch.")
    target, allocation = apply_recipe(source, changes, origin["parent"])
    require(
        recipe == describe_recipe(source, changes, origin["parent"]),
        "Recipe/provenance differs from the explicit permitted patch.",
    )
    actual = load_bootstrap_config(root / "bootstrap_config.json")
    policy = policy_from_metadata(source.metadata)
    require(policy is not None, "Missing parent continuation policy.")
    assert policy is not None
    target = replace(
        target,
        metadata={
            **target.metadata,
            "continual_learning": replace(
                policy,
                max_elapsed_seconds=origin["budget"]["seconds"],
                max_tree_nodes=origin["budget"]["nodes"],
            ).to_metadata(),
            MANAGED: actual.metadata[MANAGED],
            KEY: actual.metadata[KEY],
        },
    )
    require(
        actual == target,
        "Fork changed fields outside the permitted recipe/budget patch.",
    )
    original = inside(source_root, head["checkpoint_path"])
    inventory = _inventory(original)
    require(
        _inventory_digest(inventory)
        == head["scientific_identity"]["checkpoint_sha256"],
        "Transition parent checkpoint differs from its authenticated origin.",
    )
    validate_checkpoint_policy(original, _policy(source))
    proof = origin["checkpoint_transition"]
    if allocation is None:
        require(
            proof["path"] is None and proof["sha256"] is None,
            "Unexpected checkpoint mutation.",
        )
    else:
        require(proof["path"] == PROOF, "Invalid checkpoint proof location.")
        delta = root / PROOF
        require(artifact_digest(delta) == proof["sha256"], "Checkpoint proof changed.")
        old_manifest, old_shard, old, _ = _metadata(original)
        manifest, shard, payload, _ = _metadata(delta)
        require(
            old.get("allocation_rng_state") is None
            and old.get("rng_state") is not None
            and old.get("rollout_rng_state") is not None
            and payload
            == {
                **old,
                "allocation_rng_state": checkpoint_payload_to_jsonable(
                    Random(allocation["seed"]).getstate()
                ),
            },
            "Checkpoint changed more than the new allocation RNG.",
        )
        require(
            proof.get("rng_state_sha256")
            == {
                "source": {
                    key: object_digest(old.get(key))
                    for key in (
                        "rng_state",
                        "rollout_rng_state",
                        "allocation_rng_state",
                    )
                },
                "target": {
                    key: object_digest(payload.get(key))
                    for key in (
                        "rng_state",
                        "rollout_rng_state",
                        "allocation_rng_state",
                    )
                },
            },
            "Recorded native RNG identities differ from the actual checkpoint delta.",
        )
        expected_shard = replace(
            old_shard,
            compressed_bytes=shard.compressed_bytes,
            uncompressed_bytes=shard.uncompressed_bytes,
            sha256=shard.sha256,
        )
        require(
            manifest
            == replace(
                old_manifest,
                shards=tuple(
                    expected_shard if s == old_shard else s for s in old_manifest.shards
                ),
            ),
            "Transition changed graph shard references or checkpoint metadata.",
        )
        changed = _inventory(delta)
        require(
            set(changed) == {"manifest.json", old_shard.path, "selective_policy.json"}
            and "selective_policy.json" not in inventory
            and shard.sha256 == changed[old_shard.path][1],
            "Unexpected checkpoint proof files or existing allocation policy.",
        )
        validate_checkpoint_policy(delta, _policy(target))
        inventory.update(changed)
    require(
        _inventory_digest(inventory) == proof["checkpoint_sha256"],
        "Derived checkpoint identity differs.",
    )
    if checkpoint is not None:
        require(
            _inventory(checkpoint) == inventory,
            "Actual checkpoint differs from the proved transition.",
        )


def verify_installed_transition(
    root: Path, origin: dict[str, Any], head: dict[str, Any]
) -> None:
    """Only genesis requires the current installation to equal the reviewed target."""
    upgrade = origin["upgrade"]
    source = load_bootstrap_config(root / "genesis/fork/evidence/bootstrap_config.json")
    require(
        transition(
            head,
            Metadata(),
            source,
            origin["parent"],
            RecipeChanges(**upgrade["scientific_recipe"]["changes"]),
            upgrade_code=upgrade["upgrade_code"],
        )
        == upgrade,
        "Installed recipe transition differs from the reviewed target.",
    )
