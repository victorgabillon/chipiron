"""Persisted bootstrap configuration helpers for Morpion runs."""
# pylint: disable=too-many-lines

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from chipiron.environments.morpion.learning.target_policy import (
    TargetSource,
    validate_target_policy,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.entity_relations import (
    is_relational_entity_token_model_kind,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.entity_tokens import (
    MORPION_ENTITY_TOKEN_FEATURE_DIM,
    is_morpion_entity_token_model_kind,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_schema import (
    DEFAULT_MORPION_FEATURE_SUBSET_NAME,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.legacy_graph.config import (
    legacy_graph_config_from_dict,
)

from .bootstrap_errors import InvalidReevaluationBlendAlphaError
from .evaluator_config import MorpionEvaluatorsConfig, MorpionEvaluatorSpec
from .pipeline_config import (
    DEFAULT_MORPION_EVALUATOR_UPDATE_POLICY,
    DEFAULT_MORPION_PIPELINE_MODE,
    DEFAULT_MORPION_TRAINING_EXPORT_MODE,
    MorpionEvaluatorUpdatePolicy,
    MorpionPipelineMode,
    MorpionTrainingExportMode,
)
from .pv_family_targets import PvFamilyTargetPolicy
from .record_status import (
    MORPION_BOOTSTRAP_GAME,
    MORPION_BOOTSTRAP_INITIAL_PATTERN,
    MORPION_BOOTSTRAP_INITIAL_POINT_COUNT,
    MORPION_BOOTSTRAP_VARIANT,
)

if TYPE_CHECKING:
    from .bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from .pipeline_config import (
        MorpionPipelineStage,
    )

type MorpionRuntimeCheckpointFormat = Literal["json-zst", "sharded", "native-v1"]
type MorpionGrowthStateEvictionPolicy = Literal[
    "none", "cold_expanded", "frontier_cold", "expanded"
]
type MorpionGrowthStateEvictionPayloadMode = Literal["anchor", "delta_when_safe"]


BOOTSTRAP_CONFIG_HASH_METADATA_KEY = "bootstrap_config_hash"
DEFAULT_MORPION_TREE_BRANCH_LIMIT = 128


def _empty_metadata() -> dict[str, object]:
    """Return a typed empty metadata mapping."""
    return {}


def validate_live_checkpoint(seconds: int | None, reserve: int) -> None:
    """Explicit operational opt-in with a construction-inclusive target, not a guarantee."""
    if not isinstance(reserve, int) or isinstance(reserve, bool) or reserve <= 0:
        message = "live_checkpoint_reserve_seconds must be a positive integer."
        raise ValueError(message)
    if seconds is not None and (
        not isinstance(seconds, int)
        or isinstance(seconds, bool)
        or not 0 < reserve < seconds <= 3600
    ):
        message = "live_checkpoint_seconds must exceed its reserve and be at most 3600."
        raise ValueError(message)


def validate_growth_batch(new_nodes: int | None, seconds: float | None) -> None:
    """Soft publication targets never limit an individual rollout."""
    # Exact JSON numeric types exclude booleans and custom numeric subclasses.
    node_type, seconds_type = type(new_nodes), type(seconds)
    if new_nodes is not None and (node_type is not int or new_nodes <= 0):
        message = "growth_batch_new_nodes must be a positive integer or None"
        raise ValueError(message)
    if seconds is not None and (
        seconds_type not in (int, float) or not math.isfinite(seconds) or seconds <= 0
    ):
        message = "growth_batch_seconds must be finite and positive or None"
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class MorpionBootstrapRuntimeConfig:
    """Runtime controls for one persistent Morpion bootstrap run."""

    save_after_tree_growth_factor: float
    save_after_seconds: float
    max_growth_steps_per_cycle: int
    tree_branch_limit: int
    growth_batch_new_nodes: int | None = None
    growth_batch_seconds: float | None = None
    live_checkpoint_seconds: int | None = None
    live_checkpoint_reserve_seconds: int = 300
    reevaluation_blend_alpha: float = 1.0
    min_available_ram_mb: int | None = None
    candidate_checkpoint_load_headroom_factor: float = 60.0
    candidate_checkpoint_load_min_headroom_mb: int = 512
    runtime_checkpoint_format: MorpionRuntimeCheckpointFormat = "json-zst"
    growth_additional_branch_budget: int | None = None
    growth_save_and_exit: bool = False
    growth_skip_training_export: bool = False
    growth_state_eviction_policy: MorpionGrowthStateEvictionPolicy = "none"
    growth_state_eviction_recent_window: int = 1000
    growth_state_rematerialization_cache_size: int = 10000
    growth_state_eviction_scan_interval_steps: int = 100
    growth_state_eviction_scan_node_limit: int = 5000
    growth_state_eviction_payload_mode: MorpionGrowthStateEvictionPayloadMode = "anchor"
    growth_state_eviction_delta_chain_max_depth: int = 32

    def __post_init__(self) -> None:
        """Validate runtime scalar controls."""
        validate_growth_batch(self.growth_batch_new_nodes, self.growth_batch_seconds)
        validate_live_checkpoint(
            self.live_checkpoint_seconds, self.live_checkpoint_reserve_seconds
        )
        if isinstance(self.reevaluation_blend_alpha, bool) or not (
            0.0 <= self.reevaluation_blend_alpha <= 1.0
        ):
            raise InvalidReevaluationBlendAlphaError
        if self.min_available_ram_mb is not None and (
            isinstance(self.min_available_ram_mb, bool) or self.min_available_ram_mb < 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.min_available_ram_mb"
            )
        if (
            isinstance(self.candidate_checkpoint_load_headroom_factor, bool)
            or self.candidate_checkpoint_load_headroom_factor < 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_float(
                "runtime.candidate_checkpoint_load_headroom_factor"
            )
        if (
            isinstance(self.candidate_checkpoint_load_min_headroom_mb, bool)
            or self.candidate_checkpoint_load_min_headroom_mb < 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.candidate_checkpoint_load_min_headroom_mb"
            )
        if self.runtime_checkpoint_format not in {"json-zst", "sharded", "native-v1"}:
            raise MalformedMorpionBootstrapConfigError.invalid_required_str(
                "runtime.runtime_checkpoint_format"
            )
        if self.growth_additional_branch_budget is not None and (
            isinstance(self.growth_additional_branch_budget, bool)
            or self.growth_additional_branch_budget <= 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.growth_additional_branch_budget"
            )
        if not isinstance(self.growth_save_and_exit, bool):
            raise MalformedMorpionBootstrapConfigError.invalid_bool(
                "runtime.growth_save_and_exit"
            )
        if not isinstance(self.growth_skip_training_export, bool):
            raise MalformedMorpionBootstrapConfigError.invalid_bool(
                "runtime.growth_skip_training_export"
            )
        if self.growth_state_eviction_policy not in {
            "none",
            "cold_expanded",
            "frontier_cold",
            "expanded",
        }:
            raise MalformedMorpionBootstrapConfigError.invalid_required_str(
                "runtime.growth_state_eviction_policy"
            )
        if self.growth_state_eviction_policy == "expanded":
            object.__setattr__(
                self,
                "growth_state_eviction_policy",
                "cold_expanded",
            )
        if (
            isinstance(self.growth_state_eviction_recent_window, bool)
            or self.growth_state_eviction_recent_window < 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.growth_state_eviction_recent_window"
            )
        if (
            isinstance(self.growth_state_rematerialization_cache_size, bool)
            or self.growth_state_rematerialization_cache_size < 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.growth_state_rematerialization_cache_size"
            )
        if (
            isinstance(self.growth_state_eviction_scan_interval_steps, bool)
            or self.growth_state_eviction_scan_interval_steps <= 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.growth_state_eviction_scan_interval_steps"
            )
        if (
            isinstance(self.growth_state_eviction_scan_node_limit, bool)
            or self.growth_state_eviction_scan_node_limit <= 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.growth_state_eviction_scan_node_limit"
            )
        if self.growth_state_eviction_payload_mode not in {
            "anchor",
            "delta_when_safe",
        }:
            raise MalformedMorpionBootstrapConfigError.invalid_required_str(
                "runtime.growth_state_eviction_payload_mode"
            )
        if (
            isinstance(self.growth_state_eviction_delta_chain_max_depth, bool)
            or self.growth_state_eviction_delta_chain_max_depth <= 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "runtime.growth_state_eviction_delta_chain_max_depth"
            )


@dataclass(frozen=True, slots=True)
class MorpionBootstrapDatasetConfig:
    """Dataset extraction controls for one persistent Morpion bootstrap run."""

    require_exact_or_terminal: bool
    min_depth: int | None
    min_visit_count: int | None
    max_rows: int | None
    use_backed_up_value: bool | None
    family_target_policy: PvFamilyTargetPolicy = "none"
    family_prediction_blend: float = 0.25
    target_source: TargetSource | None = None
    value_supervision_policy: str | None = None
    dataset_sampling_policy: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Refuse ambiguous combinations without changing historical defaults."""
        from chipiron.environments.morpion.learning.value_supervision import (
            supervision_metadata,
            validate_sampling_policy,
        )

        validate_sampling_policy(self.dataset_sampling_policy)
        if self.dataset_sampling_policy is not None and (
            self.target_source != "effective"
            or self.family_target_policy != "none"
            or self.max_rows is None
            or self.max_rows <= 0
        ):
            raise ValueError(  # noqa: TRY003
                "Representative sampling requires effective targets and a positive Dataset cap."
            )
        supervision_metadata(self.value_supervision_policy)
        if self.value_supervision_policy is not None and (
            self.target_source != "effective" or self.family_target_policy != "none"
        ):
            raise ValueError(  # noqa: TRY003
                "A/D supervision requires effective targets without family adjustment."
            )
        validate_target_policy(self.target_source, self.use_backed_up_value)


@dataclass(frozen=True, slots=True)
class MorpionBootstrapRolloutConfig:
    """Search expansion rollout settings for Morpion bootstrap.

    Disabled by default to preserve old Python launcher behavior.
    ``max_extra_steps=None`` means Anemone rollout continues until a normal stop
    condition. An explicit ``allocation_count`` opts into uniform selective
    allocation and requires a separate allocation seed. Value-only mode admits
    natural continuations only with a separately bound managed resource context.
    Selective settings are fixed for the lifetime of a persisted run.
    """

    enabled: bool = False
    max_extra_steps: int | None = None
    action_selector_kind: str = "random_legal_prefer_openable"
    random_seed: int | None = 0
    stop_on_existing_node: bool = False
    allocation_count: int | None = None
    allocation_random_seed: int | None = None
    evidence_mode: str | None = None

    def __post_init__(self) -> None:
        """Validate rollout scalar controls."""
        if self.evidence_mode not in (None, "value_only"):
            message = "Unsupported rollout evidence mode."
            raise MalformedMorpionBootstrapConfigError(message)
        if isinstance(self.max_extra_steps, bool) or (
            self.max_extra_steps is not None
            and not isinstance(cast("object", self.max_extra_steps), int)
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "search.rollout.max_extra_steps"
            )
        if self.max_extra_steps is not None and self.max_extra_steps < 0:
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "search.rollout.max_extra_steps"
            )
        if isinstance(self.random_seed, bool) or (
            self.random_seed is not None
            and not isinstance(cast("object", self.random_seed), int)
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "search.rollout.random_seed"
            )
        if self.allocation_count is None:
            if (
                self.allocation_random_seed is not None
                or self.evidence_mode is not None
            ):
                message = "An allocation seed requires an explicit allocation count."
                raise MalformedMorpionBootstrapConfigError(message)
            return
        if (
            isinstance(self.allocation_count, bool)
            or not isinstance(cast("object", self.allocation_count), int)
            or self.allocation_count <= 0
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "search.rollout.allocation_count"
            )
        if isinstance(self.allocation_random_seed, bool) or not isinstance(
            self.allocation_random_seed, int
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_int(
                "search.rollout.allocation_random_seed"
            )
        if not self.enabled or (
            self.max_extra_steps is None and self.evidence_mode != "value_only"
        ):
            message = "Selective allocation requires enabled, bounded rollouts."
            raise MalformedMorpionBootstrapConfigError(message)
        if self.evidence_mode == "value_only" and (
            self.stop_on_existing_node
            or self.action_selector_kind != "random_legal_prefer_openable"
        ):
            message = "Value-only rollout requires native prefer-openable continuation without existing-node stops."
            raise MalformedMorpionBootstrapConfigError(message)
        if self.random_seed is None or self.random_seed == self.allocation_random_seed:
            message = "Selective allocation requires distinct explicit continuation and allocation seeds."
            raise MalformedMorpionBootstrapConfigError(message)


@dataclass(frozen=True, slots=True)
class MorpionBootstrapSearchConfig:
    """Search behavior controls for one persistent Morpion bootstrap run."""

    backend: str = field(default="python", kw_only=True)

    rollout: MorpionBootstrapRolloutConfig = field(
        default_factory=MorpionBootstrapRolloutConfig
    )

    def __post_init__(self) -> None:
        """Reject unknown persisted backend identities."""
        if self.backend not in ("python", "rust"):
            message = "search.backend must be python or rust."
            raise MalformedMorpionBootstrapConfigError(message)


@dataclass(frozen=True, slots=True)
class MorpionBootstrapExperimentIdentityConfig:
    """Semantic identity fields that define one Morpion bootstrap run."""

    game: str
    variant: str
    initial_pattern: str
    initial_point_count: int


@dataclass(frozen=True, slots=True)
class MorpionBootstrapConfig:
    """Canonical persisted configuration for one Morpion bootstrap run."""

    experiment: MorpionBootstrapExperimentIdentityConfig
    runtime: MorpionBootstrapRuntimeConfig
    dataset: MorpionBootstrapDatasetConfig
    evaluators: MorpionEvaluatorsConfig
    search: MorpionBootstrapSearchConfig = field(
        default_factory=MorpionBootstrapSearchConfig
    )
    validation_fraction: float = 0.2
    validation_seed: int = 0
    training_device: str = "auto"
    evaluator_update_policy: MorpionEvaluatorUpdatePolicy = (
        DEFAULT_MORPION_EVALUATOR_UPDATE_POLICY
    )
    pipeline_mode: MorpionPipelineMode = DEFAULT_MORPION_PIPELINE_MODE
    training_export_mode: MorpionTrainingExportMode = (
        DEFAULT_MORPION_TRAINING_EXPORT_MODE
    )
    metadata: dict[str, object] = field(default_factory=_empty_metadata)

    def __post_init__(self) -> None:
        """Validate top-level persisted training controls."""
        if (
            not isinstance(self.training_device, str)
            or not self.training_device.strip()
        ):
            raise MalformedMorpionBootstrapConfigError.invalid_non_empty_str(
                "training_device"
            )


class MalformedMorpionBootstrapConfigError(TypeError):
    """Raised when one persisted bootstrap config payload is malformed."""

    @classmethod
    def invalid_json(cls, path: str | Path) -> MalformedMorpionBootstrapConfigError:
        """Return the invalid persisted JSON config error."""
        return cls(f"Morpion bootstrap config at {path!s} is not valid JSON.")

    @classmethod
    def invalid_top_level_mapping(cls) -> MalformedMorpionBootstrapConfigError:
        """Return the malformed top-level payload error."""
        return cls("Morpion bootstrap config must be a mapping with string keys.")

    @classmethod
    def invalid_section(cls, section_name: str) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed section error."""
        return cls(
            f"Morpion bootstrap config field `{section_name}` must be a mapping."
        )

    @classmethod
    def unexpected_fields(
        cls,
        section_name: str,
        field_names: set[str],
    ) -> MalformedMorpionBootstrapConfigError:
        """Return one unexpected-fields error."""
        return cls(
            f"Morpion bootstrap config field `{section_name}` has unexpected fields "
            f"{sorted(field_names)!r}."
        )

    @classmethod
    def invalid_required_str(
        cls,
        field_name: str,
    ) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed required-string field error."""
        return cls(f"Morpion bootstrap config field `{field_name}` must be a string.")

    @classmethod
    def invalid_non_empty_str(
        cls,
        field_name: str,
    ) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed non-empty-string field error."""
        return cls(
            f"Morpion bootstrap config field `{field_name}` must be a non-empty string."
        )

    @classmethod
    def invalid_bool(cls, field_name: str) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed bool field error."""
        return cls(f"Morpion bootstrap config field `{field_name}` must be a bool.")

    @classmethod
    def invalid_int(cls, field_name: str) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed integer-like field error."""
        return cls(
            f"Morpion bootstrap config field `{field_name}` must be integer-like."
        )

    @classmethod
    def invalid_float(cls, field_name: str) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed float-like field error."""
        return cls(f"Morpion bootstrap config field `{field_name}` must be float-like.")

    @classmethod
    def invalid_metadata(cls) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed metadata field error."""
        return cls("Morpion bootstrap config field `metadata` must be a mapping.")

    @classmethod
    def invalid_evaluators(
        cls,
    ) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed evaluators field error."""
        return cls(
            "Morpion bootstrap config field `evaluators` must contain a valid "
            "Morpion evaluator mapping."
        )

    @classmethod
    def invalid_feature_names(
        cls,
        field_name: str,
    ) -> MalformedMorpionBootstrapConfigError:
        """Return one malformed feature-names field error."""
        return cls(
            f"Morpion bootstrap config field `{field_name}` must be a list or tuple of strings."
        )


class UnsafeMorpionBootstrapConfigChangeError(ValueError):
    """Raised when one relaunch changes unsafe bootstrap config fields."""


class IncompatibleStageBootstrapConfigError(ValueError):
    """Raised when one worker drifts from the persisted bootstrap config."""

    @classmethod
    def for_field(
        cls,
        *,
        stage: str,
        field_name: str,
        persisted_value: object,
        requested_value: object,
        stage_uses_field: bool,
    ) -> IncompatibleStageBootstrapConfigError:
        """Build one deterministic stage/config compatibility error."""
        stage_message = (
            f"field {field_name!r} is used by {stage}"
            if stage_uses_field
            else f"field {field_name!r} differs from the persisted bootstrap config"
        )
        return cls(
            "Incompatible Morpion bootstrap config for "
            f"pipeline stage {stage!r}: {stage_message}, but bootstrap config is "
            "already persisted. Change bootstrap_config.json intentionally or start "
            "a new work_dir "
            f"(persisted={persisted_value!r}, requested={requested_value!r})."
        )


# These fields control growth worker batching/checkpoint cadence and are
# intentionally mutable between relaunches. They affect how much search work a
# process does and when it checkpoints, but not the persisted experiment
# protocol used by dataset/training/reevaluation.
GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS = frozenset({
    "max_growth_steps_per_cycle",
    "growth_batch_new_nodes",
    "growth_batch_seconds",
    "tree_branch_limit",
    "reevaluation_blend_alpha",
    "min_available_ram_mb",
    "candidate_checkpoint_load_headroom_factor",
    "candidate_checkpoint_load_min_headroom_mb",
    "save_after_seconds",
    "save_after_tree_growth_factor",
    "growth_additional_branch_budget",
    "growth_save_and_exit",
    "growth_skip_training_export",
})

GROWTH_SEARCH_BOOTSTRAP_STAGE_VALUE_FIELDS = frozenset({
    "rollout_after_opening",
    "rollout_max_extra_steps",
    "rollout_action_selector_kind",
    "rollout_random_seed",
    "rollout_stop_on_existing_node",
    "rollout_allocation_count",
    "rollout_allocation_random_seed",
    "rollout_evidence_mode",
})

GROWTH_SEARCH_BOOTSTRAP_CONFIG_DIFF_FIELDS = frozenset({
    "search.rollout.enabled",
    "search.rollout.max_extra_steps",
    "search.rollout.action_selector_kind",
    "search.rollout.random_seed",
    "search.rollout.stop_on_existing_node",
    "search.rollout.allocation_count",
    "search.rollout.allocation_random_seed",
    "search.rollout.evidence_mode",
})

STAGE_IRRELEVANT_BOOTSTRAP_CONFIG_FIELDS: dict[str, frozenset[str]] = {
    "dataset": GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS,
    "dataset_worker": GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS,
    "training": GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS,
    "training_worker": GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS,
    "reevaluation": GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS,
}

RUNTIME_RELAUNCH_MUTABLE_BOOTSTRAP_CONFIG_FIELDS = (
    GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS
)


def bootstrap_config_from_args(args: MorpionBootstrapArgs) -> MorpionBootstrapConfig:
    """Build the canonical persisted bootstrap config from current args."""
    from .execution_policy import policy_metadata
    from .execution_policy import validate_supported as validate_execution_policy
    from .reevaluation_queue import DEFAULT_POLICY as QUEUE_POLICY
    from .reevaluation_queue import KEY as QUEUE_KEY

    validate_execution_policy(args)
    if args.live_checkpoint_seconds is not None:
        from .continuous_contract import Policy

        if not (
            args.continual_learning is not None
            and isinstance(args.learning_schedule, Policy)
            and args.learning_schedule.activation == "owned_cold_model_only_v1"
            and args.queued_reevaluation
            and (
                (
                    args.search.backend == "python"
                    and args.runtime_checkpoint_format == "sharded"
                    and args.search.rollout.evidence_mode == "value_only"
                )
                or (
                    args.search.backend == "rust"
                    and args.runtime_checkpoint_format == "native-v1"
                    and not args.search.rollout.enabled
                    and args.search.rollout.evidence_mode is None
                )
            )
            and args.dataset_sampling_policy is not None
            and args.max_rows is not None
            and args.max_rows > 0
            and args.training_max_rows is None
        ):
            message = "Live checkpoints require explicit continuous model-only activation, queued reevaluation, a supported backend search profile, representative sampling and a finite Dataset cap without a Training prefix."
            raise ValueError(message)
    if args.learning_schedule is not None:
        args.learning_schedule.validate_supported(args)

    return MorpionBootstrapConfig(
        experiment=MorpionBootstrapExperimentIdentityConfig(
            game=MORPION_BOOTSTRAP_GAME,
            variant=MORPION_BOOTSTRAP_VARIANT,
            initial_pattern=MORPION_BOOTSTRAP_INITIAL_PATTERN,
            initial_point_count=MORPION_BOOTSTRAP_INITIAL_POINT_COUNT,
        ),
        runtime=MorpionBootstrapRuntimeConfig(
            save_after_tree_growth_factor=args.save_after_tree_growth_factor,
            save_after_seconds=args.save_after_seconds,
            max_growth_steps_per_cycle=args.max_growth_steps_per_cycle,
            growth_batch_new_nodes=args.growth_batch_new_nodes,
            growth_batch_seconds=args.growth_batch_seconds,
            live_checkpoint_seconds=args.live_checkpoint_seconds,
            live_checkpoint_reserve_seconds=args.live_checkpoint_reserve_seconds,
            tree_branch_limit=args.tree_branch_limit,
            reevaluation_blend_alpha=args.reevaluation_blend_alpha,
            min_available_ram_mb=args.min_available_ram_mb,
            candidate_checkpoint_load_headroom_factor=(
                args.candidate_checkpoint_load_headroom_factor
            ),
            candidate_checkpoint_load_min_headroom_mb=(
                args.candidate_checkpoint_load_min_headroom_mb
            ),
            runtime_checkpoint_format=args.runtime_checkpoint_format,
            growth_additional_branch_budget=args.growth_additional_branch_budget,
            growth_save_and_exit=args.growth_save_and_exit,
            growth_skip_training_export=args.growth_skip_training_export,
            growth_state_eviction_policy=args.growth_state_eviction_policy,
            growth_state_eviction_recent_window=(
                args.growth_state_eviction_recent_window
            ),
            growth_state_rematerialization_cache_size=(
                args.growth_state_rematerialization_cache_size
            ),
            growth_state_eviction_scan_interval_steps=(
                args.growth_state_eviction_scan_interval_steps
            ),
            growth_state_eviction_scan_node_limit=(
                args.growth_state_eviction_scan_node_limit
            ),
            growth_state_eviction_payload_mode=(
                args.growth_state_eviction_payload_mode
            ),
            growth_state_eviction_delta_chain_max_depth=(
                args.growth_state_eviction_delta_chain_max_depth
            ),
        ),
        dataset=MorpionBootstrapDatasetConfig(
            require_exact_or_terminal=args.require_exact_or_terminal,
            min_depth=args.min_depth,
            min_visit_count=args.min_visit_count,
            max_rows=args.max_rows,
            use_backed_up_value=args.use_backed_up_value,
            target_source=args.dataset_target_source,
            value_supervision_policy=args.value_supervision_policy,
            dataset_sampling_policy=args.dataset_sampling_policy,
            family_target_policy=args.dataset_family_target_policy,
            family_prediction_blend=args.dataset_family_prediction_blend,
        ),
        evaluators=args.resolved_evaluators_config(),
        search=args.search,
        validation_fraction=args.validation_fraction,
        validation_seed=args.validation_seed,
        training_device=args.training_device,
        evaluator_update_policy=args.evaluator_update_policy,
        pipeline_mode=args.pipeline_mode,
        training_export_mode=args.training_export_mode,
        metadata=policy_metadata(args)
        | ({QUEUE_KEY: dict(QUEUE_POLICY)} if args.queued_reevaluation else {})
        | (
            {
                **(
                    {"learning_schedule": args.learning_schedule.to_metadata()}
                    if args.learning_schedule is not None
                    else {}
                ),
                "continual_learning": args.continual_learning.to_metadata(),
                "continual_training_settings": {
                    "shuffle": args.shuffle,
                    "training_max_rows": args.training_max_rows,
                    "training_row_chunk_size": args.training_row_chunk_size,
                    "skip_evaluator_diagnostics": args.skip_evaluator_diagnostics,
                    "evaluator_diagnostics_max_rows": args.evaluator_diagnostics_max_rows,
                },
            }
            if args.continual_learning is not None
            else {}
        ),
    )


def bootstrap_config_to_dict(config: MorpionBootstrapConfig) -> dict[str, object]:
    """Serialize one bootstrap config into JSON-friendly data."""
    return {
        "experiment": {
            "game": config.experiment.game,
            "variant": config.experiment.variant,
            "initial_pattern": config.experiment.initial_pattern,
            "initial_point_count": config.experiment.initial_point_count,
        },
        "runtime": {
            "save_after_tree_growth_factor": config.runtime.save_after_tree_growth_factor,
            "save_after_seconds": config.runtime.save_after_seconds,
            **(
                {
                    "live_checkpoint_seconds": config.runtime.live_checkpoint_seconds,
                    "live_checkpoint_reserve_seconds": config.runtime.live_checkpoint_reserve_seconds,
                }
                if config.runtime.live_checkpoint_seconds is not None
                else {}
            ),
            "max_growth_steps_per_cycle": config.runtime.max_growth_steps_per_cycle,
            **{
                name: value
                for name in ("growth_batch_new_nodes", "growth_batch_seconds")
                if (value := getattr(config.runtime, name)) is not None
            },
            "tree_branch_limit": config.runtime.tree_branch_limit,
            "reevaluation_blend_alpha": config.runtime.reevaluation_blend_alpha,
            "min_available_ram_mb": config.runtime.min_available_ram_mb,
            "candidate_checkpoint_load_headroom_factor": (
                config.runtime.candidate_checkpoint_load_headroom_factor
            ),
            "candidate_checkpoint_load_min_headroom_mb": (
                config.runtime.candidate_checkpoint_load_min_headroom_mb
            ),
            "runtime_checkpoint_format": config.runtime.runtime_checkpoint_format,
            "growth_additional_branch_budget": (
                config.runtime.growth_additional_branch_budget
            ),
            "growth_save_and_exit": config.runtime.growth_save_and_exit,
            "growth_skip_training_export": config.runtime.growth_skip_training_export,
            "growth_state_eviction_policy": (
                config.runtime.growth_state_eviction_policy
            ),
            "growth_state_eviction_recent_window": (
                config.runtime.growth_state_eviction_recent_window
            ),
            "growth_state_rematerialization_cache_size": (
                config.runtime.growth_state_rematerialization_cache_size
            ),
            "growth_state_eviction_scan_interval_steps": (
                config.runtime.growth_state_eviction_scan_interval_steps
            ),
            "growth_state_eviction_scan_node_limit": (
                config.runtime.growth_state_eviction_scan_node_limit
            ),
            "growth_state_eviction_payload_mode": (
                config.runtime.growth_state_eviction_payload_mode
            ),
            "growth_state_eviction_delta_chain_max_depth": (
                config.runtime.growth_state_eviction_delta_chain_max_depth
            ),
        },
        "dataset": {
            "require_exact_or_terminal": config.dataset.require_exact_or_terminal,
            "min_depth": config.dataset.min_depth,
            "min_visit_count": config.dataset.min_visit_count,
            "max_rows": config.dataset.max_rows,
            "use_backed_up_value": config.dataset.use_backed_up_value,
            **(
                {"target_source": config.dataset.target_source}
                if config.dataset.target_source is not None
                else {}
            ),
            **(
                {"dataset_sampling_policy": config.dataset.dataset_sampling_policy}
                if config.dataset.dataset_sampling_policy is not None
                else {}
            ),
            **(
                {"value_supervision_policy": config.dataset.value_supervision_policy}
                if config.dataset.value_supervision_policy is not None
                else {}
            ),
            "family_target_policy": config.dataset.family_target_policy,
            "family_prediction_blend": config.dataset.family_prediction_blend,
        },
        "search": {
            **(
                {"backend": config.search.backend}
                if config.search.backend != "python"
                else {}
            ),
            "rollout": {
                "enabled": config.search.rollout.enabled,
                "max_extra_steps": config.search.rollout.max_extra_steps,
                "action_selector_kind": config.search.rollout.action_selector_kind,
                "random_seed": config.search.rollout.random_seed,
                "stop_on_existing_node": config.search.rollout.stop_on_existing_node,
                **(
                    {"evidence_mode": config.search.rollout.evidence_mode}
                    if config.search.rollout.evidence_mode is not None
                    else {}
                ),
                **(
                    {
                        "allocation_count": config.search.rollout.allocation_count,
                        "allocation_random_seed": config.search.rollout.allocation_random_seed,
                    }
                    if config.search.rollout.allocation_count is not None
                    else {}
                ),
            },
        },
        "evaluators": _evaluators_config_to_dict(config.evaluators),
        "validation_fraction": config.validation_fraction,
        "validation_seed": config.validation_seed,
        "training_device": config.training_device,
        "evaluator_update_policy": config.evaluator_update_policy,
        "pipeline_mode": config.pipeline_mode,
        "training_export_mode": config.training_export_mode,
        "metadata": dict(config.metadata),
    }


def bootstrap_config_from_dict(data: object) -> MorpionBootstrapConfig:
    """Deserialize one bootstrap config from JSON-friendly data."""
    if not _is_str_key_mapping(data):
        raise MalformedMorpionBootstrapConfigError.invalid_top_level_mapping()

    payload = cast("Mapping[str, object]", data)
    experiment = _require_section_mapping(
        payload.get("experiment"), section_name="experiment"
    )
    runtime = _require_section_mapping(payload.get("runtime"), section_name="runtime")
    dataset = _require_section_mapping(payload.get("dataset"), section_name="dataset")
    evaluators_data = _require_section_mapping(
        payload.get("evaluators"),
        section_name="evaluators",
    )
    evaluator_entries = _require_section_mapping(
        evaluators_data.get("evaluators"),
        section_name="evaluators.evaluators",
    )

    try:
        evaluators = MorpionEvaluatorsConfig(
            evaluators={
                evaluator_name: _evaluator_spec_from_config_payload(
                    evaluator_name=evaluator_name,
                    spec_payload=spec_payload,
                )
                for evaluator_name, spec_payload in evaluator_entries.items()
            }
        )
    except (TypeError, ValueError) as exc:
        raise MalformedMorpionBootstrapConfigError.invalid_evaluators() from exc

    return MorpionBootstrapConfig(
        experiment=MorpionBootstrapExperimentIdentityConfig(
            game=_required_str(experiment.get("game"), field_name="experiment.game"),
            variant=_required_str(
                experiment.get("variant"),
                field_name="experiment.variant",
            ),
            initial_pattern=_required_str(
                experiment.get("initial_pattern"),
                field_name="experiment.initial_pattern",
            ),
            initial_point_count=_coerce_int(
                experiment.get("initial_point_count"),
                field_name="experiment.initial_point_count",
            ),
        ),
        runtime=MorpionBootstrapRuntimeConfig(
            save_after_tree_growth_factor=_coerce_float(
                runtime.get("save_after_tree_growth_factor"),
                field_name="runtime.save_after_tree_growth_factor",
            ),
            save_after_seconds=_coerce_float(
                runtime.get("save_after_seconds"),
                field_name="runtime.save_after_seconds",
            ),
            max_growth_steps_per_cycle=_coerce_int(
                runtime.get("max_growth_steps_per_cycle"),
                field_name="runtime.max_growth_steps_per_cycle",
            ),
            growth_batch_new_nodes=cast(
                "int | None", runtime.get("growth_batch_new_nodes")
            ),
            growth_batch_seconds=cast(
                "float | None", runtime.get("growth_batch_seconds")
            ),
            live_checkpoint_seconds=cast(
                "int | None", runtime.get("live_checkpoint_seconds")
            ),
            live_checkpoint_reserve_seconds=cast(
                "int", runtime.get("live_checkpoint_reserve_seconds", 300)
            ),
            tree_branch_limit=_coerce_int(
                runtime.get(
                    "tree_branch_limit",
                    DEFAULT_MORPION_TREE_BRANCH_LIMIT,
                ),
                field_name="runtime.tree_branch_limit",
            ),
            reevaluation_blend_alpha=_coerce_float(
                runtime.get("reevaluation_blend_alpha", 1.0),
                field_name="runtime.reevaluation_blend_alpha",
            ),
            min_available_ram_mb=_optional_int(
                runtime.get("min_available_ram_mb"),
                field_name="runtime.min_available_ram_mb",
            ),
            candidate_checkpoint_load_headroom_factor=_coerce_float(
                runtime.get("candidate_checkpoint_load_headroom_factor", 60.0),
                field_name="runtime.candidate_checkpoint_load_headroom_factor",
            ),
            candidate_checkpoint_load_min_headroom_mb=_coerce_int(
                runtime.get("candidate_checkpoint_load_min_headroom_mb", 512),
                field_name="runtime.candidate_checkpoint_load_min_headroom_mb",
            ),
            runtime_checkpoint_format=cast(
                "MorpionRuntimeCheckpointFormat",
                _required_str(
                    runtime.get("runtime_checkpoint_format", "json-zst"),
                    field_name="runtime.runtime_checkpoint_format",
                ),
            ),
            growth_additional_branch_budget=_optional_int(
                runtime.get("growth_additional_branch_budget"),
                field_name="runtime.growth_additional_branch_budget",
            ),
            growth_save_and_exit=_required_bool(
                runtime.get("growth_save_and_exit", False),
                field_name="runtime.growth_save_and_exit",
            ),
            growth_skip_training_export=_required_bool(
                runtime.get("growth_skip_training_export", False),
                field_name="runtime.growth_skip_training_export",
            ),
            growth_state_eviction_policy=cast(
                "MorpionGrowthStateEvictionPolicy",
                _required_str(
                    runtime.get("growth_state_eviction_policy", "none"),
                    field_name="runtime.growth_state_eviction_policy",
                ),
            ),
            growth_state_eviction_recent_window=_coerce_int(
                runtime.get("growth_state_eviction_recent_window", 1000),
                field_name="runtime.growth_state_eviction_recent_window",
            ),
            growth_state_rematerialization_cache_size=_coerce_int(
                runtime.get("growth_state_rematerialization_cache_size", 10000),
                field_name="runtime.growth_state_rematerialization_cache_size",
            ),
            growth_state_eviction_scan_interval_steps=_coerce_int(
                runtime.get("growth_state_eviction_scan_interval_steps", 100),
                field_name="runtime.growth_state_eviction_scan_interval_steps",
            ),
            growth_state_eviction_scan_node_limit=_coerce_int(
                runtime.get("growth_state_eviction_scan_node_limit", 5000),
                field_name="runtime.growth_state_eviction_scan_node_limit",
            ),
            growth_state_eviction_payload_mode=cast(
                "MorpionGrowthStateEvictionPayloadMode",
                _required_str(
                    runtime.get("growth_state_eviction_payload_mode", "anchor"),
                    field_name="runtime.growth_state_eviction_payload_mode",
                ),
            ),
            growth_state_eviction_delta_chain_max_depth=_coerce_int(
                runtime.get("growth_state_eviction_delta_chain_max_depth", 32),
                field_name="runtime.growth_state_eviction_delta_chain_max_depth",
            ),
        ),
        dataset=MorpionBootstrapDatasetConfig(
            require_exact_or_terminal=_required_bool(
                dataset.get("require_exact_or_terminal"),
                field_name="dataset.require_exact_or_terminal",
            ),
            min_depth=_optional_int(
                dataset.get("min_depth"),
                field_name="dataset.min_depth",
            ),
            min_visit_count=_optional_int(
                dataset.get("min_visit_count"),
                field_name="dataset.min_visit_count",
            ),
            max_rows=_optional_int(
                dataset.get("max_rows"),
                field_name="dataset.max_rows",
            ),
            use_backed_up_value=(
                None
                if dataset.get("target_source") is not None
                and dataset.get("use_backed_up_value") is None
                else _required_bool(
                    dataset.get("use_backed_up_value"),
                    field_name="dataset.use_backed_up_value",
                )
            ),
            target_source=cast("TargetSource | None", dataset.get("target_source")),
            dataset_sampling_policy=cast(
                "dict[str, Any] | None", dataset.get("dataset_sampling_policy")
            ),
            value_supervision_policy=cast(
                "str | None", dataset.get("value_supervision_policy")
            ),
            family_target_policy=cast(
                "PvFamilyTargetPolicy",
                _required_str(
                    dataset.get("family_target_policy", "none"),
                    field_name="dataset.family_target_policy",
                ),
            ),
            family_prediction_blend=_coerce_float(
                dataset.get("family_prediction_blend", 0.25),
                field_name="dataset.family_prediction_blend",
            ),
        ),
        evaluators=evaluators,
        search=_search_config_from_payload(payload.get("search")),
        validation_fraction=_coerce_float(
            payload.get("validation_fraction", 0.2),
            field_name="validation_fraction",
        ),
        validation_seed=_coerce_int(
            payload.get("validation_seed", 0),
            field_name="validation_seed",
        ),
        training_device=_required_non_empty_str(
            payload.get("training_device", "auto"),
            field_name="training_device",
        ),
        evaluator_update_policy=cast(
            "MorpionEvaluatorUpdatePolicy",
            _required_str(
                payload.get(
                    "evaluator_update_policy",
                    DEFAULT_MORPION_EVALUATOR_UPDATE_POLICY,
                ),
                field_name="evaluator_update_policy",
            ),
        ),
        pipeline_mode=cast(
            "MorpionPipelineMode",
            _required_str(
                payload.get("pipeline_mode", DEFAULT_MORPION_PIPELINE_MODE),
                field_name="pipeline_mode",
            ),
        ),
        training_export_mode=cast(
            "MorpionTrainingExportMode",
            _required_str(
                payload.get(
                    "training_export_mode",
                    DEFAULT_MORPION_TRAINING_EXPORT_MODE,
                ),
                field_name="training_export_mode",
            ),
        ),
        metadata=_metadata_dict(payload.get("metadata")),
    )


def load_bootstrap_config(path: str | Path) -> MorpionBootstrapConfig:
    """Load one persisted bootstrap config from JSON."""
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MalformedMorpionBootstrapConfigError.invalid_json(path) from exc
    return bootstrap_config_from_dict(loaded)


def save_bootstrap_config(config: MorpionBootstrapConfig, path: str | Path) -> None:
    """Persist one bootstrap config as canonical UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        bootstrap_config_to_canonical_json(config) + "\n",
        encoding="utf-8",
    )


def bootstrap_config_to_canonical_json(config: MorpionBootstrapConfig) -> str:
    """Return one stable canonical JSON string for hashing or persistence."""
    return json.dumps(
        bootstrap_config_to_dict(config),
        indent=2,
        sort_keys=True,
    )


def bootstrap_config_sha256(config: MorpionBootstrapConfig) -> str:
    """Return a stable hash for one canonical bootstrap config."""
    return hashlib.sha256(
        bootstrap_config_to_canonical_json(config).encode("utf-8")
    ).hexdigest()


def validate_explicit_epoch_requests(
    args: MorpionBootstrapArgs,
    saved: MorpionBootstrapConfig,
) -> None:
    """Refuse conflicting explicit epochs before adopting a frozen recipe.

    Named presets keep their own precedence over the single-model option. Only
    matching saved evaluators have a frozen epoch value to compare here; other
    configuration compatibility checks retain their existing responsibilities.
    """
    if args.uses_generated_epoch_defaults:
        return
    previous = saved.evaluators.evaluators
    for name, spec in args.resolved_evaluators_config().evaluators.items():
        if name in previous and spec.num_epochs != previous[name].num_epochs:
            raise IncompatibleStageBootstrapConfigError.for_field(
                stage="scientific",
                field_name=f"evaluators.{name}.num_epochs",
                persisted_value=previous[name].num_epochs,
                requested_value=spec.num_epochs,
                stage_uses_field=True,
            )


def preserve_saved_generated_epochs(
    requested: MorpionBootstrapConfig,
    saved: MorpionBootstrapConfig,
) -> MorpionBootstrapConfig:
    """Preserve resolved epochs when a historical preset is expanded again."""
    previous = saved.evaluators.evaluators
    evaluators = {
        name: replace(spec, num_epochs=previous[name].num_epochs)
        if name in previous
        else spec
        for name, spec in requested.evaluators.evaluators.items()
    }
    return replace(requested, evaluators=MorpionEvaluatorsConfig(evaluators=evaluators))


def preserve_legacy_generated_epochs(
    requested: MorpionBootstrapConfig,
) -> MorpionBootstrapConfig:
    """Interpret a pre-config-file run's generated preset with its old default."""
    evaluators = {
        name: replace(spec, num_epochs=5)
        for name, spec in requested.evaluators.evaluators.items()
    }
    return replace(requested, evaluators=MorpionEvaluatorsConfig(evaluators=evaluators))


def preserve_generated_batch_sizes(
    args: MorpionBootstrapArgs,
    requested: MorpionBootstrapConfig,
    saved: MorpionBootstrapConfig | None = None,
) -> MorpionBootstrapConfig:
    """Keep regenerated batches from migrating an existing training recipe.

    Call only for an existing workspace. An explicit catalog or single-model
    override retains its intent. Pre-config-file presets use their historical
    64/8 recipe; the old single-model entrypoint always defaulted to 64.
    """
    if args.evaluators_config is not None or (
        args.evaluator_family_preset is None and args.batch_size is not None
    ):
        return requested
    previous = {} if saved is None else saved.evaluators.evaluators
    evaluators = {}
    for name, spec in requested.evaluators.evaluators.items():
        if name in previous:
            spec = replace(spec, batch_size=previous[name].batch_size)
        elif saved is None:
            historical_batch = (
                8
                if args.evaluator_family_preset is not None
                and spec.model_type not in {"linear", "mlp"}
                else 64
            )
            spec = replace(spec, batch_size=historical_batch)
        evaluators[name] = spec
    return replace(requested, evaluators=MorpionEvaluatorsConfig(evaluators=evaluators))


def diff_bootstrap_configs(
    previous: MorpionBootstrapConfig,
    current: MorpionBootstrapConfig,
) -> tuple[str, ...]:
    """Return a stable list of changed config field paths."""
    differences: list[str] = []
    differences.extend(
        _diff_dataclass_section(
            previous.experiment, current.experiment, prefix="experiment"
        )
    )
    differences.extend(
        _diff_dataclass_section(previous.runtime, current.runtime, prefix="runtime")
    )
    differences.extend(
        _diff_dataclass_section(previous.dataset, current.dataset, prefix="dataset")
    )
    if previous.search.backend != current.search.backend:
        differences.append("search.backend")
    if previous.evaluators != current.evaluators:
        differences.append("evaluators")
    differences.extend(
        _diff_dataclass_section(
            previous.search.rollout,
            current.search.rollout,
            prefix="search.rollout",
        )
    )
    if previous.validation_fraction != current.validation_fraction:
        differences.append("validation_fraction")
    if previous.validation_seed != current.validation_seed:
        differences.append("validation_seed")
    if previous.evaluator_update_policy != current.evaluator_update_policy:
        differences.append("evaluator_update_policy")
    if previous.pipeline_mode != current.pipeline_mode:
        differences.append("pipeline_mode")
    if previous.training_export_mode != current.training_export_mode:
        differences.append("training_export_mode")
    if previous.metadata != current.metadata:
        differences.append("metadata")
    return tuple(differences)


def validate_bootstrap_config_change(
    previous: MorpionBootstrapConfig,
    current: MorpionBootstrapConfig,
) -> None:
    """Validate whether a relaunch config change can continue one run safely."""
    unsafe_changes = list(
        _diff_dataclass_section(
            previous.experiment,
            current.experiment,
            prefix="experiment",
        )
    )
    if previous.search.backend != current.search.backend:
        unsafe_changes.append("search.backend")
    if (
        previous.search.rollout.allocation_count is not None
        or current.search.rollout.allocation_count is not None
    ):
        unsafe_changes.extend(
            _diff_dataclass_section(
                previous.search.rollout,
                current.search.rollout,
                prefix="search.rollout",
            )
        )
    if previous.dataset.target_source != current.dataset.target_source:
        unsafe_changes.append("dataset.target_source")
    unsafe_changes.extend(
        "dataset." + key
        for key in ("value_supervision_policy", "dataset_sampling_policy")
        if getattr(previous.dataset, key) != getattr(current.dataset, key)
    )
    if previous.dataset.dataset_sampling_policy is not None:
        unsafe_changes.extend(
            key
            for key in ("validation_fraction", "validation_seed")
            if getattr(previous, key) != getattr(current, key)
        )
    if not unsafe_changes:
        return

    rendered_changes = "; ".join(
        f"{field_name}: {_resolve_diff_value(previous, field_name)!r} -> {_resolve_diff_value(current, field_name)!r}"
        for field_name in unsafe_changes
    )
    raise UnsafeMorpionBootstrapConfigChangeError(
        "Unsafe Morpion bootstrap config change(s): " + rendered_changes
    )


def dataset_stage_owned_bootstrap_fields() -> tuple[str, ...]:
    """Return bootstrap-args fields owned by dataset extraction workers."""
    return (
        "require_exact_or_terminal",
        "use_backed_up_value",
        "dataset_target_source",
        "value_supervision_policy",
        "dataset_sampling_policy",
        "dataset_family_target_policy",
        "dataset_family_prediction_blend",
        "min_depth",
        "min_visit_count",
        "max_rows",
        "training_export_mode",
    )


def training_stage_owned_bootstrap_fields() -> tuple[str, ...]:
    """Return bootstrap-args fields owned by training workers."""
    return (
        "batch_size",
        "num_epochs",
        "learning_rate",
        "shuffle",
        "model_kind",
        "hidden_dim",
        "validation_fraction",
        "validation_seed",
        "training_device",
        "evaluators_config",
        "evaluator_family_preset",
        "training_evaluator_names",
        "training_max_rows",
        "training_row_chunk_size",
        "skip_evaluator_diagnostics",
        "evaluator_diagnostics_max_rows",
    )


def growth_stage_owned_bootstrap_fields() -> tuple[str, ...]:
    """Return bootstrap-args fields owned by growth/runtime workers."""
    return (
        "max_growth_steps_per_cycle",
        "growth_batch_new_nodes",
        "growth_batch_seconds",
        "live_checkpoint_seconds",
        "live_checkpoint_reserve_seconds",
        "save_after_tree_growth_factor",
        "save_after_seconds",
        "tree_branch_limit",
        "reevaluation_blend_alpha",
        "min_available_ram_mb",
        "candidate_checkpoint_load_headroom_factor",
        "candidate_checkpoint_load_min_headroom_mb",
        "growth_memory_profile",
        "growth_memory_profile_top_n",
        "growth_memory_profile_sample_nodes",
        "growth_memory_profile_recursive",
        "growth_memory_profile_recursive_max_objects",
        "growth_memory_profile_recursive_max_depth",
        "growth_memory_profile_recursive_max_depth_explicit",
        "growth_memory_profile_recursive_context_node_cap",
        "growth_memory_profile_recursive_events",
        "growth_memory_profile_recursive_complete_map",
        "growth_additional_branch_budget",
        "growth_save_and_exit",
        "growth_skip_training_export",
        "rollout_after_opening",
        "rollout_max_extra_steps",
        "rollout_action_selector_kind",
        "rollout_random_seed",
        "rollout_stop_on_existing_node",
        "rollout_allocation_count",
        "rollout_allocation_random_seed",
        "rollout_evidence_mode",
        "evaluator_update_policy",
        "training_export_mode",
    )


def reevaluation_stage_owned_bootstrap_fields() -> tuple[str, ...]:
    """Return bootstrap-args fields owned by reevaluation workers."""
    return ()


def bootstrap_fields_owned_by_stage(stage: MorpionPipelineStage) -> tuple[str, ...]:
    """Return bootstrap-args fields owned by one pipeline stage."""
    if stage in {"dataset", "dataset_worker"}:
        return dataset_stage_owned_bootstrap_fields()
    if stage in {"training", "training_worker"}:
        return training_stage_owned_bootstrap_fields()
    if stage == "growth":
        return growth_stage_owned_bootstrap_fields()
    if stage == "reevaluation":
        return reevaluation_stage_owned_bootstrap_fields()
    if stage == "loop":
        return (
            *growth_stage_owned_bootstrap_fields(),
            *dataset_stage_owned_bootstrap_fields(),
            *training_stage_owned_bootstrap_fields(),
        )
    # Preserve the runtime fallback for callers outside the typed stage contract.
    return ()  # type: ignore[unreachable]


def validate_stage_bootstrap_config_compatibility(
    *,
    stage: MorpionPipelineStage,
    persisted_config: MorpionBootstrapConfig,
    requested_config: MorpionBootstrapConfig,
) -> None:
    """Validate that one stage matches the persisted bootstrap config."""
    owned_fields = set(bootstrap_fields_owned_by_stage(stage))
    irrelevant_fields = STAGE_IRRELEVANT_BOOTSTRAP_CONFIG_FIELDS.get(stage, frozenset())
    persisted_values = _stage_bootstrap_config_field_values(persisted_config)
    requested_values = _stage_bootstrap_config_field_values(requested_config)
    for field_name in sorted(persisted_values):
        persisted_value = persisted_values[field_name]
        requested_value = requested_values[field_name]
        if field_name in GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS:
            continue
        if (
            stage in {"growth", "loop"}
            and field_name in GROWTH_SEARCH_BOOTSTRAP_STAGE_VALUE_FIELDS
            and persisted_config.search.rollout.allocation_count is None
            and requested_config.search.rollout.allocation_count is None
        ):
            continue
        if field_name in irrelevant_fields:
            continue
        if persisted_value != requested_value:
            raise IncompatibleStageBootstrapConfigError.for_field(
                stage=stage,
                field_name=field_name,
                persisted_value=persisted_value,
                requested_value=requested_value,
                stage_uses_field=_config_field_is_owned_by_stage(
                    field_name,
                    owned_fields,
                ),
            )


def _diff_dataclass_section(
    previous: (
        MorpionBootstrapExperimentIdentityConfig
        | MorpionBootstrapRuntimeConfig
        | MorpionBootstrapDatasetConfig
        | MorpionBootstrapRolloutConfig
    ),
    current: (
        MorpionBootstrapExperimentIdentityConfig
        | MorpionBootstrapRuntimeConfig
        | MorpionBootstrapDatasetConfig
        | MorpionBootstrapRolloutConfig
    ),
    *,
    prefix: str,
) -> list[str]:
    """Return changed field paths for one flat dataclass section."""
    return [
        f"{prefix}.{field_info.name}"
        for field_info in fields(previous)
        if getattr(previous, field_info.name) != getattr(current, field_info.name)
    ]


def _resolve_diff_value(
    config: MorpionBootstrapConfig, dotted_field_name: str
) -> object:
    """Resolve one dotted config field path against one config object."""
    value: object = config
    for field_name in dotted_field_name.split("."):
        value = getattr(value, field_name)
    return value


def _stage_bootstrap_config_field_values(
    config: MorpionBootstrapConfig,
) -> dict[str, object]:
    """Return config values keyed by their closest bootstrap-args field name."""
    return {
        "experiment.game": config.experiment.game,
        "experiment.variant": config.experiment.variant,
        "experiment.initial_pattern": config.experiment.initial_pattern,
        "experiment.initial_point_count": config.experiment.initial_point_count,
        "max_growth_steps_per_cycle": config.runtime.max_growth_steps_per_cycle,
        "growth_batch_new_nodes": config.runtime.growth_batch_new_nodes,
        "growth_batch_seconds": config.runtime.growth_batch_seconds,
        "live_checkpoint_seconds": config.runtime.live_checkpoint_seconds,
        "live_checkpoint_reserve_seconds": config.runtime.live_checkpoint_reserve_seconds,
        "save_after_tree_growth_factor": config.runtime.save_after_tree_growth_factor,
        "save_after_seconds": config.runtime.save_after_seconds,
        "tree_branch_limit": config.runtime.tree_branch_limit,
        "reevaluation_blend_alpha": config.runtime.reevaluation_blend_alpha,
        "min_available_ram_mb": config.runtime.min_available_ram_mb,
        "candidate_checkpoint_load_headroom_factor": (
            config.runtime.candidate_checkpoint_load_headroom_factor
        ),
        "candidate_checkpoint_load_min_headroom_mb": (
            config.runtime.candidate_checkpoint_load_min_headroom_mb
        ),
        "growth_state_eviction_policy": config.runtime.growth_state_eviction_policy,
        "growth_state_eviction_recent_window": (
            config.runtime.growth_state_eviction_recent_window
        ),
        "growth_state_rematerialization_cache_size": (
            config.runtime.growth_state_rematerialization_cache_size
        ),
        "growth_state_eviction_scan_interval_steps": (
            config.runtime.growth_state_eviction_scan_interval_steps
        ),
        "growth_state_eviction_scan_node_limit": (
            config.runtime.growth_state_eviction_scan_node_limit
        ),
        "growth_state_eviction_payload_mode": (
            config.runtime.growth_state_eviction_payload_mode
        ),
        "growth_state_eviction_delta_chain_max_depth": (
            config.runtime.growth_state_eviction_delta_chain_max_depth
        ),
        "growth_additional_branch_budget": (
            config.runtime.growth_additional_branch_budget
        ),
        "growth_save_and_exit": config.runtime.growth_save_and_exit,
        "growth_skip_training_export": config.runtime.growth_skip_training_export,
        "rollout_after_opening": config.search.rollout.enabled,
        "rollout_max_extra_steps": config.search.rollout.max_extra_steps,
        "rollout_action_selector_kind": config.search.rollout.action_selector_kind,
        "rollout_random_seed": config.search.rollout.random_seed,
        "rollout_stop_on_existing_node": config.search.rollout.stop_on_existing_node,
        "rollout_allocation_count": config.search.rollout.allocation_count,
        "rollout_allocation_random_seed": config.search.rollout.allocation_random_seed,
        "rollout_evidence_mode": config.search.rollout.evidence_mode,
        "require_exact_or_terminal": config.dataset.require_exact_or_terminal,
        "min_depth": config.dataset.min_depth,
        "min_visit_count": config.dataset.min_visit_count,
        "max_rows": config.dataset.max_rows,
        "use_backed_up_value": config.dataset.use_backed_up_value,
        "dataset_target_source": config.dataset.target_source,
        "dataset_family_target_policy": config.dataset.family_target_policy,
        "dataset_family_prediction_blend": config.dataset.family_prediction_blend,
        "evaluators": config.evaluators,
        "validation_fraction": config.validation_fraction,
        "validation_seed": config.validation_seed,
        "training_device": config.training_device,
        "evaluator_update_policy": config.evaluator_update_policy,
        "pipeline_mode": config.pipeline_mode,
        "training_export_mode": config.training_export_mode,
    }


def _config_field_is_owned_by_stage(field_name: str, owned_fields: set[str]) -> bool:
    """Return whether one persisted config field is represented by owned args."""
    if field_name in owned_fields:
        return True
    if field_name == "evaluators":
        return bool(
            {
                "batch_size",
                "num_epochs",
                "learning_rate",
                "model_kind",
                "hidden_dim",
                "validation_fraction",
                "validation_seed",
                "evaluators_config",
                "evaluator_family_preset",
            }
            & owned_fields
        )
    return False


def _required_optional_int(
    mapping: Mapping[str, object],
    key: str,
    *,
    field_name: str,
) -> int | None:
    """Return one required nullable integer-like field or raise."""
    if key not in mapping:
        raise MalformedMorpionBootstrapConfigError.invalid_int(field_name)
    return _optional_int(mapping.get(key), field_name=field_name)


def _search_config_from_payload(value: object) -> MorpionBootstrapSearchConfig:
    """Deserialize the required search config section."""
    search = _require_section_mapping(value, section_name="search")
    rollout = _require_section_mapping(
        search.get("rollout"), section_name="search.rollout"
    )
    return MorpionBootstrapSearchConfig(
        backend=_required_str(
            search.get("backend", "python"), field_name="search.backend"
        ),
        rollout=MorpionBootstrapRolloutConfig(
            enabled=_required_bool(
                rollout.get("enabled"),
                field_name="search.rollout.enabled",
            ),
            max_extra_steps=_required_optional_int(
                rollout,
                "max_extra_steps",
                field_name="search.rollout.max_extra_steps",
            ),
            action_selector_kind=_required_str(
                rollout.get("action_selector_kind"),
                field_name="search.rollout.action_selector_kind",
            ),
            random_seed=_required_optional_int(
                rollout,
                "random_seed",
                field_name="search.rollout.random_seed",
            ),
            stop_on_existing_node=_required_bool(
                rollout.get("stop_on_existing_node"),
                field_name="search.rollout.stop_on_existing_node",
            ),
            evidence_mode=_optional_str(
                rollout.get("evidence_mode"), field_name="search.rollout.evidence_mode"
            ),
            allocation_count=_optional_int(
                rollout.get("allocation_count"),
                field_name="search.rollout.allocation_count",
            ),
            allocation_random_seed=_optional_int(
                rollout.get("allocation_random_seed"),
                field_name="search.rollout.allocation_random_seed",
            ),
        ),
    )


def _evaluator_spec_from_config_payload(
    *,
    evaluator_name: str,
    spec_payload: object,
) -> MorpionEvaluatorSpec:
    """Deserialize one evaluator spec from JSON-friendly data."""
    section_name = f"evaluators.evaluators.{evaluator_name}"
    spec_mapping = _require_section_mapping(spec_payload, section_name=section_name)
    allowed_fields = {
        "name",
        "model_type",
        "hidden_sizes",
        "num_epochs",
        "batch_size",
        "learning_rate",
        "feature_subset_name",
        "feature_names",
        "legacy_graph_tokens",
        "entity_max_tokens",
        "entity_input_feature_dim",
        "entity_d_model",
        "entity_n_head",
        "entity_n_layer",
        "entity_dim_feedforward",
        "entity_dropout_ratio",
        "entity_pooling",
        "entity_output_tanh",
        "entity_use_validity_feature",
        "entity_relation_schema",
        "entity_relation_type_count",
        "relation_bias_scale",
    }
    unexpected_fields = set(spec_mapping) - allowed_fields
    if unexpected_fields:
        raise MalformedMorpionBootstrapConfigError.unexpected_fields(
            section_name, unexpected_fields
        )

    return MorpionEvaluatorSpec(
        legacy_graph_tokens=legacy_graph_config_from_dict(
            spec_mapping.get("legacy_graph_tokens")
        ),
        name=_required_str(
            spec_mapping.get("name"),
            field_name=f"{section_name}.name",
        ),
        model_type=_required_str(
            spec_mapping.get("model_type"),
            field_name=f"{section_name}.model_type",
        ),
        hidden_sizes=_optional_int_tuple(
            spec_mapping.get("hidden_sizes"),
            field_name=f"{section_name}.hidden_sizes",
        ),
        num_epochs=_coerce_int(
            spec_mapping.get("num_epochs"),
            field_name=f"{section_name}.num_epochs",
        ),
        batch_size=_coerce_int(
            spec_mapping.get("batch_size"),
            field_name=f"{section_name}.batch_size",
        ),
        learning_rate=_coerce_float(
            spec_mapping.get("learning_rate"),
            field_name=f"{section_name}.learning_rate",
        ),
        feature_subset_name=_required_str(
            spec_mapping.get(
                "feature_subset_name",
                DEFAULT_MORPION_FEATURE_SUBSET_NAME,
            ),
            field_name=f"{section_name}.feature_subset_name",
        ),
        feature_names=_optional_str_tuple(
            spec_mapping.get("feature_names"),
            field_name=f"{section_name}.feature_names",
        ),
        entity_max_tokens=_coerce_int(
            spec_mapping.get("entity_max_tokens", 1536),
            field_name=f"{section_name}.entity_max_tokens",
        ),
        entity_input_feature_dim=_coerce_int(
            spec_mapping.get(
                "entity_input_feature_dim",
                MORPION_ENTITY_TOKEN_FEATURE_DIM,
            ),
            field_name=f"{section_name}.entity_input_feature_dim",
        ),
        entity_d_model=_coerce_int(
            spec_mapping.get("entity_d_model", 64),
            field_name=f"{section_name}.entity_d_model",
        ),
        entity_n_head=_coerce_int(
            spec_mapping.get("entity_n_head", 4),
            field_name=f"{section_name}.entity_n_head",
        ),
        entity_n_layer=_coerce_int(
            spec_mapping.get("entity_n_layer", 2),
            field_name=f"{section_name}.entity_n_layer",
        ),
        entity_dim_feedforward=_coerce_int(
            spec_mapping.get("entity_dim_feedforward", 256),
            field_name=f"{section_name}.entity_dim_feedforward",
        ),
        entity_dropout_ratio=_coerce_float(
            spec_mapping.get("entity_dropout_ratio", 0.0),
            field_name=f"{section_name}.entity_dropout_ratio",
        ),
        entity_pooling=_required_str(
            spec_mapping.get("entity_pooling", "value_token"),
            field_name=f"{section_name}.entity_pooling",
        ),
        entity_output_tanh=_required_bool(
            spec_mapping.get("entity_output_tanh", False),
            field_name=f"{section_name}.entity_output_tanh",
        ),
        entity_use_validity_feature=_required_bool(
            spec_mapping.get("entity_use_validity_feature", True),
            field_name=f"{section_name}.entity_use_validity_feature",
        ),
        entity_relation_schema=_optional_str(
            spec_mapping.get("entity_relation_schema"),
            field_name=f"{section_name}.entity_relation_schema",
        ),
        entity_relation_type_count=_optional_int(
            spec_mapping.get("entity_relation_type_count"),
            field_name=f"{section_name}.entity_relation_type_count",
        ),
        relation_bias_scale=_coerce_float(
            spec_mapping.get("relation_bias_scale", 1.0),
            field_name=f"{section_name}.relation_bias_scale",
        ),
    )


def _evaluators_config_to_dict(config: MorpionEvaluatorsConfig) -> dict[str, object]:
    """Serialize one evaluator config into JSON-friendly data."""
    return {
        "evaluators": {
            name: _evaluator_spec_to_dict(config.evaluators[name])
            for name in sorted(config.evaluators)
        }
    }


def _evaluator_spec_to_dict(spec: MorpionEvaluatorSpec) -> dict[str, object]:
    """Serialize one evaluator spec into JSON-friendly data."""
    payload: dict[str, object] = {
        "name": spec.name,
        "model_type": spec.model_type,
        "hidden_sizes": None if spec.hidden_sizes is None else list(spec.hidden_sizes),
        "num_epochs": spec.num_epochs,
        "batch_size": spec.batch_size,
        "learning_rate": spec.learning_rate,
        "feature_subset_name": spec.feature_subset_name,
        "feature_names": list(spec.feature_names),
    }
    if spec.legacy_graph_tokens is not None:
        payload["legacy_graph_tokens"] = spec.legacy_graph_tokens.to_dict()
        return payload
    if (
        is_morpion_entity_token_model_kind(spec.model_type)
        or is_relational_entity_token_model_kind(spec.model_type)
        or _has_non_default_entity_token_evaluator_settings(spec)
    ):
        payload.update(_entity_token_evaluator_settings_to_dict(spec))
    return payload


def _has_non_default_entity_token_evaluator_settings(
    spec: MorpionEvaluatorSpec,
) -> bool:
    """Return whether entity-token settings differ from dataclass defaults."""
    return (
        spec.entity_max_tokens != 1536
        or spec.entity_input_feature_dim != MORPION_ENTITY_TOKEN_FEATURE_DIM
        or spec.entity_d_model != 64
        or spec.entity_n_head != 4
        or spec.entity_n_layer != 2
        or spec.entity_dim_feedforward != 256
        or spec.entity_dropout_ratio != 0.0
        or spec.entity_pooling != "value_token"
        or spec.entity_output_tanh is not False
        or spec.entity_use_validity_feature is not True
        or spec.entity_relation_schema is not None
        or spec.entity_relation_type_count is not None
        or spec.relation_bias_scale != 1.0
    )


def _entity_token_evaluator_settings_to_dict(
    spec: MorpionEvaluatorSpec,
) -> dict[str, object]:
    """Serialize entity-token-specific evaluator settings."""
    settings: dict[str, object] = {
        "entity_max_tokens": spec.entity_max_tokens,
        "entity_input_feature_dim": spec.entity_input_feature_dim,
        "entity_d_model": spec.entity_d_model,
        "entity_n_head": spec.entity_n_head,
        "entity_n_layer": spec.entity_n_layer,
        "entity_dim_feedforward": spec.entity_dim_feedforward,
        "entity_dropout_ratio": spec.entity_dropout_ratio,
        "entity_pooling": spec.entity_pooling,
        "entity_output_tanh": spec.entity_output_tanh,
    }
    if is_relational_entity_token_model_kind(spec.model_type):
        settings.update({
            "entity_use_validity_feature": spec.entity_use_validity_feature,
            "entity_relation_schema": spec.entity_relation_schema,
            "entity_relation_type_count": spec.entity_relation_type_count,
        })
    if spec.relation_bias_scale != 1.0:
        settings["relation_bias_scale"] = spec.relation_bias_scale
    return settings


def _is_str_key_mapping(value: object) -> bool:
    """Return whether ``value`` is a mapping with string keys."""
    if not isinstance(value, Mapping):
        return False
    mapping = cast("Mapping[object, object]", value)
    return all(isinstance(key, str) for key in mapping)


def _require_section_mapping(value: object, *, section_name: str) -> dict[str, object]:
    """Return one config section mapping or raise clearly."""
    if not _is_str_key_mapping(value):
        raise MalformedMorpionBootstrapConfigError.invalid_section(section_name)
    return dict(cast("Mapping[str, object]", value))


def _required_str(value: object, *, field_name: str) -> str:
    """Return one required string field or raise."""
    if isinstance(value, str):
        return value
    raise MalformedMorpionBootstrapConfigError.invalid_required_str(field_name)


def _optional_str(value: object, *, field_name: str) -> str | None:
    """Return one optional string field or raise."""
    if value is None:
        return None
    return _required_str(value, field_name=field_name)


def _required_non_empty_str(value: object, *, field_name: str) -> str:
    """Return one required non-empty string field or raise."""
    text = _required_str(value, field_name=field_name)
    if text.strip():
        return text
    raise MalformedMorpionBootstrapConfigError.invalid_non_empty_str(field_name)


def _required_bool(value: object, *, field_name: str) -> bool:
    """Return one required bool field or raise."""
    if isinstance(value, bool):
        return value
    raise MalformedMorpionBootstrapConfigError.invalid_bool(field_name)


def _coerce_int(value: object, *, field_name: str) -> int:
    """Return one integer-like field or raise."""
    if isinstance(value, bool):
        raise MalformedMorpionBootstrapConfigError.invalid_int(field_name)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise MalformedMorpionBootstrapConfigError.invalid_int(field_name) from exc
    raise MalformedMorpionBootstrapConfigError.invalid_int(field_name)


def _optional_int(value: object, *, field_name: str) -> int | None:
    """Return one optional integer-like field or raise."""
    if value is None:
        return None
    return _coerce_int(value, field_name=field_name)


def _coerce_float(value: object, *, field_name: str) -> float:
    """Return one float-like field or raise."""
    if isinstance(value, bool):
        raise MalformedMorpionBootstrapConfigError.invalid_float(field_name)
    try:
        if isinstance(value, int | float | str):
            return float(value)
    except ValueError as exc:
        raise MalformedMorpionBootstrapConfigError.invalid_float(field_name) from exc
    raise MalformedMorpionBootstrapConfigError.invalid_float(field_name)


def _optional_int_tuple(value: object, *, field_name: str) -> tuple[int, ...] | None:
    """Return one optional integer tuple field or raise."""
    if value is None:
        return None
    if not isinstance(value, list | tuple):
        raise MalformedMorpionBootstrapConfigError.invalid_int(field_name)
    items = cast("list[object] | tuple[object, ...]", value)
    return tuple(_coerce_int(item, field_name=field_name) for item in items)


def _optional_str_tuple(value: object, *, field_name: str) -> tuple[str, ...]:
    """Return one optional string tuple field or raise."""
    if value is None:
        return ()
    if not isinstance(value, list | tuple):
        raise MalformedMorpionBootstrapConfigError.invalid_feature_names(field_name)
    items = cast("list[object] | tuple[object, ...]", value)
    if not all(isinstance(item, str) for item in items):
        raise MalformedMorpionBootstrapConfigError.invalid_feature_names(field_name)
    return tuple(cast("str", item) for item in items)


def _metadata_dict(value: object) -> dict[str, object]:
    """Return one metadata mapping or raise."""
    if value is None:
        return {}
    if not _is_str_key_mapping(value):
        raise MalformedMorpionBootstrapConfigError.invalid_metadata()
    return dict(cast("Mapping[str, object]", value))


__all__ = [
    "BOOTSTRAP_CONFIG_HASH_METADATA_KEY",
    "DEFAULT_MORPION_TREE_BRANCH_LIMIT",
    "GROWTH_RUNTIME_MUTABLE_BOOTSTRAP_CONFIG_FIELDS",
    "GROWTH_SEARCH_BOOTSTRAP_CONFIG_DIFF_FIELDS",
    "GROWTH_SEARCH_BOOTSTRAP_STAGE_VALUE_FIELDS",
    "RUNTIME_RELAUNCH_MUTABLE_BOOTSTRAP_CONFIG_FIELDS",
    "STAGE_IRRELEVANT_BOOTSTRAP_CONFIG_FIELDS",
    "IncompatibleStageBootstrapConfigError",
    "MalformedMorpionBootstrapConfigError",
    "MorpionBootstrapConfig",
    "MorpionBootstrapDatasetConfig",
    "MorpionBootstrapExperimentIdentityConfig",
    "MorpionBootstrapRolloutConfig",
    "MorpionBootstrapRuntimeConfig",
    "MorpionBootstrapSearchConfig",
    "UnsafeMorpionBootstrapConfigChangeError",
    "bootstrap_config_from_args",
    "bootstrap_config_from_dict",
    "bootstrap_config_sha256",
    "bootstrap_config_to_canonical_json",
    "bootstrap_config_to_dict",
    "bootstrap_fields_owned_by_stage",
    "dataset_stage_owned_bootstrap_fields",
    "diff_bootstrap_configs",
    "growth_stage_owned_bootstrap_fields",
    "load_bootstrap_config",
    "reevaluation_stage_owned_bootstrap_fields",
    "save_bootstrap_config",
    "training_stage_owned_bootstrap_fields",
    "validate_bootstrap_config_change",
    "validate_stage_bootstrap_config_compatibility",
]
